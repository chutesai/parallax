"""Standing CSRDA FetchResult firehose + capped local queue.

See ops/20260821/CSRDA_FIREHOSE.md. This module is a prefetch cache in
front of BackboneCsrdaMerge._fetch: daemon workers long-poll committed
results into RAM (then disk), and settlement dequeues. It never fences,
never advances the settlement cursor, never applies tensors.

INV-2: GPU trainers never accept inbound WAN (NAT/firewall/port map).
Workers only dial FetchResult; relays listen and hold the RPC. There is
no Subscribe and no trainer listener.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import logging
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from mesh.runtime.backbone import backbone_pb2 as pb

logger = logging.getLogger(__name__)

_ROUND_KEY_RE = re.compile(r"^csrda-(.+)-f(\d+)b(\d+)$")


def parse_csrda_round_key(round_key: str) -> tuple[str, int, int]:
    match = _ROUND_KEY_RE.match(str(round_key))
    if match is None:
        raise ValueError(f"not a csrda round key: {round_key!r}")
    return match.group(1), int(match.group(2)), int(match.group(3))


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    return float(raw)


def hose_enabled() -> bool:
    return _env_flag("MESH_PX_CSRDA_HOSE", False)


def hose_wan_rank() -> bool:
    """True on the process that owns the node WAN hop.

    Unset MESH_PHYSICAL_LOCAL_RANK (unit tests, single process) is the
    WAN rank. Production isolate sets the env on every rank; only 0
    fetches. This is what makes the token bucket node-scoped without SHM.
    """
    raw = os.environ.get("MESH_PHYSICAL_LOCAL_RANK")
    if raw is None or not str(raw).strip():
        return True
    return int(raw) == 0


def effective_store_lookahead(
    *,
    fragments: int,
    ram_bytes: int,
    disk_bytes: int,
    typical_result_bytes: int = 5 << 20,
    configured: int = 8,
) -> int:
    """Cap-limited resident depth, not the configured horizon."""
    cap_items = max(1, (int(ram_bytes) + int(disk_bytes)) // max(1, int(typical_result_bytes)))
    per_fragment = max(1, cap_items // max(1, int(fragments)))
    return max(1, min(int(configured), per_fragment))


class TokenBucket:
    """Shared byte-rate limiter. ``rate_bps <= 0`` disables."""

    def __init__(self, rate_bps: float, burst_bytes: float) -> None:
        self.rate_bps = float(rate_bps)
        self.burst_bytes = max(1.0, float(burst_bytes))
        self._tokens = self.burst_bytes
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, nbytes: int) -> None:
        amount = float(max(0, int(nbytes)))
        if amount <= 0 or self.rate_bps <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._updated
                self._updated = now
                self._tokens = min(
                    self.burst_bytes,
                    self._tokens + elapsed * self.rate_bps,
                )
                if amount > self.burst_bytes:
                    self._tokens = 0.0
                    return
                if self._tokens >= amount:
                    self._tokens -= amount
                    return
                need_s = (amount - self._tokens) / self.rate_bps
            time.sleep(min(need_s, 0.05))


class HoseItem:
    __slots__ = (
        "round_key",
        "fragment",
        "boundary",
        "blob",
        "dtype",
        "nbytes",
        "spill_path",
    )

    def __init__(
        self,
        round_key: str,
        fragment: int,
        boundary: int,
        blob: bytes,
        dtype: str,
        spill_path: Path | None = None,
    ) -> None:
        self.round_key = round_key
        self.fragment = int(fragment)
        self.boundary = int(boundary)
        self.blob = blob if spill_path is None else None
        self.dtype = str(dtype)
        self.nbytes = len(blob)
        self.spill_path = spill_path


class HoseStore:
    def __init__(
        self,
        *,
        ram_bytes: int,
        disk_bytes: int,
        spill_dir: Path,
        generation: str = "",
    ) -> None:
        self.ram_cap = max(0, int(ram_bytes))
        self.disk_cap = max(0, int(disk_bytes))
        self.spill_dir = spill_dir
        self.generation = str(generation)
        self._items: dict[str, HoseItem] = {}
        self._lock = threading.Lock()
        self.ram_bytes = 0
        self.disk_bytes = 0
        self.spills = 0

    def __contains__(self, round_key: str) -> bool:
        with self._lock:
            return round_key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def put(self, item: HoseItem) -> None:
        if self.generation:
            ns, _, _ = parse_csrda_round_key(item.round_key)
            if ns != self.generation:
                raise ValueError(
                    f"csrda hose put generation {ns!r} != {self.generation!r}"
                )
        with self._lock:
            if item.round_key in self._items:
                return
            self._items[item.round_key] = item
            self.ram_bytes += item.nbytes
            self._spill_if_needed_locked()

    def take(self, round_key: str) -> tuple[bytes, str] | None:
        if self.generation:
            ns, _, _ = parse_csrda_round_key(round_key)
            if ns != self.generation:
                raise ValueError(
                    f"csrda hose take generation {ns!r} != {self.generation!r}"
                )
        with self._lock:
            item = self._items.pop(round_key, None)
            if item is None:
                return None
            blob, dtype = self._load_locked(item)
            return blob, dtype

    def drop_through(self, fragment: int, settled_through: int) -> int:
        dropped = 0
        with self._lock:
            stale = [
                key
                for key, item in self._items.items()
                if item.fragment == int(fragment)
                and item.boundary <= int(settled_through)
            ]
            for key in stale:
                item = self._items.pop(key)
                self._release_locked(item)
                dropped += 1
        return dropped

    def evict_newest_except(self, keep_key: str) -> bool:
        with self._lock:
            candidates = [
                item
                for key, item in self._items.items()
                if key != keep_key
            ]
            if not candidates:
                return False
            victim = max(candidates, key=lambda it: (it.boundary, it.fragment))
            self._items.pop(victim.round_key, None)
            self._release_locked(victim)
            return True

    def over_capacity(self) -> bool:
        with self._lock:
            return (
                self.ram_bytes + self.disk_bytes
                >= self.ram_cap + self.disk_cap
                and (self.ram_cap + self.disk_cap) > 0
            )

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {
                "items": float(len(self._items)),
                "ram_bytes": float(self.ram_bytes),
                "disk_bytes": float(self.disk_bytes),
                "spills": float(self.spills),
            }

    def clear(self) -> None:
        with self._lock:
            for item in list(self._items.values()):
                self._release_locked(item)
            self._items.clear()

    def _load_locked(self, item: HoseItem) -> tuple[bytes, str]:
        if item.spill_path is not None:
            blob = item.spill_path.read_bytes()
            try:
                item.spill_path.unlink()
            except OSError:
                pass
            self.disk_bytes = max(0, self.disk_bytes - item.nbytes)
            item.spill_path = None
            return blob, item.dtype
        blob = item.blob or b""
        self.ram_bytes = max(0, self.ram_bytes - item.nbytes)
        item.blob = None
        return blob, item.dtype

    def _release_locked(self, item: HoseItem) -> None:
        if item.spill_path is not None:
            try:
                item.spill_path.unlink()
            except OSError:
                pass
            self.disk_bytes = max(0, self.disk_bytes - item.nbytes)
            item.spill_path = None
        elif item.blob is not None:
            self.ram_bytes = max(0, self.ram_bytes - item.nbytes)
            item.blob = None

    def _spill_if_needed_locked(self) -> None:
        if self.ram_cap <= 0 or self.ram_bytes <= self.ram_cap:
            return
        ram_items = [
            item
            for item in self._items.values()
            if item.spill_path is None
        ]
        ram_items.sort(key=lambda it: (-it.boundary, -it.fragment))
        for item in ram_items:
            if self.ram_bytes <= self.ram_cap:
                break
            if self.disk_cap > 0 and self.disk_bytes + item.nbytes > self.disk_cap:
                continue
            if item.blob is None:
                continue
            path = self.spill_dir / (
                f"csrda-{self.generation}-f{item.fragment}b{item.boundary}.bin"
            )
            path.write_bytes(item.blob)
            dtype_path = path.with_suffix(".dtype")
            dtype_path.write_text(item.dtype)
            item.blob = None
            item.spill_path = path
            self.ram_bytes = max(0, self.ram_bytes - item.nbytes)
            self.disk_bytes += item.nbytes
            self.spills += 1


class CsrdaHose:
    def __init__(self, client) -> None:
        self.client = client
        self.lookahead = max(
            1,
            _env_int("MESH_PX_CSRDA_HOSE_LOOKAHEAD", 0) or int(client.replay_horizon),
        )
        self.n_workers = max(1, _env_int("MESH_PX_CSRDA_HOSE_WORKERS", 4))
        self.wait_ms = max(0, _env_int("MESH_PX_CSRDA_HOSE_WAIT_MS", 15000))
        rate_mbps = _env_float("MESH_PX_CSRDA_HOSE_MAX_MBPS", 0.0)
        self.bucket = TokenBucket(
            rate_bps=rate_mbps * (1 << 20) / 8.0 if rate_mbps > 0 else 0.0,
            burst_bytes=float(_env_int("MESH_PX_CSRDA_HOSE_BURST_BYTES", 16 << 20)),
        )
        spill_raw = os.environ.get("MESH_PX_CSRDA_HOSE_SPILL_DIR", "").strip()
        if spill_raw:
            self.spill_dir = Path(spill_raw)
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            self._spill_owned = False
        else:
            self.spill_dir = Path(
                tempfile.mkdtemp(prefix="mesh_csrda_hose_")
            )
            self._spill_owned = True
        ram_bytes = _env_int("MESH_PX_CSRDA_HOSE_RAM_BYTES", 64 << 20)
        disk_bytes = _env_int("MESH_PX_CSRDA_HOSE_DISK_BYTES", 256 << 20)
        self.generation = str(getattr(client, "_ns", "") or "")
        self.store = HoseStore(
            ram_bytes=ram_bytes,
            disk_bytes=disk_bytes,
            spill_dir=self.spill_dir,
            generation=self.generation,
        )
        self._purge_foreign_spills()
        self.effective_lookahead = effective_store_lookahead(
            fragments=int(client.fragments),
            ram_bytes=ram_bytes,
            disk_bytes=disk_bytes,
            configured=self.lookahead,
        )
        self._stop = threading.Event()
        self._started = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._priority: list[str] = []
        self._inflight: set[str] = set()
        self._events: dict[str, threading.Event] = {}
        self._rr = 0
        self.hits = 0
        self.misses = 0
        self.not_ready = 0
        self.ready_count = 0
        self.fetch_rpcs = 0

    @property
    def alive(self) -> bool:
        return self._started.is_set() and not self._stop.is_set()

    def start(self) -> None:
        if self._started.is_set():
            return
        self._stop.clear()
        self._started.set()
        for index in range(self.n_workers):
            priority_only = index == 0 and self.n_workers > 1
            thread = _mesh_threads.Thread(
                target=self._worker,
                kwargs={"priority_only": priority_only},
                name=(
                    "csrda-hose-priority" if priority_only else f"csrda-hose-{index}"
                ),
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()
        try:
            print(
                "csrda_hose_start="
                + (
                    f'{{"generation": "{self.generation}", '
                    f'"workers": {int(self.n_workers)}, '
                    f'"priority_workers": {1 if self.n_workers > 1 else 0}, '
                    f'"lookahead_configured": {int(self.lookahead)}, '
                    f'"lookahead_effective": {int(self.effective_lookahead)}, '
                    f'"max_mbps": {self.bucket.rate_bps * 8.0 / (1 << 20):.3f}}}'
                ),
                flush=True,
            )
        except Exception:  # noqa: BLE001 - telemetry only
            pass

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            for event in self._events.values():
                event.set()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()
        self._started.clear()
        self.store.clear()
        if self._spill_owned:
            shutil.rmtree(self.spill_dir, ignore_errors=True)

    def request(self, round_key: str, *, settle: bool = False) -> None:
        key = str(round_key)
        with self._lock:
            if key not in self._priority:
                # TAIL-append = FIFO service (2026-08-26 starvation fix):
                # the old head-insert let every NEW exchange wait jump
                # ahead of older settlement waits, so under churn the
                # lowest-boundary keys — the gaps everything later depends
                # on, whose probes arm the relay's never-born clock —
                # starved indefinitely (v5/v6: zero gap-clock arms while
                # settle stacks camped all run). FIFO + tail rotation
                # gives every waiter one poll per cycle, arrival-ordered,
                # which for this lane is boundary-ordered.
                self._priority.append(key)
            self._events.setdefault(key, threading.Event())
            if settle:
                # Passed-window attestation: worker polls for this key arm
                # the relay's never-born gap clock (settle_probe on the
                # wire). Lookahead keys never enter this set.
                if not hasattr(self, "_settle_keys"):
                    self._settle_keys = set()
                self._settle_keys.add(key)

    def notify_settled(self, fragment: int, settled_through: int) -> None:
        self.store.drop_through(fragment, settled_through)
        self._publish_metrics()

    def wait_for(
        self,
        round_key: str,
        *,
        wait_s: float,
        allow_not_ready: bool,
        settle: bool = False,
    ) -> tuple[bytes | None, str]:
        key = str(round_key)
        self.request(key, settle=settle)
        deadline = time.monotonic() + float(wait_s)
        while True:
            if self.client.fatal_error is not None:
                raise self.client.fatal_error
            if self._stop.is_set():
                break
            got = self.store.take(key)
            if got is not None:
                self.hits += 1
                self.client._record("csrda_hose_hits")
                return got
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            event = self._event(key)
            event.wait(timeout=min(0.25, remaining))
            event.clear()
        # Settlement budget expired without a stored blob. NOT_READY
        # polls are not misses — those stay inflight and retry the same
        # key. A miss here is "the hose did not have it in time".
        self.misses += 1
        self.client._record("csrda_hose_misses")
        if allow_not_ready:
            return None, ""
        from mesh.runtime.backbone.csrda_client import CsrdaRetryableError

        raise CsrdaRetryableError(
            f"csrda hose result for {key} not committed in {wait_s:.0f}s"
        )

    def wanted_keys(self) -> list[str]:
        """Test seam: current pipeline window, priority first."""
        with self._lock:
            priority = list(self._priority)
        wanted: list[str] = []
        seen: set[str] = set()
        for key in priority:
            if key not in seen:
                wanted.append(key)
                seen.add(key)
        fragments = int(self.client.fragments)
        for offset in range(fragments):
            fragment = (self._rr + offset) % fragments
            cursor = int(self.client.settled_boundary(fragment))
            for depth in range(1, self.lookahead + 1):
                boundary = cursor + depth
                key = self.client.round_key(fragment, boundary)
                if key in seen:
                    if depth == 1:
                        continue
                    break
                in_store = key in self.store
                if depth == 1:
                    if not in_store:
                        wanted.append(key)
                        seen.add(key)
                    continue
                prev = self.client.round_key(fragment, boundary - 1)
                if prev not in self.store:
                    break
                if not in_store:
                    wanted.append(key)
                    seen.add(key)
        return wanted

    def _event(self, round_key: str) -> threading.Event:
        with self._lock:
            return self._events.setdefault(round_key, threading.Event())

    def _wake(self, round_key: str) -> None:
        self._event(round_key).set()

    def _claim(self, round_key: str) -> bool:
        if round_key in self._inflight or round_key in self.store:
            return False
        if round_key in self._priority:
            self._priority = [item for item in self._priority if item != round_key]
        self._inflight.add(round_key)
        return True

    def _is_head(self, round_key: str) -> bool:
        """True for cursor+1: the next apply, which settlement will fetch."""
        try:
            _, fragment, boundary = parse_csrda_round_key(round_key)
        except ValueError:
            return False
        return int(boundary) == int(self.client.settled_boundary(fragment)) + 1

    def _pick(self, *, priority_only: bool = False) -> tuple[str | None, bool]:
        """Return (round_key, from_priority). Priority keys are never paced.

        Store cap silences lookahead only. Fragment heads and priority
        keys stay eligible — otherwise workers go idle at cap and
        settlement wait_for times out as a miss (ae41 3.5:1 miss:hit).
        """
        if priority_only or self.n_workers == 1:
            with self._lock:
                for key in list(self._priority):
                    if self._claim(key):
                        return key, True
            if priority_only:
                return None, False
        allow_lookahead = not self.store.over_capacity()
        # af03 postmortem (2026-08-26): the old `reserved` exclusion made
        # worker 0 the ONLY server of priority keys — every other worker
        # explicitly skipped them. One slow head key (a deadline-committed
        # round holding 270-360s at the relay) queued every settle waiter
        # behind it past the 490s fetch budget, expiring waits for rounds
        # that had LONG been committed; the dropped contributions minted
        # more deadline rounds — the b3+ staircase. ALL workers now drain
        # the priority deque FIRST (stick semantics preserved via
        # from_priority=True); worker 0 remains dedicated to it, so the
        # settle lane can never be starved by lookahead either.
        with self._lock:
            for key in list(self._priority):
                if self._claim(key):
                    return key, True
        for key in self.wanted_keys():
            if not allow_lookahead and not self._is_head(key):
                continue
            with self._lock:
                if self._claim(key):
                    self._rr = (self._rr + 1) % max(1, int(self.client.fragments))
                    return key, False
        return None, False

    def _release_inflight(self, round_key: str) -> None:
        with self._lock:
            self._inflight.discard(round_key)

    def _purge_foreign_spills(self) -> None:
        """Crash-consistency: leftover files from a dead generation are
        never indexed into the store and must not consume the disk cap."""
        if not self.generation or not self.spill_dir.is_dir():
            return
        prefix = f"csrda-{self.generation}-"
        for path in self.spill_dir.iterdir():
            if path.suffix not in {".bin", ".dtype"}:
                continue
            if path.name.startswith(prefix):
                continue
            try:
                path.unlink()
            except OSError:
                pass

    def _scan_stuck_workers(self) -> None:
        """af00 postmortem telemetry: a worker sitting on ONE key for
        minutes was invisible — the hose stats print only fires on READY,
        so a fully wedged hose logged nothing for six hours while the
        settlement fuse marched to fatal. Loud, bounded, independent of
        readiness: any cycle older than the threshold prints its key and
        age once per minute. Observe-only — the fuse stays the killer."""
        now = time.monotonic()
        if now - getattr(self, "_stuck_last_scan", 0.0) < 60.0:
            return
        self._stuck_last_scan = now
        threshold = float(
            os.environ.get("MESH_PX_CSRDA_HOSE_STUCK_S", "300") or 300
        )
        cycles = getattr(self, "_worker_cycles", None)
        if not cycles:
            return
        for tid, (key, started) in list(cycles.items()):
            elapsed = now - started
            if elapsed >= threshold:
                self.client._record("csrda_hose_stuck_worker_reports")
                print(
                    f"csrda_hose_stuck_worker key={key} "
                    f"elapsed_s={elapsed:.0f} tid={tid}",
                    flush=True,
                )

    def _worker(self, *, priority_only: bool = False) -> None:
        if not hasattr(self, "_worker_cycles"):
            self._worker_cycles = {}
        while not self._stop.is_set():
            if self.client.fatal_error is not None:
                return
            from mesh.runtime.backbone.client import STALE_GENERATION_EVENT
            if STALE_GENERATION_EVENT.is_set():
                return
            self._scan_stuck_workers()
            key, from_priority = self._pick(priority_only=priority_only)
            if key is None:
                time.sleep(0.05)
                continue
            self._worker_cycles[threading.get_ident()] = (
                key, time.monotonic()
            )
            try:
                self._poll_one(
                    key, pace=not from_priority, stick=from_priority
                )
            except Exception as exc:  # noqa: BLE001 - worker must not die silently
                from mesh.runtime.backbone.csrda_client import CsrdaFatalError

                if isinstance(exc, CsrdaFatalError):
                    return
                logger.exception("csrda hose worker failed on %s", key)
                self.client._record("csrda_hose_worker_errors")
            finally:
                self._worker_cycles.pop(threading.get_ident(), None)
                self._release_inflight(key)
                # Bound-round wait_for claimed this key; a NOT_READY must
                # not drop it from the priority deque or the reserved
                # worker parks on lookahead and settlement misses.
                # Re-queue at the TAIL (2026-08-26 rotation fix): request()
                # head-inserts, so a stick-rotated worker would re-pick the
                # key it just released and rotation would be a no-op; tail
                # placement is what actually hands the worker to the next
                # waiter.
                if (
                    from_priority
                    and not self._stop.is_set()
                    and key not in self.store
                    and not self._already_settled(key)
                ):
                    with self._lock:
                        if key not in self._priority:
                            self._priority.append(key)
                        self._events.setdefault(key, threading.Event())
                self._wake(key)

    def _poll_one(
        self, round_key: str, *, pace: bool = True, stick: bool = False
    ) -> None:
        camp_started = time.monotonic()
        while not self._stop.is_set():
            if self.client.fatal_error is not None:
                return
            if self._already_settled(round_key):
                return
            wait_s = max(0.0, float(self.wait_ms) / 1000.0)
            started = time.monotonic()
            status, blob, dtype = self.client._fetch_once(
                round_key,
                wait_s=wait_s,
                rpc_timeout_s=max(5.0, wait_s + 2.0),
                settle_probe=round_key in getattr(self, "_settle_keys", ()),
            )
            self.fetch_rpcs += 1
            self.client._record("csrda_hose_rpcs")
            if status < 0:
                time.sleep(0.25)
                if not stick:
                    return
                # 51f1 (2026-09-03): a FAILING RPC had no camp budget in
                # stick mode -- only NOT_READY rotated. _fetch_once
                # swallows RpcError/FabricRpcError into a silent counter,
                # so 7 of 8 hose workers on n0 sat 373-443 s on keys whose
                # transport kept failing (not_ready flat, transient 0)
                # while rounds the relay HAD committed expired their 250 s
                # settle waits behind them. Same bounded stick as the
                # NOT_READY path: rotate out after the budget, never camp
                # past it; the key re-queues at the priority tail.
                if time.monotonic() - camp_started >= self._stick_budget():
                    self.client._record("csrda_hose_stick_rotated")
                    self.client._record("csrda_hose_stick_rotated_rpc_error")
                    return
                continue
            if status != pb.ResultChunk.READY:
                # Empty poll: keep listening. Do not count as a miss —
                # settlement still owns this inflight key and must not
                # open a second FetchResult.
                self.not_ready += 1
                self.client._record("csrda_hose_not_ready")
                if not stick:
                    return
                # BOUNDED STICK (depth-2 freeze, 2026-08-26): camping on a
                # NOT_READY key until READY deadlocked the whole lane the
                # moment in-flight waits exceeded workers — four workers
                # camped on four never-born rounds while the rounds that
                # WOULD have freed them queued behind the frozen hose
                # (harness: zero commits after b8, 12 exchanges pinned to
                # run end). A stick worker now polls one bounded burst,
                # then ROTATES: the key re-queues at the priority TAIL
                # (see _worker) and the worker serves the next waiter.
                # Long-poll listening is preserved per burst; no waiter
                # can monopolize a worker.
                if time.monotonic() - camp_started >= self._stick_budget():
                    self.client._record("csrda_hose_stick_rotated")
                    return
                elapsed = time.monotonic() - started
                leftover = wait_s - elapsed
                self._stop.wait(
                    timeout=min(0.25, leftover) if leftover > 0 else 0.05
                )
                continue
            if self._already_settled(round_key):
                return
            break
        else:
            return
        if status != pb.ResultChunk.READY:
            return
        if self._already_settled(round_key):
            return
        blob, dtype = self.client._accept_fetched_blob(round_key, blob, dtype)
        # Live/priority path is never token-bucketed. A cap below the live
        # stream would miss and fence. Pace only speculative prefetch.
        if pace:
            self.bucket.consume(len(blob))
        _, fragment, boundary = parse_csrda_round_key(round_key)
        if self.store.over_capacity():
            if pace and not self._is_head(round_key):
                # Speculative lookahead: the download already happened
                # (workers can race past _pick's cap check). Do not evict
                # a resident committed item to store another lookahead —
                # that is the re-fetch loop that peaked the NIC. Fragment
                # heads and priority keys may evict newest lookahead.
                self.client._record("csrda_hose_prefetch_dropped")
                return
            self.store.evict_newest_except(round_key)
        self.store.put(
            HoseItem(
                round_key=round_key,
                fragment=fragment,
                boundary=boundary,
                blob=blob,
                dtype=dtype,
            )
        )
        self.ready_count += 1
        self.client._record("csrda_hose_prefetch_ready")
        self._publish_metrics()
        if self.ready_count <= 4 or self.ready_count % 16 == 0:
            snap = self.store.snapshot()
            try:
                print(
                    "csrda_hose="
                    + (
                        f'{{"hits": {int(self.hits)}, '
                        f'"misses": {int(self.misses)}, '
                        f'"not_ready": {int(self.not_ready)}, '
                        f'"ram_bytes": {int(snap["ram_bytes"])}, '
                        f'"disk_bytes": {int(snap["disk_bytes"])}, '
                        f'"rx_ready": {int(self.ready_count)}, '
                        f'"inflight": {len(self._inflight)}, '
                        f'"workers": {int(self.n_workers)}}}'
                    ),
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - telemetry only
                pass

    def _stick_budget(self) -> float:
        """Seconds a stick worker may camp on ONE key (any outcome) before
        rotating to the next waiter. Lazy so the env is read at first use.
        Pre-existing semantics kept verbatim: the unset default is the
        string "0" (truthy), so the budget is 0.0 = exactly one burst per
        camp; the ``or`` fallback is only reached for an EMPTY env value."""
        if not hasattr(self, "_stick_budget_s"):
            self._stick_budget_s = float(
                os.environ.get("MESH_PX_CSRDA_HOSE_STICK_S", "0")
                or (2.0 * max(1.0, self.wait_ms / 1000.0))
            )
        return self._stick_budget_s

    def _already_settled(self, round_key: str) -> bool:
        try:
            _, fragment, boundary = parse_csrda_round_key(round_key)
        except ValueError:
            return False
        return boundary <= int(self.client.settled_boundary(fragment))

    def _publish_metrics(self) -> None:
        snap = self.store.snapshot()
        with self.client._lock:
            metrics = self.client.metrics
            metrics["csrda_hose_ram_bytes"] = snap["ram_bytes"]
            metrics["csrda_hose_disk_bytes"] = snap["disk_bytes"]
            metrics["csrda_hose_inflight"] = float(len(self._inflight))
            metrics["csrda_hose_spills"] = snap["spills"]
            metrics["csrda_hose_hits"] = float(self.hits)
            metrics["csrda_hose_misses"] = float(self.misses)
            metrics["csrda_hose_not_ready"] = float(self.not_ready)
