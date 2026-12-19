"""Supervised join-pack producer (docs/ops/NEXT_RUN_PACK_PRODUCER_REQUIREMENTS_20260907.md).

A relay-host service (ops/fleet/pack_producer.py, systemd) that publishes,
from startup and continuously, a generation-bound join pack assembled
from what the relays already serve -- never from a box checkpoint, an
operator laptop or a tracker:

  trunk     every fragment's committed publication from its home: the
            absolute at the head plus the retained suffix, REPLAYED and
            digest-verified exactly like a box hydrate (``_hydrate_one``),
            stored as the bf16 flat vector at the head version;
  experts   every known expert from the state-plane home's head store
            (``ListKeyframeHeads`` / ``FetchKeyframeHead``); missing/stale
            absolutes are materialized from its verified EVL replica bank,
            each frame verified against its head (manifest sha, kind, key,
            version, checksum, term, run) before it is written; the
            inventory records unresolved tail-only / stale keys and the PROVEN
            never-published set (absent from a live listing);
  indexer   the FAA authority's version / base weights sha as metadata
            (the bundle itself is small and stays a start-line
            prerequisite fetched from the authority);
  genesis   the initial artifact when no home has published and the head
            store is empty: trunk absolutes at version 0 from the verified
            genesis export (relays recreate genesis from the seed; nothing
            here ever ships a box's bytes), experts all never-published,
            ``bootstrap: true``.

Artifact layout under the producer root (all paths relative):

  packs/<pack_id>/manifest.json        schema, run, generation, sequence,
                                       layout / model-config digests, trunk
                                       {fragment: version, digest, path,
                                       sha256, nbytes}, experts {wire key:
                                       head fields, path, sha256, nbytes},
                                       expert_inventory, indexer,
                                       committed_state, producer identity,
                                       content_sha256
  packs/<pack_id>/trunk/f<p>.bin       bf16 flat vector (raw)
  packs/<pack_id>/experts/<key>.frame  full ExpertStateArtifact frame
  latest.json                          {schema, run_id, generation, pack_id,
                                       sequence, manifest_sha256,
                                       published_at, producer_incarnation}
  producer_state.json                  durable publisher state (sequence,
                                       last publication, failures)
  publisher.lock                       flock: ONE publisher per root
  .tmp-<nonce>/                        a build in progress (removed on
                                       failure and at recovery)

Publication is atomic and fail-safe: every file is written and fsynced
inside the temp directory, the manifest last; the directory is renamed
into ``packs/`` and its parent fsynced; only then is ``latest.json``
replaced (temp + fsync + rename). A crash anywhere before the pointer
rename leaves the previous pointer serving its (still retained) pack. A
pointer is only ever served after ``PackStore.validate_pointer`` re-checks
it against the pack it names (manifest sha, generation, run, file
presence + sizes; blob sha256 on demand).

Bounds: ``workers`` concurrent fetches, one item in memory per worker
(frames stream to disk), a token-bucket network rate (``max_bytes_per_s``),
a disk reserve (``disk_reserve_bytes``) checked against the estimate
BEFORE the build and re-checked per item; retention keeps
``retention_keep`` superseded packs and never prunes a pack younger than
``prune_grace_s`` or with an in-flight download (``PackServer`` counts
them); failed temporaries are removed.

Freshness (the supported maximum lag, explicit): a pack is CURRENT while
``now - published_at <= max_age_s`` (MESH_PACK_MAX_AGE_S, 1800) AND its
newest trunk version is within ``max_trunk_lag_versions``
(MESH_PACK_MAX_TRUNK_LAG_VERSIONS, 4) of the homes' frontier AND the
producer heartbeat is within ``heartbeat_max_age_s`` (MESH_PACK_HEARTBEAT_MAX_AGE_S,
300). ``admission_block_reason`` turns the producer's ``/status`` document
into the coordinator's refusal reason (ops/fleet/join_admission.py
``pack_gate``): a stale or unavailable pack blocks NEW admissions only.

Generation fencing: the producer binds run / generation at start (from the
release manifest and the live-generation file) and refuses to publish
into any other generation; a changed live generation stops publication
with an alarm (``generation_changed``). After a restart or relocation the
publisher recovers from ``producer_state.json`` + ``latest.json``: a valid
pointer keeps serving, an invalid one is quarantined (renamed) and rebuilt.

Consumer (mesh/runtime/join_boot.py): ``fetch_pointer`` + ``validate_pointer``
(run, generation, age) -> ``download_pack`` (sha256 per file, bounded rate)
-> ``validate_manifest`` (layout / model-config digests, every routed key
present or in the never-published set, versions consistent) ->
``PackTrunkTransport`` / ``PackKeyframeHeadSource``: the pack answers the
absolute / the frame when it matches the LIVE frontier (head from the
relay; a pack version inside retention lets the learner replay the suffix
from the relay), the relay answers otherwise. The join then runs the
ordinary ``run_join_hydration`` and the coverage gate
(mesh/runtime/join_gating.py) exactly as a pack-free join.

Env (producer; ops/fleet/pack_producer.py reads them):
  MESH_PACK_ROOT                     producer root directory           [required]
  MESH_PACK_REFRESH_S                build cadence (300)
  MESH_PACK_WORKERS                  concurrent fetches (4)
  MESH_PACK_MAX_MBPS                 network rate cap for fetches (0 = uncapped)
  MESH_PACK_DISK_RESERVE_GB          free space that must remain (20)
  MESH_PACK_RETENTION_KEEP           superseded packs kept (2)
  MESH_PACK_PRUNE_GRACE_S            never prune a pack younger than this (900)
  MESH_PACK_MAX_AGE_S                supported maximum pack age (1800)
  MESH_PACK_MAX_TRUNK_LAG_VERSIONS   supported maximum trunk lag (4)
  MESH_PACK_HEARTBEAT_MAX_AGE_S      producer heartbeat bound (300)
  MESH_PACK_BIND / MESH_PACK_PORT    serving endpoint (0.0.0.0 / 9620)
Env (consumer): MESH_JOIN_PACK_URL (the producer endpoint; unset = pack-free
join), MESH_JOIN_PACK_CACHE (download dir), MESH_JOIN_PACK_MAX_AGE_S (=
MESH_PACK_MAX_AGE_S), MESH_JOIN_PACK_MAX_MBPS (download rate, 0 = uncapped).
"""
from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import threading
import time
from typing import Callable, Mapping, Protocol, Sequence

from mesh.runtime.join_hydration import HeadItem, JoinHydrationError, verify_keyframe_frame

PACK_SCHEMA = "mesh-join-pack:3"
POINTER_SCHEMA = "mesh-join-pack-pointer:1"
STATE_SCHEMA = "mesh-pack-producer-state:1"
STATUS_SCHEMA = "mesh-pack-producer-status:1"
POINTER_NAME = "latest.json"
STATE_NAME = "producer_state.json"
LOCK_NAME = "publisher.lock"
PACKS_DIR = "packs"
MANIFEST_NAME = "manifest.json"
HEARTBEAT_NAME = "heartbeat.json"
_TMP_PREFIX = ".tmp-"
_QUARANTINE_PREFIX = "latest.json.quarantined-"


class PackError(RuntimeError):
    """A pack could not be built, published, validated or served."""


class PackDiskError(PackError):
    """The disk reserve would be violated: the publication is refused."""


class PackGenerationError(PackError):
    """The artifact / pointer belongs to another generation or run."""


def _env_float(env, name, default):
    raw = str(env.get(name, "") or "").strip()
    return float(raw) if raw else float(default)


def _env_int(env, name, default):
    raw = str(env.get(name, "") or "").strip()
    return int(raw) if raw else int(default)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def doc_sha256(value) -> str:
    return sha256_bytes(canonical_json(value))


def layout_sha256(layouts: Mapping[int, object]) -> str:
    """Digest of the fragment layouts (ids, key order, shapes, numel): the
    pack binds it so a consumer with another layout refuses."""
    doc = {}
    for p, layout in sorted(layouts.items()):
        doc[str(int(p))] = {
            "keys": list(getattr(layout, "key_order")),
            "shapes": [list(s) for s in getattr(layout, "shapes")],
            "numel": int(getattr(layout, "numel")),
        }
    return doc_sha256(doc)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ProducerConfig:
    root: str
    run_id: str
    generation: str
    refresh_s: float = 300.0
    workers: int = 4
    max_bytes_per_s: float = 0.0
    disk_reserve_bytes: int = 20 << 30
    retention_keep: int = 2
    prune_grace_s: float = 900.0
    max_age_s: float = 1800.0
    max_trunk_lag_versions: int = 4
    heartbeat_max_age_s: float = 300.0
    bind: str = "0.0.0.0"
    port: int = 9620
    source_sha256: str = ""
    config_sha256: str = ""
    model_config_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.root or not self.run_id or not self.generation:
            raise ValueError("pack producer needs root, run_id and generation")
        if self.refresh_s <= 0 or self.workers < 1 or self.max_bytes_per_s < 0:
            raise ValueError("refresh_s > 0, workers >= 1, max_bytes_per_s >= 0")
        if self.disk_reserve_bytes < 0 or self.retention_keep < 0 or self.prune_grace_s < 0:
            raise ValueError("disk_reserve_bytes, retention_keep, prune_grace_s must be >= 0")
        if self.max_age_s <= 0 or self.max_trunk_lag_versions < 0 or self.heartbeat_max_age_s <= 0:
            raise ValueError("max_age_s > 0, max_trunk_lag_versions >= 0, heartbeat_max_age_s > 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **over) -> "ProducerConfig":
        env = os.environ if env is None else env
        values = dict(
            root=str(env.get("MESH_PACK_ROOT", "") or ""),
            run_id=str(env.get("MESH_PACK_RUN_ID", "") or env.get("MESH_TRUNK_RUN_ID", "") or ""),
            generation=str(env.get("MESH_PACK_GENERATION", "") or ""),
            refresh_s=_env_float(env, "MESH_PACK_REFRESH_S", 300.0),
            workers=_env_int(env, "MESH_PACK_WORKERS", 4),
            max_bytes_per_s=_env_float(env, "MESH_PACK_MAX_MBPS", 0.0) * 1e6 / 8.0,
            disk_reserve_bytes=int(_env_float(env, "MESH_PACK_DISK_RESERVE_GB", 20.0) * (1 << 30)),
            retention_keep=_env_int(env, "MESH_PACK_RETENTION_KEEP", 2),
            prune_grace_s=_env_float(env, "MESH_PACK_PRUNE_GRACE_S", 900.0),
            max_age_s=_env_float(env, "MESH_PACK_MAX_AGE_S", 1800.0),
            max_trunk_lag_versions=_env_int(env, "MESH_PACK_MAX_TRUNK_LAG_VERSIONS", 4),
            heartbeat_max_age_s=_env_float(env, "MESH_PACK_HEARTBEAT_MAX_AGE_S", 300.0),
            bind=str(env.get("MESH_PACK_BIND", "0.0.0.0") or "0.0.0.0"),
            port=_env_int(env, "MESH_PACK_PORT", 9620),
            source_sha256=str(env.get("MESH_PACK_SOURCE_SHA256", "") or ""),
            config_sha256=str(env.get("MESH_PACK_CONFIG_SHA256", "") or ""),
            model_config_sha256=str(env.get("MESH_PACK_MODEL_CONFIG_SHA256", "") or ""),
        )
        values.update(over)
        return cls(**values)


# --------------------------------------------------------------------------- sources


class TrunkSource(Protocol):
    def head(self, fragment_id: int) -> tuple[int, str]: ...

    def fetch_absolute(self, fragment_id: int, version: int) -> tuple[int, bytes]: ...

    def poll_records(self, fragment_id: int, since_version: int): ...


class RateLimiter:
    """Token bucket over bytes; ``max_bytes_per_s <= 0`` = uncapped."""

    def __init__(self, max_bytes_per_s: float, *, clock=time.monotonic, sleep=time.sleep) -> None:
        self.rate = float(max_bytes_per_s)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._ready = clock()
        self.waited_s = 0.0

    def account(self, nbytes: int) -> None:
        if self.rate <= 0:
            return
        with self._lock:
            now = self._clock()
            start = max(self._ready, now)
            self._ready = start + float(nbytes) / self.rate
            delay = max(0.0, start - now)
        if delay > 0:
            self.waited_s += delay
            self._sleep(delay)


def _head_is_unknown(version: int, digest: str) -> bool:
    return int(version) <= 0 and not str(digest or "")


def _replay_trunk(source: TrunkSource, layout, fragment_id: int, *, install_fn, digest_fn,
                  limiter: RateLimiter, note_bytes: Callable[[int], None]):
    """A box hydrate's replay without the box: absolute at the head, then
    the retained suffix with prev_digest/digest verification, until the
    head stops moving. Returns (flat bf16 tensor, version, digest)."""
    import torch

    p = int(fragment_id)
    head_version, head_digest = source.head(p)
    head_version = int(head_version)
    version, blob = source.fetch_absolute(p, head_version)
    version = int(version)
    if version > head_version:
        raise PackError(f"fragment {p}: absolute {version} beyond head {head_version}")
    limiter.account(len(blob))
    note_bytes(len(blob))
    flat = _decode_absolute(layout, blob)
    digest = str(digest_fn(flat, layout))
    rounds = 0
    while True:
        while version < head_version:
            records = source.poll_records(p, version)
            progressed = False
            for record, rblob in records:
                candidate = int(record.version)
                if candidate <= version:
                    continue
                if candidate != version + 1:
                    raise PackError(f"fragment {p}: no record for version {version + 1} (retention)")
                if str(record.prev_digest) != digest:
                    raise PackError(f"fragment {p}: prev_digest mismatch at {version + 1}")
                if str(record.kind) == "UPDATE" and bool(getattr(record, "blob_cid", "")):
                    if rblob is None:
                        raise PackError(f"fragment {p}: blob {version + 1} not served")
                    limiter.account(len(rblob))
                    note_bytes(len(rblob))
                    flat = install_fn(flat, rblob)
                    digest = str(digest_fn(flat, layout))
                if digest != str(record.digest):
                    raise PackError(f"fragment {p}: digest mismatch at {version + 1}")
                version = candidate
                progressed = True
            if not progressed:
                raise PackError(f"fragment {p}: no record for version {version + 1} (retention)")
        new_head, new_digest = source.head(p)
        new_head = int(new_head)
        if new_head == version:
            if digest != str(new_digest):
                raise PackError(f"fragment {p}: head digest mismatch at {version}")
            return flat.to(wire_dtype_of(layout)), version, digest
        if new_head < version:
            raise PackError(f"fragment {p}: head rolled back to {new_head} during the build")
        head_version = new_head
        rounds += 1
        if rounds > 16:
            raise PackError(f"fragment {p}: head kept moving during the build")


def wire_dtype_of(layout):
    """The flat vector's dtype for a fragment: bf16, or fp32 for a router family
    fragment that carries the committed quantile beta (r35: a bf16 ULP near zero
    exceeds one beta step, so those fragments are fp32 end to end)."""
    from mesh.runtime.trunk_syncer.router_avg import wire_dtype_of as _of

    return _of(layout)


def _decode_absolute(layout, blob: bytes):
    """Raw bytes of the flat vector in the fragment's wire dtype (bf16, or fp32
    for a quantile router family fragment), or a trunk state blob (MTS1) the
    learner's decoder understands (delegated when available)."""
    import torch

    numel = int(getattr(layout, "numel"))
    if blob[:4] == b"MTS1":
        from mesh.runtime.trunk_syncer.learner import decode_state_blob

        fid, tensors = decode_state_blob(blob)
        if int(fid) != int(layout.fragment_id):
            raise PackError(f"absolute names fragment {fid}, expected {layout.fragment_id}")
        # The entries carry their own dtype: an fp32 entry marks an fp32 fragment
        # (r35 quantile router family); everything else is the bf16 trunk.
        dtype = torch.float32 if any(t.dtype is torch.float32 for t in tensors.values()) else torch.bfloat16
        if all(k in tensors for k in layout.key_order):
            parts = [tensors[k].reshape(-1) for k in layout.key_order]
            flat = torch.cat(parts).to(dtype)
        elif len(tensors) == 1:
            (t,) = tensors.values()
            flat = t.detach().reshape(-1).to(dtype)
        else:
            raise PackError("absolute lacks layout keys")
        if int(flat.numel()) != numel:
            raise PackError(f"absolute numel {flat.numel()} != {numel}")
        return flat.clone()
    # Raw bytes: the dtype follows from the length (2 bytes/element bf16, 4 fp32),
    # unambiguous and independent of the process environment or the layout's
    # class annotations; a classed layout must agree with it.
    if len(blob) == numel * 2:
        dtype = torch.bfloat16
    elif len(blob) == numel * 4:
        dtype = torch.float32
    else:
        raise PackError(f"absolute has {len(blob)} bytes, expected {numel * 2} (bf16) or {numel * 4} (fp32)")
    expected = wire_dtype_of(layout) if getattr(layout, "class_of", None) is not None else dtype
    if expected is not dtype and getattr(layout, "class_of", None) is not None:
        raise PackError(f"absolute is {dtype} but the layout classes say {expected}")
    if dtype is torch.bfloat16:
        return torch.frombuffer(bytearray(blob), dtype=torch.int16).view(torch.bfloat16).clone()
    return torch.frombuffer(bytearray(blob), dtype=dtype).clone()


def tensor_bytes(flat) -> bytes:
    """Raw bytes of a flat publication: bf16 (the trunk's wire dtype), or the
    fp32 bytes verbatim for an fp32 vector (r35 quantile router family)."""
    import torch

    t = flat.detach().contiguous()
    if t.dtype is torch.float32:
        return t.numpy().tobytes()
    return t.to(torch.bfloat16).view(torch.int16).numpy().tobytes()


# --------------------------------------------------------------------------- build


# A keyframe head that advances between the listing and its fetch loses its superseded blob at once
# (the head store collects it at upsert), so the fetch answers "not found" for a moment. The builder
# waits, re-lists that key and fetches its NEW head instead of failing the key (start023 2026-09-10:
# every hourly compact export failed 1-4 times on 1-10 such races once fold waves became frequent).
VANISHED_HEAD_RETRIES = 4
VANISHED_HEAD_BACKOFF_S = 0.5


@dataclass
class BuildLimits:
    workers: int = 4
    max_bytes_per_s: float = 0.0
    disk_reserve_bytes: int = 0
    disk_usage: Callable[[str], object] = shutil.disk_usage


@dataclass
class BuildResult:
    pack_id: str
    manifest: dict
    directory: Path
    bytes_fetched: int = 0
    seconds: float = 0.0


def _estimate_bytes(layouts: Mapping[int, object], heads: Sequence[HeadItem]) -> int:
    trunk = sum(int(getattr(layout, "numel")) * 2 for layout in layouts.values())
    experts = sum(int(h.nbytes) for h in heads if h.has_frame)
    return trunk + experts + (1 << 20)


def check_disk(root: Path, needed: int, *, reserve: int, disk_usage=shutil.disk_usage) -> None:
    usage = disk_usage(str(root))
    free = int(getattr(usage, "free", 0))
    if free - int(needed) < int(reserve):
        raise PackDiskError(f"disk reserve violated: free={free} needed={needed} reserve={reserve}")


def build_pack(
    *, root: Path, run_id: str, generation: str, sequence: int, layouts: Mapping[int, object],
    trunk_source: TrunkSource | None, head_source, wire_keys: Sequence[str], genesis_pub: Callable[[int], object] | None,
    install_fn, digest_fn, limits: BuildLimits | None = None, indexer: Mapping | None = None,
    producer: Mapping | None = None, model_config_sha256: str = "", clock: Callable[[], float] = time.time,
    log=print,
) -> BuildResult:
    """Assemble one pack into ``root/.tmp-<nonce>/`` (the caller publishes
    it). Every trunk fragment is replay-verified; every expert frame is
    head-verified; the inventory records what was NOT packed and why.
    Raises PackError / PackDiskError (the temp dir is removed)."""
    import torch  # noqa: F401 - the builder is a torch path

    limits = limits or BuildLimits()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    limiter = RateLimiter(limits.max_bytes_per_s)
    fetched = {"bytes": 0}
    lock = threading.Lock()

    def note(nbytes: int) -> None:
        with lock:
            fetched["bytes"] += int(nbytes)

    # -- inventory first (metadata only) so the disk estimate is honest
    heads: dict[str, HeadItem] = {}
    listing_error = ""
    if head_source is not None:
        try:
            heads = {h.wire_key: h for h in head_source.list_heads(None)}
        except Exception as exc:  # noqa: BLE001 - the pack records the failure; experts unpacked
            listing_error = f"{type(exc).__name__}: {exc}"
    store_live = any(h.has_frame for h in heads.values())
    inventory = {"expected": len(wire_keys), "with_frame": [], "tail_only": [], "stale": [],
                 "never_published": [], "unproven": [], "store_live": store_live,
                 "frontier_step_max": max((h.source_step for h in heads.values() if h.has_frame), default=-1),
                 "listing_error": listing_error}
    to_fetch: list[HeadItem] = []
    for key in wire_keys:
        head = heads.get(key)
        if head is None:
            (inventory["never_published"] if store_live else inventory["unproven"]).append(key)
        elif not head.has_frame:
            inventory["tail_only"].append(key)
            to_fetch.append(head)
        elif head.stale:
            inventory["stale"].append(key)
            to_fetch.append(head)
        else:
            inventory["with_frame"].append(key)
            to_fetch.append(head)
    check_disk(root, _estimate_bytes(layouts, to_fetch), reserve=limits.disk_reserve_bytes, disk_usage=limits.disk_usage)

    tmp = root / (_TMP_PREFIX + secrets.token_hex(8))
    tmp.mkdir()
    try:
        (tmp / "trunk").mkdir()
        (tmp / "experts").mkdir()
        trunk: dict[str, dict] = {}
        bootstrap_fragments = 0

        def one_fragment(p: int) -> None:
            nonlocal bootstrap_fragments
            layout = layouts[p]
            head_version, head_digest = (0, "") if trunk_source is None else trunk_source.head(p)
            if _head_is_unknown(head_version, head_digest):
                if genesis_pub is None:
                    raise PackError(f"fragment {p}: no publication and no genesis source")
                flat = genesis_pub(p)
                version, digest = 0, str(digest_fn(flat, layout))
                with lock:
                    bootstrap_fragments += 1
            else:
                flat, version, digest = _replay_trunk(trunk_source, layout, p, install_fn=install_fn,
                                                      digest_fn=digest_fn, limiter=limiter, note_bytes=note)
            data = tensor_bytes(flat)
            rel = f"trunk/f{p}.bin"
            _write_fsync(tmp / rel, data)
            with lock:
                trunk[str(p)] = {"version": int(version), "digest": digest, "path": rel,
                                 "sha256": sha256_bytes(data), "nbytes": len(data)}

        experts: dict[str, dict] = {}
        failed: dict[str, str] = {}
        relisted: dict[str, int] = {}

        def one_head(head: HeadItem) -> None:
            try:
                # A fold in flight shows up two ways: the superseded blob is already collected (the fetch
                # answers not-found) or the materialized frame still trails the committed tail (stale).
                # Both settle within a fold; back off, re-list the key and fetch its CURRENT head.
                # the newest version ever listed for this key is the floor a fetch must reach, even when a re-list
                # shows only a tail (no frame yet): a lagging fetch never passes against an older listing
                floor = max(head.head_tuple, head.tail_tuple)
                for attempt in range(VANISHED_HEAD_RETRIES + 1):
                    found = head_source.fetch_head(head.wire_key)
                    if found is not None:
                        served, payload = found
                        limiter.account(len(payload))
                        note(len(payload))
                        verify_keyframe_frame(payload, served, run_id=run_id)
                        if not (served.stale or served.head_tuple < floor):
                            break
                    if attempt == VANISHED_HEAD_RETRIES:
                        raise PackError("head vanished between list and fetch" if found is None
                                        else "materialized head behind listed committed tail")
                    time.sleep(VANISHED_HEAD_BACKOFF_S * (2 ** attempt))
                    fresh = [it for it in head_source.list_heads([head.wire_key]) if it.wire_key == head.wire_key]
                    if fresh:
                        floor = max(floor, fresh[0].tail_tuple, *((fresh[0].head_tuple,) if fresh[0].has_frame else ()))
                    if fresh and fresh[0].has_frame:
                        head = fresh[0]  # the checks now bind the fetch to the CURRENT listing
                    with lock:
                        relisted[head.wire_key] = attempt + 1
                if served.head_tuple == head.head_tuple and head.has_frame and served.state_checksum != head.state_checksum:
                    raise PackError("head checksum changed at the same version")
                check_disk(root, len(payload), reserve=limits.disk_reserve_bytes, disk_usage=limits.disk_usage)
                rel = f"experts/{head.wire_key}.frame"
                _write_fsync(tmp / rel, payload)
                with lock:
                    experts[head.wire_key] = {
                        "base_version": int(served.base_version), "scale_version": int(served.scale_version),
                        "writer_term": int(served.writer_term), "state_checksum": str(served.state_checksum),
                        "membership_epoch": int(served.membership_epoch), "source_step": int(served.source_step),
                        "cid": str(served.cid), "path": rel, "sha256": sha256_bytes(payload), "nbytes": len(payload),
                    }
            except PackDiskError:
                raise
            except Exception as exc:  # noqa: BLE001 - per-key failure recorded; the key is NOT packed
                with lock:
                    failed[head.wire_key] = f"{type(exc).__name__}: {str(exc)[:120]}"

        with _mesh_threads.ThreadPoolExecutor(max_workers=limits.workers, thread_name_prefix="pack-build") as pool:
            for _ in pool.map(one_fragment, sorted(int(p) for p in layouts)):
                pass
            for _ in pool.map(one_head, to_fetch):
                pass
        inventory["fetch_failed"] = dict(sorted(failed.items()))
        inventory["relisted"] = dict(sorted(relisted.items()))
        inventory["with_frame"] = sorted(experts)
        inventory["tail_only"] = [k for k in inventory["tail_only"] if k not in experts]
        inventory["stale"] = [k for k in inventory["stale"] if k not in experts]
        inventory["complete"] = not (listing_error or failed or inventory["tail_only"] or
                                      inventory["stale"] or inventory["unproven"])
        versions = [row["version"] for row in trunk.values()]
        bootstrap = bootstrap_fragments == len(layouts) and not experts
        manifest = {
            "schema": PACK_SCHEMA, "run_id": str(run_id), "generation": str(generation), "sequence": int(sequence),
            "created_at": float(clock()), "bootstrap": bool(bootstrap),
            "layout_sha256": layout_sha256(layouts), "model_config_sha256": str(model_config_sha256 or ""),
            "trunk": dict(sorted(trunk.items(), key=lambda kv: int(kv[0]))),
            "experts": dict(sorted(experts.items())),
            "expert_inventory": {k: (sorted(v) if isinstance(v, list) else v) for k, v in inventory.items()},
            "indexer": dict(indexer or {}) or None,
            "committed_state": {"trunk_version_min": min(versions) if versions else 0,
                                "trunk_version_max": max(versions) if versions else 0,
                                "expert_source_step_max": max((r["source_step"] for r in experts.values()), default=-1),
                                "expert_frames": len(experts), "bootstrap_fragments": bootstrap_fragments},
            "producer": dict(producer or {}),
        }
        files = {row["path"]: row["sha256"] for row in list(trunk.values()) + list(experts.values())}
        manifest["content_sha256"] = doc_sha256(files)
        manifest_bytes = canonical_json(manifest)
        manifest["manifest_sha256"] = sha256_bytes(manifest_bytes)
        _write_fsync(tmp / MANIFEST_NAME, canonical_json(manifest))
        _fsync_dir(tmp / "trunk")
        _fsync_dir(tmp / "experts")
        _fsync_dir(tmp)
        pack_id = f"{generation}-{int(sequence):06d}-{manifest['manifest_sha256'][:12]}"
        result = BuildResult(pack_id=pack_id, manifest=manifest, directory=tmp, bytes_fetched=fetched["bytes"],
                             seconds=time.monotonic() - started)
        log("pack_build=" + json.dumps({"pack_id": pack_id, "trunk": len(trunk), "experts": len(experts),
                                        "never_published": len(inventory["never_published"]),
                                        "unproven": len(inventory["unproven"]), "tail_only": len(inventory["tail_only"]),
                                        "stale": len(inventory["stale"]), "fetch_failed": len(failed), "relisted": len(relisted),
                                        "bootstrap": bootstrap, "bytes": fetched["bytes"],
                                        "seconds": round(result.seconds, 1)}, sort_keys=True), flush=True)
        return result
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _write_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- store / pointer


def pack_manifest_sha256(manifest: Mapping) -> str:
    doc = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_bytes(canonical_json(doc))


def validate_manifest_document(manifest: Mapping, *, run_id: str | None = None, generation: str | None = None) -> dict:
    """Structural + identity validation of a manifest (no file access)."""
    if not isinstance(manifest, dict) or manifest.get("schema") != PACK_SCHEMA:
        raise PackError("pack manifest schema mismatch")
    for name in ("run_id", "generation", "layout_sha256", "manifest_sha256", "content_sha256"):
        if not isinstance(manifest.get(name), str) or not manifest[name]:
            raise PackError(f"pack manifest missing {name}")
    if type(manifest.get("sequence")) is not int or manifest["sequence"] < 0:
        raise PackError("pack manifest sequence invalid")
    if pack_manifest_sha256(manifest) != manifest["manifest_sha256"]:
        raise PackError("pack manifest sha256 mismatch (corrupted or edited)")
    if run_id is not None and manifest["run_id"] != str(run_id):
        raise PackGenerationError(f"pack belongs to run {manifest['run_id']!r}, expected {run_id!r}")
    if generation is not None and manifest["generation"] != str(generation):
        raise PackGenerationError(f"pack belongs to generation {manifest['generation']!r}, expected {generation!r}")
    if not isinstance(manifest.get("trunk"), dict) or not isinstance(manifest.get("experts"), dict):
        raise PackError("pack manifest trunk/experts must be mappings")
    files = {row["path"]: row["sha256"] for row in list(manifest["trunk"].values()) + list(manifest["experts"].values())}
    if doc_sha256(files) != manifest["content_sha256"]:
        raise PackError("pack manifest content sha256 mismatch")
    return dict(manifest)


class PackStore:
    """The producer root on disk: packs, pointer, temp cleanup, retention,
    in-flight download registry (``PackServer`` reports into it)."""

    def __init__(self, root: Path, *, run_id: str, generation: str, clock: Callable[[], float] = time.time) -> None:
        self.root = Path(root)
        self.run_id = str(run_id)
        self.generation = str(generation)
        self.clock = clock
        self._inflight: dict[str, int] = {}
        self._inflight_lock = threading.Lock()
        (self.root / PACKS_DIR).mkdir(parents=True, exist_ok=True)

    # -- pointer ----------------------------------------------------------
    def pointer_path(self) -> Path:
        return self.root / POINTER_NAME

    def read_pointer(self) -> dict | None:
        path = self.pointer_path()
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def pack_dir(self, pack_id: str) -> Path:
        if "/" in pack_id or pack_id.startswith("."):
            raise PackError("invalid pack id")
        return self.root / PACKS_DIR / pack_id

    def load_manifest(self, pack_id: str) -> dict:
        path = self.pack_dir(pack_id) / MANIFEST_NAME
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise PackError(f"pack {pack_id}: manifest unreadable: {exc}") from exc

    def validate_pack(self, pack_id: str, *, verify_blobs: bool = False) -> dict:
        """The pack on disk: manifest sha + identity, every listed file
        present with its size (sha256 when ``verify_blobs``)."""
        manifest = validate_manifest_document(self.load_manifest(pack_id), run_id=self.run_id, generation=self.generation)
        directory = self.pack_dir(pack_id)
        for row in list(manifest["trunk"].values()) + list(manifest["experts"].values()):
            path = directory / row["path"]
            if not path.is_file():
                raise PackError(f"pack {pack_id}: missing {row['path']}")
            if path.stat().st_size != int(row["nbytes"]):
                raise PackError(f"pack {pack_id}: size mismatch for {row['path']}")
            if verify_blobs and sha256_file(path) != row["sha256"]:
                raise PackError(f"pack {pack_id}: sha256 mismatch for {row['path']}")
        return manifest

    def validate_pointer(self, pointer: Mapping | None = None, *, verify_blobs: bool = False) -> tuple[dict, dict]:
        """(pointer, manifest) when the pointer names a valid pack of THIS
        run/generation; raises PackError / PackGenerationError otherwise."""
        pointer = self.read_pointer() if pointer is None else pointer
        if not isinstance(pointer, dict) or pointer.get("schema") != POINTER_SCHEMA:
            raise PackError("no valid pack pointer")
        if pointer.get("run_id") != self.run_id or pointer.get("generation") != self.generation:
            raise PackGenerationError("pointer belongs to another run/generation")
        manifest = self.validate_pack(str(pointer.get("pack_id", "")), verify_blobs=verify_blobs)
        if manifest["manifest_sha256"] != pointer.get("manifest_sha256"):
            raise PackError("pointer manifest sha256 does not match the pack")
        return dict(pointer), manifest

    def quarantine_pointer(self, reason: str) -> Path | None:
        path = self.pointer_path()
        if not path.exists():
            return None
        target = self.root / (_QUARANTINE_PREFIX + f"{int(self.clock())}-{secrets.token_hex(3)}")
        os.replace(path, target)
        _fsync_dir(self.root)
        try:
            (target.with_suffix(target.suffix + ".reason")).write_text(str(reason) + "\n")
        except OSError:
            pass
        return target

    # -- publication ------------------------------------------------------
    def publish(self, build: BuildResult, *, producer_incarnation: str) -> dict:
        """Rename the built temp dir into packs/ and replace the pointer
        (both fsynced); the previous pointer stands until the last rename."""
        target = self.pack_dir(build.pack_id)
        if target.exists():
            raise PackError(f"pack {build.pack_id} already exists")
        os.replace(build.directory, target)
        _fsync_dir(target.parent)
        manifest = self.validate_pack(build.pack_id)
        pointer = {"schema": POINTER_SCHEMA, "run_id": self.run_id, "generation": self.generation,
                   "pack_id": build.pack_id, "sequence": int(manifest["sequence"]),
                   "manifest_sha256": manifest["manifest_sha256"], "published_at": float(self.clock()),
                   "producer_incarnation": str(producer_incarnation), "bootstrap": bool(manifest.get("bootstrap"))}
        atomic_write_bytes(self.pointer_path(), canonical_json(pointer))
        return pointer

    # -- retention --------------------------------------------------------
    def note_download(self, pack_id: str, delta: int) -> None:
        with self._inflight_lock:
            count = self._inflight.get(pack_id, 0) + int(delta)
            if count <= 0:
                self._inflight.pop(pack_id, None)
            else:
                self._inflight[pack_id] = count

    def inflight(self, pack_id: str) -> int:
        with self._inflight_lock:
            return int(self._inflight.get(pack_id, 0))

    def list_packs(self) -> list[str]:
        return sorted(p.name for p in (self.root / PACKS_DIR).iterdir() if p.is_dir())

    def clean_temporaries(self) -> int:
        removed = 0
        for path in self.root.iterdir():
            if path.is_dir() and path.name.startswith(_TMP_PREFIX):
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        return removed

    def prune(self, *, keep: int, grace_s: float, current: str | None) -> list[str]:
        """Remove superseded packs beyond ``keep`` (newest first), never the
        current one, never one younger than ``grace_s`` (its published or
        created time), never one with an in-flight download."""
        packs = []
        for pack_id in self.list_packs():
            if pack_id == current:
                continue
            try:
                manifest = self.load_manifest(pack_id)
                created = float(manifest.get("created_at", 0.0))
                sequence = int(manifest.get("sequence", -1))
            except PackError:
                created, sequence = 0.0, -1
            packs.append((sequence, created, pack_id))
        packs.sort(reverse=True)
        removed = []
        now = float(self.clock())
        for index, (_sequence, created, pack_id) in enumerate(packs):
            if index < int(keep):
                continue
            if now - created < float(grace_s):
                continue
            if self.inflight(pack_id) > 0:
                continue
            shutil.rmtree(self.pack_dir(pack_id), ignore_errors=True)
            removed.append(pack_id)
        if removed:
            _fsync_dir(self.root / PACKS_DIR)
        return removed


# --------------------------------------------------------------------------- publisher (fenced, durable)


class PackPublisher:
    """ONE publisher per root (flock), durable state, generation-fenced.

    ``sources()`` -> dict(trunk_source=, head_source=, genesis_pub=,
    wire_keys=, layouts=, indexer=, frontier=) is called at every cycle so a
    relay restart or a moved home is picked up; ``frontier`` (optional:
    ``() -> max home version``) feeds the lag in ``status``.
    """

    def __init__(self, cfg: ProducerConfig, *, sources: Callable[[], dict], install_fn, digest_fn,
                 clock: Callable[[], float] = time.time, live_generation: Callable[[], str] | None = None,
                 log=print, disk_usage=shutil.disk_usage, supervised: bool | None = None, unit: str = "") -> None:
        self.cfg = cfg
        self.sources = sources
        self.install_fn = install_fn
        self.digest_fn = digest_fn
        self.clock = clock
        self.live_generation = live_generation
        self.log = log
        self.disk_usage = disk_usage
        self.store = PackStore(cfg.root, run_id=cfg.run_id, generation=cfg.generation, clock=clock)
        self.incarnation = f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(4)}"
        self.supervised = bool(os.environ.get("INVOCATION_ID")) if supervised is None else bool(supervised)
        self.unit = str(unit)
        self._lock_file = None
        self.state: dict = {}
        self.current: dict | None = None      # validated pointer
        self.current_manifest: dict | None = None
        self.last_heartbeat = 0.0
        self.last_error = ""
        self.frontier_version: int | None = None
        self._lock = threading.Lock()
        self.cycles = 0

    # -- lifecycle --------------------------------------------------------
    def acquire(self) -> None:
        path = Path(self.cfg.root)
        path.mkdir(parents=True, exist_ok=True)
        self._lock_file = open(path / LOCK_NAME, "a+")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PackError("another pack publisher owns this root") from exc
        self._load_state()
        self.recover()

    def release(self) -> None:
        if self._lock_file is not None:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

    def _state_path(self) -> Path:
        return Path(self.cfg.root) / STATE_NAME

    def _load_state(self) -> None:
        path = self._state_path()
        state = {}
        if path.exists():
            try:
                state = json.loads(path.read_text())
            except (OSError, ValueError):
                state = {}
        if state.get("schema") != STATE_SCHEMA:
            state = {"schema": STATE_SCHEMA, "run_id": self.cfg.run_id, "generation": self.cfg.generation,
                     "sequence": 0, "last_published": None, "failures": 0, "consecutive_failures": 0,
                     "last_error": "", "last_attempt_at": 0.0, "incarnations": []}
        if state.get("run_id") != self.cfg.run_id or state.get("generation") != self.cfg.generation:
            raise PackGenerationError(
                f"producer state at {path} belongs to run {state.get('run_id')!r} generation "
                f"{state.get('generation')!r}; this producer is bound to {self.cfg.run_id!r} / {self.cfg.generation!r}"
            )
        state.setdefault("incarnations", [])
        state["incarnations"] = (state["incarnations"] + [self.incarnation])[-8:]
        self.state = state
        self._save_state()

    def _save_state(self) -> None:
        atomic_write_bytes(self._state_path(), canonical_json(self.state))

    def recover(self) -> None:
        """After a restart / relocation: drop temporaries, keep a valid
        pointer serving, quarantine an invalid one (never serve it)."""
        removed = self.store.clean_temporaries()
        try:
            pointer, manifest = self.store.validate_pointer()
            self.current, self.current_manifest = pointer, manifest
            self.log("pack_recover=" + json.dumps({"pack_id": pointer["pack_id"], "sequence": pointer["sequence"],
                                                   "temporaries_removed": removed}, sort_keys=True), flush=True)
        except PackError as exc:
            quarantined = self.store.quarantine_pointer(str(exc))
            self.current, self.current_manifest = None, None
            self.log("pack_recover=" + json.dumps({"pointer": "quarantined" if quarantined else "absent",
                                                   "reason": str(exc), "temporaries_removed": removed},
                                                  sort_keys=True), flush=True)

    # -- generation fence -------------------------------------------------
    def _generation_ok(self) -> str:
        if self.live_generation is None:
            return ""
        try:
            live = str(self.live_generation() or "").strip()
        except Exception as exc:  # noqa: BLE001 - unknown generation = do not publish
            return f"live generation unreadable: {exc}"
        if live != self.cfg.generation:
            return f"generation_changed: live={live!r} bound={self.cfg.generation!r}"
        return ""

    # -- one cycle --------------------------------------------------------
    def heartbeat(self) -> None:
        self.last_heartbeat = float(self.clock())
        try:
            atomic_write_bytes(Path(self.cfg.root) / HEARTBEAT_NAME,
                               canonical_json({"at": self.last_heartbeat, "incarnation": self.incarnation}))
        except OSError:
            pass

    def cycle(self) -> dict | None:
        """Build + publish one pack; returns the new pointer or None. Never
        raises on a build failure (recorded); raises PackGenerationError on
        a generation change (the caller stops)."""
        self.cycles += 1
        self.heartbeat()
        fence = self._generation_ok()
        if fence:
            self.last_error = fence
            self.state["last_error"] = fence
            self._save_state()
            self.log("pack_publish=REFUSED " + json.dumps({"reason": fence}, sort_keys=True), flush=True)
            raise PackGenerationError(fence)
        self.state["last_attempt_at"] = float(self.clock())
        sequence = int(self.state.get("sequence", 0)) + 1
        try:
            src = self.sources()
            frontier = src.get("frontier")
            if callable(frontier):
                try:
                    self.frontier_version = int(frontier())
                except Exception:  # noqa: BLE001 - lag unknown, reported as such
                    self.frontier_version = None
            build = build_pack(
                root=Path(self.cfg.root), run_id=self.cfg.run_id, generation=self.cfg.generation, sequence=sequence,
                layouts=src["layouts"], trunk_source=src.get("trunk_source"), head_source=src.get("head_source"),
                wire_keys=list(src.get("wire_keys", ())), genesis_pub=src.get("genesis_pub"),
                install_fn=self.install_fn, digest_fn=self.digest_fn,
                limits=BuildLimits(workers=self.cfg.workers, max_bytes_per_s=self.cfg.max_bytes_per_s,
                                   disk_reserve_bytes=self.cfg.disk_reserve_bytes, disk_usage=self.disk_usage),
                indexer=src.get("indexer"), model_config_sha256=self.cfg.model_config_sha256,
                producer={"host": socket.gethostname(), "incarnation": self.incarnation,
                          "source_sha256": self.cfg.source_sha256, "config_sha256": self.cfg.config_sha256},
                clock=self.clock, log=self.log,
            )
            with self._lock:
                pointer = self.store.publish(build, producer_incarnation=self.incarnation)
                self.current, self.current_manifest = pointer, build.manifest
                self.state.update({"sequence": sequence, "last_published": dict(pointer), "consecutive_failures": 0,
                                   "last_error": ""})
                self._save_state()
            self.last_error = ""
            removed = self.store.prune(keep=self.cfg.retention_keep, grace_s=self.cfg.prune_grace_s,
                                       current=pointer["pack_id"])
            self.log("pack_publish=" + json.dumps({"pack_id": pointer["pack_id"], "sequence": sequence,
                                                   "bootstrap": pointer["bootstrap"], "pruned": removed,
                                                   "bytes": build.bytes_fetched,
                                                   "seconds": round(build.seconds, 1)}, sort_keys=True), flush=True)
            return pointer
        except PackGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed cycle keeps the last valid pack
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            with self._lock:
                self.state["failures"] = int(self.state.get("failures", 0)) + 1
                self.state["consecutive_failures"] = int(self.state.get("consecutive_failures", 0)) + 1
                self.state["last_error"] = self.last_error
                self._save_state()
            self.store.clean_temporaries()
            self.log("pack_publish=FAILED " + json.dumps({"reason": self.last_error, "sequence": sequence,
                                                          "consecutive_failures": self.state["consecutive_failures"]},
                                                         sort_keys=True), flush=True)
            return None

    # -- status -----------------------------------------------------------
    def status(self) -> dict:
        now = float(self.clock())
        pointer = self.current
        manifest = self.current_manifest or {}
        published_at = float(pointer["published_at"]) if pointer else None
        pack_version = int(manifest.get("committed_state", {}).get("trunk_version_max", -1)) if manifest else None
        lag = None
        if pack_version is not None and self.frontier_version is not None:
            lag = max(0, int(self.frontier_version) - int(pack_version))
        return {
            "schema": STATUS_SCHEMA, "run_id": self.cfg.run_id, "generation": self.cfg.generation,
            "incarnation": self.incarnation, "now": now, "heartbeat_at": self.last_heartbeat,
            "heartbeat_age_s": None if not self.last_heartbeat else now - self.last_heartbeat,
            "download_available": pointer is not None,
            "pack_id": pointer["pack_id"] if pointer else None, "sequence": pointer["sequence"] if pointer else None,
            "bootstrap": bool(pointer.get("bootstrap")) if pointer else None,
            "last_publication_at": published_at, "pack_age_s": None if published_at is None else now - published_at,
            "pack_trunk_version": pack_version, "frontier_trunk_version": self.frontier_version, "version_lag": lag,
            "max_age_s": self.cfg.max_age_s, "max_trunk_lag_versions": self.cfg.max_trunk_lag_versions,
            "heartbeat_max_age_s": self.cfg.heartbeat_max_age_s,
            "failures": int(self.state.get("failures", 0)),
            "consecutive_failures": int(self.state.get("consecutive_failures", 0)),
            "last_error": self.last_error, "cycles": self.cycles,
            "expert_frames": int(manifest.get("committed_state", {}).get("expert_frames", 0)) if manifest else 0,
            "never_published": len(manifest.get("expert_inventory", {}).get("never_published", [])) if manifest else 0,
            "service": {"supervised": self.supervised, "unit": self.unit},
            "identity": {"source_sha256": self.cfg.source_sha256, "config_sha256": self.cfg.config_sha256,
                         "model_config_sha256": self.cfg.model_config_sha256},
        }


def admission_block_reason(status: Mapping | None, *, now: float, run_id: str | None = None,
                            generation: str | None = None, max_age_s: float | None = None,
                            max_trunk_lag_versions: int | None = None, heartbeat_max_age_s: float | None = None) -> str | None:
    """The coordinator's pack gate over a producer status document: None =
    admissions may proceed; else the visible refusal reason."""
    if not isinstance(status, dict) or status.get("schema") != STATUS_SCHEMA:
        return "producer_status_unavailable"
    if run_id is not None and status.get("run_id") != run_id:
        return f"producer_run_mismatch:{status.get('run_id')}"
    if generation is not None and status.get("generation") != generation:
        return f"producer_generation_mismatch:{status.get('generation')}"
    if not status.get("download_available"):
        return "pack_download_unavailable:" + str(status.get("last_error") or "no valid pointer")
    max_age = float(status.get("max_age_s", 0.0) if max_age_s is None else max_age_s)
    published = status.get("last_publication_at")
    if published is None:
        return "pack_never_published"
    age = float(now) - float(published)
    if max_age > 0 and age > max_age:
        return f"pack_stale:age={age:.0f}s>max={max_age:.0f}s"
    hb_max = float(status.get("heartbeat_max_age_s", 0.0) if heartbeat_max_age_s is None else heartbeat_max_age_s)
    hb = status.get("heartbeat_at")
    if hb_max > 0 and (not hb or float(now) - float(hb) > hb_max):
        return f"producer_heartbeat_stale:max={hb_max:.0f}s"
    lag_max = int(status.get("max_trunk_lag_versions", 0) if max_trunk_lag_versions is None else max_trunk_lag_versions)
    lag = status.get("version_lag")
    if lag is not None and int(lag) > lag_max:
        return f"pack_version_lag:{int(lag)}>max={lag_max}"
    return None


# --------------------------------------------------------------------------- serving


class PackServer:
    """Tiny HTTP server over the producer root: ``/latest``, ``/status``,
    ``/healthz``, ``/packs/<id>/manifest.json``, ``/packs/<id>/<blob>``.
    Blob downloads register with the store for in-flight retention
    protection. Never serves a pack the pointer does not name unless the
    pack validates (the pointer's pack and retained superseded packs)."""

    def __init__(self, publisher: PackPublisher, *, bind: str = "127.0.0.1", port: int = 0) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        publisher_ref = publisher
        store = publisher.store

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # noqa: D401 - quiet
                return

            def _json(self, code: int, doc) -> None:
                body = canonical_json(doc)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/healthz":
                    ok = publisher_ref.current is not None
                    body = b"ok\n" if ok else b"no pack\n"
                    self.send_response(200 if ok else 503)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/status":
                    return self._json(200, publisher_ref.status())
                if path == "/latest":
                    if publisher_ref.current is None:
                        return self._json(503, {"error": "no valid pack", "reason": publisher_ref.last_error})
                    return self._json(200, publisher_ref.current)
                if path.startswith("/packs/"):
                    parts = path[len("/packs/"):].split("/", 1)
                    if len(parts) != 2 or not parts[0] or ".." in path:
                        return self._json(404, {"error": "not found"})
                    pack_id, rel = parts
                    try:
                        directory = store.pack_dir(pack_id)
                    except PackError:
                        return self._json(404, {"error": "not found"})
                    target = (directory / rel).resolve()
                    if not str(target).startswith(str(directory.resolve()) + os.sep) or not target.is_file():
                        return self._json(404, {"error": "not found"})
                    size = target.stat().st_size
                    store.note_download(pack_id, +1)
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(size))
                        self.end_headers()
                        with open(target, "rb") as f:
                            shutil.copyfileobj(f, self.wfile, length=1 << 20)
                    finally:
                        store.note_download(pack_id, -1)
                    return
                return self._json(404, {"error": "not found"})

        self.httpd = _mesh_threads.ThreadingHTTPServer((bind, int(port)), Handler)
        self.httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "PackServer":
        self._thread = _mesh_threads.Thread(target=self.httpd.serve_forever, name="pack-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# --------------------------------------------------------------------------- consumer


def http_fetch(url: str, *, timeout_s: float = 60.0, sink=None, limiter: RateLimiter | None = None) -> bytes:
    """GET ``url``; streams into ``sink`` (a writable) when given, else
    returns the body. Raises PackError on a non-200."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310 - producer endpoint
            if response.status != 200:
                raise PackError(f"{url}: HTTP {response.status}")
            if sink is None:
                data = response.read()
                if limiter is not None:
                    limiter.account(len(data))
                return data
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                if limiter is not None:
                    limiter.account(len(chunk))
                sink.write(chunk)
            return b""
    except urllib.error.HTTPError as exc:
        raise PackError(f"{url}: HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise PackError(f"{url}: {exc}") from exc


def validate_pointer(pointer: Mapping, *, run_id: str, generation: str, now: float, max_age_s: float) -> dict:
    if not isinstance(pointer, dict) or pointer.get("schema") != POINTER_SCHEMA:
        raise PackError("pack pointer schema mismatch")
    if pointer.get("run_id") != str(run_id):
        raise PackGenerationError(f"pack pointer names run {pointer.get('run_id')!r}, expected {run_id!r}")
    if pointer.get("generation") != str(generation):
        raise PackGenerationError(f"pack pointer names generation {pointer.get('generation')!r}, expected {generation!r}")
    for name in ("pack_id", "manifest_sha256"):
        if not isinstance(pointer.get(name), str) or not pointer[name]:
            raise PackError(f"pack pointer missing {name}")
    age = float(now) - float(pointer.get("published_at", 0.0))
    if max_age_s > 0 and age > float(max_age_s):
        raise PackError(f"pack pointer stale: age {age:.0f}s > {max_age_s:.0f}s")
    return dict(pointer)


def validate_manifest_for_join(manifest: Mapping, *, run_id: str, generation: str, layout_sha256_expected: str,
                               model_config_sha256: str | None, wire_keys: Sequence[str],
                               fragment_ids: Sequence[int]) -> dict:
    """Completeness + identity before a joiner uses a pack: run, generation,
    layout digest, model config digest (when the joiner has one), every
    fragment present, every routed key either packed or in the PROVEN
    never-published set (tail-only / stale / unproven / failed keys mean
    the pack is INCOMPLETE for that key -- the relay frontier serves it)."""
    manifest = validate_manifest_document(manifest, run_id=run_id, generation=generation)
    if manifest["layout_sha256"] != str(layout_sha256_expected):
        raise PackError("pack layout digest does not match this model's fragment layouts")
    if model_config_sha256 and manifest.get("model_config_sha256") and manifest["model_config_sha256"] != model_config_sha256:
        raise PackError("pack model config digest does not match this trainer")
    missing = [str(p) for p in fragment_ids if str(int(p)) not in manifest["trunk"]]
    if missing:
        raise PackError(f"pack lacks trunk fragments {missing[:8]}")
    inventory = manifest.get("expert_inventory", {})
    never = set(inventory.get("never_published", []))
    incomplete = [k for k in wire_keys if k not in manifest["experts"] and k not in never]
    manifest = dict(manifest)
    manifest["_incomplete_keys"] = incomplete
    return manifest


class DownloadedPack:
    """A pack on the joiner's disk (cache dir), verified file by file."""

    def __init__(self, directory: Path, manifest: dict) -> None:
        self.directory = Path(directory)
        self.manifest = manifest

    def trunk_row(self, fragment_id: int) -> dict | None:
        return self.manifest["trunk"].get(str(int(fragment_id)))

    def trunk_bytes(self, fragment_id: int) -> bytes:
        row = self.trunk_row(fragment_id)
        if row is None:
            raise PackError(f"pack lacks fragment {fragment_id}")
        return (self.directory / row["path"]).read_bytes()

    def expert_row(self, wire_key: str) -> dict | None:
        return self.manifest["experts"].get(str(wire_key))

    def expert_bytes(self, wire_key: str) -> bytes:
        row = self.expert_row(wire_key)
        if row is None:
            raise PackError(f"pack lacks expert {wire_key}")
        return (self.directory / row["path"]).read_bytes()


def download_pack(base_url: str, pointer: Mapping, cache_dir: Path, *, fetch=http_fetch, max_bytes_per_s: float = 0.0,
                  timeout_s: float = 600.0, log=print, verify_manifest: Callable[[dict], dict] | None = None) -> DownloadedPack:
    """Fetch manifest + every file into ``cache_dir/<pack_id>/``, verifying
    each sha256 (a mismatch or a short file raises PackError; the partial
    download is removed). Files already present with the right sha are
    kept (a slow download resumes)."""
    pack_id = str(pointer["pack_id"])
    base = base_url.rstrip("/") + f"/packs/{pack_id}/"
    directory = Path(cache_dir) / pack_id
    directory.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(max_bytes_per_s)
    raw = fetch(base + MANIFEST_NAME, timeout_s=timeout_s, limiter=limiter)
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        raise PackError("pack manifest is not JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("manifest_sha256") != pointer.get("manifest_sha256"):
        raise PackError("downloaded manifest does not match the pointer")
    manifest = validate_manifest_document(manifest) if verify_manifest is None else verify_manifest(manifest)
    (directory / MANIFEST_NAME).write_bytes(raw)
    total = 0
    started = time.monotonic()
    rows = list(manifest["trunk"].values()) + list(manifest["experts"].values())
    for row in rows:
        target = directory / row["path"]
        if target.is_file() and target.stat().st_size == int(row["nbytes"]) and sha256_file(target) == row["sha256"]:
            total += int(row["nbytes"])
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        try:
            with open(tmp, "wb") as sink:
                fetch(base + row["path"], timeout_s=timeout_s, sink=sink, limiter=limiter)
            if tmp.stat().st_size != int(row["nbytes"]) or sha256_file(tmp) != row["sha256"]:
                raise PackError(f"pack file {row['path']} failed verification")
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        total += int(row["nbytes"])
    log("join_pack=" + json.dumps({"pack_id": pack_id, "files": len(rows), "bytes": total,
                                   "seconds": round(time.monotonic() - started, 1),
                                   "rate_wait_s": round(limiter.waited_s, 1)}, sort_keys=True), flush=True)
    return DownloadedPack(directory, manifest)


class PackTrunkTransport:
    """The learner's transport with the pack as the ABSOLUTE source: head /
    records / sends go to the live transport; ``fetch_absolute`` answers
    from the pack when the pack's version for the fragment is at most the
    requested head and within ``retention`` of it (the learner replays the
    suffix from the relay), else from the live transport."""

    def __init__(self, live, pack: DownloadedPack, *, retention: int = 8) -> None:
        self.live = live
        self.pack = pack
        self.retention = int(retention)
        self.served_from_pack: list[int] = []
        self.served_live: list[int] = []

    def __getattr__(self, name):
        return getattr(self.live, name)

    def head(self, fragment_id: int):
        return self.live.head(fragment_id)

    def poll_records(self, fragment_id: int, since_version: int):
        return self.live.poll_records(fragment_id, since_version)

    def fetch_absolute(self, fragment_id: int, version: int):
        row = self.pack.trunk_row(fragment_id)
        if row is not None and int(row["version"]) <= int(version) and int(version) - int(row["version"]) <= self.retention:
            data = self.pack.trunk_bytes(fragment_id)
            if sha256_bytes(data) != row["sha256"]:
                raise PackError(f"pack fragment {fragment_id} bytes do not match the manifest")
            self.served_from_pack.append(int(fragment_id))
            return int(row["version"]), data
        self.served_live.append(int(fragment_id))
        return self.live.fetch_absolute(fragment_id, version)


class PackKeyframeHeadSource:
    """``KeyframeHeadSource`` with the pack as the FRAME source: the listing
    is the live relay's (the frontier); ``fetch_head`` answers from the
    pack when its head tuple + checksum equal the live head, else live."""

    def __init__(self, live, pack: DownloadedPack) -> None:
        self.live = live
        self.pack = pack
        self.run_id = str(getattr(live, "run_id", pack.manifest.get("run_id", "")))
        self._heads: dict[str, HeadItem] = {}
        self.served_from_pack: list[str] = []
        self.served_live: list[str] = []

    def verify_generation(self, generation):
        if self.pack.manifest.get("generation") != generation:
            raise PackGenerationError("pack generation mismatch")
        verify = getattr(self.live, "verify_generation", None)
        if not callable(verify):
            raise PackGenerationError("live expert source cannot verify generation")
        verify(generation)

    def list_heads(self, wire_keys=None):
        items = self.live.list_heads(wire_keys)
        for item in items:
            self._heads[item.wire_key] = item
        return items

    def fetch_head(self, wire_key: str):
        row = self.pack.expert_row(wire_key)
        head = self._heads.get(wire_key)
        if row is not None and head is not None and head.has_frame and not head.stale and (
            (int(row["membership_epoch"]), int(row["writer_term"]), int(row["base_version"])) == head.head_tuple
            and str(row["state_checksum"]) == head.state_checksum
        ):
            payload = self.pack.expert_bytes(wire_key)
            if sha256_bytes(payload) != row["sha256"]:
                raise JoinHydrationError(f"pack frame {wire_key} bytes do not match the manifest")
            self.served_from_pack.append(wire_key)
            return head, payload
        self.served_live.append(wire_key)
        return self.live.fetch_head(wire_key)

    def close(self) -> None:
        close = getattr(self.live, "close", None)
        if callable(close):
            close()


@dataclass
class PackJoinPlan:
    pointer: dict
    pack: DownloadedPack
    incomplete_keys: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"pack_id": self.pointer["pack_id"], "sequence": self.pointer["sequence"],
                "bootstrap": bool(self.pointer.get("bootstrap")), "trunk": len(self.pack.manifest["trunk"]),
                "experts": len(self.pack.manifest["experts"]), "incomplete_keys": len(self.incomplete_keys)}


def prepare_pack_join(base_url: str, *, run_id: str, generation: str, cache_dir: Path, layouts: Mapping[int, object],
                      wire_keys: Sequence[str], model_config_sha256: str | None = None, now: float | None = None,
                      max_age_s: float = 1800.0, max_bytes_per_s: float = 0.0, fetch=http_fetch, log=print) -> PackJoinPlan:
    """Pointer -> validate -> download -> validate completeness/identity.
    Raises PackError / PackGenerationError (the join falls back to the
    relay frontier only when the caller decides so)."""
    now = time.time() if now is None else float(now)
    raw = fetch(base_url.rstrip("/") + "/latest", timeout_s=60.0)
    try:
        pointer = json.loads(raw)
    except ValueError as exc:
        raise PackError("pack pointer is not JSON") from exc
    pointer = validate_pointer(pointer, run_id=run_id, generation=generation, now=now, max_age_s=max_age_s)
    expected_layout = layout_sha256(layouts)
    fragment_ids = sorted(int(p) for p in layouts)

    def verify(manifest: dict) -> dict:
        return validate_manifest_for_join(manifest, run_id=run_id, generation=generation,
                                          layout_sha256_expected=expected_layout,
                                          model_config_sha256=model_config_sha256, wire_keys=wire_keys,
                                          fragment_ids=fragment_ids)

    pack = download_pack(base_url, pointer, cache_dir, fetch=fetch, max_bytes_per_s=max_bytes_per_s, log=log,
                         verify_manifest=verify)
    incomplete = list(pack.manifest.pop("_incomplete_keys", []))
    plan = PackJoinPlan(pointer=pointer, pack=pack, incomplete_keys=incomplete)
    log("join_pack=" + json.dumps({"phase": "validated", **plan.summary()}, sort_keys=True), flush=True)
    return plan
