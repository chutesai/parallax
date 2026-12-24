"""What a replay of a real learner's window reads from a running fleet (the loaders of `spot_native.py`).

L1  PUBLISHED TRUNK STATE (`PubFollower`). The validator follows the run the way a learner does, through
    the relays' learner-facing reads (`RelayLearnerTransport`: no credential beyond the run id): per
    fragment the newest absolute, then every committed record and its published blob, applied with the
    fleet's one `install(Pub_old, blob)`. After every install the fragment's digest is recomputed with the
    replay's own layout and must equal the digest in the committed record, or the follower stops following
    that fragment and says so. Every Pub(fragment, version) it has built is kept on disk for `keep_versions`
    versions, with the heads of the other fragments at that moment (the frontier a replay starts from). A
    base version older than the follower's first absolute cannot be rebuilt (blobs are not invertible):
    those units are `could_not_replay: published_version_not_held`.

L2  GRANTED TOKENS (`GrantTokens`). A unit names one completed grant; the home puts the grant's signed
    interval into the unit (member, block indices, tokens per part). The blocks are fetched from the corpus
    servers and verified by the caller-supplied fetcher (the learner's own block client), and cut into
    batches in the learner's order: rows filled sequentially from the grant's parts.

L3  EXPERT STATE. Not followed here: the replay's expert banks are what its stack was built with (see
    TRUST_SPOT.md for what that costs).

L4  THE OFFERS. Not stored a second time: see `mesh/guards/spot_home.py` (`fetch_drawn_offers`).

`RunSource` puts L1 and L2 behind the interface `spot_native.NativeReplay` asks.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mesh.guards.spot_native import SourceUnavailable

logger = logging.getLogger(__name__)


class PubFollower:
    """Follows the published trunk state of a run and keeps the last versions of every fragment.

    layouts     fragment id -> the replay's layout (`digest(flat)`, `numel`); the digest check is what
                ties the validator's own partition of the trunk to the run's
    transport   an object with `fetch_absolute(fragment, -1)`, `poll_records(fragment, since,
                include_blobs=True)` (a `RelayLearnerTransport`)
    decode_absolute(layout, blob) -> flat tensor    the learner's own absolute decoder
    """

    def __init__(self, layouts: Mapping[int, Any] | Sequence[Any], transport: Any, *, cache_dir: str | os.PathLike,
                 decode_absolute: Callable[[Any, bytes], Any], keep_versions: int = 64) -> None:
        self.layouts = dict(layouts) if isinstance(layouts, Mapping) else {i: lay for i, lay in enumerate(layouts)}
        self.transport = transport
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.decode_absolute = decode_absolute
        self.keep = max(2, int(keep_versions))
        self._pub: dict[int, Any] = {}
        self.head: dict[int, int] = {}
        self.first: dict[int, int] = {}
        self.frontier: dict[tuple[int, int], dict[int, int]] = {}
        self.broken: dict[int, str] = {}
        # what the audit rule reads (mesh/guards/spot_audit.py): per fragment the accepted rows of the records
        # followed (record version, node, incarnation), newest last, bounded
        self.accepted: dict[int, list[tuple[int, int, int]]] = {}
        # what a continuation reads (mesh/guards/spot_chain.py): every committed record followed, with its update
        # blob, for the last `keep` versions of a fragment (the blob on disk beside the published version)
        self._records: dict[tuple[int, int], Any] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {"absolutes": 0, "records_applied": 0, "noops": 0, "digests_verified": 0, "digest_mismatches": 0,
                                      "poll_errors": 0, "bytes_kept": 0, "last_error": ""}

    # ---- disk ---------------------------------------------------------------------------------------
    def _path(self, fragment_id: int, version: int) -> Path:
        return self.cache / f"f{int(fragment_id)}" / f"v{int(version)}.pub"

    def _keep(self, fragment_id: int, version: int, flat: Any) -> None:
        import torch

        path = self._path(fragment_id, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        t = flat.detach().cpu().contiguous()
        raw = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(str(t.dtype).encode() + b"\n" + raw)
        os.replace(tmp, path)
        self.stats["bytes_kept"] += len(raw)
        self.frontier[(int(fragment_id), int(version))] = {g: v for g, v in self.head.items()}
        old = self._path(fragment_id, version - self.keep)
        if old.is_file():
            self.stats["bytes_kept"] -= max(0, old.stat().st_size)
            old.unlink()
            self.frontier.pop((int(fragment_id), int(version) - self.keep), None)

    def pub(self, fragment_id: int, version: int) -> Any:
        """Pub(fragment, version) as the follower built and verified it, or SourceUnavailable."""
        import numpy as np
        import torch

        path = self._path(fragment_id, version)
        if not path.is_file():
            raise SourceUnavailable(f"published_version_not_held:f{int(fragment_id)}")
        raw = path.read_bytes()
        head, _, body = raw.partition(b"\n")
        if head == b"torch.bfloat16":
            return torch.from_numpy(np.frombuffer(body, dtype=np.int16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.frombuffer(body, dtype=np.dtype(head.decode().replace("torch.", ""))).copy())

    # ---- following ----------------------------------------------------------------------------------
    def _check(self, fragment_id: int, flat: Any, want: str, what: str) -> bool:
        got = str(self.layouts[fragment_id].digest(flat))
        if got != str(want):
            self.stats["digest_mismatches"] += 1
            self.broken[fragment_id] = f"{what}: the digest of what was built is not the committed record's"
            logger.error("ALARM spot follower: fragment %s %s: built %s, record says %s", fragment_id, what, got[:16], str(want)[:16])
            return False
        self.stats["digests_verified"] += 1
        return True

    def _start(self, fragment_id: int) -> None:
        version, blob = self.transport.fetch_absolute(int(fragment_id), -1)
        flat = self.decode_absolute(self.layouts[fragment_id], bytes(blob))
        self.stats["absolutes"] += 1
        version = int(version)
        if version > 0:
            recs = self.transport.poll_records(int(fragment_id), version - 1, max_records=1, include_blobs=False)
            if not recs or int(recs[0][0].version) != version:
                raise SourceUnavailable("no_record_for_the_absolute")
            if not self._check(fragment_id, flat, recs[0][0].digest, f"absolute at version {version}"):
                return
        self._pub[fragment_id] = flat
        self.head[fragment_id] = version
        self.first[fragment_id] = version
        self._keep(fragment_id, version, flat)

    def poll_once(self) -> int:
        """Bring every fragment forward by whatever the relays have; returns how many versions were applied."""
        from mesh.runtime.trunk_syncer.install import install

        applied = 0
        with self._lock:
            for fid in sorted(self.layouts):
                if fid in self.broken:
                    continue
                try:
                    if fid not in self._pub:
                        self._start(fid)
                        if fid not in self._pub:
                            continue
                    for rec, blob in self.transport.poll_records(int(fid), int(self.head[fid]), include_blobs=True):
                        v = int(rec.version)
                        if v != self.head[fid] + 1:
                            raise SourceUnavailable(f"record {v} does not follow {self.head[fid]}")
                        if blob is None:
                            if str(rec.digest) != str(self.layouts[fid].digest(self._pub[fid])):
                                # an UPDATE whose blob the relay no longer holds: start again from an absolute
                                self._pub.pop(fid, None)
                                break
                            self.stats["noops"] += 1
                            nxt = self._pub[fid]
                        else:
                            nxt = install(self._pub[fid], bytes(blob))
                            if not self._check(fid, nxt, rec.digest, f"version {v}"):
                                break
                            self.stats["records_applied"] += 1
                        self._pub[fid] = nxt
                        self.head[fid] = v
                        self._keep(fid, v, nxt)
                        self._keep_record(fid, v, rec, blob)
                        self._note_rows(fid, rec)
                        applied += 1
                except SourceUnavailable as exc:
                    self.stats["poll_errors"] += 1
                    self.stats["last_error"] = f"f{fid}: {exc}"
                except Exception as exc:  # noqa: BLE001 - a relay that does not answer is retried at the next poll
                    self.stats["poll_errors"] += 1
                    self.stats["last_error"] = f"f{fid}: {type(exc).__name__}: {exc}"[:300]
        return applied

    # ---- what a continuation reads -------------------------------------------------------------------
    def _keep_record(self, fragment_id: int, version: int, rec: Any, blob: Any) -> None:
        self._records[(int(fragment_id), int(version))] = rec
        if blob is not None:
            path = self._path(fragment_id, version).with_suffix(".blob")
            tmp = path.with_suffix(".btmp")
            tmp.write_bytes(bytes(blob))
            os.replace(tmp, path)
        self._records.pop((int(fragment_id), int(version) - self.keep), None)
        old = self._path(fragment_id, version - self.keep).with_suffix(".blob")
        if old.is_file():
            old.unlink()

    def record(self, fragment_id: int, version: int) -> tuple:
        """(the committed record of that version as this follower read and verified it, its update blob or None
        for a record that published no change), or SourceUnavailable. A record from before this follower started
        is read once more from the relays, without its blob (enough for what a record says; not for an install)."""
        key = (int(fragment_id), int(version))
        rec = self._records.get(key)
        if rec is None:
            try:
                got = self.transport.poll_records(int(fragment_id), int(version) - 1, max_records=1, include_blobs=False)
            except Exception:  # noqa: BLE001
                got = []
            if not got or int(got[0][0].version) != int(version):
                raise SourceUnavailable(f"committed_record_not_held:f{int(fragment_id)}")
            return got[0][0], None
        path = self._path(fragment_id, version).with_suffix(".blob")
        return rec, (path.read_bytes() if path.is_file() else None)

    # ---- what the audit rule reads ------------------------------------------------------------------
    def _note_rows(self, fragment_id: int, rec: Any) -> None:
        rows = self.accepted.setdefault(int(fragment_id), [])
        for c in getattr(rec, "contributors", ()) or ():
            if str(getattr(c, "disposition", "")) == "accepted":
                rows.append((int(rec.version), int(c.node_id), int(getattr(c, "incarnation", 0) or 0)))
        del rows[:-65536]

    def beacon(self, fragment_id: int, version: int) -> str | None:
        """The beacon of a record this follower read (the home's signature over the whole record, from the
        proof the transport verified), or None."""
        from mesh.guards.spot_verdict import beacon_from_proof

        fn = getattr(self.transport, "record_proofs", None)
        if not callable(fn):
            return None
        key = f"{int(fragment_id)}:{int(version)}"
        got = beacon_from_proof((fn() or {}).get(key))
        if got is None and int(version) >= 1:
            # a record from before this follower started (it began at an absolute): read that one record, without
            # its blob, with the same verified read; its proof then lies with the others
            try:
                self.transport.poll_records(int(fragment_id), int(version) - 1, max_records=1, include_blobs=False)
                got = beacon_from_proof((fn() or {}).get(key))
            except Exception:  # noqa: BLE001 - a relay that no longer holds the record: the beacon stays unknown
                got = None
        return got[1] if got is not None else None

    def last_accepted_base(self, node_id: int, incarnation: int, fragment_id: int, below_version: int) -> int | None:
        """The base version of the admitted identity's last accepted offer on the fragment among the
        records followed whose base is below `below_version` (an offer accepted in record w was built
        on base w - 1). Follows `node_id` (admitted identity) across ALL incarnations so a
        checkpoint-free restart as a fresh incarnation cannot escape an owed audit window."""
        best = None
        for v, n, _i in self.accepted.get(int(fragment_id), ()):
            if n == int(node_id) and v - 1 < int(below_version):
                best = v - 1 if best is None else max(best, v - 1)
        return best

    def status(self) -> dict[str, Any]:
        return dict(self.stats, fragments=len(self.layouts), following=len(self._pub), broken=dict(self.broken),
                    first={str(k): v for k, v in sorted(self.first.items())}, head={str(k): v for k, v in sorted(self.head.items())})


def learner_absolute_decoder(device: str = "cpu") -> Callable[[Any, bytes], Any]:
    """The native learner's own decoder of an absolute (`TrunkLearner._decode_absolute`), on a shell."""
    from types import SimpleNamespace

    import torch

    from mesh.runtime.trunk_syncer.learner import TrunkLearner

    shell = TrunkLearner.__new__(TrunkLearner)
    shell.device = torch.device(device)

    def decode(layout: Any, blob: bytes) -> Any:
        return TrunkLearner._decode_absolute(shell, SimpleNamespace(layout=layout), bytes(blob))

    return decode


class _SyntheticLayout:
    """The simulator's fragment layout with the one method the follower asks of a layout: the digest of a
    flat published vector, computed as the simulator's own learners and homes compute it."""

    def __init__(self, layout: Any) -> None:
        self._layout = layout

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layout, name)

    def digest(self, flat: Any) -> str:
        import torch

        from mesh.participant.backends.synthetic.layout import fragment_digest_from_raw_bytes

        t = flat.detach().cpu().contiguous()
        fp32 = t.dtype == torch.float32
        raw = (t if fp32 else t.view(torch.int16)).numpy().tobytes()
        return str(fragment_digest_from_raw_bytes(self._layout, raw, is_fp32=fp32))


def relay_reader(endpoints: Sequence[str], run_id: str, *, timeout_s: float = 30.0) -> Any:
    """The learner-facing read client of the relays (no identity: node id 0 never offers anything)."""
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport

    return RelayLearnerTransport(list(endpoints), run_id=str(run_id), node_id=0, timeout_s=float(timeout_s), max_attempts=3,
                                 blocking=True, shard_reads=True)


# ----------------------------------------------------------------------------------------------------
# L2: the tokens of a grant
# ----------------------------------------------------------------------------------------------------

class GrantTokens:
    """The batches of one completed grant, in the learner's order.

    fetch_block(member, block_index) -> 1-D int64 array of the block's tokens, VERIFIED by the fetcher (the
    learner's block client checks the block commitment against the signed manifest).
    A grant's interval (`visit_interval` of the completed grant record: `member`, `block_indices`,
    `part_tokens`) lists its parts in order; rows of `seq + 1` tokens are cut from the concatenation of the
    parts in that order, `rows` rows a batch, a trailing partial row or batch dropped.
    NOTE: the production stream also rotates the documents inside a block by a keyed function and packs by
    document; `pack` may be replaced by the stream's own packer (`packer=`) where it can be constructed."""

    def __init__(self, fetch_block: Callable[[Any, int], Any], *, rows: int, seq: int, packer: Callable[..., list] | None = None,
                 max_cached_grants: int = 16) -> None:
        self.fetch_block = fetch_block
        self.rows, self.seq = int(rows), int(seq)
        self.packer = packer
        self._cache: dict[str, list] = {}
        self._max = int(max_cached_grants)
        self.stats = {"grants_loaded": 0, "blocks_fetched": 0, "tokens": 0, "seconds": 0.0}

    def batches(self, range_id: str, interval: Mapping[str, Any]) -> list:
        import numpy as np
        import torch

        hit = self._cache.get(str(range_id))
        if hit is not None:
            return hit
        if not isinstance(interval, Mapping) or not interval.get("block_indices"):
            raise SourceUnavailable("grant_interval_unavailable")
        t0 = time.perf_counter()
        parts = []
        for i, idx in enumerate(interval["block_indices"]):
            try:
                toks = np.asarray(self.fetch_block(interval.get("member"), int(idx)), dtype=np.int64).reshape(-1)
            except SourceUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                raise SourceUnavailable(f"granted_block_unavailable:{type(exc).__name__}") from None
            want = (interval.get("part_tokens") or [None] * (i + 1))[i]
            if want is not None and int(want) < toks.size:
                toks = toks[:int(want)]
            parts.append(toks)
            self.stats["blocks_fetched"] += 1
        if self.packer is not None:
            out = self.packer(parts, rows=self.rows, seq=self.seq, interval=interval)
        else:
            stream = np.concatenate(parts) if parts else np.zeros(0, np.int64)
            n_rows = stream.size // (self.seq + 1)
            rows = stream[: n_rows * (self.seq + 1)].reshape(n_rows, self.seq + 1)
            out = []
            for b in range(n_rows // self.rows):
                r = torch.from_numpy(rows[b * self.rows:(b + 1) * self.rows].copy())
                out.append((r[:, :-1].contiguous(), r[:, 1:].contiguous(), torch.ones(self.rows, self.seq, dtype=torch.bool)))
        self.stats["grants_loaded"] += 1
        self.stats["tokens"] += int(sum(p.size for p in parts))
        self.stats["seconds"] += time.perf_counter() - t0
        self._cache[str(range_id)] = out
        while len(self._cache) > self._max:
            self._cache.pop(next(iter(self._cache)))
        return out


class RunSource:
    """`spot_native.NativeReplay`'s source over a running fleet: published state from a `PubFollower`,
    tokens from `GrantTokens`. `control_interval(unit)` gives a grant interval that was NOT granted to the
    unit's learner (another learner's completed grant of the same round; None: no control available)."""

    def __init__(self, recipe: Any, follower: PubFollower, tokens: GrantTokens, *, control_interval: Callable[[Mapping[str, Any]], Any] | None = None,
                 probe_batches: int = 2) -> None:
        self.recipe = recipe
        self.follower = follower
        self.tokens = tokens
        self.control_interval = control_interval
        self.n_probe = int(probe_batches)
        self.offer_bases: dict[tuple[int, int], int] = {}
        self._others: dict[str, tuple[str, Mapping[str, Any]]] = {}     # range id -> (range id, interval) of grants seen, by learner

    def window_key(self, unit: Mapping[str, Any]) -> str:
        ids = unit.get("grant_ids") or ()
        if len(ids) != 1:
            raise SourceUnavailable("window_not_one_completed_grant")
        return str(ids[0])

    def pub(self, fragment_id: int, version: int) -> Any:
        return self.follower.pub(fragment_id, version)

    def base_version(self, unit: Mapping[str, Any], fragment_id: int, at: tuple[int, int] | None = None) -> int:
        got = (self.follower.frontier.get((int(at[0]), int(at[1]))) or {}).get(int(fragment_id)) if at is not None else None
        if got is None:
            got = self.follower.head.get(int(fragment_id))
        if got is None:
            raise SourceUnavailable(f"no_version_known:f{int(fragment_id)}")
        return int(got)

    def note_offer(self, node_id: int, fragment_id: int, base_version: int) -> None:
        self.offer_bases[(int(node_id), int(fragment_id))] = int(base_version)

    def note_grant(self, node_id: int, range_id: str, interval: Mapping[str, Any]) -> None:
        """A completed grant seen in some unit: a candidate control window for OTHER learners."""
        self._others[str(range_id)] = (int(node_id), dict(interval))
        while len(self._others) > 256:
            self._others.pop(next(iter(self._others)))

    def batches(self, unit: Mapping[str, Any], steps: int) -> list:
        self.note_grant(int(unit["node_id"]), self.window_key(unit), unit.get("interval") or {})
        got = self.tokens.batches(self.window_key(unit), unit.get("interval") or {})
        if len(got) < int(steps):
            raise SourceUnavailable("granted_tokens_shorter_than_the_window")
        return got[:int(steps)]

    def control_batches(self, unit: Mapping[str, Any], steps: int) -> list:
        interval = self.control_interval(unit) if self.control_interval is not None else None
        rid = f"control:{self.window_key(unit)}"
        if interval is None:
            # another learner's completed grant, the newest one seen that is not this learner's
            for other_rid, (node, iv) in reversed(list(self._others.items())):
                if int(node) != int(unit["node_id"]) and other_rid != self.window_key(unit):
                    interval, rid = iv, other_rid
                    break
        if interval is None:
            raise SourceUnavailable("control_tokens_unavailable")
        got = self.tokens.batches(rid, interval)
        if len(got) < int(steps):
            raise SourceUnavailable("control_tokens_shorter_than_the_window")
        return got[:int(steps)]

    def probe_batches(self, unit: Mapping[str, Any]) -> list:
        try:
            return self.tokens.batches(self.window_key(unit), unit.get("interval") or {})[: self.n_probe]
        except SourceUnavailable:
            return []

    def start_step(self, unit: Mapping[str, Any]) -> int:
        return 0

    def private(self, unit: Mapping[str, Any]) -> Any:
        return None


def source_from_options(*, genesis_dir: str = "", **options: Any) -> Any:
    """The source of the validator process (`python -m mesh.guards.spot_validator --backend native
    --native-options <json file>`). Options: `source` (an object, in tests), or `run_object` + `relays` +
    `cache_dir` + `corpus` for a running fleet (`fleet_source`)."""
    if options.get("source") is not None:
        return options["source"]
    from mesh.guards.spot_fleet import fleet_source          # the run-specific wiring lives beside it

    return fleet_source(genesis_dir=genesis_dir, **options)


def follow_main(argv: Sequence[str] | None = None) -> int:
    """`python -m mesh.guards.spot_sources`: follow a run's published trunk state and write a status file
    (what the hardware sheet and the kit proof read). Layouts: the simulator's (`--synthetic-genesis`) or
    the native CPU shape's (`--native`)."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--relays", required=True, help="comma separated relay endpoints")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--synthetic-genesis", default="")
    ap.add_argument("--keep-versions", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = until the stop file appears")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--poll-s", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.synthetic_genesis:
        from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis
        layouts, _digests, _man = load_layouts_from_genesis(Path(a.synthetic_genesis))
        layouts = {fid: _SyntheticLayout(lay) for fid, lay in layouts.items()}
    else:
        from mesh.guards import spot_replay as R
        layouts = dict(enumerate(R.NativeCpuStack(R.ReplayRecipe()).layouts))
    follower = PubFollower(layouts, relay_reader(a.relays.split(","), a.run_id), cache_dir=a.cache_dir,
                           decode_absolute=learner_absolute_decoder(), keep_versions=a.keep_versions)
    t0 = time.time()
    while True:
        follower.poll_once()
        tmp = Path(a.status + ".tmp")
        tmp.write_text(json.dumps(dict(follower.status(), elapsed_s=round(time.time() - t0, 1)), indent=1, sort_keys=True))
        os.replace(tmp, a.status)
        if (a.seconds and time.time() - t0 >= a.seconds) or (a.stop_file and Path(a.stop_file).exists()):
            return 0
        time.sleep(max(0.05, float(a.poll_s)))


if __name__ == "__main__":
    raise SystemExit(follow_main())
