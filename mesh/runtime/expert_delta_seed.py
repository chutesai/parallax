"""Expert versions as small immutable blobs from peers (EXPERT_AGG_DESIGN.md sections 3.3 and 3.4).

Without this every learner asks a relay for a sync plan (``SyncExperts``) and the relay answers
each learner itself: it plans, sometimes encodes, and sends every byte.

With the sealed key ``MESH_EVL_SWARM`` in the expert profile's environment map:

* an **expert delta seed** runs beside each relay (a trusted host).  It follows the relay's expert
  version log as ONE consumer over the host's loopback, keeps every published frame (the owner's
  exact one-step delta, a jump delta, a full copy) as a blob named by its content id, passed through
  the trunk lane's compressed container when that is smaller (``trunk_syncer/zblob.py``), and gives
  the blobs to the trunk lane's swarm (``trunk_syncer/swarm.py``: signed chunk lists, peers first,
  the seed inside an egress budget, bad bytes ban their sender);
* the seed also answers ONE small question, signed with its sealed key: "I hold these versions of
  these experts: which blobs take me to the newest?"  The answer is a chain of deltas onto the
  version the learner holds, or a full copy and the deltas after it.  No relay plans or encodes
  anything per learner;
* a learner applies a delta only onto the version it names and checks the resulting checksum (the
  kit's decoder), so wrong bytes are never installed whoever sent them, and falls back to the relay's
  own call for anything the seed or the peers do not give in time.

Where trusted owner hosts are sealed a learner installs a version only with the slot holder's signed
statement of that version, verified under a validator-signed owner host map
(``backbone/client.py``, ``_expert_state_author_refusal``).  The seed is NOT trusted for who wrote
something: it only carries.  Its follower asks the relay for the statements as a learner does
(``backbone/evl_writer_statements.py``), the seed keeps each statement with its index entry (field
``ws``, base64) and names the owner host maps the relay showed with it (field ``om``: sha-256 ids),
both wire forms hand the entry to the learner unchanged, and a map is fetched by its id
(``expert_owner_map``; from a sealed mirror first when there is one).  The learner verifies the map
and the statement itself, exactly as it does for what its relay sends.  An entry without ``ws`` (a
seed that was shown no statement) is a frame the learner refuses.

Nothing here is constructed unless the key is sealed.  The transport is imported, not copied.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.runtime.trunk_syncer import swarm as _swarm

SEALED_SWARM = "MESH_EVL_SWARM"
# The seeds' public keys, three to a value (a sealed value is at most 256 characters): ..._0, ..._1, ...
SEALED_SWARM_SEED_KEYS = "MESH_EVL_SWARM_SEED_KEYS_"
# Blob mirrors (http://host:port[/path], comma separated, a value at most 256 characters): ..._0, ..._1, ...
# A mirror is mesh/participant/blob_mirror.py over a directory of files named by the sha-256 content
# id of their bytes: it holds no key and signs nothing.  A seed that is given a mirror directory puts
# every blob it holds there and names the blob's sha-256 id in its SIGNED answer (entry field "m"); a
# learner under sealed mirrors asks a mirror first, over a connection it opens, and uses the bytes only
# if they hash to that signed id AND to the transport's own content id; otherwise it goes on to the
# seeds as before.  Absent: no mirror is asked.
SEALED_MIRRORS = "MESH_EVL_MIRRORS_"
INDEX_DOMAIN = b"mesh/expert-delta-index/v1\x00"
_SEED_HOLD_BLOBS = 4096          # the transport's own upper limit for a sealed ``hold_blobs``
# ``seed_hold_blobs``: how many blobs an expert SEED holds (a seed holds a full copy and up to a dozen
# deltas per expert: 1,920 experts need about 25,000).  Absent: the transport's limit of 4,096, as
# before.  Only the seed's own store is sized by it; a learner's node holds what the transport seals.
_EXTRA_KEYS = {"zstd_level": (0, 19, 3), "keyframe_every": (1, 1024, 8), "chain_back": (0, 64, 4),
               "seed_hold_blobs": (1, 1 << 20, _SEED_HOLD_BLOBS),
               # ``learner_serves``: 1 (and absent): a learner's node listens, announces what it holds and
               # serves other learners, as before.  0: a learner is a pure OUTBOUND client of the seeds (the
               # owner's push-only rule): it opens no listening socket, tells nobody an address, never dials
               # another learner, and takes every blob from a seed over the one connection it opened
               # (``SeedLink``).  Wire 2 only.
               "learner_serves": (0, 1, 1),
               # ``sync_batch``: 1: ONE answer for all the experts a learner is behind on.  The learner
               # sends its version vector once (``expert_sync``); the seed answers with one signed
               # response that carries, for as many of those experts as fit, every blob of the expert's
               # path (the same blobs, by the same content ids, as the one-blob-at-a-time path), the rest
               # named for the learner's next question.  Lambda's relay answered a sync the same way (a
               # page of up to 512 experts, ``MESH_BACKBONE_EVL_PAGE_MAX_ITEMS``); the blob path had
               # one request per piece of one blob.  Needs ``learner_serves`` 0.  Absent or 0: as before.
               "sync_batch": (0, 1, 0),
               # experts in one such answer at most (lambda's page: 512) and its bytes at most (MiB; the
               # transport's message limit is 64 MiB).  An expert's path is never split: the first expert
               # of an answer is taken even when it alone is larger.
               "sync_batch_experts": (1, 512, 512),
               "sync_batch_mib": (1, 48, 32)}
SYNC_DOMAIN = b"mesh/expert-sync-batch/v1\x00"
_MAX_KEYS_PER_QUESTION = 4096
# The slot holder's statement of a version and the owner host maps it may verify under, beside the
# frame (trusted owner hosting).  Carried, never judged here: the learner verifies both.
ENTRY_STATEMENT = "ws"           # base64 of the statement (at most STATEMENT_MAX_BYTES)
ENTRY_OWNER_MAPS = "om"          # sha-256 ids (hex) of owner host maps, the likeliest first
STATEMENT_MAX_BYTES = 1024       # expert_owner_hosts.VERSION_HEAD_MAX_BYTES
OWNER_MAP_MAX_BYTES = 1 << 20
_ENTRY_OWNER_MAPS_MAX = 8
_SEED_OWNER_MAPS_KEPT = 64
SEED_COMPOSER_ID = 2_000_000_011  # names the seed in its read requests to its relay; never a learner id


class ExpertSwarmError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class ExpertSwarmPolicy:
    cfg: Any                      # the transport's SwarmConfig
    zstd_level: int
    keyframe_every: int
    chain_back: int
    seed_hold_blobs: int = _SEED_HOLD_BLOBS
    learner_serves: int = 1
    sync_batch: int = 0
    sync_batch_experts: int = 512
    sync_batch_mib: int = 32


def seal_values(params: Mapping[str, Any], seed_keys_hex: Sequence[str]) -> dict[str, str]:
    """The sealed values for the expert profile's environment map: the parameters as one JSON map and
    the seeds' public keys three to a value."""
    doc = {k: v for k, v in dict(params).items() if k != "seed_keys"}
    doc.setdefault("v", 1)
    out = {SEALED_SWARM: json.dumps(doc, sort_keys=True, separators=(",", ":"))}
    keys = [str(k) for k in seed_keys_hex]
    for i in range(0, len(keys), 3):
        out[f"{SEALED_SWARM_SEED_KEYS}{i // 3}"] = ",".join(keys[i:i + 3])
    return out


def seal_mirror_urls(urls: Sequence[str]) -> dict[str, str]:
    """The sealed values that carry the mirrors' addresses."""
    out: dict[str, str] = {}
    cur: list[str] = []
    for url in [str(u).strip() for u in urls if str(u).strip()]:
        if cur and len(",".join(cur + [url])) > 250:
            out[f"{SEALED_MIRRORS}{len(out)}"] = ",".join(cur)
            cur = []
        cur.append(url)
    if cur:
        out[f"{SEALED_MIRRORS}{len(out)}"] = ",".join(cur)
    return out


def sealed_mirror_urls(env: Mapping[str, Any] | None) -> list[str]:
    """The mirrors the profile seals, in order; empty when none is sealed."""
    env = env or {}
    names = sorted((str(k) for k in env if str(k).startswith(SEALED_MIRRORS)), key=lambda k: (len(k), k))
    out: list[str] = []
    for name in names:
        for url in str(env[name]).split(","):
            url = url.strip()
            if not url:
                continue
            if not url.startswith("http://") or len(url) > 250 or any(c.isspace() for c in url):
                raise ExpertSwarmError(f"{name}: a mirror is named as http://host:port[/path]")
            out.append(url)
    return out


def sealed_expert_swarm(env: Mapping[str, Any] | None) -> ExpertSwarmPolicy | None:
    """The policy the expert profile seals under ``MESH_EVL_SWARM`` (a JSON map: the transport's own
    keys, and ``zstd_level``, ``keyframe_every``, ``chain_back``) and ``MESH_EVL_SWARM_SEED_KEYS_<n>``
    (the seeds' public keys in hex, comma separated); None when ``MESH_EVL_SWARM`` is absent."""
    env = env or {}
    raw = str(env.get(SEALED_SWARM, "") or "").strip()
    if not raw:
        if any(str(k).startswith(SEALED_SWARM_SEED_KEYS) for k in env):
            raise ExpertSwarmError(f"seed keys are sealed without {SEALED_SWARM}")
        return None
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise ExpertSwarmError(f"{SEALED_SWARM} is not JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise ExpertSwarmError(f"{SEALED_SWARM} must be a map")
    if "seed_keys" in doc:
        raise ExpertSwarmError(f"the seed keys belong in {SEALED_SWARM_SEED_KEYS}<n>, not in {SEALED_SWARM}")
    names = sorted((k for k in env if str(k).startswith(SEALED_SWARM_SEED_KEYS)),
                   key=lambda k: (len(str(k)), str(k)))
    doc["seed_keys"] = [x.strip() for name in names for x in str(env[name]).split(",") if x.strip()]
    extra: dict[str, int] = {}
    for name, (lo, hi, default) in _EXTRA_KEYS.items():
        value = doc.pop(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ExpertSwarmError(f"{SEALED_SWARM}.{name} must be an integer in {lo}..{hi}")
        extra[name] = int(value)
    try:
        cfg = _swarm.config_from_sealed(doc)
    except ValueError as exc:
        raise ExpertSwarmError(str(exc).replace("trunk_swarm", SEALED_SWARM)) from None
    if not extra["learner_serves"] and wire_of(cfg) != 2:
        raise ExpertSwarmError(f"{SEALED_SWARM}.learner_serves 0 needs wire 2 (one persistent connection to a seed)")
    if extra["sync_batch"] and extra["learner_serves"]:
        raise ExpertSwarmError(f"{SEALED_SWARM}.sync_batch 1 needs learner_serves 0 (the answer comes from a seed)")
    return ExpertSwarmPolicy(cfg=cfg, **extra)


def _entry_of_frame(frame: bytes) -> tuple[str, dict[str, Any]]:
    from mesh.runtime.async_expert_state import ExpertStateArtifact

    man = ExpertStateArtifact.from_bytes(frame).manifest
    keyframe = str(man.kind) == "keyframe"
    return str(man.key.wire_key), {
        "b": -1 if keyframe else int(man.base_version), "v": int(man.new_version), "cs": str(man.new_checksum),
        "raw": len(frame),
    }


def statement_of_entry(entry: Mapping[str, Any]) -> bytes:
    """The statement an index entry carries (``b""`` when it carries none or it is not well formed)."""
    raw = entry.get(ENTRY_STATEMENT) if isinstance(entry, Mapping) else None
    if not isinstance(raw, str) or not 0 < len(raw) <= 4 * STATEMENT_MAX_BYTES // 3 + 4:
        return b""
    try:
        out = base64.b64decode(raw, validate=True)
    except ValueError:
        return b""
    return out if 0 < len(out) <= STATEMENT_MAX_BYTES else b""


def owner_maps_of_entry(entry: Mapping[str, Any]) -> list[str]:
    """The ids of the owner host maps an index entry names (well formed ones, at most a few)."""
    raw = entry.get(ENTRY_OWNER_MAPS) if isinstance(entry, Mapping) else None
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for sha in raw[:_ENTRY_OWNER_MAPS_MAX]:
        if isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha) and sha not in out:
            out.append(sha)
    return out


def owner_map_checked(sha: str, raw: Any) -> bytes | None:
    """``raw`` when it is the bytes the id names; else None.  (Whether it IS an owner host map of the
    run is the learner's check, against the sealed validator quorum.)"""
    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= OWNER_MAP_MAX_BYTES:
        return None
    return bytes(raw) if hashlib.sha256(bytes(raw)).hexdigest() == str(sha) else None


def choose_path(index: Mapping[str, Any] | None, have_version: int) -> list[dict[str, Any]]:
    """The blobs that take a holder of ``have_version`` (-1: nothing) of one expert forward: deltas
    onto what it holds while they connect; otherwise the full copy and the deltas after it."""
    if not index:
        return []
    chain = sorted(index.get("chain") or [], key=lambda e: (int(e["v"]), int(e["b"])))
    key = index.get("key")

    def walk(cur: int) -> tuple[list[dict[str, Any]], int]:
        steps: list[dict[str, Any]] = []
        while True:
            nxt = [e for e in chain if int(e["b"]) == cur and int(e["v"]) > cur]
            if not nxt:
                return steps, cur
            step = max(nxt, key=lambda e: int(e["v"]))
            steps.append(step)
            cur = int(step["v"])

    newest = max([int(e["v"]) for e in chain] + ([int(key["v"])] if key else [-1]))
    if int(have_version) >= newest:
        return []
    steps, reached = walk(int(have_version)) if int(have_version) >= 0 else ([], -1)
    if reached == newest:
        return steps
    if key and int(key["v"]) > reached:
        after, _ = walk(int(key["v"]))
        return [key] + after
    return steps


def wire_of(cfg: Any) -> int:
    return int(getattr(cfg, "wire", 1) or 1)


def ExpertDeltaSeed(policy: ExpertSwarmPolicy, signing_key: Any, *, run_id: str, numel: int,
                    bind_host: str = "127.0.0.1", port: int = 0, admitted: Any = None):
    """The transport's seed for the sealed wire (1: a connection per request, the first design; 2:
    persistent connections), holding expert frames, plus the signed answers.  ``admitted`` is the
    transport's admission check (participant id, incarnation, node key): under sealed ``auth`` the seed
    gives a ticket only to a key it admits, and answers nobody without one."""
    base = _swarm.seed_class(policy.cfg)
    cls = _SEED_CLASSES.get(base)
    if cls is None:
        cls = _SEED_CLASSES[base] = type("ExpertDeltaSeed", (_ExpertSeedMixin, base), {})
    return cls(policy, signing_key, run_id=run_id, numel=numel, bind_host=bind_host, port=port, admitted=admitted)


_SEED_CLASSES: dict[type, type] = {}
_EXPERT_OPS = ("expert_index", "agg_announce", "agg_roster", "expert_chunk", "expert_ping", "expert_sync",
               "expert_owner_map")


class _ExpertSeedMixin:
    """What an expert delta seed adds to the transport's seed."""

    def __init__(self, policy: ExpertSwarmPolicy, signing_key: Any, *, run_id: str, numel: int,
                 bind_host: str = "127.0.0.1", port: int = 0, admitted: Any = None) -> None:
        cfg = dataclasses.replace(policy.cfg, hold_blobs=int(getattr(policy, "seed_hold_blobs", _SEED_HOLD_BLOBS)))
        super().__init__(cfg, signing_key, bind_host=bind_host, port=port, run_id=str(run_id), admitted=admitted)
        self.policy = policy
        self.run_id = str(run_id)
        self.numel = int(numel)
        self._index: dict[str, dict[str, Any]] = {}
        self._index_lock = threading.Lock()
        self._owner_maps: dict[str, bytes] = {}     # sha-256 id -> the bytes a relay showed (not judged here)
        self.totals = {"frames": 0, "raw_bytes": 0, "stored_bytes": 0, "compressed_frames": 0,
                       "keyframes": 0, "deltas": 0, "questions": 0, "question_keys": 0, "answer_bytes": 0,
                       "keyframe_raw_bytes": 0, "keyframe_stored_bytes": 0, "delta_raw_bytes": 0, "delta_stored_bytes": 0,
                       "chunks_to_seed_only_learners": 0, "bytes_to_seed_only_learners": 0,
                       "sync_batches": 0, "sync_batch_experts": 0, "sync_batch_blobs": 0, "sync_batch_bytes": 0,
                       "sync_batch_experts_left_for_the_next": 0,
                       "frames_with_a_statement": 0, "owner_maps_held": 0, "owner_maps_served": 0}
        # The roster of aggregators and the ban list (mesh/runtime/expert_agg.py): set by the seed
        # process only when group aggregation is sealed.
        self.directory = None
        # A directory a blob mirror serves (an operator's setting of the seed process): every blob the
        # seed holds is also written there under its sha-256 content id, and the answers name that id.
        self.mirror_dir: Path | None = None

    def set_mirror_dir(self, directory: Any) -> None:
        self.mirror_dir = Path(directory)
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self.totals.setdefault("mirror_blobs_written", 0)
        self.totals.setdefault("mirror_bytes_written", 0)
        self.totals.setdefault("mirror_write_errors", 0)

    def _to_mirror(self, blob: bytes) -> str:
        """The blob's name at a mirror ("" when it could not be written: the seeds still have it)."""
        from mesh.participant import blob_mirror
        from mesh.wire import ids

        cid = ids.cid(blob)
        try:
            if blob_mirror.store_blob(self.mirror_dir, cid, blob):
                self.totals["mirror_blobs_written"] += 1
                self.totals["mirror_bytes_written"] += len(blob)
            if not (self.mirror_dir / cid.hex()).is_file():
                raise OSError("not written")
        except OSError:
            self.totals["mirror_write_errors"] += 1
            return ""
        return cid.hex()

    # -- what the seed holds ----------------------------------------------------------------
    @staticmethod
    def _stated(statement: Any, owner_maps: Sequence[bytes]) -> tuple[dict[str, Any], dict[str, bytes]]:
        """The entry fields for a statement and the maps shown with it, and those maps by their id."""
        if not isinstance(statement, (bytes, bytearray)) or not 0 < len(statement) <= STATEMENT_MAX_BYTES:
            return {}, {}
        maps: dict[str, bytes] = {}
        for raw in list(owner_maps or ())[:_ENTRY_OWNER_MAPS_MAX]:
            if isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= OWNER_MAP_MAX_BYTES:
                maps.setdefault(hashlib.sha256(bytes(raw)).hexdigest(), bytes(raw))
        return {ENTRY_STATEMENT: base64.b64encode(bytes(statement)).decode("ascii"), ENTRY_OWNER_MAPS: list(maps)}, maps

    def _keep_owner_maps(self, maps: Mapping[str, bytes]) -> None:
        """Hold the maps an entry names, to be served by their id (and put at the mirror when there is one)."""
        for sha, raw in maps.items():
            with self._index_lock:
                self._owner_maps.pop(sha, None)
                self._owner_maps[sha] = raw
                while len(self._owner_maps) > _SEED_OWNER_MAPS_KEPT:
                    self._owner_maps.pop(next(iter(self._owner_maps)))
                self.totals["owner_maps_held"] = len(self._owner_maps)
            if self.mirror_dir is not None:
                self._to_mirror(raw)

    def owner_map(self, sha: str) -> bytes | None:
        with self._index_lock:
            return self._owner_maps.get(str(sha))

    def add_frame(self, frame: bytes, *, statement: bytes = b"", owner_maps: Sequence[bytes] = ()) -> dict[str, Any] | None:
        """Hold one published frame.  Returns its index entry (None when it is already held).

        ``statement``: the slot holder's statement of this version as the relay served it, and
        ``owner_maps``: the owner host maps the relay showed with it (trusted owner hosting).  Both
        are carried to learners beside the frame and judged by them alone.  A frame already held
        without a statement takes the statement that arrives later."""
        wk, entry = _entry_of_frame(frame)
        stated, maps = self._stated(statement, owner_maps)
        take_later = False
        with self._index_lock:
            idx = self._index.get(wk)
            if idx is not None:
                known = [idx["key"]] if idx.get("key") else []
                known += idx["chain"]
                same = [e for e in known
                        if int(e["b"]) == entry["b"] and int(e["v"]) == entry["v"] and e["cs"] == entry["cs"]]
                if same:
                    if stated and not same[0].get(ENTRY_STATEMENT):
                        # a new dict for the entry (an answer being written may still hold the old one)
                        new = dict(same[0], **stated)
                        if idx.get("key") is same[0]:
                            idx["key"] = new
                        idx["chain"] = [new if e is same[0] else e for e in idx["chain"]]
                        self.totals["frames_with_a_statement"] += 1
                        take_later = True
                    else:
                        return None
        if take_later:
            self._keep_owner_maps(maps)
            return None
        blob, packed = frame, 0
        if self.policy.zstd_level > 0:
            from mesh.runtime.trunk_syncer import zblob

            wrapped = zblob.wrap(frame, self.policy.zstd_level)
            if len(wrapped) < len(frame):
                blob, packed = wrapped, 1
        entry.update({"cid": self.add_blob(blob), "n": len(blob), "z": packed})
        entry.update(stated)
        self._keep_owner_maps(maps)
        if self.mirror_dir is not None:
            name = self._to_mirror(blob)
            if name:
                entry["m"] = name
        with self._index_lock:
            idx = self._index.setdefault(wk, {"key": None, "chain": []})
            if entry["b"] < 0:
                if idx["key"] is None or entry["v"] >= int(idx["key"]["v"]):
                    idx["key"] = entry
                    # deltas a holder slightly behind the full copy can still use stay; older ones go
                    idx["chain"] = [e for e in idx["chain"] if int(e["b"]) >= entry["v"] - self.policy.chain_back]
                self.totals["keyframes"] += 1
                self.totals["keyframe_raw_bytes"] += entry["raw"]
                self.totals["keyframe_stored_bytes"] += entry["n"]
            else:
                idx["chain"].append(entry)
                idx["chain"].sort(key=lambda e: (int(e["v"]), int(e["b"])))
                del idx["chain"][:-64]
                self.totals["deltas"] += 1
                self.totals["delta_raw_bytes"] += entry["raw"]
                self.totals["delta_stored_bytes"] += entry["n"]
            self.totals["frames"] += 1
            self.totals["frames_with_a_statement"] += int(bool(stated))
            self.totals["raw_bytes"] += entry["raw"]
            self.totals["stored_bytes"] += entry["n"]
            self.totals["compressed_frames"] += packed
        return entry

    def newest(self) -> dict[str, tuple[int, str]]:
        with self._index_lock:
            out: dict[str, tuple[int, str]] = {}
            for wk, idx in self._index.items():
                entries = ([idx["key"]] if idx.get("key") else []) + idx["chain"]
                if entries:
                    top = max(entries, key=lambda e: int(e["v"]))
                    out[wk] = (int(top["v"]), str(top["cs"]))
            return out

    def keys_wanting_a_full_copy(self) -> list[str]:
        """Experts whose full copy is missing, no longer held, or more than the sealed number of versions old."""
        out = []
        with self._index_lock:
            for wk, idx in self._index.items():
                key = idx.get("key")
                top = max([int(e["v"]) for e in idx["chain"]] + ([int(key["v"])] if key else [-1]))
                if key is None or top - int(key["v"]) >= self.policy.keyframe_every or self._store.get(str(key["cid"])) is None:
                    out.append(wk)
        return out

    def forget_full_copy_if_gone(self, wk: str) -> None:
        with self._index_lock:
            idx = self._index.get(wk)
            if idx and idx.get("key") and self._store.get(str(idx["key"]["cid"])) is None:
                idx["key"] = None

    # -- the signed answer -----------------------------------------------------------------------
    def answer(self, have: Mapping[str, Any]) -> bytes:
        keys: dict[str, list[dict[str, Any]]] = {}
        with self._index_lock:
            for wk, version in list(have.items())[:_MAX_KEYS_PER_QUESTION]:
                idx = self._index.get(str(wk))
                if idx is None:
                    continue
                # entries whose blob the seed no longer holds are not offered
                live = {"key": idx["key"] if idx.get("key") and self._store.get(str(idx["key"]["cid"])) is not None else None,
                        "chain": [e for e in idx["chain"] if self._store.get(str(e["cid"])) is not None]}
                path = choose_path(live, int(version))
                if path:
                    keys[str(wk)] = path
        body = json.dumps({"run_id": self.run_id, "ts_ms": int(time.time() * 1000), "keys": keys},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        return bytes(self._signing_key.sign(INDEX_DOMAIN + body).signature) + body

    def sync_answer(self, have: Mapping[str, Any]) -> tuple[bytes, dict[str, int]]:
        """One response for every expert of ``have`` the holder is behind on (sealed ``sync_batch``):
        ``signature | length of the signed part | signed part | the blobs``.  The signed part is the
        index answer's map (expert -> path entries, each with its blob's content id) with the place
        of every blob in the response (``o``), and ``later``: experts that did not fit.  Returns the
        response and its counts."""
        max_experts = int(self.policy.sync_batch_experts)
        max_bytes = int(getattr(self, "sync_max_bytes", 0) or (int(self.policy.sync_batch_mib) << 20))
        keys: dict[str, list[dict[str, Any]]] = {}
        later: list[str] = []
        blobs: list[bytes] = []
        size = 0
        with self._index_lock:
            for wk, version in list(have.items())[:_MAX_KEYS_PER_QUESTION]:
                idx = self._index.get(str(wk))
                if idx is None:
                    continue
                held = {}
                for e in ([idx["key"]] if idx.get("key") else []) + list(idx["chain"]):
                    h = self._store.get(str(e["cid"]))
                    if h is not None and all(c is not None for c in h.chunks):
                        held[str(e["cid"])] = h
                live = {"key": idx["key"] if idx.get("key") and str(idx["key"]["cid"]) in held else None,
                        "chain": [e for e in idx["chain"] if str(e["cid"]) in held]}
                path = choose_path(live, int(version))
                if not path:
                    continue
                need = sum(int(e["n"]) for e in path)
                if keys and (len(keys) >= max_experts or size + need > max_bytes):
                    later.append(str(wk))
                    continue
                entries = []
                for e in path:
                    blob = b"".join(bytes(c) for c in held[str(e["cid"])].chunks)
                    entries.append(dict(e, o=size))
                    blobs.append(blob)
                    size += len(blob)
                keys[str(wk)] = entries
        body = json.dumps({"run_id": self.run_id, "ts_ms": int(time.time() * 1000), "keys": keys, "later": later},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = bytes(self._signing_key.sign(SYNC_DOMAIN + body).signature)
        counts = {"experts": len(keys), "blobs": len(blobs), "bytes": size, "later": len(later)}
        return sig + struct.pack(">I", len(body)) + body + b"".join(blobs), counts

    def _expert_op(self, head: Mapping[str, Any]) -> tuple[dict, bytes] | None:
        """The answer (header fields, payload) to one of this module's questions; None for any other."""
        op = head.get("op")
        if op == "expert_sync":
            if not self.policy.sync_batch or self.policy.learner_serves:
                return {"ok": False, "why": "not sealed"}, b""
            have = head.get("have")
            if not isinstance(have, dict):
                return {"ok": False, "why": "malformed"}, b""
            try:
                payload, counts = self.sync_answer(have)
            except (TypeError, ValueError):
                return {"ok": False, "why": "malformed"}, b""
            t = self.totals
            t["sync_batches"] += 1
            t["sync_batch_experts"] += counts["experts"]
            t["sync_batch_blobs"] += counts["blobs"]
            t["sync_batch_bytes"] += len(payload)
            t["sync_batch_experts_left_for_the_next"] += counts["later"]
            t["bytes_to_seed_only_learners"] += counts["bytes"]
            t["questions"] += 1
            t["question_keys"] += len(have)
            return {"ok": True}, payload
        if op == "expert_ping":
            return {"ok": True}, b""
        if op == "expert_owner_map":
            # The bytes of an owner host map an entry names, by their sha-256 id (the request's
            # ``cid`` field, which a signed request covers).  The learner verifies them.
            raw = self.owner_map(str(head.get("cid", "")))
            if raw is None:
                return {"ok": False, "why": "unknown"}, b""
            self.totals["owner_maps_served"] += 1
            return {"ok": True}, raw
        if op == "expert_chunk":
            # A piece of a held blob for a learner that takes everything from seeds (sealed
            # ``learner_serves`` 0).  Not counted against ``seed_copies``: that budget is the seed's
            # share beside serving peers, and such a learner has none.
            if self.policy.learner_serves:
                return {"ok": False, "why": "not sealed"}, b""
            held = self._store.get(str(head.get("cid", "")))
            try:
                i = int(head.get("i", -1))
            except (TypeError, ValueError):
                i = -1
            if held is None or not 0 <= i < held.cl.n or held.chunks[i] is None:
                return {"ok": False, "why": "unknown"}, b""
            data = bytes(held.chunks[i])
            self.totals["chunks_to_seed_only_learners"] += 1
            self.totals["bytes_to_seed_only_learners"] += len(data)
            return {"ok": True, "chunks": int(held.cl.n), "total": int(held.cl.total)}, data
        if op == "expert_index":
            have = head.get("have")
            if not isinstance(have, dict):
                return {"ok": False, "why": "malformed"}, b""
            signed = self.answer(have)
            self.totals["questions"] += 1
            self.totals["question_keys"] += len(have)
            self.totals["answer_bytes"] += len(signed)
            return {"ok": True}, signed
        if op in ("agg_announce", "agg_roster"):
            directory = self.directory
            if directory is None:
                return {"ok": False, "why": "not sealed"}, b""
            if op == "agg_announce":
                import base64

                try:
                    auth = base64.b64decode(str(head.get("auth", "")), validate=True)
                except ValueError:
                    return {"ok": False, "why": "malformed"}, b""
                ok, why = directory.announce(head, auth)
                return {"ok": ok, "why": why}, b""
            return {"ok": True}, directory.roster()
        return None

    # wire 1: a request per connection
    def _serve(self, sock: socket.socket, header: dict, payload: bytes) -> None:
        if header.get("op") in _EXPERT_OPS and self.cfg.auth and self._requester(header) is None:
            # sealed authentication: this module's questions are answered to a ticket holder only
            return self._refuse_auth(sock)
        got = self._expert_op(header)
        if got is None:
            return super()._serve(sock, header, payload)
        self.counters["bytes_control"] += _swarm._send_msg(sock, got[0], got[1])

    # wire 2: requests on the learner's one connection to its seed
    def _serve_op(self, op: Any, head: dict, requester: int, reply: Any) -> None:
        got = self._expert_op(head)
        if got is None:
            return super()._serve_op(op, head, requester, reply)
        self.counters["bytes_control"] += reply(head, got[0], got[1])


def verify_sync_answer(payload: bytes, seed_keys: Sequence[bytes], *, run_id: str, numel: int,
                       max_age_s: float = 600.0) -> tuple[dict[str, list[tuple[dict[str, Any], bytes]]], list[str], list[str]]:
    """A seed's one response for many experts (``sync_answer``), checked: the signature of a sealed
    seed key over the map, the run, the age, and every blob against the content id the signed map
    gives it.  Returns (expert -> [(entry, published frame)] in path order, experts left for the
    next question, experts with a blob that did not match).  An expert with a blob that does not
    match gives nothing; the other experts of the response are unaffected."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if len(payload) < 68:
        raise ExpertSwarmError("short answer")
    sig = bytes(payload[:64])
    (n,) = struct.unpack(">I", payload[64:68])
    if n > len(payload) - 68:
        raise ExpertSwarmError("malformed answer")
    body, blobs = bytes(payload[68:68 + n]), memoryview(payload)[68 + n:]
    for key in seed_keys:
        try:
            VerifyKey(bytes(key)).verify(SYNC_DOMAIN + body, sig)
            break
        except BadSignatureError:
            continue
    else:
        raise ExpertSwarmError("the answer is not signed by a sealed seed key")
    doc = json.loads(body.decode("utf-8"))
    if str(doc.get("run_id")) != str(run_id):
        raise ExpertSwarmError("the answer is for another run")
    if abs(time.time() - float(doc.get("ts_ms", 0)) / 1000.0) > float(max_age_s):
        raise ExpertSwarmError("the answer is too old")
    keys, later = doc.get("keys"), doc.get("later")
    if not isinstance(keys, dict) or not isinstance(later, list):
        raise ExpertSwarmError("malformed answer")
    out: dict[str, list[tuple[dict[str, Any], bytes]]] = {}
    bad: list[str] = []
    for wk, path in keys.items():
        frames: list[tuple[dict[str, Any], bytes]] = []
        try:
            for entry in path:
                o, ln = int(entry["o"]), int(entry["n"])
                if o < 0 or ln < 0 or o + ln > len(blobs):
                    raise ExpertSwarmError("a blob lies outside the response")
                blob = bytes(blobs[o:o + ln])
                if _swarm.cid_of(blob) != str(entry["cid"]):
                    raise ExpertSwarmError("a blob does not match its content id")
                if int(entry.get("z", 0)):
                    from mesh.runtime.trunk_syncer import zblob

                    blob = zblob.unwrap(blob, numel=int(numel))
                frames.append((dict(entry), blob))
        except (KeyError, TypeError, ValueError):      # a blob that does not match or does not unpack
            bad.append(str(wk))
            continue
        out[str(wk)] = frames
    return out, [str(x) for x in later], bad


def verify_answer(signed: bytes, seed_keys: Sequence[bytes], *, run_id: str, max_age_s: float = 600.0) -> dict[str, list[dict[str, Any]]]:
    """The paths of a seed's answer, after its signature (one of the sealed seed keys), run and age."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if len(signed) < 64:
        raise ExpertSwarmError("short answer")
    sig, body = bytes(signed[:64]), bytes(signed[64:])
    for key in seed_keys:
        try:
            VerifyKey(bytes(key)).verify(INDEX_DOMAIN + body, sig)
            break
        except BadSignatureError:
            continue
    else:
        raise ExpertSwarmError("the answer is not signed by a sealed seed key")
    doc = json.loads(body.decode("utf-8"))
    if str(doc.get("run_id")) != str(run_id):
        raise ExpertSwarmError("the answer is for another run")
    if abs(time.time() - float(doc.get("ts_ms", 0)) / 1000.0) > float(max_age_s):
        raise ExpertSwarmError("the answer is too old")
    keys = doc.get("keys")
    if not isinstance(keys, dict):
        raise ExpertSwarmError("malformed answer")
    return {str(wk): list(path) for wk, path in keys.items()}


class ExpertDeltaClient:
    """A learner's side: one transport node, the question to a seed, the blobs by content id."""

    def __init__(self, policy: ExpertSwarmPolicy, seeds: Sequence[str], *, run_id: str, node_id: int, numel: int,
                 node: Any | None = None, identity: Any | None = None, mirrors: Sequence[str] = ()) -> None:
        self.policy = policy
        # Sealed mirrors (``sealed_mirror_urls``): asked first, over connections this learner opens.
        self.mirror = None
        if mirrors:
            from mesh.participant.blob_mirror import MirrorClient

            self.mirror = MirrorClient(tuple(str(u) for u in mirrors), timeout_s=10.0)
        self.seeds = [str(s) for s in seeds if str(s)]
        self.run_id = str(run_id)
        self.numel = int(numel)
        # ``identity`` (the transport's SwarmIdentity: the learner's own admitted key) is needed under
        # sealed ``auth``: the node then asks a seed for a ticket and signs every request.
        self.node = node if node is not None else _swarm.node_class(policy.cfg)(
            int(node_id), policy.cfg, self.seeds, run_id=self.run_id, identity=identity)
        self._own_node = node is None
        self._started = False
        # Sealed ``learner_serves`` 0: the node above is never started (it is kept for the identity and
        # the signed greeting under sealed authentication, and opens nothing by itself); every question
        # and every blob goes over ``self.link``.
        self.seed_only = not int(getattr(policy, "learner_serves", 1)) and node is None
        self.link = SeedLink(self) if self.seed_only else None
        self.stats = {
            "questions": 0, "questions_failed": 0, "answer_bytes": 0, "blobs": 0, "blobs_failed": 0,
            "bytes_from_peers": 0, "bytes_from_seeds": 0, "bytes_from_seeds_after_the_deadline": 0,
            "bytes_wasted": 0, "frames_unpacked": 0, "frame_bytes": 0, "peers_banned_for_bad_bytes": 0,
            "peers_banned_for_stalling": 0,
        }
        if self.mirror is not None:
            self.stats.update({"bytes_from_mirrors": 0, "blobs_from_mirrors": 0, "mirror_misses": 0,
                               "mirror_wrong_bytes": 0})
        self._lock = threading.Lock()

    def _from_mirror(self, entry: Mapping[str, Any]) -> bytes | None:
        """The blob a signed entry names, from a mirror; None when no mirror gave exactly it."""
        name = str(entry.get("m", "") or "")
        try:
            cid = bytes.fromhex(name)
            limit = int(entry["n"])
        except (KeyError, TypeError, ValueError):
            cid, limit = b"", 0
        if not cid or limit <= 0:
            with self._lock:
                self.stats["mirror_misses"] += 1
            return None
        rejected = self.mirror.rejected
        raw = self.mirror.get(cid, limit)          # verified by the mirror client against the signed sha-256 id
        with self._lock:
            self.stats["mirror_wrong_bytes"] += self.mirror.rejected - rejected
            if raw is None or len(raw) != limit or _swarm.cid_of(raw) != str(entry["cid"]):
                self.stats["mirror_misses"] += 1
                return None
            self.stats["bytes_from_mirrors"] += len(raw)
            self.stats["blobs_from_mirrors"] += 1
        return bytes(raw)

    def start(self) -> None:
        if self.seed_only:
            self._started = True
            return
        if self._own_node and not self._started:
            self.node.start()
            self._started = True

    def stop(self) -> None:
        if self.seed_only:
            self.link.close()
            self._started = False
            return
        if self._own_node and self._started:
            self.node.stop()
            self._started = False

    def seed_call(self, header: Mapping[str, Any], *, timeout_s: float | None = None) -> tuple[dict, bytes] | None:
        """One question to a seed and its answer; None when no seed answered.  On wire 2 it travels on
        the node's one persistent connection to its seed; on wire 1 it is a connection of its own."""
        self.start()
        timeout = float(timeout_s) if timeout_s is not None else max(1.0, self.policy.cfg.peer_deadline_ms / 1000.0)
        head_out = dict(header)
        head_out["from"] = self.node.node_id
        if self.seed_only:
            return self.link.call(head_out, timeout_s=timeout)
        if wire_of(self.policy.cfg) == 2:
            # the node dials its seed in the background and not more than twice a second: wait for it briefly
            conn = self.node._seed()
            wait_until = time.monotonic() + min(2.0, timeout)
            while conn is None and time.monotonic() < wait_until:
                time.sleep(0.1)
                conn = self.node._seed()
            if conn is None:
                return None
            done = threading.Event()
            box: list[tuple[dict | None, bytes]] = []

            def _cb(head: dict | None, body: bytes) -> None:
                box.append((head, body))
                done.set()

            if not conn.call(head_out, _cb) or not done.wait(timeout) or box[0][0] is None:
                return None
            return dict(box[0][0]), bytes(box[0][1])
        order = self.seeds[self.node.node_id % len(self.seeds):] + self.seeds[: self.node.node_id % len(self.seeds)] if self.seeds else []
        for seed in order:
            try:
                # the node's own request: under sealed authentication it carries the ticket and a signature
                head, body, _n = self.node._ask(seed, head_out, timeout_s=timeout)
            except (OSError, ValueError, _swarm.SwarmError):
                continue
            return dict(head), bytes(body)
        return None

    def ask(self, have: Mapping[str, int]) -> dict[str, list[dict[str, Any]]] | None:
        """Paths for the experts named (held version, -1 for none); None when no seed answered."""
        got = self.seed_call({"op": "expert_index", "have": {str(k): int(v) for k, v in have.items()}})
        if got is not None and got[0].get("ok"):
            try:
                paths = verify_answer(got[1], self.policy.cfg.seed_keys, run_id=self.run_id)
            except (ValueError, _swarm.SwarmError):
                paths = None
            if paths is not None:
                with self._lock:
                    self.stats["questions"] += 1
                    self.stats["answer_bytes"] += len(got[1])
                # only experts that were asked about, only forward
                return {wk: path for wk, path in paths.items() if wk in have}
        with self._lock:
            self.stats["questions_failed"] += 1
        return None

    def owner_map(self, sha: str) -> bytes | None:
        """The bytes with this sha-256 id (an owner host map an entry of either wire form names): from
        a sealed mirror first, else from a seed.  None when nobody gave exactly those bytes.  The
        caller verifies that they are a map of the run (the kit's client does, against the quorum)."""
        sha = str(sha)
        if self.mirror is not None:
            from mesh.wire import ids

            try:
                raw = self.mirror.get(ids.CID_PREFIX + bytes.fromhex(sha), OWNER_MAP_MAX_BYTES)
            except ValueError:
                raw = None
            got = owner_map_checked(sha, raw)
            if got is not None:
                return got
        res = self.seed_call({"op": "expert_owner_map", "cid": sha})
        if res is None or not res[0].get("ok"):
            return None
        return owner_map_checked(sha, res[1])

    @property
    def sync_batch(self) -> bool:
        """Sealed ``sync_batch``: this learner asks once and takes one response for all its experts.
        Not under sealed mirrors: a response made for one learner's version vector has no content id
        a mirror could serve it under, so with mirrors the blobs are fetched one by one, mirror first."""
        return bool(self.seed_only and int(getattr(self.policy, "sync_batch", 0)) and self.mirror is None)

    def sync(self, have: Mapping[str, int]) -> tuple[dict[str, list[tuple[dict[str, Any], bytes]]], list[str], list[str]] | None:
        """ONE question, ONE response: the frames that take every expert of ``have`` forward
        (``verify_sync_answer``).  None when no seed answered or the response is not a sealed seed's."""
        got = self.link.call({"op": "expert_sync", "have": {str(k): int(v) for k, v in have.items()},
                              "from": self.node.node_id}, timeout_s=60.0)
        if got is not None and got[0].get("ok"):
            try:
                frames, later, bad = verify_sync_answer(got[1], self.policy.cfg.seed_keys, run_id=self.run_id,
                                                        numel=self.numel)
            except (ValueError, struct.error, _swarm.SwarmError):
                frames = None
            if frames is not None:
                frames = {wk: fr for wk, fr in frames.items() if wk in have}     # only what was asked about
                with self._lock:
                    st = self.stats
                    st["questions"] += 1
                    # the signed part and the framing; the blobs are counted as bytes from seeds below
                    st["answer_bytes"] += len(got[1]) - sum(int(e["n"]) for fr in frames.values() for e, _f in fr)
                    st["sync_batches"] = st.get("sync_batches", 0) + 1
                    st["sync_batch_experts"] = st.get("sync_batch_experts", 0) + len(frames)
                    st["blobs_failed"] += len(bad)
                    for fr in frames.values():
                        for entry, frame in fr:
                            st["blobs"] += 1
                            st["bytes_from_seeds"] += int(entry["n"])
                            st["frame_bytes"] += len(frame)
                            st["frames_unpacked"] += int(bool(int(entry.get("z", 0))))
                return frames, [wk for wk in later if wk in have], [wk for wk in bad if wk in have]
        with self._lock:
            self.stats["questions_failed"] += 1
        return None

    def _from_transport(self, entry: Mapping[str, Any]) -> bytes | None:
        res = self.link.fetch(str(entry["cid"])) if self.seed_only else self.node.fetch(str(entry["cid"]))
        with self._lock:
            st = self.stats
            st["bytes_from_peers"] += int(res.bytes_peer)
            st["bytes_from_seeds"] += int(res.bytes_seed)
            st["bytes_from_seeds_after_the_deadline"] += int(res.bytes_seed_forced)
            st["bytes_wasted"] += int(res.bytes_wasted)
            st["peers_banned_for_bad_bytes"] += int(res.banned_garbage)
            st["peers_banned_for_stalling"] += int(res.banned_stall)
            if res.blob is None:
                st["blobs_failed"] += 1
                return None
            st["blobs"] += 1
        return bytes(res.blob)

    def frame(self, entry: Mapping[str, Any]) -> bytes | None:
        """The published frame an index entry names, from peers first; None when the transport gave nothing.
        Under sealed ``learner_serves`` 0: from a seed, over the learner's own connection, and nowhere else."""
        blob = self._from_mirror(entry) if self.mirror is not None else None
        if blob is None:
            blob = self._from_transport(entry)
            if blob is None:
                return None
        else:
            with self._lock:
                self.stats["blobs"] += 1
        if int(entry.get("z", 0)):
            from mesh.runtime.trunk_syncer import zblob

            try:
                blob = zblob.unwrap(blob, numel=self.numel)
            except zblob.ZBlobError:
                with self._lock:
                    self.stats["blobs_failed"] += 1
                return None
            with self._lock:
                self.stats["frames_unpacked"] += 1
        with self._lock:
            self.stats["frame_bytes"] += len(blob)
        return blob


class SeedLink:
    """A learner's ONE outbound connection to a seed (sealed ``learner_serves`` 0).

    It is opened by the learner, greeted as the transport greets a seed (under sealed authentication
    with the learner's ticket and signature, and the seed's signed answer is checked), kept open
    by a ping when idle, and dialled again (the next seed first) when it breaks.  Nothing listens;
    the greeting carries no address, and the learner never asks a seed for other learners.  A blob
    is taken piece by piece and is returned only if the whole of it hashes to the content id asked
    for, which comes from a seed's SIGNED answer."""

    PING_S = 2.0

    def __init__(self, client: "ExpertDeltaClient") -> None:
        self.client = client
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._rid = 0
        self._seed_i = int(client.node.node_id) % max(1, len(client.seeds))
        self._last = 0.0
        self._closed = False
        self._pinger: threading.Thread | None = None
        self.counters = {"connections": 0, "dial_failures": 0, "pings": 0, "requests": 0, "broken": 0}

    def _dial(self) -> socket.socket | None:
        node, seeds = self.client.node, self.client.seeds
        for _ in range(len(seeds)):
            addr = seeds[self._seed_i % len(seeds)]
            sock = None
            try:
                hello = node._hello(addr)
                host, _, port = addr.rpartition(":")
                sock = socket.create_connection((host, int(port)), timeout=5.0)
                sock.settimeout(5.0)
                _swarm._send_msg(sock, hello)
                head, _body = _swarm._recv_msg(sock)
                if node._check_hello_ok(head, expect=None, nonce=str(hello["nonce"]), seed=True) is not None:
                    self.counters["connections"] += 1
                    return sock
            except (OSError, ValueError, _swarm.SwarmError):
                pass
            if sock is not None:
                sock.close()
            self.counters["dial_failures"] += 1
            self._seed_i += 1
        return None

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self.counters["broken"] += 1
            self._seed_i += 1

    def _exchange(self, header: Mapping[str, Any], timeout_s: float) -> tuple[dict, bytes] | None:
        # the caller holds the lock
        if self._sock is None:
            self._sock = self._dial()
            if self._sock is None:
                return None
        self._rid += 1
        rid = self._rid
        try:
            self._sock.settimeout(max(0.5, float(timeout_s)))
            _swarm._send_msg(self._sock, dict(header, id=rid))
            while True:
                head, body = _swarm._recv_msg(self._sock)
                if head.get("re") == rid:          # anything else is a seed's notice to its connections
                    self._last = time.monotonic()
                    return dict(head), bytes(body)
        except (OSError, ValueError, struct.error, _swarm.SwarmError):
            self._drop()
            return None

    def call(self, header: Mapping[str, Any], *, timeout_s: float = 5.0) -> tuple[dict, bytes] | None:
        with self._lock:
            if self._closed:
                return None
            self.counters["requests"] += 1
            got = self._exchange(header, timeout_s)
            if got is None:                        # once more on a new connection (the next seed first)
                got = self._exchange(header, timeout_s)
            if self._pinger is None:
                self._pinger = threading.Thread(target=self._ping_loop, name="expert-seed-link-ping", daemon=True)
                self._pinger.start()
            return got

    def _ping_loop(self) -> None:
        while not self._closed:
            time.sleep(self.PING_S / 4.0)
            with self._lock:
                if self._closed or self._sock is None or time.monotonic() - self._last < self.PING_S:
                    continue
                self.counters["pings"] += 1
                self._exchange({"op": "expert_ping", "from": self.client.node.node_id}, 3.0)

    def fetch(self, cid: str) -> Any:
        """The blob with this content id from a seed, as the transport's fetch result."""
        t0 = time.monotonic()
        res = _swarm.FetchResult(None)
        parts: list[bytes] = []
        n = 1
        i = 0
        while i < n:
            got = self.call({"op": "expert_chunk", "cid": cid, "i": i, "from": self.client.node.node_id})
            if got is None or not got[0].get("ok"):
                res.why = "seed" if got is None else str(got[0].get("why", "refused"))
                res.bytes_wasted = sum(len(x) for x in parts)
                res.seconds = time.monotonic() - t0
                return res
            n = max(1, min(int(got[0].get("chunks", 1) or 1), 1 << 20))
            parts.append(got[1])
            i += 1
        blob = b"".join(parts)
        res.seconds = time.monotonic() - t0
        if _swarm.cid_of(blob) != cid:
            # a seed is trusted; this is a broken transfer or a broken seed, and nothing is installed
            res.why = "hash"
            res.bytes_wasted = len(blob)
            return res
        res.blob = blob
        res.bytes_seed = len(blob)
        return res

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None


# ------------------------------------------------------------------------------ the seed process

def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class RelayFollower:
    """Reads its relay's expert version log as one consumer and hands every frame to the seed."""

    def __init__(self, seed: ExpertDeltaSeed, stub: Any, *, run_id: str, max_full_copies_per_pass: int = 16) -> None:
        self.seed = seed
        self.stub = stub
        self.run_id = str(run_id)
        self.max_full = int(max_full_copies_per_pass)
        self.counters = {"passes": 0, "relay_items": 0, "relay_bytes_read_loopback": 0, "relay_read_errors": 0,
                         "full_copies_asked": 0, "frames_not_parsed": 0,
                         "relay_statements": 0, "relay_owner_maps": 0, "frames_with_a_statement": 0}
        self.last_error = ""
        self._maps: dict[str, bytes] = {}     # owner host maps the relay showed, by sha-256 id

    def _pull(self, have: list, *, want_all: bool) -> int:
        from mesh.runtime.backbone import backbone_pb2 as pb

        from mesh.runtime.backbone import evl_writer_statements as _EWS

        got = 0
        for _ in range(64):
            req = pb.SyncExpertsRequest(run_id=self.run_id, composer_id=SEED_COMPOSER_ID, want_all=want_all,
                                        max_bytes=64 * 1024 * 1024, accept_jump_patches=True, have=have)
            truncated = False
            n = 0
            # Asked as a learner asks (request metadata x-mesh-evl-writer-stmts): under trusted owner
            # hosting the relay then sends, BEFORE each version, the slot holder's statement of it and,
            # before the first statement of a stream that needs it, the owner host map it verifies
            # under.  The follower names no map as known, so every map a statement of this stream
            # needs is shown in this stream.  A relay without owner hosting sends nothing more.
            shown: list[str] = []                               # the maps of this stream, in order
            just_shown = ""                                     # the map sent directly before a statement: its own
            stmts: dict[tuple[str, int, str], tuple[bytes, list[str]]] = {}
            for msg in self.stub.SyncExperts(req, timeout=120.0, metadata=_EWS.request_metadata()):
                if msg.done and msg.truncated:
                    truncated = True
                for item in msg.items:
                    kind = str(getattr(item, "kind", "") or "")
                    if kind == _EWS.KIND_OWNER_MAP:
                        raw = bytes(item.payload)
                        if 0 < len(raw) <= OWNER_MAP_MAX_BYTES:
                            just_shown = hashlib.sha256(raw).hexdigest()
                            self._maps.pop(just_shown, None)
                            self._maps[just_shown] = raw
                            while len(self._maps) > _SEED_OWNER_MAPS_KEPT:
                                self._maps.pop(next(iter(self._maps)))
                            if just_shown not in shown:
                                shown.append(just_shown)
                            self.counters["relay_owner_maps"] += 1
                        continue
                    if kind == _EWS.KIND_STATEMENT:
                        raw = bytes(item.payload)
                        if 0 < len(raw) <= STATEMENT_MAX_BYTES:
                            under = [just_shown] if just_shown else list(reversed(shown))[:_ENTRY_OWNER_MAPS_MAX]
                            stmts[(str(item.wire_key), int(item.new_version), str(item.new_checksum))] = (raw, under)
                            self.counters["relay_statements"] += 1
                        just_shown = ""
                        continue
                    just_shown = ""
                    statement, under = stmts.pop(
                        (str(item.wire_key), int(item.new_version), str(item.new_checksum)), (b"", []))
                    payload = bytes(item.payload)
                    if not payload and item.cid:
                        try:
                            payload = b"".join(bytes(ch.payload) for ch in self.stub.FetchBlob(
                                pb.BlobRequest(run_id=self.run_id, cid=str(item.cid)), timeout=120.0))
                        except Exception as exc:  # noqa: BLE001 - superseded meanwhile: the next pass names the newer one
                            self.last_error = f"blob: {type(exc).__name__}: {str(exc)[:160]}"
                            continue
                    if not payload:
                        continue
                    self.counters["relay_items"] += 1
                    self.counters["relay_bytes_read_loopback"] += len(payload)
                    try:
                        if statement:
                            self.seed.add_frame(payload, statement=statement,
                                                owner_maps=[self._maps[s] for s in under if s in self._maps])
                            self.counters["frames_with_a_statement"] += 1
                        else:
                            self.seed.add_frame(payload)
                    except Exception as exc:  # noqa: BLE001
                        self.counters["frames_not_parsed"] += 1
                        self.last_error = f"frame: {type(exc).__name__}: {str(exc)[:160]}"
                        continue
                    n += 1
            got += n
            if not truncated or n == 0:
                break
            if want_all:
                have = self._have()
        return got

    def _have(self) -> list:
        from mesh.runtime.backbone import backbone_pb2 as pb

        return [pb.StateHave(wire_key=wk, version=int(v), checksum=str(cs)) for wk, (v, cs) in self.seed.newest().items()]

    def once(self) -> int:
        from mesh.runtime.backbone import backbone_pb2 as pb

        self.counters["passes"] += 1
        got = 0
        try:
            got += self._pull(self._have(), want_all=True)
            stale = self.seed.keys_wanting_a_full_copy()[: self.max_full]
            if stale:
                for wk in stale:
                    self.seed.forget_full_copy_if_gone(wk)
                self.counters["full_copies_asked"] += len(stale)
                got += self._pull([pb.StateHave(wire_key=wk, version=-1, checksum="") for wk in stale], want_all=False)
        except Exception as exc:  # noqa: BLE001 - the relay is busy or restarting: try again
            self.counters["relay_read_errors"] += 1
            self.last_error = f"sync: {type(exc).__name__}: {str(exc)[:200]}"
        return got


def _serve_main(args: argparse.Namespace) -> int:
    from nacl.signing import SigningKey

    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
    from mesh.runtime.backbone.tls import make_grpc_channel
    from mesh.runtime.expert_owner_host import slot_shape
    from mesh.runtime.expert_owner_hosts import _load_run_object
    from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

    ro = _load_run_object(Path(args.run_object))
    env = (extract_sealed_expert_lane_config(ro) or {}).get("env") or {}
    try:
        policy = sealed_expert_swarm(env)
    except ExpertSwarmError as exc:
        print(f"sealed expert swarm refused: {exc}", file=sys.stderr)
        return 2
    if policy is None:
        print(f"{SEALED_SWARM} is not sealed: nothing to serve", file=sys.stderr)
        return 2
    key = SigningKey(Path(args.key_file).read_bytes())
    if bytes(key.verify_key) not in policy.cfg.seed_keys:
        print("this seed's public key is not among the sealed seed keys", file=sys.stderr)
        return 2
    shape = slot_shape(ro)
    admitted = None
    if int(getattr(policy.cfg, "auth", 0) or 0):
        # Sealed authentication: tickets only for keys the run admits now, read as the trunk lane's seed reads them.
        from mesh.runtime.trunk_syncer import swarm_seed as _swarm_seed

        if getattr(args, "admitted_nodes_file", ""):
            admitted = _swarm_seed.admission_check_of_file(args.admitted_nodes_file)
        elif args.etcd:
            admitted = _swarm_seed._admission_check(str(args.run_object), str(args.etcd), str(getattr(args, "hwm_path", "") or ""))
        if admitted is None:
            print(f"{SEALED_SWARM}.auth is sealed: the seed needs --etcd of a run with open admission, or --admitted-nodes-file",
                  file=sys.stderr)
            return 2
    seed = ExpertDeltaSeed(policy, key, run_id=str(ro["run_id"]), numel=2 * shape["inter"] * shape["d_in"],
                           bind_host=args.bind_host, port=int(args.port), admitted=admitted)
    addr = seed.start()
    if getattr(args, "mirror_dir", ""):
        seed.set_mirror_dir(args.mirror_dir)
    if args.port_file:
        _write_json(Path(args.port_file), {"addr": addr, "pid": os.getpid()})
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    channel = make_grpc_channel(
        args.relay,
        options=[("grpc.max_send_message_length", 128 << 20), ("grpc.max_receive_message_length", 128 << 20)],
    )
    follower = RelayFollower(seed, pb_grpc.BackboneStub(channel), run_id=str(ro["run_id"]))
    verifier = None
    from mesh.runtime import expert_agg as _agg

    try:
        agg_policy = _agg.sealed_agg_policy(env)
    except _agg.AggError as exc:
        print(f"sealed aggregation refused: {exc}", file=sys.stderr)
        return 2
    if agg_policy is not None:
        if not args.etcd:
            print("group aggregation is sealed: the seed needs --etcd (it verifies who announces and reads the bans)", file=sys.stderr)
            return 2
        verifier, guard, store = _learner_guard(ro, [e for e in str(args.etcd).split(",") if e])
        seed.directory = _agg.AggDirectory(agg_policy, run_id=str(ro["run_id"]), signing_key=key, guard=guard, store=store)
    started = time.time()
    last_status = 0.0

    def status() -> dict:
        return {"addr": addr, "relay": args.relay, "pid": os.getpid(), "started_unix": started, "now_unix": time.time(),
                "experts": len(seed.newest()), "totals": dict(seed.totals), "follower": dict(follower.counters),
                "last_relay_read_error": follower.last_error,
                "directory": dict(seed.directory.counters) if seed.directory is not None else None,
                "counters": {k: int(v) for k, v in sorted(seed.counters.items())}}

    print(f"[expert delta seed] pid={os.getpid()} addr={addr} relay={args.relay}", flush=True)
    while not stop.is_set():
        got = follower.once()
        if args.status_out and time.monotonic() - last_status >= 1.0:
            _write_json(Path(args.status_out), status())
            last_status = time.monotonic()
        stop.wait(0.05 if got else float(args.poll_s))
    if args.status_out:
        _write_json(Path(args.status_out), status())
    seed.stop()
    if verifier is not None:
        try:
            verifier.stop_cache()
        except Exception:  # noqa: BLE001
            pass
    return 0


def _learner_guard(ro: Mapping[str, Any], etcd: Sequence[str]):
    """The learner verifier a trusted host uses (as an owner slot builds it): admitted key, valid session."""
    from mesh.control import learner_tier as LT
    from mesh.control import schema as S
    from mesh.control.client import EtcdControlStore
    from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard
    from mesh.wire import ids

    store = EtcdControlStore(list(etcd))
    rp = S.Partition(str(ro["run_id"]), "relays")

    def _active_relays() -> dict[bytes, bytes]:
        out: dict[bytes, bytes] = {}
        rows, _ = store.range_prefix(rp.key("relay/"), page=256)
        for row in rows:
            try:
                rec = S.RELAY_RECORD.decode(row.value)
                if rec.get("status") == "active":
                    peer = bytes(rec["peer_id"])
                    out[peer] = ids.pubkey_from_peer_id(peer)
            except Exception:  # noqa: BLE001
                continue
        return out

    verifier = LT.LearnerAuthVerifier(store, dict(ro), active_relays=_active_relays,
                                      admission_store=LT.LearnerAdmissionStore(store, dict(ro)))
    verifier.start_cache()
    return verifier, LearnerEvidenceGuard(verifier), store


def _init_key(path: Path) -> int:
    from nacl.signing import SigningKey

    if path.exists():
        print(f"refusing to overwrite {path}", file=sys.stderr)
        return 2
    key = SigningKey.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(bytes(key))
    print(bytes(key.verify_key).hex())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The expert delta seed beside one relay")
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("init-key")
    k.add_argument("--key-file", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--relay", required=True)
    s.add_argument("--run-object", required=True)
    s.add_argument("--key-file", required=True)
    s.add_argument("--bind-host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--port-file", default="")
    s.add_argument("--status-out", default="")
    s.add_argument("--poll-s", type=float, default=0.5)
    s.add_argument("--mirror-dir", default="",
                   help="a directory a blob mirror serves (mesh.participant.blob_mirror): every held blob is also "
                        "written there by its sha-256 content id and the signed answers name it")
    s.add_argument("--etcd", default="", help="control store endpoints (needed when group aggregation or authentication is sealed)")
    s.add_argument("--admitted-nodes-file", default="", help="under sealed authentication: the relay's file of admitted node keys")
    s.add_argument("--hwm-path", default="")
    args = ap.parse_args(argv)
    if args.cmd == "init-key":
        return _init_key(Path(args.key_file))
    return _serve_main(args)


if __name__ == "__main__":
    sys.exit(main())
