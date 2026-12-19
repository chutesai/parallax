"""Trunk client for the M0 canonical chain (NEXT_RUN_CONTRACT_20260904 §1,
§2 and §10; POSTMORTEM_51f5 RC-1/RC-1b).

This replaces the hose / settle / held-offer machinery of
`backbone/csrda_client.py` + `csrda_hose.py` for the next generation with
one rule: a fragment applies ONLY record `applied_seq + 1` of its canonical
chain, verified against the record's predecessor hash, pre-digest, delta
digest and post-digest, and every applied transition is journaled
atomically with the cursor advance. There is no hole resolution, no
lookahead, no settle probe, no fence and no held offer: a node that is
behind keeps training, contributes nothing (`may_contribute` is False)
and catches up with the composed payload the relay materialises (O(1) in
the number of missed rounds) or, failing that, with the records in order.

What is reused, not redefined
  * `mesh.runtime.canonical_root` -- GlobalRoot, ChainRecord, OfferBinding,
    verify_chain, blake, tensor_digest, fragment_state_digest.
  * `mesh.runtime.backbone.csrda_wire` -- the CSRR codec of an UPDATE delta.
  * `mesh.runtime.coupled_sparse_rda` -- `_encode_fragment_lanes`,
    `_csrda_merged_from_result` and `_apply_merged_fragment`: the ONE
    implementation of the transition math (CSRDA_APPLY_ABI), run here in
    the exclusion shape a pure consumer takes (parameters aliased to the
    references, zero debt, `included=False`), exactly as
    `mesh/tracker/csrda_applier.py` does.

Fragment state and digest
  The replicated trunk state of a fragment is its reference slices (live
  ref dtype, bf16 in production) AND its fp32 outer-momentum slices:
  momentum is folded into every applied correction, so two nodes with equal
  references but different momentum diverge on the next apply. The digest
  of a fragment is therefore

      fragment_digest_of({"ref:<key>": ref, "mom:<key>": momentum, ...})
      == fragment_state_digest(sorted (name, tensor_digest(bytes, dtype, shape)))

  `fragment_digest_of` (this module) is the function the relay's
  post-state-digest callback, the offline verifier and the watchers must
  share; `FragmentState.tensors()` produces the named mapping it hashes.
  `apply_csrda_delta` is the shared UPDATE transition; the relay computes a
  record's `post_digest` by running it on its own canonical copy.

Durable state and the journal (requirement 1)
  `journal_dir/trunk_journal.sqlite3` (WAL, synchronous=FULL) holds, per
  fragment, the cursor `(seq, digest, record_hash)`, an optional pending
  INTENT and the log of committed transitions
  `(fragment, seq_from, seq_to, kind, record_hash, post_digest)`.
  `journal_dir/state/f<id>.mts` holds the fragment's tensors (state blob,
  content-addressed by digest; the seq lives in the journal only, so a NOOP
  never rewrites a state file). Every transition runs

      1. INTENT   journal row (kind, seq range, record hash, pre/post digest)
                  committed with fsync;
      2. APPLY    the transition math on CLONES of the fragment state (any
                  failure -- decode, math, digest mismatch -- leaves the
                  installed state untouched); the clones' digest MUST equal
                  the record's post_digest, else the transition is refused
                  and the intent dropped;
      3. DURABLE  the new state blob is written to a temp file, fsynced and
                  renamed over the fragment's state file (atomic);
      4. INSTALL  the clones are copied into the live (aliased) tensors;
      5. COMMIT   one sqlite transaction: transitions row + cursor advance
                  + intent delete.

  Recovery protocol (on open of an existing journal dir), per fragment:
      * recompute the digest of the tensors in the state file (never trust
        its header);
      * no pending intent: the digest must equal the cursor digest, else
        the node's trunk is corrupt and it must hydrate (TrunkStateMismatch);
      * pending intent and file digest == intent.post_digest: the apply
        landed durably but the commit did not -- FINISH the transition
        (commit the journal row, advance the cursor);
      * pending intent and file digest == intent.pre_digest (== cursor
        digest): the apply never landed -- DROP the intent; the node is
        exactly at the record's predecessor and rolls forward through the
        ordinary in-order path (`catch_up` re-fetches the record);
      * anything else: TrunkStateMismatch (hydrate).
  A transition is thus applied exactly once or not at all; a crash at any
  point leaves the node exactly at the record or exactly before it. (A
  NOOP's pre and post digests are equal, so a pending NOOP intent is always
  finished.) In-process, an ordinary `Exception` before the durable write
  (refusal, decode/math failure) drops the intent and leaves the node at
  the predecessor; a `BaseException` (KeyboardInterrupt, SystemExit, a
  simulated crash) or any failure after the durable write poisons the
  client (`fatal`) -- only a re-open reconciles, exactly like a process
  death would.

Contribution gating (requirement 3)
  `may_contribute(fragment)` is True only when the node's GlobalRoot hash
  equals the authority's current root hash (via `fetch_root()`), the node
  is in the owner roster and its incarnation is current. Training is never
  fenced by this client.

Numeric ABI
  The apply math uses fp32 reductions whose result depends on the torch
  thread count. Post-digests only match across relay, boxes and verifiers
  under one pinned ABI (1 intra-op / 1 inter-op thread, same torch build);
  the client refuses to construct in an unpinned process unless
  `require_pinned_numeric_abi=False` is passed explicitly, and records the
  ambient fingerprint in the journal meta and in `report()`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from mesh.control import schema as _EfS
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.canonical_root import (
    GENESIS_PREV,
    NOOP,
    UPDATE,
    ChainRecord,
    GlobalRoot,
    OfferBinding,
    blake,
    canonical_json,
    fragment_state_digest,
    tensor_digest,
    verify_chain,
)
from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    TensorFragmentView,
    _apply_merged_fragment,
    _csrda_key_order,
    _csrda_merged_from_result,
    _encode_fragment_lanes,
)
from mesh.tracker.roots import capture_numeric_abi, require_pinned_abi

JOURNAL_FILENAME = "trunk_journal.sqlite3"
STATE_DIRNAME = "state"
JOURNAL_SCHEMA = 1

REF_PREFIX = "ref:"
MOM_PREFIX = "mom:"

KIND_GENESIS = "GENESIS"
KIND_COMPOSED = "COMPOSED"

# Fault-injection points (tests simulate a crash by raising from the
# injector at one of these). Order within one transition:
FAULT_INTENT_WRITTEN = "intent_written"   # intent durable, nothing applied
FAULT_STATE_WRITTEN = "state_written"     # new state durable, not installed
FAULT_INSTALLED = "installed"             # installed in RAM, not committed


class TrunkError(RuntimeError):
    """Base of every trunk-client failure."""


class TrunkRefused(TrunkError):
    """A record/delta was refused BEFORE anything changed (state, cursor and
    journal untouched). `reason` is one of: wrong_fragment, wrong_epoch,
    seq_gap, prev_hash, pre_digest, missing_delta, delta_digest,
    noop_with_delta, post_digest_mismatch, composed_range, composed_layout,
    intent_pending, fatal."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class TrunkStateMismatch(TrunkError):
    """The installed/durable tensors do not match the journal: the node
    must hydrate from a certified state (contract §2.2)."""


class TrunkJournalError(TrunkError):
    """The journal is unusable for this node/run (schema, epoch, layout)."""


# ---------------------------------------------------------------------------
# Digest: THE shared definition (relay post-state callback, verifier, watchers)
# ---------------------------------------------------------------------------


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Canonical bytes of a tensor AT ITS dtype (bf16 refs hash their bf16
    bytes; an fp32 reinterpretation would agree while the physics forked)."""
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    if t.dtype == torch.bfloat16 or t.dtype == torch.float16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


def _tensor_byte_view(tensor: torch.Tensor) -> memoryview:
    """Zero-copy 1-D unsigned byte memoryview of a tensor AT ITS dtype."""
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    if t.dtype == torch.bfloat16 or t.dtype == torch.float16:
        arr = t.view(torch.int16).numpy().reshape(-1)
    else:
        arr = t.numpy().reshape(-1)
    return memoryview(arr).cast("B")


_DIGEST_PARALLEL_MIN_BYTES = 4 * 1024 * 1024
_DIGEST_MAX_WORKERS = min(6, max(4, os.cpu_count() or 4))
_DIGEST_POOL_LOCK = threading.Lock()
_DIGEST_POOL = None
_DIGEST_POOL_WORKERS = 0


def _digest_worker_count() -> int:
    raw = os.environ.get("MESH_TRUNK_DIGEST_WORKERS", "").strip()
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return min(24, n)
        except ValueError:
            pass
    return _DIGEST_MAX_WORKERS


def _get_digest_pool():
    global _DIGEST_POOL, _DIGEST_POOL_WORKERS
    pool = _DIGEST_POOL
    if pool is None:
        with _DIGEST_POOL_LOCK:
            pool = _DIGEST_POOL
            if pool is None:
                from concurrent.futures import ThreadPoolExecutor
                import atexit

                workers = _digest_worker_count()
                pool = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="trunk-digest",
                )
                atexit.register(pool.shutdown, wait=False)
                _DIGEST_POOL = pool
                _DIGEST_POOL_WORKERS = workers
    return pool


def _one_tensor_digest(item: tuple[str, torch.Tensor]) -> tuple[str, str]:
    name, t = item
    return (
        str(name),
        tensor_digest(_tensor_byte_view(t), dtype=str(t.dtype), shape=tuple(t.shape)),
    )


def fragment_digest_of_serial(params: Mapping[str, torch.Tensor]) -> str:
    """Compute a fragment's canonical blake2b-128 digest on the calling thread
    without submitting nested work to the shared digest pool (safe inside a
    digest worker thread; ``hashlib.blake2b`` releases the GIL)."""
    entries = [_one_tensor_digest(it) for it in params.items()]
    return fragment_state_digest(entries)


def fragment_digest_of(params: Mapping[str, torch.Tensor]) -> str:
    """Digest of a fragment's state from its named tensors: for each entry
    `canonical_root.tensor_digest(bytes, dtype, shape)`, combined with
    `canonical_root.fragment_state_digest` (order-independent). This is the
    function every track shares; `FragmentState.tensors()` is the mapping."""
    items = list(params.items())
    if len(items) > 1:
        total_bytes = sum(int(t.numel()) * int(t.element_size()) for _, t in items)
        if total_bytes >= _DIGEST_PARALLEL_MIN_BYTES:
            pool = _get_digest_pool()
            entries = list(pool.map(_one_tensor_digest, items))
            return fragment_state_digest(entries)
    entries = [_one_tensor_digest(it) for it in items]
    return fragment_state_digest(entries)


def fragment_digests_parallel(
    fragments: Sequence[Mapping[str, torch.Tensor]],
) -> list[str]:
    """Compute canonical blake2b-128 digests for a batch of fragments on worker
    threads with the GIL released, joining all futures before returning.

    When the batch has at least as many fragments as pool workers, submits one
    task per fragment (avoiding nested pool submission and minimizing scheduling
    overhead); for smaller multi-fragment batches, fans out all views across the
    shared pool so every worker stays utilized.
    """
    n = len(fragments)
    if n == 0:
        return []
    if n == 1:
        return [fragment_digest_of(fragments[0])]
    pool = _get_digest_pool()
    workers = max(1, _DIGEST_POOL_WORKERS or _digest_worker_count())
    if n >= workers:
        futs = [pool.submit(fragment_digest_of_serial, frag) for frag in fragments]
        return [f.result() for f in futs]
    # Small multi-fragment batch (1 < n < workers): fan out views across workers
    indexed_futs: list[tuple[int, Any]] = []
    for idx, frag in enumerate(fragments):
        for item in frag.items():
            indexed_futs.append((idx, pool.submit(_one_tensor_digest, item)))
    by_idx: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    for idx, fut in indexed_futs:
        by_idx[idx].append(fut.result())
    return [fragment_state_digest(entries) for entries in by_idx]


# ---------------------------------------------------------------------------
# Fragment state
# ---------------------------------------------------------------------------


@dataclass
class FragmentState:
    """One fragment's replicated trunk state: reference and fp32 momentum
    slices keyed by canonical view key (sorted; `_csrda_key_order`)."""

    fragment_id: int
    key_order: tuple[str, ...]
    references: dict[str, torch.Tensor]
    momentum: dict[str, torch.Tensor]
    sensitive_keys: frozenset = frozenset()

    @classmethod
    def from_views(
        cls,
        fragment_id: int,
        views: Sequence[TensorFragmentView],
        *,
        references: Mapping[str, torch.Tensor],
        momentum: Mapping[str, torch.Tensor],
        sensitive_names=(),
    ) -> "FragmentState":
        """Views INTO the host tensors (no copy): installing into this state
        mutates the caller's references/momentum in place."""
        key_order = tuple(_csrda_key_order(views))
        refs: dict[str, torch.Tensor] = {}
        mom: dict[str, torch.Tensor] = {}
        sensitive = set()
        for view in views:
            if view.name not in references or view.name not in momentum:
                raise KeyError(f"fragment {fragment_id}: no state for {view.name!r}")
            ref = view.select(references[view.name])
            m = view.select(momentum[view.name])
            if ref.device.type != "cpu" or m.device.type != "cpu":
                raise ValueError("trunk state must be CPU-resident (apply_device=cpu)")
            if m.dtype != torch.float32:
                raise ValueError(f"momentum for {view.key!r} must be fp32, got {m.dtype}")
            if tuple(ref.shape) != tuple(m.shape):
                raise ValueError(f"ref/momentum shape mismatch for {view.key!r}")
            refs[view.key] = ref
            mom[view.key] = m
            if view.name in set(sensitive_names):
                sensitive.add(view.key)
        return cls(int(fragment_id), key_order, refs, mom, frozenset(sensitive))

    def tensors(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key in self.key_order:
            out[REF_PREFIX + key] = self.references[key]
            out[MOM_PREFIX + key] = self.momentum[key]
        return out

    def digest(self) -> str:
        return fragment_digest_of(self.tensors())

    def layout(self) -> tuple:
        return tuple(
            (name, str(t.dtype), tuple(int(s) for s in t.shape))
            for name, t in self.tensors().items()
        )

    def clone(self) -> "FragmentState":
        return FragmentState(
            self.fragment_id, self.key_order,
            {k: t.detach().clone() for k, t in self.references.items()},
            {k: t.detach().clone() for k, t in self.momentum.items()},
            self.sensitive_keys,
        )

    def install(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Copy `tensors` (a `tensors()`-shaped mapping) into this state in
        place, so host aliases observe the new state."""
        mine = self.tensors()
        if set(mine) != set(tensors):
            raise TrunkRefused("composed_layout", "tensor names differ from the local layout")
        for name, target in mine.items():
            src = tensors[name]
            if tuple(src.shape) != tuple(target.shape) or src.dtype != target.dtype:
                raise TrunkRefused(
                    "composed_layout",
                    f"{name}: {tuple(src.shape)}/{src.dtype} vs local {tuple(target.shape)}/{target.dtype}",
                )
        with torch.no_grad():
            for name, target in mine.items():
                target.copy_(tensors[name])

    def shim_views(self) -> list[TensorFragmentView]:
        """Views over the pre-sliced state (start/end None) that report the
        original slice keys -- the async worker's own convention."""
        return [TensorFragmentView(name=key, key_override=key) for key in self.key_order]


@torch.no_grad()
def apply_csrda_delta(
    state: FragmentState,
    delta_bytes: bytes,
    *,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool = False,
) -> dict:
    """The UPDATE transition, in place on `state` (references + momentum).

    Runs the trainer's own consumer math over the committed CSRR bytes in
    the exclusion shape: parameters aliased to the references (local window
    identically zero), zero debt, `included=False`. Deterministic fp32 on
    CPU under the pinned numeric ABI: identical bytes on identical state
    give identical post-state on every node, on the relay and offline.
    Returns the apply metrics."""
    result = wire.decode_result(delta_bytes)
    if int(result.fragment_id) != int(state.fragment_id):
        raise TrunkRefused(
            "wrong_fragment",
            f"delta carries fragment {result.fragment_id}, state is {state.fragment_id}",
        )
    views = state.shim_views()
    debts = {k: torch.zeros_like(t, dtype=torch.float32) for k, t in state.references.items()}
    boundary = int(result.boundary_index)
    enc = _encode_fragment_lanes(
        parameters=state.references,
        fragment_views=views,
        sensitive_names=state.sensitive_keys,
        references=state.references,
        debts=debts,
        momentum_buffers=state.momentum,
        boundary_index=boundary,
        config=config,
        encode_packets=False,
    )
    merged = _csrda_merged_from_result(
        result, enc, key_order=list(state.key_order), config=config, boundary_index=boundary,
    )
    metrics = _apply_merged_fragment(
        enc,
        fragment_views=views,
        fresh_merged=merged[0],
        debt_merged=merged[1],
        rda_metrics=merged[2],
        peer_alignment_stats=merged[3],
        boundary_index=boundary,
        config=config,
        force_fresh_only=bool(force_fresh_only),
        debt_pressure_ages=None,
        included=False,
    )
    metrics["csrda_contributors"] = int(result.n_contrib)
    metrics["csrda_result_bytes"] = len(delta_bytes)
    return metrics


# ---------------------------------------------------------------------------
# State blob codec (state files AND composed catch-up payloads)
# ---------------------------------------------------------------------------

STATE_MAGIC = b"MTS1"
_STATE_HEAD = struct.Struct("<4sHI")  # magic, version, header length
STATE_VERSION = 1


def _torch_dtype(name: str) -> torch.dtype:
    if not name.startswith("torch."):
        raise TrunkRefused("composed_layout", f"bad dtype {name!r}")
    dtype = getattr(torch, name[len("torch."):], None)
    if not isinstance(dtype, torch.dtype):
        raise TrunkRefused("composed_layout", f"bad dtype {name!r}")
    return dtype


def encode_state_blob(fragment_id: int, tensors: Mapping[str, torch.Tensor]) -> bytes:
    """Absolute fragment state: header (fragment, digest, entries) + raw
    bytes per entry in sorted-name order. The composed catch-up payload the
    relay serves for `V_a -> head` is exactly this blob of the head state;
    applying it is an install, bit-for-bit the sequential result."""
    entries = []
    chunks = []
    for name in sorted(tensors):
        t = tensors[name]
        raw = tensor_bytes(t)
        entries.append([str(name), str(t.dtype), [int(s) for s in t.shape], len(raw)])
        chunks.append(raw)
    header = canonical_json({
        "fragment_id": int(fragment_id),
        "digest": fragment_digest_of(tensors),
        "entries": entries,
    })
    return b"".join([_STATE_HEAD.pack(STATE_MAGIC, STATE_VERSION, len(header)), header, *chunks])


def decode_state_blob(blob: bytes) -> tuple[int, dict[str, torch.Tensor]]:
    """Inverse of `encode_state_blob`; the header digest is NOT trusted --
    callers recompute `fragment_digest_of` on the decoded tensors."""
    if len(blob) < _STATE_HEAD.size:
        raise TrunkRefused("composed_layout", "truncated state blob")
    magic, version, hlen = _STATE_HEAD.unpack_from(blob, 0)
    if magic != STATE_MAGIC or version != STATE_VERSION:
        raise TrunkRefused("composed_layout", "not a trunk state blob")
    off = _STATE_HEAD.size
    try:
        header = json.loads(blob[off:off + hlen].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise TrunkRefused("composed_layout", f"bad header: {exc}") from exc
    off += hlen
    tensors: dict[str, torch.Tensor] = {}
    for name, dtype_name, shape, nbytes in header["entries"]:
        if (type(name) is not str or not name or name in tensors or type(nbytes) is not int or nbytes < 0
                or type(shape) is not list or any(type(s) is not int or s < 0 for s in shape)):
            raise TrunkRefused('composed_layout', 'invalid or duplicate original tensor layout')
        raw = blob[off:off + int(nbytes)]
        if len(raw) != int(nbytes):
            raise TrunkRefused("composed_layout", f"truncated entry {name!r}")
        off += int(nbytes)
        dtype = _torch_dtype(str(dtype_name))
        shape = tuple(int(s) for s in shape)
        numel = 1
        for s in shape:
            numel *= s
        if numel * torch.empty((), dtype=dtype).element_size() != len(raw):
            raise TrunkRefused("composed_layout", f"entry {name!r} size mismatch")
        buf = bytearray(raw)
        if not raw:
            t = torch.empty(0, dtype=dtype)
        elif dtype in (torch.bfloat16, torch.float16):
            t = torch.frombuffer(buf, dtype=torch.int16).view(dtype)
        else:
            t = torch.frombuffer(buf, dtype=dtype)
        tensors[str(name)] = t.reshape(shape).clone()
    if off != len(blob):
        raise TrunkRefused("composed_layout", "trailing bytes in state blob")
    if fragment_digest_of(tensors) != header['digest']:
        raise TrunkRefused('composed_digest', 'composed tensor bytes differ from original digest')
    return int(header["fragment_id"]), tensors


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cursor:
    seq: int
    digest: str
    record_hash: str


@dataclass(frozen=True)
class Intent:
    fragment_id: int
    kind: str
    seq_from: int
    seq_to: int
    record_hash: str
    pre_digest: str
    post_digest: str
    record_json: str


@dataclass(frozen=True)
class Transition:
    fragment_id: int
    kind: str
    seq_from: int
    seq_to: int
    record_hash: str
    post_digest: str
    metrics: dict = field(default_factory=dict)


class TrunkJournal:
    """sqlite journal: cursor + pending intent + committed transitions per
    fragment. Every mutation is one durable transaction (WAL, FULL sync)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._db = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cursor (
                fragment_id INTEGER PRIMARY KEY, seq INTEGER NOT NULL,
                digest TEXT NOT NULL, record_hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS intent (
                fragment_id INTEGER PRIMARY KEY, kind TEXT NOT NULL,
                seq_from INTEGER NOT NULL, seq_to INTEGER NOT NULL,
                record_hash TEXT NOT NULL, pre_digest TEXT NOT NULL,
                post_digest TEXT NOT NULL, record_json TEXT NOT NULL,
                started_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS transitions (
                fragment_id INTEGER NOT NULL, seq_to INTEGER NOT NULL,
                seq_from INTEGER NOT NULL, kind TEXT NOT NULL,
                record_hash TEXT NOT NULL, post_digest TEXT NOT NULL,
                committed_at REAL NOT NULL,
                PRIMARY KEY (fragment_id, seq_to));
            """
        )

    def close(self) -> None:
        self._db.close()

    # meta
    def meta(self) -> dict:
        return {k: v for k, v in self._db.execute("SELECT key, value FROM meta")}

    def set_meta(self, values: Mapping[str, str]) -> None:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            for k, v in values.items():
                self._db.execute(
                    "INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(k), str(v)),
                )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    # cursor
    def cursor(self, fragment_id: int) -> Cursor | None:
        row = self._db.execute(
            "SELECT seq, digest, record_hash FROM cursor WHERE fragment_id=?", (int(fragment_id),)
        ).fetchone()
        return None if row is None else Cursor(int(row[0]), str(row[1]), str(row[2]))

    def cursors(self) -> dict[int, Cursor]:
        return {
            int(r[0]): Cursor(int(r[1]), str(r[2]), str(r[3]))
            for r in self._db.execute("SELECT fragment_id, seq, digest, record_hash FROM cursor")
        }

    def genesis(self, fragment_id: int, digest: str) -> None:
        now = time.time()
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.execute(
                "INSERT INTO cursor(fragment_id, seq, digest, record_hash) VALUES(?, 0, ?, ?)",
                (int(fragment_id), str(digest), GENESIS_PREV),
            )
            self._db.execute(
                "INSERT INTO transitions(fragment_id, seq_to, seq_from, kind, record_hash, "
                "post_digest, committed_at) VALUES(?, 0, 0, ?, ?, ?, ?)",
                (int(fragment_id), KIND_GENESIS, GENESIS_PREV, str(digest), now),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    # intent
    def intent(self, fragment_id: int) -> Intent | None:
        row = self._db.execute(
            "SELECT fragment_id, kind, seq_from, seq_to, record_hash, pre_digest, post_digest, "
            "record_json FROM intent WHERE fragment_id=?", (int(fragment_id),)
        ).fetchone()
        if row is None:
            return None
        return Intent(int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4]),
                      str(row[5]), str(row[6]), str(row[7]))

    def begin_intent(self, intent: Intent) -> None:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            if self._db.execute(
                "SELECT 1 FROM intent WHERE fragment_id=?", (intent.fragment_id,)
            ).fetchone():
                raise TrunkRefused("intent_pending", f"fragment {intent.fragment_id}")
            self._db.execute(
                "INSERT INTO intent(fragment_id, kind, seq_from, seq_to, record_hash, pre_digest, "
                "post_digest, record_json, started_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (intent.fragment_id, intent.kind, intent.seq_from, intent.seq_to,
                 intent.record_hash, intent.pre_digest, intent.post_digest, intent.record_json,
                 time.time()),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def drop_intent(self, fragment_id: int) -> None:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.execute("DELETE FROM intent WHERE fragment_id=?", (int(fragment_id),))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def commit(self, intent: Intent) -> None:
        """Atomic: transitions row + cursor advance + intent delete."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            cur = self._db.execute(
                "SELECT seq FROM cursor WHERE fragment_id=?", (intent.fragment_id,)
            ).fetchone()
            if cur is None or int(cur[0]) != intent.seq_from - 1:
                raise TrunkJournalError(
                    f"fragment {intent.fragment_id}: cursor {cur} does not precede intent "
                    f"{intent.seq_from}..{intent.seq_to}"
                )
            self._db.execute(
                "INSERT INTO transitions(fragment_id, seq_to, seq_from, kind, record_hash, "
                "post_digest, committed_at) VALUES(?,?,?,?,?,?,?)",
                (intent.fragment_id, intent.seq_to, intent.seq_from, intent.kind,
                 intent.record_hash, intent.post_digest, time.time()),
            )
            self._db.execute(
                "UPDATE cursor SET seq=?, digest=?, record_hash=? WHERE fragment_id=?",
                (intent.seq_to, intent.post_digest, intent.record_hash, intent.fragment_id),
            )
            self._db.execute("DELETE FROM intent WHERE fragment_id=?", (intent.fragment_id,))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def transitions(self, fragment_id: int, since_seq: int = -1) -> list[dict]:
        rows = self._db.execute(
            "SELECT seq_from, seq_to, kind, record_hash, post_digest, committed_at FROM transitions "
            "WHERE fragment_id=? AND seq_to>? ORDER BY seq_to", (int(fragment_id), int(since_seq)),
        )
        return [
            {"seq_from": int(r[0]), "seq_to": int(r[1]), "kind": str(r[2]), "record_hash": str(r[3]),
             "post_digest": str(r[4]), "committed_at": float(r[5])}
            for r in rows
        ]


# ---------------------------------------------------------------------------
# Authority / relay views the client consumes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthorityView:
    """What `fetch_root()` returns: the authority's current GlobalRoot hash,
    its owner roster as {node_id: current incarnation}, and its term."""

    root_hash: str
    owner_incarnations: Mapping[int, int]
    term: int = 0


@dataclass(frozen=True)
class ComposedPayload:
    """A composed catch-up offer: the fragment's state blob at `head_seq`,
    valid for a node whose cursor is exactly `base_seq`."""

    fragment_id: int
    base_seq: int
    head_seq: int
    payload: bytes


@dataclass(frozen=True)
class CatchUpResult:
    fragment_id: int
    applied: int          # records covered
    composed: bool
    head_seq: int


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class TrunkClient:
    """Per-node trunk state machine over the canonical per-fragment chain.

    `references`/`momentum` are the host tensors (CPU; refs at the live ref
    dtype, momentum fp32) -- the client mutates them IN PLACE, so the
    trainer's outer lane sees every installed transition through its own
    handles. `fragment_views[f]` lists fragment f's views (canonical order).
    """

    def __init__(
        self,
        journal_dir: str | os.PathLike,
        *,
        node_id: int,
        incarnation: int,
        run_epoch: int,
        config_digest: str,
        roster_epoch: int,
        fragment_views: Sequence[Sequence[TensorFragmentView]],
        references: Mapping[str, torch.Tensor],
        config: CoupledSparseRDAConfig,
        momentum: Mapping[str, torch.Tensor] | None = None,
        sensitive_names: Sequence[str] = (),
        planes: Sequence[tuple[str, int, str]] = (),
        indexer_cid: str = "",
        fetch_root: Callable[[], AuthorityView | None] | None = None,
        on_installed: Callable[[int, Transition], None] | None = None,
        fault_injector: Callable[[str], None] | None = None,
        require_pinned_numeric_abi: bool = True,
    ) -> None:
        if require_pinned_numeric_abi:
            self.numeric_abi = require_pinned_abi()
        else:
            self.numeric_abi = capture_numeric_abi()
        config.validate()
        if config.pull_lr < 1.0:
            raise ValueError("trunk apply requires pull_lr == 1.0 (exclusion accounting)")
        self.node_id = int(node_id)
        self.incarnation = int(incarnation)
        self.run_epoch = int(run_epoch)
        self.config_digest = str(config_digest)
        self.roster_epoch = int(roster_epoch)
        self.planes = tuple((str(p), int(v), str(c)) for p, v, c in planes)
        self.indexer_cid = str(indexer_cid)
        self.config = config
        self._fetch_root = fetch_root
        self._on_installed = on_installed
        self._fault = fault_injector or (lambda point: None)
        self._lock = threading.RLock()
        self._fatal: BaseException | None = None

        self.references = dict(references)
        if momentum is None:
            momentum = {
                name: torch.zeros(t.shape, dtype=torch.float32) for name, t in self.references.items()
            }
        self.momentum = dict(momentum)
        self._states: dict[int, FragmentState] = {}
        for fid, views in enumerate(fragment_views):
            self._states[fid] = FragmentState.from_views(
                fid, views, references=self.references, momentum=self.momentum,
                sensitive_names=sensitive_names,
            )
        if not self._states:
            raise ValueError("a trunk needs at least one fragment")

        self.journal_dir = Path(journal_dir)
        self.state_dir = self.journal_dir / STATE_DIRNAME
        self.state_dir.mkdir(parents=True, exist_ok=True)
        journal_path = self.journal_dir / JOURNAL_FILENAME
        fresh = not journal_path.exists()
        self._journal = TrunkJournal(journal_path)
        self.recovery: dict[str, int] = {"finished": 0, "dropped": 0}
        self._cursors: dict[int, Cursor] = {}
        if fresh:
            self._genesis()
        else:
            self._recover()
        self._root = self._build_root()

    # ----------------------------------------------------------------- open --
    def _meta_values(self) -> dict[str, str]:
        return {
            "schema": str(JOURNAL_SCHEMA),
            "node_id": str(self.node_id),
            "run_epoch": str(self.run_epoch),
            "config_digest": self.config_digest,
            "roster_epoch": str(self.roster_epoch),
            "n_fragments": str(len(self._states)),
            "layout": canonical_json([list(s.layout()) for _, s in sorted(self._states.items())]).decode(),
            "numeric_abi": canonical_json(self.numeric_abi).decode(),
        }

    def _genesis(self) -> None:
        self._journal.set_meta(self._meta_values())
        for fid, st in sorted(self._states.items()):
            digest = st.digest()
            self._write_state_file(fid, st.tensors())
            self._journal.genesis(fid, digest)
            self._cursors[fid] = Cursor(0, digest, GENESIS_PREV)

    def _recover(self) -> None:
        meta = self._journal.meta()
        mine = self._meta_values()
        for key in ("schema", "node_id", "run_epoch", "config_digest", "n_fragments", "layout"):
            if meta.get(key) != mine[key]:
                raise TrunkJournalError(
                    f"journal {self.journal_dir} was written for a different {key} "
                    f"({meta.get(key)!r} != {mine[key]!r}); a new run epoch / layout needs a new "
                    "journal dir (and a hydration), never a reuse"
                )
        # roster_epoch and numeric_abi may legitimately change between opens
        # (a roster change is part of the root, not of the chain); record
        # the current values.
        self._journal.set_meta({"roster_epoch": mine["roster_epoch"], "numeric_abi": mine["numeric_abi"]})
        for fid, st in sorted(self._states.items()):
            cur = self._journal.cursor(fid)
            if cur is None:
                raise TrunkJournalError(f"journal has no cursor for fragment {fid}")
            tmp = self._state_tmp(fid)
            if tmp.exists():
                tmp.unlink()  # a torn/unrenamed write: never durable, never applied
            path = self._state_path(fid)
            if not path.exists():
                raise TrunkStateMismatch(f"fragment {fid}: state file missing; hydrate")
            blob_fid, tensors = decode_state_blob(path.read_bytes())
            if blob_fid != fid:
                raise TrunkStateMismatch(f"fragment {fid}: state file names fragment {blob_fid}")
            file_digest = fragment_digest_of(tensors)
            intent = self._journal.intent(fid)
            if intent is not None:
                if file_digest == intent.post_digest:
                    # Apply landed durably; the commit did not: FINISH.
                    self._journal.commit(intent)
                    cur = Cursor(intent.seq_to, intent.post_digest, intent.record_hash)
                    self.recovery["finished"] += 1
                elif file_digest == intent.pre_digest == cur.digest:
                    # Apply never landed: DROP; roll forward via catch_up.
                    self._journal.drop_intent(fid)
                    self.recovery["dropped"] += 1
                else:
                    raise TrunkStateMismatch(
                        f"fragment {fid}: durable state {file_digest} matches neither the pending "
                        f"intent's pre ({intent.pre_digest}) nor post ({intent.post_digest}); hydrate"
                    )
            elif file_digest != cur.digest:
                raise TrunkStateMismatch(
                    f"fragment {fid}: durable state {file_digest} != journal cursor digest "
                    f"{cur.digest} at seq {cur.seq}; hydrate"
                )
            st.install(tensors)
            self._cursors[fid] = cur

    def _build_root(self) -> GlobalRoot:
        return GlobalRoot(
            run_epoch=self.run_epoch,
            config_digest=self.config_digest,
            roster_epoch=self.roster_epoch,
            fragments=tuple((self._cursors[f].seq, self._cursors[f].digest) for f in sorted(self._cursors)),
            planes=tuple(sorted(self.planes)),
            indexer_cid=self.indexer_cid,
        )

    def close(self) -> None:
        self._journal.close()

    # -------------------------------------------------------------- state --
    def _state_path(self, fid: int) -> Path:
        return self.state_dir / f"f{int(fid)}.mts"

    def _state_tmp(self, fid: int) -> Path:
        return self.state_dir / f"f{int(fid)}.mts.tmp"

    def _write_state_file(self, fid: int, tensors: Mapping[str, torch.Tensor]) -> None:
        blob = encode_state_blob(fid, tensors)
        tmp = self._state_tmp(fid)
        with open(tmp, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._state_path(fid))
        dir_fd = os.open(self.state_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    @property
    def root(self) -> GlobalRoot:
        return self._root

    @property
    def fragment_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._states))

    def state(self, fragment_id: int) -> FragmentState:
        return self._states[int(fragment_id)]

    def applied(self, fragment_id: int) -> tuple[int, str]:
        cur = self._cursors[int(fragment_id)]
        return cur.seq, cur.digest

    def applied_record_hash(self, fragment_id: int) -> str:
        return self._cursors[int(fragment_id)].record_hash

    def transitions(self, fragment_id: int, since_seq: int = -1) -> list[dict]:
        return self._journal.transitions(fragment_id, since_seq)

    def verify_local_digest(self, fragment_id: int) -> str:
        """Recompute the fragment digest from the INSTALLED tensors; raise
        TrunkStateMismatch if it differs from the journaled cursor digest."""
        with self._lock:
            fid = int(fragment_id)
            digest = self._states[fid].digest()
            cur = self._cursors[fid]
            if digest != cur.digest:
                raise TrunkStateMismatch(
                    f"fragment {fid}: installed digest {digest} != journaled {cur.digest} at seq {cur.seq}"
                )
            return digest

    def report(self) -> dict:
        with self._lock:
            return {
                "node_id": self.node_id,
                "incarnation": self.incarnation,
                "run_epoch": self.run_epoch,
                "roster_epoch": self.roster_epoch,
                "root_hash": self._root.hash,
                "fragments": {int(f): (c.seq, c.digest) for f, c in sorted(self._cursors.items())},
                "numeric_abi": dict(self.numeric_abi),
                "recovery": dict(self.recovery),
                "fatal": None if self._fatal is None else repr(self._fatal),
            }

    # ------------------------------------------------------------ gating --
    def contribution_gate(self, fragment_id: int) -> tuple[bool, str]:
        """(ok, reason): ok only at the authority's exact root, as a current
        owner incarnation. Never fences training."""
        fid = int(fragment_id)
        if fid not in self._states:
            return False, "unknown_fragment"
        if self._fatal is not None:
            return False, "fatal"
        if self._fetch_root is None:
            return False, "no_authority"
        try:
            view = self._fetch_root()
        except Exception as exc:  # the authority is unreachable: not admitted
            return False, f"authority_unreachable:{type(exc).__name__}"
        if view is None:
            return False, "authority_unreachable"
        owners = dict(view.owner_incarnations)
        if self.node_id not in owners:
            return False, "not_owner"
        if int(owners[self.node_id]) != self.incarnation:
            return False, "stale_incarnation"
        with self._lock:
            if str(view.root_hash) != self._root.hash:
                return False, "behind_root"
        return True, "admitted"

    def may_contribute(self, fragment_id: int) -> bool:
        return self.contribution_gate(fragment_id)[0]

    def bind_offer(
        self, fragment_id: int, *, term: int, offer_id: str, capture_step: int, payload: bytes,
    ) -> OfferBinding:
        """An OfferBinding pinned to the node's CURRENT root (the relay
        admits it only while that root is the authority's current root)."""
        with self._lock:
            return OfferBinding(
                run_epoch=self.run_epoch, term=int(term), fragment_id=int(fragment_id),
                base_root_hash=self._root.hash, roster_epoch=self.roster_epoch,
                node_id=self.node_id, incarnation=self.incarnation, offer_id=str(offer_id),
                capture_step=int(capture_step), payload_digest=blake(payload),
                payload_bytes=len(payload),
            )

    # ------------------------------------------------------------- apply --
    def _check_successor(self, fid: int, record: ChainRecord, cur: Cursor) -> None:
        if int(record.fragment_id) != fid:
            raise TrunkRefused("wrong_fragment", f"record is for fragment {record.fragment_id}, not {fid}")
        if int(record.run_epoch) != self.run_epoch:
            raise TrunkRefused("wrong_epoch", f"record run_epoch {record.run_epoch} != {self.run_epoch}")
        if int(record.seq) != cur.seq + 1:
            raise TrunkRefused("seq_gap", f"fragment {fid}: record seq {record.seq}, applied {cur.seq}")
        if str(record.prev_hash) != cur.record_hash:
            raise TrunkRefused("prev_hash", f"fragment {fid} seq {record.seq}: prev_hash != last applied record")
        if str(record.pre_digest) != cur.digest:
            raise TrunkRefused("pre_digest", f"fragment {fid} seq {record.seq}: pre_digest != applied digest")

    def _verify_suffix(self, fid: int, records: Sequence[ChainRecord], cur: Cursor) -> None:
        """`records` must be one contiguous hash chain continuing the applied
        cursor; `canonical_root.verify_chain` is cross-called anchored at the
        cursor (hash, post digest, next seq)."""
        if not records:
            raise TrunkRefused("composed_range", "no records")
        self._check_successor(fid, records[0], cur)
        prev = records[0]
        for r in records[1:]:
            if int(r.fragment_id) != fid or int(r.run_epoch) != self.run_epoch:
                raise TrunkRefused("wrong_fragment", f"seq {r.seq} belongs to another chain")
            if int(r.seq) != prev.seq + 1:
                raise TrunkRefused("seq_gap", f"fragment {fid}: seq {r.seq} after {prev.seq}")
            if str(r.prev_hash) != prev.hash:
                raise TrunkRefused("prev_hash", f"fragment {fid} seq {r.seq}: prev_hash mismatch")
            if str(r.pre_digest) != str(prev.post_digest):
                raise TrunkRefused("pre_digest", f"fragment {fid} seq {r.seq}: pre_digest != previous post")
            prev = r
        # Cross-check with the canonical verifier anchored at the cursor
        # (genesis anchor when nothing is applied yet).
        try:
            verify_chain(
                list(records),
                prev_hash=str(cur.record_hash),
                prev_post=(str(cur.digest) if cur.seq > 0 else None),
                expect_seq=int(cur.seq) + 1,
            )
        except ValueError as exc:
            raise TrunkRefused("prev_hash", str(exc)) from exc

    def _check_delta(self, record: ChainRecord, delta_bytes: bytes | None) -> None:
        if record.kind == UPDATE:
            if delta_bytes is None:
                raise TrunkRefused("missing_delta", f"seq {record.seq} is an UPDATE")
            if blake(delta_bytes) != str(record.delta_digest):
                raise TrunkRefused("delta_digest", f"seq {record.seq}: delta bytes do not match the record")
        elif delta_bytes is not None:
            raise TrunkRefused("noop_with_delta", f"seq {record.seq} is a NOOP")

    def _run_transition(
        self, fid: int, intent: Intent, compute: Callable[[], tuple[FragmentState | None, dict]],
    ) -> Transition:
        """INTENT -> APPLY (on clones) -> DURABLE -> INSTALL -> COMMIT."""
        st = self._states[fid]
        self._journal.begin_intent(intent)
        durable = False
        try:
            self._fault(FAULT_INTENT_WRITTEN)
            staged, metrics = compute()
            if staged is not None:
                post = staged.digest()
                if post != intent.post_digest:
                    raise TrunkRefused(
                        "post_digest_mismatch",
                        f"fragment {fid} seq {intent.seq_to}: applied digest {post} != record {intent.post_digest}",
                    )
                self._write_state_file(fid, staged.tensors())
                durable = True
                self._fault(FAULT_STATE_WRITTEN)
                st.install(staged.tensors())
            self._fault(FAULT_INSTALLED)
        except BaseException as exc:
            if durable or not isinstance(exc, Exception):
                # Either the new state is durable but not committed, or the
                # process is dying (KeyboardInterrupt/SystemExit/simulated
                # crash): only a re-open (recovery) may reconcile; refuse
                # everything until then.
                self._fatal = exc
                raise
            # An ordinary refusal/failure before anything landed: the node
            # is exactly at the predecessor.
            self._journal.drop_intent(fid)
            raise
        self._journal.commit(intent)
        self._cursors[fid] = Cursor(intent.seq_to, intent.post_digest, intent.record_hash)
        self._root = self._build_root()
        transition = Transition(fid, intent.kind, intent.seq_from, intent.seq_to,
                                intent.record_hash, intent.post_digest, metrics)
        if self._on_installed is not None:
            self._on_installed(fid, transition)
        return transition

    def apply_next(self, fragment_id: int, record: ChainRecord, delta_bytes: bytes | None = None) -> Transition:
        """Apply exactly record `applied_seq + 1` of `fragment_id`. Refuses
        (TrunkRefused, nothing changed) any other seq, a wrong predecessor
        hash, a wrong pre-digest, delta bytes that do not hash to the
        record's delta_digest, and an apply whose post-state digest is not
        the record's. A NOOP advances the cursor without touching tensors."""
        with self._lock:
            fid = int(fragment_id)
            if fid not in self._states:
                raise TrunkRefused("wrong_fragment", f"unknown fragment {fid}")
            if self._fatal is not None:
                raise TrunkRefused("fatal", repr(self._fatal))
            cur = self._cursors[fid]
            self._check_successor(fid, record, cur)
            self._check_delta(record, delta_bytes)
            st = self._states[fid]
            local = st.digest()
            if local != cur.digest:
                raise TrunkStateMismatch(
                    f"fragment {fid}: installed digest {local} != journaled {cur.digest}; hydrate"
                )
            intent = Intent(fid, record.kind, record.seq, record.seq, record.hash,
                            record.pre_digest, record.post_digest, record.canonical_bytes().decode())

            def compute() -> tuple[FragmentState | None, dict]:
                if record.kind == NOOP:
                    return None, {"noop_reason": record.reason}
                staged = st.clone()
                metrics = apply_csrda_delta(
                    staged, delta_bytes, config=self.config,
                    force_fresh_only=bool(record.aggregation.get("force_fresh_only", False)),
                )
                return staged, metrics

            return self._run_transition(fid, intent, compute)

    def apply_composed(self, fragment_id: int, records: Sequence[ChainRecord], payload: bytes) -> Transition:
        """Apply the chain suffix `records` (applied_seq+1 .. head, verified
        as one hash chain from the last applied record) as ONE transition
        whose tensor content is the composed payload -- the head state blob.
        The journal records a COMPOSED entry over the covered range; the
        digest of the installed tensors MUST equal the head record's
        post_digest, else the transition is refused."""
        with self._lock:
            fid = int(fragment_id)
            if fid not in self._states:
                raise TrunkRefused("wrong_fragment", f"unknown fragment {fid}")
            if self._fatal is not None:
                raise TrunkRefused("fatal", repr(self._fatal))
            cur = self._cursors[fid]
            self._verify_suffix(fid, records, cur)
            head = records[-1]
            st = self._states[fid]
            local = st.digest()
            if local != cur.digest:
                raise TrunkStateMismatch(
                    f"fragment {fid}: installed digest {local} != journaled {cur.digest}; hydrate"
                )
            intent = Intent(fid, KIND_COMPOSED, records[0].seq, head.seq, head.hash,
                            cur.digest, head.post_digest, head.canonical_bytes().decode())

            def compute() -> tuple[FragmentState | None, dict]:
                blob_fid, tensors = decode_state_blob(payload)
                if blob_fid != fid:
                    raise TrunkRefused("wrong_fragment", f"composed payload is for fragment {blob_fid}")
                staged = st.clone()
                staged.install(tensors)
                return staged, {"composed_records": len(records), "payload_bytes": len(payload)}

            return self._run_transition(fid, intent, compute)

    def catch_up(
        self,
        fragment_id: int,
        fetch_records: Callable[[int, int], Sequence[ChainRecord]],
        fetch_delta: Callable[[int, ChainRecord], bytes],
        fetch_composed: Callable[[int, int], ComposedPayload | None] | None = None,
    ) -> CatchUpResult:
        """Bring `fragment_id` to the relay's head: `fetch_records(fid,
        since_seq)` returns the records with seq > since_seq in order; the
        suffix is verified as one chain from the last applied record. If
        `fetch_composed(fid, applied_seq)` offers a payload for exactly
        [applied_seq+1 .. head], it is applied as ONE transition; otherwise
        every record is applied in order (`fetch_delta(fid, record)` for
        UPDATEs). No burst limit: a composed payload is O(1)."""
        with self._lock:
            fid = int(fragment_id)
            applied_seq, _ = self.applied(fid)
            records = list(fetch_records(fid, applied_seq))
            if not records:
                return CatchUpResult(fid, 0, False, applied_seq)
            cur = self._cursors[fid]
            self._verify_suffix(fid, records, cur)
            head = records[-1]
            if fetch_composed is not None:
                offer = fetch_composed(fid, applied_seq)
                if (
                    offer is not None
                    and int(offer.fragment_id) == fid
                    and int(offer.base_seq) == applied_seq
                    and int(offer.head_seq) == head.seq
                ):
                    self.apply_composed(fid, records, offer.payload)
                    return CatchUpResult(fid, len(records), True, head.seq)
            for record in records:
                delta = fetch_delta(fid, record) if record.kind == UPDATE else None
                self.apply_next(fid, record, delta)
            return CatchUpResult(fid, len(records), False, head.seq)


# Dynamic-fleet EF is trainer state. These validators depend only on wire/schema;
# importing a relay dispatcher to settle local residuals would invert this seam.
def _ef_require(condition, status=None, message=''):
    from mesh.wire.status import DynError, DynStatus as D
    if not condition:
        raise DynError(status or D.RECORD_REJECTED, message)


_EF_CONTRIBUTION = _EfS.Schema('trunk-contribution', (
    _EfS.F('v', _EfS.UINT), *_EfS.context_fields(),
    *(_EfS.F(k, t) for k, t in (
        ('frag', _EfS.UINT), ('version', _EfS.UINT), ('base_version', _EfS.UINT),
        ('grant_id', _EfS.TSTR), ('participant_id', _EfS.HEX64), ('incarnation', _EfS.UINT),
        ('sequence', _EfS.UINT), ('actual_tokens', _EfS.UINT), ('staleness', _EfS.UINT),
        ('rng_context', _EfS.BSTR), ('norm', _EfS.F64BE), ('payload_cid', _EfS.CID),
        ('payload_digest', _EfS.DIGEST)))))
_EF_OUTCOME = _EfS.Schema('trunk-outcome', (
    _EfS.F('v', _EfS.UINT),
    *(_EfS.F(k, t) for k, t in (
        ('frag', _EfS.UINT), ('version', _EfS.UINT), ('freeze_digest', _EfS.DIGEST),
        ('status', _EfS.TSTR), ('reason', _EfS.TSTR), ('accepted_set_cid', _EfS.CID),
        ('accepted_set_digest', _EfS.DIGEST), ('accepted_count', _EfS.UINT),
        ('excluded_set_cid', _EfS.CID), ('excluded_set_digest', _EfS.DIGEST),
        ('excluded_count', _EfS.UINT), ('quorum_weight', _EfS.UINT), ('actual_tokens', _EfS.UINT),
        ('base_digest', _EfS.DIGEST), ('new_digest', _EfS.DIGEST), ('durability', _EfS.TSTR),
        ('terminal', _EfS.BOOL), ('term', _EfS.UINT))),
    _EfS.F('update_cid', _EfS.CID, required=False)))
_EF_ACCEPTED = _EfS.Schema('accepted-entry', (
    _EfS.F('v', _EfS.UINT), _EfS.F('participant_id', _EfS.HEX64),
    _EfS.F('incarnation', _EfS.UINT), _EfS.F('sequence', _EfS.UINT),
    _EfS.F('contribution_digest', _EfS.DIGEST), _EfS.F('actual_tokens', _EfS.UINT)))
_EF_PROOF_AUTH = _EfS.Schema('rpc-auth', (
    _EfS.F('v', _EfS.UINT), *_EfS.context_fields(),
    _EfS.F('participant_id', _EfS.HEX64), _EfS.F('incarnation', _EfS.UINT),
    _EfS.F('method', _EfS.TSTR), _EfS.F('protocol_version', _EfS.UINT),
    _EfS.F('package_digest', _EfS.DIGEST), _EfS.F('payload_digest', _EfS.DIGEST),
    _EfS.F('sequence', _EfS.UINT)))


@dataclass(frozen=True, init=False)
class T28Proof:
    """Immutable client-verified signed receipt, never an unsigned reply map.

    relay_pubkey is supplied by the B2 RoleCert/accepted ControlHead verifier,
    never by the T-28 reply. Signature verification also binds the exact run,
    package, read revision and queried packet. The local journal accepts only
    this type. F-R2-BE2 tracks sealing the dedicated outcome-proof wire domain;
    the explicit TrunkOutcomeProof RpcAuth attestation is an F [DECISION].
    """
    body_bytes: bytes
    binding_bytes: bytes
    relay_peer_id: bytes
    revision: int

    def __init__(self):
        from mesh.wire.status import DynError, DynStatus as D
        raise DynError(D.REFUSED_AUTH, 'construct T28Proof through from_reply signature verification')

    @classmethod
    def from_reply(cls, reply, *, relay_pubkey, binding, package_digest):
        from mesh.wire import cbor, envelope, ids
        from mesh.wire.status import DynStatus as D
        _ef_require(isinstance(relay_pubkey, bytes) and len(relay_pubkey) == 32, D.REFUSED_AUTH,
                    'expected B2-certified relay public key required')
        _ef_require(isinstance(reply, dict) and isinstance(reply.get('proof_auth'), bytes), D.REFUSED_AUTH,
                    'signed T-28 outcome proof required')
        v = envelope.verify('rpc-auth', reply['proof_auth'], relay_pubkey)
        auth = _EF_PROOF_AUTH.validate(v.body)
        _ef_require(_EfS.binding_of(auth) == _EfS.binding_of(binding), D.WRONG_RUN)
        _ef_require(auth['participant_id'] == ids.participant_id(v.signer_pubkey)
                    and auth['incarnation'] > 0 and auth['sequence'] > 0, D.REFUSED_BINDING)
        _ef_require(auth['method'] == 'TrunkOutcomeProof' and auth['protocol_version'] == 1
                    and auth['package_digest'] == package_digest, D.REFUSED_AUTH)
        receipt = {k: val for k, val in reply.items() if k != 'proof_auth'}
        encoded = cbor.encode(receipt)
        _ef_require(ids.sha256(encoded) == auth['payload_digest'], D.REFUSED_DIGEST)
        _ef_require(type(receipt.get('revision')) is int and receipt['revision'] > 0, D.REFUSED_STATE)
        proof = object.__new__(cls)
        object.__setattr__(proof, 'body_bytes', encoded)
        object.__setattr__(proof, 'binding_bytes', cbor.encode(_EfS.binding_of(auth)))
        object.__setattr__(proof, 'relay_peer_id', ids.peer_id(v.signer_pubkey))
        object.__setattr__(proof, 'revision', receipt['revision'])
        return proof

    @property
    def body(self):
        from mesh.wire import cbor
        return cbor.decode(self.body_bytes)


class EfSettlementJournal:
    """A6-10/11 durable trainer residual and exact terminal packet decisions.

    Capture keeps sent work in EF until authenticated T-28 proves exact inclusion.
    Settlement atomically subtracts that packet's sent vector and journals the
    terminal outcome in one synchronous SQLite transaction. New work accumulated
    while waiting remains in the residual. The allocation clock is G's committed
    sample already held from authenticated Issue/Clock replies, never local steps/time.
    A7: no clock reader, etcd client or trainer watch is held by this journal.
    The participant key and lineage own the journal across supersession. Its
    stored incarnation is a monotone floor for new captures; predecessor packets
    retain their original identity for exact terminal settlement (A6-04/10/11).
    A new journal requires an explicit initial residual; missing storage cannot
    silently manufacture an empty EF state under an existing incarnation.

    Restart contract (r3 P3-F/G): a greater constructor incarnation atomically
    ratchets the durable floor. The caller must obtain that incarnation from B;
    a guessed future value can lock out current captures. Stale handles may
    settle already journaled packets: exact proof binding and the decision row
    make this safe, while capture/add_work remain restricted to the floor.

    sent_from_payload is a trusted configured decoder supplied by the numerical
    mount (F-L3-2). It receives only CID/digest-verified payload bytes and must
    return the exact EF vector represented by them, including layout/scaling.
    No decoder selects itself from an untrusted packet. Without one, capture
    retains the canonical f64be CBOR binding. Decoded sent vectors are durable,
    so terminal settlement never requires a codec or the original payload again.
    """
    def __init__(self, path, binding, participant_id, incarnation, *, clock_sample,
                 initial_residual=None, sent_from_payload=None, participant_pubkey=None):
        import sqlite3
        import threading
        from pathlib import Path
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        self.binding = S.binding_of(binding)
        if not ids.is_hex64(participant_id) or type(incarnation) is not int or not 1 <= incarnation < 1 << 64:
            raise DynError(D.REFUSED_BINDING)
        self.pid, self.inc = participant_id, incarnation
        _ef_require(participant_pubkey is None or (isinstance(participant_pubkey, bytes)
                    and len(participant_pubkey) == 32 and ids.participant_id(participant_pubkey) == self.pid),
                    D.REFUSED_SIGNATURE)
        self.participant_pubkey = participant_pubkey
        _ef_require(sent_from_payload is None or callable(sent_from_payload), D.REFUSED_BINDING)
        self.sent_from_payload = sent_from_payload
        clock_sample = self._clock_sample(clock_sample)
        self.lock = threading.RLock()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS ef_state (id INTEGER PRIMARY KEY CHECK(id=1), value BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS ef_packet (digest BLOB PRIMARY KEY, frag INTEGER NOT NULL, '
                        'version INTEGER NOT NULL, packet BLOB NOT NULL, sent BLOB NOT NULL, decision BLOB)')
        self.db.execute('CREATE UNIQUE INDEX IF NOT EXISTS ef_round_slot ON ef_packet(frag,version)')
        try:
            self.db.execute('BEGIN IMMEDIATE')
            old = self.db.execute('SELECT value FROM ef_state WHERE id=1').fetchone()
            if old is None:
                if initial_residual is None:
                    raise DynError(D.REFUSED_STATE, 'local residual storage loss requires a new incarnation and declared loss')
                initial = self._vector(initial_residual)
                state = dict(v=1, **self.binding, participant_id=self.pid, incarnation=self.inc,
                             residual=initial, clock=clock_sample)
                if participant_pubkey is not None:
                    state['participant_pubkey'] = participant_pubkey
                self.db.execute('INSERT INTO ef_state VALUES(1,?)', (cbor.encode(state),))
            else:
                state = cbor.decode(old[0])
                pinned = state.get('participant_pubkey')
                _ef_require(pinned is None or participant_pubkey is None or pinned == participant_pubkey,
                            D.REFUSED_SIGNATURE)
                if pinned is not None:
                    self.participant_pubkey = pinned
                elif participant_pubkey is not None:
                    state['participant_pubkey'] = participant_pubkey
                if (S.binding_of(state) != self.binding or state['participant_id'] != self.pid
                        or self.inc < state['incarnation']):
                    raise DynError(D.REFUSED_BINDING)
                # Restart under a successor carries residual/packet rows verbatim.
                # Keeping the v1 field makes existing journals upgrade in place.
                state['incarnation'] = self.inc
                self._save(state, clock_sample)
            self.db.execute('COMMIT')
            # Persist directory entries as well as the synchronous database WAL.
            import os
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except BaseException:
            if self.db.in_transaction:
                self.db.execute('ROLLBACK')
            self.db.close()
            raise

    @staticmethod
    def _vector(values):
        import math
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus as D
        out = []
        for x in values:
            x = float(x)
            if not math.isfinite(x):
                raise DynError(D.RECORD_REJECTED, 'EF must be finite')
            out.append(cbor.f64be(0. if x == 0 else x))
        return out

    @staticmethod
    def _clock_sample(sample):
        from mesh.wire import cbor
        from mesh.wire.status import DynStatus as D
        _ef_require(isinstance(sample, dict) and all(type(sample.get(k)) is int and sample[k] >= 0
                    for k in ('clock_seq', 'served')), D.RECORD_REJECTED, 'committed clock sample required')
        return cbor.decode(cbor.encode(sample))

    def _state(self):
        from mesh.wire import cbor
        return cbor.decode(self.db.execute('SELECT value FROM ef_state WHERE id=1').fetchone()[0])

    @property
    def residual(self):
        from mesh.wire import cbor
        with self.lock:
            return [cbor.from_f64be(x) for x in self._state()['residual']]

    @property
    def pending(self):
        with self.lock:
            return [r[0] for r in self.db.execute('SELECT packet FROM ef_packet WHERE decision IS NULL ORDER BY frag,version')]

    @property
    def clock(self):
        with self.lock:
            return self._state()['clock']

    @property
    def incarnation(self):
        """Durable incarnation floor, including advances by another handle."""
        with self.lock:
            return self._state()['incarnation']

    def advance_incarnation(self, new_inc, *, clock_sample):
        """Carry the journal through in-process supersession in one transaction."""
        from mesh.wire.status import DynStatus as D
        _ef_require(type(new_inc) is int and 1 <= new_inc < 1 << 64, D.REFUSED_BINDING)
        sample = self._clock_sample(clock_sample)
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                state = self._state()
                _ef_require(new_inc > state['incarnation'], D.REFUSED_BINDING,
                            'incarnation floor must strictly advance')
                state['incarnation'] = new_inc
                self._save(state, sample)
                self.db.execute('COMMIT')
                self.inc = new_inc
                return D.OK
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute('ROLLBACK')
                raise

    def _save(self, state, clock_sample=None):
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus as D
        sample = self._clock_sample(clock_sample) if clock_sample is not None else dict(state['clock'])
        previous = state['clock']
        if sample['clock_seq'] < previous['clock_seq'] or sample['served'] < previous['served']:
            raise DynError(D.SEQ_REGRESSION, 'committed allocation clock regressed')
        if sample['clock_seq'] == previous['clock_seq'] and sample['served'] != previous['served']:
            raise DynError(D.PAYLOAD_FORK, 'one allocation clock sequence has two values')
        state['clock'] = sample
        self.db.execute('UPDATE ef_state SET value=? WHERE id=1', (cbor.encode(state),))

    def _packet(self, raw):
        from mesh.control import schema as S
        from mesh.wire import envelope, ids
        from mesh.wire.status import DynError, DynStatus as D
        CONTRIBUTION = _EF_CONTRIBUTION
        # The caller's packet is already locally signed; scope and canonical
        # structure are rechecked here before any durable pending entry.
        env = envelope.open_envelope(raw)
        kid = env['signer_key_id']
        _ef_require(kid[2:].hex() == self.pid, D.REFUSED_SIGNATURE,
                    'EF packet must name the local participant key')
        _ef_require(self.participant_pubkey is not None, D.REFUSED_SIGNATURE,
                    'EF capture and settlement require the pinned participant key')
        verified_body = envelope.verify('trunk-contribution', raw, self.participant_pubkey).body
        b = CONTRIBUTION.validate(verified_body)
        if S.binding_of(b) != self.binding or b['participant_id'] != self.pid or b['incarnation'] < 1:
            raise DynError(D.REFUSED_BINDING)
        return ids.sha256(raw), b

    def capture(self, packet, sent, *, clock_sample=None, payload=None):
        """Journal a fresh packet before transport; no EF debit on admission."""
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        _ef_require(self.participant_pubkey is not None, D.REFUSED_SIGNATURE,
                    'new EF capture requires an explicit participant signing key')
        digest, b = self._packet(packet)
        sent = self._vector(sent)
        if self.sent_from_payload is None:
            expected = cbor.encode(sent)
            payload = expected if payload is None else payload
            _ef_require(payload == expected, D.REFUSED_DIGEST,
                        'canonical f64be payload required without a configured decoder')
        _ef_require(isinstance(payload, bytes) and ids.sha256(payload) == b['payload_digest']
                    and ids.cid(payload) == b['payload_cid'], D.REFUSED_DIGEST,
                    'exact signed packet payload bytes required')
        from mesh.runtime.fleet_formats.adapters import Contribution
        Contribution.from_bytes(_EF_CONTRIBUTION.encode(b), payload, schema=_EF_CONTRIBUTION)
        if self.sent_from_payload is not None:
            try:
                decoded = self._vector(self.sent_from_payload(payload))
            except Exception as exc:
                raise DynError(D.REFUSED_DIGEST, 'configured payload decode failed') from exc
            _ef_require(decoded == sent, D.REFUSED_DIGEST,
                        'sent EF vector differs from the configured payload decode')
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                state = self._state()
                _ef_require(b['incarnation'] == self.inc == state['incarnation'], D.REFUSED_BINDING,
                            'only the current incarnation may capture new packets')
                if len(state['residual']) != len(sent):
                    raise DynError(D.REFUSED_BINDING)
                old = self.db.execute('SELECT packet,sent,decision FROM ef_packet WHERE frag=? AND version=?',
                                      (b['frag'], b['version'])).fetchone()
                if old is not None:
                    if old[0] != packet or old[1] != cbor.encode(sent):
                        raise DynError(D.PAYLOAD_FORK)
                    if old[2] is not None:
                        raise DynError(D.REFUSED_STATE, 'a terminal packet cannot be resent as new work')
                    self.db.execute('COMMIT')
                    return D.IDEMPOTENT_REPLAY
                if self.db.execute('SELECT 1 FROM ef_packet WHERE frag=? AND decision IS NULL', (b['frag'],)).fetchone():
                    raise DynError(D.REFUSED_STATE, 'resolve the previous round before capturing new work')
                self.db.execute('INSERT INTO ef_packet VALUES(?,?,?,?,?,NULL)',
                                (digest, b['frag'], b['version'], packet, cbor.encode(sent)))
                self._save(state, clock_sample)
                self.db.execute('COMMIT')
                return D.OK
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute('ROLLBACK')
                raise

    def add_work(self, delta, *, clock_sample=None):
        """Add work using the committed allocation-clock sample in the same journal."""
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus as D
        delta = self._vector(delta)
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                state = self._state()
                _ef_require(self.inc == state['incarnation'], D.REFUSED_BINDING,
                            'superseded journal handle cannot add new work')
                if len(delta) != len(state['residual']):
                    raise DynError(D.REFUSED_BINDING)
                state['residual'] = self._vector(cbor.from_f64be(x)+cbor.from_f64be(y)
                                                  for x, y in zip(state['residual'], delta))
                self._save(state, clock_sample)
                self.db.execute('COMMIT')
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute('ROLLBACK')
                raise

    def settle(self, packet, proof, *, clock_sample=None):
        """Consume an authenticated T-28 reply; verify its complete-set proof."""
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynStatus as D
        OUTCOME, ACCEPTED, require = _EF_OUTCOME, _EF_ACCEPTED, _ef_require
        require(isinstance(proof, T28Proof), D.REFUSED_AUTH, 'verified signed T28Proof required')
        require(proof.binding_bytes == cbor.encode(self.binding), D.WRONG_RUN)
        proof = proof.body
        digest, b = self._packet(packet)
        out = OUTCOME.validate(proof['outcome'])
        raw, accepted = OUTCOME.encode(out), proof['accepted']
        require((proof['participant_id'], proof['incarnation'], proof['sequence'], proof['contribution_digest']) ==
                (self.pid, b['incarnation'], b['sequence'], digest), D.REFUSED_BINDING)
        require(out['terminal'] is True and out['status'] in ('UPDATE', 'NOOP'), D.REFUSED_STATE)
        require((out['frag'], out['version']) == (b['frag'], b['version']), D.REFUSED_BINDING)
        require(ids.sha256(raw) == proof['outcome_digest'] and ids.is_cid(proof['record_cid']), D.REFUSED_DIGEST)
        for e in accepted:
            ACCEPTED.validate(dict(e, v=1))
        cbor.check_iarray(accepted, ('participant_id', 'incarnation'))
        encoded = cbor.encode(accepted)
        require(len(accepted) == out['accepted_count'] and ids.cid(encoded) == out['accepted_set_cid']
                and ids.sha256(encoded) == out['accepted_set_digest'],
                D.REFUSED_DIGEST)
        require(out['status'] != 'NOOP' or accepted == [], D.REFUSED_DIGEST)
        own = dict(participant_id=self.pid, incarnation=b['incarnation'], sequence=b['sequence'],
                   contribution_digest=digest, actual_tokens=b['actual_tokens'])
        included = own in accepted and out['status'] == 'UPDATE'
        require(proof['included'] is included, D.REFUSED_DIGEST)
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                state = self._state()
                require(b['incarnation'] <= state['incarnation'], D.REFUSED_BINDING)
                saved = self.db.execute('SELECT packet,sent,decision FROM ef_packet WHERE digest=?', (digest,)).fetchone()
                require(saved is not None and saved[0] == packet, D.REFUSED_STATE)
                if saved[2] is not None:
                    require(saved[2] == proof['outcome_digest'], D.PAYLOAD_FORK)
                    self.db.execute('COMMIT')
                    return D.IDEMPOTENT_REPLAY
                if included:
                    sent = cbor.decode(saved[1])
                    state['residual'] = self._vector(cbor.from_f64be(x)-cbor.from_f64be(y)
                                                      for x, y in zip(state['residual'], sent))
                # The retained fold clock is historical; new trainer work may
                # already hold a later Issue/Clock sample. Never regress it.
                self._save(state, clock_sample)
                self.db.execute('UPDATE ef_packet SET decision=? WHERE digest=?', (proof['outcome_digest'], digest))
                self.db.execute('COMMIT')
                return D.OK
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute('ROLLBACK')
                raise

    def close(self):
        with self.lock:
            self.db.close()
