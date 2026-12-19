"""Fixed ("hash") expert selection for the MoE router.

Selection mode ``hash``: every vocabulary id maps, at every MoE layer, to a
FIXED set of ``top_k`` distinct expert ids out of ``n_experts``.  Selection is
a table lookup on the input token id -- never an argmax -- while the mixing
weights stay learned (the linear router projection scores the ``top_k``
selected experts; sigmoid, normalized over the selected set, times the routed
scaling, exactly the normalization the sigmoid path uses).

Table construction (deterministic, once, from config; see
docs/ops/HASH_ROUTER.md):

* inputs: the per-token unigram counts of the training mix
  (``moe_hash_counts_path``: a JSON or ``.npy`` file, sha256 recorded) and the
  genesis seed (``moe_hash_seed``);
* per MoE layer ``L`` (seed derived from ``(seed, L)`` so tables differ per
  layer): walk the observed tokens from most frequent to least; for each
  token pick the ``top_k`` experts with the lowest accumulated load, ties
  broken by a deterministic hash of ``(seed, L, token, expert)``; record them;
  add the token's count to those experts' loads.  Unseen / zero-count ids get
  deterministic rows AFTER the observed ids (same rule, zero load added);
* output per layer: a ``[vocab, top_k]`` uint8 (``n_experts <= 256``) or int16
  table, plus the expected per-expert load share, its coefficient of
  variation, and the max token frequency against ``top_k / n_experts`` (a
  token above that share saturates its experts).

Tables are rebuilt at model construction and held as NON-persistent buffers:
they never enter ``state_dict`` / checkpoints / compact-export coverage
(LAUNCH_CEREMONY row 131 is what an unexpected router buffer does to every
export).  A joiner verifies it built the same tables through the checksum of
``(algorithm, counts sha256, seed, top_k, n_experts, vocab, layer count)``
(``hash_router_checksum``; ``algorithm`` is the table-builder id above, so a
builder change can never replay an old sidecar).

Token ids reach the routers through a thread-local per-forward context
(``token_context``) set by ``MeshModel`` at its forward entry points, or the
explicit ``token_ids`` argument of ``MoELayer.forward``.  Under the trainer's
microbatch CUDA graph the ids are a STATIC graph input (``StaticTokenIdStage``):
the captured gather kernels read the static buffer, ``replay`` copies the
current ids into it first, and the stage verifies after capture that every
hash-routed layer resolved its ids from that buffer (never from a tensor the
replay would leave stale).

``MESH_HASH_ROUTING_DUMP=<dir>`` (rank 0, first N microbatches per mode)
records ``(token id, selected expert ids)`` at a few positions per hash-routed
layer -- eagerly, on the activation-checkpoint replay, and after every CUDA-
graph replay (from the captured gather's output memory) -- for
``ops/eval/hash_routing_smoke_check.py`` (docs/ops/HASH_ROUTER.md section 9).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

import numpy as np
import torch

HASH_ROUTER_ALGORITHM = "mesh.hash_router.greedy_lowest_load.v1"
COUNTS_FORMAT = "mesh.hash_router.unigram_counts.v1"
# Keys of a counts JSON document (ops/data/build_hash_counts.py) that describe
# HOW the counts were sampled; carried into the router manifest / sidecar so an
# operator can tell an equal-prefix file from a served-mixture one without
# re-reading the tool's output.  The counts sha256 already pins the bytes.
COUNTS_METADATA_KEYS = (
    "format",
    "algorithm",
    "vocab_size",
    "total_tokens",
    "members_manifest_sha256",
    "sample_seed",
    "sample_tokens_per_member",
    "sample_tokens_per_shard",
)

_U64 = np.uint64
_SPLITMIX_INC = _U64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = _U64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = _U64(0x94D049BB133111EB)
_LAYER_SALT = _U64(0xD1B54A32D192ED03)
_TOKEN_SALT = _U64(0x8CB92BA72F3D8DD7)
_EXPERT_SALT = _U64(0xA0761D6478BD642F)
# Composite sort key = load << TIE_BITS | tie_hash >> (64 - TIE_BITS).  Loads
# must stay below 2**(64 - TIE_BITS); larger totals take the lexsort path.
_TIE_BITS = 20
_FAST_KEY_LOAD_LIMIT = 1 << (64 - _TIE_BITS)


# --------------------------------------------------------------------------
# Deterministic hashing
# --------------------------------------------------------------------------
def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer over uint64 arrays (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        x = x + _SPLITMIX_INC
        x = (x ^ (x >> _U64(30))) * _SPLITMIX_M1
        x = (x ^ (x >> _U64(27))) * _SPLITMIX_M2
        return x ^ (x >> _U64(31))


def _layer_key(seed: int, layer: int) -> np.ndarray:
    seed_u = np.array([int(seed) & 0xFFFFFFFFFFFFFFFF], dtype=_U64)
    layer_u = np.array([int(layer)], dtype=_U64)
    with np.errstate(over="ignore"):
        return _mix64(_mix64(seed_u) ^ (_mix64(layer_u * _LAYER_SALT)))


def _expert_hashes(layer_key: np.ndarray, n_experts: int) -> np.ndarray:
    experts = np.arange(n_experts, dtype=_U64)
    with np.errstate(over="ignore"):
        return _mix64(layer_key ^ ((experts + _U64(1)) * _EXPERT_SALT))


def _token_hashes(layer_key: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    tokens_u = np.asarray(tokens, dtype=np.int64).astype(_U64)
    with np.errstate(over="ignore"):
        return _mix64(layer_key ^ ((tokens_u + _U64(1)) * _TOKEN_SALT))


def tie_hash(seed: int, layer: int, tokens: np.ndarray, n_experts: int) -> np.ndarray:
    """Deterministic ``[len(tokens), n_experts]`` uint64 tie-break hash of
    ``(seed, layer, token, expert)``."""
    layer_key = _layer_key(seed, layer)
    eh = _expert_hashes(layer_key, n_experts)
    th = _token_hashes(layer_key, np.asarray(tokens))
    with np.errstate(over="ignore"):
        return _mix64(th[:, None] ^ eh[None, :])


# --------------------------------------------------------------------------
# Counts file
# --------------------------------------------------------------------------
def file_sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(counts: np.ndarray) -> str:
    """sha256 of the canonical int64 little-endian bytes of a count vector."""
    arr = np.ascontiguousarray(np.asarray(counts, dtype=np.int64).astype("<i8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_unigram_counts(path: str | os.PathLike[str]) -> np.ndarray:
    """Load a unigram count vector.

    Accepted formats:

    * ``.npy``: a 1-D integer array indexed by token id;
    * ``.json``: either a bare list of integers, or an object with a
      ``"counts"`` list (the ``mesh.hash_router.unigram_counts.v1`` format
      written by ``ops/data/build_hash_counts.py``; ``"vocab_size"``, when
      present, must equal ``len(counts)``).

    Returns an int64 array; negative entries are refused.
    """
    p = str(path)
    if p.endswith(".npy"):
        arr = np.load(p, allow_pickle=False)
    else:
        with open(p, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict):
            if "counts" not in doc:
                raise ValueError(f"{p}: counts JSON object has no 'counts' list")
            arr = np.asarray(doc["counts"])
            declared = doc.get("vocab_size")
            if declared is not None and int(declared) != int(arr.shape[0]):
                raise ValueError(
                    f"{p}: vocab_size {declared} != len(counts) {arr.shape[0]}"
                )
        else:
            arr = np.asarray(doc)
    if arr.ndim != 1:
        raise ValueError(f"{p}: counts must be 1-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(np.mod(arr, 1) == 0):
            arr = arr.astype(np.int64)
        else:
            raise ValueError(f"{p}: counts must be integers")
    arr = arr.astype(np.int64, copy=False)
    if arr.size and int(arr.min()) < 0:
        raise ValueError(f"{p}: counts must be non-negative")
    return arr


def counts_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The descriptive keys (``COUNTS_METADATA_KEYS``) of a counts JSON
    document, without the count vector.  ``{}`` for ``.npy`` / bare-list
    files.  Never raises on a missing key: the sha256 is the identity."""
    p = str(path)
    if p.endswith(".npy"):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    out: dict[str, Any] = {}
    for key in COUNTS_METADATA_KEYS:
        if key in doc and doc[key] is not None:
            value = doc[key]
            out[key] = value if isinstance(value, (str, int, float, bool)) else json.loads(
                json.dumps(value)
            )
    return out


# --------------------------------------------------------------------------
# Checksum / spec
# --------------------------------------------------------------------------
def hash_router_checksum(
    *,
    counts_sha256: str,
    seed: int,
    top_k: int,
    n_experts: int,
    vocab_size: int,
    n_layers: int,
) -> str:
    """sha256 over the canonical description of the table inputs.  Two
    processes that agree on this string build byte-identical tables.

    ``algorithm`` (``HASH_ROUTER_ALGORITHM``) is part of the payload on
    purpose: a table-builder change must produce a different checksum even
    with the same counts file and seed, so a joiner running newer code can
    never verify against an older sidecar (docs/ops/HASH_ROUTER.md section 4).
    """
    payload = {
        "algorithm": HASH_ROUTER_ALGORITHM,
        "counts_sha256": str(counts_sha256),
        "seed": int(seed),
        "top_k": int(top_k),
        "n_experts": int(n_experts),
        "vocab_size": int(vocab_size),
        "n_layers": int(n_layers),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


_COUNTS_CACHE: dict[tuple[str, str], np.ndarray] = {}
_TABLE_CACHE: dict[tuple[str, int], tuple[np.ndarray, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class HashRouterSpec:
    """Everything the per-layer table builder needs, resolved once per model."""

    counts_sha256: str
    seed: int
    top_k: int
    n_experts: int
    vocab_size: int
    n_layers: int
    counts_path: Optional[str] = None

    @property
    def checksum(self) -> str:
        return hash_router_checksum(
            counts_sha256=self.counts_sha256,
            seed=self.seed,
            top_k=self.top_k,
            n_experts=self.n_experts,
            vocab_size=self.vocab_size,
            n_layers=self.n_layers,
        )

    @property
    def k_over_n(self) -> float:
        return float(self.top_k) / float(self.n_experts)

    def counts(self) -> np.ndarray:
        key = (self.counts_path or "", self.counts_sha256)
        with _CACHE_LOCK:
            cached = _COUNTS_CACHE.get(key)
        if cached is not None:
            return cached
        if self.counts_path is None:
            raise RuntimeError(
                "hash router counts are not resident; build the spec with "
                "HashRouterSpec.from_counts or from_config"
            )
        arr = load_unigram_counts(self.counts_path)
        actual = file_sha256(self.counts_path)
        if actual != self.counts_sha256:
            raise ValueError(
                f"hash router counts sha256 mismatch for {self.counts_path}: "
                f"expected {self.counts_sha256}, file has {actual}"
            )
        with _CACHE_LOCK:
            _COUNTS_CACHE[key] = arr
        return arr

    def table(self, layer: int) -> tuple[np.ndarray, dict[str, Any]]:
        """The ``(table, stats)`` of one MoE layer (process-wide cache keyed
        by checksum + layer: every router of a model shares one build)."""
        if not 0 <= int(layer) < int(self.n_layers):
            raise ValueError(
                f"hash router layer {layer} outside [0, {self.n_layers})"
            )
        key = (self.checksum, int(layer))
        with _CACHE_LOCK:
            cached = _TABLE_CACHE.get(key)
        if cached is not None:
            return cached
        built = build_hash_table(
            self.counts(),
            seed=self.seed,
            layer=int(layer),
            n_experts=self.n_experts,
            top_k=self.top_k,
            vocab_size=self.vocab_size,
        )
        with _CACHE_LOCK:
            _TABLE_CACHE.setdefault(key, built)
            return _TABLE_CACHE[key]

    def manifest(self) -> dict[str, Any]:
        """The sidecar payload.  ``checksum_fields`` names exactly the keys
        the checksum covers (so the sidecar documents its own identity), and
        ``counts_metadata`` carries the counts tool's sampling description
        (its ``algorithm``, the members manifest sha, the sampling seed) when
        the counts file is a JSON document that records them."""
        return {
            "algorithm": HASH_ROUTER_ALGORITHM,
            "checksum": self.checksum,
            "checksum_fields": [
                "algorithm",
                "counts_sha256",
                "seed",
                "top_k",
                "n_experts",
                "vocab_size",
                "n_layers",
            ],
            "counts_path": self.counts_path,
            "counts_sha256": self.counts_sha256,
            "counts_metadata": (
                counts_metadata(self.counts_path) if self.counts_path else {}
            ),
            "seed": int(self.seed),
            "top_k": int(self.top_k),
            "n_experts": int(self.n_experts),
            "vocab_size": int(self.vocab_size),
            "n_layers": int(self.n_layers),
            "k_over_n": self.k_over_n,
        }

    @classmethod
    def from_counts(
        cls,
        counts: np.ndarray,
        *,
        seed: int,
        top_k: int,
        n_experts: int,
        vocab_size: int,
        n_layers: int,
    ) -> "HashRouterSpec":
        arr = np.asarray(counts, dtype=np.int64)
        sha = array_sha256(arr)
        spec = cls(
            counts_sha256=sha,
            seed=int(seed),
            top_k=int(top_k),
            n_experts=int(n_experts),
            vocab_size=int(vocab_size),
            n_layers=int(n_layers),
            counts_path=None,
        )
        with _CACHE_LOCK:
            _COUNTS_CACHE[("", sha)] = arr
        return spec

    @classmethod
    def from_config(cls, config: Any) -> "HashRouterSpec":
        """Resolve the spec from a ``MeshModelConfig`` in hash selection mode.

        ``moe_hash_counts_path`` is required; ``moe_hash_counts_sha256``, when
        set, must match the file (a joiner with a different counts file is
        refused at construction, not discovered at the first divergence)."""
        path = getattr(config, "moe_hash_counts_path", None)
        if not path:
            raise ValueError(
                "moe_router_selection_mode='hash' requires moe_hash_counts_path"
            )
        path = str(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"hash router counts file missing: {path}")
        actual = file_sha256(path)
        declared = getattr(config, "moe_hash_counts_sha256", None)
        if declared is not None and str(declared).strip():
            want = str(declared).strip().lower()
            if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
                raise ValueError(
                    f"moe_hash_counts_sha256 {declared!r} is not a 64-hex sha256"
                )
            if want != actual:
                raise ValueError(
                    f"moe_hash_counts_sha256 {want} does not match {path} "
                    f"(file sha256 {actual}); refusing to build hash tables "
                    "from an unverified counts file"
                )
        return cls(
            counts_sha256=actual,
            seed=int(getattr(config, "moe_hash_seed", 0)),
            top_k=int(config.num_experts_per_tok),
            n_experts=int(config.n_routed_experts),
            vocab_size=int(config.vocab_size),
            n_layers=int(config.n_moe_layers),
            counts_path=path,
        )


# --------------------------------------------------------------------------
# Table builder
# --------------------------------------------------------------------------
def _table_dtype(n_experts: int) -> np.dtype:
    if n_experts <= 256:
        return np.dtype(np.uint8)
    if n_experts <= 32767:
        return np.dtype(np.int16)
    raise ValueError("hash router supports at most 32767 experts")


def _select_rows(keys: np.ndarray, top_k: int) -> np.ndarray:
    """Lowest-``top_k`` column indices per row of ``keys`` ``[B, N]``, each row
    ordered by ascending key (deterministic, distinct)."""
    part = np.argpartition(keys, top_k - 1, axis=1)[:, :top_k]
    part_keys = np.take_along_axis(keys, part, axis=1)
    order = np.argsort(part_keys, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def build_hash_table(
    counts: np.ndarray,
    *,
    seed: int,
    layer: int,
    n_experts: int,
    top_k: int,
    vocab_size: Optional[int] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build one layer's ``[vocab, top_k]`` table (see the module docstring).

    Returns ``(table, stats)`` with ``stats`` holding ``expected_load_share``
    (``[n_experts]`` float64 summing to 1), ``expected_load_cv``,
    ``max_token_share`` (most frequent token / total), ``k_over_n``,
    ``saturation_ratio`` (= max_token_share / k_over_n; > 1 saturates),
    ``n_saturating_tokens``, ``observed_tokens``, ``total_count``.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError("counts must be 1-D")
    if counts.size and int(counts.min()) < 0:
        raise ValueError("counts must be non-negative")
    n_experts = int(n_experts)
    top_k = int(top_k)
    if not 0 < top_k <= n_experts:
        raise ValueError(f"top_k must be in [1, n_experts], got {top_k}/{n_experts}")
    vocab = int(vocab_size) if vocab_size is not None else int(counts.shape[0])
    if counts.shape[0] > vocab:
        raise ValueError(
            f"counts cover {counts.shape[0]} ids but vocab_size is {vocab}"
        )
    if counts.shape[0] < vocab:
        counts = np.concatenate([counts, np.zeros(vocab - counts.shape[0], np.int64)])

    layer_key = _layer_key(seed, layer)
    expert_h = _expert_hashes(layer_key, n_experts)
    loads = np.zeros(n_experts, dtype=np.int64)
    table = np.empty((vocab, top_k), dtype=_table_dtype(n_experts))

    observed = np.flatnonzero(counts > 0)
    # Most frequent first; equal counts by ascending token id.
    order = observed[np.lexsort((observed, -counts[observed]))]
    total = int(counts.sum())
    fast_keys = total < _FAST_KEY_LOAD_LIMIT
    tie_shift = _U64(64 - _TIE_BITS)
    load_shift = _U64(_TIE_BITS)

    token_h = _token_hashes(layer_key, order) if order.size else np.empty(0, _U64)
    for pos in range(order.shape[0]):
        t = int(order[pos])
        with np.errstate(over="ignore"):
            tie = _mix64(token_h[pos] ^ expert_h)
        if fast_keys:
            key = (loads.astype(_U64) << load_shift) | (tie >> tie_shift)
            sel = np.argpartition(key, top_k - 1)[:top_k]
            sel = sel[np.argsort(key[sel], kind="stable")]
        else:
            sel = np.lexsort((tie, loads))[:top_k]
        table[t] = sel
        loads[sel] += counts[t]

    # Unseen / zero-count ids: deterministic rows after the observed walk,
    # same rule with the final loads (they add nothing).  Vectorized.
    unseen = np.flatnonzero(counts == 0)
    if unseen.size:
        batch = 8192
        for start in range(0, unseen.shape[0], batch):
            ids = unseen[start : start + batch]
            th = _token_hashes(layer_key, ids)
            with np.errstate(over="ignore"):
                tie = _mix64(th[:, None] ^ expert_h[None, :])
            if fast_keys:
                keys = (loads.astype(_U64) << load_shift)[None, :] | (tie >> tie_shift)
                table[ids] = _select_rows(keys, top_k)
            else:
                for j, t in enumerate(ids):
                    table[int(t)] = np.lexsort((tie[j], loads))[:top_k]

    load_sum = float(loads.sum())
    if load_sum > 0:
        share = loads.astype(np.float64) / load_sum
        cv = float(share.std() / share.mean())
    else:
        share = np.full(n_experts, 1.0 / n_experts)
        cv = 0.0
    k_over_n = float(top_k) / float(n_experts)
    max_share = float(counts.max()) / float(total) if total > 0 else 0.0
    stats = {
        "expected_load_share": share,
        "expected_load_cv": cv,
        "max_token_share": max_share,
        "max_token_id": int(counts.argmax()) if total > 0 else -1,
        "k_over_n": k_over_n,
        "saturation_ratio": (max_share / k_over_n) if k_over_n > 0 else 0.0,
        "n_saturating_tokens": int(
            (counts.astype(np.float64) > k_over_n * float(total)).sum()
        ) if total > 0 else 0,
        "observed_tokens": int(observed.shape[0]),
        "total_count": total,
        "layer": int(layer),
    }
    return table, stats


def stats_summary(stats: dict[str, Any]) -> dict[str, Any]:
    """JSON-serializable subset of a layer's build stats."""
    return {
        key: (float(value) if isinstance(value, (float, np.floating)) else value)
        for key, value in stats.items()
        if key != "expected_load_share"
    }


# --------------------------------------------------------------------------
# Per-forward token context
# --------------------------------------------------------------------------
_ctx = threading.local()


def set_token_context(token_ids: Optional[torch.Tensor]) -> None:
    _ctx.token_ids = token_ids


def get_token_context() -> Optional[torch.Tensor]:
    return getattr(_ctx, "token_ids", None)


@contextlib.contextmanager
def token_context(token_ids: torch.Tensor) -> Iterator[None]:
    """Expose the current forward's input ids to hash-routed MoE layers on
    this thread.  Nested scopes restore the previous value on exit."""
    previous = get_token_context()
    set_token_context(token_ids)
    try:
        yield
    finally:
        set_token_context(previous)


def tensor_aliases(view: torch.Tensor, buffer: torch.Tensor) -> bool:
    """True when ``view``'s elements live inside ``buffer``'s memory (same
    device, storage and address range).  A ``detach()`` / reshape of the
    buffer aliases it; a copy, ``.to()`` or a freshly built tensor does not."""
    if view.device != buffer.device:
        return False
    if buffer.numel() == 0:
        return view.numel() == 0 and view.data_ptr() == buffer.data_ptr()
    lo = int(buffer.data_ptr())
    hi = lo + int(buffer.numel()) * int(buffer.element_size())
    if view.numel() == 0:
        return lo <= int(view.data_ptr()) <= hi
    v_lo = int(view.data_ptr())
    v_hi = v_lo + int(view.numel()) * int(view.element_size())
    return lo <= v_lo and v_hi <= hi


class StaticTokenIdStage:
    """The token ids of a captured (CUDA-graph) microbatch in hash mode.

    A captured forward replays the kernels it recorded; the hash gather
    (``hash_table[token_ids]``) therefore reads whatever memory the ids
    occupied at capture time.  The ids must be a STATIC graph input that is
    copied before every replay, exactly like the trainer's static
    ``ids`` / ``targets`` buffers -- and the thread-local ``token_context``
    the routers resolve their ids from must point at that same buffer during
    capture, or the graph silently replays the capture step's ids forever.

    * ``capture()``: the context to record the forward under -- it sets the
      token context to the static buffer (the model's own per-forward
      context, opened from the same tensor, nests inside it);
    * ``verify_captured(layers)``: after capture, every hash-routed layer's
      last-resolved ids must alias the static buffer (raises otherwise --
      the assertion that hash mode + graphs never reuse ids silently); the
      activation-checkpoint replay of the captured backward resolved the
      same aliased ids (``is_recompute()`` reuses the last forward's ids,
      recorded from the static buffer), so the recomputed gathers read it too;
    * ``stage(ids)``: copies the current microbatch's ids into the buffer;
    * ``replay(graph, ids)``: stage, then replay under ``token_context`` of
      the static buffer (nothing Python-side runs inside a replay; the
      context is set so any eager hook that does run sees the staged ids,
      never a stale tensor).
    """

    def __init__(self, static_ids: torch.Tensor) -> None:
        if not isinstance(static_ids, torch.Tensor):
            raise TypeError("static_ids must be a tensor")
        if static_ids.dtype not in (torch.int64, torch.int32):
            raise TypeError(
                f"static token ids must be an integer tensor, got {static_ids.dtype}"
            )
        self.static_ids = static_ids
        self.captured = False
        self.verified_layers = 0
        self.replays = 0
        self.stages = 0
        # Routing dump (``HashRoutingDump``): the tensors each hash-routed
        # layer's gather read and wrote DURING CAPTURE, keyed by
        # ``(layer_index, recompute)``.  A replay rewrites exactly that
        # memory, so reading it after ``graph.replay()`` is reading the
        # replayed selection.  Empty unless a dump is active.
        self.dump_refs: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor, int, str]] = {}

    @contextlib.contextmanager
    def capture(self) -> Iterator[torch.Tensor]:
        """Record the forward under a token context of the static buffer.

        While this scope is open ``capturing_stage()`` returns this stage on
        EVERY thread (the captured backward's activation-checkpoint replay
        runs on the autograd thread): a routing dump must only register
        tensor references under capture, never read them (a device sync
        inside a stream capture invalidates the capture)."""
        global _CAPTURING_STAGE
        previous = _CAPTURING_STAGE
        _CAPTURING_STAGE = self
        try:
            with token_context(self.static_ids):
                yield self.static_ids
        finally:
            _CAPTURING_STAGE = previous
        self.captured = True

    def stage(self, ids: torch.Tensor, *, non_blocking: bool = False) -> torch.Tensor:
        """Copy ``ids`` into the static buffer (shape must match)."""
        if tuple(ids.shape) != tuple(self.static_ids.shape):
            raise RuntimeError(
                f"hash token ids shape {tuple(ids.shape)} != captured static "
                f"shape {tuple(self.static_ids.shape)}"
            )
        self.static_ids.copy_(ids, non_blocking=non_blocking)
        self.stages += 1
        return self.static_ids

    def verify_captured(self, layers: Iterable[Any]) -> int:
        """Assert every hash-routed layer resolved its ids from the static
        buffer during capture.  Returns the number of layers checked."""
        checked = 0
        for layer in layers:
            if not getattr(layer, "_hash_routed", False):
                continue
            ids = getattr(layer, "_hash_last_token_ids", None)
            name = f"{type(layer).__name__}(moe_idx={getattr(layer, 'moe_idx', '?')})"
            if ids is None:
                raise RuntimeError(
                    f"hash router + CUDA graph: {name} resolved no token ids "
                    "during capture; the captured gather would replay garbage"
                )
            if not tensor_aliases(ids, self.static_ids):
                raise RuntimeError(
                    f"hash router + CUDA graph: {name} resolved its token ids "
                    "from a tensor that is not the graph's static input "
                    f"(ids ptr {int(ids.data_ptr()):#x} device {ids.device}, "
                    f"static ptr {int(self.static_ids.data_ptr()):#x} device "
                    f"{self.static_ids.device}); replays would reuse the "
                    "capture step's ids"
                )
            checked += 1
        if checked == 0:
            raise RuntimeError(
                "hash router + CUDA graph: no hash-routed MoE layer was found "
                "to verify; refusing to capture a graph whose routing cannot "
                "be pinned to the static token-id buffer"
            )
        self.verified_layers = checked
        return checked

    def replay(self, graph: Any, ids: torch.Tensor, *, non_blocking: bool = False) -> None:
        """Stage ``ids`` and replay ``graph`` under the static context."""
        if not self.captured:
            raise RuntimeError(
                "hash router + CUDA graph: replay before capture() recorded a "
                "forward under the static token context"
            )
        self.stage(ids, non_blocking=non_blocking)
        with token_context(self.static_ids):
            graph.replay()
        self.replays += 1
        dump = routing_dump()
        if dump is not None and self.dump_refs:
            # Read the captured gathers' output memory: the replay just
            # rewrote it for the staged ids (same stream, so the copy to
            # host orders after the replay).
            dump.flush_replay(self)


# --------------------------------------------------------------------------
# Routing dump (MESH_HASH_ROUTING_DUMP): the gate-3 evidence
# --------------------------------------------------------------------------
_CAPTURING_STAGE: Optional["StaticTokenIdStage"] = None
ROUTING_DUMP_ENV = "MESH_HASH_ROUTING_DUMP"
ROUTING_DUMP_MODES = ("eager", "eager_recompute", "replay", "replay_recompute")
ROUTING_DUMP_RECORDS = "hash_routing_dump.jsonl"


def capturing_stage() -> Optional["StaticTokenIdStage"]:
    """The ``StaticTokenIdStage`` whose ``capture()`` scope is open (any
    thread), else ``None``."""
    return _CAPTURING_STAGE


def _stream_capturing(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # pragma: no cover - no CUDA runtime
        return False


def dump_positions(n_tokens: int, count: int) -> np.ndarray:
    """``count`` distinct, evenly spaced flat positions in ``[0, n_tokens)``
    (the same positions for every record of a shape, so two microbatches
    are compared at identical positions)."""
    n = int(n_tokens)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    c = max(1, min(int(count), n))
    if c == 1:
        return np.zeros(1, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, c).round().astype(np.int64))


def _table_sha256(table: torch.Tensor) -> str:
    return array_sha256(table.detach().cpu().numpy().astype(np.int64).reshape(-1))


class HashRoutingDump:
    """Records ``(token id, selected expert ids)`` at a few positions of the
    first ``microbatches`` microbatches of every hash-routed layer, per mode:

    * ``eager`` -- an eager forward (``SigmoidRouter._hash_route`` runs
      Python; the values are read right there);
    * ``eager_recompute`` -- the activation-checkpoint replay of an eager
      step (``is_recompute()``; on the autograd thread);
    * ``replay`` / ``replay_recompute`` -- a CUDA-graph replay: no Python
      runs inside a replay, so under capture the router only REGISTERS the
      tensors its gather read (the ids) and wrote (the selection) on the
      capturing ``StaticTokenIdStage``; ``StaticTokenIdStage.replay``
      reads them after ``graph.replay()`` (``flush_replay``).  The
      recompute entry is the captured backward's checkpoint replay.

    Output (``directory``): ``hash_routing_dump.jsonl`` (one JSON record per
    layer x microbatch x mode: ``positions``, ``token_ids``, ``selected``,
    ``staged_token_ids`` for replays, the router's ``checksum`` and the
    layer's ``table_sha256``) and ``ids_<mode>_<microbatch>.npy`` (the whole
    flat id vector of that microbatch, for an eager reference forward).
    Rank 0 only; inert after every mode reached its quota (one dict lookup
    per router call).  ``ops/eval/hash_routing_smoke_check.py`` is the reader.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        microbatches: int = 8,
        positions: int = 16,
    ) -> None:
        self.directory = str(directory)
        self.microbatches = max(1, int(microbatches))
        self.positions = max(1, int(positions))
        self._lock = threading.Lock()
        self._seq = 0
        # per mode: the microbatch counter and the layers seen in the
        # current microbatch (a repeated layer starts the next one; that is
        # order-agnostic, so the backward-order recompute counts too).
        self._mb: dict[str, int] = {mode: -1 for mode in ROUTING_DUMP_MODES}
        self._seen: dict[str, set[int]] = {mode: set() for mode in ROUTING_DUMP_MODES}
        self._done: dict[str, bool] = {mode: False for mode in ROUTING_DUMP_MODES}
        self._table_sha: dict[int, str] = {}
        os.makedirs(self.directory, exist_ok=True)
        self._path = os.path.join(self.directory, ROUTING_DUMP_RECORDS)
        self.records = 0

    # -- quota bookkeeping ---------------------------------------------------
    def _next_microbatch(self, mode: str, layer_index: int) -> Optional[int]:
        """The microbatch ordinal this record belongs to, or ``None`` once
        the mode's quota is spent (caller holds the lock)."""
        if self._done[mode]:
            return None
        if layer_index in self._seen[mode] or self._mb[mode] < 0:
            self._mb[mode] += 1
            self._seen[mode] = set()
            if self._mb[mode] >= self.microbatches:
                self._done[mode] = True
                return None
        self._seen[mode].add(layer_index)
        return self._mb[mode]

    def mode_done(self, mode: str) -> bool:
        return self._done[mode]

    def table_sha256(self, layer_index: int, table: torch.Tensor) -> str:
        sha = self._table_sha.get(int(layer_index))
        if sha is None:
            sha = _table_sha256(table)
            self._table_sha[int(layer_index)] = sha
        return sha

    # -- the router-side entry -------------------------------------------------
    def record(
        self,
        *,
        layer_index: int,
        token_ids: torch.Tensor,
        indices: torch.Tensor,
        table: torch.Tensor,
        checksum: Optional[str],
        recompute: bool,
    ) -> None:
        """Called from ``SigmoidRouter._hash_route`` (ids flat ``[T]``,
        indices ``[T, k]``).  Under capture: register only."""
        stage = capturing_stage()
        if stage is not None or _stream_capturing(indices):
            mode = "replay_recompute" if recompute else "replay"
            if self._done[mode]:
                return
            if stage is None:
                return  # a capture this module does not own: nothing to flush it
            stage.dump_refs[(int(layer_index), bool(recompute))] = (
                token_ids,
                indices,
                int(token_ids.numel()),
                str(checksum),
            )
            return
        mode = "eager_recompute" if recompute else "eager"
        if self._done[mode]:
            return
        with self._lock:
            mb = self._next_microbatch(mode, int(layer_index))
            if mb is None:
                return
            self._write(
                mode=mode,
                microbatch=mb,
                layer_index=int(layer_index),
                token_ids=token_ids.reshape(-1),
                indices=indices,
                staged=None,
                table=table,
                checksum=checksum,
            )

    def flush_replay(self, stage: "StaticTokenIdStage") -> None:
        """After ``graph.replay()``: one record per captured layer entry."""
        with self._lock:
            for (layer_index, recompute), (ids_ref, idx_ref, _n, checksum) in sorted(
                stage.dump_refs.items()
            ):
                mode = "replay_recompute" if recompute else "replay"
                if self._done[mode]:
                    continue
                mb = self._next_microbatch(mode, layer_index)
                if mb is None:
                    continue
                self._write(
                    mode=mode,
                    microbatch=mb,
                    layer_index=layer_index,
                    token_ids=ids_ref.reshape(-1),
                    indices=idx_ref,
                    staged=stage.static_ids.reshape(-1),
                    table=None,
                    checksum=checksum,
                    table_sha=self._table_sha.get(layer_index),
                )

    def _write(
        self,
        *,
        mode: str,
        microbatch: int,
        layer_index: int,
        token_ids: torch.Tensor,
        indices: torch.Tensor,
        staged: Optional[torch.Tensor],
        table: Optional[torch.Tensor],
        checksum: Optional[str],
        table_sha: Optional[str] = None,
    ) -> None:
        n_tokens = int(token_ids.numel())
        pos = dump_positions(n_tokens, self.positions)
        pos_t = torch.as_tensor(pos, device=token_ids.device)
        ids_cpu = token_ids.detach().index_select(0, pos_t).cpu().numpy().astype(np.int64)
        sel_cpu = indices.detach().index_select(0, pos_t).cpu().numpy().astype(np.int64)
        record: dict[str, Any] = {
            "seq": self._seq,
            "mode": mode,
            "microbatch": int(microbatch),
            "layer_index": int(layer_index),
            "n_tokens": n_tokens,
            "positions": pos.tolist(),
            "token_ids": ids_cpu.tolist(),
            "selected": sel_cpu.tolist(),
            "checksum": checksum,
        }
        if staged is not None:
            record["staged_token_ids"] = (
                staged.detach().index_select(0, pos_t).cpu().numpy().astype(np.int64).tolist()
            )
        if table is not None:
            table_sha = self.table_sha256(layer_index, table)
        if table_sha is not None:
            record["table_sha256"] = table_sha
        # The whole id vector once per (mode, microbatch): the reference
        # forward replays it.  The first layer of the microbatch writes it.
        ids_name = f"ids_{mode}_{int(microbatch):04d}.npy"
        ids_path = os.path.join(self.directory, ids_name)
        if not os.path.exists(ids_path):
            np.save(ids_path, token_ids.detach().cpu().numpy().astype(np.int64))
        record["ids_file"] = ids_name
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._seq += 1
        self.records += 1


_ROUTING_DUMP: Optional[HashRoutingDump] = None
_ROUTING_DUMP_RESOLVED = False


def _is_rank0() -> bool:
    for key in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(key)
        if value is not None and value.strip():
            return value.strip() == "0"
    return True


def routing_dump() -> Optional[HashRoutingDump]:
    """The process-wide dump when ``MESH_HASH_ROUTING_DUMP`` names a
    directory and this is rank 0; ``None`` otherwise (one boolean after
    the first call).  ``MESH_HASH_ROUTING_DUMP_MICROBATCHES`` (default 8)
    and ``MESH_HASH_ROUTING_DUMP_POSITIONS`` (default 16) size it."""
    global _ROUTING_DUMP, _ROUTING_DUMP_RESOLVED
    if _ROUTING_DUMP_RESOLVED:
        return _ROUTING_DUMP
    _ROUTING_DUMP_RESOLVED = True
    directory = os.environ.get(ROUTING_DUMP_ENV, "").strip()
    if directory and _is_rank0():
        _ROUTING_DUMP = HashRoutingDump(
            directory,
            microbatches=int(os.environ.get("MESH_HASH_ROUTING_DUMP_MICROBATCHES", "8")),
            positions=int(os.environ.get("MESH_HASH_ROUTING_DUMP_POSITIONS", "16")),
        )
    return _ROUTING_DUMP


def set_routing_dump(dump: Optional[HashRoutingDump]) -> None:
    """Install (or clear, ``None``) the process-wide dump explicitly: tests
    and the checker's in-process reference forward."""
    global _ROUTING_DUMP, _ROUTING_DUMP_RESOLVED
    _ROUTING_DUMP = dump
    _ROUTING_DUMP_RESOLVED = True


def reset_routing_dump() -> None:
    """Forget the resolved dump so the next ``routing_dump()`` re-reads the
    environment (tests)."""
    global _ROUTING_DUMP, _ROUTING_DUMP_RESOLVED
    _ROUTING_DUMP = None
    _ROUTING_DUMP_RESOLVED = False


def write_sidecar(path: str | os.PathLike[str], manifest: dict[str, Any]) -> None:
    """Write the small JSON sidecar a joiner compares its own build against."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
