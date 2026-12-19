"""Eval window sets decoupled from the training sequence length (WP D).

``evaluate()`` in the trainer reads fixed-layout val windows of
``seq_len + 1`` tokens (``MESH_EVAL_VAL_LAYOUT=fixed``, ops/eval/
build_val_fixed.py). A 32k / 131k phase must keep scoring the P1 4k windows
(``eval/val_real`` continuity) AND score long windows of its own context, so
the eval sequence length and the extra window sets are configured here,
independently of ``--seq-len``:

``MESH_EVAL_VAL_SEQ_LEN``
    The seq_len of the primary val file (``val_real`` / ``val_surr`` and the
    ``val_p2_*`` second block). Default = the training ``--seq-len``, which
    keeps the existing series byte-identical.

``MESH_EVAL_VAL_LONG``
    Comma-separated extra fixed-layout window sets::

        NAME=SEQ_LEN:SOURCE[:BATCHES[:packed|unpacked[:slice=K]]]

    e.g. ``val_32k=32768:http://10.0.1.5:9600/p3_32k/val_fixed_32k.u32.bin:16``.
    NAME becomes the metric prefix (row keys ``NAME_surr`` / ``NAME_real``,
    W&B ``eval/NAME`` = the real loss, like ``eval/val_p2``); SOURCE is a
    local path or an http(s) URL of a file built by ops/eval/build_val_fixed.py,
    ops/data/longctx/make_val_fixed.py or ops/data/build_val_mix.py (windows of
    SEQ_LEN + 1 tokens in file order); BATCHES (default ``--eval-batches``; 0 =
    every window in the file) is the number of eval batches; ``packed``
    (default: follow MESH_PACKED_DOCS) derives per-document ``cu_seqlens`` from
    the in-band EOS exactly as training does, so a long-window loss is scored
    with the same document masking the phase trains with.

Fleet-sliced scoring (NEXT.md section 7, docs/ops/VAL_MIX.md)
    ``slice=K`` (or ``MESH_EVAL_VAL_SLICES=NAME:K``) turns on a cheap per-box
    slice of the set: box ``i`` scores the windows ``w`` with ``w % K == i % K``
    of the scored subset on the slice cadence and the whole subset on the full
    cadence. ``i`` is the box's rank among the LIVE boxes in roster (node id)
    order when the trainer has a live view (``resolve_slice_index`` with the
    px fleet-clock peers; a departed box's residue is re-covered by the
    survivors and a joiner takes the vacated rank), else its fleet node id
    (``slice_index_from_env``; a joiner with id >= K then duplicates a slice
    and a leaver's residue stays uncovered, which the aggregate reports as
    ``coverage < 1`` / ``incomplete``)::

        MESH_EVAL_VAL_LONG_FULL_EVERY   full-set steps (explicit 0 = off; unset = --eval-every)
        MESH_EVAL_VAL_LONG_SLICE_EVERY  slice steps (0 = off)

    Row keys: ``NAME_real`` (full), ``NAME_slice_real`` + ``NAME_slice_windows``
    + ``NAME_slice_index`` (slice; also emitted on full steps from the same
    forwards so the slice series has no gaps). With a val_mix sidecar
    (``SOURCE + ".json"``, schema ``val_mix:1``) every set also reports
    ``NAME_real_by_source/<member>`` (full) and ``NAME_slice_real_by_source/
    <member>`` (slice): the windows are batched member-pure, so a batch's
    token-mean loss belongs to exactly one member. Partial batches are padded
    with repeated windows whose targets are masked (``ignore_index``), so the
    means are exact and the batch shape is constant. Without a sidecar and
    without ``slice=``, the batches are the historical file-order batches.

Torch-free except for the tensors ``pack_rows`` builds; no I/O until
``open_val_dataset`` / ``load_val_mix_sidecar``. Pure functions first (tests),
trainer glue last.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

__all__ = [
    "trainer_val_enabled",
    "IGNORE_INDEX",
    "LongValCadence",
    "LongValSet",
    "LongValSpec",
    "WindowBatch",
    "eval_val_seq_len",
    "fixed_window_count",
    "fixed_window_rows",
    "fleet_slice_aggregate",
    "live_rank_slice_index",
    "load_val_mix_sidecar",
    "open_val_dataset",
    "parse_long_val_specs",
    "parse_slice_env",
    "parse_val_mix_sidecar",
    "plan_window_batches",
    "resolve_batches",
    "resolve_slice_index",
    "scored_windows",
    "slice_index_from_env",
    "slice_windows",
    "summarize_window_losses",
    "sustained_uptick",
    "validate_slice_cadence",
]

IGNORE_INDEX = -100  # torch cross-entropy default; mesh/data/packed_docs.IGNORE_INDEX


def trainer_val_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Sealed master switch, checked before any trainer validation work."""
    env = os.environ if env is None else env
    value = env.get("MESH_EVAL_TRAINER_VAL", "1")
    if value not in ("0", "1"):
        raise ValueError("MESH_EVAL_TRAINER_VAL must be 0 or 1")
    return value == "1"

# The node identity the fleet launches a box under (ops/fleet/run_training_node.sh
# exports MESH_PX_OUTER_NODE_ID=C24_NODE_ID; owner / checkpoint slots default to
# it). MESH_EVAL_VAL_SLICE_INDEX is an explicit override for tests and drills.
SLICE_INDEX_ENV_LADDER = (
    "MESH_EVAL_VAL_SLICE_INDEX",
    "MESH_PX_OUTER_NODE_ID",
    "MESH_PX_NODE_ID",
    "MESH_TRUNK_NODE_ID",
    "MESH_DATA_BOX_ID",
)


@dataclass(frozen=True)
class LongValSpec:
    name: str
    seq_len: int
    source: str
    batches: int = -1          # -1 = the trainer's --eval-batches; 0 = every window in the file
    packed: bool | None = None # None = follow MESH_PACKED_DOCS
    slice_k: int = 0           # 0 = no per-box slice mode; K = boxes sharing the set

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name or not all(ch.isalnum() or ch == "_" for ch in name):
            raise ValueError(f"long val set name {self.name!r} must be [A-Za-z0-9_]+")
        if name in {"val", "val_surr", "val_real", "val_p2", "val_p2_surr", "val_p2_real"}:
            raise ValueError(f"long val set name {name!r} collides with the primary val series")
        if int(self.seq_len) <= 0:
            raise ValueError(f"{name}: seq_len must be positive")
        if not str(self.source).strip():
            raise ValueError(f"{name}: a source path or URL is required")
        if int(self.batches) < -1:
            raise ValueError(f"{name}: batches must be -1, 0 or positive")
        if int(self.slice_k) < 0:
            raise ValueError(f"{name}: slice K must be 0 (off) or positive")

    @property
    def is_url(self) -> bool:
        return str(self.source).startswith(("http://", "https://"))

    @property
    def sliced(self) -> bool:
        return int(self.slice_k) > 0


def eval_val_seq_len(train_seq_len: int, env: Mapping[str, str] | None = None) -> int:
    """``MESH_EVAL_VAL_SEQ_LEN`` or the training seq_len (default identity)."""
    env = os.environ if env is None else env
    raw = str(env.get("MESH_EVAL_VAL_SEQ_LEN", "") or "").strip()
    if not raw:
        return int(train_seq_len)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"MESH_EVAL_VAL_SEQ_LEN={raw!r} is not an integer") from exc
    if value <= 0:
        raise ValueError("MESH_EVAL_VAL_SEQ_LEN must be positive")
    return value


def parse_slice_env(raw: str | None) -> dict[str, int]:
    """``MESH_EVAL_VAL_SLICES=NAME:K[,NAME2:K2]`` -> {name: K}. K = 0 turns a
    set's slice mode off (overrides a ``slice=`` field in the spec)."""
    out: dict[str, int] = {}
    for entry in str(raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, k_raw = entry.partition(":")
        if not sep or not name.strip() or not k_raw.strip().isdigit():
            raise ValueError(f"MESH_EVAL_VAL_SLICES entry {entry!r}: expected NAME:K")
        out[name.strip()] = int(k_raw.strip())
    return out


def _parse_slice_field(text: str) -> int | None:
    """``slice=K`` -> K; anything else -> None."""
    key, sep, value = text.strip().partition("=")
    if sep and key.strip().lower() == "slice":
        value = value.strip()
        if not value.isdigit():
            raise ValueError(f"slice={value!r} is not a non-negative integer")
        return int(value)
    return None


def parse_long_val_specs(raw: str | None, *, default_packed: bool = False,
                         slices: Mapping[str, int] | None = None) -> list[LongValSpec]:
    """Parse ``MESH_EVAL_VAL_LONG`` (see the module docstring). Names must be
    unique; a malformed entry is a ValueError naming it. ``slices`` (the parsed
    ``MESH_EVAL_VAL_SLICES``) overrides the ``slice=K`` field per name."""
    out: list[LongValSpec] = []
    seen: set[str] = set()
    slices = dict(slices or {})
    for entry in str(raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"MESH_EVAL_VAL_LONG entry {entry!r}: expected NAME=SEQ_LEN:SOURCE[:BATCHES[:packed|unpacked[:slice=K]]]")
        name, rest = entry.split("=", 1)
        parts = rest.split(":")
        # SOURCE may itself contain ':' (http://host:port/...): seq_len is the
        # first field, then the source runs until the trailing numeric /
        # packed / slice fields.
        if len(parts) < 2:
            raise ValueError(f"MESH_EVAL_VAL_LONG entry {entry!r}: missing SOURCE")
        seq_raw = parts[0].strip()
        tail = parts[1:]
        packed: bool | None = None
        batches = -1
        slice_k = 0
        if tail and _parse_slice_field(tail[-1]) is not None:
            try:
                slice_k = int(_parse_slice_field(tail[-1]) or 0)
            except ValueError as exc:
                raise ValueError(f"MESH_EVAL_VAL_LONG entry {entry!r}: {exc}") from exc
            tail = tail[:-1]
        if tail and tail[-1].strip().lower() in {"packed", "unpacked"}:
            packed = tail[-1].strip().lower() == "packed"
            tail = tail[:-1]
        if len(tail) >= 2 and tail[-1].strip().lstrip("-").isdigit():
            batches = int(tail[-1].strip())
            tail = tail[:-1]
        source = ":".join(tail).strip()
        try:
            seq_len = int(seq_raw)
        except ValueError as exc:
            raise ValueError(f"MESH_EVAL_VAL_LONG entry {entry!r}: SEQ_LEN {seq_raw!r} is not an integer") from exc
        set_name = name.strip()
        if set_name in slices:
            slice_k = int(slices[set_name])
        spec = LongValSpec(name=set_name, seq_len=seq_len, source=source, batches=batches,
                           packed=default_packed if packed is None else packed, slice_k=slice_k)
        if spec.name in seen:
            raise ValueError(f"MESH_EVAL_VAL_LONG: duplicate set name {spec.name!r}")
        seen.add(spec.name)
        out.append(spec)
    unknown = sorted(set(slices) - seen)
    if unknown:
        raise ValueError(f"MESH_EVAL_VAL_SLICES names no MESH_EVAL_VAL_LONG set: {unknown}")
    return out


def fixed_window_count(n_tokens: int, seq_len: int) -> int:
    """Windows of ``seq_len + 1`` tokens in a fixed-layout file."""
    return int(n_tokens) // (int(seq_len) + 1)


def resolve_batches(spec: LongValSpec, *, n_tokens: int, batch_size: int, default_batches: int) -> int:
    """The eval batch count of a set: explicit, the trainer default, or every
    window (0). Refuses a file shorter than the request (a truncated fetch
    must never silently shrink a series)."""
    windows = fixed_window_count(n_tokens, spec.seq_len)
    if spec.batches == 0:
        batches = windows // max(1, int(batch_size))
    else:
        batches = int(default_batches) if spec.batches < 0 else int(spec.batches)
    need = batches * max(1, int(batch_size))
    if batches <= 0 or windows < need:
        raise ValueError(
            f"{spec.name}: fixed val layout has {windows} windows of {spec.seq_len + 1} tokens, "
            f"need {need} ({batches} batches x {batch_size})"
        )
    return batches


def fixed_window_rows(dataset, batch_index: int, *, batch_size: int, seq_len: int) -> np.ndarray:
    """Rows ``[batch_index * batch_size, (batch_index + 1) * batch_size)`` of a
    fixed-layout file as an int64 (batch_size, seq_len + 1) array, read in
    file order (the same slices ``_fixed_window_batch`` in the trainer takes)."""
    window = int(seq_len) + 1
    rows = []
    for b in range(int(batch_size)):
        start = (int(batch_index) * int(batch_size) + b) * window
        rows.append(np.asarray(dataset.data[start:start + window], dtype=np.int64))
    return np.stack(rows)


def window_rows(dataset, windows: Sequence[int], *, seq_len: int) -> np.ndarray:
    """The given file windows (any order) as an int64 (len(windows), seq_len + 1) array."""
    window = int(seq_len) + 1
    rows = [np.asarray(dataset.data[int(w) * window:(int(w) + 1) * window], dtype=np.int64) for w in windows]
    return np.stack(rows)


def open_val_dataset(spec: LongValSpec, *, local_cls: Callable[..., Any], stream_cls: Callable[..., Any]):
    """A TokenDataset-like object for the set: ``stream_cls([url], seq_len=)``
    for URLs, ``local_cls(path, seq_len=)`` for paths."""
    if spec.is_url:
        return stream_cls([spec.source], seq_len=int(spec.seq_len))
    return local_cls(spec.source, seq_len=int(spec.seq_len))


# ---------------------------------------------------------------------------
# Slice partition, batch planning, per-set summaries (pure)
# ---------------------------------------------------------------------------

def slice_index_from_env(env: Mapping[str, str] | None = None, *, default: int = 0) -> int:
    """This box's slice index: the first set entry of ``SLICE_INDEX_ENV_LADDER``
    (``MESH_EVAL_VAL_SLICE_INDEX`` override, then the fleet node id the launch
    wrapper exports), else ``default``. A joiner takes the slice of its node id."""
    env = os.environ if env is None else env
    for key in SLICE_INDEX_ENV_LADDER:
        raw = str(env.get(key, "") or "").strip()
        if not raw:
            continue
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{key}={raw!r} is not an integer node index") from exc
    return int(default)


def live_rank_slice_index(node_id: int, live_node_ids: Iterable[int]) -> int:
    """This box's rank among the LIVE boxes in roster order (ascending fleet
    node id, this box included): the slice assignment that keeps every residue
    class covered while ``len(live) >= K`` whatever the ids are. A box that
    leaves shifts the ranks above it down (its residue is re-covered by the
    survivors), a joiner takes the first vacant rank; with fewer live boxes
    than K the top residues are uncovered and the aggregate says so."""
    ids = {int(n) for n in live_node_ids}
    ids.add(int(node_id))
    return sorted(ids).index(int(node_id))


def resolve_slice_index(env: Mapping[str, str] | None = None, *, live_node_ids: Iterable[int] | None = None,
                        default: int = 0) -> tuple[int, str]:
    """``(slice index, source)`` for this box, most robust source first:

    ``override``   ``MESH_EVAL_VAL_SLICE_INDEX`` (drills/tests; always wins);
    ``live_rank``  the rank among the live boxes (``live_node_ids`` = the peers
                   the trainer currently hears, e.g. the px fleet clock's
                   ``live_peers()``; this box's node id is added) when that
                   view names at least one peer -- an empty view cannot tell
                   "alone" from "blind" and falls through;
    ``node_id``    the fleet node id from the launch environment (``i % K``);
    ``default``    ``default`` when nothing above is set.
    """
    env = os.environ if env is None else env
    raw = str(env.get(SLICE_INDEX_ENV_LADDER[0], "") or "").strip()
    if raw:
        return slice_index_from_env(env, default=default), "override"
    node_raw = ""
    for key in SLICE_INDEX_ENV_LADDER[1:]:
        node_raw = str(env.get(key, "") or "").strip()
        if node_raw:
            break
    node_id = slice_index_from_env(env, default=default) if node_raw else None
    peers = None if live_node_ids is None else [int(n) for n in live_node_ids]
    if peers:
        return live_rank_slice_index(int(default if node_id is None else node_id), peers), "live_rank"
    if node_id is not None:
        return int(node_id), "node_id"
    return int(default), "default"


def slice_windows(n_windows: int, k: int, index: int) -> list[int]:
    """Window indices ``w`` in ``[0, n_windows)`` with ``w % k == index % k``;
    every window when ``k <= 0``. The K residue classes partition the set, so K
    boxes with distinct ``index % k`` cover every window exactly once."""
    n = int(n_windows)
    if int(k) <= 0:
        return list(range(n))
    r = int(index) % int(k)
    return list(range(r, n, int(k)))


def scored_windows(n_windows: int, mode: str, *, slice_k: int = 0, slice_index: int = 0) -> list[int]:
    """The windows a box scores under ``mode``: ``"full"`` = all of the scored
    subset; ``"slice"`` = its residue class."""
    if mode == "full":
        return list(range(int(n_windows)))
    if mode == "slice":
        if int(slice_k) <= 0:
            raise ValueError("slice mode needs slice_k > 0")
        return slice_windows(n_windows, slice_k, slice_index)
    raise ValueError(f"unknown long-val mode {mode!r}")


@dataclass(frozen=True)
class WindowBatch:
    """One eval forward of a long set: ``windows`` are the real file windows
    (all of one ``source`` member, all in or all out of the box's slice) and
    ``pad`` rows are appended (windows repeated from the batch) with masked
    targets so the batch shape stays ``batch_size``."""

    windows: tuple[int, ...]
    source: str | None = None
    in_slice: bool = True
    pad: int = 0

    @property
    def rows(self) -> tuple[int, ...]:
        """File windows to read, real ones first, then the pad repeats."""
        if self.pad <= 0:
            return self.windows
        reps = [self.windows[i % len(self.windows)] for i in range(self.pad)]
        return self.windows + tuple(reps)

    @property
    def n_real(self) -> int:
        return len(self.windows)


def plan_window_batches(windows: Sequence[int], *, batch_size: int, sources: Sequence[str] | None = None,
                        slice_k: int = 0, slice_index: int = 0) -> list[WindowBatch]:
    """Group ``windows`` into forwards of ``batch_size`` rows so that every
    batch is pure in ``(source member, in-slice)``: member-pure batches make
    ``NAME_real_by_source/<member>`` exact from batch means, slice-pure batches
    let a full-set eval also emit the box's slice mean from the same forwards.
    Groups keep file order inside and are ordered by first appearance; a
    group's last batch is padded (masked repeats). Without ``sources`` and
    with ``slice_k == 0`` there is one group in file order (the historical
    layout; no padding when ``len(windows) % batch_size == 0``)."""
    bs = max(1, int(batch_size))
    if sources is not None:
        n_src = len(sources)
        for w in windows:
            if int(w) < 0 or int(w) >= n_src:
                raise ValueError(f"window {w} has no sidecar entry ({n_src} provenance rows)")
    groups: dict[tuple[str | None, bool], list[int]] = {}
    for w in windows:
        w = int(w)
        src = None if sources is None else str(sources[w])
        in_slice = True if int(slice_k) <= 0 else (w % int(slice_k) == int(slice_index) % int(slice_k))
        groups.setdefault((src, in_slice), []).append(w)
    out: list[WindowBatch] = []
    for (src, in_slice), ws in groups.items():
        for i in range(0, len(ws), bs):
            chunk = tuple(ws[i:i + bs])
            out.append(WindowBatch(windows=chunk, source=src, in_slice=in_slice, pad=bs - len(chunk)))
    return out


def _weighted_mean(pairs: Iterable[tuple[float, int]]) -> float | None:
    total = 0.0
    weight = 0
    for value, n in pairs:
        total += float(value) * int(n)
        weight += int(n)
    return None if weight <= 0 else total / weight


def summarize_window_losses(name: str, batches: Sequence[WindowBatch], losses: Sequence[float], *,
                            mode: str, slice_k: int = 0, slice_index: int = 0,
                            suffix: str = "real") -> dict[str, float]:
    """Row keys of one long set from its planned batches and their token-mean
    losses (one per batch, ``len(losses) == len(batches)``), weighting every
    batch by its real (unpadded) window count:

    full mode
        ``NAME_<suffix>`` (all windows), ``NAME_<suffix>_by_source/<member>``
        when the batches carry members, and -- when ``slice_k > 0`` -- the
        box's ``NAME_slice_<suffix>`` / ``NAME_slice_windows`` /
        ``NAME_slice_index`` from the in-slice batches.
    slice mode
        ``NAME_slice_<suffix>``, ``NAME_slice_windows``, ``NAME_slice_index``,
        ``NAME_slice_<suffix>_by_source/<member>``.
    """
    if len(batches) != len(losses):
        raise ValueError(f"{name}: {len(batches)} batches but {len(losses)} losses")
    out: dict[str, float] = {}
    pairs = list(zip(losses, batches))
    by_source: dict[str, list[tuple[float, int]]] = {}

    def _emit(prefix: str, sel: list[tuple[float, WindowBatch]]) -> int:
        mean = _weighted_mean((loss, wb.n_real) for loss, wb in sel)
        if mean is not None:
            out[f"{prefix}_{suffix}"] = float(mean)
        by_source.clear()
        for loss, wb in sel:
            if wb.source is not None:
                by_source.setdefault(wb.source, []).append((float(loss), wb.n_real))
        for member in sorted(by_source):
            out[f"{prefix}_{suffix}_by_source/{member}"] = float(_weighted_mean(by_source[member]))
        return sum(wb.n_real for _, wb in sel)

    if mode == "full":
        _emit(name, pairs)
        if int(slice_k) > 0:
            n_slice = _emit(f"{name}_slice", [(l, wb) for l, wb in pairs if wb.in_slice])
            out[f"{name}_slice_windows"] = float(n_slice)
            out[f"{name}_slice_index"] = float(int(slice_index) % int(slice_k))
    elif mode == "slice":
        if int(slice_k) <= 0:
            raise ValueError(f"{name}: slice mode needs slice_k > 0")
        n_slice = _emit(f"{name}_slice", pairs)
        out[f"{name}_slice_windows"] = float(n_slice)
        out[f"{name}_slice_index"] = float(int(slice_index) % int(slice_k))
    else:
        raise ValueError(f"{name}: unknown mode {mode!r}")
    return out


def fleet_slice_aggregate(rows: Iterable[Mapping[str, Any]], *, n_windows: int,
                          slice_k: int | None = None) -> dict[str, float | int]:
    """Fleet aggregate of one step's per-box slice rows (dashboard collector;
    docs/ops/VAL_MIX.md says where ops/dash/app/collector.py should call it).

    ``rows``: one mapping per box with ``index`` (``NAME_slice_index``),
    ``windows`` (``NAME_slice_windows``) and ``mean`` (``NAME_slice_real``).
    ``n_windows`` is the set's scored window count (``batches x batch_size``);
    ``slice_k`` (the K the fleet ran with) folds ``index`` to its residue
    class. Boxes reporting the same residue scored the same windows: their
    means are averaged and the windows counted once. Returns::

        {"mean": window-weighted mean NLL over the distinct slices,
         "windows": distinct windows scored, "coverage": windows / n_windows,
         "incomplete": coverage < 1 (a partial mean is never reported as the
         full set's), "boxes": rows used, "slices": distinct residues,
         "duplicates": rows beyond the first per residue}

    ``mean`` is ``nan``, coverage 0.0 and ``incomplete`` True when no usable
    row is given. Torch-free; a row with a non-finite mean or zero windows is
    ignored.
    """
    per_slice: dict[int, list[tuple[float, int]]] = {}
    boxes = 0
    duplicates = 0
    for row in rows:
        try:
            idx = int(row["index"])
            n = int(row["windows"])
            mean = float(row["mean"])
        except (KeyError, TypeError, ValueError):
            continue
        if n <= 0 or mean != mean or mean in (float("inf"), float("-inf")):
            continue
        if slice_k is not None and int(slice_k) > 0:
            idx = idx % int(slice_k)
        bucket = per_slice.setdefault(idx, [])
        if bucket:
            duplicates += 1
        bucket.append((mean, n))
        boxes += 1
    total = 0.0
    windows = 0
    for entries in per_slice.values():
        n = max(n for _, n in entries)
        mean = sum(m for m, _ in entries) / len(entries)
        total += mean * n
        windows += n
    coverage = (float(windows) / float(n_windows)) if int(n_windows) > 0 else 0.0
    return {
        "mean": (total / windows) if windows > 0 else float("nan"),
        "windows": int(windows),
        "coverage": coverage,
        "incomplete": bool(coverage < 1.0),
        "boxes": int(boxes),
        "slices": int(len(per_slice)),
        "duplicates": int(duplicates),
    }


def _trailing_rises(values: Sequence[float]) -> int:
    """Consecutive strict rises at the end of ``values`` (``m0 < m1 < m2`` = 2)."""
    n = 0
    for a, b in zip(reversed(values[:-1]), reversed(values)):
        if b > a:
            n += 1
        else:
            break
    return n


def sustained_uptick(points: Sequence[tuple[float, float, float | None]], *, rises: int = 3,
                     fallback_after: int = 2) -> dict[str, Any]:
    """The reserved LR intervention's trigger (docs/ops/VAL_MIX.md section 5)
    over the slice evals so far, chronological ``(coverage, slice_mean,
    full_mean)`` per slice eval: ``coverage`` / ``slice_mean`` from
    ``fleet_slice_aggregate`` at that eval, ``full_mean`` the latest full-set
    fleet mean (``eval/val_mix`` across boxes) known at that eval (None before
    the first full step; repeats between full steps are the same point).

    ``mode == "slice"`` while coverage is 1: trigger = the complete slice
    points (``coverage == 1``; incomplete points are skipped, they neither
    count nor reset) rose ``rises`` times in a row AND the last full-set point
    is above the previous one. After ``fallback_after`` consecutive incomplete
    slice evals (a dead box, K uncovered residues) ``mode == "full"``: the
    full-set series alone decides, trigger = ``rises`` consecutive full-set
    rises. Never fires on an empty or single-point series.
    """
    complete: list[float] = []
    full: list[float] = []
    trailing_incomplete = 0
    for cov, s_mean, f_mean in points:
        cov = float(cov)
        if f_mean is not None and f_mean == f_mean and (not full or float(f_mean) != full[-1]):
            full.append(float(f_mean))
        if cov >= 1.0 and s_mean is not None and s_mean == s_mean:
            complete.append(float(s_mean))
            trailing_incomplete = 0
        else:
            trailing_incomplete += 1
    slice_rises = _trailing_rises(complete)
    full_rises = _trailing_rises(full)
    mode = "full" if trailing_incomplete >= int(fallback_after) else "slice"
    if mode == "slice":
        trigger = slice_rises >= int(rises) and full_rises >= 1
        reason = (f"slice series rose {slice_rises}x (need {rises}) and the full set "
                  f"{'rose' if full_rises >= 1 else 'did not rise'} at its last point")
    else:
        trigger = full_rises >= int(rises)
        reason = (f"coverage < 1 for {trailing_incomplete} consecutive slice evals: full-set series alone, "
                  f"rose {full_rises}x (need {rises})")
    return {"mode": mode, "trigger": bool(trigger), "slice_rises": int(slice_rises), "full_rises": int(full_rises),
            "incomplete_run": int(trailing_incomplete), "complete_points": len(complete), "full_points": len(full),
            "reason": reason}


# ---------------------------------------------------------------------------
# val_mix sidecar (ops/data/build_val_mix.py writes ``<out>.json``)
# ---------------------------------------------------------------------------

def parse_val_mix_sidecar(meta: Mapping[str, Any], *, n_windows: int | None = None) -> tuple[str, ...]:
    """Per-window member names from a ``val_mix:1`` sidecar document. With
    ``n_windows`` the sidecar must describe at least that many windows (the
    scored subset is a prefix of the file)."""
    schema = str(meta.get("schema", ""))
    if not schema.startswith("val_mix:"):
        raise ValueError(f"sidecar schema {schema!r} is not val_mix:*")
    windows = meta.get("windows")
    if not isinstance(windows, list):
        raise ValueError("sidecar has no 'windows' list")
    sources = []
    for i, entry in enumerate(windows):
        src = entry.get("source") if isinstance(entry, Mapping) else None
        if not src:
            raise ValueError(f"sidecar window {i} has no source")
        sources.append(str(src))
    declared = meta.get("n_windows")
    if declared is not None and int(declared) != len(sources):
        raise ValueError(f"sidecar n_windows={declared} but {len(sources)} provenance rows")
    if n_windows is not None and len(sources) < int(n_windows):
        raise ValueError(f"sidecar describes {len(sources)} windows, the set scores {n_windows}")
    return tuple(sources)


def load_val_mix_sidecar(source: str, *, n_windows: int | None = None, timeout: float = 20.0,
                         warn: Callable[[str], None] | None = None) -> tuple[str, ...] | None:
    """The sidecar next to ``source`` (``source + ".json"``, local or http(s)):
    per-window members, or None when there is none (a plain fixed-layout file).
    A present-but-invalid sidecar raises: a wrong provenance must not be
    reported as a breakdown."""
    path = str(source) + ".json"
    text: str | None = None
    if str(source).startswith(("http://", "https://")):
        import urllib.error
        import urllib.request

        try:
            with urllib.request.urlopen(urllib.request.Request(path), timeout=float(timeout)) as resp:
                text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if int(exc.code) == 404:
                return None
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if warn is not None:
                warn(f"val sidecar {path}: {exc!r} (no per-member breakdown)")
            return None
    else:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    return parse_val_mix_sidecar(json.loads(text), n_windows=n_windows)


# ---------------------------------------------------------------------------
# Cadence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LongValCadence:
    """When the long sets are scored. ``full_every`` 0 = on the trainer's eval
    steps (the historical behaviour); ``slice_every`` 0 = no slice steps. A set
    without ``slice=K`` never runs in slice mode."""

    full_every: int = 0
    slice_every: int = 0
    inherit_full: bool = True

    def __post_init__(self) -> None:
        if int(self.full_every) < 0 or int(self.slice_every) < 0:
            raise ValueError("MESH_EVAL_VAL_LONG_{FULL,SLICE}_EVERY must be >= 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LongValCadence":
        env = os.environ if env is None else env

        def _int(key: str) -> int:
            raw = str(env.get(key, "") or "").strip()
            if not raw:
                return 0
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{key}={raw!r} is not an integer") from exc

        full = _int("MESH_EVAL_VAL_LONG_FULL_EVERY")
        return cls(full_every=full,
                   slice_every=_int("MESH_EVAL_VAL_LONG_SLICE_EVERY"),
                   inherit_full=full > 0 or not str(env.get("MESH_EVAL_VAL_LONG_FULL_EVERY", "")).strip())

    def full_due(self, step: int, *, eval_due: bool, final: bool = False) -> bool:
        if int(self.full_every) <= 0:
            return self.inherit_full and bool(eval_due)
        return bool(final) or (int(step) > 0 and int(step) % int(self.full_every) == 0)

    def slice_due(self, step: int) -> bool:
        return int(self.slice_every) > 0 and int(step) > 0 and int(step) % int(self.slice_every) == 0

    def modes(self, step: int, specs: Sequence[LongValSpec], *, eval_due: bool,
              final: bool = False) -> dict[str, str]:
        """{set name: "full" | "slice"} for the sets due at ``step``; a full
        scoring subsumes a slice scoring on the same step (the slice rows are
        emitted from the full forwards)."""
        out: dict[str, str] = {}
        full = self.full_due(step, eval_due=eval_due, final=final)
        sl = self.slice_due(step)
        for spec in specs:
            if full:
                out[spec.name] = "full"
            elif sl and spec.sliced:
                out[spec.name] = "slice"
        return out


def validate_slice_cadence(specs: Sequence[LongValSpec], cadence: LongValCadence) -> list[str]:
    """Launch-time consistency of the sealed slicing spec (docs/ops/VAL_MIX.md
    section 2): the warnings to print loudly. A slice cadence with no
    ``slice=K`` set (or the reverse) is a half-armed slicing that would run
    for the whole generation without a fleet-aggregate series."""
    warnings: list[str] = []
    sliced = [s.name for s in specs if s.sliced]
    slice_every = int(cadence.slice_every)
    full_every = int(cadence.full_every)
    if slice_every > 0 and not sliced:
        warnings.append(
            f"MESH_EVAL_VAL_LONG_SLICE_EVERY={slice_every} but no MESH_EVAL_VAL_LONG set declares slice=K "
            "(no per-box slice will ever run; add :slice=<K> to the val_mix spec or set the cadence to 0)")
    if sliced and slice_every <= 0:
        warnings.append(
            f"set(s) {sliced} declare slice=K but MESH_EVAL_VAL_LONG_SLICE_EVERY is 0 "
            "(slice mode never runs; the fleet aggregate has no series): set MESH_EVAL_VAL_LONG_SLICE_EVERY=128")
    if sliced and slice_every > 0 and full_every > 0 and full_every % slice_every != 0:
        warnings.append(
            f"MESH_EVAL_VAL_LONG_FULL_EVERY={full_every} is not a multiple of MESH_EVAL_VAL_LONG_SLICE_EVERY={slice_every} "
            "(full steps do not land on slice steps; the slice series gets extra, misaligned points)")
    return warnings


# ---------------------------------------------------------------------------
# Trainer-side set object
# ---------------------------------------------------------------------------

@dataclass
class LongValSet:
    """A resolved extra window set: spec + open dataset + batch count (+ the
    sidecar members and this box's slice index)."""

    spec: LongValSpec
    dataset: Any
    batches: int
    sources: tuple[str, ...] | None = None
    slice_index: int = 0
    _plans: dict[tuple[str, int], list[WindowBatch]] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def seq_len(self) -> int:
        return int(self.spec.seq_len)

    @property
    def slice_k(self) -> int:
        return int(self.spec.slice_k)

    def n_windows(self, batch_size: int) -> int:
        """The scored subset: the first ``batches x batch_size`` windows."""
        return int(self.batches) * max(1, int(batch_size))

    def set_slice_index(self, index: int) -> bool:
        """Move this box to slice ``index`` (``resolve_slice_index`` before an
        eval: the live rank changes when a box leaves or joins). Cached plans
        depend on it and are dropped; returns whether anything changed."""
        index = int(index)
        if index == int(self.slice_index):
            return False
        self.slice_index = index
        self._plans.clear()
        return True

    def plan(self, mode: str, *, batch_size: int) -> list[WindowBatch]:
        """The forwards of ``mode`` for this box (cached; deterministic)."""
        key = (str(mode), int(batch_size))
        if key not in self._plans:
            n = self.n_windows(batch_size)
            windows = scored_windows(n, mode, slice_k=self.slice_k, slice_index=self.slice_index)
            sources = None if self.sources is None else self.sources[:n]
            self._plans[key] = plan_window_batches(windows, batch_size=batch_size, sources=sources,
                                                   slice_k=self.slice_k, slice_index=self.slice_index)
        return self._plans[key]

    def summarize(self, mode: str, batches: Sequence[WindowBatch], losses: Sequence[float], *,
                  suffix: str = "real") -> dict[str, float]:
        return summarize_window_losses(self.name, batches, losses, mode=mode, slice_k=self.slice_k,
                                       slice_index=self.slice_index, suffix=suffix)

    def batch(self, batch_index: int, *, batch_size: int, packed_config=None):
        """``(inputs, targets, cu_seqlens, max_seqlen)`` CPU tensors for batch
        ``batch_index``; ``cu_seqlens`` is None unless the set is packed and a
        ``PackedDocsConfig`` is given (targets then carry the pad mask)."""
        rows = fixed_window_rows(self.dataset, batch_index, batch_size=batch_size, seq_len=self.seq_len)
        return self._tensors(rows, packed_config=packed_config)

    def window_batch(self, wb: WindowBatch, *, packed_config=None):
        """``(inputs, targets, cu_seqlens, max_seqlen, ignore_index)`` for a
        planned batch; pad rows have every target set to the ignore index and
        ``ignore_index`` is None when nothing is masked (the historical
        unmasked loss call)."""
        rows = window_rows(self.dataset, wb.rows, seq_len=self.seq_len)
        inputs, targets, cu, max_len = self._tensors(rows, packed_config=packed_config)
        ignore: int | None = None
        if self.spec.packed and packed_config is not None:
            ignore = int(packed_config.ignore_index)
        if wb.pad > 0:
            ignore = IGNORE_INDEX if ignore is None else ignore
            targets = targets.clone()
            targets[wb.n_real:] = int(ignore)
        return inputs, targets, cu, max_len, ignore

    def _tensors(self, rows: np.ndarray, *, packed_config=None):
        if self.spec.packed and packed_config is not None:
            from mesh.data.packed_docs import pack_rows

            pb = pack_rows([rows[b] for b in range(rows.shape[0])], packed_config)
            return pb.inputs, pb.targets, pb.cu_seqlens, int(pb.max_seqlen)
        arr = torch.from_numpy(rows)
        return arr[:, :-1], arr[:, 1:], None, None

    @classmethod
    def build(cls, specs: Sequence[LongValSpec], *, local_cls, stream_cls, batch_size: int,
              default_batches: int, slice_index: int | None = None, sidecars: bool = True,
              warn: Callable[[str], None] | None = None) -> list["LongValSet"]:
        """Open every set. ``slice_index`` None = ``slice_index_from_env()``;
        ``sidecars`` False skips the ``.json`` lookup (tests without I/O)."""
        idx = slice_index_from_env() if slice_index is None else int(slice_index)
        sets: list[LongValSet] = []
        for spec in specs:
            dataset = open_val_dataset(spec, local_cls=local_cls, stream_cls=stream_cls)
            batches = resolve_batches(spec, n_tokens=int(dataset.n_tokens), batch_size=batch_size,
                                      default_batches=default_batches)
            n = batches * max(1, int(batch_size))
            sources = load_val_mix_sidecar(spec.source, n_windows=n, warn=warn) if sidecars else None
            sets.append(cls(spec=replace(spec, batches=batches), dataset=dataset, batches=batches,
                            sources=sources, slice_index=idx))
        return sets
