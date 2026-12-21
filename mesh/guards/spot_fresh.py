"""Where the learner side of an audit window (`mesh/guards/spot_window.py`) takes the FRESH private state from.

The reset of an audit window puts back "the state a freshly joined learner has": every model tensor outside
the trunk, the trunk optimizer's state, the adapter optimizer's, the expert assignment counters. That state
is PUBLIC: it is the genesis export restored, and the genesis export's checkpoint manifest names every one
of its tensors by the SHA-256 of its chunks (`mesh/backends/spark_gb10/checkpoint.py`, `_tree`: the ids the
learner's own restore compares its resident state with). Two forms of the source:

  MemoryFresh   the form before this module, unchanged and still the default: `spot_stack.fresh_private`
                copied from a learner that has not stepped, put back by `spot_stack.load_private`. It holds
                a second copy of all of it for the life of the process, and a learner whose hook is attached
                after it stepped (a restart from a local checkpoint) cannot have it.

  DiskFresh     a PLAN (the chunk ids of every tensor of the fresh state: sub-trees of the genesis manifest)
                and a directory of chunk files named by their id. A reset reads the plan's tensors one at a
                time from the directory, checks every chunk it reads against its id, and copies it into the
                live model / optimizers through the calls `load_private` makes (`model.load_state_dict`,
                the optimizers' own `load_state_dict`). Nothing of the fresh state is held in memory
                between resets; the plan itself is a few hundred kilobytes of ids.

How the directory is filled (`open_disk`), in this order:
  1. it already holds a plan that fits the learner (and, when the genesis export is given, IS the export's):
     used as it is (the normal case of a restart: the first life of the learner wrote it);
  2. the learner has not stepped: the plan is computed from the LIVE state with the checkpoint's own chunk
     function and the chunks are written as they are hashed (no network; no second copy in memory). When
     the genesis export is given the plan must equal the one read from its manifest;
  3. the learner has stepped and the genesis export is given: the plan is read from its manifest and the
     chunks are fetched through the export's own verified reader (the rank channel in a real process), once;
  4. otherwise there is no source: the learner cannot reset (`trunk_AUDIT_UNAVAILABLE`), as before.
Whatever the path, every chunk the plan names is read back and checked against its id before the source is
handed out.

Failing closed. Immediately before every reset the directory is checked again (every distinct chunk has
its id). If it does not, NOTHING is reset, the source is dropped for the rest of the process, the learner
logs `trunk_AUDIT_UNAVAILABLE` and never marks an offer again (an owed audit without a marker is a mismatch
by rule: `spot_audit`). A chunk that changes between that check and its read raises inside the reset (the
read checks it again): the window is never opened, so no marker is signed over a state that was not reset.

Selection. Nothing here is read from the environment. The learner process says once, before its trunk
adapter is attached, where the directory is (`select`); without that call the memory form is used exactly
as before. The audit rule itself is selected by the run's sealed keys alone (`attach_native_audit`).

Not done here: the validator's replay stack keeps its own in-memory copy (`RunStack._genesis_private`); an
export sealed with `model.join_transport` that OMITS derived chunks cannot be fetched by path 3 (paths 1
and 2 do not depend on the transport); the MLX learner has no audit reset at all.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

FORMAT = "spot-fresh-v1"
ROOT_NAME = "ROOT"
_HEX = frozenset("0123456789abcdef")


class FreshUnavailable(Exception):
    """There is no usable source of the fresh state (the reason is the message)."""


# ----------------------------------------------------------------------------------------------------
# selection (process wide; set by the learner process before the trunk adapter is attached)
# ----------------------------------------------------------------------------------------------------

_SELECTED: dict = {}


def select(directory: str | os.PathLike, *, genesis: Any = None) -> None:
    """Use the on-disk source in this process. `directory`: where the plan and the chunks live (the
    learner's own volume; kept across restarts). `genesis`: the genesis export's checkpoint bundle
    (`AcceptedSpark.checkpoint` BEFORE a local checkpoint replaces it): when given, the plan must be the
    one its manifest names and missing chunks are fetched through it."""
    _SELECTED.clear()
    _SELECTED.update(directory=Path(directory), genesis=genesis)


def deselect() -> None:
    _SELECTED.clear()


def selected() -> dict | None:
    return dict(_SELECTED) if _SELECTED else None


# ----------------------------------------------------------------------------------------------------
# the memory form (the behaviour before this module)
# ----------------------------------------------------------------------------------------------------

def _tensor_bytes(value: Any) -> int:
    import torch

    if torch.is_tensor(value):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return sum(_tensor_bytes(v) for v in value)
    return 0


class MemoryFresh:
    kind = "memory"

    def __init__(self, bindings: Any, trunk_params: Mapping[str, Any], trunk_optimizer: Any) -> None:
        from mesh.guards.spot_stack import fresh_private

        self.state = fresh_private(bindings, trunk_params, trunk_optimizer)

    def __getitem__(self, key: str) -> Any:
        return self.state[key]

    def load(self, bindings: Any, trunk_optimizer: Any, *, model: bool = True) -> None:
        from mesh.guards.spot_stack import load_private

        load_private(bindings, trunk_optimizer, self.state, model=model)

    def unavailable(self) -> str | None:
        return None

    def report(self) -> dict:
        parts = {k: _tensor_bytes(self.state.get(k)) for k in ("model", "trunk_optimizer", "adapter_optimizer")}
        parts["counts"] = _tensor_bytes([list(c) for c in self.state.get("counts", ())])
        return {"kind": self.kind, "held_bytes": int(sum(parts.values())), "parts": parts,
                # `load_private` clones every model tensor at once, then deep-copies one optimizer state, then the other:
                # each temporary is dropped before the next is made
                "reset_transient_bytes": int(max(parts["model"], parts["trunk_optimizer"], parts["adapter_optimizer"]))}


# ----------------------------------------------------------------------------------------------------
# the plan: the chunk ids of the fresh state
# ----------------------------------------------------------------------------------------------------

def _ref_key() -> str:
    from mesh.runtime.fleet_formats.torch_checkpoint import REF

    return REF


def _is_ref(value: Any) -> bool:
    return type(value) is dict and set(value) == {_ref_key()}


def _refs(value: Any):
    """Every tensor reference of a tree, in order."""
    if _is_ref(value):
        yield value[_ref_key()]
    elif isinstance(value, dict):
        for v in value.values():
            yield from _refs(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _refs(v)


def _ref_bytes(ref: tuple) -> int:
    import math

    from mesh.runtime.fleet_formats import tensors as F

    dtype, shape, _chunks = ref
    return int(math.prod(shape)) * int(F.ITEMSIZE[dtype])


def _tree_bytes(value: Any) -> int:
    return sum(_ref_bytes(r) for r in _refs(value))


def _dtype_name(t: Any) -> str:
    return str(t.dtype).removeprefix("torch.")


def _non_trunk(bindings: Any, trunk_params: Mapping[str, Any]) -> tuple[dict, list[str]]:
    trunk_ids = {id(p) for p in trunk_params.values()}
    sd = bindings.model.state_dict(keep_vars=True)
    return sd, [k for k, v in sd.items() if id(v) not in trunk_ids]


def _doc(run_id: str, shape_id: str, model: dict, trunk: Any, adapter: Any, counts: list, experts: list) -> dict:
    return {"format": FORMAT, "run_id": str(run_id), "shape_id": str(shape_id), "model": model, "trunk_optimizer": trunk,
            "adapter_optimizer": adapter, "counts": [tuple(c) for c in counts], "experts": [tuple(int(x) for x in row) for row in experts]}


def plan_from_live(bindings: Any, trunk_params: Mapping[str, Any], trunk_optimizer: Any, put: Any, *, run_id: str, shape_id: str) -> dict:
    """The plan of a learner that has NOT stepped, from its live state: what `spot_stack.fresh_private`
    copies, hashed chunk by chunk with the checkpoint's own function (`put(digest, raw)` gets every chunk).
    The adapter optimizer is read through the checkpoint's deferred export when the learner has one (it
    hands over one tensor at a time instead of a CPU copy of every moment at once)."""
    import torch

    from mesh.backends.spark_gb10.checkpoint import _tree
    from mesh.guards.spot_stack import _adapter_optimizer, _runtimes, expert_versions

    sd, keys = _non_trunk(bindings, trunk_params)
    model = {k: _tree(sd[k], put) for k in keys}
    trunk = _tree(trunk_optimizer.state_dict(), put)
    ad = _adapter_optimizer(bindings)
    adapter = None
    if ad is not None:
        holder = (getattr(bindings, "state_objects", None) or {}).get("optimizer")
        deferred = getattr(holder, "checkpoint_state", None)
        state = deferred() if (getattr(holder, "source", None) is ad and callable(deferred)) else ad.state_dict()
        adapter = _tree(state, put)
    counts = []
    for r in _runtimes(bindings):
        if int(torch.count_nonzero(r.step_assignment_counts)) != 0:
            raise FreshUnavailable("the step assignment counters of the learner are not zero")
        counts.append((_tree(r.assignment_counts, put), _tree(r.total_assignment_counts, put)))
    return _doc(run_id, shape_id, model, trunk, adapter, counts, expert_versions(bindings))


def _genesis_objects(bindings: Any, trunk_optimizer: Any) -> None:
    """The checkpoint objects of the manifest are the objects the reset writes: otherwise the manifest's
    sub-trees would not be the fresh state of THIS learner's model and optimizers."""
    from mesh.guards.spot_stack import _adapter_optimizer, _runtimes

    objects = getattr(bindings, "state_objects", None)
    if not isinstance(objects, Mapping):
        raise FreshUnavailable("the learner has no checkpoint objects to read the genesis manifest by")
    if objects.get("model") is not bindings.model:
        raise FreshUnavailable("the checkpoint object `model` is not the learner's model")
    if getattr(objects.get("trunk_optimizer"), "optimizer", None) is not trunk_optimizer:
        raise FreshUnavailable("the checkpoint object `trunk_optimizer` is not the learner's trunk optimizer")
    ad = _adapter_optimizer(bindings)
    if ad is not None and getattr(objects.get("optimizer"), "source", None) is not ad:
        raise FreshUnavailable("the checkpoint object `optimizer` is not the learner's adapter optimizer")
    for i, rt in enumerate(_runtimes(bindings)):
        if getattr(objects.get(f"runtime_{i}"), "source", None) is not rt:
            raise FreshUnavailable(f"the checkpoint object `runtime_{i}` is not the learner's layer runtime")


def plan_from_manifest(state: Mapping[str, Any], bindings: Any, trunk_params: Mapping[str, Any], trunk_optimizer: Any, get: Any, *,
                       run_id: str, shape_id: str) -> dict:
    """The plan as the GENESIS export's checkpoint manifest names it (`state` = the manifest's `state`):
    public ids only. `get(digest)` reads one verified chunk (only the expert version vectors are read)."""
    from mesh.backends.spark_gb10.checkpoint import _decode
    from mesh.guards.spot_stack import _adapter_optimizer, _runtimes

    _genesis_objects(bindings, trunk_optimizer)
    _sd, keys = _non_trunk(bindings, trunk_params)
    rows = state["model"]
    missing = [k for k in keys if k not in rows]
    if missing:
        raise FreshUnavailable(f"the genesis manifest names no tensor {missing[0]!r}")
    model = {k: rows[k] for k in keys}
    adapter = state["optimizer"] if _adapter_optimizer(bindings) is not None else None
    counts, experts = [], []
    reader = _Getter(get)
    for i, rt in enumerate(_runtimes(bindings)):
        row = state[f"runtime_{i}"]
        counts.append((row["assignment_counts"], row["total_assignment_counts"]))
        base, scale = _decode(row["base_versions"], reader), _decode(row["scale_versions"], reader)
        for e in range(int(base.numel())):
            experts.append((int(rt.layer_ordinal), int(e), int(base[e]), int(scale[e])))
    return _doc(run_id, shape_id, model, state["trunk_optimizer"], adapter, counts, experts)


class _Getter:
    def __init__(self, get: Any) -> None:
        self.get = get


def _fits(plan: Any, bindings: Any, trunk_params: Mapping[str, Any], *, run_id: str, shape_id: str) -> str | None:
    """Why a plan read from disk is not this learner's (None: it fits): its run, its shape, the names,
    types and shapes of the model tensors outside the trunk, the counters of every layer."""
    from mesh.guards.spot_stack import _adapter_optimizer, _runtimes

    try:
        if not isinstance(plan, dict) or set(plan) != {"format", "run_id", "shape_id", "model", "trunk_optimizer", "adapter_optimizer", "counts", "experts"}:
            return "the plan on disk is not of this format"
        if plan["format"] != FORMAT or plan["run_id"] != str(run_id) or plan["shape_id"] != str(shape_id):
            return "the plan on disk is of another run or shape"
        sd, keys = _non_trunk(bindings, trunk_params)
        if len(plan["model"]) != len(keys) or set(plan["model"]) != set(keys):     # (a plan read back is in the canonical order of its encoding)
            return "the plan on disk names other model tensors"
        for k in keys:
            if not _is_ref(plan["model"][k]) or tuple(plan["model"][k][_ref_key()][:2]) != (_dtype_name(sd[k]), tuple(sd[k].shape)):
                return f"the plan on disk has another type or shape for {k}"
        rts = _runtimes(bindings)
        if len(plan["counts"]) != len(rts):
            return "the plan on disk has another number of layers"
        for rt, pair in zip(rts, plan["counts"]):
            for ref, live in zip(pair, (rt.assignment_counts, rt.total_assignment_counts)):
                if not _is_ref(ref) or tuple(ref[_ref_key()][:2]) != (_dtype_name(live), tuple(live.shape)):
                    return "the plan on disk has other assignment counters"
        if (plan["adapter_optimizer"] is None) != (_adapter_optimizer(bindings) is None):
            return "the plan on disk and the learner disagree about an adapter optimizer"
        for ref in _refs(plan):
            dtype, shape, chunks = ref
            if not (type(chunks) is tuple and all(type(d) is str and len(d) == 64 and set(d) <= _HEX for d in chunks)):
                return "the plan on disk names a chunk that is not a content id"
    except Exception as exc:  # noqa: BLE001 - a plan that cannot be read is not this learner's
        return f"the plan on disk cannot be read: {type(exc).__name__}"
    return None


# ----------------------------------------------------------------------------------------------------
# the directory
# ----------------------------------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _write_atomic(path: Path, raw: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class _Store:
    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.written = 0
        self.written_bytes = 0

    def put(self, digest: str, raw: Any, *, force: bool = False) -> None:
        path = self.dir / digest
        if not force and path.is_file() and path.stat().st_size == len(raw):
            return                      # (its content is checked when the source is opened)
        _write_atomic(path, bytes(raw))
        self.written += 1
        self.written_bytes += len(raw)

    def read_plan(self) -> dict | None:
        from mesh.runtime.fleet_formats import tensors as F

        try:
            root = (self.dir / ROOT_NAME).read_text(encoding="ascii").strip()
            if len(root) != 64 or not set(root) <= _HEX:
                return None
            raw = (self.dir / f"{root}.plan").read_bytes()
            if hashlib.sha256(raw).hexdigest() != root:
                return None
            plan = F.unpack(raw)
            return plan if isinstance(plan, dict) else None
        except Exception:  # noqa: BLE001 - no plan, or one that does not have its id: there is none
            return None

    def write_plan(self, plan: dict) -> str:
        from mesh.runtime.fleet_formats import tensors as F

        raw = F.pack(plan)
        root = hashlib.sha256(raw).hexdigest()
        _write_atomic(self.dir / f"{root}.plan", raw)
        _write_atomic(self.dir / ROOT_NAME, root.encode("ascii"))
        return root

    def root(self) -> str | None:
        try:
            root = (self.dir / ROOT_NAME).read_text(encoding="ascii").strip()
        except OSError:
            return None
        return root if len(root) == 64 and set(root) <= _HEX else None

    def sweep(self, old_plan: dict | None, old_root: str | None, plan: dict, root: str) -> int:
        """Remove what the plan this directory held BEFORE left behind: the chunk files that plan named and
        the new one does not, and its plan file. Nothing else is ever removed: a file this module did not
        name by a plan it read from this directory is not its own."""
        if not isinstance(old_plan, dict) or old_root is None or old_root == root:
            return 0
        try:
            old = {d for _t, _s, chunks in _refs(old_plan) for d in chunks if type(d) is str and len(d) == 64 and set(d) <= _HEX}
        except Exception:  # noqa: BLE001 - an old plan that cannot be walked names nothing
            return 0
        keep = {d for _t, _s, chunks in _refs(plan) for d in chunks}
        removed = 0
        for name in sorted(old - keep) + [f"{old_root}.plan"]:
            try:
                os.unlink(self.dir / name)
                removed += 1
            except OSError:
                pass
        return removed


class DiskFresh:
    """The fresh private state as a plan of chunk ids and a directory of chunks (module docstring)."""

    kind = "disk"

    def __init__(self, directory: Path, plan: dict, *, origin: str) -> None:
        self.dir = Path(directory)
        self.plan = plan
        self.origin = origin                      # "disk" | "live" | "genesis": which path of `open_disk` filled the directory
        self.digests = tuple(dict.fromkeys(d for _t, _s, chunks in _refs(plan) for d in chunks))
        self.parts = {k: _tree_bytes(plan[k]) for k in ("model", "trunk_optimizer", "adapter_optimizer", "counts")}
        self.stats = {"resets": 0, "chunks_read": 0, "bytes_read": 0, "checks": 0, "last_reset": {}}
        self._acct: dict | None = None

    def __getitem__(self, key: str) -> Any:
        if key == "experts":
            return [tuple(row) for row in self.plan["experts"]]
        raise KeyError(key)

    # ---- chunks ---------------------------------------------------------------------------------------
    def get(self, digest: str) -> bytes:
        """One chunk, checked against its id (the reader `checkpoint._decode` asks)."""
        if not (type(digest) is str and len(digest) == 64 and set(digest) <= _HEX):
            raise FreshUnavailable("not a content id")
        try:
            raw = (self.dir / digest).read_bytes()
        except OSError as exc:
            raise FreshUnavailable(f"chunk {digest[:16]} of the fresh state cannot be read: {type(exc).__name__}") from None
        if hashlib.sha256(raw).hexdigest() != digest:
            raise FreshUnavailable(f"chunk {digest[:16]} of the fresh state does not have its content id")
        self.stats["chunks_read"] += 1
        self.stats["bytes_read"] += len(raw)
        if self._acct is not None:
            self._acct["chunks_read"] += 1
            self._acct["bytes_read"] += len(raw)
        return raw

    def unavailable(self, *, fetch: Any = None) -> str | None:
        """None when every distinct chunk of the plan is in the directory with its id; else the reason.
        `fetch(digest)` (a verified reader of the genesis export) repairs a chunk that is missing or wrong."""
        self.stats["checks"] += 1
        for digest in self.digests:
            path = self.dir / digest
            try:
                ok = path.is_file() and _sha256_file(path) == digest
            except OSError:
                ok = False
            if ok:
                continue
            if fetch is None:
                return f"chunk {digest[:16]} of the fresh state on disk does not have its content id"
            try:
                raw = fetch(digest)
            except Exception as exc:  # noqa: BLE001 - whatever the export's reader refuses with, there is no chunk
                return f"chunk {digest[:16]} of the fresh state could not be fetched from the genesis export: {type(exc).__name__}"
            if hashlib.sha256(raw).hexdigest() != digest:
                return f"chunk {digest[:16]} fetched from the genesis export does not have its content id"
            _write_atomic(path, bytes(raw))
            self.stats["fetched"] = int(self.stats.get("fetched", 0)) + 1
            self.stats["fetched_bytes"] = int(self.stats.get("fetched_bytes", 0)) + len(raw)
        return None

    # ---- the reset ------------------------------------------------------------------------------------
    def load(self, bindings: Any, trunk_optimizer: Any, *, model: bool = True) -> None:
        """What `spot_stack.load_private` does with the memory copy, in its order and through its calls,
        reading one tensor at a time from the directory. `model=False`: the trunk optimizer only (a
        learner whose expert versions moved keeps its expert tensors, as there)."""
        import torch

        from mesh.backends.spark_gb10.checkpoint import _decode, lazy_decode
        from mesh.guards.spot_stack import _adapter_optimizer, _runtimes

        plan = self.plan
        acct = self._acct = {"chunks_read": 0, "bytes_read": 0, "tensors": 0, "largest_tensor_bytes": 0}
        try:
            if model:
                for key, ref in plan["model"].items():
                    tensor = _decode(ref, self)
                    acct["tensors"] += 1
                    acct["largest_tensor_bytes"] = max(acct["largest_tensor_bytes"], _tensor_bytes(tensor))
                    bindings.model.load_state_dict({key: tensor}, strict=False)
                    del tensor
            # The trunk optimizer of a learner that has not stepped holds no tensor (its moments are made at
            # the first step); whatever the plan names for it is materialized whole, as `load_private` does.
            trunk_optimizer.load_state_dict(_decode(plan["trunk_optimizer"], self))
            ad = _adapter_optimizer(bindings)
            if ad is not None and plan.get("adapter_optimizer") is not None and model:
                # the view the checkpoint restore itself loads this object through: a tensor is read when the
                # optimizer's loader reaches it, and is not kept
                ad.load_state_dict(lazy_decode(plan["adapter_optimizer"], self))
            if model:
                with torch.no_grad():
                    for r, (a, b) in zip(_runtimes(bindings), plan["counts"]):
                        r.assignment_counts.copy_(_decode(a, self))
                        r.total_assignment_counts.copy_(_decode(b, self))
                        r.step_assignment_counts.zero_()
        finally:
            self._acct = None
            self.stats["last_reset"] = dict(acct, model=bool(model))
        window = getattr(bindings, "state_objects", {}).get("gradient_window")
        if window is not None and getattr(window, "microsteps", 0):
            raise RuntimeError("the private state is loaded at an optimizer boundary only")
        bindings.zero_grad()
        bindings.refresh_execution()
        self.stats["resets"] += 1

    # ---- sizes ----------------------------------------------------------------------------------------
    def reset_transient_bytes(self) -> int:
        """An upper bound, from the plan, of the decoded tensors alive at once during a reset: the largest
        model tensor; the trunk optimizer's tensors (materialized whole); for the adapter optimizer two
        consecutive leaf containers (the loader unpacks the next (first, second) moment pair while the
        previous one is still bound). Beside it: one chunk being read and decoded (three copies of at most
        8 MiB)."""
        from mesh.runtime.fleet_formats.torch_checkpoint import CHUNK

        plan = self.plan
        model = max((_ref_bytes(r) for r in _refs(plan["model"])), default=0)
        leaves: list[int] = []

        def walk(v: Any) -> None:
            if _is_ref(v):
                leaves.append(_ref_bytes(v[_ref_key()]))
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, (list, tuple)):
                if any(_is_ref(x) for x in v):
                    leaves.append(sum(_ref_bytes(x[_ref_key()]) for x in v if _is_ref(x)))
                    for x in v:
                        if not _is_ref(x):
                            walk(x)
                else:
                    for x in v:
                        walk(x)

        walk(plan["adapter_optimizer"])
        adapter = max((leaves[i] + (leaves[i + 1] if i + 1 < len(leaves) else 0) for i in range(len(leaves))), default=0)
        return int(max(model, self.parts["trunk_optimizer"], adapter, self.parts["counts"]) + 3 * CHUNK)

    def disk_bytes(self) -> int:
        total = 0
        for digest in self.digests:
            try:
                total += (self.dir / digest).stat().st_size
            except OSError:
                pass
        return total

    def report(self) -> dict:
        return {"kind": self.kind, "origin": self.origin, "held_bytes": 0, "parts": dict(self.parts), "fresh_state_bytes": int(sum(self.parts.values())),
                "distinct_chunks": len(self.digests), "chunk_references": sum(len(c) for _t, _s, c in _refs(self.plan)),
                "disk_bytes": self.disk_bytes(), "reset_transient_bytes": self.reset_transient_bytes(), "stats": dict(self.stats)}


def open_disk(directory: str | os.PathLike, bindings: Any, trunk_params: Mapping[str, Any], trunk_optimizer: Any, *, run_id: str,
              shape_id: str, steps: int, genesis: Any = None) -> DiskFresh:
    """The on-disk source for one learner (module docstring: the four paths). Raises `FreshUnavailable`."""
    from mesh.runtime.fleet_formats import tensors as F

    store = _Store(Path(directory))
    want = fetch = None
    if genesis is not None:
        fetch = genesis.get
        state = F.unpack(genesis.manifest)["state"]
        want = plan_from_manifest(state, bindings, trunk_params, trunk_optimizer, fetch, run_id=run_id, shape_id=shape_id)
    plan = store.read_plan()
    old_plan, old_root = plan, (store.root() if plan is not None else None)
    origin = "disk"
    if plan is not None and _fits(plan, bindings, trunk_params, run_id=run_id, shape_id=shape_id) is not None:
        plan = None
    if plan is not None and want is not None and F.pack(plan) != F.pack(want):
        plan = None                              # a plan that is not the genesis export's is not used
    if plan is not None and fetch is None and int(steps) == 0 and DiskFresh(store.dir, plan, origin="disk").unavailable() is not None:
        plan = None                              # a damaged directory of a learner that has not stepped: written again below
    if plan is None:
        if int(steps) == 0:
            origin = "live"
            done: set[str] = set()

            def put(digest: str, raw: Any) -> None:      # every distinct chunk written once, over whatever was there
                if digest not in done:
                    store.put(digest, raw, force=True)
                    done.add(digest)

            plan = plan_from_live(bindings, trunk_params, trunk_optimizer, put, run_id=run_id, shape_id=shape_id)
            if want is not None and F.pack(plan) != F.pack(want):
                raise FreshUnavailable("the state of this learner before its first step is not the genesis export's")
        elif want is not None:
            origin = "genesis"
            plan = want
        else:
            raise FreshUnavailable("no fresh state on disk for a learner that already stepped, and no genesis export to read it from")
        why = _fits(plan, bindings, trunk_params, run_id=run_id, shape_id=shape_id)
        if why is not None:
            raise FreshUnavailable(why.replace("on disk", "of the genesis export" if origin == "genesis" else "of the live state"))
        root = store.write_plan(plan)
        store.sweep(old_plan, old_root, plan, root)
    source = DiskFresh(store.dir, plan, origin=origin)
    why = source.unavailable(fetch=fetch)
    if why is not None:
        raise FreshUnavailable(why)
    source.stats["written_chunks"], source.stats["written_bytes"] = store.written, store.written_bytes
    return source


# ----------------------------------------------------------------------------------------------------
# the audit hook's side (`AuditWindows.__init__`)
# ----------------------------------------------------------------------------------------------------

def _say_unavailable(aw: Any, why: str, steps: int) -> None:
    from mesh.runtime.trunk_syncer.learner import _log_event

    _log_event("trunk_AUDIT_UNAVAILABLE", {"node": aw.learner.node_id, "why": why, "steps": int(steps)})


def source_for(aw: Any, steps: int) -> Any:
    """The fresh source of one `AuditWindows` (called where it used to copy `fresh_private`). Nothing
    selected: the memory copy of a learner that has not stepped, None (and the same log line as before) for
    one that has. A directory selected: the on-disk source, and `begin` checks it before every reset."""
    adapter = aw.adapter
    sel = selected()
    if sel is None:
        if int(steps) == 0:
            return MemoryFresh(adapter._bindings, adapter.params, adapter._trunk_optimizer)
        _say_unavailable(aw, "attached to a learner that already stepped", steps)
        return None
    shape_id = str(getattr(getattr(getattr(adapter, "_native", None), "context", None), "shape_id", "") or "")
    try:
        source = open_disk(sel["directory"], adapter._bindings, adapter.params, adapter._trunk_optimizer, run_id=aw.run_id, shape_id=shape_id,
                           steps=int(steps), genesis=sel.get("genesis"))
    except Exception as exc:  # noqa: BLE001 - without a source the learner runs and cannot reset; its start is never broken here
        why = str(exc) if isinstance(exc, FreshUnavailable) else f"{type(exc).__name__}: {str(exc)[:160]}"
        if int(steps) == 0:
            from mesh.runtime.trunk_syncer.learner import _log_event

            _log_event("trunk_AUDIT_FRESH_IN_MEMORY", {"node": aw.learner.node_id, "why": why, "directory": str(sel["directory"])})
            return MemoryFresh(adapter._bindings, adapter.params, adapter._trunk_optimizer)
        _say_unavailable(aw, f"attached to a learner that already stepped; the fresh state on disk: {why}", steps)
        return None
    from mesh.runtime.trunk_syncer.learner import _log_event

    rep = source.report()
    _log_event("trunk_AUDIT_FRESH_ON_DISK", {"node": aw.learner.node_id, "directory": str(source.dir), "origin": source.origin, "steps": int(steps),
                                             "fresh_state_bytes": rep["fresh_state_bytes"], "disk_bytes": rep["disk_bytes"],
                                             "distinct_chunks": rep["distinct_chunks"], "reset_transient_bytes": rep["reset_transient_bytes"]})
    _check_before_every_reset(aw, source)
    return source


def _check_before_every_reset(aw: Any, source: DiskFresh) -> None:
    """Wrap the instance's `begin`: the directory is checked BEFORE anything of the learner is reset. A
    directory that does not have its content ids: no reset, no window, and no marker from then on."""
    begin = aw.begin

    def checked_begin(fragment_id: int, version: int, step: int) -> bool:
        if aw.fresh is source:
            why = source.unavailable()
            if why is not None:
                aw.fresh = None
                aw.stats["unmarkable"] += 1
                aw.stats["fresh_refused"] = why
                _say_unavailable(aw, why, int(step))
                return False
        return begin(fragment_id, version, step)

    aw.begin = checked_begin


__all__ = ("DiskFresh", "FreshUnavailable", "MemoryFresh", "deselect", "open_disk", "plan_from_live", "plan_from_manifest", "select", "selected",
           "source_for")
