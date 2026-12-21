"""The learner's commitment to its local state at the start of a window (`Envelope.state_root`).

Why. A learner's offer is a function of state no record holds: its optimizer state, its adapters and
buffers, its residual, the other fragments as it holds them, and which batches made the window (measured:
`an unpublished measurement`). A trusted replay from that state is bit for bit equal on one backend;
without it a replay proves little. A learner that is asked for its state AFTER it knows it was drawn could
make one up that explains a cheated offer. So the learner names the state first: 32 bytes inside the offer
it signs (sealed `update_guards.spot_state_commitment`). The commitment proves nothing by itself; it is what
a later audit ("hand over the state you committed to") is checked against.

What is committed. A list of named parts, each a byte string (or several), hashed part by part:

    root = SHA-256( domain || for each part in name order: len(name) name SHA-256(part bytes) )

so that an audit may ask for SOME parts (the optimizer state of one fragment, say) and check each against
its own digest in the list the learner reveals with them (`part_digests`, `root_of_digests`). The parts a
native learner must name are in `REQUIRED_PARTS`; `previous_root` chains a window to the one before it, so a
state that was not the result of the previous window is itself a lie that a replay of the previous window
finds.

What is NOT here: the native learner does not compute this yet (its hook is `TrunkLearner.
state_commitment_fn`, unset); no protocol asks a learner for its state; the simulator's learner commits to
a stand-in. The harness learner of `mesh/guards/spot_replay.py` commits to its real state through
`commit_window_state`, and a replay from the revealed state is checked against it in the tests.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping

DOMAIN = b"mesh.spot.state.v1\x00"
REQUIRED_PARTS = (
    "optimizer",        # the trunk optimizer's state (moments), every fragment
    "adapters",         # adapter parameters, their optimizer state, router buffers
    "residual",         # the error-feedback residual e of every fragment (what the debt lane is made of)
    "fragments",        # the live weights of every trunk fragment (each somewhere inside its own window)
    "versions",         # the published version of every fragment and expert the learner holds
    "batches",          # the token batches of the window's steps, in order (or the cursor that fixes them)
    "step",             # the learner's step counter (it seeds stochastic kernels on a GPU)
    "previous_root",    # the commitment of the window before this one ("" for the first)
)


def _part_digest(part: Any) -> bytes:
    h = hashlib.sha256()
    if isinstance(part, (bytes, bytearray, memoryview)):
        h.update(bytes(part))
    elif isinstance(part, str):
        h.update(part.encode("utf-8"))
    else:
        for chunk in part:                      # an iterable of byte strings, hashed with their lengths
            b = bytes(chunk)
            h.update(len(b).to_bytes(8, "big"))
            h.update(b)
    return h.digest()


def part_digests(parts: Mapping[str, Any]) -> dict[str, str]:
    """name -> hex digest of each part (what a learner reveals beside the parts an audit asks for)."""
    return {str(k): _part_digest(v).hex() for k, v in sorted(parts.items())}


def root_of_digests(digests: Mapping[str, str]) -> str:
    h = hashlib.sha256(DOMAIN)
    for name, hexd in sorted(digests.items()):
        nb = str(name).encode("utf-8")
        h.update(len(nb).to_bytes(2, "big"))
        h.update(nb)
        h.update(bytes.fromhex(str(hexd)))
    return h.hexdigest()


def state_root(parts: Mapping[str, Any]) -> str:
    """The 64 hex characters a learner puts into `Envelope.state_root`."""
    return root_of_digests(part_digests(parts))


def verify_revealed(root: str, digests: Mapping[str, str], revealed: Mapping[str, Any], *, required: Iterable[str] = ()) -> list[str]:
    """What is wrong with a revealed state against a committed root ([] = nothing): the digest list must
    give the root, every revealed part must have its listed digest, every required part must be listed."""
    faults: list[str] = []
    if root_of_digests(digests) != str(root):
        faults.append("the digest list does not give the committed root")
    for name in required:
        if str(name) not in digests:
            faults.append(f"part {name} is not in the committed list")
    for name, part in revealed.items():
        if str(name) not in digests:
            faults.append(f"part {name} was not committed")
        elif _part_digest(part).hex() != str(digests[str(name)]):
            faults.append(f"part {name} is not the committed one")
    return faults


def tensor_bytes(tensors: Any) -> list[bytes]:
    """Byte strings of a nest of tensors, arrays, numbers, strings and mappings, in a fixed order."""
    import numpy as np

    out: list[bytes] = []

    def walk(x: Any, path: str) -> None:
        if x is None:
            out.append(f"{path}=None".encode())
        elif isinstance(x, Mapping):
            for k in sorted(x, key=str):
                walk(x[k], f"{path}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}")
        elif isinstance(x, (bytes, bytearray)):
            out.append(path.encode() + b"=" + bytes(x))
        elif isinstance(x, (str, int, float, bool)):
            out.append(f"{path}={x!r}".encode())
        elif hasattr(x, "detach"):              # a tensor: its dtype, shape and exact bytes
            a = x.detach().cpu()
            if str(a.dtype) == "torch.bfloat16":
                import torch
                a = a.view(torch.int16)
            arr = a.numpy()
            out.append(f"{path}:{arr.dtype}:{arr.shape}".encode() + b"=" + np.ascontiguousarray(arr).tobytes())
        elif isinstance(x, np.ndarray):
            out.append(f"{path}:{x.dtype}:{x.shape}".encode() + b"=" + np.ascontiguousarray(x).tobytes())
        else:
            out.append(f"{path}={type(x).__name__}:{x!r}".encode())

    walk(tensors, "")
    return out


# ----------------------------------------------------------------------------------------------------
# The same commitment over large tensors: a Merkle tree per tensor, rehashed only where it changed
# ----------------------------------------------------------------------------------------------------
#
# A part of the list above may be a TREE instead of one hash: every tensor is cut into chunks of
# `chunk_bytes`, a leaf is SHA-256(leaf domain || tensor header || chunk index || chunk bytes), a tensor's
# root is the binary Merkle root of its leaves, and the part's digest is the hash of (name, root) over its
# tensors in name order. Two things follow that the flat hash cannot give:
#   * an audit can demand a SAMPLE of chunks (say 64 chunks of 4 MiB) and check each against the committed
#     root with its Merkle path, instead of the whole state;
#   * a tensor that did not change since the last window costs nothing: its root is kept. What "did not
#     change" means is decided WITHOUT hashing: the tensor library's own in-place version counter and the
#     buffer's address (`torch.Tensor._version`, `data_ptr`), or the caller's word (`dirty=`) where there is
#     no counter. NOTE what this does not buy: a window of dense optimizer steps writes every element of the
#     weights and of both moments, so those tensors are rehashed whole every window; only what a window does
#     not write (published copies, frozen embeddings, expert banks nobody trained, an untouched residual) is
#     skipped. The cost per window is measured, not assumed: `scripts/measure_state_commitment.py`.

LEAF_DOMAIN = b"mesh.spot.state.leaf.v1\x00"
NODE_DOMAIN = b"mesh.spot.state.node.v1\x00"
TREE_DOMAIN = b"mesh.spot.state.tree.v1\x00"
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024


def merkle_levels(leaves: list[bytes]) -> list[list[bytes]]:
    """All levels of the binary tree over `leaves` (level 0 = the leaves; an odd node is carried up
    unchanged, so no leaf is ever hashed twice into the root)."""
    levels = [list(leaves)] if leaves else [[hashlib.sha256(NODE_DOMAIN + b"empty").digest()]]
    while len(levels[-1]) > 1:
        cur, nxt = levels[-1], []
        for i in range(0, len(cur) - 1, 2):
            nxt.append(hashlib.sha256(NODE_DOMAIN + cur[i] + cur[i + 1]).digest())
        if len(cur) % 2:
            nxt.append(cur[-1])
        levels.append(nxt)
    return levels


def merkle_path(levels: list[list[bytes]], index: int) -> list[tuple[str, str]]:
    """The siblings from leaf `index` up to the root: ("L" | "R", hex) = the sibling's side."""
    path: list[tuple[str, str]] = []
    i = int(index)
    for cur in levels[:-1]:
        sib = i ^ 1
        if sib < len(cur):
            path.append(("L" if sib < i else "R", cur[sib].hex()))
        i //= 2
    return path


def merkle_root_from_path(leaf: bytes, path: Iterable[tuple[str, str]]) -> bytes:
    h = bytes(leaf)
    for side, hexd in path:
        sib = bytes.fromhex(str(hexd))
        h = hashlib.sha256(NODE_DOMAIN + (sib + h if side == "L" else h + sib)).digest()
    return h


def _leaf(header: bytes, index: int, chunk: Any) -> bytes:
    h = hashlib.sha256(LEAF_DOMAIN)
    h.update(len(header).to_bytes(2, "big"))
    h.update(header)
    h.update(int(index).to_bytes(8, "big"))
    h.update(chunk)
    return h.digest()


def _as_buffer(x: Any) -> tuple[bytes, Any]:
    """(header naming dtype and shape, a contiguous buffer of the exact bytes) of a tensor or array."""
    import numpy as np

    if hasattr(x, "detach"):
        a = x.detach()
        if str(a.device) != "cpu":
            a = a.cpu()
        if str(a.dtype) == "torch.bfloat16":
            import torch
            a = a.view(torch.int16)
        arr = a.contiguous().numpy()
    else:
        arr = np.ascontiguousarray(np.asarray(x))
    return f"{arr.dtype}:{tuple(arr.shape)}".encode(), memoryview(arr).cast("B") if arr.size else memoryview(b"")


def _stamp(x: Any) -> Any:
    """What changes when a tensor is written in place or replaced, without reading it (None: unknown)."""
    try:
        return (id(x), int(x.data_ptr()), int(x._version), tuple(x.shape), str(x.dtype))
    except Exception:  # noqa: BLE001  (an array without a version counter)
        return None


class MerkleState:
    """The committed state of one learner, kept between windows.

        ms = MerkleState()
        root = ms.commit({"optimizer": {name: tensor, ...}, "fragments": {...}, "step": "41", ...})
        proof = ms.prove("optimizer", name, chunk_index)        what the learner answers an audit with
        verify_chunk(root, proof, chunk_bytes)                  what the validator checks

    A part that is a mapping of tensors is a tree; any other part (bytes, str) is hashed flat as before.
    `commit(..., dirty=None)`: None = decide by the version stamp (rehash where there is none); a set of
    (part, name) = rehash exactly these (the caller's word, for arrays without a counter).
    `stats` after a commit: tensors and bytes hashed and skipped, seconds."""

    def __init__(self, chunk_bytes: int = DEFAULT_CHUNK_BYTES, threads: int = 1) -> None:
        self.chunk_bytes = int(chunk_bytes)
        self.threads = max(1, int(threads))
        self._trees: dict[tuple[str, str], dict[str, Any]] = {}
        self.digests: dict[str, str] = {}
        self.root: str = ""
        self.stats: dict[str, Any] = {}

    def _hash_tensor(self, x: Any) -> dict[str, Any]:
        header, buf = _as_buffer(x)
        n, cb = len(buf), self.chunk_bytes
        spans = [(i, buf[o:o + cb]) for i, o in enumerate(range(0, n, cb))] or [(0, buf)]
        if self.threads > 1 and len(spans) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.threads) as pool:          # hashlib releases the interpreter lock on large buffers
                leaves = list(pool.map(lambda s: _leaf(header, s[0], s[1]), spans))
        else:
            leaves = [_leaf(header, i, c) for i, c in spans]
        levels = merkle_levels(leaves)
        return {"header": header, "levels": levels, "root": levels[-1][0], "bytes": n, "chunks": len(spans)}

    def commit(self, parts: Mapping[str, Any], *, dirty: Any = None) -> str:
        import time

        t0 = time.perf_counter()
        st = dict(tensors_hashed=0, tensors_kept=0, bytes_hashed=0, bytes_kept=0)
        digests: dict[str, str] = {}
        seen: set[tuple[str, str]] = set()
        for part, value in sorted(parts.items()):
            if not (isinstance(value, Mapping) and value and all(hasattr(v, "shape") for v in value.values())):
                digests[str(part)] = _part_digest(value).hex()
                continue
            h = hashlib.sha256(TREE_DOMAIN)
            for name in sorted(value, key=str):
                key = (str(part), str(name))
                seen.add(key)
                x = value[name]
                old = self._trees.get(key)
                stamp = _stamp(x)
                if dirty is None:
                    keep = old is not None and stamp is not None and old["stamp"] == stamp
                else:
                    keep = old is not None and key not in dirty
                if keep:
                    tree = old
                    st["tensors_kept"] += 1
                    st["bytes_kept"] += tree["bytes"]
                else:
                    tree = self._hash_tensor(x)
                    tree["stamp"] = stamp
                    self._trees[key] = tree
                    st["tensors_hashed"] += 1
                    st["bytes_hashed"] += tree["bytes"]
                nb = str(name).encode("utf-8")
                h.update(len(nb).to_bytes(2, "big"))
                h.update(nb)
                h.update(tree["root"])
            digests[str(part)] = h.hexdigest()
        for key in [k for k in self._trees if k not in seen]:
            del self._trees[key]
        self.digests = digests
        self.root = root_of_digests(digests)
        st["seconds"] = round(time.perf_counter() - t0, 6)
        self.stats = st
        return self.root

    def chunks_of(self, part: str, name: str) -> int:
        return int(self._trees[(str(part), str(name))]["chunks"])

    def tensor_names(self, part: str) -> list[str]:
        return sorted(n for (p, n) in self._trees if p == str(part))

    def prove(self, part: str, name: str, index: int) -> dict[str, Any]:
        """Everything but the chunk's bytes that ties chunk `index` of one tensor to the committed root."""
        tree = self._trees[(str(part), str(name))]
        siblings = {n: self._trees[(str(part), n)]["root"].hex() for n in self.tensor_names(part)}
        return {"part": str(part), "name": str(name), "index": int(index), "header": tree["header"].decode(),
                "path": merkle_path(tree["levels"], int(index)), "tensor_roots": siblings, "digests": dict(self.digests)}


def verify_chunk(root: str, proof: Mapping[str, Any], chunk: Any) -> list[str]:
    """What is wrong with one revealed chunk against a committed root ([] = nothing)."""
    faults: list[str] = []
    try:
        leaf = _leaf(str(proof["header"]).encode(), int(proof["index"]), bytes(chunk))
        tensor_root = merkle_root_from_path(leaf, [(str(s), str(h)) for s, h in proof["path"]]).hex()
        roots = {str(k): str(v) for k, v in proof["tensor_roots"].items()}
        if roots.get(str(proof["name"])) != tensor_root:
            faults.append("the chunk is not the committed one")
        h = hashlib.sha256(TREE_DOMAIN)
        for name in sorted(roots):
            nb = name.encode("utf-8")
            h.update(len(nb).to_bytes(2, "big"))
            h.update(nb)
            h.update(bytes.fromhex(roots[name]))
        digests = {str(k): str(v) for k, v in proof["digests"].items()}
        if digests.get(str(proof["part"])) != h.hexdigest():
            faults.append("the tensor roots do not give the part's digest")
        if root_of_digests(digests) != str(root):
            faults.append("the digest list does not give the committed root")
    except Exception as e:  # noqa: BLE001  (a malformed proof is a wrong proof)
        faults.append(f"malformed proof: {type(e).__name__}")
    return faults


# ----------------------------------------------------------------------------------------------------
# The native learner's commitment, per fragment window
# ----------------------------------------------------------------------------------------------------

def optimizer_tensors(optimizer: Any, params: Mapping[str, Any], views: Iterable[Any]) -> tuple[dict[str, Any], list[str]]:
    """(name -> tensor, names not covered) of the optimizer state that belongs to a fragment's views: every
    state tensor of the parameter's own shape, cut to the view; a state tensor of another shape (a scale, a
    step count) whole. The same walk as the learner's own reset of a hydrated fragment
    (`reset_spark_optimizer_slices`), reading instead of zeroing."""
    out: dict[str, Any] = {}
    uncovered: list[str] = []
    opt = getattr(optimizer, "optimizer", optimizer)
    halves = [(n, getattr(opt, n)) for n in ("adamw", "muon") if getattr(opt, n, None) is not None] or [("opt", opt)]
    for half_name, half in halves:
        state = getattr(half, "state", None)
        if not isinstance(state, Mapping):
            continue
        for view in views:
            param = params.get(view.name)
            if param is None:
                continue
            entry = state.get(param)
            if not isinstance(entry, Mapping):
                entry = state.get(id(param)) if not isinstance(state, type(None)) else None
            if not isinstance(entry, Mapping):
                continue
            for key in sorted(entry, key=str):
                value = entry[key]
                name = f"{view.key}/{half_name}/{key}"
                if hasattr(value, "shape") and hasattr(value, "detach"):
                    if tuple(value.shape) == tuple(param.shape):
                        out[name] = view.select(value)
                    elif int(value.numel()) <= (1 << 20):
                        out[name] = value
                    else:
                        uncovered.append(name)
                elif isinstance(value, (int, float, bool, str)):
                    out[name + "=" + repr(value)] = _SCALAR
    return out, uncovered


class _Scalar:
    shape = ()

    def __array__(self, dtype=None, copy=None):  # noqa: ANN001
        import numpy as np
        return np.zeros(0, dtype=np.uint8)


_SCALAR = _Scalar()


class NativeStateCommitter:
    """Computes `Envelope.state_root` for a native trunk learner: one commitment per fragment window, made
    on the trainer thread at the moment the window starts (right after the install that opens it), so it
    names the state the window's offer is a function of and never a state the learner chose afterwards.

    What one commitment of fragment f covers (parts):
      optimizer      the optimizer state of f's views (moments), as a Merkle tree per tensor
      residual       f's error-feedback residual
      base           f's published version and its digest (the live weights of f ARE that version at this step)
      versions       the published version of every fragment the learner holds at this step
      others         the newest commitment of every other fragment (so one root pins the whole trunk state
                     as of each fragment's own last window start)
      step           the learner's step counter
      previous_root  f's commitment before this one
      uncovered      names of optimizer state it could not cut to the fragment (committed as a list)
    NOT covered (said in the root as the literal parts "adapters" and "batches" = "not_committed"): the
    adapter parameters and their optimizer, the expert versions, the token cursor. The live weights of the
    OTHER fragments at this step are covered only through `others` and their drift since is not.

    Cost: the optimizer state and residual of ONE fragment are hashed per window of that fragment, so one
    full pass over the trunk's optimizer state and residuals per H steps (`stats`)."""

    def __init__(self, learner: Any, params: Mapping[str, Any], optimizer: Any, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES, threads: int = 1) -> None:
        import threading

        self.learner, self.params, self.optimizer = learner, params, optimizer
        self.chunk_bytes, self.threads = int(chunk_bytes), int(threads)
        self._lock = threading.Lock()
        self._trees: dict[int, MerkleState] = {}
        self._roots: dict[int, tuple[int, str]] = {}          # fragment -> (base version, root) of its open window
        self.stats: dict[str, Any] = {"commits": 0, "seconds": 0.0, "bytes_hashed": 0, "max_seconds": 0.0, "uncovered": 0}

    def _slots(self) -> list:
        return list(getattr(self.learner, "_slots", ()))

    def window_started(self, fragment_ids: Iterable[int], step: int) -> None:
        slots = self._slots()
        versions = ",".join(f"{int(s.layout.fragment_id)}={int(s.version)}" for s in slots)
        for fid in fragment_ids:
            slot = slots[int(fid)]
            opt, uncovered = optimizer_tensors(self.optimizer, self.params, slot.layout.views)
            with self._lock:
                prev = self._roots.get(int(fid), (0, ""))[1]
                others = ",".join(f"{g}={self._roots[g][1]}" for g in sorted(self._roots) if g != int(fid))
            parts: dict[str, Any] = {
                "optimizer": opt or "none", "residual": {"e": slot.e}, "base": f"{int(slot.version)}:{slot.digest}",
                "versions": versions, "others": others, "step": str(int(step)), "previous_root": prev,
                "uncovered": "\n".join(sorted(uncovered)), "adapters": "not_committed", "batches": "not_committed",
                "fragments": f"{int(slot.version)}:{slot.digest}",
            }
            tree = self._trees.setdefault(int(fid), MerkleState(chunk_bytes=self.chunk_bytes, threads=self.threads))
            root = tree.commit(parts)
            with self._lock:
                self._roots[int(fid)] = (int(slot.version), root)
                st = self.stats
                st["commits"] += 1
                st["seconds"] += tree.stats["seconds"]
                st["max_seconds"] = max(st["max_seconds"], tree.stats["seconds"])
                st["bytes_hashed"] += tree.stats["bytes_hashed"]
                st["uncovered"] = max(st["uncovered"], len(uncovered))

    def root_for(self, fragment_id: int, pending: Any = None) -> str:
        """The commitment of the window an offer of `fragment_id` closes (`TrunkLearner.state_commitment_fn`)."""
        with self._lock:
            got = self._roots.get(int(fragment_id))
        if got is None:
            return ""            # the window start was not seen: no commitment (a home that seals the key refuses the offer, retryably)
        return got[1]

    def tree(self, fragment_id: int) -> MerkleState:
        return self._trees[int(fragment_id)]


def attach_native_state_commitment(adapter: Any, run_object: Mapping[str, Any]) -> NativeStateCommitter | None:
    """The trunk binding's one hook (`mesh/runtime/legacy_trunk_binding.py`): with
    `update_guards.spot_state_commitment` sealed, a native learner commits to its state at every window start
    and signs the root inside the offer. Key absent: nothing is attached, nothing changes. Only the torch
    learner: an adapter without torch parameters gets no commitment, and a home that seals the key refuses
    its offers (visible, not silent)."""
    from mesh.control.update_guards import UpdateGuardsPolicy

    try:
        policy = UpdateGuardsPolicy.from_run_object(dict(run_object))
    except Exception:  # noqa: BLE001
        policy = None
    if policy is None or not bool(getattr(policy, "spot_state_commitment", False)):
        return None
    learner = getattr(adapter, "learner", None)
    params = getattr(adapter, "params", None)
    if learner is None or not isinstance(params, Mapping) or not all(hasattr(p, "detach") for p in params.values()):
        return None
    committer = NativeStateCommitter(learner, params, getattr(adapter, "_trunk_optimizer", None))
    committer.window_started(range(len(committer._slots())), int(getattr(adapter, "last_step", 0) or 0))
    original = learner.swap_installs

    def swap_installs(ready, **kwargs):  # noqa: ANN001  (the trainer thread, at the model-safe point)
        installed = original(ready, **kwargs)
        if installed:
            committer.window_started([int(i.fragment_id) for i in installed], int(getattr(adapter, "last_step", 0) or 0))
        return installed

    learner.swap_installs = swap_installs
    learner.state_commitment_fn = committer.root_for
    learner.state_committer = committer
    return committer
