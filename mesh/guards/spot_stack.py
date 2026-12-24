"""The replay stack of the spot validator on the PRODUCTION construction of a run.

`spot_replay.NativeCpuStack` (the measurement harness) draws its own expert banks from a seed and writes the
recipe out by hand. `RunStack` is built from a RUN instead: the run object and the genesis export the launch
kit wrote (`python -m mesh.participant.backends.spark_native.export_genesis`: a directory of content
addressed objects and the id of the export root), with the code the rank process itself runs:

    rank process (mesh/runtime/fleet_native_export.py, InstalledNativeSources.mount)        here
    -------------------------------------------------------------------------------        ------------------
    RankNativeArtifacts(client, inputs, class)   export root + payloads through the rank    ExportObjects(dir, cid)
    spark_export(artifacts, run, recipe id)      -> AcceptedSpark                           the same call
    AcceptedSpark.attach_learner(...)            = construct(...) + participant.attach(...)  the same two calls
    attach_legacy_trunk_adapter(attached, ...)   the trunk partition, layouts, LearnerConfig the same call

What differs, and why (each is an argument of the production functions, not a copy of them):
  * the artifacts are read from the export's object directory, not through a rank channel (no identity);
  * `learning_rate` is the rate the learner SIGNED for each step of the window (`Span.rates`): the production
    callable reads the fleet's committed token clock, which is not public per step;
  * the stream is `ReplayFeed`: it hands the step path the batches of a signed span, with their document
    lengths turned into the layout by `mesh.backends.spark_gb10.documents.DocumentLayout.from_lengths`, the
    call `CanonFleetStream.spark_documents` makes;
  * the transport of the trunk adapter is a stand-in that answers nothing (the adapter is never started).

One step is `SparkBackend.step()` itself (`attached.step()`): accumulation, microbatches, the stochastic
rounding scope keyed by the backend's step counter, the head's deferred step, the optimizer step. The
counter is set to the step the learner signed before each step (`Span.start_step`).

What this is NOT: a GB10 replay unless it runs on one (the device is the construction's own choice: the CPU
kit shape runs on CPU); it does not follow expert state (decision B: `spot_audit` says what the marker
signs and the replay refuses); `eval_loss` (the loss probe) is not offered.

`fresh_private` / `load_private`: the private state of a learner (everything training mutates that is in no
published record) as two functions over the learner's bindings, used by BOTH sides of an audit window: the
learner's reset (`mesh/guards/spot_window.py`) and the replay's start.
"""
from __future__ import annotations

import copy
import json
import os
import struct
import sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

REFERENCE_NODE_ID = 4_000_000_002


# ----------------------------------------------------------------------------------------------------
# the private state of a learner, over its bindings (learner reset and replay start)
# ----------------------------------------------------------------------------------------------------

def _runtimes(bindings: Any) -> list:
    from mesh.runtime.legacy_trunk_binding import _spark_coordinator

    coord = _spark_coordinator(bindings)
    return list(getattr(coord, "runtimes", ()) or ())


def _adapter_optimizer(bindings: Any) -> Any:
    from mesh.runtime.legacy_trunk_binding import _spark_coordinator

    coord = _spark_coordinator(bindings)
    return getattr(coord, "optimizer", None)


def expert_versions(bindings: Any) -> list[tuple[int, int, int, int]]:
    """(layer, expert, base version, scale version) of every expert the learner holds, in order."""
    out = []
    for rt in _runtimes(bindings):
        base, scale = rt.base_versions, rt.scale_versions
        for e in range(int(len(base))):
            out.append((int(rt.layer_ordinal), int(e), int(base[e]), int(scale[e])))
    return out


def fresh_private(bindings: Any, trunk_params: Mapping[str, Any], trunk_optimizer: Any) -> dict:
    """A copy of everything a learner holds that training mutates and no trunk record carries: the model's
    tensors outside the trunk (adapters, buffers), the trunk optimizer's state, the adapter optimizer's, the
    expert assignment counters. Taken from a learner that has not stepped it is the state of a freshly
    joined learner (the genesis export restored)."""
    import torch

    model = bindings.model
    trunk_ids = {id(p) for p in trunk_params.values()}
    sd_live = model.state_dict(keep_vars=True)
    keys = [k for k, v in sd_live.items() if id(v) not in trunk_ids]
    ad = _adapter_optimizer(bindings)
    return dict(
        model={k: sd_live[k].detach().clone() for k in keys},
        trunk_optimizer=copy.deepcopy(trunk_optimizer.state_dict()),
        adapter_optimizer=(copy.deepcopy(ad.state_dict()) if ad is not None else None),
        counts=[(r.assignment_counts.clone(), r.total_assignment_counts.clone(), r.step_assignment_counts.clone()) for r in _runtimes(bindings)],
        experts=expert_versions(bindings),
        bytes=int(sum(int(sd_live[k].numel()) * int(sd_live[k].element_size()) for k in keys)),
        _torch=torch.__version__,
    )


def load_private(bindings: Any, trunk_optimizer: Any, state: Mapping[str, Any], *, model: bool = True) -> None:
    """Put `fresh_private`'s copy back (the copy is not consumed). `model=False`: the optimizers and the
    counters only (a learner whose expert versions moved keeps its expert tensors)."""
    import torch

    if model:
        bindings.model.load_state_dict({k: v.clone() for k, v in state["model"].items()}, strict=False)
    trunk_optimizer.load_state_dict(copy.deepcopy(state["trunk_optimizer"]))
    ad = _adapter_optimizer(bindings)
    if ad is not None and state.get("adapter_optimizer") is not None and model:
        ad.load_state_dict(copy.deepcopy(state["adapter_optimizer"]))
    if model:
        with torch.no_grad():
            for r, (a, b, c) in zip(_runtimes(bindings), state["counts"]):
                r.assignment_counts.copy_(a)
                r.total_assignment_counts.copy_(b)
                r.step_assignment_counts.copy_(c)
    window = getattr(bindings, "state_objects", {}).get("gradient_window")
    if window is not None and getattr(window, "microsteps", 0):
        raise RuntimeError("the private state is loaded at an optimizer boundary only")
    bindings.zero_grad()
    bindings.refresh_execution()


# ----------------------------------------------------------------------------------------------------
# the export, read from its object directory
# ----------------------------------------------------------------------------------------------------

class ExportObjects:
    """The genesis export of ONE subject as `spark_export` and `AcceptedSpark` read it (`run`, `cid`,
    `value`, `read`, `read_value`), from the export's object directory. Every object is checked against the
    content id it is asked by. `subject` = (participant id, incarnation range) the stack is built AS: a
    class template is constructed for an open-admitted learner, so the checks of the construction that read
    an admission record are given a record that names the subject (nothing is authenticated by it here:
    the replay holds no identity and admits nobody)."""

    def __init__(self, objects_dir: str | os.PathLike, root_cid: bytes, run_object: Mapping[str, Any], *, participant_id: str,
                 incarnation: int = 1, capacity_class: str = "spark-gb10-128") -> None:
        from mesh.control import schema as S
        from mesh.runtime.fleet_formats.tensors import unpack
        from mesh.runtime.fleet_native_artifacts import validate_export
        from mesh.wire import ids

        self.dir = Path(objects_dir)
        self.run = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(dict(run_object))) if _is_full_run(run_object) else dict(run_object)
        self.cid = bytes(root_cid)
        raw = self._object(self.cid)
        value = unpack(raw)
        self.is_class_template = isinstance(value, dict) and value.get("participant_id") == "0" * 64
        self.open_admission_record = None
        if self.is_class_template:
            self.open_admission_record = {"participant_id": str(participant_id), "incarnation_min": 1, "incarnation_max": max(1, int(incarnation)) + (1 << 30)}
        self.value = validate_export(value, run=self.run, participant_id=str(participant_id), incarnation=int(incarnation),
                                     capacity_class=capacity_class, allow_class_template=self.is_class_template)
        if self.value["v"] == 3:
            from mesh.runtime.fleet_native_payloads import decode
            meta = self.value["payload_index"]
            self.value = dict(self.value, payloads=decode(self._object(meta["cid"]), meta))
        self._ids = ids

    def _object(self, cid: bytes) -> bytes:
        from mesh.wire import ids

        path = self.dir / bytes(cid).hex()
        raw = path.read_bytes()
        if ids.cid(raw) != bytes(cid):
            raise ValueError(f"export object {path.name} does not have its content id")
        return raw

    def read(self, cid: bytes) -> bytes:
        from mesh.wire import cbor

        if cid not in self.value["payloads"]:
            raise KeyError("the export names no such payload")
        entry = self.value["payloads"][cid]
        path = self.dir / bytes(cid).hex()
        if path.is_file() or not isinstance(entry, (tuple, list)) or len(entry) < 2:
            return self._object(cid)
        size, index_cid = int(entry[0]), bytes(entry[1])
        idx = cbor.decode(self._object(index_cid))
        if not isinstance(idx, dict) or bytes(idx.get("cid", b"")) != bytes(cid) or int(idx.get("size", -1)) != size:
            raise ValueError(f"export slice index mismatch for {bytes(cid).hex()}")
        parts = [self._object(bytes(p)) for p in (idx.get("parts") or ())]
        raw = b"".join(parts)
        if len(raw) != size or self._ids.cid(raw) != bytes(cid):
            raise ValueError(f"reassembled export object {bytes(cid).hex()} failed size/cid check")
        return raw

    def read_value(self, cid: bytes) -> Any:
        from mesh.runtime.fleet_formats.tensors import unpack

        return unpack(self.read(cid))


def _is_full_run(run_object: Mapping[str, Any]) -> bool:
    from mesh.control import schema as S

    try:
        S.RUN_OBJECTS.encode(dict(run_object))
        return True
    except Exception:  # noqa: BLE001 - a test's partial run object is used as it is
        return False


def export_root_for(export_meta: Mapping[str, Any], participant_id: str, capacity_class: str = "spark-gb10-128") -> bytes:
    """The export root a participant is constructed from: its own entry, else the class template."""
    for e in export_meta.get("entries") or ():
        if str(e.get("participant_id")) == str(participant_id) and str(e.get("capacity_class")) == capacity_class:
            return bytes.fromhex(str(e["cid"]))
    for e in export_meta.get("class_templates") or ():
        if str(e.get("capacity_class")) == capacity_class:
            return bytes.fromhex(str(e["cid"]))
    raise KeyError(f"the export has no entry and no class template for {capacity_class}")


def genesis_assignment(run_object: Mapping[str, Any]) -> Any:
    """The opening block assignment of a run, as the genesis export builds it from the run's geometry and
    its signed owner list (`export_spark_genesis`): the rank process reads the same object from its
    bootstrap snapshot."""
    from mesh.control import schema as S
    from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry

    geom = run_object["geometry"]
    layers, experts, total = int(geom["layers"]), int(geom["experts"]), int(geom["B"])
    slots = tuple(sorted(((l * experts + e) % total, l, e) for l in range(layers) for e in range(experts)))
    owners = list(((run_object.get("native_initialization") or {}).get("owners")) or ())
    by_block = {int(o["block"]): o for o in owners}
    rows = []
    for b in range(total):
        if b in by_block:
            o = by_block[b]
            rows.append(dict(v=1, block=b, holder_pid=o["participant_id"], holder_inc=int(o.get("incarnation", 1)), term=1, state="ACTIVE", replicas=[]))
        else:
            rows.append(dict(v=1, block=b, holder_pid="", holder_inc=0, term=1, state="FROZEN", replicas=[], reason="no-capacity"))
    composers = {(o["participant_id"], int(o.get("incarnation", 1))): (int(o.get("composer_id", i)),)
                 for i, o in enumerate(sorted(owners, key=lambda r: int(r["block"])))}
    return BlockAssignment.create(binding=S.binding_of(dict(run_object)), revision=1, geometry=BlockGeometry(slots, 1, 2),
                                  own_rows=rows, composers=composers)


def _ensure_process_group(scratch: str | os.PathLike | None = None) -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        return
    root = Path(tempfile.mkdtemp(prefix="spot_stack_pg_", dir=str(scratch) if scratch else None))
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group("gloo", init_method=(root / "pg").as_uri(), rank=0, world_size=1)


def accepted_export(objects_dir: str | os.PathLike, root_cid: bytes, run_object: Mapping[str, Any], *, participant_id: str,
                    incarnation: int = 1) -> Any:
    """`spark_export` over the export's objects: the `AcceptedSpark` the rank process constructs from. The
    execution recipe id is the one the export's own checkpoint was written under (the rank process takes it
    from its class row and `spark_export` refuses a checkpoint written under another)."""
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_spark import spark_export

    art = ExportObjects(objects_dir, root_cid, run_object, participant_id=participant_id, incarnation=incarnation)
    recipe_id = unpack(art.read(art.value["descriptor"]["checkpoint"]))["context"]["execution_recipe_id"]
    return spark_export(art, art.run, recipe_id)


def construct_learner(accepted: Any, *, stream: Any, learning_rate: Any, participant_id: str, incarnation: int = 1,
                      composer_id: int | None = None, assignment: Any = None, microbatch_rows: int | None = None,
                      permission: Any = None, scratch: str | os.PathLike | None = None) -> Any:
    """The two calls of `AcceptedSpark.attach_learner` (`construct`, then `participant.backends.spark.attach`)
    with the caller's learning-rate callable and stream: the attachment (`SparkAttachment`) of a learner
    restored from the export's own checkpoint. Used by the replay stack and by the in-process tests' learners."""
    from mesh.participant.backends.spark import attach
    from mesh.runtime.active_assignment import install_active_assignment
    from mesh.runtime.fleet_native_schedule import KINDS, NativeSchedule

    _ensure_process_group(scratch)
    art = accepted.artifacts
    # as the mount does before it constructs (fleet_native_export.py): the sealed expert lane settings
    from mesh.control import trunk_authority as _ta
    if _ta.legacy_trunk_home_enabled(dict(art.run)):
        lth_policy = _ta.validate(dict(art.run))
        if bool(lth_policy.get("expert_lane", False)) and lth_policy.get("expert_lane_config"):
            from mesh.runtime.legacy_expert_profile import apply_expert_lane_env
            apply_expert_lane_env(lth_policy["expert_lane_config"])
    assignment = genesis_assignment(art.run) if assignment is None else assignment
    install_active_assignment(assignment)
    permission = permission or (lambda: {})
    rates = art.read_value(art.value["descriptor"]["rates"])
    schedule = None
    if isinstance(rates, dict) and rates.get("kind") in KINDS:
        schedule = NativeSchedule(rates, run=art.run, capacity_class="spark-gb10-128")
    if art.is_class_template and composer_id is None:
        max_owner = max((int(c) for cs in assignment.composer_map.values() for c in cs), default=-1)
        composer_id = max(int(accepted.initializer["composer_id"]), max_owner + 1)
    bindings = accepted.construct(learning_rate=learning_rate, prepare_documents=stream.spark_documents, permission=permission,
                                  assignment=assignment, native_schedule=schedule, microbatch_rows=microbatch_rows,
                                  participant_id=str(participant_id), incarnation=int(incarnation),
                                  composer_id=(int(composer_id) if composer_id is not None else None))
    return attach(bindings=bindings, checkpoint=accepted.checkpoint, authority=accepted.authority, stream=stream,
                  identity=stream.identity, permission=permission, bootstrap=None)


# ----------------------------------------------------------------------------------------------------
# the stream of a replay
# ----------------------------------------------------------------------------------------------------

class ReplayFeed:
    """What `SparkBackend.step` asks of a stream, fed from memory: `push` a batch (numpy inputs, targets,
    mask and the per row document lengths, e.g. a `spot_span.PackedBatch`), `pull` hands it over as a
    `TokenBatch`, `spark_documents` gives its layout from the lengths (the call the stream makes)."""

    def __init__(self, *, batch_rows: int) -> None:
        from mesh.data.fleet_stream import CorpusIdentity

        self.identity = CorpusIdentity.production()
        self.batch_rows = int(batch_rows)
        self._queue: "deque[Any]" = deque()
        self._lengths: dict[int, tuple] = {}
        self._seq = 0
        self.trained = 0

    def push(self, inputs: Any, targets: Any, mask: Any, doc_lengths: Sequence[Sequence[int]]) -> None:
        import numpy as np
        from mesh.data.fleet_stream import TokenBatch

        inp = np.ascontiguousarray(np.asarray(inputs), dtype="<u4")
        tgt = np.ascontiguousarray(np.asarray(targets), dtype="<u4")
        msk = np.ascontiguousarray(np.asarray(mask), dtype=np.uint8)
        rows, seq = int(inp.shape[0]), int(inp.shape[1])
        self._seq += 1
        batch = TokenBatch(batch_id=self._seq, inputs=inp.tobytes(), targets=tgt.tobytes(), mask=msk.tobytes(), rows=rows, seq_len=seq,
                           input_tokens=rows * seq, actual_tokens=int(msk.sum()), slot_capacity=max(self.batch_rows, rows) * seq, parts=(),
                           tokenizer=self.identity.tokenizer, vocab=self.identity.vocab)
        self._lengths[batch.batch_id] = tuple(tuple(int(n) for n in row) for row in doc_lengths)
        self._queue.append(batch)

    def pull(self) -> Any:
        return self._queue.popleft() if self._queue else None

    def spark_documents(self, batch: Any) -> Any:
        from mesh.backends.spark_gb10.documents import DocumentLayout

        return DocumentLayout.from_lengths(batch, self._lengths[batch.batch_id])

    def note_trained(self, batch: Any) -> None:
        self._lengths.pop(batch.batch_id, None)
        self.trained += 1

    def stop(self, fence: Any, reason: str = "") -> None:
        return None

    def retry_completions(self) -> list:
        return []


class _NoTransport:
    """The trunk adapter of a replay is never started: nothing is sent, nothing is read."""

    def send(self, env: Any, packets: Any) -> None:
        raise RuntimeError("a replay sends nothing")

    def poll_records(self, fragment_id: int, since: int, **_kw: Any) -> list:
        return []

    def head(self, fragment_id: int) -> tuple:
        return (0, "")

    def fetch_absolute(self, fragment_id: int, version: Any = None) -> Any:
        raise RuntimeError("a replay fetches nothing")


def rate_bits(lr: float) -> str:
    return struct.pack(">d", float(lr)).hex()


def rate_of(bits: str) -> float:
    return float(struct.unpack(">d", bytes.fromhex(bits))[0])


# ----------------------------------------------------------------------------------------------------
# the stack
# ----------------------------------------------------------------------------------------------------

class RunStack:
    """The learner of a run, built by the run's own construction, for replays (module docstring).

    RunStack(run_object, objects_dir, export_meta, participant_id=..., composer_id=None)

    run_object      the run object (a dict; `legacy_trunk_home` gives the trunk partition and LearnerConfig)
    objects_dir     the genesis export's object directory (`export_meta["objects_dir"]` of the launch kit)
    export_meta     the export's result (`<work>/export/export_meta.json`: `entries`, `class_templates`), or
                    the root content id of one export as bytes
    participant_id  whose construction this is (an open-admitted learner: any id; a reserved learner: its own)
    composer_id     the learner's composer id (a class template only; None: the first non-owner id). The
                    adapters a restored learner holds come from the export's checkpoint, not from this id
                    (`composer_independent()` measures that on the built state when asked)
    trunk_genesis_dir   when given, every layout's genesis digest must equal the trunk genesis manifest's
    """

    name = "run"

    def __init__(self, run_object: Mapping[str, Any], objects_dir: str | os.PathLike, export_meta: Any, *, participant_id: str = "",
                 incarnation: int = 1, composer_id: int | None = None, assignment: Any = None, microbatch_rows: int | None = None,
                 trunk_genesis_dir: str | os.PathLike | None = None, scratch: str | os.PathLike | None = None, node_id: int = REFERENCE_NODE_ID) -> None:
        import torch
        from mesh.runtime.legacy_trunk_binding import attach_legacy_trunk_adapter

        self.run_object = dict(run_object)
        pid = str(participant_id) or "0" * 63 + "1"
        root = export_meta if isinstance(export_meta, (bytes, bytearray)) else export_root_for(export_meta, pid)
        self.accepted = accepted_export(objects_dir, bytes(root), self.run_object, participant_id=pid, incarnation=incarnation)
        lth = self.run_object.get("legacy_trunk_home") if isinstance(self.run_object.get("legacy_trunk_home"), dict) else {}
        self.accum_rows = int(lth.get("accum_rows", 1) or 1)
        mb = lth.get("microbatch_rows") if microbatch_rows is None else microbatch_rows
        if mb is None and self.accum_rows > 1:
            mb = 1          # as the mount resolves it (fleet_native_export._validate_accum_batch_rows): accumulated rows, one a microbatch
        self.accumulation = int(self.accepted.initializer["accumulation"])
        self.feed = ReplayFeed(batch_rows=max(1, self.accum_rows // max(1, self.accumulation)))
        self._lr = [None]

        def learning_rate(step: int, actual_tokens: int) -> float:
            if self._lr[0] is None:
                raise RuntimeError("a replay step needs the rate its learner signed")
            return float(self._lr[0])

        self.attached = construct_learner(self.accepted, stream=self.feed, learning_rate=learning_rate, participant_id=pid,
                                          incarnation=incarnation, composer_id=composer_id, assignment=assignment,
                                          microbatch_rows=(int(mb) if mb is not None else None), scratch=scratch)
        self.backend = self.attached.backend
        self.bindings = self.backend.bindings
        self.device = str(self.bindings.device)
        self.adapter = attach_legacy_trunk_adapter(self.attached, backend="cuda", run_object=_without_spot_learner_keys(self.run_object),
                                                   participant_id=pid, incarnation=int(incarnation), is_owner=False,
                                                   transport=_NoTransport(), start=False)
        learner = self.adapter.learner
        learner.node_id = int(node_id)
        learner.grant_citations = None
        learner.state_commitment_fn = None
        learner.data_span_fn = None
        self.learner = learner
        self._shell = learner                      # `spot_replay.encode_window` builds offers with it
        self.trunk = self.adapter.params
        self.trunk_optimizer = self.adapter._trunk_optimizer
        self.layouts = [learner.layout(p) for p in range(len(learner._slots))]
        self.router_fragments = [int(l.fragment_id) for l in self.layouts if l.router]
        cfg = learner.cfg
        seq = int((self.run_object.get("model") or {}).get("sequence_length", 0) or self.feed.identity.seq_len)
        self.recipe = SimpleNamespace(H=int(cfg.H), rows=int(self.accum_rows), seq=seq, node_id=int(node_id), n_fragments=len(self.layouts),
                                      density=float(cfg.density_at(0)), shape_id=str((self.run_object.get("model") or {}).get("shape_id", "")),
                                      device=self.device)
        self.max_lr = float(self.accepted.recipe["trunk"]["options"]["lr"])
        if trunk_genesis_dir:
            self.check_genesis(trunk_genesis_dir)
        self._genesis_private = fresh_private(self.bindings, self.trunk, self.trunk_optimizer)
        with torch.no_grad():
            self._genesis_pub = [s.pub.detach().clone() for s in learner._slots]
        self.genesis_experts = list(self._genesis_private["experts"])
        self.stats = {"steps": 0, "step_seconds": 0.0, "resets": 0}

    # ---- checks -----------------------------------------------------------------------------------
    def check_genesis(self, trunk_genesis_dir: str | os.PathLike) -> None:
        """The layouts of this construction against the run's trunk genesis: every fragment's digest of
        the export's own initial trunk must be the manifest's (a wrong partition cannot pass)."""
        from ops.a1 import genesis_manifest as gm

        manifest = gm.load_manifest(str(trunk_genesis_dir))
        want = gm.manifest_digests(manifest)
        got = {p: str(self.learner.digest(p)) for p in range(len(self.layouts))}
        bad = [p for p in range(len(self.layouts)) if str(want.get(p, want.get(str(p), ""))) != got[p]]
        if bad or len(want) != len(got):
            raise ValueError(f"the construction's trunk partition differs from the run's trunk genesis in fragments {bad[:8]} "
                             f"({len(got)} against {len(want)} fragments)")

    # ---- state (the API of spot_replay.NativeCpuStack) ------------------------------------------------
    def private_state(self) -> dict:
        return fresh_private(self.bindings, self.trunk, self.trunk_optimizer)

    def load_private_state(self, state: Mapping[str, Any] | None) -> None:
        load_private(self.bindings, self.trunk_optimizer, self._genesis_private if state is None else state)
        self.adapter._after_trunk_overwrite()

    def genesis_pub(self) -> list:
        return [p.clone() for p in self._genesis_pub]

    def get_fragment(self, fragment_id: int) -> Any:
        import torch

        lay = self.layouts[fragment_id]
        return lay.flatten({v.key: v.select(self.trunk[v.name]).detach() for v in lay.views}, dtype=torch.float32, device="cpu")

    def snapshot_fragment(self, fragment_id: int) -> dict:
        """The fragment's slices as the learner snapshots them at a boundary (`_snapshot_slot_views`)."""
        import torch

        with torch.no_grad():
            return self.learner._snapshot_slot_views(self.learner._slots[int(fragment_id)])

    def set_fragment(self, fragment_id: int, flat: Any) -> None:
        import torch

        lay = self.layouts[fragment_id]
        named = lay.named(flat)
        with torch.no_grad():
            for v in lay.views:
                target = v.select(self.trunk[v.name])
                target.copy_(named[v.key].to(device=target.device, dtype=target.dtype))

    def reset_to(self, pubs: Sequence[Any]) -> None:
        """The reset state of an audit window: the private state of a fresh learner, every fragment's live
        weights at the given published version (as an install copies them: cast to the parameter's type)."""
        self.load_private_state(None)
        for f, flat in enumerate(pubs):
            self.set_fragment(f, flat)
        self.bindings.refresh_execution()
        self.adapter._after_trunk_overwrite()
        self.stats["resets"] += 1

    # ---- arithmetic -------------------------------------------------------------------------------
    def train_step(self, batch: Any, step: int, *, lr: float | None = None) -> float:
        """One optimizer step of the learner: `SparkBackend.step` until the optimizer applied.

        batch   one batch or the list of the step's batches (accumulation), each a `spot_span.PackedBatch`
                or a tuple (inputs, targets, mask[, doc_lengths]); without lengths one document per row
        step    the backend's step counter DURING the step (zero based: `Span.start_step - 1` for the
                first step of a window): the stochastic rounding scope and the routing are keyed by it
        lr      the rate the learner applied (None: the recipe's)"""
        batches = batch if isinstance(batch, list) else [batch]
        if len(batches) != self.accumulation:
            raise ValueError(f"one step is {self.accumulation} batch(es), {len(batches)} given")
        for b in batches:
            if hasattr(b, "inputs"):
                self.feed.push(b.inputs, b.targets, b.mask, b.doc_lengths)
            else:
                x, y, m = (_np(t) for t in b[:3])
                lens = b[3] if len(b) > 3 else tuple((int(x.shape[1]),) for _ in range(int(x.shape[0])))
                self.feed.push(x, y, m, lens)
        self._lr[0] = float(self.max_lr if lr is None else lr)
        be = self.backend
        be._steps = int(step)
        be._defer_step_log = True          # the step's record is read here, not printed
        t0 = time.perf_counter()
        applied = False
        for _ in range(len(batches)):
            res = self.attached.step()
            applied = bool(res.optimizer_applied)
            if res.status not in ("ready", "training"):
                raise RuntimeError(f"replay step ended {res.status}")
        if not applied or be._steps != int(step) + 1:
            raise RuntimeError("the batches of the step did not close an optimizer step")
        rec = be._pending_step_rec or {}
        be._pending_step_rec = None
        self._lr[0] = None
        self.stats["steps"] += 1
        self.stats["step_seconds"] += time.perf_counter() - t0
        return float(rec.get("loss", float("nan")))

    def eval_loss(self, pub: Sequence[Any], batches: Sequence, private: Any, *, step: int = 0) -> float:
        raise NotImplementedError("the loss probe is not offered by the run stack")

    # ---- the offer a learner builds -------------------------------------------------------------------
    def encode(self, fragment_id: int, snapshot: Mapping[str, Any], pub: Any, version: int, env: Any, *, node_id: int = REFERENCE_NODE_ID) -> Any:
        """The offer the learner's own builder (`TrunkLearner._build_offer`, on this stack's learner with the
        run's LearnerConfig) makes of a window that started from the reset state: a zero residual, the
        density the learner's envelope names (a home refuses another), the claimed steps and tokens.
        Returns (envelope, packets)."""
        import torch
        from mesh.runtime.trunk_syncer.density import DensityPolicy
        from mesh.runtime.trunk_syncer.learner import _EncodeJob, _Pending, _Slot

        learner = self.learner
        lay = self.layouts[int(fragment_id)]
        pub_flat = pub.to(learner._slots[int(fragment_id)].pub.dtype)
        digest = lay.digest(pub_flat)
        e_flat = torch.zeros(lay.numel, dtype=torch.float32)
        slot = _Slot(layout=lay, pub=pub_flat, version=int(version), digest=digest, e=e_flat)
        cfg = learner.cfg
        policy = None
        if cfg.density_policy:
            dens = {str(ln.cls): float(getattr(ln, "density", 0.0) or 0.0) for ln in env.lanes}
            rda = dens.get("rda") or float(getattr(env, "density", 0.0) or cfg.density_at(0))
            policy = DensityPolicy(int(getattr(env, "density_epoch", 0) or 0), int(version), float(rda), float(dens.get("avg") or rda))
        pend = _Pending(offer_id=f"spot-f{int(fragment_id)}-v{int(version)}", incarnation=1, version=int(version), step=0, created_at=0.0,
                        base_digest=digest)
        job = _EncodeJob(fragment_id=int(fragment_id), pending=pend, snapshot=dict(snapshot), step=0, c_tokens=int(env.c_tokens),
                         c_steps=int(env.c_steps), schedule_step=(int(version) * int(cfg.H) + int(cfg.global_step_offset) if cfg.schedule_by_version else 0),
                         density_policy=policy, nominal_tokens_per_step=int(getattr(env, "nominal_tokens_per_step", 0) or 0))
        keep = learner.node_id
        learner.node_id = int(node_id)
        try:
            with torch.no_grad():
                built = type(learner)._build_offer(learner, slot, pend, job, pub_flat, e_flat,
                                                   pre_scale={c: float(cfg.ef_beta) for c in ("rda", "avg")}, forced={}, term=int(getattr(env, "term", 1) or 1),
                                                   carried_pair=(0, 0))
        finally:
            learner.node_id = keep
        if built is None:
            raise ValueError("non-finite window")
        return built[0], built[1]


def _np(t: Any) -> Any:
    import numpy as np

    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _without_spot_learner_keys(run_object: Mapping[str, Any]) -> dict:
    """The run object for the REPLAY's own trunk adapter: the learner-side spot hooks (span log, state
    commitment, audit windows) belong to learners, not to the stack that replays them."""
    out = dict(run_object)
    ug = out.get("update_guards")
    if isinstance(ug, Mapping):
        out["update_guards"] = {k: v for k, v in ug.items() if k not in ("spot_state_commitment", "spot_data_span", "spot_audit_every", "spot_audit_steps", "spot_continuation")}
    return out


# ----------------------------------------------------------------------------------------------------
# the validator backend over a run stack
# ----------------------------------------------------------------------------------------------------

class RunSource:
    """What `RunReplay` asks, over a running fleet: `follower` (`spot_sources.PubFollower`: published
    versions, the beacons of record proofs, the accepted rows of records) and `corpus`
    (`spot_corpus.CorpusBlocks`: the tokens a signed span names)."""

    def __init__(self, stack: Any, follower: Any, corpus: Any) -> None:
        self.stack, self.follower, self.corpus = stack, follower, corpus
        self.recipe = stack.recipe

    def pub(self, fragment_id: int, version: int) -> Any:
        return self.follower.pub(int(fragment_id), int(version))

    def blocks_of(self, range_id: str) -> list:
        return self.corpus.blocks_of(str(range_id))

    def beacon(self, fragment_id: int, version: int) -> str | None:
        return self.follower.beacon(int(fragment_id), int(version))

    def last_accepted_base(self, node_id: int, incarnation: int, fragment_id: int, below_version: int) -> int | None:
        return self.follower.last_accepted_base(int(node_id), int(incarnation), int(fragment_id), int(below_version))

    def note_offer(self, node_id: int, fragment_id: int, base_version: int) -> None:
        return None

    def record(self, fragment_id: int, version: int) -> tuple:
        """(committed record, its update blob or None) as the follower read and verified it."""
        return self.follower.record(int(fragment_id), int(version))


class MemoryRunSource:
    """The same, held in memory (tests, the analysis of a kept run): `pubs[(fragment, version)]`,
    `grants[range id]` = the list of part token arrays, `beacons[(fragment, version)]`,
    `accepted[fragment]` = [(record version, node, incarnation), ...]."""

    def __init__(self, stack: Any) -> None:
        self.stack, self.recipe = stack, getattr(stack, "recipe", None)
        self.pubs: dict[tuple[int, int], Any] = {}
        self.grants: dict[str, list] = {}
        self.beacons: dict[tuple[int, int], str] = {}
        self.accepted: dict[int, list[tuple[int, int, int]]] = {}
        self.records: dict[tuple[int, int], tuple] = {}

    def record(self, fragment_id: int, version: int) -> tuple:
        from mesh.guards.spot_native import SourceUnavailable

        got = self.records.get((int(fragment_id), int(version)))
        if got is None:
            raise SourceUnavailable(f"committed_record_not_held:f{int(fragment_id)}")
        return got

    def pub(self, fragment_id: int, version: int) -> Any:
        from mesh.guards.spot_native import SourceUnavailable

        got = self.pubs.get((int(fragment_id), int(version)))
        if got is None:
            raise SourceUnavailable(f"published_version_not_held:f{int(fragment_id)}")
        return got

    def blocks_of(self, range_id: str) -> list:
        from mesh.guards.spot_native import SourceUnavailable

        got = self.grants.get(str(range_id))
        if got is None:
            raise SourceUnavailable("granted_tokens_unavailable")
        return got

    def beacon(self, fragment_id: int, version: int) -> str | None:
        return self.beacons.get((int(fragment_id), int(version)))

    def last_accepted_base(self, node_id: int, incarnation: int, fragment_id: int, below_version: int) -> int | None:
        # Standing follows admitted identity (node_id) across all incarnations so restarting as a fresh
        # incarnation cannot escape an owed audit window.
        got = [v - 1 for v, n, _i in self.accepted.get(int(fragment_id), ()) if n == int(node_id) and v - 1 < int(below_version)]
        return max(got) if got else None

    def note_offer(self, node_id: int, fragment_id: int, base_version: int) -> None:
        return None


class RunReplay:
    """The validator backend (`spot_validator.SpotValidator(backend=...)`) on a `RunStack`: `views`,
    `audit_status`, `replay`, `loss_probe`.

    It replays AUDIT WINDOWS (rule B of `spot_audit`) and nothing else: a unit that is not one is handed to
    `fallback` (e.g. the records-only `spot_native.NativeReplay`) or answered
    `could_not_replay: not_an_audit_window` (always with `audit_only`). One replay of a window serves every
    fragment of it (a cache of `max_windows`)."""

    name = "native"
    replays_debt = False
    replays_debt_from_reset = True

    def __init__(self, stack: RunStack, source: Any, *, sealed: Mapping[str, Any] | None = None, run_id: str | None = None,
                 audit_only: bool = False, fallback: Any = None, max_windows: int = 4, records_only_ppm: int | None = None,
                 chain_windows: Any = None, chain_follow_ppm: int = 1_000_000, expert_source: Any = None,
                 chain_grace_s: float = 240.0, chain_idle_s: float = 1200.0) -> None:
        self.stack, self.source = stack, source
        # The continuation (sealed spot_continuation; mesh/guards/spot_chain.py). `chain_windows`: None (no
        # continuation is followed) or [lo, hi]: after an audit window that matched, this validator goes on
        # replaying that learner for a number of fragment windows drawn from lo..hi with its own key (nobody
        # else can compute it), with probability `chain_follow_ppm` per anchor seen while it follows nobody.
        # One stack is one learner at a time: while it follows one, audit windows of others are not replayed.
        cw = chain_windows
        self.chain_windows = None if not cw else ((int(cw), int(cw)) if isinstance(cw, int) else (int(cw[0]), int(cw[1])))
        self.chain_follow_ppm = int(chain_follow_ppm)
        self.expert_source = expert_source
        self.chain: Any = None
        # A continuation ENDS: `chain_grace_s` after the first unit beyond its private limit was seen (units up
        # to the limit whose records commit late are still judged meanwhile), the same time after the learner
        # was seen to have anchored again, or when nothing of the learner was seen for `chain_idle_s`.
        self.chain_grace_s, self.chain_idle_s = float(chain_grace_s), float(chain_idle_s)
        self._private_key = b""
        self.chains: list[dict] = []
        ug = stack.run_object.get("update_guards") if sealed is None else sealed
        self.sealed = dict(ug or {})
        self.run_id = str(stack.run_object.get("run_id", "") if run_id is None else run_id)
        self.audit_only, self.fallback = bool(audit_only), fallback
        # Of the drawn units that are NOT audit windows, the share handed to `fallback` (the records-only
        # replay), chosen by the first 8 bytes of SHA-256(the unit's sample tag): the validator's own choice,
        # which no learner can compute. The others: `could_not_replay: not_replayed_capacity`.
        self.records_only_ppm = 0 if audit_only else (1_000_000 if records_only_ppm is None else max(0, min(1_000_000, int(records_only_ppm))))
        self._windows: "OrderedDict[tuple, dict]" = OrderedDict()
        self._max = max(1, int(max_windows))
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {"windows_replayed": 0, "window_cache_hits": 0, "replay_seconds": 0.0, "encode_seconds": 0.0,
                                      "steps_replayed": 0, "not_audit_windows": 0, "rule_mismatches": {},
                                      "chains_started": 0, "chain_units_judged": 0, "chain_units_deferred": 0, "chain_ends": {}}

    # ---- the continuation ---------------------------------------------------------------------------
    def set_private_key(self, key: bytes) -> None:
        self._private_key = bytes(key)

    def _draw(self, what: str, node: int, first_step: int) -> int:
        import hashlib
        import hmac

        msg = f"{what}|{self.run_id}|{int(node)}|{int(first_step)}".encode("utf-8")
        return int.from_bytes(hmac.new(self._private_key or b"\x00", msg, hashlib.sha256).digest()[:8], "big")

    def _end_chain(self, why: str) -> None:
        ch = self.chain
        if ch is None:
            return
        r = self.stats["chain_ends"]
        r[why] = r.get(why, 0) + 1
        self.chains.append({"node": ch.node, "first_step": ch.A, "limit": ch.limit, "reached": ch.pos, "journal_known_to": ch.logged, "ended": why,
                            **{k: int(v) for k, v in ch.stats.items()}})
        del self.chains[:-256]
        self.chain = None

    def _reap_chain(self) -> None:
        ch = self.chain
        if ch is None:
            return
        now = time.time()
        closing, again, last = getattr(ch, "closing", None), getattr(ch, "superseded", None), getattr(ch, "last_activity", now)
        if ch.ended:
            self._end_chain(str(ch.ended))
        elif closing is not None and now - closing > self.chain_grace_s:
            self._end_chain("private_limit_reached")
        elif again is not None and now - again > self.chain_grace_s:
            self._end_chain("the_learner_anchored_again")
        elif now - last > self.chain_idle_s:
            self._end_chain("nothing_seen_of_the_learner")

    def _maybe_start_chain(self, env: Any, span: Any, marker: Mapping[str, Any]) -> None:
        from mesh.guards.spot_chain import ChainReplay

        if self.chain_windows is None or self.chain is not None or not self.sealed.get("spot_continuation") or span.chain is None:
            return
        node, first = int(env.node_id), int(span.start_step)
        if self._draw("follow", node, first) % 1_000_000 >= self.chain_follow_ppm:
            return
        lo, hi = self.chain_windows
        k = lo + self._draw("windows", node, first) % (max(lo, hi) - lo + 1)
        H = int(self.stack.learner.cfg.H)
        self.chain = ChainReplay(self.stack, self.source, run_id=self.run_id, node_id=node, incarnation=int(env.incarnation), first_step=first,
                                 marker=span.audit, versions=marker["versions"], max_lr=self.stack.max_lr,
                                 expert_rows=list((span.chain or {}).get("v") or ()),
                                 limit_steps=int(span.steps) + k * H + H // 2, expert_source=self.expert_source)   # (half a window more: a window's offer is captured some steps after H, when its install came late)
        self.chain.windows = int(k)
        self.chain.last_activity = time.time()
        self._windows.clear()                       # the stack now belongs to the chain
        self.stats["chains_started"] += 1
        self.chain.feed(env, span)
        for e2, s2 in list(self.__dict__.get("_recent_envs", {}).values()):
            if int(e2.node_id) == node and int(s2.chain["a"]) == first:
                self.chain.feed(e2, s2)

    def note_envelope(self, env: Any) -> None:
        """An accepted offer of some learner, seen in a request (judged or not): its journal segment, if it
        is the followed learner's."""
        from mesh.guards import spot_span as SP

        ch = self.chain
        if self.chain_windows is None or (ch is not None and str(env.offer_id) in ch.seen):
            return
        try:
            span = SP.span_of(env)
        except SP.SpanError:
            return
        if span is None or span.chain is None:
            return
        recent = self.__dict__.setdefault("_recent_envs", OrderedDict())
        recent[str(env.offer_id)] = (env, span)       # headers only; a chain started later reads its learner's from here
        while len(recent) > 4096:
            recent.popitem(last=False)
        if ch is not None and int(env.node_id) == ch.node:
            ch.last_activity = time.time()
            if int(span.chain["a"]) > ch.A and getattr(ch, "superseded", None) is None:
                ch.superseded = time.time()         # the learner anchored again: this continuation has its last steps
            ch.feed(env, span)
        self._reap_chain()

    def chain_node(self) -> int | None:
        self._reap_chain()
        return self.chain.node if self.chain is not None else None

    def end_chain(self, why: str) -> None:
        self._end_chain(str(why))

    def _chain_unit(self, env: Any, span: Any) -> dict[str, Any]:
        """The replay of one unit of the followed learner: its offer as the chain's replay built it."""
        from mesh.guards import spot_audit as A
        from mesh.guards.spot_chain import ChainInconsistent, Defer
        from mesh.guards.spot_validator import CouldNotReplay

        ch = self.chain
        try:
            r_env, packets = ch.offer_for(env, span)
        except Defer:
            self.stats["chain_units_deferred"] += 1
            raise
        except ChainInconsistent as exc:
            self._end_chain(f"mismatch:{exc}")
            raise A.AuditMismatch(str(exc)) from None
        except CouldNotReplay as exc:
            if ch.ended:
                self._end_chain(str(ch.ended))
            elif str(exc).startswith("beyond_") and getattr(ch, "closing", None) is None:
                ch.closing = time.time()            # the first unit beyond the private limit: the chain ends a grace later
            raise
        self.stats["chain_units_judged"] += 1
        ch.last_activity = time.time()
        out: dict[str, Any] = {"__node_id__": int(ch.node)}
        for ln in r_env.lanes:
            out[ln.cls] = (packets[(ln.cls, "fresh")], float(ln.g_norm), str(ln.fresh_cid))
            debt = packets.get((ln.cls, "debt"))
            if debt and ln.debt_cid:
                out[f"{ln.cls}.debt"] = (packets[(ln.cls, "fresh")], debt, str(ln.fresh_cid), str(ln.debt_cid))
        return out

    def views(self, fragment_id: int) -> dict[str, Any]:
        from mesh.runtime.trunk_syncer.merge import class_views

        cfg = self.stack.learner.cfg
        return class_views(self.stack.layouts[int(fragment_id)], block_size=int(cfg.block_size), value_bits=int(cfg.value_bits))

    def audit_status(self, unit: Mapping[str, Any], env: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """`spot_audit.judge_audit` of the unit with this backend's records (beacons, accepted rows)."""
        from mesh.guards import spot_audit as A

        src = self.source
        node, inc = int(env.node_id), int(getattr(env, "incarnation", unit.get("incarnation", 1)) or 1)

        def beacon_of(f: int, v: int) -> str | None:
            # the unit's own record: the home said its beacon in the request
            if body is not None and int(f) == int(env.fragment_id) and int(v) == int(body.get("record_version", -1)) and body.get("beacon"):
                return str(body["beacon"])
            fn = getattr(src, "beacon", None)
            return fn(f, v) if callable(fn) else None

        last_fn = getattr(src, "last_accepted_base", None)
        return A.judge_audit(self.sealed, self.run_id, env, n_fragments=len(self.stack.layouts), router_fragments=self.stack.router_fragments,
                             beacon_of=beacon_of,
                             last_accepted_base=((lambda f, below: last_fn(node, inc, f, below)) if callable(last_fn) else None))

    # ---- one window ---------------------------------------------------------------------------------
    def _window(self, env: Any, span: Any, marker: Mapping[str, Any]) -> dict:
        import math

        from mesh.guards import spot_audit as A
        from mesh.guards import spot_span as SP
        from mesh.guards.spot_native import SourceUnavailable
        from mesh.guards.spot_validator import CouldNotReplay

        st, src = self.stack, self.source
        fid = int(env.fragment_id)
        key = (int(env.node_id), int(span.start_step), int(span.steps), str(span.digest), tuple(span.audit))
        hit = self._windows.get(key)
        if hit is not None:
            self.stats["window_cache_hits"] += 1
            self._windows.move_to_end(key)
            return hit
        xrows = list((span.chain or {}).get("v") or ()) if span.chain is not None and int(span.chain["a"]) == int(span.start_step) else []
        if self.expert_source is None:
            if int(marker["experts"]) != A.expert_digest(st.genesis_experts):
                raise CouldNotReplay("expert_versions_not_followed")
        else:
            # expert state followed (mesh/guards/spot_experts.py): the versions the learner held at the reset are in
            # the anchor's segment; the marker's digest is over all of them
            from mesh.guards import spot_experts as SX
            if int(marker["experts"]) != A.expert_digest(SX.full_versions(st, xrows)):
                if int(marker["experts"]) != A.expert_digest(st.genesis_experts) and not xrows:
                    raise CouldNotReplay("expert_versions_not_said_by_the_offer")
                raise A.AuditMismatch("expert_rows_differ_from_the_marker")
        versions = [int(v) for v in marker["versions"]]
        try:
            pubs = [src.pub(g, versions[g]) for g in range(len(st.layouts))]
        except SourceUnavailable as exc:
            raise CouldNotReplay(str(exc)) from None
        digests = [str(st.layouts[g].digest(pubs[g])) for g in range(len(st.layouts))]
        if digests[fid] != str(env.base_digest):
            raise CouldNotReplay("published_version_differs_from_the_offers_signed_base_digest")
        root = str(getattr(env, "state_root", "") or "")
        if self.sealed.get("spot_state_commitment") or root:
            want = A.reset_root(self.run_id, int(env.node_id), int(env.incarnation), int(span.start_step), versions, digests, int(marker["experts"]))
            if root != want:
                raise A.AuditMismatch("audit_reset_root_differs")
        rates = [rate_of(bits) for bits, n in span.rates for _ in range(int(n))]
        if len(rates) != int(span.steps) or any((not math.isfinite(r)) or r <= 0.0 or r > st.max_lr for r in rates):
            raise A.AuditMismatch("audit_rate_above_sealed_peak")
        try:
            batches = SP.pack_span(span, src.blocks_of)
        except SP.SpanError as exc:
            raise A.AuditMismatch(str(exc)) from None
        except SourceUnavailable as exc:
            raise CouldNotReplay(str(exc)) from None
        except Exception as exc:  # noqa: BLE001 - a corpus server that does not answer strikes nobody
            raise CouldNotReplay(f"granted_tokens_unavailable:{type(exc).__name__}:{str(exc)[:80]}") from None
        acc = int(st.accumulation)
        if len(batches) != int(span.steps) * acc:
            raise A.AuditMismatch("span_batches_per_step_differ")
        t0 = time.perf_counter()
        with self._lock:
            st.reset_to(pubs)
            try:
                if self.expert_source is not None:
                    self.expert_source.reset(st, xrows)
                for i in range(int(span.steps)):
                    t = int(span.start_step) + i
                    ev = [tuple(row[1:]) for row in ((span.chain or {}).get("k") or ()) if int(row[0]) == t - 1] if self.expert_source is not None else []
                    if ev:
                        self.expert_source.install(st, ev, after_step=t - 1)
                    cap = [(int(r[1]), int(r[2])) for r in ((span.chain or {}).get("e") or ()) if int(r[0]) == t - 1] if self.expert_source is not None else []
                    if cap:
                        self.expert_source.capture(st, cap, step=t - 1)      # the heads the learner copied as evidence after step t-1
                    st.train_step(list(batches[i * acc:(i + 1) * acc]), t - 1, lr=rates[i])
            except SourceUnavailable as exc:
                raise CouldNotReplay(str(exc)) from None
            snaps = {g: st.snapshot_fragment(g) for g in range(len(st.layouts)) if g not in st.router_fragments}
        self.stats["replay_seconds"] += time.perf_counter() - t0
        self.stats["windows_replayed"] += 1
        self.stats["steps_replayed"] += int(span.steps)
        got = {"pubs": pubs, "snaps": snaps, "versions": versions, "offers": {}}
        self._windows[key] = got
        while len(self._windows) > self._max:
            self._windows.popitem(last=False)
        return got

    def replay(self, unit: Mapping[str, Any], env: Any, body: Mapping[str, Any], *, debt_density: Any = None, control: bool = False) -> dict[str, Any]:
        from mesh.guards import spot_audit as A
        from mesh.guards import spot_span as SP
        from mesh.guards.spot_validator import CouldNotReplay

        aud = self.audit_status(unit, env, body)
        self._reap_chain()
        ch = self.chain
        if ch is not None and int(env.node_id) == ch.node and aud.get("status") in ("audit", "chain"):
            span = SP.span_of(env)
            if span is not None and span.chain is not None and int(span.chain["a"]) == ch.A:
                return self._chain_unit(env, span)          # the followed learner's anchor and what follows it
            if aud.get("status") == "audit" and span is not None and int(span.start_step) > ch.A:
                # the followed learner anchored again: this unit is judged (and may be followed) once the old
                # continuation has ended; the stack is the old one's until then
                from mesh.guards.spot_chain import Defer
                if getattr(ch, "superseded", None) is None:
                    ch.superseded = time.time()
                self._reap_chain()
                if self.chain is not None:
                    raise Defer(str(env.offer_id))
        if aud.get("status") == "chain":
            raise CouldNotReplay("not_followed_by_this_validator")
        if self.chain is not None and aud.get("status") == "audit":
            raise CouldNotReplay("this_validator_follows_another_continuation")
        if aud.get("status") != "audit":
            self.stats["not_audit_windows"] += 1
            if self.records_only_ppm <= 0:
                raise CouldNotReplay("not_an_audit_window")
            import hashlib
            tag = str(unit.get("sample_tag") or unit.get("offer_id") or "")
            draw = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
            if draw >= (self.records_only_ppm * (1 << 64)) // 1_000_000:
                raise CouldNotReplay("not_replayed_capacity")
            if self.fallback is None:
                raise CouldNotReplay("records_only_replay_not_built_on_the_run_stack")
            return self.fallback.replay(unit, env, body, debt_density=debt_density, control=control)
        if control:
            raise CouldNotReplay("an_audit_window_has_no_control_replay")
        span = SP.span_of(env)
        marker = A.unpack_marker(span.audit, len(self.stack.layouts))
        fid = int(env.fragment_id)
        try:
            win = self._window(env, span, marker)
        except A.AuditMismatch as exc:
            r = self.stats["rule_mismatches"]
            r[str(exc)] = r.get(str(exc), 0) + 1
            raise
        self._pending_chain = (env, span, marker)       # `after_verdict` starts a continuation if this unit matched
        off = win["offers"].get(fid)
        if off is None:
            t0 = time.perf_counter()
            try:
                off = self.stack.encode(fid, win["snaps"][fid], win["pubs"][fid], int(env.version), env)
            except ValueError as exc:
                raise CouldNotReplay(f"replay_not_finite:{exc}") from None
            self.stats["encode_seconds"] += time.perf_counter() - t0
            win["offers"][fid] = off
        r_env, packets = off
        out: dict[str, Any] = {}
        for ln in r_env.lanes:
            out[ln.cls] = (packets[(ln.cls, "fresh")], float(ln.g_norm), str(ln.fresh_cid))
            debt = packets.get((ln.cls, "debt"))
            if debt and ln.debt_cid and debt_density and ln.cls in debt_density:
                out[f"{ln.cls}.debt"] = (packets[(ln.cls, "fresh")], debt, str(ln.fresh_cid), str(ln.debt_cid))
        return out

    def loss_probe(self, unit: Mapping[str, Any], env: Any, lanes: Mapping[str, Any]) -> int | None:
        return None

    def after_verdict(self, env: Any, result: str) -> None:
        """Called by the validator with the result of the unit just judged: an audit window that matched may
        open a continuation; a followed learner's mismatch ends its continuation (one verdict, not one a window)."""
        pend, self._pending_chain = getattr(self, "_pending_chain", None), None
        if result == "match" and pend is not None and pend[0] is env:
            self._maybe_start_chain(*pend)
        elif result == "mismatch" and self.chain is not None and int(env.node_id) == self.chain.node:
            self._end_chain("mismatch")


def load_export_meta(work_dir: str | os.PathLike, info: Mapping[str, Any] | None = None) -> dict:
    work = Path(work_dir)
    for cand in ((info or {}).get("export_meta_path"), work / "export" / "export_meta.json", work / "export_meta.json"):
        if cand and Path(cand).is_file():
            return json.loads(Path(cand).read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no export_meta.json under {work} (the launch kit writes <work>/export/export_meta.json)")


def fleet_stack_and_source(*, run_object: Mapping[str, Any], info: Mapping[str, Any] | None = None, work_dir: str, participant_id: str = "",
                           composer_id: int | None = None, objects_dir: str = "", check_trunk_genesis: bool = True,
                           microbatch_rows: int | None = None, **_options: Any):
    """(stack, make_source) for the validator process over a run's work directory as the launch kit writes
    it: `<work>/export/export_meta.json` (its `objects_dir`, entries and class templates), `<work>/trunk_genesis/`
    (the layouts of the construction are checked against its manifest). `make_source(follower=, corpus=)`
    gives the source `RunReplay` reads. Options it knows: `participant_id` / `composer_id` (whose construction;
    default: the class template with the first non-owner composer id), `objects_dir`, `check_trunk_genesis`,
    `microbatch_rows` (the learners' launch value when the run object does not seal one: the stochastic
    rounding scope is keyed by the microbatch index, so it must be the learners')."""
    work = Path(work_dir).resolve()
    meta = load_export_meta(work, info)
    local_objs = work / "export" / "objects"
    objs = objects_dir or (str(local_objs) if local_objs.is_dir() else (meta.get("objects_dir") or str(local_objs)))
    genesis = work / "trunk_genesis"
    scratch = work / "spot_validator"
    scratch.mkdir(parents=True, exist_ok=True)
    stack = RunStack(run_object, objs, meta, participant_id=participant_id, composer_id=composer_id, microbatch_rows=microbatch_rows,
                     trunk_genesis_dir=(genesis if (check_trunk_genesis and (genesis / "manifest.json").is_file()) else None), scratch=scratch)

    def make_source(*, follower: Any, corpus: Any) -> RunSource:
        return RunSource(stack, follower, corpus)

    return stack, make_source
