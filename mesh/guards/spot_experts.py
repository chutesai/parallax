"""Expert state followed: the replay of an audit window and of its continuation on a fleet whose experts move.

Sealed `update_guards.spot_continuation` on a run whose `legacy_trunk_home.expert_lane` is on. PROOF-ONLY.
Nothing here is validation of the fleet's math; the expert lane itself (what a learner sends as evidence,
what an owner host folds) is NOT judged here: this module only makes the TRUNK replay exact while experts move.

WHAT A LEARNER'S STEP READS OF THE EXPERT LANE (mesh/model/federated_relora.py), and who writes it between steps:

  the expert bank (ternary codes, scales, carry)       an install of a published version       signed, replayed
  the adapter rows up_A/up_B/dn_A/dn_B                  the learner's own optimizer step        replayed (the step)
  the adapter ANCHORS (the forward subtracts them)      an install that CONSUMED the learner's  signed twice, replayed:
                                                        own evidence (`anchor_rows_from_        the capture when it is
                                                        snapshot`: anchors := the head as it    made (`note_evidence`),
                                                        was when that row was captured)         its step on the install;
                                                                                                a break where the step is
                                                                                                not known (`own_evidence_
                                                                                                consumed`)
  the adapter optimizer's moments, per expert steps,    a restart carried by an install         NOT replayed: break
  re-warm lengths                                       (`_execute_restart`: the re-seeded     (`expert_restart_at_an_
                                                        head depends on the composer id)        install`)
  the same, and the head                                a head reset the learner makes alone    break (`expert_head_
                                                        (refused rows, a wrong-base repair)     reset_locally`)
  the frozen mask                                       an orphan freeze / thaw                 break (`expert_freeze_
                                                                                                changed`)
  a live control of the adapter rate or accumulation    an operator's control message           break (`expert_live_
                                                                                                control`)
  the per step assignment counters                      the forward itself                      replayed (the step)

Capturing evidence (a copy of the head) and sending it change nothing the next step reads; only the install
that consumed it does. WHEN a row is captured is not a function of the step (`controller._capture_due`: the
publisher's backlog, pending keys, the reset marker's gate, wall-clock byte buckets decide), so the learner
signs every capture at the boundary it is made (after step s, before step s+1; the head is copied with
`pack_factor_rows`), the replay copies the same heads at the same boundaries (`ExpertSource.capture`), and the
install that consumed a row names the step of its capture: the replay then calls the tree's own
`anchor_rows_from_snapshot` with the head it kept for that step. Not known to the learner, hence a break: a
row captured before the journal's anchor or outside the controller's capture phase, a box row, a row under
delta wire semantics (`anchor_rows_from_reconstructed`), `anchor_rows` itself. A version that changed without an install this module saw is a break as well
(`expert_version_changed_outside_an_install`), as is a key installed twice at one boundary or a version that
went back. A break invalidates an open audit window too.

THE DEFINED RESET STATE (`reset_local`, the SAME function on the learner and on the replay stack): the bank
and its versions as held; every other piece of expert-side state the step reads as on a fresh learner that
just installed them and has sent nothing:
  the model's tensors outside the trunk (adapter rows, router bias, readiness)   := the fresh copy (`fresh["model"]`)
  every head                                           `coordinator._reset_wrong_base_adapters` (the tree's
                                                       own head discard: B := 0, anchors := the head, counts,
                                                       per expert optimizer state, the wire reference
                                                       invalidated and `anchor_reset` armed so the owner host
                                                       zeroes its stored anchor before it consumes the next row)
  the adapter optimizer                                := the fresh copy (`load_state_dict`)
  the assignment counters                              := the fresh copy; the anchor totals := the totals
  the epoch of each head                               := the base version held
  evidence rows already copied from the old heads      forgotten (`bridge.discard_local_snapshot`)
A learner with a frozen, quarantined or half reset expert cannot be put into this state: `ExpertsNotResettable`.

THE VALIDATOR. `ExpertStore` holds every published version it saw as ONE self-contained full frame per
(layer, expert, version), bounded per key; it reads the relays as the tree's `RelayFollower` does
(`SyncExperts`, which asks no identity of a reader) and accepts a frame only with the slot holder's signed
statement under a validator-signed owner host map (`expert_owner_hosts.verify_version_head`: the learner's
check). `ExpertSource` puts the replay stack's bank at exactly the versions a learner signed and applies each
signed install through the bridge's own `prepare_artifact` / `apply_receiver_state`, the controller's own
`_activation_bookkeeping` and the adapter's own `_refresh_updated_experts`. A version the store does not hold
is `could_not_replay` (`SourceUnavailable`), never a strike.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_SIDES: dict[int, "Side"] = {}


class ExpertsNotResettable(RuntimeError):
    """The learner's expert side cannot be put into the defined reset state now (the message says why)."""


def enabled(run_object: Mapping[str, Any] | None) -> bool:
    if not isinstance(run_object, Mapping):
        return False
    ug = run_object.get("update_guards")
    lth = run_object.get("legacy_trunk_home")
    return bool(isinstance(ug, Mapping) and ug.get("spot_continuation") and isinstance(lth, Mapping) and lth.get("expert_lane"))


class Side:
    """The expert-side objects of one learner (or of one replay stack), found once."""

    def __init__(self, bindings: Any) -> None:
        from mesh.runtime.legacy_expert_binding import _unwrap_spark_expert_components

        _native, self.bindings, self.coordinator, self.bridge = _unwrap_spark_expert_components(bindings)
        self.expert_adapter: Any = None
        self.controller: Any = None
        self.trunk_adapter: Any = None
        self.note: Callable | None = None
        self.quiet = 0                 # inside this module's own reset
        self.in_install = 0
        self._acks = 0
        self._restarts = 0
        self.last_versions: list | None = None
        self.last_masks: list | None = None
        self.capture_step: int | None = None       # inside the controller's capture phase of this boundary
        self.captures: dict[tuple[int, int], list] = {}     # learner: (runtime, expert) -> [(snapshot rows, step | None)]
        self._ack_steps: dict[tuple[int, int], int] = {}
        self.held: dict[tuple[int, int], list] = {}         # replay: (layer, expert) -> [(step, rows, totals)]
        self.held_steps: dict[tuple[int, int], set] = {}
        self.wrapped = False
        self.dirty = True
        self.stats: dict[str, Any] = {"installs_noted": 0, "resets": 0, "breaks": {}}

    def runtimes(self) -> list:
        return list(self.coordinator.runtimes)

    def versions(self) -> list:
        return [(rt.base_versions.clone(), rt.scale_versions.clone()) for rt in self.runtimes()]

    # ---- learner: a break -------------------------------------------------------------------------
    def brk(self, reason: str) -> None:
        r = self.stats["breaks"]
        r[reason] = r.get(reason, 0) + 1
        aw = getattr(getattr(self.trunk_adapter, "learner", None), "audit_windows", None)
        if aw is None:
            return
        w = aw.window
        if w is not None:
            w["valid"] = False
            w.setdefault("broken", reason)
        if aw.journal is not None:
            aw.journal.brk(reason)


def learner_side(bindings: Any) -> Side | None:
    return _SIDES.get(id(bindings))


def _side(bindings: Any) -> Side:
    got = _SIDES.get(id(bindings))
    if got is None:
        got = _SIDES[id(bindings)] = Side(bindings)
    return got


# ====================================================================================================
# the learner
# ====================================================================================================

def on_expert_adapter(adapter: Any, run_object: Mapping[str, Any] | None) -> None:
    """The one hook of mesh/runtime/legacy_expert_binding.py. Key not sealed: nothing."""
    if not enabled(run_object):
        return None
    side = _side(adapter._bindings)
    side.expert_adapter, side.controller = adapter, adapter.controller
    _wrap_learner(side)
    return None


def attach_learner(trunk_adapter: Any, expert_adapter_or_bindings: Any, note: Callable) -> Side | None:
    """`note(after_step, layer, expert, base version, scale version, checksum16)` for every expert version this
    learner installs at a step boundary, in the order installed (`spot_chain.Journal.note_expert`). Returns
    None when the learner has no expert lane registered by the hook (yet): call again at the reset."""
    bindings = getattr(expert_adapter_or_bindings, "_bindings", expert_adapter_or_bindings)
    side = _SIDES.get(id(bindings))
    if side is None or side.expert_adapter is None:
        return None
    side.trunk_adapter, side.note = trunk_adapter, note
    _wrap_learner(side)
    return side


def _wrap_learner(side: Side) -> None:
    if side.wrapped or side.controller is None:
        return
    side.wrapped = True
    ctl, coord, bridge = side.controller, side.coordinator, side.bridge
    o_activate = ctl._activate_ready_state

    def activate(completed_step):  # noqa: ANN001  (trainer thread, inside the backend's safe point)
        before = side.versions()
        if side.last_versions is not None and not side.quiet:
            if any(not (a[0].equal(b[0]) and a[1].equal(b[1])) for a, b in zip(before, side.last_versions)):
                side.brk("expert_version_changed_outside_an_install")
        side.in_install += 1
        side._acks = side._restarts = 0
        side._ack_steps = {}
        try:
            out = o_activate(completed_step)
        finally:
            side.in_install -= 1
        after = side.versions()
        side.last_versions = after
        masks = [(rt.frozen_experts | rt.quarantined_experts).clone() for rt in side.runtimes()]
        if side.last_masks is not None and any(not a.equal(b) for a, b in zip(masks, side.last_masks)):
            side.brk("expert_freeze_changed")            # a quarantine of the recovery code, a freeze: the step's mask
        side.last_masks = masks
        rows, seen = [], set()
        for m in out or ():
            try:
                r, e, rt = bridge._runtime_for(m.key)
            except Exception:  # noqa: BLE001
                side.brk("expert_install_of_an_unknown_key")
                continue
            if (r, e) in seen:
                side.brk("expert_installed_twice_at_one_boundary")
            seen.add((r, e))
            if int(m.new_version) != int(after[r][0][e]) or int(m.new_version) <= int(before[r][0][e]):
                side.brk("expert_version_went_back_or_was_overtaken")
            row = (int(completed_step), int(rt.layer_ordinal), int(e), int(m.new_version), int(after[r][1][e]), str(m.new_checksum)[:16])
            rows.append(row + ((int(side._ack_steps[(r, e)]),) if (r, e) in side._ack_steps else ()))
        changed = {(r, e) for r in range(len(after)) for e in (after[r][0] != before[r][0]).nonzero().flatten().tolist()}
        changed |= {(r, e) for r in range(len(after)) for e in (after[r][1] != before[r][1]).nonzero().flatten().tolist()}
        if changed - seen:
            side.brk("expert_version_changed_outside_an_install")
        if side._acks or set(side._ack_steps) - seen:
            side.brk("own_evidence_consumed")          # consumed, and the step of its capture is not one the journal holds
        if side._restarts:
            side.brk("expert_restart_at_an_install")
        if side.note is not None:
            for row in rows:
                side.note(*row)
                side.stats["installs_noted"] += 1
        return out

    ctl._activate_ready_state = activate

    def guard(obj: Any, name: str, reason: str, counter: str | None = None) -> None:
        orig = getattr(obj, name, None)
        if not callable(orig):
            return

        def wrapped(*a, **kw):  # noqa: ANN001
            if side.quiet:
                pass
            elif side.in_install and counter:
                setattr(side, counter, getattr(side, counter) + 1)      # judged when the install returns
            else:
                side.brk(reason)
            return orig(*a, **kw)

        setattr(obj, name, wrapped)

    def journal():
        aw = getattr(getattr(side.trunk_adapter, "learner", None), "audit_windows", None)
        return getattr(aw, "journal", None)

    def captured(snap):  # noqa: ANN001  (one evidence row was just copied from the head)
        j, step = journal(), side.capture_step
        known = (step is not None and not side.quiet and j is not None and j.broken is None and j.A is not None and int(step) >= int(j.A) - 1
                 and not getattr(snap, "box_participants", ()) and callable(getattr(j, "note_evidence", None)))
        held = side.captures.setdefault((int(snap.runtime_index), int(snap.expert_id)), [])
        held.append((snap.factor_rows, int(step) if known else None))
        del held[:-8]
        if known:
            j.note_evidence(int(step), int(snap.key.layer_index), int(snap.expert_id))
            side.stats["captures_noted"] = int(side.stats.get("captures_noted", 0)) + 1
        else:
            side.stats["captures_not_noted"] = int(side.stats.get("captures_not_noted", 0)) + 1

    for name in ("_capture_due", "_capture_due_batched"):
        o_due = getattr(ctl, name, None)
        if callable(o_due):
            def due(completed_step, *a, _o=o_due, **kw):  # noqa: ANN001
                prev, side.capture_step = side.capture_step, int(completed_step)
                try:
                    return _o(completed_step, *a, **kw)
                finally:
                    side.capture_step = prev

            setattr(ctl, name, due)
    o_one, o_many = bridge.capture_local_head, getattr(bridge, "capture_local_heads", None)

    def capture_local_head(*a, **kw):  # noqa: ANN001
        snap = o_one(*a, **kw)
        captured(snap)
        return snap

    bridge.capture_local_head = capture_local_head
    if callable(o_many):
        def capture_local_heads(*a, **kw):  # noqa: ANN001
            snaps = o_many(*a, **kw)
            for snap in snaps:
                captured(snap)
            return snaps

        bridge.capture_local_heads = capture_local_heads

    for r, rt in enumerate(side.runtimes()):
        for name in ("anchor_rows", "anchor_rows_from_reconstructed"):
            guard(rt, name, "own_evidence_consumed", "_acks")
        o_ack = rt.anchor_rows_from_snapshot

        def ack(expert_ids, factor_rows, *a, _o=o_ack, _r=r, **kw):  # noqa: ANN001
            if not side.quiet:
                step = None
                if side.in_install and len(expert_ids) == 1:
                    step = next((c for rows, c in side.captures.get((_r, int(expert_ids[0])), ()) if rows is factor_rows), None)
                j = journal()
                if step is None or j is None or j.A is None or int(step) < int(j.A) - 1:
                    if side.in_install:
                        side._acks += 1
                    else:
                        side.brk("own_evidence_consumed")
                else:
                    side._ack_steps[(_r, int(expert_ids[0]))] = int(step)
                    side.stats["own_rows_consumed"] = int(side.stats.get("own_rows_consumed", 0)) + 1
            return _o(expert_ids, factor_rows, *a, **kw)

        rt.anchor_rows_from_snapshot = ack
        guard(rt, "reset_rows", "expert_head_reset_locally", "_restarts")
        guard(rt, "freeze_experts", "expert_freeze_changed")
        guard(rt, "unfreeze_experts", "expert_freeze_changed")
    guard(coord, "_reset_wrong_base_adapters", "expert_head_reset_locally", "_restarts")
    o_accum = getattr(coord, "set_live_accum", None)
    if callable(o_accum):
        def set_live_accum(*a, **kw):  # noqa: ANN001
            out = o_accum(*a, **kw)
            # the replay stack runs at the sealed reference accumulation: any other live value changes the
            # adapters' re-warm length, which the step reads
            if out is not None and int(out.get("accum", 0)) != int(out.get("accum_ref", 0)) and not side.quiet:
                side.brk("expert_live_control")
            return out

        coord.set_live_accum = set_live_accum
    opt = getattr(coord, "optimizer", None)
    o_ratio = getattr(opt, "set_adapter_lr_ratio", None)
    if callable(o_ratio):
        def set_adapter_lr_ratio(*a, **kw):  # noqa: ANN001
            before = float(opt.effective_adapter_lr_ratio())
            out = o_ratio(*a, **kw)
            if float(opt.effective_adapter_lr_ratio()) != before and not side.quiet:
                side.brk("expert_live_control")
            return out

        opt.set_adapter_lr_ratio = set_adapter_lr_ratio


def _resettable(coord: Any) -> None:
    for rt in coord.runtimes:
        if bool(rt.frozen_experts.any()) or bool(rt.quarantined_experts.any()):
            raise ExpertsNotResettable("an expert is frozen or quarantined")
        if getattr(rt, "drain_frozen", None) or getattr(rt, "reset_incomplete", None):
            raise ExpertsNotResettable("an expert is draining or half reset")
        pending = getattr(rt, "ga_pending_count", None)
        if callable(pending) and int(pending()):
            raise ExpertsNotResettable("a head waits for a gradient-aligned reseed")


def resettable(bindings: Any) -> str:
    """'' when `reset_local` can be performed now, else why not (asked BEFORE the trunk side is reset)."""
    from mesh.runtime.legacy_trunk_binding import _spark_coordinator

    try:
        _resettable(_spark_coordinator(bindings))
    except ExpertsNotResettable as exc:
        return str(exc)
    return ""


def full_versions(stack: Any, rows: Sequence[Sequence[Any]]) -> list[tuple[int, int, int, int]]:
    """(layer, expert, base version, scale version) of EVERY expert of a stack whose bank is at `rows` and as
    built elsewhere, in the order of `spot_stack.expert_versions`: what the marker's expert digest is over."""
    want = {(int(l), int(e)): (int(b), int(s)) for l, e, b, s, _c in rows}
    return [(int(l), int(e)) + want.get((int(l), int(e)), (int(b), int(s))) for l, e, b, s in stack.genesis_experts]


def reset_local(bindings: Any, fresh: Mapping[str, Any]) -> list[tuple[int, int, int, int, str]]:
    """THE DEFINED RESET STATE of the expert side (module docstring), on the learner at its audit reset and on
    the replay stack after its bank was put at the learner's versions. Trainer thread, optimizer boundary.
    Returns (layer, expert, base version, scale version, checksum16) of every expert not at its fresh version."""
    import torch
    from mesh.guards.spot_stack import _adapter_optimizer
    from mesh.model.federated_relora import _FoldItem

    side = _SIDES.get(id(bindings))
    coord = side.coordinator if side is not None else __import__("mesh.runtime.legacy_trunk_binding", fromlist=["_spark_coordinator"])._spark_coordinator(bindings)
    _resettable(coord)
    if side is not None:
        side.quiet += 1
    try:
        with torch.no_grad():
            bindings.model.load_state_dict({k: v.clone() for k, v in fresh["model"].items()}, strict=False)
            # evidence rows copied from the heads that are being discarded: forgotten with the tree's own call
            # (a row of the old head consumed after this reset then installs without an acknowledgement:
            # `prepare_artifact` takes the install and invalidates the wire reference)
            bridge = side.bridge if side is not None else None
            if bridge is not None and hasattr(bridge, "_snapshots"):
                with bridge._snapshot_lock:
                    old_rows = [snap for _k, snap in tuple(bridge._snapshots.items())]
                for snap in old_rows:
                    bridge.discard_local_snapshot(snap)
            with contextlib.redirect_stdout(io.StringIO()):
                for r, rt in enumerate(coord.runtimes):
                    for e in range(int(rt.n_experts)):
                        coord._reset_wrong_base_adapters(_FoldItem(r, e))
            ad = _adapter_optimizer(bindings)
            if ad is not None and fresh.get("adapter_optimizer") is not None:
                ad.load_state_dict(copy.deepcopy(fresh["adapter_optimizer"]))
            for rt, (a, b, c) in zip(coord.runtimes, fresh["counts"]):
                rt.assignment_counts.copy_(a)
                rt.total_assignment_counts.copy_(b)
                rt.step_assignment_counts.copy_(c)
                rt.anchor_total_assignment_counts.copy_(rt.total_assignment_counts)
                rt.sync_capture_count_pin(list(range(int(rt.n_experts))))
                rt.epochs.copy_(rt.base_versions.to(device=rt.epochs.device, dtype=rt.epochs.dtype))
        bindings.zero_grad()
        bindings.refresh_execution()
    finally:
        if side is not None:
            side.quiet -= 1
    if side is not None:
        side.last_versions = side.versions()
        side.stats["resets"] += 1
        side.held.clear()               # (the replay stack) heads kept for captures before this reset belong to no chain
        side.held_steps.clear()
        for rows in side.captures.values():      # (the learner) a row captured before this reset has no step the new journal holds
            rows[:] = [(t, None) for t, _c in rows]
    return held_rows(bindings, fresh["experts"])


def held_rows(bindings: Any, fresh_experts: Sequence[Sequence[int]]) -> list[tuple[int, int, int, int, str]]:
    """The rows of every expert whose (base version, scale version) is not the fresh one, sorted."""
    from mesh.runtime.legacy_expert_binding import _unwrap_spark_expert_components

    _n, _b, coord, bridge = _unwrap_spark_expert_components(bindings)
    genesis = {(int(l), int(e)): (int(b), int(s)) for l, e, b, s in fresh_experts}
    rows = []
    for r, rt in enumerate(coord.runtimes):
        layer = int(rt.layer_ordinal)
        for e in range(int(rt.n_experts)):
            now = (int(rt.base_versions[e]), int(rt.scale_versions[e]))
            if now != genesis.get((layer, e)):
                st = bridge.read_authoritative_state(runtime_index=r, expert_id=e)
                rows.append((layer, int(e), now[0], now[1], str(st.checksum)[:16]))
    return sorted(rows)


# ====================================================================================================
# the validator: the published versions
# ====================================================================================================

def _wire_key(layer: int, expert: int) -> str:
    return f"moe{int(layer)}.expert{int(expert)}"


def _of_wire_key(wk: str) -> tuple[int, int] | None:
    import re

    m = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wk))
    return (int(m.group(1)), int(m.group(2))) if m else None


class ExpertStore:
    """Every published expert version this process saw, as one self-contained full frame per (layer, expert,
    version) on disk, the newest `keep` of each key. Thread safe. `add_frame` is what the relay reader calls
    (it has the interface the tree's `RelayFollower` asks of its consumer).

    run_object      seals the run id and, under trusted owner hosting, who may state a version; None with
                    `run_id`: no statements exist and none is asked (tests, a run without owner hosts)
    """

    def __init__(self, directory: str | os.PathLike, *, run_object: Mapping[str, Any] | None = None, run_id: str = "", keep: int = 8) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ro = dict(run_object) if run_object is not None else None
        self.run_id = str(run_id or (self.ro or {}).get("run_id", ""))
        self.keep = max(2, int(keep))
        self.slots = 0
        if self.ro is not None:
            from mesh.runtime import expert_owner_hosts as OH

            pol = OH.owner_hosting_policy(self.ro)
            self.slots = int(pol.owner_host_slots) if pol is not None else 0
        self._lock = threading.RLock()
        self._index: dict[tuple[int, int], dict[int, dict]] = {}
        self._shape: dict[int, dict] = {}
        self._decoded: "OrderedDict[tuple[int, int, int], Any]" = OrderedDict()
        self._want_full: set[str] = set()
        self._floors: dict[int, int] = {}
        self._maps: "OrderedDict[bytes, Any]" = OrderedDict()
        self._stop = threading.Event()
        self.follower: Any = None
        self.stats: dict[str, Any] = {"frames_seen": 0, "versions_held": 0, "versions_kept_total": 0, "bytes_on_disk": 0, "frames_already_held": 0,
                                      "refused_statement": {}, "patch_base_not_held": 0, "frames_bad": 0, "versions_pruned": 0,
                                      "versions_skipped_by_the_relay": 0, "relay_passes": 0, "relay_read_errors": 0, "last_error": ""}
        self._load()

    # ---- disk -------------------------------------------------------------------------------------
    def _kdir(self, layer: int, expert: int) -> Path:
        return self.dir / f"L{int(layer)}" / f"E{int(expert)}"

    def _load(self) -> None:
        shape = self.dir / "shape.json"
        if shape.is_file():
            self._shape = {int(k): v for k, v in json.loads(shape.read_text()).items()}
        for meta in self.dir.glob("L*/E*/v*.json"):
            try:
                doc = json.loads(meta.read_text())
                key = (int(meta.parent.parent.name[1:]), int(meta.parent.name[1:]))
                if meta.with_suffix(".frame").is_file():
                    self._index.setdefault(key, {})[int(doc["v"])] = doc
                    self.stats["bytes_on_disk"] += int(doc.get("n", 0))
            except Exception:  # noqa: BLE001 - a torn file is a version not held
                continue
        self.stats["versions_held"] = sum(len(v) for v in self._index.values())

    def _put(self, layer: int, expert: int, version: int, frame: bytes, doc: dict) -> None:
        d = self._kdir(layer, expert)
        d.mkdir(parents=True, exist_ok=True)
        doc = dict(doc, v=int(version), n=len(frame))
        for suffix, raw in ((".frame", frame), (".json", json.dumps(doc, sort_keys=True).encode())):
            tmp = d / f"v{int(version):09d}{suffix}.tmp"
            tmp.write_bytes(raw)
            os.replace(tmp, d / f"v{int(version):09d}{suffix}")
        held = self._index.setdefault((int(layer), int(expert)), {})
        held[int(version)] = doc
        self.stats["versions_kept_total"] += 1
        self.stats["bytes_on_disk"] += len(frame)
        for old in sorted(held)[:-self.keep]:
            gone = held.pop(old)
            self.stats["bytes_on_disk"] -= int(gone.get("n", 0))
            self.stats["versions_pruned"] += 1
            self._decoded.pop((int(layer), int(expert), int(old)), None)
            for suffix in (".frame", ".json"):
                with contextlib.suppress(OSError):
                    (d / f"v{int(old):09d}{suffix}").unlink()
        self.stats["versions_held"] = sum(len(v) for v in self._index.values())

    # ---- reads ------------------------------------------------------------------------------------
    def have(self, layer: int, expert: int, version: int) -> bool:
        with self._lock:
            return int(version) in self._index.get((int(layer), int(expert)), {})

    def meta(self, layer: int, expert: int, version: int) -> dict | None:
        with self._lock:
            got = self._index.get((int(layer), int(expert)), {}).get(int(version))
            return dict(got) if got else None

    def frame(self, layer: int, expert: int, version: int) -> Any:
        """The full frame of a held version as an `ExpertStateArtifact` (kind keyframe), or None."""
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        with self._lock:
            if not self.have(layer, expert, version):
                return None
            try:
                return ExpertStateArtifact.from_bytes((self._kdir(layer, expert) / f"v{int(version):09d}.frame").read_bytes())
            except Exception:  # noqa: BLE001
                return None

    def _state(self, layer: int, expert: int, version: int) -> Any:
        key = (int(layer), int(expert), int(version))
        got = self._decoded.get(key)
        if got is None:
            art = self.frame(layer, expert, version)
            if art is None:
                return None
            got = self._decode(art, None)
            self._decoded[key] = got
            while len(self._decoded) > 1 and sum(int(d.codes.numel()) for d in self._decoded.values()) > (256 << 20):
                self._decoded.popitem(last=False)
        return got

    def _decode(self, art: Any, old_codes: Any) -> Any:
        import torch
        from mesh.runtime.federated_relora_state import decode_federated_expert_state

        m = art.manifest
        shape = self._shape[int(m.key.layer_index)]
        if old_codes is None:
            old_codes = torch.zeros(int(shape["numel"]), dtype=torch.int8)
        return decode_federated_expert_state(art.payload, old_codes, expected_kind=str(m.kind), expected_base_version=int(m.base_version),
                                             expected_new_version=int(m.new_version), expected_state_checksum=str(m.new_checksum),
                                             expected_alpha_count=int(shape["alphas"]), expected_carry_count=int(shape["carry"]), device="cpu",
                                             expected_scale_rows=(tuple(shape["scale_rows"]) if shape.get("scale_rows") else None))

    # ---- writes -----------------------------------------------------------------------------------
    def seed_state(self, state: Any, *, layer: int, scale_rows: Any = None, membership_epoch: int = 0, contributors: int = 1) -> None:
        """Hold the state a replay stack was BUILT with (`bridge.read_authoritative_state`): the version every
        patch chain of this run starts from, and the frame that puts a stack back to it."""
        import torch
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.federated_relora_state import encode_federated_expert_state

        with self._lock:
            shape = {"numel": int(state.codes.numel()), "alphas": int(state.alphas.numel()), "carry": int(state.carry.numel()),
                     "scale_rows": (list(scale_rows) if scale_rows else None)}
            if self._shape.get(int(layer)) != shape:
                self._shape[int(layer)] = shape
                (self.dir / "shape.json").write_text(json.dumps({str(k): v for k, v in self._shape.items()}, sort_keys=True))
            if self.have(layer, state.expert_id, state.base_version):
                return
            enc = encode_federated_expert_state(torch.empty(0, dtype=torch.int8), state.codes.detach().cpu(), state.alphas.detach().cpu(), state.carry.detach().cpu(),
                                                kind="keyframe", base_version=-1, new_version=int(state.base_version), scale_version=int(state.scale_version),
                                                contribution_sequences=torch.full((int(contributors),), -1, dtype=torch.int64),
                                                scale_rows=(tuple(scale_rows) if scale_rows else None))
            if str(enc.state_checksum) != str(state.checksum):
                raise ValueError("the built state does not encode to its own checksum")
            art = ExpertStateArtifact.create(run_id=self.run_id, membership_epoch=int(membership_epoch), key=state.key, kind="keyframe",
                                             codec="federated-relora-state-v2", base_version=-1, new_version=int(state.base_version),
                                             update_id=f"spot-built-{_wire_key(layer, state.expert_id)}", source_step=0, activation_step=0,
                                             base_checksum="", new_checksum=str(state.checksum), payload=enc.payload)
            self._put(layer, state.expert_id, int(state.base_version), art.to_bytes(),
                      {"c": str(state.checksum), "s": int(state.scale_version), "src": "built", "stated": 0})

    def _statement_refusal(self, manifest: Any, statement: bytes, owner_maps: Sequence[bytes]) -> str:
        """Why this frame is not a version its slot's holder stated ('' when it is), as a learner checks it."""
        if not self.slots:
            return ""
        from mesh.runtime import expert_owner_hosts as OH

        if not statement:
            return "no_statement"
        maps = []
        for raw in owner_maps:
            tag = bytes(__import__("hashlib").sha256(bytes(raw)).digest())
            if tag not in self._maps:
                try:
                    self._maps[tag] = OH.verify_map_bytes(bytes(raw), run_object=self.ro, slots=self.slots)
                except Exception:  # noqa: BLE001
                    continue
                while len(self._maps) > 16:
                    self._maps.popitem(last=False)
            maps.append(self._maps[tag])
        maps = maps or list(self._maps.values())
        if not maps:
            return "no_verified_owner_host_map"
        try:
            why, term = OH.verify_version_head(bytes(statement), run_id=self.run_id, slots=self.slots, manifest=manifest, maps=tuple(maps))
        except Exception as exc:  # noqa: BLE001
            return f"statement_unreadable:{type(exc).__name__}"
        if why:
            return str(why)
        slot = OH.slot_of_wire_key(manifest.key.wire_key, self.slots)
        if int(term) < int(self._floors.get(int(slot), 0)):
            return "deposed_writer"
        self._floors[int(slot)] = int(term)
        return ""

    def add_frame(self, frame: bytes, *, statement: bytes = b"", owner_maps: Sequence[bytes] = ()) -> dict | None:
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.federated_relora_state import encode_federated_expert_state

        import torch

        with self._lock:
            self.stats["frames_seen"] += 1
            try:
                art = ExpertStateArtifact.from_bytes(bytes(frame))
                m = art.manifest
                layer, expert, version = int(m.key.layer_index), int(m.key.expert_id), int(m.new_version)
                if str(m.run_id) != self.run_id or layer not in self._shape:
                    raise ValueError("another run's frame or a layer this store was not built for")
            except Exception as exc:  # noqa: BLE001
                self.stats["frames_bad"] += 1
                self.stats["last_error"] = f"frame: {type(exc).__name__}: {str(exc)[:120]}"
                return None
            if self.have(layer, expert, version):
                self.stats["frames_already_held"] += 1
                return None
            why = self._statement_refusal(m, statement, owner_maps)
            if why:
                r = self.stats["refused_statement"]
                r[why] = r.get(why, 0) + 1
                return None
            try:
                if str(m.kind) == "keyframe":
                    dec = self._decode(art, None)
                    raw = bytes(frame)
                    self._want_full.discard(m.key.wire_key)
                else:
                    held = self._index.get((layer, expert), {}).get(int(m.base_version))
                    base = self._state(layer, expert, int(m.base_version)) if held and str(held["c"]) == str(m.base_checksum) else None
                    if base is None:
                        self.stats["patch_base_not_held"] += 1
                        self._want_full.add(m.key.wire_key)
                        return None
                    dec = self._decode(art, base.codes)
                    enc = encode_federated_expert_state(torch.empty(0, dtype=torch.int8), dec.codes, dec.alphas, dec.carry, kind="keyframe", base_version=-1,
                                                        new_version=version, scale_version=int(dec.scale_version),
                                                        contribution_sequences=dec.contribution_sequences, scale_rows=dec.scale_rows)
                    if str(enc.state_checksum) != str(m.new_checksum):
                        raise ValueError("the patched state does not have the checksum its frame names")
                    raw = ExpertStateArtifact.create(
                        run_id=str(m.run_id), membership_epoch=int(m.membership_epoch), key=m.key, kind="keyframe", codec=str(m.codec), base_version=-1,
                        new_version=version, update_id=str(m.update_id), source_step=int(m.source_step), activation_step=int(m.activation_step),
                        base_checksum="", new_checksum=str(m.new_checksum), payload=enc.payload, last_restart_version=int(m.last_restart_version),
                        restart_rewarm_steps=int(m.restart_rewarm_steps), fold_cadence=m.fold_cadence, fleet_fold_clock=m.fleet_fold_clock,
                        writer_term=int(m.writer_term), assignment_revision=int(m.assignment_revision), lineage_epoch=int(m.lineage_epoch)).to_bytes()
            except Exception as exc:  # noqa: BLE001
                self.stats["frames_bad"] += 1
                self.stats["last_error"] = f"decode: {type(exc).__name__}: {str(exc)[:120]}"
                return None
            newest = max(self._index.get((layer, expert), {0: None}))
            if version > newest + 1:
                self.stats["versions_skipped_by_the_relay"] += version - newest - 1
            doc = {"c": str(m.new_checksum), "s": int(dec.scale_version), "src": str(m.kind), "stated": int(bool(self.slots)),
                   "restart": int(m.last_restart_version)}
            self._put(layer, expert, version, raw, doc)
            self._decoded[(layer, expert, version)] = dec
            while len(self._decoded) > 1 and sum(int(d.codes.numel()) for d in self._decoded.values()) > (256 << 20):
                self._decoded.popitem(last=False)
            return doc

    # ---- what the tree's RelayFollower asks of its consumer --------------------------------------------
    def newest(self) -> dict[str, tuple[int, str]]:
        with self._lock:
            return {_wire_key(l, e): (max(held), str(held[max(held)]["c"])) for (l, e), held in self._index.items() if held}

    def keys_wanting_a_full_copy(self) -> list[str]:
        with self._lock:
            return sorted(self._want_full)

    def forget_full_copy_if_gone(self, wk: str) -> None:
        return None

    # ---- following the relays ---------------------------------------------------------------------
    def follow(self, endpoints: Sequence[str], *, poll_s: float = 1.0, stub_of: Callable[[str], Any] | None = None) -> threading.Thread:
        """Read the relays' expert version log until `stop()`: one endpoint at a time, the next on an error."""
        from mesh.runtime.expert_delta_seed import RelayFollower

        eps = [str(e) for e in endpoints if str(e).strip()]
        if not eps:
            raise ValueError("no relay to read expert versions from")

        def default_stub(endpoint: str) -> Any:
            from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
            from mesh.runtime.backbone.tls import make_grpc_channel

            return pb_grpc.BackboneStub(make_grpc_channel(endpoint, options=[("grpc.max_send_message_length", 128 << 20),
                                                                              ("grpc.max_receive_message_length", 128 << 20)]))

        make = stub_of or default_stub

        def run() -> None:
            i, fol = 0, None
            while not self._stop.is_set():
                try:
                    if fol is None:
                        fol = RelayFollower(self, make(eps[i % len(eps)]), run_id=self.run_id)
                        self.follower = fol
                    errors = int(fol.counters["relay_read_errors"])
                    fol.once()
                    self.stats["relay_passes"] += 1
                    if int(fol.counters["relay_read_errors"]) > errors:
                        self.stats["relay_read_errors"] += 1
                        self.stats["last_error"] = str(fol.last_error)
                        i, fol = i + 1, None
                except Exception as exc:  # noqa: BLE001 - never end the thread
                    self.stats["relay_read_errors"] += 1
                    self.stats["last_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    i, fol = i + 1, None
                self._stop.wait(float(poll_s))

        t = threading.Thread(target=run, name="spot-expert-follower", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        with self._lock:
            return dict(self.stats, keys=len(self._index), keep=self.keep, statements_required=int(bool(self.slots)))


# ====================================================================================================
# the validator: the replay
# ====================================================================================================

def attach_stack(stack: Any, *, participant_id: str = "") -> Side | None:
    """Give a `spot_stack.RunStack` the expert-side objects a learner process has (its
    `SparkLegacyExpertAdapter`: controller, receiver, bridge), never started: no relay is dialled, nothing is
    captured, nothing is sent. Call once, on a stack that has not stepped. None: the run has no expert lane."""
    lth = stack.run_object.get("legacy_trunk_home")
    if not (isinstance(lth, Mapping) and lth.get("expert_lane")):
        return None
    got = getattr(stack, "expert_side", None)
    if got is not None:
        return got
    from mesh.guards.spot_stack import _without_spot_learner_keys
    from mesh.runtime.legacy_expert_binding import attach_legacy_expert_adapter

    adapter = attach_legacy_expert_adapter(stack.attached, run_object=_without_spot_learner_keys(stack.run_object), node_id=int(stack.learner.node_id),
                                           start=False, participant_id=(str(participant_id) or None), incarnation=1)
    side = Side(stack.bindings)
    side.expert_adapter, side.controller = adapter, adapter.controller

    def nothing_is_sent(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("a replay sends no evidence")

    adapter.controller._send_evidence_raw = nothing_is_sent
    side.built = []
    for r, rt in enumerate(side.runtimes()):
        for e in range(int(rt.n_experts)):
            st = side.bridge.read_authoritative_state(runtime_index=r, expert_id=e, force_checksum=True)
            side.built.append((r, int(rt.layer_ordinal), int(e), int(st.base_version), int(st.scale_version), str(st.checksum)))
    stack.expert_side = side
    return side


def seed_store(store: ExpertStore, side: Side) -> None:
    """The store's first versions: the state the stack was built with (while the stack still holds it)."""
    for r, rt in enumerate(side.runtimes()):
        for e in range(int(rt.n_experts)):
            st = side.bridge.read_authoritative_state(runtime_index=r, expert_id=e, force_checksum=True)
            store.seed_state(st, layer=int(rt.layer_ordinal), scale_rows=rt.scale_rows, membership_epoch=int(side.bridge.membership_epoch),
                             contributors=int(side.bridge.world_size))


class ExpertSource:
    """`reset(stack, rows)` and `install(stack, events, after_step)` for `spot_stack.RunReplay` and
    `spot_chain.ChainReplay` (module docstring)."""

    def __init__(self, store: ExpertStore) -> None:
        self.store = store
        self.stats: dict[str, Any] = {"expert_resets": 0, "expert_reset_versions_installed": 0, "expert_installs_replayed": 0,
                                      "expert_versions_not_held": 0, "expert_checksum_differs": 0, "expert_restarts_not_replayed": 0,
                                      "expert_evidence_captures": 0, "expert_own_evidence_installs_replayed": 0,
                                      "expert_evidence_captures_not_held": 0,
                                      "last_not_held": ""}

    def _side(self, stack: Any) -> Side:
        side = getattr(stack, "expert_side", None) or attach_stack(stack)
        if side is None:
            from mesh.guards.spot_native import SourceUnavailable
            raise SourceUnavailable("expert_lane_not_built_on_the_stack")
        return side

    def capture(self, stack: Any, pairs: Sequence[Sequence[int]], *, step: int) -> None:
        """The learner signed that it captured an evidence row of these (layer, expert) after step `step`, before
        the next: keep the same copy of the stack's heads (`pack_factor_rows`, the capture's own call) with
        the lifetime assignment totals, the newest `KEPT` of each expert."""
        from mesh.guards.spot_audit import AuditMismatch
        from mesh.runtime.async_expert_state import ExpertStateKey

        side = self._side(stack)
        for layer, expert in pairs:
            try:
                _r, e, rt = side.bridge._runtime_for(ExpertStateKey(int(layer), int(expert)))
            except Exception:  # noqa: BLE001
                raise AuditMismatch("expert_key_unknown") from None
            held = side.held.setdefault((int(layer), int(expert)), [])
            held.append((int(step), rt.pack_factor_rows([e]).detach().cpu().clone(), rt.total_assignment_counts[e:e + 1].detach().cpu().clone()))
            del held[:-self.KEPT]
            side.held_steps.setdefault((int(layer), int(expert)), set()).add(int(step))
            self.stats["expert_evidence_captures"] += 1

    KEPT = 4

    def _one(self, side: Side, layer: int, expert: int, base: int, scale: int, ck16: str, step: int, *, force: bool,
             capture_step: int | None = None) -> None:
        from mesh.guards.spot_audit import AuditMismatch
        from mesh.guards.spot_native import SourceUnavailable
        from mesh.runtime.async_expert_state import CommittedInstallError, ExpertStateKey, PreparedExpertState

        key = ExpertStateKey(int(layer), int(expert))
        try:
            r, e, rt = side.bridge._runtime_for(key)
        except Exception:  # noqa: BLE001
            raise AuditMismatch("expert_key_unknown") from None
        meta = self.store.meta(layer, expert, base)
        art = self.store.frame(layer, expert, base) if meta is not None else None
        if art is None:
            self.stats["expert_versions_not_held"] += 1
            self.stats["last_not_held"] = f"L{int(layer)}E{int(expert)}v{int(base)}"
            raise SourceUnavailable(f"expert_version_not_held:L{int(layer)}E{int(expert)}v{int(base)}")
        if str(meta["c"])[:16] != str(ck16) or int(meta["s"]) != int(scale):
            self.stats["expert_checksum_differs"] += 1
            raise AuditMismatch("expert_checksum_differs")
        now = (int(rt.base_versions[e]), int(rt.scale_versions[e]))
        if not force and int(base) <= now[0]:
            raise AuditMismatch("expert_install_not_forward")
        if force:
            # the stack is put AT a version (a reset): whatever it held from an earlier replay is no version
            rt.base_versions[e] = -1
            rt.scale_versions[e] = 0
            getattr(side.bridge, "_checksum_cache", {}).pop((key, -1, 0), None)
        restarts = float(getattr(side.bridge, "_wire_stats", {}).get("relora_async_restarts", 0.0))
        prepared = None
        try:
            value = side.bridge.prepare_artifact(art)
            prepared = PreparedExpertState(art, value)
            try:
                side.bridge.apply_receiver_state(prepared)
            except CommittedInstallError as exc:
                raise SourceUnavailable(f"expert_install_bookkeeping_failed:{str(exc)[:60]}") from None
        except (SourceUnavailable, AuditMismatch):
            raise
        except Exception as exc:  # noqa: BLE001 - the stack could not take a version the store verified: nobody is struck
            raise SourceUnavailable(f"expert_install_failed:{type(exc).__name__}:{str(exc)[:80]}") from None
        finally:
            if prepared is not None:
                prepared.release()
            getattr(side.bridge, "_checksum_cache", {}).pop((key, -1, 0), None)
        if capture_step is not None:
            # this install consumed the learner's own evidence row captured after step `capture_step`: the tree's
            # own acknowledgement of it (anchors := the head as it was then), where the learner's install runs it
            c = int(capture_step)
            if c > int(step) or c not in side.held_steps.get((int(layer), int(expert)), ()):
                raise AuditMismatch("expert_evidence_capture_step_impossible")
            got = next((h for h in side.held.get((int(layer), int(expert)), ()) if h[0] == c), None)
            if got is None:
                self.stats["expert_evidence_captures_not_held"] += 1
                raise SourceUnavailable("expert_evidence_capture_not_held")
            try:
                rt.anchor_rows_from_snapshot([e], got[1].to(rt.state.device), got[2].to(rt.total_assignment_counts.device))
            except Exception as exc:  # noqa: BLE001 - the tree's own refusal of a row: nobody is struck by it
                raise SourceUnavailable(f"expert_evidence_ack_refused:{type(exc).__name__}:{str(exc)[:60]}") from None
            self.stats["expert_own_evidence_installs_replayed"] += 1
        recv = side.controller.state_receiver
        with recv._lock:
            recv.active_versions[key] = int(art.manifest.new_version)
            recv.active_checksums[key] = str(art.manifest.new_checksum)
        side.controller._activation_bookkeeping(art.manifest, int(step), set())
        if not force and float(getattr(side.bridge, "_wire_stats", {}).get("relora_async_restarts", 0.0)) != restarts:
            self.stats["expert_restarts_not_replayed"] += 1
            raise SourceUnavailable("expert_restart_at_an_install_not_replayed")
        side.dirty = True

    def reset(self, stack: Any, rows: Sequence[Sequence[Any]]) -> None:
        """After `RunStack.reset_to(pubs)`: the stack's bank at exactly `rows` (every other expert as built),
        then the defined reset state."""
        from mesh.guards.spot_audit import AuditMismatch

        side = self._side(stack)
        want = {(int(l), int(e)): (int(b), int(s), str(c)) for l, e, b, s, c in rows}
        if len(want) != len(rows) or [tuple(r) for r in rows] != sorted(tuple(r) for r in rows):
            raise AuditMismatch("expert_rows_malformed")
        built = {(layer, e): (r, b, s, ck) for r, layer, e, b, s, ck in side.built}
        if set(want) - set(built) or any(want[k][:2] == built[k][1:3] for k in want):
            raise AuditMismatch("expert_rows_malformed")
        for (layer, e), (r, b0, s0, ck0) in sorted(built.items()):
            rt = side.coordinator.runtimes[r]
            b, s, ck = want.get((layer, e), (b0, s0, ck0[:16]))
            now = (int(rt.base_versions[e]), int(rt.scale_versions[e]))
            if now == (b, s) and str(side.bridge.read_authoritative_state(runtime_index=r, expert_id=e).checksum)[:16] == ck[:16]:
                continue
            self._one(side, layer, e, b, s, ck[:16], 0, force=True)
            self.stats["expert_reset_versions_installed"] += 1
        reset_local(stack.bindings, stack._genesis_private)
        side.expert_adapter._last_versions = side.expert_adapter._snapshot_versions()
        stack.adapter._after_trunk_overwrite()
        self.stats["expert_resets"] += 1

    def install(self, stack: Any, events: Sequence[Sequence[Any]], *, after_step: int) -> None:
        """The learner's signed installs after `after_step`, in its order, through the learner's own install code."""
        side = self._side(stack)
        for ev in events:
            layer, expert, base, scale, ck16 = ev[:5]
            self._one(side, int(layer), int(expert), int(base), int(scale), str(ck16), int(after_step), force=False,
                      capture_step=(int(ev[5]) if len(ev) > 5 and ev[5] is not None else None))
            self.stats["expert_installs_replayed"] += 1
        side.expert_adapter._refresh_updated_experts(step=int(after_step))

    def status(self) -> dict:
        return dict(self.stats, store=self.store.status())


def fleet_expert_source(*, work_dir: str, stack: Any, run_object: Mapping[str, Any] | None = None, info: Mapping[str, Any] | None = None,
                        cache_dir: str = "", keep: int = 8, poll_s: float = 1.0, follow: bool = True) -> ExpertSource | None:
    """The expert source of a validator process over a run's work directory, beside `spot_fleet.fleet_source`:
    the stack gets its expert-side objects, the store is seeded with the built state and follows the run's
    relays. None: the run has no expert lane (nothing to follow)."""
    from mesh.guards.spot_fleet import load_run, relay_endpoints

    work = Path(work_dir).resolve()
    if run_object is None or info is None:
        run_object, info = load_run(work)
    side = attach_stack(stack)
    if side is None:
        return None
    from mesh.runtime import expert_owner_hosts as OH

    OH.configure_tls_from_run_object(run_object, work_dir=work)
    store = ExpertStore(cache_dir or str(work / "spot_validator" / f"expert_cache_{os.getpid()}"), run_object=run_object, keep=int(keep))   # one process, one store
    seed_store(store, side)
    if follow:
        store.follow(relay_endpoints(dict(run_object), dict(info)), poll_s=float(poll_s))
    return ExpertSource(store)


__all__ = ("ExpertStore", "ExpertSource", "ExpertsNotResettable", "attach_learner", "attach_stack", "enabled", "fleet_expert_source",
           "full_versions", "held_rows", "learner_side", "resettable", "on_expert_adapter", "reset_local", "seed_store")
