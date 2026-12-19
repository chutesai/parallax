"""Trainer-side consumers of the manual runtime controls
(``mesh/runtime/runtime_controls.py``): what the production trainer
(``scripts/experiment_local_parallax_c_sweep.py``) calls at loop top.

One ``TrainerControls`` per process.  ``step_top(completed)`` runs at the
SAME point of the step loop on every rank, right after the save-schedule
sync and before any training work of that step:

1. ``sync_across_ranks`` -- rank 0 polls the file, every rank installs the
   identical bytes (world size 1 / ``MESH_RUNTIME_CONTROLS_BROADCAST=0``:
   every rank polls its own file).
2. ``runtime_controls_applied=<json>`` when the ACTIVE entry set changed.
3. ``log``: ``args.log_every`` override (launch value restored on clear),
   extra row keys printed after the step line (``print_extra``).
4. ``governor.accum_*``: the accumulation aligner's target multiplier and
   frozen count (``MESH_ACCUM_ALIGN=1`` only; the count is otherwise baked
   into captured CUDA graphs -> ``runtime_controls_governor_unavailable``).
   The aligner's box-scope broadcast still carries rank 0's decision, so
   a frozen count is a rank-0 verdict like every other collective input.
5. ``checkpoint.request_step``: rank 0 rewrites ``save_schedule.json``
   atomically so the EXISTING save-schedule machinery (poll, broadcast,
   ack, presave fences) schedules the extra save; applied once per
   (sequence, step); a request closer than
   ``CHECKPOINT_MIN_LEAD_STEPS`` or in the past is refused
   (``runtime_controls_checkpoint_REJECTED``).
6. ``governor.pause`` / ``governor.hold_ahead_steps``: rank 0 computes the
   verdict (fleet_min from the step-skew governor's FRESH owner table, own
   box excluded, same owner filter as ``step_skew_brake``) and broadcasts
   it as one int64 tensor; every rank enters the hold together, the
   quiesce clock is entered (ladders/staleness budgets pause), rank 0
   re-polls the file every ``hold_poll_s`` (default 20 s; a cleared file,
   a newer document, or ``ttl_s`` expiry releases; ``expires_step``
   cannot: the step does not advance) and re-broadcasts the verdict.  A
   hold is a model-safe boundary: nothing of the step has run.
7. ``expert_repair``: LIVE expert-lane repair (2026-09-09), applied ONCE
   per document sequence on every rank: ``force_keyframe`` selectors ->
   the OWNER of each selected key schedules a fresh repair keyframe at
   head+1 through the fenced repair pump; ``resync`` selectors -> a
   LEARNER drops its poison/repair debt for the key and re-roots on the
   relay's absolute head (``AsyncExpertStateReceiver.force_reroot``).
   Wired through ``ExpertRepairHooks`` (built from the async controller);
   without it the entry logs ``runtime_controls_expert_repair_unavailable``.
8. ``lr.multiplier`` (2026-09-14): the live LR multiplier, handed to the
   trainer through ``lr_sink`` (the trainer's scheduled-LR function
   multiplies by it last, so every LR consumer follows one path).  Applied
   on every rank from the identical installed document; 1.0 restored when
   the entry clears or expires; ``runtime_controls_lr`` logged on rank 0 at
   every change; ``runtime_controls.lr_multiplier`` in the row.
9. ``density`` (2026-09-16): the live trunk sync density -- handed to the
   trainer through ``density_sink`` as ``{"sequence", "rda", "avg"}`` (None
   when the entry clears or expires) on every rank from the identical
   installed document; the trainer LATCHES it and commits it at the next
   trunk boundary (``RuntimeDensityLatch``, never mid-capture);
   ``runtime_controls_density`` logged on rank 0 at every change;
   ``runtime_controls.density`` / ``runtime_controls.density_override`` in
   the row (the request as installed; the boundary commit is the trainer's
   ``runtime_controls_density_committed`` line).
10. ``wd.multiplier``: owner-approved coefficient multiplier, applied on
    every rank via ``wd_sink``; clear/expiry restores 1.0. Changes are logged
    on every rank and echoed as ``runtime_controls.wd_multiplier``.
11. ``owner_step_every`` (r37 A6, 2026-09-22): the expert-lane optimizer lap
   cadence K (1..16), handed to ``FederatedReLoRAAdamW.set_owner_step_every``
   through ``owner_step_every_sink`` on every rank from the identical
   installed document, exactly as ``adapter_lr`` is (the active entry's
   value, or None = the sealed value when the entry clears or expires).
   The optimizer LATCHES it and applies it when its current accumulation
   window closes (the next lap), never mid-window; the step row echoes
   ``relora_owner_step_every`` (the window's K) and
   ``relora_owner_step_every_live`` (the latched value).
11. ``clip`` (family gradient clip): the live per-family spec, handed to the
    trainer through ``clip_sink`` as ``{family: FamilyClipSpec}`` (None when
    the entry clears or expires) on every rank from the identical installed
    document. The trainer stores it and applies it when the clipper is built,
    or immediately if it already exists. Rank 0 logs ``runtime_controls_clip``
    on every change, including a cleared entry (``entry cleared: sealed clip``);
    ``runtime_controls.clip_override`` is in the row. An unreadable document
    keeps the applied spec (``runtime_controls_clip_UNCONFIRMED``, once).

Nothing here can raise into the step loop except through the collectives
themselves (the process group's timeout, as for every trainer collective).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from mesh.runtime.family_clip_spec import FamilyClipSpec

from mesh.runtime.runtime_controls import (
    CHECKPOINT_MIN_LEAD_STEPS,
    ENTRY_CHECKPOINT,
    ENTRY_CLIP,
    ENTRY_DENSITY,
    ENTRY_EXPERT_REPAIR,
    ENTRY_GOVERNOR,
    ENTRY_LOG,
    ENTRY_LR,
    ENTRY_WD,
    ENTRY_FAMILY_LR,
    ENTRY_OWNER_STEP_EVERY,
    RuntimeControls,
    plan_checkpoint_entries,
    sync_across_ranks,
)

DEFAULT_HOLD_POLL_S = 20.0
DEFAULT_FRESH_S = 45.0
# Distinguishes "clip not yet applied" from "applied the absent entry".
_CLIP_UNSET = object()

# Hold verdict reason codes on the wire (int64[1] = hold flag; the reason is
# rank 0's log only).
REASON_NONE = "none"
REASON_PAUSE = "pause"
REASON_AHEAD = "ahead"
REASON_NO_DATA = "no_data"
REASON_WITHIN = "within"


def _default_log(line: str) -> None:
    print(line, flush=True)


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    """tmp in the same directory + ``os.replace`` (a reader sees the old or
    the new file, never a partial one)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# pure helpers (directly tested)
# --------------------------------------------------------------------------


def fleet_min_step(
    controller,
    *,
    own_node: int,
    owner_nodes: int | None = None,
    owner_node_ids=None,
    fresh_s: float = DEFAULT_FRESH_S,
) -> tuple[int | None, int]:
    """``(min FRESH owner peer step, peers_fresh)`` from the step-skew
    governor's table -- the same ``_refs`` filter as ``step_skew_brake``:
    own node dropped, the active owner id set when given, else the numeric
    owner prefix, else everyone.  ``(None, 0)`` on no data / no controller;
    never raises (pacing must never kill training)."""
    if controller is None:
        return None, 0
    try:
        take = getattr(controller, "peer_step_rows", None)
        rows = take() if callable(take) else None
        kw = {"rows": rows} if rows is not None else {}
        view = controller.peer_fleet_steps(fresh_s=float(fresh_s), **kw)
    except Exception:  # noqa: BLE001 - fail open
        return None, 0
    if not isinstance(view, dict):
        return None, 0
    refs: dict[int, int] = {}
    for node, step in view.items():
        if node == own_node or step is None:
            continue
        if owner_node_ids is not None:
            if node not in owner_node_ids:
                continue
        elif owner_nodes is not None and node >= int(owner_nodes):
            continue
        try:
            refs[node] = int(step)
        except (TypeError, ValueError):
            continue
    if not refs:
        return None, 0
    return min(refs.values()), len(refs)


def governor_verdict(
    entry,
    *,
    completed: int,
    controller,
    own_node: int,
    owner_nodes: int | None = None,
    owner_node_ids=None,
    fresh_s: float = DEFAULT_FRESH_S,
) -> dict:
    """``{"hold": bool, "reason": str, "fleet_min": int|None, "gap":
    int|None, "peers_fresh": int}`` for a ``GovernorControl`` (None entry =
    no hold).  ``pause`` holds unconditionally; ``hold_ahead_steps`` holds
    while ``completed - fleet_min > hold_ahead_steps``; no fresh owner data
    = no hold (fail open, reason ``no_data``)."""
    out = {"hold": False, "reason": REASON_NONE, "fleet_min": None, "gap": None, "peers_fresh": 0}
    if entry is None:
        return out
    if getattr(entry, "pause", False):
        out.update(hold=True, reason=REASON_PAUSE)
        return out
    ahead = getattr(entry, "hold_ahead_steps", None)
    if ahead is None:
        return out
    fleet_min, peers = fleet_min_step(
        controller, own_node=own_node, owner_nodes=owner_nodes, owner_node_ids=owner_node_ids, fresh_s=fresh_s,
    )
    out["peers_fresh"] = int(peers)
    if fleet_min is None:
        out["reason"] = REASON_NO_DATA
        return out
    gap = int(completed) - int(fleet_min)
    out.update(fleet_min=int(fleet_min), gap=int(gap))
    if gap > int(ahead):
        out.update(hold=True, reason=REASON_AHEAD)
    else:
        out["reason"] = REASON_WITHIN
    return out


def apply_accum_controls(entry, accum_align) -> dict:
    """Push ``accum_target_multiplier`` / ``accum_freeze`` into the aligner
    wiring (``source.target_multiplier``, ``freeze``); None entry restores
    the defaults (1.0 / None).  Returns what was set."""
    multiplier = 1.0
    freeze = None
    if entry is not None:
        m = getattr(entry, "accum_target_multiplier", None)
        multiplier = 1.0 if m is None else float(m)
        f = getattr(entry, "accum_freeze", None)
        freeze = None if f is None else int(f)
    if accum_align is not None:
        source = getattr(accum_align, "source", None)
        if source is not None:
            source.target_multiplier = float(multiplier)
        accum_align.freeze = freeze
    return {"accum_target_multiplier": multiplier, "accum_freeze": freeze}


def resolve_repair_selectors(selectors, keys, owner_node_of: Callable[[str], int | None]) -> list[str]:
    """Wire keys (from ``keys``, order kept) matched by ``selectors``:
    ``all`` | ``owner:<node>`` | one wire key.  Pure."""
    selectors = tuple(selectors or ())
    if not selectors:
        return []
    keys = list(keys)
    if "all" in selectors:
        return keys
    owners: set[int] = set()
    explicit: set[str] = set()
    for sel in selectors:
        if sel.startswith("owner:"):
            try:
                owners.add(int(sel.split(":", 1)[1]))
            except ValueError:
                continue
        else:
            explicit.add(str(sel))
    out: list[str] = []
    for wire_key in keys:
        if wire_key in explicit:
            out.append(wire_key)
        elif owners:
            try:
                node = owner_node_of(wire_key)
            except Exception:  # noqa: BLE001 - a lookup error never widens a repair
                node = None
            if node is not None and int(node) in owners:
                out.append(wire_key)
    return out


class ExpertRepairHooks:
    """What the ``expert_repair`` entry needs from the expert lane, as five
    callables so the applier is testable without a controller.

    ``all_keys()`` -> every wire key this box installs; ``owned_keys()`` ->
    the subset this rank OWNS; ``owner_node_of(wire_key)`` -> owner node id
    (None when unknown); ``force_keyframe(wire_keys)`` -> number of repair
    keyframes scheduled (owner side); ``resync(wire_keys)`` -> number of
    keys re-rooted (learner side).
    """

    def __init__(self, *, all_keys, owned_keys, owner_node_of, force_keyframe, resync) -> None:
        self.all_keys = all_keys
        self.owned_keys = owned_keys
        self.owner_node_of = owner_node_of
        self.force_keyframe = force_keyframe
        self.resync = resync

    @classmethod
    def from_controller(cls, controller, *, node_span: int = 8) -> "ExpertRepairHooks | None":
        """Hooks over ``FederatedReLoRAAsyncController`` (``.bridge`` owns the
        key table and the mint paths, ``.state_receiver`` the learner rows).
        None when the process has no expert lane."""
        if controller is None:
            return None
        bridge = getattr(controller, "bridge", None)
        receiver = getattr(controller, "state_receiver", None)
        locations = getattr(bridge, "_locations", None)
        if bridge is None or receiver is None or locations is None:
            return None
        from mesh.runtime.active_assignment import physical_owner

        world_size = int(getattr(bridge, "world_size", 0) or 0)
        composer_id = int(getattr(bridge, "composer_id", -1))
        span = max(1, int(node_span))
        by_wire = {key.wire_key: key for key in locations}

        def _owner_composer(wire_key: str) -> int | None:
            key = by_wire.get(wire_key)
            if key is None or world_size <= 0:
                return None
            return int(physical_owner(int(key.expert_id), world_size, layer_index=getattr(key, "layer_index", None)))

        def all_keys() -> list[str]:
            return list(by_wire)

        def owned_keys() -> list[str]:
            return [wk for wk in by_wire if _owner_composer(wk) == composer_id]

        def owner_node_of(wire_key: str) -> int | None:
            owner = _owner_composer(wire_key)
            return None if owner is None else int(owner) // span

        def force_keyframe(wire_keys) -> int:
            # The manual trigger of the AUTOMATIC lineage reset (2026-09-09):
            # same function, reason "manual", cooldown bypassed. Older
            # controllers fall back to the fenced repair pump.
            trigger = getattr(controller, "trigger_lineage_reset", None)
            count = 0
            for wire_key in wire_keys:
                key = by_wire.get(wire_key)
                if key is None:
                    continue
                if trigger is not None:
                    done = bool(trigger(key, "manual", manual=True))
                else:
                    done = bool(controller.schedule_repair_keyframe(key))
                if done:
                    count += 1
            return count

        def resync(wire_keys) -> int:
            keys = [by_wire[wk] for wk in wire_keys if wk in by_wire]
            reroot = getattr(receiver, "force_reroot", None)
            if reroot is None or not keys:
                return 0
            return int(reroot(keys))

        return cls(
            all_keys=all_keys, owned_keys=owned_keys, owner_node_of=owner_node_of,
            force_keyframe=force_keyframe, resync=resync,
        )


def apply_expert_repair(entry, hooks: ExpertRepairHooks | None) -> dict:
    """Apply one ``expert_repair`` entry through ``hooks``; returns the
    selected/applied counts.  Owners act on ``force_keyframe`` for keys they
    OWN; every box acts on ``resync`` for keys it does NOT own."""
    out = {"force_selected": 0, "force_applied": 0, "resync_selected": 0, "resync_applied": 0}
    if entry is None or hooks is None:
        return out
    owned = list(hooks.owned_keys())
    owned_set = set(owned)
    force_keys = resolve_repair_selectors(entry.force_keyframe, owned, hooks.owner_node_of)
    resync_keys = resolve_repair_selectors(
        entry.resync, [k for k in hooks.all_keys() if k not in owned_set], hooks.owner_node_of,
    )
    out["force_selected"] = len(force_keys)
    out["resync_selected"] = len(resync_keys)
    if force_keys:
        out["force_applied"] = int(hooks.force_keyframe(force_keys))
    if resync_keys:
        out["resync_applied"] = int(hooks.resync(resync_keys))
    return out


def checkpoint_request_verdict(request_step: int, completed: int, *, min_lead: int = CHECKPOINT_MIN_LEAD_STEPS) -> str:
    """"ok" | "past" | "too_close" for a request seen at ``completed``."""
    if int(request_step) <= int(completed):
        return "past"
    if int(request_step) - int(completed) < int(min_lead):
        return "too_close"
    return "ok"


def schedule_checkpoint_request(
    request_step: int,
    *,
    save_schedule,
    completed: int,
    log: Callable[[str], None] = _default_log,
    min_lead: int = CHECKPOINT_MIN_LEAD_STEPS,
) -> str:
    """Rank 0: make ``request_step`` a save step through the schedule file.

    Returns ``scheduled`` (file rewritten), ``already`` (nothing to do),
    ``learner`` (saves off), ``past`` / ``too_close`` (refused, alarmed) or
    ``write_failed``.  The base entry set is the schedule file's current
    content when it parses (so an operator's unpolled cadence change is
    preserved), else the process's accepted entries.
    """
    from mesh.runtime.save_schedule import ScheduleError, parse_schedule_text, render_schedule

    verdict = checkpoint_request_verdict(request_step, completed, min_lead=min_lead)
    if verdict != "ok":
        log(
            f"runtime_controls_checkpoint_REJECTED step={int(completed)} request_step={int(request_step)} "
            f"reason={verdict} min_lead={int(min_lead)} (request ignored; pick fleet max step + margin)"
        )
        return verdict
    capable = bool(getattr(save_schedule, "enabled", int(getattr(save_schedule, "default_save_every", 0)) > 0))
    if not capable:
        log(f"runtime_controls_checkpoint_ignored step={int(completed)} request_step={int(request_step)} "
            "reason=learner (saves are off in this process)")
        return "learner"
    path = getattr(save_schedule, "schedule_file", None)
    if path is None:
        log(f"runtime_controls_checkpoint_REJECTED step={int(completed)} request_step={int(request_step)} "
            "reason=no_schedule_file")
        return "write_failed"
    base = tuple(getattr(save_schedule, "entries", ()))
    try:
        base = parse_schedule_text(Path(path).read_bytes())
    except FileNotFoundError:
        pass
    except (OSError, ScheduleError) as exc:
        log(f"runtime_controls_checkpoint_base_fallback step={int(completed)} file={path} "
            f"reason={type(exc).__name__}: {str(exc)[:120]} (using the accepted entries)")
    planned = plan_checkpoint_entries(request_step, base, int(save_schedule.default_save_every),
                                      enabled=capable)
    if planned is None:
        log(f"runtime_controls_checkpoint_already step={int(completed)} request_step={int(request_step)} "
            "(already a save step under the cadence in force)")
        return "already"
    try:
        atomic_write_text(path, render_schedule(planned))
    except (OSError, ValueError) as exc:
        log(f"runtime_controls_checkpoint_write_FAILED step={int(completed)} file={path} "
            f"err={type(exc).__name__}: {str(exc)[:120]}")
        return "write_failed"
    log(
        f"runtime_controls_checkpoint_scheduled step={int(completed)} request_step={int(request_step)} "
        f"file={path} entries={json.dumps([e.pair() for e in planned], separators=(',', ':'))} "
        "(the save-schedule poll/broadcast/ack applies it)"
    )
    return "scheduled"


# --------------------------------------------------------------------------
# the per-process consumer
# --------------------------------------------------------------------------


class TrainerControls:
    def __init__(
        self,
        controls: RuntimeControls,
        *,
        save_schedule,
        args,
        rank: int,
        world_size: int,
        device=None,
        group=None,
        broadcast: bool = True,
        log: Callable[[str], None] = _default_log,
        quiesce_clock=None,
        accum_align=None,
        controller=None,
        own_node: int = 0,
        owner_nodes: int | None = None,
        owner_node_ids_fn: Callable[[], Any] | None = None,
        dist_module=None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        hold_poll_s: float = DEFAULT_HOLD_POLL_S,
        fresh_s: float = DEFAULT_FRESH_S,
        expert_repair: ExpertRepairHooks | None = None,
        wd_sink: Callable[[float], None] | None = None,
        initial_wd_multiplier: float = 1.0,
        initial_lr_multiplier: float = 1.0,
        family_lr_sink: Callable[[Mapping[str, float] | None], None] | None = None,
        initial_family_lr: Mapping[str, float] | None = None,
        lr_sink: Callable[[Mapping[str, Any]], None] | None = None,
        adapter_lr_sink: Callable[[float | None], None] | None = None,
        density_sink: Callable[[Mapping[str, Any] | None], None] | None = None,
        owner_step_every_sink: Callable[[int | None], None] | None = None,
        clip_sink: Callable[[Mapping[str, FamilyClipSpec] | None], Mapping | None] | None = None,
        drain_provider=None,
    ) -> None:
        from mesh.runtime.host_profile import HostProfile
        self.host_profile = HostProfile(getattr(args, "output_dir", "."), log=log)
        self.controls = controls
        self.drain_provider = drain_provider
        self.expert_repair = expert_repair
        # ``lr`` entry: the multiplier handed to the trainer's scheduled-LR
        # function (None sink = the value is only recorded/logged).
        self.family_lr_sink = family_lr_sink
        from mesh.runtime.family_lr import FAMILIES
        self.family_lr_multipliers = {**dict.fromkeys(FAMILIES, 1.0), **dict(initial_family_lr or {})}
        self.wd_sink = wd_sink
        self.wd_multiplier = float(initial_wd_multiplier)
        self._wd_applied = self.wd_multiplier if self.wd_multiplier != 1.0 else None
        self.lr_sink = lr_sink
        self.adapter_lr_sink = adapter_lr_sink
        # ``owner_step_every`` entry (r37 A6): the lap cadence handed to the
        # expert-lane optimizer, which latches it for its next window.
        self.owner_step_every_sink = owner_step_every_sink
        # ``clip`` entry: the live family-clip specs (None sink = logged only).
        self.clip_sink = clip_sink
        self._clip_applied = _CLIP_UNSET
        self._clip_unconfirmed_logged = False
        self.clip_override = False
        self._cadence_buffer = None
        self.lr_multiplier = float(initial_lr_multiplier)
        self.expert_lr_multiplier = 1.0
        self.lr_shape_active = False
        self._lr_applied: tuple | None = (0, self.lr_multiplier, 1.0, None, None, None)
        if self.lr_multiplier == 1.0:
            self._lr_applied = None
        self._lr_unconfirmed_logged = False
        # ``density`` entry: the request handed to the trainer's boundary latch
        # (None sink = recorded/logged only).
        self.density_sink = density_sink
        self.density_rda: float | None = None
        self.density_avg: float | None = None
        self._density_applied: tuple | None = None
        self._density_unconfirmed_logged = False
        self._expert_repair_done: set[int] = set()
        self._expert_repair_unavailable_logged: int | None = None
        self.expert_repairs_applied = 0
        self.save_schedule = save_schedule
        self.args = args
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self.group = group
        self.broadcast = bool(broadcast)
        self.log = log
        self.quiesce_clock = quiesce_clock
        self.accum_align = accum_align
        self.controller = controller
        self.own_node = int(own_node)
        self.owner_nodes = owner_nodes
        self.owner_node_ids_fn = owner_node_ids_fn
        self._dist = dist_module
        self.sleep_fn = sleep_fn
        self.clock = clock
        self.hold_poll_s = float(hold_poll_s)
        self.fresh_s = float(fresh_s)
        self._launch_log_every = int(getattr(args, "log_every", 0) or 0)
        self._extra_keys: tuple[str, ...] = ()
        self._checkpoint_done: set[tuple[int, int]] = set()
        self._governor_unavailable_logged: int | None = None
        self._accum_applied: tuple | None = None
        self._log_applied: tuple | None = None
        self.holds = 0
        self.held_s_total = 0.0
        self._verdict_buffer = None

    # -- helpers ---------------------------------------------------------------

    def drain_source(self, *, deadline=None):
        """L4 callable, invoked under the actual owner boundary's model lock.

        trainerfinish mounts this on the owner bindings. It must continue
        driving handoffs while ordinary grant work is quiesced. A missing
        provider refuses an outstanding drain; it never reports completion.
        """
        if self.drain_provider is None:
            if self.controls.order_action in ('drain', 'stop'):
                from mesh.wire.status import DynError, DynStatus
                raise DynError(DynStatus.RETRY_UNAVAILABLE, 'authenticated drain provider unavailable')
            return ()
        if self.drain_provider.controls is not self.controls:
            from mesh.wire.status import DynError, DynStatus
            raise DynError(DynStatus.REFUSED_BINDING, 'drain controls instance differs')
        if deadline is None:
            return self.drain_provider.drain_source()
        return self.drain_provider.drain_source(deadline=deadline)

    def upgrade_step(self, agent):
        """backendmount calls this under the real native model safe-point lock.

        A pulled order is delivery only; UpgradeAgent rechecks the live accepted
        policy/clock, complete exact handoff and original expiry before launch.
        """
        from mesh.node_supervisor.upgrade import UpgradeAgent
        from mesh.wire.status import DynError, DynStatus
        if type(agent) is not UpgradeAgent or agent.source is None:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, "native upgrade agent unavailable")
        if agent.source.controls is not self.controls:
            raise DynError(DynStatus.REFUSED_BINDING, "upgrade controls instance differs")
        return agent.step()

    def _safe_log(self, line: str) -> None:
        try:
            self.log(line)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001
            pass

    def apply_pulled(self, view_bytes: object) -> None:
        """Session package entry. A controls view or a TrainerView body/envelope.

        Never raises into the step loop. With no pull source attached, the
        underlying file poll is unchanged.
        """
        try:
            self.controls.apply_pulled(view_bytes)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            return

    def withdraw(self) -> None:
        """The session has no usable head. Drops pulled controls on the next poll.

        That poll (and the hold's step-less re-poll) installs pulled bytes through
        ``source.consume`` when the source provides it, under the source lock.
        Never raises into the step loop. With no pull source, the file poll is unchanged.
        """
        try:
            self.controls.withdraw()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            return

    def bind_participant(self, participant_id: str, incarnation: int, participant_term: int) -> None:
        """Accepted participant id, incarnation, and source participant term for order selection."""
        self.controls.bind_participant(participant_id, incarnation, participant_term)

    @property
    def order_action(self) -> str | None:
        return self.controls.order_action

    def _dist_mod(self):
        if self._dist is not None:
            return self._dist
        import torch.distributed as dist

        self._dist = dist
        return dist

    def _owner_node_ids(self):
        if self.owner_node_ids_fn is None:
            return None
        try:
            return self.owner_node_ids_fn()
        except Exception:  # noqa: BLE001
            return None

    @property
    def extra_keys(self) -> tuple[str, ...]:
        return self._extra_keys

    # -- entry appliers ---------------------------------------------------------

    def _apply_log(self, active: Mapping[str, Any]) -> None:
        entry = active.get(ENTRY_LOG)
        key = None if entry is None else (entry.log_every, entry.extra_keys)
        if key == self._log_applied:
            return
        self._log_applied = key
        if entry is None:
            self.args.log_every = self._launch_log_every
            self._extra_keys = ()
            return
        self.args.log_every = self._launch_log_every if entry.log_every is None else int(entry.log_every)
        self._extra_keys = tuple(entry.extra_keys)

    def _apply_lr(self, active: Mapping[str, Any], completed: int) -> None:
        """Every rank: hand the live LR multiplier (1.0 without an entry) to
        the trainer once per value/document change; never raises into the step loop."""
        entry = active.get(ENTRY_LR)
        if entry is None and getattr(self.controls, "read_unconfirmed", False):
            # The document state is UNKNOWN (rank 0 could not read it): an
            # absent entry is not a clear; keep what is applied (a restored
            # live override included) until a poll succeeds.
            if not self._lr_unconfirmed_logged and self.rank == 0:
                self._lr_unconfirmed_logged = True
                self._safe_log(f"runtime_controls_lr_UNCONFIRMED step={int(completed)} (controls unread: applied LR kept)")
            return
        if (entry is None and self.controls.sequence == 0
                and getattr(self.controls, "document", None) is None):
            return  # No accepted document: preserve hydrated/checkpoint m.
        multiplier = 1.0
        expert_multiplier = 1.0
        shape = None
        horizon = None
        min_ratio = None
        if entry is not None:
            if getattr(entry, "multiplier", None) is not None:
                multiplier = float(entry.multiplier)
            if getattr(entry, "expert_multiplier", None) is not None:
                expert_multiplier = float(entry.expert_multiplier)
            shape = getattr(entry, "shape", None)
            horizon = getattr(entry, "horizon_tokens", None)
            min_ratio = getattr(entry, "min_ratio", None)
        from mesh.runtime.lambda_lr import refuse_live_override
        from mesh.runtime.lambda_seal import LambdaSealRefusal
        try:
            refuse_live_override({"expert_multiplier": expert_multiplier, "shape": shape, "horizon_tokens": horizon, "min_ratio": min_ratio})
        except LambdaSealRefusal as exc:
            self._safe_log(f"runtime_controls_lr_REFUSED step={int(completed)} rank={self.rank} reason={exc} (previous state kept)")
            return
        key = (int(self.controls.sequence), multiplier, expert_multiplier, shape, horizon, min_ratio)
        if self._lr_applied is not None and key == self._lr_applied:
            return
        self._lr_applied = key
        self.lr_multiplier = multiplier
        self.expert_lr_multiplier = expert_multiplier
        self.lr_shape_active = shape is not None
        spec = {"controls_sequence": int(self.controls.sequence), "multiplier": float(multiplier), "expert_multiplier": float(expert_multiplier), "shape": shape,
                "horizon_tokens": (float(horizon) if horizon is not None else None),
                "min_ratio": (float(min_ratio) if min_ratio is not None else None)}
        if self.lr_sink is not None:
            try:
                self.lr_sink(spec)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 - a control must never kill training
                self._safe_log(f"runtime_controls_lr_FAILED step={int(completed)} rank={self.rank} "
                               f"err={type(exc).__name__}: {str(exc)[:160]}")
                return
        if self.rank == 0:
            self._safe_log(
                f"runtime_controls_lr step={int(completed)} sequence={int(self.controls.sequence)} "
                f"multiplier={multiplier:.6g} expert_multiplier={expert_multiplier:.6g} shape={shape} "
                f"horizon_tokens={horizon} min_ratio={min_ratio}" + ("" if entry is not None else " (entry cleared: sealed schedule)")
            )

    def _apply_family_lr(self, active, completed):
        from mesh.runtime.family_lr import FAMILIES
        entry = active.get(ENTRY_FAMILY_LR)
        if entry is None and getattr(self.controls, "read_unconfirmed", False):
            return
        if (entry is None and self.controls.sequence == 0
                and getattr(self.controls, "document", None) is None):
            return  # No accepted document: preserve hydrated family rates.
        fields = entry.multipliers() if entry is not None else None
        values = {**dict.fromkeys(FAMILIES, 1.0), **dict(fields or {})}
        try:
            if self.family_lr_sink is not None:
                self.family_lr_sink(fields)
        except Exception as exc:
            if self.rank == 0:
                self._safe_log(f"runtime_controls_family_lr_FAILED step={completed} rank={self.rank} err={exc}")
            return
        for family in sorted(set(values) | set(self.family_lr_multipliers)):
            value = values.get(family, 1.0)
            if (self.rank == 0 and ("@" not in family or value != 1.0)
                    and value != self.family_lr_multipliers.get(family, 1.0)):
                self._safe_log(f"runtime_controls_family_lr step={completed} family={family} multiplier={value:.17g} "
                               f"rank={self.rank} sequence={self.controls.sequence}")
        self.family_lr_multipliers = values

    def _apply_wd(self, active: Mapping[str, Any], completed: int) -> None:
        entry = active.get(ENTRY_WD)
        if entry is None and getattr(self.controls, "read_unconfirmed", False):
            return
        multiplier = 1.0 if entry is None else float(entry.multiplier)
        if multiplier == self._wd_applied:
            return
        try:
            if self.wd_sink is not None:
                self.wd_sink(multiplier)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            self._safe_log(f"runtime_controls_wd_FAILED step={completed} rank={self.rank} err={exc}")
            return
        previous = self._wd_applied
        self._wd_applied = self.wd_multiplier = multiplier
        if previous is None and entry is None:
            return
        self._safe_log(f"runtime_controls_wd step={completed} multiplier={multiplier:.17g} "
                       f"rank={self.rank} sequence={self.controls.sequence}")

    def _apply_clip(self, active: Mapping[str, Any], completed: int) -> None:
        """Every rank: hand the live family-clip specs (None without an entry)
        to the trainer once per change; never raises into the step loop."""
        entry = active.get(ENTRY_CLIP)
        if entry is None and getattr(self.controls, "read_unconfirmed", False):
            if not self._clip_unconfirmed_logged and self.rank == 0:
                self._clip_unconfirmed_logged = True
                self._safe_log(
                    f"runtime_controls_clip_UNCONFIRMED step={int(completed)} "
                    "(controls unread: applied clip kept)"
                )
            return
        if entry is None:
            key = None
            mapping = None
        else:
            from mesh.runtime.family_clip_spec import spec_to_dict
            specs = entry.specs()
            key = json.dumps(
                {family: spec_to_dict(specs[family], family) for family in sorted(specs)},
                sort_keys=True, separators=(",", ":"),
            )
            mapping = specs
        if self._clip_applied is not _CLIP_UNSET and key == self._clip_applied:
            return
        self._clip_applied = key
        self.clip_override = bool(entry is not None and entry.overrides)
        effective = None
        if self.clip_sink is not None:
            try:
                effective = self.clip_sink(mapping)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 - a control must never kill training
                self._safe_log(
                    f"runtime_controls_clip_FAILED step={int(completed)} rank={self.rank} "
                    f"err={type(exc).__name__}: {str(exc)[:160]}"
                )
                return
        if self.rank == 0:
            rendered = "null" if effective is None else json.dumps(effective, sort_keys=True)
            cleared = "" if entry is not None else " (entry cleared: sealed clip)"
            self._safe_log(
                f"runtime_controls_clip step={int(completed)} sequence={int(self.controls.sequence)} "
                f"effective={rendered}{cleared}"
            )

    def _apply_density(self, active: Mapping[str, Any], completed: int) -> None:
        """Every rank: hand the live trunk density request (None without an
        entry) to the trainer once per change; the trainer commits it at the
        next trunk boundary.  Never raises into the step loop."""
        entry = active.get(ENTRY_DENSITY)
        if entry is None and getattr(self.controls, "read_unconfirmed", False):
            if not self._density_unconfirmed_logged and self.rank == 0:
                self._density_unconfirmed_logged = True
                self._safe_log(f"runtime_controls_density_UNCONFIRMED step={int(completed)} "
                               "(controls unread: applied density kept)")
            return
        rda = None if entry is None else float(entry.rda)
        avg = None if entry is None or getattr(entry, "avg", None) is None else float(entry.avg)
        sequence = int(self.controls.sequence) if entry is not None else 0
        # Keyed by VALUE, never by document sequence: a merged re-push
        # (``push_runtime_controls set`` preserving this entry while it edits
        # another) bumps the sequence without changing the density, and must
        # neither re-hand the request to the latch nor re-log it.  The latch
        # itself compares by value too (RuntimeDensityLatch._same), so no
        # boundary re-commit of the same value can happen either way.
        key = (rda, avg)
        if self._density_applied is not None and key == self._density_applied:
            return
        if self._density_applied is None and entry is None:
            # nothing installed yet and no entry: the sealed schedule, silently
            self._density_applied = key
            return
        self._density_applied = key
        self.density_rda = rda
        self.density_avg = avg
        spec = None if entry is None else {"sequence": sequence, "rda": rda, "avg": avg}
        if self.density_sink is not None:
            try:
                self.density_sink(spec)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 - a control must never kill training
                self._safe_log(f"runtime_controls_density_FAILED step={int(completed)} rank={self.rank} "
                               f"err={type(exc).__name__}: {str(exc)[:160]}")
                return
        if self.rank == 0:
            self._safe_log(
                f"runtime_controls_density step={int(completed)} sequence={int(self.controls.sequence)} "
                f"density={rda} avg={avg}"
                + (" (applies at the next trunk boundary)" if entry is not None
                   else " (entry cleared: sealed schedule at the next trunk boundary)")
            )

    def _apply_accum(self, active: Mapping[str, Any], completed: int) -> None:
        entry = active.get(ENTRY_GOVERNOR)
        key = None if entry is None else (entry.accum_target_multiplier, entry.accum_freeze)
        if key == self._accum_applied:
            return
        self._accum_applied = key
        wants = entry is not None and (entry.accum_target_multiplier is not None or entry.accum_freeze is not None)
        if wants and self.accum_align is None:
            seq = int(self.controls.sequence)
            if self._governor_unavailable_logged != seq:
                self._governor_unavailable_logged = seq
                self._safe_log(
                    f"runtime_controls_governor_unavailable step={int(completed)} rank={self.rank} "
                    f"sequence={seq} reason=no_accum_aligner (MESH_ACCUM_ALIGN=1 required: the micro count is "
                    "baked into captured CUDA graphs without it)"
                )
            return
        applied = apply_accum_controls(entry, self.accum_align)
        if self.rank == 0 and self.accum_align is not None:
            self._safe_log(
                f"runtime_controls_accum step={int(completed)} sequence={int(self.controls.sequence)} "
                f"accum_target_multiplier={applied['accum_target_multiplier']} accum_freeze={applied['accum_freeze']}"
            )

    def _apply_checkpoint(self, active: Mapping[str, Any], completed: int) -> None:
        if self.rank != 0:
            return
        entry = active.get(ENTRY_CHECKPOINT)
        if entry is None:
            return
        key = (int(self.controls.sequence), int(entry.request_step))
        if key in self._checkpoint_done:
            return
        self._checkpoint_done.add(key)
        try:
            schedule_checkpoint_request(
                int(entry.request_step), save_schedule=self.save_schedule, completed=int(completed), log=self._safe_log,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - a control must never kill training
            self._safe_log(f"runtime_controls_checkpoint_FAILED step={int(completed)} "
                           f"err={type(exc).__name__}: {str(exc)[:160]}")

    def _apply_expert_repair(self, active: Mapping[str, Any], completed: int) -> None:
        """Once per document sequence, on EVERY rank (each rank owns/holds
        its own expert rows).  Never raises into the step loop."""
        entry = active.get(ENTRY_EXPERT_REPAIR)
        if entry is None or not entry.overrides():
            return
        seq = int(self.controls.sequence)
        if seq in self._expert_repair_done:
            return
        self._expert_repair_done.add(seq)
        if self.expert_repair is None:
            if self._expert_repair_unavailable_logged != seq:
                self._expert_repair_unavailable_logged = seq
                self._safe_log(
                    f"runtime_controls_expert_repair_unavailable step={int(completed)} rank={self.rank} "
                    f"sequence={seq} reason=no_expert_lane"
                )
            return
        try:
            counts = apply_expert_repair(entry, self.expert_repair)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - a control must never kill training
            self._safe_log(
                f"runtime_controls_expert_repair_FAILED step={int(completed)} rank={self.rank} sequence={seq} "
                f"err={type(exc).__name__}: {str(exc)[:160]}"
            )
            return
        self.expert_repairs_applied += 1
        self._safe_log(
            f"runtime_controls_expert_repair step={int(completed)} rank={self.rank} sequence={seq} "
            f"force_keyframe={counts['force_applied']}/{counts['force_selected']} "
            f"resync={counts['resync_applied']}/{counts['resync_selected']}"
        )

    # -- governor hold (rank-0 verdict, box-uniform) --------------------------------

    def _verdict(self, completed: int, active: Mapping[str, Any]) -> dict:
        return governor_verdict(
            active.get(ENTRY_GOVERNOR), completed=int(completed), controller=self.controller, own_node=self.own_node,
            owner_nodes=self.owner_nodes, owner_node_ids=self._owner_node_ids(), fresh_s=self.fresh_s,
        )

    def _cpu_controls_enabled(self):
        from mesh.runtime.host_pre_collectives import cpu_controls_enabled
        return cpu_controls_enabled(self.group)

    def _control_device(self):
        if self.world_size > 1 and self._cpu_controls_enabled():
            return "cpu"
        return self.device

    def _broadcast_hold(self, hold: bool) -> bool:
        if self.world_size <= 1 or not self.broadcast:
            return bool(hold)
        import torch

        dist = self._dist_mod()
        if self._verdict_buffer is None:
            self._verdict_buffer = torch.zeros(1, dtype=torch.int64, device=self._control_device())
        wire = self._verdict_buffer
        if self.rank == 0:
            wire[0] = 1 if hold else 0
        dist.broadcast(wire, src=0, group=self.group)
        return bool(int(wire.item()))

    def _apply_owner_step_every(self, active: Mapping[str, Any], *, agreed_value=None) -> None:
        """``owner_step_every`` (r37 A6): adapter_lr's merge semantics -- the
        ACTIVE entry's value, or None (cleared/expired = the sealed cadence),
        handed to the optimizer every step; it lands at the optimizer's next
        window boundary. The DECISION is rank 0's, broadcast as one int64 on
        every step (Review r1 #1): the document is identical on every rank but
        a ``ttl_s`` expiry is evaluated against each rank's clock, and ranks
        straddling the deadline at a window boundary would otherwise open
        windows of different K and desynchronize the box-sync collectives.
        0 = None, -1 = rank 0 could not read the controls (nobody applies)."""
        if agreed_value is not None:
            if agreed_value >= 0:
                self.owner_step_every_sink(None if agreed_value == 0 else int(agreed_value))
            return
        wire_value = -1
        if self.rank == 0 and not getattr(self.controls, "read_unconfirmed", False):
            entry = active.get(ENTRY_OWNER_STEP_EVERY)
            wire_value = 0 if entry is None else int(entry.every)
        if self.world_size > 1 and self.broadcast:
            import torch

            dist = self._dist_mod()
            if self._cadence_buffer is None:
                self._cadence_buffer = torch.zeros(1, dtype=torch.int64, device=self._control_device())
            wire = self._cadence_buffer
            if self.rank == 0:
                wire[0] = wire_value
            dist.broadcast(wire, src=0, group=self.group)
            wire_value = int(wire.item())
        elif self.rank != 0:
            # no broadcast lane (world 1 / MESH_RUNTIME_CONTROLS_BROADCAST=0):
            # every rank evaluates its own document, as every other entry does
            if getattr(self.controls, "read_unconfirmed", False):
                return
            entry = active.get(ENTRY_OWNER_STEP_EVERY)
            wire_value = 0 if entry is None else int(entry.every)
        if wire_value < 0:
            return
        self.owner_step_every_sink(None if wire_value == 0 else int(wire_value))

    def _hold(self, completed: int, active: Mapping[str, Any], *, initial_verdict=None, initial_hold=None) -> float:
        verdict = initial_verdict if initial_verdict is not None else (
            self._verdict(completed, active) if self.rank == 0 else {"hold": False, "reason": REASON_NONE})
        hold = self._broadcast_hold(bool(verdict["hold"])) if initial_hold is None else initial_hold
        if not hold:
            return 0.0
        started = self.clock()
        self.holds += 1
        if self.rank == 0:
            self._safe_log(
                "runtime_controls_hold_ENTERED="
                + json.dumps({"step": int(completed), "sequence": int(self.controls.sequence), **verdict}, sort_keys=True)
            )
        if self.quiesce_clock is not None:
            self.quiesce_clock.enter()
        try:
            while True:
                self.sleep_fn(self.hold_poll_s)
                hold = False
                if self.rank == 0:
                    # step-less re-read: a cleared file / newer document /
                    # ttl_s expiry releases; the doc rides the next loop-top sync
                    self.controls.safe_poll(None)
                    active_now = self.controls.active(int(completed), self.clock())
                    self.controls.note_applied(int(completed))
                    verdict = self._verdict(completed, active_now)
                    hold = bool(verdict["hold"])
                if not self._broadcast_hold(hold):
                    break
        finally:
            if self.quiesce_clock is not None:
                self.quiesce_clock.exit()
            # Every rank left the same hold (the release is the collective
            # verdict): the next loop-top sync polls on every rank so a
            # document rank 0 accepted during the hold is installed fleet-wide
            # before any rank applies it (Review round-4).
            self.controls.force_next_sync()
        held = max(0.0, self.clock() - started)
        self.held_s_total += held
        if self.rank == 0:
            self._safe_log(
                "runtime_controls_hold_RELEASED="
                + json.dumps({"step": int(completed), "held_s": round(held, 1), **verdict}, sort_keys=True)
            )
        return held

    # -- the loop-top call -------------------------------------------------------------

    def _apply_fold_cadence(self, active, completed: int) -> None:
        entry = active.get("fold_cadence")
        if entry is not None and entry != getattr(self, "_fold_cadence_seen", None):
            try:
                from dataclasses import asdict
                if self.controller is None:
                    raise ValueError("expert lane unavailable")
                self.controller.configure_fold_policy(asdict(entry), completed)
                # A missing predecessor can arrive later via owner healing.
                # Only successful staging consumes this document entry.
                self._fold_cadence_seen = entry
                self._fold_cadence_accepted = entry
            except ValueError as exc:
                self._safe_log(f"runtime_controls_fold_cadence_REJECTED step={completed} reason={exc}")
        if self.controller is not None:
            coord = getattr(getattr(self.controller, "bridge", None), "coordinator", None)
            apply = getattr(coord, "apply_fold_policy", None)
            if apply is not None:
                from mesh.runtime.fold_cadence import policy_state
                state = policy_state(coord)
                if state is not None and self.world_size > 1:
                    # An owner response may reach only the box's capture leader.
                    # Reconcile CPU policy state before ANY rank arms capture.
                    import torch
                    dist = self._dist_mod()
                    local = state.state_dict()
                    version = local["policies"][-1]["policy_version"]
                    committed = local["committed_version"]
                    bounds = torch.tensor([version, -version, committed, -committed], dtype=torch.int64, device=self._control_device())
                    dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self.group)
                    maximum, negative_minimum, commit_max, commit_negative_min = (int(v) for v in bounds.tolist())
                    if maximum != -negative_minimum or commit_max != -commit_negative_min:
                        # The newest history and highest commit watermark can
                        # live on different ranks after partial delivery.
                        roots = torch.tensor([self.rank if version == maximum else self.world_size,
                                              self.rank if committed == commit_max else self.world_size],
                                             dtype=torch.int64, device=self._control_device())
                        dist.all_reduce(roots, op=dist.ReduceOp.MIN, group=self.group)
                        histories = []
                        for root in dict.fromkeys(roots.tolist()):
                            payload = [local if self.rank == root else None]
                            dist.broadcast_object_list(payload, src=root, group=self.group, device=self._control_device())
                            histories.append(payload[0])
                        for history in histories:
                            self.controller.receive_fold_policy_response({"fold_cadence": history})
                self.controller.advance_fold_policy(completed)
                ack_key = (self.controls.sequence, entry)
                if (self.rank == 0 and entry is not None and entry == getattr(self, "_fold_cadence_accepted", None)
                        and ack_key != getattr(self, "_fold_cadence_acked", None)):
                    self._fold_cadence_acked = ack_key
                    from dataclasses import asdict
                    from mesh.runtime.fold_cadence import policy_digest
                    self._safe_log("runtime_controls_fold_cadence_staged=" + json.dumps(
                        {"sequence": self.controls.sequence, "policy_version": entry.policy_version,
                         "step": completed, "phase": entry.phase, "policy_digest": policy_digest(asdict(entry))}, sort_keys=True))

    def step_top(self, completed: int) -> dict:
        """Sync + apply everything for ``completed``; returns
        ``{"changed", "active", "held_s", "accum_freeze"}``. Runs on EVERY rank."""
        changed = sync_across_ranks(
            self.controls, int(completed), rank=self.rank, world_size=self.world_size, device=self.device,
            group=self.group, broadcast=self.broadcast,
        )
        active = self.controls.active(int(completed), self.clock())
        self.controls.note_applied(int(completed))
        self._apply_log(active)
        self._apply_lr(active, int(completed))
        self._apply_wd(active, int(completed))
        self._apply_family_lr(active, int(completed))
        self._apply_clip(active, int(completed))
        if self.adapter_lr_sink is not None and not getattr(self.controls, "read_unconfirmed", False):
            adapter_entry = active.get("adapter_lr")
            self.adapter_lr_sink(None if adapter_entry is None else adapter_entry.ratio)
        _merge_verdict = (self.world_size > 1 and self.broadcast and self.controls.enabled
                          and self._cpu_controls_enabled())
        if self.owner_step_every_sink is not None and not _merge_verdict:
            self._apply_owner_step_every(active)
        held = 0.0
        _initial_verdict = None
        _initial_hold = None
        if _merge_verdict:
            import torch
            _initial_verdict = self._verdict(int(completed), active) if self.rank == 0 else {"hold": False, "reason": REASON_NONE}
            cadence = -1
            if self.rank == 0 and not getattr(self.controls, "read_unconfirmed", False):
                entry = active.get(ENTRY_OWNER_STEP_EVERY)
                cadence = 0 if entry is None else int(entry.every)
            wire = getattr(self, "_combined_verdict_buffer", None)
            if wire is None:
                wire = self._combined_verdict_buffer = torch.zeros(2, dtype=torch.int64, device="cpu")
            if self.rank == 0:
                wire[0], wire[1] = cadence, int(_initial_verdict["hold"])
            self._dist_mod().broadcast(wire, src=0, group=self.group)
            cadence, hold = wire.tolist()
            if self.owner_step_every_sink is not None:
                self._apply_owner_step_every(active, agreed_value=int(cadence))
            _initial_hold = bool(hold)
        # Install the agreed cadence before density/fold/checkpoint/repair
        # hooks can inspect it. Enforce the hold after applying those controls.
        self._apply_density(active, int(completed))
        self._apply_fold_cadence(active, int(completed))
        self._apply_accum(active, int(completed))
        self._apply_checkpoint(active, int(completed))
        self._apply_expert_repair(active, int(completed))
        if self.controls.enabled:
            # Every rank joins the verdict broadcast on every step (one int64;
            # `enabled` is per-process config, identical on every rank of the
            # box): the collective count never depends on the document or on
            # the verdict, so a rank that failed to install a document can
            # never desynchronize the hold.
            held = self._hold(int(completed), active, initial_verdict=_initial_verdict, initial_hold=_initial_hold)
        governor = active.get(ENTRY_GOVERNOR)
        # This is the fleet controls document's count, never the local aligner's
        # decision (which can also be pinned by phase/box policy).
        freeze = governor.accum_freeze if governor is not None and self.accum_align is not None else None
        if self.rank == 0:
            self.host_profile.request(active.get("profile"), self.controls.sequence, int(completed))
            self.host_profile.begin_step(int(completed), getattr(self.controller, "_metrics", {}))
        return {"changed": bool(changed), "active": sorted(active), "held_s": held, "accum_freeze": freeze}

    def step_metrics(self, completed: int | None = None) -> dict[str, float]:
        out = self.controls.step_metrics(completed)
        out["runtime_controls.holds"] = float(self.holds)
        out["runtime_controls.held_s_total"] = float(self.held_s_total)
        out["runtime_controls.expert_repairs_applied"] = float(self.expert_repairs_applied)
        out["runtime_controls.wd_multiplier"] = float(self.wd_multiplier)
        out["runtime_controls.lr_multiplier"] = float(self.lr_multiplier)
        out["runtime_controls.expert_lr_multiplier"] = float(self.expert_lr_multiplier)
        out["runtime_controls.lr_shape_active"] = 1.0 if self.lr_shape_active else 0.0
        out["runtime_controls.density"] = float(self.density_rda) if self.density_rda is not None else 0.0
        out["runtime_controls.density_override"] = 1.0 if self.density_rda is not None else 0.0
        out["runtime_controls.clip_override"] = 1.0 if self.clip_override else 0.0
        return out

    def print_extra(self, row: Mapping[str, Any], completed: int) -> None:
        """Rank 0, after the step line: the requested row keys."""
        if self.rank != 0 or not self._extra_keys:
            return
        payload: dict[str, Any] = {"step": int(completed)}
        for key in self._extra_keys:
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = float(value)
                if not math.isfinite(value):
                    value = None
            elif value is not None and not isinstance(value, (str, bool)):
                value = str(value)[:120]
            payload[key] = value
        self._safe_log("runtime_controls_extra=" + json.dumps(payload, sort_keys=True))
