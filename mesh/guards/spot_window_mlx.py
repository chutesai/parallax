"""The learner side of an audit window for the Mac (MLX) learner: the reset `mesh/guards/spot_window.py`
makes for the torch learner, made on an `MLXLegacyTrunkAdapter` and its `ResidentSession`.

Selected by the same sealed keys and nothing else (`update_guards.spot_data_span` + `spot_audit_every`);
attached by one line of the trunk binding beside the torch hook. Keys absent, or the adapter is not the MLX
one: nothing is attached and the learner does exactly what it did.

The rule, the selection, the marker, the deferral of installs, the decision which offer is an audit offer:
all of it is `spot_window.AuditWindows` (this class is a subclass; the wrappers are its `_wrap`, unchanged).
What is the Mac's own:

  THE RESET (`begin`), on the trainer thread at an optimizer boundary, under the participant's lock:
    live trunk weights   := the published version each slot holds: written into the shadow (which first gets
                            memory of its own: a view of a device array is never written through), then
                            `push_to_mlx` of every fragment (the router fragment's prices too);
    residuals, counters  := 0 (the `TrunkLearner`'s: the torch code, mirrored line for line);
    optimizer state      := `MainOptimizer.fresh(params)`: every moment zero, every step zero, int8 Muon
                            scales one. At attach the session's own state is compared with it tensor by
                            tensor; where a freshly joined learner's state is NOT that (an export with warm
                            moments) the rows seen at attach are kept and put back instead;
    adapters             := the rows the session held at attach (kept by reference: device arrays are never
                            changed in place), when the expert versions held are still the attach-time ones;
                            otherwise the adapters and their optimizer rows are left alone and the marker's
                            expert digest says so (the torch rule);
    router prices        := with the router family sealed they are the router fragment's and go back to its
                            published version with the trunk; without it no record carries them, and the
                            attach-time rows are put back with the adapters (found by the GPU form of the
                            test: every step moves them);
    session              := the accumulation window empty, `last_step_counts` empty, derived weight caches
                            dropped.
  NOT reset, on purpose: the session's step and token counters and its random generator (the external
  bookkeeping checks them every step; the stochastic rounding seeds are keyed by the step counter, which a
  replay reads from the span's first step), the schedule clock, the expert banks.

  THE RATE of a step is what `MainOptimizer.update` was given for the trunk tensors at that step. A marker
  signs ONE rate per step: when the trunk tensors were not all given the same rate the window is not
  marked (`rates_differ_between_trunk_tensors`).

Limits, said plainly:
  * NOTHING replays a Mac's window today: there is no MLX construction of the validator's replay stack. A
    home that judges a Mac's audit offer with the Spark construction compares two different arithmetics.
  * Two runs of the MLX learner from the same state on the same data are NOT bit equal with the default
    kernels (measured: `an unpublished measurement`). The reset itself IS exact: the state after it is
    the same bytes every time (the test compares them). So what an audit window gives for a Mac today is
    the part judged without arithmetic (the residual is zero by rule, so any debt lane content is a
    mismatch) and a tolerance judgement of the fresh lane;
  * a learner attached after it stepped, a learner inside an accumulation window, an OWNER session (its
    dense expert optimizer is not covered): no reset, `trunk_AUDIT_UNAVAILABLE`, as for torch;
  * the adapters' attach-time rows stay alive beside the live ones once training moved them (a second copy
    of the adapters: NOT sized for the launch shape, like the torch form's copy);
  * the assignment counters the Mac's EXPERT binding keeps on the host are not reachable from the trunk
    binding and are not reset (they feed the expert lane's evidence, not the trunk step);
  * sealed `spot_continuation` is NOT built for the Mac: it keeps no journal and chains nothing (logged once,
    `trunk_AUDIT_CONTINUATION_UNAVAILABLE`). A home that asks for chained offers finds a Mac's ordinary
    offers unchained; a run that seals the continuation must not admit Macs;
  * the learner's part of `begin` mirrors `AuditWindows.begin` as it is WITHOUT a journal; a change of that
    part there has to be made here too (the test's numpy form runs without MLX).
"""
from __future__ import annotations

import collections
import threading
from typing import Any, Mapping

from mesh.guards import spot_audit as A
from mesh.guards.spot_window import AuditWindows, _beacon_of_transport


def mlx_expert_versions(session: Any) -> list[tuple[int, int, int, int]]:
    """(layer, expert, base version, scale version) of every expert the session holds, in order: the shape of
    `spot_stack.expert_versions`."""
    out = []
    for (layer, expert), row in sorted(dict(getattr(session, "expert_metadata", {}) or {}).items()):
        meta = row[0] if isinstance(row, (tuple, list)) and row else {}
        out.append((int(layer), int(expert), int(meta.get("base_version", 0)), int(meta.get("scale_version", 0))))
    return out


def _leaves(row: Mapping[str, Any]):
    for key in sorted(row):
        value = row[key]
        if type(value) is tuple:
            for i, x in enumerate(value):
                yield f"{key}/{i}", x
        else:
            yield key, value


def _same_bytes(a: Any, b: Any) -> bool:
    """Bit equality of two arrays of the session's array type (device arrays are read once, at attach)."""
    import numpy as np

    if tuple(getattr(a, "shape", ())) != tuple(getattr(b, "shape", ())) or str(getattr(a, "dtype", "")) != str(getattr(b, "dtype", "")):
        return False
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        mx = None
    if mx is not None and isinstance(a, mx.array):
        ra, rb = mx.contiguous(a).reshape(-1).view(mx.uint8), mx.contiguous(b).reshape(-1).view(mx.uint8)
        return bool(mx.array_equal(ra, rb).item())
    return np.ascontiguousarray(np.asarray(a)).tobytes() == np.ascontiguousarray(np.asarray(b)).tobytes()


class MLXAuditWindows(AuditWindows):
    """`AuditWindows` for an `MLXLegacyTrunkAdapter` (module docstring)."""

    def __init__(self, adapter: Any, run_object: Mapping[str, Any], participant_id: str, incarnation: int) -> None:
        # the fields of `AuditWindows.__init__`, which itself copies the torch learner's private state
        self.adapter = adapter
        self.learner = learner = adapter.learner
        self.session = session = adapter._session
        self.sealed = dict(run_object.get("update_guards") or {})
        self.every = A.rule_b(self.sealed)
        self.run_id = str(run_object.get("run_id", ""))
        self.routers = [int(s.layout.fragment_id) for s in learner._slots if s.layout.router]
        self.n = len(learner._slots)
        self.mod = A.modulus(self.every, self.n - len(self.routers))
        self.H = int(learner.cfg.H)
        self.L = max(1, min(self.H, int(self.sealed.get("spot_audit_steps", 0) or self.H)))
        self.beacon_of = _beacon_of_transport(learner.transport)
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.selected: dict[int, list[int]] = {}
        self.accepted_base: dict[int, int] = {}
        self.window: dict[str, Any] | None = None
        self.windows: "collections.deque[dict]" = collections.deque(maxlen=4)
        self.marked: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
        self.disabled = False
        self.select_all = False
        self.residual_check = True
        # sealed spot_continuation is NOT built for the Mac: no journal, its offers outside audit windows are
        # not chained (said once in the log below). The base class's continuation branches all ask for the
        # journal, so without one the wrappers do exactly what rule B alone does.
        self.journal = None
        self._neutral: set[str] = set()
        if self.sealed.get("spot_continuation"):
            from mesh.runtime.trunk_syncer.learner import _log_event as _say
            _say("trunk_AUDIT_CONTINUATION_UNAVAILABLE", {"node": learner.node_id, "backend": "mlx",
                                                         "why": "the continuation journal is not built for the MLX learner: its ordinary offers are not chained"})
        self.stats = {"records_seen": 0, "selected": 0, "windows": 0, "windows_broken": 0, "audit_offers": 0, "owed_offers_withheld": 0,
                      "installs_deferred_polls": 0, "steps_discarded": 0, "unmarkable": 0, "units_per_window": [], "not_at_a_boundary": 0}
        self.backend = "mlx"
        self._trunk_names = sorted(set(adapter._canon_to_mlx.values()))
        self._last_rates: dict[str, float] | None = None
        self._updates = 0
        self._updates_noted = 0
        self.fresh = None
        why = self._why_unavailable()
        if why is None:
            self.fresh = self._take_fresh()
        else:
            from mesh.runtime.trunk_syncer.learner import _log_event
            _log_event("trunk_AUDIT_UNAVAILABLE", {"node": learner.node_id, "backend": "mlx", "why": why,
                                                   "steps": int(dict(getattr(session, "counters", {}) or {}).get("steps", 0))})
        self._watch_rates()
        self._wrap()

    # ---- the fresh state --------------------------------------------------------------------------
    def _why_unavailable(self) -> str | None:
        session = self.session
        if int(dict(getattr(session, "counters", {}) or {}).get("steps", 0)) != 0:
            return "attached to a learner that already stepped"
        if int(getattr(getattr(session, "window", None), "microsteps", 0) or 0) != 0:
            return "attached inside an accumulation window"
        if getattr(session, "owner", None) is not None:
            return "an owner session: its dense expert optimizer is not covered by the reset"
        if not callable(getattr(getattr(session, "optimizer", None), "fresh", None)):
            return "the session's optimizer cannot build a fresh state"
        return None

    def _take_fresh(self) -> dict:
        """What is kept from attach: the adapter rows (references), the expert versions, and the optimizer rows
        of every tensor whose attach-time state is not `MainOptimizer.fresh`'s (normally none)."""
        session = self.session
        params = session.model.params
        built = session.optimizer.fresh(params)
        kept: dict[str, dict] = {}
        for name, row in session.optimizer_state.items():
            ref = built.get(name)
            same = ref is not None and [k for k, _ in _leaves(row)] == [k for k, _ in _leaves(ref)] \
                and all(_same_bytes(x, y) for (_k, x), (_k2, y) in zip(_leaves(row), _leaves(ref)))
            if not same:
                kept[name] = dict(row)
        adapters = {n: a for n, a in params.items() if ".experts." in n}
        # the router prices are moved by every step; a run WITH the router family carries them in the router
        # fragment (they are in the shadow and go back to the published version), a run without it carries
        # them in no record: then the attach-time rows are kept, like any model tensor outside the trunk
        carried = set(getattr(self.adapter, "_canon_to_beta", {}).values())
        prices = {i: a for i, a in dict(getattr(session.model, "beta", {}) or {}).items() if i not in carried}
        return {"adapters": adapters, "prices": prices, "optimizer_kept": kept, "experts": mlx_expert_versions(session),
                "optimizer_is_fresh": not kept, "adapter_tensors": len(adapters)}

    def _fresh_optimizer(self, params: Mapping[str, Any], genesis: bool) -> dict:
        session = self.session
        out = session.optimizer.fresh(params)
        for name, row in self.fresh["optimizer_kept"].items():
            out[name] = dict(row)
        if not genesis:
            # the expert versions moved: the adapters are left alone, and so are their optimizer rows
            for name in params:
                if ".experts." in name:
                    out[name] = dict(session.optimizer_state[name])
        return out

    # ---- the rate each step applied -----------------------------------------------------------------
    def _watch_rates(self) -> None:
        optimizer = getattr(self.session, "optimizer", None)
        original = getattr(optimizer, "update", None)
        if not callable(original):
            return

        def update(params, grads, state, **kw):  # noqa: ANN001  (trainer thread, inside the session's step)
            out = original(params, grads, state, **kw)
            rates = kw.get("rates")
            self._last_rates = dict(rates) if isinstance(rates, Mapping) else None
            self._updates += 1
            return out

        optimizer.update = update

    def _trunk_rate(self) -> float | None:
        """The one rate the last optimizer update gave every trunk tensor, or None (no update since the last
        step that was noted, or the trunk tensors were not all given one rate)."""
        rates = self._last_rates
        if rates is None or self._updates == self._updates_noted:
            return None
        got = {float(rates[n]) for n in self._trunk_names if n in rates}
        return got.pop() if len(got) == 1 else None

    def _note_rate(self, w: dict, step: int) -> None:
        lr = self._trunk_rate()
        self._updates_noted = self._updates
        if lr is None or step != int(w["start_step"]) + len(w["rates"]):
            w["valid"] = False
            w.setdefault("broken", "rates_differ_between_trunk_tensors_or_step_missed")
        w["rates"].append(float(lr) if lr is not None else 0.0)

    # ---- the reset ----------------------------------------------------------------------------------
    def _at_boundary(self) -> bool:
        session = self.session
        return not (getattr(session, "_active", False) or getattr(session, "_checkpointing", False)
                    or int(getattr(getattr(session, "window", None), "microsteps", 0) or 0) != 0)

    def _reset_session(self, genesis: bool) -> None:
        """The session's side: adapters, optimizer state, window, counters of the last step (module docstring)."""
        from mesh.participant.backends.mlx_native.accumulation import GradientWindow
        from mesh.participant.backends.mlx_native.research_loader import LOCK

        session = self.session
        with LOCK:                                     # the lock every `ResidentSession` method takes
            if not self._at_boundary():
                raise RuntimeError("the audit reset is made at an idle optimizer boundary only")
            params = dict(session.model.params)
            if genesis:
                params.update(self.fresh["adapters"])
            optim = self._fresh_optimizer(params, genesis)
            session.optimizer.validate_state(params, optim)
            xp = getattr(session.optimizer, "xp", None)
            if getattr(xp, "__name__", "") == "mlx.core":
                xp.eval(params, optim)
                xp.synchronize()
            with self.adapter._commit_guard_ctx():
                session.model.params = params
                session.optimizer_state = optim
                if genesis and self.fresh["prices"]:
                    prices = dict(session.model.beta)
                    prices.update(self.fresh["prices"])
                    session.model.beta = prices
                session.last_step_counts = {}
                session.window = GradientWindow(int(session.window.count))
                if getattr(session, "optimized_recipe", False):
                    from mesh.participant.backends.mlx_native.session import _clear_step_weight_caches
                    _clear_step_weight_caches()
                refresh = getattr(session, "_refresh_warm", None)
                if callable(refresh):
                    refresh()

    def begin(self, fragment_id: int, version: int, step: int) -> bool:
        """THE RESET (module docstring). Trainer thread, between two steps. The learner's part is
        `AuditWindows.begin` line for line; the device part is the Mac's."""
        import torch
        from mesh.runtime.trunk_syncer.learner import _log_event

        learner, adapter, session = self.learner, self.adapter, self.session
        if self.fresh is None:
            return False
        if not self._at_boundary():
            self.stats["not_at_a_boundary"] += 1
            return False
        rows = mlx_expert_versions(session)
        genesis = rows == list(self.fresh["experts"])
        versions = [int(s.version) for s in learner._slots]
        marker = A.pack_marker(fragment_id, version, versions, A.expert_digest(rows))
        if marker is None:
            self.stats["unmarkable"] += 1
            return False
        names = list(dict.fromkeys(v.name for s in learner._slots for v in s.layout.views))
        with adapter._participant_lock_ctx():
            adapter.pull_from_mlx(names, writable=True)        # memory of its own for every tensor about to be written
            discarded = 0
            had_pending: dict[int, bool] = {}
            unanchored: list[int] = []
            with torch.no_grad(), learner._swap_lock:
                for slot in learner._slots:
                    fid = int(slot.layout.fragment_id)
                    with slot.lock:
                        learner._await_pending_fold(slot)
                        pend = slot.pending
                        if pend is not None and pend.refused and not pend.encoded and not pend.inflight:
                            learner._settle_pending(slot, pend)       # an unsent window: discarded with the rest
                            pend = None
                        had_pending[fid] = pend is not None
                        named = slot.layout.named(slot.pub)
                        for view in slot.layout.views:
                            for alias in learner._aliases:
                                if view.name in alias:
                                    target = view.select(alias[view.name])
                                    target.copy_(named[view.key].to(device=target.device, dtype=target.dtype))
                        if slot.layout.router:
                            if slot.pending is not None:
                                learner._settle_pending(slot, slot.pending)
                            slot.router_captures = {}
                            slot.router_capture_versions = {}
                            slot.router_anchor = None
                            slot.router_anchor_consumed = None
                            slot.router_last_capture_step = int(step)
                            slot.router_installed = slot.pub.detach().to(dtype=torch.float32, device="cpu").clone()
                        else:
                            if fid != int(fragment_id):
                                discarded += int(slot.c_steps)
                            slot.e.zero_()
                            slot.carried_steps = slot.carried_tokens = 0
                            slot.captured_steps = slot.captured_tokens = 0
                            if not slot.anchored:
                                unanchored.append(fid)
                                slot.anchored = True
                        slot.c_steps = slot.c_tokens = 0
                        slot.window_base = None
                adapter.push_to_mlx(names)                     # live weights := published, on the device
                self._reset_session(genesis)
            if getattr(adapter, "shadow_zero_copy", False):
                adapter.pull_from_mlx(names)                   # back to views of the session's arrays
        self._last_rates = None
        self._updates_noted = self._updates
        digests = [str(s.digest) for s in learner._slots]
        w = {"fragment": int(fragment_id), "version": int(version), "marker": marker, "start_step": int(step) + 1, "end_step": int(step) + self.L,
             "versions": versions, "digests": digests, "rates": [], "valid": True, "had_pending": had_pending, "genesis_experts": bool(genesis),
             "unanchored": unanchored, "offers": 0, "backend": "mlx",
             "root": A.reset_root(self.run_id, int(learner.node_id), int(learner.incarnation), int(step) + 1, versions, digests, int(marker[5]))}
        self.window = w
        self.windows.append(w)
        self.stats["windows"] += 1
        self.stats["steps_discarded"] += discarded
        _log_event("trunk_AUDIT_WINDOW", {"node": learner.node_id, "backend": "mlx", "fragment": int(fragment_id), "record_version": int(version),
                                          "first_step": int(step) + 1, "last_step": int(step) + self.L, "fragment_steps_discarded": discarded,
                                          "genesis_experts": bool(genesis), "optimizer_is_fresh": bool(self.fresh["optimizer_is_fresh"])})
        return True


def attach_mlx_audit(adapter: Any, run_object: Mapping[str, Any], participant_id: str, incarnation: int) -> MLXAuditWindows | None:
    """The trunk binding's one hook for the Mac learner. Rule B not sealed, or not the MLX adapter (the torch
    adapter has `params` and `_bindings` and is served by `spot_window.attach_native_audit`): nothing."""
    sealed = run_object.get("update_guards") if isinstance(run_object, Mapping) else None
    if not A.rule_b(sealed if isinstance(sealed, Mapping) else None):
        return None
    if getattr(adapter, "learner", None) is None or hasattr(adapter, "_bindings"):
        return None
    session = getattr(adapter, "_session", None)
    if session is None or not isinstance(getattr(adapter, "shadow", None), Mapping) \
            or not callable(getattr(adapter, "push_to_mlx", None)) or not callable(getattr(adapter, "pull_from_mlx", None)):
        return None
    if getattr(adapter.learner, "audit_windows", None) is not None:
        return None
    return MLXAuditWindows(adapter, run_object, str(participant_id), int(incarnation))


__all__ = ("MLXAuditWindows", "attach_mlx_audit", "mlx_expert_versions")
