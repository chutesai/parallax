"""The learner side of an audit window (rule B of `mesh/guards/spot_audit.py`; sealed
`update_guards.spot_data_span` + `spot_audit_every`), for the native torch learner.

Attached by the trunk binding's one hook (`attach_native_audit`, beside the span and the state commitment
hooks in `mesh/runtime/legacy_trunk_binding.py`); with the keys absent nothing is attached and the learner
does exactly what it did. Nothing of the 6,000-line learner is edited: its methods are wrapped.

What the wrappers do, and on which thread:

  swap_installs      (trainer) after every install: is the record just installed selected for this learner
                     (`spot_audit.selected` with the beacon of that record's proof)? An install INSIDE a
                     window can only come from a path that does not ask `poll_installs` (a forced hydrate):
                     it ends the window unmarked.
  _resolve_pending   (poll thread) remembers the base of this learner's last ACCEPTED offer per fragment:
                     the lower end of rule OWED, as the validator reads it from the same records.
  swap_ready_installs (trainer, the adapter's safe point after each step) begins a window when a fragment
                     owes one and can offer at its end (`begin`): THE RESET.
  poll_installs      (trainer) hands nothing over while a window is open: staged installs wait (the poll
                     thread goes on staging records; the native learner has no other deferral: the sealed
                     `install_on_turn` is the simulator's learner's only).
  on_step_completed  (trainer) notes the learning rate each step of the window applied, ends the window
                     after its last step.
  _build_offer       (offer worker) decides whether THIS offer is an audit offer: captured inside a window,
                     covering exactly the steps since the reset, on the version held at the reset, from a
                     residual that is still zero. Then the span carries the marker and the rates and the
                     state root is the public reset root. An offer of a fragment that OWES an audit and is
                     not an audit offer is not built at all (`AuditOwed`: the learner keeps the window as it
                     keeps any offer it could not encode, and the next safe point begins a window).

THE RESET (`begin`), under the backend's safe point at an optimizer boundary:
  every trunk fragment's live weights := the published version its slot holds (every alias; the router
  fragment too, whose pending captures are dropped), every residual := 0, the window counters := 0, the
  trunk optimizer, the adapters, the adapter optimizer and the assignment counters := the copy taken when
  this hook was attached to a learner that had not stepped (`spot_stack.fresh_private`: the genesis export
  restored). What is thrown away: the open, uncaptured progress of every other fragment (counted:
  `stats["steps_discarded"]`, fragment-steps) and all carried residual.

What a window yields. At its end only the fragments whose published version did not move (no staged
install) and that had no offer in flight at the reset can offer; the fragment whose record selected the
window is one of them when the learner is on time. The others fold their window into the residual at their
deferred install, as a late window does. So: one exact unit a window for sure.

Limits, said plainly:
  * a learner attached AFTER it stepped (a restart from a local checkpoint) has no fresh copy: it cannot
    reset, never marks an offer, logs `trunk_AUDIT_UNAVAILABLE` once, and will be judged a mismatch on every
    owed window. Audited learners must start from the genesis export;
  * the fresh copy is a second copy of the model's tensors outside the trunk (adapters, buffers, expert
    banks) in memory: fine at the CPU kit shape, NOT sized for the launch shape;
  * expert state (decision B): when the expert versions held are not the genesis ones the expert tensors
    are left alone, the marker's expert digest says so, and the replay refuses the window;
  * a trunk re-warm inside a window (the rate is scaled) ends it unmarked.
"""
from __future__ import annotations

import collections
import threading
from typing import Any, Mapping

from mesh.guards import spot_audit as A


class AuditOwed(Exception):
    """An offer of a fragment that owes an audit window and is not an audit offer: not built."""


def _beacon_of_transport(transport: Any):
    from mesh.guards.spot_verdict import beacon_from_proof

    def beacon_of(fragment_id: int, version: int) -> str | None:
        t = transport
        for _ in range(4):                        # blob transports wrap the relay transport
            fn = getattr(t, "record_proofs", None)
            if callable(fn):
                got = beacon_from_proof((fn() or {}).get(f"{int(fragment_id)}:{int(version)}"))
                return got[1] if got is not None else None
            t = getattr(t, "inner", None) or getattr(t, "_inner", None) or getattr(t, "transport", None)
            if t is None:
                break
        return None

    return beacon_of


class AuditWindows:
    def __init__(self, adapter: Any, run_object: Mapping[str, Any], participant_id: str, incarnation: int) -> None:
        from mesh.guards.spot_stack import fresh_private

        self.adapter = adapter
        self.learner = learner = adapter.learner
        self.sealed = dict(run_object.get("update_guards") or {})
        self.every = A.rule_b(self.sealed)
        self.run_id = str(run_object.get("run_id", ""))
        self.routers = [int(s.layout.fragment_id) for s in learner._slots if s.layout.router]
        self.n = len(learner._slots)
        self.mod = A.modulus(self.every, self.n - len(self.routers))
        self.H = int(learner.cfg.H)
        # sealed spot_audit_steps: the window's length (absent: a whole fragment window). Shorter than H, every
        # fragment that can still offer is captured at the window's last step (`_capture_all`).
        self.L = max(1, min(self.H, int(self.sealed.get("spot_audit_steps", 0) or self.H)))
        self.beacon_of = _beacon_of_transport(learner.transport)
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.selected: dict[int, list[int]] = {}
        self.accepted_base: dict[int, int] = {}
        self._synced_fragments: set[int] = set()
        self.window: dict[str, Any] | None = None
        self.windows: "collections.deque[dict]" = collections.deque(maxlen=4)
        self.marked: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
        self.disabled = False            # an attacker build only (mesh/sim/adversary/native_fraud.py): never reset, never mark
        self.select_all = False          # an attacker build only: treat every installed record as selected
        self.residual_check = True       # an attacker build only turns it off: mark an offer whose residual is not zero
        # sealed spot_continuation (mesh/guards/spot_chain.py): the journal every offer is chained by. Until the
        # first reset, and after anything the journal cannot say, the learner anchors itself before it offers.
        self.journal = None
        self._neutral: set[str] = set()
        self._banked: dict[int, int] = {}
        if self.sealed.get("spot_continuation"):
            from mesh.guards.spot_chain import Journal
            self.journal = Journal(self.run_id, int(learner.node_id), int(incarnation))
        self.stats = {"records_seen": 0, "selected": 0, "windows": 0, "windows_broken": 0, "audit_offers": 0, "owed_offers_withheld": 0,
                      "installs_deferred_polls": 0, "steps_discarded": 0, "unmarkable": 0, "units_per_window": []}
        steps = 0
        health = getattr(getattr(adapter, "_native", None), "health", None)
        if callable(health):
            steps = int(health().get("optimizer_steps", 0) or 0)
        # the source of the fresh private state (mesh/guards/spot_fresh.py): the copy in memory of a learner that has
        # not stepped, as before, unless the process named a directory (`spot_fresh.select`): then the state on disk
        from mesh.guards import spot_fresh
        self.fresh = spot_fresh.source_for(self, steps)
        self._wrap()

    # ---- wiring -----------------------------------------------------------------------------------
    def _wrap(self) -> None:
        learner, adapter = self.learner, self.adapter
        o_swap, o_resolve, o_poll = learner.swap_installs, learner._resolve_pending, learner.poll_installs
        o_step, o_build, o_ready = learner.on_step_completed, learner._build_offer, adapter.swap_ready_installs
        o_span, o_root = getattr(learner, "data_span_fn", None), getattr(learner, "state_commitment_fn", None)
        o_offer, o_undo = learner._maybe_offer, learner._undo_debit
        journal = self.journal

        def swap_installs(ready, **kw):  # noqa: ANN001
            before = {int(s.layout.fragment_id): int(s.version) for s in learner._slots}
            installed = o_swap(ready, **kw)
            if installed:
                self._note_installed(before, installed)
                if journal is not None:
                    after_step = int(getattr(learner, "_step", 0) or 0)
                    if self._ramp_or_hold(after_step):
                        journal.brk("install_under_a_join_ramp_or_hold")     # the fold of this install was scaled or dropped
                    for item in installed:
                        if str(getattr(item, "kind", "")) in ("update", "noop") and self.window is None:
                            journal.note_install(after_step, int(item.fragment_id), int(item.version), banked=int(self._banked.pop(int(item.fragment_id), 0)))
                        else:
                            journal.brk("install_inside_a_window" if self.window is not None else f"install_{getattr(item, 'kind', '')}")
            return installed

        def _maybe_offer(slot, step, **kw):  # noqa: ANN001  (trainer thread: a capture is a journal event)
            prev = slot.pending
            out = o_offer(slot, step, **kw)
            pend = slot.pending
            if pend is not None and pend is not prev:
                if not slot.layout.router and self._ramp_or_hold(int(step)):
                    journal.brk("capture_under_a_join_ramp")               # the offered window is scaled: not replayed
                elif kw.get("terminal"):
                    journal.brk("terminal_flush")
                elif prev is not None and not slot.layout.router:
                    journal.brk("offer_recaptured")           # the earlier offer never left or was refused: not replayed
                else:
                    journal.note_capture(int(step), int(slot.layout.fragment_id), str(pend.offer_id))
            return out

        def _undo_debit(slot, pend, **kw):  # noqa: ANN001
            journal.brk("send_undone")
            if str(pend.offer_id) in self._neutral:
                # an offer of before the reset (see `begin`): refused again, its window and its debit stay out of the residual
                pend.per_class, pend.uncertain, pend.encoded, pend.refused = {}, False, False, True
                pend.refused_reason, pend.inflight, pend.sent_at, pend.pre_debit = str(kw.get("reason", "")), False, None, None
                return None
            return o_undo(slot, pend, **kw)

        o_debit = learner._apply_debit

        def _apply_debit(slot, pend):  # noqa: ANN001
            if str(pend.offer_id) in self._neutral:
                # the debit of an offer of before the reset: the offer is counted as sent, the residual is not touched
                pend.per_class, pend.uncertain, pend.encoded, pend.refused, pend.refused_reason = {}, False, True, False, ""
                pend.debit = None
                pend.sent_at = learner._clock()
                slot.offers += 1
                return None
            return o_debit(slot, pend)

        def _resolve_pending(slot, record, **kw):  # noqa: ANN001
            pend = slot.pending
            oid = pend.offer_id if pend is not None else None
            if journal is not None and pend is not None and not slot.layout.router and not pend.encoded:
                debit = getattr(pend, "debit", None)
                named = any(int(r.node_id) == int(learner.node_id) and str(r.offer_id) == oid for r in record.contributors)
                if pend.inflight and named and debit is not None and debit.pub is slot.pub:
                    pass                                    # the record commits the debit itself, then credits: the usual order
                elif str(oid) in self._neutral and pend.snapshot is None:
                    pass                                    # pre-reset offer neutralized by `begin`: `_bank_window` is a no-op
                elif not pend.inflight and not pend.pre_scale and debit is None and pend.snapshot is not None and str(oid) not in self._neutral:
                    # never handed to the send lane (the record came first, or the offer was withheld): the record
                    # banks the captured window whole. Signed with the install that follows (journal `i`, fourth element 1)
                    self._banked[int(slot.layout.fragment_id)] = 1
                elif (not (pend.inflight and named) and bool(pend.pre_scale) and pend.snapshot is not None
                      and str(oid) not in self._neutral and (debit is None or debit.pub is slot.pub)
                      and getattr(pend, "terminal_prescale", None) is None):
                    # handed to the send lane (`_apply_prescale` ran) and still on its way (or refused before the
                    # record) when a record that does not name it came: the dispatch's pre-scale stands, then the
                    # window is banked whole. Signed with install flag 2 (`ChainReplay._one` replays via `_encode(..., refused=True)`).
                    self._banked[int(slot.layout.fragment_id)] = 2
                else:
                    journal.brk("window_banked_after_its_offer_was_dispatched")
            out = o_resolve(slot, record, **kw)
            try:
                if oid is not None and not slot.layout.router:
                    for row in record.contributors:
                        if int(row.node_id) == int(learner.node_id) and str(row.offer_id) == oid and str(row.disposition) == "accepted":
                            if journal is not None:
                                journal.note_accepted(oid)
                            fid = int(slot.layout.fragment_id)
                            with self._lock:
                                self.accepted_base[fid] = max(int(self.accepted_base.get(fid, -1)), int(record.version) - 1)
            except Exception:  # noqa: BLE001 - bookkeeping of the audit rule never breaks a disposition
                pass
            return out

        def poll_installs():
            if self.window is not None and not self.disabled:
                self.stats["installs_deferred_polls"] += 1
                return []
            return o_poll()

        def on_step_completed(step, tokens_this_step, step_s=None):  # noqa: ANN001
            w = self.window
            if w is not None:
                self._note_rate(w, int(step))
            bits = self._rate_bits_now() if journal is not None else None
            out = o_step(step, tokens_this_step, step_s)
            if w is not None and int(step) >= int(w["end_step"]):
                if self.L < self.H and int(step) == int(w["end_step"]) and w["valid"]:
                    self._capture_all(int(step))
                self._end(w)
            if journal is not None and journal.broken is None:
                log = getattr(learner, "data_span_log", None)
                got = log.step_digests(int(step), int(step)) if log is not None else None
                journal.close_step(int(step), bits, (got or {}).get(int(step)))
            return out

        def swap_ready_installs(*, step=None, phase_timer=None):  # noqa: ANN001
            installed = o_ready(step=step, phase_timer=phase_timer)
            self._maybe_begin(int(adapter.last_step if step is None else step))
            return installed

        def _build_offer(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
            d = None if slot.layout.router else self._decide(slot, pend, job, e_live)
            if d is None and not slot.layout.router and self._must_audit(int(slot.layout.fragment_id), int(pend.version)):
                self.stats["owed_offers_withheld"] += 1
                raise AuditOwed(f"fragment {int(slot.layout.fragment_id)} owes an audit window")
            seg = None
            if journal is not None and not slot.layout.router and not self.disabled:
                if self._forced_debt_suppressed(slot, e_live, kw.get("forced") or {}):
                    journal.brk("forced_debt_suppressed_by_a_throttle")
                seg = journal.segment(int(job.step), int(job.step) - int(job.c_steps) + 1, getattr(learner, "data_span_log", None))
                if seg is None and d is None:
                    # neither an audit offer nor chained: not built (a home's validator would call it a mismatch);
                    # the journal is broken or cannot say this window, and the next safe point anchors again
                    journal.brk("segment_not_sayable")
                    self.stats["unchained_offers_withheld"] = int(self.stats.get("unchained_offers_withheld", 0)) + 1
                    raise AuditOwed(f"fragment {int(slot.layout.fragment_id)} is not chained to an audit reset")
            self._tls.decision = d
            self._tls.chain = seg
            try:
                built = o_build(slot, pend, job, pub, e_live, **kw)
            finally:
                self._tls.decision = None
                self._tls.chain = None
            if d is not None and built is not None:
                with self._lock:
                    self.stats["audit_offers"] += 1
                    d["window"]["offers"] = int(d["window"].get("offers", 0)) + 1
                    self.marked[str(pend.offer_id)] = (int(slot.layout.fragment_id), int(pend.version))
                    while len(self.marked) > 256:
                        self.marked.popitem(last=False)
            return built

        def data_span_fn(fragment_id, job, pend, **kw):  # noqa: ANN001
            d = getattr(self._tls, "decision", None)
            seg = getattr(self._tls, "chain", None)
            if seg is not None:
                kw = dict(kw, chain=seg)
            if d is None:
                fields = o_span(fragment_id, job, pend, **kw)
                if seg is not None and not fields.get("data_span"):
                    raise AuditOwed("the chained window has no span")
                return fields
            kw = dict(kw, audit=d["marker"], rates=d["rates"])
            fields = o_span(fragment_id, job, pend, **kw)
            if not fields.get("data_span"):
                raise AuditOwed("the audit window has no span")
            return fields

        def state_commitment_fn(fragment_id, pend):  # noqa: ANN001
            d = getattr(self._tls, "decision", None)
            return str(d["window"]["root"]) if d is not None else o_root(fragment_id, pend)

        learner.swap_installs = swap_installs
        learner._resolve_pending = _resolve_pending
        learner.poll_installs = poll_installs
        learner.on_step_completed = on_step_completed
        learner._build_offer = _build_offer
        if journal is not None:
            learner._maybe_offer = _maybe_offer
            learner._undo_debit = _undo_debit
            learner._apply_debit = _apply_debit
        adapter.swap_ready_installs = swap_ready_installs
        if o_span is not None:
            learner.data_span_fn = data_span_fn
        if o_root is not None:
            learner.state_commitment_fn = state_commitment_fn
        learner.audit_windows = self

    def _sync_prior_accepted(self, fid: int, up_to: int) -> None:
        """On initial hydrate (e.g. a checkpoint-free restart as a fresh incarnation), seed
        `accepted_base[fid]` from committed relay records for this admitted `node_id` across all
        prior incarnations so an honest restarted learner knows about and performs any owed audit."""
        synced = self.__dict__.setdefault("_synced_fragments", set())
        if fid in synced or int(up_to) < 1:
            return
        synced.add(fid)
        transport = getattr(self.learner, "transport", None)
        poll = getattr(transport, "poll_records", None)
        if not callable(poll):
            return
        since = max(0, int(up_to) - A.SCAN)
        try:
            rows = poll(int(fid), since, max_records=A.SCAN, include_blobs=False)
        except Exception:  # noqa: BLE001 - best-effort sync; falls back to current version
            return
        nid = int(self.learner.node_id)
        best = None
        for rec, _blob in rows or ():
            ver = int(getattr(rec, "version", 0) or 0)
            if ver < 1 or ver > int(up_to):
                continue
            for c in getattr(rec, "contributors", ()) or ():
                if int(getattr(c, "node_id", -1)) == nid and str(getattr(c, "disposition", "")) == "accepted":
                    best = ver - 1 if best is None else max(best, ver - 1)
                    break
        if best is not None:
            with self._lock:
                self.accepted_base[fid] = max(int(self.accepted_base.get(fid, -1)), int(best))

    # ---- selection --------------------------------------------------------------------------------
    def _note_installed(self, before: Mapping[int, int], installed: Any) -> None:
        w = self.window
        if w is not None and not self.disabled:
            w["valid"] = False
            w["broken"] = "install_inside_the_window"
        for item in installed:
            fid = int(item.fragment_id)
            if fid in self.routers:
                continue
            lo, hi = int(before.get(fid, 0)), int(item.version)
            if lo == 0 and hi > 0:
                self._sync_prior_accepted(fid, hi)
            for u in range(max(lo + 1, hi - A.SCAN + 1), hi + 1):
                self.stats["records_seen"] += 1
                if self.select_all or A.selected(self.run_id, int(self.learner.node_id), fid, u, self.beacon_of(fid, u), self.mod):
                    with self._lock:
                        row = self.selected.setdefault(fid, [])
                        if u not in row:
                            row.append(u)
                            del row[:-64]
                    self.stats["selected"] += 1

    def owed(self, fragment_id: int, version: int) -> int | None:
        """Rule OWED as this learner knows it: the newest selected u in (a, version]."""
        with self._lock:
            low = self.accepted_base.get(int(fragment_id))
            low = (int(version) - 1) if low is None else int(low)
            low = max(low, int(version) - A.SCAN)
            got = [u for u in self.selected.get(int(fragment_id), ()) if low < u <= int(version)]
        return max(got) if got else None

    def _must_audit(self, fragment_id: int, version: int) -> bool:
        if self.disabled:
            return False
        if self.journal is not None and self.journal.broken is not None:
            return True                          # sealed spot_continuation: nothing is offered unchained
        return self.fresh is not None and self.owed(fragment_id, version) is not None

    def _ramp_or_hold(self, step: int) -> bool:
        """Whether the learner is scaling what it offers (a join ramp) or holds its offers: neither is replayed."""
        learner = self.learner
        try:
            if learner._held():
                return True
            scale = getattr(learner, "_contribution_scale", None)
            return scale is not None and float(scale(int(step))) < 1.0
        except Exception:  # noqa: BLE001
            return True

    def _rate_bits_now(self) -> str | None:
        """The rate the optimizer applied at the step just made, as the journal signs it; None when the rate
        was scaled (a re-warm) or is not known."""
        from mesh.guards.spot_stack import rate_bits

        opt = getattr(self.adapter._bindings, "optimizer_step", None)
        lr, sched, scale = getattr(opt, "last_lr", None), getattr(opt, "last_schedule_lr", None), getattr(opt, "last_rewarm_scale", None)
        if lr is None or sched is None or float(lr) != float(sched) or (scale is not None and float(scale) != 1.0):
            return None
        return rate_bits(float(lr))

    def _forced_debt_suppressed(self, slot: Any, e_live: Any, forced: Mapping[str, Any]) -> bool:
        """Whether the learner's own rule would have forced a class's debt lane here and did not (an uplink
        throttle, read from wall time: not replayable)."""
        cfg = self.learner.cfg
        if not (getattr(cfg, "debt_lane_enabled", False) and int(getattr(cfg, "debt_max_age", 0) or 0) > 0):
            return False
        named = None
        for cls_name, age in dict(slot.debt_age_by_class).items():
            if int(age) >= int(cfg.debt_max_age) and not forced.get(cls_name):
                if named is None:
                    named = slot.layout.named(e_live)
                if any(bool(named[k].any()) for k in slot.layout.keys_of_class(cls_name)):
                    return True
        return False

    # ---- the window ---------------------------------------------------------------------------------
    def _maybe_begin(self, step: int) -> None:
        if self.disabled or self.fresh is None or self.window is not None:
            return
        learner = self.learner
        if any(s.rewarm_until is not None for s in learner._slots):
            return                               # a re-warm scales the rate: a window begun now could not be marked
        cit = getattr(learner, "grant_citations", None) if self.sealed.get("require_grant_ids") else None
        for slot in learner._slots:
            if slot.layout.router:
                continue
            fid = int(slot.layout.fragment_id)
            if cit is not None and cit.backlog(fid) <= 0:
                continue                         # require_grant_ids sealed: wait until a completed grant is citable on fid
            with slot.lock:
                u = self.owed(fid, int(slot.version))
                if u is None and self.journal is not None and self.journal.broken is not None:
                    u = 0                        # sealed spot_continuation: the learner anchors itself (marker version 0)
                pend = slot.pending
                free = pend is None or (pend.refused and not pend.encoded and not pend.inflight)
                ok = (u is not None and free and slot.ready is None and not slot.hydrating and not slot.needs_hydrate
                      and not slot.sealed and slot.rewarm_until is None)
            if ok:
                self.begin(fid, int(u), int(step))
                return

    def begin(self, fragment_id: int, version: int, step: int) -> bool:
        """THE RESET (module docstring). Trainer thread, between two steps."""
        import torch
        from mesh.guards.spot_stack import expert_versions, load_private
        from mesh.runtime.trunk_syncer.learner import _log_event

        learner, adapter = self.learner, self.adapter
        # sealed spot_continuation on a run with the expert lane (mesh/guards/spot_experts.py): the expert side is
        # put into a DEFINED state at the reset (the bank and its versions as held, everything else as on a fresh
        # learner that just installed them), and the installs after it are journal events
        side = None
        if self.journal is not None:
            from mesh.guards import spot_experts as SX
            side = SX.learner_side(adapter._bindings)
            if side is not None:
                if side.note is None:
                    SX.attach_learner(adapter, adapter._bindings, self.journal.note_expert)
                if SX.resettable(adapter._bindings):
                    self.stats["unmarkable"] += 1          # a frozen, quarantined or half reset expert: no reset now
                    return False
        rows = expert_versions(adapter._bindings)
        genesis = rows == list(self.fresh["experts"])
        versions = [int(s.version) for s in learner._slots]
        marker = A.pack_marker(fragment_id, version, versions, A.expert_digest(rows))
        if marker is None:
            self.stats["unmarkable"] += 1
            return False
        with adapter._safe_point_ctx():
            boundary = getattr(adapter._native, "require_optimizer_boundary", None)
            if callable(boundary):
                boundary()
            discarded = 0
            had_pending: dict[int, bool] = {}
            unanchored: list[int] = []
            with torch.no_grad(), learner._swap_lock:
                for slot in learner._slots:
                    fid = int(slot.layout.fragment_id)
                    with slot.lock:
                        learner._await_pending_fold(slot)
                        pend = slot.pending
                        if pend is not None and not pend.encoded and not pend.inflight and (pend.refused or self.journal is not None):
                            # an unsent window: discarded with the rest (sealed spot_continuation: also one whose
                            # encode has not been handed to the send lane yet: built after the reset it could
                            # be neither an audit offer nor chained)
                            learner._settle_pending(slot, pend)
                            pend = None
                        elif pend is not None and self.journal is not None and not slot.layout.router:
                            # an offer of the time before the reset that is still on its way: whatever its record
                            # says, nothing of it may come back into the residual after the reset (the replay
                            # starts from a zero residual and cannot know that offer's packets)
                            self._neutral.add(str(pend.offer_id))
                            pend.snapshot = None
                            pend.pre_debit = None
                            if pend.encoded:
                                pend.per_class = {}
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
                        if self.journal is not None:
                            # what a replay cannot know of the time before the reset is not carried across it
                            slot.debt_age_by_class.clear()
                            slot.leak_streak_by_class.clear()
                self.fresh.load(adapter._bindings, adapter._trunk_optimizer, model=(genesis or side is not None))
                xrows: list = []
                if side is not None:
                    # (what the fresh source just put back, handed to the expert side's own reset as the mapping it
                    #  reads; the adapter optimizer's state is copied for the call: the reset of the heads touches it)
                    import copy as _copy
                    from mesh.guards.spot_stack import _adapter_optimizer, _runtimes
                    _ad = _adapter_optimizer(adapter._bindings)
                    _trunk_ids = {id(p) for p in adapter.params.values()}
                    _sd = adapter._bindings.model.state_dict(keep_vars=True)
                    shim = {"model": {k: v.detach() for k, v in _sd.items() if id(v) not in _trunk_ids},
                            "adapter_optimizer": (_copy.deepcopy(_ad.state_dict()) if _ad is not None else None),
                            "counts": [(r.assignment_counts.clone(), r.total_assignment_counts.clone(), r.step_assignment_counts.clone())
                                       for r in _runtimes(adapter._bindings)],
                            "experts": list(self.fresh["experts"])}
                    xrows = SX.reset_local(adapter._bindings, shim)
                    del shim
                adapter._after_trunk_overwrite()
        digests = [str(s.digest) for s in learner._slots]
        w = {"fragment": int(fragment_id), "version": int(version), "marker": marker, "start_step": int(step) + 1, "end_step": int(step) + self.L,
             "versions": versions, "digests": digests, "rates": [], "valid": True, "had_pending": had_pending, "genesis_experts": bool(genesis),
             "unanchored": unanchored, "offers": 0,
             "root": A.reset_root(self.run_id, int(learner.node_id), int(learner.incarnation), int(step) + 1, versions, digests, int(marker[5]))}
        self.window = w
        self.windows.append(w)
        self._banked.clear()
        chain_note: dict[str, Any] = {}
        if self.journal is not None:
            chain_note = {"self_anchor": int(int(version) == 0), "journal_was": str(self.journal.broken or "whole"),
                          "chained_steps_before": int(self.journal.closed - self.journal.A + 1) if self.journal.A is not None else 0,
                          "breaks": dict(self.journal.stats["breaks"]), "segments": int(self.journal.stats["segments"])}
            self.journal.start(int(step) + 1, marker, xrows)
            self.stats["self_anchors"] = int(self.stats.get("self_anchors", 0)) + int(int(version) == 0)
        self.stats["windows"] += 1
        self.stats["steps_discarded"] += discarded
        _log_event("trunk_AUDIT_WINDOW", {"node": learner.node_id, "fragment": int(fragment_id), "record_version": int(version), "first_step": int(step) + 1,
                                          "last_step": int(step) + self.L, "fragment_steps_discarded": discarded, "genesis_experts": bool(genesis), **chain_note})
        return True

    def _capture_all(self, step: int) -> None:
        """A window shorter than a fragment window: at its last step every fragment that was not captured by
        its own boundary is offered through the learner's own boundary path (`_maybe_offer`, with all its
        guards: an offer in flight, a staged install, a hydrate, the coverage turn)."""
        learner = self.learner
        for slot in learner._slots:
            if slot.layout.router:
                continue
            with slot.lock:
                skip = slot.pending is not None or slot.ready is not None or int(slot.c_steps) < 1
            if not skip:
                learner._maybe_offer(slot, int(step))

    def _note_rate(self, w: dict, step: int) -> None:
        opt = getattr(self.adapter._bindings, "optimizer_step", None)
        lr, sched, scale = getattr(opt, "last_lr", None), getattr(opt, "last_schedule_lr", None), getattr(opt, "last_rewarm_scale", None)
        if lr is None or sched is None or float(lr) != float(sched) or (scale is not None and float(scale) != 1.0) \
                or step != int(w["start_step"]) + len(w["rates"]):
            w["valid"] = False
            w.setdefault("broken", "rate_scaled_or_step_missed")
        w["rates"].append(float(lr) if lr is not None else 0.0)

    def _end(self, w: dict) -> None:
        for fid in w.get("unanchored", ()):
            slot = self.learner._slots[int(fid)]
            with slot.lock:
                if int(slot.version) == int(w["versions"][int(fid)]) and slot.installs == 0:
                    slot.anchored = False
        if not w["valid"]:
            self.stats["windows_broken"] += 1
            if self.journal is not None:
                self.journal.brk(f"audit_window_broken:{w.get('broken', '')}")
        self.stats["units_per_window"].append(w)        # the window itself: its "offers" count grows as its offers are built
        del self.stats["units_per_window"][:-512]
        if self.window is w:
            self.window = None

    def _decide(self, slot: Any, pend: Any, job: Any, e_live: Any) -> dict | None:
        import torch
        from mesh.guards.spot_stack import rate_bits

        if self.disabled or self.fresh is None:
            return None
        fid = int(slot.layout.fragment_id)
        for w in reversed(self.windows):
            n = int(job.c_steps)
            if not (w["valid"] and int(w["start_step"]) <= int(job.step) <= int(w["end_step"]) and n == int(job.step) - int(w["start_step"]) + 1):
                continue
            if int(pend.version) != int(w["versions"][fid]) or w["had_pending"].get(fid, True) or len(w["rates"]) < n:
                return None
            if self.residual_check and int(torch.count_nonzero(e_live)) != 0:
                return None
            runs: list[list] = []
            for r in w["rates"][:n]:
                bits = rate_bits(r)
                if runs and runs[-1][0] == bits:
                    runs[-1][1] += 1
                else:
                    runs.append([bits, 1])
            return {"marker": tuple(w["marker"]), "rates": tuple((b, c) for b, c in runs), "window": w}
        return None

    def report(self) -> dict:
        out = {k: v for k, v in self.stats.items() if k != "units_per_window"}
        wins = self.stats["units_per_window"]
        out["windows_ended"] = len(wins)
        out["audit_offers_per_window"] = [int(w.get("offers", 0)) for w in wins]
        if self.journal is not None:
            out["journal"] = dict(self.journal.stats, broken=self.journal.broken)
        return out


def attach_native_audit(adapter: Any, run_object: Mapping[str, Any], participant_id: str, incarnation: int) -> AuditWindows | None:
    """The trunk binding's one hook. Rule B not sealed, or not the torch learner: nothing is attached."""
    sealed = run_object.get("update_guards") if isinstance(run_object, Mapping) else None
    if not A.rule_b(sealed if isinstance(sealed, Mapping) else None):
        return None
    params = getattr(adapter, "params", None)
    if getattr(adapter, "learner", None) is None or not isinstance(params, Mapping) or not hasattr(adapter, "_bindings"):
        return None
    return AuditWindows(adapter, run_object, str(participant_id), int(incarnation))


__all__ = ("AuditWindows", "AuditOwed", "attach_native_audit")
