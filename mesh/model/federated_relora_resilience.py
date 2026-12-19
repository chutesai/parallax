"""Per-key liveness deadlines, independent of cohort/policy round bookkeeping.

Only the model-safe sweep mutates model state. Wall deadlines are Unix timestamps
so checkpoint/resume cannot restart the recovery budget. No worker waits here.
"""
from dataclasses import asdict, dataclass
import os
import time

from mesh.runtime.async_expert_state import ExpertStateKey


@dataclass
class KeyRecovery:
    state: str = "HEALTHY"
    last_step: int = 0
    last_at: float = 0.
    attempt: int = 0
    deadline: float = 0.
    reason: str = "no_fold_or_install"
    version_floor: int = -1
    term: int = 0
    activation: int = -1
    fresh_evidence: bool = False
    alarm_at: float = 0.
    timeouts: int = 0                 # fold-tail deadlines hit on this key (2 -> QUARANTINED)
    failures: int = 0                 # key-local exceptions contained at the fold/commit boundary (2 -> QUARANTINED)
    checksum: str = ""                # authoritative content at the last fold/install (genuine-install detection)
    activation_step: int = -1         # step at which `activation` was observed (repair/fence window origin)
    repair_step: int = -1             # step of the attempt-2 repair keyframe request
    fence_version: int = -1           # version of the last quarantine FENCE keyframe this owner minted
    fence_step: int = -1              # step of that mint (or of the last failed mint attempt)
    fence_mints: int = 0              # fence keyframes minted for this quarantine episode


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def _held_consumer_wire_keys(receiver) -> set:
    """wire_keys the receiver holds a usable chain for: a reported version
    >= 0 (no armed resync) and no repair debt. Unknown receiver: none."""
    snapshot = getattr(receiver, "active_snapshot", None)
    debt = getattr(receiver, "debt_wire_keys", None)
    if snapshot is None or debt is None:
        return set()
    try:
        return {wk for wk, version, _ in snapshot() if int(version) >= 0} - set(debt())
    except Exception:  # noqa: BLE001 - census never raises; unknown = not held
        return set()


def _repair_window_steps(runtime, step: int) -> int:
    """Observation window after a repair/fence keyframe ACTIVATES (quarantine
    RCA F-A1): one fold window for learners to install it and capture at the
    new base, plus one window of delivery allowance. Never a fixed 60 s --
    the shortest evidence round trip is several minutes."""
    cadence = max(1, int(runtime.fold_cadence(int(step))))
    cadences = _env_float("MESH_FEDERATED_RELORA_REPAIR_WINDOW_CADENCES", 2.0)
    return max(1, int(round(max(1.0, cadences) * cadence)))


class KeyResilience:
    def _key_recovery(self):
        if not hasattr(self, "_key_recovery_states"):
            self._key_recovery_states = {}
        return self._key_recovery_states

    def _key_quarantined(self, key):
        record = self._key_recovery().get(key)
        return record is not None and record.state == "QUARANTINED"

    def _owns_recovery_key(self, key) -> bool:
        """Per-key quarantine is OWNER-only (quarantine RCA F-B1): the owner is
        the only box whose fold can end a stale key; a learner that fenced
        a key only withheld its evidence (n18: 69% of experts)."""
        from mesh.runtime.active_assignment import physical_owner

        return int(
            physical_owner(
                int(key.expert_id),
                int(self.world_size),
                layer_index=getattr(key, "layer_index", None),
            )
        ) == int(self.composer_id)

    def _key_state_allowed(self, manifest):
        floor = getattr(self.bridge, "_quarantine_floors", {}).get(manifest.key)
        return floor is None or (int(manifest.new_version) > floor[0]
                                 and int(manifest.writer_term) >= floor[1])

    def _key_wait(self, key, reason):
        record = self._key_recovery().get(key)
        if record is not None and record.state != "QUARANTINED":
            record.reason = reason

    def _key_timeout(self, key, step, now=None):
        """A fold tail for ``key`` missed its deadline (r33 round 2): the key is fenced by a
        cooldown at the caller; a second deadline quarantines it so retries never spin."""
        now = time.time() if now is None else now
        records = self._key_recovery()
        record = records.get(key)
        if record is None:
            record = records[key] = KeyRecovery(last_step=int(step), last_at=now)
        if record.state == "QUARANTINED":
            return record
        record.timeouts += 1
        record.reason = "pending_fold_tail_timeout"
        record.state = "RECOVERING"
        self._metrics["fold_tail_timeouts_per_key_max"] = max(
            float(self._metrics.get("fold_tail_timeouts_per_key_max", 0.0)), float(record.timeouts))
        if record.timeouts >= 2:
            self._quarantine_key_safely(key, record, step, now)
        return record

    def _key_failure(self, key, step, error, now=None):
        """A key-local exception at the fold/commit/publish boundary (r33 round 3): counted on the
        record, the key cools down; a second one quarantines it. Training never sees the exception."""
        now = time.time() if now is None else now
        records = self._key_recovery()
        record = records.get(key)
        if record is None:
            record = records[key] = KeyRecovery(last_step=int(step), last_at=now)
        if record.state == "QUARANTINED":
            return record
        record.failures += 1
        record.reason = f"key_failure:{type(error).__name__}"
        record.state = "RECOVERING"
        self._metrics["key_local_failures"] = float(self._metrics.get("key_local_failures", 0.0)) + 1.0
        print(f"KEY_FAILURE key={getattr(key, 'wire_key', key)} n={record.failures} {type(error).__name__}: {str(error)[:200]}", flush=True)
        if record.failures >= 2:
            self._quarantine_key_safely(key, record, step, now)
        return record

    def _key_folded(self, key, step, checksum=""):
        if not self._key_quarantined(key):
            self._key_recovery()[key] = KeyRecovery(last_step=int(step), last_at=time.time(), checksum=str(checksum or ""))

    def _key_installed(self, manifest, step):
        record = self._key_recovery().get(manifest.key)
        if record is None:
            return
        if record.state == "QUARANTINED":
            if int(manifest.new_version) > record.version_floor and int(manifest.writer_term) >= record.term:
                if int(manifest.new_version) != int(record.activation):
                    record.activation_step = int(step)
                record.activation = int(manifest.new_version)
                record.fresh_evidence = False
            return
        new_checksum = str(getattr(manifest, "new_checksum", "") or "")
        if record.state == "RECOVERING":
            # r33 round 3: genuine progress = content that differs from what this key held at its
            # last fold/install (keyframes carry an empty base_checksum, so the base comparison is
            # meaningless); a self-minted repair keyframe re-publishes identical content.
            genuine = str(getattr(manifest, "kind", "")) == "patch" or (new_checksum and new_checksum != record.checksum)
            if not genuine:
                # The repair window (F-A1) is measured from THIS activation,
                # and an unchanged-checksum keyframe consumes no attempt.
                if int(manifest.new_version) != int(record.activation):
                    record.activation_step = int(step)
                record.activation = int(manifest.new_version)
                return
        self._key_recovery()[manifest.key] = KeyRecovery(last_step=int(step), last_at=time.time(), checksum=new_checksum)

    def _key_evidence(self, manifest):
        record = self._key_recovery().get(manifest.key)
        if record and record.state == "QUARANTINED" and record.activation >= 0:
            if int(manifest.base_version) == record.activation:
                record.fresh_evidence = True

    def _recover_key(self, key, step, attempt):
        # Retire pure prepare tasks through their normal snapshot cleanup.
        # Groups containing healthy peers are released for recapture together.
        for batch, entry in tuple(self._captured.items()):
            snapshots = entry if isinstance(entry, tuple) else (entry,)
            if not any(s.key == key for s in snapshots):
                continue
            if attempt == 1 and not self._key_quarantined(key):
                with self.evidence_prepare._lock:
                    task = self.evidence_prepare._pending.get(batch)
                    if task is not None and int(task.source_step) >= int(step):
                        # A snapshot taken at this very boundary deserves
                        # its first attempt; recovery must not cancel it.
                        return
            self.evidence_prepare.cancel([batch])
            self._captured.pop(batch, None)
            for snapshot in snapshots:
                self.bridge.discard_local_snapshot(snapshot)
                self._pending_keys.discard(snapshot.key)
                self._pending_since.pop(snapshot.key, None)
        self._pending_keys.discard(key)
        self._pending_since.pop(key, None)
        ri, eid, rt = self.bridge._runtime_for(key)
        if attempt == 1:
            from mesh.runtime.fold_cadence import fleet_clock
            fleet_clock(rt).captured.pop(eid, None)
            rt.next_fold_steps[eid] = int(step)
        else:
            self.schedule_repair_keyframe(key)

    def _quarantine_key_safely(self, key, record, step, now):
        """r33 round 4: quarantine never raises into the caller. The record is QUARANTINED
        first (nothing retries it); every isolation step runs in its own guard and a failed
        step is counted and printed (key_quarantine_step_failures).

        OWNER-only (quarantine RCA F-B1): a non-owned key is never fenced or
        frozen here -- its record is dropped (the consumer census handles
        staleness with a targeted resync) and the caller sees a non-
        QUARANTINED record."""
        try:
            owned = self._owns_recovery_key(key)
        except Exception:  # noqa: BLE001 - unknown ownership: keep the old behaviour
            owned = True
        if not owned:
            self._metrics["key_quarantine_refused_consumer"] = (
                self._metrics.get("key_quarantine_refused_consumer", 0.0) + 1.0
            )
            self._key_recovery().pop(key, None)
            record.state = "CONSUMER_STALE"
            try:
                # at most once until the census re-arms it (every 3 cadences)
                self._request_consumer_resync(key, int(step), force=False)
            except Exception:  # noqa: BLE001 - diagnostics/nudge only
                pass
            return record
        record.state = "QUARANTINED"
        try:
            self._quarantine_key(key, record, step, now)
        except Exception as error:  # noqa: BLE001
            self._metrics["key_quarantine_step_failures"] = self._metrics.get("key_quarantine_step_failures", 0.) + 1.0
            print(f"KEY_QUARANTINE_STEP_FAILED key={getattr(key, 'wire_key', key)}: {error!r} (contained)", flush=True)
        record.state = "QUARANTINED"
        return record

    def _quarantine_key(self, key, record, step, now):
        from mesh.model.federated_relora_controller import _resolve_pending_fold_before_reset_for
        from mesh.runtime.active_assignment import writer_term_for_expert

        def _guard(name, fn):
            try:
                return fn()
            except Exception as error:  # noqa: BLE001 - one failed isolation step never skips the rest
                self._metrics["key_quarantine_step_failures"] = self._metrics.get("key_quarantine_step_failures", 0.) + 1.0
                print(f"KEY_QUARANTINE_STEP_FAILED key={getattr(key, 'wire_key', key)} step={name}: {error!r} (contained)", flush=True)
                return None
        # Roll back the transactional master apply BEFORE freezing its base.
        _guard("rollback", lambda: _resolve_pending_fold_before_reset_for(self, key, "per-key quarantine"))
        record.state = "QUARANTINED"
        _guard("recover", lambda: self._recover_key(key, step, 1))
        located = _guard("runtime_for", lambda: self.bridge._runtime_for(key))
        ri, eid, rt = located if located is not None else (None, int(key.expert_id), None)
        live_base = int(_guard("base_version", lambda: int(rt.base_versions[eid])) or 0) if rt is not None else 0
        record.version_floor = max(live_base, int(_guard("issued_floor", lambda: self.bridge.issued_floor(key)) or 0))
        record.term = int(_guard("writer_term", lambda: writer_term_for_expert(eid, self.world_size)) or 0)
        record.state = "QUARANTINED"
        record.activation = -1
        record.fresh_evidence = False
        fences = getattr(self.bridge, "_quarantine_floors", None)
        if fences is None:
            fences = self.bridge._quarantine_floors = {}
        fences[key] = (record.version_floor, record.term)
        _guard("invalidate_pending", lambda: self.state_receiver.invalidate_pending(key))
        if rt is not None:
            _guard("mark", lambda: rt.quarantined_experts.__setitem__(eid, True))
            _guard("freeze", lambda: self.bridge.coordinator.freeze_orphaned_experts(ri, [eid], completed_step=step))
        _guard("retire_uploads", lambda: self._retire_prepared_uploads_for_key(key))
        dropped = _guard("purge", lambda: self.evidence_inbox.purge_key(key, max_base_version=2**63 - 1)) or 0
        self._metrics["key_quarantine_retired_rows"] = self._metrics.get("key_quarantine_retired_rows", 0.) + dropped
        record.activation_step = -1
        record.fence_version = -1
        record.fence_step = -1
        record.fence_mints = 0
        # F-A1: the quarantine EXECUTES its own action. The owner mints a
        # lineage-reset FENCE keyframe above the floor right away; every box
        # that installs it re-roots the key (pending evidence, pins, anchors
        # and wire reference die) and captures at the fence base, whose rows
        # this fence admits -- the exit condition becomes reachable.
        _guard("fence_mint", lambda: self._mint_quarantine_fence(key, record, step))
        _guard("alarm", lambda: self._key_alarm(key, record, step, now))

    def _mint_quarantine_fence(self, key, record, step) -> bool:
        """Mint (or re-mint) the quarantine fence keyframe for an OWNED key:
        a lineage reset at head+1 through the normal repair publication path.
        Returns True when minted; a failure is retried by the sweep."""
        record.fence_step = int(step)
        trigger = getattr(self, "trigger_lineage_reset", None)
        if trigger is None:
            return False
        located = self.bridge._runtime_for(key)
        before = int(located[2].base_versions[located[1]])
        published = bool(trigger(key, "quarantine_fence", manual=True, completed_step=int(step)))
        after = int(located[2].base_versions[located[1]])
        # A MINT is the owner's version advance (encode_keyframe advances the
        # owner synchronously); publication may still be CARRIED by publisher
        # backpressure (trigger returns False) -- the pump publishes that
        # frame without re-minting, so it is outstanding, not failed (Review r2).
        minted = published or after > before
        if minted:
            record.fence_version = after
            record.fence_mints += 1
            record.fresh_evidence = False
            self._metrics["key_quarantine_fence_mints"] = (
                self._metrics.get("key_quarantine_fence_mints", 0.0) + 1.0
            )
            print(f"RELORA_KEY_FENCE_MINTED key={key.wire_key} version={record.fence_version} "
                  f"mints={record.fence_mints} floor={record.version_floor} term={record.term}", flush=True)
        else:
            self._metrics["key_quarantine_fence_mint_failures"] = (
                self._metrics.get("key_quarantine_fence_mint_failures", 0.0) + 1.0
            )
        return minted

    def _request_consumer_resync(self, key, step: int, *, force: bool = False) -> bool:
        """Targeted resync of one NON-owned key (F-B1): the receiver reports
        it unknown (version -1) so the relay serves its head keyframe next
        sync. Never touches capture, the inbox, uploads, freeze flags or
        quarantine floors."""
        receiver = getattr(self, "state_receiver", None)
        reroot = getattr(receiver, "force_reroot", None)
        if reroot is None:
            return False
        if key in (getattr(receiver, "_reroot_pending", None) or ()):
            # A resync for this key is already in flight: re-arming it would
            # drop its staged keyframe and restart the fetch (Review r2).
            self._metrics["relora_consumer_resync_pending_skips"] = (
                self._metrics.get("relora_consumer_resync_pending_skips", 0.0) + 1.0
            )
            return False
        stale = getattr(self, "_consumer_stale", None)
        if stale is None:
            stale = self._consumer_stale = {}
        entry = stale.setdefault(key, {"since": int(step), "requested": -1, "requests": 0})
        if not force and entry["requested"] >= 0:
            return False
        armed = int(reroot([key]) or 0)
        entry["requested"] = int(step)
        entry["requests"] += 1
        self._metrics["relora_consumer_resync_requests"] = (
            self._metrics.get("relora_consumer_resync_requests", 0.0) + 1.0
        )
        return armed > 0

    def _key_alarm(self, key, record, step, now):
        print(f"RELORA_KEY_QUARANTINED ALARM key={key.wire_key} reason={record.reason} "
              f"age_steps={max(0, step-record.last_step)} age_s={max(0., now-record.last_at):.1f} "
              f"term={record.term} attempts={record.attempt} fence_version={record.fence_version} "
              f"fence_mints={record.fence_mints} activation={record.activation} "
              f"action={'fence_keyframe_minted' if record.fence_version >= 0 else 'fence_mint_retrying'}", flush=True)
        record.alarm_at = now

    def _sweep_key_recovery(self, step, *, now=None):
        if self._activation_frozen:
            return
        from mesh.runtime.active_assignment import (
            active_assignment,
            expert_block,
            orphan_blocks,
            physical_owner,
        )
        now = time.time() if now is None else float(now)
        records = self._key_recovery()
        # Share the fold poll's global work bound; two actions total for
        # any unresolved key, regardless of healthy-key progress.
        credits = max(1, int(self.config.max_owner_folds_per_poll))
        # r33 round 2: consumer (non-owned) keys stuck behind a repair keyframe or a resume fence
        # join the census, so their liveness failure ends in bounded recovery, never a raise
        from mesh.model.federated_relora_controller import _repair_state_key_for
        repair_blocked = set()
        for blocked in (getattr(self, "_resume_keyframe_blocked", None) or ()):
            mapped = _repair_state_key_for(self, blocked)
            if mapped is not None:
                repair_blocked.add(mapped)
        for blocked in (getattr(self, "_repair_barrier_since", None) or {}).keys():
            # r33 round 4: the repair barrier is keyed by (runtime_index, expert_id) tuples
            mapped = _repair_state_key_for(self, blocked)
            if mapped is not None:
                repair_blocked.add(mapped)
        first_seen = getattr(self, "_census_first_seen", None)
        if first_seen is None:
            first_seen = self._census_first_seen = {}
        self._heal_consumer_quarantines(int(step))
        consumer_stale = getattr(self, "_consumer_stale", None)
        if consumer_stale is None:
            consumer_stale = self._consumer_stale = {}
        resync_budget = max(0, int(_env_float("MESH_FEDERATED_RELORA_CONSUMER_RESYNC_PER_SWEEP", 16)))
        stale_now: dict = {}
        _last_acts = getattr(self, "_last_activation_step", None) or {}
        # A resync answered "already equal" (the relay's head IS our active
        # state) is a fresh activation: without it the key stays aged and
        # re-requests the same version every 3 cadences, forever.
        _drain_equal = getattr(getattr(self, "state_receiver", None), "drain_reroot_already_equal", None)
        if _drain_equal is not None and hasattr(self, "_last_activation_step"):
            try:
                for _key in _drain_equal():
                    _cur = self._last_activation_step.get(_key)
                    if _cur is None or int(_cur) < int(step):
                        self._last_activation_step[_key] = int(step)
                    self._metrics["relora_consumer_reroot_equal_refreshed"] = (
                        self._metrics.get("relora_consumer_reroot_equal_refreshed", 0.0) + 1.0)
            except Exception as error:  # noqa: BLE001 - census never raises
                self._metrics["census_step_failures"] = self._metrics.get("census_step_failures", 0.) + 1.0
                print(f"CENSUS_STEP_FAILED state=reroot_equal_drain: {error!r} (contained)", flush=True)
            _last_acts = self._last_activation_step
        # The ALARM is for keys stale well past any healthy publish interval
        # (4096 keys at ~6 publishes/s = ~2 cadences between a key's
        # versions, so the 2-cadence resync threshold fires on healthy
        # keys) or behind a broken chain; staleness bookkeeping and the
        # targeted resyncs below are unchanged.
        alarm_cadences = max(1.0, _env_float("MESH_FEDERATED_RELORA_CONSUMER_STALE_ALARM_CADENCES", 5))
        alarm_now: dict = {}
        held_wire = None   # lazily, once per sweep
        skipped_held = 0
        from mesh.wire.status import DynError, DynStatus

        assignment = active_assignment()
        non_active_blocks = orphan_blocks(assignment) if assignment is not None else {}

        for ri, rt in enumerate(self.bridge.coordinator.runtimes):
            cadence = max(1, rt.fold_cadence(step))
            hard = int(os.environ.get("MESH_FEDERATED_RELORA_MAX_BASE_AGE_STEPS", "0")) or 20 * cadence
            for eid in range(rt.n_experts):
                key = ExpertStateKey(rt.layer_ordinal, eid)
                try:
                    owner_id = physical_owner(eid, self.world_size, layer_index=rt.layer_ordinal)
                except DynError as exc:
                    if exc.status != DynStatus.REFUSED_STATE:
                        raise
                    blk = expert_block(eid, assignment, layer_index=rt.layer_ordinal)
                    state = non_active_blocks.get(blk, "")
                    if state == "frozen" or (not state and "FROZEN" in str(exc)):
                        # FROZEN block (e.g. no-capacity): skip quietly without alarm/resync.
                        continue
                    # HANDOFF / ORPHANED / SEALED / ADOPTING: no active owner, keep
                    # consumer-side stale-alarm tracking and QUARANTINED release.
                    owner_id = -1
                if owner_id != self.composer_id:
                    # F-B1: a NON-owned key never enters the owner recovery
                    # ladder (its attempt 1/2 are owner actions; its fence
                    # withheld this box's evidence and its exit needed
                    # fresh evidence a consumer never receives). Staleness
                    # here is a targeted RESYNC; capture never stops.
                    dropped = records.pop(key, None)
                    if dropped is not None and dropped.state == "QUARANTINED":
                        # Ownership moved away (slot adoption) or a legacy
                        # consumer fence: release it with the record.
                        try:
                            getattr(self.bridge, "_quarantine_floors", {}).pop(key, None)
                            rt.quarantined_experts[eid] = False
                            self.bridge.coordinator.unfreeze_orphaned_experts(ri, [eid], completed_step=step)
                            self._metrics["key_recovery_consumer_quarantines_healed"] = (
                                self._metrics.get("key_recovery_consumer_quarantines_healed", 0.0) + 1.0)
                        except Exception as error:  # noqa: BLE001 - census never raises
                            self._metrics["census_step_failures"] = self._metrics.get("census_step_failures", 0.) + 1.0
                            print(f"CENSUS_STEP_FAILED key={key.wire_key} state=release: {error!r} (contained)", flush=True)
                    last_act = _last_acts.get(key)
                    if last_act is None:
                        # r33 round 4: a consumer key that has NEVER activated ages from the first
                        # sweep that saw it -- silence is not health
                        last_act = first_seen.setdefault(key, int(step))
                    age = int(step) - int(last_act)
                    if age <= 2 * cadence and key not in repair_blocked:
                        consumer_stale.pop(key, None)   # receiving state on time
                        continue
                    entry = consumer_stale.setdefault(
                        key, {"since": int(last_act), "requested": -1, "requests": 0})
                    entry["since"] = int(last_act)
                    stale_now[key] = age
                    if age >= alarm_cadences * cadence or key in repair_blocked:
                        alarm_now[key] = age
                    # One targeted resync per 3 cadences per key, bounded per sweep.
                    if age >= 3 * cadence and resync_budget > 0 and (
                        entry["requested"] < 0 or int(step) - int(entry["requested"]) >= 3 * cadence
                    ):
                        if held_wire is None:
                            held_wire = _held_consumer_wire_keys(getattr(self, "state_receiver", None))
                        if key not in repair_blocked and key.wire_key in held_wire:
                            # b134 latch: age alone never turns a HELD base into a no-base
                            # (-1) request -- the relay serves those first as full absolutes,
                            # starving the cheap patches of the next keys into resyncs in turn
                            skipped_held += 1
                            continue
                        armed = False
                        try:
                            armed = self._request_consumer_resync(key, int(step), force=True)
                        except Exception as error:  # noqa: BLE001 - census never raises
                            self._metrics["census_step_failures"] = self._metrics.get("census_step_failures", 0.) + 1.0
                            print(f"CENSUS_STEP_FAILED key={key.wire_key} state=CONSUMER_STALE: {error!r} (contained)", flush=True)
                        if armed:
                            # only an ARMED request spends budget (Review r3): a
                            # key whose resync is already pending costs nothing,
                            # so pending keys cannot starve the stale keys behind
                            resync_budget -= 1
                    continue
                record = records.setdefault(key, KeyRecovery(last_step=int(rt.last_fold_steps[eid]), last_at=now))
                age = max(0, int(step) - record.last_step)
                try:   # r33 round 5/6: the census never raises -- classification AND action guarded
                    if record.state != "QUARANTINED":
                        from mesh.runtime.fold_cadence import fleet_clock
                        if not self.fold_policy_ready(step):
                            record.reason = "policy_uncommitted"
                        elif rt.config.fold_every_tokens and not fleet_clock(rt).observed:
                            record.reason = "fleet_clock_unavailable"
                        elif key in (getattr(self.bridge, "_restart_epoch_pins", None) or {}):
                            record.reason = "pinned_restart_retry"
                        elif key in self._pending_owner_folds:
                            record.reason = "pending_fold_tail"
                        elif self.bridge.issued_floor(key) > int(rt.base_versions[eid]):
                            record.reason = "issued_uninstalled_base"
                        elif key in self._resume_keyframe_blocked:
                            record.reason = "resume_repair_fence"
                        elif not self.evidence_inbox.pending_for_key(key):
                            record.reason = "no_evidence_window"
                    if record.state == "QUARANTINED":
                        if record.activation >= 0 and record.fresh_evidence:
                            self.bridge._quarantine_floors.pop(key, None)
                            rt.quarantined_experts[eid] = False
                            self.bridge.coordinator.unfreeze_orphaned_experts(ri, [eid], completed_step=step)
                            records[key] = KeyRecovery(last_step=int(step), last_at=now)
                            self._metrics["key_quarantine_exits"] = self._metrics.get("key_quarantine_exits", 0.) + 1.0
                            continue
                        # Other freeze users must never thaw a quarantined row.
                        rt.freeze_experts([eid], completed_step=step)
                        # F-A1: the fence is re-minted, never left to rot --
                        # (a) the mint failed/never happened: retry each
                        # cadence; (b) its activation never reached this
                        # owner, or learners delivered nothing at the fence
                        # base within the repair window: a fresh fence.
                        # Review r2: one OUTSTANDING frame at a time. The
                        # evidence window starts at the frame's ACTIVATION
                        # and doubles per re-mint (cap 8x), so slow learners
                        # are never outrun by a moving evidence base and a
                        # dead key cannot storm the fleet with keyframes. A
                        # minted frame that never activates here is re-minted
                        # only after a long backstop (4 windows).
                        window = _repair_window_steps(rt, step)
                        if record.fence_version < 0:
                            if record.fence_step < 0 or int(step) - int(record.fence_step) >= cadence:
                                self._mint_quarantine_fence(key, record, int(step))
                        else:
                            backoff = window * (1 << min(max(0, int(record.fence_mints) - 1), 3))
                            if record.activation >= record.fence_version and record.activation_step >= 0:
                                due = int(step) - int(record.activation_step) >= backoff
                            else:
                                due = int(step) - int(record.fence_step) >= 4 * window
                            if due and key in (getattr(self, "_resume_keyframe_carry", None) or {}):
                                # the frame is minted and still CARRIED by the
                                # publisher: never supersede it (Review r3)
                                self._metrics["key_quarantine_fence_remint_deferred_carry"] = (
                                    self._metrics.get("key_quarantine_fence_remint_deferred_carry", 0.) + 1.0)
                                due = False
                            if due:
                                self._metrics["key_quarantine_fence_remints"] = (
                                    self._metrics.get("key_quarantine_fence_remints", 0.) + 1.0)
                                self._mint_quarantine_fence(key, record, int(step))
                        if now - record.alarm_at >= 60:
                            self._key_alarm(key, record, step, now)
                        continue
                    if record.state == "HEALTHY" and age >= min(3 * cadence, hard):
                        record.state = "RECOVERING"
                        record.deadline = now
                    if record.state != "RECOVERING" or now < record.deadline:
                        continue
                    if record.attempt >= 2:
                        # F-A1: the attempt-2 repair keyframe gets a real
                        # observation window measured from its ACTIVATION
                        # (learners must install it, capture at the new
                        # base and deliver) -- not the old fixed 60 s. A
                        # repair that never activated keeps the wall clock.
                        if (
                            record.repair_step >= 0
                            and record.activation_step >= record.repair_step
                            and int(step) - int(record.activation_step) < _repair_window_steps(rt, step)
                        ):
                            continue
                        self._quarantine_key_safely(key, record, int(step), now)
                    elif credits:
                        record.attempt += 1
                        record.deadline = now + 60.
                        if record.attempt >= 2:
                            record.repair_step = int(step)
                        self._recover_key(key, step, record.attempt)
                        credits -= 1
                except Exception as error:  # noqa: BLE001
                    self._metrics["census_step_failures"] = self._metrics.get("census_step_failures", 0.) + 1.0
                    print(f"CENSUS_STEP_FAILED key={key.wire_key} state={record.state}: {error!r} (contained)", flush=True)
        if not self.fold_policy_ready(step):
            alarm = getattr(self, "_policy_alarm_at", 0.)
            if now - alarm >= 60:
                print("RELORA_BOX_ALARM reason=policy_uncommitted action=check_authority", flush=True)
                self._policy_alarm_at = now
            self._metrics["relora_policy_uncommitted"] = 1.
        for key in tuple(consumer_stale):
            if key not in stale_now:
                consumer_stale.pop(key, None)
        self._metrics["relora_consumer_stale_count"] = float(len(stale_now))
        self._metrics["relora_consumer_resync_skipped_held"] = float(skipped_held)
        self._metrics["relora_consumer_stale_age_max"] = float(max(stale_now.values(), default=0))
        self._metrics["relora_consumer_stale_alarm_count"] = float(len(alarm_now))
        if alarm_now and now - float(getattr(self, "_consumer_stale_alarm_at", 0.)) >= 60:
            # ONE summary line per sweep window, never one line per key per
            # rank per 60 s (n18: 805k lines, 163 MB).
            oldest = max(alarm_now, key=alarm_now.get)
            print(f"RELORA_CONSUMER_STALE count={len(alarm_now)} stale={len(stale_now)} "
                  f"oldest={oldest.wire_key} "
                  f"age_steps={alarm_now[oldest]} resync_requests="
                  f"{int(self._metrics.get('relora_consumer_resync_requests', 0.))} "
                  "action=targeted_resync (capture continues)", flush=True)
            self._consumer_stale_alarm_at = now
        self._metrics["relora_key_quarantined_count"] = float(sum(r.state == "QUARANTINED" for r in records.values()))
        self._metrics["relora_key_recovering_count"] = float(sum(r.state == "RECOVERING" for r in records.values()))
        for key, record in records.items():
            if record.state != "HEALTHY":
                prefix = f"relora_key_{key.wire_key}"
                self._metrics[prefix + "_age_steps"] = float(max(0, step - record.last_step))
                self._metrics[prefix + "_term"] = float(record.term)
                self._metrics[prefix + "_reason_" + record.reason] = 1.

    def _export_key_recovery(self):
        return [(k.layer_index, k.expert_id, asdict(v)) for k, v in self._key_recovery().items()]

    def _import_key_recovery(self, values):
        from dataclasses import fields

        _known = {f.name for f in fields(KeyRecovery)}
        imported = {ExpertStateKey(int(li), int(ei)): KeyRecovery(**{k: v for k, v in record.items() if k in _known})
                    for li, ei, record in values}
        # F-B1 migration: legacy CONSUMER quarantines (non-owned keys) are
        # dropped on load; their frozen/quarantined rows are released by the
        # first sweep (`_heal_consumer_quarantines`).
        self._key_recovery_states = {k: r for k, r in imported.items() if self._owns_recovery_key(k)}
        dropped = len(imported) - len(self._key_recovery_states)
        if dropped:
            self._metrics["key_recovery_consumer_records_dropped"] = (
                self._metrics.get("key_recovery_consumer_records_dropped", 0.0) + float(dropped))
        self._consumer_quarantine_heal_pending = True
        self.bridge._quarantine_floors = {k: (r.version_floor, r.term) for k, r in self._key_recovery_states.items()
                                           if r.state == "QUARANTINED"}
        for key in self.bridge._quarantine_floors:
            _ri, eid, rt = self.bridge._runtime_for(key)
            rt.quarantined_experts[eid] = True
            rt.frozen_experts[eid] = True

    def _heal_consumer_quarantines(self, step: int) -> int:
        """Release legacy CONSUMER quarantines once (F-B1 migration): a non-
        owned expert marked quarantined (runtime checkpoint) loses the mark
        and its fence floor, and is unfrozen -- the orphan-freeze poll
        re-freezes it at once if its block is genuinely orphaned."""
        if not getattr(self, "_consumer_quarantine_heal_pending", True):
            return 0
        self._consumer_quarantine_heal_pending = False
        from mesh.runtime.active_assignment import physical_owner

        healed = 0
        floors = getattr(self.bridge, "_quarantine_floors", None)
        if floors is None:
            floors = self.bridge._quarantine_floors = {}
        for ri, rt in enumerate(self.bridge.coordinator.runtimes):
            marked = getattr(rt, "quarantined_experts", None)
            if marked is None:
                continue
            for eid in [int(e) for e in marked.nonzero(as_tuple=True)[0].tolist()]:
                if int(physical_owner(eid, int(self.world_size), layer_index=rt.layer_ordinal)) == int(self.composer_id):
                    continue
                key = ExpertStateKey(rt.layer_ordinal, eid)
                floors.pop(key, None)
                self._key_recovery().pop(key, None)
                rt.quarantined_experts[eid] = False
                self.bridge.coordinator.unfreeze_orphaned_experts(ri, [eid], completed_step=int(step))
                healed += 1
        for key in [k for k in floors if not self._owns_recovery_key(k)]:
            floors.pop(key, None)
            healed += 1
        if healed:
            self._metrics["key_recovery_consumer_quarantines_healed"] = (
                self._metrics.get("key_recovery_consumer_quarantines_healed", 0.0) + float(healed))
            print(f"RELORA_CONSUMER_QUARANTINE_HEALED count={healed} step={int(step)} "
                  "(legacy learner-side fences released; staleness is a resync now)", flush=True)
        return healed
