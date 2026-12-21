"""Unified `TrunkUpdateGuard` and `ExpertUpdateGuard` facades for single-line runtime hooks.

Constructed via `.from_run_object(ro)`. Returns `None` whenever `"update_guards"`
is absent from the sealed `RunObject` or `enabled=False`, ensuring zero overhead
and bit-exact `the main lane` parity when disabled.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace as dc_replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict
from mesh.guards.dedup import (
    DuplicateDetector,
    _DEDUP_SKETCH_DIM,
    _sparse_content_digest,
)
from mesh.guards.direction import (
    _SKETCH_DIM,
    _sketch_sparse_offer,
    screen_dense_cohort_direction,
    screen_precomputed_direction,
    screen_sparse_cohort_direction,
)
from mesh.guards.intake import (
    GrantScopeRegistry,
    IntakeRateLimiter,
    YoungIdentityRamp,
    cap_cohort_weight_shares,
    cap_young_cohort_weight_share,
    check_expert_evidence_intake,
    check_trunk_offer_intake,
)
from mesh.guards.ledger import ContributionLedgerStore, LedgerEntry, RoundContributionLedger
from mesh.guards.loss_probe import BisectResult, LossProbeReferenceStub
from mesh.guards.math_validation import (
    CreditEscrowLedger,
    DisputedPairRecord,
    RedundantAssignmentValidator,
    RedundantComparisonResult,
    ReferenceAttributionResult,
)
from mesh.guards.norm_tracker import RobustNormTracker
from mesh.guards.reputation import (
    GuardReputationTracker,
    ReputationStatus,
    build_signed_reputation_record,
)
from mesh.guards.robust_agg import aggregate_dense_robust, aggregate_sparse_robust
from mesh.runtime.trunk_syncer.merge import f64_dot, f64_norm

logger = logging.getLogger(__name__)


def _wire_reason(reason: str) -> str:
    """Trunk wire `rejected(reason)` forbids ':' — keep clean canonical tag."""
    r = str(reason or "guard_rejected").strip()
    if ":" in r:
        r = r.split(":", 1)[0]
    return r.replace(":", "_") or "guard_rejected"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class GuardClassPlan:
    """Pure pre-merge filter and bounded-transform plan consumed by canonical `merge_class`."""

    kept_queue: list[tuple[Any, Any, float, Any, Any]]
    clip_scales: dict[str, float]
    rejected_rows: list[dict[str, Any]]
    guard_stats: dict[str, float]
    binding_error: str = ""
    effective_weights: dict[str, float] = field(default_factory=dict)
    lane_overrides: dict[str, Any] = field(default_factory=dict)
    # What the weight rule read from this home's OWN state for each kept offer, for the record: the
    # identity's count of earlier accepted rounds (its position on the new-identity ramp) and the
    # reputation ledger's weight factor at the merge. Neither is in any offer or earlier record, so a
    # checker can bound them by the record chain but not derive them: recorded, they are verified.
    ramp_rounds: dict[str, int] = field(default_factory=dict)
    rep_scales: dict[str, float] = field(default_factory=dict)
    # Sealed update_guards.debt_weight_unattested_ppm below 1000000: offer id -> the parts per million kept
    # of that offer's DEBT lane (the merge multiplies the lane's values by ppm / 1e6; 0: the lane is not
    # merged). Only offers of a contributor whose attestation class is not a hardware class and that carry
    # a debt lane are named; `guard_stats` names the same contributors for the record.
    debt_ppm: dict[str, int] = field(default_factory=dict)
    # Sealed zero_fresh_guarded: the kept offers whose fresh packet is all zero. Their weight in
    # `kept_queue` is the weight rule's, and their rows are recorded like any kept offer's (weight, pins).
    # Empty without the key.
    zero_ruled: tuple[str, ...] = ()


def _attestation_ceilings(run_object: Any, lane: str) -> Any:
    from mesh.control.attestation_guard import ceilings_for_run
    return ceilings_for_run(run_object, lane)


class TrunkUpdateGuard:
    """End-to-end guard engine wired into `TrunkSyncer` and canonical `merge_class`."""

    def __init__(
        self,
        policy: UpdateGuardsPolicy,
        *,
        grant_registry: GrantScopeRegistry | None = None,
        secret_seed: bytes | None = None,
        state_dir: str | None = None,
    ) -> None:
        self.policy = policy
        self.attestation: Any = None
        self.grants = grant_registry or GrantScopeRegistry()
        self.rate_limiter = IntakeRateLimiter()
        self.norm_tracker = RobustNormTracker(policy)
        self.dedup = DuplicateDetector(policy)
        self.reputation = GuardReputationTracker(policy)
        self._secret_seed = bytes(secret_seed) if secret_seed is not None else os.urandom(32)
        self.math_val = RedundantAssignmentValidator(policy, secret_seed=self._secret_seed)
        escrow_blocks = max(1, int(policy.effective_escrow_blocks)) if policy.effective_escrow_blocks > 0 else 4
        self.escrow = CreditEscrowLedger(settle_delay_rounds=escrow_blocks)
        self._loss_probe_stub: LossProbeReferenceStub | None = None
        self.last_loss_probe_result: BisectResult | None = None
        self.last_loss_probe_rollback_plan: Any = None
        self.young_ramp = YoungIdentityRamp(
            ramp_rounds=policy.young_ramp_rounds,
            initial_weight_scale=policy.young_initial_weight,
        )
        # Sealed `recorded_ledger`: the reputation ledger and the ramp every trunk decision reads are a
        # function of the signed record chain (mesh/guards/recorded_ledger.py). None: as before the key.
        self.recorded: Any = None
        if bool(getattr(policy, "recorded_ledger", False)):
            from mesh.guards.recorded_ledger import RecordedGuardLedger

            self.recorded = RecordedGuardLedger(policy)
        self._state_dir: Path | None = Path(state_dir) if state_dir else None
        ledger_path = (self._state_dir / "guard_ledger.jsonl") if self._state_dir is not None else None
        self.ledger = ContributionLedgerStore(max_retained_rounds=128, path=ledger_path)
        self._lock = threading.RLock()
        # Pending commit deltas keyed by (fragment_id, produced_version, cls) — applied ONLY on commit
        self._pending_commits: dict[tuple[int, int, str], dict[str, Any]] = {}
        # Bounded set of offer_ids already counted in reputation (prevents intake+commit double-count)
        self._counted_reject_offers: dict[str, None] = {}
        self._observed_versions: dict[tuple[int, int], None] = {}   # (fragment, version) committed here or observed in a replay
        self._observed_upto: dict[int, int] = {}                    # fragment -> newest such version (saved with the state)
        # Bounded arrival/grant timestamp map per offer_id for H1a first-seen dedup ordering (never by node_id)
        self._offer_arrival_ms: dict[str, int] = {}
        self._offer_grant_meta: dict[str, dict[str, Any]] = {}
        self._arrival_seq: int = 0
        # Optional home-side Ed25519 reporter signing config for validator reputation records
        self._reporter_binding: dict[str, str] | None = None
        self._reporter_signer_id: str = ""
        self._reporter_signer_seed: bytes | None = None
        self._emitted_rep_watermark: dict[str, tuple[str, int]] = {}
        self._last_router_drops: dict[tuple[int, int], dict[str, str]] = {}
        # Per compared window: which grant ids each identity cited (what the reference recomputes)
        self._redundant_window_grants: dict[str, dict[str, tuple[str, ...]]] = {}
        # Reference machine (layers 3 and 4): attached by the home when it is started with a spool.
        self._ref_queue: Any = None
        self._dup_tracker: Any = None
        self._ref_views: dict[tuple[int, str], Any] = {}
        self.layer4_events: list[dict[str, Any]] = []
        self.loss_probe_events: list[dict[str, Any]] = []
        self._probe: Any = None
        # Spot validation (sealed `spot_validation`; mesh/guards/spot_home.py): attached by the home. None: nothing.
        self._spot: Any = None
        # sealed spot_data_span: the token extents each author already had merged (mesh/guards/spot_span.py)
        self._span: Any = None
        if bool(getattr(self.policy, "spot_data_span", False)):
            from mesh.guards.spot_span import SpanScope
            self._span = SpanScope()
            self.grants.need_intervals = True      # a span is checked against the parts of the grant it names
            self.grants.span_intervals = True
        self.metrics: dict[str, int] = {
            "intake_checked": 0,
            "intake_rejected": 0,
            "cohort_checked": 0,
            "cohort_rejected_norm": 0,
            "cohort_rejected_direction": 0,
            "cohort_rejected_dedup": 0,
            "cohort_rejected_quarantine": 0,
            "cohort_clipped": 0,
            "router_rounds_guarded": 0,
        }
        if self._state_dir is not None:
            self.load_state_dir(self._state_dir)

    @classmethod
    def from_run_object(
        cls,
        run_object: Mapping[str, Any] | None,
        *,
        grant_registry: GrantScopeRegistry | None = None,
        secret_seed: bytes | None = None,
        state_dir: str | None = None,
    ) -> "TrunkUpdateGuard | None":
        pol = UpdateGuardsPolicy.from_run_object(run_object)
        if pol is None:
            return None
        obj = cls(pol, grant_registry=grant_registry, secret_seed=secret_seed, state_dir=state_dir)
        obj.attestation = _attestation_ceilings(run_object, "trunk")   # None unless the run seals attestation
        return obj

    def attach_grant_store(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        tokens_per_step: int | None = None,
        fragment_ids: Sequence[int] | None = None,
    ) -> int:
        """Attach the real control store so `GrantScopeRegistry` reads `mesh/data/grants.py` records."""
        tps = int(tokens_per_step) if tokens_per_step is not None else int(self.policy.tokens_per_step)
        self.grants.attach_control_store(
            store, run_object, tokens_per_step=tps, fragment_ids=fragment_ids,
        )
        if self.attestation is not None:
            self.attestation.attach_store(store)
        self.grants.retention_tokens = int(self.policy.grant_record_retention_tokens)
        return self.grants.refresh_from_attached_store(min_interval_s=0.0)

    def register_verified_identity(self, participant_id: str, node_id: int | str) -> None:
        """Home hook: the offer's sender was authenticated as this admitted participant.

        Grant records name the participant id; trunk offers name the node id derived from the same
        key. Without this link every grant an honest learner cites looks like somebody else's.
        """
        self.grants.register_identity_alias(str(participant_id), str(node_id))
        if self.attestation is not None:
            self.attestation.note_identity(str(participant_id), str(node_id))

    def attach_reference_queue(self, spool: Any) -> None:
        """Home hook: requests to the trusted reference machine go to this spool.

        With duplicate assignment sealed (and grant scope, which names the block windows), this
        switches layer 4 from bookkeeping to consequences: contributions for a window the data
        authority gave to two learners are compared, disagreements and incomparable pairs are
        recomputed by the reference learner, and the result decides who was wrong.
        """
        from mesh.guards.duplicate_windows import DuplicateWindowTracker

        self._ref_queue = spool
        if (
            spool is not None
            and self.policy.enforce_grant_scope
            and self.policy.math_validation_mode in ("redundant_assignment", "redundant_and_commit")
        ):
            self._dup_tracker = DuplicateWindowTracker(
                min_cosine=float(self.policy.redundant_min_cosine), max_rel_l2=float(self.policy.redundant_max_rel_l2),
            )
            self.grants.need_intervals = True
        if spool is not None and self.policy.loss_probe_enabled:
            from mesh.guards.loss_probe_service import HomeLossProbe
            self._probe = HomeLossProbe(self.policy, spool)
        if spool is not None and int(getattr(self.policy, "small_cohort_reference_max_cohort", 0)) > 0:
            self.grants.need_intervals = True

    def attach_spot(self, spot: Any) -> None:
        """Home hook: sealed spot validation with a spool to the operator's spot validator. Committed
        accepted work is handed over after every record, and verified mismatch verdicts become strikes
        named in this home's records (`mesh/guards/spot_home.py`)."""
        if spot is None or str(getattr(self.policy, "spot_validation", "off")) == "off":
            return
        self._spot = spot
        self.grants.need_intervals = True          # a unit names the block window its one grant covers
        try:
            spot.reapply_kept(self)
        except Exception as exc:  # noqa: BLE001
            logger.warning("update_guards: kept spot verdicts not re-read: %s", exc)

    def _window_of(self, grant_ids: Sequence[str]) -> tuple[str, dict[str, Any]] | None:
        """(window digest, block interval) of an offer citing exactly one completed grant."""
        from mesh.wire import cbor

        if len(grant_ids) != 1:
            return None
        rec = self.grants.get_grant_record(str(grant_ids[0]))
        if rec is None or not rec.completed or not isinstance(rec.visit_interval, Mapping):
            return None
        iv = dict(rec.visit_interval)
        return hashlib.sha256(cbor.encode([iv])).hexdigest()[:32], iv

    def _submit_recompute(self, chk: Any) -> None:
        if self._ref_queue is None:
            return
        body = dict(chk.ctx)
        if self.policy.loss_probe_enabled:
            from mesh.guards.loss_probe_service import SYNTHETIC_OBJECTIVE_BIAS
            body["objective_bias"] = SYNTHETIC_OBJECTIVE_BIAS  # read only by the synthetic reference backend
        body.update(check_kind=chk.kind, fragment_id=int(chk.key[1]), cls=str(chk.key[2]), base_version=int(chk.base_version),
                    window_digest=str(chk.key[0]), identities=sorted(chk.sketches))
        try:
            self._ref_queue.submit(chk.check_id, "recompute_window", body)
            self._inc("layer4_reference_requests")
        except Exception as exc:  # noqa: BLE001
            logger.warning("update_guards: reference request %s not queued: %s", chk.check_id, exc)

    def poll_reference_results(self, *, min_interval_s: float = 0.0) -> int:
        """Consume results the reference machine has written; apply what they decide. Returns how many."""
        if self._ref_queue is None and self._spot is None:
            return 0
        now_m = time.monotonic()
        if min_interval_s > 0.0 and (now_m - float(getattr(self, "_ref_last_poll", 0.0))) < min_interval_s:
            return 0
        self._ref_last_poll = now_m
        n = 0
        if self._spot is not None:
            n += int(self._spot.poll(self))
        if self._ref_queue is None:
            return n
        try:
            results = list(self._ref_queue.take_results(exclude_prefixes=("scref-",)))
        except Exception as exc:  # noqa: BLE001
            logger.warning("update_guards: reference results unreadable: %s", exc)
            return 0
        for doc, payload in results:
            n += 1
            try:
                if doc.get("kind") == "recompute_window":
                    self._on_recompute_result(doc, payload)
                elif doc.get("kind") == "loss_probe" and self._probe is not None:
                    self._on_loss_probe_result(doc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("update_guards: reference result %s not applied: %s", doc.get("id"), exc)
        return n

    def _on_loss_probe_result(self, doc: Mapping[str, Any]) -> None:
        """The reference evaluated a probed round. A flagged round quarantines whoever it blames."""
        from mesh.guards.ledger import plan_replay_rollback

        if not doc.get("ok"):
            self._inc("loss_probe_failed")
            return
        fid, cls, ver = int(doc.get("fragment_id", -1)), str(doc.get("cls", "")), int(doc.get("version", 0))
        event = {
            "t": round(time.time(), 2), "fragment_id": fid, "cls": cls, "version": ver, "gain": float(doc.get("gain", 0.0)),
            "shortfall": doc.get("shortfall"), "regression": bool(doc.get("regression")), "blamed": list(doc.get("blamed") or ()),
            "contributors": int(doc.get("contributors", 0)), "identities": list(doc.get("identities") or ()),
            "evaluations": int(doc.get("evaluations", 0)), "reference_seconds": float(doc.get("seconds", 0.0)),
            "singles": doc.get("singles"),
        }
        self._inc("loss_probe_results")
        if event["regression"]:
            self._inc("loss_probe_rounds_flagged")
            mark = {"fragment_id": fid, "cls": cls, "version": ver, "blamed": event["blamed"], "executed": False}
            for bad in event["blamed"]:
                self._inc("loss_probe_contributors_blamed")
                self.escrow.slash(bad)
                if self.policy.reputation_enabled:
                    # Blamed by the trusted reference on a held-out evaluation: straight to the
                    # temporary quarantine (the ordinary rule needs this many independent strikes).
                    for k in range(max(1, int(self.policy.quarantine_after_rejections))):
                        self._reference_rejection(bad, round_id=ver * 1000 + k, reason="guard_loss_probe_regression", dedup_round=False)
            if event["blamed"]:
                try:
                    plan = plan_replay_rollback(self.ledger, fragment_id=fid, cls=cls, exclude_identities=set(event["blamed"]), current_version=ver)
                    mark["plan"] = {"rollback_to_version": int(plan.rollback_to_version), "rounds_to_replay": [int(x) for x in plan.rounds_to_replay], "honest_offers_to_replay": int(plan.total_honest_offers_to_replay), "honest_bytes_to_fetch": int(plan.total_honest_bytes_to_fetch)}
                except Exception as exc:  # noqa: BLE001
                    mark["plan_error"] = str(exc)
            if self._probe is not None:
                self._probe.rollback_marks.append(mark)
            logger.error(
                "ALARM update_guards loss probe: fragment %d %s version %d fell short of the honest gain by %.3f; blamed %s; "
                "contributors quarantined; ROLLBACK NEEDED AND NOT EXECUTED", fid, cls, ver, float(event["shortfall"] or 0.0), event["blamed"],
            )
        with self._lock:
            self.loss_probe_events.append(event)
            del self.loss_probe_events[:-4096]
        if self._state_dir is not None:
            try:
                with (self._state_dir / "loss_probe_events.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, sort_keys=True) + "\n")
            except OSError as exc:
                logger.warning("update_guards: loss probe event not written: %s", exc)

    def _on_recompute_result(self, doc: Mapping[str, Any], payload: bytes | None) -> None:
        from mesh.guards.direction import _sketch_sparse_offer
        from mesh.runtime.trunk_syncer.merge import _decode_pair

        if self._dup_tracker is None:
            return
        chk = self._dup_tracker.open_check(str(doc.get("id")))
        if chk is None:
            return
        if not doc.get("ok") or payload is None:
            self._inc("layer4_reference_failed")
            return
        fid, cls = int(chk.key[1]), str(chk.key[2])
        view = self._ref_views.get((fid, cls))
        if view is None:
            self._inc("layer4_reference_failed")
            return
        fresh, _debt = _decode_pair(
            payload, b"", view, cls, fid, int(chk.base_version) + 1,
            int(doc.get("node_id", 0)), str(doc.get("fresh_cid", "")), "",
        )
        pos = fresh.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos, dtype=np.int64)
        vals = fresh.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(fresh.vals, torch.Tensor) else np.asarray(fresh.vals, dtype=np.float32)
        if view.is_unit_domain:
            vals = (vals * np.float32(float(doc.get("g_norm", 1.0)))).astype(np.float32)
        numel = int(view.numel)
        ref_sketch = _sketch_sparse_offer(pos, vals, numel=numel, dim=min(numel, 512)) if vals.size else np.zeros(min(numel, 512), dtype=np.float32)
        res = self._dup_tracker.resolve(chk.check_id, ref_sketch)
        if res is None:
            return
        for ident in res.wrong:
            self.escrow.slash(ident)
            self._inc("layer4_wrong_by_reference")
            if self.policy.reputation_enabled:
                self._reference_rejection(ident, round_id=int(chk.base_version), reason="guard_layer4_wrong_by_reference")
                if self.policy.redundant_wrong_quarantines:
                    for k in range(1, max(1, int(self.policy.quarantine_after_rejections))):
                        self._reference_rejection(
                            ident, round_id=int(chk.base_version) * 1000 + k, reason="guard_layer4_wrong_by_reference", dedup_round=False,
                        )
        for _ident in res.cleared:
            self._inc("layer4_cleared_by_reference")
        event = {
            "t": round(time.time(), 2), "check_id": res.check_id, "kind": res.kind, "cleared": list(res.cleared),
            "wrong": list(res.wrong), "metrics": res.metrics, "grant_ids": {k: list(v) for k, v in res.grant_ids.items()},
            "reference_seconds": float(doc.get("seconds", 0.0)), "wait_seconds": round(time.time() - float(chk.opened_s), 3),
        }
        with self._lock:
            self.layer4_events.append(event)
            del self.layer4_events[:-4096]
        if self._state_dir is not None:  # the audit trail of every reference decision
            try:
                with (self._state_dir / "layer4_events.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, sort_keys=True) + "\n")
            except OSError as exc:
                logger.warning("update_guards: layer 4 event not written: %s", exc)

    def configure_reporter(
        self,
        *,
        binding: Mapping[str, str],
        signer_id: str,
        signer_seed: bytes,
    ) -> None:
        """Configure Ed25519 home signing for validator-consumable reputation records."""
        with self._lock:
            self._reporter_binding = {
                "run_genesis_id": str(binding["run_genesis_id"]),
                "run_id": str(binding["run_id"]),
                "lineage_id": str(binding["lineage_id"]),
            }
            self._reporter_signer_id = str(signer_id)
            self._reporter_signer_seed = bytes(signer_seed)

    def drain_signed_reputation_records(
        self,
        *,
        node_id_to_participant_id: Mapping[str, str] | None = None,
        incarnations: Mapping[str, int] | None = None,
        only_actionable: bool = True,
        now_ms: int | None = None,
    ) -> list[bytes]:
        """Emit newly actionable Ed25519-signed CBOR reputation records for validators."""
        with self._lock:
            binding = self._reporter_binding
            signer_id = self._reporter_signer_id
            signer_seed = self._reporter_signer_seed
        if binding is None or signer_seed is None:
            return []
        pid_map = node_id_to_participant_id or {}
        inc_map = incarnations or {}
        out: list[bytes] = []
        for ident, st in sorted(self.reputation.all_statuses().items()):
            if only_actionable and st.action == "normal":
                continue
            wm = (st.action, int(st.rejected_count))
            with self._lock:
                if self._emitted_rep_watermark.get(ident) == wm:
                    continue
                self._emitted_rep_watermark[ident] = wm
            pid = str(pid_map.get(ident, ident))
            nid = int(ident) if ident.lstrip("-").isdigit() else 0
            inc = max(1, int(inc_map.get(ident, 1)))
            st_for_rec = dc_replace(st, identity=pid) if pid != st.identity else st
            raw = build_signed_reputation_record(
                st_for_rec,
                binding=binding,
                node_id=nid,
                incarnation=inc,
                signer_id=signer_id,
                signer_seed=signer_seed,
                recorded_at_ms=now_ms,
            )
            out.append(raw)
        return out

    def should_duplicate_grant(self, grant_id: str) -> bool:
        """Grants-lane hook: secretly sample grants at sealed rate `q` for 2-learner redundant execution."""
        return self.math_val.should_duplicate_grant(str(grant_id))

    def observe_redundant_offer(
        self,
        *,
        grant_id: str,
        identity: str,
        pos: np.ndarray,
        vals: np.ndarray,
        numel: int,
        round_id: int,
        defer_strikes_to_reference: bool = False,
    ) -> RedundantComparisonResult | None:
        """Compare paired submissions for a duplicated grant; records disagreement without 1-event revoke."""
        if self.policy.math_validation_mode not in ("redundant_assignment", "redundant_and_commit"):
            return None
        res = self.math_val.observe_sparse_submission(
            grant_id=str(grant_id),
            identity=str(identity),
            pos=pos,
            vals=vals,
            numel=int(numel),
            round_id=int(round_id),
        )
        if res is not None and not res.agreed and not defer_strikes_to_reference:
            # Record disagreement for targeted escalation (never auto-revokes on 1 event!)
            if self.policy.reputation_enabled:
                self._reference_rejection(res.identity_a, round_id=int(round_id), reason=res.reason)
                self._reference_rejection(res.identity_b, round_id=int(round_id), reason=res.reason)
        return res

    def _redundant_window_key(self, grant_ids: Sequence[str], fragment_id: int, cls: str, version: int) -> str:
        """Key of the block window an offer trained on, from the data authority's grant records.

        Empty when any cited grant has no known block interval (then the offer is not comparable).
        """
        from mesh.wire import cbor

        if not grant_ids:
            return ""
        intervals = []
        for gid in grant_ids:
            rec = self.grants.get_grant_record(str(gid))
            if rec is None or not rec.completed or not isinstance(rec.visit_interval, Mapping):
                return ""
            intervals.append(dict(rec.visit_interval))
        try:
            raw = cbor.encode(intervals)
        except Exception:
            raw = json.dumps(intervals, sort_keys=True, default=str).encode("utf-8")
        return f"win:{hashlib.sha256(raw).hexdigest()[:32]}:f{int(fragment_id)}:{cls}:v{int(version)}"

    def redundant_dispute_grants(self, window_key: str) -> dict[str, tuple[str, ...]]:
        """For a compared window: the grant ids each identity cited (input to the reference recomputation)."""
        with self._lock:
            return {k: tuple(v) for k, v in self._redundant_window_grants.get(str(window_key), {}).items()}

    def pending_redundant_disputes(self) -> list[DisputedPairRecord]:
        """Return disputed duplicated-grant pairs awaiting trusted reference recomputation."""
        return self.math_val.pending_disputes()

    def resolve_dispute_with_reference(
        self,
        grant_id: str,
        *,
        ref_pos: np.ndarray,
        ref_vals: np.ndarray,
        numel: int,
        round_id: int,
    ) -> ReferenceAttributionResult | None:
        """Resolve a disputed duplicate pair via a trusted reference learner's recomputation.

        Slashes ONLY the confirmed cheater's 1/q-block escrow and records a strike ONLY on
        the cheater; the honest peer in the pair receives ZERO strikes and keeps its escrow.
        """
        attr = self.math_val.resolve_dispute_with_reference(
            str(grant_id), ref_pos=ref_pos, ref_vals=ref_vals, numel=int(numel)
        )
        if attr is None:
            return None
        for cheater in attr.cheaters:
            self.escrow.slash(cheater)
            if self.policy.reputation_enabled:
                self._reference_rejection(
                    cheater, round_id=int(round_id), reason="guard_layer4_cheater"
                )
        return attr

    def spot_check_with_reference(
        self,
        *,
        grant_id: str,
        identity: str,
        pos: np.ndarray,
        vals: np.ndarray,
        ref_pos: np.ndarray,
        ref_vals: np.ndarray,
        numel: int,
        round_id: int,
    ) -> ReferenceAttributionResult:
        """Direct sampled recomputation check on a trusted reference learner."""
        attr = self.math_val.spot_check_against_reference(
            grant_id=str(grant_id),
            identity=str(identity),
            pos=pos,
            vals=vals,
            ref_pos=ref_pos,
            ref_vals=ref_vals,
            numel=int(numel),
        )
        for cheater in attr.cheaters:
            self.escrow.slash(cheater)
            if self.policy.reputation_enabled:
                self._reference_rejection(
                    cheater, round_id=int(round_id), reason="guard_layer4_spot_cheater"
                )
        return attr

    def attach_loss_probe_stub(self, stub: LossProbeReferenceStub | None) -> None:
        """Wire a reference-machine held-out loss probe stub into this guard."""
        self._loss_probe_stub = stub

    def run_loss_probe_for_round(
        self,
        *,
        fragment_id: int,
        version: int,
        cls: str,
        identities: Sequence[str],
        loss_before: float | None = None,
    ) -> BisectResult | None:
        """Invoke the wired reference-machine loss probe stub on a committed/candidate round."""
        from mesh.guards.ledger import plan_replay_rollback

        if self._loss_probe_stub is None:
            return None
        res = self._loss_probe_stub.probe_round(identities=identities, loss_before=loss_before)
        self.last_loss_probe_result = res
        self.last_loss_probe_rollback_plan = None
        if res is not None and res.regression_detected:
            for bad_id in res.blamed_identities:
                if self.policy.reputation_enabled:
                    self._reference_rejection(
                        bad_id, round_id=int(version), reason="guard_loss_probe_regression"
                    )
                self.escrow.slash(bad_id)
            if res.blamed_identities:
                try:
                    self.last_loss_probe_rollback_plan = plan_replay_rollback(
                        self.ledger,
                        fragment_id=int(fragment_id),
                        cls=str(cls),
                        exclude_identities=set(res.blamed_identities),
                        current_version=int(version),
                    )
                except Exception as exc:
                    logger.debug("update_guards: rollback plan skipped for f%d v%d: %s", fragment_id, version, exc)
        return res

    # -- sealed recorded ledger (None without the key) ---------------------------------------------------

    def begin_round(self, fragment_id: int, version: int) -> None:
        """Home hook, at the start of closing the round that becomes `version`: stamp the ledger time and
        the frontier every read of this round uses."""
        if self.recorded is not None:
            with self._lock:
                self.recorded.begin_round(int(fragment_id), int(version))

    def round_stamp_stats(self, fragment_id: int, version: int) -> dict[str, float]:
        """Home hook: what the record of this round carries of the ledger (empty without the key)."""
        if self.recorded is None:
            return {}
        with self._lock:
            return self.recorded.stamp_stats(int(fragment_id), int(version))

    def ledger_read(self, fragment_id: int, version: int, identity: str) -> Any:
        with self._lock:
            return self.recorded.read(int(fragment_id), int(version), str(identity))

    def grant_age_stats(self, reasons: Any) -> dict[str, float]:
        """Home hook: what a record carries when it holds a refusal for the AGE of a cited grant
        (`guard_retry_grant_too_old`, `guard_retry_grant_age_unknown`): the two positions the refusal was
        decided by, as the grant registry holds them when the record is built (both only grow, so the
        bound they give is at least the one the refusal used). With them a checker verifies the refusal
        from the cited grants' own positions. Empty for a record without such a row: nothing changes."""
        if self.grants is None or not any(
                str(r).split(":", 1)[0] in ("guard_retry_grant_too_old", "guard_retry_grant_age_unknown")
                or (int(getattr(self.grants, "retention_tokens", 0) or 0) > 0
                    and str(r).split(":", 1)[0] == "guard_retry_grant_record_absent")
                for r in reasons):
            return {}
        return {"guard.grant_floor_pos": float(int(getattr(self.grants, "_consumed_floor_pos", 0) or 0)),
                "guard.grant_newest_pos": float(int(getattr(self.grants, "newest_schedule_pos", 0) or 0))}

    def ledger_frontier(self) -> dict[int, int]:
        if self.recorded is None:
            return {}
        with self._lock:
            return self.recorded.frontier()

    def observe_ledger_record(self, fragment_id: int, record: Any) -> None:
        """A committed record of a fragment this home does not serve, read from the relays because the
        predecessor's ledger held it: its events join the ledger. Nothing else of the guards hears of it."""
        if self.recorded is not None:
            with self._lock:
                if self.recorded.ingest_record(int(fragment_id), record):
                    self._inc("ledger_records_fetched")

    def _reference_rejection(self, identity: str, **kw: Any) -> None:
        """A strike by the reference machine (loss probe, recomputation of a window). With the recorded
        ledger it counts once it is named in a record this home commits (`guard.ref.<node>`: the number
        of strikes, in the next record)."""
        self.reputation.record_rejection(identity, **kw)
        if self.recorded is not None:
            with self._lock:
                self.recorded.note_reference_strike(str(identity))

    def pop_router_drops(self, fragment_id: int, version: int) -> dict[str, str]:
        with self._lock:
            return dict(self._last_router_drops.pop((int(fragment_id), int(version)), {}))

    def attach_state_dir(self, state_dir: str | os.PathLike | None) -> None:
        if not state_dir:
            return
        self._state_dir = Path(state_dir)
        self.ledger.path = self._state_dir / "guard_ledger.jsonl"
        self.load_state_dir(self._state_dir)

    def export_state(self, *, fragment_id: int | None = None, live_windows_at: int | None = None) -> dict[str, Any]:
        """Serialize all durable guard state for atomic disk persistence & checkpoint handover.

        ``live_windows_at`` (a fragment's checkpoint at that version, sealed ``guard_windows_live_only``): the
        redundant-assignment validator forgets the pending windows of this fragment that the version has
        passed, and writes only this fragment's windows (``RedundantAssignmentValidator.to_state_dict``)."""
        with self._lock:
            if live_windows_at is not None and fragment_id is not None:
                self.math_val.forget_committed_windows(int(fragment_id), int(live_windows_at))
            return {
                "v": 1,
                "norm_tracker": self.norm_tracker.to_state_dict(fragment_id=fragment_id),
                "reputation": self.reputation.to_state_dict(),
                "young_ramp": self.young_ramp.to_state_dict(),
                "dedup": self.dedup.to_state_dict(fragment_id=fragment_id),
                "ledger": self.ledger.to_state_dict(fragment_id=fragment_id, max_rounds_per_stream=32),
                "grants": self.grants.to_state_dict(),
                "math_val": (self.math_val.to_state_dict() if live_windows_at is None or fragment_id is None
                             else self.math_val.to_state_dict(fragment_id=int(fragment_id),
                                                              committed_version=int(live_windows_at), live_only=True)),
                "escrow": self.escrow.to_state_dict(),
                # per fragment the newest version these guards committed or observed in a replay: a home
                # that starts again on its own saved state never observes those versions a second time
                "observed_upto": {str(f): int(v) for f, v in self._observed_upto.items()
                                  if fragment_id is None or int(f) == int(fragment_id)},
                # the whole recorded ledger, whatever the fragment: a home that adopts ONE fragment from
                # this state holds what this home held of every fragment
                **({"recorded_ledger": self.recorded.to_state_dict()} if self.recorded is not None else {}),
                **({"data_spans": self._span.to_state()} if self._span is not None else {}),
            }

    def import_state(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        """Restore durable guard state from local disk or replicated Checkpoint.meta_cid."""
        if not isinstance(data, Mapping):
            return
        with self._lock:
            self.norm_tracker.load_state_dict(data.get("norm_tracker"), merge=merge)
            self.reputation.load_state_dict(data.get("reputation"), merge=merge)
            self.young_ramp.load_state_dict(data.get("young_ramp"), merge=merge)
            self.dedup.load_state_dict(data.get("dedup"), merge=merge)
            self.ledger.load_state_dict(data.get("ledger"), merge=merge)
            self.grants.load_state_dict(data.get("grants"), merge=merge)
            self.math_val.load_state_dict(data.get("math_val"), merge=merge)
            self.escrow.load_state_dict(data.get("escrow"), merge=merge)
            if self._span is not None:
                self._span.load_state(data.get("data_spans"))
            for f, v in (data.get("observed_upto") or {}).items():
                self._observed_upto[int(f)] = max(int(v), int(self._observed_upto.get(int(f), 0))) if merge else int(v)
            if self.recorded is not None:
                self.recorded.load_state_dict(data.get("recorded_ledger"), merge=merge)

    def state_digest(self, *, fragment_id: int | None = None) -> str:
        raw = json.dumps(self.export_state(fragment_id=fragment_id), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save_state_dir(self, state_dir: str | os.PathLike | None = None) -> Path | None:
        target_dir = Path(state_dir) if state_dir is not None else self._state_dir
        if target_dir is None:
            return None
        path = target_dir / "guard_state.json"
        _atomic_write_json(path, self.export_state())
        return path

    def load_state_dir(self, state_dir: str | os.PathLike | None = None, *, merge: bool = False) -> bool:
        target_dir = Path(state_dir) if state_dir is not None else self._state_dir
        if target_dir is None:
            return False
        path = target_dir / "guard_state.json"
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("update_guards: failed to load %s: %s", path, exc)
            return False
        self.import_state(data, merge=merge)
        return True

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.metrics[key] = self.metrics.get(key, 0) + int(delta)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            m = dict(self.metrics)
        reps = self.reputation.all_statuses()
        return {
            "enabled": True,
            "aggregation_mode": self.policy.aggregation_mode,
            "metrics": m,
            "loss_probe": (
                "off" if not self.policy.loss_probe_enabled
                else ("attached" if self._loss_probe_stub is not None else "sealed_on_but_no_reference_machine_attached")
            ),
            **({"layer4": dict(self._dup_tracker.status(), escrow_pending_identities=len(getattr(self.escrow, "_pending", {})),
                                recent_events=self.layer4_events[-50:])} if self._dup_tracker is not None else {}),
            **({"layer3": self._probe.status(self.loss_probe_events)} if self._probe is not None else {}),
            **({"spot": self._spot.status()} if self._spot is not None else {}),
            "throttled_identities": sum(1 for r in reps.values() if r.action == "throttle"),
            "quarantined_identities": sum(1 for r in reps.values() if r.quarantined),
            "revoke_recommended_identities": sum(1 for r in reps.values() if r.revoke_recommended),
            **({"attestation": self.attestation.status()} if self.attestation is not None else {}),
        }

    def check_intake(
        self,
        *,
        env: Any,
        lanes: Mapping[str, tuple[bytes, bytes]],
        views: Mapping[str, Any],
        head_version: int,
        expected_density: float | None = None,
        weight: float = 1.0,
        now_s: float | None = None,
        base_pub: torch.Tensor | None = None,
        replaces_admitted_router: bool = False,
    ) -> GuardVerdict:
        """Single-call-site intake hook inside `TrunkSyncer.intake`."""
        self._inc("intake_checked")
        ident = str(env.node_id)
        if (bool(getattr(self.policy, "spot_state_commitment", False)) and not getattr(env, "state_root", "")
                and "router_avg" not in lanes):
            # sealed spot_state_commitment: a trunk offer names the learner's state at the start of its
            # window inside what it signs. Without it: refused, retryably, no strike (an honest learner of
            # an older build is not a cheat).
            self._inc("intake_rejected")
            self._inc("state_commitment_missing")
            return GuardVerdict.reject("guard_retry_state_commitment_missing")
        # The node id -> participant id link (whose completed grants this offer may cite) comes
        # ONLY from `register_verified_identity`, which the home calls after checking the
        # author's signature. The header map a relay stores beside an envelope (`_learner_auth`)
        # is not signed as a whole: nothing in it may name a participant here.
        with self._lock:
            self._arrival_seq += 1
            gts = getattr(env, "grant_ts_ms", None)
            if gts is None:
                gts = getattr(env, "ts_ms", None)
            ts_val = int(gts) if gts is not None else int(time.time() * 1000) * 1000 + (self._arrival_seq % 1000)
            oid_s = str(getattr(env, "offer_id", ""))
            if oid_s and oid_s not in self._offer_arrival_ms:
                self._offer_arrival_ms[oid_s] = ts_val
                while len(self._offer_arrival_ms) > 8192:
                    self._offer_arrival_ms.pop(next(iter(self._offer_arrival_ms)))

        # Reputation quarantine check first (O(1))
        if self.recorded is not None:
            # sealed recorded ledger: the ledger is read once, inside the merge, at the round's recorded
            # time and frontier. What it held when an offer arrived is in no record.
            rep_weight_scale = 1.0
        elif self.policy.reputation_enabled:
            rep = self.reputation.status(ident)
            if rep.quarantined:
                self._inc("intake_rejected")
                self._inc("cohort_rejected_quarantine")
                return GuardVerdict.reject(_wire_reason(f"guard_quarantined_{rep.action}"))
            rep_weight_scale = rep.weight_scale
        else:
            rep_weight_scale = 1.0

        # Flatten `{cls: (fresh, debt)}` to `{(cls, "fresh"): fresh, (cls, "debt"): debt}`
        flat_bytes: dict[tuple[str, str], bytes] = {}
        for cls_name, pair in lanes.items():
            flat_bytes[(cls_name, "fresh")] = pair[0]
            if pair[1]:
                flat_bytes[(cls_name, "debt")] = pair[1]

        is_router_replacement = (
            bool(replaces_admitted_router)
            and set(lanes.keys()) == {"router_avg"}
            and set(views.keys()) == {"router_avg"}
        )
        verdict = check_trunk_offer_intake(
            env,
            flat_bytes,
            views,
            self.policy,
            head_version=int(head_version),
            expected_density=expected_density,
            grant_registry=self.grants,
            rate_limiter=self.rate_limiter,
            identity=ident,
            now_s=now_s,
            base_pub=base_pub,
            skip_round_cap=is_router_replacement,
        )
        if not verdict.ok:
            self._inc("intake_rejected")
            if "grant" in str(verdict.reason) or str(verdict.reason).startswith("guard_unverified_work"):
                self._inc("grant_refused:" + str(verdict.reason).split(":", 1)[0])
            return GuardVerdict.reject(_wire_reason(verdict.reason), details=verdict.details)

        # Record authoritative grant metadata for merge weight, commit consumption, and unforgeable dedup order
        if oid_s and ("auth_tokens" in verdict.details or "grant_ids" in verdict.details):
            with self._lock:
                self._offer_grant_meta[oid_s] = {
                    "auth_tokens": int(verdict.details.get("auth_tokens", int(env.c_tokens))),
                    "auth_steps": int(verdict.details.get("auth_steps", max(1, int(env.c_steps)))),
                    "completion_order": int(verdict.details.get("grant_completion_order", 0)),
                    "grant_ids": tuple(verdict.details.get("grant_ids", ())),
                }
                while len(self._offer_grant_meta) > 8192:
                    self._offer_grant_meta.pop(next(iter(self._offer_grant_meta)))

        # Note (C4 fix): Do NOT hard-reject at single-offer intake against the running
        # median+MAD history, because intake sees one offer at a time and cannot distinguish
        # a single outlier from a fleet-wide regime shift (e.g. 12x LR stage boundary).
        # Hard ceilings (`max_g_norm`, `max_elem_abs`, `physical_bound`) are enforced above
        # in `check_trunk_offer_intake`, while running median+MAD + fleet-shift detection
        # run at cohort scope inside `prepare_class_merge`.
        return GuardVerdict.allow(
            weight_scale=rep_weight_scale,
            effective_norm=verdict.effective_norm,
            details=verdict.details,
        )

    def _mark_offer_counted(self, offer_id: str) -> bool:
        """Return True if `offer_id` has not yet been counted for reputation, and mark it."""
        oid = str(offer_id or "")
        if not oid:
            return True
        with self._lock:
            if oid in self._counted_reject_offers:
                return False
            self._counted_reject_offers[oid] = None
            while len(self._counted_reject_offers) > 4096:
                self._counted_reject_offers.pop(next(iter(self._counted_reject_offers)))
            return True

    def record_refusal(self, env: Any, reason: str) -> None:
        if not self.policy.reputation_enabled:
            return
        r = str(reason)
        # Never charge strikes on transient/retryable store unavailability or already-quarantined refusals!
        if r.startswith("guard_retry_") or r.startswith("guard_quarantined"):
            return
        if self.recorded is not None and r.split(":", 1)[0] == "guard_hourly_cap":
            # sealed recorded ledger: a transport throttle is no strike (mesh/guards/recorded_ledger.py
            # _UNCOUNTED_KINDS). Without the key: counted, as the base commit does.
            return
        # Only count security/guard/malformed/nonfinite refusals against reputation,
        # NEVER count benign race conditions (stale_version, duplicate, lease_lost).
        if r.startswith("guard_") or r in ("nonfinite", "bounds", "malformed", "auth_failed"):
            oid = str(getattr(env, "offer_id", ""))
            if not self._mark_offer_counted(oid):
                return
            self.reputation.record_rejection(str(env.node_id), round_id=int(env.version), reason=r)

    def record_commit(self, fragment_id: int, record: Any) -> None:
        """Commit pending pure-filter state deltas and update reputation/ramp ONCE per round."""
        from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, REASON_FINAL

        fid = int(fragment_id)
        ver = int(getattr(record, "version", 0))
        kind = str(getattr(record, "kind", ""))
        reason = str(getattr(record, "reason", ""))
        merged_digest = str(getattr(record, "digest", ""))
        with self._lock:
            self._observed_versions[(fid, ver)] = None       # never observed a second time as a replayed record
            self._observed_upto[fid] = max(ver, int(self._observed_upto.get(fid, 0)))
            while len(self._observed_versions) > 4096:
                self._observed_versions.pop(next(iter(self._observed_versions)))

        # Collect and pop all pending class deltas for (fid, ver)
        with self._lock:
            keys = [k for k in self._pending_commits if k[0] == fid and k[1] == ver]
            pending_list = [self._pending_commits.pop(k) for k in keys]
            # Prune stale uncommitted entries from older versions
            for old_k in [k for k in self._pending_commits if k[0] == fid and k[1] < ver]:
                self._pending_commits.pop(old_k, None)

        if kind == KIND_UPDATE:
            # The norms the running bound learns from a committed round are the RECORD's (each accepted
            # row's `n_used`: the norm the merge used, after the clip), exactly what a successor home that
            # replays this record enters (`observe_replayed_record`). The plan's own figure (norm times
            # clip scale) has other last bits for a clipped offer, so the home that committed a round and
            # the home that adopted it would hold different bounds, and no checker could know which.
            record_norms = self._accepted_norms_of_record(record)
            for item in pending_list:
                if item.get("fleet_shift_median"):
                    self.norm_tracker.apply_fleet_shift(
                        item["norm_key"], float(item["fleet_shift_median"]), round_id=ver,
                    )
                _norms_c = record_norms.get(str(item.get("cls", "")), item.get("accepted_norms"))
                if _norms_c:
                    self.norm_tracker.observe_round(item["norm_key"], _norms_c, round_id=ver)
                if item.get("dedup_digests"):
                    self.dedup.observe_round_digests(item["dedup_scope"], ver, item["dedup_digests"])
                led: RoundContributionLedger | None = item.get("ledger")
                if led is not None:
                    led.merged_digest = merged_digest
                    self.ledger.record_round(led)
                if self.policy.enforce_grant_scope:
                    for cw in item.get("consumed_work", ()):
                        if len(cw) == 4:
                            cid_id, tok, stp, gids = cw
                        else:
                            cid_id, tok, stp = cw
                            gids = ()
                        self.grants.consume_trunk_work(cid_id, fid, tokens=tok, steps=stp, grant_ids=gids)
                for sp_ident, sp_env in item.get("consumed_spans", ()):      # sealed spot_data_span: merged extents are spent
                    self._span.consume(sp_env, sp_ident, self.grants)
                if self.policy.math_validation_mode in ("redundant_assignment", "redundant_and_commit"):
                    for obs in item.get("redundant_observations", ()):
                        gid_obs, ident_obs, sk_obs = obs[0], obs[1], obs[2]
                        cited = tuple(obs[3]) if len(obs) > 3 else (str(gid_obs),)
                        with self._lock:
                            self._redundant_window_grants.setdefault(str(gid_obs), {})[str(ident_obs)] = cited
                            while len(self._redundant_window_grants) > 8192:
                                self._redundant_window_grants.pop(next(iter(self._redundant_window_grants)))
                        cmp_res = self.math_val.observe_sketch_submission(
                            grant_id=str(gid_obs),
                            identity=str(ident_obs),
                            sketch=sk_obs,
                            round_id=ver,
                        )
                        if cmp_res is not None:
                            self._inc("redundant_pairs_agreed" if cmp_res.agreed else "redundant_pairs_disputed")
                    for ident_e, gid_e, cred_e, wt_e in item.get("escrow_deposits", ()):
                        self.escrow.deposit(
                            ident_e, round_id=ver, grant_id=gid_e, credit=cred_e, weight=wt_e
                        )
                    if self._dup_tracker is not None:
                        for ob in item.get("dup_observations", ()):
                            for chk in self._dup_tracker.observe(
                                digest=ob["digest"], fragment_id=fid, cls=str(item["cls"]),
                                base_version=ob["base_version"], identity=ob["identity"], sketch=ob["sketch"],
                                grant_ids=ob["grant_ids"], ctx=ob["ctx"], round_id=ver, now_s=time.time(),
                            ):
                                self._submit_recompute(chk)
                        # Credit of an identity with a contribution in dispute or awaiting the
                        # reference stays in escrow until that clears.
                        self.escrow.settle(ver, hold=self._dup_tracker.open_identities())
                    else:
                        self.escrow.settle(ver)
                if self._probe is not None and item.get("probe_round") is not None:
                    self._probe.commit_round(item["probe_round"], merged_digest=merged_digest)
        else:
            # No-op round: if every offer was norm-rejected, advance organic regime recovery counter
            for item in pending_list:
                if item.get("all_norm_rejected_vals"):
                    self.norm_tracker.record_all_rejected(item["norm_key"], item["all_norm_rejected_vals"])

        if self.recorded is not None:
            with self._lock:
                self.recorded.ingest_record(fid, record)
        if reason != REASON_FINAL:
            from mesh.guards.recorded_ledger import accepted_row_is_empty

            skip_empty = bool(getattr(self.policy, "zero_fresh_guarded", False))
            accepted_identities_round: list[str] = []
            for c in getattr(record, "contributors", ()):
                disp = str(getattr(c, "disposition", ""))
                nid = str(getattr(c, "node_id", ""))
                oid = str(getattr(c, "offer_id", ""))
                if disp == ACCEPTED and kind == KIND_UPDATE:
                    if skip_empty and accepted_row_is_empty(c):
                        continue
                    accepted_identities_round.append(nid)
                    if self.policy.reputation_enabled:
                        self.reputation.record_acceptance(nid, round_id=ver)
                    self.young_ramp.record_accepted(nid, round_id=ver)
                elif disp.startswith("rejected:guard_"):
                    why_tag = disp.split("rejected:", 1)[1]
                    if why_tag.startswith("guard_retry_") or why_tag.startswith("guard_quarantined"):
                        continue
                    if self.policy.reputation_enabled and self._mark_offer_counted(oid):
                        self.reputation.record_rejection(nid, round_id=ver, reason=why_tag)

            if (
                kind == KIND_UPDATE
                and self.policy.loss_probe_enabled
                and self._loss_probe_stub is not None
                and accepted_identities_round
            ):
                # Preserve deterministic unique contributor order for O(log K) bisection
                uniq_ids = list(dict.fromkeys(accepted_identities_round))
                self.run_loss_probe_for_round(
                    fragment_id=fid,
                    version=ver,
                    cls="rda",
                    identities=uniq_ids,
                    loss_before=None,
                )

        if self._spot is not None:
            try:
                self._spot.on_commit(self, fid, record)
            except Exception as exc:  # noqa: BLE001 - handing work to the spot validator never disturbs a commit
                logger.warning("update_guards: spot validation hand-over of fragment %d version %d failed: %s", fid, ver, exc)
        if self._ref_queue is not None or self._spot is not None:
            self.poll_reference_results()
        if self._state_dir is not None:
            try:
                self.save_state_dir(self._state_dir)
                emitted = self.drain_signed_reputation_records()
                if emitted:
                    outbox = self._state_dir / "reputation_outbox"
                    outbox.mkdir(parents=True, exist_ok=True)
                    for idx, raw_rec in enumerate(emitted):
                        fname = outbox / f"rep_f{fid}_v{ver}_{idx}.cbor"
                        fname.write_bytes(raw_rec)
            except Exception as exc:
                logger.warning("update_guards: failed to persist guard state: %s", exc)

    @staticmethod
    def _accepted_norms_of_record(record: Any) -> dict[str, list[float]]:
        """Class -> the norms a committed UPDATE record accepted (each accepted row's `n_used`)."""
        from mesh.runtime.trunk_syncer.wire import ACCEPTED

        norms: dict[str, list[float]] = {}
        for c in getattr(record, "contributors", ()):
            if str(getattr(c, "disposition", "")) != ACCEPTED:
                continue
            for cls_name, pc in (getattr(c, "per_class", None) or {}).items():
                n_used = float((pc or {}).get("n_used", 0.0) or 0.0)
                if str(cls_name) != "router_avg" and math.isfinite(n_used) and n_used > 0.0:
                    norms.setdefault(str(cls_name), []).append(n_used)
        return norms

    def observe_replayed_record(self, fragment_id: int, record: Any) -> None:
        """Bring the guards' state up to a record ANOTHER home committed and this home replayed while
        adopting the fragment (the checkpoint it started from holds the guards' state of an earlier
        version). From the record alone: the norms the round accepted (each accepted row's `n_used` per
        class: the norm the merge used, after the clip) enter the running bound as a committed round's
        do; accepted identities advance on the new-identity ramp; guard refusals and acceptances are
        entered in the reputation ledger. A version these guards committed or observed before is skipped.

        NOT brought up, because no record holds it: the duplicate screen's content digests, a fleet-wide
        shift of the bound committed in that round, router displacement norms, consumed grant ids, the
        reference machine's ledgers."""
        from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, REASON_FINAL

        fid, ver = int(fragment_id), int(getattr(record, "version", 0))
        with self._lock:
            if self.recorded is not None:
                self.recorded.ingest_record(fid, record)     # skips what the ledger already holds of the fragment
            if (fid, ver) in self._observed_versions or ver <= int(self._observed_upto.get(fid, 0)):
                return
            self._observed_versions[(fid, ver)] = None
            self._observed_upto[fid] = ver
            while len(self._observed_versions) > 4096:
                self._observed_versions.pop(next(iter(self._observed_versions)))
        kind = str(getattr(record, "kind", ""))
        if str(getattr(record, "reason", "")) == REASON_FINAL:
            return
        from mesh.guards.recorded_ledger import accepted_row_is_empty

        skip_empty = bool(getattr(self.policy, "zero_fresh_guarded", False))
        norms = self._accepted_norms_of_record(record) if kind == KIND_UPDATE else {}
        for c in getattr(record, "contributors", ()):
            disp = str(getattr(c, "disposition", ""))
            nid = str(getattr(c, "node_id", ""))
            if disp == ACCEPTED and kind == KIND_UPDATE:
                if skip_empty and accepted_row_is_empty(c):
                    continue
                if self.policy.reputation_enabled:
                    self.reputation.record_acceptance(nid, round_id=ver)
                self.young_ramp.record_accepted(nid, round_id=ver)
            elif disp.startswith("rejected:guard_"):
                why_tag = disp.split("rejected:", 1)[1]
                if why_tag.startswith("guard_retry_") or why_tag.startswith("guard_quarantined"):
                    continue
                if self.policy.reputation_enabled and self._mark_offer_counted(str(getattr(c, "offer_id", ""))):
                    self.reputation.record_rejection(nid, round_id=ver, reason=why_tag)
        for cls_name, vals in norms.items():
            self.norm_tracker.observe_round(("trunk", fid, cls_name), vals, round_id=ver)
        self._inc("replayed_records_observed")

    def prepare_class_merge(
        self,
        cohort: Any,
        cls: str,
        cfg: Any,
        *,
        view: Any,
        version: int,
        queue: Sequence[tuple[Any, Any, float, Any, Any]],
        streaming_pkts: bool,
    ) -> GuardClassPlan:
        """Pure, bounded-memory pre-merge filter and bounded-transform pass BEFORE canonical `merge_class`.

        Streams ONE offer at a time to extract compact `(norm, 16B digest, sketch)` summaries
        (`~33 KiB` per offer instead of holding decoded tensors), applies reputation, norm,
        duplicate, direction, young-ramp, and weight-share screens deterministically from
        `(offers, policy, guard_state)`, and returns a `GuardClassPlan` WITHOUT mutating
        persistent guard state until `record_commit()` succeeds.
        """
        from mesh.runtime.backbone import csrda_wire as wire
        from mesh.runtime.trunk_syncer.merge import (
            CLS_RDA,
            PacketBindingError,
            RADIAL_RAW,
            _decode_pair,
        )

        produced = int(version)
        radial = cfg.effective_radial_target()
        fragment_id = int(cohort.fragment_id)
        numel = int(view.numel)
        dir_dim = min(numel, _SKETCH_DIM)
        dedup_dim = min(numel, _DEDUP_SKETCH_DIM)

        summaries: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []
        binding_error = ""
        cited_in_pass: dict[str, str] = {}  # grant id -> first offer of this pass citing it
        span_in_pass: dict = {}  # sealed spot_data_span: token extents of the offers taken in this pass

        # 1. One offer at a time: decode -> compact O(1)-RAM summary -> release the tensors.
        #
        # The part of that which depends on nothing but the offer's own bytes (decode, norm, element bound,
        # content digest, sketches, probe statistic) is `_summarise`; everything that reads or changes guard
        # state (grant citations, counters, the order of refusals) stays in the loop below, in the queue's
        # order.  With more than one decode worker (the home's own setting, as the merge uses it) the
        # summaries of the next few offers are computed ahead on a pool; they are consumed in order, and at
        # an offer whose frames do not bind the pass ends exactly where it ended before.
        audit_dim = min(numel, 512)
        want_audit = self.policy.math_validation_mode in ("redundant_assignment", "redundant_and_commit")
        want_scref = (int(getattr(self.policy, "small_cohort_reference_max_cohort", 0)) > 0 and self._ref_queue is not None)
        want_probe = (self._probe is not None and bool(self._probe.sampled(fragment_id, str(cls), produced))) or want_scref
        max_elem_abs = self.policy.max_elem_abs
        unit_domain = bool(view.is_unit_domain)
        packets = cohort.packets if streaming_pkts else None

        _probe_sum = lambda vals: float(vals.sum(dtype=np.float64))  # noqa: E731 - the probe's statistic, as it was written here

        def _summarise(q_entry_):
            env_, lane_, _w, fb_or_none_, db_or_flag_ = q_entry_
            try:
                if streaming_pkts:
                    fresh_bytes, debt_bytes = packets.fetch(env_.offer_id, cls)
                    if not db_or_flag_:
                        debt_bytes = b""
                else:
                    fresh_bytes, debt_bytes = fb_or_none_, db_or_flag_
                fresh, _debt = _decode_pair(
                    fresh_bytes, debt_bytes, view, cls, fragment_id, produced,
                    int(env_.node_id), str(lane_.fresh_cid), str(lane_.debt_cid),
                )
            except (PacketBindingError, wire.CsrdaWireError, ValueError) as exc:
                return {"binding_error": str(exc)}
            g_norm_ = float(lane_.g_norm)
            pos_np = fresh.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos, dtype=np.int64)
            vals = fresh.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(fresh.vals, torch.Tensor) else np.asarray(fresh.vals, dtype=np.float32)
            if unit_domain:
                vals = (vals * np.float32(g_norm_)).astype(np.float32)
            sent_ = f64_norm(vals) if vals.size else 0.0   # fixed order: decides reject and clip scale
            if not math.isfinite(sent_):
                return {"dropped": "guard_nonfinite"}
            if vals.size and float(np.max(np.abs(vals))) > max_elem_abs:
                return {"dropped": "guard_elem_abs"}
            out_ = {"sent": sent_, "digest": _sparse_content_digest(pos_np, vals) if vals.size else b"\x00" * 16}
            # The two or three sketches of an offer share one pass over its positions (the same arrays as
            # three separate calls: mesh/guards/direction.py, _sketch_sparse_offer_dims).
            if vals.size:
                from mesh.guards.direction import _sketch_sparse_offer_dims
                _sk = _sketch_sparse_offer_dims(
                    pos_np, vals, numel=numel, dims=[dedup_dim, dir_dim] + ([audit_dim] if want_audit else []))
                out_["dedup_sketch"], out_["dir_sketch"] = _sk[0], _sk[1]
                out_["audit_sketch"] = _sk[2] if want_audit else None
            else:
                out_["dedup_sketch"] = np.zeros(dedup_dim, dtype=np.float32)
                out_["dir_sketch"] = np.zeros(dir_dim, dtype=np.float32)
                out_["audit_sketch"] = None
            out_["probe_stat"] = (
                (_probe_sum(vals), f64_dot(vals, vals), int(vals.size)) if (want_probe and vals.size) else None
            )
            return out_

        from mesh.runtime import threads as _mesh_threads
        from mesh.runtime.trunk_syncer.merge import _decode_workers

        try:
            n_ahead = min(int(_decode_workers(cfg)), max(1, len(queue)))
        except Exception:  # noqa: BLE001 - a configuration without the setting: one at a time
            n_ahead = 1
        pool = _mesh_threads.ThreadPoolExecutor(max_workers=n_ahead) if n_ahead > 1 else None
        pending: list = []
        next_submit = 0

        def _next_summary(index: int):
            nonlocal next_submit
            if pool is None:
                return _summarise(queue[index])
            while next_submit < len(queue) and next_submit <= index + n_ahead:
                pending.append(pool.submit(_summarise, queue[next_submit]))
                next_submit += 1
            return pending[index].result()

        try:
          for q_index, q_entry in enumerate(queue):
            env, lane, w, fb_or_none, db_or_flag = q_entry
            pure = _next_summary(q_index)
            if "binding_error" in pure:
                binding_error = f"{env.offer_id}: {pure['binding_error']}"
                rejected_rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "binding_error": pure["binding_error"]})
                break
            g_norm = float(lane.g_norm)
            e_norm = float(lane.e_norm)
            if "dropped" in pure:
                rejected_rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "dropped": pure["dropped"]})
                continue
            sent = pure["sent"]
            digest = pure["digest"]
            d_sketch, u_sketch, a_sketch = pure["dedup_sketch"], pure["dir_sketch"], pure["audit_sketch"]

            # When grant scope is enforced, verify authoritative grant records & preserve canonical weight units
            eff_w_base = float(w)
            offer_gids = tuple(getattr(env, "grant_ids", ()) or ())
            if self.policy.enforce_grant_scope:
                gv_m = self.grants.verify_trunk_grant_ids(
                    str(env.node_id),
                    fragment_id,
                    offer_gids,
                    claimed_tokens=int(env.c_tokens),
                    claimed_steps=int(env.c_steps),
                    tokens_per_step=int(self.policy.tokens_per_step),
                    require_grant_ids=bool(self.policy.require_grant_ids),
                    cited_in_pass=cited_in_pass,
                    offer_id=str(env.offer_id),
                    # The duplicate-window check knows an offer by the one window it covers.
                    max_grants=(1 if (self._dup_tracker is not None or (self._spot is not None and self._spot.enforce)) else None),
                )
                if not gv_m.ok:
                    self._inc("grant_refused:" + str(gv_m.reason).split(":", 1)[0])
                    rejected_rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "dropped": _wire_reason(gv_m.reason)})
                    continue
                # Fix C2(d): NEVER clamp tokens^2/steps weight against raw token count!
                # If authoritative tokens/steps differ from envelope claims, scale in canonical weight units.
                if gv_m.auth_tokens > 0 and gv_m.auth_steps > 0 and int(env.c_tokens) > 0:
                    from mesh.runtime.trunk_syncer.admission import contributor_weight
                    w_claimed = contributor_weight(int(env.c_tokens), max(1, int(env.c_steps)), 1.0)
                    w_auth = contributor_weight(int(gv_m.auth_tokens), max(1, int(gv_m.auth_steps)), 1.0)
                    if w_claimed > 0.0 and w_auth < w_claimed:
                        eff_w_base = eff_w_base * (w_auth / w_claimed)
                if gv_m.completion_order > 0:
                    with self._lock:
                        self._offer_grant_meta[str(env.offer_id)] = {
                            "auth_tokens": int(gv_m.auth_tokens),
                            "auth_steps": int(gv_m.auth_steps),
                            "completion_order": int(gv_m.completion_order),
                            "grant_ids": gv_m.grant_ids,
                        }

            if self._span is not None and str(getattr(lane, "cls", "")) != "router_avg":      # sealed spot_data_span: the offer names its batches
                sp_ok, sp_why, _sp_retry = self._span.check(env, str(env.node_id), self.grants, in_pass=span_in_pass)
                if not sp_ok:
                    self._inc("span_refused:" + str(sp_why).split(":", 1)[0])
                    rejected_rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "dropped": _wire_reason(sp_why)})
                    continue
            if self._spot is not None:      # what this home is about to merge: base version and content ids
                self._spot.note_offer(fragment_id, produced, env)
            summaries.append({
                "q_entry": q_entry,
                "env": env,
                "lane": lane,
                "offer_id": env.offer_id,
                "node_id": int(env.node_id),
                "ident": str(env.node_id),
                "weight": eff_w_base,
                "sent": sent,
                "g_norm": g_norm,
                "e_norm": e_norm,
                "digest": digest,
                "dedup_sketch": d_sketch,
                "dir_sketch": u_sketch,
                "audit_sketch": a_sketch,
                "window": (self._window_of(offer_gids) if (self._dup_tracker is not None or want_scref) else None),
                "grant_ids": list(offer_gids),
                "probe_stat": pure["probe_stat"],
            })
        finally:
            if pool is not None:
                for fut in pending:
                    fut.cancel()
                pool.shutdown(wait=True)

        if binding_error:
            return GuardClassPlan(
                kept_queue=[],
                clip_scales={},
                rejected_rows=rejected_rows,
                guard_stats={"guard.enabled": 1.0, "guard.binding_error": 1.0},
                binding_error=binding_error,
            )

        self._inc("cohort_checked", len(summaries))

        # 2. Pure cohort screening on compact summaries
        nz_items = [it for it in summaries if it["sent"] > 0.0]
        zero_items = [it for it in summaries if it["sent"] <= 0.0]
        # Sealed zero_fresh_guarded: an offer whose fresh packet is all zero meets the standing and weight
        # rules below (2a, 3) like any other offer of the class. There is nothing in it for the norm,
        # duplicate and direction screens (2b to 2d), and it enters no norm history. Without the key such
        # an offer skips every rule and is handed to the fold at the weight it was admitted with.
        zero_guarded = bool(getattr(self.policy, "zero_fresh_guarded", False))
        zero_ruled = zero_items if zero_guarded else []
        rejected_oids: dict[str, str] = {}
        clip_scales: dict[str, float] = {it["offer_id"]: 1.0 for it in nz_items}
        weight_mults: dict[str, float] = {it["offer_id"]: 1.0 for it in [*nz_items, *zero_ruled]}
        rep_scales: dict[str, float] = {}

        # 2a. Reputation quarantine & throttle check
        if self.policy.reputation_enabled:
            for it in [*nz_items, *zero_ruled]:
                st_r = (self.ledger_read(fragment_id, produced, it["ident"]) if self.recorded is not None
                        else self.reputation.status(it["ident"]))
                if st_r.quarantined:
                    rejected_oids[it["offer_id"]] = _wire_reason(f"guard_quarantined_{st_r.action}")
                    self._inc("cohort_rejected_quarantine")
                else:
                    weight_mults[it["offer_id"]] *= st_r.weight_scale
                    rep_scales[it["offer_id"]] = float(st_r.weight_scale)

        # 2b. Cohort norm screen (running median + MAD + stage boundaries + fleet-shift detection + clipping)
        norm_key = ("trunk", fragment_id, cls)
        norm_map = {
            it["offer_id"]: (it["g_norm"] if (cls == CLS_RDA and radial == RADIAL_RAW) else it["sent"])
            for it in nz_items
            if it["offer_id"] not in rejected_oids
        }
        norm_verdicts = self.norm_tracker.screen_cohort(norm_key, norm_map, round_id=produced)
        fleet_shift_median = 0.0
        for oid, v in norm_verdicts.items():
            if v.details.get("fleet_shift_detected") and v.details.get("shifted_median"):
                fleet_shift_median = float(v.details["shifted_median"])
            if not v.ok:
                rejected_oids[oid] = _wire_reason(v.reason)
                self._inc("cohort_rejected_norm")
            else:
                clip_scales[oid] = float(v.norm_clip_scale)
                if v.norm_clip_scale < 1.0 - 1e-9:
                    self._inc("cohort_clipped")

        # 2c. Pure cross-identity duplicate & near-duplicate colluder screen (ordered by grant/arrival time)
        dedup_scope = f"trunk:{fragment_id}:{cls}"
        dedup_items = [it for it in nz_items if it["offer_id"] not in rejected_oids]
        if dedup_items:
            d_sketches = np.stack([it["dedup_sketch"] for it in dedup_items], axis=0)
            with self._lock:
                gtimes = {}
                for idx, it in enumerate(dedup_items):
                    oid_d = it["offer_id"]
                    gmeta = self._offer_grant_meta.get(oid_d)
                    comp_ord = int(gmeta.get("completion_order", 0)) if gmeta else 0
                    if comp_ord > 0:
                        gtimes[oid_d] = comp_ord
                    else:
                        gtimes[oid_d] = int(
                            getattr(it["env"], "grant_ts_ms", None)
                            or self._offer_arrival_ms.get(oid_d, idx)
                        )
            dedup_verdicts, dedup_stats, accepted_digests = self.dedup.screen_precomputed_round(
                dedup_scope,
                round_id=produced,
                offer_ids=[it["offer_id"] for it in dedup_items],
                identities=[it["ident"] for it in dedup_items],
                digests=[it["digest"] for it in dedup_items],
                sketches=d_sketches,
                pure=True,
                grant_times_ms=gtimes,
            )
            if self._dup_tracker is not None:
                # Two learners given the SAME block window by the data authority are expected to
                # send (nearly) the same update: that is not copying. Only the authority can make
                # two completed grants cover one window, so the exemption cannot be claimed.
                in_cohort: dict[tuple[str, int], int] = {}
                for it in dedup_items:
                    if it.get("window"):
                        k_w = (it["window"][0], int(it["env"].version))
                        in_cohort[k_w] = in_cohort.get(k_w, 0) + 1
                for it in dedup_items:
                    v_d = dedup_verdicts.get(it["offer_id"])
                    if not it.get("window") or v_d is None or (v_d.ok and float(v_d.weight_scale) >= 1.0 - 1e-9):
                        continue
                    wd = it["window"][0]
                    if in_cohort.get((wd, int(it["env"].version)), 0) > 1 or self._dup_tracker.has_partner(wd, fragment_id, cls, it["ident"]):
                        dedup_verdicts[it["offer_id"]] = GuardVerdict.allow()
                        self._inc("dedup_exempt_duplicate_assignment")
            for oid, v in dedup_verdicts.items():
                if not v.ok:
                    rejected_oids[oid] = _wire_reason(v.reason)
                    self._inc("cohort_rejected_dedup")
                else:
                    weight_mults[oid] *= float(v.weight_scale)
        else:
            dedup_stats = {"colluder_clusters": 0.0}
            accepted_digests = {}

        # 2d. Direction screen on precomputed sketches
        dir_items = [it for it in nz_items if it["offer_id"] not in rejected_oids]
        if dir_items:
            u_mat = np.stack([it["dir_sketch"] for it in dir_items], axis=0)
            dir_verdicts, dir_stats = screen_precomputed_direction(
                [it["offer_id"] for it in dir_items], u_mat, self.policy,
            )
            for oid, v in dir_verdicts.items():
                if not v.ok:
                    rejected_oids[oid] = _wire_reason(v.reason)
                    self._inc("cohort_rejected_direction")
                elif float(v.weight_scale) < 1.0 - 1e-9:
                    weight_mults[oid] *= float(v.weight_scale)
        else:
            dir_stats = {"coherence": 0.0}

        # 2e. Sealed small-cohort synchronous reference-worker screen (direction & scale vs reference update
        # for the same window, or held-out loss probe + reference scale when no window interval is present).
        sc_max = int(getattr(self.policy, "small_cohort_reference_max_cohort", 0) or 0)
        if sc_max > 0 and self._ref_queue is not None:
            sc_items = [it for it in nz_items if it["offer_id"] not in rejected_oids]
            if 1 <= len(sc_items) <= sc_max:
                from mesh.guards.loss_probe_service import SYNTHETIC_OBJECTIVE_BIAS

                radial_raw_flag = bool(cls == CLS_RDA and radial == RADIAL_RAW)
                spot_on = str(getattr(self.policy, "spot_validation", "off")) != "off"
                obj_bias = SYNTHETIC_OBJECTIVE_BIAS if self.policy.loss_probe_enabled else 0.0
                pending_rids: list[tuple[dict[str, Any], str]] = []
                for idx_sc, it in enumerate(sc_items):
                    env_sc = it["env"]
                    oid_sc = it["offer_id"]
                    rid_sc = f"scref-f{fragment_id}-{cls}-v{produced}-{idx_sc}-{oid_sc[:12]}"
                    body_sc: dict[str, Any] = {
                        "fragment_id": fragment_id,
                        "cls": str(cls),
                        "base_version": int(env_sc.version),
                        "run_epoch": int(env_sc.run_epoch),
                        "term": int(env_sc.term),
                        "base_digest": str(env_sc.base_digest),
                        "c_steps": int(env_sc.c_steps),
                        "c_tokens": int(env_sc.c_tokens),
                        "density": float(getattr(env_sc, "density", 0.0) or 0.125),
                        "numel": numel,
                        "radial_raw": radial_raw_flag,
                        "offer_norm": float(norm_map.get(oid_sc, it["sent"])),
                        "norm_floor": float(self.policy.norm_floor),
                        "offer_id": oid_sc,
                    }
                    if it.get("window") is not None:
                        body_sc["interval"] = it["window"][1]
                    if it.get("grant_ids"):
                        body_sc["grant_ids"] = list(it["grant_ids"])
                    _dspan = getattr(env_sc, "data_span", "") or ""
                    if _dspan:
                        body_sc["data_span"] = str(_dspan)
                    if int(getattr(env_sc, "density_epoch", 0) or 0) > 0:
                        body_sc["density_epoch"] = int(env_sc.density_epoch)
                    if getattr(env_sc, "nominal_tokens_per_step", 0):
                        body_sc["nominal_tokens_per_step"] = int(env_sc.nominal_tokens_per_step)
                    _ldens = {str(ln.cls): float(getattr(ln, "density", 0.0) or 0.0) for ln in (getattr(env_sc, "lanes", ()) or ()) if getattr(ln, "density", 0.0)}
                    if _ldens:
                        body_sc["lane_densities"] = _ldens
                    if it.get("probe_stat") is not None:
                        body_sc["probe_stat"] = list(it["probe_stat"])
                    if obj_bias:
                        body_sc["objective_bias"] = float(obj_bias)
                    if spot_on:
                        body_sc["spot_steps"] = int(env_sc.c_steps)
                    try:
                        sk_bytes = np.asarray(it["dir_sketch"], dtype=np.float32).tobytes()
                        self._ref_queue.submit(rid_sc, "screen_small_cohort_offer", body_sc, payload=sk_bytes)
                        pending_rids.append((it, rid_sc))
                        self._inc("small_cohort_ref_requests")
                    except Exception as exc:  # noqa: BLE001
                        self._inc("small_cohort_ref_failed")
                        logger.warning("update_guards: small-cohort ref request %s failed: %s", rid_sc, exc)

                deadline_sc = time.monotonic() + max(0.1, float(self.policy.small_cohort_reference_timeout_ms) / 1000.0)
                answers_sc: dict[str, dict[str, Any]] = {}
                remaining_sc = list(pending_rids)
                while remaining_sc:
                    still_sc: list[tuple[dict[str, Any], str]] = []
                    for it_sc, rid_sc in remaining_sc:
                        got_sc = self._ref_queue.take_result(rid_sc)
                        if got_sc is not None:
                            answers_sc[it_sc["offer_id"]] = got_sc[0]
                        else:
                            still_sc.append((it_sc, rid_sc))
                    remaining_sc = still_sc
                    if not remaining_sc:
                        break
                    left_sc = deadline_sc - time.monotonic()
                    if left_sc <= 0.0:
                        break
                    time.sleep(min(0.01, left_sc))

                min_cos_sc = float(self.policy.small_cohort_reference_min_cosine)
                max_reg_sc = float(self.policy.loss_probe_max_regression)
                for it_sc, _rid_sc in pending_rids:
                    oid_sc = it_sc["offer_id"]
                    ans_sc = answers_sc.get(oid_sc)
                    if not isinstance(ans_sc, Mapping) or not ans_sc.get("ok"):
                        self._inc("small_cohort_ref_failed")
                        continue
                    self._inc("small_cohort_ref_checked")
                    mode_sc = str(ans_sc.get("mode", ""))
                    if mode_sc == "same_window":
                        cos_sc = float(ans_sc.get("cosine", 0.0))
                        if not math.isfinite(cos_sc) or cos_sc < min_cos_sc:
                            rejected_oids[oid_sc] = "guard_layer4_small_cohort_direction"
                            self._inc("small_cohort_ref_rejected_direction")
                            continue
                    elif mode_sc == "loss_probe":
                        gain_sc = float(ans_sc.get("probe_gain", 0.0))
                        if not math.isfinite(gain_sc) or gain_sc < -max_reg_sc:
                            rejected_oids[oid_sc] = "guard_loss_probe_small_cohort_direction"
                            self._inc("small_cohort_ref_rejected_direction")
                            continue
                    ref_n_sc = float(ans_sc.get("ref_norm", 0.0))
                    if math.isfinite(ref_n_sc) and ref_n_sc > 0.0:
                        offer_n_sc = float(norm_map.get(oid_sc, it_sc["sent"]))
                        ref_med_sc = max(ref_n_sc, float(self.policy.norm_floor))
                        reject_b_sc = float(self.policy.norm_hard_mult) * ref_med_sc
                        clip_b_sc = float(self.policy.norm_clip_mult) * ref_med_sc
                        if offer_n_sc > reject_b_sc:
                            rejected_oids[oid_sc] = "guard_layer4_small_cohort_scale"
                            self._inc("small_cohort_ref_rejected_scale")
                            continue
                        if offer_n_sc > clip_b_sc and offer_n_sc > 0.0:
                            r_clip_sc = clip_b_sc / offer_n_sc
                            if r_clip_sc < clip_scales.get(oid_sc, 1.0):
                                clip_scales[oid_sc] = r_clip_sc
                                self._inc("small_cohort_ref_clipped")

        survivors: list[dict[str, Any]] = []
        for it in nz_items:
            oid = it["offer_id"]
            if oid in rejected_oids:
                rejected_rows.append({"offer_id": oid, "node_id": it["node_id"], "dropped": rejected_oids[oid]})
            else:
                survivors.append(it)
        zero_kept: list[dict[str, Any]] = []
        for it in zero_ruled:
            oid = it["offer_id"]
            if oid in rejected_oids:
                rejected_rows.append({"offer_id": oid, "node_id": it["node_id"], "dropped": rejected_oids[oid]})
            else:
                zero_kept.append(it)
        # the offers the weight rule runs over, in the cohort's own order (zero_fresh_guarded: the kept
        # all-zero offers among them; without the key exactly `survivors`)
        if zero_kept:
            _in_rule = {it["offer_id"] for it in survivors} | {it["offer_id"] for it in zero_kept}
            ruled = [it for it in summaries if it["offer_id"] in _in_rule]
        else:
            ruled = survivors

        # 3. Layer 5 young-identity ramp + young-cohort cap + per-identity weight-share cap
        # One read of each identity's position: the weight, the young set and the record all use it.
        if self.recorded is not None:
            ramp_rounds = {it["offer_id"]: int(self.ledger_read(fragment_id, produced, it["ident"]).ramp_rounds) for it in ruled}
        else:
            ramp_rounds = {it["offer_id"]: int(self.young_ramp.accepted_rounds(it["ident"])) for it in ruled}
        raw_weights = {
            it["offer_id"]: it["weight"] * weight_mults[it["offer_id"]] * self.young_ramp.scale_at(ramp_rounds[it["offer_id"]])
            for it in ruled
        }
        young_oids = {it["offer_id"] for it in ruled if self.young_ramp.young_at(ramp_rounds[it["offer_id"]])}
        young_capped = cap_young_cohort_weight_share(
            raw_weights,
            young_keys=young_oids,
            max_young_share=self.policy.young_cohort_max_share,
        )
        if self.attestation is not None:
            # sealed attestation: each class held to its sealed share of this cohort (the same cohort cap)
            young_capped = self.attestation.cap(young_capped, {it["offer_id"]: it["ident"] for it in survivors},
                                                where={"fragment": int(fragment_id), "version": int(produced), "cls": str(cls)})
        capped_weights = cap_cohort_weight_shares(young_capped, max_share=self.policy.max_weight_share)

        # 4. Build transformed `kept_queue` for canonical `merge_class`
        kept_queue: list[tuple[Any, Any, float, Any, Any]] = []
        effective_weights: dict[str, float] = {}
        lane_overrides: dict[str, Any] = {}
        accepted_norms: list[float] = []
        ledger_entries: list[LedgerEntry] = []

        zero_folded: list[dict[str, Any]] = []
        # (`ruled` is `survivors` unless the sealed key zero_fresh_guarded put kept all-zero offers among
        # them: those stay at their place in the cohort's order, so the fold adds every debt lane in the
        # order a replay and the checkers add them in)
        for it in ruled:
            oid = it["offer_id"]
            w_eff = float(capped_weights.get(oid, 0.0))
            if w_eff <= 0.0:
                rejected_rows.append({"offer_id": oid, "node_id": it["node_id"], "dropped": "guard_zero_weight"})
                continue
            env, lane, _old_w, fb_or_none, db_or_flag = it["q_entry"]
            if it["sent"] <= 0.0:
                # zero_fresh_guarded: at the weight the rule gives it, its lanes as sent (nothing was clipped)
                kept_queue.append((env, lane, w_eff, fb_or_none, db_or_flag))
                effective_weights[oid] = w_eff
                zero_folded.append(it)
                continue
            c_scale = float(clip_scales[oid])
            eff_g = float(lane.g_norm) * c_scale if view.is_unit_domain else float(lane.g_norm)
            eff_e = min(float(lane.e_norm), eff_g * self.policy.max_e_norm_ratio) if eff_g > 0.0 else float(lane.e_norm)
            new_lane = dc_replace(lane, g_norm=eff_g, e_norm=eff_e) if (eff_g != float(lane.g_norm) or eff_e != float(lane.e_norm)) else lane
            kept_queue.append((env, new_lane, w_eff, fb_or_none, db_or_flag))
            effective_weights[oid] = w_eff
            lane_overrides[oid] = new_lane

            raw_n = it["g_norm"] if (cls == CLS_RDA and radial == RADIAL_RAW) else it["sent"]
            eff_n = raw_n * c_scale
            if math.isfinite(cfg.rms_clip):
                eff_n = min(eff_n, float(cfg.rms_clip) * math.sqrt(max(1, view.class_numel)))
            accepted_norms.append(eff_n)
            ledger_entries.append(
                LedgerEntry(
                    identity=it["ident"],
                    offer_id=oid,
                    weight=w_eff,
                    clip_scale=c_scale,
                    fresh_cid=str(lane.fresh_cid),
                    debt_cid=str(lane.debt_cid),
                    nbytes=int(lane.fresh_bytes) + int(lane.debt_bytes),
                )
            )

        # Preserve zero-packet offers (canonical merge_class drops fresh & folds debt)
        if not zero_guarded:
            # (after every other offer in the fold's order, whatever their place in the cohort; with the
            # key they keep their place: an unpublished measurement)
            for it in zero_items:
                env, lane, w_orig, fb_or_none, db_or_flag = it["q_entry"]
                kept_queue.append((env, lane, float(w_orig), fb_or_none, db_or_flag))
            zero_folded = zero_items

        # Store pending commit delta (applied ONLY when record_commit() commits KIND_UPDATE)
        surv_set = {it["offer_id"] for it in survivors if capped_weights.get(it["offer_id"], 0.0) > 0.0}
        surv_digests = {it["digest"]: it["ident"] for it in survivors if it["offer_id"] in surv_set}
        pending_ledger = RoundContributionLedger(
            fragment_id=fragment_id,
            version=produced,
            cls=cls,
            base_digest=str(survivors[0]["env"].base_digest) if survivors else "",
            merged_digest="",
            entries=ledger_entries,
        )
        all_norm_rej_vals = (
            list(norm_map.values())
            if (norm_map and all(not v.ok for v in norm_verdicts.values()))
            else []
        )
        redundant_obs: list[tuple[str, str, np.ndarray, tuple[str, ...]]] = []
        escrow_deps: list[tuple[str, str, float, float]] = []
        if self.policy.math_validation_mode in ("redundant_assignment", "redundant_and_commit"):
            for it in survivors:
                if it["offer_id"] not in surv_set:
                    continue
                gids = list(getattr(it["env"], "grant_ids", ()) or ())
                legacy_gid = getattr(it["env"], "grant_id", None)
                if legacy_gid and str(legacy_gid) not in gids:
                    gids.append(str(legacy_gid))
                if it.get("audit_sketch") is not None:
                    # Two learners are compared when the grants they cite cover the same ordered
                    # block intervals on this fragment, class and version. A grant id belongs to
                    # one learner, so the id itself can pair nothing once grant scope is on.
                    wkey = self._redundant_window_key(gids, fragment_id, cls, produced)
                    if wkey:
                        redundant_obs.append((wkey, str(it["ident"]), it["audit_sketch"], tuple(gids)))
                    elif not self.policy.enforce_grant_scope:
                        for g_one in gids:
                            redundant_obs.append((str(g_one), str(it["ident"]), it["audit_sketch"], (str(g_one),)))
                esc_gid = str(gids[0]) if gids else str(it["offer_id"])
                escrow_deps.append((
                    str(it["ident"]),
                    esc_gid,
                    float(int(it["env"].c_tokens)),
                    float(capped_weights.get(it["offer_id"], 0.0)),
                ))
        dup_obs: list[dict[str, Any]] = []
        if self._dup_tracker is not None:
            self._ref_views[(fragment_id, str(cls))] = view
            # An all-zero update is kept by the merge (it carries no values but may fold debt): it is
            # a contribution like any other and is compared as the zero vector, or a free rider
            # sending nothing would never be checked.
            zero_sketch = np.zeros(min(numel, 512), dtype=np.float32)
            for it in [*survivors, *zero_folded]:
                if not it.get("window") or (it["sent"] > 0.0 and (it["offer_id"] not in surv_set or it.get("audit_sketch") is None)):
                    continue
                env_o = it["env"]
                dup_obs.append({
                    "digest": it["window"][0], "base_version": int(env_o.version), "identity": str(it["ident"]),
                    "sketch": (it["audit_sketch"] if it.get("audit_sketch") is not None else zero_sketch),
                    "grant_ids": tuple(getattr(env_o, "grant_ids", ()) or ()),
                    "ctx": {
                        "interval": it["window"][1], "base_digest": str(env_o.base_digest), "density": float(getattr(env_o, "density", 0.0) or 0.0),
                        "c_tokens": int(env_o.c_tokens), "c_steps": int(env_o.c_steps), "run_epoch": int(env_o.run_epoch),
                        "term": int(env_o.term), "debt_bytes": int(getattr(it["lane"], "debt_bytes", 0) or 0),
                    },
                })
        probe_obs = None
        if self._probe is not None:
            probe_obs = self._probe.capture_round(
                fragment_id=fragment_id, cls=str(cls), version=produced, view=view, survivors=[
                    it for it in survivors if it["offer_id"] in surv_set
                ], weights=capped_weights, clip_scales=clip_scales, cohort=cohort, streaming_pkts=streaming_pkts,
            )
        with self._lock:
            self._pending_commits[(fragment_id, produced, cls)] = {
                "dup_observations": dup_obs,
                "probe_round": probe_obs,
                "cls": str(cls),
                "norm_key": norm_key,
                "accepted_norms": accepted_norms,
                "fleet_shift_median": fleet_shift_median,
                "all_norm_rejected_vals": all_norm_rej_vals,
                "dedup_scope": dedup_scope,
                "dedup_digests": surv_digests,
                "ledger": pending_ledger,
                "redundant_observations": redundant_obs,
                "escrow_deposits": escrow_deps,
                "consumed_work": [
                    (
                        it["ident"],
                        int(it["env"].c_tokens),
                        int(it["env"].c_steps),
                        tuple(getattr(it["env"], "grant_ids", ()) or ()),
                    )
                    for it in survivors
                    if it["offer_id"] in surv_set
                ],
                "consumed_spans": ([(it["ident"], it["env"]) for it in survivors if it["offer_id"] in surv_set]
                                   if self._span is not None else []),
            }

        # Sealed debt-lane cap: every offer the merge will fold (the survivors, and an all-zero packet, whose
        # debt still folds) that carries a debt lane and whose sender is not of a hardware class. The class
        # is the one the class ceilings read (`ClassCeilings.class_of`): software, none, an identity nobody
        # linked, a record that cannot be verified now, a revoked release. An engine that holds no class
        # directory knows no hardware contributor: every debt lane is capped.
        debt_ppm: dict[str, int] = {}
        debt_stats: dict[str, float] = {}
        cap_ppm = int(getattr(self.policy, "debt_weight_unattested_ppm", 1_000_000))
        if cap_ppm < 1_000_000:
            from mesh.control.attestation import ATTESTED_CLASSES
            from mesh.control.update_guards import DEBT_CAP_STAT_PREFIX
            for env_k, _lane_k, _w_k, _fb_k, db_or_flag_k in kept_queue:
                if not db_or_flag_k:
                    continue
                cls_k = self.attestation.class_of(str(env_k.node_id))[0] if self.attestation is not None else ""
                if cls_k in ATTESTED_CLASSES:
                    continue
                debt_ppm[str(env_k.offer_id)] = cap_ppm
                debt_stats[f"{DEBT_CAP_STAT_PREFIX}{int(env_k.node_id)}"] = float(cap_ppm)
            if debt_ppm:
                self._inc("cohort_debt_lane_capped", len(debt_ppm))

        guard_stats = {
            "guard.enabled": 1.0,
            "guard.surviving": float(len(accepted_norms)),
            "guard.rejected": float(len(rejected_oids)),
            "guard.clipped": float(sum(1 for oid in surv_set if clip_scales.get(oid, 1.0) < 1.0 - 1e-9)),
            "guard.coherence": float(dir_stats.get("coherence", 0.0)),
            "guard.colluder_clusters": float(dedup_stats.get("colluder_clusters", 0.0)),
            # this round's rows carry the ramp positions and reputation factors the weights were made with
            "guard.pins": 1.0,
            **debt_stats,
        }
        # The canonical merge applies a clip scale only to a view whose values are not unit-domain
        # (in a unit-domain view the clip is carried by the lane's g_norm in `kept_queue`), and only
        # when the scale is below 1.0. Hand it exactly those: an entry of 1.0 for every offer made
        # the merge skip the native kernel in every guarded run.
        plan_clip_scales = (
            {}
            if view.is_unit_domain
            else {oid: float(sc) for oid, sc in clip_scales.items() if oid in surv_set and float(sc) < 1.0 - 1e-9}
        )
        return GuardClassPlan(
            kept_queue=kept_queue,
            clip_scales=plan_clip_scales,
            rejected_rows=rejected_rows,
            guard_stats=guard_stats,
            binding_error="",
            effective_weights=effective_weights,
            lane_overrides=lane_overrides,
            ramp_rounds={oid: n for oid, n in ramp_rounds.items() if oid in effective_weights},
            rep_scales={oid: sc for oid, sc in rep_scales.items() if oid in effective_weights},
            debt_ppm=debt_ppm,
            zero_ruled=(tuple(it["offer_id"] for it in zero_folded) if zero_guarded else ()),
        )

    def publish_router_mean(self, pub: torch.Tensor, cohort: Any, views: Mapping[str, Any], version: int) -> Any:
        """Guarded robust aggregation for dense `router_avg` snapshots."""
        from mesh.runtime.trunk_syncer import router_avg
        from mesh.runtime.trunk_syncer.publish import Publication, publication_digest

        self._inc("router_rounds_guarded")
        view = views[router_avg.FAMILY]
        pub_f32 = pub.detach().cpu().float().reshape(-1).numpy()

        snaps: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
        for env in sorted(cohort.envelopes, key=lambda e: e.node_id):
            fresh, debt = cohort.packets[(env.offer_id, router_avg.FAMILY)]
            if debt:
                continue
            val = router_avg.validate_packet(env, fresh, view).float().numpy()
            disp = val - pub_f32
            snaps[env.offer_id] = (str(env.node_id), val, disp)

        if not snaps:
            return router_avg.publish_mean(pub, cohort, views, version)

        # Screen displacements for norm outliers, duplicates, and direction (soft signal by default)
        norm_key = ("trunk", int(cohort.fragment_id), "router_avg")
        norms = {oid: f64_norm(disp) for oid, (_, _, disp) in snaps.items()}   # fixed order: decides keep and clip
        nv = self.norm_tracker.screen_cohort(norm_key, norms, round_id=int(version))
        router_shift_med = 0.0
        for _oid_r, _vr in nv.items():
            if _vr.details.get("fleet_shift_detected") and _vr.details.get("shifted_median"):
                router_shift_med = float(_vr.details["shifted_median"])
        kept = [oid for oid, v in nv.items() if v.ok]
        dropped_map: dict[str, str] = {
            oid: _wire_reason(v.reason) for oid, v in nv.items() if not v.ok
        }
        clip_scales = {oid: float(nv[oid].norm_clip_scale) for oid in kept}
        w_scales = {oid: 1.0 for oid in kept}

        if len(kept) >= self.policy.direction_min_cohort:
            dv, _ = screen_dense_cohort_direction(
                {oid: snaps[oid][2] for oid in kept}, policy=self.policy
            )
            kept_after_dir = []
            for oid in kept:
                if dv[oid].ok:
                    w_scales[oid] *= float(dv[oid].weight_scale)
                    kept_after_dir.append(oid)
                else:
                    dropped_map[oid] = _wire_reason(dv[oid].reason)
            kept = kept_after_dir

        with self._lock:
            self._last_router_drops[(int(cohort.fragment_id), int(version))] = dropped_map

        if not kept:
            # C4 fail-closed: NEVER accept attackers when all offers fail screening!
            with self._lock:
                self._pending_commits[(int(cohort.fragment_id), int(version), "router_avg")] = {
                    "norm_key": norm_key,
                    "all_norm_rejected_vals": list(norms.values()),
                }
            value = pub.to(dtype=router_avg.wire_dtype(view.keys), device=pub.device)
            blob = router_avg.encode(
                value,
                fragment_id=cohort.fragment_id,
                version=version,
                keys=list(view.keys),
                publication=True,
            )
            return Publication(
                blob,
                value,
                publication_digest(value, views),
                stats={
                    "router_avg.snapshots": 0.0,
                    "router_avg.guard_rejected": float(len(snaps)),
                    "router_avg.guard_noop": 1.0,
                },
            )

        with self._lock:
            self._pending_commits[(int(cohort.fragment_id), int(version), "router_avg")] = {
                "norm_key": norm_key,
                "fleet_shift_median": router_shift_med,
                "accepted_norms": [norms[oid] * clip_scales[oid] for oid in kept],
            }
        # Aggregate clipped/soft-weighted displacements robustly, then add back to pub_f32
        disp_mat = np.stack([snaps[oid][2] * np.float32(clip_scales[oid]) for oid in kept], axis=0)
        weights_arr = np.asarray([w_scales[oid] for oid in kept], dtype=np.float64)
        rob_disp, meta = aggregate_dense_robust(
            disp_mat,
            weights=weights_arr,
            mode=self.policy.aggregation_mode,
            trim_fraction=self.policy.trim_fraction,
            robust_min_cohort=self.policy.robust_min_cohort,
            norm_clip_mult=self.policy.norm_clip_mult,
            norm_floor=self.policy.norm_floor,
        )
        value = torch.from_numpy(pub_f32 + rob_disp).to(dtype=router_avg.wire_dtype(view.keys), device=pub.device)
        blob = router_avg.encode(
            value,
            fragment_id=cohort.fragment_id,
            version=version,
            keys=list(view.keys),
            publication=True,
        )
        publication = Publication(
            blob,
            value,
            publication_digest(value, views),
            stats={
                "router_avg.snapshots": float(len(kept)),
                "router_avg.guard_rejected": float(len(snaps) - len(kept)),
            },
        )
        # For the record: each kept snapshot's clip scale and the weight its clipped displacement entered
        # the mean with. A replay has no guards; with these two numbers per accepted snapshot it rebuilds
        # this value (router_avg.publish_pinned_mean). The modes that are not a weighted sum give none.
        eff = meta.get("effective_weights")
        if eff is not None and len(eff) == len(kept):
            publication.guard_router_pins = {
                str(oid): (float(clip_scales[oid]), float(eff[i])) for i, oid in enumerate(kept)
            }
        return publication


class ExpertUpdateGuard:
    """End-to-end guard engine wired into `FederatedReLoRAAsyncController`, `Bridge`, and `Coordinator`."""

    def __init__(
        self,
        policy: UpdateGuardsPolicy,
        *,
        grant_registry: GrantScopeRegistry | None = None,
        state_dir: str | None = None,
    ) -> None:
        self.policy = policy
        self.attestation: Any = None
        self.grants = grant_registry or GrantScopeRegistry()
        self.rate_limiter = IntakeRateLimiter()
        self.norm_tracker = RobustNormTracker(policy)
        self.dedup = DuplicateDetector(policy)
        self.reputation = GuardReputationTracker(policy)
        self._participant_pubkeys: dict[str, bytes] = {}
        # Bounded seen evidence digests/nonces per identity (stops replayed genuine evidence from framing author!)
        self._seen_evidence_ids: dict[tuple[str, str], None] = {}
        self._state_dir: Path | None = Path(state_dir) if state_dir else None
        self._lock = threading.RLock()
        self.metrics: dict[str, int] = {
            "expert_intake_checked": 0,
            "expert_intake_rejected": 0,
            "expert_intake_replays_dropped": 0,
            "expert_fold_screened": 0,
            "expert_fold_rejected": 0,
            "expert_fold_clipped": 0,
        }
        if self._state_dir is not None:
            self.load_state_dir(self._state_dir)

    @classmethod
    def from_run_object(
        cls,
        run_object: Mapping[str, Any] | None,
        *,
        grant_registry: GrantScopeRegistry | None = None,
        state_dir: str | None = None,
    ) -> "ExpertUpdateGuard | None":
        pol = UpdateGuardsPolicy.from_run_object(run_object)
        if pol is None:
            return None
        obj = cls(pol, grant_registry=grant_registry, state_dir=state_dir)
        obj.attestation = _attestation_ceilings(run_object, "expert")   # None unless the run seals attestation
        return obj

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.metrics[key] = self.metrics.get(key, 0) + int(delta)

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "v": 1,
                "norm_tracker": self.norm_tracker.to_state_dict(),
                "reputation": self.reputation.to_state_dict(),
                "dedup": self.dedup.to_state_dict(),
                "grants": self.grants.to_state_dict(),
                "seen_evidence_ids": [[k[0], k[1]] for k in list(self._seen_evidence_ids.keys())[-8192:]],
            }

    def import_state(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        with self._lock:
            self.norm_tracker.load_state_dict(data.get("norm_tracker"), merge=merge)
            self.reputation.load_state_dict(data.get("reputation"), merge=merge)
            self.dedup.load_state_dict(data.get("dedup"), merge=merge)
            self.grants.load_state_dict(data.get("grants"), merge=merge)
            if not merge:
                self._seen_evidence_ids.clear()
            for pair in data.get("seen_evidence_ids") or ():
                if len(pair) == 2:
                    self._seen_evidence_ids[(str(pair[0]), str(pair[1]))] = None

    def save_state_dir(self, state_dir: str | os.PathLike | None = None) -> Path | None:
        target_dir = Path(state_dir) if state_dir is not None else self._state_dir
        if target_dir is None:
            return None
        path = target_dir / "expert_guard_state.json"
        _atomic_write_json(path, self.export_state())
        return path

    def load_state_dir(self, state_dir: str | os.PathLike | None = None, *, merge: bool = False) -> bool:
        target_dir = Path(state_dir) if state_dir is not None else self._state_dir
        if target_dir is None:
            return False
        path = target_dir / "expert_guard_state.json"
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("update_guards: failed to load expert state %s: %s", path, exc)
            return False
        self.import_state(data, merge=merge)
        return True

    def attach_grant_store(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        tokens_per_step: int | None = None,
    ) -> int:
        tps = int(tokens_per_step) if tokens_per_step is not None else int(self.policy.tokens_per_step)
        self.grants.attach_control_store(store, run_object, tokens_per_step=tps)
        return self.grants.refresh_from_attached_store(min_interval_s=0.0)

    def register_participant_pubkey(self, identity: str, pubkey: bytes) -> None:
        with self._lock:
            self._participant_pubkeys[str(identity)] = bytes(pubkey)

    def revoke_participant_pubkey(self, identity: str) -> None:
        with self._lock:
            self._participant_pubkeys.pop(str(identity), None)

    def check_intake(
        self,
        artifact: Any,
        *,
        current_version: int | None = None,
        authenticated_identity: str | None = None,
    ) -> GuardVerdict:
        from mesh.guards.intake import _expert_evidence_preimage

        self._inc("expert_intake_checked")
        man = artifact.manifest
        ident = str(man.composer_id)
        # Drop exact replays BEFORE any per-identity rate-limiter or reputation counter!
        # Replaying a victim's genuine signed evidence MUST NOT strike or quarantine the victim.
        try:
            row_decoded = artifact.decode_factor_row()
            row_bytes = row_decoded.detach().cpu().numpy().tobytes()
            nonce = getattr(man, "evidence_nonce", None)
            if nonce is not None:
                ev_key = (ident, f"nonce:{nonce}")
            else:
                ev_key = (ident, hashlib.sha256(_expert_evidence_preimage(man, row_bytes=row_bytes)).hexdigest())
            with self._lock:
                if ev_key in self._seen_evidence_ids:
                    self.metrics["expert_intake_replays_dropped"] = (
                        self.metrics.get("expert_intake_replays_dropped", 0) + 1
                    )
                    return GuardVerdict.reject(
                        "guard_duplicate_replay",
                        details={"replayed": True, "no_strike": True},
                    )
        except Exception:
            row_decoded = None
            ev_key = None

        with self._lock:
            pubkeys = dict(self._participant_pubkeys)
        if not self.policy.require_signed_expert_evidence and self.policy.reputation_enabled:
            rep = self.reputation.status(ident)
            if rep.quarantined:
                self._inc("expert_intake_rejected")
                return GuardVerdict.reject(f"guard_quarantined:{rep.action}")
        v = check_expert_evidence_intake(
            artifact,
            self.policy,
            current_version=current_version,
            grant_registry=self.grants,
            rate_limiter=self.rate_limiter,
            identity=ident,
            decoded_row=row_decoded,
            participant_pubkeys=pubkeys,
            authenticated_identity=authenticated_identity,
        )
        if not v.ok:
            self._inc("expert_intake_rejected")
            # CRITICAL anti-framing & fail-closed retryable: NEVER strike on unauthenticated, replay, or retryable!
            if (
                self.policy.reputation_enabled
                and not bool(v.details.get("unauthenticated"))
                and not bool(v.details.get("retryable"))
                and not bool(v.details.get("no_strike"))
                and not str(v.reason).startswith("guard_retry_")
                and not str(v.reason).startswith("guard_quarantined")
            ):
                self.reputation.record_rejection(ident, round_id=int(man.base_version), reason=v.reason)
            return v
        if self.policy.require_signed_expert_evidence and self.policy.reputation_enabled:
            rep = self.reputation.status(ident)
            if rep.quarantined:
                self._inc("expert_intake_rejected")
                return GuardVerdict.reject(f"guard_quarantined:{rep.action}")
        # Remember accepted evidence content id / nonce so later replays are silently dropped without striking
        if ev_key is not None:
            with self._lock:
                self._seen_evidence_ids[ev_key] = None
                while len(self._seen_evidence_ids) > 16384:
                    self._seen_evidence_ids.pop(next(iter(self._seen_evidence_ids)))
        return v

    def filter_decoded_rows(
        self,
        key: Any,
        client_rows_by_composer: Mapping[int, torch.Tensor],
        by_composer: Mapping[int, Any],
        masked_nonfinite: set[int],
    ) -> list[tuple[int, str]]:
        """Screen decoded factor rows right after batched `finite_flags` in `commit_evidence_cohort`."""
        dropped: list[tuple[int, str]] = []
        with self._lock:
            pubkeys = dict(self._participant_pubkeys)
        for cid, row in client_rows_by_composer.items():
            if int(cid) in masked_nonfinite:
                continue
            art = by_composer.get(cid)
            if art is not None:
                v = check_expert_evidence_intake(
                    art,
                    self.policy,
                    decoded_row=row,
                    grant_registry=self.grants,
                    identity=str(cid),
                    participant_pubkeys=pubkeys,
                )
                if not v.ok:
                    masked_nonfinite.add(int(cid))
                    dropped.append((int(cid), v.reason))
                    self._inc("expert_fold_rejected")
                    if self.policy.reputation_enabled and not bool(v.details.get("unauthenticated")):
                        self.reputation.record_rejection(str(cid), round_id=int(art.manifest.base_version), reason=v.reason)
        return dropped

    def screen_and_adjust_expert_matrices(
        self,
        *,
        item_key: tuple[int, int],
        dense_ids: torch.Tensor,
        client_matrices: list[torch.Tensor] | None,
        merge_weights: torch.Tensor,
        factor_parts: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        anchor_parts: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        runtime: Any = None,
        round_id: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, tuple[torch.Tensor, ...] | None, dict[str, float]]:
        """Screen expanded expert delta matrices `(N, out, in)` inside `_aggregate_owner_deltas`.

        Works identically for BOTH unchunked (`client_matrices is not None`) and
        chunked (`client_matrices is None`, expanding `factor_parts`/`anchor_parts`)
        owner fold paths!
        """
        n = int(dense_ids.numel())
        if n == 0:
            return merge_weights, client_matrices, None, {}

        # If chunked path (`client_matrices is None`), materialize per-client projection deltas
        mats = client_matrices
        if mats is None:
            if factor_parts is None or runtime is None:
                return merge_weights, client_matrices, None, {}
            scale = float(runtime.config.scale)
            n_proj = len(factor_parts) // 2
            mats = []
            for p_idx in range(n_proj):
                a_t = factor_parts[2 * p_idx]
                b_t = factor_parts[2 * p_idx + 1]
                # As the owner's fold makes the product (expert_owner_host_merge._product): one BLAS call, or
                # under the sealed fixed-order fold arithmetic (the owner host marks the runtime it hands
                # over) the rank-ordered sum, which is the same bytes on every host
                # (an unpublished measurement, cost.txt).
                fixed_order = int(getattr(runtime, "sealed_fold_arithmetic", 0) or 0) >= 1
                if fixed_order:
                    from mesh.runtime.expert_owner_host_merge import rank_ordered_product
                    prod = rank_ordered_product(b_t, a_t)
                else:
                    prod = torch.bmm(b_t.float(), a_t.float())
                if anchor_parts is not None and (2 * p_idx + 1) < len(anchor_parts):
                    a0 = anchor_parts[2 * p_idx]
                    b0 = anchor_parts[2 * p_idx + 1]
                    if a0 is not None and b0 is not None:
                        if fixed_order:
                            prod = prod - rank_ordered_product(b0, a0)
                        else:
                            prod = prod - torch.bmm(b0.float(), a0.float())
                mats.append(prod * scale)

        self._inc("expert_fold_screened", n)
        cids = [str(int(x)) for x in dense_ids.detach().cpu().tolist()]
        device = merge_weights.device
        dtype = merge_weights.dtype
        dense_w = merge_weights.index_select(0, dense_ids)

        # Flatten per-client deltas across all projections into CPU numpy float32 for O(size) checks
        flat_list: list[np.ndarray] = []
        norms_map: dict[str, float] = {}
        rejected: dict[str, str] = {}
        for i, cid in enumerate(cids):
            parts = [m[i].detach().cpu().float().reshape(-1).numpy() for m in mats]
            flat = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if not np.all(np.isfinite(flat)):
                rejected[cid] = "guard_nonfinite:expert_delta_matrix"
                flat_list.append(np.zeros_like(flat))
                norms_map[cid] = float("inf")
            else:
                flat_list.append(flat)
                norms_map[cid] = f64_norm(flat)

        # 1. Running median+MAD norm screen (with stage boundaries + fleet-shift detection)
        norm_key = ("expert", int(item_key[0]), int(item_key[1]))
        nv = self.norm_tracker.screen_cohort(
            norm_key,
            {cid: norms_map[cid] for cid in cids if cid not in rejected},
            round_id=int(round_id),
        )
        clip_scales: dict[str, float] = {cid: 1.0 for cid in cids}
        fleet_shift_med = 0.0
        for cid, v in nv.items():
            if v.details.get("fleet_shift_detected") and v.details.get("shifted_median"):
                fleet_shift_med = float(v.details["shifted_median"])
            if not v.ok:
                rejected[cid] = v.reason
            else:
                clip_scales[cid] = float(v.norm_clip_scale)

        # 2. Near-duplicate colluder screen
        dedup_in = {
            cid: (cid, flat_list[i])
            for i, cid in enumerate(cids)
            if cid not in rejected
        }
        dv_dedup, _ = self.dedup.screen_dense_round(
            f"expert:{item_key[0]}:{item_key[1]}", round_id=int(round_id), offers=dedup_in
        )
        w_mults: dict[str, float] = {cid: 1.0 for cid in cids}
        for cid, v in dv_dedup.items():
            if not v.ok:
                rejected[cid] = v.reason
            else:
                w_mults[cid] *= float(v.weight_scale)

        # 3. Direction screen (geometric median cosine & sign agreement; HONOUR soft weight_scale!)
        dir_in = {
            cid: flat_list[i]
            for i, cid in enumerate(cids)
            if cid not in rejected
        }
        dv_dir, dir_stats = screen_dense_cohort_direction(dir_in, policy=self.policy)
        for cid, v in dv_dir.items():
            if not v.ok:
                rejected[cid] = v.reason
            else:
                w_mults[cid] *= float(v.weight_scale)

        # 4. Update reputation & norm history
        surv_indices = [i for i, cid in enumerate(cids) if cid not in rejected]
        self._inc("expert_fold_rejected", len(rejected))
        if self.policy.reputation_enabled:
            for cid, why in rejected.items():
                self.reputation.record_rejection(cid, round_id=int(round_id), reason=why)
            for i in surv_indices:
                cid = cids[i]
                st_r = self.reputation.status(cid)
                w_mults[cid] *= float(st_r.weight_scale)
                self.reputation.record_acceptance(cid, round_id=int(round_id))
        if fleet_shift_med > 0.0:
            self.norm_tracker.apply_fleet_shift(norm_key, fleet_shift_med, round_id=int(round_id))
        if surv_indices:
            self.norm_tracker.observe_round(
                norm_key,
                [norms_map[cids[i]] * clip_scales[cids[i]] for i in surv_indices],
                round_id=int(round_id),
            )

        # 5. Apply weight-share cap FIRST on raw claimed weights, THEN multiply by soft
        #    direction/dedup/reputation multipliers so inflated assignment_count (e.g. 4096 vs 16)
        #    can NEVER absorb the 0.20 soft direction penalty!
        raw_w_list = dense_w.detach().cpu().float().tolist()
        raw_surv_w = {cids[i]: max(0.0, float(raw_w_list[i])) for i in surv_indices}
        if self.attestation is not None:
            # sealed attestation: each class held to its sealed share of this fold's cohort; by NUMBER of
            # contributors when the aggregation ignores weights (trimmed mean, median)
            raw_surv_w = self.attestation.cap(
                raw_surv_w, {c: c for c in raw_surv_w}, where={"item": [int(x) for x in item_key], "round": int(round_id)},
                by_count=(self.policy.effective_expert_aggregation_mode in ("trimmed_mean", "coord_median")
                          and len(surv_indices) >= self.policy.robust_min_cohort))
            surv_indices = [i for i in surv_indices if cids[i] in raw_surv_w]
        capped_raw = cap_cohort_weight_shares(raw_surv_w, max_share=self.policy.max_weight_share)
        capped_w = {cid: float(capped_raw.get(cid, 0.0)) * float(w_mults[cid]) for cid in capped_raw}
        w_sum = sum(capped_w.values())

        new_dense_w = torch.zeros_like(dense_w)
        clipped_cnt = 0
        out_matrices = [m.clone() for m in mats]
        if w_sum > 0.0:
            for i in surv_indices:
                cid = cids[i]
                new_dense_w[i] = float(capped_w.get(cid, 0.0) / w_sum)
                cs = clip_scales[cid]
                if cs < 1.0 - 1e-9:
                    clipped_cnt += 1
                    for m in out_matrices:
                        m[i].mul_(cs)
        for i, cid in enumerate(cids):
            if cid in rejected:
                for m in out_matrices:
                    m[i].zero_()
        self._inc("expert_fold_clipped", clipped_cnt)

        # Scatter capped weights back into full world_size merge_weights tensor
        new_world_w = torch.zeros_like(merge_weights)
        new_world_w.index_copy_(0, dense_ids, new_dense_w.to(device=device, dtype=dtype))

        # Compute final merged_matrices directly (covers trimmed_mean, coord_median, AND norm_clipped_mean
        # uniformly for both chunked and unchunked paths!)
        exp_agg_mode = self.policy.effective_expert_aggregation_mode
        if (
            exp_agg_mode in ("trimmed_mean", "coord_median")
            and len(surv_indices) >= self.policy.robust_min_cohort
        ):
            idx_t = torch.tensor(surv_indices, dtype=torch.long, device=out_matrices[0].device)
            merged_list = []
            for m in out_matrices:
                sub_np = m.index_select(0, idx_t).detach().cpu().float().reshape(len(surv_indices), -1).numpy()
                rob_np, _ = aggregate_dense_robust(
                    sub_np,
                    mode=exp_agg_mode,
                    trim_fraction=self.policy.trim_fraction,
                    robust_min_cohort=self.policy.robust_min_cohort,
                    norm_clip_mult=None,
                )
                merged_list.append(torch.from_numpy(rob_np).reshape(m.shape[1:]).to(device=m.device, dtype=m.dtype))
            merged_tuple = tuple(merged_list)
        else:
            w_col = new_dense_w.to(device=out_matrices[0].device, dtype=out_matrices[0].dtype)[:, None, None]
            if int(getattr(runtime, "sealed_fold_arithmetic", 0) or 0) >= 1:
                # sealed fixed-order fold arithmetic: the contributors' weighted matrices added one after the
                # other in contributor order (the library's sum over the first axis has no written order)
                def _ordered(m: torch.Tensor) -> torch.Tensor:
                    acc = m[0] * w_col[0]
                    for k in range(1, int(m.shape[0])):
                        acc = acc + m[k] * w_col[k]
                    return acc
                merged_tuple = tuple(_ordered(m) for m in out_matrices)
            else:
                merged_tuple = tuple((m * w_col).sum(dim=0) for m in out_matrices)

        return (
            new_world_w,
            out_matrices if client_matrices is not None else None,
            merged_tuple,
            {
                "guard_expert_rejected": float(len(rejected)),
                "guard_expert_clipped": float(clipped_cnt),
                "guard_expert_coherence": float(dir_stats.get("coherence", 0.0)),
            },
        )
