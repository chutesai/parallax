"""Independent pure-NumPy correctness oracle for the trunk merge, outer step,
publication, and router-averaging specification.

Deliberately imports ZERO code from ``mesh.runtime.trunk_syncer.merge``,
``outer``, ``publish``, ``router_avg``, ``install``, or ``syncer`` so that a
deterministic bug in the trunk-home engine CANNOT hide behind a shared
implementation.

What this oracle verifies from first principles:
  1. Home Ed25519 signatures on every ``VersionRecord`` proof against the
     sealed ``home_pubkeys`` in ``RunObject['legacy_trunk_home']``.
  2. Agreement between learners' signed receipts (the home-signed proofs and
     accepted contributor lists learners observed) and the durable records
     collected from relays.
  3. Cross-check of every accepted contributor's metadata (``node_id``,
     ``incarnation``, ``fragment_id``, ``version``, ``c_steps``, ``c_tokens``,
     computed contributor weight) against the learner's own submission log
     (never trusting home-reported cohort metadata blindly).
  4. Independent pure-NumPy replay of the full trunk algorithm from genesis
     ``pub_XXX.bf16`` using ONLY the sealed ``legacy_trunk_home`` policy and
     reconstructed learner packets:
       - CSRC packet dequantization & sorted-node-id fp32 reduction
       - RDA / AVG merge with independent weight, norm, consensus, cap & mass
       - Coupled outer momentum with alignment gating, negative-cos decay,
         per-density-stage ``r0`` tracking, excess-debt damping, momentum cap,
         debt-offer cap, and quadratic combined-stale cap
       - Dense HQ4 publication quantization, bf16 RNE install, publication
         residual carry, and canonical per-key SHA-256 fragment digest
       - ``router_avg`` equal-weight fp32 mean and fp32/bf16 digest
  5. Learner install-journal convergence and full per-fragment accounting for
     ALL fragments (never silently skipping 0-version fragments).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    _f32_to_bf16_bytes,
    fragment_digest_from_raw_bytes,
    load_layouts_from_genesis,
)
from mesh.participant.backends.synthetic.payloads import (
    ROUTER_AVG_FAMILY,
    ROUTER_AVG_MAGIC,
    build_trunk_offer,
    verify_expert_fold_payload,
)
from mesh.runtime.backbone import csrda_wire as _wire

# The independent model of the sealed update guards (norm bound, duplicate screen, direction, ramp, share
# caps, the passes of a round, grant scope). It lives beside the simulator's checker and shares no code with
# the guards themselves; this checker uses the same model so that both judge a guarded run by one rule.
from mesh.participant.backends.synthetic.independent_oracle import (  # noqa: E402
    GuardStandingLedger,
    build_recorded_ledger_index,
    guard_intake_refusal_reproduced,
    guard_note_row,
    ledger_time_anchor,
    sealed_ledger_clock_bound_ms,
    _reference_verdict,
    _GUARD_INTAKE_REPRODUCIBLE,
    IndependentGrantBook,
    IndependentGuardPolicy,
    _GUARD_INTAKE_RECOMPUTED,
    _GUARD_RETRY_RECOMPUTED,
    _GuardNormBaseline,
    _accepted_row_is_empty,
    _grant_absent_explained_by_retention,
    _guard_intake_refusal_holds,
    _quarantine_preceded_grant_check,
    guard_reason_kind,
    additive_values_to_publish,
    aggregate_displacement,
    derive_remainder_shift,
    publication_mode_divergence,
    router_publication_mode_divergence,
    remainder_shift_of_record,
    sealed_aggregate_bounds_of,
    _guard_noop_round,
    _guard_recompute_round,
    _guard_router_mean,
    _ATTESTATION,
    judge_debt_cap,
    _verify_learner_offer_signature,
    guard_reason_is_cohort_stage,
    guard_reason_of,
    _span_rule,
)

_CLS_RDA = "rda"
_CLS_AVG = "avg"
_KIND_UPDATE = "UPDATE"
_ACCEPTED = "accepted"
_CONS_EPS = 1e-12
_HQ4_QMAX = 7.0
_HQ4_SCALE_FLOOR = 1e-12
_F32_TINY = float(np.finfo(np.float32).tiny)


@dataclass
class OracleDivergence:
    kind: str
    fragment_id: int
    version: int
    expected: str
    actual: str
    offer_id: str = ""
    node_id: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "fragment_id": self.fragment_id,
            "version": self.version,
            "expected": self.expected,
            "actual": self.actual,
            "offer_id": self.offer_id,
            "node_id": self.node_id,
            "detail": self.detail,
        }


class _OperatorResume:
    """A halted fragment and its resume, judged from the chain (sealed ``legacy_trunk_home.halt_resume_pubkey``).

    The rule as this checker reads it. A NOOP with reason "halt" whose statistic ``halt.stop`` is 1 stops
    its fragment. The record after it must be the fragment's FINAL record or a NOOP with reason "resume"
    whose statistics ``halt.resume.sig.00`` to ``halt.resume.sig.15`` are the sixteen big endian 32 bit
    words of an Ed25519 signature, by the sealed operator key, of the bytes

        b"mesh-trunk-halt-resume-v1" + b"\x00" + JSON({"fragment_id", "halt_digest", "halt_version",
                                                       "run_epoch", "run_id", "schema"})

    (sorted keys, separators "," and ":"), where halt_version is the resume record's version minus one,
    halt_digest its previous digest, schema the tag itself. A resume record anywhere else, or on a run that
    seals no operator key, is a divergence too. A run that seals the key fixes the home's limit at three
    consecutive halts: a third halt in a row without the mark is a divergence, and what follows it is
    judged as after a stop. Nothing is judged on a chain that carries neither mark of a run without the key."""

    TAG = "mesh-trunk-halt-resume-v1"
    LIMIT = 3

    PAUSE_TAG = "mesh-run-operator-pause-v1"

    def __init__(self, sealed_key: Any, run_id: str, pause_sealed: bool = False) -> None:
        self.run_id = str(run_id)
        self.sealed = sealed_key is not None
        # sealed legacy_trunk_home.operator_pause: the operator's pause of the whole run. A stop record that
        # carries halt.pause = 1 must also carry halt.pause.seq (a whole number from 1, above every earlier
        # pause seq of its fragment), halt.pause.at_ms, and halt.pause.sig.00 .. .15: the sealed operator
        # key's signature of PAUSE_TAG + b"\x00" + JSON({"action": "pause", "issued_at_ms", "run_id",
        # "schema": PAUSE_TAG, "seq"}) (sorted keys, separators "," and ":"). It is then a stop like any other.
        self.pause_sealed = bool(pause_sealed)
        self.pause_seq = 0
        self.pauses = 0
        self.key: bytes | None = None
        self.key_error = ""
        if self.sealed:
            try:
                key = bytes.fromhex(sealed_key) if isinstance(sealed_key, str) else bytes(sealed_key)
            except (ValueError, TypeError) as exc:
                key, self.key_error = b"", str(exc)
            if len(key) == 32:
                self.key = key
            else:
                self.key_error = self.key_error or f"{len(key)} bytes"
        self.stopped_at: int | None = None
        self.run_of_halts = 0
        self.stops = 0
        self.verified = 0

    def next_fragment(self) -> None:
        self.stopped_at = None
        self.run_of_halts = 0
        self.pause_seq = 0

    def _pause_problem(self, stats: Mapping[str, Any]) -> tuple[str, str]:
        """("", "") for a pause mark that is the operator's and new, else (kind, what is wrong)."""
        def whole(name: str, limit: float) -> int | None:
            raw = stats.get(name)
            if raw is None:
                return None
            val = float(raw)
            return int(val) if val == math.floor(val) and 0.0 <= val < limit else None

        seq, at_ms = whole("halt.pause.seq", 2147483648.0), whole("halt.pause.at_ms", 4503599627370496.0)
        if not self.pause_sealed or self.key is None:
            return "operator_pause_not_sealed", "the run does not seal legacy_trunk_home.operator_pause with the operator key"
        if seq is None or seq < 1 or at_ms is None:
            return "operator_pause_not_signed", "halt.pause.seq or halt.pause.at_ms absent or no whole number"
        sig = b""
        for i in range(16):
            word = whole("halt.pause.sig.%02d" % i, 4294967296.0)
            if word is None:
                return "operator_pause_not_signed", "halt.pause.sig.%02d absent or no 32 bit whole number" % i
            sig += word.to_bytes(4, "big")
        body = {"schema": self.PAUSE_TAG, "run_id": self.run_id, "action": "pause", "seq": seq, "issued_at_ms": at_ms}
        signed = self.PAUSE_TAG.encode("ascii") + b"\x00" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        try:
            VerifyKey(self.key).verify(signed, sig)
        except (BadSignatureError, ValueError) as exc:
            return "operator_pause_not_signed", f"not the sealed operator key's signature for this pause ({exc})"
        if seq <= self.pause_seq:
            return "operator_pause_replayed", f"pause seq {seq} is not above the fragment's earlier pause seq {self.pause_seq}"
        self.pause_seq = seq
        return "", ""

    def counts(self) -> dict[str, int]:
        if not (self.sealed or self.stops or self.verified):
            return {}
        return {"halt_stops_checked": self.stops, "halt_resumes_verified": self.verified,
                **({"operator_pauses_verified": self.pauses} if self.pauses else {})}

    def _signature_problem(self, rec: Any, fid: int, v: int) -> str:
        stats = rec.stats if isinstance(rec.stats, Mapping) else {}
        sig = b""
        for i in range(16):
            word = stats.get("halt.resume.sig.%02d" % i)
            if word is None:
                return "no operator signature in the record (halt.resume.sig.%02d absent)" % i
            if float(word) != math.floor(float(word)) or not 0.0 <= float(word) < 4294967296.0:
                return "halt.resume.sig.%02d is not a 32 bit whole number" % i
            sig += int(word).to_bytes(4, "big")
        body = {"schema": self.TAG, "run_id": self.run_id, "run_epoch": int(rec.run_epoch), "fragment_id": int(fid),
                "halt_version": int(v) - 1, "halt_digest": str(rec.prev_digest)}
        signed = self.TAG.encode("ascii") + b"\x00" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        try:
            VerifyKey(self.key).verify(signed, sig)
        except (BadSignatureError, ValueError) as exc:
            return f"not the sealed operator key's signature for this halt ({exc})"
        return ""

    def judge(self, rec: Any, fid: int, v: int) -> list[tuple[str, str, str]]:
        """(kind, expected, actual) of every divergence this record shows."""
        out: list[tuple[str, str, str]] = []
        stats = rec.stats if isinstance(rec.stats, Mapping) else {}
        is_noop = str(rec.kind) != _KIND_UPDATE
        if is_noop and str(rec.reason) == "resume":
            if self.stopped_at is None:
                out.append(("halt_resume_without_halt", "a resume record directly after the halt record that stopped the fragment",
                            "the record before it did not stop the fragment"))
            elif self.key is None:
                out.append(("halt_resume_without_sealed_operator_key", "legacy_trunk_home.halt_resume_pubkey sealed by the run",
                            "the run seals no operator key"))
            else:
                problem = self._signature_problem(rec, fid, v)
                if problem:
                    out.append(("halt_resume_not_signed_by_operator",
                                f"the sealed operator key's signature for the halt of fragment {fid} at version {v - 1}", problem))
                else:
                    self.verified += 1
            self.stopped_at = None
        elif self.stopped_at is not None and not bool(getattr(rec, "final", False)):
            out.append(("publication_after_halt_without_resume",
                        f"a resume record signed by the operator after the halt at version {self.stopped_at}",
                        f"{rec.kind} {rec.reason!s}".strip()))
            self.stopped_at = None
        marked = is_noop and str(rec.reason) == "halt" and float(stats.get("halt.stop", 0.0) or 0.0) == 1.0
        # a run that seals the key fixes the limit at three halts in a row (only an UPDATE or a resume
        # ends the row): the third carries the mark, and the fragment is halted there either way
        if not is_noop or str(rec.reason) == "resume":
            self.run_of_halts = 0
        elif str(rec.reason) == "halt":
            self.run_of_halts += 1
            if self.sealed and self.run_of_halts >= self.LIMIT and not marked:
                out.append(("halt_limit_reached_without_stop_mark",
                            "halt.stop = 1 on the third consecutive halt (the run seals the operator key)",
                            f"consecutive halt {self.run_of_halts} without the mark"))
                self.stopped_at = int(v)
        if marked and float(stats.get("halt.pause", 0.0) or 0.0) == 1.0:
            kind, problem = self._pause_problem(stats)
            if kind:
                out.append((kind, "a pause record signed by the sealed operator key, its seq above the fragment's earlier ones", problem))
            else:
                self.pauses += 1
        if marked:
            self.stopped_at = int(v)
            self.stops += 1
        return out


@dataclass
class IndependentOracleReport:
    exact: bool
    fragments_total: int
    fragments_advancing: int
    fragments_zero_version: list[int]
    replay_verified_fragments: int
    versions_checked: int
    updates_checked: int
    noops_checked: int
    accepted_offers_checked: int
    debt_offers_checked: int
    acknowledged_offers_checked: int
    published_blobs_checked: int
    fault_offers_submitted: int
    fault_offers_accepted: int
    home_proofs_verified: int
    learner_receipts_checked: int
    learner_installs_checked: int
    expert_folds_checked: int
    per_fragment: dict[int, dict[str, Any]] = field(default_factory=dict)
    offer_accounting: dict[str, Any] = field(default_factory=dict)
    first_divergence: OracleDivergence | None = None
    divergences: list[OracleDivergence] = field(default_factory=list)
    coverage_rounds_checked: int = 0
    coverage_rows_checked: int = 0
    coverage_rounds_without_salt: int = 0
    # offers a record refuses "not_scheduled", split by this checker's own class computation: the
    # sender WAS in the round's class (so the home left it out for another reason: it first saw the
    # learner after the rotation opened) or was NOT (the learner sent out of turn)
    coverage_not_scheduled_in_class: int = 0
    coverage_not_scheduled_out_of_class: int = 0
    # sealed guards: what the checker took from the record because the state behind it is in no offer and
    # no record (counts by kind), and the passes it replayed
    guard_notes: dict[str, int] = field(default_factory=dict)
    # sealed guards: recorded refusals this checker could not verify, per identity, and the limits used
    unverified_refusals: dict[str, Any] = field(default_factory=dict)
    exact_delta_blobs_checked: int = 0
    additive_blobs_checked: int = 0      # published sparse additive updates installed by this checker's own reader
    compressed_blobs_checked: int = 0
    # records whose second home signature (the term and the whole record by hash) this checker verified
    home_record_signatures_verified: int = 0
    # records whose proof carries that signature and it did NOT verify against the record as this checker holds it,
    # while the signature was not required and the served form was not given (see verify_fleet_independent)
    home_record_signatures_not_verified: int = 0
    # accepted offers whose learner signature this checker verified, and how many of them bind the scalars
    learner_signatures_verified: int = 0
    learner_signatures_binding_scalars: int = 0
    # sealed halt_resume_pubkey: {} for a run that neither seals the key nor shows a halt mark, else the
    # halt records that stopped a fragment and the resume records whose operator signature verified
    halt_resume: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **dict(self.halt_resume),
            "exact": self.exact,
            "fragments_checked": self.fragments_total,
            "fragments_total": self.fragments_total,
            "fragments_advancing": self.fragments_advancing,
            "fragments_zero_version": list(self.fragments_zero_version),
            "replay_verified_fragments": self.replay_verified_fragments,
            "versions_checked": self.versions_checked,
            "updates_checked": self.updates_checked,
            "noops_checked": self.noops_checked,
            "accepted_offers_checked": self.accepted_offers_checked,
            "debt_offers_checked": self.debt_offers_checked,
            "acknowledged_offers_checked": self.acknowledged_offers_checked,
            "published_blobs_checked": self.published_blobs_checked,
            "additive_blobs_checked": int(self.additive_blobs_checked),
            "exact_delta_blobs_checked": self.exact_delta_blobs_checked,
            "compressed_blobs_checked": self.compressed_blobs_checked,
            "fault_offers_submitted": self.fault_offers_submitted,
            "fault_offers_accepted": self.fault_offers_accepted,
            "home_proofs_verified": self.home_proofs_verified,
            "home_record_signatures_verified": self.home_record_signatures_verified,
            "home_record_signatures_not_verified": self.home_record_signatures_not_verified,
            "learner_signatures_verified": self.learner_signatures_verified,
            "learner_signatures_binding_scalars": self.learner_signatures_binding_scalars,
            "learner_receipts_checked": self.learner_receipts_checked,
            "learner_installs_checked": self.learner_installs_checked,
            "expert_folds_checked": self.expert_folds_checked,
            "coverage_rounds_checked": self.coverage_rounds_checked,
            "coverage_rows_checked": self.coverage_rows_checked,
            "coverage_rounds_without_salt": self.coverage_rounds_without_salt,
            "coverage_not_scheduled_in_class": self.coverage_not_scheduled_in_class,
            "coverage_not_scheduled_out_of_class": self.coverage_not_scheduled_out_of_class,
            "guard_notes": dict(self.guard_notes),
            "unverified_refusals": dict(self.unverified_refusals),
            "offer_accounting": dict(self.offer_accounting),
            "per_fragment": {str(k): v for k, v in sorted(self.per_fragment.items())},
            "first_divergence": self.first_divergence.to_dict() if self.first_divergence else None,
            "divergence_count": len(self.divergences),
        }


@dataclass(frozen=True)
class IndependentPolicy:
    """Trunk merge/outer/publish parameters read strictly from sealed policy."""

    memory_mode: str = "candidate"
    outer_lr: float = 0.7
    density_schedule: str = "0:0.125"
    sensitive_density: float = 0.125
    debt_lane: bool = True
    debt_density_ratio: float = 0.25
    rda_amp: str = "1.5:1.5@64"
    rda_cap_ref: str = "qbar"
    merge_rule: str = "rda"
    excess_debt_damping: str = "auto"
    min_cohort: int = 3
    rms_clip: float = float("inf")
    radial_target: str = "sent"
    weight_quality_exp: float = 0.0
    learner_weight: float = 1.0
    r0_warmup_versions: int = 16
    r0_track_alpha: float = 0.1
    H: int = 24
    block_size: int = 4096
    value_bits: int = 4
    ramp_boundaries: int = 64
    momentum_start: float = 0.2
    momentum_end: float = 0.7
    momentum_alignment_floor: float = 0.0
    momentum_alignment_full: float = 0.5
    momentum_cap_start: float = 0.25
    momentum_cap_end: float = 0.75
    debt_offer_cap_start: float = 0.25
    debt_offer_cap_end: float = 0.5
    combined_stale_cap_start: float = 0.5
    combined_stale_cap_end: float = 1.0
    negative_momentum_decay: float = 0.25
    sensitive_momentum_scale: float = 0.5
    dd_plain_momentum: float = 0.9
    publication_residual: bool = True
    outer_momentum_rule: str = "gated"
    outer_arithmetic: int = 0
    # (max rms, max abs, max cumulative rms, window) when the run seals its aggregate bounds, else None
    aggregate_bounds: Any = None

    @classmethod
    def from_sealed_policy(cls, lth: Mapping[str, Any] | None) -> "IndependentPolicy":
        if not lth:
            return cls()
        return cls(
            memory_mode=str(lth.get("memory", "candidate")),
            outer_lr=float(lth.get("outer_lr", 0.7)),
            density_schedule=str(lth.get("density_schedule", "0:0.125")),
            sensitive_density=float(lth.get("sensitive_density", 0.125)),
            debt_lane=bool(lth.get("debt_lane", True)),
            debt_density_ratio=float(lth.get("debt_density_ratio", 0.25)),
            rda_amp=str(lth.get("rda_amp", "1.5:1.5@64")),
            rda_cap_ref=str(lth.get("rda_cap_ref", "qbar")),
            merge_rule=str(lth.get("merge_rule", "rda")),
            excess_debt_damping=str(lth.get("excess_debt_damping", "auto")),
            min_cohort=int(lth.get("min_cohort", 3)),
            radial_target=str(lth.get("radial_target", "sent")),
            weight_quality_exp=float(lth.get("weight_quality_exp", 0.0)),
            r0_track_alpha=float(lth.get("r0_track_alpha", 0.1)),
            H=int(lth.get("H", 24)),
            publication_residual=bool(lth.get("publication_residual", True)),
            outer_momentum_rule=str(lth.get("outer_momentum_rule", "gated")),
            outer_arithmetic=int(lth.get("outer_arithmetic", 0) or 0),
            aggregate_bounds=sealed_aggregate_bounds_of(lth),
        )

    def effective_radial_target(self) -> str:
        if self.radial_target == "auto":
            return "raw" if self.memory_mode in ("control", "ef_only") else "sent"
        return self.radial_target

    def damping_enabled(self) -> bool:
        flag = self.excess_debt_damping.lower()
        if flag in ("1", "on", "true", "yes"):
            return True
        if flag in ("0", "off", "false", "no"):
            return False
        return self.memory_mode == "candidate"

    def rda_amp_at(self, version: int) -> float:
        ramp, _, versions_s = self.rda_amp.partition("@")
        start_s, _, end_s = ramp.partition(":")
        start = float(start_s)
        end = float(end_s) if end_s else start
        versions = int(versions_s) if versions_s else 1
        if versions <= 1:
            return end
        prog = min(1.0, max(0.0, (int(version) - 1) / float(versions - 1)))
        return start + (end - start) * prog

    def density_at_step(self, step: int) -> float:
        items = []
        for part in self.density_schedule.split(","):
            part = part.strip()
            if not part:
                continue
            s_str, d_str = part.split(":")
            items.append((int(s_str), float(d_str)))
        items.sort()
        val = items[0][1]
        for s_start, d_val in items:
            if int(step) >= s_start:
                val = d_val
        return float(val)


# ---------------------------------------------------------------------------
# Pure-NumPy primitives (independent of torch and trunk_syncer)
# ---------------------------------------------------------------------------

def _cid_of(payload: bytes) -> str:
    return "b2:" + hashlib.blake2b(bytes(payload), digest_size=32).hexdigest()


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).copy()


def _f32_round_bf16_f32(arr: np.ndarray) -> tuple[np.ndarray, bytes]:
    raw = _f32_to_bf16_bytes(arr)
    return _bf16_bytes_to_f32(raw), raw


def _independent_direct_publication(pub_f32: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, bytes, np.ndarray]:
    """Sealed publication_direct, in this checker's own arithmetic: the published value is the bf16 value
    nearest to fp32(Pub) + (update + carry), with no 4-bit quantiser in between. Returns the new state
    as fp32, its raw bf16 bytes and the new carry."""
    values = np.asarray(values, dtype=np.float32)
    new_f32, new_raw = _f32_round_bf16_f32(np.asarray(pub_f32, dtype=np.float32) + values)
    disp = new_f32 - np.asarray(pub_f32, dtype=np.float32)
    return new_f32, new_raw, (values - disp).astype(np.float32, copy=False)


def _independent_additive_of_record(stats: Any) -> tuple[int, int] | None:
    """(values per block, form) when the record says its Pub' was published as a sparse additive update
    (sealed publication_additive); None otherwise."""
    if not isinstance(stats, Mapping) or float(stats.get("pub.xadd", 0.0) or 0.0) != 1.0:
        return None
    base = (int(stats["pub.xadd_per_block"]), int(stats["pub.xadd_form"]))
    # the bounded-remainder parameters (outlier multiple in eighths, cap in eighths, keep in 256ths): a
    # record of a run that seals none of them has none of the three statistics
    more = tuple(int(stats.get(f"pub.xadd_{k}", 0) or 0) for k in ("outlier_x8", "cap_x8", "keep_x256"))
    hot = tuple(int(stats.get(f"pub.xadd_{k}", 0) or 0) for k in ("hot_x8", "hot_per_block"))
    if int(stats.get("pub.xadd_outlier_floor", 0) or 0):
        return base + more + hot + (1,)          # the outlier bound from the smallest selected magnitude
    if any(hot):
        return base + more + hot
    return base + more if any(more) else base


def _independent_additive_publication(pub_f32: np.ndarray, pub_raw: bytes, values: np.ndarray, rule: tuple,
                                      *, step: np.ndarray | None = None, carry: np.ndarray | None = None,
                                      remainder_of: np.ndarray | None = None
                                      ) -> tuple[np.ndarray, bytes, np.ndarray]:
    """Sealed publication_additive in this checker's own arithmetic (a loop over the blocks of 4,096, a
    sort for the selection, frexp and ldexp for the scale; nothing imported from the home, no bit masks).
    Per block: of the values that direct rounding would move, the ``per_block`` of largest magnitude
    (equal magnitudes: lowest position first) get a low-bit step q * s; a carried value the step does not
    move is published by direct rounding. Returns the new state as fp32, its raw bf16 bytes and the new carry.

    ``rule`` may carry three more integers (outlier multiple in eighths, cap in eighths, keep in 256ths; 0 =
    off). Outliers: a selected value with 8 |V| over the multiple times the block's lower median of the
    selected magnitudes is published by direct rounding and takes no part in the block's scale. Cap: the
    new carry R' is scaled so that its norm is at most max(keep / 256 * |carry|, cap / 8 * |step|), where
    ``step`` is the version's outer step and ``carry`` the carry that came in (both needed with a cap).

    ``remainder_of``: the FULL intended change D + R of the version when ``values`` is only the part of it a
    remainder shift released (D + R / 2^j, publish.py "THE REMAINDER BUDGET"). The selection, the scales and
    the published state are those of ``values``; the new carry is ``remainder_of`` minus what moved, and the
    cap then acts on that carry with the norms of ``step`` and ``carry`` exactly as without a shift. Absent:
    the new carry is ``values`` minus what moved, as before."""
    per_block, form = int(rule[0]), int(rule[1])
    outlier_x8, cap_x8, keep_x256 = (int(rule[2]), int(rule[3]), int(rule[4])) if len(rule) > 2 else (0, 0, 0)
    # two more integers: hot blocks (a block whose per_block-th largest publishable magnitude is over hot_x8 / 8
    # times the lower median of that magnitude over all blocks publishes hot_k values instead of per_block)
    hot_x8, hot_k = (int(rule[5]), int(rule[6])) if len(rule) > 5 else (0, 0)
    # one more: the outlier bound is measured from the smallest selected magnitude of the block, not the median
    outlier_floor = bool(int(rule[7])) if len(rule) > 7 else False
    pub_f32 = np.asarray(pub_f32, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    n_all = int(pub_f32.size)
    direct_f32, direct_raw = _f32_round_bf16_f32(pub_f32 + values)
    old_u16 = np.frombuffer(pub_raw, dtype="<u2")
    direct_u16 = np.frombuffer(direct_raw, dtype="<u2")
    new_u16 = old_u16.copy()
    new_f32 = pub_f32.copy()
    tiny = float(2.0 ** -133)                                 # the smallest positive bf16 value

    def mean_scale(mags32: np.ndarray) -> np.float32:
        return np.float32(float(np.sum(mags32.astype(np.float64), dtype=np.float64)) / float(mags32.size))

    hot_starts: set[int] = set()
    if hot_x8:
        thresholds = []
        for start in range(0, n_all, 4096):
            end = min(n_all, start + 4096)
            cand = np.flatnonzero((direct_u16[start:end] != old_u16[start:end]) & (values[start:end] != 0))
            mags = np.sort(np.abs(values[start:end][cand]).astype(np.float64))[::-1]
            thresholds.append((float(mags[per_block - 1]) if mags.size >= per_block else 0.0, start))
        median = sorted(t for t, _s in thresholds)[(len(thresholds) - 1) // 2]
        if median > 0.0:
            hot_starts = {s for t, s in thresholds if t * 8.0 > median * float(hot_x8)}
    for start in range(0, n_all, 4096):
        end = min(n_all, start + 4096)
        cand = np.flatnonzero((direct_u16[start:end] != old_u16[start:end]) & (values[start:end] != 0))
        if cand.size == 0:
            continue
        mags = np.abs(values[start:end][cand])
        order = np.lexsort((cand, -mags.astype(np.float64)))[:(hot_k if start in hot_starts else per_block)]
        sel = np.sort(cand[order])                            # ascending position
        v = values[start:end][sel]
        m = np.abs(v)
        if outlier_x8:
            med = float(np.sort(m)[0 if outlier_floor else (int(m.size) - 1) // 2])
            is_out = (m.astype(np.float64) * 8.0) > (med * float(outlier_x8))
            if bool(is_out.any()):
                out_sel = sel[is_out]
                new_u16[start + out_sel] = direct_u16[start:end][out_sel]
                new_f32[start + out_sel] = direct_f32[start:end][out_sel]
                sel, v, m = sel[~is_out], v[~is_out], m[~is_out]
                if sel.size == 0:
                    continue
        if form == 4:
            s32 = np.float32(m.max()) / np.float32(7.0)
            # rounded UP to a bf16 value by integers on the fp32 bit pattern (any of the low 16 bits set
            # carries into the kept 16): exact for subnormal values too, where a bf16 step is 2^-133 and
            # "8 significant bits" is not a bf16 value
            s_bits = (int(np.asarray([s32], dtype=np.float32).view(np.uint32)[0]) + 0xFFFF) >> 16
            s = np.asarray([s_bits << 16], dtype=np.uint32).view(np.float32)[0]
            q = np.clip(np.rint(v / s), -7, 7).astype(np.float32)
            keep = q != 0
            sel, v, q = sel[keep], v[keep], q[keep]
        else:
            s0 = mean_scale(m)
            if form == 2:
                keep = (m + m) >= s0
                sel, v, m = sel[keep], v[keep], m[keep]
                if sel.size == 0:
                    continue
                s0 = mean_scale(m)
            s = _f32_round_bf16_f32(np.asarray([s0], dtype=np.float32))[0][0]
            if float(s) == 0.0:
                s = np.float32(tiny)
            q = np.where(v < 0, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
        if sel.size == 0:
            continue
        stepped_f32, stepped_raw = _f32_round_bf16_f32(pub_f32[start:end][sel] + q * s)
        stepped_u16 = np.frombuffer(stepped_raw, dtype="<u2").copy()
        stuck = stepped_u16 == old_u16[start:end][sel]
        stepped_u16[stuck] = direct_u16[start:end][sel][stuck]
        stepped_f32 = stepped_f32.copy()
        stepped_f32[stuck] = direct_f32[start:end][sel][stuck]
        new_u16[start + sel] = stepped_u16
        new_f32[start + sel] = stepped_f32
    disp = new_f32 - pub_f32
    res = ((values if remainder_of is None else np.asarray(remainder_of, dtype=np.float32)) - disp).astype(np.float32, copy=False)
    if cap_x8:
        if step is None:
            raise ValueError("a capped additive version needs the outer step of the version")

        def norm(x) -> float:
            return math.sqrt(float(np.sum(np.square(np.asarray(x, dtype=np.float32).astype(np.float64)), dtype=np.float64)))

        n_prev = 0.0 if carry is None else norm(carry)
        target = max(n_prev * (keep_x256 / 256.0), norm(step) * (cap_x8 / 8.0))
        n_new = norm(res)
        if n_new > target:
            ratio = target / n_new
            s_bits = struct.unpack("<I", struct.pack("<f", ratio))[0]            # nearest fp32 ...
            if struct.unpack("<f", struct.pack("<I", s_bits))[0] > ratio:
                s_bits -= 1                                                        # ... lowered when it rounded up
            res = res * np.float32(struct.unpack("<f", struct.pack("<I", s_bits))[0])
    return new_f32, new_u16.astype("<u2").tobytes(), res


def _independent_router_additive_of_record(stats: Any) -> tuple | None:
    """The rule (values per block, form, outlier multiple, cap, keep) when the record says its router version
    was published as an additive update of the gate weights (sealed router_additive); None otherwise."""
    if not isinstance(stats, Mapping) or float(stats.get("pub.router_avg.xadd", 0.0) or 0.0) != 1.0:
        return None
    base = (int(stats["pub.router_avg.xadd_per_block"]), int(stats["pub.router_avg.xadd_form"])) + tuple(
        int(stats.get(f"pub.router_avg.xadd_{k}", 0) or 0) for k in ("outlier_x8", "cap_x8", "keep_x256"))
    # the hot blocks and the outlier floor, as for a trunk fragment's record: without them this checker
    # rebuilt a router version of a run that seals hot blocks by the rule without them and reported the
    # honest home (the state differs wherever a hot block published more than per_block values)
    hot = tuple(int(stats.get(f"pub.router_avg.xadd_{k}", 0) or 0) for k in ("hot_x8", "hot_per_block"))
    if int(stats.get("pub.router_avg.xadd_outlier_floor", 0) or 0):
        return base + hot + (1,)
    return base + hot if any(hot) else base


def _independent_router_additive(pub_f32: np.ndarray, mean_f32: np.ndarray, gate_spans: Sequence[tuple[int, int]],
                                 carry: np.ndarray | None, rule: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Sealed router_additive in this checker's own arithmetic: (the new fp32 state, the new carry of the gate
    weights). The gate weights (the spans, one after the other): the old published value rounded to bf16, the
    step = mean - that value, the additive rule of ``_independent_additive_publication`` on step + carry;
    every other value: its mean."""
    pub_f32 = np.asarray(pub_f32, dtype=np.float32)
    mean_f32 = np.asarray(mean_f32, dtype=np.float32)
    old_g = np.concatenate([pub_f32[o:o + n] for o, n in gate_spans])
    mean_g = np.concatenate([mean_f32[o:o + n] for o, n in gate_spans])
    old32, old_raw = _f32_round_bf16_f32(old_g)
    step = (mean_g - old32).astype(np.float32)
    values = step if carry is None else (step + np.asarray(carry, dtype=np.float32)).astype(np.float32)
    new_g, _raw, new_carry = _independent_additive_publication(old32, old_raw, values, rule, step=step, carry=carry)
    out = mean_f32.astype(np.float32, copy=True)
    at = 0
    for o, n in gate_spans:
        out[o:o + n] = new_g[at:at + n]
        at += n
    return out, new_carry


def _independent_grid_of_record(stats: Any) -> tuple[int, int, int | None] | None:
    """(significand bits, hysteresis in 64ths, floor or None) when the record says its Pub' was rounded to a
    coarse grid (sealed publication_grid); None otherwise."""
    if not isinstance(stats, Mapping) or float(stats.get("pub.xgrid", 0.0) or 0.0) != 1.0:
        return None
    floor = stats.get("pub.xgrid_floor")
    return int(stats["pub.xgrid_bits"]), int(stats["pub.xgrid_hyst64"]), (None if floor is None else int(floor))


def _independent_grid_publication(pub_f32: np.ndarray, pub_raw: bytes, values: np.ndarray, grid: tuple[int, int, int | None],
                                  key_spans: Sequence[tuple[int, int]]) -> tuple[np.ndarray, bytes, np.ndarray]:
    """Sealed publication_grid in this checker's own arithmetic (float64 frexp, ldexp and rint; no bit
    masks, nothing imported from the home). A published value keeps ``bits`` significand bits and
    changes only when the exact value fp32(Pub) + (update + carry) is at least (0.5 + h) of a grid step
    away from it, measured in units of 2^-23 of a binade; below 2^F (F = exponent of the tensor's
    median magnitude + floor, when a floor is sealed) the step is constant. Returns the new state as
    fp32, its raw bf16 bytes and the new carry."""
    bits, hyst64, floor = grid
    pub_f32 = np.asarray(pub_f32, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    x32 = pub_f32 + values
    unit = float(2 ** 23)
    step = float(2 ** (24 - bits))
    thr = step / 2.0 + hyst64 * step / 64.0
    out = np.empty(pub_f32.size, dtype=np.float32)
    kept = np.zeros(pub_f32.size, dtype=bool)

    def position(a64: np.ndarray, f_exp: int) -> np.ndarray:
        m, e = np.frexp(np.abs(a64))                       # |a| = m * 2^e, m in [0.5, 1)
        binade = e.astype(np.float64) - 1.0
        above = (binade - f_exp + 1.0) * unit + (2.0 * m - 1.0) * unit
        below = np.floor(np.ldexp(np.abs(a64), 23 - f_exp))
        return np.where((np.abs(a64) > 0) & (binade >= f_exp), above, below)

    spans = list(key_spans) if floor is not None else [(0, int(pub_f32.size))]
    for off, n in spans:
        p64 = pub_f32[off:off + n].astype(np.float64)
        x64 = x32[off:off + n].astype(np.float64)
        f_exp = -126
        if floor is not None:
            mags = np.sort(np.abs(p64))
            med = float(mags[(n - 1) // 2]) if n else 0.0
            med_exp = (math.frexp(med)[1] - 1) if med >= 2.0 ** -126 else -126
            f_exp = max(-100, min(100, max(-126, min(127, med_exp)) + floor))
        px = position(x64, f_exp)
        pp = position(p64, f_exp)
        sx = np.where(np.signbit(x64), -px, px)
        sp = np.where(np.signbit(p64), -pp, pp)
        keep = np.abs(sx - sp) < thr
        q = np.rint(px / step) * step                       # ties to the even grid index
        k = np.floor(q / unit)
        hi = k >= 1.0
        mag = np.where(hi, np.ldexp(unit + (q - k * unit), (f_exp + k - 1.0 - 23.0).astype(np.int64)),
                       np.ldexp(q, f_exp - 23))
        new = np.where(np.signbit(x64), -mag, mag).astype(np.float32)
        out[off:off + n] = np.where(keep, pub_f32[off:off + n], new)
        kept[off:off + n] = keep
    new_f32, new_raw_rounded = _f32_round_bf16_f32(out)       # every value is a bf16 value already
    old_u16 = np.frombuffer(pub_raw, dtype="<u2")
    new_u16 = np.frombuffer(new_raw_rounded, dtype="<u2").copy()
    new_u16[kept] = old_u16[kept]                              # a kept value keeps its own bits (the sign of a zero too)
    disp = new_f32 - pub_f32
    return new_f32, new_u16.astype("<u2").tobytes(), (values - disp).astype(np.float32, copy=False)


def _f64_norm(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    # A fixed-order sum (NumPy's pairwise order), as the home's norms are: a BLAS dot product gives other
    # last bits on another processor type, vector width or thread count.
    return float(math.sqrt(float(np.sum(np.square(x), dtype=np.float64))))


def _f64_dot(a: np.ndarray, b: np.ndarray) -> float:
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.size == 0:
        return 0.0
    return float(np.sum(xa * xb, dtype=np.float64))   # fixed order, as the home's


def _lin_ramp(start: float, end: float, progress: float) -> float:
    p = min(1.0, max(0.0, float(progress)))
    return float(start) + (float(end) - float(start)) * p


def _spec_contributor_weight(c_tokens: int, c_steps: int, role_weight: float, quality_exp: float) -> float:
    tok = float(int(c_tokens))
    steps = float(int(c_steps))
    return tok * ((tok / steps) ** float(quality_exp)) * float(role_weight)


def _verify_home_record_proof(
    *,
    run_id: str,
    run_epoch: int,
    fragment_id: int,
    version: int,
    prev_digest: str,
    digest: str,
    blob_cid: str,
    kind: str,
    proof: Mapping[str, Any],
    home_pubkeys: Mapping[str, bytes],
) -> tuple[bool, str]:
    holder = str(proof.get("holder_id", ""))
    expected_pub = home_pubkeys.get(holder)
    if expected_pub is None:
        return False, f"unknown home holder_id={holder!r}"
    if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
        return False, f"home pubkey mismatch for holder_id={holder!r}"
    msg = b"mesh-trunk-record-v1\0" + json.dumps(
        {
            "run_id": str(run_id),
            "run_epoch": int(run_epoch),
            "fragment_id": int(fragment_id),
            "version": int(version),
            "prev_digest": str(prev_digest),
            "digest": str(digest),
            "blob_cid": str(blob_cid),
            "kind": str(kind),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        sig = bytes.fromhex(str(proof.get("sig_hex", "")))
        VerifyKey(expected_pub).verify(msg, sig)
        return True, ""
    except (ValueError, BadSignatureError) as exc:
        return False, f"invalid home Ed25519 signature: {exc}"


def _sealed_home_map_digest(sealed_policy: Mapping[str, Any] | None, run_epoch: int) -> str | None:
    """A record as a relay serves it names the sealed home map by digest (`home_map_digest`): SHA-256 of
    the JSON of schema 1, the run epoch and the map fragment -> home (fragments in numeric order). A record
    object rebuilt in another process does not carry that field, so the hash the home signed cannot be
    formed from it. For a run that seals the map as `fragment=home` pairs this is the digest, from the
    sealed policy alone; None when the policy seals no such map (then the collector must hand over the
    fields a served record carries: `served_record_fields`)."""
    raw = str((sealed_policy or {}).get("home_map") or "").strip()
    if not raw:
        return None
    try:
        homes = {int(k.strip()): v.strip() for k, v in (item.split("=", 1) for item in raw.split(",") if item.strip())}
    except ValueError:
        return None
    body = {"schema": 1, "run_epoch": int(run_epoch), "homes": homes}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verify_home_whole_record_proof(
    *,
    run_id: str,
    record: Mapping[str, Any],
    proof: Mapping[str, Any],
    home_pubkeys: Mapping[str, bytes],
) -> tuple[bool, str]:
    """The home's SECOND signature: the term by name and every field of the record by hash.

    The first signature covers run, run epoch, fragment, version, the two digests, the blob id and the kind.
    It leaves out the term, the reason, the contributors (with every weight, lane norm and guard pin this
    checker judges) and the statistics (with the cohort evidence): a relay could change any of those and a
    checker reading only the first signature would then blame the home for the relay's change, or accept a
    record the home never wrote. This is this checker's own reading of the rule (canonical JSON: sorted
    keys, no whitespace, ASCII, no NaN; SHA-256 of it; domain `mesh-trunk-record-v2`), not the home's code."""
    holder = str(proof.get("holder_id", ""))
    expected_pub = home_pubkeys.get(holder)
    if expected_pub is None:
        return False, f"unknown home holder_id={holder!r}"
    if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
        return False, f"home pubkey mismatch for holder_id={holder!r}"
    try:
        if isinstance(proof.get("term"), bool) or int(proof["term"]) != int(record["term"]):
            return False, f"signed for term {proof.get('term')!r}, the record says {record.get('term')!r}"
        plain = json.loads(json.dumps(dict(record)))
        rec_hash = hashlib.sha256(json.dumps(
            plain, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode("utf-8")).hexdigest()
        msg = b"mesh-trunk-record-v2\0" + json.dumps(
            {
                "run_id": str(run_id),
                "run_epoch": int(record["run_epoch"]),
                "term": int(record["term"]),
                "fragment_id": int(record["fragment_id"]),
                "version": int(record["version"]),
                "prev_digest": str(record["prev_digest"]),
                "digest": str(record["digest"]),
                "blob_cid": str(record.get("blob_cid", "")),
                "kind": str(record["kind"]),
                "record_sha256": rec_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        VerifyKey(expected_pub).verify(msg, bytes.fromhex(str(proof.get("term_sig_hex", ""))))
        return True, ""
    except (KeyError, TypeError, ValueError, BadSignatureError) as exc:
        return False, f"invalid whole-record signature: {type(exc).__name__}: {exc}"


def _decode_csrc_to_sparse_coords(
    raw: bytes,
    layout: SyntheticFragmentLayout,
    cls_name: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode one CSRC frame into ``(flat_indices, fp32_values, encoded_density)``."""
    contrib = _wire.decode_contribution(bytes(raw))
    c_keys = layout.keys_for_class(cls_name)
    if len(contrib.keys) != len(c_keys):
        raise ValueError(f"CSRC key count {len(contrib.keys)} != layout {len(c_keys)} for cls={cls_name}")
    bs = int(contrib.block_size)
    idx_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    dens_num = 0
    dens_den = 0
    for ks, ck in zip(c_keys, contrib.keys):
        pkt = ck.fresh
        if pkt is None:
            continue
        n_blocks = int(ck.n_blocks)
        vals_i8 = np.asarray(pkt.values, dtype=np.int8)
        scales = np.asarray(pkt.scales, dtype=np.float32)
        if not pkt.sparse:
            deq = (vals_i8.astype(np.float32) * scales[:, None]).reshape(-1)[: ks.numel]
            pos = np.arange(ks.numel, dtype=np.int64) + int(ks.offset)
            # every entry, explicit zeros too: the home's norm of a packet is the fixed-order sum over
            # every decoded entry, and leaving the zeros out moves the pairwise blocks (other last bits)
            if deq.size:
                idx_parts.append(pos)
                val_parts.append(deq)
            dens_num += int(ks.numel)
            dens_den += int(ks.numel)
        else:
            local_idx = np.asarray(pkt.indices, dtype=np.int64)
            deq = vals_i8.astype(np.float32) * scales[:, None]
            block_bases = (np.arange(n_blocks, dtype=np.int64) * bs)[:, None]
            key_pos = (block_bases + local_idx).reshape(-1)
            flat_deq = deq.reshape(-1)
            in_range = key_pos < ks.numel       # padding out; explicit zeros stay (see above)
            if np.any(in_range):
                idx_parts.append(key_pos[in_range] + int(ks.offset))
                val_parts.append(flat_deq[in_range])
            dens_num += int(pkt.k)
            dens_den += bs
    if idx_parts:
        all_idx = np.concatenate(idx_parts)
        all_val = np.concatenate(val_parts).astype(np.float32, copy=False)
    else:
        all_idx = np.zeros(0, dtype=np.int64)
        all_val = np.zeros(0, dtype=np.float32)
    enc_density = float(dens_num) / float(max(1, dens_den))
    return all_idx, all_val, enc_density


def _decode_router_snapshot_raw(blob: bytes) -> tuple[dict[str, Any], np.ndarray]:
    if not blob.startswith(ROUTER_AVG_MAGIC) or len(blob) < len(ROUTER_AVG_MAGIC) + 4:
        raise ValueError("invalid router snapshot magic")
    size = struct.unpack_from("<I", blob, len(ROUTER_AVG_MAGIC))[0]
    start = len(ROUTER_AVG_MAGIC) + 4
    meta = json.loads(blob[start : start + size].decode("utf-8"))
    raw = blob[start + size :]
    keys = list(meta.get("keys") or ())
    is_fp32 = any(str(k).endswith("router.qb_beta") or str(k).startswith("qb_beta.") for k in keys)
    if is_fp32:
        vals = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        vals = _bf16_bytes_to_f32(raw)
    if vals.size != int(meta["numel"]):
        raise ValueError("router snapshot length mismatch")
    return meta, vals


def _independent_hq4_quantize_dequantize(
    values: np.ndarray,
    layout: SyntheticFragmentLayout,
    block_size: int,
) -> np.ndarray:
    """Independent dense HQ4 block-absmax quantizer + dequantizer matching CSRR spec."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    out = np.zeros_like(flat, dtype=np.float32)
    bs = int(block_size)
    for ks in layout.keys:
        seg = flat[ks.offset : ks.offset + ks.numel]
        n = int(ks.numel)
        n_blocks = (n + bs - 1) // bs
        padded = np.zeros(n_blocks * bs, dtype=np.float32)
        padded[:n] = seg
        blocks = padded.reshape(n_blocks, bs)
        absmax = np.abs(blocks).max(axis=1)
        scales = np.maximum(absmax / np.float32(_HQ4_QMAX), np.float32(_HQ4_SCALE_FLOOR)).astype(np.float32)
        q = np.clip(np.round(blocks / scales[:, None]), -_HQ4_QMAX, _HQ4_QMAX).astype(np.int8)
        deq = (q.astype(np.float32) * scales[:, None]).reshape(-1)[:n]
        out[ks.offset : ks.offset + n] = deq
    return out


_XD_MAGIC = b"MTXD"
_AU_MAGIC = b"MTAU"
_ZB_MAGIC = b"MTZB"
_ZSTD_LIB = None


def _independent_zstd_decompress(frame: bytes, n: int) -> bytes:
    """Exactly ``n`` bytes out of one zstd frame, through the C library bound here (this checker
    shares no code with the trunk's own unwrapping)."""
    global _ZSTD_LIB
    import ctypes
    import ctypes.util

    if _ZSTD_LIB is None:
        last: Exception | None = None
        for cand in (ctypes.util.find_library("zstd"), "/opt/homebrew/lib/libzstd.1.dylib",
                     "/usr/local/lib/libzstd.1.dylib", "libzstd.so.1", "libzstd.1.dylib"):
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
            except OSError as exc:
                last = exc
                continue
            lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            _ZSTD_LIB = lib
            break
        if _ZSTD_LIB is None:
            try:
                import zstandard as _zs
                _ZSTD_LIB = _zs
            except ImportError:
                raise RuntimeError(f"no zstd library for the independent checker ({last})") from last
    if hasattr(_ZSTD_LIB, "ZstdDecompressor"):
        out = _ZSTD_LIB.ZstdDecompressor().decompress(frame, max_output_size=int(n))
    else:
        buf = ctypes.create_string_buffer(max(1, int(n)))
        got = int(_ZSTD_LIB.ZSTD_decompress(buf, int(n), frame, len(frame)))
        if _ZSTD_LIB.ZSTD_isError(got):
            raise ValueError("zstd refused the frame")
        out = buf.raw[:got]
    if len(out) != int(n):
        raise ValueError("zstd output does not have the declared length")
    return out


def _independent_unwrap(blob: bytes, numel: int) -> bytes:
    """This checker's OWN reading of a compressed publication: "MTZB", u8 version 1, u8 codec 1,
    two zero bytes, u64 length of the blob inside, one zstd frame. The length must fit a fragment
    of ``numel`` parameters (8 bytes per parameter and 64 KiB)."""
    if len(blob) < 16 or blob[:4] != _ZB_MAGIC or blob[4] != 1 or blob[5] != 1 or blob[6:8] != b"\x00\x00":
        raise ValueError("not a compressed publication")
    n = int.from_bytes(blob[8:16], "little")
    if n > 8 * int(numel) + 65536:
        raise ValueError("compressed publication declares more than the fragment can hold")
    return _independent_zstd_decompress(bytes(blob[16:]), n)


def _independent_inner_cid(stats: Mapping[str, Any]) -> str | None:
    """The content id of the blob inside a compressed publication, from the record's eight words."""
    words = []
    for i in range(8):
        raw = stats.get(f"pub.zin{i}")
        if raw is None or float(raw) != int(float(raw)) or not 0 <= int(float(raw)) < 2 ** 32:
            return None
        words.append(int(float(raw)).to_bytes(4, "big"))
    return "b2:" + b"".join(words).hex()


def _independent_additive_apply(old_raw: bytes, blob: bytes) -> bytes:
    """The bf16 state (raw little-endian bytes) after installing a sparse additive update ("MTAU") on
    ``old_raw``: this checker's own reader of the published layout. Raises ValueError for a byte string
    that is not a well-formed update of this state.

        "MTAU" | u8 version 1 | u8 form (1, 2, 4) | u16 block 4096 | u64 numel | u64 carried | u64 gap escapes |
        u64 side | u16 count[blocks] | u16 scale[blocks] | u8 gap[carried] | u16 gap_escape[escapes] |
        sign bits (forms 1, 2) or 4-bit codes (form 4) | u32 side_position[side] | i16 side_difference[side]

    A carried value: one fp32 product code * scale, one fp32 addition to the published value, rounded to
    bf16 to nearest even on the bit pattern; a side entry adds its difference to the published BITS."""
    import struct as _struct

    head = _struct.Struct("<4sBBHQQQQ")
    if len(blob) < head.size:
        raise ValueError("truncated header")
    magic, version, form, block, numel, n, n_esc, n_side = head.unpack_from(blob, 0)
    if magic != _AU_MAGIC or version != 1 or form not in (1, 2, 4) or block != 4096:
        raise ValueError("not an additive update of a known version")
    old = np.frombuffer(old_raw, dtype="<u2")
    if numel != old.size or n > numel or n_esc > n or n_side > n:
        raise ValueError("counts do not fit the fragment")
    nb = -(-numel // 4096)
    body = (n + 1) // 2 if form == 4 else (n + 7) // 8
    if len(blob) != head.size + 4 * nb + n + 2 * n_esc + body + 6 * n_side:
        raise ValueError("length does not match the header")
    off = head.size
    counts = np.frombuffer(blob, dtype="<u2", count=nb, offset=off).astype(np.int64); off += 2 * nb
    scales = np.frombuffer(blob, dtype="<u2", count=nb, offset=off).astype(np.uint32); off += 2 * nb
    gaps = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off).astype(np.int64); off += n
    escapes = np.frombuffer(blob, dtype="<u2", count=n_esc, offset=off).astype(np.int64); off += 2 * n_esc
    raw = np.frombuffer(blob, dtype=np.uint8, count=body, offset=off); off += body
    side_pos = np.frombuffer(blob, dtype="<u4", count=n_side, offset=off).astype(np.int64); off += 4 * n_side
    side_diff = np.frombuffer(blob, dtype="<i2", count=n_side, offset=off)
    count_list, gap_list = [int(c) for c in counts], [int(g) for g in gaps]
    if sum(count_list) != n or gap_list.count(255) != n_esc or (n_esc and int(escapes.min()) < 255):
        raise ValueError("counts, gaps and escapes disagree")
    gaps[gaps == 255] = escapes
    if n and int(gaps.min()) < 1:
        raise ValueError("positions not ascending")
    has = counts > 0
    if bool((scales[~has] != 0).any()) or bool((scales[has] == 0).any()) or bool((scales[has] >> 15).any()) \
            or bool((((scales[has] >> 7) & 0xFF) == 0xFF).any()):
        raise ValueError("a block scale is not a positive finite bf16 value")
    if form == 4:
        nib = np.empty(2 * body, dtype=np.int16)
        nib[0::2], nib[1::2] = raw & 0x0F, raw >> 4
        if n % 2 and int(nib[-1]) != 0:
            raise ValueError("unused code not zero")
        q = nib[:n].copy()
        q[q >= 8] -= 16
        if n and bool(((q == 0) | (q == -8)).any()):
            raise ValueError("a code is 0 or -8")
    else:
        bits = np.unpackbits(raw, bitorder="little")
        if bool(bits[n:].any()):
            raise ValueError("unused sign bits set")
        q = np.where(bits[:n] == 1, -1, 1).astype(np.int16)
    new = old.copy()
    pos_all = np.empty(n, dtype=np.int64)
    at = 0
    for b in np.flatnonzero(has):
        c = int(counts[b])
        inblock = np.asarray(list(itertools.accumulate(int(g) for g in gaps[at:at + c])), dtype=np.int64) - 1
        if int(inblock[-1]) >= 4096 or int(b) * 4096 + int(inblock[-1]) >= numel:
            raise ValueError("a position is outside its block or the fragment")
        idx = int(b) * 4096 + inblock
        pos_all[at:at + c] = idx
        step = q[at:at + c].astype(np.float32) * np.asarray([int(scales[b]) << 16], dtype=np.uint32).view(np.float32)[0]
        x = (old[idx].astype(np.uint32) << np.uint32(16)).view(np.float32) + step.astype(np.float32)
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        new[idx] = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        at += c
    if n_side:
        if bool((np.diff(side_pos) <= 0).any()) or bool((side_diff == 0).any()) or not bool(np.isin(side_pos, pos_all).all()):
            raise ValueError("the side list is not ascending, carries a zero, or names a position that is not carried")
        new[side_pos] = (old[side_pos].astype(np.int64) + side_diff.astype(np.int64)).astype(np.uint16)
    return new.astype("<u2").tobytes()


def _independent_exact_delta_apply(old_raw: bytes, blob: bytes) -> bytes:
    """This checker's OWN reading of an exact publication delta (no import from the trunk code):
    header "MTXD", u8 version, u8 value bits, 2 pad bytes, u64 numel, u64 n, u64 gap escapes, u64 value
    escapes. Version 1: u8 gaps (255 = next u32 of the side list), i8 differences (-128 = next i16 of
    the side list). Version 2: a bitmap of the changed parameters and 4- or 8-bit differences.
    Returns the bf16 bytes of the state after the delta: old bits plus difference, 16-bit wrapping."""
    import struct as _struct

    magic, version, value_bits, numel, n, n_gap, n_val = _struct.unpack_from("<4sBB2xQQQQ", blob, 0)
    off = _struct.calcsize("<4sBB2xQQQQ")
    if magic == _XD_MAGIC and version == 2:
        # the bitmap layout: one bit per parameter (least significant bit first), then the differences
        # of the marked parameters as i8 (-128 = escape) or as 4-bit two's complement numbers, the low
        # nibble first (-8 = escape), then the i16 side list of the escaped differences
        if 2 * numel != len(old_raw) or value_bits not in (4, 8) or n_gap != 0:
            raise ValueError("exact delta blob does not fit the fragment")
        n_map = (numel + 7) // 8
        n_body = n if value_bits == 8 else (n + 1) // 2
        if len(blob) != off + n_map + n_body + 2 * n_val:
            raise ValueError("exact delta blob does not fit the fragment")
        marks = np.frombuffer(blob, dtype=np.uint8, count=n_map, offset=off)
        where = [8 * int(b) + k for b in np.flatnonzero(marks) for k in range(8) if (int(marks[b]) >> k) & 1] \
            if n <= 4096 else None
        if where is None:
            # the same reading, vectorised: bit k of byte b marks parameter 8 * b + k
            grid = (marks[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1
            where = np.flatnonzero(grid.reshape(-1))
        idx = np.asarray(where, dtype=np.int64)
        if int(idx.size) != n or (n and int(idx[-1]) >= numel):
            raise ValueError("exact delta positions outside the fragment")
        body = np.frombuffer(blob, dtype=np.uint8, count=n_body, offset=off + n_map)
        if value_bits == 8:
            vals = body.astype(np.int8).astype(np.int32)
            escape = -128
        else:
            both = np.stack([body & 15, body >> 4], axis=1).reshape(-1)[:n].astype(np.int32)
            vals = np.where(both >= 8, both - 16, both)
            escape = -8
        side = np.frombuffer(blob, dtype="<i2", count=n_val, offset=off + n_map + n_body).astype(np.int32)
        if int((vals == escape).sum()) != n_val:
            raise ValueError("exact delta side list does not match")
        vals = vals.copy()
        vals[vals == escape] = side
        bits = np.frombuffer(old_raw, dtype="<u2").astype(np.int32)
        bits[idx] = (bits[idx] + vals) & 0xFFFF
        return bits.astype("<u2").tobytes()
    if magic != _XD_MAGIC or version != 1:
        raise ValueError("not an exact delta blob")
    if len(blob) != off + n + 4 * n_gap + n + 2 * n_val or 2 * numel != len(old_raw):
        raise ValueError("exact delta blob does not fit the fragment")
    gaps = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off).astype(np.int64)
    gap_side = np.frombuffer(blob, dtype="<u4", count=n_gap, offset=off + n).astype(np.int64)
    vals = np.frombuffer(blob, dtype=np.int8, count=n, offset=off + n + 4 * n_gap).astype(np.int32)
    val_side = np.frombuffer(blob, dtype="<i2", count=n_val, offset=off + 2 * n + 4 * n_gap).astype(np.int32)
    gaps[gaps == 255] = gap_side
    vals[vals == -128] = val_side
    idx = np.cumsum(gaps) - 1
    if n and (int(gaps.min()) < 1 or int(idx[-1]) >= numel):
        raise ValueError("exact delta positions outside the fragment")
    bits = np.frombuffer(old_raw, dtype="<u2").astype(np.int32)
    bits[idx] = (bits[idx] + vals) & 0xFFFF
    return bits.astype("<u2").tobytes()


def _independent_max_debt_scale(m: np.ndarray, dd: np.ndarray, cap: float, fixed_order: bool = False) -> float:
    """Solve largest lambda in [0, 1] such that ||m + lambda * dd||_2 <= cap.

    `fixed_order` (sealed legacy_trunk_home.outer_arithmetic = 1): the rule the home follows then, restated
    here: the three sums in fixed-order double precision, the cap and the result rounded to single
    precision once. Otherwise this checker's earlier arithmetic."""
    mf = np.asarray(m, dtype=np.float32).reshape(-1)
    df = np.asarray(dd, dtype=np.float32).reshape(-1)
    if fixed_order:
        cap32 = max(0.0, float(np.float32(cap)))
        a, b, mm = _f64_dot(df, df), _f64_dot(mf, df), _f64_dot(mf, mf)
        if math.sqrt(max(0.0, mm + 2.0 * b + a)) <= cap32:
            return 1.0
        if math.sqrt(mm) > cap32:
            return 0.0
        if a <= _F32_TINY:
            return 1.0
        root = (-b + math.sqrt(max(0.0, b * b - a * (mm - cap32 * cap32)))) / a
        return float(np.float32(min(1.0, max(0.0, root))))
    cap = max(0.0, float(cap))
    full = _f64_norm((mf + df).astype(np.float64))
    if full <= cap:
        return 1.0
    m_norm = _f64_norm(mf)
    if m_norm > cap:
        return 0.0
    a = _f64_dot(df, df)
    if a <= _F32_TINY:
        return 1.0
    b = _f64_dot(mf, df)
    c = _f64_dot(mf, mf) - cap * cap
    disc = max(0.0, b * b - a * c)
    root = (-b + math.sqrt(disc)) / a
    return max(0.0, min(1.0, float(root)))


@dataclass
class _StageTracker:
    r0: float = 0.0
    count: int = 0
    frozen: bool = False

    def observe(self, rho: float, warmup: int, track_alpha: float) -> None:
        if not math.isfinite(rho):
            return
        if self.frozen:
            if track_alpha > 0.0:
                self.r0 = self.r0 + float(track_alpha) * (float(rho) - self.r0)
            return
        self.count += 1
        self.r0 = self.r0 + (float(rho) - self.r0) / float(self.count)
        if self.count >= int(warmup):
            self.frozen = True


@dataclass
class _ClassState:
    u: np.ndarray
    stages: dict[str, _StageTracker] = field(default_factory=dict)
    versions: int = 0

    def frozen_r0(self, density: float) -> float | None:
        key = f"{float(density):.6g}"
        st = self.stages.get(key)
        if st is None or not st.frozen:
            return None
        return float(st.r0)

    def observe_rho(self, rho: float, density: float, warmup: int, track_alpha: float) -> None:
        key = f"{float(density):.6g}"
        st = self.stages.get(key)
        if st is None:
            st = _StageTracker()
            self.stages[key] = st
        st.observe(rho, warmup, track_alpha)


class _IndependentFragmentMachine:
    """Standalone pure-NumPy state machine for one trunk fragment."""

    def __init__(
        self,
        *,
        layout: SyntheticFragmentLayout,
        pub_raw: bytes,
        policy: IndependentPolicy,
    ) -> None:
        self.layout = layout
        self.policy = policy
        self.is_router = layout.is_router_fragment
        self.is_router_fp32 = self.is_router and any(
            k.key.endswith("router.qb_beta") or k.key.startswith("qb_beta.") for k in layout.keys
        )
        if self.is_router_fp32:
            self.pub_f32 = np.frombuffer(pub_raw, dtype=np.float32).copy()
        else:
            self.pub_f32 = _bf16_bytes_to_f32(pub_raw)
        self.pub_raw = bytes(pub_raw)
        self.digest = fragment_digest_from_raw_bytes(layout, self.pub_raw, is_fp32=self.is_router_fp32)
        self.residual = np.zeros(layout.numel, dtype=np.float32)
        self.cls_state: dict[str, _ClassState] = {
            c: _ClassState(u=np.zeros(layout.numel, dtype=np.float32))
            for c in layout.classes
            if c in (_CLS_RDA, _CLS_AVG)
        }

    def _router_additive(self, mean_f32: np.ndarray, additive: tuple) -> None:
        """Sealed router_additive: the gate weight keys (``...router.gate.weight``) as an additive update with
        this machine's carry of them; every other key its mean. An fp32 family only."""
        if not self.is_router_fp32:
            raise ValueError("router_additive on a family that is not fp32 on the wire")
        spans = sorted((int(ks.offset), int(ks.numel)) for ks in self.layout.keys if ks.key.endswith("router.gate.weight"))
        carry = getattr(self, "router_carry", None)
        self.pub_f32, self.router_carry = _independent_router_additive(self.pub_f32, mean_f32, spans, carry, additive)
        self.pub_raw = np.ascontiguousarray(self.pub_f32, dtype=np.float32).tobytes()
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=True)

    def step_router_avg(self, snapshots: Sequence[tuple[int, bytes]], gate_bf16: bool = False,
                        additive: tuple | None = None) -> str:
        """Compute equal-weight mean of router snapshots in sorted node_id order. ``gate_bf16`` (the record
        says so: sealed router_gate_bf16): in an fp32 family every key but the quantile beta is published as
        the bf16 value nearest to its mean. ``additive`` (the record says so: sealed router_additive): the
        gate weights as an additive update with a carry."""
        ordered = sorted(snapshots, key=lambda x: int(x[0]))
        if not ordered:
            raise ValueError("empty router_avg cohort")
        acc = np.zeros(self.layout.numel, dtype=np.float32)
        for _nid, raw in ordered:
            _meta, vals = _decode_router_snapshot_raw(raw)
            acc = acc + vals.astype(np.float32, copy=False)
        mean_f32 = acc / np.float32(len(ordered))
        if additive is not None:
            self._router_additive(mean_f32.astype(np.float32, copy=False), additive)
            return self.digest
        if self.is_router_fp32:
            self.pub_f32 = mean_f32.astype(np.float32, copy=True)
            if gate_bf16:
                for ks in self.layout.keys:
                    if not (ks.key.endswith("router.qb_beta") or ks.key.startswith("qb_beta.")):
                        o, n = int(ks.offset), int(ks.numel)
                        self.pub_f32[o:o + n] = _f32_round_bf16_f32(self.pub_f32[o:o + n])[0]
            self.pub_raw = np.ascontiguousarray(self.pub_f32, dtype=np.float32).tobytes()
        else:
            self.pub_f32, self.pub_raw = _f32_round_bf16_f32(mean_f32)
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=self.is_router_fp32)
        return self.digest

    def step_router_avg_guarded(self, snapshots: Sequence[tuple[int, bytes]], baseline, gp,
                                additive: tuple | None = None) -> tuple[str, set[int]]:
        """Router average under the sealed guards over every snapshot the guards screened. Returns
        (digest, node ids the guards keep). ``additive``: as for ``step_router_avg`` (the guarded mean then
        takes the place of the mean)."""
        ordered = sorted(snapshots, key=lambda x: int(x[0]))
        if not ordered:
            raise ValueError("empty router_avg cohort")
        vals = [_decode_router_snapshot_raw(raw)[1].astype(np.float32, copy=False) for _nid, raw in ordered]
        value, kept, norms, shifted = _guard_router_mean(self.pub_f32, vals, baseline, gp)
        keep = {int(ordered[i][0]) for i, ok in enumerate(kept) if ok}
        if value is None:
            return self.digest, keep
        baseline.commit(norms, shifted)
        if additive is not None:
            self._router_additive(value.astype(np.float32, copy=False), additive)
            return self.digest, keep
        if self.is_router_fp32:
            self.pub_f32 = value.astype(np.float32, copy=True)
            self.pub_raw = np.ascontiguousarray(self.pub_f32, dtype=np.float32).tobytes()
        else:
            self.pub_f32, self.pub_raw = _f32_round_bf16_f32(value.astype(np.float32, copy=False))
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=self.is_router_fp32)
        return self.digest, keep

    def step_regular(
        self,
        *,
        version: int,
        contributors: Sequence[dict[str, Any]],
        w_full: float,
        min_cohort_eff: int,
        extra_rda_evidence: Sequence[tuple[float, float]] = (),
        cohort_evidence: Mapping[str, tuple[int, float]] | None = None,
        direct: bool = False,
        grid: tuple[int, int, int | None] | None = None,
        additive: tuple[int, int] | None = None,
        remainder_shift: int = 0,
    ) -> tuple[str, dict[str, float]]:
        """Execute merge + outer + HQ4 publish + bf16 install in pure NumPy.
        ``direct``: the record says its Pub' was rounded directly (sealed publication_direct).

        ``contributors`` is a list of dicts with:
          node_id, weight, per_class_packets (cls -> (fresh_bytes, debt_bytes, g_norm, e_norm)),
          density_env.
        """
        pol = self.policy
        ordered = sorted(contributors, key=lambda x: int(x["node_id"]))
        radial = pol.effective_radial_target()

        # Precompute rda evidence (g_norm > 0 proxy for avg class, exact decoded for rda)
        rda_ev_nodes: list[tuple[float, float]] = []
        for c in ordered:
            rda_pkt = c["packets"].get(_CLS_RDA)
            ev_w = float(c.get("ev_weight", c["weight"]))  # sealed guards: evidence keeps the unguarded weight
            if rda_pkt is not None and float(rda_pkt[2]) > 0.0 and ev_w > 0.0:
                rda_ev_nodes.append((ev_w, float(c.get("density", 0.0))))
        rda_ev_nodes.extend((float(w), float(d)) for w, d in extra_rda_evidence)

        d_total = np.zeros(self.layout.numel, dtype=np.float32)
        s_debt_by_cls: dict[str, float] = {}

        for cls_name in sorted(self.layout.classes):
            if cls_name not in (_CLS_RDA, _CLS_AVG):
                continue
            acc_q = np.zeros(self.layout.numel, dtype=np.float32)
            acc_u = np.zeros(self.layout.numel, dtype=np.float32)
            acc_d = np.zeros(self.layout.numel, dtype=np.float32)
            any_debt = False
            sum_w_all = 0.0
            sum_w_nz = 0.0
            sum_wn = 0.0
            sum_we = 0.0
            sum_wg = 0.0
            n_nonzero = 0
            dens_w: dict[float, float] = {}
            class_numel = sum(ks.numel for ks in self.layout.keys_for_class(cls_name))

            for c in ordered:
                pkt = c["packets"].get(cls_name)
                if pkt is None:
                    continue
                w = float((c.get("cls_weight") or {}).get(cls_name, c["weight"]))  # sealed guards: per-class weight
                if not (math.isfinite(w) and w > 0.0):
                    continue
                fresh_b, debt_b, g_norm, e_norm = pkt
                if debt_b and not pol.debt_lane:
                    debt_b = b""
                f_idx, f_vals, f_dens = _decode_csrc_to_sparse_coords(fresh_b, self.layout, cls_name)
                if cls_name == _CLS_RDA:
                    f_vals = f_vals * np.float32(g_norm)
                else:
                    cls_clip = float((c.get("cls_clip") or {}).get(cls_name, 1.0))  # sealed guards: clip of a raw class
                    if cls_clip < 1.0 - 1e-9:
                        f_vals = f_vals * np.float32(cls_clip)
                sent = _f64_norm(f_vals) if f_vals.size > 0 else 0.0
                d_idx = np.zeros(0, dtype=np.int64)
                d_vals = np.zeros(0, dtype=np.float32)
                if debt_b:
                    d_idx, d_vals, _ = _decode_csrc_to_sparse_coords(debt_b, self.layout, cls_name)
                    debt_ppm = (c.get("cls_debt_ppm") or {}).get(cls_name)   # sealed debt-lane cap (judge_debt_cap)
                    if debt_ppm is not None and d_vals.size > 0:
                        if int(debt_ppm) <= 0:                               # 0: the lane is not folded at all
                            d_idx, d_vals = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
                        elif int(debt_ppm) < 1_000_000:                      # one fp32 multiply per value
                            d_vals = d_vals * np.float32(int(debt_ppm) / 1_000_000.0)
                    if d_vals.size > 0:
                        any_debt = True

                sum_w_all += w
                if g_norm > 0.0:
                    sum_we += w * float(e_norm)
                    sum_wg += w * float(g_norm)
                if not (sent > 0.0) or not math.isfinite(sent):
                    if d_vals.size > 0:
                        acc_d[d_idx] = acc_d[d_idx] + d_vals * np.float32(w)
                    continue
                n_i = float(g_norm) if radial == "raw" else float(sent)
                if math.isfinite(pol.rms_clip):
                    n_i = min(n_i, float(pol.rms_clip) * math.sqrt(float(class_numel)))
                n_nonzero += 1
                sum_w_nz += w
                sum_wn += w * n_i
                dens_w[float(f_dens)] = dens_w.get(float(f_dens), 0.0) + w
                # Sequential fp32 scatter-add in sorted node_id order (matching REDUCTION spec)
                if f_vals.size > 0:
                    acc_q[f_idx] = acc_q[f_idx] + f_vals * np.float32(w)
                    acc_u[f_idx] = acc_u[f_idx] + f_vals * np.float32(w / sent)
                if d_vals.size > 0:
                    acc_d[d_idx] = acc_d[d_idx] + d_vals * np.float32(w)

            if cls_name == _CLS_RDA:
                n_rda, sum_w_rda = n_nonzero, sum_w_nz
            else:
                n_rda = len(rda_ev_nodes)
                sum_w_rda = float(sum(w for w, _ in rda_ev_nodes))
                if cohort_evidence is not None and cls_name in cohort_evidence:
                    # sealed guards: the cohort size and weight behind `mass`, judged by the caller
                    n_rda, sum_w_rda = int(cohort_evidence[cls_name][0]), float(cohort_evidence[cls_name][1])

            if pol.memory_mode == "candidate":
                if w_full <= 0.0:
                    raise ValueError("candidate memory_mode requires w_full > 0")
                mass = min(1.0, sum_w_rda / float(w_full))
            else:
                mass = 1.0

            rho = (sum_we / sum_wg) if sum_wg > 0.0 else math.nan
            amp_max = pol.rda_amp_at(version)
            if dens_w:
                density_used = sorted(dens_w.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                density_used = pol.sensitive_density if cls_name == _CLS_AVG else pol.density_at_step(version * pol.H)

            if n_nonzero == 0:
                F = np.zeros(self.layout.numel, dtype=np.float32)
                F_norm = 0.0
                cancelled = False
            else:
                inv = np.float32(1.0 / sum_w_nz)
                qbar = acc_q * inv
                u_dir = acc_u * inv
                cons = _f64_norm(u_dir)
                qbar_norm = _f64_norm(qbar)
                n_mean = sum_wn / sum_w_nz
                cancelled = False
                if cls_name == _CLS_AVG or pol.merge_rule == "mean" or n_rda < int(min_cohort_eff):
                    F = qbar
                    F_norm = qbar_norm
                    cancelled = (qbar_norm == 0.0)
                elif cons <= _CONS_EPS and qbar_norm > 0.0 and pol.memory_mode == "candidate":
                    F = qbar
                    F_norm = qbar_norm
                elif qbar_norm == 0.0 or cons <= _CONS_EPS:
                    F = np.zeros(self.layout.numel, dtype=np.float32)
                    F_norm = 0.0
                    cancelled = True
                else:
                    if pol.memory_mode == "dd_plain":
                        radius = n_mean
                    elif pol.rda_cap_ref == "qbar":
                        radius = min(n_mean, amp_max * qbar_norm)
                    else:
                        radius = n_mean * min(1.0, amp_max * cons)
                    F = u_dir * np.float32(radius / cons)
                    F_norm = float(radius)

            Dd = (acc_d * np.float32(1.0 / sum_w_all)) if (any_debt and sum_w_all > 0.0) else np.zeros(self.layout.numel, dtype=np.float32)

            # ---- Independent Outer Step ----
            cs = self.cls_state[cls_name]
            u0 = cs.u
            u_norm = _f64_norm(u0)
            dd_norm = _f64_norm(Dd)
            denom = F_norm * u_norm
            cos = 0.0 if denom <= _F32_TINY else max(-1.0, min(1.0, _f64_dot(F, u0) / denom))
            boundary = max(1, int(version))
            progress = 1.0 if pol.ramp_boundaries <= 1 else min(1.0, (boundary - 1) / float(pol.ramp_boundaries - 1))
            sens = float(pol.sensitive_momentum_scale) if cls_name == _CLS_AVG else 1.0
            eta = float(pol.outer_lr)
            candidate_arm = pol.memory_mode == "candidate"
            damping = pol.damping_enabled() and pol.memory_mode != "dd_plain"
            r0 = cs.frozen_r0(density_used) if damping else None

            xs = 0.0
            if pol.memory_mode == "dd_plain":
                mu_eff = float(pol.dd_plain_momentum)
                u_stored = u0
                mom_cap_ratio = 1.0
                debt_cap_ratio = 1.0
                stale_cap_ratio = 1.0
            else:
                gate = min(
                    1.0,
                    max(
                        0.0,
                        (cos - pol.momentum_alignment_floor)
                        / (pol.momentum_alignment_full - pol.momentum_alignment_floor),
                    ),
                )
                if candidate_arm and u_norm == 0.0 and F_norm > 0.0:
                    gate = 1.0
                mu_max = _lin_ramp(pol.momentum_start, pol.momentum_end, progress)
                if pol.memory_mode == "ef_only":
                    mu_max = 0.0
                if pol.outer_momentum_rule == "force_apply_0.9_capped":
                    mu_max = 0.9
                    gate = 1.0
                mu_eff = mu_max * gate * sens
                u_stored = (u0 * np.float32(pol.negative_momentum_decay)) if cos < 0.0 else u0
                mom_cap_ratio = _lin_ramp(pol.momentum_cap_start, pol.momentum_cap_end, progress)
                debt_cap_ratio = _lin_ramp(pol.debt_offer_cap_start, pol.debt_offer_cap_end, progress)
                stale_cap_ratio = _lin_ramp(pol.combined_stale_cap_start, pol.combined_stale_cap_end, progress)

            eff_mass = mass if candidate_arm else 1.0
            if F_norm == 0.0:
                u_new = u_stored * np.float32(mu_eff)
                M = np.zeros_like(F)
                dd_applied = np.zeros_like(F)
                s_debt = 0.0 if dd_norm > 0.0 else 1.0
            else:
                intake = (F * np.float32(eff_mass)) if eff_mass != 1.0 else F
                u_new = (u_stored * np.float32(mu_eff)) + intake
                M = u_new * np.float32(mu_eff)
                dd_applied = Dd.copy()
                if pol.memory_mode == "dd_plain":
                    s_debt = 1.0
                else:
                    cap_mom = F_norm * mom_cap_ratio * sens
                    if damping and r0 is not None and r0 > 0.0 and math.isfinite(rho):
                        xs = min(1.0, max(0.0, (rho - r0) / r0))
                    cap_mom_eff = cap_mom * (1.0 - xs)
                    m_norm = _f64_norm(M)
                    scale_m = min(1.0, cap_mom_eff / max(m_norm, _F32_TINY))
                    if scale_m != 1.0:
                        M = M * np.float32(scale_m)
                        u_new = u_new * np.float32(scale_m)
                    cap_debt = F_norm * debt_cap_ratio * sens
                    if dd_norm > 0.0:
                        s_pre = min(1.0, cap_debt / max(dd_norm, _F32_TINY))
                        if s_pre != 1.0:
                            dd_applied = dd_applied * np.float32(s_pre)
                        cap_stale = F_norm * stale_cap_ratio * sens
                        s_stale = _independent_max_debt_scale(M, dd_applied, cap_stale, fixed_order=pol.outer_arithmetic >= 1)
                        if s_stale != 1.0:
                            dd_applied = dd_applied * np.float32(s_stale)
                        s_debt = s_pre * s_stale
                    else:
                        s_debt = 1.0

            d_exact = (F + dd_applied) * np.float32(eta)
            d_cls = d_exact + (M * np.float32(eta))
            d_total = d_total + d_cls

            cs.u = u_new
            cs.observe_rho(rho, density_used, pol.r0_warmup_versions, pol.r0_track_alpha)
            cs.versions += 1
            s_debt_by_cls[cls_name] = float(s_debt)

        # ---- Independent Publication (Residual + HQ4 + bf16 RNE) ----
        values = d_total.copy()
        if pol.publication_residual:
            values = values + self.residual
        if additive is not None:
            # sealed publication_additive: the record names the rule; this checker's own arithmetic
            part = values
            _bnd = getattr(pol, "aggregate_bounds", None) if (pol.publication_residual and pol.outer_arithmetic >= 1) else None
            if _bnd is not None:
                # The run SEALED its aggregate bounds: the shift is derived here (the home's rule, this
                # checker's arithmetic) and the record's must be that one.
                _hist = getattr(self, "_agg_rms_history", None)
                if _hist is None:
                    _hist = self._agg_rms_history = []
                _derived = derive_remainder_shift(values, d_total, self.residual, self.pub_f32, self.pub_raw, additive,
                                                  _bnd, _hist, _independent_additive_publication)
                if _derived != int(remainder_shift or 0):
                    raise ValueError(
                        f"pub.xadd_remainder_shift: the record says {int(remainder_shift or 0)}, the sealed "
                        f"aggregate bounds give {_derived}")
            if remainder_shift and pol.publication_residual:
                # the home released only a part of the carried remainder in this version (its remainder budget)
                part = additive_values_to_publish(d_total, self.residual, remainder_shift)
            new_f32, new_raw, new_res = _independent_additive_publication(
                self.pub_f32, self.pub_raw, part.astype(np.float32, copy=False), additive,
                step=d_total, carry=(self.residual if pol.publication_residual else None),
                # what was not released stays: the remainder is the FULL intended change minus what moved (and
                # a sealed remainder cap then scales THAT remainder, as the home does after its version)
                remainder_of=(values.astype(np.float32, copy=False) if (remainder_shift and pol.publication_residual) else None))
            if _bnd is not None:
                _rms, _largest = aggregate_displacement(new_f32, self.pub_f32)
                _keep = max(0, int(_bnd[3]) - 1)
                _window = float(sum(([float(x) for x in _hist][-_keep:] if _keep else []))) + _rms
                if _rms > _bnd[0] or _largest > _bnd[1] or _window > _bnd[2]:
                    raise ValueError(
                        f"this version displaces more than the sealed aggregate bounds allow (rms {_rms!r}, largest "
                        f"{_largest!r}, window {_window!r} against {_bnd!r}): an honest home halts such a round")
                _hist.append(_rms)
            if pol.publication_residual:
                self.residual = new_res
            self.pub_f32 = new_f32
            self.pub_raw = new_raw
            self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=False)
            return self.digest, s_debt_by_cls
        if grid is not None:
            # sealed publication_grid: the record names the grid; this checker's own arithmetic
            spans = sorted((int(ks.offset), int(ks.numel)) for c in self.layout.classes for ks in self.layout.keys_for_class(c))
            new_f32, new_raw, new_res = _independent_grid_publication(
                self.pub_f32, self.pub_raw, values.astype(np.float32, copy=False), grid, spans)
            if pol.publication_residual:
                self.residual = new_res
            self.pub_f32 = new_f32
            self.pub_raw = new_raw
            self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=False)
            return self.digest, s_debt_by_cls
        deq = (values.astype(np.float32, copy=False) if direct
               else _independent_hq4_quantize_dequantize(values, self.layout, pol.block_size))
        new_f32_pre = self.pub_f32 + deq
        new_f32, new_raw = _f32_round_bf16_f32(new_f32_pre)
        disp = new_f32 - self.pub_f32
        if pol.publication_residual:
            self.residual = (values - disp).astype(np.float32, copy=False)
        self.pub_f32 = new_f32
        self.pub_raw = new_raw
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=False)
        return self.digest, s_debt_by_cls


def _verify_learner_receipt_signature(
    *,
    run_id: str,
    rcpt: Mapping[str, Any],
) -> tuple[bool, str]:
    """Verify the learner's Ed25519 signature over a signed version receipt."""
    sig_hex = str(rcpt.get("learner_sig_hex", "") or "")
    pub_hex = str(rcpt.get("learner_pubkey_hex", "") or "")
    if not sig_hex or not pub_hex:
        return False, "missing learner_sig_hex or learner_pubkey_hex"
    try:
        from nacl.signing import VerifyKey
        pub = bytes.fromhex(pub_hex)
        sig = bytes.fromhex(sig_hex)
        if len(pub) != 32 or len(sig) != 64:
            return False, "invalid Ed25519 key or signature length"
        body = {
            "run_id": str(rcpt.get("run_id") or run_id),
            "fragment_id": int(rcpt["fragment_id"]),
            "version": int(rcpt["version"]),
            "digest": str(rcpt["digest"]),
            "blob_cid": str(rcpt.get("blob_cid", "")),
            "kind": str(rcpt["kind"]),
            "accepted_offer_ids": sorted(str(x) for x in (rcpt.get("accepted_offer_ids") or ())),
            "learner_node_id": int(rcpt.get("learner_node_id", 0)),
            "learner_pubkey_hex": pub_hex,
        }
        preimage = b"mesh-trunk-learner-receipt-v1\0" + json.dumps(
            body, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        VerifyKey(pub).verify(preimage, sig)
        return True, "ok"
    except Exception as exc:
        return False, f"learner_sig_verify_failed:{exc}"


def _build_offer_compat(**kwargs):
    import inspect
    sig = inspect.signature(build_trunk_offer)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return build_trunk_offer(**filtered)


def _coverage_scheduled(salt: str, fragment_id: int, version: int, node_id: int, strata: int) -> bool:
    """The sealed coverage schedule, written out here on its own (no import from the home's code)."""
    if strata <= 1:
        return True
    text = f"trunk-coverage:{salt}:{int(fragment_id)}:{int(node_id)}"
    cls = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big") % int(strata)
    return (cls + int(version)) % int(strata) == 0


def _coverage_plan(stats: Mapping[str, Any], version: int) -> tuple[int, int]:
    """``(strata, rotation start)`` a record stamps for the round that opens at its version."""
    try:
        strata = int(float(stats.get("cov.m")))
        start = int(float(stats.get("cov.rot")))
    except (AttributeError, TypeError, ValueError):
        return 1, int(version)
    if strata < 1 or not (0 <= start <= int(version) < start + strata):
        return 1, int(version)
    return strata, start


def verify_fleet_independent(
    *,
    genesis_dir: str | Path,
    sealed_policy: Mapping[str, Any] | None,
    records_by_fragment: Mapping[int, Sequence[Any]],
    record_proofs: Mapping[str, Mapping[str, Any]] | None = None,
    submissions: Sequence[Mapping[str, Any]] = (),
    acknowledged_offers: Sequence[Mapping[str, Any]] = (),
    published_blobs: Mapping[tuple[int, int], bytes] | None = None,
    learner_receipts: Sequence[Mapping[str, Any]] = (),
    install_journals: Sequence[Mapping[str, Any]] = (),
    expert_payloads: Sequence[bytes] = (),
    owner_node_ids: Sequence[int] = (),
    replay_fragments: Sequence[int] | None = None,
    require_home_proofs: bool = False,
    require_all_fragments_advancing: bool = False,
    seed: int = 1337,
    update_guards: Mapping[str, Any] | None = None,
    retained_offers: Mapping[str, Mapping[str, Any]] | None = None,
    grant_records: Mapping[str, Mapping[str, Any]] | None = None,
    grant_identities: Mapping[int, str] | None = None,
    span_records: Mapping[str, Mapping[str, Any]] | None = None,
    state_out: dict | None = None,
    initial_states: Mapping[int, Mapping[str, Any]] | None = None,
    require_whole_record_signatures: bool = False,
    served_record_fields: Mapping[str, Any] | None = None,
    require_learner_signatures: bool = False,
    max_unverified_counted_refusals: int | None = None,
    max_unverified_refusal_rate: float | None = None,
    max_unverified_uncounted_refusals: int | None = None,
    ledger_clock_bound_ms: int | None = None,
    reference_verdicts: Sequence[Mapping[str, Any]] | None = None,
    spot_verdicts: Sequence[Mapping[str, Any]] | None = None,
    spot_attestation_view: Any = None,
    attestation: Mapping[str, Any] | None = None,
) -> IndependentOracleReport:
    """Run the fully independent pure-NumPy oracle over a completed simulation run.

    ``attestation``: for a run that seals attestation, what the simulator's checker takes under the same
    name; this checker reads ``class_of_node`` from it (node id -> attestation class, from the committed
    admission records) and judges the sealed debt-lane cap (``update_guards.debt_weight_unattested_ppm``)
    with it. The class CEILINGS are not modelled by this checker (as before this argument existed): it
    judges fragments on several threads and the shared model of the ceilings keeps one cohort's classes in
    one place. None: no classes are known (a run that seals the cap is then reported as not checkable).

    ``max_unverified_counted_refusals``, ``max_unverified_refusal_rate``: the limits on recorded refusals of
    one identity that this checker cannot verify (see the simulator's checker, which shares the model of
    the guards): reported per identity in ``unverified_refusals``; over a limit is a divergence.

    ``require_whole_record_signatures``: every record must come with the home's second signature (the term
    and the whole record by hash). A record whose proof carries one is always checked against it; a failure
    is a divergence when the signature is required or the collector gave the served fields, and is otherwise
    only counted (``home_record_signatures_not_verified``), because this checker may not hold the served form.
    ``require_learner_signatures``: every ACCEPTED offer must be a retained offer that carries its learner's
    node-auth header and envelope, and the signature must verify (see the simulator's checker); a retained
    offer that carries them is always checked.
    ``served_record_fields``: top-level fields a record carries as a relay serves it that the record
    objects given here do not (the binding to the sealed home map); without it that binding is formed from
    the sealed policy when the policy seals the map as fragment=home pairs.
    ``state_out``: when a dict is given it receives, per replayed fragment, the state this checker carries
    after the last version it folded (``u``: class -> momentum, ``residual``, ``pub``, ``digest``): what a
    home's own state must equal bit for bit. The digest of a version covers the published values only.

    ``update_guards``: the run object's sealed block of that name. With it enabled every guard decision
    of every round (who is refused, clip scales, weights, lane norms, cohort evidence) is recomputed here
    from the offers and compared with the record, and the replay folds what was recomputed; the report's
    ``guard_notes`` counts what had to be taken from the record (state that is in no offer and no record).
    ``retained_offers``: offer id -> the offer as the relays hold it (see the simulator's checker); an
    offer given here is judged from those bytes, any other is rebuilt from its ``submissions`` entry.
    ``grant_records``, ``grant_identities``: the data authority's completed-grant records, needed when
    ``enforce_grant_scope`` is sealed (without them such a run is reported as not checkable)."""
    layouts, genesis_digests, man = load_layouts_from_genesis(genesis_dir)
    policy = IndependentPolicy.from_sealed_policy(sealed_policy)
    owner_set = {int(n) for n in owner_node_ids}
    # the class view of the shared guard model is this call's own: never what an earlier call left there
    _ATTESTATION.clear()
    if attestation:
        _ATTESTATION.update({"class_of_node": {int(n): str(c) for n, c in dict(attestation.get("class_of_node") or {}).items()}})
    guard_policy = IndependentGuardPolicy.from_sealed(update_guards)
    guard_accepted: dict[int, dict[int, set[int]]] = {}
    guard_baselines: dict[tuple[int, str], Any] = {}
    guard_ramp_hist: dict[int, list[tuple]] = {}   # node -> (fragment, version, recorded ramp position or -1, home term)
    ack_version = {str(a_["offer_id"]): int(a_["version"]) for a_ in acknowledged_offers if "version" in a_}
    guard_dup_history: dict[tuple[int, str], list] = {}
    guard_notes: dict[str, int] = {}
    retained = {str(k): v for k, v in (retained_offers or {}).items()}
    grant_book = None
    if guard_policy is not None and guard_policy.enforce_grant_scope:
        if grant_records is None:
            from dataclasses import replace as _dc_replace
            guard_policy = _dc_replace(guard_policy, not_modelled=guard_policy.not_modelled + (
                "enforce_grant_scope is sealed and no grant records were given to the checker",))
        else:
            grant_book = IndependentGrantBook(grant_records, grant_identities or {}, guard_policy.tokens_per_step)
    guard_ledger = None
    if guard_policy is not None:
        guard_ledger = GuardStandingLedger(
            guard_policy, verified_grant_reasons=grant_book is not None, replayed_fragments=replay_fragments,
            router_fragments=[f for f, l_ in layouts.items() if l_.is_router_fragment])
        # sealed spot_data_span: both checkers judge span refusals by one rule (mesh/guards/checker_spans.py)
        guard_ledger.span_book = _span_rule.span_book_for(
            update_guards, span_records, grant_records, grant_identities,
            router_fragments=[f for f, l_ in layouts.items() if l_.is_router_fragment])

    run_id = str((sealed_policy or {}).get("run_id") or man.get("run_id") or "")
    home_pubkeys: dict[str, bytes] = {}
    for relay_b, hv in ((sealed_policy or {}).get("home_pubkeys") or {}).items():
        home_pubkeys[str(relay_b)] = bytes.fromhex(hv) if isinstance(hv, str) else bytes(hv)

    sub_by_offer: dict[str, Mapping[str, Any]] = {}
    fault_offers: set[str] = set()
    for s in submissions:
        oid = str(s["offer_id"])
        sub_by_offer[oid] = s
        if str(s.get("fault_mode", "none")) != "none":
            fault_offers.add(oid)

    divergences: list[OracleDivergence] = []

    def _fail(div: OracleDivergence) -> None:
        divergences.append(div)

    if guard_policy is not None:
        for what in guard_policy.not_modelled:
            _fail(OracleDivergence(
                kind="guard_not_modelled", fragment_id=-1, version=0,
                expected="a sealed guard setting this checker can judge", actual=what,
                detail="the run cannot be judged exactly with this setting sealed",
            ))
    ledger_index = build_recorded_ledger_index(
        guard_policy, update_guards, records_by_fragment, sorted(layouts), record_proofs, _fail, spot_verdicts=spot_verdicts,
        spot_attestation_view=spot_attestation_view)

    authoritative_digests: dict[tuple[int, int], str] = {
        (int(fid), 0): str(dig) for fid, dig in genesis_digests.items()
    }
    authoritative_records: dict[tuple[int, int], Any] = {}

    versions_checked = 0
    updates_checked = 0
    noops_checked = 0
    accepted_offers_checked = 0
    fault_offers_accepted = 0
    home_proofs_verified = 0
    home_record_signatures_verified = 0
    home_record_signatures_not_verified = 0
    per_fragment: dict[int, dict[str, Any]] = {}

    operator_resume = _OperatorResume((sealed_policy or {}).get("halt_resume_pubkey"), run_id,
                                      pause_sealed=(sealed_policy or {}).get("operator_pause") is True)
    if operator_resume.key_error:
        _fail(OracleDivergence(kind="halt_resume_pubkey_unreadable", fragment_id=-1, version=0,
                               expected="legacy_trunk_home.halt_resume_pubkey: 32 bytes as hex", actual=operator_resume.key_error))

    # 1. Chain integrity, home signatures, contributor cross-check against learner submissions
    for fid in sorted(layouts):
        lay = layouts[fid]
        recs = sorted(records_by_fragment.get(fid, ()), key=lambda r: int(r.version))
        expected_prev = genesis_digests[fid]
        expected_v = 1
        frag_updates = 0
        frag_noops = 0
        frag_admitted = 0
        operator_resume.next_fragment()

        for rec in recs:
            v = int(rec.version)
            versions_checked += 1
            authoritative_records[(fid, v)] = rec
            if v != expected_v:
                _fail(OracleDivergence(
                    kind="version_gap_or_misorder",
                    fragment_id=fid, version=v,
                    expected=f"v={expected_v}", actual=f"v={v}",
                ))
            if str(rec.prev_digest) != expected_prev:
                _fail(OracleDivergence(
                    kind="prev_digest_chain_break",
                    fragment_id=fid, version=v,
                    expected=expected_prev, actual=str(rec.prev_digest),
                ))

            # Home Ed25519 signature check
            pkey = f"{fid}:{v}"
            proof = (record_proofs or {}).get(pkey)
            if proof is not None and home_pubkeys:
                ok_sig, why_sig = _verify_home_record_proof(
                    run_id=run_id,
                    run_epoch=int(rec.run_epoch),
                    fragment_id=fid,
                    version=v,
                    prev_digest=str(rec.prev_digest),
                    digest=str(rec.digest),
                    blob_cid=str(rec.blob_cid),
                    kind=str(rec.kind),
                    proof=proof,
                    home_pubkeys=home_pubkeys,
                )
                if ok_sig:
                    home_proofs_verified += 1
                else:
                    _fail(OracleDivergence(
                        kind="invalid_home_signature",
                        fragment_id=fid, version=v,
                        expected="valid Ed25519 home signature", actual=why_sig,
                    ))
            elif require_home_proofs and home_pubkeys:
                _fail(OracleDivergence(
                    kind="missing_home_signature",
                    fragment_id=fid, version=v,
                    expected=f"home signature for {pkey}", actual="absent",
                ))

            # the home's second signature: the term and the whole record (every field a relay could alter)
            if proof is not None and home_pubkeys and proof.get("term_sig_hex") not in (None, ""):
                rec_served = dict(rec.to_dict() if hasattr(rec, "to_dict") else rec)
                rec_served.update(served_record_fields or {})
                ok_whole, why_whole = _verify_home_whole_record_proof(
                    run_id=run_id, record=rec_served, proof=proof, home_pubkeys=home_pubkeys)
                if not ok_whole and "home_map_digest" not in rec_served:
                    # the record object does not carry the served record's binding to the sealed home map
                    map_digest = _sealed_home_map_digest(sealed_policy, int(rec.run_epoch))
                    if map_digest is not None:
                        ok_whole, why_whole = _verify_home_whole_record_proof(
                            run_id=run_id, record={**rec_served, "home_map_digest": map_digest},
                            proof=proof, home_pubkeys=home_pubkeys)
                if ok_whole:
                    home_record_signatures_verified += 1
                elif require_whole_record_signatures or served_record_fields is not None:
                    _fail(OracleDivergence(
                        kind="invalid_home_record_signature", fragment_id=fid, version=v,
                        expected="the home's signature over the term and the whole record as given to this checker",
                        actual=why_whole,
                    ))
                else:
                    # Not required, and the collector did not say what a served record carries beside the
                    # record object: this checker may simply not hold the form the home signed (a run with
                    # dynamic homes binds its records to a home map no sealed key spells out). Counted, not
                    # judged; a caller that needs the answer requires the signature.
                    home_record_signatures_not_verified += 1
            elif require_whole_record_signatures and home_pubkeys:
                _fail(OracleDivergence(
                    kind="missing_home_record_signature", fragment_id=fid, version=v,
                    expected=f"a proof for {pkey} that covers the term and the whole record", actual="absent",
                ))

            # Sealed halt_resume_pubkey (this checker's own reading; see _OperatorResume).
            for _kind, _expected, _actual in operator_resume.judge(rec, fid, v):
                _fail(OracleDivergence(kind=_kind, fragment_id=fid, version=v, expected=_expected, actual=_actual))

            if rec.kind == _KIND_UPDATE:
                updates_checked += 1
                frag_updates += 1
            else:
                noops_checked += 1
                frag_noops += 1

            seen_nodes: set[int] = set()
            rec_pins = {k.split(".merge.guard.pins")[0] for k, v_ in (rec.stats.items() if isinstance(rec.stats, Mapping) else ())
                        if k.endswith(".merge.guard.pins") and float(v_ or 0.0) == 1.0}
            for c in rec.contributors:
                if guard_ledger is not None:
                    kind_c = guard_reason_kind(c.disposition) if c.disposition != _ACCEPTED else ""
                    guard_note_row(
                        guard_ledger, update_guards, guard_policy, fragment_id=fid, record=rec, row=c, retained=retained,
                        offer_version=ack_version.get(str(c.offer_id)),
                        reproduced=(kind_c in _GUARD_INTAKE_REPRODUCIBLE and str(c.offer_id) in retained
                                    and guard_intake_refusal_reproduced(update_guards, kind_c, dict(retained[str(c.offer_id)], c_tokens=int(c.c_tokens)))),
                        grant_book=grant_book, layout=layouts.get(fid), fail=_fail, run_id=run_id)
                if c.disposition != _ACCEPTED:
                    continue
                nid = int(c.node_id)
                oid = str(c.offer_id)
                accepted_offers_checked += 1
                frag_admitted += 1
                _empty_acc = bool(
                    guard_policy is not None and guard_policy.zero_fresh_guarded
                    and _accepted_row_is_empty(c)
                )
                if guard_policy is not None and rec.kind == _KIND_UPDATE and not _empty_acc:
                    guard_accepted.setdefault(nid, {}).setdefault(fid, set()).add(v)
                    # every accepted non-empty round raises the home's count for the identity, a router round too
                    # (it records no position: -1, lower than any)
                    pos_h = -1
                    for cls_p in sorted(rec_pins):
                        pc_h = (c.per_class or {}).get(cls_p)
                        if pc_h is not None:
                            pos_h = int(pc_h["guard_ramp_rounds"]) if "guard_ramp_rounds" in pc_h else int(guard_policy.young_ramp_rounds)
                            break
                    guard_ramp_hist.setdefault(nid, []).append((fid, v, pos_h, int(getattr(rec, "term", 0) or 0)))
                if nid in seen_nodes:
                    _fail(OracleDivergence(
                        kind="duplicate_contributor",
                        fragment_id=fid, version=v,
                        expected="unique node_id per round", actual=f"duplicate node_id={nid}",
                        offer_id=oid, node_id=nid,
                    ))
                seen_nodes.add(nid)
                if oid in fault_offers:
                    fault_offers_accepted += 1
                    _fail(OracleDivergence(
                        kind="fault_offer_accepted",
                        fragment_id=fid, version=v,
                        expected="rejected", actual="accepted",
                        offer_id=oid, node_id=nid,
                        detail=f"fault offer {oid} ({sub_by_offer[oid].get('fault_mode')}) accepted",
                    ))
                sub = sub_by_offer.get(oid)
                _init_v = int(((initial_states or {}).get(int(fid)) or {}).get("version", 0) or 0)
                if sub is None and (oid in retained or v <= _init_v):
                    pass                                   # judged from the bytes the relays hold (or verified before resume_v)
                elif sub is None:
                    _fail(OracleDivergence(
                        kind="unknown_accepted_offer",
                        fragment_id=fid, version=v,
                        expected="offer present in learner submission log", actual=oid,
                        offer_id=oid, node_id=nid,
                    ))
                else:
                    if int(sub["fragment_id"]) != fid or int(sub["node_id"]) != nid or int(sub["incarnation"]) != int(c.incarnation):
                        _fail(OracleDivergence(
                            kind="submission_identity_mismatch",
                            fragment_id=fid, version=v,
                            expected=f"f={sub['fragment_id']} n={sub['node_id']} inc={sub['incarnation']}",
                            actual=f"f={fid} n={nid} inc={c.incarnation}",
                            offer_id=oid, node_id=nid,
                        ))
                    if "c_steps" in sub and int(sub["c_steps"]) != int(c.c_steps):
                        _fail(OracleDivergence(
                            kind="submission_steps_mismatch",
                            fragment_id=fid, version=v,
                            expected=str(sub["c_steps"]), actual=str(c.c_steps),
                            offer_id=oid, node_id=nid,
                        ))
                    if "c_tokens" in sub and int(sub["c_tokens"]) != int(c.c_tokens):
                        _fail(OracleDivergence(
                            kind="submission_tokens_mismatch",
                            fragment_id=fid, version=v,
                            expected=str(sub["c_tokens"]), actual=str(c.c_tokens),
                            offer_id=oid, node_id=nid,
                        ))
                    if not lay.is_router_fragment and rec.kind == _KIND_UPDATE:
                        role_w = 1.0 if (nid in owner_set or bool(sub.get("is_owner"))) else float(policy.learner_weight)
                        exp_w = _spec_contributor_weight(
                            int(sub.get("c_tokens", c.c_tokens)),
                            int(sub.get("c_steps", c.c_steps)),
                            role_w,
                            policy.weight_quality_exp,
                        )
                        if guard_policy is not None:
                            # the guards only ever lower a weight; the exact value is recomputed in the replay
                            weight_bad = not (0.0 < float(c.weight) <= exp_w * (1.0 + 1e-6) + 1e-6)
                        else:
                            weight_bad = abs(float(c.weight) - exp_w) > max(1e-6, 1e-6 * abs(exp_w))
                        if weight_bad:
                            _fail(OracleDivergence(
                                kind="contributor_weight_mismatch",
                                fragment_id=fid, version=v,
                                expected=f"{exp_w:.6f}", actual=f"{float(c.weight):.6f}",
                                offer_id=oid, node_id=nid,
                            ))

            expected_prev = str(rec.digest)
            authoritative_digests[(fid, v)] = str(rec.digest)
            expected_v = v + 1

        per_fragment[fid] = {
            "classes": list(lay.classes),
            "numel": int(lay.numel),
            "max_version": int(recs[-1].version) if recs else 0,
            "updates": frag_updates,
            "noops": frag_noops,
            "admitted_offers": frag_admitted,
            "replay_ok": False,
        }

    # 2. Cross-check learners' signed receipts against home records and index
    # verified receipt round membership so Step 3 takes cohort membership from
    # learners' SIGNED receipts whenever available (Item 4 / F2).
    learner_receipts_checked = 0
    receipt_membership: dict[tuple[int, int], list[str]] = {}
    for rcpt in learner_receipts:
        learner_receipts_checked += 1
        fid = int(rcpt["fragment_id"])
        v = int(rcpt["version"])
        rec = authoritative_records.get((fid, v))
        if rec is None:
            _fail(OracleDivergence(
                kind="receipt_missing_from_home",
                fragment_id=fid, version=v,
                expected="record present on relay/home", actual="absent",
            ))
            continue
        if rcpt.get("learner_sig_hex") or rcpt.get("learner_pubkey_hex"):
            ok_lsig, why_lsig = _verify_learner_receipt_signature(run_id=run_id, rcpt=rcpt)
            if not ok_lsig:
                _fail(OracleDivergence(
                    kind="invalid_learner_receipt_self_signature",
                    fragment_id=fid, version=v,
                    expected="valid Ed25519 learner receipt signature", actual=why_lsig,
                ))
                continue
        if str(rcpt.get("digest", "")) != str(rec.digest) or str(rcpt.get("blob_cid", "")) != str(rec.blob_cid):
            _fail(OracleDivergence(
                kind="receipt_digest_mismatch",
                fragment_id=fid, version=v,
                expected=f"{rec.digest}|{rec.blob_cid}",
                actual=f"{rcpt.get('digest')}|{rcpt.get('blob_cid')}",
            ))
        rcpt_oids = sorted(str(x) for x in (rcpt.get("accepted_offer_ids") or ()))
        home_oids = sorted(str(c.offer_id) for c in rec.contributors if c.disposition == _ACCEPTED)
        if rcpt_oids != home_oids:
            _fail(OracleDivergence(
                kind="receipt_contributors_mismatch",
                fragment_id=fid, version=v,
                expected=json.dumps(home_oids), actual=json.dumps(rcpt_oids),
            ))
        rproof = rcpt.get("proof")
        if isinstance(rproof, Mapping) and home_pubkeys:
            ok_sig, why_sig = _verify_home_record_proof(
                run_id=run_id,
                run_epoch=int(rec.run_epoch),
                fragment_id=fid,
                version=v,
                prev_digest=str(rec.prev_digest),
                digest=str(rec.digest),
                blob_cid=str(rec.blob_cid),
                kind=str(rec.kind),
                proof=rproof,
                home_pubkeys=home_pubkeys,
            )
            if not ok_sig:
                _fail(OracleDivergence(
                    kind="invalid_learner_receipt_signature",
                    fragment_id=fid, version=v,
                    expected="valid Ed25519 home signature", actual=why_sig,
                ))
            elif (record_proofs is None) or (f"{fid}:{v}" not in record_proofs):
                home_proofs_verified += 1
        receipt_membership.setdefault((fid, v), rcpt_oids)

    # 2b. Sealed coverage schedule (TRUNK_COVERAGE.md), recomputed here from the records alone:
    #     each round ran on the plan the record before it stamped (one stratum at genesis or
    #     after an unstamped record); a rotation keeps its strata count and start until its
    #     last round and the next one starts exactly there; nobody was merged outside its turn
    #     (the turn is recomputed with the digest of the rotation's first version as salt).
    coverage_rounds_checked = 0
    coverage_rows_checked = 0
    coverage_rounds_without_salt = 0
    coverage_ns_in_class = 0
    coverage_ns_out_of_class = 0
    for cfid in sorted(records_by_fragment):
        recs_sorted = sorted(records_by_fragment[cfid], key=lambda r: int(r.version))
        digest_of = {0: str(genesis_digests.get(int(cfid), ""))}
        for rec in recs_sorted:
            digest_of[int(rec.version)] = str(rec.digest)
        plan = (1, 0)                         # of the round at base version 0
        expect_version = 1
        for rec in recs_sorted:
            rstats = rec.stats if isinstance(getattr(rec, "stats", None), Mapping) else {}
            v = int(rec.version)
            contiguous = (v == expect_version)
            expect_version = v + 1
            next_plan = _coverage_plan(rstats, v)
            if "cov.m_round" not in rstats:
                plan = next_plan
                continue
            strata = int(float(rstats["cov.m_round"]))
            start = int(float(rstats.get("cov.rot_round", v - 1)))
            coverage_rounds_checked += 1
            if v == 1 and start == 0:
                plan = (strata, 0)            # the genesis rotation's strata count is sealed, not stamped
            if contiguous and (strata, start) != plan:
                _fail(OracleDivergence(
                    kind="coverage_strata_not_as_stamped", fragment_id=int(cfid), version=v,
                    expected=f"strata {plan[0]} from version {plan[1]}", actual=f"strata {strata} from version {start}",
                ))
            if v < start + strata:
                # the rotation goes on unchanged, or the home cuts it and starts the next one here
                rule_ok = next_plan == (strata, start) or next_plan[1] == v
            else:
                rule_ok = next_plan[1] == v                     # the next rotation starts exactly here
            if not rule_ok:
                _fail(OracleDivergence(
                    kind="coverage_rotation_rule_broken", fragment_id=int(cfid), version=v,
                    expected=(f"strata {strata} from version {start}, or a rotation starting at version {v}"
                              if v < start + strata else f"a rotation starting at version {v}"),
                    actual=f"strata {next_plan[0]} from version {next_plan[1]}",
                ))
            salt = digest_of.get(start)
            if strata > 1 and not salt:
                coverage_rounds_without_salt += 1
            else:
                for c in rec.contributors:
                    coverage_rows_checked += 1
                    if str(c.disposition).endswith("not_scheduled") and int(c.node_id) not in owner_set:
                        if strata <= 1 or _coverage_scheduled(str(salt), int(cfid), v - 1, int(c.node_id), strata):
                            coverage_ns_in_class += 1
                        else:
                            coverage_ns_out_of_class += 1
                    if c.disposition != _ACCEPTED or int(c.node_id) in owner_set:
                        continue
                    if not _coverage_scheduled(str(salt), int(cfid), v - 1, int(c.node_id), strata):
                        _fail(OracleDivergence(
                            kind="coverage_merged_out_of_turn", fragment_id=int(cfid), version=v,
                            expected="scheduled learner", actual="not scheduled",
                            offer_id=str(c.offer_id), node_id=int(c.node_id),
                        ))
            plan = next_plan

    # 3. Independent pure-NumPy replay from genesis pub_XXX.bf16 (parallel across fragments)
    target_replay = (
        sorted(set(int(f) for f in replay_fragments if int(f) in layouts))
        if replay_fragments is not None
        else sorted(layouts)
    )
    replay_verified = 0
    gdir = Path(genesis_dir)
    pub_files = man.get("pub_files") or {}

    exact_delta_blobs_seen = [0]
    additive_blobs_seen = [0]
    compressed_blobs_seen = [0]
    guard_notes_by_fragment: dict[int, dict[str, int]] = {}

    learner_sig_by_fragment: dict[int, dict[str, set]] = {}

    def _replay_one_fragment(fid: int) -> tuple[int, bool, int, list[OracleDivergence]]:
        local_divs: list[OracleDivergence] = []
        local_notes = guard_notes_by_fragment.setdefault(int(fid), {})
        recs = sorted(records_by_fragment.get(fid, ()), key=lambda r: int(r.version))
        if not recs:
            return fid, False, 0, local_divs
        lay = layouts[fid]
        init_st = (initial_states or {}).get(int(fid))
        resume_v = 0
        if init_st is not None:
            resume_v = int(init_st.get("version", 0) or 0)
            init_pub_raw = bytes(init_st["pub_raw"])
            init_digest = str(init_st["digest"])
            machine = _IndependentFragmentMachine(layout=lay, pub_raw=init_pub_raw, policy=policy)
            if resume_v < 1 or resume_v > len(recs) or str(recs[resume_v - 1].digest) != init_digest or machine.digest != init_digest:
                local_divs.append(OracleDivergence(
                    kind="verified_state_tampered",
                    fragment_id=fid, version=resume_v,
                    expected=(str(recs[resume_v - 1].digest) if 1 <= resume_v <= len(recs) else "valid resume version"),
                    actual=f"state_digest={machine.digest} meta_digest={init_digest}",
                ))
                return fid, False, 0, local_divs
            machine.residual = np.array(init_st["residual"], dtype=np.float32, copy=True)
            init_u = init_st.get("u") or {}
            init_cls_meta = init_st.get("cls_meta") or {}
            for c_name, cs_ in getattr(machine, "cls_state", {}).items():
                if c_name in init_u:
                    cs_.u = np.array(init_u[c_name], dtype=np.float32, copy=True)
                cm = init_cls_meta.get(c_name)
                if isinstance(cm, Mapping):
                    cs_.versions = int(cm.get("versions", 0) or 0)
                    stages_raw = cm.get("stages") or {}
                    if isinstance(stages_raw, Mapping):
                        cs_.stages = {
                            str(sk): _StageTracker(
                                r0=float(sv.get("r0", 0.0)),
                                count=int(sv.get("count", 0)),
                                frozen=bool(sv.get("frozen", False)),
                            )
                            for sk, sv in stages_raw.items()
                            if isinstance(sv, Mapping)
                        }
            if init_st.get("router_carry") is not None:
                machine.router_carry = np.array(init_st["router_carry"], dtype=np.float32, copy=True)
            if guard_policy is not None:
                for cls_name, gb in (init_st.get("guard_baselines") or {}).items():
                    bl = _GuardNormBaseline(guard_policy, float(gb.get("sealed_prior", guard_policy.norm_prior(cls_name))))
                    bl.anchor = gb.get("anchor")
                    bl.hist = [float(x) for x in (gb.get("hist") or ())]
                    bl.maxlen = int(gb.get("maxlen", bl.maxlen))
                    bl.not_modelled = str(gb.get("not_modelled", ""))
                    bl.consecutive_all_refused = int(gb.get("consecutive_all_refused", 0))
                    guard_baselines[(fid, str(cls_name))] = bl
                for cls_name, dh in (init_st.get("guard_dup_history") or {}).items():
                    guard_dup_history[(fid, str(cls_name))] = [
                        (int(r_id), {bytes.fromhex(str(dhx)): int(nid) for dhx, nid in entries})
                        for r_id, entries in (dh or ())
                    ]
        else:
            pub_path = gdir / str(pub_files.get(str(fid), f"pub_{fid:03d}.bf16"))
            machine = _IndependentFragmentMachine(layout=lay, pub_raw=pub_path.read_bytes(), policy=policy)
            if machine.digest != genesis_digests[fid]:
                local_divs.append(OracleDivergence(
                    kind="genesis_digest_mismatch",
                    fragment_id=fid, version=0,
                    expected=genesis_digests[fid], actual=machine.digest,
                ))
                return fid, False, 0, local_divs

        frag_ok = True
        merged_debt_offers: set[str] = set(str(x) for x in ((init_st or {}).get("merged_debt_offers") or ()))
        for rec in recs:
            v = int(rec.version)
            if v <= resume_v:
                continue
            grant_cited: dict[str, str] = {}

            def _row_of(oid: str, c: Any, accepted: bool) -> dict[str, Any] | None:
                """One offer of the cohort as sent: from the bytes the relays hold when given, else rebuilt
                from the learner's submission entry. None when it cannot be had (a divergence is recorded
                when the bytes are not the ones the offer names)."""
                kept = retained.get(oid)
                sub = sub_by_offer.get(oid)
                pkt_map: dict[str, tuple[bytes, bytes, float, float]] = {}
                if accepted and kept is not None and kept.get("auth") is not None:
                    # the learner's own signature on the offer as the relays hold it (the simulator's checker's rule)
                    ok_l, why_l = _verify_learner_offer_signature(run_id=run_id, fragment_id=fid, offer_id=oid, kept=kept)
                    if ok_l:
                        learner_sig_by_fragment.setdefault(int(fid), {}).setdefault(why_l, set()).add(oid)
                    else:
                        local_divs.append(OracleDivergence(
                            kind="invalid_learner_signature", fragment_id=fid, version=v,
                            expected="the learner's signature over this offer as the relays hold it", actual=why_l,
                            offer_id=oid, node_id=int(kept.get("node_id", 0)),
                        ))
                elif accepted and require_learner_signatures:
                    local_divs.append(OracleDivergence(
                        kind="missing_learner_signature", fragment_id=fid, version=v,
                        expected="the accepted offer retained with its learner's node-auth header", actual="absent",
                        offer_id=oid, node_id=int(c.node_id if c is not None else 0),
                    ))
                if kept is not None:
                    for cls_name, lane in (kept.get("lanes") or {}).items():
                        fb, db = bytes(lane.get("fresh") or b""), bytes(lane.get("debt") or b"")
                        for what, raw in (("fresh", fb), ("debt", db)):
                            want = lane.get(what + "_cid")
                            if want and raw and _cid_of(raw) != str(want):
                                local_divs.append(OracleDivergence(
                                    kind="retained_offer_cid_mismatch", fragment_id=fid, version=v,
                                    expected=str(want), actual=_cid_of(raw), offer_id=oid,
                                    node_id=int(kept.get("node_id", 0)),
                                ))
                                return None
                        if db:
                            merged_debt_offers.add(oid)
                        pkt_map[str(cls_name)] = (fb, db, float(lane.get("g_norm", 0.0)), float(lane.get("e_norm", 0.0)))
                    info = {"node_id": int(kept.get("node_id", c.node_id if c is not None else 0)),
                            "c_tokens": int(kept.get("c_tokens", c.c_tokens if c is not None else 1)),
                            "c_steps": int(kept.get("c_steps", c.c_steps if c is not None else 1)),
                            "density": float(kept.get("density", 0.125)), "is_owner": bool(kept.get("is_owner", False)),
                            "grant_ids": tuple(kept.get("grant_ids") or ())}
                elif sub is None:
                    return None
                else:
                    rebuilt = _build_offer_compat(
                        seed=int(sub.get("seed", seed)),
                        participant_id=str(sub["participant_id"]),
                        node_id=int(sub["node_id"]),
                        incarnation=int(sub["incarnation"]),
                        step=int(sub["step"]),
                        layout=lay,
                        run_epoch=int(rec.run_epoch),
                        term=int(sub.get("term", rec.term)),
                        version=int(sub["version"]),
                        base_digest=str(sub.get("base_digest", rec.prev_digest)),
                        steps_in_window=int(sub.get("c_steps", c.c_steps if c is not None else 1)),
                        tokens_in_window=int(sub.get("c_tokens", c.c_tokens if c is not None else 1)),
                        density=float(sub.get("density", 0.125)),
                        debt_density_ratio=float(sub.get("debt_density_ratio", 0.0)),
                        step_s=float(sub.get("step_s", c.step_s if c is not None else 0.5)),
                        density_epoch=int(sub.get("density_epoch", -1)),
                        nominal_tokens_per_step=int(sub.get("nominal_tokens_per_step", 0)),
                        nominal_sequence=int(sub.get("nominal_sequence", 0)),
                        canonical=bool(sub.get("canonical", False)),
                    )
                    for lp in rebuilt.envelope.lanes:
                        fb = rebuilt.packets.get((lp.cls, "fresh"), b"")
                        db = rebuilt.packets.get((lp.cls, "debt"), b"")
                        exp_lc = (sub.get("lane_cids") or {}).get(lp.cls) or {}
                        if exp_lc.get("fresh") and _cid_of(fb) != exp_lc["fresh"]:
                            local_divs.append(OracleDivergence(
                                kind="packet_reconstruct_cid_mismatch",
                                fragment_id=fid, version=v,
                                expected=str(exp_lc["fresh"]), actual=_cid_of(fb),
                                offer_id=oid, node_id=int(sub["node_id"]),
                            ))
                            return None
                        if exp_lc.get("debt") and _cid_of(db) != exp_lc["debt"]:
                            local_divs.append(OracleDivergence(
                                kind="packet_reconstruct_debt_cid_mismatch",
                                fragment_id=fid, version=v,
                                expected=str(exp_lc["debt"]), actual=_cid_of(db),
                                offer_id=oid, node_id=int(sub["node_id"]),
                            ))
                            return None
                        if db and accepted:
                            merged_debt_offers.add(oid)
                        pkt_map[lp.cls] = (fb, db, float(lp.g_norm), float(lp.e_norm))
                    info = {"node_id": int(sub["node_id"]),
                            "c_tokens": int(sub.get("c_tokens", c.c_tokens if c is not None else 1)),
                            "c_steps": int(sub.get("c_steps", c.c_steps if c is not None else 1)),
                            "density": float(sub.get("density", 0.125)), "is_owner": bool(sub.get("is_owner", False)),
                            "grant_ids": tuple(sub.get("grant_ids") or ())}
                role_w = 1.0 if (info["node_id"] in owner_set or info["is_owner"]) else float(policy.learner_weight)
                w_i = _spec_contributor_weight(info["c_tokens"], info["c_steps"], role_w, policy.weight_quality_exp)
                row = {
                    "node_id": info["node_id"], "offer_id": oid, "weight": w_i, "w0": w_i, "density": info["density"],
                    "packets": pkt_map, "accepted": accepted,
                    "rec_reason": (guard_reason_of(c.disposition) if (c is not None and not accepted) else ""),
                    "rec_weight": float(c.weight) if c is not None else 0.0,
                    "rec_per_class": (c.per_class if c is not None else {}), "grant_refusal": "", "grant_order": 0,
                }
                if grant_book is not None:
                    why, a_tok, a_steps, order = grant_book.judge(
                        info["node_id"], fid, info["grant_ids"], info["c_tokens"], info["c_steps"], grant_cited, oid)
                    if row["rec_reason"].startswith("guard_retry_") and guard_reason_kind(row["rec_reason"]) in _GUARD_RETRY_RECOMPUTED \
                            and guard_reason_kind(why) != guard_reason_kind(row["rec_reason"]):
                        if not (guard_reason_kind(row["rec_reason"]) == "guard_retry_grant_record_absent"
                                and _grant_absent_explained_by_retention(update_guards, rec, info["grant_ids"], grant_book)):
                            # a retry refusal whose cause is in the offer or in the data authority's records must have it
                            local_divs.append(OracleDivergence(
                                kind="guard_grant_mismatch", fragment_id=fid, version=v,
                                expected=(why or "the offer's grants are in the data authority's records"),
                                actual=row["rec_reason"], offer_id=oid, node_id=info["node_id"],
                            ))
                    if why.startswith("guard_retry_"):
                        if not row["rec_reason"].startswith("guard_retry_") and not _quarantine_preceded_grant_check(guard_policy, row["rec_reason"]):
                            local_divs.append(OracleDivergence(
                                kind="guard_grant_mismatch", fragment_id=fid, version=v, expected=why,
                                actual=("accepted" if accepted else row["rec_reason"]), offer_id=oid, node_id=info["node_id"],
                            ))
                    elif why:
                        row["grant_refusal"], row["grant_at_intake"] = why, (a_tok == 0)
                    else:
                        w_i = _spec_contributor_weight(a_tok, a_steps, role_w, policy.weight_quality_exp)
                        w_claim = _spec_contributor_weight(info["c_tokens"], max(1, info["c_steps"]), 1.0, 1.0)
                        w_auth = _spec_contributor_weight(a_tok, max(1, a_steps), 1.0, 1.0)
                        if w_claim > 0.0 and w_auth < w_claim:
                            w_i = w_i * (w_auth / w_claim)
                        row["weight"] = row["w0"] = w_i
                        row["grant_order"], row["grant_ids"] = order, tuple(info["grant_ids"])
                return row


            if guard_policy is not None and guard_ledger is not None and not lay.is_router_fragment:
                # refused when it arrived, for a reason in the offer's own numbers: recomputed here
                for c in rec.contributors:
                    kind_r = guard_reason_kind(c.disposition)
                    if c.disposition == _ACCEPTED or kind_r not in _GUARD_INTAKE_RECOMPUTED or not guard_ledger.is_verified_kind(kind_r, fid):
                        continue
                    row_i = _row_of(str(c.offer_id), c, False)
                    if row_i is None:
                        local_divs.append(OracleDivergence(
                            kind="guard_refusal_not_checkable", fragment_id=fid, version=v,
                            expected="the refused offer's bytes (retained by the relays or rebuilt)", actual="absent",
                            offer_id=str(c.offer_id), node_id=int(c.node_id)))
                    elif not _guard_intake_refusal_holds(guard_policy, lay, kind_r, row_i["packets"], int(c.c_steps)):
                        local_divs.append(OracleDivergence(
                            kind="guard_unexpected_reject", fragment_id=fid, version=v,
                            expected="admitted: the offer is inside the sealed bound this refusal names",
                            actual=f"refused: {guard_reason_of(c.disposition)}", offer_id=str(c.offer_id), node_id=int(c.node_id)))
                    else:
                        local_notes["refusals_at_arrival_recomputed"] = local_notes.get("refusals_at_arrival_recomputed", 0) + 1
            if rec.kind != _KIND_UPDATE:
                # Verify NOOP records rather than skipping them (Review F2):
                # digest must stay equal to machine.digest, blob_cid must be empty.
                if str(rec.digest) != machine.digest:
                    frag_ok = False
                    local_divs.append(OracleDivergence(
                        kind="noop_digest_changed",
                        fragment_id=fid, version=v,
                        expected=machine.digest, actual=str(rec.digest),
                    ))
                    break
                if str(rec.blob_cid or ""):
                    frag_ok = False
                    local_divs.append(OracleDivergence(
                        kind="noop_blob_unexpected",
                        fragment_id=fid, version=v,
                        expected="", actual=str(rec.blob_cid),
                    ))
                    break
                if guard_policy is not None and not guard_policy.not_modelled:
                    # a guarded NOOP: when every offer of a class was refused for its norm the running bound
                    # counts the round towards its recovery; a router NOOP must be one the guards give
                    n_rows = []
                    for c in rec.contributors:
                        if guard_reason_is_cohort_stage(guard_reason_of(c.disposition)):
                            n_row = _row_of(str(c.offer_id), c, False)
                            if n_row is not None:
                                n_rows.append(n_row)
                    if lay.is_router_fragment:
                        g_key = (fid, ROUTER_AVG_FAMILY)
                        if g_key not in guard_baselines:
                            guard_baselines[g_key] = _GuardNormBaseline(guard_policy, guard_policy.norm_prior(ROUTER_AVG_FAMILY))
                        vals_n = [_decode_router_snapshot_raw(r["packets"][ROUTER_AVG_FAMILY][0])[1].astype(np.float32, copy=False)
                                  for r in n_rows if ROUTER_AVG_FAMILY in r["packets"]]
                        if vals_n:
                            value_n, kept_n, _nn, _sn = _guard_router_mean(machine.pub_f32, vals_n, guard_baselines[g_key], guard_policy)
                            if value_n is not None:
                                local_divs.append(OracleDivergence(
                                    kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                    expected=f"{sum(1 for k in kept_n if k)} router snapshots kept by the sealed guards",
                                    actual="a NOOP in which every snapshot is refused",
                                ))
                            else:
                                guard_baselines[g_key].all_refused([_f64_norm(x - machine.pub_f32) for x in vals_n])
                    elif n_rows:
                        _guard_noop_round(gp=guard_policy, policy=policy, layout=lay, fragment_id=fid,
                                          rows=sorted(n_rows, key=lambda x: int(x["node_id"])), baselines=guard_baselines)
                continue
            # Take round membership from learners' SIGNED receipts when present;
            # fall back to home record contributors only when no receipt covers (fid, v).
            contrib_by_oid = {
                str(c.offer_id): c for c in rec.contributors if c.disposition == _ACCEPTED
            }
            if (fid, v) in receipt_membership:
                round_oids = list(receipt_membership[(fid, v)])
            else:
                round_oids = [str(c.offer_id) for c in rec.contributors if c.disposition == _ACCEPTED]
            if len(round_oids) != len(set(round_oids)):
                frag_ok = False
                local_divs.append(OracleDivergence(
                    kind="double_counted_offer",
                    fragment_id=fid, version=v,
                    expected="unique offer_ids in round membership",
                    actual=f"duplicate offer_id in {len(round_oids)} entries",
                ))
                break
            if lay.is_router_fragment:
                _r_mode_why = router_publication_mode_divergence(sealed_policy, rec.stats)
                if _r_mode_why:
                    # the router's additive rule is the sealed run object's to say, never the record's
                    local_divs.append(OracleDivergence(
                        kind="publication_mode_not_sealed", fragment_id=fid, version=v,
                        expected="the router publication mode the run sealed", actual=_r_mode_why,
                    ))
                snaps: list[tuple[int, bytes]] = []
                for oid in round_oids:
                    c = contrib_by_oid.get(oid)
                    sub = sub_by_offer.get(oid)
                    if sub is None:
                        frag_ok = False
                        break
                    exp_cid = (sub.get("lane_cids") or {}).get(ROUTER_AVG_FAMILY, {}).get("fresh")
                    cand_terms = [int(sub["term"])] if "term" in sub else list(range(int(rec.term), 0, -1))
                    fb = b""
                    for cand_t in cand_terms:
                        rebuilt = _build_offer_compat(
                            seed=int(sub.get("seed", seed)),
                            participant_id=str(sub["participant_id"]),
                            node_id=int(sub["node_id"]),
                            incarnation=int(sub["incarnation"]),
                            step=int(sub["step"]),
                            layout=lay,
                            run_epoch=int(rec.run_epoch),
                            term=int(cand_t),
                            version=int(sub["version"]),
                            base_digest=str(sub.get("base_digest", rec.prev_digest)),
                            steps_in_window=int(sub.get("c_steps", c.c_steps if c is not None else 1)),
                            tokens_in_window=int(sub.get("c_tokens", c.c_tokens if c is not None else 1)),
                            density=float(sub.get("density", 0.125)),
                            debt_density_ratio=float(sub.get("debt_density_ratio", 0.0)),
                            step_s=float(sub.get("step_s", c.step_s if c is not None else 0.5)),
                            density_epoch=int(sub.get("density_epoch", -1)),
                            nominal_tokens_per_step=int(sub.get("nominal_tokens_per_step", 0)),
                            nominal_sequence=int(sub.get("nominal_sequence", 0)),
                            canonical=bool(sub.get("canonical", False)),
                        )
                        fb = rebuilt.packets[(ROUTER_AVG_FAMILY, "fresh")]
                        if not exp_cid or _cid_of(fb) == exp_cid:
                            break
                    if exp_cid and _cid_of(fb) != exp_cid:
                        frag_ok = False
                        local_divs.append(OracleDivergence(
                            kind="packet_reconstruct_cid_mismatch",
                            fragment_id=fid, version=v,
                            expected=str(exp_cid), actual=_cid_of(fb),
                            offer_id=oid, node_id=int(sub["node_id"]),
                        ))
                        break
                    snaps.append((int(sub["node_id"]), fb))
                if not frag_ok:
                    break
                try:
                    if guard_policy is not None and not guard_policy.not_modelled:
                        g_key = (fid, ROUTER_AVG_FAMILY)
                        if g_key not in guard_baselines:
                            guard_baselines[g_key] = _GuardNormBaseline(guard_policy, guard_policy.norm_prior(ROUTER_AVG_FAMILY))
                        # every snapshot the guards screened, kept or refused: which they keep is recomputed
                        cohort_r = {int(n): (b, True, "") for n, b in snaps}
                        for c in rec.contributors:
                            reason = guard_reason_of(c.disposition)
                            if c.disposition == _ACCEPTED or not guard_reason_is_cohort_stage(reason):
                                continue
                            r_row = _row_of(str(c.offer_id), c, False)
                            if reason.startswith(("guard_quarantined", "guard_retry_", "guard_loss_probe", "guard_layer")):
                                # refused for its sender's standing: not a snapshot the guards screened
                                local_notes["refusals_taken_from_the_record:" + reason] = local_notes.get("refusals_taken_from_the_record:" + reason, 0) + 1
                                if reason.startswith("guard_quarantined") and ledger_index is not None:
                                    # the recorded ledger is read inside a trunk merge only: no router snapshot is refused for standing
                                    local_divs.append(OracleDivergence(
                                        kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                        expected="no quarantine refusal of a router snapshot (update_guards.recorded_ledger)",
                                        actual=reason, offer_id=str(c.offer_id), node_id=int(c.node_id)))
                                elif reason.startswith("guard_quarantined") and not guard_ledger.can_quarantine(int(c.node_id), fid, v):
                                    n_q, r_q = guard_ledger.support(int(c.node_id), fid, v)
                                    local_divs.append(OracleDivergence(
                                        kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                        expected=f"at least {max(2, guard_policy.quarantine_after_rejections)} verified guard refusals of this identity in two rounds",
                                        actual=f"{n_q} in {r_q} rounds", offer_id=str(c.offer_id), node_id=int(c.node_id),
                                        detail="refused as quarantined (router snapshot)"))
                                continue
                            if r_row is not None and ROUTER_AVG_FAMILY in r_row["packets"]:
                                cohort_r[int(c.node_id)] = (r_row["packets"][ROUTER_AVG_FAMILY][0], False, reason)
                        exp_dig, g_kept = machine.step_router_avg_guarded(
                            [(n, b) for n, (b, _a, _r) in cohort_r.items()], guard_baselines[g_key], guard_policy,
                            additive=_independent_router_additive_of_record(rec.stats if isinstance(rec.stats, Mapping) else {}))
                        for n, (_b, was_accepted, reason) in cohort_r.items():
                            if (n in g_kept) != was_accepted:
                                local_divs.append(OracleDivergence(
                                    kind=("guard_unexpected_reject" if n in g_kept else "guard_expected_reject"),
                                    fragment_id=fid, version=v,
                                    expected=("kept" if n in g_kept else "refused") + " by the sealed guards (router snapshot)",
                                    actual=("accepted" if was_accepted else f"refused: {reason}"), node_id=int(n),
                                ))
                    else:
                        _st = rec.stats if isinstance(rec.stats, Mapping) else {}
                        exp_dig = machine.step_router_avg(snaps, gate_bf16=float(
                            _st.get("pub.router_avg.gate_bf16", _st.get("router_avg.gate_bf16", 0.0)) or 0.0) == 1.0,
                            additive=_independent_router_additive_of_record(_st))
                except Exception as exc:
                    frag_ok = False
                    local_divs.append(OracleDivergence(
                        kind="independent_replay_exception",
                        fragment_id=fid, version=v,
                        expected=str(rec.digest), actual=f"exception: {exc}",
                    ))
                    break
                if exp_dig != str(rec.digest):
                    frag_ok = False
                    local_divs.append(OracleDivergence(
                        kind="independent_digest_divergence",
                        fragment_id=fid, version=v,
                        expected=exp_dig, actual=str(rec.digest),
                        detail=f"independent router_avg digest {exp_dig} != home {rec.digest}",
                    ))
                    break
            else:
                contribs_in: list[dict[str, Any]] = []

                seen_before = len(local_divs)
                for oid in round_oids:
                    row = _row_of(oid, contrib_by_oid.get(oid), True)
                    if row is None:
                        frag_ok = False
                        break
                    contribs_in.append(row)
                if not frag_ok or len(local_divs) != seen_before and any(
                        d.kind.startswith(("packet_reconstruct", "retained_offer")) for d in local_divs[seen_before:]):
                    frag_ok = False
                    break
                guard_evidence: dict[str, tuple[int, float]] | None = None
                if guard_policy is not None and not guard_policy.not_modelled:
                    # the whole cohort the guards screened: the accepted offers and those a guard refused inside
                    # the merge; every decision is recomputed, and the replay folds what was recomputed
                    g_rows = list(contribs_in)
                    for c in rec.contributors:
                        reason = guard_reason_of(c.disposition)
                        if c.disposition == _ACCEPTED or not guard_reason_is_cohort_stage(reason):
                            continue
                        row = _row_of(str(c.offer_id), c, False)
                        if row is None:
                            local_divs.append(OracleDivergence(
                                kind="guard_refusal_not_checkable", fragment_id=fid, version=v,
                                expected="the refused offer's bytes (retained by the relays or rebuilt)", actual="absent",
                                offer_id=str(c.offer_id), node_id=int(c.node_id),
                            ))
                            continue
                        g_rows.append(row)
                    judged = _guard_recompute_round(
                        gp=guard_policy, policy=policy, layout=lay, fragment_id=fid, version=v,
                        rows=sorted(g_rows, key=lambda x: int(x["node_id"])), baselines=guard_baselines,
                        accepted_index=guard_accepted, rejection_counts=guard_ledger,
                        dup_history=guard_dup_history, notes=local_notes, fail=local_divs.append,
                        recorded_stats=(rec.stats if isinstance(rec.stats, Mapping) else None),
                        ramp_history=guard_ramp_hist, term=int(getattr(rec, "term", 0) or 0),
                        derived=((lambda nid_d, _f=fid, _v=v: ledger_index.read(_f, _v, nid_d)) if ledger_index is not None else None),
                    )
                    contribs_in = judged["accepted"]
                    guard_evidence = judged["evidence"]       # the record's, once judged admissible (see there)
                    if grant_book is not None:
                        for g_row in contribs_in:
                            for gid in g_row.get("grant_ids", ()):
                                grant_book.consumed.add((str(gid), int(fid)))
                w_full = float(rec.stats.get("w_full", 0.0)) if isinstance(rec.stats, Mapping) else 0.0
                min_eff = (
                    int(rec.stats["cohort.min_eff"])
                    if isinstance(rec.stats, Mapping) and "cohort.min_eff" in rec.stats
                    else int(policy.min_cohort)
                )
                raw_before = machine.pub_raw
                # sealed debt-lane cap: who is capped is computed and folded here; the record is compared
                judge_debt_cap(gp=guard_policy, policy=policy, fragment_id=fid, version=v, contributors=contribs_in,
                               recorded_stats=(rec.stats if isinstance(rec.stats, Mapping) else None),
                               fail=local_divs.append)
                mode_why = publication_mode_divergence(sealed_policy, rec.stats)
                if mode_why:
                    # the mode is the sealed run object's to say: the replay below still shows what the bytes say
                    local_divs.append(OracleDivergence(
                        kind="publication_mode_not_sealed", fragment_id=fid, version=v,
                        expected="the publication mode the run sealed", actual=mode_why,
                    ))
                try:
                    exp_dig, _s_debt = machine.step_regular(
                        version=v,
                        contributors=contribs_in,
                        w_full=w_full,
                        min_cohort_eff=min_eff,
                        cohort_evidence=guard_evidence,
                        direct=bool(isinstance(rec.stats, Mapping) and float(rec.stats.get("pub.xdirect", 0.0) or 0.0) == 1.0),
                        grid=_independent_grid_of_record(rec.stats),
                        additive=_independent_additive_of_record(rec.stats),
                        remainder_shift=remainder_shift_of_record(rec.stats),
                    )
                    xd_blob = (published_blobs or {}).get((int(fid), int(v)))
                    if xd_blob is not None and bytes(xd_blob[:4]) == _ZB_MAGIC:
                        # published through zstd: unwrapped by this checker's own reader, under the
                        # bound of this fragment; the blob inside must be the one the record names
                        xd_blob = _independent_unwrap(bytes(xd_blob), len(raw_before) // 2)
                        compressed_blobs_seen[0] += 1
                        want_inner = _independent_inner_cid(rec.stats if isinstance(rec.stats, Mapping) else {})
                        if want_inner is None or _cid_of(bytes(xd_blob)) != want_inner:
                            frag_ok = False
                            local_divs.append(OracleDivergence(
                                kind="compressed_blob_inner_mismatch",
                                fragment_id=fid, version=v,
                                expected=str(want_inner), actual=_cid_of(bytes(xd_blob)),
                            ))
                            break
                    if (xd_blob is not None and bytes(xd_blob[:4]) != _AU_MAGIC
                            and _independent_additive_of_record(rec.stats) is not None):
                        # the record is an additive version: the blob learners are served for it must be an
                        # additive update (any other blob with the record's content id was not read at all)
                        frag_ok = False
                        local_divs.append(OracleDivergence(
                            kind="additive_blob_mismatch", fragment_id=fid, version=v,
                            expected="an additive update blob for an additive record",
                            actual=f"a blob that starts {bytes(xd_blob[:4])!r}",
                        ))
                        break
                    if xd_blob is not None and bytes(xd_blob[:4]) == _AU_MAGIC:
                        # the home published this version as a sparse additive update: installed by this
                        # checker's own reader on its own state before the update, the blob must give this
                        # checker's own state after it (a blob that installs to anything else, or that is
                        # not well formed, is what a learner would be served)
                        additive_blobs_seen[0] += 1
                        try:
                            au_after = _independent_additive_apply(raw_before, bytes(xd_blob))
                        except ValueError as exc:
                            au_after = None
                            au_why = f"not a well-formed additive update: {exc}"
                        else:
                            au_why = "different bytes"
                        if au_after != machine.pub_raw:
                            frag_ok = False
                            local_divs.append(OracleDivergence(
                                kind="additive_blob_mismatch", fragment_id=fid, version=v,
                                expected="blob applied to the state before = independent state after", actual=au_why,
                            ))
                            break
                    if xd_blob is not None and bytes(xd_blob[:4]) == _XD_MAGIC:
                        # the home published this version as an exact delta: applied to this checker's
                        # own state before the update it must give this checker's own state after it
                        exact_delta_blobs_seen[0] += 1
                        if _independent_exact_delta_apply(raw_before, bytes(xd_blob)) != machine.pub_raw:
                            frag_ok = False
                            local_divs.append(OracleDivergence(
                                kind="exact_delta_blob_mismatch",
                                fragment_id=fid, version=v,
                                expected="blob applied to the state before = independent state after",
                                actual="different bytes",
                            ))
                            break
                except Exception as exc:
                    frag_ok = False
                    local_divs.append(OracleDivergence(
                        kind="independent_replay_exception",
                        fragment_id=fid, version=v,
                        expected=str(rec.digest), actual=f"exception: {exc}",
                    ))
                    break
                if exp_dig != str(rec.digest):
                    frag_ok = False
                    first_oid = contribs_in[0]["offer_id"] if contribs_in else ""
                    first_nid = contribs_in[0]["node_id"] if contribs_in else 0
                    local_divs.append(OracleDivergence(
                        kind="independent_digest_divergence",
                        fragment_id=fid, version=v,
                        expected=exp_dig, actual=str(rec.digest),
                        offer_id=first_oid, node_id=first_nid,
                        detail=f"independent merge/outer/publish digest {exp_dig} != home {rec.digest}",
                    ))
                    break

        if state_out is not None:
            gb_ser: dict[str, dict[str, Any]] = {}
            for (bfid, bcls), bl in guard_baselines.items():
                if int(bfid) == int(fid):
                    gb_ser[str(bcls)] = {
                        "sealed_prior": float(bl.sealed_prior),
                        "anchor": bl.anchor,
                        "hist": [float(x) for x in bl.hist],
                        "maxlen": int(bl.maxlen),
                        "not_modelled": str(bl.not_modelled),
                        "consecutive_all_refused": int(bl.consecutive_all_refused),
                    }
            dh_ser: dict[str, list[Any]] = {}
            for (dfid, dcls), hist in guard_dup_history.items():
                if int(dfid) == int(fid):
                    dh_ser[str(dcls)] = [
                        [int(r_id), [[bytes(d).hex(), int(nid)] for d, nid in dmap.items()]]
                        for r_id, dmap in hist
                    ]
            cls_meta_ser = {
                str(c): {
                    "versions": int(cs_.versions),
                    "stages": {
                        str(sk): {"r0": float(st.r0), "count": int(st.count), "frozen": bool(st.frozen)}
                        for sk, st in cs_.stages.items()
                    },
                }
                for c, cs_ in getattr(machine, "cls_state", {}).items()
            }
            rcarry = getattr(machine, "router_carry", None)
            state_out[int(fid)] = {
                "version": int(recs[-1].version) if (frag_ok and recs) else int(resume_v),
                "u": {c: cs_.u.copy() for c, cs_ in getattr(machine, "cls_state", {}).items()},
                "cls_meta": cls_meta_ser,
                "residual": np.array(getattr(machine, "residual", np.zeros(0, dtype=np.float32)), dtype=np.float32, copy=True),
                "pub": machine.pub_f32.copy(),
                "pub_raw": bytes(machine.pub_raw),
                "digest": machine.digest,
                "guard_baselines": gb_ser,
                "guard_dup_history": dh_ser,
                "merged_debt_offers": sorted(merged_debt_offers),
                **({"router_carry": np.asarray(rcarry, dtype=np.float32).copy()} if rcarry is not None else {}),
            }
        return fid, frag_ok, len(merged_debt_offers), local_divs

    if len(target_replay) > 1:
        import concurrent.futures as _cf
        import os as _os
        max_w = max(1, min(8, len(target_replay), _os.cpu_count() or 4))
        with _cf.ThreadPoolExecutor(max_workers=max_w) as _pool:
            replay_results = list(_pool.map(_replay_one_fragment, target_replay))
    else:
        replay_results = [_replay_one_fragment(fid) for fid in target_replay]

    for fid, frag_ok, merged_debt_cnt, local_divs in sorted(replay_results, key=lambda x: x[0]):
        for d in local_divs:
            _fail(d)
        if frag_ok:
            replay_verified += 1
            per_fragment[fid]["replay_ok"] = True
        per_fragment[fid]["merged_debt_offers"] = int(merged_debt_cnt)
    for _notes in guard_notes_by_fragment.values():
        for _k, _n in _notes.items():
            guard_notes[_k] = guard_notes.get(_k, 0) + int(_n)
    # Refusals this checker could not verify: reported per identity, and limited.
    unverified_summary: dict[str, Any] = {}
    if guard_ledger is not None:
        unverified_summary, _over_rows = guard_ledger.judge_unverified(
            max_unverified_counted_refusals, max_unverified_refusal_rate, max_unverified_uncounted_refusals)
        for _nid_s, _expected_s, _actual_s in _over_rows:
            _fail(OracleDivergence(
                kind="guard_unverified_refusals_over_the_limit", fragment_id=-1, version=0, expected=_expected_s, actual=_actual_s,
                node_id=_nid_s, detail="refusals accepted unverified: they cost the identity its offers and, in the home's own ledger, its standing",
            ))
        unverified_summary["recorded_ledger"] = ledger_index is not None
        if ledger_index is not None:
            unverified_summary["reference_strikes_named_in_records"] = dict(sorted(ledger_index.reference.items()))
            # the caller's bound, else the one the run seals (update_guards.ledger_clock_bound_ms)
            _clock_bound = ledger_clock_bound_ms if ledger_clock_bound_ms is not None else sealed_ledger_clock_bound_ms(update_guards)
            # the reference machine's strikes and refusals, each by its signed verdict (mesh/guards/reference_verdict.py)
            if _reference_verdict.verdicts_are_required(update_guards, reference_verdicts):
                _ref_faults, _ref_summary = _reference_verdict.check_reference_verdicts(
                    update_guards, records_by_fragment, reference_verdicts, run_id=run_id,
                    home_pubkeys=[str(p_) for p_ in ((sealed_policy or {}).get("home_pubkeys") or {}).values()],
                    retained_offers=retained, t_of=ledger_index.t_of, clock_bound_ms=_clock_bound)
                for _g, _u, _kind, _exp, _act, _nid in _ref_faults:
                    _fail(OracleDivergence(kind=_kind, fragment_id=int(_g), version=int(_u), expected=_exp, actual=_act, node_id=int(_nid),
                                           detail="a reference machine's strike or refusal is verified by its signed verdict"))
                unverified_summary["reference_verdicts"] = _ref_summary
            if _clock_bound is not None:
                # the ledger time of every record against the learners' signed times (`ledger_time_anchor`)
                unverified_summary["ledger_time_anchor"] = ledger_time_anchor(
                    run_id, records_by_fragment, retained, int(_clock_bound), _fail)
            if getattr(ledger_index, "spot_summary", None) is not None:
                unverified_summary["spot_validation"] = ledger_index.spot_summary

    # 3b. Correctness accounting: reconcile EVERY relay-acknowledged non-fault offer
    # against committed records (Item 4 / F2).
    max_committed_v: dict[int, int] = {
        fid: int(per_fragment.get(fid, {}).get("max_version", 0)) for fid in layouts
    }
    acknowledged_offers_checked = 0
    acct_accepted = 0
    acct_rejected_by_reason: dict[str, int] = {}
    acct_in_open_round = 0
    acct_superseded_before_ingest = 0
    acct_unaccounted = 0
    seen_ack_oids: set[str] = set()
    for ack_sub in acknowledged_offers:
        if str(ack_sub.get("fault_mode", "none")) != "none":
            continue
        oid = str(ack_sub["offer_id"])
        if oid in seen_ack_oids:
            continue
        seen_ack_oids.add(oid)
        fid = int(ack_sub["fragment_id"])
        base_v = int(ack_sub["version"])
        target_v = base_v + 1
        rec = authoritative_records.get((fid, target_v))
        if rec is None:
            if base_v >= max_committed_v.get(fid, 0):
                acct_in_open_round += 1
            else:
                acct_superseded_before_ingest += 1
            continue
        acknowledged_offers_checked += 1
        found_disp: str | None = None
        for c in rec.contributors:
            if str(c.offer_id) == oid:
                found_disp = str(c.disposition)
                break
        if found_disp == _ACCEPTED:
            acct_accepted += 1
        elif found_disp is not None:
            acct_rejected_by_reason[found_disp] = acct_rejected_by_reason.get(found_disp, 0) + 1
        else:
            # Offer was acknowledged by relay for base_v, target_v committed, yet offer is absent
            # from target_v.contributors. If the caller supplied a known post-close arrival marker
            # (e.g. acked after target_v committed -> refused at home intake as stale_version),
            # classify it explicitly; otherwise FAIL CLOSED as dropped_acknowledged_offer!
            if bool(ack_sub.get("acked_after_target_committed", False)):
                acct_superseded_before_ingest += 1
            else:
                acct_unaccounted += 1
                _fail(OracleDivergence(
                    kind="dropped_acknowledged_offer",
                    fragment_id=fid, version=target_v,
                    expected=f"offer {oid} present in v{target_v} contributors",
                    actual="absent from record",
                    offer_id=oid, node_id=int(ack_sub.get("node_id", 0)),
                ))

    offer_accounting = {
        "total_acknowledged": len(seen_ack_oids),
        "accepted_in_record": acct_accepted,
        "rejected_in_record_by_reason": dict(sorted(acct_rejected_by_reason.items())),
        "superseded_before_ingest": acct_superseded_before_ingest,
        "in_open_round_at_shutdown": acct_in_open_round,
        "unaccounted_missing": acct_unaccounted,
        "reconciled": (
            len(seen_ack_oids)
            == acct_accepted
            + sum(acct_rejected_by_reason.values())
            + acct_superseded_before_ingest
            + acct_in_open_round
            + acct_unaccounted
        ) and (acct_unaccounted == 0),
    }

    # 3c. Verify published blob CIDs & finiteness when blobs are supplied
    published_blobs_checked = 0
    if published_blobs:
        for (fid, v), blob_bytes in sorted(published_blobs.items()):
            rec = authoritative_records.get((int(fid), int(v)))
            if rec is None or rec.kind != _KIND_UPDATE:
                continue
            published_blobs_checked += 1
            actual_cid = _cid_of(bytes(blob_bytes))
            if rec.blob_cid and actual_cid != str(rec.blob_cid):
                _fail(OracleDivergence(
                    kind="published_blob_cid_mismatch",
                    fragment_id=int(fid), version=int(v),
                    expected=str(rec.blob_cid), actual=actual_cid,
                ))

    # Count MERGED (accepted) offers that carried real debt packets (Review F2)
    debt_offers_checked = sum(
        int(info.get("merged_debt_offers", 0)) for info in per_fragment.values()
    )

    # 4. Check every learner install journal entry
    learner_installs_checked = 0
    for entry in install_journals:
        learner_installs_checked += 1
        fid = int(entry["fragment_id"])
        v = int(entry["version"])
        dig = str(entry["digest"])
        auth_dig = authoritative_digests.get((fid, v))
        if auth_dig is None:
            _fail(OracleDivergence(
                kind="unknown_installed_version",
                fragment_id=fid, version=v,
                expected="known authoritative version", actual=f"v={v} digest={dig}",
            ))
        elif dig != auth_dig:
            _fail(OracleDivergence(
                kind="learner_digest_mismatch",
                fragment_id=fid, version=v,
                expected=auth_dig, actual=dig,
            ))

    # 5. Expert fold verification
    expert_folds_checked = 0
    for raw in expert_payloads:
        expert_folds_checked += 1
        try:
            verify_expert_fold_payload(raw, expected_seed=seed)
        except Exception as exc:
            _fail(OracleDivergence(
                kind="expert_fold_mismatch",
                fragment_id=-1, version=0,
                expected="deterministic MEXP1 match", actual=str(exc),
            ))

    zero_frags = sorted(fid for fid, info in per_fragment.items() if int(info["updates"]) == 0)
    advancing = len(layouts) - len(zero_frags)
    if require_all_fragments_advancing and zero_frags:
        _fail(OracleDivergence(
            kind="fragments_not_advancing",
            fragment_id=zero_frags[0], version=0,
            expected="all fragments advancing (>=1 UPDATE)",
            actual=f"zero-update fragments: {zero_frags}",
        ))

    return IndependentOracleReport(
        exact=(len(divergences) == 0),
        fragments_total=len(layouts),
        fragments_advancing=advancing,
        fragments_zero_version=zero_frags,
        replay_verified_fragments=replay_verified,
        versions_checked=versions_checked,
        updates_checked=updates_checked,
        noops_checked=noops_checked,
        accepted_offers_checked=accepted_offers_checked,
        debt_offers_checked=debt_offers_checked,
        acknowledged_offers_checked=acknowledged_offers_checked,
        published_blobs_checked=published_blobs_checked,
        exact_delta_blobs_checked=int(exact_delta_blobs_seen[0]),
        additive_blobs_checked=int(additive_blobs_seen[0]),
        compressed_blobs_checked=int(compressed_blobs_seen[0]),
        fault_offers_submitted=len(fault_offers),
        fault_offers_accepted=fault_offers_accepted,
        home_proofs_verified=home_proofs_verified,
        home_record_signatures_verified=home_record_signatures_verified,
        home_record_signatures_not_verified=home_record_signatures_not_verified,
        learner_signatures_verified=sum(len(s_) for d_ in learner_sig_by_fragment.values() for s_ in d_.values()),
        learner_signatures_binding_scalars=sum(len(d_.get("scalars_bound", ())) for d_ in learner_sig_by_fragment.values()),
        halt_resume=operator_resume.counts(),
        learner_receipts_checked=learner_receipts_checked,
        learner_installs_checked=learner_installs_checked,
        expert_folds_checked=expert_folds_checked,
        per_fragment=per_fragment,
        offer_accounting=offer_accounting,
        first_divergence=divergences[0] if divergences else None,
        divergences=divergences,
        coverage_rounds_checked=coverage_rounds_checked,
        coverage_rows_checked=coverage_rows_checked,
        coverage_rounds_without_salt=coverage_rounds_without_salt,
        coverage_not_scheduled_in_class=coverage_ns_in_class,
        coverage_not_scheduled_out_of_class=coverage_ns_out_of_class,
        guard_notes=dict(sorted(guard_notes.items())),
        unverified_refusals=unverified_summary,
    )
