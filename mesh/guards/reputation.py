"""Per-identity guard rejection reputation counters & signed validator consequence bridge (Item 4).

Maintains per-identity counters of guard rejections (grouped by reason),
applies progressive local consequences (`normal -> throttle -> quarantine ->
revoke_recommended`) while strictly forbidding auto-revocation on a single
event or single round, and signs canonical CBOR reputation records with Ed25519
that validators verify and act on (emitting canonical `open_admission`
revocation records for the admission log).
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control.update_guards import (
    DOMAIN_GUARD_REPUTATION_RECORD,
    PPM,
    UpdateGuardsPolicy,
)
from mesh.wire import cbor, ed25519

VALID_ACTIONS = frozenset({"normal", "throttle", "probation", "quarantine", "revoke_recommended"})


def _normalize_reason(reason: str) -> str:
    r = str(reason or "unknown").strip()
    if ":" in r:
        r = r.split(":", 1)[0]
    return r[:64] or "unknown"


@dataclass
class ReputationState:
    identity: str
    accepted_count: int = 0
    rejected_count: int = 0
    effective_strikes: float = 0.0
    distinct_rejection_rounds: set[int] = field(default_factory=set)
    distinct_accepted_rounds: set[int] = field(default_factory=set)
    rejection_events: list[tuple[int, int]] = field(default_factory=list)  # (round_id, ts_ms)
    reason_counts: Counter[str] = field(default_factory=Counter)
    last_updated_ms: int = 0
    quarantined_until_ms: int = 0

    def snapshot(self, policy: UpdateGuardsPolicy, *, now_ms: int | None = None) -> "ReputationStatus":
        ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        window_ms = max(0, int(getattr(policy, "reputation_window_s", 0))) * 1000
        if window_ms > 0 and self.rejection_events:
            cutoff = ref_ms - window_ms
            active_events = [(r, t) for (r, t) in self.rejection_events if t >= cutoff]
            active_rej = len(active_events)
            active_rounds = len({r for (r, _t) in active_events})
            strikes = min(float(self.effective_strikes), float(active_rej))
        elif window_ms > 0 and not self.rejection_events:
            active_rej = 0
            active_rounds = 0
            strikes = 0.0
        else:
            active_rej = int(self.rejected_count)
            active_rounds = len(self.distinct_rejection_rounds)
            strikes = float(self.effective_strikes)

        # Hard invariant: never throttle on 1 event; never quarantine on 1 round;
        # never revoke on 1 event or < revoke_min_distinct_rounds.
        min_thr_rej = max(2, int(policy.throttle_after_rejections))
        min_quar_rej = max(2, int(policy.quarantine_after_rejections))
        min_rev_rounds = max(2, int(policy.revoke_min_distinct_rounds))
        min_rev_rej = max(2, int(policy.revoke_after_rejections))

        # Quarantine is TEMPORARY: once `quarantined_until_ms` passes, the identity
        # enters `probation` (low weight 0.25, NOT quarantined) so honest offers can
        # earn acceptance decay and return it to `normal`!
        in_probation = (
            self.quarantined_until_ms > 0
            and ref_ms >= int(self.quarantined_until_ms)
            and active_rej > 0
            and strikes > 0.0
        )

        if (
            active_rej >= min_rev_rej
            and strikes >= float(min_rev_rej)
            and active_rounds >= min_rev_rounds
            and not in_probation
        ):
            action = "revoke_recommended"
            weight_scale = 0.0
            quarantined = True
            revoke_rec = True
        elif (
            active_rej >= min_quar_rej
            and strikes >= float(min_quar_rej)
            and active_rounds >= 2
        ):
            if in_probation:
                action = "probation"
                weight_scale = 0.25
                quarantined = False
                revoke_rec = False
            else:
                action = "quarantine"
                weight_scale = 0.0
                quarantined = True
                revoke_rec = False
        elif active_rej >= min_thr_rej and strikes >= float(min_thr_rej):
            action = "throttle"
            weight_scale = 0.5
            quarantined = False
            revoke_rec = False
        elif in_probation and strikes > 0.0:
            action = "probation"
            weight_scale = 0.25
            quarantined = False
            revoke_rec = False
        else:
            action = "normal"
            weight_scale = 1.0
            quarantined = False
            revoke_rec = False

        return ReputationStatus(
            identity=self.identity,
            accepted_count=int(self.accepted_count),
            rejected_count=int(self.rejected_count),
            distinct_rejection_rounds=int(active_rounds),
            effective_strikes=strikes,
            action=action,
            weight_scale=weight_scale,
            quarantined=quarantined,
            revoke_recommended=revoke_rec,
            reason_counts=dict(self.reason_counts),
            last_updated_ms=int(self.last_updated_ms),
            quarantined_until_ms=int(self.quarantined_until_ms),
        )


@dataclass(frozen=True)
class ReputationStatus:
    identity: str
    accepted_count: int
    rejected_count: int
    distinct_rejection_rounds: int
    effective_strikes: float
    action: str
    weight_scale: float
    quarantined: bool
    revoke_recommended: bool
    reason_counts: dict[str, int]
    last_updated_ms: int
    quarantined_until_ms: int = 0


# Identities one tracker remembers. Under identity churn (a public fleet) the table is bounded.
_MAX_IDENTITIES = 262_144


class GuardReputationTracker:
    """In-memory per-identity guard rejection ledger with wall-clock expiry, probation recovery, and signed export."""

    def __init__(
        self,
        policy: UpdateGuardsPolicy,
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.policy = policy
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._states: dict[str, ReputationState] = {}

    def _now_ms(self, now_ms: int | None = None) -> int:
        return int(self._clock_ms()) if now_ms is None else int(now_ms)

    def _state(self, identity: str) -> ReputationState:
        sid = str(identity)
        st = self._states.get(sid)
        if st is None:
            st = ReputationState(identity=sid)
            self._states[sid] = st
            if len(self._states) > _MAX_IDENTITIES:
                self._evict_one(keep=sid)
        return st

    def _evict_one(self, *, keep: str) -> None:
        """Past the cap forget one identity: the oldest with no rejection on record if one is
        among the oldest entries (an identity with strikes or in quarantine is kept as long as
        possible), else the oldest."""
        victim = None
        for n, (sid, st) in enumerate(self._states.items()):
            if sid == keep:
                continue
            if victim is None:
                victim = sid
            if int(getattr(st, "rejected_count", 0)) == 0 and int(getattr(st, "quarantined_until_ms", 0)) == 0:
                victim = sid
                break
            if n >= 4096:
                break
        if victim is not None:
            del self._states[victim]

    def status(self, identity: str, *, now_ms: int | None = None) -> ReputationStatus:
        ts = self._now_ms(now_ms)
        st = self._states.get(str(identity))
        if st is None:
            return ReputationState(identity=str(identity)).snapshot(self.policy, now_ms=ts)
        return st.snapshot(self.policy, now_ms=ts)

    def record_rejection(
        self,
        identity: str,
        *,
        round_id: int,
        reason: str,
        now_ms: int | None = None,
        dedup_round: bool = True,
    ) -> ReputationStatus:
        """Record a guard rejection; by default counts at most 1 strike per (identity, round_id)
        so multi-fragment homes (24 fragments) never multiply one bad round by 24."""
        st = self._state(identity)
        ts = self._now_ms(now_ms)
        rid = int(round_id)
        norm_r = _normalize_reason(reason)

        # Prune expired events against wall time BEFORE checking per-round dedup
        window_ms = max(0, int(getattr(self.policy, "reputation_window_s", 0))) * 1000
        if window_ms > 0:
            cutoff = ts - window_ms
            st.rejection_events = [(r, t) for (r, t) in st.rejection_events if t >= cutoff][-512:]
            st.effective_strikes = min(st.effective_strikes, float(len(st.rejection_events)))

        # Per-round deduplication: 24 fragments failing in the same round = 1 strike!
        if dedup_round and any(r == rid for r, _t in st.rejection_events):
            st.reason_counts[norm_r] += 1
            st.last_updated_ms = ts
            return st.snapshot(self.policy, now_ms=ts)

        st.rejected_count += 1
        st.effective_strikes += 1.0
        st.distinct_rejection_rounds.add(rid)
        st.rejection_events.append((rid, ts))
        if len(st.rejection_events) > 512:
            st.rejection_events = st.rejection_events[-512:]
        st.reason_counts[norm_r] += 1
        st.last_updated_ms = ts

        # If this new strike triggers quarantine (or re-offends during probation), set temporary expiry
        quar_dur_ms = max(1, int(getattr(self.policy, "quarantine_duration_s", 900))) * 1000
        active_rounds = len({r for (r, _t) in st.rejection_events}) if window_ms > 0 else len(st.distinct_rejection_rounds)
        active_rej = len(st.rejection_events) if window_ms > 0 else st.rejected_count
        min_quar = max(2, int(self.policy.quarantine_after_rejections))
        if active_rej >= min_quar and st.effective_strikes >= float(min_quar) and active_rounds >= 2:
            st.quarantined_until_ms = ts + quar_dur_ms

        return st.snapshot(self.policy, now_ms=ts)

    def record_acceptance(
        self,
        identity: str,
        *,
        round_id: int,
        now_ms: int | None = None,
        dedup_round: bool = True,
    ) -> ReputationStatus:
        """Record an honest accepted round; decays strikes and exits probation once clean."""
        st = self._state(identity)
        ts = self._now_ms(now_ms)
        rid = int(round_id)
        if dedup_round and rid in st.distinct_accepted_rounds:
            st.last_updated_ms = ts
            return st.snapshot(self.policy, now_ms=ts)
        st.accepted_count += 1
        st.distinct_accepted_rounds.add(rid)
        if len(st.distinct_accepted_rounds) > 512:
            st.distinct_accepted_rounds = set(sorted(st.distinct_accepted_rounds)[-256:])
        st.effective_strikes = max(0.0, st.effective_strikes - float(self.policy.reputation_decay_per_accept))
        if st.effective_strikes <= 0.0:
            st.quarantined_until_ms = 0
        st.last_updated_ms = ts
        return st.snapshot(self.policy, now_ms=ts)

    def all_statuses(self, *, now_ms: int | None = None) -> dict[str, ReputationStatus]:
        ts = self._now_ms(now_ms)
        return {sid: st.snapshot(self.policy, now_ms=ts) for sid, st in self._states.items()}

    def to_state_dict(self) -> dict[str, Any]:
        entries: dict[str, Any] = {}
        for sid, st in sorted(self._states.items()):
            rounds = sorted(int(r) for r in st.distinct_rejection_rounds)[-256:]
            acc_rounds = sorted(int(r) for r in st.distinct_accepted_rounds)[-256:]
            entries[sid] = {
                "accepted_count": int(st.accepted_count),
                "rejected_count": int(st.rejected_count),
                "effective_strikes": float(st.effective_strikes),
                "distinct_rejection_rounds": rounds,
                "distinct_accepted_rounds": acc_rounds,
                "rejection_events": [[int(r), int(t)] for (r, t) in st.rejection_events[-256:]],
                "reason_counts": {str(k): int(v) for k, v in sorted(st.reason_counts.items())},
                "last_updated_ms": int(st.last_updated_ms),
                "quarantined_until_ms": int(st.quarantined_until_ms),
            }
        return {"states": entries}

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        raw_states = data.get("states")
        if not isinstance(raw_states, Mapping):
            return
        if not merge:
            self._states.clear()
        for sid, entry in raw_states.items():
            if not isinstance(entry, Mapping):
                continue
            s = str(sid)
            incoming = ReputationState(
                identity=s,
                accepted_count=int(entry.get("accepted_count", 0)),
                rejected_count=int(entry.get("rejected_count", 0)),
                effective_strikes=float(entry.get("effective_strikes", 0.0)),
                distinct_rejection_rounds={int(r) for r in entry.get("distinct_rejection_rounds", ())},
                distinct_accepted_rounds={int(r) for r in entry.get("distinct_accepted_rounds", ())},
                rejection_events=[(int(ev[0]), int(ev[1])) for ev in (entry.get("rejection_events") or ()) if len(ev) == 2],
                reason_counts=Counter({str(k): int(v) for k, v in (entry.get("reason_counts") or {}).items()}),
                last_updated_ms=int(entry.get("last_updated_ms", 0)),
                quarantined_until_ms=int(entry.get("quarantined_until_ms", 0)),
            )
            if merge and s in self._states:
                cur = self._states[s]
                cur.accepted_count = max(cur.accepted_count, incoming.accepted_count)
                cur.rejected_count = max(cur.rejected_count, incoming.rejected_count)
                cur.effective_strikes = max(cur.effective_strikes, incoming.effective_strikes)
                cur.distinct_rejection_rounds |= incoming.distinct_rejection_rounds
                cur.distinct_accepted_rounds |= incoming.distinct_accepted_rounds
                merged_ev = sorted(set(cur.rejection_events) | set(incoming.rejection_events))
                cur.rejection_events = merged_ev[-512:]
                for rk, rv in incoming.reason_counts.items():
                    cur.reason_counts[rk] = max(cur.reason_counts.get(rk, 0), rv)
                cur.last_updated_ms = max(cur.last_updated_ms, incoming.last_updated_ms)
                cur.quarantined_until_ms = max(cur.quarantined_until_ms, incoming.quarantined_until_ms)
            else:
                self._states[s] = incoming


def build_signed_reputation_record(
    status: ReputationStatus,
    *,
    binding: Mapping[str, str],
    node_id: int,
    incarnation: int,
    signer_id: str,
    signer_seed: bytes,
    recorded_at_ms: int | None = None,
) -> bytes:
    """Build a canonical CBOR + Ed25519 signed reputation record for validators."""
    ts = int(time.time() * 1000) if recorded_at_ms is None else int(recorded_at_ms)
    sk = SigningKey(bytes(signer_seed))
    pub = bytes(sk.verify_key)
    payload: dict[str, Any] = {
        "v": 1,
        "binding": {
            "run_genesis_id": str(binding["run_genesis_id"]),
            "run_id": str(binding["run_id"]),
            "lineage_id": str(binding["lineage_id"]),
        },
        "participant_id": str(status.identity),
        "node_id": int(node_id),
        "incarnation": max(1, int(incarnation)),
        "accepted_count": int(status.accepted_count),
        "rejected_count": int(status.rejected_count),
        "distinct_rejection_rounds": int(status.distinct_rejection_rounds),
        "effective_strikes_ppm": max(0, int(round(status.effective_strikes * PPM))),
        "action": str(status.action),
        "reason_counts": {str(k): int(v) for k, v in sorted(status.reason_counts.items())},
        "recorded_at_ms": ts,
    }
    preimage = DOMAIN_GUARD_REPUTATION_RECORD + cbor.encode(payload)
    sig = sk.sign(preimage).signature
    envelope = {
        "payload": payload,
        "signer_id": str(signer_id),
        "signer_pubkey": bytes(pub),
        "sig": bytes(sig),
    }
    return cbor.encode(envelope)


def verify_signed_reputation_record(
    raw: bytes,
    *,
    expected_binding: Mapping[str, str],
    trusted_reporter_pubkeys: Mapping[str, bytes],
    now_ms: int | None = None,
    max_age_ms: int | None = 3_600_000,
    seen_digests: set[str] | None = None,
) -> dict[str, Any]:
    """Verify a signed reputation record fail-closed (including freshness & replay protection)."""
    rec_digest = hashlib.sha256(bytes(raw)).hexdigest()
    if seen_digests is not None and rec_digest in seen_digests:
        raise ValueError("replayed reputation record")
    try:
        env = cbor.decode(bytes(raw))
    except Exception as exc:
        raise ValueError(f"malformed reputation record CBOR: {exc}") from exc
    if not isinstance(env, dict):
        raise ValueError("reputation record must be a map")
    signer_id = env.get("signer_id")
    signer_pub = env.get("signer_pubkey")
    sig = env.get("sig")
    payload = env.get("payload")
    if not isinstance(signer_id, str) or signer_id not in trusted_reporter_pubkeys:
        raise ValueError(f"untrusted reputation reporter: {signer_id!r}")
    expected_pub = bytes(trusted_reporter_pubkeys[signer_id])
    if not isinstance(signer_pub, (bytes, bytearray)) or bytes(signer_pub) != expected_pub:
        raise ValueError("reputation reporter pubkey mismatch")
    if not isinstance(sig, (bytes, bytearray)) or len(sig) != 64:
        raise ValueError("reputation signature must be 64 bytes")
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise ValueError("invalid reputation payload version")
    if payload.get("action") not in VALID_ACTIONS:
        raise ValueError(f"invalid reputation action: {payload.get('action')!r}")

    binding = payload.get("binding")
    if not isinstance(binding, dict):
        raise ValueError("missing binding")
    for k in ("run_genesis_id", "run_id", "lineage_id"):
        if str(binding.get(k)) != str(expected_binding[k]):
            raise ValueError(f"reputation binding mismatch on {k}")

    # Freshness check: reject stale (e.g. 30-day-old) or far-future records
    if max_age_ms is not None and int(max_age_ms) > 0:
        ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        rec_ts = int(payload.get("recorded_at_ms", 0))
        if rec_ts <= 0 or (ref_ms - rec_ts) > int(max_age_ms):
            raise ValueError(f"stale reputation record: age_ms={ref_ms - rec_ts} > max={max_age_ms}")
        if (rec_ts - ref_ms) > 300_000:
            raise ValueError(f"future reputation record: skew_ms={rec_ts - ref_ms}")

    preimage = DOMAIN_GUARD_REPUTATION_RECORD + cbor.encode(payload)
    try:
        ed25519.verify(expected_pub, preimage, bytes(sig))
    except Exception as exc:
        raise ValueError(f"invalid reputation signature: {exc}") from exc
    if seen_digests is not None:
        seen_digests.add(rec_digest)
    return payload


def act_on_reputation_record(
    raw: bytes,
    *,
    run_object: Mapping[str, Any],
    trusted_reporter_pubkeys: Mapping[str, bytes],
    validator_seeds: Mapping[str, bytes] | None = None,
    now_ms: int | None = None,
    max_age_ms: int | None = 3_600_000,
    seen_digests: set[str] | None = None,
) -> dict[str, Any]:
    """Validator-side handler: verify signed reputation record and decide consequence."""
    binding = {
        "run_genesis_id": str(run_object["run_genesis_id"]),
        "run_id": str(run_object["run_id"]),
        "lineage_id": str(run_object["lineage_id"]),
    }
    payload = verify_signed_reputation_record(
        raw,
        expected_binding=binding,
        trusted_reporter_pubkeys=trusted_reporter_pubkeys,
        now_ms=now_ms,
        max_age_ms=max_age_ms,
        seen_digests=seen_digests,
    )
    action = str(payload["action"])
    rej = int(payload["rejected_count"])
    rounds = int(payload["distinct_rejection_rounds"])
    pid = str(payload["participant_id"])
    inc = max(1, int(payload.get("incarnation", 1)))

    if action == "revoke_recommended" and rej >= 2 and rounds >= 2:
        top_reasons = ",".join(
            f"{k}={v}" for k, v in sorted(payload.get("reason_counts", {}).items())[:4]
        )
        reason = f"update_guards:rejected={rej},rounds={rounds}({top_reasons})"[:250]
        rev_raw = None
        if validator_seeds:
            ts = int(time.time() * 1000) if now_ms is None else int(now_ms)
            rev_raw = OA.build_revocation_record(
                run_object=dict(run_object),
                participant_id=pid,
                min_incarnation=inc,
                revoked_at_ms=ts,
                reason=reason,
                validator_seeds=validator_seeds,
            )
        return {
            "action": "revoke",
            "participant_id": pid,
            "min_incarnation": inc,
            "reason": reason,
            "revocation_record_raw": rev_raw,
        }
    if action == "quarantine" and rounds >= 2:
        return {
            "action": "quarantine",
            "participant_id": pid,
            "weight_scale": 0.0,
            "revocation_record_raw": None,
        }
    if action == "throttle":
        return {
            "action": "throttle",
            "participant_id": pid,
            "weight_scale": 0.5,
            "revocation_record_raw": None,
        }
    return {
        "action": "none",
        "participant_id": pid,
        "weight_scale": 1.0,
        "revocation_record_raw": None,
    }


def consume_reputation_records(
    raw_records: list[bytes] | tuple[bytes, ...],
    *,
    run_object: Mapping[str, Any],
    trusted_reporter_pubkeys: Mapping[str, bytes],
    validator_seeds: Mapping[str, bytes] | None = None,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Validator-side consumer for a batch of home-signed reputation records."""
    out: list[dict[str, Any]] = []
    for raw in raw_records:
        out.append(
            act_on_reputation_record(
                raw,
                run_object=run_object,
                trusted_reporter_pubkeys=trusted_reporter_pubkeys,
                validator_seeds=validator_seeds,
                now_ms=now_ms,
            )
        )
    return out
