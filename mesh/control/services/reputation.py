"""Reputation weights and the services/0 reputation row.

The screen does not write this row. ``weight_for`` is pure. ``ReputationLedger``
commits one row per participant incarnation through the existing receipt
protocol. Production composition supplies ReputationWriterInputs with the
existing election and authenticated committed-decision source. This module
never invents a members snapshot or creates a second election.

[DECISION T2-DEN] The score denominator is fixed at 1_000_000. No float
enters ``weight_for`` or ``quorum_holds``.

[DECISION T2-WEIGHT] The merge weight is ``terminal_merge_weight``: one floor
of ``actual_tokens × staleness × probation × reputation`` (C-RC2-55.7).
``staleness`` is T5's Fraction. Probation is the 0/1 bit from
``admission_queue.contribution_weight`` with base 1, not a second floor.
A well-formed ejection sets the reputation factor to 0. ``tokens`` is the
degenerate score 1/1 and ignores the stored score. ``equal-node`` uses the
same 1/1 factor for the merge weight. Its quorum unit stays the A6-07 count
and is not this return value (C-RC2-55.6). The retained constructor without
writer inputs stays strictly v1; production v2 requires the authenticated path.
"""

from __future__ import annotations

from fractions import Fraction
from dataclasses import dataclass
import time

from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.services.admission_queue import contribution_weight
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus
from mesh.runtime.aggregation.robust import checked_policy, terminal_merge_weight


SCORE_SCALE = 1_000_000
_U64 = 1 << 64
# C-RC2-55.6. Schema acceptance is ask T2-A1-SCHEMA. v1 still rejects these.
WEIGHT_MODES = frozenset(("equal-node", "tokens", "reputation"))

# [DECISION T2-T3-EJECT] Input shape until T3 seals the services/0 record.
EJECTION_FIELDS = frozenset(("v", "participant_id", "incarnation", "evidence_cid"))


def _check(row: dict) -> None:
    if row["score_den"] != SCORE_SCALE or row["score_num"] > row["score_den"]:
        raise DynError(DynStatus.RECORD_REJECTED, "reputation score")
    if row["incarnation"] < 1 or row["round_id"] < 1 or row["term"] < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "reputation counters")


REPUTATION_RECORD = S.Schema(
    "reputation",
    (
        S.F("v", S.UINT),
        *S.context_fields(),
        S.F("participant_id", S.HEX64),
        S.F("incarnation", S.UINT),
        S.F("round_id", S.UINT),
        S.F("event", S.TSTR, choices=("accepted", "refused")),
        S.F("score_num", S.UINT),
        S.F("score_den", S.UINT),
        S.F("accepted_count", S.UINT),
        S.F("refused_count", S.UINT),
        S.F("policy_cid", S.CID),
        S.F("term", S.UINT),
    ),
    validator=_check,
)


def _u64(value, status: DynStatus, detail: str) -> int:
    if type(value) is not int or value < 0 or value >= _U64:
        raise DynError(status, detail)
    return value


def fold_score(num: int, den: int, event: str, decay_ppm: int) -> tuple[int, int]:
    """One reputation step. Decay 0 leaves the score unchanged. Denominator stays put."""
    if den != SCORE_SCALE or type(num) is not int or not 0 <= num <= den:
        raise DynError(DynStatus.RECORD_REJECTED, "score")
    decay = _u64(decay_ppm, DynStatus.RECORD_REJECTED, "reputation_decay_ppm")
    if decay > SCORE_SCALE:
        raise DynError(DynStatus.RECORD_REJECTED, "reputation_decay_ppm")
    if event == "refused":
        num = num * (SCORE_SCALE - decay) // SCORE_SCALE
    elif event == "accepted":
        num = min(den, num + den * decay // SCORE_SCALE)
    else:
        raise DynError(DynStatus.RECORD_REJECTED, "event")
    return num, den


def next_row(prior, *, participant_id, incarnation, round_id, event, decay_ppm,
             policy_cid, binding) -> dict:
    """Pure row. The same event sequence yields the same canonical bytes."""
    if not ids.is_hex64(participant_id):
        raise DynError(DynStatus.REFUSED_POLICY, "participant_id")
    incarnation = _u64(incarnation, DynStatus.REFUSED_POLICY, "incarnation")
    round_id = _u64(round_id, DynStatus.REFUSED_POLICY, "round_id")
    if incarnation < 1 or round_id < 1:
        raise DynError(DynStatus.REFUSED_POLICY, "identity")
    if not ids.is_cid(policy_cid):
        raise DynError(DynStatus.REFUSED_POLICY, "policy_cid")
    bound = S.LINEAGE_BINDING.validate(binding)
    if prior is None:
        num, den = SCORE_SCALE, SCORE_SCALE
        accepted = refused = 0
        term = 1
    else:
        prior = REPUTATION_RECORD.validate(dict(prior))
        if prior["participant_id"] != participant_id or prior["incarnation"] != incarnation:
            raise DynError(DynStatus.REFUSED_STATE, "reputation identity")
        for key in ("run_genesis_id", "run_id", "lineage_id"):
            if prior[key] != bound[key]:
                raise DynError(DynStatus.REFUSED_BINDING, "reputation binding")
        if round_id < prior["round_id"]:
            raise DynError(DynStatus.REFUSED_PREDECESSOR, "reputation round")
        if round_id == prior["round_id"]:
            raise DynError(DynStatus.REFUSED_STATE, "one reputation event per round")
        num, den = prior["score_num"], prior["score_den"]
        accepted, refused = prior["accepted_count"], prior["refused_count"]
        term = prior["term"] + 1
    num, den = fold_score(num, den, event, decay_ppm)
    if event == "accepted":
        accepted += 1
    else:
        refused += 1
    if accepted >= _U64 or refused >= _U64 or term >= _U64:
        raise DynError(DynStatus.REFUSED_LIMIT, "reputation counters")
    row = {
        "v": 1,
        "run_genesis_id": bound["run_genesis_id"],
        "run_id": bound["run_id"],
        "lineage_id": bound["lineage_id"],
        "participant_id": participant_id,
        "incarnation": incarnation,
        "round_id": round_id,
        "event": event,
        "score_num": num,
        "score_den": den,
        "accepted_count": accepted,
        "refused_count": refused,
        "policy_cid": bytes(policy_cid),
        "term": term,
    }
    return REPUTATION_RECORD.validate(row)


def _ejected(ejection, participant_id, incarnation) -> bool:
    if ejection is None:
        return False
    if type(ejection) is not dict or set(ejection) != EJECTION_FIELDS:
        raise DynError(DynStatus.REFUSED_POLICY, "ejection")
    if (type(ejection["v"]) is not int or ejection["v"] != 1
            or ejection["participant_id"] != participant_id
            or type(ejection["incarnation"]) is not int or ejection["incarnation"] != incarnation
            or ejection["incarnation"] < 1):
        raise DynError(DynStatus.REFUSED_POLICY, "ejection identity")
    if not ids.is_cid(ejection["evidence_cid"]):
        raise DynError(DynStatus.REFUSED_POLICY, "ejection cid")
    return True


def _reputation_factor(mode, score_num, score_den) -> Fraction:
    """1/1 for equal-node and tokens. The score for reputation."""
    if mode in ("equal-node", "tokens"):
        return Fraction(1, 1)
    if mode != "reputation":
        raise DynError(DynStatus.REFUSED_POLICY, "weight_mode")
    if type(score_num) is not int or type(score_den) is not int or score_den != SCORE_SCALE \
            or not 0 <= score_num <= score_den:
        raise DynError(DynStatus.REFUSED_POLICY, "score")
    return Fraction(score_num, score_den)


def weight_for(participant_id, incarnation, *, mode, actual_tokens, staleness, member, settings,
               now_ms, score_num=None, score_den=None, ejection=None,
               evidence=None, verify_completion=None) -> int:
    """Integer merge weight. Caller supplies the pinned member snapshot, the clock, and T5's staleness Fraction.

    The return is the merge weight, not the equal-node quorum unit. That unit
    stays 1 per accepted contributor (A6-07). Probation changes this merge
    weight and does not change that count.
    """
    if not ids.is_hex64(participant_id):
        raise DynError(DynStatus.REFUSED_POLICY, "participant_id")
    if type(incarnation) is not int or not 1 <= incarnation < _U64:
        raise DynError(DynStatus.REFUSED_POLICY, "incarnation")
    if type(member) is not dict or member.get("participant_id") != participant_id \
            or member.get("incarnation") != incarnation:
        raise DynError(DynStatus.REFUSED_BINDING, "member snapshot")
    if mode not in WEIGHT_MODES:
        raise DynError(DynStatus.REFUSED_POLICY, "weight_mode")
    reputation = _reputation_factor(mode, score_num, score_den)
    if _ejected(ejection, participant_id, incarnation):
        reputation = Fraction(0, 1)
    # Base 1 isolates the probation bit. The token product is floored once below.
    bit = contribution_weight(member, settings, now_ms=now_ms, base_weight=1,
                              evidence=evidence, verify_completion=verify_completion)
    if bit not in (0, 1):
        raise DynError(DynStatus.REFUSED_POLICY, "probation")
    return terminal_merge_weight(actual_tokens, staleness, Fraction(bit, 1), reputation)


def quorum_holds(committed, frozen, *, w_min, f_num, f_den) -> bool:
    """Integer form: ``committed * den >= max(w_min * den, num * frozen)``.

    Products that do not fit in a uint64 are REFUSED_LIMIT. There is no
    rounded comparison. ``equal-node`` does not call this with token sums;
    ``quorum_for_mode`` refuses that mode. The count test passes counts here.
    """
    committed = _u64(committed, DynStatus.REFUSED_LIMIT, "committed")
    frozen = _u64(frozen, DynStatus.REFUSED_LIMIT, "frozen")
    w_min = _u64(w_min, DynStatus.REFUSED_LIMIT, "w_min")
    f_num = _u64(f_num, DynStatus.REFUSED_LIMIT, "f_num")
    f_den = _u64(f_den, DynStatus.REFUSED_LIMIT, "f_den")
    if f_den < 1 or f_num > f_den or w_min < 1:
        raise DynError(DynStatus.REFUSED_POLICY, "quorum_f")
    left = committed * f_den
    floor = w_min * f_den
    bar = f_num * frozen
    if left >= _U64 or floor >= _U64 or bar >= _U64:
        raise DynError(DynStatus.REFUSED_LIMIT, "quorum product")
    return left >= max(floor, bar)


def quorum_for_mode(mode, committed, frozen, *, w_min, f_num, f_den) -> bool:
    """C-RC2-55.6. Integer quorum when ``weight_mode != equal-node``.

    ``equal-node`` keeps the A6-07 count test. Passing token sums to this
    function under that mode is REFUSED_POLICY, not a false quorum.
    ``committed`` and ``frozen`` are the summed integer weights for ``tokens``
    and ``reputation``.
    """
    if mode == "equal-node":
        raise DynError(DynStatus.REFUSED_POLICY, "equal-node quorum is the count test")
    if mode not in WEIGHT_MODES:
        raise DynError(DynStatus.REFUSED_POLICY, "weight_mode")
    return quorum_holds(committed, frozen, w_min=w_min, f_num=f_num, f_den=f_den)


@dataclass(frozen=True)
class ReputationWriterInputs:
    """Required production composition, borrowing the one E(reputation).

    source.keys(pid,inc,round_id) names local authenticated decision/source
    guards. source.conjoin(tx,reads,pid,inc,round_id,event,decision_digest)
    authenticates a *committed* canonical decision and its member/completion
    dependencies, adds compares, returns None, and writes nothing. Missing
    source mounts never imply acceptance. These are Python inputs, not a new
    wire record; schema/proofguard owns their authenticated projection format.
    """
    leader: T.ElectionGuard
    owner_policy: object
    run_object: dict
    fetch_blob: object
    source: object


class ReputationLedger:
    """One services/0 row per participant incarnation. Replay is the receipt, not a second write."""

    def __init__(self, store, partition: S.Partition, binding: dict, policy: dict, max_value_bytes: int,
                 *, writer: ReputationWriterInputs | None = None):
        if partition.domain != "services" or partition.partition != "0":
            raise DynError(DynStatus.REFUSED_POLICY, "reputation partition")
        self.store = store
        self.partition = partition
        self.binding = S.LINEAGE_BINDING.validate(dict(binding))
        self.policy = checked_policy(policy)
        cap = _u64(max_value_bytes, DynStatus.RECORD_REJECTED, "max_value_bytes")
        if cap < 1:
            raise DynError(DynStatus.RECORD_REJECTED, "max_value_bytes")
        self.policy_bytes = cbor.encode(self.policy)
        if len(self.policy_bytes) > max_value_bytes:
            raise DynError(DynStatus.REFUSED_LIMIT, "aggregation_policy")
        self.policy_cid = ids.cid(self.policy_bytes)
        self._lineage_bytes = S.LINEAGE_BINDING.encode(self.binding)
        self.max_value_bytes = min(cap, T.MAX_VALUE_BYTES)
        self.writer = writer
        self.run_object = None
        if writer is not None:
            from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy, owner_run_object
            if type(writer) is not ReputationWriterInputs or type(writer.owner_policy) is not OwnerPolicy:
                raise DynError(DynStatus.REFUSED_AUTH, "authenticated reputation writer required")
            self.run_object = owner_run_object(writer.run_object, writer.owner_policy)
            if (self.run_object['v'] != 2 or S.binding_of(self.run_object) != S.binding_of(self.binding)
                    or self.run_object['aggregation_policy'] != self.policy
                    or cap != self.run_object['limits']['max_value_bytes']):
                raise DynError(DynStatus.REFUSED_POLICY, "reputation writer policy")
            T.require_service(writer.leader, partition, 'reputation')
            if not callable(writer.fetch_blob) or not all(callable(getattr(writer.source, k, None))
                                                         for k in ('keys', 'conjoin')):
                raise DynError(DynStatus.RETRY_UNAVAILABLE, "reputation decision source missing")

    def suffix(self, participant_id: str, incarnation: int) -> str:
        return S.rest("reputation", participant_id, incarnation)

    def commit(self, participant_id: str, incarnation: int, round_id: int, event: str,
               *, decision_digest=None, deadline=None) -> T.Outcome:
        try:
            if not ids.is_hex64(participant_id):
                raise DynError(DynStatus.REFUSED_POLICY, "participant_id")
            if event not in ("accepted", "refused"):
                raise DynError(DynStatus.REFUSED_POLICY, "reputation event")
            # Range-check before any path or hash. A negative component raises
            # ValueError from the key grammar; a uint past 2^64 raises
            # CanonicalError from the payload hash. Both are refusals.
            incarnation = _u64(incarnation, DynStatus.REFUSED_POLICY, "incarnation")
            round_id = _u64(round_id, DynStatus.REFUSED_POLICY, "round_id")
            if incarnation < 1 or round_id < 1:
                raise DynError(DynStatus.REFUSED_POLICY, "identity")
            suffix = self.suffix(participant_id, incarnation)
            payload = {
                "v": 1,
                "participant_id": participant_id,
                "incarnation": incarnation,
                "round_id": round_id,
                "event": event,
                "policy_cid": self.policy_cid,
            }
            phash = T.payload_hash(payload)
            source_keys = ()
            if self.writer is not None:
                if type(decision_digest) is not bytes or len(decision_digest) != 32:
                    raise DynError(DynStatus.REFUSED_RECEIPT, "committed decision digest required")
                if type(deadline) not in (int, float) or not time.monotonic() < deadline < float('inf'):
                    raise DynError(DynStatus.REFUSED_DEADLINE, "original writer deadline required")
                source_keys = tuple(self.writer.source.keys(participant_id, incarnation, round_id))
                if (not source_keys or len(set(source_keys)) != len(source_keys)
                        or any(type(k) is not str or not k for k in source_keys)):
                    raise DynError(DynStatus.REFUSED_AUTH, "exact reputation source keys required")
                payload['decision_digest'] = decision_digest
                phash = T.payload_hash(payload)
            # CONTRACTS T2-LEDGER includes event in q. The subject's row CAS
            # and next_row enforce exactly one event per round across both q's.
            q = T.q_key("t2-reputation", participant_id, incarnation, round_id, event)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (ValueError, cbor.CanonicalError) as exc:
            return T.Outcome(DynStatus.REFUSED_POLICY, detail=str(exc))
        decay = self.policy["reputation_decay_ppm"]
        lineage_bytes = self._lineage_bytes

        def build(reads: T.Reads) -> T.Txn:
            tx = T.Txn(self.partition)
            tx.lineage(self.binding)
            if self.writer is None:
                # Retained strict-v1 component API. It cannot write under v2 Q.
                tx.policy(reads.get("policy"))
            else:
                if time.monotonic() >= deadline:
                    raise DynError(DynStatus.REFUSED_DEADLINE, "reputation deadline")
                self.writer.owner_policy.check(self.run_object, reads.get('policy'), self.writer.fetch_blob)
                tx.policy(reads.get('policy'), supported_versions=(2,))
                guard = self.writer.leader
                if reads.get(guard.suffix) is None or (reads.get(guard.suffix).value,
                        reads.get(guard.suffix).mod_revision, reads.get(guard.suffix).lease) != (
                        guard.value, guard.leader_revision, guard.lease_id):
                    raise DynError(DynStatus.RETRY_NOT_LEADER, "reputation election lost")
                tx.leader(guard, service='reputation')
                source_tx = T.Txn(self.partition)
                result = self.writer.source.conjoin(source_tx, reads, participant_id, incarnation,
                                                    round_id, event, decision_digest)
                if result is not None or source_tx.success:
                    raise DynError(DynStatus.REFUSED_AUTH, "decision source must only compare")
                for key in source_keys:
                    if self.partition.key(key) not in reads.rows:
                        raise DynError(DynStatus.RETRY_UNAVAILABLE, "decision source missing from cut")
                    tx.row(key, reads.get(key))
                for compare in source_tx.compares:
                    if compare not in tx.compares:
                        tx.compares.append(compare)
                tx.guarded.extend(k for k in source_tx.guarded if k not in tx.guarded)
            current = reads.get(suffix)
            prior = None if current is None else REPUTATION_RECORD.decode(current.value)
            if self.writer is not None and prior is not None and prior['policy_cid'] != self.policy_cid:
                raise DynError(DynStatus.REFUSED_POLICY, "reputation policy changed")
            row = next_row(
                prior, participant_id=participant_id, incarnation=incarnation, round_id=round_id,
                event=event, decay_ppm=decay, policy_cid=self.policy_cid, binding=self.binding,
            )
            if current is None:
                tx.absent(suffix)
            else:
                tx.row(suffix, current)
            encoded = REPUTATION_RECORD.encode(row)
            if len(encoded) > self.max_value_bytes:
                raise DynError(DynStatus.REFUSED_LIMIT, "reputation row")
            tx.put(suffix, encoded)
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        def classify(reads: T.Reads):
            lineage = reads.get("lineage")
            if lineage is None or lineage.value != lineage_bytes:
                return DynStatus.REFUSED_BINDING
            if self.writer is not None:
                g = self.writer.leader
                live = reads.get(g.suffix)
                if live is None or (live.value, live.mod_revision, live.lease) != (g.value, g.leader_revision, g.lease_id):
                    return DynStatus.RETRY_NOT_LEADER
            return None

        keys = ["lineage", "policy", suffix, *source_keys]
        if self.writer is None:
            return T.commit(self.store, self.partition, q=q, phash=phash,
                            read_suffixes=keys, build=build, classify=classify)
        keys.append(self.writer.leader.suffix)
        with self.store.request_deadline(deadline):
            return T.commit(self.store, self.partition, q=q, phash=phash,
                            read_suffixes=keys, build=build, classify=classify,
                            attempts=1, query_attempts=1)
