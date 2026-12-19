"""Per-contributor clip and screen. Pure: no store, no clock, no defaults.

Parameters come from a sealed top-level ``aggregation_policy`` record
(C-RC2-42.5). Missing, unknown, and mistyped records fail closed. The
screen does not read ``limits`` or ``timing`` for these knobs, and it does
not branch on the declared malicious fraction or the false-ejection ceiling.

[DECISION T2-ORDER] Replay, then the hard norm cap, then cosine, then the
stale-norm band. An over-ratio packet is REFUSED_LIMIT even when it also
points backward.

[DECISION T2-NORM] ``declared_norm`` is the magnitude F already accepted.
This module does not compare it to a second sum of squares. The single
equality is ``TrunkRounds._verify_packet`` against the injected
``payload_norm``. A mismatch is not REFUSED_DIGEST here. A non-finite or
negative declared magnitude is REFUSED_LIMIT.

[DECISION T2-STALE] REFUSED_EPOCH is the norm band
``(stale_ratio, norm_ratio]`` on ``declared_norm`` versus the reference
norm: a declared norm above ``stale_ratio`` times the reference, and not
already over the hard cap. It is not a staleness test. A declared norm at
or under that multiple is not refused here, even when the computation is
old. Mismatch and a future base are ``REFUSED_BINDING``. Age is T5's
(C-RC2-55.8). This screen does not refuse age.
INCARNATION_STALE stays an identity code. No new DynStatus is added.

[DECISION T2-FLOOR] ``terminal_merge_weight`` is the only merge-weight
floor: ``floor(actual_tokens × staleness × probation × reputation)``.
``staleness`` is the Fraction T5 ``staleness_weight`` returns. An int is
refused. T2 does not copy the staleness schedule.

[DECISION T2-SEEN] The seen key is (participant_id, SHA-256(payload)).
Incarnation is not part of the key. Every structurally valid payload is
recorded, kept or refused, so a later copy is REFUSED_REPLAY before geometry.

[DECISION T2-DIRECTION] The norm cap and the stale-norm band compare
``declared_norm`` to the caller reference magnitude for the whole call.
Clip scales the decoded vector against that same reference magnitude.
Cosine uses a direction that starts at that reference and adds each kept
clipped vector. Honest packets therefore cannot inflate the norm
denominator and let a later scaled packet through.

[DECISION T2-ROUND] Each ``screen`` call is one round: the direction is
fresh, and the seen set on ``RoundScreen`` survives across calls so a later
round can refuse a replay. Packet bytes, declared norms, and identities are
not rewritten.

[DECISION T2-FINITE] A comparison that is not a finite float fails closed.
A non-finite norm product is REFUSED_LIMIT. A non-finite cosine, or a
non-finite running-direction norm, is REFUSED_LIMIT. NaN does not pass the
floor. Cosine products are taken after a power-of-two rescaling, so
underflow cannot turn a backward vector into cosine 1. A clipped vector
that is not finite is REFUSED_LIMIT and is not added
to the direction. A zero, empty, or non-finite reference is still
REFUSED_POLICY, and the payload is recorded first so a later copy is
REFUSED_REPLAY (T2-SEEN).
"""

from __future__ import annotations

import hashlib
import math
from itertools import chain,repeat
from operator import add,mul
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus


POLICY_KEYS = (
    "v",
    "clip_ratio_ppm",
    "norm_ratio_ppm",
    "stale_ratio_ppm",
    "cosine_floor_ppm",
    "reputation_decay_ppm",
    "malicious_fraction_ppm",
    "false_ejection_ceiling_ppm",
)
_POLICY_FIELDS = frozenset(POLICY_KEYS)
_RATIO_CAP = 1_000_000_000
_PPM_CAP = 1_000_000
_U64 = 1 << 64


def _dense_float_peak(vector):
    if type(vector) is tuple and len(vector) >= 4096:
        peak = getattr(cbor._native_container_encode, 'float_peak', None)
        if peak is not None:
            return peak(vector)
    return None


def _all_finite(vector):
    peak = _dense_float_peak(vector)
    return math.isfinite(peak) if peak is not None else all(map(math.isfinite, vector))


def _dense_square_sum(vector, exponent):
    if type(vector) is tuple and 4096 <= len(vector) <= 1 << 21:
        squares = getattr(cbor._native_container_encode, 'float_squares', None)
        if squares is not None:
            raw = squares(vector, exponent)
            if raw is not None:
                return sum(memoryview(raw).cast('d'))
    return None


def measured_norm(vector) -> float:
    """Sum of squares, matching the T7 fixture norm so a declared f64be compares equal."""
    if type(vector) is tuple:
        squared = _dense_square_sum(vector, 0)
        if squared is not None:
            return math.sqrt(squared)
        return math.sqrt(sum(map(mul,vector,vector)))
    return math.sqrt(sum(component * component for component in vector))


def _status(status: DynStatus, detail: str) -> DynError:
    return DynError(status, detail)


def _uint(value) -> bool:
    return type(value) is int and 0 <= value < _U64


def checked_policy(values) -> dict:
    """Fail closed on the flat aggregation_policy map. No key is filled in.

    C-RC2-55.9: absent → MISSING_FIELD; unknown key or ``v`` above 1 →
    UNKNOWN_FIELD; wrong type or bound → RECORD_REJECTED; oversize is
    REFUSED_LIMIT in ``load_aggregation_policy``. A nested ``limits`` or
    ``timing`` map is RECORD_REJECTED. REFUSED_POLICY is a screen decision,
    not a record fault.
    """
    if type(values) is not dict:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy")
    # [DECISION T2-NEST] Before the unknown-key check. Otherwise a nested
    # limits map is only UNKNOWN_FIELD and the record fault is invisible.
    for key in ("limits", "timing"):
        if key in values and type(values[key]) is dict:
            raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy nested " + key)
    extra = values.keys() - _POLICY_FIELDS
    if extra:
        raise _status(DynStatus.UNKNOWN_FIELD, "aggregation_policy")
    missing = _POLICY_FIELDS - values.keys()
    if missing:
        raise _status(DynStatus.MISSING_FIELD, "aggregation_policy." + sorted(missing)[0])
    out = {}
    for key in POLICY_KEYS:
        item = values[key]
        if not _uint(item):
            raise _status(DynStatus.RECORD_REJECTED, key)
        out[key] = item
    if out["v"] != 1:
        status = DynStatus.UNKNOWN_FIELD if out["v"] > 1 else DynStatus.RECORD_REJECTED
        raise _status(status, "aggregation_policy.v")
    norm_ratio = out["norm_ratio_ppm"]
    clip_ratio = out["clip_ratio_ppm"]
    stale_ratio = out["stale_ratio_ppm"]
    if not 1 <= norm_ratio <= _RATIO_CAP or not 1 <= clip_ratio <= norm_ratio:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy clip/norm")
    if not 1 <= stale_ratio <= norm_ratio:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy stale")
    if out["cosine_floor_ppm"] > _PPM_CAP or out["reputation_decay_ppm"] > _PPM_CAP:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy ppm")
    if out["false_ejection_ceiling_ppm"] > _PPM_CAP:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy ceiling")
    fraction = out["malicious_fraction_ppm"]
    if not 0 < fraction < _PPM_CAP:
        raise _status(DynStatus.RECORD_REJECTED, "aggregation_policy fraction")
    return out


def load_aggregation_policy(run_object) -> dict:
    """Read the sealed record. A missing limits cap fails closed; it is not a default."""
    if not isinstance(run_object, Mapping) or "aggregation_policy" not in run_object:
        raise _status(DynStatus.MISSING_FIELD, "aggregation_policy")
    policy = checked_policy(run_object["aggregation_policy"])
    limits = run_object.get("limits") if isinstance(run_object, Mapping) else None
    if type(limits) is not dict or "max_value_bytes" not in limits:
        raise _status(DynStatus.MISSING_FIELD, "limits.max_value_bytes")
    cap = limits["max_value_bytes"]
    if not _uint(cap) or cap < 1:
        raise _status(DynStatus.RECORD_REJECTED, "limits.max_value_bytes")
    encoded = cbor.encode(policy)
    if len(encoded) > cap:
        raise _status(DynStatus.REFUSED_LIMIT, "aggregation_policy")
    return policy


def _factor(value, detail: str) -> Fraction:
    """A nonnegative rational. An int has already been floored."""
    if type(value) is not Fraction or value < 0:
        raise _status(DynStatus.RECORD_REJECTED, detail)
    return value


def terminal_merge_weight(actual_tokens, staleness, probation, reputation) -> int:
    """The merge weight. One floor at the end of the product.

    ``staleness`` is T5 ``staleness_weight`` (a Fraction, never a floored
    int). ``probation`` is exactly 0 or exactly 1. ``reputation`` is a
    nonnegative rational: 1/1 for ``equal-node`` and ``tokens``, the score
    for ``reputation``. Flooring a factor first can change the integer
    (7 × 2/3 × 2/3 is 3 once and 2 if floored in the middle).
    """
    if type(actual_tokens) is not int or not 1 <= actual_tokens < _U64:
        raise _status(DynStatus.REFUSED_LIMIT, "actual_tokens")
    stale = _factor(staleness, "staleness")
    prob = _factor(probation, "probation")
    if prob not in (Fraction(0, 1), Fraction(1, 1)):
        raise _status(DynStatus.REFUSED_POLICY, "probation")
    rep = _factor(reputation, "reputation")
    product = Fraction(actual_tokens, 1) * stale * prob * rep
    floored = product.numerator // product.denominator
    if floored < 0 or floored >= _U64:
        raise _status(DynStatus.REFUSED_LIMIT, "merge weight")
    return floored


def _components(vector):
    if isinstance(vector, (str, bytes, bytearray)) or not isinstance(vector, tuple):
        return None
    if type(vector) is tuple:
        # Every scalar is still type checked and converted. Exact tuples and
        # exact int/float elements are immutable; the two passes cannot change
        # inputs between validation and conversion. Subclasses keep the owning
        # one-pass path below, including their original iterator semantics.
        if _dense_float_peak(vector) is not None:
            return vector
        kinds = set(map(type, vector))
        if not kinds <= {int, float}:
            return None
        if kinds <= {float}:
            return vector
        try:return tuple(map(float,vector))
        except (OverflowError,ValueError):return None
    out = []
    for item in vector:
        if type(item) is bool or type(item) not in (int, float):
            return None
        try:
            out.append(float(item))
        except (OverflowError, ValueError):
            return None
    return tuple(out)


def _reference_and_norm(reference):
    if isinstance(reference, (str, bytes, bytearray)) or not isinstance(reference, (tuple, list)):
        raise _status(DynStatus.RECORD_REJECTED, "reference")
    parsed = _components(tuple(reference))
    if parsed is None:
        raise _status(DynStatus.RECORD_REJECTED, "reference")
    if not parsed or not _all_finite(parsed):
        return None, 0.0
    norm = measured_norm(parsed)
    return (parsed if norm != 0.0 else None), norm


def _exceeds(measured: float, reference_norm: float, ratio_ppm: int) -> bool:
    """True when the packet is outside the ratio, or the product is not finite.

    Boundary equality stays inside the ratio. ``inf > inf`` is false in IEEE
    arithmetic, so a non-finite product is an explicit refusal rather than a keep.
    """
    left = measured * _PPM_CAP
    right = reference_norm * ratio_ppm
    if not math.isfinite(left) or not math.isfinite(right):
        return True
    return left > right


def _cosine(left, right) -> float:
    """Cosine after a power-of-two rescaling.

    Raw products of subnormal components underflow. A backward pair can then
    report cosine 1 and pass the floor. Dividing by ``2^exp`` brings the
    largest magnitude into ``[0.5, 1)`` before any product.
    """
    equal = left == right
    peak = _dense_float_peak(left) if equal else None
    if peak is None or not math.isfinite(peak):
        peak = max(chain((0.0,), map(abs, left))) if equal else max(chain((0.0,),map(abs,left),map(abs,right)))
    if peak == 0.0:
        return 0.0
    if not math.isfinite(peak):
        return math.nan
    exponent = -math.frexp(peak)[1]
    # Scaling each component avoids constructing an overflowing reciprocal
    # when peak itself is subnormal.
    if equal:
        # The reference and the decoded packet can have identical coefficients.
        # Keep the rounded square root and product even for a self comparison.
        dot = _dense_square_sum(left, exponent)
        if dot is None:
            left_s = tuple(map(math.ldexp,left,repeat(exponent)))
            dot = sum(map(mul, left_s, left_s))
        norm = math.sqrt(dot)
        scale = norm * norm
    else:
        left_s = tuple(map(math.ldexp,left,repeat(exponent)))
        right_s = tuple(map(math.ldexp,right,repeat(exponent)))
        scale = measured_norm(left_s) * measured_norm(right_s)
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return math.nan
    if not equal:
        dot = sum(map(mul,left_s,right_s))
    if not math.isfinite(dot):
        return math.nan
    return dot / scale


@dataclass(frozen=True)
class ContributionView:
    """One already-decoded contribution. Signature and freeze checks belong to F."""

    participant_id: str
    incarnation: int
    sequence: int
    vector: tuple
    declared_norm: float
    payload: bytes


@dataclass(frozen=True)
class Screened:
    view: ContributionView
    clipped: tuple


def _shape(view: ContributionView):
    if not isinstance(view, ContributionView):
        return DynStatus.RECORD_REJECTED
    if not ids.is_hex64(view.participant_id):
        return DynStatus.RECORD_REJECTED
    if type(view.incarnation) is not int or not 1 <= view.incarnation < _U64:
        return DynStatus.RECORD_REJECTED
    if type(view.sequence) is not int or not 0 <= view.sequence < _U64:
        return DynStatus.RECORD_REJECTED
    if type(view.payload) is not bytes:
        return DynStatus.RECORD_REJECTED
    if _components(view.vector if isinstance(view.vector, tuple) else None) is None:
        return DynStatus.RECORD_REJECTED
    declared = view.declared_norm
    if type(declared) is bool or not isinstance(declared, (int, float)):
        return DynStatus.RECORD_REJECTED
    return None


def clip_contribution(vector, reference, policy) -> tuple:
    """Return a new vector clipped to ``clip_ratio`` times the reference norm.

    The input tuple is not mutated. Packet bytes, the declared norm, and the
    identity are left to the caller; this function does not rewrite them.
    """
    policy = checked_policy(policy)
    if isinstance(vector, (str, bytes, bytearray)) or not isinstance(vector, (tuple, list)):
        raise _status(DynStatus.REFUSED_LIMIT, "vector")
    parsed = _components(tuple(vector))
    if parsed is None or not _all_finite(parsed):
        raise _status(DynStatus.REFUSED_LIMIT, "vector")
    ref, reference_norm = _reference_and_norm(reference)
    if ref is None:
        raise _status(DynStatus.REFUSED_POLICY, "reference")
    if len(parsed) != len(ref):
        raise _status(DynStatus.REFUSED_POLICY, "dimension")
    return _clip(parsed, measured_norm(parsed), reference_norm, policy)


def _clip(vector, measured, reference_norm, policy) -> tuple:
    if measured == 0.0 or not _exceeds(measured, reference_norm, policy["clip_ratio_ppm"]):
        return tuple(vector)
    scale = (reference_norm * policy["clip_ratio_ppm"] / _PPM_CAP) / measured
    return tuple(component * scale for component in vector)


def _note(view: ContributionView, seen: set):
    """Record a structurally valid payload. A repeat is REFUSED_REPLAY."""
    digest = hashlib.sha256(view.payload).digest()
    key = (view.participant_id, digest)
    if key in seen:
        return DynStatus.REFUSED_REPLAY
    seen.add(key)
    return None


def _screen_packet(view: ContributionView, direction, reference, reference_norm: float, policy, seen: set):
    """Return the clipped coefficients or the first original refusal."""
    vector = _components(view.vector)
    replay = _note(view, seen)
    if replay is not None:
        return replay
    if not _all_finite(vector):
        return DynStatus.REFUSED_LIMIT
    if len(vector) != len(direction):
        return DynStatus.REFUSED_POLICY
    measured = measured_norm(vector)
    if not math.isfinite(measured):
        return DynStatus.REFUSED_LIMIT
    # [DECISION T2-NORM] Do not compare ``declared`` to ``measured``.
    # F's payload_norm equality is the only digest check. A second sum
    # refuses an honest contributor when the formulas differ.
    try:
        declared = float(view.declared_norm)
    except OverflowError:
        return DynStatus.REFUSED_LIMIT
    if not math.isfinite(declared) or declared < 0.0:
        return DynStatus.REFUSED_LIMIT
    if _exceeds(declared, reference_norm, policy["norm_ratio_ppm"]):
        return DynStatus.REFUSED_LIMIT
    direction_norm = reference_norm if direction is reference else measured_norm(direction)
    if not math.isfinite(direction_norm):
        return DynStatus.REFUSED_LIMIT
    cosine = _cosine(vector, direction)
    cosine_ppm = cosine * _PPM_CAP
    if not math.isfinite(cosine) or not math.isfinite(cosine_ppm):
        return DynStatus.REFUSED_LIMIT
    if cosine_ppm <= policy["cosine_floor_ppm"]:
        return DynStatus.REFUSED_POLICY
    # [DECISION T2-STALE] Norm band, not a staleness test. Equality stays inside.
    if _exceeds(declared, reference_norm, policy["stale_ratio_ppm"]):
        return DynStatus.REFUSED_EPOCH
    return _clip(vector, measured, reference_norm, policy)


def screen_contribution(packets, reference, policy, seen, *, zero_weight=frozenset()) -> tuple[list[Screened], list]:
    """Screen one round. ``seen`` is the caller's replay set and is updated in place.

    A zero, empty, or non-finite reference refuses every well-formed packet
    with REFUSED_POLICY. The payload is still recorded, so a later copy is
    REFUSED_REPLAY rather than a fresh geometry decision.
    """
    policy = checked_policy(policy)
    if type(seen) is not set:
        raise _status(DynStatus.RECORD_REJECTED, "seen")
    if type(zero_weight) is not frozenset or any(type(k) is not tuple or len(k) != 2
            or not ids.is_hex64(k[0]) or type(k[1]) is not bytes or len(k[1]) != 32 for k in zero_weight):
        raise _status(DynStatus.RECORD_REJECTED, "zero_weight")
    if not isinstance(packets, (list, tuple)):
        raise _status(DynStatus.RECORD_REJECTED, "packets")
    reference, reference_norm = _reference_and_norm(reference)
    refused = []
    valid = []
    for packet in packets:
        if not isinstance(packet, ContributionView):
            refused.append((packet, DynStatus.RECORD_REJECTED))
            continue
        status = _shape(packet)
        if status is not None:
            refused.append((packet, status))
            continue
        valid.append(packet)
    valid.sort(key=lambda packet: (packet.participant_id, packet.incarnation, packet.sequence,
                                   hashlib.sha256(packet.payload).digest(), packet.payload))
    if reference is None:
        for packet in valid:
            replay = _note(packet, seen)
            refused.append((packet, DynStatus.REFUSED_POLICY if replay is None else replay))
        return [], refused
    kept = []
    direction = reference
    for index, packet in enumerate(valid):
        clipped = _screen_packet(packet, direction, reference, reference_norm, policy, seen)
        if isinstance(clipped, DynStatus):
            refused.append((packet, clipped))
            continue
        if not _all_finite(clipped):
            refused.append((packet, DynStatus.REFUSED_LIMIT))
            continue
        kept.append(Screened(packet, clipped))
        # Zero terminal weight keeps the admitted packet/accounting (T5 age is
        # not a refusal) but cannot rotate the reference for later packets.
        if index + 1 < len(valid) and (packet.participant_id, hashlib.sha256(packet.payload).digest()) not in zero_weight:
            direction = tuple(map(add,direction,clipped))
    return kept, refused


class RoundScreen:
    """Seen-set for one relay. Direction state is rebuilt on every ``screen`` call."""

    def __init__(self):
        self.seen: set = set()

    def screen(self, packets, reference, policy, *, zero_weight=frozenset()):
        return screen_contribution(packets, reference, policy, self.seen, zero_weight=zero_weight)
