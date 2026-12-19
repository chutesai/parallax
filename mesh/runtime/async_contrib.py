"""T5 staleness factor. Draft row T5-WEIGHT; not contract text.

The packet already binds grant_id, base_version, actual_tokens and staleness
(B3.8). This module adds the acceptance predicate and exports
``staleness_weight(...) -> Fraction``. ``staleness_factor`` is the same
rational as a reduced ``(num, den)`` pair. It does not add a field, write a
quorum row, or change an accepted-set identity.

C-RC2-55.7: T2's ``mesh/runtime/aggregation/robust.py`` owns the merge weight
and the single terminal floor
``floor(actual_tokens × staleness × probation × reputation)``. This module
does not floor and does not multiply probation or reputation. F calls T2 only.

Every parameter is the flat RunObject ``async_policy`` record (C-RC2-42.5:
one top-level map, no nested limits or timing). C-RC2-55.9 / C-RC2-57: a
missing record or key is MISSING_FIELD, an unknown key or ``v`` above 1 or a
non-map ``limits``/``timing`` key is UNKNOWN_FIELD, a wrong type or bound is
RECORD_REJECTED, an oversize encoding is REFUSED_LIMIT, and a nested
``limits`` or ``timing`` map is RECORD_REJECTED. There is no built-in bound
or schedule.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Mapping

from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


# Closed flat set. A nested limits/timing map is not a substitute.
POLICY_FIELDS = frozenset({
    'v',
    'staleness_bound_rounds',
    'weight_denominator',
    'weight_numerators',
    'async_fraction_cap_num',
    'async_fraction_cap_den',
    'max_record_bytes',
})
_UINT64_MAX = cbor.UINT64_MAX


def _uint(value, *, zero: bool = False) -> bool:
    if type(value) is not int:
        return False
    low = 0 if zero else 1
    return low <= value <= _UINT64_MAX


def _record(policy) -> dict:
    """Validate the flat record. Callers do not get a filled-in copy.

    C-RC2-55.9 / C-RC2-57. Nested ``limits`` / ``timing`` maps are checked
    before an unknown key, so those maps are RECORD_REJECTED. A non-map
    value under those names is UNKNOWN_FIELD.
    """
    if type(policy) is not dict:
        raise DynError(D.RECORD_REJECTED, 'async_policy')
    for key in ('limits', 'timing'):
        if key in policy and type(policy[key]) is dict:
            raise DynError(D.RECORD_REJECTED, 'async_policy nested')
    extra = set(policy) - POLICY_FIELDS
    if extra:
        raise DynError(D.UNKNOWN_FIELD, 'async_policy')
    missing = POLICY_FIELDS - set(policy)
    if missing:
        raise DynError(D.MISSING_FIELD, 'async_policy.' + sorted(missing)[0])
    version = policy['v']
    if type(version) is not int:
        raise DynError(D.RECORD_REJECTED, 'async_policy.v')
    if version > 1:
        raise DynError(D.UNKNOWN_FIELD, 'async_policy.v')
    if version != 1:
        raise DynError(D.RECORD_REJECTED, 'async_policy.v')
    bound = policy['staleness_bound_rounds']
    den = policy['weight_denominator']
    nums = policy['weight_numerators']
    cap_num = policy['async_fraction_cap_num']
    cap_den = policy['async_fraction_cap_den']
    max_bytes = policy['max_record_bytes']
    if not _uint(bound, zero=True) or not _uint(den) or not _uint(max_bytes):
        raise DynError(D.RECORD_REJECTED, 'async_policy integers')
    if not _uint(cap_den) or not _uint(cap_num, zero=True) or cap_num > cap_den:
        raise DynError(D.RECORD_REJECTED, 'async_fraction_cap')
    if type(nums) is not list:
        raise DynError(D.RECORD_REJECTED, 'weight schedule')
    if len(nums) > max_bytes:
        raise DynError(D.REFUSED_LIMIT, 'async_policy')
    if len(nums) != bound + 1:
        raise DynError(D.RECORD_REJECTED, 'weight schedule length')
    previous = None
    for num in nums:
        if not _uint(num, zero=True) or num > den:
            raise DynError(D.RECORD_REJECTED, 'weight schedule entry')
        if previous is not None and num > previous:
            raise DynError(D.RECORD_REJECTED, 'weight schedule not monotone')
        previous = num
    # Staleness 0 is the synchronous case: weight exactly 1.
    if nums[0] != den:
        raise DynError(D.RECORD_REJECTED, 'staleness 0 weight must be 1')
    try:
        raw = cbor.encode(policy)
    except cbor.CanonicalError as exc:
        raise DynError(D.RECORD_REJECTED, 'async_policy encoding') from exc
    if len(raw) > max_bytes:
        raise DynError(D.REFUSED_LIMIT, 'async_policy')
    out = {key: policy[key] for key in POLICY_FIELDS}
    out['weight_numerators'] = list(nums)
    return out


def async_policy(run_object) -> dict:
    """The sealed flat record. C-RC2-55.9 codes. No filled default.

    ``limits.max_value_bytes`` is the existing B7 ceiling. This function does
    not read a bound from ``limits`` or ``timing`` and does not fill one in.
    A missing ceiling is MISSING_FIELD. A ceiling of the wrong type is
    RECORD_REJECTED. ``max_record_bytes`` above that ceiling is REFUSED_LIMIT.
    """
    if type(run_object) is not dict or 'async_policy' not in run_object:
        raise DynError(D.MISSING_FIELD, 'async_policy')
    record = _record(run_object['async_policy'])
    limits = run_object.get('limits')
    if type(limits) is not dict or 'max_value_bytes' not in limits:
        raise DynError(D.MISSING_FIELD, 'limits.max_value_bytes')
    cap = limits['max_value_bytes']
    if not _uint(cap):
        raise DynError(D.RECORD_REJECTED, 'limits.max_value_bytes')
    if record['max_record_bytes'] > cap:
        raise DynError(D.REFUSED_LIMIT, 'async_policy')
    return record


def _bound(policy) -> int:
    return _record(policy)['staleness_bound_rounds']


def version_delta(base_version, head_version) -> int:
    """Rounds the packet base lags the committed head.

    [DECISION] ``head_version`` is ``FreezeRecord.base_version``, the committed
    head the open round trains on, not ``FreezeRecord.version``. Stage 1 seals
    ``staleness`` at 0 with ``base_version`` equal to that head, so the delta
    is 0. A base ahead of the head is REFUSED_BINDING. [RULING-PENDING T-6]
    owns the unit: this compare treats the sealed uint as that round delta.
    It does not subtract raw ``served`` tokens and it is not a second clock.
    """
    for name, value in (('base_version', base_version), ('head_version', head_version)):
        if not _uint(value, zero=True):
            raise DynError(D.RECORD_REJECTED, name)
    if base_version > head_version:
        raise DynError(D.REFUSED_BINDING, 'base ahead of head')
    return head_version - base_version


def accept_window(base_version, head_version, policy) -> bool:
    """True when the base is inside the sealed round bound.

    False means the delta is past the bound: the staleness factor is ``(0, 1)``
    and the packet is still accountable. False is not a round block (A6-08)
    and is not REFUSED_BINDING. A future base raises REFUSED_BINDING instead
    of returning False. The policy is validated before the versions.
    """
    bound = _bound(policy)
    return version_delta(base_version, head_version) <= bound


def require_sealed_staleness(declared, base_version, head_version, policy) -> bool:
    """A6-05. The sealed uint must equal ``version_delta``.

    Returns the ``accept_window`` bit. A mismatch raises REFUSED_BINDING and
    does not become a zero factor. Beyond-bound with a matching seal returns
    False. C-RC2-55.8: that false is not REFUSED_BINDING. Age past the bound
    stays on the round. T2's screen at ``fold_inputs`` is the other half of
    the F mount and owns the terminal floor.
    """
    bound = _bound(policy)
    delta = version_delta(base_version, head_version)
    if type(declared) is not int or declared != delta:
        raise DynError(D.REFUSED_BINDING, 'sealed staleness')
    return delta <= bound


def staleness_factor(staleness, policy) -> tuple[int, int]:
    """Reduced ``(num, den)`` for T2. Never a floored int.

    Age 0 is ``(1, 1)``. Past the sealed bound is ``(0, 1)``. ``den >= 1``.
    T2 multiplies this pair with ``actual_tokens``, probation, and reputation
    and applies one floor. This function does not multiply those factors.
    """
    record = _record(policy)
    if not _uint(staleness, zero=True):
        raise DynError(D.RECORD_REJECTED, 'staleness')
    if staleness > record['staleness_bound_rounds']:
        return (0, 1)
    weight = Fraction(record['weight_numerators'][staleness], record['weight_denominator'])
    return (weight.numerator, weight.denominator)


def staleness_weight(staleness, policy) -> Fraction:
    """Same rational as ``staleness_factor``. No float and no floor."""
    num, den = staleness_factor(staleness, policy)
    return Fraction(num, den)


def sealed_staleness_weight(declared, base_version, head_version, policy) -> Fraction:
    """Authenticate the age before looking up its exact T2 factor.

    A matching seal past the window returns Fraction(0); a future base or
    misbound seal refuses. Callers retain the original accepted identity even
    when this factor is zero. This is a predicate, not a work-proof verifier.
    """
    require_sealed_staleness(declared, base_version, head_version, policy)
    return staleness_weight(declared, policy)


def effective_merge_weight(actual_tokens, staleness, policy) -> Fraction:
    """Unfloored ``actual_tokens × staleness_factor``. Not the terminal weight.

    Staleness 0 is ``(1, 1)``, so the rational equals ``actual_tokens``
    (B3.8.1). The accepted-set field is not rewritten. T2 owns
    ``floor(actual_tokens × staleness × probation × reputation)``. The policy
    is validated before the packet fields.
    """
    record = _record(policy)
    if not _uint(actual_tokens):
        raise DynError(D.RECORD_REJECTED, 'actual_tokens')
    num, den = staleness_factor(staleness, record)
    merged = Fraction(actual_tokens * num, den)
    if merged.numerator > _UINT64_MAX:
        raise DynError(D.REFUSED_LIMIT, 'merge weight exceeds uint64')
    return merged


def async_fraction_within_cap(async_count, cohort_count, policy) -> bool:
    """Integer compare. Over cap returns False and changes nothing.

    [DECISION] The cap does not drop a member, resize the frozen cohort, or
    move the deadline. A false result is a report for F, not a refusal.
    """
    record = _record(policy)
    if (type(async_count) is not int or type(cohort_count) is not int
            or not _uint(cohort_count) or not _uint(async_count, zero=True)
            or async_count > cohort_count):
        raise DynError(D.RECORD_REJECTED, 'cohort counts')
    return (async_count * record['async_fraction_cap_den']
            <= cohort_count * record['async_fraction_cap_num'])


def policy_digest_material(policy: Mapping) -> dict:
    """Canonical field copy for a caller's digest. No quorum write."""
    return _record(policy)
