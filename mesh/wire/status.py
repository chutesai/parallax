"""Closed status enum: DynStatus (B6.3) + transaction-layer codes (A0-19 / A0-19a).

Unknown numeric values are failures. 0 and 33 are success.
"""

from __future__ import annotations

from enum import IntEnum


class DynStatus(IntEnum):
    OK = 0
    UNSUPPORTED_VERSION = 1
    VERSION_TOO_OLD = 2
    VERSION_TOO_NEW = 3
    PACKAGE_DIGEST_UNKNOWN = 4
    PACKAGE_NOT_YET_VALID = 5
    PACKAGE_REVOKED = 6
    BAD_SIGNATURE = 7
    BAD_CANONICAL = 8
    UNKNOWN_FIELD = 9
    MISSING_FIELD = 10
    EXPIRED = 11
    NOT_YET_VALID = 12
    REVOKED = 13
    SEQ_REGRESSION = 14
    PAYLOAD_FORK = 15
    REPLAY = 16
    WRONG_RUN = 17
    WRONG_INCARNATION = 18
    INCARNATION_STALE = 19
    RELAY_BUSY = 20
    CERT_INVALID = 21
    ROLE_DENIED = 22
    HEAD_STALE = 23
    HEAD_BELOW_FLOOR = 24
    HEAD_SKEW = 25
    HEAD_EQUIVOCATION = 26
    DIVERSITY_UNMET = 27
    RECORD_REJECTED = 28
    SIZE_LIMIT = 29
    RATE_LIMITED = 30
    NOT_IN_RELAY_SET = 31
    BACKEND_DIAL_FORBIDDEN = 32
    IDEMPOTENT_REPLAY = 33
    SUPERSEDED = 34
    TOKEN_REJECTED = 35
    # 36..63 reserved
    PENDING = 64
    UNKNOWN_COMMIT = 65
    REFUSED_BINDING = 66
    REFUSED_SIGNATURE = 67
    REFUSED_ROLE = 68
    REFUSED_POLICY = 69
    REFUSED_PACKAGE = 70
    REFUSED_FLOOR = 71
    REFUSED_AUTH = 72
    REFUSED_TERM = 73
    REFUSED_EPOCH = 74
    REFUSED_STATE = 75
    REFUSED_ATTEMPT = 76
    REFUSED_PREDECESSOR = 77
    REFUSED_RECEIPT = 78
    REFUSED_DIGEST = 79
    REFUSED_DUPLICATE = 80
    REFUSED_DEADLINE = 81
    REFUSED_CAPACITY = 82
    REFUSED_LEAD = 83
    REFUSED_QUORUM = 84
    REFUSED_LIMIT = 85
    REFUSED_REPLAY = 86
    REFUSED_FROZEN = 87
    RETRY_NOT_LEADER = 88
    RETRY_UNAVAILABLE = 89


# Transaction-layer aliases (A0-19a): no second wire code.
SUCCESS_EQUIVALENT = DynStatus.IDEMPOTENT_REPLAY
REFUSED_CONFLICT = DynStatus.PAYLOAD_FORK

SUCCESS = frozenset({DynStatus.OK, DynStatus.IDEMPOTENT_REPLAY})


def parse_status(code: int) -> DynStatus:
    """Closed parse: unknown/reserved numbers raise (never become an authorization result)."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise ValueError(f"DynStatus code must be an int, got {type(code).__name__}")
    try:
        return DynStatus(code)
    except ValueError:
        raise ValueError(f"unknown DynStatus code {code}") from None


def is_success(code: int) -> bool:
    try:
        return parse_status(code) in SUCCESS
    except ValueError:
        return False


class RefusalReason(IntEnum):
    """Machine-readable refusal subcode carried compatibly on StatusReply field 4.

    0 (UNSPECIFIED) is the default when omitted by older peers or when no narrow
    classification applies; unknown numeric values decode to UNSPECIFIED (fail closed).
    """
    UNSPECIFIED = 0
    AUTH_LEASE_ABSENT_UNFENCED = 1


def parse_refusal_reason(code: int) -> RefusalReason:
    """Fail-closed parse: unknown numeric values collapse to UNSPECIFIED."""
    if isinstance(code, bool) or not isinstance(code, int):
        return RefusalReason.UNSPECIFIED
    try:
        return RefusalReason(code)
    except ValueError:
        return RefusalReason.UNSPECIFIED


class DynError(Exception):
    """A classified failure carrying exactly one DynStatus (B6.3.1)."""

    def __init__(
        self,
        status: DynStatus | str,
        message: str = "",
        *,
        origin: str = "local",
        refusal_reason: RefusalReason | int = RefusalReason.UNSPECIFIED,
    ):
        if isinstance(status, str):
            status = DynStatus[status]
        self.status = DynStatus(status)
        self.origin = origin
        self.refusal_reason = parse_refusal_reason(int(refusal_reason))
        super().__init__(f"{self.status.name}: {message}" if message else self.status.name)
