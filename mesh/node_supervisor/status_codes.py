"""Process exit codes for the node supervisor.

[DECISION] Join refusal uses the DynStatus integer and the DynStatus name.
B4.5 first-contact statuses use their own integers (SEQ_STATE_LOST is 21).
Those two enums overlap numerically, so supervisor_exit.json carries
exit_class and status_name; the name is authoritative when the integers match.
Supervisor-local codes sit in the DynStatus reserved gap 36..63 so they are
not a named join status: CONFIG 36, RANK_FAILED 37, SIDECAR_EXIT 38.
"""

from __future__ import annotations

from enum import IntEnum


class FirstContactStatus(IntEnum):
    """B4.5 exit statuses. The process exit code is the numeric value."""

    OK = 0
    UNREACHABLE = 10
    HANDSHAKE_FAILED = 11
    CERT_MISSING = 12
    CERT_INVALID = 13
    CERT_PEER_MISMATCH = 14
    ROLE_REFUSED = 15
    RECORD_REJECTED = 16
    WITHHELD = 17
    HEAD_UNACCEPTABLE = 18
    HEAD_EQUIVOCATION = 19
    DIVERSITY_UNMET = 20
    SEQ_STATE_LOST = 21
    TIMEOUT = 22
    D8_DISABLED = 23
    INTERNAL = 24
    BINARY_TOO_OLD = 25


class SupervisorExit(IntEnum):
    OK = 0
    CONFIG = 36
    RANK_FAILED = 37
    SIDECAR_EXIT = 38


class ConfigError(Exception):
    """Local configuration is unusable. Exit SupervisorExit.CONFIG."""

    status_name = "CONFIG"


class FirstContactError(Exception):
    def __init__(self, status: FirstContactStatus, message: str = ""):
        self.status = FirstContactStatus(status)
        self.message = message
        super().__init__(f"{self.status.name}: {message}" if message else self.status.name)


class SupervisorFailure(Exception):
    """A classified stop that is not a DynStatus and not a B4.5 enum member."""

    def __init__(self, exit_class: str, status_name: str, code: int, message: str = ""):
        self.exit_class = exit_class
        self.status_name = status_name
        self.code = int(code)
        self.message = message
        super().__init__(f"{status_name}: {message}" if message else status_name)
