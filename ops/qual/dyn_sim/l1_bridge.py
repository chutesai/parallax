"""Import shims so package L1's verifier can run in this tree.

L1's ``mesh.participant`` is copied read-only and is not edited. Modules it
imports, and one method it calls, are not all in this worktree. Status-code
and control-key shims exist only so ``verify_with_keeper`` can be called.
They are not a second verifier.

OWN and XFER are not shimmed. X2 owns ``mesh.discovery.records``. Installing
a replacement schema here would accept views the owner module might reject.

[DECISION] Install a shim only when the real import fails. A later tree that
already contains the module keeps that module. If ``mesh.discovery.records``
cannot be imported, ``install`` raises ``DynStatus.RETRY_UNAVAILABLE`` and
does not publish a fake module. ``_INSTALLED`` stays false so a later import
of the owner module can succeed.
"""
from __future__ import annotations

import sys
import types

_INSTALLED = False

RECORDS_REQUEST = (
    "mesh.discovery.records OWN/XFER is not in this tree; "
    "X2 owns mesh/discovery/records.py. Package S does not install replacement schemas."
)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _status_codes()
    _control_service_key()
    _require_records()
    _INSTALLED = True


def records_available() -> bool:
    """True when the owner module exports OWN and XFER. Does not install a replacement."""
    try:
        from mesh.discovery.records import OWN, XFER
    except ImportError:
        return False
    return OWN is not None and XFER is not None


def _require_records() -> None:
    try:
        from mesh.discovery.records import OWN, XFER  # noqa: F401
    except ImportError as exc:
        from mesh.wire.status import DynError, DynStatus
        raise DynError(DynStatus.RETRY_UNAVAILABLE, RECORDS_REQUEST) from exc


def _status_codes() -> None:
    try:
        import mesh.node_supervisor.status_codes  # noqa: F401
        return
    except ImportError:
        pass
    from enum import IntEnum

    module = types.ModuleType("mesh.node_supervisor.status_codes")

    class FirstContactStatus(IntEnum):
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

    class ConfigError(Exception):
        status_name = "CONFIG"

    class FirstContactError(Exception):
        def __init__(self, status: FirstContactStatus, message: str = ""):
            self.status = FirstContactStatus(status)
            self.message = message
            super().__init__(f"{self.status.name}: {message}" if message else self.status.name)

    module.FirstContactStatus = FirstContactStatus
    module.ConfigError = ConfigError
    module.FirstContactError = FirstContactError
    package = sys.modules.get("mesh.node_supervisor")
    if package is None:
        package = types.ModuleType("mesh.node_supervisor")
        package.__path__ = []  # type: ignore[attr-defined]
        sys.modules["mesh.node_supervisor"] = package
    package.status_codes = module
    sys.modules["mesh.node_supervisor.status_codes"] = module


def _control_service_key() -> None:
    from mesh.identity.certificates import TrustStore, reject
    from mesh.wire.status import DynStatus

    if getattr(TrustStore, "control_service_key", None) is not None:
        return

    def control_service_key(self, lineage_id: str, kid: bytes):
        # Same rule as L1's TrustStore.control_service_key. This tree's
        # certificates module does not expose it yet (request to package B).
        if lineage_id != self.binding["lineage_id"]:
            reject(DynStatus.WRONG_RUN, "control-service lineage")
        return self._control(kid, "sign-head")

    TrustStore.control_service_key = control_service_key  # type: ignore[method-assign]
