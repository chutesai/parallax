"""Production fleet artifact CLI: prepare, assemble, validate, mint-token.

Import the public helpers from this package. Do not import tests.dyn builders.
"""
from mesh.identity.certificates import TrustStore

from .layout import (
    CLI_EXAMPLES,
    FROZEN_SHAPE,
    PRODUCTION_CLASSES,
    RUN_DIR_FILES,
    ArtifactError,
)
from .ceremony import (
    accept_signature,
    assemble,
    ingest_signed,
    load_spec,
    mint_token,
    pending_requests,
    prepare,
    validate_run_dir,
)
from .v2 import unsealed_limits, verify_seal_bytes


def verify_seal(
    envelope: bytes,
    now_ms: int | None = None,
    *,
    trusted_root: bytes | None = None,
    trust: TrustStore | None = None,
    accepted_crl_cid: bytes | None = None,
    head_time_unix_ms: int | None = None,
    crl_seq_floor: int | None = None,
    package_digest: bytes | None = None,
) -> dict:
    """Verify source, package binding, RunObject signatures, and issuer revocation.

    ``trusted_root`` is the operator-pinned image root. The envelope's
    ``root_pubkey`` is not authority and must equal that pin. Lifetime uses
    ``now_ms`` when the caller supplies it, otherwise the verifier clock. The
    unsigned ``now_ms`` inside ``envelope`` is not a clock. Revocation context
    is the caller's accepted head: ``trust`` whose current CRL is that
    snapshot, or ``accepted_crl_cid`` with ``head_time_unix_ms`` and
    ``crl_seq_floor``. The citing head time is the caller's, not the CRL
    timestamp. A missing context, another CRL, a sequence below the floor, or
    a revoked issuer stays UNSEALED. ``package_digest`` is copied only when it
    is 32 raw bytes of a signed package with ``valid_from_token`` 0. A missing
    digest stays None. A source or stage hash is never a package digest.
    Unverified bytes, including JSON, stay UNSEALED.
    """
    try:
        if not isinstance(envelope, (bytes, bytearray)):
            return unsealed_limits()
        return verify_seal_bytes(
            bytes(envelope),
            now_ms=now_ms,
            trusted_root=trusted_root,
            trust=trust,
            accepted_crl_cid=accepted_crl_cid,
            head_time_unix_ms=head_time_unix_ms,
            crl_seq_floor=crl_seq_floor,
            package_digest=package_digest,
        )
    except Exception:
        return unsealed_limits()


__all__ = [
    "CLI_EXAMPLES",
    "FROZEN_SHAPE",
    "PRODUCTION_CLASSES",
    "RUN_DIR_FILES",
    "ArtifactError",
    "accept_signature",
    "assemble",
    "ingest_signed",
    "load_spec",
    "mint_token",
    "pending_requests",
    "prepare",
    "validate_run_dir",
    "verify_seal",
]
