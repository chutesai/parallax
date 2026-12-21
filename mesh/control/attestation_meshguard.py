"""attestation_meshguard — validator-side verifier for the mesh protection
library's runtime envelope (kind "mesh-guard-v1"), using libmesh_guard_verify
(mgv_*). This is the module the attestation lane's backend table points to for
the mesh guard runtime component (replacing the legacy aegis-runtime verifier).

Public material only. The validator holds the per-release ``library_secret`` (it
is released to learners only after attestation, but the validator needs it to
check the continuity proof's lib_proof HMAC). All refusals are by reason string.

Envelope (produced by mesh.participant.protect.runtime.GuardRuntime.startup /
.continuity):
  startup:    {"kind":"mesh-guard-v1","protection_class":str,
               "manifest_digest":hex,"commitment":hex,"platform":str,
               "endpoint_proof":hex?}
  continuity: {"kind":"mesh-guard-v1","commitment":hex,
               "rint":{"epoch":int,"proof":hex}}
"""
from __future__ import annotations

import ctypes
import hashlib

RUNTIME_KIND = "mesh-guard/1"  # per an internal lane seam-(d) ruling
_CLASS_NAME = {0: "unprotected", 1: "virt", 2: "virt_packed"}


def _as_dict(raw):
    """Accept the envelope as a dict, or as cbor/json bytes."""
    if isinstance(raw, dict):
        return raw
    b = bytes(raw)
    try:
        from mesh.wire import cbor
        return cbor.decode(b)
    except Exception:
        import json
        return json.loads(b)


class MeshGuardVerifier:
    def __init__(self, verify_lib):
        v = ctypes.CDLL(verify_lib) if isinstance(verify_lib, str) else verify_lib
        v.mgv_verify_commitment.argtypes = [ctypes.c_char_p]
        v.mgv_verify_commitment.restype = ctypes.c_int
        v.mgv_verify_proof.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
                                       ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t,
                                       ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
                                       ctypes.POINTER(ctypes.c_uint8)]
        v.mgv_verify_proof.restype = ctypes.c_int
        self._v = v

    def verify_admission(self, envelope: dict, *, allowed_classes, expect_manifest_digest: bytes | None = None):
        """Verify a startup envelope. Returns (ok: bool, reason: str, cls: str).
        The committed protection class must be in allowed_classes; the committed
        manifest_digest must match expect_manifest_digest when given."""
        if envelope.get("kind") != RUNTIME_KIND:
            return False, "wrong_kind", ""
        commitment = bytes.fromhex(envelope["commitment"])
        if len(commitment) != 194 or commitment[0] != 2:
            return False, "bad_commitment_format", ""
        if self._v.mgv_verify_commitment(commitment) != 1:
            return False, "commitment_invalid", ""
        cls = _CLASS_NAME.get(commitment[65], "unknown")
        if cls not in set(allowed_classes):
            return False, f"class_not_allowed:{cls}", cls
        committed_digest = commitment[66:98]
        if expect_manifest_digest is not None and committed_digest != bytes(expect_manifest_digest):
            return False, "manifest_digest_mismatch", cls
        if envelope.get("protection_class") not in (None, cls):
            # the self-reported string must not exceed the signed class
            return False, "class_claim_mismatch", cls
        return True, cls, cls

    def verify_continuity(self, envelope: dict, *, verifier_nonce: bytes, min_epoch: int,
                          library_secret: bytes, allowed_classes):
        """Verify a renewal proof. Returns (ok, reason, epoch, cls). Fails closed
        if library_secret is missing/short (the verify lib enforces >=32)."""
        if envelope.get("kind") != RUNTIME_KIND:
            return False, "wrong_kind", -1, ""
        commitment = bytes.fromhex(envelope["commitment"])
        proof = bytes.fromhex(envelope["rint"]["proof"])
        if len(proof) != 104:
            return False, "bad_proof_format", -1, ""
        ep = ctypes.c_uint64(0)
        cls_out = ctypes.c_uint8(0)
        ok = self._v.mgv_verify_proof(commitment, bytes(verifier_nonce), len(verifier_nonce),
                                      int(min_epoch), bytes(library_secret), len(library_secret),
                                      proof, ctypes.byref(ep), ctypes.byref(cls_out))
        if ok != 1:
            return False, "proof_invalid_or_stale", -1, ""
        cls = _CLASS_NAME.get(cls_out.value, "unknown")
        if cls not in set(allowed_classes):
            return False, f"class_not_allowed:{cls}", ep.value, cls
        return True, "renewed", ep.value, cls


# --------------------------------------------------------------------------
# RUNTIME_VERIFIER: what the attestation verifier calls for a runtime component of kind "mesh-guard/1"
# (mesh.control.attestation_backends.runtime_verifier; ops/release/attest/ENVELOPE.md section 3a).
# This half is the SEAM between three lanes and is written by the integration lane:
#
#   the component (canonical CBOR, inside the envelope the learner's session key signs):
#     admission  {"kind": "mesh-guard/1", "commitment": 194 bytes, "protection": text}
#     renewal    {"kind": "mesh-guard/1", "commitment": 194 bytes, "proof": 104 bytes}
#   the proof's verifier nonce IS the envelope's 32-byte qualifying data (ctx.qualifying): it covers the
#   session key, the release, the counter and the previous envelope, so a proof made for another session,
#   or replayed, verifies for nothing.
#
#   verify_admission -> SHA-256 of the commitment: written into the admission record as ``runtime``. The
#     commitment's own signature, its protection class (sealed learner_protection.classes_required) and
#     its manifest digest (the release's BUNDLE manifest digest) are checked here. No proof exists yet:
#     the per-release secret is wrapped to the commitment's unwrap key only AFTER a verified admission.
#   verify_renewal   -> the proof's epoch. The commitment must be the admitted one; the proof must carry
#     the HMAC under the release's secret, which this verifier must HOLD: without it the proof is REFUSED
#     (guard_secret_unavailable), never accepted on the signature alone.
# Refusals are AttestationRefused BY NAME (guard_*).
# --------------------------------------------------------------------------
import os
import sys
import threading

_VERIFY_LIB_PATH: str | None = None      # set by a trusted process that names its own verify library
_LIB_LOCK = threading.Lock()
_LIBS: dict[str, "MeshGuardVerifier"] = {}
VERIFY_LIB_NAMES = ("libmesh_guard_verify.so", "libmesh_guard_verify.dylib")
SECRET_FILE = "GUARD_SECRET"             # beside a signed release on a TRUSTED node; never in a manifest


def set_verify_library(path: str | os.PathLike | None) -> None:
    """Name the verify library of THIS trusted node's own installation (its own platform's build)."""
    global _VERIFY_LIB_PATH
    _VERIFY_LIB_PATH = None if path is None else str(path)


def host_platform() -> str:
    import platform as _p
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-arm64" if _p.machine() in ("aarch64", "arm64") else "linux-x86_64"


def _refused(reason: str, detail: str = ""):
    from mesh.control.attestation import AttestationRefused
    return AttestationRefused(reason, detail)


def bundle_digest_of(manifest: dict, release: bytes) -> bytes:
    """The digest the protection library inside a package verifies and commits to: the release
    manifest's ``bundle_manifest_digest`` (the signed BUNDLE manifest, before the platform packaging added
    its files), or the release digest itself where the release has no packaging step."""
    b = manifest.get("bundle_manifest_digest")
    if isinstance(b, str) and len(b) == 64:
        try:
            return bytes.fromhex(b)
        except ValueError:
            pass
    return bytes(release)


def _verify_library_path(releases) -> str | None:
    """This node's verify library: the one it was told (set_verify_library), else the one listed, with a
    matching SHA-256, in a signed release for THIS node's platform held in its release directory."""
    if _VERIFY_LIB_PATH:
        return _VERIFY_LIB_PATH if os.path.isfile(_VERIFY_LIB_PATH) else None
    try:
        known = releases.known()
    except Exception:
        return None
    plat = host_platform()
    for rel in known:
        try:
            entry = releases.get(rel)
        except Exception:
            continue
        d = entry.get("dir")
        if d is None or entry.get("platform") != plat:
            continue
        for f in entry["manifest"].get("files", []):
            path = str(f.get("path", ""))
            if os.path.basename(path) in VERIFY_LIB_NAMES and ".." not in path and (d / path).is_file() \
                    and hashlib.sha256((d / path).read_bytes()).hexdigest() == str(f.get("sha256", "")).lower():
                return str(d / path)
    return None


def verifier_for(releases) -> "MeshGuardVerifier":
    path = _verify_library_path(releases)
    if path is None:
        raise _refused("guard_verify_library_missing",
                       "this verifier has no libmesh_guard_verify of a signed release for its own platform")
    with _LIB_LOCK:
        v = _LIBS.get(path)
        if v is None:
            try:
                v = _LIBS[path] = MeshGuardVerifier(path)
            except OSError as exc:
                raise _refused("guard_verify_library_missing", str(exc)) from None
        return v


def release_secret(releases, release: bytes) -> bytes | None:
    """The per-release library secret this TRUSTED node holds for ``release``: the file ``GUARD_SECRET``
    (hex or 32 to 64 raw bytes, mode 0600) the operator placed beside the signed release in the node's
    release directory. Never read from the control store, never listed in a manifest. None: not held."""
    try:
        entry = releases.get(bytes(release))
        if entry.get("dir") is None:
            # the entry came from a control-store row: look for the same signed release in this node's
            # release directory (a directory entry replaces the row's once scanned)
            releases.known()
            entry = releases.get(bytes(release))
    except Exception:
        return None
    d = entry.get("dir")
    if d is None:
        return None
    path = d / SECRET_FILE
    try:
        st = path.stat()
        if st.st_mode & 0o077:
            return None                      # readable by others: not a secret any more, not used
        raw = path.read_bytes().strip()
    except OSError:
        return None
    try:
        secret = bytes.fromhex(raw.decode("ascii")) if len(raw) in (64, 128) else raw
    except (ValueError, UnicodeDecodeError):
        secret = raw
    return secret if 32 <= len(secret) <= 64 else None


def open_component(raw) -> dict:
    try:
        from mesh.wire import cbor
        doc = cbor.decode(bytes(raw))
    except Exception:
        raise _refused("guard_runtime_malformed", "runtime component is not canonical CBOR") from None
    if not isinstance(doc, dict) or doc.get("kind") not in ("mesh-guard/1", "mesh-guard-v1"):
        raise _refused("guard_runtime_malformed", "not a mesh-guard/1 component")
    c = doc.get("commitment")
    if not (isinstance(c, bytes) and len(c) == 194 and c[0] == 2):
        raise _refused("guard_commitment_format", "the commitment is not a version 2 commitment of 194 bytes")
    return doc


def commitment_class(commitment: bytes) -> str:
    return _CLASS_NAME.get(commitment[65], "unknown")


def session_digest(commitment: bytes) -> bytes:
    return hashlib.sha256(bytes(commitment)).digest()


def _sealed_classes(ctx) -> list[str]:
    from mesh.control import learner_protection as LP
    policy = LP.optional(ctx.ro)
    if policy is None:
        raise _refused("guard_not_sealed", "this run does not seal learner_protection: a runtime component is not taken")
    return list(policy["classes_required"])


def check_commitment(v: "MeshGuardVerifier", commitment: bytes, *, classes, expect_digest: bytes,
                     claimed: str | None = None) -> str:
    """The checks of a commitment that need no secret. Returns its protection class."""
    if v._v.mgv_verify_commitment(bytes(commitment)) != 1:
        raise _refused("guard_commitment_invalid", "the commitment's own signature does not verify")
    cls = commitment_class(commitment)
    if claimed is not None and claimed != cls:
        raise _refused("guard_class_claim", f"the component says {claimed!r}, the signed commitment says {cls!r}")
    if cls not in set(classes):
        raise _refused("guard_class_not_allowed", f"protection class {cls!r} is not in the sealed classes_required")
    if bytes(commitment[66:98]) != bytes(expect_digest):
        raise _refused("guard_manifest_mismatch",
                       "the library verified another bundle manifest than the release names "
                       f"({bytes(commitment[66:98]).hex()[:16]} against {bytes(expect_digest).hex()[:16]})")
    return cls


class _MeshGuardRuntimeVerifier:
    kind = RUNTIME_KIND

    def verify_admission(self, raw, *, ctx, envelope_nonce):
        doc = open_component(raw)
        classes = _sealed_classes(ctx)
        from mesh.control import learner_protection as LP
        kind = str(getattr(ctx, "kind", ""))
        if not LP.secret_may_be_released(ctx.ro, kind):
            # A session of this attestation class is never handed the release secret, so its library could
            # never prove: a commitment from it is a claim with nothing behind it. Refused at admission.
            raise _refused("guard_runtime_class_not_allowed",
                           f"attestation class {kind!r} is not in the sealed secret_classes: it may not present "
                           "a protection library's commitment")
        entry = ctx.releases.get(ctx.release)
        v = verifier_for(ctx.releases)
        claimed = doc.get("protection")
        check_commitment(v, doc["commitment"], classes=classes,
                         expect_digest=bundle_digest_of(entry["manifest"], ctx.release),
                         claimed=str(claimed) if claimed is not None else None)
        return session_digest(doc["commitment"])

    def verify_renewal(self, raw, *, ctx, session_key_digest, last_epoch):
        doc = open_component(raw)
        if session_digest(doc["commitment"]) != bytes(session_key_digest):
            raise _refused("guard_session_changed", "the renewal's commitment is not the one the admission recorded")
        proof = doc.get("proof")
        if not (isinstance(proof, bytes) and len(proof) == 104):
            raise _refused("guard_proof_missing", "a renewal of a session with a protection library carries its proof")
        classes = _sealed_classes(ctx)
        entry = ctx.releases.get(ctx.release)
        v = verifier_for(ctx.releases)
        check_commitment(v, doc["commitment"], classes=classes,
                         expect_digest=bundle_digest_of(entry["manifest"], ctx.release))
        secret = release_secret(ctx.releases, ctx.release)
        if secret is None:
            raise _refused("guard_secret_unavailable",
                           "this verifier does not hold the release's library secret: the proof cannot be checked "
                           "and is not accepted on its signature alone")
        ep = ctypes.c_uint64(0)
        cls_out = ctypes.c_uint8(0)
        ok = v._v.mgv_verify_proof(bytes(doc["commitment"]), bytes(ctx.qualifying), len(ctx.qualifying),
                                   int(last_epoch) + 1, secret, len(secret), bytes(proof),
                                   ctypes.byref(ep), ctypes.byref(cls_out))
        if ok != 1:
            raise _refused("guard_proof_invalid",
                           "the continuity proof does not verify for this session's qualifying data under the "
                           "release secret (forged, replayed, made for another session, or an epoch not after the last)")
        return int(ep.value)


def wrap_release_secret(releases, release: bytes, commitment: bytes) -> bytes:
    """A trusted node wraps the release's library secret to the unwrap key inside a learner's commitment.
    The caller has already decided that this session may have it."""
    secret = release_secret(releases, release)
    if secret is None:
        raise _refused("guard_secret_unavailable", "this node does not hold the release's library secret")
    v = verifier_for(releases)
    v._v.mgv_wrap_secret.restype = ctypes.c_int
    out = (ctypes.c_uint8 * (60 + len(secret)))()
    ln = ctypes.c_size_t(len(out))
    if v._v.mgv_wrap_secret(bytes(commitment[33:65]), secret, ctypes.c_size_t(len(secret)), out, ctypes.byref(ln)) != 1:
        raise _refused("guard_secret_wrap_failed")
    return bytes(out[:ln.value])


RUNTIME_VERIFIER = _MeshGuardRuntimeVerifier()
