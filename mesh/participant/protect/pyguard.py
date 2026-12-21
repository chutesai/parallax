"""PyGuard — the pure-python, UNPROTECTED fallback implementing the mesh_guard
ABI for development and for platforms with no native build.

It produces the SAME wire formats (domain separators, byte layouts) as the
native library, so the native validator verify library accepts its commitments,
proofs, endpoint proofs and claims — but it HONESTLY reports
``protection_class == "unprotected"`` so the attestation lane maps it to the
UNATTESTED-SOFTWARE class. It has no code virtualization and no secret hiding:
on an adversary host it offers no tamper resistance (that is the point of the
honest class). ML-KEM is not available in pure python here, so the hybrid
session is not implemented in the fallback (dev transport uses an internal lane's python);
every attestation-relevant path is implemented.

Requires the ``cryptography`` package (already a mesh dependency).
"""
from __future__ import annotations

import hashlib
import json
import os

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey, X25519PublicKey,
)
from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.exceptions import InvalidSignature

from mesh.trust import release_manifest as _release_manifest

from .loader import GuardError

DS_RELEASE = _release_manifest.DOMAIN_RELEASE
DS_REVOCATION = b"mesh-revocation/1\n"      # the release tool's prefix for a signed revocation list
DS_COMMIT = b"mesh-rint-commit/2\n"
DS_PROOF = b"mesh-rint-proof/2\n"
DS_ENDPOINTS = b"mesh-guard-endpoints/1\n"
DS_SESSION = b"mesh-guard-session/1"


def _canon(obj: dict, drop_created_utc: bool) -> bytes:
    # mesh.trust.release_manifest: the one canonical form and digest payload every lane imports
    return _release_manifest.canonical_bytes(_release_manifest.digest_payload(obj) if drop_created_utc else obj)


def _is_control_file(rel: str) -> bool:
    """The files a bundle holds beside what its manifest lists: the manifest, the revocation list, and
    detached signatures named <16 hex>.sig. Nothing else."""
    if rel in ("RELEASE_MANIFEST.json", "REVOCATION.json"):
        return True
    parts = rel.split("/")
    if len(parts) == 2 and parts[0] in ("RELEASE_MANIFEST.sig.d", "REVOCATION.sig.d") and parts[1].endswith(".sig"):
        stem = parts[1][:-4]
        return len(stem) == 16 and all(c in "0123456789abcdef" for c in stem)
    return False


class PyGuard:
    protection_class = "unprotected"

    def __init__(self):
        import platform as _p
        m = _p.machine()
        sysname = _p.system().lower()
        if sysname == "darwin":
            self.platform = "macos-arm64"
        elif m in ("aarch64", "arm64"):
            self.platform = "linux-arm64"
        else:
            self.platform = "linux-x86_64"
        self._inited = False
        self._armed = False
        self._endpoints: list[tuple[str, int]] = []
        self._pins = None
        self._manifest = None
        self._manifest_digest = None
        self._proof_sk = None
        self._proof_pk_raw = None
        self._boot_nonce = None
        self._library_secret = None
        self._epoch = 0
        self._claim = None

    # ---- section 2 ----
    def init(self, manifest_json, signatures, pins_json,
             expect_commit=None, expect_platform=None, bundle_root=None,
             revocation_json=None, revocation_sigs=None):
        self._revocation = bytes(revocation_json) if revocation_json else None
        self._revocation_sigs = bytes(revocation_sigs or b"")
        self._manifest = bytes(manifest_json)
        self._signatures = bytes(signatures or b"")
        self._pins = json.loads(bytes(pins_json))
        self._expect_commit = expect_commit
        self._expect_platform = expect_platform
        self._bundle_root = bundle_root
        self._inited = True

    def verify_startup(self, modules=None):
        if not self._inited:
            raise GuardError(-5, "verify_startup")
        obj = json.loads(self._manifest)
        digest = hashlib.sha256(_canon(obj, True)).digest()
        if self._expect_commit and obj.get("commit") != self._expect_commit:
            raise GuardError(-14, "verify_startup")
        if self._expect_platform and obj.get("platform") != self._expect_platform:
            raise GuardError(-14, "verify_startup")
        # >=k signatures, always (no signatures is not "nothing to check"), and k >= 1
        self._require_k_sigs(digest, DS_RELEASE, self._signatures)
        # accepted / revoked
        acc = self._pins.get("accepted_release_digests") or []
        if acc and digest.hex() not in acc:
            raise GuardError(-8, "verify_startup")
        # a pinned revocation list (the digest of the release tool's signed REVOCATION.json, without its
        # issue date) must be present, be that list, be signed under the revocation prefix, and not name
        # this release: as the native library checks it
        pinned = self._pins.get("revocation_digest")
        if pinned:
            if not self._revocation:
                raise GuardError(-9, "verify_startup")
            try:
                rev = json.loads(self._revocation)
                rdig = hashlib.sha256(_canon({k: v for k, v in rev.items() if k != "issued_utc"}, False)).digest()
            except Exception:
                raise GuardError(-9, "verify_startup") from None
            if rdig.hex() != str(pinned).lower():
                raise GuardError(-9, "verify_startup")
            try:
                self._require_k_sigs(rdig, DS_REVOCATION, self._revocation_sigs)
            except GuardError:
                raise GuardError(-9, "verify_startup") from None
            if digest.hex() in (rev.get("revoked_release_digests") or []):
                raise GuardError(-9, "verify_startup")
        # file hashes: a bundle root is required (without one nothing on disk was checked), and a listed
        # path stays inside it
        if not self._bundle_root:
            raise GuardError(-10, "verify_startup")
        if True:
            root_real = os.path.realpath(self._bundle_root)
            for f in obj.get("files", []):
                rel = str(f["path"])
                if rel.startswith("/") or ".." in rel.split("/"):
                    raise GuardError(-10, "verify_startup")
                p = os.path.join(self._bundle_root, rel)
                if os.path.islink(p) or not os.path.realpath(p).startswith(root_real + os.sep):
                    raise GuardError(-10, "verify_startup")
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        h.update(chunk)
                if h.hexdigest() != f["sha256"]:
                    raise GuardError(-10, "verify_startup")
            # nothing else may be in the bundle (as the native library walks it): a file nobody hashed can
            # still be imported or loaded from inside the bundle's directories
            listed = {str(f["path"]) for f in obj.get("files", [])}
            for dirpath, dirnames, filenames in os.walk(self._bundle_root):
                for name in dirnames + filenames:
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, self._bundle_root).replace(os.sep, "/")
                    if os.path.islink(full):
                        raise GuardError(-10, "verify_startup")
                    if os.path.isdir(full):
                        continue
                    if not os.path.isfile(full) or (rel not in listed and not _is_control_file(rel)):
                        raise GuardError(-10, "verify_startup")
        self._manifest_digest = digest
        return digest, self.protection_class

    def _require_k_sigs(self, digest: bytes, domain: bytes, blob: bytes):
        if int(self._pins.get("k", 0)) < 1:
            raise GuardError(-7, "verify_startup")
        msg = domain + digest
        pubs = []
        for k in self._pins["keys"]:
            pubs.append(Ed25519PublicKey.from_public_bytes(bytes.fromhex(k["ed25519_pub_hex"])))
        used = [False] * len(pubs)
        valid = 0
        i = 0
        while i + 2 <= len(blob):
            klen = blob[i]
            if i + 1 + klen + 1 > len(blob):
                break
            slen = blob[i + 1 + klen]
            sig = blob[i + 2 + klen:i + 2 + klen + slen]
            if slen == 64:
                for j, pk in enumerate(pubs):
                    if used[j]:
                        continue
                    try:
                        pk.verify(sig, msg)
                        used[j] = True
                        valid += 1
                        break
                    except InvalidSignature:
                        pass
            i += 2 + klen + slen
        if valid < int(self._pins["k"]):
            raise GuardError(-7, "verify_startup")

    def endpoint_add(self, host, port):
        if self._armed:
            raise GuardError(-4, "endpoint_add")
        self._endpoints.append((host, port))

    def endpoint_allowed(self, host, port):
        return any(h.lower() == host.lower() and p == port for h, p in self._endpoints)

    def rint_init(self):
        """V2 commitment, class 0 (unprotected). Generates the proof key and an
        X25519 secret-unwrap keypair in Python. Because this build is
        UNPROTECTED, the class bound into the commitment/proof is 0, so a
        validator that requires a protected class refuses its proofs regardless
        of whether the HMAC would match (the real defence is the class binding +
        the operator never releasing library_secret to an unattested session)."""
        if self._manifest_digest is None:
            raise GuardError(-24, "rint_init")  # MG_E_NOT_VERIFIED
        self._proof_sk = Ed25519PrivateKey.generate()
        self._proof_pk_raw = self._proof_sk.public_key().public_bytes_raw()
        self._unwrap_sk = X25519PrivateKey.generate()
        self._unwrap_pk_raw = self._unwrap_sk.public_key().public_bytes_raw()
        self._boot_nonce = os.urandom(32)
        self._library_secret = None
        self._epoch = 0
        self._owner_pid = os.getpid()
        head = (b"\x02" + self._proof_pk_raw + self._unwrap_pk_raw
                + b"\x00" + self._manifest_digest + self._boot_nonce)  # 130 bytes, class=0
        sig = self._proof_sk.sign(DS_COMMIT + head)
        return head + sig

    def install_secret(self, wrapped):
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        wrapped = bytes(wrapped)
        eph = wrapped[:32]; nonce = wrapped[32:44]; ct_tag = wrapped[44:]
        shared = self._unwrap_sk.exchange(X25519PublicKey.from_public_bytes(eph))
        key = HKDF(algorithm=hashes.SHA256(), length=32,
                   salt=self._unwrap_pk_raw + eph, info=b"mesh-guard-secret/1").derive(shared)
        self._library_secret = ChaCha20Poly1305(key).decrypt(nonce, ct_tag, None)

    def rint_tick(self):
        if os.getpid() != self._owner_pid:
            raise GuardError(-21, "rint_tick")
        self._epoch += 1
        return self._epoch

    def rint_prove(self, verifier_nonce):
        if os.getpid() != self._owner_pid:
            raise GuardError(-21, "rint_prove")
        if self._library_secret is None:
            raise GuardError(-23, "rint_prove")  # MG_E_WRAP: no secret installed
        ebe = self._epoch.to_bytes(8, "big")
        body = DS_PROOF + self._proof_pk_raw + b"\x00" + self._manifest_digest + ebe + bytes(verifier_nonce)
        sig = self._proof_sk.sign(body)
        h = hmac.HMAC(self._library_secret, hashes.SHA256())
        h.update(body)
        return ebe + sig + h.finalize()

    def session_begin(self):
        raise GuardError(-20, "session_begin (ML-KEM not available in the python fallback)")

    def session_derive(self, *a, **k):
        raise GuardError(-20, "session_derive")

    def session_ready(self):
        return False

    def claim_verify(self, claim_json, claim_sig, issuer_pub, nonce):
        if self._armed:
            raise GuardError(-4, "claim_verify")
        pk = Ed25519PublicKey.from_public_bytes(bytes(issuer_pub))
        try:
            pk.verify(bytes(claim_sig), bytes(claim_json))
        except InvalidSignature:
            raise GuardError(-13, "claim_verify")
        c = json.loads(bytes(claim_json))
        if self._manifest_digest is not None and c.get("manifest_digest") != self._manifest_digest.hex():
            raise GuardError(-14, "claim_verify")
        if c.get("nonce") != bytes(nonce).hex():
            raise GuardError(-15, "claim_verify")
        self._claim = c

    def claim_get(self, field):
        if self._claim is None:
            raise GuardError(-3, "claim_get")
        return str(self._claim.get(field))

    def seccomp_apply(self, enforce=False):
        return -20  # unsupported in the python fallback

    def arm(self):
        self._armed = True

    def status(self):
        return {
            "abi": 1, "platform": self.platform, "class": 0,
            "armed": self._armed, "session_ready": False, "epoch": self._epoch,
            "manifest_digest": self._manifest_digest.hex() if self._manifest_digest else "",
            "endpoints": len(self._endpoints),
        }
