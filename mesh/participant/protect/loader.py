"""Python loader for the mesh protection library (mesh_guard, ABI version 1).

Mirrors the chutes entrypoint's pattern (``ctypes.CDLL`` probe, explicit-path
fallback, fail-closed when required): the learner entry point calls these in the
GUARD_ABI.md section 2 order. Returns a :class:`Guard` wrapping the native
``libmesh_guard.so`` when present, else a :class:`PyGuard` pure-python fallback
that implements the attestation-relevant ABI with the ``cryptography`` package
and HONESTLY reports ``protection_class == "unprotected"`` so the attestation
lane maps it to the UNATTESTED-SOFTWARE class.

Default-safe: nothing here runs unless the learner is started with the sealed
``learner_protection`` key set (required|preferred); absent, the learner behaves
exactly as the base commit and never loads this.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

ABI_VERSION = 1

_CLASS_NAME = {0: "unprotected", 1: "virt", 2: "virt_packed"}

# error codes (must match mesh_guard.h)
MG_OK = 0
_ERR = {
    -1: "invalid_arg", -2: "short_buffer", -3: "state", -4: "already_armed",
    -5: "not_initialized", -6: "manifest_format", -7: "manifest_sig",
    -8: "manifest_digest", -9: "revoked", -10: "file_mismatch",
    -11: "self_mismatch", -12: "module_mismatch", -13: "claim",
    -14: "claim_bind", -15: "nonce", -16: "session", -17: "crypto",
    -18: "endpoint_denied", -19: "seccomp", -20: "unsupported",
    -21: "owner_pid", -22: "canary",
}


class GuardError(Exception):
    def __init__(self, code: int, where: str = ""):
        self.code = code
        self.name = _ERR.get(code, f"code{code}")
        super().__init__(f"mesh_guard {where}: {self.name} ({code})")


def _check(rc: int, where: str) -> None:
    if rc != MG_OK:
        raise GuardError(rc, where)


def _default_lib_path(platform_tag: str) -> str | None:
    # bundle layout: lib/libmesh_guard.so next to this package's install root.
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "libmesh_guard.so"),
        os.path.join(here, "..", "..", "..", "lib", "libmesh_guard.so"),
        "/usr/local/lib/libmesh_guard.so",
    ):
        if os.path.exists(cand):
            return cand
    return None


def _probe_cdll():
    """Obtain the handle the way run.py does: global namespace first (the lib may
    already be loaded), then the explicit bundle path."""
    try:
        h = ctypes.CDLL(None)
        h.mg_abi_version  # noqa: B018  (probe; AttributeError if absent)
        return h
    except (OSError, AttributeError):
        pass
    p = _default_lib_path("")
    if p:
        try:
            return ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            return None
    return None


@dataclass
class _InitArgs:
    manifest_json: bytes
    signatures: bytes
    pins_json: bytes
    expect_commit: str | None
    expect_platform: str | None
    bundle_root: str | None


class _MgInitParams(ctypes.Structure):
    _fields_ = [
        ("manifest_json", ctypes.c_char_p), ("manifest_json_len", ctypes.c_size_t),
        ("signatures", ctypes.c_char_p), ("signatures_len", ctypes.c_size_t),
        ("pins_json", ctypes.c_char_p), ("pins_json_len", ctypes.c_size_t),
        ("expect_commit", ctypes.c_char_p), ("expect_platform", ctypes.c_char_p),
        ("bundle_root", ctypes.c_char_p),
        ("revocation_json", ctypes.c_char_p), ("revocation_json_len", ctypes.c_size_t),
        ("revocation_sigs", ctypes.c_char_p), ("revocation_sigs_len", ctypes.c_size_t),
    ]


class _MgModuleRef(ctypes.Structure):
    _fields_ = [("path", ctypes.c_char_p), ("abs_path", ctypes.c_char_p)]


class Guard:
    """ctypes wrapper of the native libmesh_guard.so."""

    def __init__(self, handle):
        self._h = handle
        self._keepalive: list = []  # buffers that must outlive native calls
        h = handle
        h.mg_abi_version.restype = ctypes.c_uint32
        h.mg_self_protection_class.restype = ctypes.c_int
        h.mg_platform_tag.restype = ctypes.c_char_p
        if h.mg_abi_version() != ABI_VERSION:
            raise GuardError(-20, "abi")
        self.protection_class = _CLASS_NAME.get(h.mg_self_protection_class(), "unprotected")
        self.platform = h.mg_platform_tag().decode()

    # ---- section 2 sequence ----
    def init(self, manifest_json, signatures, pins_json,
             expect_commit=None, expect_platform=None, bundle_root=None,
             revocation_json=None, revocation_sigs=None):
        p = _MgInitParams()
        mj = bytes(manifest_json); sg = bytes(signatures or b""); pj = bytes(pins_json)
        self._keepalive += [mj, sg, pj]
        p.manifest_json = mj; p.manifest_json_len = len(mj)
        p.signatures = sg; p.signatures_len = len(sg)
        p.pins_json = pj; p.pins_json_len = len(pj)
        p.expect_commit = expect_commit.encode() if expect_commit else None
        p.expect_platform = expect_platform.encode() if expect_platform else None
        p.bundle_root = bundle_root.encode() if bundle_root else None
        if revocation_json:
            rj = bytes(revocation_json); self._keepalive.append(rj)
            p.revocation_json = rj; p.revocation_json_len = len(rj)
        if revocation_sigs:
            rs = bytes(revocation_sigs); self._keepalive.append(rs)
            p.revocation_sigs = rs; p.revocation_sigs_len = len(rs)
        _check(self._h.mg_init(ctypes.byref(p)), "init")

    def verify_startup(self, modules=None):
        modules = modules or []
        arr = (_MgModuleRef * len(modules))()
        hold = []
        for i, (served, absp) in enumerate(modules):
            sb = served.encode(); ab = absp.encode(); hold += [sb, ab]
            arr[i].path = sb; arr[i].abs_path = ab
        digest = (ctypes.c_uint8 * 32)()
        cls = ctypes.c_int(0)
        _check(self._h.mg_verify_startup(arr if modules else None,
                                         ctypes.c_size_t(len(modules)),
                                         digest, ctypes.byref(cls)), "verify_startup")
        return bytes(digest), _CLASS_NAME.get(cls.value, "unprotected")

    def endpoint_add(self, host, port):
        _check(self._h.mg_endpoint_add(host.encode(), ctypes.c_uint16(port)), "endpoint_add")

    def endpoint_allowed(self, host, port):
        allowed = ctypes.c_int(0)
        rc = self._h.mg_endpoint_allowed(host.encode(), ctypes.c_uint16(port), ctypes.byref(allowed))
        return bool(allowed.value)

    def rint_init(self):
        """Returns the 194-byte V2 commitment (binds class + manifest_digest +
        the secret-unwrap public key). library_secret is NOT passed here: it is
        installed separately via install_secret with an HPKE-wrapped blob."""
        out = (ctypes.c_uint8 * 194)()
        _check(self._h.mg_rint_init(out), "rint_init")
        return bytes(out)

    def install_secret(self, wrapped):
        """Install the per-release library_secret, HPKE-wrapped to the unwrap
        public key in the commitment. The plaintext secret is never exposed to
        Python; it is unwrapped inside the library."""
        w = bytes(wrapped)
        _check(self._h.mg_rint_install_secret(w, ctypes.c_size_t(len(w))), "install_secret")

    def rint_tick(self):
        ep = ctypes.c_uint64(0)
        _check(self._h.mg_rint_tick(ctypes.byref(ep)), "rint_tick")
        return ep.value

    def rint_prove(self, verifier_nonce):
        n = bytes(verifier_nonce); out = (ctypes.c_uint8 * 104)()
        _check(self._h.mg_rint_prove(n, ctypes.c_size_t(len(n)), out), "rint_prove")
        return bytes(out)

    def session_begin(self):
        x = (ctypes.c_uint8 * 32)(); k = (ctypes.c_uint8 * 1184)()
        _check(self._h.mg_session_begin(x, k), "session_begin")
        return bytes(x), bytes(k)

    def session_derive(self, peer_x25519_pub, mlkem_ct):
        _check(self._h.mg_session_derive(bytes(peer_x25519_pub), bytes(mlkem_ct)), "session_derive")

    def session_ready(self):
        return self._h.mg_session_ready() == MG_OK

    def claim_verify(self, claim_json, claim_sig, issuer_pub, nonce):
        class _P(ctypes.Structure):
            _fields_ = [("cj", ctypes.c_char_p), ("cjl", ctypes.c_size_t),
                        ("cs", ctypes.c_char_p), ("csl", ctypes.c_size_t),
                        ("ip", ctypes.c_char_p), ("ipl", ctypes.c_size_t),
                        ("nn", ctypes.c_char_p), ("nnl", ctypes.c_size_t)]
        cj = bytes(claim_json); cs = bytes(claim_sig); ip = bytes(issuer_pub); nn = bytes(nonce)
        p = _P(cj, len(cj), cs, len(cs), ip, len(ip), nn, len(nn))
        self._h.mg_claim_verify.argtypes = [ctypes.c_void_p]
        _check(self._h.mg_claim_verify(ctypes.byref(p)), "claim_verify")

    def claim_get(self, field):
        buf = ctypes.create_string_buffer(512)
        ln = ctypes.c_size_t(512)
        _check(self._h.mg_claim_get(field.encode(), buf, ctypes.byref(ln)), "claim_get")
        return buf.value.decode()

    def seccomp_apply(self, enforce=False):
        return self._h.mg_seccomp_apply(ctypes.c_int(1 if enforce else 0))

    def arm(self):
        _check(self._h.mg_arm(), "arm")

    def status(self):
        import json
        buf = ctypes.create_string_buffer(512)
        ln = ctypes.c_size_t(512)
        _check(self._h.mg_status(buf, ctypes.byref(ln)), "status")
        return json.loads(buf.value.decode())


def wrap_secret(verify_lib, unwrap_pub: bytes, secret: bytes) -> bytes:
    """Operator-side HPKE-wrap of the per-release library_secret TO the unwrap
    public key from a commitment (commitment[33:65]). Uses the verify library's
    mgv_wrap_secret (public operation). verify_lib is a ctypes.CDLL handle or a
    path. Returns the wrapped blob to hand to Guard.install_secret."""
    if isinstance(verify_lib, str):
        verify_lib = ctypes.CDLL(verify_lib)
    verify_lib.mgv_wrap_secret.restype = ctypes.c_int
    out = (ctypes.c_uint8 * (60 + len(secret)))()
    ln = ctypes.c_size_t(len(out))
    rc = verify_lib.mgv_wrap_secret(bytes(unwrap_pub), bytes(secret), ctypes.c_size_t(len(secret)),
                                    out, ctypes.byref(ln))
    if rc != 1:
        raise GuardError(-23, "wrap_secret")
    return bytes(out[:ln.value])


def load_guard(require: str = "preferred"):
    """Load the guard. ``require`` is the sealed ``learner_protection`` value:
    'required' | 'preferred' | 'off'. Returns a Guard or PyGuard. Raises
    GuardError if 'required' and no native library resolves."""
    if require == "off":
        from .pyguard import PyGuard
        return PyGuard()
    h = _probe_cdll()
    if h is not None:
        try:
            return Guard(h)
        except GuardError:
            if require == "required":
                raise
    if require == "required":
        raise GuardError(-20, "load (no native library and learner_protection=required)")
    from .pyguard import PyGuard
    return PyGuard()
