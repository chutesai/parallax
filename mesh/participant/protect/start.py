"""THE protected start of a learner process: one sequence, the same on every platform.

Called by the real learner boot (``mesh/participant/boot.py``), by the entry point inside the Mac application
(``mesh/participant/macapp.py``), by the entry point of the Spark image (``learner-start`` runs
``python -I -P -m mesh.participant.boot``) and by the CPU kit's learner. Selected ONLY by the sealed run key
``learner_protection`` (``mesh/control/learner_protection.py``); with the key absent or off, ``begin``
returns None and nothing is loaded.

    1  LOAD      ``<bundle>/lib/libmesh_guard.{so,dylib}``, a file the signed bundle manifest lists. Never a
                 path outside the bundle. No library in the bundle: mode ``required`` refuses
                 (guard_library_missing); mode ``preferred`` runs the Python fallback, which verifies the
                 same manifest, reports "unprotected" and sends NO runtime component.
    2  INIT      the bundle manifest, its detached signatures and the SEALED release pins of the run object
                 (never pins read from the bundle itself).
    3  VERIFY    one-shot startup verification: at least k pinned signatures over the manifest digest
                 (``mesh.trust.release_manifest``), every listed file by SHA-256, the library itself. The
                 process stops here BY NAME on a modified file.
    4  COMMIT    the library makes its session keys and the commitment (protection class, the verified
                 manifest digest, the public key the release secret will be wrapped to).
    5  ADMISSION the commitment travels in the attestation envelope (``envelope_component``); the validators
                 verify it and record its digest in the admission record.
    6  CLAIM     the launch claim a validator signed for THIS admission (bundle manifest digest, participant,
                 that validator's challenge) is verified by the library and frozen.
    7  SECRET    the relay wraps the release's library secret to the commitment's key for an admitted session
                 of an allowed attestation class; the library unwraps it inside itself.
    8  ARM       configuration frozen.
    9  RENEW     each attestation renewal carries a continuity proof over the envelope's qualifying data
                 (so over the session key), with the library's HMAC under the release secret.

A process holds ONE protected start (the library's state is per process).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.control import learner_protection as LP
from mesh.trust import release_manifest as RM

from .loader import Guard, GuardError

log = logging.getLogger("mesh.participant.protect")

RUNTIME_KIND = "mesh-guard/1"
MANIFEST_NAME = "RELEASE_MANIFEST.json"
SIG_DIR_NAME = "RELEASE_MANIFEST.sig.d"
LIB_NAMES = {"macos-arm64": "lib/libmesh_guard.dylib", "linux-arm64": "lib/libmesh_guard.so",
             "linux-x86_64": "lib/libmesh_guard.so"}

_LOCK = threading.Lock()
_CURRENT: "ProtectedStart | None" = None
_REFUSED: "ProtectionRefused | None" = None     # a process refused once stays refused (the library is one-shot)


class ProtectionRefused(RuntimeError):
    """The protected start refused; ``reason`` is the stable name operators count and tests assert."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"learner protection refused: {reason}" + (f" ({detail})" if detail else ""))
        self.reason = str(reason)


def host_platform() -> str:
    import platform as _p
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-arm64" if _p.machine() in ("aarch64", "arm64") else "linux-x86_64"


def installed_bundle_root() -> Path | None:
    """The bundle this process runs from: the nearest directory above the ``mesh`` package that holds a
    release manifest (``<bundle>/python/src/mesh/...`` in a staged bundle, the package's payload directory
    in an application or an image). None: a development tree, not an installed bundle."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / MANIFEST_NAME).is_file():
            return parent
    return None


def pack_signatures(sig_dir: Path) -> bytes:
    """The detached signatures of a manifest as the library reads them:
    records of [1 byte key id length][key id][1 byte signature length][signature]."""
    out = bytearray()
    if sig_dir.is_dir():
        for p in sorted(sig_dir.glob("*.sig")):
            sig = p.read_bytes()
            if len(sig) != 64:                    # tolerate a hex or base64 text file of the release tooling
                text = sig.strip()
                try:
                    sig = bytes.fromhex(text.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    import base64
                    try:
                        sig = base64.b64decode(text, validate=True)
                    except Exception:
                        continue
            if len(sig) != 64:
                continue
            keyid = p.stem.encode("ascii", "replace")[:255]
            out += bytes([len(keyid)]) + keyid + bytes([64]) + sig
    return bytes(out)


class ProtectedStart:
    """The state of one process's protected start. Built by ``begin``."""

    def __init__(self, *, guard: Any, native: bool, mode: str, bundle_root: Path, manifest_digest: bytes,
                 protection_class: str, commitment: bytes | None) -> None:
        self.guard = guard
        self.native = bool(native)
        self.mode = mode
        self.bundle_root = bundle_root
        self.manifest_digest = bytes(manifest_digest)
        self.protection_class = protection_class
        self.commitment = commitment
        self.claim_bound = False
        self.secret_installed = False
        self.armed = False
        self.proofs = 0
        self._lock = threading.Lock()

    # ---- what the attestation client calls (mesh.participant.attest.client: any object with this method)
    def envelope_component(self, qualifying: bytes, admission: bool) -> bytes | None:
        """The envelope's ``runtime`` bytes. Admission: the commitment. Renewal: the commitment and a
        continuity proof over the 32 qualifying bytes. None where no library runs (the fallback): the
        envelope then carries no runtime component, which is the declared state of this learner."""
        if not self.native or self.commitment is None:
            return None
        from mesh.wire import cbor
        if admission:
            return cbor.encode({"kind": RUNTIME_KIND, "commitment": self.commitment, "protection": self.protection_class})
        with self._lock:
            if not self.secret_installed:
                raise ProtectionRefused("guard_secret_not_installed",
                                        "no release secret was released to this session: it cannot prove")
            try:
                self.guard.rint_tick()
                proof = self.guard.rint_prove(bytes(qualifying))
            except GuardError as exc:
                raise ProtectionRefused(f"guard_{exc.name}", "continuity proof") from None
            self.proofs += 1
        return cbor.encode({"kind": RUNTIME_KIND, "commitment": self.commitment, "proof": proof})

    # ---- step 6
    def bind_claim(self, claims: Sequence[Mapping[str, Any]], *, validator_keys: Mapping[str, bytes],
                   challenges: Mapping[str, bytes]) -> str:
        """Verify ONE validator's launch claim with the library and freeze it. ``claims``: what the admission
        returned ({"validator_id", "claim", "sig"}); ``validator_keys``: the sealed validator public keys by
        id; ``challenges``: this admission's challenge of each validator (the claim's nonce). Returns the
        validator whose claim was bound. Refuses by name when none verifies."""
        if not self.native:
            return ""
        last = "no claim was returned by the admission"
        for c in claims:
            vid = str(c.get("validator_id", ""))
            pub, nonce = validator_keys.get(vid), challenges.get(vid)
            if pub is None or nonce is None:
                last = f"claim of {vid!r}: not a sealed validator of this admission"
                continue
            try:
                self.guard.claim_verify(bytes(c["claim"]), bytes(c["sig"]), bytes(pub), bytes(nonce))
            except GuardError as exc:
                last = f"claim of {vid!r}: {exc.name}"
                continue
            self.claim_bound = True
            log.warning("PROTECT_CLAIM_BOUND validator=%s", vid)
            return vid
        raise ProtectionRefused("guard_launch_claim", last)

    # ---- step 7
    def secret_request(self) -> dict[str, Any]:
        """What the learner adds to its first challenge request to a relay: the commitment the secret is to
        be wrapped to. Empty once the secret is installed, or where no library runs."""
        if not self.native or self.secret_installed or self.commitment is None:
            return {}
        return {"guard_commitment": self.commitment}

    def take_secret(self, reply: Mapping[str, Any]) -> bool:
        """Install the wrapped secret of a relay's reply, then ARM. True when this call installed it."""
        if not self.native or self.secret_installed:
            return False
        wrapped = reply.get("guard_secret")
        if not isinstance(wrapped, (bytes, bytearray)):
            why = reply.get("guard_secret_refused")
            if why:
                log.warning("PROTECT_SECRET_REFUSED reason=%s", why)
            return False
        with self._lock:
            try:
                self.guard.install_secret(bytes(wrapped))
            except GuardError as exc:
                raise ProtectionRefused(f"guard_{exc.name}", "the wrapped release secret did not open in the library") from None
            self.secret_installed = True
        log.warning("PROTECT_SECRET_INSTALLED")
        self.arm()
        return True

    # ---- step 8
    def arm(self) -> None:
        with self._lock:
            if self.armed:
                return
            try:
                self.guard.arm()
            except GuardError as exc:
                raise ProtectionRefused(f"guard_{exc.name}", "arm") from None
            self.armed = True
        log.warning("PROTECT_ARMED class=%s", self.protection_class)

    def status(self) -> dict[str, Any]:
        return {"native": self.native, "mode": self.mode, "protection_class": self.protection_class,
                "manifest_digest": self.manifest_digest.hex(), "claim_bound": self.claim_bound,
                "secret_installed": self.secret_installed, "armed": self.armed, "proofs": self.proofs}


def current() -> "ProtectedStart | None":
    return _CURRENT


def begin(run_object: Mapping[str, Any], *, bundle_root: str | os.PathLike | None = None,
          endpoints: Sequence[tuple[str, int]] = ()) -> "ProtectedStart | None":
    """Steps 1 to 4. None when the run does not seal ``learner_protection`` (or seals it off). Raises
    ProtectionRefused by name; the caller must then not train. Idempotent in a process."""
    global _CURRENT, _REFUSED
    policy = LP.optional(run_object)
    if policy is None:
        return None
    with _LOCK:
        if _CURRENT is not None:
            return _CURRENT
        if _REFUSED is not None:
            # The first refusal is the answer of this process: the library's startup verification runs
            # once, and a second attempt would only report that it already ran.
            raise ProtectionRefused(_REFUSED.reason, "refused earlier in this process")
        try:
            return _begin_locked(run_object, policy, bundle_root, endpoints)
        except ProtectionRefused as exc:
            _REFUSED = exc
            raise


def _begin_locked(run_object: Mapping[str, Any], policy: Mapping[str, Any], bundle_root: Any,
                  endpoints: Sequence[tuple[str, int]]) -> "ProtectedStart":
    global _CURRENT
    mode = str(policy["mode"])
    root = Path(bundle_root) if bundle_root else installed_bundle_root()
    if root is None or not (root / MANIFEST_NAME).is_file():
        if mode == "required":
            raise ProtectionRefused("guard_bundle_missing",
                                    "learner_protection is required and this process does not run from a release bundle")
        # preferred, and no bundle at all (a development tree): nothing to verify and nothing to load.
        # The learner runs unprotected and says so: no commitment, class "unprotected", empty digest.
        st = ProtectedStart(guard=None, native=False, mode=mode, bundle_root=Path("."), manifest_digest=b"",
                            protection_class="unprotected", commitment=None)
        _CURRENT = st
        log.warning("PROTECT_STARTED native=False class=unprotected manifest=none mode=%s (no release bundle)", mode)
        return st
    root = root.resolve()
    manifest_json = (root / MANIFEST_NAME).read_bytes()
    try:
        manifest = json.loads(manifest_json)
    except ValueError:
        raise ProtectionRefused("guard_manifest_format", "the bundle's manifest is not JSON") from None
    signatures = pack_signatures(root / SIG_DIR_NAME)
    if not signatures:
        # refused here for the library AND the fallback (which would otherwise verify nothing)
        raise ProtectionRefused("guard_manifest_sig", "the bundle's manifest carries no signature")
    pins_json = LP.release_pins_json(run_object)
    platform = host_platform()
    if manifest.get("platform") != platform:
        raise ProtectionRefused("guard_platform", f"the bundle is for {manifest.get('platform')!r}, this machine is {platform}")
    listed = {str(f.get("path")) for f in manifest.get("files", [])}
    lib_rel = LIB_NAMES[platform]
    lib_path = root / lib_rel
    guard: Any
    native = lib_rel in listed and lib_path.is_file()
    if native:
        import ctypes
        try:
            guard = Guard(ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL))
        except (OSError, GuardError) as exc:
            raise ProtectionRefused("guard_library_load", f"{lib_rel}: {exc}") from None
    elif mode == "required":
        raise ProtectionRefused("guard_library_missing",
                                f"learner_protection is required and the bundle holds no {lib_rel}")
    else:
        from .pyguard import PyGuard
        guard = PyGuard()
    try:
        # A revocation list the sealed pins name travels with the installed bundle, as the release tool
        # writes it (REVOCATION.json, REVOCATION.sig.d beside the manifest). Pins that name a list and a
        # bundle without it: the library refuses (guard_revoked), it does not start unchecked.
        more: dict[str, Any] = {}
        if (root / "REVOCATION.json").is_file():
            more = {"revocation_json": (root / "REVOCATION.json").read_bytes(),
                    "revocation_sigs": pack_signatures(root / "REVOCATION.sig.d")}
        guard.init(manifest_json, signatures, pins_json, expect_platform=platform, bundle_root=str(root), **more)
        digest, cls = guard.verify_startup([])
    except GuardError as exc:
        log.error("PROTECT_REFUSED reason=guard_%s step=verify_startup bundle=%s", exc.name, root)
        raise ProtectionRefused(f"guard_{exc.name}", "startup verification against the signed manifest") from None
    if bytes(digest) != RM.manifest_digest(manifest):
        raise ProtectionRefused("guard_manifest_digest", "the library's digest is not the one function's digest")
    commitment = None
    if native:
        try:
            for host, port in endpoints:
                guard.endpoint_add(str(host), int(port))
            commitment = guard.rint_init()
        except GuardError as exc:
            raise ProtectionRefused(f"guard_{exc.name}", "session keys") from None
    st = ProtectedStart(guard=guard, native=native, mode=mode, bundle_root=root, manifest_digest=bytes(digest),
                        protection_class=str(cls), commitment=commitment)
    _CURRENT = st
    log.warning("PROTECT_STARTED native=%s class=%s manifest=%s mode=%s", native, cls, bytes(digest).hex()[:16], mode)
    apply_syscall_filter(guard, policy, native=native)
    return st


def apply_syscall_filter(guard: Any, policy: Mapping[str, Any], *, native: bool) -> str:
    """Sealed ``learner_protection.syscall_filter`` only (absent: nothing). The library installs its filter in
    THIS process; the kernel keeps it for every process this one starts and across every program they
    start (in a packaged learner: from the join on, the node supervisor, the sidecar, the training process
    and their tools). From here on no process of the learner can gain privileges through a setuid program.
    "enforce" with a library that cannot install it is a refusal, by name; "log" then only says so."""
    wanted = str(policy.get("syscall_filter") or "")
    if not wanted:
        return "none"
    rc = guard.seccomp_apply(enforce=(wanted == "enforce")) if guard is not None else -20
    if rc not in (0, None):
        if wanted == "enforce":
            log.error("PROTECT_REFUSED reason=guard_seccomp step=syscall_filter rc=%s native=%s", rc, native)
            raise ProtectionRefused("guard_seccomp", f"the system-call filter could not be installed (status {rc})")
        log.warning("PROTECT_SYSCALL_FILTER mode=none wanted=log native=%s status=%s (not installed)", native, rc)
        return "none"
    log.warning("PROTECT_SYSCALL_FILTER mode=%s native=%s", wanted, native)
    return wanted


def reset_for_tests() -> None:
    """Forget the process's protected start (the library keeps its own state: use a fresh process to start
    a second one). For unit tests of the fallback only."""
    global _CURRENT, _REFUSED
    with _LOCK:
        _CURRENT = None
        _REFUSED = None
