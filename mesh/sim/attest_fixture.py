"""Test and CPU-kit fixtures for attestation: a software TPM process, a simulated measured boot, an
endorsement certificate chain, a signed release.

The TPM is the TCG reference implementation (``tpm_server``, built by ``ops/release/attest/build_swtpm.sh``):
every TPM structure a test verifies (TPMT_PUBLIC, TPMS_ATTEST, TPMT_SIGNATURE, the credential a TPM opens)
is made by that implementation, not by this file. What this file DOES make up, and a real machine would not:
the endorsement certificate chain (a real TPM's comes from its vendor; here a test root signs the simulator's
real endorsement public key), and the boot event log (a real machine's firmware extends the PCRs and writes
the log; here ``measured_boot`` extends the simulator's PCRs with the same digests it writes to the log).

Never used by a production path.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from nacl.signing import SigningKey

from mesh.control import attestation as A
from mesh.control import attestation_backends as B
from mesh.control import attestation_service as SVC
from mesh.control import attestation_tpm as T

DEFAULT_SWTPM_BIN = str(Path(__file__).resolve().parents[4] / "_tools" / "swtpm" / "tpm_server")
EV_S_CRTM_VERSION = 0x00000008
EV_EFI_ACTION = 0x80000007


def swtpm_binary() -> Path:
    path = Path(os.environ.get("MESH_SWTPM_BIN", DEFAULT_SWTPM_BIN))
    if not path.is_file():
        raise RuntimeError(f"software TPM binary not found at {path}: run ops/release/attest/build_swtpm.sh")
    return path


def _free_port_pair() -> int:
    import random
    for attempt in range(400):
        if attempt < 40:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
        else:
            # A host with tens of thousands of outgoing connections (seen on the shared Linux host): the
            # port after a free ephemeral port is always some connection's local port. Look below the
            # ephemeral range instead.
            port = random.randrange(20000, 32000, 2)
        ok = True
        for p in (port, port + 1):
            t = socket.socket()
            try:
                t.bind(("127.0.0.1", p))
            except OSError:
                ok = False
            finally:
                t.close()
        if ok:
            return port
    raise RuntimeError("no free port pair for the software TPM")


class SoftTpm:
    """One ``tpm_server`` process with its own state directory. ``target`` is what a TpmAttestor opens."""

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        from mesh.participant.attest.tpm_device import Tpm
        last = ""
        # A loaded host: the port pair may be taken between the probe and the bind, or the process may be
        # slow to listen. Try again on another pair rather than fail every test that needs a TPM.
        for attempt in range(6):
            self.port = _free_port_pair()
            self.target = f"sim:127.0.0.1:{self.port}"
            self._log = open(self.work_dir / "tpm_server.log", "ab")
            self.proc = subprocess.Popen([str(swtpm_binary()), "-rm", "-port", str(self.port), "-ipaddr", "127.0.0.1"],
                                         cwd=str(self.work_dir), stdout=self._log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    Tpm.open(self.target, power_on=True).close()
                    return
                except OSError as exc:
                    last = f"{type(exc).__name__}: {exc}"
                    if self.proc.poll() is not None or time.monotonic() > deadline:
                        break
                    time.sleep(0.05)
            self.stop()
        raise RuntimeError(f"software TPM did not start after 6 tries: {last}")

    def open(self):
        from mesh.participant.attest.tpm_device import Tpm
        return Tpm.open(self.target)

    def reboot(self) -> None:
        """Power-cycle: PCRs reset to zero, the TPM's reset counter advances, keys are re-derived the same."""
        import struct
        plat = socket.create_connection(("127.0.0.1", self.port + 1), timeout=10)
        try:
            for signal in (2, 1, 11):   # POWER_OFF, POWER_ON, NV_ON
                plat.sendall(struct.pack(">I", signal))
                plat.recv(4)
        finally:
            plat.close()
        tpm = self.open()
        try:
            tpm.startup()
        finally:
            tpm.close()

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._log.close()


# --------------------------------------------------------------------------- endorsement certificate chain

TCG_KP_EK_CERTIFICATE = "2.23.133.8.1"


def mint_ek_chain(ek_public: bytes, *, not_after_days: int = 3650, expired: bool = False, eku: bool = True,
                  leaf_ca: bool = False, key_usage: str = "key_encipherment",
                  intermediate_path_length: int | None = 0) -> dict[str, Any]:
    """A vendor root, one intermediate and an endorsement certificate over the TPM's REAL endorsement key."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    start = now - datetime.timedelta(days=30)
    end = now + datetime.timedelta(days=not_after_days)

    def name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    root_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    inter_key = ec.generate_private_key(ec.SECP256R1())

    def build(subject, issuer, pub, signer, ca: bool, nb=start, na=end, path_length=None, leaf=False):
        b = (x509.CertificateBuilder().subject_name(name(subject)).issuer_name(name(issuer)).public_key(pub)
             .serial_number(x509.random_serial_number()).not_valid_before(nb).not_valid_after(na)
             .add_extension(x509.BasicConstraints(ca=ca, path_length=path_length if ca else None), critical=True))
        if leaf and eku:
            b = b.add_extension(x509.ExtendedKeyUsage([x509.ObjectIdentifier(TCG_KP_EK_CERTIFICATE)]), critical=False)
        if leaf and key_usage:
            flags = dict(digital_signature=False, content_commitment=False, key_encipherment=False,
                         data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False,
                         encipher_only=False, decipher_only=False)
            flags[key_usage] = True
            b = b.add_extension(x509.KeyUsage(**flags), critical=True)
        return b.sign(signer, hashes.SHA256())

    root = build("Test TPM Vendor Root", "Test TPM Vendor Root", root_key.public_key(), root_key, True)
    inter = build("Test TPM Vendor EK CA", "Test TPM Vendor Root", inter_key.public_key(), root_key, True,
                  path_length=intermediate_path_length)
    ek_pub = T._public_key_object(T.parse_public(ek_public))
    if expired:
        ek = build("Test TPM EK", "Test TPM Vendor EK CA", ek_pub, inter_key, leaf_ca, leaf=True,
                   nb=now - datetime.timedelta(days=400), na=now - datetime.timedelta(days=30))
    else:
        ek = build("Test TPM EK", "Test TPM Vendor EK CA", ek_pub, inter_key, leaf_ca, leaf=True)
    der = serialization.Encoding.DER
    return {"root_der": root.public_bytes(der), "intermediate_der": inter.public_bytes(der),
            "ek_certificate_der": ek.public_bytes(der), "intermediate_key": inter_key,
            "root_sha256": hashlib.sha256(root.public_bytes(der)).digest()}


def mint_ek_certificate(chain: Mapping[str, Any], ek_public: bytes) -> dict[str, Any]:
    """The endorsement certificate of ANOTHER TPM under the same vendor chain (``mint_ek_chain``'s result):
    a second machine of the same vendor."""
    import datetime as _dt
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import NameOID
    now = _dt.datetime.now(_dt.timezone.utc)
    name = lambda cn: x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])  # noqa: E731
    cert = (x509.CertificateBuilder().subject_name(name("Test TPM EK")).issuer_name(name("Test TPM Vendor EK CA"))
            .public_key(T._public_key_object(T.parse_public(ek_public))).serial_number(x509.random_serial_number())
            .not_valid_before(now - _dt.timedelta(days=30)).not_valid_after(now + _dt.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.ObjectIdentifier(TCG_KP_EK_CERTIFICATE)]), critical=False)
            .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=True,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .sign(chain["intermediate_key"], hashes.SHA256()))
    return dict(chain, ek_certificate_der=cert.public_bytes(serialization.Encoding.DER))


def another_machine(work_dir: str | Path, *, chain: Mapping[str, Any], image: Mapping[str, Any]) -> dict[str, Any]:
    """A second machine of the same vendor that booted the same image: its own software TPM (its own
    endorsement key, so its own device identity), a certificate under the same chain, the same measured
    boot. {"tpm", "chain", "boot", "image"}; the caller stops ``tpm``."""
    tpm = SoftTpm(work_dir)
    h = tpm.open()
    try:
        ekh, ek_public, _n = h.create_ek()
        h.flush(ekh)
    finally:
        h.close()
    return {"tpm": tpm, "chain": mint_ek_certificate(chain, ek_public), "boot": measured_boot(tpm, **image),
            "image": dict(image)}


# --------------------------------------------------------------------------- a measured boot

def boot_events(*, uki: bytes, verity_root: bytes, boot_app_digest: bytes, authority_cert: bytes,
                secure_boot: bool = True, initrd: bytes = b"initrd", firmware: bytes = b"firmware 1.0",
                runtime: Sequence[str] = ("enter-initrd", "leave-initrd", "ready")) -> tuple[list[dict], list[dict]]:
    """(firmware events, runtime log) of a boot of a sealed image, in the shapes a real log has: Secure Boot
    state and the authorising certificate in PCR 7, the boot application in PCR 4, the unified kernel image
    (whose command line carries the verity root hash) in PCR 11, the initrd in PCR 9, and the image's own
    phase extends in PCR 11 afterwards."""
    sha = lambda b: hashlib.sha256(b).digest()

    def ev(pcr: int, typ: int, data: bytes, digest: bytes | None = None) -> dict:
        return {"pcr": pcr, "type": typ, "digests": {T.TPM_ALG_SHA256: digest or sha(data)}, "data": data}

    sb = T.build_uefi_variable("SecureBoot", b"\x01" if secure_boot else b"\x00")
    auth = T.build_uefi_variable("db", b"\x11" * 16 + authority_cert)
    events = [
        ev(0, EV_S_CRTM_VERSION, firmware),
        ev(0, T.EV_SEPARATOR, b"\x00\x00\x00\x00"),
        ev(7, T.EV_EFI_VARIABLE_DRIVER_CONFIG, sb),
        ev(7, T.EV_EFI_VARIABLE_DRIVER_CONFIG, T.build_uefi_variable("PK", b"platform-key")),
        ev(7, T.EV_SEPARATOR, b"\x00\x00\x00\x00"),
        ev(7, T.EV_EFI_VARIABLE_AUTHORITY, auth),
        ev(4, EV_EFI_ACTION, b"Calling EFI Application from Boot Option"),
        ev(4, T.EV_SEPARATOR, b"\x00\x00\x00\x00"),
        ev(4, T.EV_EFI_BOOT_SERVICES_APPLICATION, b"\\EFI\\BOOT\\BOOTAA64.EFI", digest=boot_app_digest),
        ev(11, T.EV_IPL, b".linux\x00", digest=sha(uki)),
        ev(11, T.EV_IPL, b".cmdline\x00", digest=sha(b"root=/dev/mapper/root roothash=" + verity_root.hex().encode())),
        ev(9, T.EV_IPL, b"initrd", digest=sha(initrd)),
    ]
    runtime_log = [{"pcr": 11, "event": text, "digest": sha(text.encode()).hex()} for text in runtime]
    return events, runtime_log


def measured_boot(tpm: SoftTpm, **kwargs: Any) -> dict[str, Any]:
    """Extend the software TPM's PCRs as that boot would and return what the learner side then holds:
    {"event_log": bytes, "runtime_log": [...], "pcrs": {index: final value}}."""
    events, runtime_log = boot_events(**kwargs)
    h = tpm.open()
    try:
        for e in events:
            h.pcr_extend(e["pcr"], e["digests"][T.TPM_ALG_SHA256])
        for r in runtime_log:
            h.pcr_extend(int(r["pcr"]), bytes.fromhex(r["digest"]))
        pcrs = h.pcr_read(range(0, 16))
    finally:
        h.close()
    return {"event_log": T.build_event_log(events), "runtime_log": runtime_log, "pcrs": pcrs}


def golden_for(boot: Mapping[str, Any], *, boot_app_digest: bytes, authority_cert: bytes,
               verity_root: bytes) -> dict[str, Any]:
    """The golden measurements of the image that booted as ``boot`` (the sealed-image lane's format)."""
    return {"format": B.SPARK_GOLDEN_FORMAT, "release_manifest_digest": "", "image_epoch": 1,
            "verity_root_hash": verity_root.hex(),
            "pcr11": {"ready": bytes(boot["pcrs"][11]).hex()}, "pcr9": [bytes(boot["pcrs"][9]).hex()],
            "pcr4_allowed": [boot_app_digest.hex()],
            "secure_boot_authorities": [hashlib.sha256(authority_cert).hexdigest()],
            "firmware_pcrs_policy": "log-consistent"}


# --------------------------------------------------------------------------- signed releases, revocations

def release_keys(n: int = 3, k: int = 2) -> dict[str, Any]:
    """Test release keys. {"seeds": [...], "sealed": the run object's ``attestation.release_keys``}."""
    seeds = [os.urandom(32) for _ in range(n)]
    pubs = sorted(bytes(SigningKey(s).verify_key.encode()) for s in seeds)
    return {"seeds": seeds, "sealed": {"k": int(k), "keys": pubs}}


def make_release(seeds: Sequence[bytes], *, platform: str, commit: str = "0" * 40,
                 files: Mapping[str, bytes] | None = None, signers: int | None = None) -> dict[str, Any]:
    """A release manifest listing ``files`` (path -> content), signed by the first ``signers`` seeds.
    Returns {"digest", "manifest_json", "sigs", "files", "row"} (``row``: the control-store row)."""
    files = dict(files or {})
    manifest = {"schema": "release/1", "commit": commit, "platform": platform, "built_from_clean": True,
                "source_date_epoch": 1, "toolchains": {}, "locks": {}, "guard_class": "ABSENT",
                "files": [{"path": p, "size": len(c), "sha256": hashlib.sha256(c).hexdigest(), "mode": "0644",
                           "role": "golden"} for p, c in sorted(files.items())]}
    digest = A.release_manifest_digest(manifest)
    use = list(seeds)[: (len(seeds) if signers is None else signers)]
    sigs = [bytes(SigningKey(s).sign(A.DOMAIN_RELEASE + digest).signature) for s in use]
    mj = A.canonical_json(manifest)
    return {"digest": digest, "manifest_json": mj, "sigs": sigs, "files": files,
            "row": SVC.encode_release_row(mj, sigs, files)}


def write_release_dir(root: str | Path, name: str, release: Mapping[str, Any]) -> Path:
    d = Path(root) / name
    (d / "RELEASE_MANIFEST.sig.d").mkdir(parents=True, exist_ok=True)
    (d / "RELEASE_MANIFEST.json").write_bytes(release["manifest_json"])
    for i, sig in enumerate(release["sigs"]):
        (d / "RELEASE_MANIFEST.sig.d" / f"{i:02d}.sig").write_bytes(sig)
    for path, content in release["files"].items():
        (d / path).parent.mkdir(parents=True, exist_ok=True)
        (d / path).write_bytes(content)
    return d


def signed_revocation(seeds: Sequence[bytes], *, run_object: Mapping[str, Any], epoch: int,
                      releases: Sequence[bytes] = (), devices: Sequence[bytes] = (), signers: int | None = None) -> bytes:
    body = A.build_revocation(run_object=run_object, epoch=epoch, issued_at_ms=int(time.time() * 1000),
                              releases=releases, devices=devices)
    use = list(seeds)[: (len(seeds) if signers is None else signers)]
    msg = A.revocation_signing_message(body)
    return A.seal_revocation(body, [bytes(SigningKey(s).sign(msg).signature) for s in use])


def spark_fixture(work_dir: str | Path, seeds: Sequence[bytes], *, platform: str = "linux-arm64") -> dict[str, Any]:
    """Everything one simulated sealed Spark needs: a running software TPM that has "booted" an image, its
    endorsement chain, the release whose golden measurements match that boot. The caller stops ``tpm``."""
    tpm = SoftTpm(work_dir)
    h = tpm.open()
    try:
        ekh, ek_public, _n = h.create_ek()
        h.flush(ekh)
    finally:
        h.close()
    chain = mint_ek_chain(ek_public)
    image = {"uki": b"unified kernel image " + os.urandom(8), "verity_root": os.urandom(32),
             "boot_app_digest": os.urandom(32), "authority_cert": b"0\x82 operator secure boot certificate"}
    boot = measured_boot(tpm, **image)
    golden = golden_for(boot, boot_app_digest=image["boot_app_digest"], authority_cert=image["authority_cert"],
                        verity_root=image["verity_root"])
    release = make_release(seeds, platform=platform,
                           files={"spark/" + B.GOLDEN_SUFFIX: json.dumps(golden, sort_keys=True).encode()})
    return {"tpm": tpm, "chain": chain, "boot": boot, "image": image, "golden": golden, "release": release,
            "ek_public": ek_public}


def tpm_attestor(fx: Mapping[str, Any], *, pcrs: Sequence[int]):
    from mesh.participant.attest.client import TpmAttestor
    return TpmAttestor(
        fx["tpm"].target, pcrs=pcrs, ek_certificate_der=fx["chain"]["ek_certificate_der"],
        chain_der=[fx["chain"]["intermediate_der"], fx["chain"]["root_der"]],
        event_log=fx["boot"]["event_log"], runtime_log=fx["boot"]["runtime_log"],
        image={"verity_root_hash": fx["image"]["verity_root"].hex(),
               "release_manifest_digest": fx["release"]["digest"].hex(), "slot": "a", "image_epoch": 1})


def write_spark_volume(fx: Mapping[str, Any], volume: str | Path, *, pcrs: Sequence[int]) -> dict[str, Any]:
    """Lay out, in a learner's volume, what ``mesh.participant.attest.client.attestor_from_config`` reads to
    attest with the fixture's TPM: the config a sealed image's installer would write (``attestation.json``
    without the admission digest, which the join adds)."""
    vol = Path(volume)
    (vol / "attest").mkdir(parents=True, exist_ok=True)
    (vol / "attest" / "ek.der").write_bytes(fx["chain"]["ek_certificate_der"])
    (vol / "attest" / "chain0.der").write_bytes(fx["chain"]["intermediate_der"])
    (vol / "attest" / "chain1.der").write_bytes(fx["chain"]["root_der"])
    (vol / "attest" / "event_log.bin").write_bytes(fx["boot"]["event_log"])
    cfg = {"kind": A.CLASS_MEASURED_TPM, "release": fx["release"]["digest"].hex(), "tpm": fx["tpm"].target,
           "pcrs": [int(i) for i in pcrs],
           "tpm_files": {"ek_certificate": "attest/ek.der", "chain": ["attest/chain0.der", "attest/chain1.der"],
                         "event_log": "attest/event_log.bin"},
           "runtime_log": fx["boot"]["runtime_log"],
           "image": {"verity_root_hash": fx["image"]["verity_root"].hex(),
                     "release_manifest_digest": fx["release"]["digest"].hex(), "slot": "a", "image_epoch": 1}}
    (vol / "attestation.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg


def write_software_volume(volume: str | Path, release: bytes) -> dict[str, Any]:
    vol = Path(volume)
    vol.mkdir(parents=True, exist_ok=True)
    cfg = {"kind": A.CLASS_SOFTWARE, "release": bytes(release).hex(), "device_key_file": "attest-device.key"}
    (vol / "attestation.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg
