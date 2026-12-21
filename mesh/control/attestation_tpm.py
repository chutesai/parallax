"""TPM 2.0 structures and the verifier side of the ``measured-tpm`` attestation class.

Nothing here talks to a TPM. This module parses and checks what a TPM produced (TPMT_PUBLIC, TPMS_ATTEST,
TPMT_SIGNATURE, the TCG crypto-agile event log) and builds the one thing a verifier sends TO a TPM: the
credential of TPM2_MakeCredential, which only the TPM that holds the endorsement key can open, and only for
the attestation key whose name the verifier put in it.

Every refusal raises ``TpmEvidenceError`` with a stable ``reason`` (a short lowercase name). The admission
path turns the reason into the refusal text, so a forged, replayed or stale quote is refused BY NAME.

What a verified quote proves, and what it does not, is stated in TRUST_ATTEST.md; in one line: the PCR values
were held by a TPM whose endorsement key chains to a pinned vendor root, at the time the verifier's nonce was
known to that TPM. It says nothing about what ran after the last measurement.
"""
from __future__ import annotations

import hashlib
import hmac as _hmac
import os
import struct
from typing import Any, Iterable, Mapping, Sequence

TPM_ALG_RSA = 0x0001
TPM_ALG_SHA1 = 0x0004
TPM_ALG_AES = 0x0006
TPM_ALG_SHA256 = 0x000B
TPM_ALG_SHA384 = 0x000C
TPM_ALG_NULL = 0x0010
TPM_ALG_RSASSA = 0x0014
TPM_ALG_RSAPSS = 0x0016
TPM_ALG_ECDSA = 0x0018
TPM_ALG_ECC = 0x0023
TPM_ALG_CFB = 0x0043
TPM_ECC_NIST_P256 = 0x0003
TPM_GENERATED_VALUE = 0xFF544347
TPM_ST_ATTEST_QUOTE = 0x8018

# TPMA_OBJECT bits
OA_FIXED_TPM = 1 << 1
OA_ST_CLEAR = 1 << 2
OA_FIXED_PARENT = 1 << 4
OA_SENSITIVE_DATA_ORIGIN = 1 << 5
OA_USER_WITH_AUTH = 1 << 6
OA_ADMIN_WITH_POLICY = 1 << 7
OA_RESTRICTED = 1 << 16
OA_DECRYPT = 1 << 17
OA_SIGN = 1 << 18

# The attributes an attestation key MUST have: a restricted signing key made inside this TPM that cannot
# leave it. "restricted" is what makes a quote mean something: the TPM refuses to sign, with such a key,
# any outside data that starts with TPM_GENERATED_VALUE, so a quote cannot be forged by asking the TPM to
# sign bytes the caller made up.
AK_REQUIRED_ATTRS = OA_FIXED_TPM | OA_FIXED_PARENT | OA_SENSITIVE_DATA_ORIGIN | OA_RESTRICTED | OA_SIGN
AK_FORBIDDEN_ATTRS = OA_DECRYPT
EK_REQUIRED_ATTRS = OA_FIXED_TPM | OA_FIXED_PARENT | OA_SENSITIVE_DATA_ORIGIN | OA_RESTRICTED | OA_DECRYPT

# TCG EK Credential Profile 2.0, template L-1 (RSA 2048): the policy digest of PolicySecret(endorsement).
EK_AUTH_POLICY_SHA256 = bytes.fromhex("837197674484b3f81a90cc8d46a5d724fd52d76e06520b64f2a1da1b331469aa")

HASH_BY_ALG = {TPM_ALG_SHA1: "sha1", TPM_ALG_SHA256: "sha256", TPM_ALG_SHA384: "sha384"}
HASH_SIZE = {TPM_ALG_SHA1: 20, TPM_ALG_SHA256: 32, TPM_ALG_SHA384: 48}

MAX_EVENT_LOG_BYTES = 4 << 20
MAX_EVENTS = 16384
MAX_PCR = 24

# TCG PC Client event types the verifier names
EV_NO_ACTION = 0x00000003
EV_SEPARATOR = 0x00000004
EV_IPL = 0x0000000D
EV_EVENT_TAG = 0x00000006


class TpmEvidenceError(Exception):
    """A piece of TPM evidence was refused; ``reason`` is the stable name of the refusal."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = str(reason)
        self.detail = str(detail)


def _need(cond: bool, reason: str, detail: str = "") -> None:
    if not cond:
        raise TpmEvidenceError(reason, detail)


class Reader:
    """Bounds-checked big-endian reader over TPM wire bytes."""

    def __init__(self, data: bytes, *, what: str = "tpm_structure") -> None:
        self.d = bytes(data)
        self.p = 0
        self.what = what

    def take(self, n: int) -> bytes:
        _need(n >= 0 and self.p + n <= len(self.d), "tpm_malformed", f"{self.what}: truncated")
        out = self.d[self.p:self.p + n]
        self.p += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack(">H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack(">Q", self.take(8))[0]

    def tpm2b(self) -> bytes:
        return self.take(self.u16())

    def done(self) -> bool:
        return self.p == len(self.d)

    def end(self) -> None:
        _need(self.done(), "tpm_malformed", f"{self.what}: trailing bytes")


def tpm2b(data: bytes) -> bytes:
    return struct.pack(">H", len(data)) + bytes(data)


def pcr_selection(alg: int, pcrs: Iterable[int]) -> bytes:
    """TPML_PCR_SELECTION with one bank."""
    bitmap = bytearray(3)
    for i in pcrs:
        _need(0 <= int(i) < MAX_PCR, "tpm_malformed", f"pcr index {i}")
        bitmap[int(i) // 8] |= 1 << (int(i) % 8)
    return struct.pack(">IHB", 1, alg, 3) + bytes(bitmap)


def parse_pcr_selection(r: Reader) -> list[tuple[int, tuple[int, ...]]]:
    count = r.u32()
    _need(count <= 8, "tpm_malformed", "pcr selection count")
    out = []
    for _ in range(count):
        alg = r.u16()
        size = r.u8()
        _need(1 <= size <= 4, "tpm_malformed", "pcr select size")
        bm = r.take(size)
        out.append((alg, tuple(i for i in range(size * 8) if bm[i // 8] & (1 << (i % 8)))))
    return out


# --------------------------------------------------------------------------- public areas and names

def rsa_ek_template(unique: bytes = b"\x00" * 256) -> bytes:
    """TPMT_PUBLIC of the TCG default RSA 2048 endorsement key (template L-1)."""
    attrs = EK_REQUIRED_ATTRS | OA_ADMIN_WITH_POLICY
    return (struct.pack(">HHI", TPM_ALG_RSA, TPM_ALG_SHA256, attrs) + tpm2b(EK_AUTH_POLICY_SHA256)
            + struct.pack(">HHH", TPM_ALG_AES, 128, TPM_ALG_CFB) + struct.pack(">H", TPM_ALG_NULL)
            + struct.pack(">HI", 2048, 0) + tpm2b(unique))


def ecc_ak_template() -> bytes:
    """TPMT_PUBLIC of the attestation key this fleet uses: restricted ECDSA P-256 / SHA-256 signing key."""
    attrs = AK_REQUIRED_ATTRS | OA_USER_WITH_AUTH
    return (struct.pack(">HHI", TPM_ALG_ECC, TPM_ALG_SHA256, attrs) + tpm2b(b"")
            + struct.pack(">H", TPM_ALG_NULL) + struct.pack(">HH", TPM_ALG_ECDSA, TPM_ALG_SHA256)
            + struct.pack(">HH", TPM_ECC_NIST_P256, TPM_ALG_NULL) + tpm2b(b"") + tpm2b(b""))


def parse_public(public: bytes) -> dict[str, Any]:
    """Parse a TPMT_PUBLIC (RSA or ECC). Returns type, name_alg, attrs, auth_policy and the key."""
    r = Reader(public, what="TPMT_PUBLIC")
    typ, name_alg, attrs = r.u16(), r.u16(), r.u32()
    _need(name_alg in HASH_BY_ALG, "tpm_unsupported", f"name algorithm 0x{name_alg:04x}")
    auth_policy = r.tpm2b()
    out: dict[str, Any] = {"type": typ, "name_alg": name_alg, "attrs": attrs, "auth_policy": auth_policy}
    sym_alg = r.u16()
    if sym_alg != TPM_ALG_NULL:
        out["sym"] = (sym_alg, r.u16(), r.u16())
    if typ == TPM_ALG_RSA:
        scheme = r.u16()
        out["scheme"] = scheme
        if scheme != TPM_ALG_NULL:
            out["scheme_hash"] = r.u16()
        bits, exponent = r.u16(), r.u32()
        modulus = r.tpm2b()
        _need(bits in (2048, 3072, 4096) and len(modulus) * 8 == bits, "tpm_malformed", "rsa modulus size")
        out.update(bits=bits, exponent=exponent or 65537, modulus=modulus)
    elif typ == TPM_ALG_ECC:
        scheme = r.u16()
        out["scheme"] = scheme
        if scheme != TPM_ALG_NULL:
            out["scheme_hash"] = r.u16()
        curve, kdf = r.u16(), r.u16()
        if kdf != TPM_ALG_NULL:
            r.u16()
        x, y = r.tpm2b(), r.tpm2b()
        _need(curve == TPM_ECC_NIST_P256, "tpm_unsupported", f"ecc curve 0x{curve:04x}")
        _need(len(x) == 32 and len(y) == 32, "tpm_malformed", "ecc point size")
        out.update(curve=curve, x=x, y=y)
    else:
        raise TpmEvidenceError("tpm_unsupported", f"key type 0x{typ:04x}")
    r.end()
    return out


def name_of(public: bytes) -> bytes:
    """The TPM name of an object: nameAlg || H(TPMT_PUBLIC). It is what a quote and a credential bind."""
    r = Reader(public, what="TPMT_PUBLIC")
    r.u16()
    name_alg = r.u16()
    _need(name_alg in HASH_BY_ALG, "tpm_unsupported", f"name algorithm 0x{name_alg:04x}")
    return struct.pack(">H", name_alg) + hashlib.new(HASH_BY_ALG[name_alg], bytes(public)).digest()


def _public_key_object(pub: Mapping[str, Any]):
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    if pub["type"] == TPM_ALG_RSA:
        return rsa.RSAPublicNumbers(int(pub["exponent"]), int.from_bytes(pub["modulus"], "big")).public_key()
    return ec.EllipticCurvePublicNumbers(
        int.from_bytes(pub["x"], "big"), int.from_bytes(pub["y"], "big"), ec.SECP256R1()).public_key()


# --------------------------------------------------------------------------- endorsement key certificate

def verify_ek_certificate(ek_cert_der: bytes, chain_der: Sequence[bytes], roots_der: Sequence[bytes],
                          *, ek_public: bytes, now_s: int) -> dict[str, Any]:
    """Check the endorsement key certificate: it certifies THIS endorsement public key and chains, through
    the intermediates the learner supplied, to one of the vendor roots pinned in the run object.

    Returns {"root_sha256": digest of the root that anchored it, "ek_sha256": digest of the EK public area}.
    """
    from cryptography import x509
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

    _need(len(roots_der) >= 1, "tpm_ek_no_roots", "the run object pins no vendor root")
    _need(len(chain_der) <= 4, "tpm_ek_chain", "more than 4 intermediates")
    try:
        cert = x509.load_der_x509_certificate(bytes(ek_cert_der))
        inters = [x509.load_der_x509_certificate(bytes(c)) for c in chain_der]
        roots = [x509.load_der_x509_certificate(bytes(c)) for c in roots_der]
    except Exception as exc:
        raise TpmEvidenceError("tpm_ek_cert_malformed", type(exc).__name__) from None

    def spki(c) -> bytes:
        return c.public_key().public_bytes(serialization.Encoding.DER,
                                           serialization.PublicFormat.SubjectPublicKeyInfo)

    ek = parse_public(ek_public)
    _need(ek["attrs"] & EK_REQUIRED_ATTRS == EK_REQUIRED_ATTRS, "tpm_ek_attributes",
          "endorsement key is not a restricted, fixed decryption key")
    ek_spki = _public_key_object(ek).public_bytes(serialization.Encoding.DER,
                                                  serialization.PublicFormat.SubjectPublicKeyInfo)
    _need(spki(cert) == ek_spki, "tpm_ek_cert_key_mismatch",
          "the certificate certifies a different key than the endorsement key presented")

    def signed_by(child, parent) -> bool:
        pk = parent.public_key()
        try:
            if isinstance(pk, rsa.RSAPublicKey):
                pk.verify(child.signature, child.tbs_certificate_bytes, padding.PKCS1v15(),
                          child.signature_hash_algorithm)
            elif isinstance(pk, ec.EllipticCurvePublicKey):
                pk.verify(child.signature, child.tbs_certificate_bytes, ec.ECDSA(child.signature_hash_algorithm))
            else:
                return False
        except InvalidSignature:
            return False
        except Exception:
            return False
        return child.issuer == parent.subject

    def in_validity(c) -> bool:
        from mesh.runtime.backbone.tls import _validity_window_utc  # also on the certificate library before 42

        not_before, not_after = _validity_window_utc(c)
        nb = int(not_before.timestamp())
        na = int(not_after.timestamp())
        return nb <= int(now_s) <= na

    def is_ca(c) -> bool:
        try:
            return bool(c.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        except Exception:
            return False

    def path_length(c) -> int | None:
        try:
            return c.extensions.get_extension_for_class(x509.BasicConstraints).value.path_length
        except Exception:
            return None

    # The certificate must BE an endorsement key certificate, not merely something a vendor's authority
    # signed over this key: marked with the TCG key purpose, not an authority itself, and (where it states a
    # key usage) a key that decrypts, which is what an endorsement key of the default template does.
    _need(not is_ca(cert), "tpm_ek_cert_usage", "the endorsement certificate is a certificate authority")
    try:
        eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        purposes = {oid.dotted_string for oid in eku}
    except x509.ExtensionNotFound:
        purposes = set()
    _need(TCG_KP_EK_CERTIFICATE in purposes, "tpm_ek_cert_usage",
          "the certificate is not marked as an endorsement key certificate (TCG key purpose 2.23.133.8.1)")
    try:
        usage = cert.extensions.get_extension_for_class(x509.KeyUsage).value
        _need(bool(usage.key_encipherment) or bool(usage.key_agreement), "tpm_ek_cert_usage",
              "the certificate's key usage is not that of an endorsement key")
    except x509.ExtensionNotFound:
        pass
    _need(in_validity(cert), "tpm_ek_cert_expired", "endorsement certificate outside its validity period")
    cur = cert
    remaining = list(inters)
    below = 0           # certificate authorities already passed between the endorsement certificate and here
    for _ in range(len(inters) + 1):
        for root in roots:
            if signed_by(cur, root):
                _need(in_validity(root), "tpm_ek_cert_expired", "vendor root outside its validity period")
                return {"root_sha256": hashlib.sha256(root.public_bytes(serialization.Encoding.DER)).digest(),
                        "ek_sha256": hashlib.sha256(bytes(ek_public)).digest()}
        nxt = next((c for c in remaining if signed_by(cur, c)), None)
        if nxt is None:
            break
        _need(is_ca(nxt), "tpm_ek_chain", "an intermediate is not a certificate authority")
        limit = path_length(nxt)
        _need(limit is None or limit >= below, "tpm_ek_chain",
              "an intermediate is used deeper in the chain than its path length allows")
        _need(in_validity(nxt), "tpm_ek_cert_expired", "an intermediate is outside its validity period")
        remaining.remove(nxt)
        cur = nxt
        below += 1
    raise TpmEvidenceError("tpm_ek_untrusted", "the endorsement certificate does not chain to a pinned vendor root")


# --------------------------------------------------------------------------- credential (AK certification)

def kdfa(hash_alg: int, key: bytes, label: bytes, context_u: bytes, context_v: bytes, bits: int) -> bytes:
    """SP800-108 counter-mode KDF as TPM 2.0 Part 1 11.4.10.2 defines it (the label carries its NUL)."""
    name = HASH_BY_ALG[hash_alg]
    out = b""
    i = 1
    while len(out) * 8 < bits:
        out += _hmac.new(key, struct.pack(">I", i) + label + b"\x00" + context_u + context_v
                         + struct.pack(">I", bits), name).digest()
        i += 1
    return out[:(bits + 7) // 8]


def make_credential(ek_public: bytes, ak_name: bytes, secret: bytes, *, seed: bytes | None = None) -> tuple[bytes, bytes]:
    """TPM2_MakeCredential done by the verifier in software (TPM 2.0 Part 1, 24 "Credential Protection").

    Returns (credential_blob, encrypted_secret): the two parameters of TPM2_ActivateCredential. Only the
    TPM holding the private endorsement key can recover ``secret``, and it releases it only when an object
    whose name is exactly ``ak_name`` is loaded in that same TPM. This is how a verifier learns that the
    attestation key lives in the TPM the endorsement certificate was issued for.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    ek = parse_public(ek_public)
    _need(ek["type"] == TPM_ALG_RSA, "tpm_unsupported", "only RSA endorsement keys are supported")
    _need(ek.get("sym") == (TPM_ALG_AES, 128, TPM_ALG_CFB), "tpm_unsupported", "endorsement key symmetric scheme")
    _need(1 <= len(secret) <= HASH_SIZE[ek["name_alg"]], "tpm_malformed", "credential secret size")
    nalg = ek["name_alg"]
    halg = {TPM_ALG_SHA256: hashes.SHA256, TPM_ALG_SHA384: hashes.SHA384, TPM_ALG_SHA1: hashes.SHA1}[nalg]
    seed = os.urandom(HASH_SIZE[nalg]) if seed is None else bytes(seed)
    enc_secret = _public_key_object(ek).encrypt(
        seed, padding.OAEP(mgf=padding.MGF1(halg()), algorithm=halg(), label=b"IDENTITY\x00"))
    sym_key = kdfa(nalg, seed, b"STORAGE", bytes(ak_name), b"", 128)
    enc = Cipher(algorithms.AES(sym_key), modes.CFB(b"\x00" * 16)).encryptor()
    enc_identity = enc.update(tpm2b(secret)) + enc.finalize()
    hmac_key = kdfa(nalg, seed, b"INTEGRITY", b"", b"", HASH_SIZE[nalg] * 8)
    outer = _hmac.new(hmac_key, enc_identity + bytes(ak_name), HASH_BY_ALG[nalg]).digest()
    return tpm2b(outer) + enc_identity, enc_secret


# --------------------------------------------------------------------------- quote

def parse_attest(attest: bytes) -> dict[str, Any]:
    """Parse a TPMS_ATTEST of type quote."""
    r = Reader(attest, what="TPMS_ATTEST")
    magic, typ = r.u32(), r.u16()
    _need(magic == TPM_GENERATED_VALUE, "tpm_quote_not_tpm_generated", "magic is not TPM_GENERATED_VALUE")
    _need(typ == TPM_ST_ATTEST_QUOTE, "tpm_quote_wrong_type", f"attest type 0x{typ:04x} is not a quote")
    signer = r.tpm2b()
    extra = r.tpm2b()
    clock, reset_count, restart_count, safe = r.u64(), r.u32(), r.u32(), r.u8()
    firmware = r.u64()
    selection = parse_pcr_selection(r)
    pcr_digest = r.tpm2b()
    r.end()
    return {"qualified_signer": signer, "extra_data": extra, "clock": clock, "reset_count": reset_count,
            "restart_count": restart_count, "safe": bool(safe), "firmware": firmware, "selection": selection,
            "pcr_digest": pcr_digest}


def verify_quote_signature(ak_public: bytes, attest: bytes, signature: bytes) -> None:
    """Check the TPMT_SIGNATURE over the TPMS_ATTEST bytes with the attestation public key."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, padding
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

    ak = parse_public(ak_public)
    _need(ak["attrs"] & AK_REQUIRED_ATTRS == AK_REQUIRED_ATTRS and not (ak["attrs"] & AK_FORBIDDEN_ATTRS),
          "tpm_ak_attributes", "attestation key is not a restricted, fixed, TPM-generated signing key")
    r = Reader(signature, what="TPMT_SIGNATURE")
    sig_alg, hash_alg = r.u16(), r.u16()
    _need(hash_alg in (TPM_ALG_SHA256, TPM_ALG_SHA384), "tpm_unsupported", f"signature hash 0x{hash_alg:04x}")
    halg = hashes.SHA256() if hash_alg == TPM_ALG_SHA256 else hashes.SHA384()
    key = _public_key_object(ak)
    try:
        if sig_alg == TPM_ALG_ECDSA and ak["type"] == TPM_ALG_ECC:
            rr, ss = r.tpm2b(), r.tpm2b()
            r.end()
            key.verify(encode_dss_signature(int.from_bytes(rr, "big"), int.from_bytes(ss, "big")),
                       bytes(attest), ec.ECDSA(halg))
        elif sig_alg == TPM_ALG_RSASSA and ak["type"] == TPM_ALG_RSA:
            sig = r.tpm2b()
            r.end()
            key.verify(sig, bytes(attest), padding.PKCS1v15(), halg)
        else:
            raise TpmEvidenceError("tpm_unsupported", f"signature scheme 0x{sig_alg:04x}")
    except InvalidSignature:
        raise TpmEvidenceError("tpm_quote_signature", "the quote is not signed by the attestation key") from None


# --------------------------------------------------------------------------- event log

def parse_event_log(raw: bytes) -> list[dict[str, Any]]:
    """Parse a TCG PC Client crypto-agile event log (the kernel's ``binary_bios_measurements``).

    The first entry is a TCG_PCR_EVENT in the old SHA-1 layout whose data is the Spec ID event
    ("Spec ID Event03") naming the digest sizes; every later entry is a TCG_PCR_EVENT2. All integers are
    LITTLE-endian (unlike the TPM wire structures).
    """
    data = bytes(raw)
    _need(len(data) <= MAX_EVENT_LOG_BYTES, "tpm_eventlog_too_large", f"{len(data)} bytes")
    p = 0

    def take(n: int) -> bytes:
        nonlocal p
        _need(n >= 0 and p + n <= len(data), "tpm_eventlog_malformed", "truncated")
        out = data[p:p + n]
        p += n
        return out

    def u16() -> int:
        return struct.unpack("<H", take(2))[0]

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    pcr, etype = u32(), u32()
    take(20)
    hdr = take(u32())
    _need(pcr == 0 and etype == EV_NO_ACTION and hdr[:15] == b"Spec ID Event03", "tpm_eventlog_malformed",
          "the log does not start with the crypto-agile Spec ID event")
    try:
        n_algs = struct.unpack("<I", hdr[24:28])[0]
        sizes = {}
        for i in range(n_algs):
            a, s = struct.unpack("<HH", hdr[28 + 4 * i:32 + 4 * i])
            sizes[a] = s
    except struct.error:
        raise TpmEvidenceError("tpm_eventlog_malformed", "Spec ID event") from None
    events: list[dict[str, Any]] = []
    while p < len(data):
        _need(len(events) < MAX_EVENTS, "tpm_eventlog_too_large", "too many events")
        pcr, etype, count = u32(), u32(), u32()
        _need(count <= 8, "tpm_eventlog_malformed", "digest count")
        digests: dict[int, bytes] = {}
        for _ in range(count):
            alg = u16()
            _need(alg in sizes, "tpm_eventlog_malformed", f"digest algorithm 0x{alg:04x} not in the Spec ID event")
            digests[alg] = take(sizes[alg])
        body = take(u32())
        events.append({"pcr": pcr, "type": etype, "digests": digests, "data": body})
    return events


def build_event_log(events: Sequence[Mapping[str, Any]], *, algs: Sequence[int] = (TPM_ALG_SHA256,)) -> bytes:
    """Serialise events ({"pcr", "type", "digests": {alg: digest}, "data"}) in the crypto-agile layout.
    Used by the learner side where the platform gives measurements but no firmware log, and by tests."""
    hdr = (b"Spec ID Event03\x00" + struct.pack("<IBBBB", 0, 0, 2, 0, 2) + struct.pack("<I", len(algs))
           + b"".join(struct.pack("<HH", a, HASH_SIZE[a]) for a in algs) + b"\x00")
    out = struct.pack("<II", 0, EV_NO_ACTION) + b"\x00" * 20 + struct.pack("<I", len(hdr)) + hdr
    for ev in events:
        out += struct.pack("<III", int(ev["pcr"]), int(ev["type"]), len(ev["digests"]))
        for alg in sorted(ev["digests"]):
            out += struct.pack("<H", alg) + bytes(ev["digests"][alg])
        out += struct.pack("<I", len(ev["data"])) + bytes(ev["data"])
    return out


def replay_event_log(events: Sequence[Mapping[str, Any]], *, alg: int = TPM_ALG_SHA256) -> dict[int, bytes]:
    """Replay the log into PCR values for one bank: PCR := H(PCR || digest), from zeros. Returns every PCR
    the log touched (EV_NO_ACTION entries are not extended, as the specification says)."""
    name, size = HASH_BY_ALG[alg], HASH_SIZE[alg]
    pcrs: dict[int, bytes] = {}
    for ev in events:
        if int(ev["type"]) == EV_NO_ACTION:
            continue
        idx = int(ev["pcr"])
        _need(0 <= idx < MAX_PCR, "tpm_eventlog_malformed", f"pcr index {idx}")
        dig = ev["digests"].get(alg)
        _need(dig is not None and len(dig) == size, "tpm_eventlog_malformed",
              f"event for PCR {idx} has no {name} digest")
        pcrs[idx] = hashlib.new(name, pcrs.get(idx, b"\x00" * size) + dig).digest()
    return pcrs


def pcr_digest_of(pcr_values: Mapping[int, bytes], selected: Sequence[int], *, alg: int = TPM_ALG_SHA256) -> bytes:
    """The digest a quote carries: H(PCR[i0] || PCR[i1] || ...) over the selected PCRs in ascending order.
    A selected PCR the log never touched has its reset value (zeros for PCR 0 to 15)."""
    size = HASH_SIZE[alg]
    return hashlib.new(HASH_BY_ALG[alg], b"".join(
        bytes(pcr_values.get(int(i), b"\x00" * size)) for i in sorted(int(i) for i in selected))).digest()


def verify_quote(*, ak_public: bytes, attest: bytes, signature: bytes, expected_nonce: bytes,
                 event_log: bytes, required_pcrs: Sequence[int], alg: int = TPM_ALG_SHA256) -> dict[str, Any]:
    """Everything about a quote that needs no outside key: signature, nonce, and the event log replayed to
    the quoted PCR digest. Returns the parsed attest plus {"pcrs": replayed values, "events": parsed log}.

    The order matters for the NAMES of refusals: a quote whose signature fails is a forgery whatever its
    nonce says; a validly signed quote over another nonce is a replay.
    """
    verify_quote_signature(ak_public, attest, signature)
    info = parse_attest(attest)
    _need(info["qualified_signer"] is not None, "tpm_malformed", "qualified signer")
    _need(_hmac.compare_digest(info["extra_data"], bytes(expected_nonce)), "tpm_quote_nonce",
          "the quote was made over a different nonce than the one this verifier issued (a replayed quote)")
    sel = [s for s in info["selection"] if s[0] == alg]
    _need(len(sel) == 1 and len(info["selection"]) == 1, "tpm_quote_pcr_selection",
          "the quote must select exactly one bank")
    quoted = set(sel[0][1])
    missing = sorted(set(int(i) for i in required_pcrs) - quoted)
    _need(not missing, "tpm_quote_pcr_selection", f"the quote does not cover required PCRs {missing}")
    events = parse_event_log(event_log)
    pcrs = replay_event_log(events, alg=alg)
    _need(_hmac.compare_digest(pcr_digest_of(pcrs, sorted(quoted), alg=alg), info["pcr_digest"]),
          "tpm_eventlog_mismatch",
          "the event log does not replay to the PCR values the TPM quoted")
    info["pcrs"] = {i: pcrs.get(i, b"\x00" * HASH_SIZE[alg]) for i in sorted(quoted)}
    info["events"] = events
    return info


# --------------------------------------------------------------------------- golden measurements

TCG_KP_EK_CERTIFICATE = "2.23.133.8.1"
EV_EFI_VARIABLE_DRIVER_CONFIG = 0x80000001
EV_EFI_BOOT_SERVICES_APPLICATION = 0x80000003
EV_EFI_VARIABLE_AUTHORITY = 0x800000E0


def parse_uefi_variable(data: bytes) -> tuple[str, bytes]:
    """UEFI_VARIABLE_DATA of an EV_EFI_VARIABLE_* event: (variable name, variable data)."""
    d = bytes(data)
    _need(len(d) >= 32, "tpm_eventlog_malformed", "UEFI variable event")
    name_len, data_len = struct.unpack("<QQ", d[16:32])
    _need(32 + 2 * name_len + data_len == len(d) and name_len <= 1024, "tpm_eventlog_malformed", "UEFI variable event sizes")
    name = d[32:32 + 2 * name_len].decode("utf-16-le", errors="replace")
    return name, d[32 + 2 * name_len:]


# The two variable ids (EFI_GUID, as the firmware writes them) under which the Secure Boot state lives:
# EFI_GLOBAL_VARIABLE 8be4df61-93ca-11d2-aa0d-00e098032b8c (SecureBoot, SetupMode, AuditMode, DeployedMode,
# PK, KEK) and EFI_IMAGE_SECURITY_DATABASE d719b2cb-3d3a-4596-a3bc-dad00e67656f (db, dbx).
EFI_GLOBAL_VARIABLE_GUID = bytes.fromhex("61dfe48bca93d211aa0d00e098032b8c")
EFI_IMAGE_SECURITY_DATABASE_GUID = bytes.fromhex("cbb219d73a3d9645a3bcdad00e67656f")
_SECURITY_DATABASE_NAMES = ("db", "dbx", "dbt", "dbr")


def uefi_variable_guid(data: bytes) -> bytes:
    """The variable id (16 bytes) of a UEFI_VARIABLE_DATA event."""
    d = bytes(data)
    _need(len(d) >= 32, "tpm_eventlog_malformed", "UEFI variable event")
    return d[:16]


def build_uefi_variable(name: str, data: bytes, *, guid: bytes | None = None) -> bytes:
    """A UEFI_VARIABLE_DATA event; without ``guid`` under the id that variable has on a real machine."""
    if guid is None:
        guid = EFI_IMAGE_SECURITY_DATABASE_GUID if name in _SECURITY_DATABASE_NAMES else EFI_GLOBAL_VARIABLE_GUID
    enc = name.encode("utf-16-le")
    return bytes(guid) + struct.pack("<QQ", len(enc) // 2, len(data)) + enc + bytes(data)


def _hexset(values: Any) -> set[str]:
    if isinstance(values, str):
        values = [values]
    if isinstance(values, Mapping):
        values = list(values.values())
    return {str(v).lower() for v in (values or [])}


# What the firmware itself extends into PCR 4 besides boot applications (TCG PC Client Platform Firmware
# Profile: the EV_EFI_ACTION strings), by content.
PCR4_ACTION_STRINGS = (
    b"Calling EFI Application from Boot Option", b"Returning from EFI Application from Boot Option",
    b"Exit Boot Services Invocation", b"Exit Boot Services Failed",
    b"Exit Boot Services Returned with Success", b"Exit Boot Services Returned with Failure")
SEPARATOR_DATA = b"\x00\x00\x00\x00"


def check_golden(golden: Mapping[str, Any], *, pcrs: Mapping[int, bytes], events: Sequence[Mapping[str, Any]],
                 alg: int = TPM_ALG_SHA256) -> None:
    """Compare a verified quote (its replayed PCR values and the events behind them) with the golden
    measurements of a release (the sealed-image lane's ``mesh-spark-golden-v1``).

    THE EVENT TYPES IN A LOG ARE NOT MEASURED: only the digests are, so whoever presents the log chooses
    every label, and whoever has root in ANY operating system on the machine can extend further digests
    into PCRs 0 to 15 and append events for them. What they cannot do is remove what the firmware extended
    before their system ran. So nothing here is judged by its label and nothing unknown is skipped:

    - PCR 11 (the unified kernel image, whose command line carries the verity root hash, and the image's
      own extends), PCR 9 and PCR 12 when given, and any PCR under ``pcr_exact``: equal to a golden value.
    - PCR 4: EVERY digest extended is the separator (exactly once), one of the firmware's own action
      strings, or a golden boot application; at least one golden boot application. The boot of any other
      system leaves its own boot application there, whatever the log calls it.
    - PCR 7: every event hashes to its digest and is, by its content and position: a variable before the
      separator (``SecureBoot`` defined exactly once, as 1), the separator (exactly once), or after it an
      authority, each a golden certificate; at least one. A ``SecureBoot = 1`` event appended from a running
      system lands after the separator and is refused as an authority that is not golden; another system's
      authority stays in the log and is refused the same way.
    - The firmware's own PCRs (0 to 3, 5, 6) are only required to replay from the log: they differ per
      firmware version and pin nothing here (so a machine whose FIRMWARE lies is not caught here).
    """
    size = HASH_SIZE[alg]
    name = HASH_BY_ALG[alg]
    H = lambda b: hashlib.new(name, bytes(b)).digest()
    sep = H(SEPARATOR_DATA)

    def digest_of(ev: Mapping[str, Any]) -> bytes:
        return bytes(ev["digests"].get(alg, b""))

    def pinned(idx: int, allowed: set[str], what: str) -> None:
        # a PCR the quote does not cover has NO known value (it was once read as all zeros: a dirty PCR
        # that was simply left out of the quote then matched a golden value of zero)
        _need(idx in pcrs, "tpm_quote_pcr_selection",
              f"the golden measurements pin PCR {idx} and the quote does not cover it (seal it in attestation.tpm.pcrs)")
        got = bytes(pcrs[idx]).hex()
        _need(got in allowed, "tpm_measurement_mismatch", f"PCR {idx} is {got[:16]}..., not {what}")

    for idx in (4, 7, 11):
        # the event grammar below says nothing about a PCR the TPM did not sign: its events are then
        # whatever the presenter wrote
        _need(idx in pcrs, "tpm_quote_pcr_selection", f"the quote does not cover PCR {idx}")
    allowed11 = _hexset(golden.get("pcr11"))
    _need(bool(allowed11), "tpm_golden_malformed", "golden measurements pin no PCR 11 value")
    pinned(11, allowed11, "a golden value of this release (another image, or a changed one)")
    for key, idx in (("pcr9", 9), ("pcr12", 12)):
        if golden.get(key) is not None:
            pinned(idx, _hexset(golden[key]), "golden")
    exact = golden.get("pcr_exact") or {}
    _need(isinstance(exact, Mapping), "tpm_golden_malformed", "pcr_exact")
    for idx, value in exact.items():
        _need(str(idx).isdigit() and 0 <= int(idx) < MAX_PCR, "tpm_golden_malformed", "pcr_exact index")
        pinned(int(idx), _hexset(value), "the value the golden measurements pin")

    allowed4 = _hexset(golden.get("pcr4_allowed"))
    allowed_auth = _hexset(golden.get("secure_boot_authorities"))
    _need(bool(allowed4) and bool(allowed_auth), "tpm_golden_malformed",
          "golden measurements must list the boot applications (pcr4_allowed) and the Secure Boot authorities")

    actions = {H(a) for a in PCR4_ACTION_STRINGS}
    ended = {H(a) for a in PCR4_ACTION_STRINGS if a.startswith(b"Exit Boot Services Returned")}
    separators4 = apps = 0
    seen_apps: set[bytes] = set()
    boot_services_over = False
    for ev in events:
        if int(ev["pcr"]) != 4 or int(ev["type"]) == EV_NO_ACTION:
            continue
        dig = digest_of(ev)
        # the firmware extends nothing into PCR 4 once boot services have ended: what follows was extended
        # by a running system
        _need(not boot_services_over, "tpm_eventlog_grammar", "PCR 4 was extended after the end of boot services")
        if dig == sep:
            separators4 += 1
        elif dig in actions:
            boot_services_over = dig in ended
        else:
            _need(dig.hex() in allowed4, "tpm_measurement_mismatch",
                  f"{dig.hex()[:16]}... was measured into PCR 4 and is not a golden boot application")
            # the firmware measures the separator before it starts the first boot application, and each
            # application of one boot once
            _need(separators4 == 1, "tpm_eventlog_grammar", "a boot application was measured into PCR 4 before the separator")
            _need(dig not in seen_apps, "tpm_eventlog_grammar", "a golden boot application was measured into PCR 4 twice")
            seen_apps.add(dig)
            apps += 1
    _need(separators4 == 1, "tpm_eventlog_grammar", f"PCR 4 holds {separators4} separators, not exactly one")
    _need(apps >= 1, "tpm_measurement_mismatch", "no golden boot application was measured into PCR 4")

    separators7 = secure_boot_defs = authorities = 0
    seen_auth: set[str] = set()
    secure_boot_on = False
    for ev in events:
        if int(ev["pcr"]) != 7 or int(ev["type"]) == EV_NO_ACTION:
            continue
        _need(H(ev["data"]) == digest_of(ev), "tpm_eventlog_mismatch", "a PCR 7 event does not hash to its digest")
        if bytes(ev["data"]) == SEPARATOR_DATA:
            separators7 += 1
            continue
        var, val = parse_uefi_variable(ev["data"])
        guid = uefi_variable_guid(ev["data"])
        if separators7 == 0:
            # only the firmware's own variables say anything: a variable of the same NAME under another id
            # is anybody's
            if guid != EFI_GLOBAL_VARIABLE_GUID:
                continue
            if var == "SecureBoot":
                secure_boot_defs += 1
                _need(secure_boot_defs == 1, "tpm_secure_boot_off", "the event log defines SecureBoot more than once")
                secure_boot_on = val == b"\x01"
            elif var in ("AuditMode", "SetupMode"):
                # in either mode the firmware does not enforce signatures, whatever SecureBoot says
                _need(val != b"\x01", "tpm_secure_boot_off", f"the firmware booted with {var} on")
        else:
            cert = hashlib.sha256(val[16:]).hexdigest() if len(val) > 16 else ""
            _need(guid == EFI_IMAGE_SECURITY_DATABASE_GUID and var == "db" and cert in allowed_auth,
                  "tpm_secure_boot_authority",
                  f"PCR 7 holds, after the separator, {var!r} ({cert[:16] or 'not a certificate'}...): "
                  "not a golden Secure Boot authority of the signature database")
            # the firmware measures an authority the first time it uses it in a boot, once
            _need(cert not in seen_auth, "tpm_eventlog_grammar", "a Secure Boot authority was measured into PCR 7 twice")
            seen_auth.add(cert)
            authorities += 1
    _need(separators7 == 1, "tpm_eventlog_grammar", f"PCR 7 holds {separators7} separators, not exactly one")
    _need(secure_boot_on, "tpm_secure_boot_off", "the event log does not show Secure Boot enabled before the separator")
    _need(authorities >= 1, "tpm_secure_boot_authority", "no Secure Boot authority was measured: nothing shows who authorised the boot application")


FIRMWARE_PCRS = (0, 1, 2, 3)


def check_firmware(rows: Sequence[Sequence[bytes]], *, pcrs: Mapping[int, bytes]) -> None:
    """The sealed firmware rows (``attestation.tpm.firmware_pcrs``): the quoted PCRs 0 to 3 must equal one
    row whole (a row: the four values in PCR order). A row is what ONE firmware build of ONE machine model measures into those PCRs (code, its
    configuration, option ROMs and their configuration), captured by the owner from machines the owner
    trusts. Without rows nothing pins the firmware: a board whose firmware lies about what it booted, with
    a real TPM under a pinned vendor root, then passes every check above."""
    for idx in FIRMWARE_PCRS:
        _need(idx in pcrs, "tpm_quote_pcr_selection", f"firmware rows are sealed and the quote does not cover PCR {idx}")
    got = tuple(bytes(pcrs[i]) for i in FIRMWARE_PCRS)
    _need(any(tuple(bytes(v) for v in row) == got for row in rows), "tpm_firmware_mismatch",
          f"the firmware PCRs 0 to 3 ({got[0].hex()[:16]}..., ...) are in no sealed firmware row: not a known machine and firmware")
