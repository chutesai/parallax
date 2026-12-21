"""Verification of the Mac package's platform evidence (format ``mesh-mac-platform-v1``).

The attestation envelope (``ops/release/attest/ENVELOPE.md``) carries, for a Mac, a blob of format
``mesh-mac-evidence-v1``: a Secure Enclave key's signature over the envelope's qualifying data, the code
identity, and ``platform_attestation``. This module verifies that last object and is the function to assign
to ``MacBackend.PLATFORM_ATTESTATION_VERIFIER`` (``platform_attestation_verifier`` below).

What is checked, in order (each refusal has a code):
  1. the outer signature and the measurement body's signature, both by the Secure Enclave device key;
  2. the measurement body: canonical JSON, the same qualifying value, fresh;
  3. the code identity against the release's signed identity file: bundle identifier, Team ID, the guard's
     code directory hash as the operating system reported it for the running process, the payload seal,
     the bundle version; the dynamic code-signing status (valid, hardened runtime, no debugging right);
  4. the bundle and payload checks the guard made at start; the learner process as the guard measured it
     from outside (kernel-reported code directory hash, executable mappings, no anonymous executable memory);
  5. the platform status (System Integrity Protection, debugger, virtual machine) against the policy;
  6. the continuity counters; the second witness's signed statement about the guard;
  7. Apple's App Attest attestation of a second key (certificate chain to Apple's pinned root, the nonce,
     the key identifier, the application identity, the key policy that needs System Integrity Protection
     and Full Security, the launch validation category, the bundle version) and that key's assertion over
     this envelope and this measurement body.

Only step 7 comes from outside the volunteer's machine. Everything in steps 3 to 6 is what programs on
that machine report: it is evidence, not proof. See TRUST_MACPKG.md.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import struct
import time
from typing import Any, Mapping

FORMAT_EVIDENCE = "mesh-mac-evidence-v1"
FORMAT_PLATFORM = "mesh-mac-platform-v1"
DOMAIN_OUTER = b"mesh.attestation.mac.v1\0"
DOMAIN_BODY = b"mesh.attestation.mac.platform.v1\0"
DOMAIN_WITNESS = b"mesh.attestation.mac.witness.v1\0"
DOMAIN_ATTEST_KEY = b"mesh.attestation.mac.attestkey.v1\0"
DOMAIN_ASSERTION = b"mesh.attestation.mac.appattest.v1\0"

CLASS_APP_ATTEST = "app-attest-developer-id"
CLASS_APP_ATTEST_ADHOC = "app-attest-adhoc-test"
CLASS_SELF_REPORT = "enclave-self-report"

# Dynamic code-signing status bits (the kernel's cs_blobs.h).
CS_VALID = 0x1
CS_GET_TASK_ALLOW = 0x4
CS_FORCED_LV = 0x10
CS_HARD = 0x100
CS_KILL = 0x200
CS_REQUIRE_LV = 0x2000
CS_RUNTIME = 0x10000
CS_DEBUGGED = 0x10000000

# Apple, "Validating apps that connect to your server": on macOS the leaf certificate's extension
# 1.2.840.113635.100.8.6 must hold exactly this value: "the access policy for the attested key on macOS
# corresponding with both SIP and full security mode enabled".
APPLE_MAC_KEY_POLICY_B64 = "MEAMAjExMDowCQwCb2uhAwEB/zAJDAJvYaEDAQH/MAsMBG9kZWyhAwEB/zAVDARvc2duoAYMBHJzZWMwBaYDAgEB"
OID_NONCE = "1.2.840.113635.100.8.2"
OID_KEY_POLICY = "1.2.840.113635.100.8.6"
VALIDATION_CATEGORY_DEVELOPER_ID = 6
AAGUID_PRODUCTION = b"appattest" + b"\0" * 7

# Apple App Attestation Root CA (https://www.apple.com/certificateauthority/private/), valid to 2045-03-15.
APPLE_APP_ATTEST_ROOT_SHA256 = "1cb9823ba28ba6ad2d33a006941de2ae4f513ef1d4e831b9f7e0fa7b6242c932"
APPLE_APP_ATTEST_ROOT_PEM = b"""-----BEGIN CERTIFICATE-----
MIICITCCAaegAwIBAgIQC/O+DvHN0uD7jG5yH2IXmDAKBggqhkjOPQQDAzBSMSYw
JAYDVQQDDB1BcHBsZSBBcHAgQXR0ZXN0YXRpb24gUm9vdCBDQTETMBEGA1UECgwK
QXBwbGUgSW5jLjETMBEGA1UECAwKQ2FsaWZvcm5pYTAeFw0yMDAzMTgxODMyNTNa
Fw00NTAzMTUwMDAwMDBaMFIxJjAkBgNVBAMMHUFwcGxlIEFwcCBBdHRlc3RhdGlv
biBSb290IENBMRMwEQYDVQQKDApBcHBsZSBJbmMuMRMwEQYDVQQIDApDYWxpZm9y
bmlhMHYwEAYHKoZIzj0CAQYFK4EEACIDYgAERTHhmLW07ATaFQIEVwTtT4dyctdh
NbJhFs/Ii2FdCgAHGbpphY3+d8qjuDngIN3WVhQUBHAoMeQ/cLiP1sOUtgjqK9au
Yen1mMEvRq9Sk3Jm5X8U62H+xTD3FE9TgS41o0IwQDAPBgNVHRMBAf8EBTADAQH/
MB0GA1UdDgQWBBSskRBTM72+aEH/pwyp5frq5eWKoTAOBgNVHQ8BAf8EBAMCAQYw
CgYIKoZIzj0EAwMDaAAwZQIwQgFGnByvsiVbpTKwSga0kP0e8EeDS4+sQmTvb7vn
53O5+FRXgeLhpJ06ysC5PrOyAjEAp5U4xDgEgllF7En3VcE3iexZZtKeYnpqtijV
oyFraWVIyd/dganmrduC1bmTBGwD
-----END CERTIFICATE-----
"""

DEFAULT_POLICY: dict[str, Any] = {
    "team_id": "",                          # the sealed Team ID; "" only together with allow_adhoc_test
    "require_platform_attestation": True,   # refuse evidence without Apple's attestation of the key
    "allow_adhoc_test": False,              # accept an ad hoc signed build (tests on a development Mac only)
    "require_sip": True,
    "refuse_debugger": True,
    "refuse_vm": True,
    "require_learner_running": True,
    "require_attested_bundle_version": True,  # False: accept Apple's attestation when it carries no bundle version at all
                                              # (a version that IS carried must still be this release's)
    "max_evidence_age_s": 600,
    "attestation_grace_s": 30 * 86400,      # how long after Apple's leaf certificate expires a RENEWAL may still carry it
}


DOMAIN_RENEWAL_STATE = b"mesh.attestation.mac.renewalstate.v1\0"
UNPINNED = object()   # for tests that are about something else: a renewal checked without admission state


class MacEvidenceRefused(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _refuse(code: str, message: str):
    raise MacEvidenceRefused(code, message)


def _b64(value: Any, what: str) -> bytes:
    try:
        if not isinstance(value, str):
            raise ValueError
        return base64.b64decode(value, validate=True)
    except Exception:
        _refuse("mac_malformed", f"{what} is not base64")


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _cbor(b: bytes, i: int = 0, depth: int = 0):
    """A minimal CBOR reader (definite lengths; the types App Attest uses)."""
    if depth > 8 or i >= len(b):
        raise ValueError("cbor")
    ib = b[i]
    major, info = ib >> 5, ib & 31
    i += 1
    if info < 24:
        n = info
    elif info == 24:
        n = b[i]
        i += 1
    elif info == 25:
        n = struct.unpack(">H", b[i:i + 2])[0]
        i += 2
    elif info == 26:
        n = struct.unpack(">I", b[i:i + 4])[0]
        i += 4
    elif info == 27:
        n = struct.unpack(">Q", b[i:i + 8])[0]
        i += 8
    else:
        raise ValueError("cbor length")
    if major == 0:
        return n, i
    if major == 1:
        return -1 - n, i
    if major in (2, 3):
        if i + n > len(b):
            raise ValueError("cbor truncated")
        raw = bytes(b[i:i + n])
        return (raw if major == 2 else raw.decode("utf-8")), i + n
    if major == 4:
        out = []
        for _ in range(n):
            v, i = _cbor(b, i, depth + 1)
            out.append(v)
        return out, i
    if major == 5:
        d = {}
        for _ in range(n):
            k, i = _cbor(b, i, depth + 1)
            v, i = _cbor(b, i, depth + 1)
            d[k] = v
        return d, i
    raise ValueError("cbor type")


def _der_tlv(b: bytes, i: int = 0):
    tag = b[i]
    i += 1
    if tag & 0x1f == 0x1f:
        raise ValueError("der tag")
    n = b[i]
    i += 1
    if n & 0x80:
        k = n & 0x7f
        if k == 0 or k > 4:
            raise ValueError("der length")
        n = int.from_bytes(b[i:i + k], "big")
        i += k
    if i + n > len(b):
        raise ValueError("der truncated")
    return tag, bytes(b[i:i + n]), i + n


def _single_octet_string(ext_value: bytes) -> bytes:
    """SEQUENCE { [n] EXPLICIT { OCTET STRING } } -> the octet string (Apple's 8.2 and 8.6 extensions)."""
    tag, seq, end = _der_tlv(ext_value)
    if tag != 0x30 or end != len(ext_value):
        raise ValueError("not a sequence")
    tag, inner, end = _der_tlv(seq)
    if tag & 0xe0 != 0xa0 or end != len(seq):
        raise ValueError("not a tagged member")
    tag, octets, end = _der_tlv(inner)
    if tag != 0x04 or end != len(inner):
        raise ValueError("not an octet string")
    return octets


def _ec_verify(pub_x963: bytes, sig_der: bytes, message: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    try:
        key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), pub_x963)
        key.verify(sig_der, message, ec.ECDSA(hashes.SHA256()))
        return True
    except (InvalidSignature, ValueError):
        return False


def _parse_auth_data(ad: bytes, attested: bool) -> dict[str, Any]:
    if len(ad) < 37:
        raise ValueError("authenticator data too short")
    out: dict[str, Any] = {"rp_id_hash": ad[:32], "flags": ad[32], "counter": struct.unpack(">I", ad[33:37])[0],
                           "extensions": {}}
    i = 37
    if attested:
        out["aaguid"] = ad[37:53]
        n = struct.unpack(">H", ad[53:55])[0]
        out["credential_id"] = ad[55:55 + n]
        _, i = _cbor(ad, 55 + n)   # the COSE key; the certificate's key is the one used
    if i < len(ad):
        ext, i = _cbor(ad, i)
        if isinstance(ext, dict):
            out["extensions"] = ext
    return out


def _category(ext: Mapping[Any, Any], *names: str):
    for n in names:
        v = ext.get(n)
        if isinstance(v, bytes) and len(v) == 4:
            return struct.unpack("<I", v)[0]
        if isinstance(v, int):
            return v
    return None


def _text(ext: Mapping[Any, Any], *names: str):
    for n in names:
        v = ext.get(n)
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        if isinstance(v, str):
            return v
    return None


def verify_app_attest(app_attest: Mapping[str, Any], *, device_pub: bytes, qualifying: bytes, body: bytes,
                      identity: Mapping[str, Any], policy: Mapping[str, Any], renewal: bool, now: float,
                      root_pem: bytes = APPLE_APP_ATTEST_ROOT_PEM, prior: Any = None) -> dict[str, Any]:
    """Apple's attestation of the App Attest key, then that key's assertion over this evidence."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key_id = _b64(app_attest.get("key_id"), "app_attest.key_id")
    attestation = _b64(app_attest.get("attestation"), "app_attest.attestation")
    assertion = _b64(app_attest.get("assertion"), "app_attest.assertion")
    attest_nonce_hex = str(app_attest.get("attest_nonce", ""))
    try:
        attest_nonce = bytes.fromhex(attest_nonce_hex)
        att, end = _cbor(attestation)
        if end != len(attestation) or att.get("fmt") != "apple-appattest":
            raise ValueError("format")
        x5c = att["attStmt"]["x5c"]
        auth = att["authData"]
        leaf = x509.load_der_x509_certificate(x5c[0])
        inter = x509.load_der_x509_certificate(x5c[1])
        parsed = _parse_auth_data(auth, attested=True)
    except MacEvidenceRefused:
        raise
    except Exception as e:
        _refuse("mac_app_attest_malformed", f"attestation object: {e}")
    root = x509.load_pem_x509_certificate(root_pem)
    if hashlib.sha256(root.public_bytes(serialization.Encoding.DER)).hexdigest() != APPLE_APP_ATTEST_ROOT_SHA256 \
            and root_pem is APPLE_APP_ATTEST_ROOT_PEM:
        _refuse("mac_app_attest_root", "the pinned Apple root certificate is not the expected one")
    # 1. the chain: leaf <- intermediate <- pinned root, each a certificate authority where it must be.
    try:
        inter.verify_directly_issued_by(root)
        leaf.verify_directly_issued_by(inter)
        if not inter.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
            raise ValueError("intermediate is not a certificate authority")
    except Exception as e:
        _refuse("mac_app_attest_chain", f"the attestation does not chain to Apple's App Attest root: {e}")
    when = datetime.datetime.fromtimestamp(now, datetime.timezone.utc)
    grace = datetime.timedelta(seconds=float(policy["attestation_grace_s"]) if renewal else 0)
    skew = datetime.timedelta(seconds=300)
    from mesh.runtime.backbone.tls import _validity_window_utc  # also on the certificate library before 42

    for cert, extra in ((inter, datetime.timedelta(0)), (leaf, grace)):
        not_before, not_after = _validity_window_utc(cert)
        if when + skew < not_before or when > not_after + extra:
            _refuse("mac_app_attest_expired", "the attestation certificate is not valid at this time")
    # 2-4. the nonce in the leaf certificate binds Apple's statement to the device key (and, at an
    #      admission, to this envelope's qualifying data).
    client_data_hash = hashlib.sha256(DOMAIN_ATTEST_KEY + device_pub + attest_nonce).digest()
    expect_nonce = hashlib.sha256(auth + client_data_hash).digest()
    ext = {e.oid.dotted_string: e.value.value for e in leaf.extensions if hasattr(e.value, "value")}
    try:
        got_nonce = _single_octet_string(ext[OID_NONCE])
    except Exception:
        _refuse("mac_app_attest_malformed", "the leaf certificate carries no nonce")
    if got_nonce != expect_nonce:
        _refuse("mac_app_attest_nonce", "Apple's attestation is not bound to this device key and nonce")
    if not renewal and attest_nonce != qualifying:
        _refuse("mac_app_attest_stale", "an admission must carry an attestation made for this envelope")
    # macOS: the key's access policy (System Integrity Protection and Full Security).
    try:
        key_policy = _single_octet_string(ext[OID_KEY_POLICY])
    except Exception:
        _refuse("mac_app_attest_key_policy", "the leaf certificate carries no key access policy (not a Mac attestation?)")
    if key_policy != base64.b64decode(APPLE_MAC_KEY_POLICY_B64):
        _refuse("mac_app_attest_key_policy", "the attested key's policy is not the one that needs System Integrity Protection and Full Security")
    # 5, 9. the key identifier.
    leaf_pub = leaf.public_key()
    if not isinstance(leaf_pub, ec.EllipticCurvePublicKey):
        _refuse("mac_app_attest_malformed", "attested key type")
    leaf_point = leaf_pub.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    if hashlib.sha256(leaf_point).digest() != key_id or parsed.get("credential_id") != key_id:
        _refuse("mac_app_attest_key_id", "the key identifier is not that of the attested key")
    # 6. the application.
    rp_id = str(identity.get("app_attest_rp_id", ""))
    if not rp_id or parsed["rp_id_hash"] != hashlib.sha256(rp_id.encode()).digest():
        _refuse("mac_app_attest_app_id", "Apple attested another application than this release's")
    # 7, 8.
    if parsed["counter"] != 0:
        _refuse("mac_app_attest_counter", "attestation counter is not zero")
    if parsed.get("aaguid") != AAGUID_PRODUCTION:
        _refuse("mac_app_attest_environment", "not a production App Attest key")
    # 10, 11. launch validation category and bundle version.
    category = _category(parsed["extensions"], "apple_validation_category_01")
    version = _text(parsed["extensions"], "apple_bundle_version_01")
    adhoc = identity.get("signing_class") != "developer-id"
    if not adhoc and category != VALIDATION_CATEGORY_DEVELOPER_ID:
        _refuse("mac_app_attest_category", f"launch validation category {category} is not Developer ID (6)")
    if version is not None and version != identity.get("bundle_version"):
        _refuse("mac_app_attest_version", "Apple attested another bundle version than this release's")
    if version is None and not adhoc and policy.get("require_attested_bundle_version", True):
        _refuse("mac_app_attest_version", "the attestation carries no bundle version")
    # The assertion: the attested key signs this envelope and this measurement body now.
    try:
        asr, end = _cbor(assertion)
        sig = asr["signature"]
        asr_auth = asr["authenticatorData"]
        asr_parsed = _parse_auth_data(asr_auth, attested=False)
    except Exception as e:
        _refuse("mac_app_attest_malformed", f"assertion object: {e}")
    asr_cdh = hashlib.sha256(DOMAIN_ASSERTION + qualifying + hashlib.sha256(body).digest()).digest()
    # Apple: nonce = SHA256(authenticatorData || clientDataHash); the signature is ECDSA-SHA256 over that nonce.
    if not _ec_verify(leaf_point, sig, hashlib.sha256(asr_auth + asr_cdh).digest()):
        _refuse("mac_app_attest_assertion", "the attested key did not sign this evidence")
    if asr_parsed["rp_id_hash"] != parsed["rp_id_hash"]:
        _refuse("mac_app_attest_app_id", "the assertion names another application")
    if asr_parsed["counter"] < 1:
        _refuse("mac_app_attest_counter", "assertion counter did not advance")
    # A renewal continues ONE admission: the same attested key, the same attestation (its nonce is the
    # admission's), and an assertion counter above the last one accepted.
    if renewal and prior is not UNPINNED:
        if not isinstance(prior, Mapping) or not prior.get("app_attest_key_id"):
            _refuse("mac_renewal_state", "a renewal cannot be checked without the attested key the admission was made with")
        if str(prior["app_attest_key_id"]).lower() != key_id.hex():
            _refuse("mac_app_attest_key_changed", "the renewal is asserted by another attested key than the admission")
        if prior.get("attest_nonce") is not None and str(prior["attest_nonce"]).lower() != attest_nonce_hex.lower():
            _refuse("mac_app_attest_stale", "the renewal carries another attestation than the admission's")
        if asr_parsed["counter"] <= int(prior.get("assertion_counter", 0)):
            _refuse("mac_app_attest_counter", "the assertion counter is not above the last accepted one")
    asr_category = _category(asr_parsed["extensions"], "apple_validation_category_01", "validationCategory")
    if asr_category is not None and asr_category != category:
        _refuse("mac_app_attest_category", "launch validation category changed between attestation and assertion")
    return {
        "key_id": key_id.hex(),
        "validation_category": category,
        "bundle_version": version,
        "assertion_counter": asr_parsed["counter"],
        "attest_nonce": attest_nonce_hex.lower(),
        "leaf_not_after": int(_validity_window_utc(leaf)[1].timestamp()),
    }


def verify(doc: Mapping[str, Any], qualifying: bytes, *, identity: Mapping[str, Any],
           policy: Mapping[str, Any] | None = None, renewal: bool = False, now: float | None = None,
           root_pem: bytes = APPLE_APP_ATTEST_ROOT_PEM, prior: Any = None) -> dict[str, Any]:
    """Verify one ``mesh-mac-evidence-v1`` document. Returns facts about it or raises MacEvidenceRefused.

    ``prior`` is the ``renewal_state`` this function returned for the admission or for the last accepted
    renewal of the same session: ``{"app_attest_key_id", "attest_nonce", "assertion_counter"}``. A renewal
    that carries Apple's attestation is refused without it. The caller keeps it (the key identifier and
    nonce belong in the signed admission record; the counter with whoever checks renewals)."""
    pol = dict(DEFAULT_POLICY)
    pol.update({k: v for k, v in (policy or {}).items() if k in DEFAULT_POLICY})
    now = time.time() if now is None else float(now)
    if doc.get("format") != FORMAT_EVIDENCE:
        _refuse("mac_malformed", "not " + FORMAT_EVIDENCE)
    if len(qualifying) != 32 or str(doc.get("nonce", "")).lower() != qualifying.hex():
        _refuse("mac_nonce", "the evidence is for another qualifying value")
    pub = _b64((doc.get("se_key") or {}).get("public_x963"), "se_key.public_x963")
    if len(pub) != 65 or pub[0] != 4:
        _refuse("mac_malformed", "se_key.public_x963 is not an uncompressed P-256 point")
    if not _ec_verify(pub, _b64(doc.get("signature"), "signature"), DOMAIN_OUTER + qualifying):
        _refuse("mac_signature", "the enclave key did not sign this envelope")
    pa = doc.get("platform_attestation")
    if not isinstance(pa, dict) or pa.get("format") != FORMAT_PLATFORM:
        _refuse("mac_malformed", "platform_attestation is not " + FORMAT_PLATFORM)
    body_bytes = _b64(pa.get("body_b64"), "body_b64")
    if not _ec_verify(pub, _b64(pa.get("body_sig"), "body_sig"), DOMAIN_BODY + body_bytes):
        _refuse("mac_body_signature", "the enclave key did not sign these measurements")
    try:
        body = json.loads(body_bytes)
        if not isinstance(body, dict) or _canonical(body) != body_bytes:
            raise ValueError("not canonical")
    except ValueError:
        _refuse("mac_malformed", "the measurement body is not canonical JSON")

    def need(cond: bool, code: str, message: str) -> None:
        if not cond:
            _refuse(code, message)

    def section(name: str) -> dict:
        v = body.get(name)
        need(isinstance(v, dict), "mac_malformed", f"measurement section {name} missing")
        return v

    need(body.get("schema") == "mesh-mac-measurements-v1", "mac_malformed", "measurement schema")
    need(body.get("nonce") == qualifying.hex(), "mac_nonce", "the measurements are for another qualifying value")
    need(body.get("device_pub_x963") == pub.hex(), "mac_malformed", "the measurements name another device key")
    if identity.get("device_key_keychain_group"):
        need(body.get("device_key_kind") == "secure-enclave-keychain-group", "mac_device_key",
             "this release keeps the device key in the Team's keychain access group; the evidence was made with another kind of key")
    need(bool(body.get("renew")) == bool(renewal), "mac_renewal_flag", "admission evidence used as renewal or the reverse")
    age = now - float(body.get("time_unix", 0))
    need(-300 <= age <= float(pol["max_evidence_age_s"]), "mac_stale", f"the measurements are {int(age)} s old")

    # The release's signed identity.
    adhoc = identity.get("signing_class") != "developer-id"
    if adhoc:
        need(bool(pol["allow_adhoc_test"]), "mac_adhoc_identity", "this release is ad hoc signed: a test class the policy does not allow")
    else:
        need(bool(identity.get("team_id")) and identity.get("team_id") == pol["team_id"], "mac_team_id",
             "the release is not signed by the sealed team")
    app, guard, bundle = section("app"), section("guard"), section("bundle")
    learner, platform, cont = section("learner"), section("platform"), section("continuity")
    code = doc.get("code") or {}
    for field, got in (("bundle_id", app.get("identifier")), ("bundle_id", guard.get("identifier")),
                       ("bundle_id", code.get("bundle_id")), ("team_id", app.get("team_id")),
                       ("team_id", guard.get("team")), ("team_id", code.get("team_id")),
                       ("seal_sha256", app.get("seal_sha256")), ("bundle_version", app.get("bundle_version")),
                       ("payload_manifest_digest", app.get("payload_manifest_digest")),
                       ("guard_cdhash", guard.get("cdhash")), ("guard_cdhash", code.get("cdhash"))):
        need(got == identity.get(field), "mac_code_identity", f"{field} is not this release's")
    status = int(guard.get("cs_status", 0))
    need(bool(guard.get("valid")) and status & CS_VALID and status & CS_RUNTIME and status & CS_KILL, "mac_guard_signature",
         "the running guard is not a valid hardened-runtime process")
    need(not status & CS_GET_TASK_ALLOW, "mac_guard_signature", "the guard may be debugged (get-task-allow)")
    need(int(guard.get("unknown_images", 1)) == 0, "mac_guard_images", "an unknown image is loaded in the guard")
    need(bool(bundle.get("static_strict_valid")) and bool(bundle.get("seal_digest_ok")) and bool(bundle.get("seal_ok")),
         "mac_bundle", "the bundle or its payload did not pass the startup verification")

    # The learner as the guard measured it.
    payload_cdhashes = {str(h).lower() for h in identity.get("payload_cdhashes", [])}
    if learner.get("running"):
        lst = int(learner.get("cs_status", 0))
        need(bool(learner.get("valid")) and lst & CS_VALID and lst & CS_RUNTIME, "mac_learner_signature",
             "the learner is not a valid hardened-runtime process")
        need(not lst & CS_GET_TASK_ALLOW, "mac_learner_signature", "the learner may be debugged (get-task-allow)")
        need(str(learner.get("cdhash", "")).lower() in payload_cdhashes and bool(learner.get("cdhash_in_seal")),
             "mac_learner_identity", "the learner's executable is not one of this release")
        if identity.get("library_validation"):
            need(bool(lst & (CS_FORCED_LV | CS_REQUIRE_LV)), "mac_learner_library_validation",
                 "library validation is not enforced on the learner")
        need(bool(learner.get("mappings_read")) and int(learner.get("unknown_images", 1)) == 0, "mac_learner_images",
             "the learner has an executable mapping that is not of this release or of the system")
        need(int(learner.get("anon_exec_regions", 1)) == 0, "mac_learner_images", "the learner has anonymous executable memory")
        for img in learner.get("images", []):
            if img.get("class") == "bundle":
                need(str(img.get("cdhash", "")).lower() in payload_cdhashes, "mac_learner_images", "a mapped file of the bundle is not of this release")
            else:
                need(img.get("class") == "platform", "mac_learner_images", "an image of an unknown class")
        for kid in learner.get("descendants", []):
            kst = int(kid.get("cs_status", 0))
            if kid.get("class") == "platform":      # a program of the operating system that the release names
                need(bool(kid.get("valid")) and kst & CS_VALID and str(kid.get("path", "")) in set(identity.get("allowed_system_programs", [])),
                     "mac_learner_identity", "the learner started a system program this release does not name")
            else:
                need(bool(kid.get("valid")) and kst & CS_VALID and kst & CS_RUNTIME and str(kid.get("cdhash", "")).lower() in payload_cdhashes,
                     "mac_learner_identity", "a process the learner started is not a program of this release")
            need(int(kid.get("unknown_images", 1)) == 0 and int(kid.get("anon_exec_regions", 1)) == 0, "mac_learner_images",
                 "a process the learner started has executable memory that is not of this release or of the system")
            if pol["refuse_debugger"]:
                need(not kid.get("traced") and not kst & CS_DEBUGGED, "mac_debugger", "a debugger is or was attached to a process of the learner")
    else:
        need(not pol["require_learner_running"], "mac_learner_not_running", "the evidence was not made by the guard of a running learner")

    # Platform status as reported.
    if pol["require_sip"]:
        need(bool(platform.get("sip_enabled")), "mac_sip", "System Integrity Protection is not fully enabled")
    if pol["refuse_debugger"]:
        need(not platform.get("guard_traced") and not learner.get("traced") and not status & CS_DEBUGGED
             and not int(learner.get("cs_status", 0)) & CS_DEBUGGED, "mac_debugger", "a debugger is or was attached")
    if pol["refuse_vm"]:
        need(not platform.get("vmm_present"), "mac_vm", "the system reports that it runs in a virtual machine")
    need(bool(platform.get("secure_enclave")), "mac_malformed", "no Secure Enclave reported")

    # Continuity: every periodic check since the guard started has passed, and the last one is recent.
    need(int(cont.get("checks_ok", -1)) == int(cont.get("epoch", -2)), "mac_continuity", "a periodic integrity check failed")
    if renewal and learner.get("running"):
        window = 3 * int(identity.get("recheck_interval_s", 300)) + 60
        last = int(cont.get("last_check_unix", 0)) or int(cont.get("startup_verified_unix", 0))
        need(now - last <= window, "mac_continuity", "the last integrity check is too old")

    # The second witness.
    wit = section("witness")
    need("error" not in wit and bool(wit.get("process_ok")), "mac_witness", f"no valid witness statement: {wit.get('error', 'witness process identity')}")
    try:
        statement_bytes = base64.b64decode(str(wit["statement_b64"]), validate=True)
        wit_pub = bytes.fromhex(str(wit["pub_x963"]))
        wit_sig = bytes.fromhex(str(wit["sig_der"]))
        st = json.loads(statement_bytes)
    except Exception:
        _refuse("mac_witness", "the witness statement is malformed")
    need(_ec_verify(wit_pub, wit_sig, DOMAIN_WITNESS + statement_bytes), "mac_witness", "the witness statement's signature is wrong")
    need(st.get("nonce") == qualifying.hex() and st.get("guard_device_pub") == pub.hex(), "mac_witness", "the witness statement is for another envelope or key")
    need(bool(st.get("guard_running_valid")) and bool(st.get("bundle_static_valid")) and bool(st.get("guard_matches_bundle")),
         "mac_witness", "the witness did not find the guard valid")
    need(st.get("guard_cdhash") == identity.get("guard_cdhash") and st.get("witness_cdhash") == identity.get("witness_cdhash"),
         "mac_witness", "the witness or the guard it saw is not of this release")
    need(int(st.get("guard_pid", -1)) == int(guard.get("pid", -2)), "mac_witness", "the witness measured another process")
    if not adhoc:
        need(bool(st.get("team_requirement_checked")), "mac_witness", "the witness did not check the Team requirement")
    if pol["refuse_debugger"]:
        need(not st.get("guard_traced"), "mac_debugger", "the witness saw a debugger on the guard")

    # Apple's statement.
    result: dict[str, Any] = {"device_pub_sha256": hashlib.sha256(pub).hexdigest(), "class": CLASS_SELF_REPORT,
                              "learner_running": bool(learner.get("running")), "epoch": int(cont.get("epoch", 0)),
                              "boot_id": str(cont.get("boot_id", ""))}
    aa = pa.get("app_attest")
    if isinstance(aa, dict) and aa.get("attestation") and aa.get("assertion"):
        result["app_attest"] = verify_app_attest(aa, device_pub=pub, qualifying=qualifying, body=body_bytes,
                                                 identity=identity, policy=pol, renewal=renewal, now=now, root_pem=root_pem,
                                                 prior=prior)
        result["class"] = CLASS_APP_ATTEST_ADHOC if adhoc else CLASS_APP_ATTEST
        result["renewal_state"] = {"app_attest_key_id": result["app_attest"]["key_id"],
                                   "attest_nonce": result["app_attest"]["attest_nonce"],
                                   "assertion_counter": result["app_attest"]["assertion_counter"]}
    elif renewal and isinstance(prior, Mapping) and prior.get("app_attest_key_id"):
        _refuse("mac_app_attest_missing", "the admission carried Apple's attestation; this renewal does not")
    elif pol["require_platform_attestation"]:
        _refuse("mac_app_attest_missing", "no App Attest attestation: " + str((aa or {}).get("error", "") if isinstance(aa, dict) else ""))
    return result


def renewal_state_digest(state: Mapping[str, Any]) -> bytes:
    """32 bytes for the admission record: which attested key (and which attestation of it) the session
    was admitted with. A renewal must reproduce it."""
    return hashlib.sha256(DOMAIN_RENEWAL_STATE + bytes.fromhex(str(state["app_attest_key_id"]))
                          + bytes.fromhex(str(state["attest_nonce"]))).digest()


def _their_refusal():
    try:
        from mesh.control.attestation_backends import AttestationRefused
        return AttestationRefused
    except Exception:
        return None


class MacAttestBackend:
    """The whole Mac backend for the attestation lane's registry (``BACKENDS["enclave-key"] = MacAttestBackend()``),
    with the state a renewal needs:

      verify_admission -> (device digest, key digest, STATE) where STATE = renewal_state_digest(...) is
        written into the signed admission record (``attestation_ref["state"]``);
      verify_renewal   -> the renewal's attested key and attestation must hash to the record's STATE, and
        its assertion counter must be above the highest this verifier process has accepted for that key.

    The counter's high-water mark lives in this process (the relay that checks renewals): after a restart
    it starts again from the renewal it sees first. A replay is still excluded then by the fresh
    qualifying value each assertion covers; a persistent mark belongs in the relay's own chain record.
    """

    def __init__(self, *, test_policy: Mapping[str, Any] | None = None) -> None:
        self._test_policy = dict(test_policy or {})
        self._counters: dict[str, int] = {}

    @staticmethod
    def _open(evidence: bytes) -> dict[str, Any]:
        try:
            doc = json.loads(bytes(evidence))
            if not isinstance(doc, dict) or doc.get("format") != FORMAT_EVIDENCE:
                raise ValueError
            return doc
        except Exception:
            _refuse("mac_malformed", "not " + FORMAT_EVIDENCE)

    def subject(self, evidence: bytes) -> dict[str, bytes]:
        return {"se": _b64((self._open(evidence).get("se_key") or {}).get("public_x963"), "se_key.public_x963")}

    def _policy(self, ctx: Any) -> dict[str, Any]:
        pol = {k: v for k, v in dict(ctx.policy.get("mac", {})).items() if k != "allow_adhoc_test"}   # never from a seal
        pol.update(self._test_policy)
        return pol

    def _run(self, fn):
        try:
            return fn()
        except MacEvidenceRefused as e:
            theirs = _their_refusal()
            if theirs is None:
                raise
            raise theirs(e.code, e.message) from None

    def verify_admission(self, evidence: bytes, ctx: Any) -> tuple[bytes, bytes, bytes]:
        def go():
            doc = self._open(evidence)
            identity = ctx.releases.get(ctx.release).get("mac_identity") or {}
            res = verify(doc, bytes(ctx.qualifying), identity=identity, policy=self._policy(ctx), renewal=False)
            dev = bytes.fromhex(res["device_pub_sha256"])
            if "renewal_state" not in res:
                return dev, dev, b"\0" * 32
            self._counters[res["renewal_state"]["app_attest_key_id"]] = res["renewal_state"]["assertion_counter"]
            return dev, dev, renewal_state_digest(res["renewal_state"])
        return self._run(go)

    def verify_renewal(self, evidence: bytes, ctx: Any) -> None:
        def go():
            doc = self._open(evidence)
            identity = ctx.releases.get(ctx.release).get("mac_identity") or {}
            ref = ctx.ref or {}
            aa = (doc.get("platform_attestation") or {}).get("app_attest") or {}
            pinned = bytes(ref.get("state", b"\0" * 32))
            prior: Any = None
            if pinned != b"\0" * 32:
                try:
                    key_id = _b64(aa.get("key_id"), "app_attest.key_id").hex()
                    claimed = {"app_attest_key_id": key_id, "attest_nonce": str(aa.get("attest_nonce", ""))}
                    if renewal_state_digest(claimed) != pinned:
                        raise ValueError
                except MacEvidenceRefused:
                    raise
                except Exception:
                    _refuse("mac_app_attest_key_changed", "the renewal is not made with the attested key and attestation of the admission")
                prior = dict(claimed, assertion_counter=self._counters.get(key_id, 0))
            res = verify(doc, bytes(ctx.qualifying), identity=identity, policy=self._policy(ctx), renewal=True,
                         prior=prior if prior is not None else {"app_attest_key_id": ""})
            if bytes.fromhex(res["device_pub_sha256"]) != bytes(ref.get("key", b"")):
                _refuse("attest_key_changed", "the renewal is made with another enclave key than the admission")
            if "renewal_state" in res:
                self._counters[res["renewal_state"]["app_attest_key_id"]] = res["renewal_state"]["assertion_counter"]
        return self._run(go)


_HOOK_BACKEND = MacAttestBackend()


def platform_attestation_verifier(doc: Mapping[str, Any], qualifying: bytes, ctx: Any) -> bytes:
    """The hook for ``MacBackend.PLATFORM_ATTESTATION_VERIFIER``. Raises that module's refusal type.

    RETURNS the 32-byte STATE of an admission (which attested key and attestation the session was admitted
    with; 32 zero bytes when the evidence carries no attestation by Apple): the attestation lane writes it
    into the signed admission record as ``attestation_ref["state"]``. On a renewal (``ctx.ref`` set) the
    renewal must reproduce ``ctx.ref["state"]`` and its assertion counter must be above the highest this
    process has accepted for that key; the same STATE is returned."""
    # (the caller's own working keys, such as its decoded "_pub" bytes, are not part of the evidence)
    evidence = json.dumps({k: v for k, v in doc.items() if not str(k).startswith("_")}).encode()
    if getattr(ctx, "ref", None) is None:
        return _HOOK_BACKEND.verify_admission(evidence, ctx)[2]
    _HOOK_BACKEND.verify_renewal(evidence, ctx)
    return bytes(ctx.ref.get("state", b"\0" * 32))
