"""The golden-measurement judgement of a measured boot, against an attacker who controls the event log's
LABELS and can extend PCRs from their own operating system (independent review, finding A-1).

No TPM is needed here: the judgement is a function of the replayed log. What the TPM adds (the quote over
the replayed PCR values) is tested in tests/control/test_attestation_tpm_real.py.

The attack of the review: a volunteer boots the vendor's stock OS (root, a real TPM with a genuine
endorsement certificate), takes the firmware's real event log, RELABELS the event types of the boot
applications and Secure Boot authorities that are not golden (the type is not covered by any digest, so the
log still replays to the quoted PCRs), appends a `SecureBoot = 1` event and the golden image's public
PCR 11 extends from the running OS, and presents PCR 11 = golden.
"""
from __future__ import annotations

import hashlib

import pytest

from mesh.control import attestation_tpm as T
from mesh.sim import attest_fixture as FX

SHA = T.TPM_ALG_SHA256


def sha(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def ev(pcr: int, typ: int, data: bytes, digest: bytes | None = None) -> dict:
    return {"pcr": pcr, "type": typ, "digests": {SHA: digest or sha(data)}, "data": data}


IMAGE = {"uki": b"operator kernel image", "verity_root": b"\x11" * 32, "boot_app_digest": b"\x22" * 32,
         "authority_cert": b"operator secure boot certificate"}


def golden_and_log(**change):
    image = dict(IMAGE, **change)
    events, runtime = FX.boot_events(**image)
    for r in runtime:
        events.append(ev(int(r["pcr"]), T.EV_EVENT_TAG, r["event"].encode()))
    return events


def golden():
    events = golden_and_log()
    pcrs = T.replay_event_log(events)
    return FX.golden_for({"pcrs": pcrs}, boot_app_digest=IMAGE["boot_app_digest"],
                         authority_cert=IMAGE["authority_cert"], verity_root=IMAGE["verity_root"])


def judge(events):
    T.check_golden(golden(), pcrs=T.replay_event_log(events), events=events)


def refused(events) -> str:
    with pytest.raises(T.TpmEvidenceError) as e:
        judge(events)
    return e.value.reason


def test_the_honest_boot_of_the_released_image_passes():
    judge(golden_and_log())


def stock_os_boot():
    """The firmware's log of a boot of ANOTHER operating system on the same machine: its own boot
    application in PCR 4, the vendor's certificate as the authority in PCR 7, nothing in PCR 11."""
    events, _runtime = FX.boot_events(uki=b"x", verity_root=b"\x00" * 32, boot_app_digest=b"\x99" * 32,
                                      authority_cert=b"vendor certificate")
    return [e for e in events if e["pcr"] not in (9, 11)]


def golden_pcr11_and_9_extends():
    """What the attacker appends from the running OS: the released image's public PCR 11 and PCR 9 events."""
    return [e for e in golden_and_log() if e["pcr"] in (9, 11)]


def test_relabelled_boot_application_and_authority_are_refused_by_name():
    """The review's attack, step 2 and 4: the stock boot's own application and authority are relabelled to
    a type the judgement used to skip, and PCR 11 is made golden from the running OS."""
    events = stock_os_boot()
    for e in events:
        if e["type"] in (T.EV_EFI_BOOT_SERVICES_APPLICATION, T.EV_EFI_VARIABLE_AUTHORITY):
            e["type"] = T.EV_EVENT_TAG                     # the label is not measured: the log still replays
    events += golden_pcr11_and_9_extends()
    assert T.replay_event_log(events)[11] == T.replay_event_log(golden_and_log())[11]       # PCR 11 IS golden
    assert refused(events) in ("tpm_measurement_mismatch", "tpm_secure_boot_authority")


def test_a_boot_with_no_golden_boot_application_or_no_authority_does_not_pass_vacuously():
    events = [e for e in golden_and_log() if not (e["pcr"] == 4 and e["type"] == T.EV_EFI_BOOT_SERVICES_APPLICATION)]
    assert refused(events) == "tpm_measurement_mismatch"
    events = [e for e in golden_and_log() if not (e["pcr"] == 7 and e["type"] == T.EV_EFI_VARIABLE_AUTHORITY)]
    assert refused(events) == "tpm_secure_boot_authority"


def test_secure_boot_off_cannot_be_overwritten_by_an_appended_event():
    """The review's attack, step 3: Secure Boot was off; the attacker extends PCR 7 from the OS with the
    measurement of `SecureBoot = 1` and appends that event to the log (and the operator's public
    certificate as an authority)."""
    events = golden_and_log(secure_boot=False)
    events.append(ev(7, T.EV_EFI_VARIABLE_DRIVER_CONFIG, T.build_uefi_variable("SecureBoot", b"\x01")))
    assert refused(events) in ("tpm_secure_boot_off", "tpm_secure_boot_authority")
    # and the same with the appended event placed where the firmware's would be: two definitions
    events = golden_and_log(secure_boot=False)
    events.insert(3, ev(7, T.EV_EFI_VARIABLE_DRIVER_CONFIG, T.build_uefi_variable("SecureBoot", b"\x01")))
    assert refused(events) == "tpm_secure_boot_off"


def test_an_authority_appended_from_the_os_does_not_hide_the_real_one():
    """The stock boot's vendor authority stays in the log (the firmware's extends cannot be removed); adding
    the operator's public certificate as one more authority changes nothing."""
    events = stock_os_boot()
    events.append(ev(7, T.EV_EFI_VARIABLE_AUTHORITY, T.build_uefi_variable("db", b"\x11" * 16 + IMAGE["authority_cert"])))
    events += golden_pcr11_and_9_extends()
    assert refused(events) in ("tpm_measurement_mismatch", "tpm_secure_boot_authority")


def test_a_log_without_the_separator_or_with_two_is_refused_by_name():
    events = [e for e in golden_and_log() if not (e["pcr"] == 7 and e["type"] == T.EV_SEPARATOR)]
    assert refused(events) == "tpm_eventlog_grammar"
    events = golden_and_log()
    events.insert(6, ev(7, T.EV_SEPARATOR, b"\x00\x00\x00\x00"))
    assert refused(events) == "tpm_eventlog_grammar"
    events = [e for e in golden_and_log() if not (e["pcr"] == 4 and e["type"] == T.EV_SEPARATOR)]
    assert refused(events) == "tpm_eventlog_grammar"


def test_an_unknown_measurement_in_pcr_4_is_refused_whatever_its_label():
    events = golden_and_log()
    events.insert(9, ev(4, T.EV_EVENT_TAG, b"something else was started"))
    assert refused(events) == "tpm_measurement_mismatch"


def test_a_pcr_the_golden_measurements_pin_exactly_must_hold_that_value():
    g = golden()
    g["pcr_exact"] = {"12": "00" * 32}
    events = golden_and_log()
    # the quote covers PCR 12 and nothing was extended into it (a PCR the quote does not cover is refused)
    T.check_golden(g, pcrs={12: b"\x00" * 32, **T.replay_event_log(events)}, events=events)
    events.append(ev(12, T.EV_EVENT_TAG, b"a kernel command line"))
    with pytest.raises(T.TpmEvidenceError) as e:
        T.check_golden(g, pcrs=T.replay_event_log(events), events=events)
    assert e.value.reason == "tpm_measurement_mismatch"


# ------------------------------------------------- endorsement certificate constraints (review finding A-3)

def _ek(**options):
    """A software RSA key in the endorsement key's public area, and a vendor chain over it."""
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = T.rsa_ek_template(key.public_key().public_numbers().n.to_bytes(256, "big"))
    return public, FX.mint_ek_chain(public, **options)


def _verify_ek(public, chain, extra=()):
    import time
    return T.verify_ek_certificate(chain["ek_certificate_der"], [chain["intermediate_der"], *extra], [chain["root_der"]],
                                   ek_public=public, now_s=int(time.time()))


def _ek_refused(public, chain, extra=()) -> str:
    with pytest.raises(T.TpmEvidenceError) as e:
        _verify_ek(public, chain, extra)
    return e.value.reason


def test_an_endorsement_certificate_as_a_vendor_issues_it_passes():
    public, chain = _ek()
    assert _verify_ek(public, chain)["root_sha256"] == chain["root_sha256"]


def test_a_vendor_certificate_that_is_not_an_endorsement_certificate_is_refused_by_name():
    """Any certificate a vendor's authority signed over the key used to pass. Not marked as an endorsement
    key certificate (the TCG key purpose 2.23.133.8.1):"""
    public, chain = _ek(eku=False)
    assert _ek_refused(public, chain) == "tpm_ek_cert_usage"
    # a key usage that is not the endorsement key's (it decrypts: key encipherment)
    public, chain = _ek(key_usage="digital_signature")
    assert _ek_refused(public, chain) == "tpm_ek_cert_usage"
    # a certificate authority is not an endorsement key
    public, chain = _ek(leaf_ca=True)
    assert _ek_refused(public, chain) == "tpm_ek_cert_usage"


def test_an_intermediate_used_deeper_than_its_path_length_allows_is_refused_by_name():
    """The vendor's EK authority may sign endorsement certificates and no further authorities (path length
    0). Someone holding a certificate IT issued as an authority (which a compliant verifier must not follow)
    signs the endorsement certificate with that."""
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    from cryptography.x509.oid import NameOID
    public, chain = _ek(intermediate_path_length=0)
    name = lambda cn: x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = datetime.datetime.now(datetime.timezone.utc)
    sub_key = ec.generate_private_key(ec.SECP256R1())

    def cert(subject, issuer, pub, signer, ca):
        b = (x509.CertificateBuilder().subject_name(name(subject)).issuer_name(name(issuer)).public_key(pub)
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
             .not_valid_after(now + datetime.timedelta(days=30))
             .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True))
        if not ca:
            b = b.add_extension(x509.ExtendedKeyUsage([x509.ObjectIdentifier(FX.TCG_KP_EK_CERTIFICATE)]), critical=False)
        return b.sign(signer, hashes.SHA256()).public_bytes(serialization.Encoding.DER)

    sub = cert("Sub authority", "Test TPM Vendor EK CA", sub_key.public_key(), chain["intermediate_key"], True)
    ek_pub = T._public_key_object(T.parse_public(public))
    leaf = cert("Some EK", "Sub authority", ek_pub, sub_key, False)
    forged = dict(chain, ek_certificate_der=leaf)
    assert _ek_refused(public, forged, extra=[sub]) == "tpm_ek_chain"


def test_a_pcr_7_event_whose_data_is_not_what_was_measured_is_refused_by_name():
    """The digests are what the TPM holds; the data beside them is the presenter's. A variable event that
    says "SecureBoot = 1" beside the digest of "SecureBoot = 0" must not be read as Secure Boot on."""
    events = golden_and_log(secure_boot=False)
    for e in events:
        if e["pcr"] == 7 and e["data"] == T.build_uefi_variable("SecureBoot", b"\x00"):
            e["data"] = T.build_uefi_variable("SecureBoot", b"\x01")        # the digest stays that of "= 0"
    assert refused(events) == "tpm_eventlog_mismatch"


def test_pcr_12_is_pinned_when_the_golden_measurements_give_it():
    """The sealed-image lane's golden file gives `pcr12` (all zeros: no command line override, no
    extension image). Anything measured there is another configuration of the same kernel."""
    g = golden()
    g["pcr12"] = "00" * 32
    events = golden_and_log()
    # the quote covers PCR 12 and nothing was extended into it (a PCR the quote does not cover is refused)
    T.check_golden(g, pcrs={12: b"\x00" * 32, **T.replay_event_log(events)}, events=events)
    events.append(ev(12, T.EV_EVENT_TAG, b"console=ttyS0 init=/bin/sh"))
    with pytest.raises(T.TpmEvidenceError) as e:
        T.check_golden(g, pcrs=T.replay_event_log(events), events=events)
    assert e.value.reason == "tpm_measurement_mismatch"


def test_secure_boot_off_or_never_stated_is_refused_by_name():
    assert refused(golden_and_log(secure_boot=False)) == "tpm_secure_boot_off"
    events = [e for e in golden_and_log() if e["data"] != T.build_uefi_variable("SecureBoot", b"\x01")]
    assert refused(events) == "tpm_secure_boot_off"


def test_the_released_boot_chain_authorised_by_another_certificate_is_refused_by_name():
    """Everything golden except who authorised the boot application (the same bytes, signed by someone
    else and accepted by a firmware that trusts that someone)."""
    assert refused(golden_and_log(authority_cert=b"another signer's certificate")) == "tpm_secure_boot_authority"
    # a second authority beside the golden one: something else was authorised too
    events = golden_and_log()
    events.append(ev(7, T.EV_EFI_VARIABLE_AUTHORITY, T.build_uefi_variable("db", b"\x11" * 16 + b"vendor certificate")))
    assert refused(events) == "tpm_secure_boot_authority"
    # and anything else appended to PCR 7 after the separator is judged as one
    events = golden_and_log()
    events.append(ev(7, T.EV_EFI_VARIABLE_DRIVER_CONFIG, T.build_uefi_variable("SecureBoot", b"\x01")))
    assert refused(events) == "tpm_secure_boot_authority"
