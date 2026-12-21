"""Gate items A2-1, A2-2 (the mechanism) and A2-3 of the second review: what a measured-tpm quote must
cover and what its event log may hold.

- A PCR the golden measurements pin and the quote does not cover is REFUSED (it was read as all zeros).
- A policy that admits measured-tpm must quote PCRs 4, 7 and 11; the check itself needs them quoted.
- The firmware's PCRs 0 to 3 can be pinned in the sealed policy (``attestation.tpm.firmware_pcrs``, rows the
  owner captures from real machines); a quote whose firmware PCRs are in no row is refused. NOTE: with no
  rows sealed NOTHING pins the firmware, and a board whose firmware lies passes: that is why the class is
  not allowed in a run yet (TRUST_OVERVIEW.md).
- PCR 7: SecureBoot counts only under the UEFI global variable id; AuditMode or SetupMode on is refused; an
  authority is the variable ``db`` of the image security database and each golden certificate once.
- PCR 4: the separator comes before every boot application, nothing follows the end of boot services,
  each golden boot application is measured once.

Each test below failed on the tree before the fix (an unpublished measurement).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from mesh.control import attestation as A  # noqa: E402
from mesh.control import attestation_tpm as T  # noqa: E402
from mesh.sim import attest_fixture as FX  # noqa: E402
from mesh.wire.status import DynError  # noqa: E402

IMAGE = {"uki": b"uki", "verity_root": b"\x05" * 32, "boot_app_digest": b"\x06" * 32, "authority_cert": b"certificate"}
H = lambda b: hashlib.sha256(b).digest()  # noqa: E731


def ev(pcr: int, data: bytes, digest: bytes | None = None, typ: int = 0x9999) -> dict:
    return {"pcr": pcr, "type": typ, "digests": {T.TPM_ALG_SHA256: digest or H(data)}, "data": data}


def boot():
    events, _runtime = FX.boot_events(**IMAGE)
    return list(events)


def golden_of(events, **more):
    pcrs = T.replay_event_log(events)
    g = {"pcr11": [bytes(pcrs[11]).hex()], "pcr4_allowed": [IMAGE["boot_app_digest"].hex()],
         "secure_boot_authorities": [hashlib.sha256(IMAGE["authority_cert"]).hexdigest()]}
    g.update(more)
    return g, pcrs


def refused(reason: str, golden, pcrs, events):
    with pytest.raises(T.TpmEvidenceError) as e:
        T.check_golden(golden, pcrs=pcrs, events=events)
    assert e.value.reason == reason, f"refused as {e.value.reason} ({e.value}), expected {reason}"


def test_the_honest_boot_of_the_fixture_is_accepted():
    events = boot()
    golden, pcrs = golden_of(events)
    T.check_golden(golden, pcrs=pcrs, events=events)


# ---- A2-1 ------------------------------------------------------------------------------------------------

def test_a_pinned_pcr_the_quote_does_not_cover_is_refused_not_read_as_zeros():
    events = boot()
    golden, pcrs = golden_of(events, pcr12=["00" * 32])
    quoted = {i: v for i, v in pcrs.items() if i != 12}            # PCR 12 is dirty on the machine and not quoted
    refused("tpm_quote_pcr_selection", golden, quoted, events)
    golden, pcrs = golden_of(events, pcr_exact={"14": ["00" * 32]})
    refused("tpm_quote_pcr_selection", golden, {i: v for i, v in pcrs.items() if i != 14}, events)


@pytest.mark.parametrize("missing", [4, 7])
def test_the_check_needs_pcrs_4_and_7_quoted(missing):
    events = boot()
    golden, pcrs = golden_of(events)
    refused("tpm_quote_pcr_selection", golden, {i: v for i, v in pcrs.items() if i != missing}, events)


def _policy(pcrs, **tpm_more):
    return {"v": 1, "enabled": True,
            "classes": {"measured-tpm": {"trunk_ceiling_ppm": A.PPM, "expert_ceiling_ppm": A.PPM, "max_contributors": 0, "keys": []}},
            "release_keys": {"k": 1, "keys": [b"\x11" * 32]},
            "tpm": {"vendor_root_sha256": [b"\x22" * 32], "pcrs": pcrs, **tpm_more}}


@pytest.mark.parametrize("pcrs", [[11], [4, 11], [7, 11], [4, 7]])
def test_a_policy_that_admits_measured_tpm_must_quote_4_7_and_11(pcrs):
    with pytest.raises(DynError):
        A.validate_policy(_policy(pcrs))
    A.validate_policy(_policy([4, 7, 11]))


# ---- A2-2: the mechanism ---------------------------------------------------------------------------------

def test_firmware_rows_are_sealed_with_their_pcrs_quoted_and_a_quote_outside_every_row_is_refused():
    events = boot()
    _golden, pcrs = golden_of(events)
    row = [bytes(pcrs.get(i, b"\x00" * 32)) for i in (0, 1, 2, 3)]
    with pytest.raises(DynError):                                   # rows sealed, PCRs 0 to 3 not quoted
        A.validate_policy(_policy([4, 7, 11], firmware_pcrs=[row]))
    A.validate_policy(_policy([0, 1, 2, 3, 4, 7, 11], firmware_pcrs=[row]))
    T.check_firmware([row], pcrs={**pcrs, 1: b"\x00" * 32, 2: b"\x00" * 32, 3: b"\x00" * 32})
    other = dict(pcrs)
    other.update({1: b"\x00" * 32, 2: b"\x00" * 32, 3: b"\x00" * 32, 0: b"\x77" * 32})   # another firmware
    with pytest.raises(T.TpmEvidenceError) as e:
        T.check_firmware([row], pcrs=other)
    assert e.value.reason == "tpm_firmware_mismatch"
    with pytest.raises(T.TpmEvidenceError) as e:                  # a row's PCR that the quote does not cover
        T.check_firmware([row], pcrs={i: v for i, v in pcrs.items() if i != 0})
    assert e.value.reason == "tpm_quote_pcr_selection"


# ---- A2-3: PCR 7 -----------------------------------------------------------------------------------------

def _replace(events, pcr, old_data, new_events):
    out = []
    for e in events:
        if e["pcr"] == pcr and e["data"] == old_data:
            out.extend(new_events)
        else:
            out.append(e)
    return out


def test_secure_boot_under_another_variable_id_does_not_count():
    events = boot()
    fake = T.build_uefi_variable("SecureBoot", b"\x01", guid=b"\xaa" * 16)
    events = _replace(events, 7, T.build_uefi_variable("SecureBoot", b"\x01"), [ev(7, fake)])
    golden, pcrs = golden_of(events)
    refused("tpm_secure_boot_off", golden, pcrs, events)


@pytest.mark.parametrize("name", ["AuditMode", "SetupMode"])
def test_audit_or_setup_mode_on_is_refused(name):
    events = boot()
    sb = T.build_uefi_variable("SecureBoot", b"\x01")
    events = _replace(events, 7, sb, [ev(7, sb), ev(7, T.build_uefi_variable(name, b"\x01"))])
    golden, pcrs = golden_of(events)
    refused("tpm_secure_boot_off", golden, pcrs, events)


def test_an_authority_is_the_db_variable_of_the_security_database_and_each_certificate_once():
    good = T.build_uefi_variable("db", b"\x11" * 16 + IMAGE["authority_cert"])
    for bad in (T.build_uefi_variable("NotEvenDB", b"\x11" * 16 + IMAGE["authority_cert"]),
                T.build_uefi_variable("db", b"\x11" * 16 + IMAGE["authority_cert"], guid=b"\xaa" * 16)):
        events = _replace(boot(), 7, good, [ev(7, bad)])
        golden, pcrs = golden_of(events)
        refused("tpm_secure_boot_authority", golden, pcrs, events)
    events = _replace(boot(), 7, good, [ev(7, good), ev(7, good)])   # extended again from a running system
    golden, pcrs = golden_of(events)
    refused("tpm_eventlog_grammar", golden, pcrs, events)


# ---- A2-3: PCR 4 -----------------------------------------------------------------------------------------

def _pcr4(seq):
    """The fixture's boot with its PCR 4 events replaced by ``seq`` (digests)."""
    events = [e for e in boot() if e["pcr"] != 4]
    return events + [ev(4, b"x", digest=d) for d in seq]


SEP = H(T.SEPARATOR_DATA)
APP = IMAGE["boot_app_digest"]
CALL = H(T.PCR4_ACTION_STRINGS[0])
EXIT_OK = H(b"Exit Boot Services Returned with Success")


@pytest.mark.parametrize("seq, why", [
    ([APP, SEP], "a boot application before the separator"),
    ([CALL, SEP, APP, APP], "the golden boot application measured twice"),
    ([CALL, SEP, APP, EXIT_OK, APP], "an extend after the end of boot services"),
    ([CALL, SEP, APP, EXIT_OK, CALL], "an action after the end of boot services"),
])
def test_pcr4_order_and_counts(seq, why):
    events = _pcr4(seq)
    golden, pcrs = golden_of(events)
    with pytest.raises(T.TpmEvidenceError) as e:
        T.check_golden(golden, pcrs=pcrs, events=events)
    assert e.value.reason in ("tpm_eventlog_grammar", "tpm_measurement_mismatch"), (why, e.value.reason)


def test_pcr4_the_real_order_with_the_end_of_boot_services_is_accepted():
    events = _pcr4([CALL, SEP, APP, H(b"Exit Boot Services Invocation"), EXIT_OK])
    golden, pcrs = golden_of(events)
    T.check_golden(golden, pcrs=pcrs, events=events)
