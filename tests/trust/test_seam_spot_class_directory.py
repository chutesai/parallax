"""Seam (g): the spot validator's sampling and its checker read the attestation class from the COMMITTED
admission records (the homes' class directory), never from a verdict's own words.

The spot lane tests its two hooks with stand-ins (tests/guards/test_review.py); here they meet the
attestation lane's real objects: the home hands its trunk class directory to the spot sampler, the spot
lane's notion of "attested" is the attestation lane's, and every answer the directory gives for an identity
it cannot vouch for (never linked, record unreadable, revoked) counts as NOT attested.
"""
from __future__ import annotations

import inspect
from pathlib import Path

from mesh.control import attestation as A
from mesh.control import attestation_guard as AG
from mesh.guards import spot_check, spot_home
from mesh.guards.spot_verdict import ATTESTED_CLASSES

REPO = Path(__file__).resolve().parents[2]


def test_one_notion_of_attested_in_both_lanes():
    assert tuple(sorted(ATTESTED_CLASSES)) == tuple(sorted(A.ATTESTED_CLASSES))
    for answer in (AG.UNCLASSIFIED, AG.UNVERIFIED, AG.REVOKED, A.CLASS_SOFTWARE, A.CLASS_NONE):
        assert answer not in ATTESTED_CLASSES, f"{answer!r} would be sampled as attested"


def test_the_home_hands_its_class_directory_to_the_spot_sampler():
    src = (REPO / "ops" / "a1" / "run_syncer_home.py").read_text()
    call = next(line for line in src.splitlines() if "attach_spot_validation(home" in line)
    assert "class_directory=" in call and "update_guards" in call, call
    # the object handed over is the trunk lane's ClassCeilings: its class_of answers (class, release)
    assert "class_of" in dir(AG.ClassCeilings)
    assert "class_directory" in inspect.signature(spot_home.attach_spot_validation).parameters


def test_an_identity_nobody_linked_is_not_attested_for_the_sampler():
    ro = {"run_genesis_id": "g", "run_id": "r", "lineage_id": "l", "attestation": A.validate_policy({
        "v": 1, "enabled": True, "classes": {A.CLASS_MEASURED_TPM: A.default_class_row(), A.CLASS_SOFTWARE: A.default_class_row()},
        "release_keys": {"k": 1, "keys": [bytes(32)]}, "tpm": {"vendor_root_sha256": [bytes(32)], "pcrs": [0, 4, 7, 9, 11]}}, None)}
    cc = AG.ClassCeilings(ro, "trunk")
    cls, _release = cc.class_of(12345)
    assert cls == AG.UNCLASSIFIED and cls not in ATTESTED_CLASSES


def test_the_checker_takes_the_class_from_a_view_of_the_records_not_from_the_verdict():
    params = inspect.signature(spot_check.check_spot_strikes).parameters
    assert "attestation_view" in params
    src = inspect.getsource(spot_check.check_spot_strikes)
    assert "guard_spot_verdict_attestation_class_unverified" in src or "attestation_class_unverified" in inspect.getsource(spot_check)
