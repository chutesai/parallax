"""Gate item A2-4 of the second review: the class ceilings hold in every cohort.

- A cohort with NO full-ceiling class in it (an enclave-key learner and software learners, no measured-tpm
  that round) was not capped at all: one software learner took 99.9% of the weight. The lower classes are
  now held to their ceilings against the highest class present.
- A class name nobody sealed counts as ``none``; it was free weight for a direct caller.
- Who survives a contributor cap is drawn per cohort from the cohort's own name (round, fragment), not the
  first keys in sorted order: an attacker who grinds low identities no longer evicts the honest members of
  its class from every merge.
- A revocation reader that has never read the statement refuses; it answered "nothing is revoked".

Each failed on the tree before the fix (an unpublished measurement).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from mesh.control import attestation as A  # noqa: E402

CEIL = {"measured-tpm": 1_000_000, "enclave-key": 400_000, "software": 50_000, "none": 0}


def test_software_is_held_to_its_ceiling_when_no_full_ceiling_class_is_in_the_cohort():
    out, rep = A.cap_class_weight_shares({"mac1": 1.0, "sw1": 999.0}, {"mac1": "enclave-key", "sw1": "software"},
                                         CEIL, when_alone="allow")
    assert rep["shares_ppm"]["software"] <= 51_000, rep
    assert out["mac1"] > 0 and out["sw1"] > 0
    # the highest class present cannot be scaled against anything: reported, as a cohort of one class is
    assert rep["exceeded"] == ["enclave-key"] and rep["alone"] is True, rep


def test_by_count_software_is_held_when_no_full_ceiling_class_is_in_the_cohort():
    keys = ["mac1", "mac2"] + [f"sw{i}" for i in range(50)]
    cls = {k: ("enclave-key" if k.startswith("mac") else "software") for k in keys}
    kept, rep = A.cap_class_contributor_counts(keys, cls, CEIL, when_alone="allow")
    # 5% against two others: floor(0.05 / 0.95 * 2) = 0 software contributors
    assert sorted(kept) == ["mac1", "mac2"], (kept, rep)


def test_refuse_still_merges_nothing_when_no_full_ceiling_class_is_present():
    out, rep = A.cap_class_weight_shares({"mac1": 1.0, "sw1": 999.0}, {"mac1": "enclave-key", "sw1": "software"},
                                         CEIL, when_alone="refuse")
    assert out == {} and rep["alone"] is True


def test_a_class_name_nobody_sealed_is_class_none():
    out, rep = A.cap_class_weight_shares({"tpm": 1.0, "x": 999.0}, {"tpm": "measured-tpm", "x": "unclassified"}, CEIL)
    assert "x" not in out and rep["shares_ppm"]["measured-tpm"] == 1_000_000, (out, rep)
    kept, _ = A.cap_class_contributor_counts(["tpm", "x"], {"tpm": "measured-tpm", "x": "anything"}, CEIL)
    assert kept == ["tpm"]


def test_the_survivors_of_a_contributor_cap_are_not_the_lowest_keys_of_every_cohort():
    honest = [f"{i:02x}" * 4 for i in range(16, 48)]
    ground = ["0000000a", "0000000b"]                        # identities an attacker ground to sort first
    cls = {k: "software" for k in honest + ground}
    cls["tpm"] = "measured-tpm"
    weights = {k: 1.0 for k in cls}
    both = 0
    for rnd in range(40):
        out, rep = A.cap_class_weight_shares(weights, cls, CEIL, max_contributors={"software": 2},
                                             order_seed=f"round {rnd}".encode())
        kept = [k for k in out if cls[k] == "software"]
        assert len(kept) == 2, kept
        both += all(k in out for k in ground)
        kept_n, _ = A.cap_class_contributor_counts(list(weights), cls, {**CEIL, "software": 900_000},
                                                   max_contributors={"software": 2}, order_seed=f"round {rnd}".encode())
        assert len([k for k in kept_n if cls[k] == "software"]) == 2
    assert both <= 2, f"the two lowest identities survived the cap together in {both} of 40 cohorts"
    # one cohort, asked twice: the same survivors (every home must merge the same thing)
    a, _ = A.cap_class_weight_shares(weights, cls, CEIL, max_contributors={"software": 2}, order_seed=b"r")
    b, _ = A.cap_class_weight_shares(dict(reversed(list(weights.items()))), cls, CEIL, max_contributors={"software": 2}, order_seed=b"r")
    assert a == b


def test_the_guard_draws_the_survivors_from_the_cohort_name():
    import inspect
    from mesh.control import attestation_guard as G
    src = inspect.getsource(G.ClassCeilings.cap)
    assert src.count("order_seed=") == 2, "ClassCeilings.cap does not pass the cohort's name to both caps"


def test_a_revocation_reader_that_never_read_the_statement_refuses():
    from mesh.control import schema as S
    from mesh.control.attestation_service import _RevocationPoller

    class Down:
        def get(self, key):
            raise OSError("store unreachable")

    ro = {"run_id": "ab" * 16}
    poller = _RevocationPoller(ro, Down(), S.Partition("ab" * 16, "members"), min_interval_s=0.0)
    with pytest.raises(A.AttestationRefused) as e:
        poller.refresh().check({"release": b"\x01" * 32, "device": b"\x02" * 32})
    assert e.value.reason == "attest_revocation_unreadable"

    class Up:
        def get(self, key):
            return None, 0

    poller.store = Up()
    poller.refresh(force=True).check({"release": b"\x01" * 32, "device": b"\x02" * 32})   # read once: nothing revoked
    poller.store = Down()
    poller.refresh(force=True).check({"release": b"\x01" * 32, "device": b"\x02" * 32})   # a later blip: the last statement stands
