"""Seam (f): the attestation class reaches the homes' merge: weight ceilings by class, and an identity that
is unclassified, unverifiable, expired or revoked gets ZERO (the review's list (b) item 5).

The real merge with real processes is in the end-to-end chain test (the software ceiling held in every merge
with measured weight; a revoked release left out). Here the rule itself is pinned at the object the trunk
home and the expert owner call (``attestation_guard.ClassCeilings.cap``), with the directory's four answers
that are not classes.
"""
from __future__ import annotations

from mesh.control import attestation as A
from mesh.control import attestation_guard as AG


class _Directory:
    """What a class directory answers per participant (in a home: from committed admission records)."""

    def __init__(self, table):
        self.table = table

    def attach_store(self, store):
        pass

    def lookup(self, pid):
        return self.table[pid]


def _ceilings(when_alone="allow"):
    ro = {"run_genesis_id": "g", "run_id": "r", "lineage_id": "l", "attestation": A.validate_policy({
        "v": 1, "enabled": True, "ceiling_when_alone": when_alone,
        "classes": {A.CLASS_MEASURED_TPM: A.default_class_row(),
                    A.CLASS_SOFTWARE: {**A.default_class_row(), "trunk_ceiling_ppm": 200_000}},
        "release_keys": {"k": 1, "keys": [bytes(32)]}, "tpm": {"vendor_root_sha256": [bytes(32)], "pcrs": [0, 4, 7, 9, 11]}}, None)}
    table = {"p-tpm": (A.CLASS_MEASURED_TPM, "aa"), "p-sw1": (A.CLASS_SOFTWARE, "aa"), "p-sw2": (A.CLASS_SOFTWARE, "aa"),
             "p-expired": (AG.UNVERIFIED, ""), "p-revoked": (AG.REVOKED, "bb")}
    cc = AG.ClassCeilings(ro, "trunk", directory=_Directory(table))
    for node, pid in enumerate(table):
        cc.note_identity(pid, node)
    return cc, {pid: node for node, pid in enumerate(table)}


def test_ceilings_by_class_and_zero_for_what_is_not_a_verified_class():
    cc, node = _ceilings()
    weights = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 1.0, "f": 1.0}
    identity = {"a": node["p-tpm"], "b": node["p-sw1"], "c": node["p-sw2"], "d": node["p-expired"],
                "e": node["p-revoked"], "f": 999}                       # 999: an identity nobody linked
    out = cc.cap(weights, identity)
    total = sum(out.values())
    assert out.get("a", 0) > 0
    # software together is held to its sealed 20% of the cohort's weight
    assert (out.get("b", 0) + out.get("c", 0)) / total <= 0.2 + 1e-6
    # an expired or unverifiable record, a revoked release, an identity nobody linked: nothing
    for key in ("d", "e", "f"):
        assert out.get(key, 0.0) == 0.0, (key, out)


def test_the_zero_classes_cannot_unlock_a_capped_class_that_is_alone():
    """The review's A-2: an unclassified contributor used to count as free weight, which also let a capped
    class through a merge it should have been alone (and refused) in."""
    cc, node = _ceilings(when_alone="refuse")
    out = cc.cap({"b": 1.0, "c": 1.0, "d": 5.0, "f": 5.0}, {"b": node["p-sw1"], "c": node["p-sw2"], "d": node["p-expired"], "f": 999})
    assert sum(out.values()) == 0.0, out


def test_two_contributors_of_one_device_count_once_in_a_cohort():
    """Second review, A2-6 (the merge's half; the admission's half is in test_seam_protected_admission.py):
    if two hardware-class participants of ONE device are ever in a cohort together, one of them is merged
    and the other is left out and counted; which one is drawn from the cohort's name."""
    cc, node = _ceilings()
    dev = b"\xd1" * 32

    class _WithDevices(_Directory):
        def device_of(self, pid):
            return {"p-tpm": dev, "p-tpm2": dev, "p-tpm3": b"\xd3" * 32}.get(pid)

    cc.directory = _WithDevices({**cc.directory.table, "p-tpm2": (A.CLASS_MEASURED_TPM, "aa"), "p-tpm3": (A.CLASS_MEASURED_TPM, "aa")})
    cc.note_identity("p-tpm2", 50)
    cc.note_identity("p-tpm3", 51)
    out = cc.cap({"a": 1.0, "x": 1.0, "y": 1.0}, {"a": node["p-tpm"], "x": 50, "y": 51}, where={"round": 1})
    assert "y" in out and len([k for k in ("a", "x") if k in out]) == 1, out
    assert cc.counters["contributors_refused:device_shared"] == 1
    assert list(cc.last["refused"].values()) == ["device_shared"]
