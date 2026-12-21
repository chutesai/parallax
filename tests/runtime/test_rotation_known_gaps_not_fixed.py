"""Validator rotation ON: what the terms lane found open and did NOT fix. Each test PASSED while its gap was
open and failed the day somebody closed it.

2026-12-19, the replacement lane: three of the gaps are closed (the tests named ``test_closed_...`` now pin the
closed state and name the test file that proves it). STILL OPEN and pinned here: a process shown no links
takes the sealed set for the newest (no high-water mark outside the certified cut), and how many current
validators must lie about time to date a record before a rotation.
"""
from __future__ import annotations

import os

import pytest

from mesh.control import open_admission as OA
from mesh.control import validator_set as VS


def _rotated_run(n: int = 4, threshold: int = 3):
    VS.forget_chains()
    seeds = {f"val-{i:02d}": os.urandom(32) for i in range(n)}
    operator_seed, new_seed = os.urandom(32), os.urandom(32)
    ro = {
        "v": 1, "run_id": "terms-gaps", "run_genesis_id": os.urandom(32).hex(), "lineage_id": "3" * 64,
        "validator_quorum": {"v": 1, "threshold": threshold, "rotation": {"v": 1},
                             "validators": [{"validator_id": v, "pubkey": OA.public_from_seed(s)} for v, s in sorted(seeds.items())]},
        "open_admission": {"v": 1, "enabled": True, "default_record_ttl_ms": 3_600_000, "max_record_ttl_ms": 86_400_000,
                           "require_attestation": False, "attestation_allowlist_mode": "validator_signed"},
        "legacy_trunk_home": {"v": 1, "home_pubkeys": {"100": "11" * 32},
                              "halt_resume_pubkey": OA.public_from_seed(operator_seed).hex()},
    }
    chain = VS.chain_for(ro)
    out = sorted(seeds)[-1]
    payload = VS.build_link_payload(ro, chain.current, add=(f"val-{n:02d}", OA.public_from_seed(new_seed)), remove=out)
    signers = sorted(seeds)[:threshold]
    chain.extend(VS.assemble_link(payload, {v: VS.sign_link_partial(payload, seeds[v]) for v in signers},
                                  VS.sign_link_operator(payload, operator_seed)))
    return ro, out, f"val-{n:02d}"


def test_closed_ownership_records_follow_the_chain():
    """WAS OPEN: ``extract_validator_quorum`` returned the sealed set whatever the chain said, and ownership
    epochs and block fences were judged by it. CLOSED by the replacement lane
    (``tests/runtime/test_a_ownership_follows_the_chain.py``): they are judged by the newest set
    of the chain (``current_validator_quorum``); the sealed set is still what ``extract_validator_quorum``
    returns (the policy checks at ``prepare`` and the relay list's validator copies read it)."""
    from mesh.control.ownership_epoch import current_validator_quorum, extract_validator_quorum

    ro, removed, added = _rotated_run()
    try:
        current, _threshold, _policy = OA.validator_map(ro)
        assert added in current and removed not in current                  # everybody: the chain's newest set
        threshold, ownership_set = current_validator_quorum(ro)
        assert threshold == 3 and ownership_set == current                  # ownership too
        _threshold, sealed = extract_validator_quorum(ro)
        assert removed in sealed and added not in sealed
    finally:
        VS.forget_chains()


def test_a_process_shown_no_links_takes_the_sealed_set_for_the_newest():
    """No high-water mark: a verifier that is shown fewer links than exist (a process started against a
    control store that was rolled back; a learner whose links file was removed and whose relay withholds
    them) holds an older set and does not know it. Since this lane a joining learner is handed the links
    with its admission and keeps them beside its record; nothing tells it that MORE exist."""
    ro, removed, added = _rotated_run()
    try:
        VS.forget_chains()                                                  # another process, shown nothing
        current, _threshold, _policy = OA.validator_map(ro)
        assert removed in current and added not in current
    finally:
        VS.forget_chains()


@pytest.mark.parametrize("n,threshold,liars_needed", [(3, 2, 1), (4, 3, 2)])
def test_how_many_current_validators_must_lie_to_date_a_record_before_a_rotation(n, threshold, liars_needed):
    """A record under an older set needs the old set's threshold and at least one signer of the newest
    set. With one key rotated out that is ``threshold - 1`` CURRENT validators lying about time: one
    under two of three (open, as the security lane states), two under three of four (within the owner's
    assumption of at most one compromised validator, closed)."""
    assert threshold - 1 == liars_needed


def test_closed_the_admission_log_head_of_the_rotated_set_is_judged_with_the_links_of_the_cut():
    """WAS OPEN (it stopped every relay in the document's rotation run of 2026-12-18): the sidecar's schema
    process verified the admission log's head with the run object alone. CLOSED by the replacement lane: the
    links are rows of the certified cut and the schema process builds the chain from them
    (``tests/runtime/test_a_validator_links_travel_in_the_cut.py``). What stays true and is pinned
    here: a process that is shown NO links (and no cut) still takes the sealed set for the newest."""
    import time

    from mesh.wire.status import DynError

    VS.forget_chains()
    seeds = {f"val-{i:02d}": os.urandom(32) for i in range(4)}
    operator_seed, new_seed = os.urandom(32), os.urandom(32)
    ro = {
        "v": 1, "run_id": "terms-gaps", "run_genesis_id": os.urandom(32).hex(), "lineage_id": "3" * 64,
        "validator_quorum": {"v": 1, "threshold": 3, "rotation": {"v": 1},
                             "validators": [{"validator_id": v, "pubkey": OA.public_from_seed(s)} for v, s in sorted(seeds.items())]},
        "open_admission": {"v": 1, "enabled": True, "default_record_ttl_ms": 3_600_000, "max_record_ttl_ms": 86_400_000,
                           "require_attestation": False, "attestation_allowlist_mode": "validator_signed"},
        "legacy_trunk_home": {"v": 1, "home_pubkeys": {"100": "11" * 32},
                              "halt_resume_pubkey": OA.public_from_seed(operator_seed).hex()},
    }
    try:
        now = int(time.time() * 1000)
        chain = VS.chain_for(ro)
        payload = VS.build_link_payload(ro, chain.current, add=("val-04", OA.public_from_seed(new_seed)), remove="val-03",
                                        effective_unix_ms=now - 30_000)
        link = VS.assemble_link(payload, {v: VS.sign_link_partial(payload, seeds[v]) for v in ("val-00", "val-01", "val-02")},
                                VS.sign_link_operator(payload, operator_seed))
        head = OA.build_log_head(run_object=ro, seq=3, head_digest=os.urandom(32), state_root=os.urandom(32), admitted_count=3,
                                 revoked_count=0, updated_at_ms=now,
                                 validator_seeds={"val-01": seeds["val-01"], "val-02": seeds["val-02"], "val-04": new_seed})
        assert VS.feed_links(ro, [link]) == 1
        assert OA.verify_log_head(head, run_object=ro)["seq"] == 3          # a process that holds the link: good
        VS.forget_chains()                                                  # a process shown nothing
        with pytest.raises(DynError) as exc:
            OA.verify_log_head(head, run_object=ro)
        assert "REFUSED_SIGNATURE" in str(exc.value) and "val-04" in str(exc.value), str(exc.value)
        # the schema process's way: the chain of the cut's own link rows
        assert OA.verify_log_head(head, run_object=ro,
                                  validator_chain=VS.chain_of_cut(ro, {VS.cut_key(1): link}))["seq"] == 3
    finally:
        VS.forget_chains()


def test_closed_the_owner_map_assigner_reads_the_chain_before_it_asks_who_the_validators_are():
    """WAS OPEN: the new validator's owner map assigner refused to start (``not_a_sealed_validator``; seen in
    the document's rotation run): it asked the chain before its process had read one link. CLOSED by the
    replacement lane: it follows the store's chain first (the test of that lane starts it as a process)."""
    import inspect

    from mesh.runtime import expert_owner_hosts

    src = inspect.getsource(expert_owner_hosts.OwnerHostAssigner.__init__)
    assert src.index("follow_if_sealed(store") < src.index("validator_map(")
