"""The admission log of a run survives a validator rotation.

Found by the document's rotation run on Linux (2026-12-18, commit c3d6709cf): after one validator was replaced,
the restarted admission coordinator said `pending recovery deferred: REFUSED_SIGNATURE: unknown validator signer
'val-03' (validator set sequence 1)` and answered the next learner's join with HTTP 403. The first learner's log
entry had been signed, before the rotation, by a quorum that happened to hold the validator later removed.

The rule of a rotation (`validator_set.Chain.verify_envelope`): a record is judged by the set of ITS OWN time,
and counts under an older set only when one of its signers is still a validator. The verifier took a record's
time from a list of field names that held none of the admission log's two (`timestamp_ms` of an entry,
`updated_at_ms` of a head), so every entry and head was "undated" and judged by the newest set alone. The
production signers do bind an entry's time to their own clock when they sign it.

Seams, stated: four validator seeds made here, each used for what that validator signs; the verifier under test
is the production one (`open_admission.verify_log_entry`, `verify_log_head`). No control store: the chain is fed
the link directly.
"""
from __future__ import annotations

import os
import time

import pytest

from mesh.control import open_admission as OA
from mesh.control import validator_set as VS
from mesh.wire.status import DynError


def _world():
    VS.forget_chains()
    seeds = {f"val-{i:02d}": os.urandom(32) for i in range(4)}
    operator_seed = os.urandom(32)
    ro = {
        "v": 1, "run_id": "terms-log", "run_genesis_id": os.urandom(32).hex(), "lineage_id": "4" * 64,
        "allowed_capacity_classes": ["spark-gb10-128"],
        "validator_quorum": {"v": 1, "threshold": 3,
                             "validators": [{"validator_id": v, "pubkey": OA.public_from_seed(s)} for v, s in sorted(seeds.items())],
                             "rotation": {"v": 1}},
        "open_admission": {"v": 1, "enabled": True, "default_record_ttl_ms": 3_600_000, "max_record_ttl_ms": 86_400_000,
                           "require_attestation": False, "attestation_allowlist_mode": "validator_signed"},
        "capability_limits": {"v": 3, "classes": {"spark-gb10-128": {"max_tokens_per_step": 16384, "owner_eligible": True}}},
        "legacy_trunk_home": {"v": 1, "run_id": "terms-log", "relays": ["10.0.0.1:9500"], "n_fragments": 4,
                              "halt_resume_pubkey": OA.public_from_seed(operator_seed).hex()},
    }
    return ro, seeds, operator_seed


def _rotate(ro, seeds, operator_seed, *, effective_ms: int) -> dict:
    """val-03 out, val-04 in, effective at ``effective_ms``; returns the seeds of the new set."""
    new_seed = os.urandom(32)
    chain = VS.chain_for(ro)
    payload = VS.build_link_payload(ro, chain.current, add=("val-04", OA.public_from_seed(new_seed)), remove="val-03",
                                    effective_unix_ms=effective_ms)
    raw = VS.assemble_link(payload, {v: VS.sign_link_partial(payload, seeds[v]) for v in ("val-00", "val-01", "val-02")},
                           VS.sign_link_operator(payload, operator_seed))
    assert VS.feed_links(ro, [raw]) == 1 and VS.chain_for(ro).seq == 1
    return {**{v: s for v, s in seeds.items() if v != "val-03"}, "val-04": new_seed}


def _entry(ro, signer_seeds, *, ts: int, seq: int = 1) -> bytes:
    return OA.build_log_entry(run_object=ro, seq=seq, prev_digest=OA.ZERO_DIGEST, entry_kind="admit", participant_id="ab" * 32,
                              record_digest=os.urandom(32), validator_seeds=signer_seeds, timestamp_ms=ts)


def _head(ro, signer_seeds, *, ts: int, seq: int = 1) -> bytes:
    return OA.build_log_head(run_object=ro, seq=seq, head_digest=os.urandom(32), state_root=os.urandom(32), admitted_count=1,
                             revoked_count=0, validator_seeds=signer_seeds, updated_at_ms=ts)


@pytest.fixture()
def rotated():
    ro, seeds, operator_seed = _world()
    now = int(time.time() * 1000)
    old3 = {v: seeds[v] for v in ("val-00", "val-01", "val-03")}        # a quorum of the sealed set, the removed one in it
    before = {"entry": _entry(ro, old3, ts=now - 60_000), "head": _head(ro, old3, ts=now - 60_000)}
    assert OA.verify_log_entry(before["entry"], run_object=ro)["seq"] == 1          # good before the rotation
    assert OA.verify_log_head(before["head"], run_object=ro)["seq"] == 1
    new_seeds = _rotate(ro, seeds, operator_seed, effective_ms=now - 30_000)
    yield ro, seeds, new_seeds, before, now
    VS.forget_chains()


def test_a_log_entry_and_a_log_head_signed_before_the_rotation_still_verify_after_it(rotated):
    ro, _seeds, _new, before, _now = rotated
    assert OA.verify_log_entry(before["entry"], run_object=ro)["seq"] == 1
    assert OA.verify_log_head(before["head"], run_object=ro)["seq"] == 1


def test_the_removed_validators_signature_makes_no_quorum_for_an_entry_or_head_dated_after_the_rotation(rotated):
    ro, seeds, _new, _before, now = rotated
    old3 = {v: seeds[v] for v in ("val-00", "val-01", "val-03")}
    for raw, verify in ((_entry(ro, old3, ts=now), OA.verify_log_entry), (_head(ro, old3, ts=now), OA.verify_log_head)):
        with pytest.raises(DynError) as exc:
            verify(raw, run_object=ro)
        assert "val-03" in str(exc.value) or "quorum" in str(exc.value), str(exc.value)


def test_the_rotated_set_signs_the_log_on(rotated):
    ro, _seeds, new_seeds, _before, now = rotated
    new3 = {v: new_seeds[v] for v in ("val-00", "val-02", "val-04")}
    assert OA.verify_log_entry(_entry(ro, new3, ts=now, seq=2), run_object=ro)["seq"] == 2
    assert OA.verify_log_head(_head(ro, new3, ts=now, seq=2), run_object=ro)["seq"] == 2


def test_without_rotation_sealed_nothing_reads_the_two_fields():
    ro, seeds, _op = _world()
    ro["validator_quorum"].pop("rotation")
    VS.forget_chains()
    three = {v: seeds[v] for v in ("val-00", "val-01", "val-03")}
    assert not VS.enabled(ro)
    assert OA.verify_log_entry(_entry(ro, three, ts=1), run_object=ro)["seq"] == 1       # any time: no rule reads it
    assert OA.verify_log_head(_head(ro, three, ts=1), run_object=ro)["seq"] == 1
