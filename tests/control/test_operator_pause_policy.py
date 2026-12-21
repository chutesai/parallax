"""The sealed key ``legacy_trunk_home.operator_pause``: its policy row, its validation, how the launch tool
seals it, and that the learner is told (design: ops/launch/fine3/OPERATOR_PAUSE.md)."""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import production_policy as PP, trunk_authority as TA
from mesh.wire.status import DynError

KEY = "operator_pause"


def _pub() -> str:
    return bytes(SigningKey.generate().verify_key).hex()


def _run(**lth_extra) -> dict:
    lth = TA.lambda_profile_policy(run_id="ops-pause-policy", relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
                                   home_pubkeys={"100": _pub()}, router_family=False, run_epoch=0)
    lth.update(lth_extra)
    return {"trunk_authority": "legacy_home", "legacy_trunk_home": lth}


def test_the_policy_row_is_allowed_and_says_what_it_does():
    row = PP.classify_key(f"legacy_trunk_home.{KEY}")
    assert row.policy_class == PP.PolicyClass.ALLOWED
    assert "pause" in row.reason and "halt_resume_pubkey" in row.reason and "checkers" in row.reason
    assert KEY in TA._OPTIONAL_CONFIG_KEYS


def test_the_run_object_takes_true_beside_the_operator_key_and_nothing_else():
    good = _run(**{KEY: True, "halt_resume_pubkey": _pub()})
    assert TA.validate(good)[KEY] is True
    assert KEY not in TA.validate(_run(halt_resume_pubkey=_pub()))          # absent: as before
    with pytest.raises(DynError, match="halt_resume_pubkey"):
        TA.validate(_run(**{KEY: True}))                                     # no operator key: nobody could pause
    for bad in (False, 1, "true", None, {"max_hold_s": 60}):
        with pytest.raises(DynError, match=KEY):
            TA.validate(_run(**{KEY: bad, "halt_resume_pubkey": _pub()}))


def test_the_learner_gets_the_key_from_the_validated_policy():
    from mesh.runtime import legacy_trunk_binding as B

    op_pub = _pub()
    policy = TA.validate(_run(**{KEY: True, "halt_resume_pubkey": op_pub}))
    assert B._operator_pause_learner_fields(policy) == {"operator_pause_pubkey": bytes.fromhex(op_pub),
                                                        "operator_pause_run_id": "ops-pause-policy"}
    assert B._operator_pause_learner_fields(TA.validate(_run(halt_resume_pubkey=op_pub))) == {}
    assert B._operator_pause_learner_fields(TA.validate(_run())) == {}


def test_the_finalize_flag_seals_it_and_production_does_not_refuse_it():
    from ops.launch.fine3 import launch_common as LC

    assert LC._parse_trunk_home_flag(KEY) == {KEY: True}
    with pytest.raises(SystemExit):
        LC._parse_trunk_home_flag(f"{KEY}=0")
    assert KEY in LC._TRANSPORT_FLAG_KEYS and KEY not in LC._PROOF_ONLY_TRANSPORT_FLAG_KEYS
