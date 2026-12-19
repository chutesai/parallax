"""The sealed operator key that resumes a halted trunk fragment: its policy rows, its validation, and the
launch tool's part (``legacy_trunk_home.halt_resume_pubkey``, finalize flag ``--trunk-halt-resume-pubkey``).

The key is a role of its own. The launch tool takes a public key (hex or a file) or generates a NEW key
pair; it refuses a key that is the run's root key, its control service key, its ceremony operator key or
a home key, and never derives one from the root seed. The run object's validation refuses a key that is
a home key (a run object does not hold the root key: the launch tool and every home compare with it).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import production_policy as PP, trunk_authority as TA
from mesh.wire.status import DynError

KEY = "halt_resume_pubkey"


def _pub() -> str:
    return bytes(SigningKey.generate().verify_key).hex()


def _run(**lth_extra) -> dict:
    home = _pub()
    lth = TA.lambda_profile_policy(run_id="main12-policy", relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
                                   home_pubkeys={"100": home}, router_family=False, run_epoch=0)
    lth.update(lth_extra)
    return {"trunk_authority": "legacy_home", "legacy_trunk_home": lth}


def test_the_policy_rows():
    row = PP.classify_key(f"legacy_trunk_home.{KEY}")
    assert row.policy_class in (PP.PolicyClass.ALLOWED, PP.PolicyClass.REQUIRED)
    assert "halted" in row.reason and "operator" in row.reason
    flag = PP.classify_key("flag.finalize.trunk_halt_resume_pubkey")
    assert flag.policy_class == PP.PolicyClass.ALLOWED
    assert KEY in TA._OPTIONAL_CONFIG_KEYS


def test_the_run_object_validation_takes_a_key_and_refuses_a_bad_one():
    good = _run(**{KEY: _pub()})
    assert TA.validate(good)[KEY] == good["legacy_trunk_home"][KEY]
    TA.validate(_run())                                           # absent: as before
    for bad in ("zz" * 32, "ab" * 16, "AB" * 32, 7, None, b"\x01" * 32):
        with pytest.raises(DynError, match=KEY):
            TA.validate(_run(**{KEY: bad}))


def test_a_run_object_whose_operator_key_is_a_home_key_is_refused():
    run = _run()
    home = run["legacy_trunk_home"]["home_pubkeys"]["100"]
    run["legacy_trunk_home"][KEY] = home
    with pytest.raises(DynError, match="home key"):
        TA.validate(run)


def test_the_operator_key_may_not_be_the_root_key_or_another_role_of_the_run():
    from mesh.runtime.trunk_syncer import halt_resume as HR

    root, control, op = (bytes(SigningKey.generate().verify_key) for _ in range(3))
    with pytest.raises(ValueError, match="root key"):
        HR.check_distinct(root, root_pubkey=root)
    with pytest.raises(ValueError, match="control service key"):
        HR.check_distinct(control, root_pubkey=root, other={"the control service key": control})
    HR.check_distinct(op, root_pubkey=root, home_pubkeys={"7": _pub()}, other={"the control service key": control})


# ---- the launch tool ---------------------------------------------------------------------------------

def _lc():
    from ops.launch.fine3 import launch_common as LC

    return LC


def _seeds() -> dict:
    return {name: bytes(SigningKey.generate()) for name in ("root", "control-service", "operator")}


def _apply(tmp_path, value, tmpl=None, seeds=None, production=False):
    LC = _lc()
    args = SimpleNamespace(trunk_halt_resume_pubkey=value, production=production)
    return LC._apply_trunk_halt_resume_pubkey(args, dict(tmpl or {}), work=tmp_path, seeds=seeds or _seeds())


def test_the_finalize_flag_exists_and_defaults_to_nothing(tmp_path):
    LC = _lc()
    fin = LC._build_arg_parser()._subparsers._group_actions[0].choices["finalize"]
    action = next(a for a in fin._actions if a.dest == "trunk_halt_resume_pubkey")
    assert action.default is None
    assert _apply(tmp_path, None) == {}                           # nothing asked: nothing sealed, nothing written
    assert not (tmp_path / "keys").exists()


def test_the_launch_tool_takes_a_public_key_as_hex_or_from_a_file(tmp_path):
    pub = _pub()
    assert _apply(tmp_path, pub) == {KEY: pub}
    f = tmp_path / "operator.pub"
    f.write_text(pub + "\n", encoding="utf-8")
    assert _apply(tmp_path, str(f)) == {KEY: pub}
    f.write_bytes(bytes.fromhex(pub))
    assert _apply(tmp_path, str(f)) == {KEY: pub}
    assert _apply(tmp_path, None, tmpl={KEY: pub}) == {KEY: pub}  # named by the template
    with pytest.raises(SystemExit, match="REFUSED_HALT_RESUME_KEY"):
        _apply(tmp_path, _pub(), tmpl={KEY: pub})                 # the command line and the template disagree
    for bad in ("zz" * 32, "ab" * 16, str(tmp_path / "no-such-file")):
        with pytest.raises(SystemExit, match="REFUSED_HALT_RESUME_KEY"):
            _apply(tmp_path, bad)


def test_the_launch_tool_generates_a_new_key_pair_and_never_reuses_a_seed_of_the_run(tmp_path):
    seeds = _seeds()
    out = _apply(tmp_path, "generate", seeds=seeds)
    seed_file = tmp_path / "keys" / "halt-resume-operator.seed"
    pub_file = tmp_path / "keys" / "halt-resume-operator.pub"
    seed = seed_file.read_bytes()
    assert len(seed) == 32 and seed not in seeds.values()
    assert (seed_file.stat().st_mode & 0o777) == 0o600
    assert bytes(SigningKey(seed).verify_key).hex() == out[KEY] == pub_file.read_text(encoding="utf-8").strip()
    # a second finalize of the same work directory keeps the key it made (it does not mint another one)
    assert _apply(tmp_path, "generate", seeds=seeds) == out


@pytest.mark.parametrize("role", ["root", "control-service", "operator"])
def test_the_launch_tool_refuses_an_operator_key_that_is_another_key_of_the_run(tmp_path, role):
    seeds = _seeds()
    same = bytes(SigningKey(seeds[role]).verify_key).hex()
    with pytest.raises(SystemExit, match="REFUSED_HALT_RESUME_KEY") as err:
        _apply(tmp_path, same, seeds=seeds)
    assert ("root key" in str(err.value)) == (role == "root")


def test_the_sealed_block_carries_the_key_only_when_named():
    LC = _lc()
    pub = _pub()
    assert KEY not in LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=3)
    assert LC._apply_sealed_trunk_scale_policy({}, {KEY: pub}, explicit_trunk_homes=None, n_homes=3)[KEY] == pub
