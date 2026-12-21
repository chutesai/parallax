"""Sealed scale profile scale_1k_v1: formulas, coherence, environment rules, kit flags."""
from __future__ import annotations

import argparse
import copy

import pytest

from mesh.control import scale_profile as SP
from mesh.control import update_guards as UG


def _spec(n: int) -> dict:
    spec = {
        "max_nodes": 2048,
        "open_admission": {"v": 1, "enabled": True, "max_nodes": 2048, "allow_zero_learners": True,
                           "class_limits": {"spark-gb10-128": 2048}},
        "canon_corpus": {"policy": {"blocks_per_grant": 4}},
        "legacy_trunk_home": {"n_fragments": 24},
    }
    return SP.apply_to_spec(spec, SP.PROFILE_SCALE_1K_V1, n)


def _run_object(n: int) -> dict:
    spec = _spec(n)
    ro = {k: copy.deepcopy(v) for k, v in spec.items() if k != "canon_corpus"}
    ro["canon_corpus"] = copy.deepcopy(spec["canon_corpus"]["policy"])
    ro["update_guards"] = UG.validate_policy(dict(ro["update_guards"]))
    return ro


@pytest.mark.parametrize(
    "n,relays,homes,replicas,shards,slots,workers,prep",
    [
        (128, 6, 6, 2, 1, 64, 128, 16),
        (256, 12, 12, 2, 2, 64, 128, 16),
        (512, 12, 12, 2, 3, 128, 256, 32),
        (1024, 12, 12, 3, 6, 256, 512, 64),
        (2048, 24, 12, 3, 12, 512, 1024, 64),
    ],
)
def test_derive_values_per_rung(n, relays, homes, replicas, shards, slots, workers, prep):
    b = SP.derive(SP.PROFILE_SCALE_1K_V1, n)
    assert (b["relays"], b["trunk_homes"], b["corpus_replicas"], b["grant_shards"]) == (relays, homes, replicas, shards)
    assert (b["relay_request_slots"], b["relay_request_workers"], b["relay_join_prep_slots"]) == (slots, workers, prep)
    assert b["proof_run"] is True and b["expert_profile"] == "base" and b["trunk_cadence"] == "main_default"
    assert 24 % b["trunk_homes"] == 0
    assert set(SP.SIZING_SOURCES) >= {"relays", "trunk_homes", "grant_shards", "relay_request_slots", "relay_request_workers"}


def test_block_values_cannot_be_edited():
    b = SP.derive(SP.PROFILE_SCALE_1K_V1, 1024)
    SP.validate(b)
    for key, bad in (("grant_shards", 1), ("relay_request_workers", 12), ("relays", 3), ("proof_run", False)):
        with pytest.raises(SP.ScaleProfileError):
            SP.validate({**b, key: bad})
    with pytest.raises(SP.ScaleProfileError):
        SP.validate({**b, "extra": 1})
    with pytest.raises(SP.ScaleProfileError):
        SP.derive("nope", 10)
    with pytest.raises(SP.ScaleProfileError):
        SP.derive(SP.PROFILE_SCALE_1K_V1, 0)


def test_profile_selects_every_block_coherently():
    ro = _run_object(1024)
    assert SP.coherence_errors(ro) == []
    assert ro["learner_tier"]["enabled"] is True and ro["learner_tier"]["allow_zero_learners"] is True
    assert ro["relay_tier_policy"]["classed_admission"] is True and ro["relay_tier_policy"]["relay_count"] == 12
    assert ro["canon_corpus"]["grant_shards"] == 6 and ro["canon_corpus"]["grant_runtime"]["group_commit"] is True
    assert ro["update_guards"]["profile"] == "public_v1"
    assert ro["open_admission"]["allow_zero_learners"] is True and ro["max_nodes"] == 2048
    for flag in SP.TRUNK_SCALE_FLAGS_SCALE_1K_V1:
        assert ro["legacy_trunk_home"][flag] is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda ro: ro.pop("learner_tier"),
        lambda ro: ro["relay_tier_policy"]["class_slots"].update(control=16),
        lambda ro: ro["canon_corpus"].update(grant_shards=1),
        lambda ro: ro["canon_corpus"].pop("grant_runtime"),
        lambda ro: ro.pop("update_guards"),
        lambda ro: ro["update_guards"].update(profile="custom"),
        lambda ro: ro["open_admission"].update(allow_zero_learners=False),
        lambda ro: ro["legacy_trunk_home"].update(fold_at_intake=False),
        lambda ro: ro.update(max_nodes=64),
    ],
)
def test_incoherent_run_object_is_refused(mutate):
    ro = _run_object(1024)
    mutate(ro)
    assert SP.coherence_errors(ro)
    with pytest.raises(SP.ScaleProfileError):
        SP.check_run_object(ro)


def test_absent_profile_is_inert():
    from mesh.control import production_policy as PP

    assert SP.optional({"learner_tier": {}}) is None
    assert SP.coherence_errors({"max_nodes": 5}) == []
    SP.check_run_object({})
    assert SP.role_env({}, "relay") == {}
    assert SP.sealed_relay_sizes({}) is None
    SP.enforce_process_env({}, "relay", {"MESH_DYN_MAX_CONCURRENCY": "7"})
    PP.enforce_no_proof_only_keys({}, where="test")


def test_schema_field_is_optional_and_checked():
    from mesh.control import schema as S

    assert "scale_profile" in S.V2_POLICY_INPUTS
    S._scale_profile_policy_check({})  # absent: nothing consulted
    ro = _run_object(512)
    S._scale_profile_policy_check(ro)
    ro["relay_tier_policy"]["relay_count"] = 3
    with pytest.raises(Exception):
        S._scale_profile_policy_check(ro)


def test_relay_environment_is_derived_and_enforced():
    ro = _run_object(1024)
    env = SP.role_env(ro, "relay")
    assert env == {"MESH_DYN_MAX_CONCURRENCY": "256", "MESH_SCALE_RELAY_SLOTS": "1", "MESH_DYN_JOIN_PREP_SLOTS": "64"}
    assert SP.sealed_relay_sizes(ro) == (512, 256)
    SP.enforce_process_env(ro, "relay", env)
    with pytest.raises(SP.ScaleProfileError):
        SP.enforce_process_env(ro, "relay", {**env, "MESH_DYN_MAX_CONCURRENCY": "16"})
    with pytest.raises(SP.ScaleProfileError):
        SP.enforce_process_env(ro, "relay", {})


def test_shell_environment_rules():
    assert SP.shell_environment_errors({"PATH": "/bin", "DYN_ETCD_BIN": "/x/etcd", "MESH_HOST_MEMORY_RECLAIM": "0"}) == []
    bad = SP.shell_environment_errors({"RELAY_WORKERS": "512", "MESH_DYN_MAX_CONCURRENCY": "256", "MESH_HOST_MEMORY_RECLAIM": "1"})
    assert len(bad) == 3
    scrubbed = SP.scrub_inherited({"RELAY_WORKERS": "512", "MESH_GRANT_PROFILE": "1", "HOME": "/h", "MESH_TRUNK_GENESIS_DIR": "/g"})
    assert scrubbed == {"HOME": "/h", "MESH_TRUNK_GENESIS_DIR": "/g"}


def test_classify_process_env_finds_unexplained():
    ro = _run_object(128)
    env = {**SP.role_env(ro, "relay"), "MESH_DYN_RUN_DIR": "/r", "MESH_EVL": "1", "MESH_GRANT_PROFILE": "1", "MESH_HOST_MEMORY_RECLAIM": "0"}
    doc = SP.classify_process_env(ro, "relay", env, launcher_constants={"MESH_EVL": "1"})
    assert doc["allow_listed"] == ["MESH_DYN_RUN_DIR"]
    assert doc["launcher_constant"] == {"MESH_EVL": "1"}
    assert set(doc["sealed_derived"]) == set(SP.role_env(ro, "relay"))
    assert list(doc["unexplained"]) == ["MESH_GRANT_PROFILE"]


def test_production_refuses_a_sealed_profile():
    from mesh.control import production_policy as PP

    ro = _run_object(128)
    with pytest.raises(PP.ProductionPolicyError, match="REFUSED_PROOF_RUN_PROFILE"):
        PP.enforce_no_proof_only_keys(ro, where="test")
    PP.enforce_run_object_policy(ro, production=False, where="test")


def _kit_args(**kw) -> argparse.Namespace:
    base = dict(profile=None, expected_learners=0, placement="spec_hosts", proof_run=False, production=False, relay_count=None,
                open_admission_max_nodes=0, open_admission_validators=0, validator_pubkey_json=["v0.json"],
                participants=None, reserve_participants="", trunk_homes=0, experimental_learner_tier=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_kit_flags_default_path_is_untouched():
    from ops.launch.fine3 import scale_profile_kit as K

    args = _kit_args()
    assert K.prepare_hook(args) is None
    assert args.relay_count is None and args.open_admission_max_nodes == 0
    assert K.canon_policy_kwargs(args) == {} and K.canon_policy_extra(args) == {} and K.prep_info_entry(args) == {}
    template = {"shape": "x"}
    assert K.finalize_hook(_kit_args(), template, {"participants": []}) is None
    assert template == {"shape": "x"}
    assert K.trunk_flags(None) == {}
    env: dict = {}
    assert K.relay_start({}, "12", env) == "12" and env == {}


def test_kit_flags_proof_run_and_production():
    from ops.launch.fine3 import scale_profile_kit as K

    with pytest.raises(SystemExit, match="REFUSED_PROOF_RUN_PROFILE"):
        K.prepare_hook(_kit_args(profile="scale_1k_v1", expected_learners=128))
    with pytest.raises(SystemExit, match="REFUSED_PROOF_RUN_PROFILE"):
        K.prepare_hook(_kit_args(profile="scale_1k_v1", expected_learners=128, proof_run=True, production=True))
    with pytest.raises(SystemExit, match="REFUSED_PROOF_RUN_FLAGS"):
        K.prepare_hook(_kit_args(proof_run=True))
    with pytest.raises(SystemExit, match="zero learners"):
        K.prepare_hook(_kit_args(profile="scale_1k_v1", expected_learners=128, proof_run=True, participants="a,b"))
    with pytest.raises(SystemExit, match="relay-count"):
        K.prepare_hook(_kit_args(profile="scale_1k_v1", expected_learners=128, proof_run=True, relay_count=3))

    args = _kit_args(profile="scale_1k_v1", expected_learners=1024, proof_run=True)
    block = K.prepare_hook(args)
    assert block == SP.derive("scale_1k_v1", 1024)
    assert args.relay_count == 12 and args.open_admission_max_nodes == 2048
    assert K.canon_policy_kwargs(args) == {"grant_shards": 6}
    assert K.canon_policy_extra(args)["grant_runtime"]["max_issue_batch"] == 32
    prep_info = {**K.prep_info_entry(args)}

    fin = _kit_args(profile="scale_1k_v1", expected_learners=1024, proof_run=True)
    template: dict = {"shape": "x"}
    assert K.finalize_hook(fin, template, prep_info) == block
    assert template["relay_tier_policy"]["relay_count"] == 12 and template["update_guards"]["profile"] == "public_v1"
    assert fin.trunk_homes == 12 and fin.experimental_learner_tier is True
    with pytest.raises(SystemExit, match="same --profile"):
        K.finalize_hook(_kit_args(), {"shape": "x"}, prep_info)
    with pytest.raises(SystemExit, match="same --profile"):
        K.finalize_hook(_kit_args(profile="scale_1k_v1", expected_learners=512, proof_run=True), {"shape": "x"}, prep_info)
    with pytest.raises(SystemExit, match="REFUSED_PROOF_RUN_PROFILE"):
        K.finalize_hook(_kit_args(profile="scale_1k_v1", expected_learners=1024, proof_run=True, production=True), {"shape": "x"}, prep_info)

    env: dict = {}
    ro = {"scale_profile": block}
    assert K.relay_start(ro, "12", env) == "512" and env["MESH_DYN_MAX_CONCURRENCY"] == "256"


def test_simulator_command_line_refuses_overrides_under_profile(capsys):
    from mesh.sim import __main__ as M

    for extra in (["--relays", "3"], ["--relay-workers", "512"], ["--grant-shards", "3"], ["--learner-tier"]):
        with pytest.raises(SystemExit):
            M.main(["run", "--profile", "scale_1k_v1", "--expected-learners", "8", "--proof-run", *extra])
    with pytest.raises(SystemExit):
        M.main(["run", "--profile", "scale_1k_v1", "--expected-learners", "8"])
    with pytest.raises(SystemExit):
        M.main(["run", "--proof-run"])


@pytest.mark.parametrize("name,omitted", sorted(SP.DIAGNOSTIC_OMITS.items()))
def test_diagnostic_variants_leave_out_exactly_one_block(name, omitted):
    spec = {"max_nodes": 2048, "open_admission": {"v": 1}, "canon_corpus": {"policy": {}}, "legacy_trunk_home": {}}
    SP.apply_to_spec(spec, name, 128)
    ro = {k: copy.deepcopy(v) for k, v in spec.items() if k != "canon_corpus"}
    ro["canon_corpus"] = copy.deepcopy(spec["canon_corpus"]["policy"])
    assert SP.coherence_errors(ro) == []
    full = _run_object(128)
    if omitted == "grant_runtime":
        assert "grant_runtime" not in ro["canon_corpus"] and "update_guards" in ro and "relay_tier_policy" in ro
        ro["canon_corpus"]["grant_runtime"] = full["canon_corpus"]["grant_runtime"]
    else:
        assert omitted not in ro
        ro[omitted] = full[omitted]
    assert SP.coherence_errors(ro)


def test_production_launcher_refuses_a_proof_run_object():
    import inspect

    from mesh.control import production_policy as PP
    from ops.launch.fine3 import launch_common as LC, production_launch as PL

    pl_src = inspect.getsource(PL.verify_signed_run_object)
    assert "enforce_run_object_policy" in pl_src and "enforce_no_proof_only_keys" in pl_src
    fin = inspect.getsource(LC._finalize_ceremony)
    assert "enforce_finalize_policy" in fin and "enforce_run_object_policy" in fin
    assert PP.classify_key("run.scale_profile").policy_class == PP.PolicyClass.PROOF_ONLY


def test_one_host_placement_is_sealed_and_changes_only_counts():
    spec_hosts = SP.derive(SP.PROFILE_SCALE_1K_V1, 1024)
    one = SP.derive(SP.PROFILE_SCALE_1K_V1, 1024, SP.PLACEMENT_ONE_HOST)
    assert spec_hosts["placement"] == "spec_hosts" and one["placement"] == "one_host"
    assert (one["relays"], one["trunk_homes"], one["corpus_replicas"]) == (6, 6, 1)
    diff = {k for k in one if one[k] != spec_hosts[k]}
    assert diff == {"placement", "relays", "trunk_homes", "corpus_replicas"}
    SP.validate(one)
    with pytest.raises(SP.ScaleProfileError):
        SP.validate({**one, "placement": "spec_hosts"})
    with pytest.raises(SP.ScaleProfileError):
        SP.derive(SP.PROFILE_SCALE_1K_V1, 8, "elsewhere")
    spec = {"max_nodes": 2048, "open_admission": {"v": 1}, "canon_corpus": {"policy": {}}, "legacy_trunk_home": {}}
    SP.apply_to_spec(spec, SP.PROFILE_SCALE_1K_V1, 512, SP.PLACEMENT_ONE_HOST)
    assert spec["relay_tier_policy"]["relay_count"] == 6 and spec["scale_profile"]["grant_shards"] == 3


def test_ceremony_spec_loader_carries_the_block():
    """The ceremony's spec loader copies only named optional keys; without this one the block
    was dropped and a run sealed the selected blocks but not the profile itself."""
    import inspect

    from ops.fleet.artifacts import ceremony

    assert '"scale_profile"' in inspect.getsource(ceremony._spec_for_cbor)
