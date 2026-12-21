"""No environment variable of a trusted process decides beside a sealed value (design ruling 4,
design ruling). Seven places were found by reading the trusted paths where one did; each has its scene
here: the sealed value with the contrary variable set, and the unsealed behaviour, which is unchanged.

(The eighth and ninth, the services archive pruning and the run genesis id of outgoing channels, have
their own files: tests/dyn/r0/test_sec6_b4_*.py, tests/runtime/test_sec6_b4b_*.py.)
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mesh.control import replay as R, trunk_authority as TA
from mesh.runtime.backbone import tls as T
from mesh.runtime.backbone.dyn_relay import config as RC, runtime as RT
from mesh.runtime.backbone.server import BackboneServicer
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.backbone.trunk_auth import RelayTrunkAuthVerifier
from mesh.runtime.backbone.trunk_home import TrunkHome

RELAYS = ["127.0.0.1:19901", "127.0.0.1:19902"]


# 1. the relay's blob collection (the store, and the heads service)
def test_blob_collection_a_sealed_policy_decides(tmp_path, monkeypatch):
    store = BackboneStore(str(tmp_path / "bb.sqlite"))
    try:
        monkeypatch.setenv("MESH_RELAY_BLOB_GC", "0")
        store.set_sealed_blob_gc(True)
        assert store._relay_blob_gc_enabled() is True               # the variable switched it off before
        monkeypatch.setenv("MESH_RELAY_BLOB_GC", "1")
        store.set_sealed_blob_gc(False)
        assert store._relay_blob_gc_enabled() is False
        store.set_sealed_blob_gc(None)                              # nothing sealed: the variable, as before
        assert store._relay_blob_gc_enabled() is True
        monkeypatch.setenv("MESH_RELAY_BLOB_GC", "0")
        assert store._relay_blob_gc_enabled() is False
    finally:
        store.close()
    sealed = {"relay_tier_policy": {"v": 1}}
    monkeypatch.setenv("MESH_RELAY_BLOB_GC", "0")
    assert RT.head_blob_gc_enabled(sealed) is True and RT.head_blob_gc_enabled({}) is False
    monkeypatch.setenv("MESH_RELAY_BLOB_GC", "1")
    assert RT.head_blob_gc_enabled({}) is True and RT.head_blob_gc_enabled(None) is True


# 2. the relay's registered home keys and control key
def test_trunk_auth_the_sealed_home_keys_win_over_the_file(tmp_path):
    sealed_home, file_home, sealed_ctrl, file_ctrl = "11" * 32, "22" * 32, bytes([3]) * 32, "44" * 32
    path = tmp_path / "trunk_auth.json"
    path.write_text(json.dumps({"require_auth": True, "control_service_pubkey_hex": file_ctrl,
                                "home_pubkeys": {"100": file_home}, "admitted_nodes": {"7": "55" * 32}}))
    env = {"MESH_TRUNK_AUTH_FILE": str(path)}
    ro = {"trunk_authority": "legacy_home", "legacy_trunk_home": {"v": 1, "home_pubkeys": {"100": sealed_home}}}
    v = RelayTrunkAuthVerifier.from_env_or_policy(
        env=env, dyn_runtime=SimpleNamespace(ro=ro, control_pubkey=sealed_ctrl, learner_verifier=None))
    assert v.home_pubkeys == {100: bytes.fromhex(sealed_home)} and v.control_service_pubkey == sealed_ctrl
    assert 7 in v.admitted_nodes                                    # what no run object seals still comes from the file
    # a run object that seals no home keys, or no run object: the file, as before
    for rt in (SimpleNamespace(ro={"legacy_trunk_home": {"v": 1}}, control_pubkey=None, learner_verifier=None), None):
        v = RelayTrunkAuthVerifier.from_env_or_policy(env=env, dyn_runtime=rt)
        assert v.home_pubkeys == {100: bytes.fromhex(file_home)} and v.control_service_pubkey == bytes.fromhex(file_ctrl)


# 3. client certificates on a port only trusted nodes dial
def test_mtls_control_sealed_decides_on_a_trusted_port(monkeypatch):
    T.reset_sealed_transport_security()
    try:
        monkeypatch.setenv(T.ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH, "0")
        assert T.require_client_auth_on_server(trusted_peers_only=True) is False        # nothing sealed: the variable
        T.set_sealed_transport_security({"transport_security": {"v": 1, "tls_required": True, "mtls_control": True}})
        assert T.require_client_auth_on_server(trusted_peers_only=True) is True         # the variable said no
        assert T.require_client_auth_on_server(trusted_peers_only=False) is False       # a learner's port: not what the key seals
        T.set_sealed_transport_security({"transport_security": {"v": 1, "tls_required": True, "mtls_control": False}})
        assert T.require_client_auth_on_server(trusted_peers_only=True) is False
        monkeypatch.setenv(T.ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH, "1")                     # it can add the requirement
        assert T.require_client_auth_on_server(trusted_peers_only=True) is True
        assert T.require_client_auth_on_server(trusted_peers_only=False) is True
    finally:
        T.reset_sealed_transport_security()
    import inspect

    from mesh.control import relay_validator_service as RVS
    src = inspect.getsource(RVS)
    assert "require_client_auth_on_server(trusted_peers_only=True)" in src and "trusted_peers_only=True,\n" in src


# 4. the relay's admission slots
def test_admission_slots_sealed_are_not_raised_and_open_admission_is_not_switched_off(monkeypatch):
    monkeypatch.setenv("MESH_DYN_MAX_CONCURRENCY", "512")
    monkeypatch.setenv("MESH_SCALE_RELAY_SLOTS", "0")
    open_run = {"open_admission": {"v": 1}}
    assert RC.scale_relay_slots_enabled(open_run) is True           # the variable switched the scaling off before
    assert RC.admission_slots({**open_run, "admission_slots": 32}) == 32       # sealed: not raised to 512
    assert RC.admission_slots(open_run) == 512                      # not sealed: the variable raises the default, as before
    assert RC.scale_relay_slots_enabled({}) is False and RC.admission_slots({}) == RC.S1_ADMISSION_SLOTS
    monkeypatch.setenv("MESH_SCALE_RELAY_SLOTS", "1")
    assert RC.scale_relay_slots_enabled({}) is True and RC.admission_slots({}) == 512
    assert RC.admission_slots({"admission_slots": 24}) == 24


# 5 and 6. the relay's trunk home: replication under seats, and the values it read as variables only
def _home(tmp_path, sealed_env=None):
    store = BackboneStore(str(tmp_path / "bb.sqlite"))
    return store, TrunkHome(store=store, relays=RELAYS, self_relay=RELAYS[0], sealed_env=sealed_env)


def test_trunk_home_sealed_settings_win_over_the_environment(tmp_path, monkeypatch):
    for name, value in (("MESH_TRUNK_KEEP_ABSOLUTES", "99"), ("MESH_TRUNK_KEEP_CHECKPOINTS", "98"),
                        ("MESH_TRUNK_HOME_MAX_PENDING_ENVELOPES", "97"), ("MESH_TRUNK_HOME_MAX_PENDING_BYTES", "96"),
                        ("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", "95"), ("MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND", "94"),
                        ("MESH_TRUNK_DYNAMIC_HOMES", "0"), ("MESH_TRUNK_ENVELOPE_REPLICATE", "0")):
        monkeypatch.setenv(name, value)
    lth = {"v": 1, "relay_keep_absolutes": 3, "relay_keep_checkpoints": 4, "max_pending_envelopes": 5, "max_pending_bytes": 6,
           "max_inc_per_learner_round": 7, "max_bytes_per_learner_round": 8, "dynamic_homes": True, "relay_offer_copies": True}
    sealed_env = BackboneServicer._sealed_trunk_home_env({"legacy_trunk_home": lth})
    store, home = _home(tmp_path, sealed_env)
    try:
        assert (home.keep_absolutes, home.keep_checkpoints, home.max_pending_envelopes, home.max_pending_bytes,
                home.max_inc_per_learner_round, home.max_bytes_per_learner_round) == (3, 4, 5, 6, 7, 8)
        assert home._dynamic_homes_enabled is True and home._envelope_repl_enabled is True
    finally:
        store.close()
    # nothing sealed: the variables, as before
    assert BackboneServicer._sealed_trunk_home_env({"legacy_trunk_home": {"v": 1}}) == {}
    assert BackboneServicer._sealed_trunk_home_env(None) == {}
    store, home = _home(tmp_path / "plain")
    try:
        assert (home.keep_absolutes, home.keep_checkpoints, home.max_pending_envelopes, home.max_inc_per_learner_round) == (99, 98, 97, 95)
        assert home._dynamic_homes_enabled is False and home._envelope_repl_enabled is False
    finally:
        store.close()


def test_sealed_seats_replicate_offers_whatever_the_environment_says(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_TRUNK_ENVELOPE_REPLICATE", "0")        # switched the replication off before
    directory = SimpleNamespace(_store=object(), run_object={"legacy_trunk_home": {"v": 1}})
    store, home = _home(tmp_path)
    try:
        assert home._envelope_repl_enabled is False
        home.attach_seats(directory, "relay-a")
        assert home._envelope_repl_enabled is True
    finally:
        store.close()
    # only a SEALED relay_offer_copies of no keeps it off
    sealed_env = BackboneServicer._sealed_trunk_home_env({"legacy_trunk_home": {"v": 1, "relay_offer_copies": False}})
    assert sealed_env == {"MESH_TRUNK_ENVELOPE_REPLICATE": "0"}
    store, home = _home(tmp_path / "off", sealed_env)
    try:
        home.attach_seats(directory, "relay-a")
        assert home._envelope_repl_enabled is False
    finally:
        store.close()


# 7. the grants archive's retention
def test_the_grants_archive_is_pruned_with_the_sealed_retention(monkeypatch):
    """The grants archive's pruning (its own switch, `enabled_fn`) read the retention variable alone,
    beside a sealed retention. Both archives now ask the one function, in which the sealed value wins."""
    asked = []
    real = R._services_archive_prune_retain

    class _Stop(Exception):
        pass

    def spy():
        asked.append(real())
        raise _Stop

    monkeypatch.setenv("MESH_SERVICES_ARCHIVE_PRUNE_RETAIN_REVS", "100000000")
    monkeypatch.setattr(R, "_services_archive_prune_retain", spy)
    R.set_sealed_archive_prune(400)
    try:
        with pytest.raises(_Stop):
            R.prune_housekeeping_archive(object(), SimpleNamespace(key=lambda s: s), guard=None,
                                         is_housekeeping=lambda q: True, enabled_fn=lambda: True)
        R.set_sealed_archive_prune(None)
        with pytest.raises(_Stop):
            R.prune_housekeeping_archive(object(), SimpleNamespace(key=lambda s: s), guard=None,
                                         is_housekeeping=lambda q: True, enabled_fn=lambda: True)
        assert asked == [400, 100000000], asked            # sealed; then not sealed: the variable, as before
    finally:
        R.set_sealed_archive_prune(None)
