"""Which run's certificates an outgoing gRPC channel accepts comes from the sealed run object when the
process holds one; the environment variable MESH_GRPC_TLS_RUN_GENESIS_ID is read only when it holds none.
Before, a variable that was set won over the sealed value on every outgoing channel, and an owner host
kept a value already in its environment over its run object's (found by reading the trusted paths for the
shape of the services archive pruning's defect; the other places found are listed in the status file)."""
from __future__ import annotations

import os

import pytest

from mesh.runtime.backbone import tls as T

SEALED = "ab" * 32
OTHER = "cd" * 32


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(T.ENV_GRPC_TLS_RUN_GENESIS_ID, raising=False)
    T.reset_sealed_transport_security()
    yield
    T.reset_sealed_transport_security()


def test_the_sealed_value_wins_over_the_environment(monkeypatch):
    T.set_sealed_transport_security({"run_genesis_id": SEALED, "transport_security": {"v": 1, "tls_required": True}})
    assert T.get_sealed_run_genesis_id() == bytes.fromhex(SEALED)
    monkeypatch.setenv(T.ENV_GRPC_TLS_RUN_GENESIS_ID, OTHER)
    assert T._normalize_run_genesis_bytes(T._run_genesis_id_for_channels()) == bytes.fromhex(SEALED)


def test_not_sealed_the_variable_is_read_as_before(monkeypatch):
    assert T._run_genesis_id_for_channels() is None
    monkeypatch.setenv(T.ENV_GRPC_TLS_RUN_GENESIS_ID, OTHER)
    assert T._normalize_run_genesis_bytes(T._run_genesis_id_for_channels()) == bytes.fromhex(OTHER)


def test_an_owner_host_sets_its_run_object_s_value_over_what_its_environment_held():
    import inspect

    from mesh.runtime import expert_owner_hosts as OH

    src = inspect.getsource(OH)
    assert 'os.environ["MESH_GRPC_TLS_RUN_GENESIS_ID"] = rgi_hex' in src
    assert 'os.environ.setdefault("MESH_GRPC_TLS_RUN_GENESIS_ID"' not in src
