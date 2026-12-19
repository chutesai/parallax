"""The supervisor passes ``--recontact-relays`` to its sidecar only for a run whose join bundle
seals ``legacy_trunk_home.outage.relay_loss_wait_s``; at defaults the sidecar's command is the base one.

The sidecar's behaviour under the flag is tested with real sidecar processes in
``tests/dyn/test_participant_long_relay_absence.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mesh.node_supervisor import ranks, supervisor
from mesh.wire import envelope

BASE_ARGV_TAIL = ("--bootstrap", "/ip4/127.0.0.1/tcp/1/p2p/x", "--root-pub", "07" * 32)


@pytest.fixture()
def bundle(tmp_path, monkeypatch):
    trust = tmp_path / "bundle" / "trust"
    trust.mkdir(parents=True)
    (trust / "root.pub").write_bytes(bytes([7]) * 32)
    monkeypatch.setenv(ranks.ENV_TRUST_DIR, str(trust))
    return tmp_path / "bundle"


def _seal(bundle: Path, body: dict) -> None:
    (bundle / "run-object.cbor").write_bytes(envelope.sign("run-object", body, bytes([9]) * 32))


def _command(**extra):
    return ranks.participant_sidecar_command(
        binary=Path("/x/pxp2p"), volume=Path("/x/vol"), bootstrap="/ip4/127.0.0.1/tcp/1/p2p/x",
        ctl_port=4000, token=b"t" * 32, **extra)


def test_at_defaults_the_command_is_the_base_one(bundle):
    argv = _command().argv
    assert "--recontact-relays" not in argv
    assert argv[-4:] == BASE_ARGV_TAIL


def test_with_the_sealed_wait_the_flag_is_the_last_argument(bundle):
    argv = _command(recontact_relays=True).argv
    assert argv[-1] == "--recontact-relays"
    assert argv[:-1] == _command().argv


@pytest.mark.parametrize("body, expected", [
    ({"v": 2, "legacy_trunk_home": {"outage": {"relay_loss_wait_s": 600}}}, True),
    ({"v": 2, "legacy_trunk_home": {"outage": {"stall_alarm_s": 300}}}, False),
    ({"v": 2, "legacy_trunk_home": {}}, False),
    ({"v": 2}, False),
    ({"v": 2, "legacy_trunk_home": {"outage": {"relay_loss_wait_s": True}}}, False),
])
def test_the_bundle_run_object_decides(bundle, body, expected):
    _seal(bundle, body)
    assert supervisor._bundle_seals_relay_loss_wait() is expected


def test_a_missing_run_object_is_the_default(bundle):
    assert supervisor._bundle_seals_relay_loss_wait() is False
