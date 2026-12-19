"""Regression tests for H1: trunk Home.__init__ split across open-admission methods."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest import mock

import pytest

from mesh.runtime.backbone import trunk_transport as tt
from mesh.runtime.trunk_syncer import syncer as ts_mod
from ops.a1 import run_syncer_home as rsh


_EXPECTED_INIT_ATTRS = (
    "term",
    "_assignment_active",
    "_assignment_revision",
    "_assignment_next_poll",
    "_ever_held",
    "_mass_admitted",
    "_ack_next",
    "_ack_plan_sha256",
    "roster_ack",
)


def _make_minimal_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> rsh.Home:
    genesis_dir = tmp_path / "genesis"
    state_dir = tmp_path / "state"
    genesis_dir.mkdir()
    state_dir.mkdir()
    roster_file = tmp_path / "roster.json"
    roster_doc = {
        "schema": "trunk-roster-v1",
        "roster_epoch": 1,
        "members": [{"node_id": 1, "weight": 1.0, "owner": True}],
    }
    roster_file.write_text(json.dumps(roster_doc), encoding="utf-8")
    env = {
        "MESH_TRUNK_RUN_ID": "h1-test-run",
        "MESH_TRUNK_RELAYS": "127.0.0.1:9500",
        "MESH_TRUNK_SELF_RELAY": "127.0.0.1:9500",
        "MESH_TRUNK_GENESIS_DIR": str(genesis_dir),
        "MESH_TRUNK_SYNCER_ROSTER": str(roster_file),
        "MESH_TRUNK_STATE_DIR": str(state_dir),
        "MESH_TRUNK_FRAGMENTS": "1",
        "MESH_TRUNK_RUN_EPOCH": "1",
        "MESH_TRUNK_HOLDER_ID": "1",
        "MESH_TRUNK_CONTROL_TOKEN": "tok",
        "MESH_TRUNK_CLOSE_MARGIN_S": "1.0",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", raising=False)
    monkeypatch.delenv("MESH_OPEN_ADMISSION_RUN_OBJECT", raising=False)
    monkeypatch.delenv("MESH_TRUNK_RUN_OBJECT_PATH", raising=False)

    fake_transport = mock.MagicMock()
    fake_syncer = mock.MagicMock()
    fake_syncer.records.return_value = []
    fake_syncer.update_roster.return_value = 1.0
    fake_state = mock.MagicMock()
    fake_state.version = 0
    fake_state.digest = "0" * 64
    fake_state.dim = 4
    fake_state.dtype = "fp32"
    manifest = {
        "run_id": "h1-test-run",
        "run_epoch": 1,
        "fragments": 1,
        "block_size": 4096,
        "value_bits": 4,
    }

    monkeypatch.setattr(tt, "RelaySyncerTransport", lambda *a, **kw: fake_transport)
    monkeypatch.setattr(ts_mod, "TrunkSyncer", lambda *a, **kw: fake_syncer)
    monkeypatch.setattr(ts_mod, "syncer_config_from_env", lambda: mock.MagicMock(block_size=4096, value_bits=4))
    monkeypatch.setattr(rsh, "build_states", lambda *a, **kw: ({0: fake_state}, {0: 0}, {0: "genesis"}))
    monkeypatch.setattr(rsh.Home, "check_genesis_origin", staticmethod(lambda _m, _c: {"origin": "seed"}))
    monkeypatch.setattr(rsh.gm, "load_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(rsh.gm, "class_views_of", lambda *a, **kw: mock.MagicMock())
    monkeypatch.setattr(rsh.gm, "load_roster_doc", lambda _p: roster_doc)
    monkeypatch.setattr(
        rsh.gm,
        "roster_from_doc",
        lambda _d: ({1: mock.MagicMock(weight=1.0, owner=True)}, {1: 1.0}, 1),
    )
    monkeypatch.setattr(rsh.gm, "spare_ids_from_doc", lambda _d: frozenset())
    monkeypatch.setattr(rsh.gm, "load_bounds", lambda *a, **kw: mock.MagicMock())

    return rsh.Home(rsh.HomeConfig(), resume="never")


def test_home_init_sets_all_assignment_and_ack_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _make_minimal_home(tmp_path, monkeypatch)
    missing = [name for name in _EXPECTED_INIT_ATTRS if not hasattr(home, name)]
    assert missing == [], f"Home.__init__ missing attributes: {missing}"
    assert home.term is None
    assert home._assignment_active is None
    assert home._assignment_revision == -1
    assert home._assignment_next_poll == 0.0
    assert home._ever_held == set()
    assert home._mass_admitted == frozenset()
    assert home._ack_next == 0.0
    assert home._ack_plan_sha256 is None
    assert home.roster_ack == {}


def test_home_reload_files_succeeds_at_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _make_minimal_home(tmp_path, monkeypatch)
    out = home.reload_files()
    assert "roster_error" not in out, out
    assert out["roster"]["members"] == 1


def test_poll_open_admission_revocations_preserves_assignment_state() -> None:
    home = object.__new__(rsh.Home)
    home._lock = threading.RLock()
    home._oa_reader = mock.MagicMock()
    home._oa_reader.list_revoked_participants.return_value = []
    home._oa_store = mock.MagicMock()
    home._oa_part = mock.MagicMock()
    home._oa_evicted_nodes = set()
    home._last_oa_poll = 0.0

    sentinel_assignment = object()
    home.term = 42
    home._assignment_active = sentinel_assignment
    home._assignment_revision = 7
    home._assignment_next_poll = 123.0
    home._ever_held = {1, 2}
    home._mass_admitted = frozenset({1})
    home._ack_next = 99.0
    home._ack_plan_sha256 = "abc123"
    home.roster_ack = {"rows": {"1": "digest"}}

    home._poll_open_admission_revocations()

    assert home.term == 42
    assert home._assignment_active is sentinel_assignment
    assert home._assignment_revision == 7
    assert home._assignment_next_poll == 123.0
    assert home._ever_held == {1, 2}
    assert home._mass_admitted == frozenset({1})
    assert home._ack_next == 99.0
    assert home._ack_plan_sha256 == "abc123"
    assert home.roster_ack == {"rows": {"1": "digest"}}


def test_poll_open_admission_revocations_tolerates_minimal_instance() -> None:
    home = object.__new__(rsh.Home)
    home._poll_open_admission_revocations()
    assert home._check_auto_admit_node(1, 1) is None
