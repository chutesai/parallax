"""Regression test: RunObject legacy_trunk_home schema validation must stay torch-free.

pxp2p runs ``mesh.discovery.records --schema-worker`` under a 3-second deadline
(``pxp2p/src/parallax_node.rs``). Importing ``mesh.runtime.trunk_syncer.successor``
during ``trunk_authority.validate`` pulls in ``.merge`` -> ``torch`` (~1.8-4.5s
cold import under host VFS cache pressure), causing sidecar startup to fail with
``RETRY_UNAVAILABLE: pxp2p: local closure schema`` and bloating every schema
worker by ~250 MB RSS.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from mesh.control import trunk_authority
from mesh.runtime.trunk_syncer import successor
from mesh.wire.status import DynError


REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_run(profile: str = "eight-bee-successor-v4") -> dict:
    return {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "run-test",
            "relays": ["127.0.0.1:18000"],
            "successor_profile": profile,
        },
    }


def test_valid_successor_profiles_match_successor_module():
    expected = (
        successor.PROFILE,
        successor.LEGACY_PROFILE_V3,
        successor.LEGACY_PROFILE_V2,
    )
    assert tuple(trunk_authority.VALID_SUCCESSOR_PROFILES) == expected
    for name in expected:
        assert successor.profile_tables(name) is not None


def test_validate_rejects_unknown_profile():
    with pytest.raises(DynError, match="unknown legacy_trunk_home.successor_profile"):
        trunk_authority.validate(_sample_run("nonexistent-profile-v99"))


def test_validate_does_not_import_torch():
    code = (
        "import sys; "
        "from mesh.control.trunk_authority import validate; "
        "validate({"
        "'trunk_authority': 'legacy_home', "
        "'legacy_trunk_home': {"
        "'v': 1, 'run_id': 'run-test', 'relays': ['127.0.0.1:18000'], "
        "'successor_profile': 'eight-bee-successor-v4'"
        "}}); "
        "assert 'torch' not in sys.modules, 'torch was imported during schema validation'; "
        "assert 'mesh.runtime.trunk_syncer.merge' not in sys.modules, 'merge was imported'; "
        "print('TORCH_FREE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "TORCH_FREE_OK" in proc.stdout


def test_source_schemas_and_staging_do_not_import_torch():
    code = (
        "import sys; "
        "from mesh.discovery import source_schemas; "
        "from mesh.runtime import native_faa_round_staging; "
        "assert native_faa_round_staging.STAGED is not None; "
        "assert 'torch' not in sys.modules, 'torch was imported via native_faa_round_staging'; "
        "assert 'mesh.runtime.async_canonical_faa' not in sys.modules, 'async_canonical_faa was imported'; "
        "print('STAGING_TORCH_FREE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "STAGING_TORCH_FREE_OK" in proc.stdout
