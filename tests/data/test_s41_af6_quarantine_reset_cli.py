"""Failing-first tests for Review A F6 (N3):
Operator CLI subcommands in ops/launch/fine3/launch_common.py:
- canon-quarantine-status
- reset-canon-quarantine-halt
- auto-reset-canon-quarantine-halt
exercised against a real etcd cluster + real DataAuthority election.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from mesh.control import schema as S
from mesh.wire import envelope
from ops.launch.fine3 import launch_common
from tests.data.test_canon_exact_resume import _setup_cluster
from tests.data.test_canon_quarantine_reset import _trip_quarantine_breaker

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH_COMMON = REPO_ROOT / "ops" / "launch" / "fine3" / "launch_common.py"


def _write_work_dir_from_cluster(tmp_path: Path, env: dict) -> Path:
    import hashlib
    work = tmp_path / "work"
    (work / "run").mkdir(parents=True)
    (work / "keys").mkdir(parents=True)
    (work / "canon_stage").mkdir(parents=True)

    # The work directory's run object is signed by the run's control key, as a real one is: the launch tool
    # verifies the file against keys/control-service.pub since the launch policy merge (a file signed by any
    # other key is refused, REFUSED_UNTRUSTED_RUN_OBJECT). The seed is the shared fixture's (_setup_cluster).
    control_seed = hashlib.sha256(b"ctrl-exact-resume").digest()
    ctrl_pub = env["control_pub"]
    assert envelope.pubkey_of_seed(control_seed) == ctrl_pub
    ro_body = S.RUN_OBJECTS.encode(env["ro"])
    ro_env = envelope.sign("run-object", ro_body, control_seed)
    (work / "run" / "run-object.cbor").write_bytes(ro_env)
    (work / "keys" / "control-service.pub").write_bytes(ctrl_pub)
    signed_manifest_path = work / "canon_stage" / "canon-manifest.cbor"
    signed_manifest_path.write_bytes(env["ms"].raw)

    store = env["store"]
    cid = getattr(store, "cluster_id", None)
    (work / "etcd_info.json").write_text(
        json.dumps({
            "endpoints": list(store.endpoints),
            **({"cluster_id_hex": format(int(cid), "x")} if cid is not None else {}),
        }),
        encoding="utf-8",
    )
    (work / "cluster_info.json").write_text(
        json.dumps({
            "run_dir": str(work / "run"),
            "binding": S.binding_of(env["ro"]),
            "canon_corpus": {
                "canon_root": str(env["ms"]._size_lookup.canon_root),
                "signed_manifest_path": str(signed_manifest_path),
                "cidx_cache_dir": str(env["ms"]._size_lookup.cidx_cache_dir),
            },
        }),
        encoding="utf-8",
    )
    return work


def test_af6_quarantine_status_and_operator_reset_cli_against_live_etcd(tmp_path: Path):
    assert hasattr(launch_common, "canon_quarantine_status")
    assert hasattr(launch_common, "reset_canon_quarantine_halt")
    assert hasattr(launch_common, "auto_reset_canon_quarantine_halt")

    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=24)
    try:
        auth = env["auth"]
        now_ms = [int(time.time() * 1000)]
        auth.clock = lambda: now_ms[0]
        _trip_quarantine_breaker(auth, env["pids"], tmp_path, now_ms_ref=now_ms)
        work = _write_work_dir_from_cluster(tmp_path, env)

        # 1. CLI status reports tripped breaker
        cp_st = subprocess.run(
            [sys.executable, str(LAUNCH_COMMON), "canon-quarantine-status", "--work-dir", str(work)],
            capture_output=True, text=True,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
        assert cp_st.returncode == 0, f"stderr={cp_st.stderr}\nstdout={cp_st.stdout}"
        st_data = json.loads(cp_st.stdout)
        assert st_data["quarantine_halted"] is True
        assert len(st_data["quarantined"]) == 6

        # 2. CLI operator reset clears breaker atomically against live etcd
        cp_rst = subprocess.run(
            [
                sys.executable, str(LAUNCH_COMMON), "reset-canon-quarantine-halt",
                "--work-dir", str(work),
                "--operator", "oncall-sre",
                "--reason", "nas-integrity-verified",
            ],
            capture_output=True, text=True,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
        assert cp_rst.returncode == 0, f"stderr={cp_rst.stderr}\nstdout={cp_rst.stdout}"
        rst_data = json.loads(cp_rst.stdout)
        assert rst_data["ok"] is True
        assert rst_data["status"]["quarantine_halted"] is False
        assert len(rst_data["status"]["quarantined"]) == 6

        # Grants immediately resume on the live DataAuthority!
        out_ok = auth.issue(env["pids"][0], 1, 10000)
        assert out_ok.ok, f"grant failed after CLI operator reset: {out_ok}"
    finally:
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_af6_auto_reset_canon_quarantine_halt_against_live_etcd(tmp_path: Path):
    """auto_reset_canon_quarantine_halt clears a tripped breaker after quiet window + verified probe."""
    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=24)
    try:
        auth = env["auth"]
        now_ms = [int(time.time() * 1000)]
        auth.clock = lambda: now_ms[0]
        _trip_quarantine_breaker(auth, env["pids"], tmp_path, now_ms_ref=now_ms)
        work = _write_work_dir_from_cluster(tmp_path, env)
        assert auth.canon_status()["quarantine_halted"] is True

        # Quiet window NOT elapsed -> refused without clearing
        res_early = launch_common.auto_reset_canon_quarantine_halt(
            work,
            probe_fn=lambda _sched: (True, "verified_real_block_fetch"),
            quarantine_window_ms=3_600_000,
            clock=lambda: now_ms[0] + 5_000,
        )
        assert res_early["ok"] is False
        assert res_early["status"]["quarantine_halted"] is True

        # Quiet window elapsed + verified probe -> clears atomically and resumes grants!
        res_auto = launch_common.auto_reset_canon_quarantine_halt(
            work,
            probe_fn=lambda _sched: (True, "verified_real_block_fetch"),
            quarantine_window_ms=1,
            clock=lambda: now_ms[0] + 60_000,
        )
        assert res_auto["ok"] is True
        assert res_auto["status"]["quarantine_halted"] is False
        out_ok = auth.issue(env["pids"][0], 1, 10000)
        assert out_ok.ok, f"grant failed after auto-reset: {out_ok}"
    finally:
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()
