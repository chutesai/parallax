"""Regression tests for N3: operator reset and proven-cleared automatic reset for quarantine halt."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from mesh.data.canon_authority_state import (
    DEFAULT_QUARANTINE_WINDOW_MS,
    allocate_canon_range,
    record_corrupt_report,
)
from mesh.data.canon_stream import CanonFleetStream
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_exact_resume import _setup_cluster


def _trip_quarantine_breaker(auth, pids, tmp_path: Path, *, now_ms_ref: list[int]) -> None:
    """Trip the quarantine circuit breaker through real DataAuthority + etcd state."""
    from mesh.data.trainer import TrainerDataClient
    from tests.data.test_canon_dataserve import _LocalDataAuthorityTransport

    auth_ref = [auth]
    c0 = TrainerDataClient(
        pids[0], 1, auth.ro, auth.manifest, _LocalDataAuthorityTransport(auth_ref, pids[0], 1),
        lookup_range=lambda rid: auth.lookup_range(rid),
        state_path=tmp_path / "trip_c0.cbor",
    )
    c1 = TrainerDataClient(
        pids[1], 1, auth.ro, auth.manifest, _LocalDataAuthorityTransport(auth_ref, pids[1], 1),
        lookup_range=lambda rid: auth.lookup_range(rid),
        state_path=tmp_path / "trip_c1.cbor",
    )
    # Learner reports are never evidence: only the authority's own check of its corpus copy
    # quarantines. Here that check finds every reported block damaged (a failing disk).
    # 6 distinct quarantined blocks within the rolling window trips the default limit of 5.
    auth.manifest.verify_block_trusted = lambda _member, _block_idx: "corrupt"
    for i in range(6):
        c = (c0, c1)[i % 2]
        now_ms_ref[0] += 15_000
        g = c.issue()
        assert c.report_corrupt(g["range_id"], 0, reason=f"hash_mismatch_{i}").ok

    st = auth.canon_status()
    assert st["quarantine_halted"] is True, f"expected breaker tripped, got {st}"
    assert len(st["quarantined"]) == 6


def test_operator_reset_clears_quarantine_halt_and_logs_audit(tmp_path: Path, caplog):
    """Operator reset clears quarantine_halted atomically in etcd, logs audit event, and resumes grants."""
    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=24)
    try:
        auth = env["auth"]
        now_ms = [int(time.time() * 1000)]
        auth.clock = lambda: now_ms[0]
        _trip_quarantine_breaker(auth, env["pids"], tmp_path, now_ms_ref=now_ms)

        # While halted, issue is refused with REFUSED_STATE
        out_halted = auth.issue(env["pids"][0], 1, 9999)
        assert out_halted.status == D.REFUSED_STATE

        # Empty operator or reason must be refused
        bad = auth.reset_canon_quarantine_halt(operator="", reason="test")
        assert bad.status == D.REFUSED_BINDING
        bad2 = auth.reset_canon_quarantine_halt(operator="sre", reason="")
        assert bad2.status == D.REFUSED_BINDING

        # Operator reset (keeping known-bad blocks quarantined by default)
        with caplog.at_level(logging.WARNING, logger="mesh.data.canon_authority_state"):
            res = auth.reset_canon_quarantine_halt(
                operator="oncall-sre",
                reason="nas-checksum-verified",
                clear_quarantined=False,
            )
        assert res.ok, f"operator reset failed: {res}"
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "CANON_QUARANTINE_HALT_OPERATOR_RESET" in m and "operator=oncall-sre" in m and "nas-checksum-verified" in m
            for m in msgs
        ), f"missing operator reset audit log: {msgs}"

        st = auth.canon_status()
        assert st["quarantine_halted"] is False
        assert st["quarantines_in_window"] == 0
        assert len(st["quarantined"]) == 6, "known-bad blocks must stay quarantined unless clear_quarantined=True"
        assert st["last_quarantine_reset"]["mode"] == "operator"
        assert st["last_quarantine_reset"]["operator"] == "oncall-sre"

        # Grants resume cleanly after operator reset!
        out_ok = auth.issue(env["pids"][0], 1, 10000)
        assert out_ok.ok, f"grant failed after operator reset: {out_ok}"

        # Explicit clear_quarantined=True also clears quarantined list
        res2 = auth.reset_canon_quarantine_halt(
            operator="oncall-sre",
            reason="re-sealed-corpus",
            clear_quarantined=True,
        )
        assert res2.ok
        assert auth.canon_status()["quarantined"] == []
    finally:
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_auto_reset_requires_quiet_window_and_proven_clear_probe(tmp_path: Path, caplog):
    """Automatic reset MUST NOT clear on elapsed time alone or while the window is still active;
    it clears ONLY when the rolling window is completely quiet AND the active integrity probe passes.
    """
    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=24)
    try:
        auth = env["auth"]
        now_ms = [int(time.time() * 1000)]
        auth.clock = lambda: now_ms[0]
        _trip_quarantine_breaker(auth, env["pids"], tmp_path, now_ms_ref=now_ms)

        # 1. Window NOT expired -> MUST NOT even run probe or clear!
        probe_calls = {"n": 0}

        def _probe_pass(_sched):
            probe_calls["n"] += 1
            return True, "verified_merkle_sample_ok"

        out1 = auth.try_auto_reset_canon_quarantine_halt(probe_fn=_probe_pass)
        assert out1.status == D.REFUSED_STATE
        assert probe_calls["n"] == 0, "probe should not run before quiet window elapses"
        assert auth.canon_status()["quarantine_halted"] is True

        # 2. Advance past the entire rolling window, but probe FAILS -> MUST stay halted!
        now_ms[0] += DEFAULT_QUARANTINE_WINDOW_MS + 5_000

        def _probe_fail(_sched):
            probe_calls["n"] += 1
            return False, "sample block still failing merkle check"

        out2 = auth.try_auto_reset_canon_quarantine_halt(probe_fn=_probe_fail)
        assert out2.status == D.REFUSED_STATE
        assert probe_calls["n"] == 1
        assert auth.canon_status()["quarantine_halted"] is True

        # 3. Quiet window elapsed AND probe PASSES -> auto-reset clears halt with loud audit log!
        with caplog.at_level(logging.WARNING, logger="mesh.data.canon_authority_state"):
            out3 = auth.try_auto_reset_canon_quarantine_halt(probe_fn=_probe_pass)
        assert out3.ok, f"expected proven-cleared auto reset to succeed, got {out3}"
        assert probe_calls["n"] == 2
        st = auth.canon_status()
        assert st["quarantine_halted"] is False
        assert st["last_quarantine_reset"]["mode"] == "auto_proven_cleared"
        assert "verified_merkle_sample_ok" in st["last_quarantine_reset"]["reason"]
        assert len(st["quarantined"]) == 6, "auto-reset must preserve known-bad quarantined blocks"
        msgs = [r.getMessage() for r in caplog.records]
        assert any("CANON_QUARANTINE_HALT_AUTO_RESET" in m for m in msgs), f"missing auto reset log: {msgs}"

        # Grants resume cleanly!
        out_ok = auth.issue(env["pids"][0], 1, 20000)
        assert out_ok.ok, f"grant failed after auto reset: {out_ok}"
    finally:
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()
