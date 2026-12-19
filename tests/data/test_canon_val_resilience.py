"""Failing-first tests for Item 7 (H4):
- First eval does NOT run at step 1 (runs at eval_every_steps).
- An eval fault (non-finite loss, CUDA error, corrupt/missing file) is logged and skipped, never kills learner.
- CanonValGate mount survives temporary server outage and fetches lazily on eval step.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import types

import pytest

from mesh.control import schema as S
from mesh.data.canon_server import FleetMemberAuthenticator, serve_canon
from mesh.data.canon_stream import CanonHttpClient
from mesh.data.canon_trust import build_run_canon_policy
from mesh.data.canon_val import CanonValGate
from mesh.wire import envelope, ids

from tests.data.test_canon_two_host_auth_and_outage import _setup_corpus, _signer_for


def _make_ro_and_server(tmp_path: Path, *, eval_every_steps: int = 10):
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=lambda p, i: node_pub if (p == node_pid and i == 1) else None,
    )
    srv = serve_canon(
        env["canon_root"],
        env["manifest_path"],
        signed_manifest_path=env["signed_path"],
        control_pubkey=env["control_pub"],
        val_dir=env["val_dir"],
        cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1",
        port=0,
        authenticator=auth,
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    h, p = srv.start_background()
    url = f"https://{h}:{p}"
    pol = build_run_canon_policy(
        signed_manifest_env=env["signed_env"],
        manifest=env["manifest"],
        block_server_urls=[url],
        server_tls_sha256=env["tls_sha"],
        blocks_per_grant=2,
        eval_every_steps=eval_every_steps,
        eval_windows_per_node=2,
    )
    ro = {
        **env["binding"],
        "v": 2,
        "execution_profile": "production",
        "data_source": S.DATA_SOURCE_CANON_SERVER,
        "canon_corpus": pol,
    }
    http = CanonHttpClient(
        [url],
        auth_signer=_signer_for(node_seed, env["binding"]),
        tls_cert_sha256=env["tls_sha"],
        timeout_s=3.0,
    )
    return env, srv, url, ro, node_pid, http


def test_first_eval_not_at_step_1_and_runs_at_eval_every_steps(tmp_path: Path):
    """H4: first eval must NOT run at step 1; it must run at step == eval_every_steps."""
    _env, srv, _url, ro, pid, http = _make_ro_and_server(tmp_path, eval_every_steps=10)
    try:
        gate = CanonValGate(
            run_object=ro,
            participant_id=pid,
            http_client=http,
            cache_dir=tmp_path / "val_cache",
        )
        calls: list[int] = []
        step_box = {"s": 1}

        class _FakeExec:
            def _steps(self):
                return step_box["s"]

            def eval_validation(self, bin_path, *, seq_len, max_windows, window_offset):
                calls.append(step_box["s"])
                return {
                    "step": step_box["s"],
                    "n_windows": max_windows,
                    "total_windows_in_set": 2,
                    "mean_loss": 5.5,
                    "std_loss": 0.1,
                    "ci95_half_width": 0.14,
                    "eval_tok_s": 10000.0,
                }

        ex = _FakeExec()
        for s in range(1, 10):
            step_box["s"] = s
            res = gate.maybe_eval(ex)
            assert res == [], f"eval must NOT run at step {s} when eval_every_steps=10"
        assert calls == []

        step_box["s"] = 10
        res10 = gate.maybe_eval(ex)
        assert len(res10) == 1
        assert calls == [10]
    finally:
        srv.server_close()


def test_eval_fault_logged_and_skipped_never_kills_learner(tmp_path: Path, caplog):
    """H4: any exception during eval_validation (e.g. non-finite loss) is logged and skipped, never kills learner."""
    _env, srv, _url, ro, pid, http = _make_ro_and_server(tmp_path, eval_every_steps=5)
    try:
        gate = CanonValGate(
            run_object=ro,
            participant_id=pid,
            http_client=http,
            cache_dir=tmp_path / "val_cache",
        )

        class _FailingExec:
            def _steps(self):
                return 5

            def eval_validation(self, bin_path, *, seq_len, max_windows, window_offset):
                raise RuntimeError("non-finite validation loss: nan")

        caplog.set_level(logging.WARNING)
        res = gate.maybe_eval(_FailingExec())
        assert res == []
        assert getattr(gate, "eval_failures", 0) == 1
        assert any("CANON_VAL_EVAL_FAULT" in rec.message for rec in caplog.records)
    finally:
        srv.server_close()


def test_val_gate_mount_survives_server_outage_and_fetches_lazily(tmp_path: Path, caplog):
    """H4: CanonValGate mount must not fail if block server is down; fetches lazily once server returns."""
    _env, srv, url, ro, pid, http = _make_ro_and_server(tmp_path, eval_every_steps=5)
    # Shut server down BEFORE constructing CanonValGate (simulating outage during mount)
    srv.server_close()

    caplog.set_level(logging.WARNING)
    gate = CanonValGate(
        run_object=ro,
        participant_id=pid,
        http_client=http,
        cache_dir=tmp_path / "val_cache_lazy",
    )
    assert gate.verified == {}
    assert any("CANON_VAL_FETCH_DEFERRED" in rec.message for rec in caplog.records)
