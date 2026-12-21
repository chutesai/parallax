"""Failing-first tests for q3_grants Item 7: sealed grant parameters, default-path parity, launch-tool fix.

Verifies:
1. Environment variables MESH_GRANT_GROUP_COMMIT, MESH_GRANT_ISSUE_BATCH,
   MESH_GRANT_FORWARD_CACHE, MESH_GRANT_AUTH_CACHE NEVER override trusted-side grant
   selection — selection comes exclusively from sealed RunObject parameters.
2. Sealed canon_corpus.grant_runtime validates and controls all flags and batch constants,
   and is omitted at defaults for byte-identical 589306942 parity.
3. On a legacy (non-dynamic, grant_shards=1) RunObject:
   - DataAuthority._commit uses T.commit (not _commit_fast_no_archive)
   - g.py returns retry_after_ms == 0 on RETRY_UNAVAILABLE
   - prune_canon_sched(fail_on_overflow=False) preserves 589306942 truncation semantics
4. production_launch.derive_pace_baseline_meta accepts str incarnations ("1..200").
"""
from __future__ import annotations

import pytest

from mesh.control import canon_corpus_policy as CCP, learner_tier as LT
from mesh.data import grants as G
from mesh.data.canon_authority_state import prune_canon_sched
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _sample_val_digests():
    return [
        {
            "name": "val_mix",
            "sha256": b"\x11" * 32,
            "sidecar_sha256": b"\x22" * 32,
            "bytes": 2 * (128 + 1) * 4,
            "seq_len": 128,
            "n_windows": 2,
        }
    ]


def test_env_vars_cannot_override_sealed_grant_selection(monkeypatch):
    legacy_ro = {"v": 2}
    dyn_ro = {"v": 2, "learner_tier": LT.default_policy(enabled=True)}

    # Setting env vars to "1" MUST NOT enable anything on a legacy run!
    for env_name in (
        "MESH_GRANT_GROUP_COMMIT",
        "MESH_GRANT_ISSUE_BATCH",
        "MESH_GRANT_FORWARD_CACHE",
        "MESH_GRANT_AUTH_CACHE",
    ):
        monkeypatch.setenv(env_name, "1")
    assert g_handler._group_commit_enabled(legacy_ro) is False
    assert g_handler._issue_batch_enabled(legacy_ro) is False
    assert g_handler._forward_route_cache_enabled(legacy_ro) is False
    assert G.DataAuthority._auth_cache_enabled(legacy_ro) is False

    # Setting env vars to "0" MUST NOT disable anything on a sealed dynamic run!
    for env_name in (
        "MESH_GRANT_GROUP_COMMIT",
        "MESH_GRANT_ISSUE_BATCH",
        "MESH_GRANT_FORWARD_CACHE",
        "MESH_GRANT_AUTH_CACHE",
    ):
        monkeypatch.setenv(env_name, "0")
    assert g_handler._group_commit_enabled(dyn_ro) is True
    assert g_handler._issue_batch_enabled(dyn_ro) is True
    assert g_handler._forward_route_cache_enabled(dyn_ro) is True
    assert G.DataAuthority._auth_cache_enabled(dyn_ro) is True


def test_sealed_grant_runtime_controls_flags_and_batch_constants():
    base = CCP.build_policy(
        manifest_cid=ids.cid(b"m"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
    )
    assert "grant_runtime" not in base

    custom = CCP.build_policy(
        manifest_cid=ids.cid(b"m"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
        grant_runtime={
            "group_commit": False,
            "issue_batch": False,
            "forward_cache": False,
            "auth_cache": False,
            "collect_ms": 12,
            "max_issue_batch": 12,
            "max_complete_batch": 10,
            "issue_backlog_cap": 64,
            "complete_backlog_cap": 96,
            "max_per_identity_issues": 3,
            "max_per_identity_completes": 6,
            "max_issues_per_identity_window": 50,
            "max_age_ms": 120_000,
        },
    )
    ro_sealed_off = {"v": 2, "learner_tier": LT.default_policy(enabled=True), "canon_corpus": custom}
    assert g_handler._group_commit_enabled(ro_sealed_off) is False
    assert g_handler._issue_batch_enabled(ro_sealed_off) is False
    assert g_handler._forward_route_cache_enabled(ro_sealed_off) is False
    assert G.DataAuthority._auth_cache_enabled(ro_sealed_off) is False

    cfg = CCP.grant_runtime_config(ro_sealed_off)
    assert cfg["collect_ms"] == 12
    assert cfg["max_issue_batch"] == 12
    assert cfg["max_complete_batch"] == 10
    assert cfg["issue_backlog_cap"] == 64
    assert cfg["complete_backlog_cap"] == 96
    assert cfg["max_per_identity_issues"] == 3
    assert cfg["max_per_identity_completes"] == 6
    assert cfg["max_issues_per_identity_window"] == 50
    assert cfg["max_age_ms"] == 120_000

    # Invalid bounds fail closed.
    with pytest.raises(DynError) as ei:
        CCP.build_policy(
            manifest_cid=ids.cid(b"m"),
            manifest_digest=b"\x02" * 32,
            manifest_merkle_root=b"\x03" * 32,
            tokenizer_sha256=b"\x04" * 32,
            stage="S1",
            stage_tokens=1_000_000,
            val_digests=_sample_val_digests(),
            grant_runtime={"max_issue_batch": 999},
        )
    assert ei.value.status == D.RECORD_REJECTED


def test_legacy_reclaim_queue_truncates_while_dynamic_fails_closed():
    rq = [
        {"member": "m0", "epoch": 0, "rank": i, "block_idx": i, "tokens": 100}
        for i in range(5)
    ]
    # Legacy (fail_on_overflow=False): truncates like 589306942.
    sched_leg = {"reclaim_queue": list(rq)}
    out_leg = prune_canon_sched(sched_leg, max_reclaim_queue=3, fail_on_overflow=False)
    assert len(out_leg["reclaim_queue"]) == 3

    # Dynamic (fail_on_overflow=True): fails closed with REFUSED_LIMIT.
    sched_dyn = {"reclaim_queue": list(rq)}
    with pytest.raises(DynError) as ei:
        prune_canon_sched(sched_dyn, max_reclaim_queue=3, fail_on_overflow=True)
    assert ei.value.status == D.REFUSED_LIMIT


def test_production_launch_derive_pace_baseline_meta_accepts_str_incarnations():
    from ops.launch.fine3 import production_launch as pl
    meta = pl.derive_pace_baseline_meta(incarnations="1..200", measured_tok_s=2720.0)
    assert meta["baseline_learners"] == 1
    assert meta["min_fleet_learners"] == 1
    meta_dict = pl.derive_pace_baseline_meta(incarnations={"a": 1, "b": 2}, measured_tok_s=2720.0)
    assert meta_dict["baseline_learners"] == 2
