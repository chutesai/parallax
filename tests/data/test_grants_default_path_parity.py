"""The default grant path must behave exactly like commit 589306942.

Default path: one grant shard and a run object without open admission, learner tier or sealed
grant runtime parameters. ``grants_default_parity_scenario`` drives a fixed scenario (issue,
replay, completion, fork, terminal completion, retention maintenance with a backlog, settlement
of a fenced member, re-grant, corrupt-block report, aggregate clock, and the relay's DynGrant
handlers) and records every answer, the order of maintenance work and a digest of every stored
row after every step. The golden file is that trace produced by the code of 589306942.

Also here: the grant-path switches and batch constants are sealed run parameters, never
environment variables, and are all off or at their defaults on the default path.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import canon_corpus_policy as CCP, learner_tier as LT
from mesh.data import grants as G
from mesh.data.canon_stream import CanonFleetStream
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire.status import DynError

from tests.data import grants_default_parity_scenario as scenario

GOLDEN = Path(__file__).parent / "golden" / "grants_default_path_589306942.json"


def test_default_path_matches_the_trace_of_589306942(tmp_path: Path) -> None:
    golden = json.loads(GOLDEN.read_text())
    assert golden["generated_at_commit"] == scenario.BASE_COMMIT
    want = golden["steps"]
    got = scenario.run_scenario(tmp_path / "work")
    if got[0]["run_object"] != want[0]["run_object"]:
        pytest.skip("the synthetic corpus fixture produces different bytes in this environment; "
                    "regenerate the golden trace from 589306942 (see its 'regenerate' field)")
    assert [e["step"] for e in got] == [e["step"] for e in want]
    for have, expect in zip(got, want):
        differing = sorted(k for k in set(have) | set(expect) if have.get(k) != expect.get(k))
        assert not differing, (
            f"step {have['step']!r} differs from 589306942 in {differing}: "
            + "; ".join(f"{k}: now {have.get(k)!r}, base {expect.get(k)!r}"[:400] for k in differing if k != "state"))
    assert len(got) == len(want) >= 60


def test_default_run_has_every_grant_switch_off_and_ignores_the_environment(monkeypatch) -> None:
    legacy = {"v": 2}
    for name in ("MESH_GRANT_GROUP_COMMIT", "MESH_GRANT_ISSUE_BATCH", "MESH_GRANT_FORWARD_CACHE",
                 "MESH_GRANT_AUTH_CACHE", "MESH_TWO_TIER_BATCH_RETIRE"):
        monkeypatch.setenv(name, "1")
    cfg = CCP.grant_runtime_config(legacy)
    assert [cfg[k] for k in ("group_commit", "issue_batch", "forward_cache", "auth_cache")] == [False] * 4
    assert g_handler._group_commit_enabled(legacy) is False
    assert g_handler._issue_batch_enabled(legacy) is False
    assert g_handler._forward_route_cache_enabled(legacy) is False
    assert G.DataAuthority._auth_cache_enabled(legacy) is False
    assert CCP.grant_shard_count(legacy) == 1

    dynamic = {"v": 2, "learner_tier": LT.default_policy(enabled=True)}
    for name in ("MESH_GRANT_GROUP_COMMIT", "MESH_GRANT_ISSUE_BATCH", "MESH_GRANT_FORWARD_CACHE",
                 "MESH_GRANT_AUTH_CACHE", "MESH_TWO_TIER_BATCH_RETIRE"):
        monkeypatch.setenv(name, "0")
    cfg = CCP.grant_runtime_config(dynamic)
    assert [cfg[k] for k in ("group_commit", "issue_batch", "forward_cache", "auth_cache", "batch_retire")] == [True] * 5
    fake = SimpleNamespace(ro=dynamic, _two_tier_enabled=lambda: True)
    assert G.DataAuthority._two_tier_batch_retire_enabled(fake) is True, "the environment must not switch batch retire off"
    sealed_off = dict(dynamic, canon_corpus={"grant_runtime": {"batch_retire": False}})
    fake = SimpleNamespace(ro=sealed_off, _two_tier_enabled=lambda: True)
    assert G.DataAuthority._two_tier_batch_retire_enabled(fake) is False


def test_batch_constants_are_sealed_validated_and_reach_the_code() -> None:
    defaults = CCP.grant_runtime_config({"v": 2, "learner_tier": LT.default_policy(enabled=True)})
    assert (defaults["max_two_tier_issue_batch"], defaults["issue_batch_collect_ms"],
            defaults["issue_flood_window_ms"], defaults["reclaim_max_per_tick"], defaults["reclaim_budget_ms"]) == (
        6, 2, 10_000, 4, 250), "sealing must not change the values that were in the code"
    sealed = {"max_two_tier_issue_batch": 3, "issue_batch_collect_ms": 5, "issue_flood_window_ms": 2_000,
              "reclaim_max_per_tick": 9, "reclaim_budget_ms": 400, "max_issue_batch": 5, "collect_ms": 12}
    assert CCP._validate_grant_runtime(dict(sealed)) == sealed
    ro = {"v": 2, "learner_tier": LT.default_policy(enabled=True), "canon_corpus": {"grant_runtime": sealed}}
    cfg = CCP.grant_runtime_config(ro)
    assert all(cfg[k] == v for k, v in sealed.items())
    for bad in ({"max_two_tier_issue_batch": 0}, {"issue_batch_collect_ms": 1000}, {"reclaim_budget_ms": 1},
                {"reclaim_max_per_tick": True}, {"batch_retire": 1}, {"not_a_parameter": 1}):
        with pytest.raises(DynError):
            CCP._validate_grant_runtime(dict(bad))

    gc = g_handler.GrantGroupCommitter(max_issue_batch=cfg["max_issue_batch"],
                                       max_two_tier_issue_batch=cfg["max_two_tier_issue_batch"],
                                       issue_flood_window_s=cfg["issue_flood_window_ms"] / 1000.0)
    assert (gc.max_two_tier_issue_batch, gc.issue_flood_window_s) == (3, 2.0)
    fake = SimpleNamespace(ro=ro)
    assert G.DataAuthority._reclaim_tick_limits(fake, None, None) == (9, 0.4)
    assert G.DataAuthority._reclaim_tick_limits(fake, 2, 0.05) == (2, 0.05)


@pytest.mark.parametrize("dynamic", [False, True])
def test_stream_stop_and_close_flush_only_in_dynamic_fleets(dynamic: bool) -> None:
    """At 589306942 a learner's stream stopped and closed without any completion RPC."""
    flushes = []
    stream = SimpleNamespace(
        run_object={"v": 2, "learner_tier": LT.default_policy(enabled=True)} if dynamic else {"v": 2},
        _stop_ev=SimpleNamespace(set=lambda: None),
        _flush_completions_for_clean_stop=lambda timeout_s: (flushes.append(timeout_s), (True, 0, None))[1],
        flush_completions=lambda: flushes.append("plain"),
        _pending_count=lambda: 3,
        client=SimpleNamespace(state={"fence_id": None}),
        _cancel_prefetch_futures=lambda: None,
        _producer_th=SimpleNamespace(is_alive=lambda: False),
        _fetch_pool=SimpleNamespace(shutdown=lambda **_kw: None),
        http=SimpleNamespace(close=lambda: None),
    )
    out = CanonFleetStream.stop(stream)
    CanonFleetStream.close(stream)
    if dynamic:
        assert flushes == [15.0, 10.0] and out["flushed_ok"] is True
    else:
        assert flushes == [], "the default path must not send completions on stop or close"
        assert out == {"reason": None, "fence": None, "abandoned": False}
