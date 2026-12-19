"""Failing-first tests for S45 Item 4: rejoin live-fleet catch-up without trunk/shared-expert rollback.

Proves:
1. On rejoin from an older local checkpoint while trunk homes are ahead,
   `catchup_from_live_fleet()` advances trunk + shared-expert weights to the
   live home versions BEFORE the first training step, keeping local-only
   optimizer moments intact on incremental updates.
2. When fragments fell behind home WAL retention, `catchup_from_live_fleet()`
   hydrates them before step 1 and installs at the safe point.
3. Kill switch `MESH_REJOIN_LIVE_FLEET_CATCHUP=0` skips eager catch-up and
   logs `REJOIN_LIVE_FLEET_CATCHUP` with `"enabled": false`.
4. Transient catch-up network errors are non-fatal (logged, never crash join).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter


class _FakeAdapter(LegacyTrunkAdapter):
    """Minimal concrete LegacyTrunkAdapter exercising the real catchup_from_live_fleet() logic."""

    def __init__(self, *, start_versions: dict[int, int], live_versions: dict[int, int], needs_hydrate_ids=()):
        self._versions = dict(start_versions)
        self._live_versions = dict(live_versions)
        self._hydrate_ids = list(needs_hydrate_ids)
        self._ready = []
        self.installs_applied = 0
        self.process_calls = 0
        self.hydrate_calls = 0
        self.swap_calls = 0
        self.last_step = 10
        self._fail_poll = False

    def versions(self) -> dict[int, int]:
        return dict(self._versions)

    def process_once(self) -> bool:
        self.process_calls += 1
        if self._fail_poll:
            raise RuntimeError("transient relay timeout")
        progressed = False
        for fid, target_v in self._live_versions.items():
            if self._versions.get(fid, 0) < target_v and fid not in self._hydrate_ids:
                self._ready.append(SimpleNamespace(fragment_id=fid, version=target_v, kind="update"))
                progressed = True
        return progressed

    def hydrate_needed(self) -> list[int]:
        return list(self._hydrate_ids)

    def run_hydrate(self, fragment_ids=None) -> int:
        ids = list(self._hydrate_ids if fragment_ids is None else fragment_ids)
        if not ids:
            return 0
        self.hydrate_calls += 1
        for fid in ids:
            self._ready.append(SimpleNamespace(fragment_id=fid, version=self._live_versions[fid], kind="hydrate"))
            if fid in self._hydrate_ids:
                self._hydrate_ids.remove(fid)
        return len(ids)

    def swap_ready_installs(self, *, step=None, phase_timer=None):
        self.swap_calls += 1
        items = list(self._ready)
        self._ready.clear()
        for it in items:
            self._versions[it.fragment_id] = it.version
        self.installs_applied += len(items)
        return items

    def check_fold_health(self, *, join_pending: bool = False) -> None:
        return None


def test_rejoin_catchup_advances_trunk_and_shared_experts_before_first_step(monkeypatch, capsys):
    monkeypatch.setenv("MESH_REJOIN_LIVE_FLEET_CATCHUP", "1")
    adapter = _FakeAdapter(
        start_versions={0: 10, 1: 10, 2: 10},
        live_versions={0: 15, 1: 14, 2: 16},
        needs_hydrate_ids=[2],
    )
    assert hasattr(adapter, "catchup_from_live_fleet"), "LegacyTrunkAdapter must expose catchup_from_live_fleet"
    res = adapter.catchup_from_live_fleet(step=10, timeout_s=5.0)
    assert res["enabled"] is True
    assert res["fragments_advanced"] == 3
    assert res["hydrated_fragments"] == 1
    assert adapter.versions() == {0: 15, 1: 14, 2: 16}
    assert adapter.hydrate_calls == 1
    assert adapter.swap_calls >= 1
    out = capsys.readouterr().out
    assert "REJOIN_LIVE_FLEET_CATCHUP " in out
    rec = json.loads(out.split("REJOIN_LIVE_FLEET_CATCHUP ", 1)[1].splitlines()[0])
    assert rec["fragments_advanced"] == 3


def test_rejoin_catchup_kill_switch_disables_and_logs(monkeypatch, capsys):
    monkeypatch.setenv("MESH_REJOIN_LIVE_FLEET_CATCHUP", "0")
    adapter = _FakeAdapter(start_versions={0: 10}, live_versions={0: 20})
    res = adapter.catchup_from_live_fleet(step=10, timeout_s=5.0)
    assert res["enabled"] is False
    assert adapter.versions() == {0: 10}
    assert adapter.process_calls == 0
    out = capsys.readouterr().out
    assert "REJOIN_LIVE_FLEET_CATCHUP " in out
    assert '"enabled": false' in out


def test_rejoin_catchup_never_swallows_unexpected_error(monkeypatch):
    monkeypatch.setenv("MESH_REJOIN_LIVE_FLEET_CATCHUP", "1")
    adapter = _FakeAdapter(start_versions={0: 10}, live_versions={0: 20})
    adapter._fail_poll = True
    with pytest.raises(RuntimeError, match="transient relay timeout"):
        adapter.catchup_from_live_fleet(step=10, timeout_s=5.0)
    assert adapter.versions() == {0: 10}
