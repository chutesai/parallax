"""Regression for the independent review's permanent cold-start exclusion."""
from tests.runtime import test_trunk_syncer_s1a as h
from mesh.runtime.trunk_syncer.syncer import restore_state


def test_staggered_fleet_admits_every_node_and_keeps_qualification_on_home_restart(tmp_path):
    lc = h.loop_cfg(deadline_participation=True, live_seed_roster=True,
                    grace_gamma=.5, close_budget='period', close_margin_s=20., step_s_init=8.)
    s, t, clock, cfg = h.build(lc=lc, state_dir=str(tmp_path))
    s.start()
    for iteration in range(6):
        opened, version = s.clock(0).opened_at, s.head(0)[0]
        clock.t = opened + 180.
        for node in (1, 2, 3):
            h.send(s, t, node, version=version, step_s=8.)
        assert s.tick() == []
        clock.t = opened + 200.
        h.send(s, t, 4, version=version, step_s=8.)
        records = s.tick()
        if not records:
            clock.t = opened + s.clock(0).period_s
            records = s.tick()
        assert len(records) == 1
        assert {r.node_id for r in records[0].accepted()} == {1, 2, 3, 4}
        if iteration == 2:
            s.checkpoint_now(0)
            checkpoint, payloads = t.checkpoints[-1]
            st = restore_state(checkpoint, payloads)
            s, t, clock, cfg = h.build(lc=lc, cfg=cfg, states={0: st}, clock=clock,
                                      state_dir=str(tmp_path))
            assert all(s._participation[0, node].eligible for node in (1, 2, 3, 4))
            s.start()
    assert s.metrics.get('trunk_refused:stale_version', 0.) == 0.
    assert all(s._participation[0, node].eligible for node in (1, 2, 3, 4))


def test_declared_late_joiner_after_seed_horizon_can_earn_participation():
    lc = h.loop_cfg(deadline_participation=True, live_seed_roster=True,
                    grace_gamma=.5, close_budget='period', close_margin_s=20., step_s_init=8.)
    s, t, clock, _ = h.build(lc=lc)
    s.start()
    for iteration in range(8):
        opened, version = s.clock(0).opened_at, s.head(0)[0]
        clock.t = opened + 180.
        for node in (1, 2, 3): h.send(s, t, node, version=version, step_s=8.)
        assert not s.tick()
        clock.t = opened + 200.
        if iteration >= 6:
            if iteration == 6:
                assert 4 not in s._live_roster(0, clock())
            h.send(s, t, 4, version=version, step_s=8.)
        rows = s.tick()
        if not rows:
            clock.t = opened + s.clock(0).period_s
            rows = s.tick()
        assert len(rows) == 1
        if iteration >= 6: assert 4 in {r.node_id for r in rows[0].accepted()}
    assert s._participation[0, 4].eligible
