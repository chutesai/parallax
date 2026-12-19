"""D5 parity, live-control refusal and replay pins (CPU)."""
from dataclasses import replace
import json
import logging

import pytest
import torch

from mesh.runtime.lambda_seal import LambdaSealRefusal
from mesh.runtime.runtime_controls import parse_controls_text
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.outer import ControllerState, outer_step
from tests.runtime.test_runtime_controls import _merge, _syncer, _round, _write, _doc


@pytest.mark.parametrize('cls', ['rda', 'avg'])
@pytest.mark.parametrize('mode', ['control', 'candidate'])
def test_default_and_force_parity(monkeypatch, cls, mode):
    monkeypatch.delenv('MESH_OUTER_MOMENTUM_RULE', raising=False)
    cfg = replace(SyncerConfig.from_env(), memory_mode=mode)
    gated = replace(cfg, outer_momentum_rule='gated')
    forced = replace(cfg, outer_momentum_rule='force_apply_0.9_capped')
    # The exact document pushed on kappa, including its explicit unit cap.
    name = 'outer_momentum' if cls == 'rda' else 'outer_momentum_avg'
    kappa = parse_controls_text(json.dumps({'schema': 1, 'sequence': 1, 'entries': {
        name: {'mu': 0.9, 'force_apply': True, 'cap_mult': 1.0}}})).entries[name]
    for left, right, live in [(cfg, gated, None), (forced, cfg, kappa)]:
        u1 = u2 = torch.tensor([3., -2., 1., .5])
        c1 = c2 = ControllerState()
        for v, f in enumerate(([1., 2., 0., -1.], [-2., -1., 1., 0.], [0.]*4, [1., 0., 1., 1.]), 1):
            merge = _merge(torch.tensor(f), torch.tensor([.2]*4), cancelled=not any(f))
            a = outer_step(u1, merge, left, c1, version=v, cls=cls)
            b = outer_step(u2, merge, right, c2, version=v, cls=cls, controls=live)
            for key in ('D', 'D_exact', 'M', 'u_new', 'Dd_applied'):
                assert torch.equal(getattr(a, key), getattr(b, key)), key
            assert a.stats == b.stats
            if live is not None:
                assert a.stats['rc_cap_mult'] == 1.0
            assert a.s_debt == b.s_debt
            assert a.ctl_next.to_dict() == b.ctl_next.to_dict()
            u1, u2, c1, c2 = a.u_new, b.u_new, a.ctl_next, b.ctl_next


@pytest.mark.parametrize('value', ['bad', '', '0.9', 'force_apply'])
def test_invalid_rule_refused_at_startup(monkeypatch, value):
    monkeypatch.setenv('MESH_OUTER_MOMENTUM_RULE', value)
    with pytest.raises(LambdaSealRefusal, match='MESH_OUTER_MOMENTUM_RULE'):
        SyncerConfig.from_env()


@pytest.mark.parametrize('entry', [{'mu': .9}, {'floor': .5}, {'force_apply': True}, {'cap_mult': 2.}, {'reset': True}])
@pytest.mark.parametrize('name', ['outer_momentum', 'outer_momentum_avg'])
def test_seal_refuses_live_entry_run_continues(tmp_path, monkeypatch, caplog, entry, name):
    monkeypatch.setenv('MESH_LAMBDA_SEAL', '1')
    caplog.set_level(logging.WARNING)
    s, t, clock, _ = _syncer(tmp_path)
    _write(s.runtime_controls.controls_file, _doc(1, {name: entry}))
    rec = _round(s, t, clock)[0]
    assert 'outer_momentum_rule' not in rec.stats
    assert not any(k.startswith('rc.') for k in rec.stats)
    assert 'runtime_controls_refused=' + name in caplog.text
    assert s.state(0).version == rec.version


@pytest.mark.parametrize('sealed', [False, True])
@pytest.mark.parametrize('rule', ['gated', 'force_apply_0.9_capped'])
def test_rule_recorded_and_replay_ignores_current_rule(tmp_path, monkeypatch, sealed, rule):
    from mesh.runtime.trunk_syncer.syncer import replay
    from tests.runtime.test_trunk_syncer_s1a import fake_merge_class, fake_publish, fake_install
    monkeypatch.setenv('MESH_LAMBDA_SEAL', '1' if sealed else '0')
    s, t, clock, cfg = _syncer(tmp_path)
    legacy_env_digest = s.env_digest
    cfg = replace(cfg, outer_momentum_rule=rule)
    s.cfg = s.engine.cfg = cfg
    s._frag_cfg = {p: cfg for p in s.fragments}
    if sealed:
        _write(s.runtime_controls.controls_file, _doc(1, {'outer_momentum': {'mu': .2}}))
    rec = _round(s, t, clock)[0]
    from mesh.runtime.trunk_syncer.syncer import _config_dict
    if rule == 'gated':
        assert 'outer_momentum_rule' not in rec.stats
        assert 'outer_momentum_rule' not in _config_dict(cfg)
        assert rec.env_digest == legacy_env_digest
    else:
        assert rec.stats['outer_momentum_rule'] == 1.
        assert _config_dict(cfg)['outer_momentum_rule'] == rule
        assert rec.stats['rda.mu_max'] == .9
        assert rec.stats['avg.mu_max'] == .9
    _round(s, t, clock)
    for ck, payloads in t.checkpoints:
        st = replay(ck, payloads, list(s.records(0)), t.packets,
                    cfg=replace(cfg, outer_momentum_rule=(
                        'force_apply_0.9_capped' if rule == 'gated' else 'gated')), bounds=s.bounds,
                    merge_fn=fake_merge_class, publish_fn=fake_publish, install_fn=fake_install)
        assert st.digests() == s.state(0).digests()
        assert all(torch.equal(st.u[c], s.state(0).u[c]) for c in st.u)


def test_off_seal_live_override_still_applies(tmp_path, monkeypatch):
    monkeypatch.setenv('MESH_LAMBDA_SEAL', '0')
    s, t, clock, _ = _syncer(tmp_path)
    _write(s.runtime_controls.controls_file, _doc(1, {'outer_momentum': {'mu': .9, 'force_apply': True}}))
    rec = _round(s, t, clock)[0]
    assert rec.stats['rc.rda.mu'] == .9
    assert rec.stats['rc.rda.force'] == 1.


def test_refused_momentum_logged_once_and_absent_from_active(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv('MESH_LAMBDA_SEAL', '1')
    caplog.set_level(logging.WARNING)
    s, t, clock, _ = _syncer(tmp_path)
    entries = {'outer_momentum': {'mu': .9}, 'outer_momentum_avg': {'reset': True},
               'log': {'log_every': 2}}
    for sequence in (1, 2):
        _write(s.runtime_controls.controls_file, _doc(sequence, entries))
        for _ in range(3):
            _round(s, t, clock)
            for p in (0, 1, 2):
                assert s._outer_controls_for(p)[0] is None
        assert set(s.runtime_controls.active()) == {'log'}
        assert s.metrics['trunk_runtime_controls_active'] == 1.
        metrics = s.runtime_controls.step_metrics()
        assert metrics['runtime_controls.outer_momentum_active'] == 0.
        assert metrics['runtime_controls.outer_momentum_avg_active'] == 0.
    refusals = [r.message for r in caplog.records if 'runtime_controls_refused=' in r.message]
    assert len(refusals) == 4
    for sequence in (1, 2):
        for name in ('outer_momentum', 'outer_momentum_avg'):
            assert sum(f'runtime_controls_refused={name} sequence={sequence}:' in line for line in refusals) == 1
    applied = [json.loads(r.message.split('runtime_controls_applied=', 1)[1])
               for r in caplog.records if 'runtime_controls_applied=' in r.message]
    assert applied and all(set(row['active']) == {'log'} for row in applied)
