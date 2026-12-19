"""The frozen genesis baseline must not permanently disable candidate momentum."""
from dataclasses import replace
import json
import math

import pytest
import torch

from mesh.runtime.trunk_syncer.merge import CLS_RDA, MergeResult, SyncerConfig
from mesh.runtime.trunk_syncer.outer import ControllerState, outer_step
from mesh.runtime.trunk_syncer.successor import pins


def packet(rho, *, direction=1., density=.125):
    f = torch.tensor([direction, 0.])
    return MergeResult(cls=CLS_RDA, F=f, Qbar=f.clone(), Dd=torch.tensor([0., .4]),
                       cons=1., N=1., amp=1., mass=.95, rho=rho,
                       n_admitted=33, density=density)


def advance(cfg, sequence, *, restore_at=None):
    ctl, u, out = ControllerState(), torch.zeros(2), []
    for version, rho in enumerate(sequence, 1):
        s = outer_step(u, packet(rho), cfg, ctl, version=version, cls=CLS_RDA)
        ctl, u = s.ctl_next.commit(), s.u_new
        if version == restore_at:
            ctl = ControllerState.from_dict(json.loads(json.dumps(ctl.to_dict())))
            u = u.clone()
        # Conservation after ALL momentum/debt caps; no extra debt is destroyed.
        torch.testing.assert_close(s.Dd_applied + (1-s.s_debt)*s.merge.Dd, s.merge.Dd)
        torch.testing.assert_close(s.D, cfg.outer_lr*(s.merge.F+s.Dd_applied+s.M))
        assert float(s.M.norm()) <= s.stats['cap_mom_eff'] + 1e-6
        out.append(s)
    return out


def test_sustained_ef_buildup_recovers_bounded_momentum_without_resetting_velocity():
    cfg = SyncerConfig.from_env(pins('home'))
    assert cfg.r0_track_alpha == .1
    history = [1.]*16 + [5.]*64
    fixed = advance(replace(cfg, r0_track_alpha=0), history)
    tracked = advance(cfg, history)
    assert all(s.stats['M_norm'] == 0 for s in fixed[16:])
    # A sudden jump still closes the guard before it is observed into the EMA.
    assert tracked[16].stats['momentum_debt_blocked'] == 1
    assert tracked[16].stats['r0'] == 1
    assert tracked[-1].stats['M_norm'] > .1
    assert tracked[-1].stats['xs'] < .002
    assert tracked[-1].stats['momentum_to_fresh'] > 0


def test_restore_preserves_adaptive_state_and_replays_exactly():
    cfg = SyncerConfig.from_env(pins('home'))
    history = [1.]*16 + [5.]*64
    a, b = advance(cfg, history), advance(cfg, history, restore_at=40)
    for x, y in zip(a, b):
        assert x.stats == y.stats
        assert torch.equal(x.D, y.D) and torch.equal(x.u_new, y.u_new)


def test_tracking_does_not_bypass_direction_or_nonfinite_observation_guards():
    cfg = SyncerConfig.from_env(pins('home'))
    s = advance(cfg, [1.]*16 + [5.]*64)[-1]
    old = s.ctl_next.to_dict()
    reversed_step = outer_step(s.u_new, packet(5., direction=-1), cfg, s.ctl_next,
                               version=81, cls=CLS_RDA)
    assert reversed_step.stats['gate'] == 0 and reversed_step.stats['M_norm'] == 0
    undefined = outer_step(s.u_new, packet(math.nan), cfg, s.ctl_next,
                           version=81, cls=CLS_RDA)
    assert undefined.ctl_next.cls_state(CLS_RDA).stage(.125).r0 == s.ctl_next.cls_state(CLS_RDA).stage(.125).r0
    assert s.ctl_next.to_dict() == old  # candidate stepping did not mutate live state
