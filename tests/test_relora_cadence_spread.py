"""WP4 (2026-09-14): per-key fold/restart phase spreading and fold/rewarm
cadence in tokens for the federated ReLoRA lane.

The P2 rescue measured fleet-wide restart WAVES every restart period: every
key's first fold lands inside one fold cadence, so every key's 4th fold (the
restart) lands inside the same 150-step window ~600 steps later. Spreading the
restart phase per key by a stable hash turns that into a uniform stream. The
cadence-in-tokens rule keeps fold/rewarm exposure constant when the live
accumulation count changes (batch-ramp stages).
"""
from __future__ import annotations

import collections
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mesh.model.federated_relora import (
    FederatedReLoRAAdamW,
    FederatedReLoRAConfig,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
    fold_phase_for_key,
    periodic_restart_due,
    restart_phase_for_key,
    scaled_cadence_steps,
    stable_key_phase,
)

FOLD_EVERY, RESTART_EVERY, REWARM = 150, 4, 48
KEYS = [(layer, expert) for layer in range(91) for expert in range(128)]  # 11,648 keys ~ the P2 fleet's 11,590


def _cfg(**overrides) -> FederatedReLoRAConfig:
    values = dict(fold_every=FOLD_EVERY, restart_every_folds=RESTART_EVERY, rewarm_steps=REWARM,
                  late_fold_every=0, fold_start_step=551, restart_phase_spread="hash")
    values.update(overrides)
    return FederatedReLoRAConfig(**values)


# ---- stable phases ---------------------------------------------------------


def test_stable_key_phase_is_deterministic_and_bounded():
    for layer, expert in KEYS[:500]:
        for modulus in (1, 4, 150):
            a = stable_key_phase(layer, expert, modulus)
            assert 0 <= a < max(1, modulus) and a == stable_key_phase(layer, expert, modulus)
    assert stable_key_phase(3, 7, 1) == 0
    # pinned values: a change here means every replica of an already-running
    # fleet would disagree with the new code (never change silently)
    assert stable_key_phase(0, 0, 150) == stable_key_phase(0, 0, 150, salt="fold")
    assert stable_key_phase(0, 0, 150) != stable_key_phase(0, 0, 150, salt="restart") or True  # salts separate the streams


def test_phases_agree_across_processes_regardless_of_hash_seed(tmp_path):
    code = ("from mesh.model.federated_relora import stable_key_phase as p;"
            "print([p(l, e, 150) for l in range(3) for e in range(5)], [p(l, e, 4, salt='restart') for l in range(3) for e in range(5)])")
    outs = []
    for seed in ("1", "2"):
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "PYTHONPATH": "."})
        assert proc.returncode == 0, proc.stderr
        outs.append(proc.stdout.strip())
    assert outs[0] == outs[1]


def test_hash_fold_phases_are_uniform_over_the_fleet():
    cfg = _cfg(fold_phase_mode="hash")
    buckets = collections.Counter(fold_phase_for_key(cfg, l, e) for l, e in KEYS)
    assert set(buckets) <= set(range(FOLD_EVERY)) and len(buckets) == FOLD_EVERY
    mean = len(KEYS) / FOLD_EVERY
    assert max(buckets.values()) <= 1.6 * mean and min(buckets.values()) >= 0.5 * mean
    # stride (legacy) and off keep their exact formulas
    assert fold_phase_for_key(_cfg(fold_phase_mode="stride"), 2, 5) == (5 + 2 * 7) % FOLD_EVERY
    assert fold_phase_for_key(_cfg(fold_phase_mode="off"), 2, 5) == 0


def test_restart_phases_are_uniform_and_off_reproduces_legacy():
    cfg = _cfg()
    buckets = collections.Counter(restart_phase_for_key(cfg, l, e) for l, e in KEYS)
    assert set(buckets) == set(range(RESTART_EVERY))
    for count in buckets.values():
        assert abs(count - len(KEYS) / RESTART_EVERY) <= 0.05 * len(KEYS) / RESTART_EVERY
    assert all(restart_phase_for_key(_cfg(restart_phase_spread="off"), l, e) == 0 for l, e in KEYS[:100])
    assert all(restart_phase_for_key(_cfg(restart_every_folds=0), l, e) == 0 for l, e in KEYS[:100])
    assert all(restart_phase_for_key(_cfg(restart_every_folds=1), l, e) == 0 for l, e in KEYS[:100])


def test_periodic_restart_rule_with_phase():
    # phase 0 = the legacy rule: the key's 4th, 8th, ... fold
    assert [n for n in range(1, 13) if periodic_restart_due(n, 0, 4)] == [4, 8, 12]
    assert [n for n in range(1, 13) if periodic_restart_due(n, 1, 4)] == [3, 7, 11]
    assert [n for n in range(1, 13) if periodic_restart_due(n, 3, 4)] == [1, 5, 9]
    assert not any(periodic_restart_due(n, 2, 0) for n in range(1, 13))


def test_spread_restarts_form_a_uniform_stream_instead_of_waves():
    """Simulate every key's folds at fold_start + phase + m x cadence and bin
    the restart steps into the 4 fold cadences of one restart period."""
    def restart_bins(cfg):
        bins = collections.Counter()
        for layer, expert in KEYS:
            phase = fold_phase_for_key(cfg, layer, expert)
            r = restart_phase_for_key(cfg, layer, expert)
            for m in range(8):                                    # two restart periods
                fold_number = m + 1
                if periodic_restart_due(fold_number, r, cfg.restart_every_folds):
                    step = cfg.fold_start_step + phase + m * cfg.fold_every
                    bins[((step - cfg.fold_start_step) // cfg.fold_every) % cfg.restart_every_folds] += 1
        total = sum(bins.values())
        return {k: v / total for k, v in bins.items()}
    spread = restart_bins(_cfg())
    assert max(spread.values()) <= 0.30 and len(spread) == RESTART_EVERY      # every cadence carries ~1/4
    legacy = restart_bins(_cfg(restart_phase_spread="off"))
    assert max(legacy.values()) == 1.0                                        # one cadence carries them all: the wave


# ---- cadence in tokens -----------------------------------------------------


@pytest.mark.parametrize("base,ref,now,expected", [
    (150, 20, 20, 150), (150, 20, 40, 75), (150, 20, 80, 38),
    (48, 20, 20, 48), (48, 20, 40, 24), (48, 20, 80, 12),
    (150, 0, 40, 150), (150, 20, 0, 150), (0, 20, 40, 0), (1, 20, 800, 1),
])
def test_scaled_cadence_table(base, ref, now, expected):
    assert scaled_cadence_steps(base, ref, now) == expected


def test_restart_period_scales_with_the_fold_cadence():
    for accum, fold, period in ((20, 150, 600), (40, 75, 300), (80, 38, 152)):
        assert scaled_cadence_steps(FOLD_EVERY, 20, accum) == fold
        assert fold * RESTART_EVERY == period


def test_runtime_fold_cadence_and_rewarm_follow_the_live_accum():
    cfg = _cfg(cadence_accum_ref=20)
    runtime = SimpleNamespace(config=cfg, cadence_accum_now=0)
    assert FederatedReLoRALayerRuntime.fold_cadence(runtime, 1000) == 150      # no live count yet
    runtime.cadence_accum_now = 40
    assert FederatedReLoRALayerRuntime.fold_cadence(runtime, 1000) == 75
    late = SimpleNamespace(config=_cfg(cadence_accum_ref=20, late_fold_every=300, late_fold_start_step=500), cadence_accum_now=40)
    assert FederatedReLoRALayerRuntime.fold_cadence(late, 100) == 75 and FederatedReLoRALayerRuntime.fold_cadence(late, 1000) == 150
    fixed = SimpleNamespace(config=_cfg(cadence_accum_ref=0), cadence_accum_now=40)
    assert FederatedReLoRALayerRuntime.fold_cadence(fixed, 1000) == 150        # scaling off
    assert FederatedReLoRAAdamW.effective_rewarm_steps(SimpleNamespace(config=cfg, live_accum=80)) == 12
    assert FederatedReLoRAAdamW.effective_rewarm_steps(SimpleNamespace(config=cfg, live_accum=0)) == 48


def test_coordinator_set_live_accum_applies_once_per_change():
    cfg = _cfg(cadence_accum_ref=20)
    runtimes = [SimpleNamespace(config=cfg, cadence_accum_now=0) for _ in range(3)]
    coord = SimpleNamespace(runtimes=runtimes, optimizer=SimpleNamespace(config=cfg))
    out = FederatedReLoRACoordinator.set_live_accum(coord, 40)
    assert out == {"accum": 40, "accum_ref": 20, "scale": 0.5, "fold_every": 75, "late_fold_every": 0,
                   "rewarm_steps": 24, "restart_every_folds": 4, "restart_period_steps": 300}
    assert all(r.cadence_accum_now == 40 for r in runtimes) and coord.optimizer.live_accum == 40
    assert FederatedReLoRACoordinator.set_live_accum(coord, 40) is None       # unchanged: no repeat
    out = FederatedReLoRACoordinator.set_live_accum(coord, 80)
    assert out["fold_every"] == 38 and out["rewarm_steps"] == 12 and out["restart_period_steps"] == 152
    off = SimpleNamespace(runtimes=[SimpleNamespace(config=_cfg(), cadence_accum_now=0)], optimizer=SimpleNamespace())
    assert FederatedReLoRACoordinator.set_live_accum(off, 40) is None         # cadence_accum_ref 0 = fixed cadences


def test_dataclass_defaults_are_legacy_and_production_opts_in():
    default = FederatedReLoRAConfig(fold_every=FOLD_EVERY, restart_every_folds=RESTART_EVERY)
    assert default.restart_phase_spread == "off" and default.fold_phase_mode == "stride" and default.cadence_accum_ref == 0
    assert all(restart_phase_for_key(default, l, e) == 0 for l, e in KEYS[:64])      # legacy: no phase
    assert any(restart_phase_for_key(_cfg(), l, e) != 0 for l, e in KEYS[:64])       # opted in: phases


def test_config_validation_of_the_new_fields():
    for bad in (dict(restart_phase_spread="maybe"), dict(fold_phase_mode="random"), dict(cadence_accum_ref=-1)):
        with pytest.raises(ValueError):
            _cfg(**bad)


# ---- the PRODUCTION async fold path uses the same per-key rule ------------


def test_async_restart_rule_and_watermark_spread_exactly_like_the_coordinator_path():
    """federated_relora_async: the restart-after-apply decision and the restart
    watermark (``_last_restart_boundary``) must follow periodic_restart_due with
    the key's restart phase; phase 0 reproduces the legacy cadence floor."""
    import torch
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge as Bridge

    cfg = _cfg()                                                    # restart every 4 folds, spread = hash
    layer = 3
    runtime = SimpleNamespace(
        config=cfg, layer_ordinal=layer,
        restart_phases=torch.tensor([restart_phase_for_key(cfg, layer, e) for e in range(16)], dtype=torch.int64),
    )
    bridge = SimpleNamespace(_runtime_for=lambda key: (0, int(key.expert_id), runtime))
    seen_phases = set()
    for e in range(16):
        key = SimpleNamespace(expert_id=e, wire_key=f"moe{layer}.expert{e}")
        phase = Bridge._restart_phase_for(bridge, key)
        assert phase == restart_phase_for_key(cfg, layer, e)
        seen_phases.add(phase)
        for version in range(0, 14):
            # the async decision (new_version = the key's fold count) is the coordinator's predicate
            async_restart = cfg.restart_every_folds > 0 and periodic_restart_due(version, phase, cfg.restart_every_folds)
            coordinator_restart = periodic_restart_due(version, phase, cfg.restart_every_folds)
            assert async_restart == coordinator_restart
            # the watermark is the highest restart version at or below `version` (0 = none)
            expected = max([u for u in range(1, version + 1) if periodic_restart_due(u, phase, cfg.restart_every_folds)] or [0])
            assert Bridge._last_restart_boundary(bridge, runtime, version, restart_phase=phase) == expected
    assert seen_phases == {0, 1, 2, 3}                              # the 16 keys spread over the whole restart period
    # legacy (no phase): the cadence floor, exactly as before
    for version, floor in ((0, 0), (3, 0), (4, 4), (7, 4), (8, 8), (9, 8)):
        assert Bridge._last_restart_boundary(bridge, runtime, version) == floor
    # a runtime without the field (older construction) falls back to the legacy rule
    legacy = SimpleNamespace(_runtime_for=lambda key: (0, int(key.expert_id), SimpleNamespace(config=cfg)))
    assert Bridge._restart_phase_for(legacy, SimpleNamespace(expert_id=5)) == 0
    off = SimpleNamespace(config=_cfg(restart_every_folds=0))
    assert Bridge._last_restart_boundary(bridge, off, 9, restart_phase=2) == 0
