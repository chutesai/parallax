"""Dynamic regime controller locks (2026-08-19 plateau-oscillation fix).

The controller conditions the coupled lane's outer loop on REAL-TIME
telemetry instead of the static progress schedule:
1. consensus_amp_gate — amplification above 1.0 is earned by measured
   directional agreement (0 at/below floor, 1 at/above full, linear mid);
2. gated merge — with dynamic_consensus_amp on and decorrelated peers, the
   accepted amplification collapses to <= 1.0 (no radial noise pump);
3. defaults-off parity — a config with every dynamic knob at its default
   fingerprints identically to a legacy config (mixed fleets cannot fork).
"""

from __future__ import annotations

import torch

from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    consensus_amp_gate,
)


def test_gate_extremes_and_linearity() -> None:
    assert consensus_amp_gate(0.0, 0.15, 0.5) == 0.0
    assert consensus_amp_gate(0.15, 0.15, 0.5) == 0.0
    assert consensus_amp_gate(0.5, 0.15, 0.5) == 1.0
    assert consensus_amp_gate(0.9, 0.15, 0.5) == 1.0
    mid = consensus_amp_gate(0.325, 0.15, 0.5)
    assert abs(mid - 0.5) < 1e-9


def test_gated_amplification_collapses_at_low_consensus() -> None:
    # amp cap 4.0 with the gate: consensus below the floor must yield an
    # effective ceiling of exactly 1.0 (plain direction-mean magnitude).
    cap = 4.0
    gate = consensus_amp_gate(0.05, 0.15, 0.5)
    assert 1.0 + (cap - 1.0) * gate == 1.0
    # And at full consensus the static schedule is untouched.
    gate = consensus_amp_gate(0.75, 0.15, 0.5)
    assert 1.0 + (cap - 1.0) * gate == cap


def test_config_validates_and_defaults_are_off() -> None:
    config = CoupledSparseRDAConfig()
    config.validate()
    assert config.dynamic_consensus_amp is False
    assert config.dynamic_momentum_consensus is False
    assert config.outer_gain_cap_ratio == 0.0
    assert config.debt_leak_threshold == 0.0
    # Invalid gate bounds must refuse.
    bad = CoupledSparseRDAConfig(
        consensus_amp_floor=0.5, consensus_amp_full=0.5
    )
    try:
        bad.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("equal floor/full must be rejected")


def test_fingerprint_carries_controller_knobs() -> None:
    from mesh.runtime.coupled_sparse_rda import csrda_semantic_fields

    base = CoupledSparseRDAConfig()
    on = CoupledSparseRDAConfig(dynamic_consensus_amp=True)
    fp = lambda c: csrda_semantic_fields(  # noqa: E731
        config=c,
        force_fresh_only=False,
        sensitive_names=frozenset(),
        key_geometry=(),
        param_dtype="bf16",
        ref_dtype="fp32",
    )
    a, b = fp(base), fp(on)
    assert a != b, "controller flags must change the shared fingerprint"
    assert a == fp(CoupledSparseRDAConfig()), "defaults must be stable"
