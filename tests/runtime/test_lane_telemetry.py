"""WP5 expert-lane telemetry: the repaired GNS estimator on synthetic gradients with known
signal and noise, the specialization metrics on synthetic usage, the factor/composed-update/
code-flip instruments on a fake runtime, the fixed-input probe on a mock model, and the
outer-step Health/series helpers on a fake relay store."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from mesh.runtime import lane_telemetry as lt  # noqa: E402


# ---------------------------------------------------------------- GNS ---------------------


def _synthetic_ranks(g_true: torch.Tensor, sigma: float, b_small: int, ranks: int, gen) -> list[torch.Tensor]:
    """Per-rank mean gradients over b_small i.i.d. per-token samples g_true + N(0, sigma^2 I)."""
    d = g_true.numel()
    out = []
    for _ in range(ranks):
        noise = torch.randn(d, generator=gen) * (sigma / math.sqrt(b_small))
        out.append(g_true + noise)
    return out


def test_repaired_gns_recovers_signal_and_noise_with_uncertainty():
    gen = torch.Generator().manual_seed(7)
    d, ranks, b_small, sigma = 2000, 8, 100, 3.0
    g_true = torch.randn(d, generator=gen)
    g_true = g_true / g_true.norm() * 2.0          # |G|^2 = 4
    est = lt.RepairedGNS(window=400)
    for _ in range(400):
        s_small, s_big = lt.two_batch_stats(_synthetic_ranks(g_true, sigma, b_small, ranks, gen))
        est.sample(s_small, s_big, b_small=b_small, b_big=b_small * ranks)
    s = est.summary()
    assert s["gns/n"] == 400 and s["gns/premise_ok"] == 1.0
    assert abs(s["gns/g2"] - 4.0) < 3 * s["gns/g2_se"] + 0.05
    s_true = sigma ** 2 * d                          # tr(per-token covariance)
    assert abs(s["gns/s"] - s_true) < 3 * s["gns/s_se"] + 0.02 * s_true
    b_simple = s_true / 4.0
    assert s["gns/b_simple_lo"] <= b_simple <= s["gns/b_simple_hi"]
    assert 0.6 * b_simple < s["gns/b_simple"] < 1.4 * b_simple


def test_repaired_gns_flags_premise_violations_and_keeps_the_window_clean():
    est = lt.RepairedGNS(window=8)
    est.sample(1.0, 0.5, b_small=10, b_big=80, premise_ok=False)
    s = est.summary()
    assert s["gns/n"] == 0 and s["gns/premise_ok"] == 0.0 and s["gns/premise_violations"] == 1.0
    for _ in range(12):
        est.sample(2.0, 1.0, b_small=10, b_big=80)
    s = est.summary()
    assert s["gns/n"] == 8                            # bounded window
    # constant inputs: |G|^2 = (80*1 - 10*2)/70 = 6/7, S = (2-1)/(1/10-1/80) = 1/0.0875
    assert s["gns/g2"] == pytest.approx(6 / 7) and s["gns/s"] == pytest.approx(1 / 0.0875)
    assert s["gns/g2_se"] == pytest.approx(0.0) and s["gns/s_se"] == pytest.approx(0.0)
    assert s["gns/b_simple"] == pytest.approx((1 / 0.0875) / (6 / 7)) and s["gns/b_simple_se"] == pytest.approx(0.0)
    assert s["gns/b_simple_lo"] == pytest.approx(s["gns/b_simple"]) and s["gns/b_simple_hi"] == pytest.approx(s["gns/b_simple"])
    # a batch-size change restarts the window instead of mixing incompatible samples
    est.sample(2.0, 1.0, b_small=20, b_big=160)
    assert est.summary()["gns/n"] == 1


def test_repaired_gns_identical_paired_norms_mean_zero_noise_with_zero_error():
    """The small- and big-batch norms come from the same gradients: their errors are paired.
    Identical pairs (no cross-rank cancellation at all) must read as zero noise with ZERO
    standard error, even when the pair values vary from sample to sample; the per-sample
    transform keeps that covariance, independent-means propagation would not."""
    est = lt.RepairedGNS(window=16)
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        est.sample(v, v, b_small=10, b_big=80)
    s = est.summary()
    assert s["gns/s"] == pytest.approx(0.0) and s["gns/s_se"] == pytest.approx(0.0)
    assert s["gns/g2"] == pytest.approx(3.0)                      # with a == b, |G|^2 = a exactly
    assert s["gns/g2_se"] > 0.0                                     # the signal does vary across samples
    assert s["gns/b_simple"] == pytest.approx(0.0) and s["gns/b_simple_se"] == pytest.approx(0.0)
    assert s["gns/b_simple_lo"] == 0.0 and s["gns/b_simple_hi"] == pytest.approx(0.0)
    g2_i, s_i = est.per_sample()
    assert g2_i == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0]) and s_i == pytest.approx([0.0] * 5)


def test_premise_fingerprint_without_a_group_is_deterministic():
    t = [torch.arange(10000, dtype=torch.float32), torch.ones(3, 3)]
    ok1, fp1 = lt.premise_fingerprint(t)
    ok2, fp2 = lt.premise_fingerprint([x.clone() for x in t])
    assert ok1 and ok2 and torch.allclose(fp1, fp2)
    t[0][5] += 1000.0
    _, fp3 = lt.premise_fingerprint(t)
    assert not torch.allclose(fp1, fp3)


# ---------------------------------------------------------------- specialization ----------


def test_specialization_metrics_separate_uniform_from_domain_specialized_usage():
    n_windows, n_layers, e = 8, 3, 32
    uniform = torch.full((n_windows, n_layers, e), 1.0 / e)
    m = lt.specialization_metrics(uniform, head=4)
    assert m["spec/usage_entropy_mean"] == pytest.approx(math.log(e), abs=1e-6)
    assert m["spec/js_pairwise_mean"] == pytest.approx(0.0, abs=1e-9) and m["spec/js_p1_vs_p2_mean"] == pytest.approx(0.0, abs=1e-9)
    assert m["spec/domain_pref_p90"] == pytest.approx(1.0, abs=1e-6) and m["spec/dead_experts_max"] == 0.0
    spec = torch.zeros(n_windows, n_layers, e)
    spec[:4, :, : e // 2] = 2.0 / e                   # P1 windows use the first half of the experts
    spec[4:, :, e // 2:] = 2.0 / e                    # P2 windows the second half
    s = lt.specialization_metrics(spec, head=4)
    assert s["spec/js_p1_vs_p2_mean"] > 0.5 and s["spec/js_pairwise_mean"] > 0.3
    assert s["spec/domain_pref_p90"] > 1e6 and s["spec/domain_pref_p10"] < 1e-6
    assert s["spec/usage_entropy_mean"] == pytest.approx(math.log(e / 2), abs=1e-6)
    spec[:, :, 0] = 0.0                               # a dead expert
    assert lt.specialization_metrics(spec, head=4)["spec/dead_experts_max"] == 1.0


# ---------------------------------------------------------------- LaneTelemetry -----------


class _FakeState:
    def __init__(self, n, inter, d_in, gen):
        self.expert_ids = list(range(n))
        self.lid_of = {i: i for i in range(n)}
        self.device = torch.device("cpu")
        self.t_up = torch.randint(-1, 2, (n, inter, d_in), generator=gen).to(torch.int8)
        self.t_dn = torch.randint(-1, 2, (n, d_in, inter), generator=gen).to(torch.int8)
        self.a_up = torch.full((n,), 0.02)
        self.a_dn = torch.full((n,), 0.03)

    def ternary_rows(self, local_ids):
        return self.t_up.index_select(0, local_ids), self.t_dn.index_select(0, local_ids)


class _FakeRuntime:
    def __init__(self, n=6, r=4, d_in=48, inter=96, gen=None, owned=(1,)):
        class Cfg:
            alpha = 8.0
            rank = r
        self.config = Cfg()
        self.n_experts = n
        self.a_up = torch.nn.Parameter(torch.randn(n, r, d_in, generator=gen))
        self.b_up = torch.nn.Parameter(torch.randn(n, inter, r, generator=gen))
        self.a_dn = torch.nn.Parameter(torch.randn(n, r, inter, generator=gen))
        self.b_dn = torch.nn.Parameter(torch.randn(n, d_in, r, generator=gen))
        self.state = _FakeState(n, inter, d_in, gen)
        self.owner_expert_ids = torch.tensor(list(owned))
        self.owner_local_ids = torch.arange(len(owned))
        self.masters_up = [torch.randn(inter, d_in, generator=gen) for _ in owned]
        self.masters_dn = [torch.randn(d_in, inter, generator=gen) for _ in owned]
        self.owner_masters_by_projection = (tuple(self.masters_up), tuple(self.masters_dn))


def test_lane_telemetry_composed_update_code_flips_and_master_displacement():
    gen = torch.Generator().manual_seed(3)
    rt = _FakeRuntime(gen=gen, owned=(0, 1, 2, 3, 4, 5))
    tel = lt.LaneTelemetry([rt], experts_per_layer=2, seed=1)
    first = tel.collect()
    assert first["relora/telemetry_samples"] == 1.0
    assert "relora/factor_norm_a_mean" in first and "relora/composed_update_rms_interval" not in first
    assert first["relora/alpha_up_mean"] == pytest.approx(0.02)
    # change B of every sampled expert's up projection by a known delta and flip 10% of its codes
    scale = 8.0 / 4
    ids = tel._sample[0]
    true_rms = []
    with torch.no_grad():
        for e in ids:
            delta_b = torch.randn_like(rt.b_up[e]) * 0.1
            d_w = scale * (delta_b @ rt.a_up[e].float())
            true_rms.append(float(d_w.pow(2).mean().sqrt()))
            rt.b_up[e] += delta_b
            flat = rt.state.t_up[e].view(-1)
            idx = torch.randperm(flat.numel(), generator=gen)[: flat.numel() // 10]
            flat[idx] = torch.where(flat[idx] == 1, torch.tensor(-1, dtype=torch.int8), torch.tensor(1, dtype=torch.int8))
            rt.masters_up[e] += 0.5
    second = tel.collect()
    # the composed-update sketch tracks the true RMS of s(B1 A - B0 A) (up projection only moved; dn is 0)
    expected = sum(true_rms) / len(true_rms) / 2.0    # averaged with the unchanged dn projection
    assert abs(second["relora/composed_update_rms_interval"] - expected) < 0.35 * expected
    assert second["relora/composed_update_to_weight_rms"] > 0.0
    assert abs(second["relora/code_flip_frac_interval"] - 0.05) < 0.02   # 10% of up, 0% of dn
    assert second["relora/master_displacement_rms_interval"] == pytest.approx(0.5 / 2.0, rel=0.35)  # up moved 0.5, dn 0
    assert second["relora/factor_imbalance_mean"] > 0.0


def test_lane_telemetry_tolerates_runtimes_without_state_or_masters():
    gen = torch.Generator().manual_seed(5)
    rt = _FakeRuntime(gen=gen)
    del rt.state
    del rt.owner_masters_by_projection
    tel = lt.LaneTelemetry([rt], experts_per_layer=3)
    a = tel.collect()
    b = tel.collect()
    assert "relora/code_flip_frac_interval" not in b and "relora/master_displacement_rms_interval" not in b
    assert b["relora/composed_update_rms_interval"] == pytest.approx(0.0, abs=1e-6)
    assert a["relora/factor_norm_a_mean"] > 0


# ---------------------------------------------------------------- probe -------------------


class _Router(torch.nn.Module):
    def __init__(self, e):
        super().__init__()
        self.register_buffer("expert_load_counts", torch.zeros(e))
        self.register_buffer("expert_gate_mass", torch.zeros(e))
        self.e = e

    def forward(self, x, usage):
        n = x.shape[0] * x.shape[1]
        logits = torch.log(usage.clamp(min=1e-6)).expand(n, self.e) + torch.randn(n, self.e) * 0.01
        self.expert_load_counts.copy_(usage)
        self.expert_gate_mass.copy_(usage)
        return torch.topk(logits, 2, dim=-1).indices, torch.ones(n, 2), logits


class _MoE(torch.nn.Module):
    def __init__(self, d, e):
        super().__init__()
        self.router = _Router(e)
        self.proj = torch.nn.Linear(d, d, bias=False)

    def forward(self, x, usage):
        self.router(x, usage)
        return x + self.proj(x)


class _MockModel(torch.nn.Module):
    def __init__(self, d=16, e=8, layers=2):
        super().__init__()
        self.embed = torch.nn.Embedding(64, d)
        self.layers = torch.nn.ModuleList([_MoE(d, e) for _ in range(layers)])
        self.e = e
        self.usage_for_window = {}

    def forward_with_load_tracking(self, ids):
        key = int(ids[0, 0])
        usage = self.usage_for_window.get(key, torch.full((self.e,), 1.0 / self.e))
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, usage)
        return x


def test_expert_output_probe_reports_specialization_router_and_drift_metrics():
    torch.manual_seed(0)
    model = _MockModel()
    windows = [(i, torch.full((1, 32), i, dtype=torch.long)) for i in range(8)]
    for i in range(4):                       # P1 windows favour the first half of the experts
        u = torch.zeros(8); u[: 4] = 0.25; model.usage_for_window[i] = u
    for i in range(4, 8):
        u = torch.zeros(8); u[4:] = 0.25; model.usage_for_window[i] = u
    probe = lt.ExpertOutputProbe(n_windows=8, drift_windows=2)
    m = probe.run(model, windows, head_windows=4)
    assert m["spec/probe_windows"] == 8 and m["spec/n_experts"] == 8
    assert m["spec/js_p1_vs_p2_mean"] > 0.5 and m["spec/usage_entropy_mean"] == pytest.approx(math.log(4), abs=1e-4)
    for k in ("lane/moe_input_rms", "lane/moe_input_absmax", "router/logits_rms", "router/softmax_entropy_mean",
              "router/top1_prob_mean", "router/z_loss_probe"):
        assert k in m and math.isfinite(m[k])
    assert "lane/expert_output_drift_rms" not in m          # no previous probe yet
    m2 = probe.run(model, windows, head_windows=4)
    assert m2["lane/expert_output_drift_rms"] == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        model.layers[0].proj.weight.mul_(1.5)
    m3 = probe.run(model, windows, head_windows=4)
    assert m3["lane/expert_output_drift_rms"] > 0.1 and m3["lane/expert_output_drift_rms_max"] > 0.2


def test_probe_window_indices_take_both_halves_evenly():
    assert lt.ExpertOutputProbe.window_indices(32, 16, 16) == list(range(0, 16, 2)) + list(range(16, 32, 2))
    assert lt.ExpertOutputProbe.window_indices(32, 16, 4) == [0, 8, 16, 24]
    assert lt.ExpertOutputProbe.window_indices(6, 3, 16) == [0, 1, 2, 3, 4, 5]
    assert lt.ExpertOutputProbe.window_indices(16, 0, 4) == [0, 4, 8, 12]


# ---------------------------------------------------------------- outer-step feed ---------


class _FakeStore:
    def __init__(self):
        self.reads = 0
        self.rows = {}
        for fid in range(3):
            for ver in (5, 6):
                stats = {"rda.cons": 0.2 + 0.01 * fid, "rda.amp": 1.5, "rda.momentum_to_fresh": 0.3, "rda.cos_F_u": 0.2,
                         "rda.mu_eff": 0.29, "rda.F_norm": 0.44, "rda.M_norm": 0.13, "rda.D_norm": 0.41, "rda.s_debt": 1.0,
                         "rda.rho": 3.7, "rda.xs": 0.0, "rda.cap_mom": 0.0, "rda.cap_debt": 1.0, "rda.cap_stale": 0.0,
                         "avg.cons": 0.21, "avg.amp": 1.0, "avg.step.momentum_to_fresh": 0.05, "unrelated": 9.0}
                self.rows[(fid, ver)] = {"record_json": json.dumps({"stats": stats, "kind": "UPDATE"})}

    def trunk_heads(self, run_id):
        return {0: {"version": 6}, 1: {"version": 6}, 2: {"version": 5}, 3: {"version": 0}}

    def trunk_version_row(self, run_id, fid, ver):
        self.reads += 1
        return self.rows.get((fid, ver))


def test_outer_step_health_metrics_are_fragment_medians_and_cached():
    st = _FakeStore()
    cache = {}
    m = lt.outer_step_health_metrics(st, ["run-a"], cache=cache)
    assert m["outer.fragments"] == 3 and m["outer.version_max"] == 6
    assert m["outer.rda.cons"] == pytest.approx(0.21) and m["outer.avg.momentum_to_fresh"] == pytest.approx(0.05)
    assert m["outer.rda.cap_debt"] == 1.0 and "outer.rda.unrelated" not in m
    reads = st.reads
    lt.outer_step_health_metrics(st, ["run-a"], cache=cache)
    assert st.reads == reads                            # memoised per (run, fragment, version)
    rows = lt.outer_series_rows("relay_a", {"metrics": m, "healthy": True}, ts=1234.5)
    assert rows and all(r[0] == "relay:relay_a" and r[2] == 6 and r[3].startswith("outer.") for r in rows)
    assert ("relay:relay_a", 1234.5, 6, "outer.rda.cons", pytest.approx(0.21)) in [(r[0], r[1], r[2], r[3], r[4]) for r in rows]


def test_outer_stats_from_record_prefers_direct_keys_and_ignores_garbage():
    assert lt.outer_stats_from_record("not json") == {}
    d = lt.outer_stats_from_record({"stats": {"rda.cons": 0.5, "rda.step.cons": 0.9, "avg.merge.amp": 1.2, "rda.mu_eff": float("nan")}})
    assert d == {"outer.rda.cons": 0.5, "outer.avg.amp": 1.2}
