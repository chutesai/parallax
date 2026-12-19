"""Expert-lane telemetry (WP5, 2026-09-14): cheap, off-the-hot-path instruments for the
questions the P2 rescue could not answer from the existing rows.

Four instruments, all pure functions or small stateful objects so they are unit-testable
without a fleet:

1. ``LaneTelemetry`` (every ``MESH_LANE_TELEMETRY_EVERY`` steps, default 100) reads the
   federated-ReLoRA layer runtimes and the offloaded expert states READ-ONLY and reports, for
   a fixed sample of experts per MoE layer:
     relora/factor_norm_a_mean, relora/factor_norm_b_mean, relora/factor_imbalance_mean
         Frobenius norms of the LoRA factors and ||A||/||B|| (factor imbalance amplifies the
         composed update for a fixed factor-update norm).
     relora/composed_update_rms_interval
         RMS of the EFFECTIVE weight change s(B_t A_t - B_prev A_prev) over the telemetry
         interval, estimated through a fixed Gaussian sketch R (JL: E||M R||_F^2 = ||M||_F^2).
     relora/composed_update_to_weight_rms
         the same, divided by the RMS of the ternary master weight (alpha x code).
     relora/code_flip_frac_interval
         fraction of the sampled experts' ternary codes that changed since the previous
         sample (codes change only at folds/installs).
     relora/master_displacement_rms_interval
         owners only: RMS change of the sampled OWNED masters over the interval (sketched).
     relora/alpha_up_mean, relora/alpha_dn_mean
         the per-expert ternary scales of the sampled experts.
   Cost: a handful of (inter x rank) @ (rank x 32) matmuls and one ternary_rows read of the
   sampled experts per layer; no gradient work, no synchronisation.

2. ``ExpertOutputProbe`` runs inside the trainer's ``evaluate`` on the fixed val layout
   (MESH_EVAL_VAL_LAYOUT=fixed): ``n_windows`` windows (default 16, half from the first block
   = the P1 mix, half from the second = the P2 mix) are pushed through
   ``model.forward_with_load_tracking`` with forward hooks on every MoE layer and router:
     spec/usage_entropy_mean, spec/usage_entropy_max (= ln E), spec/js_pairwise_mean,
     spec/js_p1_vs_p2_mean, spec/domain_pref_p90, spec/domain_pref_p10, spec/dead_experts_max
         routing usage per window (router.expert_load_counts): entropy against the uniform
         maximum, Jensen-Shannon divergence between windows and between the mean P1 and mean
         P2 usage, per-expert domain preference usage_P2/usage_P1 quantiles, dead experts.
         Interchangeable experts: JS ~ 0, entropy ~ ln E, preferences ~ 1.
     lane/expert_output_drift_rms, lane/expert_output_drift_rms_max
         RMS change of each MoE layer's routed contribution (output - input) on the first
         ``drift_windows`` fixed windows vs the previous probe, relative to the contribution's
         RMS; sketched, so the previous probe costs 4 windows x layers x 4096 x 32 floats.
     lane/moe_input_rms, lane/moe_input_absmax
         activation tails at the MoE layers' inputs (residual stream) on the probe windows.
     router/logits_rms, router/softmax_entropy_mean, router/top1_prob_mean, router/z_loss_probe
         router logit statistics and the z-loss value mean(logsumexp(logits)^2) on the probe.
   Cost: n_windows extra forwards per eval (the logits are materialised by
   forward_with_load_tracking); 16 windows ~ +25% of an eval.

3. ``RepairedGNS``: the two-batch gradient-noise-scale estimator with its premises made
   explicit and its uncertainty reported. Inputs per sample: S_small = mean over ranks of
   |g_rank|^2 (each at B_small tokens), S_big = |mean_rank g_rank|^2 (at B_big = W x B_small),
   both taken BEFORE clipping and on the SAME parameter set; ``premise_ok`` says whether the
   ranks held an identical model (see ``premise_fingerprint``; rank-local adapters violate it
   and made the P2 estimate negative). Unbiased form (McCandlish et al., Appendix A):
       |G|^2 = (B_big S_big - B_small S_small) / (B_big - B_small)
       S     = (S_small - S_big) / (1/B_small - 1/B_big)
   Both are LINEAR in (S_small, S_big), so the window means of S_small and S_big give the
   window estimates, and their standard errors propagate to standard errors of |G|^2 and S;
   B_simple = S / |G|^2 with an interval from the propagated errors. Keys: gns/g2, gns/g2_se,
   gns/s, gns/s_se, gns/b_simple, gns/b_simple_lo, gns/b_simple_hi, gns/n, gns/premise_ok.

4. ``outer_step_health_metrics``: the syncer's per-version outer-step stats (rda.cons,
   rda.amp, rda.momentum_to_fresh, rda.cos_F_u, rda.mu_eff, rda.F_norm/M_norm/D_norm, caps;
   same for the avg class) read from the relay's trunk record store and summarised as
   medians across the fragments' latest committed versions, as ``outer.<cls>.<key>`` metrics
   for the relay Health response; the dashboard collector turns them into ``series`` rows under
   node ``relay:<region>``.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------

_SKETCH_K = 32


def _sketch_matrix(n: int, k: int, device, dtype=torch.float32, seed: int = 20260914) -> torch.Tensor:
    """Fixed Gaussian sketch R (n x k) with N(0, 1/k) entries: E||M R||_F^2 = ||M||_F^2."""
    g = torch.Generator(device="cpu").manual_seed(seed + n * 7919 + k)
    r = torch.randn(n, k, generator=g, dtype=torch.float32) / math.sqrt(k)
    return r.to(device=device, dtype=dtype)


def _rms(t: torch.Tensor) -> float:
    if t.numel() == 0:
        return 0.0
    return float(t.detach().float().pow(2).mean().sqrt())


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence (nats) between two usage vectors (normalised inside)."""
    p = p.detach().double().clamp(min=0)
    q = q.detach().double().clamp(min=0)
    p = p / max(float(p.sum()), eps)
    q = q / max(float(q.sum()), eps)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * torch.log((a[mask] + eps) / (b[mask] + eps))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def usage_entropy(p: torch.Tensor, eps: float = 1e-12) -> float:
    p = p.detach().double().clamp(min=0)
    p = p / max(float(p.sum()), eps)
    nz = p[p > 0]
    return float(-(nz * torch.log(nz)).sum())


def specialization_metrics(usage: torch.Tensor, head: int) -> dict[str, float]:
    """``usage``: (n_windows, n_layers, n_experts) per-window routing usage (fractions of
    tokens); the first ``head`` windows are the P1 mix, the rest the P2 mix. Returns the
    ``spec/*`` metrics averaged over layers (and the layer maximum for dead experts)."""
    usage = usage.detach().double()
    n_windows, n_layers, n_experts = usage.shape
    ent, js_pair, js_p1p2, pref90, pref10, dead = [], [], [], [], [], []
    for j in range(n_layers):
        u = usage[:, j, :]
        ent.append(statistics.mean(usage_entropy(u[a]) for a in range(n_windows)))
        pairs = [js_divergence(u[a], u[b]) for a in range(n_windows) for b in range(a + 1, n_windows)]
        js_pair.append(statistics.mean(pairs) if pairs else 0.0)
        if 0 < head < n_windows:
            p1, p2 = u[:head].mean(0), u[head:].mean(0)
            js_p1p2.append(js_divergence(p1, p2))
            pref = (p2 + 1e-9) / (p1 + 1e-9)
            pref90.append(float(torch.quantile(pref, 0.9)))
            pref10.append(float(torch.quantile(pref, 0.1)))
        dead.append(int((u.sum(0) <= 0).sum()))
    out = {
        "spec/usage_entropy_mean": statistics.mean(ent),
        "spec/usage_entropy_max": math.log(max(1, n_experts)),
        "spec/js_pairwise_mean": statistics.mean(js_pair),
        "spec/dead_experts_max": float(max(dead)),
    }
    if js_p1p2:
        out["spec/js_p1_vs_p2_mean"] = statistics.mean(js_p1p2)
        out["spec/domain_pref_p90"] = statistics.mean(pref90)
        out["spec/domain_pref_p10"] = statistics.mean(pref10)
    return out


# --------------------------------------------------------------------------------------
# 1. LaneTelemetry: factors, composed updates, code flips, master displacement
# --------------------------------------------------------------------------------------


class LaneTelemetry:
    """Read-only per-interval instruments over the federated-ReLoRA layer runtimes.

    ``runtimes``: objects with ``a_up (E, r, d_in)``, ``b_up (E, inter, r)``, ``a_dn``,
    ``b_dn``, ``n_experts``, ``config.alpha``/``config.rank`` (scale = alpha / rank) and
    optionally ``owner_expert_ids`` / ``owner_local_ids`` / ``owner_masters_by_projection``
    (tuple per projection of tuples of master tensors indexed by owner-local id) and
    ``state`` (an OffloadedExpertState with ``ternary_rows(local_ids)``, ``lid_of``,
    ``a_up``/``a_dn`` alphas). Every attribute is optional: what is absent is skipped.
    """

    def __init__(self, runtimes: Sequence[Any], *, experts_per_layer: int = 2, seed: int = 20260914,
                 sketch_k: int = _SKETCH_K) -> None:
        self.runtimes = list(runtimes)
        self.experts_per_layer = max(1, int(experts_per_layer))
        self.k = int(sketch_k)
        self._prev_composed: dict[tuple[int, int, str], torch.Tensor] = {}
        self._prev_codes: dict[tuple[int, int, str], torch.Tensor] = {}
        self._prev_master: dict[tuple[int, int, str], torch.Tensor] = {}
        self._sketches: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._sample: list[list[int]] = []
        g = torch.Generator(device="cpu").manual_seed(seed)
        for rt in self.runtimes:
            n = int(getattr(rt, "n_experts", 0) or 0)
            if n <= 0:
                self._sample.append([])
                continue
            ids = torch.randperm(n, generator=g)[: self.experts_per_layer].tolist()
            self._sample.append(sorted(int(i) for i in ids))
        self.samples = 0

    def _sketch(self, n: int, device) -> torch.Tensor:
        key = (n, device)
        r = self._sketches.get(key)
        if r is None:
            r = _sketch_matrix(n, self.k, device)
            self._sketches[key] = r
        return r

    @staticmethod
    def _scale(rt) -> float:
        cfg = getattr(rt, "config", None)
        scale = getattr(cfg, "scale", None)
        if scale is not None:
            return float(scale)                  # the config's product scale (classic or rslora)
        alpha = float(getattr(cfg, "alpha", 1.0) or 1.0)   # legacy fixtures without a scale property
        rank = float(getattr(cfg, "rank", getattr(rt, "rank", 1)) or 1.0)
        return alpha / rank

    @torch.no_grad()
    def _composed_sketch(self, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
        """s (B @ A) R with A (r, n), B (m, r): (m x k) sketch of the composed weight."""
        r = self._sketch(int(a.shape[-1]), a.device)
        ar = a.float() @ r                     # (r, k)
        return (b.float() @ ar) * float(scale)  # (m, k)

    @torch.no_grad()
    def collect(self) -> dict[str, float]:
        norm_a, norm_b, imbalance = [], [], []
        composed_rms, composed_ratio = [], []
        flips, master_disp = [], []
        alpha_up, alpha_dn = [], []
        b_zero = []
        for li, rt in enumerate(self.runtimes):
            ids = self._sample[li] if li < len(self._sample) else []
            if not ids:
                continue
            scale = self._scale(rt)
            state = getattr(rt, "state", None)
            projections = []
            for name in ("up", "dn", "gate"):
                a = getattr(rt, f"a_{name}", None)
                b = getattr(rt, f"b_{name}", None)
                if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                    projections.append((name, a, b))
            weight_rms: dict[str, float] = {}
            codes_now: dict[str, torch.Tensor] = {}
            if state is not None and hasattr(state, "ternary_rows") and hasattr(state, "lid_of"):
                lids = [state.lid_of.get(int(e)) for e in ids]
                if all(l is not None for l in lids):
                    try:
                        lid_t = torch.tensor(lids, dtype=torch.long, device=getattr(state, "device", "cpu"))
                        t_up, t_dn = state.ternary_rows(lid_t)
                        codes_now = {"up": t_up.detach().to("cpu", torch.int8), "dn": t_dn.detach().to("cpu", torch.int8)}
                        a_up_alpha = getattr(state, "a_up", None)
                        a_dn_alpha = getattr(state, "a_dn", None)
                        if isinstance(a_up_alpha, torch.Tensor) and a_up_alpha.numel() >= len(lids):
                            al = a_up_alpha.detach().float().cpu()[torch.tensor(lids)]
                            alpha_up.extend(al.tolist())
                            weight_rms["up"] = float((al.view(-1, 1, 1) * codes_now["up"].float()).pow(2).mean().sqrt())
                        if isinstance(a_dn_alpha, torch.Tensor) and a_dn_alpha.numel() >= len(lids):
                            al = a_dn_alpha.detach().float().cpu()[torch.tensor(lids)]
                            alpha_dn.extend(al.tolist())
                            weight_rms["dn"] = float((al.view(-1, 1, 1) * codes_now["dn"].float()).pow(2).mean().sqrt())
                    except Exception:  # noqa: BLE001 - telemetry never raises into the step
                        codes_now = {}
            for name, a, b in projections:
                for j, e in enumerate(ids):
                    ae, be = a[e].detach(), b[e].detach()
                    na, nb = float(ae.float().norm()), float(be.float().norm())
                    norm_a.append(na)
                    norm_b.append(nb)
                    imbalance.append(na / max(nb, 1e-12))
                    b_zero.append(1.0 if nb == 0.0 else 0.0)
                    key = (li, int(e), name)
                    sk = self._composed_sketch(ae, be, scale).cpu()
                    prev = self._prev_composed.get(key)
                    if prev is not None and prev.shape == sk.shape:
                        # RMS over the (m x k) sketch -> RMS over the (m x n) matrix: x sqrt(k / n)
                        d = float((sk - prev).pow(2).mean().sqrt()) * math.sqrt(self.k / float(ae.shape[-1]))
                        composed_rms.append(d)
                        wr = weight_rms.get(name)
                        if wr:
                            composed_ratio.append(d / wr)
                    self._prev_composed[key] = sk
                    if name in codes_now:
                        c = codes_now[name][j]
                        pc = self._prev_codes.get(key)
                        if pc is not None and pc.shape == c.shape:
                            flips.append(float((pc != c).float().mean()))
                        self._prev_codes[key] = c
            # owned masters (owners only)
            oids = getattr(rt, "owner_expert_ids", None)
            banks = getattr(rt, "owner_masters_by_projection", None)
            if oids is not None and banks:
                try:
                    oid_list = [int(x) for x in (oids.tolist() if isinstance(oids, torch.Tensor) else oids)]
                except Exception:  # noqa: BLE001
                    oid_list = []
                for e in ids:
                    if e not in oid_list:
                        continue
                    pos = oid_list.index(e)
                    for pi, bank in enumerate(banks):
                        if pos >= len(bank):
                            continue
                        m = bank[pos]
                        if not isinstance(m, torch.Tensor):
                            continue
                        mk = (li, int(e), f"master{pi}")
                        r = self._sketch(int(m.shape[-1]), m.device)
                        sk = (m.detach().float() @ r).cpu()
                        prev = self._prev_master.get(mk)
                        if prev is not None and prev.shape == sk.shape:
                            master_disp.append(float((sk - prev).pow(2).mean().sqrt()) * math.sqrt(self.k / float(m.shape[-1])))
                        self._prev_master[mk] = sk
        self.samples += 1
        out: dict[str, float] = {"relora/telemetry_samples": float(self.samples)}
        if norm_a:
            out["relora/factor_norm_a_mean"] = statistics.mean(norm_a)
            out["relora/factor_norm_b_mean"] = statistics.mean(norm_b)
            out["relora/factor_imbalance_mean"] = statistics.mean(imbalance)
            out["relora/factor_b_zero_frac"] = statistics.mean(b_zero)
        if composed_rms:
            out["relora/composed_update_rms_interval"] = statistics.mean(composed_rms)
        if composed_ratio:
            out["relora/composed_update_to_weight_rms"] = statistics.mean(composed_ratio)
        if flips:
            out["relora/code_flip_frac_interval"] = statistics.mean(flips)
        if master_disp:
            out["relora/master_displacement_rms_interval"] = statistics.mean(master_disp)
        if alpha_up:
            out["relora/alpha_up_mean"] = statistics.mean(alpha_up)
        if alpha_dn:
            out["relora/alpha_dn_mean"] = statistics.mean(alpha_dn)
        return out


# --------------------------------------------------------------------------------------
# 2. ExpertOutputProbe: fixed-input drift, activation tails, router stats, specialization
# --------------------------------------------------------------------------------------


def _is_moe_layer(mod) -> bool:
    r = getattr(mod, "router", None)
    return r is not None and hasattr(r, "expert_load_counts") and hasattr(r, "expert_gate_mass")


class ExpertOutputProbe:
    """See the module docstring, instrument 2. ``model`` needs ``forward_with_load_tracking``,
    MoE layer modules with a ``router`` that records ``expert_load_counts``, and routers whose
    forward returns ``(indices, weights, logits)``."""

    def __init__(self, *, n_windows: int = 16, drift_windows: int = 4, sketch_k: int = _SKETCH_K) -> None:
        self.n_windows = int(n_windows)
        self.drift_windows = int(drift_windows)
        self.k = int(sketch_k)
        self._prev_drift: dict[tuple[int, int], torch.Tensor] = {}
        self._sketch: torch.Tensor | None = None

    @staticmethod
    def window_indices(n_total: int, head: int, n_windows: int) -> list[int]:
        """Evenly spaced windows, half from [0, head) and half from [head, n_total)."""
        if n_total <= 0:
            return []
        if head <= 0 or head >= n_total:
            step = max(1, n_total // max(1, n_windows))
            return list(range(0, n_total, step))[:n_windows]
        per = max(1, n_windows // 2)

        def pick(lo, hi):
            n = hi - lo
            if n <= per:
                return list(range(lo, hi))
            return [lo + (i * n) // per for i in range(per)]

        return pick(0, head) + pick(head, n_total)

    @torch.no_grad()
    def run(self, model, windows: Iterable[tuple[int, torch.Tensor]], *, head_windows: int,
            autocast: Callable | None = None) -> dict[str, float]:
        """``windows``: iterable of (window_index, input_ids (1, seq)) in probe order; the
        first ``head_windows`` probe windows belong to the P1 mix. Returns the metrics."""
        moe_layers = [(name, mod) for name, mod in model.named_modules() if _is_moe_layer(mod)]
        routers = [mod.router for _, mod in moe_layers]
        if not moe_layers:
            return {}
        captured: dict[str, list] = {"in_rms": [], "in_absmax": [], "logits": []}
        contrib_sketch: dict[int, torch.Tensor] = {}
        window_pos = {"i": 0}
        handles = []

        def make_layer_hook(li):
            def hook(mod, inputs, output):
                x = inputs[0]
                xf = x.detach().float()
                captured["in_rms"].append(float(xf.pow(2).mean().sqrt()))
                captured["in_absmax"].append(float(xf.abs().max()))
                if window_pos["i"] < self.drift_windows:
                    out = output[0] if isinstance(output, (tuple, list)) else output
                    contrib = (out.detach().float() - xf).reshape(-1, xf.shape[-1])
                    if self._sketch is None or self._sketch.shape[0] != contrib.shape[-1] or self._sketch.device != contrib.device:
                        self._sketch = _sketch_matrix(contrib.shape[-1], self.k, contrib.device)
                    contrib_sketch[(li, window_pos["i"])] = (contrib @ self._sketch).cpu()
            return hook

        def router_hook(mod, inputs, output):
            if isinstance(output, (tuple, list)) and len(output) >= 3 and isinstance(output[2], torch.Tensor):
                lg = output[2].detach().float().reshape(-1, output[2].shape[-1])
                lse = torch.logsumexp(lg, dim=-1)
                p = torch.softmax(lg, dim=-1)
                ent = -(p * torch.log(p.clamp(min=1e-12))).sum(-1)
                captured["logits"].append((float(lg.pow(2).mean().sqrt()), float(ent.mean()),
                                           float(p.max(-1).values.mean()), float(lse.pow(2).mean())))

        for li, (_, mod) in enumerate(moe_layers):
            handles.append(mod.register_forward_hook(make_layer_hook(li)))
        for r in routers:
            handles.append(r.register_forward_hook(router_hook))
        usage_rows, gate_rows = [], []
        n_experts = int(routers[0].expert_load_counts.numel())
        try:
            for pos, (_wi, ids) in enumerate(windows):
                window_pos["i"] = pos
                if autocast is not None:
                    with autocast():
                        model.forward_with_load_tracking(ids)
                else:
                    model.forward_with_load_tracking(ids)
                usage_rows.append(torch.stack([r.expert_load_counts.detach().float().cpu() for r in routers]))
                gate_rows.append(torch.stack([r.expert_gate_mass.detach().float().cpu() for r in routers]))
        finally:
            for h in handles:
                h.remove()
        out: dict[str, float] = {}
        if usage_rows:
            usage = torch.stack(usage_rows)  # (n_windows, n_layers, E)
            out.update(specialization_metrics(usage, head_windows))
            out["spec/probe_windows"] = float(len(usage_rows))
            out["spec/n_experts"] = float(n_experts)
        if captured["in_rms"]:
            out["lane/moe_input_rms"] = statistics.mean(captured["in_rms"])
            out["lane/moe_input_absmax"] = max(captured["in_absmax"])
        if captured["logits"]:
            cols = list(zip(*captured["logits"]))
            out["router/logits_rms"] = statistics.mean(cols[0])
            out["router/softmax_entropy_mean"] = statistics.mean(cols[1])
            out["router/top1_prob_mean"] = statistics.mean(cols[2])
            out["router/z_loss_probe"] = statistics.mean(cols[3])
        # drift vs the previous probe: per layer, RMS(delta sketch) / RMS(current sketch)
        drift = []
        for key, sk in contrib_sketch.items():
            prev = self._prev_drift.get(key)
            if prev is not None and prev.shape == sk.shape:
                denom = max(float(sk.pow(2).mean().sqrt()), 1e-12)
                drift.append(float((sk - prev).pow(2).mean().sqrt()) / denom)
            self._prev_drift[key] = sk
        if drift:
            out["lane/expert_output_drift_rms"] = statistics.mean(drift)
            out["lane/expert_output_drift_rms_max"] = max(drift)
        return out


# --------------------------------------------------------------------------------------
# 3. RepairedGNS: two-batch gradient noise scale with explicit premises and uncertainty
# --------------------------------------------------------------------------------------


def two_batch_stats(per_rank_grads: Sequence[torch.Tensor]) -> tuple[float, float]:
    """(S_small, S_big) from per-rank gradient vectors taken at the same model state, before
    clipping: S_small = mean_i |g_i|^2, S_big = |mean_i g_i|^2."""
    g = torch.stack([t.detach().float().reshape(-1) for t in per_rank_grads])
    s_small = float(g.pow(2).sum(-1).mean())
    s_big = float(g.mean(0).pow(2).sum())
    return s_small, s_big


class RepairedGNS:
    def __init__(self, *, window: int = 64) -> None:
        self.window = max(2, int(window))
        self._small: list[float] = []
        self._big: list[float] = []
        self._b_small = 0.0
        self._b_big = 0.0
        self.n_total = 0
        self.premise_violations = 0
        self.last_premise_ok = True

    def sample(self, s_small: float, s_big: float, *, b_small: float, b_big: float, premise_ok: bool = True) -> None:
        self.n_total += 1
        self.last_premise_ok = bool(premise_ok)
        if not premise_ok:
            self.premise_violations += 1
            return
        if not (math.isfinite(s_small) and math.isfinite(s_big)):
            return
        if b_small <= 0 or b_big <= b_small:
            return
        if self._small and (b_small != self._b_small or b_big != self._b_big):
            self._small.clear()
            self._big.clear()
        self._b_small, self._b_big = float(b_small), float(b_big)
        self._small.append(float(s_small))
        self._big.append(float(s_big))
        if len(self._small) > self.window:
            del self._small[0]
            del self._big[0]

    @staticmethod
    def _mean_se(xs: Sequence[float]) -> tuple[float, float]:
        n = len(xs)
        m = statistics.mean(xs)
        if n < 2:
            return m, float("inf")
        return m, statistics.stdev(xs) / math.sqrt(n)

    def per_sample(self) -> tuple[list[float], list[float]]:
        """The unbiased two-batch transform applied to EVERY paired sample: (g2_i, s_i).
        S_small_i and S_big_i come from the same gradients, so their errors are correlated;
        transforming per sample and then averaging keeps that covariance in the reported
        standard errors (independent-means propagation does not: identical pairs would show
        zero noise with a nonzero error)."""
        bs, bb = self._b_small, self._b_big
        c_big = bb / (bb - bs)
        c_small = bs / (bb - bs)
        denom = 1.0 / bs - 1.0 / bb
        g2 = [c_big * b - c_small * a for a, b in zip(self._small, self._big)]
        s = [(a - b) / denom for a, b in zip(self._small, self._big)]
        return g2, s

    def summary(self) -> dict[str, float]:
        out = {"gns/n": float(len(self._small)), "gns/premise_ok": 1.0 if self.last_premise_ok else 0.0,
               "gns/premise_violations": float(self.premise_violations)}
        n = len(self._small)
        if n < 2:
            return out
        bs, bb = self._b_small, self._b_big
        g2_i, s_i = self.per_sample()
        g2, g2_se = self._mean_se(g2_i)
        s, s_se = self._mean_se(s_i)
        out.update({"gns/g2": g2, "gns/g2_se": g2_se, "gns/s": s, "gns/s_se": s_se,
                    "gns/b_small": bs, "gns/b_big": bb})
        if g2 > 0.0:
            ratio = s / g2
            out["gns/b_simple"] = ratio
            # delta method for s/g2 with the sample covariance of the two per-sample series
            var_g2 = statistics.variance(g2_i) / n
            var_s = statistics.variance(s_i) / n
            cov = sum((a - g2) * (b - s) for a, b in zip(g2_i, s_i)) / (n - 1) / n
            var_ratio = (var_s / g2 ** 2) + (s ** 2 * var_g2 / g2 ** 4) - 2.0 * s * cov / g2 ** 3
            se_ratio = math.sqrt(max(0.0, var_ratio))
            out["gns/b_simple_se"] = se_ratio
            out["gns/b_simple_lo"] = max(0.0, ratio - 2.0 * se_ratio)
            out["gns/b_simple_hi"] = ratio + 2.0 * se_ratio
        else:
            out["gns/b_simple"] = float("nan")
        return out


@torch.no_grad()
def premise_fingerprint(tensors: Sequence[torch.Tensor], *, group=None, k: int = 4) -> tuple[bool, torch.Tensor]:
    """Cheap identity check of a model sample across the ranks of a process group: a fixed
    Gaussian sketch of each tensor's flattened values (sum of ``k`` projections) is all-gathered
    and compared. Returns (all ranks equal, this rank's fingerprint). Without a distributed
    group it returns (True, fingerprint)."""
    parts = []
    for t in tensors:
        v = t.detach().float().reshape(-1)
        n = int(v.numel())
        if n == 0:
            parts.append(torch.zeros(k, device=v.device))
            continue
        # fold EVERY element into 4096 lanes (a strided subsample would miss changes)
        width = 4096
        pad = (-n) % width
        vv = torch.cat([v, v.new_zeros(pad)]) if pad else v
        vv = vv.view(-1, width).sum(0)
        r = _sketch_matrix(width, k, vv.device)
        parts.append(vv @ r)
    fp = torch.stack(parts).sum(0) if parts else torch.zeros(k)
    try:
        import torch.distributed as dist
    except Exception:  # noqa: BLE001
        return True, fp
    if group is None or not dist.is_available() or not dist.is_initialized():
        return True, fp
    ws = dist.get_world_size(group)
    gathered = [torch.zeros_like(fp) for _ in range(ws)]
    dist.all_gather(gathered, fp, group=group)
    ref = gathered[0]
    ok = all(torch.allclose(g, ref, rtol=1e-4, atol=1e-6) for g in gathered[1:])
    return bool(ok), fp


# --------------------------------------------------------------------------------------
# 4. outer-step stats for the relay Health feed and the dashboard collector
# --------------------------------------------------------------------------------------

OUTER_CLASSES = ("rda", "avg")
OUTER_KEYS = ("cons", "amp", "momentum_to_fresh", "cos_F_u", "mu_eff", "F_norm", "M_norm", "D_norm",
              "s_debt", "rho", "xs", "cap_mom", "cap_debt", "cap_stale")


def outer_stats_from_record(record_json: str | Mapping) -> dict[str, float]:
    """``outer.<cls>.<key>`` numbers from one trunk version record (its ``stats``)."""
    try:
        d = json.loads(record_json) if isinstance(record_json, (str, bytes)) else dict(record_json)
    except Exception:  # noqa: BLE001
        return {}
    st = d.get("stats") or {}
    out: dict[str, float] = {}
    for cls in OUTER_CLASSES:
        for k in OUTER_KEYS:
            v = st.get(f"{cls}.{k}")
            if v is None:
                v = st.get(f"{cls}.step.{k}", st.get(f"{cls}.merge.{k}"))
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out[f"outer.{cls}.{k}"] = float(v)
    return out


def outer_step_health_metrics(store, run_ids: Iterable[str], *, cache: dict | None = None) -> dict[str, float]:
    """Medians across fragments of the latest committed version's outer stats, plus
    ``outer.version_max`` / ``outer.fragments``. ``store`` is the relay's BackboneStore
    (``trunk_heads(run_id)`` and ``trunk_version_row(run_id, fragment_id, version)``); the
    per-(run, fragment, version) parse is memoised in ``cache`` so repeated Health polls cost
    a few sqlite point reads."""
    cache = {} if cache is None else cache
    per_key: dict[str, list[float]] = {}
    version_max = 0
    fragments = 0
    for run_id in run_ids:
        try:
            heads = store.trunk_heads(run_id)
        except Exception:  # noqa: BLE001
            continue
        for fid, head in heads.items():
            ver = int(head.get("version", 0))
            if ver <= 0:
                continue
            ck = (run_id, int(fid), ver)
            stats = cache.get(ck)
            if stats is None:
                try:
                    row = store.trunk_version_row(run_id, int(fid), ver)
                except Exception:  # noqa: BLE001
                    row = None
                stats = outer_stats_from_record(row["record_json"]) if row else {}
                # keep the cache bounded: one entry per (run, fragment)
                for old in [k for k in cache if k[0] == run_id and k[1] == int(fid)]:
                    del cache[old]
                cache[ck] = stats
            if not stats:
                continue
            fragments += 1
            version_max = max(version_max, ver)
            for k, v in stats.items():
                per_key.setdefault(k, []).append(v)
    out = {k: float(statistics.median(v)) for k, v in per_key.items()}
    if fragments:
        out["outer.fragments"] = float(fragments)
        out["outer.version_max"] = float(version_max)
    return out


def outer_series_rows(region: str, doc: Mapping[str, Any], ts: float) -> list[tuple]:
    """Collector helper: ``series`` rows (node, ts, step, metric, value) for every
    ``outer.*`` metric in a relay Health doc, under node ``relay:<region>``."""
    metrics = doc.get("metrics") or {}
    node = f"relay:{region}"
    step = metrics.get("outer.version_max")
    rows = []
    for k, v in metrics.items():
        if isinstance(k, str) and k.startswith("outer.") and isinstance(v, (int, float)) and math.isfinite(float(v)):
            rows.append((node, float(ts), int(step) if step is not None else None, k, float(v)))
    return rows


__all__ = [
    "LaneTelemetry", "ExpertOutputProbe", "RepairedGNS", "two_batch_stats", "premise_fingerprint",
    "specialization_metrics", "js_divergence", "usage_entropy", "outer_stats_from_record",
    "outer_step_health_metrics", "outer_series_rows", "OUTER_KEYS", "OUTER_CLASSES",
]
