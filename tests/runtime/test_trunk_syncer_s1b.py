"""S1b gates (ops/a0/SYNCER_BUILD_TRACKS_20260904.md): merge / outer / publish.

The load-bearing test is CONTROL parity: the syncer's merge_class + outer_step
in `control` mode must reproduce `_apply_merged_fragment`'s applied update on
the SAME packets (real `_encode_fragment_lanes` encoder, real relay
`CsrdaAccumulator`, real `_csrda_merged_from_result` consumer) to fp32
tolerance in EVERY regime the harness can construct: uncapped and capped
RDA, equal and unequal DD weights, positive and negative alignment, zero
windows, over consecutive versions so the momentum coupling is exercised;
separately, `install(encode(D))` lands within half an hq4 block step of `D`.
"""

from __future__ import annotations

import copy
import json
import math
import random

import numpy as np
import pytest
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.backbone.csrda_merge import CsrdaAccumulator
from mesh.runtime.canonical_root import Bounds, Member, canonical_json
from mesh.runtime.coupled_sparse_rda import (
    TensorFragmentView,
    _apply_merged_fragment,
    _csrda_merged_from_result,
    _csrda_wire_packet,
    _encode_fragment_lanes,
    consensus_tempered_rda,
)
from mesh.runtime.trunk_client import fragment_digest_of
from mesh.runtime.trunk_syncer.admission import Cohort, ThroughputClass
from mesh.runtime.trunk_syncer.install import decode_blob, install
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    LANE_DEBT,
    LANE_FRESH,
    FragmentClassView,
    MergeResult,
    PacketBinding,
    PacketBindingError,
    SyncerConfig,
    class_views,
    dd_weight,
    decode_class_packet,
    encode_class_packets,
    majority_density,
    merge_class,
    nominal_full_weight,
    rda_evidence,
    w_full_from_roster,
    weighted_consensus_rda,
)
from mesh.runtime.trunk_syncer.outer import ControllerState, StepResult, outer_step
from mesh.runtime.trunk_syncer.publish import hq4_step_bound, publication_digest, publish
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of

try:
    from mesh.runtime.trunk_syncer.learner import FragmentLayout
except ImportError:  # pragma: no cover - S2 lands in parallel
    FragmentLayout = None

BLOCK = 128
DENSITY = 0.25
LANE_NAME = {CLS_RDA: "normal", CLS_AVG: "sensitive"}
LEARNER_TAG = "trunk-learner-v1"


def _learner_semantic(cls: str, lane: str) -> int:
    return wire.semantic_hash({"encoder": LEARNER_TAG, "cls": cls, "lane": lane})


# --------------------------------------------------------------------------
# geometry + the two paths on identical packets
# --------------------------------------------------------------------------

class Geometry:
    """A tiny fragment: two rda tensors and one avg tensor. Key order is the
    canonical (sorted) order; the avg key sorts FIRST so the class views
    interleave in the flat vector (publish must not assume rda-first)."""

    def __init__(self, avg_first: bool = True):
        self.shapes = {
            ("a.emb" if avg_first else "z.emb"): (8, 25),   # avg, 200
            "l0.w": (20, 30),                                # rda, 600
            "l1.w": (300,),                                  # rda, 300
        }
        self.keys = tuple(sorted(self.shapes))
        self.numels = tuple(math.prod(self.shapes[k]) for k in self.keys)
        self.offsets = tuple(int(x) for x in np.cumsum((0,) + self.numels[:-1]))
        self.numel = int(sum(self.numels))
        self.sensitive = {k for k in self.keys if k.endswith(".emb")}
        self.cls_of = {k: (CLS_AVG if k in self.sensitive else CLS_RDA) for k in self.keys}
        self.views = {}
        for cls in (CLS_RDA, CLS_AVG):
            ks = [k for k in self.keys if self.cls_of[k] == cls]
            self.views[cls] = FragmentClassView(
                cls=cls, fragment_id=3, keys=tuple(ks),
                offsets=tuple(self.offsets[self.keys.index(k)] for k in ks),
                numels=tuple(self.numels[self.keys.index(k)] for k in ks),
                shapes=tuple(self.shapes[k] for k in ks), numel=self.numel, block_size=BLOCK, value_bits=4,
            )
        self.fragment_views = [TensorFragmentView(name=k, key_override=k) for k in self.keys]
        self.rows = [(k, o, n, self.shapes[k], self.cls_of[k]) for k, o, n in zip(self.keys, self.offsets, self.numels)]

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: flat[o:o + n].view(self.shapes[k]) for k, o, n in zip(self.keys, self.offsets, self.numels)}

    def flatten(self, named) -> torch.Tensor:
        return torch.cat([named[k].reshape(-1).float() for k in self.keys])

    def class_mask(self, cls: str) -> torch.Tensor:
        m = torch.zeros(self.numel, dtype=torch.bool)
        for k, o, n in zip(self.keys, self.offsets, self.numels):
            if self.cls_of[k] == cls:
                m[o:o + n] = True
        return m


def _csrc_from_encoding(enc, geom: Geometry, cls: str, *, box: int, boundary: int, debt: bool) -> bytes:
    """S2's framing: one CSRC per (class, lane); the debt frame carries the
    debt packets in the `fresh` slot; the learner's semantic tag."""
    source = enc.debt_packets if debt else enc.fresh_packets
    keys = []
    for key in geom.views[cls].keys:
        pkt = source.get(key)
        if pkt is None:
            return b""
        keys.append(wire.ContributionKey(
            numel=int(pkt.numel), n_blocks=int(pkt.n_blocks), lane=geom.views[cls].wire_lane,
            fresh=_csrda_wire_packet(pkt, value_bits=4), debt=None,
        ))
    return wire.encode_contribution(wire.Contribution(
        fragment_id=3, boundary_index=boundary, box_id=box, geometry_hash=geom.views[cls].geometry_hash(),
        semantic_hash=_learner_semantic(cls, LANE_DEBT if debt else LANE_FRESH), topology_digest=0, ref_hash=0,
        summary=np.zeros(8, dtype=np.float32), block_size=BLOCK, value_bits=4, keys=keys,
    ))


def _validated_contribution(enc, geom: Geometry, *, box: int, boundary: int) -> wire.Contribution:
    """What `_csrda_merge_exchange` ships: every key in fragment-view order,
    fresh + debt packets, summary[0] = the normal lane's raw norm."""
    zero = torch.zeros(())
    summary = np.zeros(8, dtype=np.float32)
    summary[0] = float(enc.raw_norms.get("normal", zero))
    summary[1] = float(enc.normal_sparse_norm)
    keys = []
    for view in geom.fragment_views:
        key = view.key
        fp = enc.fresh_packets[key]
        dp = enc.debt_packets.get(key)
        keys.append(wire.ContributionKey(
            numel=int(fp.numel), n_blocks=int(fp.n_blocks),
            lane=wire.LANE_SENSITIVE if key in geom.sensitive else wire.LANE_NORMAL,
            fresh=_csrda_wire_packet(fp, value_bits=4),
            debt=_csrda_wire_packet(dp, value_bits=4) if dp is not None else None,
        ))
    return wire.Contribution(
        fragment_id=3, boundary_index=boundary, box_id=box, geometry_hash=7, semantic_hash=9, topology_digest=0,
        ref_hash=0, summary=summary, block_size=BLOCK, value_bits=4, keys=keys,
    )


class TwoPaths:
    """Drives the validated box path and the syncer path over versions."""

    def __init__(self, geom: Geometry, scfg: SyncerConfig, *, peers: int = 4, seed: int = 0, w_full: float = 0.0,
                 tokens=None):
        self.geom = geom
        self.scfg = scfg
        self.ccfg = scfg.coupled_config()
        self.peers = peers
        self.gen = torch.Generator().manual_seed(seed)
        self.w_full = w_full
        self.tokens = list(tokens) if tokens is not None else [2400] * peers
        # validated state: shared refs (fp32 zeros), shared momentum, per-peer debts
        self.refs = {k: torch.zeros(geom.shapes[k]) for k in geom.keys}
        self.momentum = {k: torch.zeros(geom.shapes[k]) for k in geom.keys}
        # syncer state
        self.u = {cls: torch.zeros(geom.numel) for cls in (CLS_RDA, CLS_AVG)}
        self.ctl = ControllerState(fragment_id=3, w_full=w_full)
        self.direction = torch.randn(geom.numel, generator=self.gen)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen)

    def encode_peer(self, boundary: int, *, signal: float = 0.02, noise: float = 0.01, debt_scale: float = 0.004,
                    zero_window: bool = False):
        g = self.direction * signal + self._randn(self.geom.numel) * noise
        if zero_window:
            g = torch.zeros(self.geom.numel)
        e = self._randn(self.geom.numel) * debt_scale
        params = {k: (self.refs[k] + v) for k, v in self.geom.named(g).items()}
        debts = {k: v.clone() for k, v in self.geom.named(e).items()}
        return _encode_fragment_lanes(
            parameters=params, fragment_views=self.geom.fragment_views, sensitive_names=self.geom.sensitive,
            references=self.refs, debts=debts, momentum_buffers=self.momentum, boundary_index=boundary,
            config=self.ccfg,
        )

    def weights(self) -> list[float]:
        return [dd_weight(t, 24, 1.0, quality_exp=self.scfg.weight_quality_exp) for t in self.tokens]

    def validated_step(self, encs, boundary: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Returns (applied update flat, momentum after flat, metrics). The DD
        weights enter the relay accumulator normalized so the consumer's
        integer denominators (n_contrib, n_nz) reproduce the weighted means."""
        w = self.weights()
        nz = [i for i, enc in enumerate(encs) if float(enc.raw_norms["normal"]) > 0.0]
        sum_w_all = sum(w)
        sum_w_nz = sum(w[i] for i in nz) or 1.0
        acc = None
        for box, enc in enumerate(encs):
            contrib = _validated_contribution(enc, self.geom, box=box, boundary=boundary)
            if acc is None:
                acc = CsrdaAccumulator.from_contribution(contrib)
            acc.add(
                contrib, composer_id=100 + box, node_id=box,
                weight=w[box] * len(encs) / sum_w_all, weight_normal=w[box] * max(1, len(nz)) / sum_w_nz,
            )
        result = wire.decode_result(acc.to_result_bytes(result_dtype=wire.RESULT_F32))
        enc0 = encs[0]
        merged = _csrda_merged_from_result(result, enc0, key_order=list(self.geom.keys), config=self.ccfg, boundary_index=boundary)
        refs_before = self.geom.flatten(self.refs)
        metrics = _apply_merged_fragment(
            enc0, fragment_views=self.geom.fragment_views, fresh_merged=merged[0], debt_merged=merged[1],
            rda_metrics=merged[2], peer_alignment_stats=merged[3], boundary_index=boundary, config=self.ccfg,
            force_fresh_only=False, debt_pressure_ages=None, included=True,
        )
        update = self.geom.flatten(self.refs) - refs_before
        return update, self.geom.flatten(self.momentum), metrics

    def cohort(self, encs, boundary: int, *, steps=24) -> Cohort:
        envs, packets, weights = [], {}, {}
        for box, enc in enumerate(encs):
            tok = self.tokens[box]
            lanes = []
            for cls in (CLS_RDA, CLS_AVG):
                fresh = _csrc_from_encoding(enc, self.geom, cls, box=box, boundary=boundary, debt=False)
                debt = _csrc_from_encoding(enc, self.geom, cls, box=box, boundary=boundary, debt=True)
                packets[(f"o{box}", cls)] = (fresh, debt)
                lane = LANE_NAME[cls]
                e_norm = math.sqrt(sum(float(enc.debt_views[k].float().square().sum()) for k in self.geom.views[cls].keys))
                lanes.append(LanePacket(
                    cls=cls, g_norm=float(enc.raw_norms[lane]), e_norm=e_norm, fresh_cid=cid_of(fresh),
                    debt_cid=cid_of(debt) if debt else "", fresh_bytes=len(fresh), debt_bytes=len(debt),
                ))
            envs.append(Envelope(
                run_epoch=1, term=1, fragment_id=3, version=boundary - 1, node_id=box, incarnation=1,
                offer_id=f"o{box}", c_tokens=tok, c_steps=steps, base_digest="d",
                lanes=tuple(sorted(lanes, key=lambda x: x.cls)),
            ))
            weights[f"o{box}"] = dd_weight(tok, steps, 1.0, quality_exp=self.scfg.weight_quality_exp)
        envs.sort(key=lambda e: e.node_id)
        return Cohort(fragment_id=3, version=boundary - 1, envelopes=tuple(envs), packets=packets, weights=weights, owners=len(envs))

    def syncer_step(self, cohort: Cohort, version: int, *, cfg: SyncerConfig | None = None, commit: bool = True):
        cfg = cfg or self.scfg
        ctl = copy.deepcopy(self.ctl)
        merges, steps = {}, {}
        for cls in (CLS_RDA, CLS_AVG):
            merges[cls] = merge_class(cohort, cls, cfg, view=self.geom.views[cls], w_full=self.w_full, version=version)
            steps[cls] = outer_step(self.u[cls], merges[cls], cfg, ctl, version=version, cls=cls)
        if commit:
            for cls in steps:
                self.u[cls] = steps[cls].u_new
            self.ctl = ctl
        return merges, steps

    def flip_momentum(self, scale: float = -3.0) -> None:
        """Turn the stored velocity against the fleet (negative alignment) on BOTH paths."""
        for k in self.geom.keys:
            self.momentum[k].mul_(scale)
        for cls in self.u:
            self.u[cls] = self.u[cls] * scale


def _syncer_update(steps, eta: float) -> torch.Tensor:
    return sum((s.D_exact + s.M * eta) for s in steps.values())


def _assert_install_within_hq4_step(pub_old: torch.Tensor, blob: bytes, x: torch.Tensor, rows, pub_new=None):
    """deq(blob) within half an hq4 block step of x per coordinate, and the
    installed bf16 within that plus one bf16 half-ulp of the result."""
    idx, vals = decode_blob(blob)
    deq = torch.zeros(x.numel())
    deq[idx] = vals
    bound = hq4_step_bound(x, rows, BLOCK)
    assert bool(((deq - x).abs() <= bound * (1 + 1e-5) + 1e-12).all())
    installed = install(pub_old.clone(), blob)
    if pub_new is not None:
        assert torch.equal(installed, pub_new)
    exact = pub_old.float() + x
    half_ulp = (exact.abs() * 2.0 ** -8) + 1e-30  # bf16 has 8 bits of mantissa (7 stored)
    assert bool(((installed.float() - exact).abs() <= bound * (1 + 1e-5) + half_ulp + 1e-12).all())


def _assert_parity(tp: TwoPaths, steps, merges, update_v, momentum_v, metrics, cfg, *, rtol=2e-4):
    update_s = _syncer_update(steps, cfg.outer_lr)
    torch.testing.assert_close(update_s, update_v, rtol=rtol, atol=1e-6)
    for cls in steps:
        torch.testing.assert_close(steps[cls].D, (steps[cls].D_exact + steps[cls].M * cfg.outer_lr))
    momentum_s = tp.u[CLS_RDA] + tp.u[CLS_AVG]
    torch.testing.assert_close(momentum_s, momentum_v, rtol=rtol, atol=1e-6)
    for cls, lane in ((CLS_RDA, "normal"), (CLS_AVG, "sensitive")):
        if steps[cls].stats["Dd_offered_norm"] > 0.0:
            assert steps[cls].s_debt == pytest.approx(metrics[f"{lane}_accepted_debt_scale"], rel=1e-4, abs=1e-6)
        assert steps[cls].stats["mu_eff"] == pytest.approx(metrics[f"{lane}_effective_momentum"], rel=1e-5, abs=1e-7)
    m = merges[CLS_RDA]
    if m.n_nonzero:
        assert m.cons == pytest.approx(metrics["direction_consensus"], rel=1e-4)
    return update_s


@pytest.fixture
def geom():
    return Geometry()


@pytest.fixture
def control_cfg():
    return SyncerConfig(memory_mode="control", block_size=BLOCK, min_cohort=3, density_schedule=f"0:{DENSITY}")


# --------------------------------------------------------------------------
# CONTROL parity with the validated apply, every regime
# --------------------------------------------------------------------------

@pytest.mark.parametrize("first_version", [1, 64])
def test_control_matches_validated_apply_over_versions(geom, control_cfg, first_version):
    tp = TwoPaths(geom, control_cfg, peers=4, seed=11)
    pub = torch.zeros(geom.numel, dtype=torch.bfloat16)
    assert tp.ccfg.sensitive_density == DENSITY  # the avg class follows the schedule on both sides
    for version in range(first_version, first_version + 3):
        encs = [tp.encode_peer(version) for _ in range(tp.peers)]
        cohort = tp.cohort(encs, version)
        update_v, momentum_v, metrics = tp.validated_step(encs, version)
        merges, steps = tp.syncer_step(cohort, version)
        m = merges[CLS_RDA]
        assert m.n_nonzero == 4 == m.n_rda and m.radial_target == "raw"
        assert m.N == pytest.approx(metrics["rda_mean_raw_norm"], rel=1e-5)
        update_s = _assert_parity(tp, steps, merges, update_v, momentum_v, metrics, control_cfg)
        # the published blob lands the DENSE update within half an hq4 block step
        p = publish(pub, steps, control_cfg, views=geom.views, version=version, keep_buffers=True)
        torch.testing.assert_close(p.values, update_s)
        _assert_install_within_hq4_step(pub, p.blob, update_s, geom.rows, pub_new=p.pub_new)
        assert p.stats["dense"] == 1.0
    assert steps[CLS_RDA].stats["M_norm"] > 0.0  # momentum coupling was live


def test_control_parity_in_the_capped_rda_regime(geom, control_cfg):
    """Decorrelated peers at A_max = 1.5: the validated consumer caps
    (accepted < requested) and the syncer must follow it exactly."""
    tp = TwoPaths(geom, control_cfg, peers=4, seed=17)
    for version in (1, 2):
        encs = [tp.encode_peer(version, signal=0.0, noise=0.01) for _ in range(4)]
        cohort = tp.cohort(encs, version)
        update_v, momentum_v, metrics = tp.validated_step(encs, version)
        merges, steps = tp.syncer_step(cohort, version)
        m = merges[CLS_RDA]
        assert metrics["rda_accepted_amplification"] < metrics["rda_requested_amplification"] * 0.999, "test needs the capped regime"
        assert m.amp_max * m.cons < 1.0
        assert m.F_norm == pytest.approx(m.N * m.amp_max * m.cons, rel=1e-5)
        _assert_parity(tp, steps, merges, update_v, momentum_v, metrics, control_cfg)


def test_control_parity_with_unequal_weights_and_negative_alignment(geom, control_cfg):
    tp = TwoPaths(geom, control_cfg, peers=4, seed=23, tokens=[600, 2400, 1200, 4800])
    assert len(set(tp.weights())) == 4
    for version in (64, 65, 66):
        if version == 65:
            tp.flip_momentum()
        encs = [tp.encode_peer(version) for _ in range(4)]
        cohort = tp.cohort(encs, version)
        update_v, momentum_v, metrics = tp.validated_step(encs, version)
        merges, steps = tp.syncer_step(cohort, version)
        if version == 65:
            assert steps[CLS_RDA].stats["cos_F_u"] < 0.0 and metrics["normal_fresh_momentum_cos"] < 0.0
            assert steps[CLS_RDA].stats["mu_eff"] == 0.0
        elif version == 66:
            assert steps[CLS_RDA].stats["mu_eff"] > 0.0  # realigned after the decay
        _assert_parity(tp, steps, merges, update_v, momentum_v, metrics, control_cfg)


def test_control_parity_with_a_zero_window_peer_is_the_documented_deviation(geom, control_cfg):
    """One peer with an exactly zero window: the syncer drops its zero packet
    from every class mean (design 4.2 'zero packets dropped before phi; |A|
    after dropping'); the validated consumer keeps it in n_contrib. The
    deviation is exactly the weight fraction of the nonzero peers on the
    radial statistic N and on the avg plain mean (U, debt means agree)."""
    tp = TwoPaths(geom, control_cfg, peers=4, seed=29)
    encs = [tp.encode_peer(1) for _ in range(3)] + [tp.encode_peer(1, zero_window=True)]
    cohort = tp.cohort(encs, 1)
    update_v, momentum_v, metrics = tp.validated_step(encs, 1)
    merges, steps = tp.syncer_step(cohort, 1)
    m = merges[CLS_RDA]
    assert m.n_admitted == 4 and m.n_nonzero == 3 == m.n_rda and m.n_used["o3"] == 0.0
    frac = 3.0 / 4.0  # equal weights: sum_w_nonzero / sum_w_all
    assert m.N == pytest.approx(metrics["rda_mean_raw_norm"] / frac, rel=1e-5)
    assert m.cons == pytest.approx(metrics["direction_consensus"], rel=1e-4)
    assert metrics["rda_accepted_amplification"] == pytest.approx(metrics["rda_requested_amplification"], rel=1e-6)
    update_s = _syncer_update(steps, control_cfg.outer_lr)
    rda_mask, avg_mask = geom.class_mask(CLS_RDA), geom.class_mask(CLS_AVG)
    # version 1: no momentum; debt means agree; F scales by 1/frac on both classes
    torch.testing.assert_close(steps[CLS_RDA].Dd_applied[rda_mask] / steps[CLS_RDA].s_debt,
                               (merges[CLS_RDA].Dd)[rda_mask], rtol=1e-5, atol=1e-7)
    ratio = (update_s[rda_mask] - control_cfg.outer_lr * steps[CLS_RDA].Dd_applied[rda_mask]) / (
        update_v[rda_mask] - control_cfg.outer_lr * steps[CLS_RDA].Dd_applied[rda_mask] * (
            metrics["normal_accepted_debt_scale"] / steps[CLS_RDA].s_debt))
    assert float(ratio[torch.isfinite(ratio)].median()) == pytest.approx(1.0 / frac, rel=2e-3)
    assert merges[CLS_AVG].n_nonzero == 3
    torch.testing.assert_close(merges[CLS_AVG].F[avg_mask] * frac, update_v[avg_mask] / control_cfg.outer_lr
                               - steps[CLS_AVG].Dd_applied[avg_mask] * (metrics["sensitive_accepted_debt_scale"] / steps[CLS_AVG].s_debt),
                               rtol=2e-3, atol=1e-6)


def test_control_parity_all_zero_windows_is_a_zero_update(geom, control_cfg):
    tp = TwoPaths(geom, control_cfg, peers=4, seed=31)
    tp.u[CLS_RDA] = torch.randn(geom.numel, generator=tp.gen) * geom.class_mask(CLS_RDA)
    for k in geom.keys:
        if geom.cls_of[k] == CLS_RDA:
            tp.momentum[k].copy_(geom.named(tp.u[CLS_RDA])[k])
    encs = [tp.encode_peer(2, zero_window=True) for _ in range(4)]
    cohort = tp.cohort(encs, 2)
    update_v, momentum_v, metrics = tp.validated_step(encs, 2)
    merges, steps = tp.syncer_step(cohort, 2)
    assert merges[CLS_RDA].n_nonzero == 0 and merges[CLS_RDA].is_zero and not merges[CLS_RDA].cancelled
    assert not update_v.any() and not momentum_v.any()
    assert not _syncer_update(steps, control_cfg.outer_lr).any()
    assert not tp.u[CLS_RDA].any()  # u decayed by mu_eff = 0 (cos(0, u) = 0), as validated
    for cls in steps:
        assert float(steps[cls].M.norm()) == 0.0 and float(steps[cls].Dd_applied.norm()) == 0.0
    p = publish(torch.zeros(geom.numel, dtype=torch.bfloat16), steps, control_cfg, views=geom.views, version=2)
    assert p.is_update and p.stats["zero_update"] == 1.0  # S1a records it as NOOP cohort


def test_ef_only_is_control_with_mu_zero(geom, control_cfg):
    ef_cfg = SyncerConfig(**{**control_cfg.to_dict(), "memory_mode": "ef_only"})
    tp_c = TwoPaths(geom, control_cfg, seed=37)
    tp_e = TwoPaths(geom, ef_cfg, seed=37)
    for version in (64, 65):
        encs = [tp_c.encode_peer(version) for _ in range(4)]
        cohort = tp_c.cohort(encs, version)
        merges_c, steps_c = tp_c.syncer_step(cohort, version)
        merges_e, steps_e = tp_e.syncer_step(cohort, version)
        assert merges_e[CLS_RDA].radial_target == "raw"
        torch.testing.assert_close(merges_e[CLS_RDA].F, merges_c[CLS_RDA].F)
        torch.testing.assert_close(merges_e[CLS_AVG].F, merges_c[CLS_AVG].F)
        assert merges_e[CLS_RDA].mass == 1.0 == steps_e[CLS_RDA].stats["mass"]
        assert float(steps_e[CLS_RDA].M.norm()) == 0.0 and steps_e[CLS_RDA].stats["mu_eff"] == 0.0
        assert steps_e[CLS_RDA].stats["xs"] == 0.0 and steps_e[CLS_RDA].stats["gate"] == steps_c[CLS_RDA].stats["gate"]
        torch.testing.assert_close(steps_e[CLS_RDA].u_new, merges_c[CLS_RDA].F)  # u' = 0 * u + F


def test_control_radial_target_is_raw_and_excess_logged(geom, control_cfg):
    tp = TwoPaths(geom, control_cfg, seed=3)
    encs = [tp.encode_peer(1) for _ in range(4)]
    cohort = tp.cohort(encs, 1)
    m = merge_class(cohort, CLS_RDA, control_cfg, view=geom.views[CLS_RDA])
    raw = [float(e.lanes[1].g_norm) for e in cohort.envelopes]  # lanes sorted: avg, rda
    assert m.N == pytest.approx(sum(raw) / len(raw), rel=1e-6)
    assert m.stats["radial_excess"] == pytest.approx(m.F_norm - m.qbar_norm)
    assert m.F_norm > m.qbar_norm  # radial restoration above the packet mean


# --------------------------------------------------------------------------
# merge semantics (section 4.2)
# --------------------------------------------------------------------------

def _plain_cohort(view: FragmentClassView, vectors, *, g_norms=None, tokens=None, min_debt=False, boundary=1,
                  unit=True, e_norms=None, extra_lanes=None):
    """Cohort of parameter-space vectors for one class (unit-direction encoded
    when `unit`), no debt unless `min_debt`. `extra_lanes[i]` adds lanes of
    the OTHER class (with their packets) to envelope i."""
    envs, packets, weights = [], {}, {}
    for i, vec in enumerate(vectors):
        node = i
        vec = vec.float()
        gn = float(vec.norm()) if g_norms is None else float(g_norms[i])
        if g_norms is not None and gn > 0.0 and float(vec.norm()) > 0.0:
            vec = vec / float(vec.norm()) * gn  # parameter-space norm == the declared g_norm
        per_key = []
        for off, n in zip(view.offsets, view.numels):
            seg = vec[off:off + n]
            per_key.append(seg / gn if (unit and gn > 0) else seg)
        fresh = encode_class_packets(per_key, view, density=DENSITY, box_id=node, boundary_index=boundary)
        debt = b""
        if min_debt:
            debt = encode_class_packets(
                [torch.full((n,), 0.001) for n in view.numels], view, density=DENSITY * 0.25, box_id=node,
                boundary_index=boundary, semantic=LANE_DEBT,
            )
        packets[(f"o{node}", view.cls)] = (fresh, debt)
        tok = 2400 if tokens is None else tokens[i]
        lanes = [LanePacket(
            cls=view.cls, g_norm=gn, e_norm=(0.0 if e_norms is None else float(e_norms[i])), fresh_cid=cid_of(fresh),
            debt_cid=cid_of(debt) if debt else "", fresh_bytes=len(fresh), debt_bytes=len(debt),
        )]
        for lane, pair in (extra_lanes[i] if extra_lanes else ()):
            lanes.append(lane)
            packets[(f"o{node}", lane.cls)] = pair
        envs.append(Envelope(
            run_epoch=1, term=1, fragment_id=view.fragment_id, version=boundary - 1, node_id=node, incarnation=1,
            offer_id=f"o{node}", c_tokens=tok, c_steps=24, base_digest="d", lanes=tuple(sorted(lanes, key=lambda x: x.cls)),
        ))
        weights[f"o{node}"] = dd_weight(tok, 24, 1.0)
    envs.sort(key=lambda e: e.node_id)
    return Cohort(fragment_id=view.fragment_id, version=boundary - 1, envelopes=tuple(envs), packets=packets, weights=weights, owners=len(envs))


def _param_space_packets(cohort: Cohort, view: FragmentClassView) -> list[torch.Tensor]:
    out = []
    for env in cohort.envelopes:
        fresh, _debt = cohort.packets[(env.offer_id, view.cls)]
        sv = decode_class_packet(fresh, view)
        dense = torch.zeros(view.numel)
        lane = next(x for x in env.lanes if x.cls == view.cls)
        dense[sv.pos] = sv.vals * np.float32(lane.g_norm) if view.is_unit_domain else sv.vals
        out.append(dense)
    return out


def test_exact_cancellation_is_flagged_and_never_an_update(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    q = torch.randn(768, generator=torch.Generator().manual_seed(1))
    p = torch.randn(768, generator=torch.Generator().manual_seed(2))
    cohort = _plain_cohort(view, [q, -q, p, -p], g_norms=[1.0, 1.0, 1.0, 1.0])
    m = merge_class(cohort, CLS_RDA, control_cfg, view=view)
    assert m.n_nonzero == 4 == m.n_rda
    assert m.qbar_norm == 0.0 and m.cons == 0.0
    assert m.amp == 0.0 and m.F_norm == 0.0 and m.cancelled
    assert torch.count_nonzero(m.F) == 0 and torch.count_nonzero(m.Qbar) == 0
    step = outer_step(torch.zeros(768), m, control_cfg, ControllerState(), version=1, cls=CLS_RDA)
    assert step.stats["cancelled"] == 1.0
    pub = torch.ones(768, dtype=torch.bfloat16)
    pb = publish(pub, {CLS_RDA: step}, control_cfg, views=view, version=1)
    assert pb.stats["zero_update"] == 1.0 and pb.stats["cancelled"] == 1.0
    assert torch.equal(pb.pub_new, pub)


def test_below_min_cohort_is_plain_mean(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(5)
    vecs = [torch.randn(768, generator=gen) for _ in range(2)]
    cohort = _plain_cohort(view, vecs)
    m = merge_class(cohort, CLS_RDA, control_cfg, view=view)
    assert m.n_nonzero == 2 < control_cfg.min_cohort
    qs = _param_space_packets(cohort, view)
    w = [cohort.weights[e.offer_id] for e in cohort.envelopes]
    qbar = sum(wi * qi for wi, qi in zip(w, qs)) / sum(w)
    torch.testing.assert_close(m.F, qbar, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(m.Qbar, qbar, rtol=1e-5, atol=1e-7)
    assert m.amp == 1.0


def test_rda_cap_is_the_validated_cons_rule_and_qbar_is_a_flip(control_cfg):
    """Low consensus: three nearly orthogonal peers with unequal norms. F must
    point along phi(U) with ||F|| = N * A_max * cons (validated rule, every
    mode); `rda_cap_ref="qbar"` gives the packet-mean cap; DD-PLAIN is
    uncapped at the sent-norm target."""
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(9)
    base = torch.randn(768, generator=gen)
    vecs = [base * 0.05 + torch.randn(768, generator=gen) for _ in range(3)]
    g_norms = [1.0, 2.0, 4.0]
    cfg = SyncerConfig(memory_mode="control", block_size=BLOCK, min_cohort=3, density_schedule=f"0:{DENSITY}", rda_amp="1.5:4.0@64")
    assert cfg.rda_cap_ref == "cons"
    cohort = _plain_cohort(view, vecs, g_norms=g_norms)
    m = merge_class(cohort, CLS_RDA, cfg, view=view)
    qs = _param_space_packets(cohort, view)
    w = [cohort.weights[e.offer_id] for e in cohort.envelopes]
    u = sum(wi * qi / qi.norm() for wi, qi in zip(w, qs)) / sum(w)
    qbar = sum(wi * qi for wi, qi in zip(w, qs)) / sum(w)
    n = sum(wi * gi for wi, gi in zip(w, g_norms)) / sum(w)
    assert m.cons == pytest.approx(float(u.norm()), rel=1e-5)
    assert m.qbar_norm == pytest.approx(float(qbar.norm()), rel=1e-5)
    assert m.N == pytest.approx(n, rel=1e-6)
    assert m.amp_max == 1.5 and 1.5 * m.cons < 1.0, "test needs the capped regime"
    cos = torch.dot(m.F, u) / (m.F.norm() * u.norm())
    assert float(cos) == pytest.approx(1.0, abs=1e-6)
    assert m.F_norm == pytest.approx(n * 1.5 * m.cons, rel=1e-5)
    for mode in ("candidate", "ef_only"):
        mm = merge_class(cohort, CLS_RDA, SyncerConfig(**{**cfg.to_dict(), "memory_mode": mode}), view=view, w_full=1.0)
        assert mm.F_norm == pytest.approx(mm.N * 1.5 * mm.cons, rel=1e-5)
    m2 = merge_class(cohort, CLS_RDA, SyncerConfig(**{**cfg.to_dict(), "rda_cap_ref": "qbar"}), view=view)
    assert m2.F_norm == pytest.approx(min(n, 1.5 * m.qbar_norm), rel=1e-5)
    m3 = merge_class(cohort, CLS_RDA, SyncerConfig(**{**cfg.to_dict(), "memory_mode": "dd_plain"}), view=view)
    n_sent = sum(wi * float(qi.norm()) for wi, qi in zip(w, qs)) / sum(w)
    assert m3.radial_target == "sent" and m3.F_norm == pytest.approx(n_sent, rel=1e-5)
    assert merge_class(cohort, CLS_RDA, cfg, view=view, version=64).amp_max == 4.0


def test_weighted_rda_primitive_matches_merge_with_unequal_weights(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(12)
    base = torch.randn(768, generator=gen)
    vecs = [base * 0.3 + torch.randn(768, generator=gen) for _ in range(4)]
    tokens = [600, 2400, 1200, 4800]        # unequal DD weights (tok^2 / steps)
    g_norms = [0.5, 1.0, 1.5, 2.0]
    cohort = _plain_cohort(view, vecs, g_norms=g_norms, tokens=tokens)
    qs = torch.stack(_param_space_packets(cohort, view))
    w = torch.tensor([cohort.weights[e.offer_id] for e in cohort.envelopes], dtype=torch.float64)
    assert len(set(w.tolist())) == 4
    for radial, norms in (("raw", g_norms), ("sent", [float(q.norm()) for q in qs])):
        cfg = SyncerConfig(**{**control_cfg.to_dict(), "radial_target": radial})
        m = merge_class(cohort, CLS_RDA, cfg, view=view)
        f_ref, met = weighted_consensus_rda(qs, w, torch.tensor(norms, dtype=torch.float64), max_amplification=m.amp_max, min_cohort=3)
        torch.testing.assert_close(m.F, f_ref, rtol=1e-4, atol=1e-6)
        assert m.cons == pytest.approx(met["cons"], rel=1e-5) and m.N == pytest.approx(met["N"], rel=1e-5)
        assert m.qbar_norm == pytest.approx(met["qbar_norm"], rel=1e-5) and m.amp == pytest.approx(met["amp"], rel=1e-5)
    f_eq, _ = weighted_consensus_rda(qs, torch.ones(4, dtype=torch.float64), torch.tensor(g_norms, dtype=torch.float64), max_amplification=1.5, min_cohort=3)
    f_w, _ = weighted_consensus_rda(qs, w, torch.tensor(g_norms, dtype=torch.float64), max_amplification=1.5, min_cohort=3)
    assert not torch.allclose(f_eq, f_w, rtol=1e-3)
    # with equal weights it IS the old unweighted primitive
    old, _ = consensus_tempered_rda(qs, torch.tensor(g_norms), max_amplification=1.5)
    torch.testing.assert_close(f_eq, old, rtol=1e-4, atol=1e-6)
    z, met = weighted_consensus_rda(torch.stack([qs[0], torch.zeros(768), qs[1]]), torch.tensor([1.0, 5.0, 1.0]), torch.tensor([1.0, 0.0, 1.0]), max_amplification=1.5, min_cohort=3)
    assert met["n_nonzero"] == 2 and torch.allclose(z, (qs[0] + qs[1]) / 2)
    c, met = weighted_consensus_rda(torch.stack([qs[0], -qs[0]]), torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0]), max_amplification=1.5, min_cohort=1)
    assert met["cons"] == 0.0 and not c.any()


def test_avg_class_is_plain_mean_and_unit_domain_off(control_cfg):
    view = FragmentClassView.single(CLS_AVG, [200], block_size=BLOCK)
    gen = torch.Generator().manual_seed(4)
    vecs = [torch.randn(200, generator=gen) * s for s in (0.5, 1.0, 2.0)]
    cohort = _plain_cohort(view, vecs, unit=False)
    assert not view.is_unit_domain
    m = merge_class(cohort, CLS_AVG, control_cfg, view=view)
    qs = _param_space_packets(cohort, view)
    w = [cohort.weights[e.offer_id] for e in cohort.envelopes]
    qbar = sum(wi * qi for wi, qi in zip(w, qs)) / sum(w)
    torch.testing.assert_close(m.F, qbar, rtol=1e-5, atol=1e-7)
    assert m.F is m.Qbar or torch.equal(m.F, m.Qbar)
    assert m.n_rda == 0  # no rda lanes in this cohort


def test_zero_packets_dropped_before_phi_but_debt_still_folds_and_rho_excludes_them(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(6)
    vecs = [torch.randn(768, generator=gen) for _ in range(3)] + [torch.zeros(768)]
    cohort = _plain_cohort(view, vecs, g_norms=[1.0, 1.0, 1.0, 0.0], min_debt=True, e_norms=[0.1, 0.1, 0.1, 5.0])
    m = merge_class(cohort, CLS_RDA, control_cfg, view=view)
    assert m.n_admitted == 4 and m.n_nonzero == 3 == m.n_rda
    assert m.n_used["o3"] == 0.0 and all(m.n_used[f"o{i}"] > 0 for i in range(3))
    assert m.N == pytest.approx(1.0)  # the zero packet does not pull N down (design 4.2)
    assert m.rho == pytest.approx(0.1)  # the idle box's leftover EF does not inflate rho
    assert m.Dd_norm > 0.0
    cohort3 = _plain_cohort(view, vecs[:3], g_norms=[1.0, 1.0, 1.0], min_debt=True)
    m3 = merge_class(cohort3, CLS_RDA, control_cfg, view=view)
    torch.testing.assert_close(m.Dd, m3.Dd, rtol=1e-5, atol=1e-8)  # identical offers -> same mean over all admitted
    assert m.rows[3]["dropped"] == "zero_packet"
    idle = _plain_cohort(view, [torch.zeros(768)] * 3, g_norms=[0.0] * 3, e_norms=[1.0] * 3)
    mi = merge_class(idle, CLS_RDA, control_cfg, view=view)
    assert math.isnan(mi.rho) and mi.stats["rho_defined"] == 0.0 and mi.n_nonzero == 0


def test_a_rda_governs_min_cohort_mass_and_density_for_both_classes(control_cfg):
    """Four envelopes carry a nonzero avg packet but only two carry a nonzero
    rda packet: |A_rda| = 2 < min_cohort, so the rda merge is a plain mean,
    the avg merge reports n_rda = 2 and both take mass from A_rda's weight."""
    numel = 768 + 200
    v_rda = FragmentClassView.single(CLS_RDA, [512, 256], offset=0, numel=numel, block_size=BLOCK)
    v_avg = FragmentClassView.single(CLS_AVG, [200], offset=768, numel=numel, block_size=BLOCK)
    gen = torch.Generator().manual_seed(7)
    rda_vecs = [torch.randn(numel, generator=gen) for _ in range(2)] + [torch.zeros(numel)] * 2
    extra = []
    for i in range(4):
        seg = torch.randn(200, generator=gen)
        fresh = encode_class_packets([seg], v_avg, density=1.0, box_id=i)
        extra.append([(LanePacket(cls=CLS_AVG, g_norm=float(seg.norm()), e_norm=0.0, fresh_cid=cid_of(fresh), debt_cid="", fresh_bytes=len(fresh), debt_bytes=0), (fresh, b""))])
    tokens = [2400, 1200, 4800, 4800]
    cohort = _plain_cohort(v_rda, rda_vecs, g_norms=[1.0, 1.0, 0.0, 0.0], tokens=tokens, extra_lanes=extra)
    w = {e.offer_id: cohort.weights[e.offer_id] for e in cohort.envelopes}
    ev = rda_evidence(cohort, control_cfg)
    assert set(ev) == {"o0", "o1"}
    w_full = 10 * (w["o0"] + w["o1"])
    m_rda = merge_class(cohort, CLS_RDA, control_cfg, view=v_rda, w_full=w_full)
    m_avg = merge_class(cohort, CLS_AVG, control_cfg, view=v_avg, w_full=w_full)
    assert m_rda.n_rda == 2 == m_avg.n_rda and m_avg.n_nonzero == 4
    assert m_rda.amp == 1.0 and torch.allclose(m_rda.F, m_rda.Qbar)  # plain mean below min_cohort
    assert m_rda.mass == pytest.approx(0.1) == m_avg.mass
    assert m_rda.sum_w_rda == pytest.approx(w["o0"] + w["o1"]) == m_avg.sum_w_rda
    assert "a_rda_proxy_mismatch" not in m_rda.stats
    # density: what each class's frames were actually encoded at (avg frames here are dense)
    assert m_rda.density == DENSITY and m_avg.density == 1.0 and m_rda.stats["density_reported"] == DENSITY
    assert majority_density({"a": (1.0, 0.125), "b": (3.0, 0.0625), "c": (1.5, 0.125)}, 0.5) == 0.0625
    assert majority_density({"a": (1.0, 0.125), "b": (1.0, 0.0625)}, 0.5) == 0.0625  # tie -> lower density
    assert majority_density({"a": (1.0, None)}, 0.5) == 0.5
    # the wire's density (S1a's Envelope.density) drives the majority
    envs = [Envelope(**{**{f: getattr(e, f) for f in ("run_epoch", "term", "fragment_id", "version", "node_id", "incarnation",
                                                          "offer_id", "c_tokens", "c_steps", "base_digest", "lanes")},
                        "density": 0.0625 if e.node_id == 0 else 0.125}) for e in cohort.envelopes]
    wired = Cohort(fragment_id=0, version=0, envelopes=tuple(envs), packets=cohort.packets, weights=cohort.weights, owners=4)
    mw = merge_class(wired, CLS_AVG, control_cfg, view=v_avg, w_full=w_full)
    assert mw.stats["density_reported"] == 0.0625 and mw.density == 1.0   # reported (o0 outweighs o1) vs the avg frames


def test_dd_weight_mass_fail_closed_rms_clip_and_roster_w_full(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(8)
    vecs = [torch.randn(768, generator=gen) for _ in range(3)]
    tokens = [2400, 1200, 4800]
    e_norms = [0.2, 0.4, 0.6]
    cohort = _plain_cohort(view, vecs, tokens=tokens, e_norms=e_norms)
    assert dd_weight(2400, 24, 1.0) == 2400 * 100.0
    assert dd_weight(2400, 24, 0.5, quality_exp=0.5) == pytest.approx(2400 * 10.0 * 0.5)
    w = [dd_weight(t, 24, 1.0) for t in tokens]
    w_full = nominal_full_weight([100 * 24] * 4, H=24)   # tok_nom = max_tokens_per_step * H
    assert w_full == pytest.approx(4 * 2400 ** 2 / 24)
    roster = {0: Member(incarnation=1, weight=1.0, owner=True), 1: Member(incarnation=1, weight=1.0, owner=False),
              2: Member(incarnation=1, weight=1.0, owner=True)}
    tput = {0: ThroughputClass(100), 1: ThroughputClass(100), 2: ThroughputClass(50)}
    assert w_full_from_roster(roster, tput, H=24, learner_weight=0.5) == pytest.approx(2400 ** 2 / 24 * (1 + 0.5 + 0.25))
    # a member without a ThroughputClass is refused at admission (never contributes): skipped
    # with a warning by default, refused under strict=True
    assert w_full_from_roster({**roster, 9: Member(incarnation=1)}, tput, H=24, learner_weight=0.5) == pytest.approx(2400 ** 2 / 24 * (1 + 0.5 + 0.25))
    with pytest.raises(ValueError):
        w_full_from_roster({**roster, 9: Member(incarnation=1)}, tput, H=24, strict=True)
    m = merge_class(cohort, CLS_RDA, control_cfg, view=view, w_full=w_full)
    assert m.sum_w == pytest.approx(sum(w))
    assert m.mass == pytest.approx(min(1.0, sum(w) / w_full))
    g = [float(e.lanes[0].g_norm) for e in cohort.envelopes]
    assert m.rho == pytest.approx(sum(wi * ei for wi, ei in zip(w, e_norms)) / sum(wi * gi for wi, gi in zip(w, g)))
    # W_full unknown: control flags mass = 1, candidate refuses
    mc = merge_class(cohort, CLS_RDA, control_cfg, view=view)
    assert mc.mass == 1.0 and mc.stats["w_full_missing"] == 1.0
    with pytest.raises(ValueError):
        merge_class(cohort, CLS_RDA, SyncerConfig(**{**control_cfg.to_dict(), "memory_mode": "candidate"}), view=view)
    clipped = SyncerConfig(**{**control_cfg.to_dict(), "rms_clip": 1e-3})
    mcl = merge_class(cohort, CLS_RDA, clipped, view=view)
    assert mcl.N == pytest.approx(1e-3 * math.sqrt(768))
    assert all(v == pytest.approx(1e-3 * math.sqrt(768)) for v in mcl.n_used.values())


def test_sent_norm_target_changes_only_the_radius(geom, control_cfg):
    tp = TwoPaths(geom, control_cfg, seed=21)
    encs = [tp.encode_peer(1) for _ in range(4)]
    cohort = tp.cohort(encs, 1)
    raw = merge_class(cohort, CLS_RDA, control_cfg, view=geom.views[CLS_RDA])
    sent_cfg = SyncerConfig(**{**control_cfg.to_dict(), "radial_target": "sent"})
    sent = merge_class(cohort, CLS_RDA, sent_cfg, view=geom.views[CLS_RDA])
    cand = merge_class(cohort, CLS_RDA, SyncerConfig(**{**control_cfg.to_dict(), "memory_mode": "candidate"}), view=geom.views[CLS_RDA], w_full=1e9)
    assert raw.radial_target == "raw" and sent.radial_target == "sent" and cand.radial_target == "sent"
    cos = torch.dot(raw.F, sent.F) / (raw.F.norm() * sent.F.norm())
    assert float(cos) == pytest.approx(1.0, abs=1e-6)
    torch.testing.assert_close(raw.Qbar, sent.Qbar)
    assert sent.N < raw.N  # a 25% top-k carries less than the raw window
    assert sent.F_norm < raw.F_norm
    torch.testing.assert_close(sent.F, cand.F)
    for row_r, row_s in zip(raw.rows, sent.rows):
        assert row_r["n_used"] == row_r["g_norm"] and row_s["n_used"] == row_s["sent_norm"]


def test_decode_class_packet_matches_wire_dequantize_and_binds_the_frame():
    view = FragmentClassView.single(CLS_RDA, [300, 130], block_size=BLOCK, fragment_id=5)  # partial last blocks
    gen = torch.Generator().manual_seed(2)
    vec = torch.randn(430, generator=gen)
    blob = encode_class_packets([vec[:300], vec[300:]], view, density=0.3, box_id=1, boundary_index=4)
    sv = decode_class_packet(blob, view)
    contrib = wire.decode_contribution(blob)
    dense = torch.zeros(430)
    dense[sv.pos] = sv.vals
    expect = []
    for ck in contrib.keys:
        flat, _mask = wire.dequantize_packet(ck.fresh, numel=ck.numel, n_blocks=ck.n_blocks, block_size=BLOCK)
        expect.append(torch.from_numpy(flat.copy()))
    assert torch.equal(dense, torch.cat(expect))
    assert int(sv.pos.unique().numel()) == sv.nnz
    sv2 = decode_class_packet(blob, None)  # no-view fallback infers the geometry from the frame
    assert torch.equal(sv2.pos, sv.pos) and torch.equal(sv2.vals, sv.vals)
    good = PacketBinding(fragment_id=5, version=4, box_id=1, lane=LANE_FRESH, cid=cid_of(blob))
    decode_class_packet(blob, view, binding=good)
    for bad in (
        PacketBinding(6, 4, 1, LANE_FRESH, cid_of(blob)),        # wrong fragment
        PacketBinding(5, 5, 1, LANE_FRESH, cid_of(blob)),        # wrong produced version
        PacketBinding(5, 4, 2, LANE_FRESH, cid_of(blob)),        # wrong box
        PacketBinding(5, 4, 1, LANE_DEBT, cid_of(blob)),         # a fresh frame presented as debt
        PacketBinding(5, 4, 1, LANE_FRESH, "deadbeef"),          # cid mismatch
    ):
        with pytest.raises(PacketBindingError):
            decode_class_packet(blob, view, binding=bad)
    with pytest.raises(PacketBindingError):   # avg frame routed into the rda class
        decode_class_packet(blob, FragmentClassView.single(CLS_AVG, [300, 130], block_size=BLOCK, fragment_id=5), cls_name=CLS_AVG)
    with pytest.raises(PacketBindingError):   # geometry hash (key names) mismatch
        decode_class_packet(blob, FragmentClassView.single(CLS_RDA, [300, 130], block_size=BLOCK, fragment_id=5, keys=("x", "y")))


def test_merge_halts_the_round_on_a_bound_packet_mismatch(control_cfg):
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK)
    gen = torch.Generator().manual_seed(13)
    cohort = _plain_cohort(view, [torch.randn(768, generator=gen) for _ in range(3)])
    forged = dict(cohort.packets)
    other = encode_class_packets([torch.randn(512, generator=gen), torch.randn(256, generator=gen)], view, density=DENSITY, box_id=1)
    forged[("o1", CLS_RDA)] = (other, b"")   # bytes that do not match o1's declared cid
    bad = Cohort(fragment_id=0, version=0, envelopes=cohort.envelopes, packets=forged, weights=cohort.weights, owners=3)
    m = merge_class(bad, CLS_RDA, control_cfg, view=view)
    assert m.binding_error.startswith("o1:") and m.is_zero and not m.F.any()
    step = outer_step(torch.zeros(768), m, control_cfg, ControllerState(), version=1, cls=CLS_RDA)
    p = publish(torch.ones(768, dtype=torch.bfloat16), {CLS_RDA: step}, control_cfg, views=view, version=1)
    assert p.verdict.startswith("noop:halt:packet_binding:rda:o1:") and p.blob == b""


# --------------------------------------------------------------------------
# outer step (section 4.5)
# --------------------------------------------------------------------------

def _merge_stub(F: torch.Tensor, Dd: torch.Tensor | None = None, *, mass=1.0, rho=0.0, version=1, density=0.0):
    Dd = torch.zeros_like(F) if Dd is None else Dd
    return MergeResult(
        cls=CLS_RDA, F=F, Dd=Dd, Qbar=F.clone(), cons=1.0, N=float(F.norm()), amp=1.0, mass=mass, rho=rho,
        n_admitted=4, n_nonzero=4, n_rda=4, density=density, version=version, is_zero=False,
        support=(F != 0) | (Dd != 0),
    )


def _cfg(mode: str, **kw) -> SyncerConfig:
    kw.setdefault("density_schedule", f"0:{DENSITY}")
    return SyncerConfig(memory_mode=mode, block_size=BLOCK, **kw)


def _frozen_ctl(cfg: SyncerConfig, r0: float, version: int = 70, density: float | None = None) -> ControllerState:
    ctl = ControllerState(fragment_id=0)
    cs = ctl.cls_state(CLS_RDA)
    dens = cfg.density_at_version(version) if density is None else density
    st = cs.stage(dens)
    st.r0, st.frozen, st.count = r0, True, cfg.r0_warmup_versions
    cs.r0, cs.r0_frozen, cs.r0_density = r0, True, dens
    return ctl


def test_candidate_mass_scales_intake_control_ignores_it():
    F = torch.randn(1000, generator=torch.Generator().manual_seed(1))
    u0 = torch.zeros(1000)
    for mode in ("candidate", "control"):
        full = outer_step(u0, _merge_stub(F, mass=1.0), _cfg(mode), ControllerState(), version=1, cls=CLS_RDA)
        half = outer_step(u0, _merge_stub(F, mass=0.5), _cfg(mode), ControllerState(), version=1, cls=CLS_RDA)
        if mode == "candidate":
            torch.testing.assert_close(half.u_new, full.u_new * 0.5)
            torch.testing.assert_close(half.M, full.M * 0.5)
            assert full.stats["gate"] == 1.0 and full.stats["mu_eff"] == pytest.approx(0.2)  # u = 0 => gate 1
            assert full.stats["M_norm"] > 0
        else:
            torch.testing.assert_close(half.u_new, full.u_new)
            assert full.stats["mu_eff"] == 0.0 and full.stats["M_norm"] == 0.0  # validated: cos(F, 0) = 0
        torch.testing.assert_close(half.D_exact, full.D_exact)  # intake never touches the exact lane


def test_excess_debt_damping_zero_at_steady_state_dies_when_rho_doubles():
    F = torch.randn(1000, generator=torch.Generator().manual_seed(2))
    u = F * 5.0  # aligned, large: the momentum cap binds
    cfg = _cfg("candidate")
    base = outer_step(u, _merge_stub(F, rho=0.5, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
    steady = outer_step(u, _merge_stub(F, rho=0.5, version=70), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert steady.stats["xs"] == 0.0 and steady.stats["r0"] == 0.5
    torch.testing.assert_close(steady.M, base.M)
    torch.testing.assert_close(steady.u_new, base.u_new)
    assert steady.stats["momentum_scale"] < 1.0  # the cap is binding in this setup
    assert steady.stats["M_norm"] == pytest.approx(steady.stats["cap_mom"], rel=1e-5)
    half = outer_step(u, _merge_stub(F, rho=0.75, version=70), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert half.stats["xs"] == pytest.approx(0.5)
    assert half.stats["M_norm"] == pytest.approx(0.5 * steady.stats["cap_mom"], rel=1e-5)
    torch.testing.assert_close(half.M, half.u_new * half.stats["mu_eff"])  # no windup
    dead = outer_step(u, _merge_stub(F, rho=1.0, version=70), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert dead.stats["xs"] == 1.0
    assert dead.stats["M_norm"] == 0.0 and float(dead.u_new.norm()) == 0.0
    below = outer_step(u, _merge_stub(F, rho=0.3, version=70), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert below.stats["xs"] == 0.0
    for mode in ("control", "ef_only"):  # blind to rho
        ctrl = outer_step(u, _merge_stub(F, rho=1.0, version=70), _cfg(mode), _frozen_ctl(_cfg(mode), 0.5), version=70, cls=CLS_RDA)
        assert ctrl.stats["xs"] == 0.0 and ctrl.stats["r0_frozen"] == 0.0
    warm = outer_step(u, _merge_stub(F, rho=1.0, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
    assert warm.stats["xs"] == 0.0  # warming: no damping
    other = outer_step(u, _merge_stub(F, rho=1.0, version=70, density=0.0625), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert other.stats["xs"] == 0.0 and other.stats["density"] == 0.0625  # another stage: its own r0
    undefined = outer_step(u, _merge_stub(F, rho=math.nan, version=70), cfg, _frozen_ctl(cfg, 0.5), version=70, cls=CLS_RDA)
    assert undefined.stats["xs"] == 0.0


def test_s_debt_is_the_final_applied_coefficient_in_every_mode():
    gen = torch.Generator().manual_seed(3)
    F = torch.randn(1000, generator=gen)
    u = F * 5.0
    Dd = F * 3.0 + torch.randn(1000, generator=gen) * 0.05  # above the offer cap AND aligned so the stale cap binds
    for mode in ("control", "candidate", "ef_only"):
        ctl = _frozen_ctl(_cfg(mode), 0.5)
        step = outer_step(u, _merge_stub(F, Dd, rho=0.5, version=70), _cfg(mode), ctl, version=70, cls=CLS_RDA)
        s = step.stats
        assert s["s_pre"] < 1.0
        assert step.s_debt == pytest.approx(s["s_pre"] * s["s_stale"])
        assert step.s_debt == pytest.approx(float(step.Dd_applied.norm()) / float(Dd.norm()), rel=1e-5)
        torch.testing.assert_close(step.Dd_applied + (1.0 - step.s_debt) * Dd, Dd, rtol=1e-5, atol=1e-6)
        assert float((step.M + step.Dd_applied).norm()) <= s["cap_stale"] * (1 + 1e-5)
    dd = outer_step(u, _merge_stub(F, Dd, rho=0.5, version=70), _cfg("dd_plain"), ControllerState(), version=70, cls=CLS_RDA)
    assert dd.s_debt == 1.0 and torch.equal(dd.Dd_applied, Dd)
    damped = outer_step(u, _merge_stub(F, Dd, rho=0.9, version=70), _cfg("candidate"), _frozen_ctl(_cfg("candidate"), 0.5), version=70, cls=CLS_RDA)
    plain = outer_step(u, _merge_stub(F, Dd, rho=0.5, version=70), _cfg("candidate"), _frozen_ctl(_cfg("candidate"), 0.5), version=70, cls=CLS_RDA)
    assert plain.stats["s_stale"] < 1.0
    assert damped.s_debt >= plain.s_debt


def test_zero_branches_in_every_mode_and_the_ablation_arms():
    gen = torch.Generator().manual_seed(4)
    F = torch.randn(1000, generator=gen)
    u = torch.randn(1000, generator=gen)
    Dd = torch.randn(1000, generator=gen) * 0.1
    zero = torch.zeros(1000)
    for mode in ("control", "candidate", "ef_only", "dd_plain"):
        cfg = _cfg(mode)
        # ||F|| = 0 => M = Dd' = 0 in EVERY mode; u decayed by mu_eff; s_debt = 0 (debt offered, none applied)
        st = outer_step(u, _merge_stub(zero, Dd, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
        assert float(st.M.norm()) == 0.0 and float(st.Dd_applied.norm()) == 0.0 and st.s_debt == 0.0
        assert not st.D.any()
        if mode == "dd_plain":
            torch.testing.assert_close(st.u_new, u * 0.9)
        else:
            assert float(st.u_new.norm()) == 0.0  # mu_eff = 0 since cos(0, u) = 0
        st = outer_step(u, _merge_stub(zero, zero, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
        assert st.s_debt == 1.0  # nothing offered, nothing to re-credit
        # ||Dd|| = 0 => s_debt = 1
        st = outer_step(u, _merge_stub(F, zero, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
        assert st.s_debt == 1.0
        # u = 0
        st = outer_step(zero, _merge_stub(F, version=70), cfg, ControllerState(), version=70, cls=CLS_RDA)
        if mode in ("control", "ef_only"):
            assert st.stats["gate"] == 0.0 and st.stats["mu_eff"] == 0.0
            torch.testing.assert_close(st.u_new, F)
        elif mode == "candidate":
            assert st.stats["gate"] == 1.0 and st.stats["mu_eff"] == pytest.approx(0.7)
        else:
            assert st.stats["mu_eff"] == 0.9
            torch.testing.assert_close(st.M, F * 0.9)
            assert st.stats["momentum_scale"] == 1.0 and st.s_debt == 1.0
    # the avg class scales mu and every cap by 0.5
    st = outer_step(F * 5, _merge_stub(F, Dd, version=70), _cfg("control"), ControllerState(), version=70, cls=CLS_AVG)
    assert st.stats["sens"] == 0.5
    assert st.stats["cap_mom"] == pytest.approx(float(F.norm()) * 0.75 * 0.5, rel=1e-5)
    assert st.stats["mu_eff"] == pytest.approx(0.7 * 0.5 * st.stats["gate"])
    # negative alignment decays the stored u (coupled arms)
    st = outer_step(-F * 5, _merge_stub(F, version=70), _cfg("control"), ControllerState(), version=70, cls=CLS_RDA)
    assert st.stats["cos_F_u"] < 0 and st.stats["mu_eff"] == 0.0
    torch.testing.assert_close(st.u_new, F)  # u * 0.25 * mu_eff(0) + F


def test_outer_step_is_pure_on_a_live_controller_and_mutates_only_candidates():
    gen = torch.Generator().manual_seed(5)
    F = torch.randn(1000, generator=gen)
    u = torch.randn(1000, generator=gen)
    Dd = torch.randn(1000, generator=gen)
    u_c, F_c, Dd_c = u.clone(), F.clone(), Dd.clone()
    merge = _merge_stub(F, Dd, rho=0.4)
    cfg = _cfg("candidate", r0_warmup_versions=3, density_schedule="0:0.125,120:0.0625", H=24)
    live = ControllerState()
    assert not live.is_candidate
    before = json.loads(canonical_json(live.to_dict()))
    st = outer_step(u, merge, cfg, live, version=1, cls=CLS_RDA)
    assert json.loads(canonical_json(live.to_dict())) == before   # a halt cannot advance hidden state
    assert st.ctl_next is not live and st.ctl_next.is_candidate and st.ctl_next.cls_state(CLS_RDA).versions == 1
    assert torch.equal(u, u_c) and torch.equal(F, F_c) and torch.equal(Dd, Dd_c)
    cand = copy.deepcopy(live)
    assert cand.is_candidate
    st = outer_step(u, merge, cfg, cand, version=1, cls=CLS_RDA)
    assert st.ctl_next is cand and cand.cls_state(CLS_RDA).versions == 1   # S1a's transaction: in place on the copy
    # r0 per stage: warm-up, freeze, another stage keeps its own state, a returning stage does not restart
    ctl = ControllerState().candidate()
    for v in range(1, 4):
        s = outer_step(u, merge, cfg, ctl, version=v, cls=CLS_RDA)
        assert s.stats["xs"] == 0.0 and s.stats["r0"] == 0.0  # warming
    cs = ctl.cls_state(CLS_RDA)
    assert cs.r0_frozen and cs.r0 == pytest.approx(0.4) and cs.r0_count == 3 and cs.r0_density == 0.125
    s = outer_step(u, _merge_stub(F, Dd, rho=0.9), cfg, ctl, version=4, cls=CLS_RDA)
    assert cs.stages["0.125"].r0 == pytest.approx(0.4) and s.stats["xs"] == pytest.approx(1.0)
    s = outer_step(u, _merge_stub(F, Dd, rho=0.9), cfg, ctl, version=5, cls=CLS_RDA)  # step 120: stage 0.0625
    assert s.stats["density"] == 0.0625 and s.stats["xs"] == 0.0 and cs.stages["0.0625"].count == 1
    s = outer_step(u, _merge_stub(F, Dd, rho=0.9, density=0.125), cfg, ctl, version=6, cls=CLS_RDA)  # back to 0.125
    assert s.stats["xs"] == pytest.approx(1.0) and cs.stages["0.125"].frozen  # no restart
    s = outer_step(u, _merge_stub(F, Dd, rho=math.nan, density=0.0625), cfg, ctl, version=7, cls=CLS_RDA)
    assert cs.stages["0.0625"].count == 1  # undefined rho is not observed
    # checkpoint round trip through canonical JSON
    doc = json.loads(canonical_json(ctl.to_dict()))
    back = ControllerState.from_dict(doc)
    assert back.to_dict() == ctl.to_dict() and not back.is_candidate
    # slow tracking after warm-up when asked for
    tr = _cfg("candidate", r0_warmup_versions=1, r0_track_alpha=0.5)
    ctl2 = ControllerState().candidate()
    outer_step(u, _merge_stub(F, Dd, rho=0.4), tr, ctl2, version=1, cls=CLS_RDA)
    outer_step(u, _merge_stub(F, Dd, rho=0.8), tr, ctl2, version=2, cls=CLS_RDA)
    assert ctl2.cls_state(CLS_RDA).r0 == pytest.approx(0.6)


# --------------------------------------------------------------------------
# publish (section 4.3: dense hq4 of the whole update, no residual)
# --------------------------------------------------------------------------

def _steps_for(geom: Geometry, cfg: SyncerConfig, seed: int, *, version=1, cohort_peers=4):
    tp = TwoPaths(geom, cfg, seed=seed)
    encs = [tp.encode_peer(version) for _ in range(cohort_peers)]
    cohort = tp.cohort(encs, version)
    _merges, steps = tp.syncer_step(cohort, version)
    return steps, cohort, tp


def test_publish_encodes_the_whole_update_densely_and_requires_every_class(geom, control_cfg):
    steps, _cohort, _tp = _steps_for(geom, control_cfg, 31)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(1)) * 0.1).to(torch.bfloat16)
    eta = control_cfg.outer_lr
    a = publish(pub, steps, control_cfg, views=geom.views, version=1, keep_buffers=True)
    b = publish(pub, steps, control_cfg, views=geom.views, version=1)
    assert a.blob == b.blob and a.digest == b.digest
    assert not hasattr(a, "r_new")
    torch.testing.assert_close(a.values, _syncer_update(steps, eta))
    torch.testing.assert_close(a.d_exact, sum(s.D_exact for s in steps.values()))
    assert a.stats["dense"] == 1.0 and a.stats["carried"] == geom.numel and a.stats["touched"] == geom.numel
    torch.testing.assert_close(a.displacement, a.pub_new.float() - pub.float())
    _assert_install_within_hq4_step(pub, a.blob, a.values, geom.rows, pub_new=a.pub_new)
    with pytest.raises(TypeError):
        publish(pub, steps, torch.zeros(geom.numel), views=geom.views)  # the old (pub, steps, r, cfg) shape is gone
    only_rda = {CLS_RDA: steps[CLS_RDA]}
    p = publish(pub, only_rda, control_cfg, views=geom.views, version=1)
    assert p.verdict == "noop:halt:missing_class:avg" and p.blob == b"" and p.pub_new is pub


def test_publish_requantization_residual_within_half_hq4_step_with_momentum(geom, control_cfg):
    tp = TwoPaths(geom, control_cfg, seed=32)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(3)) * 0.1).to(torch.bfloat16)
    for version in (64, 65, 66):  # momentum live from the second version on
        encs = [tp.encode_peer(version) for _ in range(4)]
        _m, steps = tp.syncer_step(tp.cohort(encs, version), version)
        p = publish(pub, steps, control_cfg, views=geom.views, version=version, keep_buffers=True)
        _assert_install_within_hq4_step(pub, p.blob, p.values, geom.rows, pub_new=p.pub_new)
        pub = p.pub_new
    assert p.stats["update_norm"] > p.stats["D_exact_norm"] and p.stats["dense"] == 1.0
    assert p.stats["bytes"] <= 4 * math.ceil(geom.numel / BLOCK) * 3 + geom.numel / 2 + 512  # ~hq4 dense size
    # the floor of the codec scale is part of the bound
    tiny = torch.full((geom.numel,), 3e-12)
    assert bool((hq4_step_bound(tiny, geom.rows, BLOCK) == 0.5e-12).all())


def test_publish_bounds_judge_the_realized_bf16_displacement(geom, control_cfg):
    """Pub = 1.0 (bf16 ulp 2^-7 = 0.0078125): a decoded update of ~0.005 is
    under a 0.006 max_abs bound but the INSTALLED step rounds to 0.0078125
    and must be refused (Review math r1 #3)."""
    numel = geom.numel
    pub = torch.ones(numel, dtype=torch.bfloat16)
    d = torch.zeros(numel)
    d[::7] = 0.005
    step = StepResult(D_exact=d, M=torch.zeros(numel), u_new=torch.zeros(numel), s_debt=1.0, stats={}, cls=CLS_RDA, merge=None, D=d)
    steps = {CLS_RDA: step, CLS_AVG: StepResult(D_exact=torch.zeros(numel), M=torch.zeros(numel), u_new=torch.zeros(numel), s_debt=1.0, stats={}, cls=CLS_AVG, merge=None, D=torch.zeros(numel))}
    ok = publish(pub, steps, control_cfg, views=geom.views, version=1, keep_buffers=True)
    assert ok.is_update and ok.stats["deq_max_abs"] < 0.006 < ok.stats["max_abs"] == pytest.approx(0.0078125)
    assert float(ok.displacement.max()) == pytest.approx(0.0078125)
    strict = SyncerConfig(**{**control_cfg.to_dict(), "max_aggregate_abs": 0.006})
    p = publish(pub, steps, strict, views=geom.views, version=1)
    assert p.verdict == "noop:halt:aggregate_abs_bound" and p.pub_new is pub and p.blob == b""
    # an overflow of the installed state is refused even though the decoded update is finite
    big = torch.full((numel,), 3.0e38, dtype=torch.bfloat16)
    p = publish(big, {k: StepResult(D_exact=torch.full((numel,), 1.0e38), M=torch.zeros(numel), u_new=torch.zeros(numel), s_debt=1.0, stats={}, cls=k, merge=None, D=torch.full((numel,), 1.0e38)) for k in (CLS_RDA, CLS_AVG)}, control_cfg, views=geom.views, version=1)
    assert p.verdict == "noop:halt:nonfinite"


def test_publish_noop_verdict_leaves_everything_unchanged(geom, control_cfg):
    steps, _cohort, _tp = _steps_for(geom, control_cfg, 33)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(5)) * 0.1).to(torch.bfloat16)
    pub_c = pub.clone()
    step_c = {k: (s.D_exact.clone(), s.M.clone(), s.u_new.clone()) for k, s in steps.items()}
    strict = SyncerConfig(**{**control_cfg.to_dict(), "max_aggregate_rms": 1e-9})
    p = publish(pub, steps, strict, views=geom.views, version=1)
    assert p.verdict == "noop:halt:aggregate_rms_bound" and not p.is_update
    assert p.blob == b"" and p.pub_new is pub
    assert p.digest == publication_digest(pub, geom.views)
    assert torch.equal(pub, pub_c)
    for k, s in steps.items():
        assert torch.equal(s.D_exact, step_c[k][0]) and torch.equal(s.M, step_c[k][1]) and torch.equal(s.u_new, step_c[k][2])
    ok = publish(pub, steps, control_cfg, views=geom.views, version=1)
    cum = SyncerConfig(**{**control_cfg.to_dict(), "max_cumulative_rms": ok.stats["rms"] * 1.5, "cumulative_window": 3})
    assert publish(pub, steps, cum, views=geom.views, version=1, rms_history=[ok.stats["rms"]] * 5).verdict.startswith("noop:halt:cumulative")
    assert publish(pub, steps, cum, views=geom.views, version=1, rms_history=[]).is_update
    b = Bounds(bounds_id="t", max_aggregate_abs=ok.stats["max_abs"] * 0.5)
    assert publish(pub, steps, control_cfg, views=geom.views, version=1, bounds=b).verdict == "noop:halt:aggregate_abs_bound"


def test_publish_digest_matches_fresh_install_and_learner_layout(geom, control_cfg):
    steps, _cohort, _tp = _steps_for(geom, control_cfg, 34)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(7)) * 0.1).to(torch.bfloat16)
    p = publish(pub, steps, control_cfg, views=geom.views, version=1)
    fresh = install(pub.clone(), p.blob)
    assert torch.equal(fresh, p.pub_new)
    assert publication_digest(fresh, geom.views) == p.digest
    assert fragment_digest_of(geom.named(fresh)) == p.digest
    assert fragment_digest_of(geom.named(pub)) != p.digest
    fid, boundary, boxes = wire.peek_result_boxes(p.blob)
    assert (fid, boundary, boxes) == (3, 1, (0, 1, 2, 3))
    if FragmentLayout is not None:
        params = {k: torch.zeros(s) for k, s in geom.shapes.items()}
        layout = FragmentLayout.from_views(3, [TensorFragmentView(name=k) for k in geom.keys], params, sensitive_names=list(geom.sensitive))
        views = class_views(layout, block_size=BLOCK)
        assert views[CLS_RDA].offsets == geom.views[CLS_RDA].offsets and views[CLS_AVG].shapes == geom.views[CLS_AVG].shapes
        assert layout.digest(fresh) == p.digest == publication_digest(fresh, views) == publication_digest(fresh, layout)
        assert publish(pub, steps, control_cfg, views=layout, version=1).blob == p.blob


def test_publish_is_deterministic_and_order_independent(geom, control_cfg):
    steps, cohort, tp = _steps_for(geom, control_cfg, 35)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(8)) * 0.1).to(torch.bfloat16)
    a = publish(pub, steps, control_cfg, views=geom.views, version=1)
    b = publish(pub, steps, control_cfg, views=geom.views, version=1)
    assert a.blob == b.blob and a.digest == b.digest
    envs = list(cohort.envelopes)
    random.Random(4).shuffle(envs)
    packets = dict(reversed(list(cohort.packets.items())))
    weights = dict(reversed(list(cohort.weights.items())))
    shuffled = Cohort(fragment_id=3, version=0, envelopes=tuple(sorted(envs, key=lambda e: e.node_id)), packets=packets, weights=weights, owners=4)
    tp2 = TwoPaths(geom, control_cfg, seed=35)
    _m, steps2 = tp2.syncer_step(shuffled, 1)
    c = publish(pub, steps2, control_cfg, views=geom.views, version=1)
    assert c.blob == a.blob and c.digest == a.digest
    for cls in steps:
        assert torch.equal(steps[cls].u_new, steps2[cls].u_new)
    # thread count does not move the bytes (fixed-order scalar reductions)
    saved = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        tp3 = TwoPaths(geom, control_cfg, seed=35)
        _m, steps3 = tp3.syncer_step(cohort, 1)
        assert publish(pub, steps3, control_cfg, views=geom.views, version=1).blob == a.blob
    finally:
        torch.set_num_threads(saved)


@pytest.mark.parametrize("mode", ["control", "candidate"])
def test_fold_workers_and_insertion_order_never_change_the_bytes(geom, mode):
    """The fold is parallel over COORDINATE ranges only: K in {1, 3, 7, 16}
    and a permuted cohort insertion order give identical bytes for F, Dd,
    Qbar, cons, N, the blob and the digest (the coordinate-range gate)."""
    from mesh.runtime.trunk_syncer.merge import class_blocks, coordinate_ranges
    base_cfg = SyncerConfig(memory_mode=mode, block_size=BLOCK, min_cohort=3, density_schedule=f"0:{DENSITY}")
    tp = TwoPaths(geom, base_cfg, seed=41, w_full=1e9, peers=5)
    encs = [tp.encode_peer(64) for _ in range(5)]
    cohort = tp.cohort(encs, 64)
    pub = (torch.randn(geom.numel, generator=torch.Generator().manual_seed(6)) * 0.1).to(torch.bfloat16)
    u0 = {c: torch.randn(geom.numel, generator=torch.Generator().manual_seed(7)) * geom.class_mask(c) for c in (CLS_RDA, CLS_AVG)}
    los, his = class_blocks(geom.views[CLS_RDA])
    assert los.tolist() == [200, 328, 456, 584, 712, 800, 928, 1056] and his.tolist() == [328, 456, 584, 712, 800, 928, 1056, 1100]
    assert [r[:2] for r in coordinate_ranges(geom.views[CLS_RDA], 3)] == [(0, 2), (2, 5), (5, 8)]
    reference = None
    for k, permute in ((1, False), (3, False), (7, True), (16, True), (3, True)):
        cfg = SyncerConfig(**{**base_cfg.to_dict(), "fold_workers": k})
        c = cohort
        if permute:
            envs = list(cohort.envelopes)
            random.Random(k).shuffle(envs)
            c = Cohort(fragment_id=3, version=63, envelopes=tuple(sorted(envs, key=lambda e: e.node_id)),
                       packets=dict(reversed(list(cohort.packets.items()))), weights=dict(reversed(list(cohort.weights.items()))), owners=5)
        merges, steps = {}, {}
        ctl = ControllerState(fragment_id=3, w_full=1e9).candidate()
        for cls in (CLS_RDA, CLS_AVG):
            merges[cls] = merge_class(c, cls, cfg, view=geom.views[cls], w_full=1e9, version=64)
            steps[cls] = outer_step(u0[cls], merges[cls], cfg, ctl, version=64, cls=cls)
        p = publish(pub, steps, cfg, views=geom.views, version=64)
        got = {
            cls: (merges[cls].F.numpy().tobytes(), merges[cls].Dd.numpy().tobytes(), merges[cls].Qbar.numpy().tobytes(),
                  merges[cls].cons, merges[cls].N, merges[cls].support.numpy().tobytes(), steps[cls].u_new.numpy().tobytes())
            for cls in merges
        }
        got["pub"] = (p.blob, p.digest)
        if reference is None:
            reference = got
            assert merges[CLS_RDA].n_nonzero == 5 and merges[CLS_RDA].Dd_norm > 0
        else:
            assert got == reference, f"bytes changed with fold_workers={k} permute={permute}"


def test_launch_flags_merge_rule_debt_lane_and_damping_switch(geom, control_cfg):
    """Canary wrapper flags: MESH_TRUNK_RDA=mean, MESH_TRUNK_DEBT_LANE=0,
    MESH_TRUNK_EXCESS_DEBT_DAMPING=1 (control_c), MESH_TRUNK_RDA_CAP_REF."""
    # env parsing (S1a's syncer_config_from_env defers to SyncerConfig.from_env)
    env = {"MESH_TRUNK_RDA": "mean", "MESH_TRUNK_DEBT_LANE": "0", "MESH_TRUNK_RDA_CAP_REF": "qbar",
           "MESH_TRUNK_MEMORY": "control", "MESH_TRUNK_EXCESS_DEBT_DAMPING": "1", "MESH_CSRDA_LEARNER_WEIGHT": "0.5",
           "MESH_TRUNK_SENSITIVE_DENSITY": "0.125", "MESH_TRUNK_FOLD_WORKERS": "3", "MESH_TRUNK_OUTER_LR": "0.5",
           "MESH_TRUNK_DENSITY_SCHEDULE": "0:0.125,4096:0.0625"}
    cfg = SyncerConfig.from_env(env)
    assert cfg.merge_rule == "mean" and not cfg.debt_lane and cfg.debt_density_ratio == 0.0
    assert cfg.rda_cap_ref == "qbar" and cfg.memory_mode == "control" and cfg.damping_enabled()
    assert cfg.learner_weight == 0.5 and cfg.sensitive_density == 0.125 and cfg.fold_workers == 3 and cfg.outer_lr == 0.5
    assert SyncerConfig.from_env({}).merge_rule == "rda" and SyncerConfig.from_env({}).debt_lane
    assert SyncerConfig.from_env({"MESH_TRUNK_DEBT_LANE": "1"}).debt_density_ratio == 0.25
    assert not SyncerConfig(memory_mode="control").damping_enabled()
    assert SyncerConfig(memory_mode="candidate").damping_enabled()
    assert not SyncerConfig(memory_mode="candidate", excess_debt_damping="0").damping_enabled()
    with pytest.raises(ValueError):
        SyncerConfig(debt_lane=False).validate()   # single-lane needs debt_density_ratio 0
    try:
        from mesh.runtime.trunk_syncer.syncer import syncer_config_from_env
        assert syncer_config_from_env(env=env).merge_rule == "mean"
    except ImportError:
        pass

    # merge_rule=mean: the rda class is the plain weighted mean (F == Qbar, amp 1); avg unchanged
    tp = TwoPaths(geom, control_cfg, seed=51)
    encs = [tp.encode_peer(1) for _ in range(4)]
    cohort = tp.cohort(encs, 1)
    rda = merge_class(cohort, CLS_RDA, control_cfg, view=geom.views[CLS_RDA])
    mean_cfg = SyncerConfig(**{**control_cfg.to_dict(), "merge_rule": "mean"})
    mean = merge_class(cohort, CLS_RDA, mean_cfg, view=geom.views[CLS_RDA])
    torch.testing.assert_close(mean.F, rda.Qbar)
    torch.testing.assert_close(mean.Qbar, rda.Qbar)
    assert mean.amp == 1.0 and mean.stats["merge_mean"] == 1.0 and rda.F_norm > mean.F_norm
    assert mean.cons == pytest.approx(rda.cons)
    torch.testing.assert_close(merge_class(cohort, CLS_AVG, mean_cfg, view=geom.views[CLS_AVG]).F,
                               merge_class(cohort, CLS_AVG, control_cfg, view=geom.views[CLS_AVG]).F)

    # debt_lane=0: debt frames are never folded; an offered frame is fully re-credited (s_debt 0)
    single = SyncerConfig(**{**control_cfg.to_dict(), "debt_lane": False, "debt_density_ratio": 0.0})
    m1 = merge_class(cohort, CLS_RDA, single, view=geom.views[CLS_RDA])
    assert rda.Dd_norm > 0.0 and m1.Dd_norm == 0.0 and not m1.Dd.any() and m1.stats["debt_ignored"] == 4.0
    torch.testing.assert_close(m1.F, rda.F)
    st = outer_step(torch.zeros(geom.numel), m1, single, ControllerState(), version=1, cls=CLS_RDA)
    assert st.s_debt == 0.0 and st.stats["debt_ignored"] == 1.0 and not st.Dd_applied.any()
    no_frames = Cohort(fragment_id=3, version=0, envelopes=cohort.envelopes,
                       packets={k: (v[0], b"") for k, v in cohort.packets.items()}, weights=cohort.weights, owners=4)
    m0 = merge_class(no_frames, CLS_RDA, single, view=geom.views[CLS_RDA])
    assert m0.stats["debt_ignored"] == 0.0
    assert outer_step(torch.zeros(geom.numel), m0, single, ControllerState(), version=1, cls=CLS_RDA).s_debt == 1.0

    # excess_debt_damping: control_c = CONTROL + (c) only
    F = torch.randn(1000, generator=torch.Generator().manual_seed(2))
    u = F * 5.0
    ctrl_c = _cfg("control", excess_debt_damping="1")
    cand = _cfg("candidate")
    cand_off = _cfg("candidate", excess_debt_damping="0")
    a = outer_step(u, _merge_stub(F, rho=1.0, version=70, mass=0.5), ctrl_c, _frozen_ctl(ctrl_c, 0.5), version=70, cls=CLS_RDA)
    assert a.stats["damping"] == 1.0 and a.stats["xs"] == 1.0 and a.stats["M_norm"] == 0.0 and float(a.u_new.norm()) == 0.0
    assert a.stats["mass"] == 1.0                 # (b) stays off in control_c
    b = outer_step(u, _merge_stub(F, rho=1.0, version=70), cand, _frozen_ctl(cand, 0.5), version=70, cls=CLS_RDA)
    assert b.stats["damping"] == 1.0 and b.stats["xs"] == 1.0
    c = outer_step(u, _merge_stub(F, rho=1.0, version=70), cand_off, _frozen_ctl(cand_off, 0.5), version=70, cls=CLS_RDA)
    assert c.stats["damping"] == 0.0 and c.stats["xs"] == 0.0 and c.stats["M_norm"] > 0.0
    plain = outer_step(u, _merge_stub(F, rho=1.0, version=70), _cfg("control"), _frozen_ctl(_cfg("control"), 0.5), version=70, cls=CLS_RDA)
    assert plain.stats["damping"] == 0.0 and plain.stats["xs"] == 0.0
    # control_c at steady state is CONTROL exactly
    d = outer_step(u, _merge_stub(F, rho=0.5, version=70), ctrl_c, _frozen_ctl(ctrl_c, 0.5), version=70, cls=CLS_RDA)
    e = outer_step(u, _merge_stub(F, rho=0.5, version=70), _cfg("control"), _frozen_ctl(_cfg("control"), 0.5), version=70, cls=CLS_RDA)
    assert torch.equal(d.D, e.D) and torch.equal(d.u_new, e.u_new) and d.stats["xs"] == 0.0


def test_age_forced_debt_frame_binds_at_admission_and_merge(control_cfg):
    """Review r-final #5: the age-forced debt lane is hq4 at a DENSER top-k
    (2x the normal debt density, or full density), never 8-bit. Such frames
    pass S1a's admission identity check and this merge's binder and fold
    like any debt frame; an 8-bit frame is refused at BOTH binders."""
    from mesh.runtime.trunk_syncer.syncer import csrc_packet_identity
    view = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK, fragment_id=0)
    gen = torch.Generator().manual_seed(61)
    vecs = [torch.randn(768, generator=gen) for _ in range(3)]
    debt_vec = torch.randn(768, generator=gen) * 0.01
    normal = _plain_cohort(view, vecs, min_debt=True)
    base_dd = merge_class(normal, CLS_RDA, control_cfg, view=view).Dd_norm
    for dens in (DENSITY * 0.25 * 2, 1.0):   # 2x the normal debt density, and full density
        packets = dict(normal.packets)
        envs = []
        for env in normal.envelopes:
            debt = encode_class_packets([debt_vec[:512], debt_vec[512:]], view, density=dens, box_id=env.node_id, semantic=LANE_DEBT)
            fresh = packets[(env.offer_id, CLS_RDA)][0]
            packets[(env.offer_id, CLS_RDA)] = (fresh, debt)
            lane = env.lanes[0]
            lane2 = LanePacket(cls=CLS_RDA, g_norm=lane.g_norm, e_norm=float(debt_vec.norm()), fresh_cid=lane.fresh_cid,
                               debt_cid=cid_of(debt), fresh_bytes=lane.fresh_bytes, debt_bytes=len(debt))
            env2 = Envelope(**{**{f: getattr(env, f) for f in ("run_epoch", "term", "fragment_id", "version", "node_id", "incarnation",
                                                                "offer_id", "c_tokens", "c_steps", "base_digest")}, "lanes": (lane2,)})
            assert csrc_packet_identity(env2, lane2, fresh, debt, view) is None   # admission binder
            envs.append(env2)
        forced = Cohort(fragment_id=0, version=0, envelopes=tuple(envs), packets=packets, weights=normal.weights, owners=3)
        m = merge_class(forced, CLS_RDA, control_cfg, view=view)
        assert not m.binding_error and m.n_nonzero == 3
        assert m.Dd_norm > base_dd   # the denser lane carries more of the residual
        decoded = decode_class_packet(packets[("o0", CLS_RDA)][1], view, cls_name=CLS_RDA)
        assert decoded.density == pytest.approx(dens) and decoded.nnz >= int(0.99 * dens * 768)
        step = outer_step(torch.zeros(768), m, control_cfg, ControllerState(), version=1, cls=CLS_RDA)
        assert 0.0 < step.s_debt <= 1.0 and step.Dd_applied.any()
    # an 8-bit forced frame is wire-incompatible with the class geometry: refused at both binders
    view8 = FragmentClassView.single(CLS_RDA, [512, 256], block_size=BLOCK, fragment_id=0, value_bits=8)
    debt8 = encode_class_packets([debt_vec[:512], debt_vec[512:]], view8, density=1.0, box_id=0, semantic=LANE_DEBT)
    env0 = normal.envelopes[0]
    assert csrc_packet_identity(env0, env0.lanes[0], normal.packets[("o0", CLS_RDA)][0], debt8, view) is not None
    with pytest.raises(PacketBindingError, match="value_bits"):
        decode_class_packet(debt8, view, cls_name=CLS_RDA, binding=PacketBinding(0, 1, 0, LANE_DEBT, cid_of(debt8)))


def test_arm_switch_first_version_caps_momentum_exposure_and_restarts_candidate_warmup():
    """Review r-final #8: on the first version after a switch, ||M|| is capped
    at min(cap_mom * ||F||, previous applied ||M||); a previous arm without
    momentum gives M = 0 then a normal ramp; a switch into candidate restarts
    the r0 warm-up; no switch -> no cap."""
    gen = torch.Generator().manual_seed(71)
    F = torch.randn(1000, generator=gen)
    Dd = torch.randn(1000, generator=gen) * 0.05

    def run(cfg, ctl, u, versions, rho=0.5):
        out = []
        for v in versions:
            st = outer_step(u, _merge_stub(F, Dd, rho=rho, version=v), cfg, ctl, version=v, cls=CLS_RDA)
            u = st.u_new
            out.append(st)
        return out, u

    # CONTROL for three early-ramp versions (cap 0.25 ||F||) builds momentum, then a switch to
    # CANDIDATE (config epoch 1) late in the ramp (cap 0.75 ||F||): the switch cap is the binding one
    ctl = ControllerState(fragment_id=0).candidate()
    steps, u = run(_cfg("control"), ctl, torch.zeros(1000), (1, 2, 3))
    m_prev = steps[-1].stats["M_norm"]
    assert m_prev > 0.0 and steps[-1].stats["switched"] == 0.0
    cand = _cfg("candidate", config_epoch=1)
    (first,), u2 = run(cand, ctl, u * 20.0, (67,))
    assert first.stats["switched"] == 1.0 and first.stats["switch_cap"] == pytest.approx(m_prev)
    assert first.stats["cap_mom"] > m_prev
    assert first.stats["M_norm"] == pytest.approx(m_prev, rel=1e-5)   # min(cap_mom, M_prev) = M_prev
    assert first.stats["xs"] == 0.0 and ctl.cls_state(CLS_RDA).switches == 1 and ctl.cls_state(CLS_RDA).stages["0.25"].count == 1
    (second,), _ = run(cand, ctl, u2, (68,))
    assert second.stats["switched"] == 0.0 and second.stats["M_norm"] > first.stats["M_norm"]   # ramps normally after
    # EF_ONLY (no exposed momentum) -> CONTROL: M = 0 on the first version, > 0 on the next
    ctl = ControllerState(fragment_id=0).candidate()
    steps, u = run(_cfg("ef_only"), ctl, torch.zeros(1000), (64, 65, 66))
    assert steps[-1].stats["M_norm"] == 0.0 and float(u.norm()) > 0.0
    (first,), u2 = run(_cfg("control", config_epoch=1), ctl, u, (67,))
    assert first.stats["switched"] == 1.0 and first.stats["M_norm"] == 0.0 and first.stats["switch_cap"] == 0.0
    (second,), _ = run(_cfg("control", config_epoch=1), ctl, u2, (68,))
    assert second.stats["switched"] == 0.0 and second.stats["M_norm"] > 0.0
    # EF_ONLY -> DD_PLAIN (outside the matrix, still safe): no 1.9F/1.71F first step
    ctl = ControllerState(fragment_id=0).candidate()
    _s, u = run(_cfg("ef_only"), ctl, torch.zeros(1000), (64, 65))
    (first,), _ = run(_cfg("dd_plain", config_epoch=1), ctl, u, (66,))
    assert first.stats["M_norm"] == 0.0 and float(first.D.norm()) <= 0.7 * (float(F.norm()) + float(Dd.norm())) * (1 + 1e-6)
    # a switch detected by the mode alone (no epoch bump) and by the epoch alone (same mode)
    ctl = ControllerState(fragment_id=0).candidate()
    run(_cfg("control"), ctl, torch.zeros(1000), (64, 65))
    (by_mode,), _ = run(_cfg("ef_only"), ctl, torch.randn(1000, generator=gen), (66,))
    assert by_mode.stats["switched"] == 1.0
    (by_epoch,), _ = run(_cfg("ef_only", config_epoch=5), ctl, torch.randn(1000, generator=gen), (67,))
    assert by_epoch.stats["switched"] == 1.0
    (steady,), _ = run(_cfg("ef_only", config_epoch=5), ctl, torch.randn(1000, generator=gen), (68,))
    assert steady.stats["switched"] == 0.0
    # the switch state survives a checkpoint round trip
    doc = json.loads(canonical_json(ctl.to_dict()))
    back = ControllerState.from_dict(doc)
    assert back.cls_state(CLS_RDA).mode == "ef_only" and back.cls_state(CLS_RDA).config_epoch == 5


def test_stage_density_comes_from_each_class_own_frames(control_cfg):
    """Review r-final #12: rda frames at 0.0625 (schedule after step 4096)
    while the avg frames stay at 0.125: each class's r0 stage is keyed by the
    density its OWN frames were encoded at, never the envelope's rda density
    nor the syncer's assumption; disagreements are flagged."""
    numel = 768 + 256
    v_rda = FragmentClassView.single(CLS_RDA, [512, 256], offset=0, numel=numel, block_size=BLOCK)
    v_avg = FragmentClassView.single(CLS_AVG, [256], offset=768, numel=numel, block_size=BLOCK)
    gen = torch.Generator().manual_seed(81)
    envs, packets, weights = [], {}, {}
    for node in range(3):
        g = torch.randn(numel, generator=gen)
        gn = float(g[:768].norm())
        fresh_r = encode_class_packets([g[:512] / gn, g[512:768] / gn], v_rda, density=0.0625, box_id=node)
        fresh_a = encode_class_packets([g[768:]], v_avg, density=0.125, box_id=node)
        packets[(f"o{node}", CLS_RDA)] = (fresh_r, b"")
        packets[(f"o{node}", CLS_AVG)] = (fresh_a, b"")
        lanes = (LanePacket(cls=CLS_AVG, g_norm=float(g[768:].norm()), e_norm=0.0, fresh_cid=cid_of(fresh_a), debt_cid="", fresh_bytes=len(fresh_a), debt_bytes=0),
                 LanePacket(cls=CLS_RDA, g_norm=gn, e_norm=0.0, fresh_cid=cid_of(fresh_r), debt_cid="", fresh_bytes=len(fresh_r), debt_bytes=0))
        envs.append(Envelope(run_epoch=1, term=1, fragment_id=0, version=0, node_id=node, incarnation=1, offer_id=f"o{node}",
                             c_tokens=2400, c_steps=24, base_digest="d", lanes=lanes, density=0.0625))
        weights[f"o{node}"] = dd_weight(2400, 24, 1.0)
    cohort = Cohort(fragment_id=0, version=0, envelopes=tuple(envs), packets=packets, weights=weights, owners=3)
    cfg = SyncerConfig(**{**control_cfg.to_dict(), "memory_mode": "candidate", "density_schedule": "0:0.125,4096:0.0625"})
    m_rda = merge_class(cohort, CLS_RDA, cfg, view=v_rda, w_full=1e9)
    m_avg = merge_class(cohort, CLS_AVG, cfg, view=v_avg, w_full=1e9)
    assert m_rda.density == 0.0625 and m_rda.stats["density_reported"] == 0.0625 and m_rda.stats["density_mismatch"] == 0.0
    assert m_avg.density == 0.125                      # from the avg frames, not the envelope's 0.0625
    assert m_rda.stats["density_assumed"] == 0.125 and m_rda.stats["density_assumed_mismatch"] == 1.0   # version 1 ~ step 24
    assert m_avg.stats["density_assumed_mismatch"] == 0.0
    ctl = ControllerState(fragment_id=0, w_full=1e9).candidate()
    outer_step(torch.zeros(numel), m_rda, cfg, ctl, version=1, cls=CLS_RDA)
    outer_step(torch.zeros(numel), m_avg, cfg, ctl, version=1, cls=CLS_AVG)
    assert list(ctl.cls_state(CLS_RDA).stages) == ["0.0625"] and list(ctl.cls_state(CLS_AVG).stages) == ["0.125"]
    # an envelope that reports a density its rda frames do not carry is flagged
    lying = Cohort(fragment_id=0, version=0, envelopes=tuple(
        Envelope(**{**{f: getattr(e, f) for f in ("run_epoch", "term", "fragment_id", "version", "node_id", "incarnation",
                                                   "offer_id", "c_tokens", "c_steps", "base_digest", "lanes")}, "density": 0.125}) for e in envs),
        packets=packets, weights=weights, owners=3)
    m = merge_class(lying, CLS_RDA, cfg, view=v_rda, w_full=1e9)
    assert m.density == 0.0625 and m.stats["density_mismatch"] == 1.0


def test_publish_zero_update_is_flagged_not_committed_as_a_change(geom, control_cfg):
    numel = geom.numel
    pub = (torch.randn(numel, generator=torch.Generator().manual_seed(10)) * 0.1).to(torch.bfloat16)
    zero = torch.zeros(numel)
    steps = {k: StepResult(D_exact=zero, M=zero, u_new=zero, s_debt=1.0, stats={}, cls=k, merge=None, D=zero) for k in (CLS_RDA, CLS_AVG)}
    pz = publish(pub, steps, control_cfg, views=geom.views, version=2)
    assert pz.is_update and pz.stats["zero_update"] == 1.0 and pz.stats["dense"] == 1.0
    assert torch.equal(install(pub, pz.blob), pub) and pz.digest == publication_digest(pub, geom.views)
    # a sparse exact-only step is still published DENSELY (every position carried)
    d = torch.zeros(numel)
    d[::97] = 0.01
    steps[CLS_RDA] = StepResult(D_exact=d, M=zero, u_new=zero, s_debt=1.0, stats={}, cls=CLS_RDA, merge=None, D=d)
    p = publish(pub, steps, control_cfg, views=geom.views, version=2)
    assert p.is_update and p.stats["dense"] == 1.0 and p.stats["carried"] == numel
    changed = (install(pub, p.blob).float() != pub.float())
    assert bool(changed[::97].all()) and int(changed.sum()) == int((d != 0).sum())


def test_control_stores_momentum_on_first_step_and_exposes_it_on_second():
    F = torch.ones(32)
    cfg = _cfg("control")
    first = outer_step(torch.zeros_like(F), _merge_stub(F), cfg, ControllerState(), version=1, cls=CLS_RDA)
    assert first.stats["M_norm"] == 0
    assert float(first.u_new.norm()) > 0
    second = outer_step(first.u_new, _merge_stub(F), cfg, first.ctl_next, version=2, cls=CLS_RDA)
    assert second.stats["M_norm"] > 0
    assert second.stats["gate"] == pytest.approx(1)


def test_mass_uses_nominal_batch_and_excludes_reserved_slots():
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import nominal_full_weight, w_full_from_roster
    from mesh.runtime.canonical_root import Member
    roster = {i: Member(incarnation=0, weight=1., owner=True) for i in range(3)}
    throughput = {0: ThroughputClass(1000, 100), 1: ThroughputClass(1000, 200),
                  2: ThroughputClass(1000, 100, active_for_mass=False)}
    assert w_full_from_roster(roster, throughput, H=24) == nominal_full_weight([2400, 4800], H=24)
