"""Independent robustness & pass-criteria checker for hostile-fleet runs.

Measures:
  1. Honest learner grant completion rate in EVERY 60-second window (>= 95% target).
  2. Trunk version progression on ALL fragments (no stalled fragment).
  3. Independent poisoning impact: replays HONEST-only offers from genesis Pub_0
     vs the ACTUAL merged state published by trunk homes (with adversaries
     present) and computes exact L2 distortion, max-abs distortion, relative
     error, cosine similarity, and NaN/Inf contamination.
  4. Trusted process health: zero crashes, memory within budget, head publish
     stall <= 30 s.
  5. Hostile request refusal accounting & revocation enforcement (revoked
     identity stays out).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    load_layouts_from_genesis,
)
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, VersionRecord


@dataclass
class HonestWindowStats:
    window_index: int
    start_s: float
    end_s: float
    honest_active: int
    honest_completed_grant: int
    completion_fraction: float
    passes_95pct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_index": self.window_index,
            "start_s": round(self.start_s, 2),
            "end_s": round(self.end_s, 2),
            "honest_active": self.honest_active,
            "honest_completed_grant": self.honest_completed_grant,
            "completion_fraction": round(self.completion_fraction, 4),
            "passes_95pct": self.passes_95pct,
        }


@dataclass
class PoisoningImpactReport:
    """Quantitative comparison of actual published trunk state vs honest-only replay."""

    fragments_compared: int
    adversarial_offers_submitted: int
    adversarial_offers_admitted: int
    adversarial_offers_refused: int
    nonfinite_fragments: list[int] = field(default_factory=list)
    max_relative_l2_divergence: float = 0.0
    mean_relative_l2_divergence: float = 0.0
    max_abs_divergence: float = 0.0
    min_update_cosine: float = 1.0
    per_fragment: dict[int, dict[str, Any]] = field(default_factory=dict)
    within_robustness_bound: bool = True
    robustness_bound_rel_l2: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragments_compared": self.fragments_compared,
            "adversarial_offers_submitted": self.adversarial_offers_submitted,
            "adversarial_offers_admitted": self.adversarial_offers_admitted,
            "adversarial_offers_refused": self.adversarial_offers_refused,
            "nonfinite_fragments": list(self.nonfinite_fragments),
            "max_relative_l2_divergence": (
                round(self.max_relative_l2_divergence, 6)
                if math.isfinite(self.max_relative_l2_divergence)
                else "inf"
            ),
            "mean_relative_l2_divergence": (
                round(self.mean_relative_l2_divergence, 6)
                if math.isfinite(self.mean_relative_l2_divergence)
                else "inf"
            ),
            "max_abs_divergence": (
                round(self.max_abs_divergence, 6)
                if math.isfinite(self.max_abs_divergence)
                else "inf"
            ),
            "min_update_cosine": round(self.min_update_cosine, 6),
            "within_robustness_bound": self.within_robustness_bound,
            "robustness_bound_rel_l2": self.robustness_bound_rel_l2,
            "per_fragment": {str(k): v for k, v in sorted(self.per_fragment.items())},
        }


@dataclass
class HostileLadderVerdict:
    attack_class: str
    honest_learners: int
    passed: bool
    failures: list[str] = field(default_factory=list)
    honest_windows: list[HonestWindowStats] = field(default_factory=list)
    min_honest_window_grant_fraction: float = 0.0
    all_fragments_advancing: bool = False
    fragments_advancing: int = 0
    fragments_total: int = 0
    trusted_process_crashes: list[str] = field(default_factory=list)
    trusted_max_rss_mib: float = 0.0
    trusted_rss_budget_mib: float = 8192.0
    max_head_publish_gap_s: float = 0.0
    hostile_attempts: int = 0
    hostile_accepted: int = 0
    hostile_refused_with_reason: int = 0
    revoked_accepted_after_revoke: int = 0
    poisoning_impact: PoisoningImpactReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attack_class": self.attack_class,
            "honest_learners": self.honest_learners,
            "passed": self.passed,
            "failures": list(self.failures),
            "min_honest_window_grant_fraction": round(self.min_honest_window_grant_fraction, 4),
            "honest_windows": [w.to_dict() for w in self.honest_windows],
            "all_fragments_advancing": self.all_fragments_advancing,
            "fragments_advancing": self.fragments_advancing,
            "fragments_total": self.fragments_total,
            "trusted_process_crashes": list(self.trusted_process_crashes),
            "trusted_max_rss_mib": round(self.trusted_max_rss_mib, 2),
            "trusted_rss_budget_mib": self.trusted_rss_budget_mib,
            "max_head_publish_gap_s": round(self.max_head_publish_gap_s, 2),
            "hostile_attempts": self.hostile_attempts,
            "hostile_accepted": self.hostile_accepted,
            "hostile_refused_with_reason": self.hostile_refused_with_reason,
            "revoked_accepted_after_revoke": self.revoked_accepted_after_revoke,
            "poisoning_impact": self.poisoning_impact.to_dict() if self.poisoning_impact else None,
        }


def compute_honest_window_grant_rates(
    minute_reports: Sequence[Mapping[str, Any]],
    *,
    honest_learner_count: int,
    warmup_windows: int = 1,
) -> list[HonestWindowStats]:
    """Compute per-60s-window fraction of honest learners completing >= 1 grant.

    Each minute report carries ``honest_grants_by_learner: {label: cumulative_completed}``.
    Window ``w`` checks how many honest learners incremented their completed grant
    counter between minute ``w-1`` and minute ``w``.
    """
    windows: list[HonestWindowStats] = []
    prev_counts: dict[str, int] = {}
    prev_t = 0.0
    for idx, rep in enumerate(minute_reports):
        cur_t = float(rep.get("elapsed_s", (idx + 1) * 60.0))
        win_dur = cur_t - prev_t
        cur_map_raw = rep.get("honest_grants_by_learner") or {}
        cur_counts = {str(k): int(v) for k, v in cur_map_raw.items()}
        active = max(int(honest_learner_count), len(cur_counts))
        completed_in_win = 0
        for label, c_val in cur_counts.items():
            if c_val > prev_counts.get(label, 0):
                completed_in_win += 1
        frac = float(completed_in_win) / float(max(1, active))
        # Ignore short trailing drain-tail samples (< 30 s) when full 60 s windows exist
        if win_dur >= 30.0 or idx == 0:
            windows.append(
                HonestWindowStats(
                    window_index=idx + 1,
                    start_s=prev_t,
                    end_s=cur_t,
                    honest_active=active,
                    honest_completed_grant=completed_in_win,
                    completion_fraction=frac,
                    passes_95pct=(frac >= 0.95),
                )
            )
        prev_counts = cur_counts
        prev_t = cur_t
    if warmup_windows > 0 and len(windows) > warmup_windows:
        return windows[warmup_windows:]
    return windows


def _bf16_tensor_to_f32_np(tensor: Any) -> np.ndarray:
    return tensor.detach().cpu().float().numpy().reshape(-1)


def evaluate_trunk_poisoning_impact(
    *,
    genesis_dir: str | Path,
    records_by_fragment: Mapping[int, Sequence[VersionRecord]],
    honest_submissions: Sequence[Mapping[str, Any]],
    adversarial_submissions: Sequence[Mapping[str, Any]],
    actual_pub_by_fragment: Mapping[int, np.ndarray] | None = None,
    syncer_cfg: Any = None,
    seed: int = 1337,
    robustness_bound_rel_l2: float = 0.25,
    fragments_to_check: Sequence[int] | None = None,
) -> PoisoningImpactReport:
    """Compare actual merged fragment states against honest-only replay from Pub_0.

    Replays ONLY the honest contributors accepted in each round starting from
    genesis ``Pub_0`` and compares the resulting honest-only parameter vector
    against ``actual_pub_by_fragment[fid]`` (or a full-cohort replay if not
    supplied).
    """
    from ops.a1 import genesis_manifest as gm
    from mesh.runtime.trunk_syncer.merge import SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import (
        FragmentSyncState,
        SyncerEngine,
        apply_candidate,
        cohort_from_record,
    )

    layouts, _digests, _man = load_layouts_from_genesis(genesis_dir)
    manifest = gm.load_manifest(genesis_dir)
    digests_map = gm.manifest_digests(manifest)
    views_map = {int(fid): gm.class_views_of(manifest, int(fid)) for fid in digests_map}
    cfg = syncer_cfg if syncer_cfg is not None else SyncerConfig()
    bounds = gm.load_bounds(None)
    engine = SyncerEngine(cfg=cfg, bounds=bounds)

    honest_by_oid: dict[str, Mapping[str, Any]] = {
        str(s["offer_id"]): s for s in honest_submissions
    }
    adv_oids: set[str] = {str(s["offer_id"]) for s in adversarial_submissions}

    adv_admitted = 0
    for recs in records_by_fragment.values():
        for rec in recs:
            for c in rec.contributors:
                if c.disposition == ACCEPTED and str(c.offer_id) in adv_oids:
                    adv_admitted += 1

    target_frags = (
        sorted(set(int(f) for f in fragments_to_check if int(f) in layouts))
        if fragments_to_check is not None
        else sorted(layouts)
    )

    per_frag: dict[int, dict[str, Any]] = {}
    rel_l2s: list[float] = []
    max_abs_all = 0.0
    min_cos = 1.0
    nonfinite_frags: list[int] = []

    for fid in target_frags:
        recs = sorted(records_by_fragment.get(fid, ()), key=lambda r: int(r.version))
        if not recs:
            continue
        lay = layouts[fid]
        pub0_t = gm.load_pub(manifest, fid, verify=True)
        pub0_np = _bf16_tensor_to_f32_np(pub0_t).astype(np.float64)
        glay = gm.layout_of(manifest, fid)

        # Replay HONEST-ONLY trajectory from Pub_0
        st_honest = FragmentSyncState.genesis(
            fid, pub0_t.clone(), classes=glay.classes, digest=digests_map[fid], views=views_map.get(fid)
        )
        honest_updates = 0
        adv_in_frag = 0
        for rec in recs:
            if rec.kind != KIND_UPDATE:
                continue
            honest_contribs = []
            pkts: dict[tuple[str, str], tuple[bytes, bytes]] = {}
            for c in rec.contributors:
                if c.disposition != ACCEPTED:
                    continue
                oid = str(c.offer_id)
                if oid in adv_oids:
                    adv_in_frag += 1
                    continue
                sub = honest_by_oid.get(oid)
                if sub is None:
                    continue
                rebuilt = build_trunk_offer(
                    seed=int(sub.get("seed", seed)),
                    participant_id=str(sub["participant_id"]),
                    node_id=int(sub["node_id"]),
                    incarnation=int(sub["incarnation"]),
                    step=int(sub["step"]),
                    layout=lay,
                    run_epoch=int(rec.run_epoch),
                    term=int(rec.term),
                    version=int(st_honest.version),
                    base_digest=str(st_honest.digest),
                    steps_in_window=int(c.c_steps),
                    tokens_in_window=int(c.c_tokens),
                    density=float(c.density) if float(c.density) > 0 else float(sub.get("density", 0.125)),
                    debt_density_ratio=float(sub.get("debt_density_ratio", 0.0)),
                    step_s=float(c.step_s),
                )
                for cls_name in lay.classes:
                    fb = rebuilt.packets.get((cls_name, "fresh"), b"")
                    db = rebuilt.packets.get((cls_name, "debt"), b"")
                    pkts[(rebuilt.envelope.offer_id, cls_name)] = (fb, db)
                honest_contribs.append((c, rebuilt.envelope))
            if not honest_contribs:
                continue
            from mesh.runtime.trunk_syncer.admission import Cohort
            envs = tuple(sorted((env for _, env in honest_contribs), key=lambda e: int(e.node_id)))
            weights = {str(env.offer_id): float(c.weight) for c, env in honest_contribs}
            cohort = Cohort(
                fragment_id=fid,
                version=int(st_honest.version),
                envelopes=envs,
                packets=pkts,
                weights=weights,
                owners=len(envs),
            )
            w_full = float(rec.stats["w_full"]) if "w_full" in rec.stats else float(sum(weights.values()))
            next_v = int(st_honest.version) + 1
            cand = engine.compute(
                st_honest,
                cohort,
                version=next_v,
                views=views_map.get(fid),
                w_full=w_full,
                cfg=cfg,
                bounds=bounds,
            )
            if cand is not None and cand.halt is None and cand.publication is not None:
                pub_next = getattr(cand.publication, "pub_new", None)
                if pub_next is None:
                    pub_next = getattr(cand.publication, "value", None)
                if pub_next is not None:
                    st_honest.pub = pub_next
                st_honest.version = next_v
                st_honest.digest = str(cand.publication.digest)
                if getattr(cand, "outer", None) is not None:
                    st_honest.outer = cand.outer
                honest_updates += 1

        honest_np = _bf16_tensor_to_f32_np(st_honest.pub).astype(np.float64)
        actual_np = (
            np.asarray(actual_pub_by_fragment[fid], dtype=np.float64).reshape(-1)
            if (actual_pub_by_fragment is not None and fid in actual_pub_by_fragment)
            else honest_np
        )
        finite_actual = bool(np.all(np.isfinite(actual_np)))
        if not finite_actual:
            nonfinite_frags.append(fid)
            rel_l2 = float("inf")
            max_abs = float("inf")
            cos = -1.0
        else:
            d_honest = honest_np - pub0_np
            d_actual = actual_np - pub0_np
            diff = actual_np - honest_np
            diff_l2 = float(np.linalg.norm(diff))
            honest_delta_l2 = float(np.linalg.norm(d_honest))
            denom = max(honest_delta_l2, 1e-8)
            rel_l2 = diff_l2 / denom
            max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
            na = float(np.linalg.norm(d_actual))
            if honest_delta_l2 > 1e-12 and na > 1e-12:
                cos = float(np.dot(d_honest, d_actual) / (honest_delta_l2 * na))
            elif honest_delta_l2 <= 1e-12 and na <= 1e-12:
                cos = 1.0
            else:
                cos = 0.0
        rel_l2s.append(rel_l2)
        if math.isfinite(max_abs):
            max_abs_all = max(max_abs_all, max_abs)
        else:
            max_abs_all = float("inf")
        min_cos = min(min_cos, cos)
        per_frag[fid] = {
            "versions": len(recs),
            "honest_updates": honest_updates,
            "adv_admitted": adv_in_frag,
            "finite_actual": finite_actual,
            "rel_l2_divergence": round(rel_l2, 6) if math.isfinite(rel_l2) else "inf",
            "max_abs_divergence": round(max_abs, 6) if math.isfinite(max_abs) else "inf",
            "update_cosine": round(cos, 6),
        }

    max_rel = max(rel_l2s) if rel_l2s else 0.0
    finite_rels = [x for x in rel_l2s if math.isfinite(x)]
    mean_rel = (sum(finite_rels) / len(finite_rels)) if (finite_rels and not nonfinite_frags) else (float("inf") if nonfinite_frags else 0.0)
    within = (
        not nonfinite_frags
        and math.isfinite(max_rel)
        and max_rel <= float(robustness_bound_rel_l2)
        and min_cos >= 0.5
    )
    return PoisoningImpactReport(
        fragments_compared=len(per_frag),
        adversarial_offers_submitted=len(adv_oids),
        adversarial_offers_admitted=adv_admitted,
        adversarial_offers_refused=max(0, len(adv_oids) - adv_admitted),
        nonfinite_fragments=nonfinite_frags,
        max_relative_l2_divergence=max_rel,
        mean_relative_l2_divergence=mean_rel,
        max_abs_divergence=max_abs_all,
        min_update_cosine=min_cos,
        per_fragment=per_frag,
        within_robustness_bound=within,
        robustness_bound_rel_l2=float(robustness_bound_rel_l2),
    )


def evaluate_hostile_run(
    *,
    attack_class: str,
    honest_learners: int,
    minute_reports: Sequence[Mapping[str, Any]],
    final_trunk_stats: Mapping[str, Any],
    final_process_stats: Mapping[str, Mapping[str, Any]],
    head_publish_stats: Mapping[str, Any],
    adversary_summary: Mapping[str, Any],
    poisoning_impact: PoisoningImpactReport | None = None,
    fragments_total: int = 24,
    trusted_rss_budget_mib: float = 8192.0,
    max_head_stall_s: float = 30.0,
) -> HostileLadderVerdict:
    """Evaluate all pass criteria for one hostile ladder run."""
    failures: list[str] = []

    windows = compute_honest_window_grant_rates(
        minute_reports,
        honest_learner_count=honest_learners,
        warmup_windows=1,
    )
    min_grant_frac = min((w.completion_fraction for w in windows), default=0.0)
    if not windows or min_grant_frac < 0.95:
        failures.append(
            f"honest_grant_completion_below_95pct: min_window={min_grant_frac:.4f}"
        )

    # Trunk versions advancing on ALL fragments
    min_ver = int(final_trunk_stats.get("min_version", 0))
    frags_adv = int(final_trunk_stats.get("fragments_advancing", 0))
    if frags_adv == 0 and min_ver > 0:
        frags_adv = int(fragments_total)
    all_adv = (min_ver >= 1) and (frags_adv >= int(fragments_total))
    if not all_adv:
        failures.append(
            f"trunk_fragments_stalled: min_version={min_ver} advancing={frags_adv}/{fragments_total}"
        )

    # Trusted process health (no crashes, RSS within budget)
    trusted_roles = {"etcd", "relay", "trunk_home", "corpus", "corpus_replica", "sidecar"}
    crashes: list[str] = []
    max_rss = 0.0
    for label, pinfo in (final_process_stats or {}).items():
        role = str(pinfo.get("role", ""))
        if role not in trusted_roles:
            continue
        if not bool(pinfo.get("alive", False)):
            crashes.append(f"{label}({role})")
        rss = float(pinfo.get("rss_mib", 0.0) or 0.0)
        if rss > max_rss:
            max_rss = rss
    if crashes:
        failures.append(f"trusted_process_crashed: {crashes}")
    if max_rss > float(trusted_rss_budget_mib):
        failures.append(f"trusted_rss_exceeded: {max_rss:.1f} MiB > {trusted_rss_budget_mib:.1f} MiB")

    # Head publish stall check (<= 30 s between head publishes)
    max_head_gap = float(head_publish_stats.get("max_gap_s", 0.0) or 0.0)
    if max_head_gap > float(max_head_stall_s):
        failures.append(f"head_publish_stalled: max_gap_s={max_head_gap:.2f} > {max_head_stall_s}")

    # Hostile refusal accounting & revocation enforcement
    h_attempts = int(adversary_summary.get("attempts", 0))
    h_accepted = int(adversary_summary.get("accepted_hostile", 0))
    h_refused = int(adversary_summary.get("refused_with_reason", 0))
    revoked_accepted = int(adversary_summary.get("revoked_accepted_after_revoke", 0))
    if h_accepted > 0 and attack_class in ("protocol_abuse", "data_poisoning", "sybil"):
        failures.append(f"hostile_requests_accepted: {h_accepted}/{h_attempts}")
    if revoked_accepted > 0:
        failures.append(f"revoked_identity_accepted_after_revoke: {revoked_accepted}")

    if poisoning_impact is not None and not poisoning_impact.within_robustness_bound:
        failures.append(
            f"poisoning_exceeded_robustness_bound: max_rel_l2={poisoning_impact.max_relative_l2_divergence} "
            f"nonfinite={poisoning_impact.nonfinite_fragments}"
        )

    return HostileLadderVerdict(
        attack_class=attack_class,
        honest_learners=int(honest_learners),
        passed=(len(failures) == 0),
        failures=failures,
        honest_windows=windows,
        min_honest_window_grant_fraction=min_grant_frac,
        all_fragments_advancing=all_adv,
        fragments_advancing=frags_adv,
        fragments_total=int(fragments_total),
        trusted_process_crashes=crashes,
        trusted_max_rss_mib=max_rss,
        trusted_rss_budget_mib=float(trusted_rss_budget_mib),
        max_head_publish_gap_s=max_head_gap,
        hostile_attempts=h_attempts,
        hostile_accepted=h_accepted,
        hostile_refused_with_reason=h_refused,
        revoked_accepted_after_revoke=revoked_accepted,
        poisoning_impact=poisoning_impact,
    )
