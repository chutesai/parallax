"""The per-family sync recipe, as DATA, so it cannot be silently violated.

Every family has a different merge method, cadence and tolerance. That is the
whole design (PROD_SYNC_DESIGN §0-§3), and the failure mode is not subtle: I
put router/latent/norms/indexer either NOWHERE cross-box, or into the H48
sparse 4-bit lane, and then measured a "nats gap" that was really measuring my
own misconfiguration. Encoding the recipe here, with a test that checks it
against the validated reference command line, makes that a failing test rather
than a week of chasing a phantom.

Sources, both authoritative:
  * PROD_SYNC_DESIGN.md §0 settled facts, §1 channel table, "Remaining
    synchronization ladder", and `queue_tracka_sync_sensitive_faa.sh`
  * the validated frozen-backbone run:
    frozen-backbone-coupled-sparserda-p24h24-hq4-d12p5to6p25-step4096-from0-20000-v1

The MERGE ALGEBRA column is what decides how a family scales, not its size:
  * `exact_mean` is LINEAR -> contracts through a tree, O(1) bytes per node at
    any fleet size (px/tree_collective.py)
  * `coupled_sparse_rda` is NON-LINEAR -> top-k, error feedback, consensus
    tempering and median clipping all inspect peers individually, so it needs
    all_gather and must scale by REGIONAL ISLANDS instead
  * `powersgd_canonical` factors are linear -> treeable
"""
from __future__ import annotations

import os

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Family:
    name: str
    selectors: tuple            # names the trainer's _selector_match understands
    method: str                 # exact_mean | faa_exact | powersgd_canonical
                                # | coupled_sparse_rda | owner_fold
    window: int                 # H/W cadence in steps
    dtype: str
    linear: bool                # True -> tree-reducible
    note: str
    # RAP v3 (RELAY_AGGREGATED_PLANES.md) per-family law parameters, used
    # only when MESH_PX_PLANE_MODE_<FAMILY>=relay_aggregated selects the
    # relay-aggregated transport for the family. The merge law is normative:
    #   d_i' = d_i * min(1, rap_clip_ratio * median(||d||) / ||d_i||)
    #   C_{v+1} = C_v + rap_eta * count-weighted-mean(d_i')
    # rap_beta is the client apply rate (1.0 = assign, idempotent);
    # rap_window_s is the home's wall-clock window deadline.
    rap_eta: float = 1.0
    rap_clip_ratio: float = 3.0
    rap_window_s: float = 45.0
    rap_beta: float = 1.0


# Order matters only for readability; membership must be disjoint.
PLAN: tuple = (
    Family(
        "router", ("router",), "exact_mean", 1, "fp32", True,
        "Settled fact: canonical H1 is the correctness baseline. Compress or "
        "cadence ONLY after the latent ablation is clean (ladder step 4). "
        "2.95M params -> ~10.7 Mbps at H1, affordable at any N through a tree.",
    ),
    Family(
        "latent", ("latent",), "coupled_sparse_rda", 24, "hq4", False,
        "BACK on the csrda lane (fleet H24, hq4, EF momentum 1.0, outer "
        "momentum 0.7), reverting the one-run exact_mean W8 experiment. The "
        "exact W8 plane was wrong twice over, measured on c24prod-08051830: "
        "(1) 113.25 MB bf16 per round over WAN -- latent hit the round "
        "deadline ~7% of the time, 10-30x every other lane, because a single "
        "node's upload alone is ~8 s at the measured ~110 Mbps and any dip "
        "stalls the round; (2) it is PARAMETER averaging on an 8-step window "
        "under scaled_muon, which the canonical-consensus design doc calls "
        "out as hostile -- deltas averaged across Muon trajectories are not "
        "the update Muon would have taken. csrda is gradient-domain sparse "
        "RDA with error feedback: signal is delayed, never lost, and the "
        "same recipe carries the attention families cleanly. The W8 plane's "
        "justifying diagnosis was also wrong: the C24 quality deficit traced "
        "to the expert-capture crawling beam (see "
        "federated_relora_controller._capture_due_batched), not to latent "
        "staleness -- H24-for-latent was never itself implicated. Cost: "
        "~0.6 MB/step at 12.5% density vs 14.2 MB/step for the exact plane. "
        "Named follow-up if latent freshness proves limiting: per-family "
        "csrda fragment override (H4 for latent), or extending the canonical "
        "W4 gradient-consensus lane beyond the recurrent stack.",
    ),
    Family(
        "bar_load_qb", (), "exact_mean", 1, "int8", True,
        "NOT WIRED: this tree exposes no `router_bias`/`load_price` selector, so "
        "there is nothing for a generic selector-driven plane to pick up; the "
        "state is carried inside the router path. Selectors left EMPTY rather "
        "than naming ones that do not exist -- an unknown selector raises and "
        "killed a launch. Recipe below is retained as the requirement. "
        "Load/bias + Quantile-Balancing state stays H1 int8 because it is tiny. "
        "Detached from the trunk, separately clipped, common across composers. "
        "QB globally reduces quantile sums/counts and recenters one EMA target. "
        "Never feed surrogate age/freshness into router logits: routing would "
        "become a function of WAN delivery state.",
    ),
    Family(
        "norms_residual", ("standalone_norm", "residual_control"),
        "faa_exact", 8, "fp32", True,
        "Ladder step 1: out of the packed exact H1 bundle into exact FAA W4/W8. "
        "~220k params -- 'this was never about bandwidth, only semantics'.",
    ),
    Family(
        "msa_indexer", ("msa_index",), "faa_exact", 24, "fp32", True,
        "Ladder step 2: bounded-objective exact FAA W8/W24. The index-KL "
        "runaway taught the class lesson -- any aux loss must be bounded "
        "(JS/temperature/cap) and separately clipped. UV-nonidentifiable "
        "factors must NEVER be averaged.",
    ),
    Family(
        "gdn2_recurrent", ("recurrent_gate_fn", "recurrent_obs"),
        "canonical_crossnode", 4, "bf16-factors", True,
        "THE VALIDATED ALGORITHM, cross-node: W4 staggered canonical gradient "
        "consensus (px/canonical_crossnode.py). Window gradients accumulate "
        "at a shared parameter point, the intra-node consensus factorizes to "
        "rank-by-family PowerSGD factors (~MBs), nodes exchange factors over "
        "the backbone gather round, every node reconstructs the SAME fleet "
        "mean and replays identical canonical substeps through "
        "HybridMuonAdamW.replay_window at the boundary step's LR -- so the "
        "recurrent path cannot diverge between boundaries, by construction. "
        "The tree-plane builder SKIPS this method: no parameter-delta plane "
        "exists for this family. Its predecessor (shared-basis low-rank on "
        "Muon parameter deltas) was MEASURED diverging 8%%->26%%->40%% across "
        "boxes by step 1500 on c24prod-08050048 while every exact lane held "
        "0.00000: Muon's Newton-Schulz deliberately FLATTENS the update "
        "spectrum, so a rank-16 delta pipe fights the optimizer, while "
        "gradients are pre-Muon and naturally low-rank -- which is why the "
        "validated lane works. Consistency under step skew is inherited from "
        "the backbone's commit-once round semantics (late nodes fetch the "
        "identical committed consensus; their excluded window joins local EF "
        "and re-offers next window). Views are frozen between boundaries by "
        "the canonical machinery itself, so WAN latency extends a freeze "
        "rather than stalling training.",
    ),
    Family(
        "gdn2_scalars", ("recurrent_dyn_scalar", "recurrent_core_bulk"),
        "faa_exact", 4, "fp32", True,
        "The MISSING second level. These two selectors sat in "
        "--sync-gradient-selectors, which reduces over `model_sync_group` -- "
        "each node's own 8-rank torchrun world -- and had no entry here, so no "
        "tree plane was ever built for them and they crossed a box only on the "
        "W48 sparse backbone lane, via the broad `recurrent_addons` csrda "
        "selector that also swept them off any tighter plane. The trainer now "
        "gives tight linear families precedence over that lane "
        "(MESH_PX_TIGHT_FAMILY_PRECEDENCE), so this entry is live rather than "
        "inert. "
        "Every other tight family appears in BOTH places on purpose: NCCL "
        "aggregates the eight local composers, then the tree carries one "
        "packet per node over the WAN. Router, norms_residual and msa_indexer "
        "all do exactly this; the GDN2 scalars just never got their second "
        "level, so 24-way training silently became 3 independent 8-way ones "
        "for these tensors. Tiny and linear, so W4 exact costs almost nothing "
        "-- the same 'never about bandwidth, only semantics' case as "
        "norms_residual.",
    ),
    Family(
        "backbone_sparse", ("sliding_attention", "global_attention",
                            "embedding", "sync_remainder", "recurrent_addons"),
        "coupled_sparse_rda", 24, "hq4", False,
        "NOW ALSO CARRIES `latent` (28.3M): see the latent entry. "
        "Settled: RDA-DiLoCo class, HQ4 + EF + Nesterov outer + pull. The validated "
        "run is p24h24 -- `--post-step-sparseloco-every 24 --fragments 24`. I "
        "ran the CROSS-BOX level at 48/48, which was invented, not measured. "
        "Density "
        "0.125 -> 0.0625 at step 4096. Embeddings ride here but DENSE via "
        "sensitive_density 1.0 + split_sensitive_last_dim. NOT tree-reducible: "
        "consensus tempering and median clipping inspect peers individually.",
    ),
    Family(
        "routed_experts", ("expert",), "owner_fold", 32, "ternary+r16", False,
        "Owner-authoritative packed ternary base + rank-16 remote adapters. "
        "Folds emit trit-flip code patches; non-owners apply them. Validated on "
        "the C8 runs.",
    ),
)

def active_plan() -> tuple:
    """The plan in force, honoring the GDN2 split gate (read at CALL time --
    env read at import time is the config-clobber trap class).

    MESH_PX_GDN2_SPLIT=0 (default): the legacy PLAN above, byte-for-byte.

    MESH_PX_GDN2_SPLIT=1 (GDN2_SYNC_REDESIGN §3.2): gdn2_recurrent shrinks
    to the STATE-TRANSITION slice (f, b, k, g -- everything inside
    S = (I - k(b*k)^T) D S + k(w*v)^T that compounds, plus g for free) and a
    new `gdn2_content` family carries q, v, o, w (95.5M):

      * default: content -> coupled_sparse_rda H24 (linear=False; it is NOT
        claimed off the sparse lane and rides it via the recurrent_addons
        selector already present in the csrda selector list -- coverage
        comes free, the launch args only shrink the canonical lane's
        selector list to recurrent_transition);
      * MESH_RELORA_GDN2=1: content -> owner_lowrank_fold (relora-gdn2,
        §3.3). linear=True here means "claim it off the sparse lane";
        every plane builder must SKIP method owner_lowrank_fold -- the
        relora-gdn2 controller owns the lane.

    Split arms are A/B configurations, not production defaults, and revert
    is GENERATION-BOUNDARY ONLY (mid-run flips strand CSRDA EF debt and
    hold-out state).
    """
    if os.environ.get("MESH_PX_GDN2_CSRDA", "0") == "1":
        # GCSRDA ARM, multi-node (GDN2_SYNC_REDESIGN §4 finalist): every
        # gdn2 component rides the coupled CSRDA H24 backbone lane via the
        # recurrent_transition/recurrent_content csrda selectors -- the
        # launch args must carry BOTH in --post-step-csrda-selectors or the
        # coverage guard refuses. The canonical mirror is retired for this
        # arm: its ~300s settle latency and rank-0 fanout-stage residency
        # were the C=16 OOM/stall organ, and the single-node gcsrda A/B
        # matched/beat control without it. linear=False: NOT claimed off
        # the sparse lane, coverage comes free exactly like gdn2_content
        # in the split arm. Generation-boundary only, like every arm flip.
        return tuple(
            Family(
                "gdn2_recurrent",
                ("recurrent_transition", "recurrent_content"),
                "coupled_sparse_rda", 24, "hq4", False,
                "gcsrda: full gdn2 (transition f,b,k,g + content q,v,o,w) "
                "under coupled CSRDA H24 (pinned recipe: hq4, d0.125, EF "
                "conserved); local Muon between outer merges.",
            )
            if family.name == "gdn2_recurrent"
            else family
            for family in PLAN
        )
    if os.environ.get("MESH_PX_GDN2_SPLIT", "0") != "1":
        return PLAN
    relora = os.environ.get("MESH_RELORA_GDN2", "0") == "1"
    out: list = []
    for family in PLAN:
        if family.name == "gdn2_recurrent":
            out.append(
                replace(
                    family,
                    selectors=("recurrent_transition",),
                    note=(
                        "SPLIT ARM (GDN2_SYNC_REDESIGN §3.2): the tight "
                        "canonical lane keeps only the state-transition "
                        "slice f,b,k,g (58.4M; rank-4/16 factors ~1.4MB "
                        "per W4 window). " + family.note
                    ),
                )
            )
            out.append(
                Family(
                    "gdn2_content",
                    ("recurrent_content",),
                    "owner_lowrank_fold" if relora else "coupled_sparse_rda",
                    8 if relora else 24,
                    "int8-factors" if relora else "hq4",
                    relora,  # linear: claim off sparse lane only for relora
                    (
                        "q,v,o,w (95.5M) under "
                        + (
                            "relora-gdn2 owner+evidence (frozen base, "
                            "rank-r evidence up, owner Adam on factors, "
                            "anchored folds down, restart triad)"
                            if relora
                            else "coupled CSRDA H24 (pinned recipe: hq4, "
                            "d0.125, EF conserved, coupled dynamics) -- "
                            "local Muon between outer merges IS the "
                            "quality bet the A/B adjudicates"
                        )
                    ),
                )
            )
            continue
        out.append(family)
    return tuple(out)


# What the validated reference actually passed, for the conformance test.
REFERENCE_CMDLINE_EXPECTATIONS = {
    "sync-gradient-selectors": (
        "router,latent,recurrent_dyn_scalar,recurrent_core_bulk,"
        "residual_control,standalone_norm,msa_index"
    ),
    "sync-gradient-every": "1",
    "sync-algorithm": "rda_cpu_f32",
    "sync-gradient-outer-lr": "1.0",
    "sync-gradient-ef-momentum": "0.0",
    "pre-step-lowrank-gradient-selectors": "recurrent_gate_fn,recurrent_obs",
    "pre-step-lowrank-gradient-every": "4",
    "pre-step-lowrank-gradient-method": "branch_powersgd",
    "post-step-sparseloco-selectors": (
        "sliding_attention,global_attention,embedding,sync_remainder"
    ),
    "post-step-sparseloco-every": "24",
    "post-step-sparseloco-fragments": "24",
    "post-step-sparseloco-density-schedule": "0:0.125,4096:0.0625",
    "post-step-sparseloco-coupled-sensitive-density": "1.0",
}


def assert_crossbox_lane_coverage(
    *,
    nodes: int,
    family_params: dict,
    covered_params: dict,
    enforce: bool = True,
) -> dict:
    """Startup guard: every selector family with parameters in THIS model
    must be reachable by at least one LIVE cross-box sync lane, or the run
    refuses to start multi-node.

    The failure class this makes structurally impossible to repeat: the
    C=32 outer lane (backbone_sparse + latent, the entire ~388M trunk) ran
    for whole generations with an OuterBackboneSync constructed over a
    transport whose dispatch was dead -- every round silently dropped, zero
    cross-box bytes, and no assertion anywhere related "this family exists"
    to "bytes actually move for it". A lane OBJECT is not coverage; only a
    lane the trainer verified LIVE may appear in `covered_params`.

    Arguments:
      nodes: declared cross-box node count (guard is inert at <= 1).
      family_params: family name -> collection of model parameter names its
        selectors matched. Families that matched nothing are absent from
        this model and exempt (bar_load_qb's empty selector tuple lands
        here by design -- its QB state is buffers, not parameters).
      covered_params: lane label (e.g. "csrda-merge", "tree:router",
        "rap:router", "gdn2c", "evidence") -> parameter names that lane
        actually syncs cross-box. CALLER CONTRACT: include a lane only if
        it is live -- constructed, cross-box, and not a known-dead
        transport (a BackboneRDACollective outer lane is exactly the dead
        object this guard exists to refuse).
      enforce: False turns orphans into a returned report instead of a
        SystemExit -- for the explicitly-flagged single-lane A/B configs
        (MESH_REQUIRE_CROSSBOX_COVERAGE=0), never the production default.

    Returns {family: sorted lane labels covering it} for covered families.
    Raises SystemExit naming every orphaned family, its uncovered parameter
    count and sample names, when `enforce` and `nodes > 1`.
    """
    coverage: dict = {}
    orphans: list = []
    all_covered: set = set()
    for names in covered_params.values():
        all_covered |= set(names)
    for family in active_plan():
        matched = set(family_params.get(family.name, ()))
        if not matched:
            continue
        uncovered = matched - all_covered
        lanes = sorted(
            lane
            for lane, names in covered_params.items()
            if matched & set(names)
        )
        coverage[family.name] = lanes
        if uncovered:
            sample = ", ".join(sorted(uncovered)[:4])
            orphans.append(
                f"{family.name} (method={family.method}, "
                f"{len(uncovered)}/{len(matched)} params uncovered, "
                f"e.g. {sample})"
            )
    if orphans and int(nodes) > 1 and enforce:
        raise SystemExit(
            "cross-box lane coverage FAILED: on a multi-node fleet "
            f"({nodes} nodes) these selector families have parameters "
            "reachable by NO live cross-box sync lane "
            "(dense node-local reduction does not count):\n  - "
            + "\n  - ".join(orphans)
            + "\nEvery family must ride >= 1 of tree/RAP/gdn2c/"
            "csrda-merge/evidence. Likely causes: MESH_PX_CSRDA_RELAY_MERGE"
            "=0 with the dead BackboneRDACollective fall-through, "
            "MESH_PX_OUTER=0, MESH_PX_FAMILIES=0, a family whose plane "
            "build silently skipped (unknown selector / empty match), or "
            "MESH_PX_GDN2_CROSSNODE=0. Refusing to train families that "
            "would silently never cross a box; set "
            "MESH_REQUIRE_CROSSBOX_COVERAGE=0 only for an explicitly "
            "single-lane A/B."
        )
    return coverage


def by_name(name: str) -> Family:
    for family in active_plan():
        if family.name == name:
            return family
    raise KeyError(name)


def linear_families() -> tuple:
    """Families whose merge is a weighted mean -> tree-reducible."""
    return tuple(f for f in active_plan() if f.linear)


def all_gather_families() -> tuple:
    """Families that genuinely need every peer's packet -> regional islands."""
    return tuple(f for f in active_plan() if not f.linear)


def selector_owner() -> dict:
    """selector -> family. Raises if two families claim the same selector.

    Overlap is how a tensor ends up synced twice, or through the wrong codec.
    """
    owner: dict = {}
    for family in active_plan():
        for selector in family.selectors:
            if selector in owner:
                raise ValueError(
                    f"selector {selector!r} claimed by {owner[selector]!r} "
                    f"and {family.name!r}"
                )
            owner[selector] = family.name
    return owner


def wire_cost_mbps(params_by_family: dict, step_seconds: float, nodes: int,
                   bytes_per_param: dict | None = None,
                   payload_bytes_by_family: dict | None = None) -> dict:
    """Sustained per-node Mbps for each family at its planned cadence.

    Tree-reduced families cost one payload up and one down regardless of N;
    all_gather families are charged (N-1) inbound, which is the number that
    decides whether they need regional islands.

    `params * width` is only the payload for families that ship whole tensors.
    A family whose codec ships something else -- rank-r factors, a sparse
    top-k, a fold patch -- MUST pass its real payload in
    `payload_bytes_by_family` or the number is not just imprecise, it is wrong
    by orders of magnitude. Charging gdn2_recurrent's 153.9M params as dense
    fp32 reports 616 MB per boundary for a lane that actually ships ~8 MB of
    bf16 factors: a 78x overstatement that argued against the very lane the
    measurements support. Compression ratio is the whole point of these
    codecs, so a cost model that ignores the codec inverts its own conclusion.
    """
    width = bytes_per_param or {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1,
                                "hq4": 0.5, "ternary+r16": 0.5}
    overrides = payload_bytes_by_family or {}
    out = {}
    for family in active_plan():
        if family.name in overrides:
            payload = float(overrides[family.name])
        else:
            n_params = int(params_by_family.get(family.name, 0))
            if not n_params:
                continue
            payload = n_params * width.get(family.dtype, 4)
        per_node = payload * 2 if family.linear else payload * max(1, nodes - 1)
        out[family.name] = round(per_node / (family.window * step_seconds) * 8 / 1e6, 2)
    return out


def lowrank_factor_bytes(shapes_by_count: dict, rank_by_family: dict,
                         band: int = 4, bytes_per_element: int = 2) -> int:
    """Bytes one canonical boundary ships for banded rank-r factors.

    `shapes_by_count` maps family name -> (n_matrices, rows, cols). Band
    stacking concatenates `band` same-shape matrices along rows and factorizes
    the stack once, so a band of B matrices costs r*(B*rows + cols), not
    B*r*(rows + cols) -- the right factor is shared across the band.
    """
    total = 0
    for name, (count, rows, cols) in shapes_by_count.items():
        rank = int(rank_by_family.get(name, 0))
        if rank <= 0 or count <= 0:
            continue
        full_bands, remainder = divmod(int(count), int(band))
        if full_bands:
            total += full_bands * rank * (band * int(rows) + int(cols))
        if remainder:
            total += rank * (remainder * int(rows) + int(cols))
    return int(total * int(bytes_per_element))


def _without_msa_indexer(plan: tuple) -> tuple:
    """MESH_INDEXER_BUNDLE=1 (51f5 post-mortem R3): the attention indexer is
    published leader-exact through the relay bundle lane, never averaged.
    Drop its tree family from whatever plan is in force (read at CALL time)."""
    if os.environ.get("MESH_INDEXER_BUNDLE", "0") != "1":
        return plan
    return tuple(f for f in plan if getattr(f, "name", "") != "msa_indexer")


_active_plan_unbundled = active_plan


def active_plan() -> tuple:  # noqa: F811 - deliberate wrap
    return _without_msa_indexer(_active_plan_unbundled())
