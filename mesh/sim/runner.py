"""Scenario runner: spawns the real syncer side + N synthetic learners (local or multi-host),
collects minute-by-minute reports, and runs the exact correctness oracle at the end.
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.participant.backends.synthetic.independent_oracle import (
    verify_fleet_independent,
)
from mesh.participant.backends.synthetic.learner import LearnerBehavior
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
from mesh.sim.cluster import REPO_ROOT, SimCluster
from mesh.sim.evidence import (
    evaluate_grant_windows,
    evaluate_pass_criteria,
    sample_etcd_prefix_counts,
    scan_process_logs,
    write_evidence_bundle,
)
from mesh.sim.report import (
    percentiles,
    render_markdown_report,
    sample_etcd_status,
    sample_grant_profile_logs,
    sample_head_publish_logs,
    sample_process_stats,
    sample_trunk_homes,
    summarize_grant_traces,
)


def _attestation_checker_view(cluster: Any) -> dict[str, Any] | None:
    """For a run that seals attestation: the sealed ceilings and each admitted node's class, read from the
    committed admission records, for the independent oracle."""
    from mesh.control import attestation as _ATT
    if not _ATT.is_enabled(cluster.run_object):
        return None
    from mesh.control.attestation_guard import checker_view
    from mesh.control.client import EtcdControlStore
    store = EtcdControlStore(list(cluster.etcd_endpoints), timeout=10.0)
    try:
        return checker_view(cluster.run_object, store)
    finally:
        store.close()


def parse_mix(mix_str: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for part in str(mix_str).split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        out.append((k.strip().lower(), float(v.strip())))
    total = sum(w for _, w in out)
    if total <= 0:
        return [("spark", 0.7), ("m5", 0.3)]
    return [(k, w / total) for k, w in out]


def _term_grant_check_args(run_object) -> dict:
    """For the independent checker, only where the run seals ``legacy_trunk_home.signed_terms``: the sealed
    validator set (who may grant a term) and the run's binding. Nothing otherwise."""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, dict) else None
    if not (isinstance(lth, dict) and lth.get("signed_terms") is True):
        return {}
    from mesh.control import open_admission as _OA

    vmap, threshold, _policy = _OA.validator_map(dict(run_object))
    return {"validator_sets": [(dict(vmap), int(threshold))],
            "run_binding": {k: str(run_object[k]) for k in ("run_id", "run_genesis_id", "lineage_id")}}


def parse_faults(faults_str: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in str(faults_str or "").split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip().lower()] = float(v.strip())
    return out


def build_learner_behaviors(
    *,
    n_learners: int,
    mix_str: str,
    churn_per_min: float,
    duration_s: float,
    faults_str: str,
    seed: int = 1337,
    spark_step_s: float = 0.20,
    m5_step_s: float = 0.45,
    steps_per_round: int = 24,
    density: float = 0.125,
    enable_grants: bool = True,
    enable_corpus: bool = True,
    enable_experts: bool = True,
    router_skew_alpha: float = 1.1,
    expert_payload_bytes: int = 1024,
    expert_layers: int = 2,
    expert_count: int = 8,
    join_ramp_s: float | None = None,
    bench_single_relay: bool = False,
) -> list[LearnerBehavior]:
    """Generate ``N`` heterogeneous learner behaviors with churn, stragglers, and fault injection."""
    rng = random.Random(seed)
    mix = parse_mix(mix_str)
    faults = parse_faults(faults_str)

    n_straggler = int(faults.get("straggler", 0))
    n_malformed = int(faults.get("malformed", 0))
    n_stale = int(faults.get("stale", 0))
    n_wrong_digest = int(faults.get("wrong_digest", 0))
    n_bad_auth = int(faults.get("bad_auth", 0))
    n_mid_grant_crash = int(faults.get("mid_grant_crash", 0))
    net_loss = float(faults.get("loss", 0.0))
    net_delay = float(faults.get("delay", 0.0))
    stall_prob = float(faults.get("stall", 0.0))

    # Calculate how many learners participate in churn waves over duration_s
    total_churn_events = int(round(float(churn_per_min) * (float(duration_s) / 60.0)))
    n_churners = min(n_learners // 2, max(0, total_churn_events)) if n_learners >= 4 else 0

    ramp_s = min(20.0, max(2.0, duration_s * 0.12)) if join_ramp_s is None else max(0.0, float(join_ramp_s))
    behaviors: list[LearnerBehavior] = []

    for i in range(n_learners):
        # Assign class from mix
        r = rng.random()
        cum = 0.0
        kind = "spark"
        for k, w in mix:
            cum += w
            if r <= cum:
                kind = k
                break
        if kind in ("m5", "mac", "m5max"):
            cap_class = "m5max-128"
            step_s = m5_step_s
            prof = "m5"
        else:
            cap_class = "spark-gb10-128"
            step_s = spark_step_s
            prof = "spark"

        # Assign stragglers (3x slower)
        if i < n_straggler:
            step_s *= 3.0
            prof = f"{prof}_straggler"

        # Assign fault injectors on dedicated tail indices so healthy majority stays clean
        fault_mode = "none"
        fault_every = 0
        tail_idx = n_learners - 1 - i
        if tail_idx < n_malformed:
            fault_mode = "malformed_offer"
            fault_every = 7
        elif tail_idx < n_malformed + n_stale:
            fault_mode = "stale_offer"
            fault_every = 7
        elif tail_idx < n_malformed + n_stale + n_wrong_digest:
            fault_mode = "wrong_digest"
            fault_every = 7
        elif tail_idx < n_malformed + n_stale + n_wrong_digest + n_bad_auth:
            fault_mode = "bad_auth"
            fault_every = 7

        join_delay = (ramp_s * i) / max(1, n_learners)
        leave_after = 0.0
        crash = False
        crash_mid_grant = False
        rejoin_after = 0.0
        if n_churners > 0 and n_straggler <= i < n_straggler + n_churners:
            # Spread leaves/crashes and rejoins evenly across the middle 70% of the run
            leave_after = max(15.0, duration_s * rng.uniform(0.25, 0.65))
            crash = (i % 2 == 1)
            rejoin_after = rng.uniform(3.0, 10.0)
        mg_start = n_straggler + n_churners
        if n_mid_grant_crash > 0 and mg_start <= i < mg_start + n_mid_grant_crash and fault_mode == "none":
            crash_mid_grant = True
            crash = True
            rejoin_after = rng.uniform(4.0, 10.0)

        behaviors.append(
            LearnerBehavior(
                label=f"sim-{i:04d}",
                capacity_class=cap_class,
                profile=prof,
                step_time_s=step_s,
                step_jitter_s=step_s * 0.15,
                join_delay_s=round(join_delay, 2),
                leave_after_s=round(leave_after, 2),
                crash_without_goodbye=crash,
                rejoin_after_s=round(rejoin_after, 2),
                network_delay_s=net_delay,
                packet_loss_prob=net_loss,
                stall_prob=stall_prob,
                fault_mode=fault_mode,
                fault_every_n_offers=fault_every,
                density=density,
                steps_per_round=steps_per_round,
                enable_grants=enable_grants,
                enable_corpus=enable_corpus,
                enable_experts=enable_experts,
                crash_mid_grant=crash_mid_grant,
                router_skew_alpha=router_skew_alpha,
                expert_payload_bytes=expert_payload_bytes,
                expert_layers=expert_layers,
                expert_count=expert_count,
            )
        )
    return behaviors


def _aggregate_worker_results(
    results: Sequence[Mapping[str, Any]], elapsed_s: float
) -> dict[str, Any]:
    joined = currently_live = left = crashed = rejoins = session_lapses = steps = 0
    offers_sent = offers_acc = offers_ref = fault_sent = fault_ref = 0
    installs = bytes_sent = bytes_recv = 0
    grants_issued = grants_completed = grant_parts_completed = 0
    corpus_blocks = corpus_blocks_verified = corpus_bytes = 0
    exp_pub = exp_inst = exp_ver = exp_ev = mid_grant_crashes = heartbeats = err_count = 0
    refusals: Counter = Counter()
    grant_lats: list[float] = []
    submit_lats: list[float] = []
    install_lags: list[int] = []

    for w in results:
        grant_lats.extend(w.get("grant_latencies_ms") or [])
        submit_lats.extend(w.get("submit_latencies_ms") or [])
        install_lags.extend(w.get("install_lags") or [])
        for l in w.get("learners") or []:
            joined += int(bool(l.get("joined")))
            currently_live += int(bool(l.get("currently_live")))
            left += int(bool(l.get("left")))
            crashed += int(bool(l.get("crashed")))
            rejoins += int(l.get("rejoins", 0))
            session_lapses += int(l.get("session_lapses", 0))
            steps += int(l.get("steps", 0))
            offers_sent += int(l.get("offers_sent", 0))
            offers_acc += int(l.get("offers_accepted_rpc", 0))
            offers_ref += int(l.get("offers_refused", 0))
            fault_sent += int(l.get("fault_offers_sent", 0))
            fault_ref += int(l.get("fault_offers_refused", 0))
            installs += int(l.get("installs", 0))
            bytes_sent += int(l.get("bytes_sent", 0))
            bytes_recv += int(l.get("bytes_received", 0))
            grants_issued += int(l.get("grants_issued", 0))
            grants_completed += int(l.get("grants_completed", 0))
            grant_parts_completed += int(l.get("grant_parts_completed", 0))
            corpus_blocks += int(l.get("corpus_blocks_fetched", 0))
            corpus_blocks_verified += int(l.get("corpus_blocks_verified", 0))
            corpus_bytes += int(l.get("corpus_bytes_fetched", 0))
            exp_pub += int(l.get("expert_folds_published", 0))
            exp_inst += int(l.get("expert_folds_installed", 0))
            exp_ver += int(l.get("expert_folds_verified", 0))
            exp_ev += int(l.get("expert_evidence_sent", 0))
            mid_grant_crashes += int(l.get("mid_grant_crashes", 0))
            heartbeats += int(l.get("heartbeats_sent", 0))
            err_count += int(l.get("error_count", 0))
            for k, v in (l.get("refusals_by_status") or {}).items():
                refusals[k] += int(v)

    dt = max(1.0, float(elapsed_s))
    return {
        "joined": joined,
        "currently_live": currently_live,
        "left": left,
        "crashed": crashed,
        "rejoins": rejoins,
        "session_lapses": session_lapses,
        "steps": steps,
        "offers_sent": offers_sent,
        "offers_accepted_rpc": offers_acc,
        "offers_refused": offers_ref,
        "fault_offers_sent": fault_sent,
        "fault_offers_refused": fault_ref,
        "installs": installs,
        "bytes_sent": bytes_sent,
        "bytes_received": bytes_recv,
        "offers_per_s": round(offers_sent / dt, 3),
        "installs_per_s": round(installs / dt, 3),
        "bytes_per_s": round((bytes_sent + bytes_recv) / dt, 1),
        "grants_issued": grants_issued,
        "grants_completed": grants_completed,
        "grant_parts_completed": grant_parts_completed,
        "corpus_blocks_fetched": corpus_blocks,
        "corpus_blocks_verified": corpus_blocks_verified,
        "corpus_bytes_fetched": corpus_bytes,
        "expert_folds_published": exp_pub,
        "expert_folds_installed": exp_inst,
        "expert_folds_verified": exp_ver,
        "expert_evidence_sent": exp_ev,
        "mid_grant_crashes": mid_grant_crashes,
        "heartbeats_sent": heartbeats,
        "error_count": err_count,
        "grant_latency_ms": percentiles(grant_lats),
        "submit_latency_ms": percentiles(submit_lats),
        "install_lag": percentiles(install_lags),
        "refusals_by_status": dict(refusals),
    }


def _aggregate_owner_results(owner_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ev_rx = ev_ver = ev_rej = folds = clipped = pubs = t_sent = t_acc = t_inst = errs = 0
    refusals: Counter = Counter()
    folded_keys: dict[str, int] = {}
    for o in owner_results:
        ev_rx += int(o.get("evidence_received", 0))
        ev_ver += int(o.get("evidence_verified", 0))
        ev_rej += int(o.get("evidence_rejected", 0))
        folds += int(o.get("folds_performed", 0))
        clipped += int(o.get("norms_clipped", 0))
        pubs += int(o.get("states_published", 0))
        t_sent += int(o.get("trunk_offers_sent", 0))
        t_acc += int(o.get("trunk_offers_accepted", 0))
        t_inst += int(o.get("trunk_installs", 0))
        errs += int(o.get("error_count", 0))
        for k, v in (o.get("refusals_by_status") or {}).items():
            refusals[k] += int(v)
        for k, v in (o.get("folded_keys") or {}).items():
            folded_keys[str(k)] = max(folded_keys.get(str(k), 0), int(v))
    return {
        "owner_count": len(owner_results),
        "evidence_received": ev_rx,
        "evidence_verified": ev_ver,
        "evidence_rejected": ev_rej,
        "folds_performed": folds,
        "norms_clipped": clipped,
        "states_published": pubs,
        "distinct_keys_folded": len(folded_keys),
        "trunk_offers_sent": t_sent,
        "trunk_offers_accepted": t_acc,
        "trunk_installs": t_inst,
        "error_count": errs,
        "refusals_by_status": dict(refusals),
    }


def run_scenario(
    *,
    learners: int,
    shape: str,
    mix: str = "spark:70,m5:30",
    churn: float = 0.0,
    duration_s: float = 180.0,
    faults: str = "",
    relays: int = 3,
    homes: int = 3,
    owners: int = 2,
    corpus_replicas: int = 1,
    fragments: int = 24,
    learners_per_proc: int = 64,
    relay_workers: int = 128,
    dyn_max_concurrency: int = 32,
    syncer_threads: int = 4,
    min_cohort: int = 3,
    spark_step_s: float = 0.25,
    m5_step_s: float = 0.50,
    steps_per_round: int = 24,
    density: float = 0.125,
    work_dir: Path,
    report_dir: Path | None = None,
    bundle_dir: Path | None = None,
    inventory_path: Path | None = None,
    replay_fragments: Sequence[int] | None = None,
    update_guards: dict[str, Any] | None = None,
    attestation: dict[str, Any] | None = None,
    attestation_release_dir: Any = None,
    attestation_owner_config: dict[str, Any] | None = None,
    release_pins: dict[str, Any] | None = None,
    learner_protection: dict[str, Any] | None = None,
    seed: int = 1337,
    learner_tier: dict[str, Any] | None = None,
    blocks_per_member: int = 0,
    expert_payload_bytes: int = 1024,
    router_skew_alpha: float = 1.1,
    evl_open_admission_identity_fallback: bool = False,
    grant_profile: bool = False,
    relay_max_bytes: int | None = None,
    grant_shards: int = 1,
    scale_profile: dict[str, Any] | None = None,
    native_kernels: Sequence[str] | None = None,
    control_store_fixture: dict[str, Any] | None = None,
    cpu_sets: dict[str, Sequence[int]] | None = None,
    join_ramp_s: float | None = None,
    bench_single_relay: bool = False,
    extra_workers: Sequence[dict[str, Any]] | None = None,
    behavior_overrides: dict[str, Any] | None = None,
    on_cluster_ready: Any = None,
    worker_cmd_prefix: Sequence[str] = (),
    home_extra_args: Sequence[str] = (),
    host_plan: dict[str, Sequence[str]] | None = None,
    trunk_relay_ids: bool = False,
    cluster_factory: Any = None,
    wan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete simulation scenario and return the final report dictionary.

    ``extra_workers``: further client processes beside the honest workers, each a dict with
    ``behaviors`` (list of `LearnerBehavior` field dicts) and optionally ``learner_class``
    ("<module>:<class>") and ``attacks`` (label -> parameters): a separate attacker client.
    ``behavior_overrides``: `LearnerBehavior` fields set on every honest learner.
    ``on_cluster_ready(cluster)``: called once the trusted side is up, before any learner starts;
    it may start further trusted processes with ``cluster._spawn``.
    ``worker_cmd_prefix``: prepended to every learner worker command (e.g. a core pinning tool).
    ``home_extra_args``: appended to every trunk home command line; "{home_index}" is filled in.
    """
    _ = min_cohort  # Sealed by RunObject legacy_trunk_home (never overridden by CLI/env)
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(report_dir).resolve() if report_dir else (work_dir / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    if scale_profile is not None:
        # Every sealed or sized value comes from the profile's formulas; the caller's values for
        # these are ignored here and refused by the command line.
        from mesh.control import scale_profile as _SP
        _blk = _SP.derive(str(scale_profile["name"]), int(scale_profile["expected_learners"]),
                          str(scale_profile.get("placement", _SP.PLACEMENT_SPEC_HOSTS)))
        _sel = _SP.selected_blocks(_blk)
        relays, homes = int(_blk["relays"]), int(_blk["trunk_homes"])
        corpus_replicas, grant_shards = int(_blk["corpus_replicas"]), int(_blk["grant_shards"])
        relay_workers, dyn_max_concurrency = int(_blk["relay_request_workers"]), int(_blk["relay_request_slots"])
        learner_tier = dict(_sel["learner_tier"])
        update_guards = None if _sel["update_guards"] is None else dict(_sel["update_guards"])
        evl_open_admission_identity_fallback = False
        grant_profile = False
    lt_enabled = bool(learner_tier and learner_tier.get("enabled"))
    if int(blocks_per_member) > 0:
        eff_blocks_per_member = int(blocks_per_member)
    else:
        # Auto-size corpus so 3 members never exhaust mid-run (4 blocks per grant, ~1 grant / (4*step_s))
        est_grants = int(max(1, learners) * (float(duration_s) / max(0.5, float(spark_step_s) * 4.0)))
        eff_blocks_per_member = max(512, min(8192, int(est_grants * 4 // 2))) if lt_enabled else 64
    exp_layers, exp_count = (20, 96) if "p20_e96" in str(shape) else (2, 8)
    ramp_s = min(20.0, max(2.0, float(duration_s) * 0.12)) if join_ramp_s is None else max(0.0, float(join_ramp_s))

    config_summary = {
        "learners": int(learners),
        "owners": int(owners),
        "shape": str(shape),
        "mix": str(mix),
        "churn": float(churn),
        "duration_s": float(duration_s),
        "ramp_s": round(ramp_s, 2),
        "faults": str(faults),
        "relays": max(int(relays), int(homes), 3),
        "homes": int(homes),
        "corpus_replicas": int(corpus_replicas),
        "fragments": int(fragments),
        "learners_per_proc": int(learners_per_proc),
        "relay_workers": int(relay_workers),
        "dyn_max_concurrency": int(dyn_max_concurrency),
        "spark_step_s": float(spark_step_s),
        "m5_step_s": float(m5_step_s),
        "steps_per_round": int(steps_per_round),
        "density": float(density),
        "seed": int(seed),
        "learner_tier": bool(lt_enabled),
        "blocks_per_member": eff_blocks_per_member,
        "expert_payload_bytes": int(expert_payload_bytes),
        "router_skew_alpha": float(router_skew_alpha),
        "evl_open_admission_identity_fallback": bool(evl_open_admission_identity_fallback),
        "grant_profile": bool(grant_profile),
        "relay_max_bytes": relay_max_bytes,
        "grant_shards": max(1, int(grant_shards)),
    }

    cluster = (cluster_factory or SimCluster)(
        work_dir=work_dir,
        shape_id=shape,
        n_relays=relays,
        n_homes=homes,
        n_owners=owners,
        n_corpus_replicas=corpus_replicas,
        n_fragments=fragments,
        max_nodes=max(2048, learners * 2),
        relay_workers=relay_workers,
        dyn_max_concurrency=dyn_max_concurrency,
        syncer_threads=syncer_threads,
        learner_tier=learner_tier,
        blocks_per_member=eff_blocks_per_member,
        owner_step_s=float(spark_step_s),
        evl_open_admission_identity_fallback=bool(evl_open_admission_identity_fallback),
        grant_profile=bool(grant_profile),
        relay_max_bytes=relay_max_bytes,
        grant_shards=max(1, int(grant_shards)),
        update_guards=update_guards,
        **({"attestation": attestation, "attestation_release_dir": attestation_release_dir,
            "attestation_owner_config": attestation_owner_config} if attestation is not None else {}),
        **({"release_pins": release_pins} if release_pins is not None else {}),
        **({"learner_protection": learner_protection} if learner_protection is not None else {}),
        scale_profile=scale_profile,
        native_kernels=native_kernels,
        control_store_fixture=control_store_fixture,
        cpu_sets=cpu_sets,
        host_plan=host_plan,
        trunk_relay_ids=trunk_relay_ids,
        seed=seed,
        **({"wan": wan} if wan else {}),
    )
    if cluster.scale_profile is not None:
        config_summary["scale_profile"] = dict(cluster.scale_profile)
        config_summary["cpu_sets"] = dict(cluster.cpu_sets)

    print(
        f"[sim] starting real syncer cluster (shape={shape}, relays={cluster.n_relays}, "
        f"homes={cluster.n_homes}, owners={cluster.n_owners}, fragments={fragments}, "
        f"learner_tier={lt_enabled}, step_s={spark_step_s}/{m5_step_s}, 0 pre-sealed learners)...",
        flush=True,
    )
    cluster.home_extra_args = list(home_extra_args)  # e.g. a trusted reference spool per home ("{home_index}")
    t_cluster0 = time.monotonic()
    try:
        cluster.start()
        print(
            f"[sim] cluster READY in {time.monotonic() - t_cluster0:.1f}s "
            f"(bootstrap={cluster.bootstrap_multiaddr}, admit={cluster.admission_url}, "
            f"owners={cluster.owner_node_ids})",
            flush=True,
        )

        behaviors = build_learner_behaviors(
            n_learners=learners,
            mix_str=mix,
            churn_per_min=churn,
            join_ramp_s=join_ramp_s,
            duration_s=duration_s,
            faults_str=faults,
            seed=seed,
            spark_step_s=spark_step_s,
            m5_step_s=m5_step_s,
            steps_per_round=steps_per_round,
            density=density,
            router_skew_alpha=router_skew_alpha,
            expert_payload_bytes=expert_payload_bytes,
            expert_layers=exp_layers,
            expert_count=exp_count,
        )

        if behavior_overrides:
            from dataclasses import replace as _dc_replace
            behaviors = [_dc_replace(b, **behavior_overrides) for b in behaviors]
        if callable(on_cluster_ready):
            on_cluster_ready(cluster)

        # Shard N learners across packed worker OS processes
        k = max(1, int(learners_per_proc))
        n_workers = max(1, (len(behaviors) + k - 1) // k)
        worker_status_files: list[Path] = []
        worker_result_files: list[Path] = []
        worker_procs: list[Any] = []

        endpoints_doc = {
            "trust_dir": str(cluster.trust_dir),
            "sidecar_ctl": cluster.sidecar_ctl,
            "admission_url": cluster.admission_url,
            "admission_tls_sha256": cluster.admission_tls_sha256.hex(),
            "canon_signed_manifest_path": str(cluster._canon_man_path),
            "owner_composers": list(cluster.owner_composers),
            "genesis_dir": str(cluster.genesis_dir),
            "trunk_relays": list(cluster.relay_backbone_eps[:1] if bench_single_relay
                                 else cluster.relay_backbone_eps[int(getattr(cluster, "control_relays", 0)):]),
            # sealed dedicated control relay placement: a learner's session uses the relays above only
            "learner_relays_only": bool(getattr(cluster, "control_relays", 0)),
            "bench_relay": str(cluster.relay_backbone_eps[0]) if bench_single_relay else "",
            "home_pubkeys": {str(relay_b): hv.hex() for relay_b, hv in cluster.home_pubkeys.items()},
            "canon_urls": list(cluster.canon_urls),
            "package_digest": cluster.package_digest.hex(),
            "run_epoch": cluster.run_epoch,
            "seed": seed,
        }

        workers_dir = work_dir / "workers"
        workers_dir.mkdir(parents=True, exist_ok=True)
        for wi in range(n_workers):
            chunk = behaviors[wi * k : (wi + 1) * k]
            if not chunk:
                continue
            spec_file = workers_dir / f"worker_{wi:03d}_spec.json"
            status_file = workers_dir / f"worker_{wi:03d}_status.json"
            result_file = workers_dir / f"worker_{wi:03d}_result.json"
            wspec = {
                "endpoints": endpoints_doc,
                "behaviors": [asdict(b) for b in chunk],
                "work_dir": str(workers_dir / f"w{wi:03d}"),
                "duration_s": float(duration_s),
                "status_out": str(status_file),
                "result_out": str(result_file),
            }
            spec_file.write_text(json.dumps(wspec), encoding="utf-8")
            worker_env = {
                "OMP_NUM_THREADS": "1",
                "MALLOC_ARENA_MAX": "2",
                "MESH_TRUNK_HOME_MAP": cluster._home_map_str,
                "MESH_TRUNK_RELAYS": cluster._relays_env_str,
                "MESH_TRUNK_ROUTER_FAMILY": "1",
                **cluster.grpc_tls_client_env(),
            }
            tp = cluster._spawn(
                f"worker-{wi:03d}",
                "learner_worker",
                [*worker_cmd_prefix, cluster.python_bin, "-u", "-m", "mesh.participant.backends.synthetic", "--worker-spec", str(spec_file)],
                env=worker_env,
            )
            worker_status_files.append(status_file)
            worker_result_files.append(result_file)
            worker_procs.append(tp)

        for xi, xw in enumerate(extra_workers or ()):
            spec_file = workers_dir / f"extra_{xi:03d}_spec.json"
            status_file = workers_dir / f"extra_{xi:03d}_status.json"
            result_file = workers_dir / f"extra_{xi:03d}_result.json"
            xspec = {
                "endpoints": endpoints_doc,
                "behaviors": list(xw["behaviors"]),
                "work_dir": str(workers_dir / f"x{xi:03d}"),
                "duration_s": float(duration_s),
                "status_out": str(status_file),
                "result_out": str(result_file),
                **({"learner_class": str(xw["learner_class"])} if xw.get("learner_class") else {}),
                **({"attacks": dict(xw["attacks"])} if xw.get("attacks") else {}),
            }
            spec_file.write_text(json.dumps(xspec), encoding="utf-8")
            tp = cluster._spawn(
                f"extra-{xi:03d}",
                "learner_worker",
                [*worker_cmd_prefix, cluster.python_bin, "-u", "-m", "mesh.participant.backends.synthetic", "--worker-spec", str(spec_file)],
                env={
                    "OMP_NUM_THREADS": "1",
                    "MALLOC_ARENA_MAX": "2",
                    "MESH_TRUNK_HOME_MAP": cluster._home_map_str,
                    "MESH_TRUNK_RELAYS": cluster._relays_env_str,
                    "MESH_TRUNK_ROUTER_FAMILY": "1",
                    **cluster.grpc_tls_client_env(),
                },
            )
            worker_procs.append(tp)
        print(f"[sim] launched {learners} synthetic learners across {len(worker_procs)} worker process(es) for {duration_s:.0f}s", flush=True)

        t_run0 = time.monotonic()
        prev_rev = 0
        prev_ts = t_run0
        minute_idx = 0
        next_minute_at = t_run0 + 60.0
        minute_reports: list[dict[str, Any]] = []

        while True:
            alive_workers = sum(1 for wp in worker_procs if wp.proc.poll() is None)
            now = time.monotonic()
            if now >= next_minute_at or alive_workers == 0:
                minute_idx += 1
                elapsed = now - t_run0
                pid_map = {p.label: (int(p.proc.pid), p.role) for p in cluster.processes}
                proc_stats = sample_process_stats(pid_map)
                trunk_stats = sample_trunk_homes(cluster.home_status_urls)
                etcd_stats = sample_etcd_status(cluster.etcd_endpoints, cluster.etcd_bin)
                cur_rev = int(etcd_stats.get("revision", 0))
                dt_rev = max(1.0, now - prev_ts)
                if etcd_stats:
                    etcd_stats["writes_per_s"] = round(max(0, cur_rev - prev_rev) / dt_rev, 2)
                prev_rev = cur_rev
                prev_ts = now
                head_stats = sample_head_publish_logs(work_dir / "logs")

                live_snaps = []
                for sf in worker_status_files:
                    if sf.is_file():
                        try:
                            live_snaps.append(json.loads(sf.read_text(encoding="utf-8")))
                        except Exception:
                            pass
                live_agg = _aggregate_worker_results(live_snaps, elapsed)

                mrep = {
                    "minute": minute_idx,
                    "ts": time.time(),
                    "elapsed_s": round(elapsed, 2),
                    "alive_workers": alive_workers,
                    "admission": cluster.query_admission_stats(),
                    "learner_aggregate": live_agg,
                    "trunk_homes": trunk_stats,
                    "etcd": etcd_stats,
                    "head_publish": head_stats,
                    "processes": proc_stats,
                }
                minute_reports.append(mrep)
                (report_dir / f"report_minute_{minute_idx:03d}.json").write_text(
                    json.dumps(mrep, indent=2), encoding="utf-8"
                )
                print(
                    f"[sim min={minute_idx}] elapsed={elapsed:.0f}s live={live_agg['currently_live']}/{learners} "
                    f"(joined_ever={live_agg['joined']}) steps={live_agg['steps']} offers={live_agg['offers_sent']} "
                    f"installs={live_agg['installs']} grants={live_agg['grants_issued']}/{live_agg['grants_completed']} "
                    f"corpus_ver={live_agg['corpus_blocks_verified']} "
                    f"trunk_v={trunk_stats['min_version']}..{trunk_stats['max_version']} "
                    f"etcd_rev={cur_rev} ({etcd_stats.get('writes_per_s', 0)}/s)",
                    flush=True,
                )
                next_minute_at = now + 60.0
            if alive_workers == 0:
                break
            if (now - t_run0) > duration_s + 90.0:
                print("[sim] worker drain grace exceeded; stopping workers", flush=True)
                break
            time.sleep(1.0)

        elapsed_total = time.monotonic() - t_run0

        # Collect final worker results AND stop dynamic owners cleanly to collect their results
        worker_exit_codes: dict[str, int | None] = {}
        for idx, p in enumerate(worker_procs):
            if p.proc.poll() is None:
                p.proc.terminate()
                try:
                    p.proc.wait(timeout=10.0)
                except Exception:
                    p.proc.kill()
            worker_exit_codes[f"worker-{idx:03d}"] = p.proc.returncode

        owner_results = cluster.stop_owners_and_collect()
        owner_agg = _aggregate_owner_results(owner_results)

        worker_results = []
        for rf in worker_result_files:
            if rf.is_file():
                try:
                    worker_results.append(json.loads(rf.read_text(encoding="utf-8")))
                except Exception:
                    pass
        final_agg = _aggregate_worker_results(worker_results, elapsed_total)
        all_learner_rows = [l for w in worker_results for l in (w.get("learners") or [])]
        grant_windows = evaluate_grant_windows(all_learner_rows, ramp_s=ramp_s, elapsed_s=elapsed_total, window_s=60.0)
        final_trunk = sample_trunk_homes(cluster.home_status_urls)
        final_etcd = sample_etcd_status(cluster.etcd_endpoints, cluster.etcd_bin)
        etcd_prefix_counts = sample_etcd_prefix_counts(cluster.etcd_endpoints, cluster.etcd_bin)
        if final_etcd:
            final_etcd["writes_per_s"] = round(int(final_etcd.get("revision", 0)) / max(1.0, elapsed_total), 2)
            final_etcd["prefix_counts"] = etcd_prefix_counts
        final_head = sample_head_publish_logs(work_dir / "logs")
        all_grant_traces = [tr for w in worker_results for tr in (w.get("grant_traces") or [])]
        server_grant_profile = sample_grant_profile_logs(work_dir / "logs")
        client_grant_profile = summarize_grant_traces(all_grant_traces)
        grant_profile_summary = {
            "client": client_grant_profile,
            "server_relay_warnings_ms": server_grant_profile.get("relay_warnings_ms", {}),
            "server_snapshots": server_grant_profile.get("server_snapshots", {}),
        }
        pid_map = {p.label: (int(p.proc.pid), p.role) for p in cluster.processes}
        final_procs = sample_process_stats(pid_map)

        # Pull authoritative VersionRecords + home Ed25519 proofs from relays and run the
        # INDEPENDENT pure-NumPy oracle (zero imports from trunk_syncer merge/outer/publish/syncer)!
        print("[sim] running INDEPENDENT pure-NumPy exactness oracle against relay VersionRecords...", flush=True)
        tls_env = cluster.grpc_tls_client_env()
        oracle_env = {
            "MESH_TRUNK_HOME_MAP": cluster._home_map_str,
            "MESH_TRUNK_RELAYS": cluster._relays_env_str,
            "MESH_TRUNK_ROUTER_FAMILY": "1",
            # This reader holds no home keys, so the transport pages at 24 records; with a signed term
            # in every record proof a page of 24 proofs is over gRPC's 8 KiB metadata limit and the whole
            # read of a fragment with 24 or more versions fails (run trunk11: fragments 15 and 21,
            # "received metadata size exceeds soft limit (10641 vs. 8192)"). 12 records a page.
            "MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE": "12",
            **tls_env,
        }
        prev_env = {k: os.environ.get(k) for k in oracle_env}
        os.environ.update(oracle_env)
        records_by_frag: dict[int, list[Any]] = {}
        all_record_proofs: dict[str, Any] = {}
        reader = RelayLearnerTransport(
            list(cluster.relay_backbone_eps),
            run_id=cluster.binding["run_id"],
            node_id=0,
            timeout_s=30.0,
            max_attempts=3,
            blocking=True,
            shard_reads=True,
        )
        try:
            for fid in range(fragments):
                try:
                    items = reader.poll_records(fid, 0, include_blobs=False)
                    records_by_frag[fid] = [rec for rec, _blob in items]
                    if getattr(reader, "last_record_proofs", None):
                        all_record_proofs.update(reader.last_record_proofs)
                except Exception as exc:
                    print(f"[sim] oracle poll_records(f={fid}) error: {exc}", flush=True)
                    records_by_frag[fid] = []
        finally:
            reader.close()
            for k, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

        all_subs = [s for w in worker_results for s in (w.get("submissions") or [])] + [
            s for o in owner_results for s in (o.get("submissions") or [])
        ]
        all_receipts = [r for w in worker_results for r in (w.get("signed_receipts") or [])] + [
            r for o in owner_results for r in (o.get("signed_receipts") or [])
        ]
        all_journals = [j for w in worker_results for j in (w.get("install_journal") or [])] + [
            j for o in owner_results for j in (o.get("install_journal") or [])
        ]
        all_exp = [
            base64.b64decode(b)
            for w in worker_results
            for b in (w.get("expert_payloads_b64") or [])
        ]

        # A run whose sealed guards judge grant scope is checked WITH the data authority's completed-grant
        # records, each with its position on the fleet clock (mesh/guards/checker_grants.py): without them
        # the checker cannot judge a grant refusal at all, and without the position not the two about a
        # grant's age. {} for a run that seals no grant scope (the call is then what it was).
        grant_kwargs: dict[str, Any] = {}
        try:
            from mesh.guards import checker_grants as _CG

            if _CG.grant_scope_is_sealed(cluster.run_object.get("update_guards")):
                from mesh.control.client import EtcdControlStore as _Store

                grant_kwargs = _CG.grant_inputs_for_checkers(
                    update_guards=cluster.run_object.get("update_guards"),
                    store=_Store(list(cluster.etcd_endpoints), timeout=10.0), run_id=str(cluster.binding["run_id"]),
                    participant_by_node={int(s["node_id"]): str(s["participant_id"]) for s in all_subs
                                         if "node_id" in s and s.get("participant_id")})
                print(f"[sim] grant records handed to the checker: {len(grant_kwargs['grant_records'])} "
                      f"(identities {len(grant_kwargs['grant_identities'])})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the checker then reports the run as not judged, by name
            print(f"[sim] grant records could not be read for the checker: {type(exc).__name__}: {exc}", flush=True)
            grant_kwargs = {}

        oracle_report = verify_fleet_independent(
            **grant_kwargs,
            genesis_dir=cluster.genesis_dir,
            sealed_policy=cluster.run_object.get("legacy_trunk_home"),
            records_by_fragment=records_by_frag,
            record_proofs=all_record_proofs,
            **_term_grant_check_args(cluster.run_object),
            submissions=all_subs,
            learner_receipts=all_receipts,
            install_journals=all_journals,
            expert_payloads=all_exp,
            owner_node_ids=cluster.owner_node_ids,
            replay_fragments=replay_fragments,
            require_home_proofs=True,
            require_all_fragments_advancing=False,
            seed=seed,
            update_guards=cluster.run_object.get("update_guards"),
            attestation=_attestation_checker_view(cluster),      # None unless the run seals attestation
        )

        # Per trunk identity: what the homes' committed records did with its offers.
        contributors: dict[str, dict[str, Any]] = {}
        for _fid, _recs in records_by_frag.items():
            for _rec in _recs:
                for _c in getattr(_rec, "contributors", ()) or ():
                    row = contributors.setdefault(
                        str(_c.node_id), {"accepted": 0, "rejected": {}, "weight": 0.0, "c_tokens": 0},
                    )
                    if str(_c.disposition) == "accepted":
                        row["accepted"] += 1
                        row["weight"] += float(_c.weight)
                        row["c_tokens"] += int(_c.c_tokens)
                    else:
                        why = str(_c.disposition).split(":", 1)[-1]
                        row["rejected"][why] = int(row["rejected"].get(why, 0)) + 1

        # What the homes published, from the committed UPDATE records' own statistics: how many versions,
        # the bytes of their blobs ("pub.bytes"), and how many say they are sparse additive updates
        # ("pub.xadd", sealed publication_additive) with which rule.
        publications: dict[str, Any] = {"updates": 0, "bytes": 0, "additive_updates": 0, "additive_rules": [],
                                        "records_without_bytes": 0, "per_fragment": {}}
        for _fid, _recs in sorted(records_by_frag.items()):
            _row = {"updates": 0, "bytes": 0, "additive_updates": 0}
            for _rec in _recs:
                _st = _rec.stats if hasattr(getattr(_rec, "stats", None), "get") else {}
                if str(getattr(_rec, "kind", "")) != "UPDATE":
                    continue
                _row["updates"] += 1
                if "pub.bytes" in _st:
                    _row["bytes"] += int(_st["pub.bytes"])
                else:
                    publications["records_without_bytes"] += 1
                if float(_st.get("pub.xadd", 0.0) or 0.0) == 1.0:
                    _row["additive_updates"] += 1
                    _rule = f"{int(_st.get('pub.xadd_per_block', 0))}:{int(_st.get('pub.xadd_form', 0))}"
                    if _rule not in publications["additive_rules"]:
                        publications["additive_rules"].append(_rule)
            publications["per_fragment"][str(_fid)] = _row
            for _k in ("updates", "bytes", "additive_updates"):
                publications[_k] += _row[_k]

        # Scan process logs before teardown
        log_error_scan = scan_process_logs(work_dir / "logs")
        admission_stats = cluster.query_admission_stats()

        final_report: dict[str, Any] = {
            "config": config_summary,
            "elapsed_s": round(elapsed_total, 2),
            "env_audit": cluster.env_audit,
            "admission": admission_stats,
            "owners": owner_agg,
            "worker_exit_codes": worker_exit_codes,
            "learner_aggregate": final_agg,
            "grant_window_coverage": grant_windows,
            "trunk_homes": final_trunk,
            "etcd": final_etcd,
            "head_publish": final_head,
            "grant_profile": grant_profile_summary,
            "processes": final_procs,
            "log_error_scan": log_error_scan,
            "oracle": oracle_report.to_dict(),
            "minutes": len(minute_reports),
            "contributors": contributors,
            "publications": publications,
        }
        pass_criteria = evaluate_pass_criteria(final_report)
        final_report["pass_criteria"] = pass_criteria

        (report_dir / "report_final.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
        md = render_markdown_report(final_report)
        (report_dir / "REPORT.md").write_text(md, encoding="utf-8")

        if bundle_dir is not None:
            binfo = write_evidence_bundle(
                bundle_dir=bundle_dir,
                work_dir=work_dir,
                report=final_report,
                report_md=md,
                minute_reports=minute_reports,
                learner_rows=all_learner_rows,
                etcd_prefix_counts=etcd_prefix_counts,
                env_audit=cluster.env_audit,
                pass_criteria=pass_criteria,
                grant_profile_raw={
                    "client_traces": all_grant_traces,
                    "client_summary": client_grant_profile,
                    "server": server_grant_profile,
                },
            )
            final_report["evidence_bundle"] = binfo
            print(
                f"[sim] evidence bundle written: {binfo['bundle_dir']} "
                f"({binfo['total_bytes'] / 1024:.1f} KiB, {binfo['log_files_archived']} logs)",
                flush=True,
            )

        print(
            f"[sim] DONE elapsed={elapsed_total:.1f}s passed={pass_criteria['passed']} "
            f"failed_checks={pass_criteria['failed_checks']} "
            f"oracle_exact={oracle_report.exact} versions={oracle_report.versions_checked} "
            f"updates={oracle_report.updates_checked} "
            f"advancing_frags={oracle_report.fragments_advancing}/{oracle_report.fragments_total} "
            f"replay_frags={oracle_report.replay_verified_fragments}/{oracle_report.fragments_total} "
            f"grants_60s_min_pct={grant_windows['min_pct_completed']}% "
            f"owner_folds={owner_agg['folds_performed']} report={report_dir / 'REPORT.md'}",
            flush=True,
        )
        return final_report
    finally:
        _hold = str((control_store_fixture or {}).get("stop_hold_file") or "")
        if _hold:
            # A driver that audits the control store after the learners have gone (--stop-hold-file) makes this
            # file when it has read what it needs; the store is not stopped under it. At most 90 s.
            _until = time.monotonic() + 90.0
            while time.monotonic() < _until and not os.path.exists(_hold):
                time.sleep(0.25)
        print(f"[sim] stopping cluster at_unix={time.time():.3f}", flush=True)  # a driver counts error lines only up to here
        cluster.stop()
