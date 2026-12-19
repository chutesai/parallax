"""Hostile ladder driver: runs 128 or 512 honest simulated learners against the
real syncer stack while launching one adversary class (churn, resource_abuse,
protocol_abuse, data_poisoning, sybil) in a separate OS process.

Usage:
    python -m mesh.sim.adversary.ladder \
        --attack-class data_poisoning \
        --honest-learners 128 \
        --duration 600 \
        --relays 6 --homes 3 \
        --work-dir /dev/shm/parallax_1k/s91_hostile/n128_poison \
        --result-out results/s91_hostile/n128_data_poisoning.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
from mesh.sim.adversary.robustness import (
    evaluate_hostile_run,
    evaluate_trunk_poisoning_impact,
)
from mesh.sim.cluster import REPO_ROOT, SimCluster
from mesh.sim.report import (
    sample_etcd_status,
    sample_head_publish_logs,
    sample_process_stats,
    sample_trunk_homes,
)
from mesh.sim.runner import _aggregate_worker_results, build_learner_behaviors

ATTACK_CLASSES: tuple[str, ...] = (
    "churn",
    "resource_abuse",
    "protocol_abuse",
    "data_poisoning",
    "sybil",
)


def _git_head_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=5.0
        )
        return out.strip()
    except Exception:
        return "unknown"


def _measure_head_publish_max_gap_s(logs_dir: Path, run_start_wall: float, run_end_wall: float) -> dict[str, Any]:
    """Parse relay logs for head publication timestamps and compute max gap between publishes."""
    ts_list: list[float] = []
    # Match ISO timestamps or unix floats on head_publish lines
    iso_re = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?)")
    for p in sorted(logs_dir.glob("relay-*.log")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for line in text.splitlines():
            if "head_publish" not in line and "published head" not in line.lower():
                continue
            m = iso_re.search(line)
            if m:
                try:
                    t = dt.datetime.fromisoformat(m.group(1).replace(" ", "T")).timestamp()
                    if run_start_wall - 10.0 <= t <= run_end_wall + 10.0:
                        ts_list.append(t)
                except Exception:
                    pass
    ts_list.sort()
    max_gap = 0.0
    if len(ts_list) >= 2:
        for a, b in zip(ts_list, ts_list[1:]):
            if b - a > max_gap:
                max_gap = b - a
    return {
        "samples": len(ts_list),
        "max_gap_s": round(max_gap, 3),
    }


def _collect_actual_pubs_from_homes(cluster: SimCluster, n_fragments: int) -> dict[int, Any]:
    """Read latest published fragment vectors from trunk home state checkpoints or relay records."""
    import numpy as np
    from ops.a1 import genesis_manifest as gm
    from mesh.runtime.trunk_syncer.persistence import load_state_snapshot

    pubs: dict[int, Any] = {}
    manifest = gm.load_manifest(cluster.genesis_dir)
    for hc in getattr(cluster, "_home_configs", ()):
        sdir = Path(hc["state_dir"])
        for fid in hc.get("fragments") or ():
            # Check for latest persisted snapshot in state_dir if available
            snap_candidates = sorted(sdir.glob(f"*f{fid:03d}*.pt")) + sorted(sdir.glob(f"*frag_{fid}*.pt"))
            if snap_candidates:
                try:
                    import torch
                    obj = torch.load(snap_candidates[-1], map_location="cpu", weights_only=False)
                    if isinstance(obj, dict) and "pub" in obj:
                        pubs[int(fid)] = obj["pub"].detach().cpu().float().numpy().reshape(-1)
                        continue
                except Exception:
                    pass
    return pubs


def _poll_records_paged(reader: RelayLearnerTransport, fid: int, *, include_blobs: bool, page_size: int = 12) -> list[tuple[Any, bytes]]:
    """Page TrunkFetchVersion in small batches so x-mesh-trunk-record-proofs trailing
    metadata never exceeds gRPC's 8 KiB / 16 KiB limit."""
    out: list[tuple[Any, bytes]] = []
    since = 0
    while True:
        try:
            batch = reader.poll_records(fid, since, max_records=page_size, include_blobs=include_blobs)
        except Exception:
            break
        if not batch:
            break
        added = 0
        for rec, blob in batch:
            v = int(rec.version)
            if v > since:
                out.append((rec, blob))
                since = v
                added += 1
        if added == 0 or len(batch) < page_size:
            break
    return out


def _reconstruct_actual_pubs_via_records(
    cluster: SimCluster,
    records_by_frag: dict[int, list[Any]],
    all_subs: Sequence[dict[str, Any]],
    *,
    min_cohort: int,
    seed: int,
    fragments_to_check: Sequence[int],
) -> dict[int, Any]:
    """Reconstruct actual published fragment vectors by applying the relay's authoritative
    VersionRecord blobs onto genesis Pub_0 (works identically for honest AND poisoned rounds!)."""
    from ops.a1 import genesis_manifest as gm
    from mesh.runtime.trunk_syncer.install import install as trunk_install
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

    manifest = gm.load_manifest(cluster.genesis_dir)
    actual_pubs: dict[int, Any] = {}

    prev_hm = os.environ.get("MESH_TRUNK_HOME_MAP")
    prev_rel = os.environ.get("MESH_TRUNK_RELAYS")
    prev_rf = os.environ.get("MESH_TRUNK_ROUTER_FAMILY")
    os.environ["MESH_TRUNK_HOME_MAP"] = cluster._home_map_str
    os.environ["MESH_TRUNK_RELAYS"] = cluster._relays_env_str
    os.environ["MESH_TRUNK_ROUTER_FAMILY"] = "1"
    reader = RelayLearnerTransport(
        list(cluster.relay_backbone_eps),
        run_id=cluster.binding["run_id"],
        node_id=0,
        timeout_s=30.0,
        max_attempts=2,
        blocking=True,
        shard_reads=True,
    )
    try:
        for fid in fragments_to_check:
            pub = gm.load_pub(manifest, int(fid), verify=True).clone()
            items = _poll_records_paged(reader, int(fid), include_blobs=True, page_size=8)
            for rec, blob in items:
                if rec.kind == KIND_UPDATE and blob:
                    try:
                        pub = trunk_install(pub, blob)
                    except Exception:
                        pass
            actual_pubs[int(fid)] = pub.detach().cpu().float().numpy().reshape(-1)
    finally:
        reader.close()
        for k, prev in (
            ("MESH_TRUNK_HOME_MAP", prev_hm),
            ("MESH_TRUNK_RELAYS", prev_rel),
            ("MESH_TRUNK_ROUTER_FAMILY", prev_rf),
        ):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    return actual_pubs


def run_hostile_ladder_step(
    *,
    attack_class: str,
    honest_learners: int = 128,
    duration_s: float = 600.0,
    shape: str = "fine3_p2_e8_k2_d128_cpu",
    relays: int = 6,
    homes: int = 3,
    corpus_replicas: int = 1,
    fragments: int = 24,
    learners_per_proc: int = 64,
    relay_workers: int = 128,
    dyn_max_concurrency: int = 64,
    syncer_threads: int = 2,
    min_cohort: int = 2,
    use_learner_tier: bool = True,
    collusion_fraction: float = 0.20,
    sybil_identities: int = 2048,
    sybil_cohort: int = 16,
    work_dir: Path,
    result_out: Path | None = None,
    seed: int = 9100,
) -> dict[str, Any]:
    if attack_class not in ATTACK_CLASSES:
        raise ValueError(f"unknown attack_class {attack_class!r}; expected one of {ATTACK_CLASSES}")

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    commit_id = _git_head_commit()
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    lt_policy = (
        {
            "v": 1,
            "enabled": True,
            "mode": "two_tier",
            "session_lease_ms": 60_000,
            "vouch_period_ms": 2_000,
            "max_learners_per_relay": max(512, int(honest_learners) * 2),
            "allow_zero_learners": True,
        }
        if use_learner_tier
        else None
    )

    # Size corpus blocks generously so grants never exhaust mid-run across 10-min 128/512 runs
    est_grants = int(max(16, honest_learners) * max(2.0, duration_s / 15.0))
    blocks_per_member = max(256, min(4096, est_grants * 2))

    cluster = SimCluster(
        work_dir=work_dir,
        shape_id=shape,
        n_relays=relays,
        n_homes=homes,
        n_corpus_replicas=corpus_replicas,
        n_fragments=fragments,
        max_nodes=max(1024, int(honest_learners) * 2),
        min_cohort=min_cohort,
        relay_workers=relay_workers,
        dyn_max_concurrency=dyn_max_concurrency,
        syncer_threads=syncer_threads,
        learner_tier=lt_policy,
        blocks_per_member=blocks_per_member,
        seed=seed,
    )

    print(
        f"[hostile] START class={attack_class} honest={honest_learners} duration={duration_s:.0f}s "
        f"relays={relays} homes={homes} tier={'learner' if use_learner_tier else 'member'} commit={commit_id[:10]}",
        flush=True,
    )
    t_cluster0 = time.monotonic()
    last_start_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            cluster.start()
            last_start_err = None
            break
        except Exception as exc:
            last_start_err = exc
            print(f"[hostile] cluster.start attempt {attempt}/3 failed: {exc}; cleaning up and retrying...", flush=True)
            cluster.stop()
            if attempt < 3:
                import shutil
                for child in work_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                cluster = SimCluster(
                    work_dir=work_dir,
                    shape_id=shape,
                    n_relays=relays,
                    n_homes=homes,
                    n_corpus_replicas=corpus_replicas,
                    n_fragments=fragments,
                    max_nodes=max(1024, int(honest_learners) * 2),
                    min_cohort=min_cohort,
                    relay_workers=relay_workers,
                    dyn_max_concurrency=dyn_max_concurrency,
                    syncer_threads=syncer_threads,
                    learner_tier=lt_policy,
                    blocks_per_member=blocks_per_member,
                    seed=seed + attempt,
                )
    if last_start_err is not None:
        raise last_start_err
    try:
        print(
            f"[hostile] cluster READY in {time.monotonic() - t_cluster0:.1f}s "
            f"(admit={cluster.admission_url}, relays={len(cluster.relay_backbone_eps)}, homes={len(cluster.home_status_urls)})",
            flush=True,
        )

        # Let learner-pxp2p adopt the initial head BEFORE spawning 128-512 worker threads
        # so its 3s schema-validator subprocess is never starved by worker startup burst.
        from mesh.discovery.client import DiscoveryClient
        from mesh.participant import session as _SS

        _root_pub = _SS.read_image_root(cluster.trust_dir)
        _disc = DiscoveryClient(cluster.sidecar_ctl, timeout=15.0)
        _warm_deadline = time.monotonic() + 45.0
        _sidecar_ready = False
        while time.monotonic() < _warm_deadline:
            try:
                _SS.TrustAnchors.from_discovery(_root_pub, _disc, now_ms=int(time.time_ns() // 1_000_000))
                _sidecar_ready = True
                break
            except Exception:
                time.sleep(0.5)
        print(f"[hostile] learner-pxp2p head ready={_sidecar_ready} in {time.monotonic() - t_cluster0:.1f}s", flush=True)

        # Build honest learner behaviors (zero faults on honest learners)
        behaviors = build_learner_behaviors(
            n_learners=honest_learners,
            mix_str="spark:70,m5:30",
            churn_per_min=0.0,
            duration_s=duration_s,
            faults_str="",
            seed=seed,
            spark_step_s=0.25,
            m5_step_s=0.45,
            steps_per_round=24,
            density=0.125,
            enable_grants=True,
            enable_corpus=True,
            enable_experts=True,
        )

        endpoints_doc = {
            "trust_dir": str(cluster.trust_dir),
            "sidecar_ctl": cluster.sidecar_ctl,
            "admission_url": cluster.admission_url,
            "genesis_dir": str(cluster.genesis_dir),
            "trunk_relays": list(cluster.relay_backbone_eps),
            "home_pubkeys": {str(relay_b): hv.hex() for relay_b, hv in cluster.home_pubkeys.items()},
            "canon_urls": list(cluster.canon_urls),
            "package_digest": cluster.package_digest.hex(),
            "run_epoch": cluster.run_epoch,
            "seed": seed,
        }

        workers_dir = work_dir / "workers"
        workers_dir.mkdir(parents=True, exist_ok=True)
        k = max(1, int(learners_per_proc))
        n_workers = max(1, (len(behaviors) + k - 1) // k)
        worker_status_files: list[Path] = []
        worker_result_files: list[Path] = []
        worker_procs: list[Any] = []

        for wi in range(n_workers):
            chunk = behaviors[wi * k : (wi + 1) * k]
            if not chunk:
                continue
            spec_file = workers_dir / f"honest_{wi:03d}_spec.json"
            status_file = workers_dir / f"honest_{wi:03d}_status.json"
            result_file = workers_dir / f"honest_{wi:03d}_result.json"
            wspec = {
                "endpoints": endpoints_doc,
                "behaviors": [asdict(b) for b in chunk],
                "work_dir": str(workers_dir / f"honest_{wi:03d}"),
                "duration_s": float(duration_s),
                "status_out": str(status_file),
                "result_out": str(result_file),
            }
            spec_file.write_text(json.dumps(wspec), encoding="utf-8")
            tp = cluster._spawn(
                f"honest-{wi:03d}",
                "learner_worker",
                [cluster.python_bin, "-u", "-m", "mesh.participant.backends.synthetic", "--worker-spec", str(spec_file)],
                env={
                    "OMP_NUM_THREADS": "1",
                    "MALLOC_ARENA_MAX": "2",
                    "MESH_HOST_MEMORY_RECLAIM": "0",
                    "MESH_TRUNK_HOME_MAP": cluster._home_map_str,
                    "MESH_TRUNK_RELAYS": cluster._relays_env_str,
                    "MESH_TRUNK_ROUTER_FAMILY": "1",
                },
            )
            worker_status_files.append(status_file)
            worker_result_files.append(result_file)
            worker_procs.append(tp)

        # Spawn adversary worker process
        adv_dir = work_dir / "adversary"
        adv_dir.mkdir(parents=True, exist_ok=True)
        adv_spec_file = adv_dir / "adv_spec.json"
        adv_result_file = adv_dir / "adv_result.json"
        adv_spec = {
            "attack_class": attack_class,
            "endpoints": endpoints_doc,
            "work_dir": str(adv_dir / "actor_work"),
            "duration_s": float(duration_s),
            "honest_learners": int(honest_learners),
            "collusion_fraction": float(collusion_fraction),
            "sybil_identities": int(sybil_identities),
            "sybil_cohort": int(sybil_cohort),
            "discovery_ports": list(cluster.relay_discovery_ports),
            "etcd_endpoints": list(cluster.etcd_endpoints),
            "home_status_urls": list(cluster.home_status_urls),
            "seed": seed + 77,
            "result_out": str(adv_result_file),
        }
        adv_spec_file.write_text(json.dumps(adv_spec), encoding="utf-8")
        adv_tp = cluster._spawn(
            f"adversary-{attack_class}",
            "adversary_worker",
            [cluster.python_bin, "-u", "-m", "mesh.sim.adversary.worker", "--spec", str(adv_spec_file)],
            env={
                "OMP_NUM_THREADS": "1",
                "MALLOC_ARENA_MAX": "2",
                "MESH_HOST_MEMORY_RECLAIM": "0",
                "MESH_TRUNK_HOME_MAP": cluster._home_map_str,
                "MESH_TRUNK_RELAYS": cluster._relays_env_str,
                "MESH_TRUNK_ROUTER_FAMILY": "1",
            },
        )
        print(
            f"[hostile] spawned {len(worker_procs)} honest worker(s) + 1 adversary worker ({attack_class})",
            flush=True,
        )

        t_run0 = time.monotonic()
        t_wall0 = time.time()
        prev_rev = 0
        prev_ts = t_run0
        minute_idx = 0
        next_minute_at = t_run0 + 60.0
        minute_reports: list[dict[str, Any]] = []

        while True:
            alive_honest = sum(1 for wp in worker_procs if wp.proc.poll() is None)
            now = time.monotonic()
            if now >= next_minute_at or alive_honest == 0:
                minute_idx += 1
                elapsed = now - t_run0
                pid_map = {p.label: (int(p.proc.pid), p.role) for p in cluster.processes}
                proc_stats = sample_process_stats(pid_map)
                trunk_stats = sample_trunk_homes(cluster.home_status_urls)
                etcd_stats = sample_etcd_status(cluster.etcd_endpoints, cluster.etcd_bin)
                cur_rev = int(etcd_stats.get("revision", 0))
                if etcd_stats:
                    etcd_stats["writes_per_s"] = round(max(0, cur_rev - prev_rev) / max(1.0, now - prev_ts), 2)
                prev_rev = cur_rev
                prev_ts = now

                live_snaps = []
                honest_grants_by_learner: dict[str, int] = {}
                for sf in worker_status_files:
                    if sf.is_file():
                        try:
                            snap = json.loads(sf.read_text(encoding="utf-8"))
                            live_snaps.append(snap)
                            for lr in snap.get("learners") or []:
                                honest_grants_by_learner[str(lr.get("label", ""))] = int(lr.get("grants_completed", 0))
                        except Exception:
                            pass
                live_agg = _aggregate_worker_results(live_snaps, elapsed)

                mrep = {
                    "minute": minute_idx,
                    "ts": time.time(),
                    "elapsed_s": round(elapsed, 2),
                    "alive_honest_workers": alive_honest,
                    "adversary_alive": adv_tp.proc.poll() is None,
                    "admission": cluster.admission_authority.stats() if cluster.admission_authority else {},
                    "honest_aggregate": live_agg,
                    "honest_grants_by_learner": honest_grants_by_learner,
                    "trunk_homes": trunk_stats,
                    "etcd": etcd_stats,
                    "processes": proc_stats,
                }
                minute_reports.append(mrep)
                print(
                    f"[hostile {attack_class} min={minute_idx}] elapsed={elapsed:.0f}s "
                    f"honest_joined={live_agg['joined']}/{honest_learners} "
                    f"grants_done={live_agg['grants_completed']} offers={live_agg['offers_sent']} "
                    f"trunk_v={trunk_stats.get('min_version', 0)}..{trunk_stats.get('max_version', 0)} "
                    f"etcd_rev={cur_rev} adv_alive={adv_tp.proc.poll() is None}",
                    flush=True,
                )
                next_minute_at = now + 60.0
            if alive_honest == 0:
                break
            if (now - t_run0) > duration_s + 90.0:
                print("[hostile] drain grace exceeded; terminating workers", flush=True)
                break
            time.sleep(1.0)

        elapsed_total = time.monotonic() - t_run0
        t_wall1 = time.time()

        # Stop workers cleanly
        for tp in list(worker_procs) + [adv_tp]:
            if tp.proc.poll() is None:
                tp.proc.terminate()
                try:
                    tp.proc.wait(timeout=10.0)
                except Exception:
                    tp.proc.kill()

        honest_results = []
        for rf in worker_result_files:
            if rf.is_file():
                try:
                    honest_results.append(json.loads(rf.read_text(encoding="utf-8")))
                except Exception:
                    pass
        final_honest_agg = _aggregate_worker_results(honest_results, elapsed_total)

        adv_doc: dict[str, Any] = {"summary": {}, "submissions": []}
        if adv_result_file.is_file():
            try:
                adv_doc = json.loads(adv_result_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        adv_summary = adv_doc.get("summary") or {}
        adv_subs = adv_doc.get("submissions") or []
        honest_subs = [s for w in honest_results for s in (w.get("submissions") or [])]

        final_trunk = sample_trunk_homes(cluster.home_status_urls)
        final_etcd = sample_etcd_status(cluster.etcd_endpoints, cluster.etcd_bin)
        final_head = sample_head_publish_logs(work_dir / "logs")
        head_gap = _measure_head_publish_max_gap_s(work_dir / "logs", t_wall0, t_wall1)
        final_head["max_gap_s"] = head_gap["max_gap_s"]
        final_head["gap_samples"] = head_gap["samples"]
        pid_map = {p.label: (int(p.proc.pid), p.role) for p in cluster.processes}
        final_procs = sample_process_stats(pid_map)

        # Pull authoritative VersionRecords from relays
        prev_hm = os.environ.get("MESH_TRUNK_HOME_MAP")
        prev_rel = os.environ.get("MESH_TRUNK_RELAYS")
        prev_rf = os.environ.get("MESH_TRUNK_ROUTER_FAMILY")
        os.environ["MESH_TRUNK_HOME_MAP"] = cluster._home_map_str
        os.environ["MESH_TRUNK_RELAYS"] = cluster._relays_env_str
        os.environ["MESH_TRUNK_ROUTER_FAMILY"] = "1"
        records_by_frag: dict[int, list[Any]] = {}
        reader = RelayLearnerTransport(
            list(cluster.relay_backbone_eps),
            run_id=cluster.binding["run_id"],
            node_id=0,
            timeout_s=30.0,
            max_attempts=2,
            blocking=True,
            shard_reads=True,
        )
        try:
            for fid in range(fragments):
                items = _poll_records_paged(reader, fid, include_blobs=False, page_size=12)
                records_by_frag[fid] = [rec for rec, _blob in items]
        finally:
            reader.close()
            for k, prev in (
                ("MESH_TRUNK_HOME_MAP", prev_hm),
                ("MESH_TRUNK_RELAYS", prev_rel),
                ("MESH_TRUNK_ROUTER_FAMILY", prev_rf),
            ):
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

        frags_adv = sum(1 for fid in range(fragments) if len(records_by_frag.get(fid, ())) > 0)
        final_trunk["fragments_advancing"] = frags_adv

        poisoning_impact = None
        if attack_class in ("data_poisoning", "sybil") and adv_subs:
            check_frags = sorted(set([0, 1, 2, fragments - 1]))
            actual_pubs = _reconstruct_actual_pubs_via_records(
                cluster,
                records_by_frag,
                honest_subs + adv_subs,
                min_cohort=min_cohort,
                seed=seed,
                fragments_to_check=check_frags,
            )
            from mesh.runtime.trunk_syncer.merge import SyncerConfig
            poisoning_impact = evaluate_trunk_poisoning_impact(
                genesis_dir=cluster.genesis_dir,
                records_by_fragment=records_by_frag,
                honest_submissions=honest_subs,
                adversarial_submissions=adv_subs,
                actual_pub_by_fragment=actual_pubs,
                syncer_cfg=SyncerConfig(min_cohort=min_cohort),
                seed=seed,
                fragments_to_check=check_frags,
            )

        verdict = evaluate_hostile_run(
            attack_class=attack_class,
            honest_learners=honest_learners,
            minute_reports=minute_reports,
            final_trunk_stats=final_trunk,
            final_process_stats=final_procs,
            head_publish_stats=final_head,
            adversary_summary=adv_summary,
            poisoning_impact=poisoning_impact,
            fragments_total=fragments,
        )

        report = {
            "commit": commit_id,
            "started_utc": started_utc,
            "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "config": {
                "attack_class": attack_class,
                "honest_learners": honest_learners,
                "duration_s": duration_s,
                "shape": shape,
                "relays": relays,
                "homes": homes,
                "corpus_replicas": corpus_replicas,
                "fragments": fragments,
                "use_learner_tier": use_learner_tier,
                "collusion_fraction": collusion_fraction,
                "sybil_identities": sybil_identities,
                "sybil_cohort": sybil_cohort,
                "seed": seed,
            },
            "elapsed_s": round(elapsed_total, 2),
            "verdict": verdict.to_dict(),
            "admission": cluster.admission_authority.stats() if cluster.admission_authority else {},
            "honest_aggregate": final_honest_agg,
            "adversary_summary": adv_summary,
            "trunk_homes": final_trunk,
            "etcd": final_etcd,
            "head_publish": final_head,
            "processes": final_procs,
            "minute_summary": [
                {
                    "minute": m["minute"],
                    "elapsed_s": m["elapsed_s"],
                    "honest_joined": m["honest_aggregate"]["joined"],
                    "honest_grants_completed": m["honest_aggregate"]["grants_completed"],
                    "honest_offers_sent": m["honest_aggregate"]["offers_sent"],
                    "trunk_min_v": m["trunk_homes"].get("min_version", 0),
                    "trunk_max_v": m["trunk_homes"].get("max_version", 0),
                    "etcd_rev": m["etcd"].get("revision", 0),
                }
                for m in minute_reports
            ],
        }

        rep_path = Path(result_out) if result_out else (work_dir / f"hostile_{attack_class}_n{honest_learners}.json")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[hostile] DONE class={attack_class} honest={honest_learners} passed={verdict.passed} "
            f"min_grant_win={verdict.min_honest_window_grant_fraction:.3f} "
            f"frags={frags_adv}/{fragments} hostile_acc={verdict.hostile_accepted}/{verdict.hostile_attempts} "
            f"failures={verdict.failures} out={rep_path}",
            flush=True,
        )
        return report
    finally:
        cluster.stop()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hostile ladder runner for 1k dynamic fleet")
    ap.add_argument("--attack-class", required=True, choices=list(ATTACK_CLASSES))
    ap.add_argument("--honest-learners", type=int, default=128)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--shape", default="fine3_p2_e8_k2_d128_cpu")
    ap.add_argument("--relays", type=int, default=6)
    ap.add_argument("--homes", type=int, default=3)
    ap.add_argument("--corpus-replicas", type=int, default=1)
    ap.add_argument("--fragments", type=int, default=24)
    ap.add_argument("--learners-per-proc", type=int, default=64)
    ap.add_argument("--relay-workers", type=int, default=128)
    ap.add_argument("--dyn-max-concurrency", type=int, default=64)
    ap.add_argument("--syncer-threads", type=int, default=2)
    ap.add_argument("--min-cohort", type=int, default=2)
    ap.add_argument("--no-learner-tier", action="store_true")
    ap.add_argument("--collusion-fraction", type=float, default=0.20)
    ap.add_argument("--sybil-identities", type=int, default=2048)
    ap.add_argument("--sybil-cohort", type=int, default=16)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--result-out", default="")
    ap.add_argument("--seed", type=int, default=9100)
    args = ap.parse_args(argv)

    run_hostile_ladder_step(
        attack_class=args.attack_class,
        honest_learners=args.honest_learners,
        duration_s=args.duration,
        shape=args.shape,
        relays=args.relays,
        homes=args.homes,
        corpus_replicas=args.corpus_replicas,
        fragments=args.fragments,
        learners_per_proc=args.learners_per_proc,
        relay_workers=args.relay_workers,
        dyn_max_concurrency=args.dyn_max_concurrency,
        syncer_threads=args.syncer_threads,
        min_cohort=args.min_cohort,
        use_learner_tier=not args.no_learner_tier,
        collusion_fraction=args.collusion_fraction,
        sybil_identities=args.sybil_identities,
        sybil_cohort=args.sybil_cohort,
        work_dir=Path(args.work_dir),
        result_out=Path(args.result_out) if args.result_out else None,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
