"""CLI entrypoint for the 1k-node fleet simulator: ``sim run`` and ``sim smoke``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mesh.sim.runner import run_scenario


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="sim",
        description="1k-node synthetic fleet simulator against the real syncer side.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser, *, defaults: dict) -> None:
        p.add_argument("--learners", type=int, default=defaults["learners"])
        p.add_argument("--shape", default=defaults["shape"])
        p.add_argument("--mix", default=defaults["mix"])
        p.add_argument("--churn", type=float, default=defaults["churn"], help="Joins and leaves per minute")
        p.add_argument("--duration", type=float, default=defaults["duration"], help="Run duration in seconds")
        p.add_argument("--faults", default=defaults["faults"], help="e.g. malformed:1,stale:1,straggler:2,loss:0.01")
        p.add_argument("--relays", type=int, default=defaults["relays"])
        p.add_argument("--homes", type=int, default=defaults["homes"])
        p.add_argument("--owners", type=int, default=defaults.get("owners", 2))
        p.add_argument("--corpus-replicas", type=int, default=defaults["corpus_replicas"])
        p.add_argument("--fragments", type=int, default=defaults["fragments"])
        p.add_argument("--learners-per-proc", type=int, default=defaults["learners_per_proc"])
        p.add_argument("--relay-workers", type=int, default=defaults["relay_workers"])
        p.add_argument("--dyn-max-concurrency", type=int, default=defaults["dyn_max_concurrency"])
        p.add_argument("--syncer-threads", type=int, default=defaults["syncer_threads"])
        p.add_argument("--min-cohort", type=int, default=defaults["min_cohort"])
        p.add_argument("--spark-step-s", type=float, default=defaults["spark_step_s"])
        p.add_argument("--m5-step-s", type=float, default=defaults["m5_step_s"])
        p.add_argument("--steps-per-round", type=int, default=defaults["steps_per_round"])
        p.add_argument("--density", type=float, default=defaults["density"])
        p.add_argument("--inventory", type=Path, default=None)
        p.add_argument("--work-dir", type=Path, default=None)
        p.add_argument("--report-dir", type=Path, default=None)
        p.add_argument("--bundle-dir", type=Path, default=None)
        p.add_argument("--seed", type=int, default=1337)
        p.add_argument("--replay-fragments", default="", help="Comma-separated fragment ids to replay (default: all)")
        p.add_argument("--learner-tier", action="store_true", default=False, help="Enable sealed two-tier learner control plane (the light lane)")
        p.add_argument("--learner-session-lease-ms", type=int, default=20000)
        p.add_argument("--learner-vouch-period-ms", type=int, default=5000)
        p.add_argument("--learner-max-per-relay", type=int, default=4096)
        p.add_argument("--blocks-per-member", type=int, default=0, help="0 = auto (256 in learner-tier, 64 in legacy open-admission)")
        p.add_argument("--expert-payload-bytes", type=int, default=1024)
        p.add_argument("--router-skew-alpha", type=float, default=1.1)
        p.add_argument(
            "--evl-open-admission-identity-fallback",
            action="store_true",
            default=False,
            help="Opt-in simulator-only fallback for EVL writes before the own lane merges (default OFF)",
        )
        p.add_argument(
            "--grant-profile",
            action="store_true",
            default=False,
            help="Enable server-side MESH_GRANT_PROFILE=1 timing instrumentation on relays",
        )
        p.add_argument(
            "--relay-max-bytes",
            type=int,
            default=0,
            help="Optional MESH_BACKBONE_STORE_MAX_BYTES cap per relay (0 = runtime default 32 GiB)",
        )
        p.add_argument(
            "--grant-shards",
            type=int,
            default=1,
            help="Sealed canon_corpus.grant_shards (1..16; default 1, omitted from RunObject when 1)",
        )

    def _add_profile(p: argparse.ArgumentParser) -> None:
        p.add_argument("--profile", default=None, help="Sealed scale profile name (scale_1k_v1); selects every sealed and sized value")
        p.add_argument("--expected-learners", type=int, default=0, help="Expected fleet size the profile's formulas use")
        p.add_argument("--proof-run", action="store_true", default=False, help="Required with --profile: the profile is for proof runs only")
        p.add_argument("--control-store-heartbeat-ms", type=int, default=0, help="Host fixture: raft heartbeat of the one-host control store voters (0 = 50 ms, as always)")
        p.add_argument("--control-store-election-timeout-ms", type=int, default=0, help="Host fixture: raft election timeout of the one-host control store voters (0 = 500 ms, as always)")
        p.add_argument("--sealed-t-hb-max-ms", type=int, default=0, help="Seal timing.T_hb_max to this instead of the stage-1 layout's 15000 (0 = the layout's value, as always); for runs with control store voters in several regions")
        p.add_argument("--sealed-rpc-submit-deadline-ms", type=int, default=0, help="Seal limits.rpc_submit_deadline_ms to this instead of the stage-1 layout's 5000 (0 = the layout's value)")
        p.add_argument("--store-standby-peer-url", default="", help="Host fixture, with a store recovery profile (_sr): the peer address of the control store's non-voting standby, sealed as relay_tier_policy.store_recovery.standby_peer_urls")
        p.add_argument("--stack-dump-labels", default="", help="Diagnosis fixture: comma-separated process labels (canon-origin, relay-0, ...) started so that SIGABRT writes every thread's stack to the process's log")
        p.add_argument("--stop-hold-file", default="", help="Driver fixture: before the cluster is stopped, wait (at most 90 s) until this file exists: the driver makes it when its audit of the control store has read what it needs")
        p.add_argument("--stack-sample-labels", default="", help="Diagnosis fixture: comma-separated process labels started under mesh.sim.stack_sampler (stacks of all threads, sampled when the driver asks; the process goes on)")
        p.add_argument("--corpus-auth-workers", type=int, default=0, help="Host fixture: the corpus servers' own --auth-workers (0 = their default of 8, as always); for runs with control store voters in several regions")
        p.add_argument("--control-store-gomemlimit", default="", help="Host fixture: Go memory limit of each control store voter (empty = 1024MiB, as always)")
        p.add_argument("--native-kernels", default="", help="Comma-separated native kernels to SEAL into the run object (wire_auth, trunk_merge, head_export), pinned to the hash of the tree's installed library; empty seals none")
        p.add_argument("--placement", default="spec_hosts", choices=("spec_hosts", "one_host", "relay_bench", "spec_hosts_r16", "spec_hosts_cv"),
                       help="Sealed with the profile: host counts of the specification, or every trusted process on one host")
        p.add_argument("--service-cores", default="", help="Host-local: cores for trusted services, e.g. 32-41")
        p.add_argument("--load-cores", default="", help="Host-local: cores for simulated learner processes, e.g. 42-47")
        p.add_argument("--bench-single-relay", action="store_true", default=False,
                       help="Host fixture for the single-relay load bench: every simulated learner uses relay 0 for its session, grants and trunk")
        p.add_argument("--wan-regions", default="", help="Host fixture (simulator only): put the trusted processes in four regions with a delay proxy on every link between sites; see ops/launch/fine3/wan_shim/plan.py (empty = no proxy, as always)")
        p.add_argument("--wan-proxy-cores", default="", help="Host-local: cores for the delay proxies of --wan-regions")
        p.add_argument("--wan-host-cores", default="", help="Host-local, with --wan-regions: four core sets separated by ';', one per modelled host; each trusted process is confined to the set of its host")
        p.add_argument("--wan-role-pins", action="store_true", default=False, help="With --wan-host-cores: every trusted process gets cpus of its own inside its host's set")
        p.add_argument("--join-ramp-s", type=float, default=None, help="Spread of first joins in seconds (default: the simulator's own rule)")

    _add_common(
        sub.add_parser("run", help="Run a custom fleet simulation scenario"),
        defaults={
            "learners": 32,
            "shape": "fine3_p2_e8_k2_d128_cpu",
            "mix": "spark:70,m5:30",
            "churn": 2.0,
            "duration": 180.0,
            "faults": "malformed:1,stale:1,straggler:2",
            "relays": 3,
            "homes": 3,
            "corpus_replicas": 1,
            "fragments": 24,
            "learners_per_proc": 64,
            "relay_workers": 128,
            "dyn_max_concurrency": 128,
            "syncer_threads": 4,
            "min_cohort": 2,
            "spark_step_s": 0.20,
            "m5_step_s": 0.45,
            "steps_per_round": 24,
            "density": 0.125,
        },
    )

    _add_common(
        sub.add_parser("smoke", help="Fast laptop smoke test: 32 learners with churn for 3 minutes + exactness check"),
        defaults={
            "learners": 32,
            "shape": "fine3_p2_e8_k2_d128_cpu",
            "mix": "spark:70,m5:30",
            "churn": 4.0,
            "duration": 180.0,
            "faults": "malformed:1,stale:1,straggler:2",
            "relays": 3,
            "homes": 3,
            "corpus_replicas": 0,
            "fragments": 24,
            "learners_per_proc": 32,
            "relay_workers": 64,
            "dyn_max_concurrency": 64,
            "syncer_threads": 2,
            "min_cohort": 2,
            "spark_step_s": 0.20,
            "m5_step_s": 0.40,
            "steps_per_round": 24,
            "density": 0.125,
        },
    )

    for _p in sub.choices.values():
        _add_profile(_p)
    args = parser.parse_args(argv)

    def _cores(spec: str) -> list[int]:
        out: list[int] = []
        for part in [x for x in spec.split(",") if x.strip()]:
            lo, _, hi = part.partition("-")
            out.extend(range(int(lo), int(hi or lo) + 1))
        return out

    scale_profile = None
    if args.profile is not None:
        if not args.proof_run:
            parser.error("--profile requires --proof-run (a sealed scale profile is for proof runs only)")
        if int(args.expected_learners) < 1:
            parser.error("--profile requires --expected-learners N")
        _raw = list(sys.argv[1:] if argv is None else argv)
        _fixed = ("--relays", "--homes", "--corpus-replicas", "--relay-workers", "--dyn-max-concurrency",
                  "--grant-shards", "--learner-tier", "--learner-session-lease-ms", "--learner-vouch-period-ms",
                  "--learner-max-per-relay", "--evl-open-admission-identity-fallback", "--grant-profile",
                  "--min-cohort")
        _given = [f for f in _fixed if any(a == f or a.startswith(f + "=") for a in _raw)]
        if _given:
            parser.error(f"--profile selects these from the sealed run object; remove {_given}")
        scale_profile = {"name": str(args.profile), "expected_learners": int(args.expected_learners),
                         "placement": str(args.placement)}
    elif args.proof_run or int(args.expected_learners):
        parser.error("--proof-run and --expected-learners are only valid with --profile")
    cpu_sets = {k: v for k, v in (("services", _cores(args.service_cores)), ("load", _cores(args.load_cores))) if v}
    if set(cpu_sets.get("services", [])) & set(cpu_sets.get("load", [])):
        parser.error("--service-cores and --load-cores must be disjoint")
    ts = time.strftime("%Y%m%d_%H%M%S")
    work_dir = args.work_dir or Path(f"/private/tmp/s57_sim/{args.cmd}_n{args.learners}_{ts}")
    replay_frags = (
        [int(x.strip()) for x in args.replay_fragments.split(",") if x.strip()]
        if args.replay_fragments.strip()
        else None
    )

    learner_tier_cfg = (
        {
            "v": 1,
            "enabled": True,
            "mode": "two_tier",
            "session_lease_ms": int(args.learner_session_lease_ms),
            "vouch_period_ms": int(args.learner_vouch_period_ms),
            "max_learners_per_relay": int(args.learner_max_per_relay),
            "allow_zero_learners": True,
        }
        if args.learner_tier
        else None
    )

    report = run_scenario(
        learners=args.learners,
        shape=args.shape,
        mix=args.mix,
        churn=args.churn,
        duration_s=args.duration,
        faults=args.faults,
        relays=args.relays,
        homes=args.homes,
        owners=args.owners,
        corpus_replicas=args.corpus_replicas,
        fragments=args.fragments,
        learners_per_proc=args.learners_per_proc,
        relay_workers=args.relay_workers,
        dyn_max_concurrency=args.dyn_max_concurrency,
        syncer_threads=args.syncer_threads,
        min_cohort=args.min_cohort,
        spark_step_s=args.spark_step_s,
        m5_step_s=args.m5_step_s,
        steps_per_round=args.steps_per_round,
        density=args.density,
        work_dir=work_dir,
        report_dir=args.report_dir,
        bundle_dir=args.bundle_dir,
        inventory_path=args.inventory,
        replay_fragments=replay_frags,
        seed=args.seed,
        learner_tier=learner_tier_cfg,
        blocks_per_member=args.blocks_per_member,
        expert_payload_bytes=args.expert_payload_bytes,
        router_skew_alpha=args.router_skew_alpha,
        evl_open_admission_identity_fallback=bool(args.evl_open_admission_identity_fallback),
        grant_profile=bool(args.grant_profile),
        relay_max_bytes=(int(args.relay_max_bytes) if int(args.relay_max_bytes) > 0 else None),
        grant_shards=int(args.grant_shards),
        scale_profile=scale_profile,
        native_kernels=[k for k in str(getattr(args, 'native_kernels', '') or '').split(',') if k.strip()],
        control_store_fixture={k: v for k, v in (("heartbeat_ms", int(getattr(args, "control_store_heartbeat_ms", 0) or 0)),
                                                  ("election_timeout_ms", int(getattr(args, "control_store_election_timeout_ms", 0) or 0)),
                                                  ("sealed_t_hb_max_ms", int(getattr(args, "sealed_t_hb_max_ms", 0) or 0)),
                                                  ("corpus_auth_workers", int(getattr(args, "corpus_auth_workers", 0) or 0)),
                                                  ("stack_dump_labels", str(getattr(args, "stack_dump_labels", "") or "")),
                                                  ("stack_sample_labels", str(getattr(args, "stack_sample_labels", "") or "")),
                                                  ("stop_hold_file", str(getattr(args, "stop_hold_file", "") or "")),
                                                  ("sealed_rpc_submit_deadline_ms", int(getattr(args, "sealed_rpc_submit_deadline_ms", 0) or 0)),
                                                  ("store_standby_peer_url", str(getattr(args, "store_standby_peer_url", "") or "")),
                                                  ("gomemlimit", str(getattr(args, "control_store_gomemlimit", "") or ""))) if v},
        cpu_sets=cpu_sets or None,
        wan=({"regions": str(args.wan_regions), "proxy_cores": str(args.wan_proxy_cores),
              "host_cores": str(args.wan_host_cores), "role_pins": bool(args.wan_role_pins)}
             if str(getattr(args, "wan_regions", "") or "").strip() else None),
        join_ramp_s=args.join_ramp_s,
        bench_single_relay=bool(args.bench_single_relay),
    )
    pc = report.get("pass_criteria") or {}
    ok = bool(pc.get("passed", False))
    if not ok:
        print(
            f"[sim] FAILED pass_criteria: failed_checks={pc.get('failed_checks')} "
            f"checks={json.dumps(pc.get('checks', {}), sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
