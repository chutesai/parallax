"""Packaged synthetic learner entrypoint (standalone rank OR packed multi-learner worker)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

from mesh.participant.backends.synthetic.learner import (
    ClusterEndpoints,
    LearnerBehavior,
    SyntheticLearnerPool,
)


def _run_packed_worker(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.worker_spec).read_text(encoding="utf-8"))
    ep_d = spec["endpoints"]
    endpoints = ClusterEndpoints(
        trust_dir=Path(ep_d["trust_dir"]),
        sidecar_ctl=str(ep_d["sidecar_ctl"]),
        admission_url=str(ep_d["admission_url"]),
        genesis_dir=Path(ep_d["genesis_dir"]),
        trunk_relays=tuple(ep_d["trunk_relays"]),
        home_pubkeys={str(k): bytes.fromhex(v) for k, v in (ep_d.get("home_pubkeys") or {}).items()},
        canon_urls=tuple(ep_d.get("canon_urls") or ()),
        admission_tls_sha256=bytes.fromhex(ep_d["admission_tls_sha256"]) if ep_d.get("admission_tls_sha256") else b"",
        canon_signed_manifest_path=Path(ep_d["canon_signed_manifest_path"]) if ep_d.get("canon_signed_manifest_path") else None,
        owner_composers=tuple(int(x) for x in (ep_d.get("owner_composers") or ())),
        package_digest=bytes.fromhex(ep_d["package_digest"]),
        run_epoch=int(ep_d.get("run_epoch", 0)),
        seed=int(ep_d.get("seed", 1337)),
        shared_worker_t0=time.monotonic(),
        swarm_seeds=tuple(str(x) for x in (ep_d.get("swarm_seeds") or ())),
        dist_bootstrap=tuple(str(x) for x in (ep_d.get("dist_bootstrap") or ())),
        dist_registrar=str(ep_d.get("dist_registrar") or ""),
        dist_serve_pid_dir=str(ep_d.get("dist_serve_pid_dir") or ""),
        bench_relay=str(ep_d.get("bench_relay") or ""),
        learner_relays_only=bool(ep_d.get("learner_relays_only", False)),
    )
    behaviors = [LearnerBehavior(**b) for b in spec["behaviors"]]
    stop_event = threading.Event()

    def _on_sig(_s, _f):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    learner_factory = None
    if spec.get("learner_class"):
        # A separate client process built from another learner class (the adversary library's):
        # "<module>:<class>", constructed with the spec's per-label "attacks" map.
        import functools
        import importlib

        mod_name, _, cls_name = str(spec["learner_class"]).partition(":")
        learner_factory = functools.partial(
            getattr(importlib.import_module(mod_name), cls_name), attacks=dict(spec.get("attacks") or {}),
        )
    pool = SyntheticLearnerPool(
        behaviors,
        endpoints,
        work_dir=Path(spec["work_dir"]),
        stop_event=stop_event,
        learner_factory=learner_factory,
    )
    pool.start()
    duration_s = float(spec.get("duration_s", 60.0))
    status_out = Path(spec["status_out"]) if spec.get("status_out") else None
    result_out = Path(spec["result_out"])

    end_at = time.monotonic() + duration_s
    last_snap = 0.0
    while not stop_event.is_set() and time.monotonic() < end_at:
        stop_event.wait(0.5)
        now = time.monotonic()
        if status_out is not None and (now - last_snap) >= 5.0:
            snap = {"ts": time.time(), "pid": os.getpid(), "learners": pool.snapshot_telemetry()}
            tmp = status_out.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap), encoding="utf-8")
            os.replace(tmp, status_out)
            last_snap = now

    telems = pool.stop(timeout_s=20.0)
    # Deduplicate signed receipts per (fragment_id, version) across learners in this worker
    dedup_receipts: dict[tuple[int, int], dict] = {}
    for t in telems:
        for rcpt in t.signed_receipts:
            key = (int(rcpt["fragment_id"]), int(rcpt["version"]))
            if key not in dedup_receipts:
                dedup_receipts[key] = rcpt
    out = {
        "pid": os.getpid(),
        "learners": [t.summary_dict() for t in telems],
        "grant_latencies_ms": [x for t in telems for x in t.grant_latencies_ms],
        "grant_traces": [tr for t in telems for tr in t.grant_traces],
        "submit_latencies_ms": [x for t in telems for x in t.submit_latencies_ms],
        "install_lags": [x for t in telems for x in t.install_lags],
        "submissions": [s for t in telems for s in t.submissions],
        "signed_receipts": list(dedup_receipts.values()),
        "install_journal": [j for t in telems for j in t.install_journal],
        "expert_payloads_b64": [
            __import__("base64").b64encode(p).decode("ascii")
            for t in telems
            for p in t.expert_payloads[:4]
        ],
    }
    tmp = result_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, result_out)
    return 0


def _run_supervisor_rank(args: argparse.Namespace) -> int:
    """Real node_supervisor RankClient entrypoint for single-node synthetic execution."""
    from mesh.node_supervisor.rank_bridge import RankClient
    from mesh.participant import ENV_HANDOFF_FD, RankChannel, read_rank_env

    client = RankClient.from_environment(os.environ)
    handoff = None
    if ENV_HANDOFF_FD in os.environ:
        handoff = RankChannel(int(os.environ[ENV_HANDOFF_FD]), read_rank_env(os.environ)).start()
    stop = threading.Event()

    def _on_sig(_s, _f):
        stop.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    step = 0
    started = time.monotonic_ns()
    try:
        while not stop.is_set() and not client.endpoint.cancel.is_set():
            step += 1
            time.sleep(max(0.01, float(args.step_time_s)))
            try:
                client.request(
                    "NativeReport",
                    dict(
                        steps=step,
                        tokens=step * 4096,
                        elapsed_ns=time.monotonic_ns() - started,
                        healthy=True,
                        phase="training",
                    ),
                )
            except Exception:
                pass
            if args.max_steps > 0 and step >= args.max_steps:
                break
        return 0
    finally:
        try:
            client.close()
        finally:
            if handoff is not None:
                handoff.stop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-spec", default=None, help="JSON spec for packed multi-learner worker process")
    parser.add_argument("--class-id", default="spark-gb10-128")
    parser.add_argument("--shape", default="fine3_p2_e8_k2_d128_cpu")
    parser.add_argument("--role", default="learner")
    parser.add_argument("--trunk-authority", default="legacy_home")
    parser.add_argument("--step-time-s", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=0)
    args, _extra = parser.parse_known_args(argv)
    if args.worker_spec:
        return _run_packed_worker(args)
    return _run_supervisor_rank(args)


if __name__ == "__main__":
    raise SystemExit(main())
