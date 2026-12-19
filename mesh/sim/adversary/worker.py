"""Standalone OS worker process entrypoint for hostile adversary classes.

Invoked by the hostile ladder driver as a separate OS process:
    python -m mesh.sim.adversary.worker --spec /path/to/adv_spec.json
"""
from __future__ import annotations

import argparse
import json
import signal
import threading
from pathlib import Path
from typing import Any

from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis
from mesh.participant.backends.synthetic.learner import ClusterEndpoints
from mesh.sim.adversary.actors import (
    ChurnAdversary,
    DataPoisoningAdversary,
    ProtocolAbuseAdversary,
    ResourceAbuseAdversary,
    SybilAdversary,
)


def run_adversary_spec(spec: dict[str, Any]) -> dict[str, Any]:
    ep_doc = spec["endpoints"]
    genesis_dir = Path(ep_doc["genesis_dir"])
    layouts, genesis_digests, _ = load_layouts_from_genesis(genesis_dir)
    endpoints = ClusterEndpoints(
        trust_dir=Path(ep_doc["trust_dir"]),
        sidecar_ctl=str(ep_doc["sidecar_ctl"]),
        admission_url=str(ep_doc["admission_url"]),
        genesis_dir=genesis_dir,
        trunk_relays=tuple(ep_doc["trunk_relays"]),
        home_pubkeys={str(k): bytes.fromhex(v) for k, v in (ep_doc.get("home_pubkeys") or {}).items()},
        canon_urls=tuple(ep_doc.get("canon_urls") or ()),
        package_digest=bytes.fromhex(ep_doc["package_digest"]),
        run_epoch=int(ep_doc.get("run_epoch", 0)),
        seed=int(ep_doc.get("seed", 1337)),
        shared_layouts=layouts,
        shared_genesis_digests=genesis_digests,
    )

    stop_event = threading.Event()

    def _on_sig(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    attack_class = str(spec["attack_class"])
    work_dir = Path(spec["work_dir"])
    duration_s = float(spec.get("duration_s", 600.0))
    honest_n = int(spec.get("honest_learners", 128))
    seed = int(spec.get("seed", 9100))

    if attack_class == "churn":
        actor = ChurnAdversary(
            endpoints,
            work_dir,
            stop_event,
            honest_fleet_size=honest_n,
            duration_s=duration_s,
            seed=seed,
        )
    elif attack_class == "resource_abuse":
        actor = ResourceAbuseAdversary(
            endpoints,
            work_dir,
            stop_event,
            discovery_ports=spec.get("discovery_ports") or (),
            duration_s=duration_s,
            seed=seed,
        )
    elif attack_class == "protocol_abuse":
        actor = ProtocolAbuseAdversary(
            endpoints,
            work_dir,
            stop_event,
            etcd_endpoints=spec.get("etcd_endpoints") or (),
            home_status_urls=spec.get("home_status_urls") or (),
            duration_s=duration_s,
            seed=seed,
        )
    elif attack_class == "data_poisoning":
        actor = DataPoisoningAdversary(
            endpoints,
            work_dir,
            stop_event,
            honest_fleet_size=honest_n,
            collusion_fraction=float(spec.get("collusion_fraction", 0.20)),
            duration_s=duration_s,
            seed=seed,
        )
    elif attack_class == "sybil":
        actor = SybilAdversary(
            endpoints,
            work_dir,
            stop_event,
            target_identities=int(spec.get("sybil_identities", 2048)),
            cohort_sybils=int(spec.get("sybil_cohort", 16)),
            duration_s=duration_s,
            seed=seed,
        )
    else:
        raise ValueError(f"unknown attack_class {attack_class!r}")

    timer = threading.Timer(duration_s, stop_event.set)
    timer.daemon = True
    timer.start()
    try:
        res = actor.run()
    finally:
        timer.cancel()
        stop_event.set()

    out_doc = {
        "summary": res,
        "submissions": list(actor.telemetry.submissions),
    }
    if spec.get("result_out"):
        out_path = Path(spec["result_out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    return out_doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one hostile adversary worker process")
    ap.add_argument("--spec", required=True, help="Path to adversary spec JSON")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    run_adversary_spec(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
