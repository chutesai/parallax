#!/usr/bin/env python
"""Calibrate the held-out loss probe from honest-only runs in calibration mode.

Input: result files of `scripts/prove_audit_sim.py` run with `loss_probe_enabled` sealed and
`loss_probe_expected_gain_ppm` absent (calibration mode), honest learners only. Each probed round
gives the gain of the round and of every contributor alone.

Output: the three sealed numbers and the false-alarm rate they give on rounds NOT used to choose
them (rounds are split by fragment parity: even fragments calibrate, odd fragments validate).

    python scripts/calibrate_loss_probe.py --out an unpublished measurement run1.json [run2.json ...]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = min(len(xs) - 1, max(0, int(math.ceil(p * len(xs))) - 1))
    return xs[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-false-alarm", type=float, default=0.01)
    ap.add_argument("--cls", default="rda", help="class lane the probe covers")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()

    events = []
    sources = []
    for path in args.runs:
        doc = json.loads(Path(path).read_text())
        evs = ((doc.get("layer3") or {}).get("events")) or []
        sources.append({"file": str(path), "commit": doc.get("commit"), "name": doc.get("name"), "probed_rounds": len(evs),
                        "honest_learners": (doc.get("honest") or {}).get("learners"), "adversaries": len(doc.get("adversaries") or [])})
        events.extend(e for e in evs if str(e.get("cls")) == args.cls)
    cal = [e for e in events if int(e["fragment_id"]) % 2 == 0]
    val = [e for e in events if int(e["fragment_id"]) % 2 == 1]
    if len(cal) < 50 or len(val) < 50:
        raise SystemExit(f"too few probed rounds to calibrate: {len(cal)} and {len(val)}")
    gains = [float(e["gain"]) for e in cal]
    mu = statistics.fmean(gains)
    short_cal = [1.0 - g / mu for g in gains]
    # The round threshold: above the 99.9th percentile of honest shortfall, with a margin of a quarter.
    theta = max(0.02, 1.25 * _pct(short_cal, 0.999))
    singles = [float(g) for e in cal for g in (e.get("singles") or {}).values()]
    # A single contributor is blamed when two evaluations both fall below mu * (1 - b): put that
    # below the lowest honest single evaluation seen, with the same margin.
    lowest_single = min(singles)
    blame = min(0.95, max(0.3, 1.25 * (1.0 - lowest_single / mu)))
    short_val = [1.0 - float(e["gain"]) / mu for e in val]
    false_alarms = sum(1 for s in short_val if s > theta)
    out = {
        "sources": sources,
        "class_lane": args.cls,
        "rounds": {"calibration": len(cal), "validation": len(val)},
        "honest_round_gain": {"mean": mu, "stdev": statistics.pstdev(gains), "min": min(gains), "max": max(gains)},
        "honest_round_shortfall_percentiles": {"p50": _pct(short_cal, 0.5), "p99": _pct(short_cal, 0.99), "p99_9": _pct(short_cal, 0.999), "max": max(short_cal)},
        "honest_single_contributor_gain": {"n": len(singles), "mean": statistics.fmean(singles), "stdev": statistics.pstdev(singles), "min": lowest_single},
        "contributors_per_round": {"mean": statistics.fmean([int(e["contributors"]) for e in cal]), "min": min(int(e["contributors"]) for e in cal)},
        "sealed": {
            "loss_probe_enabled": True,
            "loss_probe_expected_gain_ppm": int(round(mu * 1e6)),
            "loss_probe_max_regression_ppm": int(round(theta * 1e6)),
            "loss_probe_blame_shortfall_ppm": int(round(blame * 1e6)),
        },
        "validation": {"rounds": len(val), "false_alarms": false_alarms, "false_alarm_rate": false_alarms / len(val),
                       "target": args.target_false_alarm, "meets_target": (false_alarms / len(val)) < args.target_false_alarm,
                       "max_shortfall": max(short_val)},
        "note": "Synthetic held-out objective (see mesh/guards/loss_probe_service.py): these numbers calibrate the simulator's probe, not a real model's.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps({k: out[k] for k in ("sealed", "validation", "honest_round_gain")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
