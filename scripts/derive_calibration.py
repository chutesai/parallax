#!/usr/bin/env python3
"""Derive the update_guards calibration of a launch shape from the recorded offers of a real learner.

Inputs: records.json (scripts/extract_run_records.py) and the shape's template (its sealed learning-rate schedule).
Output: the derivation file. Every value is a rule applied to a measured number; both are written to the file.

    derive_calibration.py <records.json> <shape> <out.json> [<product record.json>]
        [--commit <sha>] [--reviewed-by <text>] [--scope provisional|reviewed]
    derive_calibration.py --product-from <derivation.json> <product record.json>
        [--reviewed-by <text>] [--scope provisional|reviewed]
    derive_calibration.py --kit <records.json> <shape> <out.json> <product record.json> "<run label>"
        [--commit <sha>] [--reviewed-by <text>] [--scope provisional|reviewed]
        (a one-machine document run on the CPU kit, records by scripts/extract_kit_run_records.py)

The PRODUCT record is what a production launch is held to (ops/launch/fine3/guard_calibration/<shape>.json,
read by mesh/control/production_policy.py and by prodshape_ctl.py template): the derivation plus `sign_off`.
By default the script writes `reviewed_by: "awaiting the coordinator"`; the coordinator's review replaces
that line (RUN_PRODUCTION_SHAPE.md, "How a calibration record is made").
"""
from __future__ import annotations

import json
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SENT_OVER_G_AVG = 0.633        # median over the 137 accepted offers whose clip scale the homes recorded
# The homes screen the rda lane on the norm the merge used (`n_used` of the committed record), not on the
# signed g_norm: 0.740 of it at the launch shape (median of the 67 accepted unclipped rda lanes of
# a hardware run, 0.718 to 0.754; an unpublished measurement).
SCREENED_OVER_G_RDA = 0.740
# The reviewed production ranges of the per-model keys (mesh/control/production_policy.py).
RANGE_TOP = {"norm_prior_avg_ppm": 10_000_000, "norm_prior_rda_ppm": 20_000_000}


def _sort_nested(obj):
    if isinstance(obj, dict):
        return {k: _sort_nested(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_sort_nested(v) for v in obj]
    return obj


def product_record(
    doc: dict,
    *,
    scope: str = "provisional",
    derived_by: str = "an internal lane",
    reviewed_by: str = "awaiting the coordinator",
) -> dict:
    """The derivation plus who derived it and who reviewed it (the launch policy refuses a record without
    either, without its shape, its four keys, its source run or its number of offers)."""
    rec = dict(doc)
    rec["scope"] = str(scope)
    rec["sign_off"] = {"derived_by": str(derived_by), "reviewed_by": str(reviewed_by)}
    return rec


def format_product_json(rec: dict) -> str:
    """Serialize a product record deterministically, placing ``scope`` immediately after ``shape``
    (matching the committed calibration records' canonical layout) and sorting all other keys."""
    keys = sorted(k for k in rec if k != "scope")
    ordered: dict = {}
    placed_scope = False
    for k in keys:
        ordered[k] = _sort_nested(rec[k])
        if k == "shape" and "scope" in rec:
            ordered["scope"] = _sort_nested(rec["scope"])
            placed_scope = True
    if "scope" in rec and not placed_scope:
        ordered["scope"] = _sort_nested(rec["scope"])
    return json.dumps(ordered, indent=1, sort_keys=False) + "\n"


def write_product(
    doc: dict,
    path: Path,
    *,
    scope: str = "provisional",
    reviewed_by: str = "awaiting the coordinator",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = product_record(doc, scope=scope, reviewed_by=reviewed_by)
    path.write_text(format_product_json(rec), encoding="utf-8")
    print(f"PRODUCT_RECORD_WRITTEN {path} shape={doc['shape']} sign_off={reviewed_by}")


def _resolve_commit(commit_override: str | None) -> str:
    if commit_override is not None:
        return str(commit_override)
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return ""


def _parse_optional_flags(argv: list[str]) -> tuple[list[str], dict[str, str | None]]:
    pos: list[str] = []
    opts: dict[str, str | None] = {
        "commit": None,
        "reviewed_by": "awaiting the coordinator",
        "scope": "provisional",
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--commit" and i + 1 < len(argv):
            opts["commit"] = argv[i + 1]
            i += 2
        elif a == "--reviewed-by" and i + 1 < len(argv):
            opts["reviewed_by"] = argv[i + 1]
            i += 2
        elif a == "--scope" and i + 1 < len(argv):
            opts["scope"] = argv[i + 1]
            i += 2
        else:
            pos.append(a)
            i += 1
    return pos, opts


def derive_kit(
    records: Path,
    shape: str,
    out: Path,
    product: Path | None,
    run_label: str,
    *,
    commit_override: str | None = None,
    reviewed_by: str = "awaiting the coordinator",
    scope: str = "provisional",
) -> int:
    """A shape measured on the one-machine document run (extract_kit_run_records.py): the relays' committed
    records carry, for every accepted lane, the norm the homes screened it with (`n_used`), so nothing is
    scaled or estimated. Rules in the file."""
    d = json.loads(records.read_text())
    tmpl = json.loads((REPO / "ops/launch/fine3/templates" / f"{shape}.json").read_text())
    sched = tmpl.get("production_lr_schedule") or tmpl["native_lr_schedule"]
    top_lr = max([float(x) for x in sched["rung_lrs"]] + [float(x) for x in sched["group_peak_lrs"].values()])
    h = int(tmpl["legacy_trunk_home"]["n_fragments"])
    offers = {o["offer_id"]: o for o in d["offers"]}
    nodes = sorted({o["node_id"] for o in d["offers"]},
                   key=lambda n: -max(int(o["nominal_sequence"] or 0) for o in d["offers"] if o["node_id"] == n))
    names = sorted(d["learners"], key=lambda k: -len(d["learners"][k]))
    assert len(nodes) == len(names), "learner logs and offer senders do not pair up"
    lr_of = {n: {int(s["step"]): float(s["lr"]) for s in d["learners"][k]} for n, k in zip(nodes, names)}
    rows = {"avg": [], "rda": []}
    for r in d["accepted_rows"]:
        o = offers.get(r["offer_id"])
        if r["disposition"] != "accepted" or r["cls"] not in rows or o is None or not r["n_used"]:
            continue
        lane = {l["cls"]: l for l in o["lanes"]}[r["cls"]]
        rows[r["cls"]].append({"n_used": float(r["n_used"]), "g_norm": float(lane["g_norm"]), "e_norm": float(lane["e_norm"]),
                               "version": int(r["version"]), "step": int(o["nominal_sequence"]), "node_id": o["node_id"],
                               "lr": lr_of[o["node_id"]].get(int(o["nominal_sequence"])), "clip_scale": r["clip_scale"]})
    # a fragment's SECOND offer carries a learner's whole window (the first offers of a run carry 1 to 23 steps)
    full = {c: [r for r in v if r["version"] >= 2] for c, v in rows.items()}
    assert all(len(v) >= 1 for v in full.values()), "no offer that carries a whole window"

    def q(vals):
        return {"n": len(vals), "min": min(vals), "median": st.median(vals), "max": max(vals)}

    prior = {c: int(round(st.median(r["n_used"] for r in full[c]) * 1e6)) for c in full}
    keys = {
        "physical_inner_lr_ppm": int(round(top_lr * 1e6)),
        "physical_window_steps": h,
        "norm_prior_avg_ppm": prior["avg"],
        "norm_prior_rda_ppm": prior["rda"],
    }
    largest_g = max(r["g_norm"] for v in rows.values() for r in v)
    commit = _resolve_commit(commit_override)
    doc = {
        "v": 1,
        "shape": shape,
        "update_guards": keys,
        "source": {
            "run": run_label,
            "records": str(records.relative_to(REPO)) if records.is_absolute() else str(records),
            "learners": len(nodes),
            "learner_steps": {k: len(d["learners"][k]) for k in names},
            "offers_in_the_records": len(d["offers"]),
            "offers_signed_with_bound_scalars": sum(1 for o in d["offers"] if o["signed"]),
            "offers_recorded": len({r["offer_id"] for r in d["accepted_rows"] if r["disposition"] == "accepted"}),
            "offers_used_whole_window": len(full["avg"]),
            "offers_used_whole_window_at_the_top_lr": sum(1 for r in full["avg"] if r["lr"] == top_lr),
            "lr_recorded": sorted({float(s["lr"]) for v in d["learners"].values() for s in v}),
            "home_guard_refusal_lines": len(d["home_refusal_lines"]),
            "derived_at_commit": commit,
        },
        "measured": {
            "schedule_top_lr": top_lr,
            "screened_norm_whole_window": {c: q([r["n_used"] for r in full[c]]) for c in full},
            "screened_norm_whole_window_by_lr": {c: {str(l): q([r["n_used"] for r in full[c] if r["lr"] == l])
                                                     for l in sorted({r["lr"] for r in full[c]})} for c in full},
            "screened_norm_first_offers": {c: q([r["n_used"] for r in rows[c] if r["version"] < 2]) for c in rows},
            "screened_over_signed_g_norm": {c: q([r["n_used"] / r["g_norm"] for r in rows[c]]) for c in rows},
            "rda_e_over_g": q([r["e_norm"] / r["g_norm"] for r in rows["rda"]]),
            "largest_signed_g_norm": largest_g,
            "clip_scales_recorded": sorted({str(r["clip_scale"]) for v in rows.values() for r in v}),
            "steps_claimed_by_offers": sorted({int(o["c_steps"]) for o in d["offers"]}),
        },
        "rules": {
            "physical_inner_lr_ppm": "the highest learning rate of the shape's sealed schedule (rung_lrs and group_peak_lrs). The run itself sealed 50000 (the one-machine profile's value); a template may seal the record's value or more.",
            "physical_window_steps": "the learner's fragment period H (= the number of fragments).",
            "norm_prior_avg_ppm": "the median of the norm the homes screened (n_used of the committed records) over the accepted avg lanes of offers that carry a whole window (a fragment's second offer). NOT scaled by the learning rate: all of them were trained wholly or mostly at the schedule's top (the rate halved at the run's second rung during the last windows and the norms did not follow it; both groups are in `measured`).",
            "norm_prior_rda_ppm": "the same for the rda lanes.",
        },
        "margins": {
            c: {"prior": prior[c] / 1e6, "clip_bound": 3 * prior[c] / 1e6, "reject_bound": 10 * prior[c] / 1e6,
                "largest_recorded": max(r["n_used"] for r in rows[c]),
                "reject_bound_over_largest": 10 * prior[c] / 1e6 / max(r["n_used"] for r in rows[c]),
                "share_of_recorded_above_the_clip_bound": sum(1 for r in rows[c] if r["n_used"] > 3 * prior[c] / 1e6) / len(rows[c])}
            for c in rows
        } | {"physical": {"bound_per_sqrt_value": 5 * h * top_lr, "largest_signed_g_norm": largest_g,
                          "a_class_refuses_it_below_this_many_values": (largest_g / (5 * h * top_lr)) ** 2}},
        "limits": [
            "The learners are the kit's native learner host on the CPU of one Mac (two learner processes of one machine, real training of the small shape on the document's fixture corpus), not volunteers' hardware: one machine class, one numeric backend.",
            f"Short: {len(full['avg'])} offers that carry a whole window, from {len(nodes)} learners over {max(len(v) for v in d['learners'].values())} and {min(len(v) for v in d['learners'].values())} steps; the first offers of the run (1 to 23 steps of work) are {len(rows['avg']) - len(full['avg'])} more and are far below the prior.",
            "A proof run of the production shape (the document's one-machine profile), not a production-mode run: finalize --production exports the model on the hardware.",
            "No run at this shape has been sealed with these values: the run sealed the profile's own priors (0.25, 1.8) and a physical rate of 50000 ppm; the homes refused nothing and clipped nothing, and with one or two offers a round the norm history stayed empty.",
            "The physical bound at the record's rate was not exercised; its margin is computed (in `margins`), the number of values of a class is not read here.",
            "The router and expert priors are not calibrated.",
        ],
    }
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    if product is not None:
        write_product(doc, product, scope=scope, reviewed_by=reviewed_by)
    print(json.dumps({"update_guards": keys, "margins": doc["margins"], "source": doc["source"]}, sort_keys=True))
    return 0


def main() -> int:
    pos, opts = _parse_optional_flags(sys.argv[1:])
    reviewed_by = str(opts["reviewed_by"] or "awaiting the coordinator")
    scope = str(opts["scope"] or "provisional")
    if len(pos) >= 6 and pos[0] == "--kit":
        return derive_kit(
            Path(pos[1]), pos[2], Path(pos[3]), Path(pos[4]), pos[5],
            commit_override=opts["commit"], reviewed_by=reviewed_by, scope=scope,
        )
    if len(pos) == 3 and pos[0] == "--product-from":
        write_product(json.loads(Path(pos[1]).read_text()), Path(pos[2]), scope=scope, reviewed_by=reviewed_by)
        return 0
    records, shape, out = Path(pos[0]), pos[1], Path(pos[2])
    d = json.loads(records.read_text())
    tmpl = json.loads((REPO / "ops/launch/fine3/templates" / f"{shape}.json").read_text())
    sched = tmpl["production_lr_schedule"]
    top_lr = max([float(x) for x in sched["rung_lrs"]] + [float(x) for x in sched["group_peak_lrs"].values()])
    lr = {int(s["step"]): float(s["lr"]) for s in d["learner_steps"] if s["lr"]}
    rows, by_frag = [], defaultdict(list)
    for o in d["offers"]:
        lanes = {l["cls"]: l for l in o["lanes"]}
        step = int(o["nominal_sequence"] or 0)
        if "avg" not in lanes or step not in lr:
            continue
        rows.append({"step": step, "lr": lr[step], "c_steps": int(o["c_steps"]),
                     "avg_sent": SENT_OVER_G_AVG * float(lanes["avg"]["g_norm"]), "rda_g": SCREENED_OVER_G_RDA * float(lanes["rda"]["g_norm"]),
                     "rda_signed": float(lanes["rda"]["g_norm"]),
                     "rda_e": float(lanes["rda"]["e_norm"])})
        by_frag[int(o["fragment_id"])].append(step)
    settled = [r for r in rows if r["step"] >= 100]

    def q(vals, p):
        s = sorted(vals)
        return s[min(len(s) - 1, int(p * len(s)))]

    per_lr = {c: [r[c] / r["lr"] for r in settled] for c in ("avg_sent", "rda_g")}
    at_top = {c: {"median": st.median(v) * top_lr, "p99": q(v, 0.99) * top_lr, "max": max(v) * top_lr} for c, v in per_lr.items()}
    gaps = [b - a for steps in by_frag.values() for a, b in zip(sorted(steps), sorted(steps)[1:]) if b > a]
    claimed = sorted({r["c_steps"] for r in rows})
    h = int(tmpl.get("legacy_trunk_home", {}).get("n_fragments", 24))
    prior_avg = min(int(round(at_top["avg_sent"]["median"] * 1e6)), RANGE_TOP["norm_prior_avg_ppm"])
    prior_rda = min(int(round(at_top["rda_g"]["median"] * 1e6)), RANGE_TOP["norm_prior_rda_ppm"])
    keys = {
        "physical_inner_lr_ppm": int(round(top_lr * 1e6)),
        "physical_window_steps": h,
        "norm_prior_avg_ppm": prior_avg,
        "norm_prior_rda_ppm": prior_rda,
    }
    commit = _resolve_commit(opts["commit"])
    doc = {
        "v": 1,
        "shape": shape,
        "update_guards": keys,
        "source": {
            "run": "a hardware run (two DGX Sparks, one learner, production mode, 2026-12-18T18:59Z to 2026-12-19T02:38Z)",
            "records": str(records.relative_to(REPO)) if records.is_absolute() else str(records),
            "offers_in_the_records": len(d["offers"]),
            "offers_recorded": len(rows), "offers_used_steps_100_and_later": len(settled),
            "lr_recorded": [min(lr.values()), max(lr.values())],
            "derived_at_commit": commit,
        },
        "measured": {
            "schedule_top_lr": top_lr,
            "norm_over_lr": {c: {"p5": q(v, 0.05), "median": st.median(v), "p99": q(v, 0.99), "max": max(v)} for c, v in per_lr.items()},
            "norm_at_the_schedule_top_lr": at_top,
            "steps_between_consecutive_offers_of_a_fragment": {"median": st.median(gaps), "p10": q(gaps, 0.10), "p90": q(gaps, 0.90)},
            "steps_claimed_by_offers": claimed,
            "rda_e_over_g_steps_100_and_later": {"median": st.median(r["rda_e"] / r["rda_signed"] for r in settled),
                                                 "max": max(r["rda_e"] / r["rda_signed"] for r in settled)},
            "rda_e_norm_max_recorded": max(r["rda_e"] for r in rows),
        },
        "rules": {
            "physical_inner_lr_ppm": "the highest learning rate of the shape's sealed schedule (rung_lrs and group_peak_lrs). The run sealed 300 against a schedule whose first rung is 600.",
            "physical_window_steps": "the learner's fragment period H (= the number of fragments): the median distance between two offers of one fragment is in `measured`, the steps an offer claims are those of one grant.",
            "norm_prior_avg_ppm": "the smaller of (the median sent norm of the recorded offers scaled to the schedule's top learning rate) and (the top of the reviewed production range, 10.0). Margin: reject bound 10 x prior against the largest recorded norm at the top learning rate; clip bound 3 x prior.",
            "norm_prior_rda_ppm": "the median screened rda norm (0.740 x the signed g_norm) of the recorded offers scaled to the schedule's top learning rate (inside the reviewed range). Margin as for avg.",
        },
        "margins": {
            "avg": {"prior": prior_avg / 1e6, "clip_bound": 3 * prior_avg / 1e6, "reject_bound": 10 * prior_avg / 1e6,
                    "largest_recorded_at_top_lr": at_top["avg_sent"]["max"],
                    "reject_bound_over_largest": 10 * prior_avg / 1e6 / at_top["avg_sent"]["max"],
                    "share_of_recorded_above_the_clip_bound_at_top_lr": sum(1 for v in per_lr["avg_sent"] if v * top_lr > 3 * prior_avg / 1e6) / len(per_lr["avg_sent"])},
            "rda": {"prior": prior_rda / 1e6, "clip_bound": 3 * prior_rda / 1e6, "reject_bound": 10 * prior_rda / 1e6,
                    "largest_recorded_at_top_lr": at_top["rda_g"]["max"],
                    "reject_bound_over_largest": 10 * prior_rda / 1e6 / at_top["rda_g"]["max"],
                    "share_of_recorded_above_the_clip_bound_at_top_lr": sum(1 for v in per_lr["rda_g"] if v * top_lr > 3 * prior_rda / 1e6) / len(per_lr["rda_g"])},
        },
        "limits": [
            "One learner, one machine class, 527 steps, learning rate up to 1.3e-4: the values at the schedule's top learning rate are the recorded norms scaled by the ratio of learning rates (the records show norm / lr constant from step 100 on).",
            "The spread between different machines is not measured.",
            "The router class is not recalibrated: its 16 rounds were all accepted and its displacement norm is not in the offer header.",
            "The expert prior is not measured: the run folded no expert evidence.",
        ],
    }
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    if len(pos) > 3:
        write_product(doc, Path(pos[3]), scope=scope, reviewed_by=reviewed_by)
    print(json.dumps({"update_guards": keys, "margins": doc["margins"], "measured_gap": doc["measured"]["steps_between_consecutive_offers_of_a_fragment"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
