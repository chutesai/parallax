"""T03 Stage 2 command adapters: 1 FAIL, 2 config/historical, 3 INCOMPLETE.

    python -m ops.qual.dyn_sim.stage2.run --at all --out .artifacts/r7_r1/fixtures

--production --cpu --topology PATH --trainers N selects command adapters.
Historical fixtures and --real-local never produce acceptance PASS. Required
all means AT-32a,b,c,d,f. AT-32e is EXCLUDED. No remote execution is provided.
"""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

from ops.qual.dyn_drills.support import write_json
from .production import REQUIRED_ATS, registry_mapping as registry_mapping, run_production_suite

ATS = REQUIRED_ATS


def load_stage2_drill(at):
    # [DECISION] Dispatch new rows here; M's sealed ATS registry stays owned by M.
    if at not in ATS:
        raise ValueError(f"unsupported Stage 2 AT: {at}")
    return import_module(f"ops.qual.dyn_drills.at{at[3:]}").DRILL


def fixture_observations(at):
    if at not in ATS:
        raise ValueError(f"unsupported Stage 2 AT: {at}")
    result = import_module(f"ops.qual.dyn_drills.at{at[3:]}").scenario()
    result.update(acceptance_pass=False, evidence_class="historical-fixture")
    return result


def run_fixture_suite(out, ats=ATS):
    from .evidence import prepare_bundle, write_bundle, write_index
    from .fleet2 import plan_fleet2, gate_worker_layout
    if not ats or any(at not in ATS for at in ats):
        raise ValueError("valid Stage 2 AT ids required")
    out = prepare_bundle(out)
    write_json(out / "gate-plan.json", dict(fleet=plan_fleet2().to_dict(), workers=gate_worker_layout()))
    rows = []
    for at in dict.fromkeys(ats):
        try:
            result = fixture_observations(at)
        except Exception as exc:
            # [DECISION] A failed scenario still leaves a reviewable failure
            # bundle, and does not suppress evidence from the other runners.
            result = dict(source="FIXTURE", fixture=load_stage2_drill(at).packages[0],
                          scenario=at, checks={"scenario_completed": False},
                          sources={load_stage2_drill(at).packages[0]: "FIXTURE"},
                          error=f"{type(exc).__name__}: {exc}")
        rows.append(write_bundle(out / at, at, result))
    write_index(out, rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--at", default="all", help="all or comma separated AT-32a,b,c,d,f; AT-32e EXCLUDED")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--production", action="store_true", help="production command adapters; missing mounts exit 3")
    mode.add_argument("--real-local", action="store_true", help="historical S transport; owns HEAVY; never AT-32 PASS")
    parser.add_argument("--cpu", action="store_true", help="CPU execution profile; never a production class")
    parser.add_argument("--topology", type=Path)
    parser.add_argument("--trainers", type=int)
    parser.add_argument("--negative-control")
    parser.add_argument("--plan-only", action="store_true", help="readiness only; nonzero incomplete")
    args = parser.parse_args(argv)
    try:
        ats = ATS if args.at == "all" else tuple(args.at.split(","))
        if "AT-32e" in ats:
            print("AT-32e EXCLUDED by owner; no required skip/pass")
            return 2
        if not args.production and (args.cpu or args.topology or args.negative_control or args.plan_only):
            raise ValueError("--cpu/--topology/--negative-control/--plan-only require --production")
        if args.production:
            if not args.cpu or args.topology is None:
                raise ValueError("--production requires --cpu --topology PATH")
            rows = run_production_suite(args.out, ats=ats, topology=args.topology,
                trainers=12 if args.trainers is None else args.trainers,
                negative=args.negative_control, plan_only=args.plan_only)
            for row in rows:
                print(f"{row['at']} INCOMPLETE acceptance_pass=false executed=false")
                for blocker in row["blockers"]:
                    print(f"  {blocker['id']} -> {blocker['owner']}: {blocker['detail']}")
            return 3
        elif args.real_local:
            if args.at not in ("all", "AT-32a"):
                raise ValueError("--real-local implements the AT-32a-adjacent scenario only")
            from tests.dyn.r0.heavy import heavy_run
            from .evidence import prepare_bundle, write_bundle, write_index
            from .fleet2 import plan_fleet2
            from .switching import run_real_switching
            plan = plan_fleet2(500 if args.trainers is None else args.trainers, local=True)
            root = prepare_bundle(args.out)
            with heavy_run("R7 round1 real-local", root / "lock.json", runtime_s=600):
                result = run_real_switching(plan, root / "sim", duration=180,
                                            relay_restart_after=90, relay_down_s=8)
            rows = [write_bundle(root / "AT-32a", "AT-32a", result)]
            write_index(root, rows)
        else:
            rows = run_fixture_suite(args.out, ats)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(f"{row['at']} {row['verdict']} source={row['source']} {row['evidence']}")
    return 1 if any(r["verdict"] == "FAIL" for r in rows) else (2 if any(r["verdict"] != "PASS" for r in rows) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
