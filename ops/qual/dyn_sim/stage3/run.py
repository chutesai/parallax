"""T04 production CPU command. Missing prerequisites exit 3; no fixture fallback.

Historical calibration uses stage3.calibration and stage3.runners explicitly.
Gate alone schedules real class execution under campaign HEAVY; this cut only
records missing prerequisites and starts no production children.
"""
import argparse
from pathlib import Path

from ops.qual.dyn_drills.model import canonical_at
from .production import REQUIRED_ATS, run_production_suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--production', action='store_true', required=True)
    parser.add_argument('--cpu', action='store_true', required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--all', action='store_true')
    selection.add_argument('--at', help='one or comma separated exact AT33 suffixes/AT34')
    parser.add_argument('--negative-controls', action='store_true')
    parser.add_argument('--negative-control')
    parser.add_argument('--honest', action='store_true')
    parser.add_argument('--topology', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        ats = REQUIRED_ATS if args.all else tuple(canonical_at(at) for at in args.at.split(','))
        if args.honest and args.negative_controls:
            raise ValueError('--honest and --negative-controls are mutually exclusive')
        rows = run_production_suite(args.out, topology=args.topology, ats=ats,
            negative_controls=args.negative_controls, negative=args.negative_control,
            honest=args.honest, plan_only=args.plan_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(f"{row['at']} INCOMPLETE acceptance_pass=false executed=false legs={len(row['requested_legs'])}")
    print('T04 OPEN: real command sources/action execution and measured seals required')
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
