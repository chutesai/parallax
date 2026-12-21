"""The home that commits a guarded round and a home that later adopts the fragment and replays the round's
record must hold the SAME running norm bound afterwards (label an internal lane).

The bound follows the per-round median of the accepted norms. A successor has only the record: it enters
each accepted row's `n_used`, the norm the merge used (for a clipped offer: the norm of the scaled values).
The committing home entered its own figure instead, the sent norm times the clip scale, which has other
last bits for a clipped offer. Whenever the median of a round is a clipped offer's norm the two homes held
different bounds from then on: each would clip the next cohort by a (slightly) different scale, two honest
homes disagreeing on what a signed record should say, and an independent checker cannot know which of the
two histories the home that wrote a record had. The committing home now learns the bound from its own
record, exactly as a successor does.

Under the profile public_v1 the difference cannot be seen: an offer is clipped above 3 times the bound and
the bound moves up by at most 1.15 times a round, so a clipped norm is never the value the round leaves in
the history. Both numbers are sealed parameters with wide ranges (clip multiple from 1, step ratio to 10);
with a clip multiple at or below the step ratio the two homes differ. The scene seals a clip multiple of
1.1: the real home and guards, five of eight learners sending an rda norm six times the honest one (clipped,
not refused), so the round's median IS a clipped norm and is what the history keeps.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards.engine import TrunkUpdateGuard

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).resolve().parents[1] / "sim" / "checker_scene.py")
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

NODES = tuple(range(1001, 1009))
LOUD = (1004, 1005, 1006, 1007, 1008)
ROUNDS = 4


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    sc = SC.Scene(tmp_path_factory.mktemp("scene"), NODES, owner=1001, run_id="check-norm-bound",
                  guard_overrides={"norm_clip_mult_ppm": 1_100_000})
    for r in range(1, ROUNDS + 1):
        for fid in sc.fids:
            for nid in NODES:
                sc.offer(fid, nid, r, 6.0 if (fid == 0 and nid in LOUD) else 1.0)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


def _history(guard, fid: int, cls: str) -> list[str]:
    hist = guard.norm_tracker._history.get(("trunk", fid, cls))
    return [float(x).hex() for x in (hist or ())]


def test_the_scene_makes_a_clipped_norm_the_median(scene):
    rec = scene.records[0][0]
    clipped = [c for c in rec.contributors if c.accepted and int(c.node_id) in LOUD
               and float(c.per_class["rda"]["g_norm"]) < 0.99 * float(scene.retained[c.offer_id]["lanes"]["rda"]["g_norm"])]
    assert len(clipped) == len(LOUD) and sum(1 for c in rec.contributors if c.accepted) == len(NODES)


def test_committing_home_and_replaying_successor_hold_the_same_bound(scene):
    successor = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(scene.sealed_guards))
    for fid in scene.fids:
        for rec in scene.records[fid]:
            successor.observe_replayed_record(fid, rec)
    for fid in scene.fids:
        for cls in ("avg", "rda"):
            assert _history(scene.guard, fid, cls) == _history(successor, fid, cls), f"fragment {fid} class {cls}"


@pytest.mark.parametrize("which", ["simulator", "kit"])
def test_the_checker_is_exact_on_the_scene(scene, which):
    rep, state = scene.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.expected, d.actual) for d in rep.divergences][:4]
    assert scene.state_differences(state) == []
