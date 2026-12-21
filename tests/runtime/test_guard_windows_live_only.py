"""A fragment's checkpoint carries only the guard windows a successor home can still use.

The redundant-assignment validator keeps the first submission of every block window (grant id or
window key -> identity, a 512-float sketch) until a second identity submits the same key. Its whole
list (the newest 1,024, each sketch as decimal text: 7 KB) was written into the checkpoint
description of EVERY fragment: 2.0 MB a fragment on the first production run, 7.4 MB at the cap,
rewritten at every fragment checkpoint and copied to every relay.

A window key names its fragment, class and version. Its pair can only be an offer merged into that
same version, and all offers of a version are observed when it commits: once the fragment has
committed the version, the entry can never be compared. Sealed
``legacy_trunk_home.guard_windows_live_only`` (absent: as before): a fragment's checkpoint carries
only that fragment's windows, of the pending ones only those above its version, sketches as float32
bytes; the home forgets the passed ones.

The validator and the engine are the product's. The sizes are of the JSON text of the state, the
form the checkpoint description carries.
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pytest

from mesh.control import production_policy as PP
from mesh.control import trunk_authority as TA
from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards.math_validation import RedundantAssignmentValidator
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig
from ops.launch.fine3 import launch_common as LC

FRAGMENTS = 24


def _policy():
    return UpdateGuardsPolicy(math_validation_mode="redundant_assignment", redundant_assign_rate=0.05)


def _key(blocks: int, fragment: int, version: int, cls: str = "avg") -> str:
    return f"win:{hashlib.sha256(str(blocks).encode()).hexdigest()[:32]}:f{fragment}:{cls}:v{version}"


def _sketch(rng) -> np.ndarray:
    return rng.standard_normal(512).astype(np.float32)


def _home(versions: int, *, per_round: int = 2, seed: int = 3):
    """A home after `versions` committed versions of every fragment: `per_round` offers a round, none of
    them a duplicate (19 of 20 grants are not)."""
    rng = np.random.default_rng(seed)
    v = RedundantAssignmentValidator(_policy(), secret_seed=b"s" * 32)
    n = 0
    for version in range(1, versions + 1):
        for fragment in range(FRAGMENTS):
            for _ in range(per_round):
                n += 1
                assert v.observe_sketch_submission(grant_id=_key(n, fragment, version), identity=f"id{n % 7}",
                                                   sketch=_sketch(rng), round_id=version) is None
    return v


def _size(state) -> int:
    return len(json.dumps(state, sort_keys=True, separators=(",", ":")))


def test_default_every_fragment_checkpoint_carries_the_whole_list_as_text():
    v = _home(40)
    whole = v.to_state_dict()
    assert len(whole["pending"]) == 1024 and _size(whole) > 4_000_000
    assert isinstance(next(iter(whole["pending"].values()))[1], list)


def test_live_only_a_fragment_checkpoint_carries_what_a_successor_can_still_compare():
    v = _home(40)
    whole = _size(v.to_state_dict())
    per_fragment = [_size(v.to_state_dict(fragment_id=f, committed_version=40, live_only=True)) for f in range(FRAGMENTS)]
    assert max(per_fragment) < 2000, per_fragment               # no window of a committed version
    assert sum(per_fragment) * 100 < whole * FRAGMENTS          # all 24 against 24 copies of the list
    # a round whose offers were observed and whose version the fragment has not passed stays, once, as bytes
    live = v.to_state_dict(fragment_id=5, committed_version=39, live_only=True)
    assert len(live["pending"]) == 2 and all(k.endswith(":f5:avg:v40") for k in live["pending"])
    assert all(p[1].startswith("f32le:") and len(p[1]) < 2800 for p in live["pending"].values())
    assert v.to_state_dict(fragment_id=6, committed_version=39, live_only=True)["pending"].keys().isdisjoint(live["pending"])
    # the home forgets them too
    assert v.forget_committed_windows(5, 40) == 80 and v.forget_committed_windows(5, 40) == 0
    assert not any(":f5:" in k for k in v._pending)


def test_a_successor_compares_the_pair_of_a_window_its_checkpoint_carried():
    """The second submission of a live window reaches the successor: the verdict is the one the first
    home would have given, to the last bit of the sketch."""
    rng = np.random.default_rng(9)
    first, second = _sketch(rng), _sketch(rng)
    key = _key(77, 3, 12)
    results = []
    for live_only in (False, True):
        home = _home(11)
        assert home.observe_sketch_submission(grant_id=key, identity="a", sketch=first, round_id=12) is None
        state = json.loads(json.dumps(home.to_state_dict(fragment_id=3, committed_version=11, live_only=True)
                                      if live_only else home.to_state_dict()))
        successor = RedundantAssignmentValidator(_policy(), secret_seed=b"t" * 32)
        successor.load_state_dict(state, merge=True)
        assert np.array_equal(successor._pending[key][1], first)
        res = successor.observe_sketch_submission(grant_id=key, identity="b", sketch=second, round_id=12)
        results.append((res.agreed, res.cosine, res.rel_l2, res.reason, dict(successor.disagreements)))
        if not res.agreed:      # a disputed pair goes to the fragment's next checkpoint, both sketches exact
            again = RedundantAssignmentValidator(_policy(), secret_seed=b"u" * 32)
            again.load_state_dict(json.loads(json.dumps(successor.to_state_dict(fragment_id=3, committed_version=12, live_only=live_only))), merge=True)
            rec = again.pending_disputes()[0]
            assert np.array_equal(rec.sketch_a, first) and np.array_equal(rec.sketch_b, second)
            other = successor.to_state_dict(fragment_id=4, committed_version=12, live_only=True)
            assert key not in other["disputed"]
    assert results[0] == results[1] and results[0][0] is False


@pytest.mark.parametrize("seed", range(6))
def test_forgetting_the_passed_windows_changes_no_verdict(seed):
    """Random rounds in commit order, one offer in five duplicated inside its round: a validator that
    forgets a fragment's passed windows after every commit gives the same comparisons, counters and
    disputes as one that keeps everything (below the 4,096 it evicts at)."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    keep = RedundantAssignmentValidator(_policy(), secret_seed=b"k" * 32)
    lean = RedundantAssignmentValidator(_policy(), secret_seed=b"k" * 32)
    out_keep, out_lean, n = [], [], 0
    for version in range(1, 31):
        for fragment in range(4):
            offers = []
            for _ in range(rng.randint(1, 5)):
                n += 1
                sk = _sketch(nrng)
                offers.append((_key(n, fragment, version), f"id{rng.randint(0, 9)}", sk))
                if rng.random() < 0.2:
                    twin = sk if rng.random() < 0.5 else _sketch(nrng)
                    offers.append((_key(n, fragment, version), f"id{rng.randint(10, 19)}", twin))
            rng.shuffle(offers)
            for key, ident, sk in offers:
                for v, out in ((keep, out_keep), (lean, out_lean)):
                    res = v.observe_sketch_submission(grant_id=key, identity=ident, sketch=sk, round_id=version)
                    out.append(None if res is None else (res.grant_id, res.identity_a, res.identity_b, res.agreed, res.cosine, res.rel_l2))
            lean.forget_committed_windows(fragment, version)
    assert out_keep == out_lean and any(o is not None for o in out_keep)
    assert (keep.agreements, keep.disagreements) == (lean.agreements, lean.disagreements)
    assert [d.grant_id for d in keep.pending_disputes()] == [d.grant_id for d in lean.pending_disputes()]
    assert len(lean._pending) == 0 and len(keep._pending) > 100


def test_a_key_that_names_no_fragment_is_kept_as_before():
    v = RedundantAssignmentValidator(_policy(), secret_seed=b"s" * 32)
    v.observe_sketch_submission(grant_id="aa" * 16, identity="a", sketch=np.ones(8, dtype=np.float32))
    assert v.forget_committed_windows(0, 10 ** 9) == 0
    for f in (0, 7):
        assert "aa" * 16 in v.to_state_dict(fragment_id=f, committed_version=5, live_only=True)["pending"]


def test_the_engine_and_the_home_select_it_only_when_sealed():
    from mesh.guards.engine import TrunkUpdateGuard
    engine = TrunkUpdateGuard(_policy())
    rng = np.random.default_rng(1)
    for n in range(50):
        engine.math_val.observe_sketch_submission(grant_id=_key(n, n % 3, 1 + n % 5), identity="a", sketch=_sketch(rng))
    before = engine.export_state(fragment_id=1)
    assert len(before["math_val"]["pending"]) == 50                       # as before: everything, in every fragment
    live = engine.export_state(fragment_id=1, live_windows_at=3)
    assert set(live["math_val"]["pending"]) == {k for k in before["math_val"]["pending"] if ":f1:" in k and int(k.rsplit(":v", 1)[1]) > 3}
    assert len(engine.math_val._pending) < 50
    # the sealed key becomes the variable the home's loop reads; absent it says nothing
    run = {"trunk_authority": "legacy_home", "legacy_trunk_home": {"v": 1, "run_id": "r", "relays": ["127.0.0.1:1"]}}
    assert "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY" not in TA.sealed_scale_env(run)
    assert SyncerLoopConfig.from_env({}).guard_windows_live_only is False
    run["legacy_trunk_home"]["guard_windows_live_only"] = True
    TA.validate(run)
    env = TA.sealed_scale_env(run)
    assert env.get("MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY") == "1"
    assert SyncerLoopConfig.from_env(env).guard_windows_live_only is True
    # design ruling 2: ALLOWED (the lane had it PROOF-ONLY) and sealed true by the production template
    assert PP.classify_key("legacy_trunk_home.guard_windows_live_only").policy_class is PP.PolicyClass.ALLOWED
    tmpl = {"guard_windows_live_only": True}
    assert LC._apply_sealed_trunk_scale_policy({}, tmpl, explicit_trunk_homes=None, n_homes=3) == tmpl


def test_the_loop_option_is_no_pin_of_the_sealed_home_profiles():
    """Met on the kit (soak s1's first start): a home with the key sealed ended at its start, `successor
    configuration mismatch: MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY expected 0`. A loop option that is not listed
    as an opt-in becomes a pin of every sealed home profile (and a part of their fingerprints)."""
    from mesh.runtime.trunk_syncer import successor
    assert "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY" in successor._HOME_PIN_EXCLUSIONS
    assert "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY" not in successor.COMMON
    for profile in successor.PROFILES if hasattr(successor, "PROFILES") else ():
        assert "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY" not in successor.pins("home", profile=profile)
