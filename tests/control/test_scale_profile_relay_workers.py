"""Profile names that seal relay worker processes differ from scale_1k_v2 in that one key only."""
import pytest

from mesh.control import scale_profile as SP


@pytest.mark.parametrize("name,n", [("scale_1k_v2_w2", 2), ("scale_1k_v2_w3", 3), ("scale_1k_v2_w4", 4)])
@pytest.mark.parametrize("learners", [85, 512, 1024, 2048])
def test_worker_profiles_are_v2_plus_the_worker_count(name, n, learners):
    base = SP.derive(SP.PROFILE_SCALE_1K_V2, learners)
    got = SP.derive(name, learners)
    assert {k: v for k, v in got.items() if k != "name"} == {k: v for k, v in base.items() if k != "name"}
    want = SP.selected_blocks(base)
    sel = SP.selected_blocks(got)
    assert sel["relay_tier_policy"].pop("worker_processes") == n
    assert sel == want


def test_v1_and_v2_seal_no_worker_processes():
    for name in (SP.PROFILE_SCALE_1K_V1, SP.PROFILE_SCALE_1K_V2):
        assert "worker_processes" not in SP.selected_blocks(SP.derive(name, 1024))["relay_tier_policy"]


def test_relay_bench_placement_is_the_smallest_cluster():
    blk = SP.derive(SP.PROFILE_SCALE_1K_V2, 340, SP.PLACEMENT_RELAY_BENCH)
    assert (blk["relays"], blk["trunk_homes"], blk["corpus_replicas"], blk["grant_shards"]) == (3, 3, 1, 4)
    assert SP.validate(blk) == blk
