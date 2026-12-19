"""How many blobs an expert seed holds is a sealed value of its own.

The transport seals at most 4,096 held blobs.  An expert seed holds a full
copy and up to a dozen deltas per expert: at launch shape with every slot
running (1,920 experts) about 25,000.  ``seed_hold_blobs`` in the sealed
``MESH_EVL_SWARM`` map sizes the seed's own store; absent, the seed holds
4,096 as before.
"""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.runtime import expert_delta_seed as EDS


def _seed(params: dict, wire: int):
    key = SigningKey.generate()
    sealed = EDS.seal_values(dict(params, wire=wire), [bytes(key.verify_key).hex()])
    policy = EDS.sealed_expert_swarm(sealed)
    return policy, EDS.ExpertDeltaSeed(policy, key, run_id="ab" * 16, numel=64)


def _fill(seed, count: int) -> list[str]:
    return [seed.add_blob(b"blob %08d" % i + bytes(40)) for i in range(count)]


@pytest.mark.parametrize("wire", [1, 2])
def test_without_the_sealed_value_a_seed_holds_4096_blobs_as_before(wire):
    policy, seed = _seed({}, wire)
    try:
        assert policy.seed_hold_blobs == 4096
        cids = _fill(seed, 4200)
        held = set(seed._store.cids())
        assert len(held) == 4096
        assert cids[0] not in held and cids[103] not in held and cids[104] in held and cids[-1] in held
    finally:
        seed.stop()


@pytest.mark.parametrize("wire", [1, 2])
def test_a_sealed_number_of_held_blobs_above_the_transports_limit_is_held(wire):
    policy, seed = _seed({"seed_hold_blobs": 6000}, wire)
    try:
        assert policy.seed_hold_blobs == 6000
        # what a learner's node holds is the transport's own sealed value, not the seed's
        assert policy.cfg.hold_blobs <= 4096
        cids = _fill(seed, 6100)
        held = set(seed._store.cids())
        assert len(held) == 6000
        assert cids[99] not in held and cids[100] in held and cids[-1] in held
    finally:
        seed.stop()


def test_the_sealed_number_is_checked():
    key = bytes(SigningKey.generate().verify_key).hex()
    for bad in (0, -1, (1 << 20) + 1, "many", True, 1.5):
        with pytest.raises(EDS.ExpertSwarmError):
            EDS.sealed_expert_swarm(EDS.seal_values({"seed_hold_blobs": bad}, [key]))
