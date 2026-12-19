"""ONE sync response for all the experts a learner needs (sealed ``sync_batch`` in ``MESH_EVL_SWARM``).

Lambda's relay answered a learner's sync with a page of up to 512 experts.  The blob path that
replaced it (versions as content-addressed blobs from seeds) asked once for an index and then
once per piece of every blob of every expert.  Under the sealed key a learner that only dials out
sends its version vector once and takes one signed response that carries the blobs themselves.
Real frames of eight experts from a real slot worker, a real seed on a local port.
"""
from __future__ import annotations

import dataclasses
import time

import pytest
import torch
from nacl.signing import SigningKey

from mesh.runtime import expert_delta_seed as EDS
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import encode_federated_expert_state
from tests.runtime.test_expert_delta_seed import RUN_ID, SLOT, SLOTS, _learner, _policy, _worker


def _full_copy(w, layer: int, expert: int) -> bytes:
    st = w._state(layer, expert)
    v = int(st.base_version)
    enc = encode_federated_expert_state(
        st.codes, st.codes, st.alphas, st.carry, kind="keyframe", base_version=-1, new_version=v,
        scale_version=int(st.scale_version), contribution_sequences=torch.full((1,), -1, dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(layer, expert), kind="keyframe",
        codec="federated-relora-state-v2", base_version=-1, new_version=v, update_id=f"test-{v}",
        source_step=0, activation_step=0, base_checksum="", new_checksum=enc.state_checksum, payload=enc.payload,
    ).to_bytes()


def _fold_once(w, layer: int, expert: int, version: int) -> bytes:
    st = w._state(layer, expert)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    for n in range(3):
        common = torch.Generator().manual_seed(100 + version + 7 * expert + 1000 * layer)
        own = torch.Generator().manual_seed(n * 31 + version + expert)
        vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
        art = encode_federated_head_evidence(
            vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(layer, expert), composer_id=20_000 + n,
            base_version=version, base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
            assignment_count=100, total_assignment_count=100, codec=w.policy.evidence_codec,
            semantics=w.policy.evidence_semantics, adapter_scaling="rslora",
        ).artifact
        assert "admitted" in str(EOH._ControllerView(w).receive_evidence(20_000 + n, art)).lower()
    dl, bumped = time.monotonic() + 20.0, time.monotonic()
    while time.monotonic() < dl and int(w._state(layer, expert, checksum=False).base_version) < version + 1:
        w._drive()
        if time.monotonic() - bumped >= 0.3:
            w.step += 1
            bumped = time.monotonic()
        time.sleep(0.005)
    assert int(w._state(layer, expert).base_version) == version + 1
    frame = w._replay_artifacts[f"moe{layer}.expert{expert}"]
    assert int(frame.manifest.new_version) == version + 1 and str(frame.manifest.kind) != "keyframe"
    return frame.to_bytes()


@pytest.fixture()
def many(tmp_path, monkeypatch):
    """Eight experts of one slot: a full copy of each at version 0; three folds of the first four."""
    w = _worker(tmp_path, monkeypatch)
    try:
        out = {"shape": dict(w.shape), "keys": [], "frames": {}, "codes": {}, "final": {}}
        owned = [(layer, e) for layer in range(w.shape["layers"]) for e in range(w.shape["experts"]) if e % SLOTS == SLOT]
        assert len(owned) == 8
        for i, (layer, e) in enumerate(owned):
            wk = f"moe{layer}.expert{e}"
            out["keys"].append(wk)
            out["frames"][wk] = [_full_copy(w, layer, e)]
            out["codes"][wk] = {0: w._state(layer, e).codes.clone()}
            if i < 4:
                for v in (0, 1, 2):
                    out["frames"][wk].append(_fold_once(w, layer, e, v))
                    out["codes"][wk][v + 1] = w._state(layer, e).codes.clone()
            st = w._state(layer, e)
            out["final"][wk] = (int(st.base_version), str(st.checksum))
        return out
    finally:
        w.controller.close()
        w.journal.close()


def _seed(policy, key, shape, many, upto: int | None = None):
    seed = EDS.ExpertDeltaSeed(policy, key, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    addr = seed.start()
    for wk in many["keys"]:
        for frame in many["frames"][wk][:upto]:
            assert seed.add_frame(frame) is not None
    return seed, addr


def test_one_round_trip_installs_every_expert_where_the_blob_path_asks_once_per_piece(many):
    key = SigningKey.generate()
    shape = many["shape"]
    batched = _policy([key], wire=2, learner_serves=0, sync_batch=1)
    plain = _policy([key], wire=2, learner_serves=0)
    assert batched.sync_batch == 1 and plain.sync_batch == 0
    seed, addr = _seed(batched, key, shape, many)
    seed2, addr2 = _seed(plain, key, shape, many)
    a = _learner(batched, [addr], shape, node_id=1_000_021)
    b = _learner(plain, [addr2], shape, node_id=1_000_022)
    try:
        frames_total = sum(len(v) for v in many["frames"].values())               # 8 full copies and 12 deltas
        assert frames_total == 20
        assert a.pull(many["keys"]) == frames_total
        assert b.pull(many["keys"]) == frames_total
        for kel in (a, b):
            for wk in many["keys"]:
                assert kel.versions[wk] == many["final"][wk]
                assert torch.equal(kel.codes[wk], many["codes"][wk][many["final"][wk][0]])
            assert kel.stub.calls == 0 and kel.peer.stats["bytes_from_peers"] == 0
        # ONE request on the learner's one connection, against an index question and a request per piece
        assert a.peer.link.counters["requests"] == 1 and a.stats["peer_sync_round_trips"] == 1
        assert b.peer.link.counters["requests"] >= 1 + frames_total
        assert seed.totals["sync_batches"] == 1 and seed.totals["sync_batch_experts"] == 8
        assert seed.totals["sync_batch_blobs"] == frames_total and seed.totals["chunks_to_seed_only_learners"] == 0
        # the same blobs: the same bytes of versions either way
        assert a.peer.stats["bytes_from_seeds"] == b.peer.stats["bytes_from_seeds"] > 0
        assert a.peer.stats["blobs"] == b.peer.stats["blobs"] == frames_total
        # nothing new: the next question is answered with an empty response
        assert a.pull(many["keys"]) == 0 and a.peer.link.counters["requests"] == 2
        assert a.peer.link.counters["connections"] == 1
    finally:
        for kel in (a, b):
            kel.peer.stop()
        seed.stop()
        seed2.stop()


def test_a_learner_three_versions_behind_is_taken_forward_in_one_response(many):
    """The seed holds no consolidated jump patch (it holds frames, not decoded experts): the path
    of a learner that is three versions behind is the owner's three exact deltas, in ONE response."""
    key = SigningKey.generate()
    shape = many["shape"]
    policy = _policy([key], wire=2, learner_serves=0, sync_batch=1)
    seed, addr = _seed(policy, key, shape, many, upto=1)                           # version 0 of everything
    kel = _learner(policy, [addr], shape, node_id=1_000_023)
    try:
        assert kel.pull(many["keys"]) == 8
        for wk in many["keys"]:
            for frame in many["frames"][wk][1:]:
                seed.add_frame(frame)
        before = kel.peer.link.counters["requests"]
        assert kel.pull(many["keys"]) == 12                                        # 4 experts x 3 deltas
        assert kel.peer.link.counters["requests"] == before + 1
        for wk in many["keys"]:
            assert kel.versions[wk] == many["final"][wk]
            assert torch.equal(kel.codes[wk], many["codes"][wk][many["final"][wk][0]])
        assert kel.stub.calls == 0
    finally:
        kel.peer.stop()
        seed.stop()


def test_a_wrong_blob_inside_a_response_costs_its_own_expert_only(many):
    key = SigningKey.generate()
    shape = many["shape"]
    policy = _policy([key], wire=2, learner_serves=0, sync_batch=1)
    seed, addr = _seed(policy, key, shape, many)
    kel = _learner(policy, [addr], shape, node_id=1_000_024)
    try:
        victim = many["keys"][1]
        entry = seed._index[victim]["chain"][0]
        held = seed._store.get(entry["cid"])
        first = bytes(held.chunks[0])
        held.chunks[0] = bytes([first[0] ^ 1]) + first[1:]                         # the store gives one wrong byte
        got = kel.pull(many["keys"])
        assert victim not in kel.versions                                          # nothing of that expert, not even its full copy
        assert got == 20 - 4
        for wk in many["keys"]:
            if wk != victim:
                assert kel.versions[wk] == many["final"][wk]
        assert kel.peer.stats["blobs_failed"] == 1
        assert kel.stub.calls == 1 and kel.stats["peer_keys_taken_from_the_relay_instead"] == 1
    finally:
        kel.peer.stop()
        seed.stop()


def test_a_response_is_bounded_in_experts_and_bytes_and_the_rest_comes_with_the_next_question(many):
    key = SigningKey.generate()
    shape = many["shape"]
    policy = _policy([key], wire=2, learner_serves=0, sync_batch=1, sync_batch_experts=3)
    seed, addr = _seed(policy, key, shape, many)
    kel = _learner(policy, [addr], shape, node_id=1_000_025)
    try:
        assert kel.pull(many["keys"]) == 20
        assert kel.stats["peer_sync_round_trips"] == 3 and seed.totals["sync_batches"] == 3      # 3 + 3 + 2 experts
        assert seed.totals["sync_batch_experts_left_for_the_next"] == 5 + 2
        for wk in many["keys"]:
            assert kel.versions[wk] == many["final"][wk]
    finally:
        kel.peer.stop()
        seed.stop()
    # bytes: an expert's path is never split, and the first expert of a response is always taken
    policy = _policy([key], wire=2, learner_serves=0, sync_batch=1)
    seed, addr = _seed(policy, key, shape, many)
    try:
        one_path = sum(int(e["n"]) for e in [seed._index[many["keys"][0]]["key"]] + seed._index[many["keys"][0]]["chain"])
        seed.sync_max_bytes = one_path + 1
        payload, counts = seed.sync_answer({wk: -1 for wk in many["keys"]})
        assert counts["experts"] == 1 and counts["later"] == 7 and counts["bytes"] == one_path
        seed.sync_max_bytes = 1
        payload, counts = seed.sync_answer({wk: -1 for wk in many["keys"]})
        assert counts["experts"] == 1 and counts["later"] == 7
        frames, later, bad = EDS.verify_sync_answer(payload, policy.cfg.seed_keys, run_id=RUN_ID,
                                                    numel=2 * shape["inter"] * shape["d_in"])
        assert list(frames) == [many["keys"][0]] and len(later) == 7 and bad == []
        # a response signed by a key that is not sealed is refused whole
        other = SigningKey.generate()
        with pytest.raises(EDS.ExpertSwarmError):
            EDS.verify_sync_answer(payload, [bytes(other.verify_key)], run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
        with pytest.raises(EDS.ExpertSwarmError):
            EDS.verify_sync_answer(payload, policy.cfg.seed_keys, run_id="00" * 16, numel=2 * shape["inter"] * shape["d_in"])
    finally:
        seed.stop()


def test_without_the_sealed_key_nothing_changes_and_the_value_is_checked(many):
    key = SigningKey.generate()
    shape = many["shape"]
    plain = _policy([key], wire=2, learner_serves=0)
    assert (plain.sync_batch, plain.sync_batch_experts, plain.sync_batch_mib) == (0, 512, 32)
    seed, addr = _seed(plain, key, shape, many)
    kel = _learner(plain, [addr], shape, node_id=1_000_026)
    try:
        assert not kel.peer.sync_batch
        got = kel.peer.link.call({"op": "expert_sync", "have": {many["keys"][0]: -1}, "from": 1_000_026})
        assert got is not None and got[0].get("ok") is False and got[0].get("why") == "not sealed"
        assert kel.pull(many["keys"]) == 20 and seed.totals["sync_batches"] == 0
    finally:
        kel.peer.stop()
        seed.stop()
    with pytest.raises(EDS.ExpertSwarmError):
        _policy([key], wire=2, sync_batch=1)                                       # a learner that serves peers
    for bad in ({"sync_batch": 2}, {"sync_batch_experts": 0}, {"sync_batch_experts": 513}, {"sync_batch_mib": 49}):
        with pytest.raises(EDS.ExpertSwarmError):
            _policy([key], wire=2, learner_serves=0, **bad)
    # under sealed mirrors the blobs are fetched one by one, mirror first: a response made for one
    # learner's version vector is not something a mirror can hold under a content id
    batched = _policy([key], wire=2, learner_serves=0, sync_batch=1)
    with_mirror = EDS.ExpertDeltaClient(batched, ["127.0.0.1:9"], run_id=RUN_ID, node_id=1_000_027, numel=64,
                                        mirrors=["http://127.0.0.1:9"])
    without = EDS.ExpertDeltaClient(batched, ["127.0.0.1:9"], run_id=RUN_ID, node_id=1_000_028, numel=64)
    try:
        assert without.sync_batch and not with_mirror.sync_batch
    finally:
        with_mirror.stop()
        without.stop()
    assert dataclasses.replace(plain, sync_batch=1).sync_batch == 1
