"""Expert versions as blobs from peers (mesh/runtime/expert_delta_seed.py).

The frames are real: full copies and the one-step deltas the kit's fold publishes, made by a real
slot worker.  The seed and the learners' nodes are the transport's own classes on local TCP ports.
The learner is the simulator's kit learner; it never talks to a relay here unless the test says so.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pytest
import torch
from nacl.signing import SigningKey

from mesh.runtime import expert_delta_seed as EDS
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import encode_federated_expert_state
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config
from mesh.sim.kit_expert_learner import KitExpertLearner

SLOTS, SLOT, WIRE_EXPERT = 2, 1, 5
WK = f"moe0.expert{WIRE_EXPERT}"
RUN_ID = "cf" * 16


def _worker(tmp_path: Path, monkeypatch) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "3"
    ro = {"run_id": RUN_ID, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=1, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def _full_copy(w: EOH.SlotWorker) -> bytes:
    st = w._state(0, WIRE_EXPERT)
    v = int(st.base_version)
    enc = encode_federated_expert_state(
        st.codes, st.codes, st.alphas, st.carry, kind="keyframe", base_version=-1, new_version=v,
        scale_version=int(st.scale_version), contribution_sequences=torch.full((1,), -1, dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), kind="keyframe",
        codec="federated-relora-state-v2", base_version=-1, new_version=v, update_id=f"test-{v}",
        source_step=0, activation_step=0, base_checksum="", new_checksum=enc.state_checksum, payload=enc.payload,
    ).to_bytes()


def _fold_once(w: EOH.SlotWorker, version: int) -> bytes:
    """Three learners' rows on ``version``; returns the frame the fold publishes (the kit's one-step delta)."""
    st = w._state(0, WIRE_EXPERT)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    for n in range(3):
        common = torch.Generator().manual_seed(100 + version)
        own = torch.Generator().manual_seed(n * 31 + version)
        vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
        art = encode_federated_head_evidence(
            vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=20_000 + n,
            base_version=version, base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
            assignment_count=100, total_assignment_count=100, codec=w.policy.evidence_codec,
            semantics=w.policy.evidence_semantics, adapter_scaling="rslora",
        ).artifact
        assert "admitted" in str(EOH._ControllerView(w).receive_evidence(20_000 + n, art)).lower()
    dl = time.monotonic() + 20.0
    bumped = time.monotonic()
    while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) < version + 1:
        w._drive()
        if time.monotonic() - bumped >= 0.3:
            w.step += 1
            bumped = time.monotonic()
        time.sleep(0.005)
    assert int(w._state(0, WIRE_EXPERT).base_version) == version + 1
    frame = w._replay_artifacts[WK]
    assert int(frame.manifest.new_version) == version + 1 and str(frame.manifest.kind) != "keyframe"
    return frame.to_bytes()


@pytest.fixture()
def frames(tmp_path, monkeypatch):
    """A full copy at version 0, the deltas to 1, 2 and 3, a full copy at 3, and the owner's codes at each."""
    w = _worker(tmp_path, monkeypatch)
    try:
        out = {"full0": _full_copy(w), "codes": {0: w._state(0, WIRE_EXPERT).codes.clone()}, "checksum": {}}
        for v in (0, 1, 2):
            out[f"d{v + 1}"] = _fold_once(w, v)
            st = w._state(0, WIRE_EXPERT)
            out["codes"][v + 1] = st.codes.clone()
            out["checksum"][v + 1] = st.checksum
        out["full3"] = _full_copy(w)
        out["shape"] = dict(w.shape)
        return out
    finally:
        w.controller.close()
        w.journal.close()


def _policy(keys: list[SigningKey], **over) -> EDS.ExpertSwarmPolicy:
    doc = {"v": 1, "chunk_bytes": 4096, "seed_copies": 1,
           "peer_deadline_ms": 3000, "chunk_timeout_ms": 1000, "hold_blobs": 16, "zstd_level": 3}
    doc.update(over)
    sealed = EDS.seal_values(doc, [bytes(k.verify_key).hex() for k in keys])
    assert all(len(v) <= 256 for v in sealed.values())
    pol = EDS.sealed_expert_swarm(sealed)
    assert pol is not None and list(pol.cfg.seed_keys) == [bytes(k.verify_key) for k in keys]
    return pol


class _NoRelay:
    """A relay stub that must not be called."""

    def __init__(self):
        self.calls = 0

    def SyncExperts(self, *_a, **_k):
        self.calls += 1
        return iter(())


def _learner(policy, seeds, shape, *, node_id: int, stub=None) -> KitExpertLearner:
    kel = KitExpertLearner(
        stub=stub or _NoRelay(), run_id=RUN_ID, composer_id=node_id, seed=bytes(SigningKey.generate()),
        participant_id=f"p{node_id}", incarnation=1, proof_fn=lambda: b"", policy=None,
        layers=shape["layers"], experts=shape["experts"], d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"],
        slots=SLOTS,
    )
    kel.peer = EDS.ExpertDeltaClient(policy, seeds, run_id=RUN_ID, node_id=node_id, numel=2 * shape["inter"] * shape["d_in"])
    return kel


def test_the_path_is_deltas_onto_what_is_held_or_a_full_copy_and_the_deltas_after_it():
    e = lambda b, v: {"b": b, "v": v, "cs": f"c{v}", "cid": f"x{b}-{v}", "n": 1, "raw": 1, "z": 0}  # noqa: E731
    index = {"key": e(-1, 4), "chain": [e(2, 3), e(3, 4), e(4, 5), e(5, 6)]}
    assert [(x["b"], x["v"]) for x in EDS.choose_path(index, 3)] == [(3, 4), (4, 5), (5, 6)]
    assert [(x["b"], x["v"]) for x in EDS.choose_path(index, 5)] == [(5, 6)]
    assert EDS.choose_path(index, 6) == []
    # nothing held, or too far behind for the deltas kept: the full copy, then the deltas after it
    assert [(x["b"], x["v"]) for x in EDS.choose_path(index, -1)] == [(-1, 4), (4, 5), (5, 6)]
    assert [(x["b"], x["v"]) for x in EDS.choose_path(index, 0)] == [(-1, 4), (4, 5), (5, 6)]
    # a jump delta is taken when it starts at the held version and reaches further
    jump = {"key": None, "chain": [e(1, 2), e(1, 5), e(2, 3)]}
    assert [(x["b"], x["v"]) for x in EDS.choose_path(jump, 1)] == [(1, 5)]
    assert EDS.choose_path(None, 3) == [] and EDS.choose_path({"key": None, "chain": []}, -1) == []


@pytest.mark.parametrize("wire", [1, 2])
def test_a_learner_installs_the_owners_versions_from_a_seed_and_the_next_learner_from_its_peer(frames, wire):
    """Wire 1 is the transport's first design (a connection per request); wire 2 its persistent
    connections, on which this module's question to the seed travels too."""
    key = SigningKey.generate()
    policy = _policy([key], wire=wire)
    shape = frames["shape"]
    seed = EDS.ExpertDeltaSeed(policy, key, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    addr = seed.start()
    a = _learner(policy, [addr], shape, node_id=1_000_001)
    b = _learner(policy, [addr], shape, node_id=1_000_002)
    try:
        for name in ("full0", "d1", "d2"):
            assert seed.add_frame(frames[name]) is not None
        assert seed.add_frame(frames["d2"]) is None            # held already
        assert a.pull([WK]) == 3
        assert a.versions[WK] == (2, frames["checksum"][2])
        assert torch.equal(a.codes[WK], frames["codes"][2])
        assert a.stub.calls == 0
        # The seed gives each chunk once before the deadline: the second learner takes what the first holds.
        assert b.pull([WK]) == 3
        assert b.versions[WK] == (2, frames["checksum"][2]) and torch.equal(b.codes[WK], frames["codes"][2])
        if wire == 1:
            assert b.peer.stats["bytes_from_peers"] > 0
        assert b.stub.calls == 0
        # One more fold: one small delta, onto exactly what they hold.
        seed.add_frame(frames["d3"])
        assert a.pull([WK]) == 1 and a.versions[WK] == (3, frames["checksum"][3])
        assert torch.equal(a.codes[WK], frames["codes"][3])
        # A learner that comes later than the deltas the seed still offers takes the full copy.
        seed.add_frame(frames["full3"])
        c = _learner(policy, [addr], shape, node_id=1_000_003)
        try:
            assert c.pull([WK]) == 1 and torch.equal(c.codes[WK], frames["codes"][3])
        finally:
            c.peer.stop()
        assert seed.totals["frames"] == 5 and seed.totals["stored_bytes"] <= seed.totals["raw_bytes"]
    finally:
        a.peer.stop()
        b.peer.stop()
        seed.stop()


def test_an_answer_not_signed_by_a_sealed_seed_key_is_refused_and_the_learner_asks_its_relay(frames):
    sealed, other = SigningKey.generate(), SigningKey.generate()
    shape = frames["shape"]
    # The process answering is NOT a sealed seed: it signs with another key.
    rogue = EDS.ExpertDeltaSeed(_policy([other]), other, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    addr = rogue.start()
    kel = _learner(_policy([sealed]), [addr], shape, node_id=1_000_004)
    try:
        rogue.add_frame(frames["full0"])
        assert kel.peer.ask({WK: -1}) is None
        assert kel.pull([WK]) == 0
        assert kel.stub.calls == 1 and WK not in kel.versions
        assert kel.stats["peer_pulls_without_an_answer"] == 1
    finally:
        kel.peer.stop()
        rogue.stop()


def test_a_blob_that_is_not_the_frame_the_answer_names_is_never_installed(frames):
    key = SigningKey.generate()
    policy = _policy([key])
    shape = frames["shape"]
    seed = EDS.ExpertDeltaSeed(policy, key, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    addr = seed.start()
    kel = _learner(policy, [addr], shape, node_id=1_000_005)
    try:
        seed.add_frame(frames["full0"])
        assert kel.pull([WK]) == 1
        # The delta from 1 to 2 offered as if it were the delta from 0 to 1: the learner holds 0,
        # the frame says it applies onto 1.  Nothing is installed; the expert goes to the relay call.
        entry = seed.add_frame(frames["d2"])
        with seed._index_lock:
            entry["b"], entry["v"] = 0, 1
        assert kel.pull([WK]) == 0
        assert kel.versions[WK][0] == 0 and torch.equal(kel.codes[WK], frames["codes"][0])
        assert kel.stub.calls == 1 and kel.stats["peer_keys_taken_from_the_relay_instead"] == 1
    finally:
        kel.peer.stop()
        seed.stop()


def test_the_sealed_value_is_checked(frames):
    assert EDS.sealed_expert_swarm({}) is None and EDS.sealed_expert_swarm(None) is None
    key = bytes(SigningKey.generate().verify_key).hex()
    with pytest.raises(EDS.ExpertSwarmError):
        EDS.sealed_expert_swarm({EDS.SEALED_SWARM: "not json"})
    with pytest.raises(EDS.ExpertSwarmError):
        EDS.sealed_expert_swarm(EDS.seal_values({"zstd_level": 99}, [key]))
    with pytest.raises(EDS.ExpertSwarmError):
        EDS.sealed_expert_swarm(EDS.seal_values({}, []))                      # no seed key
    with pytest.raises(EDS.ExpertSwarmError):
        EDS.sealed_expert_swarm({EDS.SEALED_SWARM_SEED_KEYS + "0": key})      # keys without the transport
    # seven seeds: three values of at most 256 characters, in order
    seven = [bytes(SigningKey.generate().verify_key).hex() for _ in range(7)]
    sealed = EDS.seal_values({}, seven)
    assert len(sealed) == 4 and all(len(v) <= 256 for v in sealed.values())
    pol = EDS.sealed_expert_swarm(sealed)
    assert [k.hex() for k in pol.cfg.seed_keys] == seven
    assert pol.zstd_level == 3 and pol.keyframe_every == 8


def test_without_the_sealed_transport_a_learner_pulls_from_its_relay_as_before(frames):
    shape = frames["shape"]
    kel = KitExpertLearner(
        stub=_NoRelay(), run_id=RUN_ID, composer_id=1_000_006, seed=bytes(SigningKey.generate()),
        participant_id="p6", incarnation=1, proof_fn=lambda: b"", policy=None,
        layers=shape["layers"], experts=shape["experts"], d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"],
        slots=SLOTS,
    )
    assert kel.peer is None
    assert kel.pull([WK]) == 0 and kel.stub.calls == 1
