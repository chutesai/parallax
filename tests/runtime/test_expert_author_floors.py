"""A host that lost an owner slot writes nothing for it any more (review F3.1).

One owner slot holds many experts (expert id modulo the sealed number of slots). A learner checks who
wrote a version of expert state against the validator-signed owner host maps it has verified, and keeps
the older maps (a version written before a slot moved is signed by the holder of that time). Its floor
against a deposed holder was one number PER EXPERT, in memory: the old holder of a slot, with a relay or
a proof-only seed that carries its bytes, could still write

  * any SIBLING expert of the slot for which the learner had not yet installed a version of the new holder;
  * ANY expert of the slot after the learner restarted (the floors were gone).

Now the learner refuses a statement at a term below the highest of: the expert's floor, the SLOT's floor,
and the slot's term in the newest validator-signed map it has verified; the slot floors are kept on the
learner's volume when it has one, so a relay that shows a restarted learner only the old map changes
nothing.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

from nacl.signing import SigningKey

from mesh.runtime import active_assignment as AA, expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey, ExpertStateManifest
from mesh.runtime.backbone import evl_writer_statements as EWS
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.wire import cbor

RUN = "s" * 32
VALS = {f"v{i}": hashlib.sha256(f"fx-sec5-val-{i}".encode()).digest() for i in range(3)}
A_SEED, B_SEED = hashlib.sha256(b"host-A").digest(), hashlib.sha256(b"host-B").digest()
A_PUB, B_PUB = bytes(SigningKey(A_SEED).verify_key), bytes(SigningKey(B_SEED).verify_key)


def _signed_map(seq: int, holders: list[bytes], terms: list[int]) -> bytes:
    m = OH.OwnerHostMap(run_id=RUN, seq=seq, issued_at_ms=1700000000000 + seq * 1000, holders=tuple(holders), terms=tuple(terms))
    payload = m.payload()
    msg = OH.DOMAIN_OWNER_HOST_MAP + cbor.encode(payload)
    sigs = [{"validator_id": vid, "sig": bytes(SigningKey(seed).sign(msg).signature)} for vid, seed in sorted(VALS.items())]
    return cbor.encode({"payload": payload, "signatures": sigs})


MAP1 = _signed_map(1, [A_PUB, B_PUB], [1, 1])          # host A holds slot 0 at term 1
MAP2 = _signed_map(2, [B_PUB, B_PUB], [2, 1])          # the validators move slot 0 to host B at term 2


def _run_object() -> dict:
    return {
        "run_id": RUN,
        "open_admission": {"v": 1, "enabled": True, "quorum_threshold": 2,
                           "validators": [{"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key)} for vid, seed in sorted(VALS.items())]},
        "legacy_trunk_home": {"expert_lane_config": {"v": 1, "profile": "scale_1k_v2", "env": {
            "MESH_EVL_OWNER_HOSTING": "trusted_hosts", "MESH_EVL_OWNER_HOST_SLOTS": "2", "MESH_EVL_POLL_AUTH": "1",
            "MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD": "1"}}},
    }


def _frame(expert: int, version: int, tag: bytes) -> bytes:
    key = ExpertStateKey(layer_index=0, expert_id=expert)
    payload = b"weights-" + tag
    sha = hashlib.sha256(payload).hexdigest()
    man = ExpertStateManifest(
        run_id=RUN, membership_epoch=0, key=key, kind="keyframe", codec="ternary_v1", base_version=0, new_version=version,
        update_id=f"u-{expert}-{version}", source_step=1, activation_step=1, base_checksum="", new_checksum=sha,
        payload_bytes=len(payload), payload_sha256=sha, writer_term=0, lineage_epoch=0)
    return ExpertStateArtifact(manifest=man, payload=payload).to_bytes()


def _learner(floor_path=None):
    """The learner's expert client as a process holds it at start: no map, no floor (and its volume's file)."""
    received, counts = [], {}
    mesh = BackboneExpertMesh.__new__(BackboneExpertMesh)
    mesh.conn = SimpleNamespace(run_id=RUN, composer_id=100, node_id=100, membership_epoch=0, metrics={},
                                record=lambda k, v=1.0: counts.__setitem__(k, counts.get(k, 0) + 1), record_wire=lambda *a: None)
    mesh.sealed_run_object = mesh.run_object = _run_object()
    mesh._shm_dir = None
    mesh._ack_frozen_at = None
    mesh._controller = SimpleNamespace(receive_state=lambda art: (received.append(art), True)[1], state_receiver=None)
    mesh._intake_closed = lambda: False
    mesh._artifact_identity_ok = lambda manifest: (
        str(manifest.run_id) == RUN
        and int(manifest.writer_term) >= AA.writer_term_for_expert(manifest.key.expert_id, 8, layer_index=manifest.key.layer_index))
    mesh._maybe_send_epoch_nack = lambda m: None
    mesh._defer_evidence_ack = False
    if floor_path is not None:
        mesh.author_floor_path = floor_path
    return mesh, received, counts


def _deliver(mesh, frame: bytes, *, seed: bytes, term: int) -> bool:
    """What a relay (or a seed) hands the learner: the writer's statement, then the frame."""
    man = ExpertStateArtifact.from_bytes(frame).manifest
    st = OH.sign_version_head(host_seed=seed, run_id=RUN, slot=0, term=term, manifest=man)
    mesh._evl_take_special_item(SimpleNamespace(kind=EWS.KIND_STATEMENT, wire_key=man.key.wire_key, new_version=man.new_version,
                                                new_checksum=man.new_checksum, payload=st))
    item = SimpleNamespace(wire_key=man.key.wire_key, kind=man.kind, base_version=man.base_version, new_version=man.new_version,
                           new_checksum=man.new_checksum, nbytes=len(frame), cid="")
    return bool(mesh._evl_install(frame, item, {}))


def test_the_scene_experts_0_and_2_share_slot_0():
    assert OH.slot_of_wire_key(ExpertStateKey(0, 0).wire_key, 2) == 0
    assert OH.slot_of_wire_key(ExpertStateKey(0, 2).wire_key, 2) == 0


def test_a_deposed_host_cannot_write_a_sibling_expert_of_its_old_slot():
    """The reviewer's first attack, on a running learner: it verified the map that deposes host A and
    installed expert 0 from host B; host A then writes expert 2 of the same slot at its old term."""
    mesh, received, counts = _learner()
    assert mesh._note_owner_host_map(MAP1) is not None and mesh._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh, _frame(0, 2, b"honest-B"), seed=B_SEED, term=2) is True
    assert _deliver(mesh, _frame(2, 9, b"forged-by-A"), seed=A_SEED, term=1) is False
    assert [a.manifest.key.expert_id for a in received] == [0]
    assert counts.get("expert_state_refused_deposed_writer") == 1


def test_a_deposed_host_cannot_write_before_the_new_holder_has_written_anything():
    """No version of the new holder installed yet: the verified map alone is the floor."""
    mesh, received, counts = _learner()
    for raw in (MAP2, MAP1):                           # in either order: an older map never lowers the floor
        assert mesh._note_owner_host_map(raw) is not None
    assert _deliver(mesh, _frame(0, 99, b"forged-by-A"), seed=A_SEED, term=1) is False
    assert received == [] and counts.get("expert_state_refused_deposed_writer") == 1
    assert _deliver(mesh, _frame(0, 100, b"honest-B"), seed=B_SEED, term=2) is True


def test_after_a_restart_a_relay_that_shows_only_the_old_map_brings_nobody_back(tmp_path):
    """The reviewer's second attack. Before the restart the learner verified the deposing map; the floors
    are on its volume. The restarted process is shown ONLY the old map (a relay cannot forge a map, but
    it can withhold the new one) and host A's statement at its old term."""
    path = tmp_path / "volume" / "expert_author_floors.json"
    first, _r, _c = _learner(path)
    assert first._note_owner_host_map(MAP1) is not None and first._note_owner_host_map(MAP2) is not None
    assert json.loads(path.read_text())["slot_terms"] == {"0": 2, "1": 1}

    again, received, counts = _learner(path)           # a new process: nothing in memory
    assert again._note_owner_host_map(MAP1) is not None
    assert again._owner_host_map_seen.seq == 1          # all it has been shown
    assert _deliver(again, _frame(0, 99, b"forged-by-A"), seed=A_SEED, term=1) is False
    assert _deliver(again, _frame(2, 99, b"forged-by-A"), seed=A_SEED, term=1) is False
    assert received == [] and counts.get("expert_state_refused_deposed_writer") == 2
    assert again._note_owner_host_map(MAP2) is not None
    assert _deliver(again, _frame(0, 100, b"honest-B"), seed=B_SEED, term=2) is True


def test_the_floor_of_an_installed_statement_is_kept_too(tmp_path):
    """A learner that never saw the new map itself but installed a version of the new holder (the map came
    with it and was verified): the slot's floor is that statement's term, on the volume."""
    path = tmp_path / "expert_author_floors.json"
    mesh, _received, _c = _learner(path)
    assert mesh._note_owner_host_map(MAP1) is not None
    assert _deliver(mesh, _frame(0, 1, b"honest-A"), seed=A_SEED, term=1) is True
    assert json.loads(path.read_text())["slot_terms"]["0"] == 1
    assert mesh._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh, _frame(2, 5, b"honest-B"), seed=B_SEED, term=2) is True
    assert json.loads(path.read_text()) == {"v": 1, "run_id": RUN, "slot_terms": {"0": 2, "1": 1}}


def test_a_floor_file_that_cannot_be_read_refuses_every_install(tmp_path):
    """Unknown floors are not "no floors"."""
    path = tmp_path / "expert_author_floors.json"
    path.write_text("{not json")
    mesh, received, counts = _learner(path)
    assert mesh._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh, _frame(0, 100, b"honest-B"), seed=B_SEED, term=2) is False
    assert received == [] and counts.get("expert_state_refused_author_floors_unreadable") == 1
    assert path.read_text() == "{not json"              # and it is not overwritten

    other = tmp_path / "other_run.json"
    other.write_text(json.dumps({"v": 1, "run_id": "another-run", "slot_terms": {"0": 1}}))
    mesh2, received2, _c2 = _learner(other)
    assert mesh2._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh2, _frame(0, 100, b"honest-B"), seed=B_SEED, term=2) is False and received2 == []


def test_without_a_volume_the_floors_live_in_the_process_and_the_honest_path_is_unchanged():
    mesh, received, _counts = _learner()
    assert mesh._note_owner_host_map(MAP1) is not None
    assert _deliver(mesh, _frame(0, 1, b"honest-A"), seed=A_SEED, term=1) is True
    assert _deliver(mesh, _frame(2, 1, b"honest-A"), seed=A_SEED, term=1) is True
    assert mesh._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh, _frame(0, 2, b"honest-B"), seed=B_SEED, term=2) is True
    assert [a.manifest.new_version for a in received] == [1, 1, 2]


def _restated(frame: bytes, *, prior_seed: bytes, prior_term: int, seed: bytes, term: int) -> tuple[str, bytes]:
    """What the new holder does on taking the slot: it states the inherited head again at its own term."""
    man = ExpertStateArtifact.from_bytes(frame).manifest
    prior = OH.sign_version_head(host_seed=prior_seed, run_id=RUN, slot=0, term=prior_term, manifest=man)
    ro = _run_object()
    maps = [OH.verify_map_bytes(raw, run_object=ro, slots=2) for raw in (MAP1, MAP2)]
    return OH.restate_version_head(
        prior, host_seed=seed, run_id=RUN, slot=0, term=term, slots=2, wire_key=man.key.wire_key,
        new_version=man.new_version, new_checksum=man.new_checksum, maps=maps)


def _deliver_with(mesh, frame: bytes, statement: bytes) -> bool:
    man = ExpertStateArtifact.from_bytes(frame).manifest
    mesh._evl_take_special_item(SimpleNamespace(kind=EWS.KIND_STATEMENT, wire_key=man.key.wire_key, new_version=man.new_version,
                                                new_checksum=man.new_checksum, payload=statement))
    item = SimpleNamespace(wire_key=man.key.wire_key, kind=man.kind, base_version=man.base_version, new_version=man.new_version,
                           new_checksum=man.new_checksum, nbytes=len(frame), cid="")
    return bool(mesh._evl_install(frame, item, {}))


def test_a_version_the_old_holder_wrote_installs_under_the_new_holders_statement_and_not_under_its_own():
    """Round 2 (review section 2b). A version host A wrote while it HELD the slot: its own statement stays
    refused once the learner has verified the move (it cannot be told from one written after the move), the
    refusal marks the expert for repair, and the SAME version installs under the statement with which host B,
    on taking the slot, states that head again at its term. No bytes change."""
    mesh, received, counts = _learner()
    key = ExpertStateKey(0, 2)
    receiver = SimpleNamespace(_repair_required=set(), active_versions={key: 0})
    mesh._controller.state_receiver = receiver
    assert mesh._note_owner_host_map(MAP1) is not None and mesh._note_owner_host_map(MAP2) is not None
    frame = _frame(2, 1, b"written-by-A-while-holder")
    assert _deliver(mesh, frame, seed=A_SEED, term=1) is False
    assert received == [] and counts.get("expert_state_refused_deposed_writer") == 1
    assert receiver._repair_required == {key}, "the refusal did not mark the expert for repair"
    assert counts.get("expert_state_refused_marked_for_repair") == 1
    why, again = _restated(frame, prior_seed=A_SEED, prior_term=1, seed=B_SEED, term=2)
    assert why == "" and again
    assert _deliver_with(mesh, frame, again) is True
    assert [(a.manifest.key.expert_id, a.manifest.new_version) for a in received] == [(2, 1)]


def test_a_refusal_for_an_expert_the_receiver_does_not_hold_marks_nothing():
    mesh, _received, counts = _learner()
    receiver = SimpleNamespace(_repair_required=set(), active_versions={ExpertStateKey(0, 0): 0})
    mesh._controller.state_receiver = receiver
    assert mesh._note_owner_host_map(MAP1) is not None and mesh._note_owner_host_map(MAP2) is not None
    assert _deliver(mesh, _frame(2, 1, b"x"), seed=A_SEED, term=1) is False
    assert receiver._repair_required == set() and "expert_state_refused_marked_for_repair" not in counts


def test_only_an_earlier_holder_of_the_slot_is_stated_again_and_only_for_exactly_that_version():
    frame = _frame(2, 1, b"written-by-A-while-holder")
    man = ExpertStateArtifact.from_bytes(frame).manifest
    ro = _run_object()
    maps = [OH.verify_map_bytes(raw, run_object=ro, slots=2) for raw in (MAP1, MAP2)]
    kw = dict(host_seed=B_SEED, run_id=RUN, slot=0, term=2, slots=2, wire_key=man.key.wire_key,
              new_version=man.new_version, new_checksum=man.new_checksum, maps=maps)
    by_a = OH.sign_version_head(host_seed=A_SEED, run_id=RUN, slot=0, term=1, manifest=man)
    assert OH.restate_version_head(by_a, **kw)[0] == ""
    stranger = hashlib.sha256(b"never-a-holder").digest()
    by_stranger = OH.sign_version_head(host_seed=stranger, run_id=RUN, slot=0, term=1, manifest=man)
    assert OH.restate_version_head(by_stranger, **kw) == ("prior_signer_never_held_the_slot", b"")
    assert OH.restate_version_head(by_a, **dict(kw, new_checksum="00" * 32)) == ("other_version", b"")
    assert OH.restate_version_head(by_a, **dict(kw, new_version=7)) == ("other_version", b"")
    assert OH.restate_version_head(by_a, **dict(kw, maps=[maps[1]])) == ("prior_signer_never_held_the_slot", b"")
    assert OH.restate_version_head(by_a, **dict(kw, term=1))[0] == "not_an_earlier_term"
    assert OH.restate_version_head(b"", **kw) == ("no_prior_statement", b"")
    # the relay's check of what it is sent
    _why, by_b = OH.restate_version_head(by_a, **kw)
    rk = dict(run_id=RUN, slots=2, slot=0, holder=B_PUB, term=2)
    assert OH.verify_head_restatement(by_b, by_a, **rk) == ""
    assert OH.verify_head_restatement(by_b, by_b, **rk) == "same"
    assert OH.verify_head_restatement(by_a, by_a, **rk) == "not_slot_holder"            # the deposed holder itself
    assert OH.verify_head_restatement(by_b, by_a, **dict(rk, term=3)) == "stale_term"
    assert OH.verify_head_restatement(by_b, None, **rk) == "no_prior_statement"
    other = ExpertStateArtifact.from_bytes(_frame(2, 1, b"other-state")).manifest
    other_by_a = OH.sign_version_head(host_seed=A_SEED, run_id=RUN, slot=0, term=1, manifest=other)
    assert OH.verify_head_restatement(by_b, other_by_a, **rk) == "other_version"
    import dataclasses
    changed = dataclasses.replace(man, last_restart_version=1)        # another acted-on field, same state
    changed_by_a = OH.sign_version_head(host_seed=A_SEED, run_id=RUN, slot=0, term=1, manifest=changed)
    assert OH.verify_head_restatement(by_b, changed_by_a, **rk) == "other_manifest"


def test_a_floor_that_cannot_be_written_stops_installs_until_it_can(tmp_path, monkeypatch):
    """Fail closed on a write error: a floor raised in the process but not on the volume would be forgotten
    by a restart, so nothing is installed until the write succeeds (it is tried again at every check)."""
    import os as _os

    path = tmp_path / "volume" / "expert_author_floors.json"
    mesh, received, counts = _learner(path)
    assert mesh._note_owner_host_map(MAP1) is not None
    assert _deliver(mesh, _frame(0, 1, b"honest-A"), seed=A_SEED, term=1) is True
    real_replace = _os.replace
    broken = {"on": True}

    def failing_replace(src, dst, *a, **k):
        if broken["on"] and str(dst) == str(path):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(_os, "replace", failing_replace)
    assert mesh._note_owner_host_map(MAP2) is not None          # the floor rises; the write fails
    assert json.loads(path.read_text())["slot_terms"]["0"] == 1  # the volume still has the old floor
    assert _deliver(mesh, _frame(0, 2, b"honest-B"), seed=B_SEED, term=2) is False
    assert counts.get("expert_state_refused_author_floors_not_written") == 1
    assert [a.manifest.new_version for a in received] == [1]
    broken["on"] = False                                         # the volume works again
    assert _deliver(mesh, _frame(0, 2, b"honest-B"), seed=B_SEED, term=2) is True
    assert json.loads(path.read_text())["slot_terms"]["0"] == 2


def test_the_directory_of_the_floor_file_is_synced_after_the_rename(tmp_path, monkeypatch):
    import os as _os
    import stat

    path = tmp_path / "volume" / "expert_author_floors.json"
    mesh, _received, _counts = _learner(path)
    synced = []
    real_fsync = _os.fsync

    def spy(fd):
        synced.append("dir" if stat.S_ISDIR(_os.fstat(fd).st_mode) else "file")
        return real_fsync(fd)

    monkeypatch.setattr(_os, "fsync", spy)
    assert mesh._note_owner_host_map(MAP1) is not None
    assert synced == ["file", "dir"], synced
