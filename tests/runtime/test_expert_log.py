"""Expert Version Log (EXPERT_VERSION_LOG.md section 3.1): the relay-side
append log, verified replica bank, snapshot retention, consolidated /
absolute serving, gap parking + healing, dedupe/admission, restart
recovery, root determinism, journal notify, and the store's GC roots.
Every frame goes through the production trainer codec (real MEXP1 +
FRS2 bytes), following tests/test_keyframe_head_store.py."""
import random
import time

import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.expert_log import (
    EVL_JOURNAL_CID,
    ExpertVersionLog,
    ServeItem,
    compute_state_root,
)
from mesh.runtime.backbone.store import BackboneStore, BlobStore
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)

RUN = "evl-t"
CODEC = "federated-relora-state-v2"
NUMEL = 40  # 2 matrices x 20 elements, kept tiny
CONTRIBUTORS = 4
SCALE = 2
ALPHAS = torch.tensor([0.5, 0.25], dtype=torch.float32)
CARRY = torch.zeros(6, dtype=torch.bfloat16)
KEY = ExpertStateKey(layer_index=1, expert_id=7)
KEY2 = ExpertStateKey(layer_index=2, expert_id=3)
WIRE = KEY.wire_key
WIRE2 = KEY2.wire_key


# ---------------------------------------------------------------- helpers --


def _seqs() -> torch.Tensor:
    return torch.full((CONTRIBUTORS,), -1, dtype=torch.int64)


def _codes(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (NUMEL,), dtype=torch.int8, generator=generator)


def _mutate(codes: torch.Tensor, seed: int, flips: int = 6) -> torch.Tensor:
    """Always changes at least ``flips`` positions (x -> next trit)."""
    generator = torch.Generator().manual_seed(seed)
    out = codes.clone()
    idx = torch.randperm(codes.numel(), generator=generator)[:flips]
    out[idx] = ((codes[idx].to(torch.int16) + 2) % 3 - 1).to(torch.int8)
    return out


def _checksum(codes: torch.Tensor) -> str:
    return federated_expert_state_checksum(codes, ALPHAS, CARRY, scale_version=SCALE)


def _keyframe(
    codes, *, version, key=KEY, term=0, epoch=0, run_id=RUN, update_id=None,
    source_step=None, lineage=0,
):
    encoded = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8), codes, ALPHAS, CARRY,
        kind="keyframe", base_version=-1, new_version=version,
        scale_version=SCALE, contribution_sequences=_seqs(),
    )
    step = version * 100 if source_step is None else int(source_step)
    return ExpertStateArtifact.create(
        run_id=run_id, membership_epoch=epoch, key=key, kind="keyframe",
        codec=CODEC, base_version=-1, new_version=version,
        update_id=update_id or f"kf-{key.wire_key}-v{version}",
        source_step=step, activation_step=step, base_checksum="",
        new_checksum=encoded.state_checksum, payload=encoded.payload,
        writer_term=term, lineage_epoch=lineage,
    )


def _patch(
    old, new, *, base_version, new_version, key=KEY, term=0, epoch=0,
    run_id=RUN, update_id=None,
):
    encoded = encode_federated_expert_state(
        old, new, ALPHAS, CARRY, kind="patch", base_version=base_version,
        new_version=new_version, scale_version=SCALE,
        contribution_sequences=_seqs(),
    )
    step = new_version * 100
    return ExpertStateArtifact.create(
        run_id=run_id, membership_epoch=epoch, key=key, kind="patch",
        codec=CODEC, base_version=base_version, new_version=new_version,
        update_id=update_id or f"p-{key.wire_key}-v{new_version}",
        source_step=step, activation_step=step, base_checksum=_checksum(old),
        new_checksum=encoded.state_checksum, payload=encoded.payload,
        writer_term=term,
    )


def _history(n: int, *, key=KEY, seed=0):
    """codes[v] for v in 1..n and frames [kf@1, p1->2, ..., p(n-1)->n]."""
    codes = {1: _codes(seed)}
    for v in range(2, n + 1):
        codes[v] = _mutate(codes[v - 1], seed * 1000 + v)
    frames = [_keyframe(codes[1], version=1, key=key).to_bytes()]
    for v in range(2, n + 1):
        frames.append(
            _patch(
                codes[v - 1], codes[v], base_version=v - 1, new_version=v,
                key=key,
            ).to_bytes()
        )
    return codes, frames


def _decode_chain(items, old_codes):
    """Decode served patch items in order from ``old_codes``; returns the
    final codes (one consolidation or an r38 logged chain)."""
    cur = old_codes
    for item in items:
        cur = _decode_item(item, cur).codes
    return cur


def _feed(log, frames, *, composer_id=1):
    entries = []
    for frame in frames:
        appended, entry, reason = log.append(frame, composer_id=composer_id)
        assert appended, reason
        entries.append(entry)
    assert log.wait_applied(entries[-1].lsn, 10.0)
    return entries


def _decode_item(item: ServeItem, old_codes=None):
    artifact = ExpertStateArtifact.from_bytes(item.payload)
    manifest = artifact.manifest
    assert manifest.kind == item.kind
    assert manifest.new_version == item.new_version
    assert manifest.new_checksum == item.new_checksum
    assert manifest.run_id == RUN
    if item.kind == "keyframe":
        assert item.base_version == -1
        base = torch.empty(0, dtype=torch.int8)
    else:
        assert old_codes is not None
        base = old_codes
    return decode_federated_expert_state(
        artifact.payload, base, expected_kind=item.kind,
        expected_base_version=item.base_version,
        expected_new_version=item.new_version,
        expected_state_checksum=item.new_checksum, device="cpu",
        expected_contributor_count=CONTRIBUTORS,
    )


@pytest.fixture
def evl_on(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")


@pytest.fixture
def store(tmp_path, evl_on):
    store = BackboneStore(str(tmp_path / "state.db"))
    yield store
    store.close()


@pytest.fixture
def make_log(store):
    logs = []

    def _make(**kw):
        log = ExpertVersionLog(RUN, store, **kw)
        log.start()
        logs.append(log)
        return log

    yield _make
    for log in logs:
        log.close()


# ----------------------------------------------------- append + apply --


def test_fold_policy_survives_relay_snapshots_and_consolidation(store, make_log):
    from dataclasses import replace
    log = make_log()
    codes, frames = _history(17)
    policy = {"policies": [{"policy_version": 7, "fold_every_tokens": 1_000_000_000,
                              "min_steps": 26, "activate_at_step": 500}]}
    carried = []
    for frame in frames:
        artifact = ExpertStateArtifact.from_bytes(frame)
        carried.append(replace(artifact, manifest=replace(artifact.manifest, fold_cadence=policy)).to_bytes())
    _feed(log, carried)
    snapshot = store.evl_snapshots(RUN, WIRE)[0]
    assert ExpertStateArtifact.from_bytes(store.blobs.get(snapshot["cid"])).manifest.fold_cadence == policy
    items, _ = log.plan([(WIRE, 16, _checksum(codes[16]))])
    assert len(items) == 1
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.fold_cadence == policy


def test_restart_drain_survives_relay_snapshot_and_recovery(store, make_log):
    from dataclasses import replace
    log = make_log()
    codes, frames = _history(17)
    clock = {"restart_drains": {str(KEY.expert_id): {
        "phase": "COMMITTED", "epoch": 4, "writer_term": 2,
        "eligible": [0, 1], "cutoff": 16000000000, "deadline": 18000000000,
        "transaction": {"masters": ["exact master bytes"], "ledger": [7, 8]},
        "dispositions": {"4:0:7": {"status": "CONSUMED", "assignments": 31}}}},
        "head_policies": {str(KEY.expert_id): {"policy_version": 2, "rewarm_min_updates": 16}}}
    carried = []
    for frame in frames:
        a = ExpertStateArtifact.from_bytes(frame)
        carried.append(replace(a, manifest=replace(a.manifest, fleet_fold_clock=clock)).to_bytes())
    _feed(log, carried)
    snap = store.evl_snapshots(RUN, WIRE)[0]
    assert ExpertStateArtifact.from_bytes(store.blobs.get(snap["cid"])).manifest.fleet_fold_clock == clock
    items, _ = log.plan([(WIRE, 16, _checksum(codes[16]))])
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.fleet_fold_clock == clock
    log.close()
    restored = make_log()
    items, _ = restored.plan([(WIRE, -1, "")])
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.fleet_fold_clock == clock


def test_keyframe_then_patches_apply_snapshot_and_retain(store, make_log):
    log = make_log()
    codes, frames = _history(17)
    entries = _feed(log, frames)
    assert [e.lsn for e in entries] == list(range(1, 18))
    assert entries[0].kind == "keyframe" and entries[1].kind == "patch"
    assert log.tail() == {WIRE: (17, _checksum(codes[17]))}
    assert log.root() == compute_state_root(RUN, [(WIRE, 17, _checksum(codes[17]))])
    assert log.keys_known() == 1
    assert log.last_lsn() == 17
    assert log.gapped_keys() == []
    m = log.metrics()
    assert m["evl_appended"] == 17
    assert m["evl_applied"] == 17
    assert m["evl_gaps"] == 0
    assert m["evl_apply_failures"] == 0
    # Snapshots: the owner keyframe (v1) plus relay absolutes at 8 and 16;
    # retention keeps the newest two.
    assert m["evl_snapshots"] == 3
    snapshots = store.evl_snapshots(RUN, WIRE)
    assert [s["version"] for s in snapshots] == [16, 8]
    assert snapshots[0]["checksum"] == _checksum(codes[16])
    # Log rows below the oldest retained snapshot are gone ...
    rows = store.evl_rows(RUN, WIRE)
    assert [r["new_version"] for r in rows] == list(range(8, 18))
    assert all(r["applied"] == 1 for r in rows)
    # ... and their blobs were collected (the v1 keyframe's included).
    store.drain_blob_collection()
    assert not store.blobs.has(entries[0].cid)
    store.drain_blob_collection()
    assert not store.blobs.has(entries[3].cid)
    assert store.blobs.has(entries[16].cid)
    # The relay-made snapshot at 16 is a real keyframe frame that decodes
    # to the bank's codes.
    art = ExpertStateArtifact.from_bytes(store.blobs.get(snapshots[0]["cid"]))
    assert art.manifest.kind == "keyframe"
    assert art.manifest.update_id.startswith("evl-snap-")
    decoded = decode_federated_expert_state(
        art.payload, torch.empty(0, dtype=torch.int8), expected_kind="keyframe",
        expected_base_version=-1, expected_new_version=16,
        expected_state_checksum=_checksum(codes[16]), device="cpu",
    )
    assert torch.equal(decoded.codes, codes[16])
    # The relay snapshot at 8 has its own blob (the v8 log row is a patch).
    assert store.blobs.has(snapshots[1]["cid"])
    assert snapshots[1]["cid"] != entries[7].cid


def test_same_version_keyframe_conflict_is_refused(store, make_log):
    """A keyframe at the bank's exact (epoch, term, version) with DIFFERENT
    content is the 51f2 fork class the consumer refuses at commit: the bank
    keeps what it verified first, drops the row, counts an equivocation.
    A higher version re-roots normally; a lower one is stale."""
    log = make_log()
    codes, frames = _history(4)
    _feed(log, frames)
    held = _checksum(codes[4])
    conflict = _mutate(codes[4], 77)
    frame = _keyframe(conflict, version=4, update_id="repair-4").to_bytes()
    entry = _feed(log, [frame])[0]
    assert log.tail() == {WIRE: (4, held)}
    assert log.metrics()["evl_equivocations"] == 1
    assert store.evl_row(entry.lsn) is None
    # The bumped repair (v5) installs and becomes the snapshot.
    bumped = _keyframe(conflict, version=5, update_id="repair-5").to_bytes()
    entry = _feed(log, [bumped])[0]
    assert log.tail() == {WIRE: (5, _checksum(conflict))}
    assert store.evl_snapshots(RUN, WIRE)[0]["cid"] == entry.cid
    # A keyframe BELOW the bank's tuple is stale: skipped and dropped.
    stale = _keyframe(codes[2], version=2, update_id="stale-2").to_bytes()
    stale_entry = _feed(log, [stale])[0]
    assert log.tail() == {WIRE: (5, _checksum(conflict))}
    assert log.metrics()["evl_stale_skipped"] == 1
    assert store.evl_row(stale_entry.lsn) is None


def test_patch_below_the_slot_authority_never_applies(store, make_log):
    """B5: a parked patch from a lower (epoch, term) than the promoted
    slot's must not re-root it once a keyframe lands (Review EVL r1 P0)."""
    log = make_log()
    codes, frames = _history(4)
    _feed(log, frames[:2])
    # Term-1 patch v3 arrives before its base v2 chain (v2 checksum differs
    # -> parked), then a term-2 promotion keyframe at v3 re-roots the key.
    stray_base = _mutate(codes[2], 5)
    stray = _patch(stray_base, codes[3], base_version=2, new_version=3, term=1).to_bytes()
    _feed(log, [stray])
    assert log.gapped_keys() == [WIRE]
    promoted = _keyframe(codes[3], version=3, term=2, update_id="promo-3").to_bytes()
    _feed(log, [promoted])
    assert log.tail() == {WIRE: (3, _checksum(codes[3]))}
    assert log.gapped_keys() == []
    # A term-1 patch chaining from the promoted slot's exact state is
    # refused at ingest (term regression) -- and would be dropped by the
    # bank's own law if it ever reached it.
    zombie = _patch(codes[3], codes[4], base_version=3, new_version=4, term=1).to_bytes()
    assert log.append(zombie, composer_id=1)[2] == "term_regression"
    assert log.tail() == {WIRE: (3, _checksum(codes[3]))}


# ---------------------------------------------------------------- plan --


def test_plan_serves_one_item_per_key(store, make_log, monkeypatch):
    # Exercise the full retained-history codec; the default catch-up policy
    # deliberately chooses absolutes at shorter lags (covered below).
    monkeypatch.setenv("MESH_EVL_ABSOLUTE_LAG", "16")
    # This test pins the pre-r38 single-item law (one step: the logged
    # patch; more: consolidation / absolute). The r38 default serves the
    # logged CHAIN for short lags (test_plan_serves_the_logged_chain_...).
    monkeypatch.setenv("MESH_BACKBONE_EVL_SERVE_CHAIN", "0")
    log = make_log()
    codes, frames = _history(17)
    _feed(log, frames)
    codes2, frames2 = _history(5, key=KEY2, seed=1)
    _feed(log, frames2)
    c17 = _checksum(codes[17])
    # Equal have -> nothing.
    assert log.plan([(WIRE, 17, c17)]) == ([], False)
    # DEFAULT serving law (Review EVL r1 P0): a consumer's prepare path
    # permits a version jump for keyframes only, so more than one version
    # behind -> the ABSOLUTE; exactly one behind -> the owner's own logged
    # patch, byte-identical (a normal base+1 patch every consumer installs).
    items, truncated = log.plan([(WIRE, 12, _checksum(codes[12]))])
    assert not truncated and len(items) == 1 and items[0].kind == "keyframe"
    assert items[0].new_version == 17
    assert torch.equal(_decode_item(items[0]).codes, codes[17])
    step, _ = log.plan([(WIRE, 16, _checksum(codes[16]))])
    assert len(step) == 1 and step[0].kind == "patch"
    assert (step[0].base_version, step[0].new_version) == (16, 17)
    assert step[0].payload == frames[16]
    assert step[0].cid == store.evl_rows(RUN, WIRE, min_version=17)[0]["cid"]
    assert log.metrics()["evl_logged_step_served"] == 1
    assert log.metrics()["evl_absolutes_served"] == 1
    # A retained version -> ONE consolidated patch have -> tail that decodes
    # against the consumer's codes to the tail checksum (opt-in jump).
    bytes_before = log.metrics()["evl_bytes_served"]
    items, truncated = log.plan([(WIRE, 12, _checksum(codes[12]))], jump_patches=True)
    assert not truncated and len(items) == 1
    item = items[0]
    assert (item.wire_key, item.kind, item.base_version, item.new_version) == (
        WIRE, "patch", 12, 17,
    )
    assert item.new_checksum == c17
    assert item.nbytes == len(item.payload)
    decoded = _decode_item(item, codes[12])
    assert torch.equal(decoded.codes, codes[17])
    manifest = ExpertStateArtifact.from_bytes(item.payload).manifest
    assert manifest.base_checksum == _checksum(codes[12])
    assert manifest.update_id.startswith("evl-cons-12-17-")
    m = log.metrics()
    assert m["evl_consolidated_served"] == 1 and m["evl_cache_hits"] == 0
    # Repeat hits the cache (same blob).
    again, _ = log.plan([(WIRE, 12, _checksum(codes[12]))], jump_patches=True)
    assert again[0].cid == item.cid and again[0].payload == item.payload
    m = log.metrics()
    assert m["evl_cache_hits"] == 1 and m["evl_consolidated_served"] == 2
    assert m["evl_bytes_served"] == bytes_before + 2 * item.nbytes
    # Exactly-at-snapshot versions consolidate too (8 and 16 are retained).
    for v in (8, 16):
        got, _ = log.plan([(WIRE, v, _checksum(codes[v]))], jump_patches=True)
        assert len(got) == 1 and got[0].kind == "patch"
        assert got[0].base_version == v
        assert torch.equal(_decode_item(got[0], codes[v]).codes, codes[17])
    # Wrong checksum at a retained version -> absolute at the tail.
    items, _ = log.plan([(WIRE, 12, "0" * 64)], jump_patches=True)
    assert len(items) == 1 and items[0].kind == "keyframe"
    assert items[0].new_version == 17 and items[0].new_checksum == c17
    assert torch.equal(_decode_item(items[0]).codes, codes[17])
    assert log.metrics()["evl_absolutes_served"] == 2
    # Older than the retained window (rows < 8 pruned) -> absolute.
    items, _ = log.plan([(WIRE, 3, _checksum(codes[3]))], jump_patches=True)
    assert len(items) == 1 and items[0].kind == "keyframe"
    assert torch.equal(_decode_item(items[0]).codes, codes[17])
    # Consumer ahead -> omitted and counted; unknown key -> omitted.
    assert log.plan([(WIRE, 18, "x"), ("moe9.expert9", 1, "y")]) == ([], False)
    assert log.metrics()["evl_consumer_ahead"] == 1
    # want_all -> an absolute for every key the bank holds ...
    items, truncated = log.plan([], want_all=True)
    assert not truncated
    assert [(i.wire_key, i.kind, i.new_version) for i in items] == [
        (WIRE, "keyframe", 17), (WIRE2, "keyframe", 5),
    ]
    assert torch.equal(_decode_item(items[1]).codes, codes2[5])
    # ... except the ones the consumer already matches.
    items, _ = log.plan([(WIRE, 17, c17)], want_all=True)
    assert [i.wire_key for i in items] == [WIRE2]
    # Byte budget: stop once exceeded, report truncation.
    items, truncated = log.plan([], want_all=True, max_bytes=1)
    assert truncated and [i.wire_key for i in items] == [WIRE]
    # Absolute served from the tail snapshot when the tail IS a snapshot.
    _feed(log, [_keyframe(codes2[5], version=5, key=KEY2, update_id="kf2-5b").to_bytes()])
    # (The applier memoizes the snapshot it registers: served with no SQL.)
    def stored_hits():
        m = log.metrics()
        return m["evl_snapshot_hits"] + m.get("evl_absolute_memo_hits", 0.0)

    before = stored_hits()
    items, _ = log.plan([(WIRE2, 2, "bad")])
    assert items[0].cid == store.evl_snapshots(RUN, WIRE2)[0]["cid"]
    assert stored_hits() == before + 1


# ----------------------------------------------------------------- gaps --


def test_far_behind_plan_uses_shared_absolute_without_reconstruction(make_log, monkeypatch):
    log = make_log()
    codes, frames = _history(9)
    _feed(log, frames)
    monkeypatch.setenv("MESH_EVL_ABSOLUTE_LAG", "4")

    def forbidden(*args, **kwargs):
        raise AssertionError("far-behind consumers must not reconstruct old bases")

    monkeypatch.setattr(log, "_reconstruct", forbidden)
    first, _ = log.plan([(WIRE, 1, _checksum(codes[1]))], jump_patches=True)
    assert first[0].kind == "keyframe" and first[0].new_version == 9
    assert torch.equal(_decode_item(first[0]).codes, codes[9])
    # A second consumer at a DIFFERENT old base reuses the SAME absolute.
    monkeypatch.setattr(log, "_encode_absolute", forbidden)
    second, _ = log.plan([(WIRE, 2, _checksum(codes[2]))], jump_patches=True)
    assert second[0].cid == first[0].cid
    assert log.metrics()["evl_far_behind_absolute_requests"] == 2


def test_page_prioritizes_stale_key_over_lexicographic_hot_key(make_log, monkeypatch):
    log = make_log()
    hot, frames = _history(9)
    _feed(log, frames)
    stale, frames2 = _history(9, key=KEY2, seed=1)
    _feed(log, frames2)
    import mesh.runtime.backbone.expert_log as evl
    monkeypatch.setattr(evl, "_plan_budget", lambda: (1, 15.0))
    page, truncated = log.plan([
        (WIRE, 8, _checksum(hot[8])), (WIRE2, 1, _checksum(stale[1])),
    ], jump_patches=True)
    assert truncated and len(page) == 1
    assert page[0].wire_key == WIRE2 and page[0].kind == "keyframe"


def test_gap_parks_then_keyframe_heals(store, make_log):
    log = make_log()
    codes, frames = _history(8)
    _feed(log, frames[:4])  # v1..v4
    root_v4 = log.root()
    entries = _feed(log, frames[5:8])  # v6, v7, v8 (v5 never arrives)
    assert log.gapped_keys() == [WIRE]
    assert log.tail() == {WIRE: (4, _checksum(codes[4]))}
    assert log.root() == root_v4
    m = log.metrics()
    assert m["evl_gaps"] == 1 and m["evl_parked_rows"] == 3
    assert m["evl_keys_gapped"] == 1
    assert len(store.evl_rows(RUN, WIRE, unapplied_only=True)) == 3
    # An owner keyframe at v8 re-roots the key: parked v6/v7/v8 rows are
    # superseded and dropped, the gap is healed.
    heal = _keyframe(codes[8], version=8, update_id="heal-8").to_bytes()
    _feed(log, [heal])
    assert log.gapped_keys() == []
    assert log.tail() == {WIRE: (8, _checksum(codes[8]))}
    assert log.root() != root_v4
    m = log.metrics()
    assert m["evl_gap_healed"] == 1 and m["evl_parked_rows"] == 0
    rows = store.evl_rows(RUN, WIRE)
    assert [(r["new_version"], r["kind"]) for r in rows] == [
        (1, "keyframe"), (2, "patch"), (3, "patch"), (4, "patch"),
        (8, "keyframe"),
    ]
    assert store.evl_rows(RUN, WIRE, unapplied_only=True) == []
    for entry in entries:
        store.drain_blob_collection()
        assert not store.blobs.has(entry.cid)
    assert [s["version"] for s in store.evl_snapshots(RUN, WIRE)] == [8, 1]


def test_gap_healed_by_the_late_patch(store, make_log):
    log = make_log()
    codes, frames = _history(8)
    _feed(log, frames[:4])
    _feed(log, frames[5:8])
    assert log.gapped_keys() == [WIRE]
    _feed(log, [frames[4]])  # v5 arrives late: chain 5,6,7,8 drains
    assert log.gapped_keys() == []
    assert log.tail() == {WIRE: (8, _checksum(codes[8]))}
    rows = store.evl_rows(RUN, WIRE)
    assert [r["new_version"] for r in rows] == list(range(1, 9))
    assert all(r["applied"] == 1 for r in rows)
    assert log.metrics()["evl_gap_healed"] == 1
    # Serving a consumer at v5 crosses the healed span in ONE patch (opt-in).
    items, _ = log.plan([(WIRE, 5, _checksum(codes[5]))], jump_patches=True)
    # r38: the healed log serves the stored chain 5->6->7->8 (all patches);
    # with chain serving off it is one consolidation. Either way the items
    # decode, in order, from the consumer's codes to the tail.
    assert items and all(i.kind == "patch" for i in items)
    assert torch.equal(_decode_chain(items, codes[5]), codes[8])


# -------------------------------------------------- dedupe + admission --


def test_duplicates_and_refusals(store, make_log):
    log = make_log()
    codes, frames = _history(3)
    first = _feed(log, frames[:1])[0]
    # Byte-identical retry.
    appended, entry, reason = log.append(frames[0], composer_id=1)
    assert (appended, reason) == (False, "duplicate")
    assert entry.lsn == first.lsn and entry.cid == first.cid
    # Same (key, version, update_id) with different bytes: an identity
    # equivocation (the consumer's `_known` law drops it), never a retry.
    other = _keyframe(codes[1], version=1, source_step=999).to_bytes()
    appended, entry, reason = log.append(other, composer_id=1)
    assert (appended, reason) == (False, "equivocation")
    assert entry.lsn == first.lsn
    store.drain_blob_collection()
    assert not store.blobs.has(BlobStore.cid_of(other))
    assert len(store.evl_rows(RUN)) == 1
    # Run mismatch.
    foreign = _keyframe(codes[1], version=1, run_id="other-gen").to_bytes()
    assert log.append(foreign, composer_id=1) == (False, None, "run_mismatch")
    store.drain_blob_collection()
    assert not store.blobs.has(BlobStore.cid_of(foreign))
    # Garbage.
    assert log.append(b"garbage", composer_id=1) == (False, None, "unparseable")
    # Term regression: once term 2 is logged for the key, term 1 is refused.
    promoted = _keyframe(codes[2], version=2, term=2, update_id="t2").to_bytes()
    _feed(log, [promoted])
    zombie = _patch(
        codes[2], codes[3], base_version=2, new_version=3, term=1,
    ).to_bytes()
    assert log.append(zombie, composer_id=1) == (False, None, "term_regression")
    store.drain_blob_collection()
    assert not store.blobs.has(BlobStore.cid_of(zombie))
    # Same term still flows.
    ok = _patch(codes[2], codes[3], base_version=2, new_version=3, term=2).to_bytes()
    _feed(log, [ok])
    assert log.tail() == {WIRE: (3, _checksum(codes[3]))}
    m = log.metrics()
    assert m["evl_duplicates"] == 1 and m["evl_equivocations"] == 1
    assert m["evl_refused"] == 3 and m["evl_appended"] == 3


# -------------------------------------------------------------- restart --


def test_restart_recovers_tail_and_serves(store, make_log):
    log = make_log()
    codes, frames = _history(11)
    _feed(log, frames)
    tail, root = log.tail(), log.root()
    log.close()
    log2 = make_log()
    assert log2.tail() == tail and log2.root() == root
    assert log2.keys_known() == 1 and log2.last_lsn() == 11
    assert log2.gapped_keys() == []
    items, _ = log2.plan([(WIRE, 9, _checksum(codes[9]))], jump_patches=True)
    assert items and all(i.kind == "patch" for i in items)
    assert torch.equal(_decode_chain(items, codes[9]), codes[11])
    # The log keeps advancing after the restart.
    new = _mutate(codes[11], 1211)
    entry = _feed(
        log2, [_patch(codes[11], new, base_version=11, new_version=12).to_bytes()]
    )[0]
    assert entry.lsn == 12
    assert log2.tail() == {WIRE: (12, _checksum(new))}
    # A stale-term publish is still refused after recovery (admission
    # tuples come back from the rows).
    zombie = _keyframe(new, version=13, term=0, epoch=0).to_bytes()
    assert log2.append(zombie, composer_id=1)[0] is True  # equal tuple ok
    log2.close()
    log3 = make_log()
    assert log3.tail() == {WIRE: (13, _checksum(new))}


def test_restart_recovers_parked_rows(store, make_log):
    log = make_log()
    codes, frames = _history(6)
    _feed(log, frames[:3])  # v1..v3
    _feed(log, frames[4:6])  # v5, v6 (v4 missing)
    assert log.gapped_keys() == [WIRE]
    log.close()
    log2 = make_log()
    assert log2.gapped_keys() == [WIRE]
    assert log2.tail() == {WIRE: (3, _checksum(codes[3]))}
    assert log2.metrics()["evl_parked_rows"] == 2
    _feed(log2, [frames[3]])
    assert log2.gapped_keys() == []
    assert log2.tail() == {WIRE: (6, _checksum(codes[6]))}


# ----------------------------------------------------------------- root --


def test_compute_state_root_is_deterministic_and_order_free():
    items = [(f"moe{i % 3}.expert{i}", i * 7 + 1, f"c{i:02d}" * 8) for i in range(12)]
    shuffled = list(items)
    random.Random(3).shuffle(shuffled)
    root = compute_state_root(RUN, items)
    assert isinstance(root, str) and root
    assert compute_state_root(RUN, shuffled) == root
    assert compute_state_root(RUN, tuple(items)) == root
    bumped = list(items)
    bumped[4] = (bumped[4][0], bumped[4][1] + 1, bumped[4][2])
    assert compute_state_root(RUN, bumped) != root
    changed = list(items)
    changed[4] = (changed[4][0], changed[4][1], "d" * 64)
    assert compute_state_root(RUN, changed) != root
    assert compute_state_root(RUN, items[:-1]) != root
    assert compute_state_root(RUN, []) == compute_state_root(RUN, [])
    # Same definition as the consumer's receiver.root().
    from mesh.runtime.async_expert_state import active_state_root

    assert root == active_state_root(sorted(items))


# -------------------------------------------------------------- journal --


class _FakeTap:
    def __init__(self):
        self.calls = []

    def notify_mail(self, run_id, composer_id, sequence, kind, cid, nbytes, payload):
        self.calls.append((run_id, composer_id, sequence, kind, cid, nbytes, payload))


def test_journal_notify_once_per_append(store, make_log):
    tap = _FakeTap()
    store.journal_tap = tap
    log = make_log()
    codes, frames = _history(3)
    entries = _feed(log, frames)
    assert len(tap.calls) == 3
    for call, entry, frame in zip(tap.calls, entries, frames):
        assert call[0] == RUN
        assert call[1] == EVL_JOURNAL_CID
        assert call[2] == entry.lsn
        # OUTER mail kind (the tracker's lane admits state/state_keyframe).
        assert call[3] == ("state_keyframe" if entry.kind == "keyframe" else "state")
        assert call[4] == entry.cid
        assert call[5] == len(frame) == entry.nbytes
        assert call[6] == frame
    # Duplicates and refusals never notify.
    log.append(frames[0], composer_id=1)
    log.append(b"garbage", composer_id=1)
    assert len(tap.calls) == 3
    log.close()
    quiet = make_log(journal=False)
    _feed(quiet, [_keyframe(codes[3], version=4, update_id="q").to_bytes()])
    assert len(tap.calls) == 3


# ---------------------------------------------------------------- store --


def test_store_evl_rows_are_gc_roots_and_purge_with_the_run(store, make_log):
    log = make_log()
    codes, frames = _history(9)
    entries = _feed(log, frames)
    tail_cid = entries[-1].cid
    snap_cid = store.evl_snapshots(RUN, WIRE)[0]["cid"]
    # Direct collection attempts keep rooted blobs.
    with store._lock:
        store._collect_blobs({tail_cid, snap_cid})
    assert store.blobs.has(tail_cid) and store.blobs.has(snap_cid)
    # A mailbox copy of the same bytes acked away does not unroot it.
    store.put_mail(
        run_id=RUN, composer_id=5, sequence=1, idem_key="i1", kind="state",
        header=b"h", payload=frames[-1], stored_at=time.time(),
    )
    assert store.ack_mail(run_id=RUN, composer_id=5, through=1) == 1
    assert store.blobs.get(tail_cid) == frames[-1]
    # Cache rows root their blobs too.
    items, _ = log.plan([(WIRE, 8, _checksum(codes[8]))], jump_patches=True)
    cache_cid = items[0].cid
    with store._lock:
        store._collect_blobs({cache_cid})
    assert store.blobs.has(cache_cid)
    # Another generation is untouched by this run's purge.
    other = ExpertVersionLog("other-gen", store)
    other.start()
    try:
        other_entry = _feed(
            other, [_keyframe(codes[1], version=1, run_id="other-gen").to_bytes()]
        )[0]
    finally:
        other.close()
    log.close()
    store.purge_run(RUN)
    assert store.evl_rows(RUN) == []
    assert store.evl_snapshots(RUN, WIRE) == []
    assert store.evl_keys(RUN) == []
    assert store.evl_last_lsn(RUN) == 0
    for cid in (tail_cid, snap_cid, cache_cid):
        store.drain_blob_collection()
        assert not store.blobs.has(cid)
    assert store.blobs.has(other_entry.cid)
    assert store.evl_keys("other-gen") == [WIRE]
    # A fresh log over the purged run starts empty.
    fresh = make_log()
    assert fresh.tail() == {} and fresh.last_lsn() == 0


def test_append_requires_start(store):
    log = ExpertVersionLog(RUN, store)
    codes, frames = _history(1)
    with pytest.raises(RuntimeError):
        log.append(frames[0], composer_id=1)


# ------------------------------------------------ round-2 bank laws --


def test_identical_checksum_republish_is_decoded_before_it_becomes_the_snapshot(
    store, make_log,
):
    """Review EVL r2 P0: a re-publish claiming the tail's checksum with a
    corrupt body must never become the served absolute. It is decoded
    first; a body that does not decode is dropped and counted."""
    log = make_log()
    codes, frames = _history(4)
    _feed(log, frames)
    tail = log.tail()[WIRE]
    good = _keyframe(codes[4], version=4, update_id="kf-4-again")
    corrupt_payload = bytearray(good.payload)
    corrupt_payload[-4] ^= 0x5A  # inside the sequences section
    corrupt = ExpertStateArtifact.create(
        run_id=RUN, membership_epoch=0, key=KEY, kind="keyframe",
        codec=CODEC, base_version=-1, new_version=4, update_id="kf-4-corrupt",
        source_step=400, activation_step=400, base_checksum="",
        new_checksum=good.manifest.new_checksum, payload=bytes(corrupt_payload),
    )
    before = {s_["cid"] for s_ in store.evl_snapshots(RUN, WIRE)}
    entry = _feed(log, [corrupt.to_bytes()])[0]
    assert log.tail()[WIRE] == tail
    assert entry.cid not in {s_["cid"] for s_ in store.evl_snapshots(RUN, WIRE)}
    assert log.metrics()["evl_apply_failures"] >= 1
    # The honest identical re-publish IS registered as the tail snapshot.
    entry = _feed(log, [good.to_bytes()])[0]
    assert store.evl_snapshots(RUN, WIRE)[0]["cid"] == entry.cid
    assert {s_["cid"] for s_ in store.evl_snapshots(RUN, WIRE)} >= before


def test_versions_never_rewind_even_for_a_higher_term(store, make_log):
    """Review EVL r2 P0: authority never rewinds a version; a promotion
    re-roots at a bumped version by construction."""
    log = make_log()
    codes, frames = _history(6)
    _feed(log, frames)
    rewind = _keyframe(codes[3], version=3, term=5, update_id="promo-low").to_bytes()
    _feed(log, [rewind])
    assert log.tail() == {WIRE: (6, _checksum(codes[6]))}
    assert log.metrics()["evl_stale_skipped"] == 1
    promo = _keyframe(codes[6], version=7, term=5, update_id="promo-7").to_bytes()
    _feed(log, [promo])
    assert log.tail() == {WIRE: (7, _checksum(codes[6]))}


def test_codec_and_contributor_geometry_are_pinned(store, make_log):
    log = make_log()
    codes, frames = _history(2)
    _feed(log, frames)
    tail = log.tail()[WIRE]
    # Foreign codec string: refused before any decode.
    art = _keyframe(codes[2], version=3, update_id="codec-x")
    foreign = ExpertStateArtifact.create(
        run_id=RUN, membership_epoch=0, key=KEY, kind="keyframe",
        codec="some-other-codec", base_version=-1, new_version=3,
        update_id="codec-x", source_step=300, activation_step=300,
        base_checksum="", new_checksum=art.manifest.new_checksum,
        payload=art.payload,
    )
    _feed(log, [foreign.to_bytes()])
    assert log.tail()[WIRE] == tail
    assert log.metrics()["evl_refused_codec"] == 1
    # A frame with a different contributor-vector length: refused.
    encoded = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8), codes[2], ALPHAS, CARRY,
        kind="keyframe", base_version=-1, new_version=3, scale_version=SCALE,
        contribution_sequences=torch.full((CONTRIBUTORS + 1,), -1, dtype=torch.int64),
    )
    odd = ExpertStateArtifact.create(
        run_id=RUN, membership_epoch=0, key=KEY, kind="keyframe", codec=CODEC,
        base_version=-1, new_version=3, update_id="contrib-x", source_step=300,
        activation_step=300, base_checksum="", new_checksum=encoded.state_checksum,
        payload=encoded.payload,
    )
    _feed(log, [odd.to_bytes()])
    assert log.tail()[WIRE] == tail
    assert log.metrics()["evl_apply_failures"] >= 1


# ------------------------------------------ 51f5 census burst: ingest --


def test_group_commit_10k_appends_from_64_threads_never_block_handlers(
    store, make_log, monkeypatch,
):
    """51f5: the census burst (~40k keyframes) parked hundreds of gRPC
    handler threads on a per-append commit. append() now hands the row to
    the group-commit writer and waits only for its batch: with the
    appliers PAUSED, 64 threads x ~157 appends land durably with p99
    append latency < 200 ms; on resume the key-partitioned appliers catch
    up from their durable cursors and every key is at the owner's state."""
    import statistics
    import threading

    # Measures group commit with the appliers paused, i.e. unbounded lag:
    # ingest backpressure (tests/runtime/test_relay_throughput.py) off.
    monkeypatch.setenv("MESH_BACKBONE_EVL_INGEST_MAX_LAG", "0")
    log = make_log()
    log.pause()
    total = 10_000
    frames = []
    expected = {}
    for i in range(total):
        key = ExpertStateKey(layer_index=i // 128, expert_id=i % 128)
        codes = _codes(i)
        art = _keyframe(codes, version=1, key=key, update_id=f"census-{i}")
        frames.append(art.to_bytes())
        expected[key.wire_key] = (1, _checksum(codes))
    latencies: list = []
    lat_lock = threading.Lock()
    errors: list = []

    def worker(chunk):
        mine = []
        for frame in chunk:
            t0 = time.perf_counter()
            appended, entry, reason = log.append(frame, composer_id=1)
            mine.append(time.perf_counter() - t0)
            if not appended:
                errors.append(reason)
        with lat_lock:
            latencies.extend(mine)

    n_threads = 64
    chunks = [frames[i::n_threads] for i in range(n_threads)]
    threads = [threading.Thread(target=worker, args=(c,)) for c in chunks]
    started = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - started
    assert not errors, errors[:5]
    assert log.last_lsn() == total
    latencies.sort()
    p99 = latencies[int(0.99 * len(latencies)) - 1]
    assert p99 < 0.2, f"p99 append latency {p99*1000:.0f} ms (elapsed {elapsed:.1f}s)"
    assert elapsed < 60.0
    # Paused: nothing applied yet, everything durable.
    assert log.metrics()["evl_applied_lsn"] < total
    assert len(store.evl_rows_after(RUN, 0, limit=20000)) == total
    batches = float(getattr(store, "metrics", {}).get("evl_batches_committed", 0.0)) if isinstance(getattr(store, "metrics", None), dict) else 0.0
    assert batches < total / 4  # group commit: far fewer transactions than rows
    log.resume()
    assert log.wait_applied(total, 300.0)
    tail = log.tail()
    assert len(tail) == total
    assert all(tail[k] == v for k, v in expected.items())
    root = log.root()
    log.close()
    # Restart: the bank recovers and the cursors resume at the tail.
    log2 = make_log()
    assert log2.root() == root
    assert all(store.evl_get_cursor(RUN, w) == total for w in range(log2._workers))
    log2.close()


def test_plan_pages_are_bounded_by_items_and_planning_time(store, make_log, monkeypatch):
    """51f5 box-n stall: a far-behind consumer's page must be small enough
    to plan and stream inside its deadline; ``truncated`` drives the
    re-sync. Item bound and wall-time bound both truncate."""
    log = make_log()
    _codes, frames = _history(3)
    _feed(log, frames)
    _codes2, frames2 = _history(3, key=KEY2, seed=1)
    _feed(log, frames2)
    # Two keys behind by everything -> two absolutes at the default budget.
    items, truncated = log.plan([], want_all=True)
    assert len(items) == 2 and not truncated
    # Item bound: one per page, truncated so the consumer comes back.
    monkeypatch.setenv("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS", "1")
    items, truncated = log.plan([], want_all=True)
    assert len(items) == 1 and truncated
    assert log.metrics()["evl_plan_truncated_items"] == 1
    monkeypatch.delenv("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS")
    # Time bound: a planning clock that jumps past the budget after the
    # first item truncates the page exactly the same way.
    import mesh.runtime.backbone.expert_log as _mod

    ticks = iter([0.0, 100.0, 200.0, 300.0])
    monkeypatch.setattr(_mod.time, "monotonic", lambda: next(ticks, 400.0))
    monkeypatch.setenv("MESH_BACKBONE_EVL_PLAN_BUDGET_S", "5")
    items, truncated = log.plan([], want_all=True)
    assert len(items) == 1 and truncated
    assert log.metrics()["evl_plan_truncated_budget"] == 1


def test_matching_or_ahead_consumer_never_clones_full_expert_bank(make_log, monkeypatch):
    """Root mismatch for one key must not copy thousands of matching tensors."""
    from mesh.runtime.backbone.expert_log import _Slot
    log = make_log()
    codes = _codes(73)
    _feed(log, [_keyframe(codes, version=4).to_bytes()])
    original = _Slot.clone
    cloned = []

    def clone(slot):
        cloned.append(slot.key.wire_key)
        return original(slot)

    monkeypatch.setattr(_Slot, 'clone', clone)
    assert log.plan([(WIRE, 4, _checksum(codes))], want_all=True) == ([], False)
    assert log.plan([(WIRE, 5, 'consumer-ahead')], want_all=True) == ([], False)
    assert cloned == []
    items, _ = log.plan([(WIRE, 4, 'wrong-checksum')], want_all=True)
    # Cached snapshot serves without cloning the full tensor; uncached falls back to clone.
    assert cloned in ([], [WIRE])
    assert len(items) == 1 and items[0].kind == 'keyframe'
    assert torch.equal(_decode_item(items[0]).codes, codes)


def test_materialize_head_replays_after_recovery_without_owner(store, make_log):
    log = make_log()
    codes, frames = _history(11)
    _feed(log, frames)
    # No owner published to the head RPC. Stop the replica, then recover
    # exclusively from its durable snapshot/patch history.
    log.close()
    recovered = make_log()
    found = recovered.materialize_head(WIRE, minimum_order=(0, 0, 11))
    assert found is not None
    head, payload = found
    assert head['base_version'] == head['tail_version'] == 11
    assert head['state_checksum'] == _checksum(codes[11])
    artifact = ExpertStateArtifact.from_bytes(payload)
    decoded = decode_federated_expert_state(artifact.payload, torch.empty(0, dtype=torch.int8),
        expected_kind='keyframe', expected_base_version=-1, expected_new_version=11,
        expected_state_checksum=head['state_checksum'], device='cpu')
    assert torch.equal(decoded.codes, codes[11])
    assert recovered.materialize_head(WIRE, minimum_order=(0, 0, 12)) is None
    assert recovered.materialize_head('moe99.expert0') is None
    assert recovered.materialize_head(WIRE)[1] == payload


def test_materialize_head_refuses_disk_reserve_without_touching_bank(store, make_log, monkeypatch):
    log=make_log(); codes,frames=_history(3);_feed(log,frames)
    monkeypatch.setenv('MESH_EVL_MATERIALIZE_RESERVE_BYTES',str(1<<60))
    assert log.materialize_head(WIRE) is None
    assert log.tail()[WIRE] == (3,_checksum(codes[3]))
    assert log.metrics()['evl_materialize_disk_refused'] == 1


def test_same_version_keyframe_with_higher_term_reroots_the_bank(store, make_log):
    """start022 fork fix (2026-09-09): a keyframe at the bank's held version
    with DIFFERENT content but a strictly HIGHER (epoch, term) authority is a
    promotion/handoff re-root (terms only advance through assignment CAS):
    the slot is replaced and counted as ``evl_term_reroots``, never as an
    equivocation. Equal authority stays the refused fork class; a lower
    authority at that version is a zombie."""
    log = make_log()
    codes, frames = _history(4)
    _feed(log, frames)
    held = _checksum(codes[4])
    rerooted = _mutate(codes[4], 91)
    frame = _keyframe(rerooted, version=4, term=1, update_id="promo-4").to_bytes()
    entry = _feed(log, [frame])[0]
    assert log.tail() == {WIRE: (4, _checksum(rerooted))}
    assert log.metrics()["evl_term_reroots"] == 1
    assert log.metrics().get("evl_equivocations", 0) == 0
    assert store.evl_row(entry.lsn) is not None
    # Same authority, other bytes at the held version: still refused.
    rival = _mutate(codes[4], 92)
    _feed(log, [_keyframe(rival, version=4, term=1, update_id="rival-4").to_bytes()])
    assert log.tail() == {WIRE: (4, _checksum(rerooted))}
    assert log.metrics()["evl_equivocations"] == 1
    # The superseded authority at that version is a zombie: refused at
    # ingest (term regression), the bank untouched.
    zombie = _keyframe(codes[4], version=4, term=0, update_id="zombie-4").to_bytes()
    assert log.append(zombie, composer_id=1)[2] == "term_regression"
    assert log.tail() == {WIRE: (4, _checksum(rerooted))}
    assert held != _checksum(rerooted)


def test_lineage_reset_keyframe_reroots_the_bank_at_the_held_version(store, make_log):
    """2026-09-09 lineage resets: an owner keyframe at the held version with a
    strictly higher lineage epoch (same term) replaces the slot and is served
    as the snapshot; the superseded lineage at that version is a zombie."""
    log = make_log()
    codes, frames = _history(4)
    _feed(log, frames)
    reset = _mutate(codes[4], 55)
    frame = _keyframe(reset, version=4, lineage=1, update_id="lineage-1-test").to_bytes()
    entry = _feed(log, [frame])[0]
    assert log.tail() == {WIRE: (4, _checksum(reset))}
    assert log.metrics()["evl_term_reroots"] == 1
    assert store.evl_snapshots(RUN, WIRE)[0]["cid"] == entry.cid
    # A later frame from the old lineage at that version is stale at install
    # (ingest admission fences (epoch, term) only): dropped, counted.
    zombie = _keyframe(codes[4], version=4, lineage=0, update_id="old-lineage-4").to_bytes()
    _feed(log, [zombie])
    assert log.tail() == {WIRE: (4, _checksum(reset))}
    assert log.metrics()["evl_stale_skipped"] == 1


def test_identical_absolute_under_a_higher_authority_advances_the_live_slot(store, make_log):
    """Review round-12 P1: a lineage reset that changed no bytes (same
    version, same checksum, higher lineage) used to update only the served
    snapshot; a delayed conflicting frame at an in-between lineage then
    re-rooted the slot. The duplicate path now advances the slot authority."""
    log = make_log()
    codes = _codes(0)
    _feed(log, [_keyframe(codes, version=5, term=3, lineage=1, update_id="v5-l1").to_bytes()])
    slot = log._slots[WIRE]
    assert (slot.version, slot.lineage_epoch) == (5, 1)
    _feed(log, [_keyframe(codes, version=5, term=3, lineage=7, update_id="v5-l7").to_bytes()])
    slot = log._slots[WIRE]
    assert (slot.version, slot.lineage_epoch, slot.writer_term) == (5, 7, 3)
    assert slot.latest_update_id == "v5-l7" and slot.checksum == _checksum(codes)
    m = log.metrics()
    assert m["evl_duplicates"] == 1 and m["evl_authority_advanced_in_place"] == 1
    # A delayed root at an in-between lineage with OTHER bytes is a zombie.
    other = _mutate(codes, 99)
    zombie = _keyframe(other, version=5, term=3, lineage=2, update_id="v5-l2").to_bytes()
    appended, entry, reason = log.append(zombie, composer_id=1)
    if appended:
        assert log.wait_applied(entry.lsn, 10.0)
    slot = log._slots[WIRE]
    assert (slot.lineage_epoch, slot.checksum) == (7, _checksum(codes))
    assert log.tail() == {WIRE: (5, _checksum(codes))}
    # The served absolute carries the advanced lineage.
    served, _ = log.plan([(WIRE, -1, "")])
    assert served and all(ExpertStateArtifact.from_bytes(item.payload).manifest.lineage_epoch == 7 for item in served)


def test_logged_step_never_serves_a_patch_under_a_superseded_authority(store, make_log):
    """Review round-14 P1: after a same-content lineage advance at the tail
    (v6 (3,1) -> (3,7)), the logged v5->v6 patch stamped (3,1) must not be
    served to a consumer at v5 (it refuses it as superseded and the relay
    would retry it forever); a consolidation/absolute at (3,7) is served."""
    log = make_log()
    codes, frames = _history(6)
    stamped = [
        _keyframe(codes[1], version=1, term=3, lineage=0).to_bytes(),
    ] + [
        _patch(codes[v - 1], codes[v], base_version=v - 1, new_version=v, term=3).to_bytes()
        for v in range(2, 7)
    ]
    _feed(log, stamped)
    assert log._slots[WIRE].version == 6
    _feed(log, [_keyframe(codes[6], version=6, term=3, lineage=7, update_id="reset-l7").to_bytes()])
    assert (log._slots[WIRE].lineage_epoch, log._slots[WIRE].writer_term) == (7, 3)
    served, _ = log.plan([(WIRE, 5, _checksum(codes[5]))])
    assert served, "a consumer exactly one behind must be served something"
    for item in served:
        manifest = ExpertStateArtifact.from_bytes(item.payload).manifest
        assert int(manifest.lineage_epoch) == 7, (item.kind, manifest.update_id, manifest.lineage_epoch)
    m = log.metrics()
    assert m.get("evl_logged_step_authority_skipped", 0) >= 1 and m.get("evl_logged_step_served", 0) == 0


def test_legacy_relay_frames_with_lineage_zero_keep_the_slots_learned_lineage(store, make_log):
    """Review round-15 P1: a peer relay that predates the lineage stamp
    serves evl-snap-*/evl-cons-* frames with lineage 0. Holding (3,7) v10,
    this relay must admit its v11 absolute (unknown lineage, same term)
    and keep lineage 7 on the slot; an OWNER frame at lineage 0 is still a
    zombie."""
    log = make_log()
    codes = {10: _codes(0), 11: _mutate(_codes(0), 11), 12: _mutate(_codes(0), 12)}
    _feed(log, [_keyframe(codes[10], version=10, term=3, lineage=7).to_bytes()])
    legacy = _keyframe(codes[11], version=11, term=3, lineage=0, update_id="evl-snap-11").to_bytes()
    _feed(log, [legacy])
    slot = log._slots[WIRE]
    assert (slot.version, slot.lineage_epoch, slot.writer_term) == (11, 7, 3)
    zombie = _keyframe(codes[12], version=12, term=3, lineage=0, update_id="owner-12").to_bytes()
    appended, entry, reason = log.append(zombie, composer_id=1)
    if appended:
        assert log.wait_applied(entry.lsn, 10.0)
    assert (log._slots[WIRE].version, log._slots[WIRE].lineage_epoch) == (11, 7)
    # served absolutes carry the learned lineage
    served, _ = log.plan([(WIRE, -1, "")])
    assert served and all(ExpertStateArtifact.from_bytes(i.payload).manifest.lineage_epoch == 7 for i in served)


def test_rewarm_length_survives_relay_snapshot_and_consolidation(store, make_log):
    from dataclasses import replace

    log = make_log()
    codes, frames = _history(3)
    stamped = []
    for frame in frames:
        artifact = ExpertStateArtifact.from_bytes(frame)
        artifact = replace(artifact, manifest=replace(artifact.manifest,
                           last_restart_version=1, restart_rewarm_steps=13))
        stamped.append(artifact.to_bytes())
    _feed(log, stamped)
    for version, checksum in ((-1, ""), (1, _checksum(codes[1]))):
        served, _ = log.plan([(WIRE, version, checksum)])
        assert served
        assert all(ExpertStateArtifact.from_bytes(item.payload).manifest.restart_rewarm_steps == 13 for item in served)


def test_ordinary_fleet_clock_drops_on_evl_and_only_a_drain_record_survives(store, make_log):
    """G3: the EVL rebuilds manifests with fleet_fold_clock=None exactly as at
    436c755 unless the publication carries a restart-drain record; a drain
    record keeps only restart_drains (+ head_policies)."""
    from dataclasses import replace
    from mesh.runtime.backbone.expert_log import _durable_fleet_clock
    ordinary = {"tokens": 5, "observed": True, "restarted": {str(KEY.expert_id): 4}, "rewarm_durations": {str(KEY.expert_id): 7}}
    assert _durable_fleet_clock(ordinary) is None and _durable_fleet_clock(None) is None
    drained = dict(ordinary, restart_drains={str(KEY.expert_id): {"phase": "COLLECT", "epoch": 1, "revision": 2}},
                   head_policies={str(KEY.expert_id): {"policy_version": 1}})
    assert _durable_fleet_clock(drained) == {"restart_drains": drained["restart_drains"], "head_policies": drained["head_policies"]}
    log = make_log()
    codes, frames = _history(17)
    carried = []
    for frame in frames:
        a = ExpertStateArtifact.from_bytes(frame)
        carried.append(replace(a, manifest=replace(a.manifest, fleet_fold_clock=ordinary)).to_bytes())
    _feed(log, carried)
    snap = store.evl_snapshots(RUN, WIRE)[0]
    assert ExpertStateArtifact.from_bytes(store.blobs.get(snap["cid"])).manifest.fleet_fold_clock is None
    # An exact version is served from its stored frame (unchanged, as at 436c755);
    # every REBUILT manifest (snapshot above, materialized head below) drops it.
    items, _ = log.plan([(WIRE, 16, _checksum(codes[16]))])
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.fleet_fold_clock == ordinary
    log.close()
    restored = make_log()
    items, _ = restored.plan([(WIRE, -1, "")])
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.fleet_fold_clock is None


def test_plan_serves_the_logged_chain_for_short_lags(store, make_log, monkeypatch):
    """r38: 2..MESH_EVL_ABSOLUTE_LAG versions behind -> the owner's stored
    base+1 patches, one item per step in install order, at cache cost (no
    reconstruction); beyond the lag -> the absolute; a broken chain falls
    back to the pre-r38 law (consolidation on opt-in, else the absolute)."""
    log = make_log()
    codes, frames = _history(6)
    _feed(log, frames)
    c3 = _checksum(codes[3])
    items, truncated = log.plan([(WIRE, 3, c3)])
    assert not truncated
    assert [(i.kind, i.base_version, i.new_version) for i in items] == [
        ("patch", 3, 4), ("patch", 4, 5), ("patch", 5, 6),
    ]
    assert [i.payload for i in items] == frames[3:6]
    cur = codes[3]
    for item in items:
        cur = _decode_item(item, cur).codes
    assert torch.equal(cur, codes[6])
    m = log.metrics()
    assert m["evl_logged_chain_served"] == 3 and m["evl_logged_chain_keys"] == 1
    assert m.get("evl_consolidated_served", 0) == 0
    assert m.get("evl_absolutes_served", 0) == 0
    assert m["evl_bytes_served"] == sum(len(f) for f in frames[3:6])
    # A consumer that opted into jump patches still gets the chain: no
    # relay-side reconstruction is spent while the stored chain exists.
    again, _ = log.plan([(WIRE, 3, c3)], jump_patches=True)
    assert [i.cid for i in again] == [i.cid for i in items]
    assert log.metrics().get("evl_consolidated_served", 0) == 0
    # Exactly one behind keeps the single logged step.
    step, _ = log.plan([(WIRE, 5, _checksum(codes[5]))])
    assert len(step) == 1 and step[0].payload == frames[5]
    # Beyond the absolute lag (default 4) -> the absolute, as before.
    far, _ = log.plan([(WIRE, 1, _checksum(codes[1]))])
    assert len(far) == 1 and far[0].kind == "keyframe" and far[0].new_version == 6
    # The held checksum does not chain -> the chain is broken -> absolute.
    broken, _ = log.plan([(WIRE, 3, "0" * 64)])
    assert len(broken) == 1 and broken[0].kind == "keyframe"
    assert log.metrics()["evl_logged_chain_broken"] >= 1
    # Knob off -> the pre-r38 law (consolidation on opt-in).
    monkeypatch.setenv("MESH_BACKBONE_EVL_SERVE_CHAIN", "0")
    old, _ = log.plan([(WIRE, 3, c3)], jump_patches=True)
    assert len(old) == 1 and (old[0].kind, old[0].base_version, old[0].new_version) == (
        "patch", 3, 6,
    )
    assert log.metrics()["evl_consolidated_served"] == 1


def test_plan_chain_counts_toward_the_page_bounds(store, make_log):
    """A chain is one unit: it is served whole when it opens the page and
    the page truncates before a later key that would overflow the bytes."""
    log = make_log()
    codes, frames = _history(5)
    _feed(log, frames)
    codes2, frames2 = _history(3, key=KEY2, seed=1)
    _feed(log, frames2)
    chain_bytes = sum(len(f) for f in frames[2:5])
    # KEY lags 3 (chain of 3), KEY2 lags 1 (one logged step); most-behind
    # keys are served first. The page fits the chain and nothing more.
    items, truncated = log.plan(
        [(WIRE, 2, _checksum(codes[2])), (WIRE2, 2, _checksum(codes2[2]))],
        max_bytes=chain_bytes + 1,
    )
    assert truncated
    assert [(i.wire_key, i.new_version) for i in items] == [(WIRE, 3), (WIRE, 4), (WIRE, 5)]
    # A chain that cannot fit even an EMPTY page (item cap 1) is never served
    # partially (Review #7): the key gets its single-item fallback instead.
    import os
    os.environ["MESH_BACKBONE_EVL_PAGE_MAX_ITEMS"] = "1"
    try:
        items, truncated = log.plan(
            [(WIRE, 2, _checksum(codes[2])), (WIRE2, 2, _checksum(codes2[2]))],
        )
    finally:
        os.environ.pop("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS", None)
    assert truncated and len(items) == 1
    assert (items[0].wire_key, items[0].kind, items[0].new_version) == (WIRE, "keyframe", 5)
    assert log.metrics()["evl_logged_chain_unfit"] == 1
    # Same with a byte cap below the chain: fallback, not a prefix.
    items, _ = log.plan([(WIRE, 2, _checksum(codes[2]))], max_bytes=chain_bytes - 1)
    assert len(items) == 1 and items[0].kind == "keyframe"


def test_plan_chain_requires_the_view_membership_epoch(store, make_log):
    """Review #4: a link stamped under another membership epoch is rejected
    by every consumer of the current epoch, so a chain through it is
    broken -> fallback; links under the view's epoch still chain."""
    log = make_log()
    codes, frames = _history(2)
    _feed(log, frames)                      # v1 keyframe, v1->v2 (epoch 0)
    codes[3] = _mutate(codes[2], 3)
    codes[4] = _mutate(codes[3], 4)
    later = [
        _patch(codes[2], codes[3], base_version=2, new_version=3, epoch=1).to_bytes(),
        _patch(codes[3], codes[4], base_version=3, new_version=4, epoch=1).to_bytes(),
    ]
    _feed(log, later)
    assert log.tail() == {WIRE: (4, _checksum(codes[4]))}
    # v1 -> the chain would start with the epoch-0 link: broken -> absolute.
    items, _ = log.plan([(WIRE, 1, _checksum(codes[1]))])
    assert len(items) == 1 and items[0].kind == "keyframe"
    assert ExpertStateArtifact.from_bytes(items[0].payload).manifest.membership_epoch == 1
    assert log.metrics()["evl_logged_chain_authority_skipped"] >= 1
    # v2 -> both links are epoch 1: the chain is served.
    items, _ = log.plan([(WIRE, 2, _checksum(codes[2]))])
    assert [(i.base_version, i.new_version) for i in items] == [(2, 3), (3, 4)]
    assert all(
        ExpertStateArtifact.from_bytes(i.payload).manifest.membership_epoch == 1 for i in items
    )


def test_plan_serves_an_absolute_when_the_consumer_reports_no_base(store, make_log):
    """Review #1: repair debt / an armed resync report version -1 -> the
    absolute, never a chain (owner patches are refused under debt)."""
    log = make_log()
    codes, frames = _history(3)
    _feed(log, frames)
    items, _ = log.plan([(WIRE, -1, "")])
    assert len(items) == 1 and items[0].kind == "keyframe" and items[0].new_version == 3
    assert log.metrics()["evl_no_base_absolute_requests"] == 1
    assert log.metrics().get("evl_logged_chain_served", 0) == 0


def test_budget_cut_page_serves_cheap_keys_and_still_progresses_absolutes(
    make_log, monkeypatch,
):
    """b134 relay_d: every no-base key sorts ahead of every key 1..ABSOLUTE_LAG
    behind, and absolutes eat the whole plan budget, so a consumer a few
    versions behind got pages of absolutes only while its cheap logged
    patches/chains starved. A budget-cut page must carry the cheap keys AND
    keep serving absolutes (a bounded share, never zero)."""
    import mesh.runtime.backbone.expert_log as _mod

    log = make_log()
    absolute_keys, cheap_keys, have = [], [], []
    for i in range(8):  # no-base keys: only an absolute re-roots them
        key = ExpertStateKey(layer_index=3, expert_id=i)
        _codes_i, frames = _history(3, key=key, seed=100 + i)
        _feed(log, frames)
        absolute_keys.append(key.wire_key)
        have.append((key.wire_key, -1, ""))
    for i in range(6):  # gap 1 (logged patch) and gap 2 (logged chain)
        key = ExpertStateKey(layer_index=4, expert_id=i)
        codes, frames = _history(4, key=key, seed=200 + i)
        _feed(log, frames)
        held = 3 if i % 2 == 0 else 2
        cheap_keys.append(key.wire_key)
        have.append((key.wire_key, held, _checksum(codes[held])))
    clock = [0.0]
    real_snapshots = log.store.evl_snapshots

    def slow_snapshots(*args, **kwargs):
        clock[0] += 1.0  # every absolute's lookup costs one budget second
        return real_snapshots(*args, **kwargs)

    monkeypatch.setattr(log.store, "evl_snapshots", slow_snapshots)
    monkeypatch.setattr(_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_mod, "_plan_budget", lambda: (64, 5.0))
    items, truncated = log.plan(have)
    served = {i.wire_key for i in items}
    assert truncated
    # Every cheap key is on the page, as its logged patch / chain.
    assert set(cheap_keys) <= served
    assert all(i.kind == "patch" for i in items if i.wire_key in cheap_keys)
    # Absolutes still progress, bounded by the budget.
    served_absolutes = [i for i in items if i.wire_key in absolute_keys]
    assert served_absolutes and all(i.kind == "keyframe" for i in served_absolutes)
    assert len(served_absolutes) < len(absolute_keys)
    assert log.metrics()["evl_plan_truncated_budget"] == 1
    assert log.metrics()["evl_plan_truncated_budget_absolute_lookup"] == 1


def test_absolute_only_page_keeps_the_whole_budget(make_log, monkeypatch):
    """The absolute share only applies while cheap keys wait: a consumer
    missing nothing but absolutes still gets full pages."""
    import mesh.runtime.backbone.expert_log as _mod

    log = make_log()
    for i in range(6):
        key = ExpertStateKey(layer_index=3, expert_id=i)
        _codes_i, frames = _history(2, key=key, seed=300 + i)
        _feed(log, frames)
    monkeypatch.setenv("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS", "4")
    items, truncated = log.plan([], want_all=True)
    assert truncated and len(items) == 4
    assert all(i.kind == "keyframe" for i in items)


def test_item_capped_page_splits_between_absolutes_and_cheap_keys(
    make_log, monkeypatch,
):
    """Item cap: absolutes keep the front of the page (never zero) but only
    their share while cheap keys wait; cheap keys take the rest."""
    log = make_log()
    have = []
    for i in range(4):
        key = ExpertStateKey(layer_index=3, expert_id=i)
        _codes_i, frames = _history(2, key=key, seed=400 + i)
        _feed(log, frames)
        have.append((key.wire_key, -1, ""))
    for i in range(4):
        key = ExpertStateKey(layer_index=4, expert_id=i)
        codes, frames = _history(3, key=key, seed=500 + i)
        _feed(log, frames)
        have.append((key.wire_key, 2, _checksum(codes[2])))
    monkeypatch.setenv("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS", "4")
    items, truncated = log.plan(have)
    assert truncated
    assert sorted(i.kind for i in items) == ["keyframe", "keyframe", "patch", "patch"]


def test_repeat_absolute_skips_cache_sql_and_misses_on_a_new_version(
    store, make_log, monkeypatch,
):
    """b134 relay_d: every absolute re-ran evl_snapshots + evl_cache_get under
    the store's EVL lock. A repeat absolute of the same slot is served from
    the in-memory cid (bytes still hash- and manifest-verified); a new
    version, or a lost blob, falls back to the store."""
    log = make_log()
    codes, frames = _history(5)
    _feed(log, frames[:3])
    first, _ = log.plan([(WIRE, -1, "")])
    assert first[0].kind == "keyframe" and first[0].new_version == 3

    real_snapshots, real_cache_get = store.evl_snapshots, store.evl_cache_get

    def forbidden(*args, **kwargs):
        raise AssertionError("repeat absolute must not re-query the cache rows")

    monkeypatch.setattr(store, "evl_snapshots", forbidden)
    monkeypatch.setattr(store, "evl_cache_get", forbidden)
    again, _ = log.plan([(WIRE, -1, "")])
    assert again[0].cid == first[0].cid and again[0].payload == first[0].payload
    assert log.metrics()["evl_absolute_memo_hits"] == 1
    monkeypatch.setattr(store, "evl_snapshots", real_snapshots)
    monkeypatch.setattr(store, "evl_cache_get", real_cache_get)
    # New version: the memo misses and the absolute is the new tail.
    _feed(log, frames[3:5])
    fresh, _ = log.plan([(WIRE, -1, "")])
    assert fresh[0].new_version == 5 and fresh[0].cid != first[0].cid
    assert torch.equal(_decode_item(fresh[0]).codes, codes[5])
    # Lost blob: the memo misses and the absolute is rebuilt.
    assert store.blobs.unlink(fresh[0].cid)
    rebuilt, _ = log.plan([(WIRE, -1, "")])
    assert rebuilt[0].new_version == 5
    assert torch.equal(_decode_item(rebuilt[0]).codes, codes[5])
    assert log.metrics()["evl_absolute_memo_hits"] == 1


def test_blob_put_writes_bytes_outside_the_mutation_lock(tmp_path, monkeypatch):
    """b134 relay_d: planners writing multi-MB absolutes held the blob
    mutation lock across the file write + fsync, so mailbox writers, the
    blob collector (which then re-takes index/mail/EVL locks per retry) and
    the EVL applier's snapshot puts queued behind them. The lock guards the
    publish (exists -> rename -> accounting), not the bytes."""
    import os as _os
    import threading as _threading

    import mesh.runtime.backbone.store as store_mod

    blobs = BlobStore(str(tmp_path / "blobs"))
    in_fsync, release = _threading.Event(), _threading.Event()
    real_fsync = _os.fsync

    def slow_fsync(fd):
        in_fsync.set()
        release.wait(10.0)
        return real_fsync(fd)

    monkeypatch.setattr(store_mod.os, "fsync", slow_fsync)
    payload = b"x" * (1 << 20)
    out = {}
    writer = _threading.Thread(
        target=lambda: out.setdefault("cid", blobs.put(payload, durable=True))
    )
    writer.start()
    try:
        assert in_fsync.wait(10.0)
        free = blobs._mutation_lock.acquire(timeout=0.5)
        if free:
            blobs._mutation_lock.release()
        # A concurrent put of other bytes completes meanwhile.
        other = blobs.put(b"other") if free else None
    finally:
        release.set()
        writer.join(10.0)
    assert free, "blob mutation lock held across the file write/fsync"
    assert blobs.get(other) == b"other"
    assert blobs.get(out["cid"]) == payload
    # Dedup: a second put of the same bytes is a hit, accounting unchanged.
    size = blobs.size_bytes()
    assert blobs.put(payload) == out["cid"] and blobs.size_bytes() == size
    assert not [n for _d, _s, fs in _os.walk(blobs.root) for n in fs if n.endswith(".tmp")]
