"""Failing-first tests for validator-signed ownership assignment epochs."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import pytest
from nacl.signing import SigningKey

from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    dynamic_ownership_epochs_enabled,
    epoch_to_block_assignment,
    extract_validator_quorum,
    publish_ownership_epoch,
    read_latest_ownership_epoch,
    sign_ownership_epoch,
    verify_ownership_epoch,
)
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus


def _mk_key(seed_byte: int) -> tuple[bytes, bytes]:
    seed = bytes([seed_byte]) * 32
    pub = bytes(SigningKey(seed).verify_key)
    return seed, pub


def _pid(tag: int) -> str:
    return hashlib.sha256(f"participant-{tag}".encode()).hexdigest()


def _make_run_object(validator_pubs: list[tuple[str, bytes]], *, threshold: int = 2, B: int = 2) -> dict:
    run = {
        "v": 2,
        "run_genesis_id": "c" * 32,
        "run_id": "b" * 32,
        "lineage_id": "a" * 32,
        "rank_count": 1,
        "geometry": {"layers": 2, "experts": 8, "B": B, "slots": 16},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": threshold,
            "validators": [
                {"validator_id": vid, "pubkey": pub}
                for vid, pub in sorted(validator_pubs, key=lambda x: x[0])
            ],
        },
    }
    return run


def _make_geometry(B: int = 2) -> BlockGeometry:
    slots = tuple(((l * 8 + e) % B, l, e) for l in range(2) for e in range(8))
    return BlockGeometry(slots, rank_count=1, record_version=2)


class _MemRow:
    def __init__(self, key: str, value: bytes, rev: int):
        self.key = key
        self.value = value
        self.mod_revision = rev
        self.create_revision = rev
        self.version = 1
        self.lease = 0


class _MemStore:
    """Minimal in-memory etcd-like KV for unit testing epoch publish/read."""

    def __init__(self):
        self._kv: dict[str, _MemRow] = {}
        self._rev = 1

    def get(self, key: str, revision=None):
        return self._kv.get(key), self._rev

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._kv[key] = _MemRow(key, bytes(value), self._rev)
        return self._rev

    def range_prefix(self, prefix: str, revision=None):
        rows = [r for k, r in sorted(self._kv.items()) if k.startswith(prefix)]
        return rows, self._rev

    def txn(self, compares, successes, failures=()):
        for cmp_op in compares:
            kind = cmp_op[0]
            key = cmp_op[1]
            row = self._kv.get(key)
            if kind == "absent" and row is not None:
                return False, self._rev
            if kind == "value" and (row is None or row.value != cmp_op[2]):
                return False, self._rev
        self._rev += 1
        for op in successes:
            if op[0] == "put":
                self._kv[op[1]] = _MemRow(op[1], bytes(op[2]), self._rev)
        return True, self._rev


def _sorted_cmap(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda r: (r["participant_id"], r["incarnation"]))


def _epoch0_body(run: dict, p0: str, p1: str) -> dict:
    return {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {
                "block": 0,
                "writer_pid": p0,
                "writer_inc": 1,
                "writer_composer_id": 0,
                "term": 1,
                "state": "ACTIVE",
                "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}],
                "handoff_mode": "genesis",
                "handoff_state_digest": ZERO_STATE_DIGEST,
            },
            {
                "block": 1,
                "writer_pid": p1,
                "writer_inc": 1,
                "writer_composer_id": 1,
                "term": 1,
                "state": "ACTIVE",
                "standbys": [{"participant_id": p0, "incarnation": 1, "composer_id": 0}],
                "handoff_mode": "genesis",
                "handoff_state_digest": ZERO_STATE_DIGEST,
            },
        ],
        "composer_map": _sorted_cmap([
            {"participant_id": p0, "incarnation": 1, "composers": [0]},
            {"participant_id": p1, "incarnation": 1, "composers": [1]},
        ]),
    }


def test_quorum_sign_verify_and_fail_closed_checks():
    s0, pub0 = _mk_key(1)
    s1, pub1 = _mk_key(2)
    s2, pub2 = _mk_key(3)
    s_rogue, _ = _mk_key(99)
    run = _make_run_object([("val-0", pub0), ("val-1", pub1), ("val-2", pub2)], threshold=2)
    p0, p1, p2 = _pid(0), _pid(1), _pid(2)

    body0 = _epoch0_body(run, p0, p1)
    signed0 = sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)])
    verified0 = verify_ownership_epoch(signed0, run)
    assert verified0.epoch == 0
    assert verified0.writer_of(0) == (p0, 1, 0)
    assert verified0.writer_of(1) == (p1, 1, 1)
    assert verified0.term_of(0) == 1

    # Insufficient signatures (< threshold) must fail closed.
    under_signed = sign_ownership_epoch(body0, [("val-0", s0)])
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(under_signed, run)
    assert exc.value.status == DynStatus.REFUSED_AUTH

    # Duplicate signature from same validator must not satisfy threshold=2.
    dup_signed = sign_ownership_epoch(body0, [("val-0", s0), ("val-0", s0)])
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(dup_signed, run)
    assert exc.value.status == DynStatus.REFUSED_AUTH

    # Rogue validator key must fail closed.
    rogue_signed = sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s_rogue)])
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(rogue_signed, run)
    assert exc.value.status == DynStatus.REFUSED_AUTH

    # Absent validator_quorum with ownership_epochs.enabled=True MUST refuse closed (DynError).
    run_no_q = dict(run)
    run_no_q.pop("validator_quorum")
    with pytest.raises(DynError):
        dynamic_ownership_epochs_enabled(run_no_q)
    # Without ownership_epochs sealed, dynamic ownership is off.
    run_no_oe = dict(run_no_q)
    run_no_oe.pop("ownership_epochs", None)
    assert not dynamic_ownership_epochs_enabled(run_no_oe)
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(signed0, run_no_q)
    assert exc.value.status == DynStatus.REFUSED_POLICY

    # Successor epoch 1: planned handoff of block 1 from p1 -> p2 with term 1 -> 2.
    state_dig = hashlib.sha256(b"block-1-state").digest()
    body1 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 1,
        "prev_epoch_digest": verified0.body_digest,
        "effective_head_seq": 10,
        "created_unix_ms": 1_700_000_010_000,
        "blocks": [
            {
                "block": 0,
                "writer_pid": p0,
                "writer_inc": 1,
                "writer_composer_id": 0,
                "term": 1,
                "state": "ACTIVE",
                "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}],
                "handoff_mode": "retain",
                "handoff_state_digest": ZERO_STATE_DIGEST,
            },
            {
                "block": 1,
                "writer_pid": p2,
                "writer_inc": 1,
                "writer_composer_id": 2,
                "term": 2,
                "state": "ACTIVE",
                "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}],
                "handoff_mode": "planned",
                "handoff_state_digest": state_dig,
            },
        ],
        "composer_map": _sorted_cmap([
            {"participant_id": p0, "incarnation": 1, "composers": [0]},
            {"participant_id": p1, "incarnation": 1, "composers": [1]},
            {"participant_id": p2, "incarnation": 1, "composers": [2]},
        ]),
    }
    signed1 = sign_ownership_epoch(body1, [("val-1", s1), ("val-2", s2)])
    verified1 = verify_ownership_epoch(signed1, run, previous=verified0)
    assert verified1.epoch == 1
    assert verified1.writer_of(1) == (p2, 1, 2)
    assert verified1.term_of(1) == 2

    # Term regression or non-increment when writer changes must fail closed.
    bad_term_body = dict(body1, blocks=[body1["blocks"][0], dict(body1["blocks"][1], term=1)])
    bad_term_signed = sign_ownership_epoch(bad_term_body, [("val-0", s0), ("val-1", s1)])
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(bad_term_signed, run, previous=verified0)
    assert exc.value.status == DynStatus.REFUSED_TERM

    # Broken prev_epoch_digest chain must fail closed.
    bad_chain = dict(body1, prev_epoch_digest=b"\x11" * 32)
    bad_chain_signed = sign_ownership_epoch(bad_chain, [("val-0", s0), ("val-1", s1)])
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(bad_chain_signed, run, previous=verified0)
    assert exc.value.status == DynStatus.REFUSED_PREDECESSOR

    # Head sequence gate: refuse activation before effective_head_seq.
    with pytest.raises(DynError) as exc:
        verify_ownership_epoch(signed1, run, previous=verified0, current_head_seq=9)
    assert exc.value.status == DynStatus.REFUSED_STATE


def test_epoch_to_block_assignment_and_kill_switch_and_store_roundtrip(monkeypatch):
    s0, pub0 = _mk_key(11)
    s1, pub1 = _mk_key(12)
    run = _make_run_object([("val-0", pub0), ("val-1", pub1)], threshold=2)
    geom = _make_geometry(B=2)
    p0, p1, p2 = _pid(10), _pid(11), _pid(12)

    assert dynamic_ownership_epochs_enabled(run) is True
    # Sealed RunObject parameter is the sole selector; per-process env vars cannot turn it off.
    monkeypatch.setenv("MESH_DYNAMIC_OWNERSHIP_EPOCHS", "0")
    assert dynamic_ownership_epochs_enabled(run) is True
    run_without_quorum = dict(run)
    run_without_quorum.pop("validator_quorum")
    with pytest.raises(DynError):
        dynamic_ownership_epochs_enabled(run_without_quorum)
    run_without_selector = dict(run_without_quorum)
    run_without_selector.pop("ownership_epochs", None)
    assert dynamic_ownership_epochs_enabled(run_without_selector) is False

    body0 = _epoch0_body(run, p0, p1)
    signed0 = sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)])
    verified0 = verify_ownership_epoch(signed0, run)
    ba0 = epoch_to_block_assignment(verified0, geom, revision=10)
    assert ba0.blocks_for(p0, 1) == (0,)
    assert ba0.blocks_for(p1, 1) == (1,)
    assert ba0.own(0)["term"] == 1

    store = _MemStore()
    pub_rev = publish_ownership_epoch(store, run, signed0)
    assert pub_rev > 1
    loaded = read_latest_ownership_epoch(store, run)
    assert loaded is not None and loaded.epoch == 0 and loaded.body_digest == verified0.body_digest

    # By default, publish_ownership_epoch does NOT overwrite legacy ownership/0/own/<block> rows
    # (preventing out-of-band mutations to the control-plane signed-head OWN_ROW table).
    part = S.Partition(run["run_id"], "ownership")
    own0_row, _ = store.get(part.key("own/0"))
    own1_row, _ = store.get(part.key("own/1"))
    assert own0_row is None and own1_row is None

    # Publish epoch 1 moving block 1 to p2 (and test preserving optional fields on unchanged block 0).
    ba0_with_manifest = BlockAssignment.create(
        binding=ba0.binding,
        revision=ba0.revision,
        geometry=geom,
        own_rows=[
            dict(ba0.own(0), replicas=[], retained_manifest_cid=b"\x01\x55\x12\x20" + b"\xab" * 32),
            dict(ba0.own(1), replicas=[]),
        ],
        composers=ba0.composer_map,
    )
    body1 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 1,
        "prev_epoch_digest": verified0.body_digest,
        "effective_head_seq": 5,
        "created_unix_ms": 1_700_000_020_000,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {
                "block": 1,
                "writer_pid": p2,
                "writer_inc": 1,
                "writer_composer_id": 2,
                "term": 2,
                "state": "ACTIVE",
                "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}],
                "handoff_mode": "failover",
                "handoff_state_digest": hashlib.sha256(b"failover-snap-b1").digest(),
            },
        ],
        "composer_map": _sorted_cmap([
            {"participant_id": p0, "incarnation": 1, "composers": [0]},
            {"participant_id": p1, "incarnation": 1, "composers": [1]},
            {"participant_id": p2, "incarnation": 1, "composers": [2]},
        ]),
    }
    # All-zero digest on failover/planned MUST be refused fail-closed.
    zero_dig_body = dict(body1, blocks=[body1["blocks"][0], dict(body1["blocks"][1], handoff_state_digest=ZERO_STATE_DIGEST)])
    with pytest.raises(DynError) as zexc:
        verify_ownership_epoch(sign_ownership_epoch(zero_dig_body, [("val-0", s0), ("val-1", s1)]), run, previous=verified0)
    assert zexc.value.status == DynStatus.REFUSED_DIGEST
    signed1 = sign_ownership_epoch(body1, [("val-0", s0), ("val-1", s1)])
    publish_ownership_epoch(store, run, signed1)
    loaded1 = read_latest_ownership_epoch(store, run, previous=loaded)
    assert loaded1 is not None and loaded1.epoch == 1
    ba1 = epoch_to_block_assignment(loaded1, geom, revision=11, previous=ba0_with_manifest)
    ba1.validate_successor(ba0_with_manifest)
    assert ba1.own(0).get("retained_manifest_cid") == b"\x01\x55\x12\x20" + b"\xab" * 32
    assert ba1.blocks_for(p2, 1) == (1,)
    assert ba1.own(1)["term"] == 2
