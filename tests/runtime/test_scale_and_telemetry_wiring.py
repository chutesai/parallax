"""Failing-first tests for:
1. Wiring relay-observed promotion telemetry (server.py + grants.py) gated on ownership_epochs.
2. Item 6 Scale Fix A: metadata-only paged EVL block digest (no 64 MiB payload cap),
   refusal on truncation, and refusal when validator has no relay endpoints.
3. Item 6 Scale Fix B: incremental epoch-chain verification checkpointing (O(1) steady-state
   store reads) and cached admission verification for 1,024-node validator ticks.
"""
from __future__ import annotations

import hashlib
import threading
import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_planner import (
    RELAY_OBS_PREFIX,
    record_relay_observation,
)
from mesh.wire import cbor, ids


def _mk_key(tag: str) -> tuple[bytes, bytes, str]:
    seed = hashlib.sha256(f"scale-tel-{tag}".encode()).digest()
    pub = bytes(SigningKey(seed).verify_key)
    return seed, pub, ids.participant_id(pub)


class _CountingMemRow:
    def __init__(self, key: str, value: bytes, rev: int):
        self.key = key
        self.value = value
        self.mod_revision = rev
        self.create_revision = rev
        self.version = 1
        self.lease = 0


class _CountingMemStore:
    def __init__(self):
        self._kv: dict[str, _CountingMemRow] = {}
        self._rev = 1
        self.get_calls: list[str] = []
        self.put_calls: list[str] = []

    def get(self, key: str, revision=None):
        self.get_calls.append(key)
        return self._kv.get(key), self._rev

    def put(self, key: str, value: bytes):
        self._rev += 1
        self.put_calls.append(key)
        self._kv[key] = _CountingMemRow(key, bytes(value), self._rev)
        return self._rev

    def range_prefix(self, prefix: str, revision=None):
        return [r for k, r in sorted(self._kv.items()) if k.startswith(prefix)], self._rev

    def txn(self, compares, successes, failures=()):
        tuple_mode = any(isinstance(op, tuple) for op in successes) or any(isinstance(c, tuple) for c in compares)
        for cmp_op in compares:
            kind = getattr(cmp_op, "kind", None) if not isinstance(cmp_op, tuple) else cmp_op[0]
            key = getattr(cmp_op, "key", None) if not isinstance(cmp_op, tuple) else cmp_op[1]
            row = self._kv.get(key)
            if kind == "absent" and row is not None:
                return (False, self._rev) if tuple_mode else SimpleNamespace(succeeded=False, revision=self._rev)
            if kind == "value":
                expected = getattr(cmp_op, "value", None) if not isinstance(cmp_op, tuple) else cmp_op[2]
                if row is None or row.value != expected:
                    return (False, self._rev) if tuple_mode else SimpleNamespace(succeeded=False, revision=self._rev)
        self._rev += 1
        for op in successes:
            if isinstance(op, tuple):
                op_kind, op_key, op_val = op[0], op[1], op[2]
            else:
                op_kind = getattr(op, "kind", "put")
                op_key = op.key
                op_val = op.value
            if op_kind == "put":
                self.put_calls.append(op_key)
                self._kv[op_key] = _CountingMemRow(op_key, bytes(op_val), self._rev)
        return (True, self._rev) if tuple_mode else SimpleNamespace(succeeded=True, revision=self._rev)


def test_relay_observation_merge_and_server_wiring_gated_on_selector():
    """Relay _note_relay_observed_transfer persists merged telemetry to members/0/relay-obs/<pid>
    ONLY when ownership_epochs.enabled=True, and is a no-op when selector is off.
    """
    from mesh.runtime.backbone.server import BackboneServicer

    _, vp0, _ = _mk_key("obs-v0")
    _, vp1, _ = _mk_key("obs-v1")
    _, _, pid = _mk_key("obs-learner")
    run_id = "77" * 16
    base_ro = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": run_id,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "geometry": {"layers": 1, "experts": 4, "B": 2, "slots": 4},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"v": 1, "run_id": run_id, "relays": ["127.0.0.1:1"], "expert_lane": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": "val-0", "pubkey": vp0},
                {"validator_id": "val-1", "pubkey": vp1},
            ],
        },
    }
    store = _CountingMemStore()
    srv = BackboneServicer.__new__(BackboneServicer)
    srv._runs_lock = threading.RLock()
    srv._metrics = {}
    srv._metrics_lock = threading.Lock()
    srv.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=dict(base_ro), store=store))
    )

    # Selector OFF -> must write nothing to store.
    srv._note_relay_observed_transfer(
        run_id, participant_id=pid, incarnation=1, nbytes=2_000_000, elapsed_s=0.1, grants_delta=1, force_flush=True
    )
    assert store.put_calls == []

    # Selector ON -> merges bytes/s, grants, session_opened_ms, and flap_count (on inc bump).
    ro_on = dict(base_ro, ownership_epochs={"v": 1, "enabled": True})
    srv.dyn_dispatcher.context.relay_runtime.ro = ro_on
    srv._note_relay_observed_transfer(
        run_id, participant_id=pid, incarnation=1, nbytes=2_000_000, elapsed_s=0.1, grants_delta=1, force_flush=True
    )
    srv._note_relay_observed_transfer(
        run_id, participant_id=pid, incarnation=2, nbytes=4_000_000, elapsed_s=0.1, grants_delta=2, force_flush=True
    )
    mpart = S.Partition(run_id, "members")
    row, _ = store.get(mpart.key(f"{RELAY_OBS_PREFIX}{pid}"))
    assert row is not None
    doc = cbor.decode(row.value)
    assert doc["participant_id"] == pid
    assert doc["incarnation"] == 2
    assert doc["completed_grants"] == 3
    assert doc["measured_bytes_per_s"] >= 20_000_000
    assert doc["flap_count"] == 1

    # Direct record_relay_observation preserves monotonic grants from grant authority + relay.
    record_relay_observation(
        store,
        ro_on,
        participant_id=pid,
        incarnation=2,
        completed_grants_delta=2,
        measured_bytes_per_s=0.0,
        observed_unix_ms=int(time.time() * 1000),
        relay_id="grants",
    )
    row2, _ = store.get(mpart.key(f"{RELAY_OBS_PREFIX}{pid}"))
    doc2 = cbor.decode(row2.value)
    assert doc2["completed_grants"] == 5
    assert doc2["measured_bytes_per_s"] >= 20_000_000


def test_scale_fix_a_metadata_only_paged_digest_and_truncation_and_missing_relay_refusal(monkeypatch):
    """Item 6 Scale Fix A:
    1. SyncExperts with x-mesh-evl-metadata-only=1 serves paged (wire_key, version, checksum)
       with 0 payload bytes across multiple pages (works for 1,920+ experts regardless of 64 MiB cap).
    2. Truncated listing without cursor progress raises DynError (never hashes a partial block).
    3. Validator with empty relay_endpoints refuses failover digest / proposal instead of
       signing an empty-block digest.
    """
    from mesh.runtime.ownership_handoff import evl_block_snapshot_digest
    from mesh.control.ownership_validator import (
        OwnershipValidatorNode,
        query_relay_evl_block_digest,
    )
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.server import BackboneServicer
    from mesh.runtime.owner_assignment import BlockGeometry
    from mesh.wire.status import DynError

    # Build a 128-block launch-like geometry (20 layers x 96 experts = 1,920 experts, B=128)
    slots = tuple(((l * 96 + e) % 128, l, e) for l in range(20) for e in range(96))
    geom = BlockGeometry(slots, 1, 2)
    full_tail = {
        f"moe{l}.expert{e}": (l * 100 + e + 1, f"{(l * 96 + e):016x}")
        for l in range(20)
        for e in range(96)
    }

    class _FakeLog:
        def last_lsn(self):
            return 1920

        def keys_known(self):
            return len(full_tail)

        def root(self):
            return "root-1920"

        def tail(self):
            return dict(full_tail)

        def plan(self, *a, **kw):
            raise AssertionError("metadata-only SyncExperts must NEVER call log.plan() or read payloads!")

    srv = BackboneServicer.__new__(BackboneServicer)
    srv._runs = {"run-1920": SimpleNamespace(world_size=2, run_id="run-1920")}
    srv._runs_lock = threading.RLock()
    srv._metrics = {}
    srv._metrics_lock = threading.Lock()
    srv._record = lambda name, delta=1: srv._metrics.__setitem__(name, srv._metrics.get(name, 0) + delta)
    srv._require_signed_publication = lambda _ctx: None
    srv._require_evl_enabled = lambda _ctx: None
    srv._run = lambda rid: srv._runs[rid]
    srv._evl_for = lambda _rid: _FakeLog()

    class _FakeCtx:
        def __init__(self, md):
            self._md = list(md or ())

        def invocation_metadata(self):
            return self._md

        def abort(self, code, msg):
            raise RuntimeError(f"aborted {code}: {msg}")

    pages_seen = 0
    total_payload_bytes = 0

    class _Stub:
        def __init__(self, _ch):
            pass

        def SyncExperts(self, req, timeout=10.0, metadata=None):
            nonlocal pages_seen, total_payload_bytes
            pages_seen += 1
            for resp in srv.SyncExperts(req, _FakeCtx(metadata)):
                for it in resp.items:
                    total_payload_bytes += len(it.payload)
                yield resp

    class _FakeCh:
        def close(self):
            pass

    import grpc
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc

    monkeypatch.setattr(grpc, "insecure_channel", lambda *_a, **_kw: _FakeCh())
    monkeypatch.setattr(pb_grpc, "BackboneStub", _Stub)

    # Query with page_limit=512 -> 1920 keys takes 4 pages, 0 payload bytes, exact digest match!
    got_digest = query_relay_evl_block_digest(
        "127.0.0.1:9500", "run-1920", geom, block=7, page_limit=512
    )
    expected_entries = {
        (l, e): (l * 100 + e + 1, f"{(l * 96 + e):016x}")
        for l in range(20)
        for e in range(96)
    }
    assert got_digest == evl_block_snapshot_digest(expected_entries, geom, 7)
    assert pages_seen == 4
    assert total_payload_bytes == 0

    # 2. Truncated relay response without progress MUST raise DynError (never return partial digest).
    class _TruncStub:
        def __init__(self, _ch):
            pass

        def SyncExperts(self, req, timeout=10.0, metadata=None):
            yield pb.SyncExpertsResponse(header=True, relay_root="r")
            yield pb.SyncExpertsResponse(
                items=[
                    pb.ServeItem(
                        wire_key="moe0.expert0",
                        kind="keyframe",
                        new_version=1,
                        new_checksum="aa",
                    )
                ]
            )
            yield pb.SyncExpertsResponse(done=True, truncated=True, total_bytes=0)

    monkeypatch.setattr(pb_grpc, "BackboneStub", _TruncStub)
    with pytest.raises(DynError):
        query_relay_evl_block_digest("127.0.0.1:9500", "run-1920", geom, block=0, page_limit=512)

    # 3. Validator with NO relay endpoints MUST refuse closed on _get_evl_digest (never sign empty digest).
    vs0, vp0, _ = _mk_key("val-norelay-0")
    vs1, vp1, _ = _mk_key("val-norelay-1")
    ro = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "geometry": {"layers": 2, "experts": 4, "B": 2, "slots": 8},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": "val-0", "pubkey": vp0},
                {"validator_id": "val-1", "pubkey": vp1},
            ],
        },
    }
    vnode = OwnershipValidatorNode(
        validator_id="val-0",
        seed=vs0,
        store=_CountingMemStore(),
        run_object=ro,
        relay_endpoints=(),
    )
    with pytest.raises(DynError):
        vnode._get_evl_digest(0)


def test_scale_fix_b_epoch_chain_checkpoint_is_o1_and_catches_tampering():
    """Item 6 Scale Fix B (part 1): read_verified_epoch_chain checkpoints verified chains so
    repeat ticks/grant allocations do 1 store read (O(1)) instead of re-verifying from epoch 0,
    incremental advances verify only new epochs, and rollback/fork is caught immediately.
    """
    from mesh.control.ownership_epoch import (
        EPOCH_LATEST_KEY,
        GENESIS_PREV_EPOCH_DIGEST,
        ZERO_STATE_DIGEST,
        clear_epoch_chain_checkpoints,
        publish_ownership_epoch,
        read_verified_epoch_chain,
        sign_ownership_epoch,
        verify_ownership_epoch,
    )
    from mesh.wire.status import DynError

    clear_epoch_chain_checkpoints()
    vs0, vp0, _ = _mk_key("ckpt-v0")
    vs1, vp1, _ = _mk_key("ckpt-v1")
    run_id = "88" * 16
    ro = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": run_id,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "geometry": {"layers": 1, "experts": 2, "B": 2, "slots": 2},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": "val-0", "pubkey": vp0},
                {"validator_id": "val-1", "pubkey": vp1},
            ],
        },
    }
    store = _CountingMemStore()
    prev_digest = GENESIS_PREV_EPOCH_DIGEST
    signed_by_ep: dict[int, bytes] = {}
    for ep in range(10):
        body = {
            "v": 1,
            "run_genesis_id": ro["run_genesis_id"],
            "run_id": run_id,
            "lineage_id": ro["lineage_id"],
            "epoch": ep,
            "prev_epoch_digest": prev_digest,
            "effective_head_seq": ep,
            "created_unix_ms": 1000 + ep,
            "blocks": [
                {
                    "block": b,
                    "writer_pid": "",
                    "writer_inc": 0,
                    "writer_composer_id": 0,
                    "term": 1,
                    "state": "FROZEN",
                    "standbys": [],
                    "handoff_mode": "genesis" if ep == 0 else "retain",
                    "handoff_state_digest": ZERO_STATE_DIGEST,
                }
                for b in range(2)
            ],
            "composer_map": [],
        }
        raw = sign_ownership_epoch(body, [("val-0", vs0), ("val-1", vs1)])
        signed_by_ep[ep] = raw
        publish_ownership_epoch(store, ro, raw)
        prev_digest = verify_ownership_epoch(raw, ro).body_digest

    # Cold read verifies 0..9
    store.get_calls.clear()
    chain1, _ = read_verified_epoch_chain(store, ro)
    assert len(chain1) == 10
    assert len(store.get_calls) >= 10

    # Steady-state warm read: MUST make only 1 store.get (epoch/latest)!
    store.get_calls.clear()
    chain2, _ = read_verified_epoch_chain(store, ro)
    assert len(chain2) == 10
    assert len(store.get_calls) == 1, f"expected 1 O(1) get call, got {len(store.get_calls)}"

    # Publish epoch 10: incremental read MUST fetch only epoch/latest + epoch/10 (2 reads, not 12)!
    body10 = {
        "v": 1,
        "run_genesis_id": ro["run_genesis_id"],
        "run_id": run_id,
        "lineage_id": ro["lineage_id"],
        "epoch": 10,
        "prev_epoch_digest": prev_digest,
        "effective_head_seq": 10,
        "created_unix_ms": 1010,
        "blocks": [
            {
                "block": b,
                "writer_pid": "",
                "writer_inc": 0,
                "writer_composer_id": 0,
                "term": 1,
                "state": "FROZEN",
                "standbys": [],
                "handoff_mode": "retain",
                "handoff_state_digest": ZERO_STATE_DIGEST,
            }
            for b in range(2)
        ],
        "composer_map": [],
    }
    publish_ownership_epoch(store, ro, sign_ownership_epoch(body10, [("val-0", vs0), ("val-1", vs1)]))
    store.get_calls.clear()
    chain3, _ = read_verified_epoch_chain(store, ro)
    assert len(chain3) == 11 and chain3[-1].epoch == 10
    assert len(store.get_calls) <= 2, f"expected <=2 incremental get calls, got {len(store.get_calls)}"

    # Rollback tampering (reverting epoch/latest to epoch 8) MUST raise DynError immediately!
    part = S.Partition(run_id, "ownership")
    store.put(part.key(EPOCH_LATEST_KEY), signed_by_ep[8])
    with pytest.raises(DynError):
        read_verified_epoch_chain(store, ro)


def test_scale_fix_b_1024_node_candidate_scan_uses_bulk_prefix_and_cached_admission_verify():
    """Item 6 Scale Fix B (part 2): candidates_from_control_store scans open-admit/ and
    open-revoke/ in bulk (0 per-participant store.get calls) and caches verified admission
    signatures while still checking expiry and revocation on every tick.
    """
    from mesh.control import learner_tier as LT
    from mesh.control.ownership_planner import candidates_from_control_store

    vs0, vp0, _ = _mk_key("scan-v0")
    vs1, vp1, _ = _mk_key("scan-v1")
    run_id = "99" * 16
    now_ms = int(time.time() * 1000)
    validators = [{"validator_id": "val-0", "pubkey": vp0}, {"validator_id": "val-1", "pubkey": vp1}]
    ro = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": run_id,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "allowed_capacity_classes": ["spark-gb10-128"],
        "geometry": {"layers": 20, "experts": 96, "B": 128, "slots": 1920},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {"v": 1, "threshold": 2, "validators": validators},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 300_000,
            "max_record_ttl_ms": 600_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    store = _CountingMemStore()
    oa_reader = OA.OpenAdmissionStoreReader(store, ro)
    mpart = S.Partition(run_id, "members")

    # Seed 256 learner-tier participants (fast enough for unit test, proves O(1) gets and cache speedup).
    pids: list[str] = []
    for i in range(256):
        _, pub, pid = _mk_key(f"n1k-{i}")
        pids.append(pid)
        raw_adm = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms - 60_000,
            expires_at_ms=now_ms + 300_000,
            attestation_digest=b"\x00" * 32,
            validator_seeds={"val-0": vs0, "val-1": vs1},
        )
        oa_reader.put_admission_record(raw_adm, pid, now_ms=now_ms)
        store.put(
            mpart.key(f"{LT.PREFIX_LEARNER_SESSION}/{pid}"),
            cbor.encode(
                {
                    "v": 1,
                    "participant_id": pid,
                    "incarnation": 1,
                    "opened_unix_ms": now_ms - 60_000,
                    "relay_peer_id": b"\x01" * 32,
                }
            ),
        )

    store.get_calls.clear()
    live1, dead1, _ = candidates_from_control_store(store, ro, now_ms=now_ms)
    assert len(live1) == 256 and len(dead1) == 0
    assert len(store.get_calls) == 0, f"expected 0 per-node store.get calls, got {len(store.get_calls)}"

    # Second tick hits verified admission cache -> should be < 50ms for 256 nodes!
    t0 = time.perf_counter()
    live2, _, _ = candidates_from_control_store(store, ro, now_ms=now_ms + 500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(live2) == 256
    assert elapsed_ms < 100.0, f"cached 256-node tick took too long: {elapsed_ms:.1f} ms"

    # Revoke pids[0]: next tick MUST exclude it immediately!
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pids[0],
        min_incarnation=1,
        revoked_at_ms=now_ms + 1_000,
        reason="scale-revoke-check",
        validator_seeds={"val-0": vs0, "val-1": vs1},
    )
    oa_reader.put_revocation_record(rev_raw, pids[0])
    live3, dead3, info3 = candidates_from_control_store(store, ro, now_ms=now_ms + 1_000)
    assert len(live3) == 255
    assert pids[0] in dead3
    assert info3[pids[0]]["reason"] == "revoked"
