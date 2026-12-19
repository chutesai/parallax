"""Failing-first tests for Item 5 (Scale & Abuse):
- O(1) indexed capacity counting live sessions with reclaim on pending-join lapse (M1, M2)
- Separate revocation priority lane & rate buckets; 429 RATE_LIMITED propagation (M3)
- High-throughput admission with zero per-admit full-store scans."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from mesh.control import open_admission as OA, schema as S, validator_admission_service as VAS
from mesh.wire import ids


class _CountingMemRow:
    def __init__(self, key: str, value: bytes, mod_rev: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_rev
        self.create_revision = mod_rev
        self.version = 1
        self.lease = 0


class _CountingMemStore:
    def __init__(self):
        self._data: dict[str, _CountingMemRow] = {}
        self._rev = 1
        self.prefix_scans = 0
        self.gets = 0
        self._lock = threading.Lock()

    def get(self, key: str, *, revision=None):
        with self._lock:
            self.gets += 1
            return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        with self._lock:
            self.gets += len(keys)
            return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: str, *, revision=None):
        with self._lock:
            self.prefix_scans += 1
            return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        with self._lock:
            self._rev += 1
            self._data[key] = _CountingMemRow(key, bytes(value), self._rev)
            return self._rev

    def txn(self, cmps, ops):
        with self._lock:
            self._rev += 1
            for op in ops:
                self._data[op.key] = _CountingMemRow(op.key, bytes(op.value), self._rev)
            rev = self._rev

        class _Res:
            succeeded = True
            revision = rev

        return _Res()


def _make_ro(*, max_nodes: int = 1024):
    vseeds = {f"val-{i:02d}": bytes([0x51 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
    op_seed = bytes([0x79]) * 32
    ro = {
        "v": 3,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 600_000,
            "max_record_ttl_ms": 3_600_000,
            "require_attestation": False,
            "max_nodes": max_nodes,
            "allow_zero_learners": True,
            "revocation_operator_pubkeys": [OA.public_from_seed(op_seed)],
            "coordinator_pubkeys": [OA.public_from_seed(bytes([0x55]) * 32)],
        },
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    return ro, vseeds, op_seed


def _http_post(url: str, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_item5_capacity_reclaims_unjoined_slots_on_lapse_and_avoids_per_admit_scans():
    ro, vseeds, _ = _make_ro(max_nodes=2)
    store = _CountingMemStore()
    part = S.Partition(ro["run_id"], "members")
    now_box = [int(time.time() * 1000)]

    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
            clock=lambda: now_box[0], pending_join_ttl_ms=5_000,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        clock=lambda: now_box[0], pending_join_ttl_ms=5_000,
        rate_limit_per_source_s=200.0, rate_limit_burst=200,
        coordinator_seed=bytes([0x55]) * 32,
    )
    try:
        for i in range(2):
            seed = (i + 1).to_bytes(32, "big")
            req = OA.build_admission_request(
                run_object=ro, node_seed=seed, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
            )
            res = coord.admit(admission_request_raw=req, source_key=f"src-{i}")
            assert res["ok"] is True

        # 3rd node refused while holds are active (2/2)
        seed3 = (3).to_bytes(32, "big")
        req3 = OA.build_admission_request(
            run_object=ro, node_seed=seed3, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
        )
        with pytest.raises(Exception) as ei:
            coord.admit(admission_request_raw=req3, source_key="src-3")
        assert "CAPACITY" in str(ei.value)

        # Advance clock past pending_join_ttl_ms (neither node 1 nor 2 opened a live session in part/)
        # -> slots MUST be reclaimed automatically!
        now_box[0] += 6_000
        req3_fresh = OA.build_admission_request(
            run_object=ro, node_seed=seed3, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
        )
        res3 = coord.admit(admission_request_raw=req3_fresh, source_key="src-3")
        assert res3["ok"] is True
    finally:
        for s in signers:
            s.shutdown()
            s.server_close()


def test_item5_revocation_priority_lane_and_rate_limit_429_propagation():
    ro, vseeds, op_seed = _make_ro(max_nodes=64)
    store = _CountingMemStore()
    part = S.Partition(ro["run_id"], "members")

    # Tight signer admit rate limit (burst=2) to verify 429 propagation AND isolated revoke bucket!
    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
            admit_rate_per_source_s=0.1, admit_rate_burst=1,
            revoke_rate_per_source_s=100.0, revoke_rate_burst=100,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=500.0, rate_limit_burst=500,
        coordinator_seed=bytes([0x55]) * 32,
    )
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"
    try:
        # 1st admit from source succeeds (uses burst=1 on signers)
        s1 = bytes([0xC1]) * 32
        p1 = ids.participant_id(OA.public_from_seed(s1))
        r1 = OA.build_admission_request(run_object=ro, node_seed=s1, capacity_class="spark-gb10-128")
        c1, b1 = _http_post(coord_url, "/admit", {"admission_request_b64": base64.b64encode(r1).decode("ascii")})
        assert c1 == 200 and b1["ok"] is True, b1

        # 2nd admit from SAME source exhausts signer admit bucket -> MUST return HTTP 429 RATE_LIMITED (not 403 REFUSED_SIGNATURE)!
        s2 = bytes([0xC2]) * 32
        r2 = OA.build_admission_request(run_object=ro, node_seed=s2, capacity_class="spark-gb10-128")
        c2, b2 = _http_post(coord_url, "/admit", {"admission_request_b64": base64.b64encode(r2).decode("ascii")})
        assert c2 == 429 and b2.get("status") == "RATE_LIMITED", (c2, b2)

        # Revocation from the SAME source STILL SUCCEEDS immediately via dedicated revoke bucket!
        rev_req = OA.build_revocation_request(
            run_object=ro, participant_id=p1, reason="priority-lane-test", operator_seed=op_seed,
        )
        t0 = time.monotonic()
        c3, b3 = _http_post(coord_url, "/revoke", {"revoke_request_b64": base64.b64encode(rev_req).decode("ascii")})
        dt = time.monotonic() - t0
        assert c3 == 200 and b3["ok"] is True, (c3, b3)
        assert dt < 2.0
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for s in signers:
            s.shutdown()
            s.server_close()


def test_item5_indexed_admit_throughput_200_nodes_o1_scans():
    ro, vseeds, _ = _make_ro(max_nodes=512)
    store = _CountingMemStore()
    part = S.Partition(ro["run_id"], "members")

    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
            admit_rate_per_source_s=500.0, admit_rate_burst=500,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=500.0, rate_limit_burst=500,
        coordinator_seed=bytes([0x55]) * 32,
    )
    try:
        t0 = time.monotonic()
        n = 128
        for i in range(n):
            seed = (0x1000 + i).to_bytes(32, "big")
            req = OA.build_admission_request(run_object=ro, node_seed=seed, capacity_class="spark-gb10-128")
            res = coord.admit(admission_request_raw=req, source_key=f"host-{i}")
            assert res["ok"] is True
        dt = time.monotonic() - t0
        # Prefix scans must NOT be O(N) per admit (previously 3*N = 384+ scans!)
        assert store.prefix_scans <= 20, f"expected O(1) indexed scans, got {store.prefix_scans}"
        assert dt < 15.0, f"128 admissions took {dt:.2f}s (too slow for 1024/60s target)"
    finally:
        for s in signers:
            s.shutdown()
            s.server_close()


def test_item5_members_join_and_key_directory_o1_no_part_scan_or_log_head_cas():
    """DynJoin and ControlKeyDirectory must reuse incremental OpenAdmissionStoreReader,
    avoid O(N) part/ scans when signed log head is below cap, and avoid hot KEY_LOG_HEAD CAS."""
    from types import SimpleNamespace
    from mesh.control import members as M, members_service as MS, validator_admission_service as VAS
    from mesh.wire import ids

    ro, vseeds, _op_seed = _make_ro(max_nodes=100)
    ro["open_admission"]["class_limits"] = {"spark-gb10-128": 100}
    store = _CountingMemStore()
    part = S.Partition(ro["run_id"], "members")
    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
            admit_rate_per_source_s=500.0, admit_rate_burst=500,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=500.0, rate_limit_burst=500,
        coordinator_seed=bytes([0x55]) * 32,
    )
    try:
        admitted = []
        for i in range(40):
            seed = (0x2000 + i).to_bytes(32, "big")
            pub = OA.public_from_seed(seed)
            pid = ids.participant_id(pub)
            req = OA.build_admission_request(run_object=ro, node_seed=seed, capacity_class="spark-gb10-128")
            res = coord.admit(admission_request_raw=req, source_key=f"h-{i}")
            assert res["ok"] is True
            admitted.append((pid, pub))

        # Reset store scan counters and run 40 DynJoin admission+limit checks on Members
        store.prefix_scans = 0
        get_calls_before = 0
        orig_get_many = store.get_many
        log_fetches = {"count": 0}

        def _counting_get_many(keys, *, revision=None):
            log_fetches["count"] += sum(1 for k in keys if OA.PREFIX_LOG_ENTRY in k)
            return orig_get_many(keys, revision=revision)

        store.get_many = _counting_get_many

        members = object.__new__(M.Members)
        members.store = store
        members.p = part

        class _FakeTx:
            def __init__(self):
                self.row_keys = []

            def row(self, k, v):
                self.row_keys.append(k)
                return self

        now_ms = int(time.time() * 1000)
        for pid, pub in admitted:
            tx = _FakeTx()
            fake_r = SimpleNamespace(revision=store._rev, get=lambda k: store.get(part.key(k))[0])
            members._verify_open_admission(
                tx, fake_r, ro, node_pubkey=pub, capacity_class="spark-gb10-128", incarnation=1, now_ms=now_ms,
            )
            members._enforce_open_admission_join_limits(
                tx, fake_r, ro, pid=pid, capacity_class="spark-gb10-128",
            )
            # Must NOT compare hot single-key KEY_LOG_HEAD in DynJoin CAS
            assert OA.KEY_LOG_HEAD not in tx.row_keys, "DynJoin must not CAS-compare hot KEY_LOG_HEAD"

        assert store.prefix_scans == 0, f"expected 0 part/ prefix scans below cap, got {store.prefix_scans}"
        # Incremental reader fetches the 40 log entries ONCE, not 40*2*40 = 3200 times!
        assert log_fetches["count"] <= 50, f"expected incremental log reads <= 50, got {log_fetches['count']}"

        # Also verify ControlKeyDirectory reuses its cached OpenAdmissionStoreReader (no cold log replay per lookup)
        binding = {
            "v": 1,
            "run_genesis_id": ro["run_genesis_id"],
            "run_id": ro["run_id"],
            "lineage_id": ro["lineage_id"],
        }
        store.put(part.key("lineage"), S.LINEAGE_BINDING.encode(binding))
        for pid, pub in admitted[:5]:
            pdoc = {
                "v": 1, "participant_id": pid, "node_pubkey": pub, "incarnation": 1, "term": 1,
                "status": "live", "launch_generation": 1, "launch_nonce_digest": ids.sha256(b"n"),
                "token_id": "0" * 32, "capacity_class": "spark-gb10-128", "package_digest": ids.sha256(b"p"),
                "composer_base": 0, "composer_count": 1, "owner_eligibility": False, "admitted_unix_ms": now_ms,
            }
            ptdoc = {
                "v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1, "term": 1,
                "status": "live", "source_generation": 1, "source_revision": 1, "source_digest": ids.sha256(b"s"),
                "role": "participant", "effect_scope": "member",
            }
            store.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(pdoc))
            store.put(part.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(ptdoc))
        kd = MS.ControlKeyDirectory(store, part, binding=binding, run_object=ro)
        log_fetches["count"] = 0
        for _ in range(10):
            for pid, _pub in admitted[:5]:
                ent = kd.lookup(pid, 1)
                assert ent is not None and ent.live is True and ent.fenced is False
        # 50 lookups on 40-entry log: cached reader fetches 40 entries ONCE (<=50), not 50*2*40=4000!
        assert log_fetches["count"] <= 50, f"ControlKeyDirectory replayed log: {log_fetches['count']} fetches"
    finally:
        for s in signers:
            s.shutdown()
            s.server_close()
