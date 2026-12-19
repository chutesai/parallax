"""Failing-first tests for M3: sealed max_nodes/class_limits enforcement & distributed validator admission service."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA, schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_rev: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_rev
        self.create_revision = mod_rev
        self.version = 1
        self.lease = 0


class _MemStore:
    def __init__(self):
        self._data: dict[str, _MemRow] = {}
        self._rev = 1
        self._lock = threading.Lock()

    def get(self, key: str, *, revision=None):
        with self._lock:
            return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        with self._lock:
            return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: str, *, revision=None):
        with self._lock:
            return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        with self._lock:
            self._rev += 1
            self._data[key] = _MemRow(key, value, self._rev)
            return self._rev

    def txn(self, cmps, ops):
        # The admission log commit is fenced on the head row; honour the two compare forms it uses.
        with self._lock:
            for c in cmps:
                cur = self._data.get(c.key)
                if c.target == "VERSION":
                    ok = (cur is None) == (int(c.value) == 0)
                else:
                    ok = cur is not None and bytes(cur.value) == bytes(c.value)
                if not ok:
                    class _No:
                        succeeded = False
                        revision = self._rev
                    return _No()
            self._rev += 1
            for op in ops:
                self._data[op.key] = _MemRow(op.key, bytes(op.value), self._rev)

            class _Res:
                succeeded = True
                revision = self._rev
            return _Res()


def _make_ro_and_table(*, max_nodes: int = 3, class_limits: dict[str, int] | None = None):
    from mesh.runtime.capability import SPARK_FLEX_RECIPE

    vseeds = {f"val-{i:02d}": bytes([0x70 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    shape_cid = ids.cid(b"shape-m3")
    oa_cfg = {
        "v": 1,
        "enabled": True,
        "allow_zero_learners": True,
        "validators": ventries,
        "quorum_threshold": 2,
        "require_attestation": False,
        "max_nodes": max_nodes,
        "coordinator_pubkeys": [OA.public_from_seed(bytes([0x55]) * 32)],
    }
    if class_limits is not None:
        oa_cfg["class_limits"] = dict(class_limits)
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "execution_profile": "production",
        "rank_count": 1,
        "max_nodes": max_nodes,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "model": {"shape_id": "fine3_f7168_k10", "shape_cid": shape_cid, "sequence_length": 4096},
        "open_admission": oa_cfg,
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    spark_row = {
        "hardware_cid": ids.cid(b"hw-s"),
        "benchmark_cid": ids.cid(b"bm-s"),
        "measured_tokens_per_s": 1000,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 100,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "block_cap_1x": 0,
        "block_cap_2x": 0,
        "grant_token_cap": 262144,
        "owner_eligible": False,
        "execution_recipe_id": SPARK_FLEX_RECIPE,
    }
    mac_row = {
        "hardware_cid": ids.cid(b"hw-m"),
        "benchmark_cid": ids.cid(b"bm-m"),
        "measured_tokens_per_s": 500,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 10,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "block_cap_1x": 0,
        "block_cap_2x": 0,
        "grant_token_cap": 262144,
        "owner_eligible": False,
    }
    table = {
        "v": 4,
        "execution_profile": "production",
        "shape_cid": shape_cid,
        "classes": {"spark-gb10-128": spark_row, "m5max-128": mac_row},
        "subjects": [],
    }
    return ro, table, vseeds


def test_m3_kit_parser_accepts_max_nodes_and_class_limits():
    from ops.launch.fine3 import launch_common as lc

    parser = lc._build_arg_parser()
    args = parser.parse_args([
        "prepare",
        "--work-dir", "/tmp/w",
        "--open-admission-validators", "3",
        "--open-admission-quorum", "2",
        "--open-admission-max-nodes", "50",
        "--open-admission-class-limits", "spark-gb10-128=30,m5max-128=20",
    ])
    assert args.open_admission_max_nodes == 50
    assert lc._parse_class_limits(args.open_admission_class_limits) == {"spark-gb10-128": 30, "m5max-128": 20}


def test_m3_distributed_validator_service_quorum_limits_and_pop():
    from mesh.control import validator_admission_service as VAS

    ro, table, vseeds = _make_ro_and_table(max_nodes=2, class_limits={"spark-gb10-128": 1, "m5max-128": 2})
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")

    # Spin up 3 INDEPENDENT validator signer servers; each holds ONLY its own Ed25519 seed!
    signers = []
    urls = []
    for vid, seed in sorted(vseeds.items()):
        srv = VAS.start_validator_signer_server(
            host="127.0.0.1",
            port=0,
            validator_id=vid,
            validator_seed=seed,
            run_object=ro,
            store=store,
            partition=part,
        )
        signers.append(srv)
        urls.append(f"http://127.0.0.1:{srv.server_port}")

    # Coordinator holds ZERO validator seeds!
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro,
        capability_table=table,
        store=store,
        validator_urls=urls,
        partition=part,
        rate_limit_per_source_s=100.0,
        rate_limit_burst=20,
        coordinator_seed=bytes([0x55]) * 32,
    )
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"

    def _post(path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{coord_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        # 1. Forged / missing proof-of-possession request MUST be refused!
        code, body = _post("/admit", {"node_pubkey_hex": "00" * 32, "capacity_class": "spark-gb10-128"})
        assert code == 403 and body["ok"] is False

        # 2. Valid PoP request for spark-1 with all 3 validators up -> ADMITTED!
        s1_seed = bytes([0x91]) * 32
        s1_pub = OA.public_from_seed(s1_seed)
        s1_req = OA.build_admission_request(
            run_object=ro, node_seed=s1_seed, capacity_class="spark-gb10-128"
        )
        code, body = _post("/admit", {
            "admission_request_b64": base64.b64encode(s1_req).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body
        reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
        rec1, _ = reader.verify_participant(ids.participant_id(s1_pub), 1, node_pubkey=s1_pub)
        assert rec1["capacity_class"] == "spark-gb10-128"

        # 3. Second spark-gb10-128 exceeds class_limits['spark-gb10-128']=1 -> REFUSED_CAPACITY!
        s2_seed = bytes([0x92]) * 32
        s2_req = OA.build_admission_request(
            run_object=ro, node_seed=s2_seed, capacity_class="spark-gb10-128"
        )
        code, body = _post("/admit", {
            "admission_request_b64": base64.b64encode(s2_req).decode("ascii"),
        })
        assert code == 403 and body["status"] == "REFUSED_CAPACITY", body

        # 4. Shut down 1 of 3 validators (val-02 down) -> 2 of 3 STILL ADMITS m5max-128!
        signers[2].shutdown()
        signers[2].server_close()

        m1_seed = bytes([0x93]) * 32
        m1_pub = OA.public_from_seed(m1_seed)
        m1_req = OA.build_admission_request(
            run_object=ro, node_seed=m1_seed, capacity_class="m5max-128"
        )
        code, body = _post("/admit", {
            "admission_request_b64": base64.b64encode(m1_req).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body
        rec_m1, _ = reader.verify_participant(ids.participant_id(m1_pub), 1, node_pubkey=m1_pub)
        assert rec_m1["capacity_class"] == "m5max-128"

        # 5. Third node exceeds max_nodes=2 -> REFUSED_CAPACITY!
        m2_seed = bytes([0x94]) * 32
        m2_req = OA.build_admission_request(
            run_object=ro, node_seed=m2_seed, capacity_class="m5max-128"
        )
        code, body = _post("/admit", {
            "admission_request_b64": base64.b64encode(m2_req).decode("ascii"),
        })
        assert code == 403 and body["status"] == "REFUSED_CAPACITY", body

        # 6. Revoke m1 with 2 of 3 validators up using signed validator-quorum revocation request -> succeeds and frees slot!
        rev_req = OA.build_revocation_request(
            run_object=ro,
            participant_id=ids.participant_id(m1_pub),
            reason="m3-test-revoke",
            validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
        )
        code, body = _post("/revoke", {
            "revoke_request_b64": base64.b64encode(rev_req).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body
        assert reader.is_revoked(ids.participant_id(m1_pub), 1) is True

        # 7. Shut down 2nd validator (only 1 of 3 up) -> CANNOT ADMIT (1 < 2)!
        signers[1].shutdown()
        signers[1].server_close()

        m3_seed = bytes([0x95]) * 32
        m3_req = OA.build_admission_request(
            run_object=ro, node_seed=m3_seed, capacity_class="m5max-128"
        )
        code, body = _post("/admit", {
            "admission_request_b64": base64.b64encode(m3_req).decode("ascii"),
        })
        assert code in (403, 503) and body["ok"] is False, body
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for srv in signers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


def test_m3_rate_limiter_and_join_transaction_limits():
    from mesh.control import members as M, txn as T, validator_admission_service as VAS

    limiter = VAS.TokenBucketRateLimiter(rate_per_s=1.0, burst=2)
    assert limiter.allow("10.0.0.1", now=0.0) is True
    assert limiter.allow("10.0.0.1", now=0.0) is True
    assert limiter.allow("10.0.0.1", now=0.0) is False
    assert limiter.allow("10.0.0.2", now=0.0) is True  # independent source bucket
    assert limiter.allow("10.0.0.1", now=1.5) is True  # replenished

    ro, _table, _vseeds = _make_ro_and_table(max_nodes=2, class_limits={"spark-gb10-128": 1, "m5max-128": 2})
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    now_ms = int(time.time() * 1000)

    def _put_live(seed_byte: int, cls_name: str):
        pub = OA.public_from_seed(bytes([seed_byte]) * 32)
        pid = ids.participant_id(pub)
        pdoc = {
            "v": 1,
            "participant_id": pid,
            "node_pubkey": pub,
            "incarnation": 1,
            "term": 1,
            "status": "live",
            "launch_generation": 1,
            "launch_nonce_digest": ids.sha256(b"n"),
            "token_id": "0" * 32,
            "capacity_class": cls_name,
            "package_digest": ids.sha256(b"p"),
            "composer_base": 0,
            "composer_count": 1,
            "owner_eligibility": False,
            "admitted_unix_ms": now_ms,
        }
        store.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(pdoc))
        return pid

    _put_live(0xA1, "spark-gb10-128")
    members = object.__new__(M.Members)
    members.store = store
    members.p = part

    class _FakeTx:
        def __init__(self):
            self.rows = []
            self.puts = []

        def row(self, k, v):
            self.rows.append((k, v))
            return self

        def put(self, k, v):
            self.puts.append((k, v))
            return self

    fake_r = SimpleNamespace(revision=store._rev, get=lambda k: store.get(part.key(k))[0])
    new_pid = ids.participant_id(OA.public_from_seed(bytes([0xA2]) * 32))

    # Second spark exceeds class_limits['spark-gb10-128']=1 in join txn!
    with pytest.raises(T.Refuse) as ei:
        members._enforce_open_admission_join_limits(_FakeTx(), fake_r, ro, pid=new_pid, capacity_class="spark-gb10-128")
    assert ei.value.status == D.REFUSED_CAPACITY

    # First m5max-128 succeeds without rewriting the hot single-key open-admit-counts row (M2)
    tx = _FakeTx()
    members._enforce_open_admission_join_limits(tx, fake_r, ro, pid=new_pid, capacity_class="m5max-128")
    assert not any(k == OA.KEY_COUNTS for k, _ in tx.puts)

    # Seed the m5max-128 live, now 2/2 max_nodes -> 3rd join refused in join txn!
    _put_live(0xA2, "m5max-128")
    fake_r2 = SimpleNamespace(revision=store._rev, get=lambda k: store.get(part.key(k))[0])
    third_pid = ids.participant_id(OA.public_from_seed(bytes([0xA3]) * 32))
    with pytest.raises(T.Refuse) as ei2:
        members._enforce_open_admission_join_limits(_FakeTx(), fake_r2, ro, pid=third_pid, capacity_class="m5max-128")
    assert ei2.value.status == D.REFUSED_CAPACITY
