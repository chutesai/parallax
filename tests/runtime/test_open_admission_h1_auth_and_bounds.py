"""Failing-first tests for H1: authenticated revocation, participant self-release,
bounded incarnation_max / ttl_ms, and request anti-replay."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request

import pytest

from mesh.control import open_admission as OA, schema as S, validator_admission_service as VAS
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

    def get(self, key: str, *, revision=None):
        return self._data.get(key), self._rev

    def get_prefix(self, prefix: str, *, revision=None):
        return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._data[key] = _MemRow(key, bytes(value), self._rev)
        return self._rev

    def txn(self, cmps, ops):
        self._rev += 1
        for op in ops:
            self._data[op.key] = _MemRow(op.key, bytes(op.value), self._rev)

        class _Res:
            succeeded = True
            revision = self._rev

        return _Res()


def _make_ro(*, with_operator: bool = True):
    vseeds = {f"val-{i:02d}": bytes([0x21 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
    op_seed = bytes([0x77]) * 32
    op_pub = OA.public_from_seed(op_seed)
    coord_seed = bytes([0x55]) * 32
    oa_cfg = {
        "v": 1,
        "enabled": True,
        "validators": ventries,
        "quorum_threshold": 2,
        "default_record_ttl_ms": 600_000,
        "max_record_ttl_ms": 3_600_000,
        "require_attestation": False,
        "max_nodes": 16,
        "allow_zero_learners": True,
        "coordinator_pubkeys": [OA.public_from_seed(coord_seed)],
    }
    if with_operator:
        oa_cfg["revocation_operator_pubkeys"] = [op_pub]
    ro = {
        "v": 3,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": oa_cfg,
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
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_h1_revoke_requires_sealed_operator_or_validator_quorum_and_blocks_replay():
    ro, vseeds, op_seed = _make_ro(with_operator=True)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    signers = []
    urls = []
    for vid, seed in sorted(vseeds.items()):
        srv = VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
        )
        signers.append(srv)
        urls.append(f"http://127.0.0.1:{srv.server_port}")
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=100.0, rate_limit_burst=50, coordinator_seed=bytes([0x55]) * 32,
    )
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"
    try:
        node_seed = bytes([0x91]) * 32
        node_pub = OA.public_from_seed(node_seed)
        pid = ids.participant_id(node_pub)
        admit_req = OA.build_admission_request(run_object=ro, node_seed=node_seed, capacity_class="spark-gb10-128")
        code, body = _http_post(coord_url, "/admit", {"admission_request_b64": base64.b64encode(admit_req).decode("ascii")})
        assert code == 200 and body["ok"] is True, body

        # 1. Unauthenticated bare participant_id revocation MUST be refused at coordinator
        code, body = _http_post(coord_url, "/revoke", {"participant_id": pid, "reason": "pwned"})
        assert code == 403 and body["ok"] is False, body

        # 2. Unauthenticated direct /sign-revoke at signer MUST be refused
        rev_payload = {
            "v": 1, "binding": S.binding_of(ro), "revoke_id": "revoke-" + "0" * 32,
            "participant_id": pid, "min_incarnation": 1, "revoked_at_ms": int(time.time() * 1000),
            "reason": "direct-attack",
        }
        code, body = _http_post(urls[0], "/sign-revoke", {
            "revoke_payload_b64": base64.b64encode(cbor.encode(rev_payload)).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # 3. Wrong key (unsealed attacker key) MUST be refused
        wrong_seed = bytes([0xEE]) * 32
        bad_req = OA.build_revocation_request(
            run_object=ro, participant_id=pid, reason="wrong-key", operator_seed=wrong_seed,
        )
        code, body = _http_post(coord_url, "/revoke", {
            "revoke_request_b64": base64.b64encode(bad_req).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # 4. Under-quorum validator-signed revocation request (1 of 3 when threshold=2) MUST be refused
        under_q = OA.build_revocation_request(
            run_object=ro, participant_id=pid, reason="under-quorum",
            validator_seeds={"val-00": vseeds["val-00"]},
        )
        code, body = _http_post(coord_url, "/revoke", {
            "revoke_request_b64": base64.b64encode(under_q).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # 5. Valid sealed-operator-signed revocation request SUCCEEDS
        good_req = OA.build_revocation_request(
            run_object=ro, participant_id=pid, reason="operator-revoked", operator_seed=op_seed,
        )
        code, body = _http_post(coord_url, "/revoke", {
            "revoke_request_b64": base64.b64encode(good_req).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body

        # 6. Replaying the exact same revocation request MUST be refused (at coordinator AND directly at signer)
        code, body = _http_post(coord_url, "/revoke", {
            "revoke_request_b64": base64.b64encode(good_req).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        code, body = _http_post(urls[0], "/sign-revoke", {
            "revoke_request_b64": base64.b64encode(good_req).decode("ascii"),
            "revoke_payload_b64": base64.b64encode(cbor.encode(rev_payload)).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # 7. Validator-quorum-signed revocation request (2 of 3) also SUCCEEDS for another node
        n2_seed = bytes([0x92]) * 32
        n2_pid = ids.participant_id(OA.public_from_seed(n2_seed))
        admit2 = OA.build_admission_request(run_object=ro, node_seed=n2_seed, capacity_class="m5max-128")
        code, body = _http_post(coord_url, "/admit", {"admission_request_b64": base64.b64encode(admit2).decode("ascii")})
        assert code == 200 and body["ok"] is True, body
        vq_req = OA.build_revocation_request(
            run_object=ro, participant_id=n2_pid, reason="quorum-order",
            validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
        )
        code, body = _http_post(coord_url, "/revoke", {
            "revoke_request_b64": base64.b64encode(vq_req).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for srv in signers:
            srv.shutdown()
            srv.server_close()


def test_h1_self_release_requires_participant_signature_and_blocks_replay():
    ro, vseeds, _op_seed = _make_ro(with_operator=False)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        coordinator_seed=bytes([0x55]) * 32,
    )
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"
    try:
        n1_seed = bytes([0x95]) * 32
        n1_pid = ids.participant_id(OA.public_from_seed(n1_seed))
        other_seed = bytes([0x96]) * 32

        # 1. Bare unauthenticated /release refused
        code, body = _http_post(coord_url, "/release", {"participant_id": n1_pid})
        assert code == 403 and body["ok"] is False, body

        # 2. Release signed by WRONG participant key (payload claims n1_pid, signed by other_seed) refused
        bad_payload = {
            "v": 1, "binding": S.binding_of(ro), "participant_id": n1_pid,
            "node_pubkey": OA.public_from_seed(n1_seed),
            "requested_at_ms": int(time.time() * 1000), "nonce": b"\x01" * 16,
        }
        bad_sig = OA.sign_bytes(other_seed, OA.DOMAIN_RELEASE_REQUEST + cbor.encode(bad_payload))
        bad_raw = cbor.encode({"payload": bad_payload, "node_sig": bad_sig})
        code, body = _http_post(coord_url, "/release", {
            "release_request_b64": base64.b64encode(bad_raw).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # 3. Valid participant-signed self-release SUCCEEDS
        rel_raw = OA.build_release_request(run_object=ro, node_seed=n1_seed)
        code, body = _http_post(coord_url, "/release", {
            "release_request_b64": base64.b64encode(rel_raw).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body

        # 4. Replayed self-release MUST be refused
        code, body = _http_post(coord_url, "/release", {
            "release_request_b64": base64.b64encode(rel_raw).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for srv in signers:
            srv.shutdown()
            srv.server_close()


def test_h1_admission_bounds_and_replay_protection():
    ro, vseeds, _op_seed = _make_ro(with_operator=False)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    signers = [
        VAS.start_validator_signer_server(
            host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
            run_object=ro, store=store, partition=part,
        )
        for vid, seed in sorted(vseeds.items())
    ]
    urls = [f"http://127.0.0.1:{s.server_port}" for s in signers]
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=None, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=100.0, rate_limit_burst=50, coordinator_seed=bytes([0x55]) * 32,
    )
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"
    try:
        n_seed = bytes([0x97]) * 32
        req1 = OA.build_admission_request(run_object=ro, node_seed=n_seed, capacity_class="spark-gb10-128")

        # Unbounded incarnation_max refused
        code, body = _http_post(coord_url, "/admit", {
            "admission_request_b64": base64.b64encode(req1).decode("ascii"),
            "incarnation_min": 1,
            "incarnation_max": 1_000_000,
        })
        assert code == 403 and body["ok"] is False, body

        # Out-of-bounds ttl_ms refused
        code, body = _http_post(coord_url, "/admit", {
            "admission_request_b64": base64.b64encode(req1).decode("ascii"),
            "ttl_ms": 99_999_999,
        })
        assert code == 403 and body["ok"] is False, body

        # Stale requested_at_ms refused
        stale_req = OA.build_admission_request(
            run_object=ro, node_seed=n_seed, capacity_class="spark-gb10-128",
            requested_at_ms=int(time.time() * 1000) - 3_600_000,
        )
        code, body = _http_post(coord_url, "/admit", {
            "admission_request_b64": base64.b64encode(stale_req).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body

        # Valid request succeeds once
        req2 = OA.build_admission_request(run_object=ro, node_seed=n_seed, capacity_class="spark-gb10-128")
        code, body = _http_post(coord_url, "/admit", {
            "admission_request_b64": base64.b64encode(req2).decode("ascii"),
        })
        assert code == 200 and body["ok"] is True, body

        # Exact replay of req2 MUST be refused (cannot replay to renew!)
        code, body = _http_post(coord_url, "/admit", {
            "admission_request_b64": base64.b64encode(req2).decode("ascii"),
        })
        assert code == 403 and body["ok"] is False, body
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for srv in signers:
            srv.shutdown()
            srv.server_close()
