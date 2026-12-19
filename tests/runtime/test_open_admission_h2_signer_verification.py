"""Failing-first tests for H2: validators verify every record, log entry, and log head
independently (no blind signing), refuse a lying coordinator, prevent equivocation,
and enforce not-before in verify_admission_record."""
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


def _make_ro():
    vseeds = {f"val-{i:02d}": bytes([0x31 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
    op_seed = bytes([0x78]) * 32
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
            "max_nodes": 16,
            "allow_zero_learners": True,
            "revocation_operator_pubkeys": [OA.public_from_seed(op_seed)],
        },
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    return ro, vseeds, op_seed


def test_h2_record_verifier_not_before_check():
    ro, vseeds, _ = _make_ro()
    now_ms = int(time.time() * 1000)
    node_pub = OA.public_from_seed(bytes([0xA1]) * 32)
    pid = ids.participant_id(node_pub)
    future_admit = now_ms + 3_600_000  # 1 hour in the future (well past clock skew)
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=future_admit,
        expires_at_ms=future_admit + 600_000,
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw, run_object=ro, participant_id=pid, now_ms=now_ms, check_expiry=True)
    assert ei.value.status == D.TOKEN_REJECTED


def test_h2_lying_coordinator_cannot_forge_record_log_entry_or_log_head(tmp_path):
    ro, vseeds, op_seed = _make_ro()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    now_box = [int(time.time() * 1000)]

    signers = [
        VAS.ValidatorSigner(
            validator_id=vid,
            validator_seed=seed,
            run_object=ro,
            store=store,
            partition=part,
            clock=lambda: now_box[0],
            state_path=tmp_path / f"{vid}.state.json",
        )
        for vid, seed in sorted(vseeds.items())
    ]

    s0, s1 = signers[0], signers[1]
    n1_seed = bytes([0xA2]) * 32
    n1_pub = OA.public_from_seed(n1_seed)
    n1_pid = ids.participant_id(n1_pub)

    # 1. Lying coordinator sends admitted_at_ms far in the future -> signer refuses!
    req_future = OA.build_admission_request(
        run_object=ro, node_seed=n1_seed, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
    )
    bad_ts_rec = OA.build_admission_record_payload(
        run_object=ro, participant_id=n1_pid, node_pubkey=n1_pub, capacity_class="spark-gb10-128",
        incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_box[0] + 10_000_000,
        expires_at_ms=now_box[0] + 10_600_000,
        record_seq=1,
    )
    with pytest.raises(DynError):
        s0.sign_admit_request(
            source_key="coord", admission_request_raw=req_future, record_payload_cbor=cbor.encode(bad_ts_rec),
        )

    # 2. Lying coordinator sends wrong record_seq (e.g. 5 instead of 1) -> signer refuses!
    req_bad_rseq = OA.build_admission_request(
        run_object=ro, node_seed=n1_seed, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
    )
    bad_rseq_rec = OA.build_admission_record_payload(
        run_object=ro, participant_id=n1_pid, node_pubkey=n1_pub, capacity_class="spark-gb10-128",
        incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_box[0], expires_at_ms=now_box[0] + 600_000, record_seq=5,
    )
    with pytest.raises(DynError):
        s0.sign_admit_request(
            source_key="coord", admission_request_raw=req_bad_rseq, record_payload_cbor=cbor.encode(bad_rseq_rec),
        )

    # 3. Legitimate admit for n1 (seq=1) via two independent signers
    req1 = OA.build_admission_request(
        run_object=ro, node_seed=n1_seed, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
    )
    rec1_payload = OA.build_admission_record_payload(
        run_object=ro, participant_id=n1_pid, node_pubkey=n1_pub, capacity_class="spark-gb10-128",
        incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_box[0], expires_at_ms=now_box[0] + 600_000, record_seq=1,
    )
    r0 = s0.sign_admit_request(source_key="coord", admission_request_raw=req1, record_payload_cbor=cbor.encode(rec1_payload))
    r1 = s1.sign_admit_request(source_key="coord", admission_request_raw=req1, record_payload_cbor=cbor.encode(rec1_payload))
    rec1_raw = OA.assemble_quorum_envelope(
        ro, OA.DOMAIN_ADMISSION_RECORD, rec1_payload,
        {"val-00": base64.b64decode(r0["record_sig_b64"]), "val-01": base64.b64decode(r1["record_sig_b64"])},
    )

    # 4. Lying coordinator sends bogus log entry (wrong prev_digest or fake record_digest) -> signer refuses!
    bad_le_prev = {
        "v": 1, "binding": S.binding_of(ro), "seq": 1, "prev_digest": b"\x99" * 32,
        "entry_kind": "admit", "participant_id": n1_pid, "record_digest": ids.sha256(rec1_raw),
        "min_incarnation": 0, "record_seq": 1, "timestamp_ms": now_box[0],
    }
    with pytest.raises(DynError):
        s0.sign_log_entry_request(
            source_key="coord", signed_record_raw=rec1_raw, log_entry_payload_cbor=cbor.encode(bad_le_prev),
        )

    bad_le_dig = {
        "v": 1, "binding": S.binding_of(ro), "seq": 1, "prev_digest": OA.ZERO_DIGEST,
        "entry_kind": "admit", "participant_id": n1_pid, "record_digest": b"\x88" * 32,
        "min_incarnation": 0, "record_seq": 1, "timestamp_ms": now_box[0],
    }
    with pytest.raises(DynError):
        s0.sign_log_entry_request(
            source_key="coord", signed_record_raw=rec1_raw, log_entry_payload_cbor=cbor.encode(bad_le_dig),
        )

    # 5. Legitimate log entry seq=1 signed by s0 & s1
    le1_payload = {
        "v": 1, "binding": S.binding_of(ro), "seq": 1, "prev_digest": OA.ZERO_DIGEST,
        "entry_kind": "admit", "participant_id": n1_pid, "record_digest": ids.sha256(rec1_raw),
        "min_incarnation": 0, "record_seq": 1, "timestamp_ms": now_box[0],
    }
    le0 = s0.sign_log_entry_request(source_key="coord", signed_record_raw=rec1_raw, log_entry_payload_cbor=cbor.encode(le1_payload))
    le1 = s1.sign_log_entry_request(source_key="coord", signed_record_raw=rec1_raw, log_entry_payload_cbor=cbor.encode(le1_payload))
    le1_raw = OA.assemble_quorum_envelope(
        ro, OA.DOMAIN_LOG_ENTRY, le1_payload,
        {"val-00": base64.b64decode(le0["log_entry_sig_b64"]), "val-01": base64.b64decode(le1["log_entry_sig_b64"])},
    )

    # 6. Lying coordinator tries to make s0 sign a DIFFERENT log entry at seq=1 (equivocation!) -> REFUSED!
    le1_fork = dict(le1_payload, timestamp_ms=now_box[0] + 1)
    with pytest.raises(DynError):
        s0.sign_log_entry_request(source_key="coord", signed_record_raw=rec1_raw, log_entry_payload_cbor=cbor.encode(le1_fork))

    # 7. Lying coordinator sends fake log head (forged state_root / fake counts / missing log_entry_raw) -> REFUSED!
    working = {}
    OA._apply_log_entry_to_state(working, le1_payload)
    real_root = OA.compute_log_state_root(working)
    fake_lh = {
        "v": 1, "binding": S.binding_of(ro), "seq": 1, "head_digest": ids.sha256(le1_raw),
        "state_root": b"\x77" * 32, "admitted_count": 1, "revoked_count": 0, "updated_at_ms": now_box[0],
    }
    with pytest.raises(DynError):
        s0.sign_log_head_request(
            source_key="coord", log_head_payload_cbor=cbor.encode(fake_lh), signed_log_entry_raw=le1_raw,
        )
    # Missing signed_log_entry_raw for seq=1 -> REFUSED!
    real_lh = {
        "v": 1, "binding": S.binding_of(ro), "seq": 1, "head_digest": ids.sha256(le1_raw),
        "state_root": real_root, "admitted_count": 1, "revoked_count": 0, "updated_at_ms": now_box[0],
    }
    with pytest.raises(DynError):
        s0.sign_log_head_request(
            source_key="coord", log_head_payload_cbor=cbor.encode(real_lh),
        )

    # 8. Legitimate log head seq=1 signed by s0 & s1
    lh0 = s0.sign_log_head_request(source_key="coord", log_head_payload_cbor=cbor.encode(real_lh), signed_log_entry_raw=le1_raw)
    lh1 = s1.sign_log_head_request(source_key="coord", log_head_payload_cbor=cbor.encode(real_lh), signed_log_entry_raw=le1_raw)
    lh1_raw = OA.assemble_quorum_envelope(
        ro, OA.DOMAIN_LOG_HEAD, real_lh,
        {"val-00": base64.b64decode(lh0["log_head_sig_b64"]), "val-01": base64.b64decode(lh1["log_head_sig_b64"])},
    )

    # 9. Lying coordinator tries to make s0 sign a DIFFERENT log head at seq=1 (equivocation!) -> REFUSED!
    fork_lh = dict(real_lh, updated_at_ms=now_box[0] + 1)
    with pytest.raises(DynError):
        s0.sign_log_head_request(source_key="coord", log_head_payload_cbor=cbor.encode(fork_lh), signed_log_entry_raw=le1_raw)

    # 10. Even after signer restarts from state_path, it refuses equivocation at seq=1!
    s0_restarted = VAS.ValidatorSigner(
        validator_id="val-00",
        validator_seed=vseeds["val-00"],
        run_object=ro,
        store=store,
        partition=part,
        clock=lambda: now_box[0],
        state_path=tmp_path / "val-00.state.json",
    )
    with pytest.raises(DynError):
        s0_restarted.sign_log_head_request(source_key="coord", log_head_payload_cbor=cbor.encode(fork_lh), signed_log_entry_raw=le1_raw)

    # 11. Commit seq=1 to store and verify that renewing n1 with record_seq=1 (non-increasing) is refused!
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    reader.put_many_atomic([
        (reader.admit_suffix(n1_pid), rec1_raw),
        (OA.log_entry_suffix(1), le1_raw),
        (OA.KEY_LOG_HEAD, lh1_raw),
    ])
    req_dup_rseq = OA.build_admission_request(
        run_object=ro, node_seed=n1_seed, capacity_class="spark-gb10-128", requested_at_ms=now_box[0],
    )
    with pytest.raises(DynError):
        s0_restarted.sign_admit_request(
            source_key="coord", admission_request_raw=req_dup_rseq, record_payload_cbor=cbor.encode(rec1_payload),
        )
