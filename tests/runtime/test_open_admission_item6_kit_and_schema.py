"""Failing-first tests for Item 6:
- Schema refuses sealed owners outright whenever open_admission is enabled (even with allow_zero_learners=False)
- Kit commands: init-validator (own dir), admission-signer (refuses dir with >1 seed),
  admission-coordinator (zero keys, bootstraps seq=0 via signers),
  join_fleet with --coordinator-url (zero direct control-store access)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mesh.control import open_admission as OA, schema as S, validator_admission_service as VAS
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError


def test_item6_schema_refuses_sealed_owners_outright_under_open_admission():
    vseeds = {f"val-{i:02d}": bytes([0x61 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
    owner_pub = OA.public_from_seed(bytes([0x88]) * 32)
    owner_pid = ids.participant_id(owner_pub)
    inv_cid = ids.cid(b"inv-test")
    # open_admission enabled with allow_zero_learners=False and a sealed owner -> MUST BE REFUSED!
    ro = {
        "execution_profile": "production",
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
        "state_paging": {"v": 4},
        "native_exports_cid": inv_cid,
        "geometry": {"B": 16},
        "max_nodes": 16,
        "open_admission": {
            "v": 1,
            "enabled": True,
            "allow_zero_learners": False,
            "validators": ventries,
            "quorum_threshold": 2,
            "require_attestation": False,
        },
        "native_initialization": {
            "v": 1,
            "mode": "signed-owner-inventory-v1",
            "inventory_cid": inv_cid,
            "owners": [{"block": 0, "participant_id": owner_pid, "incarnation": 1}],
        },
    }
    with pytest.raises(DynError, match="open-admission|pre-sealed|owners"):
        S._native_initialization_policy(ro)


def test_item6_kit_init_validator_single_seed_guard_and_no_etcd_join_fleet(tmp_path, monkeypatch):
    from ops.launch.fine3 import launch_common as LC

    # 1. init-validator creates ONE validator key in its own isolated dir
    v0_dir = tmp_path / "host_val0"
    v1_dir = tmp_path / "host_val1"
    v2_dir = tmp_path / "host_val2"
    for vid, vdir in (("val-00", v0_dir), ("val-01", v1_dir), ("val-02", v2_dir)):
        rc = LC.main(["init-validator", "--validator-id", vid, "--validator-dir", str(vdir)])
        assert rc == 0
        assert (vdir / f"{vid}.seed").is_file()
        assert (vdir / f"{vid}.pub").is_file()
        assert (vdir / f"{vid}.pub.json").is_file()

    # 2. Directory with TWO validator seeds MUST be refused by _ensure_single_validator_key_dir
    bad_dir = tmp_path / "host_shared_bad"
    bad_dir.mkdir()
    (bad_dir / "val-00.seed").write_bytes((v0_dir / "val-00.seed").read_bytes())
    (bad_dir / "val-01.seed").write_bytes((v1_dir / "val-01.seed").read_bytes())
    with pytest.raises(SystemExit):
        LC._ensure_single_validator_key_dir(bad_dir, bad_dir / "val-00.seed")

    # 3. Verify parser exposes admission-signer and admission-coordinator kit commands
    parser = LC._build_arg_parser()
    a_signer = parser.parse_args([
        "admission-signer", "--validator-id", "val-00", "--validator-dir", str(v0_dir),
        "--run-object", str(tmp_path / "ro.cbor"), "--etcd-endpoints", "http://127.0.0.1:2379",
        "--port", "19001",
    ])
    assert a_signer.cmd == "admission-signer"
    a_coord = parser.parse_args([
        "admission-coordinator", "--run-object", str(tmp_path / "ro.cbor"),
        "--etcd-endpoints", "http://127.0.0.1:2379",
        "--validator-url", "http://127.0.0.1:19001",
        "--port", "19010",
    ])
    assert a_coord.cmd == "admission-coordinator"

    # 4. join_fleet with --coordinator-url + --run-object NEVER touches etcd!
    from mesh.control import open_admission_cli as OAC

    vseeds = {
        "val-00": (v0_dir / "val-00.seed").read_bytes(),
        "val-01": (v1_dir / "val-01.seed").read_bytes(),
        "val-02": (v2_dir / "val-02.seed").read_bytes(),
    }
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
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
            "coordinator_pubkeys": [OA.public_from_seed(bytes([0x55]) * 32)],
        },
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    ro_path = tmp_path / "trust_bundle" / "run-object.cbor"
    ro_path.parent.mkdir(parents=True, exist_ok=True)
    ro_seed = bytes([0x19]) * 32
    ro_path.write_bytes(envelope.sign("run-object", cbor.encode(ro), ro_seed))

    class _MiniStore:
        def __init__(self):
            self._d = {}
            self._r = 1

        def get(self, k, *, revision=None):
            return self._d.get(k), self._r

        def get_prefix(self, p, *, revision=None):
            return [v for k, v in sorted(self._d.items()) if k.startswith(p)], self._r

        def txn(self, cmps, ops):
            self._r += 1
            for op in ops:
                self._d[op.key] = type("Row", (), {"key": op.key, "value": bytes(op.value), "mod_revision": self._r})()
            return type("Res", (), {"succeeded": True, "revision": self._r})()

    store = _MiniStore()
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
    boot = coord.bootstrap_log_head()
    assert boot["ok"] is True and boot["seq"] == 0
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"

    try:
        # Poison open_etcd_store so any attempt by join_fleet to access etcd directly FAILS!
        monkeypatch.setattr(OAC, "open_etcd_store", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("join_fleet must not touch etcd!")))
        monkeypatch.setattr(OAC, "_load_run_object_only", lambda **_kw: ro)
        vol = tmp_path / "joiner_vol"
        rc = OAC.main([
            "join_fleet",
            "--run-object", str(ro_path),
            "--coordinator-url", coord_url,
            "--name", "learner-no-etcd",
            "--volume-dir", str(vol),
            "--capacity-class", "spark-gb10-128",
            "--prepare-only",
        ])
        assert rc == 0
        assert (vol / "node.key").is_file()
        assert (vol / "join.token").is_file()
        assert (vol / "admit-record.cbor").is_file()
        rec_doc = OA.verify_admission_record((vol / "admit-record.cbor").read_bytes(), run_object=ro)
        assert rec_doc["capacity_class"] == "spark-gb10-128"

        # Verify SyntheticLearner sends signed PoP /admit and signed /release
        import threading
        from mesh.identity.keys import NodeIdentity
        from mesh.participant.backends.synthetic.learner import (
            ClusterEndpoints,
            LearnerBehavior,
            SyntheticLearner,
        )

        synth_vol = tmp_path / "synth_vol"
        eps = ClusterEndpoints(
            trust_dir=tmp_path,
            sidecar_ctl="127.0.0.1:1",
            admission_url=coord_url,
            genesis_dir=tmp_path,
            trunk_relays=(),
            home_pubkeys={},
            shared_layouts={},
            shared_genesis_digests={},
        )
        sl = SyntheticLearner(
            LearnerBehavior(label="sl-0", capacity_class="spark-gb10-128"),
            eps,
            volume_dir=synth_vol,
            stop_event=threading.Event(),
        )
        ident = NodeIdentity.start(synth_vol)
        sl._identity = ident
        sl._run_object = dict(ro)
        sl.telemetry.participant_id = ids.participant_id(ident.node_pubkey)
        s_rec_raw, _s_tok = sl._request_admission(ident.seed, ident.node_pubkey, ro)
        s_rec = OA.verify_admission_record(s_rec_raw, run_object=ro)
        assert s_rec["participant_id"] == sl.telemetry.participant_id
        assert (synth_vol / "admit-record.cbor").is_file()
        assert (synth_vol / "join.token").is_file()
        before_active = coord.stats()["active_nodes"]
        sl._release_admission()
        assert coord.stats()["active_nodes"] == before_active - 1
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()
        for s in signers:
            s.shutdown()
            s.server_close()
