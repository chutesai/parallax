"""Failing-first tests for Fix A: seal legacy_trunk_home.max_tokens_per_step in the RunObject,
read it from there across launcher/home/dynamic_roster, and prove a real trunk home started from
a finalized RunObject admits a learner with 65,536-token steps (CPU backend).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
import torch

from mesh.control import (
    open_admission as OA,
    production_policy as PP,
    schema as S,
    trunk_authority as TA,
)
from mesh.control.client import EtcdControlStore
from mesh.runtime.backbone.server import BackboneConfig, serve as serve_backbone
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
from mesh.runtime.trunk_syncer import dynamic_roster as DR
from mesh.runtime.trunk_syncer.merge import encode_class_packets
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of
from mesh.wire import envelope, ids
from ops.a1 import genesis_manifest as gm
from ops.launch.fine3 import launch_common as LC
from tests.data.test_canon_dataserve import _make_val_artifact, _write_synthetic_member

REPO_ROOT = Path(__file__).resolve().parents[2]
ETCD_BIN = Path(os.environ.get("DYN_ETCD_BIN", "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_etcd_cluster(work: Path) -> tuple[subprocess.Popen, dict, EtcdControlStore]:
    assert ETCD_BIN.is_file(), f"real etcd binary required at {ETCD_BIN}"
    log_fh = (work / "etcd_launcher.log").open("wb")
    argv = [
        sys.executable, "-m", "ops.launch.fine3.launch_common",
        "etcd",
        "--work-dir", str(work),
        "--etcd", str(ETCD_BIN),
    ]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        argv, cwd=str(REPO_ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True,
    )
    deadline = time.monotonic() + 25.0
    info_path = work / "etcd_info.json"
    store = None
    info = None
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            raise RuntimeError(
                f"etcd launcher exited early rc={proc.returncode}:\n"
                f"{(work / 'etcd_launcher.log').read_text(errors='replace')}"
            )
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                st = EtcdControlStore(info["endpoints"], timeout=1.5)
                st.revision()
                store = st
                break
            except Exception as exc:
                last_err = exc
        time.sleep(0.2)
    if store is None or info is None:
        proc.terminate()
        proc.wait(timeout=5)
        log_fh.close()
        raise RuntimeError(f"etcd cluster did not become ready: {last_err}")
    return proc, info, store


def test_trunk_authority_policy_table_and_dynamic_roster_support_sealed_max_tokens_per_step():
    assert "max_tokens_per_step" in TA._ALL_CONFIG_KEYS
    assert "legacy_trunk_home.max_tokens_per_step" in PP.POLICY_TABLE

    ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "run-mtps",
            "relays": ["127.0.0.1:10001"],
            "max_tokens_per_step": 131072,
        },
    }
    TA.validate(ro)
    assert DR._class_max_tokens_from_run_object(ro, "spark-gb10-128") == 131072

    bad = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "run-mtps",
            "relays": ["127.0.0.1:10001"],
            "max_tokens_per_step": 0,
        },
    }
    with pytest.raises(Exception):
        TA.validate(bad)


def test_finalize_seals_max_tokens_per_step_and_real_trunk_home_admits_65536_token_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    work = tmp_path / "work"
    work.mkdir()
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    _write_synthetic_member(
        canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=65536, lane="web", domain="web", seed_offset=23
    )
    _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)

    parser = LC._build_arg_parser()
    val_seeds: dict[str, bytes] = {}
    val_pub_flags: list[str] = []
    for vid in ("val-00", "val-01", "val-02"):
        vdir = tmp_path / "validators" / vid
        assert LC._cmd_init_validator(
            parser.parse_args(["init-validator", "--validator-id", vid, "--validator-dir", str(vdir)])
        ) == 0
        val_seeds[vid] = (vdir / f"{vid}.seed").read_bytes()
        val_pub_flags.extend(["--validator-pubkey-json", str(vdir / f"{vid}.pub.json")])

    sidecar = tmp_path / "pxp2p"
    sidecar.write_bytes(b"#!/bin/sh\nexit 0\n")
    sidecar.chmod(0o755)

    tmpl = json.loads((REPO_ROOT / "ops/launch/fine3/templates/fine3_p2_e8_k2_d128_cpu.json").read_text())
    tmpl["canon"]["stage_tokens"] = 262144
    tmpl["legacy_trunk_home"]["n_homes"] = 1
    tmpl["legacy_trunk_home"]["tick_s"] = 0.2
    tmpl["legacy_trunk_home"]["fixed_round_clock_s"] = 1.0
    tp = tmp_path / "tmpl.json"
    tp.write_text(json.dumps(tmpl, indent=2), encoding="utf-8")

    etcd_proc, etcd_info, store = _start_etcd_cluster(work)
    relay_server = None
    relay_servicer = None
    home_proc = None
    try:
        rev_pub = envelope.pubkey_of_seed(hashlib.sha256(b"rev-a").digest()).hex()
        coord_pub = envelope.pubkey_of_seed(hashlib.sha256(b"coord-a").digest()).hex()
        rc = LC._cmd_prepare(
            parser.parse_args([
                "prepare",
                "--work-dir", str(work),
                "--template", str(tp),
                "--canon-root", str(canon_root),
                "--val-dir", str(val_dir),
                "--cidx-cache-dir", str(tmp_path / "cidx"),
                "--block-server-urls", "http://127.0.0.1:9600",
                "--stage-tokens", "262144",
                *val_pub_flags,
                "--open-admission-quorum", "2",
                "--revocation-operator-pubkey", rev_pub,
                "--coordinator-pubkey", coord_pub,
                "--relay-hosts", "127.0.0.1",
                "--pxp2p", str(sidecar),
                "--stage-only",
            ])
        )
        assert rc == 0

        # Real-hardware step sizing: accum_rows=16, microbatch_rows=1, seq_len=4096 => 65,536 tokens/step => 131,072 ceiling.
        rc = LC._cmd_finalize(
            parser.parse_args([
                "finalize",
                "--work-dir", str(work),
                "--template", str(tp),
                "--relay-ip", "127.0.0.1",
                "--pxp2p", str(sidecar),
                "--accum-rows", "16",
                "--microbatch-rows", "1",
                "--trunk-homes", "1",
            ])
        )
        assert rc == 0

        ro_path = work / "run" / "run-object.cbor"
        ctrl_pub = (work / "keys" / "control-service.pub").read_bytes()
        verified = envelope.verify("run-object", ro_path.read_bytes(), ctrl_pub)
        ro = S.RUN_OBJECTS.decode(verified.body_bytes)
        assert ro["legacy_trunk_home"].get("max_tokens_per_step") == 131072, (
            f"finalize did not seal max_tokens_per_step=131072 in RunObject: "
            f"{ro['legacy_trunk_home'].get('max_tokens_per_step')!r}"
        )

        # Start a REAL backbone relay on relay-0's finalized port using the finalized auth + RunObject + etcd.
        cluster_info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
        th_cfg = json.loads((work / "trunk_home_config.json").read_text(encoding="utf-8"))
        r0 = cluster_info["relays_meta"][0]
        r0_port = int(r0["backbone_port"])
        r0_ep = f"{r0['public_ip']}:{r0_port}"

        monkeypatch.setenv("MESH_TRUNK_AUTH_FILE", str(cluster_info["trunk_auth_file"]))
        monkeypatch.setenv("MESH_TRUNK_AUTH_REQUIRED", "1")
        monkeypatch.setenv("MESH_TRUNK_HOME_MAP", str(cluster_info["trunk_home_map"]))
        monkeypatch.setenv("MESH_TRUNK_RELAYS", str(cluster_info["trunk_relays_env"]))
        monkeypatch.setenv("MESH_TRUNK_FRAGMENTS", "24")
        monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
        monkeypatch.setenv("MESH_OPEN_ADMISSION_RUN_OBJECT", str(ro_path))
        monkeypatch.setenv("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", ",".join(etcd_info["endpoints"]))
        monkeypatch.setenv("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", str(etcd_info["cluster_id_hex"]))
        monkeypatch.setenv("MESH_CONTROL_SERVICE_PUBKEY_HEX", ctrl_pub.hex())
        monkeypatch.setenv("MESH_TRUNK_CKPT_MIN_REPLICAS", "1")

        relay_cfg = BackboneConfig(
            region=str(r0["region"]),
            self_endpoint=r0_ep,
            peers=(),
            port=r0_port,
            round_deadline_s=1.0,
            region_endpoints={str(r0["region"]): r0_ep},
            workers=16,
            store_path=str(work / "volumes" / "relay-0" / "backbone.sqlite"),
        )
        relay_server, relay_servicer = serve_backbone(relay_cfg)

        # Start the REAL trunk home subprocess from the finalized work directory via launch_common.py trunk-home!
        home_log_p = work / "launcher_home0.log"
        home_log_fh = home_log_p.open("wb")
        outside_root_pub = tmp_path / "operator_root.pub"
        outside_root_pub.write_bytes((work / "trust" / "root.pub").read_bytes())
        home_argv = [
            sys.executable, "-m", "ops.launch.fine3.launch_common",
            "trunk-home",
            "--work-dir", str(work),
            "--root-pub", str(outside_root_pub),
            "--home-index", "0",
            "--threads", "2",
        ]
        home_env = dict(os.environ)
        home_env["PYTHONDONTWRITEBYTECODE"] = "1"
        home_proc = subprocess.Popen(
            home_argv,
            cwd=str(REPO_ROOT),
            env=home_env,
            stdout=home_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait for the real trunk home status HTTP endpoint to report lease held.
        status_port = int(th_cfg["homes"][0]["status_port"])
        status_url = f"http://127.0.0.1:{status_port}/status"
        status_doc = None
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if home_proc.poll() is not None:
                home_log_fh.close()
                raise RuntimeError(
                    f"trunk-home launcher exited rc={home_proc.returncode}:\n"
                    f"{home_log_p.read_text(errors='replace')}\n"
                    f"{(work / 'trunk-home-0.log').read_text(errors='replace') if (work / 'trunk-home-0.log').is_file() else ''}"
                )
            try:
                with urllib.request.urlopen(status_url, timeout=1.0) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
                if doc.get("lease", {}).get("held") and int(doc.get("term") or 0) >= 1:
                    status_doc = doc
                    break
            except Exception:
                time.sleep(0.25)
        assert status_doc is not None, (
            f"trunk home did not acquire lease:\n"
            f"{(work / 'trunk-home-0.log').read_text(errors='replace') if (work / 'trunk-home-0.log').is_file() else ''}"
        )
        term = int(status_doc["term"])

        # Dynamically admit a brand-new learner (zero pre-sealed identities) with a real 2-of-3 validator quorum.
        learner_seed = hashlib.sha256(b"dynamic-learner-fix-a").digest()
        learner_pub = envelope.pubkey_of_seed(learner_seed)
        learner_pid = ids.participant_id(learner_pub)
        learner_nid = node_id_for_pubkey(learner_pub)
        now_ms = int(time.time() * 1000)
        admit_raw = OA.build_admission_record(
            run_object=ro,
            participant_id=learner_pid,
            node_pubkey=learner_pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=4,
            admitted_at_ms=now_ms,
            expires_at_ms=now_ms + 3_600_000,
            validator_seeds={"val-00": val_seeds["val-00"], "val-01": val_seeds["val-01"]},
        )
        part = S.Partition(str(ro["run_id"]), "members")
        oa_reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
        oa_reader.put_admission_record(admit_raw, learner_pid)
        from mesh.control import members as M
        pdoc_bytes = M.PARTICIPANT_RECORD.encode({
            "v": 1,
            "participant_id": learner_pid,
            "node_pubkey": learner_pub,
            "incarnation": 1,
            "term": 1,
            "status": "live",
            "launch_generation": 1,
            "launch_nonce_digest": hashlib.sha256(b"nonce-fix-a").digest(),
            "token_id": "open-admit-fix-a",
            "capacity_class": "spark-gb10-128",
            "package_digest": bytes.fromhex(str(cluster_info["package_digest"]).split(":")[-1]),
            "composer_base": 0,
            "composer_count": 1,
            "owner_eligibility": False,
            "admitted_unix_ms": now_ms,
        })
        from mesh.control.client import Put
        store.txn([], [Put(part.key(S.rest("part", learner_pid)), pdoc_bytes)])

        # Build a real 65,536-token step offer (c_steps=1, c_tokens=65536) for fragment 0!
        manifest = gm.load_manifest(th_cfg["genesis_dir"])
        fid = 0
        views = gm.class_views_of(manifest, fid, block_size=int(manifest.get("block_size", 4096)), value_bits=int(manifest.get("value_bits", 4)))
        base_digest = str(manifest["digests"][str(fid)])
        lanes = []
        packets: dict[tuple[str, str], bytes] = {}
        for cls_name, view in sorted(views.items()):
            gen = torch.Generator().manual_seed(777)
            per_key_raw = [torch.randn(int(n), generator=gen, dtype=torch.float32) * 0.01 for n in view.numels]
            flat_all = torch.cat(per_key_raw)
            g_norm = float(torch.linalg.vector_norm(flat_all).item())
            per_key = [t / g_norm for t in per_key_raw] if (view.is_unit_domain and g_norm > 0.0) else per_key_raw
            fb = encode_class_packets(per_key, view, density=0.125, box_id=learner_nid, boundary_index=1, applied_seq=0)
            lanes.append(LanePacket(
                cls=cls_name, g_norm=g_norm, e_norm=0.0,
                fresh_cid=cid_of(fb), debt_cid="", fresh_bytes=len(fb), debt_bytes=0,
            ))
            packets[(cls_name, "fresh")] = fb

        offer_env = Envelope(
            run_epoch=0,
            term=term,
            fragment_id=fid,
            version=0,
            base_digest=base_digest,
            node_id=learner_nid,
            incarnation=1,
            offer_id=f"fix-a-65536-{learner_nid}",
            c_tokens=65536,
            c_steps=1,
            nominal_tokens_per_step=65536,
            step_s=0.5,
            density=0.125,
            density_epoch=0,
            lanes=tuple(lanes),
        )
        learner_auth = LearnerTrunkAuth(
            run_id=str(ro["run_id"]),
            participant_id=learner_pid,
            node_id=learner_nid,
            seed=learner_seed,
            pubkey=learner_pub,
            home_pubkeys={
                k: bytes.fromhex(v) for k, v in (ro["legacy_trunk_home"].get("home_pubkeys") or {}).items()
            },
        )
        transport = RelayLearnerTransport(
            [r0_ep],
            run_id=str(ro["run_id"]),
            node_id=learner_nid,
            auth=learner_auth,
            blocking=True,
            timeout_s=10.0,
            max_attempts=3,
        )
        try:
            transport.send(offer_env, packets)
        finally:
            transport.close()

        # Poll real trunk home /status until fragment 0 advances to version >= 1 (or a refusal appears).
        final_status = None
        poll_deadline = time.monotonic() + 20.0
        while time.monotonic() < poll_deadline:
            with urllib.request.urlopen(status_url, timeout=1.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            final_status = doc
            metrics = doc.get("metrics", {})
            frag0 = doc.get("fragments", {}).get("0", {})
            if int(frag0.get("version", 0)) >= 1:
                break
            if int(metrics.get("trunk_refused:tokens_bound", 0)) > 0:
                break
            time.sleep(0.25)

        assert final_status is not None
        metrics = final_status.get("metrics", {})
        frag0 = final_status.get("fragments", {}).get("0", {})
        assert int(metrics.get("trunk_refused:tokens_bound", 0)) == 0, (
            f"trunk home refused 65,536-token step with tokens_bound! metrics={metrics}"
        )
        assert int(metrics.get("trunk_auto_learner_admitted", 0)) >= 1, f"learner was not auto-admitted: {metrics}"
        assert int(frag0.get("version", 0)) >= 1, (
            f"trunk home did not accept and fold 65,536-token step: frag0={frag0} metrics={metrics}"
        )
    finally:
        if home_proc is not None and home_proc.poll() is None:
            home_proc.terminate()
            try:
                home_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                home_proc.kill()
        if relay_servicer is not None:
            relay_servicer.shutdown()
        if relay_server is not None:
            relay_server.stop(grace=0).wait()
        if etcd_proc.poll() is None:
            etcd_proc.terminate()
            try:
                etcd_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                etcd_proc.kill()
