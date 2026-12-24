"""Unified end-to-end tests for canon data serving (P0-1..P0-4, P1-1..P1-6).

Exercises ONLY the single production path:
- Fleet etcd ``DataAuthority`` (``grants/0``)
- High-scale async TLS fleet-authenticated ``CanonAsyncServer`` + ``CanonReplicaStore``
- ``CanonFleetStream`` + ``TrainerDataClient`` + ``CanonValGate``
- ``canon_schedule`` assembler parity + ``canon_index`` CIDX v1 mmap
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import EtcdControlStore
from mesh.control.lease import Election
from mesh.data.canon_authority_state import CanonManifestStore, CANON_SCHED_KEY
from mesh.data.canon_index import MmapCidx, build_cidx
from mesh.data.canon_schedule import (
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_VOCAB,
    admit_members,
    build_multi_stage_plan,
    build_stage_manifest,
    replan_remaining_weights,
    verify_manifest,
)
from mesh.data.canon_server import (
    CanonAsyncServer,
    FleetMemberAuthenticator,
    generate_self_signed_tls,
    serve_canon,
    serve_canon_replica,
)
from mesh.data.canon_stream import (
    CanonBlockIntegrityError,
    CanonFleetStream,
    CanonHttpClient,
    verify_and_fetch_val_artifacts,
)
from mesh.data.canon_trust import (
    build_run_canon_policy,
    sign_block_http_request,
    sign_canon_manifest,
    verify_canon_manifest,
    verify_run_val_artifact,
)
from mesh.data.canon_val import (
    required_windows_for_ci,
    verify_decontam_against_sidecars,
)
from mesh.data.canon_zstd import compress as zstd_compress
from mesh.data.grants import DataAuthority, genesis_rows
from mesh.data.trainer import Reply, TrainerDataClient
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


# ---------------------------------------------------------------------------
# Synthetic canon_blocks:1 corpus generator (read-only format identical to NAS)
# ---------------------------------------------------------------------------

def _write_synthetic_member(
    canon_root: Path,
    member: str,
    *,
    n_blocks: int = 12,
    tokens_per_block: int = 8192,
    lane: str = "web",
    domain: str = "web",
    seed_offset: int = 0,
    gid_base: int = 1_000_000,
) -> Path:
    gen_dir = canon_root / f"{member}-20261207T000000Z"
    gen_dir.mkdir(parents=True, exist_ok=True)
    blk_name = f"{member}-00000.blk"
    side_name = f"{member}-00000.side.npz"
    blk_path = gen_dir / blk_name
    side_path = gen_dir / side_name

    rng = np.random.default_rng(10_000 + seed_offset)
    blk_byte_off = np.zeros(n_blocks, dtype=np.uint64)
    blk_byte_len = np.zeros(n_blocks, dtype=np.uint64)
    blk_ntok = np.zeros(n_blocks, dtype=np.uint32)
    blk_sha256 = np.zeros((n_blocks, 32), dtype=np.uint8)
    blk_class = np.zeros(n_blocks, dtype=np.uint32)
    blk_entry = np.zeros(n_blocks + 1, dtype=np.uint64)

    e_gid, e_family, e_cluster = [], [], []
    e_chunk, e_nchunks, e_off, e_len = [], [], [], []
    e_eos, e_mult, e_flags, e_label = [], [], [], []

    cur_off = 0
    gid_cur = gid_base + seed_offset * 100_000
    docs_per_block = 4
    tok_per_doc = tokens_per_block // docs_per_block

    with blk_path.open("wb") as fh:
        for b in range(n_blocks):
            raw_toks = rng.integers(100, PRODUCTION_VOCAB - 100, size=tokens_per_block, dtype=np.uint32)
            for d in range(docs_per_block):
                d_off = d * tok_per_doc
                raw_toks[d_off + tok_per_doc - 1] = PRODUCTION_EOS
                gid_cur += 1
                e_gid.append(gid_cur)
                e_family.append(gid_cur)
                e_cluster.append(gid_cur)
                e_chunk.append(0)
                e_nchunks.append(1)
                e_off.append(d_off)
                e_len.append(tok_per_doc - 1)
                e_eos.append(1)
                e_mult.append(1)
                e_flags.append(0)
                e_label.append(0)
            raw_bytes = raw_toks.astype("<u4").tobytes()
            zbytes = zstd_compress(raw_bytes, level=3)
            fh.write(zbytes)
            blk_byte_off[b] = cur_off
            blk_byte_len[b] = len(zbytes)
            blk_ntok[b] = tokens_per_block
            blk_sha256[b] = np.frombuffer(hashlib.sha256(raw_bytes).digest(), dtype=np.uint8)
            blk_entry[b + 1] = len(e_gid)
            cur_off += len(zbytes)

    np.savez(
        side_path,
        blk_byte_off=blk_byte_off,
        blk_byte_len=blk_byte_len,
        blk_ntok=blk_ntok,
        blk_sha256=blk_sha256,
        blk_class=blk_class,
        blk_entry=blk_entry,
        e_gid=np.asarray(e_gid, dtype=np.uint64),
        e_family=np.asarray(e_family, dtype=np.uint64),
        e_cluster=np.asarray(e_cluster, dtype=np.uint64),
        e_chunk=np.asarray(e_chunk, dtype=np.uint32),
        e_nchunks=np.asarray(e_nchunks, dtype=np.uint32),
        e_off=np.asarray(e_off, dtype=np.uint32),
        e_len=np.asarray(e_len, dtype=np.uint32),
        e_eos=np.asarray(e_eos, dtype=np.uint8),
        e_mult=np.asarray(e_mult, dtype=np.uint32),
        e_flags=np.asarray(e_flags, dtype=np.uint16),
        e_label=np.asarray(e_label, dtype=np.uint32),
    )

    blk_sha = hashlib.sha256(blk_path.read_bytes()).hexdigest()
    side_sha = hashlib.sha256(side_path.read_bytes()).hexdigest()
    index = {
        "format": "canon_blocks:1",
        "member": member,
        "tokenizer": "parallax-o200k-d1",
        "eos": PRODUCTION_EOS,
        "domain": domain,
        "lane": lane,
        "droppable": False,
        "n_blocks": n_blocks,
        "tokens": n_blocks * tokens_per_block,
        "docs": len(e_gid),
        "labels": {"0": {}},
        "files": [
            {
                "blocks": blk_name,
                "sidecar": side_name,
                "blocks_sha256": blk_sha,
                "sidecar_sha256": side_sha,
                "n_blocks": n_blocks,
                "tokens": n_blocks * tokens_per_block,
                "entries": len(e_gid),
                "bytes": blk_path.stat().st_size,
            }
        ],
    }
    (gen_dir / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Also create blocks/<member> symlink matching assembler.py / blockfmt.py layout
    bdir = canon_root / "blocks"
    bdir.mkdir(exist_ok=True)
    link = bdir / member
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(gen_dir)
    return gen_dir


def _make_val_artifact(val_dir: Path, name: str, *, n_windows: int = 8, seq_len: int = 4096) -> dict:
    val_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    arr = rng.integers(10, PRODUCTION_VOCAB - 10, size=(n_windows, seq_len + 1), dtype=np.uint32)
    bp = val_dir / f"{name}.u32.bin"
    arr.astype("<u4").tofile(bp)
    raw = bp.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    side = {
        "schema": "val_mix:1",
        "holdout_source": "canon_t5_family_holdout",
        "decontam_verified": True,
        "seq_len": seq_len,
        "n_windows": n_windows,
        "sha256": sha,
        "bytes": len(raw),
    }
    sp = val_dir / f"{name}.u32.bin.json"
    sp.write_text(json.dumps(side, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "sha256": sha,
        "sidecar_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
        "bytes": len(raw),
        "seq_len": seq_len,
        "n_windows": n_windows,
    }


def _find_etcd_bin() -> str | None:
    for var in ("DYN_ETCD_BIN", "ETCD_BIN"):
        env = os.environ.get(var)
        if env and Path(env).is_file():
            return env
    for cand in (
        "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd",
        shutil.which("etcd") or "",
        "/usr/local/bin/etcd",
        "/usr/bin/etcd",
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


class _LocalDataAuthorityTransport:
    """In-process transport wiring ``TrainerDataClient`` directly to real etcd ``DataAuthority``."""

    def __init__(self, authority_ref: list[DataAuthority], pid: str, inc: int):
        self.authority_ref = authority_ref
        self.pid = pid
        self.inc = inc

    def __call__(self, method: str, body: dict) -> Reply:
        auth = self.authority_ref[0]
        if method == "Issue":
            res = auth.issue(self.pid, self.inc, body["request_seq"])
            return Reply(res.status, res.body)
        if method == "Complete":
            outs = auth.complete_many(self.pid, self.inc, [body])
            return Reply(outs[0].status, {})
        if method == "Abandon":
            if body.get("kind") == "corrupt_block":
                out = auth.report_corrupt_block(
                    self.pid, self.inc, body["range_id"], body["part"], body.get("reason", "digest_mismatch")
                )
                return Reply(out.status, {})
            out = auth.settle(self.pid, self.inc, body["fence_id"])
            return Reply(out.status, {})
        raise ValueError(f"unsupported grant method {method!r}")

    def complete_many(self, reports: list[dict]) -> list[Reply]:
        auth = self.authority_ref[0]
        outs = auth.complete_many(self.pid, self.inc, reports)
        return [Reply(o.status, {}) for o in outs]


def _bootstrap_etcd_authority(
    tmp_path: Path,
    etcd_bin: str,
    ro: dict,
    control_seed: bytes,
    manifest_store: CanonManifestStore,
    participants: list[tuple[str, int, bytes]],
    *,
    canon_root: Path | None = None,
    cidx_cache_dir: Path | None = None,
):
    """Start a real local etcd, bootstrap ``grants/0`` + ``members/0`` auth rows, elect ``E(data)``."""
    from ops.launch.fine3.local_env import ProcessTable, _allocate, start_local_etcd

    os.environ["DYN_ETCD_BIN"] = etcd_bin
    table = ProcessTable(track_descendants=True)
    ports = _allocate("127.0.0.1", 3)
    etcd = start_local_etcd(tmp_path / "etcd", table, deadline_s=20.0, client_ports=ports)
    store = EtcdControlStore(etcd["endpoints"], expected_cluster_id=int(etcd["cluster_id_hex"], 16))
    store.get(S.Partition(ro["run_id"], "grants").key("lineage"))  # establish verified cluster identity
    binding = {"v": 1, **S.binding_of(ro)}
    p_grants = S.Partition(ro["run_id"], "grants")
    p_members = S.Partition(ro["run_id"], "members")

    from mesh.control.client import Put
    def _put(key: str, val: bytes, lease: int = 0) -> None:
        res = store.txn([], [Put(key, val, lease=lease)], [])
        assert res.succeeded

    # Install lineage, policy, and canon genesis_rows in grants/0
    ro_env = envelope.sign("run-object", ro, control_seed)
    zero_cid = ids.cid(b"")
    policy = {
        "v": 1,
        "policy_seq": 1,
        "source_revision": 1,
        "run_object_cid": ids.cid(ro_env),
        "run_object_digest": ids.sha256(ro_env),
        "run_status": "TRAINING",
        "protocol_version_min": ro["protocol_version_min"],
        "protocol_version_max": ro["protocol_version_max"],
        "packages": ro["packages"],
        "packages_revoked": [],
        "admission_policy": ro["admission_policy"],
        "owner_policy": ro["owner_policy"],
        "capability_limits": zero_cid,
        "rate_limits": zero_cid,
        "partition_enablement": zero_cid,
        "source_policy_cid": ids.cid(ro_env),
        "source_policy_digest": ids.sha256(ro_env),
        "valid_from_tokens": 0,
        "rank_count": ro["rank_count"],
        "orders_cid": zero_cid,
        "controls_cid": zero_cid,
        "term": 1,
    }
    route = {
        "v": 1,
        "route_generation": 1,
        "domain": "grants",
        "partition": "0",
        "ranges": [0, 1],
        "complete_cover_digest": b"\x00" * 32,
        "run_object_cid": ids.cid(ro_env),
        "enabled": True,
        "term": 1,
    }
    _put(p_grants.key("lineage"), S.LINEAGE_BINDING.encode(binding))
    _put(p_grants.key("policy"), S.POLICY_COPY.encode(policy))
    _put(p_grants.key("route"), S.ROUTE_RECORD.encode(route))
    for suffix, val in genesis_rows(ro, manifest_store):
        _put(p_grants.key(suffix), val)

    # Install live fleet member auth rows in BOTH members/0 (for block server) and grants/0 (for DataAuthority)
    from mesh.data.grants import AGE, age_policy_digest
    now_ms = int(time.time() * 1000)
    auth_leases = []
    zero_dig = b"\x00" * 32
    for idx, (pid, inc, pub) in enumerate(participants, start=1):
        lid, _ttl = store.lease_grant(120)
        auth_leases.append(lid)
        # members/0 PARTICIPANT_RECORD + PARTICIPANT_TERM
        part_rec = {
            "v": 1,
            "participant_id": pid,
            "node_pubkey": pub,
            "incarnation": inc,
            "term": 1,
            "status": "live",
            "launch_generation": 1,
            "launch_nonce_digest": hashlib.sha256(f"nonce-{pid}".encode()).digest(),
            "token_id": f"tok-{idx}",
            "capacity_class": "spark-gb10-128",
            "package_digest": zero_dig,
            "composer_base": idx * 10,
            "composer_count": 1,
            "owner_eligibility": False,
            "admitted_unix_ms": now_ms - 5_000,
        }
        pterm_row = {
            "v": 1,
            "participant_id": pid,
            "incarnation": inc,
            "participant_term": 1,
            "term": 1,
            "status": "live",
            "source_generation": 1,
            "source_revision": 1,
            "source_digest": zero_dig,
            "role": "trainer",
            "effect_scope": "participant",
        }
        _put(p_members.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(part_rec), lease=lid)
        _put(p_members.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm_row))
        # grants/0 projected auth, pterm, age-copy
        auth_row = {
            "v": 1,
            "participant_id": pid,
            "incarnation": inc,
            "participant_term": 1,
            "lease_id": str(lid),
            "source_rev": 1,
        }
        age_row = {
            "v": 1,
            "term": 1,
            "participant_id": pid,
            "incarnation": inc,
            "admitted_unix_ms": now_ms - 600_000,
            "age_policy_digest": age_policy_digest(ro),
            "source_term": 1,
        }
        _put(p_grants.key(S.rest("auth", pid, inc)), M.AUTH_KEY.encode(auth_row), lease=lid)
        _put(p_grants.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm_row))
        _put(p_grants.key(S.rest("age-copy", pid, inc)), AGE.encode(age_row))

    def elect_leader(peer_label: str):
        peer_id = hashlib.sha256(peer_label.encode()).digest()[:16]
        cert_dig = hashlib.sha256(f"cert:{peer_label}".encode()).digest()
        elec = Election(
            store, p_grants, "data",
            peer_id=peer_id, certificate_digest=cert_dig,
            binding=binding, ttl_s=15,
            candidate_guard=lambda _tx, _r: None,
        )
        elec.expire()
        out, lead = elec.acquire()
        assert out.ok and lead is not None, f"election acquire failed: {out}"
        ms = CanonManifestStore(
            manifest_store.raw,
            manifest_store.control_pubkey,
            ro,
            require_initial_pin=False,
            canon_root=canon_root,
            cidx_cache_dir=cidx_cache_dir,
        )
        auth = DataAuthority(
            store, p_grants, binding, lead.guard, ro, ms,
            throughput=lambda _p, _i: 4000,
            supported_run_versions=(1,),
        )
        return (elec, lead), auth

    return table, etcd, store, p_grants, p_members, elect_leader


def _make_v1_canon_run_object(
    binding: dict,
    control_pub: bytes,
    signed_manifest_env: bytes,
    manifest: dict,
    *,
    urls: list[str],
    tls_sha256: bytes | None = None,
    blocks_per_grant: int = 2,
    corrupt_threshold: int = 1,
) -> dict:
    cc_pol = build_run_canon_policy(
        signed_manifest_env=signed_manifest_env,
        manifest=manifest,
        block_server_urls=urls,
        server_tls_sha256=tls_sha256,
        blocks_per_grant=blocks_per_grant,
        eval_every_steps=2,
        eval_windows_per_node=4,
        corrupt_quarantine_threshold=corrupt_threshold,
    )
    from ops.fleet.artifacts.ceremony import STAGE1_LIMITS, STAGE1_TIMING
    route_cid = ids.cid(b"route-spec")
    route_dig = ids.sha256(b"route-spec")
    limits = dict(STAGE1_LIMITS)
    limits.update(max_parts_per_range=60, replay_window_keys=256, archive_reserve_keys=8)
    return S.RUN_OBJECT.validate({
        "v": 1,
        **binding,
        "protocol_version_min": 1,
        "protocol_version_max": 1,
        "domain_version": 1,
        "geometry": {"layers": 2, "experts": 4, "B": 4, "slots": 8},
        "packages": [{"digest": hashlib.sha256(b"pkg").digest(), "valid_from_token": 0}],
        "norm_max": cbor.f64be(100.0),
        "admission_policy": "token-v1",
        "allowed_capacity_classes": ["spark-gb10-128"],
        "token_issuer_kids": [ids.kid(control_pub)],
        "rank_count": 8,
        "weight_mode": "equal-node",
        "quorum_f_num": 1,
        "quorum_f_den": 2,
        "w_min": 1,
        "max_outstanding_ranges": 2,
        "young_outstanding_ranges": 1,
        "probation_windows": 1800,
        "abandon_budget_ppm": 5000,
        "lead_fleet_tokens": 64_000_000,
        "lead_young_tokens": 16_000_000,
        "lead_young_inc_tokens": 8_000_000,
        "max_range_tokens": 64_000_000,
        "max_part_tokens": 1_000_000,
        "replay_window_keys": 256,
        "max_parts_per_range": 60,
        "archive_reserve_keys": 8,
        "retained_head_window": 64,
        "route_generation": 1,
        "route_map_cid": route_cid,
        "route_map_digest": route_dig,
        "owner_policy": "ss-10",
        "capability_policy": "class-caps",
        "durability_mode": "two-copy",
        "diversity_mode": "operator",
        "timing": dict(STAGE1_TIMING),
        "limits": limits,
        "selection": {},
        "rendezvous_enabled": False,
        "failpoints": False,
        "genesis_seed": hashlib.sha256(b"genesis-seed").digest(),
        "canon_corpus": cc_pol,
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_p1_3_assembler_parity_and_cross_stage_cap_carryover(tmp_path: Path):
    """P1-3: Multi-stage planner matches assembler.py exact quotas, cap carryover, S3 bound, and work budgets."""
    from ops.data.corpus10t.canon.assembler import assemble

    canon_root = tmp_path / "canon"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=32, tokens_per_block=4096, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "pd_news", n_blocks=8, tokens_per_block=4096, lane="news_ocr", domain="books", seed_offset=2)
    _write_synthetic_member(canon_root, "cp_ubuntu_irc", n_blocks=8, tokens_per_block=4096, lane="dialogue", domain="dialogue", seed_offset=3)
    _write_synthetic_member(canon_root, "d3_stack_00", n_blocks=32, tokens_per_block=4096, lane="code", domain="code", seed_offset=4)
    _write_synthetic_member(canon_root, "eso_s", n_blocks=4, tokens_per_block=4096, lane="esoteric", domain="books", seed_offset=5)

    stages = [("S1", 160_000), ("S2", 160_000), ("S3a", 80_000), ("S3b", 40_000)]
    manifests, asm_plan = build_multi_stage_plan(
        canon_root,
        stages=stages,
        budget_point="5T",
        relaxed_caps=False,
        allow_planned_late_reservation=False,
    )

    # 1. Verify cumulative traversals across S1+S2+S3a+S3b NEVER exceed non-exempt caps!
    cum: dict[str, int] = {}
    uniq: dict[str, int] = {}
    caps: dict[str, float] = {}
    s3_tok: dict[str, int] = {}
    for sname, m in manifests.items():
        for row in m["members"]:
            name = row["member"]
            cum[name] = cum.get(name, 0) + int(row["stage_quota_tokens"])
            uniq[name] = int(row["tokens"])
            caps[name] = float(row["cap"])
            if sname.startswith("S3"):
                s3_tok[name] = s3_tok.get(name, 0) + int(row["stage_quota_tokens"])

    assert cum["pd_news"] / uniq["pd_news"] <= 1.0 + 1e-6, "pd_news exceeded run cap 1.0 across stages!"
    assert cum["cp_ubuntu_irc"] / uniq["cp_ubuntu_irc"] <= 2.0 + 1e-6, "cp_ubuntu_irc exceeded run cap 2.0 across stages!"
    for name, s3q in s3_tok.items():
        if not name.startswith("eso_"):
            assert s3q / uniq[name] <= min(caps[name], 3.0) + 1e-6, f"{name} exceeded S3a+S3b <= min(cap, 3.0)"

    # 2. Run actual ops/data/corpus10t/canon/assembler.py check_only=True on the emitted plan!
    rep = assemble(str(canon_root), asm_plan, check_only=True)
    assert rep["ok"], f"assembler.py rejected schedule plan: {rep['problems']}"
    # Compare per-member stage quotas between canon_schedule and assembler.py
    for name in ("fwhq_sel", "pd_news", "cp_ubuntu_irc", "d3_stack_00"):
        asm_q = rep["members"][name]["quotas"]
        sched_q = [
            next((int(r["stage_quota_tokens"]) for r in manifests[s]["members"] if r["member"] == name), 0)
            for s, _ in stages
        ]
        for aq, sq in zip(asm_q, sched_q):
            assert abs(aq - sq) <= max(2048, int(0.05 * max(1, aq))), (
                f"assembler quota mismatch for {name}: asm={asm_q} vs sched={sched_q}"
            )


def test_p1_4_late_member_remaining_mix_and_no_tail(tmp_path: Path):
    """P1-4: Mid-stage late member admission re-plans SWRR weights from remaining quota (no single-member tail)."""
    canon_root = tmp_path / "canon"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=20, tokens_per_block=4096, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "d3_stack_00", n_blocks=10, tokens_per_block=4096, lane="code", domain="code", seed_offset=2)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=30, tokens_per_block=4096, lane="code", domain="code", seed_offset=3)

    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=200_000,
        member_filter=["fwhq_sel", "d3_stack_00"], allow_planned_late_reservation=False,
    )
    # Simulate 60% of stage already consumed by wave-0 members
    consumed = {r["member"]: int(r["stage_quota_tokens"] * 0.60) for r in m0["members"]}
    m1 = admit_members(
        m0, canon_root,
        activate_at_clock=sum(consumed.values()),
        member_filter=["stackv3_hyg"],
        consumed_tokens=consumed,
    )
    by_name = {r["member"]: r for r in m1["members"]}
    assert "stackv3_hyg" in by_name
    # stackv3_hyg has 0 consumed, so its remaining weight MUST exceed its whole-stage quota share!
    sv3 = by_name["stackv3_hyg"]
    whole_share = sv3["stage_quota_tokens"] / m1["stage_tokens"]
    rem_share = sv3["remaining_quota_tokens"] / m1["remaining_stage_tokens"]
    assert abs(sv3["weight"] - rem_share) < 1e-4, f"weight {sv3['weight']} != remaining share {rem_share}"
    assert sv3["weight"] > whole_share * 1.25, "late member weight was NOT boosted to finish synchronously!"


def test_p1_5_val_decontam_real_check_and_ci_sizing(tmp_path: Path):
    """P1-5: Real gid intersection check catches leaks and passes when disjoint; CI sizing helper exact."""
    canon_root = tmp_path / "canon"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=4096, lane="web", domain="web", seed_offset=1, gid_base=5000)
    m = build_stage_manifest(canon_root, stage="S1", target_stage_tokens=50_000, allow_planned_late_reservation=False)

    # Disjoint gids -> verified=True, leaked_count=0
    clean = verify_decontam_against_sidecars(canon_root, m, {"fwhq_sel": {999_999_001, 999_999_002}})
    assert clean["verified"] is True and clean["leaked_count"] == 0

    # Leaked gid present in served sidecar -> verified=False, leaked_count > 0
    leaked = verify_decontam_against_sidecars(canon_root, m, {"fwhq_sel": {105_001}})
    assert leaked["verified"] is False and leaked["leaked_count"] > 0

    # CI sizing for 95% interval half-width < 0.02 nat
    assert required_windows_for_ci(0.50, half_width_nats=0.02) == 2401
    assert required_windows_for_ci(0.65, half_width_nats=0.02) == 4058


def test_cidx_mmap_and_mode1_no_online_key_and_fleet_auth_tls(tmp_path: Path):
    """P0-4 + P1-1 + P1-2: Mode 1 CIDX mmap serves with ZERO online key over TLS + fleet auth + replica cache."""
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=8, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "d3_stack_00", n_blocks=8, tokens_per_block=8192, lane="code", domain="code", seed_offset=2)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=8, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-seed-p11").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-p11").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-p11").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-p11").hexdigest()[:32],
    }

    manifest = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=500_000,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    m_json = tmp_path / "manifest.json"
    m_cbor = tmp_path / "manifest.cbor"
    m_json.write_text(json.dumps(manifest), encoding="utf-8")
    m_cbor.write_bytes(signed_env)

    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls", san_ips=["127.0.0.1"])

    node_seed = hashlib.sha256(b"admitted-node-1").digest()
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    rogue_seed = hashlib.sha256(b"rogue-node").digest()

    replica_seed = hashlib.sha256(b"replica-node").digest()
    replica_pub = envelope.pubkey_of_seed(replica_seed)
    replica_pid = ids.participant_id(replica_pub)

    admitted = {(node_pid, 1): node_pub, (replica_pid, 1): replica_pub}
    auth = FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted.get((p, i)))

    origin = serve_canon(
        canon_root, m_json,
        signed_manifest_path=m_cbor, control_pubkey=control_pub,
        val_dir=val_dir, cidx_cache_dir=cidx_dir,
        host="127.0.0.1", port=0,
        authenticator=auth, tls_cert=cert, tls_key=key,
    )
    origin_host, origin_port = origin.start_background()
    origin_url = f"https://{origin_host}:{origin_port}"

    def _sign(seed: bytes):
        def _fn(method: str, path: str) -> dict[str, str]:
            return sign_block_http_request(
                method=method, path=path, node_seed=seed, incarnation=1,
                binding=binding, timestamp_ms=int(time.time() * 1000), nonce=os.urandom(12).hex(),
            )
        return _fn

    replica = serve_canon_replica(
        origin_url, tmp_path / "replica_cache",
        host="127.0.0.1", port=0,
        authenticator=FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted.get((p, i))),
        upstream_auth_signer=_sign(replica_seed),
        upstream_tls_sha256=tls_sha,
        tls_cert=cert, tls_key=key,
    )
    rep_host, rep_port = replica.start_background()
    rep_url = f"https://{rep_host}:{rep_port}"

    try:
        # 1. Unauthenticated client refused (401)
        unauth_cli = CanonHttpClient([origin_url], tls_cert_sha256=tls_sha)
        with pytest.raises(DynError) as exc_info:
            unauth_cli.get("/v1/block/fwhq_sel/0")
        assert exc_info.value.status == D.REFUSED_AUTH

        # 2. Rogue (unadmitted) Ed25519 identity refused (401)
        rogue_cli = CanonHttpClient([origin_url], auth_signer=_sign(rogue_seed), tls_cert_sha256=tls_sha)
        with pytest.raises(DynError) as exc_info2:
            rogue_cli.get("/v1/block/fwhq_sel/0")
        assert exc_info2.value.status == D.REFUSED_AUTH

        # 3. Wrong TLS cert pin refused!
        bad_pin_cli = CanonHttpClient([origin_url], auth_signer=_sign(node_seed), tls_cert_sha256=b"\x00" * 32)
        with pytest.raises(CanonBlockIntegrityError):
            bad_pin_cli.get("/v1/block/fwhq_sel/0")

        # 4. Admitted fleet node succeeds over TLS via replica (populates cache) + second read hits replica cache!
        good_cli = CanonHttpClient([rep_url, origin_url], auth_signer=_sign(node_seed), tls_cert_sha256=tls_sha)
        st, _h, frame1, used = good_cli.get("/v1/block/fwhq_sel/0")
        assert st == 200 and used == rep_url and len(frame1) > 100
        st2, _h2, frame2, _ = good_cli.get("/v1/block/fwhq_sel/0")
        assert st2 == 200 and frame2 == frame1
        assert replica.store.status_dict()["cache_hits"] >= 1
        assert origin.store.status_dict()["mode1_sealed"] is True

        # 5. Validation artifact fetch + RunObject tamper refusal (P1-5)
        ro = _make_v1_canon_run_object(binding, control_pub, signed_env, manifest, urls=[rep_url, origin_url], tls_sha256=tls_sha)
        verified_vals = verify_and_fetch_val_artifacts(good_cli, ro, tmp_path / "node_val_cache")
        assert "val_mix_s1" in verified_vals
        # Tamper 1 byte in cached val binary -> MUST refuse with REFUSED_DIGEST
        bp = verified_vals["val_mix_s1"][0]
        raw_v = bytearray(bp.read_bytes())
        raw_v[0] ^= 0xFF
        bp.write_bytes(bytes(raw_v))
        with pytest.raises(DynError) as exc_v:
            verify_run_val_artifact(ro, "val_mix_s1", bp)
        assert exc_v.value.status == D.REFUSED_DIGEST

        # 6. 200 concurrent simulated clients pulling concurrently over TLS keep-alive (P0-4!)
        def _worker(wid: int) -> int:
            cli = CanonHttpClient([origin_url], auth_signer=_sign(node_seed), tls_cert_sha256=tls_sha, timeout_s=15.0)
            try:
                mname = "fwhq_sel" if wid % 2 == 0 else "d3_stack_00"
                b = wid % 8
                s, _, body, _ = cli.get(f"/v1/block/{mname}/{b}")
                assert s == 200 and len(body) > 100
                return len(body)
            finally:
                cli.close()

        with ThreadPoolExecutor(max_workers=200) as pool:
            sizes = list(pool.map(_worker, range(200)))
        assert len(sizes) == 200 and all(sz > 100 for sz in sizes)
        st_origin = origin.store.status_dict()
        assert st_origin["cidx_builds"] <= 2, f"expected at most 1 lazy CIDX build per file, got {st_origin['cidx_builds']}"
        assert st_origin["cidx_hits"] >= 198, f"expected CIDX cache hits across 200 clients, got {st_origin['cidx_hits']}"
    finally:
        replica.server_close()
        origin.server_close()


def test_etcd_data_authority_end_to_end_outage_failover_corrupt_resume_and_revision(tmp_path: Path):
    """Unified etcd DataAuthority proof: P0-1, P0-2 (outage), P0-3 (exact resume), P1-4 (rev+failover), P1-6 (corrupt)."""
    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("etcd binary not available")

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=10, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "d3_stack_00", n_blocks=10, tokens_per_block=8192, lane="code", domain="code", seed_offset=2)
    _write_synthetic_member(canon_root, "owm", n_blocks=10, tokens_per_block=8192, lane="math", domain="math", seed_offset=3)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=4, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-e2e").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-e2e").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-e2e").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-e2e").hexdigest()[:32],
    }

    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=500_000,
        member_filter=["fwhq_sel", "d3_stack_00"],
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    m_json = tmp_path / "manifest.json"
    m_cbor = tmp_path / "manifest.cbor"
    m_json.write_text(json.dumps(m0), encoding="utf-8")
    m_cbor.write_bytes(m0_env)

    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls", san_ips=["127.0.0.1"])
    node_a_seed = hashlib.sha256(b"node-a").digest()
    node_a_pub = envelope.pubkey_of_seed(node_a_seed)
    node_a_pid = ids.participant_id(node_a_pub)

    node_b_seed = hashlib.sha256(b"node-b").digest()
    node_b_pub = envelope.pubkey_of_seed(node_b_seed)
    node_b_pid = ids.participant_id(node_b_pub)

    rep_seed = hashlib.sha256(b"rep-0").digest()
    rep_pub = envelope.pubkey_of_seed(rep_seed)
    rep_pid = ids.participant_id(rep_pub)

    # Start origin + replica servers (bound to ephemeral ports first so URLs go into RunObject)
    # Use a shared mutable authenticator ref that points to etcd once started
    admitted_map = {(node_a_pid, 1): node_a_pub, (node_b_pid, 1): node_b_pub, (rep_pid, 1): rep_pub}
    auth_origin = FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted_map.get((p, i)))
    origin = serve_canon(
        canon_root, m_json, signed_manifest_path=m_cbor, control_pubkey=control_pub,
        val_dir=val_dir, cidx_cache_dir=cidx_dir, host="127.0.0.1", port=0,
        authenticator=auth_origin, tls_cert=cert, tls_key=key,
    )
    oh, op = origin.start_background()
    origin_url = f"https://{oh}:{op}"

    def _signer(seed: bytes, inc: int = 1):
        def _fn(method: str, path: str) -> dict[str, str]:
            return sign_block_http_request(
                method=method, path=path, node_seed=seed, incarnation=inc,
                binding=binding, timestamp_ms=int(time.time() * 1000), nonce=os.urandom(12).hex(),
            )
        return _fn

    replica = serve_canon_replica(
        origin_url, tmp_path / "rep_cache", host="127.0.0.1", port=0,
        authenticator=FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted_map.get((p, i))),
        upstream_auth_signer=_signer(rep_seed), upstream_tls_sha256=tls_sha,
        tls_cert=cert, tls_key=key,
    )
    rh, rp = replica.start_background()
    rep_url = f"https://{rh}:{rp}"

    ro = _make_v1_canon_run_object(
        binding, control_pub, m0_env, m0,
        urls=[rep_url, origin_url], tls_sha256=tls_sha,
        blocks_per_grant=2, corrupt_threshold=1,
    )
    # P0-1: Verify RunObject size is tiny and constant (< 4 KiB)!
    assert len(cbor.encode(ro)) < 4096

    ms0 = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    table, _etcd, _store, _pg, _pm, elect_leader = _bootstrap_etcd_authority(
        tmp_path, etcd_bin, ro, control_seed, ms0,
        [(node_a_pid, 1, node_a_pub), (node_b_pid, 1, node_b_pub)],
        canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )
    elec1, auth1 = elect_leader("relay-0")
    auth_ref = [auth1]
    elec2 = None
    stream_a = None
    stream_a_resumed = None

    try:
        tr_a = _LocalDataAuthorityTransport(auth_ref, node_a_pid, 1)
        state_a = tmp_path / "node_a_grants.cbor"
        client_a = TrainerDataClient(
            node_a_pid, 1, ro, ms0, tr_a,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=state_a,
        )
        http_a = CanonHttpClient([rep_url, origin_url], auth_signer=_signer(node_a_seed), tls_cert_sha256=tls_sha, timeout_s=5.0)
        stream_a = CanonFleetStream(
            participant_id=node_a_pid, incarnation=1, run_object=ro, manifest_store=ms0,
            client=client_a, http_client=http_a, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
            cursor_path=tmp_path / "node_a.cursor.json",
        )

        # Pull 1 batch (first half of 8192-tok block), save checkpoint cursor mid-block!
        b0 = None
        for _ in range(40):
            b0 = stream_a.pull(timeout_s=0.25)
            if b0 is not None:
                break
        assert b0 is not None
        stream_a.note_trained(b0)
        ckpt_cursor = stream_a.cursor_snapshot()
        assert ckpt_cursor["token_offset"] == 4096, f"expected mid-block cursor 4096, got {ckpt_cursor}"

        # Pull 2 more batches (completing the first block & advancing into second block) so range advances past ckpt_cursor!
        ref_batches = []
        for _ in range(2):
            bx = None
            for _ in range(40):
                bx = stream_a.pull(timeout_s=0.25)
                if bx is not None:
                    break
            assert bx is not None
            stream_a.note_trained(bx)
            ref_batches.append(bx.inputs)
        stream_a.close()

        # P0-3: Same-incarnation restart from OLDER checkpoint cursor (ckpt_cursor was at batch 1, range already advanced!)
        # MUST NOT throw REFUSED_STATE: range not held, AND must emit EXACT same next tokens (no duplicate, no gap)!
        client_a_res = TrainerDataClient(
            node_a_pid, 1, ro, ms0, tr_a,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=state_a,
        )
        http_a_res = CanonHttpClient([rep_url, origin_url], auth_signer=_signer(node_a_seed), tls_cert_sha256=tls_sha, timeout_s=5.0)
        stream_a_resumed = CanonFleetStream(
            participant_id=node_a_pid, incarnation=1, run_object=ro, manifest_store=ms0,
            client=client_a_res, http_client=http_a_res, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
            initial_cursor=ckpt_cursor,
        )
        res_b1 = None
        for _ in range(40):
            res_b1 = stream_a_resumed.pull(timeout_s=0.25)
            if res_b1 is not None:
                break
        assert res_b1 is not None
        assert res_b1.inputs == ref_batches[0], "P0-3 FAILED: resumed token stream diverged from exact next token!"
        stream_a_resumed.note_trained(res_b1)  # Must NOT raise REFUSED_STATE: range not held!

        # P1-6: Deliberately corrupt ONE cached .cnbk file on replica -> node refuses digest loudly and fails over to origin!
        cached_files = list((tmp_path / "rep_cache" / "blocks").rglob("*.cnbk"))
        # Corrupt all cached files on replica and a future block on replica cache by pre-seeding corrupt .cnbk
        for cf in cached_files:
            raw_c = bytearray(cf.read_bytes())
            raw_c[-1] ^= 0xAA
            cf.write_bytes(bytes(raw_c))
        # Also test direct corrupt fetch refusal + failover to healthy origin
        test_member = "fwhq_sel"
        corrupt_path = tmp_path / "rep_cache" / "blocks" / test_member / "5.cnbk"
        corrupt_path.parent.mkdir(parents=True, exist_ok=True)
        good_frame = origin.store.get_block_frame(test_member, 5)
        bad_frame = bytearray(good_frame)
        bad_frame[-10] ^= 0xFF
        corrupt_path.write_bytes(bytes(bad_frame))
        # Fetching via stream_a_resumed._fetch_and_verify_block hits replica first (digest refusal -> loud log) and succeeds via origin!
        from mesh.data.canon_schedule import seam_safe_epoch_block
        tb = m0["members"][0]["train_blocks"]
        # Find rank for block_idx 5 in epoch 0 of fwhq_sel
        rank5 = next(r for r in range(tb) if seam_safe_epoch_block(binding["run_genesis_id"], test_member, tb, 0, r) == 5)
        fb = stream_a_resumed._fetch_and_verify_block({
            "range_id": "0" * 32, "part": 0, "tokens": 8192,
            "member": test_member, "epoch": 0, "rank": rank5, "block_idx": 5, "manifest_revision": 0,
        })
        assert fb.url_used == origin_url, f"expected failover to origin_url, got {fb.url_used}"
        assert stream_a_resumed.integrity_failures >= 1

        # P0-2: Stop BOTH replica and origin briefly (server outage), verify node waits without fencing, then restart origin and continue!
        replica.server_close()
        origin.server_close()
        # Drain ready_q if buffered (marking trained so lead quota frees up normally)
        while True:
            b_buf = stream_a_resumed.pull(timeout_s=0.1)
            if b_buf is None:
                break
            stream_a_resumed.note_trained(b_buf)
        time.sleep(1.2)
        assert stream_a_resumed.client.state["fence_id"] is None, "P0-2 FAILED: node fenced during server outage!"
        # Restart origin on SAME port
        origin = serve_canon(
            canon_root, m_json, signed_manifest_path=m_cbor, control_pubkey=control_pub,
            val_dir=val_dir, cidx_cache_dir=cidx_dir, host="127.0.0.1", port=op,
            authenticator=auth_origin, tls_cert=cert, tls_key=key,
        )
        origin.start_background()
        recovered = None
        for _ in range(60):
            recovered = stream_a_resumed.pull(timeout_s=0.25)
            if recovered is not None:
                break
        assert recovered is not None, "P0-2 FAILED: stream did not recover after block server restarted!"
        stream_a_resumed.note_trained(recovered)

        # P1-4 + Leader Failover: Stage rev=1 admitting 'owm', KILL leader-1, elect leader-2, verify rev=1 persists and activates!
        st_before = auth1.canon_status()
        consumed_now = st_before["members_allocated"]
        m1 = admit_members(
            ms0.manifest, canon_root,
            activate_at_clock=st_before["counters"]["served"],
            member_filter=["owm"],
            seal_block_merkle=True, merkle_cache_dir=cidx_dir,
            consumed_tokens=consumed_now,
        )
        m1_env = sign_canon_manifest(m1, binding=binding, seed=control_seed)
        stage_out = auth1.stage_canon_revision(m1_env)
        assert stage_out.ok, f"stage_canon_revision failed: {stage_out}"
        m_json.write_text(json.dumps(m1), encoding="utf-8")
        m_cbor.write_bytes(m1_env)
        origin.store.reload_manifest(force=True)

        # Kill DataAuthority leader 1 (crash-style lease revoke, no clean resign) and elect leader 2 via T-56.X!
        elec1[1].keeper.stop(revoke=True)
        elec2, auth2 = elect_leader("relay-1")
        auth_ref[0] = auth2
        # Verify conservation & pending revision survived leader failover!
        st_after_failover = auth2.canon_status()
        assert st_after_failover["conservation_ok"]
        assert st_after_failover["pending_revision"] is not None
        assert st_after_failover["pending_revision"]["revision"] == 1

        # Issue a new grant on leader 2 via Node B's TrainerDataClient -> atomically activates rev=1!
        tr_b = _LocalDataAuthorityTransport(auth_ref, node_b_pid, 1)
        client_b = TrainerDataClient(
            node_b_pid, 1, ro, auth2.manifest, tr_b,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=tmp_path / "node_b_grants.cbor",
        )
        g_b = client_b.issue()
        assert g_b["visit_interval"]["manifest_revision"] == 1
        assert auth2.audit()["served"] == (
            auth2.audit()["completed"] + auth2.audit()["abandoned"] + auth2.audit()["outstanding"]
        )

        # P1-6: Node B reports corrupt block (part 0) via TrainerDataClient and the authority's own check of its
        # corpus copy confirms it (learner reports alone never quarantine) -> unit quarantined in etcd without fencing Node B!
        auth2.manifest.verify_block_trusted = lambda _member, _block_idx: "corrupt"
        rep_out = client_b.report_corrupt(g_b["range_id"], 0, reason="digest_mismatch")
        assert rep_out.ok
        st_q = auth2.canon_status()
        assert len(st_q["quarantined"]) == 1
        assert st_q["conservation_ok"]
        # Node B is NOT fenced: it completes remaining part 1 of g_b and issues another grant cleanly!
        parts_gb = auth2.manifest.parts(g_b["visit_interval"])
        if len(parts_gb) > 1:
            client_b.record_completed(g_b["range_id"], 1, int(parts_gb[1]["tokens"]))
            res_list = client_b.flush()
            assert res_list and all(r.ok for r in res_list), f"Node B flush failed: {res_list}"
        g_b2 = client_b.issue()
        assert g_b2 is not None and g_b2["range_id"] != g_b["range_id"]
        assert auth2.audit()["served"] == (
            auth2.audit()["completed"] + auth2.audit()["abandoned"] + auth2.audit()["outstanding"]
        )
    finally:
        if stream_a_resumed is not None:
            stream_a_resumed.close()
        if stream_a is not None:
            stream_a.close()
        try:
            replica.server_close()
        except Exception:
            pass
        try:
            origin.server_close()
        except Exception:
            pass
        if elec2 is not None:
            elec2[1].keeper.stop(revoke=True)
        else:
            elec1[1].keeper.stop(revoke=True)
        table.close()


def test_cidx_concurrent_cold_acquire_counts_double_checked_hits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Concurrent cold CIDX acquires waiting on block_lock must count as cidx_hits on the double-checked path."""
    import mesh.data.canon_server as CS

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=8192, lane="web", domain="web", seed_offset=11)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=4, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-cidx-dcl").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-dcl").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-dcl").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-dcl").hexdigest()[:32],
    }
    manifest = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=500_000,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    m_json = tmp_path / "manifest.json"
    m_cbor = tmp_path / "manifest.cbor"
    m_json.write_text(json.dumps(manifest), encoding="utf-8")
    m_cbor.write_bytes(signed_env)

    # Clear pre-built CIDX files so the first _acquire_cidx triggers build_cidx under block_lock.
    for p in cidx_dir.glob("*.cidx"):
        p.unlink()

    origin = serve_canon(
        canon_root, m_json,
        signed_manifest_path=m_cbor, control_pubkey=control_pub,
        val_dir=val_dir, cidx_cache_dir=cidx_dir,
        host="127.0.0.1", port=0,
    )
    try:
        real_build = CS.build_cidx
        in_build = threading.Event()
        release_build = threading.Event()

        def _gated_build(*args, **kwargs):
            in_build.set()
            assert release_build.wait(timeout=10.0), "timed out waiting to release build_cidx"
            return real_build(*args, **kwargs)

        monkeypatch.setattr(CS, "build_cidx", _gated_build)

        n_waiters = 9
        waiters_started = threading.Barrier(n_waiters + 1)

        def _first() -> bytes:
            return origin.store.get_block_frame("fwhq_sel", 0)

        def _waiter(idx: int) -> bytes:
            waiters_started.wait(timeout=10.0)
            return origin.store.get_block_frame("fwhq_sel", idx % 4)

        with ThreadPoolExecutor(max_workers=n_waiters + 1) as pool:
            f0 = pool.submit(_first)
            assert in_build.wait(timeout=10.0), "first thread did not enter build_cidx"
            w_futs = [pool.submit(_waiter, i) for i in range(n_waiters)]
            waiters_started.wait(timeout=10.0)
            # Let all waiters pass the first _cidx_lock check and queue on block_lock.
            time.sleep(0.15)
            release_build.set()
            frames = [f0.result(timeout=10.0)] + [f.result(timeout=10.0) for f in w_futs]

        assert len(frames) == n_waiters + 1 and all(len(fr) > 100 for fr in frames)
        st = origin.store.status_dict()
        assert st["cidx_builds"] == 1, st
        assert st["cidx_misses"] == 1, st
        assert st["cidx_hits"] == n_waiters, (
            f"expected all {n_waiters} waiters to be counted as cidx_hits, got {st['cidx_hits']} (status={st})"
        )
        assert st["cidx_hits"] + st["cidx_misses"] == n_waiters + 1, st
    finally:
        origin.server_close()
