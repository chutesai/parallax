"""Trusted-side backbone checkpointing, verification, inference export, and restore.

Reads ONLY published records from a running (or stopped) production run on the trusted
side — never from live processes' memory and never locking or writing inside the live
run directory:

1. ``create_backbone_checkpoint``:
   - Verifies ``WORK/run/run-object.cbor`` under ``--root-pub`` and ``WORK/trunk_genesis``
     under the sealed ``legacy_trunk_home.genesis_sha256``.
   - Copies relay SQLite stores (``backbone.sqlite``, ``backbone.trunk_proofs.sqlite``,
     ``backbone.evl.sqlite`` + WALs) out to scratch via non-blocking ``snapshot_sqlite``.
   - Verifies every trunk version record chain from genesis to the named target version
     (relay agreement, ``prev_digest`` chain, BOTH home Ed25519 signatures) and
     materializes every trunk fragment (including the router fragment) at that exact
     version, verifying every fragment state digest against the signed record.
   - Reconstructs every routed expert from published EVL keyframes/patches on the relays
     (verifying CID, artifact manifest, and state checksum) with fallback to the sealed
     ``WORK/owner_genesis_bank`` (or verified step-0 export) for experts not yet folded.
   - Writes an atomic, digest-verified checkpoint directory (``mesh-backbone-checkpoint:1``)
     with ``manifest.json``, ``manifest.sha256``, ``model_config.json``, ``layouts.json``,
     ``trunk/f<p>.bin``, and ``experts/<wire_key>.frame``.

2. ``verify_backbone_checkpoint``:
   - Re-hashes ``manifest.sha256``, every file's SHA-256 and byte length, every trunk
     fragment's state digest, and every expert artifact's manifest and state checksum.

3. ``export_inference_from_backbone_checkpoint``:
   - Verifies the backbone checkpoint first, then invokes the release tooling's
     ``relay_model_export.export_model`` (``mesh-relay-inference-export:1``) or
     ``export_compact_model`` (``mesh-relay-compact-export:1``) with the authoritative
     ``MeshModel`` inference census and verifies the resulting export via ``load_export``
     or ``verify_compact_export``.

4. ``load_checkpoint_tensors_for_restore``:
   - Verifies the backbone checkpoint and decodes every trunk/router tensor and every
     routed expert's ternary codes + FP32 scales so ``export_spark_genesis`` can seed
     a brand-new production fleet from that exact state.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

from mesh.model.config import MeshModelConfig as MainModelConfig, model_config_payload
from mesh.participant.backends.spark_native.optimized_recipe import shape_config
from mesh.participant.backends.synthetic.layout import (
    fragment_digest_from_raw_bytes,
    load_layouts_from_genesis,
)
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.expert_owner_host_genesis import GenesisBank, sealed_digest as sealed_genesis_bank_digest
from mesh.runtime.export_init import genesis_identity_sha256
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
)
from mesh.runtime.pack_producer import (
    PACK_SCHEMA,
    canonical_json,
    doc_sha256,
    layout_sha256,
    pack_manifest_sha256,
    sha256_file,
)
from mesh.runtime.relay_model_export import (
    export_compact_model,
    export_model,
    layout_document,
    load_export,
    verify_compact_export,
)
from mesh.runtime.trunk_syncer import install as trunk_install
from mesh.runtime.trunk_syncer import router_avg as _router_avg

SCHEMA = "mesh-backbone-checkpoint:1"
_SPLIT_KEY = re.compile(r"(.+)::last\[(\d+):(\d+)\]")


class BackboneCheckpointError(RuntimeError):
    """Raised when a backbone checkpoint cannot be created, verified, exported, or restored."""


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def _b2_cid(raw: bytes) -> str:
    return "b2:" + hashlib.blake2b(raw, digest_size=32).hexdigest()


def _blob_relpath(cid: str) -> str:
    digest = str(cid).split(":", 1)[-1]
    return os.path.join(digest[:2], digest[2:4], digest)


def _is_router_fp32_layout(layout: Any) -> bool:
    return bool(getattr(layout, "is_router_fragment", False)) and any(
        str(k).endswith("router.qb_beta") or str(k).startswith("qb_beta.")
        for k in getattr(layout, "key_order", ())
    )


def _find_blob_bytes(cid: str, blob_roots: Sequence[Path], offer_store: Path | None = None) -> bytes | None:
    rel = _blob_relpath(cid)
    candidates: list[Path] = []
    if offer_store is not None:
        candidates.append(offer_store / "published" / rel)
    for root in blob_roots:
        candidates.append(root / rel)
    for p in candidates:
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            continue
        if _b2_cid(raw) == str(cid):
            return raw
    return None


def _decode_trunk_absolute_raw(layout: Any, raw: bytes, *, is_fp32: bool) -> bytes:
    """Normalize a trunk absolute (raw bf16/fp32 or MTS1 state blob) into raw flat bytes."""
    numel = int(layout.numel)
    expected_len = numel * (4 if is_fp32 else 2)
    if len(raw) == expected_len and raw[:4] != b"MTS1":
        return raw
    if raw[:4] == b"MTS1":
        from mesh.runtime.pack_producer import _decode_absolute

        flat = _decode_absolute(layout, raw)
        want_dtype = torch.float32 if is_fp32 else torch.bfloat16
        flat = flat.to(dtype=want_dtype).contiguous().reshape(-1)
        out = flat.view(torch.uint8).numpy().tobytes()
        if len(out) != expected_len:
            raise BackboneCheckpointError(
                f"fragment {layout.fragment_id}: decoded MTS1 length {len(out)} != {expected_len}"
            )
        return out
    raise BackboneCheckpointError(
        f"fragment {layout.fragment_id}: absolute blob has {len(raw)} bytes, expected {expected_len}"
    )


def _collect_evl_relays(
    relay_dirs: Sequence[Path],
    run_id: str,
    scratch: Path,
) -> dict[str, Any]:
    """Read EVL expert_snapshots and expert_log across relays via non-blocking snapshot_sqlite."""
    from ops.launch.fine3.check_run_trunk import open_copy, snapshot_sqlite

    snapshots: dict[tuple[str, int], dict[str, Any]] = {}
    log_rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    patch_edges: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    relays_seen = 0
    for idx, rd in enumerate(relay_dirs):
        evl_src = rd / "backbone.evl.sqlite"
        if not evl_src.is_file():
            continue
        dst_dir = scratch / f"evl_{idx}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        evl_dst = dst_dir / "backbone.evl.sqlite"
        if not snapshot_sqlite(evl_src, evl_dst):
            continue
        relays_seen += 1
        db = open_copy(evl_dst)
        try:
            tables = {
                row[0]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "expert_snapshots" in tables:
                snap_cols = {row[1] for row in db.execute("PRAGMA table_info(expert_snapshots)")}
                snap_ts_expr = "created_at" if "created_at" in snap_cols else "0.0"
                for wire_key, version, checksum, cid, nbytes, ts_s in db.execute(
                    f"SELECT wire_key, version, checksum, cid, nbytes, {snap_ts_expr} FROM expert_snapshots WHERE run_id=?",
                    (run_id,),
                ):
                    key = (str(wire_key), int(version))
                    row = {
                        "wire_key": str(wire_key),
                        "version": int(version),
                        "checksum": str(checksum),
                        "cid": str(cid),
                        "nbytes": int(nbytes),
                        "ts_s": float(ts_s or 0.0),
                        "relay": str(rd),
                    }
                    prev = snapshots.get(key)
                    if prev is not None and prev["checksum"] != row["checksum"]:
                        raise BackboneCheckpointError(
                            f"EVL snapshot fork for {wire_key} v{version}: "
                            f"{prev['checksum']} ({prev['relay']}) vs {row['checksum']} ({rd})"
                        )
                    if prev is None:
                        snapshots[key] = row
                    elif row["ts_s"] > 0.0 and (prev["ts_s"] <= 0.0 or row["ts_s"] < prev["ts_s"]):
                        prev["ts_s"] = row["ts_s"]
            if "expert_log" in tables:
                log_cols = {row[1] for row in db.execute("PRAGMA table_info(expert_log)")}
                log_ts_expr = "stored_at" if "stored_at" in log_cols else "0.0"
                for (
                    wire_key,
                    kind,
                    base_v,
                    new_v,
                    base_cs,
                    new_cs,
                    writer_term,
                    mem_epoch,
                    update_id,
                    cid,
                    nbytes,
                    ts_s,
                ) in db.execute(
                    "SELECT wire_key, kind, base_version, new_version, base_checksum, new_checksum, "
                    f"writer_term, membership_epoch, update_id, cid, nbytes, {log_ts_expr} "
                    "FROM expert_log WHERE run_id=? ORDER BY new_version ASC, lsn ASC",
                    (run_id,),
                ):
                    row = {
                        "wire_key": str(wire_key),
                        "kind": str(kind),
                        "base_version": int(base_v),
                        "new_version": int(new_v),
                        "base_checksum": str(base_cs),
                        "new_checksum": str(new_cs),
                        "writer_term": int(writer_term),
                        "membership_epoch": int(mem_epoch),
                        "update_id": str(update_id),
                        "cid": str(cid),
                        "nbytes": int(nbytes),
                        "ts_s": float(ts_s or 0.0),
                        "relay": str(rd),
                    }
                    # Check relay consistency for (wire_key, new_version, kind)
                    k = (str(wire_key), int(new_v), str(kind))
                    prev = log_rows.get(k)
                    if prev is not None and prev["new_checksum"] != row["new_checksum"]:
                        raise BackboneCheckpointError(
                            f"EVL log fork for {wire_key} v{new_v} ({kind}): "
                            f"{prev['new_checksum']} ({prev['relay']}) vs {row['new_checksum']} ({rd})"
                        )
                    if prev is None:
                        log_rows[k] = row
                    elif row["ts_s"] > 0.0 and (prev["ts_s"] <= 0.0 or row["ts_s"] < prev["ts_s"]):
                        prev["ts_s"] = row["ts_s"]
                    if row["kind"] == "patch" and row["base_version"] >= 0 and row["new_version"] > row["base_version"]:
                        ek = (str(wire_key), int(base_v), int(new_v))
                        elist = patch_edges.setdefault(ek, [])
                        if not any(x["cid"] == row["cid"] for x in elist):
                            elist.append(row)
        finally:
            db.close()
            shutil.rmtree(dst_dir, ignore_errors=True)
    return {
        "snapshots": snapshots,
        "log_rows": log_rows,
        "patch_edges": patch_edges,
        "relays_with_evl": relays_seen,
    }


def _reconstruct_evl_expert_frame(
    *,
    run_id: str,
    wire_key: str,
    evl: Mapping[str, Any],
    blob_roots: Sequence[Path],
    offer_store: Path | None = None,
    max_version: int | None = None,
    max_timestamp_s: float | None = None,
) -> tuple[bytes, dict[str, Any]] | None:
    """Reconstruct the verified canonical keyframe MEXP1 bytes for ``wire_key`` from EVL, or None."""
    snaps: dict[tuple[str, int], dict[str, Any]] = evl["snapshots"]
    logs: dict[tuple[str, int, str], dict[str, Any]] = evl["log_rows"]
    patch_edges: dict[tuple[str, int, int], list[dict[str, Any]]] = evl.get("patch_edges") or {}

    version_ts: dict[int, float] = {}
    for (wk, v), row in snaps.items():
        if wk == wire_key and (max_version is None or v <= max_version):
            ts = float(row.get("ts_s") or 0.0)
            if int(v) not in version_ts or (ts > 0.0 and (version_ts[int(v)] <= 0.0 or ts < version_ts[int(v)])):
                version_ts[int(v)] = ts
    for (wk, v, _kind), row in logs.items():
        if wk == wire_key and (max_version is None or v <= max_version):
            ts = float(row.get("ts_s") or 0.0)
            if int(v) not in version_ts or (ts > 0.0 and (version_ts[int(v)] <= 0.0 or ts < version_ts[int(v)])):
                version_ts[int(v)] = ts
    if max_timestamp_s is not None:
        versions = {v for v, ts in version_ts.items() if ts <= 0.0 or ts <= float(max_timestamp_s)}
    else:
        versions = set(version_ts)
    if not versions:
        return None

    target_v = max(versions)

    # Collect all available verified keyframes <= target_v (prefer highest version)
    kf_candidates: list[tuple[int, str, str]] = []  # (version, cid, expected_checksum)
    for (wk, v), row in snaps.items():
        if wk == wire_key and v <= target_v:
            kf_candidates.append((int(v), str(row["cid"]), str(row["checksum"])))
    for (wk, v, kind), row in logs.items():
        if wk == wire_key and kind == "keyframe" and v <= target_v:
            kf_candidates.append((int(v), str(row["cid"]), str(row["new_checksum"])))
    kf_candidates.sort(key=lambda x: x[0], reverse=True)

    base_v: int | None = None
    base_raw: bytes | None = None
    base_art: ExpertStateArtifact | None = None
    base_dec = None
    seen_cids: set[str] = set()
    for v, cid, exp_cs in kf_candidates:
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        raw = _find_blob_bytes(cid, blob_roots, offer_store)
        if raw is None:
            continue
        art = ExpertStateArtifact.from_bytes(raw)
        m = art.manifest
        if (
            m.kind != "keyframe"
            or m.key.wire_key != wire_key
            or m.run_id != run_id
            or int(m.new_version) != int(v)
            or (exp_cs and str(m.new_checksum) != str(exp_cs))
        ):
            raise BackboneCheckpointError(
                f"EVL keyframe manifest mismatch for {wire_key} v{v} (cid={cid[:19]})"
            )
        dec = decode_federated_expert_state(
            art.payload,
            torch.empty(0, dtype=torch.int8),
            expected_kind="keyframe",
            expected_base_version=-1,
            expected_new_version=int(m.new_version),
            expected_state_checksum=str(m.new_checksum),
            device="cpu",
        )
        base_v = int(v)
        base_raw = raw
        base_art = art
        base_dec = dec
        break

    if base_v is None or base_raw is None or base_art is None or base_dec is None:
        raise BackboneCheckpointError(
            f"EVL has versions up to {target_v} for {wire_key}, but no readable keyframe blob <= {target_v}"
        )

    cur_v = base_v
    cur_codes = base_dec.codes.clone()
    cur_alphas = base_dec.alphas.clone()
    cur_carry = base_dec.carry.clone()
    cur_scale_version = int(base_dec.scale_version)
    cur_scale_rows = base_dec.scale_rows
    cur_contrib = base_dec.contribution_sequences.clone()
    cur_restart = bool(base_dec.restart_after_apply)
    cur_cs = str(base_art.manifest.new_checksum)
    cur_term = int(base_art.manifest.writer_term)
    cur_epoch = int(base_art.manifest.membership_epoch)
    cur_step = int(base_art.manifest.source_step)
    applied_patches = 0

    # Replay patch chain from cur_v -> target_v via shortest path over available patch edges
    # (supports both single-step patches v->v+1 on primary relays and coalesced multi-step patches
    # v->v+k on mirror relays).
    if cur_v < target_v:
        from collections import deque

        adj: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for (wk, bv, nv), rows in patch_edges.items():
            if wk != wire_key or bv < cur_v or nv > target_v:
                continue
            for row in rows:
                adj.setdefault(bv, []).append((nv, row))
        for bv in adj:
            # Prefer larger jumps (fewer patches) first
            adj[bv].sort(key=lambda x: x[0], reverse=True)

        q: deque[int] = deque([cur_v])
        parent: dict[int, tuple[int, dict[str, Any]]] = {}
        visited: set[int] = {cur_v}
        while q and target_v not in visited:
            u = q.popleft()
            for nxt, prow in adj.get(u, ()):
                if nxt in visited:
                    continue
                if _find_blob_bytes(str(prow["cid"]), blob_roots, offer_store) is None:
                    continue
                visited.add(nxt)
                parent[nxt] = (u, prow)
                q.append(nxt)

        if target_v not in visited:
            raise BackboneCheckpointError(
                f"EVL gap for {wire_key}: have keyframe v{cur_v}, no complete patch chain to v{target_v}"
            )
        chain: list[dict[str, Any]] = []
        v_cursor = target_v
        while v_cursor != cur_v:
            prev_v, prow = parent[v_cursor]
            chain.append(prow)
            v_cursor = prev_v
        chain.reverse()

        for prow in chain:
            next_v = int(prow["new_version"])
            praw = _find_blob_bytes(str(prow["cid"]), blob_roots, offer_store)
            if praw is None:
                raise BackboneCheckpointError(
                    f"EVL patch blob missing for {wire_key} v{cur_v}->v{next_v} ({prow['cid'][:19]})"
                )
            part = ExpertStateArtifact.from_bytes(praw)
            pm = part.manifest
            if (
                pm.kind != "patch"
                or pm.key.wire_key != wire_key
                or pm.run_id != run_id
                or int(pm.base_version) != cur_v
                or int(pm.new_version) != next_v
                or (pm.base_checksum and str(pm.base_checksum) != cur_cs)
            ):
                raise BackboneCheckpointError(
                    f"EVL patch manifest mismatch for {wire_key} v{cur_v}->v{next_v}"
                )
            pdec = decode_federated_expert_state(
                part.payload,
                cur_codes,
                expected_kind="patch",
                expected_base_version=cur_v,
                expected_new_version=next_v,
                expected_state_checksum=str(pm.new_checksum),
                device="cpu",
            )
            cur_codes = pdec.codes.clone()
            cur_alphas = pdec.alphas.clone()
            cur_carry = pdec.carry.clone()
            cur_scale_version = int(pdec.scale_version)
            cur_scale_rows = pdec.scale_rows
            cur_contrib = pdec.contribution_sequences.clone()
            cur_restart = bool(pdec.restart_after_apply)
            cur_cs = str(pm.new_checksum)
            cur_term = int(pm.writer_term)
            cur_epoch = int(pm.membership_epoch)
            cur_step = int(pm.source_step)
            cur_v = next_v
            applied_patches += 1

    if applied_patches == 0:
        final_raw = base_raw
    else:
        enc = encode_federated_expert_state(
            cur_codes,
            cur_codes,
            cur_alphas,
            cur_carry,
            kind="keyframe",
            base_version=-1,
            new_version=cur_v,
            scale_version=cur_scale_version,
            scale_rows=cur_scale_rows,
            contribution_sequences=cur_contrib,
            restart_after_apply=cur_restart,
        )
        if str(enc.state_checksum) != cur_cs:
            raise BackboneCheckpointError(
                f"EVL reconstructed keyframe checksum mismatch for {wire_key} v{cur_v}: "
                f"{enc.state_checksum} != {cur_cs}"
            )
        re_art = ExpertStateArtifact.create(
            run_id=run_id,
            membership_epoch=cur_epoch,
            key=base_art.manifest.key,
            kind="keyframe",
            codec="federated-relora-state-v2",
            base_version=-1,
            new_version=cur_v,
            update_id=f"backbone-ckpt-{wire_key}-v{cur_v}",
            source_step=cur_step,
            activation_step=cur_step,
            base_checksum="",
            new_checksum=enc.state_checksum,
            payload=enc.payload,
            writer_term=cur_term,
        )
        final_raw = re_art.to_bytes()

    has_carry = bool(cur_carry.numel() > 0 and torch.count_nonzero(cur_carry).item() > 0)
    meta = {
        "source": "evl_published",
        "base_version": int(cur_v),
        "scale_version": int(cur_scale_version),
        "writer_term": int(cur_term),
        "membership_epoch": int(cur_epoch),
        "source_step": int(cur_step),
        "state_checksum": str(cur_cs),
        "has_carry": has_carry,
        "patches_replayed": int(applied_patches),
    }
    return final_raw, meta


def _encode_genesis_expert_frame(
    *,
    run_id: str,
    layer: int,
    expert: int,
    up: torch.Tensor,
    dn: torch.Tensor,
    a_up: float,
    a_dn: float,
    source: str,
) -> tuple[bytes, dict[str, Any]]:
    key = ExpertStateKey(int(layer), int(expert))
    flat_codes = torch.cat([up.reshape(-1), dn.reshape(-1)], dim=0).to(torch.int8).contiguous()
    alphas = torch.tensor([float(a_up), float(a_dn)], dtype=torch.float32)
    enc = encode_federated_expert_state(
        flat_codes,
        flat_codes,
        alphas,
        torch.empty(0, dtype=torch.bfloat16),
        kind="keyframe",
        base_version=-1,
        new_version=0,
        scale_version=0,
        contribution_sequences=torch.full((1,), -1, dtype=torch.int64),
    )
    art = ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=0,
        key=key,
        kind="keyframe",
        codec="federated-relora-state-v2",
        base_version=-1,
        new_version=0,
        update_id=f"genesis-{key.wire_key}-v0",
        source_step=0,
        activation_step=0,
        base_checksum="",
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=0,
    )
    raw = art.to_bytes()
    meta = {
        "source": str(source),
        "base_version": 0,
        "scale_version": 0,
        "writer_term": 0,
        "membership_epoch": 0,
        "source_step": 0,
        "state_checksum": str(enc.state_checksum),
        "has_carry": False,
        "patches_replayed": 0,
    }
    return raw, meta


def _unpack_main_ternary2(packed_u8: torch.Tensor, *, n_experts: int, rows: int, cols: int) -> torch.Tensor:
    """Decode packed 2-bit main-ternary2 uint8 bytes (0->0, 1->+1, 2->-1) into int8 (E, rows, cols)."""
    import numpy as np

    arr = packed_u8.detach().cpu().contiguous().numpy().reshape(-1)
    want_elems = int(n_experts) * int(rows) * int(cols)
    if arr.size * 4 != want_elems:
        raise BackboneCheckpointError(
            f"main-ternary2 byte count mismatch: {arr.size} * 4 != {want_elems}"
        )
    f0 = arr & 3
    f1 = (arr >> 2) & 3
    f2 = (arr >> 4) & 3
    f3 = (arr >> 6) & 3
    if bool(((f0 == 3) | (f1 == 3) | (f2 == 3) | (f3 == 3)).any()):
        raise BackboneCheckpointError("main-ternary2 bank contains reserved 2-bit code 3")
    lut = np.array([0, 1, -1, 0], dtype=np.int8)
    decoded = np.empty((arr.size, 4), dtype=np.int8)
    decoded[:, 0] = lut[f0]
    decoded[:, 1] = lut[f1]
    decoded[:, 2] = lut[f2]
    decoded[:, 3] = lut[f3]
    return torch.from_numpy(decoded.reshape(int(n_experts), int(rows), int(cols)))


class _Step0ExportBankReader:
    """Lazy per-layer reader of verified step-0 expert banks from a native export.

    Decodes one layer at a time so launch-shape backbone checkpoints do not hold
    all 1,920 int8 experts (~28 GiB) in memory simultaneously. Supports plain
    exports and exports sealed with ``model.join_transport`` (``ternary-mixed``),
    and both ``int8`` and ``main-ternary2`` bank encodings.
    """

    def __init__(
        self,
        work_dir: Path,
        *,
        n_layers: int,
        n_experts: int,
        moe_inter: int | None = None,
        moe_latent: int | None = None,
    ) -> None:
        from mesh.backends.spark_gb10 import export_transport
        from mesh.backends.spark_gb10.checkpoint import REF
        from mesh.runtime.fleet_formats.tensors import TensorBytes, unpack
        from mesh.runtime.fleet_native_initial import payload_bytes
        from mesh.runtime.fleet_native_payloads import table as payload_table
        from mesh.wire import ids

        self._REF = REF
        self._TensorBytes = TensorBytes
        self._unpack = unpack
        self._n_layers = int(n_layers)
        self._n_experts = int(n_experts)
        self._moe_inter = int(moe_inter) if moe_inter is not None else None
        self._moe_latent = int(moe_latent) if moe_latent is not None else None

        meta_path = work_dir / "export" / "export_meta.json"
        if not meta_path.is_file():
            raise BackboneCheckpointError(
                f"no owner_genesis_bank and no step-0 export_meta.json under {work_dir}"
            )
        export_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        objects_dir = Path(export_meta["objects_dir"]).resolve()
        cands = list(export_meta.get("entries") or ()) + list(export_meta.get("class_templates") or ())
        if not cands:
            raise BackboneCheckpointError("export_meta.json has no entries or class_templates")
        entry = next((e for e in cands if e.get("capacity_class") == "spark-gb10-128"), cands[0])
        root_cid = bytes.fromhex(entry["cid"])

        def _fetch(obj_cid: bytes) -> bytes:
            p = objects_dir / obj_cid.hex()
            if not p.is_file():
                raise BackboneCheckpointError(f"export object missing: {obj_cid.hex()}")
            raw = p.read_bytes()
            if ids.cid(raw) != obj_cid:
                raise BackboneCheckpointError(f"export object digest mismatch: {obj_cid.hex()[:16]}")
            return raw

        root = unpack(_fetch(root_cid))
        root_payloads = payload_table(root, _fetch)

        def _read_obj(obj_cid: bytes) -> bytes:
            if (objects_dir / obj_cid.hex()).is_file():
                return _fetch(obj_cid)
            if obj_cid in root_payloads:
                return payload_bytes(root_payloads, obj_cid, _fetch)
            raise BackboneCheckpointError(f"export chunk missing: {obj_cid.hex()[:16]}")

        descriptor = root["descriptor"]
        ckpt = unpack(_read_obj(descriptor["checkpoint"]))
        self._state = ckpt["state"]

        def _read_payload_hex(digest_hex: str) -> bytes:
            return _read_obj(ids.CID_PREFIX + bytes.fromhex(digest_hex))

        transport_cid = descriptor.get("transport")
        if transport_cid is not None:
            transport = export_transport.parse(unpack(_read_obj(transport_cid)), self._state)
            self._read_chunk = export_transport.chunk_reader(transport, _read_payload_hex)
        else:
            self._read_chunk = _read_payload_hex

        self._cached_layer: int | None = None
        self._cached_experts: dict[int, tuple[torch.Tensor, torch.Tensor, float, float]] = {}

    def _decode_ref(self, ref_obj: Any) -> torch.Tensor:
        if not (isinstance(ref_obj, dict) and self._REF in ref_obj):
            return torch.as_tensor(ref_obj)
        dtype_name, shape, chunks = ref_obj[self._REF]
        tdtype = getattr(torch, dtype_name)
        result = torch.empty(shape, dtype=tdtype)
        offset = 0
        for digest_hex in chunks:
            raw = self._read_chunk(digest_hex)
            if hashlib.sha256(raw).hexdigest() != digest_hex:
                raise BackboneCheckpointError(f"export chunk digest mismatch after decode: {digest_hex}")
            part = self._unpack(raw)
            if type(part) is not self._TensorBytes or part.dtype != dtype_name:
                raise BackboneCheckpointError(f"invalid chunk tensor metadata: {digest_hex}")
            if part.shape[0]:
                view = torch.frombuffer(bytearray(part.data), dtype=tdtype)
                result.reshape(-1)[offset : offset + part.shape[0]].copy_(view)
            offset += part.shape[0]
        if offset != math.prod(shape):
            raise BackboneCheckpointError(f"chunk length mismatch: {offset} != {math.prod(shape)}")
        return result

    def load(self, layer: int, expert: int) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        layer_i = int(layer)
        if self._cached_layer != layer_i:
            self._cached_experts = {}
            self._cached_layer = layer_i
            bkey = f"bank_{layer_i}"
            if bkey not in self._state:
                raise BackboneCheckpointError(f"step-0 export checkpoint missing {bkey}")
            brow = self._state[bkey]
            if "up" in brow and "down" in brow:
                up_raw = self._decode_ref(brow["up"])
                dn_raw = self._decode_ref(brow["down"])
                a_up = self._decode_ref(brow["up_scales"])
                a_dn = self._decode_ref(brow["down_scales"])
                enc = str(brow.get("encoding") or "int8")
                if enc == "main-ternary2":
                    if self._moe_inter is None or self._moe_latent is None:
                        raise BackboneCheckpointError(
                            "main-ternary2 step-0 export decoding requires moe_inter and moe_latent"
                        )
                    t_up = _unpack_main_ternary2(
                        up_raw, n_experts=self._n_experts, rows=self._moe_inter, cols=self._moe_latent
                    )
                    t_dn = _unpack_main_ternary2(
                        dn_raw, n_experts=self._n_experts, rows=self._moe_latent, cols=self._moe_inter
                    )
                elif enc == "int8":
                    t_up = up_raw.detach().cpu().to(torch.int8).contiguous()
                    t_dn = dn_raw.detach().cpu().to(torch.int8).contiguous()
                else:
                    raise BackboneCheckpointError(f"unsupported bank encoding in step-0 export: {enc!r}")
            elif "t_up" in brow and "t_dn" in brow:
                t_up = self._decode_ref(brow["t_up"]).detach().cpu().to(torch.int8).contiguous()
                t_dn = self._decode_ref(brow["t_dn"]).detach().cpu().to(torch.int8).contiguous()
                a_up = self._decode_ref(brow["a_up"])
                a_dn = self._decode_ref(brow["a_dn"])
            else:
                raise BackboneCheckpointError(f"unrecognized bank keys in {bkey}: {sorted(brow.keys())}")
            for e in range(self._n_experts):
                self._cached_experts[e] = (
                    t_up[e].contiguous(),
                    t_dn[e].contiguous(),
                    float(a_up[e]),
                    float(a_dn[e]),
                )
        return self._cached_experts[int(expert)]


def _load_step0_experts_from_native_export(
    work_dir: Path,
    *,
    n_layers: int,
    n_experts: int,
    moe_inter: int | None = None,
    moe_latent: int | None = None,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, float, float]]:
    """Fallback for runs without a sealed owner_genesis_bank: read verified step-0 banks from export."""
    reader = _Step0ExportBankReader(
        work_dir,
        n_layers=n_layers,
        n_experts=n_experts,
        moe_inter=moe_inter,
        moe_latent=moe_latent,
    )
    banks: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, float, float]] = {}
    for layer in range(n_layers):
        for e in range(n_experts):
            banks[(layer, e)] = reader.load(layer, e)
    return banks


def _apply_cpu_budget(*, threads: int | None = None, nice: int | None = None) -> None:
    """Bound CPU threads and OS scheduling priority so live backbone checkpoint / export drills
    do not starve co-located control-store voters or relays."""
    if nice is not None and int(nice) > 0:
        try:
            os.nice(int(nice))
        except OSError:
            pass
    if threads is not None and int(threads) > 0:
        try:
            import torch
            torch.set_num_threads(int(threads))
        except Exception:  # noqa: BLE001
            pass


def _fragment_reconstructible_versions(
    *,
    f: int,
    recs: Sequence[Any],
    abs_by_fv: Mapping[tuple[int, int], Sequence[Mapping[str, Any]]],
    blob_roots: Sequence[Path],
    ostore: Path | None,
) -> set[int]:
    """Return the exact set of versions v in 0..len(recs) that can be reconstructed for fragment f
    from genesis (v0) or a retained absolute at v_a <= v plus every intervening UPDATE blob."""
    reconstructible: set[int] = {0}
    can_step = True
    for rec in recs:
        v = int(rec.version)
        has_abs = any(
            str(arow["digest"]) == str(rec.digest)
            and _find_blob_bytes(str(arow["cid"]), blob_roots, ostore) is not None
            for arow in abs_by_fv.get((f, v), ())
        )
        if has_abs:
            reconstructible.add(v)
            can_step = True
            continue
        if not can_step:
            continue
        if str(rec.kind) == "NOOP":
            reconstructible.add(v)
        elif str(rec.kind) == "UPDATE" and str(rec.blob_cid) and _find_blob_bytes(str(rec.blob_cid), blob_roots, ostore) is not None:
            reconstructible.add(v)
        else:
            can_step = False
    return reconstructible


def create_backbone_checkpoint(
    *,
    work_dir: str | Path,
    root_pub: str | Path,
    output_dir: str | Path,
    version: int | str = "latest",
    expert_max_version: int | None = None,
    relay_dirs: Sequence[str | Path] | None = None,
    genesis_dir: str | Path | None = None,
    offer_store: str | Path | None = None,
    scratch_dir: str | Path | None = None,
    threads: int | None = None,
    nice: int | None = None,
) -> dict[str, Any]:
    """Create a complete, digest-verified backbone checkpoint from published records.

    Never writes inside ``work_dir``, never locks live SQLite stores, and never
    reads live processes' memory.
    """
    _apply_cpu_budget(threads=threads, nice=nice)
    from ops.launch.fine3.check_run_trunk import (
        ServedRecord,
        collect_relays,
        sealed_run_object,
    )
    from scripts import trunk_independent_oracle as KIT

    work = Path(work_dir).resolve()
    out = Path(output_dir).resolve()
    if _inside(out, work):
        raise BackboneCheckpointError(f"output_dir {out} is inside live run {work}: refused")
    if out.exists():
        raise BackboneCheckpointError(f"output_dir already exists: {out}")

    owned_scratch = scratch_dir is None
    scratch = Path(tempfile.mkdtemp(prefix="backbone_ckpt_scratch_")) if owned_scratch else Path(scratch_dir).resolve()
    if _inside(scratch, work):
        raise BackboneCheckpointError(f"scratch_dir {scratch} is inside live run {work}: refused")
    scratch.mkdir(parents=True, exist_ok=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(tempfile.mkdtemp(prefix=".backbone-ckpt-", dir=out.parent))
    try:
        # 1. Verify sealed run object and trunk genesis
        ro = sealed_run_object(work, Path(root_pub))
        lth = dict(ro.get("legacy_trunk_home") or {})
        if not lth:
            raise BackboneCheckpointError("run object seals no legacy_trunk_home")
        run_id = str(lth.get("run_id") or ro.get("run_id") or "")
        shape_id = str((ro.get("model") or {}).get("shape_id") or "")
        if not shape_id:
            raise BackboneCheckpointError("run object missing model.shape_id")

        gdir = Path(genesis_dir).resolve() if genesis_dir is not None else (work / "trunk_genesis")
        layouts, genesis_digests, genesis_manifest = load_layouts_from_genesis(gdir)
        genesis_sha = genesis_identity_sha256(genesis_manifest)
        sealed_genesis = str(lth.get("genesis_sha256") or "")
        if sealed_genesis and genesis_sha != sealed_genesis:
            raise BackboneCheckpointError(
                f"trunk_genesis identity mismatch: {genesis_sha} != sealed {sealed_genesis}"
            )
        home_pubkeys = {
            str(k): (bytes.fromhex(v) if isinstance(v, str) else bytes(v))
            for k, v in (lth.get("home_pubkeys") or {}).items()
        }
        all_fragments = sorted(layouts)

        # 2. Collect relay stores non-blockingly (snapshot_sqlite)
        if relay_dirs is None:
            rdirs = sorted(p.parent for p in (work / "volumes").glob("*/backbone.sqlite"))
        else:
            rdirs = [Path(p).resolve() for p in relay_dirs]
        if not rdirs:
            raise BackboneCheckpointError(f"no relay stores found under {work}/volumes")

        max_ver_cap = int(version) if isinstance(version, int) or (isinstance(version, str) and version.isdigit()) else None
        got = collect_relays(rdirs, run_id, scratch, max_ver_cap)
        evl = _collect_evl_relays(rdirs, run_id, scratch)
        blob_roots = [rd / "blobs" for rd in rdirs]
        ostore = Path(offer_store).resolve() if offer_store is not None else None

        # 3. Verify trunk records (relay agreement, contiguous chain, BOTH home signatures)
        records: dict[int, list[ServedRecord]] = {f: [] for f in all_fragments}
        for f in all_fragments:
            v = 1
            while (f, v) in got["rec_text"]:
                texts = got["rec_text"][(f, v)]
                if len(texts) > 1:
                    raise BackboneCheckpointError(
                        f"relay disagreement (fork) on trunk fragment {f} version {v}"
                    )
                text = next(iter(texts))
                plain = json.loads(text)
                bound = plain.get("home_map_digest")
                want_map = KIT._sealed_home_map_digest(lth, int(plain.get("run_epoch", 0) or 0))
                if bound is not None and want_map is not None and str(bound) != want_map:
                    raise BackboneCheckpointError(
                        f"home_map_digest mismatch on fragment {f} v{v}: {bound} != {want_map}"
                    )
                records[f].append(ServedRecord(plain))
                v += 1

        # Index absolutes by (fragment_id, version) BEFORE resolving target versions so we can
        # diagnose evicted retained windows cleanly and support --version cut:<N>.
        abs_by_fv: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for row in got["absolutes"]:
            abs_by_fv.setdefault((int(row["fragment_id"]), int(row["version"])), []).append(row)

        reconstructible_by_f: dict[int, set[int]] = {
            f: _fragment_reconstructible_versions(
                f=f, recs=records[f], abs_by_fv=abs_by_fv, blob_roots=blob_roots, ostore=ostore
            )
            for f in all_fragments
        }

        def _earliest_retained_nonzero(f: int) -> int:
            head = len(records[f])
            if head == 0:
                return 0
            nz = sorted(v for v in reconstructible_by_f[f] if v > 0)
            if not nz:
                return 0
            if len(nz) == head:
                return 1
            abs_vs = sorted(
                v for v in nz
                if any(
                    str(arow["digest"]) == str(records[f][v - 1].digest)
                    and _find_blob_bytes(str(arow["cid"]), blob_roots, ostore) is not None
                    for arow in abs_by_fv.get((f, v), ())
                )
            )
            return abs_vs[-1] if abs_vs else nz[0]

        # Resolve target version per fragment
        router_lag_capped = False
        clamped_fragments: dict[str, dict[str, int]] = {}
        cut_unix_s: float | None = None
        ver_str = str(version).strip()
        if ver_str.startswith("cut:") and ver_str[4:].isdigit():
            req_v = int(ver_str[4:])
            non_router_frags = [f for f in all_fragments if not layouts[f].is_router_fragment]
            router_frags = [f for f in all_fragments if layouts[f].is_router_fragment]
            target_versions = {}
            nr_ts_cut: list[float] = []
            for f in non_router_frags:
                head = len(records[f])
                avail_set = reconstructible_by_f[f]
                if req_v <= head and req_v in avail_set:
                    chosen = req_v
                elif req_v > head:
                    chosen = head
                    clamped_fragments[str(f)] = {"requested": req_v, "chosen": chosen, "head": head}
                else:
                    above = sorted(v for v in avail_set if v >= req_v)
                    if not above:
                        raise BackboneCheckpointError(
                            f"fragment {f} has no reconstructible version >= {req_v} (head={head})"
                        )
                    chosen = above[0]
                    clamped_fragments[str(f)] = {"requested": req_v, "chosen": chosen, "head": head}
                target_versions[f] = chosen
                if chosen > 0:
                    st = getattr(records[f][chosen - 1], "stats", None) or {}
                    t_ms = st.get("guard.t_ms")
                    if t_ms is not None and float(t_ms) > 0.0:
                        nr_ts_cut.append(float(t_ms) / 1000.0)
            if nr_ts_cut:
                cut_unix_s = max(nr_ts_cut)
            for f in router_frags:
                head = len(records[f])
                avail_set = reconstructible_by_f[f]
                if head >= req_v and req_v in avail_set:
                    target_versions[f] = req_v
                else:
                    router_lag_capped = True
                    chosen_rv = head
                    if cut_unix_s is not None and head > 0:
                        chosen_rv = 0
                        for rv_idx, rrec in enumerate(records[f], start=1):
                            if rv_idx not in avail_set:
                                continue
                            rst = getattr(rrec, "stats", None) or {}
                            rt_ms = rst.get("guard.t_ms")
                            if rt_ms is None or float(rt_ms) <= 0.0 or float(rt_ms) / 1000.0 <= cut_unix_s:
                                chosen_rv = rv_idx
                    if chosen_rv not in avail_set:
                        above = sorted(v for v in avail_set if v >= chosen_rv)
                        chosen_rv = above[0] if above else head
                    target_versions[f] = chosen_rv
            target_spec = f"cut:{req_v}"
        elif isinstance(version, int) or (isinstance(version, str) and version.isdigit()):
            req_v = int(version)
            if req_v < 0:
                raise BackboneCheckpointError(f"target version must be >= 0, got {req_v}")
            non_router_frags = [f for f in all_fragments if not layouts[f].is_router_fragment]
            router_frags = [f for f in all_fragments if layouts[f].is_router_fragment]
            for f in non_router_frags:
                if len(records[f]) < req_v:
                    raise BackboneCheckpointError(
                        f"fragment {f} has only {len(records[f])} committed versions, requested version {req_v}"
                    )
            target_versions = {f: req_v for f in non_router_frags}
            nr_ts: list[float] = []
            for f in non_router_frags:
                if req_v > 0:
                    st = getattr(records[f][req_v - 1], "stats", None) or {}
                    t_ms = st.get("guard.t_ms")
                    if t_ms is not None and float(t_ms) > 0.0:
                        nr_ts.append(float(t_ms) / 1000.0)
            if nr_ts:
                cut_unix_s = max(nr_ts)
            for f in router_frags:
                avail = len(records[f])
                if avail >= req_v:
                    target_versions[f] = req_v
                else:
                    # Router fragment commits slower than regular fragments on live runs.
                    # Pick the highest committed router version causally at or before cut_unix_s.
                    router_lag_capped = True
                    chosen_rv = avail
                    if cut_unix_s is not None and avail > 0:
                        chosen_rv = 0
                        for rv_idx, rrec in enumerate(records[f], start=1):
                            rst = getattr(rrec, "stats", None) or {}
                            rt_ms = rst.get("guard.t_ms")
                            if rt_ms is None or float(rt_ms) <= 0.0 or float(rt_ms) / 1000.0 <= cut_unix_s:
                                chosen_rv = rv_idx
                    target_versions[f] = chosen_rv
            target_spec = str(req_v)
        elif ver_str == "min-head":
            min_v = min(len(records[f]) for f in all_fragments)
            target_versions = {f: min_v for f in all_fragments}
            target_spec = f"min-head:{min_v}"
        elif ver_str == "latest":
            target_versions = {f: len(records[f]) for f in all_fragments}
            target_spec = "latest"
        else:
            raise BackboneCheckpointError(
                f"unsupported --version {version!r}: expected non-negative integer, 'latest', 'min-head', or 'cut:<N>'"
            )

        # Pre-flight retained-window check: if exact integer / min-head requested an evicted version,
        # explain the exact retained windows across fragments (e.g. when heads diverge > keep_blobs).
        evicted_targets = [f for f in all_fragments if int(target_versions[f]) not in reconstructible_by_f[f]]
        if evicted_targets:
            non_router_all = [f for f in all_fragments if not layouts[f].is_router_fragment] or all_fragments
            earliest_map = {f: _earliest_retained_nonzero(f) for f in non_router_all}
            heads_map = {f: len(records[f]) for f in non_router_all}
            max_earliest_f = max(non_router_all, key=lambda f: earliest_map[f])
            min_head_f = min(non_router_all, key=lambda f: heads_map[f])
            max_earliest = earliest_map[max_earliest_f]
            min_head = heads_map[min_head_f]
            ev_summary = ", ".join(
                f"f{f}(req=v{target_versions[f]}, retained=[v{earliest_map.get(f, _earliest_retained_nonzero(f))}..v{len(records[f])}])"
                for f in evicted_targets[:6]
            )
            if max_earliest > min_head:
                raise BackboneCheckpointError(
                    f"requested --version {version!r} cannot be reconstructed: {ev_summary}; "
                    f"no common integer version exists across fragments because retained windows do not overlap "
                    f"(f{max_earliest_f} earliest_reconstructible=v{max_earliest} > f{min_head_f} head=v{min_head}; "
                    f"heads diverged beyond relay keep_blobs). Use --version latest or --version cut:{min_head}"
                )
            raise BackboneCheckpointError(
                f"requested --version {version!r} falls outside the retained window for {ev_summary}; "
                f"common retained integer window is [v{max_earliest}..v{min_head}], or use --version latest / --version cut:{target_versions[evicted_targets[0]]}"
            )

        # Verify signatures & reconstruct every trunk fragment (including router fragment)
        (tmp_out / "trunk").mkdir(parents=True, exist_ok=True)
        trunk_meta: dict[str, dict[str, Any]] = {}
        files_meta: dict[str, dict[str, Any]] = {}
        router_fragment_id: int | None = None

        for f in all_fragments:
            lay = layouts[f]
            is_fp32 = _is_router_fp32_layout(lay)
            if lay.is_router_fragment:
                router_fragment_id = int(f)
            dtype = torch.float32 if is_fp32 else torch.bfloat16
            tv = int(target_versions[f])

            # Verify chain + both home signatures for 1..tv
            prev = str(genesis_digests[f])
            for rec in records[f][:tv]:
                v = int(rec.version)
                if str(rec.prev_digest) != prev:
                    raise BackboneCheckpointError(
                        f"trunk prev_digest chain break on fragment {f} v{v}: {rec.prev_digest} != {prev}"
                    )
                rows = got["proofs"].get((f, v)) or []
                same_term = [p for p in rows if str(p.get("term")) == str(int(rec.term))]
                if not same_term:
                    raise BackboneCheckpointError(
                        f"missing home signature proof for fragment {f} v{v} term {int(rec.term)}"
                    )
                sig_ok = False
                last_why = ""
                for proof in same_term:
                    ok1, why1 = KIT._verify_home_record_proof(
                        run_id=run_id,
                        run_epoch=int(rec.run_epoch),
                        fragment_id=f,
                        version=v,
                        prev_digest=str(rec.prev_digest),
                        digest=str(rec.digest),
                        blob_cid=str(rec.blob_cid),
                        kind=str(rec.kind),
                        proof=proof,
                        home_pubkeys=home_pubkeys,
                    )
                    ok2, why2 = KIT._verify_home_whole_record_proof(
                        run_id=run_id,
                        record=rec.to_dict(),
                        proof=proof,
                        home_pubkeys=home_pubkeys,
                    )
                    if ok1 and ok2:
                        sig_ok = True
                        break
                    last_why = why1 or why2
                if not sig_ok:
                    raise BackboneCheckpointError(
                        f"invalid home signature for fragment {f} v{v}: {last_why}"
                    )
                prev = str(rec.digest)

            # Find highest verified absolute at v_a <= tv
            start_v = 0
            state_raw: bytes | None = None
            for cand_v in range(tv, 0, -1):
                for arow in abs_by_fv.get((f, cand_v), ()):
                    want_d = str(records[f][cand_v - 1].digest)
                    if str(arow["digest"]) != want_d:
                        continue
                    blob = _find_blob_bytes(str(arow["cid"]), blob_roots, ostore)
                    if blob is None:
                        continue
                    norm_raw = _decode_trunk_absolute_raw(lay, blob, is_fp32=is_fp32)
                    got_d = fragment_digest_from_raw_bytes(lay, norm_raw, is_fp32=is_fp32)
                    if got_d == want_d:
                        start_v = cand_v
                        state_raw = norm_raw
                        break
                if state_raw is not None:
                    break

            if state_raw is None:
                gen_path = gdir / f"pub_{f:03d}.bf16"
                if not gen_path.is_file():
                    raise BackboneCheckpointError(f"missing trunk genesis file {gen_path}")
                state_raw = gen_path.read_bytes()
                got_d = fragment_digest_from_raw_bytes(lay, state_raw, is_fp32=is_fp32)
                if got_d != str(genesis_digests[f]):
                    raise BackboneCheckpointError(
                        f"trunk genesis digest mismatch on fragment {f}: {got_d} != {genesis_digests[f]}"
                    )
                start_v = 0

            # Replay published UPDATE blobs from start_v + 1 .. tv
            if start_v < tv:
                cur_tensor = torch.frombuffer(bytearray(state_raw), dtype=dtype).clone()
                for rec in records[f][start_v:tv]:
                    v = int(rec.version)
                    if str(rec.kind) == "NOOP":
                        got_d = fragment_digest_from_raw_bytes(
                            lay,
                            cur_tensor.contiguous().view(torch.uint8).numpy().tobytes(),
                            is_fp32=is_fp32,
                        )
                        if got_d != str(rec.digest):
                            raise BackboneCheckpointError(
                                f"NOOP digest mismatch on fragment {f} v{v}: {got_d} != {rec.digest}"
                            )
                        continue
                    if str(rec.kind) != "UPDATE" or not str(rec.blob_cid):
                        raise BackboneCheckpointError(
                            f"unexpected trunk record kind={rec.kind!r} on fragment {f} v{v}"
                        )
                    ublob = _find_blob_bytes(str(rec.blob_cid), blob_roots, ostore)
                    if ublob is None:
                        raise BackboneCheckpointError(
                            f"trunk UPDATE blob evicted/missing for fragment {f} v{v} ({rec.blob_cid[:19]}); "
                            f"no verified absolute covers v{start_v}..v{tv}"
                        )
                    cur_tensor = trunk_install.install(cur_tensor, ublob)
                    raw_v = cur_tensor.contiguous().view(torch.uint8).numpy().tobytes()
                    got_d = fragment_digest_from_raw_bytes(lay, raw_v, is_fp32=is_fp32)
                    if got_d != str(rec.digest):
                        raise BackboneCheckpointError(
                            f"installed state digest mismatch on fragment {f} v{v}: {got_d} != {rec.digest}"
                        )
                state_raw = cur_tensor.contiguous().view(torch.uint8).numpy().tobytes()

            final_digest = str(genesis_digests[f]) if tv == 0 else str(records[f][tv - 1].digest)
            got_final = fragment_digest_from_raw_bytes(lay, state_raw, is_fp32=is_fp32)
            if got_final != final_digest:
                raise BackboneCheckpointError(
                    f"final fragment {f} v{tv} digest mismatch: {got_final} != {final_digest}"
                )

            rel = f"trunk/f{f}.bin"
            dst = tmp_out / rel
            dst.write_bytes(state_raw)
            _fsync_file(dst)
            fsha = hashlib.sha256(state_raw).hexdigest()
            files_meta[rel] = {"sha256": fsha, "nbytes": len(state_raw)}
            trunk_meta[str(f)] = {
                "fragment_id": int(f),
                "version": int(tv),
                "digest": final_digest,
                "path": rel,
                "sha256": fsha,
                "nbytes": len(state_raw),
                "dtype": "float32" if is_fp32 else "bfloat16",
                "is_router": bool(lay.is_router_fragment),
                "reconstructed_from_version": int(start_v),
            }

        # 4. Reconstruct every routed expert from EVL + verified genesis bank (or step-0 export)
        sc = shape_config(shape_id)
        n_layers = sc.hybrid_override_pattern.count("E")
        n_experts = int(sc.n_routed_experts)
        moe_inter = int(sc.moe_intermediate_size)
        moe_latent = int(sc.moe_latent_dim or sc.d_model)
        exp_shape = {
            "layers": n_layers,
            "experts": n_experts,
            "inter": moe_inter,
            "d_in": moe_latent,
        }

        sealed_bank_sha = sealed_genesis_bank_digest(lth.get("expert_lane_config"))
        genesis_bank: GenesisBank | None = None
        step0_reader: _Step0ExportBankReader | None = None
        bank_dir = work / "owner_genesis_bank"
        if sealed_bank_sha:
            genesis_bank = GenesisBank(bank_dir, sealed=sealed_bank_sha, shape=exp_shape)
        elif bank_dir.is_dir() and (bank_dir / "manifest.cbor").is_file():
            raw_m = (bank_dir / "manifest.cbor").read_bytes()
            sealed_bank_sha = hashlib.sha256(raw_m).hexdigest()
            genesis_bank = GenesisBank(bank_dir, sealed=sealed_bank_sha, shape=exp_shape)

        # Compute explicit cut rule and cut frontier timestamp across trunk fragments and experts.
        if expert_max_version is not None:
            cut_rule = "trunk_cut_with_explicit_expert_cap"
        elif target_spec == "latest":
            cut_rule = "published_snapshot_latest"
            cut_unix_s = None
        else:
            cut_rule = (
                "uniform_non_router_trunk_version_with_router_and_expert_time_cut"
                if router_lag_capped
                else "uniform_trunk_version_with_expert_time_cut"
            )
            if cut_unix_s is None:
                trunk_ts_vals: list[float] = []
                for f in all_fragments:
                    tv = int(target_versions[f])
                    if tv > 0:
                        st = getattr(records[f][tv - 1], "stats", None) or {}
                        t_ms = st.get("guard.t_ms")
                        if t_ms is not None and float(t_ms) > 0.0:
                            trunk_ts_vals.append(float(t_ms) / 1000.0)
                if trunk_ts_vals:
                    cut_unix_s = max(trunk_ts_vals)

        (tmp_out / "experts").mkdir(parents=True, exist_ok=True)
        experts_meta: dict[str, dict[str, Any]] = {}
        evl_count = 0
        genesis_count = 0

        for layer in range(n_layers):
            for expert in range(n_experts):
                wire_key = f"moe{layer}.expert{expert}"
                got_evl = _reconstruct_evl_expert_frame(
                    run_id=run_id,
                    wire_key=wire_key,
                    evl=evl,
                    blob_roots=blob_roots,
                    offer_store=ostore,
                    max_version=expert_max_version,
                    max_timestamp_s=cut_unix_s,
                )
                if got_evl is not None:
                    frame_raw, emeta = got_evl
                    evl_count += 1
                else:
                    if genesis_bank is not None:
                        up, dn, a_up, a_dn = genesis_bank.load(layer, expert)
                        src_label = "genesis_bank"
                    else:
                        if step0_reader is None:
                            step0_reader = _Step0ExportBankReader(
                                work,
                                n_layers=n_layers,
                                n_experts=n_experts,
                                moe_inter=moe_inter,
                                moe_latent=moe_latent,
                            )
                        up, dn, a_up, a_dn = step0_reader.load(layer, expert)
                        src_label = "step0_export"
                    frame_raw, emeta = _encode_genesis_expert_frame(
                        run_id=run_id,
                        layer=layer,
                        expert=expert,
                        up=up,
                        dn=dn,
                        a_up=a_up,
                        a_dn=a_dn,
                        source=src_label,
                    )
                    genesis_count += 1

                rel = f"experts/{wire_key}.frame"
                dst = tmp_out / rel
                dst.write_bytes(frame_raw)
                _fsync_file(dst)
                fsha = hashlib.sha256(frame_raw).hexdigest()
                files_meta[rel] = {"sha256": fsha, "nbytes": len(frame_raw)}
                experts_meta[wire_key] = {
                    **emeta,
                    "path": rel,
                    "sha256": fsha,
                    "nbytes": len(frame_raw),
                }

        # 5. Canonical model_config.json and layouts.json
        main_cfg = MainModelConfig(**dataclasses.asdict(sc))
        model_config_bytes = canonical_json(model_config_payload(main_cfg))
        model_config_sha = hashlib.sha256(model_config_bytes).hexdigest()
        (tmp_out / "model_config.json").write_bytes(model_config_bytes)
        _fsync_file(tmp_out / "model_config.json")
        files_meta["model_config.json"] = {
            "sha256": model_config_sha,
            "nbytes": len(model_config_bytes),
        }

        layouts_doc = layout_document(layouts)
        layouts_bytes = canonical_json(layouts_doc)
        layouts_file_sha = hashlib.sha256(layouts_bytes).hexdigest()
        (tmp_out / "layouts.json").write_bytes(layouts_bytes)
        _fsync_file(tmp_out / "layouts.json")
        files_meta["layouts.json"] = {
            "sha256": layouts_file_sha,
            "nbytes": len(layouts_bytes),
        }

        router_family = bool(lth.get("router_family", True))
        manifest: dict[str, Any] = {
            "schema": SCHEMA,
            "run_id": run_id,
            "run_genesis_id": str(ro.get("run_genesis_id") or ""),
            "shape_id": shape_id,
            "target_version_spec": target_spec,
            "cut_rule": cut_rule,
            "cut_unix_s": cut_unix_s,
            "router_lag_capped": bool(router_lag_capped),
            **({"clamped_fragments": clamped_fragments} if clamped_fragments else {}),
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_config_sha256": model_config_sha,
            "layout_sha256": layout_sha256(layouts),
            "trunk_genesis_sha256": genesis_sha,
            "owner_genesis_bank_sha256": sealed_bank_sha or "",
            "router_family": router_family,
            "router_fragment_id": router_fragment_id,
            "adapters_in_published_model": False,
            "adapter_policy": (
                dict(genesis_bank.adapter) if genesis_bank is not None and genesis_bank.adapter is not None else None
            ),
            "trunk_versions": {str(f): int(target_versions[f]) for f in all_fragments},
            "expert_versions": {k: int(v["base_version"]) for k, v in sorted(experts_meta.items())},
            "expert_sources": {"evl_published": evl_count, "genesis_fallback": genesis_count},
            "relays_inspected": len(rdirs),
            "relays_with_evl": int(evl["relays_with_evl"]),
            "trunk": trunk_meta,
            "experts": experts_meta,
            "files": files_meta,
        }
        manifest_bytes = canonical_json(manifest)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        (tmp_out / "manifest.json").write_bytes(manifest_bytes)
        _fsync_file(tmp_out / "manifest.json")
        (tmp_out / "manifest.sha256").write_text(manifest_sha + "\n", encoding="utf-8")
        _fsync_file(tmp_out / "manifest.sha256")

        os.rename(tmp_out, out)
        return dict(manifest, manifest_sha256=manifest_sha, output_dir=str(out))
    except BaseException:
        shutil.rmtree(tmp_out, ignore_errors=True)
        raise
    finally:
        if owned_scratch:
            shutil.rmtree(scratch, ignore_errors=True)


def _layouts_from_checkpoint_doc(layouts_doc: Mapping[str, Any]) -> dict[int, Any]:
    """Build layout objects compatible with both relay_model_export and fragment_digest_from_raw_bytes."""
    from mesh.participant.backends.synthetic.layout import KeySlice, SyntheticFragmentLayout

    out: dict[int, Any] = {}
    for p_str, row in layouts_doc.items():
        fid = int(p_str)
        keys = list(row["key_order"])
        shapes = [tuple(int(d) for d in s) for s in row["shapes"]]
        offsets = list(row.get("offsets") or ())
        classes = list(row.get("classes") or ["general"] * len(keys))
        if not offsets:
            cur = 0
            for sh in shapes:
                offsets.append(cur)
                cur += math.prod(sh)
        slices = tuple(
            KeySlice(
                key=str(k),
                offset=int(off),
                numel=math.prod(sh),
                shape=sh,
                cls=str(cls),
                dense=True,
            )
            for k, off, sh, cls in zip(keys, offsets, shapes, classes, strict=True)
        )
        out[fid] = SyntheticFragmentLayout(
            fragment_id=fid,
            numel=int(row["numel"]),
            keys=slices,
        )
    return out


def verify_backbone_checkpoint(ckpt_dir: str | Path) -> dict[str, Any]:
    """Verify every digest, trunk fragment state hash, and expert frame checksum in ``ckpt_dir``."""
    root = Path(ckpt_dir).resolve()
    mpath = root / "manifest.json"
    spath = root / "manifest.sha256"
    if not mpath.is_file() or not spath.is_file():
        raise BackboneCheckpointError(f"missing manifest.json or manifest.sha256 in {root}")
    raw_manifest = mpath.read_bytes()
    expected_msha = spath.read_text(encoding="utf-8").strip()
    actual_msha = hashlib.sha256(raw_manifest).hexdigest()
    if actual_msha != expected_msha:
        raise BackboneCheckpointError(
            f"manifest.sha256 mismatch: {actual_msha} != {expected_msha}"
        )
    manifest = json.loads(raw_manifest.decode("utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise BackboneCheckpointError(f"unsupported backbone checkpoint schema: {manifest.get('schema')!r}")

    # Verify every listed file's size and SHA-256 (refusing symlinks and path escape)
    files_meta = manifest.get("files") or {}
    for rel, row in files_meta.items():
        p = (root / rel).resolve()
        if p.is_symlink() or not p.is_relative_to(root):
            raise BackboneCheckpointError(f"unsafe checkpoint file path: {rel}")
        if not p.is_file():
            raise BackboneCheckpointError(f"missing checkpoint file: {rel}")
        if p.stat().st_size != int(row["nbytes"]):
            raise BackboneCheckpointError(
                f"checkpoint file size mismatch for {rel}: {p.stat().st_size} != {row['nbytes']}"
            )
        actual_sha = sha256_file(p)
        if actual_sha != str(row["sha256"]):
            raise BackboneCheckpointError(
                f"checkpoint file sha256 mismatch for {rel}: {actual_sha} != {row['sha256']}"
            )

    # Verify layouts & trunk fragment digests
    layouts_doc = json.loads((root / "layouts.json").read_text(encoding="utf-8"))
    layouts = _layouts_from_checkpoint_doc(layouts_doc)
    if layout_sha256(layouts) != str(manifest["layout_sha256"]):
        raise BackboneCheckpointError("checkpoint layout_sha256 mismatch")

    for f_str, trow in (manifest.get("trunk") or {}).items():
        fid = int(f_str)
        lay = layouts[fid]
        raw = (root / trow["path"]).read_bytes()
        is_fp32 = trow.get("dtype") == "float32"
        got_d = fragment_digest_from_raw_bytes(lay, raw, is_fp32=is_fp32)
        if got_d != str(trow["digest"]):
            raise BackboneCheckpointError(
                f"trunk fragment {fid} state digest mismatch: {got_d} != {trow['digest']}"
            )

    # Verify every expert MEXP1 keyframe artifact + state checksum
    run_id = str(manifest["run_id"])
    for wire_key, erow in (manifest.get("experts") or {}).items():
        raw = (root / erow["path"]).read_bytes()
        art = ExpertStateArtifact.from_bytes(raw)
        m = art.manifest
        if (
            m.kind != "keyframe"
            or m.key.wire_key != wire_key
            or m.run_id != run_id
            or int(m.new_version) != int(erow["base_version"])
            or str(m.new_checksum) != str(erow["state_checksum"])
        ):
            raise BackboneCheckpointError(f"expert artifact manifest mismatch for {wire_key}")
        decode_federated_expert_state(
            art.payload,
            torch.empty(0, dtype=torch.int8),
            expected_kind="keyframe",
            expected_base_version=-1,
            expected_new_version=int(m.new_version),
            expected_state_checksum=str(m.new_checksum),
            device="cpu",
        )

    return dict(manifest, manifest_sha256=actual_msha)


def export_inference_from_backbone_checkpoint(
    *,
    ckpt_dir: str | Path,
    output_dir: str | Path,
    compact: bool = False,
    attention_mode: str = "dense",
    disk_reserve_bytes: int = 0,
    threads: int | None = None,
    nice: int | None = None,
) -> dict[str, Any]:
    """Turn a verified backbone checkpoint into the release tooling's inference export."""
    _apply_cpu_budget(threads=threads, nice=nice)
    from ops.fleet.export_model_census import generate as generate_census

    root = Path(ckpt_dir).resolve()
    out = Path(output_dir).resolve()
    if out.exists():
        raise BackboneCheckpointError(f"inference export destination already exists: {out}")

    manifest = verify_backbone_checkpoint(root)
    layouts = _layouts_from_checkpoint_doc(json.loads((root / "layouts.json").read_text(encoding="utf-8")))
    model_config_bytes = (root / "model_config.json").read_bytes()
    run_id = str(manifest["run_id"])
    generation = str(manifest.get("run_genesis_id") or "1")
    router_family = bool(manifest.get("router_family", True))

    coverage = generate_census(
        model_config_bytes,
        run_id=run_id,
        generation=generation,
        attention_mode=attention_mode,
        router_family=router_family,
    )

    # Stage a temporary relay_pack directory pointing at the verified checkpoint blobs
    pack_root = Path(tempfile.mkdtemp(prefix="backbone_inf_pack_"))
    try:
        (pack_root / "trunk").mkdir(parents=True, exist_ok=True)
        (pack_root / "experts").mkdir(parents=True, exist_ok=True)

        pack_trunk: dict[str, dict[str, Any]] = {}
        for f_str, trow in sorted(manifest["trunk"].items(), key=lambda it: int(it[0])):
            rel = str(trow["path"])
            src = root / rel
            dst = pack_root / rel
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            pack_trunk[f_str] = {
                "version": int(trow["version"]),
                "digest": str(trow["digest"]),
                "path": rel,
                "sha256": str(trow["sha256"]),
                "nbytes": int(trow["nbytes"]),
            }

        pack_experts: dict[str, dict[str, Any]] = {}
        published_heads: dict[str, dict[str, Any]] = {}
        for wire_key, erow in sorted(manifest["experts"].items()):
            rel = str(erow["path"])
            src = root / rel
            dst = pack_root / rel
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            pack_experts[wire_key] = {
                "base_version": int(erow["base_version"]),
                "scale_version": int(erow["scale_version"]),
                "writer_term": int(erow["writer_term"]),
                "membership_epoch": int(erow["membership_epoch"]),
                "state_checksum": str(erow["state_checksum"]),
                "source_step": int(erow.get("source_step", 0)),
                "path": rel,
                "sha256": str(erow["sha256"]),
                "nbytes": int(erow["nbytes"]),
            }
            published_heads[wire_key] = {
                "base_version": int(erow["base_version"]),
                "scale_version": int(erow["scale_version"]),
                "writer_term": int(erow["writer_term"]),
                "membership_epoch": int(erow["membership_epoch"]),
                "state_checksum": str(erow["state_checksum"]),
                "sha256": str(erow["sha256"]),
                "nbytes": int(erow["nbytes"]),
            }

        file_hashes = {
            row["path"]: row["sha256"]
            for row in list(pack_trunk.values()) + list(pack_experts.values())
        }
        pack_doc: dict[str, Any] = {
            "schema": PACK_SCHEMA,
            "run_id": run_id,
            "generation": generation,
            "sequence": 0,
            "layout_sha256": layout_sha256(layouts),
            "model_config_sha256": str(manifest["model_config_sha256"]),
            "trunk": pack_trunk,
            "experts": pack_experts,
            "content_sha256": doc_sha256(file_hashes),
        }
        pack_doc["manifest_sha256"] = pack_manifest_sha256(pack_doc)
        (pack_root / "manifest.json").write_bytes(canonical_json(pack_doc))

        exporter = export_compact_model if compact else export_model
        result = exporter(
            pack_dir=pack_root,
            output=out,
            layouts=layouts,
            coverage=coverage,
            indexer_bundle=None,
            router_bundle=None,
            constants=None,
            model_config=model_config_bytes,
            disk_reserve_bytes=int(disk_reserve_bytes),
            published_heads=published_heads,
            _inference_reader=True,
        )

        # Independent read-back verification before returning
        if compact:
            verified = verify_compact_export(out)
            tensor_count = len(verified["tensors"])
        else:
            load_export(out)
            tensor_count = len(result["tensors"])

        return {
            "schema": str(result["schema"]),
            "artifact_kind": str(result["artifact_kind"]),
            "output_dir": str(out),
            "source_checkpoint_dir": str(root),
            "source_checkpoint_manifest_sha256": str(manifest["manifest_sha256"]),
            "run_id": run_id,
            "shape_id": str(manifest["shape_id"]),
            "tensors": int(tensor_count),
            "experts": len(pack_experts),
            "trunk_versions": dict(manifest["trunk_versions"]),
            "payload_bytes": result.get("payload_bytes"),
        }
    finally:
        shutil.rmtree(pack_root, ignore_errors=True)


def load_checkpoint_tensors_for_restore(
    ckpt_dir: str | Path,
    *,
    expected_shape_id: str,
) -> tuple[
    dict[str, torch.Tensor],
    dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, float, float]],
    dict[str, Any],
]:
    """Verify ``ckpt_dir`` and return ``(trunk_tensors, expert_banks, manifest)`` for seeding a new run."""
    root = Path(ckpt_dir).resolve()
    manifest = verify_backbone_checkpoint(root)
    if str(manifest["shape_id"]) != str(expected_shape_id):
        raise BackboneCheckpointError(
            f"checkpoint shape_id {manifest['shape_id']!r} != expected {expected_shape_id!r}"
        )

    sc = shape_config(expected_shape_id)
    layer_indices = [i for i, c in enumerate(sc.hybrid_override_pattern) if c == "E"]
    n_layers = len(layer_indices)
    n_experts = int(sc.n_routed_experts)
    moe_inter = int(sc.moe_intermediate_size)
    moe_latent = int(sc.moe_latent_dim or sc.d_model)

    qb_aliases = {f"qb_beta.moe{ordinal}": f"layers.{layer}.router.qb_beta" for ordinal, layer in enumerate(layer_indices)}

    layouts = _layouts_from_checkpoint_doc(json.loads((root / "layouts.json").read_text(encoding="utf-8")))
    trunk_tensors: dict[str, torch.Tensor] = {}
    split_parts: dict[str, list[tuple[int, int, torch.Tensor]]] = {}

    for f_str, trow in sorted(manifest["trunk"].items(), key=lambda it: int(it[0])):
        fid = int(f_str)
        lay = layouts[fid]
        raw = (root / trow["path"]).read_bytes()
        dtype = torch.float32 if trow.get("dtype") == "float32" else torch.bfloat16
        flat = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
        pos = 0
        for name, shape in zip(lay.key_order, lay.shapes, strict=True):
            mapped = qb_aliases.get(name, name)
            n = math.prod(shape)
            tensor = flat[pos : pos + n].reshape(shape).clone()
            m = _SPLIT_KEY.fullmatch(mapped)
            if m:
                base, start, end = m.group(1), int(m.group(2)), int(m.group(3))
                split_parts.setdefault(base, []).append((start, end, tensor))
            else:
                trunk_tensors[mapped] = tensor
            pos += n
        if pos != flat.numel():
            raise BackboneCheckpointError(
                f"trunk fragment {fid} layout covers {pos} of {flat.numel()} elements"
            )

    for base, parts in split_parts.items():
        parts.sort(key=lambda item: item[0])
        end = 0
        for start, stop, tensor in parts:
            if start != end or stop <= start or tensor.shape[-1] != stop - start:
                raise BackboneCheckpointError(f"split trunk tensor overlap/hole for {base}")
            end = stop
        trunk_tensors[base] = torch.cat([p[2] for p in parts], dim=-1).contiguous()

    # Decode every expert into (codes_up [inter, d_in], codes_dn [d_in, inter], alpha_up, alpha_dn)
    expert_banks: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, float, float]] = {}
    n_up = moe_inter * moe_latent
    n_dn = moe_latent * moe_inter
    for ordinal in range(n_layers):
        for expert in range(n_experts):
            wire_key = f"moe{ordinal}.expert{expert}"
            erow = (manifest.get("experts") or {}).get(wire_key)
            if erow is None:
                raise BackboneCheckpointError(f"checkpoint missing expert {wire_key}")
            raw = (root / erow["path"]).read_bytes()
            art = ExpertStateArtifact.from_bytes(raw)
            dec = decode_federated_expert_state(
                art.payload,
                torch.empty(0, dtype=torch.int8),
                expected_kind="keyframe",
                expected_base_version=-1,
                expected_new_version=int(art.manifest.new_version),
                expected_state_checksum=str(art.manifest.new_checksum),
                device="cpu",
            )
            if int(dec.codes.numel()) != n_up + n_dn:
                raise BackboneCheckpointError(
                    f"expert {wire_key} code count {dec.codes.numel()} != {n_up + n_dn}"
                )
            if int(dec.alphas.numel()) < 2:
                raise BackboneCheckpointError(
                    f"expert {wire_key} has {dec.alphas.numel()} alphas, expected >= 2"
                )
            codes_up = dec.codes[:n_up].reshape(moe_inter, moe_latent).to(torch.int8).contiguous().clone()
            codes_dn = dec.codes[n_up : n_up + n_dn].reshape(moe_latent, moe_inter).to(torch.int8).contiguous().clone()
            expert_banks[(ordinal, expert)] = (
                codes_up,
                codes_dn,
                float(dec.alphas[0].item()),
                float(dec.alphas[1].item()),
            )

    return trunk_tensors, expert_banks, manifest
