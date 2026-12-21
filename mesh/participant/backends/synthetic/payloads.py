"""Pure-NumPy deterministic trunk & expert payload generators for synthetic learners.

Every wire payload is 100% deterministic from ``(seed, participant_id, incarnation,
step, fragment_id, ...)`` and uses the REAL wire codecs:
  - Trunk ``rda`` / ``avg`` lanes: ``csrda_wire.encode_contribution_buffered``
    (exact block_size=4096, value_bits=4 hq4 sparse/dense CSRC frames) +
    ``trunk_syncer.wire.Envelope`` / ``LanePacket``.
  - Trunk ``router_avg`` fragment: ``RAVG1\\0`` dense fp32/bf16 snapshots.
  - Expert folds: ``MEXP1\\0`` manifest + deterministic payload with SHA-256
    integrity check.

Memory is strictly bounded: payloads are generated on demand and discarded
immediately after RPC completion (zero persistent model copies per learner).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from mesh.participant.backends.synthetic.layout import SyntheticFragmentLayout, _f32_to_bf16_bytes
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_syncer.wire import (
    CLS_AVG,
    CLS_RDA,
    Envelope,
    LanePacket,
    cid_of,
)

ROUTER_AVG_FAMILY = "router_avg"
ROUTER_AVG_MAGIC = b"RAVG1\0"
EXPERT_FOLD_MAGIC = b"MEXP1\0"
ENCODER_TAG = "trunk-learner-v1"

# Coprime stride for fast O(k) unique block-local sparse indices modulo block_size=4096.
_SPARSE_STRIDE = 1031


@dataclass(frozen=True)
class BuiltTrunkOffer:
    envelope: Envelope
    packets: dict[tuple[str, str], bytes]
    total_bytes: int
    metadata: dict[str, Any]


def _rng_for(*parts: Any) -> np.random.Generator:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\0")
    seed_int = int.from_bytes(h.digest(), "little")
    return np.random.default_rng(seed_int)


def _deterministic_block_packet(
    rng: np.random.Generator,
    *,
    numel: int,
    density: float,
    block_size: int,
    value_bits: int,
    scale_mag: float,
    sign_bias: float = 0.0,
    canonical: bool = False,
) -> tuple[wire.Packet, float]:
    """Generate a valid sparse/dense hq4 ``wire.Packet`` and its exact L2 norm.

    ``sign_bias`` (sealed held-out loss probe; 0 = values exactly as before): the probability that
    a value is positive. The synthetic held-out objective improves along the all-positive
    direction, so a biased update is one that "learns" and an unbiased one is noise.
    """
    n_blocks = (numel + block_size - 1) // block_size
    dense = density >= 1.0 or numel <= block_size and density >= 0.99
    if dense:
        vals = rng.integers(-7, 8, size=(n_blocks, block_size), dtype=np.int8)
        if sign_bias > 0.0:
            vals = np.where(rng.random(vals.shape) < sign_bias, np.abs(vals), -np.abs(vals)).astype(np.int8)
        # Ensure at least one nonzero entry so g_norm > 0
        vals[:, 0] = np.where(vals[:, 0] == 0, np.int8(7), vals[:, 0])
        scales = rng.uniform(0.5 * scale_mag, 1.5 * scale_mag, size=(n_blocks,)).astype(np.float32)
        rem = numel % block_size
        if rem:
            vals[-1, rem:] = 0
        deq = vals.astype(np.float32) * scales[:, None]
        sq_norm = float(np.sum(deq * deq, dtype=np.float64))
        pkt = wire.Packet(sparse=False, k=block_size, values=vals, scales=scales, indices=None)
        return pkt, sq_norm

    k = min(block_size, max(1, int(math.ceil(block_size * density))))
    # Fast vectorized unique block-local indices in [0, block_size):
    # For each block b, start at offset_b and step by odd _SPARSE_STRIDE mod block_size.
    # Because block_size is a power of 2 (4096) and _SPARSE_STRIDE is odd, every offset
    # visits all block_size positions with zero duplicates!
    offsets = rng.integers(0, block_size, size=(n_blocks, 1), dtype=np.int32)
    steps = (np.arange(k, dtype=np.int32) * _SPARSE_STRIDE)[None, :]
    idx = ((offsets + steps) & (block_size - 1)).astype(np.uint16)
    vals = rng.integers(-7, 8, size=(n_blocks, k), dtype=np.int8)
    if sign_bias > 0.0:
        vals = np.where(rng.random(vals.shape) < sign_bias, np.abs(vals), -np.abs(vals)).astype(np.int8)
        vals[:, 0] = np.where(rng.random(n_blocks) < sign_bias, np.int8(7), np.int8(-7))  # top entry +-7, nonzero
    else:
        vals[:, 0] = np.int8(7)  # guarantees hq4 top entry is +-7 and nonzero
    scales = rng.uniform(0.5 * scale_mag, 1.5 * scale_mag, size=(n_blocks,)).astype(np.float32)

    rem = numel % block_size
    if rem:
        # Ensure last block has at least one in-range coordinate and ZERO at padding positions
        last_in = idx[-1] < rem
        if not bool(np.any(last_in)):
            idx[-1, 0] = np.uint16(0)
            last_in = idx[-1] < rem
        vals[-1, ~last_in] = 0
        # Guarantee at least one nonzero in-range entry in last block
        first_in = int(np.nonzero(last_in)[0][0])
        vals[-1, first_in] = np.int8(7)
        deq_last = (vals[-1, last_in].astype(np.float32) * scales[-1])
        deq_prev = (vals[:-1].astype(np.float32) * scales[:-1, None]) if n_blocks > 1 else np.empty(0, dtype=np.float32)
        sq_norm = float(np.sum(deq_prev * deq_prev, dtype=np.float64) + np.sum(deq_last * deq_last, dtype=np.float64))
    else:
        deq = vals.astype(np.float32) * scales[:, None]
        sq_norm = float(np.sum(deq * deq, dtype=np.float64))
    if canonical:
        # sealed offer_coding: the same packet with positions ascending inside every block, values
        # moved with them (without the flag nothing here changes)
        order = np.argsort(idx, axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, axis=1)
        vals = np.take_along_axis(vals, order, axis=1)
    pkt = wire.Packet(sparse=True, k=k, values=vals, scales=scales, indices=idx)
    return pkt, sq_norm


def _encode_class_lane(
    *,
    seed: int,
    participant_id: str,
    node_id: int,
    incarnation: int,
    step: int,
    layout: SyntheticFragmentLayout,
    cls_name: str,
    version: int,
    density: float,
    semantic: str,
    content_key: str | None = None,
    objective_bias: float = 0.0,
    canonical: bool = False,
) -> tuple[bytes, float]:
    """Encode one deterministic CSRC lane frame and return ``(raw_bytes, norm)``.

    ``content_key`` (duplicate assignment sealed): the values are a function of the key alone,
    which names the granted block window and the base version, the way a real update is a
    function of the data and the base and not of who computed it.
    """
    c_keys = layout.keys_for_class(cls_name)
    lane_id = wire.LANE_NORMAL if cls_name == CLS_RDA else wire.LANE_SENSITIVE
    bs = int(layout.block_size)
    vb = int(layout.value_bits)
    if content_key:
        rng = _rng_for("trunk-lane-window", seed, content_key, layout.fragment_id, cls_name, semantic)
    else:
        rng = _rng_for("trunk-lane", seed, participant_id, incarnation, step, layout.fragment_id, cls_name, semantic, version)

    # Small realistic update scale (unit-direction scaled for rda; parameter-space for avg)
    scale_mag = 1e-3 if cls_name == CLS_RDA else 2e-4
    contrib_keys: list[wire.ContributionKey] = []
    sq_total = 0.0
    for ks in c_keys:
        eff_density = 1.0 if (cls_name == CLS_AVG and ks.dense) else float(density)
        pkt, sq = _deterministic_block_packet(
            rng,
            numel=ks.numel,
            density=eff_density,
            block_size=bs,
            value_bits=vb,
            scale_mag=scale_mag,
            **({"sign_bias": float(objective_bias)} if (objective_bias and semantic == "fresh") else {}),
            **({"canonical": True} if canonical else {}),
        )
        sq_total += sq
        n_blocks = (ks.numel + bs - 1) // bs
        contrib_keys.append(
            wire.ContributionKey(numel=ks.numel, n_blocks=n_blocks, lane=lane_id, fresh=pkt, debt=None)
        )
    norm = math.sqrt(max(sq_total, 1e-24))
    # For rda unit-direction packets, g_norm scales the unit vector; keep it modest so updates stay finite/bounded.
    reported_norm = min(0.05, max(1e-4, norm * 0.01)) if cls_name == CLS_RDA else norm
    summary = np.zeros(8, dtype=np.float32)
    summary[0] = np.float32(reported_norm)
    contrib = wire.Contribution(
        fragment_id=int(layout.fragment_id),
        boundary_index=int(version) + 1,
        box_id=int(node_id),
        geometry_hash=layout.geometry_hash(cls_name),
        semantic_hash=wire.semantic_hash({"encoder": ENCODER_TAG, "cls": cls_name, "lane": semantic}),
        topology_digest=0,
        ref_hash=0,
        applied_seq=int(version),
        summary=summary,
        block_size=bs,
        value_bits=vb,
        keys=contrib_keys,
    )
    raw = wire.encode_contribution_buffered(contrib)
    return raw, float(reported_norm)


def _encode_router_snapshot(
    *,
    seed: int,
    participant_id: str,
    node_id: int,
    incarnation: int,
    step: int,
    layout: SyntheticFragmentLayout,
    run_epoch: int,
    term: int,
    version: int,
    offer_id: str,
    content_key: str | None = None,
) -> tuple[bytes, float]:
    """Encode a deterministic ``RAVG1\\0`` router snapshot in pure NumPy."""
    if content_key:
        rng = _rng_for("router-snap-window", seed, content_key, layout.fragment_id)
    else:
        rng = _rng_for("router-snap", seed, participant_id, incarnation, step, layout.fragment_id, version)
    vals = rng.normal(loc=0.0, scale=0.02, size=layout.numel).astype(np.float32)
    keys = [k.key for k in layout.keys]
    is_fp32 = any(k.endswith("router.qb_beta") or k.startswith("qb_beta.") for k in keys)
    raw_vals = np.ascontiguousarray(vals, dtype=np.float32).tobytes() if is_fp32 else _f32_to_bf16_bytes(vals)
    meta = {
        "run_epoch": int(run_epoch),
        "term": int(term),
        "fragment_id": int(layout.fragment_id),
        "version": int(version),
        "node_id": int(node_id),
        "incarnation": int(incarnation),
        "offer_id": str(offer_id),
        "keys": keys,
        "numel": int(layout.numel),
    }
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    blob = ROUTER_AVG_MAGIC + struct.pack("<I", len(header)) + header + raw_vals
    norm = float(np.linalg.norm(vals))
    return blob, norm


def build_trunk_offer(
    *,
    seed: int,
    participant_id: str,
    node_id: int,
    incarnation: int,
    step: int,
    layout: SyntheticFragmentLayout,
    run_epoch: int,
    term: int,
    version: int,
    base_digest: str,
    steps_in_window: int = 24,
    tokens_in_window: int = 24 * 4096,
    density: float = 0.125,
    debt_density_ratio: float = 0.0,
    step_s: float = 0.5,
    fault_mode: str = "none",
    density_epoch: int = 0,
    nominal_tokens_per_step: int = 0,
    nominal_sequence: int = 0,
    is_owner: bool = False,
    grant_ids: tuple[str, ...] = (),
    content_key: str | None = None,
    objective_bias: float = 0.0,
    canonical: bool = False,
    state_root: str = "",
) -> BuiltTrunkOffer:
    """Build one complete wire-ready trunk ``Envelope`` + packet blobs.

    ``fault_mode`` supports:
      - ``"none"``: valid deterministic offer
      - ``"malformed_offer"``: corrupted CSRC magic/payload (must be refused)
      - ``"stale_offer"``: version decremented by 2 (must be refused stale)
      - ``"wrong_digest"``: wrong ``base_digest`` (must be refused)
    """
    eff_version = int(version)
    eff_base_digest = str(base_digest)
    if fault_mode == "stale_offer":
        eff_version = max(0, eff_version - 2) if eff_version >= 2 else eff_version
        if eff_version == version:
            eff_base_digest = "0" * len(eff_base_digest)
    elif fault_mode == "wrong_digest":
        eff_base_digest = ("f" if not eff_base_digest.startswith("f") else "0") * max(32, len(eff_base_digest))

    offer_id = f"sim-n{node_id}-i{incarnation}-f{layout.fragment_id}-v{eff_version}-s{step}"
    if fault_mode != "none":
        offer_id = f"{offer_id}-{fault_mode}"

    lanes: list[LanePacket] = []
    packets: dict[tuple[str, str], bytes] = {}
    total_bytes = 0

    if layout.is_router_fragment:
        fresh_b, g_norm = _encode_router_snapshot(
            seed=seed,
            participant_id=participant_id,
            node_id=node_id,
            incarnation=incarnation,
            step=step,
            layout=layout,
            run_epoch=run_epoch,
            term=term,
            version=eff_version,
            offer_id=offer_id,
            content_key=content_key,
        )
        if fault_mode == "malformed_offer":
            fresh_b = b"BADMAGIC" + fresh_b[8:]
        fcid = cid_of(fresh_b)
        lanes.append(
            LanePacket(
                cls=ROUTER_AVG_FAMILY,
                g_norm=g_norm,
                e_norm=0.0,
                fresh_cid=fcid,
                debt_cid="",
                fresh_bytes=len(fresh_b),
                debt_bytes=0,
            )
        )
        packets[(ROUTER_AVG_FAMILY, "fresh")] = fresh_b
        total_bytes += len(fresh_b)
    else:
        for cls_name in sorted(layout.classes):
            fresh_b, g_norm = _encode_class_lane(
                seed=seed,
                participant_id=participant_id,
                node_id=node_id,
                incarnation=incarnation,
                step=step,
                layout=layout,
                cls_name=cls_name,
                version=eff_version,
                density=density,
                semantic="fresh",
                content_key=content_key,
                objective_bias=objective_bias,
                **({"canonical": True} if canonical else {}),
            )
            if fault_mode == "malformed_offer":
                fresh_b = b"CORRUPT!" + fresh_b[8:]
            fcid = cid_of(fresh_b)
            packets[(cls_name, "fresh")] = fresh_b
            total_bytes += len(fresh_b)

            debt_cid = ""
            debt_bytes = 0
            e_norm = g_norm * 0.1
            if debt_density_ratio > 0.0:
                debt_b, e_norm = _encode_class_lane(
                    seed=seed,
                    participant_id=participant_id,
                    node_id=node_id,
                    incarnation=incarnation,
                    step=step,
                    layout=layout,
                    cls_name=cls_name,
                    version=eff_version,
                    density=max(1e-4, density * debt_density_ratio),
                    semantic="debt",
                    content_key=content_key,
                    **({"canonical": True} if canonical else {}),
                )
                debt_cid = cid_of(debt_b)
                debt_bytes = len(debt_b)
                packets[(cls_name, "debt")] = debt_b
                total_bytes += debt_bytes

            lanes.append(
                LanePacket(
                    cls=cls_name,
                    g_norm=g_norm,
                    e_norm=e_norm,
                    fresh_cid=fcid,
                    debt_cid=debt_cid,
                    fresh_bytes=len(fresh_b),
                    debt_bytes=debt_bytes,
                )
            )

    env = Envelope(
        run_epoch=int(run_epoch),
        term=int(term),
        fragment_id=int(layout.fragment_id),
        version=eff_version,
        node_id=int(node_id),
        incarnation=int(incarnation),
        offer_id=offer_id,
        c_tokens=int(tokens_in_window),
        c_steps=int(steps_in_window),
        base_digest=eff_base_digest,
        lanes=tuple(lanes),
        step_s=float(step_s),
        density=float(density),
        density_epoch=int(density_epoch),
        nominal_tokens_per_step=(
            int(nominal_tokens_per_step)
            if int(nominal_tokens_per_step) > 0
            else max(1, int(tokens_in_window) // max(1, int(steps_in_window)))
        ),
        nominal_sequence=int(nominal_sequence),
        **({"grant_ids": tuple(str(g) for g in grant_ids)} if grant_ids else {}),
        **({"state_root": str(state_root)} if state_root and not layout.is_router_fragment else {}),
    )
    meta = {
        "seed": int(seed),
        "participant_id": str(participant_id),
        "node_id": int(node_id),
        "incarnation": int(incarnation),
        "step": int(step),
        "fragment_id": int(layout.fragment_id),
        "version": eff_version,
        "term": int(term),
        "base_digest": eff_base_digest,
        "c_steps": int(steps_in_window),
        "c_tokens": int(tokens_in_window),
        "step_s": float(step_s),
        "offer_id": offer_id,
        "fault_mode": fault_mode,
        "density": float(density),
        "density_epoch": int(density_epoch),
        "debt_density_ratio": float(debt_density_ratio),
        "nominal_tokens_per_step": int(nominal_tokens_per_step),
        "nominal_sequence": int(nominal_sequence),
        "is_owner": bool(is_owner),
        "lane_cids": {lp.cls: {"fresh": lp.fresh_cid, "debt": lp.debt_cid} for lp in lanes},
        "total_bytes": total_bytes,
        **({"grant_ids": [str(g) for g in grant_ids]} if grant_ids else {}),
        **({"content_key": str(content_key)} if content_key else {}),
        **({"objective_bias": float(objective_bias)} if objective_bias else {}),
        **({"canonical": True} if canonical else {}),
    }
    return BuiltTrunkOffer(envelope=env, packets=packets, total_bytes=total_bytes, metadata=meta)


def build_expert_fold_payload(
    *,
    seed: int,
    participant_id: str,
    incarnation: int,
    step: int,
    layer: int,
    expert: int,
    payload_bytes: int = 4096,
) -> tuple[bytes, str]:
    """Build a deterministic ``MEXP1\\0`` expert fold payload and return ``(raw_bytes, sha256_hex)``."""
    rng = _rng_for("expert-fold", seed, participant_id, incarnation, step, layer, expert)
    body = rng.integers(0, 256, size=max(64, int(payload_bytes)), dtype=np.uint8).tobytes()
    body_sha = hashlib.sha256(body).hexdigest()
    manifest = {
        "v": 1,
        "format": "synthetic-mexp-v1",
        "seed": int(seed),
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "step": int(step),
        "layer": int(layer),
        "expert": int(expert),
        "body_bytes": len(body),
        "body_sha256": body_sha,
    }
    man_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw = EXPERT_FOLD_MAGIC + struct.pack("<I", len(man_bytes)) + man_bytes + body
    return raw, hashlib.sha256(raw).hexdigest()


def verify_expert_fold_payload(raw: bytes, *, expected_seed: int | None = None) -> dict[str, Any]:
    """Verify deterministic ``MEXP1\\0`` payload integrity and exact content reproduction."""
    if not raw.startswith(EXPERT_FOLD_MAGIC) or len(raw) < len(EXPERT_FOLD_MAGIC) + 4:
        raise ValueError("invalid MEXP1 magic")
    man_len = struct.unpack_from("<I", raw, len(EXPERT_FOLD_MAGIC))[0]
    start = len(EXPERT_FOLD_MAGIC) + 4
    if len(raw) < start + man_len:
        raise ValueError("truncated MEXP1 manifest")
    man = json.loads(raw[start:start + man_len].decode("utf-8"))
    body = raw[start + man_len:]
    if len(body) != int(man["body_bytes"]):
        raise ValueError("MEXP1 body length mismatch")
    actual_sha = hashlib.sha256(body).hexdigest()
    if actual_sha != man["body_sha256"]:
        raise ValueError(f"MEXP1 body sha256 mismatch: {actual_sha} != {man['body_sha256']}")
    seed = int(man["seed"]) if expected_seed is None else int(expected_seed)
    rebuilt, rebuilt_sha = build_expert_fold_payload(
        seed=seed,
        participant_id=str(man["participant_id"]),
        incarnation=int(man["incarnation"]),
        step=int(man["step"]),
        layer=int(man["layer"]),
        expert=int(man["expert"]),
        payload_bytes=int(man["body_bytes"]),
    )
    if hashlib.sha256(raw).hexdigest() != rebuilt_sha:
        raise ValueError("MEXP1 deterministic reproduction mismatch")
    return man
