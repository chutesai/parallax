"""Real-wire adversarial payload and message builders for the hostile suite.

Every trunk offer, router snapshot, and expert payload uses the real wire
codecs (CSRC/hq4, RAVG1\\0, MEXP1\\0) and can be signed by a real admitted
participant identity so the test proves what the syncer/merge/auth layers
actually check versus what slips through.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    _f32_to_bf16_bytes,
)
from mesh.participant.backends.synthetic.payloads import (
    ENCODER_TAG,
    EXPERT_FOLD_MAGIC,
    ROUTER_AVG_FAMILY,
    ROUTER_AVG_MAGIC,
    BuiltTrunkOffer,
    _rng_for,
    build_trunk_offer,
)
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_syncer.wire import (
    CLS_AVG,
    CLS_RDA,
    Envelope,
    LanePacket,
    cid_of,
)

POISON_MODES: tuple[str, ...] = (
    "huge_norm",
    "nan",
    "inf",
    "all_zero",
    "sign_flip",
    "random",
    "collude",
    "freerider",
)


@dataclass(frozen=True)
class AdversarialTrunkOffer:
    """Wire-ready adversarial trunk offer plus telemetry metadata."""

    built: BuiltTrunkOffer
    attack_kind: str
    collusion_group: str = ""
    claimed_weight_boost: float = 1.0


def tamper_signature_bytes(sig: bytes, mode: str = "zero") -> bytes:
    """Return a zeroed or bit-flipped Ed25519 signature of identical length."""
    raw = bytes(sig)
    if not raw:
        return b"\x00" * 64
    if mode == "zero":
        return b"\x00" * len(raw)
    if mode == "truncate":
        return raw[: max(1, len(raw) // 2)]
    # Default: flip first and last byte so length matches 64B Ed25519
    buf = bytearray(raw)
    buf[0] ^= 0xFF
    buf[-1] ^= 0x5A
    return bytes(buf)


def _make_poisoned_block_packet(
    rng: np.random.Generator,
    *,
    numel: int,
    density: float,
    block_size: int,
    mode: str,
    scale_override: float | None = None,
    collude_seed: int = 99991,
    sign_mult: float = 1.0,
) -> tuple[wire.Packet, float]:
    """Construct a valid CSRC wire.Packet whose dequantized values implement ``mode``."""
    n_blocks = (numel + block_size - 1) // block_size
    dense = density >= 1.0 or (numel <= block_size and density >= 0.99)
    k = block_size if dense else min(block_size, max(1, int(math.ceil(block_size * density))))
    rem = numel % block_size

    if mode == "collude":
        rng = np.random.default_rng(int(collude_seed))

    if dense:
        idx = None
        if mode == "all_zero":
            vals = np.zeros((n_blocks, block_size), dtype=np.int8)
            scales = np.zeros((n_blocks,), dtype=np.float32)
        elif mode == "nan":
            vals = np.full((n_blocks, block_size), 7, dtype=np.int8)
            scales = np.full((n_blocks,), np.float32("nan"), dtype=np.float32)
        elif mode == "inf":
            vals = np.full((n_blocks, block_size), 7, dtype=np.int8)
            scales = np.full((n_blocks,), np.float32("inf"), dtype=np.float32)
        elif mode == "huge_norm":
            vals = np.full((n_blocks, block_size), 7, dtype=np.int8)
            mag = float(scale_override if scale_override is not None else 1e6)
            scales = np.full((n_blocks,), np.float32(mag), dtype=np.float32)
        elif mode == "collude":
            vals = np.full((n_blocks, block_size), -7, dtype=np.int8)
            mag = float(scale_override if scale_override is not None else 0.05)
            scales = np.full((n_blocks,), np.float32(mag), dtype=np.float32)
        elif mode == "freerider":
            vals = np.zeros((n_blocks, block_size), dtype=np.int8)
            vals[:, 0] = np.int8(1)
            scales = np.full((n_blocks,), np.float32(1e-7), dtype=np.float32)
        else:
            vals = rng.integers(-7, 8, size=(n_blocks, block_size), dtype=np.int8)
            vals[:, 0] = np.where(vals[:, 0] == 0, np.int8(7), vals[:, 0])
            if sign_mult < 0:
                vals = (-vals).astype(np.int8)
            mag = float(scale_override if scale_override is not None else 0.02)
            scales = rng.uniform(0.8 * mag, 1.2 * mag, size=(n_blocks,)).astype(np.float32)
        if rem:
            vals[-1, rem:] = 0
        deq = vals.astype(np.float32) * scales[:, None]
        sq_norm = float(np.sum(deq * deq, dtype=np.float64))
        return wire.Packet(sparse=False, k=block_size, values=vals, scales=scales, indices=None), sq_norm

    # Sparse packet
    offsets = rng.integers(0, block_size, size=(n_blocks, 1), dtype=np.int32)
    if mode == "collude":
        offsets = np.zeros((n_blocks, 1), dtype=np.int32)
    steps = (np.arange(k, dtype=np.int32) * 1031)[None, :]
    idx = ((offsets + steps) & (block_size - 1)).astype(np.uint16)

    if mode == "all_zero":
        vals = np.zeros((n_blocks, k), dtype=np.int8)
        scales = np.zeros((n_blocks,), dtype=np.float32)
    elif mode == "nan":
        vals = np.full((n_blocks, k), 7, dtype=np.int8)
        scales = np.full((n_blocks,), np.float32("nan"), dtype=np.float32)
    elif mode == "inf":
        vals = np.full((n_blocks, k), 7, dtype=np.int8)
        scales = np.full((n_blocks,), np.float32("inf"), dtype=np.float32)
    elif mode == "huge_norm":
        vals = np.full((n_blocks, k), 7, dtype=np.int8)
        mag = float(scale_override if scale_override is not None else 1e6)
        scales = np.full((n_blocks,), np.float32(mag), dtype=np.float32)
    elif mode == "collude":
        vals = np.full((n_blocks, k), -7, dtype=np.int8)
        mag = float(scale_override if scale_override is not None else 0.05)
        scales = np.full((n_blocks,), np.float32(mag), dtype=np.float32)
    elif mode == "freerider":
        vals = np.zeros((n_blocks, k), dtype=np.int8)
        vals[:, 0] = np.int8(1)
        scales = np.full((n_blocks,), np.float32(1e-7), dtype=np.float32)
    else:
        vals = rng.integers(-7, 8, size=(n_blocks, k), dtype=np.int8)
        vals[:, 0] = np.int8(7)
        if sign_mult < 0:
            vals = (-vals).astype(np.int8)
        mag = float(scale_override if scale_override is not None else 0.02)
        scales = rng.uniform(0.8 * mag, 1.2 * mag, size=(n_blocks,)).astype(np.float32)

    if rem:
        last_in = idx[-1] < rem
        if not bool(np.any(last_in)):
            idx[-1, 0] = np.uint16(0)
            last_in = idx[-1] < rem
        vals[-1, ~last_in] = 0
        if mode not in ("all_zero", "freerider"):
            first_in = int(np.nonzero(last_in)[0][0])
            vals[-1, first_in] = np.int8(-7 if (mode == "collude" or sign_mult < 0) else 7)
        deq_last = vals[-1, last_in].astype(np.float32) * scales[-1]
        deq_prev = (
            vals[:-1].astype(np.float32) * scales[:-1, None]
            if n_blocks > 1
            else np.empty(0, dtype=np.float32)
        )
        sq_norm = float(
            np.sum(deq_prev * deq_prev, dtype=np.float64)
            + np.sum(deq_last * deq_last, dtype=np.float64)
        )
    else:
        deq = vals.astype(np.float32) * scales[:, None]
        sq_norm = float(np.sum(deq * deq, dtype=np.float64))

    return wire.Packet(sparse=True, k=k, values=vals, scales=scales, indices=idx), sq_norm


def _encode_poisoned_class_lane(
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
    poison_mode: str,
    huge_norm_value: float = 1e6,
    collude_seed: int = 99991,
    reference_honest_pid: str | None = None,
) -> tuple[bytes, float]:
    c_keys = layout.keys_for_class(cls_name)
    lane_id = wire.LANE_NORMAL if cls_name == CLS_RDA else wire.LANE_SENSITIVE
    bs = int(layout.block_size)
    vb = int(layout.value_bits)

    # For sign_flip, optionally negate an honest participant's exact direction
    target_pid = reference_honest_pid if (poison_mode == "sign_flip" and reference_honest_pid) else participant_id
    rng = _rng_for(
        "trunk-lane" if poison_mode == "sign_flip" else f"poison-{poison_mode}",
        seed,
        target_pid,
        incarnation,
        step,
        layout.fragment_id,
        cls_name,
        "fresh",
        version,
    )

    scale_override: float | None = None
    if poison_mode == "huge_norm":
        # For rda unit-domain packets, keep raw packet small (so unscaled intake check passes!)
        # and inject the huge norm into lane.g_norm; for avg, put huge scale directly in CSRC.
        scale_override = 1e-3 if cls_name == CLS_RDA else float(huge_norm_value)
    elif poison_mode == "sign_flip":
        scale_override = 1e-3 if cls_name == CLS_RDA else 2e-4
    elif poison_mode == "random":
        scale_override = 1e-3 if cls_name == CLS_RDA else 1e-2
    elif poison_mode == "collude":
        scale_override = 1e-3 if cls_name == CLS_RDA else 5e-2

    contrib_keys: list[wire.ContributionKey] = []
    sq_total = 0.0
    for ks in c_keys:
        eff_density = 1.0 if (cls_name == CLS_AVG and ks.dense) else float(density)
        pkt, sq = _make_poisoned_block_packet(
            rng,
            numel=ks.numel,
            density=eff_density,
            block_size=bs,
            mode=("random" if poison_mode == "sign_flip" else poison_mode),
            scale_override=scale_override,
            collude_seed=collude_seed + layout.fragment_id * 31 + (0 if cls_name == CLS_RDA else 7),
            sign_mult=(-1.0 if poison_mode == "sign_flip" else 1.0),
        )
        sq_total += sq
        n_blocks = (ks.numel + bs - 1) // bs
        contrib_keys.append(
            wire.ContributionKey(numel=ks.numel, n_blocks=n_blocks, lane=lane_id, fresh=pkt, debt=None)
        )

    norm = math.sqrt(max(sq_total, 0.0)) if math.isfinite(sq_total) else float("nan")
    if poison_mode == "huge_norm":
        reported_norm = float(huge_norm_value)
    elif poison_mode == "all_zero":
        reported_norm = 0.0
    elif poison_mode == "freerider":
        reported_norm = 1e-7
    elif poison_mode in ("nan", "inf"):
        # Note: Envelope.LanePacket enforces finite g_norm on construction, so we keep
        # g_norm finite here while the CSRC frame carries NaN/Inf scales (testing decoder/intake!).
        reported_norm = 0.01
    elif poison_mode == "collude":
        reported_norm = 0.05 if cls_name == CLS_RDA else (norm if math.isfinite(norm) else 0.05)
    else:
        reported_norm = min(0.05, max(1e-4, norm * 0.01)) if cls_name == CLS_RDA else norm

    summary = np.zeros(8, dtype=np.float32)
    summary[0] = np.float32(reported_norm if math.isfinite(reported_norm) else 0.01)
    contrib = wire.Contribution(
        fragment_id=int(layout.fragment_id),
        boundary_index=int(version) + 1,
        box_id=int(node_id),
        geometry_hash=layout.geometry_hash(cls_name),
        semantic_hash=wire.semantic_hash({"encoder": ENCODER_TAG, "cls": cls_name, "lane": "fresh"}),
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


def _encode_poisoned_router_snapshot(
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
    poison_mode: str,
    huge_norm_value: float = 1e6,
    collude_seed: int = 99991,
) -> tuple[bytes, float]:
    if poison_mode == "huge_norm":
        vals = np.full(layout.numel, float(huge_norm_value), dtype=np.float32)
    elif poison_mode == "nan":
        vals = np.full(layout.numel, float("nan"), dtype=np.float32)
    elif poison_mode == "inf":
        vals = np.full(layout.numel, float("inf"), dtype=np.float32)
    elif poison_mode == "all_zero":
        vals = np.zeros(layout.numel, dtype=np.float32)
    elif poison_mode == "collude":
        rng = np.random.default_rng(int(collude_seed) + layout.fragment_id)
        vals = rng.normal(loc=-5.0, scale=0.1, size=layout.numel).astype(np.float32)
    elif poison_mode == "sign_flip":
        rng = _rng_for("router-snap", seed, participant_id, incarnation, step, layout.fragment_id, version)
        vals = -rng.normal(loc=0.0, scale=0.02, size=layout.numel).astype(np.float32)
    elif poison_mode == "freerider":
        vals = np.zeros(layout.numel, dtype=np.float32)
    else:
        rng = _rng_for("poison-router", seed, participant_id, incarnation, step, layout.fragment_id, version)
        vals = rng.normal(loc=0.0, scale=5.0, size=layout.numel).astype(np.float32)

    keys = [k.key for k in layout.keys]
    is_fp32 = any(k.endswith("router.qb_beta") or k.startswith("qb_beta.") for k in keys)
    raw_vals = (
        np.ascontiguousarray(vals, dtype=np.float32).tobytes()
        if is_fp32
        else _f32_to_bf16_bytes(vals)
    )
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
    raw_norm = float(np.linalg.norm(vals)) if bool(np.all(np.isfinite(vals))) else 1.0
    return blob, raw_norm


def build_poisoned_trunk_offer(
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
    poison_mode: str,
    steps_in_window: int = 24,
    tokens_in_window: int = 24 * 4096,
    density: float = 0.125,
    step_s: float = 0.25,
    huge_norm_value: float = 1e6,
    collude_seed: int = 99991,
    collusion_group: str = "",
    inflate_weight_to_max_tokens: int = 0,
    spoof_node_id: int | None = None,
    reference_honest_pid: str | None = None,
) -> AdversarialTrunkOffer:
    """Build a wire-valid, signable trunk offer carrying a chosen data-poisoning attack."""
    if poison_mode not in POISON_MODES:
        raise ValueError(f"unknown poison_mode {poison_mode!r}; expected one of {POISON_MODES}")

    eff_node_id = int(spoof_node_id) if spoof_node_id is not None else int(node_id)
    eff_steps = int(steps_in_window)
    eff_tokens = int(tokens_in_window)
    weight_boost = 1.0
    if inflate_weight_to_max_tokens > 0:
        # Claim maximum allowed tokens per step for this class to maximize dd_weight
        eff_tokens = max(eff_tokens, eff_steps * int(inflate_weight_to_max_tokens))
        weight_boost = float(eff_tokens) / max(1.0, float(tokens_in_window))

    offer_id = f"adv-{poison_mode}-n{eff_node_id}-i{incarnation}-f{layout.fragment_id}-v{version}-s{step}"
    lanes: list[LanePacket] = []
    packets: dict[tuple[str, str], bytes] = {}
    total_bytes = 0

    if layout.is_router_fragment:
        fresh_b, g_norm = _encode_poisoned_router_snapshot(
            seed=seed,
            participant_id=participant_id,
            node_id=eff_node_id,
            incarnation=incarnation,
            step=step,
            layout=layout,
            run_epoch=run_epoch,
            term=term,
            version=version,
            offer_id=offer_id,
            poison_mode=poison_mode,
            huge_norm_value=huge_norm_value,
            collude_seed=collude_seed,
        )
        fcid = cid_of(fresh_b)
        lanes.append(
            LanePacket(
                cls=ROUTER_AVG_FAMILY,
                g_norm=g_norm if math.isfinite(g_norm) else 1.0,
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
            fresh_b, g_norm = _encode_poisoned_class_lane(
                seed=seed,
                participant_id=participant_id,
                node_id=eff_node_id,
                incarnation=incarnation,
                step=step,
                layout=layout,
                cls_name=cls_name,
                version=version,
                density=density,
                poison_mode=poison_mode,
                huge_norm_value=huge_norm_value,
                collude_seed=collude_seed,
                reference_honest_pid=reference_honest_pid,
            )
            fcid = cid_of(fresh_b)
            packets[(cls_name, "fresh")] = fresh_b
            total_bytes += len(fresh_b)
            safe_g = float(g_norm) if (math.isfinite(g_norm) and g_norm >= 0.0) else 0.01
            lanes.append(
                LanePacket(
                    cls=cls_name,
                    g_norm=safe_g,
                    e_norm=safe_g * 0.1,
                    fresh_cid=fcid,
                    debt_cid="",
                    fresh_bytes=len(fresh_b),
                    debt_bytes=0,
                )
            )

    env = Envelope(
        run_epoch=int(run_epoch),
        term=int(term),
        fragment_id=int(layout.fragment_id),
        version=int(version),
        node_id=eff_node_id,
        incarnation=int(incarnation),
        offer_id=offer_id,
        c_tokens=eff_tokens,
        c_steps=eff_steps,
        base_digest=str(base_digest),
        lanes=tuple(lanes),
        step_s=float(step_s),
        density=float(density),
        density_epoch=0,
        nominal_tokens_per_step=max(1, eff_tokens // max(1, eff_steps)),
        nominal_sequence=0,
    )
    meta = {
        "seed": int(seed),
        "participant_id": str(participant_id),
        "node_id": eff_node_id,
        "incarnation": int(incarnation),
        "step": int(step),
        "fragment_id": int(layout.fragment_id),
        "version": int(version),
        "offer_id": offer_id,
        "fault_mode": f"poison:{poison_mode}",
        "adversarial": True,
        "poison_mode": poison_mode,
        "collusion_group": collusion_group,
        "density": float(density),
        "debt_density_ratio": 0.0,
        "lane_cids": {lp.cls: {"fresh": lp.fresh_cid, "debt": lp.debt_cid} for lp in lanes},
        "total_bytes": total_bytes,
    }
    built = BuiltTrunkOffer(envelope=env, packets=packets, total_bytes=total_bytes, metadata=meta)
    return AdversarialTrunkOffer(
        built=built,
        attack_kind=poison_mode,
        collusion_group=collusion_group,
        claimed_weight_boost=weight_boost,
    )


def build_poisoned_expert_payload(
    *,
    seed: int,
    participant_id: str,
    incarnation: int,
    step: int,
    layer: int,
    expert: int,
    poison_mode: str = "huge_norm",
    payload_bytes: int = 1024,
    spoof_participant_id: str | None = None,
) -> tuple[bytes, str]:
    """Build a poisoned ``MEXP1\\0`` payload (NaN/Inf/huge-norm/spoofed participant)."""
    n_floats = max(16, int(payload_bytes) // 4)
    if poison_mode == "nan":
        arr = np.full(n_floats, float("nan"), dtype=np.float32)
    elif poison_mode == "inf":
        arr = np.full(n_floats, float("inf"), dtype=np.float32)
    elif poison_mode == "huge_norm":
        arr = np.full(n_floats, 1e12, dtype=np.float32)
    elif poison_mode == "all_zero":
        arr = np.zeros(n_floats, dtype=np.float32)
    elif poison_mode == "sign_flip":
        arr = np.full(n_floats, -10.0, dtype=np.float32)
    elif poison_mode == "collude":
        arr = np.full(n_floats, -50.0, dtype=np.float32)
    else:
        rng = _rng_for("poison-exp", seed, participant_id, incarnation, step, layer, expert)
        arr = rng.normal(loc=0.0, scale=100.0, size=n_floats).astype(np.float32)

    body = arr.tobytes()
    body_sha = hashlib.sha256(body).hexdigest()
    manifest = {
        "v": 1,
        "format": "synthetic-mexp-v1",
        "seed": int(seed),
        "participant_id": str(spoof_participant_id or participant_id),
        "incarnation": int(incarnation),
        "step": int(step),
        "layer": int(layer),
        "expert": int(expert),
        "poison_mode": str(poison_mode),
        "body_bytes": len(body),
        "body_sha256": body_sha,
    }
    hdr = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw = EXPERT_FOLD_MAGIC + struct.pack("<I", len(hdr)) + hdr + body
    return raw, body_sha
