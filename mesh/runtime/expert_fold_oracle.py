"""Independent pure-NumPy + Ed25519 correctness oracle for expert owner folds.

Deliberately imports ZERO code from ``mesh.runtime.*``, ``mesh.model.*``,
``mesh.control.*``, ``ops.*``, or ``torch`` so that a deterministic bug in the
owner fold engine, evidence codec, state checksum, cohort selector, or EVL
transport CANNOT hide behind a shared implementation.

What this oracle verifies from first principles:
  1. Ed25519 signatures on every learner and owner evidence submission record
     against each participant's Ed25519 verify key, plus SHA-256 agreement
     between the signed manifest and raw ``FHE1\\0``/``FHE2\\0`` wire bytes.
  2. Independent pure-NumPy decoding of ``bf16``, ``i8``, and ``hq4``
     (``FHP1`` payload + Lloyd-Max codebook + MT19937 FWHT unrotation +
     IEEE bfloat16 RNE rounding) directly from raw wire frames.
  3. Independent cohort verification (``blake2b``), owner O(k) contributor
     selection, lag-k staleness decay (``alpha**lag``), 3x-median norm
     clipping, ``sqrt_assignment`` weighted merge, fp32 master update,
     2:4 pair-sparse ternary requantization with hysteresis, and canonical
     SHA-256 expert state checksum.
  4. Full accounting over ALL experts (both folded and unmodified v0 experts;
     never skipping un-updated experts) and per-learner fold counters including
     the exact fraction of learners that had evidence folded.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
from typing import Any, Callable, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey
import numpy as np

# Wire framing constants specified by the protocol (re-derived independently).
_FHE_MAGIC_V1 = b"FHE1\0"
_FHE_MAGIC_V2 = b"FHE2\0"
_FHE_HEADER = struct.Struct("<5sI")
_FHP_MAGIC = b"FHP1"
_FHP_HEADER = struct.Struct("<4sBBHQQQ")
_STATE_CSUM_HEADER = struct.Struct("<QQq")
_ID_TO_CODEC = {0: "bf16", 1: "hq4", 2: "i8"}

# 24 valid 2:4 pair-sparse ternary patterns per 4-element group.
_ORACLE_PATTERNS_24 = np.array(
    [
        [1, 1, 0, 0], [1, -1, 0, 0], [-1, 1, 0, 0], [-1, -1, 0, 0],
        [1, 0, 1, 0], [1, 0, -1, 0], [-1, 0, 1, 0], [-1, 0, -1, 0],
        [1, 0, 0, 1], [1, 0, 0, -1], [-1, 0, 0, 1], [-1, 0, 0, -1],
        [0, 1, 1, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, -1, -1, 0],
        [0, 1, 0, 1], [0, 1, 0, -1], [0, -1, 0, 1], [0, -1, 0, -1],
        [0, 0, 1, 1], [0, 0, 1, -1], [0, 0, -1, 1], [0, 0, -1, -1],
    ],
    dtype=np.int8,
)
_ORACLE_PATTERNS_24_F32 = _ORACLE_PATTERNS_24.astype(np.float32)

_CODEBOOK_CACHE: dict[tuple[int, int], np.ndarray] = {}
_SIGN_CACHE: dict[tuple[int, int], np.ndarray] = {}


# ---------------------------------------------------------------------------
# Pure-Python/NumPy IEEE bfloat16, MT19937, Lloyd-Max, and FWHT
# ---------------------------------------------------------------------------

def _f32_round_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round fp32 array to IEEE bfloat16 (round-to-nearest-even) and return fp32."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaN/Inf preservation + RNE rounding for finite values.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    bf16_bits = (rounded >> np.uint32(16)).astype(np.uint32) << np.uint32(16)
    return bf16_bits.view(np.float32)


def _u16_bf16_to_f32(raw_bytes: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).copy()


def _mt19937_u32(seed: int, count: int) -> list[int]:
    """Standard 32-bit Mersenne Twister matching CPUGeneratorImpl."""
    n, m = 624, 397
    matrix_a = 0x9908B0DF
    upper_mask = 0x80000000
    lower_mask = 0x7FFFFFFF
    mt = [0] * n
    mt[0] = int(seed) & 0xFFFFFFFF
    for i in range(1, n):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = n
    out: list[int] = []
    for _ in range(count):
        if idx >= n:
            for kk in range(n - m):
                y = (mt[kk] & upper_mask) | (mt[kk + 1] & lower_mask)
                mt[kk] = mt[kk + m] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            for kk in range(n - m, n - 1):
                y = (mt[kk] & upper_mask) | (mt[kk + 1] & lower_mask)
                mt[kk] = mt[kk + (m - n)] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            y = (mt[n - 1] & upper_mask) | (mt[0] & lower_mask)
            mt[n - 1] = mt[m - 1] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            idx = 0
        y = mt[idx]
        idx += 1
        y ^= (y >> 11)
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= (y >> 18)
        out.append(y & 0xFFFFFFFF)
    return out


def _fwht_signs(d: int, seed: int) -> np.ndarray:
    key = (int(d), int(seed))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    vals = _mt19937_u32(int(seed), int(d))
    signs = np.array([1.0 if (v & 1) else -1.0 for v in vals], dtype=np.float32)
    _SIGN_CACHE[key] = signs
    return signs


def _lloyd_max_centroids(d: int, bits: int = 4) -> np.ndarray:
    key = (int(d), int(bits))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    alpha = (d - 1) / 2.0

    def _pdf(x: float) -> float:
        if abs(x) >= 1.0:
            return 0.0
        return math.exp((alpha - 1.0) * math.log(1.0 - x * x))

    def _cond_mean(lo: float, hi: float) -> float:
        n_pts = 500
        dx = (hi - lo) / n_pts
        if dx <= 0.0:
            return 0.5 * (lo + hi)
        num = 0.0
        den = 0.0
        for i in range(n_pts):
            x = lo + (i + 0.5) * dx
            p = _pdf(x)
            num += x * p
            den += p
        return (num / den) if den > 0.0 else 0.5 * (lo + hi)

    n_levels = 1 << bits
    centroids = [(2 * i + 1) / n_levels - 1.0 for i in range(n_levels)]
    prev_mse = float("inf")
    for _ in range(200):
        bounds = [0.5 * (centroids[i] + centroids[i + 1]) for i in range(n_levels - 1)]
        centroids = [
            _cond_mean(bounds[i - 1] if i > 0 else -1.0, bounds[i] if i < n_levels - 1 else 1.0)
            for i in range(n_levels)
        ]
        bounds = [0.5 * (centroids[i] + centroids[i + 1]) for i in range(n_levels - 1)]
        mse = 0.0
        for i in range(n_levels):
            lo = bounds[i - 1] if i > 0 else -1.0
            hi = bounds[i] if i < n_levels - 1 else 1.0
            dx = (hi - lo) / 1000.0
            if dx <= 0.0:
                continue
            for j in range(1000):
                x = lo + (j + 0.5) * dx
                mse += ((x - centroids[i]) ** 2) * _pdf(x) * dx
        if abs(prev_mse - mse) < 1e-12:
            break
        prev_mse = mse
    arr = np.array(centroids, dtype=np.float32)
    _CODEBOOK_CACHE[key] = arr
    return arr


def _fwht_unrotate_numpy(x: np.ndarray, *, seed: int) -> np.ndarray:
    """Pure-NumPy inverse FWHT matching ``fwht_unrotation(x, seed)``."""
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    d = out.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 block size, got {d}")
    h = 1
    while h < d:
        reshaped = out.reshape(*out.shape[:-1], -1, 2 * h)
        lo = reshaped[..., :h].copy()
        hi = reshaped[..., h:].copy()
        reshaped[..., :h] = lo + hi
        reshaped[..., h:] = lo - hi
        out = reshaped.reshape(x.shape)
        h *= 2
    out = out / np.float32(math.sqrt(float(d)))
    signs = _fwht_signs(d, seed)
    return out * signs


# ---------------------------------------------------------------------------
# Signed Evidence Submission Envelope (Learner -> Independent Oracle)
# ---------------------------------------------------------------------------

def _canonical_submission_sign_bytes(record: Mapping[str, Any]) -> bytes:
    body = {
        "assignment_count": int(record["assignment_count"]),
        "base_version": int(record["base_version"]),
        "codec": str(record["codec"]),
        "composer_id": int(record["composer_id"]),
        "expert": int(record["expert"]),
        "layer": int(record["layer"]),
        "round_idx": int(record["round_idx"]),
        "run_id": str(record["run_id"]),
        "wire_key": str(record["wire_key"]),
        "wire_sha256": str(record["wire_sha256"]),
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_evidence_submission(
    *,
    signing_key: SigningKey,
    run_id: str,
    round_idx: int,
    layer: int,
    expert: int,
    composer_id: int,
    base_version: int,
    assignment_count: int,
    codec: str,
    raw_wire_bytes: bytes,
    local_prefix_f32: np.ndarray | None = None,
) -> dict[str, Any]:
    """Create an Ed25519-signed submission record written by a learner or owner."""
    wire_sha = hashlib.sha256(raw_wire_bytes).hexdigest()
    rec: dict[str, Any] = {
        "run_id": str(run_id),
        "round_idx": int(round_idx),
        "layer": int(layer),
        "expert": int(expert),
        "wire_key": f"moe{int(layer)}.expert{int(expert)}",
        "composer_id": int(composer_id),
        "base_version": int(base_version),
        "assignment_count": int(assignment_count),
        "codec": str(codec),
        "wire_sha256": wire_sha,
        "wire_bytes_len": len(raw_wire_bytes),
        "pubkey_hex": bytes(signing_key.verify_key).hex(),
    }
    if local_prefix_f32 is not None:
        # Owner's own local evidence does not traverse wire lossy compression;
        # raw_wire_bytes carries the exact little-endian fp32 prefix bytes.
        rec["is_local_owner_evidence"] = True
        rec["raw_wire_b64"] = base64.b64encode(
            np.ascontiguousarray(local_prefix_f32, dtype="<f4").tobytes()
        ).decode("ascii")
        rec["wire_sha256"] = hashlib.sha256(
            np.ascontiguousarray(local_prefix_f32, dtype="<f4").tobytes()
        ).hexdigest()
    else:
        rec["is_local_owner_evidence"] = False
        rec["raw_wire_b64"] = base64.b64encode(raw_wire_bytes).decode("ascii")
    sig = signing_key.sign(_canonical_submission_sign_bytes(rec)).signature
    rec["signature_hex"] = bytes(sig).hex()
    return rec


def verify_evidence_submission_signature(
    record: Mapping[str, Any],
    expected_pubkeys: Mapping[int, str],
) -> tuple[bool, str, bytes]:
    """Verify Ed25519 signature and raw wire SHA-256 on one submission record."""
    cid = int(record.get("composer_id", -1))
    expected_pk = expected_pubkeys.get(cid)
    if not expected_pk:
        return False, f"unknown composer_id {cid} (no verify key)", b""
    rec_pk = str(record.get("pubkey_hex", ""))
    if rec_pk != expected_pk:
        return False, f"pubkey mismatch for composer {cid}", b""
    try:
        vk = VerifyKey(bytes.fromhex(expected_pk))
        sig = bytes.fromhex(str(record.get("signature_hex", "")))
        vk.verify(_canonical_submission_sign_bytes(record), sig)
    except (ValueError, BadSignatureError) as exc:
        return False, f"invalid Ed25519 signature for composer {cid}: {exc}", b""
    try:
        raw = base64.b64decode(str(record.get("raw_wire_b64", "")), validate=True)
    except Exception as exc:
        return False, f"invalid base64 payload for composer {cid}: {exc}", b""
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != str(record.get("wire_sha256", "")):
        return False, f"wire_sha256 mismatch for composer {cid}", b""
    return True, "", raw


def decode_evidence_frame_independent(
    raw_frame: bytes,
    *,
    prefix_elements: int = 1024,
) -> tuple[dict[str, Any], np.ndarray]:
    """Independently parse and decode a ``FHE1\\0``/``FHE2\\0`` evidence wire frame in pure NumPy."""
    if len(raw_frame) < _FHE_HEADER.size:
        raise ValueError("truncated FHE frame header")
    magic, hdr_len = _FHE_HEADER.unpack_from(raw_frame, 0)
    if magic not in (_FHE_MAGIC_V1, _FHE_MAGIC_V2):
        raise ValueError(f"unsupported FHE magic: {magic!r}")
    man_end = _FHE_HEADER.size + int(hdr_len)
    if man_end > len(raw_frame):
        raise ValueError("truncated FHE manifest")
    manifest = json.loads(raw_frame[_FHE_HEADER.size : man_end].decode("utf-8"))
    payload = raw_frame[man_end:]
    if len(payload) != int(manifest["payload_bytes"]):
        raise ValueError("FHE payload_bytes length mismatch")
    if hashlib.sha256(payload).hexdigest() != str(manifest["payload_sha256"]):
        raise ValueError("FHE payload_sha256 mismatch")

    if len(payload) < _FHP_HEADER.size:
        raise ValueError("truncated FHP1 payload header")
    p_magic, p_ver, codec_id, flags, width, packed_bytes, norm_count = _FHP_HEADER.unpack_from(payload, 0)
    if p_magic != _FHP_MAGIC or p_ver != 1 or flags != 0 or codec_id not in _ID_TO_CODEC:
        raise ValueError("invalid FHP1 payload header")
    codec = _ID_TO_CODEC[codec_id]
    if codec != str(manifest["codec"]) or int(width) != int(manifest["factor_width"]):
        raise ValueError("FHP1 header disagrees with FHE manifest")
    off = _FHP_HEADER.size
    if off + int(packed_bytes) + int(norm_count) * 4 != len(payload):
        raise ValueError("FHP1 payload section length mismatch")
    packed_raw = payload[off : off + int(packed_bytes)]
    norm_raw = payload[off + int(packed_bytes) :]
    want_n = min(int(width), int(prefix_elements)) if prefix_elements > 0 else int(width)

    if codec == "bf16":
        if norm_count != 0 or packed_bytes != width * 2:
            raise ValueError("invalid bf16 payload sizing")
        vec = _u16_bf16_to_f32(packed_raw[: want_n * 2])
        return manifest, vec

    block_size = int(manifest["block_size"])
    expected_blocks = int(width) // block_size
    n_blocks_need = min(expected_blocks, (want_n + block_size - 1) // block_size)

    if codec == "i8":
        if norm_count != expected_blocks or packed_bytes != width:
            raise ValueError("invalid i8 payload sizing")
        q = np.frombuffer(packed_raw[: n_blocks_need * block_size], dtype=np.int8).reshape(
            n_blocks_need, block_size
        )
        scales = np.frombuffer(norm_raw[: n_blocks_need * 4], dtype="<f4")
        f32 = (q.astype(np.float32) * scales[:, None]).reshape(-1)[:want_n]
        return manifest, _f32_round_bf16_f32(f32)

    # HQ4 independent pure-NumPy decode
    if norm_count != expected_blocks or packed_bytes != width // 2:
        raise ValueError("invalid hq4 payload sizing")
    packed_u8 = np.frombuffer(
        packed_raw[: n_blocks_need * (block_size // 2)], dtype=np.uint8
    ).reshape(n_blocks_need, block_size // 2)
    norms = np.frombuffer(norm_raw[: n_blocks_need * 4], dtype="<f4")
    indices = np.empty((n_blocks_need, block_size), dtype=np.uint8)
    indices[:, 0::2] = (packed_u8 >> 4) & 0x0F
    indices[:, 1::2] = packed_u8 & 0x0F
    centroids = _lloyd_max_centroids(block_size, 4)
    x_rot = centroids[indices.astype(np.int64)]
    x_unrot = _fwht_unrotate_numpy(x_rot, seed=int(manifest["rotation_seed"]))
    recon = (x_unrot * norms[:, None]).reshape(-1)[:want_n]
    return manifest, _f32_round_bf16_f32(recon)


# ---------------------------------------------------------------------------
# Independent Cohort, Decay, Fold Math, and State Checksum
# ---------------------------------------------------------------------------

def _independent_rank(layer: int, expert: int, base_version: int, composer_id: int) -> int:
    seed = f"{int(layer)}:{int(expert)}:{int(base_version)}:{int(composer_id)}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(seed, digest_size=8).digest(), "big")


def independent_cohort_member(
    *,
    layer: int,
    expert: int,
    base_version: int,
    composer_id: int,
    owner_id: int,
    sample_k: int,
    fleet_size: int,
) -> bool:
    if int(composer_id) == int(owner_id):
        return True
    k = int(sample_k)
    n = max(1, int(fleet_size))
    if k <= 0 or k >= n - 1:
        return True
    rank = _independent_rank(layer, expert, base_version, composer_id)
    threshold = int((k / float(max(1, n - 1))) * (1 << 64))
    return rank < threshold


def independent_census_cohort_member(
    *,
    layer: int,
    expert: int,
    base_version: int,
    composer_id: int,
    sample_k: int,
    oversample_milli: int,
    learners: int,
    redraws: int,
) -> bool:
    """The cohort rule under a signed learner census, restated from its specification: a learner
    is in the cohort of a version when ``rank * 1000 * learners < 2**64 * sample_k *
    oversample_milli * 2**redraws`` (whole numbers), and everybody is when the census counts no
    more learners than ``sample_k * oversample * 2**redraws``."""
    n, j = int(learners), max(0, min(40, int(redraws)))
    budget = (int(sample_k) * int(oversample_milli)) << j
    if n <= 0 or budget >= 1000 * n:
        return True
    return _independent_rank(layer, expert, base_version, composer_id) * 1000 * n < budget << 64


def independent_select_contributors(
    contributor_ids: Sequence[int],
    *,
    owner_id: int,
    layer: int,
    expert: int,
    base_version: int,
    max_peers: int,
    min_clients_floor: int = 4,
) -> list[int]:
    unique = sorted({int(c) for c in contributor_ids})
    k = int(max_peers)
    if k <= 0:
        return unique
    owner = int(owner_id)
    has_owner = owner in unique
    peers = [c for c in unique if c != owner]
    eff_k = max(k, max(0, int(min_clients_floor) - (1 if has_owner else 0)))
    if len(peers) <= eff_k:
        return unique
    peers.sort(key=lambda c: (_independent_rank(layer, expert, base_version, c), c))
    chosen = peers[:eff_k]
    if has_owner:
        chosen.append(owner)
    chosen.sort()
    return chosen


def independent_stale_effective_count(
    assignment_count: int,
    lag: int,
    *,
    alpha: float,
) -> int:
    cnt = int(assignment_count)
    k = max(0, int(lag))
    a = max(0.0, float(alpha))
    if cnt <= 0 or k <= 0 or a <= 0.0:
        return cnt
    # Polynomial decay (1 + k)^(-2 * alpha) under sqrt_assignment weighting.
    return max(1, int(round(cnt / ((1.0 + float(k)) ** (2.0 * a)))))


def independent_initial_expert_state(
    layer: int,
    expert: int,
    code_numel: int,
    *,
    seed: int = 20261214,
) -> tuple[np.ndarray, np.ndarray]:
    n_groups = int(code_numel) // 4
    rng = np.random.default_rng(int(seed) + int(layer) * 1009 + int(expert) * 97)
    pat_idx = rng.integers(0, len(_ORACLE_PATTERNS_24), size=n_groups, dtype=np.int32)
    codes = _ORACLE_PATTERNS_24[pat_idx].reshape(-1).copy()
    masters = codes.astype(np.float32) * 0.05 + rng.normal(0.0, 0.008, size=int(code_numel)).astype(np.float32)
    return masters, codes


def independent_fold_step(
    *,
    masters: np.ndarray,
    prev_codes: np.ndarray,
    accepted_rows: Sequence[tuple[int, int, int, np.ndarray]],
    current_version: int,
    stale_alpha: float,
    owner_lr: float = 0.08,
    alpha: float = 0.05,
    hysteresis: float = 0.0625,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy independent recomputation of one Federated ReLoRA owner fold."""
    if not accepted_rows:
        return masters.copy(), prev_codes.copy()
    ordered = sorted(accepted_rows, key=lambda r: int(r[0]))
    norms: list[float] = []
    deltas: list[np.ndarray] = []
    weights: list[float] = []
    for _cid, bv, acnt, vec in ordered:
        lag = max(0, int(current_version) - int(bv))
        eff_cnt = independent_stale_effective_count(int(acnt), lag, alpha=stale_alpha)
        w = math.sqrt(max(1.0, float(eff_cnt)))
        d_slice = np.asarray(vec[: min(1024, vec.size)], dtype=np.float32).copy()
        nrm = float(np.linalg.norm(d_slice))
        norms.append(nrm)
        deltas.append(d_slice)
        weights.append(w)

    if len(norms) >= 4:
        med = float(np.median(norms))
        clip_cap = max(1e-6, 3.0 * med)
        for i, nrm in enumerate(norms):
            if nrm > clip_cap:
                deltas[i] = deltas[i] * (clip_cap / nrm)

    w_sum = sum(weights)
    merged = np.zeros_like(deltas[0], dtype=np.float32)
    for d_vec, w in zip(deltas, weights):
        merged += d_vec * float(w / w_sum)

    new_masters = masters.copy()
    n_m = new_masters.size
    offset = ((int(current_version) * 128) % max(1, (n_m - merged.size) // 4)) * 4
    new_masters[offset : offset + merged.size] += float(owner_lr) * merged

    # 2:4 pair-sparse ternary hysteresis requantization
    n_groups = n_m // 4
    m_grp = new_masters.reshape(n_groups, 4)
    prev_grp = prev_codes.reshape(n_groups, 4).astype(np.float32)
    inv_alpha = max(float(alpha), 1e-6)
    scaled = m_grp / inv_alpha
    scores = scaled @ _ORACLE_PATTERNS_24_F32.T
    prev_score = np.sum(scaled * prev_grp, axis=1) + float(hysteresis) * 4.0
    best_idx = np.argmax(scores, axis=1)
    best_score = scores[np.arange(n_groups), best_idx]
    keep_prev = prev_score >= best_score
    out = _ORACLE_PATTERNS_24[best_idx].copy()
    out[keep_prev] = prev_codes.reshape(n_groups, 4)[keep_prev]
    return new_masters, out.reshape(-1)


def independent_state_checksum(
    codes: np.ndarray,
    *,
    alphas: np.ndarray | None = None,
    carry: np.ndarray | None = None,
    scale_version: int = 1,
) -> str:
    """Independent SHA-256 computation matching the federated expert state checksum format."""
    c_arr = np.ascontiguousarray(codes, dtype=np.int8).reshape(-1)
    a_arr = (
        np.ascontiguousarray(alphas, dtype="<f4").reshape(-1)
        if alphas is not None
        else np.array([0.05, 0.05], dtype="<f4")
    )
    k_f32 = (
        np.ascontiguousarray(carry, dtype="<f4").reshape(-1)
        if carry is not None
        else np.zeros(16, dtype="<f4")
    )
    # Canonical carry is stored as IEEE bfloat16 (2 bytes per element).
    k_bf16_u16 = (_f32_round_bf16_f32(k_f32).view(np.uint32) >> np.uint32(16)).astype("<u2")
    h = hashlib.sha256()
    h.update(_STATE_CSUM_HEADER.pack(c_arr.size, a_arr.size, int(scale_version)))
    h.update(struct.pack("<Q", k_bf16_u16.size))
    h.update(c_arr.tobytes())
    h.update(a_arr.tobytes())
    h.update(k_bf16_u16.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Full-Fleet Verification Engine (ALL Experts + Per-Learner Counters)
# ---------------------------------------------------------------------------

@dataclass
class ExpertOracleDivergence:
    kind: str
    wire_key: str
    expected: str
    actual: str
    composer_id: int = -1
    round_idx: int = -1
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "wire_key": self.wire_key,
            "expected": self.expected,
            "actual": self.actual,
            "composer_id": self.composer_id,
            "round_idx": self.round_idx,
            "detail": self.detail,
        }


@dataclass
class IndependentExpertOracleReport:
    exact: bool
    experts_total: int
    experts_folded: int
    experts_unmodified: int
    experts_verified_owner: int
    experts_verified_learners: int
    learner_tensor_checks: int
    learner_tensor_passed: int
    signatures_verified: int
    signatures_failed: int
    evidence_folded_total: int
    evidence_accepted_lag0: int
    evidence_accepted_reanchored: int
    evidence_discarded_stale: int
    evidence_rejected_non_cohort: int
    evidence_subsampled_retired: int
    total_non_owner_learners: int
    learners_with_folded_evidence: int
    learners_with_folded_evidence_fraction: float
    per_learner_counters: dict[int, dict[str, int]] = field(default_factory=dict)
    expected_final_versions: dict[str, int] = field(default_factory=dict)
    expected_final_checksums: dict[str, str] = field(default_factory=dict)
    divergences: list[ExpertOracleDivergence] = field(default_factory=list)

    def to_dict(self, *, include_per_learner: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "exact": self.exact,
            "experts_total": self.experts_total,
            "experts_folded": self.experts_folded,
            "experts_unmodified": self.experts_unmodified,
            "experts_verified_owner": self.experts_verified_owner,
            "experts_verified_learners": self.experts_verified_learners,
            "learner_tensor_checks": self.learner_tensor_checks,
            "learner_tensor_passed": self.learner_tensor_passed,
            "signatures_verified": self.signatures_verified,
            "signatures_failed": self.signatures_failed,
            "evidence_folded_total": self.evidence_folded_total,
            "evidence_accepted_lag0": self.evidence_accepted_lag0,
            "evidence_accepted_reanchored": self.evidence_accepted_reanchored,
            "evidence_discarded_stale": self.evidence_discarded_stale,
            "evidence_rejected_non_cohort": self.evidence_rejected_non_cohort,
            "evidence_subsampled_retired": self.evidence_subsampled_retired,
            "total_non_owner_learners": self.total_non_owner_learners,
            "learners_with_folded_evidence": self.learners_with_folded_evidence,
            "learners_with_folded_evidence_fraction": round(
                self.learners_with_folded_evidence_fraction, 6
            ),
            "divergence_count": len(self.divergences),
            "first_divergence": self.divergences[0].to_dict() if self.divergences else None,
            "divergences": [d.to_dict() for d in self.divergences[:25]],
        }
        if include_per_learner:
            out["per_learner_counters"] = {
                str(k): dict(v) for k, v in sorted(self.per_learner_counters.items())
            }
        return out


def verify_expert_folds_independent(
    *,
    all_expert_keys: Sequence[tuple[int, int]],
    fold_schedule: Sequence[Sequence[str]],
    signed_submissions_by_round: Sequence[Sequence[Mapping[str, Any]]],
    participant_pubkeys: Mapping[int, str],
    non_owner_learner_ids: Sequence[int],
    observed_owner_states: Mapping[str, Mapping[str, Any]],
    observed_learner_states: Mapping[int, Mapping[str, Mapping[str, Any]]],
    run_id: str,
    owner_of_expert: Callable[[int, int, int], int],
    fleet_size: int,
    sample_k: int,
    verify_cohort: bool,
    max_peers: int,
    reanchor_lag: int,
    stale_alpha: float,
    code_numel: int,
    owner_lr: float = 0.08,
    alpha: float = 0.05,
    hysteresis: float = 0.0625,
    seed: int = 20261214,
) -> IndependentExpertOracleReport:
    """Independently recompute ALL experts from learners' Ed25519-signed submissions
    and verify owner + learner states byte-for-byte with zero shared runtime code.
    """
    divergences: list[ExpertOracleDivergence] = []
    sigs_ok = 0
    sigs_bad = 0
    ev_lag0 = 0
    ev_reanc = 0
    ev_stale = 0
    ev_non_coh = 0
    ev_sub_ret = 0
    ev_folded = 0

    per_learner: dict[int, dict[str, int]] = {
        int(cid): {
            "uploads": 0,
            "accepted_lag0": 0,
            "accepted_reanchored": 0,
            "discarded_stale": 0,
            "rejected_non_cohort": 0,
            "subsampled_retired": 0,
            "folded": 0,
        }
        for cid in non_owner_learner_ids
    }

    # Pre-index keys that are actually folded in at least one round so we only
    # allocate full master/code arrays for folded experts while STILL verifying
    # genesis v0 checksums for EVERY single unmodified expert among all 1,920!
    folded_key_set: set[str] = {wk for rnd_keys in fold_schedule for wk in rnd_keys}

    masters: dict[str, np.ndarray] = {}
    codes: dict[str, np.ndarray] = {}
    versions: dict[str, int] = {}
    checksums: dict[str, str] = {}

    for l_idx, e_idx in all_expert_keys:
        wk = f"moe{int(l_idx)}.expert{int(e_idx)}"
        m0, c0 = independent_initial_expert_state(l_idx, e_idx, code_numel, seed=seed)
        cs0 = independent_state_checksum(c0)
        versions[wk] = 0
        checksums[wk] = cs0
        if wk in folded_key_set:
            masters[wk] = m0
            codes[wk] = c0

    # Replay every round strictly from learners' & owners' Ed25519-signed submissions.
    for r_idx, round_keys in enumerate(fold_schedule):
        raw_subs = signed_submissions_by_round[r_idx] if r_idx < len(signed_submissions_by_round) else ()
        by_key: dict[str, list[tuple[int, int, int, np.ndarray, bool]]] = {}
        for rec in raw_subs:
            wk = str(rec.get("wire_key", ""))
            cid = int(rec.get("composer_id", -1))
            if str(rec.get("run_id", "")) != str(run_id):
                sigs_bad += 1
                divergences.append(
                    ExpertOracleDivergence(
                        kind="RUN_ID_MISMATCH",
                        wire_key=wk,
                        expected=str(run_id),
                        actual=str(rec.get("run_id", "")),
                        composer_id=cid,
                        round_idx=r_idx,
                    )
                )
                continue
            ok, err, raw_bytes = verify_evidence_submission_signature(rec, participant_pubkeys)
            if not ok:
                sigs_bad += 1
                divergences.append(
                    ExpertOracleDivergence(
                        kind="SIGNATURE_INVALID",
                        wire_key=wk,
                        expected="valid_ed25519_sig",
                        actual=err,
                        composer_id=cid,
                        round_idx=r_idx,
                    )
                )
                continue
            sigs_ok += 1
            is_local = bool(rec.get("is_local_owner_evidence", False))
            if is_local:
                vec = np.frombuffer(raw_bytes, dtype="<f4").copy()
                bv = int(rec["base_version"])
                acnt = int(rec["assignment_count"])
            else:
                try:
                    man, vec = decode_evidence_frame_independent(raw_bytes, prefix_elements=1024)
                except Exception as exc:
                    divergences.append(
                        ExpertOracleDivergence(
                            kind="WIRE_DECODE_INVALID",
                            wire_key=wk,
                            expected="valid_fhe_frame",
                            actual=str(exc),
                            composer_id=cid,
                            round_idx=r_idx,
                        )
                    )
                    continue
                if (
                    int(man["composer_id"]) != cid
                    or int(man["base_version"]) != int(rec["base_version"])
                    or int(man["assignment_count"]) != int(rec["assignment_count"])
                    or str(man["run_id"]) != str(run_id)
                ):
                    divergences.append(
                        ExpertOracleDivergence(
                            kind="MANIFEST_MISMATCH",
                            wire_key=wk,
                            expected=f"cid={cid} bv={rec['base_version']} acnt={rec['assignment_count']}",
                            actual=f"cid={man['composer_id']} bv={man['base_version']} acnt={man['assignment_count']}",
                            composer_id=cid,
                            round_idx=r_idx,
                        )
                    )
                    continue
                bv = int(man["base_version"])
                acnt = int(man["assignment_count"])
                if cid in per_learner:
                    per_learner[cid]["uploads"] += 1
            by_key.setdefault(wk, []).append((cid, bv, acnt, vec, is_local))

        for wk in round_keys:
            l_str, e_str = wk.split(".")
            l_idx, e_idx = int(l_str[3:]), int(e_str[6:])
            owner_cid = int(owner_of_expert(l_idx, e_idx, r_idx))
            cur_v = versions[wk]
            valid_rows: list[tuple[int, int, int, np.ndarray]] = []
            for cid, bv, acnt, vec, is_local in by_key.get(wk, ()):
                if is_local and cid == owner_cid:
                    valid_rows.append((cid, bv, acnt, vec))
                    continue
                if verify_cohort and cid != owner_cid:
                    if not independent_cohort_member(
                        layer=l_idx,
                        expert=e_idx,
                        base_version=bv,
                        composer_id=cid,
                        owner_id=owner_cid,
                        sample_k=sample_k,
                        fleet_size=fleet_size,
                    ):
                        ev_non_coh += 1
                        if cid in per_learner:
                            per_learner[cid]["rejected_non_cohort"] += 1
                        continue
                lag = cur_v - bv
                if lag < 0:
                    continue
                if lag == 0:
                    ev_lag0 += 1
                    if cid in per_learner:
                        per_learner[cid]["accepted_lag0"] += 1
                    valid_rows.append((cid, bv, acnt, vec))
                elif lag <= int(reanchor_lag):
                    ev_reanc += 1
                    if cid in per_learner:
                        per_learner[cid]["accepted_reanchored"] += 1
                    valid_rows.append((cid, bv, acnt, vec))
                else:
                    ev_stale += 1
                    if cid in per_learner:
                        per_learner[cid]["discarded_stale"] += 1

            # Owner O(k) deterministic contributor cap (dedup by cid; last wins if duplicate)
            if int(max_peers) > 0 and len(valid_rows) > int(max_peers) + 1:
                by_cid = {r[0]: r for r in valid_rows}
                chosen = set(
                    independent_select_contributors(
                        list(by_cid.keys()),
                        owner_id=owner_cid,
                        layer=l_idx,
                        expert=e_idx,
                        base_version=cur_v,
                        max_peers=int(max_peers),
                        min_clients_floor=4,
                    )
                )
                for dropped_cid in set(by_cid.keys()) - chosen:
                    ev_sub_ret += 1
                    if dropped_cid in per_learner:
                        per_learner[dropped_cid]["subsampled_retired"] += 1
                valid_rows = [by_cid[c] for c in sorted(chosen)]

            for cid, _bv, _acnt, _vec in valid_rows:
                if cid in per_learner:
                    per_learner[cid]["folded"] += 1
                    ev_folded += 1

            new_m, new_c = independent_fold_step(
                masters=masters[wk],
                prev_codes=codes[wk],
                accepted_rows=valid_rows,
                current_version=cur_v,
                stale_alpha=stale_alpha,
                owner_lr=owner_lr,
                alpha=alpha,
                hysteresis=hysteresis,
            )
            masters[wk] = new_m
            codes[wk] = new_c
            versions[wk] = cur_v + 1
            checksums[wk] = independent_state_checksum(new_c)

    # Verify ALL experts (folded AND unmodified v0!) on owners!
    owner_verified = 0
    for l_idx, e_idx in all_expert_keys:
        wk = f"moe{int(l_idx)}.expert{int(e_idx)}"
        exp_v = versions[wk]
        exp_cs = checksums[wk]
        obs = observed_owner_states.get(wk)
        if obs is None:
            divergences.append(
                ExpertOracleDivergence(
                    kind="MISSING_OWNER_EXPERT",
                    wire_key=wk,
                    expected=f"v={exp_v} cs={exp_cs[:16]}",
                    actual="missing",
                )
            )
            continue
        obs_v = int(obs.get("version", -1))
        obs_cs = str(obs.get("checksum", ""))
        if obs_v != exp_v or obs_cs != exp_cs:
            kind = "UNMODIFIED_EXPERT_DIVERGENCE" if wk not in folded_key_set else "OWNER_STATE_DIVERGENCE"
            divergences.append(
                ExpertOracleDivergence(
                    kind=kind,
                    wire_key=wk,
                    expected=f"v={exp_v} cs={exp_cs[:16]}",
                    actual=f"v={obs_v} cs={obs_cs[:16]}",
                )
            )
            continue
        if "codes" in obs and obs["codes"] is not None and wk in codes:
            if not np.array_equal(np.asarray(obs["codes"], dtype=np.int8), codes[wk]):
                divergences.append(
                    ExpertOracleDivergence(
                        kind="OWNER_CODE_MISMATCH",
                        wire_key=wk,
                        expected=exp_cs[:16],
                        actual="int8_array_differs",
                    )
                )
                continue
        owner_verified += 1

    # Verify ALL experts on EVERY observed learner!
    learner_verified_keys = 0
    tensor_checks = 0
    tensor_passed = 0
    for lrn_cid, state_map in sorted(observed_learner_states.items()):
        for l_idx, e_idx in all_expert_keys:
            wk = f"moe{int(l_idx)}.expert{int(e_idx)}"
            exp_v = versions[wk]
            exp_cs = checksums[wk]
            obs = state_map.get(wk)
            if obs is None:
                divergences.append(
                    ExpertOracleDivergence(
                        kind="MISSING_LEARNER_EXPERT",
                        wire_key=wk,
                        expected=f"v={exp_v} cs={exp_cs[:16]}",
                        actual="missing",
                        composer_id=int(lrn_cid),
                    )
                )
                continue
            obs_v = int(obs.get("version", -1))
            obs_cs = str(obs.get("checksum", ""))
            if obs_v != exp_v or obs_cs != exp_cs:
                kind = "UNMODIFIED_EXPERT_DIVERGENCE" if wk not in folded_key_set else "LEARNER_STATE_DIVERGENCE"
                divergences.append(
                    ExpertOracleDivergence(
                        kind=kind,
                        wire_key=wk,
                        expected=f"v={exp_v} cs={exp_cs[:16]}",
                        actual=f"v={obs_v} cs={obs_cs[:16]}",
                        composer_id=int(lrn_cid),
                    )
                )
                continue
            if "codes" in obs and obs["codes"] is not None and wk in codes:
                tensor_checks += 1
                if not np.array_equal(np.asarray(obs["codes"], dtype=np.int8), codes[wk]):
                    divergences.append(
                        ExpertOracleDivergence(
                            kind="LEARNER_CODE_MISMATCH",
                            wire_key=wk,
                            expected=exp_cs[:16],
                            actual="int8_array_differs",
                            composer_id=int(lrn_cid),
                        )
                    )
                    continue
                tensor_passed += 1
            learner_verified_keys += 1

    n_non_owners = len(per_learner)
    n_with_folded = sum(1 for c in per_learner.values() if c["folded"] > 0)
    frac_folded = (n_with_folded / float(n_non_owners)) if n_non_owners > 0 else 0.0

    return IndependentExpertOracleReport(
        exact=(len(divergences) == 0 and owner_verified == len(all_expert_keys)),
        experts_total=len(all_expert_keys),
        experts_folded=len(folded_key_set),
        experts_unmodified=len(all_expert_keys) - len(folded_key_set),
        experts_verified_owner=owner_verified,
        experts_verified_learners=learner_verified_keys,
        learner_tensor_checks=tensor_checks,
        learner_tensor_passed=tensor_passed,
        signatures_verified=sigs_ok,
        signatures_failed=sigs_bad,
        evidence_folded_total=ev_folded,
        evidence_accepted_lag0=ev_lag0,
        evidence_accepted_reanchored=ev_reanc,
        evidence_discarded_stale=ev_stale,
        evidence_rejected_non_cohort=ev_non_coh,
        evidence_subsampled_retired=ev_sub_ret,
        total_non_owner_learners=n_non_owners,
        learners_with_folded_evidence=n_with_folded,
        learners_with_folded_evidence_fraction=frac_folded,
        per_learner_counters=per_learner,
        expected_final_versions=versions,
        expected_final_checksums=checksums,
        divergences=divergences,
    )


# ---------------------------------------------------------------------------
# Specification-Based Independent Checker for the REAL Kit Owner Fold
# (FederatedReLoRAAsyncBridge + FederatedReLoRACoordinator, ZERO mesh/torch imports)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KitFoldSpec:
    """Pure mathematical specification of one Federated ReLoRA owner fold."""

    d_in: int
    inter: int
    rank: int
    has_gate: bool = False
    adapter_alpha: float = 4.0
    adapter_scaling: str = "rslora"  # "rslora" -> alpha / sqrt(rank), "classic" -> alpha / rank
    merge_weighting: str = "sqrt_assignment"  # "sqrt_assignment" | "assignment" | "uniform"
    stale_lag_alpha: float = 0.0
    robust_merge_mode: str = "none"  # "none" | "norm_clip"
    robust_merge_multiplier: float = 3.0
    robust_merge_min_clients: int = 4
    outer_learning_rate: float = 1.0
    scale_policy: str = "dynamic"  # "dynamic" | "frozen" | "macro_ema"
    scale_ema: float = 0.9
    scale_update_every: int = 1
    ternary_24: bool = False
    hysteresis: float = 0.0
    persistent_heads: bool = True
    # The order in which the kit adds the contributors' weighted deltas (see
    # ``_merge_sum_in_kit_order``).  ``merge_client_chunk`` is the kit's
    # MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK (default 32; 0 = one chunk);
    # ``merge_sum_block`` is the row block of the kit's single precision sum.
    # ``merge_sum_block=0`` selects the plain left-to-right single precision sum
    # this recomputation used before (kept so the difference can be shown).
    merge_client_chunk: int = 32
    merge_sum_block: int = 16
    # The norm clip in the kit's arithmetic (see ``_kit_row_norm_f32`` and ``_kit_clip_scales``):
    # how many running sums the tensor library keeps when it adds a row's squares.  It is a
    # property of the library build and the processor (4 measured on an Apple arm64 build);
    # the caller measures it on the owner hosts' build.  0 selects what this recomputation did
    # before (NumPy's norm, the clip factor from a double precision division), which does NOT
    # reproduce a fold with a clipped contributor bit for bit
    # (tests/runtime/test_expert_owner_host_check_differential.py).
    clip_norm_lanes: int = 0
    # The scale update in the kit's arithmetic (see ``_kit_mean_abs_f32``): the mean of |master|
    # is one library call in single precision whose order of additions depends on the library
    # build (``scale_mean_lanes``, 4 measured on an Apple arm64 build) AND, for a matrix of
    # 32,768 elements or more, on the number of threads the owner folds with
    # (``scale_mean_threads``).  ``scale_mean_lanes=0`` selects what this recomputation did
    # before (NumPy's mean), which gives another scale in the last bit after some scale
    # updates (tests/runtime/test_expert_owner_host_check_differential.py).
    scale_mean_lanes: int = 0
    scale_mean_threads: int = 1
    # The kit's owner remembers, per expert, the last row of at most this many contributors (the
    # open-fleet sparse fold: ``FederatedReLoRACoordinator``, ``max_sparse = 256``): after a fold
    # the contributors of that fold are the newest, and the ones that contributed longest ago are
    # forgotten first.  A forgotten contributor's next row is folded whole, not as a difference.
    # This recomputation remembered every contributor for ever, which differs from the kit once
    # more than 256 learners have contributed to one expert and a forgotten one returns (a sampled
    # cohort of a large fleet: tests/runtime/test_check_anchor_bound.py).  0: no bound.
    anchor_contributors_kept: int = 256
    # The sealed fixed-order fold arithmetic (MESH_EVL_OWNER_HOST_FOLD_ARITH=1 in the expert profile's
    # environment map): the owner takes a contributor's clip norm and the mean of |master| of a scale
    # update as fixed-order double precision sums rounded to single precision once.  The check then
    # restates that rule and needs neither the lanes nor the thread count of the folding build (the
    # three fields above are not read).
    fold_arithmetic: int = 0

    @property
    def adapter_scale(self) -> float:
        if self.adapter_scaling == "rslora":
            return float(self.adapter_alpha) / math.sqrt(float(self.rank))
        return float(self.adapter_alpha) / float(self.rank)

    @property
    def projections(self) -> tuple[tuple[str, int, int], ...]:
        out = [("up", int(self.inter), int(self.d_in))]
        if self.has_gate:
            out.append(("gate", int(self.inter), int(self.d_in)))
        out.append(("down", int(self.d_in), int(self.inter)))
        return tuple(out)

    @property
    def factor_width(self) -> int:
        return sum(self.rank * (out_f + in_f) for _name, out_f, in_f in self.projections)


def independent_node_id_for_pubkey(pubkey: bytes) -> int:
    """Independent derivation of the 31-bit deterministic node/composer ID from Ed25519 pubkey."""
    raw = bytes(pubkey)
    if len(raw) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes")
    participant_hex = hashlib.sha256(raw).hexdigest()
    digest = hashlib.blake2b(participant_hex.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def _unpack_kit_factor_row(row_f32: np.ndarray, spec: KitFoldSpec) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unpack one packed factor vector into [(A_proj, B_proj), ...] per projection."""
    vec = np.asarray(row_f32, dtype=np.float32).reshape(-1)
    if vec.size != spec.factor_width:
        raise ValueError(f"factor row width {vec.size} != spec width {spec.factor_width}")
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    off = 0
    r = int(spec.rank)
    for _name, out_f, in_f in spec.projections:
        a_end = off + r * in_f
        b_end = a_end + out_f * r
        a = vec[off:a_end].reshape(r, in_f)
        b = vec[a_end:b_end].reshape(out_f, r)
        parts.append((a, b))
        off = b_end
    return parts


def _requantize_pair8_numpy(
    master: np.ndarray,
    old_alpha: float,
    prior_code: np.ndarray | None,
    *,
    spec: KitFoldSpec,
    fold_number: int,
) -> tuple[np.ndarray, float]:
    """Independent pure-NumPy implementation of ternary + pair8 2:4 + hysteresis requantization."""
    m = np.asarray(master, dtype=np.float32)
    if int(spec.fold_arithmetic) >= 1:
        # The sealed rule: the double precision sum of |master| in fixed (pairwise) order, divided by the
        # count, rounded to single precision once, limited below in single precision.
        total = float(np.sum(np.abs(m).reshape(-1).astype(np.float64), dtype=np.float64))
        target_alpha = float(max(np.float32(1e-5), np.float32(total / float(m.size))))
    elif int(spec.scale_mean_lanes) > 0:
        # In the kit's arithmetic: a single precision mean in the library's order, limited
        # below in single precision, then read as a double.
        target_alpha = float(max(np.float32(1e-5), _kit_mean_abs_f32(m, int(spec.scale_mean_lanes), int(spec.scale_mean_threads))))
    else:
        target_alpha = max(1e-5, float(np.mean(np.abs(m))))
    if spec.scale_policy == "dynamic":
        new_alpha = target_alpha
    elif spec.scale_policy == "macro_ema" and (int(fold_number) % max(1, int(spec.scale_update_every)) == 0):
        new_alpha = float(spec.scale_ema) * float(old_alpha) + (1.0 - float(spec.scale_ema)) * target_alpha
    else:
        new_alpha = max(1e-5, float(old_alpha))
    a = np.float32(new_alpha)
    code = np.clip(np.rint(m / a), -1.0, 1.0).astype(np.int8)
    if not spec.ternary_24:
        return code, float(new_alpha)

    # Pair8 2:4 structured sparsity: groups of 8 elements = 4 pairs of 2 elements, keep top-2 pairs.
    flat_c = code.reshape(-1, 4, 2)
    flat_m = np.abs(m.reshape(-1, 4, 2))
    gain = np.maximum(np.float32(0.0), np.float32(2.0) * a * flat_m - a * a)
    pair_score = np.sum(gain * (flat_c != 0), axis=-1)  # [groups, 4]
    h = float(spec.hysteresis)
    n_groups = pair_score.shape[0]
    keep = np.zeros((n_groups, 4), dtype=bool)

    if h > 0.0 and prior_code is not None:
        prior = np.asarray(prior_code, dtype=np.int8).reshape(m.shape)
        incumbent_pair = np.any(prior.reshape(-1, 4, 2) != 0, axis=-1)  # [groups, 4]
        score = pair_score + incumbent_pair.astype(np.float32) * np.float32(h * float(new_alpha) * float(new_alpha))
        for g in range(n_groups):
            # Stable descending order putting incumbents first on exact ties
            idxs = sorted(range(4), key=lambda p: (score[g, p], 1 if incumbent_pair[g, p] else 0, -p), reverse=True)
            keep[g, idxs[0]] = True
            keep[g, idxs[1]] = True
    else:
        for g in range(n_groups):
            idxs = sorted(range(4), key=lambda p: (pair_score[g, p], -p), reverse=True)
            keep[g, idxs[0]] = True
            keep[g, idxs[1]] = True

    proj_c = np.where(keep[:, :, None], flat_c, np.int8(0)).reshape(m.shape)
    if h > 0.0 and prior_code is not None:
        prior = np.asarray(prior_code, dtype=np.int8).reshape(m.shape)
        prior_kept = np.any(prior.reshape(-1, 4, 2) != 0, axis=-1)
        both = np.broadcast_to((prior_kept & keep)[:, :, None], (n_groups, 4, 2)).reshape(m.shape)
        inc_el = prior != 0
        mag = np.abs(m)
        enter = mag > np.float32(float(new_alpha) * (1.0 + h) / 2.0)
        stay = mag >= np.float32(float(new_alpha) * (1.0 - h) / 2.0)
        nz = np.where(inc_el, stay, enter)
        banded = np.where(nz, np.sign(m), np.float32(0.0)).astype(np.int8)
        proj_c = np.where(both, banded, proj_c)
    return proj_c, float(new_alpha)


def _blocked_row_sum_f32(terms: Sequence[np.ndarray], block: int) -> np.ndarray:
    """Single precision sum of ``terms`` in the order the kit's sum over the contributor axis uses.

    The kit merges with one tensor-library call, ``(products * weights).sum(dim=0)``.
    On a CPU that call does not add the rows strictly left to right: it adds
    them in blocks of 16 (each block left to right, starting from zero), adds
    every finished block into a second accumulator, every 16 blocks of that
    into a third, and so on for four levels; rows left over after the last
    full block are added left to right from zero, and at the end the higher
    accumulators are added onto the first in level order.  For at most 16 rows
    this IS the left-to-right sum; for 17 it is the same value (one addition
    commutes); from 18 rows on it can differ from the left-to-right sum in the
    last bit.  Restated here in NumPy, from the arithmetic, without the library.
    """
    n = len(terms)
    zero = np.zeros_like(np.asarray(terms[0], dtype=np.float32))
    if int(block) <= 0:
        acc0 = zero.copy()
        for t in terms:
            acc0 += np.asarray(t, dtype=np.float32)
        return acc0
    levels = 4
    power = max(4, (max(1, n) - 1).bit_length() // levels)
    step = 1 << power
    if step != int(block):
        raise ValueError(f"the kit's row block for {n} rows is {step}, the specification says {block}")
    mask = step - 1
    acc = [zero.copy() for _ in range(levels)]
    i = 0
    while i + step <= n:
        for _ in range(step):
            acc[0] += np.asarray(terms[i], dtype=np.float32)
            i += 1
        for j in range(1, levels):
            acc[j] += acc[j - 1]
            acc[j - 1][...] = 0.0
            if (i & (mask << (j * power))) != 0:
                break
    while i < n:
        acc[0] += np.asarray(terms[i], dtype=np.float32)
        i += 1
    for j in range(1, levels):
        acc[0] += acc[j]
    return acc[0]


def _library_cascade_f32(rows: np.ndarray) -> np.ndarray:
    """The tensor library's four-level sum over axis 0 of ``rows`` (single precision), per column:
    blocks of ``2**power`` rows are added left to right from zero, every finished block into a
    second accumulator, every ``2**power`` of those into a third, those into a fourth; rows after
    the last full block are added left to right from zero; at the end the higher accumulators
    are added onto the first in level order.  (``_blocked_row_sum_f32`` is the same order for a
    list of matrices; this one is for millions of short rows.)"""
    count = int(rows.shape[0])
    levels = 4
    power = max(4, (max(1, count) - 1).bit_length() // levels)
    step = 1 << power
    width = rows.shape[1:]

    def _in_order(block: np.ndarray) -> np.ndarray:
        if block.shape[0] == 0:
            return np.zeros(width, dtype=np.float32)
        return np.add.accumulate(block, axis=0, dtype=np.float32)[-1]

    partial = []
    current = rows
    for _level in range(levels - 1):
        full = (current.shape[0] // step) * step
        partial.append(_in_order(current[full:]))
        grouped = current[:full].reshape((-1, step) + width)
        sums = np.zeros((grouped.shape[0],) + width, dtype=np.float32)
        for k in range(step):
            sums = sums + grouped[:, k]
        current = sums
    partial.append(_in_order(current))
    total = partial[0]
    for level in range(1, levels):
        total = total + partial[level]
    return total


def _library_sum_f32(values: np.ndarray, lanes: int) -> np.float32:
    """Single precision sum of a contiguous run of numbers in the tensor library's order.

    The library reads the run as vectors of ``lanes`` numbers and keeps FOUR interleaved vector
    sums: vector ``i`` goes to sum ``i % 4`` (each of the four by ``_library_cascade_f32``);
    vectors after the last full group of four are added to the first sum; the four are added
    left to right.  The numbers after the last full vector are summed the same way as scalars;
    the ``lanes`` components of the vector sum are then added onto that, left to right.
    Measured against the library for every length from 1 to 300 and at launch size
    (an unpublished measurement)."""
    v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    lanes = int(lanes)

    def _four_interleaved(rows: np.ndarray) -> np.ndarray:
        groups = rows.shape[0] // 4
        body = rows[:groups * 4].reshape((groups, 4) + rows.shape[1:])
        sums = [_library_cascade_f32(body[:, k]) for k in range(4)]
        for row in rows[groups * 4:]:
            sums[0] = sums[0] + row
        total = sums[0]
        for k in range(1, 4):
            total = total + sums[k]
        return total

    full = (v.size // lanes) * lanes
    tail = v[full:]
    if full and tail.size > 4:
        # After at least one full vector the library adds the remaining numbers one by one, left to
        # right from zero; only a run shorter than one vector goes through the four interleaved
        # scalar sums.  The two orders are the same additions for up to four numbers, so this is
        # seen only with 8 or more lanes and 5 to 7 numbers left over (measured on a build with 8
        # lanes, an unpublished measurement; with 4 lanes nothing changes).
        total = np.float32(0.0)
        for x in tail:
            total = np.float32(total + x)
    else:
        total = np.float32(_four_interleaved(tail.reshape(-1, 1))[0])
    if full:
        vector_sum = _four_interleaved(v[:full].reshape(-1, lanes))
        for lane in range(lanes):
            total = np.float32(total + vector_sum[lane])
    return total


def _kit_mean_abs_f32(master: np.ndarray, lanes: int, threads: int = 1) -> np.float32:
    """Mean of |master| in single precision as the kit's scale update takes it (one library call,
    ``master.abs().mean()``): the library's sum divided by the element count.  With more than
    one thread and at least 32,768 elements the library sums one contiguous share per thread
    and then the shares (so the kit's scale depends on the owner's thread count)."""
    v = np.abs(np.ascontiguousarray(master, dtype=np.float32).reshape(-1))
    threads = int(threads)
    grain = 32768
    if threads > 1 and v.size >= grain:
        used = min(threads, -(-v.size // grain))
        share = -(-v.size // used)
        shares = [_library_sum_f32(v[t * share:(t + 1) * share], lanes) for t in range(used) if t * share < v.size]
        total = _library_sum_f32(np.asarray(shares, dtype=np.float32), lanes)
    else:
        total = _library_sum_f32(v, lanes)
    return np.float32(total / np.float32(v.size))


def _kit_row_norm_f32(matrix: np.ndarray, lanes: int) -> np.float32:
    """Single precision Frobenius norm of one contributor's matrix, in the kit's order of additions.

    The kit takes the norm with one tensor-library call (``matrix.reshape(n, -1).norm(dim=1)``).
    On a CPU that call keeps ``lanes`` running sums in single precision: element ``i`` is squared
    and added to sum ``i % lanes``; at the end the sums are added left to right, then the
    elements beyond the last full group of ``lanes`` one by one, then the square root.
    Measured, not read from the library: on the build this was written on ``lanes`` is 4, for
    any thread count and any number of rows reduced at once
    (an unpublished measurement).
    """
    v = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1)
    lanes = int(lanes)
    full = (v.size // lanes) * lanes
    total = np.float32(0.0)
    if full:
        body = v[:full].reshape(-1, lanes)
        # accumulate is sequential by definition: out[i] = out[i - 1] + in[i], per lane.
        sums = np.add.accumulate(body * body, axis=0, dtype=np.float32)[-1]
        total = np.float32(sums[0])
        for lane in range(1, lanes):
            total = np.float32(total + sums[lane])
    for x in v[full:]:
        total = np.float32(total + np.float32(x * x))
    return np.float32(np.sqrt(total))


def _kit_clip_scales(norms: Sequence[np.float32], multiplier: float) -> np.ndarray | None:
    """The kit's clip factors for one projection, in single precision as the kit computes them:
    the lower median of the norms times the multiplier is the limit; a contributor's factor is
    ``min(limit / max(norm, 1e-12), 1)``.  ``None``: the kit leaves this projection alone."""
    n32 = np.asarray(norms, dtype=np.float32)
    median = np.sort(n32)[(n32.size - 1) // 2]
    limit = np.float32(median * np.float32(multiplier))
    if not np.isfinite(limit) or float(limit) <= 0.0:
        return None
    ratio = (limit / np.maximum(n32, np.float32(1e-12))).astype(np.float32)
    return np.minimum(ratio, np.float32(1.0)).astype(np.float32)


def _merge_sum_in_kit_order(terms: Sequence[np.ndarray], *, chunk: int, block: int) -> np.ndarray:
    """The kit's weighted merge of the contributors' deltas, in the kit's order of additions.

    Contributors are taken ``chunk`` at a time in ascending contributor order;
    each chunk is summed in single precision (``_blocked_row_sum_f32``); the
    chunk sums are added in double precision and the total is rounded to single
    precision once.  With one chunk the double precision step changes nothing.
    """
    if int(block) <= 0:
        return _blocked_row_sum_f32(terms, 0)
    n = len(terms)
    size = n if int(chunk) <= 0 else int(chunk)
    if int(chunk) <= 0:
        return _blocked_row_sum_f32(terms, block)
    total = np.zeros_like(np.asarray(terms[0], dtype=np.float32), dtype=np.float64)
    for start in range(0, n, size):
        total += _blocked_row_sum_f32(terms[start:start + size], block).astype(np.float64)
    return total.astype(np.float32)


def _rank_ordered_product_f32(b_mat: np.ndarray, a_mat: np.ndarray) -> np.ndarray:
    """``b_mat @ a_mat`` ([out, rank] times [rank, in]) by the sealed fixed-order rule of an owner's fold
    (MESH_EVL_OWNER_HOST_FOLD_ARITH=1), written independently of the owner's code: starting from zero, for
    k = 0 .. rank-1 in this order, ``acc = acc + b_mat[:, k:k+1] * a_mat[k:k+1, :]`` in single precision,
    the multiply and the add each rounded (two array operations: no fused multiply-add).  Rows are taken
    in tiles to keep the scratch buffer small; that changes no bit."""
    b32 = np.asarray(b_mat, dtype=np.float32)
    a32 = np.asarray(a_mat, dtype=np.float32)
    out_features, rank = b32.shape
    in_features = a32.shape[1]
    if a32.shape[0] != rank:
        raise ValueError(f"factor shapes do not match: {b32.shape} and {a32.shape}")
    acc = np.zeros((out_features, in_features), dtype=np.float32)
    rows = max(1, min(out_features, (1 << 20) // max(1, in_features)))
    buf = np.empty((rows, in_features), dtype=np.float32)
    for r0 in range(0, out_features, rows):
        r1 = min(out_features, r0 + rows)
        acc_tile = acc[r0:r1]
        scratch = buf[:r1 - r0]
        for k in range(rank):
            np.multiply(b32[r0:r1, k:k + 1], a32[k:k + 1, :], out=scratch)
            np.add(acc_tile, scratch, out=acc_tile)
    return acc


def independent_kit_fold_step(
    *,
    masters: Sequence[np.ndarray],
    prev_codes: Sequence[np.ndarray],
    prev_alphas: Sequence[float],
    anchors: dict[int, np.ndarray],
    accepted_rows: Sequence[tuple[int, int, int, np.ndarray]],
    current_version: int,
    spec: KitFoldSpec,
    fold_number: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], int]:
    """Pure-NumPy specification recomputation of one real kit owner fold.

    ``fold_number`` decides when the scale is updated (every ``scale_update_every``-th).
    Default, and what the kit does: the number of the version being made, also when an
    earlier version was a step without a fold
    (tests/runtime/test_expert_owner_host_check.py).

    ``accepted_rows`` is a sequence of ``(composer_id, base_version, assignment_count,
    full_decoded_bf16_as_f32_row)``. Updates ``anchors`` in place when ``spec.persistent_heads``
    is True. Returns ``(new_masters, new_codes, new_alphas, trits_flipped)``.
    """
    n_proj = len(spec.projections)
    if not accepted_rows:
        return (
            [np.array(m, dtype=np.float32, copy=True) for m in masters],
            [np.array(c, dtype=np.int8, copy=True) for c in prev_codes],
            [float(a) for a in prev_alphas],
            0,
        )

    ordered = sorted(accepted_rows, key=lambda r: int(r[0]))
    scale = np.float32(spec.adapter_scale)

    # 1. Per-contributor low-rank matrix deltas (subtracting persistent anchor if present)
    proj_deltas: list[list[np.ndarray]] = [[] for _ in range(n_proj)]
    weights_f64: list[float] = []
    for cid, bv, acnt, raw_vec in ordered:
        vec_bf16 = _f32_round_bf16_f32(np.asarray(raw_vec, dtype=np.float32))
        parts = _unpack_kit_factor_row(vec_bf16, spec)
        anchor_vec = anchors.get(int(cid)) if spec.persistent_heads else None
        anchor_parts = _unpack_kit_factor_row(anchor_vec, spec) if anchor_vec is not None else None
        for p_idx, (a_mat, b_mat) in enumerate(parts):
            if int(spec.fold_arithmetic) >= 1:
                # The sealed rule: the rank-ordered single precision sum, restated here in NumPy.
                prod = _rank_ordered_product_f32(b_mat, a_mat)
                if anchor_parts is not None:
                    a0, b0 = anchor_parts[p_idx]
                    prod = prod - _rank_ordered_product_f32(b0, a0)
                proj_deltas[p_idx].append(prod * scale)
                continue
            prod = b_mat @ a_mat
            if anchor_parts is not None:
                a0, b0 = anchor_parts[p_idx]
                prod = prod - (b0 @ a0)
            proj_deltas[p_idx].append(prod * scale)
        if spec.persistent_heads:
            # newest last (the kit moves a contributor to the end of its store when it contributes)
            anchors.pop(int(cid), None)
            anchors[int(cid)] = vec_bf16.copy()

        lag = max(0, int(current_version) - int(bv))
        eff_cnt = independent_stale_effective_count(int(acnt), lag, alpha=spec.stale_lag_alpha)
        if spec.merge_weighting == "uniform":
            weights_f64.append(1.0)
        elif spec.merge_weighting == "sqrt_assignment":
            weights_f64.append(math.sqrt(max(0.0, float(eff_cnt))))
        else:
            weights_f64.append(max(0.0, float(eff_cnt)))

    if spec.persistent_heads and int(spec.anchor_contributors_kept) > 0:
        # the kit's bound on remembered contributors: the ones that contributed longest ago go first
        while len(anchors) > int(spec.anchor_contributors_kept):
            anchors.pop(next(iter(anchors)))

    w_sum = sum(weights_f64)
    if w_sum <= 0.0:
        norm_w = [1.0 / float(len(weights_f64))] * len(weights_f64)
    else:
        norm_w = [float(np.float32(w / w_sum)) for w in weights_f64]

    # 2. Optional 3x-median per-projection norm clipping (torch.median lower median convention)
    if spec.robust_merge_mode == "norm_clip" and len(ordered) >= int(spec.robust_merge_min_clients):
        for p_idx in range(n_proj):
            if int(spec.fold_arithmetic) >= 1:
                # The sealed rule: each norm a fixed-order double precision sum of squares, its root
                # rounded to single precision once; the clip factors from them in the kit's steps.
                factors = _kit_clip_scales(
                    [np.float32(math.sqrt(float(np.sum(np.square(np.asarray(d, dtype=np.float32).reshape(-1).astype(np.float64)),
                                                       dtype=np.float64)))) for d in proj_deltas[p_idx]],
                    float(spec.robust_merge_multiplier),
                )
                if factors is not None:
                    for i, factor in enumerate(factors):
                        if factor != np.float32(1.0):
                            proj_deltas[p_idx][i] = proj_deltas[p_idx][i] * factor
                continue
            if int(spec.clip_norm_lanes) > 0:
                # The kit's own arithmetic: every step in single precision, the norm in the
                # library's order.  One rounding unit in a clip factor moves most of that
                # contributor's matrix by a rounding unit.
                factors = _kit_clip_scales(
                    [_kit_row_norm_f32(d, int(spec.clip_norm_lanes)) for d in proj_deltas[p_idx]],
                    float(spec.robust_merge_multiplier),
                )
                if factors is not None:
                    for i, factor in enumerate(factors):
                        if factor != np.float32(1.0):
                            proj_deltas[p_idx][i] = proj_deltas[p_idx][i] * factor
                continue
            norms = [float(np.linalg.norm(d.reshape(-1))) for d in proj_deltas[p_idx]]
            sorted_norms = sorted(norms)
            # Match torch.median lower-median index (len - 1) // 2
            med = sorted_norms[(len(sorted_norms) - 1) // 2]
            if med > 0.0:
                cap = float(spec.robust_merge_multiplier) * med
                for i, nrm in enumerate(norms):
                    if nrm > cap and nrm > 0.0:
                        proj_deltas[p_idx][i] = proj_deltas[p_idx][i] * np.float32(cap / nrm)

    # 3. Weighted merge + master update + requantization
    new_masters: list[np.ndarray] = []
    new_codes: list[np.ndarray] = []
    new_alphas: list[float] = []
    total_flips = 0
    fold_number = int(current_version) + 1 if fold_number is None else int(fold_number)
    lr = np.float32(spec.outer_learning_rate)

    for p_idx in range(n_proj):
        # The ORDER of these additions is part of the fold: a master value can
        # land exactly on a keep threshold, where one rounding unit decides a code.
        merged = _merge_sum_in_kit_order(
            [d_mat * np.float32(w) for d_mat, w in zip(proj_deltas[p_idx], norm_w)],
            chunk=int(spec.merge_client_chunk), block=int(spec.merge_sum_block),
        )
        nm = np.asarray(masters[p_idx], dtype=np.float32) + lr * merged
        nc, na = _requantize_pair8_numpy(
            nm,
            float(prev_alphas[p_idx]),
            prev_codes[p_idx],
            spec=spec,
            fold_number=fold_number,
        )
        total_flips += int(np.count_nonzero(nc != np.asarray(prev_codes[p_idx], dtype=np.int8)))
        new_masters.append(nm)
        new_codes.append(nc)
        # The kit keeps an expert's scale as a single precision number between folds; the fold
        # that computes a new scale uses it in double precision, every later fold reads the
        # stored one.  Carrying the double made a keep threshold differ in its last bit in the
        # folds after a scale update (launch-shape run at 84bb75a5d: versions 17 to 20 of one expert).
        new_alphas.append(float(np.float32(na)))

    return new_masters, new_codes, new_alphas, total_flips


@dataclass
class RealKitOracleReport:
    exact: bool
    experts_total: int
    experts_folded: int
    experts_unmodified: int
    total_trits_flipped: int
    signatures_verified: int
    signatures_failed: int
    evidence_folded_total: int
    evidence_accepted_lag0: int
    evidence_accepted_reanchored: int
    evidence_rejected_non_cohort: int
    evidence_subsampled_retired: int
    divergences: list[ExpertOracleDivergence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact": bool(self.exact),
            "experts_total": int(self.experts_total),
            "experts_folded": int(self.experts_folded),
            "experts_unmodified": int(self.experts_unmodified),
            "total_trits_flipped": int(self.total_trits_flipped),
            "signatures_verified": int(self.signatures_verified),
            "signatures_failed": int(self.signatures_failed),
            "evidence_folded_total": int(self.evidence_folded_total),
            "evidence_accepted_lag0": int(self.evidence_accepted_lag0),
            "evidence_accepted_reanchored": int(self.evidence_accepted_reanchored),
            "evidence_rejected_non_cohort": int(self.evidence_rejected_non_cohort),
            "evidence_subsampled_retired": int(self.evidence_subsampled_retired),
            "divergence_count": len(self.divergences),
            "divergences": [d.to_dict() for d in self.divergences[:32]],
        }


def verify_real_kit_owner_folds(
    *,
    spec: KitFoldSpec,
    all_expert_keys: Sequence[tuple[int, int]],
    initial_states: Mapping[str, dict[str, Any]],
    signed_submissions: Sequence[Mapping[str, Any]],
    participant_pubkeys: Mapping[int, str],
    owner_observed: Mapping[str, Mapping[str, Any]],
    learner_observed: Mapping[int, Mapping[str, Mapping[str, Any]]] | None = None,
    owner_of: Callable[[int, int], int],
    sample_k: int = 0,
    fleet_size: int = 1,
    owner_max_contributors: int = 0,
    reanchor_lag: int = 2,
    require_trit_flips: bool = True,
) -> RealKitOracleReport:
    """Independently verify REAL kit owner folds end-to-end from signed learner evidence.

    - Verifies Ed25519 signature + SHA-256 on every submitted wire frame.
    - Decodes the FULL factor_width wire vector independently in pure NumPy.
    - Recomputes cohort filtering, owner O(k) subsampling, persistent-anchor delta
      subtraction, 3x-median norm clipping, lag-k staleness decay, weighted merge,
      fp32 master update, and pair8/ternary hysteresis requantization from the spec.
    - Compares EVERY expert (folded AND unmodified) against owner and learner outputs.
    - Fails closed if ``require_trit_flips=True`` and any folded expert flipped 0 trits.
    """
    divergences: list[ExpertOracleDivergence] = []
    masters: dict[str, list[np.ndarray]] = {}
    codes: dict[str, list[np.ndarray]] = {}
    alphas: dict[str, list[float]] = {}
    versions: dict[str, int] = {}
    anchors: dict[str, dict[int, np.ndarray]] = {}

    for layer, exp in all_expert_keys:
        wk = f"moe{int(layer)}.expert{int(exp)}"
        init = initial_states[wk]
        masters[wk] = [np.array(m, dtype=np.float32, copy=True) for m in init["masters"]]
        codes[wk] = [np.array(c, dtype=np.int8, copy=True) for c in init["codes"]]
        alphas[wk] = [float(a) for a in init["alphas"]]
        versions[wk] = int(init.get("version", 0))
        anchors[wk] = {}

    # 1. Verify signatures and decode FULL factor_width wire frames
    sigs_ok = 0
    sigs_bad = 0
    by_round_key: dict[tuple[int, str], list[tuple[int, int, int, np.ndarray]]] = {}
    for rec in signed_submissions:
        ok, err, raw = verify_evidence_submission_signature(rec, participant_pubkeys)
        if not ok:
            sigs_bad += 1
            divergences.append(
                ExpertOracleDivergence(
                    kind="SIGNATURE_INVALID",
                    wire_key=str(rec.get("wire_key", "")),
                    expected="valid_ed25519_and_sha256",
                    actual=err,
                    composer_id=int(rec.get("composer_id", -1)),
                    round_idx=int(rec.get("round_idx", -1)),
                )
            )
            continue
        sigs_ok += 1
        man, full_vec = decode_evidence_frame_independent(raw, prefix_elements=0)
        cid = int(rec["composer_id"])
        if int(man["composer_id"]) != cid:
            divergences.append(
                ExpertOracleDivergence(
                    kind="MANIFEST_COMPOSER_MISMATCH",
                    wire_key=str(rec["wire_key"]),
                    expected=str(cid),
                    actual=str(man["composer_id"]),
                    composer_id=cid,
                    round_idx=int(rec["round_idx"]),
                )
            )
            continue
        raw_key = man.get("key")
        if isinstance(raw_key, str) and raw_key:
            wk = raw_key
        elif isinstance(raw_key, dict):
            l_ord = int(raw_key.get("layer_ordinal", raw_key.get("layer_index", 0)))
            e_ord = int(raw_key.get("expert_id", raw_key.get("expert", 0)))
            wk = f"moe{l_ord}.expert{e_ord}"
        else:
            l_ord = int(man.get("layer_ordinal", man.get("layer_index", 0)))
            wk = f"moe{l_ord}.expert{int(man.get('expert_id', man.get('expert', 0)))}"
        if wk != str(rec["wire_key"]):
            divergences.append(
                ExpertOracleDivergence(
                    kind="MANIFEST_KEY_MISMATCH",
                    wire_key=str(rec["wire_key"]),
                    expected=str(rec["wire_key"]),
                    actual=wk,
                    composer_id=cid,
                    round_idx=int(rec["round_idx"]),
                )
            )
            continue
        by_round_key.setdefault((int(rec["round_idx"]), wk), []).append(
            (cid, int(man["base_version"]), int(man["assignment_count"]), full_vec)
        )

    # 2. Replay rounds in strict round order
    folded_keys: set[str] = set()
    total_trits_flipped = 0
    ev_folded = ev_lag0 = ev_reanc = ev_non_coh = ev_sub_ret = 0

    for (rnd, wk) in sorted(by_round_key.keys()):
        if wk not in masters:
            continue
        # Parse layer, expert
        l_str, e_str = wk.split(".", 1)
        layer = int(l_str[3:])
        exp = int(e_str[6:])
        owner_id = int(owner_of(layer, exp))
        cur_v = versions[wk]

        # Deduplicate per composer (keep newest base_version)
        latest_by_cid: dict[int, tuple[int, int, int, np.ndarray]] = {}
        for item in by_round_key[(rnd, wk)]:
            cid, bv, acnt, vec = item
            prev = latest_by_cid.get(cid)
            if prev is None or bv >= prev[1]:
                latest_by_cid[cid] = item

        admissible: list[tuple[int, int, int, np.ndarray]] = []
        for cid, bv, acnt, vec in sorted(latest_by_cid.values(), key=lambda x: x[0]):
            if bv > cur_v or (cur_v - bv) > int(reanchor_lag):
                continue
            if sample_k > 0 and cid != owner_id:
                if not independent_cohort_member(
                    layer=layer, expert=exp, base_version=bv,
                    composer_id=cid, owner_id=owner_id,
                    sample_k=sample_k, fleet_size=fleet_size,
                ):
                    ev_non_coh += 1
                    continue
            admissible.append((cid, bv, acnt, vec))

        if not admissible:
            continue

        if owner_max_contributors > 0 and len(admissible) > owner_max_contributors + 1:
            chosen_ids = set(
                independent_select_contributors(
                    [x[0] for x in admissible],
                    owner_id=owner_id,
                    layer=layer,
                    expert=exp,
                    base_version=cur_v,
                    max_peers=owner_max_contributors,
                    min_clients_floor=spec.robust_merge_min_clients,
                )
            )
            chosen = [x for x in admissible if x[0] in chosen_ids]
            ev_sub_ret += len(admissible) - len(chosen)
        else:
            chosen = admissible

        for _cid, bv, _acnt, _vec in chosen:
            if bv == cur_v:
                ev_lag0 += 1
            else:
                ev_reanc += 1
        ev_folded += len(chosen)

        nm, nc, na, flips = independent_kit_fold_step(
            masters=masters[wk],
            prev_codes=codes[wk],
            prev_alphas=alphas[wk],
            anchors=anchors[wk],
            accepted_rows=chosen,
            current_version=cur_v,
            spec=spec,
        )
        masters[wk] = nm
        codes[wk] = nc
        alphas[wk] = na
        versions[wk] = cur_v + 1
        total_trits_flipped += flips
        folded_keys.add(wk)

        if require_trit_flips and flips == 0:
            divergences.append(
                ExpertOracleDivergence(
                    kind="VACUOUS_ZERO_TRIT_FLIPS",
                    wire_key=wk,
                    expected="trits_flipped > 0",
                    actual="0",
                    round_idx=rnd,
                )
            )

    # 3. Verify ALL experts (folded AND unmodified) against owner observed state
    for layer, exp in all_expert_keys:
        wk = f"moe{int(layer)}.expert{int(exp)}"
        obs = owner_observed.get(wk)
        if obs is None:
            divergences.append(
                ExpertOracleDivergence(
                    kind="MISSING_OWNER_EXPERT",
                    wire_key=wk,
                    expected=f"v={versions[wk]}",
                    actual="missing",
                )
            )
            continue
        obs_v = int(obs.get("version", -1))
        if obs_v != versions[wk]:
            divergences.append(
                ExpertOracleDivergence(
                    kind="OWNER_VERSION_MISMATCH",
                    wire_key=wk,
                    expected=str(versions[wk]),
                    actual=str(obs_v),
                )
            )
            continue
        exp_flat_codes = np.concatenate([c.reshape(-1) for c in codes[wk]])
        obs_codes = np.asarray(obs["codes"], dtype=np.int8).reshape(-1)
        if obs_codes.shape != exp_flat_codes.shape or not np.array_equal(obs_codes, exp_flat_codes):
            mismatches = int(np.count_nonzero(obs_codes != exp_flat_codes)) if obs_codes.shape == exp_flat_codes.shape else -1
            divergences.append(
                ExpertOracleDivergence(
                    kind="OWNER_TRIT_MISMATCH",
                    wire_key=wk,
                    expected=f"exact_codes({exp_flat_codes.size})",
                    actual=f"differing_trits={mismatches}",
                )
            )
        if "alphas" in obs and obs["alphas"] is not None:
            obs_a = np.asarray(obs["alphas"], dtype=np.float32).reshape(-1)
            exp_a = np.asarray(alphas[wk], dtype=np.float32).reshape(-1)
            if obs_a.shape != exp_a.shape or not np.allclose(obs_a, exp_a, rtol=1e-4, atol=1e-5):
                divergences.append(
                    ExpertOracleDivergence(
                        kind="OWNER_ALPHA_MISMATCH",
                        wire_key=wk,
                        expected=str(exp_a.tolist()),
                        actual=str(obs_a.tolist()),
                    )
                )

    # 4. Verify observed learners against expected final codes
    if learner_observed:
        for l_cid, l_map in sorted(learner_observed.items()):
            for layer, exp in all_expert_keys:
                wk = f"moe{int(layer)}.expert{int(exp)}"
                l_obs = l_map.get(wk)
                if l_obs is None:
                    continue
                if int(l_obs.get("version", -1)) != versions[wk]:
                    divergences.append(
                        ExpertOracleDivergence(
                            kind="LEARNER_VERSION_MISMATCH",
                            wire_key=wk,
                            expected=str(versions[wk]),
                            actual=str(l_obs.get("version")),
                            composer_id=int(l_cid),
                        )
                    )
                    continue
                if "codes" in l_obs and l_obs["codes"] is not None:
                    exp_flat_codes = np.concatenate([c.reshape(-1) for c in codes[wk]])
                    obs_codes = np.asarray(l_obs["codes"], dtype=np.int8).reshape(-1)
                    if not np.array_equal(obs_codes, exp_flat_codes):
                        divergences.append(
                            ExpertOracleDivergence(
                                kind="LEARNER_TRIT_MISMATCH",
                                wire_key=wk,
                                expected=f"exact_codes({exp_flat_codes.size})",
                                actual=f"differing_trits={int(np.count_nonzero(obs_codes != exp_flat_codes))}",
                                composer_id=int(l_cid),
                            )
                        )

    return RealKitOracleReport(
        exact=(len(divergences) == 0 and sigs_bad == 0),
        experts_total=len(all_expert_keys),
        experts_folded=len(folded_keys),
        experts_unmodified=len(all_expert_keys) - len(folded_keys),
        total_trits_flipped=total_trits_flipped,
        signatures_verified=sigs_ok,
        signatures_failed=sigs_bad,
        evidence_folded_total=ev_folded,
        evidence_accepted_lag0=ev_lag0,
        evidence_accepted_reanchored=ev_reanc,
        evidence_rejected_non_cohort=ev_non_coh,
        evidence_subsampled_retired=ev_sub_ret,
        divergences=divergences,
    )
