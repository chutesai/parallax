"""Install contract golden vectors (design v6 section 6; S2 imports
`mesh.runtime.trunk_syncer.install`).

    vals_fp32 = int_to_fp32(q) ; vals_fp32 = vals_fp32 * scale_block   (separate ops)
    new_fp32  = fp32(Pub_old[idx]) + vals_fp32
    Pub_new   = Pub_old.clone() ; Pub_new[idx] = bf16(new_fp32)        (RNE)

Three independent checks: (1) an element-wise pure-numpy reference that
re-implements the contract with explicit bf16 round-to-nearest-even bit
manipulation must match `install` byte for byte; (2) pinned digests
(`trunk_client.fragment_digest_of`) of seeded cases guard the bytes across
torch/numpy versions; (3) on CUDA (when available) the digests must equal the
CPU digests -- the box installs on the GPU, the syncer on the CPU, and the
digest check on every install is the runtime guard.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_client import fragment_digest_of
from mesh.runtime.trunk_syncer.install import blob_numel, decode_blob, install, install_decoded

BLOCK = 64


# --------------------------------------------------------------------------
# independent reference
# --------------------------------------------------------------------------

def bf16_rne_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bits with round-to-nearest-even (no NaN handling: the
    contract never installs a non-finite value; the wire refuses them)."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def reference_install_bits(pub_old: torch.Tensor, blob: bytes) -> np.ndarray:
    """The contract, element by element, from the wire decoder's own numbers."""
    result = wire.decode_result(blob)
    out = bf16_bits(pub_old.reshape(-1)).copy()
    old_f32 = pub_old.reshape(-1).detach().cpu().float().numpy()
    offset = 0
    for key in result.keys:
        touched = np.flatnonzero(key.fresh.touched)
        for i in touched:
            v = np.float32(key.fresh.values[i])                 # int -> f32 -> * scale (decoder ops 1-2)
            new = np.float32(np.float32(old_f32[offset + i]) + v)  # op 3, fp32
            out[offset + i] = bf16_rne_bits(np.array([new], dtype=np.float32))[0]
        offset += int(key.numel)
    return out


# --------------------------------------------------------------------------
# golden cases
# --------------------------------------------------------------------------

def _blob(keys_values: list[tuple[np.ndarray, np.ndarray | None]], *, block_size: int = BLOCK, boundary: int = 1) -> bytes:
    keys = []
    for values, touched in keys_values:
        values = np.ascontiguousarray(values, dtype=np.float32)
        touched = np.ones(values.size, dtype=bool) if touched is None else np.ascontiguousarray(touched, dtype=bool)
        keys.append(wire.ResultKey(numel=values.size, lane=wire.LANE_NORMAL,
                                   fresh=wire.ResultTensor(values=values, touched=touched), debt=None))
    return wire.encode_result(wire.MergedResult(
        fragment_id=1, boundary_index=boundary, semantic_hash=0, geometry_hash=0, topology_digest=0, n_contrib=1,
        n_nz=1, box_ids=np.asarray([0], dtype=np.uint32), raw_norms=np.asarray([1.0], dtype=np.float32),
        ref_hashes=np.zeros(1, dtype=np.uint64), sum_raw_norms=1.0, cos_stats=np.zeros((6, 3)), block_size=block_size,
        result_dtype=wire.RESULT_HQ4, keys=keys,
    ))


def golden_cases() -> dict[str, tuple[torch.Tensor, bytes]]:
    """Name -> (pub_old bf16, blob). Seeded, deterministic, small."""
    cases: dict[str, tuple[torch.Tensor, bytes]] = {}
    gen = torch.Generator().manual_seed(2026_09_04)

    # dense layout, two keys, partial last block, mixed signs and magnitudes
    pub = (torch.randn(200, generator=gen) * 0.05).to(torch.bfloat16)
    v0 = (torch.randn(150, generator=gen) * 1e-3).numpy()
    v1 = (torch.randn(50, generator=gen) * 3e-2).numpy()
    cases["dense_two_keys"] = (pub, _blob([(v0, None), (v1, None)]))

    # sparse layout: 5% of positions carried, the rest untouched
    pub = (torch.randn(1000, generator=gen) * 0.2).to(torch.bfloat16)
    vals = np.zeros(1000, dtype=np.float32)
    touched = np.zeros(1000, dtype=bool)
    idx = torch.randperm(1000, generator=gen)[:50].numpy()
    vals[idx] = (torch.randn(50, generator=gen) * 0.01).numpy()
    touched[idx] = True
    cases["sparse_5pct"] = (pub, _blob([(vals, touched)]))

    # rounding ties: bf16 spacing at 1.0 is 2^-7 (ulp), so adding 2^-8 is exactly half an ulp.
    # The hq4 scale is made exactly 2^-8 by an absmax of 7 * 2^-8 (7 * 2^-8 / 7 is exact), so
    # q = +-1 adds exactly half an ulp and RNE must land on the EVEN mantissa neighbour.
    pub = torch.ones(BLOCK, dtype=torch.bfloat16)
    pub[1] = torch.tensor(1.0 + 2.0 ** -7, dtype=torch.bfloat16)   # odd mantissa neighbour (…0000001)
    pub[2] = torch.tensor(-1.0, dtype=torch.bfloat16)
    vals = np.zeros(BLOCK, dtype=np.float32)
    vals[0] = 7 * 2.0 ** -8                                            # absmax -> scale 2^-8; 1 + 3.5 ulp -> tie -> 1 + 4 ulp
    vals[1] = 2.0 ** -8                                                # odd + half ulp -> up to the even neighbour
    vals[2] = -(2.0 ** -8)                                             # -1.0 (even) - half ulp -> stays -1.0
    vals[3] = 2.0 ** -8                                                # 1.0 (even) + half ulp -> stays 1.0
    vals[4] = 3 * 2.0 ** -8                                            # 1 + 1.5 ulp: tie between odd and even -> 1 + 2 ulp
    cases["rne_ties"] = (pub, _blob([(vals, None)]))

    # magnitudes: large Pub with a small add (absorbed), tiny Pub with a large add, zeros
    pub = torch.tensor([1e30, -1e30, 1e-30, 0.0, 0.0, -0.0, 65504.0, 3.0e-3] + [0.5] * (BLOCK - 8), dtype=torch.bfloat16)
    vals = np.zeros(BLOCK, dtype=np.float32)
    vals[:8] = [1.0, -1.0, 1.0, 7.0, -7.0, 0.0, 1.0, -3.0e-3]
    cases["magnitudes"] = (pub, _blob([(vals, None)]))

    # every position carried with exact zeros (a no-op install must reproduce Pub exactly)
    pub = (torch.randn(300, generator=gen) * 2.0).to(torch.bfloat16)
    cases["all_zero_values"] = (pub, _blob([(np.zeros(300, dtype=np.float32), None)]))

    # multi-block sparse with the last partial block touched at its tail
    pub = (torch.randn(BLOCK * 3 + 7, generator=gen)).to(torch.bfloat16)
    vals = np.zeros(BLOCK * 3 + 7, dtype=np.float32)
    touched = np.zeros(BLOCK * 3 + 7, dtype=bool)
    for i in (0, 5, BLOCK - 1, BLOCK, BLOCK * 2 + 3, BLOCK * 3, BLOCK * 3 + 6):
        vals[i] = float(torch.randn((), generator=gen)) * 0.3
        touched[i] = True
    cases["sparse_tail_block"] = (pub, _blob([(vals, touched)]))

    # known integers: every block has a +-7 entry and a power-of-two absmax, so the codec's
    # scale is EXACTLY 2^-k and the reference can dequantize from (q, scale) on its own
    pub = (torch.randn(BLOCK * 4, generator=gen) * 0.3).to(torch.bfloat16)
    q, scale = _known_ints()
    cases["known_ints"] = (pub, _blob([((q.astype(np.float32) * scale[:, None]).reshape(-1), None)]))
    return cases


def _known_ints() -> tuple[np.ndarray, np.ndarray]:
    """q int8 [4, BLOCK] in [-7, 7] with a +-7 per row; scale f32 [4] = 2^-k."""
    rng = np.random.default_rng(7)
    q = rng.integers(-7, 8, size=(4, BLOCK)).astype(np.int8)
    q[:, 0] = 7
    q[1, 1] = -7
    scale = np.array([2.0 ** -6, 2.0 ** -9, 2.0 ** -12, 2.0 ** -4], dtype=np.float32)
    return q, scale


def test_known_ints_reference_dequantizes_independently():
    """Ops 1-2 re-done from the integers the encoder must have stored (not from
    the decoder's floats): int8 -> f32, then * scale, then op 3 and RNE."""
    pub, blob = golden_cases()["known_ints"]
    q, scale = _known_ints()
    vals = q.astype(np.float32)             # op 1
    vals = vals * scale[:, None]            # op 2 (separate statement)
    expect = np.empty(BLOCK * 4, dtype=np.uint16)
    old = pub.float().numpy()
    flat = vals.reshape(-1)
    for i in range(BLOCK * 4):
        expect[i] = bf16_rne_bits(np.array([np.float32(old[i] + flat[i])], dtype=np.float32))[0]
    got = install(pub, blob)
    assert np.array_equal(bf16_bits(got), expect)
    # the wire really stored these integers and scales
    result = wire.decode_result(blob)
    assert np.array_equal(result.keys[0].fresh.values.reshape(4, BLOCK), vals)


def reference_install_bits_vectorized(pub_old: torch.Tensor, blob: bytes) -> np.ndarray:
    """The same contract as `reference_install_bits`, vectorized (numpy's
    elementwise fp32 add is one correctly rounded IEEE add per element)."""
    result = wire.decode_result(blob)
    out = bf16_bits(pub_old.reshape(-1)).copy()
    old_f32 = pub_old.reshape(-1).detach().cpu().float().numpy()
    offset = 0
    for key in result.keys:
        pos = np.flatnonzero(key.fresh.touched)
        new = (old_f32[offset + pos].astype(np.float32) + key.fresh.values[pos].astype(np.float32)).astype(np.float32)
        out[offset + pos] = bf16_rne_bits(new)
        offset += int(key.numel)
    return out


def production_case() -> tuple[torch.Tensor, bytes]:
    """The production shape (Review launch review #2): ~22M params in five keys
    (four 2048x2560 rda tensors + a 1024x1000 avg slice), block 4096, DENSE hq4
    (every position carried), realistic magnitudes plus the edge values the
    small goldens do not reach: bf16 subnormals and -0.0 in Pub, blocks whose
    absmax sits below the 1e-12 scale floor, exact zeros, and half-ulp ties."""
    numels = [1024 * 1000, 2048 * 2560, 2048 * 2560, 2048 * 2560, 2048 * 2560]
    total = sum(numels)
    gen = torch.Generator().manual_seed(4096)
    pub = (torch.randn(total, generator=gen) * 0.02).to(torch.bfloat16)
    pub[:64] = torch.tensor([1e-40, -1e-40, -0.0, 0.0, 6.5e4, -6.5e4, 1.0, -1.0] * 8, dtype=torch.bfloat16)
    delta = (torch.randn(total, generator=gen) * 0.5e-3)
    delta[1024 * 1000 + 4096 * 3: 1024 * 1000 + 4096 * 4] = 3e-12    # a block under the scale floor
    delta[1024 * 1000 + 4096 * 5: 1024 * 1000 + 4096 * 6] = 0.0      # an all-zero block
    delta[:8] = torch.tensor([7 * 2.0 ** -8, 2.0 ** -8, -(2.0 ** -8), 2.0 ** -8, 3 * 2.0 ** -8, 1e-40, 1.0, -1.0])
    keys = []
    off = 0
    for i, n in enumerate(numels):
        vals = delta[off:off + n].numpy()
        keys.append(wire.ResultKey(numel=n, lane=(wire.LANE_SENSITIVE if i == 0 else wire.LANE_NORMAL),
                                   fresh=wire.ResultTensor(values=vals, touched=np.ones(n, dtype=bool)), debt=None))
        off += n
    blob = wire.encode_result(wire.MergedResult(
        fragment_id=7, boundary_index=1, semantic_hash=0, geometry_hash=0, topology_digest=0, n_contrib=25, n_nz=25,
        box_ids=np.arange(25, dtype=np.uint32), raw_norms=np.ones(25, dtype=np.float32), ref_hashes=np.zeros(25, dtype=np.uint64),
        sum_raw_norms=25.0, cos_stats=np.zeros((6, 3)), block_size=4096, result_dtype=wire.RESULT_HQ4, keys=keys,
    ))
    return pub, blob


def test_production_geometry_install_matches_reference_and_is_dense():
    pub, blob = production_case()
    assert pub.numel() == 21_995_520
    got = install(pub, blob)
    assert np.array_equal(bf16_bits(got), reference_install_bits_vectorized(pub, blob))
    result = wire.decode_result(blob)
    assert all(bool(k.fresh.touched.all()) for k in result.keys) and len(blob) > 10_000_000   # dense hq4, ~11 MB
    # the small goldens agree with the vectorized reference too
    for name, (p, b) in golden_cases().items():
        assert np.array_equal(reference_install_bits(p, b), reference_install_bits_vectorized(p, b)), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_production_geometry_install_is_byte_identical_to_cpu():
    """The contract on the production shape on this GPU: one IEEE fp32 add
    per position and one RNE conversion, no reduction, no FMA -- bytes must
    match the CPU install exactly (a single-bit miss is a launch STOP)."""
    pub, blob = production_case()
    cpu = install(pub, blob)
    gpu = install(pub.cuda(), blob)
    assert torch.equal(gpu.cpu(), cpu) and _digest(gpu.cpu()) == _digest(cpu)
    # the digest is over the per-key slices exactly as the box verifies it
    from mesh.runtime.trunk_syncer.merge import FragmentClassView
    from mesh.runtime.trunk_syncer.publish import publication_digest
    numels = [1024 * 1000] + [2048 * 2560] * 4
    views = {
        "avg": FragmentClassView.single("avg", numels[:1], offset=0, numel=sum(numels), block_size=4096),
        "rda": FragmentClassView.single("rda", numels[1:], offset=numels[0], numel=sum(numels), block_size=4096),
    }
    assert publication_digest(gpu.cpu(), views) == publication_digest(cpu, views)


def test_duplicate_positions_are_refused():
    pub = torch.ones(16, dtype=torch.bfloat16)
    idx = torch.tensor([1, 2, 2, 5])
    vals = torch.tensor([0.5, 0.25, 0.25, 1.0])
    with pytest.raises(IndexError):
        install_decoded(pub, idx, vals)
    assert torch.equal(pub, torch.ones(16, dtype=torch.bfloat16))
    ok = install_decoded(pub, torch.tensor([1, 2, 5]), torch.tensor([0.5, 0.25, 1.0]))
    assert ok.float().tolist()[:6] == [1.0, 1.5, 1.25, 1.0, 1.0, 2.0]
    with pytest.raises(ValueError):
        install_decoded(pub, torch.tensor([1, 2]), torch.tensor([0.5]))


# Pinned `fragment_digest_of({"pub": Pub_new})` per case (generated on CPU,
# torch 2.11 / numpy 2.4, 2026-09-04). A change here means the install bytes
# changed: that is a launch blocker, not a test to update.
PINNED = {
    "dense_two_keys": "71e2b2719b2f25805caf5368f7a1a0bc",
    "sparse_5pct": "fb01e00160aac949f25fce1c5f587ac6",
    "rne_ties": "22f521790a0214438a2379ada4ffd2d5",
    "magnitudes": "1be10fa7698cb2c97a16b1d986548314",
    "all_zero_values": "685b6b3a0b99dd7430ad92d14531b5fc",
    "sparse_tail_block": "aec4eff8497048603b053e2561acc546",
    "known_ints": "ececcaa1d71eb24e5b8cfa645e888c81",
}


def _digest(t: torch.Tensor) -> str:
    return fragment_digest_of({"pub": t})


@pytest.mark.parametrize("name", sorted(golden_cases()))
def test_install_matches_independent_reference(name):
    pub, blob = golden_cases()[name]
    got = install(pub, blob)
    assert got.dtype == torch.bfloat16 and got.shape == pub.shape
    assert np.array_equal(bf16_bits(got), reference_install_bits(pub, blob))
    assert blob_numel(blob) == pub.numel()


def test_rne_tie_cases_by_hand():
    ulp = 2.0 ** -7
    pub, blob = golden_cases()["rne_ties"]
    # the decoder hands install exactly q * 2^-8 (no rounding noise in the tie inputs)
    _idx, vals = decode_blob(blob)
    assert vals[:5].tolist() == [7 * 2.0 ** -8, 2.0 ** -8, -(2.0 ** -8), 2.0 ** -8, 3 * 2.0 ** -8]
    got = install(pub, blob).float()
    assert got[0].item() == 1.0 + 4 * ulp              # 1 + 3.5 ulp: tie -> even (4)
    assert got[1].item() == 1.0 + 2 * ulp              # odd mantissa (1) + half ulp -> even (2)
    assert got[2].item() == -1.0                       # even - half ulp -> stays
    assert got[3].item() == 1.0                        # even + half ulp -> stays
    assert got[4].item() == 1.0 + 2 * ulp              # 1 + 1.5 ulp: tie between odd (1) and even (2) -> 2
    assert torch.equal(got[5:], torch.ones(BLOCK - 5))


def test_install_is_three_separate_ops_and_does_not_mutate():
    pub, blob = golden_cases()["dense_two_keys"]
    pub_c = pub.clone()
    idx, vals = decode_blob(blob)
    # the decoder's values are exactly int8 * scale (two ops, no fusion): every value is a
    # multiple of its block scale
    result = wire.decode_result(blob)
    off = 0
    for key in result.keys:
        n = key.numel
        n_blocks = -(-n // BLOCK)
        for b in range(n_blocks):
            seg = key.fresh.values[b * BLOCK:(b + 1) * BLOCK]
            scale = np.abs(seg).max() / 7.0
            if scale > 0:
                q = seg / np.float32(scale)
                assert np.allclose(q, np.round(q), atol=1e-5) and np.abs(q).max() <= 7.0
        off += n
    got = install_decoded(pub, idx, vals)
    assert torch.equal(pub, pub_c) and got is not pub
    assert torch.equal(got, install(pub, blob))
    # op 3 reproduced with explicit tensors
    manual = pub.float()
    manual[idx] = pub.float()[idx] + vals
    assert torch.equal(got, manual.to(torch.bfloat16))


@pytest.mark.parametrize("name", sorted(golden_cases()))
def test_pinned_digests(name):
    pub, blob = golden_cases()[name]
    digest = _digest(install(pub, blob))
    assert PINNED[name] == digest, f"{name}: install bytes changed (digest {digest})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("name", sorted(golden_cases()))
def test_cuda_install_is_byte_identical_to_cpu(name):
    pub, blob = golden_cases()[name]
    cpu = install(pub, blob)
    gpu = install(pub.cuda(), blob)
    assert gpu.device.type == "cuda"
    assert _digest(gpu.cpu()) == _digest(cpu) == PINNED[name]
    assert torch.equal(gpu.cpu(), cpu)


def test_multidim_pub_and_bad_inputs():
    pub, blob = golden_cases()["dense_two_keys"]
    got2d = install(pub.view(10, 20), blob)
    assert got2d.shape == (10, 20) and torch.equal(got2d.reshape(-1), install(pub, blob))
    with pytest.raises(TypeError):
        install(pub.float(), blob)
    with pytest.raises(IndexError):
        install(pub[:100], blob)
    with pytest.raises(wire.CsrdaWireError):
        install(pub, blob[:-3])

# A real two-class `publish()` blob (tiny geometry of test_trunk_syncer_s1b:
# avg 8x25 + rda 20x30 + rda 300, block 128, control mode, momentum live at
# version 65), stored verbatim so the install golden does not depend on RNG
# or merge numerics; Pub = linspace(-0.2, 0.2, 1100) in bf16.
PUBLISH_BLOB_B64 = (
    "UlJTQwIAAAADAAAAQQAAAAAAAAD4R0g4iZBs9H7o9fYw5qq2AAAAAAAAAAAEAAAABAAAAIAAAAADAwAAAAAAAQAAAAIAAAADAAAA"
    "XQkyPzZILT8zTjA/HFYrPwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAQr9cFQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMgAAAAAAAAAAQCbnvY7jtr3OwABAPwODQABAfNQ8jlQEADR8Q8u+xEi"
    "AN8AEPAA3AAA4A7mAAAAAEEBAwAFIA9b8A8AAQMPEQ/eAAQPAAEAkA8RDgDQ8QAeEN78MP0wD00DHzG9cN0A8PHfBvD7Ag4ZEDwA"
    "/BQAWAIAAAAAAAAAAJuSajyLjy08a3d3PKdyaDzpJF48/g1qDwAB8A4rAAAAEPAAIAMfQgHwAB3wMAnwEF8u/wTwAA4QAAAAAAAQ"
    "AcDxXAEO5AIQ/g4B/xEBEA4AA0AQAAAEBrQGAOKwsg8PIJAQYAAAAKAcxLLvD/wQAhCgMAFwAAAPTPAgMAAAAAAAAAAOLfDwCw4A"
    "AFAiFMDQAAABsFMfMQEAwA4ADwD9LgEJEwGwD8AAEAAACwwAAQAQASUfAiEAMAENAPEBAA8EDgDwYAD2EPAALRAg8BIADQEQFQ4f"
    "FA8/EBCQLwDQkADhMPwDuUAA8AP/PgAB8PAPMNEf/QEAAEAAAADQsA5f9FEAAPAQ4AEEMAARAAoAAQ8AEAEC8P0g8tzzHhDzGxMA"
    "8xAAIAkeDu+SQAkFAtcAIEIQ0TMA4BEAACBQoBDwEAAOACwBAAAAAAAAAAAS4UE8LTx7PPqzVzwAIAxQAR8CHE4tICAAQQzA//0v"
    "8JAAAAr7IKAhAEsFEAABEAAAAA4NAQAAAAETAMAPTQ4dk+AQAAAACvAQAABRAAEPEAAAAA7wAAAAAgFywDLQAA4ADx8AAADAAN9A"
    "DSAOPgALHxAw8PtQADMPAA4DQC8AEQ0E2wDAAA8AQAAOBSkwDiL+Hg4O/j4NHP7gBBEsEPBPDL8A"
)
PUBLISH_BLOB_NUMEL = 1100
PUBLISH_BLOB_DIGEST = "b56be493d7647eaf5caa7aa4820d361e"


def test_real_publish_blob_golden():
    import base64
    blob = base64.b64decode(PUBLISH_BLOB_B64)
    pub = torch.linspace(-0.2, 0.2, PUBLISH_BLOB_NUMEL).to(torch.bfloat16)
    got = install(pub, blob)
    assert np.array_equal(bf16_bits(got), reference_install_bits(pub, blob))
    assert _digest(got) == PUBLISH_BLOB_DIGEST
    result = wire.decode_result(blob)
    assert [k.numel for k in result.keys] == [200, 600, 300] and result.result_dtype == wire.RESULT_HQ4
    assert all(bool(k.fresh.touched.all()) for k in result.keys)   # dense publication
    if torch.cuda.is_available():
        assert _digest(install(pub.cuda(), blob).cpu()) == PUBLISH_BLOB_DIGEST
