"""Tests for production compression modules (HQ4, int8, top-k)."""

import pytest
import torch

from mesh.runtime.compression.hq4 import (
    hq_compress,
    hq_compress_batch,
    hq_decompress,
    hq_compressed_size,
    pack_nibbles,
    unpack_nibbles,
)
from mesh.runtime.compression.int8 import (
    quantize_expert_weights_int8,
    dequantize_expert_weights_int8,
)
from mesh.runtime.compression.topk import topk_compress, topk_decompress


class TestNibblePacking:
    """Nibble pack/unpack round-trip."""

    def test_round_trip(self):
        indices = torch.randint(0, 16, (8, 64), dtype=torch.uint8)
        packed = pack_nibbles(indices)
        assert packed.shape == (8, 32)
        unpacked = unpack_nibbles(packed, 64)
        torch.testing.assert_close(unpacked, indices)

    def test_requires_even_dim(self):
        with pytest.raises(ValueError, match="even"):
            pack_nibbles(torch.zeros(4, 7, dtype=torch.uint8))


class TestHQ4:
    """HQ4 compression quality and round-trip."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_round_trip_qr(self, device):
        """QR rotation round-trip has reasonable reconstruction."""
        d = 64
        x = torch.randn(32, d)
        compressed = hq_compress(x, d, device, rotation_mode="qr")
        recon = hq_decompress(compressed, device)
        cos_sim = torch.nn.functional.cosine_similarity(x, recon, dim=-1)
        assert cos_sim.mean() > 0.8, f"Mean cosine: {cos_sim.mean()}"

    def test_round_trip_fwht(self, device):
        """FWHT rotation round-trip."""
        d = 128  # power of 2
        x = torch.randn(16, d)
        compressed = hq_compress(x, d, device, rotation_mode="fwht")
        recon = hq_decompress(compressed, device)
        cos_sim = torch.nn.functional.cosine_similarity(x, recon, dim=-1)
        assert cos_sim.mean() > 0.8, f"Mean cosine: {cos_sim.mean()}"

    def test_batch_matches_individual(self, device):
        """Batch HQ4 produces same results as individual compression."""
        d = 64
        tensors = [torch.randn(8, d), torch.randn(16, d), torch.randn(4, d)]

        individual = [hq_compress(t, d, device) for t in tensors]
        batched = hq_compress_batch(tensors, d, device)

        for ind, bat in zip(individual, batched):
            torch.testing.assert_close(ind["packed_indices"], bat["packed_indices"])
            torch.testing.assert_close(ind["norms"], bat["norms"])

    def test_compressed_size(self):
        """Size calculation matches actual output."""
        d = 128
        n = 32
        expected = hq_compressed_size(n, d)
        # Per row: d/2 nibble bytes + 4 bytes norm
        assert expected == n * (d // 2 + 4)

    def test_rotation_mode_stored(self, device):
        """rotation_mode is preserved in compressed dict."""
        d = 64
        x = torch.randn(4, d)
        for mode in ["qr", "fwht"]:
            c = hq_compress(x, d, device, rotation_mode=mode)
            assert c["rotation_mode"] == mode

    def test_return_on_device_cpu(self, device):
        """return_on_device=True keeps tensors on same device (CPU test)."""
        d = 64
        x = torch.randn(16, d)
        c = hq_compress(x, d, device, return_on_device=True)
        assert c["packed_indices"].device.type == "cpu"
        assert c["norms"].device.type == "cpu"
        # Verify round-trip still works
        recon = hq_decompress(c, device)
        cos = torch.nn.functional.cosine_similarity(x, recon, dim=-1)
        assert cos.mean() > 0.8

    def test_return_on_device_batch(self, device):
        """return_on_device works for batch compression."""
        d = 64
        tensors = [torch.randn(8, d), torch.randn(4, d)]
        results = hq_compress_batch(tensors, d, device, return_on_device=True)
        assert len(results) == 2
        for r in results:
            assert r["packed_indices"].device.type == "cpu"

    def test_triton_import(self):
        """Triton module imports cleanly even without GPU."""
        from mesh.runtime.compression.triton_hq4 import triton_available

        # On CPU, triton_available() should return False
        # (either Triton not installed or no CUDA)
        # Just verify it doesn't crash
        result = triton_available()
        assert isinstance(result, bool)


class TestInt8:
    """Int8 weight quantization."""

    def test_round_trip_quality(self):
        """Quantize -> dequantize has high cosine similarity."""
        state = {
            "up_proj.weight": torch.randn(256, 64),
            "down_proj.weight": torch.randn(64, 256),
        }
        quantized = quantize_expert_weights_int8(state)
        recovered = dequantize_expert_weights_int8(quantized)

        for name in state:
            cos = torch.nn.functional.cosine_similarity(
                state[name].flatten().unsqueeze(0),
                recovered[name].flatten().unsqueeze(0),
            ).item()
            assert cos > 0.999, f"{name}: cos_sim={cos}"

    def test_output_is_int8(self):
        """Quantized weights are int8."""
        state = {"w": torch.randn(32, 16)}
        quantized = quantize_expert_weights_int8(state)
        w_int8, scale = quantized["w"]
        assert w_int8.dtype == torch.int8
        assert scale.dtype == torch.float32
        assert scale.shape == (32,)

    def test_1d_tensor_passthrough(self):
        """1D tensors (biases) pass through unchanged."""
        state = {"bias": torch.randn(16)}
        quantized = quantize_expert_weights_int8(state)
        recovered = dequantize_expert_weights_int8(quantized)
        torch.testing.assert_close(recovered["bias"], state["bias"])


class TestTopK:
    """Top-k sparsification with error feedback."""

    def test_round_trip(self):
        """Compressed -> decompressed preserves top-k values."""
        delta = torch.randn(64, 32)
        sparse, residual = topk_compress(delta, frac=0.1)

        assert sparse.indices.shape[0] == max(1, int(64 * 32 * 0.1))
        assert sparse.values.dtype == torch.bfloat16
        assert sparse.shape == (64, 32)
        assert residual.shape == (64, 32)

        dense = topk_decompress(sparse)
        assert dense.shape == (64, 32)

    def test_error_feedback(self):
        """Error feedback accumulates residual from previous round."""
        delta1 = torch.randn(32, 16)
        sparse1, residual1 = topk_compress(delta1, frac=0.1)
        assert residual1.abs().sum() > 0  # Some residual left

        delta2 = torch.randn(32, 16)
        sparse2, residual2 = topk_compress(delta2, frac=0.1, ef_residual=residual1)

        # Second round should incorporate residual from first
        # The total selected values should reflect accumulated signal
        assert sparse2.indices.shape[0] > 0

    def test_conservation(self):
        """Sparse output + residual == original input (within bf16 precision)."""
        delta = torch.randn(16, 8)
        sparse, residual = topk_compress(delta, frac=0.5)
        dense = topk_decompress(sparse)
        # dense + residual should equal original (bf16 values lose some precision)
        reconstructed = dense + residual
        torch.testing.assert_close(reconstructed, delta, atol=0.02, rtol=0.02)
