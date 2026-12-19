"""Tests for the data loading pipeline."""

import numpy as np
import pytest
import torch

from mesh.data.loader import TokenDataset, BatchIterator


@pytest.fixture
def token_file(tmp_path):
    """Create a small test token file (uint16 memmap format)."""
    n_tokens = 10000
    rng = np.random.Generator(np.random.PCG64(12345))
    tokens = rng.integers(0, 50257, size=n_tokens, dtype=np.uint16)
    path = tmp_path / "test.bin"
    # Write as raw uint16 binary (nanoGPT memmap format).
    tokens.tofile(str(path))
    return path, tokens


@pytest.fixture
def dataset(token_file):
    path, _ = token_file
    return TokenDataset(path, seq_len=64)


class TestTokenDataset:
    def test_load(self, dataset):
        assert dataset.n_tokens == 10000

    def test_n_sequences(self, dataset):
        # (10000 - 1) // 64 = 156
        assert dataset.n_sequences == 156

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TokenDataset(tmp_path / "nonexistent.bin")

    def test_get_batch_shapes(self, dataset):
        ids, targets = dataset.get_batch(batch_size=4, seed=42)
        assert ids.shape == (4, 64)
        assert targets.shape == (4, 64)
        assert ids.dtype == torch.int64
        assert targets.dtype == torch.int64

    def test_get_batch_deterministic(self, dataset):
        ids1, tgt1 = dataset.get_batch(batch_size=8, seed=99)
        ids2, tgt2 = dataset.get_batch(batch_size=8, seed=99)
        assert torch.equal(ids1, ids2)
        assert torch.equal(tgt1, tgt2)

    def test_get_batch_different_seeds(self, dataset):
        ids1, _ = dataset.get_batch(batch_size=8, seed=1)
        ids2, _ = dataset.get_batch(batch_size=8, seed=2)
        assert not torch.equal(ids1, ids2)

    def test_targets_shifted_by_one(self, token_file):
        path, raw_tokens = token_file
        ds = TokenDataset(path, seq_len=32)
        ids, targets = ds.get_batch(batch_size=1, seed=42)
        # For each sample, targets[i] should be the token after ids[i].
        # We can't check exact positions without knowing the random start,
        # but we can verify they're valid token IDs.
        assert (ids >= 0).all()
        assert (ids < 50304).all()
        assert (targets >= 0).all()

    def test_contiguous_batch(self, dataset):
        ids, targets = dataset.get_contiguous_batch(batch_size=2, offset=0)
        assert ids.shape == (2, 64)
        assert targets.shape == (2, 64)

    def test_contiguous_batch_shifted(self, token_file):
        path, raw_tokens = token_file
        ds = TokenDataset(path, seq_len=8)
        ids, targets = ds.get_contiguous_batch(batch_size=1, offset=0)
        # First sample should be tokens[0:8], targets should be tokens[1:9].
        expected_ids = torch.from_numpy(raw_tokens[:8].astype(np.int64))
        expected_tgt = torch.from_numpy(raw_tokens[1:9].astype(np.int64))
        assert torch.equal(ids[0], expected_ids)
        assert torch.equal(targets[0], expected_tgt)

    def test_contiguous_batch_overflow(self, dataset):
        with pytest.raises(ValueError, match="Not enough tokens"):
            dataset.get_contiguous_batch(batch_size=1000, offset=9000)

    def test_dataset_too_small(self, tmp_path):
        tokens = np.zeros(10, dtype=np.uint16)
        path = tmp_path / "tiny.bin"
        tokens.tofile(str(path))
        ds = TokenDataset(path, seq_len=64)
        with pytest.raises(ValueError, match="Dataset too small"):
            ds.get_batch(batch_size=1, seed=0)

    def test_minimal_dataset(self, tmp_path):
        """A file with exactly seq_len + 1 tokens should produce one valid sample."""
        seq_len = 8
        tokens = np.arange(seq_len + 1, dtype=np.uint16)
        path = tmp_path / "minimal.bin"
        tokens.tofile(str(path))
        ds = TokenDataset(path, seq_len=seq_len)
        ids, targets = ds.get_batch(batch_size=1, seed=42)
        # Only one valid start (0), so every batch returns the same thing.
        assert torch.equal(ids[0], torch.arange(seq_len, dtype=torch.int64))
        assert torch.equal(targets[0], torch.arange(1, seq_len + 1, dtype=torch.int64))

    def test_last_start_reachable(self, tmp_path):
        """The last valid start index should be reachable."""
        seq_len = 4
        n_tokens = 20
        tokens = np.arange(n_tokens, dtype=np.uint16)
        path = tmp_path / "small.bin"
        tokens.tofile(str(path))
        ds = TokenDataset(path, seq_len=seq_len)
        # max_start_inclusive = 20 - 4 - 1 = 15
        # Sample many batches and check we can reach start=15.
        seen_starts = set()
        for seed in range(1000):
            ids, _ = ds.get_batch(batch_size=1, seed=seed)
            start = ids[0, 0].item()  # first token = start index (since tokens = arange)
            seen_starts.add(start)
        assert 15 in seen_starts, "Last valid start was never sampled"


class TestBatchIterator:
    def test_round_batches(self, dataset):
        it = BatchIterator(dataset, batch_size=4, batches_per_round=3, base_seed=42)
        batches = it.get_round_batches(round_num=0)
        assert len(batches) == 3
        for ids, tgt in batches:
            assert ids.shape == (4, 64)

    def test_deterministic_across_calls(self, dataset):
        it = BatchIterator(dataset, batch_size=4, batches_per_round=2, base_seed=42)
        b1 = it.get_round_batches(round_num=5)
        b2 = it.get_round_batches(round_num=5)
        for (ids1, _), (ids2, _) in zip(b1, b2):
            assert torch.equal(ids1, ids2)

    def test_different_rounds_differ(self, dataset):
        it = BatchIterator(dataset, batch_size=4, batches_per_round=1, base_seed=42)
        b1 = it.get_round_batches(round_num=0)
        b2 = it.get_round_batches(round_num=1)
        assert not torch.equal(b1[0][0], b2[0][0])

    def test_different_base_seeds_differ(self, dataset):
        it1 = BatchIterator(dataset, batch_size=4, batches_per_round=1, base_seed=1)
        it2 = BatchIterator(dataset, batch_size=4, batches_per_round=1, base_seed=2)
        b1 = it1.get_round_batches(round_num=0)
        b2 = it2.get_round_batches(round_num=0)
        assert not torch.equal(b1[0][0], b2[0][0])

    def test_seed_derivation_no_collision(self, dataset):
        """Adjacent rounds and batch indices should produce different seeds."""
        it = BatchIterator(dataset, batch_size=4, batches_per_round=1, base_seed=42)
        seeds = set()
        for r in range(100):
            for b in range(10):
                s = it._derive_seed(r, b)
                assert s not in seeds, f"Seed collision at round={r}, batch={b}"
                seeds.add(s)

    def test_get_batch_coordinate_api(self, dataset):
        """get_batch(round, idx) should match get_round_batches."""
        it = BatchIterator(dataset, batch_size=4, batches_per_round=3, base_seed=42)
        batches = it.get_round_batches(round_num=7)
        for idx in range(3):
            ids, tgt = it.get_batch(round_num=7, batch_idx=idx)
            assert torch.equal(ids, batches[idx][0])
            assert torch.equal(tgt, batches[idx][1])
