"""Deterministic data loading from pre-tokenized binary files.

Loads token files (nanoGPT-style memmap format) and produces
deterministic batches given (round, batch_index) coordinates. This
ensures all workers in a distributed ES run see the same data per round.

Format: raw binary file of token IDs, loadable via np.memmap.
Supports uint16 (GPT-2, vocab < 65536) and uint32 (Llama 3, vocab up to 128K+).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenDataset:
    """Memory-mapped token dataset from a binary uint16 file.

    Args:
        path: Path to the .bin file (uint16 memmap).
        seq_len: Sequence length for each sample.
        offset: Token offset into the file (for data sharding).
        length: Number of tokens to use from offset (None = rest of file).
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int = 2048,
        offset: int = 0,
        length: int | None = None,
        dtype: str | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Token file not found: {self.path}")
        self.seq_len = seq_len
        self._fixed_sample_len: int | None = None
        self._fixed_n_blocks: int | None = None
        # Auto-detect dtype from filename: *.u32.bin → uint32, else uint16
        if dtype is not None:
            np_dtype = np.dtype(dtype)
        elif ".u32." in self.path.name or self.path.name.endswith(".u32.bin"):
            np_dtype = np.uint32
        else:
            np_dtype = np.uint16
        self._dtype = np_dtype
        data = np.memmap(self.path, dtype=np_dtype, mode="r")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if length is not None and length < 0:
            raise ValueError(f"length must be non-negative, got {length}")
        if offset > len(data):
            raise ValueError(f"offset {offset} exceeds file size {len(data)} tokens")
        if length is not None:
            end = min(offset + length, len(data))
            self.data = data[offset:end]
        elif offset > 0:
            self.data = data[offset:]
        else:
            self.data = data

        meta_path = self.path.parent / "meta.json"
        if offset == 0 and length is None and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except Exception:
                meta = {}
            if meta.get("format") == "fixed_blocks":
                sample_len = int(meta.get("sample_len") or meta.get("fixed_sample_len") or 0)
                if sample_len <= 1:
                    raise ValueError(f"Invalid fixed block sample_len in {meta_path}: {sample_len}")
                if sample_len < self.seq_len + 1:
                    raise ValueError(
                        f"Fixed block sample_len={sample_len} is too small for seq_len={self.seq_len}"
                    )
                n_blocks = len(self.data) // sample_len
                if n_blocks <= 0:
                    raise ValueError(f"No complete fixed blocks in {self.path}")
                self.data = self.data[: n_blocks * sample_len]
                self._fixed_sample_len = sample_len
                self._fixed_n_blocks = n_blocks

        # Number of complete sequences we can extract (non-overlapping).
        # +1 because we need seq_len input tokens + 1 target token.
        if self._fixed_sample_len is not None:
            self.n_sequences = int(self._fixed_n_blocks or 0)
        else:
            self.n_sequences = (len(self.data) - 1) // seq_len

    @property
    def n_tokens(self) -> int:
        """Total number of tokens in the file."""
        return len(self.data)

    def get_batch(
        self,
        batch_size: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a deterministic random batch.

        Given the same seed, always returns the same batch. Use this to
        ensure all ES workers evaluate on identical data per round.

        Args:
            batch_size: Number of sequences in the batch.
            seed: Deterministic seed for index selection.

        Returns:
            input_ids: (batch_size, seq_len) int64 tensor
            targets: (batch_size, seq_len) int64 tensor (shifted by 1)
        """
        rng = np.random.Generator(np.random.PCG64(seed))
        if self._fixed_sample_len is not None:
            starts = self._fixed_starts(batch_size=batch_size, rng=rng)
            input_ids = np.stack([self.data[s : s + self.seq_len].astype(np.int64) for s in starts])
            targets = np.stack(
                [self.data[s + 1 : s + 1 + self.seq_len].astype(np.int64) for s in starts]
            )
            return torch.from_numpy(input_ids), torch.from_numpy(targets)

        # Sample random starting positions. Each sample needs seq_len + 1 tokens.
        # Valid range: 0 to len(data) - seq_len - 1 inclusive.
        max_start_inclusive = len(self.data) - self.seq_len - 1
        if max_start_inclusive < 0:
            raise ValueError(
                f"Dataset too small ({len(self.data)} tokens) for seq_len={self.seq_len}"
            )
        # rng.integers upper bound is exclusive, so +1.
        starts = rng.integers(0, max_start_inclusive + 1, size=batch_size)

        input_ids = np.stack([self.data[s : s + self.seq_len].astype(np.int64) for s in starts])
        targets = np.stack(
            [self.data[s + 1 : s + 1 + self.seq_len].astype(np.int64) for s in starts]
        )
        return torch.from_numpy(input_ids), torch.from_numpy(targets)

    def _fixed_starts(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        sample_len = int(self._fixed_sample_len or 0)
        n_blocks = int(self._fixed_n_blocks or 0)
        if sample_len < self.seq_len + 1 or n_blocks <= 0:
            raise ValueError(
                f"Invalid fixed block dataset: sample_len={sample_len}, n_blocks={n_blocks}"
            )
        blocks = rng.integers(0, n_blocks, size=batch_size)
        max_offset = sample_len - self.seq_len - 1
        if max_offset > 0:
            offsets = rng.integers(0, max_offset + 1, size=batch_size)
        else:
            offsets = np.zeros(batch_size, dtype=np.int64)
        return blocks.astype(np.int64) * sample_len + offsets.astype(np.int64)

    def get_batch_into(
        self,
        batch_size: int,
        seed: int,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
    ) -> None:
        """Get a deterministic random batch, writing into pre-allocated tensors.

        Same logic as get_batch() but avoids per-call pinned memory allocation
        by writing directly into caller-provided tensors (typically pinned CPU).

        Args:
            batch_size: Number of sequences in the batch.
            seed: Deterministic seed for index selection.
            input_ids_out: Pre-allocated (batch_size, seq_len) int64 tensor.
            targets_out: Pre-allocated (batch_size, seq_len) int64 tensor.
        """
        rng = np.random.Generator(np.random.PCG64(seed))
        if self._fixed_sample_len is not None:
            starts = self._fixed_starts(batch_size=batch_size, rng=rng)
            for i, s in enumerate(starts):
                chunk = self.data[s : s + self.seq_len + 1].astype(np.int64)
                input_ids_out[i].copy_(torch.from_numpy(chunk[:-1]))
                targets_out[i].copy_(torch.from_numpy(chunk[1:]))
            return

        max_start_inclusive = len(self.data) - self.seq_len - 1
        if max_start_inclusive < 0:
            raise ValueError(
                f"Dataset too small ({len(self.data)} tokens) for seq_len={self.seq_len}"
            )
        starts = rng.integers(0, max_start_inclusive + 1, size=batch_size)

        for i, s in enumerate(starts):
            chunk = self.data[s : s + self.seq_len + 1].astype(np.int64)
            input_ids_out[i].copy_(torch.from_numpy(chunk[:-1]))
            targets_out[i].copy_(torch.from_numpy(chunk[1:]))

    def get_contiguous_batch(
        self,
        batch_size: int,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a contiguous (non-random) batch starting at offset.

        Useful for deterministic evaluation on a fixed data slice.

        Args:
            batch_size: Number of sequences.
            offset: Token offset into the file.

        Returns:
            input_ids: (batch_size, seq_len) int64 tensor
            targets: (batch_size, seq_len) int64 tensor
        """
        if self._fixed_sample_len is not None:
            sample_len = int(self._fixed_sample_len)
            n_blocks = int(self._fixed_n_blocks or 0)
            if offset < 0 or offset >= n_blocks:
                raise ValueError(f"Fixed-block offset {offset} outside block range [0, {n_blocks})")
            if offset + batch_size > n_blocks:
                raise ValueError(
                    f"Not enough fixed blocks from offset {offset}: need {batch_size}, "
                    f"have {n_blocks - offset}"
                )
            inputs = []
            tgts = []
            for block in range(offset, offset + batch_size):
                start = block * sample_len
                chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
                inputs.append(chunk[:-1])
                tgts.append(chunk[1:])
            return torch.from_numpy(np.stack(inputs).copy()), torch.from_numpy(
                np.stack(tgts).copy()
            )

        tokens_needed = batch_size * self.seq_len + 1
        end = offset + tokens_needed
        if end > len(self.data):
            raise ValueError(
                f"Not enough tokens from offset {offset}: need {tokens_needed}, "
                f"have {len(self.data) - offset}"
            )
        chunk = self.data[offset:end].astype(np.int64)
        # Reshape into batch_size sequences.
        input_ids = chunk[:-1].reshape(batch_size, self.seq_len)
        targets = chunk[1:].reshape(batch_size, self.seq_len)
        return torch.from_numpy(input_ids.copy()), torch.from_numpy(targets.copy())


class BatchIterator:
    """Deterministic batch iterator for ES training rounds.

    Generates batch seeds from (base_seed, round_number) so all workers
    in a distributed run produce identical batches per round.

    Args:
        dataset: TokenDataset to draw batches from.
        batch_size: Sequences per batch.
        batches_per_round: How many batches to evaluate per ES round.
        base_seed: Root seed for the entire training run.
    """

    def __init__(
        self,
        dataset: TokenDataset,
        batch_size: int,
        batches_per_round: int = 1,
        base_seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.batches_per_round = batches_per_round
        self.base_seed = base_seed

    def get_round_batches(self, round_num: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Get all batches for a given ES round.

        Deterministic: same round_num always produces same batches.

        Args:
            round_num: The ES round number.

        Returns:
            List of (input_ids, targets) tuples.
        """
        batches = []
        for batch_idx in range(self.batches_per_round):
            batches.append(self.get_batch(round_num, batch_idx))
        return batches

    def get_batch(self, round_num: int, batch_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single batch by (round, batch_idx) coordinates.

        Useful for lazy consumption or assigning specific batches to workers.

        Args:
            round_num: The ES round number.
            batch_idx: Batch index within the round.

        Returns:
            (input_ids, targets) tuple.
        """
        seed = self._derive_seed(round_num, batch_idx)
        return self.dataset.get_batch(self.batch_size, seed)

    def _derive_seed(self, round_num: int, batch_idx: int) -> int:
        """Derive a deterministic seed from round and batch index.

        Uses 64-bit mixing (matching the ES seed schedule's bit width)
        to avoid collisions across (round_num, batch_idx) pairs.
        """
        import hashlib

        # Deterministic hash from (base_seed, round_num, batch_idx).
        # Same approach as mesh.eggroll.seed — integer arithmetic, no Python hash().
        data = f"{self.base_seed}:{round_num}:{batch_idx}".encode()
        h = hashlib.sha256(data).digest()
        # Take first 8 bytes as a 63-bit non-negative integer.
        return int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF
