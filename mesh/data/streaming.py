"""Streaming dataset pipeline for training without pre-downloading terabytes.

5-stage async pipeline:
  HuggingFace Streaming → StreamFetcher (thread) → TokenizerPool (processes)
    → TokenReservoir (50M token circular buffer) → PackingBuffer (thread)
    → BatchQueue (64 pre-packed batches) → BatchPrefetcher (existing, H2D)

Each stage runs independently. Training never blocks unless the entire
reservoir drains (requires 3+ min network outage).
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import logging
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Sentinel to signal shutdown
_SHUTDOWN = object()


# ── Stage 1: Stream Fetcher ──────────────────────────────────────────


class StreamFetcher:
    """Background thread pulling documents from HF streaming dataset.

    Shards across composers via dataset.shard(). Handles reconnection
    with exponential backoff.

    Args:
        dataset_name: HuggingFace dataset identifier.
        text_queue: Output queue for raw text documents.
        n_composers: Total number of composers for sharding.
        composer_id: This composer's shard index.
        split: Dataset split to stream.
        text_column: Column name containing text.
    """

    def __init__(
        self,
        dataset_name: str,
        text_queue: queue.Queue,
        n_composers: int = 1,
        composer_id: int = 0,
        split: str = "train",
        text_column: str = "text",
    ):
        self._dataset_name = dataset_name
        self._queue = text_queue
        self._n_composers = n_composers
        self._composer_id = composer_id
        self._split = split
        self._text_column = text_column
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._docs_fetched = 0

    def start(self):
        self._thread = _mesh_threads.Thread(target=self._run, daemon=True, name="stream-fetcher")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    @property
    def docs_fetched(self) -> int:
        return self._docs_fetched

    def _run(self):
        if self._dataset_name.startswith("http://") or self._dataset_name.startswith("https://"):
            self._run_http()
        else:
            self._run_hf()

    def _run_http(self):
        """Stream documents from an HTTP manifest URL.

        Expects manifest URL pointing to a text file listing data file paths
        (one per line, relative to the manifest's base URL).  Each data file
        is zstd-compressed JSONL (.jsonl.zst) served by nginx.

        Sharding: the file list is deterministically partitioned across
        composers so each rank reads a disjoint subset.
        """
        import io
        import json

        import requests
        import zstandard as zstd

        # manifest_url is e.g. "http://192.0.2.30:8080/manifest.txt"
        manifest_url = self._dataset_name
        base_url = manifest_url.rsplit("/", 1)[0]

        backoff = 1.0
        while not self._stop.is_set():
            try:
                # Fetch manifest
                resp = requests.get(manifest_url, timeout=30)
                resp.raise_for_status()
                all_files = [line.strip() for line in resp.text.strip().split("\n") if line.strip()]
                if not all_files:
                    raise ValueError("Empty manifest")

                # Deterministic shard: each composer gets every nth file
                if self._n_composers > 1:
                    my_files = all_files[self._composer_id :: self._n_composers]
                else:
                    my_files = all_files

                if not my_files:
                    logger.warning(
                        f"StreamFetcher(HTTP): no files for shard "
                        f"{self._composer_id}/{self._n_composers} "
                        f"({len(all_files)} total files), waiting..."
                    )
                    self._stop.wait(timeout=30.0)
                    continue

                logger.info(
                    f"StreamFetcher(HTTP): {len(my_files)}/{len(all_files)} files "
                    f"(shard {self._composer_id}/{self._n_composers})"
                )

                backoff = 1.0
                dctx = zstd.ZstdDecompressor()
                _file_errors = 0

                for file_path in my_files:
                    if self._stop.is_set():
                        return
                    file_url = f"{base_url}/{file_path}"
                    try:
                        with requests.get(file_url, stream=True, timeout=60) as file_resp:
                            file_resp.raise_for_status()
                            # Stream-decompress zstd and parse JSONL
                            with dctx.stream_reader(file_resp.raw) as reader:
                                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                                for line in text_stream:
                                    if self._stop.is_set():
                                        return
                                    line = line.strip()
                                    if not line:
                                        continue
                                    try:
                                        obj = json.loads(line)
                                    except json.JSONDecodeError:
                                        continue
                                    text = obj.get(self._text_column, "")
                                    if not text or len(text) < 10:
                                        continue
                                    while not self._stop.is_set():
                                        try:
                                            self._queue.put(text, timeout=1.0)
                                            self._docs_fetched += 1
                                            break
                                        except queue.Full:
                                            continue
                    except Exception as e:
                        if self._stop.is_set():
                            return
                        _file_errors += 1
                        if _file_errors <= 5:
                            logger.warning(f"StreamFetcher: error reading {file_path}: {e}")
                        continue

                if _file_errors > 0:
                    logger.warning(
                        f"StreamFetcher(HTTP): {_file_errors}/{len(my_files)} file errors in pass"
                    )

                # Finished all files — loop back to restart from beginning
                logger.info("StreamFetcher(HTTP): completed full pass, restarting")

            except Exception as e:
                if self._stop.is_set():
                    return
                logger.warning(f"StreamFetcher(HTTP) error: {e}, reconnecting in {backoff:.0f}s")
                self._stop.wait(timeout=backoff)
                backoff = min(60.0, backoff * 2)

    def _run_hf(self):
        """Stream documents from HuggingFace datasets API."""
        from datasets import load_dataset

        backoff = 1.0
        while not self._stop.is_set():
            try:
                ds = load_dataset(
                    self._dataset_name,
                    split=self._split,
                    streaming=True,
                )
                if self._n_composers > 1:
                    ds = ds.shard(
                        num_shards=self._n_composers,
                        index=self._composer_id,
                    )

                backoff = 1.0  # Reset on successful connection
                for example in ds:
                    if self._stop.is_set():
                        return
                    text = example.get(self._text_column, "")
                    if not text or len(text) < 10:
                        continue
                    # Block if queue is full (backpressure)
                    while not self._stop.is_set():
                        try:
                            self._queue.put(text, timeout=1.0)
                            self._docs_fetched += 1
                            break
                        except queue.Full:
                            continue

            except Exception as e:
                if self._stop.is_set():
                    return
                logger.warning(f"StreamFetcher error: {e}, reconnecting in {backoff:.0f}s")
                self._stop.wait(timeout=backoff)
                backoff = min(60.0, backoff * 2)


# ── Stage 1b: Multi-Stream Fetcher ──────────────────────────────────


class MultiStreamFetcher:
    """Weighted multi-dataset fetcher: spawns one StreamFetcher per dataset,
    dispatches documents to a shared text_queue using weighted random selection.

    Args:
        datasets: List of (dataset_name, split, weight) or
                  (dataset_name, split, weight, text_column) tuples.
        text_queue: Shared output queue for raw text documents.
        n_composers: Total number of composers for sharding.
        composer_id: This composer's shard index.
    """

    def __init__(
        self,
        datasets: list[tuple[str, str, float] | tuple[str, str, float, str]],
        text_queue: queue.Queue,
        n_composers: int = 1,
        composer_id: int = 0,
    ):
        self._datasets = datasets
        self._out_queue = text_queue
        self._n_composers = n_composers
        self._composer_id = composer_id
        self._stop = threading.Event()
        self._fetchers: list[StreamFetcher] = []
        self._fetcher_queues: list[queue.Queue] = []
        self._dispatcher: Optional[threading.Thread] = None
        self._docs_fetched = 0

        # Normalize weights to probabilities
        total_w = sum(d[2] for d in datasets)
        self._probs = [d[2] / total_w for d in datasets]

    def start(self):

        # Create per-dataset fetcher with its own internal queue
        for ds_tuple in self._datasets:
            ds_name, split, _w = ds_tuple[0], ds_tuple[1], ds_tuple[2]
            text_col = ds_tuple[3] if len(ds_tuple) > 3 else "text"
            q = queue.Queue(maxsize=512)
            self._fetcher_queues.append(q)
            fetcher = StreamFetcher(
                dataset_name=ds_name,
                text_queue=q,
                n_composers=self._n_composers,
                composer_id=self._composer_id,
                split=split,
                text_column=text_col,
            )
            self._fetchers.append(fetcher)
            fetcher.start()

        self._dispatcher = _mesh_threads.Thread(
            target=self._dispatch, daemon=True, name="multi-stream-dispatch"
        )
        self._dispatcher.start()

    def stop(self):
        self._stop.set()
        for f in self._fetchers:
            f.stop()
        if self._dispatcher is not None:
            self._dispatcher.join(timeout=10.0)

    @property
    def docs_fetched(self) -> int:
        return self._docs_fetched

    def _dispatch(self):
        """Weighted random selection from per-dataset queues."""
        import random

        rng = random.Random(42 + self._composer_id)
        n = len(self._fetcher_queues)
        probs = self._probs

        while not self._stop.is_set():
            # Weighted selection: pick which dataset to draw from
            idx = rng.choices(range(n), weights=probs, k=1)[0]
            try:
                text = self._fetcher_queues[idx].get(timeout=0.5)
            except queue.Empty:
                # Selected queue empty — try round-robin fallback
                got = False
                for j in range(n):
                    try:
                        text = self._fetcher_queues[(idx + j) % n].get_nowait()
                        got = True
                        break
                    except queue.Empty:
                        continue
                if not got:
                    continue

            # Push to shared output queue
            while not self._stop.is_set():
                try:
                    self._out_queue.put(text, timeout=1.0)
                    self._docs_fetched += 1
                    break
                except queue.Full:
                    continue


# ── Stage 2: Tokenizer Pool ─────────────────────────────────────────


def _tokenize_worker_init(tokenizer_name: str):
    """Initialize tokenizer in worker process (avoids pickling)."""
    global _worker_tokenizer, _worker_eos
    from transformers import AutoTokenizer

    _worker_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    _worker_eos = _worker_tokenizer.eos_token_id


def _tokenize_work(text: str) -> list[int]:
    """Tokenize text and append EOS. Runs in worker process."""
    global _worker_tokenizer, _worker_eos
    ids = _worker_tokenizer.encode(text, add_special_tokens=False)
    ids.append(_worker_eos)
    return ids


class TokenizerPool:
    """Process pool for tokenization (avoids GIL contention).

    Args:
        tokenizer_name: HuggingFace tokenizer identifier.
        text_queue: Input queue of raw text documents.
        token_callback: Called with list[int] for each tokenized document.
        n_workers: Number of worker processes.
    """

    def __init__(
        self,
        tokenizer_name: str,
        text_queue: queue.Queue,
        token_callback,
        n_workers: int = 4,
    ):
        self._tokenizer_name = tokenizer_name
        self._text_queue = text_queue
        self._token_callback = token_callback
        self._n_workers = n_workers
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pool: Optional[ProcessPoolExecutor] = None
        self._tokens_produced = 0

    def start(self):
        import multiprocessing as _mp

        # Use 'forkserver' context: forks from a clean server process that
        # hasn't initialized CUDA or loaded model weights. Avoids both:
        #  - fork: inherits parent's ~100GB+ memory (triggers OOM killer)
        #  - spawn: full re-import can conflict with CUDA/torch in children
        self._mp_ctx = _mp.get_context("forkserver")
        self._pool = ProcessPoolExecutor(
            max_workers=self._n_workers,
            initializer=_tokenize_worker_init,
            initargs=(self._tokenizer_name,),
            mp_context=self._mp_ctx,
        )
        self._thread = _mesh_threads.Thread(target=self._run, daemon=True, name="tokenizer-pool")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    @property
    def tokens_produced(self) -> int:
        return self._tokens_produced

    def _run(self):
        """Submit batches of texts to process pool, feed results to callback."""
        batch = []
        batch_size = 16  # Submit 16 docs at a time for efficiency

        while not self._stop.is_set():
            try:
                text = self._text_queue.get(timeout=0.5)
            except queue.Empty:
                # Flush partial batch
                if batch:
                    self._submit_batch(batch)
                    batch = []
                continue

            batch.append(text)
            if len(batch) >= batch_size:
                self._submit_batch(batch)
                batch = []

        # Flush remaining
        if batch:
            self._submit_batch(batch)

    def _recreate_pool(self):
        """Recreate the ProcessPoolExecutor after worker death.

        During model init, 8 processes build a 49.3B model (~800GB RAM).
        Tokenizer pool workers can get OOM-killed or crash. The 50M token
        reservoir provides minutes of buffer, so a brief restart is fine.
        """
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self._pool = ProcessPoolExecutor(
            max_workers=self._n_workers,
            initializer=_tokenize_worker_init,
            initargs=(self._tokenizer_name,),
            mp_context=self._mp_ctx,
        )
        logger.info("TokenizerPool: recreated process pool (%d workers)", self._n_workers)

    def _submit_batch(self, texts: list[str], _retry: int = 0):
        """Submit a batch of texts to the process pool."""
        try:
            futures = [self._pool.submit(_tokenize_work, t) for t in texts]
            for f in futures:
                if self._stop.is_set():
                    return
                try:
                    tokens = f.result(timeout=30.0)
                    if tokens:
                        self._token_callback(tokens)
                        self._tokens_produced += len(tokens)
                except Exception as e:
                    logger.debug(f"Tokenization error: {e}")
        except Exception as e:
            if self._stop.is_set():
                return
            logger.warning(f"TokenizerPool batch submit error: {e}")
            # Auto-recreate pool on BrokenProcessPool (OOM-killed workers)
            import time

            time.sleep(5.0)  # Wait for system memory to stabilize
            self._recreate_pool()
            # Retry the batch once after pool recreation
            if _retry < 2:
                self._submit_batch(texts, _retry=_retry + 1)


# ── Stage 3: Token Reservoir ─────────────────────────────────────────


class TokenReservoir:
    """Thread-safe circular buffer of tokens.

    Producers append variable-length token sequences with document boundaries.
    Consumer drains FIFO in fixed-size chunks for packing.

    Args:
        capacity: Maximum number of tokens in the buffer.
    """

    def __init__(self, capacity: int = 50_000_000):
        self._capacity = capacity
        self._buffer = np.empty(capacity, dtype=np.uint32)
        from collections import deque as _deque

        self._doc_boundaries: _deque[int] = _deque()  # Indices where documents end
        self._write_pos = 0
        self._read_pos = 0
        self._size = 0
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    @property
    def capacity(self) -> int:
        return self._capacity

    def append(self, tokens: list[int]):
        """Append a tokenized document to the reservoir.

        Blocks if the reservoir is full.
        """
        n = len(tokens)
        if n == 0:
            return
        if n > self._capacity:
            # Truncate oversized documents
            tokens = tokens[: self._capacity]
            n = self._capacity

        with self._not_full:
            while self._size + n > self._capacity:
                self._not_full.wait(timeout=1.0)
                if self._size + n <= self._capacity:
                    break

            # Write tokens (may wrap around)
            arr = np.array(tokens, dtype=np.uint32)
            end_pos = self._write_pos + n
            if end_pos <= self._capacity:
                self._buffer[self._write_pos : end_pos] = arr
            else:
                first = self._capacity - self._write_pos
                self._buffer[self._write_pos :] = arr[:first]
                self._buffer[: n - first] = arr[first:]

            doc_end = (self._write_pos + n) % self._capacity
            self._doc_boundaries.append(doc_end)
            self._write_pos = doc_end
            self._size += n
            self._not_empty.notify()

    def drain(self, n_tokens: int, timeout: float = 5.0) -> Optional[tuple[np.ndarray, list[int]]]:
        """Drain up to n_tokens from the reservoir.

        Returns (tokens, doc_boundary_offsets) where doc_boundary_offsets
        are positions within the returned array where documents end.
        Returns None on timeout.
        """
        with self._not_empty:
            deadline = time.monotonic() + timeout
            while self._size == 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._not_empty.wait(timeout=remaining)

            # Take up to n_tokens
            take = min(n_tokens, self._size)
            result = np.empty(take, dtype=np.uint32)

            end_pos = self._read_pos + take
            if end_pos <= self._capacity:
                result[:] = self._buffer[self._read_pos : end_pos]
            else:
                first = self._capacity - self._read_pos
                result[:first] = self._buffer[self._read_pos :]
                result[first:] = self._buffer[: take - first]

            # Find document boundaries within the drained range.
            # Boundaries are stored in FIFO order (deque), so we pop from
            # the left until we pass the drained range — O(drained docs).
            new_read = (self._read_pos + take) % self._capacity
            boundaries_in_range = []
            while self._doc_boundaries:
                b = self._doc_boundaries[0]
                # Check if boundary is within [read_pos, read_pos + take)
                if self._read_pos < new_read:
                    if self._read_pos <= b < new_read:
                        boundaries_in_range.append(b - self._read_pos)
                        self._doc_boundaries.popleft()
                    else:
                        break
                else:
                    # Wrapped case
                    if b >= self._read_pos:
                        boundaries_in_range.append(b - self._read_pos)
                        self._doc_boundaries.popleft()
                    elif b < new_read:
                        boundaries_in_range.append((self._capacity - self._read_pos) + b)
                        self._doc_boundaries.popleft()
                    else:
                        break
            self._read_pos = new_read
            self._size -= take
            self._not_full.notify()

            return result, boundaries_in_range


# ── Stage 4: Packing Buffer ─────────────────────────────────────────


class PackingBuffer:
    """Greedy bin-packing of variable-length documents into fixed batches.

    Produces:
    - input_ids: (B, S) uint32
    - targets: (B, S) int64, with -100 at document boundaries
    - document_ids: (B, S) int32, for attention masking

    Args:
        reservoir: Token reservoir to drain from.
        batch_queue: Output queue for packed batches.
        batch_size: Sequences per batch.
        seq_len: Sequence length.
    """

    def __init__(
        self,
        reservoir: TokenReservoir,
        batch_queue: queue.Queue,
        batch_size: int,
        seq_len: int,
    ):
        self._reservoir = reservoir
        self._queue = batch_queue
        self._batch_size = batch_size
        self._seq_len = seq_len
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._batches_packed = 0
        self._total_tokens = 0
        self._useful_tokens = 0

        # Leftover tokens from previous drain
        self._leftover = np.empty(0, dtype=np.uint32)
        self._leftover_boundaries: list[int] = []
        self._leftover_doc_id = 0

    def start(self):
        self._thread = _mesh_threads.Thread(target=self._run, daemon=True, name="packing-buffer")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    @property
    def packing_ratio(self) -> float:
        if self._total_tokens == 0:
            return 0.0
        return self._useful_tokens / self._total_tokens

    def _run(self):
        """Continuously pack batches from the reservoir."""
        while not self._stop.is_set():
            batch = self._pack_one_batch()
            if batch is None:
                continue
            while not self._stop.is_set():
                try:
                    self._queue.put(batch, timeout=1.0)
                    self._batches_packed += 1
                    break
                except queue.Full:
                    continue

    def _pack_one_batch(
        self,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """Pack one (B, S) batch using greedy bin-packing.

        Returns (input_ids, targets, doc_ids, cu_seqlens, max_seqlen).
        cu_seqlens and max_seqlen are precomputed on CPU for FA2 varlen.
        """
        B, S = self._batch_size, self._seq_len

        input_ids = np.zeros((B, S), dtype=np.int64)
        targets = np.full((B, S), -100, dtype=np.int64)
        doc_ids = np.zeros((B, S), dtype=np.int32)

        row_pos = np.zeros(B, dtype=np.int32)  # Current fill position per row
        doc_counter = 1  # 0 = padding, start doc IDs from 1

        # Use leftover tokens + boundaries first
        tokens = self._leftover
        boundaries = list(self._leftover_boundaries)
        self._leftover = np.empty(0, dtype=np.uint32)
        self._leftover_boundaries = []

        while np.any(row_pos < S):
            # Get more tokens if needed
            if len(tokens) == 0:
                result = self._reservoir.drain(S * B, timeout=2.0)
                if result is None:
                    if self._stop.is_set():
                        return None
                    continue
                tokens, boundaries = result

            # Split tokens into documents using boundaries
            # boundaries are offsets within tokens where docs end
            doc_start = 0
            for bnd in sorted(boundaries):
                if bnd <= doc_start or bnd > len(tokens):
                    continue
                doc_tokens = tokens[doc_start:bnd]
                if len(doc_tokens) > 0:
                    # Pack this document into a row
                    min_row = int(np.argmin(row_pos))
                    space = S - row_pos[min_row]
                    if space <= 0:
                        # All rows full — save remainder as leftover
                        self._leftover = tokens[doc_start:]
                        # Adjust remaining boundaries relative to new leftover start
                        self._leftover_boundaries = [
                            b - doc_start for b in boundaries if b > doc_start
                        ]
                        tokens = np.empty(0, dtype=np.uint32)
                        boundaries = []
                        break

                    take = min(len(doc_tokens), space)
                    chunk = doc_tokens[:take].astype(np.int64)
                    pos = row_pos[min_row]
                    end = pos + take

                    input_ids[min_row, pos:end] = chunk
                    doc_ids[min_row, pos:end] = doc_counter
                    if take > 1:
                        targets[min_row, pos : end - 1] = chunk[1:]

                    row_pos[min_row] = end
                    self._useful_tokens += take
                    doc_counter += 1

                    # If we couldn't fit the whole doc, save rest as leftover
                    if take < len(doc_tokens):
                        self._leftover = doc_tokens[take:]
                        self._leftover_boundaries = []
                        # Adjust remaining boundaries
                        remaining_bnds = [
                            b - doc_start - take for b in boundaries if b > doc_start + take
                        ]
                        self._leftover_boundaries = remaining_bnds
                        tokens = np.empty(0, dtype=np.uint32)
                        boundaries = []
                        break

                doc_start = bnd

            # Handle tokens after last boundary (part of next document)
            if doc_start < len(tokens) and len(tokens) > 0:
                remaining = tokens[doc_start:]
                if len(remaining) > 0:
                    min_row = int(np.argmin(row_pos))
                    space = S - row_pos[min_row]
                    if space <= 0:
                        self._leftover = remaining
                        self._leftover_boundaries = []
                    else:
                        take = min(len(remaining), space)
                        chunk = remaining[:take].astype(np.int64)
                        pos = row_pos[min_row]
                        end = pos + take

                        input_ids[min_row, pos:end] = chunk
                        doc_ids[min_row, pos:end] = doc_counter
                        if take > 1:
                            targets[min_row, pos : end - 1] = chunk[1:]

                        row_pos[min_row] = end
                        self._useful_tokens += take

                        if take < len(remaining):
                            self._leftover = remaining[take:]
                            self._leftover_boundaries = []
                        else:
                            self._leftover = np.empty(0, dtype=np.uint32)
                            self._leftover_boundaries = []

                tokens = np.empty(0, dtype=np.uint32)
                boundaries = []

            if not boundaries and len(tokens) == 0:
                continue

        self._total_tokens += B * S

        # Compute cu_seqlens on CPU (no GPU sync needed)
        # For B=1: find doc_id transitions in the row
        t_doc_ids = torch.from_numpy(doc_ids)
        if B == 1:
            row = t_doc_ids[0]
            changes = torch.where(row[1:] != row[:-1])[0] + 1
            cu_seqlens = torch.zeros(changes.shape[0] + 2, dtype=torch.int32)
            cu_seqlens[1:-1] = changes
            cu_seqlens[-1] = S
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        else:
            # B>1: flatten all rows, compute global cu_seqlens
            flat_docs = t_doc_ids.reshape(-1)
            changes = torch.where(flat_docs[1:] != flat_docs[:-1])[0] + 1
            cu_seqlens = torch.zeros(changes.shape[0] + 2, dtype=torch.int32)
            cu_seqlens[1:-1] = changes
            cu_seqlens[-1] = B * S
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(targets),
            t_doc_ids,
            cu_seqlens,
            max_seqlen,
        )


# ── Stage 5: Streaming Dataset ──────────────────────────────────────


class StreamingDataset:
    """Orchestrates the full streaming pipeline.

    Exposes get_batch_into() matching TokenDataset interface so
    BatchPrefetcher works unchanged.

    Args:
        dataset_name: HuggingFace dataset identifier.
        tokenizer_name: HuggingFace tokenizer identifier.
        batch_size: Sequences per batch.
        seq_len: Sequence length.
        n_composers: Total number of composers.
        composer_id: This composer's index.
        reservoir_tokens: Token reservoir capacity.
        batch_queue_size: Number of pre-packed batches to buffer.
        tokenizer_workers: Number of tokenizer worker processes.
    """

    def __init__(
        self,
        dataset_name: str,
        tokenizer_name: str = "meta-llama/Llama-3.1-8B",
        batch_size: int = 32,
        seq_len: int = 2048,
        n_composers: int = 1,
        composer_id: int = 0,
        reservoir_tokens: int = 50_000_000,
        batch_queue_size: int = 64,
        tokenizer_workers: int = 4,
        datasets: list[tuple[str, float] | tuple[str, float, str]] | None = None,
    ):
        self.seq_len = seq_len
        self._batch_size = batch_size

        # Stage 1: Text queue
        self._text_queue: queue.Queue = queue.Queue(maxsize=1024)

        # Stage 2: Token reservoir
        self._reservoir = TokenReservoir(capacity=reservoir_tokens)

        # Stage 3: Batch queue
        self._batch_queue: queue.Queue = queue.Queue(maxsize=batch_queue_size)

        # Create pipeline stages
        # Multi-dataset mode: weighted sampling from multiple HF datasets
        if datasets:
            # Convert (name, weight[, text_column]) to (name, split, weight[, text_column])
            ds_tuples = []
            for ds_entry in datasets:
                name, weight = ds_entry[0], ds_entry[1]
                text_col = ds_entry[2] if len(ds_entry) > 2 else "text"
                ds_tuples.append((name, "train", weight, text_col))
            self._fetcher = MultiStreamFetcher(
                datasets=ds_tuples,
                text_queue=self._text_queue,
                n_composers=n_composers,
                composer_id=composer_id,
            )
        else:
            self._fetcher = StreamFetcher(
                dataset_name=dataset_name,
                text_queue=self._text_queue,
                n_composers=n_composers,
                composer_id=composer_id,
            )
        self._tokenizer = TokenizerPool(
            tokenizer_name=tokenizer_name,
            text_queue=self._text_queue,
            token_callback=self._reservoir.append,
            n_workers=tokenizer_workers,
        )
        self._packer = PackingBuffer(
            reservoir=self._reservoir,
            batch_queue=self._batch_queue,
            batch_size=batch_size,
            seq_len=seq_len,
        )

        self._started = False
        self._batches_served = 0
        self._stall_count = 0

    def start(self):
        """Start all pipeline stages."""
        if self._started:
            return
        logger.info(
            f"Starting streaming pipeline: reservoir={self._reservoir.capacity / 1e6:.0f}M tokens, "
            f"batch_queue={self._batch_queue.maxsize}"
        )
        self._fetcher.start()
        self._tokenizer.start()
        self._packer.start()
        self._started = True

    def stop(self):
        """Stop all pipeline stages."""
        self._packer.stop()
        self._tokenizer.stop()
        self._fetcher.stop()
        self._started = False

    @property
    def packing_ratio(self) -> float:
        return self._packer.packing_ratio

    @property
    def reservoir_fill(self) -> float:
        """Fraction of reservoir currently filled."""
        return self._reservoir.size / self._reservoir.capacity

    def get_batch(
        self,
        batch_size: int,
        seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a packed batch. seed is ignored (streaming is non-deterministic).

        Returns:
            input_ids: (batch_size, seq_len) int64
            targets: (batch_size, seq_len) int64 (-100 at boundaries)
        """
        if not self._started:
            self.start()

        batch = self._batch_queue.get(timeout=300.0)
        input_ids, targets, _doc_ids, _cu, _ms = batch
        self._batches_served += 1
        return input_ids, targets

    def get_packed_batch(
        self,
        timeout: float = 60.0,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """Get a packed batch with document IDs and precomputed cu_seqlens.

        Returns:
            input_ids: (B, S) int64
            targets: (B, S) int64 (-100 at boundaries)
            document_ids: (B, S) int32
            cu_seqlens: (n_docs+1,) int32 — precomputed on CPU
            max_seqlen: int — max document length in this batch
        """
        if not self._started:
            self.start()

        try:
            t0 = time.monotonic()
            batch = self._batch_queue.get(timeout=timeout)
            wait_s = time.monotonic() - t0
            if wait_s > 1.0:
                self._stall_count += 1
                if wait_s > 5.0:
                    logger.warning(
                        f"StreamingDataset: batch wait {wait_s:.1f}s "
                        f"(reservoir={self._reservoir.size / 1e6:.1f}M, "
                        f"queue={self._batch_queue.qsize()}, "
                        f"docs={self._fetcher.docs_fetched})"
                    )
            self._batches_served += 1
            return batch
        except queue.Empty:
            self._stall_count += 1
            logger.warning(
                f"StreamingDataset: batch queue empty after {timeout:.0f}s timeout "
                f"(reservoir={self._reservoir.size / 1e6:.1f}M/{self._reservoir.capacity / 1e6:.0f}M, "
                f"docs_fetched={self._fetcher.docs_fetched}, "
                f"tokens_produced={self._tokenizer.tokens_produced})"
            )
            return None

    def get_batch_into(
        self,
        batch_size: int,
        seed: int,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
    ) -> None:
        """Get a batch, writing into pre-allocated tensors.

        Compatible with BatchPrefetcher interface.
        """
        if not self._started:
            self.start()

        batch = self._batch_queue.get(timeout=300.0)
        input_ids, targets, _doc_ids, _cu, _ms = batch
        input_ids_out[:batch_size].copy_(input_ids[:batch_size])
        targets_out[:batch_size].copy_(targets[:batch_size])
        self._batches_served += 1

    def get_packed_batch_into(
        self,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
        doc_ids_out: torch.Tensor,
        timeout: float = 60.0,
    ) -> tuple[bool, Optional[torch.Tensor], int]:
        """Get a packed batch into pre-allocated tensors.

        Returns (success, cu_seqlens, max_seqlen).
        cu_seqlens is precomputed on CPU (int32 tensor).
        """
        if not self._started:
            self.start()

        try:
            batch = self._batch_queue.get(timeout=timeout)
            input_ids, targets, doc_ids, cu_seqlens, max_seqlen = batch
            input_ids_out.copy_(input_ids)
            targets_out.copy_(targets)
            doc_ids_out.copy_(doc_ids)
            self._batches_served += 1
            return True, cu_seqlens, max_seqlen
        except queue.Empty:
            return False, None, 0

    @property
    def stall_count(self) -> int:
        """Number of times batch queue get() blocked > 1s."""
        return self._stall_count

    def status(self) -> dict:
        """Return pipeline status for monitoring."""
        return {
            "docs_fetched": self._fetcher.docs_fetched,
            "tokens_produced": self._tokenizer.tokens_produced,
            "reservoir_tokens": self._reservoir.size,
            "reservoir_fill_pct": self.reservoir_fill * 100,
            "batches_packed": self._packer._batches_packed,
            "batches_served": self._batches_served,
            "batch_queue_size": self._batch_queue.qsize(),
            "packing_ratio": self.packing_ratio,
            "stall_count": self._stall_count,
        }


class BroadcastStreamingDataset:
    """Wraps StreamingDataset so only local_rank 0 streams from HuggingFace.

    All other local ranks receive batches via torch.distributed.broadcast,
    avoiding HF API rate limits from N*world_size concurrent connections.

    Rank 0 streams a full-node batch (batch_size = per_rank * world_size),
    broadcasts the tensors via NCCL (GPU), and each rank takes its slice.
    """

    def __init__(
        self,
        inner: Optional[StreamingDataset],
        local_rank: int,
        world_size: int,
        per_rank_batch: int,
        seq_len: int,
    ):
        self._inner = inner  # None on non-zero ranks
        self._local_rank = local_rank
        self._world_size = world_size
        self._per_rank_batch = per_rank_batch
        self._seq_len = seq_len
        self._device = torch.device(f"cuda:{local_rank}")
        self._batches_served = 0
        self._stall_count = 0

        # Create a GLOO process group for data broadcasts.
        # NCCL broadcasts hang on some multi-GPU topologies (flag broadcast
        # succeeds at 4 bytes but data broadcasts at 256KB+ deadlock).
        # GLOO uses TCP and works reliably for CPU tensor broadcasts.
        import torch.distributed as dist

        if dist.is_initialized():
            self._gloo_pg = dist.new_group(backend="gloo")
        else:
            self._gloo_pg = None

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def start(self):
        if self._inner is not None:
            self._inner.start()

    def stop(self):
        if self._inner is not None:
            self._inner.stop()

    @property
    def packing_ratio(self) -> float:
        return self._inner.packing_ratio if self._inner else 1.0

    @property
    def reservoir_fill(self) -> float:
        return self._inner.reservoir_fill if self._inner else 0.0

    def _bcast_gpu(self, t: torch.Tensor) -> torch.Tensor:
        """Broadcast a CPU tensor via GLOO (CPU-to-CPU, no GPU involvement).

        Falls back to NCCL via GPU if GLOO group is unavailable.
        """
        import torch.distributed as dist

        if self._gloo_pg is not None:
            # GLOO: broadcast directly on CPU — avoids NCCL topology issues
            g = t.contiguous()
            dist.broadcast(g, src=0, group=self._gloo_pg)
            return g
        else:
            # Fallback: NCCL via GPU
            g = t.to(self._device)
            dist.broadcast(g, src=0)
            return g.cpu()

    def get_batch(
        self,
        batch_size: int,
        seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a batch, broadcasting from rank 0."""
        full_bs = self._per_rank_batch * self._world_size
        if self._local_rank == 0:
            ids, tgt = self._inner.get_batch(full_bs, seed)
        else:
            ids = torch.zeros(full_bs, self._seq_len, dtype=torch.long)
            tgt = torch.zeros(full_bs, self._seq_len, dtype=torch.long)

        ids = self._bcast_gpu(ids)
        tgt = self._bcast_gpu(tgt)

        lo = self._local_rank * self._per_rank_batch
        hi = lo + self._per_rank_batch
        self._batches_served += 1
        return ids[lo:hi].contiguous(), tgt[lo:hi].contiguous()

    def get_packed_batch(
        self,
        timeout: float = 60.0,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """Get packed batch, broadcasting from rank 0."""
        import torch.distributed as dist

        full_bs = self._per_rank_batch * self._world_size

        # Broadcast success flag
        if self._local_rank == 0:
            result = self._inner.get_packed_batch(timeout=timeout)
            if result is None:
                flag = torch.tensor([0], dtype=torch.int32, device=self._device)
                dist.broadcast(flag, src=0)
                self._stall_count += 1
                return None
            input_ids, targets, doc_ids, cu_seqlens, max_seqlen = result
            flag = torch.tensor([1], dtype=torch.int32, device=self._device)
            dist.broadcast(flag, src=0)
        else:
            flag = torch.tensor([0], dtype=torch.int32, device=self._device)
            dist.broadcast(flag, src=0)
            if flag.item() == 0:
                self._stall_count += 1
                return None
            input_ids = torch.zeros(full_bs, self._seq_len, dtype=torch.long)
            targets = torch.zeros(full_bs, self._seq_len, dtype=torch.long)
            doc_ids = torch.zeros(full_bs, self._seq_len, dtype=torch.int32)

        # Broadcast data tensors via GPU
        input_ids = self._bcast_gpu(input_ids)
        targets = self._bcast_gpu(targets)
        doc_ids = self._bcast_gpu(doc_ids)

        # Broadcast cu_seqlens metadata and data
        if self._local_rank == 0:
            cu_meta = torch.tensor(
                [cu_seqlens.shape[0], max_seqlen],
                dtype=torch.int64,
                device=self._device,
            )
        else:
            cu_meta = torch.tensor([0, 0], dtype=torch.int64, device=self._device)
        dist.broadcast(cu_meta, src=0)
        cu_len = cu_meta[0].item()
        max_seqlen = cu_meta[1].item()

        if self._local_rank != 0:
            cu_seqlens = torch.zeros(cu_len, dtype=torch.int32)
        cu_seqlens = self._bcast_gpu(cu_seqlens)

        lo = self._local_rank * self._per_rank_batch
        hi = lo + self._per_rank_batch
        self._batches_served += 1
        return (
            input_ids[lo:hi].contiguous(),
            targets[lo:hi].contiguous(),
            doc_ids[lo:hi].contiguous(),
            cu_seqlens,
            max_seqlen,
        )

    def get_batch_into(
        self,
        batch_size: int,
        seed: int,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
    ) -> None:
        ids, tgt = self.get_batch(batch_size, seed)
        input_ids_out[:batch_size].copy_(ids[:batch_size])
        targets_out[:batch_size].copy_(tgt[:batch_size])

    # ── Thread-safe split API for prefetcher ────────────────────────
    # NCCL collectives (dist.broadcast) are unsafe from background threads
    # when FSDP owns the same process group.  The prefetcher uses these two
    # methods: prepare_batch_cpu() runs in a background thread (CPU-only,
    # no NCCL), and broadcast_batch_into() runs on the main training thread.

    def prepare_batch_cpu(self, timeout: float = 120.0):
        """Rank 0 only: get next packed batch from inner pipeline (CPU, no NCCL).

        Returns the batch tuple on rank 0, None on other ranks.
        Safe to call from any thread.
        """
        if self._local_rank == 0:
            return self._inner.get_packed_batch(timeout=timeout)
        return None

    def broadcast_batch_into(
        self,
        prepared_batch,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
        doc_ids_out: torch.Tensor,
    ) -> tuple[bool, Optional[torch.Tensor], int]:
        """All ranks: broadcast prepared batch via NCCL into output tensors.

        MUST be called on the main training thread (NCCL collectives).
        prepared_batch is the return value of prepare_batch_cpu() (tuple on
        rank 0, None on other ranks).
        """
        import torch.distributed as dist

        full_bs = self._per_rank_batch * self._world_size

        # Broadcast success flag via GLOO (CPU, avoids NCCL topology issues)
        _pg = self._gloo_pg  # May be None if dist not initialized
        logger.debug(
            f"[bcast] rank={self._local_rank} entering flag broadcast (prepared={prepared_batch is not None}, gloo={_pg is not None})"
        )
        if self._local_rank == 0:
            if prepared_batch is None:
                flag = torch.tensor([0], dtype=torch.int32)
                dist.broadcast(flag, src=0, group=_pg) if _pg else dist.broadcast(
                    flag.to(self._device), src=0
                )
                return False, None, 0
            input_ids, targets, doc_ids, cu_seqlens, max_seqlen = prepared_batch
            logger.debug(f"[bcast] rank0: batch shape={input_ids.shape}, full_bs={full_bs}")
            flag = torch.tensor([1], dtype=torch.int32)
            dist.broadcast(flag, src=0, group=_pg) if _pg else dist.broadcast(
                flag.to(self._device), src=0
            )
        else:
            flag = torch.tensor([0], dtype=torch.int32)
            dist.broadcast(flag, src=0, group=_pg) if _pg else dist.broadcast(
                flag.to(self._device), src=0
            )
            if flag.item() == 0:
                return False, None, 0
            input_ids = torch.zeros(full_bs, self._seq_len, dtype=torch.long)
            targets = torch.zeros(full_bs, self._seq_len, dtype=torch.long)
            doc_ids = torch.zeros(full_bs, self._seq_len, dtype=torch.int32)

        logger.debug(
            f"[bcast] rank={self._local_rank} flag OK, broadcasting data "
            f"(ids={input_ids.shape} tgt={targets.shape} doc={doc_ids.shape})"
        )
        # Broadcast data tensors via GLOO (CPU-to-CPU)
        input_ids = self._bcast_gpu(input_ids)
        targets = self._bcast_gpu(targets)
        doc_ids = self._bcast_gpu(doc_ids)

        # Broadcast cu_seqlens metadata via GLOO
        if self._local_rank == 0:
            cu_meta = torch.tensor([cu_seqlens.shape[0], max_seqlen], dtype=torch.int64)
        else:
            cu_meta = torch.tensor([0, 0], dtype=torch.int64)
        if _pg is not None:
            dist.broadcast(cu_meta, src=0, group=_pg)
        else:
            cu_meta_g = cu_meta.to(self._device)
            dist.broadcast(cu_meta_g, src=0)
            cu_meta = cu_meta_g.cpu()
        cu_len = cu_meta[0].item()
        max_seqlen = cu_meta[1].item()

        if self._local_rank != 0:
            cu_seqlens = torch.zeros(cu_len, dtype=torch.int32)
        cu_seqlens = self._bcast_gpu(cu_seqlens)

        lo = self._local_rank * self._per_rank_batch
        hi = lo + self._per_rank_batch
        input_ids_out.copy_(input_ids[lo:hi])
        targets_out.copy_(targets[lo:hi])
        doc_ids_out.copy_(doc_ids[lo:hi])
        self._batches_served += 1
        return True, cu_seqlens, max_seqlen

    def get_packed_batch_into(
        self,
        input_ids_out: torch.Tensor,
        targets_out: torch.Tensor,
        doc_ids_out: torch.Tensor,
        timeout: float = 60.0,
    ) -> tuple[bool, Optional[torch.Tensor], int]:
        """Get packed batch into pre-allocated tensors, broadcasting from rank 0.

        WARNING: This method does NCCL collectives. Do NOT call from a background
        thread when FSDP is active. Use prepare_batch_cpu() + broadcast_batch_into()
        instead (the PackedBatchPrefetcher does this automatically).
        """
        batch = self.prepare_batch_cpu(timeout=timeout)
        return self.broadcast_batch_into(batch, input_ids_out, targets_out, doc_ids_out)

    @property
    def stall_count(self) -> int:
        return self._stall_count

    def status(self) -> dict:
        if self._inner is not None:
            return self._inner.status()
        return {
            "docs_fetched": 0,
            "tokens_produced": 0,
            "reservoir_tokens": 0,
            "reservoir_fill_pct": 0,
            "batches_packed": 0,
            "batches_served": self._batches_served,
            "batch_queue_size": 0,
            "packing_ratio": 1.0,
            "stall_count": self._stall_count,
        }
