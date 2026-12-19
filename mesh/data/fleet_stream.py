"""Bounded grant-driven corpus stream (C20).

One adapter over the existing grant client (issue / parts / record_completed /
flush / on_fence) and the sealed manifest and member table. It returns
backend-neutral LE-u32 batches. It does not allocate grants, walk a local
cursor, open a corpus URL, or convert tensors.

Wire completions use the sealed part length (B3.9.5). ConsumedTokens counts
positions that were actually trained: masked member-end targets and unused
batch slots are not trained tokens.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
import struct
import threading
import time

from mesh.control import schema as S
from mesh.data.completed_tokens import CompletedTokens
from mesh.data.tiles import require, verify_le_u32_tile
from mesh.wire import cbor, ids
from mesh.wire.stability_switches import transient_refusal_retry_enabled
from mesh.wire.status import DynError, DynStatus as D


# Frozen target (TARGET_FREEZE_2026-11-12): o200k-d1, vocab 201_216, sequence 4096.
PRODUCTION_TOKENIZER = 'o200k-d1'
PRODUCTION_VOCAB = 201_216
PRODUCTION_SEQ_LEN = 4096
_MAX_READ_AHEAD = 1
_FETCH_HISTORY = 64  # Bounded diagnostic tail, not an admission/policy limit.
_RANGE_JOURNAL = 256  # RunObject replay_window_keys. Every accepted range id stays
# rejected on reuse. Only a range the client still holds, or an id this stream
# cannot prove retired, occupies that window. Completed part coordinates behind
# the cursor leave it once retirement is authoritative.
# Lost or not-yet-committed completions keep their identity. The client does not
# drop those pending reports, and this stream does not invent a second one.
_BASE_RETRYABLE = frozenset({
    D.UNKNOWN_COMMIT, D.PENDING, D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE,
    D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.REPLAY,
})
_RETRYABLE = _BASE_RETRYABLE | frozenset({
    D.REFUSED_PREDECESSOR, D.RELAY_BUSY, D.RATE_LIMITED,
})
# Issue only. Saturation and an elapsed caller deadline are retried on a later
# pull under the same pending_issue sequence. Complete keeps the narrower
# _RETRYABLE set, so neither status is treated as an ambiguous completion.
_BASE_ISSUE_TRANSIENT = _BASE_RETRYABLE | frozenset({
    D.REFUSED_LEAD, D.RELAY_BUSY, D.REFUSED_DEADLINE,
})
_ISSUE_TRANSIENT = _RETRYABLE | frozenset({
    D.REFUSED_LEAD, D.RELAY_BUSY, D.REFUSED_DEADLINE,
})


def _retryable_statuses() -> frozenset[D]:
    return _RETRYABLE if transient_refusal_retry_enabled() else _BASE_RETRYABLE


def _issue_transient_statuses() -> frozenset[D]:
    return _ISSUE_TRANSIENT if transient_refusal_retry_enabled() else _BASE_ISSUE_TRANSIENT


@dataclass(frozen=True)
class CorpusIdentity:
    """Tokenizer, vocabulary and sequence the sealed corpus was bound to."""
    tokenizer: str
    vocab: int
    seq_len: int

    def validate(self) -> None:
        require(self.tokenizer == PRODUCTION_TOKENIZER, D.REFUSED_BINDING, 'tokenizer identity')
        require(type(self.vocab) is int and self.vocab == PRODUCTION_VOCAB, D.REFUSED_BINDING, 'vocab identity')
        require(type(self.seq_len) is int and 0 < self.seq_len <= PRODUCTION_SEQ_LEN,
                D.REFUSED_BINDING, 'sequence length')

    @staticmethod
    def production() -> 'CorpusIdentity':
        return CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, PRODUCTION_SEQ_LEN)


@dataclass(frozen=True)
class TokenBatch:
    """One bounded batch. `actual_tokens` excludes masked targets and empty slots.

    `inputs` and `targets` are row-major little-endian u32, length rows*seq_len.
    `mask` is one byte per target, 1 if that position is a trained token.
    `slot_capacity` is the configured batch (rows may be shorter). `parts` is
    `(range_id, part, sealed_tokens, samples_in_batch)` for parts this batch drew.
    """
    batch_id: int
    inputs: bytes
    targets: bytes
    mask: bytes
    rows: int
    seq_len: int
    input_tokens: int
    actual_tokens: int
    slot_capacity: int
    parts: tuple
    tokenizer: str
    vocab: int


def author_productive_work(batch, *, binding, name, participant_id, incarnation, seq, base_version,
                           rng_context, payload_cid, payload_digest, grant_cid, assignment_cid,
                           policy_cid, work_class, norm, source_generation, source_revision,
                           dependencies, work_id, producer_pubkey, capture_seq, source_head_cid,
                           source_vector_cid, dependency_vector_cid, grant_range_id,
                           original_deadline_unix_ms=None, completion_cid=None, previous=None):
    """Measured productive evidence. Slot capacity is not a token count.

    ``original_deadline_unix_ms`` is the caller-pinned deadline. This function
    does not read a clock and does not invent a deadline. ``measurement_cid``
    is the CID of the actual mask bytes.
    """
    require(type(batch) is TokenBatch, D.REFUSED_BINDING, 'measured batch required')
    if type(original_deadline_unix_ms) is not int:
        raise DynError(D.REFUSED_DEADLINE, 'original deadline required')
    require(name in ('indexer', 'router'), D.REFUSED_BINDING, 'FAA name')
    require(type(batch.mask) is bytes and type(batch.inputs) is bytes and type(batch.targets) is bytes,
            D.REFUSED_BINDING, 'measured batch bytes required')
    require(batch.parts and {part[0] for part in batch.parts} == {grant_range_id},
            D.REFUSED_BINDING, 'parts must share the caller grant range')
    require(len(batch.mask) == batch.input_tokens == batch.rows * batch.seq_len,
            D.REFUSED_STATE, 'mask does not cover the sealed samples')
    require(set(batch.mask).issubset({0, 1}), D.REFUSED_STATE, 'mask is not binary')
    require(len(batch.inputs) == len(batch.targets) == batch.input_tokens * 4,
            D.REFUSED_STATE, 'sealed sample bytes differ')
    require(sum(batch.mask) == batch.actual_tokens, D.REFUSED_STATE, 'mask does not match actual tokens')
    require(0 <= batch.actual_tokens <= batch.input_tokens <= batch.slot_capacity,
            D.REFUSED_STATE, 'productive, sealed and capacity counts differ')
    if previous is not None:
        require(isinstance(previous, dict), D.REFUSED_BINDING, 'previous work')
        if previous.get('original_deadline_unix_ms') != original_deadline_unix_ms:
            raise DynError(D.REFUSED_DEADLINE, 'original deadline changed')
        if previous.get('grant_cid') != grant_cid or previous.get('work_id') != work_id:
            raise DynError(D.PAYLOAD_FORK, 'grant or work identity forked')
    value = dict(
        v=2, **S.binding_of(binding), name=name, participant_id=participant_id, incarnation=incarnation,
        seq=seq, base_version=base_version, rng_context=rng_context, payload_cid=payload_cid,
        payload_digest=payload_digest, grant_cid=grant_cid, assignment_cid=assignment_cid,
        policy_cid=policy_cid, work_class=work_class, input_tokens=batch.input_tokens,
        productive_unmasked_tokens=batch.actual_tokens, norm=norm, source_generation=source_generation,
        source_revision=source_revision, dependencies=dependencies, work_id=work_id,
        producer_pubkey=producer_pubkey, capture_seq=capture_seq, measurement_cid=ids.cid(batch.mask),
        source_head_cid=source_head_cid, source_vector_cid=source_vector_cid,
        dependency_vector_cid=dependency_vector_cid, original_deadline_unix_ms=original_deadline_unix_ms)
    if completion_cid is not None:
        value['completion_cid'] = completion_cid
    return S.validate_productive_work(value)


class FleetStream:
    """Stream granted tiles through a grant client and a tile-byte callable.

    `source(cid, token_count) -> bytes` returns one tile. The stream keeps at
    most `1 + read_ahead` tiles (read_ahead is at most 1) and fetches a second
    tile only to take the C-RC2-26 lookahead target. Visits are absolute.
    Content and member bounds resolve modulo the sealed manifest, so a grant
    may cross or continue past the first cover. Replay and overlap stay on
    the absolute (visit, part), and every granted part remains a completion.
    """
    def __init__(self, *, client, manifest, member_table, run_object, source, identity,
                 batch_rows: int, read_ahead: int = _MAX_READ_AHEAD,
                 source_retry_max_s: float = 300.0,
                 source_retry_initial_s: float = 0.25,
                 source_retry_max_backoff_s: float = 10.0,
                 clock=None,
                 sleep_fn=None):
        require(client is not None and manifest is not None and callable(source), D.REFUSED_BINDING, 'stream inputs')
        identity.validate()
        self._production_source = run_object.get('execution_profile') == 'production'
        if self._production_source:
            require(identity.seq_len == PRODUCTION_SEQ_LEN, D.REFUSED_BINDING, 'production sequence is 4096')
            require(all(0 < t['token_count'] * 4 <= S.BULK_BYTES for t in manifest.body['tiles']),
                    D.REFUSED_LIMIT, 'production tile exceeds bounded relay transport')
        require(type(batch_rows) is int and batch_rows > 0, D.REFUSED_BINDING, 'batch_rows')
        require(type(read_ahead) is int and 0 <= read_ahead <= _MAX_READ_AHEAD, D.REFUSED_LIMIT, 'read-ahead')
        require(member_table is not None, D.REFUSED_BINDING, 'sealed member table absent')
        member_table.bind(manifest, run_object, seq_len=identity.seq_len)
        for tile in manifest.body['tiles']:
            require(all(type(part) is int and part > 0 and part % identity.seq_len == 0 for part in tile['part_tokens']),
                    D.REFUSED_BINDING, 'part not sequence aligned')
        self.client, self.manifest, self.member_table = client, manifest, member_table
        self.run_object, self.source, self.identity = run_object, source, identity
        self.batch_rows, self.read_ahead = batch_rows, read_ahead
        self.consumed = CompletedTokens()
        self._tile_count = len(manifest.body['tiles'])
        # Keep the bound metadata separate from the caller's mutable dictionaries.
        self._members = tuple(dict(row) for row in member_table.body['members'])
        self._tiles = tuple(dict(tile, part_tokens=list(tile['part_tokens']))
                            for tile in manifest.body['tiles'])
        self._max_tile_bytes = max(tile['token_count'] for tile in manifest.body['tiles']) * 4
        self._cache = OrderedDict()
        # Lower bound for the next grant. None until this trainer accepts one:
        # peers may already own every interval before it, and later grants may
        # skip intervals G gave to someone else. A grant may not move backward.
        self._cursor = None
        self._seen_parts = set()
        self._seen_ranges = set()
        self._retired_parts = set()
        self._retired_ranges = set()
        # range_id -> part coordinates, so a retired range can drop its keys
        # without forgetting which grant they belonged to.
        self._parts_by_range = {}
        self._accepted_ranges = set()
        # Half-open (start, end) part coordinates of grants this trainer accepted.
        # Gaps a peer owns stay outside these spans, so a rewind is not an overlap.
        self._accepted_spans = []
        self._iter = None
        self._grant = None
        self._grant_parts = None
        self._expect_index = 0
        self._part = None
        self._part_sample = 0
        self._resume_parts = deque()
        self._resume_expected_pos = None
        self._max_resume_gap_tokens = None
        self._resume_gap_pending = False
        self.last_resume_data_gap = None
        self._resumed_tile_bytes = {}
        self._progress = {}
        self._batch_seq = 0
        self._outstanding = None
        self._accounted_through = 0
        self._stopped = False
        self._stop_reason = None
        self._abandoned = False
        self._stop_result = None
        self._fault = None
        self._source_waiting = False
        self._source_retry_max_s = max(0.0, float(source_retry_max_s))
        self._source_retry_initial_s = max(0.0, float(source_retry_initial_s))
        self._source_retry_max_backoff_s = max(self._source_retry_initial_s, float(source_retry_max_backoff_s))
        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self.source_retry_total = 0
        self._source_retry_streak = 0
        self._source_retry_started_at: float | None = None
        self._source_retry_next_at: float = 0.0
        self.source_retry_last_error: str | None = None
        self.source_retry_backoff_delays: list[float] = []
        self.fetches = []
        self._fetch_count = 0
        self.max_resident_bytes = 0
        self.ambiguous_completions = 0
        self._prefetch_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._prefetch_pool: ThreadPoolExecutor | None = None
        self._prefetch_key: tuple[int, bytes, int] | None = None
        self._prefetch_fut = None
        self._prefetch_futs: dict[tuple[int, bytes, int], object] = {}
        self._prefetched_grant = None
        self._grant_prefetch_fut = None
        self._pull_tiles: dict[tuple[int, bytes, int], bytes] | None = None

    def require_production_sequence(self) -> None:
        """The launch sequence is 4096. A shorter sealed test cover stays explicit."""
        require(self.identity.seq_len == PRODUCTION_SEQ_LEN, D.REFUSED_BINDING, 'launch sequence is 4096')

    @property
    def resident_bytes(self) -> int:
        return sum(len(raw) for raw in self._cache.values())

    @property
    def production_sequence(self) -> bool:
        return self.identity.seq_len == PRODUCTION_SEQ_LEN

    @property
    def waiting_for_source(self) -> bool:
        return self._source_waiting and self._part is not None and self._fault is None and not self._stopped

    def pull(self) -> TokenBatch | None:
        """Next batch from granted parts.

        A batch may include visits past the manifest length. None means the
        part source produced no sample; a live authority keeps issuing, and
        the caller stops with cancel, fence, or drain.
        """
        if self._fault is not None:
            raise self._fault
        require(not self._stopped, D.REFUSED_STATE, 'stream stopped')
        require(self._outstanding is None, D.REFUSED_STATE, 'previous batch was not trained')
        rows = []
        self._pull_tiles = {} if self.batch_rows > 1 else None
        try:
            while len(rows) < self.batch_rows:
                try:
                    sample = self._next_sample()
                except DynError as exc:
                    # Rows already cut stay trainable. A transient Issue keeps its
                    # pending_issue sequence for the next pull and must not latch.
                    # A terminal fault stays latched.
                    issue_transient = _issue_transient_statuses()
                    if rows and (exc.status in issue_transient or self._fault is not None):
                        if exc.status in issue_transient:
                            self._fault = None
                        break
                    raise
                if sample is None:
                    break
                rows.append(sample)
        finally:
            self._pull_tiles = None
        if not rows:
            return None
        batch = self._pack(rows)
        self._outstanding = batch
        return batch

    def note_trained(self, batch: TokenBatch) -> None:
        """Count this batch's actual tokens once, then complete full sealed parts.

        A retry after UNKNOWN_COMMIT flushes the same pending identity and does
        not add these tokens again. A part that is only partly inside the batch
        is not completed.
        """
        require(batch is self._outstanding, D.REFUSED_STATE, 'batch is not the outstanding batch')
        require(batch.batch_id > self._accounted_through, D.REFUSED_DUPLICATE, 'batch already accounted')
        # seq_len=1 at a member end is a valid all-masked batch: its sealed
        # part still completes, while productive-token accounting stays zero.
        require(0 <= batch.actual_tokens <= batch.input_tokens <= batch.slot_capacity, D.REFUSED_STATE, 'batch actual count')
        require(batch.rows < self.batch_rows or batch.input_tokens == batch.slot_capacity, D.REFUSED_STATE, 'padded batch')
        with self._client_lock:
            self._account_parts(batch)
            self._accounted_through = batch.batch_id
            self.consumed.add(batch.input_tokens, batch.actual_tokens, accepted=True)
            self._outstanding = None
            # record_completed has durably transferred each obligation to the
            # client's pending list. Retiring sample history cannot retire it.
            self._progress = {key: state for key, state in self._progress.items() if not state['reported']}
            self._flush()

    def retry_completions(self) -> list:
        """Flush the same pending Complete bodies. Does not change consumed tokens."""
        with self._client_lock:
            require(not self._stopped or self.client.state.get('fence_id') is None, D.REFUSED_AUTH, 'trainer fenced')
            before = self.consumed.payload()
            results = self._flush()
            require(self.consumed.payload() == before, D.REFUSED_STATE, 'retry changed consumed tokens')
            return results

    def stop(self, fence_id: str, *, reason: str) -> dict:
        """Cancel, fence or drain: stop fetching, keep ambiguous Completes, abandon once."""
        require(ids.is_hex32(fence_id), D.REFUSED_BINDING, 'fence id')
        require(isinstance(reason, str) and reason, D.REFUSED_BINDING, 'stop reason')
        self._stopped = True
        self._stop_reason = reason
        self.cancel_prefetch(shutdown=True)
        with self._client_lock:
            self._prefetched_grant = None
            self._iter = None
            self._part = None
            self._grant = self._grant_parts = None
            self._outstanding = None
            self._cache.clear()
            self._progress.clear()
            if self._abandoned:
                return self._stop_result
            try:
                result = self.client.on_fence(fence_id)
            except DynError as exc:
                if exc.status in _retryable_statuses():
                    self.ambiguous_completions += 1
                raise
            self._abandoned = True
            self._stop_result = dict(reason=reason, status=result.status.name,
                                     pending=len(self.client.state['pending']),
                                     fence_id=fence_id)
            return self._stop_result

    def cancel(self, fence_id: str) -> dict:
        return self.stop(fence_id, reason='cancel')

    def fence(self, fence_id: str) -> dict:
        return self.stop(fence_id, reason='fence')

    def drain(self, fence_id: str) -> dict:
        return self.stop(fence_id, reason='drain')

    def diagnostics(self) -> dict:
        return dict(resident_bytes=self.resident_bytes, max_resident_bytes=self.max_resident_bytes,
                    fetches=self._fetch_count, consumed=self.consumed.payload(),
                    stopped=self._stopped, abandoned=self._abandoned,
                    pending=len(self.client.state['pending']),
                    completed_parts=self.client.state['completed_total'],
                    production_sequence=self.production_sequence,
                    ambiguous_completions=self.ambiguous_completions)

    def _account_parts(self, batch: TokenBatch) -> None:
        for range_id, part, sealed, samples in batch.parts:
            state = self._progress[(range_id, part)]
            if batch.batch_id > state['last_batch']:
                require(state['trained'] + samples <= state['n_samples'], D.REFUSED_STATE, 'part over-counted')
                state['trained'] += samples
                state['last_batch'] = batch.batch_id
            if state['trained'] == state['n_samples'] and not state['reported']:
                # B3.9.5: the wire token count is the sealed part, not the unmasked
                # sample count and not the configured batch capacity.
                if not state.get('skip_complete'):
                    self.client.record_completed(range_id, part, sealed)
                state['reported'] = True

    def _flush(self) -> list:
        if not self.client.state['pending']:
            return []
        try:
            results = list(self.client.flush())
        except DynError as exc:
            if exc.status in _retryable_statuses():
                self.ambiguous_completions += 1
                return []
            raise
        retryable = _retryable_statuses()
        for result in results:
            if result is not None and not result.ok:
                if result.status in retryable:
                    self.ambiguous_completions += 1
                    continue
                raise DynError(result.status, 'completion refused')
        return results

    def _next_sample(self):
        part = self._take_part()
        if part is None:
            return None
        seq = self.identity.seq_len
        within = part['token_offset'] + self._part_sample * seq
        visit = part['visit']
        tile_count = self.manifest.tile(visit)['token_count']
        try:
            if self._source_waiting and self._source_retry_next_at > 0.0:
                now_pre = float(self._clock())
                wait_s = self._source_retry_next_at - now_pre
                if wait_s > 0.0:
                    self._sleep(wait_s)
            # Verify once per sample, including cache hits, then unpack the
            # bounded row. Per-token cache validation would be quadratic at 4096.
            raw = self._tile(visit)
            in_start = within * 4
            in_end = (within + seq) * 4
            require(in_end <= len(raw), D.REFUSED_DIGEST, 'token index')
            if within + seq < tile_count:
                require(in_end + 4 <= len(raw), D.REFUSED_DIGEST, 'token index')
                tail_bytes = raw[in_end:in_end + 4]
                masked = False
            else:
                # C-RC2-26: member ends are manifest coordinates. The next
                # absolute visit is still inside this member when the content
                # index has not reached member tile_end, including on a later cover.
                member = part['member']
                index = self._content_index(visit)
                if index + 1 < member['tile_end']:
                    tail_bytes = struct.pack('<I', self._token(visit + 1, 0))
                    masked = False
                else:
                    # Last position of the member's last tile has no target.
                    tail_bytes = b'\x00\x00\x00\x00'
                    masked = True
            inputs = raw[in_start:in_end]
            targets = raw[in_start + 4:in_end] + tail_bytes
        except DynError as exc:
            if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_STALE,
                              D.HEAD_BELOW_FLOOR, D.RELAY_BUSY, D.REFUSED_DEADLINE):
                # P1-11: keep non-latching transient retries bounded with exponential
                # backoff, a step-log counter, and escalation to a latched fault after
                # source_retry_max_s carrying the last error.
                now = float(self._clock())
                self.source_retry_total += 1
                self._source_retry_streak += 1
                self.source_retry_last_error = f"{exc.status.name}: {exc}"
                if self._source_retry_started_at is None:
                    self._source_retry_started_at = now
                elapsed = now - self._source_retry_started_at
                if self._source_retry_max_s > 0.0 and elapsed >= self._source_retry_max_s:
                    self._source_waiting = False
                    self._fault = DynError(
                        exc.status,
                        f"transient source read retries exhausted after {elapsed:.1f}s "
                        f"({self._source_retry_streak} attempts); last_error={self.source_retry_last_error}",
                    )
                    raise self._fault from exc
                delay = min(
                    self._source_retry_max_backoff_s,
                    self._source_retry_initial_s * (2 ** min(self._source_retry_streak - 1, 10)),
                )
                self._source_retry_next_at = now + delay
                if len(self.source_retry_backoff_delays) < 64:
                    self.source_retry_backoff_delays.append(delay)
                # Source delivery precedes incrementing this held part's
                # sample cursor. A new read can resume the exact sample;
                # it neither reissues G nor earns trained/completed tokens.
                self._source_waiting = True
            else:
                self._fault = exc
            raise
        self._source_waiting = False
        self._source_retry_streak = 0
        self._source_retry_started_at = None
        self._source_retry_next_at = 0.0
        self._part_sample += 1
        if self._part_sample == part['n_samples']:
            self._part = None
        mask = bytearray(b'\x01' * (seq - 1) + (b'\x00' if masked else b'\x01'))
        return inputs, targets, mask, part

    def snapshot_cursor(self, *, tile_dir=None) -> dict:
        """Capture the exact sealed corpus position and unconsumed parts of the active grant.

        When ``tile_dir`` is provided, also persists the CID-verified raw bytes of the
        already-authorized remaining visits (plus any in-member +1 lookahead boundary tile)
        so a reincarnated (inc > 1) resume can finish the exact checkpointed position
        without re-reading a dead incarnation's grant from LiveGrantSource.
        """
        remaining = []
        if self._part is not None and self._part_sample < self._part['n_samples']:
            remaining.append(dict(
                range_id=str(self._part['range_id']),
                part=int(self._part['part']),
                visit=int(self._part['visit']),
                tile_part=int(self._part['tile_part']),
                tokens=int(self._part['tokens']),
                start_sample=int(self._part_sample),
                n_samples=int(self._part['n_samples']),
            ))
        for rpart in self._resume_parts:
            remaining.append(dict(
                range_id=str(rpart['range_id']),
                part=int(rpart['part']),
                visit=int(rpart['visit']),
                tile_part=int(rpart['tile_part']),
                tokens=int(rpart['tokens']),
                start_sample=int(rpart.get('start_sample', 0)),
                n_samples=int(rpart['n_samples']),
            ))
        if self._grant is not None and self._grant_parts is not None:
            for idx in range(self._expect_index, len(self._grant_parts)):
                spec = self._grant_parts[idx]
                toks = int(spec['tokens'])
                remaining.append(dict(
                    range_id=str(self._grant['range_id']),
                    part=int(idx),
                    visit=int(spec['tile_index']),
                    tile_part=int(spec['tile_part']),
                    tokens=toks,
                    start_sample=0,
                    n_samples=toks // self.identity.seq_len,
                ))
        next_pos = None
        if remaining:
            first = remaining[0]
            next_pos = dict(
                range_id=first['range_id'],
                part=first['part'],
                visit=first['visit'],
                tile_part=first['tile_part'],
                sample=first['start_sample'],
            )
        saved_visits = []
        if tile_dir is not None and remaining:
            from pathlib import Path as _Path
            tdir = _Path(tile_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            needed = set()
            for entry in remaining:
                v = int(entry['visit'])
                needed.add(v)
                member = self._member_for(v)
                if self._content_index(v) + 1 < member['tile_end']:
                    needed.add(v + 1)
            for v in sorted(needed):
                try:
                    raw = self._tile(v)
                except DynError:
                    # Only lookahead beyond the current grant may fail; required
                    # remaining visits are owned by this active incarnation.
                    if any(int(e['visit']) == v for e in remaining):
                        raise
                    continue
                (tdir / f'{v}.u32').write_bytes(bytes(raw))
                saved_visits.append(v)
        return dict(
            v=1,
            batch_seq=int(self._batch_seq),
            accounted_through=int(self._accounted_through),
            consumed=self.consumed.payload(),
            completed_total=int(self.client.state.get('completed_total', 0)),
            cursor=[int(self._cursor[0]), int(self._cursor[1])] if self._cursor is not None else None,
            next_data_pos=next_pos,
            remaining_parts=remaining,
            saved_visits=saved_visits,
        )

    def _span_tokens_between(
        self,
        start_pos: tuple[int, int, int],
        end_pos: tuple[int, int, int],
    ) -> tuple[int, int]:
        """Return exact ``(rows, tokens)`` skipped in ``self.manifest`` between two ``(visit, tile_part, sample)`` positions."""
        v0, p0, s0 = int(start_pos[0]), int(start_pos[1]), int(start_pos[2])
        v1, p1, s1 = int(end_pos[0]), int(end_pos[1]), int(end_pos[2])
        seq_len = int(self.identity.seq_len)
        if (v1, p1, s1) <= (v0, p0, s0):
            return 0, 0
        n_tiles = len(self._tiles)
        cover_tokens = sum(int(t['token_count']) for t in self._tiles)
        tokens = 0
        if v0 == v1:
            tile = self.manifest.tile(v0)
            if p0 == p1:
                tokens = (s1 - s0) * seq_len
            else:
                tokens = (int(tile['part_tokens'][p0]) - s0 * seq_len)
                for p in range(p0 + 1, p1):
                    tokens += int(tile['part_tokens'][p])
                tokens += s1 * seq_len
            return tokens // seq_len, tokens
        # Remainder of starting tile v0 from (p0, s0) to end of v0.
        t0 = self.manifest.tile(v0)
        tokens += int(t0['part_tokens'][p0]) - s0 * seq_len
        for p in range(p0 + 1, len(t0['part_tokens'])):
            tokens += int(t0['part_tokens'][p])
        # Whole tiles strictly between v0 and v1 (handle full manifest wraps in O(1)).
        middle_tiles = v1 - (v0 + 1)
        if middle_tiles > 0:
            full_wraps, rem_tiles = divmod(middle_tiles, n_tiles)
            tokens += full_wraps * cover_tokens
            cur = v0 + 1 + full_wraps * n_tiles
            for off in range(rem_tiles):
                tokens += int(self.manifest.tile(cur + off)['token_count'])
        # Prefix of destination tile v1 up to (p1, s1).
        t1 = self.manifest.tile(v1)
        for p in range(0, p1):
            tokens += int(t1['part_tokens'][p])
        tokens += s1 * seq_len
        return tokens // seq_len, tokens

    def restore_cursor(
        self,
        data_cursor: dict,
        *,
        replay_parts: bool = False,
        max_resume_gap_tokens: int | None = None,
        tile_dir=None,
    ) -> dict:
        """Restore checkpointed corpus accounting and cursor before the first pull.

        Every saved part is verified against the signed manifest and member table.
        In production under ``LiveGrantSource``, a restarted incarnation cannot read
        a fenced predecessor incarnation's grant tiles (``REFUSED_AUTH``), so
        ``replay_parts=False`` (default) restores local ``batch_seq`` / ``consumed`` /
        ``cursor`` accounting and lets the new incarnation issue a live grant from
        the durable monotonic grant coordinator cursor. On the first live grant
        accepted after restart, an impossible negative gap (grant cursor behind
        the checkpoint) is refused; any forward skip is logged once as
        ``RESUME_DATA_GAP rows=... tokens=... exceeded_soft_bound=0|1`` (never
        refusing when the soft bound ``max_resume_gap_tokens`` is exceeded), and
        recorded in local abandoned-token accounting (while the grant
        coordinator's ``served`` clock already accounts for every issued grant).
        Setting ``replay_parts=True`` replays the saved parts directly when the
        source permits it.
        """
        require(type(data_cursor) is dict, D.REFUSED_BINDING, 'data_cursor must be a mapping')
        require(self._batch_seq == 0 and self._outstanding is None and self._part is None,
                D.REFUSED_STATE, 'cannot restore data_cursor on an active stream')
        self.cancel_prefetch(shutdown=False)
        batch_seq = int(data_cursor.get('batch_seq', 0))
        accounted = int(data_cursor.get('accounted_through', batch_seq))
        require(batch_seq >= 0 and accounted >= 0 and accounted <= batch_seq,
                D.REFUSED_STATE, 'invalid checkpoint batch_seq/accounted_through')
        self._batch_seq = batch_seq
        self._accounted_through = accounted
        consumed = data_cursor.get('consumed')
        if type(consumed) is dict:
            self.consumed.input = int(consumed.get('input', 0))
            self.consumed.unmasked = int(consumed.get('unmasked', 0))
            self.consumed.abandoned = int(consumed.get('abandoned', 0))
        cur = data_cursor.get('cursor')
        if type(cur) in (list, tuple) and len(cur) == 2:
            self._cursor = (int(cur[0]), int(cur[1]))
        restored_parts = deque()
        for entry in (data_cursor.get('remaining_parts') or ()):
            require(type(entry) is dict, D.REFUSED_BINDING, 'invalid remaining_parts entry')
            visit = int(entry['visit'])
            tile_part = int(entry['tile_part'])
            tokens = int(entry['tokens'])
            start_sample = int(entry.get('start_sample', 0))
            n_samples = int(entry['n_samples'])
            tile = self.manifest.tile(visit)
            require(0 <= tile_part < len(tile['part_tokens']), D.REFUSED_DIGEST, 'invalid tile_part')
            require(int(tile['part_tokens'][tile_part]) == tokens, D.REFUSED_DIGEST, 'part tokens mismatch')
            require(tokens // self.identity.seq_len == n_samples and 0 <= start_sample < n_samples,
                    D.REFUSED_DIGEST, 'invalid resumed sample bounds')
            offset = sum(tile['part_tokens'][:tile_part])
            member = self._member_for(visit)
            restored_parts.append(dict(
                range_id=str(entry['range_id']),
                part=int(entry['part']),
                visit=visit,
                tile_part=tile_part,
                tokens=tokens,
                n_samples=n_samples,
                start_sample=start_sample,
                token_offset=offset,
                member=member,
                resumed=True,
            ))
        self._resumed_tile_bytes = {}
        effective_replay = bool(replay_parts)
        if tile_dir is not None and restored_parts:
            from pathlib import Path as _Path
            tdir = _Path(tile_dir)
            if tdir.is_dir():
                allowed = set()
                for entry in restored_parts:
                    v = int(entry['visit'])
                    allowed.add(v)
                    if self._content_index(v) + 1 < entry['member']['tile_end']:
                        allowed.add(v + 1)
                for v in sorted(allowed):
                    f = tdir / f'{v}.u32'
                    if not f.is_file():
                        f = tdir / f'resume_tile_{v}.u32'
                    if f.is_file():
                        tile = self.manifest.tile(v)
                        raw = f.read_bytes()
                        verified = verify_le_u32_tile(tile, raw, vocab=self.identity.vocab)
                        self._resumed_tile_bytes[v] = verified
                if self._resumed_tile_bytes:
                    effective_replay = True
        self._resume_parts = restored_parts if effective_replay else deque()
        replay_parts = effective_replay
        next_pos = None
        if restored_parts:
            first = restored_parts[0]
            next_pos = dict(
                range_id=first['range_id'],
                part=first['part'],
                visit=first['visit'],
                tile_part=first['tile_part'],
                sample=first['start_sample'],
            )
        if not replay_parts:
            if next_pos is not None:
                self._resume_expected_pos = (
                    int(next_pos['visit']),
                    int(next_pos['tile_part']),
                    int(next_pos['sample']),
                )
            elif self._cursor is not None:
                self._resume_expected_pos = (int(self._cursor[0]), int(self._cursor[1]), 0)
            else:
                self._resume_expected_pos = None
            self._max_resume_gap_tokens = (
                int(max_resume_gap_tokens) if max_resume_gap_tokens is not None else None
            )
            self._resume_gap_pending = (self._resume_expected_pos is not None)
        else:
            self._resume_expected_pos = None
            self._max_resume_gap_tokens = None
            self._resume_gap_pending = False
        self.last_resume_data_gap = None
        return dict(
            batch_seq=self._batch_seq,
            accounted_through=self._accounted_through,
            replay_parts=bool(replay_parts),
            remaining_parts_count=len(self._resume_parts),
            saved_remaining_parts_count=len(restored_parts),
            saved_cursor=[int(self._cursor[0]), int(self._cursor[1])] if self._cursor is not None else None,
            next_data_pos=next_pos,
            max_resume_gap_tokens=self._max_resume_gap_tokens,
        )

    def _take_part(self):
        if self._part is not None:
            return self._part
        if self._resume_parts:
            part = self._resume_parts.popleft()
            start_sample = int(part.get('start_sample', 0))
            self._progress[(part['range_id'], part['part'])] = dict(
                trained=start_sample, n_samples=part['n_samples'], reported=False,
                skip_complete=True, last_batch=self._accounted_through, sealed=part['tokens'])
            self._part, self._part_sample = part, start_sample
            return part
        if self._resumed_tile_bytes:
            self._resumed_tile_bytes.clear()
        for _ in range(3):
            if self._iter is None:
                self._open_grant()
            try:
                index, item, tokens = next(self._iter)
            except StopIteration:
                self._iter = None
                continue
            except DynError as exc:
                self._fault = exc
                raise
            try:
                self._check_yielded(index, item, tokens)
            except DynError as exc:
                self._fault = exc
                raise
            spec = self._grant_parts[index]
            tile = self.manifest.tile(spec['tile_index'])
            offset = sum(tile['part_tokens'][:spec['tile_part']])
            member = self._member_for(spec['tile_index'])
            part = dict(range_id=self._grant['range_id'], part=index, visit=spec['tile_index'],
                        tile_part=spec['tile_part'], tokens=tokens, n_samples=tokens // self.identity.seq_len,
                        token_offset=offset, member=member)
            self._progress[(part['range_id'], index)] = dict(
                trained=0, n_samples=part['n_samples'], reported=False, last_batch=0, sealed=tokens)
            self._part, self._part_sample = part, 0
            return part
        raise DynError(D.REFUSED_STATE, 'grant produced no parts')

    def _open_grant(self) -> None:
        grant = None
        with self._client_lock:
            if self._prefetched_grant is not None:
                grant = self._prefetched_grant
                self._prefetched_grant = None
            else:
                try:
                    grant = self.client.issue()
                except DynError as exc:
                    # Ambiguous, lead-blocked, saturated, or deadline-expired allocation
                    # is retried by the next pull. The client keeps pending_issue.
                    # Validation failures below are permanent.
                    if exc.status not in _issue_transient_statuses():
                        self._fault = exc
                    raise
        try:
            self._accept_grant(grant)
        except DynError as exc:
            self._fault = exc
            raise
        self._iter = iter(self.client.parts(grant))
        self._expect_index = 0

    def _accept_grant(self, grant) -> None:
        require(isinstance(grant, dict) and ids.is_hex32(grant.get('range_id', '')), D.REFUSED_BINDING, 'grant')
        if grant['range_id'] in self._seen_ranges or grant['range_id'] in self._retired_ranges:
            raise DynError(D.REFUSED_STATE, 'replayed range')
        held = self.client.state['ranges'].get(grant['range_id'])
        require(held == grant, D.REFUSED_STATE, 'grant is not held')
        parts = self.manifest.parts(grant['visit_interval'])
        require(ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'], D.REFUSED_DIGEST, 'tile parts cid')
        require(sum(part['tokens'] for part in parts) == grant['token_count'] == grant['remaining_tokens']
                and len(parts) == grant['part_count'], D.REFUSED_DIGEST, 'grant token count')
        keys = [(part['tile_index'], part['tile_part']) for part in parts]
        if self._overlaps(keys):
            raise DynError(D.REFUSED_STATE, 'overlapping range')
        require(bool(keys), D.REFUSED_STATE, 'empty grant')
        # This trainer need not cover intervals G already gave to a peer.
        # Keys stay absolute: visit N and visit N + manifest length are
        # different obligations even when they share tile bytes.
        if self._cursor is not None and keys[0] < self._cursor:
            raise DynError(D.REFUSED_STATE, 'grant does not continue')
        if self._resume_gap_pending and self._resume_expected_pos is not None:
            v0, p0, s0 = self._resume_expected_pos
            v1, p1 = int(keys[0][0]), int(keys[0][1])
            if (v1, p1, 0) < (v0, p0, s0):
                raise DynError(
                    D.REFUSED_STATE,
                    f'RESUME_DATA_GAP_NEGATIVE: grant start ({v1},{p1},0) behind checkpoint ({v0},{p0},{s0})',
                )
            gap_rows, gap_tokens = self._span_tokens_between((v0, p0, s0), (v1, p1, 0))
            exceeded_soft_bound = bool(
                self._max_resume_gap_tokens is not None and gap_tokens > self._max_resume_gap_tokens
            )
            if gap_tokens > 0:
                self.consumed.add(gap_tokens, 0, accepted=False)
            served_tok = int(grant.get('issued_clock', 0) or 0)
            self.last_resume_data_gap = dict(
                rows=int(gap_rows),
                tokens=int(gap_tokens),
                from_pos=dict(visit=v0, tile_part=p0, sample=s0),
                to_pos=dict(visit=v1, tile_part=p1, sample=0),
                served_tokens=served_tok,
                max_gap_tokens=self._max_resume_gap_tokens,
                exceeded_soft_bound=exceeded_soft_bound,
                range_id=str(grant['range_id']),
            )
            self._resume_gap_pending = False
            max_gap_str = str(self._max_resume_gap_tokens) if self._max_resume_gap_tokens is not None else 'none'
            exceeded_int = 1 if exceeded_soft_bound else 0
            print(
                f'RESUME_DATA_GAP rows={gap_rows} tokens={gap_tokens} '
                f'exceeded_soft_bound={exceeded_int} '
                f'from_visit={v0} from_part={p0} from_sample={s0} '
                f'to_visit={v1} to_part={p1} to_sample=0 '
                f'served_tokens={served_tok} max_gap_tokens={max_gap_str} '
                f'range_id={grant["range_id"]}',
                flush=True,
            )
        # Retire the previous grant before accepting this one. A full window
        # refuses without forgetting an id or changing the current grant.
        # Completed coordinates behind the cursor do not occupy a slot.
        if self._seen_ranges or self._seen_parts:
            drop = self._droppable_part_keys()
            if (self._range_slots() + len(self._seen_ranges) > _RANGE_JOURNAL
                    or len(self._retired_parts - drop) + len(self._seen_parts) > _RANGE_JOURNAL):
                raise DynError(D.REFUSED_LIMIT, 'range journal full')
            self._forget_retired_parts(drop)
            self._retired_ranges.update(self._seen_ranges)
            for rid in self._seen_ranges:
                self._parts_by_range[rid] = set(self._seen_parts)
            self._retired_parts.update(self._seen_parts)
        self._seen_ranges = {grant['range_id']}
        self._seen_parts = set(keys)
        last_visit, last_part = keys[-1]
        tile = self.manifest.tile(last_visit)
        if last_part + 1 < tile['part_count']:
            self._cursor = (last_visit, last_part + 1)
        else:
            self._cursor = (last_visit + 1, 0)
        self._accepted_ranges.add(grant['range_id'])
        self._accepted_spans.append((keys[0], self._cursor))
        self._grant, self._grant_parts = grant, parts
        if self._pull_tiles is not None:
            self._pull_tiles.clear()

    def _live_range_ids(self):
        """Ranges the client has not authoritatively retired.

        Flush removes a range only after every part is completed and no
        completion is still pending. Until then the id occupies the window.
        """
        state = self.client.state
        live = set(state.get('ranges', ()))
        for row in state.get('pending', ()):
            rid = row.get('range_id') if isinstance(row, dict) else None
            if rid:
                live.add(rid)
        for key in (*state.get('completed', ()), *state.get('started', ())):
            if key:
                live.add(key[0])
        return live

    def _range_slots(self) -> int:
        live = self._live_range_ids()
        return sum(1 for rid in self._retired_ranges
                   if rid not in self._accepted_ranges or rid in live)

    def _droppable_part_keys(self):
        if self._cursor is None:
            return set()
        live = self._live_range_ids()
        drop = set()
        for rid, part_keys in self._parts_by_range.items():
            if rid in self._seen_ranges or rid not in self._accepted_ranges or rid in live:
                continue
            if part_keys and all(key < self._cursor for key in part_keys):
                drop.update(part_keys)
        return drop

    def _forget_retired_parts(self, drop) -> None:
        if not drop:
            return
        self._retired_parts.difference_update(drop)
        for rid in list(self._parts_by_range):
            self._parts_by_range[rid].difference_update(drop)
            if not self._parts_by_range[rid]:
                del self._parts_by_range[rid]

    def _overlaps(self, keys) -> bool:
        if any(key in self._seen_parts or key in self._retired_parts for key in keys):
            return True
        for key in keys:
            for start, end in self._accepted_spans:
                if start <= key < end:
                    return True
        return False

    def _check_yielded(self, index, item, tokens) -> None:
        require(self._grant_parts is not None and type(index) is int
                and index == self._expect_index and 0 <= index < len(self._grant_parts),
                D.REFUSED_STATE, 'reordered part')
        spec = self._grant_parts[index]
        require(item['tile_index'] == spec['tile_index'] and item['tile_part'] == spec['tile_part'],
                D.REFUSED_STATE, 'reordered part')
        require(tokens == spec['tokens'], D.REFUSED_DIGEST, 'part tokens')
        tile = self.manifest.tile(spec['tile_index'])
        require(item.get('cid') == tile['cid'], D.REFUSED_DIGEST, 'part cid')
        self._expect_index = index + 1

    def _content_index(self, visit: int) -> int:
        require(type(visit) is int and visit >= 0, D.REFUSED_STATE, 'visit')
        return visit % self._tile_count

    def _member_for(self, visit: int) -> dict:
        index = self._content_index(visit)
        current = self.member_table.body['members']
        require(len(current) == len(self._members), D.REFUSED_BINDING, 'member metadata changed')
        found = None
        for i, row in enumerate(self._members):
            require(current[i] == row, D.REFUSED_BINDING, 'member metadata changed')
            if row['tile_start'] <= index < row['tile_end']:
                found = row
        if found is None:
            raise DynError(D.REFUSED_BINDING, 'visit has no member')
        return found

    def _token(self, visit: int, index: int) -> int:
        self._content_index(visit)
        require(0 <= index, D.REFUSED_DIGEST, 'token index')
        raw = self._tile(visit)
        require(index * 4 + 4 <= len(raw), D.REFUSED_DIGEST, 'token index')
        return int.from_bytes(raw[index * 4:index * 4 + 4], 'little')

    def _next_prefetch_target(self) -> tuple[int, dict] | None:
        """Identify the exact next tile visit inside the ALREADY-HELD grant
        without mutating any stream cursor, grant, or part accounting."""
        if self._fault is not None or self._stopped:
            return None
        visit: int | None = None
        if self._part is not None and self._part_sample < self._part['n_samples']:
            visit = int(self._part['visit'])
        elif self._resume_parts:
            visit = int(self._resume_parts[0]['visit'])
        elif self._grant_parts is not None and self._expect_index < len(self._grant_parts):
            visit = int(self._grant_parts[self._expect_index]['tile_index'])
        if visit is None:
            return None
        tile = self.manifest.tile(visit)
        self._member_for(visit)
        if tile != self._tiles[self._content_index(visit)]:
            return None
        return visit, tile

    def _next_prefetch_targets(self) -> list[tuple[int, dict]]:
        target = self._next_prefetch_target()
        if target is None:
            return []
        targets = [target]
        if self.batch_rows > 1:
            visit, tile = target
            # If the next multi-row pull can reach the end of ``visit``, it also
            # peeks token 0 of ``visit + 1`` when inside the same member.
            try:
                member = self._member_for(visit)
                if self._content_index(visit) + 1 < member['tile_end']:
                    next_tile = self.manifest.tile(visit + 1)
                    self._member_for(visit + 1)
                    if next_tile == self._tiles[self._content_index(visit + 1)]:
                        targets.append((visit + 1, next_tile))
            except Exception:
                pass
        return targets

    def _grant_prefetch_targets(self, grant: dict) -> list[tuple[int, dict]]:
        """Determine the first tile(s) of a newly pre-issued grant (read-only)."""
        try:
            parts = self.manifest.parts(grant['visit_interval'])
            if not parts:
                return []
            visit = int(parts[0]['tile_index'])
            tile = self.manifest.tile(visit)
            self._member_for(visit)
            if tile != self._tiles[self._content_index(visit)]:
                return []
            targets = [(visit, dict(tile))]
            if self.batch_rows > 1:
                member = self._member_for(visit)
                if self._content_index(visit) + 1 < member['tile_end']:
                    next_tile = self.manifest.tile(visit + 1)
                    self._member_for(visit + 1)
                    if next_tile == self._tiles[self._content_index(visit + 1)]:
                        targets.append((visit + 1, dict(next_tile)))
            return targets
        except Exception:
            return []

    def _can_prefetch_next_grant(self) -> bool:
        if os.environ.get('MESH_GRANT_PREFETCH', '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return False
        if self._fault is not None or self._stopped:
            return False
        if self._grant is None or self._grant_parts is None:
            return False
        if self._part is not None or self._resume_parts or self._expect_index < len(self._grant_parts):
            return False
        max_out = int(self.run_object.get('max_outstanding_ranges', 1) or 1)
        if max_out < 2:
            return False
        state = getattr(self.client, 'state', None)
        if not isinstance(state, dict):
            return False
        if state.get('fence_id') is not None or state.get('pending') or state.get('pending_issue') is not None:
            return False
        if len(state.get('ranges', ())) >= max_out:
            return False
        return True

    def prefetch_next(self) -> bool:
        """Overlap the next sample's authorized tile fetch (and next grant at grant boundaries)
        on a 1-worker thread.

        Intra-grant prefetch is strictly read-only with respect to stream cursors and
        grant accounting. At the final step of a held grant (when ``max_outstanding_ranges >= 2``),
        pre-issues the next grant under ``_client_lock`` (consumed in exact order by the next
        ``_open_grant()``) and prefetches its first tile(s). Failures are discarded without
        latching ``self._fault`` so the training thread falls back to synchronous issue/fetch.
        """
        if os.environ.get('MESH_DATA_PREFETCH', '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return False
        targets = self._next_prefetch_targets()
        if not targets:
            if not self._can_prefetch_next_grant():
                return False
            with self._prefetch_lock:
                if self._stopped or self._fault is not None:
                    return False
                if self._prefetched_grant is not None:
                    return True
                if self._grant_prefetch_fut is not None and not self._grant_prefetch_fut.done():
                    return True
                if self._prefetch_pool is None:
                    self._prefetch_pool = ThreadPoolExecutor(
                        max_workers=2,
                        thread_name_prefix='fleet-prefetch',
                    )
                pool = self._prefetch_pool
                vocab = self.identity.vocab
                src = self.source

                def _prefetch_grant_and_tiles() -> None:
                    grant = None
                    with self._client_lock:
                        if self._stopped or self._fault is not None or self._prefetched_grant is not None:
                            return
                        state = getattr(self.client, 'state', None)
                        max_out = int(self.run_object.get('max_outstanding_ranges', 1) or 1)
                        if (
                            not isinstance(state, dict)
                            or state.get('fence_id') is not None
                            or state.get('pending')
                            or state.get('pending_issue') is not None
                            or len(state.get('ranges', ())) >= max_out
                        ):
                            return
                        try:
                            grant = self.client.issue()
                        except Exception:
                            return
                        self._prefetched_grant = grant
                    grant_targets = self._grant_prefetch_targets(grant)
                    if not grant_targets:
                        return
                    tile_jobs: list[tuple[tuple[int, bytes, int], dict, Future]] = []
                    with self._prefetch_lock:
                        if self._stopped or self._fault is not None:
                            return
                        for v, t in grant_targets:
                            key = (int(v), bytes(t['cid']), int(t['token_count']))
                            if key in self._prefetch_futs:
                                continue
                            tile_fut: Future = Future()
                            self._prefetch_futs[key] = tile_fut
                            tile_jobs.append((key, t, tile_fut))
                        if tile_jobs:
                            self._prefetch_key = tile_jobs[0][0]
                            self._prefetch_fut = tile_jobs[0][2]

                    def _fetch_into(key, tile_copy, tile_fut) -> None:
                        if self._stopped or self._fault is not None:
                            if not tile_fut.done():
                                tile_fut.set_result(None)
                            return
                        _v, cid_bytes, tc = key
                        try:
                            raw = src(cid_bytes, tc)
                            verified = verify_le_u32_tile(tile_copy, raw, vocab=vocab)
                            if not tile_fut.done():
                                tile_fut.set_result(verified)
                        except Exception:
                            if not tile_fut.done():
                                tile_fut.set_result(None)

                    # Run extra tile fetches concurrently on the second pool worker,
                    # and execute the first tile fetch inline on this worker so both
                    # overlap without deadlocking a 2-worker pool.
                    for key, tile_copy, tile_fut in tile_jobs[1:]:
                        try:
                            pool.submit(_fetch_into, key, tile_copy, tile_fut)
                        except Exception:
                            if not tile_fut.done():
                                tile_fut.set_result(None)
                    if tile_jobs:
                        _fetch_into(*tile_jobs[0])

                self._grant_prefetch_fut = pool.submit(_prefetch_grant_and_tiles)
            return True
        desired = [
            ((int(v), bytes(t['cid']), int(t['token_count'])), dict(t))
            for v, t in targets
        ]
        desired_keys = {k for k, _ in desired}
        with self._prefetch_lock:
            if self._stopped or self._fault is not None:
                return False
            # Cancel any stale prefetches not in the desired target set.
            for stale_key in list(self._prefetch_futs):
                if stale_key not in desired_keys:
                    stale_fut = self._prefetch_futs.pop(stale_key)
                    if stale_fut is not None:
                        stale_fut.cancel()
            if self._prefetch_pool is None:
                self._prefetch_pool = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix='fleet-prefetch',
                )
            vocab = self.identity.vocab
            src = self.source
            for key, tile_copy in desired:
                if key in self._prefetch_futs:
                    continue
                _visit, cid_bytes, token_count = key

                def _fetch_one(_cid=cid_bytes, _tc=token_count, _tile=tile_copy) -> bytes | None:
                    try:
                        raw = src(_cid, _tc)
                        return verify_le_u32_tile(_tile, raw, vocab=vocab)
                    except Exception:
                        return None

                self._prefetch_futs[key] = self._prefetch_pool.submit(_fetch_one)
            primary_key = desired[0][0]
            self._prefetch_key = primary_key
            self._prefetch_fut = self._prefetch_futs.get(primary_key)
        return True

    def cancel_prefetch(self, *, shutdown: bool = False) -> None:
        with self._prefetch_lock:
            futs = list(self._prefetch_futs.values())
            self._prefetch_futs.clear()
            self._prefetch_fut = None
            self._prefetch_key = None
            grant_fut = self._grant_prefetch_fut
            self._grant_prefetch_fut = None
            pool = self._prefetch_pool if shutdown else None
            if shutdown:
                self._prefetch_pool = None
        if grant_fut is not None:
            grant_fut.cancel()
        for fut in futs:
            if fut is not None:
                fut.cancel()
        if pool is not None:
            pool.shutdown(wait=False)

    def _take_prefetched(self, visit: int, cid: bytes, token_count: int) -> bytes | None:
        key = (int(visit), bytes(cid), int(token_count))
        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(key, None)
            if self._prefetch_key == key:
                self._prefetch_key = None
                self._prefetch_fut = None
        if fut is None:
            return None
        try:
            return fut.result()
        except Exception:
            return None

    def _tile(self, visit: int) -> bytes:
        tile = self.manifest.tile(visit)
        self._member_for(visit)
        require(tile == self._tiles[self._content_index(visit)],
                D.REFUSED_BINDING, 'tile metadata changed')
        if self._part is not None and self._part.get('resumed') and visit in self._resumed_tile_bytes:
            return verify_le_u32_tile(tile, self._resumed_tile_bytes[visit], vocab=self.identity.vocab)
        cid = tile['cid']
        pull_grant_id = str(self._grant['range_id']) if self._grant is not None else ''
        pull_key = (pull_grant_id, int(visit), bytes(cid), int(tile['token_count']))
        if self._pull_tiles is not None and pull_key in self._pull_tiles:
            return self._pull_tiles[pull_key]
        cached = self._cache.get(cid)
        if cached is not None and not self._production_source:
            # A CID can occur in several manifest entries. Authentic bytes in
            # the cache do not establish the next entry's declared length.
            verified = verify_le_u32_tile(tile, cached, vocab=self.identity.vocab)
            self._cache.move_to_end(cid)
            if self._pull_tiles is not None:
                self._pull_tiles[pull_key] = verified
            return verified
        # A production memory hit authenticates content, never the current
        # grant. Re-enter the relay source even for cached CIDs. The participant
        # source must likewise avoid using its CID cache as read authorization.
        # One sample may also need the next tile's first token. Nothing else is fetched.
        while len(self._cache) >= 1 + self.read_ahead:
            self._cache.popitem(last=False)
        verified = self._take_prefetched(visit, cid, int(tile['token_count']))
        if verified is None:
            raw = self.source(cid, tile['token_count'])
            self.fetches.append(bytes(cid))
            del self.fetches[:-_FETCH_HISTORY]
            self._fetch_count += 1
            verified = verify_le_u32_tile(tile, raw, vocab=self.identity.vocab)
        else:
            self.fetches.append(bytes(cid))
            del self.fetches[:-_FETCH_HISTORY]
            self._fetch_count += 1
        self._cache[cid] = verified
        if self._pull_tiles is not None:
            self._pull_tiles[pull_key] = verified
        self.max_resident_bytes = max(self.max_resident_bytes, self.resident_bytes)
        return verified

    def _pack(self, rows) -> TokenBatch:
        seq = self.identity.seq_len
        count = len(rows)
        row_bytes = seq * 4
        inputs, targets, mask = bytearray(count * row_bytes), bytearray(count * row_bytes), bytearray(count * seq)
        actual = 0
        order, samples = [], {}
        for row, (ins, tgt, bits, part) in enumerate(rows):
            if isinstance(ins, (bytes, bytearray, memoryview)) and isinstance(tgt, (bytes, bytearray, memoryview)):
                off = row * row_bytes
                inputs[off:off + row_bytes] = ins
                targets[off:off + row_bytes] = tgt
                moff = row * seq
                if isinstance(bits, (bytes, bytearray)):
                    mask[moff:moff + seq] = bits
                    actual += bits.count(1)
                else:
                    mask[moff:moff + seq] = bytes(bits)
                    actual += sum(bits)
            else:
                for i in range(seq):
                    at = row * seq + i
                    struct.pack_into('<I', inputs, at * 4, ins[i])
                    struct.pack_into('<I', targets, at * 4, tgt[i])
                    mask[at] = bits[i]
                    actual += bits[i]
            key = (part['range_id'], part['part'], part['tokens'])
            if key not in samples:
                order.append(key)
                samples[key] = 0
            samples[key] += 1
        self._batch_seq += 1
        slot = self.batch_rows * seq
        require(actual <= count * seq <= slot, D.REFUSED_STATE, 'batch actual count')
        return TokenBatch(
            batch_id=self._batch_seq, inputs=bytes(inputs), targets=bytes(targets), mask=bytes(mask),
            rows=count, seq_len=seq, input_tokens=count * seq, actual_tokens=actual, slot_capacity=slot,
            parts=tuple((*key, samples[key]) for key in order),
            tokenizer=self.identity.tokenizer, vocab=self.identity.vocab)
