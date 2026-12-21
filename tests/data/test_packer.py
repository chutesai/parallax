"""The validator's packing rule against the stream's own (`CanonFleetStream._pack_one_batch`), and the
learner's log of what it trained (mesh/guards/spot_span.py).

The stream method is run itself (on a stream object that was never started: its block supply is replaced by
blocks held in memory); nothing of it is copied here. For random grants (parts of uneven sizes, documents of
random lengths, grants that end mid row, a tiny last part) every batch the stream packs must be rebuilt,
byte for byte with its document lengths, from the span the learner's log signs for ANY window of steps.

Before the fix (the parent commit): nothing records which batches a window trained on
(an unpublished measurement).
"""
from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from mesh.data.canon_stream import PRODUCTION_EOS, CanonFleetStream, _FetchedBlock


def _stream(grants: list[tuple[str, list[np.ndarray]]], rows: int, seq: int) -> CanonFleetStream:
    s = CanonFleetStream.__new__(CanonFleetStream)
    s.batch_rows, s.seq_len = rows, seq
    s._cur_block, s._cur_tok_off = None, 0
    s._batch_seq = 0
    s._metrics_lock = threading.Lock()
    s._token_pos = 0
    s._served_tokens = 0
    s.identity = SimpleNamespace(tokenizer="t", vocab=512)
    s.pid, s.inc = "p" * 32, 1
    s._manifest = {"revision": 1}
    s._part_queue = deque()
    for rid, parts in grants:
        for i, toks in enumerate(parts):
            s._part_queue.append({"range_id": rid, "part": i, "tokens": int(toks.size), "arr": toks})

    def next_block(*, required_range_id=None):
        if not s._part_queue:
            return None
        u = s._part_queue.popleft()
        return _FetchedBlock(range_id=u["range_id"], part_idx=u["part"], part_tokens=u["tokens"], member="m", plan_domain="d", epoch=0, rank=u["part"],
                             block_idx=u["part"], tokens=u["arr"], doc_boundaries=[], fetch_s=0.0, wire_bytes=0, url_used=""), 0

    s._next_verified_block = next_block
    return s


def _grant(rng: np.random.Generator, n_parts: int, lo: int, hi: int) -> list[np.ndarray]:
    parts = []
    for _ in range(n_parts):
        n = int(rng.integers(lo, hi))
        toks = rng.integers(10, 500, size=n).astype("<u4")
        for cut in rng.integers(0, n, size=max(1, n // 97)):        # documents: an end-of-text token here and there
            toks[int(cut)] = PRODUCTION_EOS
        toks[-1] = PRODUCTION_EOS
        parts.append(toks)
    return parts


@pytest.mark.parametrize("seed,rows,seq", [(1, 2, 64), (2, 4, 128), (3, 8, 96), (4, 1, 33), (5, 3, 257)])
def test_every_window_the_stream_packs_is_rebuilt_from_its_signed_span(seed: int, rows: int, seq: int) -> None:
    from mesh.guards import spot_span as SP

    rng = np.random.default_rng(seed)
    grants = []
    for g in range(6):
        parts = _grant(rng, int(rng.integers(1, 5)), 40, rows * seq * 3)
        if g == 3:
            parts.append(np.array([7, PRODUCTION_EOS], dtype="<u4"))      # a part of two tokens
        if g == 4:
            parts.append(np.array([PRODUCTION_EOS], dtype="<u4"))         # a part of one token: skipped by the rule
        grants.append((f"{g:032x}", parts))
    by_id = dict(grants)
    stream = _stream(grants, rows, seq)
    log = SP.SpanLog()
    preps = []
    step = 100
    while True:
        prep = stream._pack_one_batch()
        if prep is None:
            break
        preps.append(prep)
        log.note_batch(prep, batch_rows=rows)
        step += 1
        log.note_step(step)
    assert len(preps) >= 12 and sum(int(p.size) for _r, ps in grants for p in ps) > 0
    seen_multi_grant = False
    for end in range(len(preps), 0, -1):
        for n in (1, 2, 5, min(end, 9)):
            if n > end:
                continue
            span = log.span(n, end_step=100 + end)
            assert span is not None and span.steps == n and span.start_step == 100 + end - n + 1
            again = SP.decode(span.encode())
            assert again == span
            seen_multi_grant |= len(span.entries) > 1
            got = SP.pack_span(again, lambda rid: by_id[rid])
            want = preps[end - n:end]
            assert len(got) == len(want)
            for g, w in zip(got, want):
                assert g.inputs.tobytes() == w.batch.inputs and g.targets.tobytes() == w.batch.targets and g.mask.tobytes() == w.batch.mask
                assert g.inputs.shape == (w.batch.rows, seq) and g.doc_lengths == w.doc_lengths
    assert seen_multi_grant


def test_a_span_that_names_other_tokens_than_it_digests_is_told_apart() -> None:
    from mesh.guards import spot_span as SP

    rng = np.random.default_rng(9)
    grants = [(f"{g:032x}", _grant(rng, 3, 300, 900)) for g in range(2)]
    by_id = dict(grants)
    stream = _stream(grants, 2, 64)
    log = SP.SpanLog()
    for step in range(1, 9):
        log.note_batch(stream._pack_one_batch(), batch_rows=2)
        log.note_step(step)
    honest = log.span(4, end_step=4)
    later = log.span(4, end_step=8)
    assert len(SP.pack_span(honest, lambda rid: by_id[rid])) == 4
    # the digest of one window on the cursors of another: the tokens it names are not the tokens it digests
    forged = SP.Span(honest.start_step, honest.steps, honest.rows, honest.seq, later.digest, honest.entries)
    with pytest.raises(SP.SpanError, match="span_tokens_differ:digest"):
        SP.pack_span(forged, lambda rid: by_id[rid])
    # an end cursor the packing does not reach
    e = honest.entries[0]
    moved = SP.Span(honest.start_step, honest.steps, honest.rows, honest.seq, honest.digest,
                    (SP.Entry(e.range_id, e.part, e.off, e.end_part, e.end_off + 1, e.batches),) + honest.entries[1:])
    with pytest.raises(SP.SpanError, match="span_tokens_differ:end_cursor"):
        SP.pack_span(moved, lambda rid: by_id[rid])
    # more batches than the grant holds
    with pytest.raises(SP.SpanError, match="span_runs_past_the_grant"):
        SP.pack_from(by_id[e.range_id], (0, 0), rows=2, seq=64, batches=10_000)


def test_a_batch_that_jumped_over_a_part_of_its_grant_has_no_span() -> None:
    """After a restart inside a grant the stream skips the parts it already trained: the validator's
    packing (parts in order from the cursor) would rebuild other tokens, so such a window signs nothing."""
    from mesh.guards import spot_span as SP

    rng = np.random.default_rng(11)
    parts = _grant(rng, 4, 200, 260)
    stream = _stream([("bb" * 16, parts)], 2, 64)
    del stream._part_queue[1]                        # part 1 is not served (trained before a restart)
    log = SP.SpanLog()
    refs = []
    for step in range(1, 7):
        prep = stream._pack_one_batch()
        if prep is None:
            break
        refs.append(SP.batch_ref(prep, batch_rows=2))
        log.note_batch(prep, batch_rows=2)
        log.note_step(step)
    assert any(r is None for r in refs) and any(r is not None for r in refs)
    jumped = refs.index(None) + 1
    assert log.span(1, end_step=jumped) is None
    if jumped > 1:
        assert log.span(1, end_step=jumped - 1) is not None      # the batches before the jump are still named


def test_a_window_with_a_step_the_log_did_not_see_has_no_span() -> None:
    from mesh.guards import spot_span as SP

    rng = np.random.default_rng(3)
    stream = _stream([("aa" * 16, _grant(rng, 4, 500, 900))], 2, 64)
    log = SP.SpanLog()
    for step in (1, 2, 3, 5, 6):                     # step 4 trained nothing the log saw
        log.note_batch(stream._pack_one_batch(), batch_rows=2)
        log.note_step(step)
    assert log.span(2, end_step=6) is not None
    assert log.span(3, end_step=6) is None           # crosses the gap
    assert log.span(9, end_step=6) is None           # longer than what is remembered
    assert log.envelope_fields(3, end_step=6) == {}
    log.note_step(7)                                 # a step without a batch
    assert log.span(1, end_step=7) is None
