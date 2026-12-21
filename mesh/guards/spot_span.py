"""The signed data span of a trunk offer (sealed `update_guards.spot_data_span`).

Why. The grant an offer cites (`mesh/guards/grant_citation.py`, `cite`) is the oldest completed grant the
learner has not cited on that fragment: it accounts for work, it does not say which tokens trained the
window. So nobody but the learner could replay a window. With the sealed key every trunk offer of a learner
carries, inside the scalars it signs (`Envelope.data_span`, `trunk_auth._submit_scalars_digest`), the exact
batches its window trained on:

    {"v": 1,
     "s": <the learner's step number of the window's first step>,
     "n": <steps of the window>,
     "r": <rows of a batch>, "q": <tokens of a row>,
     "d": <32 hex: SHA-256 over the per batch SHA-256 of (inputs, targets, mask), first 16 bytes>,
     "e": [[<grant range id>, <part>, <offset>, <end part>, <end offset>, <batches>], ...],
     "a": [<fragment>, <record version>, ...],            only on an audit window (mesh/guards/spot_audit.py)
     "l": [[<16 hex: a float64>, <steps>], ...]}          only beside "a": the learning rate the learner applied at
                                                          each step of the window, as runs of equal rates (the
                                                          production rate reads the fleet's committed token clock,
                                                          which no record holds per step; the validator refuses a
                                                          rate above the sealed peak and replays with these)

One entry is a run of consecutive batches of ONE grant: the stream's cursor before the first batch (part of
the grant, token offset inside that part's block as the stream holds it, i.e. after the keyed rotation of
its documents) and the cursor after the last. A batch never mixes grants (`CanonFleetStream._pack_one_batch`).
The text is canonical JSON (sorted keys, no spaces); a home refuses any other spelling.

Bound to the grant chain: a range id is the data authority's id of a grant record it signed for ONE
participant, naming the member, the epoch, the block indices and the tokens of every part; blocks are
verified against the signed manifest when they are fetched. So (range id, part, offset) names tokens that
only the data authority chose.

What each side does:

* learner (`SpanLog`): the stream reports every trained batch (`note_trained`), the trunk learner reports
  every optimizer step (`note_step`); an offer built at a boundary takes the batches of its last `c_steps`
  steps (`envelope_fields`). Nothing else changes in the step path.
* home (`SpanScope`, called by the update guard): refuses an offer without a span (retryably), with a span
  that is not canonical, that names a grant not issued to the offer's author, that leaves the grant's
  tokens, that overlaps a span the same author already had merged on that fragment, or whose batches are
  fewer than the steps the offer claims.
* validator (`pack_span`): rebuilds the window's batches from the grant's verified blocks with the packing
  rule of the stream (`pack_from`, a transcription of `_pack_one_batch` that a test holds against the
  stream itself) and requires the signed digest and the signed end cursors: a learner that signed a span
  whose tokens are not the ones it names is a mismatch, whatever its update looks like.

No torch here. numpy only inside the packer and the digest.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SPAN_VERSION = 1
# A grant may be as small as one block, i.e. one or two batches (measured in the production-shape kit: a
# window of 21 steps named 11 grants), so a window of H steps and the longer ones a blocked boundary makes
# need room: as many entries as an offer may cite grants.
SPAN_MAX_ENTRIES = 64
SPAN_MAX_CHARS = 6144
SPAN_MAX_CHARS_CHAINED = 32768   # a span that carries a continuation segment ("c": mesh/guards/spot_chain.py)
SPAN_MAX_STEPS = 4096
SPAN_MAX_RATES = 32          # runs of equal learning rates on an audit window (a constant rate is one run)
_HEX = frozenset("0123456789abcdef")
_LOG_STEPS = 1024            # steps a learner remembers (a window is H steps; blocked boundaries make it longer)


class SpanError(ValueError):
    """A span that is not well formed (the message is the refusal's reason)."""


# ----------------------------------------------------------------------------------------------------
# the wire form
# ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Entry:
    range_id: str
    part: int
    off: int
    end_part: int
    end_off: int
    batches: int

    def as_list(self) -> list:
        return [self.range_id, int(self.part), int(self.off), int(self.end_part), int(self.end_off), int(self.batches)]


@dataclass(frozen=True)
class Span:
    start_step: int
    steps: int
    rows: int
    seq: int
    digest: str
    entries: tuple[Entry, ...]
    audit: tuple[int, ...] | None = None
    rates: tuple[tuple[str, int], ...] | None = None        # ((float64 bits as 16 hex, steps), ...): only beside `audit`
    chain: Any = None                                       # sealed spot_continuation: the journal segment (a dict; spot_chain.validate)

    @property
    def batches(self) -> int:
        return sum(e.batches for e in self.entries)

    def to_doc(self) -> dict:
        doc: dict[str, Any] = {"v": SPAN_VERSION, "s": int(self.start_step), "n": int(self.steps), "r": int(self.rows),
                               "q": int(self.seq), "d": self.digest, "e": [e.as_list() for e in self.entries]}
        if self.audit is not None:
            doc["a"] = [int(x) for x in self.audit]
        if self.rates is not None:
            doc["l"] = [[str(b), int(n)] for b, n in self.rates]
        if self.chain is not None:
            doc["c"] = self.chain
        return doc

    def encode(self) -> str:
        return json.dumps(self.to_doc(), sort_keys=True, separators=(",", ":"))


def _uint(x: Any, what: str, *, lo: int = 0, hi: int = 2 ** 53) -> int:
    if type(x) is not int or not (lo <= x <= hi):
        raise SpanError(f"span_malformed:{what}")
    return x


def decode(text: Any) -> Span:
    """The span of an envelope's `data_span` text. Strict: canonical spelling, bounded, every number an
    integer in range. Raises `SpanError`."""
    if not isinstance(text, str) or not text or len(text) > (SPAN_MAX_CHARS_CHAINED if (isinstance(text, str) and '"c":{' in text) else SPAN_MAX_CHARS):
        raise SpanError("span_malformed:text")
    try:
        doc = json.loads(text)
    except Exception:
        raise SpanError("span_malformed:json") from None
    if not isinstance(doc, dict) or not set(doc) <= {"v", "s", "n", "r", "q", "d", "e", "a", "l", "c"} or \
            not {"v", "s", "n", "r", "q", "d", "e"} <= set(doc):
        raise SpanError("span_malformed:fields")
    if doc["v"] != SPAN_VERSION or type(doc["v"]) is not int:
        raise SpanError("span_malformed:version")
    dig = doc["d"]
    if not isinstance(dig, str) or len(dig) != 32 or not set(dig) <= _HEX:
        raise SpanError("span_malformed:digest")
    raw = doc["e"]
    if not isinstance(raw, list) or not (1 <= len(raw) <= SPAN_MAX_ENTRIES):
        raise SpanError("span_malformed:entries")
    entries = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 6:
            raise SpanError("span_malformed:entry")
        rid = row[0]
        if not isinstance(rid, str) or not (1 <= len(rid) <= 64) or not set(rid) <= _HEX:
            raise SpanError("span_malformed:range_id")
        e = Entry(rid, _uint(row[1], "part", hi=1 << 20), _uint(row[2], "off", hi=1 << 40),
                  _uint(row[3], "end_part", hi=1 << 20), _uint(row[4], "end_off", hi=1 << 40),
                  _uint(row[5], "batches", lo=1, hi=SPAN_MAX_STEPS))
        if (e.end_part, e.end_off) <= (e.part, e.off):
            raise SpanError("span_malformed:empty_entry")
        entries.append(e)
    audit = None
    if "a" in doc:
        a = doc["a"]
        if not isinstance(a, list) or not (2 <= len(a) <= 8):
            raise SpanError("span_malformed:audit")
        # [the fragment whose record selected the window, that record's version, then whatever scalars the
        #  audit rule signs beside them (mesh/guards/spot_audit.py says which)]
        audit = (_uint(a[0], "audit_fragment", hi=1 << 20), _uint(a[1], "audit_version")) + tuple(_uint(x, "audit_scalar") for x in a[2:])
    rates = None
    if "l" in doc:
        raw_l = doc["l"]
        if audit is None or not isinstance(raw_l, list) or not (1 <= len(raw_l) <= SPAN_MAX_RATES):
            raise SpanError("span_malformed:rates")
        got_l = []
        for row in raw_l:
            if not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str) or len(row[0]) != 16 or not set(row[0]) <= _HEX:
                raise SpanError("span_malformed:rate")
            got_l.append((row[0], _uint(row[1], "rate_steps", lo=1, hi=SPAN_MAX_STEPS)))
        rates = tuple(got_l)
        if sum(n for _b, n in rates) != doc["n"]:
            raise SpanError("span_malformed:rates_do_not_cover_the_steps")
    chain = None
    if "c" in doc:
        from mesh.guards.spot_chain import ChainError, validate as _validate_chain
        try:
            chain = _validate_chain(doc["c"])
        except ChainError as exc:
            raise SpanError(f"span_malformed:chain:{exc}") from None
    span = Span(start_step=_uint(doc["s"], "start_step"), steps=_uint(doc["n"], "steps", lo=1, hi=SPAN_MAX_STEPS),
                rows=_uint(doc["r"], "rows", lo=1, hi=1 << 16), seq=_uint(doc["q"], "seq", lo=1, hi=1 << 24),
                digest=dig, entries=tuple(entries), audit=audit, rates=rates, chain=chain)
    if span.encode() != text:
        raise SpanError("span_malformed:not_canonical")
    return span


def validate_wire(text: Any) -> str:
    """For `Envelope.__post_init__`: "" stays "", anything else must decode."""
    if text == "" or text is None:
        return ""
    decode(text)
    return text


def span_of(env: Any) -> Span | None:
    text = getattr(env, "data_span", "") or ""
    return decode(text) if text else None


def batch_digest(inputs: bytes, targets: bytes, mask: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(inputs)
    h.update(targets)
    h.update(mask)
    return h.digest()


def window_digest(batch_digests: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for d in batch_digests:
        h.update(d)
    return h.digest()[:16].hex()


# ----------------------------------------------------------------------------------------------------
# learner side
# ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BatchRef:
    range_id: str
    part: int
    off: int
    end_part: int
    end_off: int
    rows: int               # the stream's configured rows of a batch (a grant's last batch may hold fewer)
    seq: int
    digest: bytes


def batch_ref(prep: Any, *, batch_rows: int | None = None) -> BatchRef | None:
    """What the stream knows about one packed batch (`canon_stream._PreparedBatch`): where it starts in its
    grant, where the cursor stands after it, and the digest of its bytes. None: not a batch of one grant
    with a known origin (then the window has no span)."""
    batch = prep.batch
    origins = getattr(prep, "row_origins", None) or ()
    if not origins:
        return None
    first = origins[0]
    rid = str(first.get("range_id") or "")
    if not rid:
        return None
    cur = getattr(prep, "cursor_after", None) or {}
    done = [c for c in (getattr(prep, "part_completions", None) or ()) if str(c[0]) == rid]
    if cur.get("block_idx") is not None and str(cur.get("range_id") or "") == rid:
        end = (int(cur["part_idx"]), int(cur["token_offset"]))
    elif done:
        end = (max(int(c[1]) for c in done) + 1, 0)       # the batch ended on a block boundary
    else:
        return None
    # The validator repacks from the start cursor through the grant's parts IN ORDER. A batch that jumped
    # over a part (a part trained before a restart, a block reported corrupt, a range the authority took
    # back) cannot be rebuilt that way: such a batch has no reference and its window no span.
    touched = sorted({int(p[1]) for p in (getattr(batch, "parts", None) or ()) if str(p[0]) == rid and int(p[1]) >= int(first["part"])}
                     | {int(c[1]) for c in done if int(c[1]) >= int(first["part"])})      # (a part of one token is completed without a row)
    if not touched:
        return None
    if touched != list(range(int(first["part"]), int(first["part"]) + len(touched))) or end[0] not in (touched[-1], touched[-1] + 1):
        return None
    return BatchRef(range_id=rid, part=int(first["part"]), off=int(first["tok_start"]), end_part=end[0], end_off=end[1],
                    rows=int(batch_rows if batch_rows is not None else batch.rows), seq=int(batch.seq_len),
                    digest=batch_digest(batch.inputs, batch.targets, batch.mask))


class SpanLog:
    """The batches of a learner's last steps (one per learner incarnation, shared by the stream and the
    trunk learner the way the citation ledger is). Trainer thread writes; the offer worker reads."""

    def __init__(self, *, max_steps: int = _LOG_STEPS) -> None:
        self._lock = threading.Lock()
        self._pending: list[BatchRef | None] = []                    # trained since the last optimizer step
        self._steps: "deque[tuple[int, tuple[BatchRef | None, ...]]]" = deque(maxlen=int(max_steps))
        self.audit: tuple[int, int] | None = None                    # set by the audit rule while an audit window is open
        self.stats = {"batches": 0, "steps": 0, "spans": 0, "no_span": 0}

    def note_batch(self, prep: Any, *, batch_rows: int | None = None) -> None:
        try:
            ref = batch_ref(prep, batch_rows=batch_rows)
        except Exception:  # noqa: BLE001 - a span that cannot be built is an offer without one, never a dead step
            ref = None
        with self._lock:
            self._pending.append(ref)
            self.stats["batches"] += 1

    def note_step(self, step: int) -> None:
        with self._lock:
            self._steps.append((int(step), tuple(self._pending)))
            self._pending = []
            self.stats["steps"] += 1

    def span(self, c_steps: int, *, end_step: int | None = None, audit: tuple[int, ...] | None = None,
             rates: tuple[tuple[str, int], ...] | None = None, chain: Any = None) -> Span | None:
        """The span of the window of `c_steps` steps that ends at step `end_step` (None: the newest step).
        An offer is encoded on another thread after its boundary: the boundary's step is what counts."""
        n = int(c_steps)
        with self._lock:
            held = list(self._steps)
        if end_step is not None:
            while held and held[-1][0] > int(end_step):
                held.pop()
        if n < 1 or n > len(held):
            with self._lock:
                self.stats["no_span"] += 1
            return None
        window = held[-n:]
        refs: list[BatchRef] = []
        for _step, got in window:
            if not got or any(r is None for r in got):
                with self._lock:
                    self.stats["no_span"] += 1
                return None
            refs.extend(got)          # type: ignore[arg-type]
        steps = [s for s, _ in window]
        if steps != list(range(steps[0], steps[0] + n)):
            with self._lock:
                self.stats["no_span"] += 1
            return None
        rows, seq = refs[0].rows, refs[0].seq
        if any(r.rows != rows or r.seq != seq for r in refs):
            with self._lock:
                self.stats["no_span"] += 1
            return None
        entries: list[Entry] = []
        for r in refs:
            last = entries[-1] if entries else None
            if last is not None and last.range_id == r.range_id and (last.end_part, last.end_off) == (r.part, r.off):
                entries[-1] = Entry(last.range_id, last.part, last.off, r.end_part, r.end_off, last.batches + 1)
            else:
                entries.append(Entry(r.range_id, r.part, r.off, r.end_part, r.end_off, 1))
        if len(entries) > SPAN_MAX_ENTRIES:
            with self._lock:
                self.stats["no_span"] += 1
            return None
        with self._lock:
            self.stats["spans"] += 1
        return Span(start_step=steps[0], steps=n, rows=rows, seq=seq, digest=window_digest([r.digest for r in refs]),
                    entries=tuple(entries), audit=audit if audit is not None else self.audit,
                    rates=(rates if (audit is not None or self.audit is not None) else None), chain=chain)

    def step_digests(self, first: int, last: int) -> dict[int, str] | None:
        """step -> 32 hex over the batch digests of that step, for every step of [first, last]; None when a
        step or a batch of it is not held (the continuation journal reads it: mesh/guards/spot_chain.py)."""
        with self._lock:
            held = {int(s): got for s, got in self._steps}
        out: dict[int, str] = {}
        for s in range(int(first), int(last) + 1):
            got = held.get(s)
            if not got or any(r is None for r in got):
                return None
            out[s] = hashlib.sha256(b"".join(r.digest for r in got)).hexdigest()[:32]     # type: ignore[union-attr]
        return out

    def envelope_fields(self, c_steps: int, *, end_step: int | None = None, audit: tuple[int, ...] | None = None,
                        rates: tuple[tuple[str, int], ...] | None = None, chain: Any = None) -> dict[str, Any]:
        """Envelope keyword arguments of one offer: the span text, or nothing when the window has none (the
        home then refuses the offer retryably: an offer without a span earns nothing)."""
        got = self.span(c_steps, end_step=end_step, audit=audit, rates=rates, chain=chain)
        if got is None:
            return {}
        text = got.encode()
        if len(text) > (SPAN_MAX_CHARS_CHAINED if chain is not None else SPAN_MAX_CHARS):          # a home refuses a longer text: an offer without a span earns nothing
            with self._lock:
                self.stats["no_span"] += 1
            return {}
        return {"data_span": text}


_REGISTRY_LOCK = threading.Lock()
_REGISTRY: "OrderedDict[tuple[str, int], SpanLog]" = OrderedDict()


def sealed(run_object: Mapping[str, Any] | None) -> bool:
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object) if run_object is not None else None
    return bool(pol is not None and getattr(pol, "spot_data_span", False))


def log_for(run_object: Mapping[str, Any] | None, participant_id: str, incarnation: int) -> SpanLog | None:
    """The log of one learner incarnation, or None when the run does not seal the span (then the stream
    and the learner do exactly what they did before this module existed)."""
    if not sealed(run_object):
        return None
    key = (str(participant_id), int(incarnation))
    with _REGISTRY_LOCK:
        log = _REGISTRY.get(key)
        if log is None:
            log = _REGISTRY[key] = SpanLog()
            while len(_REGISTRY) > 64:
                _REGISTRY.popitem(last=False)
        return log


def note_trained(stream: Any, prep: Any) -> None:
    """The ONE hook in the stream (`CanonFleetStream.note_trained`): hand the trained batch to the log of
    this learner incarnation, if the run seals the span. No log: one dictionary read."""
    if not _REGISTRY:
        return
    log = _REGISTRY.get((str(getattr(stream, "pid", "")), int(getattr(stream, "inc", 0) or 0)))
    if log is not None:
        log.note_batch(prep, batch_rows=getattr(stream, "batch_rows", None))


def attach_native(adapter: Any, run_object: Mapping[str, Any], participant_id: str, incarnation: int) -> SpanLog | None:
    """The trunk binding's one hook (`mesh/runtime/legacy_trunk_binding.py`). With `spot_data_span` sealed:
    the learner's steps are noted beside the batches the stream reports, and every trunk offer signs its
    span. Key absent: nothing is attached, nothing changes."""
    log = log_for(run_object, participant_id, incarnation)
    learner = getattr(adapter, "learner", None)
    if log is None or learner is None:
        return None
    original = learner.on_step_completed

    def on_step_completed(step, tokens_this_step, step_s=None):  # noqa: ANN001  (trainer thread, after the optimizer step)
        log.note_step(int(step))      # before the boundary this step may capture
        return original(step, tokens_this_step, step_s)

    learner.on_step_completed = on_step_completed
    learner.data_span_log = log
    def data_span_fn(fragment_id, job, pend, *, c_steps=None, c_tokens=None, audit=None, rates=None, chain=None, **_more):  # noqa: ANN001
        """The offer's span, and its claim brought down to the span: an offer never claims more steps than
        the batches it names (steps carried over from windows that were never merged are not in the span)."""
        fields = log.envelope_fields(int(job.c_steps), end_step=int(job.step), audit=audit, rates=rates, chain=chain)
        if fields and c_steps is not None and int(c_steps) > int(job.c_steps):
            fields["c_steps"] = int(job.c_steps)
            if c_tokens is not None:
                fields["c_tokens"] = max(1, int(c_tokens) * int(job.c_steps) // int(c_steps))
        return fields

    learner.data_span_fn = data_span_fn
    return log


# ----------------------------------------------------------------------------------------------------
# the packing rule (validator side)
# ----------------------------------------------------------------------------------------------------

@dataclass
class PackedBatch:
    inputs: Any             # numpy <u4, rows x seq
    targets: Any
    mask: Any               # numpy uint8
    doc_lengths: tuple      # per row: document segment lengths (what the stream hands the document layout)
    start: tuple[int, int]
    end: tuple[int, int]

    def digest(self) -> bytes:
        return batch_digest(self.inputs.tobytes(), self.targets.tobytes(), self.mask.tobytes())


def pack_from(blocks: Sequence[Any], start: tuple[int, int], *, rows: int, seq: int, batches: int, eos: int | None = None) -> list[PackedBatch]:
    """`batches` batches of one grant from the cursor `start` = (part, offset): `blocks[p]` is the 1-D token
    array of part p as the stream holds it (verified, documents rotated). A transcription of
    `CanonFleetStream._pack_one_batch` for one grant; `tests/data/test_packer.py` holds it against
    the stream's own method. Raises `SpanError` when the grant ends before `batches` batches."""
    import numpy as np

    if eos is None:
        from mesh.data.canon_stream import PRODUCTION_EOS as eos            # type: ignore[no-redef]
    n_parts = len(blocks)
    part, off = int(start[0]), int(start[1])
    if not (0 <= part < n_parts) or off < 0:
        raise SpanError("span_cursor_outside_the_grant")
    held = True
    out: list[PackedBatch] = []
    for _ in range(int(batches)):
        inp = np.full((rows, seq), eos, dtype="<u4")
        tgt = np.full((rows, seq), eos, dtype="<u4")
        msk = np.zeros((rows, seq), dtype=np.uint8)
        doc_lengths: list[tuple[int, ...]] = []
        b_start = (part, off) if held else (part, 0)
        filled = 0
        for r in range(rows):
            pos = 0
            lens: list[int] = []
            while pos < seq:
                if not held:
                    if part >= n_parts:
                        break
                    held, off = True, 0
                tokens = blocks[part]
                total = int(tokens.size)
                avail = total - off
                if avail <= 1:
                    held, part, off = False, part + 1, 0
                    continue
                take = min(seq - pos, avail)
                seg_in = tokens[off:off + take]
                at_end = (off + take) >= total
                if at_end:
                    seg_tg = np.empty(take, dtype="<u4")
                    if take > 1:
                        seg_tg[:-1] = tokens[off + 1:total]
                    seg_tg[-1] = eos
                else:
                    seg_tg = tokens[off + 1:off + take + 1]
                inp[r, pos:pos + take] = seg_in
                tgt[r, pos:pos + take] = seg_tg
                valid = (seg_in != eos).astype(np.uint8)
                if at_end:
                    valid[-1] = 0
                msk[r, pos:pos + take] = valid
                seg_start = 0
                for ep in np.flatnonzero(seg_in == eos):
                    ln = int(ep) - seg_start + 1
                    if ln > 0:
                        lens.append(ln)
                    seg_start = int(ep) + 1
                if seg_start < take:
                    lens.append(take - seg_start)
                pos += take
                off += take
                if at_end or off >= total - 1:
                    held, part, off = False, part + 1, 0
            if pos == 0:
                break
            filled += 1
            if pos < seq:
                lens.append(seq - pos)
            doc_lengths.append(tuple(lens))
        if filled == 0:
            raise SpanError("span_runs_past_the_grant")
        if filled < rows:
            inp, tgt, msk = (np.ascontiguousarray(a[:filled]) for a in (inp, tgt, msk))
        out.append(PackedBatch(inp, tgt, msk, tuple(doc_lengths), b_start, (part, off) if held else (part, 0)))
    return out


def pack_span(span: Span, blocks_of: Any) -> list[PackedBatch]:
    """The batches of a signed span, in the learner's order. `blocks_of(range_id)` gives the list of the
    grant's part token arrays (raises whatever "unavailable" means to the caller). Requires that the
    packing ends where the learner signed it ends and that the bytes have the signed digest: anything else
    is `SpanError("span_tokens_differ...")`, i.e. the learner signed tokens it did not train on (or the
    packing rule of the two sides differs: the packer test is what excludes that)."""
    out: list[PackedBatch] = []
    for e in span.entries:
        got = pack_from(blocks_of(e.range_id), (e.part, e.off), rows=span.rows, seq=span.seq, batches=e.batches)
        end = got[-1].end
        if (int(end[0]), int(end[1])) != (e.end_part, e.end_off):
            raise SpanError("span_tokens_differ:end_cursor")
        out.extend(got)
    if window_digest([b.digest() for b in out]) != span.digest:
        raise SpanError("span_tokens_differ:digest")
    return out


# ----------------------------------------------------------------------------------------------------
# home side
# ----------------------------------------------------------------------------------------------------

def _linear(part_tokens: Sequence[int], part: int, off: int) -> int | None:
    """Token position of a cursor inside its grant (parts in order), or None when it is outside."""
    n = len(part_tokens)
    if part == n and off == 0:
        return int(sum(int(t) for t in part_tokens))
    if not (0 <= part < n) or not (0 <= off <= int(part_tokens[part])):
        return None
    return int(sum(int(t) for t in part_tokens[:part])) + int(off)


class SpanScope:
    """What a trunk home remembers about spans: per (author, fragment, grant) the token extents already
    merged. Bounded; an extent is forgotten with its grant (the grant registry refuses citations of grants
    older than the sealed retention, and a span on a grant the registry no longer knows is refused)."""

    MAX_GRANTS = 262_144

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._merged: "OrderedDict[tuple[str, int, str], list[tuple[int, int, str]]]" = OrderedDict()
        self.counters: dict[str, int] = {}

    def _inc(self, name: str) -> None:
        self.counters[name] = self.counters.get(name, 0) + 1

    def extents(self, span: Span, author: str, grants: Any) -> tuple[list[tuple[str, int, int]] | None, str, bool]:
        """((range id, first token, end token) per entry, "", False) or (None, refusal reason, retryable).
        `grants` is the home's `GrantScopeRegistry`: the data authority's records, read from the control
        store, never from the offer."""
        out: list[tuple[str, int, int]] = []
        cid = grants._canon_id(str(author))
        for e in span.entries:
            rec, store_ok = grants._resolve_grant(e.range_id, cid)
            if not store_ok:
                return None, "guard_retry_grant_unavailable", True
            if rec is None:
                return None, "guard_retry_span_grant_record_absent", True
            if grants._canon_id(rec.participant_id) != cid:
                return None, f"guard_span_grant_owner_mismatch:{e.range_id}", False
            interval = rec.visit_interval if isinstance(rec.visit_interval, Mapping) else None
            parts = list(interval.get("part_tokens") or ()) if interval is not None else []
            if not parts:
                return None, "guard_retry_span_grant_interval_absent", True
            a, b = _linear(parts, e.part, e.off), _linear(parts, e.end_part, e.end_off)
            if a is None or b is None or b <= a:
                return None, f"guard_span_outside_grant:{e.range_id}", False
            # a batch holds at most rows x seq tokens and at least one
            if (b - a) > e.batches * span.rows * span.seq + len(parts) or (b - a) < e.batches:
                return None, f"guard_span_extent_implausible:{e.range_id}", False
            out.append((e.range_id, a, b))
        return out, "", False

    def check(self, env: Any, author: str, grants: Any, *, in_pass: dict | None = None) -> tuple[bool, str, bool]:
        """(ok, reason, retryable) for one offer. `in_pass`: extents of the offers already taken in this
        merge pass (two offers of one pass may not share tokens either)."""
        text = getattr(env, "data_span", "") or ""
        if not text:
            self._inc("span_missing")
            return False, "guard_retry_data_span_missing", True
        try:
            span = decode(text)
        except SpanError as exc:
            self._inc("span_malformed")
            return False, f"guard_{exc}", False
        if int(getattr(env, "c_steps", 0) or 0) > span.steps or span.batches < span.steps:
            self._inc("span_steps_disagree")
            return False, f"guard_span_steps_disagree:claimed_{int(getattr(env, 'c_steps', 0) or 0)}_span_{span.steps}_batches_{span.batches}", False
        ext, why, retry = self.extents(span, author, grants)
        if ext is None:
            self._inc("span_refused")
            return False, why, retry
        fid = int(env.fragment_id)
        cid = grants._canon_id(str(author))
        seen_here: list[tuple[str, int, int]] = []
        with self._lock:
            for rid, a, b in ext:
                oid = str(env.offer_id)
                # (an extent of this very offer is not an overlap: both classes of one offer pass here, and a
                # home may judge an offer again after a commit that failed)
                held = [x for x in (self._merged.get((cid, fid, rid)) or ()) if x[2] != oid]
                if in_pass is not None:
                    held += [x for x in in_pass.get((cid, fid, rid), ()) if x[2] != oid]
                held += [(x[1], x[2], "") for x in seen_here if x[0] == rid]
                for got in held:
                    if a < got[1] and got[0] < b:
                        self._inc("span_overlap")
                        return False, f"guard_span_overlap:{rid}", False
                seen_here.append((rid, a, b))
        if in_pass is not None:
            for rid, a, b in ext:
                in_pass.setdefault((cid, fid, rid), []).append((a, b, str(env.offer_id)))
        self._inc("span_ok")
        return True, "", False

    def consume(self, env: Any, author: str, grants: Any) -> None:
        """The offer was merged: its extents are spent on this fragment."""
        try:
            span = span_of(env)
        except SpanError:
            return
        if span is None:
            return
        ext, _why, _retry = self.extents(span, author, grants)
        if ext is None:
            return
        cid = grants._canon_id(str(author))
        with self._lock:
            for rid, a, b in ext:
                key = (cid, int(env.fragment_id), rid)
                row = (a, b, str(env.offer_id))
                if row not in self._merged.setdefault(key, []):
                    self._merged[key].append(row)
                self._merged.move_to_end(key)
            while len(self._merged) > self.MAX_GRANTS:
                self._merged.popitem(last=False)

    def to_state(self) -> dict:
        with self._lock:
            return {"merged": [[k[0], k[1], k[2], [list(x) for x in v]] for k, v in self._merged.items()]}

    def load_state(self, data: Mapping[str, Any] | None) -> None:
        if not isinstance(data, Mapping):
            return
        with self._lock:
            for row in data.get("merged") or ():
                try:
                    self._merged[(str(row[0]), int(row[1]), str(row[2]))] = [(int(x[0]), int(x[1]), str(x[2])) for x in row[3]]
                except Exception:  # noqa: BLE001
                    continue


__all__ = ("Span", "Entry", "SpanError", "SpanLog", "SpanScope", "decode", "span_of", "validate_wire", "log_for", "note_trained",
           "pack_from", "pack_span", "batch_ref", "batch_digest", "window_digest", "sealed")
