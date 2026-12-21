"""Attacker builds of a REAL native learner that lie about the data span (never imported by the honest tree).

`scripts/make_attacker_tree.py` writes a copy of the tree whose trunk binding calls `install_from_tree`
after the honest hooks; the mode is a file `ATTACK_MODE` at the root of that copy (the attacker's own
build: nothing sealed, nothing trusted reads it). Each mode keeps the learner otherwise as it is: it trains,
signs and sends like an honest one, and changes only what its offers SAY about their data.

    span_missing      offers carry no span
    span_overlap      every offer signs the span of the learner's FIRST window again (work it did once,
                      claimed for every round)
    span_other_grant  every offer names the same cursors inside ANOTHER learner's grant (the range id is
                      read from the file `ATTACK_VICTIM_GRANT` at the root of the copy: the proof driver
                      writes a range id of an honest learner there; a real attacker would have to learn one)
    span_outside      the span's last entry ends beyond the end of its grant
    span_steps        the offer claims its window's steps and signs a span of one batch

Modes of the arithmetic (fewer steps, other data, ...) are in `native_fraud.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

SPAN_MODES = ("span_missing", "span_overlap", "span_other_grant", "span_outside", "span_steps")


def install(adapter: Any, mode: str, *, victim_grant_file: str = "") -> bool:
    from mesh.guards import spot_span as SP

    learner = getattr(adapter, "learner", None)
    honest = getattr(learner, "data_span_fn", None)
    if learner is None or honest is None or mode not in SPAN_MODES:
        return False
    first: dict[int, str] = {}

    def lying(fragment_id, job, pend, **kw):  # noqa: ANN001
        fields = dict(honest(fragment_id, job, pend, **kw))
        text = fields.get("data_span")
        if not text:
            return fields
        span = SP.decode(text)
        if mode == "span_missing":
            return {}
        if mode == "span_overlap":
            first.setdefault(int(fragment_id), text)
            return dict(fields, data_span=first[int(fragment_id)])
        if mode == "span_other_grant":
            try:
                victim = Path(victim_grant_file).read_text().strip()
            except OSError:
                victim = ""
            if not victim:
                return fields                      # no victim known yet: honest until the driver names one
            entries = tuple(SP.Entry(victim, e.part, e.off, e.end_part, e.end_off, e.batches) for e in span.entries)
            return dict(fields, data_span=SP.Span(span.start_step, span.steps, span.rows, span.seq, span.digest, entries, span.audit).encode())
        if mode == "span_outside":
            e = span.entries[-1]
            far = SP.Entry(e.range_id, e.part, e.off, e.end_part + 4096, 0, e.batches)
            return dict(fields, data_span=SP.Span(span.start_step, span.steps, span.rows, span.seq, span.digest, span.entries[:-1] + (far,), span.audit).encode())
        if mode == "span_steps":
            if span.steps < 2:
                return fields
            one = learner.data_span_log.span(1, end_step=int(job.step))
            return fields if one is None else dict(fields, data_span=one.encode())
        return fields

    learner.data_span_fn = lying
    return True


def install_from_tree(adapter: Any, tree_root: str) -> str:
    """The attacker binding's one call: read the mode of this copy of the tree and install it."""
    root = Path(tree_root)
    try:
        mode = (root / "ATTACK_MODE").read_text().strip()
    except OSError:
        return ""
    if mode in SPAN_MODES:
        return mode if install(adapter, mode, victim_grant_file=str(root / "ATTACK_VICTIM_GRANT")) else ""
    try:
        from mesh.sim.adversary import native_fraud
    except ImportError:
        return ""
    options = {}
    try:
        import json
        options = json.loads((root / "ATTACK_OPTIONS.json").read_text())
    except (OSError, ValueError):
        pass
    native_fraud.install(adapter, mode, **options)
    return mode
