"""The client-side ``advance`` outcome (PHASE_TRANSITION.md 2.4; WP F).

The phase-N authority answers the first refused window with a phase document
(``CorpusPhaseComplete.doc``). When the sealed phase table advances, that
document carries ``outcome: "advance"`` and ``next_phase`` (the successor's
endpoint + geometry + budget + batch settings + kernel-cache tag). This module
turns it into a typed record the trainer's transition routine (WP D) consumes:

    outcome = PhaseAdvance.from_document(doc)     # raises on a FINISH document
    outcome.next_assign_urls / next_seq_len / next_accum_pin / ...

Contract for the trainer side:
  * ``lr_latch`` here is INFORMATIONAL (the box-scoped echo the phase-N
    authority gave with the refusal). The phase-N+1 authority's first grant
    echo is the authoritative latch for the new sampler: it imported the
    same history through the handoff and mints per-box steps for any box
    the predecessor never minted for (at or before the box's current step,
    never in its future).
  * ``outstanding_seqs`` are the phase-N windows this (box, incarnation)
    was granted and has not acknowledged consumed. Under ``close_policy ==
    "finish"`` (default) the box trains them before switching (they keep
    replaying on the old authority); under ``"drop"`` it may hand them back
    in the phase acknowledgement (``DynamicShardSampler.phase_ack``).
  * The token clock continues at ``next_served_tokens_base`` + samples x
    ``next_seq_len``; nothing is rescaled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["PhaseAdvance", "PhaseFinish", "phase_outcome"]


class PhaseFinish(ValueError):
    """The document is the terminal FINISH outcome, not an advance."""


@dataclass(frozen=True)
class PhaseAdvance:
    phase_id: str                     # the phase that just closed
    next_phase_id: str
    next_assign_urls: tuple[str, ...]
    next_corpus: str
    next_corpus_stream_urls: tuple[str, ...]
    next_n_samples: int
    next_shard_samples: int
    next_seq_len: int
    next_phase_covers: int
    next_start_cursor: int
    next_served_tokens_base: int
    next_accum_pin: int
    next_tokens_per_step: int
    next_jit_cache_tag: str
    next_close_policy: str
    close_policy: str                 # THIS phase's policy for the outstanding grants
    served_tokens_final: int          # the token clock at the close (== next base)
    lr_thresholds: tuple[int, ...]
    lr_latch: Mapping[str, Any]       # informational (see module docstring)
    outstanding_seqs: tuple[int, ...]
    outstanding_tokens_bound: int
    abandoned_tokens: int             # the refused iteration's allocated-but-untrained tail
    box: int
    incarnation: int
    next_recipe: Mapping[str, Any] = field(default_factory=dict)
    next_relay_timing: Mapping[str, float] = field(default_factory=dict)
    phase_table_sha256: str = ""
    # Corpus members (2026-09-16): the successor's member manifest payload
    # (mesh/data/corpus_members.py) when it streams a member union; None =
    # single file (next_corpus_stream_urls).
    next_corpus_members: Mapping[str, Any] | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def transition_id(self) -> str:
        return f"{self.phase_id}->{self.next_phase_id}:b{self.box}:i{self.incarnation}"

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> "PhaseAdvance":
        doc = dict(doc)
        if not doc.get("phase_complete"):
            raise ValueError("not a phase-end document (phase_complete is false)")
        if str(doc.get("outcome", "")) != "advance":
            raise PhaseFinish(f"phase {doc.get('phase_id')!r} finishes (outcome={doc.get('outcome')!r})")
        nxt = doc.get("next_phase")
        if not isinstance(nxt, Mapping) or not nxt:
            raise ValueError("advance document carries no next_phase record")
        try:
            lr = {k: doc[k] for k in ("lr_thresholds", "lr_epoch", "lr_epoch_steps", "lr_epoch_scope") if k in doc}
            return cls(
                phase_id=str(doc.get("phase_id", "")),
                next_phase_id=str(nxt["phase_id"]),
                next_assign_urls=tuple(str(u) for u in nxt["assign_urls"]),
                next_corpus=str(nxt["corpus"]),
                next_corpus_stream_urls=tuple(str(u) for u in nxt.get("corpus_stream_urls", [])),
                next_n_samples=int(nxt["n_samples"]),
                next_shard_samples=int(nxt["shard_samples"]),
                next_seq_len=int(nxt["seq_len"]),
                next_phase_covers=int(nxt["phase_covers"]),
                next_start_cursor=int(nxt.get("start_cursor", 0) or 0),
                next_served_tokens_base=int(nxt["served_tokens_base"]),
                next_accum_pin=int(nxt["accum_pin"]),
                next_tokens_per_step=int(nxt["tokens_per_step"]),
                next_jit_cache_tag=str(nxt.get("jit_cache_tag", "") or ""),
                next_close_policy=str(nxt.get("close_policy", "finish") or "finish"),
                close_policy=str(doc.get("close_policy", "finish") or "finish"),
                served_tokens_final=int(doc.get("final_served_tokens") or doc.get("served_tokens") or 0),
                lr_thresholds=tuple(int(v) for v in nxt.get("lr_thresholds", doc.get("lr_thresholds", []))),
                lr_latch=lr,
                outstanding_seqs=tuple(int(k) for k in doc.get("outstanding_seqs", [])),
                outstanding_tokens_bound=int(doc.get("outstanding_tokens_bound", 0) or 0),
                abandoned_tokens=int(doc.get("abandoned_tokens", 0) or 0),
                box=int(doc.get("box", -1) if doc.get("box") is not None else -1),
                incarnation=int(doc.get("incarnation", -1) if doc.get("incarnation") is not None else -1),
                next_recipe=dict(nxt.get("recipe", {}) or {}),
                next_relay_timing=dict(nxt.get("relay_timing", {}) or {}),
                phase_table_sha256=str(nxt.get("phase_table_sha256", "") or ""),
                next_corpus_members=(dict(nxt["corpus_members"]) if nxt.get("corpus_members") else None),
                raw=doc,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"advance document malformed: {exc!r}") from exc

    def token_clock_continuous(self) -> bool:
        """The successor's base equals this phase's final clock."""
        return self.served_tokens_final == self.next_served_tokens_base


def phase_outcome(doc: Mapping[str, Any]) -> str:
    """'advance' | 'finish' for a phase-end document ('' when not ended)."""
    if not doc.get("phase_complete"):
        return ""
    return "advance" if str(doc.get("outcome", "")) == "advance" else "finish"
