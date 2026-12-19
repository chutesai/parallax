"""Durable shard-grant authority: the corpus scheduler with no clocks.

v3 of the learner data plane (GLOBAL_FLEET_PLAN.md §4b). The windowed
epoch/activation protocol was retired after two adversarial reviews kept
finding client-clock races — this design removes the surface entirely:

    GET /grant?box=B&seq=K   →  {"shard": s, "cover": c}
                                 or {"phase_complete": true, ...} (200) once
                                 MESH_SHARD_PHASE_COVERS covers were served

- (B, K) is IDEMPOTENT: the first request atomically allocates the next
  visit from the global cursor and records it in a durable log; every
  later request — any rank of the box, any retry, any restart with a
  checkpoint-restored step — returns the same answer. Double-consumption
  is impossible BY CONSTRUCTION: one brain, atomic allocation under a
  lock, a durable log, and no client-side schedule math at all.
- LEAVE: a dead box simply stops requesting; survivors' requests absorb
  the stream (work-stealing — even redistribution with zero machinery).
  At-most-once loss on death = the dead box's in-flight grants (rank
  skew can leave a FEW tiny shards partially consumed — bounded, small,
  and never requeued: requeueing a maybe-finished shard would risk the
  double-visit this system exists to forbid).
- JOIN: start requesting. Nothing to activate, nothing to wait for.
- COVER: the cursor wraps every ``n_shards``; cover = cursor // n_shards
  (a fresh pass with a reshuffled two-level permutation client-side).

State: an fsync'd append-only JSONL grant log (O(1) per grant) plus a
periodic fsync'd JSON snapshot; restart = snapshot + log replay.
The geometry signature (n_samples, shard_samples) is verified against
every client request so mismatched configs fail loudly, not subtly.

Endpoints:
    GET /grant?box=B&seq=K&samples=N&shard=S&step=T (N,S = geometry echo,
                                                     T = completed step)
    GET /status                                 cursor/cover/log size
    GET /health

LR EPOCH LATCH (Review final review B18 — the merge blocker): the token-
keyed LR schedule's step-downs must land on the SAME optimizer step on
every box, but each box's grant-derived token clock lags the global
cursor by its own grant timing (up to ~one grant window per box; across
a 20-box roster boxes could straddle a x0.7 step-down by hundreds of
millions of tokens / tens of optimizer steps). The authority — the one
place the true global cursor lives — therefore latches the transitions:

  * ``lr_thresholds`` (global-token values, from MESH_LR_EPOCH_THRESHOLDS;
    the wrapper generator derives them from the SAME literals the trainer
    flags carry) are evaluated against served tokens
    (= cursor * shard_samples * seq_len) on every grant.
  * On crossing threshold i the authority LATCHES ``lr_epoch = i+1`` and
    ``lr_epoch_effective_step_i`` = (max completed_step any box reported
    on /grant) + a safety horizon (MESH_LR_EPOCH_HORIZON_STEPS, default
    2x the grant window in optimizer steps) — so every box learns the
    epoch BEFORE its effective step and applies the multiplier at
    EXACTLY that step, fleet-identical by construction.
  * The latch is persisted to the state file BEFORE it is ever echoed
    (restart-durable: a latch can never be re-derived differently after
    a crash), and echoed on every /grant and /status response.
  * PER-BOX effective steps (2026-09-09): with a static micro-batch
    count the fleet's step counters drift apart by thousands of steps
    (start022: 1,900 after 8 h), so ONE fleet-wide step would move slow
    boxes' LR hours after fast ones. Each box is therefore minted its
    own effective step at its first /grant after the crossing =
    (the step it reports) + horizon, echoed as ``lr_epoch_steps`` with
    ``lr_epoch_scope: box``; the fleet-wide list stays the fallback for
    boxes that report no step. Persisted before echo like the latch.

OPERATIONAL REQUIREMENT (Review final review B20): relay_b:9601 MUST remain a
transparent nginx proxy to the relay_a authority — NEVER an independent
authority process holding its own state under the same generation. Two
authorities with the same generation id would silently fork data
allocation AND the LR clock; clients validate generation and (when
echoed) run_id, but a same-lineage clone is indistinguishable on the
wire — transparency of the mirror is an operational invariant, not a
protocol-checkable one. See STATELESS_FLEET.md §10.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import hashlib
import json
import logging
import random
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

__all__ = [
    "GrantAuthority", "HandoffPending", "PhaseChainAuthority", "PhaseComplete", "PhaseOpen",
    "PHASE_SWITCH_IN_PROCESS", "handoff_digest", "serve_authority", "start_handoff_puller",
]

ON_EXHAUSTION = ("advance", "finish")
CLOSE_POLICIES = ("finish", "drop")
HANDOFF_VERSION = 1
# One supervised endpoint serves the whole phase chain and switches phases itself
# (PhaseChainAuthority; docs/ops/PHASE_SEAM_FIX.md). Echoed on /status as
# ``phase_switch`` so the release checker can verify the capability it sealed.
PHASE_SWITCH_IN_PROCESS = "in_process"


def handoff_digest(doc: dict) -> str:
    """sha256 over the canonical JSON of a handoff document minus its
    ``digest`` field (PHASE_TRANSITION.md 2.3 step 4)."""
    body = {k: v for k, v in dict(doc).items() if k != "digest"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class HandoffPending(Exception):
    """This authority declares a predecessor phase and has not imported its
    handoff yet: no grant may be allocated (the LR latch history and the
    token base are not authoritative until then). Answered as HTTP 503 so
    the client's mirror loop retries (never a 409 configuration refusal)."""

    def __init__(self, doc: dict) -> None:
        super().__init__("awaiting predecessor handoff")
        self.doc = dict(doc)


class PhaseOpen(ValueError):
    """A handoff export was requested before the phase closed."""


class PhaseComplete(Exception):
    """The corpus phase budget is exhausted: no further visits are granted.

    Raised by ``GrantAuthority.grant`` (and answered as an HTTP 200
    ``{"phase_complete": true, ...}`` document, never an error status, so
    the client's mirror-failover loop cannot mistake it for an outage).
    Already-granted (box, incarnation, seq) keys keep replaying their
    shard, so a box always finishes the windows it was granted; only the
    NEXT window is refused. ``doc`` is the fleet-wide phase record.
    """

    def __init__(self, doc: dict) -> None:
        super().__init__("corpus phase complete")
        self.doc = dict(doc)


class GrantAuthority:
    def __init__(
        self,
        *,
        state_path: str | Path,
        n_samples: int,
        shard_samples: int,
        base_seed: int = 0,
        seq_horizon: int = 10_000_000,
        generation: str = "",
        run_id: str = "",
        corpus: str = "",
        seq_len: int = 0,
        lr_thresholds: tuple[int, ...] | list[int] = (),
        lr_epoch_horizon_steps: int = 48,
        phase_covers: int = 0,
        served_tokens_base: int = 0,
        start_cursor: int = 0,
        grant_permute_seed: int = 0,
        phase_id: str = "",
        predecessor: str = "",
        on_exhaustion: str = "finish",
        next_phase: dict | None = None,
        close_policy: str = "finish",
        corpus_members_sha256: str = "",
    ) -> None:
        """Geometry is DERIVED, never independently configured (Review
        grant-round P0#1: a hand-set n_shards off by one from the
        client's floor division mapped an out-of-domain shard onto an
        already-used region — one guaranteed duplicate per cover).

        LINEAGE (Review final review B20): the persistent state binds the
        fleet generation, run id, and corpus tag it was accumulated
        under, sourced from the environment at authority start (see
        ``__main__``). A restart under a DIFFERENT lineage refuses,
        exactly like a geometry change: with identical geometry a prior
        generation's cursor would otherwise be inherited silently,
        forking both data allocation and the token-keyed LR clock. A
        deliberate carry-forward (a generation roll that RESUMES the
        corpus stream) is declared with MESH_SHARD_ADOPT_LINEAGE=1,
        which rewrites the lineage while keeping the cursor — never a
        silent default. /grant and /status echo the lineage so clients
        can refuse a wrong-lineage authority (dynamic_shards)."""
        if os.environ.get('MESH_DYN_ENABLE', '').lower() in ('1', 'true', 'yes'):
            from mesh.wire.status import DynError, DynStatus
            raise DynError(DynStatus.REFUSED_STATE,
                           'A5-01: dynamic runs use mesh.data.service.DataService; legacy grant WAL is disabled')
        self.state_path = Path(state_path)
        self.log_path = self.state_path.with_suffix(".grants.jsonl")
        self._lock = threading.Lock()
        self.lambda_lr_spec = None
        self.lambda_lr_controls = None
        self._lambda_lr_transition_warnings = {}
        self.seq_horizon = int(seq_horizon)
        self.n_samples = int(n_samples)
        self.shard_samples = int(shard_samples)
        if self.n_samples <= 0 or self.shard_samples <= 0:
            raise ValueError("n_samples and shard_samples are required")
        self.n_shards = self.n_samples // self.shard_samples
        if self.n_shards < 1:
            raise ValueError("corpus smaller than one shard")
        self.base_seed = int(base_seed)
        self.generation = str(generation).strip()
        self.run_id = str(run_id).strip()
        self.corpus = str(corpus).strip()
        # Corpus members (mesh/data/corpus_members.py, 2026-09-16): the
        # geometry signature of the member union (seq_len, member names,
        # per-member sample counts, order, file digests). Part of the
        # geometry, never adopted: a client with another member list maps
        # the SAME union sample index onto other bytes even when its
        # n_samples happens to agree. "" = a single-file corpus.
        self.corpus_members_sha256 = str(corpus_members_sha256 or "").strip().lower()
        # ---- LR epoch latch config (B18, see module docstring) ----
        self.seq_len = int(seq_len)
        thresholds = sorted({int(value) for value in lr_thresholds})
        if any(value <= 0 for value in thresholds):
            raise ValueError("lr_thresholds must be positive token counts")
        self.lr_thresholds: tuple[int, ...] = tuple(thresholds)
        from mesh.runtime import lambda_lr
        if lambda_lr.active() and self.lr_thresholds != lambda_lr.effective_marks():
            raise ValueError("lambda_v2 requires MESH_LR_EPOCH_THRESHOLDS=" +
                             ",".join(str(t) for t in lambda_lr.effective_marks()))
        if lambda_lr.active():
            print(lambda_lr.startup_marks_line(), flush=True)
        if self.lr_thresholds and self.seq_len <= 0:
            raise ValueError(
                "lr_thresholds require seq_len > 0 (tokens = samples * "
                "seq_len; set MESH_SHARD_SEQ_LEN)"
            )
        self.lr_epoch_horizon_steps = int(lr_epoch_horizon_steps)
        if self.lr_epoch_horizon_steps < 1:
            raise ValueError("lr_epoch_horizon_steps must be >= 1")
        # Latched effective steps, one per crossed threshold (prefix of
        # lr_thresholds). lr_epoch == len(lr_epoch_steps).
        self.lr_epoch_steps: list[int] = []
        # Max completed optimizer step ANY box reported on /grant.
        self.lr_max_step = 0
        self._lr_max_step_durable = 0
        # PER-BOX effective steps (2026-09-09, start022 lesson): the
        # fleet-wide effective step above assumes the boxes are within a
        # horizon of each other. With a static micro-batch count the
        # fleet skews by thousands of steps (a 13 s/step Zen2 owner vs
        # 6 s/step rented boxes: 1,900 steps after 8 h, growing ~330/h), so
        # a fleet-wide step would move the slow boxes' LR HOURS after the
        # fast ones. Each box therefore receives its OWN effective step,
        # minted at its first grant after the crossing as (the step it
        # reports on that grant) + horizon: every box still applies the
        # multiplier at exactly one known step (replay-safe), and the
        # fleet transitions within one grant window + horizon of wall
        # time. lr_epoch_box_steps[box] is a prefix of the crossed
        # epochs; lr_box_steps[box] is the last step the box reported.
        self.lr_epoch_box_steps: dict[int, list[int]] = {}
        self.lr_box_steps: dict[int, int] = {}
        # ---- Phase budget (2026-09-12, decision: a phase END must stop the
        # run, not wrap into a second cover) ----
        # phase_covers = the number of full corpus covers this phase
        # serves; 0 = unbounded (the pre-feature behaviour: the cursor
        # wraps every n_shards forever). When the cursor reaches
        # phase_covers * n_shards, grant() raises PhaseComplete for every
        # NEW key (existing keys still replay), the fact is WAL'd durably
        # BEFORE the first refusal is answered, and /status echoes it.
        # served_tokens_base = TOKENS served by EARLIER phases of the same
        # schedule (a P2 authority starts its served clock at P1's total),
        # so the absolute token thresholds of the LR ladder and the
        # trainer's token-keyed schedule stay on one clock. Tokens, never
        # samples: a later phase may pack a different sequence length
        # (4k -> 32k), and a sample base re-interpreted under the new
        # geometry would multiply the historical progress (reviewer
        # 2026-09-12 #5). Samples stay per-phase (served_samples()).
        self.phase_covers = int(phase_covers)
        if self.phase_covers < 0:
            raise ValueError("phase_covers must be >= 0 (0 = unbounded)")
        self.served_tokens_base = int(served_tokens_base)
        if self.served_tokens_base < 0:
            raise ValueError("served_tokens_base must be >= 0")
        if self.served_tokens_base and self.seq_len <= 0:
            raise ValueError("served_tokens_base requires seq_len > 0 (set MESH_SHARD_SEQ_LEN)")
        # start_cursor (2026-09-12, continued pretraining from an export):
        # the FIRST cursor value this authority may allocate. A restart
        # from a compact export re-enters the corpus stream at the offset
        # the export had reached (ops/fleet/data_authority_cursor.py
        # derives it from the discarded run's WAL); the shards below it are
        # never served again under this lineage, the shards from it on ARE
        # re-served (the discarded run consumed them with weights that were
        # thrown away -- the operator's declared choice). Sealed phase
        # identity like phase_covers: a different value under the same state
        # refuses unless the lineage is adopted. The served clocks are
        # RELATIVE to it (samples/tokens this phase served on top of
        # served_tokens_base, which the operator sets to the tokens the
        # export had consumed), so the LR ladder never double counts.
        self.start_cursor = int(start_cursor)
        if self.start_cursor < 0:
            raise ValueError("start_cursor must be >= 0")
        if self.phase_covers > 0 and self.start_cursor >= self.phase_covers * self.n_shards:
            raise ValueError(
                f"start_cursor={self.start_cursor} is not inside the phase "
                f"(phase_covers={self.phase_covers} x n_shards={self.n_shards})"
            )
        # Seeded grant order (2026-09-14): with a non-zero seed the cursor
        # indexes a fixed random permutation of the shard ids, so the served
        # composition is uniform along the run without rewriting the corpus
        # file (P1's unshuffled build produced hard tail regimes; a 2.2 TB
        # shuffled copy fits on no streamer host). Documents stay intact
        # (shards are whole), covers/cursor/token clock are unchanged, the
        # permutation is part of the schedule identity (persisted; a restart
        # under a different seed is refused like a changed LR ladder).
        self.grant_permute_seed = int(grant_permute_seed)
        if self.grant_permute_seed < 0:
            raise ValueError("grant_permute_seed must be >= 0 (0 = cursor order)")
        self._grant_perm: list[int] | None = None
        if self.grant_permute_seed:
            perm = list(range(self.n_shards))
            random.Random(self.grant_permute_seed).shuffle(perm)
            self._grant_perm = perm
        self.phase_complete = False
        self.phase_completed_at = 0.0
        # ---- Phase chain + HANDOFF (PHASE_TRANSITION.md 2.3, WP F) ----
        # One authority instance per phase. phase_id/predecessor bind this
        # instance into the sealed phase table; on_exhaustion decides
        # whether the refusal document is an "advance" outcome (carrying
        # ``next_phase``: the successor's endpoint + geometry + budget) or
        # the terminal FINISH. The predecessor's LR latch history reaches
        # this instance ONLY through handoff_import() (never a state-file
        # copy, never ADOPT_LINEAGE at a boundary); until it is imported an
        # authority that declares a predecessor allocates nothing
        # (HandoffPending, HTTP 503). handoff_export() on the predecessor
        # freezes its latch history once (``retired``: no more per-box
        # minting, one authoritative schedule record) and returns the same
        # document forever after (idempotent, digest-stable).
        self.phase_id = str(phase_id).strip()
        self.predecessor = str(predecessor).strip()
        self.on_exhaustion = str(on_exhaustion).strip() or "finish"
        if self.on_exhaustion not in ON_EXHAUSTION:
            raise ValueError(f"on_exhaustion must be one of {ON_EXHAUSTION}")
        self.close_policy = str(close_policy).strip() or "finish"
        if self.close_policy not in CLOSE_POLICIES:
            raise ValueError(f"close_policy must be one of {CLOSE_POLICIES}")
        self.next_phase: dict | None = dict(next_phase) if next_phase else None
        if self.on_exhaustion == "advance":
            if self.phase_covers <= 0:
                raise ValueError("an unbounded phase (phase_covers=0) cannot advance")
            if not self.next_phase:
                raise ValueError("on_exhaustion=advance requires next_phase (the successor's record)")
            if self.seq_len <= 0:
                raise ValueError("on_exhaustion=advance requires seq_len > 0 (the token clock must be continuous)")
            nxt_pred = str(self.next_phase.get("predecessor", "") or "")
            if self.phase_id and nxt_pred and nxt_pred != self.phase_id:
                raise ValueError(f"next_phase.predecessor={nxt_pred!r} != this phase_id={self.phase_id!r}")
            nxt_base = self.next_phase.get("served_tokens_base")
            if nxt_base is not None and int(nxt_base) != self.final_served_tokens:
                raise ValueError(
                    f"next_phase.served_tokens_base={int(nxt_base)} != this phase's final served tokens "
                    f"{self.final_served_tokens} (the token clock must be continuous across the handoff)")
        elif self.next_phase:
            raise ValueError("next_phase is only meaningful with on_exhaustion=advance")
        self.handoff_digest = ""          # imported predecessor handoff (empty = none)
        self.handoff_imported_at = 0.0
        self.handoff_doc: dict | None = None   # OUR export, frozen at retire
        self.retired = False
        self.lr_epochs_imported = 0       # prefix of lr_epoch_steps that came from the predecessor
        # Outstanding-grant ledger (2.4): (box, incarnation) -> highest seq
        # the box reported fully consumed (``done`` on /grant). Allocated -
        # acked = outstanding; an incarnation superseded by a newer one, or
        # seqs a box drops at the close, are abandoned. Best-effort
        # accounting (rides on the grant WAL record, snapshot otherwise);
        # never a correctness input to allocation.
        self.done: dict[tuple[int, int], int] = {}
        self.completed_tokens: dict[str, dict[str, int]] = {}
        self.phase_acks: dict[int, dict] = {}
        self.cursor = self.start_cursor
        self.grants: dict[tuple, tuple] = {}
        _lineage_adopted = False
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            persisted_phase_id = str(state.get("phase_id", "") or "").strip()
            if persisted_phase_id != self.phase_id:
                # NEVER adopted, whatever MESH_SHARD_ADOPT_LINEAGE says
                # (Review WP F P2): a phase boundary is the one place a
                # carried cursor / completion / handoff state is exactly
                # the fork the explicit handoff exists to prevent.
                raise ValueError(
                    f"persisted phase_id={persisted_phase_id!r} != configured {self.phase_id!r}; refuse to "
                    "serve another phase's state (each phase runs its own authority; the handoff is an "
                    "operation, never a state copy; MESH_SHARD_ADOPT_LINEAGE does not apply across phases)")
            self.handoff_digest = str(state.get("handoff_digest", "") or "")
            self.handoff_imported_at = float(state.get("handoff_imported_at", 0.0) or 0.0)
            self.handoff_doc = dict(state["handoff_doc"]) if state.get("handoff_doc") else None
            self.retired = bool(state.get("retired", False))
            self.lr_epochs_imported = int(state.get("lr_epochs_imported", 0) or 0)
            self.completed_tokens = dict(state.get("completed_tokens", {}))
            for raw_key, raw_seq in dict(state.get("done", {}) or {}).items():
                b, i = (int(x) for x in str(raw_key).split(":"))
                self.done[(b, i)] = int(raw_seq)
            for raw_box, ack in dict(state.get("phase_acks", {}) or {}).items():
                self.phase_acks[int(raw_box)] = dict(ack)
            for name in ("n_samples", "shard_samples", "n_shards"):
                persisted = state.get(name, 0)
                if not isinstance(persisted, int) or (
                    persisted != getattr(self, name)
                ):
                    # STRICT (confirm-round P1): missing/zero persisted
                    # geometry or a hand-set legacy n_shards must never
                    # feed old out-of-domain shards into the derived
                    # domain. Refuse; the operator resets state.
                    raise ValueError(
                        f"persisted {name}={persisted} != derived "
                        f"{getattr(self, name)}; refuse to mix streams "
                        "(reset the state files at a generation roll)"
                    )
            for name in ("phase_covers", "served_tokens_base", "start_cursor"):
                # Phase identity: a different budget/base under the same
                # cursor is a schedule fork (a phase that already ended
                # must not silently re-open; a base change moves every
                # LR threshold). Refuse unless the operator adopts the
                # lineage deliberately, exactly like the lineage keys.
                persisted_phase = int(state.get(name, 0) or 0)
                if persisted_phase != getattr(self, name):
                    if os.environ.get(
                        "MESH_SHARD_ADOPT_LINEAGE", "0"
                    ).strip() == "1":
                        print(
                            f"shard_authority_{name}_ADOPTED "
                            f"{persisted_phase} -> {getattr(self, name)}",
                            flush=True,
                        )
                        _lineage_adopted = True
                        continue
                    raise ValueError(
                        f"persisted {name}={persisted_phase} != configured "
                        f"{getattr(self, name)}; refuse to re-open or move "
                        "a corpus phase silently (reset the state files, or "
                        "set MESH_SHARD_ADOPT_LINEAGE=1 to carry the cursor "
                        "into this phase deliberately)"
                    )
            self.phase_complete = bool(state.get("phase_complete", False))
            self.phase_completed_at = float(
                state.get("phase_completed_at", 0.0) or 0.0
            )
            for name in ("generation", "run_id", "corpus"):
                # Legacy (pre-lineage) states carry no key at all and
                # read as "": under a configured lineage that is exactly
                # the unknown-provenance cursor B20 forbids inheriting
                # silently, so it fails this same check.
                persisted_lineage = str(state.get(name, "") or "").strip()
                configured = getattr(self, name)
                if persisted_lineage == configured:
                    continue
                if os.environ.get(
                    "MESH_SHARD_ADOPT_LINEAGE", "0"
                ).strip() == "1":
                    # Declared carry-forward: keep the cursor (corpus
                    # progress continues across the roll), rebind the
                    # lineage, and say so loudly.
                    print(
                        "shard_authority_lineage_ADOPTED "
                        f"{name}: {persisted_lineage!r} -> {configured!r} "
                        "(cursor preserved)",
                        flush=True,
                    )
                    _lineage_adopted = True
                    continue
                raise ValueError(
                    f"persisted {name}={persisted_lineage!r} != configured "
                    f"{configured!r}; refuse to serve another lineage's "
                    "cursor (reset the state files, or set "
                    "MESH_SHARD_ADOPT_LINEAGE=1 to carry the cursor into "
                    "this lineage deliberately)"
                )
            # ---- LR epoch latch restore (B18): the latch is schedule
            # identity — restoring latched effective steps under a
            # DIFFERENT threshold list would map old latches onto new
            # thresholds and silently fork the fleet's LR timing.
            # Old snapshots pinned (spec, m, fired marks). Keep only their
            # immutable spec; they did not record a controls sequence.
            legacy_identity = state.get("lambda_lr_identity")
            self.lambda_lr_spec = state.get("lambda_lr_spec")
            if self.lambda_lr_spec is None and legacy_identity:
                self.lambda_lr_spec = legacy_identity[0]
            self.lambda_lr_controls = state.get("lambda_lr_controls")
            persisted_thresholds = tuple(
                int(value) for value in state.get("lr_thresholds", [])
            )
            persisted_epoch_steps = [
                int(value) for value in state.get("lr_epoch_steps", [])
            ]
            self.lr_max_step = int(state.get("lr_max_step", 0))
            self._lr_max_step_durable = self.lr_max_step
            if persisted_thresholds != self.lr_thresholds:
                if persisted_epoch_steps:
                    if os.environ.get(
                        "MESH_SHARD_ADOPT_LINEAGE", "0"
                    ).strip() == "1":
                        # Declared change: latches are DROPPED (they
                        # were minted for another threshold list) and
                        # re-derive from the fresh max-step + horizon on
                        # the next grant if already crossed.
                        print(
                            "shard_authority_lr_thresholds_ADOPTED "
                            f"{persisted_thresholds!r} -> "
                            f"{self.lr_thresholds!r} (dropping "
                            f"{len(persisted_epoch_steps)} latched "
                            "epoch(s); they re-latch at the next grant)",
                            flush=True,
                        )
                        _lineage_adopted = True
                        persisted_epoch_steps = []
                    else:
                        raise ValueError(
                            "persisted lr_thresholds="
                            f"{persisted_thresholds!r} != configured "
                            f"{self.lr_thresholds!r} with "
                            f"{len(persisted_epoch_steps)} latched "
                            "epoch(s); the latch is LR schedule "
                            "identity (reset the state files, or set "
                            "MESH_SHARD_ADOPT_LINEAGE=1 to drop the "
                            "latches deliberately)"
                        )
                elif persisted_thresholds or self.lr_thresholds:
                    print(
                        "shard_authority_lr_thresholds_updated "
                        f"{persisted_thresholds!r} -> "
                        f"{self.lr_thresholds!r} (no epochs latched yet)",
                        flush=True,
                    )
            if len(persisted_epoch_steps) > len(self.lr_thresholds):
                raise ValueError(
                    f"persisted {len(persisted_epoch_steps)} latched "
                    f"epochs exceed {len(self.lr_thresholds)} configured "
                    "thresholds"
                )
            self.lr_epoch_steps = persisted_epoch_steps
            # Per-box effective steps ride with the epochs they belong
            # to: dropped epochs (threshold adoption above) drop them.
            if self.lr_epoch_steps:
                raw_box_steps = state.get("lr_epoch_box_steps", {}) or {}
                for raw_box, raw_steps in dict(raw_box_steps).items():
                    steps = [int(v) for v in list(raw_steps)]
                    self.lr_epoch_box_steps[int(raw_box)] = steps[
                        : len(self.lr_epoch_steps)
                    ]
            for raw_box, raw_step in dict(
                state.get("lr_box_steps", {}) or {}
            ).items():
                self.lr_box_steps[int(raw_box)] = int(raw_step)
            persisted_seed = int(state.get("grant_permute_seed", 0) or 0)
            if persisted_seed != self.grant_permute_seed:
                raise ValueError(
                    f"grant_permute_seed mismatch: persisted {persisted_seed} vs configured "
                    f"{self.grant_permute_seed}; the grant order is schedule identity (a different seed would "
                    f"re-serve and skip shards under the same cursor)"
                )
            persisted_members = str(state.get("corpus_members_sha256", "") or "").strip().lower()
            if persisted_members != self.corpus_members_sha256:
                raise ValueError(
                    f"corpus_members_sha256 mismatch: persisted {persisted_members!r} vs configured "
                    f"{self.corpus_members_sha256!r}; the member list is geometry (another union maps the "
                    "same cursor onto other bytes; reset the state files at a generation roll)"
                )
            self.cursor = int(state["cursor"])
            self.grants = {
                tuple(int(x) for x in k.split(":")): tuple(v)
                for k, v in state["grants"].items()
            }
            self.grants = {
                (k if len(k) == 3 else (k[0], 0, k[1])): v
                for k, v in self.grants.items()
            }
        # Append-log replay (P1#4: full-JSON rewrite per grant is Θ(G²)
        # cumulative — grants append one fsync'd line; snapshots are
        # periodic).
        _wal_min_cur = None
        _wal_lineage = None   # the LAST lineage record of the log (written at creation and on adoption)
        if self.log_path.exists():
            lines = self.log_path.read_text().splitlines()
            for idx, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if idx == len(lines) - 1:
                        # Torn FINAL record = an append that died before
                        # its fsync — never acknowledged. PHYSICALLY
                        # truncate the tail (micro-confirm P0: rewriting
                        # the whole file risks the durable prefix); the
                        # prefix bytes are never touched.
                        raw = self.log_path.read_bytes()
                        cut = raw.rfind(b"\n", 0, len(raw)) + 1                             if not raw.endswith(b"\n")                             else raw.rfind(
                                b"\n", 0, len(raw) - 1
                            ) + 1
                        fd = os.open(str(self.log_path), os.O_RDWR)
                        try:
                            os.ftruncate(fd, cut)
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                        break
                    raise  # torn MIDDLE line = real corruption
                if rec.get("lineage"):
                    # Durable phase identity (2026-09-12): the log itself says
                    # which lineage / phase / start offset it was written under,
                    # so a WAL-only recovery (no snapshot) checks identity, not
                    # just a floor. Compared after replay; last record wins.
                    _wal_lineage = rec
                    continue
                if rec.get("ms_only"):
                    self.lr_max_step = max(
                        self.lr_max_step, int(rec.get("ms", 0))
                    )
                    self._lr_max_step_durable = self.lr_max_step
                    continue
                if rec.get("phase_complete"):
                    # Durable phase end (see grant()): replayed exactly
                    # like a grant append -- a crash after this fsync'd
                    # line never re-opens the phase.
                    self.phase_complete = True
                    self.phase_completed_at = float(rec.get("at", 0.0) or 0.0)
                    self.cursor = max(self.cursor, int(rec.get("cur", 0)))
                    continue
                if rec.get("handoff_in"):
                    # Imported predecessor handoff (durable before any grant
                    # that follows it): the latch history is installed
                    # exactly as the import did it -- unless the snapshot
                    # already carries this digest (then it also carries the
                    # per-box mints made AFTER the import; re-installing the
                    # document would rewind them).
                    doc = dict(rec["doc"])
                    if self.handoff_digest != str(doc.get("digest", "") or ""):
                        self._install_handoff(doc, at=float(rec.get("t", 0.0) or 0.0))
                    continue
                if rec.get("handoff_out"):
                    # The frozen export is the retired authority's schedule
                    # record: restore its LR fields from it (a WAL-only
                    # recovery would otherwise answer old-phase consumers
                    # with no epochs and re-latch on a replayed grant).
                    self.retired = True
                    self.handoff_doc = dict(rec["doc"])
                    self._restore_frozen_export(self.handoff_doc)
                    continue
                if rec.get("completed_tokens"):
                    old = self.completed_tokens.get(rec["key"], {})
                    self.completed_tokens[rec["key"]] = {k: max(old.get(k, 0), v) for k, v in rec["counts"].items()}
                    continue
                if rec.get("phase_ack"):
                    ack = dict(rec["ack"])
                    self.phase_acks[int(rec["b"])] = ack
                    if int(ack.get("done", -1)) >= 0:
                        dk = (int(rec["b"]), int(rec["i"]))
                        self.done[dk] = max(self.done.get(dk, -1), int(ack["done"]))
                    continue
                key = (int(rec["b"]), int(rec["i"]), int(rec["k"]))
                if "d" in rec and int(rec["d"]) >= 0:
                    dk = (key[0], key[1])
                    self.done[dk] = max(self.done.get(dk, -1), int(rec["d"]))
                # LR max-step WAL replay (Review r3 merge flip 1): every
                # grant append records the acknowledged fleet maximum at
                # append time ("ms"; absent on pre-flip records). Taking
                # the max over EVERY record — snapshot-covered grants
                # included — reconstructs the exact acknowledged value,
                # so a relaunched authority can never latch a LOWER
                # effective step than a crashed one would have.
                self.lr_max_step = max(
                    self.lr_max_step, int(rec.get("ms", 0))
                )
                self._lr_max_step_durable = self.lr_max_step
                if key not in self.grants:
                    self.grants[key] = (int(rec["s"]), int(rec["c"]))
                    self.cursor = max(self.cursor, int(rec["cur"]) + 1)
                    _wal_min_cur = int(rec["cur"]) if _wal_min_cur is None else min(_wal_min_cur, int(rec["cur"]))
        _adopting = _lineage_adopted or os.environ.get("MESH_SHARD_ADOPT_LINEAGE", "0").strip() == "1"
        if _wal_lineage is not None:
            for name in ("n_samples", "shard_samples", "n_shards"):
                # Geometry is never adopted (the snapshot rule): a log written
                # under another shard domain maps its cursors onto other bytes.
                if name in _wal_lineage and int(_wal_lineage[name]) != getattr(self, name):
                    raise ValueError(
                        f"grant log lineage record {name}={_wal_lineage[name]} != derived "
                        f"{getattr(self, name)}; refuse to mix streams (reset the state "
                        "files at a generation roll)"
                    )
            _wal_wrong = [
                name for name, configured in (
                    ("generation", self.generation), ("run_id", self.run_id), ("corpus", self.corpus),
                    ("phase_covers", self.phase_covers), ("served_tokens_base", self.served_tokens_base),
                    ("start_cursor", self.start_cursor), ("phase_id", self.phase_id),
                    ("grant_permute_seed", self.grant_permute_seed),
                    ("corpus_members_sha256", self.corpus_members_sha256),
                )
                if (str(_wal_lineage.get(name, "")).strip() if isinstance(configured, str) else int(_wal_lineage.get(name, 0) or 0)) != configured
            ]
            if "corpus_members_sha256" in _wal_wrong:
                # Geometry, like n_samples: never adopted.
                raise ValueError(
                    f"grant log lineage record corpus_members_sha256={_wal_lineage.get('corpus_members_sha256')!r} != "
                    f"configured {self.corpus_members_sha256!r}; the member union is geometry and is never adopted "
                    "(reset the state files at a generation roll)")
            if "phase_id" in _wal_wrong:
                raise ValueError(
                    f"grant log lineage record phase_id={_wal_lineage.get('phase_id')!r} != configured "
                    f"{self.phase_id!r}; refuse to serve another phase's log (never adopted across phases)")
            if "grant_permute_seed" in _wal_wrong:
                # Schedule identity, never adoptable (Review round-2 #11): the
                # cursor carried over by MESH_SHARD_ADOPT_LINEAGE=1 indexes a
                # permutation; under another seed the same cursor re-serves and
                # skips shards. Matches the snapshot-recovery refusal above.
                raise ValueError(
                    f"grant log lineage record grant_permute_seed={_wal_lineage.get('grant_permute_seed')!r} != "
                    f"configured {self.grant_permute_seed}; the grant order is schedule identity and is never "
                    "adopted (MESH_SHARD_ADOPT_LINEAGE does not apply; reset the state files at a generation roll)")
            if _wal_wrong and not _adopting:
                raise ValueError(
                    "grant log lineage record differs from the configured lineage on "
                    + ",".join(_wal_wrong)
                    + f" ({ {k: _wal_lineage.get(k) for k in _wal_wrong} }); refuse to serve another "
                    "lineage's log (reset the state files, or set MESH_SHARD_ADOPT_LINEAGE=1 to "
                    "carry it deliberately)"
                )
            if _wal_wrong:
                _lineage_adopted = True
        if (
            _wal_lineage is None
            and _wal_min_cur is not None
            and _wal_min_cur < self.start_cursor
            and not _adopting
        ):
            # A LEGACY log (no lineage record) carries no phase identity:
            # grants below the configured start would be replayed
            # idempotently to their old keys and serve shards under the
            # floor. Refuse like the snapshot identity check does. A log
            # whose lineage record matched above may legitimately hold
            # grants below the start: they are the adopted history.
            raise ValueError(
                f"grant log holds allocations from cursor {_wal_min_cur} below the "
                f"configured start_cursor={self.start_cursor}; another lineage's "
                "log (reset the state files, or set MESH_SHARD_ADOPT_LINEAGE=1 "
                "to carry it deliberately)"
            )
        # The start offset is a floor, never a rewind: an adopted lineage
        # keeps its cursor, a fresh one begins exactly at start_cursor.
        self.cursor = max(self.cursor, self.start_cursor)
        _log_new = not self.log_path.exists()
        self._log_fh = self.log_path.open("a")
        if _log_new:
            try:
                _dirfd = os.open(str(self.log_path.parent), os.O_RDONLY)
                try:
                    os.fsync(_dirfd)  # the FILENAME must survive a crash
                finally:
                    os.close(_dirfd)
            except BaseException:
                # Failed dir fsync: remove the file so a constructor
                # retry re-creates AND re-fsyncs (micro-confirm P1 —
                # otherwise the retry sees it existing and skips the
                # only durability point for the filename).
                try:
                    self._log_fh.close()
                    self.log_path.unlink()
                except Exception:  # noqa: BLE001
                    pass
                raise
        self._since_snapshot = 0
        if _log_new or _lineage_adopted or _wal_lineage is None:
            # The log names its own lineage (first record at creation, a
            # fresh record on adoption, and once for a legacy log that has
            # none): WAL-only recovery compares against the LAST one.
            self._append_lineage()
        if not self.state_path.exists() or _lineage_adopted:
            # Adoption is durable IMMEDIATELY: a crash between adopt and
            # the next periodic snapshot must not resurrect the old
            # lineage refusal on the following restart.
            self._persist()
        self.last_request: dict[int, float] = {}
        # Outstanding-grant ledger index (WP F): (box, incarnation) -> the
        # seqs granted to it, so /status and the refusal document cost
        # O(boxes), not O(grants).
        self._grants_by_inc: dict[tuple[int, int], list[int]] = {}
        for (b, i, k) in self.grants:
            self._grants_by_inc.setdefault((b, i), []).append(k)

    def accept_lambda_lr(self, state, *, box: int) -> None:
        """Validate transitions and durably record identity before allocation."""
        from mesh.runtime.lambda_lr import validate_echo, echo_identity
        validate_echo(state, self.lr_thresholds)
        spec, sequence, multiplier = echo_identity(state)
        with self._lock:
            if self.lambda_lr_spec is not None and self.lambda_lr_spec != spec:
                raise ValueError("lambda LR spec mismatch")
            served = self._served_tokens()
            if any(int(mark) > served for mark, step in state["epoch_latch"]):
                raise ValueError("lambda LR fired mark exceeds authority served cursor")
            recorded = self.lambda_lr_controls
            if recorded is not None:
                recorded_sequence, recorded_multiplier = recorded
                if sequence == recorded_sequence and multiplier != recorded_multiplier:
                    raise ValueError("lambda LR multiplier mismatch at controls sequence " + str(sequence))
                if sequence < recorded_sequence:
                    # Boxes install controls asynchronously. Warn at most once
                    # per box per minute, regardless of intervening sequences.
                    now = time.monotonic()
                    last = self._lambda_lr_transition_warnings.get(box)
                    if last is None or now - last >= 60.0:
                        self._lambda_lr_transition_warnings[box] = now
                        logging.getLogger(__name__).warning(
                            "lambda LR controls transition box=%s reported_sequence=%s authority_sequence=%s",
                            box, sequence, recorded_sequence,
                        )
            updated = ([sequence, multiplier] if recorded is None or sequence > recorded[0] else recorded)
            if self.lambda_lr_spec == spec and updated == recorded:
                return
            old_spec = self.lambda_lr_spec
            self.lambda_lr_spec = spec
            self.lambda_lr_controls = updated
            try:
                self._persist()
            except Exception:
                self.lambda_lr_spec = old_spec
                self.lambda_lr_controls = recorded
                raise

    def _persist(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        with tmp.open("w") as fh:
            fh.write(json.dumps(
                {
                    "cursor": self.cursor,
                    "grant_permute_seed": int(self.grant_permute_seed),
                    "corpus_members_sha256": self.corpus_members_sha256,
                    "n_shards": self.n_shards,
                    "n_samples": self.n_samples,
                    "shard_samples": self.shard_samples,
                    # Lineage binding (B20): the cursor is only meaningful
                    # under the generation/run/corpus it accumulated in.
                    "generation": self.generation,
                    "run_id": self.run_id,
                    "corpus": self.corpus,
                    # LR epoch latch (B18): durable BEFORE it is echoed.
                    "lambda_lr_spec": self.lambda_lr_spec,
                    "lambda_lr_controls": self.lambda_lr_controls,
                    "lr_thresholds": list(self.lr_thresholds),
                    "lr_epoch_steps": list(self.lr_epoch_steps),
                    "lr_max_step": int(self.lr_max_step),
                    # Phase budget identity + durable phase end.
                    "phase_covers": int(self.phase_covers),
                    "served_tokens_base": int(self.served_tokens_base),
                    "start_cursor": int(self.start_cursor),
                    "phase_complete": bool(self.phase_complete),
                    "phase_completed_at": float(self.phase_completed_at),
                    # Phase chain + handoff state (WP F).
                    "phase_id": self.phase_id,
                    "predecessor": self.predecessor,
                    "on_exhaustion": self.on_exhaustion,
                    "close_policy": self.close_policy,
                    "handoff_digest": self.handoff_digest,
                    "handoff_imported_at": float(self.handoff_imported_at),
                    "handoff_doc": self.handoff_doc,
                    "retired": bool(self.retired),
                    "lr_epochs_imported": int(self.lr_epochs_imported),
                    "done": {f"{b}:{i}": int(s) for (b, i), s in self.done.items()},
                    "completed_tokens": self.completed_tokens,
                    "phase_acks": {str(b): dict(a) for b, a in self.phase_acks.items()},
                    # Per-box effective steps (durable BEFORE echo, like
                    # the fleet-wide latch) and last reported steps.
                    "lr_epoch_box_steps": {
                        str(b): list(v)
                        for b, v in self.lr_epoch_box_steps.items()
                    },
                    "lr_box_steps": {
                        str(b): int(s) for b, s in self.lr_box_steps.items()
                    },
                    "grants": {
                        f"{b}:{i}:{k}": list(v)
                        for (b, i, k), v in self.grants.items()
                    },
                },
            ))
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(self.state_path)
        _dirfd = os.open(str(self.state_path.parent), os.O_RDONLY)
        try:
            os.fsync(_dirfd)
        finally:
            os.close(_dirfd)
        self._since_snapshot = 0

    def _append_lineage(self) -> None:
        """WAL the phase/lineage identity (durable before any grant that
        follows it); replay reads the LAST such record. A torn append is
        rolled back like every other record kind."""
        rec = json.dumps({
            "lineage": 1, "generation": self.generation, "run_id": self.run_id, "corpus": self.corpus,
            "phase_covers": int(self.phase_covers), "served_tokens_base": int(self.served_tokens_base),
            "start_cursor": int(self.start_cursor), "n_shards": int(self.n_shards),
            "shard_samples": int(self.shard_samples), "n_samples": int(self.n_samples),
            "phase_id": self.phase_id, "predecessor": self.predecessor,
            "grant_permute_seed": int(self.grant_permute_seed),
            "corpus_members_sha256": self.corpus_members_sha256,
            "t": round(time.time(), 3),
        })
        pos = self._log_fh.tell()
        try:
            self._log_fh.write(rec + "\n")
            self._log_fh.flush()
            os.fsync(self._log_fh.fileno())
        except BaseException:
            try:
                self._log_fh.truncate(pos)
                self._log_fh.seek(pos)
                self._log_fh.flush()
                os.fsync(self._log_fh.fileno())
            except BaseException as rollback_exc:
                raise SystemExit(
                    "shard-authority log rollback FAILED after a torn lineage "
                    f"append at offset {pos}: {rollback_exc!r}"
                ) from rollback_exc
            raise

    def _append_ms_only(self) -> None:
        """WAL an acknowledged max-step advance with NO grant mutation.
        Same durable-before-ack contract as _append_grant; replay takes
        the max over "ms" and otherwise ignores the record."""
        rec = json.dumps({"ms_only": 1, "ms": int(self.lr_max_step), "t": round(time.time(), 3)})
        pos = self._log_fh.tell()
        try:
            self._log_fh.write(rec + "\n")
            self._log_fh.flush()
            os.fsync(self._log_fh.fileno())
            self._lr_max_step_durable = int(self.lr_max_step)
        except BaseException:
            # Review r5: rollback must be DURABLE (truncate + flush +
            # fsync) or the torn partial line concatenates with the
            # next fsync'd grant append and replay discards BOTH — a
            # later ACKed grant vanishing is exactly the corruption
            # class the grant path's rollback already prevents. A
            # rollback that itself fails leaves an untrustworthy log:
            # FAIL-STOP the authority (the respawn loop restarts it
            # into replay, which is the recovery path).
            try:
                self._log_fh.truncate(pos)
                self._log_fh.seek(pos)
                self._log_fh.flush()
                os.fsync(self._log_fh.fileno())
            except BaseException as rollback_exc:
                raise SystemExit(
                    "shard-authority log rollback FAILED after a torn "
                    f"ms_only append at offset {pos}: {rollback_exc!r} "
                    "— refusing to continue on an untrustworthy log"
                ) from rollback_exc
            raise

    def _append_phase_complete(self) -> None:
        """WAL the phase end DURABLY BEFORE the first refusal is answered
        (same contract as _append_grant): a crash between the decision
        and the persist must replay as "complete" -- otherwise a
        restarted authority would hand out cover N+1 to a fleet that was
        already told to finish. Rollback on failure is durable, like
        _append_ms_only; a failed rollback fail-stops the authority."""
        rec = json.dumps({
            "phase_complete": 1, "cur": int(self.cursor),
            "at": float(self.phase_completed_at), "ms": int(self.lr_max_step),
        })
        pos = self._log_fh.tell()
        try:
            self._log_fh.write(rec + "\n")
            self._log_fh.flush()
            os.fsync(self._log_fh.fileno())
        except BaseException:
            try:
                self._log_fh.truncate(pos)
                self._log_fh.seek(pos)
                self._log_fh.flush()
                os.fsync(self._log_fh.fileno())
            except BaseException as rollback_exc:
                raise SystemExit(
                    "shard-authority log rollback FAILED after a torn "
                    f"phase_complete append at offset {pos}: {rollback_exc!r}"
                ) from rollback_exc
            raise

    def _append_record(self, rec: dict, *, what: str) -> None:
        """WAL one rare, grant-free record (handoff in/out, phase ack) with
        the durable-rollback contract of _append_ms_only."""
        line = json.dumps(rec)
        pos = self._log_fh.tell()
        try:
            self._log_fh.write(line + "\n")
            self._log_fh.flush()
            os.fsync(self._log_fh.fileno())
        except BaseException:
            try:
                self._log_fh.truncate(pos)
                self._log_fh.seek(pos)
                self._log_fh.flush()
                os.fsync(self._log_fh.fileno())
            except BaseException as rollback_exc:
                # Under ThreadingHTTPServer a SystemExit ends only this
                # request thread; an untrustworthy log must stop the whole
                # authority (the supervisor respawns into replay), as
                # _append_grant does.
                print(
                    f"shard_authority FATAL: log rollback failed after a torn {what} append at offset "
                    f"{pos}: {rollback_exc!r}; exiting for clean replay",
                    flush=True,
                )
                os._exit(23)
            raise

    def _append_grant(self, key: tuple, value: tuple) -> None:
        """DURABLE BEFORE ACK: the line is fsync'd before the grant
        enters RAM or is returned. On ANY failure the file is truncated
        back to its pre-write length (confirm-round P0: a flushed-but-
        unfsynced record with RAM unmutated would be replayed after
        restart and could hand the same visit to two keys)."""
        rec = json.dumps({
            "b": key[0], "i": key[1], "k": key[2],
            "s": value[0], "c": value[1], "cur": self.cursor,
            # Outstanding-grant ledger (WP F): the highest seq this
            # (box, incarnation) reported consumed at append time.
            "d": int(self.done.get((key[0], key[1]), -1)),
            # Review r3 merge flip 1: WAL the acknowledged fleet max step
            # in the SAME fsync'd append. RAM-only mutation lost it on
            # crash, and a relaunched authority latching from a rewound
            # max could mint a LOWER effective step than the fleet was
            # already promised. Replay takes the max over all records.
            "ms": int(self.lr_max_step),
            # Wall clock of the append (2026-09-12): lets an operator map a
            # past time to a cursor (ops/fleet/data_authority_cursor.py);
            # replay ignores it.
            "t": round(time.time(), 3),
        })
        pos = self._log_fh.tell()
        try:
            self._log_fh.write(rec + "\n")
            self._log_fh.flush()
            os.fsync(self._log_fh.fileno())
            self._lr_max_step_durable = int(self.lr_max_step)
        except BaseException:
            try:
                self._log_fh.seek(pos)
                self._log_fh.truncate(pos)
                self._log_fh.flush()
                os.fsync(self._log_fh.fileno())
            except BaseException:
                # DOUBLE FAILURE (micro-confirm P0): an unacked record
                # may now be durable while RAM is unmutated — continuing
                # to serve could duplicate its visit. CRASH deliberately:
                # the supervisor respawns, replay makes the DISK the
                # truth, and the requester's retry receives the recorded
                # grant idempotently. Never serve in this state.
                print(
                    "shard_authority FATAL: append rollback failed; "
                    "exiting for clean replay",
                    flush=True,
                )
                os._exit(23)
            raise

    def _maybe_latch_lr_epochs(self) -> None:
        """Latch newly crossed LR thresholds (caller holds the lock).

        Effective step = (max completed_step any box has reported) + the
        safety horizon, so every box that keeps granting learns the epoch
        BEFORE the step it takes effect at. The latch is persisted BEFORE
        it can be echoed: a crash between the grant append and this
        persist re-derives the latch on the next grant (never having
        echoed anything), while a crash after it replays the identical
        effective step forever.

        FAIL-STOP (Review r3 merge flip 2): persistence-uncertainty must
        never expose a volatile latch. The new steps install under the
        lock (no reader can observe them: lr_state/status/grant all take
        it), persistence runs, and on ANY persistence failure the
        install rolls back and the failure raises out of the grant — a
        failed grant is recoverable (the client retries and the retry
        re-attempts the latch), a volatile latch echoed once is a
        permanent fleet LR fork. Announcement prints only after the
        durability point.
        """
        if not self.lr_thresholds or self.seq_len <= 0 or self.retired:
            # Retired: the frozen export IS the schedule record; nothing
            # may be latched behind it.
            return
        served_tokens = self._served_tokens()
        base = len(self.lr_epoch_steps)
        new_steps: list[int] = []
        while base + len(new_steps) < len(self.lr_thresholds):
            index = base + len(new_steps)
            if served_tokens < self.lr_thresholds[index]:
                break
            new_steps.append(
                max(0, int(self.lr_max_step)) + self.lr_epoch_horizon_steps
            )
        if not new_steps:
            return
        self.lr_epoch_steps.extend(new_steps)
        try:
            self._persist()  # durable BEFORE the first echo
        except BaseException:
            # Roll the in-memory latch back so a retry sees it as NOT
            # latched and re-attempts persistence — the retry-sees-
            # complete-and-echoes-volatile window is exactly the bug.
            del self.lr_epoch_steps[base:]
            raise
        for offset, effective_step in enumerate(new_steps):
            index = base + offset
            print(
                "shard_authority_lr_epoch_LATCHED "
                f"epoch={index + 1} threshold={self.lr_thresholds[index]} "
                f"effective_step={effective_step} "
                f"max_step={self.lr_max_step} "
                f"horizon={self.lr_epoch_horizon_steps} "
                f"served_tokens={served_tokens}",
                flush=True,
            )

    def _mint_box_epochs(self, box: int, completed_step: int) -> None:
        """Per-box effective steps for every crossed epoch this box has
        not been minted for yet (caller holds the lock; 2026-09-09).

        Minted at the box's first grant AFTER the crossing as (the step
        it reports on that grant) + horizon: the box learns the step in
        this very response, before it reaches it, and applies the
        multiplier at exactly that step -- fleet-simultaneous in wall
        time within one grant window + horizon, regardless of how far
        the boxes' step counters have drifted apart. A box that reports
        no step (pre-feature client, ``step=-1``) keeps the fleet-wide
        latched step. Persisted BEFORE the echo with the same fail-stop
        rollback as the fleet-wide latch.
        """
        if not self.lr_epoch_steps or self.retired:
            # Retired (handoff exported): the successor holds the one
            # authoritative schedule record; never-minted boxes get the
            # fleet-wide (historical) steps from lr_state.
            return
        have = list(self.lr_epoch_box_steps.get(box, []))
        missing = len(self.lr_epoch_steps) - len(have)
        if missing <= 0:
            return
        reported = int(completed_step)
        if reported < 0:
            reported = int(self.lr_box_steps.get(box, -1))
        minted: list[int] = []
        for index in range(len(have), len(self.lr_epoch_steps)):
            fleet_step = int(self.lr_epoch_steps[index])
            if index < self.lr_epochs_imported:
                # IMPORTED epoch (crossed in an earlier phase): a box the
                # predecessor never minted for must apply it NOW, never at
                # reported + horizon -- a future step would send its LR
                # back UP until then (PHASE_TRANSITION.md 3.1, per-box
                # variant). min(fleet, reported) is at or before its
                # current step on either scale.
                minted.append(min(fleet_step, reported) if reported >= 0 else fleet_step)
            elif reported < 0:
                minted.append(fleet_step)
            else:
                minted.append(reported + self.lr_epoch_horizon_steps)
        self.lr_epoch_box_steps[box] = have + minted
        try:
            self._persist()  # durable BEFORE the first echo
        except BaseException:
            if have:
                self.lr_epoch_box_steps[box] = have
            else:
                self.lr_epoch_box_steps.pop(box, None)
            raise
        print(
            "shard_authority_lr_epoch_BOX_MINTED "
            f"box={box} epochs={len(have) + missing} "
            f"effective_steps={self.lr_epoch_box_steps[box]} "
            f"reported_step={reported} "
            f"fleet_steps={self.lr_epoch_steps} "
            f"horizon={self.lr_epoch_horizon_steps}",
            flush=True,
        )

    def lr_state(self, box: int | None = None) -> dict:
        """LR epoch latch echo for /grant and /status.

        ``box`` (a /grant) selects that box's PER-BOX effective steps
        (``lr_epoch_scope`` = "box"); without a box, or for a box never
        minted, the fleet-wide latched steps are echoed ("fleet").

        VERSIONED, ALWAYS PRESENT (Review r3 merge flip 3): a current
        authority echoes ``lr_thresholds`` unconditionally — an EMPTY
        list is the authoritative "this authority is configured with no
        thresholds" statement, distinguishable from a pre-feature binary
        whose response simply lacks the fields. Clients treat MISSING
        fields as pre-feature (per-box fallback + loud warning) but a
        PRESENT empty list as authoritative and mismatch-check it
        against their trainer flags — an unconfigured-but-current
        authority can no longer slip past the threshold-mismatch
        refusal. ``lr_feature_version`` stamps the echo contract.
        """
        with self._lock:
            steps = list(self.lr_epoch_steps)
            doc = {
                "lr_feature_version": 1,
                "lr_thresholds": list(self.lr_thresholds),
                "lr_epoch": len(steps),
                "lr_epoch_steps": steps,
                # Durable prefix of the configured token thresholds. Cooldown
                # consumers use these boundaries, never per-box effective steps.
                "lr_epoch_token_boundaries": list(self.lr_thresholds[:len(steps)]),
            }
            if box is not None and int(box) in self.lr_epoch_box_steps:
                steps = list(self.lr_epoch_box_steps[int(box)])
                doc["lr_epoch"] = len(steps)
                doc["lr_epoch_steps"] = steps
                doc["lr_epoch_scope"] = "box"
            elif box is not None:
                doc["lr_epoch_scope"] = "fleet"
            return doc

    def grant(
        self, box: int, seq: int,
        n_samples: int = 0, shard_samples: int = 0,
        incarnation: int = 0,
        completed_step: int = -1,
        done: int = -1,
        corpus_members_sha256: str = "",
    ) -> tuple[int, int]:
        """``incarnation`` scopes the idempotency key per LAUNCH: a
        trainer relaunched within the same generation restarts its local
        seq at 0 — without the salt, idempotency would replay its old
        grants (double-training). A fresh incarnation draws fresh shards;
        the abandoned incarnation's grants become bounded at-most-once
        loss, never a double visit. ``done`` (WP F): the highest seq this
        (box, incarnation) has fully consumed -- the outstanding-grant
        ledger's ack; -1 = not reported."""
        box, seq = int(box), int(seq)
        if seq < 0 or seq > self.seq_horizon:
            raise ValueError(f"seq {seq} outside [0, {self.seq_horizon}]")
        with self._lock:
            # Geometry echoes are REQUIRED (Review grant-round P1#6: the
            # truthy-only comparison let zero-fields bypass): a client
            # computing a different layout maps the SAME grant onto
            # DIFFERENT bytes.
            if int(n_samples) != self.n_samples:
                raise ValueError(
                    f"geometry mismatch: client n_samples={n_samples} "
                    f"authority {self.n_samples}"
                )
            if int(shard_samples) != self.shard_samples:
                raise ValueError(
                    f"geometry mismatch: client shard_samples="
                    f"{shard_samples} authority {self.shard_samples}"
                )
            if str(corpus_members_sha256 or "").strip().lower() != self.corpus_members_sha256:
                # Corpus members (2026-09-16): the union's member list is
                # geometry -- same n_samples, other member order/sizes =
                # the same grant on different bytes.
                raise ValueError(
                    "geometry mismatch: client corpus_members_sha256="
                    f"{str(corpus_members_sha256 or '')[:16]!r} authority "
                    f"{self.corpus_members_sha256[:16]!r}"
                )
            self.last_request[box] = time.time()
            if int(completed_step) >= 0:
                self.lr_max_step = max(
                    self.lr_max_step, int(completed_step)
                )
                self.lr_box_steps[box] = max(
                    self.lr_box_steps.get(box, -1), int(completed_step)
                )
            key = (box, int(incarnation), seq)
            existing = self.grants.get(key)
            if existing is not None:
                # The ack rides only on SERVED requests (a refused window's
                # iteration is dropped whole, so its ack would credit a
                # window the box never finished).
                self._ack_done(box, int(incarnation), int(done))
                # Idempotent replay still latches: a crash between the
                # grant append and the latch persist replays the cursor
                # past the threshold with no latch on disk.
                # Review r4 merge flip: a replay that ADVANCED the fleet
                # max step must WAL it before the ACK — the replay path
                # skips _append_grant, so without this a duplicate
                # grant acknowledges a max the disk never saw and a
                # relaunch latches from a rewound max. A dedicated
                # ms-only record (never a grant re-append, which would
                # advance the replayed cursor off-by-one via its "cur").
                if self.lr_max_step > self._lr_max_step_durable:
                    self._append_ms_only()
                self._maybe_latch_lr_epochs()
                self._mint_box_epochs(box, int(completed_step))
                return int(existing[0]), int(existing[1])
            if self.predecessor and not self.handoff_digest:
                # A successor phase allocates NOTHING before the handoff
                # (2.3): without the imported latch history a first grant
                # would re-latch every already-crossed threshold at max
                # step + horizon (LR back UP), and the token base is not
                # yet confirmed continuous. 503, retried by the client.
                raise HandoffPending({
                    "awaiting_handoff": True, "phase_id": self.phase_id,
                    "predecessor": self.predecessor, "generation": self.generation,
                    "run_id": self.run_id,
                })
            if self.phase_end_cursor is not None and (
                self.phase_complete or self.cursor >= self.phase_end_cursor
            ):
                # The phase budget is spent: refuse every NEW key. The
                # first refusal makes the end durable (WAL + snapshot)
                # before it is answered; a persist failure raises out of
                # grant() with RAM rolled back so the client's retry
                # re-attempts it (the same fail-stop contract as the LR
                # latch). Replays of granted keys were served above.
                if not self.phase_complete:
                    self.phase_complete = True
                    self.phase_completed_at = time.time()
                    try:
                        self._append_phase_complete()
                        self._persist()
                    except BaseException:
                        self.phase_complete = False
                        self.phase_completed_at = 0.0
                        raise
                    print(
                        "shard_authority_phase_COMPLETE "
                        f"cursor={self.cursor} phase_covers={self.phase_covers} "
                        f"n_shards={self.n_shards} "
                        f"served_samples={self._served_samples()} "
                        f"served_tokens={self._served_tokens()} "
                        f"served_tokens_base={self.served_tokens_base} "
                        f"refused_box={box} seq={seq} outcome={self.outcome}",
                        flush=True,
                    )
                # Latch any threshold the FINAL cursor crossed (Review WP F
                # P1: the last grant can be WAL-durable while the crash
                # preceded its latch persist; recovery then reaches the
                # end with the latch missing and the first refusal would
                # export an incomplete history), then mint this box's
                # per-box steps BEFORE refusing: a threshold keyed exactly
                # to the phase end crosses at the LAST grant, which this
                # box may not have made; the refusal is its first contact
                # after the crossing, and the step it gets here is the
                # step the successor imports (one schedule record). Both
                # are no-ops once retired.
                self._maybe_latch_lr_epochs()
                self._mint_box_epochs(box, int(completed_step))
                raise PhaseComplete(self.phase_document(box=box, incarnation=int(incarnation)))
            self._ack_done(box, int(incarnation), int(done))
            shard = self._shard_for_cursor(self.cursor)
            cover = self.cursor // self.n_shards
            self._append_grant(key, (shard, cover))  # raises => no mutation
            self.cursor += 1
            self.grants[key] = (shard, cover)
            self._grants_by_inc.setdefault((box, int(incarnation)), []).append(seq)
            self._maybe_latch_lr_epochs()
            self._mint_box_epochs(box, int(completed_step))
            self._since_snapshot += 1
            if self._since_snapshot >= 1000:
                self._persist()
            return shard, cover

    def record_completed_tokens(self, box, incarnation, rank, counts, epoch=0):
        """Monotone per (box, incarnation, rank, report epoch) totals; durable and
        retry-idempotent. ``epoch`` distinguishes trainer processes of one
        incarnation (a same-incarnation restart reports from zero again)."""
        values = {k: int(counts[k]) for k in ('input', 'unmasked', 'abandoned')}
        if (min(values.values()) < 0 or values['unmasked'] > values['input']
                or min(int(box), int(incarnation), int(rank), int(epoch)) < 0):
            raise ValueError('invalid completed-token counters')
        key = f'{int(box)}:{int(incarnation)}:{int(rank)}:{int(epoch)}'
        with self._lock:
            old = self.completed_tokens.get(key, dict(input=0, unmasked=0, abandoned=0))
            values = {k: max(old[k], values[k]) for k in values}
            if values != old:
                self._append_record(dict(completed_tokens=1, key=key, counts=values), what='completed_tokens')
                self.completed_tokens[key] = values
            return {k: sum(v[k] for v in self.completed_tokens.values()) for k in values}

    def _ack_done(self, box: int, incarnation: int, done: int) -> None:
        """Outstanding-grant ledger ack (caller holds the lock): monotone
        per (box, incarnation); -1 = not reported."""
        if done < 0:
            return
        dk = (box, incarnation)
        self.done[dk] = max(self.done.get(dk, -1), done)

    def served_samples(self) -> int:
        """GLOBAL fleet-wide served-sample count = cursor * shard_samples.

        The cursor already IS the fleet-size-invariant progress clock (one
        tick per granted shard visit, regardless of which box pulled it).
        Multiplying by the shard geometry turns it into samples; the client
        multiplies by its seq_len for tokens. Piggybacked on every /grant
        response so the b018 token-keyed LR schedule needs ZERO extra RPCs.
        Grants are counted at allocation (not consumption) — shard-granular
        lead, negligible against multi-hundred-B-token phase boundaries.
        """
        with self._lock:
            return self._served_samples()

    def _served_samples(self) -> int:
        """Samples THIS phase served: cursor ticks above start_cursor."""
        return max(0, self.cursor - self.start_cursor) * self.shard_samples

    def _served_tokens(self) -> int:
        """Schedule-absolute served tokens: earlier phases' token base plus
        THIS phase's samples under THIS phase's sequence length (caller
        holds the lock or accepts a point-in-time read)."""
        return self.served_tokens_base + self._served_samples() * max(0, self.seq_len)

    def served_tokens(self) -> int:
        with self._lock:
            return self._served_tokens()

    def _shard_for_cursor(self, cursor: int) -> int:
        """The shard id the cursor position serves: cursor order, or the seeded permutation."""
        idx = int(cursor) % self.n_shards
        return int(self._grant_perm[idx]) if self._grant_perm is not None else idx

    @property
    def phase_end_cursor(self) -> int | None:
        """First cursor value OUTSIDE this phase (None = unbounded)."""
        if self.phase_covers <= 0:
            return None
        return self.phase_covers * self.n_shards

    @property
    def final_served_tokens(self) -> int | None:
        """The token clock at this phase's close (grant-count based, so
        known in advance) = the successor's served_tokens_base. None when
        unbounded."""
        end = self.phase_end_cursor
        if end is None:
            return None
        return self.served_tokens_base + (end - self.start_cursor) * self.shard_samples * max(0, self.seq_len)

    @property
    def outcome(self) -> str:
        return "advance" if self.on_exhaustion == "advance" else "finish"

    def _outstanding(self, box: int | None = None) -> dict:
        """Allocated - acked per (box, incarnation) (caller holds the lock).
        ``abandoned``: outstanding grants of incarnations a NEWER
        incarnation of the same box superseded (never reclaimed while the
        phase is open, 2.4), plus the seqs boxes DROPPED at the close under
        the drop policy (phase_ack). Tokens = grants x shard_samples x
        seq_len: an upper bound (a window may be partially consumed)."""
        by_inc = {
            (b, i): seqs for (b, i), seqs in self._grants_by_inc.items()
            if box is None or b == box
        }
        newest: dict[int, int] = {}
        for (b, i) in by_inc:
            newest[b] = max(newest.get(b, i), i)
        rows: dict[str, dict] = {}
        totals = {"allocated": 0, "acked": 0, "outstanding": 0, "abandoned": 0, "dropped": 0}
        tokens_per_grant = self.shard_samples * max(0, self.seq_len)
        for (b, i), seqs in sorted(by_inc.items()):
            done = int(self.done.get((b, i), -1))
            outstanding = sorted(k for k in seqs if k > done)
            ack = self.phase_acks.get(b) or {}
            dropped = sorted(int(k) for k in ack.get("dropped_seqs", []) if int(ack.get("incarnation", -1)) == i)
            superseded = i < newest[b]
            abandoned = list(outstanding) if superseded else dropped
            rows[f"{b}:{i}"] = {
                "allocated": len(seqs), "acked": len(seqs) - len(outstanding), "done": done,
                "outstanding_seqs": outstanding, "superseded": superseded,
                "dropped_seqs": dropped, "abandoned": len(abandoned),
                "abandoned_tokens_bound": len(abandoned) * tokens_per_grant,
            }
            totals["allocated"] += len(seqs)
            totals["acked"] += len(seqs) - len(outstanding)
            totals["outstanding"] += len(outstanding)
            totals["abandoned"] += len(abandoned)
            totals["dropped"] += len(dropped)
        totals["abandoned_tokens_bound"] = totals["abandoned"] * tokens_per_grant
        totals["outstanding_tokens_bound"] = totals["outstanding"] * tokens_per_grant
        return {"by_incarnation": rows, "totals": totals, "tokens_per_grant": tokens_per_grant}

    def phase_document(self, box: int | None = None, incarnation: int | None = None) -> dict:
        """The phase record every refused /grant and /status echo (caller
        holds the lock or accepts a point-in-time read). With ``box`` it
        is that box's ADVANCE / FINISH outcome: the successor record (when
        advancing), this box's outstanding grants of THIS phase and the
        close policy that decides what it does with them."""
        end = self.phase_end_cursor
        doc = {
            "phase_complete": bool(self.phase_complete),
            "phase_covers": int(self.phase_covers),
            "phase_end_cursor": end,
            "phase_completed_at": float(self.phase_completed_at),
            "cursor": int(self.cursor),
            "start_cursor": int(self.start_cursor),
            "n_shards": int(self.n_shards),
            "served_samples": self._served_samples(),
            "served_tokens": self._served_tokens(),
            "served_tokens_base": int(self.served_tokens_base),
            "generation": self.generation,
            "run_id": self.run_id,
            "corpus": self.corpus,
            # Phase chain (WP F).
            "phase_id": self.phase_id,
            "predecessor": self.predecessor,
            "outcome": self.outcome if self.phase_complete else "",
            "on_exhaustion": self.on_exhaustion,
            "close_policy": self.close_policy,
            "final_served_tokens": self.final_served_tokens,
            "retired": bool(self.retired),
            "handoff_digest": self.handoff_digest,
            # Corpus members (docs/ops/PHASE_SEAM_FIX.md, seam defect 2): a members
            # client verifies this echo on every 200 answer, the phase-end document
            # included -- without it every members box SystemExit'ed at the seam.
            "corpus_members_sha256": self.corpus_members_sha256,
        }
        if self.phase_complete and self.on_exhaustion == "advance":
            doc["next_phase"] = dict(self.next_phase or {})
        if box is not None:
            b = int(box)
            ledger = self._outstanding(b)
            inc = int(incarnation) if incarnation is not None else -1
            row = ledger["by_incarnation"].get(f"{b}:{inc}", {})
            doc["box"] = b
            doc["incarnation"] = inc
            doc["outstanding_seqs"] = list(row.get("outstanding_seqs", []))
            doc["outstanding_tokens_bound"] = len(row.get("outstanding_seqs", [])) * ledger["tokens_per_grant"]
            doc["phase_ack"] = dict(self.phase_acks.get(b) or {})
        return doc

    # ---- HANDOFF (PHASE_TRANSITION.md 2.3) --------------------------------
    def handoff_export(self) -> dict:
        """The predecessor half of the handoff: freeze this phase's LR latch
        history + final token clock into ONE document, retire (stop
        minting per-box effective steps) and return it. Idempotent: the
        first call WALs and persists the frozen document, every later call
        returns it byte-identical (digest-stable). Refuses (PhaseOpen)
        while the phase is still allocating."""
        with self._lock:
            if self.handoff_doc is not None:
                return dict(self.handoff_doc)
            if not self.phase_complete:
                raise PhaseOpen(
                    f"phase {self.phase_id or '?'} is still open (cursor {self.cursor} of "
                    f"{self.phase_end_cursor}); nothing to hand off yet")
            self._maybe_latch_lr_epochs()     # a recovered authority may not have latched its final crossing yet
            doc = {
                "handoff": HANDOFF_VERSION,
                "phase_id": self.phase_id, "predecessor": self.predecessor,
                "next_phase_id": str((self.next_phase or {}).get("phase_id", "") or ""),
                "generation": self.generation, "run_id": self.run_id, "corpus": self.corpus,
                "seq_len": int(self.seq_len),
                "lr_thresholds": list(self.lr_thresholds),
                "lr_epoch_horizon_steps": int(self.lr_epoch_horizon_steps),
                "lr_epoch_steps": list(self.lr_epoch_steps),
                "lr_epoch_box_steps": {str(b): list(v) for b, v in sorted(self.lr_epoch_box_steps.items())},
                "lr_box_steps": {str(b): int(s) for b, s in sorted(self.lr_box_steps.items())},
                "lr_max_step": int(self.lr_max_step),
                "served_tokens_base": int(self.served_tokens_base),
                "served_samples_final": int(self._served_samples()),
                "served_tokens_final": int(self._served_tokens()),
                "cursor_final": int(self.cursor),
                "phase_end_cursor": self.phase_end_cursor,
                "phase_completed_at": float(self.phase_completed_at),
                "exported_at": round(time.time(), 3),
            }
            doc["digest"] = handoff_digest(doc)
            self._append_record({"handoff_out": 1, "doc": doc, "t": round(time.time(), 3)}, what="handoff_out")
            self.retired = True
            self.handoff_doc = dict(doc)
            try:
                self._persist()
            except BaseException:
                # The WAL line is durable; replay re-installs it. RAM matches.
                pass
            print(
                f"shard_authority_handoff_EXPORTED phase={self.phase_id!r} -> {doc['next_phase_id']!r} "
                f"epochs={len(doc['lr_epoch_steps'])} boxes={len(doc['lr_epoch_box_steps'])} "
                f"served_tokens_final={doc['served_tokens_final']} digest={doc['digest'][:16]}",
                flush=True,
            )
            return dict(doc)

    def _restore_frozen_export(self, doc: dict) -> None:
        """Restore a retired authority's LR fields from its own frozen
        export (constructor replay; the export was taken after every latch
        and mint, so it is at least as complete as any snapshot)."""
        self.lr_epoch_steps = [int(v) for v in doc.get("lr_epoch_steps", [])]
        self.lr_epoch_box_steps = {
            int(b): [int(v) for v in list(steps)][: len(self.lr_epoch_steps)]
            for b, steps in dict(doc.get("lr_epoch_box_steps", {}) or {}).items()
        }
        for b, st in dict(doc.get("lr_box_steps", {}) or {}).items():
            self.lr_box_steps[int(b)] = max(self.lr_box_steps.get(int(b), -1), int(st))
        self.lr_max_step = max(self.lr_max_step, int(doc.get("lr_max_step", 0) or 0))
        self._lr_max_step_durable = max(self._lr_max_step_durable, self.lr_max_step)

    def _install_handoff(self, doc: dict, *, at: float) -> None:
        """Install an imported handoff into RAM (caller holds the lock or is
        the constructor's replay). Validation happened in handoff_import."""
        self.lr_epoch_steps = [int(v) for v in doc.get("lr_epoch_steps", [])]
        self.lr_epochs_imported = len(self.lr_epoch_steps)
        self.lr_epoch_box_steps = {
            int(b): [int(v) for v in list(steps)][: len(self.lr_epoch_steps)]
            for b, steps in dict(doc.get("lr_epoch_box_steps", {}) or {}).items()
        }
        for b, s in dict(doc.get("lr_box_steps", {}) or {}).items():
            self.lr_box_steps[int(b)] = max(self.lr_box_steps.get(int(b), -1), int(s))
        self.lr_max_step = max(self.lr_max_step, int(doc.get("lr_max_step", 0) or 0))
        self._lr_max_step_durable = max(self._lr_max_step_durable, self.lr_max_step)
        self.handoff_digest = str(doc.get("digest", "") or "")
        self.handoff_imported_at = float(at)

    def handoff_import(self, doc: dict) -> dict:
        """The successor half: import the predecessor's latch history under
        the SAME threshold list and confirm the token clock is continuous.
        Never copies allocation state (cursor, grants, phase_complete stay
        this phase's own). Idempotent on the same digest; refuses a second,
        different handoff, a wrong predecessor, threshold-list drift, a base
        discontinuity, a bad digest, or an authority that already
        allocated / latched on its own."""
        doc = dict(doc)
        if int(doc.get("handoff", 0) or 0) != HANDOFF_VERSION:
            raise ValueError(f"handoff document version {doc.get('handoff')!r} != {HANDOFF_VERSION}")
        digest = str(doc.get("digest", "") or "")
        if not digest or handoff_digest(doc) != digest:
            raise ValueError("handoff digest does not verify")
        with self._lock:
            if not self.predecessor:
                raise ValueError(f"phase {self.phase_id!r} declares no predecessor; refusing a handoff")
            if str(doc.get("phase_id", "")) != self.predecessor:
                raise ValueError(
                    f"handoff from phase {doc.get('phase_id')!r} but this phase's predecessor is {self.predecessor!r}")
            if self.handoff_digest:
                if self.handoff_digest == digest:
                    return {"imported": True, "duplicate": True, "digest": digest, "phase_id": self.phase_id}
                raise ValueError(
                    f"a different handoff ({self.handoff_digest[:16]}) is already imported; refusing {digest[:16]}")
            for name in ("generation", "run_id"):
                if str(doc.get(name, "") or "") != getattr(self, name):
                    raise ValueError(f"handoff {name}={doc.get(name)!r} != this authority's {getattr(self, name)!r}")
            thresholds = tuple(int(v) for v in doc.get("lr_thresholds", []))
            if thresholds != self.lr_thresholds:
                raise ValueError(
                    f"handoff lr_thresholds={thresholds!r} != this phase's {self.lr_thresholds!r}: the latch history "
                    "is LR schedule identity; a phase table seals ONE threshold list (PHASE_TRANSITION.md 3.1)")
            final = int(doc.get("served_tokens_final", -1))
            if final != self.served_tokens_base:
                raise ValueError(
                    f"handoff served_tokens_final={final} != this phase's served_tokens_base={self.served_tokens_base}: "
                    "the token clock would be discontinuous")
            steps = [int(v) for v in doc.get("lr_epoch_steps", [])]
            if len(steps) > len(self.lr_thresholds):
                raise ValueError(f"handoff carries {len(steps)} latched epochs for {len(self.lr_thresholds)} thresholds")
            if self.grants or self.cursor != self.start_cursor or self.lr_epoch_steps or self.phase_complete:
                raise ValueError(
                    "this authority already allocated or latched on its own (cursor "
                    f"{self.cursor}, grants {len(self.grants)}, epochs {len(self.lr_epoch_steps)}); a handoff must "
                    "land on a fresh phase state")
            at = time.time()
            self._append_record({"handoff_in": 1, "doc": doc, "t": round(at, 3)}, what="handoff_in")
            self._install_handoff(doc, at=at)
            try:
                self._persist()
            except BaseException:
                pass    # the WAL line is durable and replays identically
            print(
                f"shard_authority_handoff_IMPORTED phase={self.phase_id!r} <- {self.predecessor!r} "
                f"epochs={len(steps)} boxes={len(self.lr_epoch_box_steps)} base={self.served_tokens_base} "
                f"digest={digest[:16]}",
                flush=True,
            )
            return {"imported": True, "duplicate": False, "digest": digest, "phase_id": self.phase_id,
                    "lr_epoch": len(steps), "lr_epoch_box_steps": len(self.lr_epoch_box_steps)}

    # ---- the request-routing surface shared with PhaseChainAuthority ------
    def route(self, *, n_samples: int = 0, shard_samples: int = 0, corpus_members_sha256: str = "",
              phase_id: str = "") -> "GrantAuthority":
        """The authority a /grant request is answered by: a single-phase
        authority answers everything itself (its ``grant`` does the geometry
        refusal exactly as before, and the CLIENT refuses a wrong phase_id
        echo loudly -- the pre-chain contract, unchanged). Only the chain
        routes by the phase echo."""
        return self

    def after_phase_complete(self, target: "GrantAuthority", *, box: int = -1) -> None:
        """Hook run after a /grant was refused with the phase-end document
        (the chain switches phases here); a single authority has nothing to do."""
        return None

    @classmethod
    def from_phase_table(cls, table, phase_id: str, *, state_path, grant_permute_seed: int = 0,
                         generation: str | None = None, run_id: str | None = None,
                         seq_horizon: int = 10_000_000, lr_thresholds=None,
                         lr_epoch_horizon_steps: int | None = None) -> "GrantAuthority":
        """The authority of ONE phase of a sealed ``mesh.data.phase_table.PhaseTable``,
        exactly as ``__main__`` builds it from ``PhaseTable.authority_env`` (the
        chain builds every successor through this, so the two paths cannot drift).
        ``lr_thresholds`` / ``lr_epoch_horizon_steps``: the sealed CONTRACT's list
        when it extends the table's (DATA_AUTHORITY.json carries the wrappers'
        anneal start too; the trainer flags demand exactly that list)."""
        phase = table.phase(str(phase_id))
        thresholds = tuple(int(v) for v in (table.lr_thresholds if lr_thresholds is None else lr_thresholds))
        if not set(table.lr_thresholds) <= set(thresholds):
            raise ValueError(f"lr_thresholds {sorted(thresholds)} do not include the sealed table's {list(table.lr_thresholds)}")
        return cls(
            state_path=state_path, n_samples=int(phase.n_samples), shard_samples=int(phase.shard_samples),
            seq_horizon=int(seq_horizon),
            generation=str(table.generation if generation is None else generation),
            run_id=str(table.run_id if run_id is None else run_id), corpus=phase.corpus,
            seq_len=int(phase.seq_len), lr_thresholds=thresholds,
            lr_epoch_horizon_steps=int(table.lr_epoch_horizon_steps if lr_epoch_horizon_steps is None else lr_epoch_horizon_steps),
            phase_covers=int(phase.phase_covers), served_tokens_base=int(phase.served_tokens_base),
            start_cursor=int(phase.start_cursor), grant_permute_seed=int(grant_permute_seed),
            phase_id=phase.phase_id, predecessor=phase.predecessor, on_exhaustion=phase.on_exhaustion,
            close_policy=phase.close_policy, next_phase=table.next_phase_document(phase.phase_id),
            corpus_members_sha256=phase.corpus_members_sha256,
        )

    def phase_ack(self, box: int, incarnation: int, *, outcome: str, transition_id: str = "",
                  done: int = -1, dropped_seqs=(), step: int = -1, phase_id: str = "") -> dict:
        """A box acknowledges the phase outcome it took (``advanced`` /
        ``finishing`` / ``ready``): recorded durably, echoed on /status
        (per-box phase acknowledgements, 2.12). ``dropped_seqs`` = the
        outstanding grants of THIS phase the box will NOT train: allowed
        only under the ``drop`` close policy (the default ``finish`` policy
        refuses a non-empty list -- a box finishes its granted windows).
        ``phase_id`` (optional echo): must name this phase when given."""
        box, incarnation = int(box), int(incarnation)
        outcome = str(outcome).strip()
        if outcome not in ("advanced", "finishing", "ready"):
            raise ValueError("phase_ack outcome must be advanced, finishing or ready")
        phase_id = str(phase_id or "").strip()
        if phase_id and self.phase_id and phase_id != self.phase_id:
            raise ValueError(f"phase_ack for phase {phase_id!r} sent to the phase {self.phase_id!r} authority")
        dropped = sorted({int(k) for k in dropped_seqs})
        with self._lock:
            if dropped and self.close_policy != "drop":
                raise ValueError(
                    f"phase {self.phase_id!r} close_policy=finish: outstanding grants are finished, never dropped "
                    f"(box {box} offered to drop {dropped})")
            if int(done) >= 0:
                dk = (box, incarnation)
                self.done[dk] = max(self.done.get(dk, -1), int(done))
            ledger = self._outstanding(box)
            row = ledger["by_incarnation"].get(f"{box}:{incarnation}", {})
            unknown = [k for k in dropped if k not in row.get("outstanding_seqs", [])]
            if unknown:
                raise ValueError(f"box {box} inc {incarnation} drops seqs it does not hold outstanding: {unknown}")
            ack = {
                "outcome": outcome, "transition_id": str(transition_id or ""), "incarnation": incarnation,
                "done": int(self.done.get((box, incarnation), -1)), "dropped_seqs": dropped,
                "outstanding_seqs": list(row.get("outstanding_seqs", [])), "step": int(step),
                "phase_id": self.phase_id, "at": round(time.time(), 3),
            }
            self._append_record({"phase_ack": 1, "b": box, "i": incarnation, "ack": ack}, what="phase_ack")
            self.phase_acks[box] = ack
            try:
                self._persist()
            except BaseException:
                pass
            return dict(ack)

    def outstanding_ledger(self) -> dict:
        with self._lock:
            return self._outstanding()

    def status(self) -> dict:
        with self._lock:
            now = time.time()
            return {
                "cursor": self.cursor,
                "grant_permute_seed": int(self.grant_permute_seed),
                "corpus_members_sha256": self.corpus_members_sha256,
                "n_shards": self.n_shards,
                # geometry the release check binds to (2026-09-12)
                "n_samples": int(self.n_samples),
                "shard_samples": int(self.shard_samples),
                "seq_len": int(self.seq_len),
                "cover": self.cursor // max(1, self.n_shards),
                "grants": len(self.grants),
                # Box ids holding at least one grant (any incarnation):
                # the learner START GATE (mesh/runtime/learner_start_gate.py)
                # waits until every OWNER id appears here — an owner's
                # first grant IS its first training step.
                "granted_boxes": sorted({int(k[0]) for k in self.grants}),
                "served_samples": self._served_samples(),
                # First cursor this lineage may allocate (0 = the corpus start).
                "start_cursor": int(self.start_cursor),
                # Schedule-absolute token clock (earlier phases' base + this
                # phase's samples * this phase's seq_len).
                "served_tokens": self._served_tokens(),
                "completed_tokens": {k: sum(v[k] for v in self.completed_tokens.values())
                                     for k in ("input", "unmasked", "abandoned")},
                "served_tokens_base": int(self.served_tokens_base),
                # Phase budget (2026-09-12): the fleet's FINISH signal.
                "phase_covers": int(self.phase_covers),
                "phase_end_cursor": self.phase_end_cursor,
                "phase_complete": bool(self.phase_complete),
                "phase_completed_at": float(self.phase_completed_at),
                # Phase chain + handoff (WP F): identity, outcome, the
                # successor record, per-box acknowledgements and the
                # outstanding / abandoned grant ledger.
                "phase_id": self.phase_id,
                "predecessor": self.predecessor,
                "on_exhaustion": self.on_exhaustion,
                "outcome": self.outcome if self.phase_complete else "",
                "close_policy": self.close_policy,
                "final_served_tokens": self.final_served_tokens,
                "next_phase": dict(self.next_phase) if self.next_phase else None,
                "awaiting_handoff": bool(self.predecessor) and not self.handoff_digest,
                "handoff_digest": self.handoff_digest,
                "handoff_imported_at": float(self.handoff_imported_at),
                "handoff_exported": self.handoff_doc is not None,
                "handoff_export_digest": str((self.handoff_doc or {}).get("digest", "") or ""),
                "retired": bool(self.retired),
                "lr_epochs_imported": int(self.lr_epochs_imported),
                "phase_acks": {str(b): dict(a) for b, a in sorted(self.phase_acks.items())},
                "ledger": self._outstanding(),
                # Lineage echo (B20): what this authority believes it is
                # serving; clients refuse a mismatched generation.
                "generation": self.generation,
                "run_id": self.run_id,
                "corpus": self.corpus,
                # LR epoch latch echo (B18; versioned per r3 flip 3).
                "lr_feature_version": 1,
                "lr_thresholds": list(self.lr_thresholds),
                "lr_epoch": len(self.lr_epoch_steps),
                "lr_epoch_steps": list(self.lr_epoch_steps),
                "lr_max_step": int(self.lr_max_step),
                "lr_epoch_horizon_steps": int(self.lr_epoch_horizon_steps),
                # Per-box latch view (2026-09-09): each box's effective
                # steps and the last step it reported on /grant.
                "lr_epoch_box_steps": {
                    str(b): list(v)
                    for b, v in sorted(self.lr_epoch_box_steps.items())
                },
                "lr_box_steps": {
                    str(b): int(s)
                    for b, s in sorted(self.lr_box_steps.items())
                },
                "boxes_recent_60s": sorted(
                    b for b, t in self.last_request.items()
                    if now - t < 60.0
                ),
            }


class PhaseChainAuthority:
    """ONE supervised endpoint serving a sealed phase chain, switching phases
    itself (docs/ops/PHASE_SEAM_FIX.md; the start025 seam of 2026-09-17).

    What failed: the P1 authority reached its cover, answered every box's next
    grant with the ``advance`` document, and kept serving P1 forever -- the
    sealed table put P2's assign_urls == P1's, the supervisor relaunches the
    P1 config, and the explicit handoff (ops/fleet/phase_handoff.py) expects a
    SEPARATE successor process nobody had started. Every box re-registered its
    P2 geometry with the same endpoint and died on ``geometry mismatch``.

    The contract here:

    * one ``GrantAuthority`` per phase, each on its OWN state file
      (``state.json`` for the phase the process was configured with,
      ``state.<phase_id>.json`` for every successor; never a copied cursor),
      all built from the sealed ``PhaseTable`` through
      ``GrantAuthority.from_phase_table`` (the same constructor ``__main__``
      uses, so the two paths cannot drift);
    * the SWITCH happens inside the request that first refuses the closing
      phase: the phase end is WAL-durable, the predecessor freezes its
      handoff document (``handoff_export``: retires, one authoritative LR
      schedule record), the successor is created on a fresh state file and
      imports it (``handoff_import``: same threshold list, continuous token
      clock), and only then is the ``advance`` document answered -- so by the
      time any box holds the advance record the successor already serves;
    * the predecessor is KEPT, for the life of the process and across
      restarts: a late box (one that reaches the seam after the switch) still
      gets the phase-end document from it, and a box finishing its
      outstanding phase-N windows under ``close_policy=finish`` keeps
      replaying its granted keys there. Requests are routed by the client's
      ``phase=`` echo (``DynamicShardSampler`` sends its expected phase id),
      or -- for a client that sends none -- by geometry (n_samples,
      shard_samples, members signature), newest phase first;
    * ``/status`` is the ACTIVE phase's document (every existing consumer
      keeps working: the release checker, the learner start gate, the
      dashboards) plus ``phase_switch`` = in_process, ``pid``, and ``chain``
      (every phase's compact status);
    * a restart of the process reconciles from the state files: the
      configured phase is rebuilt, and while it is complete-with-advance and
      has exported its handoff, the successor is rebuilt on its own file and
      the (idempotent, digest-keyed) import is re-applied. Nothing is copied.

    The transparent mirror (relay_b nginx -> relay_a:9601) follows automatically:
    it proxies whatever this process serves. Single-phase tables never build
    a chain (``__main__`` keeps the plain authority: byte-identical).
    """

    def __init__(self, table, *, state_path: str | Path, phase_id: str = "", grant_permute_seed: int = 0,
                 generation: str | None = None, run_id: str | None = None, seq_horizon: int = 10_000_000,
                 lr_thresholds=None, lr_epoch_horizon_steps: int | None = None) -> None:
        from mesh.data.phase_table import PhaseTable, PhaseTableError
        if not isinstance(table, PhaseTable):
            raise TypeError("PhaseChainAuthority needs a sealed mesh.data.phase_table.PhaseTable")
        if not table.in_process_switch:
            raise ValueError("the sealed table does not declare phase_switch=in_process; refusing to serve a chain "
                             "the release did not seal (ops/a1/release_checks.py verifies the capability)")
        self.table = table
        self.state_path = Path(state_path)
        self.grant_permute_seed = int(grant_permute_seed)
        self.generation = str(table.generation if generation is None else generation)
        self.run_id = str(table.run_id if run_id is None else run_id)
        self.seq_horizon = int(seq_horizon)
        # ONE threshold list for the whole chain (the sealed contract's; None = the table's)
        self.lr_thresholds = None if lr_thresholds is None else tuple(sorted({int(v) for v in lr_thresholds}))
        self.lr_epoch_horizon_steps = None if lr_epoch_horizon_steps is None else int(lr_epoch_horizon_steps)
        self._lock = threading.RLock()
        first = str(phase_id or "").strip() or table.first().phase_id
        try:
            self.first_index = table.index_of(first)
        except PhaseTableError as exc:
            raise ValueError(str(exc)) from None
        # phase_id -> authority, in chain order (the configured phase first)
        self.phases: dict[str, GrantAuthority] = {}
        self.switches: list[dict] = []
        self.active_id = first
        self.phases[first] = self._build(first, self.state_path)
        restored = self._reconcile(trigger="restart")
        if restored:
            print(
                f"shard_authority_phase_chain_RESTORED active={self.active_id!r} "
                f"retired={[p for p in self.phases if p != self.active_id]} state={self.state_path}",
                flush=True,
            )

    def _build(self, phase_id: str, state_path: Path) -> GrantAuthority:
        return GrantAuthority.from_phase_table(
            self.table, phase_id, state_path=state_path, grant_permute_seed=self.grant_permute_seed,
            generation=self.generation, run_id=self.run_id, seq_horizon=self.seq_horizon,
            lr_thresholds=self.lr_thresholds, lr_epoch_horizon_steps=self.lr_epoch_horizon_steps)

    # ---- state layout ------------------------------------------------------
    def state_path_for(self, phase_id: str) -> Path:
        """The configured phase keeps the configured state file; every
        successor gets ``<stem>.<phase_id>.json`` beside it (+ its own WAL)."""
        phase_id = str(phase_id)
        if phase_id == self.table.ids[self.first_index]:
            return self.state_path
        return self.state_path.with_name(f"{self.state_path.stem}.{phase_id}{self.state_path.suffix}")

    @property
    def active(self) -> GrantAuthority:
        return self.phases[self.active_id]

    @property
    def order(self) -> list[str]:
        return list(self.phases)

    @property
    def retired_ids(self) -> list[str]:
        return [p for p in self.phases if p != self.active_id]

    # ---- the switch --------------------------------------------------------
    def _reconcile(self, *, trigger: str, box: int = -1) -> bool:
        """Advance the chain while the active phase is closed with an
        ``advance`` outcome (caller holds the lock or is the constructor).
        Returns True when at least one switch happened."""
        moved = False
        while True:
            act = self.active
            if not (act.phase_complete and act.on_exhaustion == "advance"):
                return moved
            self._switch(trigger=trigger, box=box)
            moved = True

    def _switch(self, *, trigger: str, box: int = -1) -> None:
        pred = self.active
        nxt = self.table.successor(pred.phase_id)
        if nxt is None:   # cannot happen: on_exhaustion=advance implies a successor in the sealed table
            raise RuntimeError(f"phase {pred.phase_id!r} advances but the table seals no successor")
        doc = pred.handoff_export()          # freezes + retires (idempotent, digest-stable)
        succ = self.phases.get(nxt.phase_id)
        if succ is None:
            succ = self._build(nxt.phase_id, self.state_path_for(nxt.phase_id))
        imported = succ.handoff_import(doc)  # duplicate on the same digest after a restart
        self.phases[nxt.phase_id] = succ
        self.active_id = nxt.phase_id
        record = {
            "from": pred.phase_id, "to": nxt.phase_id, "digest": str(doc.get("digest", ""))[:16],
            "served_tokens_final": int(doc.get("served_tokens_final", 0) or 0),
            "successor_base": int(succ.served_tokens_base), "lr_epochs": len(doc.get("lr_epoch_steps", [])),
            "duplicate_import": bool(imported.get("duplicate")), "trigger": trigger, "box": int(box),
            "state": str(self.state_path_for(nxt.phase_id)), "t": round(time.time(), 3),
        }
        self.switches.append(record)
        print("shard_authority_phase_SWITCHED " + json.dumps(record, sort_keys=True), flush=True)

    # ---- the request surface (mirrors GrantAuthority's) ---------------------
    def route(self, *, n_samples: int = 0, shard_samples: int = 0, corpus_members_sha256: str = "",
              phase_id: str = "") -> GrantAuthority:
        phase_id = str(phase_id or "").strip()
        members = str(corpus_members_sha256 or "").strip().lower()
        with self._lock:
            self._reconcile(trigger="route")
            if phase_id:
                auth = self.phases.get(phase_id)
                if auth is None:
                    raise ValueError(
                        f"phase mismatch: client phase={phase_id!r} but this authority serves "
                        f"{list(self.phases)} (active {self.active_id!r}; table {list(self.table.ids)})")
                return auth
            # A client that echoes no phase (a pre-phase sampler): geometry, newest phase first, so a
            # late phase-N box (its geometry) still finds the retired predecessor and its advance record.
            for auth in reversed(list(self.phases.values())):
                if (int(n_samples) == auth.n_samples and int(shard_samples) == auth.shard_samples
                        and members == auth.corpus_members_sha256):
                    return auth
            return self.active     # its grant() raises the geometry refusal exactly as a single authority does

    def after_phase_complete(self, target: GrantAuthority, *, box: int = -1) -> None:
        with self._lock:
            if target is self.active and target.on_exhaustion == "advance":
                self._reconcile(trigger="phase_complete", box=box)

    def grant(self, box: int, seq: int, n_samples: int = 0, shard_samples: int = 0, incarnation: int = 0,
              completed_step: int = -1, done: int = -1, corpus_members_sha256: str = "",
              phase_id: str = "") -> tuple[int, int]:
        """Route + grant + switch (the in-process form of the handler's /grant)."""
        target = self.route(n_samples=n_samples, shard_samples=shard_samples,
                            corpus_members_sha256=corpus_members_sha256, phase_id=phase_id)
        try:
            return target.grant(box, seq, n_samples, shard_samples, incarnation=incarnation,
                                completed_step=completed_step, done=done,
                                corpus_members_sha256=corpus_members_sha256)
        except PhaseComplete:
            self.after_phase_complete(target, box=box)
            raise

    def handoff_export(self) -> dict:
        """The most recently retired predecessor's frozen document (the
        explicit tool's ``export``); the active phase's own export while
        nothing is retired (PhaseOpen until it closes)."""
        with self._lock:
            retired = self.retired_ids
            if retired:
                doc = self.phases[retired[-1]].handoff_doc
                if doc is not None:
                    return dict(doc)
            return self.active.handoff_export()

    def handoff_import(self, doc: dict) -> dict:
        with self._lock:
            return self.active.handoff_import(doc)

    def phase_ack(self, box: int, incarnation: int, *, outcome: str, transition_id: str = "",
                  done: int = -1, dropped_seqs=(), step: int = -1, phase_id: str = "") -> dict:
        phase_id = str(phase_id or "").strip()
        with self._lock:
            if phase_id:
                auth = self.phases.get(phase_id)
                if auth is None:
                    raise ValueError(f"phase_ack names phase {phase_id!r}; this authority serves {list(self.phases)}")
            elif str(outcome).strip() == "advanced" and self.retired_ids:
                auth = self.phases[self.retired_ids[-1]]     # an advance acknowledges the phase that closed
            else:
                auth = self.active
        return auth.phase_ack(box, incarnation, outcome=outcome, transition_id=transition_id, done=done,
                              dropped_seqs=dropped_seqs, step=step, phase_id=phase_id)

    def lr_state(self, box: int | None = None) -> dict:
        return self.active.lr_state(box)

    def served_samples(self) -> int:
        return self.active.served_samples()

    def served_tokens(self) -> int:
        return self.active.served_tokens()

    def outstanding_ledger(self) -> dict:
        return self.active.outstanding_ledger()

    def __getattr__(self, name: str):
        # Read-only identity fields of the ACTIVE phase (phase_id, n_samples, corpus, ...) for callers that
        # treat the chain as a plain authority; never a mutating method (those are defined above).
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.__dict__["phases"][self.__dict__["active_id"]], name)

    def status(self) -> dict:
        with self._lock:
            self._reconcile(trigger="status")
            active = self.active
            doc = active.status()
            keys = ("phase_id", "predecessor", "on_exhaustion", "close_policy", "phase_complete", "phase_completed_at",
                    "retired", "cursor", "start_cursor", "phase_end_cursor", "n_samples", "shard_samples", "n_shards",
                    "seq_len", "grants", "served_samples", "served_tokens", "served_tokens_base", "final_served_tokens", "completed_tokens",
                    "handoff_digest", "handoff_exported", "handoff_export_digest", "lr_epoch", "lr_epoch_steps",
                    "lr_epochs_imported", "corpus", "corpus_members_sha256", "granted_boxes", "boxes_recent_60s")
            phases = {}
            for pid, auth in self.phases.items():
                st = doc if auth is active else auth.status()
                phases[pid] = {k: st.get(k) for k in keys}
                phases[pid]["state_path"] = str(self.state_path_for(pid))
                phases[pid]["active"] = auth is active
            doc["completed_tokens_chain"] = {k: sum((v.get("completed_tokens") or {}).get(k, 0) for v in phases.values())
                                             for k in ("input", "unmasked", "abandoned")}
            doc.update({
                "phase_switch": PHASE_SWITCH_IN_PROCESS,
                "pid": int(os.getpid()),
                "phase_table_sha256": self.table.digest(),
                "chain": {"active": self.active_id, "order": self.order, "retired": self.retired_ids,
                          "table": list(self.table.ids), "phases": phases, "switches": list(self.switches)},
            })
            return doc


class _Handler(BaseHTTPRequestHandler):
    authority: GrantAuthority

    def log_message(self, *a):
        pass

    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/handoff":
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 64 * 1024 * 1024:
                raise ValueError("handoff body size")
            doc = json.loads(self.rfile.read(length).decode())
            if not isinstance(doc, dict):
                raise ValueError("handoff body must be a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            self._json({"error": f"bad handoff body: {exc}"}, 400)
            return
        try:
            self._json(self.authority.handoff_import(doc))
        except ValueError as exc:
            self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - fail-stop surface
            self._json({"error": f"handoff import failed: {exc}"}, 500)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            self._json({"ok": True})
        elif url.path == "/status":
            self._json(self.authority.status())
        elif url.path == "/handoff":
            # The predecessor half of the handoff (WP F): freezes + retires
            # on first call, byte-identical afterwards; 409 while the phase
            # is open (the successor's puller retries).
            try:
                self._json(self.authority.handoff_export())
            except PhaseOpen as exc:
                self._json({"error": str(exc), "phase_open": True}, 409)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"handoff export failed: {exc}"}, 500)
        elif url.path == "/phase_ack":
            q = parse_qs(url.query)
            try:
                box = int(q["box"][0])
                incarnation = int(q.get("inc", ["0"])[0])
                outcome = str(q["outcome"][0])
                transition_id = str(q.get("transition", [""])[0])
                done = int(q.get("done", ["-1"])[0])
                step = int(q.get("step", ["-1"])[0])
                raw_dropped = str(q.get("dropped", [""])[0])
                dropped = [int(x) for x in raw_dropped.split(",") if x.strip()]
                phase = str(q.get("phase", [""])[0])
            except (KeyError, ValueError):
                self._json({"error": "box/outcome required"}, 400)
                return
            try:
                self._json(self.authority.phase_ack(
                    box, incarnation, outcome=outcome, transition_id=transition_id,
                    done=done, dropped_seqs=dropped, step=step, phase_id=phase,
                ))
            except ValueError as exc:
                self._json({"error": str(exc)}, 409)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"phase_ack failed: {exc}"}, 500)
        elif url.path == "/grant":
            q = parse_qs(url.query)
            try:
                box = int(q["box"][0])
                seq = int(q["seq"][0])
                n_samples = int(q.get("samples", ["0"])[0])
                shard_samples = int(q.get("shard", ["0"])[0])
                incarnation = int(q.get("inc", ["0"])[0])
                completed_step = int(q.get("step", ["-1"])[0])
                done = int(q.get("done", ["-1"])[0])
                members_sha = str(q.get("members", [""])[0])
                phase = str(q.get("phase", [""])[0])
                # Completed-token counters (NEXT.md section 10): additive
                # fields on the consuming grant; absent on old clients and
                # on the prefetch worker's early request.
                completed = None
                if "ci" in q:
                    completed = (int(q.get("rank", ["0"])[0]), int(q.get("ce", ["0"])[0]),
                                 {"input": int(q["ci"][0]), "unmasked": int(q["cu"][0]), "abandoned": int(q["ca"][0])})
            except (KeyError, ValueError):
                self._json({"error": "box/seq required"}, 400)
                return
            try:
                # The answering phase (a single authority answers itself; the
                # chain routes by the client's phase echo, else by geometry;
                # a route-less double in the test suite answers itself).
                _route = getattr(self.authority, "route", None)
                target = self.authority if _route is None else _route(
                    n_samples=n_samples, shard_samples=shard_samples,
                    corpus_members_sha256=members_sha, phase_id=phase,
                )
            except ValueError as exc:
                self._json({"error": str(exc)}, 409)
                return
            state = None
            if "lambda_lr" in q:
                try:
                    state = json.loads(q["lambda_lr"][0])
                    target.accept_lambda_lr(state, box=box)
                except (ValueError, TypeError, KeyError) as exc:
                    self._json({"error": f"lambda LR echo refused: {exc}"}, 409)
                    return
                except Exception as exc:
                    self._json({"error": f"lambda LR persistence failed: {exc}"}, 500)
                    return
            try:
                shard, cover = target.grant(
                    box, seq, n_samples, shard_samples,
                    incarnation=incarnation,
                    completed_step=completed_step,
                    done=done,
                    corpus_members_sha256=members_sha,
                )
            except HandoffPending as exc:
                # Not an outage, not a configuration refusal: the successor
                # authority is up but its predecessor has not closed / handed
                # off yet. 503 = the client's retry class.
                self._json({**exc.doc, "error": "awaiting_handoff"}, 503)
                return
            except PhaseComplete as exc:
                # FINISH signal (2026-09-12): a 200 document, never an
                # error status -- the client's mirror loop must not read
                # the end of the corpus as an authority outage. Lineage +
                # LR latch ride along so the client validates it exactly
                # like a grant before acting on it. The chain switches to
                # the successor HERE, before the advance document leaves.
                try:
                    lr_doc = target.lr_state(box)
                except TypeError:
                    lr_doc = target.lr_state()
                try:
                    _after = getattr(self.authority, "after_phase_complete", None)
                    if _after is not None:
                        _after(target, box=box)
                except Exception as switch_exc:  # noqa: BLE001 - fail-stop surface
                    print(f"shard_authority_phase_SWITCH_FAILED box={box} err={switch_exc!r}", flush=True)
                    self._json({"error": f"phase switch failed: {switch_exc}"}, 500)
                    return
                if state is not None:
                    lr_doc["lambda_lr"] = state
                self._json({**exc.doc, **lr_doc})
                return
            except ValueError as exc:
                self._json({"error": str(exc)}, 409)
                return
            except Exception as exc:  # noqa: BLE001 - fail-stop surface
                # Review r3 merge flip 2: a latch-persistence (or
                # snapshot) failure raises out of grant() with the
                # in-memory latch rolled back. Answer 500 — the grant is
                # NOT acknowledged, nothing volatile was echoed, and the
                # client's retry re-attempts the latch persistence.
                self._json({"error": f"grant failed: {exc}"}, 500)
                return
            # Per-box scope (2026-09-09): THIS box's effective steps. A
            # zero-argument lr_state (pre-feature authority double in
            # the test suite) is honoured as the fleet-wide echo.
            try:
                lr_doc = target.lr_state(box)
            except TypeError:
                lr_doc = target.lr_state()
            # Reporting uses B18's existing threshold identity. The authority
            # returns the trainer's actual token-fired pairs plus live m, rather
            # than interpreting legacy delayed effective steps as lambda marks.
            if state is not None:
                lr_doc["lambda_lr"] = state
            completed_doc = {}
            if completed is not None and hasattr(target, "record_completed_tokens"):
                # Telemetry only: a malformed or non-monotone report never
                # fails the grant it rode on.
                try:
                    completed_doc = {"completed_tokens": target.record_completed_tokens(
                        box, incarnation, completed[0], completed[2], epoch=completed[1])}
                except ValueError as exc:
                    print(f"shard_authority_completed_tokens_REJECTED box={box} rank={completed[0]} err={exc}", flush=True)
            self._json({
                "shard": shard, "cover": cover,
                **completed_doc,
                # LR epoch latch (B18): additive fields — old clients
                # ignore them, new clients apply epoch multipliers at
                # the latched effective steps ({} when unconfigured).
                **lr_doc,
                # Fleet-wide served-sample clock (see served_samples()):
                # additive field — old clients ignore it, new clients feed
                # the token-keyed LR schedule from it.
                "served_samples": target.served_samples(),
                "served_tokens": target.served_tokens(),
                "served_tokens_base": int(target.served_tokens_base),
                # The lineage's first cursor: the client's grant-derived
                # clock counts ticks above it (dynamic_shards).
                "start_cursor": int(target.start_cursor),
                # Seeded grant order (2026-09-14): the shard id is a permutation
                # of the cursor position; the client inverts it to recover the
                # allocation cursor its served-token clock is derived from
                # (additive field -- old clients ignore it and, with a seed,
                # would key LR on the permuted id).
                "grant_permute_seed": int(target.grant_permute_seed),
                # Corpus members (2026-09-16): the union signature this
                # authority serves ("" = single file); a members client
                # refuses a missing/different echo.
                "corpus_members_sha256": target.corpus_members_sha256,
                # Lineage echo (B20): additive fields — clients validate
                # the generation against MESH_FLEET_GENERATION and refuse
                # a wrong-lineage authority (silent data + LR fork).
                "generation": target.generation,
                "run_id": target.run_id,
                "corpus": target.corpus,
                # Phase identity on every grant (2.2): a delayed response
                # can never install another phase's cursor.
                "phase_id": target.phase_id,
            })
        else:
            self._json({"error": "not found"}, 404)


def serve_authority(
    authority: GrantAuthority, *, host: str = "0.0.0.0", port: int = 9601
) -> ThreadingHTTPServer:
    handler = type("_Bound", (_Handler,), {"authority": authority})
    server = _mesh_threads.ThreadingHTTPServer((host, port), handler)
    _mesh_threads.Thread(target=server.serve_forever, daemon=True).start()
    return server


def pull_handoff(url: str, *, timeout_s: float = 10.0) -> dict | None:
    """GET <predecessor>/handoff: the document, or None while the
    predecessor's phase is still open (409 phase_open). Any other failure
    raises."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/handoff", timeout=timeout_s) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        if exc.code == 409:
            try:
                if json.loads(body).get("phase_open"):
                    return None
            except (ValueError, AttributeError):
                pass
        raise RuntimeError(f"{url}/handoff -> HTTP {exc.code}: {body[:200]}") from exc


def start_handoff_puller(
    authority: GrantAuthority, urls, *, interval_s: float = 15.0, stop: threading.Event | None = None,
) -> threading.Thread:
    """Background half of the automatic handoff: until this authority has
    imported its predecessor's handoff, poll the predecessor routes for it
    and import the first one that verifies. The explicit operator path
    (ops/fleet/phase_handoff.py) drives the same two HTTP ops by hand."""
    urls = [str(u).strip() for u in urls if str(u).strip()]
    stop = stop or threading.Event()

    def _loop() -> None:
        while not stop.is_set():
            if authority.handoff_digest or not authority.predecessor:
                return
            for url in urls:
                try:
                    doc = pull_handoff(url)
                except Exception as exc:  # noqa: BLE001 - next route / next tick
                    print(f"shard_authority_handoff_PULL_FAILED url={url} err={exc!r}", flush=True)
                    continue
                if doc is None:
                    break   # phase open: no point trying the mirrors
                try:
                    authority.handoff_import(doc)
                    return
                except ValueError as exc:
                    print(f"shard_authority_handoff_REFUSED url={url} err={exc}", flush=True)
                    # A refused handoff is a configuration fault, not a
                    # transient: keep polling (the operator may replace the
                    # predecessor), but say so every tick.
                    break
            stop.wait(interval_s)

    thread = _mesh_threads.Thread(target=_loop, name="shard-handoff-puller", daemon=True)
    thread.start()
    return thread


def _lr_thresholds_from_env(raw: str) -> tuple[int, ...]:
    """Parse MESH_LR_EPOCH_THRESHOLDS: comma-separated token counts.

    Accepts "600e9" float forms and plain integers; the wrapper generator
    emits these from the SAME literals the trainer's --lr-stepdowns /
    --lr-anneal-start-tokens flags carry (one source of truth).
    """
    values: set[int] = set()
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value <= 0:
            raise ValueError(
                f"MESH_LR_EPOCH_THRESHOLDS entry {part!r} must be > 0"
            )
        values.add(int(round(value)))
    return tuple(sorted(values))


def chain_from_env(env=None):
    """The in-process phase chain of MESH_SHARD_PHASE_SWITCH=in_process
    (docs/ops/PHASE_SEAM_FIX.md): the sealed table comes inline
    (MESH_SHARD_PHASE_TABLE_JSON) or from a file (MESH_SHARD_PHASE_TABLE_PATH);
    the configured phase (MESH_SHARD_PHASE_ID, default the table's first) is
    served from MESH_SHARD_STATE, successors from ``state.<phase>.json`` beside
    it. The env's own geometry / lineage keys must agree with the table (they
    are rendered from it) -- a disagreement is a refusal, never a preference."""
    from mesh.data.phase_table import PhaseTable, PhaseTableError
    from mesh.runtime.fleet_generation import fleet_generation_id

    env = os.environ if env is None else env
    raw = str(env.get("MESH_SHARD_PHASE_TABLE_JSON", "") or "").strip()
    path = str(env.get("MESH_SHARD_PHASE_TABLE_PATH", "") or "").strip()
    if not raw and path:
        raw = Path(path).read_text()
    if not raw:
        raise ValueError("MESH_SHARD_PHASE_SWITCH=in_process needs the sealed phase table "
                         "(MESH_SHARD_PHASE_TABLE_JSON inline or MESH_SHARD_PHASE_TABLE_PATH)")
    try:
        table = PhaseTable.from_payload(json.loads(raw))
    except (ValueError, PhaseTableError) as exc:
        raise ValueError(f"MESH_SHARD_PHASE_TABLE_JSON: {exc}") from None
    generation = fleet_generation_id() if env is os.environ else str(env.get("MESH_FLEET_GENERATION", ""))
    run_id = str(env.get("C24_RUN_ID", "") or "").strip()
    if generation and generation != table.generation:
        raise ValueError(f"fleet generation {generation!r} != the sealed table's {table.generation!r}")
    if run_id and run_id != table.run_id:
        raise ValueError(f"C24_RUN_ID {run_id!r} != the sealed table's {table.run_id!r}")
    phase_id = str(env.get("MESH_SHARD_PHASE_ID", "") or "").strip() or table.first().phase_id
    phase = table.phase(phase_id)
    for key, want in (("MESH_SHARD_SAMPLES_TOTAL", phase.n_samples), ("MESH_SHARD_SAMPLES", phase.shard_samples),
                      ("MESH_SHARD_SEQ_LEN", phase.seq_len), ("MESH_SHARD_PHASE_COVERS", phase.phase_covers),
                      ("MESH_SHARD_SERVED_TOKENS_BASE", phase.served_tokens_base),
                      ("MESH_SHARD_START_CURSOR", phase.start_cursor)):
        got = str(env.get(key, "") or "").strip()
        if got and int(got) != int(want):
            raise ValueError(f"{key}={got} != the sealed table's {want} for phase {phase_id!r}")
    members_env = str(env.get("MESH_SHARD_CORPUS_MEMBERS_SHA256", "") or "").strip().lower()
    if members_env != phase.corpus_members_sha256:
        raise ValueError(f"MESH_SHARD_CORPUS_MEMBERS_SHA256={members_env[:16]!r} != the sealed table's "
                         f"{phase.corpus_members_sha256[:16]!r} for phase {phase_id!r}")
    # The LR threshold list of the sealed CONTRACT (DATA_AUTHORITY.json -> MESH_LR_EPOCH_THRESHOLDS: the wrappers'
    # step-downs + anneal start, what every trainer flag demands); it extends the table's list at most.
    raw_thresholds = str(env.get("MESH_LR_EPOCH_THRESHOLDS", "") or "").strip()
    thresholds = _lr_thresholds_from_env(raw_thresholds) if raw_thresholds else None
    if thresholds is not None and not set(table.lr_thresholds) <= set(thresholds):
        raise ValueError(f"MESH_LR_EPOCH_THRESHOLDS {list(thresholds)} do not include the sealed table's "
                         f"{list(table.lr_thresholds)}")
    raw_horizon = str(env.get("MESH_LR_EPOCH_HORIZON_STEPS", "") or "").strip()
    return PhaseChainAuthority(
        table, state_path=env.get("MESH_SHARD_STATE", "/opt/parallax/shard_authority.json"), phase_id=phase_id,
        grant_permute_seed=int(env.get("MESH_SHARD_GRANT_PERMUTE_SEED", "0") or 0),
        generation=generation or None, run_id=run_id or None,
        lr_thresholds=thresholds, lr_epoch_horizon_steps=int(raw_horizon) if raw_horizon else None,
    )


if __name__ == "__main__":
    from mesh.runtime.fleet_generation import fleet_generation_id

    _switch_mode = os.environ.get("MESH_SHARD_PHASE_SWITCH", "").strip()
    if _switch_mode and _switch_mode != PHASE_SWITCH_IN_PROCESS:
        raise SystemExit(f"MESH_SHARD_PHASE_SWITCH={_switch_mode!r} is not one of ('', {PHASE_SWITCH_IN_PROCESS!r})")
    if _switch_mode == PHASE_SWITCH_IN_PROCESS:
        # One supervised endpoint serves the whole sealed chain and switches
        # phases itself; a restart reconciles from the per-phase state files.
        auth = chain_from_env()
        srv = serve_authority(auth, port=int(os.environ.get("MESH_SHARD_PORT", "9601")))
        print(
            f"grant authority up on :{srv.server_address[1]} phase_switch={PHASE_SWITCH_IN_PROCESS} "
            f"active={auth.active_id!r} chain={auth.order} table={list(auth.table.ids)} pid={os.getpid()}",
            flush=True,
        )
        while True:
            time.sleep(60)

    auth = GrantAuthority(
        state_path=os.environ.get(
            "MESH_SHARD_STATE", "/opt/parallax/shard_authority.json"
        ),
        n_samples=int(os.environ["MESH_SHARD_SAMPLES_TOTAL"]),
        shard_samples=int(os.environ["MESH_SHARD_SAMPLES"]),
        # Lineage (B20), from the environment at authority start: the
        # generation via the barrier-agreed env pair (raises when the
        # aliases disagree), run/corpus via the launch env.
        generation=fleet_generation_id(),
        run_id=os.environ.get("C24_RUN_ID", "").strip(),
        corpus=os.environ.get("MESH_SHARD_CORPUS", "").strip(),
        # LR epoch latch (B18): threshold config lives HERE (the wrapper
        # generator emits shard_authority_lr.env); trainer flags are
        # display/validation and refuse a mismatched echo.
        seq_len=int(os.environ.get("MESH_SHARD_SEQ_LEN", "0") or 0),
        lr_thresholds=_lr_thresholds_from_env(
            os.environ.get("MESH_LR_EPOCH_THRESHOLDS", "")
        ),
        lr_epoch_horizon_steps=int(
            os.environ.get("MESH_LR_EPOCH_HORIZON_STEPS", "48") or 48
        ),
        # Phase budget (2026-09-12): covers served by THIS phase (0 =
        # unbounded wrap, the legacy behaviour) and the TOKENS served by
        # the schedule's earlier phases (keeps the absolute LR thresholds
        # and the trainer's token clock on one line across phases, even
        # when the packing geometry changes).
        phase_covers=int(os.environ.get("MESH_SHARD_PHASE_COVERS", "0") or 0),
        served_tokens_base=int(
            os.environ.get("MESH_SHARD_SERVED_TOKENS_BASE", "0") or 0
        ),
        # Continued pretraining from an export (2026-09-12): the first
        # cursor this lineage allocates (ops/fleet/data_authority_cursor.py).
        start_cursor=int(os.environ.get("MESH_SHARD_START_CURSOR", "0") or 0),
        grant_permute_seed=int(os.environ.get("MESH_SHARD_GRANT_PERMUTE_SEED", "0") or 0),
        # Phase chain + handoff (WP F; mesh/data/phase_table.authority_env
        # renders these from the sealed phase table).
        phase_id=os.environ.get("MESH_SHARD_PHASE_ID", "").strip(),
        predecessor=os.environ.get("MESH_SHARD_PREDECESSOR", "").strip(),
        on_exhaustion=os.environ.get("MESH_SHARD_ON_EXHAUSTION", "finish").strip() or "finish",
        close_policy=os.environ.get("MESH_SHARD_CLOSE_POLICY", "finish").strip() or "finish",
        next_phase=(
            json.loads(os.environ["MESH_SHARD_NEXT_PHASE_JSON"])
            if os.environ.get("MESH_SHARD_NEXT_PHASE_JSON", "").strip() else None
        ),
        # Corpus members (2026-09-16; mesh/data/phase_table.authority_env
        # renders it from the phase's member manifest): "" = single file.
        corpus_members_sha256=os.environ.get("MESH_SHARD_CORPUS_MEMBERS_SHA256", ""),
    )
    srv = serve_authority(
        auth, port=int(os.environ.get("MESH_SHARD_PORT", "9601"))
    )
    print(f"grant authority up on :{srv.server_address[1]}", flush=True)
    _pred_urls = [u for u in os.environ.get("MESH_SHARD_PREDECESSOR_URLS", "").split(",") if u.strip()]
    if auth.predecessor and _pred_urls:
        start_handoff_puller(
            auth, _pred_urls,
            interval_s=float(os.environ.get("MESH_SHARD_HANDOFF_PULL_S", "15") or 15.0),
        )
        print(f"handoff puller armed: predecessor={auth.predecessor!r} routes={_pred_urls}", flush=True)
    while True:
        time.sleep(60)
