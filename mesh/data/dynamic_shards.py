"""Grant-pull shard consumer: no clocks, no cached schedules.

Client half of mesh/data/shard_authority.py (v3). Each box consumes one
tiny shard per ``calls_per_window`` calls; WHICH shard comes from the
authority's idempotent durable grant:

    seq = sample_step // calls_per_window
    shard, cover = GET /grant?box=B&seq=seq        (retried, failover)

Every rank of the box asks for the same (B, seq) and receives the same
answer — no local coordination, no doc caches, no freshness windows.
Within the granted shard, each rank owns a CONTIGUOUS per-rank slice
(box processes together read the region exactly once), shuffled by a
two-level feistel keyed on (cover, physical shard, rank).

Failure = blocking: if no authority answers, ``get_batch`` blocks with a
loud periodic log — this box only (zero wait-lists), and a box that
cannot reach the syncers cannot stream corpus bytes anyway.

Cross-window prefetch (51f3 finding 2026-09-03): the intra-window warm
only ever covered the NEXT CALL, so every window boundary (24 steps in
production) fetched the rank's whole contiguous slice cold, on the
critical path — 8-30 s per boundary at the boxes' 20-400 Mbps uplinks.
From ``MESH_DATA_PREFETCH_NEXT_WINDOW_FRAC`` (default 0.75) of the way
through a window the sampler fetches the NEXT grant in a background
thread (best effort, never blocks a step) and warms the next window's
per-rank slice in ``MESH_DATA_PREFETCH_NEXT_WINDOW_PARTS`` evenly spaced
pieces. The early grant is used for the WARM ONLY: the worker thread
observes nothing and never touches the consuming cache. When the window
is actually consumed, ``_grant`` fetches the grant afresh on the training
thread and merges the LR-epoch latch + served-token clock exactly as the
pre-prefetch code did (same thread, same moment, a FRESH latch snapshot),
then cross-checks it against the early answer (idempotent grants make
them equal; a mismatch is alarmed and the fresh answer wins). Sampling
is untouched: the same (shard, cover) answers the same indices whether
or not they were warmed. What DOES change (Review prefetch r1/r2): the
authority allocates a box's next shard up to a quarter window early, so
(i) the global allocation cursor — hence the grant-derived token clock —
leads consumption by up to an extra quarter window per box (~0.03 % of
the first LR threshold; the trainer's declared latch skew bound covers
two outstanding grants), and (ii) a box that dies after the lookahead
abandons up to 1.25 windows instead of 1 (work-stealing absorbs it;
coverage loss stays bounded, never repaired). Fleet-wide allocation
ORDER was always request-time dependent; no box/rank ever sees a
different sample set for a given (shard, cover).

Lookahead depth (Track D, 2026-09-04): ``MESH_CORPUS_PREFETCH_WINDOWS``
(default 1 = the warm above) keeps the next N windows warm on the same
part schedule, bounded by the rank's corpus block cache (the effective
depth is clamped so the current window plus every warmed one fits) --
see ``_prefetch_depth_for`` / ``_warm_next_parts``.

``MESH_CORPUS_STREAM_PREFETCH_BLOCKS`` (default 4, 0 disables) also warms
the first K blocks of the next range once remaining consumption is within
K block-equivalents. This prefix uses at most half the cache and works
even when the whole-window depth clamps to zero. Since samples within a
slice are shuffled, distance means remaining sample tokens, not the latest
physical offset. Existing prefetch disable switches still apply. The
block trigger can allocate the next grant earlier than the fractional
trigger (at most one additional window); consuming clocks remain unchanged.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import torch

from mesh.data.exactly_once import feistel_permutation
from mesh.runtime.fleet_generation import fleet_generation_id

__all__ = ["DynamicShardSampler"]


def _env_float(name: str, default: float) -> float:
    """A finite float from the environment, else ``default`` (a malformed
    value must never disable the boundary warm silently — it falls back
    to the default, which is ON)."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    if value != value or value in (float("inf"), float("-inf")):
        return float(default)
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


class GeometryRefused(RuntimeError):
    """The authority answered 409 (geometry / phase mismatch): a configuration
    refusal, never retried into silence. Right after a phase advance it can
    be TRANSIENT (the endpoint is mid-switch or restarting into the new
    phase), so ``_grant`` retries it for a bounded grace window before it
    surfaces (docs/ops/PHASE_SEAM_FIX.md)."""


class CorpusPhaseComplete(BaseException):
    """The authority refused the NEXT window: the corpus phase is over.

    BaseException on purpose (like the lineage SystemExit): the mirror-
    failover and ``except Exception`` retry loops must never swallow it
    into a silent stall. Every rank of a box receives it for the same
    seq (grants are idempotent per (box, incarnation, seq); a window
    granted before the end keeps replaying, only the next one is
    refused), so the trainer votes it node-wide and exits at the last
    completed step -- see mesh/runtime/finite_data.probe_phase_end.
    ``doc`` is the authority's phase record (phase_covers, cursor,
    served_samples, lineage).
    """

    def __init__(self, doc: dict) -> None:
        super().__init__("corpus phase complete")
        self.doc = dict(doc)


class DynamicShardSampler:
    def __init__(
        self,
        *,
        assign_urls: list[str],
        box_id: int,
        n_tokens: int,
        seq_len: int,
        base_seed: int,
        ranks_per_box: int,
        calls_per_window: int,
        batch_size: int = 1,
        timeout_s: float | None = None,
        expected_lr_thresholds: tuple[int, ...] | list[int] | None = None,
        completed_step_source=None,
        expected_phase_id: str | None = None,
        sample_step_offset: int = 0,
        corpus_members_sha256: str = "",
        geometry_refusal_grace_s: float | None = None,
    ) -> None:
        if not assign_urls:
            raise ValueError("assignment authority URL required")
        # Bounded retry of a 409 geometry / phase refusal (docs/ops/PHASE_SEAM_FIX.md):
        # the sampler a box builds AFTER an advance dials the successor's endpoint,
        # which may still be mid-switch or restarting into the new phase. 0 (the
        # launch default, MESH_DATA_GEOMETRY_REFUSAL_GRACE_S) = the historical
        # immediate refusal; the trainer's transition routine passes a grace.
        self.geometry_refusal_grace_s = float(
            geometry_refusal_grace_s if geometry_refusal_grace_s is not None
            else float(os.environ.get("MESH_DATA_GEOMETRY_REFUSAL_GRACE_S", "0") or 0.0)
        )
        self._geometry_refused_since: float | None = None
        self._geometry_refused_logged = 0.0
        # Corpus members (mesh/data/corpus_members.py, 2026-09-16): the
        # geometry signature of the member union this box computes its
        # sample -> member map from (MultiFileStreamingTokenDataset
        # .members_sha256). Sent on every /grant like n_samples; the
        # authority refuses a different union, and an authority that
        # does not echo it (single-file, or pre-members binary) is
        # refused here -- an unverifiable union is the same fork hazard
        # as an unverifiable lineage. "" = single-file corpus.
        self.corpus_members_sha256 = str(corpus_members_sha256 or "").strip().lower()
        self.assign_urls = list(assign_urls)
        self.box_id = int(box_id)
        self.seq_len = int(seq_len)
        # Phase advance (WP D, PHASE_TRANSITION.md 2.5): the trainer's data
        # stream counter (sample_step) is cumulative across phases, while a
        # successor phase's grants start at seq 0 for this (box, incarnation).
        # The sampler of phase N+1 therefore subtracts the sample step at
        # which the box entered it; 0 (default) is the historical behaviour.
        self.sample_step_offset = int(sample_step_offset)
        if self.sample_step_offset < 0:
            raise ValueError("sample_step_offset must be >= 0")
        self.base_seed = int(base_seed)
        self.ranks_per_box = int(ranks_per_box)
        self.calls_per_window = int(calls_per_window)
        self.batch_size = int(batch_size)
        self.n_samples = (int(n_tokens) - 1) // int(seq_len)
        self.shard_samples = (
            self.ranks_per_box * self.calls_per_window * self.batch_size
        )
        self.n_shards = self.n_samples // self.shard_samples
        if self.n_shards < 1:
            raise ValueError("corpus smaller than one shard")
        self._timeout = float(
            timeout_s
            or float(os.environ.get("MESH_SHARD_ASSIGN_TIMEOUT_S", "10"))
        )
        # Per-launch incarnation (wrapper-exported, shared by all ranks):
        # a same-generation relaunch must draw FRESH grants, never replay
        # the dead incarnation's shards. FAIL CLOSED when absent (Review
        # grant-round P0#2: a missing export defaulting to a shared value
        # is exactly the replay hazard the salt exists to prevent).
        _inc_raw = os.environ.get("MESH_DATA_INCARNATION", "").strip()
        if not _inc_raw or int(_inc_raw) <= 0:
            raise RuntimeError(
                "MESH_DATA_INCARNATION must be set to a positive "
                "per-launch value (the wrapper exports it); refusing to "
                "run with a replayable default"
            )
        self.incarnation = int(_inc_raw)
        # AUTHORITY LINEAGE VALIDATION (Review final review B20): every
        # grant response echoes the generation the authority binds its
        # cursor to. A mismatched authority (stale mirror, prior
        # generation's state, failover to a box serving different state)
        # silently forks BOTH data allocation and the token-keyed LR
        # clock, so it is refused hard (SystemExit — deliberately a
        # BaseException so the mirror-failover retry loops can never
        # swallow it). Empty expected generation (no fleet env, tests/
        # dev) disables the check — there is nothing to validate against.
        self.expected_generation = fleet_generation_id()
        # RUN-ID LINEAGE (Review final review B20 residual): a generation
        # id alone can collide across authorities (two runs rolled the
        # same date-derived id); when the authority echoes a non-empty
        # run_id it must match this trainer's, same refusal class as the
        # generation check. Empty on either side = nothing to validate.
        self.expected_run_id = os.environ.get("C24_RUN_ID", "").strip()
        # PHASE identity (WP F): the sampler of phase P refuses grants an
        # authority echoes under another phase_id. The trainer's transition
        # routine builds the next phase's sampler with MESH_PHASE_ID (or
        # ``expected_phase_id``) set to the successor's id. Empty = no check.
        self.expected_phase_id = str(
            expected_phase_id if expected_phase_id is not None
            else os.environ.get("MESH_PHASE_ID", "")
        ).strip()
        self._awaiting_handoff_logged = 0.0
        # AUTHORITY-LATCHED LR EPOCHS (Review final review B18): the
        # authority evaluates the configured token thresholds against
        # its own global cursor and latches (epoch, effective_step)
        # pairs; every box applies epoch i's LR multiplier starting at
        # EXACTLY lr_epoch_effective_step_i — fleet-identical regardless
        # of per-box grant timing. The trainer's schedule flags are
        # display/validation only: a mismatch against the authority's
        # echoed thresholds is a schedule-identity fork and refuses hard
        # (SystemExit, mirror-retry-proof like the lineage check).
        self.expected_lr_thresholds: tuple[int, ...] | None = (
            tuple(sorted({int(v) for v in expected_lr_thresholds}))
            if expected_lr_thresholds is not None
            else None
        )
        # Callable returning this box's current completed optimizer step
        # (echoed to the authority so it can size effective steps past
        # every box's present position); None/negative = not reported.
        self._completed_step_source = completed_step_source
        # threshold_tokens -> effective_step, merged from grant echoes
        # (first-seen wins; the authority persists a latch before ever
        # echoing it, so pairs are immutable). None-supported until an
        # authority echoes the feature; sticky True afterwards.
        self._lambda_lr_state_source = None
        self._lambda_observe_tokens = None
        self._authority_served_tokens = None
        self.lambda_lr_echo = None
        self._lr_latch: dict[int, int] = {}
        self._lr_latch_supported = False
        self._grant_cache: dict[int, tuple[int, int]] = {}
        # Cross-window prefetch state (module docstring). The lock covers
        # the consuming grant cache and every field below: the early-grant
        # worker thread writes ONLY the early-grant map and the warm
        # bookkeeping; the training thread owns the consuming cache.
        self._grant_lock = threading.Lock()
        # seq -> (shard, cover) fetched early, used for the warm only —
        # never consumed, never observed (see _grant for the cross-check).
        self._early_grants: dict[int, tuple[int, int]] = {}
        self._early_inflight: set[int] = set()
        self._early_last_try: dict[int, float] = {}
        # seq -> (prefetch, seq-1, call, local_rank) of the newest call
        # that asked for it: when the grant lands the worker warms the
        # parts already due, so a late landing never loses the window.
        self._early_ctx: dict[int, tuple] = {}
        # A lineage refusal (SystemExit) raised inside the worker thread
        # is parked here and re-raised on the training thread: a fork
        # must stay as loud as it is on the blocking path.
        self._early_error: BaseException | None = None
        # Phase end (2026-09-12): seq -> the authority's phase document for
        # a window the early worker found REFUSED. Never parked as a
        # refusal (that would abort the CURRENT, already-granted window):
        # the training thread raises it only when it asks for that seq.
        self._early_phase_complete: dict[int, dict] = {}
        self._phase_document: dict | None = None
        self._served_tokens_base = 0
        # The lineage's first cursor (authority ``start_cursor``, 2026-09-12):
        # a restart from an export re-enters the stream at the export's
        # offset; the grant-derived clock counts ticks ABOVE it so the
        # token clock never double counts the base the operator carried.
        self._start_cursor = 0
        # (seq, local_rank) -> parts of that window's slice already warmed
        self._next_warmed: dict[tuple[int, int], set[int]] = {}
        # Lookahead start as a fraction of the window. Clamped to
        # [0.5, 0.95]: the crash-loss bound is (2 - frac) windows and the
        # warm needs a few calls to land (Review prefetch r3 #5).
        _frac = _env_float("MESH_DATA_PREFETCH_NEXT_WINDOW_FRAC", 0.75)
        if _frac > 0.0:
            _frac = min(0.95, max(0.5, _frac))
        self._prefetch_frac = _frac
        self._prefetch_parts = _env_int(
            "MESH_DATA_PREFETCH_NEXT_WINDOW_PARTS", 4
        )
        self._early_retry_s = _env_float(
            "MESH_DATA_PREFETCH_GRANT_RETRY_S", 30.0
        )
        # Track D (ops/a0/NEXT_RUN_CONTRACT_20260904 section 10): windows
        # of lookahead kept warm. 1 (default) = the next window, exactly
        # the cross-window warm above; N = the next N windows (each one an
        # extra outstanding early grant, so the crash-loss bound becomes
        # (N + 1 - frac) windows -- work-stealing absorbs it -- and the
        # allocation cursor leads consumption by up to N windows per box);
        # 0 = off. Bounded by MEMORY at warm time: the corpus block cache
        # of this rank must hold the current window plus every warmed one,
        # so the effective depth is clamped to
        # cache_blocks // blocks_per_window - 1 (see _prefetch_depth_for).
        self._prefetch_windows = max(
            0, _env_int("MESH_CORPUS_PREFETCH_WINDOWS", 1)
        )
        self._prefetch_depth = int(self._prefetch_windows)
        self._prefetch_depth_logged = False
        # A small prefix can fit even when a whole extra window cannot.
        self._prefetch_blocks = max(0, _env_int("MESH_CORPUS_STREAM_PREFETCH_BLOCKS", 4))
        self._prefetch_block_geometry = (0, 0)
        # GLOBAL served-token clock (b018 token-keyed LR schedule): the
        # grant pair itself ENCODES the allocation-time global cursor
        # (cursor = cover * n_shards + shard — the authority's own
        # mapping), so the clock is derived, never read live:
        #   - IDEMPOTENT / rank-deterministic: every rank of a box asks
        #     for the same (box, seq) and derives the IDENTICAL value —
        #     DDP ranks can never compute different LRs from timing skew
        #     (a live cursor field in the response would differ per rank
        #     by request arrival and desync intra-box weights).
        #   - fleet-size invariant: the cursor ticks once per granted
        #     shard fleet-wide, no matter which box pulled it.
        #   - MONOTONIC: clamped to max-seen; a replayed old grant or a
        #     stale mirror can never rewind it.
        self._served_samples_seen: int | None = None

    # ---- authority I/O --------------------------------------------------
    def _grant_cursor_index(self, shard: int, permute_seed: int) -> int:
        """The cursor position (0..n_shards-1) a granted shard id sits at:
        the id itself in cursor order, or its index in the authority's
        seeded permutation (mesh/data/shard_authority.GrantAuthority builds
        it as random.Random(seed).shuffle(range(n_shards)); same seed, same
        n_shards -- the geometry the authority validated -- same table)."""
        seed = int(permute_seed or 0)
        if seed <= 0:
            return int(shard)
        cached = getattr(self, "_grant_perm_inverse", None)
        if cached is None or cached[0] != seed:
            import random

            perm = list(range(self.n_shards))
            random.Random(seed).shuffle(perm)
            inverse = [0] * self.n_shards
            for index, shard_id in enumerate(perm):
                inverse[shard_id] = index
            cached = (seed, inverse)
            self._grant_perm_inverse = cached
        return int(cached[1][int(shard)])

    def _observe_grant_clock(self, shard: int, cover: int, *, permute_seed: int = 0) -> None:
        """Advance the served-sample clock from a grant's encoded cursor
        (``permute_seed`` = the authority's seeded grant order, echoed on
        every /grant; 0 = cursor order)."""
        cursor = int(cover) * self.n_shards + self._grant_cursor_index(int(shard), permute_seed)
        if cursor < 0:
            return  # malformed grant never moves LR
        served = max(0, cursor + 1 - self._start_cursor) * self.shard_samples
        prev = self._served_samples_seen
        if prev is None or served > prev:
            self._served_samples_seen = served

    def global_served_tokens(self) -> int | None:
        """Fleet-wide served-token total, or None before the first grant.

        Lambda uses the max authority served_tokens echoed by consuming
        grants. Legacy/missing-field responses use the allocation cursor in
        this box's grants. Both count allocation rather than consumption;
        neither synchronizes the timing of replies across boxes.
        """
        if self._authority_served_tokens is not None:
            return self._authority_served_tokens
        if self._served_samples_seen is None:
            return None
        # Earlier phases' TOKEN base (echoed by the authority) + this
        # phase's samples under this phase's sequence length.
        return self._served_tokens_base + self._served_samples_seen * self.seq_len

    def fleet_fold_tokens(self) -> int | None:
        """Fresh authority allocation time, independent of this box's grants.

        Called by box rank zero at the fenced expert boundary. An outage
        returns None, never the arbitrarily old grant cache. Identity errors
        are fatal. Follow completed phases independently of grant consumption;
        a slow box must not mistake its predecessor's final total for live time.
        """
        urls = self.assign_urls
        successor = None
        visited = set()
        # Bound corrupt/cyclic metadata. Each phase retains its own mirror
        # failover, but a failed successor can NEVER fall back to a final total.
        for _ in range(64):
            for url in urls:
                try:
                    with urllib.request.urlopen(f"{url}/status", timeout=min(self._timeout, 2.0)) as response:
                        doc = json.loads(response.read().decode())
                    if not isinstance(doc, dict):
                        raise ValueError("invalid status")
                    for name, expected in (("generation", self.expected_generation),
                                           ("run_id", self.expected_run_id)):
                        if expected and doc.get(name) != expected:
                            raise RuntimeError(f"fold clock authority {name} mismatch")
                    if doc.get("awaiting_handoff"):
                        raise ValueError("successor has not imported the handoff")
                    if successor is not None:
                        for name, expected in successor.items():
                            if doc.get(name) != expected:
                                raise RuntimeError(f"fold clock authority {name} mismatch")
                    elif doc.get("phase_switch") != "in_process":
                        expected = getattr(self, "expected_phase_id", "")
                        if expected and doc.get("phase_id") != expected:
                            raise RuntimeError("fold clock authority phase_id mismatch")
                    value = doc["served_tokens"]
                    if type(value) is not int or value < 0:
                        raise ValueError("invalid served_tokens")
                    if successor is not None and value < successor["served_tokens_base"]:
                        raise ValueError("served_tokens below successor base")
                    break
                except (OSError, ValueError, KeyError):
                    continue
            else:
                return None
            if not doc.get("phase_complete") or doc.get("outcome") != "advance":
                return value
            phase_id = doc.get("phase_id")
            nxt = doc.get("next_phase")
            if not isinstance(phase_id, str) or not phase_id or phase_id in visited:
                return None
            visited.add(phase_id)
            if not isinstance(nxt, dict):
                return None
            next_id, urls, base = nxt.get("phase_id"), nxt.get("assign_urls"), nxt.get("served_tokens_base")
            if (not isinstance(next_id, str) or not next_id or next_id in visited
                    or not isinstance(urls, list) or not urls
                    or any(not isinstance(url, str) or not url for url in urls)
                    or type(base) is not int or base < 0):
                return None
            if base != doc.get("final_served_tokens") or base != value:
                raise RuntimeError("fold clock authority successor token base mismatch")
            if nxt.get("predecessor") != phase_id:
                raise RuntimeError("fold clock authority successor predecessor mismatch")
            successor = dict(phase_id=next_id, predecessor=phase_id, served_tokens_base=base)
            digest = doc.get("handoff_export_digest")
            if digest:
                successor["handoff_digest"] = digest
        return None

    def prime_token_clock(self) -> bool:
        """Make the served-token clock and the LR epoch latch LIVE before
        the first optimizer step (2026-09-09).

        Without this the trainer computes the LR for step 1 before the
        data loader's first consuming grant, logs
        ``lr_token_clock_UNAVAILABLE`` / ``lr_epoch_latch_UNAVAILABLE``
        on every rank and keys that one step on the step-derived
        fallback. Fetching grant seq 0 here is the SAME consuming path the
        loader takes (idempotent per (box, seq), rank-deterministic, the
        answer is cached for the loader), so nothing about data
        allocation changes. Returns True when the clock is live.
        """
        try:
            self._grant(0)
        except SystemExit:
            raise  # lineage / threshold refusals are never softened
        except CorpusPhaseComplete:
            return False  # the iteration probe votes completion before export
        except Exception:  # noqa: BLE001 - the loader retries the same grant
            return False
        return self.global_served_tokens() is not None

    def bind_lambda_lr_state(self, source, *, observe_tokens=None) -> None:
        """Add lambda's B18 fired pairs and live m to consuming grant echoes."""
        self._lambda_lr_state_source = source
        self._lambda_observe_tokens = observe_tokens

    def lr_epoch_latch(self) -> tuple[tuple[int, int], ...] | None:
        """Latched (threshold_tokens, effective_step) pairs, or None.

        None = no reachable authority has ever echoed the latch feature
        (pre-B18 binary, or thresholds unconfigured authority-side); the
        trainer then falls back to per-box token-threshold crossing with
        a loud periodic warning. An empty tuple means the feature is live
        and no threshold has been crossed yet.
        """
        if not self._lr_latch_supported:
            return None
        return tuple(sorted(self._lr_latch.items()))

    def _check_lr_thresholds(
        self, doc: dict, url: str
    ) -> tuple[int, ...] | None:
        """PURE threshold-identity check (no state): returns the echoed
        threshold tuple, None when the authority predates the feature,
        and raises SystemExit on a mismatch. Runs on EVERY fetch — the
        early worker included (Review prefetch r3 #4), so a schedule fork
        already visible in an early response is parked and surfaced even
        if the authority becomes unreachable before the boundary.

        Feature detection (Review r3 merge flip 3): a MISSING
        ``lr_thresholds`` field means a pre-feature authority binary —
        per-box fallback (the trainer warns loudly). A PRESENT field is
        authoritative even when the list is EMPTY: current authorities
        always echo it, so an unconfigured-but-current authority now
        collides with this trainer's expected thresholds instead of
        masquerading as pre-feature and bypassing the refusal.
        """
        thresholds_raw = doc.get("lr_thresholds")
        if thresholds_raw is None:
            return None
        echoed = tuple(sorted({int(v) for v in thresholds_raw}))
        if (
            self.expected_lr_thresholds is not None
            and echoed != self.expected_lr_thresholds
        ):
            # Schedule-identity fork: the authority latches transitions
            # for a DIFFERENT threshold list than this trainer's flags
            # describe. SystemExit on purpose (BaseException) so the
            # mirror-failover retry loops can never swallow it.
            raise SystemExit(
                "shard authority LR threshold mismatch: authority "
                f"{url} echoed lr_thresholds={list(echoed)} but this "
                "trainer's schedule flags expect "
                f"{list(self.expected_lr_thresholds)}; refusing grants "
                "(trainer flags are display/validation — the authority "
                "owns the thresholds; fix MESH_LR_EPOCH_THRESHOLDS or "
                "the trainer flags so they match)"
            )
        return echoed

    def _observe_lr_latch(self, doc: dict, url: str) -> None:
        """Merge a grant response's LR epoch latch echo (B18); the
        threshold identity was checked by ``_check_lr_thresholds``."""
        echoed = self._check_lr_thresholds(doc, url)
        if echoed is None:
            return  # authority predates the feature (fields absent)
        self._lr_latch_supported = True
        try:
            epoch = int(doc.get("lr_epoch", 0) or 0)
            steps = [int(v) for v in doc.get("lr_epoch_steps", [])]
        except (TypeError, ValueError):
            return  # malformed echo never moves the latch
        if len(steps) != epoch or epoch > len(echoed):
            return
        for index in range(epoch):
            # First-seen wins: the authority persists a latch before
            # echoing it, so a pair can never legitimately change.
            self._lr_latch.setdefault(echoed[index], steps[index])

    def _fetch_grant(
        self, seq: int, *, observe: bool = True
    ) -> tuple[int, int]:
        """One authority round (all mirrors, no retry loop).

        ``observe=True`` (every consuming caller — unchanged behaviour)
        merges the LR-epoch latch echo and advances the served-token
        clock. ``observe=False`` (the cross-window prefetch worker ONLY)
        returns the grant and touches nothing else: no latch, no clock.
        The consuming path also acknowledges ``seq - 1`` as consumed
        (``done``, the authority's outstanding-grant ledger, WP F); the
        early worker acknowledges nothing.
        """
        last: Exception | None = None
        done = int(seq) - 1 if observe else -1
        completed_step = -1
        if self._completed_step_source is not None:
            try:
                completed_step = int(self._completed_step_source())
            except Exception:  # noqa: BLE001 - echo is best-effort
                completed_step = -1
        # Completed-token counters ride on the consuming request only (the
        # prefetch worker's early grant carries nothing), as additive query
        # fields an old authority ignores.
        completed_query = self._completed_tokens_query() if observe else ""
        state = None
        if observe and self._lambda_lr_state_source is not None:
            from urllib.parse import quote
            state = self._lambda_lr_state_source()
            completed_query += "&lambda_lr=" + quote(json.dumps(state, sort_keys=True), safe="")
        for url in self.assign_urls:
            try:
                with urllib.request.urlopen(
                    f"{url}/grant?box={self.box_id}&seq={int(seq)}"
                    f"&samples={self.n_samples}"
                    f"&shard={self.shard_samples}"
                    f"&inc={self.incarnation}"
                    f"&step={completed_step}"
                    f"&done={int(done)}"
                    + completed_query
                    + (f"&members={self.corpus_members_sha256}"
                       if self.corpus_members_sha256 else "")
                    # Phase echo (docs/ops/PHASE_SEAM_FIX.md): an in-process
                    # chain routes the request to THIS phase's authority (a
                    # late box reaches its retired predecessor, an advanced
                    # box its successor); a single authority checks it.
                    + (f"&phase={self.expected_phase_id}"
                       if self.expected_phase_id else ""),
                    timeout=self._timeout,
                ) as resp:
                    doc = json.loads(resp.read().decode())
                # Older authorities omit the accepted report on phase-end
                # documents. They allocate nothing; identity checks below
                # still apply, and a present but divergent echo still refuses.
                if observe and state is not None and not (
                    doc.get("phase_complete") and "lambda_lr" not in doc
                ):
                    try:
                        matches = doc["lambda_lr"] == json.loads(json.dumps(state))
                    except (ValueError, TypeError, KeyError):
                        matches = False
                    if not matches:
                        raise SystemExit(f"shard authority lambda LR echo mismatch: {url}; refusing grants")
                    self.lambda_lr_echo = doc["lambda_lr"]
                if self.expected_phase_id:
                    # Phase identity on every grant (PHASE_TRANSITION.md
                    # 2.2): a delayed answer from the previous phase's
                    # authority (or a mis-dialled successor) must never
                    # install its cursor into this sampler. A missing echo
                    # (pre-phase binary) is accepted for compatibility.
                    echoed_phase = str(doc.get("phase_id", "") or "").strip()
                    if echoed_phase and echoed_phase != self.expected_phase_id:
                        raise SystemExit(
                            "shard authority phase mismatch: authority "
                            f"{url} serves phase {echoed_phase!r} but this "
                            f"sampler is phase {self.expected_phase_id!r}; "
                            "refusing grants"
                        )
                if self.expected_generation:
                    echoed = str(doc.get("generation", "") or "").strip()
                    if echoed != self.expected_generation:
                        # Wrong-lineage authority (B20): refusal, never
                        # retry-into-silence — a missing echo (pre-
                        # lineage authority binary) fails too, because an
                        # unverifiable cursor is exactly the fork hazard.
                        raise SystemExit(
                            "shard authority lineage mismatch: authority "
                            f"{url} echoed generation={echoed!r} but this "
                            "trainer runs generation="
                            f"{self.expected_generation!r}; refusing "
                            "grants (a wrong-lineage authority silently "
                            "forks data allocation and the token-keyed "
                            "LR clock)"
                        )
                if self.expected_run_id:
                    echoed_run = str(doc.get("run_id", "") or "").strip()
                    if echoed_run != self.expected_run_id:
                        # B20 residual, hardened per Review r3 merge flip
                        # 3: generation alone can collide across
                        # authorities, so when THIS trainer has a run
                        # identity the echo is REQUIRED to match — a
                        # missing/empty echo (pre-lineage binary, or an
                        # authority launched without C24_RUN_ID) is the
                        # same unverifiable-cursor fork hazard as a
                        # mismatch and refuses identically.
                        raise SystemExit(
                            "shard authority run_id mismatch: authority "
                            f"{url} echoed run_id={echoed_run!r} but "
                            "this trainer runs run_id="
                            f"{self.expected_run_id!r}; refusing grants "
                            "(same-generation authorities with "
                            "different runs fork data and LR; a missing "
                            "echo is unverifiable and refuses too)"
                        )
                if doc.get("phase_complete"):
                    # FINISH / ADVANCE signal: lineage already validated
                    # above, so this is OUR authority declaring OUR phase
                    # over. Checked BEFORE the members echo (seam defect 2,
                    # docs/ops/PHASE_SEAM_FIX.md): a phase-end document
                    # allocates nothing, so an echo it lacks maps no bytes;
                    # the current authority echoes the signature on it too.
                    if observe:
                        self._observe_lr_latch(doc, url)
                        self._phase_document = dict(doc)
                    raise CorpusPhaseComplete(doc)
                if self.corpus_members_sha256:
                    echoed_members = str(doc.get("corpus_members_sha256", "") or "").strip().lower()
                    if echoed_members != self.corpus_members_sha256:
                        raise SystemExit(
                            "shard authority corpus members mismatch: authority "
                            f"{url} echoed corpus_members_sha256={echoed_members[:16]!r} but this "
                            f"sampler's member union is {self.corpus_members_sha256[:16]!r}; "
                            "refusing grants (a different member list maps the same "
                            "grants onto other bytes; a missing echo is unverifiable)"
                        )
                shard, cover = int(doc["shard"]), int(doc["cover"])
                if completed_query and "completed_tokens" in doc:
                    self.completed_tokens_delivered = True
                if observe:
                    self._observe_lr_latch(doc, url)
                    self._served_tokens_base = max(
                        self._served_tokens_base,
                        int(doc.get("served_tokens_base", 0) or 0),
                    )
                    self._start_cursor = max(
                        self._start_cursor, int(doc.get("start_cursor", 0) or 0)
                    )
                    if state is not None and "served_tokens" in doc:
                        value = int(doc["served_tokens"])
                        if value >= 0:
                            self._authority_served_tokens = max(self._authority_served_tokens or 0, value)
                            if self._lambda_observe_tokens is not None:
                                self._lambda_observe_tokens(value)
                    self._observe_grant_clock(
                        shard, cover, permute_seed=int(doc.get("grant_permute_seed", 0) or 0)
                    )
                else:
                    # Early worker: pure identity check only (raises
                    # SystemExit -> parked by the worker); NO state.
                    self._check_lr_thresholds(doc, url)
                return shard, cover
            except urllib.error.HTTPError as exc:
                if exc.code == 409:
                    # Geometry mismatch is a configuration error — never
                    # retried into silence (the consuming boundary retries
                    # it for a BOUNDED grace after a phase advance, loudly).
                    raise GeometryRefused(
                        f"authority rejected geometry: {exc.read()!r}"
                    ) from exc
                if exc.code == 503:
                    # The successor authority is up but has not imported
                    # its predecessor's handoff yet (WP F): retry class,
                    # named loudly so an operator can tell it from an
                    # outage.
                    now = time.monotonic()
                    if now - self._awaiting_handoff_logged > 30.0:
                        self._awaiting_handoff_logged = now
                        print(
                            f"dynamic_shards_AWAITING_HANDOFF box={self.box_id} "
                            f"seq={seq} url={url}",
                            flush=True,
                        )
                last = exc
            except Exception as exc:  # noqa: BLE001 - next mirror
                last = exc
        raise ConnectionError(f"no grant authority reachable: {last}")

    # ---- phase advance (WP F client API; consumed by the trainer's
    # transition routine, WP D) ---------------------------------------
    def advance(self):
        """The typed ``advance`` outcome once a refusal was observed:
        ``mesh.data.phase_advance.PhaseAdvance`` (raises ``PhaseFinish``
        for the terminal outcome, ``ValueError`` before any refusal)."""
        from mesh.data.phase_advance import PhaseAdvance

        doc = self.phase_document()
        if not doc:
            raise ValueError("no phase-end document observed yet")
        return PhaseAdvance.from_document(doc)

    def record_completed_tokens(self, inputs, unmasked, *, rank, accepted=True):
        """Consumption counters (NEXT.md section 10). Delivery piggybacks on
        the next CONSUMING grant request (``_fetch_grant`` with ``observe``):
        cumulative per-rank totals, retry-idempotent on the authority, never
        an extra RPC and never a blocking call on the step thread."""
        from mesh.data.completed_tokens import CompletedTokens
        if not hasattr(self, '_completed_tokens'):
            self._completed_tokens = CompletedTokens()
            self.completed_tokens_delivered = False
            # Report epoch: a relaunch under the SAME incarnation restarts the
            # local counters at zero; the authority keys totals by epoch so the
            # post-restart work adds instead of hiding under the old maximum.
            self._completed_epoch = int(time.time_ns())
        self._completed_rank = int(rank)
        self._completed_tokens.add(inputs, unmasked, accepted=accepted)

    def _completed_tokens_query(self) -> str:
        counters = getattr(self, '_completed_tokens', None)
        if counters is None:
            return ""
        c = counters.payload()
        return (f"&rank={self._completed_rank}&ce={self._completed_epoch}&ci={c['input']}&cu={c['unmasked']}"
                f"&ca={c['abandoned']}")

    def phase_ack(self, outcome: str, *, transition_id: str = "", done: int = -1,
                  dropped_seqs=(), step: int = -1) -> dict:
        """Acknowledge this box's phase outcome to the authority (status
        exposes per-box acknowledgements). ``dropped_seqs`` only under the
        phase's ``drop`` close policy (the authority refuses otherwise).
        Raises RuntimeError on a refusal, ConnectionError when no mirror
        answers."""
        last: Exception | None = None
        dropped = ",".join(str(int(k)) for k in dropped_seqs)
        for url in self.assign_urls:
            try:
                with urllib.request.urlopen(
                    f"{url}/phase_ack?box={self.box_id}&inc={self.incarnation}"
                    f"&outcome={outcome}&transition={transition_id}"
                    f"&done={int(done)}&step={int(step)}&dropped={dropped}"
                    + (f"&phase={self.expected_phase_id}" if self.expected_phase_id else ""),
                    timeout=self._timeout,
                ) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                if exc.code == 409:
                    raise RuntimeError(f"authority refused the phase ack: {exc.read()!r}") from exc
                last = exc
            except Exception as exc:  # noqa: BLE001 - next mirror
                last = exc
        raise ConnectionError(f"no grant authority reachable for phase_ack: {last}")

    def _grant(self, seq: int) -> tuple[int, int]:
        """The grant for ``seq``, blocking until an authority answers.

        The CONSUMING path — byte-for-byte the pre-prefetch behaviour: a
        fresh authority round on the training thread that merges the
        latch echo and the served-token clock at fetch time (the early
        worker never populates this cache). The only additions are the
        parked-refusal check and the idempotence cross-check against an
        early answer for the same seq.
        """
        seq = int(seq)
        self._raise_parked_refusal()
        with self._grant_lock:
            cached = self._grant_cache.get(seq)
            refused = self._early_phase_complete.get(seq)
        if cached is not None:
            return cached
        if refused is not None:
            self._phase_document = dict(refused)
            raise CorpusPhaseComplete(refused)
        deadline_log = time.monotonic()
        refusal_sleep = 2.0
        while True:
            self._raise_parked_refusal()
            try:
                grant = self._fetch_grant(seq)
                break
            except ConnectionError:
                if time.monotonic() - deadline_log > 30.0:
                    deadline_log = time.monotonic()
                    print(
                        f"dynamic_shards_BLOCKED box={self.box_id} "
                        f"seq={seq} (grant authority unreachable)",
                        flush=True,
                    )
                time.sleep(2.0)
            except GeometryRefused as exc:
                # A 409 right after a phase advance can be the endpoint
                # mid-switch / restarting into the new phase: retry with
                # backoff inside the bounded grace, loudly; past it the
                # refusal surfaces exactly as before (never silently).
                now = time.monotonic()
                if self._geometry_refused_since is None:
                    self._geometry_refused_since = now
                elapsed = now - self._geometry_refused_since
                if self.geometry_refusal_grace_s <= 0.0 or elapsed >= self.geometry_refusal_grace_s:
                    self._geometry_refused_since = None
                    raise
                if now - self._geometry_refused_logged > 30.0 or elapsed < 0.001:
                    self._geometry_refused_logged = now
                    print(
                        f"dynamic_shards_GEOMETRY_REFUSED_RETRY box={self.box_id} seq={seq} "
                        f"phase={self.expected_phase_id!r} elapsed_s={elapsed:.0f} "
                        f"grace_s={self.geometry_refusal_grace_s:.0f} error={str(exc)[:200]!r}",
                        flush=True,
                    )
                time.sleep(min(refusal_sleep, max(0.1, self.geometry_refusal_grace_s - elapsed)))
                refusal_sleep = min(30.0, refusal_sleep * 2.0)
        if self._geometry_refused_since is not None:
            print(
                f"dynamic_shards_GEOMETRY_REFUSAL_CLEARED box={self.box_id} seq={seq} "
                f"phase={self.expected_phase_id!r} after_s={time.monotonic() - self._geometry_refused_since:.0f}",
                flush=True,
            )
            self._geometry_refused_since = None
        early = self._store_grant(seq, grant)
        if early is not None and tuple(early) != tuple(grant):
            # Grants are idempotent per (box, seq); a different answer
            # means a non-idempotent / wrong authority. The FRESH answer
            # is authoritative (its latch/clock were just merged); the
            # warm was wasted. Loud, never silent.
            print(
                f"dynamic_shards_EARLY_GRANT_MISMATCH box={self.box_id} "
                f"seq={seq} early={tuple(early)} fresh={tuple(grant)} "
                "(authority not idempotent? using the fresh grant)",
                flush=True,
            )
        return grant

    def _raise_parked_refusal(self) -> None:
        """Re-raise a SystemExit the early-grant worker parked (lineage /
        LR-threshold refusal): checked before AND inside the blocking
        boundary grant, so an unreachable authority can never bury a
        refusal that is already known."""
        with self._grant_lock:
            err = self._early_error
            self._early_error = None
        if err is not None:
            raise err

    def _store_grant(
        self, seq: int, grant: tuple[int, int]
    ) -> tuple[int, int] | None:
        """Install the CONSUMED grant and pop its early answer in ONE lock
        section (Review prefetch r3 #3): a worker can never slip a
        differing early answer in between the comparison and the
        install (its insert refuses once the seq is in the cache).
        Returns the popped early answer for the mismatch cross-check.
        Idempotent server answers make an unbounded cache pointless:
        keep a short history for retries within the window; the
        bookkeeping maps are pruned to the same horizon."""
        with self._grant_lock:
            early = self._early_grants.pop(int(seq), None)
            self._grant_cache[int(seq)] = grant
            for k in sorted(self._grant_cache)[:-8]:
                del self._grant_cache[k]
            keep = min(self._grant_cache) if self._grant_cache else 0
            self._early_grants = {
                s: g for s, g in self._early_grants.items() if s > keep
            }
            self._early_last_try = {
                s: t for s, t in self._early_last_try.items() if s >= keep
            }
            self._early_ctx = {
                s: c for s, c in self._early_ctx.items() if s >= keep
            }
            self._next_warmed = {
                key: parts for key, parts in self._next_warmed.items()
                if key[0] >= keep
            }
        return early

    def _request_early_grant(self, seq: int, on_landed: tuple) -> None:
        """Fetch ``seq``'s grant in the background, best effort.

        Never blocks the training thread: one authority round per
        ``MESH_DATA_PREFETCH_GRANT_RETRY_S`` cooldown, failures are quiet
        (the consuming path retries loudly at the boundary as before).
        A SystemExit (lineage / LR-threshold refusal) is parked for the
        training thread to re-raise — see ``_prefetch_next_window``.
        ``on_landed`` = (prefetch, seq-1, call, local_rank) of the asking
        call; the worker warms whatever is already due when the grant
        lands (a landing after the window's last call warms nothing —
        the boundary then fetches cold exactly as before this feature).
        """
        now = time.monotonic()
        with self._grant_lock:
            if seq in self._grant_cache or seq in self._early_grants:
                return
            if seq in self._early_inflight:
                # A worker is fetching: refresh the call index it will
                # warm up to when the grant lands.
                self._early_ctx[seq] = on_landed
                return
            if now - self._early_last_try.get(seq, -1e9) < self._early_retry_s:
                return  # cooldown after a failed attempt: nothing stored
            self._early_inflight.add(seq)
            self._early_last_try[seq] = now
            self._early_ctx[seq] = on_landed

        def _work() -> None:
            ctx = None
            try:
                try:
                    grant = self._fetch_grant(seq, observe=False)
                except SystemExit as exc:
                    with self._grant_lock:
                        self._early_error = exc
                    return
                except CorpusPhaseComplete as exc:
                    # The NEXT window is refused: remember it for the
                    # boundary (no parked refusal -- the current window
                    # is granted and must be consumed to its end).
                    with self._grant_lock:
                        self._early_phase_complete[seq] = dict(exc.doc)
                    return
                except BaseException:  # noqa: BLE001 - quiet; boundary retries
                    return
                with self._grant_lock:
                    # Warm-only map: the consuming cache is the training
                    # thread's (a boundary that already fetched wins).
                    if seq not in self._grant_cache:
                        self._early_grants[seq] = (int(grant[0]), int(grant[1]))
                    ctx = self._early_ctx.get(seq)
                if ctx is not None:
                    try:
                        self._warm_next_parts(*ctx)
                    except BaseException:  # noqa: BLE001 - warm is optional
                        pass
            finally:
                with self._grant_lock:
                    self._early_inflight.discard(seq)
                    self._early_ctx.pop(seq, None)

        try:
            _mesh_threads.Thread(
                target=_work, name=f"mesh-grant-early-{seq}", daemon=True
            ).start()
        except Exception:  # noqa: BLE001 - thread exhaustion: cooldown, retry
            with self._grant_lock:
                self._early_inflight.discard(seq)
                self._early_ctx.pop(seq, None)

    def _rank_slice_first_sample(
        self, shard: int, local_rank: int, cover: int
    ) -> int:
        """First corpus sample of ``local_rank``'s contiguous slice of
        the granted shard (the level-1 feistel of shard_sample_indices)."""
        per_rank = self.calls_per_window * self.batch_size
        phys = feistel_permutation(
            int(shard), self.n_shards,
            self.base_seed + int(cover) * 0x10001,
        )
        return int(phys) * self.shard_samples + int(local_rank) * per_rank

    def _prefetch_next_window(
        self, prefetch, seq: int, call: int, local_rank: int
    ) -> None:
        """Warm the NEXT window's per-rank slice in evenly spaced parts.

        From call ``frac * calls_per_window`` onward: the next grant is
        requested in the background; once cached, part ``p`` of the
        slice (``parts`` equal token ranges) is warmed when the window
        reaches its share of the remaining calls. All warms are
        idempotent (blocks already cached / in flight are skipped) and
        best effort — a failure here can only cost the pre-fix cold
        fetch at the boundary, never correctness.
        """
        self._raise_parked_refusal()
        self._warm_next_parts(prefetch, seq, call, local_rank)

    def _prefetch_depth_for(self, data) -> int:
        """Effective lookahead depth (windows) for ``data``.

        MESH_CORPUS_PREFETCH_WINDOWS clamped so that the CURRENT window
        plus every warmed window of this rank's slice fits ``data``'s
        block cache (RemoteTokenFile geometry: ``_block_tokens`` /
        ``_cache_cap``; a stand-in without them keeps the configured
        depth -- the LRU cache then bounds memory and a boundary costs at
        most the pre-fix cold fetch). Logged once when clamped.
        """
        depth = int(self._prefetch_windows)
        block_tokens = getattr(data, "_block_tokens", None)
        cache_cap = getattr(data, "_cache_cap", None)
        self._prefetch_block_geometry = (int(block_tokens or 0), int(cache_cap or 0))
        if depth > 0 and block_tokens and cache_cap:
            slice_tokens = (
                self.calls_per_window * self.batch_size * self.seq_len + 1
            )
            # +1: the slice is not block-aligned.
            blocks_per_window = -(-slice_tokens // int(block_tokens)) + 1
            fits = int(cache_cap) // blocks_per_window - 1
            if fits < depth:
                if not self._prefetch_depth_logged:
                    self._prefetch_depth_logged = True
                    print(
                        f"dynamic_shards_PREFETCH_DEPTH_CLAMPED box={self.box_id}"
                        f" requested={depth} effective={max(0, fits)}"
                        f" cache_blocks={int(cache_cap)}"
                        f" blocks_per_window={blocks_per_window}",
                        flush=True,
                    )
                depth = max(0, fits)
        self._prefetch_depth = depth
        return depth

    def _warm_next_parts(
        self, prefetch, seq: int, call: int, local_rank: int
    ) -> None:
        """The warm itself (no error surfacing): training thread AND the
        early-grant worker (on landing) call this; all state under the
        lock, ``prefetch`` (RemoteTokenFile.prefetch_tokens) is
        thread-safe and idempotent.

        Depth ``_prefetch_depth`` windows (Track D): window ``seq + k``
        for k = 1..depth is warmed on the SAME part schedule; grants are
        asked for IN ORDER (window k's early grant lands -- its landing
        re-runs this warm -- before k + 1 is requested), so the extra
        outstanding grants never overtake each other. Depth 1 is
        byte-for-byte the original single-window warm."""
        depth = int(self._prefetch_depth)
        block_tokens, cache_cap = self._prefetch_block_geometry
        # Samples within a rank's contiguous slice are shuffled: measure
        # remaining consumption in block-equivalents, not physical offsets.
        remaining_tokens = (self.calls_per_window - call - 1) * self.batch_size * self.seq_len
        prefix_blocks = min(self._prefetch_blocks, cache_cap // 2)
        near_end = (block_tokens > 0 and prefix_blocks > 0 and
                    remaining_tokens <= self._prefetch_blocks * block_tokens)
        if (
            self._prefetch_frac <= 0.0
            or self._prefetch_parts <= 0
            or self._prefetch_windows <= 0
            or (depth <= 0 and not near_end)
        ):
            return
        cpw = self.calls_per_window
        start_call = min(cpw - 1, int(cpw * self._prefetch_frac))
        if call < start_call and not near_end:
            return
        span_calls = max(1, cpw - start_call)
        parts = max(1, min(self._prefetch_parts, span_calls))
        due = max(0, min(parts, ((call - start_call) * parts) // span_calls + 1))
        per_rank = cpw * self.batch_size
        # +1: the last sample's target token (get_batch reads seq_len+1).
        slice_tokens = per_rank * self.seq_len + 1
        part_len = -(-slice_tokens // parts)
        for k in range(1, max(depth if due else 0, int(near_end)) + 1):
            nxt = int(seq) + k
            with self._grant_lock:
                grant = self._early_grants.get(nxt) or self._grant_cache.get(nxt)
            if grant is None:
                self._request_early_grant(
                    nxt, (prefetch, int(seq), int(call), int(local_rank))
                )
                return
            key = (nxt, int(local_rank))
            with self._grant_lock:
                done = self._next_warmed.setdefault(key, set())
                todo = [p for p in range(due if k <= depth else 0) if p not in done]
                if near_end and k == 1 and -1 not in done:
                    todo.append(-1)
            if not todo:
                continue
            shard, cover = grant
            first_sample = self._rank_slice_first_sample(
                shard, local_rank, cover
            )
            base = first_sample * self.seq_len
            for p in todo:
                if p == -1:
                    # Limit touched blocks even for an unaligned slice.
                    count = min(slice_tokens, max(1, prefix_blocks * block_tokens - base % block_tokens))
                    start = base
                else:
                    lo = p * part_len
                    count = min(part_len, slice_tokens - lo)
                    start = base + lo
                try:
                    # Record only admitted parts. Saturation (or submission
                    # failure) leaves this part due on the next call. Legacy
                    # warmers returning None admit everything as before.
                    if count > 0 and prefetch([(start, count)]) is False:
                        continue
                except Exception:  # noqa: BLE001 - warm is optional
                    continue
                with self._grant_lock:
                    done.add(p)

    # ---- sample math ----------------------------------------------------
    def shard_sample_indices(
        self, shard: int, local_rank: int, call: int, cover: int = 0
    ) -> np.ndarray:
        """Corpus sample indices for (shard, rank, call, cover).

        Two-level shuffle: level 1 permutes WHICH physical region the
        granted shard is (feistel over n_shards, per cover); level 2
        shuffles within this rank's CONTIGUOUS per-rank slice of that
        region. The box's ranks together read the region exactly once —
        block-cache-optimal, no cross-rank read amplification.
        """
        if not 0 <= int(local_rank) < self.ranks_per_box:
            raise ValueError(
                f"local_rank {local_rank} outside [0, {self.ranks_per_box})"
            )
        per_rank = self.calls_per_window * self.batch_size
        phys = feistel_permutation(
            int(shard), self.n_shards,
            self.base_seed + int(cover) * 0x10001,
        )
        pos = int(call) * self.batch_size + np.arange(
            self.batch_size, dtype=np.int64
        )
        intra = feistel_permutation(
            pos, per_rank,
            self.base_seed
            + int(cover) * 0x10001
            + (int(phys) + 1) * 0x9E3779B1
            + (int(local_rank) + 1) * 0x85EBCA77,
        )
        return (
            int(phys) * self.shard_samples
            + int(local_rank) * per_rank
            + intra
        )

    # ---- trainer surface ------------------------------------------------
    def phase_probe(self, sample_step_base: int, count: int) -> None:
        """Resolve every window the next ``count`` micro-batches touch.

        Called at the START of an iteration (before any forward) so a
        refused window surfaces as ``CorpusPhaseComplete`` BEFORE a
        partial iteration runs. The grants are the SAME consuming
        ``_grant`` calls ``get_batch`` makes (idempotent per (box, seq),
        cached for the loader), so data allocation is unchanged; an
        iteration straddling a window boundary fetches the next window's
        grant a few micro-batches early -- the early-grant worker already
        does that from 3/4 of the window on.
        """
        base = self._local_sample_step(sample_step_base)
        count = max(1, int(count))
        first_seq = base // self.calls_per_window
        last_seq = (base + count - 1) // self.calls_per_window
        for seq in range(first_seq, last_seq + 1):  # EVERY window, however many
            try:
                self._grant(seq)
            except CorpusPhaseComplete as exc:
                # Abandoned-tail accounting (reviewer 2026-09-12 #2): the
                # sample steps of THIS iteration that fall in windows the
                # authority already granted (seqs < the refused one) were
                # ALLOCATED -- they count in the served clock and the phase
                # budget -- but are never trained, because the iteration is
                # dropped whole at the previous completed boundary. Bounded
                # by one iteration per box per phase end; reported so the
                # phase ledger can distinguish allocated / trained /
                # abandoned tokens. (Every rank of the box asks the same
                # (box, seq) keys, so no rank holds work the others lack.)
                refused_at = seq * self.calls_per_window
                abandoned_steps = max(0, min(refused_at, base + count) - base)
                doc = dict(exc.doc)
                doc.update(
                    refused_seq=int(seq),
                    iteration_sample_step_base=int(base),
                    iteration_micro_batches=int(count),
                    calls_per_window=int(self.calls_per_window),
                    abandoned_sample_steps=int(abandoned_steps),
                    abandoned_samples=int(abandoned_steps * self.batch_size * self.ranks_per_box),
                    abandoned_tokens=int(abandoned_steps * self.batch_size * self.ranks_per_box * self.seq_len),
                )
                self._phase_document = dict(doc)
                raise CorpusPhaseComplete(doc) from None

    def phase_document(self) -> dict | None:
        """The authority's phase record once a refusal was observed."""
        return dict(self._phase_document) if self._phase_document else None

    def _local_sample_step(self, sample_step: int) -> int:
        """The trainer's cumulative sample step in THIS phase's stream."""
        step = int(sample_step) - self.sample_step_offset
        if step < 0:
            raise ValueError(
                f"sample_step {int(sample_step)} precedes this sampler's phase "
                f"(offset {self.sample_step_offset})"
            )
        return step

    def _sample_chunks(
        self, dataset, sample_step: int, local_rank: int, batch_size: int
    ) -> list[np.ndarray]:
        """The ``seq_len + 1``-token chunk of every sample of this call: the
        grant, the sample math, the prefetch and the reads of ``get_batch``,
        verbatim (both batch builders share them)."""
        if int(batch_size) != self.batch_size:
            raise ValueError(
                f"batch_size {batch_size} != configured {self.batch_size}"
            )
        if getattr(dataset, "_fixed_sample_len", None) is not None:
            raise NotImplementedError(
                "dynamic sharding does not support fixed_blocks corpora"
            )
        step = self._local_sample_step(sample_step)
        seq = step // self.calls_per_window
        call = step % self.calls_per_window
        shard, cover = self._grant(seq)
        idx = self.shard_sample_indices(shard, local_rank, call, cover)
        starts = idx * self.seq_len
        prefetch = getattr(dataset.data, "prefetch_tokens", None)
        if prefetch is not None:
            spans = [(int(s), self.seq_len + 1) for s in starts]
            nxt = self.shard_sample_indices(
                shard, local_rank,
                min(call + 1, self.calls_per_window - 1), cover,
            ) * self.seq_len
            spans += [(int(s), self.seq_len + 1) for s in nxt]
            prefetch(spans)
            self._prefetch_depth_for(dataset.data)
            self._prefetch_next_window(prefetch, seq, call, int(local_rank))
        chunks: list[np.ndarray] = []
        for s in starts:
            chunks.append(np.asarray(
                dataset.data[int(s): int(s) + self.seq_len + 1]
            ).astype(np.int64))
        return chunks

    def get_batch(
        self, dataset, sample_step: int, local_rank: int, batch_size: int
    ):
        chunks = self._sample_chunks(dataset, sample_step, local_rank, batch_size)
        inputs = np.empty((len(chunks), self.seq_len), dtype=np.int64)
        targets = np.empty((len(chunks), self.seq_len), dtype=np.int64)
        for i, chunk in enumerate(chunks):
            inputs[i] = chunk[:-1]
            targets[i] = chunk[1:]
        return torch.from_numpy(inputs), torch.from_numpy(targets)

    def get_packed_batch(
        self, dataset, sample_step: int, local_rank: int, batch_size: int,
        config,
    ):
        """``get_batch`` plus the packed-document data (MESH_PACKED_DOCS=1):
        a ``mesh.data.packed_docs.PackedBatch`` whose ``inputs`` are byte-
        identical to ``get_batch``'s, whose ``targets`` carry the pad-tail
        loss mask and whose ``cu_seqlens`` / ``max_seqlen`` come from the
        in-band EOS positions (module docstring of packed_docs). Same
        grants, same reads, same sample math: data allocation is unchanged.
        """
        from mesh.data.packed_docs import pack_rows

        chunks = self._sample_chunks(dataset, sample_step, local_rank, batch_size)
        return pack_rows(chunks, config)

    def get_docmask_batch(self, dataset, sample_step: int, local_rank: int, batch_size: int):
        """Same grants, reads and raw-token accounting as get_batch."""
        from mesh.data.packed_docs import docmask_rows
        return docmask_rows(self._sample_chunks(dataset, sample_step, local_rank, batch_size))
