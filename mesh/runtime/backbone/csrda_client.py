"""Relay-merge transport for the coupled Sparse-RDA outer lane.

`BackboneCsrdaMerge` is the `is_csrda_merge_transport` counterpart to the
gather-mode `BackboneRDACollective` it replaces (WSC_CSRDA_MERGE.md §7):
one consolidated contribution up, one committed result down, per box per
fragment round — never a peer's packet. It is dispatched inside
`coupled_sparse_rda_collective` by the EXPLICIT capability flag, before any
process-group code path; the algebra never lives here.

Failure taxonomy (§5.8) is enforced in types:

  * `CsrdaRetryableError` — timeouts, transport errors, backpressure,
    fenced/tombstoned rounds. The async layer's tolerate-failures drop
    absorbs these; EF + ordered replay re-settle the boundary.
  * `CsrdaFatalError` — every deterministic refusal and proven-fork
    condition. LATCHED on the instance: `fatal_error` is checked by
    `OuterBackboneSync.maybe_sync` every step and by checkpoint quiescence,
    so a protocol mismatch stops the box loudly within one step instead of
    detaching it silently for a run (the dead-interim lesson, §0).

The settlement cursor (`confirm_applied`) advances only when the outer lane
confirms a result landed on live state — fetch-then-lose degrades to
replay-after-included, never to a silent fork.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import logging
import os
import threading
import time

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.coupled_sparse_rda import fragment_offsets

logger = logging.getLogger(__name__)

_TRANSIENT_CODES = (
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.CANCELLED,
)

_LANE = "csrda"

_FATAL_NACKS = (
    "csrda_semantic_mismatch",
    "csrda_geometry_mismatch",
    "csrda_topology_mismatch",
    "csrda_identity_conflict",
    "csrda_malformed_contribution",
    "csrda_refused_storeless",
    "csrda_contribution_oversize",
    "unknown merge mode",
)
_RETRYABLE_NACKS = ("csrda_backpressure",)


class CsrdaRetryableError(RuntimeError):
    """Transient: drop the round; EF + replay absorb it (§5.8)."""


class CsrdaFatalError(RuntimeError):
    """Deterministic refusal or proven fork: latch and stop loudly (§5.8)."""


_TERMINAL_SKIP = object()
_UNRESOLVED = object()


def split_replay_horizon(
    missing: list[int], horizon: int
) -> tuple[list[int], list[int]]:
    """Split missed boundaries into (fence_skip, fetch).

    Overflow older than `horizon` is NOT downloaded (the 288-round f32
    dump). EF holds the unsent residual. `horizon <= 0` fences everything.
    """
    keep = max(0, int(horizon))
    missed = [int(b) for b in missing]
    if keep == 0:
        return missed, []
    if len(missed) <= keep:
        return [], missed
    return missed[:-keep], missed[-keep:]


def last_elapsed_boundary(
    completed_step: int,
    *,
    fragment_id: int,
    n_fragments: int,
    interval: int,
    start_step: int = 0,
) -> int:
    """The highest boundary index of `fragment_id` due at or before
    `completed_step` (0 = none yet). Deterministic on every box — the basis
    of both the cursor bootstrap and the checkpoint settlement horizon."""
    offsets = fragment_offsets(n_fragments, interval)
    offset = offsets[fragment_id]
    first_step = offset if offset > 0 else interval
    relative = int(completed_step) - int(start_step)
    if relative < first_step:
        return 0
    return 1 + (relative - first_step) // interval


class BackboneCsrdaMerge:
    """One-upload/one-download csrda exchange over the backbone relay."""

    # Explicit capability opt-in (never inheritance): dispatched in
    # coupled_sparse_rda_collective BEFORE the process-group paths.
    is_csrda_merge_transport = True
    # And explicit opt-OUT of the gather-mode RDA dispatch.
    is_rda_collective = False
    # `fetch_fragment(settle_probe=...)` is understood: a caller that has
    # passed a window without offering into it may arm the relay's
    # never-born gap clock through the consume fetch.
    supports_settle_probe = True
    # `settle_missed(quick=..., consume_replay_only=...)` is understood: the
    # HELD-OFFER protocol (coupled_sparse_rda.csrda_exchange_fragment) runs
    # a quick pass before offering and a full pass after.
    supports_quick_settle = True

    def __init__(
        self,
        connection,
        *,
        world_size: int,
        rank: int,
        generation: str,
        relays: list,
        every: int,
        fragments: int,
        start_step: int = 0,
        resume_step: int = 0,
        deadline_s: float = 600.0,
        fence_grace_s: float | None = None,
        replay_horizon: int | None = None,
        round_ttl_s: float | None = None,
        _test_skip_construction_verify: bool = False,
    ) -> None:
        self._fetch_only = (
            os.environ.get("MESH_PX_CSRDA_FETCH_ONLY", "0") == "1"
        )
        # OPPORTUNISTIC contributor (learner contract v2, 2026-08-27): a
        # box OUTSIDE the expected world that offers real trunk windows.
        # Its contributions merge whenever they land before commit; it is
        # never expected, never waited for (weight-0 membership keeps it
        # out of every expected set server-side), and — like fetch-only —
        # it never ARBITRATES terminality: no head fences, no settle
        # probes. Fresh-start rationale: 16 learner boxes' trunk gradients
        # are most of the fleet's trunk signal; discarding them (v1
        # fetch-only) was only defensible on a mature model.
        self._opportunistic = (
            os.environ.get("MESH_PX_CSRDA_OPPORTUNISTIC", "0") == "1"
        )
        self._passive_terminality = self._fetch_only or self._opportunistic
        _fetch_only = self._fetch_only or self._opportunistic
        if world_size < 1 or rank < 0 or (
            rank >= world_size and not _fetch_only
        ):
            # Fetch-only followers (learner contract) sit OUTSIDE the
            # contributing world: world_size counts the boxes whose offers
            # form rounds (the owners); a follower keeps its true fleet
            # node id as rank purely for telemetry/inclusion checks and
            # never appears in any round.
            raise CsrdaFatalError(
                f"csrda box roster invalid: rank {rank} of {world_size}"
            )
        if not generation:
            # §4: multi-box runs fail closed without a barrier-agreed launch
            # generation — start_step-scoped namespaces re-enter a prior
            # incarnation's rounds after a same-checkpoint relaunch.
            raise CsrdaFatalError(
                "csrda relay merge requires a fleet generation id "
                "(MESH_FLEET_GENERATION via fleet_generation_id())"
            )
        if not relays:
            raise CsrdaFatalError(
                "csrda relay merge requires the fleet relay list "
                "(derived from MESH_BACKBONE_ENDPOINTS) — the client-carried topology "
                "authority (WSC_CSRDA_MERGE.md §3.3)"
            )
        self.conn = connection
        self._world = int(world_size)
        self._rank = int(rank)
        self._ns = str(generation)
        self.topology_digest_value = wire.topology_digest(list(relays))
        self.every = int(every)
        self.fragments = int(fragments)
        self.start_step = int(start_step)
        self.deadline_s = float(deadline_s)
        # RESULT-FETCH CHAIN (integration r2 #1): a committed result can
        # legitimately take ~2 x round_deadline to become fetchable (the
        # non-committer deadline, the CSRP hop, then the committer's own
        # deadline), so the fetch phase gets its own CHAINED budget
        # 2D + drain margin — the ONE pinned margin shared with the gdn2c
        # lane (§12.2 pins 180 s -> 420 s at D=120; code fallback matches
        # the knob's code default). A single D-bounded fetch tombstoned
        # healthy ~200 s WAN rounds via the replay fence.
        self.drain_margin_s = float(
            os.environ.get("MESH_PX_GDN2_CROSSNODE_DRAIN_MARGIN_S", "60")
        )
        # THE MISSING ROW (c32-borealis-a gen-5, fleet-wide fatal): the
        # chain must be anchored to the SERVER csrda round deadline S —
        # the lane's own knob (WSC §4: contributor spread is step-skew
        # across boxes), NOT the client RPC deadline. Nobody exported it;
        # the server fell back to the generic 120 s while the design
        # cross-box spread at ramp is ~422 s: relays deadline-committed
        # with 2-3 of 4 contributors and the late/partial results blew
        # every client settle budget. S >= spread 422 + CSRP hop (~45 s
        # for the ~200 MB fp32 partial inter-relay) -> 480; worst chained
        # commit ~ 2S (non-committer deadline -> partial hop -> fresh
        # committer deadline).
        self.server_deadline_s = float(
            os.environ.get("MESH_BACKBONE_CSRDA_DEADLINE_S", "480")
        )
        # Fix C (dual server deadlines): S above is now the relay's ACCEPT
        # deadline; the round COMMITS at the epoch-anchored commit deadline
        # (default S + 90: measured ~45s inter-relay partial hop + partial
        # serialize/merge margin). The fetch chain keys on the COMMIT
        # clock -- but the historical 2S term stays as a floor: it bounds
        # the unstamped/old-peer worst case (origin ships at its accept
        # close + hop + late committer adoption <= 2S under the skew<=S
        # assumption the old chain already baked in). At the defaults
        # commit (S+90) <= 2S for every S >= 90, so the envelope numbers
        # are UNCHANGED (§12.2's 420s at S=180; 1020s at S=480); the
        # commit term only governs if an operator raises commit past 2S,
        # and then the chain follows it instead of silently under-waiting.
        self.server_commit_deadline_s = float(
            os.environ.get("MESH_BACKBONE_CSRDA_COMMIT_DEADLINE_S", "0")
            or 0.0
        ) or (
            # Same default rule as the relay (_lane_deadlines_s): the full
            # +90 lag at every production S, proportional at harness
            # scales, commit <= 2S by construction.
            self.server_deadline_s + min(90.0, self.server_deadline_s)
        )
        self.fetch_chain_s = (
            max(2.0 * self.server_deadline_s, self.server_commit_deadline_s)
            + self.drain_margin_s
        )
        from mesh.runtime.quiesce_clock import QuiesceClock as _FenceClock

        # v29 lane-local fence clock (see settle_missed): the outer's
        # presave fence enters it; complete_checkpoint exits it.
        self._fence_clock = _FenceClock()
        # Contribute timeout (integration r3 #2): a 17 MB upload on a
        # congested link can legitimately take minutes, and gRPC restarts
        # a timed-out stream at byte zero (the rap_plane n2 death: a 30 s
        # budget died mid-item every time) — so the per-attempt timeout is
        # >= D (120 s), with TWO attempts, and the pending-chain row is
        # solved for exactly that: 2 x 120 + fetch chain 420 = 660 s
        # <= ttl/4 = 900 s staleness (1.36x).
        self.contribute_timeout_s = max(
            self.deadline_s,
            float(os.environ.get("MESH_PX_CSRDA_CONTRIBUTE_TIMEOUT_S", "120")),
        )
        self.contribute_attempts = 2
        # FULL retention requirement (integration r2 #5): the launcher
        # exports the trainer-computed h + lead + 1 so client and trainer
        # enforce the SAME number; unset falls back to the client-local
        # floor h + 1 (still a real check, just the client-verifiable
        # half).
        _required_env = os.environ.get("MESH_PX_CSRDA_REQUIRED_SPAN", "")
        self.required_span = (
            int(_required_env) if _required_env.strip() else None
        )
        self.fence_grace_s = float(
            fence_grace_s
            if fence_grace_s is not None
            else os.environ.get("MESH_PX_CSRDA_FENCE_GRACE_S", "240")
        )
        self.round_ttl_s = float(
            round_ttl_s
            if round_ttl_s is not None
            else os.environ.get("MESH_BACKBONE_ROUND_TTL_S", "3600")
        )
        self.replay_horizon = int(
            replay_horizon
            if replay_horizon is not None
            else os.environ.get("MESH_PX_CSRDA_REPLAY_HORIZON", "6")
        )
        self._ctx = threading.local()
        self._lock = threading.Lock()
        # Cursor bootstrap (§7): everything due at or before the incarnation's
        # resume step is settled BY DEFINITION — it is inside the fleet
        # checkpoint every box resumed from; the new generation's rounds
        # start after it.
        self._settled = {
            fragment: last_elapsed_boundary(
                int(resume_step),
                fragment_id=fragment,
                n_fragments=self.fragments,
                interval=self.every,
                start_step=self.start_step,
            )
            for fragment in range(self.fragments)
        }
        now = time.monotonic()
        self._settled_wall = {fragment: now for fragment in range(self.fragments)}
        # v36: apply-digest chain watermarks track the settlement cursor's
        # bootstrap — boundaries inside the resume cut are never decoded,
        # never chained (chains restart at 0 each generation).
        self._chain_watermarks = dict(self._settled)
        self._chain_pending: dict[int, dict[int, bytes]] = {}
        self._replay_only: dict[int, int] = {}
        self.fatal_error: CsrdaFatalError | None = None
        self.metrics: dict[str, float] = {
            "csrda_rounds": 0.0,
            "csrda_included_rounds": 0.0,
            "csrda_excluded_rounds": 0.0,
            "csrda_replayed_rounds": 0.0,
            "csrda_replay_fenced": 0.0,
            "csrda_contribute_s": 0.0,
            "csrda_fetch_s": 0.0,
            "csrda_unclassified_nack": 0.0,
            "csrda_fatal": 0.0,
            "csrda_hose_hits": 0.0,
            "csrda_hose_misses": 0.0,
            "csrda_hose_not_ready": 0.0,
            "csrda_hose_rpcs": 0.0,
            "csrda_hose_prefetch_ready": 0.0,
            "csrda_hose_ram_bytes": 0.0,
            "csrda_hose_disk_bytes": 0.0,
            "csrda_hose_inflight": 0.0,
            "csrda_hose_spills": 0.0,
        }
        self._hose = None
        self._contract_verified = False
        self._contract_verified_at = 0.0
        if not _test_skip_construction_verify:
            # UNCONDITIONAL retention/topology handshake at construction
            # (integration r2 #5): a box must not START against a relay
            # whose deployed span cannot serve its replay contract — the
            # settle-time check only ran once the box was already lagging.
            # Transient relay unavailability at boot gets a bounded retry,
            # then fails the launch loudly (fail-closed: a box that cannot
            # verify its contract must not train).
            handshake_exc: Exception | None = None
            # Default matches the original 3-attempt / ~12s budget so
            # unit tests stay fast. Production launch sets
            # MESH_CSRDA_HANDSHAKE_S=90 so a Relay_c syncer restart
            # does not kill the box before W&B even inits.
            budget_raw = os.environ.get("MESH_CSRDA_HANDSHAKE_S")
            if budget_raw is None and os.environ.get("MESH_FABRIC", "0") == "1":
                budget_raw = "180"
            if budget_raw is None:
                attempts = 3
                for attempt in range(attempts):
                    try:
                        self._verify_home_relay_digest()
                        break
                    except CsrdaRetryableError as exc:
                        handshake_exc = exc
                        time.sleep(min(2.0 * (attempt + 1), 5.0))
                else:
                    raise self._latch_fatal(
                        CsrdaFatalError(
                            "csrda relay contract unverifiable at "
                            f"construction: {handshake_exc}"
                        )
                    )
            else:
                deadline = time.monotonic() + max(0.0, float(budget_raw))
                attempt = 0
                while True:
                    try:
                        self._verify_home_relay_digest()
                        break
                    except CsrdaRetryableError as exc:
                        handshake_exc = exc
                        attempt += 1
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise self._latch_fatal(
                                CsrdaFatalError(
                                    "csrda relay contract unverifiable at "
                                    f"construction: {handshake_exc}"
                                )
                            ) from exc
                        logger.warning(
                            "csrda handshake retry attempt=%d remaining=%.1fs err=%s",
                            attempt,
                            remaining,
                            handshake_exc,
                        )
                        time.sleep(min(2.0 * attempt, 5.0, remaining))
        self._maybe_start_hose()

    def _maybe_start_hose(self) -> None:
        """Standing FetchResult prefetch. Default off (unit tests pass a
        dummy connection). Production wrappers set MESH_PX_CSRDA_HOSE=1."""
        from mesh.runtime.backbone.csrda_hose import (
            CsrdaHose,
            hose_enabled,
            hose_wan_rank,
        )

        if self._hose is not None or not hose_enabled():
            return
        # Node-scoped bucket: only the physical leader FetchResult's.
        # Ranks 1–7 construct BackboneCsrdaMerge for the object graph but
        # must not open a second (eighth) hose.
        if not hose_wan_rank():
            return
        self._hose = CsrdaHose(self)
        self._hose.start()

    # ------------------------------------------------------------ plumbing --
    def world_size(self) -> int:
        return self._world

    def rank(self) -> int:
        return self._rank

    def set_round_context(self, *, fragment_id: int, boundary_index: int) -> None:
        self._ctx.fragment = int(fragment_id)
        self._ctx.boundary = int(boundary_index)
        hose = getattr(self, "_hose", None)
        if hose is not None:
            hose.request(self.round_key(int(fragment_id), int(boundary_index)))

    def round_context(self) -> tuple:
        fragment = getattr(self._ctx, "fragment", None)
        boundary = getattr(self._ctx, "boundary", None)
        if fragment is None or boundary is None:
            raise CsrdaFatalError(
                "csrda exchange without a bound round context"
            )
        return fragment, boundary

    def round_key(self, fragment_id: int, boundary: int) -> str:
        return f"csrda-{self._ns}-f{int(fragment_id)}b{int(boundary)}"

    def fence_kind(self) -> str:
        return f"csrda_topo:{self.topology_digest_value:x}"

    def confirm_applied(self, fragment_id: int, settled_through: int) -> None:
        """Advance the settlement cursor — ONLY on confirmed live apply.

        v36: ALSO the apply-digest chain's advance seam. The chain must be
        a pure function of the APPLIED prefix — the same state the drain's
        epoch guard protects — never of decode traffic: gen cc129b99 died
        when a re-decode of an already-applied round (f0b2, identical
        bytes, stale-apply correctly rejected by the epoch guard) advanced
        the decode-seam chain a second time, forking a healthy box's ref
        hash. Decode now only STASHES link digests; this seam folds them
        in boundary order, exactly once, on the training thread —
        atomically with the fragment epoch the cohort comparator keys on."""
        with self._lock:
            fragment = int(fragment_id)
            if int(settled_through) > self._settled.get(fragment, 0):
                self._settled[fragment] = int(settled_through)
            self._settled_wall[fragment] = time.monotonic()
            self._fold_chain_links(fragment, int(settled_through))
            through = self._settled[fragment]
            # B2 apply-ACK batching (b010 expiry fix): queue this applied
            # boundary; flushed below OUTSIDE the lock. Idempotent MAX
            # semantics server-side make lost/duplicate flushes harmless.
            flush_items = None
            _ack_ns = getattr(self, "_ns", None)
            if _ack_ns is not None and getattr(self, "conn", None) is not None:
                pending = getattr(self, "_apply_ack_pending", None)
                if pending is None:
                    pending = self._apply_ack_pending = {}
                    self._apply_ack_last_flush = time.monotonic()
                # MUST match the store's retention-gate key derivation
                # (_csrda_round_identity): prefix is 'csrda-{ns}', so the
                # group is 'csrda-{ns}|f{frag}' — a bare '{ns}|f{frag}' row
                # would never anchor retention (caught by the B2 store test).
                grp = f"csrda-{_ack_ns}|f{fragment}"
                if int(through) > int(pending.get(grp, -1)):
                    pending[grp] = int(through)
                do_flush = (
                    len(pending) >= 8
                    or (time.monotonic() - self._apply_ack_last_flush) >= 60.0
                )
                flush_items = dict(pending) if do_flush else None
                if do_flush:
                    pending.clear()
                    self._apply_ack_last_flush = time.monotonic()
        hose = getattr(self, "_hose", None)
        if hose is not None:
            hose.notify_settled(fragment, through)
        if flush_items:
            try:
                self.conn.stub.ApplyAck(
                    pb.ApplyAckRequest(
                        run_id=self.conn.run_id,
                        box_id=int(self._rank),
                        items=[
                            pb.ApplyAckItem(grp=g, boundary=int(bd))
                            for g, bd in flush_items.items()
                        ],
                    ),
                    timeout=5.0,
                )
                self.conn.record("csrda_apply_acks_sent", float(len(flush_items)))
            except Exception:
                # Best-effort: re-queue for the next flush (MAX-merge).
                with self._lock:
                    for g, bd in flush_items.items():
                        if int(bd) > int(self._apply_ack_pending.get(g, -1)):
                            self._apply_ack_pending[g] = int(bd)
                self.conn.record("csrda_apply_ack_flush_failed")

    def settled_boundary(self, fragment_id: int) -> int:
        with self._lock:
            return self._settled.get(int(fragment_id), 0)

    def mark_replay_only(self, fragment_id: int, up_to_boundary: int) -> None:
        """Checkpoint settlement (§7): the next exchange for this fragment
        settles through `up_to_boundary` INCLUSIVE and skips contribution."""
        with self._lock:
            self._replay_only[int(fragment_id)] = int(up_to_boundary)

    def _record(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def suppress_fatal_latch_on_this_thread(self) -> None:
        """v38 (corridor audit #3): mark THIS thread's failures as
        non-latching. The prepared-snapshot finalizer resolves rounds on a
        background thread over this SAME collective — a terminal fetch
        outcome there (expired/poison marker, refused fence, hard-failure
        budget) must fail the FINALIZE (its caller catches and reports),
        never execute the training lane by latching fatal_error."""
        self._ctx.suppress_fatal_latch = True

    def _latch_fatal(self, exc: CsrdaFatalError) -> CsrdaFatalError:
        if getattr(self._ctx, "suppress_fatal_latch", False):
            self.metrics["csrda_fatal_suppressed"] = (
                self.metrics.get("csrda_fatal_suppressed", 0.0) + 1.0
            )
            logger.error(
                "csrda finalizer-thread failure (latch suppressed): %s", exc
            )
            return exc
        with self._lock:
            if self.fatal_error is None:
                self.fatal_error = exc
            self.metrics["csrda_fatal"] = 1.0
        logger.error("csrda transport latched fatal: %s", exc)
        return exc

    def close(self) -> None:
        # The BackboneConnection is shared by every other backbone lane and
        # owned by the trainer (§7). The hose is ours — stop the prefetch
        # workers; do not close the connection.
        hose = getattr(self, "_hose", None)
        if hose is not None:
            hose.stop()
            self._hose = None

    # ------------------------------------------------------------ exchange --
    def settle_missed_provisional(
        self,
        *,
        current_boundary: int,
        expectations: dict,
        after_boundary: int,
    ):
        """HELD-OFFER continuation pass: ``settle_missed`` from an in-call
        provisional position (see its docstring). Returns
        ``(results, decided_through)``."""
        # INVOCATION-LOCAL handoff (Review r4 #1): the pass records its
        # decided position on the calling THREAD's context, never in a
        # fragment-keyed shared slot -- a force-failed zombie worker for
        # the same fragment still runs on its own thread and must not be
        # able to hand its decided position to the replacement worker
        # (which would then skip a committed replay).
        ctx = self._pass_ctx()
        ctx.pass_decided = int(after_boundary)
        results, _skip = self.settle_missed(
            current_boundary=current_boundary,
            expectations=expectations,
            quick=False,
            after_boundary=int(after_boundary),
        )
        decided = int(getattr(ctx, "pass_decided", int(after_boundary)))
        return results, max(int(after_boundary), decided)

    def _pass_ctx(self):
        ctx = getattr(self, "_ctx", None)
        if ctx is None:
            ctx = self._ctx = threading.local()
        return ctx

    def _note_pass_decided(self, fragment: int, decided: int) -> None:
        # Thread-local by design (see settle_missed_provisional): the pass
        # runs on the invoking worker thread; pool threads only fetch.
        self._pass_ctx().pass_decided = int(decided)

    def settle_missed(
        self,
        *,
        current_boundary: int,
        expectations: dict,
        quick: bool = False,
        after_boundary: int | None = None,
    ):
        """Settle every unsettled boundary strictly below `current_boundary`
        (through it, in replay-only mode). Returns (results, skip_current).

        ``quick`` (HELD-OFFER protocol, 51f0 catch-up cascade 2026-09-02):
        every gap gets a SHORT budget (MESH_PX_CSRDA_QUICK_SETTLE_S, default
        5 s) -- the head included -- with no fence and no re-wave: the pass
        arms every gap's never-born clock and replays what is already
        decided, but never waits for a decision, so the caller's offer into
        the current boundary lands at the due step instead of after the
        never-born envelope. Ignored in replay-only (checkpoint) mode,
        which keeps the full budgets.

        ``after_boundary`` (HELD-OFFER continuation, Review r3 #2 -- use
        ``settle_missed_provisional``): settle from an IN-CALL provisional
        position -- the last boundary the caller already applied on its
        shadow this call -- WITHOUT ever writing the durable cursor, which
        advances only at the outer confirm seam after the writeback lands
        (a cancelled job re-replays everything). Restarting from the
        durable cursor would hand a committed replay back a second time
        and double-apply it on the shadow. A provisional pass never
        consumes a replay-only (checkpoint) mark and records its decided
        position (trailing terminals included -- durable rows, and the
        in-call prefix confirms as a whole or not at all) for the
        provisional wrapper to return."""
        if self.fatal_error is not None:
            raise self.fatal_error
        fragment, _ = self.round_context()
        provisional = after_boundary is not None
        with self._lock:
            cursor = self._settled.get(fragment, 0)
            last_wall = self._settled_wall.get(fragment, time.monotonic())
            replay_only_through = (
                None if provisional else self._replay_only.pop(fragment, None)
            )
        if provisional:
            cursor = max(int(cursor), int(after_boundary))
        skip_current = replay_only_through is not None
        quick = bool(quick) and not skip_current
        upper = (
            int(replay_only_through)
            if skip_current
            else int(current_boundary) - 1
        )
        missing = list(range(cursor + 1, upper + 1))
        if not missing:
            self._note_pass_decided(fragment, int(cursor))
            return [], skip_current
        # Wall-clock staleness (§5.3): beyond ~round_ttl/4 without a
        # settlement we cannot prove what we missed — rejoin via checkpoint.
        # QUIESCE-AWARE (v6 post-mortem): time the fleet spent frozen at a
        # save barrier / eval hold is not lag — a 25-minute step-500
        # quiesce blew every staleness/wall budget fleet-wide and cost the
        # checkpoint. The clock subtracts frozen intervals; the relay's
        # durable retention is boundary-count-based, so frozen time never
        # erodes what the store can still serve.
        from mesh.runtime.quiesce_clock import GLOBAL_QUIESCE_CLOCK

        now = time.monotonic()
        stale_s = (
            now - last_wall
            - GLOBAL_QUIESCE_CLOCK.excluded_since(last_wall, now)
            # v29: FENCE-WINDOW exclusion — a fenced fragment cannot
            # settle BY DEFINITION (no minting), so fence-open time is
            # not staleness. v28's 593-657s latches were exactly the
            # mint->fence->barrier->eval->drain arithmetic on fenced
            # first-boundary fragments; the global quiesce clock only
            # covers barrier-entry onward — the fence opens ~50 steps
            # earlier. Lane-local clock, entered/exited by the outer.
            - self._fence_clock.excluded_since(last_wall, now)
        )
        if self._fence_clock.in_quiesce():
            # v30 HARD CLAMP: fence open => staleness is AT MOST the
            # pre-fence accrual, for every fragment (pre-fence mints
            # included), whatever any clock path missed.
            _entered = getattr(self, "_fence_entered_wall", now)
            stale_s = min(stale_s, max(0.0, _entered - last_wall))
        if stale_s > self.round_ttl_s / 8.0:
            # HALF-STALE WATCHDOG (gen a659…/v37, box-C starvation at step
            # 402): one box's settle scheduling starved for 35 minutes —
            # decodes at 33% of its peers' volume with a clean WAN path
            # and a healthy relay — and the postmortem had NO evidence of
            # what the 12 exchange workers were doing. At half the fatal
            # budget, dump every thread's stack ONCE per episode so the
            # next starvation names its own wedge point.
            episodes = getattr(self, "_stale_dump_episodes", None)
            if episodes is None:
                episodes = {}
                self._stale_dump_episodes = episodes
            if episodes.get(fragment) != int(last_wall):
                episodes[fragment] = int(last_wall)
                # af00 forensics tax: unbounded per-episode dumps bloated
                # the trainer log by ~700k lines. Four full dumps identify
                # any wedge; after that, the one-line watchdog print (below)
                # still fires per episode.
                _dumps = getattr(self, "_stale_dump_total", 0)
                self._stale_dump_total = _dumps + 1
                import faulthandler
                import sys as _sys

                _dump = _dumps < 4
                print(
                    "csrda_half_stale_watchdog="
                    f'{{"fragment": {int(fragment)}, '
                    f'"stale_s": {stale_s:.0f}, '
                    f'"cursor": {int(cursor)}, '
                    f'"missing": {len(missing)}}}'
                    + (" — thread stacks follow" if _dump else ""),
                    flush=True,
                )
                if _dump:
                    faulthandler.dump_traceback(file=_sys.stderr)
                    self._record("csrda_half_stale_dumps")
        _alarm_floor = getattr(self, "_stale_alarm_floor_s", None)
        if _alarm_floor is None:
            import os as _os_alarm

            # ae60 finding (2026-08-23): the alarm ages all read 5.4-5.5 ks
            # -- i.e. exactly the FRAGMENT ROTATION PERIOD (48 fragments x
            # ~2 applied per 25-step window x ~9.5 s/step ~= 5.7 ks). A
            # fragment's settle wall re-stamps once per rotation BY DESIGN,
            # so a threshold below the rotation period alarms on every
            # healthy fragment once per rotation. This is also the true
            # shape of the ae51-54 deaths: the then-FATAL TTL/4 tripwire sat
            # marginally under the natural rotation period, so the fleet
            # deterministically died ~90 min in. Operators can raise the
            # alarm floor above the rotation period; the FULL-TTL fatal
            # below is unaffected.
            _alarm_floor = float(
                _os_alarm.environ.get(
                    "MESH_PX_CSRDA_STALE_ALARM_S",
                    str(self.round_ttl_s / 4.0),
                )
            )
            self._stale_alarm_floor_s = _alarm_floor
        if stale_s > max(self.round_ttl_s / 4.0, _alarm_floor):
            # 2026-08-23: was a hard fatal that killed the fleet. It is a
            # DETECTOR wired to a kill switch, and it fired in four
            # consecutive generations (ae51/52/53/54) for a condition that is
            # now recoverable: the underlying wedge was an UNBOUNDED
            # activation deferral (async_coupled_sparse_rda: a lost round was
            # deferred forever and the fragment could never re-submit). That
            # is bounded and self-re-arming now, so a stale fragment heals
            # instead of latching. Killing a 1T-token run because one fragment
            # is late destroys far more than it protects.
            #
            # Still LOUD, and still escalates: if a fragment stays stale past
            # a full TTL -- i.e. re-arm itself is not working -- that is a
            # genuine protocol failure and we keep the fatal.
            self._record("csrda_settlement_stale_alarms")
            if not getattr(self, "_stale_alarmed", None):
                self._stale_alarmed = set()
            if fragment not in self._stale_alarmed:
                self._stale_alarmed.add(fragment)
                print(
                    f"csrda_settlement_stale_ALARM: fragment {fragment} "
                    f"unsettled for {stale_s:.0f}s "
                    f"(> {max(self.round_ttl_s / 4.0, _alarm_floor):.0f}s)."
                    " Non-fatal: the "
                    "fragment re-arms and re-submits; debt/EF retains its "
                    "coordinates. Escalates to fatal at "
                    f"{self.round_ttl_s:.0f}s.",
                    flush=True,
                )
            if stale_s > self.round_ttl_s:
                raise self._latch_fatal(
                    CsrdaFatalError(
                        f"csrda_settlement_stale: fragment {fragment} "
                        f"unsettled for {stale_s:.0f}s (> full TTL "
                        f"{self.round_ttl_s:.0f}s) -- re-arm did not recover"
                    )
                )
        # TRUNK_LANE_REDESIGN v7 §5.2: the horizon is a pure BANDWIDTH cap.
        # Fetch the OLDEST `horizon` boundaries this pass (the cursor is
        # strictly contiguous, so oldest-first is the only order that can
        # ever advance it); everything newer simply waits for a later pass.
        # The ae66 death lived here: overflow used to be mass-FENCED with
        # sequential blocking 30s tombstone RPCs that killed rounds peers
        # were about to commit, while this box's counters read 0/0.
        # Client-side destruction is gone; the only client fence left is
        # the bounded head-hole closure inside _settle_one, and the server
        # refuses it for any round still inside its deadline envelope
        # (FENCE_WAIT).
        _total_missing = len(missing)
        missing = sorted(int(b) for b in missing)[: max(1, int(self.replay_horizon))]
        _deferred = _total_missing - len(missing)
        if _total_missing:
            # Unconditional visibility (v7 §10): a box pinned at exactly
            # the horizon used to be invisible.
            self._record("csrda_horizon_catchup", float(_total_missing))
            if _deferred:
                self._record("csrda_horizon_deferred", float(_deferred))
            try:
                print(
                    "csrda_horizon_catchup="
                    + (
                        f'{{"fragment": {int(fragment)}, '
                        f'"missing": {_total_missing}, '
                        f'"fetch": {len(missing)}, '
                        f'"deferred": {_deferred}, '
                        f'"horizon": {int(self.replay_horizon)}}}'
                    ),
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - telemetry only
                pass
        if not missing:
            self._note_pass_decided(fragment, int(cursor))
            return [], skip_current
        self._verify_home_relay_digest()
        # PARALLEL fetch, ORDERED apply (integration r3 #4): the per-
        # boundary pre-fence chain is 420 s, so a deep backlog settled
        # sequentially ran for hours. All missed boundaries are settled
        # CONCURRENTLY on a bounded pool (fetch/fence order across
        # boundaries is free — the ORDER contract is on APPLY, which the
        # sorted return preserves), the total is wall-clock bounded, and
        # exceeding the bound routes to the loud checkpoint-rejoin path.
        wall_budget = min(
            # V10: wall covers the worst LEGAL single-boundary chain in
            # one parallel wave: pre-fence fetch (2S+margin) + fence (30)
            # + post-fence fetch grace + slack.
            float(os.environ.get("MESH_PX_CSRDA_REPLAY_WALL_S", "1500")),
            # 2026-08-23 (Review P0 #5): this used to clamp against ttl/4,
            # so once a fragment crossed quarter-TTL the wall collapsed to
            # its 30 s floor and `csrda_replay_wall_exceeded` fired fatally
            # -- a second quarter-TTL kill switch hiding behind the one we
            # downgraded. Clamp against the FULL TTL, consistent with the
            # settlement policy: alarm through TTL, fatal only past it.
            max(self.round_ttl_s - stale_s, 30.0),
        )
        # V34 WALL-CLAMP FIX (design review §3, the doom every flight
        # died to): when staleness slack pushed the clamp BELOW one legal
        # settle chain, EVERY wave was guaranteed 0/N — the budget could
        # not fit even a single boundary's fetch->fence->grace sequence
        # (v34: fragments settled 0/1 in 738-924s budgets on all four
        # boxes vs the ~1440s chain). A doomed wave is strictly worse
        # than one chain's wall: FLOOR the budget at exactly one legal
        # chain. Genuine staleness still latches — the ttl/4 check above
        # runs BEFORE this floor and is untouched.
        one_legal_chain_s = self.fetch_chain_s + 30.0 + self.fence_grace_s
        if wall_budget < one_legal_chain_s:
            self._record("csrda_replay_wall_floored")
            wall_budget = one_legal_chain_s
        started = time.monotonic()
        outcomes: dict[int, object] = {}
        from concurrent.futures import ThreadPoolExecutor, wait

        # ONE parallel wave: the pool covers EVERY missed boundary (long-
        # poll fetches are parked gRPC streams, the load the relay worker
        # pool is explicitly sized for). V7 WEDGE FIX: NO context-manager
        # exit — its implicit shutdown(wait=True) joined workers still
        # polling out chained fetch budgets while the drain joined THIS
        # thread; every exit path here is shutdown(wait=False), and the
        # wait is chunked so a latch landing mid-settle aborts within
        # seconds (the workers observe the same latch in their own loops
        # and drain out on their own).
        pool = _mesh_threads.ThreadPoolExecutor(
            max_workers=min(96, len(missing)),
            thread_name_prefix="csrda-settle",
        )
        # NEVER-BORN RE-WAVE (51ef trunk-lane cascade, 2026-09-02). A wave
        # gives only its HEAD the full chain; every other gap gets a short
        # peek that ARMS the relay's never-born clock and returns
        # UNRESOLVED. When the head itself is a never-born gap it resolves
        # only after the commit envelope -- by which time the peeked gaps
        # behind it have been armed just as long and are tombstoned (or
        # tombstonable on the next probe), yet the pass ended with the
        # cursor exactly ONE boundary short of the contiguity gate. The
        # box then offered nothing, the current round was never born
        # fleet-wide (every owner was in the same state), and the next
        # pass repeated the shape: a self-sustaining lag with zero applies
        # ("missing":3 on every fragment, outer lag +1/step). Re-wave over
        # the contiguous suffix once the head decides TERMINAL: the new
        # head is already armed, so it resolves within the remaining
        # envelope and the cursor reaches b-1 -- the owner offers into the
        # current boundary and the round is born. Bounded by
        # MESH_PX_CSRDA_SETTLE_REWAVES (default 2) and by the wall budget
        # (never starts a wave the budget cannot cover). Cursor discipline
        # is untouched: a wave that produced a RESULT ends the pass at the
        # confirm seam exactly as before.
        _max_rewaves = max(
            0, int(os.environ.get("MESH_PX_CSRDA_SETTLE_REWAVES", "2") or 0)
        )
        _quick_kwargs: dict = {}
        if quick:
            _max_rewaves = 0
            # Its own budget, NOT the peek floor: production pins the peek
            # at 90 s for slow-link result transfers, and the quick pass
            # must never delay the offer that long (a slow committed blob
            # is simply picked up by the continuation pass).
            _quick_kwargs = {
                "fence": False,
                "budget_s": float(
                    os.environ.get("MESH_PX_CSRDA_QUICK_SETTLE_S", "5") or 5.0
                ),
            }
            self._record("csrda_settle_quick_passes")
        try:
            _wave_missing = list(missing)
            for _wave in range(1 + _max_rewaves):
                _head_boundary = min(_wave_missing)
                with self._lock:
                    _holes = getattr(self, "_head_hole_since", None)
                    if _holes is None:
                        _holes = self._head_hole_since = {}
                    _prev = _holes.get(int(fragment))
                    if _prev is None or _prev[0] != _head_boundary:
                        _holes[int(fragment)] = (
                            _head_boundary, time.monotonic()
                        )
                    _head_age_s = time.monotonic() - _holes[int(fragment)][1]
                # A re-wave head gets the head BUDGET but never a fence:
                # the pass keeps exactly one fence attempt (ae66 rate
                # limit, pinned by test_settle_never_fences_nonhead).
                _wave_kwargs = dict(_quick_kwargs) if _wave == 0 else {
                    "fence": False
                }
                futures = {
                    pool.submit(
                        self._settle_one,
                        fragment,
                        boundary,
                        expectations,
                        int(current_boundary),
                        boundary == _head_boundary,
                        _head_age_s if boundary == _head_boundary else 0.0,
                        **_wave_kwargs,
                    ): boundary
                    for boundary in _wave_missing
                }
                pending_futures = set(futures)
                while pending_futures:
                    if self.fatal_error is not None:
                        raise self.fatal_error
                    elapsed = time.monotonic() - started
                    if elapsed >= wall_budget:
                        for future in pending_futures:
                            future.cancel()
                        raise self._latch_fatal(
                            CsrdaFatalError(
                                "csrda_replay_wall_exceeded: fragment "
                                f"{fragment} settled "
                                f"{len(futures) - len(pending_futures)}/"
                                f"{len(missing)} boundaries in "
                                f"{elapsed:.0f}s (budget {wall_budget:.0f}s) "
                                "— rejoin via checkpoint"
                            )
                        )
                    done, pending_futures = wait(
                        pending_futures,
                        timeout=min(5.0, max(0.1, wall_budget - elapsed)),
                    )
                    for future in done:
                        boundary = futures[future]
                        outcomes[boundary] = future.result()  # re-raises fatals
                # NEXT-BOUNDARY PATCH (review v7-r1 #1): if the LAST pending
                # future completed successfully while a sibling latched, the
                # loop exits without another latch check — re-check before any
                # settled result is returned for apply.
                if self.fatal_error is not None:
                    raise self.fatal_error
                # Re-wave decision: only over a PURE-TERMINAL decided prefix
                # followed by an UNRESOLVED gap, and only when the remaining
                # wall covers one legal head chain (a wave the budget cannot
                # cover would convert a healthy pass into the wall fatal).
                _decided = 0
                for boundary in _wave_missing:
                    if outcomes.get(boundary) is _TERMINAL_SKIP:
                        _decided += 1
                    else:
                        break
                if _decided == 0 or _decided >= len(_wave_missing):
                    break
                if outcomes.get(_wave_missing[_decided]) is not _UNRESOLVED:
                    break
                if (
                    wall_budget - (time.monotonic() - started)
                    < one_legal_chain_s
                ):
                    self._record("csrda_settle_rewave_wall_skipped")
                    break
                if _wave >= _max_rewaves:
                    break
                _wave_missing = _wave_missing[_decided:]
                self._record("csrda_settle_rewaves")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        # v7 §5.2 ordered consume: advance strictly through the CONTIGUOUS
        # decided prefix -- committed results (returned for ordered apply)
        # and terminal skips (durably justified cursor jumps) -- and STOP
        # at the first unresolved boundary; everything beyond it retries
        # next pass. The cursor can never fork the chain: a skipped
        # boundary always has a durable terminal row behind it.
        # Cursor discipline (code-review r1, Review #4 / Review #2): the
        # cursor may only advance at the CONFIRM seam, after the async
        # job's live writeback lands -- an in-settle advance past a
        # committed-but-not-yet-written result would permanently suppress
        # it if the job is cancelled. Two safe shapes:
        #   * a PURE terminal prefix (no results => nothing can fail):
        #     advance directly -- every skip has a durable terminal row;
        #   * results present: the pass ends at the LAST RESULT; trailing
        #     terminals re-resolve instantly next pass, after confirms.
        # PROVISIONAL (held-offer continuation) passes never write the
        # durable cursor and may count a trailing terminal after a result:
        # the result is applied in-call on the shadow in order, the
        # terminal row is durable, and the whole prefix confirms at the
        # writeback (or none of it does).
        results = []
        _new_cursor = int(cursor)
        _pure_terminal_tail = None
        _resolved_any = False
        for boundary in sorted(outcomes):
            if int(boundary) != _new_cursor + 1:
                break
            outcome = outcomes[boundary]
            if outcome is _TERMINAL_SKIP:
                if results and not provisional:
                    # Trailing terminal after a result: stop the pass here;
                    # it re-resolves next pass once the result confirmed.
                    break
                _new_cursor = int(boundary)
                _pure_terminal_tail = int(boundary)
                _resolved_any = True
                self._record("csrda_replay_fenced")
                continue
            if outcome is _UNRESOLVED or outcome is None:
                self._record("csrda_replay_unresolved")
                break
            results.append(outcome)
            _new_cursor = int(boundary)
            _resolved_any = True
            self._record("csrda_replayed_rounds")
        if _pure_terminal_tail is not None and not results and not provisional:
            with self._lock:
                self._settled[int(fragment)] = max(
                    int(self._settled.get(int(fragment), 0)),
                    int(_pure_terminal_tail),
                )
        if _resolved_any:
            # v37: RESOLUTION is liveness. Stamp only on genuine progress;
            # an all-unresolved pass must let the staleness ladder see it.
            with self._lock:
                self._settled_wall[int(fragment)] = time.monotonic()
        self._note_pass_decided(fragment, int(_new_cursor))
        return results, skip_current

    def _verify_home_relay_digest(self) -> None:
        """Pre-fence digest handshake (§3.3): a restarted relay with a
        drifted peer list must never arbitrate a fence for us — it could
        route to a wrong committer and tombstone a round the fleet applied."""
        try:
            # Plane-split: CSRDA lives on the ckpt home. Health against
            # the ctl dest would compare Relay_d's digest to Relay_c's
            # authority and latch csrda_topology_mismatch.
            try:
                health = self.conn.stub.Health(
                    pb.HealthRequest(run_id=self.conn.run_id),
                    timeout=15.0,
                    channel="ckpt",
                )
            except TypeError:
                health = self.conn.stub.Health(
                    pb.HealthRequest(run_id=self.conn.run_id), timeout=15.0
                )
        except grpc.RpcError as exc:
            if exc.code() not in _TRANSIENT_CODES:
                self._note_hard_failure(f"health {exc.code()}")
            raise CsrdaRetryableError(
                f"csrda digest handshake failed: {exc.code()}"
            ) from exc
        except Exception as exc:
            # FabricRpcError is a grpc.RpcError; anything else (sidecar
            # 502, decode) is still a blip at construction, not a
            # topology mismatch.
            raise CsrdaRetryableError(
                f"csrda digest handshake failed: {exc}"
            ) from exc
        hi = int(health.metrics.get("csrda_topology_digest_hi", -1.0))
        lo = int(health.metrics.get("csrda_topology_digest_lo", -1.0))
        if hi < 0 or lo < 0:
            # Fabric Health used to fail-open as healthy=True with empty
            # metrics when the syncer was briefly unreachable. That is a
            # blip, not a pre-csrda relay — latching it killed the box
            # while its peers kept stepping.
            raise CsrdaRetryableError(
                "csrda relay health missing topology digest (retry)"
            )
        digest = (hi << 32) | lo
        if digest != self.topology_digest_value:
            raise self._latch_fatal(
                CsrdaFatalError(
                    f"csrda_topology_mismatch: home relay {digest:#x} != "
                    f"fleet authority {self.topology_digest_value:#x}"
                )
            )
        # Retention-contract handshake (joint ramp envelope, WSC §12.3):
        # the relay's DEPLOYED protection span is what actually guarantees
        # this client's ordered replay can be served — a trainer-side env
        # check enforces nothing on the relay process (the r5 consumption
        # gap). The client-verifiable part of the P >= h + lead + 1
        # inequality is P >= h + 1; the +lead term is the trainer launch
        # guard's half. Absent gauge = pre-envelope relay build: same
        # fatal class as a missing digest.
        relay_span = health.metrics.get("csrda_protect_boundaries", -1.0)
        if relay_span < 0:
            raise self._latch_fatal(
                CsrdaFatalError(
                    "csrda relay does not expose its protection span "
                    "(pre-ramp-envelope relay build?)"
                )
            )
        required = (
            self.required_span
            if self.required_span is not None
            else self.replay_horizon + 1
        )
        if int(relay_span) < required:
            raise self._latch_fatal(
                CsrdaFatalError(
                    "csrda_retention_too_small: relay protects "
                    f"{int(relay_span)} boundaries/fragment but the "
                    f"launch envelope requires >= {required} "
                    f"({'h+lead+1 via MESH_PX_CSRDA_REQUIRED_SPAN' if self.required_span is not None else 'h+1 client floor'}) "
                    "— raise MESH_BACKBONE_CSRDA_PROTECT_BOUNDARIES on "
                    "the relay (with its store budget) or shrink the "
                    "horizon/defer envelope"
                )
            )
        self._contract_verified = True
        self._contract_verified_at = time.monotonic()

    def _note_hard_failure(self, what: str) -> None:
        """Bounded budget for non-whitelisted transport faults (§5.8):
        UNKNOWN/INTERNAL-class errors and unclassified NACKs are not proven
        transient — after a budget they latch fatal rather than masking a
        broken relay as WAN weather."""
        if getattr(self._ctx, "suppress_fatal_latch", False):
            # v38: finalizer-thread faults must not spend the TRAINING
            # lane's lifetime budget — the counter is shared state and
            # never resets, so background resolves would silently walk
            # the live lane toward its 5th-strike fatal.
            return
        with self._lock:
            self._hard_failures = getattr(self, "_hard_failures", 0) + 1
            count = self._hard_failures
        if count >= 5:
            raise self._latch_fatal(
                CsrdaFatalError(
                    f"csrda_hard_failure_budget_exhausted: {what}"
                )
            )

    def _settle_one(
        self,
        fragment: int,
        boundary: int,
        expectations: dict,
        current_boundary: int | None = None,
        head: bool = False,
        head_age_s: float = 0.0,
        fence: bool = True,
        budget_s: float | None = None,
    ):
        """Resolve one missed boundary WITHOUT destroying shared state
        (TRUNK_LANE_REDESIGN v7 §5.2). ``fence=False`` is the re-wave head
        (settle_missed): full head budget, but the pass keeps exactly ONE
        fence attempt (the ae66 rate limit) -- an already-armed never-born
        gap is closed by the relay's own gap clock, never by a fence.
        ``budget_s`` overrides the fetch budget (the QUICK pass gives its
        head the peek budget: arm every gap's clock, replay what is already
        decided, never wait for a decision -- the offer must not wait).
        Outcomes:
          MergedResult      -- committed, decode succeeded;
          _TERMINAL_SKIP    -- durably terminal (served reason, or a fence
                               this box legally won on a dead HEAD hole);
          _UNRESOLVED       -- still OPEN/UNKNOWN; retry next pass.
        The only client fence left is the bounded HEAD-hole closure, and
        the server refuses it for any round inside its deadline envelope
        (FENCE_WAIT, inclusion=4) -- a laggard can no longer tombstone
        rounds its peers are about to commit (the ae66 death)."""
        key = self.round_key(fragment, boundary)
        # Non-head peek floor (2026-08-25, box-A/box-B degraded-inbound
        # postmortem): a committed 7 MB result on a 1-8 Mbps link needs
        # 30-60 s to TRANSFER; the old hard 15 s cap timed out mid-download
        # on every pass and the cursor never advanced -- apply starvation
        # with healthy commits. Slow links are the permissionless-hardware
        # normal; the peek must outlive a slow transfer, not just a fast
        # NOT_READY answer.
        _peek_floor = float(
            os.environ.get("MESH_PX_CSRDA_PEEK_BUDGET_S", "15") or 15.0
        )
        peek_budget = self.fetch_chain_s if head else min(
            _peek_floor, self.fetch_chain_s
        )
        if budget_s is not None:
            peek_budget = min(float(budget_s), self.fetch_chain_s)
        # Fetch-only followers must never INFLUENCE terminality (Review
        # re-review P0#2): settle probes arm the server's never-born gap
        # clock, and the head fence below can tombstone a round the owners
        # have not minted yet — an AHEAD follower closing windows on the
        # fleet. A follower only ever observes: no probe, no fence; holes
        # resolve via the owners' own probes/deadline machinery.
        blob, dtype = self._fetch(
            key, wait_s=peek_budget, allow_not_ready=True,
            settle=not getattr(self, "_passive_terminality", False),
        )
        if dtype and str(dtype).startswith("terminal:"):
            self._record("csrda_terminal_skipped")
            return _TERMINAL_SKIP
        if dtype == "unknown":
            return _UNRESOLVED
        if blob is None:
            if not head:
                return _UNRESOLVED
            # HEAD closure: one fence attempt per pass, no age gate -- the
            # fence is ALWAYS safe now. The server answers FENCE_WAIT for
            # any round inside its deadline envelope (a laggard can never
            # kill a live round -- the ae66 class), terminates only
            # expired rounds (their deadline machinery would anyway), and
            # tombstones never-created holes (a straggler minting later is
            # refused and conserves its window into the next boundary --
            # exactly-once holds). Without this, a fleet-wide unminted
            # boundary is a PERMANENT cursor wedge for everyone.
            if getattr(self, "_passive_terminality", False):
                # Followers/learners never arbitrate; wait for the owners'
                # decision (their probes/deadline machinery close holes).
                self._record("csrda_passive_hole_waits")
                return _UNRESOLVED
            if not fence:
                self._record("csrda_rewave_head_unresolved")
                return _UNRESOLVED
            try:
                committed = self._fence(key)
            except CsrdaRetryableError:
                return _UNRESOLVED
            if not committed:
                self._record("csrda_terminal_skipped")
                self._record("csrda_head_holes_closed")
                return _TERMINAL_SKIP
            blob, dtype = self._fetch(
                key, wait_s=self.fence_grace_s, allow_not_ready=False
            )
            if dtype and str(dtype).startswith("terminal:"):
                self._record("csrda_terminal_skipped")
                return _TERMINAL_SKIP
        return self._decode_result(
            blob, dtype, expectations, fragment=fragment, boundary=boundary
        )

    # NOTE: no contribute_only on this lane. Offering while the settle
    # cursor is behind violates exactly-once offer ownership (code-review
    # r1, Review #3): the per-fragment gate re-arms on writeback and the
    # deferred window can be offered twice. A behind box contributes
    # NOTHING for the boundary (coupled_sparse_rda defers); EF keeps the
    # mass in (param - reference) until it is caught up.

    def fetch_fragment(
        self,
        *,
        expectations: dict,
        ref_hash: int | None = None,
        applied_seq: int = 0,
        settle_probe: bool = False,
    ):
        """FETCH-ONLY exchange (GLOBAL_FLEET_PLAN.md learner contract).

        A follower/learner box never contributes to the trunk: it waits for
        the round the OWNERS commit and applies it verbatim, so its
        reference trajectory is bit-identical to the fleet chain (the same
        deterministic apply over the same committed inputs). No Contribute
        RPC ever leaves this box — the server never sees it in a round, so
        it can never be expected, waited on, or merged.

        ``settle_probe``: the caller is an OWNER that passed this window
        without offering into it (encode quarantine) — arm the relay's
        never-born gap clock so a round nobody births resolves inside one
        commit envelope instead of dead-waiting the fetch chain. Passive
        (fetch-only/opportunistic) transports never arbitrate and ignore it.

        Returns (MergedResult | None, rx_bytes); None = the round resolved
        terminal (skip, conserve nothing — followers hold no EF).
        """
        if self.fatal_error is not None:
            raise self.fatal_error
        fragment, boundary = self.round_context()
        key = self.round_key(fragment, boundary)
        if (
            not getattr(self, "_contract_verified", False)
            or time.monotonic() - self._contract_verified_at > 300.0
        ):
            self._verify_home_relay_digest()
        started = time.monotonic()
        blob, dtype = self._fetch(
            key, wait_s=self.fetch_chain_s, allow_not_ready=False,
            settle=bool(settle_probe)
            and not getattr(self, "_passive_terminality", False),
        )
        self._record("csrda_fetch_s", time.monotonic() - started)
        if dtype and str(dtype).startswith("terminal:"):
            # Follower semantics for EVERY terminal, ref_disagreement
            # included: nothing was offered, so there is nothing to retry
            # or conserve — skip and advance (contributors retry because
            # their offer must land exactly once; a follower has no offer).
            self._record("csrda_terminal_skipped")
            self._record("csrda_current_terminal")
            with self._lock:
                self._settled_wall[int(fragment)] = time.monotonic()
            return None, 0
        result = self._decode_result(
            blob, dtype, expectations, fragment=fragment, boundary=boundary
        )
        if ref_hash is not None:
            # A follower runs the same deterministic apply over the same
            # committed inputs, so its chain must match the cohort's. A
            # mismatch means this box's shadow state diverged — fatal-latch
            # exactly like a contributor fork (the box is ephemeral; it
            # parks and rejoins at the next generation).
            self._verify_ref_hash(
                int(ref_hash), result, own_seq=int(applied_seq)
            )
        if self.fatal_error is not None:
            raise self.fatal_error
        self._record("csrda_rounds")
        self._record("csrda_fetch_only_rounds")
        return result, len(blob)

    def exchange_fragment(self, payload: bytes):
        """Contribute + fetch the committed result for the bound round.
        Returns (MergedResult, included, tx_bytes, rx_bytes)."""
        if self.fatal_error is not None:
            raise self.fatal_error
        fragment, boundary = self.round_context()
        key = self.round_key(fragment, boundary)
        peek = wire.peek_contribution(payload)
        expectations = {
            "semantic_hash": peek["semantic_hash"],
            "geometry_hash": peek["geometry_hash"],
            "topology_digest": peek["topology_digest"],
        }
        if (
            not getattr(self, "_contract_verified", False)
            or time.monotonic() - self._contract_verified_at > 300.0
        ):
            # UNCONDITIONAL retention handshake (integration r2 #5, r3
            # #5): first exchange AND periodically thereafter — a relay
            # restarted/replaced behind the same endpoint (reconnects are
            # invisible at this layer) must be re-verified against the
            # topology digest and the deployed span, not trusted on a
            # construction-time answer forever.
            self._verify_home_relay_digest()
        started = time.monotonic()
        self._contribute(key, payload)
        self._record("csrda_contribute_s", time.monotonic() - started)
        started = time.monotonic()
        blob, dtype = self._fetch(
            key, wait_s=self.fetch_chain_s, allow_not_ready=False
        )
        self._record("csrda_fetch_s", time.monotonic() - started)
        if dtype and str(dtype).startswith("terminal:"):
            if str(dtype) == "terminal:ref_disagreement":
                # Pinned ae16 seam semantics (test_csrda_backbone_e2e Leg
                # 1): the in-cohort tombstone latches NOBODY -- every
                # contributor aborts RETRYABLE (EF holds the mass; the
                # skip is fleet-uniform), and the truly diverged box is
                # caught at the NEXT healthy commit's ref verification
                # (Leg 3 latch; Stage B adds quarantine for on-time
                # divergers).
                self._record("csrda_terminal_ref_disagreement")
                raise CsrdaRetryableError(
                    f"csrda ref_disagreement tombstone for {key}; "
                    "retry next boundary"
                )
            # v7 §4.6: the current round resolved durably UNCOMMITTED
            # (empty/retired/etc. -- served with its reason instead of
            # NOT_READY-forever). The offer is excluded-unconsumed: apply
            # nothing, conserve the window locally, advance past the
            # terminal. Callers receive result=None.
            self._record("csrda_terminal_skipped")
            self._record("csrda_current_terminal")
            # Cursor advances at the CONFIRM seam only: the collective
            # reports csrda_settled_through=boundary and the outer confirms
            # after the job's writeback lands (cancellation-safe). The wall
            # stamp is liveness, not ordering.
            with self._lock:
                self._settled_wall[int(fragment)] = time.monotonic()
            return None, False, len(payload), 0
        result = self._decode_result(
            blob, dtype, expectations, fragment=fragment, boundary=boundary
        )
        self._verify_ref_hash(
            int(peek["ref_hash"]), result,
            own_seq=peek.get("applied_seq"),
        )
        # Inclusion is read off the COMMITTED contributor set, never off
        # local RPC outcomes (the gdn2c double-credit lesson).
        included = self._rank in {int(b) for b in result.box_ids}
        # NEXT-BOUNDARY PATCH (review v7-r1 #1): same final-success window
        # as settle_missed — never hand back a result once a fatal latched.
        if self.fatal_error is not None:
            raise self.fatal_error
        self._record("csrda_rounds")
        self._record(
            "csrda_included_rounds" if included else "csrda_excluded_rounds"
        )
        return result, included, len(payload), len(blob)

    # ----------------------------------------------------------- transport --
    def _contribute(self, round_key: str, payload: bytes) -> None:
        head = pb.Header(
            run_id=self.conn.run_id,
            membership_epoch=self.conn.membership_epoch,
            round_key=round_key,
            weight=1.0,
            composer_id=self.conn.composer_id,
            node_id=self._rank,
            total_bytes=len(payload),
            dtype="opaque",
            merge="csrda",
        )

        def frames():
            first = True
            chunk = 4 * 1024 * 1024
            for offset in range(0, len(payload), chunk):
                piece = payload[offset : offset + chunk]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=head, payload=b"")

        last_exc = None
        for attempt in range(self.contribute_attempts):
            if self.fatal_error is not None:
                raise self.fatal_error
            try:
                ack = self.conn.stub.Contribute(
                    frames(), timeout=self.contribute_timeout_s
                )
            except grpc.RpcError as exc:
                last_exc = exc
                if exc.code() not in _TRANSIENT_CODES:
                    self._note_hard_failure(f"contribute {exc.code()}")
                self.conn.record("csrda_contribute_retries")
                time.sleep(min(2.0 * (attempt + 1), 6.0))
                continue
            if ack.error:
                error = str(ack.error)
                if "already committed" in error:
                    # Late: the committed bytes decide inclusion (§5.1).
                    self.conn.record("csrda_contribute_late")
                    n_late = self.conn.metrics.get("csrda_contribute_late", 0.0)
                    if n_late <= 3.0 or int(n_late) % 16 == 0:
                        print(
                            "csrda_contribute_late "
                            f"key={round_key} n={int(n_late)} "
                            f"box={self._rank}",
                            flush=True,
                        )
                    return
                if any(tag in error for tag in _FATAL_NACKS):
                    raise self._latch_fatal(
                        CsrdaFatalError(f"csrda contribute refused: {error}")
                    )
                if any(tag in error for tag in _RETRYABLE_NACKS):
                    raise CsrdaRetryableError(error)
                self._record("csrda_unclassified_nack")
                self._note_hard_failure(f"NACK {error[:120]}")
                raise CsrdaRetryableError(f"unclassified NACK: {error}")
            self.conn.record_wire("tx", _LANE, len(payload))
            return
        raise CsrdaRetryableError(
            f"csrda contribute failed for {round_key}: "
            f"{getattr(last_exc, 'code', lambda: last_exc)()}"
        )

    def _fetch_once(
        self,
        round_key: str,
        *,
        wait_s: float,
        rpc_timeout_s: float | None = None,
        settle_probe: bool = False,
    ):
        """One FetchResult long-poll. Returns (status, blob, dtype).

        ``settle_probe``: the caller attests it has PASSED this round's
        window and is blocked settling it — arms the relay's never-born
        gap clock (server-side tombstone after the commit envelope).
        Prefetch/lookahead callers MUST leave it False.

        ``status`` is a ResultChunk enum, or -1 on a transient transport
        error. Poison/expired are NOT interpreted here — the caller
        (hose worker or _fetch_loop) runs _accept_fetched_blob so the
        latch is the same on both paths. Does not loop.

        ``wait_s`` is the server long-poll. The historical 5s inner-tick
        cap lives in ``_fetch_loop``; a standing hose poll honors the
        full wait so the relay can hold until READY (INV-2: trainers
        dial, relays listen). ``rpc_timeout_s`` must exceed that hold
        so a NOT_READY at wait_ms is not raced by DEADLINE_EXCEEDED.
        """
        if self.fatal_error is not None:
            raise self.fatal_error
        remaining = max(0.0, float(wait_s))
        rpc_timeout = (
            float(rpc_timeout_s)
            if rpc_timeout_s is not None
            else max(5.0, remaining + 2.0)
        )
        try:
            stream = self.conn.stub.FetchResult(
                pb.ResultRequest(
                    run_id=self.conn.run_id,
                    round_key=round_key,
                    composer_id=self.conn.composer_id,
                    wait_ms=int(min(remaining, 60.0) * 1000),
                    settle_probe=bool(settle_probe),
                ),
                timeout=max(5.0, rpc_timeout),
            )
            blob = b""
            dtype = ""
            status = pb.ResultChunk.NOT_READY
            for chunk in stream:
                if chunk.HasField("header") or chunk.status != 0:
                    status = chunk.status
                    dtype = chunk.header.dtype or dtype
                blob += chunk.payload
            return int(status), blob, dtype
        except grpc.RpcError as exc:
            if exc.code() not in _TRANSIENT_CODES:
                self._note_hard_failure(f"fetch {exc.code()}")
            self.conn.record("csrda_fetch_retries")
            # 51f1 (2026-09-03): this branch was a SILENT counter, so a
            # relay that kept failing FetchResult (hose workers camped
            # 373-443 s, not_ready flat, csrda_fetch_transient 0) left no
            # trace of WHY. Bounded print of the status code: first 10,
            # then every 100th. AFTER accounting and guarded (Review r1):
            # a blocking or broken stdout must never skip the hard-
            # failure budget nor escape into the hose worker.
            try:
                with self._lock:
                    self._fetch_rpc_error_logged = (
                        getattr(self, "_fetch_rpc_error_logged", 0) + 1
                    )
                    _n = self._fetch_rpc_error_logged
                if _n <= 10 or _n % 100 == 0:
                    print(
                        f"csrda_fetch_rpc_error code={exc.code()} "
                        f"key={round_key} n={_n}",
                        flush=True,
                    )
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
            return -1, b"", ""
        except Exception as exc:  # noqa: BLE001 - fabric-transport transients
            # af00 postmortem: over the fabric stub this call can raise
            # FabricRpcError (gossip rpc deadline) or SidecarError (blob
            # fetch failed at the daemon). Neither is a caller bug and
            # neither must escape: an escaped exception ended the hose
            # worker's poll cycle for THIS key with the inflight claim
            # released only by luck of the finally, and the settle path
            # counted nothing. Classify as the same transient the gRPC
            # path returns; the cycle retries next pass.
            _name = type(exc).__name__
            if _name not in ("FabricRpcError", "SidecarError"):
                raise
            self.conn.record("csrda_fetch_retries")
            self.conn.record(f"csrda_fetch_transient_{_name}")
            _n = getattr(self, "_fetch_transient_logged", 0)
            if _n < 20 or _n % 200 == 0:
                self._fetch_transient_logged = _n + 1
                print(
                    f"csrda_fetch_transient key={round_key} "
                    f"{_name}: {str(exc)[:160]}",
                    flush=True,
                )
            else:
                self._fetch_transient_logged = _n + 1
            return -1, b"", ""

    def _accept_fetched_blob(self, round_key: str, blob: bytes, dtype: str):
        """Poison/expired latch + one-shot WAN RX accounting."""
        if dtype == "poison":
            raise self._latch_fatal(
                CsrdaFatalError(
                    f"csrda_round_poisoned: {round_key}: {blob[:200]!r}"
                )
            )
        if dtype == "expired":
            # REVERTED b011 (review finding: the tolerated-skip advanced
            # the additive apply chain over a MISSING committed update —
            # silent divergence / later ref_hash forks). CSRDA applies
            # new_ref = old_ref + committed_update; no role may skip a
            # committed round. Expiry stays fatal until the B2 exact-byte
            # repair path (peer read-repair + retained CID) serves the
            # original bytes instead of a terminal. The B2 encode-fail
            # fetch-fallback removes the delay that aged blobs out in the
            # first place (f10b17).
            raise self._latch_fatal(
                CsrdaFatalError(
                    f"csrda_committed_result_expired: {round_key}"
                )
            )
        self.conn.record_wire("rx", _LANE, len(blob))
        if self.fatal_error is not None:
            raise self.fatal_error
        return blob, dtype

    def _fetch(
        self, round_key: str, *, wait_s: float, allow_not_ready: bool,
        settle: bool = False,
    ):
        hose = getattr(self, "_hose", None)
        if hose is not None and hose.alive:
            return hose.wait_for(
                round_key, wait_s=wait_s, allow_not_ready=allow_not_ready,
                settle=settle,
            )
        return self._fetch_loop(
            round_key, wait_s=wait_s, allow_not_ready=allow_not_ready,
            settle=settle,
        )

    def _fetch_loop(
        self, round_key: str, *, wait_s: float, allow_not_ready: bool,
        settle: bool = False,
    ):
        deadline = time.monotonic() + float(wait_s)
        while True:
            # V7 WEDGE FIX: every wait loop observes the latched fatal —
            # a sibling worker latching mid-settle previously left this
            # loop polling out its full chained budget (~19 min) while the
            # checkpoint drain joined it unboundedly.
            if self.fatal_error is not None:
                raise self.fatal_error
            remaining = deadline - time.monotonic()
            status, blob, dtype = self._fetch_once(
                round_key,
                wait_s=max(0.0, min(remaining, 5.0)),
                rpc_timeout_s=max(5.0, remaining),
                settle_probe=settle,
            )
            if status < 0:
                if time.monotonic() >= deadline:
                    if allow_not_ready:
                        return None, ""
                    raise CsrdaRetryableError(
                        f"csrda fetch transport failure for {round_key}"
                    )
                time.sleep(0.5)
                continue
            if status == pb.ResultChunk.READY:
                return self._accept_fetched_blob(round_key, blob, dtype)
            if time.monotonic() >= deadline:
                if allow_not_ready:
                    return None, ""
                raise CsrdaRetryableError(
                    f"csrda result for {round_key} not committed in "
                    f"{wait_s:.0f}s"
                )
            time.sleep(0.25)

    def _fence(self, round_key: str) -> bool:
        """True: a commit exists (fetch it). False: durably tombstoned."""
        frame = pb.Frame(
            header=pb.Header(
                run_id=self.conn.run_id,
                membership_epoch=self.conn.membership_epoch,
                round_key=round_key,
                composer_id=self.conn.composer_id,
                node_id=self._rank,
                merge="fence",
                kind=self.fence_kind(),
            )
        )
        deadline = time.monotonic() + 30.0
        while True:
            if self.fatal_error is not None:
                raise self.fatal_error
            try:
                ack = self.conn.stub.Contribute(
                    iter([frame]),
                    timeout=max(5.0, deadline - time.monotonic()),
                )
            except grpc.RpcError as exc:
                if exc.code() not in _TRANSIENT_CODES:
                    self._note_hard_failure(f"fence {exc.code()}")
                if time.monotonic() >= deadline:
                    raise CsrdaRetryableError(
                        f"csrda fence transport failure for {round_key}: "
                        f"{exc.code()}"
                    ) from exc
                time.sleep(0.5)
                continue
            if ack.error:
                if "fence forward failed" in str(ack.error):
                    # forwarded downstream status arrives stringified; parse
                    # it so transient codes stay transient and others still
                    # consume the hard-failure budget (§5.8).
                    if not any(
                        code.name in str(ack.error)
                        for code in _TRANSIENT_CODES
                    ):
                        self._note_hard_failure(str(ack.error)[:120])
                    if time.monotonic() < deadline:
                        time.sleep(0.5)
                        continue
                    raise CsrdaRetryableError(str(ack.error))
                raise self._latch_fatal(
                    CsrdaFatalError(f"csrda fence refused: {ack.error}")
                )
            if int(getattr(ack, "inclusion", 0) or 0) == 4:
                # FENCE_WAIT (v7 §2.5): the round is live inside its
                # envelope; never a tombstone, never fatal.
                self.conn.record("csrda_fence_waits")
                raise CsrdaRetryableError(f"fence_wait: {round_key}")
            self.conn.record("csrda_fences")
            return bool(ack.committed)

    def verify_replay_ref_hash(self, own_hash, result, own_seq=None) -> None:
        """§5.5 applies to REPLAY consumers too: a replaying box compares
        its PRE-apply chain against the committed contributions'. v28: the
        hard comparison runs only when the round's cohort is UNIFORM (all
        contributors at one composition) — a mixed-cohort round has no
        single comparable truth for a replayer without its own seq, and
        counting it is honest where forking was a false positive. v36c:
        own_hash=None means the historical chain point could not be
        reconstructed (link history truncated) — count and skip; comparing
        a wrong-prefix chain is how healthy boxes get executed."""
        if own_hash is None:
            self.conn.record("csrda_replay_verify_unreconstructable")
            return
        seqs = getattr(result, "applied_seqs", None)
        if own_seq is None and seqs is not None and len(set(
            int(s) for s in seqs
        )) > 1:
            self.conn.record("csrda_replay_verify_mixed_cohort")
            return
        self._verify_ref_hash(int(own_hash), result, own_seq=own_seq)

    def _verify_ref_hash(self, own_hash: int, result, own_seq=None) -> None:
        """The §5.5 fork tripwire, and it BITES: replicated references are
        bit-identical by design, so any disagreement between this box's
        encode-time reference hash and the committed contributor plurality is
        a PROVEN fork — applying further common updates can never
        re-converge diverged references, so the minority stops for
        checkpoint rejoin. A tie latches everyone (the operator picks the
        surviving lineage)."""
        hashes = [int(h) for h in result.ref_hashes]
        if not hashes:
            return
        seqs = getattr(result, "applied_seqs", None)
        seqs = (
            [int(x) for x in seqs]
            if seqs is not None and len(seqs) == len(hashes)
            else None
        )
        # OWNER ELECTORATE ONLY (Review confirm #5): the plurality vote
        # decides who fatal-latches, and learner boxes (rank >= the
        # contributing world) may outnumber owners — a learner majority
        # or a 2-2 owner/learner tie must never latch healthy owners.
        # Filter hashes AND their composition tags to owner boxes;
        # learners still verify THEMSELVES against the owner plurality.
        _boxes_v = getattr(result, "box_ids", None)
        if _boxes_v is not None and len(_boxes_v) == len(hashes):
            _keep = [
                i for i, b in enumerate(_boxes_v)
                if int(b) < int(self._world)
            ]
            if not _keep:
                # No owner hash in the result: never latch on a
                # learner-only vote (quorum forbids such commits anyway).
                self.conn.record("csrda_ref_hash_no_owner_votes")
                return
            if len(_keep) < len(hashes):
                hashes = [hashes[i] for i in _keep]
                if seqs is not None:
                    seqs = [seqs[i] for i in _keep]
        # WIRE v2 — COMPOSITION-TAGGED verification (the fork-to-benign
        # design): a reference hash is only comparable between boxes whose
        # encodes reflect the SAME composition of applied merges. Group by
        # the applied-sequence watermark; disagreement is only PROVEN fork
        # within one's own cohort. A box with no same-composition peer is
        # simply ahead/behind on arrival (the regional pull-hop skew that
        # fatally forked the v22/v24 singletons) — counted, never fatal;
        # the sequence guard forces convergence and the divergence watch
        # still guards real drift.
        if own_seq is not None and seqs is not None and len(seqs) == len(
            hashes
        ):
            cohort = [
                h for h, s in zip(hashes, seqs)
                if s == int(own_seq)
            ]
            if not cohort:
                self.conn.record("csrda_ref_hash_unmatched_composition")
                return
            hashes = cohort
        counts: dict[int, int] = {}
        for value in hashes:
            counts[value] = counts.get(value, 0) + 1
        top = max(counts.values())
        winners = [value for value, count in counts.items() if count == top]
        if len(winners) == 1 and winners[0] == own_hash:
            return
        self.conn.record("csrda_ref_hash_disagree")
        # MID-GENERATION JOINER (dynamic-join): the apply-digest chain is
        # cumulative from generation start; a box that entered mid-stream
        # has a different chain root by construction and can NEVER match
        # the owner plurality — the mismatch carries no fork information
        # for it. Its tensor state still converges (applies are committed
        # byte-identical results) and it never arbitrates (weight 0), so
        # it records the disagreement and continues instead of latching.
        # Genesis-launched learners share the root and keep verifying;
        # the owners' mutual verification is the real tripwire either way.
        if (
            getattr(self, "_passive_terminality", False)
            or os.environ.get("MESH_OWNER_PROMOTE", "0") == "1"
        ) and os.environ.get("MESH_PX_CSRDA_JOINER", "0") == "1":
            # A PROMOTED owner also enters mid-stream with a fresh chain
            # root; its hashes sit in their own composition cohort (fresh
            # applied_seq) so the other owners' plurality is unaffected,
            # and the divergence watch still guards real drift.
            self.conn.record("csrda_ref_hash_disagree_joiner_skip")
            return
        # MID-GENERATION RE-ENTRANT OWNER (2026-09-01, the 1536 ENOSPC
        # recovery): an owner that died and resumed its own committed
        # checkpoint is the same case as the joiner above — its chain
        # root restarts at the resume step while the plurality's chain
        # is cumulative from generation start, so the mismatch carries
        # no fork information (own hash 0x0 vs plurality killed all
        # four rebooted rented owners at their first confirm seam).
        # Tensor state converges via committed byte-identical applies;
        # fork arbitration rides on the owners that never restarted.
        # Set ONLY on mid-gen relaunch wrappers; it must NOT ride into
        # the next generation's resident wrappers.
        if os.environ.get("MESH_PX_CSRDA_CHAIN_REENTRY", "0") == "1":
            self.conn.record("csrda_ref_hash_disagree_reentry_skip")
            return
        # v36b: name the round, cohort, and contributor tags — the gen-2/
        # gen-3 forensics burned hours reconstructing exactly this context
        # from digest greps.
        _boxes = getattr(result, "box_ids", None)
        context = (
            f" round=f{getattr(result, 'fragment_id', '?')}"
            f"b{getattr(result, 'boundary_index', '?')}"
            f" own_seq={own_seq}"
            f" boxes={[int(b) for b in (_boxes if _boxes is not None else [])]}"
            f" seqs={[int(s) for s in (seqs if seqs is not None else [])]}"
            f" all_hashes={[hex(int(h)) for h in result.ref_hashes]}"
        )
        raise self._latch_fatal(
            CsrdaFatalError(
                "csrda_ref_hash_fork: this box's reference hash "
                f"{own_hash:#x} vs committed plurality "
                f"{[hex(w) for w in winners]} over {len(hashes)} "
                f"contributors{context}"
            )
        )

    def note_fence_enter(self) -> None:
        """v29/v30: the presave fence opened — fenced time is not
        staleness. The wall stamp backs the HARD CLAMP in settle_missed:
        while the fence is open, a fragment's staleness can never exceed
        its PRE-fence accrual (v29 latched 620-908s of save-window time
        when an exclusion path under-covered — the clamp covers ALL
        unresolved fragments at fence entry structurally)."""
        self._fence_clock.enter()
        self._fence_entered_wall = time.monotonic()

    def note_fence_exit(self) -> None:
        self._fence_clock.exit()

    def apply_chain(self, fragment_id: int) -> int:
        """V28/v36: the per-fragment APPLY-DIGEST CHAIN — the reference
        verification's input. chain = blake2b(prev_chain || round_key ||
        result_digest), advanced at confirm_applied over the APPLIED
        prefix in boundary order, exactly once per boundary (v36 — the
        decode-seam advance double-chained re-decoded rounds and forked
        healthy boxes). Fleet-deterministic because the applied
        byte-streams are fleet-identical (proven by the v27 digest
        instrument: 55/55 rounds bit-identical at a fork instant while
        the four TENSOR ref-hashes were all distinct — the old input
        sampled the reference tensors through the async shadow-writeback
        pipeline, per-box-varying at fixed applied sequence: a
        FALSE-POSITIVE tripwire). Real byte divergence still forks: one
        differing result diverges the chain forever. Chains reset to 0
        at resume — fleet-common at a shared checkpoint."""
        chains = getattr(self, "_apply_chains", None)
        if chains is None:
            chains = {}
            self._apply_chains = chains
        return int(chains.get(int(fragment_id), 0))

    def apply_chain_prev(self, fragment_id: int) -> int:
        """The chain BEFORE the latest advance — what a replay verifies
        against (contributions to round B carried pre-B chains)."""
        prevs = getattr(self, "_apply_chain_prevs", None)
        if prevs is None:
            return 0
        return int(prevs.get(int(fragment_id), 0))

    def _chain_watermark(self, fragment: int) -> int:
        """Highest boundary folded into the fragment's chain. Bootstraps at
        the settlement cursor's construction value: boundaries at or before
        the resume cut are inside the checkpoint — never decoded, never
        chained (chains restart at 0 each generation, fleet-common)."""
        marks = getattr(self, "_chain_watermarks", None)
        if marks is None:
            marks = dict(getattr(self, "_settled", {}) or {})
            self._chain_watermarks = marks
        return int(marks.get(int(fragment), 0))

    def _stash_chain_link(
        self, fragment: int, boundary: int, blob: bytes
    ) -> None:
        """Record a decoded round's link digest WITHOUT advancing the
        chain (v36). Idempotent: a re-decode of an already-folded boundary
        is suppressed (the gen-cc129b99 killer — the epoch guard rejected
        the stale re-APPLY but the decode-seam chain advance still fired);
        a re-decode of a pending boundary must be byte-identical — the
        store serves one immutable commit per round, so a differing digest
        is a REAL relay anomaly and latches fatal. Caller need not hold
        the lock."""
        import hashlib as _hl

        fragment = int(fragment)
        boundary = int(boundary)
        digest8 = _hl.blake2b(blob, digest_size=8).digest()
        conflict: bytes | None = None
        with self._lock:
            if boundary <= self._chain_watermark(fragment):
                self.metrics["csrda_chain_replay_suppressed"] = (
                    self.metrics.get("csrda_chain_replay_suppressed", 0.0)
                    + 1.0
                )
                return
            pending = getattr(self, "_chain_pending", None)
            if pending is None:
                pending = {}
                self._chain_pending = pending
            slots = pending.setdefault(fragment, {})
            prior = slots.get(boundary)
            if prior is not None and prior != digest8:
                conflict = prior
            else:
                slots[boundary] = digest8
        if conflict is not None:
            # latched OUTSIDE the lock — _latch_fatal re-acquires it.
            raise self._latch_fatal(
                CsrdaFatalError(
                    "csrda_chain_content_conflict: round "
                    f"f{fragment}b{boundary} decoded twice with "
                    f"differing bytes ({conflict.hex()} vs "
                    f"{digest8.hex()}) — commits are immutable, this "
                    "is a relay-side anomaly"
                )
            )

    def _fold_chain_links(self, fragment: int, settled_through: int) -> None:
        """Advance the chain through the applied prefix (v36). MUST be
        called with self._lock held. Folds stashed links in boundary
        order, exactly once each; boundaries with no stashed link inside
        the applied prefix were durably fenced (uniform outcome — no box
        applied or chains them), so the watermark skips them."""
        import hashlib as _hl

        fragment = int(fragment)
        watermark = self._chain_watermark(fragment)
        marks = self._chain_watermarks
        if int(settled_through) <= watermark:
            return
        pending = getattr(self, "_chain_pending", None)
        slots = (pending or {}).get(fragment, {})
        history = getattr(self, "_chain_history", None)
        if history is None:
            history = {}
            self._chain_history = history
        links = history.setdefault(fragment, [])
        prevs = getattr(self, "_apply_chain_prevs", None)
        if prevs is None:
            prevs = {}
            self._apply_chain_prevs = prevs
        for boundary in range(watermark + 1, int(settled_through) + 1):
            digest8 = slots.pop(boundary, None)
            if digest8 is None:
                self.metrics["csrda_chain_gap_skipped"] = (
                    self.metrics.get("csrda_chain_gap_skipped", 0.0) + 1.0
                )
                continue
            prev = self.apply_chain(fragment)
            prevs[fragment] = prev
            digest = _hl.blake2b(digest_size=8)
            digest.update(prev.to_bytes(8, "little"))
            digest.update(f"f{fragment}b{boundary}".encode())
            digest.update(digest8)
            chained = int.from_bytes(digest.digest(), "little")
            self._apply_chains[fragment] = chained
            links.append((f"f{fragment}b{boundary}", digest8.hex(), chained))
        if len(links) > 64:
            del links[: len(links) - 64]
        marks[fragment] = max(watermark, int(settled_through))

    def projected_chain(
        self, fragment_id: int, through_boundary: int
    ) -> int | None:
        """The chain value AS OF `through_boundary` (v36/v36c). Replay
        verification needs this: a replayed round's peers contributed
        carrying their chain at THEIR settled watermark, which can be
        AHEAD of ours (pending stash folds forward) or BEHIND ours
        (audit finding 1: peers stalled by a cancelled round contribute
        at s < our W; clamping to our own watermark here compared
        chain@W against their chain@s and false-forked a healthy,
        REPRODUCED). Historical points reconstruct from the retained
        link history; returns None when the point predates retention —
        the caller must SKIP verification, never compare a wrong-prefix
        chain. Non-mutating."""
        import hashlib as _hl

        fragment = int(fragment_id)
        through = int(through_boundary)
        with self._lock:
            watermark = self._chain_watermark(fragment)
            value = self.apply_chain(fragment)
            if through == watermark:
                return value
            if through < watermark:
                links = (getattr(self, "_chain_history", {}) or {}).get(
                    fragment, []
                )
                best: int | None = None
                oldest: int | None = None
                for key, _digest_hex, chain_after in links:
                    boundary = int(str(key).rsplit("b", 1)[1])
                    if oldest is None or boundary < oldest:
                        oldest = boundary
                    if boundary <= through and chain_after is not None:
                        # links are fold-ordered; the LAST link at or
                        # below `through` is the chain as of `through`
                        # (fenced gaps between them are fleet-uniform
                        # no-ops).
                        best = int(chain_after)
                if best is not None:
                    return best
                if oldest is not None and oldest > through:
                    # History is truncated past the requested point —
                    # reconstruction impossible.
                    self.metrics["csrda_chain_history_miss"] = (
                        self.metrics.get("csrda_chain_history_miss", 0.0)
                        + 1.0
                    )
                    return None
                # No folded links at all: the watermark moved only via
                # fleet-uniform fence gaps, so the chain at `through`
                # equals the current (origin) value.
                return value
            slots = (getattr(self, "_chain_pending", None) or {}).get(
                fragment, {}
            )
            for boundary in range(watermark + 1, through + 1):
                digest8 = slots.get(boundary)
                if digest8 is None:
                    continue
                digest = _hl.blake2b(digest_size=8)
                digest.update(value.to_bytes(8, "little"))
                digest.update(f"f{fragment}b{boundary}".encode())
                digest.update(digest8)
                value = int.from_bytes(digest.digest(), "little")
            return value

    def export_prepared_state(self) -> dict:
        """v32: everything the prepared snapshot needs from this lane —
        chain cursors, bounded link history, and the unresolved set
        (settled cursor -> current per fragment)."""
        with self._lock:
            cursors = dict(getattr(self, "_apply_chains", {}) or {})
            history = {
                f: list(links)
                for f, links in (
                    getattr(self, "_chain_history", {}) or {}
                ).items()
            }
            settled = dict(self._settled)
            watermarks = dict(getattr(self, "_chain_watermarks", {}) or {})
            pending = {
                f: {b: d.hex() for b, d in slots.items()}
                for f, slots in (
                    getattr(self, "_chain_pending", {}) or {}
                ).items()
                if slots
            }
        return {
            "chain_cursors": {"csrda": cursors},
            "chain_links": {"csrda": history},
            "settled": settled,
            "chain_watermarks": {"csrda": watermarks},
            "chain_pending": {"csrda": pending},
        }

    def _decode_result(self, blob, dtype, expectations, *, fragment, boundary):
        if os.environ.get("MESH_PX_CSRDA_APPLY_DIGEST", "0") == "1":
            # v27 GROUND-TRUTH instrument: one grep across boxes names the
            # diverging round and whether RESULT BYTES differ (relay serve
            # path) or match (local apply/decode context) — the single
            # discrimination that halves the fork space.
            import hashlib as _hl

            print(
                "csrda_apply_digest="
                f'{{"key": "f{int(fragment)}b{int(boundary)}", '
                f'"digest": "{_hl.blake2b(blob, digest_size=8).hexdigest()}", '
                f'"bytes": {len(blob)}, "dtype": "{dtype}"}}',
                flush=True,
            )
        try:
            result = wire.decode_result(blob)
        except wire.CsrdaWireError as exc:
            raise self._latch_fatal(
                CsrdaFatalError(f"csrda_malformed_result: {exc}")
            ) from exc
        if int(result.result_dtype) != wire.RESULT_HQ4:
            # Relays defaulted to f32 ("until atlas-f") and ae14's rank-0
            # hop then pulled ~5× the hq4 contribution on the only WAN
            # csrda socket. Local fan-out was already 8→1; the fatness
            # was the result codec. Loud, once.
            if not getattr(self, "_warned_fat_result_dtype", False):
                self._warned_fat_result_dtype = True
                print(
                    "csrda_result_dtype_FAT "
                    f"code={int(result.result_dtype)} bytes={len(blob)} "
                    "expected=hq4 — set MESH_BACKBONE_CSRDA_RESULT_DTYPE=hq4 "
                    "on run_backbone (WSC §12)",
                    flush=True,
                )
            self._record("csrda_result_not_hq4")
        if (int(result.fragment_id), int(result.boundary_index)) != (
            int(fragment), int(boundary)
        ):
            raise self._latch_fatal(
                CsrdaFatalError(
                    "csrda result addresses "
                    f"f{result.fragment_id}b{result.boundary_index}, "
                    f"expected f{fragment}b{boundary}"
                )
            )
        for field, attr in (
            ("semantic_hash", result.semantic_hash),
            ("geometry_hash", result.geometry_hash),
            ("topology_digest", result.topology_digest),
        ):
            if int(attr) != int(expectations[field]):
                raise self._latch_fatal(
                    CsrdaFatalError(
                        f"csrda_{field}_mismatch on committed result "
                        f"(ours {int(expectations[field]):#x}, "
                        f"committed {int(attr):#x})"
                    )
                )
        # v36: decode only STASHES the link — the chain advances at
        # confirm_applied, in lockstep with the applied prefix the epoch
        # guard defines. Chaining here (v28) forked healthy boxes whenever
        # a round was decoded twice: the stale re-APPLY was rejected but
        # the chain double-advanced (gen cc129b99, f0b2 at step 227).
        self._stash_chain_link(fragment, boundary, blob)
        return result


def transition_to_owner_role(
    old_merge,
    *,
    connection,
    owner_rank: int,
    build_owner_client,
):
    """B5 step 9: flip the promoted candidate from opportunistic weight-0
    consumer to full owner-contributor, in-process, at a round boundary.

    The passive client is torn down (its prefetch hose stops; the shared
    BackboneConnection stays up), the passive-role envs are cleared so
    the rebuilt client latches owner semantics (they are read once in
    __init__), the connection re-registers with weight 1 — Register
    UPSERTS the member row, so the relay's expected sets gain this box
    and the membership epoch advances — and ``build_owner_client()``
    (the trainer's existing construction closure, with rank=owner_rank
    and resume_step at the activation boundary) produces the owner
    client. MESH_PX_CSRDA_JOINER stays set: the promoted owner enters
    mid-stream with a fresh apply-digest chain root, and the joiner
    branch in _verify_ref_hash is what keeps that from latching a false
    fork while the owners' mutual verification still guards real drift.

    Caller contract: invoke ONLY after the promotion machine reached
    ACTIVE, between rounds, with no fetch in flight on ``old_merge``.
    The trainer process never restarts.
    """
    if old_merge is not None and not getattr(
        old_merge, "_passive_terminality", False
    ):
        raise CsrdaFatalError(
            "role transition requires the OLD client to be passive "
            "(fetch-only/opportunistic); this box already arbitrates"
        )
    if old_merge is not None:
        old_merge.close()
    os.environ["MESH_PX_CSRDA_OPPORTUNISTIC"] = "0"
    os.environ["MESH_PX_CSRDA_FETCH_ONLY"] = "0"
    os.environ["MESH_OWNER_PROMOTE"] = "1"
    connection.weight = 1.0
    connection.register()
    new_merge = build_owner_client()
    if getattr(new_merge, "_passive_terminality", True):
        raise CsrdaFatalError(
            "rebuilt csrda client is still passive — the role envs did "
            "not reach its __init__"
        )
    if int(new_merge._rank) != int(owner_rank):
        raise CsrdaFatalError(
            f"rebuilt csrda client rank {new_merge._rank} != adopted "
            f"owner rank {owner_rank}"
        )
    return new_merge
