"""Relay-side promotion surface client (B5 steps 1, 7, 8).

The promotion executor's hooks need production backing for:
  - fence verification: a PENDING record standing at the relays IS the
    step-1 fence (relays reject the outgoing holder's state for the
    remapped slots while it stands — server._pending_fenced_composers);
    this client verifies the pending is visible on every relay it can
    reach and reports the ack set.
  - escrow_keyframes: non-TTL pinned keyframes at >= quorum relays with
    identity-bound receipts (EscrowKeyframe RPC; write-once per key).
  - persist_head / read heads: durable term-monotonic per-key promotion
    heads at the assignment authority (PutPromotionHeads RPC, forwarded
    like assignment proposals).

Every method takes explicit stubs so drills can point it at loopback
relays; production hands it the BackboneConnection stubs for the pinned
relay set (INV-2: trainers dial relays only).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from mesh.runtime.backbone import backbone_pb2 as pb


@dataclass(frozen=True)
class RelayEscrowReceipt:
    relay: str
    cid: str
    serving_uuid: str


class PromotionRelayError(RuntimeError):
    pass


class PromotionRelaySurface:
    def __init__(self, run_id: str, stubs: dict):
        """stubs: {relay_endpoint: BackboneStub} — the pinned relay set."""
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        if not stubs:
            raise PromotionRelayError("promotion surface needs >=1 relay")
        self.run_id = str(run_id)
        self.stubs = dict(stubs)

    # -- step 1: fence visibility ------------------------------------------
    def verify_pending_fence(self, expected_digest: str) -> dict:
        """Confirm the PENDING record is being served (and therefore the
        outgoing holder is fenced) by each reachable relay. Returns
        {relay: True/False/'error:...'} — the caller decides its quorum.
        Non-authority relays mirror on GetAssignment, so this probe also
        SPREADS the fence to every relay it touches."""
        out: dict = {}
        for relay, stub in self.stubs.items():
            try:
                state = stub.GetAssignment(
                    pb.AssignmentQuery(run_id=self.run_id), timeout=10.0
                )
                if not state.pending_json:
                    out[relay] = False
                    continue
                from mesh.runtime.owner_assignment import (
                    OwnerAssignment,
                    assignment_digest,
                )

                pen = OwnerAssignment.from_json_dict(
                    json.loads(state.pending_json)
                )
                out[relay] = assignment_digest(pen) == str(expected_digest)
            except Exception as exc:  # noqa: BLE001
                out[relay] = f"error:{exc!r}"[:160]
        return out

    # -- step 7: escrow ----------------------------------------------------
    def escrow(
        self,
        key: str,
        payload: bytes,
        binding: dict,
        *,
        quorum: int = 2,
    ) -> list[RelayEscrowReceipt]:
        """Pin one keyframe at >= quorum relays; write-once per (run, key)
        on each relay (byte-identical retries are idempotent). Raises if
        the quorum cannot be met — escrow is a hard gate before CAS."""
        binding_json = json.dumps(binding, sort_keys=True)
        receipts: list[RelayEscrowReceipt] = []
        errors: dict = {}
        for relay, stub in self.stubs.items():
            try:
                r = stub.EscrowKeyframe(
                    pb.EscrowRequest(
                        run_id=self.run_id,
                        key=str(key),
                        payload=bytes(payload),
                        binding_json=binding_json,
                    ),
                    timeout=60.0,
                )
                if r.accepted:
                    receipts.append(
                        RelayEscrowReceipt(
                            relay=relay, cid=r.cid,
                            serving_uuid=r.serving_uuid,
                        )
                    )
                else:
                    errors[relay] = r.error
            except Exception as exc:  # noqa: BLE001
                errors[relay] = repr(exc)[:160]
            if len(receipts) >= max(1, int(quorum)) and len(receipts) >= 2:
                break
        if len(receipts) < max(1, int(quorum)):
            raise PromotionRelayError(
                f"escrow quorum {quorum} not met for {key}: "
                f"{len(receipts)} receipts, errors={errors}"
            )
        cids = {r.cid for r in receipts}
        if len(cids) != 1:
            raise PromotionRelayError(
                f"escrow cid disagreement for {key}: {sorted(cids)}"
            )
        return receipts

    def release_escrow_bound(self, key: str, digest: str) -> int:
        """Release escrow row ``key`` on every relay ONLY where its binding names
        assignment ``digest`` (2026-09-23 review P0: a same-term contender's abort
        never deletes the winner's pins). An old relay sees an unknown key and
        releases nothing -- the pin is collected with the digest's burn."""
        if not key or not digest:
            raise PromotionRelayError("a bound escrow release needs a key and a digest")
        from mesh.runtime.backbone.store import ESCROW_RELEASE_DIGEST_SEP

        return self.release_escrow(f"{key}{ESCROW_RELEASE_DIGEST_SEP}{digest}")

    def release_escrow(self, key: str = "") -> int:
        released = 0
        for stub in self.stubs.values():
            try:
                ack = stub.ReleaseEscrow(
                    pb.EscrowRelease(run_id=self.run_id, key=str(key)),
                    timeout=30.0,
                )
                released += int(ack.released)
            except Exception:  # noqa: BLE001
                continue
        return released

    # -- step 8: durable heads --------------------------------------------
    def put_heads(self, items: dict) -> dict:
        """items: {key: record_json}. Returns the STANDING {key:
        record_json} the authority holds after the write (term-monotonic:
        a regression keeps and returns the standing head — callers MUST
        compare and treat a mismatch as a lost race)."""
        stub = next(iter(self.stubs.values()))
        state = stub.PutPromotionHeads(
            pb.PromotionHeadPut(
                run_id=self.run_id,
                items=[
                    pb.PromotionHeadItem(key=k, record_json=v)
                    for k, v in sorted(items.items())
                ],
            ),
            timeout=30.0,
        )
        return {it.key: it.record_json for it in state.items}

    def get_heads(self, keys: list[str] | None = None) -> dict:
        """Union of the promotion heads served by EVERY configured relay.

        A non-authority relay serves its LOCAL rows and consults the
        assignment authority only when it holds none (server
        ``GetPromotionHeads``); a partial local view therefore hides heads
        that were written through another relay (the qualification soak's
        F14: the named adopter read zero heads while the survivors saw the
        intent). Reading every relay and keeping, per key, the record with
        the highest ``writer_term`` (ties: the later relay in the map) makes
        the result independent of which relay a box dials. A relay that
        fails is skipped; the read fails only when every relay fails.
        """
        merged: dict = {}
        terms: dict = {}
        errors: list = []
        for name, stub in self.stubs.items():
            try:
                state = stub.GetPromotionHeads(
                    pb.PromotionHeadQuery(
                        run_id=self.run_id, keys=list(keys or [])
                    ),
                    timeout=30.0,
                )
            except Exception as exc:  # noqa: BLE001 - one relay down is not a read failure
                errors.append((name, repr(exc)[:120]))
                continue
            for it in state.items:
                term = -1
                try:
                    rec = json.loads(it.record_json)
                    if isinstance(rec, dict):
                        term = int(rec.get("writer_term", -1) or -1)
                except (ValueError, TypeError):
                    term = -1
                if it.key not in merged or term >= terms.get(it.key, -1):
                    merged[it.key] = it.record_json
                    terms[it.key] = term
        # Read completeness for the caller (mesh/runtime/promotion_trigger._fetch_snapshot):
        # a union that skipped a failing relay is NOT an authoritative view -- the authority's
        # heads may be the ones missing (a standing intent must never be judged absent from a
        # partial mirror read; Review round 5 #1).
        self.last_read_errors = list(errors)
        if errors and len(errors) == len(self.stubs):
            raise RuntimeError(
                "promotion heads unreadable on every relay: " + "; ".join(f"{n}: {e}" for n, e in errors)
            )
        return merged


# -- single-block adoption orchestration (relaunch flow) --------------------
#
# The live in-process transaction (promotion_executor.run_promotion) drives
# fence -> snapshot -> stage -> escrow -> CAS -> activate on a RUNNING
# candidate. The ops relaunch flow (ops/20260827/adopt_slot.sh) instead
# kills the adopter's learner, CASes the assignment at the relays, and
# reboots the box as MESH_OWNER_PROMOTE=1 from a v2 join pack. These
# helpers are the missing relay-side piece for that flow: a stub-level
# read/propose/activate any ops box can call (python -m
# mesh.runtime.promotion_relay), with the candidate built by the SAME
# validated promote_block constructor the executor uses.


def read_assignment_state(
    stub, run_id: str, *, timeout_s: float = 15.0
) -> tuple:
    """(active, pending) OwnerAssignment records at the authority
    (None where unset). Any relay answers; non-authority relays
    pull-through and mirror."""
    from mesh.runtime.owner_assignment import OwnerAssignment

    state = stub.GetAssignment(
        pb.AssignmentQuery(run_id=str(run_id)), timeout=float(timeout_s)
    )
    active = pending = None
    if state.active_json:
        active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
    if state.pending_json:
        pending = OwnerAssignment.from_json_dict(
            json.loads(state.pending_json)
        )
    return active, pending


def live_active_assignment(conn, *, timeout_s: float = 10.0):
    """The CURRENT ACTIVE record over a BackboneConnection (duck-typed
    ``.stub`` + ``.run_id``), or None when unset/unreachable/unparseable.

    Owner failover (2026-09-07): the px fleet-checkpoint coordinator polls
    this while a save-wave barrier waits, so a wave that started before a
    retirement abstains promptly (px/fleet_checkpoint ``live_assignment``)
    instead of timing out into the Finding-#15 failure flag. "Unknown"
    (None) means "unchanged": the wave keeps waiting exactly as before.
    """
    try:
        active, _pending = read_assignment_state(
            conn.stub, conn.run_id, timeout_s=float(timeout_s)
        )
    except Exception:  # noqa: BLE001 - unknown is unchanged
        return None
    return active


def _read_prior_for_proposal(
    stub,
    run_id: str,
    *,
    retry_pending: bool,
    generation: str,
    owner_modulus: int,
    node_span: int,
    timeout_s: float,
):
    """(prior, pending_before_digest) for a new proposal — shared by the
    adoption and retirement flows."""
    from mesh.runtime.owner_assignment import (
        assignment_digest,
        identity_assignment,
    )

    active, pending = read_assignment_state(
        stub, run_id, timeout_s=timeout_s
    )
    if pending is not None and not retry_pending:
        raise PromotionRelayError(
            "a PENDING assignment already stands "
            f"({assignment_digest(pending)}); one promotion at a time -- "
            "pass retry_pending=True only for the higher-term retry of "
            "that same failed attempt"
        )
    prior = pending if (pending is not None and retry_pending) else active
    if prior is None:
        if not generation or int(owner_modulus) < 1 or int(node_span) < 1:
            raise PromotionRelayError(
                "no ACTIVE assignment at the authority: a genesis "
                "proposal needs --generation, --owner-modulus and "
                "--node-span to chain onto the identity record"
            )
        prior = identity_assignment(
            run_id=str(run_id),
            generation=str(generation),
            owner_modulus=int(owner_modulus),
            node_span=int(node_span),
        )
    return prior, (
        "" if pending is None else assignment_digest(pending)
    )


def _propose_candidate(
    stub, run_id: str, candidate, *, timeout_s: float
) -> dict:
    from mesh.runtime.owner_assignment import assignment_digest

    decision = stub.ProposeAssignment(
        pb.AssignmentPropose(
            run_id=str(run_id),
            candidate_json=json.dumps(candidate.to_json_dict()),
            prev_digest=candidate.prev_digest,
        ),
        timeout=float(timeout_s),
    )
    return {
        "won": bool(decision.won),
        "candidate_digest": assignment_digest(candidate),
        "candidate_json": json.dumps(candidate.to_json_dict()),
        "standing_json": str(decision.standing_json or ""),
        "prior_digest": candidate.prev_digest,
        "revision": int(candidate.revision),
    }


def propose_block_retirement(
    stub,
    run_id: str,
    *,
    checkpoint_slot: int,
    activation_step: int,
    term_floor: int = 0,
    generation: str = "",
    owner_modulus: int = 0,
    node_span: int = 0,
    retry_pending: bool = False,
    timeout_s: float = 15.0,
) -> dict:
    """CAS a dead owner's block RETIRED (ceremony step 1, B11).

    The retire revision is what lets the survivor commit finalize with 9
    slots (px/fleet_checkpoint derives the barrier's expected set from
    the ACTIVE record) while advancing the dead block's writer terms so a
    resurrected owner is fenced.  Adoption follows in a LATER revision
    (``propose_block_adoption``); the two never share one CAS.  Requires
    positive death evidence procedurally (adopt_slot.sh step 0) — the
    relay cannot see the box, only the operator can.
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    from mesh.runtime.owner_assignment import retire_block

    prior, pending_before = _read_prior_for_proposal(
        stub,
        run_id,
        retry_pending=retry_pending,
        generation=generation,
        owner_modulus=owner_modulus,
        node_span=node_span,
        timeout_s=timeout_s,
    )
    candidate = retire_block(
        prior,
        checkpoint_slot=int(checkpoint_slot),
        activation_step=int(activation_step),
        term_floor=int(term_floor),
    )
    out = _propose_candidate(
        stub, run_id, candidate, timeout_s=timeout_s
    )
    out["pending_before"] = pending_before
    out["retired_slots"] = sorted(candidate.retired_slot_set)
    return out


def propose_block_adoption(
    stub,
    run_id: str,
    *,
    checkpoint_slot: int,
    new_physical_node: int,
    activation_step: int,
    term_floor: int = 0,
    generation: str = "",
    owner_modulus: int = 0,
    node_span: int = 0,
    retry_pending: bool = False,
    timeout_s: float = 15.0,
    node_layout: dict | None = None,
    evidence: dict | None = None,
) -> dict:
    """CAS one dead owner block onto an adopter node (PENDING on win).

    Reads the authority's ACTIVE head and chains a ``promote_block``
    candidate onto it (full transition validation happens both here, in
    the constructor, and server-side). With no active record yet, the
    caller must supply the fleet shape (``generation``, ``owner_modulus``,
    ``node_span``) so the candidate chains onto the implicit identity
    genesis, which the server validates as revision 1.

    ``retry_pending``: the higher-term retry of a FAILED standing
    proposal.  A standing PENDING normally refuses a new proposal (one
    promotion at a time); with this flag the candidate chains onto the
    PENDING itself -- the server accepts exactly this shape and only for
    the same block the pending moved -- with ``term_floor`` above the
    burned terms so the failed candidate is fenced like the dead owner.

    ``node_layout``: physical node -> first composer id from the launch
    roster (B14). None reads ``MESH_OWNER_NODE_COMPOSER_MAP``; without
    either, the adopter's block falls back to ``node_id * span`` (loud
    warning) -- WRONG on roster-position-tiled fleets like prod80_plus2,
    where node 18's composers are 152-159, not 144-151.

    The standing PENDING record at the relays IS the step-1 fence for the
    outgoing holder (server._pending_fenced_composers); trainers skip the
    next save wave while it stands (presave ``pending`` snapshot), and
    ``activate_adoption`` flips it ACTIVE once the adopter is admitted.
    Returns won/candidate_digest/candidate_json/standing_json/revision.

    ``evidence`` (B12): the adoption-evidence record for this block —
    built by ``mesh.runtime.promotion.build_adoption_evidence`` from the
    candidate's bank tuples + relay catalog + >=2 prior-holder
    attestations, carrying the version/scale floors.  It is verified
    client-side against THIS candidate, persisted as a durable promotion
    head (``adoption_evidence_key``) at the authority BEFORE the CAS, and
    re-verified server-side; the authority refuses evidence-less
    adoptions unless MESH_ASSIGNMENT_ADOPTION_EVIDENCE=0.  The
    ``candidate_digest``/``prev_digest``/``writer_term`` fields are
    filled in from the candidate here, so callers may leave them blank.
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    from mesh.runtime.owner_assignment import (
        assignment_digest,
        promote_block,
    )

    if node_layout is None:
        from mesh.runtime.active_assignment import (
            node_composer_layout_from_env,
        )

        node_layout = node_composer_layout_from_env()
    prior, pending_before = _read_prior_for_proposal(
        stub,
        run_id,
        retry_pending=retry_pending,
        generation=generation,
        owner_modulus=owner_modulus,
        node_span=node_span,
        timeout_s=timeout_s,
    )
    candidate = promote_block(
        prior,
        checkpoint_slot=int(checkpoint_slot),
        new_physical_node=int(new_physical_node),
        activation_step=int(activation_step),
        term_floor=int(term_floor),
        node_layout=node_layout,
    )
    if evidence is not None:
        from mesh.runtime.promotion import (
            adoption_evidence_key,
            verify_adoption_evidence,
        )

        evidence = dict(evidence)
        # Bind to THIS candidate (digest/term change on every retry).
        evidence["candidate_digest"] = assignment_digest(candidate)
        evidence["prev_digest"] = str(candidate.prev_digest)
        evidence["checkpoint_slot"] = int(checkpoint_slot)
        evidence["writer_term"] = max(
            int(candidate.term_of(s))
            for s in candidate.block_slots(int(checkpoint_slot))
        )
        evidence.setdefault("run_id", str(candidate.run_id))
        evidence.setdefault("generation", str(candidate.generation))
        # Fail fast client-side with the exact server refusal.
        verify_adoption_evidence(
            evidence, prior=prior, candidate=candidate
        )
        key = adoption_evidence_key(int(checkpoint_slot))
        record_json = json.dumps(evidence, sort_keys=True)
        state = stub.PutPromotionHeads(
            pb.PromotionHeadPut(
                run_id=str(run_id),
                items=[
                    pb.PromotionHeadItem(key=key, record_json=record_json)
                ],
            ),
            timeout=float(timeout_s),
        )
        standing = {it.key: it.record_json for it in state.items}.get(
            key, ""
        )
        if standing != record_json:
            raise PromotionRelayError(
                "adoption evidence head lost the term-monotonic write "
                "(a newer adoption's evidence stands); re-read state "
                "before retrying"
            )
    out = _propose_candidate(
        stub, run_id, candidate, timeout_s=timeout_s
    )
    out["pending_before"] = pending_before
    return out


def mirror_assignment_state(
    stub, run_id: str, *, timeout_s: float = 15.0
) -> dict:
    """Refresh ONE relay's assignment mirror (B13a; G3/C3 authoritative).

    The initial read is itself the authoritative refresh: a non-authority
    relay's ``GetAssignment`` now pulls the authority's CURRENT state and
    REPLACES a stale local ACTIVE/PENDING when the authority's revision
    is higher (monotonic install, server-side) — this verb never replays
    the relay's own stale replica any more.  The idempotent write replay
    on top (a standing PENDING is re-proposed — idempotent win at the
    authority; a resolved ACTIVE is re-activated — exempt from the
    at_step finality fence) then exercises the forwarding path, which
    re-mirrors the post-write authority state onto this relay.  The
    ceremony loops this over every relay after each CAS/activation so no
    relay keeps serving a stale ACTIVE/PENDING; the returned digests are
    re-read AFTER the replay so callers verify the post state, not the
    pre state."""
    from mesh.runtime.owner_assignment import assignment_digest

    active, pending = read_assignment_state(
        stub, run_id, timeout_s=timeout_s
    )
    out = {
        "replayed": "",
    }
    if pending is not None:
        decision = stub.ProposeAssignment(
            pb.AssignmentPropose(
                run_id=str(run_id),
                candidate_json=json.dumps(pending.to_json_dict()),
                prev_digest=str(pending.prev_digest),
            ),
            timeout=float(timeout_s),
        )
        if not decision.won:
            raise PromotionRelayError(
                "mirror replay of the standing PENDING lost the CAS -- "
                "the authority moved underneath; re-read state"
            )
        out["replayed"] = "pending"
    elif active is not None:
        stub.ActivateAssignment(
            pb.AssignmentActivate(
                run_id=str(run_id),
                digest=assignment_digest(active),
                at_step=int(active.activation_step),
            ),
            timeout=float(timeout_s),
        )
        out["replayed"] = "active"
    # Post-replay truth: what THIS relay now serves (the ceremony's
    # verify_active_everywhere compares these digests).
    active, pending = read_assignment_state(
        stub, run_id, timeout_s=timeout_s
    )
    out["active_digest"] = (
        "" if active is None else assignment_digest(active)
    )
    out["active_revision"] = -1 if active is None else int(active.revision)
    out["pending_digest"] = (
        "" if pending is None else assignment_digest(pending)
    )
    return out


WITHDRAW_SCHEMA = "assignment_withdraw:1"
RETRY_DIRECTIVE_SCHEMA = "promotion_retry:1"


def withdraw_document(
    *, digest: str, directive: dict, reason: str = "burned_pending_standing",
    requested_by: str = "coordinator",
) -> dict:
    """The withdrawal request carried in ``AssignmentPropose.candidate_json``.

    The proto is frozen (no new RPC): a withdrawal is a proposal whose
    candidate is this document instead of an OwnerAssignment record, with
    ``prev_digest`` = the PENDING it withdraws. Old relays parse it as an
    invalid record (INVALID_ARGUMENT ``assignment_invalid``) and change
    nothing; old clients never send it. ``directive`` is the adopter's
    ``promotion_retry:1`` head (the proof the PENDING was abandoned: the
    server checks it against the standing head at the authority and against
    the burned record's block / adopter / term)."""
    if str(directive.get("schema", "")) != RETRY_DIRECTIVE_SCHEMA:
        raise ValueError(f"withdrawal directive schema {directive.get('schema')!r} is not {RETRY_DIRECTIVE_SCHEMA}")
    if str(directive.get("against_digest", "")) != str(digest):
        raise ValueError("withdrawal directive names another digest than the PENDING to withdraw")
    return {
        "schema": WITHDRAW_SCHEMA,
        "digest": str(digest),
        "directive": {
            "schema": RETRY_DIRECTIVE_SCHEMA,
            "against_digest": str(directive["against_digest"]),
            "checkpoint_slot": int(directive["checkpoint_slot"]),
            "term_floor": int(directive.get("term_floor", 0) or 0),
            "node": int(directive["node"]),
            "step": int(directive.get("step", 0) or 0),
        },
        "reason": str(reason)[:120],
        "requested_by": str(requested_by)[:60],
    }


def withdraw_pending_assignment(
    stub, run_id: str, *, digest: str, directive: dict, reason: str = "burned_pending_standing",
    requested_by: str = "coordinator", timeout_s: float = 15.0,
) -> dict:
    """WITHDRAW a burned PENDING at the assignment authority (forwarded like a
    proposal). Idempotent: a digest already withdrawn/burned answers
    ``withdrawn=True`` with no pending standing. Refusals (another PENDING
    stands, the directive does not match the standing retry head or the
    burned record, a term floor not above the block's term) surface as
    FAILED_PRECONDITION with a ``withdraw_*`` detail; a relay without the
    verb raises PromotionRelayError (``assignment_invalid``)."""
    from mesh.runtime.owner_assignment import OwnerAssignment, assignment_digest

    document = withdraw_document(digest=digest, directive=directive, reason=reason, requested_by=requested_by)
    try:
        decision = stub.ProposeAssignment(
            pb.AssignmentPropose(
                run_id=str(run_id),
                candidate_json=json.dumps(document, sort_keys=True),
                prev_digest=str(digest),
            ),
            timeout=float(timeout_s),
        )
    except Exception as exc:  # noqa: BLE001 - name the unsupported-verb case
        detail = ""
        details = getattr(exc, "details", None)
        if callable(details):
            try:
                detail = str(details() or "")
            except Exception:  # noqa: BLE001
                detail = ""
        if "assignment_invalid" in detail:
            raise PromotionRelayError(
                "this relay does not support assignment withdrawal "
                f"({WITHDRAW_SCHEMA}); redeploy the relay: {detail[:160]}"
            ) from exc
        raise
    standing = str(decision.standing_json or "")
    standing_digest = ""
    standing_pending = False
    if standing:
        try:
            rec = OwnerAssignment.from_json_dict(json.loads(standing))
            standing_digest = assignment_digest(rec)
            standing_pending = not bool(decision.won)
        except Exception:  # noqa: BLE001 - informational only
            standing_digest = ""
    return {
        "withdrawn": bool(decision.won),
        "digest": str(digest),
        "standing_json": standing,
        "standing_digest": standing_digest,
        "standing_is_pending": standing_pending,
    }


RESOLVE_SCHEMA = "assignment_resolve:1"
STATUS_SCHEMA = "assignment_status:1"
ADOPTER_FENCE_SCHEMA = "adopter_fence:1"
# statuses of store.resolve_assignment (the authority's digest-specific answer)
STATUS_PENDING = "pending"
STATUS_ACTIVE = "active"
STATUS_SUPERSEDED_ACTIVE = "superseded_active"
STATUS_BURNED = "burned"
STATUS_ABSENT = "absent"
STATUS_UNSUPPORTED = "unsupported"   # client-side: the relay/authority predates the verb


class ResolveUnavailable(PromotionRelayError):
    """The authority could not answer (unreachable, a relay without the verb):
    the caller's attempt stays UNRESOLVED -- never read as an answer."""


def resolve_document(*, digest: str, burn_if_absent: bool = False, abandon: dict | None = None,
                     requested_by: str = "") -> dict:
    doc = {"schema": RESOLVE_SCHEMA, "digest": str(digest), "burn_if_absent": bool(burn_if_absent),
           "requested_by": str(requested_by)[:60]}
    if abandon is not None:
        doc["abandon"] = dict(abandon)
    return doc


def resolve_assignment(
    stub, run_id: str, *, digest: str, burn_if_absent: bool = False, abandon: dict | None = None,
    requested_by: str = "", timeout_s: float = 15.0,
) -> dict:
    """The AUTHORITATIVE outcome of assignment ``digest`` (server
    ``assignment_resolve:1``; forwarded by mirrors, answered only by the
    authority). Returns the ``assignment_status:1`` record: ``status`` in
    pending | active | superseded_active | burned | absent, ``abandoned`` when
    this call withdrew the PENDING (``abandon`` = a ``promotion_retry:1`` or
    ``adopter_fence:1`` directive), ``tombstoned`` when ``burn_if_absent`` made
    an absent digest final. Raises ResolveUnavailable when no answer exists
    (authority unreachable, a relay predating the verb); a FAILED_PRECONDITION
    refusal of the abandonment proof propagates as the grpc error."""
    document = resolve_document(digest=digest, burn_if_absent=burn_if_absent, abandon=abandon,
                                requested_by=requested_by)
    try:
        decision = stub.ProposeAssignment(
            pb.AssignmentPropose(
                run_id=str(run_id),
                candidate_json=json.dumps(document, sort_keys=True),
                prev_digest=str(digest),
            ),
            timeout=float(timeout_s),
        )
    except Exception as exc:  # noqa: BLE001 - classify: unsupported / unavailable / refusal
        detail = ""
        code = None
        details = getattr(exc, "details", None)
        if callable(details):
            try:
                detail = str(details() or "")
            except Exception:  # noqa: BLE001
                detail = ""
        codes = getattr(exc, "code", None)
        if callable(codes):
            try:
                code = codes()
            except Exception:  # noqa: BLE001
                code = None
        name = str(getattr(code, "name", code) or "")
        if "assignment_invalid" in detail or "assignment_prev_digest_mismatch" in detail:
            raise ResolveUnavailable(
                f"this relay does not support {RESOLVE_SCHEMA} (redeploy relays + authority): {detail[:160]}"
            ) from exc
        if name == "FAILED_PRECONDITION" and "resolve_abandon_invalid" in detail:
            raise
        raise ResolveUnavailable(f"assignment authority did not answer: {name or type(exc).__name__}: {detail[:160]}") from exc
    try:
        record = json.loads(decision.standing_json or "{}")
    except ValueError:
        record = {}
    if not isinstance(record, dict) or str(record.get("schema", "")) != STATUS_SCHEMA or str(record.get("digest", "")) != str(digest):
        raise ResolveUnavailable(f"malformed {STATUS_SCHEMA} answer for {str(digest)[:16]}")
    return record


def activate_adoption(
    stub, run_id: str, *, digest: str, at_step: int, timeout_s: float = 15.0
) -> dict:
    """Flip the PENDING adoption ACTIVE at/after its activation step.

    The server refuses early activation (activation_step is the
    model-safe boundary the proposal committed to) and unknown/superseded
    digests. Returns the authority's post-flip state."""
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    state = stub.ActivateAssignment(
        pb.AssignmentActivate(
            run_id=str(run_id), digest=str(digest), at_step=int(at_step)
        ),
        timeout=float(timeout_s),
    )
    return {
        "active_json": str(state.active_json or ""),
        "pending_json": str(state.pending_json or ""),
    }


def _cli(argv=None) -> int:
    """Ops entry point: read/propose/activate over one relay endpoint.

    Used by ops/20260827/adopt_slot.sh; every subcommand prints one JSON
    object on stdout. Writes forward to the single durable authority
    server-side, so any reachable relay works.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="python -m mesh.runtime.promotion_relay")
    parser.add_argument("--relay", required=True, help="host:port of any relay")
    parser.add_argument("--run-id", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("get", help="print active/pending assignment state")
    prop = sub.add_parser("propose", help="CAS a single-block adoption PENDING")
    prop.add_argument("--slot", type=int, required=True, help="dead owner's checkpoint slot")
    prop.add_argument("--node", type=int, required=True, help="adopter physical node id")
    prop.add_argument("--activation-step", type=int, required=True)
    prop.add_argument("--term-floor", type=int, default=0)
    prop.add_argument(
        "--retry-pending",
        action="store_true",
        help="higher-term retry chained onto the standing PENDING",
    )
    prop.add_argument("--generation", default="", help="genesis proposals only")
    prop.add_argument("--owner-modulus", type=int, default=0, help="genesis proposals only")
    prop.add_argument("--node-span", type=int, default=0, help="genesis proposals only")
    prop.add_argument(
        "--node-composer-map",
        default="",
        help=(
            "JSON object {node_id: first_composer_id} from the launch "
            "roster (B14: wrappers tile composer blocks by roster "
            "POSITION; prod80_plus2 node 18 -> 152). Empty falls back to "
            "MESH_OWNER_NODE_COMPOSER_MAP, then node_id*span (warned)."
        ),
    )
    prop.add_argument(
        "--evidence-json",
        default="",
        help=(
            "path to the adoption-evidence JSON (B12: candidate bank + "
            "catalog + >=2 prior-holder attestation tuples and the "
            "version/scale floors, mesh.runtime.promotion adoption-"
            "evidence schema). Candidate binding fields are filled in "
            "here. REQUIRED by the authority unless "
            "MESH_ASSIGNMENT_ADOPTION_EVIDENCE=0."
        ),
    )
    retire = sub.add_parser(
        "propose-retire",
        help=(
            "CAS a dead owner's block RETIRED (ceremony step 1: the "
            "9-slot survivor commit runs under this revision)"
        ),
    )
    retire.add_argument("--slot", type=int, required=True, help="dead owner's checkpoint slot")
    retire.add_argument("--activation-step", type=int, required=True)
    retire.add_argument("--term-floor", type=int, default=0)
    retire.add_argument(
        "--retry-pending",
        action="store_true",
        help="higher-term retry chained onto the standing PENDING",
    )
    retire.add_argument("--generation", default="", help="genesis proposals only")
    retire.add_argument("--owner-modulus", type=int, default=0, help="genesis proposals only")
    retire.add_argument("--node-span", type=int, default=0, help="genesis proposals only")
    act = sub.add_parser("activate", help="flip the PENDING adoption ACTIVE")
    act.add_argument("--digest", required=True)
    act.add_argument("--at-step", type=int, required=True)
    wd = sub.add_parser(
        "withdraw",
        help=(
            "WITHDRAW a burned PENDING (its adopter published promotion_retry:slot=S "
            "and no replacement adopter exists): the relay's single PENDING slot "
            "frees, other slots' fences proceed"
        ),
    )
    wd.add_argument("--digest", required=True, help="the standing (burned) PENDING digest")
    wd.add_argument("--directive-json", required=True,
                    help="path to the adopter's promotion_retry:1 record (as served by GetPromotionHeads)")
    wd.add_argument("--reason", default="operator withdraw")
    sub.add_parser(
        "mirror",
        help=(
            "refresh THIS relay's assignment mirror by replaying the "
            "standing state through it (idempotent; B13a fence spread)"
        ),
    )
    args = parser.parse_args(argv)

    import grpc

    from mesh.runtime.backbone import backbone_pb2_grpc as pbg
    from mesh.runtime.owner_assignment import assignment_digest

    from mesh.runtime.backbone.tls import make_grpc_channel as _make_grpc_channel
    channel = _make_grpc_channel(args.relay)
    try:
        stub = pbg.BackboneStub(channel)
        if args.command == "get":
            active, pending = read_assignment_state(stub, args.run_id)
            out = {
                "active_digest": "" if active is None else assignment_digest(active),
                "active_revision": -1 if active is None else int(active.revision),
                "active_json": "" if active is None else json.dumps(active.to_json_dict()),
                "pending_digest": "" if pending is None else assignment_digest(pending),
                "pending_json": "" if pending is None else json.dumps(pending.to_json_dict()),
            }
        elif args.command == "propose":
            layout = None
            if args.node_composer_map:
                layout = {
                    int(k): int(v)
                    for k, v in json.loads(args.node_composer_map).items()
                }
            evidence = None
            if args.evidence_json:
                with open(args.evidence_json) as fh:
                    evidence = json.load(fh)
            out = propose_block_adoption(
                stub,
                args.run_id,
                checkpoint_slot=args.slot,
                new_physical_node=args.node,
                activation_step=args.activation_step,
                term_floor=args.term_floor,
                generation=args.generation,
                owner_modulus=args.owner_modulus,
                node_span=args.node_span,
                retry_pending=bool(args.retry_pending),
                node_layout=layout,
                evidence=evidence,
            )
        elif args.command == "mirror":
            out = mirror_assignment_state(stub, args.run_id)
        elif args.command == "withdraw":
            with open(args.directive_json) as fh:
                directive = json.load(fh)
            out = withdraw_pending_assignment(
                stub, args.run_id, digest=args.digest, directive=directive,
                reason=args.reason, requested_by="operator",
            )
        elif args.command == "propose-retire":
            out = propose_block_retirement(
                stub,
                args.run_id,
                checkpoint_slot=args.slot,
                activation_step=args.activation_step,
                term_floor=args.term_floor,
                generation=args.generation,
                owner_modulus=args.owner_modulus,
                node_span=args.node_span,
                retry_pending=bool(args.retry_pending),
            )
        else:
            out = activate_adoption(
                stub, args.run_id, digest=args.digest, at_step=args.at_step
            )
        print(json.dumps(out, sort_keys=True))
        return 0
    finally:
        channel.close()


if __name__ == "__main__":  # pragma: no cover - thin CLI shell
    raise SystemExit(_cli())
