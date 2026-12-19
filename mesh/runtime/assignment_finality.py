"""Assignment finality certificates (R1) and lane-fence identity helpers (R2).

Ownership fencing must not depend on a completed training checkpoint. An
``OwnerAssignment`` PENDING record activates at a step ``S`` that carries a
FINALITY CERTIFICATE of one of three kinds, in this priority order:

  (a) ``checkpoint``   a FINALIZED fleet-checkpoint step (the existing B13b fence:
                       a ``final``/``final-ack`` pointer visible on the relay).
  (b) ``certificate``  an ASSIGNMENT-FINALITY certificate: the coordinator collects,
                       through the relay promotion-head store, attestations from a
                       QUORUM of live survivors (``finality_attest:node=<N>`` heads,
                       published by the trainers every MESH_FINALITY_ATTEST_STEPS
                       steps) of their installed trunk publication versions per
                       fragment and their expert keyframe frontier, digest-binds
                       ``{run, generation, base_digest, base_revision, slot, step S,
                       quorum, frontier}`` and publishes ``assignment_finality:slot=<S>``.
                       The relay accepts activation at ``S`` when that certificate is
                       present, verifies against the relay's OWN current attestation
                       heads (stale cited attestations are refused) and, for
                       an ADOPTION, the adopter's bank frontier (its adoption evidence)
                       is >= the certificate's frontier for the block.
  (c) ``genesis``      step 0: the genesis record is finalized by launch (relays recreate
                       genesis from seed; design rule), usable only while the assignment
                       chain never activated past step 0.

The live promotion adopts from the adopter's resident bank + relay heads, so no
checkpoint is ever needed for the STATE; the certificate only fixes the activation
point and what a later restore must reproduce (see docs/ops/OWNER_FAILOVER_RUNBOOK.md,
section 7, for the restore-through-a-roll contract per kind).

Trust model: the certificate is DIGEST-BOUND (sha256 over its canonical binding),
not signed with a fleet secret -- the same honest-operator typo/tamper fence as
B13b. The relay's independent checks (its own attestation heads, the record chain,
the majority rule, the adopter's evidence) are what bound a wrong certificate.

Head schemas (PutPromotionHeads at the assignment authority, term-monotonic):

  finality_attest:node=<N>        writer_term = step
    {"schema": "finality_attest:1", "node": N, "step": S, "run_id": R, "generation": G,
     "assignment_digest": <installed ACTIVE digest or the identity digest>,
     "assignment_revision": r, "trunk_versions": {"<fragment>": version},
     "expert_frontier": {"<checkpoint_slot>": {"<wire_key>": [base, scale]}},
     "issued_at": t, "writer_term": S}
  assignment_finality:slot=<S>    writer_term = the block's NEXT term
    {"schema": "assignment_finality:1", "kind": "certificate", "run_id", "generation",
     "checkpoint_slot": S, "base_digest", "base_revision", "step", "quorum": [nodes],
     "quorum_required": q, "eligible": [nodes], "attestations": {node: {"step",
     "assignment_digest", "trunk_versions", "expert_frontier": {key: [b, s]}, "issued_at"}},
     "frontier": {"trunk_versions": {fragment: min}, "expert_frontier": {key: [min b, min s]}},
     "digest": sha256, "issued_at", "writer_term"}
  assignment_activated:slot=<S>   written by the relay at every real PENDING->ACTIVE flip
    {"schema": "assignment_activated:1", "kind": checkpoint|certificate|genesis, "step",
     "digest": <record digest>, "checkpoint_slot": S, "revision", "writer_term"}

Frontier rule: per key the MIN over the quorum -- the level EVERY quorum member holds
(the fleet's committed level for the block). An adopter below it would roll the
block back; an adopter above it (it saw a later keyframe) is fine.

Step clocks are PER BOX (2026-09-20, r27/r28 failover deadlock): every box counts
its own steps -- learners run ~2x faster than owners and owners skew among
themselves -- so no freshness rule may compare steps ACROSS boxes. The bounds
below are therefore measured on each node's own clock (its current head against
the step IT attested / its own heartbeat). Uncited holders' clocks say nothing
about the quorum's freshness; the relay-bound eligible set still requires a
majority. The adoption of a RETIRED block (chained onto its retirement) skips
the freshness rules altogether: the block has been fenced on every relay lane since the
retirement, so the certified frontier cannot go stale while the adopter takes
its time. The regression rules (a cited node's current head below its cited
step, the majority, the digest, the base binding, the adopter frontier floor)
always apply. A hung-but-heartbeating signer whose own clock is frozen remains
a valid signer until stall supervision retires it; this can lower the certified
step/frontier, and the adopter still reconciles against the relay heads.

Relay flags (documented again in mesh/runtime/backbone/server.py):
  MESH_ASSIGNMENT_FINALITY_SOURCES   comma list of checkpoint,certificate,genesis
                                     (default all three; "checkpoint" alone = the
                                     pre-R1 relay behaviour)
  MESH_ASSIGNMENT_FINALITY_MAX_LAG_STEPS  (96) a cited node whose CURRENT head is
                                     more than this beyond the step it attested,
                                     refuses the certificate for a RETIREMENT
                                     (stale cited attestation); never applied to the
                                     adoption of an already-retired block
"""
from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping

ATTEST_SCHEMA = "finality_attest:1"
CERTIFICATE_SCHEMA = "assignment_finality:1"
ACTIVATED_SCHEMA = "assignment_activated:1"
KIND_CHECKPOINT = "checkpoint"
KIND_CERTIFICATE = "certificate"
KIND_GENESIS = "genesis"
KINDS = (KIND_CHECKPOINT, KIND_CERTIFICATE, KIND_GENESIS)
DEFAULT_SOURCES = "checkpoint,certificate,genesis"
DEFAULT_MAX_LAG_STEPS = 96

_BINDING_EXCLUDED = ("digest", "issued_at", "writer_term")


class FinalityError(ValueError):
    """A certificate could not be built or does not verify (reason in str)."""


def attest_key(node: int) -> str:
    return f"finality_attest:node={int(node)}"


def certificate_key(slot: int) -> str:
    return f"assignment_finality:slot={int(slot)}"


def certificate_step_key(slot: int, step: int) -> str:
    """The certificate for ``slot`` AT ``step``, immutable per step (2026-09-23
    review P1): the slot head ``assignment_finality:slot=S`` is refreshed for a
    later attempt, but the activation of an attempt proposed against step N keeps
    verifying against the certificate it was proposed under."""
    return f"assignment_finality:slot={int(slot)}:step={int(step)}"


def activated_key(slot: int) -> str:
    return f"assignment_activated:slot={int(slot)}"


def parse_sources(raw: str | None) -> tuple[str, ...]:
    """The enabled finality sources, in priority order; unknown names refuse."""
    text = DEFAULT_SOURCES if raw is None or not str(raw).strip() else str(raw)
    wanted = [item.strip().lower() for item in text.split(",") if item.strip()]
    for item in wanted:
        if item not in KINDS:
            raise ValueError(f"unknown finality source {item!r}; expected one of {KINDS}")
    return tuple(kind for kind in KINDS if kind in wanted)


def canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def certificate_digest(cert: Mapping) -> str:
    body = {k: v for k, v in dict(cert).items() if k not in _BINDING_EXCLUDED}
    return hashlib.sha256(canonical(body)).hexdigest()


def changed_block(record, parent) -> int | None:
    """The single checkpoint slot ``record`` changes against ``parent`` (a
    holder move or a retirement / un-retirement); None when nothing moved."""
    blocks = int(record.owner_node_count())
    changed = []
    for block in range(blocks):
        moved = int(record.node_of(block)) != int(parent.node_of(block))
        retired = (block in record.retired_slot_set) != (block in parent.retired_slot_set)
        if moved or retired:
            changed.append(int(block))
    if len(changed) != 1:
        return None
    return changed[0]


def eligible_nodes(base, checkpoint_slot: int) -> list[int]:
    """Nodes whose attestations may certify ``checkpoint_slot`` under ``base``:
    the live holders of every OTHER non-retired block."""
    out = []
    for block in range(int(base.owner_node_count())):
        if block == int(checkpoint_slot) or block in base.retired_slot_set:
            continue
        out.append(int(base.node_of(block)))
    return sorted(set(out))


def quorum_required(eligible: Iterable[int]) -> int:
    """Majority of the eligible nodes (at least one)."""
    count = len(set(int(n) for n in eligible))
    return max(1, count // 2 + 1)


def _tuple_pair(value, where: str) -> list[int]:
    try:
        base, scale = int(value[0]), int(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise FinalityError(f"malformed frontier tuple at {where}") from None
    if base < 0 or scale < 0:
        raise FinalityError(f"negative frontier tuple at {where}")
    return [base, scale]


def validate_attestation(record: Mapping, *, run_id: str, generation: str) -> dict:
    """Structural validation of one ``finality_attest:1`` head; returns it
    normalized. Raises FinalityError."""
    if not isinstance(record, Mapping) or str(record.get("schema", "")) != ATTEST_SCHEMA:
        raise FinalityError("attestation schema")
    if str(record.get("run_id", "")) != str(run_id):
        raise FinalityError("attestation run_id")
    if str(record.get("generation", "")) != str(generation):
        raise FinalityError("attestation generation")
    try:
        node = int(record["node"])
        step = int(record["step"])
        revision = int(record.get("assignment_revision", 0))
    except (KeyError, TypeError, ValueError):
        raise FinalityError("attestation node/step/revision") from None
    if step < 0:
        raise FinalityError("attestation step < 0")
    digest = str(record.get("assignment_digest", "") or "")
    if not digest:
        raise FinalityError("attestation assignment_digest")
    trunk = {}
    for fragment, version in dict(record.get("trunk_versions") or {}).items():
        trunk[str(int(fragment))] = int(version)
    frontier = {}
    for slot, keys in dict(record.get("expert_frontier") or {}).items():
        if not isinstance(keys, Mapping):
            raise FinalityError(f"attestation expert_frontier[{slot}] is not a mapping")
        frontier[str(int(slot))] = {str(k): _tuple_pair(v, f"expert_frontier[{slot}][{k}]") for k, v in keys.items()}
    return {
        "node": node, "step": step, "assignment_digest": digest, "assignment_revision": revision,
        "trunk_versions": trunk, "expert_frontier": frontier,
        "issued_at": float(record.get("issued_at", 0.0) or 0.0),
    }


def build_certificate(
    *,
    run_id: str,
    generation: str,
    checkpoint_slot: int,
    base,
    base_digest: str,
    attestations: Mapping[int, Mapping],
    live_nodes: Iterable[int],
    writer_term: int,
    now: float,
    fleet_step: int | None = None,
    max_lag_steps: int = DEFAULT_MAX_LAG_STEPS,
    stale_after_s: float | None = None,
    node_steps: Mapping[int, int] | None = None,
) -> dict:
    """Assemble one ``assignment_finality:1`` certificate for ``checkpoint_slot``
    from the survivors' attestation heads, or raise FinalityError naming why.

    ``attestations``: {node: raw head}; ``live_nodes``: nodes the coordinator sees
    heartbeating THIS tick (an attestation from a node it cannot see is never
    counted); ``node_steps``: {node: that node's OWN heartbeat step} -- an
    attestation more than ``max_lag_steps`` behind the node's own clock is stale
    (the box keeps stepping but stopped attesting); ``fleet_step``: the
    coordinator's live fleet step (max owner heartbeat step), the reference for
    a node without a heartbeat step (step clocks are per box, so a slow but
    attesting owner is never stale because a faster one is ahead of it);
    ``stale_after_s``: a wall-clock bound on ``issued_at`` when no step view
    exists at all.
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    slot = int(checkpoint_slot)
    eligible = eligible_nodes(base, slot)
    live = {int(n) for n in live_nodes}
    needed = quorum_required(eligible)
    usable: dict[int, dict] = {}
    refusals: dict[int, str] = {}
    for node, raw in dict(attestations).items():
        node = int(node)
        if node not in eligible:
            refusals[node] = "not_eligible"
            continue
        if node not in live:
            refusals[node] = "not_live"
            continue
        try:
            record = validate_attestation(raw, run_id=run_id, generation=generation)
        except FinalityError as exc:
            refusals[node] = str(exc)
            continue
        if record["node"] != node:
            refusals[node] = "node_mismatch"
            continue
        if record["assignment_digest"] != str(base_digest):
            refusals[node] = "base_digest"
            continue
        own_step = (node_steps or {}).get(node)
        reference = int(own_step) if own_step is not None else (int(fleet_step) if fleet_step is not None else None)
        if reference is not None and reference - record["step"] > int(max_lag_steps):
            refusals[node] = "stale_step"
            continue
        if reference is None and stale_after_s is not None and record["issued_at"] > 0 \
                and float(now) - record["issued_at"] > float(stale_after_s):
            refusals[node] = "stale_wallclock"
            continue
        if str(slot) not in record["expert_frontier"]:
            refusals[node] = "no_frontier_for_slot"
            continue
        usable[node] = record
    if len(usable) < needed:
        raise FinalityError(
            f"quorum {len(usable)}/{needed} of eligible {eligible} (refused: {json.dumps(refusals, sort_keys=True)})"
        )
    # The quorum = the ``needed`` most advanced usable attestations; S = the
    # step every quorum member has completed.
    chosen = sorted(usable.items(), key=lambda item: (-item[1]["step"], item[0]))[:needed]
    quorum = sorted(node for node, _ in chosen)
    step = min(record["step"] for _, record in chosen)
    if step < int(base.activation_step):
        raise FinalityError(f"certificate step {step} regresses the base activation step {base.activation_step}")
    key_sets = [set(record["expert_frontier"][str(slot)]) for _, record in chosen]
    keys = sorted(set.intersection(*key_sets)) if key_sets else []
    if not keys:
        raise FinalityError("quorum attestations share no expert keys for the slot")
    frontier_keys = {
        key: [min(record["expert_frontier"][str(slot)][key][0] for _, record in chosen),
              min(record["expert_frontier"][str(slot)][key][1] for _, record in chosen)]
        for key in keys
    }
    fragments = set()
    for _, record in chosen:
        fragments |= set(record["trunk_versions"])
    frontier_trunk = {
        fragment: min(record["trunk_versions"][fragment] for _, record in chosen if fragment in record["trunk_versions"])
        for fragment in sorted(fragments, key=int)
    }
    cert = {
        "schema": CERTIFICATE_SCHEMA, "kind": KIND_CERTIFICATE, "run_id": str(run_id),
        "generation": str(generation), "checkpoint_slot": slot, "base_digest": str(base_digest),
        "base_revision": int(base.revision), "step": int(step), "quorum": quorum,
        "quorum_required": int(needed), "eligible": eligible,
        "attestations": {
            str(node): {
                "step": record["step"], "assignment_digest": record["assignment_digest"],
                "trunk_versions": record["trunk_versions"],
                "expert_frontier": {k: record["expert_frontier"][str(slot)][k] for k in keys},
                "issued_at": record["issued_at"],
            }
            for node, record in chosen
        },
        "frontier": {"trunk_versions": frontier_trunk, "expert_frontier": frontier_keys},
    }
    cert["digest"] = certificate_digest(cert)
    cert["issued_at"] = float(now)
    cert["writer_term"] = int(writer_term)
    return cert


def verify_certificate(
    cert: Mapping,
    *,
    run_id: str,
    pending,
    parent,
    at_step: int,
    current_attestations: Mapping[int, Mapping],
    max_lag_steps: int = DEFAULT_MAX_LAG_STEPS,
    chain_prev: str | None = None,
) -> dict:
    """The relay's acceptance rule for a certificate presented against the
    PENDING record ``pending`` (chained onto ``parent``). Returns the parsed
    certificate; raises FinalityError with a stable reason token.

    ``chain_prev`` (2026-09-23 review P1): the digest of ``parent`` when the
    PENDING reaches it through a chain of NEVER-ACTIVATED same-block adoption
    attempts (a higher-term retry chained onto a burned retry chained onto ...
    the activated record). The relay validates that ancestry (same block, every
    hop burned without activation) and passes the first ACTIVATED ancestor as
    ``parent``; every base / eligibility / quorum / frontier rule then applies
    against it exactly as for a direct child.

    ``current_attestations``: {node: raw head} = the relay's OWN current
    ``finality_attest:node=*`` heads. A cited node whose current head is missing
    or behind the cited step refuses the certificate. For a RETIREMENT (the
    block's holder is being fenced) so does a cited node whose current head is
    more than ``max_lag_steps`` beyond the step IT attested (the signer moved on
    without this certificate) and an ELIGIBLE holder more than ``max_lag_steps``
    beyond the newest cited step (a partitioned minority certifying an old step);
    both on the node's own clock, never a learner's. The ADOPTION of a block
    chained onto its own retirement (the retire-transparent base) skips the two
    freshness rules: the block has been fenced on every relay lane since the
    retirement, nothing can advance its frontier, and the adopter's activation
    arrives however long its promotion takes (r28: refused as
    ``certificate_partitioned`` by a learner's clock 240 steps ahead).
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    if not isinstance(cert, Mapping) or str(cert.get("schema", "")) != CERTIFICATE_SCHEMA:
        raise FinalityError("certificate_schema")
    if str(cert.get("kind", "")) != KIND_CERTIFICATE:
        raise FinalityError("certificate_kind")
    if str(cert.get("run_id", "")) != str(run_id) or str(cert.get("run_id", "")) != str(pending.run_id):
        raise FinalityError("certificate_run_id")
    if str(cert.get("generation", "")) != str(pending.generation):
        raise FinalityError("certificate_generation")
    if certificate_digest(cert) != str(cert.get("digest", "")):
        raise FinalityError("certificate_digest")
    try:
        slot = int(cert["checkpoint_slot"])
        step = int(cert["step"])
        quorum = sorted(int(n) for n in cert["quorum"])
        eligible = sorted(int(n) for n in cert["eligible"])
        needed = int(cert["quorum_required"])
    except (KeyError, TypeError, ValueError):
        raise FinalityError("certificate_fields") from None
    if step != int(at_step):
        raise FinalityError(f"certificate_step:{step}!={int(at_step)}")
    changed = changed_block(pending, parent)
    if changed is None or changed != slot:
        raise FinalityError(f"certificate_slot:{slot}!={changed}")
    base_digest = str(cert.get("base_digest", ""))
    pending_prev = str(chain_prev) if chain_prev else str(pending.prev_digest)
    # Retire-transparent base rule: a certificate at base B authorizes the
    # retirement of the slot chained onto B and the adoption of the SAME slot
    # chained onto that retirement (the adoption's parent is retire(B, slot)).
    if base_digest != pending_prev:
        if not (str(parent.prev_digest) == base_digest and slot in parent.retired_slot_set):
            raise FinalityError("certificate_base")
        base_for_quorum = None
    else:
        base_for_quorum = parent
    if base_for_quorum is not None:
        expected_eligible = eligible_nodes(base_for_quorum, slot)
        if eligible != expected_eligible:
            raise FinalityError("certificate_eligible")
    if needed < quorum_required(eligible) or len(quorum) < needed:
        raise FinalityError("certificate_quorum")
    if any(node not in eligible for node in quorum):
        raise FinalityError("certificate_quorum_member")
    cited = cert.get("attestations") or {}
    if sorted(int(n) for n in cited) != quorum:
        raise FinalityError("certificate_attestations")
    current = {}
    for node, raw in dict(current_attestations).items():
        try:
            current[int(node)] = validate_attestation(raw, run_id=run_id, generation=str(pending.generation))
        except FinalityError:
            continue
    # The adoption of a RETIRED block (chained onto its retirement): the block has
    # been fenced since the retirement, so the certificate's frontier cannot go
    # stale -- freshness is not a question, only regression is.
    frozen_block = base_for_quorum is None
    for node in quorum:
        head = current.get(node)
        if head is None:
            raise FinalityError(f"attestation_missing:{node}")
        try:
            cited_step = int(cited[str(node)]["step"])
        except (KeyError, TypeError, ValueError):
            raise FinalityError(f"attestation_cited:{node}") from None
        if head["step"] < cited_step:
            raise FinalityError(f"attestation_behind:{node}")
        if not frozen_block and head["step"] - cited_step > int(max_lag_steps):
            raise FinalityError(f"attestation_lag:{node}")
        if cited_step < step:
            raise FinalityError(f"attestation_below_step:{node}")
    frontier = cert.get("frontier") or {}
    keys = frontier.get("expert_frontier") or {}
    if not isinstance(keys, Mapping) or not keys:
        raise FinalityError("certificate_frontier")
    return {
        "slot": slot, "step": step, "quorum": quorum,
        "frontier": {str(k): _tuple_pair(v, f"frontier[{k}]") for k, v in keys.items()},
        "trunk_versions": {str(k): int(v) for k, v in dict(frontier.get("trunk_versions") or {}).items()},
    }


def adopter_frontier_ok(evidence: Mapping, frontier: Mapping[str, list]) -> str:
    """'' when the adoption evidence's candidate bank tuples are >= the
    certificate frontier for every key; else a stable reason token."""
    from mesh.control.services import require_static_authority
    require_static_authority()
    keys = dict((evidence or {}).get("keys") or {})
    for key, floor in dict(frontier).items():
        entry = keys.get(str(key))
        if not isinstance(entry, Mapping) or "candidate" not in entry:
            return f"adopter_frontier_missing:{key}"
        try:
            base, scale = int(entry["candidate"][0]), int(entry["candidate"][1])
        except (TypeError, ValueError, IndexError, KeyError):
            return f"adopter_frontier_malformed:{key}"
        if base < int(floor[0]) or scale < int(floor[1]):
            return f"adopter_frontier_below:{key}:{base},{scale}<{int(floor[0])},{int(floor[1])}"
    return ""


def genesis_ok(pending, parent, at_step: int) -> bool:
    """Genesis finality: activation at step 0 while the chain never activated
    past step 0 (the genesis state is reproducible from the seed)."""
    return int(at_step) == 0 and int(pending.activation_step) == 0 and int(parent.activation_step) == 0


# ---- lane-fence identity helpers (R2) --------------------------------------


def node_of_composer(composer_id: int, *, node_span: int, layout: Mapping[int, int] | None) -> int:
    """Physical node of a composer under the roster layout (node -> first
    composer), or the identity tiling ``composer // span`` without one."""
    cid = int(composer_id)
    if layout:
        for node, base in sorted(dict(layout).items(), key=lambda item: int(item[1])):
            if int(base) <= cid < int(base) + int(node_span):
                return int(node)
    return cid // max(1, int(node_span))


def retirement_reason(revision: int, block: int) -> str:
    """The retired_members reason token that records WHICH block a composer
    was retired from (parsed by the lane fences)."""
    return f"promotion:{int(revision)}:block={int(block)}"


def block_of_reason(reason: str) -> int | None:
    text = str(reason or "")
    marker = "block="
    if marker not in text:
        return None
    try:
        return int(text.split(marker, 1)[1].split(":", 1)[0])
    except ValueError:
        return None
