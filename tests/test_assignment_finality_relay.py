"""Relay side of R1/R2 (mesh/runtime/backbone/server.py over a real store):
assignment-finality certificates and genesis finality at ActivateAssignment
(no fleet-checkpoint final record anywhere), the adopter frontier rule, the
stale/partitioned refusals, the per-lane fences for PENDING-fenced and
retired composers/nodes (with the cooperative-retirement exemption), and the
synthesized relay_progress heads."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mesh.runtime.assignment_finality import (  # noqa: E402
    ATTEST_SCHEMA,
    activated_key,
    attest_key,
    build_certificate,
    certificate_digest,
    certificate_key,
)
from mesh.runtime.backbone import backbone_pb2 as pb  # noqa: E402
from mesh.runtime.owner_assignment import (  # noqa: E402
    OwnerAssignment,
    assignment_digest,
    identity_assignment,
    promote_block,
    retire_block,
)
from mesh.runtime.promotion import adoption_evidence_key  # noqa: E402

_RUN = "finality-run"
_GEN = "gen-b018"
_SLOT = 4
_KEYS = tuple(f"moe0.expert{e}" for e in range(160) if (e % 80) // 8 == _SLOT)


class _AbortError(Exception):
    def __init__(self, code, details):
        super().__init__(f"{code}:{details}")
        self.code = code
        self.details = details


class _Ctx:
    def abort(self, code, details):
        raise _AbortError(code, details)

    def peer(self):
        return "ipv4:10.0.0.1:1"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", raising=False)
    monkeypatch.delenv("MESH_ASSIGNMENT_FINALITY_SOURCES", raising=False)
    monkeypatch.delenv("MESH_ASSIGNMENT_FINALITY_MAX_LAG_STEPS", raising=False)
    monkeypatch.delenv("MESH_ASSIGNMENT_LANE_FENCES", raising=False)
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "0")


def _probe(tmp_path):
    from mesh.runtime.backbone.server import BackboneServicer
    from mesh.runtime.backbone.store import BackboneStore

    probe = object.__new__(BackboneServicer)
    probe.store = BackboneStore(str(tmp_path / "state.db"))
    probe._runs = {}
    probe._runs_lock = threading.Lock()
    probe._records = {}

    def record(name, value=1.0):
        probe._records[name] = probe._records.get(name, 0.0) + float(value)
    probe._record = record
    probe.self_endpoint = "auth:1"
    probe.backbone_self = "auth:1"
    probe.backbones = ["auth:1"]
    return probe


def _identity():
    return identity_assignment(run_id=_RUN, generation=_GEN, owner_modulus=80, node_span=8)


def _propose(probe, cand):
    return probe.ProposeAssignment(
        pb.AssignmentPropose(run_id=_RUN, candidate_json=json.dumps(cand.to_json_dict()), prev_digest=cand.prev_digest),
        _Ctx(),
    )


def _activate(probe, digest, at_step):
    return probe.ActivateAssignment(pb.AssignmentActivate(run_id=_RUN, digest=digest, at_step=at_step), _Ctx())


def _put(probe, key, record):
    probe.store.put_promotion_heads(_RUN, [(key, json.dumps(record, sort_keys=True))], time.time())


def _head(probe, key):
    rows = probe.store.load_promotion_heads(_RUN, [key])
    return json.loads(rows[0][1]) if rows else None


def _attest(probe, node, step, *, base, frontier=None, trunk=None, slot=_SLOT):
    record = {
        "schema": ATTEST_SCHEMA, "node": int(node), "step": int(step), "run_id": _RUN, "generation": _GEN,
        "assignment_digest": assignment_digest(base), "assignment_revision": int(base.revision),
        "trunk_versions": dict(trunk or {"0": 20, "1": 21}),
        "expert_frontier": {str(slot): dict(frontier or {k: [7, 3] for k in _KEYS})},
        "issued_at": time.time(), "writer_term": int(step),
    }
    _put(probe, attest_key(node), record)
    return record


def _certify(probe, *, base, step_by_node, live=None, fleet_step=490, slot=_SLOT):
    attestations = {n: _attest(probe, n, s, base=base, slot=slot) for n, s in step_by_node.items()}
    cert = build_certificate(
        run_id=_RUN, generation=_GEN, checkpoint_slot=slot, base=base, base_digest=assignment_digest(base),
        attestations=attestations, live_nodes=list(live if live is not None else step_by_node), writer_term=1,
        now=time.time(), fleet_step=fleet_step,
    )
    _put(probe, certificate_key(slot), cert)
    return cert


def _evidence(candidate, tuples):
    return {"schema": "adoption_evidence:1", "candidate_digest": assignment_digest(candidate), "checkpoint_slot": _SLOT,
            "writer_term": max(int(candidate.term_of(s)) for s in candidate.block_slots(_SLOT)),
            "keys": {k: {"candidate": list(t)} for k, t in tuples.items()}}


def test_certificate_activates_retire_and_adoption_without_any_checkpoint(tmp_path):
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=480)
    assert _propose(probe, retired).won
    # No final record anywhere and no certificate yet: refused with the reasons.
    with pytest.raises(_AbortError, match="at_step_not_finalized") as exc:
        _activate(probe, assignment_digest(retired), 480)
    assert "checkpoint:no_final_record" in exc.value.details and "certificate:absent" in exc.value.details
    # A quorum (majority of the 9 other holders = 5) attests at >= 480: certified.
    cert = _certify(probe, base=ident, step_by_node={0: 480, 1: 480, 2: 481, 3: 480, 5: 500})
    assert cert["quorum"] == [0, 1, 2, 3, 5] and cert["step"] == 480 and cert["eligible"] == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    with pytest.raises(_AbortError, match="certificate_step"):
        _activate(probe, assignment_digest(retired), 481)
    state = _activate(probe, assignment_digest(retired), 480)
    active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
    assert active.retired_slot_set == frozenset({_SLOT})
    receipt = _head(probe, activated_key(_SLOT))
    assert receipt["kind"] == "certificate" and receipt["step"] == 480 and receipt["digest"] == assignment_digest(retired)
    assert receipt["detail"]["quorum"] == [0, 1, 2, 3, 5] and receipt["detail"]["certificate_digest"] == cert["digest"]
    assert probe._records.get("assignment_activation_finality_certificate") == 1.0
    # The adoption chained onto the retirement activates under the SAME
    # certificate (retire-transparent base) once the adopter's evidence
    # frontier is at or above the certified frontier.
    adopted = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=12, activation_step=480)
    assert _propose(probe, adopted).won
    with pytest.raises(_AbortError, match="adopter_evidence_missing"):
        _activate(probe, assignment_digest(adopted), 480)
    _put(probe, adoption_evidence_key(_SLOT), _evidence(adopted, {k: (6, 3, "c6") for k in _KEYS}))
    with pytest.raises(_AbortError, match="adopter_frontier_below"):
        _activate(probe, assignment_digest(adopted), 480)
    _put(probe, adoption_evidence_key(_SLOT), _evidence(adopted, {k: (7, 3, "c7") for k in _KEYS}))
    state = _activate(probe, assignment_digest(adopted), 480)
    active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
    assert active.node_of(_SLOT) == 12 and not active.retired_slot_set
    assert _head(probe, activated_key(_SLOT))["digest"] == assignment_digest(adopted)
    # Idempotent re-activation stays exempt from the fence.
    assert _activate(probe, assignment_digest(adopted), 480).active_json


def test_stale_or_forged_certificates_are_refused(tmp_path, monkeypatch):
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=480)
    assert _propose(probe, retired).won
    cert = _certify(probe, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    # A cited node's CURRENT attestation far ahead of the certificate: the
    # signers are stale (the fleet moved on without this certificate).
    _attest(probe, 0, 700, base=ident)
    with pytest.raises(_AbortError, match="attestation_lag:0"):
        _activate(probe, assignment_digest(retired), 480)
    # Terms are monotonic on the head store: the fresh certificate re-cites 700.
    cert = _certify(probe, base=ident, step_by_node={0: 700, 1: 700, 2: 700, 3: 700, 5: 700}, fleet_step=700)
    assert cert["step"] == 700
    # An uncited eligible holder may be arbitrarily ahead on its own clock.
    _attest(probe, 9, 900, base=ident)
    # Tampered content (digest mismatch) and a foreign base are refused.
    forged = dict(cert, step=699)
    _put(probe, certificate_key(_SLOT), forged)
    with pytest.raises(_AbortError, match="certificate_digest"):
        _activate(probe, assignment_digest(retired), 699)
    forged = dict(cert, base_digest="other")
    forged["digest"] = certificate_digest(forged)
    _put(probe, certificate_key(_SLOT), forged)
    with pytest.raises(_AbortError, match="certificate_base"):
        _activate(probe, assignment_digest(retired), 700)
    # A minority quorum in the record itself is refused even with a valid digest.
    minority = dict(cert, quorum=[0, 1], quorum_required=2, attestations={k: v for k, v in cert["attestations"].items() if k in ("0", "1")})
    minority["digest"] = certificate_digest(minority)
    _put(probe, certificate_key(_SLOT), minority)
    with pytest.raises(_AbortError, match="certificate_quorum"):
        _activate(probe, assignment_digest(retired), 700)
    # The genuine majority certificate passes despite the uncited fast holder.
    _put(probe, certificate_key(_SLOT), cert)
    assert _activate(probe, assignment_digest(retired), 700).active_json
    # With the certificate source disabled the same state is refused (pre-R1 rule).
    probe2 = _probe(tmp_path / "b")
    assert _propose(probe2, retired).won
    _certify(probe2, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    monkeypatch.setenv("MESH_ASSIGNMENT_FINALITY_SOURCES", "checkpoint")
    with pytest.raises(_AbortError, match="at_step_not_finalized"):
        _activate(probe2, assignment_digest(retired), 480)
    monkeypatch.setenv("MESH_ASSIGNMENT_FINALITY_SOURCES", "checkpoint,bogus")
    with pytest.raises(ValueError, match="unknown finality source"):
        _activate(probe2, assignment_digest(retired), 480)


def test_r28_adoption_of_a_retired_block_survives_per_box_clocks(tmp_path):
    """2026-09-20 r27/r28 deadlock: no checkpoint yet, the retire certified 144 and
    activated, then the adopter's ActivateAssignment at 144 was refused forever as
    ``certificate_partitioned:newest=384`` -- a LEARNER's attestation clock (never a
    holder, never eligible) 240 of its own steps ahead -- and would have been refused
    ``attestation_lag`` once the signers passed 144+96 during the promotion. Step
    clocks are per box: the partition rule looks at the eligible holders only and the
    adoption of a block fenced since its retirement skips the freshness rules (its
    frontier cannot move). A NEW retirement keeps them."""
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=144)
    assert _propose(probe, retired).won
    _certify(probe, base=ident, step_by_node={0: 144, 1: 144, 2: 144, 3: 144, 5: 144}, fleet_step=150)
    _attest(probe, 12, 384, base=ident)   # node 12 holds no block under the identity layout (owners 0..9)
    state = _activate(probe, assignment_digest(retired), 144)
    assert OwnerAssignment.from_json_dict(json.loads(state.active_json)).retired_slot_set == {_SLOT}
    adopted = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=12, activation_step=144)
    assert _propose(probe, adopted).won
    _put(probe, adoption_evidence_key(_SLOT), _evidence(adopted, {k: (7, 3, "c7") for k in _KEYS}))
    # By the adopter's activation: signers 256-356 of their own steps past the
    # certificate, an uncited eligible holder at 900, the learner at 600.
    _attest(probe, 0, 400, base=ident)
    _attest(probe, 1, 500, base=ident)
    _attest(probe, 9, 900, base=ident)
    _attest(probe, 12, 600, base=ident)
    state = _activate(probe, assignment_digest(adopted), 144)
    active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
    assert active.node_of(_SLOT) == 12 and not active.retired_slot_set
    receipt = _head(probe, activated_key(_SLOT))
    assert receipt["kind"] == "certificate" and receipt["step"] == 144 and receipt["digest"] == assignment_digest(adopted)
    # The adopter frontier floor still binds the adoption (nothing else was relaxed).
    # A NEW retirement (slot 6, holder 6) keeps the freshness rules on the holders'
    # own clocks: a signer 200 steps past what it cited refuses, a learner ahead does
    # not (node 12 is a holder now; node 13 is the learner).
    retired6 = retire_block(active, checkpoint_slot=6, activation_step=500)
    assert _propose(probe, retired6).won
    _certify(probe, base=active, step_by_node={0: 500, 1: 500, 2: 500, 3: 500, 5: 500}, fleet_step=500, slot=6)
    _attest(probe, 13, 1400, base=active, slot=6)
    _attest(probe, 0, 700, base=active, slot=6)
    with pytest.raises(_AbortError, match="attestation_lag:0"):
        _activate(probe, assignment_digest(retired6), 500)
    _certify(probe, base=active, step_by_node={0: 700, 1: 700, 2: 700, 3: 700, 5: 700}, fleet_step=700, slot=6)
    _attest(probe, 9, 900, base=active, slot=6)   # an eligible holder 200 beyond the newest signer
    assert _activate(probe, assignment_digest(retired6), 700).active_json


def test_certificate_builds_on_each_signer_own_clock(tmp_path):
    """Coordinator side: an attestation is stale against ITS node's own heartbeat
    step (``node_steps``), never against the fastest survivor (owners skew by more
    than the lag bound in production; the fleet-max rule never formed a quorum)."""
    from mesh.runtime.assignment_finality import FinalityError

    probe = _probe(tmp_path)
    ident = _identity()
    attestations = {n: _attest(probe, n, s, base=ident) for n, s in {0: 800, 1: 480, 2: 384, 3: 390, 5: 800}.items()}
    common = dict(run_id=_RUN, generation=_GEN, checkpoint_slot=_SLOT, base=ident, base_digest=assignment_digest(ident),
                  attestations=attestations, live_nodes=[0, 1, 2, 3, 5], writer_term=1, now=time.time())
    with pytest.raises(FinalityError, match="quorum 2/5"):   # fleet-max reference: 1, 2, 3 look stale behind node 0
        build_certificate(**common, fleet_step=800)
    cert = build_certificate(**common, fleet_step=800, node_steps={0: 800, 1: 500, 2: 390, 3: 390, 5: 810})
    assert cert["quorum"] == [0, 1, 2, 3, 5] and cert["step"] == 384
    with pytest.raises(FinalityError, match="quorum 4/5"):   # node 2 kept stepping but stopped attesting
        build_certificate(**common, fleet_step=800, node_steps={0: 800, 1: 500, 2: 600, 3: 390, 5: 810})
    with pytest.raises(FinalityError, match="quorum 4/5"):   # no own clock for node 2: the fleet-max reference applies
        build_certificate(**common, fleet_step=800, node_steps={0: 800, 1: 500, 3: 390, 5: 810})


def test_genesis_finality_only_at_step_zero_of_an_unactivated_chain(tmp_path):
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=0)
    assert _propose(probe, retired).won
    state = _activate(probe, assignment_digest(retired), 0)
    assert OwnerAssignment.from_json_dict(json.loads(state.active_json)).retired_slot_set == {_SLOT}
    assert _head(probe, activated_key(_SLOT))["kind"] == "genesis"
    assert probe._records.get("assignment_activation_finality_genesis") == 1.0
    # The adoption at step 0 (still an unactivated chain) is genesis too.
    adopted = promote_block(
        OwnerAssignment.from_json_dict(json.loads(state.active_json)), checkpoint_slot=_SLOT,
        new_physical_node=12, activation_step=0,
    )
    assert _propose(probe, adopted).won
    assert _activate(probe, assignment_digest(adopted), 0).active_json
    # A positive step without checkpoint/certificate is never genesis.
    probe2 = _probe(tmp_path / "b")
    retired2 = retire_block(ident, checkpoint_slot=_SLOT, activation_step=0)
    assert _propose(probe2, retired2).won
    with pytest.raises(_AbortError, match="genesis:step!=0"):
        _activate(probe2, assignment_digest(retired2), 5)


def _pending_block9(probe):
    ident = _identity()
    pending = retire_block(ident, checkpoint_slot=9, activation_step=0)
    assert _propose(probe, pending).won
    return ident, pending


def test_lane_fences_cover_every_lane_for_pending_and_retired_nodes(tmp_path, monkeypatch):
    probe = _probe(tmp_path)
    ident, pending = _pending_block9(probe)
    composers, nodes = probe._lane_fenced(_RUN)
    assert composers == frozenset(range(72, 80)) and nodes == frozenset({9})
    assert probe._lane_fence_composer(_RUN, 72) == "ownership_fenced" and probe._lane_fence_composer(_RUN, 71) == ""
    assert probe._lane_fence_node(_RUN, 9) == "ownership_fenced" and probe._lane_fence_node(_RUN, 8) == ""
    # Deliver / PublishState admission (every kind, evidence included).
    header = SimpleNamespace(run_id=_RUN, composer_id=72, node_id=9, kind="evidence")
    ack = probe._state_publish_fence(header)
    assert ack is not None and not ack.accepted and "ownership_fenced" in ack.error
    assert probe._state_publish_fence(SimpleNamespace(run_id=_RUN, composer_id=5, node_id=0, kind="evidence")) is None
    # Indexer lease lane: the fenced node cannot claim; a lower unfenced node can.
    from mesh.runtime.backbone.server import Member, RunState

    state = RunState(_RUN)
    for cid in (64, 72):
        state.members[cid] = Member(composer_id=cid, node_id=cid // 8, weight=1.0, region="r", last_seen=time.monotonic())
    probe._runs[_RUN] = state
    grant = probe.ClaimLease(pb.LeaseClaim(run_id=_RUN, channel="msa_indexer", composer_id=72, node_id=9, ttl_s=60), _Ctx())
    assert not grant.granted and grant.reason == "fenced"
    grant = probe.ClaimLease(pb.LeaseClaim(run_id=_RUN, channel="msa_indexer", composer_id=64, node_id=8, ttl_s=60), _Ctx())
    assert grant.granted and grant.holder_node == 8
    # After the retire activates, the composers are RETIRED with their block
    # recorded; still fenced everywhere (a resumed stalled owner is NACKed).
    assert _activate(probe, assignment_digest(pending), 0).active_json
    reasons = probe.store.load_retired_member_reasons(_RUN)
    assert set(reasons) == set(range(72, 80)) and all(r == "promotion:1:block=9" for r in reasons.values())
    composers, nodes = probe._lane_fenced(_RUN)
    assert composers == frozenset(range(72, 80)) and nodes == frozenset({9})
    assert probe._lane_fence_node(_RUN, 9) == "ownership_fenced"
    # RC7 (b129): the verdict was judged and persisted at retirement (no drain bound to this departure):
    # a LATER drain head of the same block never unfences the dead holder (it used to: Register kept
    # refusing its composers while its trunk lane silently reopened). A drain that precedes the
    # activation exempts the holder from retirement altogether (tests/test_join_identity_relay.py).
    verdicts = probe.store.load_retired_member_verdicts(_RUN)
    assert {v["verdict"] for v in verdicts.values()} == {"noncooperative"} and {v["node"] for v in verdicts.values()} == {9}
    _put(probe, "holder_drained:slot=9", {"schema": "holder_drained:1", "node": 9, "slot": 9, "step": 0,
                                          "digest": "x", "writer_term": 1, "warm_state": {}, "masters_included": True})
    probe._holder_cache_invalidate(_RUN)
    assert probe._lane_fenced(_RUN) == (frozenset(range(72, 80)), frozenset({9}))
    # The kill switch restores the pre-R2 admission.
    probe.store.release_escrow(_RUN)  # (no-op; keeps the store honest about the run)
    probe2 = _probe(tmp_path / "b")
    _pending_block9(probe2)
    monkeypatch.setenv("MESH_ASSIGNMENT_LANE_FENCES", "0")
    assert probe2._lane_fenced(_RUN) == (frozenset(), frozenset())
    assert probe2._state_publish_fence(SimpleNamespace(run_id=_RUN, composer_id=72, node_id=9, kind="evidence")) is None


def test_lane_fence_maps_composers_to_nodes_through_the_roster_layout(tmp_path, monkeypatch):
    # Roster-position tiling (B14): node 18 took block 9's composers 72..79
    # (node 9 left the roster), every other node keeps the identity tiling.
    monkeypatch.setenv("MESH_OWNER_NODE_COMPOSER_MAP", json.dumps({str(n): n * 8 for n in range(9)} | {"18": 72}))
    probe = _probe(tmp_path)
    ident = _identity()
    # Node 18 holds block 9's composers (72..79) on this roster.
    adopted = promote_block(ident, checkpoint_slot=9, new_physical_node=18, activation_step=0, node_layout={18: 72})
    assert _propose(probe, adopted).won
    assert _activate(probe, assignment_digest(adopted), 0).active_json
    pending = retire_block(OwnerAssignment.from_json_dict(json.loads(probe.store.load_assignments(_RUN)[0])),
                           checkpoint_slot=9, activation_step=0)
    assert _propose(probe, pending).won
    probe._holder_cache_invalidate(_RUN)
    composers, nodes = probe._lane_fenced(_RUN)
    assert composers == frozenset(range(72, 80)) and nodes == frozenset({18})


def test_relay_progress_heads_are_synthesized_per_node(tmp_path):
    probe = _probe(tmp_path)
    before = time.time()
    probe._note_progress(_RUN, 9, "contribute")
    probe._note_progress(_RUN, 9, "trunk_envelope")
    probe._note_progress(_RUN, 3, "apply_ack")
    state = probe.GetPromotionHeads(pb.PromotionHeadQuery(run_id=_RUN, keys=["relay_progress:node=9", "relay_progress:node=7"]), _Ctx())
    items = {it.key: json.loads(it.record_json) for it in state.items}
    assert set(items) == {"relay_progress:node=9"}
    lanes = items["relay_progress:node=9"]["lanes"]
    assert set(lanes) == {"contribute", "trunk_envelope"} and all(ts >= before for ts in lanes.values())
    assert items["relay_progress:node=9"]["relay"] == "auth:1"
    # Never stored: the durable head table has no such row.
    assert probe.store.load_promotion_heads(_RUN, ["relay_progress:node=9"]) == []
    # Mixed queries return stored heads plus the synthesized rows.
    _put(probe, "promotion_intent:slot=1", {"schema": "promotion_intent:1", "writer_term": 1})
    state = probe.GetPromotionHeads(pb.PromotionHeadQuery(run_id=_RUN, keys=["promotion_intent:slot=1", "relay_progress:node=3"]), _Ctx())
    assert {it.key for it in state.items} == {"promotion_intent:slot=1", "relay_progress:node=3"}


def test_certificate_activates_multi_hop_pending_retry(tmp_path, monkeypatch):
    """2026-09-23 slot-13 review P1: the certificate the coordinator published for the
    RETIREMENT authorizes the adoption chained onto it -- and, through a chain of
    burned, never-activated same-block adoption attempts, the higher-term retry
    chained onto them (it used to be refused ``certificate_base`` at its activation,
    moving the livelock from the proposal to the activation). Certificate finality
    only. Wrong base, a minority quorum, a below-frontier bank, an ACTIVATED
    ancestor and a hop that moved another block stay refused."""
    monkeypatch.setenv("MESH_ASSIGNMENT_FINALITY_SOURCES", "certificate")
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=480)
    assert _propose(probe, retired).won
    cert = _certify(probe, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    assert _activate(probe, assignment_digest(retired), 480).active_json
    first = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=12, activation_step=480)
    assert _propose(probe, first).won
    second = promote_block(first, checkpoint_slot=_SLOT, new_physical_node=13, activation_step=480, term_floor=3)
    assert _propose(probe, second).won                     # supersedes + burns `first`
    third = promote_block(second, checkpoint_slot=_SLOT, new_physical_node=14, activation_step=480, term_floor=4)
    assert _propose(probe, third).won                      # supersedes + burns `second`
    burned = probe.store.load_burned_assignments(_RUN)
    assert {assignment_digest(first), assignment_digest(second)} <= burned
    _put(probe, adoption_evidence_key(_SLOT), _evidence(third, {k: (6, 3, "c6") for k in _KEYS}))
    with pytest.raises(_AbortError, match="adopter_frontier_below"):
        _activate(probe, assignment_digest(third), 480)
    _put(probe, adoption_evidence_key(_SLOT), _evidence(third, {k: (7, 3, "c7") for k in _KEYS}))
    for wrong in (assignment_digest(first), assignment_digest(second), "other"):
        forged = dict(cert, base_digest=wrong)      # a burned hop is never a certified base
        forged["digest"] = certificate_digest(forged)
        _put(probe, certificate_key(_SLOT), forged)
        with pytest.raises(_AbortError, match="certificate_base"):
            _activate(probe, assignment_digest(third), 480)
    minority = dict(cert, quorum=[0, 1], quorum_required=2,
                    attestations={k: v for k, v in cert["attestations"].items() if k in ("0", "1")})
    minority["digest"] = certificate_digest(minority)
    _put(probe, certificate_key(_SLOT), minority)
    with pytest.raises(_AbortError, match="certificate_quorum"):
        _activate(probe, assignment_digest(third), 480)
    _put(probe, certificate_key(_SLOT), cert)
    state = _activate(probe, assignment_digest(third), 480)
    active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
    assert active.node_of(_SLOT) == 14 and not active.retired_slot_set
    receipt = _head(probe, activated_key(_SLOT))
    assert receipt["kind"] == "certificate" and receipt["digest"] == assignment_digest(third)

    # an ACTIVATED ancestor ends the chain: a later adoption chained onto the
    # activated `third` is not a retry of the certified retirement
    after = promote_block(active, checkpoint_slot=_SLOT, new_physical_node=15, activation_step=480)
    assert _propose(probe, after).won
    with pytest.raises(_AbortError, match="certificate_base"):
        _activate(probe, assignment_digest(after), 480)

    # a burned hop that moved ANOTHER block never extends the ancestry
    probe2 = _probe(tmp_path / "b")
    assert _propose(probe2, retired).won
    _certify(probe2, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    assert _activate(probe2, assignment_digest(retired), 480).active_json
    other = promote_block(retired, checkpoint_slot=5, new_physical_node=16, activation_step=480)
    store = probe2.store
    assert store.propose_assignment(_RUN, assignment_digest(other), assignment_digest(retired), other.revision,
                                    json.dumps(other.to_json_dict()), time.time())[0]
    sneaky = promote_block(other, checkpoint_slot=_SLOT, new_physical_node=14, activation_step=480)
    assert store.propose_assignment(_RUN, assignment_digest(sneaky), assignment_digest(other), sneaky.revision,
                                    json.dumps(sneaky.to_json_dict()), time.time())[0]
    _put(probe2, adoption_evidence_key(_SLOT), _evidence(sneaky, {k: (7, 3, "c7") for k in _KEYS}))
    with pytest.raises(_AbortError, match="at_step_not_finalized"):
        _activate(probe2, assignment_digest(sneaky), 480)


def test_step_bound_certificate_survives_a_slot_head_refresh(tmp_path, monkeypatch):
    """An in-flight activation proposed against certificate step N still verifies
    after the coordinator refreshed the slot head to a later step for another
    attempt (review P1: another intent never invalidates an in-flight activation)."""
    from mesh.runtime.assignment_finality import certificate_step_key

    monkeypatch.setenv("MESH_ASSIGNMENT_FINALITY_SOURCES", "certificate")
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=480)
    assert _propose(probe, retired).won
    cert = _certify(probe, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    assert _activate(probe, assignment_digest(retired), 480).active_json
    _put(probe, certificate_step_key(_SLOT, 480), cert)
    adopted = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=12, activation_step=480)
    assert _propose(probe, adopted).won
    _put(probe, adoption_evidence_key(_SLOT), _evidence(adopted, {k: (7, 3, "c7") for k in _KEYS}))
    # the slot head moves on (a refresh at 520 for a later attempt)
    later = _certify(probe, base=ident, step_by_node={0: 520, 1: 520, 2: 520, 3: 520, 5: 520}, fleet_step=520)
    assert later["step"] == 520
    state = _activate(probe, assignment_digest(adopted), 480)
    assert OwnerAssignment.from_json_dict(json.loads(state.active_json)).node_of(_SLOT) == 12


def test_activation_fails_closed_on_evidence_of_another_candidate(tmp_path, monkeypatch):
    """Round 2 P0: without the digest-bound copy, the slot evidence head decides the
    frontier ONLY when it was built for this very candidate."""
    monkeypatch.setenv("MESH_ASSIGNMENT_FINALITY_SOURCES", "certificate")
    probe = _probe(tmp_path)
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=_SLOT, activation_step=480)
    assert _propose(probe, retired).won
    _certify(probe, base=ident, step_by_node={0: 480, 1: 480, 2: 480, 3: 480, 5: 480})
    assert _activate(probe, assignment_digest(retired), 480).active_json
    adopted = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=12, activation_step=480)
    assert _propose(probe, adopted).won
    other = promote_block(retired, checkpoint_slot=_SLOT, new_physical_node=13, activation_step=480)
    _put(probe, adoption_evidence_key(_SLOT), _evidence(other, {k: (7, 3, "c7") for k in _KEYS}))
    with pytest.raises(_AbortError, match="adopter_evidence_unbound"):
        _activate(probe, assignment_digest(adopted), 480)
    _put(probe, adoption_evidence_key(_SLOT), _evidence(adopted, {k: (7, 3, "c7") for k in _KEYS}))
    assert _activate(probe, assignment_digest(adopted), 480).active_json
