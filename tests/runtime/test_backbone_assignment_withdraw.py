"""Relay-side WITHDRAWAL of a burned PENDING (B5, 2026-09-12) over REAL gRPC.

A PENDING adoption whose adopter abandoned it (``promotion_retry:slot=S``
published, digest burned locally) used to stand forever when no replacement
adopter existed: the relay's assignment chain is linear with ONE pending slot
and a PENDING can only be superseded by a same-block adoption chained onto it
(r2 P0-4), so every other block's fence/retire waited. The withdraw verb rides
``ProposeAssignment`` with an ``assignment_withdraw:1`` document (the proto is
frozen): the authority verifies the adopter's retry directive against the
burned record AND its own standing retry head, burns the digest (heads/escrow
GC'd, audit row), and mirrors follow. Old clients never send the document; an
old relay refuses it as an invalid record and changes nothing."""
from __future__ import annotations

import json
import time

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pbg
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.owner_assignment import (
    OwnerAssignment,
    assignment_digest,
    identity_assignment,
    promote_block,
    retire_block,
)
from mesh.runtime.promotion_relay import (
    PromotionRelayError,
    WITHDRAW_SCHEMA,
    activate_adoption,
    propose_block_adoption,
    propose_block_retirement,
    read_assignment_state,
    withdraw_pending_assignment,
)

RUN = "p8b-withdraw"
MODULUS, SPAN = 8, 2          # 4 owner blocks of 2 slots
LAYOUT = {n: n * SPAN for n in range(8)}


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Relays:
    """One authority (the first sorted endpoint) plus optional mirrors, each with
    its own sqlite store, on loopback."""

    def __init__(self, tmp_path, count=1):
        ports = sorted(_free_port() for _ in range(count))
        self.endpoints = [f"127.0.0.1:{p}" for p in ports]
        self.servers, self.servicers, self.channels = [], [], []
        for i, (port, endpoint) in enumerate(zip(ports, self.endpoints)):
            peers = tuple(e for e in self.endpoints if e != endpoint)
            config = BackboneConfig(
                region=f"r{i}", self_endpoint=endpoint, peers=peers, port=port, round_deadline_s=5.0,
                region_endpoints={f"r{j}": e for j, e in enumerate(self.endpoints)}, workers=8,
                store_path=str(tmp_path / f"relay{i}.db"),
            )
            server, servicer = serve(config)
            self.servers.append(server)
            self.servicers.append(servicer)
            self.channels.append(grpc.insecure_channel(endpoint))
        self.stubs = [pbg.BackboneStub(c) for c in self.channels]

    @property
    def authority(self):
        return self.stubs[0]

    def close(self):
        for c in self.channels:
            c.close()
        for servicer, server in zip(self.servicers, self.servers):
            servicer.shutdown()
            server.stop(grace=0).wait()


@pytest.fixture(autouse=True)
def _drill_env(monkeypatch):
    # adoption evidence + the at_step finality fence are covered elsewhere; the
    # withdrawal semantics are independent of them
    monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "0")
    monkeypatch.setenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "0")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    monkeypatch.delenv("MESH_LIVE_GENERATION_FILE", raising=False)


def _put_head(stub, key, record):
    stub.PutPromotionHeads(pb.PromotionHeadPut(run_id=RUN, items=[pb.PromotionHeadItem(key=key, record_json=json.dumps(record, sort_keys=True))]), timeout=10)


def _retire_and_burn(stub, *, slot=2, adopter=5, term_floor=4):
    """Retire block ``slot`` (activated), propose its adoption by ``adopter`` (PENDING),
    then the adopter's abandonment directive at the authority. Returns (pending, directive)."""
    retire = propose_block_retirement(stub, RUN, checkpoint_slot=slot, activation_step=100, generation="g",
                                      owner_modulus=MODULUS, node_span=SPAN)
    assert retire["won"]
    activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=100)
    out = propose_block_adoption(stub, RUN, checkpoint_slot=slot, new_physical_node=adopter, activation_step=200,
                                 node_layout=LAYOUT)
    assert out["won"]
    _active, pending = read_assignment_state(stub, RUN)
    assert pending is not None and assignment_digest(pending) == out["candidate_digest"]
    directive = {"schema": "promotion_retry:1", "against_digest": out["candidate_digest"], "checkpoint_slot": slot,
                 "term_floor": term_floor, "node": adopter, "step": 200, "writer_term": term_floor}
    _put_head(stub, f"promotion_retry:slot={slot}", directive)
    return pending, directive


def _refusal(fn):
    with pytest.raises(grpc.RpcError) as info:
        fn()
    return info.value.code(), str(info.value.details())


def test_withdraw_burns_the_pending_frees_the_slot_and_is_idempotent(tmp_path):
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        store = relays.servicers[0].store
        pending, directive = _retire_and_burn(stub)
        digest = assignment_digest(pending)
        # the adopter's promotion heads/escrow bound to the burned digest are GC'd with it
        _put_head(stub, "promotion:some-key", {"writer_term": 3, "assignment_digest": digest, "cid": "b2:aa"})
        escrow = stub.EscrowKeyframe(pb.EscrowRequest(run_id=RUN, key="warm:k1", payload=b"x" * 64,
                                                      binding_json=json.dumps({"assignment_digest": digest})), timeout=10)
        assert escrow.accepted
        out = withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive, reason="no adopter")
        assert out["withdrawn"] is True and out["standing_is_pending"] is False
        active, standing = read_assignment_state(stub, RUN)
        assert standing is None and active is not None and active.is_retired(2)      # the retirement stays ACTIVE
        assert out["standing_digest"] == assignment_digest(active)
        assert digest in store.load_burned_assignments(RUN)
        assert store.load_promotion_heads(RUN, ["promotion:some-key"]) == []
        assert store.release_escrow(RUN, "warm:k1") == 0                                  # already GC'd with the burn
        audit = store.load_assignment_withdrawals(RUN)
        assert len(audit) == 1 and audit[0]["digest"] == digest and audit[0]["slot"] == 2 and audit[0]["adopter"] == 5
        assert audit[0]["term_floor"] == 4 and audit[0]["reason"] == "no adopter" and audit[0]["requested_by"] == "coordinator"
        assert json.loads(audit[0]["directive_json"])["against_digest"] == digest
        # idempotent: the same withdrawal again is a no-op success; the audit row is not duplicated
        again = withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)
        assert again["withdrawn"] is True and len(store.load_assignment_withdrawals(RUN)) == 1
        # the slot is free: another block's RETIRE proceeds (used to lose first-wins to the burned pending)
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=1, activation_step=300, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        assert retire["won"]
        _, standing = read_assignment_state(stub, RUN)
        assert standing is not None and standing.is_retired(1) and standing.prev_digest == assignment_digest(active)
        # a later adoption of the withdrawn block must carry a term >= the directive floor (client-side promote_block)
        activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=300)
        later = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=400,
                                       node_layout=LAYOUT, term_floor=4)
        assert later["won"]
        _, standing = read_assignment_state(stub, RUN)
        assert min(standing.term_of(s) for s in standing.block_slots(2)) >= 4 and standing.node_of(2) == 6
    finally:
        relays.close()


def test_withdraw_refusals_never_touch_a_live_pending(tmp_path):
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        # nothing pending at all
        code, detail = _refusal(lambda: withdraw_pending_assignment(
            stub, RUN, digest="0" * 64,
            directive={"schema": "promotion_retry:1", "against_digest": "0" * 64, "checkpoint_slot": 2, "term_floor": 4, "node": 5}))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith("withdraw_no_pending")
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=2, activation_step=100, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=100)
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT)
        digest = out["candidate_digest"]
        good = {"schema": "promotion_retry:1", "against_digest": digest, "checkpoint_slot": 2, "term_floor": 4, "node": 5, "step": 200}
        # no retry head at the authority: the abandonment is unattested -> refused, pending untouched
        code, detail = _refusal(lambda: withdraw_pending_assignment(stub, RUN, digest=digest, directive=good))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith("withdraw_directive_unattested")
        _, standing = read_assignment_state(stub, RUN)
        assert standing is not None and assignment_digest(standing) == digest
        _put_head(stub, "promotion_retry:slot=2", dict(good, writer_term=4))
        # a directive naming another node / slot / a term floor not above the block's term
        for bad, why in ((dict(good, node=6), "node"), (dict(good, checkpoint_slot=1), "checkpoint_slot"),
                         (dict(good, term_floor=1), "term_floor")):
            code, detail = _refusal(lambda: withdraw_pending_assignment(stub, RUN, digest=digest, directive=bad))
            assert code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith("withdraw_directive_invalid") and why in detail, detail
        # a directive whose term floor differs from the attested head is not the adopter's abandonment
        code, detail = _refusal(lambda: withdraw_pending_assignment(stub, RUN, digest=digest, directive=dict(good, term_floor=9)))
        assert detail.startswith("withdraw_directive_unattested")
        # the standing PENDING is another digest than the one to withdraw
        other = promote_block(retire_block(identity_assignment(run_id=RUN, generation="g", owner_modulus=MODULUS, node_span=SPAN),
                                           checkpoint_slot=2, activation_step=100), checkpoint_slot=2, new_physical_node=7, activation_step=200)
        code, detail = _refusal(lambda: withdraw_pending_assignment(
            stub, RUN, digest=assignment_digest(other), directive=dict(good, against_digest=assignment_digest(other), node=7)))
        assert detail.startswith("withdraw_digest_mismatch")
        # the client refuses a mismatched document before any RPC
        with pytest.raises(ValueError, match="another digest"):
            withdraw_pending_assignment(stub, RUN, digest=digest, directive=dict(good, against_digest="f" * 64))
        _, standing = read_assignment_state(stub, RUN)
        assert standing is not None and assignment_digest(standing) == digest                  # untouched throughout
        assert relays.servicers[0].store.load_assignment_withdrawals(RUN) == []
        # a RETIREMENT pending (moves no block) is never withdrawable
        withdraw_pending_assignment(stub, RUN, digest=digest, directive=good)                 # clear the way
        retire2 = propose_block_retirement(stub, RUN, checkpoint_slot=1, activation_step=300, generation="g",
                                           owner_modulus=MODULUS, node_span=SPAN)
        _put_head(stub, "promotion_retry:slot=1", {"schema": "promotion_retry:1", "against_digest": retire2["candidate_digest"],
                                                   "checkpoint_slot": 1, "term_floor": 4, "node": 1, "writer_term": 4})
        code, detail = _refusal(lambda: withdraw_pending_assignment(
            stub, RUN, digest=retire2["candidate_digest"],
            directive={"schema": "promotion_retry:1", "against_digest": retire2["candidate_digest"], "checkpoint_slot": 1, "term_floor": 4, "node": 1}))
        assert detail.startswith("withdraw_not_an_adoption")
    finally:
        relays.close()


def test_withdraw_reaches_every_mirror_and_old_clients_are_unaffected(tmp_path):
    """The forwarding relay applies the authority's decision to its own replica (the
    monotonic mirror install keeps a NEWER local pending on purpose, so a pull-through
    alone would serve the withdrawn record forever); a mirror that only pulls through
    later serves the authority's state too; a plain OwnerAssignment proposal (an old
    client) still takes the normal path."""
    relays = Relays(tmp_path, count=3)
    try:
        authority, mirror_a, mirror_b = relays.stubs
        pending, directive = _retire_and_burn(authority)
        digest = assignment_digest(pending)
        for stub in (mirror_a, mirror_b):                       # both mirrors replicate the burned pending
            _, standing = read_assignment_state(stub, RUN)
            assert standing is not None and assignment_digest(standing) == digest
        out = withdraw_pending_assignment(mirror_a, RUN, digest=digest, directive=directive)   # via a MIRROR: forwarded
        assert out["withdrawn"] is True
        for name, stub in (("authority", authority), ("mirror_a", mirror_a)):
            _, standing = read_assignment_state(stub, RUN)
            assert standing is None, name
        assert digest in relays.servicers[1].store.load_burned_assignments(RUN)        # the forwarding mirror burned it too
        # the other mirror still holds its replica until the withdrawal reaches it (the coordinator spreads it)
        _, standing = read_assignment_state(mirror_b, RUN)
        assert standing is not None and assignment_digest(standing) == digest
        spread = withdraw_pending_assignment(mirror_b, RUN, digest=digest, directive=directive)
        assert spread["withdrawn"] is True
        _, standing = read_assignment_state(mirror_b, RUN)
        assert standing is None
        # old-client path: a plain record proposal after the withdrawal behaves as before
        retire = propose_block_retirement(mirror_b, RUN, checkpoint_slot=1, activation_step=300, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        assert retire["won"]
        for stub in relays.stubs:
            _, standing = read_assignment_state(stub, RUN)
            assert standing is not None and standing.is_retired(1)
        # an unsupported document (a relay without the verb) is what an OLD relay answers: INVALID_ARGUMENT
        with pytest.raises(grpc.RpcError) as info:
            authority.ProposeAssignment(pb.AssignmentPropose(run_id=RUN, candidate_json=json.dumps({"schema": "assignment_withdraw:9"}),
                                                             prev_digest=digest), timeout=10)
        assert info.value.code() == grpc.StatusCode.INVALID_ARGUMENT and "assignment_invalid" in str(info.value.details())
    finally:
        relays.close()


def test_client_names_a_relay_without_the_verb(tmp_path):
    class _OldRelay:
        def ProposeAssignment(self, request, timeout=None):
            error = grpc.RpcError()
            error.code = lambda: grpc.StatusCode.INVALID_ARGUMENT
            error.details = lambda: "assignment_invalid:Expecting record"
            raise error

    with pytest.raises(PromotionRelayError, match="does not support assignment withdrawal"):
        withdraw_pending_assignment(_OldRelay(), RUN, digest="a" * 64,
                                    directive={"schema": "promotion_retry:1", "against_digest": "a" * 64, "checkpoint_slot": 2, "term_floor": 4, "node": 5})
    assert WITHDRAW_SCHEMA == "assignment_withdraw:1"


# ---- Review round 1 (2026-09-12) + the owner-full soak's relay findings -----------


def test_withdrawn_digest_cannot_be_replayed_and_the_floor_binds_old_clients(tmp_path):
    """After a withdrawal the row is gone: a replay of the burned record by an old client
    must be refused by name (assignment_burned_replay), and an adoption of the withdrawn
    block below the directive's term floor is refused at the relay -- the writer-term
    check does not rely on the coordinator choosing the term."""
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        pending, directive = _retire_and_burn(stub, term_floor=4)
        digest = assignment_digest(pending)
        withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)
        # replay of the burned record (an old client re-proposing what it saw)
        with pytest.raises(grpc.RpcError) as info:
            stub.ProposeAssignment(pb.AssignmentPropose(run_id=RUN, candidate_json=json.dumps(pending.to_json_dict()),
                                                        prev_digest=pending.prev_digest), timeout=10)
        assert info.value.code() == grpc.StatusCode.FAILED_PRECONDITION and "assignment_burned_replay" in str(info.value.details())
        _, standing = read_assignment_state(stub, RUN)
        assert standing is None
        # a different adopter at the block's next term (2 < floor 4) is refused; at the floor it stands
        code, detail = _refusal(lambda: propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6,
                                                               activation_step=300, node_layout=LAYOUT))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith("assignment_term_below_withdrawal_floor"), detail
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=300,
                                     node_layout=LAYOUT, term_floor=4)
        assert out["won"]
        _, standing = read_assignment_state(stub, RUN)
        assert standing.node_of(2) == 6 and min(standing.term_of(s) for s in standing.block_slots(2)) == 4
        # the floor binds only ADOPTIONS of the withdrawn block: a retirement of another block carries it over
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=1, activation_step=400, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        assert retire["won"]
        assert relays.servicers[0].store.load_withdrawal_floors(RUN) == {2: 4}
    finally:
        relays.close()


def test_withdrawing_a_chained_retry_frees_the_active_edge(tmp_path):
    """ACTIVE -> A (superseded by the retry) -> B (burned): withdrawing B must also delete
    the superseded A, or A keeps the UNIQUE (run, prev_digest = ACTIVE) edge and every
    later proposal from ACTIVE loses the CAS with no PENDING standing."""
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        store = relays.servicers[0].store
        first, _directive = _retire_and_burn(stub, adopter=5, term_floor=4)
        a_digest = assignment_digest(first)
        retry = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=200,
                                       node_layout=LAYOUT, retry_pending=True, term_floor=4)
        assert retry["won"]
        _, b = read_assignment_state(stub, RUN)
        b_digest = assignment_digest(b)
        assert b.prev_digest == a_digest and store.load_assignment_json_by_digest(RUN, a_digest)   # A superseded, still a row
        directive = {"schema": "promotion_retry:1", "against_digest": b_digest, "checkpoint_slot": 2, "term_floor": 7, "node": 6, "step": 200}
        _put_head(stub, "promotion_retry:slot=2", dict(directive, writer_term=7))
        out = withdraw_pending_assignment(stub, RUN, digest=b_digest, directive=directive)
        assert out["withdrawn"]
        audit = store.load_assignment_withdrawals(RUN)[-1]
        assert audit["digest"] == b_digest and [a["digest"] for a in audit["ancestors"]] == [a_digest]
        assert store.load_assignment_json_by_digest(RUN, a_digest) == "" and store.load_assignment_json_by_digest(RUN, b_digest) == ""
        assert {a_digest, b_digest} <= store.load_burned_assignments(RUN)
        # the edge is free: a proposal chained onto ACTIVE wins again
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=1, activation_step=300, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        assert retire["won"]
        # neither burned digest can be activated or chained onto
        with pytest.raises(grpc.RpcError):
            activate_adoption(stub, RUN, digest=b_digest, at_step=200)
        with pytest.raises(grpc.RpcError):
            propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=7, activation_step=300,
                                   node_layout=LAYOUT, retry_pending=True, term_floor=7)
    finally:
        relays.close()


def test_delayed_mirror_answer_never_resurrects_a_withdrawn_pending(tmp_path):
    """A mirror that already applied the withdrawal receives an assignment answer captured
    BEFORE it ({ACTIVE, PENDING D}): D is burned here and is never installed again; the
    same for a stale local pending under the monotonic keep rule."""
    relays = Relays(tmp_path, count=2)
    try:
        authority, mirror = relays.stubs
        pending, directive = _retire_and_burn(authority)
        digest = assignment_digest(pending)
        # the mirror captures the pre-withdrawal state
        active, standing = read_assignment_state(mirror, RUN)
        assert standing is not None and assignment_digest(standing) == digest
        stale = pb.AssignmentState(active_json=json.dumps(active.to_json_dict()), pending_json=json.dumps(pending.to_json_dict()))
        out = withdraw_pending_assignment(mirror, RUN, digest=digest, directive=directive)
        assert out["withdrawn"]
        _, standing = read_assignment_state(mirror, RUN)
        assert standing is None
        # the delayed answer arrives: the monotonic install drops the burned pending
        relays.servicers[1]._mirror_assignment_state(RUN, stale.active_json, stale.pending_json)
        _, standing = read_assignment_state(mirror, RUN)
        assert standing is None
        assert digest in relays.servicers[1].store.load_burned_assignments(RUN)
        # a stale LOCAL pending row under a burned digest (a mirror that mirrored the retry but
        # missed the withdrawal fan-out) is resolved on the next install instead of being kept
        relays.servicers[1].store.mirror_assignments(RUN, stale.active_json, stale.pending_json, time.time())
        _, standing = read_assignment_state(mirror, RUN)   # pull-through: the authority serves no pending
        assert standing is None
    finally:
        relays.close()


def test_withdraw_of_an_already_burned_digest_is_a_success_beside_another_pending(tmp_path):
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        pending, directive = _retire_and_burn(stub)
        digest = assignment_digest(pending)
        withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)
        later = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=300,
                                       node_layout=LAYOUT, term_floor=4)
        assert later["won"]
        again = withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)   # a mirror's replay
        assert again["withdrawn"] is True and again["standing_is_pending"] is False
        _, standing = read_assignment_state(stub, RUN)
        assert standing is not None and assignment_digest(standing) == later["candidate_digest"]   # untouched
    finally:
        relays.close()


def test_withdraw_proof_needs_a_retry_schema_head_and_audits_zero_ids(tmp_path):
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        store = relays.servicers[0].store
        # block 0 adopted by node 0's neighbour... use slot 0 / adopter 0 is impossible (0 holds it):
        # slot 0 retired, adopted by node 6, directive with node 6; then a zero-id audit via slot 0
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=0, activation_step=100, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=100)
        out = propose_block_adoption(stub, RUN, checkpoint_slot=0, new_physical_node=6, activation_step=200, node_layout=LAYOUT)
        digest = out["candidate_digest"]
        directive = {"schema": "promotion_retry:1", "against_digest": digest, "checkpoint_slot": 0, "term_floor": 4, "node": 6, "step": 0}
        # a head with the right fields but another schema is not the adopter's abandonment
        _put_head(stub, "promotion_retry:slot=0", dict(directive, schema="unrelated:999", writer_term=4))
        code, detail = _refusal(lambda: withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive))
        assert detail.startswith("withdraw_directive_unattested")
        _put_head(stub, "promotion_retry:slot=0", dict(directive, writer_term=4))
        assert withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)["withdrawn"]
        audit = store.load_assignment_withdrawals(RUN)[-1]
        assert audit["slot"] == 0 and audit["adopter"] == 6 and audit["term_floor"] == 4          # slot 0 recorded exactly
        assert store.load_withdrawal_floors(RUN) == {0: 4}
    finally:
        relays.close()


def test_drained_handoff_holder_stays_registrable_after_the_activation(tmp_path):
    """A cooperatively drained handoff holder demotes itself on the activation and
    re-registers as a LEARNER: the relay must not retire its composers (the owner-full
    soak's holder box died on ``composer_retired_by_promotion`` at its demotion). A dead
    owner's composers (no drained head) are still retired exactly as before."""
    from mesh.runtime.backbone.client import BackboneConnection, BackboneError

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        # the handoff of block 2 (composers 4, 5) by node 2 to node 5: the holder drained
        _put_head(stub, "holder_drained:slot=2", {"schema": "holder_drained:1", "node": 2, "slot": 2, "step": 200,
                                                   "digest": "x", "writer_term": 1, "warm_state": {}, "masters_included": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)
        store = relays.servicers[0].store
        assert not ({4, 5} & store.load_retired_members(RUN))
        learner = BackboneConnection(endpoint=relays.endpoints[0], run_id=RUN, composer_id=4, node_id=2, weight=0.0,
                                     region="r0", world_size=16)
        learner.register()                                             # accepted: the demoted holder lives on as a learner
        learner.close()
        # the FAILOVER of block 1 (composers 2, 3; node 1 dead, nothing drained): retired as before
        out = propose_block_adoption(stub, RUN, checkpoint_slot=1, new_physical_node=6, activation_step=300, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)
        assert {2, 3} <= store.load_retired_members(RUN)
        with pytest.raises(BackboneError, match="composer_retired_by_promotion"):   # the constructor registers
            BackboneConnection(endpoint=relays.endpoints[0], run_id=RUN, composer_id=2, node_id=1, weight=0.0,
                               region="r0", world_size=16)
        # a drained head naming ANOTHER node (a previous holder's handoff) never exempts the current one
        _put_head(stub, "holder_drained:slot=3", {"schema": "holder_drained:1", "node": 9, "slot": 3, "step": 300,
                                                   "digest": "y", "writer_term": 1, "warm_state": {}, "masters_included": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=3, new_physical_node=7, activation_step=400, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=400)
        assert {6, 7} <= store.load_retired_members(RUN)
    finally:
        relays.close()


# ---- Review round 2 (2026-09-12) ------------------------------------------------------


def test_cas_transaction_guards_burned_replay_and_floor_under_a_race(tmp_path):
    """The server's named refusals run before the store lock: a proposal validated before a
    concurrent withdrawal must still lose INSIDE the CAS transaction (a burned digest never
    stands again; an adoption below the withdrawal floor never lands)."""
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        store = relays.servicers[0].store
        pending, directive = _retire_and_burn(stub, term_floor=4)
        digest = assignment_digest(pending)
        withdraw_pending_assignment(stub, RUN, digest=digest, directive=directive)
        active, _ = read_assignment_state(stub, RUN)
        # the store-level CAS (what a racing proposal reaches after the server's checks passed)
        won, standing = store.propose_assignment(RUN, digest, pending.prev_digest, int(pending.revision),
                                                 json.dumps(pending.to_json_dict()), time.time())
        assert won is False and standing == json.dumps(active.to_json_dict())
        low = promote_block(active, checkpoint_slot=2, new_physical_node=6, activation_step=300, node_layout=LAYOUT)
        won, standing = store.propose_assignment(RUN, assignment_digest(low), low.prev_digest, int(low.revision),
                                                 json.dumps(low.to_json_dict()), time.time(), adoption_terms={2: 2})
        assert won is False
        _, still = read_assignment_state(stub, RUN)
        assert still is None
        ok = promote_block(active, checkpoint_slot=2, new_physical_node=6, activation_step=300, node_layout=LAYOUT, term_floor=4)
        won, _ = store.propose_assignment(RUN, assignment_digest(ok), ok.prev_digest, int(ok.revision),
                                          json.dumps(ok.to_json_dict()), time.time(), adoption_terms={2: 4})
        assert won is True
    finally:
        relays.close()


def test_mirror_holding_only_the_ancestor_clears_it_and_never_acknowledges_an_unapplied_withdrawal(tmp_path):
    """ACTIVE -> A -> B at the authority; a mirror that replicated A but never saw B: the
    withdrawal of B through that mirror resolves A locally (the authority no longer serves
    it) and the mirror acknowledges only once its replica is clean."""
    relays = Relays(tmp_path, count=2)
    try:
        authority, mirror = relays.stubs
        first, _ = _retire_and_burn(authority, adopter=5, term_floor=4)
        a_digest = assignment_digest(first)
        _, standing = read_assignment_state(mirror, RUN)                 # the mirror replicates A
        assert standing is not None and assignment_digest(standing) == a_digest
        retry = propose_block_adoption(authority, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=200,
                                       node_layout=LAYOUT, retry_pending=True, term_floor=4)
        _, b = read_assignment_state(authority, RUN)
        b_digest = assignment_digest(b)
        # the mirror still holds A (its monotonic install would keep it: same revision family)
        mirror_store = relays.servicers[1].store
        mirror_store.mirror_assignments(RUN, "", json.dumps(first.to_json_dict()), time.time())
        directive = {"schema": "promotion_retry:1", "against_digest": b_digest, "checkpoint_slot": 2, "term_floor": 7, "node": 6, "step": 200}
        _put_head(authority, "promotion_retry:slot=2", dict(directive, writer_term=7))
        out = withdraw_pending_assignment(mirror, RUN, digest=b_digest, directive=directive)
        assert out["withdrawn"] is True
        _, standing = read_assignment_state(mirror, RUN)
        assert standing is None
        assert a_digest in mirror_store.load_burned_assignments(RUN)       # resolved + burned locally
        for stub in relays.stubs:
            _, standing = read_assignment_state(stub, RUN)
            assert standing is None
    finally:
        relays.close()


def test_retirement_is_deferred_when_the_drained_head_lookup_fails(tmp_path):
    """A mirror that cannot reach the authority at activation time cannot tell a drained
    handoff from a death: it retires NOTHING for that block on that pass (the next mirror
    install re-evaluates) instead of retiring a cooperative holder on a transient RPC failure."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        original = servicer._drained_handoff_head
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)
        store = servicer.store
        assert not ({4, 5} & store.load_retired_members(RUN))              # deferred, not retired
        servicer._drained_handoff_head = original                             # the lookup works again: no head -> retire
        servicer._retire_outgoing_holders(RUN)
        assert {4, 5} <= store.load_retired_members(RUN)
        assert store.load_deferred_retirements(RUN) == []                     # judged: the durable unit is gone
    finally:
        relays.close()


def test_stale_or_abandoned_drains_never_exempt_a_later_failure(tmp_path):
    """The exemption is bound to the handoff's term window: a drain at an older term (a
    previous handoff the holder resumed ownership from) and a tombstoned (``abandoned``)
    drain never keep the composers of a later genuine failure registrable."""
    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        store = relays.servicers[0].store
        # block 2 goes 2 -> 5 (term 1) with a proper drain: exempt
        _put_head(stub, "holder_drained:slot=2", {"schema": "holder_drained:1", "node": 2, "slot": 2, "step": 100, "digest": "a",
                                                   "writer_term": 1, "warm_state": {}, "masters_included": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)
        assert not ({4, 5} & store.load_retired_members(RUN))
        # node 5 dies later: its block 2 fails over to node 6 at term 2 -- the OLD drain (term 1,
        # node 2) is out of the window and names another node: 10/11 retired like any dead owner
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=300, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)
        assert {10, 11} <= store.load_retired_members(RUN)
        # block 3: the holder drained (term 1) but the coordinator retracted and the holder
        # ABANDONED (tombstone at the same term); a later failover of node 3 retires 6/7
        _put_head(stub, "holder_drained:slot=3", {"schema": "holder_drained:1", "node": 3, "slot": 3, "step": 300, "digest": "b",
                                                   "writer_term": 1, "warm_state": {}, "masters_included": True, "abandoned": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=3, new_physical_node=7, activation_step=400, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=400)
        assert {6, 7} <= store.load_retired_members(RUN)
        # block 1: a drain at the block's next term exempts BOTH activations of the coordinator's
        # chain (the retirement at term 1 and the adoption at term 2)
        _put_head(stub, "holder_drained:slot=1", {"schema": "holder_drained:1", "node": 1, "slot": 1, "step": 400, "digest": "c",
                                                   "writer_term": 1, "warm_state": {}, "masters_included": True})
        retire = propose_block_retirement(stub, RUN, checkpoint_slot=1, activation_step=500, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=500)
        assert not ({2, 3} & store.load_retired_members(RUN))
        out = propose_block_adoption(stub, RUN, checkpoint_slot=1, new_physical_node=4, activation_step=600, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=600)
        assert not ({2, 3} & store.load_retired_members(RUN))
    finally:
        relays.close()



def test_mirror_that_never_saw_the_digest_still_records_the_burn(tmp_path):
    """A mirror that never replicated D (its pull-through lagged) still burns D when the
    withdrawal reaches it: a delayed pre-withdrawal answer carrying D can never install it."""
    relays = Relays(tmp_path, count=2)
    try:
        authority, mirror = relays.stubs
        pending, directive = _retire_and_burn(authority)
        digest = assignment_digest(pending)
        mirror_store = relays.servicers[1].store
        # the mirror holds only the ACTIVE retirement (never mirrored D)
        active, _ = read_assignment_state(authority, RUN)
        mirror_store.mirror_assignments(RUN, json.dumps(active.to_json_dict()), "", time.time())
        mirror_store.supersede_stale_pending(RUN, assignment_digest(active))
        out = withdraw_pending_assignment(mirror, RUN, digest=digest, directive=directive)
        assert out["withdrawn"] is True
        assert digest in mirror_store.load_burned_assignments(RUN)
        stale = pb.AssignmentState(active_json=json.dumps(active.to_json_dict()), pending_json=json.dumps(pending.to_json_dict()))
        relays.servicers[1]._mirror_assignment_state(RUN, stale.active_json, stale.pending_json)
        _, standing = read_assignment_state(mirror, RUN)
        assert standing is None
    finally:
        relays.close()


# ---- durable deferred retirement (Review round 4 #4) ------------------------------


def test_deferred_retirement_round_trips_the_store(tmp_path):
    """store.retire_deferred: keyed by (run, block, parent_node, new_term) so a block
    that moved twice while the lookup failed keeps both units -- even A -> B -> A -> C,
    where node A departs twice at different terms (the older unit must never be
    overwritten by, or overwrite, the newer); a replay never rewrites a standing unit;
    clearing is exact; the run scan lists only runs with standing units."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        assert store.load_deferred_retirements(RUN) == [] and store.load_deferred_retirement_runs() == []
        store.defer_retirement(RUN, 2, [5, 4], parent_node=2, new_term=1, now=10.0)
        store.defer_retirement(RUN, 2, [10, 11], parent_node=5, new_term=2, now=11.0)     # the same block, moved again
        store.defer_retirement(RUN, 2, [4, 5], parent_node=2, new_term=3, now=12.0)       # ... and back through node 2
        store.defer_retirement(RUN, 2, [4, 5], parent_node=2, new_term=1, now=99.0)       # replay: nothing rewritten
        store.defer_retirement(RUN, 2, [4, 5, 6], parent_node=2, new_term=1, now=99.0)    # a conflicting replay: ignored
        store.defer_retirement("other-run", 0, [0, 1], parent_node=0, new_term=1, now=12.0)
        units = store.load_deferred_retirements(RUN)
        assert [(u["block"], u["parent_node"], u["cids"], u["new_term"], u["created_at"]) for u in units] == [
            (2, 2, [4, 5], 1, 10.0), (2, 5, [10, 11], 2, 11.0), (2, 2, [4, 5], 3, 12.0)]
        assert store.load_deferred_retirement_runs() == ["other-run", RUN]
        assert store.clear_deferred_retirement(RUN, 2, 2, 1) is True
        assert store.clear_deferred_retirement(RUN, 2, 2, 1) is False                     # exact + idempotent
        assert [(u["block"], u["parent_node"], u["new_term"]) for u in store.load_deferred_retirements(RUN)] == [(2, 5, 2), (2, 2, 3)]
        assert store.clear_deferred_retirement(RUN, 2, 5, 2) is True and store.clear_deferred_retirement(RUN, 2, 2, 3) is True
        assert store.load_deferred_retirement_runs() == ["other-run"]
    finally:
        store.close()


def test_deferred_unit_outlives_a_failed_retirement_write(tmp_path):
    """The durable unit is cleared only AFTER its retirement rows are committed: a
    retirement write that fails (or a crash before it) leaves the unit standing for the
    next pass; the same current activation deferred once and judged on a later pass is
    retired exactly once (its merged unit never yields two verdicts)."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        store = servicer.store
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)
        assert [(u["block"], u["parent_node"], u["new_term"]) for u in store.load_deferred_retirements(RUN)] == [(2, 2, 1)]
        del servicer._drained_handoff_head                                                # the lookup works again: no head
        real_retire = store.retire_members
        calls = []

        def failing_retire(run_id, cids, reason, now, **verdict):
            calls.append(sorted(cids))
            raise RuntimeError("disk full")
        store.retire_members = failing_retire
        with pytest.raises(RuntimeError, match="disk full"):                              # the write fails (surfaced) ...
            servicer._retire_outgoing_holders(RUN)
        assert calls == [[4, 5]] and not ({4, 5} & store.load_retired_members(RUN))
        assert [(u["block"], u["parent_node"], u["new_term"]) for u in store.load_deferred_retirements(RUN)] == [(2, 2, 1)]   # ... the unit stands
        store.retire_members = real_retire
        servicer._retire_outgoing_holders(RUN)                                            # the next pass retires and clears
        assert {4, 5} <= store.load_retired_members(RUN) and store.load_deferred_retirements(RUN) == []
        servicer._retire_outgoing_holders(RUN)                                            # idempotent
        assert store.load_deferred_retirements(RUN) == [] and len(store.load_retired_members(RUN)) == 2
    finally:
        relays.close()


def test_deferred_retirement_survives_a_relay_restart(tmp_path):
    """Block 2 moves 2 -> 5 and then 5 -> 6 while the drained-head lookup FAILS: both
    outgoing composer sets are deferred (durably, with the parent/term of THEIR
    activation). The relay restarts on the same store: the sweeper's first pass
    re-evaluates the units -- no drain stands, so {4, 5} AND {10, 11} are retired --
    although the ACTIVE's parent comparison after the restart sees only the last move.
    Before the store, the RAM-only deferral vanished with the process and the
    composers stayed registrable forever."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        first = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                       generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=first["candidate_digest"], at_step=200)
        second = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=300, node_layout=LAYOUT,
                                        generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=second["candidate_digest"], at_step=300)
        store = servicer.store
        assert not ({4, 5, 10, 11} & store.load_retired_members(RUN))                  # deferred, not retired
        units = store.load_deferred_retirements(RUN)
        assert [(u["block"], u["parent_node"], u["cids"]) for u in units] == [(2, 2, [4, 5]), (2, 5, [10, 11])]
    finally:
        relays.close()
    # the restart: a new servicer over the SAME sqlite store (its lookup works: no head)
    relays = Relays(tmp_path)
    try:
        store = relays.servicers[0].store
        deadline = time.time() + 15.0
        while time.time() < deadline and not {4, 5, 10, 11} <= store.load_retired_members(RUN):
            time.sleep(0.1)
        assert {4, 5, 10, 11} <= store.load_retired_members(RUN)                         # the retire thread's first pass
        assert relays.servicers[0]._deferred_retire_thread.is_alive() and relays.servicers[0]._deferred_retire_thread.name == "backbone-deferred-retire"
        assert store.load_deferred_retirements(RUN) == [] and store.load_deferred_retirement_runs() == []
        reasons = store.load_retired_member_reasons(RUN)
        assert all(reasons[c] for c in (4, 5, 10, 11))
        # idempotent: a later pass has nothing to do and retires nothing new
        relays.servicers[0]._retry_deferred_retirements()
        assert {4, 5, 10, 11} <= store.load_retired_members(RUN) and len(store.load_retired_members(RUN)) == 4
    finally:
        relays.close()


def test_deferred_unit_keeps_a_cooperative_holder_registrable_after_the_restart(tmp_path):
    """The deferred unit carries the parent/term of ITS activation: after the restart the
    drained-handoff exemption is judged against them, so a holder whose drain head was
    unreachable at activation time is still kept registrable once the head is readable."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        # the drain stands at the authority (term 1 = the block's next term) but the lookup fails
        _put_head(stub, "holder_drained:slot=2", {"schema": "holder_drained:1", "node": 2, "slot": 2, "step": 100, "digest": "a",
                                                   "writer_term": 1, "warm_state": {}, "masters_included": True})
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)
        assert [(u["block"], u["parent_node"], u["new_term"]) for u in servicer.store.load_deferred_retirements(RUN)] == [(2, 2, 1)]
    finally:
        relays.close()
    relays = Relays(tmp_path)
    try:
        store = relays.servicers[0].store
        deadline = time.time() + 15.0
        while time.time() < deadline and store.load_deferred_retirements(RUN):
            time.sleep(0.1)
        assert store.load_deferred_retirements(RUN) == []                                # judged
        assert not ({4, 5} & store.load_retired_members(RUN))                            # exempt: cooperative holder
    finally:
        relays.close()


# ---- promotion heads never live on a mirror (Review round 4 #2) ---------------------


def test_mirror_never_stores_promotion_heads_and_serves_the_authority_live(tmp_path, monkeypatch):
    """Pins the invariant server.GetPromotionHeads relies on: a NON-authority relay never
    STORES a promotion head (puts, activations and withdrawals through it leave its table
    empty), so its answer is always the authority's LIVE head. An equal-term replacement
    (a retraction keeps the writer term) is therefore never shadowed by a stale mirror
    copy, whichever relay is read and in whatever order a client unions them. The
    activation part runs with the finality fence ON so the one direct store writer
    (_record_activation_finality, the ``assignment_activated:`` receipt) actually runs."""
    from mesh.runtime.promotion_relay import PromotionRelaySurface

    relays = Relays(tmp_path, count=2)
    try:
        authority, mirror = relays.stubs
        authority_store, mirror_store = relays.servicers[0].store, relays.servicers[1].store
        key = "promotion_intent:slot=2"
        live = {"schema": "promotion_intent:1", "mode": "handoff", "checkpoint_slot": 2, "adopter_node": 5, "holder_node": 2,
                "writer_term": 3, "requested_step": 200, "nonce": "n1"}
        _put_head(mirror, key, live)                                                     # written THROUGH the mirror
        assert mirror_store.load_promotion_heads(RUN) == []
        assert [k for k, _ in authority_store.load_promotion_heads(RUN)] == [key]
        read = mirror.GetPromotionHeads(pb.PromotionHeadQuery(run_id=RUN, keys=[key]), timeout=10)
        assert json.loads(read.items[0].record_json) == live
        # the authority replaces the head at the SAME term (a retraction keeps the writer term)
        withdrawn = dict(live, mode="withdrawn")
        _put_head(authority, key, withdrawn)
        for stub in (mirror, authority):
            read = stub.GetPromotionHeads(pb.PromotionHeadQuery(run_id=RUN, keys=[key]), timeout=10)
            assert json.loads(read.items[0].record_json) == withdrawn
        for order in ({"a": authority, "m": mirror}, {"m": mirror, "a": authority}):
            surface = PromotionRelaySurface(RUN, order)
            assert json.loads(surface.get_heads([key])[key]) == withdrawn
        assert mirror_store.load_promotion_heads(RUN) == []
        # an activation THROUGH the mirror with the finality fence ON (genesis finality: the
        # chain's first activation at step 0): the finality receipt lands on the authority only
        monkeypatch.setenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "1")
        out = propose_block_adoption(mirror, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=0, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(mirror, RUN, digest=out["candidate_digest"], at_step=0)
        monkeypatch.setenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "0")
        assert mirror_store.load_promotion_heads(RUN) == []
        activated = dict(authority_store.load_promotion_heads(RUN, ["assignment_activated:slot=2"]))
        assert json.loads(activated["assignment_activated:slot=2"])["kind"] == "genesis"
        assert json.loads(authority_store.load_promotion_heads(RUN, [key])[0][1]) == withdrawn   # untouched by the activation
        # a withdrawal applied on the mirror only DELETES heads (its table stays empty)
        _, pending = read_assignment_state(mirror, RUN)
        assert pending is None
        retire = propose_block_retirement(mirror, RUN, checkpoint_slot=3, activation_step=300, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(mirror, RUN, digest=retire["candidate_digest"], at_step=300)
        adopt = propose_block_adoption(mirror, RUN, checkpoint_slot=3, new_physical_node=6, activation_step=400, node_layout=LAYOUT)
        directive = {"schema": "promotion_retry:1", "against_digest": adopt["candidate_digest"], "checkpoint_slot": 3,
                     "term_floor": 4, "node": 6, "step": 400, "writer_term": 4}
        _put_head(mirror, "promotion_retry:slot=3", directive)
        assert withdraw_pending_assignment(mirror, RUN, digest=adopt["candidate_digest"], directive=directive)["withdrawn"] is True
        assert mirror_store.load_promotion_heads(RUN) == []
        assert [k for k, _ in authority_store.load_promotion_heads(RUN, ["promotion_retry:slot=3"])] == ["promotion_retry:slot=3"]
    finally:
        relays.close()


def test_superseded_departure_is_never_retired_and_a_live_holder_never_is(tmp_path):
    """A -> B -> A, cooperative, with A's first departure DEFERRED (lookup failed): B's
    later drain replaced A's head, so the deferred unit is judged against a head ABOVE
    its window -- unknowable, never retired on a guess -- and A, the ACTIVE holder again,
    is never retired whatever the unit says. The death variant A -> B -> C (A's departure
    deferred, B drains later) keeps A's composers registrable for the same reason: the
    lane fences, not membership, refuse a dead old holder by term."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        store = servicer.store
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)          # A(2) -> B(5), deferred
        assert [(u["block"], u["parent_node"], u["new_term"]) for u in store.load_deferred_retirements(RUN)] == [(2, 2, 1)]
        del servicer._drained_handoff_head
        _put_head(stub, "holder_drained:slot=2", {"schema": "holder_drained:1", "node": 5, "slot": 2, "step": 300, "digest": "b",
                                                   "writer_term": 2, "warm_state": {}, "masters_included": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=2, activation_step=300, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)          # B(5) -> A(2), B drained
        assert store.load_retired_members(RUN) == set()                                    # B exempt, A live + superseded
        assert store.load_deferred_retirements(RUN) == []                                  # the old unit is judged (gone)
        servicer._retire_outgoing_holders(RUN)                                             # a re-judgement changes nothing
        assert store.load_retired_members(RUN) == set()
        # death variant on block 3: A(3) -> B(6) deferred; B drains and hands to C(7)
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        out = propose_block_adoption(stub, RUN, checkpoint_slot=3, new_physical_node=6, activation_step=400, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=400)
        del servicer._drained_handoff_head
        _put_head(stub, "holder_drained:slot=3", {"schema": "holder_drained:1", "node": 6, "slot": 3, "step": 500, "digest": "c",
                                                   "writer_term": 2, "warm_state": {}, "masters_included": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=3, new_physical_node=7, activation_step=500, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=500)
        assert store.load_retired_members(RUN) == set() and store.load_deferred_retirements(RUN) == []
    finally:
        relays.close()


def test_deferral_write_failure_keeps_the_unit_in_ram_until_durable(tmp_path):
    """A failing durable write of a deferred unit keeps it in RAM: the next pass that
    cannot judge it re-writes it (durable once the store recovers), a pass that can
    judge it retires it -- and the sweeper re-evaluates RAM-only runs too. The
    obligation never vanishes just because another block activated in between."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        store = servicer.store
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        real_defer = store.defer_retirement

        def failing_defer(*a, **k):
            raise RuntimeError("disk full")
        store.defer_retirement = failing_defer
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)          # deferred, write FAILED
        assert store.load_deferred_retirements(RUN) == []
        assert servicer._deferred_ram()[RUN] == {(2, 2, 1): {4, 5}}
        assert [(u["block"], u["parent_node"], u["new_term"], u["cids"]) for u in servicer._deferred_retirements(RUN)] == [(2, 2, 1, [4, 5])]
        # another block activates while the write still fails: the RAM unit is re-judged
        # (still unknowable) and re-deferred, never dropped
        out = propose_block_adoption(stub, RUN, checkpoint_slot=3, new_physical_node=6, activation_step=300, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)
        assert servicer._deferred_ram()[RUN] == {(2, 2, 1): {4, 5}, (3, 3, 1): {6, 7}}
        store.defer_retirement = real_defer                                                # the store recovers ...
        servicer._retry_deferred_retirements()                                             # ... the sweeper sees the RAM run
        assert servicer._deferred_ram()[RUN] == {}
        assert sorted((u["block"], u["parent_node"], u["new_term"]) for u in store.load_deferred_retirements(RUN)) == [(2, 2, 1), (3, 3, 1)]
        del servicer._drained_handoff_head                                                 # the lookup works: no heads -> retire
        servicer._retry_deferred_retirements()
        assert {4, 5, 6, 7} <= store.load_retired_members(RUN) and store.load_deferred_retirements(RUN) == []
    finally:
        relays.close()


def test_abandoned_higher_term_tombstone_also_supersedes_an_older_departure(tmp_path):
    """A -> B cooperative with A's departure DEFERRED; B later drains at the next term,
    ABANDONS that handoff (tombstone at term 2), then dies and fails over to C. The
    tombstone erased A's drain evidence exactly like a live drain would: A's unit is
    unknowable (not retired, cleared) while B -- whose own head is the abandoned
    tombstone at its window's term -- is retired like any dead owner."""
    from mesh.runtime.backbone.server import BackboneServicer

    relays = Relays(tmp_path)
    try:
        stub = relays.authority
        servicer = relays.servicers[0]
        store = servicer.store
        servicer._drained_handoff_head = lambda run_id, block: BackboneServicer.DRAINED_HEAD_UNKNOWN
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT,
                                     generation="g", owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=200)          # A(2) -> B(5), deferred
        del servicer._drained_handoff_head
        _put_head(stub, "holder_drained:slot=2", {"schema": "holder_drained:1", "node": 5, "slot": 2, "step": 300, "digest": "b",
                                                   "writer_term": 2, "warm_state": {}, "masters_included": True, "abandoned": True})
        out = propose_block_adoption(stub, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=300, node_layout=LAYOUT)
        activate_adoption(stub, RUN, digest=out["candidate_digest"], at_step=300)          # B(5) died -> C(6)
        assert store.load_retired_members(RUN) == {10, 11}                                 # B retired, A kept
        assert store.load_deferred_retirements(RUN) == []
        servicer._retire_outgoing_holders(RUN)
        assert store.load_retired_members(RUN) == {10, 11}
    finally:
        relays.close()


def test_withdraw_replayed_on_a_mirror_after_the_activation_never_touches_the_active_record(tmp_path):
    """A withdrawal of D replayed on a MIRROR after the authority ACTIVATED D (a
    coordinator fan-out that outlived the attempt it was for) is a no-op: the
    authority refuses it (D is not a standing PENDING and was never burned), the
    mirror forwards BEFORE touching its replica, so D is neither deleted, blanked
    nor burned anywhere -- whether the mirror still holds D as its replicated
    PENDING (lagging) or already follows the activation."""
    relays = Relays(tmp_path, count=2)
    try:
        authority, mirror = relays.stubs
        pending, directive = _retire_and_burn(authority)
        digest = assignment_digest(pending)
        _, standing = read_assignment_state(mirror, RUN)            # the mirror replicates D as PENDING
        assert standing is not None and assignment_digest(standing) == digest
        activate_adoption(authority, RUN, digest=digest, at_step=200)
        active, standing = read_assignment_state(authority, RUN)
        assert standing is None and assignment_digest(active) == digest
        # (1) the mirror still holds D as a PENDING replica: the replay is refused upstream
        with pytest.raises(grpc.RpcError) as info:
            withdraw_pending_assignment(mirror, RUN, digest=digest, directive=directive)
        assert info.value.code() == grpc.StatusCode.FAILED_PRECONDITION and "withdraw_no_pending" in str(info.value.details())
        mirror_store = relays.servicers[1].store
        assert digest not in mirror_store.load_burned_assignments(RUN)
        assert mirror_store.load_assignment_withdrawals(RUN) == []
        for name, stub in (("authority", authority), ("mirror", mirror)):
            active, standing = read_assignment_state(stub, RUN)     # pull-through: the activation stands
            assert standing is None and active is not None and assignment_digest(active) == digest, name
        # (2) the mirror already follows the activation: the replay is still a no-op
        with pytest.raises(grpc.RpcError) as info:
            withdraw_pending_assignment(mirror, RUN, digest=digest, directive=directive)
        assert info.value.code() == grpc.StatusCode.FAILED_PRECONDITION and "withdraw_no_pending" in str(info.value.details())
        # a direct store replay on the mirror (a delayed fan-out worker) never touches an ACTIVE row
        assert mirror_store.withdraw_pending_assignment(RUN, digest, json.dumps(directive)) == {"withdrawn": False, "reason": "active"}
        for name, stub in (("authority", authority), ("mirror", mirror)):
            active, standing = read_assignment_state(stub, RUN)
            assert standing is None and assignment_digest(active) == digest and active.node_of(2) == 5, name
        assert digest not in relays.servicers[0].store.load_burned_assignments(RUN)
        assert digest not in mirror_store.load_burned_assignments(RUN)
        # the next transition of the fleet proceeds from D on every relay
        retire = propose_block_retirement(mirror, RUN, checkpoint_slot=1, activation_step=300, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        assert retire["won"]
        _, standing = read_assignment_state(authority, RUN)
        assert standing is not None and str(standing.prev_digest) == digest
    finally:
        relays.close()


# ---- 2026-09-23 slot-13 review: authoritative resolution + conditional abandonment ----

from mesh.runtime.promotion_relay import ResolveUnavailable, resolve_assignment  # noqa: E402


def _adopt_via(stub, *, slot=2, adopter=5, term_floor=0):
    retire = propose_block_retirement(stub, RUN, checkpoint_slot=slot, activation_step=100, generation="g",
                                      owner_modulus=MODULUS, node_span=SPAN)
    assert retire["won"]
    activate_adoption(stub, RUN, digest=retire["candidate_digest"], at_step=100)
    out = propose_block_adoption(stub, RUN, checkpoint_slot=slot, new_physical_node=adopter, activation_step=200,
                                 node_layout=LAYOUT, term_floor=term_floor)
    assert out["won"]
    return out["candidate_digest"]


def _self_abandon(digest, *, slot=2, adopter=5, term_floor=4):
    return {"schema": "promotion_retry:1", "against_digest": digest, "checkpoint_slot": slot,
            "term_floor": term_floor, "node": adopter, "step": 200}


def test_retry_activation_withdraw_race_across_mirrors(tmp_path):
    """The adopter's CONDITIONAL abandonment through a MIRROR: the authority withdraws
    the PENDING iff it is still PENDING (and writes the adopter's retry head itself),
    the mirror burns its replica, a late activation of the digest is refused with
    the authority's own FAILED_PRECONDITION (never an opaque UNKNOWN), a delayed
    pre-withdrawal answer never resurrects it -- and when the activation won the
    race first, the abandonment reports ACTIVE and changes nothing."""
    relays = Relays(tmp_path, count=2)
    try:
        auth, mirror = relays.authority, relays.stubs[1]
        digest = _adopt_via(mirror)
        _active, pending = read_assignment_state(mirror, RUN)
        assert pending is not None and assignment_digest(pending) == digest
        stale_pending_json = json.dumps(pending.to_json_dict())
        out = resolve_assignment(mirror, RUN, digest=digest, abandon=_self_abandon(digest), requested_by="node5")
        assert out["status"] == "burned" and out["abandoned"] is True
        assert read_assignment_state(auth, RUN)[1] is None
        assert read_assignment_state(mirror, RUN)[1] is None
        assert digest in relays.servicers[1].store.load_burned_assignments(RUN)
        head = json.loads({it.key: it.record_json for it in auth.GetPromotionHeads(
            pb.PromotionHeadQuery(run_id=RUN, keys=["promotion_retry:slot=2"]), timeout=10).items}["promotion_retry:slot=2"])
        assert head["against_digest"] == digest and head["node"] == 5 and head["writer_term"] == 4
        code, detail = _refusal(lambda: activate_adoption(mirror, RUN, digest=digest, at_step=200))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and "activate_refused" in detail
        active_json = relays.servicers[1].store.load_assignments(RUN)[0]
        relays.servicers[1]._mirror_assignment_state(RUN, active_json, stale_pending_json)
        assert read_assignment_state(mirror, RUN)[1] is None           # never resurrected
        assert resolve_assignment(mirror, RUN, digest=digest)["status"] == "burned"
        # the withdrawal floor binds the next adoption (term >= 4); the activation wins
        # the race against a later abandonment attempt: ACTIVE, nothing withdrawn
        nxt = propose_block_adoption(auth, RUN, checkpoint_slot=2, new_physical_node=6, activation_step=200,
                                     node_layout=LAYOUT, term_floor=4)
        assert nxt["won"]
        activate_adoption(mirror, RUN, digest=nxt["candidate_digest"], at_step=200)
        out = resolve_assignment(mirror, RUN, digest=nxt["candidate_digest"],
                                 abandon=_self_abandon(nxt["candidate_digest"], adopter=6, term_floor=5))
        assert out["status"] == "active" and out["abandoned"] is False
        active, pending = read_assignment_state(auth, RUN)
        assert pending is None and assignment_digest(active) == nxt["candidate_digest"]
        # the other mirror-visible fences follow the authority: no pending fence remains
        assert not relays.servicers[1]._pending_fenced_composers(RUN)
    finally:
        relays.close()


def test_retry_restart_and_mixed_version_forwarding(tmp_path, monkeypatch):
    """Typed refusals survive the mirror forward; an unknown proposal outcome is
    TOMBSTONED (a replayed old proposal then loses); the authority's answers survive
    its restart; an unreachable authority or an authority without the verb is never
    an answer (ResolveUnavailable: the caller retains its attempt)."""
    relays = Relays(tmp_path, count=2)
    try:
        auth, mirror = relays.authority, relays.stubs[1]
        # a TYPED authority refusal reaches the client through the mirror
        monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "1")
        retire = propose_block_retirement(mirror, RUN, checkpoint_slot=2, activation_step=100, generation="g",
                                          owner_modulus=MODULUS, node_span=SPAN)
        activate_adoption(mirror, RUN, digest=retire["candidate_digest"], at_step=100)
        code, detail = _refusal(lambda: propose_block_adoption(mirror, RUN, checkpoint_slot=2, new_physical_node=5,
                                                               activation_step=200, node_layout=LAYOUT))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and "adoption_evidence_missing" in detail
        monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "0")
        # an unknown outcome: the attempt is tombstoned, a late replay of it loses
        active, _ = read_assignment_state(auth, RUN)
        late = promote_block(active, checkpoint_slot=2, new_physical_node=5, activation_step=200, node_layout=LAYOUT)
        out = resolve_assignment(mirror, RUN, digest=assignment_digest(late), burn_if_absent=True)
        assert out["status"] == "absent" and out["tombstoned"]
        code, detail = _refusal(lambda: auth.ProposeAssignment(pb.AssignmentPropose(
            run_id=RUN, candidate_json=json.dumps(late.to_json_dict()), prev_digest=late.prev_digest), timeout=10))
        assert code == grpc.StatusCode.FAILED_PRECONDITION and "assignment_burned_replay" in detail
        # the authority restarts on its durable store: same answers
        config = relays.servicers[0].config
        relays.servicers[0].shutdown()
        relays.servers[0].stop(grace=0).wait()
        with pytest.raises(ResolveUnavailable):
            resolve_assignment(mirror, RUN, digest=assignment_digest(late), timeout_s=3.0)
        server, servicer = serve(config)
        relays.servers[0], relays.servicers[0] = server, servicer
        deadline = time.time() + 10
        while True:
            try:
                assert resolve_assignment(mirror, RUN, digest=assignment_digest(late))["status"] == "burned"
                break
            except ResolveUnavailable:
                if time.time() > deadline:
                    raise
                time.sleep(0.2)
        # an authority WITHOUT the verb (an old relay build) never answers: retained
        monkeypatch.setattr(type(servicer), "_parse_assignment_resolve", staticmethod(lambda _json: None))
        with pytest.raises(ResolveUnavailable, match="does not support"):
            resolve_assignment(mirror, RUN, digest=assignment_digest(late))
    finally:
        relays.close()
