"""Review finding C2, the relay's part: the author's signed statement stays with the
stored offer in EVERY mode, so the home can verify the author end to end.

The home verifies the author's signature on every pulled offer (lane C's fix,
tests/runtime/test_c2_home_verifies_author.py).  The relay's
``TrunkSubmitEnvelope`` handed the verified statement to its intake only when the
learner tier or dynamic homes were sealed; in any other mode the stored envelope
carried no statement and a home that requires one refused every offer.

Trust model: a relay is trusted to be available, not to say who wrote an update.
What the relay stores is the author's own statement; the home checks it.

Real here: the real relay (``serve``) with its durable store and trunk home, the
relay's own trunk auth verifier in its required mode, the kit's learner signer
(``LearnerTrunkAuth``) and a client over a real port.
"""
from __future__ import annotations

import copy
import json
import socket
from types import SimpleNamespace

import grpc
import pytest

from mesh.control import open_admission as OA
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.trunk_home_map import home_map_binding
from mesh.wire import ids

RUN = "run-sec-c2-relay"


def _stored(row) -> dict:
    env = row["envelope"]
    return copy.deepcopy(env) if isinstance(env, dict) else json.loads(env)


@pytest.fixture()
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    # no learner tier, no dynamic homes: the mode in which the statement was dropped
    ro = {"run_id": RUN, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True}}
    svc.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
        close_store_when_idle=lambda store: store.close(),
    )
    try:
        yield SimpleNamespace(endpoint=ep, svc=svc)
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def _frame(nid: int) -> bytes:
    """A real offer frame that names this envelope (fragment 0, version 0, the node)."""
    import numpy as np

    from mesh.runtime.backbone import csrda_wire as wire

    bs, k, n_blocks = 64, 8, 2
    pkt = wire.Packet(sparse=True, k=k, values=np.ones((n_blocks, k), dtype=np.int8),
                      scales=np.ones(n_blocks, dtype=np.float32),
                      indices=np.tile(np.arange(0, 2 * k, 2, dtype=np.uint16), (n_blocks, 1)))
    key = wire.ContributionKey(numel=n_blocks * bs, n_blocks=n_blocks, lane=wire.LANE_NORMAL, fresh=pkt, debt=None)
    return wire.encode_contribution(wire.Contribution(
        fragment_id=0, boundary_index=1, box_id=int(nid), geometry_hash=1, semantic_hash=2, topology_digest=0,
        ref_hash=5, summary=np.arange(8, dtype=np.float32), block_size=bs, value_bits=4, keys=[key], applied_seq=0))


def _offer(endpoint: str, nid: int, offer_id: str):
    fresh = _frame(nid)
    env = {
        **home_map_binding(0, relays=[endpoint]), "run_epoch": 0, "term": 1, "fragment_id": 0, "version": 0,
        "base_digest": "0" * 32, "node_id": int(nid), "incarnation": 1, "offer_id": offer_id,
        "c_tokens": 4096, "c_steps": 1,
        "lanes": [{"cls": "rda", "fresh_cid": BlobStore.cid_of(fresh), "debt_cid": "", "fresh_bytes": len(fresh),
                   "debt_bytes": 0, "g_norm": 1.0, "e_norm": 0.1}],
    }
    return env, [("rda", "fresh", fresh)]


def test_the_relay_stores_the_authors_statement_without_the_learner_tier_or_dynamic_homes(relay):
    seed = b"\x21" * 32
    pub = OA.public_from_seed(seed)
    nid = TA.node_id_for_pubkey(pub)
    relay.svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(require_auth=True, admitted_nodes={nid: pub})
    signer = TA.LearnerTrunkAuth(run_id=RUN, participant_id=ids.participant_id(pub), node_id=nid, seed=seed, pubkey=pub)
    env, packets = _offer(relay.endpoint, nid, "offer-signed")
    with grpc.insecure_channel(relay.endpoint) as ch:
        ack = pb_grpc.BackboneStub(ch).TrunkSubmitEnvelope(
            th.envelope_frames(RUN, env, packets), timeout=20.0, metadata=signer.submit_metadata(env, packets))
    assert ack.accepted, ack.reason
    rows = relay.svc.trunk_home().pull_envelopes(RUN, {0: 0}, max_envelopes=10)
    stored = [_stored(r) for r in rows if _stored(r)["offer_id"] == "offer-signed"]
    assert len(stored) == 1
    kept = stored[0].get("_learner_auth")
    assert isinstance(kept, dict) and TA.NODE_AUTH_HEADER in kept, stored[0].keys()
    # it is the author's statement, byte for byte: the home verifies this, not the relay's word
    sent = dict((str(k).lower(), str(v)) for k, v in signer.submit_metadata(env, packets))
    assert json.loads(kept[TA.NODE_AUTH_HEADER])["pubkey_hex"] == pub.hex()
    assert json.loads(kept[TA.NODE_AUTH_HEADER])["node_id"] == json.loads(sent[TA.NODE_AUTH_HEADER])["node_id"]


def test_an_offer_that_came_without_a_statement_is_stored_exactly_as_before(relay):
    """Defaults (a relay whose verifier does not require signatures): nothing new in the stored envelope."""
    relay.svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(require_auth=False)
    env, packets = _offer(relay.endpoint, 42, "offer-unsigned")
    with grpc.insecure_channel(relay.endpoint) as ch:
        ack = pb_grpc.BackboneStub(ch).TrunkSubmitEnvelope(th.envelope_frames(RUN, env, packets), timeout=20.0)
    assert ack.accepted, ack.reason
    rows = relay.svc.trunk_home().pull_envelopes(RUN, {0: 0}, max_envelopes=10)
    stored = [_stored(r) for r in rows if _stored(r)["offer_id"] == "offer-unsigned"]
    assert len(stored) == 1 and "_learner_auth" not in stored[0]
    assert th.check_envelope(stored[0]) == th.check_envelope(env)
