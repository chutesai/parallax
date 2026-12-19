"""A relay stores another relay's checkpoint only with a registered home's statement over it.

Second review, finding F1, the relay-to-relay leg for checkpoints. A home verifies every checkpoint
it reads (``test_h4_checkpoint_authenticity.py``), so a made-up checkpoint is never LOADED. But
an honest relay that copied a fragment from its peers (``sync_fragment_from_peers``, at takeover) or
pulled a checkpoint through from the home relay (``_pull_checkpoint``) stored whatever the peer
served, statement or not, as its newest checkpoint. One compromised relay could so plant a checkpoint
no home wrote on every honest relay: a home that then resumes through any of them is refused the
newest checkpoint everywhere (it falls back to a replay from genesis, or does not start), although
the honest relays had held an authentic one.

Now, where trunk signatures are required, a relay stores a peer's checkpoint only when the statement
that comes with it verifies against the registered home keys, by the function a home uses on what it
reads back (``trunk_auth.verify_stored_checkpoint_statement``). What it refuses it does not store;
the authentic checkpoint it already holds stays its newest.

Real components: two real relay servers with their durable stores (r0 is the home relay of fragment
0, r1 mirrors it), the real home transport with a real home key. The COMPROMISED RELAY is r0: a
separate actor rewrites what r0 has on its own disk. The home then reads through the honest r1.
"""
from __future__ import annotations

import json

import pytest

from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.canonical_root import canonical_json
from tests.runtime.test_h4_checkpoint_authenticity import (  # noqa: F401  (fixture)
    HOLDER_ID, RUN_ID, _DishonestRelay, _make_checkpoint, _put, _refused, _same, cluster,
)


def _seal_dynamic_homes(cluster) -> None:
    """The copy of a fragment from peer relays exists for runs that seal dynamic homes (a relay grants
    the peer mode only then, to a relay that signs its calls): seal it on both relays."""
    for svc in (cluster.svc0, cluster.svc1):
        svc.dyn_dispatcher.context.relay_runtime.ro["legacy_trunk_home"]["dynamic_homes"] = True
        svc.trunk_home()._dynamic_homes_enabled = True


def _home_through_the_mirror(cluster):
    return RelaySyncerTransport([cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth,
                                auto_renew=False)


def _compromised_relay_fabricates_a_newer_checkpoint(cluster, grant, version: int, statement_from: int | None):
    """r0 writes a checkpoint of its own at ``version``: other syncer state, and for a statement either
    none, or the home's genuine statement for the checkpoint at ``statement_from`` (which covers other
    bytes), or one it signs with its own relay key."""
    relay = _DishonestRelay(cluster.svc0)
    fake, payloads = _make_checkpoint(0, version=version, relays=cluster.relays, term=grant.term)
    payloads = dict(payloads, u=b"FABRICATED-STATE" * 16)
    fake["u_cid"] = BlobStore.cid_of(payloads["u"])
    fake = th.check_checkpoint(fake)
    manifest = [{"name": n, "cid": relay.store.blobs.put(d, durable=True), "nbytes": len(d)} for n, d in payloads.items()]
    if statement_from is None:
        statement = ""
    elif statement_from < 0:
        signer = ta.HomeTrunkAuth(run_id=RUN_ID, holder_id=HOLDER_ID, seed=cluster.relay0_seed, pubkey=cluster.relay0_pub)
        (_k, statement), = signer.content_metadata(
            "TrunkPutCheckpoint", ta.checkpoint_content_detail(fake, {m["name"]: m["cid"] for m in manifest}))
    else:
        statement = relay.row(0, statement_from)["content_auth"]
    relay.write(dict(relay.row(0, 3), version=version, checkpoint_json=canonical_json(fake).decode("utf-8"),
                     payloads_json=json.dumps(manifest, sort_keys=True, separators=(",", ":")), content_auth=statement))


@pytest.mark.parametrize("statement", ["none", "the_homes_statement_for_another_checkpoint", "signed_by_the_relay"])
def test_a_checkpoint_a_peer_relay_made_up_is_not_stored_at_takeover(cluster, statement):
    _seal_dynamic_homes(cluster)
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _put(cluster, 0, 3, grant.term)                 # authentic, replicated to the mirror
    assert cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3) is not None
    _compromised_relay_fabricates_a_newer_checkpoint(
        cluster, grant, 9, {"none": None, "the_homes_statement_for_another_checkpoint": 3, "signed_by_the_relay": -1}[statement])

    cluster.svc1.trunk_home().sync_fragment_from_peers(RUN_ID, 0)   # the honest relay copies the fragment from its peer

    planted = cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 9)
    home = _home_through_the_mirror(cluster)
    try:
        if planted is not None:     # the unfixed relay: say what the home meets on the honest relay
            text = _refused(home, 0)
            pytest.fail("the honest relay stored the checkpoint its peer made up as its newest; a home resuming "
                        f"through it is refused: {text}")
        # the honest relay kept the authentic checkpoint as its newest, and the home resumes from it
        newest = cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, None)
        assert int(newest["version"]) == 3
        got, got_payloads = home.get_checkpoint(0)
        assert _same(got, ckpt) and got_payloads["u"] == payloads["u"]
        assert home.metrics.get("checkpoints_verified", 0) == 1
        assert cluster.svc1.trunk_home().metrics.get("checkpoint_refused_not_authentic", 0) >= 1
    finally:
        home.close()


def test_a_checkpoint_edited_on_the_home_relay_is_not_pulled_through_by_a_mirror(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _put(cluster, 0, 3, grant.term)
    _DishonestRelay(cluster.svc1).delete(0, 3)                       # the mirror lost its replica (not an attack)
    _DishonestRelay(cluster.svc0).edit(0, 3, payloads={"u": b"POISONED-SYNCER-STATE" * 8})   # the home's statement stays

    pulled = cluster.svc1.trunk_home().get_checkpoint_manifest(RUN_ID, 0, 3)

    assert pulled is None, "the mirror pulled an edited checkpoint through and serves it"
    assert cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3) is None
    assert cluster.svc1.trunk_home().metrics.get("checkpoint_refused_not_authentic", 0) >= 1


def test_an_authentic_checkpoint_is_still_copied_from_a_peer(cluster):
    _seal_dynamic_homes(cluster)
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _put(cluster, 0, 3, grant.term)
    _DishonestRelay(cluster.svc1).delete(0, 3)                       # the mirror lost its replica
    cluster.svc1.trunk_home().sync_fragment_from_peers(RUN_ID, 0)
    row = cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3)
    assert row is not None and row.get("content_auth"), "an authentic checkpoint was not copied from the peer"
    home = _home_through_the_mirror(cluster)
    try:
        got, got_payloads = home.get_checkpoint(0, 3)
        assert _same(got, ckpt) and got_payloads["u"] == payloads["u"]
    finally:
        home.close()


def test_a_peer_checkpoint_of_a_lower_term_is_still_refused(cluster):
    """The term comparison of a checkpoint handed over by another relay is kept (it is now read
    without asking the seat gate): a checkpoint a registered home really signed, but at a term below
    the fragment's current one, is refused at the home relay (lease term) and at the mirror (head term)."""
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    assert int(grant.term) >= 1
    _put(cluster, 0, 3, grant.term)
    old, payloads = _make_checkpoint(0, version=5, relays=cluster.relays, term=int(grant.term) - 1)
    old = th.check_checkpoint(old)
    statement = cluster.home_auth.content_metadata(
        "TrunkPutCheckpoint", ta.checkpoint_content_detail(old, {n: BlobStore.cid_of(d) for n, d in payloads.items()}))
    home_relay = cluster.svc0.trunk_home()
    ack = home_relay.put_checkpoint(RUN_ID, old, payloads, replicate=False, from_peer=True, auth_md=statement)
    assert ack["accepted"] is False and ack["reason"] == "stale_term", ack
    assert cluster.svc0.store.trunk_checkpoint_get(RUN_ID, 0, 5) is None
    # the same checkpoint at the current term, with its own statement, is taken
    cur, cur_payloads = _make_checkpoint(0, version=5, relays=cluster.relays, term=int(grant.term))
    cur = th.check_checkpoint(cur)
    cur_statement = cluster.home_auth.content_metadata(
        "TrunkPutCheckpoint", ta.checkpoint_content_detail(cur, {n: BlobStore.cid_of(d) for n, d in cur_payloads.items()}))
    assert home_relay.put_checkpoint(RUN_ID, cur, cur_payloads, replicate=False, from_peer=True,
                                     auth_md=cur_statement)["accepted"] is True
