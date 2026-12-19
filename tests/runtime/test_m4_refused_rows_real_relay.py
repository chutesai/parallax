"""The bound on refused rows of a record (first review, M4) over the real wire.

Second review, section 6 (stand-ins): ``test_m4_no_decode_before_auth_and_bounded_rejections.py``
writes its flood into the relay's intake object in process and reads the syncer through an in-process
transport. Here the flood comes the way a public sender's would: 700 offers from 700 node ids nobody
admitted, each uploaded through the real relay's submit RPC (a run without trunk signatures, where the
relay stores what it is sent and the home decides), pulled by the real home transport, judged by the
real syncer, and the record is published back through the relay, which must accept it.
"""
from __future__ import annotations

from mesh.runtime.trunk_syncer.syncer import TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_c4_withheld_envelope_real_relay import Scene, scene  # noqa: F401

FLOOD = 700


def test_flood_of_offers_from_non_members_adds_a_bounded_number_of_rows_to_the_published_record(scene):
    for i in range(FLOOD):
        scene.offer(10_000 + i, 1, seed=5000 + i)
    rec = scene.round(1, (1, 2))
    assert rec.kind == KIND_UPDATE
    assert scene.syncer.metrics["trunk_refused:not_member"] == FLOOD, "every refusal is still counted"
    rejected = [c for c in rec.contributors if c.disposition != ACCEPTED]
    cap = 256                                                  # the bound the M4 fix states for one record
    assert len(rejected) <= cap < FLOOD, f"{len(rejected)} rejected rows in one record from senders nobody admitted"
    assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} == {1, 2}
    assert getattr(TrunkSyncer, "MAX_UNAUTHENTICATED_REJECTED_ROWS", cap) == cap
    # the record the home signed off is the one the relay serves
    head = scene.transport.head(scene.fid)
    assert int(head[0]) == 2 and str(head[1]) == scene.syncer.state(scene.fid).digest
