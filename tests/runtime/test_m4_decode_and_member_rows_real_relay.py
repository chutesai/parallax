"""The two halves of the first review's M4 that were shown only in process, over the real wire.

``test_m4_no_decode_before_auth_and_bounded_rejections.py`` writes its offers into the relay's
intake object in the test process and reads the syncer through an in-process transport;
``test_m4_refused_rows_real_relay.py`` moved the flood of non-members to the real relay. Here:

1. no decode before the sender is checked, with ``intake_decode_workers`` above 1: offers of non-members
   and of another run epoch uploaded through the real relay's submit RPC, pulled by the real home
   transport; the real decoder (instrumented, it still runs) is called for the two members only;
2. one member cannot fill a record with its own refusals: an admitted learner re-sends under 120 fragment
   generations through the submit RPC of a relay whose own per-learner limits are off (the home's bound
   must not depend on the relay's): at most 8 rows for it in the record.

Scene: tests/runtime/test_c4_withheld_envelope_real_relay.py (real relay servicer on a port, real
``RelaySyncerTransport``, real syncer; a run without trunk signatures, where the home decides).
"""
from __future__ import annotations

from mesh.runtime.trunk_syncer import merge as merge_mod
from mesh.runtime.trunk_syncer.syncer import TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_c4_withheld_envelope_real_relay import Scene


def _scene(tmp_path, monkeypatch, **loop):
    s = Scene(tmp_path, monkeypatch, skip_stale_pull=False, **loop)
    rec1 = s.round(0, (1, 2))
    assert {int(c.node_id) for c in rec1.contributors if c.disposition == ACCEPTED} == {1, 2}
    return s


def _close_round(s):
    s.syncer.tick(now=s.now[0])
    s.now[0] += 60.0
    recs = s.syncer.tick(now=s.now[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE, recs
    return recs[0]


def test_offers_refused_on_identity_are_not_decoded_when_the_decode_pool_is_on(tmp_path, monkeypatch):
    s = _scene(tmp_path, monkeypatch, intake_decode_workers=4)
    try:
        real = merge_mod.decode_class_packet
        decoded: list[int] = []

        def counting(data, view, *, cls_name=None, binding=None, **kw):
            decoded.append(int(binding.box_id) if binding is not None else -1)
            return real(data, view, cls_name=cls_name, binding=binding, **kw)

        monkeypatch.setattr(merge_mod, "decode_class_packet", counting)
        asked: list[int] = []

        def offer_auth(env, _packets):                     # the home's own offer check: sender 3 has no proof
            asked.append(int(env.node_id))
            return "missing_learner_proof" if int(env.node_id) == 3 else None

        s.syncer.offer_auth_guard = offer_auth
        s.offer(1, 1)
        s.offer(2, 1)
        s.offer(3, 1)
        for i in range(6):
            s.offer(500 + i, 1, seed=900 + i)                                   # nobody admitted these
        s.offer(2, 1, seed=930, run_epoch=9, fragment_generation=1, offer_id="other-epoch")
        rec = _close_round(s)
        assert sorted(set(decoded)) == [1, 2], f"decoded before the sender was checked: {sorted(set(decoded))}"
        assert asked.count(3) == 1 and asked.count(1) == 1, f"the offer check ran more than once per offer: {asked}"
        assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} == {1, 2}
        assert s.syncer.metrics["trunk_refused:not_member"] == 6
    finally:
        s.close()


def test_one_member_cannot_fill_the_record_with_its_own_refusals(tmp_path, monkeypatch):
    # a relay whose own per-learner limits do nothing (its operator turned them off, or it is not honest)
    monkeypatch.setenv("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", "0")
    monkeypatch.setenv("MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND", "0")
    s = _scene(tmp_path, monkeypatch)
    try:
        home = s.svc.trunk_home()
        assert (home.max_inc_per_learner_round, home.max_bytes_per_learner_round) == (0, 0)
        s.offer(1, 1)
        s.offer(2, 1)
        flood = 120
        for g in range(1, flood + 1):
            s.offer(3, 1, seed=2000 + g, fragment_generation=g, offer_id=f"n3-gen-{g}")
        rec = _close_round(s)
        rows_3 = [c for c in rec.contributors if int(c.node_id) == 3 and c.disposition != ACCEPTED]
        cap = 8                                               # the bound the M4 fix states for one member
        assert len(rows_3) <= cap < flood, f"{len(rows_3)} rows for one member in one record"
        assert getattr(TrunkSyncer, "MAX_REJECTED_ROWS_PER_NODE", cap) == cap
        assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} >= {1, 2}
        assert all(int(c.node_id) in (1, 2, 3) for c in rec.contributors)
        head = s.transport.head(s.fid)
        assert int(head[0]) == 2 and str(head[1]) == s.syncer.state(s.fid).digest   # the relay took the record
    finally:
        s.close()
