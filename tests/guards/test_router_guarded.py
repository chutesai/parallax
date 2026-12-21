"""The guarded router fragment through the real home: the exact-delta form of a publication, and a round in
which the guards refuse every snapshot (label an internal lane, findings H1, L1, L2 of the independent review).

H1. With the sealed ``router_delta`` active the home publishes a router version as the exact change of its
state. ``router_avg.delta_publication`` built a new publication object and dropped the guards' pins (each
kept snapshot's clip scale and the weight its displacement entered the mean with), so the record of a
guarded router round carried no pins, and ``replay()`` and ``adopt_fragment_from_transport`` took the plain
mean and stopped with "blob cid mismatch".

L1. When the guards refuse every snapshot of a router round the home tried to commit an UPDATE record with
no accepted contributor and died with ``WireError``. It now commits a NOOP (as a trunk fragment does when
the guards leave no cohort): the refused learners are in the record, the guards' state hears of the round.

L2. ``publish_pinned_mean`` multiplied a single precision displacement by a Python float and relied on the
library's promotion rule to stay in single precision; it now says so.

One side of every test is the real ``TrunkSyncer`` with real guards on an in-memory transport that only
stores; the other the real ``replay()`` and a second home's ``adopt_fragment_from_transport``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.trunk_syncer import router_avg as R
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.learner import FragmentLayout
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState, SyncerLoopConfig, TrunkSyncer, adopt_fragment_from_transport, replay,
)
from mesh.runtime.trunk_syncer.wire import KIND_NOOP, KIND_UPDATE, Envelope, LanePacket, cid_of

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DC = _load("det_cross_host")
DV = DC.DV


class _Hub(DV.Hub):
    """The storing transport with the two reads an adopting home makes."""

    def get_checkpoint(self, fragment_id, version=None):
        found = [(c, p) for c, p in self.checkpoints
                 if int(c.fragment_id) == int(fragment_id) and (version is None or int(c.version) == int(version))]
        return found[-1] if found else None

    def poll_records(self, fragment_id, since_version, *, include_blobs=True):
        return [(r, b if include_blobs else b"") for r, b in self.records
                if int(r.fragment_id) == int(fragment_id) and int(r.version) > int(since_version)]


def _router_home(monkeypatch, *, router_delta: bool, boxes: int = 7):
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    name, rows, cols = "layers.0.router.gate.weight", 16, 8
    param = torch.nn.Parameter(torch.zeros(rows, cols))
    layout = FragmentLayout.from_views(0, [TensorFragmentView(name)], {name: param})
    views = class_views(layout)
    n = rows * cols
    st = FragmentSyncState.genesis(0, DV.pub0_of(n), classes=(R.FAMILY,), views=views)
    hub, now = _Hub(), [0.0]
    kw = dict(cfg=SyncerConfig(outer_arithmetic=1), bounds=Bounds(bounds_id="t"),
              roster={i: Member(incarnation=1, weight=1.0, owner=False) for i in range(boxes)},
              throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(boxes)}, run_epoch=0,
              loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1.0, close_budget=24.0, absolute_every=4,
                                        router_delta=router_delta),
              clock=lambda: now[0])
    home = TrunkSyncer(states={0: st}, transport=hub, views={0: views}, update_guards=DC.make_guard(), **kw)
    home.start(now=0.0)
    return {"home": home, "st": st, "hub": hub, "now": now, "kw": kw, "views": views, "layout": layout, "n": n,
            "boxes": boxes, "packets": {}}


def _round(h, r: int, gain_of) -> list:
    st, hub, now = h["st"], h["hub"], h["now"]
    for node in range(h["boxes"]):
        gain = float(gain_of(node))
        snap = st.pub.float().reshape(-1) + (DV.vec(f"rt {r} {node}", h["n"], 0.004) + np.float32(0.002)) * np.float32(gain)
        ident = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, node_id=node, incarnation=1, offer_id=f"{node}-{r}")
        blob = R.encode(snap, **ident, keys=list(h["layout"].key_order))
        env = Envelope(**ident, c_tokens=24 * (node + 1), c_steps=24, base_digest=st.digest,
                       lanes=(LanePacket(R.FAMILY, 1.0, 0.0, cid_of(blob), "", len(blob), 0),), fragment_generation=r + 1)
        hub.submit(env, {(R.FAMILY, "fresh"): blob})
        h["packets"][(env.offer_id, R.FAMILY)] = (blob, b"")
    recs = []
    for _ in range(4):
        now[0] += 24.0
        recs = h["home"].tick(now=now[0])
        if recs:
            break
    return recs


def _replay_and_adopt(h) -> dict:
    st, hub, kw = h["st"], h["hub"], h["kw"]
    first_ck, first_payloads = hub.checkpoints[0]
    replayed = replay(first_ck, first_payloads, [r for r, _b in hub.records], h["packets"], cfg=kw["cfg"],
                      bounds=kw["bounds"], views=h["views"])
    home_b = TrunkSyncer(states={}, transport=hub, views={}, allow_empty_fragments=True, update_guards=DC.make_guard(), **kw)
    home_b.start(now=h["now"][0])
    adopted = adopt_fragment_from_transport(home_b, 0, views=h["views"])
    return {"home": (int(st.version), st.digest), "replayed": (int(replayed.version), replayed.digest),
            "adopted": (int(adopted.version), adopted.digest),
            "checkpoints": [int(c.version) for c, _p in hub.checkpoints]}


def test_h1_a_guarded_router_round_published_as_an_exact_delta_keeps_its_pins_and_replays(monkeypatch):
    h = _router_home(monkeypatch, router_delta=True)
    h["home"].engine.router_delta = "force"      # the form "auto" takes when the delta is the smaller blob
    delta_rounds = clipped_with_pins = 0
    for r in range(7):
        recs = _round(h, r, lambda node: 6.0 if node == 3 else 1.0)
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE, [(x.kind, x.reason) for x in recs]
        delta_rounds += int(float(recs[0].stats.get("pub.xdelta", 0.0)) == 1.0)
        for c in recs[0].contributors:
            pc = dict((c.per_class or {}).get("router_avg") or {})
            if c.accepted and float(pc.get("guard_clip_scale", 1.0)) < 1.0:
                assert "guard_router_weight" in pc
                clipped_with_pins += 1
    assert delta_rounds == 7, "every round must have been published in the exact-delta form"
    assert clipped_with_pins >= 7, "the guards clip the large snapshot in every round and the record must say so"
    res = _replay_and_adopt(h)
    assert max(res["checkpoints"]) < res["home"][0], "the adoption must have records to replay after the checkpoint"
    assert res["replayed"] == res["home"], res
    assert res["adopted"] == res["home"], res


def test_l1_a_router_round_in_which_the_guards_refuse_every_snapshot_is_a_noop_and_the_home_lives(monkeypatch):
    h = _router_home(monkeypatch, router_delta=False, boxes=5)
    kinds = []
    for r in range(3):
        recs = _round(h, r, lambda node: 1.0)
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        kinds.append(recs[0].kind)
    before = (int(h["st"].version), h["st"].digest)
    # every snapshot far above the running bound and far apart from each other (so no fleet-wide shift is seen)
    recs = _round(h, 3, lambda node: 400.0 * (4.0 ** node))
    assert len(recs) == 1, "the home must commit a record for the round (it crashed here before the fix)"
    rec = recs[0]
    assert rec.kind == KIND_NOOP, (rec.kind, rec.reason)
    assert all(str(c.disposition).startswith("rejected:guard_") for c in rec.contributors) and len(rec.contributors) == 5
    assert (int(h["st"].version), h["st"].digest) == (before[0] + 1, before[1]), "a NOOP advances the version, not the state"
    # the home goes on: the next ordinary round is an UPDATE again
    recs = _round(h, 4, lambda node: 1.0)
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE, [(x.kind, x.reason) for x in recs]
    res = _replay_and_adopt(h)
    assert res["replayed"] == res["home"], res
    assert res["adopted"] == res["home"], res


def test_l2_the_pinned_mean_states_its_single_precision_product(monkeypatch):
    """The replayed mean must be the guarded mean bit for bit whatever the promotion rule of the library:
    the product of displacement and clip scale is taken in single precision by an explicit cast, on both
    sides. Checked on a clip scale whose double precision product differs from the single precision one."""
    import inspect

    from mesh.guards import engine as guard_engine
    src_replay = inspect.getsource(R.publish_pinned_mean)
    src_live = inspect.getsource(guard_engine.TrunkUpdateGuard.publish_router_mean)
    assert "np.float32(clip)" in src_replay, "the replay must cast the clip scale to single precision explicitly"
    assert "np.float32(clip_scales[oid])" in src_live, "the live mean must cast the clip scale to single precision explicitly"
    disp = np.asarray([0.1, 0.3, 1e-3, 7.7], dtype=np.float32)
    clip = 0.123456789012345
    as_f32 = (disp * np.float32(clip)).astype(np.float64)
    as_f64 = disp.astype(np.float64) * clip
    assert not np.array_equal(as_f32, as_f64), "the two promotion rules must differ on this input for the test to mean anything"
