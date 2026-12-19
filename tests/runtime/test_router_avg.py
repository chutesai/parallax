from dataclasses import replace

import pytest
import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.trunk_syncer import router_avg as R
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.learner import FragmentLayout, LearnerConfig, TrunkLearner
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, cohort_from_record
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of
from tests.runtime.test_trunk_syncer_s1a import CoarseTransport

NAME = "layers.0.router.gate.weight"
BIAS = "layers.0.router.expert_bias"


def setup(monkeypatch, boxes=4, transport=None):
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    param = torch.nn.Parameter(torch.zeros(4, 2))
    layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME)], {NAME: param})
    views = class_views(layout)
    st = FragmentSyncState.genesis(0, torch.zeros(8, dtype=torch.bfloat16), classes=(R.FAMILY,), views=views)
    transport = transport or CoarseTransport(term=1)
    syncer = TrunkSyncer(states={0: st}, transport=transport, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
        roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(boxes)},
        throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(boxes)},
        views={0: views}, run_epoch=0,
        loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24.),
        clock=lambda: 0.)
    syncer.start(now=0.)
    return param, layout, st, transport, syncer


def offer(st, layout, node, value, *, base=None, digest=None, capture=1):
    kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version if base is None else base,
              node_id=node, incarnation=1, offer_id=f"{node}-{capture}-{st.version}")
    blob = R.encode(torch.full((8,), value), **kw, keys=list(layout.key_order))
    lane = LanePacket(R.FAMILY, abs(value) * 8**.5, 0., cid_of(blob), "", len(blob), 0)
    env = Envelope(**kw, c_tokens=24 * (node + 1), c_steps=24,
                   base_digest=st.digest if digest is None else digest, lanes=(lane,), fragment_generation=capture)
    return env, {(R.FAMILY, "fresh"): blob}


def tick(syncer, now):
    syncer._clock = lambda: now
    return syncer.tick(now=now)


def test_mean_quorum_lag_zero_and_replay(monkeypatch):
    _, layout, st, transport, syncer = setup(monkeypatch)
    genesis = st.digest
    assert tick(syncer, 24.) == []
    assert st.version == 0
    e, p = offer(st, layout, 0, 0.)
    assert syncer.intake(e, p, now=25.) == "admitted"
    assert tick(syncer, 48.) == []
    assert st.version == 0
    for node, value in ((0, 2.), (1, 4.)):
        e, p = offer(st, layout, node, value, capture=2)
        assert syncer.intake(e, p, now=49.) == "admitted"
    records = tick(syncer, 72.)
    assert len(records) == 1 and st.version == 1
    assert torch.equal(st.pub, torch.full((8,), 3., dtype=torch.bfloat16))
    packets = {}
    for node, value, base, digest in ((0, 2., 0, genesis), (1, 4., 1, st.digest)):
        e, p = offer(st, layout, node, value, base=base, digest=digest, capture=3)
        assert syncer.intake(e, p, now=73.) == "admitted"
        assert syncer.intake(e, p, now=73.) == "duplicate"            # the same offer resent
        # A fresher boundary capture of the same node (higher generation) REPLACES
        # its admitted snapshot (one per node per round); one of the same
        # generation is a duplicate slot.
        e2, p2 = offer(st, layout, node, value, base=base, digest=digest, capture=4)
        assert syncer.intake(e2, p2, now=73.) == "admitted"
        assert [a.env.offer_id for a in syncer._rounds[0].admitted.values() if a.env.node_id == node] == [e2.offer_id]
        packets[(e2.offer_id, R.FAMILY)] = (p2[(R.FAMILY, "fresh")], b"")
        e3, p3 = offer(st, layout, node, value + 1., base=base, digest=digest, capture=4)
        e3 = replace(e3, offer_id=e3.offer_id + "-again")
        assert syncer.intake(e3, p3, now=73.) == "duplicate_slot"
    rec = tick(syncer, 96.)[0]
    assert {r.offer_id: r.disposition for r in rec.contributors if r.disposition == "accepted"}.keys() == {k[0] for k in packets}
    assert st.version == 2  # unchanged means still acknowledge accepted snapshots
    cohort = cohort_from_record(rec, packets)
    assert torch.equal(R.mean(cohort, class_views(layout)[R.FAMILY]), st.pub)
    assert syncer.snapshot()["router_avg.empty_rounds"] == 1


def test_capture_install_preserves_delta_and_moments(monkeypatch):
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    class Transport:
        def head(self, fragment_id):
            return None
    opt = torch.optim.AdamW([param], lr=3e-4)
    param.grad = torch.ones_like(param)
    opt.step()
    moments = {k: v.clone() for k, v in opt.state[param].items() if torch.is_tensor(v)}
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=opt, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, require_adapter=True, auto_hydrate=False))
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    job = slot.job
    built = learner._build_offer(slot, slot.pending, job, slot.pub, slot.e,
                                 pre_scale={}, forced={}, term=1)
    env, packets = built[:2]
    # Shared genesis, then divergent local updates.
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec = tick(syncer, 24.)[0]
    old = param.detach().clone()
    with torch.no_grad():
        param.add_(.125)
    assert learner._apply_record(slot, rec, transport.blobs[rec.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, old.bfloat16().float() + .125)
    for k, value in moments.items():
        assert torch.equal(opt.state[param][k], value)


def test_codec_rejects_nonfinite_and_bad_length():
    with pytest.raises(ValueError):
        R.encode(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        R.decode(R.encode(torch.zeros(4))[:-1])


def test_flag_off_retains_legacy_class(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_ROUTER_FAMILY", raising=False)
    layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME)], {NAME: torch.zeros(4, 2)}, sensitive_names=[NAME])
    assert layout.class_of(NAME) == "avg"
    # The balancing bias is a family member only when the family is on.
    layout = FragmentLayout.from_views(0, [TensorFragmentView(BIAS)], {BIAS: torch.zeros(4)})
    assert layout.class_of(BIAS) == "rda"
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    assert layout.class_of(BIAS) == "router_avg" and R.family_name(BIAS) and R.bias_name(BIAS) and not R.gate_name(BIAS)


def test_family_round_trip_carries_the_balancing_bias(monkeypatch):
    """design ruling 2026-09-19 18:50Z: the per-expert bias rides the family with
    the gates -- equal-box mean every round, installed with the anchor-move rule
    (the post-capture boundary nudge survives on top of the mean), no optimizer."""
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    gate = torch.nn.Parameter(torch.zeros(4, 2))
    bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    params = {NAME: gate, BIAS: bias}
    layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME), TensorFragmentView(BIAS)], params)
    assert layout.router and layout.keys_of_class("router_avg") == layout.key_order and BIAS in layout.key_order
    views = class_views(layout)
    st = FragmentSyncState.genesis(0, torch.zeros(layout.numel, dtype=torch.bfloat16), classes=(R.FAMILY,), views=views)
    transport = CoarseTransport(term=1)
    syncer = TrunkSyncer(states={0: st}, transport=transport, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
        roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(2)},
        throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(2)},
        views={0: views}, run_epoch=0,
        loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24.), clock=lambda: 0.)
    syncer.start(now=0.)

    class Transport:
        def head(self, fragment_id):
            return None
    opt = torch.optim.AdamW([gate], lr=3e-4)          # the bias has no optimizer partition
    learner = TrunkLearner(fragments=[list(layout.views)], params=params, node_id=0, incarnation=1, is_owner=False,
        device="cpu", optimizer=opt, transport=Transport(), term=1, cfg=LearnerConfig(H=24, auto_hydrate=False))
    with torch.no_grad():
        gate.fill_(2.)
        bias.copy_(torch.tensor([1., -1., .5, 0.]))
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    env_a, packets_a = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
    meta, values = R.decode(packets_a[(R.FAMILY, "fresh")])
    assert meta["keys"] == list(layout.key_order)
    assert torch.equal(layout.named(values)[BIAS].float(), torch.tensor([1., -1., .5, 0.]))
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    assert syncer.intake(env_a, packets_a, now=1.) == "admitted"
    # Box 1: gates 4, bias (3, 1, .5, -2) at the same base.
    other = layout.flatten({NAME: torch.full((4, 2), 4.), BIAS: torch.tensor([3., 1., .5, -2.])}, dtype=torch.bfloat16)
    kw = dict(run_epoch=0, term=1, fragment_id=0, version=0, node_id=1, incarnation=1, offer_id="1-1-0")
    blob = R.encode(other, **kw, keys=list(layout.key_order))
    lane = LanePacket(R.FAMILY, float(other.float().norm()), 0., cid_of(blob), "", len(blob), 0)
    env = Envelope(**kw, c_tokens=48, c_steps=24, base_digest=st.digest, lanes=(lane,), fragment_generation=1)
    assert syncer.intake(env, {(R.FAMILY, "fresh"): blob}, now=2.) == "admitted"
    rec = tick(syncer, 24.)[0]
    published = layout.named(st.pub)
    assert torch.equal(published[NAME].float(), torch.full((4, 2), 3.))
    assert torch.equal(published[BIAS].float(), torch.tensor([2., 0., .5, -1.]))   # equal-box mean, fp32 exact in bf16
    with torch.no_grad():
        bias.sub_(1e-3 * torch.tensor([1., -1., 0., 0.]))   # the round's boundary nudge, after the capture
        gate.add_(.125)
    assert learner._apply_record(slot, rec, transport.blobs[rec.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(gate, torch.full((4, 2), 3.) + .125)
    torch.testing.assert_close(bias, torch.tensor([2., 0., .5, -1.]) - 1e-3 * torch.tensor([1., -1., 0., 0.]))
    assert bias.dtype == torch.float32 and not bias.requires_grad


def test_late_box_hydrates_mean_preserving_moments(monkeypatch):
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    opt = torch.optim.AdamW([param], lr=3e-4)
    param.grad = torch.ones_like(param)
    opt.step()
    moments = {k: v.clone() for k, v in opt.state[param].items() if torch.is_tensor(v)}
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec = tick(syncer, 24.)[0]

    class Transport:
        def head(self, fragment_id):
            return rec.version, rec.digest

        def fetch_absolute(self, fragment_id, version):
            return 0, torch.zeros(8, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()

        def poll_records(self, fragment_id, version):
            return [(rec, transport.blobs[rec.blob_cid])] if version < rec.version else []

    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=opt, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, auto_hydrate=False))
    learner.request_hydrate([0])
    learner.run_hydrate([0])
    ready = learner.poll_installs()
    assert len(ready) == 1 and ready[0].kind == "hydrate"
    learner.swap_installs(ready)
    assert torch.equal(param, torch.full_like(param, 4.))
    for key, value in moments.items():
        assert torch.equal(opt.state[param][key], value)
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    assert learner._slots[0].pending.version == 1


def test_real_home_commits_one_version_old_snapshot(monkeypatch, tmp_path):
    from tests.runtime.test_trunk_syncer_s3 import Relays
    relays = Relays(tmp_path)
    try:
        _, layout, st, transport, syncer = setup(monkeypatch, boxes=2, transport=relays.syncer("a"))
        genesis = st.digest
        clients = [relays.learner("a", node_id=i) for i in range(2)]
        env, packets = offer(st, layout, 0, 2.)
        clients[0].send(env, packets)
        assert tick(syncer, 1.) == []
        assert tick(syncer, 24.)[0].version == 1
        env, packets = offer(st, layout, 1, 4., base=0, digest=genesis, capture=2)
        clients[1].send(env, packets)
        assert tick(syncer, 25.) == []
        records = tick(syncer, 48.)
        assert len(records) == 1 and records[0].version == 2
        assert torch.equal(st.pub, torch.full((8,), 4., dtype=torch.bfloat16))
        assert transport.version_state(0, 2)["outcome"] == "committed"
    finally:
        relays.close()


def test_one_round_late_snapshot_keeps_local_work_across_both_installs(monkeypatch):
    """S3 lag rule on the box: a capture admitted one round late (base = current-1)
    stays pending through the record it missed; each install re-applies exactly
    the work done since the capture (anchor-move), and AdamW moments survive."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)

    class Transport:
        def head(self, fragment_id):
            return None
    opt = torch.optim.AdamW([param], lr=3e-4)
    param.grad = torch.ones_like(param)
    opt.step()
    moments = {k: v.clone() for k, v in opt.state[param].items() if torch.is_tensor(v)}
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=opt, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, require_adapter=True, auto_hydrate=False))
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    captured = param.detach().clone()
    env_a, packets_a = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e,
                                            pre_scale={}, forced={}, term=1)[:2]
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    # Round 1 closes with box 1 alone; box 0's snapshot arrives late and is
    # admitted into round 2 against base 0 (= current - 1).
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec1 = tick(syncer, 24.)[0]
    assert syncer.intake(env_a, packets_a, now=25.) == "admitted"
    env, packets = offer(st, layout, 1, 8., capture=2)
    assert syncer.intake(env, packets, now=26.) == "admitted"
    rec2 = tick(syncer, 48.)[0]
    assert rec2.version == 2 and any(r.node_id == 0 and r.disposition == "accepted" for r in rec2.contributors)
    mean2 = torch.stack([captured.reshape(-1), torch.full((8,), 8.)]).mean(0).bfloat16().float().reshape(4, 2)
    assert torch.equal(layout.named(st.pub)[NAME].float(), mean2)

    with torch.no_grad():
        param.add_(.125)          # work after the capture, before the missed record
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    assert slot.pending is not None and slot.pending.offer_id == env_a.offer_id
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, torch.full_like(param, 4.) + .125)
    assert slot.pending is not None and env_a.offer_id in slot.router_captures
    with torch.no_grad():
        param.add_(.25)           # work between the two installs
    assert learner._apply_record(slot, rec2, transport.blobs[rec2.blob_cid],
        expect_version=1, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, mean2 + .125 + .25)
    assert slot.pending is None and not slot.router_captures and not slot.router_capture_versions
    for k, value in moments.items():
        assert torch.equal(opt.state[param][k], value)
    assert learner.metrics()["router_pending_lagging"] == 1


def test_late_box_installs_the_mean_over_local_work(monkeypatch):
    """A capture the home can no longer admit (base < current - 1) is late: the
    box installs the mean as published and rejoins from it."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)

    class Transport:
        def head(self, fragment_id):
            return None
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=None, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, require_adapter=False, auto_hydrate=False))
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec1 = tick(syncer, 24.)[0]
    env, packets = offer(st, layout, 1, 8., capture=2)
    assert syncer.intake(env, packets, now=25.) == "admitted"
    rec2 = tick(syncer, 48.)[0]
    with torch.no_grad():
        param.add_(.125)
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, torch.full_like(param, 4.) + .125)   # still admissible at base 0
    slot.pending.refused = True                                             # the relay refused it as late
    assert learner._apply_record(slot, rec2, transport.blobs[rec2.blob_cid],
        expect_version=1, expect_pub=slot.pub, expect_digest=slot.digest)
    assert slot.pending is None
    learner.swap_installs(learner.poll_installs())
    assert torch.equal(param, torch.full_like(param, 8.))
    assert not slot.router_captures


def test_offer_built_after_an_install_names_the_capture_base(monkeypatch):
    """Review r1 finding 1: a record applied and swapped between the boundary
    capture and the offer build must not move the offer's base; the home judges
    the (version, digest) pair of the CAPTURE under the lag rule."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)

    class Transport:
        def head(self, fragment_id):
            return None
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=None, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, require_adapter=False, auto_hydrate=False))
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    genesis = st.digest
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec1 = tick(syncer, 24.)[0]
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    assert slot.digest == rec1.digest != genesis and slot.pending is not None
    env_a, packets_a = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e,
                                            pre_scale={}, forced={}, term=1)[:2]
    assert (env_a.version, env_a.base_digest) == (0, genesis)
    assert syncer.intake(env_a, packets_a, now=25.) == "admitted"
    env, packets = offer(st, layout, 1, 8., capture=2)
    assert syncer.intake(env, packets, now=26.) == "admitted"
    rec2 = tick(syncer, 48.)[0]
    assert any(r.node_id == 0 and r.disposition == "accepted" for r in rec2.contributors)


def test_router_captures_are_bounded_without_records(monkeypatch):
    """Review r1 finding 2: rounds that publish nothing (sub-quorum, lost lease,
    relay outage) must not accumulate snapshots on the box."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)

    class Transport:
        def head(self, fragment_id):
            return None
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=None, transport=Transport(), term=1,
        cfg=LearnerConfig(H=24, require_adapter=False, auto_hydrate=False))
    slot = learner._slots[0]
    rounds = 7
    for step in range(1, 24 * rounds + 1):
        learner.on_step_completed(step, 1)
        assert len(slot.router_captures) <= 2
    assert len(slot.router_captures) == 2 and slot.pending.offer_id in slot.router_captures
    assert set(slot.router_capture_versions) == set(slot.router_captures)
    assert learner.metrics()["router_captures_dropped"] == rounds - 2


def _lag_learner(param, layout):
    class Transport:
        head_value = None

        def head(self, fragment_id):
            return self.head_value
    transport = Transport()
    learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
        incarnation=1, is_owner=False, device="cpu", optimizer=None, transport=transport, term=1,
        cfg=LearnerConfig(H=24, require_adapter=False, auto_hydrate=False))
    return learner, transport


def test_boundary_recaptures_and_both_snapshots_are_consumed(monkeypatch):
    """Review r2 #2: the boundary at capture+H fires before the missed record is
    applied. It re-captures a fresher snapshot B at the same base (generation+1);
    the home admits B into the next round under the lag rule; record r (naming
    A) installs mean + (theta - A) and moves B; record r+1 (naming B) installs
    mean + (theta - B'). Every step of local router work survives."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner, box_transport = _lag_learner(param, layout)
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    first = slot.pending
    captured_a = param.detach().clone()
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    genesis = st.digest
    env_a, packets_a = learner._build_offer(slot, first, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
    assert syncer.intake(env_a, packets_a, now=1.) == "admitted"
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=2.) == "admitted"
    rec1 = tick(syncer, 24.)[0]                    # round r: A accepted
    mean1 = torch.stack([captured_a.reshape(-1), torch.full((8,), 4.)]).mean(0).bfloat16().float().reshape(4, 2)
    box_transport.head_value = (rec1.version, rec1.digest)
    learner._check_head(slot)                     # head seen past the base, record not applied
    with torch.no_grad():
        param.add_(.125)                          # work between A and B
    for step in range(25, 49):
        learner.on_step_completed(step, 1)
    second = slot.pending
    assert second is not None and second is not first and second.version == 0
    assert second.fragment_generation == first.fragment_generation + 1
    assert learner.metrics()["router_recaptures"] == 1
    assert set(slot.router_captures) == {first.offer_id, second.offer_id}
    captured_b = param.detach().clone()
    env_b, packets_b = learner._build_offer(slot, second, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
    assert (env_b.version, env_b.base_digest) == (0, genesis)
    assert syncer.intake(env_b, packets_b, now=25.) == "admitted"   # lag rule: base = current-1
    with torch.no_grad():
        param.add_(.25)                           # work after B, before record r is applied
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    assert slot.pending is second                 # B stays pending: admissible, in flight
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, mean1 + .125 + .25)          # mean + (theta - A)
    assert set(slot.router_captures) == {second.offer_id}
    env, packets = offer(st, layout, 1, 8., capture=2)
    assert syncer.intake(env, packets, now=26.) == "admitted"
    rec2 = tick(syncer, 48.)[0]                    # round r+1: B accepted
    assert any(r.node_id == 0 and r.offer_id == second.offer_id and r.disposition == "accepted" for r in rec2.contributors)
    mean2 = torch.stack([captured_b.reshape(-1), torch.full((8,), 8.)]).mean(0).bfloat16().float().reshape(4, 2)
    with torch.no_grad():
        param.add_(.5)                            # work between the two installs
    assert learner._apply_record(slot, rec2, transport.blobs[rec2.blob_cid],
        expect_version=1, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    torch.testing.assert_close(param, mean2 + .25 + .5)           # mean + (theta - B'): work since B only
    assert slot.pending is None and not slot.router_captures
    for step in range(49, 73):
        learner.on_step_completed(step, 1)
    assert slot.pending is not None and slot.pending.version == 2


def test_boundary_blocked_by_a_staged_install_retries_next_step(monkeypatch):
    """Review r2 #1: a record staged during the boundary step blocks the capture;
    the router boundary retries every step, so the capture happens one step
    later at the installed version instead of a round later."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner, _ = _lag_learner(param, layout)
    slot = learner._slots[0]
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec1 = tick(syncer, 24.)[0]
    for step in range(1, 24):
        learner.on_step_completed(step, 1)
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.on_step_completed(24, 1)              # the boundary step: install staged, not swapped
    assert slot.pending is None and learner.metrics()["router_pending_awaits_record"] == 1
    learner.swap_installs(learner.poll_installs())
    learner.on_step_completed(25, 1)
    assert slot.pending is not None and slot.pending.version == 1 and slot.router_last_capture_step == 25
    assert learner.metrics().get("install_wait_skips", 0) == 0
    for step in range(26, 49):
        learner.on_step_completed(step, 1)
    assert slot.pending.step == 25                # the next boundary is H steps after the capture
    learner.on_step_completed(49, 1)
    assert slot.pending.step == 49


def test_record_rejected_row_drops_the_capture(monkeypatch):
    """Review r2 nit 5: a capture the record rejected (evicted by a fresher one)
    is dropped at the record, not one round later."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner, _ = _lag_learner(param, layout)
    slot = learner._slots[0]
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    first = slot.pending
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    env_a, packets_a = learner._build_offer(slot, first, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
    assert syncer.intake(env_a, packets_a, now=1.) == "admitted"
    for step in range(25, 49):
        learner.on_step_completed(step, 1)
    second = slot.pending
    env_b, packets_b = learner._build_offer(slot, second, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
    assert syncer.intake(env_b, packets_b, now=2.) == "admitted"   # fresher capture replaces A in the open round
    rec = tick(syncer, 24.)[0]
    rows = {r.offer_id: r.disposition for r in rec.contributors if r.node_id == 0}
    assert rows == {first.offer_id: "rejected:stale_generation", second.offer_id: "accepted"}
    assert learner._apply_record(slot, rec, transport.blobs[rec.blob_cid],
        expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    assert list(slot.router_captures) == [second.offer_id]
    assert learner.metrics()["router_captures_rejected"] == 1


def test_codec_round_trip_is_bit_exact():
    values = torch.randn(4096, generator=torch.Generator().manual_seed(9)).bfloat16()
    meta, decoded = R.decode(R.encode(values, fragment_id=3, keys=["k"]))
    assert torch.equal(decoded, values) and decoded.dtype == torch.bfloat16
    assert meta == {"fragment_id": 3, "keys": ["k"], "numel": 4096}


def test_router_lane_stats_are_displacements_from_pub(monkeypatch):
    _, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    with torch.no_grad():
        st.pub.fill_(5.)
    e, p = offer(st, layout, 0, 5.)
    assert syncer.intake(e, p, now=1.) == "admitted"
    stats = next(iter(syncer._rounds[0].admitted.values())).stats[R.FAMILY]
    assert stats["rms"] == 0. and stats["max_abs"] == 0. and stats["numel"] == 8


BETA = "layers.0.router.qb_beta"


def test_quantile_family_rides_fp32_on_the_wire_and_in_the_mean(monkeypatch):
    """r35: a router family that carries the committed quantile beta is fp32 end to end
    (bf16 ULP near zero exceeds one EMA step of the beta); adaptive-only families keep bf16."""
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    assert R.family_name(BETA) and R.beta_name(BETA) and R.beta_name("qb_beta.moe3")
    assert R.wire_dtype([NAME, BIAS]) is torch.bfloat16
    assert R.wire_dtype([NAME, BIAS, BETA]) is torch.float32
    fine = torch.tensor([1e-3, 1e-3 + 1e-6, -2.5e-4, 0.0])  # not representable in bf16
    kw = dict(run_epoch=0, term=1, fragment_id=0, version=0, node_id=1, incarnation=1, offer_id="1-1-0")
    meta, back = R.decode(R.encode(fine, **kw, keys=[NAME, BETA]))
    assert back.dtype is torch.float32 and torch.equal(back, fine) and meta["keys"] == [NAME, BETA]
    meta, coarse = R.decode(R.encode(fine, **kw, keys=[NAME, BIAS]))
    assert coarse.dtype is torch.bfloat16 and not torch.equal(coarse.float(), fine)
    with pytest.raises(ValueError):
        R.decode(R.encode(fine, **kw, keys=[NAME, BETA])[:-1])


def test_quantile_family_mean_keeps_fp32(monkeypatch):
    """The fleet mean of per-box committed betas stays fp32 (no bf16 round trip)."""
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    beta = torch.nn.Parameter(torch.zeros(8), requires_grad=False)
    layout = FragmentLayout.from_views(0, [TensorFragmentView(BETA)], {BETA: beta})
    view = class_views(layout)[R.FAMILY]
    st = FragmentSyncState.genesis(0, torch.zeros(8, dtype=torch.float32), classes=(R.FAMILY,), views=class_views(layout))
    kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, incarnation=1)
    envelopes, packets = [], {}
    for node, value in ((0, 1e-3), (1, 3e-3)):
        blob = R.encode(torch.full((8,), value), **kw, node_id=node, offer_id=f"{node}-1-0", keys=list(layout.key_order))
        lane = LanePacket(R.FAMILY, abs(value) * 8**.5, 0., cid_of(blob), "", len(blob), 0)
        envelopes.append(Envelope(**kw, node_id=node, offer_id=f"{node}-1-0", c_tokens=24, c_steps=24,
                                  base_digest=st.digest, lanes=(lane,), fragment_generation=1))
        packets[(f"{node}-1-0", R.FAMILY)] = (blob, b"")

    class _Cohort:
        version = st.version
    cohort = _Cohort(); cohort.envelopes = envelopes; cohort.packets = packets
    mean = R.mean(cohort, view)
    assert mean.dtype is torch.float32 and torch.allclose(mean, torch.full((8,), 2e-3))
