"""A learner loads every checkpoint it writes: the router fragment's one-round-late capture.

On the kit (soak2) a learner that was stopped and started again refused its own newest local
checkpoint with ``trunk checkpoint pending version mismatch`` and ended. The state it had written:
a router fragment whose capture missed its round. The home may still admit such a capture in the
next round (the lag rule, base = current - 1), so the live learner keeps the pending offer across
the install of the version it missed (``router_pending_lagging``): from that install until the next
record or boundary the slot's version is the pending's plus one and the install has cleared the
window anchor. The restore demanded pending.version == slot.version and a window anchor.

Real TrunkLearner, real TrunkSyncer home, the scaffold of tests/runtime/test_router_avg.py.
"""
import random

import pytest
import torch

from mesh.runtime.checkpoint_save_guard import CheckpointCapacitySkip
from mesh.runtime.trunk_syncer.checkpoint import restore, snapshot
from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner, _Debit
from tests.runtime.test_router_avg import NAME, offer, setup, tick


class _Transport:
    head_value = None

    def head(self, fragment_id):
        return self.head_value


def _learner(param, layout):
    return TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0,
                        incarnation=1, is_owner=False, device="cpu", optimizer=None, transport=_Transport(), term=1,
                        cfg=LearnerConfig(H=24, require_adapter=False, auto_hydrate=False))


def _started_again(learner, param, layout):
    """What a restart does: a new learner over the checkpointed parameters, the trunk state restored."""
    payload = snapshot(learner)
    twin_param = torch.nn.Parameter(param.detach().clone())
    twin = _learner(twin_param, layout)
    restore(twin, payload)
    return twin, twin_param


def _lagging(monkeypatch, *, sent):
    """A learner whose router capture missed round 1 and is admitted into round 2; the learner has
    installed version 1. ``sent``: None = the offer is still queued; 'committed' = sent and its debit
    committed; 'inflight' = handed to the send lane, outcome not yet seen."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner = _learner(param, layout)
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    captured = param.detach().clone()
    built = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)
    env_a, packets_a, deltas, fresh_rt, debt_rt, per_class, raw_norms, e_norms = built
    if sent is not None:
        pend = slot.pending
        pend.debit = _Debit(pub=slot.pub, deltas=deltas, fresh_rt=fresh_rt, debt_rt=debt_rt, per_class=per_class,
                            raw_norms=raw_norms, e_norms=e_norms, pre_scale={}, leak_fires={}, forced={},
                            nbytes=sum(len(b) for b in packets_a.values()), carried_steps=0, carried_tokens=0,
                            envelope_steps=env_a.c_steps, envelope_tokens=env_a.c_tokens, clamped_tokens=0)
        pend.inflight = True
        if sent == "committed":
            with slot.lock:
                learner._apply_debit(slot, pend)
                pend.inflight = False
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    env, packets = offer(st, layout, 1, 4.)
    assert syncer.intake(env, packets, now=1.) == "admitted"
    rec1 = tick(syncer, 24.)[0]
    assert syncer.intake(env_a, packets_a, now=25.) == "admitted"
    env, packets = offer(st, layout, 1, 8., capture=2)
    assert syncer.intake(env, packets, now=26.) == "admitted"
    rec2 = tick(syncer, 48.)[0]
    assert any(r.node_id == 0 and r.disposition == "accepted" for r in rec2.contributors)
    mean2 = torch.stack([captured.reshape(-1), torch.full((8,), 8.)]).mean(0).bfloat16().float().reshape(4, 2)
    with torch.no_grad():
        param.add_(.125)
    assert learner._apply_record(slot, rec1, transport.blobs[rec1.blob_cid],
                                 expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    # the state of the refused checkpoint: version 1 installed, the capture of version 0 still pending
    assert slot.version == 1 and slot.pending is not None and slot.pending.version == 0
    assert slot.window_base is None and env_a.offer_id in slot.router_captures
    assert learner.metrics()["router_pending_lagging"] == 1
    return param, layout, transport, learner, rec2, mean2, env_a


def _finish(learner, param, transport, rec2):
    slot = learner._slots[0]
    with torch.no_grad():
        param.add_(.25)
    assert learner._apply_record(slot, rec2, transport.blobs[rec2.blob_cid],
                                 expect_version=1, expect_pub=slot.pub, expect_digest=slot.digest)
    learner.swap_installs(learner.poll_installs())
    return slot


@pytest.mark.parametrize("sent", [None, "committed"])
def test_a_checkpoint_taken_while_a_router_capture_lags_one_round_is_loaded(monkeypatch, sent):
    param, layout, transport, learner, rec2, mean2, env_a = _lagging(monkeypatch, sent=sent)
    twin, twin_param = _started_again(learner, param, layout)          # the parent: ValueError, pending version mismatch
    kept = twin._slots[0]
    assert kept.version == 1 and kept.pending is not None and kept.pending.offer_id == env_a.offer_id
    assert kept.pending.version == 0 and env_a.offer_id in kept.router_captures
    if sent is None:
        # still queued: the restored job encodes the capture against the capture's base, as the live one does
        assert kept.job is not None and kept.job.pending is kept.pending and kept.job.snapshot is kept.pending.snapshot
        live_env = learner._build_offer(learner._slots[0], learner._slots[0].pending, learner._slots[0].job,
                                        learner._slots[0].pub, learner._slots[0].e, pre_scale={}, forced={}, term=1)[0]
        twin_env = twin._build_offer(kept, kept.pending, kept.job, kept.pub, kept.e, pre_scale={}, forced={}, term=1)[0]
        assert (twin_env.version, twin_env.base_digest, twin_env.offer_id) == (live_env.version, live_env.base_digest, live_env.offer_id) == (0, env_a.base_digest, env_a.offer_id)
    else:
        assert kept.job is None and kept.pending.encoded
    # the record that names the late capture: both install the mean and keep every step of local work
    for box, weights in ((learner, param), (twin, twin_param)):
        slot = _finish(box, weights, transport, rec2)
        torch.testing.assert_close(weights, mean2 + .125 + .25)
        assert slot.version == 2 and slot.pending is None and not slot.router_captures
    assert torch.equal(param, twin_param) and torch.equal(learner._slots[0].pub, twin._slots[0].pub)


def test_a_lagging_capture_in_the_send_lane_is_dropped_at_the_restart_and_its_capture_kept(monkeypatch):
    """Handed to the send lane against the publication since replaced: the live learner's send commit
    drops the pending (pub_moved_drops) and the capture stays for the record that names it. A restart
    cannot know the outcome of the send: it does the same."""
    param, layout, transport, learner, rec2, mean2, env_a = _lagging(monkeypatch, sent="inflight")
    twin, twin_param = _started_again(learner, param, layout)
    kept = twin._slots[0]
    assert kept.pending is None and kept.job is None and env_a.offer_id in kept.router_captures
    assert twin.metrics()["restore_router_pending_dropped"] == 1
    slot = _finish(twin, twin_param, transport, rec2)
    torch.testing.assert_close(twin_param, mean2 + .125 + .25)
    assert slot.version == 2 and not slot.router_captures


def test_a_state_the_restore_refuses_is_not_written(monkeypatch):
    """The write side holds the restore's rules: a capture of a state it would refuse is skipped with
    its reason (the previous checkpoint stays the newest) instead of written and refused at the next start."""
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner = _learner(param, layout)
    for step in range(1, 25):
        learner.on_step_completed(step, 1)
    slot = learner._slots[0]
    slot.pending.version = 7                # no rule of the learner makes this state
    with pytest.raises(CheckpointCapacitySkip, match="trunk_snapshot_not_restorable:trunk checkpoint pending version mismatch"):
        snapshot(learner)
    assert learner.metrics()["checkpoint_capture_not_restorable"] == 1


@pytest.mark.parametrize("seed", range(12))
def test_every_checkpoint_of_a_random_run_is_loaded(monkeypatch, seed):
    """Steps, boundaries, late and timely offers, records applied late, installs: after every event the
    learner's checkpoint is written and loaded by a new learner."""
    rng = random.Random(seed)
    param, layout, st, transport, syncer = setup(monkeypatch, boxes=2)
    learner = _learner(param, layout)
    slot = learner._slots[0]
    st.pub = slot.pub.clone()
    st.digest = slot.digest
    now, step, records, applied, peer_capture, lag_seen, loads = 0., 0, [], 0, 0, 0, 0
    sent_offers = set()
    for _ in range(90):
        event = rng.choice(("steps", "steps", "send", "peer", "round", "apply", "apply", "work"))
        if event == "steps":
            for _i in range(rng.choice((6, 12, 24))):
                step += 1
                learner.on_step_completed(step, 1)
        elif event == "work":
            with torch.no_grad():
                param.add_(rng.choice((.125, .25, .5)))
        elif event == "send" and slot.pending is not None and slot.job is not None and slot.pending.offer_id not in sent_offers:
            env, packets = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
            sent_offers.add(env.offer_id)
            now += .5
            syncer.intake(env, packets, now=now)
        elif event == "peer":
            peer_capture += 1
            env, packets = offer(st, layout, 1, float(rng.choice((2, 4, 8))), capture=peer_capture)
            now += .5
            syncer.intake(env, packets, now=now)
        elif event == "round":
            now = (int(now // 24) + 1) * 24.
            records.extend(tick(syncer, now))
        elif event == "apply" and applied < len(records):
            record = records[applied]
            blob = transport.blobs.get(record.blob_cid) if record.blob_cid else None
            if learner._apply_record(slot, record, blob, expect_version=slot.version, expect_pub=slot.pub,
                                     expect_digest=slot.digest):
                learner.swap_installs(learner.poll_installs())
            applied += 1
        lag_seen += int(slot.pending is not None and slot.pending.version == slot.version - 1)
        twin, _twin_param = _started_again(learner, param, layout)
        loads += 1
        other = twin._slots[0]
        assert (other.version, other.digest) == (slot.version, slot.digest)
        assert (other.pending is None) == (slot.pending is None)
        assert set(other.router_captures) == set(slot.router_captures)
    assert loads == 90
    # the seeds together meet the lagging state (asserted over the whole parametrisation below)
    _LAG_SEEN.append(lag_seen)


_LAG_SEEN: list = []


def test_the_random_runs_met_the_lagging_state():
    assert len(_LAG_SEEN) == 12 and sum(1 for n in _LAG_SEEN if n) >= 3, _LAG_SEEN
