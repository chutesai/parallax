"""Real production retry limit must not turn a WAN outage into a permanent stop."""
import pytest
from mesh.runtime.backbone.trunk_transport import TrunkTransportError, TrunkRefused
from mesh.runtime.trunk_syncer.syncer import _is_retryable_lease_transport_error
from tests.runtime.test_trunk_syncer_s1a import build, send


def test_running_home_survives_outage_beyond_retry_limit_with_bounded_polling():
    s,t,clock,_=build()
    assert s.loop_cfg.lease_reacquire_max==20
    s.start()
    for n in (1,2,3):send(s,t,n)
    first=s.tick()[0];head=s.head(0);original=t.lease;attempts=[]
    def unavailable(*args,**kwargs):
        attempts.append(clock.t)
        raise TrunkTransportError('lease: UNAVAILABLE: connection refused')
    t.lease=unavailable
    s._lose_lease('renew:lease: UNAVAILABLE: connection refused',clock.t)
    for second in range(1,406):
        clock.t=float(second)
        assert s.tick()==[]
        assert s.head(0)==head
        assert not s.snapshot()['lease_terminal']
    assert 20<len(attempts)<40  # outage spans more failures than the production cap
    assert all(b-a>=15 for a,b in zip(attempts[5:],attempts[6:]))
    assert s.metrics['trunk_lease_outage_s']>=400
    assert s.metrics['trunk_lease_transport_retry']==len(attempts)
    t.lease=original
    clock.t=425.
    s.tick()
    assert not s.lease_lost and not s.snapshot()['lease_terminal']
    assert s.metrics['trunk_lease_outage_s']==0 and s.metrics['trunk_lease_retry_in_s']==0
    assert s.head(0)==head
    for n in (1,2,3):send(s,t,n,version=first.version)
    rec=s.tick()[0]
    assert rec.version==first.version+1


@pytest.mark.parametrize('error',[
    TrunkTransportError('lease: PERMISSION_DENIED: no'),
    TrunkTransportError('lease: INTERNAL: malformed persisted state'),
    TrunkRefused('stale_term'),TrunkRefused('UNAVAILABLE'),
    ValueError('lease: UNAVAILABLE: malformed local object'),
])
def test_protocol_auth_and_state_failures_do_not_get_availability_retry(error):
    assert not _is_retryable_lease_transport_error(error)


def test_wrapped_actual_rpc_status_is_classified_without_parsing_detail():
    import grpc
    class Offline(grpc.RpcError):
        def code(self):return grpc.StatusCode.UNAVAILABLE
    try:
        try:raise Offline()
        except Offline as cause:raise TrunkTransportError('lease: arbitrary diagnostic')from cause
    except TrunkTransportError as error:
        assert _is_retryable_lease_transport_error(error)


def test_real_rpc_outage_exceeds_default_cap_and_discards_old_term_candidate(tmp_path):
    """Real gRPC UNAVAILABLE, durable relay restart, and a fresh UPDATE.

    Only the home loop's clock advances 405s synthetically. Network faults are
    real; the short relay lease actually expires in wall time. The stalled
    candidate must never leak into the restored publication or momentum.
    """
    import time
    import torch
    from mesh.runtime.canonical_root import Bounds
    from mesh.runtime.trunk_syncer.merge import SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import TrunkSyncer, FragmentSyncState
    from tests.runtime.test_trunk_syncer_s1a import (
        FakeClock, TinyGeometry, RUN_EPOCH, loop_cfg, roster_owners, throughput_for,
    )
    from tests.runtime.test_trunk_syncer_s3 import Relays

    relays = Relays(tmp_path, ('a',))
    try:
        fragment = relays.fragment_homed_at('a')
        transport = relays.syncer('a', holder_id=101, lease_ttl_s=3.,
                                 timeout_s=2., max_attempts=1, auto_renew=False)
        geom = TinyGeometry(fragment_id=fragment)
        rng = torch.Generator().manual_seed(711)
        pub0 = (torch.randn(geom.numel, generator=rng) * .1).bfloat16()
        cfg = SyncerConfig(memory_mode='candidate', block_size=128,
                           min_cohort=3, density_schedule='0:0.25')
        roster = roster_owners(1, 2, 3, learners=(4,))
        clock = FakeClock()
        state = FragmentSyncState.genesis(fragment, pub0, views=geom.views)
        syncer = TrunkSyncer(
            transport=transport, states={fragment: state}, roster=roster,
            throughput=throughput_for(roster), bounds=Bounds('outage', cumulative_window=4),
            run_epoch=RUN_EPOCH, loop_cfg=loop_cfg(absolute_every=8, close_budget='1000'),
            cfg=cfg, views={fragment: geom.views}, clock=clock,
            holder='test:real-outage', state_dir=str(tmp_path/'syncer'),
        )
        assert syncer.loop_cfg.lease_reacquire_max == 20
        term1 = syncer.start()
        boxes = {n: relays.learner('a', node_id=n) for n in roster}

        def offer(label, term):
            for node, box in boxes.items():
                env, packets = geom.envelope(node, syncer.head(fragment)[0],
                    syncer.head(fragment)[1], rng, term=term,
                    offer_id=f'{label}-{node}')
                box.send(env, packets)

        offer('first', term1)
        first = syncer.tick()[0]
        original_head = transport.head(fragment)
        original_state = state.digests()
        assert first.kind == 'UPDATE' and original_head == (1, first.digest)

        # Disconnect exactly after the next candidate is formed, before the
        # real atomic publish RPC. This leaves a genuine uncommitted candidate.
        publish = transport.publish
        def disconnect_before_publish(record, blob):
            relays.stop('a')
            transport.timeout_s = .1
            transport.publish = publish
            return publish(record, blob)
        transport.publish = disconnect_before_publish
        offer('abandoned', term1)
        assert syncer.tick() == []
        assert fragment in syncer._inflight
        old_record = syncer._inflight[fragment][0]
        assert old_record.term == term1 and old_record.version == 2
        assert state.digests() == original_state

        time.sleep(max(0., transport.lease_expires_at-time.time()) + .05)
        clock.t = 1.
        assert syncer.tick() == [] and syncer.lease_lost
        assert not syncer._inflight
        for second in range(2, 407):
            clock.t = float(second)
            assert syncer.tick() == []
            assert state.digests() == original_state
            assert not syncer.snapshot()['lease_terminal']
        retries = syncer.metrics['trunk_lease_transport_retry']
        assert 20 < retries < 40
        assert transport.metrics['rpc_errors:lease'] == retries
        assert syncer._lease_failures == 0

        relays.restart('a')  # same durable DB and port; no home process restart
        transport.timeout_s = 2.
        deadline = time.monotonic()+10.
        while time.monotonic() < deadline and syncer.lease_lost:
            clock.advance(16.)
            syncer.tick()
            if syncer.lease_lost:
                time.sleep(.1)
        assert not syncer.lease_lost and syncer.term == term1+1
        assert transport.head(fragment) == original_head
        assert state.digests() == original_state and not syncer._inflight
        # The durable relay deduplicates by incarnation/base version, not term.
        # A NOOP must first dispose of the abandoned windows; their absence
        # from this record gives learners full re-credit without applying the
        # uncommitted candidate. Do not fake a new learner incarnation here.
        round_clock = syncer.clock(fragment)
        clock.t = round_clock.opened_at + round_clock.period_s + 1.
        noop = syncer.tick()[0]
        assert noop.kind == 'NOOP' and noop.version == 2
        assert noop.term == term1+1 and not noop.contributors
        assert state.digests() == {**original_state, 'version': 2}
        offer('recovered', syncer.term)
        recovered = syncer.tick()[0]
        assert recovered.kind == 'UPDATE' and recovered.version == 3
        assert recovered.term == term1+1 and recovered.prev_digest == noop.digest
        assert all(c.offer_id.startswith('recovered-') for c in recovered.contributors)
        assert transport.head(fragment) == (3, recovered.digest)
        assert not syncer.snapshot()['lease_terminal']
    finally:
        relays.close()
