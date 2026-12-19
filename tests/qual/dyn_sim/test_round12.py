"""C-RC2-30: real pool traversal, attempt accounting and lifecycle provenance."""
import asyncio
import json
from types import SimpleNamespace

import grpc
import pytest

from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim import real_worker as W
from ops.qual.dyn_sim.fleet import listener_notice
from tests.qual.dyn_sim.test_round3 import _trainer, _Selector


@pytest.mark.parametrize('first', ['transport', D.RELAY_BUSY, D.RETRY_NOT_LEADER,
                                  D.RETRY_UNAVAILABLE, D.REFUSED_DEADLINE])
def test_c_rc2_30_standby_same_bytes_one_budget_every_attempt(monkeypatch, first):
    async def check():
        stats = dict(heartbeats_ok=0, heartbeats_fail=0, refusals={})
        trainer = _trainer(stats)
        trainer.selector = _Selector()
        trainer.selector.is_eligible = lambda p, now: True
        trainer._peer_addr = lambda peer: f'127.0.0.1:{peer[0]}'
        trainer.pending_heartbeat = pb.Rpc(body=b'same-signed-report')
        trainer._apply_fault = lambda: None
        calls = []
        class Stub:
            def __init__(self, channel):
                self.channel = channel
            async def Heartbeat(self, message, **kw):
                assert set(kw) == {'timeout'}  # no wait_for_ready
                calls.append((self.channel, message, kw['timeout']))
                if len(calls) == 1:
                    await asyncio.sleep(.01)
                    if first == 'transport':
                        raise grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, None, None, '', '')
                    return pb.StatusReply(status=int(first), retry_after_ms=1000)
                return pb.StatusReply(status=int(D.OK))
        async def channel(target):
            return target
        trainer.channels.aio_channel = channel
        monkeypatch.setattr(W.rpc, 'DynSessionStub', Stub)
        assert await trainer._heartbeat()
        assert [c[0] for c in calls] == ['127.0.0.1:17', '127.0.0.1:34']
        assert calls[0][1] is calls[1][1]
        assert 0 < calls[1][2] < calls[0][2] <= 10
        assert stats['heartbeats_ok'] == stats['heartbeats_fail'] == 1
        assert stats['heartbeats_delivered'] == 1
    asyncio.run(check())


def test_c_rc2_30_nonretryable_stops_and_ineligible_is_not_attempt(monkeypatch):
    async def check():
        trainer = _trainer(dict(heartbeats_ok=0, heartbeats_fail=0, refusals={}))
        trainer.selector = _Selector()
        trainer.selector.is_eligible = lambda peer, now: peer[0] != 17
        trainer._peer_addr = lambda peer: f'127.0.0.1:{peer[0]}'
        trainer.pending_heartbeat = pb.Rpc(body=b'signed')
        calls = []
        class Stub:
            def __init__(self, channel):
                pass
            async def Heartbeat(self, message, **kw):
                calls.append(message)
                return pb.StatusReply(status=int(D.REFUSED_REPLAY))
        monkeypatch.setattr(W.rpc, 'DynSessionStub', Stub)
        assert not await trainer._heartbeat()
        assert len(calls) == trainer.stats['heartbeats_fail'] == 1
        await trainer.channels.close()
    asyncio.run(check())


def test_c_rc2_30_listener_notice_binds_live_pid_and_generation(tmp_path):
    relay = SimpleNamespace(volume=tmp_path, pid=123)
    tmp_path = tmp_path / 'control-state'
    tmp_path.mkdir()
    diagnostic = dict(pid=123, process_generation='new')
    (tmp_path/'diagnostics.json').write_text(json.dumps(diagnostic))
    notice = dict(pid=123, process_generation='new', phase='back',
                  self_probe_unix_ns=10, published_unix_ns=11)
    path = tmp_path/'listener.json'
    path.write_text(json.dumps(notice))
    assert listener_notice(relay) == notice
    for changed in [dict(pid=99), dict(process_generation='old'),
                    dict(self_probe_unix_ns=None), dict(self_probe_unix_ns=12)]:
        path.write_text(json.dumps({**notice, **changed}))
        assert listener_notice(relay) is None
    path.write_text(json.dumps({**notice, 'phase':'down', 'self_probe_unix_ns':None}))
    assert listener_notice(relay)['phase'] == 'down'


def test_c_rc2_30_notice_does_not_cancel_admitted_heartbeat(monkeypatch):
    async def check():
        trainer = _trainer(dict(heartbeats_ok=0, heartbeats_fail=0, refusals={}))
        trainer.selector = _Selector()
        trainer._read_fault = lambda: dict(phase='down', addr='target', epoch=1)
        trainer._apply_fault = lambda: None
        class Stub:
            def __init__(self, channel):
                pass
            async def Heartbeat(self, message, **kw):
                await asyncio.sleep(.01)
                return pb.StatusReply(status=int(D.OK))
        monkeypatch.setattr(W.rpc, 'DynSessionStub', Stub)
        assert await trainer._heartbeat_call(pb.Rpc(), b'peer', 'target', object()) == 'ok'
        assert trainer.stats['heartbeats_fail'] == 0
    asyncio.run(check())


def test_c_rc2_30_exhausted_budget_never_gets_a_fresh_standby_deadline(monkeypatch):
    async def check():
        trainer = _trainer(dict(heartbeats_ok=0, heartbeats_fail=0, refusals={}))
        trainer.selector = _Selector()
        trainer.selector.is_eligible = lambda peer, now: True
        trainer._peer_addr = lambda peer: f'127.0.0.1:{peer[0]}'
        trainer.pending_heartbeat = pb.Rpc(body=b'signed')
        calls = []
        class Stub:
            def __init__(self, channel):
                pass
            async def Heartbeat(self, message, **kw):
                calls.append(kw['timeout'])
                await asyncio.sleep(.02)
                return pb.StatusReply(status=int(D.RETRY_NOT_LEADER))
        monkeypatch.setattr(W, 'HEARTBEAT_TIMEOUT_S', .01)
        monkeypatch.setattr(W.rpc, 'DynSessionStub', Stub)
        assert not await trainer._heartbeat()
        assert len(calls) == trainer.stats['heartbeats_fail'] == 1
        assert 0 < calls[0] <= .01
        await trainer.channels.close()
    asyncio.run(check())
