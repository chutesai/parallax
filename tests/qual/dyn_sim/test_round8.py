"""C-RC2-25 / T-01.R: envelope replay must reach the stored Join decision."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import grpc
import pytest

from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim import real_worker as W
from tests.qual.dyn_sim.test_round4 import _Selector
from tests.qual.dyn_sim.test_round5 import _signed_trainer
from tests.qual.dyn_sim.test_round7 import _reply


def _prepared(tmp_path, monkeypatch):
    trainer = _signed_trainer(tmp_path, W._empty(1, 0))
    trainer.selector = _Selector()
    trainer.selector.assignment_value.primary = ids.peer_id(envelope.pubkey_of_seed(b"r" * 32))
    trainer.loaded.update(control_seed=b"c" * 32, control_pub=envelope.pubkey_of_seed(b"c" * 32))
    monkeypatch.setattr(W, "_target", lambda selector, peer: "127.0.0.1:9")
    trainer.channels.aio["127.0.0.1:9"] = object()
    return trainer


class _Script:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.messages = []
        self.timeouts = []

    def __call__(self, channel):
        return self

    async def invoke(self, message, timeout):
        self.messages.append(type(message).FromString(message.SerializeToString()))
        self.timeouts.append(timeout)
        result = next(self.steps)
        if result == "deadline":
            raise grpc.aio.AioRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, None, None, "deadline", "")
        return result

    Join = Heartbeat = PullView = invoke


def _auth(trainer, message):
    return envelope.verify("rpc-auth", message.signed_rpc_auth, trainer.identity.node_pubkey).body


@pytest.mark.parametrize("first", [D.REPLAY, D.RETRY_UNAVAILABLE, "deadline"])
def test_c_rc2_25_t01r_join_resigns_and_adopts_original_ack(tmp_path, monkeypatch, first):
    """C-RC2-25, T-01.R: same token/pid/payload, fresh auth, verified stored 33."""
    trainer = _prepared(tmp_path, monkeypatch)
    message = trainer._join_message(trainer.identity, 0)
    ack = _reply(trainer.identity, trainer.loaded["control_seed"], trainer.loaded["binding"],
                 trainer.loaded["package"], 1)
    script = _Script([
        first if first == "deadline" else pb.StatusReply(status=int(first)),
        pb.StatusReply(status=int(D.REPLAY)),
        pb.StatusReply(status=int(D.IDEMPOTENT_REPLAY), body=ack),
    ])
    monkeypatch.setattr(W.rpc, "DynJoinStub", script)
    monkeypatch.setattr(trainer, "_switch", lambda *args: None)
    reply = asyncio.run(trainer._rpc_join(message, W.time.monotonic() + 5))
    assert trainer._accept_join(reply)
    assert trainer.stats["join_ok"] == 1
    assert trainer.incarnation == 1
    messages = script.messages
    assert len({m.signed_rpc_auth for m in messages}) == 3
    assert {m.join_request for m in messages} == {message.join_request}
    assert {m.join_token for m in messages} == {message.join_token}
    auths = [_auth(trainer, m) for m in messages]
    assert [a["sequence"] for a in auths] == [1, 2, 3]
    preimage = cbor.encode({"join_request": message.join_request, "join_token": message.join_token})
    assert {a["payload_digest"] for a in auths} == {ids.sha256(preimage)}
    assert trainer.identity.join_sequence_floor(trainer.loaded["binding"]["run_genesis_id"]) == 3
    row = trainer.stats["join_outcomes"]["0"][0]
    assert row["first"]["status"] == ("deadline" if first == "deadline" else int(first))
    assert row["last"]["status"] == 33
    assert row["last"]["relay"] == "127.0.0.1:9"
    assert row["attempts"] == 3


def _fake_clock(monkeypatch):
    clock = SimpleNamespace(now=10.0, sleeps=[])
    real_time = W.time
    monkeypatch.setattr(W, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=real_time.time, time_ns=real_time.time_ns,
    ))

    async def sleep(delay):
        assert delay > 0
        clock.sleeps.append(delay)
        clock.now += delay

    monkeypatch.setattr(W.asyncio, "sleep", sleep)
    return clock


def test_c_rc2_25_join_retry_budget_bounds_calls_and_backoff(tmp_path, monkeypatch):
    """C-RC2-25: repeated 16/89 cannot extend the caller's Join deadline."""
    trainer = _prepared(tmp_path, monkeypatch)
    message = trainer._join_message(trainer.identity, 0)
    script = _Script([pb.StatusReply(status=code) for code in [16, 89] * 100])
    monkeypatch.setattr(W.rpc, "DynJoinStub", script)
    clock = _fake_clock(monkeypatch)
    assert asyncio.run(trainer._rpc_join(message, 11.0)) is None
    assert clock.now == pytest.approx(11.0)
    assert 1 < len(script.messages) < 10
    assert max(script.timeouts) <= 1.0
    assert all(timeout <= 11.0 - (10.0 + sum(clock.sleeps[:i])) + 1e-9
               for i, timeout in enumerate(script.timeouts))
    assert clock.sleeps[1] >= clock.sleeps[0]
    assert trainer.stats["join_outcomes"]["0"][0]["result"] == "deadline"


def test_t01r_join_terminal_refusal_does_not_retry(tmp_path, monkeypatch):
    """T-01.R: a real refusal remains a refusal; 16 is not counted as admission."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=int(D.TOKEN_REJECTED))])
    monkeypatch.setattr(W.rpc, "DynJoinStub", script)
    message = trainer._join_message(trainer.identity, 0)
    reply = asyncio.run(trainer._rpc_join(message, W.time.monotonic() + 5))
    assert not trainer._accept_join(reply)
    assert len(script.messages) == 1
    assert trainer.stats["join_ok"] == 0


def test_t01r_stored_ack_still_requires_a_valid_signature(tmp_path, monkeypatch):
    """T-01.R: status 33 cannot bypass stored JoinAck signature verification."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=33, body=b"invalid-stored-ack")])
    monkeypatch.setattr(W.rpc, "DynJoinStub", script)
    message = trainer._join_message(trainer.identity, 0)
    reply = asyncio.run(trainer._rpc_join(message, W.time.monotonic() + 5))
    from mesh.wire.status import DynError
    with pytest.raises(DynError):
        trainer._accept_join(reply)
    assert trainer.stats["join_ok"] == 0


def test_c_rc2_25_join_refusal_backoff_cannot_extend_deadline(tmp_path, monkeypatch):
    """C-RC2-25 / B5.5.2: a long retry_after waits out the remaining budget."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=int(D.RELAY_BUSY), retry_after_ms=60000)])
    monkeypatch.setattr(W.rpc, "DynJoinStub", script)

    async def honor(peer, reply):
        trainer._refusal_sleep_s = reply.retry_after_ms / 1000

    monkeypatch.setattr(trainer, "_honor_refusal", honor)
    message = trainer._join_message(trainer.identity, 0)
    clock = _fake_clock(monkeypatch)
    assert asyncio.run(trainer._rpc_join(message, 11.0)) is None
    assert clock.now == 11.0
    assert len(script.messages) == 1


@pytest.mark.parametrize("status", [D.REPLAY, D.RETRY_UNAVAILABLE])
def test_c_rc2_25_heartbeat_refreshes_without_hiding_failed_attempt(tmp_path, monkeypatch, status):
    """C-RC2-25 / B3.5.4: fresh seq/time, matching auth; every RPC is counted."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=int(status)), pb.StatusReply(status=33)])
    monkeypatch.setattr(W.rpc, "DynSessionStub", script)

    async def drive():
        assert not await trainer._heartbeat()
        assert trainer._refusal_sleep_s > 0
        assert await trainer._heartbeat()

    asyncio.run(drive())
    auths = [_auth(trainer, m) for m in script.messages]
    reports = [envelope.verify("heartbeat", m.body, trainer.identity.node_pubkey).body
               for m in script.messages]
    assert [a["sequence"] for a in auths] == [1, 2]
    assert [h["sequence"] for h in reports] == [1, 2]
    assert reports[1]["time_unix_ms"] >= reports[0]["time_unix_ms"]
    assert trainer.signer._pending == {}
    assert trainer.stats["heartbeats_ok"] == trainer.stats["heartbeats_delivered"] == 1
    assert trainer.stats["heartbeats_fail"] == 1


@pytest.mark.parametrize("status", [D.REPLAY, D.RETRY_UNAVAILABLE])
def test_c_rc2_25_pull_view_resigns_and_verifies_stored_reply(tmp_path, monkeypatch, status):
    """C-RC2-25: bounded PullView retry preserves payload and verifies 33."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=int(status)), pb.StatusReply(status=33, body=b"stored-view")])
    monkeypatch.setattr(W.rpc, "DynSessionStub", script)
    accepted = []
    monkeypatch.setattr(W, "accept_view", lambda body, *args, **kwargs: accepted.append(body))
    trainer.loaded["relay_set_env"] = b"relay-set"
    clock = _fake_clock(monkeypatch)
    asyncio.run(trainer._pull_view())
    assert clock.sleeps
    assert accepted == [b"stored-view"]
    assert trainer.stats["views_ok"] == 1
    assert trainer.stats["views_rejected"] == 0
    assert script.messages[0].body == script.messages[1].body
    assert [_auth(trainer, m)["sequence"] for m in script.messages] == [1, 2]
    assert trainer.signer._pending == {}


def test_c_rc2_25_pull_view_retries_are_bounded(tmp_path, monkeypatch):
    """C-RC2-25: repeated transient refusals stop within the original view budget."""
    trainer = _prepared(tmp_path, monkeypatch)
    script = _Script([pb.StatusReply(status=16)] * 100)
    monkeypatch.setattr(W.rpc, "DynSessionStub", script)
    clock = _fake_clock(monkeypatch)
    asyncio.run(trainer._pull_view())
    assert clock.now == pytest.approx(10 + W.VIEW_TIMEOUT_S)
    assert 1 < len(script.messages) < 20
    assert trainer.stats["views_rejected"] == 1
    assert trainer.signer._pending == {}
