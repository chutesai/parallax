"""Round 7 acceptance tests for the Stage 1 scale simulator.

Review review stage1_s_review_r6. Two P2s.

A successful churn releases an open heartbeat through the signer that
signed it, then clears the blocked-heartbeat and recovery flags. Prometheus
scrapes and the cluster revision are stamped when each read returns.
Resource sampling stays outside that span. The periodic sample and the
final sample use the same function.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.identity.join import JoinAdmission, build_join_reply
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim import real_sim, real_worker
from ops.qual.dyn_sim.metrics import control_measurements
from ops.qual.dyn_sim.real_sim import _gauge_points, collect_sample
from ops.qual.dyn_sim.real_worker import _empty
from tests.qual.dyn_sim.test_round4 import _Selector
from tests.qual.dyn_sim.test_round5 import _signed_trainer


def _reply(identity, control_seed: bytes, binding: dict, package: bytes, incarnation: int) -> bytes:
    admission = JoinAdmission(
        identity.participant_id,
        identity.node_pubkey,
        "ab" * 16,
        "sim",
        int(identity.launch_generation),
        b"\x22" * 32,
        0,
        1,
        package,
    )
    return build_join_reply(
        admission,
        run_genesis_id=binding["run_genesis_id"],
        run_id=binding["run_id"],
        lineage_id=binding["lineage_id"],
        incarnation=incarnation,
        composer_base=0,
        composer_count=1,
        term=1,
        head_cid=ids.cid(b"head"),
        serial=incarnation,
        issued_unix_ms=1_700_000_000_000,
        token_expiry_unix_ms=1_700_000_000_000 + 86_400_000,
        seed=control_seed,
        testing=True,
    )


def _kv(ok: int) -> str:
    return (
        "grpc_server_handled_total"
        f'{{grpc_code="OK",grpc_method="Txn",grpc_service="etcdserverpb.KV",grpc_type="unary"}} {ok}\n'
    )


class _Proc:
    def __init__(self, pid: int):
        self.pid = pid

    def poll(self):
        return None


class _Relay:
    def __init__(self, index: int):
        self.proc = _Proc(4100 + index)
        self.addr = f"127.0.0.1:{54100 + index}"


def _arm(trainer, control_seed: bytes, incarnation: int) -> None:
    binding = trainer.loaded["binding"]
    package = trainer.loaded["package"]

    def join_message(identity, floor):
        del identity, floor
        return object()

    async def rpc_ok(message, deadline):
        del message, deadline
        body = _reply(trainer.identity, control_seed, binding, package, incarnation)
        return pb.StatusReply(status=int(D.OK), body=body)

    trainer._join_message = join_message
    trainer._rpc_join = rpc_ok
    trainer.selector = _Selector()


def _watch_release(trainer):
    old_signer = trainer.signer
    old_identity = trainer.identity
    calls = []
    original = old_signer.forget_reply

    def wrapped(method, sequence):
        calls.append({
            "method": method,
            "sequence": sequence,
            "signer_is_old": trainer.signer is old_signer,
            "identity_is_old": trainer.identity is old_identity,
        })
        return original(method, sequence)

    old_signer.forget_reply = wrapped
    return old_signer, calls


def _prepare(tmp_path: Path, *, blocked: bool):
    stats = _empty(1, 0)
    stats["join_ok"] = 1
    trainer = _signed_trainer(tmp_path, stats)
    control_seed = bytes(SigningKey.generate())
    trainer.loaded = dict(trainer.loaded)
    trainer.loaded["control_pub"] = envelope.pubkey_of_seed(control_seed)
    _arm(trainer, control_seed, 4)
    old_signer, calls = _watch_release(trainer)
    # _heartbeat stores the signed report. The signer records the sequence
    # inside _heartbeat_message; the trainer holds the bytes until release.
    pending = trainer._heartbeat_message()
    trainer.pending_heartbeat = pending
    assert trainer.pending_heartbeat is pending
    assert trainer._report_expired() is False
    sequence = trainer.pending_sequence
    assert ("Heartbeat", sequence) in old_signer._pending
    old_body = envelope.verify(
        "heartbeat", bytes(pending.body), envelope.pubkey_of_seed(trainer.identity.seed),
    ).body
    assert old_body["incarnation"] == 1
    trainer.heartbeat_blocked = blocked
    trainer.recover_incarnation = True
    return trainer, stats, old_signer, calls, pending, sequence


def _send_next(trainer, monkeypatch):
    monkeypatch.setattr(real_worker, "_target", lambda selector, peer: "127.0.0.1:9")
    trainer.channels.aio["127.0.0.1:9"] = object()
    sent = {}

    async def capture(message, peer, target, channel, **kwargs):
        del peer, target, channel
        sent["message"] = message
        return "ok"

    trainer._heartbeat_call = capture

    async def go():
        return await trainer._heartbeat()

    assert asyncio.run(go()) is True
    message = sent["message"]
    body = envelope.verify(
        "heartbeat", bytes(message.body), envelope.pubkey_of_seed(trainer.identity.seed),
    ).body
    return message, body


def test_successful_churn_releases_an_unexpired_pending_report(tmp_path, monkeypatch):
    """A completed churn must not resend the previous incarnation.

    The open report is unexpired. ``forget_reply`` runs on the signer that
    signed it, before that signer or its identity is replaced. The next
    heartbeat is a new sequence under the adopted incarnation.
    """
    trainer, stats, old_signer, calls, pending, sequence = _prepare(tmp_path, blocked=False)
    asyncio.run(trainer._churn())
    assert calls == [{
        "method": "Heartbeat",
        "sequence": sequence,
        "signer_is_old": True,
        "identity_is_old": True,
    }]
    assert ("Heartbeat", sequence) not in old_signer._pending
    assert trainer.pending_heartbeat is None
    assert trainer.pending_sequence is None
    assert trainer.pending_born is None
    assert trainer.signer is not old_signer
    assert trainer.heartbeat_blocked is False
    assert trainer.recover_incarnation is False
    assert trainer.sequence == 0
    assert trainer.incarnation == 4
    assert trainer.retired is False
    assert stats["churn_ok"] == 1
    assert stats["join_ok"] == 1
    assert stats["churn_incomplete"] == 0
    message, body = _send_next(trainer, monkeypatch)
    assert message is not pending
    assert message.SerializeToString() != pending.SerializeToString()
    assert body["incarnation"] == 4
    assert body["sequence"] == 1


def test_successful_churn_clears_a_blocked_heartbeat(tmp_path, monkeypatch):
    """A trainer blocked on REFUSED_REPLAY heartbeats again after churn.

    The blocked flag and the recovery flag are cleared only once the new
    session is installed. The following heartbeat is an RPC, and it is not
    the report the previous incarnation signed.
    """
    trainer, stats, old_signer, calls, pending, sequence = _prepare(tmp_path, blocked=True)
    assert trainer.heartbeat_blocked is True
    asyncio.run(trainer._churn())
    assert trainer.heartbeat_blocked is False
    assert trainer.recover_incarnation is False
    assert trainer.pending_heartbeat is None
    assert calls and calls[0]["signer_is_old"] is True
    assert ("Heartbeat", sequence) not in old_signer._pending
    assert trainer.incarnation == 4
    assert stats["churn_ok"] == 1
    message, body = _send_next(trainer, monkeypatch)
    assert message is not pending
    assert body["incarnation"] == 4
    assert body["sequence"] == 1


def test_counter_stamps_follow_collection_and_skip_resource_delay(monkeypatch):
    """AT-31: revision and Prometheus stamps are the collection times.

    Scrape delay and revision delay differ across the two samples. Six
    relays each inject an lsof delay, 8 s then 1 s. That resource work is
    outside the scrape-to-revision span. The revision rate uses the
    revision stamps. The KV Txn attempt rate uses the scrape stamps.
    ``collect_sample`` is the periodic sample and the final sample.
    """
    state = {"now": 10_000.0}

    def now():
        return state["now"]

    def advance(seconds: float) -> None:
        state["now"] += seconds

    monkeypatch.setattr(real_sim.time, "time", now)
    lease_delay = 0.25
    value_delay = 0.25
    fleet = _DelayFleet(advance, lease_delay, value_delay)
    monkeypatch.setattr(real_sim, "_foreign_fds", fleet.lsof)
    monkeypatch.setattr(real_sim, "rss_bytes", lambda pid: 4096)

    fleet.arm(scrape=4.0, revision=1.0, lsof=8.0)
    ordinary = collect_sample(fleet, [], run_nonce="nonce")
    fleet.arm(scrape=4.0, revision=9.0, lsof=1.0)
    final = collect_sample(fleet, [], run_nonce="nonce")

    assert fleet.lsof_calls == 12
    assert ordinary[3]["revision_unix"] - ordinary[0] == pytest.approx(1.0)
    assert final[3]["revision_unix"] - final[0] == pytest.approx(9.0)
    assert ordinary[3]["etcd_gauge_unix"] - ordinary[3]["revision_unix"] == pytest.approx(
        lease_delay + value_delay,
    )
    assert final[3]["etcd_gauge_unix"] - final[3]["revision_unix"] == pytest.approx(
        lease_delay + value_delay,
    )
    assert ordinary[3]["resource_unix"] - ordinary[3]["etcd_gauge_unix"] == pytest.approx(48.0)
    assert final[3]["resource_unix"] - final[3]["etcd_gauge_unix"] == pytest.approx(6.0)
    assert ordinary[0] == pytest.approx(fleet.scrape_at[0])
    assert final[0] == pytest.approx(fleet.scrape_at[1])
    assert ordinary[3]["revision_unix"] == pytest.approx(fleet.revision_at[0])
    assert final[3]["revision_unix"] == pytest.approx(fleet.revision_at[1])

    rev_span = final[3]["revision_unix"] - ordinary[3]["revision_unix"]
    scrape_span = final[0] - ordinary[0]
    resource_span = final[3]["resource_unix"] - ordinary[3]["resource_unix"]
    assert rev_span == pytest.approx(61.5)
    assert scrape_span == pytest.approx(53.5)
    assert resource_span == pytest.approx(19.5)
    assert rev_span != pytest.approx(scrape_span)
    assert rev_span != pytest.approx(resource_span)

    measured = control_measurements([ordinary, final])
    assert measured["control_write_txn_per_s"] == pytest.approx(5 / rev_span)
    assert measured["etcd_revision_per_s"] == measured["control_write_txn_per_s"]
    assert measured["kv_txn_attempts_per_s"] == pytest.approx(10 / scrape_span)
    assert _gauge_points([ordinary], "fd_per_relay")[0][0] == pytest.approx(
        ordinary[3]["resource_unix"],
    )
    assert _gauge_points([ordinary], "leases")[0][0] == pytest.approx(
        ordinary[3]["etcd_gauge_unix"],
    )
    assert _gauge_points([ordinary], "watchers")[0][0] == pytest.approx(ordinary[0])
    assert ordinary[3]["fd_per_relay"] == pytest.approx(4.0)

    source = Path(real_sim.__file__).read_text()
    assert source.count("samples.append(collect_sample(") == 2


class _DelayFleet:
    def __init__(self, advance, lease_delay: float, value_delay: float):
        self.advance = advance
        self.lease_delay = lease_delay
        self.value_delay = value_delay
        self.relays = [_Relay(index) for index in range(6)]
        self.revision_value = 100
        self.txn = 0
        self.scrape_delay = 0.0
        self.revision_delay = 0.0
        self.lsof_delay = 0.0
        self.lsof_calls = 0
        self.scrape_at: list[float] = []
        self.revision_at: list[float] = []

    def arm(self, *, scrape: float, revision: float, lsof: float) -> None:
        self.scrape_delay = scrape
        self.revision_delay = revision
        self.lsof_delay = lsof

    def scrape(self):
        self.advance(self.scrape_delay)
        self.scrape_at.append(real_sim.time.time())
        self.txn += 10
        return [_kv(self.txn)]

    def revision(self):
        self.advance(self.revision_delay)
        self.revision_at.append(real_sim.time.time())
        self.revision_value += 5
        return self.revision_value

    def lease_count(self):
        self.advance(self.lease_delay)
        return 1

    def value_lengths(self):
        self.advance(self.value_delay)
        return [10]

    def lsof(self, pid: int):
        del pid
        self.lsof_calls += 1
        self.advance(self.lsof_delay)
        return 4
