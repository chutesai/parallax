"""Round 6 acceptance tests for the Stage 1 scale simulator.

Review review stage1_s_review_r5. Contract ids: B7.4, AT-31.

The control write rate is the etcd cluster revision. Each committed mutating
transaction advances that revision once. A read-only transaction, including
``get_many``, does not. The 100 sustained and 300 burst rows judge that
committed rate. KV Txn RPC attempts, reads included, stay a diagnostic and
are not compared to the control budget.

Initial admission owns ``join_ok``, the join timestamps, and ``joins_per_relay``.
A later certificate adoption (recovery or churn) does not move them.
"""
from __future__ import annotations

import asyncio
import threading
import time

import pytest
from nacl.signing import SigningKey

from mesh.identity.join import JoinAdmission, build_join_reply
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim.budgets import AT31_BUDGETS, check_budgets
from ops.qual.dyn_sim.metrics import (
    SUSTAINED_TXN_PER_S,
    TXN_LABELS,
    TXN_METRIC,
    at31_reference,
    control_measurements,
    control_write_txn_rate,
    txn_rpc_rate,
)
from ops.qual.dyn_sim.real_sim import _joins_per_s
from ops.qual.dyn_sim import real_worker
from ops.qual.dyn_sim.real_worker import _empty
from tests.qual.dyn_sim.test_round4 import _Selector
from tests.qual.dyn_sim.test_round5 import _signed_trainer


def _kv(ok: int) -> str:
    return (
        "grpc_server_handled_total"
        f'{{grpc_code="OK",grpc_method="Txn",grpc_service="etcdserverpb.KV",grpc_type="unary"}} {ok}\n'
    )


def test_readonly_txn_burst_does_not_move_the_control_write_rate():
    """AT-31: read-only KV Txn attempts are not committed control writes.

    The revision is flat across the burst, so the sustained rate and the 60s
    burst are zero. The attempt diagnostic moves. The 100/300 comparison
    reads the revision rate and does not name the attempt series.
    """
    quiet = _kv(0)
    busy = _kv(800)
    # 10s steps, the scrape interval. A 60s jump would split the judged window.
    samples = []
    for stamp in range(0, 71, 10):
        texts = [quiet, quiet, quiet] if stamp == 0 else [busy, quiet, quiet]
        samples.append((float(stamp), texts, 40, {}))
    measured = control_measurements(samples)
    assert measured["control_write_txn_per_s"] == 0
    assert measured["control_write_txn_per_s_burst_60s"] == 0
    assert measured["etcd_revision_per_s"] == measured["control_write_txn_per_s"]
    assert measured["kv_txn_attempts_per_s"] == pytest.approx(800 / 70)
    assert measured["kv_txn_attempts_per_s_burst_60s"] == pytest.approx(800 / 60)
    assert "revision" in measured["control_write_txn_source"]
    assert "not compared" in measured["kv_txn_attempts_source"]
    reference = at31_reference(measured)
    assert set(reference) == {
        "control_write_txn_per_s",
        "control_write_txn_per_s_burst_60s",
        "lease_keepalive_per_s",
    }
    assert reference["control_write_txn_per_s"]["value"] == 0
    assert reference["control_write_txn_per_s"]["reference"] == SUSTAINED_TXN_PER_S
    assert reference["control_write_txn_per_s"]["within"] is True
    assert reference["control_write_txn_per_s_burst_60s"]["reference"] == 300
    assert reference["control_write_txn_per_s_burst_60s"]["within"] is True
    assert "kv_txn_attempts_per_s" not in reference
    names = [row["metric"] for row in AT31_BUDGETS]
    assert "control_write_txn_per_s" in names
    assert "control_write_txn_per_s_burst_60s" in names
    assert "kv_txn_attempts_per_s" not in names
    assert "control_txn_per_s" not in names
    rows = {row["metric"]: row for row in check_budgets(measured)}
    assert rows["control_write_txn_per_s"]["value"] == 0
    assert rows["control_write_txn_per_s"]["status"] == "UNSEALED"
    assert rows["control_write_txn_per_s_burst_60s"]["value"] == 0
    assert "kv_txn_attempts_per_s" not in rows


def test_n_committed_writes_move_the_control_rate_by_n():
    """AT-31: N committed mutating transactions move the revision by N.

    The attempt counter can jump by more than N in the same window. The
    judged rate's numerator is the revision delta.
    """
    writes = 11
    before = _kv(3)
    after = _kv(3 + 40)
    samples = [
        (0.0, [before], 100, {}),
        (5.0, [after], 100 + writes, {}),
    ]
    assert control_write_txn_rate(samples) == pytest.approx(writes / 5)
    measured = control_measurements(samples)
    assert measured["control_write_txn_per_s"] == pytest.approx(writes / 5)
    assert measured["kv_txn_attempts_per_s"] == pytest.approx(40 / 5)
    assert measured["kv_txn_attempts_per_s"] != measured["control_write_txn_per_s"]
    reference = at31_reference(measured)
    assert reference["control_write_txn_per_s"]["value"] == pytest.approx(writes / 5)
    assert reference["control_write_txn_per_s"]["within"] is True
    # A revision that runs backwards is unavailable, not a zero.
    assert control_write_txn_rate([(0.0, [before], 20, {}), (1.0, [after], 19, {})]) is None


def test_an_intermediate_revision_rewind_rejects_both_judged_rates():
    """AT-31: a dip between the first and last revision is not a committed rate.

    Endpoints 100 and 130 over 60 s would be 0.5 if only the ends were read.
    The step through 90 rejects the sustained rate and the 60 s burst.
    A hole does not hide a later decrease. KV Txn attempts stay a separate series.
    """
    quiet = _kv(1)
    revisions = [100, 110, 90, 100, 110, 120, 130]
    samples = [(float(index * 10), [quiet], revision, {}) for index, revision in enumerate(revisions)]
    assert control_write_txn_rate(samples) is None
    measured = control_measurements(samples)
    assert measured["control_write_txn_per_s"] is None
    assert measured["control_write_txn_per_s_burst_60s"] is None
    assert measured["etcd_revision_per_s"] is None
    assert measured["control_write_txn_source"] == "unavailable"
    assert measured["kv_txn_attempts_per_s"] == 0
    holed = [
        (0.0, [quiet], 100, {}),
        (10.0, [quiet], None, {}),
        (20.0, [quiet], 99, {}),
    ]
    assert control_write_txn_rate(holed) is None


def test_a_revision_hole_splits_the_burst_and_stays_in_the_sustained_span():
    """AT-31: a missing revision splits the 60 s burst and stays in the span.

    Samples every 10 s from 0 through 60, revision absent at 30 s. The
    observed points are 20 s apart, inside the 30 s gap backstop, so dropping
    the hole would report a burst of 1.0. The hole splits the window.
    The sustained rate still uses the first and last revision.
    """
    quiet = _kv(1)
    series = [0, 10, 20, None, 40, 50, 60]
    samples = [(float(index * 10), [quiet], revision, {}) for index, revision in enumerate(series)]
    assert control_write_txn_rate(samples) == pytest.approx(1.0)
    measured = control_measurements(samples)
    assert measured["control_write_txn_per_s"] == pytest.approx(1.0)
    assert measured["etcd_revision_per_s"] == pytest.approx(1.0)
    assert measured["control_write_txn_per_s_burst_60s"] is None


def test_stub_revision_rewind_is_not_a_negative_control_rate(tmp_path, monkeypatch):
    """AT-31: the stub judged row is None when the ending revision is lower.

    Direct subtraction would report a negative ``control_write_txn_per_s``.
    """
    import ops.qual.dyn_sim.sim as sim

    monkeypatch.setattr(sim, "_sample_stats", lambda addr: {"etcd_txns": 3, "refused": 0})
    monkeypatch.setattr(sim, "_sample_etcd", lambda endpoints, run_id: {"revision": 10, "value_bytes_max": 0})
    args = sim.build_parser().parse_args([
        "--backend", "stub", "--trainers", "1", "--workers", "1",
        "--duration", "1", "--out", str(tmp_path),
    ])
    report = sim._finish_report(
        args, tmp_path, ["127.0.0.1:1"], [], "run", "", 1, 1,
        time.time(),
        {"127.0.0.1:1": {"etcd_txns": 1, "refused": 0}},
        {"revision": 50, "value_bytes_max": 0},
        [], None, [], None,
    )
    assert report["control_write_txn_per_s"] is None
    assert report["etcd_revision_per_s"] is None
    assert report["control_write_txn_source"] == "unavailable"
    assert report["kv_txn_attempts_per_s"] is not None


def test_live_get_many_burst_does_not_move_revision_and_n_puts_move_it_by_n(tmp_path):
    """AT-31: a real etcd cluster revision ignores read-only get_many.

    N puts are N committed mutating transactions and advance the revision
    by N. The KV Txn attempt counter moves during the read burst. That
    counter is not the control write rate.
    """
    from ops.qual.dyn_sim.fleet import RealFleet, etcd_binary

    try:
        etcd_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from ops.qual.dyn_soak.etcd_http import EtcdClient

    out = tmp_path / "etcd-r6"
    out.mkdir()
    fleet = RealFleet(out)
    try:
        fleet._start_etcd()
        client = EtcdClient([fleet.etcd[0].client_url], timeout=2.0)
        before_rev = client.header_revision()
        before_scrape = fleet.scrape()
        burst = 30
        for index in range(burst):
            rows = client.get_many([
                f"/dyn-sim-r6/missing/{index}",
                f"/dyn-sim-r6/missing/{index}/b",
            ])
            assert rows == [(None, 0, 0), (None, 0, 0)]
        after_reads = client.header_revision()
        assert after_reads == before_rev
        after_read_scrape = fleet.scrape()
        read_samples = [
            (0.0, before_scrape, before_rev, {}),
            (1.0, after_read_scrape, after_reads, {}),
        ]
        assert control_write_txn_rate(read_samples) == 0
        attempts = txn_rpc_rate(before_scrape, after_read_scrape, 1.0)
        assert attempts is not None and attempts >= burst
        writes = 7
        for index in range(writes):
            client.put(f"/dyn-sim-r6/{fleet.token}/{index}", b"v")
        after_writes = client.header_revision()
        assert after_writes - after_reads == writes
        write_samples = [
            (0.0, after_read_scrape, after_reads, {}),
            (1.0, fleet.scrape(), after_writes, {}),
        ]
        assert control_write_txn_rate(write_samples) == pytest.approx(writes)
        measured = control_measurements(write_samples)
        assert measured["control_write_txn_per_s"] == pytest.approx(writes)
        assert measured["kv_txn_attempts_per_s"] != measured["control_write_txn_per_s"]
        reference = at31_reference(measured)
        assert reference["control_write_txn_per_s"]["value"] == pytest.approx(writes)
        assert "kv_txn_attempts_per_s" not in reference
    finally:
        alive = fleet.stop()
    assert alive == []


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


def test_recovery_after_the_join_storm_does_not_extend_admission(tmp_path, monkeypatch):
    """AT-31: recovery and churn adopt a certificate without a second admission.

    The join storm is two first admissions ten seconds apart. A successful
    incarnation recovery and a completed churn happen later. ``join_ok``,
    both timestamps, and ``joins_per_relay`` stay on the storm. ``joins_per_s``
    uses that span. Recovery and churn have their own counters.
    """
    stats = _empty(2, 0)
    first = _signed_trainer(tmp_path / "a", stats)
    second = _signed_trainer(tmp_path / "b", stats)
    assignment = {"0": "127.0.0.1:53901", "1": "127.0.0.1:53902"}
    lock = threading.Lock()
    for trainer, index in ((first, 0), (second, 1)):
        trainer.assignment = assignment
        trainer.assign_lock = lock
        trainer.index = index
        trainer.selector = _Selector()
    control_seed = bytes(SigningKey.generate())
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = first.loaded["binding"]
    package = first.loaded["package"]
    for trainer in (first, second):
        trainer.loaded = dict(trainer.loaded)
        trainer.loaded["control_pub"] = control_pub
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(real_worker.time, "time", lambda: clock["now"])

    def admit(trainer, incarnation: int) -> None:
        body = _reply(trainer.identity, control_seed, binding, package, incarnation)
        reply = pb.StatusReply(status=int(D.OK), body=body)
        assert trainer._accept_join(reply) is True

    admit(first, 1)
    clock["now"] = 1_000_010.0
    admit(second, 1)
    storm_last = stats["join_last_unix"]
    storm_first = stats["join_first_unix"]
    storm_relays = dict(stats["joins_per_relay"])
    assert stats["join_ok"] == 2
    assert storm_relays == {"127.0.0.1:53901": 1, "127.0.0.1:53902": 1}
    assert storm_last - storm_first == pytest.approx(10.0)

    clock["now"] = 1_000_400.0

    async def recover():
        seen = {}

        def join_message(identity, floor):
            seen["floor"] = floor
            seen["generation"] = identity.launch_generation
            return object()

        async def rpc_signed(message, deadline):
            del message, deadline
            # Join returns before the trainer installs the new identity.
            # start() keeps the same participant id, so this certificate matches.
            body = _reply(first.identity, control_seed, binding, package, 2)
            return pb.StatusReply(status=int(D.OK), body=body)

        first._join_message = join_message
        first._rpc_join = rpc_signed
        first.recover_incarnation = True
        before_generation = first.identity.launch_generation
        await first._recover_if_needed()
        return seen, before_generation

    seen, before_generation = asyncio.run(recover())
    assert seen["floor"] == before_generation
    assert seen["generation"] == before_generation + 1
    assert first.retired is False
    assert stats["join_ok"] == 2
    assert stats["join_first_unix"] == storm_first
    assert stats["join_last_unix"] == storm_last
    assert stats["joins_per_relay"] == storm_relays
    assert stats["recovery_ok"] == 1
    assert stats["churn_ok"] == 0
    assert first.incarnation == 2

    clock["now"] = 1_000_900.0

    async def churn():
        def join_message(identity, floor):
            del identity, floor
            return object()

        async def rpc_ok(message, deadline):
            del message, deadline
            body = _reply(second.identity, control_seed, binding, package, 4)
            return pb.StatusReply(status=int(D.OK), body=body)

        second._join_message = join_message
        second._rpc_join = rpc_ok
        await second._churn()

    asyncio.run(churn())
    assert second.retired is False
    assert stats["join_ok"] == 2
    assert stats["join_first_unix"] == storm_first
    assert stats["join_last_unix"] == storm_last
    assert stats["joins_per_relay"] == storm_relays
    assert stats["churn_ok"] == 1
    assert stats["recovery_ok"] == 1
    assert stats["churn_incomplete"] == 0
    assert second.incarnation == 4
    rate = _joins_per_s([{
        "join_ok": stats["join_ok"],
        "join_first_unix": stats["join_first_unix"],
        "join_last_unix": stats["join_last_unix"],
    }])
    assert rate == pytest.approx(2 / 10)


def test_attempt_series_is_not_a_control_budget_input():
    """B7.4: the 100/300 rows do not read KV Txn attempts.

    A metrics dict that only has the attempt diagnostic leaves the committed
    rows empty. Feeding the attempt number under the old control name does
    not create a judged row.
    """
    rows = {row["metric"]: row for row in check_budgets({
        "kv_txn_attempts_per_s": 900,
        "kv_txn_attempts_per_s_burst_60s": 900,
        "control_txn_per_s": 900,
        "control_txn_per_s_burst_60s": 900,
    })}
    assert rows["control_write_txn_per_s"]["value"] is None
    assert rows["control_write_txn_per_s_burst_60s"]["value"] is None
    assert rows["control_write_txn_per_s"]["proposed"] == "100 sustained"
    assert rows["control_write_txn_per_s_burst_60s"]["proposed"] == "300"
    assert "kv_txn_attempts_per_s" not in rows
    assert "control_txn_per_s" not in rows
    reference = at31_reference({"kv_txn_attempts_per_s": 900, "control_txn_per_s": 900})
    assert reference["control_write_txn_per_s"]["value"] is None
    assert reference["control_write_txn_per_s"]["within"] is None
    assert reference["control_write_txn_per_s_burst_60s"]["within"] is None
    # The label set the scrape math still parses. It is not the budget key.
    assert TXN_METRIC == "grpc_server_handled_total"
    assert TXN_LABELS["grpc_method"] == "Txn"
