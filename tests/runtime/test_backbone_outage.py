"""Relay outage policy (mesh/runtime/backbone/outage.py) and its use at
every client retry-then-raise site (client.py: register, _deliver,
_evl_publish, _await_result, _evl_fetch_blob).

Production 2026-09-20: one relay restart (~2 min) killed every owner homed
there -- n8 in _evl_publish (five instant refusals), n5/n7 on a boot-only
NACK reported as terminal. These tests pin: the classification table, the
wall-budgeted retry (fake clock), and each site against a fake stub that
raises UNAVAILABLE for k calls then succeeds, within and over the budget.
"""
from __future__ import annotations

import threading
import time
import types

import grpc
import pytest

from mesh.runtime.backbone import client as client_mod
from mesh.runtime.backbone import outage
from mesh.runtime.backbone.client import (
    BackboneCollective,
    BackboneConnection,
    BackboneError,
    BackboneOutage,
    BackboneRefused,
)
from mesh.runtime.backbone.outage import (
    OutageClock,
    OutageRetry,
    classify_relay_nack,
    is_transient_rpc_error,
    rpc_status_name,
)
from tests.runtime.test_evl_client import _artifact, _mesh


# ------------------------------------------------------------------ fakes --


class _RpcError(grpc.RpcError):
    def __init__(self, code, details=""):
        self._code, self._details = code, details

    def code(self):
        return self._code

    def details(self):
        return self._details


def _unavailable(details="failed to connect to all addresses; Connection refused"):
    return _RpcError(grpc.StatusCode.UNAVAILABLE, details)


class _NoSleep:
    """Replace OutageRetry.wait with a recorder (tests must not sleep)."""

    def __init__(self, monkeypatch):
        self.delays = []
        monkeypatch.setattr(OutageRetry, "wait", lambda retry: self.delays.append(retry.delay()) or 0.0)


@pytest.fixture(autouse=True)
def _fresh_clock():
    outage.reset_outage_clock()
    yield
    outage.reset_outage_clock()


# ------------------------------------------------------------ the tables --


@pytest.mark.parametrize("error, verdict", [
    # boot / shutdown / overload of the relay: retry within the budget
    ("evl_append_failed: ExpertVersionLog.append() before start()", "transient"),
    ("evl_append_failed: Cannot operate on a closed database", "transient"),
    ("evl_unavailable", "transient"),
    ("evl_refused:commit_timeout", "transient"),
    ("evl_refused:commit_failed:OperationalError('cannot start a transaction within a transaction')", "transient"),
    ("relay failed: StatusCode.UNAVAILABLE", "transient"),
    ("fanout_relay_failed:2", "transient"),
    ("deliver failed after retries: UNAVAILABLE", "transient"),
    # verdicts from a healthy relay: terminal where the design requires it
    ("ownership_fenced: composer 5 is not a current slot holder", "terminal"),
    ("ownership_fenced_pending: composer 5 is the outgoing holder", "terminal"),
    ("evl_fenced: 3 frame(s) refused by the per-key ownership fence", "terminal"),
    ("evl_refused:term_regression", "terminal"),
    ("stale_generation:abc:live=def", "terminal"),
    ("evl_unsupported_kind:evidence", "terminal"),
    ("evl_disabled: set MESH_BACKBONE_EVL=1 on the relay", "terminal"),
    ("evl_refused:duplicate,run_mismatch", "terminal"),
    ("evl_refused:equivocation", "terminal"),
    ("state_batch_unpack_failed: bad magic", "terminal"),
    ("truncated item: 10 != 20", "terminal"),
    ("stream carried no header", "terminal"),
    # a mixed reason list naming a verdict is a verdict
    ("evl_refused:commit_failed:x,term_regression", "terminal"),
    # the owner's mailbox is gone: drop the frame on the sender, no retry, no raise
    ("mailbox_retired: composer 7 has no liveness for 95s", "drop"),
    ("mailbox_retired:7", "drop"),
    # unknown = terminal (the pre-fix semantics for every NACK)
    ("something new the relay says", "terminal"),
    ("", "terminal"),
    (None, "terminal"),
])
def test_relay_nack_classification_table(error, verdict):
    assert classify_relay_nack(error) == verdict


def test_transient_rpc_error_table():
    assert is_transient_rpc_error(_unavailable())
    assert is_transient_rpc_error(_RpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "Deadline Exceeded"))
    assert is_transient_rpc_error(_RpcError(grpc.StatusCode.CANCELLED, "Socket closed"))
    # a configuration verdict carried on UNAVAILABLE is not an outage
    assert not is_transient_rpc_error(_RpcError(grpc.StatusCode.UNAVAILABLE, "evl_disabled: relay runs with MESH_BACKBONE_EVL off"))
    for code in (grpc.StatusCode.UNIMPLEMENTED, grpc.StatusCode.FAILED_PRECONDITION,
                 grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.RESOURCE_EXHAUSTED):
        assert not is_transient_rpc_error(_RpcError(code))
    assert not is_transient_rpc_error(RuntimeError("not an rpc error"))
    # test fakes that return the bare status NAME from code() are understood
    fake = types.SimpleNamespace(code=lambda: "UNAVAILABLE", details=lambda: "")
    assert rpc_status_name(fake) == "UNAVAILABLE" and is_transient_rpc_error(fake)


def test_budget_env(monkeypatch):
    monkeypatch.delenv(outage.ENV_BUDGET, raising=False)
    assert outage.outage_budget_s() == 600.0
    monkeypatch.setenv(outage.ENV_BUDGET, "42")
    assert outage.outage_budget_s() == 42.0
    monkeypatch.setenv(outage.ENV_BUDGET, "garbage")
    assert outage.outage_budget_s() == 600.0
    monkeypatch.setenv(outage.ENV_BUDGET, "-5")
    assert outage.outage_budget_s() == 0.0


# ------------------------------------------------------- budgeted retry --


class _Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def _retry(clock, **kw):
    kw.setdefault("record", None)
    return OutageRetry("lane", now=clock.now, sleep=clock.sleep, clock=OutageClock(now=clock.now), **kw)


def test_backoff_is_capped_exponential_and_never_past_the_budget():
    clock = _Clock()
    retry = _retry(clock, budget_s=600, base_s=0.5, cap_s=8.0)
    delays = []
    for _ in range(8):
        assert retry.failed("UNAVAILABLE")
        delays.append(retry.wait())
    assert delays == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0]
    assert clock.slept == delays
    # near the end of the budget the wait is truncated to what remains
    clock.t = 1000.0 + 599.0
    assert retry.failed("UNAVAILABLE")
    assert retry.wait() == pytest.approx(1.0)


def test_retry_succeeds_within_budget_after_k_failures():
    clock = _Clock()
    metrics = {}
    retry = _retry(clock, budget_s=600, record=lambda n: metrics.__setitem__(n, metrics.get(n, 0) + 1))
    k = 40
    for _ in range(k):
        assert retry.failed("UNAVAILABLE"), "still inside the budget"
        retry.wait()
    assert retry.failures == k and retry.exhausted_by == ""
    assert clock.t - 1000.0 == pytest.approx(0.5 + 1 + 2 + 4 + 8 * (k - 4))
    retry.succeeded()
    assert metrics["lane_retries"] == k and metrics["lane_outage_recovered"] == 1


def test_retry_gives_up_only_when_the_wall_budget_is_spent():
    clock = _Clock()
    retry = _retry(clock, budget_s=60)
    n = 0
    while retry.failed("UNAVAILABLE"):
        n += 1
        retry.wait()
    assert retry.exhausted_by == "budget"
    assert clock.t - 1000.0 >= 60.0 - 1e-9
    # instant refusals do NOT burn the budget: dozens of attempts were made
    assert n >= 10
    # a second call after exhaustion is a no-op (no double log / counters)
    assert not retry.failed("UNAVAILABLE") and retry.failures == n + 1


def test_attempt_cap_wins_over_the_budget():
    clock = _Clock()
    retry = _retry(clock, budget_s=600, attempts=1)
    assert not retry.failed("UNAVAILABLE") and retry.exhausted_by == "attempts"
    retry = _retry(clock, budget_s=600, attempts=3)
    assert retry.failed("x") and retry.failed("x") and not retry.failed("x")
    assert retry.exhausted_by == "attempts"


def test_stop_event_ends_the_retry():
    clock = _Clock()
    stop = threading.Event()
    retry = OutageRetry("lane", budget_s=600, now=clock.now, sleep=clock.sleep, stop=stop, clock=OutageClock(now=clock.now))
    assert retry.failed("x")
    stop.set()
    assert not retry.failed("x") and retry.exhausted_by == "stopped"


def test_process_wide_outage_clock_caps_late_starters():
    """A call that starts nine minutes into a ten-minute outage gives up
    with everyone else at the ten-minute mark, not ten minutes later."""
    clock = _Clock()
    shared = OutageClock(now=clock.now)
    early = OutageRetry("a", budget_s=600, now=clock.now, sleep=clock.sleep, clock=shared)
    assert early.failed("UNAVAILABLE")
    clock.t += 540
    late = OutageRetry("b", budget_s=600, now=clock.now, sleep=clock.sleep, clock=shared)
    assert late.failed("UNAVAILABLE")          # 540 s into the outage: still inside
    clock.t += 61
    assert not late.failed("UNAVAILABLE")      # 601 s: the shared window is spent
    assert late.exhausted_by == "outage_clock" and late.elapsed < 100
    # any success anywhere reopens the budget for the next failure
    early.succeeded()
    assert shared.since() is None
    fresh = OutageRetry("c", budget_s=600, now=clock.now, sleep=clock.sleep, clock=shared)
    assert fresh.failed("UNAVAILABLE")


# -------------------------------------------------------- _evl_publish --


class _PublishStub:
    def __init__(self, *, failures=0, nacks=(), accept=True):
        self.failures = list(failures) if isinstance(failures, (list, tuple)) else [_unavailable()] * int(failures)
        self.nacks = list(nacks)
        self.calls = 0
        self.accept = accept

    def PublishState(self, frames, timeout=None):
        list(frames)
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        if self.nacks:
            return types.SimpleNamespace(accepted=False, duplicate=False, sequence=0, error=self.nacks.pop(0))
        return types.SimpleNamespace(accepted=self.accept, duplicate=False, sequence=7, error="")


def _evl_mesh(tmp_path, monkeypatch, stub):
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh.conn.stub = stub
    mesh._evl_stub_obj = stub      # never dial a real channel from a unit test
    mesh._stop = None
    return mesh


def test_evl_publish_survives_k_refused_connections(tmp_path, monkeypatch):
    waits = _NoSleep(monkeypatch)
    stub = _PublishStub(failures=12)      # 12 instant refusals: the old 5-attempt loop died here
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    out = mesh.send_state(_artifact(1, kind="keyframe", new=3))
    assert out["evl"] is True and out["destinations"] == 7
    assert stub.calls == 13
    assert len(waits.delays) == 12 and waits.delays[:5] == [0.5, 1.0, 2.0, 4.0, 8.0]
    assert mesh.conn.metrics["evl_publish_retries"] == 12.0
    assert mesh.conn.metrics["evl_published"] == 1.0
    assert mesh.conn.metrics.get("evl_publish_failures", 0.0) == 0.0


def test_evl_publish_transient_nack_is_retried_not_refused(tmp_path, monkeypatch):
    """n5/n7: the relay's boot-time NACK used to be a terminal BackboneRefused."""
    _NoSleep(monkeypatch)
    stub = _PublishStub(nacks=["evl_append_failed: ExpertVersionLog.append() before start()",
                               "evl_unavailable", "evl_refused:commit_timeout"])
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    out = mesh.send_state(_artifact(2))
    assert out["status"] == "stored" and stub.calls == 4
    assert mesh.conn.metrics["evl_publish_transient_nacks"] == 3.0
    assert mesh.conn.metrics.get("evl_publish_nacks", 0.0) == 0.0


def test_evl_publish_terminal_nack_is_refused_at_once(tmp_path, monkeypatch):
    _NoSleep(monkeypatch)
    stub = _PublishStub(nacks=["ownership_fenced: composer 0 is not a current slot holder"])
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneRefused, match="ownership_fenced"):
        mesh.send_state(_artifact(3))
    assert stub.calls == 1 and mesh.conn.metrics["evl_publish_nacks"] == 1.0


def test_evl_publish_raises_outage_only_past_the_budget(tmp_path, monkeypatch):
    _NoSleep(monkeypatch)
    monkeypatch.setenv(outage.ENV_BUDGET, "0")      # budget already spent: one try, then the outage error
    stub = _PublishStub(failures=100)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneOutage, match="PublishState failed after retries") as info:
        mesh.send_state(_artifact(4))
    assert isinstance(info.value, BackboneError) and not isinstance(info.value, BackboneRefused)
    assert stub.calls == 1
    assert mesh.conn.metrics["evl_publish_failures"] == 1.0
    assert mesh.conn.metrics["evl_publish_outage_budget_exhausted"] == 1.0


def test_evl_publish_real_clock_budget_bounds_the_wall_time(tmp_path, monkeypatch):
    """Over budget with the REAL clock: a 0.4 s budget against a relay that
    never answers ends in well under a second, as BackboneOutage."""
    monkeypatch.setenv(outage.ENV_BUDGET, "0.4")
    stub = _PublishStub(failures=10_000)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    t0 = time.monotonic()
    with pytest.raises(BackboneOutage):
        mesh.send_state(_artifact(5))
    assert time.monotonic() - t0 < 3.0
    assert stub.calls == 1  # no new RPC after the retry sleep consumes the budget


def test_evl_publish_attempt_cap_is_honoured_for_the_drain(tmp_path, monkeypatch):
    _NoSleep(monkeypatch)
    stub = _PublishStub(failures=3)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneOutage, match="exhausted=attempts"):
        mesh.send_state(_artifact(6), attempts=1, timeout_s=30)
    assert stub.calls == 1
    assert mesh.conn.metrics.get("evl_publish_retries", 0.0) == 0.0   # nothing was retried


def test_evl_publish_ingest_busy_does_not_spend_the_outage_budget(tmp_path, monkeypatch):
    """S1 backpressure (``evl_refused:ingest_busy``) from a live relay for
    longer than the outage budget is waited out, not a BackboneOutage."""
    monkeypatch.setenv(outage.ENV_BUDGET, "0.3")
    monkeypatch.setenv("MESH_EVL_INGEST_BUSY_BASE_S", "0.05")
    monkeypatch.setenv("MESH_EVL_INGEST_BUSY_CAP_S", "0.05")
    stub = _PublishStub(nacks=["evl_refused:ingest_busy"] * 16)   # ~0.8 s of busy > 0.3 s budget
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    t0 = time.monotonic()
    out = mesh.send_state(_artifact(7))
    assert time.monotonic() - t0 >= 0.6
    assert out["status"] == "stored" and stub.calls == 17
    assert mesh.conn.metrics["evl_publish_ingest_busy"] == 16.0
    assert mesh.conn.metrics.get("evl_publish_outage_budget_exhausted", 0.0) == 0.0
    assert outage.OUTAGE_CLOCK.since() is None


def test_evl_publish_mixed_busy_refusal_keeps_the_outage_budget(tmp_path, monkeypatch):
    """Only the EXACT ingest_busy refusal is healthy backpressure."""
    _NoSleep(monkeypatch)
    monkeypatch.setenv(outage.ENV_BUDGET, "0")
    stub = _PublishStub(nacks=["evl_refused:commit_timeout,ingest_busy"] * 5)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneOutage):
        mesh.send_state(_artifact(8))
    assert stub.calls == 1
    assert mesh.conn.metrics.get("evl_publish_ingest_busy", 0.0) == 0.0


def test_evl_publish_ingest_busy_has_its_own_ceiling(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_EVL_INGEST_BUSY_BASE_S", "0.02")
    monkeypatch.setenv("MESH_EVL_INGEST_BUSY_MAX_S", "0.1")
    monkeypatch.setenv(outage.ENV_BUDGET, "2")   # the ceiling, not the outage budget, ends it
    stub = _PublishStub(nacks=["evl_refused:ingest_busy"] * 10_000)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneOutage, match="applier busy"):
        mesh.send_state(_artifact(9))
    assert mesh.conn.metrics["evl_publish_ingest_busy_ceiling"] == 1.0


def test_evl_publish_non_transient_status_raises_without_retry(tmp_path, monkeypatch):
    waits = _NoSleep(monkeypatch)
    stub = _PublishStub(failures=[_RpcError(grpc.StatusCode.FAILED_PRECONDITION, "stale_generation:a:live=b")])
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneError, match="FAILED_PRECONDITION"):
        mesh.send_state(_artifact(7))
    assert stub.calls == 1 and waits.delays == []
    stub = _PublishStub(failures=[_RpcError(grpc.StatusCode.UNIMPLEMENTED)])
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneError, match="UNIMPLEMENTED"):
        mesh.send_state(_artifact(8))


# -------------------------------------------------------------- _deliver --


class _DeliverStub:
    def __init__(self, *, failures=0, nacks=()):
        self.failures = int(failures)
        self.nacks = list(nacks)
        self.calls = 0

    def Deliver(self, frames, timeout=None):
        list(frames)
        self.calls += 1
        if self.calls <= self.failures:
            raise _unavailable()
        if self.nacks:
            return types.SimpleNamespace(accepted=False, duplicate=False, sequence=0, error=self.nacks.pop(0))
        return types.SimpleNamespace(accepted=True, duplicate=False, sequence=3, error="")


def test_deliver_survives_refused_connections_and_transient_nacks(tmp_path, monkeypatch):
    waits = _NoSleep(monkeypatch)
    mesh = _mesh(tmp_path, shm=False)
    mesh._stop = None
    stub = _DeliverStub(failures=7, nacks=["relay failed: StatusCode.UNAVAILABLE"])
    mesh.conn.stub = stub
    ack = mesh._deliver(dest=3, payload=b"x" * 10, kind="evidence_batch", idem="i1")
    assert ack.accepted and stub.calls == 9
    assert len(waits.delays) == 8
    assert mesh.conn.metrics["deliver_retries"] == 8.0
    assert mesh.conn.metrics["deliver_transient_nacks"] == 1.0
    assert mesh.conn.metrics.get("deliver_failures", 0.0) == 0.0


def test_deliver_returns_refused_ack_past_the_budget_never_raises(tmp_path, monkeypatch):
    _NoSleep(monkeypatch)
    monkeypatch.setenv(outage.ENV_BUDGET, "0")
    mesh = _mesh(tmp_path, shm=False)
    mesh._stop = None
    mesh.conn.stub = _DeliverStub(failures=10)
    ack = mesh._deliver(dest=1, payload=b"x", kind="state", idem="i2")
    assert not ack.accepted and "deliver failed after retries" in ack.error
    assert mesh.conn.metrics["deliver_failures"] == 1.0
    # a terminal NACK comes back to the caller untouched, no retry
    mesh.conn.stub = stub = _DeliverStub(nacks=["ownership_fenced: composer 0 is fenced"])
    ack = mesh._deliver(dest=1, payload=b"x", kind="state", idem="i3")
    assert not ack.accepted and "ownership_fenced" in ack.error and stub.calls == 1


# -------------------------------------------------------------- register --


def _conn():
    conn = object.__new__(BackboneConnection)
    conn.run_id, conn.composer_id, conn.node_id = "run", 0, 0
    conn.weight, conn.region, conn.world_size, conn.node_count = 1.0, "relay_d", 2, 1
    conn.membership_epoch, conn.timeout_s = 0, 120.0
    conn.metrics, conn._metrics_lock = {}, threading.Lock()
    conn.bus = None
    return conn


class _RegisterStub:
    def __init__(self, failures, *, accept=True, error=""):
        self.failures, self.calls, self.accept, self.error = failures, 0, accept, error

    def Register(self, request, timeout=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise _unavailable()
        return types.SimpleNamespace(accepted=self.accept, error=self.error, membership_epoch=4,
                                     peer_backbones=["a", "b"], world_size=2)


def test_register_waits_out_a_relay_restart(monkeypatch):
    waits = _NoSleep(monkeypatch)
    conn = _conn()
    conn.stub = _RegisterStub(failures=9)   # the old loop gave up after 5 in ~6 s
    conn.register()
    assert conn.stub.calls == 10 and len(waits.delays) == 9
    assert conn.relay_member_seq == 4 and conn.peer_backbones == ["a", "b"]
    assert conn.metrics["register_retries"] == 9.0 and conn.metrics["registrations"] == 1.0


def test_register_over_budget_is_a_backbone_outage(monkeypatch):
    _NoSleep(monkeypatch)
    monkeypatch.setenv(outage.ENV_BUDGET, "0")
    conn = _conn()
    conn.stub = _RegisterStub(failures=50)
    with pytest.raises(BackboneOutage, match="backbone register failed"):
        conn.register()
    assert conn.stub.calls == 1
    # a refusal from a live relay is still terminal at once
    conn = _conn()
    conn.stub = _RegisterStub(failures=0, accept=False, error="run sealed")
    with pytest.raises(BackboneError, match="refused registration"):
        conn.register()
    assert conn.stub.calls == 1


# ---------------------------------------------------------- _await_result --


class _FetchStub:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def FetchResult(self, request, timeout=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise _unavailable()
        chunk = types.SimpleNamespace(status=client_mod.pb.ResultChunk.READY, payload=b"\x00" * 4,
                                      included_digests=b"", header=types.SimpleNamespace(dtype="f32"))
        chunk.HasField = lambda name: name == "header"
        return iter([chunk])


def test_await_result_rides_out_a_relay_restart_inside_the_round_deadline(monkeypatch):
    waits = _NoSleep(monkeypatch)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    conn = _conn()
    conn.stub = _FetchStub(failures=6)
    coll = BackboneCollective(conn, deadline_s=300)
    blob, included = coll._await_result("r1", time.monotonic())
    assert blob == b"\x00" * 4 and conn.stub.calls == 7
    assert waits.delays[:4] == [0.25, 0.5, 1.0, 2.0]
    assert conn.metrics["result_fetch_retries"] == 6.0


def test_await_result_stays_a_timeout_error_past_the_round_deadline(monkeypatch):
    _NoSleep(monkeypatch)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    conn = _conn()
    conn.stub = _FetchStub(failures=10**6)
    coll = BackboneCollective(conn, deadline_s=0.05)
    with pytest.raises(TimeoutError, match="relay unreachable"):
        coll._await_result("r2", time.monotonic())
    assert conn.metrics["result_timeouts"] == 1.0


# --------------------------------------------------------- _evl_fetch_blob --


def test_blob_fetch_grpc_fallback_retries_transient_then_gives_up_short(tmp_path, monkeypatch):
    _NoSleep(monkeypatch)
    monkeypatch.setenv("MESH_EVL_BLOB_OUTAGE_BUDGET_S", "0")
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    calls = {"n": 0}

    class _Stub:
        def FetchBlob(self, request, timeout=None):
            calls["n"] += 1
            raise _unavailable()

    mesh.conn.stub = mesh._evl_stub_obj = _Stub()
    item = types.SimpleNamespace(cid="ab" * 16, nbytes=4, url="")
    with pytest.raises(BackboneError, match="unavailable"):
        mesh._evl_fetch_blob(item)
    assert calls["n"] == 1     # zero budget: one try; non-fatal to the caller either way
    assert mesh.conn.metrics["evl_blob_fetch_failed"] == 1.0


# ---------------------------------------------- mailbox_retired: drop --


def test_evidence_batch_to_a_retired_mailbox_is_dropped_not_fatal(tmp_path, monkeypatch, capsys):
    """Relay task (parallel): `mailbox_retired: composer <id> has no liveness
    for <n>s` on an evidence_batch Deliver. Sender: drop the batch, count
    evidence_dropped_dead_owner, one log line per owner per minute, never
    retry, never raise."""
    mesh = _mesh(tmp_path, shm=False, composer_id=0, world_size=16)
    _local_liveness(mesh, monkeypatch, age=200)
    mesh._evidence_windowed = False
    mesh._pack_evidence_payload = lambda artifacts: (b"batch", "idem-1")
    calls = []

    def deliver(*, dest, payload, kind, idem):
        calls.append((dest, kind))
        return types.SimpleNamespace(accepted=False, duplicate=False, sequence=0,
                                     error=f"mailbox_retired: composer {dest} has no liveness for 95s")

    mesh._deliver = deliver
    rows = [_artifact(1), _artifact(1, new=3)]      # expert 1 -> owner 1, not us
    out = mesh.send_evidence_batch(rows)
    assert out["status"] == "dropped_dead_owner" and out["count"] == 2 and out["owner"] == 1
    assert calls == [(1, "evidence_batch")]          # exactly one attempt, no retry
    assert mesh.conn.metrics["evidence_dropped_dead_owner"] == 2.0
    assert mesh.conn.metrics.get("evidence_sent", 0.0) == 0.0
    mesh.send_evidence_batch(rows)
    assert mesh.conn.metrics["evidence_dropped_dead_owner"] == 4.0
    out_text = capsys.readouterr().out
    assert out_text.count("evidence_dropped_dead_owner=") == 1   # per owner per minute
    # any other refusal keeps the pre-existing contract (raise -> publisher requeue)
    mesh._deliver = lambda **kw: types.SimpleNamespace(accepted=False, duplicate=False, sequence=0,
                                                       error="ownership_fenced: composer 0 is fenced")
    with pytest.raises(BackboneError, match="refused evidence"):
        mesh.send_evidence_batch(rows)


# Review regressions: use a shared fake clock, including RPC execution time.
def _fake_retry_clock(monkeypatch):
    clock = _Clock()
    shared = OutageClock(now=clock.now)

    def factory(lane, **kw):
        kw.setdefault("clock", shared)
        kw.update(now=clock.now, sleep=clock.sleep, stop=None)
        return OutageRetry(lane, **kw)

    monkeypatch.setattr(client_mod, "OutageRetry", factory)
    monkeypatch.setattr(client_mod, "OutageClock", lambda: OutageClock(now=clock.now))
    return clock, shared


@pytest.mark.parametrize("code", outage.RETRY_LIMITED_STATUS_NAMES)
@pytest.mark.parametrize("lane", ["register", "publish", "deliver"])
@pytest.mark.parametrize("failures", [2, 10])
def test_second_tier_retries_then_recovers_or_stops_at_five(tmp_path, monkeypatch, code, lane, failures):
    clock, _ = _fake_retry_clock(monkeypatch)
    calls = []

    def rpc(*args, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) <= failures:
            raise _RpcError(getattr(grpc.StatusCode, code))
        return types.SimpleNamespace(accepted=True, duplicate=False, sequence=1,
                                     error="", membership_epoch=4, peer_backbones=[], world_size=2)

    if lane == "register":
        conn = _conn()
        conn.stub = types.SimpleNamespace(Register=rpc)
        send = conn.register
    else:
        stub = types.SimpleNamespace(PublishState=rpc, Deliver=rpc)
        mesh = _evl_mesh(tmp_path, monkeypatch, stub)
        send = (lambda: mesh.send_state(_artifact(1))) if lane == "publish" else (
            lambda: mesh._deliver(dest=1, payload=b"x", kind="state", idem="x"))
    if failures < 5:
        send()
        assert len(calls) == failures + 1
    elif lane == "deliver":
        assert not send().accepted
        assert len(calls) == 5
    else:
        with pytest.raises(BackboneOutage):
            send()
        assert len(calls) == 5
    assert clock.t - 1000 < 60


@pytest.mark.parametrize("lane", ["register", "publish", "deliver"])
def test_second_tier_wall_budget_and_rpc_deadlines(tmp_path, monkeypatch, lane):
    clock, _ = _fake_retry_clock(monkeypatch)
    calls = []

    def rpc(*args, timeout):
        calls.append(timeout)
        clock.sleep(min(timeout, 25))
        raise _RpcError(grpc.StatusCode.INTERNAL)

    conn = _conn()
    conn.stub = types.SimpleNamespace(Register=rpc)
    if lane == "register":
        send = conn.register
    else:
        mesh = _evl_mesh(tmp_path, monkeypatch, types.SimpleNamespace(PublishState=rpc, Deliver=rpc))
        mesh.deliver_timeout_s = 120
        send = (lambda: mesh.send_state(_artifact(1))) if lane == "publish" else (
            lambda: mesh._deliver(dest=1, payload=b"x", kind="state", idem="x"))
    if lane == "deliver":
        assert not send().accepted
    else:
        with pytest.raises(BackboneOutage):
            send()
    assert len(calls) == 3
    assert clock.t - 1000 == pytest.approx(60)
    assert calls[-1] < 10


def test_second_tier_preserves_drain_single_attempt(tmp_path, monkeypatch):
    clock, _ = _fake_retry_clock(monkeypatch)
    stub = _PublishStub(failures=[_RpcError(grpc.StatusCode.UNKNOWN)] * 10)
    mesh = _evl_mesh(tmp_path, monkeypatch, stub)
    with pytest.raises(BackboneOutage, match="exhausted=attempts"):
        mesh.send_state(_artifact(1), attempts=1, timeout_s=30)
    assert stub.calls == 1 and not clock.slept


def test_register_has_fresh_budget_after_other_lane_exhausts(monkeypatch):
    clock, shared = _fake_retry_clock(monkeypatch)
    shared.note_failure()
    clock.t += 601
    conn = _conn()
    conn.stub = _RegisterStub(failures=2)
    conn.register()
    assert conn.stub.calls == 3
    assert shared.exhausted(600)  # registration neither inherits nor clears it


def test_install_item_far_region_nack_obeys_ten_second_budget(tmp_path, monkeypatch):
    from mesh.runtime import federated_relora_evidence as evidence_mod
    from mesh.runtime import federated_relora_evidence_batch as batch_mod

    clock, _ = _fake_retry_clock(monkeypatch)
    mesh = _mesh(tmp_path, shm=False)
    mesh._ack_frozen_at, mesh._installed_through = None, 0
    mesh.deliver_timeout_s = 120
    mesh._artifact_identity_ok = lambda manifest: True
    art = types.SimpleNamespace(manifest=types.SimpleNamespace(
        composer_id=8, fold_policy_version=0, idempotency_key="row"))
    monkeypatch.setattr(evidence_mod.FederatedHeadEvidence, "from_bytes", lambda raw: art)
    monkeypatch.setattr(batch_mod, "unpack_evidence_batch", lambda payload: [b"row"])
    mesh._controller = types.SimpleNamespace(receive_evidence=lambda *args: {
        "status": "accepted", "fold_cadence": {"policies": [{"policy_version": 1}], "committed_version": 0}})
    timeouts = []

    def deliver(frames, timeout):
        list(frames)
        timeouts.append(timeout)
        clock.sleep(min(timeout, 3))
        return types.SimpleNamespace(accepted=False, error="relay failed: UNAVAILABLE")

    mesh.conn.stub = types.SimpleNamespace(Deliver=deliver)
    mesh._install_item(1, types.SimpleNamespace(kind="evidence_batch"), b"batch")
    assert clock.t - 1000 == pytest.approx(10)
    assert max(timeouts) <= 10 and timeouts[-1] < 3
    assert mesh._installed_through == 1
    assert mesh.conn.metrics.get("item_install_failures", 0) == 0
    assert mesh.conn.metrics.get("evidence_frame_failures", 0) == 0


def _local_liveness(mesh, monkeypatch, *, age):
    from collections import deque
    from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController

    monkeypatch.setenv("MESH_FEDERATED_RELORA_NODE_SPAN", "8")
    monkeypatch.setattr(client_mod.time, "time", lambda: 1000.0)
    ctl = object.__new__(FederatedReLoRAAsyncController)
    ctl._peer_source_steps = {} if age is None else {0: (10, 1000.0 - age)}
    ctl._dropped_unspoolable = deque()
    mesh._controller = ctl
    return ctl


@pytest.mark.parametrize("age", [None, 10, 120])
def test_direct_retirement_requires_local_death_and_accounts_identities(tmp_path, monkeypatch, age):
    mesh = _mesh(tmp_path, shm=False, composer_id=0, world_size=16)
    ctl = _local_liveness(mesh, monkeypatch, age=age)
    mesh._evidence_windowed = False
    mesh._pack_evidence_payload = lambda artifacts: (b"batch", "idem")
    mesh._deliver = lambda **kw: types.SimpleNamespace(accepted=False,
        error="mailbox_retired: composer 1 has no liveness for 95s")
    rows = [_artifact(1), _artifact(1, new=3)]
    if age is None or age < 95:
        with pytest.raises(BackboneError, match="mailbox_retired"):
            mesh.send_evidence_batch(rows)  # publisher failure path requeues
        assert not ctl._dropped_unspoolable
        assert mesh.conn.metrics.get("evidence_publish_dropped", 0) == 0
    else:
        mesh.send_evidence_batch(rows)
        assert list(ctl._dropped_unspoolable) == [a.manifest.idempotency_key for a in rows]
        assert mesh.conn.metrics["evidence_publish_dropped"] == 2
        committed, discarded = [], []
        ctl._prepared_uploads = {
            a.manifest.idempotency_key: types.SimpleNamespace(
                snapshot=types.SimpleNamespace(key=a.manifest.key)) for a in rows
        }
        ctl._pending_keys = {a.manifest.key for a in rows}
        ctl._metrics = {}
        ctl.bridge = types.SimpleNamespace(commit_local_evidence_upload=committed.append,
                                           discard_local_snapshot=discarded.append)
        ctl.evidence_publisher = types.SimpleNamespace(poll=lambda **kw: (
            [types.SimpleNamespace(artifact=a) for a in rows], []))
        ctl._poll_evidence_publisher(completed_step=10)
        assert committed == []
        assert len(discarded) == 2
        assert not ctl._prepared_uploads and not ctl._pending_keys
        assert not ctl._dropped_unspoolable
    assert mesh.conn.metrics.get("evidence_sent", 0) == 0


@pytest.mark.parametrize("age", [None, 10, 150])
def test_windowed_retirement_uses_real_pump_and_local_liveness(tmp_path, monkeypatch, age):
    mesh = _mesh(tmp_path, shm=False, composer_id=0, world_size=16)
    _local_liveness(mesh, monkeypatch, age=age)
    ack = types.SimpleNamespace(accepted=False, error="mailbox_retired: composer 1 has no liveness for 120s")
    art = types.SimpleNamespace(manifest=types.SimpleNamespace(
        key=_artifact(1).manifest.key, composer_id=0, snapshot_sequence=1))
    entry = {"future": types.SimpleNamespace(done=lambda: True, result=lambda: ack),
             "sent_at": time.monotonic(), "idem": "i", "artifacts": [art],
             "entries": [(art, time.monotonic(), 0)], "bytes": 5}
    outbox = {"pending": {}, "inflight": [entry]}
    mesh._evidence_outboxes = {1: outbox}
    mesh._evidence_window_inflight = 0  # inspect the requeue before the refill
    mesh._evidence_hol_alarm_s = 1000
    mesh._pump_evidence_outbox(1)
    assert not outbox["inflight"]
    if age is None or age < 120:
        assert len(outbox["pending"]) == 1
        assert mesh.conn.metrics.get("evidence_dropped_dead_owner", 0) == 0
        # The existing three-attempt cap also applies to disputed retirements.
        outbox["pending"].clear()
        entry["entries"] = [(art, time.monotonic(), 2)]
        outbox["inflight"] = [entry]
        mesh._pump_evidence_outbox(1)
        assert not outbox["pending"]
        assert mesh.conn.metrics["evidence_publish_dropped"] == 1
    else:
        assert not outbox["pending"]
        assert mesh.conn.metrics["evidence_dropped_dead_owner"] == 1
        assert mesh.conn.metrics["evidence_publish_dropped"] == 1


@pytest.mark.parametrize("lane", ["epoch_nack", "repair_request"])
def test_control_delivery_obeys_thirty_second_budget(tmp_path, monkeypatch, lane):
    clock, _ = _fake_retry_clock(monkeypatch)
    mesh = _mesh(tmp_path, shm=False)
    mesh.deliver_timeout_s = 120
    timeouts = []

    def deliver(frames, timeout):
        list(frames)
        timeouts.append(timeout)
        clock.sleep(min(timeout, 12))
        return types.SimpleNamespace(accepted=False, error="relay failed: UNAVAILABLE")

    mesh.conn.stub = types.SimpleNamespace(Deliver=deliver)
    if lane == "epoch_nack":
        mesh._maybe_send_epoch_nack(types.SimpleNamespace(composer_id=1, membership_epoch=-1))
    else:
        mesh._controller = types.SimpleNamespace(state_receiver=types.SimpleNamespace(
            _repair_required={_artifact(1).manifest.key}))
        mesh._pump_repair_requests(now=1000)
    assert len(timeouts) == 3
    assert clock.t - 1000 == pytest.approx(30)
    assert max(timeouts) <= 30 and timeouts[-1] < 12
