"""Windowed self-superseding evidence publish (atlas-f FIX B).

The per-batch blocking unary Deliver pinned every publish worker in RTT
waits (queue 64-362 deep on n1/n2), starving sibling lanes and feeding the
skew governor arrival-stale observations. The window pump must: supersede
unsent older captures per key, bound in-flight sends by count AND bytes,
retry-then-drop failures (evidence is regenerable), and alarm on
head-of-line AGE, not depth.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import torch

from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.runtime.federated_relora_evidence import (
    encode_federated_head_evidence,
)


class _FakeFuture:
    def __init__(self) -> None:
        self._done = False
        self._ack = None
        self._error = None

    def done(self) -> bool:
        return self._done

    def resolve(self, *, accepted: bool = True, error: str = "") -> None:
        self._done = True
        self._ack = SimpleNamespace(
            accepted=accepted, duplicate=False, error=error, sequence=0
        )

    def fail(self, exc: Exception) -> None:
        self._done = True
        self._error = exc

    def result(self):
        if self._error is not None:
            raise self._error
        return self._ack


class _FakeConn:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.futures: list[_FakeFuture] = []
        self.run_id = "window-test"
        self.membership_epoch = 0
        self.composer_id = 1
        self.node_id = 0

        conn = self

        class _Method:
            @staticmethod
            def future(frames, timeout=None):
                # Drain the frame iterator like grpc would.
                for _frame in frames:
                    pass
                future = _FakeFuture()
                conn.futures.append(future)
                return future

        self.stub = SimpleNamespace(Deliver=_Method())

    def record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def record_wire(self, direction: str, lane: str, size: int) -> None:
        self.metrics[f"wire_{direction}_{lane}"] = (
            self.metrics.get(f"wire_{direction}_{lane}", 0.0) + float(size)
        )


def _mesh(conn: _FakeConn, **overrides) -> BackboneExpertMesh:
    mesh = object.__new__(BackboneExpertMesh)
    mesh.conn = conn
    mesh.deliver_timeout_s = 5.0
    mesh._evidence_windowed = True
    mesh._evidence_outbox_lock = threading.Lock()
    mesh._evidence_outboxes = {}
    mesh._evidence_window_bytes = overrides.get("window_bytes", 1 << 20)
    mesh._evidence_window_inflight = overrides.get("inflight", 2)
    mesh._evidence_batch_items = overrides.get("batch_items", 1)
    mesh._evidence_hol_alarm_s = overrides.get("hol_alarm_s", 30.0)
    mesh._evidence_hol_alarmed_at = 0.0
    # Zombie-lineage defense state (atlas-g): beacon suppressed in tests.
    mesh._launch_beacon_checked = time.monotonic()
    mesh._epoch_nack_sent = {}
    mesh._epoch_nackers = {}
    return mesh


def _artifact(*, expert: int, composer: int, sequence: int):
    return encode_federated_head_evidence(
        torch.randn(8, generator=torch.Generator().manual_seed(sequence)),
        run_id="window-test",
        membership_epoch=0,
        key=ExpertStateKey(0, expert),
        composer_id=composer,
        base_version=1,
        snapshot_sequence=sequence,
        source_step=9,
        assignment_count=1,
        total_assignment_count=2,
        codec="bf16",
        block_size=1,
        base_checksum="a" * 64,
    ).artifact


def test_newer_capture_supersedes_unsent_older() -> None:
    conn = _FakeConn()
    mesh = _mesh(conn, inflight=1)
    # First send occupies the single in-flight slot.
    mesh._send_evidence_windowed(0, [_artifact(expert=0, composer=1, sequence=1)])
    assert len(conn.futures) == 1
    # Two captures of the SAME key queue while the slot is busy: the newer
    # supersedes the unsent older -- shipping it would be pure waste.
    mesh._send_evidence_windowed(0, [_artifact(expert=4, composer=1, sequence=2)])
    mesh._send_evidence_windowed(0, [_artifact(expert=4, composer=1, sequence=5)])
    assert conn.metrics["evidence_superseded_unsent"] == 1.0
    # An older duplicate arriving after the newer one is ignored outright.
    mesh._send_evidence_windowed(0, [_artifact(expert=4, composer=1, sequence=3)])
    assert conn.metrics["evidence_superseded_unsent"] == 1.0
    conn.futures[0].resolve()
    with mesh._evidence_outbox_lock:
        mesh._pump_evidence_outbox(0)
    # Exactly the newest capture of expert 4 shipped.
    assert len(conn.futures) == 2
    sent = mesh._evidence_outboxes[0]["inflight"][0]["artifacts"]
    assert [a.manifest.snapshot_sequence for a in sent] == [5]
    assert conn.metrics["evidence_sent"] == 1.0  # first batch completed


def test_window_bounds_inflight_by_count_and_bytes() -> None:
    conn = _FakeConn()
    mesh = _mesh(conn, inflight=2)
    for expert in range(6):
        mesh._send_evidence_windowed(
            0, [_artifact(expert=expert, composer=1, sequence=10 + expert)]
        )
    assert len(conn.futures) == 2  # K bound, workers never blocked on RTT
    with mesh._evidence_outbox_lock:
        assert len(mesh._evidence_outboxes[0]["pending"]) == 4
    conn.futures[0].resolve()
    conn.futures[1].resolve()
    with mesh._evidence_outbox_lock:
        mesh._pump_evidence_outbox(0)
    assert len(conn.futures) == 4  # window refilled after the reap


def test_failed_send_requeues_then_drops_at_cap() -> None:
    conn = _FakeConn()
    mesh = _mesh(conn, inflight=1)
    mesh._send_evidence_windowed(0, [_artifact(expert=0, composer=1, sequence=1)])
    for attempt in range(3):
        conn.futures[-1].resolve(accepted=False, error="relay refused")
        with mesh._evidence_outbox_lock:
            mesh._pump_evidence_outbox(0)
    # Two requeues then the drop: evidence is regenerable, the unacked-delta
    # valve forces the next capture absolute.
    assert conn.metrics["evidence_publish_dropped"] == 1.0
    with mesh._evidence_outbox_lock:
        assert not mesh._evidence_outboxes[0]["pending"]
        assert not mesh._evidence_outboxes[0]["inflight"]


def test_head_of_line_alarm_fires_on_age_not_depth() -> None:
    conn = _FakeConn()
    mesh = _mesh(conn, inflight=1, hol_alarm_s=0.0)
    mesh._send_evidence_windowed(0, [_artifact(expert=0, composer=1, sequence=1)])
    mesh._send_evidence_windowed(0, [_artifact(expert=4, composer=1, sequence=2)])
    # Backdate the queued head and pump: the alarm keys on AGE.
    with mesh._evidence_outbox_lock:
        outbox = mesh._evidence_outboxes[0]
        slot, (artifact, _at, attempts) = next(iter(outbox["pending"].items()))
        outbox["pending"][slot] = (artifact, time.monotonic() - 60.0, attempts)
        mesh._pump_evidence_outbox(0)
    assert conn.metrics["evidence_publish_hol_alarms"] == 1.0
    assert conn.metrics["evidence_publish_hol_age_s"] > 50.0
