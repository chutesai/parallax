"""Fence-on-content-round must never call `_try_commit` while holding the
round lock (51f5 relay_d wedge, 2026-09-04).

`Round.lock` is a plain non-reentrant `threading.Lock` and `_try_commit`
takes it itself. The fence path for a round that is past its envelope WITH
content used to call `_try_commit` from inside `with rnd.lock:` -- the
handler deadlocked on its own lock, the round stayed locked forever, and
every Health call (which takes each live round's lock to sum accumulator
bytes) queued behind it until the 1024-thread gRPC pool was exhausted and
every trunk RPC starved. Five rounds were wedged that way, the fleet trunk
stalled at boundary 89, and no relay logged a single line about it.

The test pins the invariant directly: when the fence path hands a content
round to `_try_commit`, the round lock is NOT held by the caller, the call
returns (FENCE_WAIT when the commit declines), and the lock is free after.
"""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("grpc")

from mesh.runtime.backbone import backbone_pb2 as pb  # noqa: E402
from mesh.runtime.backbone.server import Round  # noqa: E402
from tests.runtime.test_backbone import _boot_solo  # noqa: E402


class _ContentAccumulator:
    """Minimal accumulator shape that `_accumulator_has_content` accepts."""

    weight = 1.0
    contributors: set = set()

    def release_payloads(self) -> None:  # pragma: no cover - not reached
        pass

    def release_arrays(self) -> None:  # pragma: no cover - not reached
        pass


def test_fence_on_content_round_calls_try_commit_outside_round_lock(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "fence.db")
    try:
        state = servicer._run("fence")
        now = time.monotonic()
        rnd = Round(
            round_key="mean-past-envelope", numel=4, dtype="f32",
            created_at=now - 1000.0, deadline=now - 500.0,
            local=_ContentAccumulator(), merge="mean",
        )
        # Envelope fully elapsed: the lazily-installed grace already ran out,
        # so no GRACE/EXTEND headroom is added and the fence reaches the
        # "past the envelope WITH content" disposition.
        rnd.live_grace_until = now - 1.0
        with state.lock:
            state.rounds[rnd.round_key] = rnd

        seen: dict = {}

        def _try_commit(_state, _rnd):
            # The whole point: the caller must not be holding the round
            # lock when it hands the round to the commit path.
            seen["lock_held_by_caller"] = _rnd.lock.locked()
            seen["thread"] = threading.current_thread().name
            return False

        servicer._try_commit = _try_commit  # type: ignore[method-assign]

        header = pb.Header(
            run_id="fence", composer_id=0, round_key=rnd.round_key,
            kind="mean", idempotency_key="fence-1",
        )
        result: dict = {}

        def _run():
            result["ack"] = servicer._fence_round(header)

        worker = threading.Thread(target=_run, name="fence-caller", daemon=True)
        worker.start()
        worker.join(timeout=20.0)
        assert not worker.is_alive(), (
            "fence handler never returned -- the content-round commit path "
            "re-took the round lock it was already holding"
        )
        assert "lock_held_by_caller" in seen, "fence never reached _try_commit"
        assert seen["lock_held_by_caller"] is False
        ack = result["ack"]
        assert ack.committed is False
        assert int(ack.inclusion) == 4, "declined commit must answer FENCE_WAIT"
        assert rnd.fenced is False, "content round must never be tombstoned"
        # And the lock is actually free afterwards (no leaked acquisition).
        assert rnd.lock.acquire(timeout=1.0)
        rnd.lock.release()
        assert servicer._metrics.get("fences_deferred_content_round", 0) >= 1
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_live_commit_extend_clock_is_trunk_only(monkeypatch):
    from mesh.runtime.backbone.server import BackboneServicer

    class _R:
        def __init__(self, merge):
            self.merge = merge

    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_EXTEND_S", "120")
    monkeypatch.delenv("MESH_BACKBONE_LIVE_COMMIT_EXTEND_ALL_LANES", raising=False)
    assert BackboneServicer._live_commit_extend_s(_R("csrda")) == 120.0
    for merge in ("mean", "gather", "publish", "consensus_rda"):
        assert BackboneServicer._live_commit_extend_s(_R(merge)) == 0.0
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_EXTEND_ALL_LANES", "1")
    assert BackboneServicer._live_commit_extend_s(_R("mean")) == 120.0
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_EXTEND_S", "0")
    assert BackboneServicer._live_commit_extend_s(_R("csrda")) == 0.0


def test_live_commit_grace_is_short_for_tree_planes(monkeypatch):
    from mesh.runtime.backbone.server import BackboneServicer

    # Grace uses the instance cadence factor; an unfed instance has factor 1.
    servicer = BackboneServicer.__new__(BackboneServicer)

    class _R:
        def __init__(self, merge):
            self.merge = merge

    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "330")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_SHORT_S", "30")
    monkeypatch.delenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_ALL_LANES", raising=False)
    assert servicer._live_commit_grace_s(_R("csrda")) == 330.0
    for merge in ("mean", "gather", "publish", "consensus_rda"):
        assert servicer._live_commit_grace_s(_R(merge)) == 30.0
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_ALL_LANES", "1")
    assert servicer._live_commit_grace_s(_R("mean")) == 330.0
