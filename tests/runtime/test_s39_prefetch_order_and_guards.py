"""Tests for S39 Item 4 (M4) + L1 + L4:
1. M4: stream.prefetch_next() MUST run strictly AFTER the post-fetch permission()
   check in both spark_gb10 and spark_native backends, so a hold/revocation
   arriving during pull() prevents any background Issue/prefetch from starting.
2. L1: Deferred non-finite loss check runs inside recording(...) in spark_gb10,
   so FAA samples are not retained for a non-finite batch.
3. L4: An exception from io_pool.submit() in AsyncLocalCheckpointWriter marks
   the job failed without killing the writer thread or deadlocking enqueue_chunk.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest
import torch

from mesh.runtime import fleet_native_faa_samples as faa_samples
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.wire.status import DynError, DynStatus as D
from tests.runtime.test_s37_step_loop_overhead import _make_backend


@pytest.mark.parametrize(
    "backend_mod_name",
    ["mesh.backends.spark_gb10.backend", "mesh.participant.backends.spark_native.backend"],
)
def test_prefetch_next_runs_strictly_after_post_fetch_permission(backend_mod_name: str):
    """Happy path order: pre-pull permission -> pull -> post-fetch permission -> prefetch_next.
    Hold during pull: post-fetch permission raises REFUSED_STATE and prefetch_next is NEVER called."""
    backend, stream = _make_backend(backend_mod_name, rows=2, microbatch_rows=1)
    events: list[str] = []

    orig_pull = stream.pull
    orig_prefetch = stream.prefetch_next
    orig_perm = backend.permission

    def spy_pull():
        events.append("pull")
        return orig_pull()

    def spy_prefetch():
        events.append("prefetch_next")
        return orig_prefetch()

    def spy_perm():
        events.append("permission")
        return orig_perm()

    stream.pull = spy_pull
    stream.prefetch_next = spy_prefetch
    backend.permission = spy_perm

    res = backend.step()
    assert res.optimizer_applied is True
    pull_idx = events.index("pull")
    pf_idx = events.index("prefetch_next")
    # Post-fetch permission MUST occur strictly between pull and prefetch_next!
    between = events[pull_idx + 1 : pf_idx]
    assert "permission" in between, f"expected post-fetch permission before prefetch_next, got {events}"

    # Now inject a hold that lands DURING pull(): post-fetch permission MUST refuse
    # BEFORE prefetch_next() is ever invoked!
    events.clear()
    hold_active = False

    def pull_then_hold():
        nonlocal hold_active
        events.append("pull")
        hold_active = True
        return orig_pull()

    def perm_checking_hold():
        events.append("permission")
        if hold_active:
            raise DynError(D.REFUSED_STATE, "operator hold arrived during pull")
        return orig_perm()

    stream.pull = pull_then_hold
    backend.permission = perm_checking_hold

    with pytest.raises(DynError) as exc:
        backend.step()
    assert exc.value.status == D.REFUSED_STATE
    assert "prefetch_next" not in events, f"prefetch_next must NOT run when post-fetch permission fails: {events}"


def test_deferred_non_finite_loss_fails_inside_recording_block(monkeypatch):
    """L1: when multi-microbatch loss is non-finite, the check raises INSIDE
    with recording(...), so recording exits with an exception and retains nothing."""
    exit_exc_types: list[type | None] = []

    @contextmanager
    def spy_recording(sink, backend, batch, capture, *, cancel=None):
        exc_seen = None
        try:
            yield
        except BaseException as exc:
            exc_seen = type(exc)
            raise
        finally:
            exit_exc_types.append(exc_seen)

    monkeypatch.setattr(faa_samples, "recording", spy_recording)

    def _nan_on_second(mb_idx, loss):
        if mb_idx == 1:
            return loss * 0.0 + float("nan")
        return loss

    backend, _stream = _make_backend(
        "mesh.backends.spark_gb10.backend",
        rows=4,
        microbatch_rows=1,
        loss_hook=_nan_on_second,
    )
    with pytest.raises(DynError):
        backend.step()
    assert exit_exc_types == [DynError], (
        f"non-finite loss check must raise inside recording(...), saw {exit_exc_types}"
    )


def test_async_checkpoint_io_pool_submit_failure_does_not_deadlock_or_kill_writer(tmp_path: Path):
    """L4: if io_pool.submit raises (e.g. cannot start thread), the writer marks the
    job failed, releases queued bytes, stays alive, cleans up, and accepts later jobs."""
    ckpt_root = tmp_path / "ckpts"
    writer = AsyncLocalCheckpointWriter(root_dir=ckpt_root, min_free_bytes=0, keep_count=2, io_workers=2)
    try:
        assert writer.begin(step=1, tokens=100) is True
        # Patch async_checkpoint.ThreadPoolExecutor.submit to fail on the first job.
        import mesh.runtime.async_checkpoint as ac_mod

        with mock.patch.object(ac_mod.ThreadPoolExecutor, "submit", side_effect=RuntimeError("cannot start thread")):
            writer.enqueue_chunk("01" * 32, b"x" * 1024)
            writer.finish(
                manifest_bytes=b"m",
                digest_hex="11" * 32,
                meta_payload={"steps": 1, "tokens": 100},
                data_cursor={},
                trunk_state_dict=None,
            )
            assert writer.wait_idle(timeout=5.0) is True

        assert not (ckpt_root / "latest.json").exists()
        assert writer._thread.is_alive(), "writer thread must survive io_pool.submit failure"
        assert writer._active is False

        # Subsequent checkpoint job MUST still succeed cleanly!
        assert writer.begin(step=2, tokens=200) is True
        writer.enqueue_chunk("02" * 32, b"y" * 1024)
        writer.finish(
            manifest_bytes=b"m2",
            digest_hex="22" * 32,
            meta_payload={"steps": 2, "tokens": 200},
            data_cursor={},
            trunk_state_dict=None,
        )
        assert writer.wait_idle(timeout=5.0) is True
        assert (ckpt_root / "latest.json").is_file()
    finally:
        writer.close()
