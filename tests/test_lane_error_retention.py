"""b129 OOM RCA: lane workers that keep an exception to surface it later
(owner master lane, fold pipeline / sidecar, poll lane) must not keep the
failing frame's tensors alive through it. gc is disabled: refcounting alone
must free them."""

from __future__ import annotations

import contextlib
import gc
import time
import weakref

import pytest
import torch

from mesh.model.federated_relora_fold_pipeline import FoldPipeline
from mesh.model.federated_relora_owner_lane import OwnerMasterLane, OwnerMasterLaneFailed


@contextlib.contextmanager
def _gc_off():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def _failing(refs, message):
    def boom():
        held = torch.zeros(4096)   # a frame local on the failing traceback
        refs.append(weakref.ref(held))
        raise RuntimeError(message)

    return boom


def test_owner_lane_error_keeps_no_frame_tensors():
    refs: list = []
    with _gc_off():
        lane = OwnerMasterLane()
        try:
            lane.submit(runtime_key=1, land=_failing(refs, "landing failed"))
            with pytest.raises(OwnerMasterLaneFailed, match="landing failed") as info:
                lane.drain()
            # the stored error still surfaces with its traceback ...
            assert info.value.__cause__ is not None
            assert info.value.__cause__.__traceback__ is not None
            # ... but no frame of it keeps the landing's tensors
            assert refs and all(ref() is None for ref in refs)
        finally:
            lane.close()


def test_fold_pipeline_error_ticket_keeps_no_frame_tensors():
    refs: list = []
    with _gc_off():
        p = FoldPipeline(max_age_steps=10, log=lambda _m: None)
        try:
            bad = p.submit("bad", 1, _failing(refs, "tail exploded"), step=1)
            assert p.drain(5.0)
            assert bad.error is not None and "tail exploded" in str(bad.error)
            assert refs and all(ref() is None for ref in refs)
            out = p.take(step=2, live_base_of=lambda k: 1)
            assert out[0].status == "error" and "tail exploded" in out[0].reason
        finally:
            p.close()


def test_poll_lane_boundary_reraise_drops_its_frame_reference():
    from mesh.runtime.async_expert_state import detach_exception_frames

    refs: list = []
    with _gc_off():
        try:
            _failing(refs, "poll failed")()
        except RuntimeError as err:
            detach_exception_frames(err)
            kept = err
        assert kept.__traceback__ is not None          # still printable
        assert refs and all(ref() is None for ref in refs)
