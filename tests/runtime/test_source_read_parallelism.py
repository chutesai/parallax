"""A learner may read its export with more than three slices in flight.

On the real run a joining learner's processes were nearly idle (rank 4 percent of a core,
supervisor waiting on about four reads) while about 64 GB arrived at 12-90 MiB/s: three 512 KiB
slices in flight is the ceiling the base code sets between the training process and its
supervisor.  ``source_read_parallelism`` is a learner-local option; without it the limits
are the base ones (three slices, four outstanding bridge requests).
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mesh.participant import local_options as LO
from mesh.wire import ids


@pytest.fixture(autouse=True)
def _reset():
    LO.reset()
    yield
    LO.reset()


class RankClient:  # the reader checks the class name of its bridge client
    def __init__(self, payload):
        self.payload = payload
        self.endpoint = SimpleNamespace(cancel=threading.Event())
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def request(self, op, body):
        from mesh.runtime.fleet_native_artifacts import SLICE_BYTES
        assert op == 'NativeSourceRead'
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        raw = self.payload[body['offset']:body['offset'] + SLICE_BYTES]
        return dict(source=body['source'], cid=body['cid'], offset=body['offset'], size=len(self.payload), raw=raw)


def _peak_slices_in_flight():
    from mesh.runtime.fleet_native_artifacts import RankNativeArtifacts, SLICE_BYTES
    payload = bytes(range(256)) * (SLICE_BYTES * 24 // 256)
    reader = object.__new__(RankNativeArtifacts)
    reader.client = RankClient(payload)
    reader.cid = ids.cid(b'root')
    assert reader._read(ids.cid(payload), len(payload)) == payload
    return reader.client.peak


def test_base_limits_are_unchanged():
    from mesh.node_supervisor import rank_bridge
    from mesh.runtime import fleet_native_artifacts as A
    assert A.source_read_parallelism() == 3 and rank_bridge.max_outstanding() == rank_bridge.MAX_OUTSTANDING == 4
    assert _peak_slices_in_flight() == 3


def test_learner_choice_raises_slices_in_flight(tmp_path):
    from mesh.node_supervisor import rank_bridge
    from mesh.runtime import fleet_native_artifacts as A
    LO.write(tmp_path, {'source_read_parallelism': 12})
    LO.install(tmp_path)
    assert A.source_read_parallelism() == 12 and rank_bridge.max_outstanding() == 13
    assert _peak_slices_in_flight() == 12


def test_a_low_value_never_goes_below_the_base(tmp_path):
    from mesh.node_supervisor import rank_bridge
    from mesh.runtime import fleet_native_artifacts as A
    LO.write(tmp_path, {'source_read_parallelism': 1})
    LO.install(tmp_path)
    assert A.source_read_parallelism() == 3 and rank_bridge.max_outstanding() == 4
