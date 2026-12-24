"""Failing-first tests for design ruling item 5: a learner's health and LEARNER_HEALTH line
must name any refusal to do its housekeeping (e.g., local checkpoint skipped for low disk or
write error; verified published-blob cache write refusal).
"""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace

from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter


class _FakeLearner:
    def __init__(self, *, checkpoint_free: bool = False):
        self._outage_enabled = True
        self.cfg = SimpleNamespace(checkpoint_free=checkpoint_free)

    def health(self) -> dict:
        return {"state": "ok", "pause": False, "stalled_fragments": 0}


class _FakeCkptWriter:
    def __init__(self):
        self._housekeeping_refusals: list[dict] = []

    def housekeeping_refusals(self) -> list[dict]:
        return list(self._housekeeping_refusals)


class _FakeBlobCache:
    def __init__(self):
        self._housekeeping_refusals: list[dict] = []

    def housekeeping_refusals(self) -> list[dict]:
        return list(self._housekeeping_refusals)


def test_learner_health_names_checkpoint_low_disk_refusal():
    """When the checkpoint writer refuses a save (low_disk_space_mid_checkpoint), trunk_health()
    and LEARNER_HEALTH must name the refusal instead of reporting plain ok."""
    adapter = LegacyTrunkAdapter.__new__(LegacyTrunkAdapter)
    adapter.learner = _FakeLearner(checkpoint_free=False)
    writer = _FakeCkptWriter()
    adapter._async_checkpoint_writer = writer
    adapter._blob_cache = None

    # Healthy baseline
    h0 = adapter.trunk_health()
    assert h0 is not None
    assert not h0.get("housekeeping_refusals")

    # Simulate low-disk checkpoint refusal
    writer._housekeeping_refusals.append({
        "kind": "local_checkpoint",
        "reason": "low_disk_space_mid_checkpoint",
        "step": 227,
    })
    h1 = adapter.trunk_health()
    assert h1 is not None
    refs = h1.get("housekeeping_refusals")
    assert isinstance(refs, list) and len(refs) == 1, h1
    assert refs[0]["reason"] == "low_disk_space_mid_checkpoint"

    buf = io.StringIO()
    with redirect_stdout(buf):
        adapter._report_trunk_health()
    out = buf.getvalue()
    assert "LEARNER_HEALTH " in out, f"expected LEARNER_HEALTH emission on housekeeping refusal, got: {out!r}"
    payload = json.loads(out.split("LEARNER_HEALTH ", 1)[1].strip())
    assert payload["trunk"]["housekeeping_refusals"][0]["reason"] == "low_disk_space_mid_checkpoint"

    # Once housekeeping succeeds again, clearing the refusal emits a fresh LEARNER_HEALTH line
    writer._housekeeping_refusals.clear()
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        adapter._report_trunk_health()
    out2 = buf2.getvalue()
    assert "LEARNER_HEALTH " in out2, "expected LEARNER_HEALTH emission when housekeeping refusal clears"
    payload2 = json.loads(out2.split("LEARNER_HEALTH ", 1)[1].strip())
    assert not payload2["trunk"].get("housekeeping_refusals")


def test_async_checkpoint_writer_records_and_clears_housekeeping_refusal(tmp_path):
    """Real AsyncLocalCheckpointWriter records a housekeeping refusal on _alert(low_disk_space*)
    and exposes it via housekeeping_refusals()."""
    from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter

    w = AsyncLocalCheckpointWriter(root_dir=tmp_path / "ckpts", min_free_bytes=10**18)
    try:
        assert hasattr(w, "housekeeping_refusals"), "AsyncLocalCheckpointWriter must expose housekeeping_refusals()"
        assert w.housekeeping_refusals() == []
        w._alert({"reason": "low_disk_space_mid_checkpoint", "step": 42})
        refs = w.housekeeping_refusals()
        assert len(refs) == 1 and refs[0]["reason"] == "low_disk_space_mid_checkpoint"
    finally:
        w.close()


def test_published_blob_cache_records_housekeeping_refusal_on_write_failure(tmp_path, monkeypatch):
    """Real PublishedBlobCache names any refusal to write a verified blob into the cache."""
    from mesh.runtime.published_blob_cache import PublishedBlobCache, b2_cid_of

    cache = PublishedBlobCache(tmp_path / "cache")
    assert hasattr(cache, "housekeeping_refusals"), "PublishedBlobCache must expose housekeeping_refusals()"
    assert cache.housekeeping_refusals() == []

    # Force OSError (e.g. ENOSPC) when writing to cache
    import mesh.runtime.published_blob_cache as pbc

    def _fail_write(*_a, **_kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pbc, "_atomic_write_file", _fail_write)
    data = b"verified-blob-payload"
    cid = b2_cid_of(data)
    ok = cache.put_b2(cid, data)
    assert ok is False
    refs = cache.housekeeping_refusals()
    assert len(refs) == 1 and refs[0]["reason"] == "blob_cache_write_refused", refs

    # Wired into LegacyTrunkAdapter.trunk_health()
    adapter = LegacyTrunkAdapter.__new__(LegacyTrunkAdapter)
    adapter.learner = _FakeLearner(checkpoint_free=True)
    adapter._async_checkpoint_writer = None
    adapter._blob_cache = cache
    h = adapter.trunk_health()
    assert h is not None
    assert any(r["reason"] == "blob_cache_write_refused" for r in h.get("housekeeping_refusals", [])), h
