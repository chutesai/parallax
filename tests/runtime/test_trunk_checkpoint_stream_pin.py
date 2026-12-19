"""A checkpoint streamed to the blob store keeps its bytes until the caller
commits the row that names them.

Collection of unreferenced blobs is deferred to a worker thread. A refused
put leaves its bytes as candidates; the next put of the same content finds
the path already present and does not rewrite it. If the stream pinned the
content only after publishing, the collector could retire the bytes in
between and the checkpoint was refused ``payload_missing``. The stream now
pins every named content id when the header arrives.
"""
from __future__ import annotations

from mesh.runtime.backbone import store as store_mod
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore


def test_collector_cannot_retire_streamed_checkpoint_bytes_before_the_row_is_committed(tmp_path, monkeypatch):
    blobs = BlobStore(str(tmp_path / "blobs"))
    payload = b"SYNCER-STATE" * 4096
    cid = BlobStore.cid_of(payload)
    blobs.put(payload)                      # left behind by an earlier, refused put

    retired = []
    real_commit = store_mod._BlobStreamWriter.commit

    def commit_then_collector(self):
        out = real_commit(self)
        # the deferred collector runs exactly here: after the writer saw the
        # path present, before the caller could do anything with the result
        retired.append(blobs.detach(out[0]))
        return out

    monkeypatch.setattr(store_mod._BlobStreamWriter, "commit", commit_then_collector)
    ckpt = {"fragment_id": 0, "version": 1}
    frames = list(th.checkpoint_frames("run-x", ckpt, {"u": payload}, replicate=True))
    header, manifest, held = th.stream_checkpoint_to_blobs(frames, blobs, durable=False)
    try:
        assert [m["cid"] for m in manifest] == [cid]
        assert retired == [BlobStore.PINNED], "the collector retired bytes a checkpoint in flight names"
        assert blobs.has(cid)
    finally:
        held.close()
    # once the caller lets go (row committed or put refused) collection works again
    assert blobs.detach(cid) not in (None, BlobStore.PINNED)
