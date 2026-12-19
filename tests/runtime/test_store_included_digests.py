"""Committed results remember exactly which contrib digests they folded."""

from __future__ import annotations

import os
import tempfile

from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.fabric.digest import contrib_digest, inclusion_of, pack_digests


def test_put_round_survives_restart_with_inclusion():
    d0 = contrib_digest(b"aaaa", round_key="r1", composer_id=0)
    d1 = contrib_digest(b"bbbb", round_key="r1", composer_id=1)
    blob = pack_digests([d0, d1])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "idx.sqlite")
        store = BackboneStore(path, max_bytes=1 << 20)
        store.put_round(
            run_id="run",
            round_key="r1",
            dtype="f32",
            payload=b"\x00" * 16,
            weight=2.0,
            contributors=2,
            committed_at=1.0,
            included_digests=blob,
        )
        row = store.load_round(run_id="run", round_key="r1")
        assert inclusion_of(d0, row["included_digests"])
        assert inclusion_of(d1, row["included_digests"])
        store.close()
        again = BackboneStore(path, max_bytes=1 << 20)
        row2 = again.load_round(run_id="run", round_key="r1")
        assert row2["included_digests"] == blob
        again.close()
