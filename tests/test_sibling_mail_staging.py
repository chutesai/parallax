"""Leader sibling-mail staging: no duplicate WAN fetch, no unacked pruning.

ae48/ae49 (Review round-2, rank 1): `_leader_poll_siblings` polled each
sibling from that sibling's INSTALL ack, so every staged-but-uninstalled
row was re-downloaded over the WAN on every poll, and each repeat was
counted as received. Measured ~39.6 Mbps of duplicate fetch on one node.

The cursor must be what the leader already STAGED; `ack_through` stays the
sibling's install ack so the relay retains until installed.
"""

import time
import types

from mesh.runtime.backbone.client import BackboneExpertMesh


def _leader(tmp_path):
    obj = object.__new__(BackboneExpertMesh)
    obj._mail_shm_dir = tmp_path
    obj._shm_dir = tmp_path
    # _read_mail_ack resolves the mailbox home through the connection.
    obj.conn = types.SimpleNamespace(endpoint="relay", record=lambda *a, **k: None)
    return obj


def _stage(tmp_path, cid, seq):
    (tmp_path / f"mail-{cid}-{seq}.bin").write_bytes(b"x")


def test_staged_through_is_contiguous_run_above_ack(tmp_path):
    led = _leader(tmp_path)
    for seq in (1, 2, 3, 5):          # 4 is missing
        _stage(tmp_path, 7, seq)
    # Stops at the hole: 4 must be refetched, not stranded.
    assert led._sibling_staged_through(7, 0) == 3


def test_staged_through_ignores_other_siblings(tmp_path):
    led = _leader(tmp_path)
    _stage(tmp_path, 7, 1)
    _stage(tmp_path, 8, 2)
    assert led._sibling_staged_through(8, 0) == 0
    assert led._sibling_staged_through(8, 1) == 2


def test_nothing_staged_falls_back_to_ack(tmp_path):
    led = _leader(tmp_path)
    assert led._sibling_staged_through(7, 42) == 42


def test_lost_staged_file_is_refetched(tmp_path, monkeypatch):
    """Self-healing: derive from the filesystem, not memory.

    zeta perf: an EXTERNAL loss becomes visible once the snapshot is older
    than _SHM_STAGED_MAX_AGE_S (one sweep later at worst)."""
    from mesh.runtime.backbone import client as client_mod
    from mesh.runtime.backbone import shm_index

    clock = [1000.0]
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: clock[0])
    led = _leader(tmp_path)
    for seq in (1, 2, 3):
        _stage(tmp_path, 7, seq)
    assert led._sibling_staged_through(7, 0) == 3
    (tmp_path / "mail-7-2.bin").unlink()
    clock[0] += client_mod._SHM_STAGED_MAX_AGE_S + 0.01
    # Rewinds to the gap so 2 and 3 come back over the wire.
    assert led._sibling_staged_through(7, 0) == 1


def test_cleanup_never_prunes_unacked_mail(tmp_path):
    led = _leader(tmp_path)
    for seq in (1, 2, 3):
        _stage(tmp_path, 7, seq)
    (tmp_path / "mailack-7").write_text("1")
    old = time.time() - 10_000
    for seq in (1, 2, 3):
        p = tmp_path / f"mail-7-{seq}.bin"
        import os as _os
        _os.utime(p, (old, old))
    led._shm_cleanup(max_age_s=900.0)
    # seq 1 is installed -> prunable; 2 and 3 are NOT acked -> must survive
    assert not (tmp_path / "mail-7-1.bin").exists()
    assert (tmp_path / "mail-7-2.bin").exists()
    assert (tmp_path / "mail-7-3.bin").exists()


def test_cleanup_still_prunes_non_mail_handoff(tmp_path):
    led = _leader(tmp_path)
    other = tmp_path / "state-1.bin"
    other.write_bytes(b"x")
    import os as _os
    old = time.time() - 10_000
    _os.utime(other, (old, old))
    led._shm_cleanup(max_age_s=900.0)
    assert not other.exists()
