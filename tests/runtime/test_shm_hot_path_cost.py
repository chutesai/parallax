"""zeta perf (2026-09-23): shm hand-off hot paths must not scale with the
directory size, and the cheaper paths must not lose, duplicate or strand a
state or mail hand-off.

Evidence: r32C ShmDirIndex rebuilt + lexists-validated a ~7.1k-file owner
directory per sibling per sweep and per decode item; owner rank-0 training
thread GIL-waited 22% of py-spy samples (+3.3-4.0 s/step on owners).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import client as client_mod
from mesh.runtime.backbone import shm_index
from mesh.runtime.backbone.client import BackboneExpertMesh, _mail_encode
from mesh.runtime.backbone.shm_index import ShmDirIndex
from tests.runtime.test_state_shm_handoff import _artifact, _mesh_stub

REPO = Path(__file__).resolve().parents[2]


class _Counts:
    """Count directory enumerations and per-file metadata syscalls."""

    def __init__(self, monkeypatch, directory: Path) -> None:
        self.scandir = 0
        self.lexists = 0
        self.file_stats = 0
        real_scandir, real_lexists, real_stat = os.scandir, os.path.lexists, Path.stat
        d = os.fspath(directory)

        def scandir(path=".", *a, **k):
            if os.fspath(path) == d:
                self.scandir += 1
            return real_scandir(path, *a, **k)

        def lexists(path):
            self.lexists += 1
            return real_lexists(path)

        def stat(path, *a, **k):
            if os.fspath(path) != d:
                self.file_stats += 1
            return real_stat(path, *a, **k)

        monkeypatch.setattr(os, "scandir", scandir)
        monkeypatch.setattr(os.path, "lexists", lexists)
        monkeypatch.setattr(Path, "stat", stat)


def _leader(tmp_path: Path) -> BackboneExpertMesh:
    obj = object.__new__(BackboneExpertMesh)
    obj._mail_shm_dir = tmp_path
    obj._shm_dir = tmp_path
    obj._mail_shm_seen = set()
    obj._cursor = 0
    obj.conn = types.SimpleNamespace(
        composer_id=0, endpoint="relay", record=lambda *a, **k: None
    )
    return obj


def _populate(directory: Path, n_state: int, n_mail_per_cid: int, cids=range(1, 8)) -> None:
    for i in range(n_state):
        (directory / f"k{i}_v{i}.bin").write_bytes(b"x")
    for cid in cids:
        for seq in range(1, n_mail_per_cid + 1):
            (directory / f"mail-{cid}-{seq}.bin").write_bytes(b"x")


@pytest.mark.parametrize("n_state,n_mail", [(200, 30), (3300, 560)])
def test_sibling_sweep_cost_is_independent_of_directory_size(tmp_path, monkeypatch, n_state, n_mail):
    """7 siblings x 20 sweeps, each writing a new row: zero enumerations,
    zero lexists, and a staged-through that tracks the leader's own writes
    immediately (no duplicate WAN fetch)."""
    _populate(tmp_path, n_state, n_mail)
    led = _leader(tmp_path)
    for cid in range(1, 8):  # prime the snapshot once
        assert led._sibling_staged_through(cid, 0) == n_mail
    # Freeze the staleness clock: the refresh cadence is covered elsewhere.
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: 0.0)
    led._shm_indexes[os.fspath(tmp_path)]._checked_at = 0.0
    counts = _Counts(monkeypatch, tmp_path)
    for sweep in range(20):
        for cid in range(1, 8):
            staged = led._sibling_staged_through(cid, 0)
            assert staged == n_mail + sweep
            led._write_poll_mail(cid, staged + 1, pb.Header(), b"p")
    assert counts.scandir == 0
    assert counts.lexists == 0
    # staged-through walks only the contiguous run and never stats files; the
    # only per-file syscall is _write_poll_mail's own existence probe.
    assert counts.file_stats == 20 * 7


@pytest.mark.parametrize("n_files", [200, 6000])
def test_state_scan_stats_only_unseen_files(tmp_path, monkeypatch, n_files):
    mesh = _mesh_stub(tmp_path, leader=False)
    _populate(tmp_path, 0, n_files // 7)
    for key in ("a", "b"):
        art = _artifact(key)
        (tmp_path / f"{art.manifest.idempotency_key}.bin").write_bytes(art.to_bytes())
    mesh._shm_scan()
    assert mesh._controller.received == ["a", "b"]
    counts = _Counts(monkeypatch, tmp_path)
    for _ in range(10):
        mesh._shm_scan()
    assert counts.file_stats == 0      # every state name is seen; mail is skipped
    assert counts.lexists == 0
    assert mesh._controller.received == ["a", "b"]


def test_nonleader_mail_scan_does_not_touch_other_composers_files(tmp_path, monkeypatch):
    _populate(tmp_path, 3000, 400, cids=range(1, 8))
    mesh = _leader(tmp_path)
    mesh.conn.composer_id = 3
    rows = mesh._scan_poll_mail
    for seq in range(1, 401):
        (tmp_path / f"mail-3-{seq}.bin").write_bytes(_mail_encode(pb.Header(), b"x", seq))
    assert [r[0] for r in rows()] == list(range(1, 401))
    counts = _Counts(monkeypatch, tmp_path)
    for _ in range(10):
        assert rows() == []
    assert counts.file_stats == 0 and counts.lexists == 0


def test_handoff_scan_and_cleanup_are_rate_limited(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(client_mod.time, "monotonic", lambda: clock[0])
    mesh = types.SimpleNamespace(_shm_dir=tmp_path, _is_node_leader=True,
                                 conn=types.SimpleNamespace(record=lambda *a, **k: None))
    calls = {"scan": 0, "cleanup": 0}
    mesh._shm_scan = lambda: calls.__setitem__("scan", calls["scan"] + 1)
    mesh._shm_cleanup = lambda: calls.__setitem__("cleanup", calls["cleanup"] + 1)
    handoff = types.MethodType(BackboneExpertMesh._scan_shm_handoff, mesh)
    for _ in range(1000):          # decode loop under load: one call per item
        handoff()
    assert calls == {"scan": 1, "cleanup": 1}
    clock[0] += client_mod._SHM_SCAN_INTERVAL_S
    handoff()
    assert calls == {"scan": 2, "cleanup": 1}
    clock[0] += client_mod._SHM_CLEANUP_INTERVAL_S
    handoff()
    assert calls == {"scan": 3, "cleanup": 2}


def test_own_writes_and_unlinks_are_immediate_external_ones_bounded(tmp_path, monkeypatch):
    clock = [50.0]
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: clock[0])
    led = _leader(tmp_path)
    assert led._sibling_staged_through(5, 0) == 0
    led._write_poll_mail(5, 1, pb.Header(), b"x")
    led._write_poll_mail(5, 2, pb.Header(), b"x")
    assert led._sibling_staged_through(5, 0) == 2          # own writes: at once
    (tmp_path / "mail-5-3.bin").write_bytes(b"x")          # external (another rank)
    (tmp_path / "mail-5-1.bin").unlink()                   # external loss
    assert led._sibling_staged_through(5, 0) == 2          # still inside the bound
    clock[0] += client_mod._SHM_STAGED_MAX_AGE_S
    assert led._sibling_staged_through(5, 0) == 0          # hole at 1 -> refetch
    assert led._sibling_staged_through(5, 1) == 3
    # The leader's own cleanup unlink is reflected without a rescan.
    old = time.time() - 10_000
    for seq in (2, 3):
        os.utime(tmp_path / f"mail-5-{seq}.bin", (old, old))
    (tmp_path / "mailack-5").write_text("2")
    led._shm_cleanup(max_age_s=900.0)
    assert not (tmp_path / "mail-5-2.bin").exists() and (tmp_path / "mail-5-3.bin").exists()
    assert led._sibling_staged_through(5, 1) == 1


def test_restart_rebuilds_from_disk_and_floor_purge_updates_index(tmp_path):
    led = _leader(tmp_path)
    for seq in (1, 2, 3):
        led._write_poll_mail(4, seq, pb.Header(), b"x")
    # A restarted process has no memory: a fresh object must derive the same.
    fresh = _leader(tmp_path)
    assert fresh._sibling_staged_through(4, 0) == 3
    # Non-leader floor purge of a previous process's mail drops it from the
    # index at once (no phantom staged rows).
    reader = _leader(tmp_path)
    reader.conn.composer_id = 4
    reader._shm_floor_ns = time.time_ns() + 10**12
    reader._shm_indexes = fresh._shm_indexes
    assert reader._scan_poll_mail() == []
    assert not list(tmp_path.glob("mail-4-*.bin"))
    assert fresh._sibling_staged_through(4, 0) == 0


def test_index_matches_directory_after_concurrent_threads(tmp_path):
    """In-process races: a decode-like thread refreshing, a sweep thread
    writing (note) and a cleanup thread unlinking (discard)."""
    index = ShmDirIndex(tmp_path)
    stop = threading.Event()

    def refresher():
        while not stop.is_set():
            index.names()
            time.sleep(0.0002)

    def writer():
        for i in range(400):
            p = tmp_path / f"mail-1-{i}.bin"
            t = tmp_path / f".mail-1-{i}.bin.tmp"
            t.write_bytes(b"x")
            t.replace(p)
            index.note(p)

    def deleter():
        for i in range(0, 400, 3):
            p = tmp_path / f"mail-1-{i}.bin"
            while not p.exists():
                time.sleep(0.0005)
            p.unlink()
            index.discard(p)

    threads = [threading.Thread(target=f) for f in (refresher, writer, deleter)]
    for t in threads:
        t.start()
    threads[1].join()
    threads[2].join()
    stop.set()
    threads[0].join()
    truth = {p.name for p in tmp_path.glob("*.bin")}
    # Own mutations only: the cached view is exact without any rescan.
    assert index.mail_group(1, max_age_s=3600) == truth
    assert index.names() == truth


_WRITER = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    from tests.runtime.test_state_shm_handoff import _artifact
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import _mail_encode
    d = Path({d!r}); wid = {wid}
    for i in range(60):
        art = _artifact(f"w{{wid}}-{{i}}")
        name = f"{{art.manifest.idempotency_key}}.bin"
        tmp = d / f".{{name}}.{{os.getpid()}}.tmp"
        tmp.write_bytes(art.to_bytes()); tmp.replace(d / name)
        seq = wid * 1000 + i
        tmp = d / f".mail-9-{{seq}}.{{os.getpid()}}.tmp"
        tmp.write_bytes(_mail_encode(pb.Header(), b"m", seq)); tmp.replace(d / f"mail-9-{{seq}}.bin")
        # A decoy another rank prunes right away (cleanup/purge analogue).
        (d / f"decoy-{{wid}}-{{i}}.bin").write_bytes(b"not-an-artifact")
        (d / f"decoy-{{wid}}-{{i}}.bin").unlink()
        time.sleep(0.002)
    """
)


def test_cross_process_writers_and_deleters_lose_and_duplicate_nothing(tmp_path):
    """Three OTHER processes publish state + mail (rename into place) and
    delete decoys while this process scans with the production cadence
    knobs. Every state artifact installs exactly once; every mail row is
    delivered exactly once, in numeric order within each scan."""
    follower = _mesh_stub(tmp_path, leader=False)
    reader = _leader(tmp_path)
    reader.conn.composer_id = 9
    procs = [
        subprocess.Popen([sys.executable, "-c", _WRITER.format(repo=str(REPO), d=str(tmp_path), wid=w)])
        for w in (1, 2, 3)
    ]
    mail = []

    def drain():
        follower._shm_scan()
        batch = [r[0] for r in reader._scan_poll_mail()]
        assert batch == sorted(batch)
        mail.extend(batch)

    while any(p.poll() is None for p in procs):
        drain()
        time.sleep(0.003)
    assert all(p.returncode == 0 for p in procs)
    time.sleep(client_mod._SHM_STAGED_MAX_AGE_S + 0.15)
    drain()
    drain()
    expected_state = sorted(f"w{w}-{i}" for w in (1, 2, 3) for i in range(60))
    assert sorted(follower._controller.received) == expected_state
    assert len(follower._controller.received) == len(set(follower._controller.received))
    expected_mail = sorted(w * 1000 + i for w in (1, 2, 3) for i in range(60))
    assert sorted(mail) == expected_mail and len(mail) == len(set(mail))


def test_nonleader_mail_scan_never_returns_a_stale_empty(tmp_path, monkeypatch):
    """An empty scan sends the poll loop to sleep for poll_wait: the mail scan
    is exact (stamp-validated), whatever the staleness clock says."""
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: 7.0)   # frozen clock
    mesh = _leader(tmp_path)
    mesh.conn.composer_id = 2
    (tmp_path / "mail-2-1.bin").write_bytes(_mail_encode(pb.Header(), b"x", 1))
    assert [r[0] for r in mesh._scan_poll_mail()] == [1]
    # Written by the leader process right after our (cached) snapshot.
    (tmp_path / "mail-2-2.bin").write_bytes(_mail_encode(pb.Header(), b"x", 2))
    assert [r[0] for r in mesh._scan_poll_mail()] == [2]


def _decode_stub(tmp_path, events):
    import queue
    mesh = types.SimpleNamespace(
        _shm_dir=tmp_path, _is_node_leader=False, _stop=threading.Event(),
        _decode_queue=queue.Queue(), _decode_bytes_lock=threading.Lock(),
        _decode_pending_bytes=0,
        conn=types.SimpleNamespace(record=lambda *a, **k: None),
    )
    mesh._shm_scan = lambda: events.append("scan")
    mesh._shm_cleanup = lambda: events.append("cleanup")
    mesh._load_relora_spill = lambda seq, payload: payload
    mesh._install_item = lambda seq, header, payload: events.append(f"install:{header.kind}")
    mesh._scan_shm_handoff = types.MethodType(BackboneExpertMesh._scan_shm_handoff, mesh)
    mesh._decode_loop = types.MethodType(BackboneExpertMesh._decode_loop, mesh)
    return mesh


def test_state_items_still_scan_shm_first_inside_the_throttle(tmp_path, monkeypatch):
    """Review r1 P0: a queued state patch v+1 must not install before an SHM
    predecessor v that is already on disk -- the throttle is bypassed for
    state-bearing items (exact pre-throttle order), evidence stays throttled."""
    monkeypatch.setattr(client_mod.time, "monotonic", lambda: 500.0)
    events: list[str] = []
    mesh = _decode_stub(tmp_path, events)
    mesh._shm_scan_due = 10_000.0            # throttle window is open
    for kind in ("evidence_batch", "state", "evidence", "state_batch", "state_keyframe"):
        mesh._decode_queue.put((1, pb.Header(kind=kind), b"x"))
    mesh._decode_pending_bytes = 5
    mesh._stop.set()                          # drain what is queued, then exit
    mesh._decode_loop()
    installs = [i for i, e in enumerate(events) if e.startswith("install:")]
    kinds = [events[i].split(":", 1)[1] for i in installs]
    assert kinds == ["evidence_batch", "state", "evidence", "state_batch", "state_keyframe"]
    for i in installs:
        if events[i].split(":", 1)[1].startswith("state"):
            assert events[i - 1] == "scan", events
        else:
            assert events[i - 1] != "scan", events


def test_nonsplit_batch_with_state_forces_the_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod.time, "monotonic", lambda: 500.0)
    events: list[str] = []
    mesh = _decode_stub(tmp_path, events)
    mesh._recv_split = False
    mesh.poll_wait_ms = 0
    mesh._shm_scan_due = 10_000.0
    ingest = types.MethodType(BackboneExpertMesh._ingest_poll_items, mesh)
    ingest([(1, pb.Header(kind="evidence"), b"x")])
    assert events == ["install:evidence"]
    ingest([(2, pb.Header(kind="evidence"), b"x"), (3, pb.Header(kind="state"), b"x")])
    assert events[1:] == ["scan", "install:evidence", "install:state"]


def test_drain_refused_replay_reoffers_mail_from_a_warm_index(tmp_path):
    """The poll loop's rewind drops names from _mail_shm_seen; the cached
    snapshot must re-offer those files without waiting for a rescan."""
    mesh = _leader(tmp_path)
    mesh.conn.composer_id = 6
    for seq in (1, 2):
        (tmp_path / f"mail-6-{seq}.bin").write_bytes(_mail_encode(pb.Header(), b"x", seq))
    assert [r[0] for r in mesh._scan_poll_mail()] == [1, 2]
    mesh._mail_shm_seen = {"mail-6-1.bin"}    # installed_through == 1
    assert [r[0] for r in mesh._scan_poll_mail()] == [2]


def test_nonleader_mail_scan_refreshes_when_cached_names_are_all_gone(tmp_path, monkeypatch):
    """Review r2 P1: a warm snapshot holds only a file another rank has since
    purged, while a new file has appeared."""
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: 9.0)   # frozen clock
    mesh = _leader(tmp_path)
    mesh.conn.composer_id = 2
    stale = tmp_path / "mail-2-5.bin"
    stale.write_bytes(_mail_encode(pb.Header(), b"x", 5))
    client_mod._shm_index_of(mesh, tmp_path).names()               # warm snapshot
    stale.unlink()                                                  # purged elsewhere
    (tmp_path / "mail-2-6.bin").write_bytes(_mail_encode(pb.Header(), b"x", 6))
    assert [r[0] for r in mesh._scan_poll_mail()] == [6]
    # An undecodable file is attempted once per scan, never spun on.
    (tmp_path / "mail-2-7.bin").write_bytes(b"garbage")
    assert mesh._scan_poll_mail() == []


def test_restarting_rank_boot_purge_is_seen_by_a_warm_leader_index(tmp_path, monkeypatch):
    clock = [3.0]
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: clock[0])
    led = _leader(tmp_path)
    for seq in (1, 2, 3):
        led._write_poll_mail(8, seq, pb.Header(), b"x")
    assert led._sibling_staged_through(8, 0) == 3
    # Another rank restarts in the same generation: boot purge of everything
    # older than its floor (all of the leader's staged mail).
    assert client_mod._purge_stale_same_generation_files(tmp_path, time.time_ns() + 10**12) == 3
    clock[0] += client_mod._SHM_STAGED_MAX_AGE_S
    assert led._sibling_staged_through(8, 0) == 0     # refetch from the ack


def test_shm_predecessor_installs_before_a_queued_dependent_patch(tmp_path, monkeypatch):
    """Real _shm_scan + real decode loop: patch v already on SHM, dependent
    patch v+1 queued from the wire, inside the throttle window."""
    import queue
    monkeypatch.setattr(client_mod.time, "monotonic", lambda: 500.0)
    mesh = _mesh_stub(tmp_path, leader=False)
    order = mesh._controller.received
    art = _artifact("v")
    (tmp_path / f"{art.manifest.idempotency_key}.bin").write_bytes(art.to_bytes())
    mesh._stop = threading.Event()
    mesh._decode_queue = queue.Queue()
    mesh._decode_bytes_lock = threading.Lock()
    mesh._decode_pending_bytes = 1
    mesh._shm_scan_due = 10_000.0                     # a scan just ran
    mesh._load_relora_spill = lambda seq, payload: payload
    mesh._install_item = lambda seq, header, payload: order.append("v+1")
    mesh._scan_shm_handoff = types.MethodType(BackboneExpertMesh._scan_shm_handoff, mesh)
    mesh._decode_queue.put((2, pb.Header(kind="state"), b"x"))
    mesh._stop.set()
    types.MethodType(BackboneExpertMesh._decode_loop, mesh)()
    assert order == ["v", "v+1"]


def test_restaged_earlier_mail_is_delivered_before_a_cached_later_one(tmp_path, monkeypatch):
    """Review r3 P0: the index is warm with seq 2 (another thread refreshed it);
    the leader then restages seq 1. The scan must deliver 1, 2 in order --
    never 2 alone (a dependent state patch at 2 would be refused and acked)."""
    monkeypatch.setattr(shm_index.time, "monotonic", lambda: 11.0)  # frozen clock
    mesh = _leader(tmp_path)
    mesh.conn.composer_id = 4
    (tmp_path / "mail-4-2.bin").write_bytes(_mail_encode(pb.Header(kind="state"), b"b", 2))
    index = client_mod._shm_index_of(mesh, tmp_path)
    index.names(max_age_s=3600)                  # warm: {2}
    tmp = tmp_path / ".mail-4-1.bin.99.tmp"
    tmp.write_bytes(_mail_encode(pb.Header(kind="state"), b"a", 1))
    tmp.replace(tmp_path / "mail-4-1.bin")        # atomic restage by the leader
    assert [r[0] for r in mesh._scan_poll_mail()] == [1, 2]
