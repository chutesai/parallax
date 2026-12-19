"""A joining learner may fetch export blobs from an untrusted mirror and keep them on disk.

On the first real launch-shape run a cold join pulled about 64 GB through three relays at
12-60 MiB/s (three small signed reads in flight, a relay answering each from Python), every
restart without a local checkpoint pulled all of it again, and two joiners halved each
other.  Export blobs are content addressed, so they can come from anywhere:

* inside an export read a mirror is asked before the relays, the bytes are checked against
  the CID, and a mirror that lies or is down only sends the read on to the relays;
* with a write-through cache an interrupted or repeated join reads from disk and asks
  neither the mirror nor a relay;
* outside an export read (the control, head and trunk blobs of steady state) nothing changes:
  no mirror request, nothing kept on disk.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.participant.reads import ParticipantReads
from mesh.runtime.committed_reads import ReadBudget
from mesh.wire import ids

BINDING = {"run_genesis_id": "1" * 32, "run_id": "2" * 32, "lineage_id": "3" * 32}
PEER = "relay-peer"


def _blob(i: int, size: int = 70_000) -> tuple[bytes, bytes]:
    raw = (i.to_bytes(4, "big") * (size // 4 + 1))[:size]
    return ids.cid(raw), raw


class _Relay:
    def __init__(self, blobs):
        self.blobs, self.calls = dict(blobs), []

    def get(self, cid, *, head_cid, deadline, cancel, max_bytes):
        self.calls.append(cid)
        return PEER, self.blobs[cid]


def _reads(relay) -> tuple[ParticipantReads, object]:
    keeper = SimpleNamespace(store=SimpleNamespace(get=lambda cid: None))
    reads = ParticipantReads(keeper, binding=BINDING, participant_id="a" * 64, incarnation=1,
                             timeout_s=30.0, blob_get=relay.get, local_blob_dirs=())
    cut = SimpleNamespace(_limit=1 << 20, head_cid=b"h", budget=ReadBudget(time.monotonic() + 30.0),
                          _check_current=lambda: None, relay_set=lambda: {"entries": [{"peer_id": PEER}]})
    return reads, reads._make_blob_fetch({"cut": cut})


@pytest.fixture()
def mirror(tmp_path: Path):
    from mesh.participant import blob_mirror
    root = tmp_path / "mirror_root"
    root.mkdir()
    server = blob_mirror.serve(root, "127.0.0.1", 0)
    hits = []
    handler = server.RequestHandlerClass
    original = handler.do_GET

    def counted(self):
        hits.append(self.path)
        return original(self)

    handler.do_GET = counted
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(root=root, url=f"http://127.0.0.1:{server.server_address[1]}", hits=hits)
    finally:
        server.shutdown()
        server.server_close()


def test_export_read_takes_blobs_from_the_mirror_and_keeps_them(tmp_path: Path, mirror):
    blobs = dict(_blob(i) for i in range(6))
    for cid, raw in blobs.items():
        (mirror.root / cid.hex()).write_bytes(raw)
    relay = _Relay(blobs)
    reads, fetch = _reads(relay)
    cache = tmp_path / "cache"
    reads.use_local_sources(cache_dirs=(cache,), mirror_urls=(mirror.url,), cache_write=True)
    with reads.export_read_scope():
        for cid, raw in blobs.items():
            assert fetch(cid) == raw
    assert relay.calls == [], "a relay was asked for a blob the mirror holds"
    assert reads.mirror_fetches == 6 and reads.mirror_bytes == sum(map(len, blobs.values()))
    assert sorted(p.name for p in cache.iterdir()) == sorted(c.hex() for c in blobs)

    # A second join of the same machine: mirror gone, relays must not be needed either.
    dead_relay = _Relay({})
    reads2, fetch2 = _reads(dead_relay)
    reads2.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=True)
    before = len(mirror.hits)
    with reads2.export_read_scope():
        for cid, raw in blobs.items():
            assert fetch2(cid) == raw
    assert dead_relay.calls == [] and len(mirror.hits) == before
    assert reads2.local_cache_hits == 6


def test_interrupted_download_resumes_from_what_is_on_disk(tmp_path: Path, mirror):
    blobs = dict(_blob(i) for i in range(8))
    relay = _Relay(blobs)
    cache = tmp_path / "cache"
    reads, fetch = _reads(relay)
    reads.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=True)
    order = list(blobs)
    with reads.export_read_scope():
        for cid in order[:5]:
            fetch(cid)
    # The process dies here.  A leftover temporary file must never be served as a blob.
    (cache / f".{order[5].hex()}.999.1.tmp").write_bytes(b"partial")
    relay2 = _Relay(blobs)
    reads2, fetch2 = _reads(relay2)
    reads2.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=True)
    with reads2.export_read_scope():
        for cid in order:
            assert fetch2(cid) == blobs[cid]
    assert relay2.calls == order[5:], "blobs already on disk were downloaded again"


def test_lying_or_dead_mirror_only_falls_through_to_the_relays(tmp_path: Path, mirror):
    good_cid, good = _blob(1)
    (mirror.root / good_cid.hex()).write_bytes(b"x" * len(good))  # right name, wrong bytes
    truncated_cid, truncated = _blob(2)
    (mirror.root / truncated_cid.hex()).write_bytes(truncated[:100])
    absent_cid, absent = _blob(3)
    relay = _Relay({good_cid: good, truncated_cid: truncated, absent_cid: absent})
    reads, fetch = _reads(relay)
    cache = tmp_path / "cache"
    reads.use_local_sources(cache_dirs=(cache,), mirror_urls=(mirror.url, "http://127.0.0.1:9"), cache_write=True)
    with reads.export_read_scope():
        assert fetch(good_cid) == good
        assert fetch(truncated_cid) == truncated
        assert fetch(absent_cid) == absent
    assert relay.calls == [good_cid, truncated_cid, absent_cid]
    assert reads.blob_mirror.rejected == 2
    for cid, raw in ((good_cid, good), (truncated_cid, truncated), (absent_cid, absent)):
        assert (cache / cid.hex()).read_bytes() == raw, "the cache must hold verified bytes only"

    # A corrupted cache file is not trusted either.
    (cache / good_cid.hex()).write_bytes(b"y" * len(good))
    relay2 = _Relay({good_cid: good})
    reads2, fetch2 = _reads(relay2)
    reads2.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=False)
    with reads2.export_read_scope():
        assert fetch2(good_cid) == good
    assert relay2.calls == [good_cid]

    # With write-through the damaged file is repaired by the fetch that had to replace it.
    relay3 = _Relay({good_cid: good})
    reads3, fetch3 = _reads(relay3)
    reads3.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=True)
    with reads3.export_read_scope():
        assert fetch3(good_cid) == good
    assert (cache / good_cid.hex()).read_bytes() == good
    relay4 = _Relay({})
    reads4, fetch4 = _reads(relay4)
    reads4.use_local_sources(cache_dirs=(cache,), mirror_urls=(), cache_write=True)
    with reads4.export_read_scope():
        assert fetch4(good_cid) == good
    assert relay4.calls == []


def test_steady_state_reads_ask_no_mirror_and_keep_nothing(tmp_path: Path, mirror):
    cid, raw = _blob(7)
    (mirror.root / cid.hex()).write_bytes(raw)
    relay = _Relay({cid: raw})
    reads, fetch = _reads(relay)
    cache = tmp_path / "cache"
    reads.use_local_sources(cache_dirs=(cache,), mirror_urls=(mirror.url,), cache_write=True)
    assert fetch(cid) == raw
    assert relay.calls == [cid] and mirror.hits == [] and list(cache.iterdir()) == []


def test_default_reads_have_no_mirror_and_no_cache(tmp_path: Path):
    cid, raw = _blob(9)
    relay = _Relay({cid: raw})
    reads, fetch = _reads(relay)
    assert reads.blob_mirror is None and reads.blob_cache_write_dir is None and reads.local_blob_dirs == ()
    with reads.export_read_scope():
        assert fetch(cid) == raw
    assert relay.calls == [cid]


def test_mirror_serves_only_content_addressed_names(tmp_path: Path, mirror):
    import http.client
    from urllib.parse import urlsplit
    (mirror.root / "secret.txt").write_text("no")
    (mirror.root.parent / "outside").write_text("no")
    cid, raw = _blob(4)
    (mirror.root / cid.hex()).write_bytes(raw)
    conn = http.client.HTTPConnection(urlsplit(mirror.url).netloc, timeout=5)
    for path, want in ((f"/{cid.hex()}", 200), ("/secret.txt", 404), ("/../outside", 404), ("/", 404),
                       (f"/{cid.hex()[:-1]}g", 404)):
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == want, path
        if want == 200:
            assert body == raw


def test_local_options_file_is_validated(tmp_path: Path):
    from mesh.participant import local_options as LO
    assert LO.load(tmp_path) == {}
    LO.reset()
    assert LO.get("construct_from_checkpoint") is False and LO.get("blob_mirror_urls") == []
    LO.write(tmp_path, {"construct_from_checkpoint": True, "blob_mirror_urls": ["http://h:1"],
                        "blob_cache_dirs": [str(tmp_path)], "blob_cache_write": True})
    assert LO.install(tmp_path)["construct_from_checkpoint"] is True
    assert LO.get("blob_mirror_urls") == ["http://h:1"]
    LO.reset()
    for bad in ({"unknown": 1}, {"construct_from_checkpoint": 1}, {"blob_mirror_urls": ["ftp://x"]},
                {"blob_cache_write": True}, {"source_read_parallelism": 999}):
        with pytest.raises(ValueError):
            LO.validate(bad)


def test_many_readers_at_once_all_get_their_blob_from_the_mirror(tmp_path: Path, mirror):
    """With 12 or more slices in flight a learner opens that many connections in the same instant.
    Found on a local benchmark: some were refused by the server's short listen queue, and one refused
    connection set the whole mirror aside for 15 s, sending every reader back to the relays."""
    from concurrent.futures import ThreadPoolExecutor
    from mesh.participant.blob_mirror import MirrorClient
    blobs = dict(_blob(i, size=20_000) for i in range(400))
    for cid, raw in blobs.items():
        (mirror.root / cid.hex()).write_bytes(raw)
    client = MirrorClient((mirror.url,))
    with ThreadPoolExecutor(48) as pool:
        got = list(pool.map(lambda cid: client.get(cid, 1 << 20), blobs))
    assert all(raw is not None for raw in got), "a reader was sent away from a healthy mirror"
    assert client.fetches == 400 and client.rejected == 0


def test_a_mirror_that_keeps_failing_is_set_aside_but_one_failure_is_not(tmp_path: Path):
    from mesh.participant.blob_mirror import MirrorClient
    cid, _raw = _blob(5)
    client = MirrorClient(("http://127.0.0.1:9",), retry_after_s=60.0, failures_before_down=3)
    assert client.get(cid, 1 << 20) is None
    assert client._down_until == {}, "one failure must not set the mirror aside"
    assert client.get(cid, 1 << 20) is None and client.get(cid, 1 << 20) is None
    assert "http://127.0.0.1:9" in client._down_until and client.errors == 3
