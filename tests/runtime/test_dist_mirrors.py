"""The distribution tier of the trunk lane (sealed ``legacy_trunk_home.dist_mirrors``; DIST_TIER.md).

Every mirror here is a PROCESS of its own (``python -m mesh.runtime.trunk_syncer.dist mirror``); hostile
and broken mirrors are the separate implementations of ``mesh/participant/backends/synthetic/dist_faults.py``;
the client without a sealed key is the separate attacker of ``tests/runtime/_dist_attacker.py``. The test
process plays the operator (it holds the distribution key: it signs lists and pushes) and reads results.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from nacl.signing import SigningKey

REPO = Path(__file__).resolve().parents[2]
RUN = "dist-test-run"


def _dist():
    from mesh.runtime.trunk_syncer import dist       # imported late: before the module exists every test fails, none errors

    return dist


class Tier:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.key = SigningKey.generate()
        self.sealed = {"v": 1, "keys": [bytes(self.key.verify_key).hex()], "k": 1, "push_wait_ms": 1500, "push_grace_ms": 100,
                       "list_ttl_s": 60, "mirror_timeout_ms": 1500, "avoid_s": 30}
        self.sealed_path = tmp / "sealed.json"
        self.sealed_path.write_text(json.dumps(self.sealed), encoding="utf-8")
        self.procs: dict[str, subprocess.Popen] = {}
        self.urls: dict[str, str] = {}
        self.seq = 0
        self._closers: list = []

    @property
    def cfg(self):
        return _dist().config_from_sealed(self.sealed)

    def start(self, name: str, *, fault: str = "", extra: list[str] | None = None, port: int = 0, nofile: int = 0) -> str:
        port_file = self.tmp / f"{name}.port.json"
        module = "mesh.participant.backends.synthetic.dist_faults" if fault else "mesh.runtime.trunk_syncer.dist"
        cmd = [sys.executable, "-m", module, "mirror", "--directory", str(self.tmp / f"store_{name}"), "--run-id", RUN,
               "--sealed-json", str(self.sealed_path), "--port-file", str(port_file), "--port", str(port),
               "--status-out", str(self.tmp / f"{name}.status.json")] + (["--fault", fault] if fault else []) + list(extra or [])
        def _limit() -> None:                            # the mirror is started under a low limit on open files
            import resource
            resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, 4096))

        proc = subprocess.Popen(cmd, cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1"),
                                stdout=open(self.tmp / f"{name}.log", "wb"), stderr=subprocess.STDOUT,
                                preexec_fn=(_limit if nofile else None))
        self.procs[name] = proc
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not port_file.is_file():
            assert proc.poll() is None, (self.tmp / f"{name}.log").read_text()
            time.sleep(0.05)
        url = f"http://127.0.0.1:{json.loads(port_file.read_text())['port']}"
        self.urls[name] = url
        return url

    def kill(self, name: str) -> None:
        proc = self.procs.pop(name)
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)

    def health(self, name: str) -> dict:
        conn = http.client.HTTPConnection(urlsplit(self.urls[name]).netloc, timeout=5)
        try:
            conn.request("GET", "/health")
            return json.loads(conn.getresponse().read())
        finally:
            conn.close()

    def publish_list(self, names: list[str], *, ttl_s: int = 60, hand_to: list[str] | None = None) -> bytes:
        """The operator's director, one pass, with the mirrors named (no probe: the test decides who is listed).
        The list is handed to the mirrors it names and to ``hand_to`` (the mirrors of the list before)."""
        dist = _dist()
        self.seq += 1
        signed = dist.sign_list(self.key, run_id=RUN, seq=self.seq, mirrors=[self.urls[n] for n in names], ttl_s=ttl_s)
        for n in dict.fromkeys(list(names) + list(hand_to or [])):
            if n in self.procs:
                conn = http.client.HTTPConnection(urlsplit(self.urls[n]).netloc, timeout=5)
                try:
                    conn.request("PUT", "/list", body=signed)
                    conn.getresponse().read()
                except OSError:
                    pass
                finally:
                    conn.close()
        return signed

    def follower(self, bootstrap: list[str], signed: bytes | None = None):
        dist = _dist()
        f = dist.MirrorListFollower(self.cfg, RUN, bootstrap, start=False)
        if signed is not None:
            assert f.offer(signed)
        else:
            f.refresh()
        self._closers.append(f.stop)
        return f

    def pusher(self, follower):
        p = _dist().MirrorPusher(self.cfg, RUN, self.key, follower)
        self._closers.append(p.close)
        return p

    def fetcher(self, follower, node_id: int = 7):
        return _dist().MirrorFetcher(self.cfg, RUN, node_id, follower)

    def close(self) -> None:
        for fn in self._closers:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass
        for proc in self.procs.values():
            proc.send_signal(signal.SIGKILL)
        for proc in self.procs.values():
            proc.wait(timeout=10)


@pytest.fixture()
def tier(tmp_path: Path):
    t = Tier(tmp_path)
    try:
        yield t
    finally:
        t.close()


def _blob(n: int = 20_000) -> tuple[str, bytes]:
    blob = os.urandom(n)
    return _dist().cid_of_bytes(blob), blob


def _first(fetcher, urls: list[str]) -> str:
    """The mirror of ``urls`` this fetcher asks first."""
    return fetcher._order(urls)[0]


def _node_that_prefers(tier: Tier, follower, url: str, among: list[str]) -> int:
    for node_id in range(1, 500):
        if _first(tier.fetcher(follower, node_id), among) == url:
            return node_id
    raise AssertionError("no node id prefers that mirror")


# ---------------------------------------------------------------- the sealed key and the list

def test_the_sealed_key_is_absent_by_default_and_bad_values_are_refused():
    dist = _dist()
    from mesh.control import trunk_authority as ta

    assert dist.config_from_sealed(None) is None and dist.config_from_sealed({}) is None
    key = bytes(SigningKey.generate().verify_key).hex()
    good = {"v": 1, "keys": [key]}
    cfg = dist.config_from_sealed(good)
    assert (cfg.k, cfg.push_wait_ms, cfg.list_ttl_s) == (1, 1500, 120)
    for bad in ({"v": 2, "keys": [key]}, {"v": 1}, {"v": 1, "keys": []}, {"v": 1, "keys": ["zz" * 32]}, dict(good, k=-1),
                dict(good, k=True), dict(good, push_wait_ms=10 ** 9), dict(good, surprise=1), dict(good, list_ttl_s=1)):
        with pytest.raises(ValueError):
            dist.validate_sealed(bad)
    # without the key a learner gets no fetcher and a home no pusher, whatever addresses they are handed
    assert dist.learner_fetcher(None, run_id=RUN, node_id=1, bootstrap=["http://127.0.0.1:1"]) is None
    assert dist.home_pusher(None, run_id=RUN, key_file="/nonexistent", bootstrap=["http://127.0.0.1:1"]) is None
    # with the key but no address: nothing either (every blob from the relay, as before)
    assert dist.learner_fetcher(good, run_id=RUN, node_id=1, bootstrap=[]) is None
    # the run-object validator knows the key, refuses a bad value, and refuses it beside the learner swarm
    policy = ta.lambda_profile_policy(run_id=RUN, relays=["127.0.0.1:1"], home_map="0=127.0.0.1:1", home_pubkeys={"100": key},
                                      router_family=True, expert_lane=False, small_fleet_cohort=True,
                                      install_mode="safe_point_journaled", auth_mode="fleet_ed25519")
    ro = {"run_id": RUN, "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": policy}
    assert "dist_mirrors" not in ta.validate(dict(ro))
    assert ta.validate(dict(ro, legacy_trunk_home=dict(policy, dist_mirrors=good)))["dist_mirrors"] == good
    with pytest.raises(Exception, match="dist_mirrors"):
        ta.validate(dict(ro, legacy_trunk_home=dict(policy, dist_mirrors=dict(good, k=99))))
    with pytest.raises(Exception, match="not built"):
        ta.validate(dict(ro, legacy_trunk_home=dict(policy, dist_mirrors=good, trunk_swarm={"v": 1, "seed_keys": [key]})))


def test_a_mirror_list_verifies_only_for_its_run_its_sealed_key_and_its_lifetime():
    dist = _dist()
    key, other = SigningKey.generate(), SigningKey.generate()
    keys = [bytes(key.verify_key)]
    signed = dist.sign_list(key, run_id=RUN, seq=5, mirrors=["http://127.0.0.1:9", "https://m.example/x/"], ttl_s=60, now=1000)
    lst = dist.verify_list(signed, keys, run_id=RUN, now=1001)
    assert (lst.seq, lst.expires, lst.mirrors) == (5, 1060, ("http://127.0.0.1:9", "https://m.example/x"))
    assert lst.named(0b10) == ("https://m.example/x",)
    with pytest.raises(dist.DistError, match="expired"):
        dist.verify_list(signed, keys, run_id=RUN, now=1060)
    with pytest.raises(dist.DistError, match="another run"):
        dist.verify_list(signed, keys, run_id="other", now=1001)
    with pytest.raises(dist.DistError, match="did not seal"):
        dist.verify_list(dist.sign_list(other, run_id=RUN, seq=6, mirrors=[], ttl_s=60, now=1000), keys, run_id=RUN, now=1001)
    doc = json.loads(signed)
    doc["body"] = doc["body"].replace("127.0.0.1:9", "127.0.0.1:8")
    with pytest.raises(dist.DistError, match="does not verify"):
        dist.verify_list(json.dumps(doc).encode(), keys, run_id=RUN, now=1001)
    # a follower never goes back to an older list, and a list it holds dies at its expiry
    clock = [1001.0]
    f = dist.MirrorListFollower(dist.DistConfig(keys=tuple(keys)), RUN, ["http://127.0.0.1:9"], start=False, clock=lambda: clock[0])
    assert f.offer(signed) and f.current().seq == 5
    assert not f.offer(dist.sign_list(key, run_id=RUN, seq=4, mirrors=["http://127.0.0.1:7"], ttl_s=600, now=1000))
    assert f.current().mirrors[0] == "http://127.0.0.1:9"
    clock[0] = 1061.0
    assert f.current() is None


# ---------------------------------------------------------------- the mirror

def test_a_mirror_stores_only_signed_pushes_whose_bytes_hash_to_their_name_and_serves_ranges(tier: Tier):
    dist = _dist()
    url = tier.start("a")
    signed = tier.publish_list(["a"])
    pusher = tier.pusher(tier.follower([url], signed))
    cid, blob = _blob(300_000)
    stats = pusher.push(cid, blob)
    assert stats == {dist.STAT_SEQ: 1.0, dist.STAT_MASK: 1.0}
    name = dist.name_of_cid(cid)
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=5)
    conn.request("GET", f"/b/{name}")
    resp = conn.getresponse()
    assert resp.status == 200 and resp.read() == blob
    conn.request("GET", f"/b/{name}", headers={"Range": "bytes=100000-"})          # the same connection: persistent
    resp = conn.getresponse()
    assert resp.status == 206 and resp.getheader("Content-Range") == f"bytes 100000-299999/300000" and resp.read() == blob[100000:]
    conn.request("GET", f"/b/{name}", headers={"Range": "bytes=10-19"})
    resp = conn.getresponse()
    assert resp.status == 206 and resp.read() == blob[10:20]
    conn.request("GET", "/b/" + "b2-" + "0" * 64)
    resp = conn.getresponse()
    assert resp.status == 404 and resp.read() == b""
    # the holder of the key cannot store bytes under a wrong name either
    conn.request("PUT", f"/b/{name}", body=b"x" * len(blob), headers={
        dist.AUTH_HEADER: dist.put_auth(tier.key, run_id=RUN, name=name, length=len(blob))})
    assert conn.getresponse().status == 422
    conn.close()
    # a separate client with its own key: nothing it sends is stored, and its list is not taken
    real_auth = dist.put_auth(tier.key, run_id=RUN, name=name, length=len(blob))
    out = subprocess.run([sys.executable, str(REPO / "tests/runtime/_dist_attacker.py"), "--mirror", url, "--run-id", RUN,
                          "--replay-auth", real_auth, "--replay-name", name, "--replay-len", str(len(blob))],
                         capture_output=True, text=True, timeout=120, cwd=str(REPO))
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"unsigned": 403, "own_key": 403, "own_list": 403, "replayed_auth_other_bytes": 422, "replayed_auth_other_name": 403}
    health = tier.health("a")
    assert health["blobs_held"] == 1 and health["list_seq"] == 1 and health["puts"] == 1
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=5)
    conn.request("GET", f"/b/{name}")
    assert conn.getresponse().read() == blob                                         # still the true bytes
    conn.close()


# ---------------------------------------------------------------- the learner's fetcher against hostile and broken mirrors

def test_a_mirror_serving_garbage_costs_one_transfer_and_is_avoided_thereafter(tier: Tier):
    good, bad = tier.start("good"), tier.start("bad", fault="garbage")
    signed = tier.publish_list(["good", "bad"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(6)]
    stats = [pusher.push(cid, blob) for cid, blob in blobs]
    assert all(s["dist.mask"] == 3.0 for s in stats)             # the hostile mirror acknowledged every push
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, bad, [good, bad]))
    for (cid, blob), st in zip(blobs, stats):
        res = fetcher.fetch(cid, st)
        assert res.blob == blob and res.url == good               # never the garbage
    snap = fetcher.snapshot()
    assert snap["by_mirror"][bad] == {"garbage": 1, "bytes_wasted": 20_000}
    assert snap["by_mirror"][good]["blobs"] == 6
    assert snap["avoid_events"] == [[bad, "garbage", 480.0]]      # sixteen times avoid_s at once: it lied
    assert tier.health("bad")["garbage_served"] == 1              # asked once, never again
    assert snap["connections_opened"] == 2                        # one persistent connection per mirror


def test_a_dead_mirror_costs_one_failed_connect_and_is_avoided(tier: Tier):
    good, dead = tier.start("good"), tier.start("dead")
    signed = tier.publish_list(["good", "dead"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(5)]
    stats = [pusher.push(cid, blob) for cid, blob in blobs]
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, dead, [good, dead]))
    res = fetcher.fetch(blobs[0][0], stats[0])
    assert res.blob == blobs[0][1] and res.url == dead            # alive: this node's first choice
    tier.kill("dead")
    t0 = time.monotonic()
    for (cid, blob), st in zip(blobs[1:], stats[1:]):
        res = fetcher.fetch(cid, st)
        assert res.blob == blob and res.url == good
    assert time.monotonic() - t0 < 2.0
    snap = fetcher.snapshot()
    assert snap["by_mirror"][dead]["errors"] == 1 and snap["counters"]["avoided"] == 1
    assert snap["avoid_events"][0][:2] == [dead, "unreachable"]
    # the home's pusher: the dead mirror is not waited for and is not named in the record
    cid, blob = _blob()
    t0 = time.monotonic()
    st = pusher.push(cid, blob)
    assert time.monotonic() - t0 < 1.0 and int(st["dist.mask"]) == 1
    assert fetcher.fetch(cid, st).blob == blob


def test_a_mirror_that_never_answers_costs_one_timeout_and_is_avoided(tier: Tier):
    good, stall = tier.start("good"), tier.start("stall", fault="stall")
    signed = tier.publish_list(["good", "stall"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(4)]
    stats = [pusher.push(cid, blob) for cid, blob in blobs]
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, stall, [good, stall]))
    t0 = time.monotonic()
    assert fetcher.fetch(blobs[0][0], stats[0]).blob == blobs[0][1]
    first = time.monotonic() - t0
    assert 1.4 < first < 3.0                                      # mirror_timeout_ms once
    t0 = time.monotonic()
    for (cid, blob), st in zip(blobs[1:], stats[1:]):
        assert fetcher.fetch(cid, st).url == good
    assert time.monotonic() - t0 < 1.0                            # and not again
    assert tier.health("stall")["stalled"] == 1


def test_a_mirror_that_lags_is_passed_over_without_blame_and_an_honest_one_catches_up_by_pulling(tier: Tier):
    dist = _dist()
    good, lag = tier.start("good"), tier.start("lag", fault="lag")
    signed = tier.publish_list(["good", "lag"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(4)]
    stats = [pusher.push(cid, blob) for cid, blob in blobs]
    assert all(int(s["dist.mask"]) == 1 for s in stats)          # the record names only the mirror that holds the blob
    assert pusher.snapshot()["push_failed"] >= 1
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, lag, [good, lag]))
    for (cid, blob), st in zip(blobs, stats):
        res = fetcher.fetch(cid, st)
        assert res.blob == blob and res.url == good and res.tried == 1     # the named mirror first: the laggard is not even asked
    # a record that names nobody (no stats): the laggard is asked, says "not found" at once, and is not avoided for it
    for cid, blob in blobs:
        assert fetcher.fetch(cid, None).blob == blob
    snap = fetcher.snapshot()
    assert snap["by_mirror"][lag] == {"misses": 4} and snap["counters"].get("avoided", 0) == 0
    # an honest mirror that joins late holds nothing; the first request for a blob is "not found" and makes it
    # pull the blob from its peers of the list, so the next request is served
    late = tier.start("late")
    signed = tier.publish_list(["good", "lag", "late"])
    assert follower.offer(signed)
    cid, blob = blobs[0]
    name = dist.name_of_cid(cid)
    conn = http.client.HTTPConnection(urlsplit(late).netloc, timeout=5)
    conn.request("GET", f"/b/{name}")
    resp = conn.getresponse()
    assert resp.status == 404 and resp.read() == b""
    deadline = time.monotonic() + 10
    status = 404
    while time.monotonic() < deadline and status != 200:
        time.sleep(0.05)
        conn.request("GET", f"/b/{name}")
        resp = conn.getresponse()
        status, body = resp.status, resp.read()
    conn.close()
    assert status == 200 and body == blob
    assert tier.health("late")["pulled"] == 1


def test_the_mirror_list_changes_mid_run_and_the_fetcher_follows_it(tier: Tier):
    a, b = tier.start("a"), tier.start("b")
    tier.publish_list(["a", "b"])
    follower = tier.follower([a])                                 # reads the list from the bootstrap address
    assert follower.current().mirrors == (a, b)
    pusher = tier.pusher(follower)
    fetcher = tier.fetcher(follower)
    cid1, blob1 = _blob()
    st1 = pusher.push(cid1, blob1)
    assert fetcher.fetch(cid1, st1).blob == blob1
    # the operator replaces both mirrors by a new one at a new address; the new list is handed to the mirrors of
    # the list before as well, which is how a reader that knows only those learns of it
    c = tier.start("c")
    tier.publish_list(["c"], hand_to=["a", "b"])
    assert follower.refresh() and follower.current().mirrors == (c,)
    before_a, before_b = tier.health("a").get("gets", 0), tier.health("b").get("gets", 0)
    cid2, blob2 = _blob()
    st2 = pusher.push(cid2, blob2)
    assert int(st2["dist.mask"]) == 1 and st2["dist.seq"] > st1["dist.seq"]
    res = fetcher.fetch(cid2, st2)
    assert res.blob == blob2 and res.url == c
    # a record written under the OLD list (its mask names mirrors that are gone from the list): the fetcher asks
    # only mirrors of the list it holds now; the new mirror does not hold that blob yet and pulls it
    res = fetcher.fetch(cid1, st1)
    assert res.url in ("", c)
    assert (tier.health("a").get("gets", 0), tier.health("b").get("gets", 0)) == (before_a, before_b)
    # the old mirrors die: nothing changes for the reader
    tier.kill("a")
    tier.kill("b")
    cid3, blob3 = _blob()
    assert fetcher.fetch(cid3, pusher.push(cid3, blob3)).blob == blob3
    assert fetcher.snapshot()["counters"].get("avoided", 0) == 0


def test_with_every_mirror_gone_a_fetch_fails_fast_and_says_so(tier: Tier):
    a = tier.start("a")
    signed = tier.publish_list(["a"])
    follower = tier.follower([a], signed)
    pusher = tier.pusher(follower)
    cid, blob = _blob()
    st = pusher.push(cid, blob)
    fetcher = tier.fetcher(follower)
    tier.kill("a")
    res = fetcher.fetch(cid, st)
    assert res.blob is None and res.why == "not_held" and res.seconds < 1.0
    t0 = time.monotonic()
    for _ in range(50):
        res = fetcher.fetch(cid, st)
        assert res.blob is None and res.why == "all_avoided" and res.tried == 0
    assert time.monotonic() - t0 < 0.5
    # and the home: a push with no mirror alive returns at once and names nobody
    t0 = time.monotonic()
    assert int(pusher.push(*_blob())["dist.mask"]) == 0 and time.monotonic() - t0 < 1.0


def test_a_push_never_waits_longer_than_the_sealed_bound(tier: Tier):
    """A mirror that accepts the connection and never answers the push: the record is held for push_wait_ms at
    most when k is not reached, and for push_grace_ms after the k-th acknowledgement when it is."""
    hole = socket.socket()
    hole.bind(("127.0.0.1", 0))
    hole.listen(16)                                              # accepts in the kernel, never reads, never answers
    hole_url = f"http://127.0.0.1:{hole.getsockname()[1]}"
    try:
        a = tier.start("a")
        tier.urls["hole"] = hole_url
        signed = tier.publish_list(["a", "hole"])
        follower = tier.follower([a], signed)
        pusher = tier.pusher(follower)
        t0 = time.monotonic()
        st = pusher.push(*_blob())
        waited = time.monotonic() - t0
        assert int(st["dist.mask"]) == 1 and waited < 0.6        # k = 1 reached; the grace of 100 ms, not the full wait
        # the mirror that hangs is not pushed to again while it owes an answer: it holds one thread, not one per version
        for _ in range(5):
            t0 = time.monotonic()
            assert int(pusher.push(*_blob())["dist.mask"]) == 1 and time.monotonic() - t0 < 0.08
        assert pusher.snapshot()["pushes_not_waited_for"] == 1
        tier.sealed["k"] = 2
        strict = _dist().MirrorPusher(tier.cfg, RUN, tier.key, follower)
        t0 = time.monotonic()
        st = strict.push(*_blob())
        waited = time.monotonic() - t0
        assert int(st["dist.mask"]) == 1 and 1.4 < waited < 2.2  # k = 2 not reached: push_wait_ms, then the record goes out anyway
        assert strict.snapshot()["pushes_under_k"] == 1
        strict.close()
    finally:
        hole.close()


def test_a_transport_takes_blobs_from_mirrors_and_falls_back_to_the_relay_page(tier: Tier):
    """``MirrorBlobTransport`` around a stand-in for the relay transport: records are read without blobs, a blob
    no mirror delivers is read from the relay by the one-record page (which is what the relay meters)."""
    dist = _dist()
    a = tier.start("a")
    signed = tier.publish_list(["a"])
    follower = tier.follower([a], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(3)]

    class Rec:
        def __init__(self, version, cid, stats):
            self.version, self.kind, self.blob_cid, self.stats = version, "UPDATE", cid, stats

    recs = [Rec(1, blobs[0][0], pusher.push(*blobs[0])), Rec(2, blobs[1][0], {}), Rec(3, blobs[2][0], pusher.push(*blobs[2]))]

    class Relay:
        def __init__(self):
            self.calls, self.reader_id = [], ""

        def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
            self.calls.append((since_version, max_records, include_blobs))
            page = [r for r in recs if r.version > since_version][: max_records or None]
            return [(r, blobs[r.version - 1][1] if include_blobs else None) for r in page]

        def close(self):
            pass

    relay = Relay()
    transport = dist.MirrorBlobTransport(relay, tier.fetcher(follower))
    transport.reader_id = "7"                                    # a setting of the relay transport passes through
    assert relay.reader_id == "7"
    got = transport.poll_records(0, 0)
    assert [(r.version, b) for r, b in got] == [(1, blobs[0][1]), (2, blobs[1][1]), (3, blobs[2][1])]
    assert relay.calls == [(0, 0, False), (1, 1, True)]          # only version 2, which no mirror held, came from the relay
    assert transport.dist_counters["blobs_from_mirrors"] == 2 and transport.dist_counters["blobs_from_relay"] == 1
    transport.close()


def test_connections_are_persistent_and_every_request_is_made_once(tier: Tier):
    """Forty pushes and forty fetches: the mirror sees forty of each (a request is never sent twice) and the
    reader and the pusher each hold ONE connection to it. (Before the fix a response with an empty body was
    left unread, the next request on that connection failed after it had been sent, and was sent again.)"""
    a = tier.start("a")
    signed = tier.publish_list(["a"])
    follower = tier.follower([a], signed)
    pusher = tier.pusher(follower)
    fetcher = tier.fetcher(follower)
    seconds = []
    for _ in range(40):
        cid, blob = _blob(2_000)
        st = pusher.push(cid, blob)
        res = fetcher.fetch(cid, st)
        assert res.blob == blob
        seconds.append(res.seconds)
        assert fetcher.fetch(_dist().cid_of_bytes(os.urandom(8)), None).blob is None      # a miss: an empty answer
    # a small blob from a mirror on the same host takes milliseconds: the mirror sends its answer at once (an
    # answer written as headers and then body, with the sender waiting for the reader's delayed acknowledgement
    # in between, took 41 ms a fetch in the first kit run of this session)
    assert sorted(seconds)[len(seconds) // 2] < 0.015, sorted(seconds)[len(seconds) // 2]
    health = tier.health("a")
    assert (health["puts"], health["gets"], health["misses"]) == (40, 40, 40)
    assert fetcher.snapshot()["connections_opened"] == 1
    assert pusher._http.connections_opened == 1


def test_without_a_live_mirror_list_nothing_is_asked_of_any_mirror(tier: Tier):
    """The director is down and the list has run out: a reader holds no list it may use, asks no mirror (the
    old addresses may belong to anybody by now) and says so; its transport then reads from the relay."""
    dist = _dist()
    a = tier.start("a")
    clock = [time.time()]
    follower = dist.MirrorListFollower(tier.cfg, RUN, [a], start=False, clock=lambda: clock[0])
    assert follower.offer(tier.publish_list(["a"], ttl_s=30))
    pusher = tier.pusher(follower)
    cid, blob = _blob()
    st = pusher.push(cid, blob)
    fetcher = tier.fetcher(follower)
    assert fetcher.fetch(cid, st).blob == blob
    before = tier.health("a")["gets"]
    clock[0] += 31                                               # the list's lifetime has passed, no newer one came
    res = fetcher.fetch(cid, st)
    assert res.blob is None and res.why == "no_list" and res.tried == 0
    assert tier.health("a")["gets"] == before
    assert pusher.push(*_blob()) == {}                           # and the home names nobody and waits for nobody
    # a new list from the director: both go on
    signed = tier.publish_list(["a"], ttl_s=600)
    clock[0] = time.time()
    assert follower.offer(signed) and fetcher.fetch(cid, st).blob == blob


def test_with_sealed_hedging_a_mirror_that_never_answers_costs_the_hedge_time_once(tier: Tier):
    """Sealed ``hedge_ms``: no answer from a mirror after that long, and the next mirror is asked as well.
    The mirror that never answers is asked ONCE; while its request is out it is asked last, and when the
    request times out it is set aside like any mirror that failed."""
    tier.sealed["hedge_ms"] = 200
    good, stall = tier.start("good"), tier.start("stall", fault="stall")
    signed = tier.publish_list(["good", "stall"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    blobs = [_blob() for _ in range(6)]
    stats = [pusher.push(cid, blob) for cid, blob in blobs]
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, stall, [good, stall]))
    t0 = time.monotonic()
    res = fetcher.fetch(blobs[0][0], stats[0])
    first = time.monotonic() - t0
    assert res.blob == blobs[0][1] and res.url == good and 0.15 < first < 0.6      # the hedge time, not mirror_timeout_ms (1.5 s)
    t0 = time.monotonic()
    for (cid, blob), st in zip(blobs[1:], stats[1:]):
        res = fetcher.fetch(cid, st)
        assert res.blob == blob and res.url == good and res.tried == 1                # the slow mirror is asked last: not at all
    assert time.monotonic() - t0 < 0.3
    assert tier.health("stall")["stalled"] == 1
    time.sleep(1.6)                                                                   # its one request times out
    snap = fetcher.snapshot()
    assert snap["counters"]["hedged"] == 1 and snap["avoid_events"] == [[stall, "unreachable", 30.0]]
    assert fetcher.fetch(*[(c, s) for (c, _b), s in zip(blobs, stats)][0]).url == good
    assert tier.health("stall")["stalled"] == 1                                       # set aside now: still asked once in all
    fetcher.close()


def test_hedging_does_not_fetch_a_blob_twice_because_it_is_slow_to_arrive(tier: Tier):
    """A mirror that begins its answer at once and sends slowly is an honest mirror on a thin link: its
    transfer is waited for, the other mirror is not asked for the same blob."""
    tier.sealed["hedge_ms"] = 200
    tier.sealed["mirror_timeout_ms"] = 4000
    tier.sealed_path.write_text(json.dumps(tier.sealed), encoding="utf-8")
    good, slow = tier.start("good"), tier.start("slow", fault="slow")
    signed = tier.publish_list(["good", "slow"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    cid, blob = _blob(60_000)                                    # 0.6 s at the slow mirror's rate: three hedge times
    st = pusher.push(cid, blob)
    fetcher = tier.fetcher(follower, _node_that_prefers(tier, follower, slow, [good, slow]))
    res = fetcher.fetch(cid, st)
    assert res.blob == blob and res.url == slow and res.tried == 1 and 0.5 < res.seconds < 2.0
    assert tier.health("good").get("gets", 0) == 0
    assert fetcher.snapshot()["counters"].get("hedged", 0) == 0
    fetcher.close()


def test_one_mirror_serves_the_cold_joins_export_blobs_to_the_join_lanes_client(tier: Tier):
    """The same mirror process also serves a directory of the run's export blobs under the names the join
    lane's client asks for (``mesh/participant/blob_mirror.py``: 72 hex characters, another hash), with
    ranges, read only. So ONE address in a learner's options is both where it fetches its join and where
    it reads the mirror list for trunk versions."""
    from mesh.participant.blob_mirror import MirrorClient
    from mesh.wire import ids

    export = tier.tmp / "export"
    export.mkdir()
    blobs = [os.urandom(200_000) for _ in range(3)]
    cids = [ids.cid(b) for b in blobs]
    for c, b in zip(cids, blobs):
        (export / c.hex()).write_bytes(b)
    (export / ("00" * 36)).write_bytes(b"not what its name says")
    url = tier.start("a", extra=["--export-directory", str(export)])
    client = MirrorClient([url])
    assert [client.get(c, 1 << 20) for c in cids] == blobs
    assert client.get(ids.cid(b"nobody has this"), 1 << 20) is None
    assert client.fetches == 3 and client.rejected == 0
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=5)
    conn.request("GET", f"/{cids[0].hex()}", headers={"Range": "bytes=150000-"})          # a join that resumes
    resp = conn.getresponse()
    assert resp.status == 206 and resp.read() == blobs[0][150000:]
    conn.request("PUT", f"/{cids[0].hex()}", body=b"x")                                   # nobody writes there
    assert conn.getresponse().status in (403, 404)
    conn.close()
    health = tier.health("a")
    assert health["export_gets"] == 4 and health["export_misses"] == 1 and health.get("puts", 0) == 0
    # and the trunk side of the same process is as before
    signed = tier.publish_list(["a"])
    follower = tier.follower([url], signed)
    cid, blob = _blob()
    assert tier.fetcher(follower).fetch(cid, tier.pusher(follower).push(cid, blob)).blob == blob


def test_hedging_past_a_silent_mirror_stops_at_the_first_mirror_that_answers(tier: Tier):
    """Three mirrors in this node's order: one that never answers, one that answers at once and sends slowly,
    an honest fast one. The silent one is hedged over after hedge_ms; the slow one then begins to answer and
    is waited for: the third mirror is not asked, the blob is fetched once."""
    tier.sealed["hedge_ms"] = 200
    tier.sealed["mirror_timeout_ms"] = 4000
    tier.sealed_path.write_text(json.dumps(tier.sealed), encoding="utf-8")
    good, slow, stall = tier.start("good"), tier.start("slow", fault="slow"), tier.start("stall", fault="stall")
    signed = tier.publish_list(["good", "slow", "stall"])
    follower = tier.follower([good], signed)
    pusher = tier.pusher(follower)
    cid, blob = _blob(60_000)                                    # 0.6 s at the slow mirror: three hedge times
    st = pusher.push(cid, blob)
    assert int(st["dist.mask"]) == 7
    node_id = next(n for n in range(1, 5000) if tier.fetcher(follower, n)._order([good, slow, stall]) == [stall, slow, good])
    fetcher = tier.fetcher(follower, node_id)
    res = fetcher.fetch(cid, st)
    assert res.blob == blob and res.url == slow and res.tried == 2 and 0.7 < res.seconds < 2.5
    assert tier.health("good").get("gets", 0) == 0               # never asked
    snap = fetcher.snapshot()
    assert snap["counters"]["hedged"] == 1 and snap["by_mirror"][slow]["blobs"] == 1
    assert "bytes_duplicate" not in snap["by_mirror"].get(good, {})
    fetcher.close()


def test_a_mirror_started_under_a_low_limit_on_open_files_serves_more_readers_than_that(tier: Tier):
    """A mirror holds one socket per reader. Started under a limit of 64 open files (the usual 1,024 is the same
    at a thousand learners: the first 1,000-learner bench of this session killed all its mirrors that way), it
    lifts its own limit to what the host allows and serves 200 readers that each keep their connection."""
    url = tier.start("a", nofile=64)
    signed = tier.publish_list(["a"])
    follower = tier.follower([url], signed)
    cid, blob = _blob(5_000)
    tier.pusher(follower).push(cid, blob)
    name = _dist().name_of_cid(cid)
    conns = []
    try:
        for _ in range(200):
            conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=10)
            conn.request("GET", f"/b/{name}")
            resp = conn.getresponse()
            assert resp.status == 200 and resp.read() == blob
            conns.append(conn)                               # kept open
        time.sleep(1.5)                                      # the mirror writes its status with all of them open
        assert tier.procs["a"].poll() is None
        health = tier.health("a")
        assert health["gets"] == 200
    finally:
        for conn in conns:
            conn.close()
