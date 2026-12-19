"""A trunk home loads a checkpoint from a relay only when a registered home signed it.

Review finding H4, the authenticity half. A home that resumes or adopts a
fragment reads the newest checkpoint from a relay. The relay is trusted to be
available, not to say who wrote something, yet the home only compared the
payload bytes with content ids that came in the same unsigned row: a
dishonest relay could serve any published state, velocities and controller
numbers it liked.

The home already signs the content of every checkpoint it puts (the whole
row and the content id of every payload). The relay now keeps that statement
with the stored row, on the home leg and on every replica leg, and returns it
with the checkpoint; the home verifies it against the registered home keys
before it uses anything.

Real components: two real relay servers with their durable stores (r0 is the
home relay of fragment 0, r1 its mirror), the real home transport with a real
home signing key, the real put and the real get. The DISHONEST RELAY is a
separate actor that rewrites what the relay has on its own disk (its sqlite
rows and its blob directory), which is exactly what a compromised relay can do.
"""
from __future__ import annotations

import json
import sqlite3
import time

import pytest

from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone import trunk_transport as tt
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.store import BackboneStore as Store, BlobStore
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.canonical_root import canonical_json
from tests.runtime.test_private_reads_and_closed_lanes import _seal_relay_policy
from tests.runtime.test_s98_relay_rpc_auth import (
    HOLDER_ID,
    RUN_ID,
    _TwoRelayCluster,
    _free_port,
    _gen_keypair,
    _make_checkpoint as _base_checkpoint,
)

_FIELDS = (
    "fragment_id", "version", "term", "run_epoch", "roster_epoch", "ingest_seq", "pub_cid", "u_cid",
    "controller_cid", "digest", "env_digest",
)


def _make_checkpoint(fragment_id: int, version: int, relays, term: int = 1):
    """A checkpoint with every field the syncer's own checkpoint type has."""
    ckpt, payloads = _base_checkpoint(fragment_id, version=version, relays=list(relays), term=term)
    return dict(ckpt, roster_epoch=0, ingest_seq=7, meta_cid=""), payloads


def _same(got, ckpt) -> bool:
    """What the home's get returned (its checkpoint type) is the checkpoint that was put."""
    plain = th.to_plain(got)
    return all(plain[k] == ckpt[k] for k in _FIELDS)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)
    _seal_relay_policy(c)
    try:
        yield c
    finally:
        c.close()


class _DishonestRelay:
    """What a compromised relay can do to a checkpoint it stores: rewrite its
    own row and its own blob directory. It holds no home key."""

    def __init__(self, svc, run_id: str = RUN_ID) -> None:
        self.store = svc.store
        self.run_id = str(run_id)

    def row(self, fragment_id: int, version: int) -> dict:
        with self.store._lock:
            got = self.store._db.execute(
                "SELECT * FROM trunk_checkpoints WHERE run_id=? AND fragment_id=? AND version=?",
                (self.run_id, int(fragment_id), int(version)),
            )
            names = [d[0] for d in got.description]
            return dict(zip(names, got.fetchone()))

    def write(self, row: dict) -> None:
        with self.store._lock:
            have = {r[1] for r in self.store._db.execute("PRAGMA table_info(trunk_checkpoints)")}
            cols = sorted(c for c in row if c in have)   # a relay from before the change has no statement column
            self.store._db.execute(
                f"INSERT OR REPLACE INTO trunk_checkpoints ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                [row[c] for c in cols],
            )
            self.store._db.commit()

    def delete(self, fragment_id: int, version: int) -> None:
        with self.store._lock:
            self.store._db.execute(
                "DELETE FROM trunk_checkpoints WHERE run_id=? AND fragment_id=? AND version=?",
                (self.run_id, int(fragment_id), int(version)),
            )
            self.store._db.commit()

    def edit(self, at_fragment: int, at_version: int, *, payloads: dict[str, bytes] | None = None, **fields) -> None:
        """Rewrite fields of the checkpoint (and the matching columns) and,
        for ``payloads``, store other bytes and point the row at them. The
        signed statement column is left as the home wrote it."""
        row = self.row(at_fragment, at_version)
        ckpt = json.loads(row["checkpoint_json"])
        manifest = json.loads(row["payloads_json"])
        for name, data in (payloads or {}).items():
            cid = self.store.blobs.put(bytes(data), durable=True)
            ckpt[f"{name}_cid"] = cid
            manifest = [m for m in manifest if m["name"] != name] + [{"name": name, "cid": cid, "nbytes": len(data)}]
        ckpt.update(fields)
        self.delete(at_fragment, at_version)
        row.update(
            checkpoint_json=canonical_json(ckpt).decode("utf-8"),
            payloads_json=json.dumps(manifest, sort_keys=True, separators=(",", ":")),
            fragment_id=int(ckpt["fragment_id"]), version=int(ckpt["version"]), term=int(ckpt["term"]),
        )
        self.write(row)


def _refused(transport, fragment_id: int, version: int | None = None) -> str:
    """The home's get must refuse; returns the refusal text."""
    with pytest.raises(tt.TrunkTransportError) as caught:
        transport.get_checkpoint(fragment_id, version)
    text = str(caught.value)
    assert "not authentic" in text, text
    return text


def _put(cluster, fragment_id: int, version: int, term: int):
    ckpt, payloads = _make_checkpoint(fragment_id, version=version, relays=cluster.relays, term=term)
    state = cluster.home_transport.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
    assert state["stored"] and state["replicas"] >= 1, state
    return th.check_checkpoint(ckpt), payloads


def test_honest_put_then_get_verifies_and_the_statement_is_stored_on_both_legs(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _put(cluster, 0, 3, grant.term)
    for where, svc in (("home relay", cluster.svc0), ("mirror (replica leg)", cluster.svc1)):
        row = svc.store.trunk_checkpoint_get(RUN_ID, 0, 3)
        assert row is not None, where
        statement = json.loads(row.get("content_auth") or "null")
        assert statement, f"{where}: the home's signed content statement was not kept with the checkpoint"
        assert statement["holder_id"] == HOLDER_ID and statement["pubkey_hex"] == cluster.home_pub.hex(), where
    got, got_payloads = cluster.home_transport.get_checkpoint(0)
    assert _same(got, ckpt)
    assert {n: got_payloads[n] for n in payloads} == payloads
    assert cluster.home_transport.metrics.get("checkpoints_verified", 0) >= 1
    # The copy on the mirror, read by a home that dials the mirror, verifies too.
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        got2, p2 = via_mirror.get_checkpoint(0, 3)
        assert _same(got2, ckpt) and p2["u"] == payloads["u"]
    finally:
        via_mirror.close()


def test_a_stored_statement_needs_no_fresh_timestamp_and_live_headers_still_do(cluster, monkeypatch):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _put(cluster, 0, 3, grant.term)
    # Ten days later (both the home's and the relay's clocks): the stored statement still verifies.
    real = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: real() + 10 * 86400 * 10**9)
    got, _p = cluster.home_transport.get_checkpoint(0)
    assert _same(got, ckpt)
    monkeypatch.setattr(time, "time_ns", real)
    # The stored statement replayed as a LIVE put header after the window is still refused by the relay.
    stored = cluster.svc0.store.trunk_checkpoint_get(RUN_ID, 0, 3)["content_auth"]
    old = json.loads(stored)
    assert cluster.svc0._trunk_auth().max_skew_ms < 10 * 86400 * 1000
    cluster.svc0._trunk_auth()._clock_ms = lambda: int(old["ts_ms"]) + 10 * 86400 * 1000
    try:
        with pytest.raises(ta.TrunkAuthError, match="skew"):
            cluster.svc0._trunk_auth()._check_home_header(
                stored, rpc="TrunkPutCheckpoint" + ta.HOME_CONTENT_RPC_SUFFIX, run_id=RUN_ID, holder_id=HOLDER_ID,
                detail=ta.checkpoint_content_detail(ckpt, {n: BlobStore.cid_of(d) for n, d in payloads.items()}),
            )
    finally:
        cluster.svc0._trunk_auth()._clock_ms = None


@pytest.mark.parametrize("what", ["payload", "digest", "term", "cid_only", "env_digest", "extra_field"])
def test_a_relay_that_edits_the_stored_checkpoint_is_refused(cluster, what):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _put(cluster, 0, 3, grant.term)
    relay = _DishonestRelay(cluster.svc0)
    if what == "payload":      # other syncer state, row re-pointed at it (the review's attack)
        relay.edit(0, 3, payloads={"u": b"POISONED-SYNCER-STATE" * 8})
    elif what == "digest":
        relay.edit(0, 3, digest="f" * 32)
    elif what == "term":
        relay.edit(0, 3, term=int(ckpt["term"]) + 5)
    elif what == "cid_only":   # the controller numbers replaced
        relay.edit(0, 3, payloads={"controller": b'{"step":999999}'})
    elif what == "env_digest":
        relay.edit(0, 3, env_digest="a" * 32)
    else:                      # a field outside the fixed list (ingest position)
        relay.edit(0, 3, ingest_seq=123456)
    _refused(cluster.home_transport, 0)
    _refused(cluster.home_transport, 0, 3)
    assert cluster.home_transport.metrics.get("checkpoints_refused_not_authentic", 0) >= 2


def test_a_relay_that_renumbers_or_swaps_checkpoints_is_refused(cluster):
    grant = cluster.home_transport.lease([0, 2], genesis={0: "0" * 32, 2: "0" * 32})
    old, _ = _put(cluster, 0, 3, grant.term)
    new, new_payloads = _put(cluster, 0, 5, grant.term)
    other, _ = _put(cluster, 2, 5, grant.term)
    relay = _DishonestRelay(cluster.svc0)
    genuine_new = relay.row(0, 5)
    old_row, other_row = relay.row(0, 3), relay.row(2, 5)

    # (a) The older checkpoint, whole and with its own statement, stored under the newer version.
    relay.write(dict(old_row, version=5))
    assert "asked for version 5, the relay answered with version 3" in _refused(cluster.home_transport, 0, 5)
    # (b) The older checkpoint renumbered inside the row as well, still with its statement.
    relay.edit(0, 5, version=5)   # row at (0, 5) currently holds the old checkpoint's JSON
    _refused(cluster.home_transport, 0, 5)
    _refused(cluster.home_transport, 0)
    # (c) The newer statement attached to the older checkpoint's content.
    relay.write(dict(old_row, version=5, content_auth=genuine_new["content_auth"]))
    _refused(cluster.home_transport, 0, 5)
    # (d) Another fragment's checkpoint, whole and with its own statement, served for fragment 0.
    relay.write(dict(other_row, fragment_id=0))
    assert "asked for fragment 0, the relay answered with fragment 2" in _refused(cluster.home_transport, 0, 5)
    # (e) The same with the fragment renumbered inside the row.
    relay.edit(0, 5, fragment_id=0)
    _refused(cluster.home_transport, 0, 5)

    # Put back what the home wrote: it verifies again.
    relay.write(genuine_new)
    got, got_payloads = cluster.home_transport.get_checkpoint(0, 5)
    assert _same(got, new) and got_payloads["u"] == new_payloads["u"]
    assert _same(cluster.home_transport.get_checkpoint(2)[0], other)


def test_a_checkpoint_fabricated_and_signed_by_the_relay_is_refused(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _put(cluster, 0, 3, grant.term)
    relay = _DishonestRelay(cluster.svc0)
    fake, fake_payloads = _make_checkpoint(0, version=9, relays=cluster.relays, term=grant.term)
    fake_payloads = dict(fake_payloads, u=b"FABRICATED-STATE" * 16)
    fake["u_cid"] = BlobStore.cid_of(fake_payloads["u"])
    fake = th.check_checkpoint(fake)
    manifest = [
        {"name": n, "cid": relay.store.blobs.put(d, durable=True), "nbytes": len(d)}
        for n, d in fake_payloads.items()
    ]
    detail = ta.checkpoint_content_detail(fake, {m["name"]: m["cid"] for m in manifest})
    relay_seed, relay_pub = cluster.relay0_seed, cluster.relay0_pub
    stranger_seed, stranger_pub = _gen_keypair()
    base = dict(relay.row(0, 3), version=9, checkpoint_json=canonical_json(fake).decode("utf-8"),
                payloads_json=json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    for label, seed, pub, holder in (
        ("the relay's key, naming the registered holder", relay_seed, relay_pub, HOLDER_ID),
        ("the relay's key, naming a holder of its own", relay_seed, relay_pub, HOLDER_ID + 1),
        ("a fresh key, naming the registered holder", stranger_seed, stranger_pub, HOLDER_ID),
    ):
        signer = ta.HomeTrunkAuth(run_id=RUN_ID, holder_id=holder, seed=seed, pubkey=pub)
        (_k, statement), = signer.content_metadata("TrunkPutCheckpoint", detail)
        relay.write(dict(base, content_auth=statement))
        text = _refused(cluster.home_transport, 0)
        assert "key" in text or "holder" in text, (label, text)
    # A statement the registered home did sign, but for ANOTHER run, does not carry over.
    other_run = ta.HomeTrunkAuth(run_id="another-run", holder_id=HOLDER_ID, seed=cluster.home_seed, pubkey=cluster.home_pub)
    (_k, statement), = other_run.content_metadata("TrunkPutCheckpoint", detail)
    relay.write(dict(base, content_auth=statement))
    _refused(cluster.home_transport, 0)
    # Malformed statements are refusals, not crashes.
    for junk in ("{", "[]", '{"v":1}', "x" * 70000):
        relay.write(dict(base, content_auth=junk))
        _refused(cluster.home_transport, 0)


def test_a_checkpoint_stored_without_a_statement_is_refused_under_signing(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _put(cluster, 0, 3, grant.term)
    relay = _DishonestRelay(cluster.svc0)
    relay.write(dict(relay.row(0, 3), content_auth=""))   # as a checkpoint written before this change
    assert "no signed statement" in _refused(cluster.home_transport, 0)


def test_a_home_trusts_only_the_registered_keys_it_was_given(cluster):
    """Takeover: a second home with its own key loads the first home's
    checkpoint only when the first home's key is in the registered set."""
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, _payloads = _put(cluster, 0, 3, grant.term)
    seed2, pub2 = _gen_keypair()
    for svc in (cluster.svc0, cluster.svc1):
        svc._trunk_auth().home_pubkeys[HOLDER_ID + 1] = pub2   # the run registers both homes
    auth2 = ta.HomeTrunkAuth(run_id=RUN_ID, holder_id=HOLDER_ID + 1, seed=seed2, pubkey=pub2)
    knows_both = RelaySyncerTransport(
        [cluster.ep0], run_id=RUN_ID, holder_id=HOLDER_ID + 1, auth=auth2, auto_renew=False,
        home_pubkeys={HOLDER_ID: cluster.home_pub, HOLDER_ID + 1: pub2},
    )
    knows_itself_only = RelaySyncerTransport(
        [cluster.ep0], run_id=RUN_ID, holder_id=HOLDER_ID + 1, auth=auth2, auto_renew=False,
    )
    try:
        assert _same(knows_both.get_checkpoint(0)[0], ckpt)
        _refused(knows_itself_only, 0)
    finally:
        knows_both.close()
        knows_itself_only.close()


def test_a_mirror_that_pulls_the_checkpoint_from_the_home_relay_keeps_the_statement(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, _payloads = _put(cluster, 0, 3, grant.term)
    _DishonestRelay(cluster.svc1).delete(0, 3)     # the mirror lost its replica (not an attack)
    assert cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3) is None
    pulled = cluster.svc1.trunk_home().get_checkpoint_manifest(RUN_ID, 0, 3)
    # (was a skip when nothing was pulled: the claim of this test would then have gone unchecked)
    assert pulled is not None, "the mirror did not pull the checkpoint through from the home relay"
    row = cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3)
    assert row.get("content_auth") == cluster.svc0.store.trunk_checkpoint_get(RUN_ID, 0, 3)["content_auth"]
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        assert _same(via_mirror.get_checkpoint(0, 3)[0], ckpt)
    finally:
        via_mirror.close()


def test_a_later_copy_without_a_statement_does_not_erase_the_stored_one(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, _payloads = _put(cluster, 0, 3, grant.term)
    store = cluster.svc1.store
    before = store.trunk_checkpoint_get(RUN_ID, 0, 3)
    assert before.get("content_auth")
    store.trunk_checkpoint_put(      # the same row arriving again from a peer that sent no statement
        RUN_ID, 0, 3, term=before["term"], checkpoint_json=canonical_json(before["checkpoint"]).decode("utf-8"),
        payloads=before["payloads"], now=time.time(),
    )
    assert store.trunk_checkpoint_get(RUN_ID, 0, 3)["content_auth"] == before["content_auth"]
    # A DIFFERENT row at the same version does not inherit the old statement.
    other = dict(before["checkpoint"], env_digest="b" * 32)
    store.trunk_checkpoint_put(
        RUN_ID, 0, 3, term=before["term"], checkpoint_json=canonical_json(other).decode("utf-8"),
        payloads=before["payloads"], now=time.time(),
    )
    assert store.trunk_checkpoint_get(RUN_ID, 0, 3)["content_auth"] == ""


def test_without_trunk_signatures_nothing_changes(tmp_path, monkeypatch):
    """The legacy default: no home key, no verifier keys. Put and get work as
    before, no statement is stored, and an edited row is served as before
    (nothing to verify against: this is the unsigned mode, not a protection)."""
    for name in ("MESH_TRUNK_AUTH_FILE", "MESH_TRUNK_AUTH_REQUIRED", "MESH_TRUNK_HOME_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    port = _free_port()
    ep = f"127.0.0.1:{port}"
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", ",".join(f"{p}={ep}" for p in range(24)))
    monkeypatch.setenv("MESH_TRUNK_RELAYS", ep)
    monkeypatch.setenv("MESH_TRUNK_VERIFY_CSRC", "0")
    srv, svc = serve(BackboneConfig(
        region="r0", self_endpoint=ep, peers=(), port=port, region_endpoints={"r0": ep},
        store_path=str(tmp_path / "r0" / "store.sqlite"),
    ))
    transport = RelaySyncerTransport([ep], run_id=RUN_ID, holder_id=HOLDER_ID, auto_renew=False)
    try:
        assert transport._home_auth is None
        grant = transport.lease([0], genesis={0: "0" * 32})
        ckpt, payloads = _make_checkpoint(0, version=3, relays=[ep], term=grant.term)
        assert transport.put_checkpoint(ckpt, payloads)["accepted"]
        assert svc.store.trunk_checkpoint_get(RUN_ID, 0, 3).get("content_auth", "") == ""
        got, got_payloads = transport.get_checkpoint(0)
        assert _same(got, th.check_checkpoint(ckpt)) and got_payloads["u"] == payloads["u"]
        _DishonestRelay(svc).edit(0, 3, env_digest="a" * 32)
        assert th.to_plain(transport.get_checkpoint(0)[0])["env_digest"] == "a" * 32
        assert "checkpoints_refused_not_authentic" not in transport.metrics
    finally:
        transport.close()
        svc.shutdown()
        srv.stop(grace=1.0)


_OLD_TABLE = """
CREATE TABLE trunk_checkpoints (
    run_id          TEXT    NOT NULL,
    fragment_id     INTEGER NOT NULL,
    version         INTEGER NOT NULL,
    term            INTEGER NOT NULL,
    checkpoint_json TEXT    NOT NULL,
    payloads_json   TEXT    NOT NULL,
    replicas        INTEGER NOT NULL DEFAULT 0,
    stored_at       REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, version)
);
"""


def test_a_relay_database_from_before_the_change_still_opens(tmp_path):
    path = tmp_path / "old" / "store.sqlite"
    path.parent.mkdir()
    ckpt, payloads = _make_checkpoint(0, version=3, relays=["a:1", "b:1"], term=1)
    ckpt = th.check_checkpoint(ckpt)
    db = sqlite3.connect(str(path))
    db.executescript(_OLD_TABLE)
    db.execute(
        "INSERT INTO trunk_checkpoints VALUES (?,?,?,?,?,?,?,?)",
        (RUN_ID, 0, 3, 1, canonical_json(ckpt).decode("utf-8"), "[]", 2, 1.0),
    )
    db.commit()
    db.close()
    for _attempt in range(2):          # the second open finds the column already added
        store = Store(str(path))
        try:
            row = store.trunk_checkpoint_get(RUN_ID, 0, 3)
            assert row["checkpoint"] == ckpt and row["replicas"] == 2
            assert row["content_auth"] == ""          # written before the change: no statement
            store.trunk_checkpoint_put(
                RUN_ID, 0, 4, term=1, checkpoint_json=canonical_json(dict(ckpt, version=4)).decode("utf-8"),
                payloads=[], now=2.0, content_auth='{"v":1}',
            )
            assert store.trunk_checkpoint_get(RUN_ID, 0, None)["content_auth"] == '{"v":1}'
        finally:
            store.close()
