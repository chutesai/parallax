"""Home-only trunk RPCs on a relay refuse every caller that is not a
registered trunk home, whatever flag or header the caller sets.

Two real relay servers (r0 = home relay of fragment 0, r1 = its mirror) with
signed trunk auth required. Attackers: (a) a caller with no credentials and
(b) an ADMITTED learner (its trunk submits are accepted) presenting its own
key in every header shape it can produce. Every attack is refused and the
stored state is unchanged; the home syncer's own calls, the home relay's
replica legs to the mirror and the mirror's forwards to the home still pass.
"""
from __future__ import annotations

import hashlib
import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from nacl.signing import SigningKey

from mesh.runtime.backbone import (
    backbone_pb2 as pb,
    backbone_pb2_grpc as pb_grpc,
    trunk_auth as ta,
    trunk_home as th,
)
from mesh.runtime.backbone.server import (
    BackboneConfig,
    serve,
)
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.backbone.trunk_transport import (
    RelayLearnerTransport,
    RelaySyncerTransport,
)
from mesh.runtime.trunk_home_map import home_map_binding
from mesh.wire import ids

RUN_ID = "run-s98-relayauth"
HOLDER_ID = 100


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gen_keypair() -> tuple[bytes, bytes]:
    sk = SigningKey.generate()
    return bytes(sk), bytes(sk.verify_key)


def _signed_home_md_with_key(
    seed: bytes, pub: bytes, *, run_id: str, holder_id: int, rpc: str, detail: dict
) -> list[tuple[str, str]]:
    """Forge an x-mesh-trunk-home-auth header using an arbitrary (e.g. learner) key."""
    return ta.HomeTrunkAuth(
        run_id=run_id, holder_id=holder_id, seed=seed, pubkey=pub
    ).rpc_metadata(rpc, detail)


def _make_sample_envelope(
    fragment_id: int, node_id: int, relays: list[str], offer_id: str = "offer-1"
) -> tuple[dict, list[tuple[str, str, bytes]]]:
    fresh = b"fresh-pkt-" + offer_id.encode("utf-8")
    debt = b"debt-pkt-" + offer_id.encode("utf-8")
    env = {
        **home_map_binding(0, relays=relays),
        "run_epoch": 0,
        "term": 1,
        "fragment_id": int(fragment_id),
        "version": 0,
        "base_digest": "0" * 32,
        "node_id": int(node_id),
        "incarnation": 1,
        "offer_id": offer_id,
        "c_tokens": 4096,
        "c_steps": 1,
        "lanes": [
            {
                "cls": "rda",
                "fresh_cid": BlobStore.cid_of(fresh),
                "debt_cid": BlobStore.cid_of(debt),
                "fresh_bytes": len(fresh),
                "debt_bytes": len(debt),
                "g_norm": 1.0,
                "e_norm": 0.1,
            }
        ],
    }
    return env, [("rda", "fresh", fresh), ("rda", "debt", debt)]


def _make_checkpoint(
    fragment_id: int, version: int, relays: list[str], term: int = 1
) -> tuple[dict, dict[str, bytes]]:
    pub = b"pub-ckpt-bytes-" + f"{fragment_id}:{version}".encode("utf-8")
    u = b"u-ckpt-bytes-" + f"{fragment_id}:{version}".encode("utf-8")
    ctrl = b'{"step":1}'
    payloads = {"pub": pub, "u": u, "controller": ctrl}
    ckpt = {
        **home_map_binding(0, relays=relays),
        "run_epoch": 0,
        "term": int(term),
        "fragment_id": int(fragment_id),
        "version": int(version),
        "digest": hashlib.blake2b(pub, digest_size=16).hexdigest(),
        "pub_cid": BlobStore.cid_of(pub),
        "u_cid": BlobStore.cid_of(u),
        "r_cid": "",
        "controller_cid": BlobStore.cid_of(ctrl),
        "env_digest": "e" * 32,
        "ingest_seq": 0,
    }
    return ckpt, payloads


def _make_record(
    fragment_id: int, version: int, prev_digest: str, blob: bytes, relays: list[str], term: int = 1
) -> dict:
    return {
        **home_map_binding(0, relays=relays),
        "run_epoch": 0,
        "term": int(term),
        "fragment_id": int(fragment_id),
        "version": int(version),
        "kind": th.UPDATE,
        "reason": "quorum",
        "prev_digest": str(prev_digest),
        "digest": hashlib.blake2b(blob, digest_size=16).hexdigest(),
        "blob_cid": BlobStore.cid_of(blob),
        "reduction": "csrda",
        "code_version": "test",
        "env_digest": "e" * 32,
        "contributors": [],
        "stats": {},
        "final": False,
    }


def _wait_until(pred, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


class _TwoRelayCluster:
    """Two real gRPC BackboneServicer servers (r0 = home for frag 0, r1 = mirror for frag 0)
    with fleet_ed25519 trunk auth + signed relay set keys + an admitted learner key."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.tmp_path = tmp_path
        self.port0 = _free_port()
        self.port1 = _free_port()
        self.ep0 = f"127.0.0.1:{self.port0}"
        self.ep1 = f"127.0.0.1:{self.port1}"
        self.relays = [self.ep0, self.ep1]

        # Keys: home, admitted learner, relay-0, relay-1
        self.home_seed, self.home_pub = _gen_keypair()
        self.learner_seed, self.learner_pub = _gen_keypair()
        self.learner_pid = ids.participant_id(self.learner_pub)
        self.learner_nid = ta.node_id_for_pubkey(self.learner_pub)
        self.relay0_seed, self.relay0_pub = _gen_keypair()
        self.relay1_seed, self.relay1_pub = _gen_keypair()
        self.relay0_peer = ids.peer_id(self.relay0_pub)
        self.relay1_peer = ids.peer_id(self.relay1_pub)

        self.relay_set = {
            self.relay0_peer: self.relay0_pub,
            self.relay1_peer: self.relay1_pub,
        }

        monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
        home_map_str = ",".join(f"{p}={self.ep0 if p % 2 == 0 else self.ep1}" for p in range(24))
        monkeypatch.setenv("MESH_TRUNK_HOME_MAP", home_map_str)
        monkeypatch.setenv("MESH_TRUNK_RELAYS", f"{self.ep0},{self.ep1}")
        monkeypatch.setenv("MESH_TRUNK_VERIFY_CSRC", "0")
        monkeypatch.setenv("MESH_TRUNK_CKPT_MIN_REPLICAS", "1")
        monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
        monkeypatch.delenv("MESH_TRUNK_AUTH_FILE", raising=False)
        monkeypatch.delenv("MESH_TRUNK_AUTH_REQUIRED", raising=False)

        reg_eps = {"r0": self.ep0, "r1": self.ep1}
        cfg0 = BackboneConfig(
            region="r0",
            self_endpoint=self.ep0,
            peers=(self.ep1,),
            port=self.port0,
            region_endpoints=reg_eps,
            store_path=str(tmp_path / "r0" / "store.sqlite"),  # one blob directory per relay, as real relays have
        )
        cfg1 = BackboneConfig(
            region="r1",
            self_endpoint=self.ep1,
            peers=(self.ep0,),
            port=self.port1,
            region_endpoints=reg_eps,
            store_path=str(tmp_path / "r1" / "store.sqlite"),
        )
        self.srv0, self.svc0 = serve(cfg0)
        self.srv1, self.svc1 = serve(cfg1)

        # Wire authenticated verifiers with home_pubkeys, admitted_nodes, and signed relay set.
        def _wire_verifier(svc, r_seed: bytes, r_pub: bytes, db_name: str):
            fake_dyn_rt = SimpleNamespace(
                node=SimpleNamespace(seed=r_seed, node_pubkey=r_pub, peer_id=ids.peer_id(r_pub)),
                _active_learner_tier_relays=lambda: dict(self.relay_set),
                relays={
                    p: {"node_pubkey": pk} for p, pk in self.relay_set.items()
                },
                ro={"run_id": RUN_ID, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True}},
            )
            ver = ta.RelayTrunkAuthVerifier(
                require_auth=True,
                admitted_nodes={self.learner_nid: self.learner_pub},
                home_pubkeys={HOLDER_ID: self.home_pub},
                proof_db_path=tmp_path / db_name,
                dyn_runtime=fake_dyn_rt,
            )
            svc._trunk_auth_verifier = ver
            home = svc.trunk_home()
            home._auth_verifier = ver
            home.verify_csrc = False

        _wire_verifier(self.svc0, self.relay0_seed, self.relay0_pub, "r0.proofs.sqlite")
        _wire_verifier(self.svc1, self.relay1_seed, self.relay1_pub, "r1.proofs.sqlite")

        self.ch0 = grpc.insecure_channel(self.ep0)
        self.ch1 = grpc.insecure_channel(self.ep1)
        self.stub0 = pb_grpc.BackboneStub(self.ch0)
        self.stub1 = pb_grpc.BackboneStub(self.ch1)

        self.home_auth = ta.HomeTrunkAuth(
            run_id=RUN_ID, holder_id=HOLDER_ID, seed=self.home_seed, pubkey=self.home_pub
        )
        self.learner_auth = ta.LearnerTrunkAuth(
            run_id=RUN_ID,
            participant_id=self.learner_pid,
            node_id=self.learner_nid,
            seed=self.learner_seed,
            pubkey=self.learner_pub,
            home_pubkeys={str(HOLDER_ID): self.home_pub},
        )
        self.home_transport = RelaySyncerTransport(
            [self.ep0], run_id=RUN_ID, holder_id=HOLDER_ID, auth=self.home_auth, auto_renew=False,
        )
        self.learner_transport = RelayLearnerTransport(
            [self.ep0], run_id=RUN_ID, node_id=self.learner_nid, blocking=True, auth=self.learner_auth,
        )

    def attacker_mds(self, rpc: str, detail: dict) -> list[tuple[str, list[tuple[str, str]] | None]]:
        """(a) no credentials; (b) the admitted learner: a home header signed
        with the learner key for the real holder, the same for a holder id
        of its own choosing, and its genuine learner submit header."""
        env, pkts = _make_sample_envelope(0, self.learner_nid, self.relays, offer_id="attacker-md")
        return [
            ("anonymous", None),
            ("learner_key_as_home", _signed_home_md_with_key(
                self.learner_seed, self.learner_pub, run_id=RUN_ID, holder_id=HOLDER_ID, rpc=rpc, detail=detail,
            )),
            ("learner_key_own_holder", _signed_home_md_with_key(
                self.learner_seed, self.learner_pub, run_id=RUN_ID, holder_id=self.learner_nid % 65536,
                rpc=rpc, detail=detail,
            )),
            ("learner_submit_header", list(self.learner_auth.submit_metadata(env, pkts))),
        ]

    def close(self) -> None:
        self.home_transport.close()
        self.learner_transport.close()
        self.ch0.close()
        self.ch1.close()
        self.svc0.shutdown()
        self.svc1.shutdown()
        self.srv0.stop(grace=1.0)
        self.srv1.stop(grace=1.0)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)
    try:
        yield c
    finally:
        c.close()


def _kw(md):
    return {"metadata": md} if md else {}


def _learner_is_admitted(cluster, offer_id: str) -> None:
    """The attacker identity is a real admitted learner: its submit lands."""
    env, pkts = _make_sample_envelope(0, cluster.learner_nid, cluster.relays, offer_id=offer_id)
    ack = cluster.stub0.TrunkSubmitEnvelope(
        th.envelope_frames(RUN_ID, env, pkts), metadata=cluster.learner_auth.submit_metadata(env, pkts),
        timeout=5.0,
    )
    assert ack.accepted, f"admitted learner submit refused: {ack}"


def test_put_absolute_refuses_non_home_on_every_leg(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _learner_is_admitted(cluster, "abs-admitted")
    evil = b"POISONED-ABSOLUTE" * 64
    digest = hashlib.blake2b(evil, digest_size=16).hexdigest()
    detail = {"fragment_id": 0, "version": 99, "digest": digest}
    for name, stub, svc in (("home", cluster.stub0, cluster.svc0), ("mirror", cluster.stub1, cluster.svc1)):
        for replicate in (False, True):
            for label, md in cluster.attacker_mds("TrunkPutAbsolute", detail):
                for holder, token in ((HOLDER_ID, grant.token), (0, "")):
                    before = svc._metrics.get("trunk_absolute_auth_rejected", 0.0)
                    ack = stub.TrunkPutAbsolute(
                        th.absolute_put_frames(
                            RUN_ID, 0, 99, digest, evil, term=grant.term, replicate=replicate,
                            holder_id=holder, lease_token=token,
                        ),
                        timeout=5.0, **_kw(md),
                    )
                    where = f"{name} replicate={replicate} {label} holder={holder}"
                    assert not ack.accepted, f"attacker absolute accepted: {where}"
                    assert ack.reason.startswith("auth_rejected:"), f"{where}: {ack.reason}"
                    assert svc._metrics.get("trunk_absolute_auth_rejected", 0.0) == before + 1
    assert cluster.svc0.store.trunk_absolute_newest(RUN_ID, 0, None) is None
    assert cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None) is None

    good = b"LEGIT-ABSOLUTE" * 64
    good_digest = hashlib.blake2b(good, digest_size=16).hexdigest()
    assert cluster.home_transport.put_absolute(0, 1, good_digest, good, term=grant.term)["accepted"]
    assert _wait_until(
        lambda: (cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None) or {}).get("digest") == good_digest
    ), "the home relay's replica leg did not land on the mirror"
    assert cluster.svc1._metrics.get("trunk_absolute_auth_rejected", 0.0) == 16.0

    # Through the mirror: forwarded to the home with the home's header, and
    # the home relay's replica leg lands back on the mirror.
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        via_mirror.token, via_mirror.term = cluster.home_transport.token, cluster.home_transport.term
        good2 = b"LEGIT-ABSOLUTE-2" * 64
        d2 = hashlib.blake2b(good2, digest_size=16).hexdigest()
        assert via_mirror.put_absolute(0, 2, d2, good2, term=grant.term)["accepted"]
        assert cluster.svc0.store.trunk_absolute_newest(RUN_ID, 0, None)["digest"] == d2
        assert _wait_until(
            lambda: (cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None) or {}).get("digest") == d2
        )
    finally:
        via_mirror.close()


def test_put_checkpoint_refuses_non_home_on_every_leg(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _learner_is_admitted(cluster, "ckpt-admitted")
    evil, evil_payloads = _make_checkpoint(0, version=50, relays=cluster.relays, term=grant.term)
    detail = {"fragment_id": 0, "version": 50, "digest": evil["digest"]}
    for name, stub, svc in (("home", cluster.stub0, cluster.svc0), ("mirror", cluster.stub1, cluster.svc1)):
        for replicate in (False, True):
            for label, md in cluster.attacker_mds("TrunkPutCheckpoint", detail):
                for holder, token in ((HOLDER_ID, grant.token), (0, "")):
                    before = svc._metrics.get("trunk_ckpt_auth_rejected", 0.0)
                    ack = stub.TrunkPutCheckpoint(
                        th.checkpoint_frames(
                            RUN_ID, evil, evil_payloads, replicate=replicate, holder_id=holder,
                            lease_token=token,
                        ),
                        timeout=5.0, **_kw(md),
                    )
                    where = f"{name} replicate={replicate} {label} holder={holder}"
                    assert not ack.accepted, f"attacker checkpoint accepted: {where}"
                    assert ack.reason.startswith("auth_rejected:"), f"{where}: {ack.reason}"
                    assert svc._metrics.get("trunk_ckpt_auth_rejected", 0.0) == before + 1
    for svc in (cluster.svc0, cluster.svc1):
        assert svc.store.trunk_checkpoint_get(RUN_ID, 0, None) is None
        assert svc.store.trunk_absolute_newest(RUN_ID, 0, None) is None

    good, payloads = _make_checkpoint(0, version=1, relays=cluster.relays, term=grant.term)
    state = cluster.home_transport.put_checkpoint(good, payloads, wait_replicas=1, wait_timeout_s=10.0)
    assert state["stored"] and state["replicas"] >= 1, state
    assert cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 1) is not None
    assert cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None)["digest"] == good["digest"]


def test_pull_envelopes_refuses_non_home(cluster):
    cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _learner_is_admitted(cluster, "secret-offer-1")
    req = pb.TrunkPullRequest(
        run_id=RUN_ID, cursors=[pb.TrunkEnvelopeCursor(fragment_id=0, since_seq=0)],
        max_envelopes=16, max_bytes=1 << 20,
    )
    detail = {"cursors": [[0, 0]], "max_envelopes": 16, "max_bytes": 1 << 20}
    for label, md in cluster.attacker_mds("TrunkPullEnvelopes", detail):
        before = cluster.svc0._metrics.get("trunk_pull_auth_rejected", 0.0)
        got: list = []
        with pytest.raises(grpc.RpcError) as err:
            got.extend(cluster.stub0.TrunkPullEnvelopes(req, timeout=5.0, **_kw(md)))
        assert got == [], f"{label}: envelopes leaked"
        assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED, f"{label}: {err.value.code()}"
        assert (err.value.details() or "").startswith("auth_rejected:"), label
        assert cluster.svc0._metrics.get("trunk_pull_auth_rejected", 0.0) == before + 1

    # A home header signed for a DIFFERENT pull does not open this one.
    other = cluster.home_auth.rpc_metadata("TrunkPullEnvelopes", {"cursors": [[0, 0]], "max_envelopes": 1, "max_bytes": 1})
    with pytest.raises(grpc.RpcError) as err:
        list(cluster.stub0.TrunkPullEnvelopes(req, timeout=5.0, metadata=other))
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED

    pulled = cluster.home_transport.pull_envelopes([0], 0)
    assert [e.offer_id for _s, e, _p in pulled] == ["secret-offer-1"]
    pulled = cluster.home_transport.pull_envelopes([0], {0: 0}, max_envelopes=8, max_bytes=1 << 20)
    assert len(pulled) == 1


def test_retain_until_refuses_non_home_even_with_the_lease_token(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _make_checkpoint(0, version=2, relays=cluster.relays, term=grant.term)
    cluster.home_transport.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
    _learner_is_admitted(cluster, "retain-admitted")
    assert len(cluster.home_transport.pull_envelopes([0], 0)) == 1
    # The attacker is handed the home's real lease credentials: the
    # signature, not the lease secret, is what must stop it.
    req = pb.TrunkRetainRequest(
        run_id=RUN_ID, fragment_id=0, version=2, holder_id=HOLDER_ID, term=grant.term,
        lease_token=grant.token,
    )
    detail = {"fragment_id": 0, "version": 2, "term": grant.term}
    for name, stub, svc in (("home", cluster.stub0, cluster.svc0), ("mirror", cluster.stub1, cluster.svc1)):
        for label, md in cluster.attacker_mds("TrunkRetainUntil", detail):
            before = svc._metrics.get("trunk_retain_auth_rejected", 0.0)
            ack = stub.TrunkRetainUntil(req, timeout=5.0, **_kw(md))
            assert not ack.accepted, f"attacker retain accepted: {name} {label}"
            assert ack.reason.startswith("auth_rejected:"), f"{name} {label}: {ack.reason}"
            assert svc._metrics.get("trunk_retain_auth_rejected", 0.0) == before + 1
    assert int(cluster.svc0.store.trunk_head(RUN_ID, 0)["retain_until"]) == 0
    assert len(cluster.home_transport.pull_envelopes([0], 0)) == 1

    # Legitimate: through the mirror (forwarded with the home's header)...
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        via_mirror.token, via_mirror.term = cluster.home_transport.token, cluster.home_transport.term
        res = via_mirror.retain_until(0, 1)
        assert res["accepted"] and res["retain_until"] == 1, res
    finally:
        via_mirror.close()
    # ...and directly at the home relay.
    res = cluster.home_transport.retain_until(0, 2)
    assert res["accepted"] and res["retain_until"] == 2, res
    assert int(cluster.svc0.store.trunk_head(RUN_ID, 0)["retain_until"]) == 2


def test_submit_envelope_resolves_learner_tier_from_the_relay_runtime(monkeypatch):
    """TrunkSubmitEnvelope read ``self._dyn_runtime``, which nothing sets, so
    a two-tier run never passed the learner's vouch metadata to the home."""
    from mesh.control import learner_tier as LT
    from mesh.runtime.backbone.server import BackboneServicer

    monkeypatch.setattr(LT, "is_enabled", lambda ro: bool(ro.get("learner_tier", {}).get("enabled")))
    seen: dict = {}

    class _Home:
        def _maybe_refresh_home_map(self, run_id):
            pass

        def is_home(self, fid):
            return True

        def submit_envelope(self, run_id, env, packets, *, auth_md=None, learner_tier_enabled=False):
            seen.update(auth_md=auth_md, learner_tier_enabled=learner_tier_enabled)
            return {"accepted": True, "reason": "accepted", "duplicate": False, "seq": 1}

    md = [("x-mesh-trunk-node-auth", "{}"), ("x-mesh-learner-vouch-proof", "AAAA")]
    ro = {
        "run_id": "r1", "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True},
        "learner_tier": {"enabled": True},
    }
    servicer = object.__new__(BackboneServicer)
    assert not hasattr(servicer, "_dyn_runtime")
    servicer.config = SimpleNamespace(csrda_max_contrib_bytes=16 << 20)
    servicer.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)))
    servicer._record = lambda *a, **kw: None
    servicer._run = lambda *a, **kw: None
    servicer._require_trunk_home = lambda ctx: _Home()
    servicer._lane_fence_node = lambda run_id, nid: ""
    servicer._trunk_auth = lambda: SimpleNamespace(verify_submit=lambda *a, **kw: list(md))
    servicer._note_progress = lambda *a, **kw: None
    env, pkts = _make_sample_envelope(0, 42, ["a:1", "b:1"], offer_id="lt-1")
    ack = servicer.TrunkSubmitEnvelope(iter(th.envelope_frames("r1", env, pkts)), SimpleNamespace())
    assert ack.accepted
    assert seen == {"auth_md": md, "learner_tier_enabled": True}

    # A run without the tier: the tier flag is off, and the author's verified statement still goes to the
    # intake. (This used to pin "no metadata stored": that was review finding C2, a home that verifies
    # the author got offers without the author's statement; tests/runtime/
    # test_c2_relay_keeps_author_statement.py.)
    ro["learner_tier"] = {"enabled": False}
    seen.clear()
    env, pkts = _make_sample_envelope(0, 42, ["a:1", "b:1"], offer_id="lt-2")
    assert servicer.TrunkSubmitEnvelope(iter(th.envelope_frames("r1", env, pkts)), SimpleNamespace()).accepted
    assert seen == {"auth_md": md, "learner_tier_enabled": False}

    # A verifier that returned no statement (no signatures in use): nothing is passed, as always.
    servicer._trunk_auth = lambda: SimpleNamespace(verify_submit=lambda *a, **kw: [])
    seen.clear()
    env, pkts = _make_sample_envelope(0, 42, ["a:1", "b:1"], offer_id="lt-3")
    assert servicer.TrunkSubmitEnvelope(iter(th.envelope_frames("r1", env, pkts)), SimpleNamespace()).accepted
    assert seen == {"auth_md": None, "learner_tier_enabled": False}
