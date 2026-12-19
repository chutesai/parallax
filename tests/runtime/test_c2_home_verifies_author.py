"""A trunk home verifies the AUTHOR of every offer; a relay cannot forge one.

Review finding C2. Trust model: relays are trusted for availability, NOT for authorship. An offer reaches
its trunk home through a relay (stored there, copied between relays, pulled by the home). The home must
therefore check, itself, the Ed25519 signature the author made over the envelope and its packets, against
the author's key as the control store records it. Before the fix a founding owner (a member of the first
tier, which sends no relay vouch) was accepted on a membership lookup alone, and a home in open-admission
mode without the learner tier checked no signature at all: a compromised relay could strip the author's
statement, or write an envelope naming any live owner, and the home merged it with owner weight.

Actors, all real: a control store (the real binary, three members) holding validator-quorum admission
records and participant rows; an honest owner signing with the fleet's own signer
(``LearnerTrunkAuth.submit_metadata``); an honest relay (a real ``TrunkHome`` intake on a real backbone
store: ``submit_envelope`` then ``pull_envelopes``); the trunk home's own checks
(``Home._init_open_admission_etcd`` against that store, then ``HomeLearnerOfferVerifier`` built as
``Home._attach_open_admission_guard`` builds it, and ``Home._check_open_admission_offer``); and the
attacker: a relay that edits what it stored before the home pulls it.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import members as M, open_admission as OA, schema as S
from mesh.control.client import EtcdControlStore, Put
from mesh.runtime.backbone import trunk_home as TH
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.backbone.trunk_auth import NODE_AUTH_HEADER, LearnerTrunkAuth, node_id_for_pubkey
from mesh.runtime.trunk_syncer import wire as W
from mesh.wire import ids
from ops.a1 import run_syncer_home as RSH
from tests.runtime.test_trunk_open_admission_fail_closed import _admit_to_store, _make_run_object

RUN_ID = "c" * 32


def _etcd_bin() -> str | None:
    for cand in (os.environ.get("DYN_ETCD_BIN", ""),
                 "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd",
                 shutil.which("etcd") or ""):
        if cand and Path(cand).is_file():
            return cand
    return None


def _stored(row) -> dict:
    """The envelope as the relay stored it (what its pull stream serialises for the home)."""
    env = row["envelope"]
    return copy.deepcopy(env) if isinstance(env, dict) else json.loads(env)


class _Key:
    def __init__(self, seed_byte: int):
        self.seed = bytes([seed_byte]) * 32
        self.pub = OA.public_from_seed(self.seed)
        self.pid = ids.participant_id(self.pub)
        self.nid = node_id_for_pubkey(self.pub)

    def signer(self) -> LearnerTrunkAuth:
        return LearnerTrunkAuth(run_id=RUN_ID, participant_id=self.pid, node_id=self.nid, seed=self.seed,
                                pubkey=self.pub)


class World:
    """The control store with one admitted, live founding owner; one relay; one trunk home."""

    def __init__(self, tmp_path: Path, monkeypatch):
        from ops.fleet.test_environment import ProcessTable, _allocate, start_local_etcd

        etcd_bin = _etcd_bin()
        if not etcd_bin:
            pytest.skip("control store binary not found")
        os.environ["DYN_ETCD_BIN"] = etcd_bin
        self.table = ProcessTable(track_descendants=True)
        try:
            etcd = start_local_etcd(tmp_path / "etcd", self.table, deadline_s=30.0,
                                    client_ports=_allocate("127.0.0.1", 3))
            self.store = EtcdControlStore(etcd["endpoints"], expected_cluster_id=int(etcd["cluster_id_hex"], 16))
            self.ro, self.val_seeds = _make_run_object(RUN_ID)
            self.part = S.Partition(RUN_ID, "members")
            self.owner = _Key(41)
            self._admit_and_join(self.owner, owner=True)
            self.tmp_path = tmp_path
            self._relay_stores = []
            # the trunk home: its real control-store initialisation and its real guards
            monkeypatch.setenv("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", ",".join(etcd["endpoints"]))
            monkeypatch.setenv("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", str(etcd["cluster_id_hex"]))
            for var in ("MESH_OPEN_ADMISSION_RUN_OBJECT", "MESH_TRUNK_RUN_OBJECT", "MESH_TRUNK_RUN_OBJECT_PATH"):
                monkeypatch.delenv(var, raising=False)
            home = object.__new__(RSH.Home)
            home.cfg = SimpleNamespace(dynamic_roster=False, run_id=RUN_ID, state_dir=None, run_object_path="",
                                       admission_poll_s=2.0, admission_store_grace_s=30.0)
            home._verified_run_object = self.ro
            home.update_guards = None
            home.roster_tracker = None
            home.syncer = SimpleNamespace(offer_auth_guard=None, auto_admit_guard=None)
            home._init_open_admission_etcd()
            assert home._oa_reader is not None, getattr(home, "_oa_init_failed", None)
            self.home = home
        except BaseException:
            self.table.close()
            raise
        self._offers = 0

    def close(self):
        for store in self._relay_stores:
            try:
                store.close()
            except Exception:
                pass
        self.table.close()

    def _admit_and_join(self, key: _Key, *, owner: bool) -> None:
        _admit_to_store(self.store, self.ro, self.val_seeds, key.pub)
        pdoc = {
            "v": 1, "participant_id": key.pid, "node_pubkey": key.pub, "incarnation": 1, "term": 1,
            "status": "live", "launch_generation": 1, "launch_nonce_digest": ids.sha256(b"c2"),
            "token_id": "0" * 32, "capacity_class": "spark-gb10-128", "package_digest": ids.sha256(b"pkg"),
            "composer_base": 0, "composer_count": 1, "owner_eligibility": bool(owner),
            "admitted_unix_ms": int(time.time() * 1000),
        }
        assert self.store.txn([], [Put(self.part.key(S.rest("part", key.pid)), M.PARTICIPANT_RECORD.encode(pdoc))], []).succeeded

    # -- the two guards a home installs -------------------------------------------------------------
    def guard(self, mode: str):
        if mode == "two_tier":
            # exactly what Home._attach_open_admission_guard builds when the learner tier is sealed; an
            # owner offer carries no relay vouch, so the learner proof verifier must never be consulted
            class _NeverAsked:
                def verify(self, *a, **k):
                    raise AssertionError("an owner offer has no relay vouch to verify")

            return RSH.HomeLearnerOfferVerifier(
                run_id=RUN_ID, run_object=self.ro, learner_verifier=_NeverAsked(),
                tier1_member_check=self.home._check_auto_admit_node,
            ).verify_offer
        self.home._learner_verifier = None
        self.home._attach_open_admission_guard()
        guard = self.home.syncer.offer_auth_guard
        assert guard is not None
        return guard

    def new_relay(self):
        """A relay: the real intake object on its own backbone store."""
        store = BackboneStore(self.tmp_path / f"relay-{len(self._relay_stores)}.sqlite")
        self._relay_stores.append(store)
        return TH.TrunkHome(store=store, relays=["127.0.0.1:19999"], self_relay="127.0.0.1:19999",
                            peer_stub=lambda _ep: None, verify_csrc=False)

    # -- an offer on its way ------------------------------------------------------------------------
    def offer(self, key: _Key, *, node_id: int | None = None, payload: bytes = b"honest-update"):
        self._offers += 1
        env = {
            "run_epoch": 0, "term": 1, "fragment_id": 0, "version": 0,
            "node_id": int(key.nid if node_id is None else node_id), "incarnation": 1,
            "offer_id": f"offer-{self._offers}", "base_digest": "0" * 64, "c_tokens": 4096, "c_steps": 1,
            "lanes": [{"cls": "avg", "g_norm": 1.0, "e_norm": 0.0, "fresh_cid": W.cid_of(payload),
                       "fresh_bytes": len(payload), "debt_cid": "", "debt_bytes": 0}],
        }
        return env, [("avg", "fresh", payload)]

    def through_the_relay(self, env, packets, auth_md, tamper=None):
        """Honest relay intake; ``tamper(stored_envelope_dict, packets) -> (dict, packets)`` is the
        compromised relay editing its own store before the home pulls."""
        relay = self.new_relay()
        ack = relay.submit_envelope(RUN_ID, env, packets, auth_md=auth_md)
        assert ack["accepted"] is True, ack
        row = [r for r in relay.pull_envelopes(RUN_ID, {0: 0}, max_envelopes=1000)
               if _stored(r)["offer_id"] == env["offer_id"]][0]
        raw = _stored(row)
        pkts = {(str(c), str(k)): bytes(data) for c, k, _cid, data in row["packets"]}
        if tamper is not None:
            raw, pkts = tamper(raw, pkts)
        # what the home's transport does with a pulled row (trunk_transport.pull_envelopes)
        learner_auth = raw.pop("_learner_auth", None)
        obj = TH.from_plain(W.Envelope, TH.check_envelope(raw))
        if isinstance(learner_auth, dict) and learner_auth:
            object.__setattr__(obj, "_learner_auth", learner_auth)
        return obj, pkts


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        w = World(tmp_path_factory.mktemp("c2"), monkeypatch)
        try:
            yield w
        finally:
            w.close()


MODES = ("two_tier", "open_admission")
by_mode = pytest.mark.parametrize("mode", MODES)


def _strip(raw, pkts):
    raw = dict(raw)
    raw.pop("_learner_auth", None)
    return raw, pkts


@by_mode
def test_honest_owner_offer_is_accepted_end_to_end(world, mode):
    env, packets = world.offer(world.owner)
    md = world.owner.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md)
    assert getattr(obj, "_learner_auth", {}).get(NODE_AUTH_HEADER), "the relay did not keep the author's signature"
    assert world.guard(mode)(obj, pkts) is None


@by_mode
def test_relay_that_strips_the_owner_signature_is_refused(world, mode):
    env, packets = world.offer(world.owner)
    md = world.owner.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md, tamper=_strip)
    assert world.guard(mode)(obj, pkts) is not None, "an owner offer without its signature was accepted"


@by_mode
def test_relay_that_writes_an_envelope_naming_a_live_owner_is_refused(world, mode):
    """The relay never saw the owner: it writes the whole offer itself (no signature to give)."""
    env, packets = world.offer(world.owner, payload=b"poisoned-update")
    obj, pkts = world.through_the_relay(env, packets, None)
    assert world.guard(mode)(obj, pkts) is not None, "a relay-written owner offer was accepted"


@by_mode
def test_relay_that_swaps_the_packets_under_a_real_signature_is_refused(world, mode):
    def swap(raw, pkts):
        return raw, {k: b"poisoned-update" for k in pkts}

    env, packets = world.offer(world.owner)
    md = world.owner.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md, tamper=swap)
    assert world.guard(mode)(obj, pkts) is not None, "packets the owner never signed were accepted"


@by_mode
def test_relay_that_replays_a_real_signature_on_another_offer_is_refused(world, mode):
    env, packets = world.offer(world.owner)
    md = world.owner.signer().submit_metadata(env, packets)
    forged, forged_packets = world.offer(world.owner, payload=b"poisoned-update")
    obj, pkts = world.through_the_relay(forged, forged_packets, md)
    assert world.guard(mode)(obj, pkts) is not None, "a signature made for another offer was accepted"


@by_mode
def test_relay_signing_with_its_own_key_under_the_owner_node_id_is_refused(world, mode):
    attacker = _Key(99)
    env, packets = world.offer(attacker, node_id=world.owner.nid, payload=b"poisoned-update")
    md = attacker.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md)
    assert world.guard(mode)(obj, pkts) is not None, "an offer signed by another key was accepted as the owner's"


def test_a_key_that_is_not_the_recorded_key_of_the_member_is_refused_even_with_the_same_node_id(world):
    """Node ids are 31 bits of a hash: a second key with the owner's node id can be found by search. The
    home compares the signing key with the key in the member's control-store row, never the node id alone."""
    other = _Key(77)
    try:
        res = world.home._check_auto_admit_node(world.owner.nid, 1, pubkey=other.pub)
    except TypeError:
        pytest.fail("the home's member check looks a member up by node id and cannot compare the signing key")
    assert res is not None and res != "open_admission_unavailable", res
    assert world.home._check_auto_admit_node(world.owner.nid, 1, pubkey=world.owner.pub) is None


@by_mode
def test_signed_offer_of_a_key_that_was_never_admitted_is_refused(world, mode):
    stranger = _Key(55)
    env, packets = world.offer(stranger)
    md = stranger.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md)
    assert world.guard(mode)(obj, pkts) is not None


def test_dynamic_roster_home_checks_authorship_too(world):
    """With the automatic roster the roster tracker decides membership from the admission records; the
    home still checks who wrote the offer."""
    home = world.home
    saved = (home.cfg, home.roster_tracker, home.syncer.offer_auth_guard, home.syncer.auto_admit_guard)
    try:
        home._learner_verifier = None
        home.cfg = SimpleNamespace(**{**vars(home.cfg), "dynamic_roster": True})
        home.roster_tracker = object()
        home.syncer.offer_auth_guard = None
        home._attach_open_admission_guard()
        guard = home.syncer.offer_auth_guard
        assert guard is not None, "a home with the automatic roster installs no authorship check"
        env, packets = world.offer(world.owner)
        md = world.owner.signer().submit_metadata(env, packets)
        obj, pkts = world.through_the_relay(env, packets, md)
        assert guard(obj, pkts) is None
        obj, pkts = world.through_the_relay(*world.offer(world.owner, payload=b"poisoned-update"), None)
        assert guard(obj, pkts) is not None
        stranger = _Key(56)
        env, packets = world.offer(stranger)
        obj, pkts = world.through_the_relay(env, packets, stranger.signer().submit_metadata(env, packets))
        assert guard(obj, pkts) is not None
    finally:
        home.cfg, home.roster_tracker, home.syncer.offer_auth_guard, home.syncer.auto_admit_guard = saved


def test_relay_keeps_nothing_new_when_no_signature_came(world):
    """Defaults: a submit without the author's header stores the envelope exactly as before."""
    env, packets = world.offer(world.owner)
    relay = world.new_relay()
    ack = relay.submit_envelope(RUN_ID, env, packets)
    assert ack["accepted"] is True
    row = relay.pull_envelopes(RUN_ID, {0: 0}, max_envelopes=1000)[-1]
    assert "_learner_auth" not in _stored(row)
    assert TH.check_envelope(_stored(row)) == TH.check_envelope(env)
