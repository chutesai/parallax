"""Signed submit binding and relay-side caps on what one learner can park (review finding H11).

1. A relay started with an auth file dropped the sealed ``require_bound_scalars``: scalar binding was
   silently off although the run sealed it.
2. With scalars bound, the signature still left the envelope's control fields outside
   (``fragment_generation``, ``run_epoch``, ``term``, ``base_digest``, ``density``, ``density_epoch``,
   ``step_s``, ``nominal_tokens_per_step``, ``nominal_sequence``, ``pacing``): a relay could change them
   on an honest learner's offer (a huge ``fragment_generation`` locks the learner out at the home).
3. The relay's intake took an offer for ANY future version and treated every ``fragment_generation`` as a
   fresh slot outside the per-learner count: one admitted learner could fill the pending queue
   (``home_busy`` for everyone) and grow the usage table without limit.
4. Without the learner tier, every submit from a key not in the short-lived cache built a new admission
   store reader (its own log verification) and added a cache entry that was never evicted.

Real objects: the fleet's signer (``LearnerTrunkAuth``), the relay's verifier
(``RelayTrunkAuthVerifier``), the home's signature check, the relay's intake (``TrunkHome`` on a real
backbone store) and, for part 4, the real control store binary.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA, schema as S
from mesh.control.update_guards import default_policy
from mesh.runtime.backbone import trunk_auth as TA, trunk_home as TH
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.trunk_syncer import wire as W
from mesh.wire import ids

RUN_ID = "d" * 32


class _Ctx:
    def __init__(self, md):
        self._md = list(md)

    def invocation_metadata(self):
        return list(self._md)


class _Key:
    def __init__(self, seed: bytes | None = None):
        sk = SigningKey(seed) if seed is not None else SigningKey.generate()
        self.seed, self.pub = bytes(sk), bytes(sk.verify_key)
        self.pid, self.nid = ids.participant_id(self.pub), TA.node_id_for_pubkey(self.pub)

    def signer(self, **kw) -> TA.LearnerTrunkAuth:
        return TA.LearnerTrunkAuth(run_id=RUN_ID, participant_id=self.pid, node_id=self.nid, seed=self.seed,
                                   pubkey=self.pub, **kw)


def _offer(node_id: int, *, version: int = 0, incarnation: int = 1, fragment_generation: int = 0,
           offer_id: str = "offer-1", payload: bytes = b"update-bytes"):
    env = W.Envelope(
        run_epoch=0, term=1, fragment_id=0, version=version, node_id=node_id, incarnation=incarnation,
        offer_id=offer_id, c_tokens=4096, c_steps=1, base_digest="0" * 64,
        lanes=(W.LanePacket.from_dict({"cls": "avg", "g_norm": 1.0, "e_norm": 0.0, "fresh_cid": W.cid_of(payload),
                                       "fresh_bytes": len(payload), "debt_cid": "", "debt_bytes": 0}),),
        step_s=1.5, density=0.25, density_epoch=3, fragment_generation=fragment_generation,
        nominal_tokens_per_step=4096, nominal_sequence=7,
    )
    return env.to_dict(), [("avg", "fresh", payload)]


# ------------------------------------------------------------------------------------------- part 1


def test_relay_started_with_an_auth_file_keeps_the_sealed_scalar_binding(tmp_path):
    key = _Key()
    auth_file = tmp_path / "trunk_auth.json"
    auth_file.write_text(json.dumps({"require_auth": True, "admitted_nodes": {str(key.nid): key.pub.hex()}}))
    ro = {"run_id": RUN_ID, "update_guards": default_policy(require_bound_scalars=True)}
    verifier = TA.RelayTrunkAuthVerifier.from_env_or_policy(
        env={"MESH_TRUNK_AUTH_FILE": str(auth_file)}, dyn_runtime=SimpleNamespace(ro=ro),
    )
    assert verifier.require_bound_scalars is True, "the auth-file branch dropped the sealed require_bound_scalars"
    env_d, pkts = _offer(key.nid)
    unbound = key.signer(bind_scalars=False).submit_metadata(env_d, pkts)
    with pytest.raises(TA.TrunkAuthError, match="scalars"):
        verifier.verify_submit(_Ctx(unbound), run_id=RUN_ID, env_dict=env_d, packets=pkts)
    # and without the sealed key the same file gives the same verifier as before
    plain = TA.RelayTrunkAuthVerifier.from_env_or_policy(
        env={"MESH_TRUNK_AUTH_FILE": str(auth_file)}, dyn_runtime=SimpleNamespace(ro={"run_id": RUN_ID}),
    )
    assert plain.require_bound_scalars is False
    plain.verify_submit(_Ctx(unbound), run_id=RUN_ID, env_dict=env_d, packets=pkts)


# ------------------------------------------------------------------------------------------- part 2

CONTROL_FIELD_EDITS = {
    "fragment_generation": lambda d: {**d, "fragment_generation": 2 ** 60},
    "run_epoch": lambda d: {**d, "run_epoch": d["run_epoch"] + 1},
    "term": lambda d: {**d, "term": d["term"] + 5},
    "base_digest": lambda d: {**d, "base_digest": "1" * 64},
    "density": lambda d: {**d, "density": 1.0},
    "density_epoch": lambda d: {**d, "density_epoch": 9},
    "step_s": lambda d: {**d, "step_s": 3600.0},
    "nominal_tokens_per_step": lambda d: {**d, "nominal_tokens_per_step": 1 << 20},
    "nominal_sequence": lambda d: {**d, "nominal_sequence": 99},
    "pacing": lambda d: {**d, "pacing": [0.5, 0.001, 4096.0, 8.0, 1.0, 3.0, 1.0]},
}


@pytest.mark.parametrize("field", sorted(CONTROL_FIELD_EDITS))
def test_relay_cannot_change_a_control_field_of_an_offer_signed_with_bound_scalars(field):
    key = _Key()
    env_d, pkts = _offer(key.nid)
    md = key.signer(bind_scalars=True).submit_metadata(env_d, pkts)
    verifier = TA.RelayTrunkAuthVerifier(require_auth=True, admitted_nodes={key.nid: key.pub},
                                         require_bound_scalars=True)
    verifier.verify_submit(_Ctx(md), run_id=RUN_ID, env_dict=env_d, packets=pkts)      # as signed: accepted
    edited = CONTROL_FIELD_EDITS[field](env_d)
    try:
        W.Envelope.from_dict(edited)
    except Exception as exc:
        # (was a skip: a table entry the envelope no longer takes would have left the field untested)
        pytest.fail(f"the edit of {field} is not an envelope any more ({exc!r}): correct CONTROL_FIELD_EDITS")
    with pytest.raises(TA.TrunkAuthError):
        verifier.verify_submit(_Ctx(md), run_id=RUN_ID, env_dict=edited, packets=pkts)


def test_home_refuses_a_control_field_changed_by_the_relay():
    from ops.a1.run_syncer_home import verify_offer_author_signature

    key = _Key()
    env_d, pkts = _offer(key.nid)
    md = dict(key.signer(bind_scalars=True).submit_metadata(env_d, pkts))
    packets = {(c, k): data for c, k, data in pkts}
    now_ms = int(time.time() * 1000)
    kw = dict(run_id=RUN_ID, now_ms=now_ms, max_skew_s=300.0, require_bound_scalars=True)
    reason, who = verify_offer_author_signature(W.Envelope.from_dict(env_d), packets, md, **kw)
    assert reason is None and who["pub"] == key.pub
    locked_out = W.Envelope.from_dict({**env_d, "fragment_generation": 2 ** 60})
    reason, _ = verify_offer_author_signature(locked_out, packets, md, **kw)
    assert reason is not None, "the home accepted a fragment_generation the learner never signed"


def test_signature_of_the_earlier_binding_is_refused_where_binding_is_required_and_kept_where_it_is_not():
    """Wire compatibility. A header with ``scalars_bound: true`` alone (the earlier binding: weights and
    grant ids only) is verified as before where binding is NOT required, and refused where it is: there
    the control fields must be inside the signature (``scalars_binding: 2`` beside it)."""
    key = _Key()
    env_d, pkts = _offer(key.nid)
    signer = key.signer(bind_scalars=True)
    md = signer.submit_metadata(env_d, pkts)
    payload = json.loads(dict(md)[TA.NODE_AUTH_HEADER])
    assert payload["scalars_bound"] is True and payload.get("scalars_binding") == 2
    # an earlier build's header: same key, earlier digest, marker true
    ts_ms = int(time.time() * 1000)
    old_sha = TA._submit_scalars_digest(env_d, version=1)
    msg = TA._submit_preimage(run_id=RUN_ID, fragment_id=0, version=0, node_id=key.nid, incarnation=1,
                              offer_id=env_d["offer_id"], packets_sha256=TA._packet_cids_digest(pkts), ts_ms=ts_ms,
                              scalars_sha256=old_sha)
    old = {"v": 1, "participant_id": key.pid, "node_id": key.nid, "pubkey_hex": key.pub.hex(), "ts_ms": ts_ms,
           "sig_hex": TA._sign(key.seed, msg), "scalars_bound": True}
    old_md = [(TA.NODE_AUTH_HEADER, json.dumps(old, sort_keys=True, separators=(",", ":")))]
    strict = TA.RelayTrunkAuthVerifier(require_auth=True, admitted_nodes={key.nid: key.pub}, require_bound_scalars=True)
    with pytest.raises(TA.TrunkAuthError, match="scalars"):
        strict.verify_submit(_Ctx(old_md), run_id=RUN_ID, env_dict=env_d, packets=pkts)
    lax = TA.RelayTrunkAuthVerifier(require_auth=True, admitted_nodes={key.nid: key.pub}, require_bound_scalars=False)
    lax.verify_submit(_Ctx(old_md), run_id=RUN_ID, env_dict=env_d, packets=pkts)
    lax.verify_submit(_Ctx(md), run_id=RUN_ID, env_dict=env_d, packets=pkts)


def test_unbound_signature_is_byte_identical_to_before():
    """Defaults: a signer that does not bind scalars signs exactly the preimage it always signed."""
    key = _Key(b"\x07" * 32)
    env_d, pkts = _offer(key.nid)
    md = key.signer().submit_metadata(env_d, pkts, now_ms=1_700_000_000_000)
    payload = json.loads(dict(md)[TA.NODE_AUTH_HEADER])
    assert "scalars_bound" not in payload
    msg = TA._submit_preimage(run_id=RUN_ID, fragment_id=0, version=0, node_id=key.nid, incarnation=1,
                              offer_id=env_d["offer_id"], packets_sha256=TA._packet_cids_digest(pkts),
                              ts_ms=1_700_000_000_000)
    assert payload["sig_hex"] == TA._sign(key.seed, msg)


# ------------------------------------------------------------------------------------------- part 3


@pytest.fixture()
def relay(tmp_path, monkeypatch):
    for var in ("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", "MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND",
                "MESH_TRUNK_DYNAMIC_HOMES"):
        monkeypatch.delenv(var, raising=False)
    store = BackboneStore(tmp_path / "relay.sqlite")
    try:
        yield TH.TrunkHome(store=store, relays=["127.0.0.1:19999"], self_relay="127.0.0.1:19999",
                           peer_stub=lambda _ep: None, verify_csrc=False)
    finally:
        store.close()


def test_offer_for_a_version_beyond_the_next_one_is_refused(relay):
    relay.register_genesis(RUN_ID, {0: "0" * 64})          # the relay knows the fragment: head version 0
    key = _Key()
    accepted = []
    for version in (0, 1, 2, 5, 1000, 2 ** 40):
        env_d, pkts = _offer(key.nid, version=version, offer_id=f"o-{version}")
        ack = relay.submit_envelope(RUN_ID, env_d, pkts)
        if ack["accepted"]:
            accepted.append(version)
        else:
            assert ack["reason"] == "future_version", ack
    assert accepted == [0, 1], f"the relay stored offers for versions no round can reach yet: {accepted}"


def test_one_learner_cannot_open_a_new_slot_per_fragment_generation(relay):
    """At defaults (no variable set, no sealed key): one learner, one version, one incarnation."""
    key = _Key()
    accepted = 0
    for gen in range(64):
        env_d, pkts = _offer(key.nid, fragment_generation=gen, offer_id=f"o-{gen}")
        ack = relay.submit_envelope(RUN_ID, env_d, pkts)
        accepted += bool(ack["accepted"])
        if not ack["accepted"]:
            assert ack["reason"] == "learner_limit_exceeded", ack
    assert 1 <= accepted <= 4, f"one learner parked {accepted} offers for one round"
    # another learner is not affected
    other = _Key()
    env_d, pkts = _offer(other.nid, offer_id="other-0")
    assert relay.submit_envelope(RUN_ID, env_d, pkts)["accepted"] is True


def test_fragment_generation_counts_against_a_configured_slot_cap(relay):
    """The review's exact case: with the cap set (2), stepping ``fragment_generation`` got past it."""
    relay.max_inc_per_learner_round = 2
    key = _Key()
    acks = []
    for gen in range(6):
        env_d, pkts = _offer(key.nid, fragment_generation=gen, offer_id=f"o-{gen}")
        acks.append(relay.submit_envelope(RUN_ID, env_d, pkts))
    assert [a["accepted"] for a in acks] == [True, True, False, False, False, False]
    assert {a["reason"] for a in acks[2:]} == {"learner_limit_exceeded"}


def test_usage_table_of_the_relay_is_bounded(relay):
    relay.max_learner_round_entries = 64
    for i in range(300):
        key = _Key()
        env_d, pkts = _offer(key.nid, offer_id=f"o-{i}")
        assert relay.submit_envelope(RUN_ID, env_d, pkts)["accepted"] is True
    assert len(relay._learner_round_usage) <= 64, len(relay._learner_round_usage)


# ------------------------------------------------------------------------------------------- part 4


class _CountingStore:
    """The real control store client, with its reads counted."""

    def __init__(self, inner):
        self._inner = inner
        self.prefix_scans = 0
        self.gets = 0

    def range_prefix(self, *a, **k):
        self.prefix_scans += 1
        return self._inner.range_prefix(*a, **k)

    def get(self, *a, **k):
        self.gets += 1
        return self._inner.get(*a, **k)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_fresh_keys_cannot_drive_log_scans_or_grow_the_admission_cache(tmp_path):
    from tests.runtime.test_c2_home_verifies_author import World, _Key as _AdmittedKey

    with pytest.MonkeyPatch.context() as mp:
        world = World(tmp_path, mp)
    try:
        ro = world.ro
        store = _CountingStore(world.store)
        verifier = TA.RelayTrunkAuthVerifier(
            require_auth=True,
            dyn_runtime=SimpleNamespace(store=store, ro=ro, members_partition=S.Partition(ro["run_id"], "members"),
                                        require_members_row=False),
            open_admission_cache_ttl_s=60.0,
        )
        assert OA.is_enabled(ro)

        def submit(key_seed_or_key):
            k = key_seed_or_key
            signer = TA.LearnerTrunkAuth(run_id=ro["run_id"], participant_id=k.pid, node_id=k.nid, seed=k.seed,
                                         pubkey=k.pub)
            env_d, pkts = _offer(k.nid)
            verifier.verify_submit(_Ctx(signer.submit_metadata(env_d, pkts)), run_id=ro["run_id"], env_dict=env_d,
                                   packets=pkts)

        for i in range(40):                                  # an admission log of some length
            world._admit_and_join(_AdmittedKey(100 + i), owner=False)
        submit(world.owner)                                  # the admitted member is accepted
        scans_for_one, gets_for_one = store.prefix_scans, store.gets
        verifier.max_open_admission_cache_entries = 128
        refused = 0
        n = 400
        for _ in range(n):
            try:
                submit(_Key())
            except TA.TrunkAuthError:
                refused += 1
        assert refused == n
        scans = store.prefix_scans - scans_for_one
        print(f"MEASURED admitted submit: {scans_for_one} prefix scans, {gets_for_one} point reads; "
              f"{n} unknown-key submits: {scans} prefix scans, {store.gets - gets_for_one} point reads; "
              f"cache entries {len(verifier._oa_cache)}")
        assert scans <= max(8, 2 * scans_for_one), (
            f"{n} submits from unknown keys caused {scans} control-store prefix scans "
            f"(the first, admitted, submit took {scans_for_one})")
        reads_per_miss = (store.gets - gets_for_one) / n
        assert reads_per_miss <= 12, (
            f"an unknown key costs {reads_per_miss:.1f} control-store reads per submit with 41 admission "
            f"records in the log (the admitted member's first submit took {gets_for_one})")
        assert len(verifier._oa_cache) <= 128, f"admission cache holds {len(verifier._oa_cache)} entries"
        submit(world.owner)                                  # and the member is still accepted afterwards
    finally:
        world.close()
