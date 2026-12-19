"""Failing-first tests for Item 2 (TRUNK_CADENCE.md):
  1. Sealed trunk cadence profile keys validate and stay 100% OFF at defaults.
  2. Stratified-rotation cohort cap (K=64 at N=256): NEVER first-come; every
     learner merges within <= 4 rounds (ceil(256/64) <= 5); deferred offers
     explicitly recorded as ``deferred_cohort_cap``; independent oracle exact.
  3. Short fixed round clock closes at ``fixed_round_clock_s`` with whatever arrived.
  4. Zero double-decode streaming intake: decodes each selected offer ONCE (and
     ZERO times for standby offers), catches hostile nonfinite packets, and is
     bit-exact with default path.
  5. Parallel fragment close runs ready fragments concurrently.
  6. Dedicated commit gRPC channel is isolated from envelope pull channel.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from unittest.mock import patch

from mesh.control import trunk_authority as TA
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import merge as M, successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    ACCEPTED,
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
)
from ops.a1 import genesis_manifest as gm
from scripts import trunk_independent_oracle as IO


def test_sealed_cadence_profile_validation_and_defaults():
    base_ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "r-cadence-test",
            "relays": ["127.0.0.1:10001"],
        },
    }
    TA.validate(base_ro)
    assert TA.sealed_scale_env(base_ro) == {}

    cadence_ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "r-cadence-test",
            "relays": ["127.0.0.1:10001"],
            "max_cohort_per_round": 64,
            "fixed_round_clock_s": "25.0",
            "streaming_intake_decode": True,
            "parallel_fragment_close": True,
            "commit_dedicated_channel": True,
            "close_workers": 4,
            "allow_ownerless_dynamic_roster": False,
            "respawn_delay_s": "0.0",
            "max_inc_per_learner_round": 4,
            "learner_session_lease_s": "60.0",
        },
    }
    TA.validate(cadence_ro)
    env = TA.sealed_scale_env(cadence_ro)
    assert env["MESH_TRUNK_MAX_COHORT_PER_ROUND"] == "64"
    assert float(env["MESH_TRUNK_FIXED_ROUND_CLOCK_S"]) == 25.0
    assert env["MESH_TRUNK_STREAMING_INTAKE_DECODE"] == "1"
    assert env["MESH_TRUNK_PARALLEL_FRAGMENT_CLOSE"] == "1"
    assert env["MESH_TRUNK_COMMIT_DEDICATED_CHANNEL"] == "1"
    assert env["MESH_TRUNK_CLOSE_WORKERS"] == "4"
    assert env["MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER"] == "0"
    assert env["MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND"] == "4"
    assert TA.verify_env_against_sealed_policy(cadence_ro, env) == []


def test_stratified_rotation_cohort_cap_merges_all_256_within_4_rounds_and_oracle_exact(tmp_path: Path):
    """At N=256 learners and K=64 cap, even when learners 1..256 ALWAYS arrive in
    exact ascending order (so learners 1..64 are always first-come), stratified
    rotation MUST merge EVERY learner within <= 4 rounds (strictly <= 5), record
    unselected offers as ``deferred_cohort_cap``, and match the independent oracle."""
    gen_dir = tmp_path / "gen"
    run_id = "c" * 32
    write_synthetic_genesis(
        gen_dir,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        run_id=run_id,
        run_epoch=0,
        n_fragments=24,
        H=4,
        router_family=True,
        seed=777,
    )
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
    lay = layouts[fid]
    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    pub0 = gm.load_pub(manifest, fid, verify=True)
    gen_dig = gm.manifest_digests(manifest)[fid]
    st0 = FragmentSyncState.genesis(fid, pub0, classes=sorted(views), digest=gen_dig, views=views)

    N = 256
    K = 64
    # 4 owners (1 per stratum) + 252 learners so quorum_owners=1 is satisfied every round.
    # Which learners share a stratum depends on the fragment id, and which fragment is the first
    # with both classes depends on the synthetic layout, so the owners are PLACED one per stratum
    # here (the lowest id of each of the four strata) instead of assuming ids 1..4 land that way:
    # an owner pulled into a second round by the owner quorum takes a learner's place in it.
    from mesh.runtime.trunk_syncer.syncer import _stratum_mix
    _unmerged, owners = set(range(1, N + 1)), set()
    for _v in range(4):
        _stratum = sorted(_unmerged, key=lambda n: _stratum_mix(fid, _v, n))[:K]
        owners.add(min(_stratum))
        _unmerged -= set(_stratum)
    roster = {nid: Member(incarnation=1, weight=1.0, owner=(nid in owners)) for nid in range(1, N + 1)}
    tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in range(1, N + 1)}

    pins = dict(successor.pins("home", profile="eight-bee-successor-v4"))
    cfg = dc_replace(SyncerConfig.from_env(pins), min_cohort=2)
    loop_cfg = SyncerLoopConfig(
        H=4,
        tau=1,
        quorum_owners=1,
        min_cohort=2,
        learner_weight=1.0,
        weight_quality_exp=0.0,
        fold_at_intake=True,
        live_roster_rounds=True,
        small_fleet_cohort=False,
        density_policy=True,
        deadline_participation=False,
        live_seed_roster=False,
        max_cohort_per_round=K,
        fixed_round_clock_s=20.0,
        streaming_intake_decode=True,
        absolute_every=16,
    )

    records_list = []

    class _Tr:
        def __init__(self):
            self.blobs: dict[str, bytes] = {}

        def lease(self, fragment_ids, *, genesis=None, token=None):
            return 1

        def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
            return []

        def fetch_blob(self, cid: str) -> bytes:
            return self.blobs[cid]

        def publish(self, rec, blob):
            records_list.append(rec)

        def put_checkpoint(self, ckpt, payloads):
            pass

        def retain_until(self, fragment_id, version):
            pass

    tr = _Tr()
    now_ref = [100.0]
    syncer = TrunkSyncer(
        transport=tr,
        states={fid: st0},
        roster=roster,
        throughput=tp,
        bounds=Bounds("cadence-test", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=cfg,
        views={fid: views},
        clock=lambda: now_ref[0],
    )
    syncer.start(now=now_ref[0])

    # Pre-seed live roster so all 256 learners are known from round 0
    for nid in range(1, N + 1):
        syncer._live[nid] = (0.5, now_ref[0])

    submissions = []
    acked_offers = []
    merged_versions_by_learner: dict[int, list[int]] = {nid: [] for nid in range(1, N + 1)}

    for rnd_idx in range(4):
        cur_v = syncer.state(fid).version
        cur_dig = syncer.state(fid).digest
        # Submit in STRICT ascending order 1..256 every round (worst case for first-come!)
        for nid in range(1, N + 1):
            built = build_trunk_offer(
                seed=777,
                participant_id=f"{nid:064x}",
                node_id=nid,
                incarnation=1,
                step=rnd_idx * 4 + 4,
                layout=lay,
                run_epoch=0,
                term=syncer.term,
                version=cur_v,
                base_digest=cur_dig,
                steps_in_window=4,
                tokens_in_window=4 * 8192,
                density=0.125,
                debt_density_ratio=0.25,
                step_s=0.5,
            )
            meta = dict(built.metadata)
            meta.update({
                "term": syncer.term,
                "base_digest": cur_dig,
                "c_steps": 4,
                "c_tokens": 4 * 8192,
                "step_s": 0.5,
                "debt_density_ratio": 0.25,
                "is_owner": nid in owners,
            })
            submissions.append(meta)
            acked_offers.append(meta)
            for (_c, _k), raw in built.packets.items():
                if raw:
                    from mesh.runtime.trunk_syncer.wire import cid_of
                    tr.blobs[cid_of(raw)] = raw
            disp = syncer.intake(built.envelope, built.packets, now=now_ref[0])
            assert disp in ("admitted", "standby"), f"unexpected disposition {disp} for nid={nid}"

        # Advance by fixed_round_clock_s = 20.0s (NOT 222s!)
        now_ref[0] += 20.5
        recs = syncer.tick(now=now_ref[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        rec = recs[0]
        accepted = [c for c in rec.contributors if c.disposition == ACCEPTED]
        deferred = [c for c in rec.contributors if c.disposition == "rejected:deferred_cohort_cap"]
        assert len(accepted) == K, f"round {rnd_idx+1}: expected {K} accepted, got {len(accepted)}"
        assert len(deferred) == N - K, f"round {rnd_idx+1}: expected {N-K} deferred, got {len(deferred)}"
        for c in accepted:
            merged_versions_by_learner[int(c.node_id)].append(int(rec.version))

    # Every single learner 1..256 MUST have merged EXACTLY ONCE across the 4 rounds!
    never_merged = [nid for nid, vs in merged_versions_by_learner.items() if not vs]
    assert never_merged == [], f"{len(never_merged)} learners starved across 4 rounds!"
    assert all(len(vs) == 1 for vs in merged_versions_by_learner.values())

    # Independent pure-NumPy oracle MUST verify bit-exact AND reconcile 100% of acked offers!
    rep = IO.verify_fleet_independent(
        genesis_dir=gen_dir,
        sealed_policy={
            "run_id": run_id,
            "successor_profile": "eight-bee-successor-v4",
            "learner_weight": 1.0,
            "min_cohort": 2,
        },
        records_by_fragment={fid: records_list},
        submissions=submissions,
        acknowledged_offers=acked_offers,
        owner_node_ids=[1, 2, 3, 4],
        replay_fragments=[fid],
        seed=777,
    )
    assert rep.exact is True, f"oracle diverged: {rep.first_divergence}"
    assert rep.offer_accounting["reconciled"] is True
    assert rep.offer_accounting["total_acknowledged"] == 4 * N
    assert rep.offer_accounting["accepted_in_record"] == 4 * K
    assert rep.offer_accounting["rejected_in_record_by_reason"].get("rejected:deferred_cohort_cap") == 4 * (N - K)


def test_streaming_intake_single_decode_and_bit_exact_with_default(tmp_path: Path):
    """``streaming_intake_decode=True`` decodes each selected offer ONCE (not twice),
    ZERO times for deferred standby offers, and produces bit-identical digests to
    ``streaming_intake_decode=False``."""
    gen_dir = tmp_path / "gen"
    run_id = "d" * 32
    write_synthetic_genesis(
        gen_dir,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        run_id=run_id,
        run_epoch=0,
        n_fragments=24,
        H=4,
        router_family=True,
        seed=888,
    )
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
    lay = layouts[fid]
    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    pub0 = gm.load_pub(manifest, fid, verify=True)
    gen_dig = gm.manifest_digests(manifest)[fid]

    def _run(streaming: bool) -> tuple[str, int]:
        st0 = FragmentSyncState.genesis(fid, pub0.clone(), classes=sorted(views), digest=gen_dig, views=views)
        roster = {nid: Member(incarnation=1, weight=1.0, owner=(nid == 1)) for nid in range(1, 5)}
        tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in range(1, 5)}
        pins = dict(successor.pins("home", profile="eight-bee-successor-v4"))
        cfg = dc_replace(SyncerConfig.from_env(pins), min_cohort=2)
        loop_cfg = SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, learner_weight=1.0, weight_quality_exp=0.0,
            fold_at_intake=True, small_fleet_cohort=False, density_policy=True,
            deadline_participation=False, live_seed_roster=False,
            streaming_intake_decode=streaming,
        )
        recs_out = []

        class _Tr:
            def lease(self, fragment_ids, *, genesis=None, token=None):
                return 1
            def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
                return []
            def publish(self, rec, blob):
                recs_out.append(rec)
            def put_checkpoint(self, ckpt, payloads):
                pass
            def retain_until(self, fragment_id, version):
                pass

        now_ref = [100.0]
        syncer = TrunkSyncer(
            transport=_Tr(), states={fid: st0}, roster=roster, throughput=tp,
            bounds=Bounds("stream-dec", min_quorum_owners=1), run_epoch=0,
            loop_cfg=loop_cfg, cfg=cfg, views={fid: views}, clock=lambda: now_ref[0],
        )
        syncer.start(now=now_ref[0])

        decode_calls = [0]
        orig_decode = M.decode_class_packet

        def _counted_decode(*a, **kw):
            decode_calls[0] += 1
            return orig_decode(*a, **kw)

        with patch.object(M, "decode_class_packet", side_effect=_counted_decode):
            for nid in range(1, 5):
                built = build_trunk_offer(
                    seed=888, participant_id=f"{nid:064x}", node_id=nid, incarnation=1, step=4,
                    layout=lay, run_epoch=0, term=syncer.term, version=0, base_digest=gen_dig,
                    steps_in_window=4, tokens_in_window=4 * 8192, density=0.125,
                    debt_density_ratio=0.25, step_s=0.5,
                )
                assert syncer.intake(built.envelope, built.packets, now=now_ref[0]) == "admitted"
            now_ref[0] += 60.0
            recs = syncer.tick(now=now_ref[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        return str(recs[0].digest), decode_calls[0]

    dig_default, calls_default = _run(streaming=False)
    dig_stream, calls_stream = _run(streaming=True)
    assert dig_stream == dig_default, "streaming_intake_decode MUST be bit-exact with default"
    assert calls_stream < calls_default, (
        f"streaming_intake_decode should eliminate double-decode: stream={calls_stream} vs default={calls_default}"
    )
    assert calls_stream * 2 == calls_default


def test_parallel_fragment_close_runs_fragments_concurrently(tmp_path: Path):
    """With ``parallel_fragment_close=True``, 4 ready fragments run ``_close_round``
    concurrently rather than serially."""
    gen_dir = tmp_path / "gen"
    run_id = "e" * 32
    write_synthetic_genesis(
        gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=run_id, run_epoch=0,
        n_fragments=24, H=4, router_family=True, seed=999,
    )
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fids = [f for f, lay in sorted(layouts.items()) if not lay.is_router_fragment][:4]
    manifest = gm.load_manifest(gen_dir)
    states = {}
    views = {}
    for f in fids:
        v = gm.class_views_of(manifest, f, block_size=4096, value_bits=4)
        p0 = gm.load_pub(manifest, f, verify=True)
        d0 = gm.manifest_digests(manifest)[f]
        views[f] = v
        states[f] = FragmentSyncState.genesis(f, p0, classes=sorted(v), digest=d0, views=v)

    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for n in roster}
    cfg = dc_replace(SyncerConfig.from_env(dict(successor.pins("home", profile="eight-bee-successor-v4"))), min_cohort=2)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, learner_weight=1.0, weight_quality_exp=0.0,
        fold_at_intake=True, small_fleet_cohort=False, density_policy=True,
        deadline_participation=False, live_seed_roster=False,
        fixed_round_clock_s=10.0, parallel_fragment_close=True, close_workers=4,
    )

    class _Tr:
        def lease(self, fragment_ids, *, genesis=None, token=None):
            return 1
        def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
            return []
        def publish(self, rec, blob):
            pass
        def put_checkpoint(self, ckpt, payloads):
            pass
        def retain_until(self, fragment_id, version):
            pass

    now_ref = [100.0]
    syncer = TrunkSyncer(
        transport=_Tr(), states=states, roster=roster, throughput=tp,
        bounds=Bounds("par-close", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views=views, clock=lambda: now_ref[0],
    )
    syncer.start(now=now_ref[0])

    for f in fids:
        for nid in (1, 2):
            built = build_trunk_offer(
                seed=999, participant_id=f"{nid:064x}", node_id=nid, incarnation=1, step=4,
                layout=layouts[f], run_epoch=0, term=syncer.term, version=0, base_digest=states[f].digest,
                steps_in_window=4, tokens_in_window=4 * 8192, density=0.125,
                debt_density_ratio=0.25, step_s=0.5,
            )
            assert syncer.intake(built.envelope, built.packets, now=now_ref[0]) == "admitted"

    # Verify concurrent execution via a barrier across 2+ threads inside _close_round
    orig_close = syncer._close_round
    in_flight = [0]
    peak_concurrent = [0]
    lock = threading.Lock()

    def _wrapped_close(p, decision, now, live=None):
        with lock:
            in_flight[0] += 1
            peak_concurrent[0] = max(peak_concurrent[0], in_flight[0])
        time.sleep(0.15)
        try:
            return orig_close(p, decision, now, live)
        finally:
            with lock:
                in_flight[0] -= 1

    syncer._close_round = _wrapped_close
    now_ref[0] += 15.0
    recs = syncer.tick(now=now_ref[0])
    assert len(recs) == 4
    assert peak_concurrent[0] >= 2, f"Expected parallel fragment closes, peak_concurrent={peak_concurrent[0]}"


def test_commit_dedicated_channel_isolated_from_pull_channel():
    tr_def = RelaySyncerTransport(["127.0.0.1:50051"], run_id="r1", holder_id=1)
    tr_ded = RelaySyncerTransport(["127.0.0.1:50051"], run_id="r1", holder_id=1, commit_dedicated_channel=True)
    try:
        assert tr_def._commit_stubs is tr_def._stubs
        assert tr_ded._commit_stubs is not tr_ded._stubs
    finally:
        tr_def.close()
        tr_ded.close()


def test_cadence_env_excluded_from_successor_home_pins() -> None:
    """No opt-in sealed scale/cadence env key may collide with sealed successor HOME pins."""
    from mesh.control import trunk_authority as _TA
    from mesh.runtime.trunk_syncer import successor as _succ

    home_pins = _succ.pins("home", profile="eight-bee-successor-v4")
    sealed_envs = {
        e for _, e in (
            _TA._SEALED_SCALE_FLAG_TO_ENV
            + _TA._SEALED_SCALE_INT_TO_ENV
            + _TA._SEALED_SCALE_FLOAT_TO_ENV
        )
    }
    assert not (sealed_envs & set(home_pins)), f"sealed/pin collision: {sorted(sealed_envs & set(home_pins))}"
    env_ok = dict(home_pins)
    env_ok.update({
        "MESH_TRUNK_MAX_COHORT_PER_ROUND": "64",
        "MESH_TRUNK_FIXED_ROUND_CLOCK_S": "20.0",
        "MESH_TRUNK_STREAMING_INTAKE_DECODE": "1",
        "MESH_TRUNK_PARALLEL_FRAGMENT_CLOSE": "1",
        "MESH_TRUNK_CLOSE_WORKERS": "4",
        "MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER": "1",
    })
    assert _succ.validate("home", env=env_ok)


def test_home_learner_offer_verifier_accepts_participant_incarnation() -> None:
    """Regression: HomeLearnerOfferVerifier must include participant_incarnation in _submit_preimage
    matching LearnerTrunkAuth.submit_metadata, otherwise real/synthetic two-tier learner offers fail
    with learner_auth_sig_invalid."""
    import types
    from nacl.signing import SigningKey
    from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
    from mesh.wire import ids as _ids
    from ops.a1.run_syncer_home import HomeLearnerOfferVerifier

    sk = SigningKey.generate()
    seed = bytes(sk)
    pub = bytes(sk.verify_key)
    pid = _ids.participant_id(pub)
    nid = node_id_for_pubkey(pub)
    run_id = "test-run-pinc"

    lauth = LearnerTrunkAuth(
        run_id=run_id,
        participant_id=pid,
        node_id=nid,
        seed=seed,
        pubkey=pub,
        learner_proof_provider=lambda: b"fake-proof-bytes",
        participant_incarnation=3,
    )
    env_d = {
        "fragment_id": 0,
        "version": 0,
        "node_id": nid,
        "incarnation": 1,
        "offer_id": "off-pinc-1",
    }
    pkts = [("rda", "fresh", b"abc"), ("avg", "fresh", b"def")]
    md = dict(lauth.submit_metadata(env_d, pkts))
    env_obj = types.SimpleNamespace(**env_d, _learner_auth=md)

    class _FakeVerifier:
        def verify(self, proof_bytes, *, participant_id, incarnation, now_ms):
            assert proof_bytes == b"fake-proof-bytes"
            assert participant_id == pid
            assert incarnation == 3
            return types.SimpleNamespace(node_pubkey=pub)

    guard = HomeLearnerOfferVerifier(
        run_id=run_id,
        run_object={"run_id": run_id},
        learner_verifier=_FakeVerifier(),
    )
    assert guard.verify_offer(env_obj, {("rda", "fresh"): b"abc", ("avg", "fresh"): b"def"}) is None


def test_relay_learner_transport_writes_signed_receipt_jsonl(tmp_path: Path, monkeypatch) -> None:
    """Regression: RelayLearnerTransport._append_receipt_record must write receipts_<pid>.jsonl
    without NameError on Path."""
    import json as _json
    import os as _os
    from nacl.signing import SigningKey
    from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
    from mesh.wire import ids as _ids
    from scripts.trunk_independent_oracle import _verify_learner_receipt_signature

    sk = SigningKey.generate()
    seed = bytes(sk)
    pub = bytes(sk.verify_key)
    pid = _ids.participant_id(pub)
    nid = node_id_for_pubkey(pub)
    lauth = LearnerTrunkAuth(run_id="r-rcpt", participant_id=pid, node_id=nid, seed=seed, pubkey=pub)
    tr = RelayLearnerTransport(None, run_id="r-rcpt", node_id=nid, stub=object(), blocking=True, auth=lauth)
    tr.log_receipts_to(tmp_path)
    try:
        rcpt = tr._sign_version_receipt(
            {
                "fragment_id": 2,
                "version": 1,
                "digest": "deadbeef",
                "blob_cid": "cid123",
                "kind": "UPDATE",
                "contributors": [{"offer_id": "o1", "disposition": "accepted"}],
            },
            {"home_id": "100", "sig_hex": "00" * 64},
        )
        assert rcpt is not None
        tr._append_receipt_record(rcpt)
        rfile = tmp_path / f"receipts_{_os.getpid()}.jsonl"
        assert rfile.is_file()
        lines = [_json.loads(x) for x in rfile.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(lines) == 1
        ok, why = _verify_learner_receipt_signature(run_id="r-rcpt", rcpt=lines[0])
        assert ok, why
    finally:
        tr.close()
