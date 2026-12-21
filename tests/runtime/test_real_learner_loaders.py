"""The spot validator's loaders against REAL relays and the REAL learner client.

What runs (the scaffold of tests/runtime/test_real_learner_resends_an_unacknowledged_owner_offer.py):
three real relay processes with signed trunk auth; the real learner client twice in this process
(`attach_legacy_trunk_adapter`: `TrunkLearner` + `RelayLearnerTransport`) on the toy native model of the trunk
tests, stepped by the test; the real `TrunkSyncer` over the real home transport, ticked by the test.

What is checked:
  * with `update_guards.spot_state_commitment` sealed the real learner signs a state commitment into every
    offer, made at the window start by the trunk binding's hook;
  * the follower of the published trunk state (`spot_sources.PubFollower`), reading the relays with the
    learner-facing reads and no identity, builds every published version and its digests equal the records';
  * the offers a home merged from are read back from the relays' RETAINED packets by content id with the
    home's own read (`fetch_blob`), and each is the named content.

NOT here: the toy model's "training" is the trunk tests' (parameters moved by the test), so nothing in this
file is a replay of arithmetic; that is tests/guards/test_native_replay.py.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from mesh.control import trunk_authority as ta
from mesh.control import update_guards as UG
from mesh.guards import spot_sources as SRC
from mesh.node_supervisor.node_key import create_node_key
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth, node_id_for_pubkey, write_ed25519_keypair
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.legacy_trunk_binding import attach_legacy_trunk_adapter
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import cid_of
from mesh.wire import ids
from tests.runtime.test_real_learner_resends_an_unacknowledged_owner_offer import _kill, _wait_port
from tests.runtime.test_legacy_trunk_s12 import _build_real_spark_attachment, _free_port, _ToyNativeFine3

REPO = Path(__file__).resolve().parents[2]
N_FRAGMENTS = 4
RUN_ID = "spot-real-loaders"


def test_real_learner_commits_its_state_and_the_validators_loaders_read_real_relays(tmp_path: Path, monkeypatch) -> None:
    ports = [_free_port() for _ in range(3)]
    eps = [f"127.0.0.1:{p}" for p in ports]
    vols, node_keys = [], []
    for name in ("owner", "other"):
        vol = tmp_path / f"learner_{name}"
        vol.mkdir()
        vols.append(vol)
        node_keys.append(create_node_key(vol))
    pids = [ids.participant_id(k.public_key) for k in node_keys]
    nids = [node_id_for_pubkey(k.public_key) for k in node_keys]
    home_key_path = tmp_path / "home0.key"
    home_seed, home_pub = write_ed25519_keypair(home_key_path)
    holder_id = 100
    auth_file = tmp_path / "trunk_auth.json"
    auth_file.write_text(json.dumps({
        "require_auth": True,
        "admitted_nodes": {str(n): {"participant_id": p, "pubkey_hex": k.public_key.hex()} for n, p, k in zip(nids, pids, node_keys)},
        "home_pubkeys": {str(holder_id): home_pub.hex()},
    }), encoding="utf-8")
    home_map = ",".join(f"{p}={eps[0]}" for p in range(24))
    monkeypatch.setenv("MESH_TRUNK_AUTH_FILE", str(auth_file))
    monkeypatch.setenv("MESH_TRUNK_AUTH_REQUIRED", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", home_map)
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    monkeypatch.delenv("MESH_CHECKPOINT_WALL_CLOCK", raising=False)
    monkeypatch.delenv("MESH_TRUNK_QUORUM_HOLD_S", raising=False)
    policy = ta.lambda_profile_policy(
        run_id=RUN_ID, relays=eps, home_map=home_map, home_pubkeys={str(holder_id): home_pub.hex()},
        router_family=True, expert_lane=False, small_fleet_cohort=True, install_mode="safe_point_journaled",
        auth_mode="fleet_ed25519",
    )
    policy["n_fragments"] = N_FRAGMENTS
    policy["poll_interval_ms"] = 100
    sealed = UG.default_policy(require_bound_scalars=True, spot_state_commitment=True)       # the one sealed key under test
    ro = {"run_id": RUN_ID, "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": policy,
          "update_guards": sealed}
    ta.validate(ro)

    relay_env = {k: v for k, v in os.environ.items() if not k.startswith("MESH_TRUNK_")}
    relay_env.update(successor.pins("home", profile=successor.PROFILE))
    relay_env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", MESH_TRUNK_AUTH_FILE=str(auth_file),
                     MESH_TRUNK_AUTH_REQUIRED="1", MESH_TRUNK_HOME_MAP=home_map, MESH_DYN_LISTEN_HOST="127.0.0.1",
                     MESH_TRUNK_RUN_ID=RUN_ID, MESH_TRUNK_ROUTER_FAMILY="1", MESH_TRUNK_SMALL_FLEET_COHORT="1",
                     MESH_TRUNK_RELAYS=",".join(eps))
    relay_env.pop("MESH_CHECKPOINT_WALL_CLOCK", None)
    relays: list = []
    adapters: list = []
    syncer = None
    home_transport = None
    try:
        for i in range(3):
            log = tmp_path / f"relay{i}.log"
            cmd = [sys.executable, "-u", "-m", "mesh.runtime.backbone.run_backbone", "--region", f"r{i}", "--port", str(ports[i]), "--self", eps[i]]
            for j, ep in enumerate(eps):
                if j != i:
                    cmd += ["--peer", f"{ep}=r{j}"]
            relays.append(subprocess.Popen(cmd, cwd=str(REPO), env=dict(relay_env, MESH_BACKBONE_STORE=str(tmp_path / f"relay{i}.sqlite")),
                                           stdout=log.open("ab"), stderr=subprocess.STDOUT))
            _wait_port(ports[i], relays[i], log)
        for k, v in successor.pins("home", profile=successor.PROFILE).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("MESH_TRUNK_RUN_ID", RUN_ID)
        monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
        monkeypatch.setenv("MESH_TRUNK_SMALL_FLEET_COHORT", "1")
        monkeypatch.setenv("MESH_TRUNK_HOME_KEY_FILE", str(home_key_path))
        for name, value in ta.sealed_scale_env(ro).items():
            monkeypatch.setenv(name, value)

        torch.manual_seed(42)
        model_a = _ToyNativeFine3(d=128, vocab=2048)
        model_b = copy.deepcopy(model_a)
        for i, model in enumerate((model_a, model_b)):
            attach, _opt, _bindings = _build_real_spark_attachment(model)
            adapters.append(attach_legacy_trunk_adapter(
                attach, backend="cuda", run_object=ro, participant_id=pids[i], incarnation=1, start=False, is_owner=(i == 0),
                install_journal_path=tmp_path / f"journal_{i}.jsonl", node_key_path=vols[i] / "node.key"))
        owner, other = adapters
        # the hook attached a committer to the REAL learner, and it committed every fragment at the start
        committer = owner.learner.state_committer
        assert owner.learner.state_commitment_fn == committer.root_for and committer.stats["commits"] == len(owner.learner._slots)
        roots_at_start = {int(s.layout.fragment_id): committer.root_for(int(s.layout.fragment_id)) for s in owner.learner._slots}
        assert all(len(r) == 64 for r in roots_at_start.values())

        genesis_dir = tmp_path / "genesis"
        owner.export_genesis(genesis_dir)
        from ops.a1 import genesis_manifest as gm
        manifest = gm.load_manifest(str(genesis_dir))
        digests = gm.manifest_digests(manifest)
        views = {p: gm.class_views_of(manifest, p) for p in range(N_FRAGMENTS)}
        loop_cfg = SyncerLoopConfig.from_env()
        roster, throughput, _re = gm.roster_from_doc({"roster_epoch": 0, "members": {
            str(nids[0]): {"owner": True, "max_tokens_per_step": 4096, "incarnation": 1},
            str(nids[1]): {"owner": False, "max_tokens_per_step": 4096, "incarnation": 1}}})
        home_transport = RelaySyncerTransport([eps[0]], run_id=RUN_ID, holder_id=holder_id,
                                              auth=HomeTrunkAuth(run_id=RUN_ID, holder_id=holder_id, seed=home_seed, pubkey=home_pub))
        home_transport.register_genesis(digests)
        states = {p: FragmentSyncState.genesis(p, gm.load_pub(manifest, p, verify=True), classes=gm.layout_of(manifest, p).classes,
                                               digest=digests[p], views=views[p]) for p in range(N_FRAGMENTS)}
        syncer = TrunkSyncer(transport=home_transport, states=states, roster=roster, throughput=throughput,
                             bounds=gm.load_bounds(None), run_epoch=0, cfg=SyncerConfig.from_env(), loop_cfg=loop_cfg, views=views)
        syncer.start()
        clock = {"offset": 0.0}

        def tick() -> None:
            syncer.tick(now=time.monotonic() + clock["offset"])

        def train(ad, step: int, scale: float) -> None:
            with torch.no_grad():
                for _n, p in ad.params.items():
                    p.add_(scale * step)
            ad.after_optimizer_step(step, 4096, step_s=0.1)

        for ad in adapters:
            ad.start()
        # the offers of both learners' first windows, read from the relay as the home reads them
        seen: dict[str, tuple] = {}
        step = 0
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline and min(int(syncer.state(p).version) for p in range(N_FRAGMENTS)) < 2:
            step += 1
            train(owner, step, 0.002)
            train(other, step, 0.001)
            for _seq, env, packets in home_transport.pull_envelopes(list(range(N_FRAGMENTS)), 0):
                if packets:
                    seen.setdefault(str(env.offer_id), (env, packets))
            tick()
            if step % 30 == 0:
                clock["offset"] += 400.0            # the home's clock passes the hard close of the open rounds
            time.sleep(0.02)
        versions = {p: int(syncer.state(p).version) for p in range(N_FRAGMENTS)}
        assert min(versions.values()) >= 2, (versions, dict(syncer.metrics))

        # ---- the state commitment in the real learner's signed offers --------------------------------
        mine = [env for env, _p in seen.values() if int(env.node_id) == nids[0] and int(env.fragment_id) < N_FRAGMENTS and env.lanes
                and env.lanes[0].cls != "router_avg"]
        assert mine, [str(e.offer_id) for e, _p in seen.values()]
        assert all(len(str(env.state_root)) == 64 for env in mine), [(env.fragment_id, env.version, env.state_root) for env in mine]
        first = [env for env in mine if int(env.version) == 0]
        assert first and all(str(env.state_root) == roots_at_start[int(env.fragment_id)] for env in first)   # made at the window START
        later = [env for env in mine if int(env.version) >= 1]
        assert all(str(env.state_root) != roots_at_start[int(env.fragment_id)] for env in later)             # a new one after each install
        assert committer.stats["commits"] > len(owner.learner._slots)

        # ---- L1: the follower, with the learner's own layouts, against the relays ----------------------
        layouts = {int(s.layout.fragment_id): s.layout for s in owner.learner._slots if int(s.layout.fragment_id) < N_FRAGMENTS}
        follower = SRC.PubFollower(layouts, SRC.relay_reader(eps, RUN_ID), cache_dir=tmp_path / "pub_cache",
                                   decode_absolute=SRC.learner_absolute_decoder(), keep_versions=8)
        follower.poll_once()
        st = follower.status()
        assert st["digest_mismatches"] == 0 and st["broken"] == {} and st["following"] == N_FRAGMENTS, st
        reader = other.learner.transport
        for p in range(N_FRAGMENTS):
            records = {int(r.version): r for r, _b in reader.poll_records(p, 0, include_blobs=False)}
            assert follower.head[p] == max(records) == versions[p] or follower.head[p] >= versions[p]
            for v in range(follower.first[p], follower.head[p] + 1):
                if v in records:
                    assert str(layouts[p].digest(follower.pub(p, v))) == str(records[v].digest), (p, v)
            assert (p, follower.head[p]) in follower.frontier
        assert st["digests_verified"] >= N_FRAGMENTS

        # ---- L4: the merged offers' bytes from the relays' retained packets ----------------------------
        fetched = 0
        for env, packets in seen.values():
            for ln in env.lanes:
                blob = home_transport.fetch_blob(str(ln.fresh_cid))
                assert cid_of(blob) == str(ln.fresh_cid) and blob == packets[(ln.cls, "fresh")]
                fetched += 1
        assert fetched >= len(mine)
        print("REAL_LOADERS", {"versions": versions, "follower": {k: st[k] for k in ("absolutes", "records_applied", "digests_verified", "noops")},
                               "offers_with_a_commitment": len(mine), "retained_packets_read_back": fetched, "commits": committer.stats})
    finally:
        for ad in adapters:
            try:
                ad.stop()
            except Exception:  # noqa: BLE001
                pass
        if syncer is not None:
            try:
                syncer.stop()
            except Exception:  # noqa: BLE001
                pass
        for proc in relays:
            _kill(proc)
