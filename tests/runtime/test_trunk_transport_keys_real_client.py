"""The sealed trunk transport keys with the REAL learner client on the CPU backend, against real relays.

Three real relays over gRPC with Ed25519 trunk auth, a real trunk home (``TrunkSyncer`` over the relay
transport), and two real learners: ``attach_legacy_trunk_adapter`` on a real ``SparkAttachment`` on CPU
(the client every native learner runs: ``TrunkLearner`` + ``RelayLearnerTransport``, configured from the
sealed policy by ``legacy_trunk_binding``). The harness is the one of ``test_legacy_trunk_s12.py``.

Run once without the keys and once with ``exact_publication``, ``publication_zstd_level`` and
``offer_coding`` sealed:

* with the keys the home publishes containers, the learners install them to the home's digests, their
  offers are uploaded in the compact coding and the relay expands them before it checks the signature
  and the content ids; nothing is refused;
* the learners and the home end with the SAME digests in both runs when the same versions were
  committed: the keys change bytes on the wire and nothing else.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from mesh.control import trunk_authority as ta
from mesh.node_supervisor.node_key import create_node_key
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth, node_id_for_pubkey, write_ed25519_keypair
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.legacy_trunk_binding import attach_legacy_trunk_adapter
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer import zblob as ZB
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.wire import ids
from tests.runtime.test_legacy_trunk_s12 import _build_real_spark_attachment, _free_port, _ToyNativeFine3

REPO = Path(__file__).resolve().parents[2]


def _wait_file(path: Path, proc, what: str, timeout_s: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                pass
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited with {proc.returncode}")
        time.sleep(0.1)
    raise RuntimeError(f"{what} did not come up")


def _run(tmp_path: Path, monkeypatch, keys: dict, swarm: dict | None = None, dist_tier: dict | None = None) -> dict:
    run_id = "trunk-keys-real-client"
    procs: list = []
    ports = [_free_port() for _ in range(3)]
    eps = [f"127.0.0.1:{p}" for p in ports]
    vols, node_keys = [], []
    for name in ("a", "b"):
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

    policy = ta.lambda_profile_policy(
        run_id=run_id, relays=eps, home_map=home_map, home_pubkeys={str(holder_id): home_pub.hex()},
        router_family=True, expert_lane=False, small_fleet_cohort=True, install_mode="safe_point_journaled",
        auth_mode="fleet_ed25519",
    )
    policy["n_fragments"] = 4
    policy["poll_interval_ms"] = 10
    policy.update(keys)
    seed_key_file = tmp_path / "swarm_seed.key"
    if swarm is not None:
        # the seed makes its own key; the driver of this test reads the public key only and seals it
        made = subprocess.run([sys.executable, "-m", "mesh.runtime.trunk_syncer.swarm_seed", "init-key", "--key-file", str(seed_key_file)],
                              cwd=str(REPO), capture_output=True, text=True, timeout=120, check=True)
        policy["trunk_swarm"] = dict(swarm, v=1, seed_keys=[made.stdout.strip().splitlines()[-1]])
    dist_key_file = tmp_path / "dist.key"
    if dist_tier is not None:
        # sealed dist_mirrors (DIST_TIER.md): the operator's distribution key; the public half is sealed
        made = subprocess.run([sys.executable, "-m", "mesh.runtime.trunk_syncer.dist", "init-key", "--key-file", str(dist_key_file)],
                              cwd=str(REPO), capture_output=True, text=True, timeout=120, check=True)
        policy["dist_mirrors"] = dict(dist_tier["limits"], v=1, keys=[made.stdout.strip().splitlines()[-1]])
    ro = {"run_id": run_id, "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": policy}
    ta.validate(ro)
    mirror_urls: list[str] = []
    mirror_procs: list = []
    if dist_tier is not None:
        # the mirrors and the director are processes of their own, started before this process opens its gRPC
        # servers; a mirror with a fault is the separate hostile implementation of the synthetic backend
        dist_sealed = tmp_path / "sealed_dist_mirrors.json"
        dist_sealed.write_text(json.dumps(policy["dist_mirrors"], sort_keys=True), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
        for i, fault in enumerate(dist_tier["faults"]):
            port_file = tmp_path / f"mirror_{i}.port.json"
            module = "mesh.participant.backends.synthetic.dist_faults" if fault else "mesh.runtime.trunk_syncer.dist"
            proc = subprocess.Popen(
                [sys.executable, "-m", module, "mirror", "--directory", str(tmp_path / f"mirror_{i}"), "--run-id", run_id,
                 "--sealed-json", str(dist_sealed), "--port-file", str(port_file), "--status-out", str(tmp_path / f"mirror_{i}.status.json")]
                + (["--fault", fault] if fault else []),
                cwd=str(REPO), env=env, stdout=open(tmp_path / f"mirror_{i}.log", "wb"), stderr=subprocess.STDOUT)
            procs.append(proc)
            mirror_procs.append(proc)
            mirror_urls.append(f"http://127.0.0.1:{_wait_file(port_file, proc, f'mirror {i}')['port']}")
        (tmp_path / "mirrors.txt").write_text("\n".join(mirror_urls) + "\n", encoding="utf-8")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "mesh.runtime.trunk_syncer.dist", "director", "--key-file", str(dist_key_file), "--run-id", run_id,
             "--sealed-json", str(dist_sealed), "--mirrors-file", str(tmp_path / "mirrors.txt"), "--every", "1",
             "--status-out", str(tmp_path / "director.status.json")],
            cwd=str(REPO), env=env, stdout=open(tmp_path / "director.log", "wb"), stderr=subprocess.STDOUT))
        _wait_file(tmp_path / "director.status.json", procs[-1], "the director")

    control_files: list = [None, None]
    seed_status = tmp_path / "seed.status.json"
    if swarm is not None:
        # a seed process beside relay 0 (it admits the learner keys the relays admit: the same file), and
        # one swarm peer PROCESS per learner; the training side below never listens
        sealed_path = tmp_path / "sealed_trunk_swarm.json"
        sealed_path.write_text(json.dumps(policy["trunk_swarm"], sort_keys=True), encoding="utf-8")
        # started BEFORE this process opens its gRPC servers (a fork from a process that runs them disturbs them);
        # the seed keeps asking its relay until it answers
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", MESH_TRUNK_RUN_ID=run_id,
                   MESH_TRUNK_ROUTER_FAMILY="1", MESH_TRUNK_RELAYS=",".join(f"r{i}={ep}" for i, ep in enumerate(eps)),
                   **successor.pins("home", profile=successor.PROFILE))
        seed_port = tmp_path / "seed.port.json"
        seed_proc = subprocess.Popen(
            [sys.executable, "-m", "mesh.runtime.trunk_syncer.swarm_seed", "serve",
             # on wire 2 the seed follows every relay and takes a new blob from the first that shows it
             "--relay", (",".join(eps) if swarm.get("wire") == 2 else eps[0]), "--run-id", run_id,
             "--fragments", "4", "--key-file", str(seed_key_file), "--sealed-json", str(sealed_path),
             "--port-file", str(seed_port), "--status-out", str(seed_status), "--poll-s", "0.05",
             "--admitted-nodes-file", str(auth_file)] + (["--fetch-threads", "4"] if swarm.get("wire") == 2 else []),
            cwd=str(REPO), env=env, stdout=open(tmp_path / "seed.log", "wb"), stderr=subprocess.STDOUT)
        procs.append(seed_proc)
        seed_addr = str(_wait_file(seed_port, seed_proc, "the swarm seed")["addr"])
        for i in range(2):
            control_files[i] = tmp_path / f"peer_{i}.control.json"
            peer = subprocess.Popen(
                [sys.executable, "-m", "mesh.runtime.trunk_syncer.swarm_peer", "serve", "--run-id", run_id,
                 "--node-key-file", str(vols[i] / "node.key"), "--sealed-json", str(sealed_path), "--seeds", seed_addr,
                 "--control-file", str(control_files[i]), "--status-out", str(tmp_path / f"peer_{i}.status.json")],
                cwd=str(REPO), env=env, stdout=open(tmp_path / f"peer_{i}.log", "wb"), stderr=subprocess.STDOUT)
            procs.append(peer)
        for i in range(2):
            _wait_file(control_files[i], procs[1 + i], f"swarm peer {i}")
    reg = {f"r{i}": ep for i, ep in enumerate(eps)}
    servers = []
    for i, ep in enumerate(eps):
        srv, svc = serve(BackboneConfig(region=f"r{i}", self_endpoint=ep, peers=tuple(e for e in eps if e != ep), port=ports[i],
                                        region_endpoints=reg, store_path=str(tmp_path / f"relay{i}.sqlite")))
        svc.dyn_run_object = ro                      # the sealed run object a relay follows
        servers.append((srv, svc))
    # the home's and learners' environment, set after the relays are up (as in test_legacy_trunk_s12.py): the sealed
    # profile's pins, and what the launcher derives from the sealed policy for the home
    for k, v in successor.pins("home", profile=successor.PROFILE).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MESH_TRUNK_RUN_ID", run_id)
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    monkeypatch.setenv("MESH_TRUNK_SMALL_FLEET_COHORT", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_KEY_FILE", str(home_key_path))
    # what the launcher does with the sealed policy: the home's switches become its environment
    for name in ("MESH_TRUNK_EXACT_PUBLICATION", "MESH_TRUNK_PUBLICATION_ZSTD_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in ta.sealed_scale_env(ro).items():
        monkeypatch.setenv(name, value)
    try:
        torch.manual_seed(42)
        model_a = _ToyNativeFine3(d=128, vocab=2048)
        model_b = copy.deepcopy(model_a)
        adapters = []
        for i, model in enumerate((model_a, model_b)):
            attach, _opt, _bindings = _build_real_spark_attachment(model)
            adapters.append(attach_legacy_trunk_adapter(
                attach, backend="cuda", run_object=ro, participant_id=pids[i], incarnation=1, start=False,
                install_journal_path=tmp_path / f"journal_{i}.jsonl", checkpoint_path=tmp_path / f"ckpt_{i}.pt",
                node_key_path=vols[i] / "node.key",
                **({"swarm_control_file": control_files[i]} if control_files[i] is not None else {}),
                **({"dist_bootstrap": list(mirror_urls)} if dist_tier is not None else {}),
            ))
        a, b = adapters
        assert a.pub_digests() == b.pub_digests()
        genesis_dir = tmp_path / "genesis"
        a.export_genesis(genesis_dir)
        from ops.a1 import genesis_manifest as gm
        manifest = gm.load_manifest(str(genesis_dir))
        digests = gm.manifest_digests(manifest)
        views = {p: gm.class_views_of(manifest, p) for p in range(4)}
        loop_cfg = SyncerLoopConfig.from_env()
        assert loop_cfg.exact_publication is bool(keys.get("exact_publication", False))
        assert loop_cfg.publication_zstd_level == int(keys.get("publication_zstd_level", 0))
        roster, throughput, _re = gm.roster_from_doc({"roster_epoch": 0, "members": {
            str(n): {"owner": True, "max_tokens_per_step": 4096, "incarnation": 1} for n in nids}})
        home_transport = RelaySyncerTransport([eps[0]], run_id=run_id, holder_id=holder_id,
                                              auth=HomeTrunkAuth(run_id=run_id, holder_id=holder_id, seed=home_seed, pubkey=home_pub))
        home_transport.register_genesis(digests)
        states = {p: FragmentSyncState.genesis(p, gm.load_pub(manifest, p, verify=True), classes=gm.layout_of(manifest, p).classes,
                                               digest=digests[p], views=views[p]) for p in range(4)}
        syncer = TrunkSyncer(transport=home_transport, states=states, roster=roster, throughput=throughput,
                             bounds=gm.load_bounds(None), run_epoch=0, cfg=SyncerConfig.from_env(), loop_cfg=loop_cfg, views=views)
        if dist_tier is not None:
            # what the home process does under the sealed key (ops/a1/run_syncer_home.py): its pusher
            from mesh.runtime.trunk_syncer import dist as _dist
            syncer.dist_pusher = _dist.home_pusher(policy["dist_mirrors"], run_id=run_id, key_file=dist_key_file, bootstrap=mirror_urls)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not (syncer.dist_pusher.follower.current() is not None and all(
                    ad.learner.transport.dist_fetcher.follower.current() is not None for ad in adapters)):
                time.sleep(0.05)
        syncer.start()
        for step in range(1, 27):                         # one full window of the sealed profile on both learners
            for i, ad in enumerate(adapters):
                with torch.no_grad():
                    for _n, p in ad.params.items():
                        p.add_(0.002 * step if i == 0 else 0.001 * step)
                ad.after_optimizer_step(step, 4096, step_s=0.1)
                ad.process_once()
            syncer.tick()
            for ad in adapters:
                ad.process_once()
                ad.swap_ready_installs(step=step)
        for i in range(60):
            syncer.tick(now=time.monotonic() + 200.0 + i * 5.0)
            for ad in adapters:
                ad.process_once()
            time.sleep(0.03)
            for ad in adapters:
                ad.process_once()
                ad.swap_ready_installs(step=26)
            if all(v >= 1 for ad in adapters for v in ad.versions().values()) and a.versions() == b.versions() \
                    and all(int(syncer.state(p).version) == a.versions()[p] for p in range(4)):
                break
        # the home is no longer ticked: the learners take what is published (through their swarm peers this
        # can take a few seconds: the seed reads its relay, the peers wait for the seed's chunk list)
        settle = time.monotonic() + (20.0 if swarm is not None else 0.0)
        while time.monotonic() < settle and not (a.versions() == b.versions() == {p: int(syncer.state(p).version) for p in range(4)}):
            for ad in adapters:
                ad.process_once()
                ad.swap_ready_installs(step=26)
            time.sleep(0.05)
        home = servers[0][1].trunk_home()
        records = []
        for p in range(4):
            rows, _head = home.records_since(run_id, p, 0, include_blobs=True)
            records += [(p, row["record"], row.get("blob")) for row in rows]
        out = {
            "versions": [ad.versions() for ad in adapters],
            "digests": [ad.pub_digests() for ad in adapters],
            "home_versions": {p: int(syncer.state(p).version) for p in range(4)},
            "home_digests": {p: str(syncer.state(p).digest) for p in range(4)},
            "records": records,
            "relay_metrics": dict(servers[0][1]._metrics),
            "transport_metrics": [dict(ad.learner.transport.metrics) for ad in adapters],
            "learner_metrics": [dict(ad.metrics()) for ad in adapters],
            "offer_coding": [str(getattr(ad.learner.transport, "offer_coding", "")) for ad in adapters],
            "canonical": [bool(ad.learner.cfg.offer_canonical) for ad in adapters],
            "swarm_counters": [dict(getattr(ad.learner.transport, "swarm_counters", {})) for ad in adapters],
            "transport_types": [type(ad.learner.transport).__name__ for ad in adapters],
            "dist_counters": [dict(getattr(ad.learner.transport, "dist_counters", {})) for ad in adapters],
            "dist_snapshots": [ad.learner.transport.dist_fetcher.snapshot() if dist_tier is not None else {} for ad in adapters],
            "mirror_urls": list(mirror_urls),
        }
        if dist_tier is not None:
            out["pusher"] = syncer.dist_pusher.snapshot()
            time.sleep(1.2)                          # a mirror writes its status once a second
            out["mirror_status"] = [json.loads((tmp_path / f"mirror_{i}.status.json").read_text(encoding="utf-8"))
                                    for i in range(len(mirror_urls))]
            syncer.dist_pusher.close()
        if swarm is not None:
            time.sleep(1.2)                          # the seed and the peers write their status once a second
            out["seed_status"] = json.loads(seed_status.read_text(encoding="utf-8"))
            out["peer_status"] = [json.loads((tmp_path / f"peer_{i}.status.json").read_text(encoding="utf-8")) for i in range(2)]
        for ad in adapters:
            ad.stop()
        home_transport.close()
        return out
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        for srv, svc in servers:
            srv.stop(grace=0).wait()
            svc.shutdown()


def _check_common(out: dict) -> None:
    a_versions, b_versions = out["versions"]
    assert all(v >= 1 for v in a_versions.values()), (a_versions, out["learner_metrics"][0])
    assert a_versions == b_versions == out["home_versions"]
    # both real learners hold the home's published state, fragment by fragment (the router fragment included)
    assert out["digests"][0] == out["digests"][1] == out["home_digests"]
    assert all(int(m.get("digest_mismatches", 0)) == 0 for m in out["learner_metrics"])


def test_the_real_client_with_and_without_the_sealed_keys(tmp_path: Path, monkeypatch):
    plain_dir, sealed_dir = tmp_path / "plain", tmp_path / "sealed"
    plain_dir.mkdir()
    sealed_dir.mkdir()
    plain = _run(plain_dir, monkeypatch, {})
    _check_common(plain)
    # without the keys: no container, no exact delta, frames as built, nothing expanded
    assert not any(blob and (ZB.is_zblob(blob) or XD.is_exact_delta(blob)) for _p, _r, blob in plain["records"])
    assert plain["offer_coding"] == ["", ""] and plain["canonical"] == [False, False]
    assert plain["relay_metrics"].get("trunk_env_frames_expanded", 0) == 0
    assert all("send_frames_compact" not in m for m in plain["transport_metrics"])

    sealed = _run(sealed_dir, monkeypatch, {"exact_publication": True, "publication_zstd_level": 1, "offer_coding": "compact1"})
    _check_common(sealed)
    # the home published through the keys: every regular fragment's version is an exact delta or a container
    updates = [(p, rec, blob) for p, rec, blob in sealed["records"] if rec["kind"] == "UPDATE" and blob]
    containers = [(p, rec, blob) for p, rec, blob in updates if ZB.is_zblob(blob)]
    assert containers, "no version was published through zstd"
    for _p, rec, blob in containers:
        assert rec["stats"]["pub.z"] == 1.0 and len(blob) < rec["stats"]["pub.z_raw_bytes"]
    assert any(rec["stats"].get("pub.xdelta") == 1.0 for _p, rec, _blob in updates)
    # the learners uploaded in the compact coding and the relay expanded what they sent; nothing was malformed
    assert sealed["offer_coding"] == ["compact1", "compact1"] and sealed["canonical"] == [True, True]
    compact = sum(int(m.get("send_frames_compact", 0)) for m in sealed["transport_metrics"])
    built = sum(float(m.get("send_bytes_as_built", 0)) for m in sealed["transport_metrics"])
    wire = sum(float(m.get("send_bytes_on_wire", 0)) for m in sealed["transport_metrics"])
    assert compact >= 2 and 0 < wire < built
    assert int(sealed["relay_metrics"].get("trunk_env_frames_expanded", 0)) >= compact
    assert int(sealed["relay_metrics"].get("trunk_env_compact_malformed", 0)) == 0
    assert all(int(m.get("send_accepted", 0)) >= 1 for m in sealed["transport_metrics"])
    # the keys change bytes on the wire and nothing else: the same versions end in the same digests
    if sealed["home_versions"] == plain["home_versions"]:
        assert sealed["home_digests"] == plain["home_digests"]
    print("REAL_CLIENT_KEYS " + json.dumps({
        "versions_plain": plain["home_versions"], "versions_sealed": sealed["home_versions"],
        "same_versions": sealed["home_versions"] == plain["home_versions"],
        "same_digests": sealed["home_digests"] == plain["home_digests"],
        "containers": len(containers), "updates": len(updates),
        "published_bytes": sum(len(blob) for _p, _r, blob in updates),
        "published_bytes_plain": sum(len(blob) for _p, rec, blob in plain["records"] if rec["kind"] == "UPDATE" and blob),
        "offer_bytes_as_built": built, "offer_bytes_on_wire": wire, "frames_compact": compact,
        "relay_frames_expanded": int(sealed["relay_metrics"].get("trunk_env_frames_expanded", 0)),
    }, sort_keys=True), flush=True)


@pytest.mark.parametrize("wire", [1, 2])
def test_the_real_client_takes_published_blobs_through_a_swarm_peer_process(tmp_path: Path, monkeypatch, wire):
    """Sealed ``trunk_swarm`` with the real learner client: a seed process beside a relay, one swarm peer
    process per learner (the training side never listens: it asks its own peer process over loopback),
    sealed auth with the learners' own node keys, compressed exact deltas and coded offers at once."""
    keys = {"exact_publication": True, "publication_zstd_level": 1, "offer_coding": "compact1"}
    swarm_limits = {"chunk_bytes": 4096, "peer_deadline_ms": 4000, "seed_wait_ms": 3000, "chunk_timeout_ms": 1000,
                    "max_parallel": 4, "max_peers": 8, "seed_copies": 1, "upload_slots": 8, "free_chunks": 4096,
                    "peer_rate_chunks_s": 4096, "strikes_to_ban": 2, "ban_s": 60, "hold_blobs": 64, "ban_policy": 2, "auth": 1}
    if wire == 2:
        swarm_limits = dict(swarm_limits, wire=2, neighbours=2)     # TRUNK_SWARM.md section 18
    out = _run(tmp_path, monkeypatch, keys, swarm=swarm_limits)
    _check_common(out)
    assert out["transport_types"] == ["SwarmBlobTransport", "SwarmBlobTransport"]
    counters = out["swarm_counters"]
    updates = [(p, rec, blob) for p, rec, blob in out["records"] if rec["kind"] == "UPDATE" and blob]
    assert len(updates) == 4
    got_swarm = sum(c["blobs_from_swarm"] for c in counters)
    got_relay = sum(c["blobs_from_relay"] for c in counters)
    # both learners installed every fragment's version; most of those blobs came through the peer processes
    assert got_swarm + got_relay >= 8 and got_swarm >= 6, counters
    assert all(c["swarm_wrong_blob"] == 0 for c in counters)
    # the seed admitted exactly the two learner keys (from the relays' own file) and refused nobody
    seed = out["seed_status"]["counters"]
    assert seed.get("tickets_issued", 0) == 2 and seed.get("tickets_refused", 0) == 0 and seed.get("refused_auth", 0) == 0
    # what the seed sent inside its budget is at most one copy of what it holds; the rest went learner to learner
    # or was asked of the seed after the deadline
    by_peer = sum(c["bytes_peer"] for c in counters)
    by_seed = sum(c["bytes_seed"] for c in counters)
    forced = sum(c["bytes_seed_forced"] for c in counters)
    assert by_peer + by_seed + forced == sum(c["bytes_from_swarm"] for c in counters)
    assert by_seed <= sum(len(blob) for _p, _r, blob in updates)
    assert by_peer > 0, (counters, out["peer_status"])
    served = sum(int(st["counters"].get("bytes_served", 0)) for st in out["peer_status"])
    assert served >= by_peer > 0
    print("REAL_CLIENT_SWARM " + json.dumps({
        "blobs_from_swarm": got_swarm, "blobs_from_relay": got_relay, "bytes_from_peers": by_peer, "bytes_from_seed_budget": by_seed,
        "bytes_from_seed_after_deadline": forced, "published_bytes": sum(len(blob) for _p, _r, blob in updates),
        "tickets_issued": seed.get("tickets_issued", 0), "peer_bytes_served": served,
        "versions": out["home_versions"], "digests_equal": out["digests"][0] == out["digests"][1] == out["home_digests"],
    }, sort_keys=True), flush=True)
