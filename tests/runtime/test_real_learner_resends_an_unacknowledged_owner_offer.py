"""The REAL learner and an owner offer that no relay acknowledged (unpublished engineering notes item H and 3 (i)).

Seen at 1,024 learners: the relay in front of one fragment's home is killed, the other relays answer
``home_unreachable`` for longer than the learner transport tries (6 attempts, 0.5 s doubling, about 15.5 s,
rotating relays), the owner's offer ends "no acknowledgement" and is never sent again for that version, and
the home holds the round (sealed ``legacy_trunk_home.quorum_hold_s``) for an offer nobody will send.

What runs here:

* three REAL relay processes (``python -m mesh.runtime.backbone.run_backbone``), signed trunk auth, every
  fragment's home on relay 0;
* the REAL learner client, twice, in this process on the CPU backend: ``attach_legacy_trunk_adapter`` on a
  real ``SparkAttachment`` (``TrunkLearner`` + ``RelayLearnerTransport`` configured from the sealed policy by
  ``legacy_trunk_binding``), with its own worker threads (``adapter.start()``). One is an owner, one is not;
* the real ``TrunkSyncer`` over the real home transport (``RelaySyncerTransport``) against relay 0. It runs in
  THIS process, ticked by the test: it is not the ``run_syncer_home`` process (said in the notes of the fix).

The test starts processes, steps the two toy models, kills relay 0 by its pid, starts it again on the same
port and store, and reads counters, logs and the committed records. The fault: the non-owner's offers are in
(the cohort is met), the home's clock reaches the hard close, relay 0 is killed, the owner reaches its boundary, relays 1 and 2 answer
``home_unreachable`` until the owner's transport gives up, then relay 0 comes back.

* hold sealed: the owner's SAME offer (same offer id) is sent again, acknowledged, and the round of a held
  fragment closes as an UPDATE that names the owner with that offer id;
* key absent: nothing is kept and nothing is sent again.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from mesh.control import trunk_authority as ta
from mesh.node_supervisor.node_key import create_node_key
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth, node_id_for_pubkey, write_ed25519_keypair
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.legacy_trunk_binding import attach_legacy_trunk_adapter
from mesh.runtime.trunk_syncer import learner as L
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.wire import ids
from tests.runtime.test_legacy_trunk_s12 import _build_real_spark_attachment, _free_port, _ToyNativeFine3

REPO = Path(__file__).resolve().parents[2]
HOLD_S = 50.0
N_FRAGMENTS = 4
RUN_ID = "main8-owner-offer"


def _wait_port(port: int, proc: subprocess.Popen, log: Path, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"relay exited with {proc.returncode}: {log.read_text(errors='replace')[-3000:]}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError(f"relay on {port} did not come up: {log.read_text(errors='replace')[-3000:]}")


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.kill(proc.pid, signal.SIGKILL)          # this exact pid, a child of this test
    proc.wait(timeout=20)


def _run(tmp_path: Path, monkeypatch, *, hold: bool) -> dict:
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
    if hold:
        policy["quorum_hold_s"] = str(HOLD_S)          # the ONLY difference between the two runs
    ro = {"run_id": RUN_ID, "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": policy}
    ta.validate(ro)

    # ---- three real relay processes -------------------------------------------------------------
    # A relay process gets the trunk settings a relay of this run reads: the auth file, the home map, the
    # sealed profile's pins, the run id and the router family. Never the home's key file or the hold.
    relay_env = {k: v for k, v in os.environ.items() if not k.startswith("MESH_TRUNK_")}
    relay_env.update(successor.pins("home", profile=successor.PROFILE))
    relay_env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", MESH_TRUNK_AUTH_FILE=str(auth_file),
                     MESH_TRUNK_AUTH_REQUIRED="1", MESH_TRUNK_HOME_MAP=home_map, MESH_DYN_LISTEN_HOST="127.0.0.1",
                     MESH_TRUNK_RUN_ID=RUN_ID, MESH_TRUNK_ROUTER_FAMILY="1", MESH_TRUNK_SMALL_FLEET_COHORT="1",
                     MESH_TRUNK_RELAYS=",".join(eps))
    relay_env.pop("MESH_CHECKPOINT_WALL_CLOCK", None)
    relays: list[subprocess.Popen | None] = [None, None, None]

    def start_relay(i: int) -> None:
        log = tmp_path / f"relay{i}.log"
        cmd = [sys.executable, "-u", "-m", "mesh.runtime.backbone.run_backbone", "--region", f"r{i}", "--port", str(ports[i]),
               "--self", eps[i]]
        for j, ep in enumerate(eps):
            if j != i:
                cmd += ["--peer", f"{ep}=r{j}"]
        relays[i] = subprocess.Popen(cmd, cwd=str(REPO), env=dict(relay_env, MESH_BACKBONE_STORE=str(tmp_path / f"relay{i}.sqlite")),
                                     stdout=log.open("ab"), stderr=subprocess.STDOUT)
        _wait_port(ports[i], relays[i], log)

    adapters: list = []
    syncer = None
    home_transport = None
    try:
        for i in range(3):
            start_relay(i)
        for k, v in successor.pins("home", profile=successor.PROFILE).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("MESH_TRUNK_RUN_ID", RUN_ID)
        monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
        monkeypatch.setenv("MESH_TRUNK_SMALL_FLEET_COHORT", "1")
        monkeypatch.setenv("MESH_TRUNK_HOME_KEY_FILE", str(home_key_path))
        # what the launcher does with the sealed policy: the home's switches become the home's environment
        for name, value in ta.sealed_scale_env(ro).items():
            monkeypatch.setenv(name, value)

        torch.manual_seed(42)
        model_a = _ToyNativeFine3(d=128, vocab=2048)
        model_b = copy.deepcopy(model_a)
        for i, model in enumerate((model_a, model_b)):
            attach, _opt, _bindings = _build_real_spark_attachment(model)
            adapters.append(attach_legacy_trunk_adapter(
                attach, backend="cuda", run_object=ro, participant_id=pids[i], incarnation=1, start=False,
                is_owner=(i == 0), install_journal_path=tmp_path / f"journal_{i}.jsonl",
                node_key_path=vols[i] / "node.key",
            ))
        owner, other = adapters
        assert type(owner.learner).__name__ == "TrunkLearner" and type(owner.learner.transport).__name__ == "RelayLearnerTransport"
        assert (owner.learner.transport.max_attempts, owner.learner.transport.backoff_s) == (6, 0.5)   # the 15.5 s ladder
        genesis_dir = tmp_path / "genesis"
        owner.export_genesis(genesis_dir)
        from ops.a1 import genesis_manifest as gm
        manifest = gm.load_manifest(str(genesis_dir))
        digests = gm.manifest_digests(manifest)
        views = {p: gm.class_views_of(manifest, p) for p in range(N_FRAGMENTS)}
        loop_cfg = SyncerLoopConfig.from_env()
        assert float(loop_cfg.quorum_hold_s) == (HOLD_S if hold else 0.0)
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
        try:
            syncer.start()
        except Exception as exc:
            raise AssertionError(f"the home did not start: {exc}; {dict(home_transport.metrics)}") from exc
        home_errors: list[str] = []

        clock = {"offset": 0.0}

        def tick() -> None:
            try:
                syncer.tick(now=time.monotonic() + clock["offset"])
            except Exception as exc:  # noqa: BLE001 - relay 0 is away: the home's loop goes on, as its process does
                home_errors.append(f"{type(exc).__name__}: {exc}"[:200])

        def train(ad, step: int, scale: float) -> None:
            with torch.no_grad():
                for _n, p in ad.params.items():
                    p.add_(scale * step)
            ad.after_optimizer_step(step, 4096, step_s=0.1)

        for ad in adapters:
            ad.start()                                   # the learner's own offer, poll and hydrate workers

        # 1. the non-owner's window: its offers reach the home (the cohort of every round is met)
        for step in range(1, 27):
            train(other, step, 0.001)
            tick()
            time.sleep(0.02)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and int(other.learner.transport.metrics.get("send_accepted", 0)) < N_FRAGMENTS:
            tick()
            time.sleep(0.05)
        other_accepted = int(other.learner.transport.metrics.get("send_accepted", 0))
        assert other_accepted >= N_FRAGMENTS, dict(other.learner.transport.metrics)
        assert all(int(syncer.state(p).version) == 0 for p in range(N_FRAGMENTS)), "a round closed before its hard close"
        # the home's clock reaches the hard close of the open rounds: cohort met, no owner offer. With the hold
        # sealed the home holds them open for the owner; without the key they close as quorum NOOPs here.
        clock["offset"] = 400.0
        t_hard_close = time.monotonic()
        for _ in range(5):
            tick()
            time.sleep(0.05)
        versions_at_kill = {p: int(syncer.state(p).version) for p in range(N_FRAGMENTS)}
        counters_at_kill = {k: v for k, v in dict(syncer.metrics).items() if "quorum" in str(k)}

        # 2. relay 0 (in front of every fragment's home) is killed; then the owner reaches its boundary
        _kill(relays[0])
        t_kill = time.monotonic()
        for step in range(1, 27):
            train(owner, step, 0.002)
            time.sleep(0.02)
        tr = owner.learner.transport
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and int(tr.metrics.get("send_failed", 0)) < 1:
            tick()                                        # the home's loop goes on while its relay is away
            time.sleep(0.05)
        gave_up_after_s = time.monotonic() - t_kill
        metrics_at_give_up = dict(tr.metrics)
        acks_at_give_up = [list(a) for a in list(tr.acks)]
        assert int(metrics_at_give_up.get("send_failed", 0)) == 1, ("the owner's transport did not give up once", metrics_at_give_up)
        # the offer the transport gave up on: the first one the owner sent (its sends run one after another)
        target = str(acks_at_give_up[0][0])
        answers = [reason for oid, reason in acks_at_give_up if oid == target]
        assert len(answers) + int(metrics_at_give_up.get("send_rpc_errors", 0)) >= tr.max_attempts, (answers, metrics_at_give_up)
        assert "home_unreachable" in answers and "accepted" not in answers, answers
        assert int(metrics_at_give_up.get("send_accepted", 0)) == 0
        assert gave_up_after_s > 15.0, gave_up_after_s      # every attempt of the transport's ladder was used
        target_fragment = next(p for p in range(N_FRAGMENTS) if (owner.learner.pending_offer(p) or ("",))[0] == target)

        # 3. relay 0 comes back on its port and store
        start_relay(0)
        t_back = time.monotonic()
        # hold sealed: until the home's hold has run out (plus a margin); key absent: four re-send pauses
        observe_s = max(20.0, t_hard_close + HOLD_S + 10.0 - t_back) if hold else 20.0
        reader = other.learner.transport

        def committed() -> list:
            rows = []
            for p in range(N_FRAGMENTS):
                try:
                    got = reader.poll_records(p, 0)
                except Exception:  # noqa: BLE001 - a relay that is still dialing relay 0
                    continue
                for item in got:
                    rec = item[0] if isinstance(item, tuple) else item
                    rows.append({"fragment": p, "version": int(rec.version), "kind": str(rec.kind),
                                 "contributors": [[int(c.node_id), str(c.offer_id), str(c.disposition)]
                                                  for c in getattr(rec, "contributors", ())]})
            return rows

        named = None
        rows: list = []
        while time.monotonic() - t_back < observe_s and named is None:
            tick()
            time.sleep(0.2)
            if int(syncer.state(target_fragment).version) > versions_at_kill[target_fragment]:
                rows = committed()
                for row in rows:
                    if (row["fragment"] == target_fragment and row["kind"] == "UPDATE" and any(
                            n == nids[0] and oid == target and disp.lower() == "accepted" for n, oid, disp in row["contributors"])):
                        named = {"fragment": row["fragment"], "version": row["version"], "offer_id": target}
                if hold and any(row["fragment"] == target_fragment and row["version"] > versions_at_kill[target_fragment] for row in rows):
                    break                                 # the held round is closed, one way or the other
        observed_s = time.monotonic() - t_back
        rows = rows or committed()
        out = {
            "hold": hold,
            "gave_up_after_s": round(gave_up_after_s, 1),
            "relay_back_after_s": round(t_back - t_kill, 1),
            "observed_after_relay_back_s": round(observed_s, 1),
            "target_offer": target,
            "target_fragment": target_fragment,
            "target_fragment_is_router": bool(owner.learner.layout(target_fragment).router),
            "target_answers_at_give_up": answers,
            "target_answers": [reason for oid, reason in list(tr.acks) if oid == target],
            "owner_node": nids[0],
            "owner_transport_at_give_up": metrics_at_give_up,
            "owner_transport": dict(tr.metrics),
            "owner_learner": {k: v for k, v in dict(owner.metrics()).items() if "owner_offer" in k or k in ("send_uncertain", "send_refused")},
            "kept_now": len(getattr(owner.learner, "_unacked", {})),
            "resend_thread": getattr(owner.learner, "_resend_thread", None) is not None,
            "home_versions_at_kill": {str(p): v for p, v in versions_at_kill.items()},
            "home_counters_at_kill": counters_at_kill,
            "home_versions": {str(p): int(syncer.state(p).version) for p in range(N_FRAGMENTS)},
            "home_counters": {k: v for k, v in dict(syncer.metrics).items() if "quorum" in str(k)},
            "home_errors": len(home_errors),
            "records": rows,
            "named": named,
        }
        (tmp_path / "result.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str), encoding="utf-8")
        print("FXMAIN8_OWNER_OFFER " + json.dumps(out, sort_keys=True, default=str), flush=True)
        return out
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
        if home_transport is not None:
            try:
                home_transport.close()
            except Exception:  # noqa: BLE001
                pass
        for proc in relays:
            if proc is not None:
                _kill(proc)


def test_with_the_hold_sealed_the_real_owner_sends_the_same_offer_again_and_the_round_names_it(tmp_path: Path, monkeypatch):
    out = _run(tmp_path, monkeypatch, hold=True)
    # the SAME offer (its offer id) was acknowledged by a relay after the transport had used every attempt on it
    assert out["target_answers"][-1:] == ["accepted"], ("the owner's offer was never sent again", out["target_answers"], out)
    assert out["named"] is not None, ("the round did not close as an UPDATE that names the owner's offer", out["records"], out)
    assert out["named"]["offer_id"] == out["target_offer"] and out["named"]["fragment"] == out["target_fragment"]
    # the round the offer was for is the one the home was holding for its owner when the relay was killed
    assert int(out["home_counters_at_kill"].get("trunk_quorum_hold", 0)) >= 1, out["home_counters_at_kill"]
    assert out["home_versions_at_kill"][str(out["target_fragment"])] == 0 and out["named"]["version"] == 1
    assert out["target_fragment_is_router"] is False
    lm = out["owner_learner"]
    assert int(lm.get("owner_offers_kept", 0)) >= 1 and int(lm.get("owner_offer_resends_acknowledged", 0)) >= 1, lm
    # bounded: never more re-sends than the cap for each kept offer
    assert 1 <= int(lm.get("owner_offer_resends", 0)) <= L.OWNER_OFFER_RESEND_MAX * int(lm["owner_offers_kept"]), lm


def test_with_the_key_absent_nothing_is_kept_and_nothing_is_sent_again(tmp_path: Path, monkeypatch):
    out = _run(tmp_path, monkeypatch, hold=False)
    lm = out["owner_learner"]
    assert not any(k.startswith("owner_offer") for k in lm), lm
    assert out["kept_now"] == 0 and out["resend_thread"] is False
    # 20 s after the relay came back (four re-send pauses): the offer got the transport's own attempts and no more
    assert out["target_answers"] == out["target_answers_at_give_up"], (out["target_answers_at_give_up"], out["target_answers"])
    assert "accepted" not in out["target_answers"]
    assert out["named"] is None, out["named"]
