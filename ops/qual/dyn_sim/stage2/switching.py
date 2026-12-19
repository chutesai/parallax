"""Relay switch and shared-sequence replay scenarios, with explicit sources.

R1 fixture source exercises CAS/expiry. The real local run uses S's unchanged
RealFleet/workers plus post-switch exact replay and separate collision probes.
Stage 1 exact retries may return IDEMPOTENT_REPLAY (C-RC2-31); that status
alone never proves the R1 no-renewal invariant.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
import threading
import time

from .budgets2 import check_budgets2, sealed_run_object
from .fixtures import ACCEPT, REPLAY, RELAY_DOWN, FixtureLivenessAggregator, LivenessSource


def run_fixture_switching(*, trainers=2000, relays=6, windows=6,
                          heartbeat_s=None, session_ttl_s=None, source: LivenessSource | None = None):
    """FIXTURE-ONLY: R1 adapter. Count logical calls after the client walk."""
    if trainers < 2 or relays < 2 or windows < 3:
        raise ValueError("need >=2 trainers/relays and >=3 windows")
    timing = sealed_run_object()["timing"]
    heartbeat_s = timing["T_hb"] / 1000 if heartbeat_s is None else heartbeat_s
    agg = source if source is not None else FixtureLivenessAggregator(session_ttl_s=session_ttl_s)
    relay_of = {t: f"relay{t % relays}" for t in range(trainers)}
    # AT-32a isolates a stopped trainer from a relay death: its own relay
    # stays healthy while relay0 dies elsewhere in the same scenario.
    relay_of[0] = "relay1"
    counts, events, rates = {}, [], []
    replay_accepted = attempts = successes = switched = initial_accepted = 0
    fail_closed = True
    for window in range(windows):
        now = window * heartbeat_s
        if window == 3:
            agg.kill_relay("relay0")
        ok = total = 0
        for t in range(trainers):
            if t == 0 and window >= 2:
                continue
            pid = f"t{t}"
            if window == 2 and t % 7 == 0:
                old, new = relay_of[t], f"relay{(t % relays + 1) % relays}"
                transferred = agg.transfer_liveness(pid, 1, expected_owner=old, new_owner=new)
                switched += transferred
                if transferred:
                    relay_of[t] = new
                for target in (old, new):
                    status = agg.heartbeat(target, pid, 1, window, now)
                    replay_accepted += status == ACCEPT
                    counts[status.name] = counts.get(status.name, 0) + 1
                events.append(dict(kind="switch-and-replay", trainer=t, window=window, old=old, new=new))
            result = agg.heartbeat(relay_of[t], pid, 1, window + 1, now)
            attempts += 1
            counts[result.name] = counts.get(result.name, 0) + 1
            if window >= 3 and relay_of[t] == "relay0":
                fail_closed &= result == RELAY_DOWN
                # Fail-closed first attempt; transfer then standby success inside
                # ONE logical heartbeat, per C-RC2-30/31 (no excluded window).
                if agg.transfer_liveness(pid, 1, expected_owner="relay0", new_owner="relay1"):
                    relay_of[t] = "relay1"
                    result = agg.heartbeat("relay1", pid, 1, window + 1, now)
                    attempts += 1
            total += 1
            ok += result == ACCEPT
        rates.append(ok / total)
        if window == 0:
            initial_accepted = ok
        successes += ok
    expiry = agg.expired_at("t0", 1)
    expired = expiry is not None and not agg.alive("t0", 1, expiry)
    expiry_s = None if expiry is None else expiry - heartbeat_s
    metrics = dict(trainers=trainers, logical_heartbeat_min_window_rate=min(rates),
                   trainer_stop_expiry_s=expiry_s, double_owner_intervals=agg.double_owner_intervals,
                   replay_accepted=replay_accepted)
    # Scale row is asserted at the target only; small fixture samples report
    # their own throughput without pretending to satisfy the 2,000 line.
    if trainers == 2000:
        metrics["relay_heartbeats_per_s"] = initial_accepted / heartbeat_s
    return dict(source="FIXTURE", fixture="FixtureLivenessAggregator (R1)",
                sources={"R1": "FIXTURE: FixtureLivenessAggregator"}, scenario="switching+replay",
                metrics=metrics, budgets=check_budgets2(metrics, measured_only=True),
                checks=dict(cas_exercised=switched > 0, replay_exercised=replay_accepted == 0 and bool(events),
                            stopped_expired=expired, stopped_trainer_relay_healthy=relay_of[0] == "relay1",
                            relay_death_fails_closed=fail_closed),
                outcomes=counts, events=events, window_rates=rates, attempts=attempts,
                logical_successes=successes,
                parameters=dict(trainers=trainers, relays=relays, windows=windows, timing=timing),
                gaps=["R1 source FIXTURE; no real CAS or aggregated freshness/expiry measurement",
                      "[RULING-PENDING R-1] control-write and liveness-delta seals"])


def analyze_real_report(report, probe=None):
    """Local real S scenario verdict; this does not qualify AT-32a."""
    q, restart = report.get("c_rc2_28", {}), report.get("relay_restart", {})
    metrics = {r["metric"]: report.get(r["metric"]) for r in report.get("budgets", [])}
    metrics["logical_heartbeat_min_window_rate"] = q.get("minimum_heartbeat_window")
    checks = dict(backend_real=report.get("backend") == "real" and report.get("stub") is False,
                  relay_switch_fault_injected=bool(restart) and restart.get("old_pid") != restart.get("new_pid"),
                  no_pids_alive=report.get("worker_pids_alive") == [] and report.get("fleet_pids_alive") == [],
                  join_floor_95pct=(report.get("join_ok", 0) * 100 >= 95 * report.get("trainers", 1)),
                  logical_accounting_complete=report.get("logical_accounting_complete") is True,
                  restart_covered=q.get("checks", {}).get("restart_covered") is True,
                  run_complete=not any(report.get(k) for k in ("startup_error", "errors", "interrupted_by")))
    if probe is not None:
        checks["post_switch_exact_replay_rejected"] = (
            probe.get("exact_replay", {}).get("ok") is True and probe.get("post_switch") is True)
        checks["cross_relay_sequence_collision_rejected"] = probe.get("payload_fork", {}).get("ok") is True
        checks["auth_ttl_recorded"] = probe.get("auth_ttl_recorded") is True
    return dict(source="REAL", scenario="local real relay switching + exact replay + payload fork",
                sources={"S": "REAL: RealFleet + real_worker.Trainer", "R1": "NOT MERGED"},
                checks=checks, metrics=metrics, budgets=check_budgets2(metrics, measured_only=True),
                real_report=report, replay_probe=probe,
                gaps=["R1 aggregated liveness/CAS/expiry not merged",
                      "Stage 1 exact replay is IDEMPOTENT_REPLAY; auth TTL snapshots are a baseline, not R1 no-renewal proof",
                      f"local {report.get('trainers')} trainers; 2,000 requires GH-A/B/C",
                      "[RULING-PENDING R-1] AT-32a seals"])


def _tail_json(path, offsets):
    """Tail complete JSON lines once; retain an incomplete final line for later."""
    with path.open("rb") as handle:
        handle.seek(offsets.get(path, 0))
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line.endswith(b"\n"):
                offsets[path] = start
                return
            offsets[path] = handle.tell()
            yield json.loads(line)


def _send_probe(raw, targets, *, deadline, attempt_s, retry_s, expected, call=None):
    """Send the same serialized Rpc inside ONE remaining original budget."""
    import grpc
    from mesh.runtime.backbone import dyn_pb2 as pb, dyn_pb2_grpc as rpc
    from mesh.wire.status import DynStatus as D
    retryable = {D.RELAY_BUSY, D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE, D.REFUSED_DEADLINE}
    attempts, terminal = [], []
    if call is None:
        def call(target, wire, timeout):
            with grpc.insecure_channel(target, options=(("grpc.enable_http_proxy", 0),)) as channel:
                return rpc.DynSessionStub(channel).Heartbeat(pb.Rpc.FromString(wire), timeout=timeout)
    for target in targets:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return dict(ok=False, attempts=attempts, error="original heartbeat budget exhausted")
            try:
                reply = call(target, raw, min(remaining, attempt_s))
                status = D(reply.status)
                attempts.append(dict(target=target, status=status.name))
            except grpc.RpcError as exc:
                attempts.append(dict(target=target, transport=exc.code().name))
                # C-RC2-30: transport loss walks to the next candidate.
                break
            if time.monotonic() > deadline:
                return dict(ok=False, attempts=attempts, error="reply outside original heartbeat budget")
            if status not in retryable:
                terminal.append(status)
                break
            time.sleep(min(max(0, deadline - time.monotonic()), max(retry_s, reply.retry_after_ms / 1000)))
    return dict(ok=bool(targets) and len(terminal) == len(targets) and all(s == expected for s in terminal),
                attempts=attempts, expected=expected.name)


def _auth_snapshot(store, run_id, participant, incarnation):
    """Read actual auth keys/lease TTLs, never a keepalive or inferred freshness."""
    from mesh.control import schema as S
    keys = [S.Partition(run_id, domain).key(S.rest("auth", participant, incarnation)) for domain in S.DOMAINS]
    rows, revision = store.get_many(keys)
    observations = []
    for key in keys:
        row = rows[key]
        observations.append(dict(key=key, present=row is not None, **({} if row is None else dict(
            lease_id=row.lease, ttl_s=store.lease_ttl(row.lease), mod_revision=row.mod_revision,
            value_sha256=hashlib.sha256(row.value).hexdigest()))))
    return dict(observed_unix=time.time(), revision=revision, keys=observations)


def _probe_replay(invocation: Path, accepted: dict):
    """Replay exact accepted signed bytes after a switch, then probe PAYLOAD_FORK.

    No NodeIdentity.start (no generation bump). Both rows share the captured
    heartbeat's ORIGINAL deadline; neither reconstructs an 'exact' envelope.
    Auth TTLs are observations only: independent renewal can run concurrently.
    """
    from mesh.control import members as M
    from mesh.control.client import EtcdControlStore
    from mesh.identity.keys import _decode_node_key
    from mesh.identity.signing import RpcSigner
    from mesh.runtime.backbone import dyn_pb2 as pb
    from mesh.wire import cbor, envelope
    from mesh.wire.status import DynStatus as D
    raw = bytes.fromhex(accepted["request_hex"])
    request = pb.Rpc.FromString(raw)
    body = M.HEARTBEAT.decode(envelope.open_envelope(request.body)["body"])
    ro = envelope.open_envelope((invocation / "run/run-object.cbor").read_bytes())["_body"]
    fault = accepted.get("fault", {})
    post_switch = (fault.get("phase") == "back" and accepted["pre_switch_target"] == fault.get("addr")
                   and accepted["target"] != fault.get("addr")
                   and accepted["logical_started_unix"] >= accepted["restart_observed_unix"])
    if (not post_switch or accepted.get("kind") != "reply" or accepted.get("status") != int(D.OK)
            or body["sequence"] != accepted["sequence"] or body["incarnation"] != accepted["incarnation"]):
        raise ValueError("probe requires exact accepted post-switch heartbeat")
    # Anchor to the original wall deadline AND the signed heartbeat's RunObject
    # lifetime. Polling, store reads and both probes consume this same budget.
    deadline_unix = min(accepted["deadline_unix"], body["time_unix_ms"] / 1000 + ro["timing"]["T_hb_max"] / 1000)
    deadline = time.monotonic() + max(0, deadline_unix - time.time())
    attempt_s = ro["limits"]["rpc_submit_deadline_ms"] / 1000
    retry_s = ro["limits"]["cas_retry_min_ms"] / 1000
    manifests = sorted(invocation.glob("manifest-*.json"))
    targets = [addr for addr in json.loads(manifests[0].read_text())["listener_paths"]
               if addr != accepted["target"]][:2]
    exact_targets = [addr for addr in targets if addr != accepted["pre_switch_target"]][:1]
    relays = cbor.decode((invocation / "run/relays.cbor").read_bytes())
    endpoints = sorted({url for relay in relays for url in relay["client_urls"]})
    class ProbeStore(EtcdControlStore):
        def _post(self, *args, **kwargs):
            # The existing store transport supports absolute deadlines; bound
            # endpoint failover and every TTL read by this same original budget.
            kwargs["deadline"] = min(deadline, time.monotonic() + attempt_s, kwargs.get("deadline") or deadline)
            return super()._post(*args, **kwargs)
    store = ProbeStore(endpoints, timeout=attempt_s)
    def snapshot():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("original heartbeat budget exhausted before auth snapshot")
        store.timeout = min(attempt_s, remaining)
        return _auth_snapshot(store, ro["run_id"], body["participant_id"], body["incarnation"])
    before, after = {"keys": []}, {"keys": []}
    exact, fork = {"ok": False, "attempts": []}, {"ok": False, "attempts": []}
    error = None
    try:
        before = snapshot()
        exact = _send_probe(raw, exact_targets, deadline=deadline, attempt_s=attempt_s,
                            retry_s=retry_s, expected=D.IDEMPOTENT_REPLAY)
        after = snapshot()
        # Keep the adversarial same-sequence, different-payload row separate.
        seed = _decode_node_key((invocation / f"volumes/t{accepted['trainer']}/node.key").read_bytes())
        binding = {k: ro[k] for k in ("run_genesis_id", "run_id", "lineage_id")}
        changed = dict(body, time_unix_ms=body["time_unix_ms"] + 1)
        collision_body = envelope.sign("heartbeat", M.HEARTBEAT.encode(changed), seed)
        signer = RpcSigner(seed, **binding, incarnation=body["incarnation"], protocol_version=1,
                           package_digest=ro["packages"][0]["digest"])
        collision = pb.Rpc(signed_rpc_auth=signer.sign("Heartbeat", collision_body, sequence=body["sequence"]),
                           protocol_version=1, body=collision_body).SerializeToString()
        fork = _send_probe(collision, targets, deadline=deadline, attempt_s=attempt_s,
                           retry_s=retry_s, expected=D.PAYLOAD_FORK)
    except Exception as exc:
        # Retain an observed replay status even if the subsequent TTL read or
        # collision fails. Missing evidence still fails the combined probe.
        error = f"{type(exc).__name__}: {exc}"
    finally:
        store.close()
    ttl_recorded = any(k["present"] and k["ttl_s"] >= 0 for k in before["keys"]) and any(
        k["present"] and k["ttl_s"] >= 0 for k in after["keys"])
    return dict(ok=error is None and exact["ok"] and fork["ok"] and ttl_recorded,
                error=error, source="REAL", post_switch=post_switch,
                exact_replay=exact, payload_fork=fork, auth_before=before, auth_after=after,
                auth_ttl_recorded=ttl_recorded, auth_ttl_verdict="BASELINE ONLY; R1 no-renewal unqualified",
                request_sha256=hashlib.sha256(raw).hexdigest(), heartbeat_sha256=hashlib.sha256(request.body).hexdigest(),
                original_target=accepted["target"], pre_switch_target=accepted["pre_switch_target"],
                restart_observed_unix=accepted["restart_observed_unix"],
                logical_started_unix=accepted["logical_started_unix"], deadline_unix=deadline_unix,
                sequence=body["sequence"], trainer=accepted["trainer"])


def run_real_switching(plan, out, **kwargs):
    """Run unchanged S with passive accepted-byte capture for the next HEAVY run.

    The caller holds campaign HEAVY for this entire invocation. The launcher
    uses S's existing MESH_QUAL_PYTHON seam; only R7 files are created/edited.
    """
    from ops.qual.dyn_sim.sim import main as sim_main
    from .fleet2 import sim_argv
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    launcher = out / "r7-observed-python"
    launcher.write_text(f"#!{sys.executable}\nfrom ops.qual.dyn_sim.stage2.replay_observer import main\nraise SystemExit(main())\n")
    launcher.chmod(0o700)
    stopped = threading.Event()
    probe, offsets = {}, {}

    def observe():
        try:
            while not stopped.wait(0.05):
                for capture in out.glob("runs/*/r7-accepted-*.jsonl"):
                    for accepted in _tail_json(capture, offsets):
                        if accepted.get("error"):
                            raise RuntimeError(accepted["error"])
                        probe.update(_probe_replay(capture.parent, accepted))
                        return
        except Exception as exc:
            probe.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    thread = threading.Thread(target=observe, name="r7-replay-observer", daemon=True)
    saved = {k: os.environ.get(k) for k in ("MESH_QUAL_PYTHON", "R7_BASE_PYTHON")}
    os.environ.update(MESH_QUAL_PYTHON=str(launcher), R7_BASE_PYTHON=saved["MESH_QUAL_PYTHON"] or sys.executable)
    thread.start()
    try:
        code = sim_main(sim_argv(plan, str(out), **kwargs))
    finally:
        stopped.set()
        thread.join(timeout=sealed_run_object()["timing"]["T_hb_max"] / 1000)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    report = json.loads((out / "report.json").read_text())
    probe.setdefault("ok", False)
    probe["observer_stopped"] = not thread.is_alive()
    analysis = analyze_real_report(report, probe)
    analysis["sim_exit_code"] = code
    return analysis
