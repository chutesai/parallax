#!/usr/bin/env python3
"""What a service unit of the deployment kit runs: build the command line of ONE role instance of THIS host
from the plan and the work tree, print it, and become it (``exec``).

The command lines are those of RUN_PRODUCTION_SHAPE.md (``prodshape_ctl.py start <role>``) with the
addresses of the plan in place of one machine's: one voter, one relay, one validator identity, the homes
of this host. Paths of certificates are only known after the ceremony, which is why the unit does not
carry the command line itself.  Nothing here reads a ``MESH_*`` variable; the only variable it sets is the
host-local translation table every trusted dialer of a relay gets (the sealed public address of a relay is
dialled at its private address).

``home-guard:<index>`` is the unit's pre-start check: a home is not started again into a fragment its own
log shows halted by the circuit breaker, unless the run seals the operator key that keeps such a fragment
halted across restarts (then the restart is safe and only the operator's signed statement reopens it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HOME_GUARD_EXIT = 78
HALT_TOKEN = "circuit breaker tripped"


def _json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pki(work: Path) -> dict:
    ci = work / "cluster_info.json"
    if ci.is_file():
        d = _json(ci).get("tls_pki")
        if isinstance(d, dict):
            return d
    return _json(work / "prep_info.json")["pki"]


def _etcd_eps(plan: dict) -> str:
    return ",".join(plan["sealed"]["etcd_endpoints"])


def owner_state_replica_sealed(work: Path) -> bool:
    """True when the sealed run object of this work directory carries MESH_EVL_OWNER_HOST_REPLICA in its expert
    profile (any value: a value the owner host does not take is refused by the owner host, by name). No run
    object that can be read: False (the command of a run that seals nothing)."""
    try:
        from ops.launch.fine3.prodshape_ctl import _sealed_run_object

        env = (((_sealed_run_object(Path(work)).get("legacy_trunk_home") or {}).get("expert_lane_config") or {}).get("env") or {})
    except Exception:  # noqa: BLE001 - no run object yet
        return False
    return bool(str(env.get("MESH_EVL_OWNER_HOST_REPLICA", "") or "").strip())


def role_argv(plan: dict, host: str, instance: str, *, python: str | None = None) -> tuple[list[str], dict[str, str]]:
    """(argv, environment to add) of one role instance. Raises SystemExit with a readable refusal."""
    p = plan["paths"]
    P = plan["ports"]
    work = Path(p["work"])
    py = python or sys.executable
    rel = p["release"]
    lc = f"{rel}/ops/launch/fine3/launch_common.py"
    pin = p["root_pin"]
    kind, _, arg = instance.partition(":")
    h = plan["hosts"][host]
    priv = h["private_addr"] or h["public_addr"]
    env: dict[str, str] = {}
    if plan.get("dial_map") and kind not in ("voter", "blob-mirror", "release-server"):
        env["MESH_BACKBONE_DIAL_MAP"] = plan["dial_map"]
    state = Path(p["state"])
    keys = Path(p["keys"])

    def need_pin():
        if not Path(pin).is_file():
            raise SystemExit(f"REFUSED_MISSING_PINNED_ROOT_KEY: {pin} does not exist on {host}; run `fleetctl pin`")

    def _set_etcd_role_cert(crt_path: Path, key_path: Path) -> None:
        if plan.get("store_role_auth") and crt_path.is_file() and key_path.is_file():
            env.update({
                "MESH_ETCD_TLS_CA": str(_pki(work)["ca_cert_path"]),
                "MESH_ETCD_TLS_CERT": str(crt_path),
                "MESH_ETCD_TLS_KEY": str(key_path),
            })

    if kind == "voter":
        v = plan["voters"][int(arg)]
        if v["host"] != host:
            raise SystemExit(f"voter {arg} is planned on {v['host']}, not {host}")
        pki = _json(work / "prep_info.json")["pki"]
        vc = pki["etcd_voters"][str(v["index"])]
        vdir = state / "voter"
        argv = [py, "-u", lc, "etcd-voter", "--work-dir", str(vdir), "--etcd", p["etcd"],
                "--voter-name", v["name"], "--data-dir", str(vdir / "etcd" / v["name"]),
                "--client-url", v["client_url"], "--peer-url", v["peer_url"], "--metrics-url", v["metrics_url"],
                "--initial-cluster", plan["sealed"]["initial_cluster"],
                "--initial-cluster-token", f"mesh-{plan['run_name']}",
                "--initial-cluster-state", "existing" if (vdir / "JOIN_EXISTING").exists() else "new",
                "--tls-ca", str(pki["ca_cert_path"]), "--tls-cert", str(vc["cert_path"]), "--tls-key", str(vc["key_path"]),
                "--heartbeat-interval", "100", "--election-timeout", "1000", "--duration-s", "0"]
        return argv, env
    if kind == "store-standby":
        st = plan.get("standby_store")
        if not st or st["host"] != host:
            raise SystemExit(f"store-standby is not planned on {host}")
        pki = _json(work / "prep_info.json")["pki"]
        vc = (pki.get("etcd_voters") or {}).get(st["name"]) or (pki.get("etcd_voters") or {}).get("0")
        sdir = state / "standby_store"
        initial = f"{plan['sealed']['initial_cluster']},{st['name']}={st['peer_url']}"
        argv = [py, "-u", lc, "etcd-voter", "--work-dir", str(sdir), "--etcd", p["etcd"],
                "--voter-name", st["name"], "--data-dir", str(sdir / "etcd" / st["name"]),
                "--client-url", st["client_url"], "--peer-url", st["peer_url"], "--metrics-url", st["metrics_url"],
                "--initial-cluster", initial,
                "--initial-cluster-token", f"mesh-{plan['run_name']}",
                "--initial-cluster-state", "existing",
                "--tls-ca", str(pki["ca_cert_path"]), "--tls-cert", str(vc["cert_path"]), "--tls-key", str(vc["key_path"]),
                "--heartbeat-interval", "100", "--election-timeout", "1000", "--duration-s", "0"]
        return argv, env
    if kind == "blob-mirror":
        d = Path(p["serve"]) / "blobs"
        d.mkdir(parents=True, exist_ok=True)
        return [py, "-u", "-m", "mesh.participant.blob_mirror", "--directory", str(d), "--host", "0.0.0.0",
                "--port", str(P["blob_mirror"])], env
    if kind == "release-server":
        d = Path(p["serve"]) / "release"
        d.mkdir(parents=True, exist_ok=True)
        return [py, "-u", "-m", "http.server", str(P["release"]), "--bind", "0.0.0.0", "--directory", str(d)], env
    if kind == "relay-renew":    # the per-host timer of a relay's role certificate (fleet/relay_renew.py); the relay's own key only
        return [py, "-u", "-m", "ops.launch.fine3.fleet.relay_renew", "watch", "--plan", p["plan"], "--host", host,
                "--relay-index", str(int(arg))], env
    if kind == "ops-watch":      # the operations lane's watcher on this host's own signals (fleet/opsglue.py)
        from ops.launch.fine3.fleet import opsglue  # noqa: PLC0415

        return opsglue.watch_argv(plan, host, py), env
    need_pin()
    if kind == "relay":
        r = plan["relays"][int(arg)]
        if r["host"] != host:
            raise SystemExit(f"relay {arg} is planned on {r['host']}, not {host}")
        _set_etcd_role_cert(
            work / "pki" / "relays" / f"relay-{r['index']}.crt",
            work / "pki" / "relays" / f"relay-{r['index']}.key",
        )
        # --supervise: the launcher starts its relay again after any exit (exit 3 = authority lost) and re-enters
        # a stale head. No --auto-resume: that needs the root seed on this host, and the root key is used once,
        # at the ceremony; after an outage of EVERY relay the operator issues the re-entry record (fleetctl reenter).
        return [py, "-u", lc, "relays", "--work-dir", str(work), "--root-pub", pin, "--relay-index", str(r["index"]),
                "--supervise", "--duration-s", "0"], env
    if kind == "public-params":
        mine = [r for r in plan["relays"] if r["host"] == host]
        if not mine:
            raise SystemExit(f"public-params on {host}: the host holds no relay (its certificate is a relay's)")
        rc = _json(work / "cluster_info.json")["tls_pki"]["relays"][str(mine[0]["index"])]
        return [py, "-u", "-m", "ops.launch.fine3.public_params", "--bind-host", "0.0.0.0",
                "--port", str(P["public_params"]), "--run-object", str(work / "run/run-object.cbor"), "--root-pub", pin,
                "--tls-ca", str(_pki(work)["ca_cert_path"]), "--tls-cert", str(rc["cert_path"]),
                "--tls-key", str(rc["key_path"]), "--cluster-public", str(work / "cluster_public.json"),
                "--admission-url", plan["sealed"]["admission_url"]], env
    if kind == "admission-coordinator":
        argv = [py, "-u", lc, "admission-coordinator", "--work-dir", str(work), "--root-pub", pin,
                "--coordinator-seed-file", str(keys / "admission_coordinator" / "admission_coordinator.seed"),
                "--state-dir", str(state / "admission_coordinator")]
        for v in plan["validators"]:
            argv += ["--validator-url", v["signer_url"]]
        for k, flag in (("admit_rate", "--admit-rate"), ("admit_burst", "--admit-burst"), ("rpc_timeout_s", "--rpc-timeout-s")):
            if k in (plan.get("admission") or {}):
                argv += [flag, str(plan["admission"][k])]
        (state / "admission_coordinator").mkdir(parents=True, exist_ok=True)
        _set_etcd_role_cert(
            work / "pki" / "admission" / "admission-coordinator-client.crt",
            work / "pki" / "admission" / "admission-coordinator-client.key",
        )
        return argv + ["--bind", "0.0.0.0", "--port", str(P["admission_coordinator"])], env
    if kind == "relay-validator":
        v = next((x for x in plan["validators"] if x["id"] == arg), None)
        if v is None or v["host"] != host:
            raise SystemExit(f"validator {arg!r} is not planned on {host}")
        # one key: the validator's own (the same directory as its admission signer). The server certificate is of
        # the run's CA, issued on the ceremony host after finalize (fleet/mobility.py validator-certs).
        crt, key = work / "pki" / "validators" / f"{arg}.crt", work / "pki" / "validators" / f"{arg}.key"
        if not (crt.is_file() and key.is_file()):
            raise SystemExit(f"REFUSED_NO_VALIDATOR_CERTIFICATE: {crt} is missing on {host}: the ceremony sheet issues it "
                             "(mobility.py validator-certs) and `fleetctl distribute` brings it")
        argv = [py, "-u", lc, "relay-validator", "--validator-id", arg, "--validator-dir", str(keys / "validator" / arg),
                "--work-dir", str(work), "--root-pub", pin, "--listen", f"{priv}:{P['relay_validator']}",
                "--tls-cert", str(crt), "--tls-key", str(key), "--tls-ca", str(_pki(work)["ca_cert_path"])]
        if plan["production"]:
            argv.append("--production")
        # host-local file paths, as for every TLS role of the tree: the validator's probe of a candidate relay dials
        # out with the run's CA and its own certificate
        env.update({"MESH_GRPC_TLS": "1", "MESH_GRPC_TLS_CA": str(_pki(work)["ca_cert_path"]),
                    "MESH_GRPC_TLS_CERT": str(crt), "MESH_GRPC_TLS_KEY": str(key)})
        _set_etcd_role_cert(crt, key)
        return argv, env
    if kind in ("admission-signer", "term-signer", "ownership-validator", "owner-assigner"):
        v = next((x for x in plan["validators"] if x["id"] == arg), None)
        if v is None or v["host"] != host:
            raise SystemExit(f"validator {arg!r} is not planned on {host}")
        _set_etcd_role_cert(work / "pki" / "validators" / f"{arg}.crt", work / "pki" / "validators" / f"{arg}.key")
        vdir = keys / "validator" / arg
        if kind == "admission-signer":
            return [py, "-u", lc, "admission-signer", "--work-dir", str(work), "--root-pub", pin, "--validator-id", arg,
                    "--validator-dir", str(vdir), "--bind", priv, "--port", str(P["admission_signer"])], env
        if kind == "term-signer":
            return [py, "-u", lc, "term-signer", "--work-dir", str(work), "--root-pub", pin, "--validator-id", arg,
                    "--validator-dir", str(vdir), "--bind", priv, "--port", str(P["term_signer"]),
                    "--advertise-url", v.get("term_signer_url") or f"http://{priv}:{P['term_signer']}"], env
        if kind == "ownership-validator":
            return [py, "-u", lc, "ownership-validator", "--work-dir", str(work), "--root-pub", pin,
                    "--validator-id", arg, "--validator-dir", str(vdir)], env
        allowed = Path(p["etc"]) / "owner_hosts_allowed.txt"
        if not allowed.is_file():
            raise SystemExit(f"{allowed} is missing: run `fleetctl keys` (it collects the owner hosts' public keys)")
        return [py, "-u", "-m", "mesh.runtime.expert_owner_hosts", "assign",
                "--run-object", str(work / "run/run-object.cbor"), "--etcd", _etcd_eps(plan), "--work-dir", str(work),
                "--root-pub", pin, "--validator-key-dir", str(vdir), "--allowed-hosts", str(allowed),
                "--status-out", str(state / f"owner_assigner_{arg}.status.json")], env
    if kind == "home":
        hm = plan["homes"][int(arg)]
        if hm["host"] != host:
            raise SystemExit(f"home {arg} is planned on {hm['host']}, not {host}")
        (state / "reference_spool").mkdir(parents=True, exist_ok=True)
        _set_etcd_role_cert(
            work / "pki" / "control_client" / "role-home.crt",
            work / "pki" / "control_client" / "role-home.key",
        )
        # four decode workers a home process (the home's worker count is its thread count, at most four:
        # mesh/runtime/trunk_syncer/merge.py _decode_workers); a home holds one fragment in the four-host layout
        from ops.launch.fine3.fleet.plan import HOME_DECODE_WORKERS
        threads = str(HOME_DECODE_WORKERS)
        return [py, "-u", lc, "trunk-home", "--work-dir", str(work), "--root-pub", pin, "--home-index", str(hm["home_index"]),
                "--resume", "auto", "--threads", threads, "--supervise",
                "--reference-spool", str(state / "reference_spool"), "--duration-s", "0"], env
    if kind == "reference-worker":
        (state / "reference_spool").mkdir(parents=True, exist_ok=True)
        sc = plan.get("small_cohort_reference") if isinstance(plan.get("small_cohort_reference"), dict) else {}
        default_be = "native_cpu" if sc.get("enabled") else "spark"
        backend = str((plan.get("python") or {}).get("reference_backend") or default_be)
        argv = [py, "-u", "-m", "mesh.guards.reference_worker",
                "--spool-root", str(state / "reference_spool"),
                "--backend", backend,
                "--status-out", str(state / "reference_worker.status.json")]
        if backend == "native_cpu":
            workers = max(1, int(sc.get("workers", 2) or 2))
            threads = max(1, int(sc.get("threads", 2) or 2))
            max_replay = max(0, int(sc.get("max_replay_steps", 0) or 0))
            argv += [
                "--work-dir", str(work),
                "--corpus-seed-file", str(work / "keys" / "reference-corpus.seed"),
                "--cache-dir", str(state / "reference_pub_cache"),
                "--workers", str(workers),
                "--threads", str(threads),
            ]
            if max_replay > 0:
                argv += ["--max-replay-steps", str(max_replay)]
            ca = str(_pki(work)["ca_cert_path"])
            env.update({
                "MESH_GRPC_TLS": "1",
                "MESH_GRPC_TLS_CA": ca,
                "MESH_CANON_TLS_CA": ca,
                "OMP_NUM_THREADS": str(threads),
                "MESH_HOST_MEMORY_RECLAIM": "0",
            })
        return argv, env
    if kind == "owner-host":
        replica = owner_state_replica_sealed(work)
        comp = dict(plan.get("owner_compaction") or {})
        degraded = (state / "owner_host" / "CARRYING_LOST_HOST").exists()
        bank_mem = str(comp.get("bank_memory") or "mapped")
        compactors = int(comp.get("degraded_compactors", 1) if degraded else comp.get("replica_compactors", 2))
        compact_rec = int(comp.get("degraded_compact_records", 64) if degraded else comp.get("replica_compact_records", 32))
        compact_nice = int(comp.get("degraded_compact_nice", 15) if degraded else comp.get("replica_compact_nice", 10))
        _set_etcd_role_cert(work / "pki" / "control_client" / "role-owner.crt",
                            work / "pki" / "control_client" / "role-owner.key")
        return [py, "-u", "-m", "mesh.runtime.expert_owner_host", "host",
                "--run-object", str(work / "run/run-object.cbor"), "--etcd", _etcd_eps(plan), "--cluster-dir", str(work),
                "--root-pub", pin, "--relay-region", next((r["region"] for r in plan["relays"] if r["host"] == host), "r0"),
                "--host-key-dir", str(keys / "owner_host" / "key"), "--state-dir", str(p.get("owner_state") or state / "owner_state"),
                "--work-dir", str(state / "owner_host" / "work"), "--threads", "4",
                "--bank-memory", bank_mem,
                # Owner state replication only for a run that SEALS it (MESH_EVL_OWNER_HOST_REPLICA in the
                # expert profile of the run object in the work directory). Without the key the command is
                # what it was: every journal kept, no listener.
                "--journal-history", "verified" if replica else "keep",
                "--genesis-bank", str(work / "owner_genesis_bank"),
                *(["--replica-listen", f"{priv}:{P['owner_state']}",
                   "--replica-compactors", str(compactors),
                   "--replica-compact-records", str(compact_rec),
                   "--replica-compact-nice", str(compact_nice)] if replica else [])], env
    if kind == "canon-origin":
        _set_etcd_role_cert(work / "tls" / "canon-origin.crt", work / "tls" / "canon-origin.key")
        return [py, "-u", lc, "canon-server", "--work-dir", str(work), "--root-pub", pin, "--host", "0.0.0.0",
                "--port", str(P["canon_origin"])], env
    if kind == "canon-replica":
        _set_etcd_role_cert(work / "tls" / "canon-replica.crt", work / "tls" / "canon-replica.key")
        origin = next(d for d in plan["dist"] if d["kind"] == "origin")
        # the replica keeps a bounded cache on this host's disk (a rolling window of the corpus); the corpus
        # itself stays on the origin
        c = plan.get("corpus") or {}
        cache = state / "canon_cache"
        argv = [py, "-u", lc, "canon-replica", "--work-dir", str(work), "--root-pub", pin,
                "--upstream-url", origin["trusted_canon_url"], "--host", "0.0.0.0", "--port", str(P["canon_replica"]),
                "--cache-dir", str(cache), "--cache-max-bytes", str(int(c.get("replica_cache_gib", 8)) << 30)]
        if int(c.get("hot_window_blocks", 0)) > 0:
            argv += ["--hot-window-blocks", str(int(c["hot_window_blocks"]))]
        return argv, env
    raise SystemExit(f"unknown role instance {instance!r}")


def home_guard(plan: dict, host: str, index: int) -> int:
    """0: the home may be started. 78: its log shows a halted fragment and the run seals no operator key for
    halts, so a restart would reopen the fragment by itself; the unit does not retry on 78."""
    work = Path(plan["paths"]["work"])
    ack = Path(plan["paths"]["etc"]) / "halt_ack" / f"home-{index}"
    try:
        from ops.launch.fine3.prodshape_ctl import _sealed_run_object

        ro = _sealed_run_object(work)
    except Exception as exc:  # noqa: BLE001 - no run object yet: nothing can be halted
        print(f"HOME_GUARD_OK home={index} (no run object read: {type(exc).__name__})", flush=True)
        return 0
    if (ro.get("legacy_trunk_home") or {}).get("halt_resume_pubkey"):
        print(f"HOME_GUARD_OK home={index} (the run seals the halt operator key: a halted fragment stays halted)", flush=True)
        return 0
    ack_t = ack.stat().st_mtime if ack.exists() else 0.0
    for log in sorted(work.glob(f"*home-{index}*.log")):
        try:
            if log.stat().st_mtime > ack_t and HALT_TOKEN in log.read_text(errors="replace"):
                print(f"HOME_RESTART_REFUSED_HALTED_FRAGMENT home={index} log={log}: the circuit breaker halted a fragment "
                      f"and this run seals no halt operator key, so a restart would reopen it. Remove the cause, then "
                      f"`touch {ack}` and start the unit.", flush=True)
                return HOME_GUARD_EXIT
        except OSError:
            continue
    print(f"HOME_GUARD_OK home={index}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--print-only", action="store_true", help="print the command line and exit")
    ap.add_argument("instance")
    a = ap.parse_args(argv)
    plan = _json(a.plan)
    if a.instance.startswith("home-guard:"):
        return home_guard(plan, a.host, int(a.instance.partition(":")[2]))
    if a.instance.startswith("relay-record:"):
        # the relay unit's pre-start step: a live peer record of this relay, signed by its own node key on this
        # host (relay_record.py). A record that is alive is left alone; nothing but the relay's key is used.
        from ops.launch.fine3.fleet import relay_record

        r = plan["relays"][int(a.instance.partition(":")[2])]
        if r["host"] != a.host:
            raise SystemExit(f"relay {r['index']} is planned on {r['host']}, not {a.host}")
        if r.get("runtime"):
            # a relay key made during the run (replace-host): it is no relay of the ceremony, the step below would
            # refuse it. Its record is the one of its admission (`fleet_ops.py relay record`, made on this host right
            # before the first start) and its own sidecar renews it while it runs.
            print(f"RELAY_RECORD_OF_ADMISSION relay={r['index']} key={str(r.get('relay_id', ''))[:16]} (admitted during the run; "
                  "no record of the ceremony to renew)", flush=True)
            return 0
        return relay_record.main(["--work-dir", plan["paths"]["work"], "--relay-index", str(r["index"])])
    cmd, env_add = role_argv(plan, a.host, a.instance)
    if a.instance == "ops-watch" and not a.print_only:      # what the watcher reads, as this host is now
        from ops.launch.fine3.fleet import opsglue  # noqa: PLC0415

        opsglue.write_sources(plan, a.host)
        Path(opsglue.alarms_log(plan)).parent.mkdir(parents=True, exist_ok=True)
    shown = " ".join(f"{k}={v}" for k, v in sorted(env_add.items()))
    print(f"ROLE_EXEC {a.instance} on {a.host}: {shown + ' ' if shown else ''}{' '.join(cmd)}", flush=True)
    if a.print_only:
        return 0
    env = dict(os.environ)
    env.update(env_add)
    os.chdir(plan["paths"]["release"])
    os.execve(cmd[0], cmd, env)
    return 0  # not reached


if __name__ == "__main__":
    raise SystemExit(main())
