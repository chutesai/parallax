#!/usr/bin/env python3
"""Relay-host join-pack producer service + its start-line verification.

    python -m ops.fleet.pack_producer run     --release <tree>/release --relay relay_a
    python -m ops.fleet.pack_producer check   --release <tree>/release --relay relay_a
    python -m ops.fleet.pack_producer install --release <tree>/release --relay relay_a [--activate]
    python -m ops.fleet.pack_producer status  --url http://host:9620

``run`` (the systemd unit's ExecStart, ops/fleet/systemd/): binds run /
generation from the sealed release (RELEASE_MANIFEST.json + WRAPPERS.json +
the producer config ``pack_producer/producer.<relay>.json``), acquires the
single-publisher lock, recovers the last valid pack, serves ``/latest``
``/status`` ``/healthz`` ``/packs/...`` and publishes a fresh pack every
``refresh_s`` from the relay-served state (mesh/runtime/pack_producer.py).
The first artifact is the verified genesis bootstrap (homes at version 0,
empty head store) until the first committed publication exists. A live
generation change stops publication (exit 3; systemd restarts it, it
refuses again -- never publishes into another generation).

``check`` (host-local, like ops/fleet/indexer_faa_deploy.py): the deployed
source / config identity (release manifest verify + config sha), the
systemd unit state (``systemctl is-active``) and the serving endpoint
(``/status`` answers with the bound identity and a downloadable pack) --
exit 0 only when all three hold.

Coordinator side (ops/fleet/start_line.py): a plan whose services carry a
``pack_producer`` block is released only after
``verify_pack_producer_service`` passes for every such block (identity,
supervised, endpoint answering, initial artifact of THIS generation), and
its join admitter refuses NEW admissions while ``pack_gate`` reports the
pack stale / unavailable (mesh/runtime/pack_producer.admission_block_reason).

Producer config (``pack_producer/producer.<relay>.json``, emitted by
ops/a1/release_bundle.emit_pack_producer): schema, relay, run_id,
generation, source_sha256, config_sha256, root, bind, port, refresh_s,
workers, max_mbps, disk_reserve_gb, retention_keep, prune_grace_s,
max_age_s, max_trunk_lag_versions, heartbeat_max_age_s, trunk_relays,
self_relay, evl_relay, genesis_dir, moe_runtimes, n_experts,
model_config_sha256, unit.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mesh.runtime import pack_producer as pp  # noqa: E402

CONFIG_SCHEMA = 1
UNIT_TEMPLATE = Path(__file__).resolve().parent / "systemd" / "mesh-pack-producer.service.template"


def load_config(release, relay: str) -> tuple[dict, dict]:
    """(producer config, verified release manifest); identity fail-closed."""
    from ops.a1.release_bundle import verify

    release = Path(release).resolve()
    manifest = verify(release)
    path = release / "pack_producer" / f"producer.{relay}.json"
    if not path.exists():
        raise ValueError(f"no pack producer sealed for relay {relay!r}")
    config = json.loads(path.read_text())
    if config.get("schema") != CONFIG_SCHEMA or config.get("relay") != relay:
        raise ValueError("pack producer config schema/relay mismatch")
    if config.get("source_sha256") != manifest["source_sha256"] or config.get("generation") != manifest["generation"]:
        raise ValueError("pack producer config does not match the sealed release identity")
    wrappers = json.loads((release / "WRAPPERS.json").read_text())
    if config.get("run_id") != wrappers.get("run_id"):
        raise ValueError("pack producer run id does not match WRAPPERS.json")
    return config, manifest


def producer_config(config: dict, manifest: dict | None = None) -> pp.ProducerConfig:
    """The runtime config; the config identity the producer reports is the
    sealed release manifest's ``config_sha256`` (never stamped into a
    sealed file: that could not converge)."""
    return pp.ProducerConfig(
        root=str(config["root"]), run_id=str(config["run_id"]), generation=str(config["generation"]),
        refresh_s=float(config.get("refresh_s", 300.0)), workers=int(config.get("workers", 4)),
        max_bytes_per_s=float(config.get("max_mbps", 0.0)) * 1e6 / 8.0,
        disk_reserve_bytes=int(float(config.get("disk_reserve_gb", 20.0)) * (1 << 30)),
        retention_keep=int(config.get("retention_keep", 2)), prune_grace_s=float(config.get("prune_grace_s", 900.0)),
        max_age_s=float(config.get("max_age_s", 1800.0)), max_trunk_lag_versions=int(config.get("max_trunk_lag_versions", 4)),
        heartbeat_max_age_s=float(config.get("heartbeat_max_age_s", 300.0)),
        bind=str(config.get("bind", "0.0.0.0")), port=int(config.get("port", 9620)),
        source_sha256=str(config.get("source_sha256", "")),
        config_sha256=str((manifest or {}).get("config_sha256", "") or config.get("config_sha256", "")),
        model_config_sha256=str(config.get("model_config_sha256", "")),
    )


def expert_keys_of(config: dict) -> list[str]:
    runtimes = int(config.get("moe_runtimes", 0))
    experts = int(config.get("n_experts", 0))
    return [f"moe{i}.expert{j}" for i in range(runtimes) for j in range(experts)]


def genesis_sources(config: dict):
    """(genesis manifest, layouts, genesis_pub) from the verified genesis
    directory; the genesis must declare the origin the release sealed
    (``genesis_origin``: seed, or compact_export for a continued-pretraining
    launch) and hash to the sealed identity (``genesis_sha256``)."""
    from ops.a1 import genesis_manifest as gm
    from mesh.runtime.export_init import check_genesis_origin

    doc = gm.load_manifest(config["genesis_dir"])
    check_genesis_origin(doc, expected_origin=str(config.get("genesis_origin", "") or ""),
                         expected_sha256=str(config.get("genesis_sha256", "") or ""))
    layouts = {int(p): gm.layout_of(doc, int(p)) for p in gm.manifest_digests(doc)}

    def genesis_pub(p: int):
        return gm.load_pub(doc, int(p), verify=True)

    return doc, layouts, genesis_pub


def production_sources(config: dict):
    """The relay-served sources for one cycle (fresh dials each cycle so a
    relay restart is picked up): trunk homes over RelayLearnerTransport
    (read path only), the state-plane home's keyframe head store, genesis
    from the verified export, FAA metadata best effort."""
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
    from mesh.runtime.join_hydration import GrpcKeyframeHeadSource

    doc, layouts, genesis_pub = genesis_sources(config)
    relays = [chunk.split("=", 1)[-1].strip() for chunk in str(config.get("trunk_relays", "")).split(",") if chunk.strip()]
    transport = RelayLearnerTransport(relays, run_id=str(config["run_id"]), node_id=int(config.get("producer_node_id", 900)),
                                      start=False, blocking=True, prefer_local=True)

    head_source = None
    if config.get("evl_relay"):
        head_source = GrpcKeyframeHeadSource.from_endpoint(str(config["evl_relay"]), run_id=str(config["run_id"]))
    indexer = None
    try:
        from mesh.runtime.indexer_faa_transport import FAAClient, resolve_token

        if config.get("faa_endpoint") and config.get("faa_token_file"):
            os.environ["MESH_INDEXER_FAA_TOKEN_FILE"] = str(config["faa_token_file"])
            client = FAAClient(str(config["faa_endpoint"]), token=resolve_token(), timeout_s=15)
            try:
                status, _blobs = client.call("status", dict(run_id=config["run_id"], generation=config["generation"],
                                                            node_id=int(config.get("producer_node_id", 900)),
                                                            incarnation="pack-producer", include_bundle=False))
                indexer = {"version": status.get("version"), "initialized": status.get("initialized")}
            finally:
                client.close()
    except Exception as exc:  # noqa: BLE001 - metadata only; recorded
        indexer = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    def frontier() -> int:
        return max(int(transport.head(int(p))[0]) for p in layouts)

    return {"layouts": layouts, "trunk_source": transport, "head_source": head_source, "genesis_pub": genesis_pub,
            "wire_keys": expert_keys_of(config), "indexer": indexer, "frontier": frontier}


def production_digest(flat, layout) -> str:
    from ops.a1.genesis_manifest import _digest_of

    return _digest_of(flat, layout)


def run(release, relay: str, *, once: bool = False, log=print) -> int:
    from mesh.runtime.fleet_generation import live_fleet_generation
    from mesh.runtime.trunk_syncer.install import install

    config, manifest = load_config(release, relay)
    cfg = producer_config(config, manifest)
    publisher = pp.PackPublisher(cfg, sources=lambda: production_sources(config), install_fn=install,
                                 digest_fn=production_digest, live_generation=live_fleet_generation, log=log,
                                 unit=str(config.get("unit", "")))
    if config.get('model_save'):
        original_status=publisher.status
        def combined_status():
            status=original_status()
            try:status['model_save']=json.loads(Path(config['model_save']['status_file']).read_text())
            except (OSError,ValueError):status['model_save']={}
            return status
        publisher.status=combined_status
    publisher.acquire()
    server = pp.PackServer(publisher, bind=cfg.bind, port=cfg.port).start()
    stop = {"flag": False}

    def _stop(*_args):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log("pack_producer=start " + json.dumps({"relay": relay, "run_id": cfg.run_id, "generation": cfg.generation,
                                              "url": server.url, "root": cfg.root, "refresh_s": cfg.refresh_s,
                                              "source_sha256": cfg.source_sha256}, sort_keys=True), flush=True)
    code = 0
    try:
        while not stop["flag"]:
            try:
                publisher.cycle()
            except pp.PackGenerationError as exc:
                log(f"pack_producer=STOP generation fence: {exc}", flush=True)
                code = 3
                break
            if once:
                break
            deadline = time.monotonic() + cfg.refresh_s
            while not stop["flag"] and time.monotonic() < deadline:
                publisher.heartbeat()
                time.sleep(min(15.0, max(0.0, deadline - time.monotonic())))
    finally:
        server.stop()
        publisher.release()
    return code


# --------------------------------------------------------------------------- verification


def fetch_status(url: str, *, fetch=None, timeout_s: float = 15.0) -> dict:
    fetch = fetch or pp.http_fetch
    raw = fetch(url.rstrip("/") + "/status", timeout_s=timeout_s)
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise pp.PackError("producer status is not a JSON object")
    return doc


def verify_pack_producer_service(block: dict, *, plan: dict, status: dict, now: float,
                                 expected_config_sha256: str | None = None) -> str | None:
    """Pure: None when the service block (plan['services'][x]['pack_producer'])
    is satisfied by ``status`` (the endpoint's /status document), else the
    blocking reason. Identity (source sha from the plan, config sha from
    the release manifest when the caller has it), supervision, endpoint
    and initial artifact."""
    if not isinstance(block, dict) or block.get("schema") != CONFIG_SCHEMA:
        return "pack_producer block schema mismatch"
    if not isinstance(status, dict) or status.get("schema") != pp.STATUS_SCHEMA:
        return "producer endpoint did not answer with a status document"
    identity = status.get("identity") or {}
    if status.get("run_id") != plan.get("run_id"):
        return f"producer run_id {status.get('run_id')!r} != plan {plan.get('run_id')!r}"
    if status.get("generation") != plan.get("generation"):
        return f"producer generation {status.get('generation')!r} != plan {plan.get('generation')!r}"
    if identity.get("source_sha256") != plan.get("source_sha256"):
        return "producer source identity does not match the plan"
    if expected_config_sha256 and identity.get("config_sha256") != expected_config_sha256:
        return "producer config identity does not match the sealed release"
    service = status.get("service") or {}
    if not service.get("supervised"):
        return "producer is not running under its supervisor (systemd)"
    if block.get("unit") and service.get("unit") != block.get("unit"):
        return f"producer unit {service.get('unit')!r} != sealed {block.get('unit')!r}"
    if not status.get("download_available"):
        return "producer has no downloadable artifact (initial bootstrap missing): " + str(status.get("last_error") or "")
    if block.get('model_save'):
        from ops.fleet.model_save_deploy import verify_service
        failure=verify_service(block['model_save'],plan=plan,status=status.get('model_save',{}),now=now)
        if failure:return failure
    reason = pp.admission_block_reason(status, now=now, run_id=plan.get("run_id"), generation=plan.get("generation"))
    if reason is not None:
        return reason
    return None


def plan_pack_services(plan: dict) -> dict[str, dict]:
    """{service name: pack_producer block} declared in the plan."""
    out = {}
    for name, service in (plan.get("services") or {}).items():
        block = service.get("pack_producer") if isinstance(service, dict) else None
        if isinstance(block, dict):
            out[name] = block
    return out


def verify_plan_services(plan: dict, *, fetch=None, now=None, expected_config_sha256: str | None = None) -> dict[str, str]:
    """{service name: blocking reason} for every declared producer (empty =
    release may proceed). Never raises: an unreachable endpoint blocks."""
    now = time.time() if now is None else float(now)
    problems = {}
    for name, block in plan_pack_services(plan).items():
        try:
            status = fetch_status(str(block["url"]), fetch=fetch)
        except Exception as exc:  # noqa: BLE001 - unreachable = blocked, with the reason
            problems[name] = f"endpoint unreachable: {type(exc).__name__}: {str(exc)[:120]}"
            continue
        reason = verify_pack_producer_service(block, plan=plan, status=status, now=now,
                                              expected_config_sha256=expected_config_sha256)
        if reason is not None:
            problems[name] = reason
    return problems


def pack_gate_for(plan: dict, *, fetch=None, now=None):
    """The admitter's ``pack_gate`` callable for a plan with producer
    services (None when the plan declares none): the FIRST blocking
    reason across declared producers, None when every one is current."""
    blocks = plan_pack_services(plan)
    if not blocks:
        return None

    def gate() -> str | None:
        current = time.time() if now is None else float(now())
        for name, block in blocks.items():
            try:
                status = fetch_status(str(block["url"]), fetch=fetch)
            except Exception as exc:  # noqa: BLE001
                return f"{name}:producer_unreachable:{type(exc).__name__}"
            reason = pp.admission_block_reason(status, now=current, run_id=plan.get("run_id"),
                                               generation=plan.get("generation"))
            if reason is not None:
                return f"{name}:{reason}"
        return None

    return gate


# --------------------------------------------------------------------------- host-local check / install


def check(release, relay: str, *, fetch=None, systemctl=None, now=None) -> dict:
    """Deployed identity + unit active + endpoint answering; raises on any
    failure with the reason."""
    config, manifest = load_config(release, relay)
    unit = str(config.get("unit", ""))
    run_cmd = systemctl or (lambda args: subprocess.run(["systemctl", *args], capture_output=True, text=True, timeout=15))
    active = run_cmd(["is-active", unit])
    state = (getattr(active, "stdout", "") or "").strip()
    if state != "active":
        raise RuntimeError(f"unit {unit} is {state or 'unknown'}, not active")
    url = f"http://127.0.0.1:{int(config.get('port', 9620))}"
    status = fetch_status(url, fetch=fetch)
    plan_like = {"run_id": config["run_id"], "generation": config["generation"], "source_sha256": config["source_sha256"]}
    block = {"schema": CONFIG_SCHEMA, "url": url, "unit": unit}
    if config.get("model_save"):
        block["model_save"]=config["model_save"]
        model_active=run_cmd(["is-active",config["model_save"]["unit"]])
        if (getattr(model_active,"stdout","") or "").strip()!="active":
            raise RuntimeError("model-save unit is not active")
    reason = verify_pack_producer_service(block, plan=plan_like, status=status, now=time.time() if now is None else now,
                                          expected_config_sha256=manifest["config_sha256"])
    if reason is not None:
        raise RuntimeError(reason)
    return {"ok": True, "relay": relay, "unit": unit, "url": url, "pack_id": status.get("pack_id"),
            "sequence": status.get("sequence"), "bootstrap": status.get("bootstrap"),
            "source_sha256": manifest["source_sha256"], "config_sha256": manifest["config_sha256"]}


def render_unit(config: dict, *, tree: str, template: Path | None = None) -> str:
    text = (template or UNIT_TEMPLATE).read_text()
    values = {"TREE": tree, "RELAY": config["relay"], "GENERATION": config["generation"], "ROOT": config["root"],
              "PYTHON": config.get("python", "/opt/parallax/syncer-venv/bin/python"),
              "USER": config.get("user", "parallax")}
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    if "{{" in text:
        raise ValueError("unit template has unfilled placeholders")
    return text


def install(release, relay: str, *, activate: bool = False, runner=None) -> str:
    config, manifest = load_config(release, relay)
    tree = str(Path(release).resolve().parent)
    unit_path = Path(release) / "pack_producer" / f"producer.{relay}.service"
    if not unit_path.exists():
        raise ValueError("sealed unit file absent")
    name = str(config["unit"])
    run_cmd = runner or (lambda args: subprocess.run(args, check=True, timeout=30))
    run_cmd(["sudo", "-n", "install", "-m", "0644", str(unit_path), "/etc/systemd/system/" + name])
    model_unit=config.get("model_save",{}).get("unit")
    if model_unit:
        model_path=Path(release)/"model_save"/(relay+".service")
        if not model_path.is_file():raise ValueError("sealed model-save unit absent")
        run_cmd(["sudo","-n","install","-m","0644",str(model_path),"/etc/systemd/system/"+model_unit])
        model_root=str(Path(config["model_save"]["status_file"]).parent)
        run_cmd(["sudo","-n","install","-d","-m","0755","-o",config.get("user","parallax"),"-g",config.get("user","parallax"),model_root])
    run_cmd(["sudo", "-n", "systemctl", "daemon-reload"])
    if activate:
        run_cmd(["sudo", "-n", "systemctl", "enable", "--now", name])
        if model_unit:run_cmd(["sudo","-n","systemctl","enable","--now",model_unit])
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "check", "install", "status"])
    ap.add_argument("--release", type=Path)
    ap.add_argument("--relay")
    ap.add_argument("--url")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--once", action="store_true", help="run: one cycle then exit (qualification)")
    args = ap.parse_args(argv)
    try:
        if args.action == "status":
            print(json.dumps(fetch_status(args.url), indent=2, sort_keys=True))
            return 0
        if not args.release or not args.relay:
            ap.error("--release and --relay are required")
        if args.action == "run":
            return run(args.release, args.relay, once=args.once)
        if args.action == "check":
            print(json.dumps(check(args.release, args.relay), sort_keys=True))
            return 0
        if args.action == "install":
            print(install(args.release, args.relay, activate=args.activate))
            return 0
    except (ValueError, RuntimeError, pp.PackError) as exc:
        print(f"pack_producer=REFUSED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
