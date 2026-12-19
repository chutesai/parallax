"""Production command plan. Nothing here is spawned."""

from __future__ import annotations

import typing

from ops.qual.dyn_netqual.errors import PlanRejection

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_FORBIDDEN_ARGV = (
    "sudo", "ssh", "scp", "sftp", "gcloud", "::",
    "--token", "--relay", "--corpus",
    "SinkSidecar", "ByteReplicas", "FixtureProbe",
)


def _b58(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    chars = []
    while number:
        number, rem = divmod(number, 58)
        chars.append(_B58[rem])
    pad = 0
    for byte in data:
        if byte == 0:
            pad += 1
        else:
            break
    return ("1" * pad) + "".join(reversed(chars))


def textual_multiaddr(ip: str, port: int, peer: bytes) -> str:
    return f"/ip4/{ip}/tcp/{port}/p2p/{_b58(peer)}"


def binary_multiaddr(ip: str, port: int, peer: bytes) -> bytes:
    octets = tuple(int(part) for part in ip.split("."))
    return bytes((4, *octets, 6)) + int(port).to_bytes(2, "big") + bytes((0xA5, 0x03, 0x26)) + peer


def native_accepts_bootstrap_source(text: str) -> bool:
    """True when the native parser has a match arm for the Python recipe flags."""
    return '"--bootstrap-source"' in text or '"--bootstrap-cache"' in text


def limiter_interface() -> list[str]:
    """Parameter names of the mounted shared-source limiter.

    Admission edits move the method. The contract is the live signature:
    check(node_pubkey: bytes, source_ip: str) -> RateLimitDecision.
    source_ip is the transport address, never a forwarded claim.
    """
    from mesh.runtime.backbone.dyn_handlers.ratelimit import RateLimiter, RateLimitDecision

    hints = typing.get_type_hints(RateLimiter.check)
    params = [name for name in hints if name != "return"]
    if (
        params != ["node_pubkey", "source_ip"]
        or hints["node_pubkey"] is not bytes
        or hints["source_ip"] is not str
        or hints["return"] is not RateLimitDecision
    ):
        raise PlanRejection("stale", "RateLimiter.check is not (node_pubkey: bytes, source_ip: str)")
    return params


def _scan(argv: list[str]) -> None:
    from ops.qual.relay_authority import lab_address_class

    for token in argv:
        kind = lab_address_class(token)
        if token in _FORBIDDEN_ARGV or kind in {"wildcard", "global"}:
            raise PlanRejection("refused", f"forbidden command token {token}")
        if token == "--token" or token.startswith("--token="):
            raise PlanRejection("refused", "join token on argv")


def build_commands(doc: dict, repo, authority, *, run_binding) -> dict:
    """Argv for run_backbone, node_supervisor, and native pxp2p, bound to the closure."""
    from ops.qual.dyn_netqual.topology import materialize_topology
    from ops.qual.relay_authority import ProjectionRefusal, require_relay_peers

    materialize_topology(doc)
    backbone_ports = {row["id"]: 9501 + index for index, row in enumerate(doc["relays"])}
    try:
        require_relay_peers(authority, doc["relays"], run_binding, backbone_ports)
    except ProjectionRefusal as exc:
        raise PlanRejection("refused", f"relay authority {exc.code}") from exc
    from mesh.discovery.bootstrap import DEFAULT_DEADLINE_MS, pinned, production_recipe
    from mesh.node_supervisor.seams import parse_bootstrap

    relays = {row["id"]: row for row in doc["relays"]}
    candidate = relays[doc["autonat"]["candidate"]]
    peer = bytes.fromhex(candidate["peer_id_hex"])
    binary = binary_multiaddr(candidate["listen"], candidate["port"], peer)
    if not pinned(binary, peer):
        raise PlanRejection("malformed", "relay multiaddr is not pinned")
    bootstrap = textual_multiaddr(candidate["listen"], candidate["port"], peer)
    parse_bootstrap(bootstrap)

    limiter_params = limiter_interface()
    recipe = production_recipe(
        source="seal/sources.cbor",
        cache="seal/cache.json",
        deadline_ms=DEFAULT_DEADLINE_MS,
    )
    native_path = repo / "pxp2p/src/parallax_node.rs"
    if not native_path.is_file():
        raise PlanRejection("absent", "native parser absent")
    native_text = native_path.read_text(encoding="utf-8")
    native_ok = native_accepts_bootstrap_source(native_text)
    if recipe["d8"] is not False or recipe["mac_loopback_closes_linux"] is not False:
        raise PlanRejection("refused", "bootstrap recipe")
    flags = list(recipe["flags"])
    if flags.count("--bootstrap-source") > 1 or flags.count("--bootstrap-cache") > 1:
        raise PlanRejection("refused", "repeated bootstrap flag")
    if "--bootstrap" in flags or "--rendezvous" in flags:
        raise PlanRejection("refused", "bootstrap recipe")

    backbone = []
    regions = {row["id"]: f"lab-{row['id']}" for row in doc["relays"]}
    for row in doc["relays"]:
        self_ep = f"{row['listen']}:{backbone_ports[row['id']]}"
        argv = [
            "python", "-m", "mesh.runtime.backbone.run_backbone",
            "--region", regions[row["id"]],
            "--port", str(backbone_ports[row["id"]]),
            "--self", self_ep,
            "--dyn-enable",
        ]
        for other in doc["relays"]:
            if other["id"] == row["id"]:
                continue
            argv.extend((
                "--peer",
                f"{other['listen']}:{backbone_ports[other['id']]}={regions[other['id']]}",
            ))
        _scan(argv)
        backbone.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": argv,
            "t06_evidence": False,
            "execute": False,
            "cleanup_id": f"proc:backbone:{row['id']}",
        })

    supervisors = []
    participant_pxp2p = []
    for row in doc["participants"]:
        argv = [
            "python", "-m", "mesh.node_supervisor",
            "--bootstrap", bootstrap,
            "--volume", f"seal/participants/{row['id']}",
            "--ranks", "1",
            "--status-port", str(row["status_port"]),
            "--cpu",
            "--pxp2p", "seal/bin/pxp2p",
            "--token-file", f"seal/participants/{row['id']}/join.token",
        ]
        _scan(argv)
        if "--capacity-class" in argv or "--token" in argv:
            raise PlanRejection("refused", "supervisor argv")
        supervisors.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": argv,
            "execution_profile": "cpu",
            "capacity_class": "unset",
            "execute": False,
            "cleanup_id": f"proc:supervisor:{row['id']}",
            "transport_source": row["snat_source"],
        })
        pxp = [
            "seal/bin/pxp2p",
            "--parallax-role", "participant",
            "--volume", f"seal/participants/{row['id']}",
            "--api", f"127.0.0.1:{row['api_port']}",
            "--bootstrap", bootstrap,
        ]
        _scan(pxp)
        participant_pxp2p.append({
            "id": row["id"],
            "argv": pxp,
            "root_pub_source": "seal/trust/root.pub",
            "root_pub_on_argv": False,
            "token_on_argv": False,
            "listen": False,
            "api_nat_evidence": False,
            "execute": False,
            "cleanup_id": f"proc:pxp2p:{row['id']}",
        })

    relay_sidecars = []
    relay_pxp2p = []
    for row in doc["relays"]:
        side = [
            "python", "-m", "mesh.runtime.backbone.dyn_relay.sidecar",
            "--run-dir", "seal/run",
            "--state-dir", f"seal/relays/{row['id']}",
            "--node-key", f"seal/relays/{row['id']}/node.key",
            "--listen-host", row["listen"],
            "--listen-port", str(row["port"]),
            "--pxp2p", "seal/bin/pxp2p",
            "--blob-dir", "seal/blobs",
        ]
        _scan(side)
        relay_sidecars.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": side,
            "execute": False,
            "cleanup_id": f"proc:sidecar:{row['id']}",
        })
        native = [
            "seal/bin/pxp2p",
            "--parallax-role", "relay",
            "--volume", f"seal/relays/{row['id']}",
            "--listen", f"/ip4/{row['listen']}/tcp/{row['port']}",
            "--api", "127.0.0.1:0",
            "--ready-file", f"seal/relays/{row['id']}/ready.json",
        ]
        if native_ok:
            native.extend(flags)
        _scan(native)
        if native.count("--bootstrap-source") > 1 or native.count("--bootstrap-cache") > 1:
            raise PlanRejection("refused", "repeated bootstrap flag")
        if "--bootstrap" in native and "--bootstrap-source" in native:
            raise PlanRejection("refused", "pin and source are mutually exclusive")
        relay_pxp2p.append({
            "id": row["id"],
            "argv": native,
            "api_nat_evidence": False,
            "public_listen": f"{row['listen']}:{row['port']}",
            "execute": False,
            "cleanup_id": f"proc:pxp2p:{row['id']}",
        })

    return {
        "execute": False,
        "interpreter": "python -m",
        "sealed_paths_present": False,
        "run_backbone": backbone,
        "node_supervisor": supervisors,
        "participant_pxp2p": participant_pxp2p,
        "relay_sidecar": relay_sidecars,
        "relay_pxp2p": relay_pxp2p,
        "bootstrap_multiaddr": bootstrap,
        "shared_source": {
            "transport_source": doc["nat"]["masquerade"],
            "participants": [row["id"] for row in doc["participants"]],
            "distinct_peer_ids": True,
            "limiter": "mesh.runtime.backbone.dyn_handlers.ratelimit.RateLimiter.check",
            "limiter_params": limiter_params,
            "source_is_transport_address": True,
            "loopback_qualifies": False,
            "identity_collapse_qualifies": False,
        },
        "multisource": {
            "recipe": recipe,
            "native_accepts_bootstrap_source": native_ok,
            "native_file": "pxp2p/src/parallax_node.rs",
            "current_argv_omits_recipe_flags": not native_ok,
            "required_when_native_mounts": flags,
            "scenarios": [
                {
                    "id": "bootstrap-death-cache",
                    "first_origin": "bootstrap",
                    "recovery_origin": "cache",
                    "deadline_extended": False,
                    "d8": False,
                },
                {
                    "id": "role-peer-binding",
                    "trainer_qualifies": False,
                    "wrong_peer_qualifies": False,
                    "unknown_cache_qualifies": False,
                },
            ],
        },
        "env_must_not_set": ["PARALLAX_CAPACITY_CLASS", "PARALLAX_JOIN_TOKEN"],
        "child_env": {
            "MESH_DYN_PROVIDER_STRICT": "1",
            "MESH_DYN_WRITE_EVIDENCE": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
        },
    }
