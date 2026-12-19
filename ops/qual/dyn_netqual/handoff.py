"""Owner-host handoff. This module does not allocate, SSH, or dispatch."""

from ops.qual.dyn_netqual.copyplan import contract_bounds


def owner_handoff(doc: dict, *, topology_sha256: str, topology_path=None) -> dict:
    bounds = contract_bounds()
    return {
        "schema": "dyn-netqual-handoff-v1",
        "audit": "T06",
        "audit_closure": "OPEN",
        "t06_pass": False,
        "dispatch": False,
        "ssh": False,
        "sudo": False,
        "allocate_host": False,
        "eligible_host": "owner-supplied",
        "host_requirements": dict(kernel="Linux 6.x", vcpu=8, memory_gib=32,
            free_storage_gib=40, tools=["iproute2", "nftables"],
            isolation=["user namespace", "network namespaces"],
            permissions="delegated CAP_NET_ADMIN; owner supplies host and permissions"),
        "budget": {
            "status": bounds["label"],
            "is_numeric_resource_seal": False,
            "host_cpu": bounds["host_cpu"],
            "host_memory": bounds["host_memory"],
            "host_disk": bounds["host_disk"],
            "txn_budget": bounds["txn_budget"],
            "recovery_budget": bounds["recovery_budget"],
        },
        "command": [
            "uv", "run", "--no-sync", "--extra", "dev",
            "python", "-m", "ops.qual.dyn_netqual.run", "--all",
            "--topology", str(topology_path) if topology_path else "$FIN_TOPOLOGY",
            "--host-seal", "$FIN_NETQUAL_HOST_SEAL",
            "--artifact-seal", "$FIN_NETQUAL_ARTIFACT_SEAL",
            "--evidence", "$FIN_TMP/net-linux-evidence",
            "--out", "$FIN_TMP/net-linux",
        ],
        "job": {
            "where": "local-on-eligible-cpu-linux-host",
            "isolation": "netns",
            "accelerator": "none",
            "production_host": False,
            "topology_id": doc["id"],
            "topology_sha256": topology_sha256,
        },
        "evidence": ["namespace.json", "nat.json", "probe.json", "copy.json", "cleanup.json"],
        "requires": [
            "owner CPU Linux host",
            "host seal for this topology",
            "artifact seal for package, run object, source, and pxp2p",
            "sealed resource budget from the coordinator",
            "production Q movers and the current certified head",
            "native bootstrap source, cache, and the original deadline",
        ],
        "refuses": [
            "ssh", "sudo", "gcloud", "host allocation",
            "per-namespace localhost as shared SNAT or AutoNAT",
        ],
        "requests": {
            "NET-HOST": "OPEN",
            "MULTI-LINUX": "owned here; execution OPEN",
        },
    }
