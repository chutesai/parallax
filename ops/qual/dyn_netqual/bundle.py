"""Linux job bundle. The script and the ip/nft lists are data until a sealed host runs them."""

from ops.qual.dyn_netqual.topology import (
    FORWARD_CLEANUP_ID,
    cleanup_sequence,
    namespace_ids,
    route_cleanup_id,
)


def _in_netns(nsid: str, *argv: str) -> list[str]:
    return ["ip", "netns", "exec", nsid, *argv]


BUNDLE_SCRIPT = """#!/bin/sh
# T06 host-local bundle. The owner or gate runs it on an eligible CPU Linux host.
# This phase records the namespace plan and returns INCOMPLETE until that host,
# the artifact seal, and the production movers are present.
set -eu
if [ "$(uname -s)" != "Linux" ]; then
  echo "INCOMPLETE platform-refused" >&2
  exit 2
fi
if [ -z "${FIN_NETQUAL_HOST_SEAL:-}" ] || [ ! -f "${FIN_NETQUAL_HOST_SEAL}" ]; then
  echo "INCOMPLETE host-seal-absent" >&2
  exit 2
fi
if [ -z "${FIN_TOPOLOGY:-}" ] || [ -z "${FIN_TMP:-}" ]; then
  echo "INCOMPLETE topology-or-tmp-absent" >&2
  exit 2
fi
exec uv run --no-sync --extra dev python -m ops.qual.dyn_netqual.run --all \\
  --topology "$FIN_TOPOLOGY" --host-seal "$FIN_NETQUAL_HOST_SEAL" --out "$FIN_TMP/net-linux"
"""


def _cmd(cleanup_id: str, argv: list[str]) -> dict:
    return {"cleanup_id": cleanup_id, "argv": argv, "invoked": False}


def namespace_plan(doc: dict) -> dict:
    """Explicit veth, bridge, and shared-SNAT commands. ``invoked`` stays false here."""
    nat_id = next(row["id"] for row in doc["namespaces"] if row["role"] == "nat")
    commands = []
    for nsid in namespace_ids(doc):
        commands.append(_cmd(f"ns:{nsid}", ["ip", "netns", "add", nsid]))
        commands.append(_cmd(None, ["ip", "netns", "exec", nsid, "ip", "link", "set", "lo", "up"]))
    for bridge in sorted(doc["bridges"], key=lambda row: row["id"]):
        bid = bridge["id"]
        commands.append(_cmd(bridge["cleanup_id"], [
            "ip", "netns", "exec", nat_id, "ip", "link", "add", bid, "type", "bridge",
        ]))
        commands.append(_cmd(bridge["cleanup_id"], [
            "ip", "netns", "exec", nat_id, "ip", "addr", "add", bridge["address"], "dev", bid,
        ]))
        commands.append(_cmd(bridge["cleanup_id"], [
            "ip", "netns", "exec", nat_id, "ip", "link", "set", bid, "up",
        ]))
    inside = next(row for row in doc["bridges"] if row["cidr"] == doc["nat"]["inside_cidr"])
    outside_host = doc["nat"]["masquerade"]
    for veth in sorted(doc["veths"], key=lambda row: row["id"]):
        cid = veth["cleanup_id"]
        commands.append(_cmd(cid, [
            "ip", "link", "add", veth["id"], "type", "veth", "peer", "name", veth["peer"],
        ]))
        commands.append(_cmd(cid, ["ip", "link", "set", veth["id"], "netns", veth["namespace"]]))
        commands.append(_cmd(cid, ["ip", "link", "set", veth["peer"], "netns", nat_id]))
        commands.append(_cmd(cid, [
            "ip", "netns", "exec", nat_id, "ip", "link", "set", veth["peer"], "master", veth["bridge"],
        ]))
        commands.append(_cmd(cid, [
            "ip", "netns", "exec", nat_id, "ip", "link", "set", veth["peer"], "up",
        ]))
        commands.append(_cmd(cid, [
            "ip", "netns", "exec", veth["namespace"], "ip", "addr", "add", veth["address"], "dev", veth["id"],
        ]))
        commands.append(_cmd(cid, [
            "ip", "netns", "exec", veth["namespace"], "ip", "link", "set", veth["id"], "up",
        ]))
        gateway = inside["address"].split("/", 1)[0] if veth["bridge"] == inside["id"] else outside_host
        commands.append(_cmd(route_cleanup_id(doc, veth["namespace"]), _in_netns(
            veth["namespace"], "ip", "route", "add", "default", "via", gateway,
        )))
    commands.append(_cmd(FORWARD_CLEANUP_ID, _in_netns(
        nat_id, "sysctl", "-w", "net.ipv4.ip_forward=1",
    )))
    commands.append(_cmd("nat:table:nq_t06", _in_netns(
        nat_id, "nft", "add", "table", "ip", "nq_t06",
    )))
    commands.append(_cmd("nat:chain:nq_t06", _in_netns(
        nat_id, "nft", "add", "chain", "ip", "nq_t06", "postrouting",
        "{", "type", "nat", "hook", "postrouting", "priority", "100", ";", "}",
    )))
    rule = doc["nat"]["rules"][0]
    commands.append(_cmd(rule["cleanup_id"], _in_netns(
        nat_id, "nft", "add", "rule", "ip", rule["table"], rule["chain"],
        "ip", "saddr", doc["nat"]["inside_cidr"], "snat", "to", doc["nat"]["masquerade"],
    )))
    cleanup = cleanup_sequence(doc)
    return {
        "invoked": False,
        "applies_on_this_runner": False,
        "nat_namespace": nat_id,
        "nft_inside_nat_namespace": True,
        "ipv4_forward_inside_nat_namespace": True,
        "requires": ["linux", "owner-host-seal", "testenv-seal", "production-movers"],
        "commands": commands,
        "cleanup": cleanup,
    }
