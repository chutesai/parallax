"""Inventory and planner of the deployment kit.

``load_inventory`` reads one small JSON (or YAML) file: hosts with role lists, public and private
addresses, cores, disk paths.  ``build_plan`` turns it into everything that is decided before a host is
touched: which role instance runs where, the addresses the run object will seal, the service units of
every host, the firewall rules of every host, and the command sheet of the ceremony.  ``check_plan``
judges the plan against the production rules (quorum sizes, separate voters, required keys, default
deny, learners reach only relays, gateways and distribution) and returns every refusal; nothing in this
module opens a connection or writes outside the directory it is given.

Roles of a host (a host may hold several):

``voter``      one control store voter (private network only)
``validator``  one validator identity: admission signer, ownership validator, owner map assigner
               (accepts nothing from learners)
``relay``      one or more relays (public address; learners dial these)
``gateway``    the public-parameters server and the admission coordinator (learner facing)
``home``       trunk homes and the reference worker (clients only)
``owner``      one expert owner host with its slot workers (client only)
``dist``       distribution: a corpus replica (a cache with a rolling window on the host's disk, in front of
               the origin), the export blob mirror, the learner release server (learner facing, bulk bytes)
``corpus-origin`` the ONE host that holds the training corpus and serves it to the replicas only

CO-LOCATION IS THE NORMAL CASE (design ruling of 2026-12-18: four hosts carry the fleet): a host holds many
roles. Each role group has its own unprivileged user, its own key directory, its own ports, its own unit
with a CPU set and a memory ceiling, and its own firewall rules: on one host the relay ports are open to
learners while the validator's and the voter's ports on the same host are not. What co-location must not
do is defeat a quorum: the check refuses a validator quorum that one host holds, and several voters on one
host unless the inventory says so in so many words (``voters_on_one_host``).
``ceremony``   where ``prepare`` and ``finalize`` run and the root key lives during the ceremony
"""
from __future__ import annotations

import ipaddress
import json
import re
from pathlib import Path
from typing import Any

INVENTORY_SCHEMA = "fine3-fleet-inventory:1"
PLAN_SCHEMA = "fine3-fleet-plan:1"

ROLES = ("voter", "store-standby", "validator", "relay", "gateway", "home", "owner", "dist", "corpus-origin", "ceremony")
LEARNER_FACING_ROLES = ("relay", "gateway", "dist")
WORLD = "0.0.0.0/0"

# The four-host layout (unpublished engineering notes; rulings 1 and 3 with the fit lane's second approval): 8 expert owner slots
# a host (32 sealed on four hosts; a slot holds 60 experts of the launch shape), and one trunk fragment a home
# process (the launch shapes have 24 fragments: 6 home processes a host) with four decode workers.
OWNER_SLOTS_PER_HOST = 8
# The admission cap the ceremony seals (open_admission.max_nodes; inventory key `max_nodes`). A production run
# with a cap above 16 must seal legacy_trunk_home.signed_terms (ruling 1 with the terms lane's approval), and a
# run that seals it needs a term signer beside every validator, started before the trunk homes. THIS KIT PLANS
# NO TERM SIGNER UNIT: its default cap is therefore the largest a production run may seal without the key, and
# a production plan with a larger cap is refused before a host is touched (`check_plan`).
MAX_NODES_WITHOUT_SIGNED_TERMS = 16
TRUNK_FRAGMENTS = 24
HOME_DECODE_WORKERS = 4

DEFAULT_PORTS = {
    "voter_client": 2379, "voter_peer": 2380, "voter_metrics": 2381,
    "standby_client": 2479, "standby_peer": 2480, "standby_metrics": 2481,
    "relay_backbone": 7400, "relay_discovery": 7401,      # + 2 x slot for a second relay of one host
    "public_params": 9720, "admission_coordinator": 9710,
    "admission_signer": 9701, "relay_validator": 9702, "home_map_validator": 9703,
    "term_signer": 9731,
    "canon_origin": 9600, "canon_replica": 9601, "blob_mirror": 9651, "release": 9730,
    "home_status": 9800,                                   # + home index; loopback only
    "owner_state": 9820,                                   # an owner host's receiver of other owner hosts' slot state
    "ssh": 22,
}

# Socket buffer maximums for owner hosts (unpublished engineering notes 7.2 & 7.4; design ruling addendum I):
# 32 MiB lets a 1 Gbit/s 230 ms link saturate ~125 MB/s (13 GiB first copy in ~1.9 min instead of ~8.9 min).
OWNER_SOCKET_BUFFER_MAX = 33554432
OWNER_TCP_RMEM = "4096 1048576 33554432"
OWNER_TCP_WMEM = "4096 1048576 33554432"
DEFAULT_OWNER_COMPACTION = {
    "bank_memory": "mapped",
    "replica_compactors": 2,
    "replica_compact_records": 32,
    "replica_compact_nice": 10,
    "degraded_compactors": 1,
    "degraded_compact_records": 64,
    "degraded_compact_nice": 15,
}

# open files: the admission services of a production run refuse to start under 8192
# (mesh/control/production_policy.py ADMISSION_MIN_OPEN_FILES); relays hold one connection a learner
NOFILE = 65536
# connection tracking: a table of 262,144 entries filled on the shared proof host and dropped the first packet of
# new connections for every process (the design record, "ds: connection tracking table"); closed entries stay 120 s
CONNTRACK_MAX = {"relay": 2097152, "gateway": 1048576, "dist": 1048576, "default": 262144}
# owner-host socket buffer ceiling (design ruling item I, unpublished engineering notes 7.2): 32 MiB exceeds the 29 MB
# bandwidth-delay product on a 1 Gbit/s, 230 ms link so a mature slot's first copy finishes in ~2 min instead of ~9 min.
OWNER_SOCKET_BUF_BYTES = 33554432

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")


class InventoryError(ValueError):
    pass


def _ip(value: Any, what: str) -> str:
    try:
        return str(ipaddress.ip_address(str(value).strip()))
    except ValueError:
        raise InventoryError(f"{what}: {value!r} is not an IP address") from None


def load_inventory(path: Path | str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except ImportError:
            raise InventoryError("a YAML inventory needs the PyYAML package; write the inventory as JSON") from None
        doc = yaml.safe_load(text)
    else:
        doc = json.loads(text)
    return normalize_inventory(doc)


def _normalize_small_cohort_ref(raw: Any) -> dict[str, Any] | None:
    if raw is None or raw is False:
        return None
    if raw is True:
        return {
            "enabled": True,
            "max_cohort": 10,
            "min_cosine_ppm": 200_000,
            "timeout_ms": 60_000,
            "workers": 2,
            "threads": 2,
            "max_replay_steps": 0,
        }
    if not isinstance(raw, dict):
        raise InventoryError("small_cohort_reference must be a boolean or mapping")
    if raw.get("enabled") is False:
        return None
    return {
        "enabled": True,
        "max_cohort": int(raw.get("max_cohort", 10)),
        "min_cosine_ppm": int(raw.get("min_cosine_ppm", 200_000)),
        "timeout_ms": int(raw.get("timeout_ms", 60_000)),
        "workers": max(1, int(raw.get("workers", 2))),
        "threads": max(1, int(raw.get("threads", 2))),
        "max_replay_steps": max(0, int(raw.get("max_replay_steps", 0))),
    }


def normalize_inventory(doc: Any) -> dict:
    """The inventory with defaults filled in; refuses what cannot be planned at all (shape errors).
    Whether the fleet is ALLOWED is ``check_plan``'s question, not this function's."""
    if not isinstance(doc, dict) or doc.get("schema") != INVENTORY_SCHEMA:
        raise InventoryError(f"the inventory must be a mapping with schema {INVENTORY_SCHEMA!r}")
    run = str(doc.get("run_name") or "").strip()
    if not _NAME.fullmatch(run):
        raise InventoryError("run_name: lower case letters, digits and '-' only")
    known = {"schema", "run_name", "shape", "production", "private_cidrs", "mgmt_cidrs", "service_user", "paths",
             "ports", "validator_quorum", "operator_keys", "hosts", "trunk_homes", "owner_slots", "python",
             "admission", "notes", "voters_on_one_host", "limits", "corpus", "max_nodes", "mobility",
             "private_path_nat", "relays_replaced", "owner_state_per_host", "alarms", "relay_cert_renewal",
             "signed_terms", "control_relay_placement", "voter_hostnames", "standby_hostname", "store_recovery",
             "blackout_reentry", "wide_area", "t_hb_max_ms", "outage_heads_resume", "checkpoint_free",
             "relay_workers", "admission_tls", "owner_compaction",
             "control_member_cert_renewal", "head_signer_replacement", "store_role_auth",
             "small_cohort_reference"}
    extra = sorted(set(doc) - known)
    if extra:
        raise InventoryError(f"unknown inventory keys {extra} (known: {sorted(known)})")
    max_nodes = int(doc.get("max_nodes") or MAX_NODES_WITHOUT_SIGNED_TERMS)
    signed_terms = bool(doc.get("signed_terms")) if "signed_terms" in doc else (max_nodes > MAX_NODES_WITHOUT_SIGNED_TERMS)
    comp = {**DEFAULT_OWNER_COMPACTION, **dict(doc.get("owner_compaction") or {})}
    inv: dict[str, Any] = {
        "schema": INVENTORY_SCHEMA, "run_name": run, "shape": str(doc.get("shape") or "fine3_p20_e96_k10_f7168"),
        "production": bool(doc.get("production", True)),
        "private_cidrs": [str(ipaddress.ip_network(c)) for c in (doc.get("private_cidrs") or [])],
        "mgmt_cidrs": [str(ipaddress.ip_network(c)) for c in (doc.get("mgmt_cidrs") or [])],
        "service_user": str(doc.get("service_user") or "mesh"),
        "validator_quorum": int(doc.get("validator_quorum") or 0),
        "operator_keys": dict(doc.get("operator_keys") or {}),
        "trunk_homes": int(doc.get("trunk_homes") or 0), "owner_slots": int(doc.get("owner_slots") or 0),
        "max_nodes": max_nodes,
        "signed_terms": signed_terms,
        "control_relay_placement": str(doc.get("control_relay_placement") or ""),
        "voter_hostnames": [str(x).strip() for x in (doc.get("voter_hostnames") or []) if str(x).strip()],
        "standby_hostname": str(doc.get("standby_hostname") or "").strip(),
        "store_recovery": dict(doc.get("store_recovery") or {}) if doc.get("store_recovery") is not None else {},
        "blackout_reentry": dict(doc.get("blackout_reentry") or {}) if doc.get("blackout_reentry") is not None else {},
        "wide_area": dict(doc.get("wide_area") or {}) if doc.get("wide_area") is not None else {},
        "t_hb_max_ms": int(doc.get("t_hb_max_ms") or 0),
        "outage_heads_resume": bool(doc.get("outage_heads_resume", False)),
        "checkpoint_free": bool(doc.get("checkpoint_free", False)),
        "relay_workers": int(doc.get("relay_workers") or 0),
        "admission_tls": bool(doc.get("admission_tls", True)),
        "admission_tls_explicit_false": ("admission_tls" in doc and doc.get("admission_tls") is False),
        "owner_compaction": comp,
        "python": dict(doc.get("python") or {"mode": "uv"}),
        "admission": dict(doc.get("admission") or {}),
        "alarms": dict(doc.get("alarms") or {}),
        "voters_on_one_host": bool(doc.get("voters_on_one_host", False)),
        # the kernel of every trusted host sends what is addressed to a PUBLIC address of the fleet to that host's
        # private address (private_path_rules). false: no such rule is written (the firewall file is as before)
        "private_path_nat": bool(doc.get("private_path_nat", True)),
        # host mobility (a lost host's relay, home and validator can be replaced during the run): the plan starts
        # the relay membership validators and the ceremony seals the keys of MOBILITY_KEYS. Default: on for a proof
        # run, off for a production run (the check refuses it there while the tree holds a needed key PROOF-ONLY).
        "mobility": bool(doc.get("mobility", not bool(doc.get("production", True)))),
        # "accepted": the operator accepts that every owner host keeps its slots' journals on its own disk (no
        # paths.owner_state_shared): the loss of an owner host then loses the training of its slots' experts.
        # "replicated": the run seals owner state replication (MESH_EVL_OWNER_HOST_REPLICA): the plan opens the
        # owner state port between owner hosts. The plan is made before the run object exists; an owner host of
        # a run that seals the key is started with its listener by the sealed run object, not by this word.
        "owner_state_per_host": str(doc.get("owner_state_per_host") or ""),
        # written by `fleetctl replace-host`, never by hand: relay index -> the NEW relay key that took the place of
        # a lost relay of the ceremony (same addresses, same seat)
        "relays_replaced": {str(int(k)): dict(v) for k, v in (doc.get("relays_replaced") or {}).items()},
        "limits": dict(doc.get("limits") or {}), "corpus": dict(doc.get("corpus") or {}),
        # renewal of the role certificate of every relay that is not a control member (fleet/relay_renew.py): true, or
        # {"interval_s": 60, "due_fraction": 0.33}. Absent or false: no such unit, nothing changes
        "relay_cert_renewal": (dict(doc["relay_cert_renewal"]) if isinstance(doc.get("relay_cert_renewal"), dict)
                               else bool(doc.get("relay_cert_renewal", False))),
        "control_member_cert_renewal": bool(doc.get("control_member_cert_renewal", False)),
        "head_signer_replacement": bool(doc.get("head_signer_replacement", False)),
        "store_role_auth": bool(doc.get("store_role_auth", False)),
        "small_cohort_reference": _normalize_small_cohort_ref(doc.get("small_cohort_reference")),
        "ports": {**DEFAULT_PORTS, **{k: int(v) for k, v in (doc.get("ports") or {}).items()}},
    }
    bad = sorted(set(inv["ports"]) - set(DEFAULT_PORTS))
    if bad:
        raise InventoryError(f"unknown port names {bad}")
    paths = dict(doc.get("paths") or {})
    prefix = str(paths.get("prefix") or "").rstrip("/")
    inv["paths"] = {"prefix": prefix, "opt": str(paths.get("opt") or "/opt/mesh"),
                    "etc": str(paths.get("etc") or "/etc/mesh"), "var": str(paths.get("var") or "/var/lib/mesh"),
                    "units": str(paths.get("units") or "/etc/systemd/system"),
                    # storage EVERY owner host mounts at this path (the owner host's contract for --state-dir: a slot
                    # taken over by another host goes on from the previous holder's journal). Absolute, as given.
                    "owner_state_shared": str(paths.get("owner_state_shared") or "").rstrip("/")}
    hosts = doc.get("hosts")
    if not isinstance(hosts, list) or not hosts:
        raise InventoryError("hosts: a non-empty list is required")
    out, seen = [], set()
    for i, h in enumerate(hosts):
        if not isinstance(h, dict):
            raise InventoryError(f"hosts[{i}] is not a mapping")
        name = str(h.get("name") or "").strip()
        if not _NAME.fullmatch(name) or name in seen:
            raise InventoryError(f"hosts[{i}].name {name!r}: missing, malformed or used twice")
        seen.add(name)
        relay_b = {"name", "roles", "public_addr", "private_addr", "public_on_nic", "arch", "cores", "memory_gib",
              "data_dir", "ssh", "ssh_port", "region", "relay_slots", "home_slots", "voter_slots", "validator_id",
              "python_bin", "validator_rotated_in"}
        if set(h) - relay_b:
            raise InventoryError(f"host {name}: unknown keys {sorted(set(h) - relay_b)}")
        roles = list(h.get("roles") or [])
        if not roles or any(r not in ROLES for r in roles) or len(set(roles)) != len(roles):
            raise InventoryError(f"host {name}: roles must be a non-empty list without repeats from {ROLES}")
        pub = _ip(h["public_addr"], f"host {name} public_addr") if h.get("public_addr") else ""
        priv = _ip(h["private_addr"], f"host {name} private_addr") if h.get("private_addr") else ""
        if not pub and not priv:
            raise InventoryError(f"host {name}: needs public_addr or private_addr")
        arch = str(h.get("arch") or "x86_64")
        if arch not in ("x86_64", "aarch64"):
            raise InventoryError(f"host {name}: arch must be x86_64 or aarch64")
        out.append({
            "name": name, "roles": roles, "public_addr": pub, "private_addr": priv,
            # False: the public address is translated to the private one in front of the host (most clouds), so a
            # service bound to the private address answers both. True: the public address is on the host itself.
            "public_on_nic": bool(h.get("public_on_nic", False)),
            "arch": arch, "cores": int(h.get("cores") or 0), "memory_gib": int(h.get("memory_gib") or 0),
            "data_dir": str(h.get("data_dir") or "").rstrip("/"),
            "ssh": str(h.get("ssh") or ""), "ssh_port": int(h.get("ssh_port") or 22),
            "region": str(h.get("region") or "r0"),
            "relay_slots": int(h.get("relay_slots") or (1 if "relay" in roles else 0)),
            "home_slots": int(h.get("home_slots") or 0),
            "voter_slots": int(h.get("voter_slots") or (1 if "voter" in roles else 0)),
            "validator_id": str(h.get("validator_id") or ""),
            # written by `fleetctl replace-host`: this host's validator key was made during the run and rotated in
            "validator_rotated_in": bool(h.get("validator_rotated_in", False)),
            "python_bin": str(h.get("python_bin") or ""),
        })
    inv["hosts"] = out
    return inv


# ------------------------------------------------------------------------------------------------- the plan
def paths_of(inv: dict) -> dict:
    """Every path of a host. ``prefix`` is empty on a real host; a rehearsal on one machine gives every "host"
    its own tree mounted at the same prefix, so that the paths below are the same strings on every host
    (the ceremony writes absolute paths into the work tree)."""
    p, run = inv["paths"], inv["run_name"]
    pre = p["prefix"]
    opt, etc, var = f"{pre}{p['opt']}/{run}", f"{pre}{p['etc']}/{run}", f"{pre}{p['var']}/{run}"
    return {
        "prefix": pre, "opt": opt, "etc": etc, "var": var, "units": f"{pre}{p['units']}",
        "release": f"{opt}/release", "releases": f"{opt}/releases", "venv": f"{opt}/venv",
        "python": f"{opt}/venv/bin/python", "bin": f"{opt}/bin", "pxp2p": f"{opt}/bin/pxp2p", "etcd": f"{opt}/bin/etcd",
        "work": f"{var}/work", "keys": f"{var}/keys", "state": f"{var}/state", "log": f"{var}/log",
        "pin_dir": f"{etc}/pins", "root_pin": f"{etc}/pins/root.pub", "plan": f"{etc}/plan.json",
        "host_env": f"{etc}/host.env", "firewall": f"{etc}/firewall.v4", "serve": f"{var}/serve",
        "owner_state": p.get("owner_state_shared") or f"{var}/state/owner_state",
        "owner_state_shared": p.get("owner_state_shared") or "",
    }


def _addr(h: dict, *, private: bool) -> str:
    """The address a trusted peer (private=True) or a learner (private=False) uses for this host."""
    if private:
        return h["private_addr"] or h["public_addr"]
    return h["public_addr"] or h["private_addr"]


def _bind(h: dict) -> str:
    """The address a relay binds: the private one when the public address is translated in front of the host."""
    if h["public_addr"] and h["private_addr"] and not h["public_on_nic"]:
        return h["private_addr"]
    return h["public_addr"] or h["private_addr"]


def build_plan(inv: dict) -> dict:
    P = inv["ports"]
    hosts = {h["name"]: h for h in inv["hosts"]}
    by_role = {r: [h for h in inv["hosts"] if r in h["roles"]] for r in ROLES}
    paths = paths_of(inv)
    run = inv["run_name"]

    voters = []
    v_names = list(inv.get("voter_hostnames") or [])
    for h in by_role["voter"]:
        a = _addr(h, private=True)
        for slot in range(max(1, h["voter_slots"])):
            i = len(voters)
            host_label = v_names[i] if i < len(v_names) else a
            voters.append({"index": i, "name": f"v{i}", "host": h["name"], "address": a,
                           "hostname": v_names[i] if i < len(v_names) else "",
                           "slot": slot,
                           "client_port": P["voter_client"] + 10 * slot, "peer_port": P["voter_peer"] + 10 * slot,
                           "client_url": f"https://{host_label}:{P['voter_client'] + 10 * slot}",
                           "peer_url": f"https://{host_label}:{P['voter_peer'] + 10 * slot}",
                           "metrics_url": f"http://127.0.0.1:{P['voter_metrics'] + 10 * slot}"})
    standby_hosts = by_role["store-standby"]
    standby_store = None
    if standby_hosts:
        sh = standby_hosts[0]
        sa = _addr(sh, private=True)
        shost = inv.get("standby_hostname") or sa
        standby_store = {
            "name": "standby-0", "host": sh["name"], "address": sa,
            "hostname": inv.get("standby_hostname") or "",
            "client_port": P["standby_client"], "peer_port": P["standby_peer"],
            "client_url": f"https://{shost}:{P['standby_client']}",
            "peer_url": f"https://{shost}:{P['standby_peer']}",
            "metrics_url": f"http://127.0.0.1:{P['standby_metrics']}",
        }
    adm_scheme = "https" if inv.get("admission_tls", True) else "http"
    validators = []
    for i, h in enumerate(by_role["validator"]):
        vid = h["validator_id"] or f"val-{i:02d}"
        a = _addr(h, private=True)
        validators.append({"id": vid, "index": i, "host": h["name"], "address": a,
                           # a validator rotated in during the run is not in the SEALED set: the tree's ownership
                           # validator and relay membership validator read the sealed set and would refuse to start
                           # (unpublished engineering notes section 1 item 3), and so does the owner map assigner
                           # ("not_a_sealed_validator", seen in rehearsal r5); it signs admissions
                           **({"rotated_in": True} if h.get("validator_rotated_in") else {}),
                           "signer_url": f"{adm_scheme}://{a}:{P['admission_signer']}",
                           "term_signer_url": f"http://{a}:{P['term_signer']}",
                           "relay_validator": f"{a}:{P['relay_validator']}"})
    relays = []
    relay_hosts_list = by_role["relay"]
    placement = inv.get("control_relay_placement") or (
        "stripe" if (inv.get("voters_on_one_host") and len(relay_hosts_list) >= 3) else "host_order"
    )
    if placement == "stripe" and relay_hosts_list:
        max_slots = max(max(1, h["relay_slots"]) for h in relay_hosts_list)
        ordered_relay_slots = [
            (h, slot)
            for slot in range(max_slots)
            for h in relay_hosts_list
            if slot < max(1, h["relay_slots"])
        ]
    else:
        ordered_relay_slots = [
            (h, slot)
            for h in relay_hosts_list
            for slot in range(max(1, h["relay_slots"]))
        ]
    for h, slot in ordered_relay_slots:
        i = len(relays)
        # the relay's region label is its alias in the trunk home map: it must be unique per relay (two relays
        # labelled r0 made `finalize` stop with "inconsistent relay alias r0"); the host's own region is its site
        relays.append({"index": i, "host": h["name"], "slot": slot, "region": f"r{i}", "site": h["region"],
                       "is_control": i < len(voters) if voters else i < 3,
                       **({"runtime": True, **inv["relays_replaced"][str(i)]} if str(i) in (inv.get("relays_replaced") or {}) else {}),
                       "public_ip": _addr(h, private=False), "private_ip": _bind(h),
                       "trusted_ip": _addr(h, private=True),
                       "backbone_port": P["relay_backbone"] + 2 * slot,
                       # a relay key admitted in a lost relay's place listens with its sidecar on ANOTHER port
                       # (replace.py: the root-signed bootstrap list names the lost key at the ceremony's port)
                       "discovery_port": int((inv.get("relays_replaced") or {}).get(str(i), {}).get("discovery_port")
                                             or P["relay_discovery"] + 2 * slot)})
    gateways = []
    for h in by_role["gateway"]:
        pub = _addr(h, private=False)
        gateways.append({"host": h["name"], "params_url": f"https://{pub}:{P['public_params']}",
                         "admission_url": f"{adm_scheme}://{pub}:{P['admission_coordinator']}", "public_ip": pub})
    # One fragment a home process (ruling 3 with the fit lane's second approval): an inventory that names neither
    # trunk_homes nor home_slots gets one home for each fragment of the shape, spread over the home hosts.
    n_homes = inv["trunk_homes"] or sum(h["home_slots"] for h in by_role["home"]) or TRUNK_FRAGMENTS
    homes: list[dict] = []
    hh = by_role["home"]
    if hh:
        slots = [h["home_slots"] for h in hh]
        if not any(slots):
            slots = [n_homes // len(hh) + (1 if i < n_homes % len(hh) else 0) for i in range(len(hh))]
        for h, n in zip(hh, slots):
            for _ in range(n):
                i = len(homes)
                homes.append({"home_index": i, "host": h["name"], "status_port": P["home_status"] + i})
    owners = [{"index": i, "host": h["name"]} for i, h in enumerate(by_role["owner"])]
    dist = []
    for h in by_role["corpus-origin"][:1]:
        a = _addr(h, private=True)
        dist.append({"index": 0, "host": h["name"], "kind": "origin", "public_ip": "", "canon_port": P["canon_origin"],
                     "canon_url": f"https://{a}:{P['canon_origin']}", "trusted_canon_url": f"https://{a}:{P['canon_origin']}",
                     "mirror_url": "", "release_url": ""})
    for h in by_role["dist"]:
        i = len(dist)
        pub = _addr(h, private=False)
        kind = "replica"
        port = P["canon_replica"]
        dist.append({"index": i, "host": h["name"], "kind": kind, "public_ip": pub,
                     "canon_url": f"https://{pub}:{port}", "canon_port": port,
                     "trusted_canon_url": f"https://{_addr(h, private=True)}:{port}",
                     "mirror_url": f"http://{pub}:{P['blob_mirror']}", "release_url": f"http://{pub}:{P['release']}"})
    ceremony = by_role["ceremony"][0]["name"] if by_role["ceremony"] else ""

    # one translation table for every trusted process that dials a relay: the sealed (public) address of each
    # relay is dialled at its private address (MESH_BACKBONE_DIAL_MAP, a host-local network binding)
    dial_map = ",".join(f"{r['public_ip']}:{r['backbone_port']}={r['trusted_ip']}:{r['backbone_port']}"
                        for r in relays if r["public_ip"] != r["trusted_ip"])
    san = ["127.0.0.1"]
    for h in inv["hosts"]:
        for a in (h["public_addr"], h["private_addr"]):
            if a and a not in san:
                san.append(a)
    for v in voters:
        if v.get("hostname") and v["hostname"] not in san:
            san.append(v["hostname"])
    if standby_store and standby_store.get("hostname") and standby_store["hostname"] not in san:
        san.append(standby_store["hostname"])

    store_recovery = None
    if standby_store is not None or inv.get("store_recovery"):
        sr_in = dict(inv.get("store_recovery") or {})
        standby_urls = list(sr_in.get("standby_peer_urls") or ([standby_store["peer_url"]] if standby_store else []))
        store_recovery = {
            "v": 1,
            **({"standby_peer_urls": standby_urls} if standby_urls else {}),
            "max_lost_heads": int(sr_in.get("max_lost_heads", 2)),
        }

    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA, "run_name": run, "shape": inv["shape"], "production": inv["production"],
        "service_user": inv["service_user"], "paths": paths, "ports": P,
        "private_cidrs": inv["private_cidrs"], "mgmt_cidrs": inv["mgmt_cidrs"],
        "validator_quorum": inv["validator_quorum"] or (len(validators) // 2 + 1 if validators else 0),
        "operator_keys": inv["operator_keys"], "python": inv["python"], "admission": inv["admission"],
        "alarms": dict(inv.get("alarms") or {}),      # webhook_url, interval_s of the watcher units (fleet/opsglue.py)
        "owner_slots": inv["owner_slots"] or (OWNER_SLOTS_PER_HOST * len(by_role["owner"])) or 4,
        "max_nodes": int(inv.get("max_nodes") or MAX_NODES_WITHOUT_SIGNED_TERMS),
        "signed_terms": bool(inv.get("signed_terms", False)),
        "control_relay_placement": placement,
        "trunk_homes": n_homes,
        "voters_on_one_host": inv["voters_on_one_host"], "limits": inv["limits"], "corpus": inv["corpus"],
        "standby_store": standby_store,
        "standby_store_count": len(standby_hosts),
        "store_recovery": store_recovery,
        "blackout_reentry": dict(inv.get("blackout_reentry") or {}) or None,
        "wide_area": dict(inv.get("wide_area") or {}) or None,
        "t_hb_max_ms": int(inv.get("t_hb_max_ms") or 0),
        "outage_heads_resume": bool(inv.get("outage_heads_resume", False)),
        "checkpoint_free": bool(inv.get("checkpoint_free", False)),
        "relay_workers": int(inv.get("relay_workers") or 0),
        "admission_tls": bool(inv.get("admission_tls", True)),
        "admission_tls_explicit_false": bool(inv.get("admission_tls_explicit_false", False)),
        "owner_compaction": dict(inv.get("owner_compaction") or DEFAULT_OWNER_COMPACTION),
        "mobility": bool(inv.get("mobility", False)),
        **({"relay_cert_renewal": inv["relay_cert_renewal"]} if inv.get("relay_cert_renewal") else {}),
        **({"control_member_cert_renewal": True} if inv.get("control_member_cert_renewal") else {}),
        **({"head_signer_replacement": True} if inv.get("head_signer_replacement") else {}),
        **({"store_role_auth": True} if inv.get("store_role_auth") else {}),
        **({"small_cohort_reference": inv["small_cohort_reference"]}
           if isinstance(inv.get("small_cohort_reference"), dict) and inv["small_cohort_reference"].get("enabled")
           else {}),
        "owner_state_per_host": inv.get("owner_state_per_host", ""),
        "private_path_nat": bool(inv.get("private_path_nat", True)),
        "service_group": "mesh", "users": sorted({f"mesh-{g}" for g in ROLE_GROUP.values()}),
        "corpus_origins": len(by_role["corpus-origin"]),
        "voters": voters, "validators": validators, "relays": relays, "gateways": gateways, "homes": homes,
        "owners": owners, "dist": dist, "ceremony": ceremony,
        "sealed": {
            "relay_hosts": [r["public_ip"] for r in relays],
            "relay_specs": [{"public_ip": r["public_ip"], "private_ip": r["private_ip"], "region": r["region"],
                             "discovery_port": r["discovery_port"], "backbone_port": r["backbone_port"],
                             "host_name": r["host"], "work_dir": paths["work"]} for r in relays],
            "trunk_home_specs": [{"home_index": h["home_index"], "status_port": h["status_port"],
                                  "host_name": h["host"]} for h in homes],
            # learners are given the replicas; the origin serves the replicas only
            "block_server_urls": [d["canon_url"] for d in dist if d["kind"] == "replica"],
            "tls_san_ips": san,
            "initial_cluster": ",".join(f"{v['name']}={v['peer_url']}" for v in voters),
            "etcd_endpoints": [v["client_url"] for v in voters],
            "admission_url": gateways[0]["admission_url"] if gateways else "",
            "params_urls": [g["params_url"] for g in gateways],
        },
        "dial_map": dial_map,
        "hosts": {},
    }
    for h in inv["hosts"]:
        plan["hosts"][h["name"]] = {
            **{k: h[k] for k in ("name", "roles", "public_addr", "private_addr", "public_on_nic", "arch", "cores",
                                 "memory_gib", "data_dir", "ssh", "ssh_port", "region", "python_bin")},
            "units": _units_of(plan, h), "firewall": [],
            "sysctl": _sysctl_of(h, owner_replicated=(inv.get("owner_state_per_host") == OWNER_STATE_REPLICATED)),
        }
        _resources(plan, plan["hosts"][h["name"]])
        plan["hosts"][h["name"]]["dirs"] = _dirs_of(plan, plan["hosts"][h["name"]])
    for name in plan["hosts"]:
        plan["hosts"][name]["firewall"] = firewall_rules(plan, name)
    for name in plan["hosts"]:
        plan["hosts"][name]["private_path"] = private_path(plan, name)
    return plan


def _sysctl_of(h: dict, *, owner_replicated: bool = False) -> dict:
    ct = max(CONNTRACK_MAX.get(r, CONNTRACK_MAX["default"]) for r in h["roles"])
    sc: dict[str, Any] = {
        "net.netfilter.nf_conntrack_max": ct,
        "net.core.somaxconn": 4096,
        "fs.file-max": 2097152,
        "net.ipv4.tcp_max_syn_backlog": 8192,
    }
    if "owner" in h["roles"] or owner_replicated and "owner" in h["roles"]:
        sc["net.core.rmem_max"] = OWNER_SOCKET_BUF_BYTES
        sc["net.core.wmem_max"] = OWNER_SOCKET_BUF_BYTES
        sc["net.ipv4.tcp_rmem"] = f"4096 87380 {OWNER_SOCKET_BUF_BYTES}"
        sc["net.ipv4.tcp_wmem"] = f"4096 65536 {OWNER_SOCKET_BUF_BYTES}"
    return sc


# ------------------------------------------------------------------------------------------------- units
# Restart rules, from the tree's own supervision rules:
#   relay     a relay that is alive without its authority ends itself (exit 3, RELAY_AUTHORITY_LOST_EXIT) and MUST be
#             started again; the launcher's own supervisor does that and re-enters a stale head at most once per
#             600 s; the unit restarts the launcher itself, always, without a start limit.
#   home      started again after a crash from its durable state (--resume auto). A fragment the circuit breaker
#             halted stays halted across the restart only when the run seals the operator key; `home-guard`
#             (ExecStartPre) refuses the start (exit 78, never retried) when the home's own log shows a halt and
#             the run seals no such key, so that a restart never reopens a halted fragment.
#   voter     always; a voter with a data directory rejoins its cluster.
#   the rest  always.
UNIT_TABLE = {
    # kind: (restart, restart_sec, needs)
    "voter": ("always", 2, ()),
    "store-standby": ("always", 2, ()),
    "relay": ("always", 5, ()),
    "public-params": ("always", 3, ()),
    "admission-coordinator": ("always", 3, ()),
    "admission-signer": ("always", 3, ()),
    "term-signer": ("always", 3, ()),
    "ownership-validator": ("always", 3, ()),
    "owner-assigner": ("always", 3, ()),
    # mobility only: the validator's vote on relay membership (a new relay key is probed and admitted by a quorum)
    "relay-validator": ("always", 3, ()),
    "home": ("on-failure", 10, ()),
    "reference-worker": ("always", 3, ()),
    "owner-host": ("always", 5, ()),
    "canon-origin": ("always", 3, ()),
    "canon-replica": ("always", 3, ()),
    # the operations lane's alarms watcher, on every host, on that host's own signals (fleet/opsglue.py)
    "ops-watch": ("always", 10, ()),
    # inventory relay_cert_renewal only: the per-host timer that installs a relay's next role certificate (fleet/relay_renew.py)
    "relay-renew": ("always", 20, ()),
    "blob-mirror": ("always", 3, ()),
    "release-server": ("always", 3, ()),
}
HOME_GUARD_EXIT = 78

# the user a unit runs as: one per role group, so that a role's keys are readable by that role only
ROLE_GROUP = {
    "voter": "voter", "store-standby": "voter", "relay": "relay", "public-params": "relay",
    "admission-coordinator": "gateway",
    "admission-signer": "validator", "term-signer": "validator",
    "ownership-validator": "validator", "owner-assigner": "validator",
    "relay-validator": "validator",
    "home": "home", "reference-worker": "home", "owner-host": "owner",
    "canon-origin": "dist", "canon-replica": "dist", "blob-mirror": "dist", "release-server": "dist",
    "ops-watch": "watch", "relay-renew": "relay",
}
# memory ceilings (MemoryMax, GiB) of one unit. DEFAULTS, NOT MEASURED AT LAUNCH SHAPE: the hardware runs gave
# 3 GiB to the corpus origin and 1.5 GiB to a replica; the rest are generous guesses that only stop one role
# from taking the whole host. A fraction is of the host's memory. Override per kind in the inventory:
# "limits": {"home": {"memory_gib": 48, "cpu_quota_pct": 800}}.
MEMORY_GIB = {"voter": 8, "store-standby": 8, "relay": 8, "public-params": 1, "admission-coordinator": 2,
              "admission-signer": 2, "term-signer": 2,
              "ownership-validator": 4, "owner-assigner": 2, "relay-validator": 2, "home": 0.30, "reference-worker": 8, "owner-host": 0.20,
              "canon-origin": 4, "canon-replica": 4, "blob-mirror": 2, "release-server": 1, "ops-watch": 1, "relay-renew": 1}


def _resources(plan: dict, h: dict) -> None:
    """A CPU set and a memory ceiling for every unit of one host, so that a home's publish cannot starve the
    relays beside it: each relay gets one core of its own (from the top), each voter two (from the bottom, after
    core 0, which stays with the system), and everything else shares the cores in between."""
    cores = int(h.get("cores") or 0)
    relays = [u for u in h["units"] if u["kind"] == "relay"]
    voters = [u for u in h["units"] if u["kind"] == "voter"]
    need = 1 + 2 * len(voters) + len(relays) + 2
    pinned = cores >= need
    nxt_low, nxt_high = 1, cores - 1
    for u in h["units"]:
        lim = dict((plan.get("limits") or {}).get(u["kind"]) or {})
        m = lim.get("memory_gib", MEMORY_GIB.get(u["kind"], 4))
        if isinstance(m, float) and m < 1:
            m = int(m * int(h.get("memory_gib") or 0))
        u["user"] = f"mesh-{ROLE_GROUP[u['kind']]}"
        u["memory_max_gib"] = int(m) if m else 0
        u["cpu_quota_pct"] = int(lim.get("cpu_quota_pct") or 0)
        u["cpus"] = ""
        if not pinned:
            continue
        if u["kind"] == "voter":
            u["cpus"] = f"{nxt_low}-{nxt_low + 1}"
            nxt_low += 2
        elif u["kind"] == "relay":
            u["cpus"] = str(nxt_high)
            nxt_high -= 1
    if pinned:
        shared = f"{nxt_low}-{nxt_high}" if nxt_high > nxt_low else str(nxt_low)
        for u in h["units"]:
            u["cpus"] = u["cpus"] or shared


def _dirs_of(plan: dict, h: dict) -> list[dict]:
    """Every directory bootstrap makes on this host, with its owner. The work tree is shared (every role reads
    the run object and writes its own log there); what holds a key belongs to one role's user, mode 0700."""
    p, g = plan["paths"], plan["service_group"]
    out = [{"path": p[k], "owner": "root", "group": g, "mode": "0755"} for k in ("opt", "etc", "pin_dir", "bin")]
    out += [{"path": p[k], "owner": "root", "group": g, "mode": "2775"} for k in ("var", "work", "state", "log", "serve")]
    out.append({"path": p["keys"], "owner": "root", "group": g, "mode": "0751"})
    out.append({"path": p["var"] + "/opswatch", "owner": "root", "group": g, "mode": "2775"})   # status and watcher files
    kinds = {u["kind"] for u in h["units"]}

    def own(path: str, group_name: str, mode: str = "0700"):
        out.append({"path": path, "owner": f"mesh-{group_name}", "group": g, "mode": mode})

    for u in h["units"]:
        k, arg = u["kind"], u["instance"].partition(":")[2]
        if k == "voter":
            own(f"{p['state']}/voter", "voter")
            own(f"{p['work']}/pki/etcd_voters/{arg}", "voter")
        elif k == "store-standby":
            own(f"{p['state']}/voter", "voter")
            own(f"{p['state']}/standby_store", "voter")
        elif k == "relay":
            own(f"{p['work']}/volumes/relay-{arg}", "relay")
            own(f"{p['work']}/pki/relays/{arg}", "relay")
        elif k == "admission-signer":
            own(f"{p['keys']}/validator", "validator")
            own(f"{p['keys']}/validator/{arg}", "validator")
        elif k == "admission-coordinator":
            own(f"{p['keys']}/admission_coordinator", "gateway")
            own(f"{p['state']}/admission_coordinator", "gateway")
        elif k == "home":
            own(f"{p['work']}/trunk_home_keys", "home")
            own(f"{p['work']}/trunk_home_state", "home")
            own(f"{p['state']}/reference_spool", "home", "0750")
        elif k == "owner-host":
            own(f"{p['keys']}/owner_host", "owner")
            own(p.get("owner_state") or f"{p['state']}/owner_state", "owner")
            own(f"{p['state']}/owner_host", "owner")
        elif k == "canon-replica":
            own(f"{p['state']}/canon_cache", "dist")
    if kinds & {"blob-mirror", "release-server"}:
        own(f"{p['serve']}/blobs", "dist", "0755")
        own(f"{p['serve']}/release", "dist", "0755")
    seen, uniq = set(), []
    for d in out:
        if d["path"] not in seen:
            seen.add(d["path"])
            uniq.append(d)
    if h["name"] == plan.get("ceremony"):
        # The ceremony makes the work tree itself and refuses directories it finds there (`prepare`: "refusing to
        # reuse existing identity volume"): on the ceremony host nothing inside the work tree is made beforehand.
        # The owners are still recorded: they are applied after the ceremony.
        inside = [d for d in uniq if d["path"].startswith(p["work"] + "/")]
        h["owned_after_ceremony"] = inside
        uniq = [d for d in uniq if d not in inside]
    return uniq


def unit_name(plan_or_run: Any, instance: str) -> str:
    run = plan_or_run if isinstance(plan_or_run, str) else plan_or_run["run_name"]
    return f"mesh-{run}-{instance.replace(':', '-')}.service"


def needs_relay_validators(plan: dict) -> bool:
    """True when validator hosts need relay-validator units and validator TLS certs."""
    return bool(
        plan.get("mobility")
        or plan.get("control_member_cert_renewal")
        or plan.get("head_signer_replacement")
    )


def _units_of(plan: dict, h: dict) -> list[dict]:
    """The role instances of one host, in start order within the host. ``instance`` is what the unit hands to
    ``role_exec`` (kind[:argument])."""
    name, out = h["name"], []

    def add(instance: str, phase: str):
        kind = instance.partition(":")[0]
        restart, sec, _ = UNIT_TABLE[kind]
        out.append({"instance": instance, "kind": kind, "unit": unit_name(plan, instance), "restart": restart,
                    "restart_sec": sec, "phase": phase})

    for v in plan["voters"]:
        if v["host"] == name:
            add(f"voter:{v['index']}", "store")
    if plan.get("standby_store") and plan["standby_store"]["host"] == name:
        add("store-standby:0", "store")
    for d in plan["dist"]:
        if d["host"] == name and d["kind"] == "origin":
            add("canon-origin", "dist")
    for v in plan["validators"]:
        if v["host"] == name:
            add(f"admission-signer:{v['id']}", "validators")
            if plan.get("signed_terms"):
                add(f"term-signer:{v['id']}", "validators")
            # a validator that was rotated in runs its ownership validator and its owner map assigner too: both follow
            # the signed validator chain since an internal lane (31a9f1d76). Its relay membership validator stays out.
            add(f"ownership-validator:{v['id']}", "validators")
            add(f"owner-assigner:{v['id']}", "owners")
            if needs_relay_validators(plan) and (not v.get("rotated_in") or plan.get("head_signer_replacement")):
                add(f"relay-validator:{v['id']}", "validators")
    for r in plan["relays"]:
        if r["host"] == name:
            add(f"relay:{r['index']}", "relays")
    for g in plan["gateways"]:
        if g["host"] == name:
            add("public-params", "gateway")
            add("admission-coordinator", "gateway")
    for d in plan["dist"]:
        if d["host"] == name and d["kind"] == "replica":
            add(f"canon-replica:{d['index']}", "dist")
            add("blob-mirror", "dist")
            add("release-server", "dist")
    for hm in plan["homes"]:
        if hm["host"] == name:
            add(f"home:{hm['home_index']}", "homes")
    if any(hm["host"] == name for hm in plan["homes"]):
        add("reference-worker", "homes")
    for o in plan["owners"]:
        if o["host"] == name:
            add(f"owner-host:{o['index']}", "owners")
    if plan.get("relay_cert_renewal") or plan.get("control_member_cert_renewal"):
        cm_renew = bool(plan.get("control_member_cert_renewal"))
        ord_renew = bool(plan.get("relay_cert_renewal"))
        for r in plan["relays"]:
            is_voter_relay = not r.get("runtime") and r["index"] < len(plan["voters"])
            if r["host"] == name and ((cm_renew and is_voter_relay) or (ord_renew and not is_voter_relay)):
                add(f"relay-renew:{r['index']}", "watch")
    if out:
        add("ops-watch", "watch")       # last: it watches what the units above write
    return out


# start order of the fleet, with the gate that must pass before the next phase (fleetctl up)
PHASES = ("store", "relays", "gateway", "validators", "dist", "homes", "owners", "watch")


def render_unit(plan: dict, host: str, unit: dict) -> str:
    """One systemd service unit. The command line itself is built on the host by ``role_exec`` from the plan
    and the work tree (certificate paths are only known after the ceremony), and printed when the role starts."""
    p = plan["paths"]
    kind = unit["kind"]
    env = [f"PYTHONPATH={p['release']}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1"]
    if kind in ("relay", "home"):
        env.append("MALLOC_ARENA_MAX=2")
    lines = [
        "[Unit]",
        f"Description=mesh {plan['run_name']} {unit['instance']} on {host}",
        "After=network-online.target " + f"mesh-{plan['run_name']}-firewall.service",
        "Wants=network-online.target",
        f"Requires=mesh-{plan['run_name']}-firewall.service",
        "StartLimitIntervalSec=0",
        "",
        "[Service]",
        "Type=simple",
        f"User={unit.get('user') or plan['service_user']}",
        f"Group={plan.get('service_group') or plan['service_user']}",
        "UMask=0027",
        f"WorkingDirectory={p['release']}",
        *[f"Environment={e}" for e in env],
        f"EnvironmentFile=-{p['host_env']}",
    ]
    exe = f"{p['python']} -u -m ops.launch.fine3.fleet.role_exec --plan {p['plan']} --host {host}"
    if kind == "home":
        lines.append(f"ExecStartPre={exe} home-guard:{unit['instance'].partition(':')[2]}")
        lines.append(f"RestartPreventExitStatus={HOME_GUARD_EXIT}")
    if kind == "relay":
        # before every start: the relay's own peer record, issued here with its own key when the one on its
        # volume has expired (first start long after the ceremony, a start after a long stop)
        lines.append(f"ExecStartPre={exe} relay-record:{unit['instance'].partition(':')[2]}")
    lines += [
        f"ExecStart={exe} {unit['instance']}",
        f"Restart={unit['restart']}",
        f"RestartSec={unit['restart_sec']}",
        "KillMode=control-group",
        "KillSignal=SIGTERM",
        "TimeoutStopSec=30",
        f"LimitNOFILE={NOFILE}",
        *([f"CPUAffinity={unit['cpus']}"] if unit.get("cpus") else []),
        *([f"CPUQuota={unit['cpu_quota_pct']}%"] if unit.get("cpu_quota_pct") else []),
        *([f"MemoryMax={unit['memory_max_gib']}G", f"MemoryHigh={max(1, int(unit['memory_max_gib'] * 0.9))}G"]
          if unit.get("memory_max_gib") else []),
        "TasksMax=8192",
        "NoNewPrivileges=yes",
        *(_watch_unit_lines(plan) if kind == "ops-watch" else []),
        "PrivateTmp=yes",
        "StandardOutput=journal",
        "StandardError=journal",
        f"SyslogIdentifier={unit['unit'][:-len('.service')]}",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ]
    return "\n".join(lines)


def _watch_unit_lines(plan: dict) -> list[str]:
    from ops.launch.fine3.fleet import opsglue  # noqa: PLC0415 - the watcher's unit lines are in its own file

    return opsglue.watch_unit_lines(plan)


def render_firewall_unit(plan: dict) -> str:
    p = plan["paths"]
    return "\n".join([
        "[Unit]",
        f"Description=mesh {plan['run_name']} firewall (default deny; rules of the plan)",
        "Before=network-pre.target",
        "Wants=network-pre.target",
        "",
        "[Service]",
        "Type=oneshot",
        "RemainAfterExit=yes",
        f"ExecStart=/usr/sbin/iptables-restore {p['firewall']}",
        f"ExecStart=/bin/sh -c 'if [ -f {p['firewall']}6 ]; then /usr/sbin/ip6tables-restore {p['firewall']}6; fi'",
        f"ExecReload=/usr/sbin/iptables-restore {p['firewall']}",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ])


JOURNALD_CONF = "\n".join([
    "# written by the deployment kit: bound the journal so that a role that logs in a loop cannot fill the disk",
    "[Journal]", "SystemMaxUse=8G", "SystemKeepFree=20G", "MaxRetentionSec=14day", "RateLimitIntervalSec=0",
    "Compress=yes", ""])


def render_sysctl(plan: dict, host: str) -> str:
    return "".join(f"{k} = {v}\n" for k, v in sorted(plan["hosts"][host]["sysctl"].items()))


# ------------------------------------------------------------------------------------------------- firewall
def _trusted_sources(plan: dict, roles: tuple[str, ...]) -> list[str]:
    """The private addresses of every host that holds one of ``roles`` (a /32 each: tighter than the network)."""
    out = []
    for h in plan["hosts"].values():
        if any(r in h["roles"] for r in roles):
            a = h["private_addr"] or h["public_addr"]
            if f"{a}/32" not in out:
                out.append(f"{a}/32")
    return sorted(out)


ALL_TRUSTED = ("voter", "store-standby", "validator", "relay", "gateway", "home", "owner", "dist", "corpus-origin", "ceremony")


OWNER_STATE_REPLICATED = "replicated"


def firewall_rules(plan: dict, host: str) -> list[dict]:
    """What this host accepts, and from whom. Everything else inbound is dropped."""
    P = plan["ports"]
    h = plan["hosts"][host]
    rules: list[dict] = []

    def allow(port: int, sources: list[str], why: str, proto: str = "tcp"):
        if sources:
            rules.append({"proto": proto, "port": int(port), "sources": sorted(set(sources)), "why": why})

    allow(P["ssh"], list(plan["mgmt_cidrs"]), "operator ssh")
    for v in plan["voters"]:
        if v["host"] == host:
            allow(v["client_port"], _trusted_sources(plan, ALL_TRUSTED), "control store clients: trusted hosts only")
            allow(v["peer_port"], _trusted_sources(plan, ("voter", "store-standby")), "control store peers: voters and standby only")
    st = plan.get("standby_store")
    if st and st["host"] == host:
        allow(st["client_port"], _trusted_sources(plan, ALL_TRUSTED), "standby store client: trusted hosts only")
        allow(st["peer_port"], _trusted_sources(plan, ("voter", "store-standby")), "standby store peer: voters only")
        # Ready to take over the three voters' ports if the voters' host is lost and restored onto this host
        for v in plan["voters"]:
            allow(v["client_port"], _trusted_sources(plan, ALL_TRUSTED), "restored control store clients (standby failover host)")
            allow(v["peer_port"], _trusted_sources(plan, ("voter", "store-standby")), "restored control store peers (standby failover host)")
    for v in plan["validators"]:
        if v["host"] == host:
            allow(P["admission_signer"], _trusted_sources(plan, ("gateway",)), "admission signer: the coordinator only")
            if plan.get("signed_terms"):
                allow(P["term_signer"], _trusted_sources(plan, ("home", "validator", "ceremony")),
                      "trunk term signer: homes, validators and ceremony host only")
            if needs_relay_validators(plan) and v.get("rotated_in") and not plan.get("head_signer_replacement"):
                allow(P["admission_signer"], _trusted_sources(plan, ("ceremony",)),
                      "admission signer: the operator's rotation step (ceremony host)")
            elif needs_relay_validators(plan):
                # the operator's commands run on the ceremony host: a validator rotation / head-signer order asks every
                # admission signer for its signature, a relay admission or renewal asks every relay membership validator
                allow(P["admission_signer"], _trusted_sources(plan, ("ceremony",)),
                      "admission signer: the operator's rotation/order step (ceremony host)")
                allow(P["relay_validator"], _trusted_sources(plan, ("relay", "ceremony")),
                      "relay membership validator: relays and the operator's commands (ceremony host)")
    for r in plan["relays"]:
        if r["host"] == host:
            allow(r["backbone_port"], [WORLD], "relay: learners and trusted clients")
            allow(r["discovery_port"], [WORLD], "relay sidecar: learners and relays")
    for g in plan["gateways"]:
        if g["host"] == host:
            allow(P["public_params"], [WORLD], "public parameters: learners")
            allow(P["admission_coordinator"], [WORLD], "admission coordinator: learners")
    for d in plan["dist"]:
        if d["host"] == host and d["kind"] == "origin":
            src = _trusted_sources(plan, ("dist", "ceremony"))
            if not h["private_addr"]:   # an origin outside the private network: the replicas come from their public addresses
                src = sorted({f"{x['public_addr']}/32" for x in plan["hosts"].values()
                              if x["public_addr"] and any(r in x["roles"] for r in ("dist", "ceremony"))})
            allow(d["canon_port"], src, "corpus origin: the replicas only")
        elif d["host"] == host:
            allow(d["canon_port"], [WORLD], "corpus replica: learners")
            allow(P["blob_mirror"], [WORLD], "export blob mirror: learners")
            allow(P["release"], [WORLD], "learner release: volunteers")
    if "owner" in h["roles"] and plan.get("owner_state_per_host") == OWNER_STATE_REPLICATED:
        me = f"{h['private_addr'] or h['public_addr']}/32"
        allow(P["owner_state"], [a for a in _trusted_sources(plan, ("owner",)) if a != me],
              "owner state of slots this host stands by for: the other owner hosts only")
    return rules


def private_path(plan: dict, host: str) -> dict:
    """Trusted traffic stays on the private network, whatever address a process was told.

    Two trusted processes do not have a translation table of their own for every address they dial: a relay's
    sidecar dials the other relays at the multiaddrs of their SIGNED peer records (the sealed public address), and
    the relay's backbone gRPC has a table (``dial_map``) that not every dialer reads. Where a host's public
    address is translated in front of it (``public_on_nic`` false: a cloud VM), such a connection leaves the
    private network, crosses the provider's translation and comes back. So the kernel of every trusted host
    rewrites the DESTINATION of what the host itself sends to a public address of the fleet into that host's
    private address (nat OUTPUT). The process still dials, and still verifies, the signed public address: the
    record, the TLS name and the peer identity are unchanged; only the packets take the private path. A learner
    has no such rule and no private route.

    Not done for a host that carries its own public address on an interface: its packets to a public peer leave
    WITH that public source address, and a rewritten destination alone would send them out of the private
    interface with it. Such a host is listed with the reason, and its sidecar needs a table of its own (see
    unpublished engineering notes)."""
    h = plan["hosts"][host]
    peers = {n: o for n, o in sorted(plan["hosts"].items())
             if o["public_addr"] and o["private_addr"] and o["public_addr"] != o["private_addr"]}
    if not plan.get("private_path_nat", True):
        return {"rules": [], "why_none": "private_path_nat is false in the inventory" if peers else ""}
    if not h["private_addr"]:
        return {"rules": [], "why_none": "the host has no private address" if peers else ""}
    if h["public_on_nic"] and h["public_addr"]:
        return {"rules": [], "why_none": "the host carries its public address on an interface (source address would stay public)" if peers else ""}
    return {"rules": [{"to": n, "public": o["public_addr"], "private": o["private_addr"]} for n, o in peers.items()], "why_none": ""}


def render_iptables(plan: dict, host: str) -> str:
    """The rules as one ``iptables-restore`` file: default deny inbound and forward, everything outbound; and the
    destination rewrite that keeps trusted traffic on the private network (``private_path``)."""
    nat = plan["hosts"][host].get("private_path", {}).get("rules") or []
    pre = []
    if nat:
        pre = ["*nat", ":PREROUTING ACCEPT [0:0]", ":INPUT ACCEPT [0:0]", ":OUTPUT ACCEPT [0:0]", ":POSTROUTING ACCEPT [0:0]",
               *[f"-A OUTPUT -d {r['public']}/32 -j DNAT --to-destination {r['private']}" for r in nat], "COMMIT"]
    out = ["# written by the deployment kit from the plan; do not edit: change the inventory and plan again",
           *pre,
           "*filter", ":INPUT DROP [0:0]", ":FORWARD DROP [0:0]", ":OUTPUT ACCEPT [0:0]",
           "-A INPUT -i lo -j ACCEPT",
           "-A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT",
           "-A INPUT -m conntrack --ctstate INVALID -j DROP",
           "-A INPUT -p icmp --icmp-type echo-request -m limit --limit 10/second -j ACCEPT",
           "-A INPUT -p icmp --icmp-type destination-unreachable -j ACCEPT",
           "-A INPUT -p icmp --icmp-type time-exceeded -j ACCEPT"]
    for r in plan["hosts"][host]["firewall"]:
        for src in r["sources"]:
            s = "" if src == WORLD else f"-s {src} "
            out.append(f"-A INPUT -p {r['proto']} {s}--dport {r['port']} -m conntrack --ctstate NEW -j ACCEPT")
    out += ["COMMIT", ""]
    return "\n".join(out)


IP6TABLES_DENY = "\n".join(["*filter", ":INPUT DROP [0:0]", ":FORWARD DROP [0:0]", ":OUTPUT ACCEPT [0:0]",
                            "-A INPUT -i lo -j ACCEPT", "-A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT",
                            "-A INPUT -p ipv6-icmp -j ACCEPT", "COMMIT", ""])


def fw_allows(plan: dict, host: str, src_ip: str, port: int, proto: str = "tcp") -> bool:
    """The planner's own rule checker: would ``host`` accept a NEW connection from ``src_ip`` to ``port``?"""
    src = ipaddress.ip_address(src_ip)
    for r in plan["hosts"][host]["firewall"]:
        if r["proto"] == proto and int(r["port"]) == int(port):
            if any(src in ipaddress.ip_network(s) for s in r["sources"]):
                return True
    return False


def is_private(plan: dict, ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    return any(a in ipaddress.ip_network(c) for c in plan["private_cidrs"])


def dial_edges(plan: dict) -> list[tuple[str, str, int, str]]:
    """Every connection a trusted role opens to another host: (from host, to host, port, why). The firewall
    must accept each of them, from the address the dialer really uses (its private one)."""
    P = plan["ports"]
    edges: list[tuple[str, str, int, str]] = []
    trusted = [n for n, h in plan["hosts"].items() if any(r in ALL_TRUSTED for r in h["roles"])]
    for v in plan["voters"]:
        for n in trusted:
            if n != v["host"]:
                edges.append((n, v["host"], v["client_port"], "control store client"))
        for w in plan["voters"]:
            if w["host"] != v["host"]:
                edges.append((w["host"], v["host"], v["peer_port"], "control store peer"))
        st = plan.get("standby_store")
        if st and st["host"] != v["host"]:
            edges.append((st["host"], v["host"], v["peer_port"], "standby store peer to voter"))
            edges.append((v["host"], st["host"], st["peer_port"], "voter peer to standby store"))
    if plan.get("signed_terms"):
        for v in plan["validators"]:
            for hm_host in sorted({hm["host"] for hm in plan["homes"]}):
                if hm_host != v["host"]:
                    edges.append((hm_host, v["host"], P["term_signer"], "home to term signer"))
            for ov in plan["validators"]:
                if ov["host"] != v["host"]:
                    edges.append((ov["host"], v["host"], P["term_signer"], "validator to term signer"))
    for r in plan["relays"]:
        for n in trusted:
            if n != r["host"]:
                edges.append((n, r["host"], r["backbone_port"], "relay client"))
        for o in plan["relays"]:
            if o["host"] != r["host"]:
                edges.append((o["host"], r["host"], r["discovery_port"], "relay sidecar"))
    for g in plan["gateways"]:
        for v in plan["validators"]:
            if v["host"] != g["host"]:
                edges.append((g["host"], v["host"], P["admission_signer"], "coordinator to signer"))
    if needs_relay_validators(plan) and plan.get("ceremony"):
        for v in plan["validators"]:
            if v["host"] != plan["ceremony"] and (not v.get("rotated_in") or plan.get("head_signer_replacement")):
                edges.append((plan["ceremony"], v["host"], P["relay_validator"], "operator's relay admission/renewal to the validator"))
            if v["host"] != plan["ceremony"]:
                edges.append((plan["ceremony"], v["host"], P["admission_signer"], "operator's rotation/order step to the signer"))
        if plan.get("control_member_cert_renewal") or plan.get("relay_cert_renewal"):
            for r_host in sorted({r["host"] for r in plan["relays"]}):
                for v in plan["validators"]:
                    if r_host != v["host"] and (not v.get("rotated_in") or plan.get("head_signer_replacement")):
                        edges.append((r_host, v["host"], P["relay_validator"], "relay renewal timer to relay membership validator"))
    origin = [d for d in plan["dist"] if d["kind"] == "origin"]
    for d in plan["dist"]:
        if d["kind"] == "replica" and origin and origin[0]["host"] != d["host"]:
            edges.append((d["host"], origin[0]["host"], origin[0]["canon_port"], "corpus replica to origin"))
    return edges


# ------------------------------------------------------------------------------------------------- the check
def _pub_key_ok(value: Any) -> bool:
    v = str(value or "").strip()
    return bool(_HEX64.fullmatch(v)) or (bool(v) and Path(v).is_file() and Path(v).stat().st_size in (32, 64, 65))


# The sealed keys of host mobility: what each one makes possible, and the role of a lost host that cannot be
# replaced without it. The CLASS of each key (ALLOWED or PROOF-ONLY in production) is read from the tree's own
# policy table (``mobility_classes``), never written here.
MOBILITY_KEYS = {
    "relay_tier_policy.genesis_relays_ordinary": (
        "relay", "the record of a relay sealed at the ceremony can be retired, so that a NEW relay key is admitted at the "
                 "lost relay's address"),
    "relay_tier_policy.runtime_relay_no_head_wait": (
        "relay", "a relay admitted during the run opens its port at once (its peer record lives ten minutes)"),
    "legacy_trunk_home.relay_ids": (
        "relay and its home", "a trunk seat names a relay KEY, so the seat of a lost relay is given to its replacement"),
    "validator_quorum.rotation": (
        "validator", "a lost validator key is replaced by a new one, ordered with the operator key"),
    "relay_tier_policy.signed_bootstrap": (
        "relay (learners that restart)", "a learner that restarts finds relays admitted during the run"),
    "relay_tier_policy.voter_url_records": (
        "voter", "a control store member can be replaced at another address"),
    "relay_tier_policy.follow_store_members": (
        "voter", "trusted processes follow the store's member list"),
}


def mobility_classes(repo: Path | None) -> dict[str, str]:
    """key -> the class THIS tree's policy table gives it ("ALLOWED", "PROOF_ONLY", ...; "UNKNOWN" when the tree
    cannot be read here: the ceremony's own finalize still judges)."""
    out = {k: "UNKNOWN" for k in MOBILITY_KEYS}
    if repo is None:
        return out
    try:
        import sys
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from mesh.control import production_policy as PP  # noqa: PLC0415

        for k in out:
            out[k] = str(PP.classify_key(k).policy_class.name)
    except Exception:  # noqa: BLE001
        pass
    return out


def tree_requires(repo: Path | None) -> dict:
    """What THIS tree's production rule requires that the plan must provide (read from the tree, so that the
    check follows the tree when a ruling moves a key)."""
    out = {"halt_resume_pubkey": False, "learner_tier": False, "min_validators": 3, "min_quorum": 2}
    if repo is None:
        return out
    try:
        text = (Path(repo) / "mesh/control/production_policy.py").read_text(encoding="utf-8")
    except OSError:
        return out
    out["halt_resume_pubkey"] = (Path(repo) / "ops/launch/fine3/make_halt_resume_operator_key.py").is_file()
    m = re.search(r"^MIN_PRODUCTION_VALIDATORS\s*=\s*(\d+)", text, re.M)
    q = re.search(r"^MIN_PRODUCTION_QUORUM_THRESHOLD\s*=\s*(\d+)", text, re.M)
    out["min_validators"] = int(m.group(1)) if m else 3
    out["min_quorum"] = int(q.group(1)) if q else 2
    try:
        import sys
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from mesh.control import production_policy as PP  # noqa: PLC0415
        row = PP.POLICY_TABLE.get("run.learner_tier")
        out["learner_tier"] = bool(row is not None and str(row.policy_class.value).upper().startswith("REQUIRED"))
    except Exception:  # noqa: BLE001 - the tree may not import on the operator's machine; the ceremony still judges
        pass
    return out


def check_plan(plan: dict, *, repo: Path | None = None) -> list[str]:
    """Every reason this plan must not be applied. Empty: the plan satisfies the production rules the kit can
    judge before a host is touched. (The sealed run object is judged again, by the tree's own rule, at
    ``finalize`` and by every trusted process when it starts.)"""
    bad: list[str] = []
    prod = bool(plan["production"])
    H = plan["hosts"]
    req = tree_requires(repo)

    def refuse(code: str, text: str):
        bad.append(f"REFUSED_{code}: {text}")

    refusal = signed_terms_refusal(plan, plan.get("max_nodes", MAX_NODES_WITHOUT_SIGNED_TERMS))
    if refusal:
        bad.append(refusal)
    nv = len(plan["voters"])
    if nv not in (3, 5):
        refuse("VOTER_COUNT", f"{nv} control store voters; 3 or 5 are required (a quorum must survive one loss)")
    vhosts = {v["host"] for v in plan["voters"]}
    if len(vhosts) != nv and not (plan.get("voters_on_one_host") and len(vhosts) == 1):
        refuse("VOTERS_SHARE_A_HOST", f"{nv} control store voters on {len(vhosts)} hosts: one voter a host, or ALL on one "
               "host with voters_on_one_host=true in the inventory (then the loss of that host stops the run; the "
               "loss of any other host does not)")
    for v in plan["voters"]:
        h = H[v["host"]]
        if not h["private_addr"] or not is_private(plan, h["private_addr"]):
            refuse("VOTER_NOT_PRIVATE", f"voter host {v['host']} has no address inside private_cidrs {plan['private_cidrs']}")
        if plan.get("store_recovery") and not v.get("hostname"):
            refuse("VOTER_ADDRESS_NOT_NAME", f"voter {v['name']} on {v['host']} uses a bare IP ({v['client_url']}) instead of a "
                   "repointable DNS/hosts name (voter_hostnames): store_recovery requires names that can be repointed to the "
                   "standby host on restore (design ruling 3)")
    if int(plan.get("standby_store_count") or 0) > 1:
        refuse("STANDBY_STORE_COUNT", f"{plan['standby_store_count']} hosts hold role store-standby; etcd allows at most one non-voting standby member")
    st = plan.get("standby_store")
    if st:
        sh = H[st["host"]]
        if not sh["private_addr"] or not is_private(plan, sh["private_addr"]):
            refuse("STANDBY_NOT_PRIVATE", f"standby store host {st['host']} has no address inside private_cidrs {plan['private_cidrs']}")
        if plan.get("voters_on_one_host") and st["host"] in vhosts:
            refuse("STANDBY_ON_VOTER_HOST", f"standby store member is on {st['host']}, the same host as the control store voters: "
                   "place the standby store member on a SECOND host (design ruling 3)")
    if plan.get("voters_on_one_host") and plan.get("store_recovery") and len({r["host"] for r in plan["relays"]}) >= 3:
        ctrl_hosts = {r["host"] for r in plan["relays"][:max(1, nv)]}
        if ctrl_hosts <= vhosts:
            refuse("CONTROL_RELAYS_ON_VOTER_HOST", f"all {nv} control relays are on the voters' host ({sorted(vhosts)}): "
                   "if that host dies, restoring the store leaves nobody able to sign a head. Set control_relay_placement='stripe' "
                   "(design ruling 3)")
    if plan.get("mobility") and (plan.get("admission_tls_explicit_false") or (prod and not plan.get("admission_tls"))):
        refuse("HTTP_SIGNER_UNDER_ROTATION", "admission_tls=false with mobility=true plans plain HTTP admission signers under "
               "validator rotation; set admission_tls=true so signers and validator-rotate use run-CA mTLS (https://)")
    n_val, q = len(plan["validators"]), int(plan["validator_quorum"])
    if n_val < req["min_validators"]:
        refuse("VALIDATOR_COUNT", f"{n_val} validators; production needs at least {req['min_validators']}")
    if not (max(req["min_quorum"], n_val // 2 + 1) <= q <= n_val):
        refuse("VALIDATOR_QUORUM", f"validator_quorum {q} of {n_val}: it must be a majority, at least {req['min_quorum']}, at most {n_val}")
    if len({v["host"] for v in plan["validators"]}) != n_val or len({v["id"] for v in plan["validators"]}) != n_val:
        refuse("VALIDATORS_SHARE_A_HOST", "two validators share a host or an id (one key, one host)")
    for v in plan["validators"]:
        h = H[v["host"]]
        if not re.fullmatch(r"val-\d\d", v["id"]):
            refuse("VALIDATOR_ID", f"validator id {v['id']!r} on {v['host']}: the form val-NN is required")
        if not h["private_addr"]:
            refuse("VALIDATOR_NOT_PRIVATE", f"validator host {v['host']} has no private address: a signer binds the private "
                   "address and accepts the gateway only")
    if len(plan["relays"]) < 3:
        refuse("RELAY_COUNT", f"{len(plan['relays'])} relays; at least 3 are required")
    per_host: dict[str, int] = {}
    for v in plan["validators"]:
        per_host[v["host"]] = per_host.get(v["host"], 0) + 1
    if per_host and max(per_host.values()) >= q:
        refuse("VALIDATOR_QUORUM_ON_ONE_HOST", f"one host holds {max(per_host.values())} validator keys and the quorum is {q}: "
               "whoever takes that host signs admissions and maps alone")
    for r in plan["relays"]:
        if not H[r["host"]]["public_addr"]:
            refuse("RELAY_NOT_PUBLIC", f"relay host {r['host']} has no public address: learners dial relays")
    if not plan["gateways"]:
        refuse("NO_GATEWAY", "no gateway host: learners need the public parameters and the admission coordinator")
    if any(not H[g["host"]]["public_addr"] for g in plan["gateways"]):
        refuse("GATEWAY_NOT_PUBLIC", "a gateway host has no public address")
    for g in plan["gateways"]:
        if "relay" not in H[g["host"]]["roles"]:
            refuse("GATEWAY_NOT_ON_RELAY_HOST", f"gateway host {g['host']} holds no relay: the public parameters are served "
                   "with a relay's certificate of the run's CA (the ceremony issues no other server certificate)")
    if len(plan["gateways"]) > 1:
        refuse("GATEWAY_COUNT", "more than one gateway host: the admission address learners are given is ONE url "
                                "(HOST_MOBILITY.md section 3); the kit plans exactly one")
    if not plan["homes"]:
        refuse("NO_HOME", "no home host")
    if len(plan["homes"]) != int(plan["trunk_homes"]):
        refuse("HOME_COUNT", f"{len(plan['homes'])} home slots planned for trunk_homes={plan['trunk_homes']}")
    if not plan["owners"]:
        refuse("NO_OWNER", "no expert owner host")
    if len(plan["owners"]) > 1 and not plan["paths"].get("owner_state_shared") and plan.get("owner_state_per_host") not in ("accepted", OWNER_STATE_REPLICATED):
        refuse("OWNER_STATE_PER_HOST", f"{len(plan['owners'])} owner hosts and no paths.owner_state_shared: an owner host's state "
               "directory must be storage EVERY owner host can reach (a slot that another host takes over goes on from the "
               "previous holder's journal). With a directory on each host's own disk the loss of an owner host loses the "
               "training of the experts of its slots since their first version. Give paths.owner_state_shared (a path every "
               "owner host mounts), or plan ONE owner host, or write owner_state_per_host: \"accepted\" in the inventory "
               "(or \"replicated\" for a run that seals owner state replication, MESH_EVL_OWNER_HOST_REPLICA)")
    if not plan["dist"]:
        refuse("NO_DIST", "no distribution host")
    if plan.get("corpus_origins", 0) != 1:
        refuse("CORPUS_ORIGIN_COUNT", f"{plan.get('corpus_origins', 0)} hosts with role corpus-origin; exactly one holds the corpus")
    if not any(d["kind"] == "replica" for d in plan["dist"]):
        refuse("NO_CORPUS_REPLICA", "no dist host: learners fetch the corpus from replicas, never from the origin")
    if any(not H[d["host"]]["public_addr"] for d in plan["dist"] if d["kind"] == "replica"):
        refuse("DIST_NOT_PUBLIC", "a distribution host has no public address")
    if not plan["ceremony"]:
        refuse("NO_CEREMONY", "no ceremony host: `prepare` and `finalize` run on a trusted host that reaches the voters")
    planned_addrs = {f"{h[k]}/32" for h in H.values() for k in ("public_addr", "private_addr") if h[k]}
    for n, h in H.items():
        facing_ports = {port for port, facing in listening_ports(plan)[n].items() if facing}
        if not h["private_addr"]:
            if prod and h["roles"] != ["corpus-origin"]:
                refuse("NO_PRIVATE_ADDRESS", f"host {n} has no private address: trusted hosts talk to each other on the private network")
        elif not is_private(plan, h["private_addr"]):
            refuse("PRIVATE_ADDRESS_OUTSIDE", f"host {n} private_addr {h['private_addr']} is outside private_cidrs {plan['private_cidrs']}")
        if h["public_addr"] and is_private(plan, h["public_addr"]):
            refuse("PUBLIC_ADDRESS_IS_PRIVATE", f"host {n} public_addr {h['public_addr']} is inside private_cidrs")
        if not h["ssh"]:
            refuse("NO_SSH", f"host {n} has no ssh target")
        # default deny: a host without a learner facing role accepts nothing from outside the private network
        for r in h["firewall"]:
            for s in r["sources"]:
                # not "the world": the private network, or exactly one planned host's own address (a corpus origin
                # outside the private network reaches the control store from its public address)
                world = s == WORLD or not (s in planned_addrs or all(is_private(plan, str(a)) for a in (
                    ipaddress.ip_network(s).network_address, ipaddress.ip_network(s).broadcast_address)))
                if world and r["port"] != plan["ports"]["ssh"] and r["port"] not in facing_ports:
                    refuse("TRUSTED_PORT_OPEN_TO_WORLD", f"host {n} accepts {s} on port {r['port']} ({r['why']}): only the ports "
                           "of relays, the gateway and distribution may be open to learners, also on a shared host")
    if not plan["mgmt_cidrs"]:
        refuse("NO_MGMT_CIDR", "mgmt_cidrs is empty: with default deny the operator would lock himself out of ssh")
    if any(ipaddress.ip_network(c).prefixlen == 0 for c in plan["mgmt_cidrs"]) and prod:
        refuse("SSH_OPEN_TO_WORLD", "mgmt_cidrs contains 0.0.0.0/0")
    # every connection a trusted role opens is accepted where it lands
    for src, dst, port, why in dial_edges(plan):
        a = (H[src]["private_addr"] if H[dst]["private_addr"] else H[src]["public_addr"]) or H[src]["public_addr"]
        if not fw_allows(plan, dst, a, port):
            refuse("PLAN_INCOMPLETE", f"{src} ({a}) -> {dst}:{port} ({why}) would be dropped by {dst}'s rules")
    # a learner (any address outside the private network) reaches relays, gateways and distribution, nothing else
    probe = "198.51.100.77"
    listen = listening_ports(plan)
    for n, ports in listen.items():
        for port, facing in ports.items():
            got = fw_allows(plan, n, probe, port)
            if got and not facing:
                refuse("LEARNER_REACHES_TRUSTED_PORT", f"an outside address reaches {n}:{port}")
            if facing and not got:
                refuse("LEARNER_CANNOT_REACH", f"an outside address cannot reach the learner facing port {n}:{port}")
    if plan.get("relay_cert_renewal") and not plan.get("mobility"):
        refuse("RENEWAL_NEEDS_MOBILITY", "relay_cert_renewal=true needs mobility=true: a role certificate is renewed by the "
               "relay's leave and a new admission, which the relay membership validators of a plan with mobility vote on "
               "(and the run must seal relay_tier_policy.genesis_relays_ordinary)")
    if plan.get("mobility") and prod:
        # a production finalize refuses a PROOF-ONLY key: the plan is refused here, with the key's name, before
        # anything is touched
        for key, cls in sorted(mobility_classes(repo).items()):
            if cls == "PROOF_ONLY":
                role, what = MOBILITY_KEYS[key]
                refuse("MOBILITY_KEY_PROOF_ONLY", f"mobility=true in a production plan needs {key}, which this tree's policy "
                       f"table holds PROOF-ONLY ({what}). A production fleet cannot replace a lost {role} until the ruling "
                       "changes: set mobility=false (the default of a production run) and keep the lost role's keys in the "
                       "operator's backup")
    sc = plan.get("small_cohort_reference")
    if isinstance(sc, dict) and sc.get("enabled"):
        mc = int(sc.get("max_cohort", 0))
        min_cos = int(sc.get("min_cosine_ppm", 0))
        tmo = int(sc.get("timeout_ms", 0))
        if not (1 <= mc <= 64):
            refuse("SMALL_COHORT_REF_BOUNDS", f"small_cohort_reference.max_cohort={mc} must be in 1..64")
        if not (-1_000_000 <= min_cos <= 1_000_000):
            refuse("SMALL_COHORT_REF_BOUNDS", f"small_cohort_reference.min_cosine_ppm={min_cos} must be in -1000000..1000000")
        if not (500 <= tmo <= 120_000):
            refuse("SMALL_COHORT_REF_BOUNDS", f"small_cohort_reference.timeout_ms={tmo} must be in 500..120000")
        ref_be = str((plan.get("python") or {}).get("reference_backend") or "")
        if prod and ref_be != "native_cpu":
            refuse("REFERENCE_BACKEND_NOT_LIVE",
                   f"small_cohort_reference is enabled in a production plan but python.reference_backend={ref_be!r} "
                   "(must be 'native_cpu' so the reference worker executes real learner arithmetic instead of failing open)")
        if prod and repo is not None:
            try:
                import sys
                if str(repo) not in sys.path:
                    sys.path.insert(0, str(repo))
                from mesh.control import production_policy as _PP  # noqa: PLC0415
                for k in (
                    "update_guards.spot_data_span",
                    "update_guards.small_cohort_reference_max_cohort",
                    "update_guards.small_cohort_reference_min_cosine_ppm",
                    "update_guards.small_cohort_reference_timeout_ms",
                ):
                    if _PP.classify_key(k).policy_class == _PP.PolicyClass.PROOF_ONLY:
                        refuse("SMALL_COHORT_REF_PROOF_ONLY", f"{k} is PROOF-ONLY in this tree")
            except Exception:  # noqa: BLE001
                pass
    keys = plan["operator_keys"]
    if not _pub_key_ok(keys.get("revocation_operator_pub")):
        refuse("MISSING_REVOCATION_OPERATOR_KEY", "operator_keys.revocation_operator_pub: 64 hex characters or a .pub file "
               "(made in the operator's vault; a production run forbids making it on the ceremony host)")
    if req["halt_resume_pubkey"] and not _pub_key_ok(keys.get("halt_resume_operator_pub")):
        refuse("MISSING_HALT_RESUME_OPERATOR_KEY", "operator_keys.halt_resume_operator_pub: this tree's production rule requires "
               "legacy_trunk_home.halt_resume_pubkey (a halted fragment is resumed by a person with this key)")
    if keys.get("halt_resume_operator_pub") and keys.get("halt_resume_operator_pub") == keys.get("revocation_operator_pub"):
        refuse("OPERATOR_KEYS_EQUAL", "the halt-resume operator key equals the revocation operator key: each is a role of its own")
    return bad


def signed_terms_refusal(plan: dict, max_nodes: int) -> str:
    """Why this plan cannot seal an admission cap of ``max_nodes`` ("" when it can): the refusal `finalize
    --production` would give by the key's name much later, said before a host is touched and with what is
    missing here."""
    if not bool(plan.get("production")) or int(max_nodes) <= MAX_NODES_WITHOUT_SIGNED_TERMS:
        return ""
    if plan.get("signed_terms"):
        return ""
    return (f"REFUSED_SIGNED_TERMS_NOT_PLANNED: an admission cap of {int(max_nodes)} (max_nodes) on a production run "
            f"needs legacy_trunk_home.signed_terms (REQUIRED when open_admission.max_nodes > "
            f"{MAX_NODES_WITHOUT_SIGNED_TERMS}), and a run that seals it needs a term-signer unit beside every "
            "validator, started before the trunk homes, with its record file written once at genesis. Set "
            "signed_terms=true in the inventory (the kit then plans a term-signer unit on each validator host) "
            f"or plan at most {MAX_NODES_WITHOUT_SIGNED_TERMS} nodes (the internal stage)")


def listening_ports(plan: dict) -> dict[str, dict[int, bool]]:
    """host -> {port: learner facing?} for every port a role of the plan listens on."""
    P = plan["ports"]
    out: dict[str, dict[int, bool]] = {n: {} for n in plan["hosts"]}
    for v in plan["voters"]:
        out[v["host"]].update({v["client_port"]: False, v["peer_port"]: False})
    st = plan.get("standby_store")
    if st:
        out[st["host"]].update({st["client_port"]: False, st["peer_port"]: False})
    for v in plan["validators"]:
        out[v["host"]].update({P["admission_signer"]: False})
        if plan.get("signed_terms"):
            out[v["host"]].update({P["term_signer"]: False})
        if needs_relay_validators(plan) and (not v.get("rotated_in") or plan.get("head_signer_replacement")):
            out[v["host"]].update({P["relay_validator"]: False})
    for r in plan["relays"]:
        out[r["host"]].update({r["backbone_port"]: True, r["discovery_port"]: True})
    for g in plan["gateways"]:
        out[g["host"]].update({P["public_params"]: True, P["admission_coordinator"]: True})
    for d in plan["dist"]:
        if d["kind"] == "origin":
            out[d["host"]][d["canon_port"]] = False
        else:
            out[d["host"]].update({d["canon_port"]: True, P["blob_mirror"]: True, P["release"]: True})
    for h in plan["homes"]:
        out[h["host"]][h["status_port"]] = False
    if plan.get("owner_state_per_host") == OWNER_STATE_REPLICATED:
        for o in plan["owners"]:
            out[o["host"]][P["owner_state"]] = False
    return out


def write_plan(plan: dict, out_dir: Path | str) -> list[str]:
    """Write the plan and every per-host file it implies; returns the relative paths written."""
    out = Path(out_dir)
    written: list[str] = []

    def put(rel: str, text: str):
        f = out / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
        written.append(rel)

    put("plan.json", json.dumps(plan, indent=1, sort_keys=True) + "\n")
    put("relay_specs.json", json.dumps(plan["sealed"]["relay_specs"], indent=1) + "\n")
    put("trunk_home_specs.json", json.dumps(plan["sealed"]["trunk_home_specs"], indent=1) + "\n")
    # one control store client certificate per host and one corpus server certificate per corpus host
    # (`prepare --per-host-certs-json`, fleet/hostcerts.py): the hosts, their addresses, the ceremony host
    from ops.launch.fine3.fleet import hostcerts as _hostcerts  # noqa: PLC0415
    if plan.get("ceremony"):
        put("per_host_certs.json", json.dumps(_hostcerts.spec_of_plan(
            plan, {n: [a for a in (h.get("public_addr"), h.get("private_addr")) if a] for n, h in plan["hosts"].items()}), indent=1) + "\n")
    for name, h in plan["hosts"].items():
        for u in h["units"]:
            put(f"hosts/{name}/units/{u['unit']}", render_unit(plan, name, u))
        put(f"hosts/{name}/units/mesh-{plan['run_name']}-firewall.service", render_firewall_unit(plan))
        put(f"hosts/{name}/firewall.v4", render_iptables(plan, name))
        put(f"hosts/{name}/firewall.v46", IP6TABLES_DENY)
        put(f"hosts/{name}/90-mesh-{plan['run_name']}.conf", render_sysctl(plan, name))
        put(f"hosts/{name}/journald-mesh.conf", JOURNALD_CONF)
    return written


OWNER_STATE_WARNING = ("OWNER_STATE_PER_HOST_ACCEPTED: every owner host keeps its slots' journals on its own disk: the loss of an "
                       "owner host loses the training of the experts of its slots since their first version")


def plan_warnings(plan: dict) -> list[str]:
    """What the plan is allowed to do and the operator must know (printed by `plan`, `plan --explain` and `status`)."""
    out = []
    if len(plan["owners"]) > 1 and not plan["paths"].get("owner_state_shared") and plan.get("owner_state_per_host") != "replicated":
        out.append(OWNER_STATE_WARNING)
    return out
