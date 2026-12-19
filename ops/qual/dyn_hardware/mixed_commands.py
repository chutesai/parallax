"""Materialize the first mixed run's administrative argv, without launching it.

This is an operator inventory, not an alternative RunObject or slot grant.
The namespace has no veth, routes, or host firewall rules: foreground socat
bridges expose only the six relay sockets. Etcd never leaves its loopback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import PurePosixPath as Path
import re
import shlex

from .binding import require

ADDRESSES = {"ds": "ubuntu@192.0.2.40", "spark-0": "parallax@198.51.100.54",
             "spark-1": "parallax@198.51.100.78", "mac": None}
CLASSES = {"spark-0": "spark-gb10-128", "spark-1": "spark-gb10-128", "mac": "m5max-128"}
PORTS = (19100, 19101, 19102, 19200, 19201, 19202)
SSH = ("ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "Compression=no",
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3")


def absolute(value):
    require(type(value) is str and value.startswith("/") and
            str(Path(value)) == value and ".." not in Path(value).parts and
            all(c not in value for c in "\n\r\0,:\"'\\") and not any(c.isspace() for c in value),
            "canonical absolute path without whitespace/quotes required")
    return value


def hexpin(value, length=64):
    require(type(value) is str and re.fullmatch("[a-f0-9]{%d}" % length, value) is not None,
            "exact lowercase public digest required")
    return value


def root_for(host, run_id, value):
    absolute(value)
    expected = f"hwfirst-{run_id}"
    if host == "ds":
        require(value in (f"/opt/parallax/fin_gate/{expected}", f"/data/fin_gate_20261115/{expected}"),
                "ds root outside R-GATEHOST")
    elif host.startswith("spark-"):
        require(value == f"/opt/parallax/fin_gate/{expected}", "Spark root outside granted directory")
    else:
        require(host == "mac" and Path(value).name == expected, "fresh Mac run root required")
    return value


def below(root, value):
    absolute(value)
    require(Path(value).is_relative_to(Path(root)) and value != root, "path outside owned run root")
    return value


@dataclass(frozen=True)
class Command:
    name: str
    host: str
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()
    phase: str = 'serve'

    def public(self):
        return asdict(self)

    def ssh(self):
        """No remote shell interpolation: bash reads an actual script on stdin.

        Keep stdin attached for the entire remote operation. Do not apply a
        local timeout which kills SSH while its remote workload is still live.
        """
        require(self.host in ADDRESSES and self.host != "mac", "remote host required")
        return (*SSH, ADDRESSES[self.host], "bash", "-s", "--")

    def script(self):
        values = ("PATH=/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1",
                  "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                  *(f"{k}={v}" for k, v in self.env))
        return ("#!/usr/bin/env bash\nset -euo pipefail\numask 077\nexec " +
                shlex.join(("env", "-i", *values, *self.argv)) + "\n").encode()


def participant(node, row, run_id):
    """Installed production supervisor, class/rank fixed; no secret bytes."""
    require(node in CLASSES and row["class_id"] == CLASSES[node], "node class differs")
    root = root_for(node, run_id, row["root"])
    for key in ("volume", "trust", "token_file", "scratch"):
        below(root, row[key])
    for key in ("python", "pxp2p", "rank_executable"):
        absolute(row[key])
    hexpin(row["package_sha256"])
    from mesh.node_supervisor.seams import parse_bootstrap
    parse_bootstrap(row["bootstrap"])
    parts = row["bootstrap"].split('/')
    require(parts[1:4] == ['ip4', '192.0.2.40', 'tcp'] and parts[4] in ('19200', '19201', '19202'),
            "signed own discovery multiaddr required")
    inner = (row["python"], "-m", "mesh.node_supervisor", row["bootstrap"],
             "--policy-version", "2", "--capacity-class", CLASSES[node], "--backend",
             "mlx-metal" if node == "mac" else "cuda", "--ranks", "1", "--volume", row["volume"],
             "--image-class", "prod", "--package-digest", row["package_sha256"],
             "--pxp2p", row["pxp2p"], "--token-file", row["token_file"],
             "--rank-cmd", row["rank_executable"])
    env = (("PARALLAX_TRUST_DIR", row["trust"]), ("TMPDIR", row["scratch"]),
           ("TMP", row["scratch"]), ("TEMP", row["scratch"]), ("FIN_TMP", row["scratch"]))
    if node == "mac":
        return Command(f"participant-{node}", node, inner, env)
    # The image is an immutable config identity loaded from independently
    # verified OCI bytes, never a mutable tag. Do not mount /home, NAS or corpus.
    config = "sha256:" + hexpin(row["image_config_sha256"])
    require(re.fullmatch(r"GPU-[a-fA-F0-9-]+", row["gpu_uuid"]) is not None, "one exact GPU UUID required")
    clock_source = row.get("clock_source", "timesyncd")
    require(clock_source in ("timesyncd", "chrony"), "measured host clock source required")
    socket = "/run/dbus/system_bus_socket" if clock_source == "timesyncd" else "/var/run/chrony/chronyd.sock"
    mounts = ["--mount", f"type=bind,source={socket},target={socket},readonly"]
    for key, readonly in (("volume", False), ("scratch", False), ("trust", True)):
        mounts += ["--mount", f"type=bind,source={row[key]},target={row[key]}" + (",readonly" if readonly else "")]
    require(Path(row["token_file"]).is_relative_to(Path(row["volume"])), "token must be in private volume")
    args = ("docker", "run", "--rm", "--name", f"hwfirst-{run_id}-{node}", "--init",
            "--read-only", "--user", "10001:10001", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
            "--cpus", "8", "--memory", "112g", "--memory-swap", "112g", "--pids-limit", "128",
            "--gpus", "device=" + row["gpu_uuid"], "--network", row["docker_network"],
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", *mounts)
    require(row["docker_network"] == f"hwfirst-{run_id}-{node}", "owned container network required")
    for k, v in env:
        args += ("--env", f"{k}={v}")
    # Bypass image entrypoint only with the exact installed interpreter.
    args += ("--entrypoint", row["python"], config, *inner[1:])
    return Command(f"participant-{node}", node, args)


def etcd_commands(ds, run_id):
    root = root_for("ds", run_id, ds["root"])
    binary = below(root, ds["etcd"])
    ns = f"hwfirst-{run_id}"
    cluster = ",".join(f"e{i}=http://127.0.0.1:{p}" for i, p in enumerate((12380, 22380, 32380)))
    rows = []
    for i, client in enumerate((12379, 22379, 32379)):
        peer = client + 1
        rows.append(Command(f"etcd-e{i}", "ds", ("ip", "netns", "exec", ns, binary,
            "--name", f"e{i}", "--data-dir", f"{root}/etcd/e{i}",
            "--listen-client-urls", f"http://127.0.0.1:{client}",
            "--advertise-client-urls", f"http://127.0.0.1:{client}",
            "--listen-peer-urls", f"http://127.0.0.1:{peer}",
            "--initial-advertise-peer-urls", f"http://127.0.0.1:{peer}",
            "--initial-cluster", cluster, "--initial-cluster-token", run_id, "--initial-cluster-state", "new")))
    ctl = below(root, ds["etcdctl"])
    for op in (("endpoint", "health"), ("endpoint", "status"), ("member", "list")):
        rows.append(Command("etcd-" + "-".join(op), "ds", ("ip", "netns", "exec", ns, ctl,
            "--endpoints=http://127.0.0.1:12379,http://127.0.0.1:22379,http://127.0.0.1:32379",
            "--write-out=json", *op), phase='verify'))
    return rows


def ds_commands(ds, run_id):
    root = root_for("ds", run_id, ds["root"])
    ns = f"hwfirst-{run_id}"
    py, pxp2p = below(root, ds["python"]), below(root, ds["pxp2p"])
    socat = below(root, ds["socat"])
    driver = below(root, ds["driver"])
    release = below(root, ds["release"])
    rows = [Command("ds-scope", "ds", ("sudo", "-n", "systemd-run", "--scope",
        "--unit=" + ns, "--property=MemoryMax=256G", "--property=CPUQuota=800%",
        "nice", "-n", "19", py, driver, "--release", release,
        "--release-sha256-file", below(root, ds["release_sha256_file"]), "serve-relays", "--inside-scope"), phase='supervisor'),
        Command("netns-create", "ds", ("ip", "netns", "add", ns), phase='setup'),
        Command("netns-loopback", "ds", ("ip", "-n", ns, "link", "set", "lo", "up"), phase='setup'),
        Command("netns-own-address", "ds", ("ip", "-n", ns, "address", "add", "192.0.2.40/32", "dev", "lo"), phase='setup')]
    for port in PORTS:
        # socat forks only under the attached service owner. No published etcd,
        # host sysctl, DNAT, host networking or ambient network privilege needed.
        target = shlex.join(("ip", "netns", "exec", ns, socat, "STDIO", f"TCP4:127.0.0.1:{port}"))
        rows.append(Command(f"forward-{port}", "ds", (socat,
            f"TCP4-LISTEN:{port},bind=192.0.2.40,reuseaddr,fork,max-children=64", "EXEC:" + target)))
    rows.extend(etcd_commands(ds, run_id))
    for i in range(3):
        env = dict(MESH_DYN_RUN_DIR=root + "/run",
            MESH_DYN_ETCD_ENDPOINTS="http://127.0.0.1:12379,http://127.0.0.1:22379,http://127.0.0.1:32379",
            MESH_DYN_NODE_VOLUME=f"{root}/relays/r{i}", MESH_DYN_BLOB_DIR=f"{root}/relays/r{i}/blobs",
            MESH_DYN_STATE_DIR=f"{root}/relays/r{i}/control-state", MESH_DYN_CONTROL_KEY=root + "/credentials/control.key",
            MESH_DYN_PUBLIC_IP="192.0.2.40", MESH_DYN_PXP2P_PORT=str(19200+i),
            MESH_DYN_PXP2P=pxp2p, CUDA_VISIBLE_DEVICES="")
        peers = tuple(a for j in range(3) if j != i for a in
            ("--peer", f"192.0.2.40:{19100+j}=ds-r{j}"))
        rows.append(Command(f"relay-r{i}", "ds", ("ip", "netns", "exec", ns, py,
            "-m", "mesh.runtime.backbone.run_backbone", "--dyn-enable", "--region", f"ds-r{i}",
            "--port", str(19100+i), "--self", f"192.0.2.40:{19100+i}", *peers, "--workers", "4"),
            tuple(sorted(env.items()))))
    rows.append(Command("netns-remove", "ds", ("ip", "netns", "delete", ns), phase='teardown'))
    return rows


def inventory(document):
    run_id = document["run_id"]
    require(type(run_id) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", run_id), "safe run id required")
    require(set(document["nodes"]) == set(CLASSES), "exact three-node composition required")
    rows = ds_commands(document["ds"], run_id)
    for node in CLASSES:
        rows.append(participant(node, document["nodes"][node], run_id))
    return tuple(rows)
