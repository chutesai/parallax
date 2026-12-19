"""Local-on-Linux namespace execution.

The CLI calls this only with the plan's blockers. A missing host, seal,
artifact, live mover, native dial, or resource budget returns INCOMPLETE
and does not spawn. Granting the run is an owner act. This module does not
SSH, sudo, or allocate a host. Cleanup deletes only ids from the sealed lab.
"""

from __future__ import annotations

import os
import math
import platform
import subprocess
import time

from ops.qual.dyn_netqual.bundle import namespace_plan
from ops.qual.dyn_netqual.commands import native_accepts_bootstrap_source
from ops.qual.dyn_netqual.copyplan import ALLOWED_PRODUCER
from ops.qual.dyn_netqual.errors import PlanRejection
from ops.qual.dyn_netqual.topology import (
    FORWARD_CLEANUP_ID,
    cleanup_sequence,
    endpoint_namespace,
)

_BANNED = {"sudo", "ssh", "scp", "sftp", "gcloud", "flush", "pkill", "killall"}


class _Stop(Exception):
    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


def production_mounts(repo) -> dict:
    """Whether the native parser and the Q mover are the production symbols."""
    native = (repo / "pxp2p/src/parallax_node.rs").read_text(encoding="utf-8")
    from mesh.control.services.placement import Placement

    prepare = Placement.prepare
    mover = f"{prepare.__module__}.{prepare.__qualname__}"
    return {
        "native_bootstrap_source": native_accepts_bootstrap_source(native),
        "mover": mover,
        "mover_production": mover == ALLOWED_PRODUCER,
    }


def sealed_names(doc: dict) -> dict:
    ifaces = {row["id"] for row in doc["bridges"]}
    for row in doc["veths"]:
        ifaces.add(row["id"])
        ifaces.add(row["peer"])
    return {
        "ifaces": ifaces,
        "namespaces": {row["id"] for row in doc["namespaces"]},
        "table": doc["nat"]["rules"][0]["table"],
        "endpoints": {row["id"] for row in doc["participants"] + doc["relays"]},
    }


def assert_scoped(doc: dict, argv: list[str]) -> None:
    """Refuse a command that can touch a namespace or interface outside this lab."""
    from ops.qual.relay_authority import lab_address_class

    if not argv or not all(isinstance(token, str) for token in argv):
        raise PlanRejection("refused", "unscoped command")
    for token in argv:
        if token in _BANNED or token.startswith("sudo"):
            raise PlanRejection("refused", "unscoped command")
        if "::" in token or lab_address_class(token) in {"wildcard", "global"}:
            raise PlanRejection("refused", "unscoped command")
    names = sealed_names(doc)
    if argv[:2] == ["ip", "netns"] and argv[2] in {"add", "del"} and len(argv) == 4:
        if argv[3] not in names["namespaces"]:
            raise PlanRejection("refused", "unscoped namespace")
        return
    if argv[:2] == ["ip", "link"] and argv[2] in {"add", "set", "del"}:
        _host_link(names, argv)
        return
    if argv[:3] == ["ip", "netns", "exec"] and argv[3] in names["namespaces"]:
        _inner(doc, names, argv[4:])
        return
    raise PlanRejection("refused", "unscoped command")


def _host_link(names: dict, argv: list[str]) -> None:
    if argv[:3] == ["ip", "link", "add"] and "type" in argv and "veth" in argv:
        ident = argv[3]
        if ident not in names["ifaces"] or "peer" not in argv:
            raise PlanRejection("refused", "unscoped interface")
        peer = argv[argv.index("peer") + 2]
        if peer not in names["ifaces"]:
            raise PlanRejection("refused", "unscoped interface")
        return
    if argv[:3] == ["ip", "link", "set"] and "netns" in argv:
        if argv[3] not in names["ifaces"] or argv[-1] not in names["namespaces"]:
            raise PlanRejection("refused", "unscoped interface")
        return
    if argv == ["ip", "link", "del", argv[-1]] and argv[-1] in names["ifaces"]:
        return
    raise PlanRejection("refused", "unscoped interface")


def _inner(doc: dict, names: dict, argv: list[str]) -> None:
    if not argv:
        raise PlanRejection("refused", "unscoped command")
    if argv[:4] == ["ip", "link", "set", "lo"] and argv[-1:] == ["up"]:
        return
    if argv[:3] == ["ip", "link", "add"] and len(argv) >= 4 and argv[3] in names["ifaces"] and "bridge" in argv:
        return
    if argv[:3] == ["ip", "link", "set"] and any(token in names["ifaces"] for token in argv):
        return
    if argv[:3] == ["ip", "link", "del"] and len(argv) == 4 and argv[3] in names["ifaces"]:
        return
    if argv[:3] == ["ip", "addr", "add"] and any(token in names["ifaces"] for token in argv):
        return
    if argv[:3] == ["ip", "route", "add"] and "default" in argv:
        return
    if argv[:3] == ["ip", "route", "del"] and "default" in argv:
        return
    if argv[0] == "ip":
        raise PlanRejection("refused", "unscoped interface")
    if argv[:2] == ["sysctl", "-w"] and len(argv) == 3 and argv[2].startswith("net.ipv4.ip_forward="):
        if argv[2] not in {"net.ipv4.ip_forward=1", "net.ipv4.ip_forward=0"}:
            raise PlanRejection("refused", "unscoped sysctl")
        return
    if argv[0] == "nft":
        if names["table"] not in argv or "flush" in argv or "ruleset" in argv:
            raise PlanRejection("refused", "unscoped nft")
        return
    raise PlanRejection("refused", "unscoped command")


def cleanup_argv(doc: dict, cleanup_id: str, *, moved: dict | None = None) -> list[str]:
    """One delete command for a sealed id. Process ids are reaped by exact pid.

    A veth still on the host is deleted there. A moved endpoint is deleted in
    the namespace that received it. Nothing outside this lab is named.
    """
    if cleanup_id.startswith("proc:"):
        raise PlanRejection("refused", "process cleanup is pid-scoped")
    moved = moved or {}
    nat = next(row["id"] for row in doc["namespaces"] if row["role"] == "nat")
    if cleanup_id.startswith("ns:"):
        argv = ["ip", "netns", "del", cleanup_id[3:]]
    elif cleanup_id.startswith("route:"):
        endpoint = cleanup_id.split(":", 1)[1]
        argv = ["ip", "netns", "exec", endpoint_namespace(doc, endpoint), "ip", "route", "del", "default"]
    elif cleanup_id == FORWARD_CLEANUP_ID:
        argv = ["ip", "netns", "exec", nat, "sysctl", "-w", "net.ipv4.ip_forward=0"]
    elif cleanup_id == "nat:rule:nq-snat":
        rule = doc["nat"]["rules"][0]
        # nft deletes a rule by the handle from `nft -a list`, not by the add expression.
        argv = [
            "ip", "netns", "exec", nat, "nft", "-a", "list", "chain", "ip", rule["table"], rule["chain"],
        ]
    elif cleanup_id == "nat:chain:nq_t06":
        argv = ["ip", "netns", "exec", nat, "nft", "delete", "chain", "ip", "nq_t06", "postrouting"]
    elif cleanup_id == "nat:table:nq_t06":
        argv = ["ip", "netns", "exec", nat, "nft", "delete", "table", "ip", "nq_t06"]
    elif cleanup_id.startswith("veth:"):
        vid = cleanup_id.split(":", 1)[1]
        row = next(item for item in doc["veths"] if item["id"] == vid)
        if vid in moved:
            argv = ["ip", "netns", "exec", moved[vid], "ip", "link", "del", vid]
        elif row["peer"] in moved:
            argv = ["ip", "netns", "exec", moved[row["peer"]], "ip", "link", "del", row["peer"]]
        else:
            argv = ["ip", "link", "del", vid]
    elif cleanup_id.startswith("br:"):
        bid = cleanup_id.split(":", 1)[1]
        argv = ["ip", "netns", "exec", nat, "ip", "link", "del", bid]
    else:
        raise PlanRejection("refused", "unknown cleanup id")
    assert_scoped(doc, argv)
    return argv


def linux_subprocess_runner(doc: dict):
    """Subprocess runner for an owner Linux host. It refuses every other platform."""

    deadline = None
    cancel = None

    def bind_deadline(end, cancellation=None):
        nonlocal deadline, cancel
        deadline, cancel = end, cancellation

    def run(argv: list[str]) -> str:
        if platform.system() != "Linux" or os_euid() == 0:
            raise PlanRejection("refused", "platform-refused")
        assert_scoped(doc, argv)
        end = deadline if deadline is not None else time.monotonic() + 30
        # communicate reaps this exact child on failure, cancellation and timeout.
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as child:
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise _Stop('cancelled')
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise _Stop('timeout')
                    try:
                        stdout, stderr = child.communicate(timeout=min(.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, argv, stdout, stderr)
                return stdout
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate()

    run.bind_deadline = bind_deadline
    return run


def os_euid() -> int:
    return os.geteuid()


def _result(**extra) -> dict:
    body = {
        "schema": "dyn-netqual-exec-v1",
        "verdict": "INCOMPLETE",
        "t06_pass": False,
        "audit_closure": "OPEN",
        "sudo": False,
        "ssh": False,
        "spawned": False,
        "namespaces_changed": False,
        "stopping_cause": "execution-pending",
        "blockers": [],
        "invoked": [],
        "cleaned": [],
    }
    body.update(extra)
    return body


def execute_locally(
    doc: dict,
    *,
    observed: dict,
    blockers: list[str],
    runner,
    grant: bool = False,
    timeout_s: float = 30.0,
    cancel=None,
    now=None,
    authority=None,
    run_binding=None,
) -> dict:
    """Run the sealed namespace plan, or return without calling ``runner``.

    ``grant`` is false until the owner supplies the host and allows the run.
    Timeout and cancel clean up only ids this call started.
    """
    refused = list(blockers)
    system = (observed or {}).get("system", "")
    if not grant or system != "Linux" or blockers:
        if system != "Linux" and "platform-refused" not in refused:
            refused.insert(0, "platform-refused")
        if not grant and "execution-not-granted" not in refused:
            refused.append("execution-not-granted")
        if not refused:
            refused = ["execution-pending"]
        return _result(stopping_cause=refused[0], blockers=refused)
    if runner is None:
        raise PlanRejection("refused", "executor runner")
    clock = now or time.monotonic
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise PlanRejection('refused', 'invalid execution deadline')
    deadline = clock() + float(timeout_s)
    if hasattr(runner, 'bind_deadline'):
        runner.bind_deadline(time.monotonic() + float(timeout_s), cancel)
    started: list[str] = []
    invoked: list[list[str]] = []
    moved: dict[str, str] = {}
    cause = "mover-live-absent"
    cleanup_errors = []
    try:
        for cmd in namespace_plan(doc)["commands"]:
            if cancel is not None and cancel.is_set():
                raise _Stop("cancelled")
            if clock() >= deadline:
                raise _Stop("timeout")
            argv = list(cmd["argv"])
            assert_scoped(doc, argv)
            runner(argv)
            invoked.append(argv)
            if argv[:3] == ["ip", "link", "set"] and "netns" in argv:
                moved[argv[3]] = argv[-1]
            if cmd["cleanup_id"]:
                started.append(cmd["cleanup_id"])
        _refuse_process_spawn(doc, authority, run_binding)
    except _Stop as exc:
        cause = exc.cause
    except PlanRejection as exc:
        cause = exc.code
    except Exception:
        cause = "executor-failed"
    finally:
        # Teardown gets a separate bounded budget even when execution expired.
        if hasattr(runner, 'bind_deadline'):
            runner.bind_deadline(time.monotonic() + 10)
        cleaned = _cleanup(doc, started, runner, moved, errors=cleanup_errors)
    added = [item for item in started if item.startswith("ns:")]
    removed = [item for item in cleaned if item.startswith("ns:")]
    changed = bool(set(added) - set(removed))
    return _result(
        spawned=bool(invoked),
        namespaces_changed=changed,
        stopping_cause=cause,
        blockers=[cause],
        invoked=invoked,
        cleaned=cleaned,
        cleanup_errors=cleanup_errors,
    )


def _refuse_process_spawn(doc: dict, authority, run_binding) -> None:
    """Production argv comes from the sealed namespace and is not spawned here.

    The published topology has no package, run object, or pxp2p binary. A
    per-namespace localhost process is not shared-SNAT evidence. The live Q
    mover is still absent, so the copy leg does not run.
    """
    from ops.fleet.test_environment import sealed_namespace

    seal = sealed_namespace(doc, authority=authority, run_binding=run_binding)
    if seal.get("executed") or seal.get("namespaces_changed") or seal.get("ssh") or seal.get("dispatch") or seal.get("sudo"):
        raise PlanRejection("refused", "sealed namespace claims execution")
    if seal.get("linux_execution") is not False or seal.get("t06_pass") is not False:
        raise PlanRejection("refused", "sealed namespace claims execution")
    commands = seal.get("commands") or {}
    if commands.get("executed") is not False:
        raise PlanRejection("refused", "sealed namespace claims execution")
    raise _Stop("mover-live-absent")


def _cleanup(doc: dict, started: list[str], runner, moved: dict, *, errors=None) -> list[str]:
    cleaned = []
    wanted = set(started)
    for cleanup_id in cleanup_sequence(doc):
        if cleanup_id not in wanted:
            continue
        if cleanup_id.startswith("proc:"):
            continue
        try:
            argv = cleanup_argv(doc, cleanup_id, moved=moved)
            output = runner(argv)
            if cleanup_id == "nat:rule:nq-snat":
                _delete_snat_handles(doc, runner, output)
        except Exception as exc:
            if errors is not None:
                errors.append(dict(cleanup_id=cleanup_id, error=type(exc).__name__))
            continue
        cleaned.append(cleanup_id)
    return cleaned


def _snat_handles(output) -> list[str]:
    """Handles of snat rules. Chain and table comments are not rule handles."""
    if not isinstance(output, str):
        return []
    found = []
    for line in output.splitlines():
        body, _, comment = line.partition("#")
        if "snat" not in body or not comment.startswith(" handle "):
            continue
        handle = comment.split()[1] if len(comment.split()) >= 2 else ""
        if handle.isdigit():
            found.append(handle)
    return found


def _delete_snat_handles(doc: dict, runner, output) -> None:
    rule = doc["nat"]["rules"][0]
    nat = next(row["id"] for row in doc["namespaces"] if row["role"] == "nat")
    failures = []
    for handle in _snat_handles(output):
        argv = [
            "ip", "netns", "exec", nat, "nft", "delete", "rule", "ip",
            rule["table"], rule["chain"], "handle", handle,
        ]
        assert_scoped(doc, argv)
        try:
            runner(argv)
        except Exception as exc:
            failures.append(f'{handle}:{type(exc).__name__}')
    if failures:
        raise RuntimeError('SNAT teardown incomplete: ' + ','.join(failures))
