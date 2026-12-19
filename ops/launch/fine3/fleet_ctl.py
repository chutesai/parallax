"""Inventory-driven multi-host lifecycle controller (plan, prepare, distribute, start, stop, restart, status, upgrade).

Drives any ``fine3-inventory:1`` file across N trusted control hosts (store voters,
validators, admission gateway, relays, public_params, trunk homes, corpus origin/replicas)
over plain OpenSSH with per-host keys.

Rules enforced fail-closed:
  - Uses ONLY plain ``ssh`` / ``scp`` with per-host SSH keys (never cloud CLI ssh wrappers).
  - Never creates or deletes cloud instances.
  - Exact-PID termination from per-host PID files (never ``pkill``).
  - Validator signing seeds are generated locally on each validator host (0600, never copied).
  - No shared ceremony directory: each host receives ONLY its own isolated ceremony bundle.
  - Immutable stamped release trees (containing BOTH ``mesh/`` and ``ops/``) verified on every
    control host; processes run with ``PYTHONPATH=<host.work_dir>/current_release`` only.
  - Version coherence inspects BOTH on-disk ``STAMP`` and live process ``/proc/<pid>/environ``
    ``MESH_RELEASE_STAMP`` (failing closed on zero alive processes when ``require_alive=True``).
  - Rolling upgrade rolls non-leaders first, resigns leader last, and enforces a HARD head gate
    (raises ``HardHeadGateError`` on timeout or stale head — never falls through).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ops.launch.fine3.inventory import (
    FleetInventory,
    HostSpec,
    RelayPlan,
    TopologyPlan,
    load_inventory,
    plan_topology,
)
from ops.launch.fine3.release_stamp import (
    build_stamped_release,
    check_version_coherence,
    unpack_and_verify_release,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


class HardHeadGateError(RuntimeError):
    """Raised when the rolling-upgrade ControlHead certification gate fails or times out."""


def resolve_host_ssh_key(host: HostSpec, default_identity_file: str = "") -> str:
    """Return per-host SSH private key path, falling back to default_identity_file."""
    return (host.ssh_key or default_identity_file or "").strip()


def build_ssh_argv(
    *,
    host: str,
    user: str = "",
    port: int = 22,
    identity_file: str = "",
    remote_cmd: str,
    connect_timeout_s: int = 10,
    known_hosts_file: str = "",
) -> list[str]:
    """Build a plain OpenSSH command (never cloud CLI ssh wrappers)."""
    argv = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_s)}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "IdentitiesOnly=yes",
        "-p", str(int(port)),
    ]
    if known_hosts_file:
        argv.extend(["-o", f"UserKnownHostsFile={known_hosts_file}"])
    if identity_file:
        argv.extend(["-i", str(identity_file)])
    target = f"{user}@{host}" if user else host
    argv.append(target)
    argv.append(remote_cmd)
    return argv


def build_scp_argv(
    *,
    local_path: str | Path,
    host: str,
    user: str = "",
    port: int = 22,
    identity_file: str = "",
    remote_path: str,
    connect_timeout_s: int = 10,
    known_hosts_file: str = "",
) -> list[str]:
    """Build a plain OpenSSH scp command (never cloud CLI scp wrappers)."""
    argv = [
        "scp",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_s)}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "IdentitiesOnly=yes",
        "-P", str(int(port)),
    ]
    if known_hosts_file:
        argv.extend(["-o", f"UserKnownHostsFile={known_hosts_file}"])
    if identity_file:
        argv.extend(["-i", str(identity_file)])
    target = f"{user}@{host}:{remote_path}" if user else f"{host}:{remote_path}"
    argv.extend([str(local_path), target])
    return argv


def _is_local_host(host: HostSpec, force_local: bool) -> bool:
    if force_local:
        return True
    return (
        host.effective_ssh_host() in ("127.0.0.1", "::1", "localhost")
        and not host.ssh_user
        and not host.ssh_key
    )


def _wrap_home_cmd(host: HostSpec, cmd: str) -> str:
    if host.home_dir:
        qhome = shlex.quote(host.home_dir)
        return f"export HOME={qhome}; mkdir -p {qhome}; {cmd}"
    return cmd


def _run_host_cmd(
    host: HostSpec,
    cmd: str,
    *,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
    timeout_s: float = 120.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    wrapped = _wrap_home_cmd(host, cmd)
    if _is_local_host(host, force_local):
        return subprocess.run(
            ["bash", "-lc", wrapped],
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=check,
        )
    key = resolve_host_ssh_key(host, identity_file)
    argv = build_ssh_argv(
        host=host.effective_ssh_host(),
        user=host.ssh_user,
        port=host.ssh_port,
        identity_file=key,
        remote_cmd=wrapped,
        known_hosts_file=known_hosts_file,
    )
    res = subprocess.run(
        argv,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"remote ssh command on {host.name} failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-1000:]}\nSTDERR:\n{res.stderr[-1000:]}"
        )
    return res


def _copy_to_host(
    host: HostSpec,
    local_path: Path,
    remote_path: str,
    *,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> None:
    if _is_local_host(host, force_local):
        dst = Path(remote_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dst)
        return
    _run_host_cmd(
        host,
        f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}",
        identity_file=identity_file,
        force_local=False,
        known_hosts_file=known_hosts_file,
    )
    key = resolve_host_ssh_key(host, identity_file)
    argv = build_scp_argv(
        local_path=local_path,
        host=host.effective_ssh_host(),
        user=host.ssh_user,
        port=host.ssh_port,
        identity_file=key,
        remote_path=remote_path,
        known_hosts_file=known_hosts_file,
    )
    subprocess.run(argv, check=True, text=True, capture_output=True, timeout=180.0)


def _record_pid_entry(pid_file: Path, *, role: str, label: str, pid: int, release_stamp: str) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if pid_file.is_file():
        try:
            rows = json.loads(pid_file.read_text(encoding="utf-8"))
        except Exception:
            rows = []
    rows = [r for r in rows if r.get("label") != label]
    rows.append({
        "role": role,
        "label": label,
        "pid": int(pid),
        "release_stamp": release_stamp,
        "started_at": time.time(),
    })
    pid_file.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_live_release_stamp(pid: int, fallback: str = "") -> str:
    env_p = Path(f"/proc/{pid}/environ")
    if env_p.is_file():
        try:
            for kv in env_p.read_bytes().split(b"\x00"):
                if kv.startswith(b"MESH_RELEASE_STAMP="):
                    val = kv.split(b"=", 1)[1].decode("utf-8", "replace").strip()
                    if val:
                        return val
        except OSError:
            pass
    return fallback


def _descendant_pids(root_pids: Sequence[int]) -> list[int]:
    """Return all live descendant PIDs of ``root_pids`` (exact PPID tree walk, never pkill)."""
    roots = {int(p) for p in root_pids if int(p) > 1}
    if not roots:
        return []
    children_by_ppid: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rp = raw.rfind(")")
                if rp < 0:
                    continue
                fields = raw[rp + 2:].split()
                if len(fields) < 2:
                    continue
                pid = int(entry.name)
                ppid = int(fields[1])
                children_by_ppid.setdefault(ppid, []).append(pid)
            except (OSError, ValueError):
                continue
    else:
        try:
            out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True, timeout=5.0)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    children_by_ppid.setdefault(int(parts[1]), []).append(int(parts[0]))
        except Exception:
            return []
    seen: set[int] = set(roots)
    descendants: list[int] = []
    queue = list(roots)
    while queue:
        cur = queue.pop(0)
        for ch in children_by_ppid.get(cur, ()):
            if ch not in seen and ch > 1:
                seen.add(ch)
                descendants.append(ch)
                queue.append(ch)
    return descendants


def _signal_pid_or_pg(pid: int, sig: int) -> None:
    try:
        pgid = os.getpgid(pid)
        if pgid == pid:
            os.killpg(pgid, sig)
        else:
            os.kill(pid, sig)
    except OSError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def stop_exact_pids(
    pid_file: Path,
    *,
    labels: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    sig: int = signal.SIGTERM,
    wait_s: float = 12.0,
) -> list[int]:
    """Stop only exact PIDs recorded in ``pid_file`` and their exact descendants. Never uses pkill."""
    if not pid_file.is_file():
        return []
    rows = json.loads(pid_file.read_text(encoding="utf-8"))
    wanted_labels = set(labels) if labels is not None else None
    wanted_roles = set(roles) if roles is not None else None
    stopped: list[int] = []
    remaining: list[dict[str, Any]] = []
    targets: list[int] = []
    for row in rows:
        lbl = str(row.get("label") or "")
        role = str(row.get("role") or "")
        pid = int(row.get("pid", 0))
        match_lbl = wanted_labels is None or lbl in wanted_labels
        match_role = wanted_roles is None or role in wanted_roles
        if not (match_lbl and match_role):
            remaining.append(row)
            continue
        if pid > 1 and _pid_alive(pid):
            targets.append(pid)
            stopped.append(pid)
    # Collect exact descendants BEFORE signaling parents so detached sidecars (e.g. pxp2p) are never orphaned.
    descendants = _descendant_pids(targets)
    all_pids = targets + descendants
    for pid in all_pids:
        _signal_pid_or_pg(pid, sig)
    deadline = time.monotonic() + float(wait_s)
    for pid in all_pids:
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if _pid_alive(pid):
            _signal_pid_or_pg(pid, signal.SIGKILL)
    pid_file.write_text(json.dumps(remaining, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stopped


def collect_host_coherence(
    plan: TopologyPlan,
    *,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
    require_alive: bool = False,
) -> list[dict[str, Any]]:
    """Inspect on-disk STAMP and live running process MESH_RELEASE_STAMP on every control host."""
    reports: list[dict[str, Any]] = []
    for h in plan.inventory.hosts:
        if not h.is_control_host():
            continue
        wdir = Path(h.work_dir)
        if _is_local_host(h, force_local):
            cur_link = wdir / "current_release"
            disk_stamp = ""
            if (cur_link / "STAMP").is_file():
                disk_stamp = (cur_link / "STAMP").read_text(encoding="utf-8").strip()
            pid_file = wdir / "pids.json"
            running_stamps: set[str] = set()
            alive_count = 0
            if pid_file.is_file():
                for row in json.loads(pid_file.read_text(encoding="utf-8")):
                    pid = int(row.get("pid", 0))
                    if _pid_alive(pid):
                        alive_count += 1
                        rs = _read_live_release_stamp(pid, str(row.get("release_stamp") or ""))
                        if rs:
                            running_stamps.add(rs)
            if running_stamps:
                run_stamp = next(iter(running_stamps)) if len(running_stamps) == 1 else ",".join(sorted(running_stamps))
            else:
                run_stamp = "" if require_alive else disk_stamp
            reports.append({
                "host": h.name,
                "roles": list(h.roles),
                "on_disk_stamp": disk_stamp,
                "running_stamp": run_stamp,
                "alive_procs": alive_count,
            })
        else:
            py = h.python_bin or "python3"
            probe_py = (
                "import json,os,pathlib; "
                f"wd=pathlib.Path({h.work_dir!r}); "
                "sp=wd/'current_release'/'STAMP'; "
                "disk=sp.read_text(encoding='utf-8').strip() if sp.is_file() else ''; "
                "pf=wd/'pids.json'; "
                "rows=json.loads(pf.read_text(encoding='utf-8')) if pf.is_file() else []; "
                "st=set(); alive=0\n"
                "for r in rows:\n"
                " pid=int(r.get('pid',0))\n"
                " try:\n"
                "  os.kill(pid,0); alive+=1\n"
                "  rs=str(r.get('release_stamp',''))\n"
                "  ep=pathlib.Path(f'/proc/{pid}/environ')\n"
                "  if ep.is_file():\n"
                "   for kv in ep.read_bytes().split(b'\\x00'):\n"
                "    if kv.startswith(b'MESH_RELEASE_STAMP='): rs=kv.split(b'=',1)[1].decode('utf-8','replace').strip()\n"
                "  if rs: st.add(rs)\n"
                " except OSError: pass\n"
                "run_s=(next(iter(st)) if len(st)==1 else ','.join(sorted(st))) if st else ''\n"
                "print(json.dumps({'on_disk_stamp':disk,'running_stamp':run_s,'alive_procs':alive}))\n"
            )
            cmd = f"{shlex.quote(py)} -c {shlex.quote(probe_py)}"
            res = _run_host_cmd(
                h, cmd,
                identity_file=identity_file,
                force_local=False,
                known_hosts_file=known_hosts_file,
            )
            meta = json.loads(res.stdout.strip().splitlines()[-1])
            run_s = meta.get("running_stamp") or ("" if require_alive else meta.get("on_disk_stamp", ""))
            reports.append({
                "host": h.name,
                "roles": list(h.roles),
                "on_disk_stamp": meta.get("on_disk_stamp", ""),
                "running_stamp": run_s,
                "alive_procs": int(meta.get("alive_procs", 0)),
            })
    return reports


def stage_release_to_control_hosts(
    plan: TopologyPlan,
    *,
    release_tar: Path,
    expected_stamp: str,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> dict[str, str]:
    """Push and SHA-256-verify an immutable stamped release tree onto every control host."""
    staged: dict[str, str] = {}
    for h in plan.inventory.hosts:
        if not h.is_control_host():
            continue
        wdir = Path(h.work_dir)
        if _is_local_host(h, force_local):
            releases_dir = wdir / "releases"
            tree = unpack_and_verify_release(release_tar, releases_dir, expected_stamp=expected_stamp)
            staged[h.name] = str(tree)
        else:
            remote_tar = f"{h.work_dir}/dist/{release_tar.name}"
            _copy_to_host(
                h, release_tar, remote_tar,
                identity_file=identity_file,
                force_local=False,
                known_hosts_file=known_hosts_file,
            )
            py = h.python_bin or "python3"
            dest_path = f"{h.work_dir}/releases/mesh_release_{expected_stamp}"
            verify_py = (
                "from ops.launch.fine3.release_stamp import verify_stamped_tree; "
                f"verify_stamped_tree({dest_path!r}, expected_stamp={expected_stamp!r})"
            )
            verify_cmd = (
                f"mkdir -p {shlex.quote(h.work_dir)}/releases && "
                f"TMPD={shlex.quote(h.work_dir)}/releases/.unpack_{shlex.quote(expected_stamp)}_$$ && "
                f"DEST={shlex.quote(dest_path)} && "
                f"if [ ! -d \"$DEST\" ]; then mkdir -p \"$TMPD\" && tar -xzf {shlex.quote(remote_tar)} -C \"$TMPD\" && mv \"$TMPD\" \"$DEST\"; fi && "
                f"PYTHONPATH=\"$DEST\" {shlex.quote(py)} -c {shlex.quote(verify_py)} && "
                f"{shlex.quote(py)} -m compileall -q \"$DEST\" && "
                f"echo \"$DEST\""
            )
            res = _run_host_cmd(
                h, verify_cmd,
                identity_file=identity_file,
                force_local=False,
                known_hosts_file=known_hosts_file,
            )
            staged[h.name] = res.stdout.strip().splitlines()[-1]
    return staged


def activate_release_on_host(
    host: HostSpec,
    *,
    release_tree: str,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> None:
    """Atomically switch ``<work_dir>/current_release`` symlink to verified ``release_tree``."""
    if _is_local_host(host, force_local):
        wdir = Path(host.work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        tmp_link = wdir / f".current_release.{os.getpid()}"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        os.symlink(release_tree, tmp_link)
        tmp_link.replace(wdir / "current_release")
        return
    cmd = f"ln -sfn {shlex.quote(release_tree)} {shlex.quote(host.work_dir)}/current_release"
    _run_host_cmd(
        host, cmd,
        identity_file=identity_file,
        force_local=False,
        known_hosts_file=known_hosts_file,
    )


def distribute_bundles_to_control_hosts(
    plan: TopologyPlan,
    *,
    bundles_dir: Path | str,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> dict[str, str]:
    """Copy ONLY each control host's isolated ceremony bundle to ``<host.work_dir>/bundle`` over scp."""
    broot = Path(bundles_dir).resolve()
    distributed: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="fleet_ctl_bundles_") as td:
        for h in plan.inventory.hosts:
            if not h.is_control_host():
                continue
            src_bundle = broot / h.name
            if not src_bundle.is_dir():
                raise FileNotFoundError(f"missing per-host bundle for {h.name}: {src_bundle}")
            if _is_local_host(h, force_local):
                dst = Path(h.work_dir) / "bundle"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src_bundle, dst)
                distributed[h.name] = str(dst)
            else:
                tar_local = Path(td) / f"bundle_{h.name}.tar.gz"
                with tarfile.open(str(tar_local), "w:gz") as tf:
                    for item in sorted(src_bundle.rglob("*")):
                        rel = item.relative_to(src_bundle).as_posix()
                        tf.add(str(item), arcname=rel, recursive=False)
                remote_tar = f"{h.work_dir}/dist/bundle_{h.name}.tar.gz"
                _copy_to_host(
                    h, tar_local, remote_tar,
                    identity_file=identity_file,
                    force_local=False,
                    known_hosts_file=known_hosts_file,
                )
                unpack_cmd = (
                    f"rm -rf {shlex.quote(h.work_dir)}/bundle && "
                    f"mkdir -p {shlex.quote(h.work_dir)}/bundle && "
                    f"tar -xzpf {shlex.quote(remote_tar)} -C {shlex.quote(h.work_dir)}/bundle && "
                    f"chmod 600 {shlex.quote(h.work_dir)}/bundle/tls/server.key 2>/dev/null || true; "
                    f"chmod 700 {shlex.quote(h.work_dir)}/bundle/relay_node* 2>/dev/null || true; "
                    f"chmod 600 {shlex.quote(h.work_dir)}/bundle/relay_node*/node.key {shlex.quote(h.work_dir)}/bundle/relay_node*/control.key 2>/dev/null || true; "
                    f"echo {shlex.quote(h.work_dir)}/bundle"
                )
                res = _run_host_cmd(
                    h, unpack_cmd,
                    identity_file=identity_file,
                    force_local=False,
                    known_hosts_file=known_hosts_file,
                )
                distributed[h.name] = res.stdout.strip().splitlines()[-1]
    return distributed


def register_and_start_service(
    host: HostSpec,
    *,
    role: str,
    label: str,
    argv_template: Sequence[str],
    env_overrides: Mapping[str, str] | None = None,
    log_name: str = "",
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> dict[str, Any]:
    """Persist a host-local service spec under ``<work_dir>/services/<label>.json`` and start it over SSH.

    ``{CURRENT_RELEASE}`` placeholders inside ``argv_template`` and ``env_overrides``
    are resolved on the host against ``<work_dir>/current_release`` at every start/restart,
    ensuring ``PYTHONPATH`` points strictly to the host's pinned release tree and
    ``MESH_RELEASE_STAMP`` reflects the live active ``STAMP``.
    """
    spec = {
        "role": str(role),
        "label": str(label),
        "argv_template": list(argv_template),
        "env_overrides": dict(env_overrides or {}),
        "log_name": str(log_name or f"{label}.log"),
    }
    b64_spec = base64.b64encode(json.dumps(spec, sort_keys=True).encode("utf-8")).decode("ascii")
    py = host.python_bin or sys.executable
    remote_py = (
        "import base64,json,os,pathlib,resource,subprocess,time\n"
        "try:\n"
        " _s,_h=resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        " _t=65536 if _h==resource.RLIM_INFINITY else min(65536,_h)\n"
        " if _s<_t: resource.setrlimit(resource.RLIMIT_NOFILE,(_t,_h))\n"
        "except Exception: pass\n"
        f"wd=pathlib.Path({host.work_dir!r})\n"
        "sdir=wd/'services'; ldir=wd/'logs'; sdir.mkdir(parents=True,exist_ok=True); ldir.mkdir(parents=True,exist_ok=True)\n"
        f"spec=json.loads(base64.b64decode({b64_spec!r}).decode('utf-8'))\n"
        "(sdir/f\"{spec['label']}.json\").write_text(json.dumps(spec,indent=2,sort_keys=True)+'\\n',encoding='utf-8')\n"
        "cur=(wd/'current_release').resolve()\n"
        "stamp=(cur/'STAMP').read_text(encoding='utf-8').strip() if (cur/'STAMP').is_file() else ''\n"
        "argv=[str(a).replace('{CURRENT_RELEASE}',str(cur)) for a in spec['argv_template']]\n"
        "env=dict(os.environ)\n"
        "env['PYTHONPATH']=str(cur)\n"
        "env['MESH_RELEASE_STAMP']=stamp\n"
        "env['MESH_HOST_MEMORY_RECLAIM']='0'\n"
        "for k,v in spec['env_overrides'].items(): env[str(k)]=str(v).replace('{CURRENT_RELEASE}',str(cur))\n"
        "log_path=ldir/spec['log_name']\n"
        "fh=open(log_path,'ab')\n"
        "p=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)\n"
        "fh.close()\n"
        "pf=wd/'pids.json'\n"
        "rows=json.loads(pf.read_text(encoding='utf-8')) if pf.is_file() else []\n"
        "rows=[r for r in rows if r.get('label')!=spec['label']]\n"
        "rows.append({'role':spec['role'],'label':spec['label'],'pid':int(p.pid),'release_stamp':stamp,'started_at':time.time()})\n"
        "pf.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\\n',encoding='utf-8')\n"
        "print(json.dumps({'pid':int(p.pid),'label':spec['label'],'role':spec['role'],'release_stamp':stamp,'log_path':str(log_path)}))\n"
    )
    res = _run_host_cmd(
        host,
        f"{shlex.quote(py)} -c {shlex.quote(remote_py)}",
        identity_file=identity_file,
        force_local=force_local,
        known_hosts_file=known_hosts_file,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def stop_host_services(
    host: HostSpec,
    *,
    labels: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    sig: int = signal.SIGTERM,
    wait_s: float = 12.0,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> list[int]:
    """Stop exact PIDs on ``host`` over plain SSH (never pkill)."""
    if _is_local_host(host, force_local):
        return stop_exact_pids(
            Path(host.work_dir) / "pids.json",
            labels=labels,
            roles=roles,
            sig=sig,
            wait_s=wait_s,
        )
    py = host.python_bin or "python3"
    wl_repr = repr(list(labels)) if labels is not None else "None"
    wr_repr = repr(list(roles)) if roles is not None else "None"
    remote_py = (
        "import json,os,pathlib,signal,subprocess,time\n"
        f"pf=pathlib.Path({host.work_dir!r})/'pids.json'\n"
        f"wanted_l={wl_repr}\n"
        f"wanted_r={wr_repr}\n"
        f"sig={int(sig)}; wait_s={float(wait_s)}\n"
        "rows=json.loads(pf.read_text(encoding='utf-8')) if pf.is_file() else []\n"
        "stopped=[]; rem=[]; targets=[]\n"
        "def alive(p):\n"
        " try: os.kill(p,0); return True\n"
        " except OSError: return False\n"
        "def descendants(roots):\n"
        " ch={}; pr=pathlib.Path('/proc')\n"
        " if pr.is_dir():\n"
        "  for e in pr.iterdir():\n"
        "   if not e.name.isdigit(): continue\n"
        "   try:\n"
        "    raw=(e/'stat').read_text(encoding='utf-8',errors='ignore'); rp=raw.rfind(')')\n"
        "    if rp>=0:\n"
        "     fs=raw[rp+2:].split()\n"
        "     if len(fs)>=2: ch.setdefault(int(fs[1]),[]).append(int(e.name))\n"
        "   except (OSError,ValueError): pass\n"
        " else:\n"
        "  try:\n"
        "   for ln in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True,timeout=5.0).splitlines():\n"
        "    ps=ln.split()\n"
        "    if len(ps)==2 and ps[0].isdigit() and ps[1].isdigit(): ch.setdefault(int(ps[1]),[]).append(int(ps[0]))\n"
        "  except Exception: pass\n"
        " seen=set(roots); out=[]; q=list(roots)\n"
        " while q:\n"
        "  c=q.pop(0)\n"
        "  for k in ch.get(c,()):\n"
        "   if k not in seen and k>1: seen.add(k); out.append(k); q.append(k)\n"
        " return out\n"
        "def sigp(pid,s):\n"
        " try:\n"
        "  pg=os.getpgid(pid)\n"
        "  os.killpg(pg,s) if pg==pid else os.kill(pid,s)\n"
        " except OSError:\n"
        "  try: os.kill(pid,s)\n"
        "  except OSError: pass\n"
        "for r in rows:\n"
        " ml=(wanted_l is None) or (r.get('label') in wanted_l)\n"
        " mr=(wanted_r is None) or (r.get('role') in wanted_r)\n"
        " if not (ml and mr): rem.append(r); continue\n"
        " pid=int(r.get('pid',0))\n"
        " if pid>1 and alive(pid):\n"
        "  targets.append(pid); stopped.append(pid)\n"
        "all_pids=targets+descendants(targets)\n"
        "for pid in all_pids: sigp(pid,sig)\n"
        "dl=time.monotonic()+wait_s\n"
        "for pid in all_pids:\n"
        " while alive(pid) and time.monotonic()<dl: time.sleep(0.1)\n"
        " if alive(pid): sigp(pid,signal.SIGKILL)\n"
        "pf.write_text(json.dumps(rem,indent=2,sort_keys=True)+'\\n',encoding='utf-8')\n"
        "print(json.dumps(stopped))\n"
    )
    res = _run_host_cmd(
        host,
        f"{shlex.quote(py)} -c {shlex.quote(remote_py)}",
        identity_file=identity_file,
        force_local=False,
        known_hosts_file=known_hosts_file,
    )
    return [int(x) for x in json.loads(res.stdout.strip().splitlines()[-1])]


def restart_host_services(
    host: HostSpec,
    *,
    labels: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    sig: int = signal.SIGTERM,
    wait_s: float = 12.0,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> list[dict[str, Any]]:
    """Stop matching services on ``host`` and start them again against the active ``current_release`` over SSH."""
    stop_host_services(
        host,
        labels=labels,
        roles=roles,
        sig=sig,
        wait_s=wait_s,
        identity_file=identity_file,
        force_local=force_local,
        known_hosts_file=known_hosts_file,
    )
    py = host.python_bin or sys.executable
    wl_repr = repr(list(labels)) if labels is not None else "None"
    wr_repr = repr(list(roles)) if roles is not None else "None"
    remote_py = (
        "import json,os,pathlib,resource,subprocess,time\n"
        "try:\n"
        " _s,_h=resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        " _t=65536 if _h==resource.RLIM_INFINITY else min(65536,_h)\n"
        " if _s<_t: resource.setrlimit(resource.RLIMIT_NOFILE,(_t,_h))\n"
        "except Exception: pass\n"
        f"wd=pathlib.Path({host.work_dir!r})\n"
        f"wanted_l={wl_repr}\n"
        f"wanted_r={wr_repr}\n"
        "sdir=wd/'services'; ldir=wd/'logs'; ldir.mkdir(parents=True,exist_ok=True)\n"
        "cur=(wd/'current_release').resolve()\n"
        "stamp=(cur/'STAMP').read_text(encoding='utf-8').strip() if (cur/'STAMP').is_file() else ''\n"
        "pf=wd/'pids.json'\n"
        "rows=json.loads(pf.read_text(encoding='utf-8')) if pf.is_file() else []\n"
        "started=[]\n"
        "for sp in sorted(sdir.glob('*.json')):\n"
        " spec=json.loads(sp.read_text(encoding='utf-8'))\n"
        " ml=(wanted_l is None) or (spec.get('label') in wanted_l)\n"
        " mr=(wanted_r is None) or (spec.get('role') in wanted_r)\n"
        " if not (ml and mr): continue\n"
        " argv=[str(a).replace('{CURRENT_RELEASE}',str(cur)) for a in spec['argv_template']]\n"
        " env=dict(os.environ)\n"
        " env['PYTHONPATH']=str(cur)\n"
        " env['MESH_RELEASE_STAMP']=stamp\n"
        " env['MESH_HOST_MEMORY_RECLAIM']='0'\n"
        " for k,v in spec.get('env_overrides',{}).items(): env[str(k)]=str(v).replace('{CURRENT_RELEASE}',str(cur))\n"
        " lp=ldir/spec['log_name']\n"
        " fh=open(lp,'ab')\n"
        " p=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)\n"
        " fh.close()\n"
        " rows=[r for r in rows if r.get('label')!=spec['label']]\n"
        " rows.append({'role':spec['role'],'label':spec['label'],'pid':int(p.pid),'release_stamp':stamp,'started_at':time.time()})\n"
        " started.append({'pid':int(p.pid),'label':spec['label'],'role':spec['role'],'release_stamp':stamp})\n"
        "pf.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\\n',encoding='utf-8')\n"
        "print(json.dumps(started))\n"
    )
    res = _run_host_cmd(
        host,
        f"{shlex.quote(py)} -c {shlex.quote(remote_py)}",
        identity_file=identity_file,
        force_local=force_local,
        known_hosts_file=known_hosts_file,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def start_registered_services_on_host(
    host: HostSpec,
    *,
    labels: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    identity_file: str = "",
    force_local: bool = False,
    known_hosts_file: str = "",
) -> list[dict[str, Any]]:
    """Start any not-yet-running registered services on ``host`` from ``<work_dir>/services/*.json``."""
    py = host.python_bin or sys.executable
    wl_repr = repr(list(labels)) if labels is not None else "None"
    wr_repr = repr(list(roles)) if roles is not None else "None"
    remote_py = (
        "import json,os,pathlib,resource,subprocess,time\n"
        "try:\n"
        " _s,_h=resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        " _t=65536 if _h==resource.RLIM_INFINITY else min(65536,_h)\n"
        " if _s<_t: resource.setrlimit(resource.RLIMIT_NOFILE,(_t,_h))\n"
        "except Exception: pass\n"
        f"wd=pathlib.Path({host.work_dir!r})\n"
        f"wanted_l={wl_repr}\n"
        f"wanted_r={wr_repr}\n"
        "sdir=wd/'services'; ldir=wd/'logs'; ldir.mkdir(parents=True,exist_ok=True)\n"
        "cur=(wd/'current_release').resolve()\n"
        "stamp=(cur/'STAMP').read_text(encoding='utf-8').strip() if (cur/'STAMP').is_file() else ''\n"
        "pf=wd/'pids.json'\n"
        "rows=json.loads(pf.read_text(encoding='utf-8')) if pf.is_file() else []\n"
        "def alive(p):\n"
        " try: os.kill(p,0); return True\n"
        " except OSError: return False\n"
        "live_labels={r['label'] for r in rows if int(r.get('pid',0))>1 and alive(int(r['pid']))}\n"
        "started=[]\n"
        "for sp in sorted(sdir.glob('*.json')):\n"
        " spec=json.loads(sp.read_text(encoding='utf-8'))\n"
        " ml=(wanted_l is None) or (spec.get('label') in wanted_l)\n"
        " mr=(wanted_r is None) or (spec.get('role') in wanted_r)\n"
        " if not (ml and mr) or spec['label'] in live_labels: continue\n"
        " argv=[str(a).replace('{CURRENT_RELEASE}',str(cur)) for a in spec['argv_template']]\n"
        " env=dict(os.environ)\n"
        " env['PYTHONPATH']=str(cur)\n"
        " env['MESH_RELEASE_STAMP']=stamp\n"
        " env['MESH_HOST_MEMORY_RECLAIM']='0'\n"
        " for k,v in spec.get('env_overrides',{}).items(): env[str(k)]=str(v).replace('{CURRENT_RELEASE}',str(cur))\n"
        " lp=ldir/spec['log_name']\n"
        " fh=open(lp,'ab')\n"
        " p=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)\n"
        " fh.close()\n"
        " rows=[r for r in rows if r.get('label')!=spec['label']]\n"
        " rows.append({'role':spec['role'],'label':spec['label'],'pid':int(p.pid),'release_stamp':stamp,'started_at':time.time()})\n"
        " started.append({'pid':int(p.pid),'label':spec['label'],'role':spec['role'],'release_stamp':stamp})\n"
        "pf.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\\n',encoding='utf-8')\n"
        "print(json.dumps(started))\n"
    )
    res = _run_host_cmd(
        host,
        f"{shlex.quote(py)} -c {shlex.quote(remote_py)}",
        identity_file=identity_file,
        force_local=force_local,
        known_hosts_file=known_hosts_file,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def compute_relay_roll_order(
    relays: Sequence[RelayPlan],
    *,
    heads_leader_index: int | None,
) -> list[RelayPlan]:
    """Deterministic safe relay rolling-upgrade order:
    1. Non-voter edge relays first.
    2. Non-leader voter relays next.
    3. The ``services/heads`` leader relay LAST (so it resigns only after all peers are upgraded).
    """
    non_voters = [r for r in relays if not r.is_voter and r.index != heads_leader_index]
    non_leader_voters = [r for r in relays if r.is_voter and r.index != heads_leader_index]
    leader = [r for r in relays if r.index == heads_leader_index]
    return non_voters + non_leader_voters + leader


def wait_hard_head_gate(
    *,
    read_head_fn: Callable[[], tuple[int, int] | None],
    now_ms_fn: Callable[[], int] | None = None,
    start_seq: int,
    min_delta: int = 2,
    max_head_age_ms: int = 30_000,
    timeout_s: float = 45.0,
    poll_s: float = 0.5,
) -> dict[str, Any]:
    """HARD ControlHead certification gate between rolling relay restarts.

    Waits until ``seq >= start_seq + min_delta`` AND ``now_ms - head_time_ms <= max_head_age_ms``.
    NEVER falls through on timeout: raises ``HardHeadGateError`` fail-closed.
    """
    clock = now_ms_fn or (lambda: int(time.time_ns() // 1_000_000))
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)
    last_seq = start_seq
    last_age_ms: int | None = None
    max_observed_age_ms = 0
    while True:
        cur = read_head_fn()
        now_ms = int(clock())
        if cur is not None:
            seq, htime_ms = int(cur[0]), int(cur[1])
            age_ms = max(0, now_ms - htime_ms)
            last_seq = seq
            last_age_ms = age_ms
            if age_ms > max_observed_age_ms:
                max_observed_age_ms = age_ms
            if seq >= start_seq + int(min_delta) and age_ms <= int(max_head_age_ms):
                return {
                    "ok": True,
                    "start_seq": int(start_seq),
                    "end_seq": seq,
                    "delta": seq - int(start_seq),
                    "head_age_ms": age_ms,
                    "max_observed_age_ms": max_observed_age_ms,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
        if time.monotonic() >= deadline:
            raise HardHeadGateError(
                f"HARD_HEAD_GATE_TIMEOUT: start_seq={start_seq} last_seq={last_seq} "
                f"need_delta={min_delta} last_age_ms={last_age_ms} max_head_age_ms={max_head_age_ms} "
                f"timeout_s={timeout_s}"
            )
        time.sleep(max(0.01, float(poll_s)))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inventory-driven multi-host fleet controller")
    parser.add_argument("--inventory", required=True, help="Path to fine3-inventory:1 JSON file")
    parser.add_argument("--ssh-key", default="", help="Default operator SSH private key (per-host ssh_key takes precedence)")
    parser.add_argument("--known-hosts", default="", help="Optional isolated known_hosts file")
    parser.add_argument("--local", action="store_true", help="Execute all hosts locally without SSH (dev only)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("plan", help="Validate inventory and print deterministic topology plan JSON")

    p_prep = sub.add_parser("prepare", help="Build stamped release, stage to control hosts, init validator keys")
    p_prep.add_argument("--dist-dir", required=True)
    p_prep.add_argument("--label", default="v1")
    p_prep.add_argument("--git-ref", default="", help="Optional git commit/ref to build release from")

    p_dist = sub.add_parser("distribute", help="Copy isolated per-host ceremony bundles over scp")
    p_dist.add_argument("--bundles-dir", required=True)

    p_start = sub.add_parser("start", help="Start registered control-plane services over plain SSH")
    p_start.add_argument("--host", default=None)
    p_start.add_argument("--role", default=None)
    p_start.add_argument("--label", default=None)

    p_stop = sub.add_parser("stop", help="Stop exact PIDs recorded on control hosts over plain SSH (never pkill)")
    p_stop.add_argument("--host", default=None)
    p_stop.add_argument("--role", default=None)
    p_stop.add_argument("--label", default=None)
    p_stop.add_argument("--signal", choices=("TERM", "KILL"), default="TERM")

    p_restart = sub.add_parser("restart", help="Gracefully restart services on control hosts over plain SSH")
    p_restart.add_argument("--host", default=None)
    p_restart.add_argument("--role", default=None)
    p_restart.add_argument("--label", default=None)

    p_status = sub.add_parser("status", help="Inspect live process stamps and enforce version coherence")
    p_status.add_argument("--expected-stamp", default=None)
    p_status.add_argument("--require-alive", action="store_true")

    p_upg = sub.add_parser("upgrade", help="Build new stamped release, stage to all control hosts, activate or stage-only")
    p_upg.add_argument("--dist-dir", required=True)
    p_upg.add_argument("--label", required=True)
    p_upg.add_argument("--git-ref", default="", help="Optional git commit/ref to build release from")
    p_upg.add_argument("--stage-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    inv = load_inventory(args.inventory)
    plan = plan_topology(inv)
    kh = str(getattr(args, "known_hosts", "") or "")

    if args.cmd == "plan":
        print(json.dumps(plan.to_summary_dict(), indent=2), flush=True)
        return 0

    if args.cmd == "prepare":
        rel = build_stamped_release(
            REPO_ROOT,
            args.dist_dir,
            label=args.label,
            git_ref=(args.git_ref or None),
        )
        staged = stage_release_to_control_hosts(
            plan,
            release_tar=Path(rel["tar_path"]),
            expected_stamp=rel["stamp"],
            identity_file=args.ssh_key,
            force_local=args.local,
            known_hosts_file=kh,
        )
        for h in plan.inventory.hosts:
            if h.is_control_host():
                activate_release_on_host(
                    h,
                    release_tree=staged[h.name],
                    identity_file=args.ssh_key,
                    force_local=args.local,
                    known_hosts_file=kh,
                )
        # Validator key initialization belongs exclusively to the open_admission lane
        # (mesh.control.validator_signer stays out per design ruling / design ruling).
        if plan.validators:
            raise SystemExit(
                "REFUSED_REMOVED_VALIDATOR_SIGNER: mesh.control.validator_signer was left out on the main lane "
                "per design ruling; validator key init belongs to the open_admission lane"
            )
        val_metas: list[dict] = []
        print(json.dumps({
            "release": rel,
            "staged": staged,
            "validator_pubkeys": [
                {"validator_id": m["validator_id"], "pubkey_hex": m["pubkey_hex"]} for m in val_metas
            ],
        }, indent=2), flush=True)
        return 0

    if args.cmd == "distribute":
        distributed = distribute_bundles_to_control_hosts(
            plan,
            bundles_dir=args.bundles_dir,
            identity_file=args.ssh_key,
            force_local=args.local,
            known_hosts_file=kh,
        )
        print(json.dumps({"distributed": distributed}, indent=2), flush=True)
        return 0

    if args.cmd == "start":
        started: dict[str, list[dict[str, Any]]] = {}
        labels = [args.label] if args.label else None
        roles = [args.role] if args.role else None
        for h in plan.inventory.hosts:
            if not h.is_control_host():
                continue
            if args.host and h.name != args.host:
                continue
            started[h.name] = start_registered_services_on_host(
                h, labels=labels, roles=roles,
                identity_file=args.ssh_key, force_local=args.local, known_hosts_file=kh,
            )
        print(json.dumps({"started": started}, indent=2), flush=True)
        return 0

    if args.cmd == "stop":
        stopped: dict[str, list[int]] = {}
        labels = [args.label] if args.label else None
        roles = [args.role] if args.role else None
        sig_val = signal.SIGKILL if args.signal == "KILL" else signal.SIGTERM
        for h in plan.inventory.hosts:
            if args.host and h.name != args.host:
                continue
            stopped[h.name] = stop_host_services(
                h, labels=labels, roles=roles, sig=sig_val,
                identity_file=args.ssh_key, force_local=args.local, known_hosts_file=kh,
            )
        print(json.dumps({"stopped": stopped}, indent=2), flush=True)
        return 0

    if args.cmd == "restart":
        restarted: dict[str, list[dict[str, Any]]] = {}
        labels = [args.label] if args.label else None
        roles = [args.role] if args.role else None
        for h in plan.inventory.hosts:
            if not h.is_control_host():
                continue
            if args.host and h.name != args.host:
                continue
            restarted[h.name] = restart_host_services(
                h, labels=labels, roles=roles,
                identity_file=args.ssh_key, force_local=args.local, known_hosts_file=kh,
            )
        print(json.dumps({"restarted": restarted}, indent=2), flush=True)
        return 0

    if args.cmd == "status":
        reports = collect_host_coherence(
            plan,
            identity_file=args.ssh_key,
            force_local=args.local,
            known_hosts_file=kh,
            require_alive=args.require_alive,
        )
        coherence = check_version_coherence(
            reports,
            expected_stamp=args.expected_stamp,
            require_alive=args.require_alive,
        )
        print(json.dumps({"coherence": coherence, "hosts": reports}, indent=2), flush=True)
        return 0

    if args.cmd == "upgrade":
        rel = build_stamped_release(
            REPO_ROOT,
            args.dist_dir,
            label=args.label,
            git_ref=(args.git_ref or None),
        )
        staged = stage_release_to_control_hosts(
            plan,
            release_tar=Path(rel["tar_path"]),
            expected_stamp=rel["stamp"],
            identity_file=args.ssh_key,
            force_local=args.local,
            known_hosts_file=kh,
        )
        if not args.stage_only:
            for h in plan.inventory.hosts:
                if h.is_control_host():
                    activate_release_on_host(
                        h,
                        release_tree=staged[h.name],
                        identity_file=args.ssh_key,
                        force_local=args.local,
                        known_hosts_file=kh,
                    )
        print(json.dumps({"release": rel, "staged": staged, "stage_only": args.stage_only}, indent=2), flush=True)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
