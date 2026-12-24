#!/usr/bin/env python3
"""``fleetctl preflight --inventory INV``: the facts of every host of an inventory, before anything is planned
or touched.

It needs no plan directory and changes nothing on a host. Everything goes through the kit's transport (plain
ssh, a bash script on standard input). Per host it reads: reachability and ``sudo -n``; operating system,
kernel and architecture; cores and memory; every disk and the file system of ``data_dir``; time
synchronisation and the offset of the host's clock to the operator's; python3 and the programs bootstrap
needs; the ports of the plan that something already listens on; the addresses on the host's interfaces
(which decides ``public_on_nic``: the kit asks no outside service what the host's public address is).
Between every ordered pair of hosts it starts a short-lived listener on a free high port of the destination
(a python3 process that ends by itself after ``LISTENER_LIFE_S`` and is ended by exact pid as soon as the
pair is measured), connects from the source to the destination's private address, and, as a fact only, to
its public address.

Output: one table, one line a finding (``PREFLIGHT_OK``, ``PREFLIGHT_WARN``, ``PREFLIGHT_REFUSED_<CODE>``), the
layout facts to paste into the inventory, every mismatch with the inventory, and ``preflight.json``. The exit
code is 1 when anything is refused.

What a refusal means here: bootstrap or a role would fail on this host as it is (the same conditions
bootstrap refuses, found before the release is copied), or two trusted hosts cannot talk on the private
network. A finding about a PUBLIC address is never a refusal: a cloud rule may block a high port by design.
"""
from __future__ import annotations

import json
import re
import shlex
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ops.launch.fine3.fleet import plan as PL  # noqa: E402
from ops.launch.fine3.fleet.transport import Transport, transport_for  # noqa: E402

SCHEMA = "fine3-fleet-preflight:1"
MAX_CLOCK_OFFSET_S = 2.0          # the same limit bootstrap refuses at
LISTENER_LIFE_S = 120             # a listener that was not ended ends itself
CONNECTS = 3
CONNECT_TIMEOUT_S = 3
EXPECTED_OS = "Ubuntu 24.04"
UNKNOWN = "unknown"


# ------------------------------------------------------------------------------------------- scripts
def probe_script(*, data_dir: str, firewall_file: str, units_dir: str, run_name: str,
                 resolve_names: list[str] | None = None) -> str:
    """Everything read on one host, in one script. It only reads: no file, directory, rule or process is
    made. A program that is not there gives ``unknown``, never an error."""
    names_str = " ".join(str(n) for n in (resolve_names or []) if n)
    head = [f"DATA_DIR={shlex.quote(data_dir)}", f"FW={shlex.quote(firewall_file)}",
            f"UNITS={shlex.quote(units_dir)}", f"RUN={shlex.quote(run_name)}",
            f"RESOLVE_NAMES={shlex.quote(names_str)}"]
    return "\n".join(head) + "\n" + _PROBE


_PROBE = r'''
set -u
export LC_ALL=C
PATH="$PATH:/usr/sbin:/sbin"
f() { printf 'FACT %s=%s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }
f user "$(id -un)"
f kernel_name "$(uname -s)"
if [ -r /etc/os-release ]; then f os "$(. /etc/os-release; echo "${NAME:-?} ${VERSION_ID:-?}")"; else f os "$(uname -s) $(uname -r)"; fi
f kernel "$(uname -r)"
A="$(uname -m)"; [ "$A" = arm64 ] && A=aarch64; [ "$A" = amd64 ] && A=x86_64
f arch "$A"
f cores "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo unknown)"
if [ -r /proc/meminfo ]; then f memory_kib "$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
elif M="$(sysctl -n hw.memsize 2>/dev/null)" && [ -n "$M" ]; then f memory_kib "$((M / 1024))"
else f memory_kib unknown; fi
if sudo -n true 2>/dev/null; then f sudo yes; else f sudo no; fi
if have timedatectl && S="$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" && [ -n "$S" ]; then f time_synced "$S"; else f time_synced unknown; fi
if have python3 && V="$(python3 -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" && [ -n "$V" ]; then f python3 "$V"; else f python3 missing; fi
for t in iptables-restore ip6tables-restore systemctl curl tar ss ip lsblk; do
  if have "$t"; then f "tool_$t" yes; else f "tool_$t" no; fi
done
if [ -d /run/systemd/system ]; then f systemd yes; else f systemd no; fi
if have ufw && sudo -n ufw status 2>/dev/null | grep -q '^Status: active'; then f ufw active; else f ufw "not active or not readable"; fi
if have iptables && P="$(sudo -n iptables -S INPUT 2>/dev/null | head -1)" && [ -n "$P" ]; then f input_policy "$P"; else f input_policy unknown; fi
if [ -f "$FW" ]; then f kit_firewall_file yes; else f kit_firewall_file no; fi
if ls "$UNITS"/mesh-"$RUN"-*.service >/dev/null 2>&1; then f kit_units yes; else f kit_units no; fi
if [ -r /proc/sys/net/core/rmem_max ]; then f rmem_max "$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo unknown)"; else f rmem_max unknown; fi
if [ -r /proc/sys/net/core/wmem_max ]; then f wmem_max "$(cat /proc/sys/net/core/wmem_max 2>/dev/null || echo unknown)"; else f wmem_max unknown; fi
if [ -w /etc/hosts ] || sudo -n test -w /etc/hosts 2>/dev/null; then f hosts_writable yes; else f hosts_writable no; fi
if have cargo; then f tool_cargo yes; else f tool_cargo no; fi
echo "@@RESOLVE"
if [ -n "${RESOLVE_NAMES:-}" ] && have python3; then
  python3 -c 'import socket,sys
for n in sys.argv[1:]:
    try: print(n, socket.gethostbyname(n))
    except Exception as e: print(n, "UNRESOLVED")' $RESOLVE_NAMES 2>/dev/null || true
fi
echo "@@LISTEN"
if have ss; then ss -ltnH 2>/dev/null || echo UNKNOWN
elif have netstat || have lsof; then
  # not Linux: netstat, and lsof beside it (on macOS netstat shows no sockets to some callers; lsof shows the
  # caller's own processes)
  have netstat && netstat -an 2>/dev/null | grep -i '^tcp' | grep -i listen
  have lsof && lsof -nP -iTCP -sTCP:LISTEN 2>/dev/null | grep '(LISTEN)'
  true
else echo UNKNOWN; fi
echo "@@ADDR"
if have ip; then ip -4 -o addr show 2>/dev/null | awk '{print $2, $4}'
elif have ifconfig; then ifconfig 2>/dev/null | awk '/inet /{print "if", $2}'
else echo UNKNOWN; fi
echo "@@DF"
df -Pk 2>/dev/null | tail -n +2
echo "@@ROOT"
df -Pk / 2>/dev/null | tail -1
echo "@@DATA"
if [ -z "$DATA_DIR" ]; then echo NONE; elif [ -d "$DATA_DIR" ]; then df -Pk "$DATA_DIR" 2>/dev/null | tail -1; else echo MISSING; fi
echo "@@LSBLK"
if have lsblk; then lsblk -b -P -o NAME,SIZE,TYPE,PKNAME,MOUNTPOINT 2>/dev/null || echo UNKNOWN; else echo UNKNOWN; fi
echo "@@END"
echo PROBE_DONE
'''

CLOCK_SCRIPT = "python3 -c 'import time; print(repr(time.time()))' 2>/dev/null || date +%s\n"

_LISTENER_CODE = ("import signal,socket,sys\n"
                  "signal.alarm(int(sys.argv[3]))\n"
                  "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
                  "s.bind(('0.0.0.0',int(sys.argv[2]))); s.listen(64)\n"
                  "while True:\n"
                  "    c,_=s.accept(); c.close()\n")


def listener_start_script(marker: str, life_s: int = LISTENER_LIFE_S) -> str:
    """Start the listener of one destination host: a free high port chosen by the host, a python3 process in
    the background whose command line carries ``marker``; prints ``LISTENER pid=N port=N up=yes|no``.
    Nothing is written anywhere: its three standard streams are /dev/null."""
    return "\n".join([
        "set -u",
        "command -v python3 >/dev/null 2>&1 || { echo 'LISTENER_FAILED no python3 on this host'; exit 0; }",
        "PORT=\"$(python3 -c 'import socket; s=socket.socket(); s.bind((\"0.0.0.0\",0)); print(s.getsockname()[1])')\" "
        "|| { echo 'LISTENER_FAILED no free port'; exit 0; }",
        f"nohup python3 -c {shlex.quote(_LISTENER_CODE)} {shlex.quote(marker)} \"$PORT\" {int(life_s)} >/dev/null 2>&1 </dev/null &",
        "PID=$!",
        "UP=no",
        "for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40; do",
        "  if python3 -c 'import socket,sys; socket.create_connection((\"127.0.0.1\",int(sys.argv[1])),1).close()' \"$PORT\" 2>/dev/null; then UP=yes; break; fi",
        "  sleep 0.1",
        "done",
        "echo \"LISTENER pid=$PID port=$PORT up=$UP\"",
        ""])


def listener_end_script(pid: int, marker: str) -> str:
    """End the listener by its exact pid, and only if that pid still is the process this run started (its
    command line carries the marker). Prints ``LISTENER_ENDED`` or ``LISTENER_STILL_THERE``."""
    pid, m = int(pid), shlex.quote(marker)
    return "\n".join([
        "set -u",
        f"mine() {{ ps -o args= -p {pid} 2>/dev/null | grep -q -F -- {m}; }}",
        f"if mine; then kill {pid} 2>/dev/null; fi",
        "for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do mine || break; sleep 0.1; done",
        f"if mine; then kill -9 {pid} 2>/dev/null; sleep 0.3; fi",
        "if mine; then echo LISTENER_STILL_THERE; else echo LISTENER_ENDED; fi",
        ""])


def connect_script(addr: str, port: int, n: int = CONNECTS, timeout_s: int = CONNECT_TIMEOUT_S) -> str:
    """``n`` TCP connects from this host to addr:port; prints ``CONNECT ok <ms> <ms> ...`` or
    ``CONNECT fail <why>`` (the first failure ends it)."""
    return "\n".join([
        "command -v python3 >/dev/null 2>&1 || { echo 'CONNECT unknown no python3 on this host'; exit 0; }",
        f"python3 - {shlex.quote(str(addr))} {int(port)} {int(n)} {int(timeout_s)} <<'__PY__'",
        "import socket, sys, time",
        "addr, port, n, to = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])",
        "out = []",
        "for _ in range(n):",
        "    t = time.perf_counter()",
        "    try:",
        "        socket.create_connection((addr, port), to).close()",
        "    except OSError as exc:",
        "        print('CONNECT fail', type(exc).__name__, str(exc)[:80]); sys.exit(0)",
        "    out.append((time.perf_counter() - t) * 1000.0)",
        "print('CONNECT ok', ' '.join('%.2f' % x for x in out))",
        "__PY__",
        ""])


# ------------------------------------------------------------------------------------------- parsing
def _df_row(line: str) -> dict | None:
    """One line of ``df -Pk`` (a device or mount name may hold spaces): parsed from the capacity column."""
    tok = line.split()
    i = next((k for k in range(len(tok) - 1, 2, -1) if tok[k].endswith("%")), None)
    if i is None or i < 4:
        return None
    try:
        size, avail = int(tok[i - 3]), int(tok[i - 1])
    except ValueError:
        return None
    return {"device": " ".join(tok[:i - 3]), "mount": " ".join(tok[i + 1:]), "size_gib": round(size / 1048576, 1),
            "free_gib": round(avail / 1048576, 1)}


def listening_ports_of(lines: list[str]) -> set[int] | None:
    """The TCP ports something listens on, from ``ss -ltnH`` or ``netstat -an`` lines (the local address is
    the fourth column in both; the port follows the last ``:`` or ``.``) or ``lsof`` lines (the address is the
    column before ``(LISTEN)``). None: not known on this host."""
    if any(ln.strip() == "UNKNOWN" for ln in lines):
        return None
    out: set[int] = set()
    for ln in lines:
        tok = ln.split()
        if len(tok) < 4:
            continue
        m = re.search(r"[:.](\d+)$", tok[-2] if tok[-1] == "(LISTEN)" else tok[3])
        if m:
            out.add(int(m.group(1)))
    return out


def parse_probe(text: str) -> dict:
    facts: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    cur = None
    for ln in text.splitlines():
        if ln.startswith("FACT ") and cur is None:
            k, _, v = ln[5:].partition("=")
            facts[k] = v.strip()
        elif ln.startswith("@@"):
            cur = ln[2:].strip()
            if cur == "END":
                cur = None
            else:
                sections[cur] = []
        elif cur is not None:
            if ln.strip():
                sections[cur].append(ln)
    addrs: list[str] | None = []
    for ln in sections.get("ADDR", []):
        if ln.strip() == "UNKNOWN":
            addrs = None
            break
        tok = ln.split()
        if len(tok) >= 2:
            addrs.append(tok[1].split("/")[0])
    disks = [d for d in (_df_row(ln) for ln in sections.get("DF", [])) if d and d["device"].startswith("/dev/")]
    root = next((d for d in (_df_row(ln) for ln in sections.get("ROOT", [])) if d), None)
    data_lines = sections.get("DATA", [])
    data: dict | str | None
    if not data_lines or data_lines[0].strip() == "NONE":
        data = None
    elif data_lines[0].strip() == "MISSING":
        data = "MISSING"
    else:
        data = _df_row(data_lines[0])
    for d in disks + ([data] if isinstance(data, dict) else []):
        d["is_root_disk"] = bool(root and d["device"] == root["device"])
    block: list[dict] | None = []
    for ln in sections.get("LSBLK", []):
        if ln.strip() == "UNKNOWN":
            block = None
            break
        kv = dict(re.findall(r'(\w+)="([^"]*)"', ln))
        if kv.get("NAME"):
            block.append(kv)
    unmounted = []
    if block:
        mounted_parents = {b.get("PKNAME") for b in block if b.get("MOUNTPOINT")} | \
                          {b.get("PKNAME") for b in block if b.get("PKNAME") and any(c.get("PKNAME") == b["NAME"] and c.get("MOUNTPOINT") for c in block)}
        for b in block:
            if b.get("TYPE") == "disk" and not b.get("MOUNTPOINT") and b["NAME"] not in mounted_parents:
                try:
                    unmounted.append({"name": b["NAME"], "size_gib": round(int(b.get("SIZE") or 0) / (1 << 30), 1)})
                except ValueError:
                    pass
    resolved_names: dict[str, str] = {}
    for ln in sections.get("RESOLVE", []):
        tok = ln.split()
        if len(tok) >= 2:
            resolved_names[tok[0]] = tok[1]
    return {"facts": facts, "addresses": addrs, "disks": disks, "root": root, "data": data,
            "listening": listening_ports_of(sections.get("LISTEN", ["UNKNOWN"]) or []),
            "unmounted_disks": unmounted if block is not None else None,
            "resolved_names": resolved_names, "done": "PROBE_DONE" in text}


# ------------------------------------------------------------------------------------------- the run
# Disk an owner host needs for owner state at the hardware shape (ruling 6 of design ruling: about 450 GiB a host,
# not 200). Checked against the free space of the host's data_dir when the owner state is kept there (no
# paths.owner_state_shared): a shared store is not measured by this probe.
OWNER_STATE_GIB = 450
# Disk the ceremony/checker host needs for the independent trunk/fold checker store (unpublished engineering notes 7.1: 400-800 GB
# for fold check state plus check_run_trunk.py offer store).
CHECKER_STORE_GIB = 450


class Findings:
    def __init__(self):
        self.rows: list[dict] = []

    def ok(self, text: str, host: str = ""):
        self.rows.append({"level": "OK", "code": "", "host": host, "text": text})

    def warn(self, text: str, host: str = ""):
        self.rows.append({"level": "WARN", "code": "", "host": host, "text": text})

    def refuse(self, code: str, text: str, host: str = ""):
        self.rows.append({"level": "REFUSED", "code": code, "host": host, "text": text})

    def lines(self) -> list[str]:
        out = []
        for r in self.rows:
            head = f"PREFLIGHT_REFUSED_{r['code']}" if r["level"] == "REFUSED" else f"PREFLIGHT_{r['level']}"
            out.append(f"{head} {(r['host'] + ': ') if r['host'] else ''}{r['text']}")
        return out

    def refused(self) -> int:
        return sum(1 for r in self.rows if r["level"] == "REFUSED")


def measure_clock(t: Transport, host: str, clock: Callable[[str], float], samples: int = 2) -> dict:
    """The host's clock against the operator's: the sample with the shortest round trip; half the round trip
    is the uncertainty. ``clock(host)`` is the operator's clock (injectable)."""
    best = None
    err = ""
    for _ in range(samples):
        t0 = clock(host)
        rc, out = t.run(CLOCK_SCRIPT, timeout=40)
        t1 = clock(host)
        try:
            remote = float(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            err = f"exit {rc}: {out.strip()[-200:]}"
            continue
        s = {"offset_s": round(remote - (t0 + t1) / 2, 3), "round_trip_s": round(t1 - t0, 3)}
        if best is None or s["round_trip_s"] < best["round_trip_s"]:
            best = s
    return best or {"offset_s": None, "round_trip_s": None, "error": err}


def _expected_store_names(plan: dict) -> dict[str, str]:
    """hostname -> expected private IP for voters and standby store member when addressed by DNS/hosts names."""
    out: dict[str, str] = {}
    for v in plan.get("voters") or []:
        if v.get("hostname"):
            out[v["hostname"]] = v["address"]
    st = plan.get("standby_store")
    if st and st.get("hostname"):
        out[st["hostname"]] = st["address"]
    return out


def probe_host(inv: dict, plan: dict, h: dict, t: Transport, clock: Callable[[str], float]) -> dict:
    name = h["name"]
    p = plan["paths"]
    rec: dict = {"name": name, "transport": t.name, "reachable": False, "inventory": {
        k: h[k] for k in ("arch", "cores", "memory_gib", "data_dir", "public_addr", "private_addr", "public_on_nic", "roles")}}
    try:
        rc, out = t.run(probe_script(data_dir=h["data_dir"], firewall_file=p["firewall"], units_dir=p["units"],
                                     run_name=inv["run_name"],
                                     resolve_names=sorted(_expected_store_names(plan))), timeout=55)
    except Exception as exc:  # noqa: BLE001 - reported for this host
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    got = parse_probe(out)
    if not got["done"]:
        rec["error"] = f"exit {rc}: {out.strip()[-300:]}"
        return rec
    rec["reachable"] = True
    rec.update(got)
    rec["clock"] = measure_clock(t, name, clock)
    return rec


def judge_host(inv: dict, plan: dict, rec: dict, F: Findings) -> None:
    """Every finding of one host; also fills ``rec['measured']`` (what to paste into the inventory)."""
    name, want = rec["name"], rec["inventory"]
    real = not inv["paths"]["prefix"]
    if not rec["reachable"]:
        F.refuse("HOST_UNREACHABLE", f"the transport gave no answer ({rec.get('error', '')}). Check the ssh target, the key "
                                     "and that your address is allowed by the cloud rule for port 22", name)
        return
    f = rec["facts"]
    linux = f.get("kernel_name") == "Linux"
    m: dict = {}
    rec["measured"] = m
    if f.get("sudo") == "yes":
        F.ok("ssh answers and `sudo -n true` passes", name)
    elif real:
        F.refuse("NO_SUDO", f"ssh answers but `sudo -n true` fails for user {f.get('user')}: bootstrap needs password-less sudo "
                            f"(visudo -f /etc/sudoers.d/mesh-bootstrap:  {f.get('user')} ALL=(ALL) NOPASSWD:ALL)", name)
    else:
        F.warn(f"`sudo -n true` fails for user {f.get('user')} (not needed: the inventory sets paths.prefix, a rehearsal)", name)
    if not str(f.get("os", "")).startswith(EXPECTED_OS):
        F.warn(f"operating system is {f.get('os')!r}; the kit is written for and was rehearsed on {EXPECTED_OS}", name)
    if not linux:
        F.warn(f"not a Linux host ({f.get('kernel_name')}): the Linux-only probes (time synchronisation, systemd, iptables, "
               "block devices) read 'unknown' here", name)
    m["arch"] = f.get("arch") or UNKNOWN
    if m["arch"] != want["arch"]:
        F.refuse("ARCH_MISMATCH", f"`uname -m` says {m['arch']}, the inventory says {want['arch']}: the binaries of the release "
                                  "are per architecture (set \"arch\" in the inventory)", name)
    try:
        m["cores"] = int(f.get("cores", ""))
    except ValueError:
        m["cores"] = None
        F.warn("the number of cores could not be read", name)
    try:
        m["memory_gib"] = int(f.get("memory_kib", "")) // 1048576
    except ValueError:
        m["memory_gib"] = None
        F.warn("the memory size could not be read", name)
    if m["cores"] is not None and want["cores"]:
        if m["cores"] < want["cores"]:
            F.refuse("FEWER_CORES", f"{m['cores']} cores, the inventory says {want['cores']}: the planner pins units to cores "
                                    "by number and would name cores this host does not have", name)
        elif m["cores"] > want["cores"]:
            F.warn(f"{m['cores']} cores, the inventory says {want['cores']}: the extra cores stay unused by the CPU sets", name)
    elif m["cores"] is not None:
        F.warn(f"the inventory gives no cores for this host (no unit is pinned): measured {m['cores']}", name)
    if m["memory_gib"] is not None and want["memory_gib"]:
        if m["memory_gib"] < want["memory_gib"]:
            F.warn(f"{m['memory_gib']} GiB of memory, the inventory says {want['memory_gib']}: memory ceilings that are a "
                   "share of the host are computed from the inventory's number", name)
    elif m["memory_gib"] is not None:
        F.warn(f"the inventory gives no memory_gib for this host: measured {m['memory_gib']}", name)
    # disks
    data = rec.get("data")
    if data == "MISSING":
        F.refuse("DATA_DIR_MISSING", f"the inventory names data_dir {want['data_dir']} and it does not exist on this host "
                                     "(mount the disk first: the kit does not format or mount)", name)
    elif isinstance(data, dict):
        where = "THE ROOT DISK" if data["is_root_disk"] else "a disk of its own"
        F.ok(f"data_dir {want['data_dir']} is on {data['device']} mounted at {data['mount']}: {data['size_gib']} GiB, "
             f"{data['free_gib']} GiB free, {where}", name)
        if data["is_root_disk"]:
            F.warn(f"data_dir {want['data_dir']} is on the root file system: the work tree, the role state and the corpus "
                   "cache would fill the system disk", name)
        need = int((plan.get("corpus") or {}).get("replica_cache_gib", 8)) if "dist" in want["roles"] else 0
        if need and data["free_gib"] < need:
            F.warn(f"data_dir has {data['free_gib']} GiB free and the inventory's corpus.replica_cache_gib is {need}", name)
        if "owner" in want["roles"] and not (plan.get("paths") or {}).get("owner_state_shared") and data["free_gib"] < OWNER_STATE_GIB:
            text = (f"data_dir {want['data_dir']} has {data['free_gib']} GiB free and an owner host's state (its slots' "
                    f"masters, codes, checkpoints and journals) needs about {OWNER_STATE_GIB} GiB")
            if real:
                F.refuse("OWNER_STATE_DISK", text, name)
            else:
                F.warn(text + " (a rehearsal under paths.prefix: said, not refused; the owner state of a small shape is small)", name)
        if "ceremony" in want["roles"]:
            need_total = CHECKER_STORE_GIB + (OWNER_STATE_GIB if "owner" in want["roles"] and not (plan.get("paths") or {}).get("owner_state_shared") else 0)
            if data["free_gib"] < need_total:
                text = (f"data_dir {want['data_dir']} has {data['free_gib']} GiB free; ceremony/checker host needs at least "
                        f"{need_total} GiB for the independent trunk/fold checker store ({CHECKER_STORE_GIB} GiB)"
                        + (f" plus owner state ({OWNER_STATE_GIB} GiB)" if need_total > CHECKER_STORE_GIB else ""))
                if real:
                    F.refuse("CHECKER_STORE_DISK", text, name)
                else:
                    F.warn(text + " (rehearsal under prefix)", name)
    elif rec.get("root"):
        r = rec["root"]
        F.warn(f"the inventory gives no data_dir: everything goes to the root disk ({r['device']}, {r['size_gib']} GiB, "
               f"{r['free_gib']} GiB free)", name)
    # voter and standby store hostnames: must resolve to the planned private IP and be repointable
    exp_names = _expected_store_names(plan)
    if exp_names:
        got_names = rec.get("resolved_names") or {}
        for hname, want_ip in sorted(exp_names.items()):
            got_ip = got_names.get(hname)
            if not got_ip or got_ip == "UNRESOLVED":
                F.refuse("VOTER_NAME_UNRESOLVED", f"store hostname {hname!r} does not resolve on {name} (expected {want_ip}): "
                         "add it to DNS or /etc/hosts on every fleet host so voters can be repointed on restore", name)
            elif got_ip != want_ip:
                F.refuse("VOTER_NAME_MISMATCH", f"store hostname {hname!r} resolves to {got_ip} on {name}, expected {want_ip}", name)
            else:
                F.ok(f"store hostname {hname} resolves to {got_ip}", name)
        if f.get("hosts_writable") == "yes":
            F.ok("/etc/hosts is writable (voter names can be repointed locally if DNS is not used)", name)
        elif f.get("hosts_writable") == "no" and real:
            F.warn("/etc/hosts is not writable via sudo -n: ensure voter DNS records can be repointed quickly on restore", name)
    # socket buffer maximums on owner hosts (unpublished engineering notes 7.2 & 7.4; design ruling addendum I)
    if "owner" in want["roles"]:
        want_buf = PL.OWNER_SOCKET_BUFFER_MAX
        for key in ("rmem_max", "wmem_max"):
            raw_v = f.get(key, UNKNOWN)
            try:
                val = int(raw_v)
            except (ValueError, TypeError):
                val = None
            if val is not None and val < want_buf:
                F.warn(f"socket buffer net.core.{key}={val} (< {want_buf}, 32 MiB): bootstrap sysctl will raise it so "
                       "owner-state first copies saturate 1 Gbit/s across 230 ms links", name)
            elif val is not None:
                F.ok(f"socket buffer net.core.{key}={val} (>= {want_buf})", name)
    for d in rec.get("unmounted_disks") or []:
        F.warn(f"block device {d['name']} ({d['size_gib']} GiB) is attached and NOT mounted (the kit does not format or mount)", name)
    if rec.get("unmounted_disks") is None and linux:
        F.warn("block devices could not be listed (no lsblk): an attached, unmounted disk would not be seen", name)
    # clock
    sync = f.get("time_synced", UNKNOWN)
    if sync == "yes":
        F.ok("time synchronisation: timedatectl says NTPSynchronized=yes", name)
    elif sync == UNKNOWN:
        if real and linux:
            F.refuse("CLOCK_NOT_SYNCED", "timedatectl gives no answer: time synchronisation cannot be checked (bootstrap refuses this host)", name)
        else:
            F.warn("time synchronisation is unknown (no timedatectl answer on this host)", name)
    else:
        F.refuse("CLOCK_NOT_SYNCED", f"timedatectl says NTPSynchronized={sync}: every signed record carries a time "
                                     "(sudo timedatectl set-ntp true, then wait for 'System clock synchronized: yes')", name)
    c = rec.get("clock") or {}
    if c.get("offset_s") is None:
        F.warn(f"the host's clock could not be read ({c.get('error', '')})", name)
    elif abs(c["offset_s"]) > MAX_CLOCK_OFFSET_S + c["round_trip_s"] / 2:
        F.refuse("CLOCK_OFFSET_OPERATOR", f"the host's clock is {c['offset_s']:+.2f} s from the operator's (limit "
                                          f"{MAX_CLOCK_OFFSET_S} s, round trip {c['round_trip_s']:.2f} s): bootstrap refuses this; "
                                          "if every host shows the same offset it is the operator's clock that is off", name)
    # programs
    if f.get("python3") == "missing":
        F.refuse("NO_PYTHON3", "python3 is not installed (bootstrap, the gates and this tool's pair probe need it)", name)
    missing = [t for t in ("iptables-restore", "systemctl", "curl", "tar") if f.get(f"tool_{t}") != "yes"]
    if f.get("systemd") != "yes":
        missing.append("systemd (no /run/systemd/system)")
    if missing and linux and real:
        hard = [t for t in missing if not (t == "curl" and (inv.get("python") or {}).get("mode") != "uv")]
        if hard:
            F.refuse("MISSING_PROGRAM", f"not on this host: {', '.join(hard)} (bootstrap needs them"
                                        + ("; curl fetches the pinned uv for python mode 'uv'" if "curl" in hard else "") + ")", name)
        elif missing:
            F.warn(f"not on this host: {', '.join(missing)}", name)
    elif missing:
        F.warn(f"not on this host or unknown: {', '.join(missing)}", name)
    if f.get("ufw") == "active":
        F.warn("ufw is active: its rules and the kit's firewall file are both applied to INPUT; disable ufw before bootstrap "
               "(sudo ufw disable) or the kit's default deny is not what is in force", name)
    # owner-host socket buffer ceiling (design ruling item I, unpublished engineering notes 7.2)
    if "owner" in want.get("roles", ()) and linux:
        want_buf = PL.OWNER_SOCKET_BUF_BYTES
        rmem_s, wmem_s = f.get("rmem_max", UNKNOWN), f.get("wmem_max", UNKNOWN)
        try:
            rmem_v, wmem_v = int(rmem_s), int(wmem_s)
        except (TypeError, ValueError):
            F.warn(f"owner-host socket buffer limits could not be read (rmem_max={rmem_s}, wmem_max={wmem_s}); "
                   f"bootstrap sets net.core.rmem_max and wmem_max to {want_buf}", name)
        else:
            if rmem_v < want_buf or wmem_v < want_buf:
                F.warn(f"owner-host socket buffer ceiling is below {want_buf} bytes (rmem_max={rmem_v}, wmem_max={wmem_v}): "
                       f"bootstrap writes 90-mesh-{inv['run_name']}.conf to raise both to 32 MiB so a mature slot's first copy "
                       "finishes in ~2 min instead of ~9 min on a 1 Gbit/s cross-region link", name)
            else:
                F.ok(f"owner-host socket buffers meet the 32 MiB ceiling (rmem_max={rmem_v}, wmem_max={wmem_v})", name)
    # ports of the plan already in use
    ports = PL.listening_ports(plan).get(name, {})
    busy = rec.get("listening")
    if busy is None:
        rec["ports_in_use"] = None
        F.warn("listening ports could not be read (no ss, no netstat, no lsof): a port of the plan that is taken would not be seen", name)
    else:
        rec["ports_in_use"] = sorted(set(ports) & busy)
        for port in rec["ports_in_use"]:
            if f.get("kit_units") == "yes":
                F.warn(f"port {port} of the plan is in use, and units of run {inv['run_name']!r} are installed on this host: "
                       "most likely the role itself (`fleetctl status`)", name)
            else:
                F.refuse("PORT_IN_USE", f"port {port} of the plan already has a listener and no unit of this run is installed "
                                        f"here: the role that needs it would not start (sudo ss -ltnp 'sport = :{port}')", name)
        if not rec["ports_in_use"]:
            F.ok(f"none of the plan's {len(ports)} ports on this host is in use", name)
    # addresses on the interfaces
    addrs = rec.get("addresses")
    m["public_on_nic"] = None
    if addrs is None:
        F.warn("the interface addresses could not be read (no ip, no ifconfig): public_on_nic is not known", name)
        return
    if want["private_addr"] and want["private_addr"] not in addrs:
        F.refuse("PRIVATE_ADDR_NOT_ON_HOST", f"the inventory's private_addr {want['private_addr']} is on no interface of this "
                                             f"host (it has {', '.join(a for a in addrs if a != '127.0.0.1') or 'none'}): roles bind it", name)
    if want["public_addr"]:
        on = want["public_addr"] in addrs
        m["public_on_nic"] = on
        if on:
            F.ok(f"public address {want['public_addr']} is on an interface of the host (public_on_nic: true)", name)
        else:
            F.ok(f"public address {want['public_addr']} not on an interface: translated in front of the host "
                 "(public_on_nic: false)", name)
        if on != bool(want["public_on_nic"]):
            F.refuse("PUBLIC_ON_NIC_MISMATCH", f"the inventory says public_on_nic={str(bool(want['public_on_nic'])).lower()} and the "
                                               f"host shows {str(on).lower()}: a relay would bind the wrong address", name)


def judge_clocks(hosts: list[dict], F: Findings) -> list[dict]:
    """The offset between every two hosts (from their offsets to the operator's clock)."""
    out = []
    ok = [h for h in hosts if h.get("reachable") and (h.get("clock") or {}).get("offset_s") is not None]
    for i, a in enumerate(ok):
        for b in ok[i + 1:]:
            d = a["clock"]["offset_s"] - b["clock"]["offset_s"]
            unc = (a["clock"]["round_trip_s"] + b["clock"]["round_trip_s"]) / 2
            row = {"a": a["name"], "b": b["name"], "offset_s": round(d, 3), "uncertainty_s": round(unc, 3)}
            out.append(row)
            if abs(d) > MAX_CLOCK_OFFSET_S + unc:
                F.refuse("CLOCK_OFFSET_PAIR", f"the clocks of {a['name']} and {b['name']} differ by {d:+.2f} s (limit "
                                              f"{MAX_CLOCK_OFFSET_S} s, uncertainty {unc:.2f} s): signed records of one are "
                                              "expired or from the future on the other")
    if len(ok) > 1 and not any(abs(r["offset_s"]) > MAX_CLOCK_OFFSET_S + r["uncertainty_s"] for r in out):
        worst = max(out, key=lambda r: abs(r["offset_s"]))
        F.ok(f"clocks of {len(ok)} hosts agree: largest pairwise offset {worst['offset_s']:+.3f} s "
             f"({worst['a']}, {worst['b']}; uncertainty {worst['uncertainty_s']:.3f} s)")
    return out


def _connect(t: Transport, addr: str, port: int) -> dict:
    try:
        _, out = t.run(connect_script(addr, port), timeout=40)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "why": f"{type(exc).__name__}: {exc}"}
    m = re.search(r"^CONNECT (ok|fail|unknown)\s*(.*)$", out, re.M)
    if not m:
        return {"ok": False, "why": f"no answer from the source: {out.strip()[-120:]}"}
    if m.group(1) != "ok":
        return {"ok": None if m.group(1) == "unknown" else False, "why": m.group(2).strip()}
    ms = sorted(float(x) for x in m.group(2).split())
    return {"ok": True, "rtt_ms_min": ms[0], "rtt_ms_median": ms[len(ms) // 2], "rtt_ms": ms}


def probe_pairs(hosts: list[dict], T: dict[str, Transport], F: Findings) -> tuple[list[dict], list[dict]]:
    """For each destination: one listener, every other host connects to it, the listener is ended by pid.
    Returns (pair rows, listener rows)."""
    pairs: list[dict] = []
    listeners: list[dict] = []
    up = [h for h in hosts if h.get("reachable")]
    for dst in up:
        dn, dw = dst["name"], dst["inventory"]
        marker = f"mesh-preflight-listener-{uuid.uuid4().hex}"
        L: dict = {"host": dn, "marker": marker, "pid": None, "port": None, "ended": None}
        listeners.append(L)
        try:
            _, out = T[dn].run(listener_start_script(marker), timeout=40)
        except Exception as exc:  # noqa: BLE001
            out = f"LISTENER_FAILED {type(exc).__name__}: {exc}"
        m = re.search(r"LISTENER pid=(\d+) port=(\d+) up=(yes|no)", out)
        if m:
            L["pid"], L["port"], L["up"] = int(m.group(1)), int(m.group(2)), m.group(3) == "yes"
        try:
            if not m or not L["up"]:
                F.warn(f"no listener could be started for the pair probe ({out.strip()[-160:]}): pairs towards this host are not measured", dn)
                continue
            srcs = [s for s in up if s["name"] != dn]

            def one(src: dict) -> list[dict]:
                sn, sw = src["name"], src["inventory"]
                rows = []
                if dw["private_addr"] and sw["private_addr"]:
                    rows.append({"src": sn, "dst": dn, "path": "private", "addr": dw["private_addr"], "port": L["port"],
                                 **_connect(T[sn], dw["private_addr"], L["port"])})
                if dw["public_addr"]:
                    rows.append({"src": sn, "dst": dn, "path": "public", "addr": dw["public_addr"], "port": L["port"],
                                 # a host without a private address is reached at its public one by its peers
                                 "only_path": not (dw["private_addr"] and sw["private_addr"]),
                                 **_connect(T[sn], dw["public_addr"], L["port"])})
                return rows

            with ThreadPoolExecutor(max_workers=4) as ex:
                for rows in ex.map(one, srcs):
                    pairs.extend(rows)
        finally:
            if L["pid"]:
                try:
                    _, out = T[dn].run(listener_end_script(L["pid"], marker), timeout=40)
                except Exception as exc:  # noqa: BLE001
                    out = f"{type(exc).__name__}: {exc}"
                L["ended"] = "LISTENER_ENDED" in out
                if not L["ended"]:
                    F.refuse("LISTENER_LEFT_BEHIND", f"the pair probe's listener pid {L['pid']} (port {L['port']}) could not be "
                                                     f"confirmed ended ({out.strip()[-120:]}); it ends itself within "
                                                     f"{LISTENER_LIFE_S} s of its start. Check: ps -p {L['pid']}", dn)
    by_name = {h["name"]: h for h in hosts}
    failed_pub, ok_pub = [], 0
    for r in pairs:
        tag = f"{r['src']} -> {r['dst']} ({r['addr']}, {r['path']})"
        fw = (by_name[r["dst"]].get("facts") or {}).get("kit_firewall_file") == "yes"
        if r["ok"]:
            if r["path"] == "private":
                F.ok(f"pair {tag}: reached, round trip {r['rtt_ms_median']:.2f} ms (min {r['rtt_ms_min']:.2f}, {len(r['rtt_ms'])} connects)")
            else:
                ok_pub += 1
        elif r["ok"] is None:
            F.warn(f"pair {tag}: not measured ({r['why']})")
        elif r["path"] == "private":
            if fw:
                F.warn(f"pair {tag}: NOT reached ({r['why']}); the kit's firewall file is already on {r['dst']} and drops a "
                       "port that is not in the plan, so this says nothing about the private network")
            else:
                F.refuse("PRIVATE_UNREACHABLE", f"pair {tag}: NOT reached on the private network ({r['why']}): trusted hosts "
                                                "dial each other at private addresses (check the network peering and the "
                                                "cloud rule for traffic inside private_cidrs)")
        else:
            failed_pub.append(r)
    pub = [r for r in pairs if r["path"] == "public"]
    if pub:
        if not failed_pub:
            F.ok(f"public addresses, fact only: {ok_pub} of {len(pub)} ordered pairs reached a high port of the destination's "
                 "public address")
        else:
            names = ", ".join(f"{r['src']}->{r['dst']}" for r in failed_pub)
            F.warn(f"public addresses, fact only: {ok_pub} of {len(pub)} ordered pairs reached a high port of the destination's "
                   f"public address; NOT reached: {names}. A host firewall or a cloud rule may block a high port before "
                   "bootstrap; learners need the relay, gateway and distribution ports of the plan open from anywhere")
        for r in failed_pub:
            if r.get("only_path"):
                F.warn(f"pair {r['src']} -> {r['dst']}: {r['dst'] if not by_name[r['dst']]['inventory']['private_addr'] else r['src']} "
                       f"has no private address, so this pair uses public addresses, and the probe did not get through "
                       f"({r['why']}): the cloud rule must let exactly these hosts reach each other's ports of the plan")
    return pairs, listeners


def table(hosts: list[dict]) -> list[str]:
    head = ["host", "ssh", "sudo", "os", "kernel", "arch", "cores", "mem GiB", "data_dir disk", "time sync", "clock offset",
            "python3", "ports busy", "public on nic"]
    rows = [head]
    for h in hosts:
        if not h.get("reachable"):
            rows.append([h["name"], "NO"] + ["-"] * (len(head) - 2))
            continue
        f, m, w = h["facts"], h.get("measured") or {}, h["inventory"]
        d = h.get("data")
        disk = ("MISSING" if d == "MISSING" else f"{d['free_gib']:.0f}/{d['size_gib']:.0f} free{' ROOT' if d['is_root_disk'] else ''}"
                if d else (f"root {h['root']['free_gib']:.0f}/{h['root']['size_gib']:.0f} free" if h.get("root") else UNKNOWN))
        c = h.get("clock") or {}
        busy = h.get("ports_in_use")
        pon = m.get("public_on_nic")
        rows.append([h["name"], "yes", f.get("sudo", UNKNOWN), f.get("os", UNKNOWN)[:22], f.get("kernel", UNKNOWN)[:24],
                     f"{m.get('arch')}" + ("" if m.get("arch") == w["arch"] else f" (inv {w['arch']})"),
                     f"{m.get('cores')}" + ("" if m.get("cores") == w["cores"] else f" (inv {w['cores']})"),
                     f"{m.get('memory_gib')}" + ("" if m.get("memory_gib") == w["memory_gib"] else f" (inv {w['memory_gib']})"),
                     disk, f.get("time_synced", UNKNOWN),
                     f"{c['offset_s']:+.3f} s" if c.get("offset_s") is not None else UNKNOWN,
                     f.get("python3", UNKNOWN), UNKNOWN if busy is None else (",".join(map(str, busy)) or "none"),
                     UNKNOWN if pon is None else str(pon).lower()])
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    return ["  ".join(str(c).ljust(width[i]) for i, c in enumerate(r)).rstrip() for r in rows]


def layout_lines(hosts: list[dict]) -> tuple[list[str], list[str]]:
    """(what to paste into the inventory per host, every mismatch with the inventory)."""
    paste, mism = [], []
    for h in hosts:
        if not h.get("reachable"):
            continue
        m, w = h.get("measured") or {}, h["inventory"]
        vals = {k: m.get(k) for k in ("arch", "cores", "memory_gib", "public_on_nic") if m.get(k) not in (None, UNKNOWN)}
        paste.append(f"LAYOUT {h['name']}: " + ", ".join(f"\"{k}\": {json.dumps(v)}" for k, v in vals.items()))
        for k, v in vals.items():
            if w.get(k) != v:
                mism.append(f"MISMATCH {h['name']}: {k} is {json.dumps(w.get(k))} in the inventory, the host shows {json.dumps(v)}")
        if h.get("data") == "MISSING":
            mism.append(f"MISMATCH {h['name']}: data_dir {w['data_dir']} is in the inventory and not on the host")
        addrs = h.get("addresses")
        if addrs is not None and w["private_addr"] and w["private_addr"] not in addrs:
            mism.append(f"MISMATCH {h['name']}: private_addr {w['private_addr']} is in the inventory and on no interface of the host")
    return paste, mism


def check_sidecar_binaries(inv: dict, sidecar_bins: dict[str, str] | None, F: Findings) -> None:
    """Verify supplied sidecar binaries (--pxp2p-<arch>) exist and report required capabilities, or check local build."""
    import subprocess as _sp
    need_arches = sorted({h["arch"] for h in inv["hosts"]})
    bins = sidecar_bins or {}
    for arch in need_arches:
        bp = bins.get(arch)
        if not bp:
            F.warn(f"no --pxp2p-{arch} given to preflight: verify the sidecar binary for {arch} before `fleetctl bootstrap`")
            continue
        p = Path(bp)
        if not p.is_file():
            F.refuse("SIDECAR_MISSING", f"--pxp2p-{arch} {bp} does not exist")
            continue
        # On matching host arch, probe capabilities directly
        import platform as _pf
        my_arch = {"arm64": "aarch64", "amd64": "x86_64"}.get(_pf.machine(), _pf.machine())
        if arch == my_arch:
            cp = _sp.run([str(p), "--parallax-role", "participant", "--print-capabilities"],
                         capture_output=True, text=True, timeout=15)
            if cp.returncode == 0 and '"genesis_versions":[1,2,3]' in cp.stdout:
                F.ok(f"sidecar binary for {arch} ({bp}) passed --print-capabilities")
            else:
                F.refuse("SIDECAR_CAPABILITIES", f"sidecar binary for {arch} ({bp}) failed capability probe: {(cp.stdout + cp.stderr)[:200]}")
        else:
            F.ok(f"sidecar binary for {arch} ({bp}) exists ({p.stat().st_size} bytes; cross-arch capability probe runs at bootstrap)")


def preflight(inv: dict, *, clock: Callable[[str], float] | None = None, transports: dict[str, Transport] | None = None,
              only: list[str] | None = None, repo: Path | None = _REPO,
              sidecar_bins: dict[str, str] | None = None) -> dict:
    """Run every probe; returns the report (``findings``, ``hosts``, ``pairs``, ``listeners``, ``lines``).
    ``clock(host)``: the operator's clock while that host is measured (default: this machine's)."""
    clock = clock or (lambda _host: time.time())
    plan = PL.build_plan(inv)
    F = Findings()
    wanted = [h for h in inv["hosts"] if not only or h["name"] in only]
    T: dict[str, Transport] = {}
    hosts: list[dict] = []
    for h in wanted:
        try:
            T[h["name"]] = (transports or {}).get(h["name"]) or transport_for(plan["hosts"][h["name"]])
        except Exception as exc:  # noqa: BLE001 - an inventory without an ssh target for this host
            hosts.append({"name": h["name"], "reachable": False, "error": str(exc), "transport": "",
                          "inventory": {k: h[k] for k in ("arch", "cores", "memory_gib", "data_dir", "public_addr",
                                                          "private_addr", "public_on_nic", "roles")}})
    with ThreadPoolExecutor(max_workers=4) as ex:
        done = {r["name"]: r for r in ex.map(lambda h: probe_host(inv, plan, h, T[h["name"]], clock),
                                             [h for h in wanted if h["name"] in T])}
    done.update({h["name"]: h for h in hosts})
    hosts = [done[h["name"]] for h in wanted]
    for rec in hosts:
        judge_host(inv, plan, rec, F)
    if sidecar_bins is not None:
        check_sidecar_binaries(inv, sidecar_bins, F)
    clocks = judge_clocks(hosts, F)
    pairs, listeners = probe_pairs(hosts, T, F)
    try:
        bad = PL.check_plan(plan, repo=repo)
    except Exception as exc:  # noqa: BLE001 - the plan check is `fleetctl plan`'s; here it is one line
        bad = [f"{type(exc).__name__}: {exc}"]
    if bad:
        F.warn(f"`fleetctl plan` refuses this inventory for {len(bad)} reason(s) of its own (first: {bad[0][:160]})")
    paste, mism = layout_lines(hosts)
    lines = table(hosts) + [""] + F.lines() + [""] + paste + mism
    n_ref = F.refused()
    lines.append(f"PREFLIGHT_DONE hosts={len(hosts)} reachable={sum(1 for h in hosts if h.get('reachable'))} "
                 f"pairs={len(pairs)} refused={n_ref} warnings={sum(1 for r in F.rows if r['level'] == 'WARN')} "
                 f"mismatches={len(mism)} listeners_left={sum(1 for x in listeners if x['pid'] and not x['ended'])}")
    return {"schema": SCHEMA, "run_name": inv["run_name"], "at_unix": round(time.time(), 1), "hosts": hosts,
            "clock_pairs": clocks, "pairs": pairs, "listeners": listeners, "findings": F.rows, "layout": paste,
            "mismatches": mism, "refused": n_ref, "lines": lines}


def cmd_preflight(a) -> int:
    try:
        inv = PL.load_inventory(a.inventory)
    except (PL.InventoryError, ValueError, OSError) as exc:
        print(f"PREFLIGHT_REFUSED_INVENTORY {exc}", flush=True)
        return 1
    sb = {arch: getattr(a, f"pxp2p_{arch}", "") for arch in ("x86_64", "aarch64") if getattr(a, f"pxp2p_{arch}", "")}
    rep = preflight(inv, only=list(a.host or []) or None, sidecar_bins=sb or None)
    for ln in rep["lines"]:
        print(ln, flush=True)
    out = Path(a.out)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, default=sorted) + "\n", encoding="utf-8")
    print(f"PREFLIGHT_REPORT {out}", flush=True)
    return 1 if rep["refused"] else 0


def register(sub) -> None:
    """The ``preflight`` subcommand of fleetctl (no plan directory)."""
    p = sub.add_parser("preflight", help="facts of every host of an inventory; changes nothing, needs no plan")
    p.add_argument("--inventory", required=True)
    p.add_argument("--out", default="preflight.json", help="where the report is written (default ./preflight.json)")
    p.add_argument("--host", action="append", default=[], help="only this host (repeatable)")
    p.add_argument("--pxp2p-x86_64", default="", help="optional x86_64 sidecar binary to probe before bootstrap")
    p.add_argument("--pxp2p-aarch64", default="", help="optional aarch64 sidecar binary to probe before bootstrap")
    p.set_defaults(run=cmd_preflight)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    register(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(["preflight"] + list(sys.argv[1:] if argv is None else argv))
    return a.run(a)


if __name__ == "__main__":
    raise SystemExit(main())
