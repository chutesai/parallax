"""Host bootstrap of the deployment kit: one idempotent bash script a host, run over the host's transport
(plain ssh: nothing is installed first).

``render_bootstrap`` returns the script; ``bootstrap_host`` stages the files (the release tar, the binaries
of the host's architecture, the plan, the unit files, the firewall rules), runs the script and returns a
report. The stages, each printing one ``STAGE <name> ok|changed|skipped|REFUSED ...`` line:

``preflight``  operating system, architecture (refused when it differs from the inventory), cores, memory, the
               named disk, time synchronisation (refused when off), python3, sudo
``user``       the dedicated unprivileged service user, made only when absent
``dirs``       the directories of the plan; bulky ones on the named disk behind links at the same path strings
               on every host (the ceremony writes absolute paths into the work tree)
``release``    the tar's digest BEFORE unpacking, the unpacked tree file by file, the binaries by digest, the
               sidecar's capability probe
``python``     the interpreter of the roles (an existing one, or ``uv sync --frozen`` of the release's lock file)
``units``      the unit files, enabled and not started; the journald limits; the sysctl file; the open file limit
``firewall``   the rules of the plan, validated, applied only when they keep the operator's own ssh connection
``keys``       NEVER creates or moves a key: checks the modes of what is there, and that no root seed and no CA
               key is on a host that is not the ceremony host

Privilege. On a real host (the plan's ``paths.prefix`` is empty) every system step goes through ``sudo -n``.
With a prefix (a rehearsal on one machine, tests) the SAME stages run without sudo under the prefix; the
privileged primitives differ in one marked block at the top of the script, and every real-host step that
was skipped is printed as ``NOT_SHOWN <what>: <the command that shows it on a real host>``.
"""
from __future__ import annotations

import io
import json
import shlex
import tarfile
import time
from pathlib import Path

from . import plan as PL
from .transport import Transport

# the pinned uv: digests as published beside the release assets
# (https://github.com/astral-sh/uv/releases/download/<version>/uv-<arch>-unknown-linux-gnu.tar.gz.sha256)
UV = {"version": "0.9.18", "sha256": {
    "x86_64": "c2def3db178ade63933fa15ffc96e882c196ce53e06173dcee05b36c5f6f68f5",
    "aarch64": "f8e23ec786b18660ade6b033b6191b7e9c283c872eeb8c4531d56a873decf160"}}
MAX_CLOCK_OFFSET_S = 2.0
DEFAULT_IMPORT_CHECK = "torch, grpc, zstandard"


def stage_dir(plan: dict) -> str:
    return f"{plan['paths']['prefix']}/tmp/mesh-bootstrap-{plan['run_name']}"


def priv_prefix(plan: dict) -> str:
    """What the kit puts in front of a system command on a host of this plan."""
    return "" if plan["paths"]["prefix"] else "sudo -n "


def place_command(plan: dict, staged: str, dest: str, *, secret: bool = False, owner: str = "") -> str:
    """One shell line that moves the content of a staged directory into ``dest`` as the service user's
    (files of the work tree, key material from the operator's vault). ``owner``: the role's user (default: the
    plan's single service user); the group is the plan's shared service group. ``secret``: nobody else may read it."""
    owner = owner or plan.get("service_user") or "root"
    group = plan.get("service_group") or owner
    s, d, u, g = shlex.quote(staged), shlex.quote(dest), shlex.quote(owner), shlex.quote(group)
    mode = f" && {priv_prefix(plan)}chmod -R go-rwx {d}" if secret else ""
    if plan["paths"]["prefix"]:
        return f"mkdir -p {d} && cp -a {s}/. {d}/{mode} && rm -rf {s}"
    return (f"sudo -n mkdir -p {d} && sudo -n cp -a {s}/. {d}/ && sudo -n chown -R {u}:{g} {d}{mode} && rm -rf {s}")


def _mode(value) -> str:
    """A directory mode of the plan (0o750, 488, "0750", "750") as the octal digits `stat -c %a` prints."""
    if isinstance(value, int):
        return f"{value:o}"
    return str(value).strip().lstrip("0") or "0"


def host_users(plan: dict, host: str) -> list[str]:
    """The service users this host needs: the user of each of its units and the owner of each of its directories
    (one user a role group when the plan carries ``users``; else the single ``service_user``)."""
    h = plan["hosts"][host]
    if not plan.get("users"):
        return [plan["service_user"]]
    out: list[str] = []
    for u in h.get("users") or []:
        out.append(str(u))
    for u in h["units"]:
        for ln in PL.render_unit(plan, host, u).splitlines():
            if ln.startswith("User="):
                out.append(ln[5:].strip())
    for d in h.get("dirs") or []:
        out.append(str(d.get("owner") or ""))
    return sorted({u for u in out if u and u != "root"})


def _vars(plan: dict, host: str, release: dict, check_only: bool) -> dict[str, str]:
    p, h = plan["paths"], plan["hosts"][host]
    users = host_users(plan, host)
    fallback = plan.get("service_user") or (users[0] if users else "mesh")
    dirs = [(str(d["path"]), str(d.get("owner") or fallback), _mode(d.get("mode", 0o755)), str(d.get("group") or ""))
            for d in (h.get("dirs") or [])]
    py = plan.get("python") or {}
    bins = (release.get("binaries") or {}).get(h["arch"], {})
    units = [u["unit"] for u in h["units"]]
    return {
        "RUN": plan["run_name"], "HOST": host, "PREFIX": p["prefix"], "SVC_USER": fallback,
        "SVC_USERS": " ".join(users), "SVC_GROUP": str(plan.get("service_group") or ""),
        "HAVE_DIRS": "1" if dirs else "0", "DIRS": "\n".join("|".join(d) for d in dirs),
        # where key material may be: the keys directory and every directory the plan keeps to one user (0700)
        "KEY_DIRS": "\n".join([p["keys"]] + [d[0] for d in dirs if d[2] == "700" and not d[0].startswith(p["keys"] + "/")]),
        "WANT_ARCH": h["arch"], "WANT_CORES": str(h.get("cores") or 0), "WANT_MEM_GIB": str(h.get("memory_gib") or 0),
        "DATA_DIR": h.get("data_dir") or "", "ROLES": " ".join(h["roles"]),
        "OPT": p["opt"], "ETC": p["etc"], "VAR": p["var"], "UNITS": p["units"], "RELEASE": p["release"],
        "RELEASES": p["releases"], "VENV": p["venv"], "BIN": p["bin"], "WORK": p["work"], "KEYS": p["keys"],
        "STATE": p["state"], "LOG": p["log"], "SERVE": p["serve"], "PIN_DIR": p["pin_dir"], "PLAN": p["plan"],
        "FW": p["firewall"], "HOST_ENV": p["host_env"],
        "STAGE_DIR": stage_dir(plan), "STAMP": release["stamp"], "TAR": release["tar"], "TAR_SHA": release["tar_sha256"],
        "PXP2P_SHA": (bins.get("pxp2p") or {}).get("sha256", ""), "ETCD_SHA": (bins.get("etcd") or {}).get("sha256", ""),
        "WIRE_MATH_SHA": (bins.get("wire_math") or {}).get("sha256", ""),
        "PY_MODE": str(py.get("mode") or "uv"), "PY_BIN": h.get("python_bin") or "",
        "PY_IMPORTS": str(py.get("import_check") or DEFAULT_IMPORT_CHECK),
        "UV_VERSION": UV["version"], "UV_SHA": UV["sha256"].get(h["arch"], ""),
        "ROLE_UNITS": " ".join(units), "FW_UNIT": f"mesh-{plan['run_name']}-firewall.service",
        "SSH_PORT": str(plan["ports"]["ssh"]), "NOFILE": str(PL.NOFILE),
        "WANT_CONNTRACK": str(h["sysctl"].get("net.netfilter.nf_conntrack_max", 0)),
        "WANT_RMEM_MAX": str(h["sysctl"].get("net.core.rmem_max", 0)),
        "WANT_WMEM_MAX": str(h["sysctl"].get("net.core.wmem_max", 0)),
        "CHECK_ONLY": "1" if check_only else "0",
    }


def render_bootstrap(plan: dict, host: str, release: dict, *, check_only: bool = False) -> str:
    head = ["#!/bin/bash", f"# bootstrap of host {host} for run {plan['run_name']}: written by the deployment kit; idempotent"]
    for k, v in _vars(plan, host, release, check_only).items():
        head.append(f"{k}={shlex.quote(v)}")
    return "\n".join(head) + "\n" + _BODY


_BODY = r'''
set -u
export LC_ALL=C
CUR=none; CH=0; RC=0

# ===================================================================================================
# THE ONLY BLOCK THAT DIFFERS BETWEEN A REAL HOST AND A REHEARSAL UNDER A PREFIX
if [ -z "$PREFIX" ]; then
  REAL=1
  priv() { sudo -n "$@"; }                                   # every system step of a real host
  mk_dir() {                                                 # path mode owner(root|service|<user name>) [group]
    local u="$3"; [ "$u" = service ] && u="$SVC_USER"
    local g="${4:-}"; [ -n "$g" ] || { g="${SVC_GROUP:-$u}"; [ "$u" = root ] && g=root; }
    local own="$u:$g"
    if [ "$(stat -c '%U:%G:%a' "$1" 2>/dev/null)" != "$own:$2" ]; then
      sudo -n install -d -o "${own%%:*}" -g "${own##*:}" -m "$2" "$1" || return 2; CH=1
    fi
  }
  unit_enable() { systemctl is-enabled -q "$1" 2>/dev/null || { sudo -n systemctl enable -q "$1" && CH=1; }; }
  JOURNALD_DIR=/etc/systemd/journald.conf.d; SYSCTL_DIR=/etc/sysctl.d
else
  REAL=0
  priv() { "$@"; }                                           # the calling user, under the prefix
  mk_dir() {                                                 # the permission bits only: an owner, a group and
    local m="$2"; [ "${#m}" -gt 3 ] && m="${m: -3}"          # the set-group-id bit cannot be given here
    if [ ! -d "$1" ]; then mkdir -p "$1" || return 2; CH=1; fi
    if [ -z "$(find "$1" -maxdepth 0 -perm "$m")" ]; then chmod "$m" "$1" || return 2; CH=1; fi
  }
  shim() { PYTHONPATH="$RELEASE" PYTHONDONTWRITEBYTECODE=1 "$SHIM_PY" -m ops.launch.fine3.fleet.meshd ctl --plan "$PLAN" "$@"; }
  unit_enable() { [ -e "$VAR/meshd/enabled/$1" ] || { shim enable "$1" >/dev/null && CH=1; }; }
  JOURNALD_DIR="$PREFIX/etc/systemd/journald.conf.d"; SYSCTL_DIR="$PREFIX/etc/sysctl.d"
fi
# ===================================================================================================

stage() { CUR="$1"; CH=0; }
done_stage() { if [ "$CH" = 1 ]; then echo "STAGE $CUR changed"; else echo "STAGE $CUR ok"; fi; }
skip_stage() { echo "STAGE $1 skipped $2"; }
refuse() { echo "STAGE $CUR REFUSED REFUSED_$1: $2"; echo "BOOTSTRAP_DONE host=$HOST refused=1"; exit 3; }
soft_refuse() { echo "STAGE $CUR REFUSED REFUSED_$1: $2"; RC=3; }
warn() { echo "WARN $CUR: $*"; }
fact() { echo "FACT $1=$2"; }
not_shown() { echo "NOT_SHOWN $*"; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
put_file() {  # staged destination mode: 0 = written, 1 = already the same
  if [ -f "$2" ] && cmp -s "$1" "$2"; then return 1; fi
  priv mkdir -p "$(dirname "$2")" && priv install -m "$3" "$1" "$2" || refuse WRITE_FAILED "cannot write $2"
  return 0
}

# ---------------------------------------------------------------------------------------- preflight
stage preflight
if [ -r /etc/os-release ]; then OS="$(. /etc/os-release; echo "${NAME:-?} ${VERSION_ID:-?}")"; else OS="$(uname -s) $(uname -r)"; fi
fact os "$OS"
case "$OS" in "Ubuntu 24.04"*) ;; *) warn "the kit is written for Ubuntu 24.04; this host is $OS";; esac
fact kernel "$(uname -r)"
ARCH="$(uname -m)"; [ "$ARCH" = arm64 ] && ARCH=aarch64; [ "$ARCH" = amd64 ] && ARCH=x86_64
fact arch "$ARCH"
[ "$ARCH" = "$WANT_ARCH" ] || refuse ARCH_MISMATCH "this host is $ARCH, the inventory says $WANT_ARCH: the binaries of the release are per architecture"
CORES="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)"; fact cores "$CORES"
if [ -r /proc/meminfo ]; then MEM_GIB=$(( $(awk '/^MemTotal:/{print $2}' /proc/meminfo) / 1048576 )); else MEM_GIB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )); fi
fact memory_gib "$MEM_GIB"
[ "$WANT_CORES" -gt 0 ] && [ "$CORES" -lt "$WANT_CORES" ] && warn "$CORES cores, the inventory says $WANT_CORES"
[ "$WANT_MEM_GIB" -gt 0 ] && [ "$MEM_GIB" -lt "$WANT_MEM_GIB" ] && warn "$MEM_GIB GiB of memory, the inventory says $WANT_MEM_GIB"
if [ -n "$DATA_DIR" ]; then
  [ -d "$DATA_DIR" ] || refuse DATA_DIR_MISSING "the inventory names the disk path $DATA_DIR and it does not exist on this host (mount the disk first; the kit does not format or mount)"
  fact disks "$(df -Pk "$DATA_DIR" | awk 'NR==2{printf "%s on %s, %d GiB free", $1, $6, $4/1048576}')"
else
  fact disks "$(df -Pk / | awk 'NR==2{printf "%s on %s, %d GiB free (no data_dir in the inventory)", $1, $6, $4/1048576}')"
fi
if command -v timedatectl >/dev/null 2>&1 && SYNC="$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" && [ -n "$SYNC" ]; then
  fact time_synced "$SYNC"
  [ "$SYNC" = yes ] || refuse CLOCK_NOT_SYNCED "timedatectl says NTPSynchronized=$SYNC: every signed record carries a time (fix: sudo timedatectl set-ntp true, then wait for 'System clock synchronized: yes')"
elif [ "$REAL" = 1 ]; then
  refuse CLOCK_NOT_SYNCED "timedatectl gives no answer on this host: time synchronisation cannot be checked"
else
  fact time_synced unknown
  not_shown "time synchronisation check (no timedatectl answer here): timedatectl show -p NTPSynchronized --value   # must print yes"
fi
command -v python3 >/dev/null 2>&1 || refuse NO_PYTHON3 "python3 is not installed"
fact python3 "$(python3 -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
fact nofile_hard "$(ulimit -Hn)"
fact conntrack_max "$(cat /proc/sys/net/netfilter/nf_conntrack_max 2>/dev/null || echo absent)"
if [ -d /run/systemd/system ]; then fact systemd yes; else fact systemd no; fi
if systemctl --user show-environment >/dev/null 2>&1; then fact user_systemd yes; else fact user_systemd no; fi
if [ "$REAL" = 1 ]; then
  sudo -n true 2>/dev/null || refuse NO_SUDO "sudo -n fails for $(id -un). Add this line with visudo -f /etc/sudoers.d/mesh-bootstrap:   $(id -un) ALL=(ALL) NOPASSWD:ALL"
  [ -d /run/systemd/system ] || refuse NO_SYSTEMD "this host does not run systemd"
fi
done_stage

if [ "$CHECK_ONLY" = 1 ]; then
  for s in user dirs release python units firewall; do skip_stage "$s" check-only; done
else

# ---------------------------------------------------------------------------------------- service user
stage user
if [ "$REAL" = 1 ]; then
  if [ -n "$SVC_GROUP" ] && ! getent group "$SVC_GROUP" >/dev/null 2>&1; then
    sudo -n groupadd --system "$SVC_GROUP" || refuse GROUPADD_FAILED "groupadd $SVC_GROUP failed"; CH=1
  fi
  for u in $SVC_USERS; do
    if ! id -u "$u" >/dev/null 2>&1; then
      if [ -n "$SVC_GROUP" ]; then
        sudo -n useradd --system --gid "$SVC_GROUP" --home-dir "$VAR" --no-create-home --shell /usr/sbin/nologin "$u" || refuse USERADD_FAILED "useradd $u failed"
      else
        sudo -n useradd --system --home-dir "$VAR" --no-create-home --shell /usr/sbin/nologin "$u" || refuse USERADD_FAILED "useradd $u failed"
      fi
      CH=1
    fi
    [ "$(id -u "$u")" != 0 ] || refuse SERVICE_USER_IS_ROOT "the service user $u has uid 0"
    if [ -n "$SVC_GROUP" ] && ! id -nG "$u" | tr ' ' '\n' | grep -qx "$SVC_GROUP"; then
      sudo -n usermod -a -G "$SVC_GROUP" "$u" || refuse USERADD_FAILED "cannot add $u to $SVC_GROUP"; CH=1
    fi
  done
  done_stage
else
  not_shown "the dedicated service users ($SVC_USERS; group ${SVC_GROUP:-one a user}) and the owner, group and set-group-id bit of every directory and key (the rehearsal runs every role and owns every file as $(id -un)): sudo groupadd --system ${SVC_GROUP:-<group>}; for u in $SVC_USERS; do sudo useradd --system --home-dir $VAR --no-create-home --shell /usr/sbin/nologin \$u; id \$u; done; sudo find $VAR $ETC -maxdepth 3 -printf '%u:%g %m %p\\n'"
  skip_stage user "prefix mode: roles run as $(id -un)"
fi

# ---------------------------------------------------------------------------------------- directories
stage dirs
dir_owner() {  # the plan's owner and mode of a path ("owner mode"), or the default given
  local hit; hit="$(printf '%s\n' "$DIRS" | awk -F'|' -v p="$1" '$1==p{print $2" "$3" "$4; exit}')"
  if [ -n "$hit" ]; then echo "$hit"; else echo "$2"; fi
}
if [ "$HAVE_DIRS" = 0 ]; then
  for d in "$OPT" "$RELEASES" "$BIN" "$ETC" "$PIN_DIR"; do mk_dir "$d" 755 root || refuse MKDIR_FAILED "$d"; done
else
  for d in "$OPT" "$RELEASES" "$BIN" "$ETC" "$PIN_DIR"; do
    set -- $(dir_owner "$d" "root 755"); mk_dir "$d" "$2" "$1" "${3:-}" || refuse MKDIR_FAILED "$d"
  done
fi
if [ "$HAVE_DIRS" = 0 ]; then
  mk_dir "$VAR" 755 service || refuse MKDIR_FAILED "$VAR"
  mk_dir "$KEYS" 700 service || refuse MKDIR_FAILED "$KEYS"
  mk_dir "$LOG" 755 service || refuse MKDIR_FAILED "$LOG"
else
  [ -d "$VAR" ] || mk_dir "$VAR" 755 root || refuse MKDIR_FAILED "$VAR"
fi
for pair in "work:$WORK" "state:$STATE" "serve:$SERVE"; do
  name="${pair%%:*}"; path="${pair#*:}"
  if [ -n "$DATA_DIR" ]; then
    target="$DATA_DIR/$RUN/$name"
    [ "$REAL" = 1 ] && { [ -d "$DATA_DIR/$RUN" ] || { sudo -n install -d -m 755 "$DATA_DIR/$RUN" && CH=1; }; }
    [ "$REAL" = 0 ] && { [ -d "$DATA_DIR/$RUN" ] || { mkdir -p "$DATA_DIR/$RUN" && CH=1; }; }
    set -- $(dir_owner "$path" "service 755")
    mk_dir "$target" "$2" "$1" "${3:-}" || refuse MKDIR_FAILED "$target"
    if [ -L "$path" ]; then
      [ "$(readlink "$path")" = "$target" ] || refuse PATH_TAKEN "$path links to $(readlink "$path"), the plan wants $target"
    elif [ -e "$path" ]; then
      refuse PATH_TAKEN "$path exists and is not a link; the inventory puts it on $DATA_DIR (move its content to $target and remove it)"
    else
      priv ln -s "$target" "$path" || refuse LINK_FAILED "$path"; CH=1
    fi
  else
    set -- $(dir_owner "$path" "service 755")
    mk_dir "$path" "$2" "$1" "${3:-}" || refuse MKDIR_FAILED "$path"
  fi
done
# every directory the plan lists for this host, with its owner (the role's user) and mode
while IFS='|' read -r d_path d_owner d_mode d_group; do
  [ -n "$d_path" ] || continue
  case "$d_path" in "$WORK"|"$STATE"|"$SERVE") continue;; esac
  mk_dir "$d_path" "$d_mode" "$d_owner" "$d_group" || refuse MKDIR_FAILED "$d_path"
done <<EOF_DIRS
$DIRS
EOF_DIRS
done_stage

# ---------------------------------------------------------------------------------------- release
stage release
REL_DIR="$RELEASES/$STAMP"
verify_tree() {
  python3 - "$1" "$STAMP" <<'PY'
import importlib.util, sys
tree, stamp = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("release_stamp", tree + "/ops/launch/fine3/release_stamp.py")
if spec is None:
    sys.exit("the tree holds no ops/launch/fine3/release_stamp.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["release_stamp"] = mod
try:
    spec.loader.exec_module(mod)
    got = mod.verify_stamped_tree(tree, expected_stamp=stamp)
except Exception as exc:
    sys.exit("%s: %s" % (type(exc).__name__, exc))
print("RELEASE_TREE_VERIFIED stamp=%s files=%d" % (got["stamp"], got["file_count"]))
PY
}
if [ ! -f "$REL_DIR/STAMP" ]; then
  [ -f "$STAGE_DIR/$TAR" ] || refuse RELEASE_NOT_STAGED "$STAGE_DIR/$TAR is missing"
  GOT="$(sha256_of "$STAGE_DIR/$TAR")"
  [ "$GOT" = "$TAR_SHA" ] || refuse RELEASE_DIGEST "$TAR is $GOT, the release says $TAR_SHA: not unpacked"
  priv rm -rf "$REL_DIR.part"; priv mkdir -p "$REL_DIR.part" && priv tar -xzf "$STAGE_DIR/$TAR" -C "$REL_DIR.part" || refuse RELEASE_UNPACK "tar failed"
  OUT="$(verify_tree "$REL_DIR.part" 2>&1)" || { priv rm -rf "$REL_DIR.part"; refuse RELEASE_TREE "$OUT"; }
  priv mv "$REL_DIR.part" "$REL_DIR" || refuse RELEASE_UNPACK "cannot move the tree into place"
  CH=1
fi
OUT="$(verify_tree "$REL_DIR" 2>&1)" || refuse RELEASE_TREE "$REL_DIR no longer matches its manifest: $OUT"
echo "$OUT"
if [ "$(readlink "$RELEASE" 2>/dev/null)" != "$REL_DIR" ]; then priv ln -sfn "$REL_DIR" "$RELEASE" || refuse LINK_FAILED "$RELEASE"; CH=1; fi
for pair in "pxp2p:$PXP2P_SHA" "etcd:$ETCD_SHA"; do
  name="${pair%%:*}"; want="${pair#*:}"
  [ -n "$want" ] || refuse NO_BINARY_FOR_ARCH "the release holds no $name for $WANT_ARCH (build it on a $WANT_ARCH machine from the same checkout and build the release again)"
  if [ ! -f "$BIN/$name" ] || [ "$(sha256_of "$BIN/$name")" != "$want" ]; then
    [ -f "$STAGE_DIR/bin/$name" ] || refuse BINARY_NOT_STAGED "$STAGE_DIR/bin/$name is missing"
    GOT="$(sha256_of "$STAGE_DIR/bin/$name")"
    [ "$GOT" = "$want" ] || refuse BINARY_DIGEST "$name is $GOT, the release says $want: not installed"
    priv install -m 755 "$STAGE_DIR/bin/$name" "$BIN/$name" || refuse WRITE_FAILED "$BIN/$name"
    CH=1
  fi
done
if [ -n "${WIRE_MATH_SHA:-}" ]; then
  WM_DST="$REL_DIR/mesh/wire/libmesh_wire_math_sealed.so"
  if [ -L "$WM_DST" ]; then priv rm -f "$WM_DST"; fi
  if [ ! -f "$WM_DST" ] || [ "$(sha256_of "$WM_DST")" != "$WIRE_MATH_SHA" ]; then
    [ -f "$STAGE_DIR/bin/wire_math" ] && [ ! -L "$STAGE_DIR/bin/wire_math" ] || refuse BINARY_NOT_STAGED "$STAGE_DIR/bin/wire_math is missing or symlink"
    GOT="$(sha256_of "$STAGE_DIR/bin/wire_math")"
    [ "$GOT" = "$WIRE_MATH_SHA" ] || refuse BINARY_DIGEST "wire_math is $GOT, the release says $WIRE_MATH_SHA: not installed"
    priv install -m 644 "$STAGE_DIR/bin/wire_math" "$WM_DST" || refuse WRITE_FAILED "$WM_DST"
    CH=1
  fi
fi
CAPS="$("$BIN/pxp2p" --parallax-role participant --print-capabilities 2>&1)"
case "$CAPS" in *'"genesis_versions":[1,2,3]'*) echo "SIDECAR_CAPABILITIES_OK";; *) refuse SIDECAR_TOO_OLD "pxp2p --print-capabilities gave: $(echo "$CAPS" | head -c 300)";; esac
put_file "$STAGE_DIR/plan.json" "$PLAN" 644 && CH=1
[ -f "$HOST_ENV" ] || { : > "$STAGE_DIR/host.env.empty"; put_file "$STAGE_DIR/host.env.empty" "$HOST_ENV" 644 && CH=1; }
done_stage

# ---------------------------------------------------------------------------------------- python
stage python
PY_SKIPPED=0
if [ "$PY_MODE" = existing ]; then
  [ -n "$PY_BIN" ] && [ -x "$PY_BIN" ] || refuse PYTHON_MISSING "python mode 'existing': the inventory's python_bin '$PY_BIN' is not an executable on this host"
  printf '#!/bin/sh\n# written by the deployment kit: the interpreter the inventory names for this host\nexec %s "$@"\n' "$PY_BIN" > "$STAGE_DIR/python.wrapper"
  priv mkdir -p "$VENV/bin"
  put_file "$STAGE_DIR/python.wrapper" "$VENV/bin/python" 755 && CH=1
elif [ "$REAL" = 1 ]; then
  [ -n "$UV_SHA" ] || refuse NO_UV_FOR_ARCH "no pinned uv for $WANT_ARCH"
  if [ ! -x "$BIN/uv" ] || [ "$("$BIN/uv" --version 2>/dev/null | awk '{print $2}')" != "$UV_VERSION" ]; then
    URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$WANT_ARCH-unknown-linux-gnu.tar.gz"
    curl -fsSL --retry 3 -o "$STAGE_DIR/uv.tar.gz" "$URL" || refuse UV_DOWNLOAD "cannot fetch $URL"
    GOT="$(sha256_of "$STAGE_DIR/uv.tar.gz")"
    [ "$GOT" = "$UV_SHA" ] || refuse UV_DIGEST "uv $UV_VERSION is $GOT, pinned $UV_SHA: not installed"
    tar -xzf "$STAGE_DIR/uv.tar.gz" -C "$STAGE_DIR" && sudo -n install -m 755 "$STAGE_DIR/uv-$WANT_ARCH-unknown-linux-gnu/uv" "$BIN/uv" || refuse WRITE_FAILED "$BIN/uv"
    CH=1
  fi
  LOCK_SHA="$(sha256_of "$RELEASE/uv.lock" 2>/dev/null)"
  [ -n "$LOCK_SHA" ] || refuse NO_LOCK_FILE "the release holds no uv.lock"
  if [ "$(cat "$VENV/.mesh_lock_sha256" 2>/dev/null)" != "$LOCK_SHA" ]; then
    sudo -n env UV_PROJECT_ENVIRONMENT="$VENV" UV_PYTHON_INSTALL_DIR="$OPT/python" UV_CACHE_DIR="$OPT/uv-cache" \
      "$BIN/uv" sync --frozen --no-dev --no-install-project --project "$RELEASE" 2>&1 | tail -5 || refuse UV_SYNC "uv sync failed"
    [ -x "$VENV/bin/python" ] || refuse UV_SYNC "uv sync left no $VENV/bin/python"
    echo "$LOCK_SHA" | sudo -n tee "$VENV/.mesh_lock_sha256" >/dev/null
    CH=1
  fi
else
  not_shown "the interpreter from the release's lock file (python mode 'uv' needs a real host and the network): sudo env UV_PROJECT_ENVIRONMENT=$VENV $BIN/uv sync --frozen --no-dev --no-install-project --project $RELEASE && $VENV/bin/python -c 'import $PY_IMPORTS'"
  PY_SKIPPED=1
fi
if [ "$PY_SKIPPED" = 1 ]; then
  skip_stage python "prefix mode with python mode 'uv'"
else
  OUT="$("$VENV/bin/python" -c "import $PY_IMPORTS" 2>&1)" || refuse PYTHON_IMPORTS "$VENV/bin/python cannot import $PY_IMPORTS: $(echo "$OUT" | tail -1)"
  done_stage
fi
SHIM_PY="$VENV/bin/python"; [ -x "$SHIM_PY" ] || SHIM_PY=python3

# ---------------------------------------------------------------------------------------- units
stage units
UNITS_CH=0
priv mkdir -p "$UNITS"
for f in "$STAGE_DIR"/units/*.service; do
  [ -f "$f" ] || continue
  put_file "$f" "$UNITS/$(basename "$f")" 644 && { CH=1; UNITS_CH=1; }
done
for f in "$UNITS"/mesh-"$RUN"-*.service; do
  [ -f "$f" ] || continue
  [ -f "$STAGE_DIR/units/$(basename "$f")" ] || warn "$(basename "$f") is on the host and not in the plan any more (the kit does not stop or remove it)"
done
if [ "$REAL" = 1 ] && [ "$UNITS_CH" = 1 ]; then sudo -n systemctl daemon-reload || refuse DAEMON_RELOAD "systemctl daemon-reload failed"; fi
for u in $ROLE_UNITS; do unit_enable "$u" || refuse UNIT_ENABLE "$u"; done
put_file "$STAGE_DIR/journald.conf" "$JOURNALD_DIR/mesh-$RUN.conf" 644 && { CH=1; JCH=1; } || JCH=0
put_file "$STAGE_DIR/sysctl.conf" "$SYSCTL_DIR/90-mesh-$RUN.conf" 644 && { CH=1; SCH=1; } || SCH=0
if [ "$REAL" = 1 ]; then
  [ "$JCH" = 1 ] && { sudo -n systemctl restart systemd-journald || warn "journald restart failed"; }
  sudo -n modprobe nf_conntrack 2>/dev/null
  [ "$SCH" = 1 ] && { sudo -n sysctl --system >/dev/null || warn "sysctl --system failed"; }
  LIVE="$(cat /proc/sys/net/netfilter/nf_conntrack_max 2>/dev/null || echo 0)"
  [ "$LIVE" -ge "$WANT_CONNTRACK" ] || { sudo -n sysctl -q -w "net.netfilter.nf_conntrack_max=$WANT_CONNTRACK"; LIVE="$(cat /proc/sys/net/netfilter/nf_conntrack_max 2>/dev/null || echo 0)"; }
  [ "$LIVE" -ge "$WANT_CONNTRACK" ] || refuse CONNTRACK "nf_conntrack_max is $LIVE, the plan needs $WANT_CONNTRACK"
  fact conntrack_max "$LIVE"
  if [ "$WANT_RMEM_MAX" -gt 0 ]; then
    LR="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"
    [ "$LR" -ge "$WANT_RMEM_MAX" ] || { sudo -n sysctl -q -w "net.core.rmem_max=$WANT_RMEM_MAX"; LR="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"; }
    [ "$LR" -ge "$WANT_RMEM_MAX" ] || warn "net.core.rmem_max is $LR, owner plan wants $WANT_RMEM_MAX"
    fact rmem_max "$LR"
  fi
  if [ "$WANT_WMEM_MAX" -gt 0 ]; then
    LW="$(cat /proc/sys/net/core/wmem_max 2>/dev/null || echo 0)"
    [ "$LW" -ge "$WANT_WMEM_MAX" ] || { sudo -n sysctl -q -w "net.core.wmem_max=$WANT_WMEM_MAX"; LW="$(cat /proc/sys/net/core/wmem_max 2>/dev/null || echo 0)"; }
    [ "$LW" -ge "$WANT_WMEM_MAX" ] || warn "net.core.wmem_max is $LW, owner plan wants $WANT_WMEM_MAX"
    fact wmem_max "$LW"
  fi
  NR_OPEN="$(cat /proc/sys/fs/nr_open)"
  [ "$NR_OPEN" -ge "$NOFILE" ] || refuse LOW_NOFILE "fs.nr_open is $NR_OPEN: the units' LimitNOFILE=$NOFILE cannot be granted"
  fact nofile_hard "$NR_OPEN"
else
  not_shown "the journald limits (file written to $JOURNALD_DIR/mesh-$RUN.conf, journald not restarted): sudo systemctl restart systemd-journald && journalctl --disk-usage"
  not_shown "the sysctl values (file written to $SYSCTL_DIR/90-mesh-$RUN.conf, not applied; nf_conntrack_max wanted $WANT_CONNTRACK): sudo modprobe nf_conntrack && sudo sysctl --system && sysctl net.netfilter.nf_conntrack_max"
  not_shown "systemd itself (units are run by the supervisor shim meshd from the same files; it applies CPUAffinity= on Linux; User=, Group=, CPUQuota=, MemoryMax=, MemoryHigh= and TasksMax= are recorded and NOT applied): sudo systemctl daemon-reload && systemctl is-enabled $ROLE_UNITS && systemd-analyze verify $UNITS/mesh-$RUN-*.service"
  [ "$(ulimit -Hn)" = unlimited ] || [ "$(ulimit -Hn)" -ge "$NOFILE" ] || warn "the hard open file limit here is $(ulimit -Hn): the shim cannot give the units LimitNOFILE=$NOFILE"
fi
done_stage

# ---------------------------------------------------------------------------------------- firewall
stage firewall
put_file "$STAGE_DIR/firewall.v4" "$FW" 644 && { CH=1; FCH=1; } || FCH=0
put_file "$STAGE_DIR/firewall.v46" "${FW}6" 644 && { CH=1; FCH=1; }
if [ "$REAL" = 1 ]; then
  CLIENT="${SSH_CONNECTION:-}"; CLIENT="${CLIENT%% *}"
  if [ -n "$CLIENT" ]; then
    python3 - "$FW" "$CLIENT" "$SSH_PORT" <<'PY' || refuse WOULD_LOCK_OUT_SSH "the rules do not accept ssh (port $SSH_PORT) from $CLIENT, the address this very connection comes from: add it to mgmt_cidrs in the inventory and plan again. Nothing was applied."
import ipaddress, re, sys
rules, client, port = open(sys.argv[1]).read().splitlines(), ipaddress.ip_address(sys.argv[2]), sys.argv[3]
for ln in rules:
    if not ln.startswith("-A INPUT") or " -p tcp " not in ln or not ln.rstrip().endswith("-j ACCEPT") or ("--dport %s " % port) not in ln + " ":
        continue
    m = re.search(r" -s (\S+)", ln)
    if m is None or (client.version == 4 and client in ipaddress.ip_network(m.group(1), strict=False)):
        sys.exit(0)
sys.exit(1)
PY
  fi
  sudo -n iptables-restore --test "$FW" || refuse FIREWALL_INVALID "iptables-restore --test rejects $FW"
  sudo -n ip6tables-restore --test "${FW}6" || refuse FIREWALL_INVALID "ip6tables-restore --test rejects ${FW}6"
  unit_enable "$FW_UNIT" || refuse UNIT_ENABLE "$FW_UNIT"
  if [ "$FCH" = 1 ] || ! systemctl is-active -q "$FW_UNIT"; then sudo -n systemctl restart "$FW_UNIT" || refuse FIREWALL_APPLY "$FW_UNIT failed to start"; CH=1; fi
  sudo -n iptables -S INPUT | head -1 | grep -q -- '-P INPUT DROP' || refuse FIREWALL_APPLY "the INPUT policy is not DROP after the unit ran"
  done_stage
elif iptables -S >/dev/null 2>&1; then
  iptables-restore --test "$FW" || refuse FIREWALL_INVALID "iptables-restore --test rejects $FW"
  if [ "$FCH" = 1 ] || ! iptables -S INPUT | head -1 | grep -q -- '-P INPUT DROP'; then iptables-restore "$FW" || refuse FIREWALL_APPLY "iptables-restore failed"; CH=1; fi
  if ip6tables -S >/dev/null 2>&1; then ip6tables-restore "${FW}6" || warn "ip6tables-restore failed"; else not_shown "the IPv6 deny rules (no ip6tables here): sudo ip6tables-restore --test ${FW}6 && sudo ip6tables-restore ${FW}6 && sudo ip6tables -S"; fi
  echo "FIREWALL_APPLIED rules=$(iptables -S INPUT | wc -l | tr -d ' ')"
  not_shown "the firewall unit under systemd and the check that the rules keep the operator's own ssh connection (no ssh connection in a rehearsal; the rules themselves ARE applied here with iptables-restore): sudo systemctl restart $FW_UNIT && sudo iptables -S INPUT"
  done_stage
else
  not_shown "the firewall (rules written to $FW; this user cannot run iptables here): sudo iptables-restore --test $FW && sudo systemctl restart $FW_UNIT && sudo iptables -S INPUT"
  if [ "$CH" = 1 ]; then echo "STAGE firewall changed (written, not applied)"; else echo "STAGE firewall ok (written, not applied)"; fi
fi

fi  # CHECK_ONLY

# ---------------------------------------------------------------------------------------- keys (read only)
stage keys
BAD=""
N=0
key_owner() {  # the user that must own a key file: the owner of the deepest directory of the plan that holds it
  printf '%s\n' "$DIRS" | awk -F'|' -v f="$1" -v dflt="$SVC_USER" '
    $1 != "" && index(f, $1 "/") == 1 && length($1) > best { best = length($1); who = $2 }
    END { print (who == "" ? dflt : who) }'
}
if priv test -d "$KEYS"; then
  [ "$HAVE_DIRS" = 1 ] || [ -n "$(priv find "$KEYS" -maxdepth 0 -perm 700)" ] || BAD="$BAD $KEYS(directory not 0700)"
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    N=$((N+1))
    [ -n "$(priv find "$f" -maxdepth 0 -perm 600)" ] || BAD="$BAD $f(not 0600)"
    [ -n "$(priv find "$(dirname "$f")" -maxdepth 0 -perm 700)" ] || BAD="$BAD $(dirname "$f")(directory of a key not 0700)"
    if [ "$REAL" = 1 ]; then
      want="$(key_owner "$f")"
      [ -n "$(sudo -n find "$f" -maxdepth 0 -user "$want")" ] || BAD="$BAD $f(not owned by $want)"
    fi
  done <<EOF_KEYS
$(printf '%s\n' "$KEY_DIRS" | while IFS= read -r kd; do [ -n "$kd" ] && priv find -L "$kd" -type f \( -name '*.seed' -o -name '*.key' \) 2>/dev/null; done)
EOF_KEYS
fi
fact key_files "$N"
case " $ROLES " in
  *" ceremony "*) ;;
  *) for f in "$WORK/keys/root.seed" "$WORK/pki/tls_ca.key"; do
       if priv test -e "$f"; then BAD="$BAD $f(the root seed and the CA key stay on the ceremony host)"; fi
     done;;
esac
if [ -n "$BAD" ]; then soft_refuse KEY_MATERIAL "$BAD"; else done_stage; fi
echo "BOOTSTRAP_DONE host=$HOST refused=$([ "$RC" = 0 ] && echo 0 || echo 1)"
exit "$RC"
'''


def host_files(plan: dict, host: str, release: dict) -> dict[str, bytes]:
    """The small files staged on the host at every run (the release tar and the binaries travel on their own)."""
    h = plan["hosts"][host]
    files: dict[str, bytes] = {
        "plan.json": (json.dumps(plan, indent=1, sort_keys=True) + "\n").encode(),
        "release.json": (json.dumps(release, indent=1, sort_keys=True) + "\n").encode(),
        "firewall.v4": PL.render_iptables(plan, host).encode(),
        "firewall.v46": PL.IP6TABLES_DENY.encode(),
        "sysctl.conf": PL.render_sysctl(plan, host).encode(),
        "journald.conf": PL.JOURNALD_CONF.encode(),
        f"units/mesh-{plan['run_name']}-firewall.service": PL.render_firewall_unit(plan).encode(),
    }
    for u in h["units"]:
        files[f"units/{u['unit']}"] = PL.render_unit(plan, host, u).encode()
    return files


def _tar_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in sorted(files):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(files[name]), 0o644, 0
            tf.addfile(ti, io.BytesIO(files[name]))
    return buf.getvalue()


def parse_output(host: str, text: str, rc: int) -> dict:
    report: dict = {"host": host, "facts": {}, "changed": [], "stages": {}, "not_shown": [], "refusals": [],
                    "warnings": [], "exit_code": rc}
    for ln in text.splitlines():
        if ln.startswith("FACT "):
            k, _, v = ln[5:].partition("=")
            report["facts"][k] = v
        elif ln.startswith("NOT_SHOWN "):
            report["not_shown"].append(ln[10:])
        elif ln.startswith("WARN "):
            report["warnings"].append(ln[5:])
        elif ln.startswith("STAGE "):
            name, _, rest = ln[6:].partition(" ")
            status = rest.split(" ", 1)[0]
            report["stages"][name] = rest
            if status == "changed":
                report["changed"].append(name)
            elif status == "REFUSED":
                report["refusals"].append(f"{name}: {rest[len('REFUSED '):]}")
    if "BOOTSTRAP_DONE" not in text and not report["refusals"]:
        report["refusals"].append(f"REFUSED_BOOTSTRAP_INCOMPLETE: the script ended with exit {rc} without finishing: {text[-600:]}")
    for k in ("os", "kernel", "arch", "cores", "memory_gib", "disks", "time_synced", "nofile_hard", "conntrack_max",
              "user_systemd", "systemd"):
        report["facts"].setdefault(k, None)
    return report


def bootstrap_host(plan: dict, host: str, release: dict, release_dir: Path, transport: Transport, *,
                   check_only: bool = False, timeout: float = 1800.0) -> dict:
    """Stage and run the bootstrap of one host; the report says what changed, what was refused and what a
    rehearsal could not show. Safe to run again: a second run on an unchanged host reports no change."""
    release_dir = Path(release_dir)
    h = plan["hosts"][host]
    sd = stage_dir(plan)
    p = plan["paths"]
    # the clock, against this machine's: half the round trip is the uncertainty of the measurement
    t0 = time.time()
    rc, out = transport.run("python3 -c 'import time; print(repr(time.time()))' 2>/dev/null || date +%s")
    t1 = time.time()
    try:
        offset = float(out.strip().splitlines()[-1]) - (t0 + t1) / 2
    except (ValueError, IndexError):
        return {"host": host, "facts": {}, "changed": [], "stages": {}, "not_shown": [], "warnings": [], "exit_code": rc,
                "refusals": [f"preflight: REFUSED_HOST_UNREACHABLE: {transport.name}: exit {rc}: {out.strip()[-300:]}"]}
    if abs(offset) > MAX_CLOCK_OFFSET_S + (t1 - t0) / 2:
        return {"host": host, "facts": {"clock_offset_s": round(offset, 3)}, "changed": [], "stages": {}, "not_shown": [],
                "warnings": [], "exit_code": 3,
                "refusals": [f"preflight: REFUSED_CLOCK_OFFSET: the host's clock is {offset:+.2f} s from the operator's "
                             f"(limit {MAX_CLOCK_OFFSET_S} s, round trip {t1 - t0:.2f} s): nothing was touched"]}
    if not check_only:
        # what is already there is not sent again (the same digests are checked again by the script)
        bins = (release.get("binaries") or {}).get(h["arch"], {})
        probe = [f"[ -f {shlex.quote(p['releases'] + '/' + release['stamp'] + '/STAMP')} ] && echo HAVE tree"]
        for name in ("pxp2p", "etcd"):
            f = shlex.quote(f"{p['bin']}/{name}")
            probe.append(f"[ -f {f} ] && echo HAVE {name} $( (sha256sum {f} 2>/dev/null || shasum -a 256 {f}) | cut -d' ' -f1)")
        _, have = transport.run("\n".join(probe) + "\ntrue")
        transport.run(f"rm -rf {shlex.quote(sd)}/units; mkdir -p {shlex.quote(sd)}/bin", check=True)
        transport.put_tar(_tar_of(host_files(plan, host, release)), sd)
        if "HAVE tree" not in have:
            transport.put_file(release_dir / release["tar"], f"{sd}/{release['tar']}", timeout=timeout)
        for name in ("pxp2p", "etcd"):
            meta = bins.get(name)
            if meta and f"HAVE {name} {meta['sha256']}" not in have:
                transport.put_file(release_dir / "bin" / h["arch"] / name, f"{sd}/bin/{name}", 0o755, timeout=timeout)
    rc, text = transport.run(render_bootstrap(plan, host, release, check_only=check_only), timeout=timeout)
    report = parse_output(host, text, rc)
    report["facts"]["clock_offset_s"] = round(offset, 3)
    report["check_only"] = bool(check_only)
    report["output_tail"] = text[-1500:]
    return report
