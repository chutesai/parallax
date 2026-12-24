#!/bin/sh
# Install and start a learner of the run named by the operator's command, for the current user only.
# One script for a Spark (Linux aarch64, NVIDIA GB10) and a Mac (Apple silicon). VOLUNTEER.md describes it.
#
# It never asks for root, writes only under ~/.mesh-learner and ONE supervisor file of this user
# (~/.config/systemd/user/mesh-learner.service or ~/Library/LaunchAgents/ai.mesh.learner.plist), and the learner
# it starts opens no listening port: it only dials out to the operator's servers.
#
# Every step prints one line: "[mesh-learner] <step>: ok ..." or "[mesh-learner] <step>: FAILED <reason> -- <what to do>".
set -u

# ---- what a machine needs, per capacity class (GiB of memory; GiB free under ~/.mesh-learner for the join) -------
#   class            memory  disk   why
#   spark-gb10-128   96      120    the first download is 55 to 69 GB; the learner stops saving its state under 80 GiB free
#   m5max-128        96      120    the same
MIN_MEMORY_GIB_spark_gb10_128=96;  MIN_DISK_GIB_spark_gb10_128=120
MIN_MEMORY_GIB_m5max_128=96;       MIN_DISK_GIB_m5max_128=120
MAX_CLOCK_OFFSET_S=5

# ---- the pinned environment installer (used only when `uv` is not already on the machine) -------------------------
UV_VERSION=0.5.11
UV_SHA256_aarch64_unknown_linux_gnu=055c329c38a93c01d378349d51cb4d521d1998c8a79355ddc00f863ce451942f
UV_SHA256_aarch64_apple_darwin=695f3640d5b1a4e28de7e36e3a2e14072852dcc6c70bf9e4deec6ada00d516b4
UV_SHA256_x86_64_unknown_linux_gnu=14411de26cdea5f5139fafaf2b675b1c633e744dd49c6d6a9fc8817ec065158b

TAG="[mesh-learner]"
ok()   { echo "$TAG $1: ok $2"; }
fail() { echo "$TAG $1: FAILED $2 -- $3"; exit 1; }

PARAMS_URLS=""; TRUST_ROOT=""; TLS_CA=""; ADMISSION_URL=""; NAME=""; CLASS=""; BACKEND=""; ALLOW_CPU=0
PYTHON=""; USER_HOME="${HOME:-}"; SUPERVISOR=auto; UNIT_DIR=""; JOIN_CLIENT=""; MIN_MEM=""; MIN_DISK=""
ASSUME_UID=""; WAIT_MIN=15; NO_WAIT=0; CLOCK_URL=""; SETTLE_S=10; NO_START=0; MIRROR_URLS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --params-url) PARAMS_URLS="$PARAMS_URLS $2"; shift 2;;
    --trust-root-sha256) TRUST_ROOT="$2"; shift 2;;
    --tls-ca-sha256) TLS_CA="$2"; shift 2;;
    --admission-url) ADMISSION_URL="$2"; shift 2;;
    --blob-mirror-url)                                # repeatable: an UNTRUSTED mirror of the model's blobs (each blob is checked against its id)
      case "$2" in http://*|https://*) ;; *) fail "arguments" "the blob mirror $2 is not an http address" "use the exact command the operator published";; esac
      case "$2" in *[[:space:]]*) fail "arguments" "the blob mirror address holds a space" "use the exact command the operator published";; esac
      MIRROR_URLS="$MIRROR_URLS $2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --capacity-class) CLASS="$2"; shift 2;;
    --backend) BACKEND="$2"; shift 2;;
    --allow-cpu) ALLOW_CPU=1; shift;;                 # tests only: a machine without the GPU the class names
    --python) PYTHON="$2"; shift 2;;                  # use this interpreter instead of building an environment
    --home) USER_HOME="$2"; shift 2;;                 # where .mesh-learner goes (default: the user's home)
    --supervisor) SUPERVISOR="$2"; shift 2;;          # auto | systemd | launchd | none
    --unit-dir) UNIT_DIR="$2"; shift 2;;              # tests: write the supervisor file here and do not load it
    --join-client) JOIN_CLIENT="$2"; shift 2;;        # tests: a stand-in for the tree's join client
    --min-memory-gib) MIN_MEM="$2"; shift 2;;
    --min-disk-gib) MIN_DISK="$2"; shift 2;;
    --max-clock-offset-s) MAX_CLOCK_OFFSET_S="$2"; shift 2;;
    --clock-url) CLOCK_URL="$2"; shift 2;;
    --assume-uid) ASSUME_UID="$2"; shift 2;;          # tests: judge the root check as this uid
    --wait-minutes) WAIT_MIN="$2"; shift 2;;
    --settle-s) SETTLE_S="$2"; shift 2;;
    --no-wait) NO_WAIT=1; shift;;
    --no-start) NO_START=1; shift;;
    -h|--help) sed -n '2,9p' "$0"; exit 0;;
    *) fail "arguments" "unknown option $1" "use the exact command the operator published";;
  esac
done

# ---- 1. never as root ----------------------------------------------------------------------------------------------
UID_NOW="${ASSUME_UID:-$(id -u)}"
[ "$UID_NOW" = "0" ] && fail "user" "this is the root user" "run the command as your ordinary user, without sudo: the learner needs no root"
[ -n "$USER_HOME" ] && [ -d "$USER_HOME" ] || fail "user" "no home directory" "run the command as a user with a home directory"
case "$USER_HOME" in *[\&\<\>\"\'\ ]*) fail "user" "the home directory path holds a space or one of & < > quotes" "use an account whose home path is plain";; esac
ok "user" "(uid $UID_NOW, no root needed)"
[ -n "$PARAMS_URLS" ] && [ -n "$TRUST_ROOT" ] || fail "arguments" "--params-url and --trust-root-sha256 are required" "use the exact command the operator published"

ML="$USER_HOME/.mesh-learner"
PKG="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ML/work" "$ML/logs" "$ML/run" "$ML/bin" || fail "user" "cannot create $ML" "check the permissions of your home directory"
chmod 700 "$ML"

# ---- 2. the package is what its list says ---------------------------------------------------------------------------
if command -v sha256sum >/dev/null 2>&1; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
[ -f "$PKG/MANIFEST.sha256" ] && [ -f "$PKG/MANIFEST.json" ] || fail "package" "the package has no list of files" "download it again with the operator's command"
BAD="$(cd "$PKG" && $SUM -c MANIFEST.sha256 2>/dev/null | grep -v ': OK$' | head -3)"
[ -z "$BAD" ] || fail "package" "a file differs from the package's list: $(echo "$BAD" | tr '\n' ' ')" "download the package again with the operator's command; if it repeats tell the operator"
LISTED="$(wc -l < "$PKG/MANIFEST.sha256" | tr -d ' ')"
FOUND="$(cd "$PKG" && find . -type f ! -name MANIFEST.sha256 ! -path '*/__pycache__/*' ! -path '*.egg-info/*' | wc -l | tr -d ' ')"
[ "$LISTED" = "$FOUND" ] || fail "package" "the package holds $FOUND files and its list names $LISTED" "remove $PKG and download the package again"
PXP2P="$PKG/bin/pxp2p"
CAPS="$("$PXP2P" --parallax-role participant --print-capabilities 2>/dev/null)"
case "$CAPS" in *'"genesis_versions":[1,2,3]'*) ;; *) fail "package" "the network helper in the package does not run on this machine or is too old" "check that you used the command for this kind of machine (Spark or Mac)";; esac
ok "package" "($LISTED files match the list; release $(cat "$PKG/RELEASE" 2>/dev/null | head -1))"

# ---- 3. the machine --------------------------------------------------------------------------------------------------
OS="$(uname -s)"; ARCH="$(uname -m)"
case "$OS/$ARCH" in
  Linux/aarch64) DCLASS=spark-gb10-128; DBACKEND=cuda; UVT=aarch64_unknown_linux_gnu;;
  Darwin/arm64)  DCLASS=m5max-128; DBACKEND=mlx-metal; UVT=aarch64_apple_darwin;;
  Linux/x86_64)  [ "$ALLOW_CPU" = 1 ] || fail "machine" "an x86_64 Linux machine is not a supported learner" "use a Spark (NVIDIA GB10) or an Apple silicon Mac"
                 DCLASS=spark-gb10-128; DBACKEND=cuda; UVT=x86_64_unknown_linux_gnu;;
  *) fail "machine" "$OS on $ARCH is not supported" "use a Spark (Linux aarch64, NVIDIA GB10) or an Apple silicon Mac";;
esac
CLASS="${CLASS:-$DCLASS}"; BACKEND="${BACKEND:-$DBACKEND}"
CKEY="$(echo "$CLASS" | tr '-' '_')"
eval "TBL_MEM=\${MIN_MEMORY_GIB_$CKEY:-}"; eval "TBL_DISK=\${MIN_DISK_GIB_$CKEY:-}"
[ -n "$TBL_MEM" ] || fail "machine" "unknown capacity class $CLASS" "use the exact command the operator published"
MIN_MEM="${MIN_MEM:-$TBL_MEM}"; MIN_DISK="${MIN_DISK:-$TBL_DISK}"
if [ "$OS" = Darwin ]; then MEM_GIB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
else MEM_GIB=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 )); fi
[ "$MEM_GIB" -ge "$MIN_MEM" ] || fail "machine" "this machine has $MEM_GIB GiB of memory and class $CLASS needs $MIN_MEM GiB" "this machine cannot run a learner of this run"
DISK_GIB=$(( $(df -Pk "$ML" | awk 'NR==2 {print $4}') / 1048576 ))
[ "$DISK_GIB" -ge "$MIN_DISK" ] || fail "machine" "$DISK_GIB GiB are free under $ML and the join needs $MIN_DISK GiB" "free disk space (the first download is 55 to 69 GB and the learner stops saving its state under 80 GiB free), then run the command again"
if [ "$ALLOW_CPU" = 1 ]; then GPU="none (allowed for a test with --allow-cpu: this is NOT a production learner)"
elif [ "$OS" = Darwin ]; then
  GPU="$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
  case "$GPU" in Apple\ M*) ;; *) fail "machine" "this Mac has no Apple silicon GPU ($GPU)" "use an Apple silicon Mac";; esac
else
  GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  [ -n "$GPU" ] || fail "machine" "nvidia-smi shows no GPU" "install or repair the NVIDIA driver (on a Spark: the system software update), then run the command again"
fi
ok "machine" "($OS $ARCH, $MEM_GIB GiB memory, $DISK_GIB GiB free, GPU: $GPU, class $CLASS)"

# ---- 4. the python environment ----------------------------------------------------------------------------------------
if [ -n "$PYTHON" ]; then
  [ -x "$PYTHON" ] || fail "python" "$PYTHON is not an interpreter" "give the path of a Python 3.10 or newer"
  PY="$PYTHON"; HOW="the interpreter you named"
else
  UV="$(command -v uv 2>/dev/null || true)"
  [ -n "$UV" ] || { [ -x "$ML/bin/uv" ] && UV="$ML/bin/uv"; }
  if [ -z "$UV" ]; then
    eval "WANT=\${UV_SHA256_$UVT}"; T="$(echo "$UVT" | tr '_' '-' | sed 's/x86-64/x86_64/')"
    URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$T.tar.gz"
    curl -fsSL "$URL" -o "$ML/bin/uv.tgz" || fail "python" "could not download the environment installer from $URL" "check the internet connection, or install uv yourself and run the command again"
    GOT="$($SUM "$ML/bin/uv.tgz" | awk '{print $1}')"
    [ "$GOT" = "$WANT" ] || { rm -f "$ML/bin/uv.tgz"; fail "python" "the environment installer's digest is $GOT, expected $WANT" "do not continue; tell the operator"; }
    tar -xzf "$ML/bin/uv.tgz" -C "$ML/bin" && mv "$ML/bin/uv-$T/uv" "$ML/bin/uv" && rm -rf "$ML/bin/uv.tgz" "$ML/bin/uv-$T"
    UV="$ML/bin/uv"
  fi
  [ -f "$PKG/tree/uv.lock" ] || fail "python" "the package has no lock file" "tell the operator the package is incomplete"
  (cd "$PKG/tree" && UV_PROJECT_ENVIRONMENT="$ML/venv" "$UV" sync --frozen --no-dev --no-install-project >"$ML/logs/env.log" 2>&1) \
    || fail "python" "building the environment failed: $(tail -1 "$ML/logs/env.log")" "see $ML/logs/env.log; check the internet connection and run the command again"
  PY="$ML/venv/bin/python"; HOW="built from the package's lock file"
fi
"$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null \
  || fail "python" "$PY is older than Python 3.10 or does not run" "give a newer interpreter with --python, or leave the option out"
ok "python" "($PY, $HOW)"
TOOL="$PKG/learner_tool.py"

# ---- 5. clock and outbound reachability --------------------------------------------------------------------------------
FIRST_PARAMS="$(echo $PARAMS_URLS | awk '{print $1}')"
"$PY" "$TOOL" clock --url "${CLOCK_URL:-$FIRST_PARAMS}" --max-offset-s "$MAX_CLOCK_OFFSET_S" || exit 1
"$PY" "$TOOL" reach --params-url "$FIRST_PARAMS" --admission-url "$ADMISSION_URL" || exit 1

# ---- 6. the installation record and the supervisor file ----------------------------------------------------------------
[ -n "$NAME" ] || NAME="learner-$(hostname 2>/dev/null | tr -c 'A-Za-z0-9\n' '-' | cut -c1-24)"
[ -n "$JOIN_CLIENT" ] || JOIN_CLIENT="$PKG/tree/ops/launch/fine3/learner_join.py"
[ -f "$JOIN_CLIENT" ] || fail "install" "the join client $JOIN_CLIENT is missing" "download the package again"
if [ "$SUPERVISOR" = auto ]; then
  if [ "$OS" = Darwin ]; then SUPERVISOR=launchd
  elif systemctl --user show-environment >/dev/null 2>&1; then SUPERVISOR=systemd
  else SUPERVISOR=none; fi
fi
case "$SUPERVISOR" in
  systemd) UNIT_FILE="${UNIT_DIR:-$USER_HOME/.config/systemd/user}/mesh-learner.service";;
  launchd) UNIT_FILE="${UNIT_DIR:-$USER_HOME/Library/LaunchAgents}/ai.mesh.learner.plist";;
  none) UNIT_FILE="";;
  *) fail "install" "unknown supervisor $SUPERVISOR" "use auto, systemd, launchd or none";;
esac
LOADED=1; [ -n "$UNIT_DIR" ] && LOADED=0
"$PY" - "$ML" "$PY" "$JOIN_CLIENT" "$NAME" "$PKG" "$PXP2P" "$TRUST_ROOT" "$TLS_CA" "$ADMISSION_URL" "$CLASS" "$BACKEND" "$ALLOW_CPU" "$SUPERVISOR" "$UNIT_FILE" "$LOADED" "$MIRROR_URLS" $PARAMS_URLS <<'EOF' || fail "install" "could not write the installation record" "check the permissions of ~/.mesh-learner"
import json, sys
ml, py, jc, name, pkg, px, root, ca, adm, cls, backend, cpu, sup, unit, loaded, mirrors = sys.argv[1:17]
conf = {"python": py, "join_client": jc, "name": name, "work": ml + "/work", "tree": pkg + "/tree", "pxp2p": px,
        "params_urls": sys.argv[17:], "blob_mirror_urls": mirrors.split(), "trust_root_sha256": root, "tls_ca_sha256": ca, "admission_url": adm,
        "capacity_class": cls, "backend": backend, "cpu": cpu == "1", "supervisor": sup, "unit_file": unit,
        "unit_loaded": loaded == "1"}
open(ml + "/install.json", "w").write(json.dumps(conf, indent=1, sort_keys=True) + "\n")
EOF
CTL="$PKG/mesh-learner"
if [ "$SUPERVISOR" = systemd ]; then
  mkdir -p "$(dirname "$UNIT_FILE")"
  cat > "$UNIT_FILE" <<EOF
[Unit]
Description=mesh learner (outbound only; stop it with: sh $CTL stop)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=/bin/sh $CTL run
# the runner ends with 0 only after "mesh-learner stop"; every other end of the learner (no progress, a refused
# work request, code 37 or 89) is a failure here and is started again, with a growing pause
Restart=on-failure
RestartSec=20
RestartSteps=5
RestartMaxDelaySec=300
KillMode=control-group
KillSignal=SIGTERM
TimeoutStopSec=60
NoNewPrivileges=yes
StandardOutput=append:$ML/logs/supervisor.log
StandardError=append:$ML/logs/supervisor.log

[Install]
WantedBy=default.target
EOF
elif [ "$SUPERVISOR" = launchd ]; then
  mkdir -p "$(dirname "$UNIT_FILE")"
  cat > "$UNIT_FILE" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>ai.mesh.learner</string>
  <key>ProgramArguments</key>
  <array><string>/bin/sh</string><string>$CTL</string><string>run</string></array>
  <key>WorkingDirectory</key><string>$ML</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>20</integer>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$ML/logs/supervisor.log</string>
  <key>StandardErrorPath</key><string>$ML/logs/supervisor.log</string>
</dict>
</plist>
EOF
fi
case "$SUPERVISOR" in
  none) ok "install" "(no user service manager on this machine: \`systemctl --user\` does not answer. The learner runs until this machine restarts; after a restart run: sh $CTL start. To keep it in front of you instead: sh $CTL run)";;
  *) ok "install" "($SUPERVISOR: $UNIT_FILE)";;
esac
[ "$NO_START" = 1 ] && { echo "$TAG installed, not started (--no-start). Start it with: sh $CTL start"; exit 0; }

# ---- 7. start, check that nothing listens, wait for the first step -----------------------------------------------------
sh "$CTL" start || fail "start" "the supervisor did not start the learner" "run: sh $CTL logs"
N=0; while [ ! -f "$ML/run/runner.pid" ] && [ $N -lt 30 ]; do sleep 1; N=$((N+1)); done
"$PY" "$TOOL" listeners --home "$ML" --settle-s "$SETTLE_S" --stop-on-listener || { sh "$CTL" stop >/dev/null 2>&1; exit 3; }
[ "$SUPERVISOR" = systemd ] && ! loginctl show-user "$(id -un)" -p Linger 2>/dev/null | grep -q yes \
  && echo "$TAG note: to keep the learner running while you are logged out: loginctl enable-linger $(id -un)"
echo "$TAG commands: sh $CTL status | stop | start | logs | uninstall"
[ "$NO_WAIT" = 1 ] && exit 0
"$PY" "$TOOL" wait --home "$ML" --timeout-s $((WAIT_MIN * 60))
