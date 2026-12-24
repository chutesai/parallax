#!/usr/bin/env python3
"""The volunteer kit's helper (standard library only; it runs before the learner's own environment exists).

``clock``      compare this machine's clock with the ``Date`` header of a server; refuse above the limit
``reach``      outbound TCP reachability of the parameters address, the admission address and the relays
``run``        what the user's supervisor runs: the tree's join client in the foreground, in its own process
               group, ended cleanly on SIGTERM; a failure is written as ONE plain sentence, never a traceback
``listeners``  the listening TCP sockets of the learner's process tree that are not loopback (there must be none)
``wait``       wait until the learner is admitted and has logged a training step, or say why it has not
``status``     one screen: joined, steps, age of the last step, last trunk install, relay, last error in words
``explain``    the plain sentence and the action for a failure text

It never opens a listening socket and reads no ``MESH_*`` variable.
"""
from __future__ import annotations

import argparse
import email.utils
import json
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

TAG = "[mesh-learner]"
RESTART_EXIT = 75          # "try again": the supervisor starts the learner again after its backoff
STOP_MARK = "STOPPED_BY_USER"

# failure text of the join client, the supervisor or the training process -> (sentence, what to do).
# First match wins; the table is printed in VOLUNTEER.md and a test holds the two equal.
FAILURES: tuple[tuple[str, str, str, str], ...] = (
    ("REFUSED_CAPACITY", "capacity",
     "The run has no free place for this machine right now (its class is full, or the stage's data is used up).",
     "Nothing is wrong with your machine. Leave it running: it asks again by itself."),
    ("REFUSED_ADMISSION", "admission",
     "The validators did not admit this machine.",
     "Run `mesh-learner logs` and send the line that starts with REFUSED_ADMISSION to the operator; do not reinstall."),
    ("REFUSED_POLICY", "policy",
     "This installation asked for something the run forbids.",
     "Reinstall with the exact command the operator published; do not add options to it."),
    ("REFUSED_BUNDLE", "package",
     "The downloaded package does not match its list of files.",
     "Download again with the operator's command; if it repeats, tell the operator the package is damaged."),
    ("HEAD_STALE", "control plane pause",
     "The operator's relays are restarting; the control plane refuses calls for a short while.",
     "Wait. The learner goes on by itself, usually within two minutes."),
    ("RANK_FAILED", "work request failed",
     "The learner could not get its next piece of work from the relays and stopped (code 37).",
     "Nothing to do: it is started again by itself. If it repeats for an hour, send `mesh-learner logs` to the operator."),
    ("exit code 37", "work request failed",
     "The learner could not get its next piece of work from the relays and stopped (code 37).",
     "Nothing to do: it is started again by itself. If it repeats for an hour, send `mesh-learner logs` to the operator."),
    ("exit code 89", "join timed out",
     "The first download of the model did not finish in time (code 89).",
     "Check the network connection; the download continues where it stopped when the learner starts again."),
    ("low_disk_space", "disk",
     "The disk is nearly full: the learner has stopped saving its state.",
     "Free space until at least 80 GiB are free under ~/.mesh-learner, then run `mesh-learner start`."),
    ("No space left on device", "disk",
     "The disk is full.",
     "Free space until at least 80 GiB are free under ~/.mesh-learner, then run `mesh-learner start`."),
    ("clock", "clock",
     "This machine's clock differs too much from the run's.",
     "Turn on automatic time (Linux: `timedatectl set-ntp true`; macOS: System Settings, General, Date & Time)."),
    ("CERTIFICATE_VERIFY_FAILED", "wrong run",
     "The server did not prove that it belongs to the run named in your command.",
     "Use the newest command the operator published; an old command points at an old run."),
    ("pin mismatch", "wrong run",
     "The server did not prove that it belongs to the run named in your command.",
     "Use the newest command the operator published; an old command points at an old run."),
    ("Connection refused", "relays unreachable",
     "The operator's servers do not answer from this network.",
     "Check that this machine reaches the internet (outbound TCP only is needed); then wait: it retries by itself."),
    ("timed out", "relays unreachable",
     "The operator's servers do not answer from this network.",
     "Check that this machine reaches the internet (outbound TCP only is needed); then wait: it retries by itself."),
    ("Name or service not known", "relays unreachable",
     "The operator's servers do not answer from this network.",
     "Check that this machine reaches the internet (outbound TCP only is needed); then wait: it retries by itself."),
)
UNKNOWN = ("unknown", "The learner stopped for a reason this kit does not know.",
           "Run `mesh-learner logs` and send the last lines to the operator.")


def explain(text: str) -> tuple[str, str, str]:
    for token, name, sentence, action in FAILURES:
        if token in text:
            return name, sentence, action
    return UNKNOWN


def say(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def fail(step: str, reason: str, action: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    say(f"{step}: FAILED {reason} -- {action}")
    raise SystemExit(code)


def _hostport(url: str) -> tuple[str, int]:
    u = urllib.parse.urlsplit(url if "://" in url else "tcp://" + url)
    return u.hostname or "", int(u.port or (443 if u.scheme == "https" else 80))


def _tcp(host: str, port: int, timeout: float = 5.0) -> str:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return ""
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------------------------------------------- clock
def server_date(url: str, timeout: float = 8.0) -> float:
    """Seconds since the epoch from the server's ``Date`` header. The header is read for a comparison only:
    the connection is not trusted for anything (the run's own certificate authority is pinned later, by the
    join client)."""
    ctx = None
    if url.startswith("https://"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            date = r.headers.get("Date")
    except urllib.error.HTTPError as exc:   # any answer carries the header
        date = exc.headers.get("Date")
    if not date:
        raise RuntimeError("the server sent no Date header")
    return email.utils.parsedate_to_datetime(date).timestamp()


def cmd_clock(a) -> int:
    try:
        before = time.time()
        remote = server_date(a.url)
        local = (before + time.time()) / 2.0
    except Exception as exc:  # noqa: BLE001
        fail("clock", f"could not read the time of {a.url} ({type(exc).__name__}: {exc})",
             "check that this machine reaches the internet, then run the command again")
    # the header has whole seconds: half a second of the difference is the header's own
    off = abs(local - remote)
    if off > float(a.max_offset_s) + 1.0:
        fail("clock", f"this machine's clock is {off:.0f} s away from the run's (limit {float(a.max_offset_s):.0f} s)",
             "turn on automatic time (Linux: `sudo timedatectl set-ntp true`; macOS: System Settings, General, "
             "Date & Time, Set time and date automatically), then run the command again")
    say(f"clock: ok (within {off:.1f} s of the run's servers)")
    return 0


# ------------------------------------------------------------------------------------------------- reach
def cmd_reach(a) -> int:
    for name, url in (("parameters", a.params_url), ("admission", a.admission_url)):
        if not url:
            continue
        host, port = _hostport(url)
        err = _tcp(host, port)
        if err:
            fail("network", f"the {name} server {host}:{port} does not answer ({err})",
                 "check that this machine reaches the internet (outbound TCP only is needed) and that the command "
                 "is the newest the operator published")
    relays = [r for r in (a.relay or []) if r]
    if relays:
        ok = [r for r in relays if not _tcp(*_hostport(r))]
        need = len(relays) // 2 + 1
        if len(ok) < need:
            fail("network", f"only {len(ok)} of {len(relays)} relays answer (a majority, {need}, is needed)",
                 "check that this network allows outbound TCP to the relay ports; then run the command again")
        say(f"network: ok (parameters, admission and {len(ok)} of {len(relays)} relays answer; outbound only)")
    else:
        say("network: ok (parameters and admission answer; the relays are checked by the join itself)")
    return 0


# ------------------------------------------------------------------------------------------------- process tree
def _tree(top: int) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids: dict[int, list[int]] = {}
    for ln in out.splitlines():
        try:
            pid, ppid = (int(x) for x in ln.split())
        except ValueError:
            continue
        kids.setdefault(ppid, []).append(pid)
    allp, frontier = [top], [top]
    while frontier:
        frontier = [k for p in frontier for k in kids.get(p, [])]
        allp += frontier
    return allp


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _loopback(addr: str) -> bool:
    a = addr.strip("[]")
    return a.startswith("127.") or a in ("::1", "localhost")


def non_loopback_listeners(pids: list[int]) -> list[str]:
    """Listening TCP sockets of these processes that are bound to anything but loopback."""
    found: list[str] = []
    want = {int(p) for p in pids}
    if sys.platform == "darwin":
        out = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-a", "-p", ",".join(str(p) for p in sorted(want))],
                             capture_output=True, text=True).stdout
        for ln in out.splitlines()[1:]:
            f = ln.split()
            if len(f) < 9 or "(LISTEN)" not in ln:
                continue
            name = f[-2]
            addr = name.rsplit(":", 1)[0]
            if not _loopback(addr):
                found.append(f"pid {f[1]} listens on {name}")
    else:
        out = subprocess.run(["ss", "-H", "-ltnp"], capture_output=True, text=True).stdout
        for ln in out.splitlines():
            pids_here = {int(x) for x in re.findall(r"pid=(\d+)", ln)}
            if not (pids_here & want):
                continue
            f = ln.split()
            local = f[3] if len(f) > 3 else ""
            addr = local.rsplit(":", 1)[0]
            if not _loopback(addr):
                found.append(f"pid {sorted(pids_here & want)[0]} listens on {local}")
    return found


def _runner_pid(home: Path) -> int:
    try:
        return int((home / "run" / "runner.pid").read_text().strip())
    except (OSError, ValueError):
        return 0


def cmd_listeners(a) -> int:
    home = Path(a.home)
    pid = _runner_pid(home)
    if not pid or not _alive(pid):
        fail("inbound ports", "the learner is not running, so its sockets cannot be checked",
             "run `mesh-learner status`")
    deadline = time.time() + float(a.settle_s)
    bad: list[str] = []
    while True:
        bad = non_loopback_listeners(_tree(pid))
        if bad or time.time() >= deadline:
            break
        time.sleep(1.0)
    if bad:
        if a.stop_on_listener:
            stop(home)
        fail("inbound ports", "the learner opened a listening port: " + "; ".join(bad[:4]) + " (it has been stopped)",
             "this must never happen: send this line to the operator and do not start the learner again", code=3)
    say("inbound ports: none")
    return 0


# ------------------------------------------------------------------------------------------------- run / stop
def _conf(home: Path) -> dict:
    return json.loads((home / "install.json").read_text(encoding="utf-8"))


def join_argv(conf: dict) -> list[str]:
    """The tree's own join client, in the foreground: RUN_PRODUCTION_SHAPE.md section 7, with this
    installation's values. Run again with the same work directory it keeps its identity and admission."""
    argv = [conf["python"], "-u", conf["join_client"], "--name", conf["name"], "--work-dir", conf["work"]]
    for u in conf["params_urls"]:
        argv += ["--relay-url", u]
    argv += ["--trust-root-sha256", conf["trust_root_sha256"]]
    if conf.get("tls_ca_sha256"):
        argv += ["--tls-ca-sha256", conf["tls_ca_sha256"]]
    if conf.get("admission_url"):
        argv += ["--admission-url", conf["admission_url"]]
    if conf.get("capacity_class"):
        argv += ["--capacity-class", conf["capacity_class"]]
    if conf.get("backend"):
        argv += ["--backend", conf["backend"]]
    if conf.get("cpu"):
        argv += ["--cpu"]
    for u in conf.get("blob_mirror_urls") or []:      # untrusted mirrors of the model's blobs; the learner checks each blob
        argv += ["--blob-mirror-url", u]
    argv += ["--repo-root", conf["tree"], "--python-bin", conf["python"], "--pxp2p", conf["pxp2p"], "--run-foreground"]
    return argv


def cmd_run(a) -> int:
    home = Path(a.home)
    conf = _conf(home)
    run_dir, logs = home / "run", home / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    if (run_dir / STOP_MARK).exists():
        say("run: the learner was stopped by its user; `mesh-learner start` starts it again")
        return 0
    (run_dir / "runner.pid").write_text(f"{os.getpid()}\n")
    log_path = logs / "learner.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = conf["tree"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = log_path.stat().st_size if log_path.exists() else 0
    with open(log_path, "ab") as fh, open(os.devnull, "rb") as nul:
        fh.write(f"{TAG} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} starting the learner\n".encode())
        fh.flush()
        proc = subprocess.Popen(join_argv(conf), cwd=conf["tree"], env=env, stdin=nul, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
    stopping = {"on": False}

    def on_term(_s, _f):
        stopping["on"] = True
        _end_group(proc.pid)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    while proc.poll() is None:
        time.sleep(0.5)
    rc = proc.returncode
    _end_group(proc.pid)      # nothing of the learner outlives its runner (the sidecar is a grandchild)
    try:
        (run_dir / "runner.pid").unlink()
    except OSError:
        pass
    if stopping["on"] or (run_dir / STOP_MARK).exists():
        say("run: stopped cleanly")
        return 0
    with open(log_path, "rb") as fh:
        fh.seek(start)
        tail = fh.read().decode("utf-8", "replace")[-20000:]
    exit_file = Path(conf["work"]) / "volume" / "supervisor_exit.json"
    extra = exit_file.read_text(errors="replace")[:400] if exit_file.exists() else ""
    name, sentence, action = explain(tail + "\n" + extra + f"\nexit code {rc}")
    rec = {"t": time.time(), "exit_code": rc, "kind": name, "sentence": sentence, "action": action}
    (run_dir / "last_error.json").write_text(json.dumps(rec) + "\n")
    with open(log_path, "ab") as fh:
        fh.write(f"{TAG} the learner ended (code {rc}): {sentence} {action}\n".encode())
    say(f"run: the learner ended (code {rc}): {sentence} {action}")
    return RESTART_EXIT


def _end_group(pid: int, grace_s: float = 20.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        return
    dl = time.time() + grace_s
    while time.time() < dl:
        try:
            os.killpg(pid, 0)
        except OSError:
            return
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def stop(home: Path, grace_s: float = 40.0) -> bool:
    """Mark the learner stopped (so that no supervisor starts it again) and end its runner; True when it ended."""
    (home / "run").mkdir(parents=True, exist_ok=True)
    (home / "run" / STOP_MARK).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    pid = _runner_pid(home)
    if not pid or not _alive(pid):
        return True
    pids = _tree(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    dl = time.time() + grace_s
    while time.time() < dl and any(_alive(p) for p in pids):
        time.sleep(0.3)
    left = [p for p in pids if _alive(p)]
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    return not left


def cmd_stop(a) -> int:
    ok = stop(Path(a.home))
    say("stop: ok (the learner has ended and will not be started again until `mesh-learner start`)" if ok
        else "stop: the learner did not end on request and was ended by force")
    return 0


def cmd_unmark(a) -> int:
    try:
        (Path(a.home) / "run" / STOP_MARK).unlink()
    except OSError:
        pass
    return 0


# ------------------------------------------------------------------------------------------------- status / wait
def counts(work: Path) -> dict:
    """What the learner's own files say (the files prodshape_ctl.learner_counts reads)."""
    text = ""
    newest = 0.0
    for p in (work / "volume/logs/rank0.log", work / "volume/logs/supervisor.log"):
        try:
            text += p.read_text(errors="replace")
            if p.name == "rank0.log":
                newest = p.stat().st_mtime
        except OSError:
            pass
    steps = re.findall(r'NATIVE_TRAIN_STEP \{.*?"loss": ([0-9.eE+-]+)', text)
    n_steps = len(re.findall("NATIVE_TRAIN_STEP", text))
    installs, last_install = 0, None
    try:
        for ln in (work / "volume/trunk_install_journal.jsonl").read_text().splitlines():
            d = json.loads(ln)
            if d.get("kind") == "update":
                installs += 1
                last_install = d.get("fragment_id")
    except (OSError, ValueError):
        pass
    exit_file = work / "volume/supervisor_exit.json"
    ident, relay = "", ""
    try:
        s = json.loads((work / "learner_join_summary.json").read_text())
        ident = str((s.get("identity") or {}).get("participant_id") or "")
        relay = str(s.get("public_params_source") or "")
    except (OSError, ValueError):
        pass
    m = re.findall(r"relay[=: ]+([0-9a-zA-Z\.\-]+:\d+)", text)
    return {"steps": n_steps, "loss": steps[-1] if steps else None,
            "last_step_age_s": (time.time() - newest) if (n_steps and newest) else None,
            "trunk_installs": installs, "last_install_fragment": last_install,
            "admitted": (work / "admission.json").exists(), "identity": ident,
            "relay": m[-1] if m else relay,
            "supervisor_exit": exit_file.read_text(errors="replace")[:300] if exit_file.exists() else ""}


def _last_error(home: Path) -> dict | None:
    try:
        return json.loads((home / "run" / "last_error.json").read_text())
    except (OSError, ValueError):
        return None


def cmd_status(a) -> int:
    home = Path(a.home)
    conf = _conf(home)
    c = counts(Path(conf["work"]))
    pid = _runner_pid(home)
    running = bool(pid and _alive(pid))
    stopped = (home / "run" / STOP_MARK).exists()
    state = "running" if running else ("stopped by you" if stopped else "NOT running (its supervisor starts it again)")
    print(f"{TAG} state:          {state}")
    print(f"{TAG} admitted:       {'yes, as ' + c['identity'][:16] if c['admitted'] else 'not yet'}")
    print(f"{TAG} training steps: {c['steps']}" + (f" (last loss {c['loss']})" if c["loss"] else ""))
    age = c["last_step_age_s"]
    print(f"{TAG} last step:      " + ("none yet" if age is None else f"{age / 60.0:.1f} minutes ago"
                                       + ("  <-- no step for over 30 minutes" if age > 1800 else "")))
    print(f"{TAG} trunk installs: {c['trunk_installs']}")
    print(f"{TAG} relay:          {c['relay'] or 'unknown'}")
    print(f"{TAG} inbound ports:  " + ("none" if running and not non_loopback_listeners(_tree(pid)) else
                                       ("not running" if not running else "LISTENING: stop the learner and tell the operator")))
    err = _last_error(home)
    if err and not (running and c["steps"] and age is not None and err["t"] < time.time() - age):
        print(f"{TAG} last problem:   {err['sentence']} {err['action']}")
    else:
        print(f"{TAG} last problem:   none")
    return 0 if running or stopped else 1


def cmd_wait(a) -> int:
    home = Path(a.home)
    conf = _conf(home)
    work = Path(conf["work"])
    dl = time.time() + float(a.timeout_s)
    t0 = time.time()
    relays_said = False
    while time.time() < dl:
        c = counts(work)
        if not relays_said and (work / "learner_join_summary.json").exists():
            # the relays the join client was given (multiaddrs in its own summary): a majority must answer
            relays_said = True
            eps = sorted(set(re.findall(r"/ip4/([0-9.]+)/tcp/(\d+)", (work / "learner_join_summary.json").read_text(errors="replace"))))
            if eps:
                up = [e for e in eps if not _tcp(e[0], int(e[1]))]
                if len(up) < len(eps) // 2 + 1:
                    say(f"NOT WORKING: only {len(up)} of {len(eps)} relays answer from this network. "
                        "Check that outbound TCP to the relay ports is allowed; the learner keeps trying.")
                else:
                    say(f"relays: ok ({len(up)} of {len(eps)} answer; outbound only)")
        if c["steps"] >= 1:
            say(f"WORKING: admitted as {c['identity'][:16] or 'unknown'}, training step {c['steps']}, loss {c['loss']}")
            return 0
        err = _last_error(home)
        if err and err["t"] >= t0 and err["kind"] not in ("control plane pause", "capacity", "work request failed",
                                                          "relays unreachable", "join timed out"):
            say(f"NOT WORKING: {err['sentence']} {err['action']}")
            return 1
        if (home / "run" / STOP_MARK).exists():
            say("NOT WORKING: the learner was stopped")
            return 1
        time.sleep(float(a.poll_s))
    c = counts(work)
    err = _last_error(home)
    why = f"{err['sentence']} {err['action']}" if err and err["t"] >= t0 else (
        "admitted, the first download of the model is still running (about 55 to 69 GB): `mesh-learner status` shows progress"
        if c["admitted"] else "not admitted yet: `mesh-learner logs` shows what it waits for")
    say(f"NOT WORKING YET after {float(a.timeout_s) / 60.0:.0f} minutes: {why}")
    return 2


def cmd_explain(a) -> int:
    name, sentence, action = explain(a.text)
    print(f"{name}: {sentence} {action}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clock"); c.add_argument("--url", required=True); c.add_argument("--max-offset-s", type=float, default=5.0)
    r = sub.add_parser("reach"); r.add_argument("--params-url", default=""); r.add_argument("--admission-url", default="")
    r.add_argument("--relay", action="append", default=[])
    for name in ("run", "stop", "unmark", "status"):
        s = sub.add_parser(name); s.add_argument("--home", required=True)
    li = sub.add_parser("listeners"); li.add_argument("--home", required=True)
    li.add_argument("--settle-s", type=float, default=10.0); li.add_argument("--stop-on-listener", action="store_true")
    w = sub.add_parser("wait"); w.add_argument("--home", required=True); w.add_argument("--timeout-s", type=float, default=900.0)
    w.add_argument("--poll-s", type=float, default=5.0)
    e = sub.add_parser("explain"); e.add_argument("text")
    a = ap.parse_args(argv)
    return {"clock": cmd_clock, "reach": cmd_reach, "run": cmd_run, "stop": cmd_stop, "unmark": cmd_unmark,
            "status": cmd_status, "listeners": cmd_listeners, "wait": cmd_wait, "explain": cmd_explain}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
