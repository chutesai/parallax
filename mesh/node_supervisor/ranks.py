"""Per-rank process contract and exact-pid shutdown.

torchrun is not used. Each rank is its own process: CUDA_VISIBLE_DEVICES
selects the device, LOCAL_RANK is 0 because that process sees one device,
and TRITON_CACHE_DIR is per rank. [DECISION] SIGKILL grace default is 5 s.
Each rank's process group is recorded at launch. Shutdown signals every
surviving member of that group by exact pid, including after the leader has
exited. Name-based kills are not used.
"""

from __future__ import annotations

import hashlib
import os
import signal
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from mesh.node_supervisor.handoff import HANDOFF_FD_ENV
from mesh.node_supervisor.rank_bridge import SOCKET_ENV, BOOTSTRAP_ENV
from mesh.node_supervisor.seams import SidecarLaunch, secret_byte_forms, token_in_args, token_texts
from mesh.node_supervisor.status_codes import ConfigError

RANK_STAGGER_S = 5.0
SIGKILL_GRACE_S = 5.0

_CONTRACT_KEYS = (
    "PYTHONUNBUFFERED",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MESH_PHYSICAL_LOCAL_RANK",
    "MESH_PHYSICAL_GPU_COUNT",
    "MESH_JIT_CACHE_TAG",
    "TRITON_CACHE_DIR",
    "CUDA_VISIBLE_DEVICES",
    "PARALLAX_BACKEND",
    "PARALLAX_PROGRESS_FILE",
    "PARALLAX_COLLECTIVE_FILE",
    HANDOFF_FD_ENV,
    SOCKET_ENV,
    BOOTSTRAP_ENV,
)

# [DECISION] The relay bulk endpoint is carried only in MAC'd handoff frames.
# These variables are dropped from the inherited environment and from boot
# rank_env so a file path or a boot-time string cannot be a second authority.
_DROPPED_ENV = frozenset(
    {
        "PARALLAX_JOIN_TOKEN",
        "PARALLAX_JOIN_TOKEN_FILE",
        HANDOFF_FD_ENV,
        SOCKET_ENV,
        BOOTSTRAP_ENV,
        "PARALLAX_DYN_RELAY_ENDPOINT",
        "PARALLAX_DYN_RELAY_ENDPOINT_FILE",
    }
)

# [DECISION] One image-root location. pxp2p --root-pub is the hex of this
# file, and the boot reads the same directory from PARALLAX_TRUST_DIR.
# X2's volume/root.pub fallback is not a second root.
IMAGE_TRUST_DIR = Path("/opt/parallax/trust")
IMAGE_ROOT_PUB_NAME = "root.pub"
ENV_TRUST_DIR = "PARALLAX_TRUST_DIR"


def _safe_tag(tag: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tag)[:64]
    return cleaned or "parallax"


def private_rank_cache(root: Path, tag: str, rank: int, generation: int) -> Path:
    """Create a private generation cache under the supervisor's FIN_TMP root."""
    parent = root / f'generation{generation}'
    parent.mkdir(mode=0o700, exist_ok=True)
    os.chmod(parent, 0o700, follow_symlinks=False)
    path = parent / f'{_safe_tag(tag)}_triton_localrank{rank}'
    path.mkdir(mode=0o700)
    os.chmod(path, 0o700, follow_symlinks=False)
    return path


def persistent_rank_cache(root: Path, tag: str, rank: int) -> Path:
    """A compile cache that outlives the process, in a directory the learner chose for itself.

    The private per-generation cache above is discarded at exit, so every start compiles the
    device kernels again (about 95 s of the first training step at launch shape).  The cache
    holds only what this learner compiled from its own installed package and is read only by it.
    """
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f'{_safe_tag(tag)}_triton_localrank{rank}'
    path.mkdir(mode=0o700, exist_ok=True)
    os.chmod(path, 0o700, follow_symlinks=False)
    return path


def trust_dir() -> Path:
    """Directory of the image root. Unset ``PARALLAX_TRUST_DIR`` is the image path."""
    raw = os.environ.get(ENV_TRUST_DIR)
    if raw is None or raw == "":
        return IMAGE_TRUST_DIR
    return Path(raw)


def image_root_pub_path() -> Path:
    """``$PARALLAX_TRUST_DIR/root.pub``. The sidecar and the boot share this file."""
    return trust_dir() / IMAGE_ROOT_PUB_NAME


def load_image_root_pub() -> bytes:
    """32 raw Ed25519 image-root bytes. A symlink or any other length is CONFIG.

    If ``PARALLAX_TRUST_ROOT_SHA256`` is set, enforces exact SHA-256 pin match.
    If the trust directory also contains a version 3 (or invalid) ``cluster-genesis.cbor``
    (e.g. a run directory or untrusted join bundle), refuses to start without
    ``PARALLAX_TRUST_ROOT_SHA256`` so the run directory cannot replace ``root.pub``.
    """
    tdir = trust_dir()
    path = tdir / IMAGE_ROOT_PUB_NAME
    pin = os.environ.get("PARALLAX_TRUST_ROOT_SHA256", "").strip().lower()
    try:
        from mesh.control import production_policy as _PP
        cg_ver = _PP.peek_cluster_genesis_version(tdir)
    except Exception:
        cg_ver = None
    if not pin and cg_ver is not None and (cg_ver >= 3 or cg_ver < 0):
        raise ConfigError(
            f"REFUSED_MISSING_PINNED_ROOT_KEY: trust directory {tdir} contains a version 3 (or invalid) "
            "cluster-genesis.cbor; learner requires pinned PARALLAX_TRUST_ROOT_SHA256 from the join bundle"
        )
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ConfigError(
            f"image root public key is missing or is not a regular file: {path}"
        ) from exc
    try:
        info = os.fstat(fd)
        blob = os.read(fd, 33)
    finally:
        os.close(fd)
    if not stat.S_ISREG(info.st_mode):
        raise ConfigError(f"image root public key is missing or is not a regular file: {path}")
    if len(blob) != 32:
        raise ConfigError(f"image root public key must be 32 raw bytes: {path}")
    if pin:
        if len(pin) != 64 or hashlib.sha256(blob).hexdigest() != pin:
            raise ConfigError(
                f"REFUSED_UNTRUSTED_ROOT_KEY_PIN: {path} does not match pinned PARALLAX_TRUST_ROOT_SHA256"
            )
    return blob


def rank_environment(
    base: Mapping[str, str],
    *,
    rank: int,
    rank_count: int,
    volume: Path,
    cpu: bool,
    gpu_ids: tuple[int, ...],
    jit_cache_tag: str,
    extra: Mapping[str, str],
    token: bytes,
    secret_blobs: tuple[bytes, ...] = (),
    backend: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, str]:
    """Env for one rank. Contract keys win over ``extra``. The token is removed.

    ``token`` is the Signed JoinToken envelope. ``token_texts`` forms are
    stripped: standard base64, utf-8 when the bytes are text, and ``repr``
    of the raw envelope. ``secret_blobs`` is the handoff key. Its forms are
    stripped the same way, plus lowercase hex. A handoff frame is not a
    secret and is not included.

    [DECISION] An env name is the same surface as an env value. A form in
    an inherited name or in an ``extra`` name drops that entry. Contract
    keys are written afterwards from the launch arguments.

    ``PARALLAX_DYN_HANDOFF_FD`` is reserved. The launch sets it to the
    inherited read-end number after this returns. A value copied from the
    parent environment or from ``extra`` is dropped.

    ``PARALLAX_DYN_RELAY_ENDPOINT`` and ``PARALLAX_DYN_RELAY_ENDPOINT_FILE``
    are dropped. There is no relay endpoint file. The current endpoint
    travels in a MAC'd handoff frame.
    """
    env = dict(base)
    for key in _DROPPED_ENV:
        env.pop(key, None)
    forms = list(token_texts(token))
    for blob in secret_blobs:
        for form in secret_byte_forms(blob):
            if form not in forms:
                forms.append(form)

    def contains(text: str) -> bool:
        return any(form in text for form in forms)

    if forms:
        for key, value in list(env.items()):
            if contains(key) or contains(value):
                env.pop(key, None)
    native_slot = not cpu and rank_count == 1 and backend in ("cuda", "mlx-metal")
    if native_slot:
        # Training replay and owner-fold verification share one durable slot.
        # Use the supervisor's stable scratch root across rank cwd/generation changes.
        scratch = str(Path(env.get("FIN_TMP") or volume / ".scratch").resolve())
        if forms and contains(scratch):
            raise ConfigError("native rank scratch contains a protected value")
    for key, value in extra.items():
        if key in _CONTRACT_KEYS or key in _DROPPED_ENV or (native_slot and key == "FIN_TMP"):
            continue
        if forms and (contains(key) or contains(value)):
            continue
        env[key] = value
    tag = _safe_tag(jit_cache_tag)
    # Honor campaign/package private scratch. Directory creation belongs to
    # the launched backend; building an env must have no filesystem effects.
    cache = cache_dir or (Path(env.get("FIN_TMP") or env.get("TMPDIR") or volume / "cache")
                          / f"{tag}_triton_localrank{rank}")
    if native_slot:
        env["FIN_TMP"] = scratch
    selected = backend or ("cpu" if cpu else "cuda")
    if selected not in {"cpu", "cuda", "mlx-metal"} or cpu != (selected == "cpu"):
        raise ConfigError("backend and execution mode disagree")
    if not 0 <= rank < rank_count:
        raise ConfigError("rank must be inside rank count")
    if selected == "mlx-metal" and (rank_count != 1 or gpu_ids):
        raise ConfigError("MLX/Metal requires one rank without CUDA device ids")
    if selected == "mlx-metal":
        # The packaged MLX constructor checks this before its first device import.
        env["MLX_ENABLE_TF32"] = "0"
    if selected != "cuda":
        visible = ""
    else:
        if len(gpu_ids) != rank_count:
            raise ConfigError("gpu id list length must equal rank count")
        visible = str(gpu_ids[rank])
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            # The launcher loads the verified installed package, then starts
            # ranks in their private volume. Carry that same package closure
            # across exec; neither cwd nor an inherited path identifies it.
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONNOUSERSITE": "1",
            "RANK": str(rank),
            "WORLD_SIZE": str(rank_count),
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
            "MESH_PHYSICAL_LOCAL_RANK": str(rank),
            "MESH_PHYSICAL_GPU_COUNT": str(rank_count),
            "MESH_JIT_CACHE_TAG": tag,
            "TRITON_CACHE_DIR": str(cache),
            "CUDA_VISIBLE_DEVICES": visible,
            "PARALLAX_BACKEND": selected,
            "PARALLAX_PROGRESS_FILE": str(volume / "ranks" / f"rank{rank}.progress"),
            "PARALLAX_COLLECTIVE_FILE": str(volume / "ranks" / "collective"),
        }
    )
    # Contract fields are derived after the inherited/extra env scrub. Their
    # paths and tags must not reintroduce a token from another input surface.
    if any(token_in_args(token, (key, value)) for key, value in env.items()):
        raise ConfigError("rank env contains the join token")
    return env


def validate_native_rank(environ: Mapping[str, str], *, backend: str) -> None:
    """Installed native entrypoints consume exactly the supervisor rank ABI.

    These are launch assertions; authenticated Describe/Join and live class
    policy remain authoritative. No device is imported or probed here.
    """
    if backend not in {'cuda', 'mlx-metal'} or environ.get('PARALLAX_BACKEND') != backend:
        raise ConfigError('native backend differs from installed rank launch')
    if any(environ.get(key) != value for key, value in (
            ('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0'), ('LOCAL_WORLD_SIZE', '1'))):
        raise ConfigError('native participant requires exactly one accelerator rank')
    if backend == 'mlx-metal' and environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise ConfigError('MLX rank must not expose a CUDA device')
    if backend == 'cuda':
        visible = environ.get('CUDA_VISIBLE_DEVICES', '')
        if not visible.isdecimal() or ',' in visible:
            raise ConfigError('Spark rank requires exactly one visible CUDA device')


def bind_sidecar_capacity(volume: Path, capacity_class: str) -> None:
    """Persist the requested native class; accepted run/Join remain authority.

    Native discovery needs this local selection before first contact. This
    marker is neither hardware measurement nor ownership qualification. Never
    replace an existing identity's selection or follow a marker symlink.
    """
    if capacity_class not in {"spark-gb10-128", "m5max-128"}:
        raise ConfigError("unknown requested native capacity class")
    from mesh.identity.keys import _atomic_write, _locked
    raw = capacity_class.encode("ascii")
    with _locked(volume):
        path = volume / "capacity-class"
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            _atomic_write(path, raw)
            return
        except OSError as exc:
            raise ConfigError("native capacity-class marker is unavailable") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 64 or os.read(fd, 65) != raw:
                raise ConfigError("native capacity-class marker differs from requested class")
        finally:
            os.close(fd)


def participant_sidecar_command(
    *,
    binary: Path,
    volume: Path,
    bootstrap: str,
    ctl_port: int,
    token: bytes,
    recontact_relays: bool = False,
) -> SidecarLaunch:
    """X2 canonical participant argv. Control API is ``127.0.0.1``.

    ``recontact_relays`` (a run that seals ``legacy_trunk_home.outage.relay_loss_wait_s``) adds
    ``--recontact-relays``: a running sidecar whose held head has no valid relay peer record left
    asks its contact targets again. Absent by default: the argv is then the base one.

    ``--root-pub`` is the hex of ``$PARALLAX_TRUST_DIR/root.pub`` (default
    ``/opt/parallax/trust/root.pub``). The boot reads that same directory.
    A participant has no p2p listen flag (AT-17). ``MESH_NODE_ROLE=trainer``
    and ``MESH_PX_LISTEN=0`` stay in the child env. The join token is not
    placed on argv or in the child env.

    [DECISION] ``--ready-file`` is optional in X2 and is not passed. This
    supervisor does not wait on that JSON. First contact always passes
    ``--bootstrap`` and ``--root-pub``.
    """
    if not isinstance(ctl_port, int) or isinstance(ctl_port, bool) or not 1 <= ctl_port <= 65535:
        raise ConfigError("sidecar api port is out of range")
    root_hex = load_image_root_pub().hex()
    argv = (
        str(binary),
        "--parallax-role",
        "participant",
        "--supervised-identity",
        "--volume",
        str(volume),
        "--api",
        f"127.0.0.1:{ctl_port}",
        "--bootstrap",
        bootstrap,
        "--root-pub",
        root_hex,
    ) + (("--recontact-relays",) if recontact_relays else ())
    env = {
        "MESH_NODE_ROLE": "trainer",
        "MESH_PX_LISTEN": "0",
        "MESH_PX_ENABLE_QUIC": "0",
        "PX_ROOT": str(volume),
        "PARALLAX_VOLUME": str(volume),
        "PATH": os.environ.get("PATH", ""),
        # The native validator must load the SAME installed mesh closure and
        # interpreter as this supervisor. A PATH-selected python3 can be a
        # different interpreter without mesh or its cryptography dependencies.
        "PARALLAX_SCHEMA_PYTHON": sys.executable,
        "PARALLAX_SCHEMA_PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "PYTHONNOUSERSITE": "1",
    }
    for key in ("PYTHONHOME", "TMPDIR", "TMP", "TEMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    if os.environ.get('PARALLAX_SCHEMA_TIMING') == '1':
        env['PARALLAX_SCHEMA_TIMING'] = '1'
    if token_in_args(token, argv) or any(token_in_args(token, (value,)) for value in env.values()):
        raise ConfigError("refusing to place the join token on the sidecar command")
    if "0.0.0.0" in argv or "0.0.0.0" in env.values():
        raise ConfigError("sidecar command requested a wildcard listen")
    return SidecarLaunch(argv=argv, env=env, ctl_host="127.0.0.1", ctl_port=ctl_port)


def _exited(pid: int) -> bool:
    """True when the pid is a zombie still waiting to be reaped.

    ``os.kill(pid, 0)`` succeeds on a zombie. That must not look like a live rank.
    Reading the process state does not reap it, so the parent can still wait.
    """
    try:
        out = subprocess.check_output(
            [shutil.which("ps") or "/bin/ps", "-o", "state=", "-p", str(pid)],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
            close_fds=False,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        # A failed probe is not proof the pid is a zombie. Callers keep going.
        return False
    return out.strip().startswith("Z")


def _alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return not _exited(pid)


@dataclass(frozen=True)
class RecordedGroup:
    """One process group the supervisor started.

    ``leader_started`` is the ``ps`` lstart token captured at launch.
    [DECISION] That token is one-second resolution. A leader pid reused in
    that same second can collide; a pid whose pgid is no longer this group
    is never signaled.
    """

    leader_pid: int
    pgid: int
    leader_started: str


class StopIncomplete(RuntimeError):
    """A recorded pid or one of its group members was not stopped.

    The supervisor logs this and keeps the exit status it already chose.
    """


def _safe_log(log: Callable[[str], None], line: str) -> None:
    """Shutdown logging must not skip a signal. Disk-full is ignored here."""
    try:
        log(line)
    except Exception:
        return


def _ps_table() -> dict[int, tuple[int, str]]:
    # Absolute executable and close_fds=False retain CPython's posix_spawn
    # path. Forking after the supervisor starts gRPC can deadlock inside its
    # at-fork hook BEFORE communicate's timeout starts. Python's descriptors
    # remain close-on-exec; PID/group/birth parsing and signal fences below
    # are unchanged. The zombie probe above needs the same spawn discipline.
    out = subprocess.check_output(
        [shutil.which("ps") or "/bin/ps", "-ax", "-o", "pid=,pgid=,lstart="],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=2,
        close_fds=False,
    )
    table: dict[int, tuple[int, str]] = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            pgid = int(parts[1])
        except ValueError:
            continue
        table[pid] = (pgid, parts[2].strip())
    return table


def _started(pid: int) -> str:
    try:
        table = _ps_table()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProcessLookupError(pid) from exc
    row = table.get(pid)
    if row is None:
        raise ProcessLookupError(pid)
    return row[1]


def record_group(pid: int) -> RecordedGroup:
    """Capture the process group of a process this supervisor just started."""
    if pid <= 1 or pid == os.getpid():
        raise RuntimeError(f"refusing to record pid {pid}")
    pgid = os.getpgid(pid)
    if pgid <= 1:
        raise RuntimeError(f"refusing to record process group {pgid}")
    return RecordedGroup(leader_pid=pid, pgid=pgid, leader_started=_started(pid))


def _pgid_now(pid: int, pgid: int) -> bool:
    try:
        return os.getpgid(pid) == pgid
    except ProcessLookupError:
        return False


def _leader_same(group: RecordedGroup) -> bool:
    if not _pgid_now(group.leader_pid, group.pgid):
        return False
    if not group.leader_started:
        return True
    try:
        return _started(group.leader_pid) == group.leader_started
    except ProcessLookupError:
        return False


def _members(group: RecordedGroup, table: dict[int, tuple[int, str]]) -> list[int]:
    found: list[int] = []
    for pid, (pgid, started) in table.items():
        if pgid != group.pgid or pid <= 1 or pid == os.getpid():
            continue
        if pid == group.leader_pid and group.leader_started and started != group.leader_started:
            continue
        if not _pgid_now(pid, group.pgid):
            continue
        found.append(pid)
    if group.leader_pid not in found and _leader_same(group):
        found.append(group.leader_pid)
    return found


def _signal_one(pid: int, sig: int, log: Callable[[str], None]) -> str:
    """Signal one verified pid. Returns signaled, gone, refused, or failed."""
    if pid <= 1 or pid == os.getpid():
        _safe_log(log, f"signal pid={pid} refused sig={int(sig)}")
        return "refused"
    _safe_log(log, f"signal pid={pid} sig={int(sig)}")
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return "gone"
    except PermissionError:
        _safe_log(log, f"signal pid={pid} refused sig={int(sig)}")
        return "refused"
    except OSError as exc:
        _safe_log(log, f"signal pid={pid} failed sig={int(sig)} err={exc}")
        return "failed"
    return "gone" if not _alive(pid) else "signaled"


def _signal_verified(pid: int, sig: int, pgid: int, log: Callable[[str], None]) -> str:
    if not _pgid_now(pid, pgid):
        return "gone"
    try:
        return _signal_one(pid, sig, log)
    except Exception as exc:
        _safe_log(log, f"signal pid={pid} failed sig={int(sig)} err={exc}")
        return "failed"


def stop_pids(
    pids: list[int],
    grace_s: float,
    log: Callable[[str], None],
    *,
    groups: list[RecordedGroup] | None = None,
) -> None:
    """SIGTERM every owned group member, then SIGKILL whoever is still alive.

    Members are rediscovered from the recorded pgid, so a leader that has
    already exited does not hide its children. Pids seen on an earlier pass
    are retried if ``ps`` later fails. Each signal is sent to a pid whose
    pgid was checked immediately before. A log error, a probe error, or a
    failure on one pid does not skip the others. SIGKILL repeats until the
    groups are empty or 0.25s has passed. ``StopIncomplete`` is raised once,
    after every attempt, when any pid was refused, failed, or still alive.
    """
    owned: list[RecordedGroup] = list(groups or [])
    known = {group.leader_pid for group in owned}
    for pid in dict.fromkeys(pids):
        if pid <= 1 or pid in known:
            continue
        try:
            owned.append(record_group(pid))
        except (OSError, ProcessLookupError, RuntimeError):
            owned.append(RecordedGroup(leader_pid=pid, pgid=pid, leader_started=""))
        known.add(pid)
    problems: list[int] = []
    ps_failed = False
    remembered: dict[int, int] = {}

    def alive(pid: int) -> bool:
        try:
            return _alive(pid)
        except Exception:
            return True

    def discover() -> list[tuple[int, int]]:
        nonlocal ps_failed
        try:
            table: dict[int, tuple[int, str]] | None = _ps_table()
        except (OSError, subprocess.SubprocessError):
            # [DECISION] Without ps, new children cannot be enumerated. Signal
            # recorded leaders and every pid already seen whose pgid is unchanged,
            # then StopIncomplete.
            ps_failed = True
            table = None
        pairs: list[tuple[int, int]] = []
        seen: set[int] = set()

        def add(pid: int, pgid: int) -> None:
            if pid in seen or pid <= 1 or pid == os.getpid():
                return
            if not _pgid_now(pid, pgid):
                return
            seen.add(pid)
            pairs.append((pid, pgid))
            remembered[pid] = pgid

        if table is None:
            for group in owned:
                add(group.leader_pid, group.pgid)
            for pid, pgid in list(remembered.items()):
                add(pid, pgid)
        else:
            for group in owned:
                for pid in _members(group, table):
                    add(pid, group.pgid)
        return pairs

    def attempt(sig: int, pairs: list[tuple[int, int]]) -> None:
        for pid, pgid in pairs:
            try:
                status = _signal_verified(pid, sig, pgid, log)
            except Exception as exc:
                _safe_log(log, f"signal pid={pid} failed sig={int(sig)} err={exc}")
                status = "failed"
            if status in {"refused", "failed"}:
                problems.append(pid)

    first = discover()
    attempt(signal.SIGTERM, first)
    watched = [pid for pid, _pgid in first]
    if watched:
        deadline = time.monotonic() + max(0.0, grace_s)
        while time.monotonic() < deadline:
            try:
                quiet = all(not alive(pid) for pid in watched)
            except Exception:
                quiet = False
            if quiet:
                break
            time.sleep(0.02)
    # [DECISION] SIGKILL repeats until the groups look empty or 0.25s has passed.
    # The last enumeration is signaled too. Liveness for StopIncomplete is
    # rechecked only on those pids, so a report scan cannot leave a process
    # it just observed without a signal. A fork after that signal is outside
    # the bound.
    kill_until = time.monotonic() + 0.25
    while True:
        live = [(pid, pgid) for pid, pgid in discover() if alive(pid)]
        if not live:
            break
        attempt(signal.SIGKILL, live)
        if time.monotonic() >= kill_until:
            break
        time.sleep(0.02)
    late = [(pid, pgid) for pid, pgid in discover() if alive(pid)]
    if late:
        attempt(signal.SIGKILL, late)
    still = [pid for pid, _pgid in late if alive(pid)]
    pending = list(dict.fromkeys([*still, *problems]))
    if ps_failed:
        pending.append(0)
    if pending:
        rendered = ",".join(str(pid) for pid in pending if pid > 0)
        extra = " ps-failed" if ps_failed else ""
        raise StopIncomplete(f"stop incomplete pids={rendered}{extra}")
