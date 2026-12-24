"""PID-1 node supervisor: self-check, sidecar, boot, N ranks, watchdog, heartbeat.

Protocols (discovery, Join, signatures) are injected. This module launches
processes and stops them by the pids it recorded.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import secrets
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from mesh.runtime.fleet_cpu_departure import CpuDrainLifecycle

from mesh.node_supervisor.handoff import HANDOFF_FD_ENV, RankChannel
from mesh.node_supervisor.http_status import StatusServer
from mesh.node_supervisor.node_key import require_matching_identity
from mesh.node_supervisor.rank_log import RankLog
from mesh.node_supervisor.ranks import (
    ENV_TRUST_DIR,
    IMAGE_TRUST_DIR,
    RecordedGroup,
    trust_dir,
    participant_sidecar_command,
    private_rank_cache,
    rank_environment,
    record_group,
    stop_pids,
)
from mesh.node_supervisor.seams import (
    BootContext,
    BootResult,
    BackendLaunch,
    BackendSelector,
    TargetPolicy,
    validate_target_policy,
    HeartbeatReport,
    NodeIdentity,
    SelfCheckReport,
    SidecarHandle,
    SidecarLaunch,
    guard_seq_state,
    load_join_token,
    parse_bootstrap,
    select_bootstrap,
    parse_package_digest,
    redact_forms,
    redact_secret,
    resolve_timing,
    secret_byte_forms,
    token_in_args,
    token_texts,
)
from mesh.node_supervisor.self_check import (
    JUDGEABLE_TIMESYNC_ERRORS,
    ClockStatus,
    RELAY_CLOCK_SOURCE,
    RelayMajorityClockStatus,
    clock_for_image,
    clock_measured_off,
    clock_within_bound,
    disk_free_bytes,
    read_gpus,
    system_clock_status,
    native_hardware_report,
)
from mesh.node_supervisor import phase_says as _phase_says
from mesh.node_supervisor.status_codes import (
    ConfigError,
    FirstContactError,
    FirstContactStatus,
    SupervisorExit,
    SupervisorFailure,
)
from mesh.wire.ids import peer_id
from mesh.wire.status import DynError, DynStatus

STAGE1_RANK_COUNT = 8
# [DECISION] B4.5 first-contact deadline. The CLI cannot widen it.
BOOT_DEADLINE_S = 60.0
# Written by participant_build.sh --class and covered by the image digest.
BAKED_IMAGE_CLASS = Path("/opt/parallax/IMAGE_CLASS")

# A rejected heartbeat with one of these statuses cannot keep training.
_FATAL_HEARTBEAT = frozenset(
    {
        DynStatus.INCARNATION_STALE,
        DynStatus.WRONG_INCARNATION,
        DynStatus.PACKAGE_REVOKED,
        DynStatus.PACKAGE_DIGEST_UNKNOWN,
        DynStatus.PACKAGE_NOT_YET_VALID,
        DynStatus.REVOKED,
        DynStatus.SUPERSEDED,
        DynStatus.TOKEN_REJECTED,
        DynStatus.BAD_SIGNATURE,
    }
)


@dataclass
class SupervisorConfig:
    bootstrap: str
    volume: Path
    rank_count: int = STAGE1_RANK_COUNT
    stagger_s: float = 5.0
    sigkill_grace_s: float = 5.0
    status_port: int = 8787
    package_digest: str = ""
    image_class_file: Path = field(default_factory=lambda: BAKED_IMAGE_CLASS)
    requested_image_class: str | None = None
    boot_deadline_s: float = BOOT_DEADLINE_S
    cpu: bool = False
    probe_sim_gpu: bool = False
    rank_argv: tuple[str, ...] = ()
    token_file: Path | None = None
    capacity: dict[str, str] = field(default_factory=dict)
    min_free_bytes: int = 1 << 30
    pxp2p_bin: Path | None = None
    workdir: Path | None = None
    jit_cache_tag: str = "parallax"
    # The dataclass retains the v1 API default; the production CLI defaults
    # to one rank and refuses an unsealed policy before enumerating devices.
    policy_version: int = 1
    capacity_class: str | None = None
    backend: str | None = None
    bootstrap_fallbacks: tuple[str, ...] = ()
    # Local to this node, never sealed. How many times in all the sidecar is started in one boot
    # when it leaves at start with the retryable status: 1 (the default) is the behaviour of
    # every tree before, nothing is started again and the start ends at its boot deadline, but
    # the exit is said at once. Above 1 the wait doubles from the back-off, and after the last
    # start the supervisor exits SIDECAR_EXIT so that a service manager starts it again.
    sidecar_start_attempts: int = 1
    sidecar_start_backoff_s: float = 2.0
    # Opening the rank bridge validates the run once more and then requires that the head held
    # is still the one it started from. The relays sign a head every few seconds: on a busy host
    # the head moves first and the start ends HEAD_BELOW_FLOOR. Local to this node: how many times
    # in all that validation is made when it ends that way. 1 (the default) is the behaviour of
    # every tree before.
    rank_bridge_attempts: int = 1
    # After the boot is accepted every rank process must exist within this time (plus the
    # stagger between ranks). Otherwise the supervisor exits RANK_FAILED: it never waits
    # without end with no training process.
    rank_launch_deadline_s: float = 300.0


@dataclass(frozen=True, init=False)
class RankNumericalTimeout:
    """The original owner's numerical watchdog decision, never wire input.

    A generic RANK_FAILED exit cannot identify this branch. This observation
    is emitted only after its decision wins, before ordinary owned cleanup.
    It changes neither that decision nor any rank/heartbeat deadline.
    """
    proc: subprocess.Popen
    rank: int
    generation: int
    progress: int
    progress_mark_ns: int
    observed_ns: int
    timeout_ms: int

    def __init__(self, *args, **kwargs):
        raise DynError(DynStatus.REFUSED_AUTH, 'use the original numerical watchdog')


@dataclass
class Dependencies:
    boot: object
    open_identity: Callable[[Path], NodeIdentity]
    start_sidecar: Callable[[SidecarLaunch], SidecarHandle]
    read_clock: Callable[[], ClockStatus]
    select_backend: BackendSelector | None = None
    read_native_report: Callable[[], dict] | None = None
    open_rank_bridge: Callable[[BootContext, BootResult], object] | None = None
    # In-process owner observation only: never serialize/reconstruct a PID
    # handle or expose a new fault/authorization RPC to a participant.
    observe_rank: Callable[[subprocess.Popen, int, int], None] | None = None
    observe_rank_timeout: Callable[[RankNumericalTimeout], None] | None = None

    @staticmethod
    def production(*, local_clock_only: bool = False) -> "Dependencies":
        if type(local_clock_only) is not bool:
            raise ValueError("local_clock_only must be a boolean")
        return Dependencies(
            boot=_L1Boot(),
            open_identity=open_package_b_identity,
            start_sidecar=start_pxp2p,
            # CPU qualification stays local. An absent measured offset stays
            # absent here; the existing image/clock checks own its meaning.
            read_clock=(lambda: system_clock_status(allow_network_query=False))
                if local_clock_only else system_clock_status,
            select_backend=_participant_backend,
            open_rank_bridge=_open_rank_bridge,
        )


def _participant_backend(policy: TargetPolicy, result: BootResult) -> BackendLaunch:
    from mesh.participant.backends.base import select_backend

    return select_backend(policy, result)


def _open_rank_bridge(ctx: BootContext, result: BootResult):
    from mesh.node_supervisor.rank_bridge import open as open_bridge

    return open_bridge(ctx, result)


def _open_boot_impl(impl: object) -> object:
    """A class or a zero-arg factory becomes the boot object.

    [DECISION] A class is constructed. A function is called once and must
    return an object with ``boot``. Calling ``boot`` on the function was
    the previous bug. An object that is already constructed is used as-is.
    There is no substitute boot: a result without ``boot`` is CONFIG.
    """
    if isinstance(impl, type):
        opened = impl()
    elif callable(impl):
        opened = impl()
    else:
        opened = impl
    if not callable(getattr(opened, "boot", None)):
        raise ConfigError("trainer boot object has no boot method")
    return opened


class _L1Boot:
    """Trainer seam L1. PARALLAX_BOOT_FACTORY=module:attr overrides the import.

    Unset, the boot is ``mesh.participant.boot:DynParticipantBoot``. A missing
    module is CONFIG. The production image does not install another boot.
    """

    @staticmethod
    def _resolve() -> object:
        factory = os.environ.get("PARALLAX_BOOT_FACTORY", "")
        try:
            if factory:
                module_name, _, attr = factory.partition(":")
                if not module_name or not attr:
                    raise ConfigError("PARALLAX_BOOT_FACTORY must be module:attr")
                import importlib

                module = importlib.import_module(module_name)
                impl = getattr(module, attr)
            else:
                from mesh.participant.boot import DynParticipantBoot

                impl = DynParticipantBoot
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(
                "trainer seam L1 is not installed "
                "(mesh.participant.boot.DynParticipantBoot)"
            ) from exc
        return impl

    @property
    def supplies_relay_clock(self) -> bool:
        """What the boot this seam resolves declares (the start clock check asks the seam, not the boot).

        True only when the resolved implementation says it returns the fleet's signed time with its
        result. A seam that cannot be resolved declares nothing here: ``boot`` reports that failure.
        """
        try:
            return getattr(self._resolve(), "supplies_relay_clock", None) is True
        except Exception:  # noqa: BLE001 - not the place to fail a start; boot() raises the CONFIG error
            return False

    def boot(self, ctx: BootContext) -> BootResult:
        impl = self._resolve()
        # [DECISION] Only resolving the seam is "not installed". Constructing
        # the object and boot() keep a DynError or FirstContactError so a
        # Join refusal stays one DynStatus instead of CONFIG.
        opened = _open_boot_impl(impl)
        return opened.boot(ctx)


def open_package_b_identity(volume: Path) -> NodeIdentity:
    """Open package B's node identity.

    ``mesh.identity.keys.NodeIdentity.start(volume)``. The object carries
    ``node_pubkey``, ``peer_id`` (``mesh.wire.ids.peer_id``), ``launch_generation``,
    and a 16-byte ``launch_nonce``. ``SeqStateLost`` is B2.5.1 ``SEQ_STATE_LOST``.
    A private-key mode failure is CONFIG. A symlink (``O_NOFOLLOW``) is CONFIG.
    """
    from mesh.identity.keys import NodeIdentity as BIdentity
    from mesh.identity.keys import SeqStateLost

    try:
        identity = BIdentity.start(volume)
    except SeqStateLost:
        raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, "SEQ_STATE_LOST") from None
    except PermissionError:
        raise ConfigError("node identity directory or node.key is not private") from None
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.EMLINK}:
            raise ConfigError("node.key is missing or is not a regular file") from None
        raise
    return identity


def _check_opened_identity(volume: Path, identity: object) -> None:
    """Every opened identity must match the protobuf node.key (C-RC2-20).

    The file is a libp2p Ed25519 keypair, mode 0600, owned by this process,
    and not a symlink. ``node_pubkey`` and ``peer_id`` must be that key.
    """
    pubkey = getattr(identity, "node_pubkey", None)
    nonce = getattr(identity, "launch_nonce", None)
    if (
        not isinstance(pubkey, (bytes, bytearray))
        or len(pubkey) != 32
        or not isinstance(nonce, (bytes, bytearray))
        or len(nonce) != 16
    ):
        raise ConfigError("identity key or launch_nonce has the wrong length")
    try:
        generation = int(identity.launch_generation)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfigError("launch_generation must be >= 1") from exc
    if generation < 1:
        raise ConfigError("launch_generation must be >= 1")
    claimed = getattr(identity, "peer_id", None)
    if not isinstance(claimed, (bytes, bytearray)) or bytes(claimed) != peer_id(bytes(pubkey)):
        raise ConfigError("identity PeerId does not match node key")
    require_matching_identity(volume, identity)


def start_pxp2p(launch: SidecarLaunch) -> SidecarHandle:
    binary = Path(launch.argv[0])
    if not binary.is_file():
        raise ConfigError(f"pxp2p binary missing: {binary}")
    volume = Path(launch.env.get("PARALLAX_VOLUME", "."))
    log_path = volume / "logs" / "pxp2p.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    proc = subprocess.Popen(
        list(launch.argv),
        env=launch.env,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return SidecarHandle(proc, launch.ctl_host, launch.ctl_port, log_file=handle)


class _State:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token = b""
        self._body: dict = {
            "phase": "init",
            "ranks": [],
            "pids": [],
            "last_heartbeat": None,
            "relay": None,
            "head_seq": None,
            "errors": [],
            "launch_generation": None,
            "single_operator": False,
            "package_digest": None,
            "log_dir": None,
            "mode": None,
            "clock_offset_ms": None,
        }

    def set_token(self, token: bytes) -> None:
        if not isinstance(token, (bytes, bytearray)):
            raise ConfigError("join token must be envelope bytes")
        self._token = bytes(token)

    def bind_forms(self, forms: Callable[[], tuple[str, ...]]) -> None:
        self._forms = forms

    def update(self, **kwargs) -> None:
        with self._lock:
            self._body.update(kwargs)

    def add_error(self, text: str) -> None:
        text = self._redact(text)
        with self._lock:
            self._body["errors"].append(text)
        logging.getLogger(__name__).warning('supervisor failure: %s', text)

    def snapshot(self) -> dict:
        with self._lock:
            body = json.loads(json.dumps(self._body))
            token = self._token
        forms = self._form_list()
        if forms is None:
            # [DECISION] A redaction failure must not publish the unredacted body.
            return {"phase": body.get("phase"), "errors": ["status redaction failed"]}
        # update() stores raw strings. add_error redacts the join token at
        # insert. Fields such as relay are rewritten only here.
        try:
            token_forms = tuple(token_texts(token)) if token else ()
        except Exception:
            return {"phase": body.get("phase"), "errors": ["status redaction failed"]}
        combined: list[str] = []
        for form in (*token_forms, *forms):
            if form and form not in combined:
                combined.append(form)
        return _redact_tree(body, tuple(combined))

    def _form_list(self) -> tuple[str, ...] | None:
        forms = getattr(self, "_forms", None)
        if forms is None:
            return ()
        try:
            return tuple(forms())
        except Exception:
            return None

    def _redact(self, text: str) -> str:
        text = redact_secret(self._token, text)
        forms = self._form_list()
        if forms is None:
            return "status redaction failed"
        return redact_forms(forms, text)


def _redact_tree(value, forms: tuple[str, ...]):
    """Redact secret forms in strings, including JSON object keys.

    [DECISION] A status key is published beside its value. Two keys that
    redact to the same string keep the later value. The handoff key is
    32 bytes, so the fixed status keys do not match it. A frame is not a
    form, so a number or string that contains only a frame is published.

    [DECISION] A number is published as the text ``json.dumps`` emits for
    that scalar, the same default encoding as the status response. If that
    text contains a retained form, the scalar is replaced by ``[redacted]``.
    A boolean is not a number. ``true`` and ``false`` stay booleans.
    """
    if not forms:
        return value
    if isinstance(value, str):
        return redact_forms(forms, value)
    if isinstance(value, list):
        return [_redact_tree(item, forms) for item in value]
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            new_key = redact_forms(forms, key) if isinstance(key, str) else key
            redacted[new_key] = _redact_tree(item, forms)
        return redacted
    # bool is a subclass of int. JSON true/false are not numeric scalars.
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        rendered = json.dumps(value)
        if any(form and form in rendered for form in forms):
            return "[redacted]"
        return value
    return value


class _Log:
    def __init__(self, path: Path, token: bytes) -> None:
        self.path = path
        self.token = token
        self._forms: Callable[[], tuple[str, ...]] = lambda: ()
        path.parent.mkdir(parents=True, exist_ok=True)

    def bind_forms(self, forms: Callable[[], tuple[str, ...]]) -> None:
        self._forms = forms

    def __call__(self, line: str) -> None:
        line = redact_secret(self.token, line)
        try:
            line = redact_forms(tuple(self._forms()), line)
        except Exception:
            # [DECISION] A redaction failure must not write the original line.
            line = "log redaction failed"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, file=sys.stderr, flush=True)


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _sidecar_exit_reason(volume: Path, code: int) -> str:
    """What the sidecar said when it left: the last ``parallax_exit`` line of its log."""
    said = "the sidecar printed no exit line"
    try:
        lines = (volume / "logs" / "pxp2p.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines[-200:]):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("event") == "parallax_exit":
            said = f"status={row.get('status')} detail={str(row.get('detail'))[:200]!r}"
            break
    return f"code={code} {said}"


def _unrecorded_children(known: set[int]) -> list[int]:
    """Direct children of this process that no list of ours holds.

    A launch that never returned (a child that stopped between fork and exec) leaves such a
    process: it is ours, nothing records it, and it would outlive the supervisor.
    """
    import shutil
    try:
        out = subprocess.check_output([shutil.which("ps") or "/bin/ps", "-ax", "-o", "pid=,ppid="],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5, close_fds=False)
    except (subprocess.SubprocessError, OSError):
        return []
    mine = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) == os.getpid():
            if int(parts[0]) not in known:
                mine.append(int(parts[0]))
    return mine


def _end_unrecorded_children(known: set[int], log: Callable[[str], None]) -> None:
    for pid in _unrecorded_children(known):
        try:
            os.kill(pid, signal.SIGKILL)
            log(f"ended unrecorded child pid={pid} (a launch that never returned)")
        except OSError:
            pass


def _dump_stacks(volume: Path, title: str) -> None:
    """Every thread's Python stack, appended to logs/supervisor_stacks.log (evidence for a stuck launch)."""
    import faulthandler
    try:
        with (volume / "logs" / "supervisor_stacks.log").open("a", encoding="utf-8") as handle:
            handle.write(f"=== {title} at {time.time():.3f} ===\n")
            handle.flush()
            faulthandler.dump_traceback(file=handle, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        pass


# Replaced by tests that run the supervisor inside the test process.
_hard_exit = os._exit


def _open_rank_bridge_while_the_head_holds(open_bridge, boot_ctx, result, *, attempts: int, stop, say):
    """Open the rank bridge; when the node asks for it, again if the head moved meanwhile.

    The bridge's opening validates the authenticated run once more and refuses with
    HEAD_BELOW_FLOOR when the head it holds at the end is not the head it started from. Each
    attempt is that whole validation against the head current at its start: nothing is skipped
    and nothing is carried over. Any other refusal, the last attempt's, and every refusal at the
    default of one attempt, is raised as before.
    """
    attempts = max(1, int(attempts))
    for attempt in range(1, attempts + 1):
        try:
            return open_bridge(boot_ctx, result)
        except DynError as exc:
            if exc.status is not DynStatus.HEAD_BELOW_FLOOR or attempt >= attempts or stop.is_set():
                raise
            if say is not None:
                say(f"RANK_BRIDGE_HEAD_MOVED attempt={attempt}/{attempts}: the head moved while the run was "
                    f"validated again ({exc}); validating again")
            if stop.wait(0.5):
                raise


def _start_launch_guard(supervisor_pid: int, volume: Path, seconds: float, group_pids: list[int]):
    """Start mesh/node_supervisor/launch_guard.py (see there). ``None`` when it cannot be started:
    the supervisor's own bound still holds then."""
    guard = Path(__file__).with_name("launch_guard.py")
    try:
        # absolute executable, close_fds=False, no cwd, no new session: posix_spawn, never fork
        return subprocess.Popen(
            [sys.executable, "-I", "-S", str(guard), str(supervisor_pid), str(volume), f"{seconds:.1f}",
             str(int(SupervisorExit.RANK_FAILED)), *[str(pid) for pid in group_pids]],
            stdin=subprocess.DEVNULL, close_fds=False)
    except (OSError, ValueError):
        return None


def _end_launch_guard(box: dict) -> None:
    guard = box.get("proc")
    box["proc"] = None
    if guard is None:
        return
    try:
        guard.terminate()
        guard.wait(timeout=5)
    except Exception:
        try:
            guard.kill()
        except Exception:
            pass


def _write_exit(volume: Path, decision: dict, phase: str) -> None:
    if not volume.is_dir():
        return
    payload = {
        "exit_class": decision["exit_class"],
        "status_name": decision["status_name"],
        "code": decision["code"],
        "phase": phase,
    }
    if decision.get("named"):
        # the two exits that used to be waits without end carry their reason in the file as well
        payload["reason"] = decision.get("reason", "")
    raw = json.dumps(payload).encode("utf-8")
    tmp = volume / "supervisor_exit.json.tmp"
    target = volume / "supervisor_exit.json"
    with tmp.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def load_baked_image_class(path: Path, requested: str | None) -> str:
    """Image class comes from the file baked into the image digest.

    An argv or env request is accepted only when it equals that file.
    ``sim`` on a production image does not skip the B7.5 clock bound.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise OSError('marker is not a regular file')
            raw = handle.read(17)
            if len(raw) > 16:
                raise OSError('marker is oversized')
            text = raw.decode('ascii')
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"baked image class is unreadable: {path}") from exc
    baked = text.strip()
    if baked not in {"prod", "sim"}:
        raise ConfigError("baked image class must be prod or sim")
    if requested is not None and requested.strip() != baked:
        raise ConfigError(
            "image class request does not match the class baked into the image"
        )
    return baked


def _validate(config: SupervisorConfig) -> tuple[str, bytes, str]:
    parse_bootstrap(config.bootstrap)
    for fb in config.bootstrap_fallbacks:
        parse_bootstrap(fb)
    marker = config.image_class_file
    runtime_binding = os.environ.get('PARALLAX_RUNTIME_BINDING')
    if runtime_binding:
        # Reuse the package producer's verifier; a path/env value alone never
        # grants sim behavior. PACKAGEEND must stage this verifier's closure.
        import hashlib
        from mesh.wire import cbor
        try:
            from ops.build.participant_macos import verify_prefix, PackageError
        except ImportError as exc:
            raise ConfigError('private package verifier is unavailable') from exc
        binding_path = Path(runtime_binding)
        prefix = binding_path.parent
        if (not binding_path.is_absolute() or binding_path.name != 'runtime-binding.json'
                or binding_path.is_symlink() or prefix.is_symlink()
                or not Path(__file__).resolve().is_relative_to(prefix.resolve() / 'src')
                or marker != BAKED_IMAGE_CLASS):
            raise ConfigError('private package prefix is not the running verified runtime')
        try:
            document = verify_prefix(prefix)
            _text, expected = parse_package_digest(config.package_digest)
            if hashlib.sha256(cbor.encode(document)).digest() != expected:
                raise ConfigError('private package digest differs from launch')
        except (OSError, ValueError, PackageError) as exc:
            raise ConfigError('private package verification failed') from exc
        marker = prefix / 'IMAGE_CLASS'
        image_class = load_baked_image_class(marker, config.requested_image_class)
        if image_class != document['image_class']:
            raise ConfigError('private package marker differs from verified manifest')
    else:
        image_class = load_baked_image_class(marker, config.requested_image_class)
    if config.cpu and image_class != "sim":
        raise ConfigError("CPU is a sim/test execution mode only")
    if type(config.rank_count) is not int:
        raise ConfigError("rank count must be an integer")
    if config.policy_version == 2:
        validate_target_policy(_requested_policy(config))
        if image_class == "sim" and not config.cpu:
            raise ConfigError("v2 simulation requires CPU test execution")
    elif type(config.policy_version) is not int or config.policy_version != 1:
        raise ConfigError("unknown target policy version")
    elif config.capacity_class is not None or config.backend not in (None, "cuda"):
        raise ConfigError("v1 does not carry a target capacity class/backend")
    elif image_class == "sim":
        if not 1 <= config.rank_count <= 64:
            raise ConfigError("rank count must be 1..64 in cpu or sim mode")
        if not config.cpu and not config.probe_sim_gpu:
            raise ConfigError("v1 sim GPU probing requires --probe-sim-gpu")
    else:
        validate_target_policy(_requested_policy(config))
    if config.stagger_s < 0 or config.sigkill_grace_s < 0:
        raise ConfigError("stagger and grace must be >= 0")
    if config.boot_deadline_s <= 0:
        raise ConfigError("boot deadline must be positive")
    text, raw = parse_package_digest(config.package_digest)
    if token_in_args(os.environ.get("PARALLAX_JOIN_TOKEN", ""), config.rank_argv):
        raise ConfigError("rank argv contains the join token")
    return text, raw, image_class


def _requested_policy(config: SupervisorConfig) -> TargetPolicy:
    return TargetPolicy(config.policy_version, config.capacity_class, config.backend or "cuda",
                        config.rank_count, 1 if config.policy_version == 2 else STAGE1_RANK_COUNT)


def select_backend_launch(policy: TargetPolicy, result: BootResult) -> BackendLaunch:
    """Legacy injected boot command adapter; grants no launch authority."""
    validate_target_policy(policy)
    return BackendLaunch(tuple(result.rank_argv), dict(result.rank_env))


def authenticated_target(config: SupervisorConfig, result: BootResult, image_class: str,
                         ctx: BootContext) -> tuple[TargetPolicy, dict]:
    """Derive v2 launch policy from L1's authenticated accepted cut and Join.

    CLI/capacity/report values can only constrain this result. No enable flag
    substitutes for a current accepted head or the signed Join class binding.
    """
    from mesh.control import learner_tier as LT, open_admission as OA, schema as S
    from mesh.runtime.capability import TARGET_ARCHITECTURES
    from mesh.participant.rpc import verify_join_reply
    from mesh.participant.session import fenced_set
    from mesh.wire import cbor

    session = getattr(result, '_participant_session', None)
    accepted = session.keeper.current() if session is not None else None
    if accepted is None:
        raise ConfigError('authenticated accepted target is required')
    ro = S.RUN_OBJECT_V2.validate(accepted.run_object)
    if LT.is_enabled(ro) and not session.join.reply_envelope:
        sink = getattr(session, 'sink', None)
        proof_bytes = sink.current_learner_proof() if sink is not None and hasattr(sink, 'current_learner_proof') else None
        if not proof_bytes:
            raise ConfigError('authenticated learner_tier proof is required')
        try:
            proof_doc = cbor.decode(proof_bytes)
            admit_raw = bytes(proof_doc['admission_record_bytes'])
            admit_payload = OA.verify_admission_record(
                admit_raw,
                run_object=ro,
                participant_id=result.participant_id,
                incarnation=result.incarnation,
                node_pubkey=bytes(ctx.identity.node_pubkey),
                now_ms=int(time.time() * 1000),
                attestation_verifier=None,
            )
        except Exception as exc:
            raise ConfigError(f'invalid learner_tier admission record: {exc}') from None
        class_id = str(admit_payload['capacity_class'])
        cert = session.join.certificate
        reply = session.join.reply
        if cert.get('capacity_class') != class_id:
            raise ConfigError('learner_tier projection differs from signed admission record')
    else:
        joined = verify_join_reply(session.join.reply_envelope,
            control_pubkey=session.anchors.control_pubkey, trust=session.keeper.trust,
            binding=session.anchors.binding, participant_id=result.participant_id,
            node_pubkey=bytes(ctx.identity.node_pubkey), launch_generation=ctx.identity.launch_generation,
            capacity_classes=set(ro['allowed_capacity_classes']),
            fenced=fenced_set(accepted, session.keeper.fetch))
        cert, reply = joined.certificate, joined.reply
        if cert != session.join.certificate or reply != session.join.reply:
            raise ConfigError('Join projection differs from signed reply')
        class_id = cert['capacity_class']
    if class_id not in TARGET_ARCHITECTURES:
        raise ConfigError('Join class is not a frozen capacity class')
    policy = validate_target_policy(TargetPolicy(ro['v'], class_id,
        TARGET_ARCHITECTURES[class_id][0], ro['rank_count'], 1))
    if policy != _requested_policy(config):
        raise ConfigError('target request differs from authenticated accepted target')
    if any(ro[key] != getattr(result, key) or cert[key] != ro[key]
           for key in ('run_genesis_id', 'run_id', 'lineage_id')):
        raise ConfigError('accepted run and Join binding differ')
    if any(cert[key] != getattr(result, key) or reply[key] != getattr(result, key)
           for key in ('participant_id', 'incarnation')) or reply['composer_count'] != policy.rank_count:
        raise ConfigError('Join participant/rank binding differs')
    profile = ro['execution_profile']
    if (profile == 'production' and (config.cpu or image_class != 'prod')) or (
            profile in ('cpu', 'sim') and (not config.cpu or image_class != 'sim')):
        raise ConfigError('execution profile differs from authenticated accepted run')
    digest = parse_package_digest(config.package_digest)[1]
    if not any(p['digest'] == digest for p in ro['packages']):
        raise ConfigError('package differs from authenticated accepted run/Join')
    return policy, ro


def _selected_launch(selector, policy, result, token) -> BackendLaunch:
    trusted_env = dict(result.rank_env)
    selected = selector(policy, result)
    if result.rank_env != trusted_env:
        raise ConfigError('backend selector mutated trusted rank binding')
    if not isinstance(selected, BackendLaunch):
        raise ConfigError('backend selector did not return BackendLaunch')
    if (not selected.argv or not selected.argv[0]
            or any(type(arg) is not str or '\x00' in arg for arg in selected.argv)
            or selected.argv[0].startswith('-')):
        raise ConfigError('rank command requires an executable and literal arguments')
    for key, value in selected.env.items():
        if type(key) is not str or type(value) is not str or token_in_args(token, (key, value)):
            raise ConfigError('backend env contains invalid data or the join token')
        if key in trusted_env and value != trusted_env[key]:
            raise ConfigError('backend env differs from trusted rank binding')
    from dataclasses import replace

    return replace(selected, env={**selected.env, **trusted_env})


def _bounded_measurement(action, timeout_s):
    """Advisory callbacks cannot hold up rank cancellation or publish late."""
    done = threading.Event()
    outcome = {}

    def measure():
        try:
            outcome['value'] = action()
        except BaseException:
            pass
        finally:
            done.set()

    threading.Thread(target=measure, name='node-benchmark-capture', daemon=True).start()
    if not done.wait(timeout_s) or 'value' not in outcome:
        raise ConfigError('benchmark callback failed or missed its local capture deadline')
    return outcome['value']


def _benchmark_start(capture, policy, ro, result, identity, digest, *, timeout_s=1.0):
    from mesh.node_supervisor.benchmark import BenchmarkProducer, EvidenceBinding
    from mesh.runtime.capability import TARGET_ARCHITECTURES
    from mesh.wire.ids import CID_PREFIX

    expected = EvidenceBinding(result.run_genesis_id, result.run_id, result.lineage_id,
        ro['model']['shape_cid'], CID_PREFIX + digest, result.participant_id,
        result.incarnation, bytes(identity.node_pubkey), policy.capacity_class,
        policy.backend, TARGET_ARCHITECTURES[policy.capacity_class][1], ro['execution_profile'])
    if capture.binding != expected:
        raise ConfigError('benchmark callbacks differ from authenticated launch binding')
    producer = BenchmarkProducer(expected, progress=capture.progress, residency=capture.residency)
    _bounded_measurement(producer.start, timeout_s)
    return producer


def _benchmark_finish(producer, capture, volume, state, *, timeout_s=1.0):
    """Publish only a successful bound capture; errors stay explicit/incomplete."""
    from mesh.node_supervisor.benchmark import parse_recorded_evidence

    try:
        hardware, benchmark = _bounded_measurement(lambda: producer.finish(
            microbatch_tokens=capture.microbatch_tokens, accumulation=capture.accumulation,
            owner_result=capture.owner_result, owner_blocks=capture.owner_blocks), timeout_s)
        evidence = parse_recorded_evidence(hardware, benchmark, expected=capture.binding)
        reports = volume / 'reports'
        reports.mkdir(mode=0o700, exist_ok=True)
        for name, blob in (('hardware.cbor', hardware), ('benchmark.cbor', benchmark)):
            fd = os.open(reports / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(blob)
        state.update(benchmark=dict(state='recorded', hardware_cid=evidence.hardware_cid.hex(),
            benchmark_cid=evidence.benchmark_cid.hex(), tokens=evidence.tokens,
            elapsed_ns=evidence.elapsed_ns, qualification=evidence.qualification, owner_eligible=False))
    except Exception:
        state.update(benchmark=dict(state='incomplete', error='bound benchmark capture failed', owner_eligible=False))


def _gpu_ids(
    config: SupervisorConfig, *, allow_cpu_fallback: bool = False
) -> tuple[tuple[dict[str, str], ...], tuple[int, ...]]:
    if config.cpu or config.backend == "mlx-metal":
        return (), ()
    hint = config.capacity.get("gpu_ids", "")
    try:
        gpus = read_gpus()
    except FileNotFoundError as exc:
        if allow_cpu_fallback:
            return ({"index": "0", "name": "cpu", "memory": "0"},), (0,)
        raise ConfigError("GPU mode requires nvidia-smi") from exc
    described = tuple({"index": gpu.index, "name": gpu.name, "memory": gpu.memory} for gpu in gpus)
    if hint:
        try:
            ids = tuple(int(part) for part in hint.split(",") if part.strip() != "")
        except ValueError as exc:
            raise ConfigError("capacity gpu_ids is not a comma-separated integer list") from exc
    else:
        ids = tuple(int(gpu.index) for gpu in gpus)
    if len(ids) < config.rank_count:
        raise ConfigError(f"need {config.rank_count} GPUs, found {len(ids)}")
    return described, ids[: config.rank_count]


def _read_progress(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
        value = int(text, 10)
    except (OSError, ValueError):
        return None
    if value < 0:
        return None
    return value


def _collective_overrun(path: Path, t_coll_ms: int) -> bool:
    """[DECISION] Last line `start <unix_ms>` older than T_coll is a stalled collective."""
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return False
    if not lines:
        return False
    parts = lines[-1].split()
    if len(parts) != 2 or parts[0] not in {"start", "end"}:
        return False
    if parts[0] != "start":
        return False
    try:
        started = int(parts[1], 10)
    except ValueError:
        return False
    return int(time.time() * 1000) - started > t_coll_ms


def _now_ms(clock: ClockStatus, sim: bool) -> int:
    base = int(time.time() * 1000)
    if sim and clock.offset_ms:
        return base + int(clock.offset_ms)
    return base


def run_supervisor(config: SupervisorConfig, *, dependencies: Dependencies | None = None) -> int:
    deps = dependencies or Dependencies.production(local_clock_only=config.cpu)
    config.volume = Path(config.volume)
    decision = {
        "set": False,
        "exit_class": "internal",
        "status_name": "INTERNAL",
        "code": int(FirstContactStatus.INTERNAL),
    }
    decide_lock = threading.Lock()
    stop = threading.Event()
    signaled = {"hit": False}
    state = _State()
    server: StatusServer | None = None
    sidecar: SidecarHandle | None = None
    launcher: threading.Thread | None = None
    rank_procs: list[subprocess.Popen] = []
    rank_meta: list[dict] = []
    log_handles: list = []
    groups: list[RecordedGroup] = []
    procs_lock = threading.Lock()
    token = b""
    log: _Log | None = None
    previous_term = None
    previous_int = None
    previous_pipe = None
    cancel = threading.Event()
    channel: RankChannel | None = None
    bridge = None
    natural_departure = None
    result = None
    boot_box: dict = {}
    cache = None
    producer = None
    capture = None
    stopped_sessions: set[int] = set()
    session_lock = threading.Lock()
    exited = threading.Event()
    launch_guard: dict = {"proc": None}

    def stop_session_once(session):
        if session is None:
            return
        with session_lock:
            if id(session) in stopped_sessions:
                return
            stopped_sessions.add(id(session))
        session.stop()
    # [DECISION] Ignore SIGPIPE in this process. A rank that closes its read
    # end must not kill PID 1. write still returns EPIPE, and the channel
    # fails that rank. Children inherit the ignored disposition.
    try:
        previous_pipe = signal.signal(signal.SIGPIPE, signal.SIG_IGN)
        try:
            from mesh.node_supervisor.stack_dump import register_stack_dump_signal
            register_stack_dump_signal(config.volume / "logs" / "supervisor_stacks.log")
        except Exception:
            pass
    except (OSError, ValueError):
        previous_pipe = None

    def decide(exit_class: str, status_name: str, code: int, *, reason: str = "") -> bool:
        with decide_lock:
            if decision["set"]:
                return False
            decision["set"] = True
            decision["exit_class"] = exit_class
            decision["status_name"] = status_name
            decision["code"] = int(code)
            if reason:
                decision["reason"] = " ".join(str(reason).splitlines()).strip()[:400]
            stop.set()
            return True

    def on_signal(signum: int, _frame: object) -> None:
        signaled["hit"] = True
        signaled.setdefault("signum", int(signum))
        signaled.setdefault("at", time.monotonic())
        stop.set()
        cancel.set()

    narrator = _phase_says.start_for_supervisor(state, lambda: log, config, signaled)  # operations lane: says the phase; reads only
    try:
        digest_text, digest_raw, image_class = _validate(config)
        config.volume.mkdir(parents=True, exist_ok=True)
        (config.volume / "logs").mkdir(parents=True, exist_ok=True)
        (config.volume / "ranks").mkdir(parents=True, exist_ok=True)
        token = load_join_token(os.environ, config.volume, config.token_file)
        state.set_token(token)
        if token_in_args(token, config.rank_argv):
            raise ConfigError("rank argv contains the join token")
        log = _Log(config.volume / "logs" / "supervisor.log", token)
        state.update(package_digest=digest_text, log_dir=str(config.volume / "logs"), phase="self_check")
        server = StatusServer(state.snapshot, config.status_port)
        (config.volume / "status.port").write_text(f"{server.port}\n", encoding="utf-8")
        free = disk_free_bytes(config.volume)
        if free < config.min_free_bytes:
            raise ConfigError("volume free space below minimum")
        # v2 enumeration and backend callbacks wait for the accepted run/Join.
        described, gpu_ids = _gpu_ids(config) if config.policy_version == 1 else ((), ())
        hardware = native_hardware_report(config.capacity_class, config.backend,
            deps.read_native_report if config.policy_version == 1 else None)
        hardware_body = asdict(hardware)
        hardware_body.update(available_bytes=hardware.available_bytes, owner_eligible=False)
        clock = clock_for_image(image_class, deps.read_clock)
        state.update(
            mode="cpu" if config.cpu else "gpu",
            clock_offset_ms=clock.offset_ms,
            clock_source=clock.source,
            clock_error=clock.error,
            native_hardware=hardware_body,
        )
        clock_judged = False
        if image_class != "sim" and not clock_within_bound(clock, 5000):
            # Sealed clock_judge_offset only. Otherwise None, and the refusal below is unchanged.
            judged = _judged_clock(clock, network=deps.read_clock is system_clock_status)
            if judged is not None and clock_within_bound(judged, 5000):
                log(f"CLOCK_JUDGED_ON_OFFSET refused={clock.error!r} source={judged.source} "
                    f"offset_ms={judged.offset_ms:.3f} uncertainty_ms={judged.uncertainty_ms:.3f}")
                clock, clock_judged = judged, True
                state.update(clock_offset_ms=clock.offset_ms, clock_source=clock.source, clock_error=clock.error)
        clock_deferred = _start_clock_check(clock, image_class, deps.boot)
        if clock_deferred:
            log(f"CLOCK_DEFERRED_TO_RELAY_REFERENCE source={clock.source} error={clock.error!r}")
        self_check = SelfCheckReport(
            mode="cpu" if config.cpu else "gpu",
            gpus=tuple(described),
            disk_free_bytes=free,
            clock_offset_ms=clock.offset_ms,
            clock_synchronized=clock.synchronized,
            package_digest=digest_raw,
            image_class=image_class,
            clock_source=clock.source,
            clock_error=clock.error,
            native_hardware=hardware_body,
            clock_uncertainty_ms=clock.uncertainty_ms,
        )
        state.update(phase="identity")
        guard_seq_state(config.volume)
        identity = deps.open_identity(config.volume)
        _check_opened_identity(config.volume, identity)
        state.update(launch_generation=int(identity.launch_generation))
        previous_term = signal.signal(signal.SIGTERM, on_signal)
        previous_int = signal.signal(signal.SIGINT, on_signal)
        state.update(phase="sidecar")
        # The in-process boot reads PARALLAX_TRUST_DIR. The sidecar reads the
        # same directory for --root-pub. One location, set before either runs.
        if not os.environ.get(ENV_TRUST_DIR):
            os.environ[ENV_TRUST_DIR] = str(IMAGE_TRUST_DIR)
        handoff_key = secrets.token_bytes(32)

        def _handoff_failed(rank: int) -> None:
            message = f"RANK_FAILED: handoff rank={rank}"
            try:
                state.add_error(message)
            except Exception:
                pass
            if log is not None:
                try:
                    log(message)
                except Exception:
                    pass
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=message)

        channel = RankChannel(handoff_key, on_failed=_handoff_failed)
        private = getattr(identity, 'seed', b'')

        def launch_secret_forms():
            return (*channel.secret_forms(), *secret_byte_forms(private))

        state.bind_forms(launch_secret_forms)
        if log is not None:
            log.bind_forms(launch_secret_forms)
        if config.policy_version == 2:
            from mesh.node_supervisor.ranks import bind_sidecar_capacity
            bind_sidecar_capacity(config.volume, _requested_policy(config).capacity_class)
        effective_bootstrap = select_bootstrap(config.bootstrap, config.bootstrap_fallbacks)
        # The join bundle seals outage.start_relay_majority: the other configured candidates, in their
        # order, for a start whose sidecar exits because the chosen one did not answer (the wait below).
        # Empty otherwise, and then nothing below differs from before.
        bootstrap_others: list[str] = (
            [c for c in dict.fromkeys((config.bootstrap, *config.bootstrap_fallbacks)) if c != effective_bootstrap]
            if config.bootstrap_fallbacks and _bundle_seals_start_relay_majority() else [])
        bootstrap_passed_over: list[str] = []
        # The join bundle seals outage.start_relay_majority: a first fetch the relay answered with "not now"
        # (RETRY_UNAVAILABLE: its head was withheld at that moment) is tried again inside the same boot
        # deadline (the wait below). Zero otherwise, and then nothing below differs from before.
        first_fetch_retries_left = FIRST_FETCH_RETRIES if _bundle_seals_start_relay_majority() else 0
        first_fetch_retried = 0
        first_fetch_retry_at = 0.0
        sidecar_ctl_port = _free_port()

        def _sidecar_launch(bootstrap: str):
            return participant_sidecar_command(
                binary=Path(config.pxp2p_bin or "/opt/parallax/bin/pxp2p"),
                volume=config.volume,
                bootstrap=bootstrap,
                ctl_port=sidecar_ctl_port,
                token=token,
                **({"recontact_relays": True} if _bundle_seals_relay_loss_wait() else {}),
            )

        launch = _sidecar_launch(effective_bootstrap)
        if Path(launch.argv[0]).is_file():
            from mesh.control import production_policy as _PP
            from mesh.node_supervisor.ranks import trust_dir as _trust_dir

            compat_err = _PP.check_pxp2p_genesis_compatibility(
                launch.argv[0],
                trust_or_run_dir=_trust_dir(),
            )
            if compat_err:
                raise FirstContactError(FirstContactStatus.BINARY_TOO_OLD, compat_err)
        sidecar = deps.start_sidecar(launch)
        if sidecar.ctl_host != "127.0.0.1":
            raise ConfigError("sidecar control host is not loopback")
        with procs_lock:
            groups.append(_capture_group(sidecar.pid))
        state.update(phase="boot")
        deadline = time.monotonic() + float(config.boot_deadline_s)
        boot_ctx = BootContext(
            bootstrap=effective_bootstrap,
            token=token,
            identity=identity,
            package_digest=digest_raw,
            package_digest_oci=digest_text,
            rank_count=int(config.rank_count),
            volume=config.volume,
            self_check=self_check,
            capacity=dict(config.capacity),
            sidecar_ctl=f"http://{launch.ctl_host}:{launch.ctl_port}",
            failpoints_requested=os.environ.get("PARALLAX_FAILPOINTS") == "1",
            cancel=cancel,
            deadline_monotonic=deadline,
            handoff_key=handoff_key,
            rank_channel=channel,
            target_policy=_requested_policy(config) if image_class == "prod" or config.policy_version == 2 else None,
        )
        boot_box: dict = {}
        boot_done = threading.Event()

        def _run_boot(box: dict, done: threading.Event) -> None:
            try:
                box["result"] = deps.boot.boot(boot_ctx)
                if cancel.is_set():
                    session = getattr(box['result'], '_participant_session', None)
                    stop_session_once(session)
            except BaseException as exc:  # noqa: BLE001 — re-raised on the supervisor thread
                box["exc"] = exc
            finally:
                # Recorded before the event so the waiter never observes completion
                # without a timestamp. A timestamp past the deadline is a miss.
                box["finished_at"] = time.monotonic()
                done.set()

        threading.Thread(target=_run_boot, args=(boot_box, boot_done), name="parallax-boot", daemon=True).start()
        # The sidecar is watched while the boot waits for it. One that leaves at start used to
        # leave the boot asking a dead port until the boot deadline, with nothing said. Now its
        # exit is said at once (log, stderr, status). Whether it is started again:
        #  - a run that seals outage.start_relay_majority has its own two rules below (a silent
        #    candidate is passed over, a first fetch answered "not now" is tried again): they
        #    come first and are untouched;
        #  - otherwise only where this node asks for it (sidecar_start_attempts above 1, local,
        #    never sealed): a bounded number of starts with a growing wait, then SIDECAR_EXIT.
        #    At the default (1) nothing is started again and the start ends at its boot deadline
        #    exactly as before.
        sidecar_starts = 1
        sidecar_gave_up = ""
        sidecar_attempts = max(1, int(config.sidecar_start_attempts))
        def _boot_again_if_it_ended_on_the_dead_sidecar() -> None:
            nonlocal boot_box, boot_done
            if boot_done.is_set() and "exc" in boot_box:
                # the boot ended on the dead sidecar: it runs again against the new one
                boot_box, boot_done = {}, threading.Event()
                threading.Thread(target=_run_boot, args=(boot_box, boot_done), name="parallax-boot",
                                 daemon=True).start()

        # A sidecar that has left before the boot returned is SAID once (log, stderr, status), whoever starts
        # the next one, and then judged in this order:
        #  1. sealed outage.start_relay_majority, the chosen candidate did not answer the first contact
        #     and another candidate is configured: the next candidate (no pause, not counted below);
        #  2. sealed outage.start_relay_majority, the relay answered the first fetch "not now": the
        #     same or the next candidate after a short pause, at most FIRST_FETCH_RETRIES times;
        #  3. every other exit: only where this node asks for it (sidecar_start_attempts above 1, a local
        #     option that is OFF and that no launcher sets: ruling 1 with design ruling, the restart of
        #     a dead sidecar is governed by the sealed rules only): a retryable status is started again a
        #     bounded number of times with a growing wait, then the supervisor exits SIDECAR_EXIT. At the
        #     default nothing is started again and the start ends at its boot deadline (TIMEOUT), as before.
        # A boot that ended on a dead sidecar runs again after any restart. The boot deadline is never moved.
        sidecar_named_pid = None
        while True:
            sidecar_code = sidecar.poll()
            if sidecar_code is not None and "result" not in boot_box and not stop.is_set():
                if time.monotonic() >= deadline:
                    break
                sealed_rule_applies = (
                    (bool(bootstrap_others) and _sidecar_first_contact_failed(sidecar, config.volume))
                    or (first_fetch_retries_left > 0 and _sidecar_first_fetch_unavailable(sidecar, config.volume)))
                said_now = sidecar_named_pid != sidecar.pid
                if said_now:
                    # said once for each sidecar that has left, whoever starts the next one
                    sidecar_named_pid = sidecar.pid
                    said = _sidecar_exit_reason(config.volume, sidecar_code)
                    retryable = sidecar_code == int(DynStatus.RETRY_UNAVAILABLE)
                    again = (not sealed_rule_applies) and retryable and sidecar_starts < sidecar_attempts
                    wait_s = min(30.0, float(config.sidecar_start_backoff_s) * (2 ** (sidecar_starts - 1)))
                    wait_s = max(0.0, min(wait_s, deadline - time.monotonic()))
                    what_next = (
                        "the sealed start rule decides" if sealed_rule_applies else
                        f"starting it again in {wait_s:.1f}s" if again else
                        "not started again (sidecar_start_attempts is 1): this start ends at its boot deadline"
                        if sidecar_attempts == 1 else
                        "not retryable" if not retryable else "attempts used up")
                    line = f"SIDECAR_EXIT_AT_START attempt={sidecar_starts}/{sidecar_attempts} {said} {what_next}"
                    log(line)
                    print(line, file=sys.stderr, flush=True)
                    state.add_error(line)
                    state.update(sidecar_start=dict(attempt=sidecar_starts, attempts=sidecar_attempts,
                                                    code=sidecar_code, said=said, retrying=again))
                if bootstrap_others and _sidecar_first_contact_failed(sidecar, config.volume):
                    # The chosen bootstrap candidate accepted no first contact and the sidecar has exited: the
                    # boot would wait on a dead sidecar until its deadline. Start the sidecar again with the
                    # next candidate, on the same control port (the boot keeps asking there).
                    bootstrap_passed_over.append(effective_bootstrap)
                    effective_bootstrap = bootstrap_others.pop(0)
                    line = (f"BOOTSTRAP_CANDIDATE_PASSED_OVER {bootstrap_passed_over[-1]} did not answer the sidecar's "
                            f"first contact; sidecar started again with {effective_bootstrap} "
                            f"({len(bootstrap_others)} more candidate(s))")
                    if log:
                        log(line)
                    print(line, file=sys.stderr, flush=True)
                    sidecar.close_log()
                    sidecar = deps.start_sidecar(_sidecar_launch(effective_bootstrap))
                    with procs_lock:
                        groups.append(_capture_group(sidecar.pid))
                    _boot_again_if_it_ended_on_the_dead_sidecar()
                    continue
                if first_fetch_retries_left > 0 and _sidecar_first_fetch_unavailable(sidecar, config.volume):
                    # The relay answered the sidecar's first fetch with "not now" (its head withheld) and the
                    # sidecar, which has no saved state, has exited. After a short pause the sidecar is
                    # started again, with the next candidate when there is one (the passed one goes to the end
                    # of the list), on the same control port.
                    now = time.monotonic()
                    if first_fetch_retry_at == 0.0:
                        first_fetch_retry_at = now + FIRST_FETCH_RETRY_PAUSE_S
                    elif now >= first_fetch_retry_at:
                        first_fetch_retry_at = 0.0
                        first_fetch_retries_left -= 1
                        first_fetch_retried += 1
                        previous = effective_bootstrap
                        if bootstrap_others:
                            bootstrap_others.append(effective_bootstrap)
                            effective_bootstrap = bootstrap_others.pop(0)
                        line = (f"FIRST_FETCH_UNAVAILABLE_TRIED_AGAIN {previous} answered the sidecar's first fetch "
                                f"RETRY_UNAVAILABLE; sidecar started again with {effective_bootstrap} "
                                f"(attempt {first_fetch_retried + 1}, {first_fetch_retries_left} more)")
                        if log:
                            log(line)
                        print(line, file=sys.stderr, flush=True)
                        sidecar.close_log()
                        sidecar = deps.start_sidecar(_sidecar_launch(effective_bootstrap))
                        with procs_lock:
                            groups.append(_capture_group(sidecar.pid))
                        _boot_again_if_it_ended_on_the_dead_sidecar()
                        continue
                    stop.wait(min(0.05, max(0.0, deadline - time.monotonic())))
                    continue
                if said_now and not sealed_rule_applies and sidecar_attempts > 1:
                    # the node's local option (off by default, set by no launcher)
                    if not again:
                        sidecar_gave_up = line
                        break
                    if stop.wait(wait_s):
                        break
                    sidecar.close_log()
                    sidecar = deps.start_sidecar(_sidecar_launch(effective_bootstrap))
                    sidecar_starts += 1
                    with procs_lock:
                        groups.append(_capture_group(sidecar.pid))
                    log(f"SIDECAR_STARTED_AGAIN attempt={sidecar_starts}/{sidecar_attempts} pid={sidecar.pid}")
                    _boot_again_if_it_ended_on_the_dead_sidecar()
                    continue
            if boot_done.is_set():
                break
            if stop.is_set():
                break
            if time.monotonic() >= deadline:
                break
            remaining = deadline - time.monotonic()
            boot_done.wait(min(0.05, max(0.0, remaining)))
        finished = boot_box.get("finished_at")
        # [DECISION] Completion after deadline_monotonic is TIMEOUT even when the
        # worker has already stored a result. SIGTERM still exits 0. Do not join.
        late = not isinstance(finished, float) or finished > deadline
        if sidecar_gave_up:
            cancel.set()
            if decide("sidecar", "SIDECAR_EXIT", int(SupervisorExit.SIDECAR_EXIT), reason=sidecar_gave_up):
                decision["named"] = True
        elif stop.is_set() or late:
            cancel.set()
            if stop.is_set():
                if not decision["set"]:
                    decide("shutdown", "OK", 0)
            else:
                last_boot = str(getattr(deps.boot, "last_boot_status", "") or "").strip()
                sidecar_tail = ""
                try:
                    sc_log = config.volume / "logs" / "pxp2p.log"
                    if sc_log.is_file():
                        tail_lines = sc_log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                        sidecar_tail = " | ".join(line.strip() for line in tail_lines if line.strip())
                except Exception:
                    sidecar_tail = ""
                diag_parts = ["TIMEOUT: participant boot missed the deadline"]
                if last_boot:
                    diag_parts.append(f"last_boot_status={last_boot}")
                if sidecar_tail:
                    diag_parts.append(f"sidecar_log_tail={sidecar_tail[-1200:]}")
                diag_msg = "; ".join(diag_parts)
                decide(
                    "bootstrap",
                    "TIMEOUT",
                    int(FirstContactStatus.TIMEOUT),
                    reason=diag_msg,
                )
                if log:
                    log(diag_msg)
                print(diag_msg, file=sys.stderr, flush=True)
                state.add_error(diag_msg)
        else:
            if "exc" in boot_box:
                raise boot_box["exc"]
            result = boot_box["result"]
            if (bootstrap_passed_over or first_fetch_retried) and not _accepted_run_seals_start_relay_majority(result):
                # A candidate was passed over on the word of the unverified join bundle, and the run this
                # session authenticated does not seal the parameter: this start ends as it would have.
                raise SupervisorFailure(
                    "bootstrap", "TIMEOUT", int(FirstContactStatus.TIMEOUT),
                    "the bootstrap candidate did not answer and the authenticated run does not seal "
                    "outage.start_relay_majority")
            _accept_boot(result, token, config, clock, image_class, clock_judged=clock_judged,
                         clock_deferred=clock_deferred)
            launch_limit_s = float(config.rank_launch_deadline_s) + float(config.stagger_s) * max(
                0, int(config.rank_count) - 1)

            hard_exit_wait_s = max(15.0, 3 * float(config.sigkill_grace_s) + float(config.stagger_s) + 5.0)
            # A thread stuck while it holds the interpreter lock stops the watching thread below
            # too. The guard is a process outside: it ends the supervisor when even that fails.
            launch_guard["proc"] = _start_launch_guard(
                os.getpid(), config.volume, launch_limit_s + hard_exit_wait_s + 20.0, [sidecar.pid])

            def _watch_launch() -> None:
                # From the accepted boot until every rank process exists. Everything in between
                # (backend choice, hardware report, rank bridge, the launch itself) is covered,
                # whichever thread it runs on.
                end = time.monotonic() + launch_limit_s
                while time.monotonic() < end:
                    if stop.wait(0.2):
                        return
                    with procs_lock:
                        if len(rank_procs) >= int(config.rank_count):
                            _end_launch_guard(launch_guard)
                            return
                with procs_lock:
                    have = len(rank_procs)
                reason = (f"no rank launched: {have}/{int(config.rank_count)} rank processes "
                          f"{launch_limit_s:.0f}s after the boot was accepted "
                          f"(phase={state.snapshot().get('phase')}, launcher_started={launcher is not None})")
                _dump_stacks(config.volume, reason)
                if not decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason):
                    return
                decision["named"] = True
                for sink in (state.add_error, log, lambda text: print(text, file=sys.stderr, flush=True)):
                    try:
                        sink(f"RANK_FAILED: {reason}")
                    except Exception:
                        pass
                # The ordinary exit path runs when the supervisor's own thread is free. One that is
                # itself stuck cannot run it: end what is recorded and leave with the same status.
                if exited.wait(hard_exit_wait_s):
                    return
                try:
                    with procs_lock:
                        pids = [proc.pid for proc in rank_procs]
                        owned = list(groups)
                    if sidecar is not None:
                        pids.append(sidecar.pid)
                    stop_pids(pids, config.sigkill_grace_s, lambda _line: None, groups=owned)
                    _end_unrecorded_children(set(pids), log)
                    log(f"parallax-supervisor-exit class=rank status=RANK_FAILED code={int(SupervisorExit.RANK_FAILED)} "
                        f"reason={reason} (the supervisor's own thread did not return)")
                    _write_exit(config.volume, decision, "stopping")
                finally:
                    _end_launch_guard(launch_guard)
                    _hard_exit(int(SupervisorExit.RANK_FAILED))

            threading.Thread(target=_watch_launch, name="parallax-launch-watch", daemon=True).start()
            log(_relay_clock_line(result, clock_deferred))
            policy, ro = (authenticated_target(config, result, image_class, boot_ctx)
                          if config.policy_version == 2 else (_requested_policy(config), None))
            timing = resolve_timing(result.timing_ms)
            state.update(
                relay=result.relay_peer_id,
                head_seq=int(result.head_seq),
                single_operator=bool(result.single_operator),
                phase="launching",
            )
            rank_argv = tuple(result.rank_argv) if result.rank_argv else tuple(config.rank_argv)
            rank_extra_env = dict(result.rank_env)
            if config.policy_version == 2:
                selected = _selected_launch(deps.select_backend or select_backend_launch, policy, result, token)
                rank_argv, rank_extra_env = tuple(selected.argv), selected.env
                if ro is not None:
                    from mesh.control import schema as _S
                    config.backend, config.capacity_class = policy.backend, policy.capacity_class
                    shape_id = (ro.get('model') or {}).get('shape_id', '')
                    allow_cpu_dev = (
                        shape_id == 'fine3_p2_e8_k2_d128_cpu'
                        and not _S.is_production_launch_eligible(shape_id)
                    )
                    described, gpu_ids = _gpu_ids(config, allow_cpu_fallback=allow_cpu_dev)
                    hardware = native_hardware_report(policy.capacity_class, policy.backend,
                        selected.read_native_report or deps.read_native_report)
                    hardware_body = asdict(hardware)
                    hardware_body.update(available_bytes=hardware.available_bytes, owner_eligible=False)
                    state.update(target_policy=asdict(policy), execution_profile=ro['execution_profile'],
                                 native_hardware=hardware_body)
                    if hardware.state == 'error' or (not config.cpu and hardware.state != 'recorded'):
                        raise ConfigError('native hardware report is invalid or unavailable')
                    capture = selected.benchmark
                    if capture is not None:
                        producer = _benchmark_start(capture, policy, ro, result, identity, digest_raw)
                state.update(benchmark=dict(state='running' if producer else 'unavailable', owner_eligible=False))
            if not rank_argv:
                raise ConfigError("rank command missing")
            if token_in_args(token, rank_argv):
                raise ConfigError("rank argv contains the join token")
            # No node private key forms may reach a command or inherited env.
            private = getattr(identity, 'seed', b'')
            rank_secrets = (*channel.secret_blobs(), token, private)
            if config.policy_version == 2 and deps.open_rank_bridge is not None:
                bridge = _open_rank_bridge_while_the_head_holds(
                    deps.open_rank_bridge, boot_ctx, result, attempts=int(config.rank_bridge_attempts),
                    stop=stop, say=log)
            elif config.policy_version == 2:
                raise ConfigError('participant duplex bridge is not mounted')
            departure = _drain_lifecycle(bridge)
            if departure is not None:
                # Bind only inside this PID owner, before the real rank
                # launch. The protocol proof is checked again at reap below.
                departure.node_managed = True
            scratch = Path(os.environ.get('FIN_TMP') or config.volume / '.scratch')
            scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(scratch, 0o700, follow_symlinks=False)
            cache = tempfile.TemporaryDirectory(prefix='node-ranks-', dir=scratch)
            _reset_rank_markers(config.volume, int(config.rank_count))
            # No rank is attached yet, so the first view a rank receives already
            # waits under the sealed budget. Absent: the channel is not touched.
            view_budget = _sealed_view_handoff_budget(ro)
            if view_budget is not None:
                channel.set_view_budget(view_budget, log=log)
                if log is not None:
                    log(f"HANDOFF_VIEW_BUDGET sealed_s={view_budget}")
            launcher = threading.Thread(
                target=_launch_ranks,
                kwargs={
                    "config": config,
                    "rank_argv": rank_argv,
                    "extra_env": rank_extra_env,
                    "gpu_ids": gpu_ids,
                    "token": token,
                    "stop": stop,
                    "rank_procs": rank_procs,
                    "rank_meta": rank_meta,
                    "log_handles": log_handles,
                    "state": state,
                    "decide": decide,
                    "log": log,
                    "procs_lock": procs_lock,
                    "groups": groups,
                    "channel": channel,
                    "bridge": bridge,
                    "rank_secrets": rank_secrets,
                    "cache_root": Path(cache.name),
                    "observe_rank": deps.observe_rank,
                },
                name="parallax-ranks",
                daemon=True,
            )
            launcher.start()
            # Heartbeats start with rank launch. Waiting out the stagger (8 * 5 s)
            # would pass T_hb_max before the first report.
            natural_departure = _run_loop(
                config=config,
                result=result,
                timing=timing,
                clock=clock,
                stop=stop,
                signaled=signaled,
                decide=decide,
                state=state,
                rank_procs=rank_procs,
                rank_meta=rank_meta,
                sidecar=sidecar,
                launcher=launcher,
                procs_lock=procs_lock,
                image_class=image_class,
                channel=channel,
                bridge=bridge,
                observe_rank_timeout=deps.observe_rank_timeout,
                log=log,
            )
            launcher.join(timeout=max(2.0, float(config.stagger_s) + 1.0))
            if stop.is_set() and not decision["set"]:
                if signaled["hit"]:
                    decide("shutdown", "OK", 0)
                else:
                    decide("internal", "INTERNAL", int(FirstContactStatus.INTERNAL))
            if not decision["set"]:
                decide("internal", "INTERNAL", int(FirstContactStatus.INTERNAL))
    except ConfigError as exc:
        decide("config", "CONFIG", int(SupervisorExit.CONFIG), reason=f"config: {exc}")
        if log:
            log(f"config {exc}")
        else:
            print(f"config {exc}", file=sys.stderr)
        state.add_error(f"CONFIG: {exc}")
    except FirstContactError as exc:
        exit_class = "identity" if exc.status is FirstContactStatus.SEQ_STATE_LOST else "bootstrap"
        if exc.status is FirstContactStatus.INTERNAL:
            exit_class = "internal"
        decide(exit_class, exc.status.name, int(exc.status), reason=str(exc))
        if log:
            log(str(exc))
        print(str(exc), file=sys.stderr, flush=True)
        state.add_error(str(exc))
    except DynError as exc:
        decide("join", exc.status.name, int(exc.status), reason=str(exc))
        if log:
            log(f"{exc}\n{traceback.format_exc()}")
        state.add_error(str(exc))
    except SupervisorFailure as exc:
        decide(exc.exit_class, exc.status_name, exc.code, reason=str(exc))
        if log:
            log(str(exc))
        state.add_error(str(exc))
    except Exception as exc:  # noqa: BLE001 — one INTERNAL status, with a traceback in the log
        decide("internal", "INTERNAL", int(FirstContactStatus.INTERNAL), reason=f"INTERNAL: {type(exc).__name__}: {exc}")
        if log:
            log(f"INTERNAL: {exc}")
            log(traceback.format_exc())
        state.add_error(f"INTERNAL: {exc}")
    finally:
        # [DECISION] Nothing in cleanup may replace the exit status already
        # chosen, including a log write that raises. The exit file is written
        # from this finally's own finally.
        phase = "stopping"
        try:
            _end_launch_guard(launch_guard)
            if signaled["hit"] and not decision["set"]:
                decide("shutdown", "OK", 0)
            stop.set()
            cancel.set()
            if producer is not None:
                _benchmark_finish(producer, capture, config.volume, state)
            if launcher is not None:
                launcher.join(timeout=max(2.0, float(config.stagger_s) + 1.0))
            launcher_stuck = launcher is not None and launcher.is_alive()
            # Close write ends before signaling ranks so a rank blocked in
            # read observes EOF. A second close from a later path is a no-op.
            if channel is not None:
                try:
                    channel.close()
                except Exception:
                    pass
            phase = "draining" if decision["exit_class"] == "shutdown" else "stopping"
            try:
                state.update(phase=phase)
            except Exception:
                pass
            with procs_lock:
                pids = [proc.pid for proc in rank_procs]
                owned = list(groups)
            if sidecar is not None and sidecar.pid not in pids:
                pids.append(sidecar.pid)
            if log is None and config.volume.is_dir():
                try:
                    log = _Log(config.volume / "logs" / "supervisor.log", token)
                except OSError:
                    log = None
            sink = log if log is not None else (lambda _line: None)
            if pids or owned:
                try:
                    stop_pids(pids, config.sigkill_grace_s, sink, groups=owned)
                except Exception as exc:  # noqa: BLE001 — cleanup must not replace the decided status
                    text = f"stop failed: {exc}"
                    if log is not None:
                        try:
                            log(text)
                        except Exception:
                            pass
                    try:
                        state.add_error(text)
                    except Exception:
                        pass
            if launcher_stuck:
                # a launch that never returned may have left a child that nothing records
                try:
                    _end_unrecorded_children(set(pids), sink)
                except Exception:
                    pass
            if sidecar is not None:
                try:
                    sidecar.close_log()
                except Exception:
                    pass
            # Reap exact children after process-group shutdown, including a
            # leader that exited before the watchdog observed it.
            for proc in [*rank_procs, *([sidecar.proc] if sidecar is not None else [])]:
                try:
                    proc.wait(timeout=max(0.1, config.sigkill_grace_s))
                except Exception:
                    pass
            # A live rank/transport can still hold a provider request or pool
            # lock. Reap the exact owned children before final service close;
            # otherwise that close can strand the native process in shutdown.
            if bridge is not None:
                departure=_drain_lifecycle(bridge)
                session_stopped=False
                try:
                    bridge.close()
                    session_stopped=True
                except Exception:
                    pass
                if (departure is not None and departure is natural_departure and departure.authorized_reap()
                        and departure.verified['participant_id'] == departure.pid and decision['code'] == 0):
                    if getattr(departure, 'inc', None) is not None:
                        from mesh.runtime.native_departure_evidence import write_reaped
                    else:
                        from mesh.node_supervisor.drain import write_reaped
                    write_reaped(config.volume,identity,departure,
                        [*rank_procs,*([sidecar.proc] if sidecar is not None else [])],session_stopped=session_stopped)
            else:
                session = getattr(result or boot_box.get('result'), '_participant_session', None)
                if session is not None:
                    try:
                        stop_session_once(session)
                    except Exception:
                        pass
            if cache is not None:
                cache.cleanup()
            for handle in log_handles:
                try:
                    handle.close()
                except OSError:
                    pass
            try:
                state.update(phase="exited")
            except Exception:
                pass
            if server is not None:
                try:
                    server.close()
                except Exception:
                    pass
            if previous_term is not None:
                try:
                    signal.signal(signal.SIGTERM, previous_term)
                except (OSError, ValueError):
                    pass
            if previous_int is not None:
                try:
                    signal.signal(signal.SIGINT, previous_int)
                except (OSError, ValueError):
                    pass
            if previous_pipe is not None:
                try:
                    signal.signal(signal.SIGPIPE, previous_pipe)
                except (OSError, ValueError):
                    pass
            _phase_says.say_exit(narrator, decision, signaled, state, config, log)  # operations lane: the plain line
            if log is not None:
                try:
                    reason = decision.get("reason") or ""
                    suffix = f" reason={reason}" if reason else ""
                    log(
                        "parallax-supervisor-exit "
                        f"class={decision['exit_class']} status={decision['status_name']} "
                        f"code={decision['code']}{suffix}"
                    )
                except Exception:
                    pass
        except Exception:  # noqa: BLE001 — cleanup must not replace the decided status
            pass
        finally:
            try:
                _write_exit(config.volume, decision, phase)
            except Exception:
                pass
            exited.set()
    return int(decision["code"])


def drain_lifecycle(*,command,participant_id,incarnation,deadline,volume=None,run_dir=None,causal_export=None):
    """Observe the actual PID owner's persistent, already-authorized drain."""
    from mesh.node_supervisor.drain import NodeDrainObserver
    if volume is None:
        raise DynError(DynStatus.RETRY_UNAVAILABLE,'operator drain requires the exact local --volume')
    if command not in ('drain','stop','status') or time.monotonic() >= deadline:
        raise DynError(DynStatus.REFUSED_DEADLINE)
    if run_dir is not None:
        from mesh.wire import envelope
        raw = NodeDrainObserver._bytes(Path(run_dir)/'run-object.cbor', 128 << 10)
        # A format hint selects a verifier only. It supplies no authority:
        # NativeNodeDrainObserver authenticates the external run/root and
        # target transcripts before reporting any completed departure.
        if envelope.open_envelope(raw)['_body'].get('native_departure', {}).get('v') == 2:
            from mesh.runtime.native_departure_evidence import NativeNodeDrainObserver
            if causal_export is None:
                raise DynError(DynStatus.REFUSED_AUTH, 'native departure requires the independent target export')
            return NativeNodeDrainObserver(volume, participant_id, incarnation,
                run_dir=run_dir, causal_export=causal_export)
    return NodeDrainObserver(volume,participant_id,incarnation,run_dir=run_dir,causal_export=causal_export)


def _capture_group(pid: int) -> RecordedGroup:
    """Record the group at launch. A failed lookup still keeps the session pid."""
    try:
        return record_group(pid)
    except (OSError, ProcessLookupError, RuntimeError):
        return RecordedGroup(leader_pid=pid, pgid=pid, leader_started="")


def _bundle_clock_judge_offset() -> bool:
    """``legacy_trunk_home.clock_judge_offset`` of the join bundle's run object.

    The clock is checked before the session, so no authenticated run object
    exists yet. The join bundle holds the run's signed run object beside its
    trust directory (``<bundle>/trust`` and ``<bundle>/run-object.cbor``). Its
    signature cannot be checked here: the signing key's certificate arrives
    with the session. So this value only lets the supervisor go on to the
    session; ``_accepted_run_seals_clock_judgement`` then requires the same
    parameter in the run object the session authenticated. A missing or
    unreadable file, or any value but ``True``, is ``False``.
    """
    from mesh.wire import envelope

    try:
        path = trust_dir().parent / "run-object.cbor"
        with open(path, "rb") as handle:
            raw = handle.read((1 << 20) + 1)
        body = envelope.open_envelope(raw, max_size=1 << 20)["_body"]
        home = body.get("legacy_trunk_home")
        return isinstance(home, dict) and home.get("clock_judge_offset") is True
    except Exception:
        return False


def _bundle_seals_relay_loss_wait() -> bool:
    """Whether the join bundle's run object seals ``legacy_trunk_home.outage.relay_loss_wait_s``.

    The sidecar is started before the session, so, as for ``_bundle_clock_judge_offset``, the only
    run object at hand is the join bundle's, unverified. The value only selects how this node's own
    sidecar looks for its relays after a long outage (``--recontact-relays``); every head it then
    fetches passes the full adoption checks. Missing, unreadable or not a positive integer: False.
    """
    from mesh.wire import envelope

    try:
        path = trust_dir().parent / "run-object.cbor"
        with open(path, "rb") as handle:
            raw = handle.read((1 << 20) + 1)
        body = envelope.open_envelope(raw, max_size=1 << 20)["_body"]
        home = body.get("legacy_trunk_home")
        outage = home.get("outage") if isinstance(home, dict) else None
        value = outage.get("relay_loss_wait_s") if isinstance(outage, dict) else None
        return type(value) is int and value > 0
    except Exception:
        return False


def _bundle_seals_start_relay_majority() -> bool:
    """Whether the join bundle's run object seals ``legacy_trunk_home.outage.start_relay_majority``.

    As for ``_bundle_seals_relay_loss_wait``: the sidecar is started before the session, so the only run
    object at hand is the join bundle's, unverified. The value only lets this start pass over a bootstrap
    candidate whose first contact has already failed (``_sidecar_first_contact_failed``) and go on with
    another of the candidates this supervisor was configured with; everything fetched through that one
    passes the full adoption checks, and ``_accepted_run_seals_start_relay_majority`` then requires the
    same parameter in the run object the session authenticated. Missing, unreadable or not ``True``: False.
    """
    from mesh.wire import envelope

    try:
        path = trust_dir().parent / "run-object.cbor"
        with open(path, "rb") as handle:
            raw = handle.read((1 << 20) + 1)
        body = envelope.open_envelope(raw, max_size=1 << 20)["_body"]
        home = body.get("legacy_trunk_home")
        outage = home.get("outage") if isinstance(home, dict) else None
        return isinstance(outage, dict) and outage.get("start_relay_majority") is True
    except Exception:
        return False


def _accepted_run_seals_start_relay_majority(result) -> bool:
    """True only if the run object this session authenticated seals ``outage.start_relay_majority``."""
    try:
        session = getattr(result, "_participant_session", None)
        accepted = session.keeper.current() if session is not None else None
        run_object = accepted.run_object if accepted is not None else None
        home = run_object.get("legacy_trunk_home") if isinstance(run_object, dict) else None
        outage = home.get("outage") if isinstance(home, dict) else None
        return isinstance(outage, dict) and outage.get("start_relay_majority") is True
    except Exception:
        return False


def _sidecar_first_contact_failed(sidecar, volume: Path) -> bool:
    """The sidecar of this start has EXITED because its one bootstrap candidate did not answer.

    A sidecar with no saved state dials exactly the bootstrap it was given and exits when that dial
    fails: exit code RETRY_UNAVAILABLE (89) and a last line ``{"event": "parallax_exit", "status":
    "RETRY_UNAVAILABLE", "detail": "UNREACHABLE ..."}`` (or ``HANDSHAKE_FAILED ...``); a candidate that
    accepts the connection and answers nothing ends it so after the 10 s its transport waits. Both the
    exit code and that line are required; any other exit is not this."""
    try:
        if sidecar is None or sidecar.poll() != 89:
            return False
        lines = (Path(volume) / "logs" / "pxp2p.log").read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines[-50:]):
            if '"parallax_exit"' not in line:
                continue
            doc = json.loads(line)
            return (doc.get("event") == "parallax_exit" and doc.get("status") == "RETRY_UNAVAILABLE"
                    and str(doc.get("detail", "")).startswith(("UNREACHABLE", "HANDSHAKE_FAILED")))
        return False
    except Exception:
        return False


# A first fetch answered "not now" is tried again at most this often, this long after the sidecar's exit
# was seen (sealed outage.start_relay_majority only; the boot deadline bounds the whole start as before).
FIRST_FETCH_RETRIES = 12
FIRST_FETCH_RETRY_PAUSE_S = 2.0
# What the sidecar says in its exit line when its first fetch was answered "not now" (pxp2p/src/
# parallax_node.rs: every refusal of a fetch with the status RETRY_UNAVAILABLE): the relay withheld the head
# or a part of the closure ("WITHHELD"), served a closure whose head was withheld ("closure schema"), or
# did not complete the fetch in time ("TIMEOUT"). The first two were seen with real processes.
FIRST_FETCH_NOT_NOW_DETAILS = ("WITHHELD", "closure schema", "TIMEOUT")


def _sidecar_first_fetch_unavailable(sidecar, volume: Path) -> bool:
    """The sidecar of this start has EXITED because the relay answered its first fetch with "not now".

    A sidecar with no saved state fetches the run's head closure from its bootstrap relay once. A relay
    that has no fresh head at that moment serves the closure with the head withheld; the sidecar judges
    that RETRY_UNAVAILABLE and exits: exit code 89 and a last line ``{"event": "parallax_exit", "status":
    "RETRY_UNAVAILABLE", "detail": "closure schema"}`` or ``"detail": "WITHHELD"`` (both seen with real
    processes on the shared Linux host under load, three learner starts of three: the supervisor then
    waited in its boot on the dead sidecar, which is a learner that was admitted and launched no rank).
    The exit code, the status and one of ``FIRST_FETCH_NOT_NOW_DETAILS`` are required; a candidate that
    did not answer at all is ``_sidecar_first_contact_failed``; any other exit is neither."""
    try:
        if sidecar is None or sidecar.poll() != 89:
            return False
        lines = (Path(volume) / "logs" / "pxp2p.log").read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines[-50:]):
            if '"parallax_exit"' not in line:
                continue
            doc = json.loads(line)
            return (doc.get("event") == "parallax_exit" and doc.get("status") == "RETRY_UNAVAILABLE"
                    and str(doc.get("detail", "")) in FIRST_FETCH_NOT_NOW_DETAILS)
        return False
    except Exception:
        return False


def _judged_clock(clock: ClockStatus, *, network: bool) -> ClockStatus | None:
    """Reread the clock under the sealed ``clock_judge_offset``, or None.

    None whenever the refused reading is not one that rule addresses (a
    spike-flagged or stale systemd-timesyncd sample) or the join bundle's run
    object does not carry the parameter. The file is read only after a refusal.
    """
    if clock.source != "timesyncd" or clock.error not in JUDGEABLE_TIMESYNC_ERRORS:
        return None
    if not _bundle_clock_judge_offset():
        return None
    return system_clock_status(allow_network_query=network, judge_offset=True)


def _accepted_run_seals_clock_judgement(result) -> bool:
    """True only if the run object this session authenticated has ``clock_judge_offset: true``."""
    try:
        session = getattr(result, "_participant_session", None)
        accepted = session.keeper.current() if session is not None else None
        run_object = accepted.run_object if accepted is not None else None
        home = run_object.get("legacy_trunk_home") if isinstance(run_object, dict) else None
        return isinstance(home, dict) and home.get("clock_judge_offset") is True
    except Exception:
        return False


def _clock_refusal(detail: str | None = None) -> SupervisorFailure:
    return SupervisorFailure(
        "internal",
        "INTERNAL",
        int(FirstContactStatus.INTERNAL),
        "clock is not within max_skew/2" + (f" ({detail})" if detail else ""),
    )


def _relay_majority_detail(result) -> str | None:
    """For a start judged by the majority rule (sealed outage.start_relay_majority): how many of the
    sampled relays signed, for the refusal line. None for every other boot result."""
    status = getattr(result, "relay_clock", None)
    if not isinstance(status, RelayMajorityClockStatus):
        return None
    if status.error is not None or type(status.offset_ms) not in (int, float):
        return f"relay time: {status.error}"
    return (f"relay time: signed by {status.signed} of {status.sampled} sampled relays, "
            f"offset_ms={status.offset_ms:.1f} uncertainty_ms={float(status.uncertainty_ms or 0.0):.1f}")


def _start_clock_check(clock: ClockStatus, image_class: str, boot) -> bool:
    """The clock check before the session. Refuses, passes (False) or defers (True).

    Deferred means: the outside reading is no measurement of a real offset past the bound (it did
    not answer, was late, failed, or is only too uncertain) and the boot implementation declares
    that it returns the fleet's signed time. ``_accept_boot`` then requires that relay reference
    to be within the bound. Without the declaration every refusal here is unchanged.
    """
    if image_class == "sim" or clock_within_bound(clock, 5000):
        return False
    if getattr(boot, "supplies_relay_clock", None) is True and not clock_measured_off(clock, 5000):
        return True
    raise _clock_refusal()


def _relay_clock(result) -> ClockStatus | None:
    """The boot result's relay reference, only if it is a measured relay reading."""
    status = getattr(result, "relay_clock", None)
    if (isinstance(status, ClockStatus) and status.source == RELAY_CLOCK_SOURCE
            and status.synchronized is True and status.error is None):
        return status
    return None


def _relay_clock_line(result, clock_deferred: bool) -> str:
    """One log line per accepted start: the relay reference this boot supplied, or that it supplied none."""
    relay = _relay_clock(result)
    if relay is None or type(relay.offset_ms) not in (int, float) or type(relay.uncertainty_ms) not in (int, float):
        return f"CLOCK_RELAY_REFERENCE none deferred={bool(clock_deferred)}"
    line = (f"CLOCK_RELAY_REFERENCE offset_ms={relay.offset_ms:.1f} uncertainty_ms={relay.uncertainty_ms:.1f} "
            f"deferred={bool(clock_deferred)}")
    if isinstance(relay, RelayMajorityClockStatus):
        line += f" signed={relay.signed} sampled={relay.sampled} needed={relay.needed}"
    return line


def _accept_boot(
    result: BootResult,
    token: bytes,
    config: SupervisorConfig,
    clock: ClockStatus,
    image_class: str,
    *,
    clock_judged: bool = False,
    clock_deferred: bool = False,
) -> None:
    if result.heartbeat_sink is None:
        raise ConfigError("heartbeat sink missing")
    if int(result.incarnation) < 1:
        raise ConfigError("incarnation must be >= 1")
    if not result.relay_peer_id:
        raise ConfigError("boot did not name a relay")
    if int(result.head_seq) < 0:
        raise ConfigError("head seq is negative")
    if token_in_args(token, result.rank_argv):
        raise ConfigError("rank argv contains the join token")
    for value in result.rank_env.values():
        if token_in_args(token, (value,)):
            raise ConfigError("rank env contains the join token")
    timing = resolve_timing(result.timing_ms)
    if image_class != "sim":
        # Never looser than the Stage 1 seal of 5000 ms.
        bound = min(5000, int(timing["max_skew"]))
        relay = _relay_clock(result)
        if clock_deferred:
            # The outside query gave no measurement. Only the relay reference can pass the start
            # (the boot builds it from enough distinct signers: self_check.relay_clock_status).
            if relay is None or not clock_within_bound(relay, bound):
                raise _clock_refusal(_relay_majority_detail(result))
        # else: the outside query measured the clock. Relay time is NOT consulted: a relay is trusted
        # to be available, not to tell the time, and one relay's signed time must not stop a learner
        # whose own measurement is healthy (it is still logged with the start).
        elif not clock_within_bound(clock, bound):
            raise SupervisorFailure(
                "internal",
                "INTERNAL",
                int(FirstContactStatus.INTERNAL),
                "clock is not within max_skew/2",
            )
        if clock_judged and not _accepted_run_seals_clock_judgement(result):
            # The clock passed only under the sealed rule, and the run this
            # session authenticated does not seal it. Same refusal as before.
            raise SupervisorFailure(
                "internal",
                "INTERNAL",
                int(FirstContactStatus.INTERNAL),
                "clock is not within max_skew/2",
            )
        if config.cpu:
            raise ConfigError("CPU is a sim/test execution mode only")
    if os.environ.get("PARALLAX_FAILPOINTS") == "1" and not result.run_failpoints:
        raise SupervisorFailure(
            "internal",
            "FAILPOINTS_FORBIDDEN",
            int(FirstContactStatus.INTERNAL),
            "PARALLAX_FAILPOINTS set and the run object seals failpoints false",
        )


def _reset_rank_markers(volume: Path, rank_count: int) -> None:
    """Drop progress and collective markers from a previous launch.

    [DECISION] Those files are not generation-scoped. A stale `start` line
    would trip T_coll on the next process, and a stale progress integer
    would be reported as this launch's step.
    """
    ranks = volume / "ranks"
    ranks.mkdir(parents=True, exist_ok=True)
    collective = ranks / "collective"
    if collective.exists():
        collective.unlink()
    for rank in range(rank_count):
        path = ranks / f"rank{rank}.progress"
        if path.exists():
            path.unlink()


def _refuse_handoff_secrets(argv, env, blobs) -> None:
    """Fail closed when a handoff key form is already in the rank command.

    The blobs are the key. A frame is not a reason to refuse. The message
    names the surface and not the bytes. ``rank_environment`` has already
    dropped an entry whose name or value contains a key form. This is the
    check that the argv and the remaining env did not keep a copy.

    [DECISION] A variable name is checked the same way as its value. The
    error stays ``rank env contains a handoff secret`` and does not echo
    the bytes.
    """
    forms: list[str] = []
    for blob in blobs:
        for form in secret_byte_forms(blob):
            if form not in forms:
                forms.append(form)
    if not forms:
        return
    for arg in argv:
        if any(form in arg for form in forms):
            raise ConfigError("rank argv contains a handoff secret")
    for key, value in env.items():
        if any(form in key or form in value for form in forms):
            raise ConfigError("rank env contains a handoff secret")


def _sealed_view_handoff_budget(run_object) -> int | None:
    """``legacy_trunk_home.view_handoff_budget_s`` of the accepted run object, or None.

    The run object is the one the session authenticated. Nothing else selects
    the longer wait: no environment variable, argument or file.
    """
    home = run_object.get("legacy_trunk_home") if isinstance(run_object, dict) else None
    if not isinstance(home, dict) or "view_handoff_budget_s" not in home:
        return None
    seconds = home["view_handoff_budget_s"]
    if type(seconds) is not int or not 1 <= seconds <= 600:
        raise ConfigError("sealed view_handoff_budget_s must be a whole number of seconds from 1 to 600")
    return seconds


def _note_learner_health(state: "_State", rank: int, body: dict) -> None:
    """The rank printed a ``LEARNER_HEALTH`` line: the status snapshot shows the merged last health per rank
    (``learner_health``; the key appears with the first such line, preserving static mode fields such as
    ``checkpoint_mode`` across subsequent trunk/control updates)."""
    if not isinstance(body, dict):
        return
    with state._lock:
        ranks = state._body.setdefault("learner_health", {})
        key = str(int(rank))
        prev = ranks.get(key)
        if isinstance(prev, dict):
            merged = dict(prev)
            merged.update(body)
            ranks[key] = merged
        else:
            ranks[key] = dict(body)


def _launch_ranks(**kwargs) -> None:
    """A spawn error must decide failure and wake the supervisor loop."""
    try:
        _launch_ranks_impl(**kwargs)
    except Exception as exc:
        # Exception messages can contain argv/env secrets. Preserve the type
        # and numeric OS error only, enough to distinguish missing/denied/FDs.
        detail = type(exc).__name__
        if isinstance(exc, OSError) and type(exc.errno) is int:
            detail += ' errno=' + str(exc.errno)
        kwargs['state'].add_error('RANK_FAILED: rank spawn failed: ' + detail)
        kwargs['decide']('rank', 'RANK_FAILED', int(SupervisorExit.RANK_FAILED), reason='rank spawn failed: ' + detail)


def _launch_ranks_impl(
    *,
    config: SupervisorConfig,
    rank_argv: tuple[str, ...],
    extra_env: dict[str, str],
    gpu_ids: tuple[int, ...],
    token: bytes,
    stop: threading.Event,
    rank_procs: list,
    rank_meta: list,
    log_handles: list,
    state: _State,
    decide: Callable[[str, str, int], None],
    log: _Log | None,
    procs_lock: threading.Lock,
    groups: list[RecordedGroup],
    channel: RankChannel,
    bridge=None,
    rank_secrets: tuple[bytes, ...] = (),
    cache_root: Path | None = None,
    observe_rank: Callable[[subprocess.Popen, int, int], None] | None = None,
) -> None:
    workdir = Path(config.workdir) if config.workdir is not None else config.volume
    for rank in range(int(config.rank_count)):
        if stop.is_set():
            break
        with procs_lock:
            running = list(rank_procs)
        if any(proc.poll() is not None for proc in running):
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED))
            break
        if channel.failed_ranks():
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED))
            break
        attach = channel.read_fd_for(rank)
        rpc_attach = None
        log_pipe: RankLog | None = None
        try:
            if bridge is not None:
                rpc_attach = bridge.attach(rank, attach.generation)
            if stop.is_set():
                channel.failed_spawn(attach)
                break
            cache_dir = None
            if cache_root is not None:
                cache_dir = private_rank_cache(cache_root, config.jit_cache_tag, rank, attach.generation)
                from mesh.participant import local_options as _local_options
                _jit_dir = _local_options.load(config.volume).get('jit_cache_dir')
                if _jit_dir:  # learner-local choice: keep compiled kernels across restarts
                    from .ranks import persistent_rank_cache
                    cache_dir = persistent_rank_cache(Path(_jit_dir), config.jit_cache_tag, rank)
            env = rank_environment(
                os.environ,
                rank=rank,
                rank_count=int(config.rank_count),
                volume=config.volume,
                cpu=config.cpu,
                gpu_ids=gpu_ids,
                jit_cache_tag=config.jit_cache_tag,
                extra=extra_env,
                token=token,
                secret_blobs=rank_secrets or channel.secret_blobs(),
                backend="cpu" if config.cpu else (config.backend or "cuda"),
                cache_dir=cache_dir,
            )
            env[HANDOFF_FD_ENV] = str(attach.read_fd)
            inherited = (attach.read_fd,)
            if rpc_attach is not None:
                env.update(rpc_attach.env)
                inherited += rpc_attach.fds
            if not env[HANDOFF_FD_ENV].isdecimal():
                raise ConfigError("handoff fd env is not a number")
            _refuse_handoff_secrets(rank_argv, env, rank_secrets or channel.secret_blobs())
            # stdout and stderr share one supervisor-owned pipe. The reader
            # redacts before anything reaches rankN.log. The fd is not inheritable
            # except by the dup onto the child's 1 and 2.
            env["MESH_STACK_DUMP_FILE"] = str(config.volume / "logs" / f"rank{rank}_stacks.log")
            # The rank process is exec'd cleanly and opens its own gRPC channels; clear the supervisor's
            # fork-handler disablement so only the supervisor process runs with it.
            env.pop("GRPC_ENABLE_FORK_SUPPORT", None)
            log_pipe = RankLog(
                config.volume / "logs" / f"rank{rank}.log",
                lambda: rank_secrets or channel.secret_blobs(),
                on_health=lambda body, _rank=rank: _note_learner_health(state, _rank, body),
                **_phase_says.rank_log_hooks(state, rank, log),   # operations lane: status entries, plain lines
            )
            proc = subprocess.Popen(
                list(rank_argv),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_pipe.write_fd,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(workdir),
                pass_fds=inherited,
            )
            # Record ownership before any post-spawn operation can fail.
            with procs_lock:
                rank_procs.append(proc)
                group_index = len(groups)
                groups.append(RecordedGroup(proc.pid, proc.pid, ''))
                log_handles.append(log_pipe)
            # Cancellation may win while Popen is in progress, even after
            # the supervisor's bounded launcher join. A late child is still
            # owned here and must be stopped/reaped before this thread exits.
            if stop.is_set():
                channel.failed_spawn(attach)
                log_pipe.close()
                stop_pids([proc.pid], config.sigkill_grace_s, lambda line: None,
                          groups=[groups[group_index]])
                proc.wait(timeout=max(0.1, config.sigkill_grace_s))
                return
        except Exception:
            channel.failed_spawn(attach)
            if log_pipe is not None:
                log_pipe.close()
            raise
        finally:
            # Popen duplicates pass_fds into the child. The parent must close
            # its copies on success, failure and cancellation exactly once.
            if rpc_attach is not None:
                rpc_attach.close()
        log_pipe.release_parent()
        # Record the pid before the key write. A later handoff error must
        # still be able to signal this process on the way out.
        launched_at = time.time()
        group = _capture_group(proc.pid)
        with procs_lock:
            groups[group_index] = group
            rank_meta.append(
                {
                    "rank": rank,
                    "generation": attach.generation,
                    "progress": 0,
                    "progress_mark": time.monotonic(),
                    "progress_path": config.volume / "ranks" / f"rank{rank}.progress",
                }
            )
            view_pids = [item.pid for item in rank_procs]
            view_ranks = _rank_view(rank_procs, rank_meta)
        state.update(pids=view_pids, ranks=view_ranks)
        try:
            channel.started(attach)
        except Exception:
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED))
            state.add_error("RANK_FAILED: handoff")
            break
        if observe_rank is not None:
            # The real Popen/group/generation are already recorded, and the
            # original inherited handoff succeeded. Observation failure uses
            # the original launch-failure/reap path; it cannot lose ownership
            # or move the already recorded numerical progress clock.
            observe_rank(proc, rank, attach.generation)
        if log is not None:
            try:
                log(f"launch rank={rank} at={launched_at:.6f} pid={proc.pid}")
            except OSError:
                pass
        if rank + 1 < config.rank_count and config.stagger_s > 0:
            if stop.wait(config.stagger_s):
                break


def _rank_view(rank_procs: list, rank_meta: list) -> list[dict]:
    view = []
    for proc, meta in zip(rank_procs, rank_meta):
        item = {
                "rank": meta["rank"],
                "pid": proc.pid,
                "alive": proc.poll() is None,
                "progress": meta["progress"],
            }
        if 'native' in meta:
            item['native'] = dict(meta['native'])
        view.append(item)
    return view


class _HeartbeatTimeout(TimeoutError):
    """The submit's own completion time missed the deadline.

    ``outcome`` is the worker's dict. A fatal ``DynError`` stored there after
    this exception is still delivered to the supervisor.
    """

    def __init__(self, worker: threading.Thread, outcome: dict) -> None:
        super().__init__("heartbeat submit did not return")
        self.worker = worker
        self.outcome = outcome


def _drain_lifecycle(bridge):
    from mesh.runtime.fleet_native_lifecycle import lifecycle
    return lifecycle(bridge)


def _submit_report(sink, report: HeartbeatReport, stop: threading.Event, timeout_s: float) -> bool:
    """Submit one heartbeat. False means shutdown won the race.

    On time means the worker stored ``finished_at`` at or before the deadline.
    A waiter that runs late does not accept a submit that finished late.
    """
    outcome: dict = {}

    def _run() -> None:
        try:
            sink.submit(report)
            outcome["ok"] = True
        except BaseException as exc:  # noqa: BLE001 — surfaced to the caller
            outcome["exc"] = exc
        finally:
            outcome["finished_at"] = time.monotonic()

    worker = threading.Thread(target=_run, name="parallax-heartbeat", daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout_s
    # Join in short slices so SIGTERM is noticed, and never past the deadline.
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if stop.is_set():
            return False
        worker.join(timeout=min(0.05, remaining))
    finished = outcome.get("finished_at")
    on_time = (not worker.is_alive()) and isinstance(finished, float) and finished <= deadline
    if not on_time:
        raise _HeartbeatTimeout(worker, outcome)
    if stop.is_set():
        return False
    if "exc" in outcome:
        raise outcome["exc"]
    return True


def _rank_watchdog_mark(meta, protocol):
    mark = meta['progress_mark']
    if protocol is None or protocol['generation'] != meta.get('generation', protocol['generation']):
        return mark
    if protocol['training_started_ns']:
        origin = protocol['training_started_ns']/1e9
        # Launching/observing a zero-work CPU rank after release cannot mint
        # another T_rank interval. Actual numerical advances still move the
        # original progress_mark in the ordinary loop below.
        if protocol.get('training_started_unix_ms') is not None and meta['progress'] == 0:
            return origin
        return max(mark, origin)
    if protocol['run_status'] in ('OPENING', 'GENESIS'):
        return max(mark, protocol['observed_ns']/1e9)
    return mark


def _run_loop(
    *,
    config: SupervisorConfig,
    result: BootResult,
    timing: dict[str, int],
    clock: ClockStatus,
    stop: threading.Event,
    signaled: dict,
    decide: Callable[[str, str, int], bool],
    state: _State,
    rank_procs: list,
    rank_meta: list,
    sidecar: SidecarHandle | None,
    launcher: threading.Thread,
    procs_lock: threading.Lock,
    image_class: str,
    channel: RankChannel | None = None,
    bridge=None,
    observe_rank_timeout: Callable[[RankNumericalTimeout], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> CpuDrainLifecycle | None:
    sequence = 1
    baseline_submitted = False
    next_hb = time.monotonic()
    t_hb = timing["T_hb"] / 1000.0
    _lsc = getattr(result.heartbeat_sink, "learner_session_client", None)
    if _lsc is not None:
        from mesh.control import learner_tier as _LT
        _lt_pol = _LT.optional(getattr(_lsc, "ro", None)) or {}
        _lease_s = float(_lt_pol.get("session_lease_ms", 0) or 0) / 1000.0
        _vouch_s = float(_lt_pol.get("vouch_period_ms", 0) or 0) / 1000.0
        if _lease_s > 0:
            t_hb = min(t_hb, max(1.0, _lease_s / 3.0))
        if _vouch_s > 0:
            t_hb = min(t_hb, max(1.0, _vouch_s * 0.6))
    # B3.5 / L1 D-2. The relay commits the report in its T_hb batch and
    # answers after that commit. Freshness is the sealed T_hb_max, so one
    # submit may block until T_hb_max and not longer. The due time then
    # advances by T_hb from when this attempt was due, so that wait is not
    # added on top of the interval.
    t_hb_max = timing["T_hb_max"] / 1000.0
    t_rank = timing["T_rank"] / 1000.0
    collective = config.volume / "ranks" / "collective"
    announced = False
    # Submits that missed T_hb_max. Their DynError is still applied when they finish.
    abandoned: list[tuple[threading.Thread, dict]] = []

    def drain_abandoned() -> DynError | None:
        fatal: DynError | None = None
        pending: list[tuple[threading.Thread, dict]] = []
        for worker, outcome in abandoned:
            if "finished_at" not in outcome:
                pending.append((worker, outcome))
                continue
            exc = outcome.get("exc")
            if isinstance(exc, DynError):
                state.add_error(str(exc))
                if exc.status in _FATAL_HEARTBEAT and fatal is None:
                    fatal = exc
        abandoned[:] = pending
        return fatal

    while not stop.is_set():
        departure = _drain_lifecycle(bridge)
        late_fatal = drain_abandoned()
        if departure is not None:departure.heartbeat_idle = not abandoned
        if late_fatal is not None:
            decide("join", late_fatal.status.name, int(late_fatal.status))
            return
        with procs_lock:
            procs = list(rank_procs)
            metas = list(rank_meta)
        departure = _drain_lifecycle(bridge)
        # A rank may receive its verified departure and exit between two
        # polls. Classify one sample, checking authority after observing zero.
        exit_codes = [proc.poll() for proc in procs]
        handoff_failed = channel is not None and channel.failed_ranks()
        # Cancellation can reap a just-spawned child after this iteration's
        # while check. Leave the shutdown decision to the signaled path.
        if stop.is_set():
            break
        if handoff_failed:
            reason = f"handoff failed ranks={handoff_failed}"
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason)
            state.add_error(f"RANK_FAILED: {reason}")
            return
        retired = (len(exit_codes) == int(config.rank_count) and all(code == 0 for code in exit_codes)
            and departure is not None and not launcher.is_alive() and departure.authorized_reap())
        if not retired and any(code is not None for code in exit_codes):
            exited_details = []
            for idx, code in enumerate(exit_codes):
                if code is None:
                    continue
                tail = ""
                try:
                    rlog = config.volume / "logs" / f"rank{idx}.log"
                    if rlog.is_file():
                        raw_tail = rlog.read_bytes()[-4096:].decode("utf-8", errors="replace")
                        lines = [ln.strip() for ln in raw_tail.splitlines() if ln.strip()]
                        if lines:
                            tail = f" last_log={lines[-1][:260]}"
                except OSError:
                    pass
                exited_details.append(f"rank={idx} exit_code={code}{tail}")
            reason = "; ".join(exited_details) or "rank exited unexpectedly"
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason)
            state.add_error(f"RANK_FAILED: {reason}")
            return
        if sidecar is not None and sidecar.poll() is not None:
            sc_code = sidecar.poll()
            reason = f"sidecar exited with code={sc_code}"
            decide("sidecar", "SIDECAR_EXIT", int(SupervisorExit.SIDECAR_EXIT), reason=reason)
            state.add_error(f"SIDECAR_EXIT: {reason}")
            return
        if retired:
            # Only a winning natural departure with a healthy transport can
            # authorize the donor's exit signature after session teardown.
            status_field = 'native_departure' if getattr(departure, 'inc', None) is not None else 'cpu_departure'
            state.update(**{status_field: dict(revoke_id=departure.verified['revoke_id'],
                observer_pid=departure.verified['observer_pid'])}, phase='draining')
            if decide('shutdown','OK',0) and not signaled['hit']:
                return departure
            return None
        now = time.monotonic()
        for rank_index, meta in enumerate(metas):
            native = (bridge.native_snapshot() if bridge is not None
                      and callable(getattr(bridge, 'native_snapshot', None)) else None)
            if native is not None and (meta.get('rank', rank_index) != 0 or
                    native['generation'] != meta.get('generation', native['generation'])):
                native = None
            if native is not None:
                meta['native'] = native
                if not native['healthy']:
                    reason = f"native backend reported unhealthy (rank={meta.get('rank', rank_index)} steps={native.get('steps')})"
                    decide('rank', 'RANK_FAILED', int(SupervisorExit.RANK_FAILED), reason=reason)
                    state.add_error(f'RANK_FAILED: {reason}')
                    return
            # Opening has real control work and no authorized optimizer work
            # (B3.5.4). Its watchdog observes completed original MAC requests;
            # numerical progress and heartbeat counters remain unchanged.
            protocol = (bridge.opening_progress() if bridge is not None
                and callable(getattr(bridge,'opening_progress',None)) else None)
            # v2 native progress comes only from this generation's authenticated
            # duplex. A stale disk marker cannot keep a stalled rank alive.
            # Once the supervisor itself observes committed TRAINING and the
            # rank reports healthy training_ready after baseline heartbeat 1,
            # advance the liveness counter by 1 so R1 can grant training_entitled
            # before the first optimizer step and grant issuance.
            if config.policy_version == 2 and not config.cpu:
                if (
                    baseline_submitted
                    and native is not None
                    and native['healthy']
                    and native.get('phase') == 'training_ready'
                    and protocol is not None
                    and protocol.get('run_status') == 'TRAINING'
                    and not meta.get('training_ready_offset')
                ):
                    meta['training_ready_offset'] = 1
                    next_hb = min(next_hb, now)
                latest = (
                    int(native['steps']) + int(meta.get('training_ready_offset', 0))
                    if native is not None else None
                )
            else:
                latest = _read_progress(meta['progress_path'])
            if latest is not None and latest > meta["progress"]:
                meta["progress"] = latest
                meta["progress_mark"] = now
            mark = _rank_watchdog_mark(meta, protocol)
            if (config.cpu and log is not None and (meta['progress'] > 0 or
                    protocol is not None and protocol['training_started_ns'])
                    and meta.get('logged_watchdog_mark') != mark):
                log(f"rank watchdog pid={procs[rank_index].pid} progress={meta['progress']} "
                    f"mark_ns={int(mark * 1e9)} timeout_ms={timing['T_rank']}")
                meta['logged_watchdog_mark'] = mark
            if now - mark > t_rank:
                reason = f"T_rank exceeded (rank={meta['rank']} progress={meta['progress']} elapsed_s={now - mark:.1f} limit_s={t_rank:.1f})"
                won = decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason)
                state.add_error(f"RANK_FAILED: {reason}")
                if won is True and observe_rank_timeout is not None:
                    observed = object.__new__(RankNumericalTimeout)
                    for key, value in dict(proc=procs[rank_index], rank=meta['rank'],
                            generation=meta['generation'], progress=meta['progress'],
                            progress_mark_ns=int(mark*1e9), observed_ns=int(now*1e9),
                            timeout_ms=timing['T_rank']).items():
                        object.__setattr__(observed, key, value)
                    # The decision already cancelled the original run. An
                    # observation failure cannot replace it or prevent reap.
                    try: observe_rank_timeout(observed)
                    except Exception:
                        state.add_error('numerical watchdog observation failed')
                return
        if _collective_overrun(collective, timing["T_coll"]):
            reason = f"T_coll exceeded (limit_ms={timing['T_coll']})"
            decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason)
            state.add_error(f"RANK_FAILED: {reason}")
            return
        if not launcher.is_alive():
            with procs_lock:
                procs = list(rank_procs)
                metas = list(rank_meta)
            if len(procs) != int(config.rank_count):
                if not stop.is_set():
                    reason = f"launcher exited with {len(procs)}/{config.rank_count} ranks"
                    decide("rank", "RANK_FAILED", int(SupervisorExit.RANK_FAILED), reason=reason)
                    state.add_error(f"RANK_FAILED: {reason}")
                return
            if not announced:
                announced = True
                state.update(
                    phase="running",
                    pids=[proc.pid for proc in procs],
                    ranks=_rank_view(procs, metas),
                )
        if now >= next_hb and not (departure is not None and departure.awaiting_departure()):
            progress_list = [0] * int(config.rank_count)
            for meta in metas:
                progress_list[int(meta["rank"])] = int(meta["progress"])
            progress = tuple(progress_list)
            report = HeartbeatReport(
                v=1,
                run_genesis_id=result.run_genesis_id,
                run_id=result.run_id,
                lineage_id=result.lineage_id,
                participant_id=result.participant_id,
                incarnation=int(result.incarnation),
                sequence=sequence,
                time_unix_ms=_now_ms(clock, image_class == "sim"),
                rank_progress=progress,
            )
            submitted = False
            try:
                with departure.heartbeat_lock if departure is not None else nullcontext():
                    if departure is not None and departure.awaiting_departure():continue
                    if departure is not None:departure.heartbeat_idle=False
                    submitted = _submit_report(result.heartbeat_sink, report, stop, t_hb_max)
                    # A newer reply resolves only this submission. Earlier
                    # timed-out workers remain original in-flight R1 work;
                    # retirement must wait until drain_abandoned sees them
                    # finish and applies any original fatal refusal.
                    if departure is not None:departure.heartbeat_idle=not abandoned
            except DynError as exc:
                state.add_error(str(exc))
                if stop.is_set():
                    break
                if exc.status in _FATAL_HEARTBEAT:
                    decide("join", exc.status.name, int(exc.status))
                    return
            except TimeoutError as exc:
                state.add_error(str(exc))
                if isinstance(exc, _HeartbeatTimeout):
                    abandoned.append((exc.worker, exc.outcome))
            late_fatal = drain_abandoned()
            if late_fatal is not None:
                if stop.is_set():
                    break
                decide("join", late_fatal.status.name, int(late_fatal.status))
                return
            if submitted:
                baseline_submitted = True
                state.update(
                    last_heartbeat={
                        "sequence": sequence,
                        "time_unix_ms": report.time_unix_ms,
                        "rank_progress": list(progress),
                        "status_name": "OK",
                    }
                )
            if stop.is_set():
                break
            sequence += 1
            next_hb += t_hb
        state.update(ranks=_rank_view(procs, metas), pids=[proc.pid for proc in procs])
        stop.wait(0.05)
    if signaled["hit"]:
        decide("shutdown", "OK", 0)
