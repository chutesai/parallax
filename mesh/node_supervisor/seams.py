"""Seams the supervisor calls and does not implement.

Package B owns the node key (``mesh.identity.keys.NodeIdentity.start``),
launch-generation increment, and JoinToken loading
(``mesh.identity.credentials.load_token``). Package L1 owns discovery, head
acceptance, relay selection, Join, and heartbeat signatures. This module is
the call shape those packages implement.
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from mesh.node_supervisor.benchmark import EvidenceBinding, Progress, ResidencyCapture

from mesh.node_supervisor.status_codes import ConfigError, FirstContactError, FirstContactStatus

# [DECISION] Redaction length floor. Patterns shorter than this are not
# matched. The value is 8, and 8 <= 32. The only handoff secret is the
# 32-byte key, so it clears this floor. A shorter needle would blank ordinary
# log text. Rank-log byte patterns and the UTF-8 text form both use this floor.
REDACTION_MIN_BYTES = 8

# B3.4.5 / B7.2 / ruling C3. Units are milliseconds.
DEFAULT_TIMING_MS: dict[str, int] = {
    "T_hb": 5000,
    "T_hb_max": 15000,
    "T_rank": 180000,
    "T_coll": 240000,
    "session_ttl": 360000,
    "T_reconnect": 30000,
    "T_seal": 300000,
    "T_ready": 600000,
    "T_stale": 60000,
    "max_skew": 5000,
    "T_observe": 120000,
    "T_open_max": 1800000,
}

_PEER_ID = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{8,}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class NodeIdentity(Protocol):
    """Opened node key from ``mesh.identity.keys.NodeIdentity.start``.

    ``volume/node.key`` is the C-RC2-20 libp2p protobuf Ed25519 keypair
    (``08 01 12 40 || seed || public``, 68 bytes, mode 0600). It is not a
    raw 32-byte seed. ``node_pubkey`` is the raw 32-byte public key taken
    from that protobuf (the field name is ``node_pubkey``, not
    ``public_key``). ``peer_id`` is the 38-byte value
    ``mesh.wire.ids.peer_id(node_pubkey)``.

    ``launch_generation`` is the process-start counter ``start`` increments
    once and stores as canonical decimal text. ``launch_nonce`` is 16 bytes,
    kept in memory only. That counter is not ``join_sequence_floor``.

    ``join_sequence_floor(run_genesis_id)`` is B's Join RPC sequence floor
    in ``join.seq`` (B3.5.3). It is a different counter from
    ``launch_generation``. It is not B3.5.2 ``expected_participant_floor``.
    The participant floor is the boot seam's own record.
    """

    peer_id: bytes
    node_pubkey: bytes
    launch_generation: int
    launch_nonce: bytes


class IdentityOpener(Protocol):
    def open(self, volume: Path) -> NodeIdentity:
        """``mesh.identity.keys.NodeIdentity.start(volume)`` (B2.5.1).

        That call increments ``launch_generation`` once and mints a 16-byte
        ``launch_nonce``. It does not advance ``join_sequence_floor``.
        ``SeqStateLost`` from B is ``SEQ_STATE_LOST``. Do not advertise
        seq 1 and do not reuse a generation in that case.
        """


@dataclass(frozen=True)
class HeartbeatReport:
    """Unsigned heartbeat body (B3.5). The sink signs with the node key."""

    v: int
    run_genesis_id: str
    run_id: str
    lineage_id: str
    participant_id: str
    incarnation: int
    sequence: int
    time_unix_ms: int
    rank_progress: tuple[int, ...]


class HeartbeatSink(Protocol):
    def submit(self, report: HeartbeatReport) -> None:
        """Sign ``report`` (domain ``heartbeat``) and submit it to the relay.

        Package B has no heartbeat submitter. The boot seam owns the signature.
        """


@dataclass(frozen=True)
class TargetPolicy:
    """Launch projection; authority comes from the accepted run and Join.

    A CLI instance is only a request. The supervisor derives the launch copy
    after participant boot, before selecting or attaching a native backend.
    """

    version: int
    capacity_class: str | None
    backend: str
    rank_count: int
    accelerator_count: int


def validate_target_policy(policy: TargetPolicy) -> TargetPolicy:
    if not isinstance(policy, TargetPolicy) or any(
        type(value) is not int
        for value in (policy.version, policy.rank_count, policy.accelerator_count)
    ):
        raise ConfigError("target policy counters must be integers")
    if policy.version == 1:
        if policy != TargetPolicy(1, None, "cuda", 8, 8):
            raise ConfigError("v1 Stage 1 seals eight CUDA ranks and accelerators")
    elif policy.version == 2:
        if type(policy.capacity_class) is not str or type(policy.backend) is not str:
            raise ConfigError("target class/backend must be strings")
        backend = {"spark-gb10-128": "cuda", "m5max-128": "mlx-metal"}.get(policy.capacity_class)
        if backend is None or policy.backend != backend:
            raise ConfigError("unknown capacity class or class/backend mismatch")
        if policy.rank_count != 1 or policy.accelerator_count != 1:
            raise ConfigError("v2 target policy requires one rank and one accelerator")
    else:
        raise ConfigError("unknown target policy version")
    return policy


@dataclass(frozen=True)
class BenchmarkCapture:
    """Backend callbacks for one bound recorded CPU/sim measurement.

    Counters are productive tokens/monotonic ns, not the watchdog step file.
    Residency must cover the full replica in one disjoint UMA budget.
    """

    binding: "EvidenceBinding"
    progress: Callable[[], "Progress"]
    residency: Callable[[], "ResidencyCapture"]
    microbatch_tokens: int
    accumulation: int
    owner_result: str = "unknown"
    owner_blocks: int = 0


@dataclass(frozen=True)
class BackendLaunch:
    """Attached command and lazy producers; carries no node signing key."""

    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    read_native_report: Callable[[], dict] | None = field(default=None, repr=False)
    benchmark: BenchmarkCapture | None = field(default=None, repr=False)


class BackendSelector(Protocol):
    def __call__(self, policy: TargetPolicy, result: "BootResult") -> BackendLaunch:
        """Select the attached learner command after authenticated boot."""


@dataclass(frozen=True)
class SelfCheckReport:
    mode: str
    gpus: tuple[dict[str, str], ...]
    disk_free_bytes: int
    clock_offset_ms: float | None
    clock_synchronized: bool
    package_digest: bytes
    image_class: str
    clock_source: str = "unavailable"
    clock_error: str | None = None
    native_hardware: dict = field(default_factory=dict)
    # The outside measurement's own uncertainty (None: the source states none). With it the boot can tell,
    # by the supervisor's own rule, that the outside query gave no usable measurement.
    clock_uncertainty_ms: float | None = None


class RankChannelSender(Protocol):
    """Supervisor write side of the rank handoff. L1 calls ``send`` only."""

    def send(self, frame: bytes) -> None:
        """Frame one live rank pipe. The supervisor frames it and keeps the last one.

        ``frame`` must be at least 32 bytes. A shorter frame raises
        ``ConfigError`` and is not delivered. A frame is not a secret. The
        only confidential value on this channel is the 32-byte handoff key,
        which is written ahead of every frame and is not passed to ``send``.
        """


@dataclass(repr=False)
class BootContext:
    bootstrap: str
    token: bytes
    identity: NodeIdentity
    package_digest: bytes
    package_digest_oci: str
    rank_count: int
    volume: Path
    self_check: SelfCheckReport
    capacity: dict[str, str]
    sidecar_ctl: str
    failpoints_requested: bool
    # Set when SIGTERM arrives or the supervisor's boot deadline is reached.
    # ``deadline_monotonic`` is ``time.monotonic()`` at the last instant boot may run.
    cancel: threading.Event
    deadline_monotonic: float
    # 32 bytes from ``secrets.token_bytes``. In memory only. Never logged.
    # This is the only handoff secret. Frames on rank_channel are not.
    handoff_key: bytes
    # Writes framed bytes to live rank pipes. A frame shorter than 32 bytes
    # is refused. Ranks inherit the read ends. Frames are not redacted.
    rank_channel: RankChannelSender
    # Local request only. Boot must compare to authenticated policy, never
    # use this or capacity/self_check as authority for owner eligibility.
    target_policy: TargetPolicy | None = None

    def __repr__(self) -> str:
        key = self.handoff_key
        key_len = len(key) if isinstance(key, (bytes, bytearray)) else 0
        return (
            f"BootContext(rank_count={self.rank_count}, volume={self.volume!r}, "
            f"handoff_key_len={key_len})"
        )


@dataclass
class BootResult:
    relay_peer_id: str
    head_seq: int
    head_cid: str
    participant_id: str
    incarnation: int
    run_id: str
    run_genesis_id: str
    lineage_id: str
    rank_argv: tuple[str, ...] = ()
    rank_env: dict[str, str] = field(default_factory=dict)
    timing_ms: dict[str, int] | None = None
    heartbeat_sink: HeartbeatSink | None = None
    single_operator: bool = False
    run_failpoints: bool = False
    # self_check.relay_clock_status(...) over signed fleet times of this boot, or None.
    relay_clock: object | None = None


class ParticipantBoot(Protocol):
    def boot(self, ctx: BootContext) -> BootResult:
        """Discovery, head acceptance, relay selection, Join. Does not launch ranks.

        Must return or raise promptly when ``ctx.cancel`` is set or
        ``time.monotonic()`` reaches ``ctx.deadline_monotonic``. The supervisor
        runs this call on a worker thread and waits only until the call
        finishes, SIGTERM sets ``cancel``, or the deadline passes. It then
        stops the sidecar within the SIGKILL grace whether or not this call
        has returned.

        Raise mesh.wire.status.DynError on Join refusal (exactly one DynStatus).
        Raise FirstContactError for a B4.5 bootstrap failure.
        """


@dataclass(frozen=True)
class SidecarLaunch:
    argv: tuple[str, ...]
    env: dict[str, str]
    ctl_host: str
    ctl_port: int


class SidecarStarter(Protocol):
    def start(self, launch: SidecarLaunch) -> "SidecarHandle":
        """Start pxp2p. The returned pid is the exact process to signal later."""


class SidecarHandle:
    def __init__(self, proc, ctl_host: str, ctl_port: int, log_file=None):
        self.proc = proc
        self.pid = int(proc.pid)
        self.ctl_host = ctl_host
        self.ctl_port = int(ctl_port)
        self.log_file = log_file

    def poll(self) -> int | None:
        return self.proc.poll()

    def close_log(self) -> None:
        handle = self.log_file
        self.log_file = None
        if handle is None:
            return
        try:
            handle.close()
        except OSError:
            return


def parse_bootstrap(value: str) -> str:
    """One /ip4|/ip6/<addr>/tcp/<port>/p2p/<PeerId>. No second host (AT-2)."""
    parts = value.split("/")
    if len(parts) != 7 or parts[0] != "" or parts[1] not in {"ip4", "ip6"}:
        raise ConfigError(
            "bootstrap must be one multiaddr /ip4|ip6/<addr>/tcp/<port>/p2p/<PeerId>"
        )
    if parts[3] != "tcp" or parts[5] != "p2p" or not _PEER_ID.fullmatch(parts[6]):
        raise ConfigError(
            "bootstrap must be one multiaddr /ip4|ip6/<addr>/tcp/<port>/p2p/<PeerId>"
        )
    try:
        port = int(parts[4])
    except ValueError as exc:
        raise ConfigError("bootstrap tcp port is not an integer") from exc
    if not 1 <= port <= 65535:
        raise ConfigError("bootstrap tcp port is out of range")
    try:
        ipaddress.ip_address(parts[2])
    except ValueError as exc:
        raise ConfigError("bootstrap address is not an IP") from exc
    return value


def select_bootstrap(
    primary: str,
    fallbacks: Sequence[str] = (),
    *,
    probe_timeout_s: float = 1.5,
) -> str:
    """Choose the first TCP-reachable bootstrap multiaddr from ``[primary, *fallbacks]``.

    Validates every candidate via ``parse_bootstrap`` fail-closed. If ``fallbacks``
    is empty or ``MESH_MULTI_BOOTSTRAP=0``, returns ``primary`` without probing.
    """
    import socket as _socket

    candidates = [parse_bootstrap(primary)]
    for fb in fallbacks:
        if fb and fb not in candidates:
            candidates.append(parse_bootstrap(fb))
    if len(candidates) <= 1 or os.environ.get("MESH_MULTI_BOOTSTRAP", "1").strip().lower() in ("0", "false", "no"):
        return candidates[0]
    for cand in candidates:
        parts = cand.split("/")
        host, port = parts[2], int(parts[4])
        try:
            with _socket.create_connection((host, port), timeout=max(0.1, float(probe_timeout_s))):
                return cand
        except OSError:
            continue
    return candidates[0]


def parse_package_digest(value: str) -> tuple[str, bytes]:
    """OCI manifest digest (B6.2): sha256 of the manifest bytes, 32 raw bytes."""
    text = value.strip().lower()
    if text.startswith("sha256:"):
        hex_part = text[7:]
    else:
        hex_part = text
    if not _HEX64.fullmatch(hex_part):
        raise ConfigError("package digest must be SHA-256 (64 hex chars, optional sha256: prefix)")
    return "sha256:" + hex_part, bytes.fromhex(hex_part)


def resolve_timing(override: Mapping[str, int] | None) -> dict[str, int]:
    """Merge a run-object timing map onto the C3 seal and check B3.4.5."""
    timing = dict(DEFAULT_TIMING_MS)
    if override:
        for key, value in override.items():
            if key not in timing:
                raise ConfigError(f"unknown timing key {key}")
            try:
                parsed = int(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"timing {key} is not an integer") from exc
            if parsed < 0:
                raise ConfigError(f"timing {key} is negative")
            timing[key] = parsed
    ordered = (
        timing["T_hb"] < timing["T_hb_max"]
        < timing["T_rank"]
        <= timing["T_coll"]
        < timing["session_ttl"] - timing["T_reconnect"]
    )
    if not ordered:
        raise ConfigError(
            "timing violates T_hb < T_hb_max < T_rank <= T_coll < session_ttl - T_reconnect"
        )
    return timing


def guard_seq_state(volume: Path) -> None:
    """B2.5.1 / C-RC2-23. A key file missing seq state exits SEQ_STATE_LOST.

    Package B persists ``launch_generation`` as canonical decimal text and
    the sequence files ``node.seq`` and ``join.seq`` (CBOR). This counter
    is the process-start generation, not ``join_sequence_floor`` and not
    the participant floor. This does not parse ``node.key`` or those CBOR
    bodies, and it does not create or increment them. The key file itself
    is the C-RC2-20 protobuf keypair.
    A missing ``node.key`` is the first start and is left to ``NodeIdentity.start``.
    A symlink ``node.key`` is CONFIG. ``Path.is_file`` would follow it and
    report missing seq state as ``SEQ_STATE_LOST`` before ``O_NOFOLLOW``.
    Generation 0 is the offline provisioned volume. It is accepted only when
    B's ``NodeIdentity.start`` would increment it. Every later generation
    stays the shallow presence check; start still fail-closes on the bytes.

    [DECISION] Those two filenames are the ones ``NodeIdentity.start`` reads.
    A text file named ``peer_seq`` is not sequence state.
    """
    key = volume / "node.key"
    # [DECISION] Path.is_file follows a symlink. A link to a regular file with
    # no seq state would be SEQ_STATE_LOST before NodeIdentity.start's
    # O_NOFOLLOW refusal. The symlink is CONFIG, same as the opener.
    if key.is_symlink():
        raise ConfigError("node.key is missing or is not a regular file")
    if not key.is_file():
        return
    generation = _require_text_counter(volume / "launch_generation")
    for name in ("node.seq", "join.seq"):
        path = volume / name
        if not path.is_file():
            raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, f"missing {name}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise FirstContactError(
                FirstContactStatus.SEQ_STATE_LOST, f"unreadable {name}"
            ) from exc
        if not data:
            raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, f"invalid {name}")
    if generation == 0:
        _require_provisioned_generation_zero(volume)


def _require_text_counter(path: Path) -> int:
    """Canonical decimal text. 0 is returned, not accepted, until B agrees."""
    name = path.name
    if not path.is_file():
        raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, f"missing {name}")
    try:
        text = path.read_text(encoding="utf-8").strip()
        value = int(text, 10)
    except (OSError, ValueError) as exc:
        raise FirstContactError(
            FirstContactStatus.SEQ_STATE_LOST, f"unreadable {name}"
        ) from exc
    if value < 0 or str(value) != text:
        raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, f"invalid {name}")
    return value


def _require_provisioned_generation_zero(volume: Path) -> None:
    """C-RC2-23. Generation 0 stands only when ``NodeIdentity.start`` would advance it.

    ``start`` persists ``previous + 1``. There is no public read-only entry
    point, so the question is answered by calling ``start`` on a private
    copy of the four identity files. This volume is not modified, and this
    function does not decode ``node.key`` or parse ``node.seq`` / ``join.seq``.

    [DECISION] The copy is removed before return. Its directory is 0700 and
    each file is 0600, so the question is the bytes B persists. Key mode on
    the real volume stays the opener's CONFIG check. A start that returns a
    generation other than 1, or replaces ``node.key``, is ``SEQ_STATE_LOST``.
    """
    import os
    import tempfile

    from mesh.identity.keys import NodeIdentity as BIdentity
    from mesh.identity.keys import SeqStateLost

    names = ("node.key", "node.seq", "launch_generation", "join.seq")
    blobs: dict[str, bytes] = {}
    for name in names:
        try:
            blobs[name] = (volume / name).read_bytes()
        except OSError as exc:
            raise FirstContactError(
                FirstContactStatus.SEQ_STATE_LOST, f"unreadable {name}"
            ) from exc
    with tempfile.TemporaryDirectory(prefix="parallax-seq-") as tmp:
        probe = Path(tmp)
        os.chmod(probe, 0o700)
        for name in names:
            fd = os.open(
                probe / name,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
            )
            try:
                view = memoryview(blobs[name])
                while view:
                    wrote = os.write(fd, view)
                    if wrote <= 0:
                        raise OSError(f"short write of {name}")
                    view = view[wrote:]
                # os.open applies umask. start requires exactly 0600.
                os.fchmod(fd, 0o600)
                os.fsync(fd)
            finally:
                os.close(fd)
        try:
            opened = BIdentity.start(probe)
        except SeqStateLost:
            raise FirstContactError(
                FirstContactStatus.SEQ_STATE_LOST, "invalid launch_generation"
            ) from None
        if (
            int(opened.launch_generation) != 1
            or (probe / "node.key").read_bytes() != blobs["node.key"]
        ):
            raise FirstContactError(
                FirstContactStatus.SEQ_STATE_LOST, "invalid launch_generation"
            )


def load_join_token(
    environ: Mapping[str, str],
    volume: Path,
    token_file: Path | None,
) -> bytes:
    """B2.1.3. Signed JoinToken envelope from package B. Never argv.

    Calls ``mesh.identity.credentials.load_token(*, env, mounted_file) -> bytes``.
    ``PARALLAX_JOIN_TOKEN`` is strict standard base64 of the envelope.
    ``mounted_file``, or ``PARALLAX_JOIN_TOKEN_FILE`` inside ``env``, is the
    raw envelope. Exactly one source. B raises ``DynError`` (one DynStatus).

    [DECISION] ``volume`` is not a credential source. B has no volume argument
    and does not read ``{volume}/join.token``. A default path would be a
    second source, which B rejects.
    """
    # Not consulted. Present so the supervisor keeps one call shape.
    del volume
    from mesh.identity.credentials import load_token

    return load_token(env=environ, mounted_file=token_file)


def token_texts(token: bytes | str) -> tuple[str, ...]:
    """Text forms of a JoinToken envelope that must not appear in argv, env, or logs.

    The envelope is bytes. ``PARALLAX_JOIN_TOKEN`` is its standard base64
    (B's encoding, padding included). A utf-8 decoding of those bytes is a
    text form when the bytes happen to be text. ``repr(raw)`` is a form for
    a bytes input and for a base64 string after it decodes: an f-string of
    the envelope prints that reversible representation. A ``str`` argument
    is the env value and is secret itself.

    [DECISION] URL-safe base64 and padding-stripped base64 are not forms.
    B accepts only standard base64 (``validate=True``).
    """
    forms: list[str] = []

    def add(value: str) -> None:
        if value and value not in forms:
            forms.append(value)

    if isinstance(token, str):
        add(token)
        try:
            raw = base64.b64decode(token, validate=True)
        except (ValueError, binascii.Error):
            raw = b""
    else:
        raw = bytes(token)
        if raw:
            add(base64.b64encode(raw).decode("ascii"))
    if raw:
        try:
            add(raw.decode("utf-8"))
        except UnicodeDecodeError:
            pass
        add(repr(raw))
    return tuple(forms)


def secret_byte_forms(blob: bytes) -> tuple[str, ...]:
    """Text forms of an in-memory secret that must not show up in logs or env.

    Standard base64, lowercase hex, and ``repr`` of the raw bytes. A UTF-8
    decoding is included only when the raw secret is at least
    ``REDACTION_MIN_BYTES`` (8). That floor is <= 32. The handoff key is
    exactly 32 bytes, so its text form clears the floor. A frame is not a
    secret and is not passed here by the channel. A shorter text needle is
    not a form, because it would redact ordinary words out of a log line.
    The floor is the byte length: four non-ASCII characters can already be
    eight bytes, and that text is the secret. Encoded forms are still added
    when the raw secret is shorter; the rank log then keeps only those
    encodings that are themselves at least ``REDACTION_MIN_BYTES``.

    [DECISION] URL-safe and padding-stripped base64 are not forms, matching
    the join-token rule. Hex is included because a 32-byte key is commonly
    printed that way.
    """
    if isinstance(blob, bool) or not isinstance(blob, (bytes, bytearray)) or not blob:
        return ()
    raw = bytes(blob)
    forms: list[str] = []

    def add(value: str) -> None:
        if value and value not in forms:
            forms.append(value)

    add(base64.b64encode(raw).decode("ascii"))
    add(raw.hex())
    add(repr(raw))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    # [DECISION] Byte length, not character length. ``("é" * 4).encode()``
    # is 8 bytes and 4 characters. Character length left that text in argv,
    # env, and status.
    if len(raw) >= REDACTION_MIN_BYTES and text:
        add(text)
    return tuple(forms)


def redact_forms(forms: tuple[str, ...] | list[str], text: str) -> str:
    """Replace each form with ``[redacted]``, longest first."""
    for form in sorted((form for form in forms if form), key=len, reverse=True):
        text = text.replace(form, "[redacted]")
    return text


def redact_secret(token: bytes | str, text: str) -> str:
    """Replace every text form of ``token`` with ``[redacted]``."""
    return redact_forms(list(token_texts(token)), text)


def token_in_args(token: bytes | str, args: tuple[str, ...] | list[str]) -> bool:
    """True when any text form of the envelope is a substring of an argument."""
    forms = token_texts(token)
    if not forms:
        return False
    return any(form in arg for form in forms for arg in args)
