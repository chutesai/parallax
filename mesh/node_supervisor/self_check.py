"""GPU/CPU, disk, and clock self-check (B7.5, §2.10).

[DECISION] A prod image requires a measured NTP offset. Unknown or worse
than max_skew/2 is INTERNAL. A sim image may inject PARALLAX_CLOCK_OFFSET_MS
and does not require NTP. Prod ignores that variable. chrony and ntpq stay
first. Linux systemd-timesyncd and Mac sntp are measured sources. A boolean
timedatectl flag is not an offset.

[DECISION] The sealed run parameter ``legacy_trunk_home.clock_judge_offset``
(``judge_offset=True`` here) changes one rule and adds one fallback for the
systemd-timesyncd source. Without it nothing above changes. With it a sample
the time service flagged as a spike is not refused for the flag: its own
offset plus uncertainty is judged against the bound like any other sample,
and every other refusal of that sample stands. A stale sample, or a flagged
one whose numbers give no uncertainty, is replaced by one direct query of a
time server (the time service's own server first), which is judged the same
way. No measurement against the relays exists before the session, so none is
used or claimed. Nothing here sets the clock.

[DECISION] The outside time query is not the reference when the fleet's own
signed time can be had. A boot implementation that declares
``supplies_relay_clock`` returns, with its result, a ``relay_clock`` built by
``relay_clock_status`` from wall times the fleet signed in replies to this
host. Then an outside query that did not answer, answered late or is only too
uncertain no longer refuses before the session: the start is judged after the
session on the relay reference, by the same bound and the same refusal. An
outside query that measured a real offset past the bound refuses as before. A
boot that declares nothing, or returns no relay reference, leaves every
refusal as it was.

[DECISION] The relay reference is used ONLY when the outside query gave no
measurement. A relay is trusted to be available, not to tell the time: one
compromised or misconfigured relay must neither stop a learner whose own
measurement is healthy nor pass a learner whose clock is off. So a healthy
outside measurement is never overridden by relay time, and where the
reference comes from relays' own signatures (the session open's vouch) it is
the median over at least three DISTINCT relays, or over every relay of the
accepted relay set when the run has fewer than three (``signers_required`` of
``relay_clock_status``); fewer signers are no reference. The time in this
boot's own join certificate is signed with the run's control-service key,
the key every acceptance of that boot rests on already, and stands alone.
"""

from __future__ import annotations

import os
import math
import time
import ipaddress
import platform
import shutil
import socket
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from mesh.node_supervisor.status_codes import ConfigError


@dataclass(frozen=True)
class ClockStatus:
    offset_ms: float | None
    synchronized: bool
    source: str
    error: str | None = None
    uncertainty_ms: float | None = None


# Sources whose admission needs a positive uncertainty, not only a point offset.
_UNCERTAINTY_SOURCES = frozenset({"timesyncd", "sntp", "relay"})
MEASURED_CLOCK_SOURCES = frozenset({"chrony", "ntpq", "timesyncd", "sntp"})
# Query only. -s/-S would step the clock; this lane installs and sets nothing.
_SNTP_ARGV = ("/usr/bin/sntp", "-t", "2", "time.apple.com")
_SNTP_FALLBACK_SERVERS = ("time.apple.com", "time.cloudflare.com", "pool.ntp.org")
_TIMESYNC_SIGNATURE = "(uuuuittayttttbtt)"
_TIMESYNC_AGE_GRACE_US = 5_000_000
_TIMESYNC_SPIKE_ERROR = "ignored sample is not a measurement"
_TIMESYNC_STALE_ERROR = "stale sample"
# Refusals of a default reading that ``judge_offset`` can change. Any other is final.
JUDGEABLE_TIMESYNC_ERRORS = frozenset({_TIMESYNC_SPIKE_ERROR, _TIMESYNC_STALE_ERROR})
_NTP_UNIX_EPOCH_S = 2208988800
_BUSCTL_ARGS = (
    "org.freedesktop.timesync1",
    "/org/freedesktop/timesync1",
    "org.freedesktop.timesync1.Manager",
)


_CLOCK_EXEC = '''import errno,os,signal,sys
try:
    for name in os.listdir('/dev/fd'):
        fd=int(name)
        if fd>2:
            try:os.close(fd)
            except OSError as exc:
                if exc.errno!=errno.EBADF:raise
    for name in ('SIGPIPE','SIGXFZ','SIGXFSZ'):
        sig=getattr(signal,name,None)
        if sig is not None:signal.signal(sig,signal.SIG_DFL)
    os.execvpe(sys.argv[1],sys.argv[1:],os.environ)
except OSError:
    os._exit(127)
'''


def _clock_output(argv):
    """Run the original sensor in the same child PID without parent fork hooks.

    The fresh stdlib interpreter closes extra FDs before exec. check_output
    owns/reaps that child under the original five-second command timeout;
    exec failure supplies no measurement, like any failed sensor command.
    """
    return subprocess.check_output([sys.executable,'-I','-S','-c',_CLOCK_EXEC,*argv],
        text=True,timeout=5,close_fds=False)


@dataclass(frozen=True)
class GpuInfo:
    index: str
    name: str
    memory: str


def read_gpus() -> tuple[GpuInfo, ...]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError("nvidia-smi not found") from exc
    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        gpus.append(GpuInfo(index=parts[0], name=parts[1], memory=parts[2]))
    return tuple(gpus)


def disk_free_bytes(volume: Path) -> int:
    return int(shutil.disk_usage(volume).free)


def system_clock_status(*, allow_network_query: bool = True, judge_offset: bool = False) -> ClockStatus:
    """Observe local time services, optionally querying the external SNTP peer.

    Omitting that query supplies no synchronization evidence. Unavailable or
    invalid local measurements retain their original unqualified status.
    ``judge_offset`` is the sealed ``clock_judge_offset`` (module docstring).
    """
    if type(allow_network_query) is not bool:
        raise ValueError('allow_network_query must be a boolean')
    if type(judge_offset) is not bool:
        raise ValueError('judge_offset must be a boolean')
    errors = []
    chrony = _chrony_offset()
    if chrony is not None:
        return chrony  # Never override an available source's explicit loss of sync.
    ntpq = _ntpq_offset()
    if ntpq is not None and ntpq.error is None and ntpq.synchronized:
        return ntpq
    if ntpq is not None:
        errors.append("ntpq: " + (ntpq.error or "unsynchronized"))
    # An invalid selected peer remains a refusal. A boolean fallback can
    # explain the host state, but cannot turn it into an offset measurement.
    if platform.system() != "Darwin":
        if judge_offset:
            timesyncd = _timesyncd_offset(judge_offset=True, allow_network_query=allow_network_query)
        else:
            timesyncd = _timesyncd_offset()
        if timesyncd is not None:
            return timesyncd
        timed = _timedatectl()
        if timed is not None:
            errors.append("timedatectl: " + timed.error)
    elif allow_network_query:
        sntp = _sntp_offset()
        if sntp is not None:
            return sntp
    return ClockStatus(None, False, "unavailable", "; ".join(errors) or "no measured native clock source")


def parse_chrony_tracking(text: str) -> ClockStatus | None:
    """Parse `chronyc tracking`. Leap status must be Normal (B7.5).

    A System time line alone is not synchronization. Missing leap status
    fails closed.
    """
    offset_ms: float | None = None
    leap: str | None = None
    for line in text.splitlines():
        line = line.strip()
        lower = line.lower()
        if ":" not in line:
            continue
        payload = line.split(":", 1)[1].strip()
        if lower.startswith("leap status"):
            leap = payload.lower()
        elif lower.startswith("system time"):
            try:
                parts = payload.split()
                if len(parts) < 3 or parts[1] != "seconds" or parts[2] not in {"fast", "slow"}:
                    raise ValueError
                number = float(parts[0])
            except (IndexError, ValueError):
                return ClockStatus(None, False, "chrony", "invalid offset measurement")
            if "slow" in payload:
                number = -number
            offset_ms = number * 1000.0
    if offset_ms is None and leap is None:
        return None
    if offset_ms is not None and not math.isfinite(offset_ms):
        return ClockStatus(None, False, "chrony", "nonfinite offset")
    synced = leap == "normal" and offset_ms is not None
    return ClockStatus(offset_ms, synced, "chrony", None if synced else "missing offset or unsynchronized")


def parse_ntpq_peers(text: str) -> ClockStatus:
    """Recorded `ntpq -pn`: only the selected system peer supplies an offset.

    delay/offset/jitter are milliseconds; reach is octal. Never interpret a
    synchronization boolean as a numeric offset. This parser uses no device.
    """
    selected = [line.split() for line in text.splitlines() if line.startswith("*")]
    try:
        if len(selected) != 1 or len(selected[0]) != 10:
            raise ValueError
        row = selected[0]
        remote = ipaddress.ip_address(row[0][1:])
        if (remote.is_loopback or remote.is_unspecified or remote.is_multicast
                or (remote.version == 4 and remote in ipaddress.ip_network((0x7F7F0000, 16)))
                or row[3] == 'l' or row[1].upper() in {'.LOCL.', 'LOCL', 'LOCAL', '.LOCAL.'}):
            return ClockStatus(None, False, "ntpq", "local refclock is not external synchronization")
        offset = float(row[8])
        if not 1 <= int(row[2]) <= 15 or not 0 < int(row[6], 8) <= 0o377 or not math.isfinite(offset):
            raise ValueError
    except (ValueError, IndexError):
        return ClockStatus(None, False, "ntpq", "missing or invalid selected peer measurement")
    return ClockStatus(offset, True, "ntpq")


def _ntpq_offset() -> ClockStatus | None:
    try:
        out = _clock_output(["ntpq", "-pnw"])
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return parse_ntpq_peers(out)


def _chrony_offset() -> ClockStatus | None:
    sock = "/var/run/chrony/chronyd.sock"
    command = ["chronyc", "tracking"]
    if os.path.exists(sock):
        # Host chronyd socket, when the container mounts it.
        command = ["chronyc", "-h", sock, "tracking"]
    try:
        out = _clock_output(command)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return parse_chrony_tracking(out)


def _timedatectl() -> ClockStatus | None:
    try:
        out = _clock_output(["timedatectl", "show", "-p", "NTPSynchronized", "--value"])
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    synced = out.strip().lower() == "yes"
    # synchronized without a numeric estimate is not a measurement
    return ClockStatus(None, synced, "timedatectl", "numeric offset unavailable")


def _busctl_bin() -> str | None:
    path = "/usr/bin/busctl"
    if os.access(path, os.X_OK):
        return path
    return shutil.which("busctl")


def _busctl_property(name: str) -> str | None:
    binary = _busctl_bin()
    if binary is None:
        return None
    try:
        return _clock_output([binary, "--auto-start=no", "get-property", *_BUSCTL_ARGS, name])
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None


def _bus_uint(text: str) -> int | None:
    parts = text.split()
    if len(parts) != 2 or parts[0] != "t":
        return None
    try:
        value = int(parts[1])
    except ValueError:
        return None
    if value < 0:
        return None
    return value


def _external_ntp_server(server: str) -> bool:
    try:
        remote = ipaddress.ip_address(server)
    except ValueError:
        return False
    if remote.is_loopback or remote.is_unspecified or remote.is_multicast:
        return False
    if remote.version == 4 and remote in ipaddress.ip_network((0x7F7F0000, 16)):
        return False
    return True


def parse_timesyncd_server(text: str) -> str | None:
    """`busctl` ServerAddress `(iay)`. Family 2/10 are the Linux AF_INET/AF_INET6 values."""
    if type(text) is not str:
        return None
    parts = text.split()
    if len(parts) < 3 or parts[0] != "(iay)":
        return None
    try:
        family = int(parts[1])
        count = int(parts[2])
        raw = [int(part) for part in parts[3:]]
    except ValueError:
        return None
    if count != len(raw) or any(part < 0 or part > 255 for part in raw):
        return None
    try:
        if family == 2 and count == 4:
            return ".".join(str(part) for part in raw)
        if family == 10 and count == 16:
            return str(ipaddress.IPv6Address(bytes(raw)))
    except ValueError:
        return None
    return None


def parse_timesyncd_ntp_message(
    text: str, *, server_text: str, poll_interval_us: int, now_unix_us: int, judge_offset: bool = False,
) -> ClockStatus | None:
    """One systemd-timesyncd NTPMessage.

    timedatectl timesync-status prints this sample. A spike is Ignored=yes and
    is not an accepted offset. Uncertainty is the server root distance
    (root_delay/2 + root_dispersion) plus half the local round trip. Destination
    time older than the daemon poll is stale. Leap 0 is Normal.

    ``judge_offset`` (sealed ``clock_judge_offset``) drops the spike refusal
    only. Every later check still applies to the flagged sample, and the
    caller judges its offset plus uncertainty against the bound.
    """
    if type(text) is not str or type(server_text) is not str:
        return None
    parts = text.split()
    if not parts or parts[0] != _TIMESYNC_SIGNATURE:
        return None

    def refuse(error: str, offset_ms: float | None = None, uncertainty_ms: float | None = None) -> ClockStatus:
        return ClockStatus(offset_ms, False, "timesyncd", error, uncertainty_ms)

    try:
        if len(parts) != 20:
            raise ValueError
        leap, version, mode, stratum = (int(parts[i]) for i in range(1, 5))
        root_delay, root_dispersion, nbytes = (int(parts[i]) for i in (6, 7, 8))
        if nbytes != 4 or min(root_delay, root_dispersion, nbytes) < 0:
            raise ValueError
        if any(int(parts[i]) < 0 or int(parts[i]) > 255 for i in range(9, 13)):
            raise ValueError
        origin, recv, trans, dest = (int(parts[i]) for i in range(13, 17))
        spike = parts[17]
        packet_count = int(parts[18])
        jitter = int(parts[19])
        if spike not in {"true", "false"} or min(origin, recv, trans, dest, packet_count, jitter) < 0:
            raise ValueError
        if type(poll_interval_us) is not int or type(now_unix_us) is not int:
            raise ValueError
        if poll_interval_us <= 0 or now_unix_us < 0:
            raise ValueError
    except (ValueError, IndexError):
        return refuse("invalid offset measurement")
    if packet_count < 1:
        return refuse("no NTP sample")
    if dest < origin or trans < recv or (dest - origin) < (trans - recv):
        return refuse("invalid offset measurement")
    t14 = origin + dest
    t23 = recv + trans
    offset_us = (t23 - t14) // 2 if t14 < t23 else -((t14 - t23) // 2)
    offset_ms = offset_us / 1000.0
    # Server root distance omits the local exchange. Half the round trip is the
    # rest of the client's maximum error (RFC 5905 delay/2).
    delay_us = (dest - origin) - (trans - recv)
    uncertainty_ms = (root_delay // 2 + root_dispersion + delay_us // 2) / 1000.0
    if spike == "true" and judge_offset is not True:
        return refuse(_TIMESYNC_SPIKE_ERROR, offset_ms, uncertainty_ms)
    if leap != 0 or not 1 <= stratum <= 15:
        return refuse("unsynchronized", offset_ms, uncertainty_ms)
    if version not in {3, 4} or mode != 4:
        return refuse("invalid offset measurement", offset_ms, uncertainty_ms)
    # A public transport peer may itself be synchronized to a local clock.
    # NTP's four-byte reference id must refuse the same LOCL source as ntpq.
    reference_id = bytes(int(parts[i]) for i in range(9, 13))
    if reference_id.upper() == b'LOCL':
        return refuse("local refclock is not external synchronization", offset_ms, uncertainty_ms)
    server = parse_timesyncd_server(server_text)
    if server is None or not _external_ntp_server(server):
        return refuse("local refclock is not external synchronization", offset_ms, uncertainty_ms)
    if uncertainty_ms <= 0:
        return refuse("uncertainty unavailable", offset_ms, uncertainty_ms)
    if dest > now_unix_us + 1_000_000:
        return refuse("invalid offset measurement", offset_ms, uncertainty_ms)
    age_us = now_unix_us - dest
    if age_us > poll_interval_us + _TIMESYNC_AGE_GRACE_US:
        return refuse(_TIMESYNC_STALE_ERROR, offset_ms, uncertainty_ms)
    return ClockStatus(offset_ms, True, "timesyncd", None, uncertainty_ms)


def _timesyncd_spike_flagged(text: str) -> bool:
    parts = text.split() if type(text) is str else []
    return len(parts) == 20 and parts[0] == _TIMESYNC_SIGNATURE and parts[17] == "true"


def judge_timesyncd_sample(
    text: str, *, server_text: str, poll_interval_us: int, now_unix_us: int, measure,
) -> ClockStatus | None:
    """One systemd-timesyncd sample under the sealed ``clock_judge_offset``.

    A sample that passes every check but the spike flag is returned as a
    measurement: the caller refuses it if offset plus uncertainty is past the
    bound, and no second measurement is taken for it. ``measure`` is called
    once, with no arguments, only for a stale sample or for a flagged sample
    with no uncertainty. Its result replaces the sample. If it is ``None`` or
    returns ``None`` the sample's own refusal stands. No decision is made here
    on the bound: ``clock_within_bound`` judges whatever is returned.
    """
    status = parse_timesyncd_ntp_message(
        text, server_text=server_text, poll_interval_us=poll_interval_us, now_unix_us=now_unix_us,
        judge_offset=True,
    )
    if status is None or status.error is None:
        return status
    unusable = status.error == _TIMESYNC_STALE_ERROR or (
        status.error == "uncertainty unavailable" and _timesyncd_spike_flagged(text))
    if not unusable:
        return status
    measured = measure() if measure is not None else None
    if not isinstance(measured, ClockStatus):
        return ClockStatus(status.offset_ms, False, "timesyncd",
                           status.error + "; no direct measurement", status.uncertainty_ms)
    return measured


def _timesyncd_offset(*, judge_offset: bool = False, allow_network_query: bool = True) -> ClockStatus | None:
    message = _busctl_property("NTPMessage")
    if message is None:
        return None
    poll_text = _busctl_property("PollIntervalUSec")
    server_text = _busctl_property("ServerAddress")
    if poll_text is None or server_text is None:
        return ClockStatus(None, False, "timesyncd", "invalid offset measurement")
    poll = _bus_uint(poll_text)
    if poll is None:
        return ClockStatus(None, False, "timesyncd", "invalid offset measurement")
    if judge_offset is True:
        measure = (lambda: _direct_offset(server_text)) if allow_network_query else None
        status = judge_timesyncd_sample(
            message, server_text=server_text, poll_interval_us=poll, now_unix_us=time.time_ns() // 1000,
            measure=measure,
        )
    else:
        status = parse_timesyncd_ntp_message(
            message, server_text=server_text, poll_interval_us=poll, now_unix_us=time.time_ns() // 1000,
        )
    if status is None:
        return ClockStatus(None, False, "timesyncd", "invalid offset measurement")
    return status


def parse_sntp_reply(packet: bytes, *, sent_unix_s: float, received_unix_s: float,
                     sent_stamp: bytes) -> ClockStatus:
    """One time-server reply to one client request, as a measurement in milliseconds.

    Offset is ((receive - sent) + (transmit - received)) / 2. Uncertainty is
    the server's root distance (root delay / 2 + root dispersion) plus half
    the round trip, the same sum as for the systemd-timesyncd sample. A reply
    that does not echo this request's transmit stamp is not an answer to it.
    """
    def refuse(error: str) -> ClockStatus:
        return ClockStatus(None, False, "sntp", error)

    if type(packet) is not bytes or len(packet) < 48 or type(sent_stamp) is not bytes or len(sent_stamp) != 8:
        return refuse("invalid offset measurement")
    first, stratum = packet[0], packet[1]
    leap, version, mode = first >> 6, (first >> 3) & 7, first & 7
    root_delay, root_dispersion = struct.unpack("!II", packet[4:12])
    if packet[24:32] != sent_stamp:
        return refuse("invalid offset measurement")
    if leap == 3 or not 1 <= stratum <= 15:
        return refuse("unsynchronized")
    if version not in {3, 4} or mode != 4:
        return refuse("invalid offset measurement")
    if packet[12:16].upper() == b"LOCL":
        return refuse("local refclock is not external synchronization")

    def unix_s(raw: bytes) -> float:
        whole, fraction = struct.unpack("!II", raw)
        return whole - _NTP_UNIX_EPOCH_S + fraction / 4294967296.0

    if packet[32:40] == b"\x00" * 8 or packet[40:48] == b"\x00" * 8:
        return refuse("invalid offset measurement")
    receive, transmit = unix_s(packet[32:40]), unix_s(packet[40:48])
    round_trip = (received_unix_s - sent_unix_s) - (transmit - receive)
    if received_unix_s < sent_unix_s or transmit < receive or round_trip < 0:
        return refuse("invalid offset measurement")
    offset_ms = ((receive - sent_unix_s) + (transmit - received_unix_s)) / 2.0 * 1000.0
    uncertainty_ms = (root_delay / 65536.0 / 2.0 + root_dispersion / 65536.0 + round_trip / 2.0) * 1000.0
    if not math.isfinite(offset_ms) or not math.isfinite(uncertainty_ms):
        return refuse("invalid offset measurement")
    if uncertainty_ms <= 0:
        return refuse("uncertainty unavailable")
    return ClockStatus(offset_ms, True, "sntp", None, uncertainty_ms)


def _sntp_query(host: str, *, port: int = 123, timeout_s: float = 2.0) -> ClockStatus:
    """Ask one time server once over UDP. Query only: nothing sets the clock."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM)
    except (OSError, UnicodeError):
        return ClockStatus(None, False, "sntp", "sntp query failed")
    if not infos:
        return ClockStatus(None, False, "sntp", "sntp query failed")
    family, kind, proto, _name, address = infos[0]
    try:
        sock = socket.socket(family, kind, proto)
    except OSError:
        return ClockStatus(None, False, "sntp", "sntp query failed")
    try:
        sock.settimeout(timeout_s)
        sock.connect(address)
        # The transmit stamp is random: the reply must echo it, the server does not need our time.
        sent_stamp = os.urandom(8)
        request = bytes([(4 << 3) | 3]) + bytes(39) + sent_stamp
        sent = time.time()
        sock.send(request)
        packet = sock.recv(512)
        received = time.time()
    except socket.timeout:
        return ClockStatus(None, False, "sntp", "stale sample")
    except OSError:
        return ClockStatus(None, False, "sntp", "sntp query failed")
    finally:
        sock.close()
    return parse_sntp_reply(packet, sent_unix_s=sent, received_unix_s=received, sent_stamp=sent_stamp)


def _direct_offset(server_text: str) -> ClockStatus | None:
    """One direct measurement: the time service's own external server, then the listed ones."""
    servers: list[str] = []
    own = parse_timesyncd_server(server_text)
    if own is not None and _external_ntp_server(own):
        servers.append(own)
    servers.extend(name for name in _SNTP_FALLBACK_SERVERS if name not in servers)
    last: ClockStatus | None = None
    for server in servers:
        last = _sntp_query(server)
        if last.synchronized and last.error is None:
            return last
    return last


def _sntp_offset() -> ClockStatus | None:
    if not os.access(_SNTP_ARGV[0], os.X_OK):
        return None
    from ops.build.participant_macos import parse_sntp_measurement

    last_err: ClockStatus | None = None
    servers = (_SNTP_ARGV[-1],) + tuple(s for s in _SNTP_FALLBACK_SERVERS if s != _SNTP_ARGV[-1])
    for srv in servers:
        argv = (*_SNTP_ARGV[:-1], srv)
        try:
            out = _clock_output(list(argv))
        except subprocess.TimeoutExpired:
            last_err = ClockStatus(None, False, "sntp", "stale sample")
            continue
        except subprocess.CalledProcessError:
            last_err = ClockStatus(None, False, "sntp", "sntp query failed")
            continue
        except OSError:
            return None
        parsed = parse_sntp_measurement(out)
        if parsed is not None and parsed.synchronized and parsed.error is None:
            return parsed
        last_err = parsed
    return last_err


def clock_for_image(image_class: str, reader) -> ClockStatus:
    """Prod uses the reader. Sim honors PARALLAX_CLOCK_OFFSET_MS when set."""
    if image_class == "sim":
        raw = os.environ.get("PARALLAX_CLOCK_OFFSET_MS")
        if raw is not None and raw != "":
            return ClockStatus(offset_ms=float(raw), synchronized=True, source="injected")
        status = reader()
        if status.offset_ms is None:
            return ClockStatus(offset_ms=0.0, synchronized=True, source="sim-unmeasured")
        return status
    return reader()


RELAY_CLOCK_SOURCE = "relay"


def relay_signers_required(relays_in_the_accepted_set: int) -> int:
    """How many distinct relays must have signed a time before relay time is a reference: three, or
    every relay of the accepted set when the run has fewer (a proof run with one or two relays)."""
    try:
        n = int(relays_in_the_accepted_set)
    except (TypeError, ValueError):
        n = 0
    return max(1, min(3, n))


def relay_clock_status(samples, *, signers_required: int | None = None) -> ClockStatus:
    """Judge this host's clock against wall times the fleet signed in replies to this host.

    Each sample is ``(sent_local_ms, received_local_ms, signed_time_ms)`` or the same with a fourth
    element, the signer (the relay's peer id): the local clock just
    before a request left and just after its reply came back, and the wall time the reply's
    signer wrote while answering. The caller passes only times whose signature it has verified
    under the run's pinned keys. The signer wrote its time between the two local readings, so the
    offset is the middle of them minus the signed time and can be wrong by at most half the round
    trip: that half is the uncertainty, never less than one millisecond. With several samples the
    median offset is used with the largest uncertainty among them. No usable sample is an
    unmeasured status, never a pass. Nothing here sets the clock.

    ``signers_required`` (relays' own signatures, see the module text): only samples that name
    their signer count, one per signer (its sample with the shortest round trip); with fewer
    distinct signers than required the status is unmeasured. The median over three signers is
    moved past the honest ones by no single signer.
    """
    usable = []
    try:
        rows = tuple(samples or ())
    except TypeError:
        rows = ()
    by_signer: dict[bytes, tuple[float, float]] = {}
    for row in rows:
        signer = None
        try:
            if len(row) == 4:
                sent, received, signed, signer = row
            else:
                sent, received, signed = row
        except (TypeError, ValueError):
            continue
        if any(type(v) is not int or v <= 0 for v in (sent, received, signed)) or received < sent:
            continue
        one = ((sent + received) / 2.0 - signed, max(1.0, (received - sent) / 2.0))
        usable.append(one)
        if isinstance(signer, (bytes, bytearray)) and signer:
            kept = by_signer.get(bytes(signer))
            if kept is None or one[1] < kept[1]:
                by_signer[bytes(signer)] = one
    if signers_required is not None:
        if type(signers_required) is not int or signers_required < 1:
            return ClockStatus(None, False, RELAY_CLOCK_SOURCE, "no signed relay time")
        if len(by_signer) < signers_required:
            return ClockStatus(None, False, RELAY_CLOCK_SOURCE,
                               f"signed time of {len(by_signer)} relay(s), {signers_required} required")
        usable = list(by_signer.values())
    if not usable:
        return ClockStatus(None, False, RELAY_CLOCK_SOURCE, "no signed relay time")
    usable.sort()
    offset = usable[len(usable) // 2][0] if len(usable) % 2 else (
        usable[len(usable) // 2 - 1][0] + usable[len(usable) // 2][0]) / 2.0
    return ClockStatus(offset, True, RELAY_CLOCK_SOURCE, None, max(u for _o, u in usable))


RELAY_MAJORITY_SAMPLE_CAP = 5


@dataclass(frozen=True)
class RelayMajorityClockStatus(ClockStatus):
    """A relay reference judged by the majority rule (sealed ``outage.start_relay_majority``), with the
    counts its log and refusal lines name: relays that gave a valid signed sample, relays sampled, and
    how many had to."""
    signed: int = 0
    sampled: int = 0
    needed: int = 0


def relay_majority_sampled(relays_in_the_accepted_set: int) -> int:
    """How many relays the majority rule samples: five, or every relay of the accepted set when the run
    has fewer."""
    try:
        n = int(relays_in_the_accepted_set)
    except (TypeError, ValueError):
        n = 0
    return max(1, min(RELAY_MAJORITY_SAMPLE_CAP, n))


def relay_majority_needed(sampled: int) -> int:
    """More than half of the sampled relays."""
    return max(1, int(sampled)) // 2 + 1


def relay_majority_clock_status(samples, *, sampled: int, max_skew_ms: int = 5000) -> RelayMajorityClockStatus:
    """The relay reference by majority (sealed ``outage.start_relay_majority``; ``relay_clock_status``
    is the rule of a run that does not seal it).

    ``samples`` are as in ``relay_clock_status``, each naming its signer; ``sampled`` is how many relays
    were asked. A sample is valid when it is well formed and its own uncertainty (half its round trip)
    is within ``max_skew_ms / 2``: a wider one could never pass the bound by itself. One sample counts
    per signer (its shortest round trip). With valid samples of MORE THAN HALF of the sampled relays the
    reference is their median offset; its uncertainty covers the range of offsets the honest samples
    allow (see the end of the function; the largest uncertainty among them when the samples contradict
    each other); with fewer the status is unmeasured and its error names the counts. Nothing here
    loosens the bound the caller applies.

    The median of an even number of samples is the one of the two middle samples that lies farther from
    zero, not their mean: the mean of an honest and a lying sample can be anywhere, while a reference
    that passes the bound under this rule means both middle samples pass it. When the relays that lie
    or do not answer are together fewer than half of the sampled, the reference lies inside the range
    of the honest samples.
    """
    try:
        sampled = int(sampled)
    except (TypeError, ValueError):
        sampled = 0
    needed = relay_majority_needed(sampled)
    limit = max_skew_ms / 2.0 if type(max_skew_ms) is int and max_skew_ms > 0 else 0.0
    try:
        rows = tuple(samples or ())
    except TypeError:
        rows = ()
    by_signer: dict[bytes, tuple[float, float]] = {}
    for row in rows:
        try:
            sent, received, signed, signer = row
        except (TypeError, ValueError):
            continue
        if any(type(v) is not int or v <= 0 for v in (sent, received, signed)) or received < sent:
            continue
        if not isinstance(signer, (bytes, bytearray)) or not signer:
            continue
        one = ((sent + received) / 2.0 - signed, max(1.0, (received - sent) / 2.0))
        if one[1] > limit:
            continue
        kept = by_signer.get(bytes(signer))
        if kept is None or one[1] < kept[1]:
            by_signer[bytes(signer)] = one
    count = len(by_signer)
    if sampled < 1 or count < needed or count > sampled:
        return RelayMajorityClockStatus(
            None, False, RELAY_CLOCK_SOURCE,
            f"signed time of {count} of {sampled} sampled relay(s), {needed} required (more than half)",
            None, count, sampled, needed)
    usable = sorted(by_signer.values())
    if count % 2:
        offset = usable[count // 2][0]
    else:
        low, high = usable[count // 2 - 1][0], usable[count // 2][0]
        offset = low if abs(low) > abs(high) else high
    uncertainty = max(u for _o, u in usable)
    # The largest uncertainty among the valid samples is the uncertainty of the slowest relay: one relay
    # that holds its answer back for just under the bound kept out a learner whose other relays answered
    # in milliseconds. What the samples say together is narrower. Each sample is an interval that holds
    # the true offset when its relay is honest (offset - uncertainty .. offset + uncertainty). The relays
    # that lie or do not answer are together fewer than half of the sampled (the rule's premise), so at
    # most `count - needed` of the valid samples lie: the true offset is at most the upper end of every
    # honest sample, hence at most the (liars + 1)-th smallest upper end, and at least the (liars + 1)-th
    # largest lower end. When those two ends are in order, the uncertainty is what the median offset
    # needs to cover them: never more than the largest uncertainty (so no learner admitted before is
    # refused), and the true offset is inside. When they are not in order the samples contradict the
    # premise and the largest uncertainty stands. The offset is the median as before.
    liars = count - needed
    upper = sorted(o + u for o, u in usable)[liars]
    lower = sorted((o - u for o, u in usable), reverse=True)[liars]
    if lower <= upper:
        uncertainty = min(uncertainty, max(1.0, upper - offset, offset - lower))
    return RelayMajorityClockStatus(offset, True, RELAY_CLOCK_SOURCE, None, uncertainty, count, sampled, needed)


def clock_measured_off(status: ClockStatus, max_skew_ms: int) -> bool:
    """True only for a real measurement whose offset is past max_skew/2 even after its uncertainty.

    A reading that failed, went unanswered, is stale, or is only too uncertain is not this.
    """
    if (not isinstance(status, ClockStatus) or type(status.offset_ms) not in (int, float)
            or not math.isfinite(status.offset_ms) or status.synchronized is not True
            or status.error is not None or type(max_skew_ms) is not int or max_skew_ms <= 0):
        return False
    uncertainty = status.uncertainty_ms
    if type(uncertainty) not in (int, float) or not math.isfinite(uncertainty) or uncertainty < 0:
        uncertainty = 0.0
    return abs(status.offset_ms) - uncertainty > max_skew_ms / 2.0


def clock_within_bound(status: ClockStatus, max_skew_ms: int) -> bool:
    if (type(status.offset_ms) not in (int, float) or not math.isfinite(status.offset_ms)
            or status.synchronized is not True or status.error is not None
            or type(max_skew_ms) is not int or max_skew_ms <= 0):
        return False
    limit = max_skew_ms / 2.0
    if abs(status.offset_ms) > limit:
        return False
    uncertainty = status.uncertainty_ms
    if status.source in _UNCERTAINTY_SOURCES or uncertainty is not None:
        if (type(uncertainty) not in (int, float) or not math.isfinite(uncertainty)
                or uncertainty <= 0 or abs(status.offset_ms) + uncertainty > limit):
            return False
    return True


@dataclass(frozen=True)
class NativeHardwareReport:
    """Advisory captured data, not authenticated class/owner qualification.

    Both frozen targets use UMA. Every resident allocation is charged to one
    physical budget; VRAM is never added to host memory. No runtime imports
    of torch/MLX or accelerator availability probes occur here.
    """

    source: str
    state: str
    error: str | None = None
    capacity_class: str | None = None
    backend: str | None = None
    accelerator_count: int | None = None
    physical_memory_bytes: int | None = None
    replica_bytes: int | None = None
    learner_bytes: int | None = None
    owner_bytes: int | None = None
    os_bytes: int | None = None
    workspace_bytes: int | None = None
    staging_bytes: int | None = None
    reserve_bytes: int | None = None

    @property
    def owner_eligible(self) -> bool:
        return False

    @property
    def available_bytes(self) -> int | None:
        if self.state != "recorded":
            return None
        return self.physical_memory_bytes - sum(
            (self.replica_bytes, self.learner_bytes, self.owner_bytes, self.os_bytes,
             self.workspace_bytes, self.staging_bytes, self.reserve_bytes)
        )


def parse_native_hardware_report(data: dict) -> NativeHardwareReport:
    """Parse normalized captured OS/backend readings, with explicit errors.

    This local shape is proposed to classes via NODE-EVIDENCE; it is not a
    wire schema, benchmark certification, or a capacity-class credential.
    """
    counters = ("accelerator_count", "physical_memory_bytes", "replica_bytes", "learner_bytes", "owner_bytes", "os_bytes",
                "workspace_bytes", "staging_bytes", "reserve_bytes")
    keys = {"source", "capacity_class", "backend", *counters}
    source = data.get("source") if type(data) is dict else None
    source = source if type(source) is str and source else "unavailable"
    try:
        if type(data) is not dict or set(data) != keys or source == "unavailable":
            raise ValueError("missing/unknown report fields or source")
        if any(type(data[key]) is not int or data[key] < 0 for key in counters):
            raise ValueError("memory/count readings must be nonnegative integers")
        from mesh.node_supervisor.seams import TargetPolicy, validate_target_policy

        validate_target_policy(TargetPolicy(2, data["capacity_class"], data["backend"], 1, data["accelerator_count"]))
        if data["physical_memory_bytes"] <= 0 or sum(data[key] for key in counters[2:]) > data["physical_memory_bytes"]:
            raise ValueError("UMA physical budget exceeded or missing")
    except (ValueError, TypeError, ConfigError) as exc:
        return NativeHardwareReport(source, "error", str(exc))
    return NativeHardwareReport(state="recorded", **data)


def native_hardware_report(capacity_class: str, backend: str, reader=None) -> NativeHardwareReport:
    """Lazy adapter: absent native producer is explicit, never a GPU probe.

    Packaging supplies captured/OS-reader data in a later reviewed mount.
    Advisory input cannot authorize an owner or activate a backend.
    """
    if reader is None:
        return NativeHardwareReport("unavailable", "unavailable", "native report producer not mounted")
    try:
        report = parse_native_hardware_report(reader())
    except Exception:
        return NativeHardwareReport("unavailable", "error", "native report reader failed")
    if report.state == "recorded" and (report.capacity_class != capacity_class or report.backend != backend):
        return NativeHardwareReport(report.source, "error", "report differs from requested class/backend")
    return report
