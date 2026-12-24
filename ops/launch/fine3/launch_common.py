"""Shared production launch driver for ops/launch/fine3/ role scripts.

Parameterized by --shape (resolving ops/launch/fine3/templates/<shape>.json) or --template.
Uses only the real production control plane, ceremony, relays, pxp2p,
authenticated NAS tile stream, supervisor, RankBridge, and native backends.
No harness sockets, no authentication bypass, no test-only runtime branches.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time

from mesh.control import credential_validity as CV, production_policy as _PP, schema as S
from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
from mesh.data.nas_stream import MAX_INFLIGHT, TileExporter, _TileHandler
from mesh.data.tiles import CorpusManifest, CorpusMemberTable
from mesh.node_supervisor.benchmark import (
    BenchmarkProducer,
    EvidenceBinding,
    Progress,
    Residency,
    parse_native_evidence,
)
from mesh.node_supervisor.node_key import open_node_key
from mesh.node_supervisor.self_check import ClockStatus
from mesh.node_supervisor.ranks import ENV_TRUST_DIR
from mesh.node_supervisor.supervisor import Dependencies, SupervisorConfig, run_supervisor
from mesh.runtime.backbone.dyn_relay.admission_mount import ADMISSION_SEAL_FILE, sign_admission_seal
from mesh.runtime.fleet_native_publish import publish_run_directory
from mesh.wire import cbor, envelope, ids
from ops.fleet.artifacts import assemble, load_spec, mint_token, prepare, validate_run_dir
from ops.fleet.artifacts.native_qualification import (
    sign_issuer_source,
    sign_subject_qualification,
    stage_qualification_dir,
)
from ops.launch.fine3 import scale_profile_kit as _SPK
from ops.launch.fine3.local_env import (
    ProcessTable,
    _allocate,
    _child_env,
    _fresh_ids,
    _install_control_key,
    _install_trust,
    _privileged_keys,
    _provision_identity,
    _sign_returned,
    start_local_etcd,
)
from ops.launch.fine3.addresses import textual_multiaddr


class ShardedMemberInventory:
    """Read-only inventory mapping each corpus member & tile index to its exact shard slice."""

    def __init__(self, manifest: CorpusManifest, table: CorpusMemberTable, member_paths: dict[str, Path]):
        self.manifest = manifest
        self.table = table
        self._paths = member_paths
        self._tile_starts: dict[str, int] = {}
        for m in table.body['members']:
            self._tile_starts[m['name']] = int(m['tile_start'])
        self._tile_offsets: dict[tuple[str, int], int] = {}
        tiles = manifest.body['tiles']
        for m in table.body['members']:
            name = m['name']
            offset = 0
            for idx in range(int(m['tile_start']), int(m['tile_end'])):
                self._tile_offsets[(name, idx)] = offset
                offset += int(tiles[idx]['token_count']) * 4

    def read_tile(self, member: str, tile_index: int, cid: bytes, token_count: int) -> bytes:
        path = self._paths[member]
        byte_offset = self._tile_offsets[(member, tile_index)]
        expected_len = token_count * 4
        with path.open('rb') as fh:
            fh.seek(byte_offset)
            data = fh.read(expected_len)
            if expected_len >= 65536 and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(fh.fileno(), byte_offset, expected_len, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        if len(data) != expected_len or ids.cid(data) != cid:
            from mesh.wire.status import DynError, DynStatus as D
            raise DynError(D.REFUSED_DIGEST, f'tile digest/length mismatch for {member}[{tile_index}]')
        return data


class UnixTileExporter(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """HMAC-authenticated TileExporter over a private 0600 Unix socket."""

    daemon_threads = True
    block_on_close = False
    request_queue_size = 16

    def __init__(self, socket_path: Path, *, inventory, key: bytes, valid_until_unix_ms: int, max_skew_ms: int):
        self.inventory, self.key = inventory, key
        self.valid_until_unix_ms = valid_until_unix_ms
        self.max_skew_ms = max_skew_ms
        self._slots = threading.BoundedSemaphore(16)
        self._rate_lock = threading.Lock()
        self._stopping = threading.Event()
        self._next_send = 0
        if socket_path.exists():
            socket_path.unlink()
        super().__init__(str(socket_path), _TileHandler)
        os.chmod(socket_path, 0o600)

    authorized_request = TileExporter.authorized_request
    fresh = TileExporter.fresh
    read = TileExporter.read
    send = TileExporter.send

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        import traceback
        print(f'[nas-unix-exporter] handler error: {traceback.format_exc()}', flush=True)

    def server_close(self):
        self._stopping.set()
        super().server_close()


def _wait_tcp(host: str, port: int, deadline: float, proc: subprocess.Popen, label: str, accept=None) -> None:
    """Wait until ``host:port`` accepts a connection. ``accept`` (optional): called once the port accepts;
    it returns ``(True, '')`` when the listener is the process waited for and ``(False, why)`` when it is
    not (yet): the port then counts as not open, and ``why`` is added to the error. Without ``accept`` any
    listener opens the port, as before."""
    why = ''
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            if accept is not None and not why:
                # The process ended before its port was ever looked at (a relay on Linux ends at once when its
                # port is taken): one look now, so that the error says WHO holds the port.
                try:
                    with socket.create_connection((host, port), timeout=0.5):
                        pass
                    _ok, why = accept(proc)
                except OSError:
                    why = ''
            raise RuntimeError(f'{label} exited early with code {proc.returncode}' + (f' ({why})' if why else ''))
        try:
            with socket.create_connection((host, port), timeout=0.5):
                pass
            if accept is None:
                return
            ok, why = accept(proc)
            if ok:
                return
            time.sleep(0.2)
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f'timeout waiting for {label} at {host}:{port}' + (f' ({why})' if why else ''))


HOME_STATUS_SCHEMA = 'syncer-home-status-v1'


def _ephemeral_port_range() -> tuple[int, int] | None:
    """The TCP ports this operating system hands out by itself (a bind to port 0, a connection's own end),
    read from the system: ``(first, last)``; None when this system does not say."""
    try:
        linux = Path('/proc/sys/net/ipv4/ip_local_port_range')
        if linux.is_file():
            first, last = (int(x) for x in linux.read_text(encoding='ascii').split()[:2])
        else:
            vals = []
            for name in ('net.inet.ip.portrange.first', 'net.inet.ip.portrange.last',
                         'net.inet.ip.portrange.hifirst', 'net.inet.ip.portrange.hilast'):
                vals.append(int(subprocess.run(['sysctl', '-n', name], capture_output=True, text=True,
                                               timeout=10, check=True).stdout.strip()))
            first, last = min(vals[0], vals[2]), max(vals[1], vals[3])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not 1024 <= first <= last <= 65535:
        return None
    return first, last


def _allocate_outside_ephemeral(host: str, count: int, *, floor: int = 10240, rng=None) -> list[int]:
    """``count`` distinct ports on ``host`` that are free now and lie OUTSIDE the operating system's own
    range (``_ephemeral_port_range``): below it from ``floor`` up, or above it when there is no room below.
    For ports that are written down now and bound later. When the system does not say its range, or leaves
    too little room outside it, the ports are free ports of this moment as before (``_allocate``)."""
    import random

    span = _ephemeral_port_range()
    if span is None:
        return _allocate(host, count)
    first, last = span
    bands = [(lo, hi) for lo, hi in ((floor, first - 1), (last + 1, 65535)) if hi - lo + 1 >= max(256, 8 * count)]
    if not bands:
        return _allocate(host, count)
    lo, hi = bands[0]
    rng = rng or random.SystemRandom()
    ports: list[int] = []
    for _ in range(64 * count):
        if len(ports) == count:
            break
        port = rng.randint(lo, hi)
        if port in ports:
            continue
        try:
            with socket.socket(socket.AF_INET6 if ':' in host else socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((host, port))
        except OSError:
            continue
        ports.append(port)
    if len(ports) != count:
        return _allocate(host, count)
    return ports


def _home_status_answer(host: str, port: int, *, timeout_s: float = 3.0) -> tuple[str, dict | None, str]:
    """Who answers ``GET /status`` on a trunk home's status port.

    ``('home', doc, '')``: a trunk home's status document (its ``schema``); WHICH home is the caller's
    question (``pid``, ``holder_id``, ``run_id`` in ``doc``). ``('other', None, why)``: something answered
    and it is not a trunk home (an HTTP error, a body that is not a home's status, bytes that are not
    HTTP). ``('silent', None, why)``: nothing answered in time or nothing listens."""
    import http.client
    import urllib.error
    import urllib.request

    url = f'http://{host}:{int(port)}/status'
    try:
        with urllib.request.urlopen(url, timeout=float(timeout_s)) as resp:
            raw = resp.read(8 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        return 'other', None, f'it answers HTTP {exc.code} on /status'
    except http.client.BadStatusLine as exc:
        if isinstance(exc, http.client.RemoteDisconnected):
            return 'silent', None, 'the connection was closed without an answer'
        return 'other', None, 'it does not answer HTTP'
    except (OSError, http.client.HTTPException) as exc:    # refused, reset, timed out (URLError is an OSError)
        return 'silent', None, f'no answer: {type(exc).__name__}: {exc}'
    try:
        doc = json.loads(raw.decode('utf-8'))
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or doc.get('schema') != HOME_STATUS_SCHEMA:
        return 'other', None, "its /status is not a trunk home's status document"
    return 'home', doc, ''


def _home_status_is_child(host: str, port: int, proc: subprocess.Popen, holder_id=None) -> tuple[bool, str]:
    """``accept`` of the launcher's wait for ONE home: the status port is open only when the home that
    answers on it is the launcher's own child (the process id in its status document, and its holder id).
    Whatever else listens there, another process or another home, does not make this home ready."""
    kind, doc, why = _home_status_answer(host, port)
    if kind == 'home':
        try:
            pid = int(doc.get('pid'))
        except (TypeError, ValueError):
            pid = -1
        if pid == proc.pid and (holder_id is None or str(doc.get('holder_id')) == str(holder_id)):
            return True, ''
        why = (f'a trunk home answers there, but another one: pid={doc.get("pid")} '
               f'holder_id={doc.get("holder_id")}, not pid={proc.pid} holder_id={holder_id}')
    if kind == 'silent':
        return False, f'status port {host}:{port} accepts connections but {why}'
    return False, f'status port {host}:{port} is held by something that is not this home: {why}'


def _status_port_bindable(bind: str, port: int) -> bool:
    """Whether a trunk home could bind its status port now (the bind of its HTTP server, same option)."""
    try:
        with socket.socket(socket.AF_INET6 if ':' in bind else socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((bind, int(port)))
        return True
    except OSError:
        return False


def _record_home_status_port(work: Path, idx: int, old_port: int, new_port: int) -> None:
    """Write a home's new status port where its readers look: ``trunk_home_config.json`` (an unsigned,
    local file; nothing sealed holds the number). One writer at a time (a launcher per home may run)."""
    import fcntl

    cfg_p = work / 'trunk_home_config.json'
    with open(work / '.trunk_home_config.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = json.loads(cfg_p.read_text(encoding='utf-8'))
        for h in cfg.get('homes') or []:
            if int(h.get('home_index', -1)) == int(idx) and int(h.get('status_port', 0)) == int(old_port):
                h['status_port'] = int(new_port)
        tmp = cfg_p.with_name(f'.trunk_home_config.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        os.replace(tmp, cfg_p)


def _home_progress_token(proc: subprocess.Popen, log_path: Path | None) -> tuple[float, int]:
    """What a starting trunk home shows of its work before its status port is open: the CPU seconds
    it has used (user + system, from ``ps``) and the size of its log. A home that replays committed
    versions or fetches its state uses CPU; one that is blocked for ever does not. A home that spins
    without getting anywhere also uses CPU, which is why the wait has a hard limit."""
    cpu = 0.0
    try:
        out = subprocess.run(['ps', '-o', 'cputime=', '-p', str(proc.pid)], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        days, _, rest = out.rpartition('-')
        parts = [float(x) for x in rest.split(':')] if rest else []
        for value in parts:
            cpu = cpu * 60.0 + value
        cpu += 86400.0 * float(days) if days else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        cpu = 0.0
    size = 0
    if log_path is not None:
        try:
            size = int(Path(log_path).stat().st_size)
        except OSError:
            size = 0
    return cpu, size


def _wait_home_status(
    host: str, port: int, proc: subprocess.Popen, label: str, *, log_path: Path | None, started: float,
    timeout_s: float = 180.0, extend_s: float = 0.0, max_s: float = 0.0, accept=None,
) -> None:
    """Wait for a trunk home's status port (``accept``: as in ``_wait_tcp``). ``timeout_s`` after ``started`` the home has failed, unless
    ``extend_s`` > 0 and the home has shown progress since the last look (``_home_progress_token``:
    at least 0.2 CPU seconds or a longer log): then it gets ``extend_s`` more, again and again, up to
    ``max_s`` after ``started`` (0: no extension beyond ``timeout_s``). A home whose process has
    exited fails at once. One line is printed per extension."""
    deadline = started + float(timeout_s)
    hard = started + max(float(timeout_s), float(max_s))
    extend = float(extend_s) > 0.0 and hard > deadline
    last = _home_progress_token(proc, log_path) if extend else (0.0, 0)
    if extend and time.monotonic() >= deadline:
        # The homes are waited for one after the other from one common start: when an earlier home took
        # longer than ``timeout_s``, this wait begins after its own deadline, and progress "since the last
        # look" would be judged over no time at all. The home gets one extension period first (a hardware run).
        deadline = min(hard, time.monotonic() + float(extend_s))
    why = ''
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f'{label} exited early with code {proc.returncode}' + (f' ({why})' if why else ''))
        try:
            with socket.create_connection((host, port), timeout=0.5):
                pass
            if accept is None:
                return
            ok, why = accept(proc)
            if ok:
                return
        except OSError:
            pass
        now = time.monotonic()
        if now >= deadline:
            if extend and now < hard:
                current = _home_progress_token(proc, log_path)
                if current[0] - last[0] >= 0.2 or current[1] > last[1]:
                    print(
                        f'[trunk-home] {label}: port not open after {now - started:.0f}s but the home is '
                        f'still working (cpu +{current[0] - last[0]:.1f}s, log +{current[1] - last[1]} bytes); '
                        f'waiting up to {min(float(extend_s), hard - now):.0f}s more '
                        f'(hard limit {hard - started:.0f}s)',
                        flush=True,
                    )
                    last = current
                    deadline = min(hard, now + float(extend_s))
                    continue
            raise RuntimeError(f'timeout waiting for {label} at {host}:{port}' + (f' ({why})' if why else ''))
        time.sleep(0.1)


def _provision_relay_identities(
    work: Path,
    *,
    relay_count: int,
    control_seed: bytes,
    voter_count: int = 3,
) -> dict[str, bytes]:
    """Provision persisted random Ed25519 identities and volumes for ``relay_count`` relays (F11).

    Never derives relay private keys from public ``run_id`` or index.
    Idempotent across prepare -> finalize: reuses already-provisioned node seeds and
    installs ``control.key`` ONLY on voter relays (``index < voter_count``), verifying
    any existing voter ``control.key`` matches ``control_seed`` (N1, N9).
    """
    if type(relay_count) is not int or relay_count < 1:
        raise ValueError(f'relay_count must be >= 1, got {relay_count!r}')
    if type(voter_count) is not int or voter_count < 0:
        raise ValueError(f'voter_count must be >= 0, got {voter_count!r}')
    from ops.launch.fine3.local_env import TestEnvReuse
    key_dir = work / 'keys'
    key_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, bytes] = {}
    for index in range(relay_count):
        vol = work / 'volumes' / f'relay-{index}'
        label = f'node-{index}'
        seed_path = key_dir / f'{label}.seed'
        if seed_path.is_file() and (vol / 'node.key').is_file():
            out[label] = seed_path.read_bytes()
        else:
            out[label] = _provision_identity(vol, label=label, key_dir=key_dir)
        if index < voter_count:
            ctrl_path = vol / 'control.key'
            if ctrl_path.exists() or ctrl_path.is_symlink():
                if ctrl_path.is_symlink() or not ctrl_path.is_file() or ctrl_path.read_bytes() != control_seed:
                    raise TestEnvReuse(f'refusing to reuse mismatched control key: {ctrl_path}')
            else:
                _install_control_key(vol, control_seed)
    return out


def _runtime_relay_discovery_port(volume: Path) -> int | None:
    """The TCP port of the sidecar address in the peer record of ``<volume>/runtime-relay.cbor`` (the relay's own
    key signed it); None when the volume holds no such document or the record names no sidecar address."""
    doc = Path(volume) / 'runtime-relay.cbor'
    if not doc.is_file():
        return None
    try:
        from mesh.wire import cbor as _cbor, envelope as _envelope
        row = _cbor.decode(doc.read_bytes())
        body = _envelope.open_envelope(bytes(row['peer_record']))['_body']
        for m in body.get('multiaddrs') or []:
            m = bytes(m)
            # /ip4/<4 bytes>/tcp/<2 bytes>/p2p/...: the sidecar's address is the one that carries a peer id
            if len(m) > 10 and m[0] == 0x04 and m[5] == 0x06 and m[8:10] == b'\xa5\x03':
                port = int.from_bytes(m[6:8], 'big')
                return port if port > 0 else None
    except Exception:  # noqa: BLE001 - an unreadable document changes nothing here (the relay runtime judges it)
        return None
    return None


def _parse_inventory_relay_hosts(inventory_path: str | Path | None) -> tuple[int | None, list[str] | None]:
    """Read relay count and host list from a ``fine3-inventory:1`` JSON file (supports hosts[] and flat relays[])."""
    if not inventory_path:
        return None, None
    data = json.loads(Path(inventory_path).resolve().read_text(encoding='utf-8'))
    relays = data.get('relays')
    if isinstance(relays, list) and relays:
        hosts = []
        for row in relays:
            if isinstance(row, dict):
                h = str(row.get('public_ip') or row.get('bind_ip') or row.get('host') or '').strip()
                if h:
                    hosts.append(h)
            elif isinstance(row, str) and row.strip():
                hosts.append(row.strip())
        if hosts:
            return len(hosts), hosts
    inv_hosts_rows = data.get('hosts')
    if isinstance(inv_hosts_rows, list) and inv_hosts_rows:
        hosts = []
        for row in inv_hosts_rows:
            if not isinstance(row, dict):
                continue
            roles = row.get('roles') or []
            if 'relay' not in roles:
                continue
            h = str(
                row.get('public_addr')
                or row.get('private_addr')
                or row.get('public_ip')
                or row.get('bind_ip')
                or row.get('host')
                or ''
            ).strip()
            if h:
                hosts.append(h)
        if hosts:
            return len(hosts), hosts
    return None, None


def _issue_cluster_tls_certs(
    work: Path,
    *,
    run_genesis_id: bytes,
    relay_specs: list[dict],
    relay_pubkeys: dict[int, bytes],
    existing_ca: dict | None = None,
    n_homes: int = 0,
    home_hosts: list[str] | None = None,
    etcd_nodes: list[dict] | None = None,
    relay_listen_ips: dict[int, str] | None = None,
    admission_validator_ids: list[str] | None = None,
) -> dict[str, object]:
    """Generate or reuse the Run CA and issue run-bound TLS certs for relays, trunk homes,
    etcd voters, and control-plane clients during ceremony (F14)."""
    from urllib.parse import urlsplit as _urlsplit
    from mesh.runtime.backbone.tls import cert_der_sha256, generate_run_ca, issue_run_cert

    pki_dir = work / 'pki'
    ca_info: dict[str, str] | None = None
    if (
        isinstance(existing_ca, dict)
        and existing_ca.get('ca_cert_path')
        and existing_ca.get('ca_key_path')
        and Path(str(existing_ca['ca_cert_path'])).is_file()
        and Path(str(existing_ca['ca_key_path'])).is_file()
    ):
        actual_sha = cert_der_sha256(Path(str(existing_ca['ca_cert_path'])).read_bytes()).hex()
        if existing_ca.get('ca_sha256_hex') and str(existing_ca['ca_sha256_hex']) != actual_sha:
            raise RuntimeError(
                f"REFUSED_TLS_CA_PIN: existing Run CA SHA-256 {actual_sha} != prep_info {existing_ca['ca_sha256_hex']}"
            )
        ca_info = {
            'ca_cert_path': str(existing_ca['ca_cert_path']),
            'ca_key_path': str(existing_ca['ca_key_path']),
            'ca_sha256_hex': actual_sha,
            'run_genesis_id_hex': run_genesis_id.hex(),
        }
    if ca_info is None:
        ca_info = generate_run_ca(pki_dir, run_genesis_id=run_genesis_id)

    def _host_sans(host: str) -> tuple[list[str], list[str]]:
        san_ips: list[str] = ['127.0.0.1']
        san_dns: list[str] = ['localhost']
        h = str(host or '').strip()
        if h:
            try:
                import ipaddress
                ipaddress.ip_address(h)
                if h not in san_ips:
                    san_ips.append(h)
            except ValueError:
                if h not in san_dns:
                    san_dns.append(h)
        return san_ips, san_dns

    relay_certs: dict[str, dict[str, str]] = {}
    for spec in relay_specs:
        idx = int(spec['index'])
        san_ips, san_dns = _host_sans(str(spec['host']))
        # a relay that listens on another address than its sealed one (a private address behind a translated
        # public one) probes its own listener there at start: the certificate must be valid for it too
        _listen_ip = str((relay_listen_ips or {}).get(idx) or '').strip()
        if _listen_ip and _listen_ip not in san_ips:
            san_ips.append(_listen_ip)
        pub = relay_pubkeys.get(idx)
        peer_id = ids.peer_id(pub) if pub is not None else None
        relay_certs[str(idx)] = issue_run_cert(
            pki_dir / 'relays',
            name=f'relay-{idx}',
            role='relay',
            run_genesis_id=run_genesis_id,
            ca_cert_path=ca_info['ca_cert_path'],
            ca_key_path=ca_info['ca_key_path'],
            san_ips=san_ips,
            san_dns=san_dns,
            node_peer_id=peer_id,
            is_server=True,
            is_client=True,
        )

    trunk_home_certs: dict[str, dict[str, str]] = {}
    for idx in range(max(0, int(n_homes))):
        h_host = (home_hosts[idx] if home_hosts and idx < len(home_hosts) else '127.0.0.1')
        san_ips, san_dns = _host_sans(h_host)
        trunk_home_certs[str(idx)] = issue_run_cert(
            pki_dir / 'trunk_homes',
            name=f'home-{idx}',
            role='trunk_home',
            run_genesis_id=run_genesis_id,
            ca_cert_path=ca_info['ca_cert_path'],
            ca_key_path=ca_info['ca_key_path'],
            san_ips=san_ips,
            san_dns=san_dns,
            is_server=False,
            is_client=True,
        )

    existing_voters = (
        dict(existing_ca.get('etcd_voters'))
        if isinstance(existing_ca, dict) and isinstance(existing_ca.get('etcd_voters'), dict)
        else {}
    )
    etcd_voter_certs: dict[str, dict[str, str]] = {}
    for idx, enode in enumerate(etcd_nodes or ()):
        prev = existing_voters.get(str(idx))
        if (
            isinstance(prev, dict)
            and prev.get('cert_path')
            and prev.get('key_path')
            and Path(str(prev['cert_path'])).is_file()
            and Path(str(prev['key_path'])).is_file()
        ):
            etcd_voter_certs[str(idx)] = dict(prev)
            continue
        ehost = _urlsplit(str(enode.get('client', ''))).hostname or '127.0.0.1'
        san_ips, san_dns = _host_sans(ehost)
        etcd_voter_certs[str(idx)] = issue_run_cert(
            pki_dir / 'etcd_voters',
            name=str(enode.get('name') or f'etcd-{idx}'),
            role='store_voter',
            run_genesis_id=run_genesis_id,
            ca_cert_path=ca_info['ca_cert_path'],
            ca_key_path=ca_info['ca_key_path'],
            san_ips=san_ips,
            san_dns=san_dns,
            is_server=True,
            is_client=True,
        )

    existing_cc = (
        existing_ca.get('control_client')
        if isinstance(existing_ca, dict) and isinstance(existing_ca.get('control_client'), dict)
        else None
    )
    if (
        existing_cc is not None
        and existing_cc.get('cert_path')
        and existing_cc.get('key_path')
        and Path(str(existing_cc['cert_path'])).is_file()
        and Path(str(existing_cc['key_path'])).is_file()
    ):
        control_client_cert = dict(existing_cc)
    else:
        control_client_cert = issue_run_cert(
            pki_dir / 'control_client',
            name='control-client',
            role='control_client',
            run_genesis_id=run_genesis_id,
            ca_cert_path=ca_info['ca_cert_path'],
            ca_key_path=ca_info['ca_key_path'],
            san_ips=['127.0.0.1'],
            san_dns=['localhost'],
            is_server=False,
            is_client=True,
        )

    # Admission links: each validator signer serves TLS with its own leaf and demands the
    # coordinator's client leaf; the coordinator serves learners with a server leaf. Names of
    # every known host of the kit go into the server leaves (signers and coordinator run on them).
    admission_certs: dict[str, object] = {}
    if admission_validator_ids:
        from mesh.runtime.backbone.tls import ROLE_ADMISSION_COORDINATOR, ROLE_ADMISSION_SIGNER
        adm_ips: list[str] = ['127.0.0.1']
        adm_dns: list[str] = ['localhost']
        _adm_hosts = (
            [str(spec['host']) for spec in relay_specs]
            + [str(ip) for ip in (relay_listen_ips or {}).values() if ip]
            + list(home_hosts or ())
        )
        _adm_hosts += [(_urlsplit(str(e.get('client', ''))).hostname or '') for e in (etcd_nodes or ())]
        for _h in _adm_hosts:
            _ips, _dns = _host_sans(_h)
            adm_ips += [x for x in _ips if x not in adm_ips]
            adm_dns += [x for x in _dns if x not in adm_dns]
        prev_adm = (
            existing_ca.get('admission')
            if isinstance(existing_ca, dict) and isinstance(existing_ca.get('admission'), dict)
            else {}
        )

        def _adm_cert(prev: object, **kw) -> dict[str, str]:
            if (
                isinstance(prev, dict) and prev.get('cert_path') and prev.get('key_path')
                and Path(str(prev['cert_path'])).is_file() and Path(str(prev['key_path'])).is_file()
            ):
                return dict(prev)
            return issue_run_cert(
                pki_dir / 'admission', run_genesis_id=run_genesis_id,
                ca_cert_path=ca_info['ca_cert_path'], ca_key_path=ca_info['ca_key_path'], **kw,
            )

        from mesh.control.validator_admission_service import signer_cert_name as _signer_cert_name
        prev_signers = prev_adm.get('signers') if isinstance(prev_adm.get('signers'), dict) else {}
        admission_certs = {
            'signers': {
                str(vid): _adm_cert(
                    prev_signers.get(str(vid)), name=_signer_cert_name(str(vid)), role=ROLE_ADMISSION_SIGNER,
                    san_ips=adm_ips, san_dns=adm_dns, is_server=True, is_client=False,
                )
                for vid in sorted(str(v) for v in admission_validator_ids)
            },
            'coordinator': _adm_cert(
                prev_adm.get('coordinator'), name='admission-coordinator', role=ROLE_ADMISSION_COORDINATOR,
                san_ips=adm_ips, san_dns=adm_dns, is_server=True, is_client=False,
            ),
            'coordinator_client': _adm_cert(
                prev_adm.get('coordinator_client'), name='admission-coordinator-client',
                role=ROLE_ADMISSION_COORDINATOR, san_ips=['127.0.0.1'], san_dns=['localhost'],
                is_server=False, is_client=True,
            ),
        }

    return {
        'ca_cert_path': ca_info['ca_cert_path'],
        'ca_key_path': ca_info['ca_key_path'],
        'ca_sha256_hex': ca_info['ca_sha256_hex'],
        'run_genesis_id_hex': run_genesis_id.hex(),
        'relays': relay_certs,
        'trunk_homes': trunk_home_certs,
        'etcd_voters': etcd_voter_certs,
        'control_client': control_client_cert,
        **({'admission': admission_certs} if admission_certs else {}),
    }


def _admission_tls_from_work(work_dir: Path | str | None) -> dict[str, object]:
    """The admission leaves the ceremony issued (``cluster_info.json`` -> ``tls_pki.admission``) and
    the run CA path, or ``{}`` when the kit has none."""
    if not work_dir:
        return {}
    try:
        ci = json.loads((Path(work_dir).resolve() / 'cluster_info.json').read_text(encoding='utf-8'))
        pki = ci.get('tls_pki') if isinstance(ci, dict) else None
        adm = pki.get('admission') if isinstance(pki, dict) else None
        if isinstance(adm, dict) and pki.get('ca_cert_path'):
            return {'ca': str(pki['ca_cert_path']), **adm}
    except Exception:
        pass
    return {}


def _sealed_run_object_under(work: Path) -> dict | None:
    """The finalized run object of a kit directory, decoded without verification (used only to
    refuse a start; a document that asks for more checks than the real one cannot weaken anything)."""
    from mesh.wire import cbor as _cbor
    from mesh.wire import envelope as _env
    for cand in (work / 'run' / 'run-object.cbor', work / 'trust' / 'run-object.cbor', work / 'run-object.cbor'):
        if cand.is_file():
            try:
                body = _env.open_envelope(cand.read_bytes())['body']
                doc = _cbor.decode(body) if isinstance(body, (bytes, bytearray)) else body
                if isinstance(doc, dict):
                    return doc
            except Exception:
                continue
    return None


def _enforce_control_store_mtls(work: Path, argv: list[str]) -> None:
    """Sealed ``transport_security.mtls_control``: refuse to start a control store voter that would
    not verify client certificates on its client and peer ports."""
    ro = _sealed_run_object_under(work)
    if ro is None:
        return
    from mesh.runtime.backbone.tls import enforce_control_store_client_auth
    try:
        enforce_control_store_client_auth(argv, run_object=ro)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None


def build_relay_cluster_specs(
    *,
    relay_count: int = 3,
    relay_hosts: list[str] | tuple[str, ...] | None = None,
    relay_ip: str = '127.0.0.1',
    max_nodes: int | None = None,
    voter_count: int = 3,
    capacity_slots: int | None = None,
    capacity_bps: int = 10_000_000_000,
) -> list[dict]:
    """Build parameterized, multi-host relay cluster descriptors (W6.5 / W6.7).

    Supports arbitrary relay_count >= 3 spread across distinct hosts while keeping
    etcd voters in STEADY_CARDINALITIES (3 or 5). Keeps base 589306942
    ``capacity_slots=4`` for default 3-relay runs with no ``max_nodes`` override,
    and scales ``capacity_slots`` from ``max_nodes / relay_count`` with 2x headroom
    (bounded to schema ceiling 10,000) for larger runs.
    """
    import math
    if type(relay_count) is not int or relay_count < 3:
        raise ValueError('relay_count must be an integer >= 3')
    if voter_count not in (3, 5) or voter_count > relay_count:
        raise ValueError('voter_count must be 3 or 5 and <= relay_count')
    hosts = [str(h).strip() for h in (relay_hosts or ()) if str(h).strip()]
    if not hosts:
        hosts = [str(relay_ip)] * relay_count
    elif len(hosts) < relay_count:
        hosts = [hosts[i % len(hosts)] for i in range(relay_count)]
    else:
        hosts = hosts[:relay_count]
    if capacity_slots is None:
        if relay_count == 3 and max_nodes is None:
            slots = 4
        else:
            eff_nodes = 1000 if max_nodes is None else max(1, int(max_nodes))
            derived = max(64, int(math.ceil(eff_nodes / float(relay_count))) * 2)
            slots = min(10_000, derived)
    else:
        slots = max(1, min(10_000, int(capacity_slots)))
    specs = []
    for index in range(relay_count):
        specs.append({
            'index': index,
            'host': hosts[index],
            'region': f'r{index}',
            'failure_domain': f'fd-{hosts[index]}-{index}',
            'voter': index < voter_count,
            'capacity_slots': slots,
            'capacity_bps': int(capacity_bps),
        })
    return specs


def _state_paging_v4(max_state_bytes: int = 8 << 30) -> dict:
    pages = (max_state_bytes + PAGE_BYTES - 1) // PAGE_BYTES
    objects = pages + (pages + GROUP_PAGES - 1) // GROUP_PAGES
    return dict(
        v=4,
        format='native-block-state-v1',
        max_state_bytes=max_state_bytes,
        page_bytes=PAGE_BYTES,
        max_pages=objects,
        staging_quota_bytes=2 * (max_state_bytes + objects * 4096),
    )


DEFAULT_ETCD_COMPACTION_MODE = 'periodic'
DEFAULT_ETCD_COMPACTION_RETENTION = '3h'
DEFAULT_ETCD_QUOTA_BACKEND_BYTES = 8 << 30  # 8 GiB
DEFAULT_ETCD_SNAPSHOT_COUNT = 10000
DEFAULT_ETCD_MAX_WALS = 5
DEFAULT_ETCD_MAX_SNAPSHOTS = 3


def _etcd_node_name(idx: int, node: dict) -> str:
    if node.get('name'):
        return str(node['name'])
    if node.get('data'):
        return Path(str(node['data'])).name
    return f'n{node.get("index", idx)}'


def _cmd_etcd(args) -> int:
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    etcd_bin = Path(args.etcd).resolve()
    if not etcd_bin.is_file():
        raise SystemExit(f'etcd binary missing: {etcd_bin}')
    os.environ['DYN_ETCD_BIN'] = str(etcd_bin)

    compaction_mode = str(getattr(args, 'auto_compaction_mode', None) or DEFAULT_ETCD_COMPACTION_MODE)
    compaction_retention = str(getattr(args, 'auto_compaction_retention', None) or DEFAULT_ETCD_COMPACTION_RETENTION)
    quota_bytes = int(getattr(args, 'quota_backend_bytes', None) or DEFAULT_ETCD_QUOTA_BACKEND_BYTES)
    snapshot_count = int(getattr(args, 'snapshot_count', None) or DEFAULT_ETCD_SNAPSHOT_COUNT)
    max_wals = int(getattr(args, 'max_wals', None) or DEFAULT_ETCD_MAX_WALS)
    max_snapshots = int(getattr(args, 'max_snapshots', None) or DEFAULT_ETCD_MAX_SNAPSHOTS)
    if compaction_mode not in ('periodic', 'revision'):
        raise SystemExit(f'invalid --auto-compaction-mode {compaction_mode!r} (expected periodic or revision)')
    if quota_bytes <= 0:
        raise SystemExit(f'--quota-backend-bytes must be positive, got {quota_bytes}')
    if snapshot_count <= 0 or max_wals <= 0 or max_snapshots <= 0:
        raise SystemExit('etcd snapshot_count, max_wals, and max_snapshots must be positive')

    table = ProcessTable(track_descendants=True)
    stop_flag = {'stop': False}

    def _on_sig(_s, _f):
        stop_flag['stop'] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        if getattr(args, 'resume', False) and (work / 'etcd_info.json').is_file():
            prev = json.loads((work / 'etcd_info.json').read_text(encoding='utf-8'))
            resume_mode = str(getattr(args, 'auto_compaction_mode', None) or prev.get('auto_compaction_mode') or DEFAULT_ETCD_COMPACTION_MODE)
            resume_retention = str(getattr(args, 'auto_compaction_retention', None) or prev.get('auto_compaction_retention') or DEFAULT_ETCD_COMPACTION_RETENTION)
            resume_quota = int(getattr(args, 'quota_backend_bytes', None) or prev.get('quota_backend_bytes') or DEFAULT_ETCD_QUOTA_BACKEND_BYTES)
            resume_snapshot_count = int(getattr(args, 'snapshot_count', None) or prev.get('snapshot_count') or DEFAULT_ETCD_SNAPSHOT_COUNT)
            resume_max_wals = int(getattr(args, 'max_wals', None) or prev.get('max_wals') or DEFAULT_ETCD_MAX_WALS)
            resume_max_snapshots = int(getattr(args, 'max_snapshots', None) or prev.get('max_snapshots') or DEFAULT_ETCD_MAX_SNAPSHOTS)
            etcd_dir = work / 'etcd'
            nodes = prev['nodes']
            resume_tls = bool(prev.get('tls_enabled')) or any(
                str(n.get('client', '')).startswith('https://') or str(n.get('peer', '')).startswith('https://')
                for n in nodes
            ) or any(str(ep).startswith('https://') for ep in (prev.get('endpoints') or ()))
            resume_pki = None
            if resume_tls:
                prep_info_path = work / 'prep_info.json'
                if prep_info_path.is_file():
                    try:
                        _pi = json.loads(prep_info_path.read_text(encoding='utf-8'))
                        if isinstance(_pi, dict) and isinstance(_pi.get('pki'), dict):
                            resume_pki = _pi['pki']
                    except Exception:
                        resume_pki = None
                if not (isinstance(resume_pki, dict) and resume_pki.get('ca_cert_path')
                        and isinstance(resume_pki.get('etcd_voters'), dict)
                        and len(resume_pki['etcd_voters']) >= len(nodes)):
                    raise SystemExit(
                        f'REFUSED_MTLS_RESUME: {work / "etcd_info.json"} requires TLS resume but '
                        f'{prep_info_path} has no complete pki.etcd_voters/ca_cert_path'
                    )
            print(
                f'[etcd] resuming 3-voter {"mTLS " if resume_tls else ""}etcd from {work / "etcd"} '
                f'(cluster_id={prev["cluster_id_hex"]}, compaction={resume_mode}:{resume_retention}, quota={resume_quota}) ...',
                flush=True,
            )
            initial = ','.join(f'{_etcd_node_name(i, n)}={n["peer"]}' for i, n in enumerate(nodes))
            metric_ports = _allocate('127.0.0.1', len(nodes))
            for idx, n in enumerate(nodes):
                n_name = _etcd_node_name(idx, n)
                data = Path(str(n['data'])) if n.get('data') else (etcd_dir / n_name)
                if not data.is_dir():
                    raise SystemExit(f'missing persisted etcd data dir for resume: {data}')
                log_fh = (etcd_dir / f'{n_name}.resume.log').open('ab')
                argv = [
                    str(etcd_bin),
                    '--name', n_name,
                    '--data-dir', str(data),
                    '--listen-client-urls', n['client'],
                    '--advertise-client-urls', n['client'],
                    '--listen-peer-urls', n['peer'],
                    '--initial-advertise-peer-urls', n['peer'],
                    '--initial-cluster', initial,
                    '--initial-cluster-state', 'existing',
                    '--listen-metrics-urls', f'http://127.0.0.1:{metric_ports[idx]}',
                    '--log-level', 'error',
                    '--heartbeat-interval', str(int(args.heartbeat_interval)),
                    '--election-timeout', str(int(args.election_timeout)),
                    '--auto-compaction-mode', resume_mode,
                    '--auto-compaction-retention', resume_retention,
                    '--quota-backend-bytes', str(resume_quota),
                    '--snapshot-count', str(resume_snapshot_count),
                    '--max-wals', str(resume_max_wals),
                    '--max-snapshots', str(resume_max_snapshots),
                ]
                if resume_tls and resume_pki is not None:
                    ca_cert_path = str(resume_pki['ca_cert_path'])
                    vc = resume_pki['etcd_voters'].get(str(idx))
                    if not isinstance(vc, dict) or not vc.get('cert_path') or not vc.get('key_path'):
                        raise SystemExit(f'REFUSED_MTLS_RESUME: missing voter {idx} cert/key in prep_info.json')
                    argv.extend([
                        '--cert-file', str(vc['cert_path']),
                        '--key-file', str(vc['key_path']),
                        '--client-cert-auth',
                        '--trusted-ca-file', ca_cert_path,
                        '--peer-cert-file', str(vc['cert_path']),
                        '--peer-key-file', str(vc['key_path']),
                        '--peer-client-cert-auth',
                        '--peer-trusted-ca-file', ca_cert_path,
                    ])
                    from ops.launch.fine3.fleet import hostcerts as _hostcerts
                    _crl = _hostcerts.crl_path_beside(ca_cert_path)
                    if _crl.is_file():
                        argv.extend(['--client-crl-file', str(_crl)])
                else:
                    _enforce_control_store_mtls(work, argv)
                etcd_env = {
                    'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
                    'TMPDIR': os.environ.get('TMPDIR', str(etcd_dir)),
                    'HOME': os.environ.get('HOME', str(etcd_dir)),
                }
                for _go_var in ('GOMEMLIMIT', 'GOGC'):
                    if os.environ.get(_go_var):
                        etcd_env[_go_var] = os.environ[_go_var]
                proc = subprocess.Popen(
                    argv,
                    env=etcd_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                table.add(proc, argv, f'etcd-{n_name}')
            if resume_tls and resume_pki is not None:
                from mesh.control.client import EtcdControlStore as _EtcdStore
                from mesh.runtime.backbone import tls as _btls

                cc = resume_pki.get('control_client')
                if not isinstance(cc, dict) or not cc.get('cert_path') or not cc.get('key_path'):
                    raise SystemExit('REFUSED_MTLS_RESUME: missing control_client cert/key in prep_info.json')
                _btls.adopt_sealed_pq_kex_from_work_dir(work)
                ssl_ctx = _btls.make_etcd_ssl_context(
                    ca_path=str(resume_pki['ca_cert_path']),
                    cert_path=str(cc['cert_path']),
                    key_path=str(cc['key_path']),
                )
                deadline = time.monotonic() + 45.0
                for ep in prev['endpoints']:
                    while time.monotonic() < deadline:
                        try:
                            st = _EtcdStore([ep], timeout=3.0, ssl_context=ssl_ctx)
                            st.get('__probe__')
                            cid_hex = format(int(st.cluster_id), 'x')
                            if cid_hex and cid_hex == str(prev.get('cluster_id_hex') or cid_hex):
                                break
                        except Exception:
                            time.sleep(0.25)
                    else:
                        raise RuntimeError(f'resumed mTLS etcd endpoint {ep} not healthy within 45s')
                prev['tls_enabled'] = True
            else:
                from urllib.request import urlopen as _urlopen
                deadline = time.monotonic() + 30.0
                for ep in prev['endpoints']:
                    while time.monotonic() < deadline:
                        try:
                            with _urlopen(f'{ep}/health', timeout=1.0) as resp:
                                if resp.status == 200:
                                    break
                        except Exception:
                            time.sleep(0.2)
                    else:
                        raise RuntimeError(f'resumed etcd endpoint {ep} not healthy within 30s')
            prev['pid'] = os.getpid()
            prev['auto_compaction_mode'] = resume_mode
            prev['auto_compaction_retention'] = resume_retention
            prev['quota_backend_bytes'] = resume_quota
            prev['snapshot_count'] = resume_snapshot_count
            prev['max_wals'] = resume_max_wals
            prev['max_snapshots'] = resume_max_snapshots
            (work / 'etcd_info.json').write_text(json.dumps(prev, indent=2), encoding='utf-8')
            print(
                f'[etcd] ETCD_READY cluster_id={prev["cluster_id_hex"]} endpoints={prev["endpoints"]} '
                f'{"tls=true " if resume_tls else ""}compaction={resume_mode}:{resume_retention} '
                f'quota={resume_quota} resumed=true',
                flush=True,
            )
        else:
            client_ports = _allocate('127.0.0.1', 3)
            prep_info_path = work / 'prep_info.json'
            prep_pki = None
            if prep_info_path.is_file():
                try:
                    _pi = json.loads(prep_info_path.read_text(encoding='utf-8'))
                    if isinstance(_pi, dict) and isinstance(_pi.get('pki'), dict) and _pi['pki'].get('ca_cert_path'):
                        prep_pki = _pi['pki']
                except Exception:
                    prep_pki = None
            if prep_pki is not None and isinstance(prep_pki.get('etcd_voters'), dict) and len(prep_pki['etcd_voters']) >= 3:
                from mesh.control.client import EtcdControlStore as _EtcdStore
                from mesh.runtime.backbone import tls as _btls

                raw_hosts = [h.strip() for h in str(getattr(args, 'voter_hosts', '') or '').split(',') if h.strip()]
                if len(raw_hosts) == 1:
                    voter_hosts = raw_hosts * 3
                elif len(raw_hosts) >= 3:
                    voter_hosts = raw_hosts[:3]
                else:
                    voter_hosts = ['127.0.0.1', '127.0.0.1', '127.0.0.1']
                peer_ports = _allocate('127.0.0.1', 3)
                metric_ports = _allocate('127.0.0.1', 3)
                etcd_dir = work / 'etcd'
                etcd_dir.mkdir(parents=True, exist_ok=True)
                nodes = []
                for idx in range(3):
                    vname = f'v{idx}'
                    chost = voter_hosts[idx]
                    nodes.append({
                        'name': vname,
                        'client': f'https://{chost}:{client_ports[idx]}',
                        'peer': f'https://127.0.0.1:{peer_ports[idx]}',
                        'metrics': f'http://127.0.0.1:{metric_ports[idx]}',
                        'data': str(etcd_dir / vname),
                    })
                initial = ','.join(f'{n["name"]}={n["peer"]}' for n in nodes)
                token = f'mesh-etcd-{work.name}'
                ca_cert_path = str(prep_pki['ca_cert_path'])
                print(
                    f'[etcd] starting 3-voter mTLS etcd using {etcd_bin} '
                    f'(hosts={voter_hosts}, compaction={compaction_mode}:{compaction_retention}, quota={quota_bytes}) ...',
                    flush=True,
                )
                for idx, n in enumerate(nodes):
                    vc = prep_pki['etcd_voters'][str(idx)]
                    Path(n['data']).mkdir(parents=True, exist_ok=True)
                    log_fh = (etcd_dir / f'{n["name"]}.log').open('ab')
                    argv = [
                        str(etcd_bin),
                        '--name', n['name'],
                        '--data-dir', n['data'],
                        '--listen-client-urls', n['client'],
                        '--advertise-client-urls', n['client'],
                        '--listen-peer-urls', n['peer'],
                        '--initial-advertise-peer-urls', n['peer'],
                        '--initial-cluster', initial,
                        '--initial-cluster-token', token,
                        '--initial-cluster-state', 'new',
                        '--listen-metrics-urls', n['metrics'],
                        '--cert-file', str(vc['cert_path']),
                        '--key-file', str(vc['key_path']),
                        '--client-cert-auth',
                        '--trusted-ca-file', ca_cert_path,
                        '--peer-cert-file', str(vc['cert_path']),
                        '--peer-key-file', str(vc['key_path']),
                        '--peer-client-cert-auth',
                        '--peer-trusted-ca-file', ca_cert_path,
                        '--log-level', 'error',
                        '--heartbeat-interval', str(int(args.heartbeat_interval)),
                        '--election-timeout', str(int(args.election_timeout)),
                        '--auto-compaction-mode', compaction_mode,
                        '--auto-compaction-retention', compaction_retention,
                        '--quota-backend-bytes', str(quota_bytes),
                        '--snapshot-count', str(snapshot_count),
                        '--max-wals', str(max_wals),
                        '--max-snapshots', str(max_snapshots),
                    ]
                    from ops.launch.fine3.fleet import hostcerts as _hostcerts
                    _crl = _hostcerts.crl_path_beside(ca_cert_path)     # the run's revoked client certificates, when the tree has the list
                    if _crl.is_file():
                        argv.extend(['--client-crl-file', str(_crl)])
                    etcd_env = {
                        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
                        'TMPDIR': os.environ.get('TMPDIR', str(etcd_dir)),
                        'HOME': os.environ.get('HOME', str(etcd_dir)),
                    }
                    proc = subprocess.Popen(
                        argv,
                        env=etcd_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    table.add(proc, argv, f'etcd-{n["name"]}')
                endpoints = [n['client'] for n in nodes]
                cc = prep_pki['control_client']
                # a restart on a finalized kit: this launcher's own store client is under the sealed pq_kex
                _btls.adopt_sealed_pq_kex_from_work_dir(work)
                ssl_ctx = _btls.make_etcd_ssl_context(
                    ca_path=ca_cert_path,
                    cert_path=str(cc['cert_path']),
                    key_path=str(cc['key_path']),
                )
                cluster_id_hex = ''
                deadline = time.monotonic() + 45.0
                while time.monotonic() < deadline:
                    try:
                        st = _EtcdStore(endpoints, timeout=3.0, ssl_context=ssl_ctx)
                        st.get('__probe__')
                        cid_int = int(st.cluster_id)
                        if cid_int != 0:
                            cluster_id_hex = format(cid_int, 'x')
                            break
                    except Exception:
                        time.sleep(0.25)
                if not cluster_id_hex:
                    raise RuntimeError('3-voter mTLS etcd did not reach quorum within 45s')
                info = {
                    'cluster_id_hex': cluster_id_hex,
                    'endpoints': endpoints,
                    'nodes': nodes,
                    'client_ports': client_ports,
                    'etcd_bin': str(etcd_bin),
                    'tls_enabled': True,
                    'auto_compaction_mode': compaction_mode,
                    'auto_compaction_retention': compaction_retention,
                    'quota_backend_bytes': quota_bytes,
                    'snapshot_count': snapshot_count,
                    'max_wals': max_wals,
                    'max_snapshots': max_snapshots,
                    'host': socket.gethostname(),
                    'pid': os.getpid(),
                }
                (work / 'etcd_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
                print(
                    f'[etcd] ETCD_READY cluster_id={cluster_id_hex} endpoints={endpoints} '
                    f'tls=true compaction={compaction_mode}:{compaction_retention} quota={quota_bytes}',
                    flush=True,
                )
            else:
                # no run PKI in this kit: a plaintext store. A finalized run that seals mtls_control forbids it.
                _enforce_control_store_mtls(work, [str(etcd_bin)])
                raw_hosts = [h.strip() for h in str(getattr(args, 'voter_hosts', '') or '').split(',') if h.strip()]
                if len(raw_hosts) == 1:
                    raw_hosts = raw_hosts * 3
                print(
                    f'[etcd] starting 3-voter etcd using {etcd_bin} '
                    f'(compaction={compaction_mode}:{compaction_retention}, quota={quota_bytes}) ...',
                    flush=True,
                )
                etcd = start_local_etcd(
                    work / 'etcd',
                    table,
                    deadline_s=30.0,
                    client_ports=client_ports,
                    auto_compaction_mode=compaction_mode,
                    auto_compaction_retention=compaction_retention,
                    quota_backend_bytes=quota_bytes,
                    snapshot_count=snapshot_count,
                    max_wals=max_wals,
                    max_snapshots=max_snapshots,
                    heartbeat_interval_ms=int(args.heartbeat_interval),
                    election_timeout_ms=int(args.election_timeout),
                    **({'hosts': raw_hosts} if raw_hosts else {}),
                )
                info = {
                    'cluster_id_hex': etcd['cluster_id_hex'],
                    'endpoints': etcd['endpoints'],
                    'nodes': etcd['nodes'],
                    'client_ports': client_ports,
                    'etcd_bin': str(etcd_bin),
                    'auto_compaction_mode': compaction_mode,
                    'auto_compaction_retention': compaction_retention,
                    'quota_backend_bytes': quota_bytes,
                    'snapshot_count': snapshot_count,
                    'max_wals': max_wals,
                    'max_snapshots': max_snapshots,
                    'host': socket.gethostname(),
                    'pid': os.getpid(),
                }
                (work / 'etcd_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
                print(
                    f'[etcd] ETCD_READY cluster_id={etcd["cluster_id_hex"]} endpoints={etcd["endpoints"]} '
                    f'compaction={compaction_mode}:{compaction_retention} quota={quota_bytes}',
                    flush=True,
                )
        end_at = None if args.duration_s <= 0 else time.monotonic() + float(args.duration_s)
        while not stop_flag['stop']:
            if end_at is not None and time.monotonic() >= end_at:
                break
            time.sleep(0.25)
        print('[etcd] shutting down cleanly ...', flush=True)
        return 0
    finally:
        table.close()


def _etcd_multiaddr_ipv4(host: str) -> str:
    """Resolve a repointable voter hostname to IPv4 for Stage-1 /ip4/ multiaddr encoding while
    preserving DNS names in client_urls / peer_urls."""
    import ipaddress
    h = str(host or '').strip()
    if not h:
        return '127.0.0.1'
    try:
        return str(ipaddress.IPv4Address(h))
    except ValueError:
        try:
            return str(ipaddress.IPv4Address(socket.gethostbyname(h)))
        except (OSError, ValueError):
            return '127.0.0.1'


def _cmd_etcd_voter(args) -> int:
    """Start a single etcd store voter process on its own host/work_dir with optional mTLS."""
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    etcd_bin = Path(args.etcd).resolve()
    if not etcd_bin.is_file():
        raise SystemExit(f'etcd binary missing: {etcd_bin}')
    voter_name = str(args.voter_name).strip()
    data_dir = Path(args.data_dir).resolve() if getattr(args, 'data_dir', None) else (work / 'etcd' / voter_name)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    cluster_state = 'existing' if getattr(args, 'resume', False) else str(args.initial_cluster_state)

    def _listen_url(url: str) -> str:
        """Resolve DNS voter hostnames to an IP for etcd --listen-*-urls (etcd rejects non-IP bind URLs)
        while preserving the repointable DNS name in --advertise-*-urls."""
        import ipaddress
        from urllib.parse import urlsplit as _us
        u = _us(url)
        host = u.hostname or ''
        if not host or host == 'localhost':
            return url
        try:
            ipaddress.ip_address(host)
            return url
        except ValueError:
            ip = socket.gethostbyname(host)
            port = f':{u.port}' if u.port else ''
            return f'{u.scheme}://{ip}{port}'

    argv = [
        str(etcd_bin),
        '--name', voter_name,
        '--data-dir', str(data_dir),
        '--listen-client-urls', _listen_url(str(args.client_url)),
        '--advertise-client-urls', str(args.client_url),
        '--listen-peer-urls', _listen_url(str(args.peer_url)),
        '--initial-advertise-peer-urls', str(args.peer_url),
        '--initial-cluster', str(args.initial_cluster),
        '--initial-cluster-token', str(args.initial_cluster_token),
        '--initial-cluster-state', cluster_state,
        '--listen-metrics-urls', str(args.metrics_url),
        '--log-level', 'error',
        '--heartbeat-interval', str(int(args.heartbeat_interval)),
        '--election-timeout', str(int(args.election_timeout)),
        '--auto-compaction-mode', str(args.auto_compaction_mode),
        '--auto-compaction-retention', str(args.auto_compaction_retention),
        '--quota-backend-bytes', str(int(args.quota_backend_bytes)),
        '--snapshot-count', str(int(args.snapshot_count)),
        '--max-wals', str(int(args.max_wals)),
        '--max-snapshots', str(int(args.max_snapshots)),
    ]
    tls_ca = getattr(args, 'tls_ca', None)
    tls_cert = getattr(args, 'tls_cert', None)
    tls_key = getattr(args, 'tls_key', None)
    if tls_ca or tls_cert or tls_key:
        if not (tls_ca and tls_cert and tls_key):
            raise SystemExit('etcd-voter TLS requires --tls-ca, --tls-cert, and --tls-key together')
        argv.extend([
            '--trusted-ca-file', str(Path(tls_ca).resolve()),
            '--cert-file', str(Path(tls_cert).resolve()),
            '--key-file', str(Path(tls_key).resolve()),
            '--client-cert-auth=true',
            '--peer-trusted-ca-file', str(Path(tls_ca).resolve()),
            '--peer-cert-file', str(Path(tls_cert).resolve()),
            '--peer-key-file', str(Path(tls_key).resolve()),
            '--peer-client-cert-auth=true',
        ])
        # a run whose ceremony tree holds a revocation list for control store client certificates (a tree made with
        # per-host certificates, ops/launch/fine3/fleet/hostcerts.py): this voter reads it at every new connection.
        # No such file: started as before.
        from ops.launch.fine3.fleet import hostcerts as _hostcerts
        _crl = _hostcerts.crl_path_beside(tls_ca)
        if _crl.is_file():
            argv.extend(['--client-crl-file', str(_crl)])

    etcd_env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'TMPDIR': os.environ.get('TMPDIR', str(data_dir.parent)),
        'HOME': os.environ.get('HOME', str(data_dir.parent)),
    }
    for _go_var in ('GOMEMLIMIT', 'GOGC'):
        if os.environ.get(_go_var):
            etcd_env[_go_var] = os.environ[_go_var]

    table = ProcessTable(track_descendants=True)
    stop_flag = {'stop': False}

    def _on_sig(_s, _f):
        stop_flag['stop'] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    _enforce_control_store_mtls(work, argv)
    log_fh = (data_dir.parent / f'{voter_name}.log').open('ab')
    try:
        proc = subprocess.Popen(
            argv,
            env=etcd_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        table.add(proc, argv, f'etcd-{voter_name}')
        meta = {
            'voter_name': voter_name,
            'client_url': str(args.client_url),
            'peer_url': str(args.peer_url),
            'metrics_url': str(args.metrics_url),
            'data_dir': str(data_dir),
            'pid': proc.pid,
            'wrapper_pid': os.getpid(),
            'tls': bool(tls_ca),
        }
        (work / f'etcd_voter_{voter_name}.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(
            f'[etcd-voter:{voter_name}] ETCD_VOTER_STARTED pid={proc.pid} client={args.client_url} '
            f'peer={args.peer_url} state={cluster_state} tls={bool(tls_ca)}',
            flush=True,
        )
        end_at = None if args.duration_s <= 0 else time.monotonic() + float(args.duration_s)
        while not stop_flag['stop']:
            if proc.poll() is not None:
                raise RuntimeError(f'etcd voter {voter_name} exited early with code {proc.returncode}')
            if end_at is not None and time.monotonic() >= end_at:
                break
            time.sleep(0.25)
        print(f'[etcd-voter:{voter_name}] shutting down cleanly ...', flush=True)
        return 0
    finally:
        log_fh.close()
        table.close()


def _slice_corpus_shards(dataset_path: Path, out_dir: Path, names: list[str], tokens_per_shard: int) -> list[dict]:
    """Slice disjoint real token shards from dataset_path (uint32 little-endian tokens)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bytes_per_shard = tokens_per_shard * 4
    total_available = dataset_path.stat().st_size
    if total_available < bytes_per_shard * len(names):
        raise SystemExit(
            f'Dataset {dataset_path} ({total_available} bytes) smaller than '
            f'{len(names)} shards of {bytes_per_shard} bytes'
        )
    members = []
    with dataset_path.open('rb') as src:
        for idx, name in enumerate(names):
            shard_path = out_dir / f'{name}.bin'
            src.seek(idx * bytes_per_shard)
            data = src.read(bytes_per_shard)
            if len(data) != bytes_per_shard:
                raise RuntimeError(f'short read slicing shard {name}')
            if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(src.fileno(), idx * bytes_per_shard, bytes_per_shard, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            with shard_path.open('wb') as dst:
                dst.write(data)
                dst.flush()
                os.fsync(dst.fileno())
                if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                    try:
                        os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            members.append({'name': name, 'path': str(shard_path), 'n_tokens': tokens_per_shard})
    return members


def _build_placeholder_mac_evidence(
    *,
    binding: dict,
    shape_cid: bytes,
    package_cid: bytes,
    node_pubkey: bytes,
    incarnation: int = 1,
) -> tuple[bytes, bytes, dict]:
    """Build a schema-valid class floor HardwareReport+BenchmarkReceipt for m5max-128 on Spark-only launches."""
    from mesh.participant.backends.spark_native.qualify import (
        produce_native_measurement,
        system_clock_status,
    )
    eb = EvidenceBinding(
        run_genesis_id=binding['run_genesis_id'],
        run_id=binding['run_id'],
        lineage_id=binding['lineage_id'],
        shape_cid=shape_cid,
        package_cid=package_cid,
        participant_id=ids.participant_id(node_pubkey),
        incarnation=incarnation,
        node_pubkey=node_pubkey,
        capacity_class='m5max-128',
        backend='mlx-metal',
        architecture='apple-m5-max',
        execution_profile='production',
    )
    residency = Residency(
        physical_memory_bytes=128 << 30,
        replica_bytes=24 << 30,
        learner_bytes=20 << 30,
        owner_bytes=2 << 30,
        workspace_bytes=24 << 30,
        os_bytes=16 << 30,
        staging_bytes=2 << 30,
        reserve_bytes=2 << 30,
    )
    t_now = [0]

    def _clock_ns() -> int:
        return t_now[0]

    def _run_floor() -> tuple[int, Residency]:
        t_now[0] += 40_000_000_000
        return 4096 * 4, residency

    return produce_native_measurement(
        binding=eb,
        run_steps=_run_floor,
        microbatch_tokens=4096,
        accumulation=1,
        owner_blocks=1,
        native_clock=system_clock_status,
        max_skew_ms=5000,
        monotonic_ns=_clock_ns,
    )


TEMPLATES_DIR = Path(__file__).resolve().parent / 'templates'
VALID_JOURNAL_VERIFY_MODES = ('independent', 'compare')


def resolve_journal_verify(flag_value: str | None, template: dict | None = None) -> str:
    """Resolve ``--journal-verify``: explicit ``compare`` only; everything else is ``independent``.

    Templates can never select ``compare`` even if they carry ``live_digest_compare: true``.
    """
    _ = template
    if flag_value is not None and str(flag_value).strip():
        val = str(flag_value).strip().lower()
        if val not in VALID_JOURNAL_VERIFY_MODES:
            raise SystemExit(
                f"REFUSED_JOURNAL_VERIFY: invalid --journal-verify={flag_value!r} "
                f"(expected one of {VALID_JOURNAL_VERIFY_MODES})"
            )
        return val
    return 'independent'


def resolve_template_path(*, shape: str | None = None, template: str | None = None, single_node: bool = False) -> Path:
    """Resolve a launch policy template from --template or --shape."""
    if template:
        return Path(template).resolve()
    if not shape:
        raise SystemExit('Specify --shape <shape_id> or --template <path>')
    suffix = '_single_node' if single_node else ''
    candidate = TEMPLATES_DIR / f'{shape}{suffix}.json'
    if not candidate.is_file():
        available = sorted(p.stem for p in TEMPLATES_DIR.glob('*.json'))
        raise SystemExit(f'Unknown launch template for shape={shape!r} (single_node={single_node}): expected {candidate}; available={available}')
    return candidate


def _check_launch_eligibility(shape_id: str, template: dict, *, require_production: bool = False) -> bool:
    """Enforce production launch eligibility policy for registered shapes."""
    eligible = S.is_production_launch_eligible(shape_id)
    tpl_flag = template.get('production_eligible')
    if tpl_flag is True and not eligible:
        raise SystemExit(
            f'REFUSED_POLICY: shape {shape_id!r} is NOT eligible for production runs '
            f'but template declares production_eligible=true'
        )
    if require_production and not eligible:
        raise SystemExit(
            f'REFUSED_POLICY: shape {shape_id!r} is marked non-production-eligible '
            f'and cannot be launched with --production'
        )
    if not eligible:
        print(
            f'[launch-policy] shape={shape_id} production_eligible=False '
            f'(non-production validation shape; same runtime path)',
            flush=True,
        )
    return eligible


def _check_data_source_policy(
    shape_id: str,
    template: dict,
    *,
    canon_mode: bool,
    dataset_provided: bool,
    require_production: bool = False,
) -> str:
    """Enforce single authenticated data_source policy while preserving --dataset fallback.

    Templates that omit ``data_source`` (including p20 and p12) support either
    ``--canon-root`` (``canon_server``) or ``--dataset`` (``tile_exporter``), never both.
    Templates that explicitly pin ``data_source`` enforce that single source fail-closed.
    """
    _ = (shape_id, require_production)
    tpl_source = template.get('data_source')
    if tpl_source is not None and tpl_source not in S.DATA_SOURCES:
        raise SystemExit(
            f'REFUSED_POLICY: unsupported template data_source={tpl_source!r}; '
            f'expected one of {S.DATA_SOURCES}'
        )
    if canon_mode and dataset_provided:
        raise SystemExit('REFUSED_POLICY: specify either --canon-root or --dataset, never both')
    if tpl_source == S.DATA_SOURCE_CANON_SERVER:
        if dataset_provided or not canon_mode:
            raise SystemExit(
                f'REFUSED_POLICY: template selects data_source={S.DATA_SOURCE_CANON_SERVER!r}; '
                f'--dataset / tile_exporter is forbidden'
            )
        return S.DATA_SOURCE_CANON_SERVER
    if tpl_source == S.DATA_SOURCE_TILE_EXPORTER:
        if canon_mode or not dataset_provided:
            raise SystemExit(
                f'REFUSED_POLICY: template selects data_source={S.DATA_SOURCE_TILE_EXPORTER!r}; '
                f'--canon-root / canon_server is forbidden'
            )
        return S.DATA_SOURCE_TILE_EXPORTER
    if canon_mode:
        return S.DATA_SOURCE_CANON_SERVER
    if not dataset_provided:
        raise SystemExit('either --canon-root or --dataset is required')
    return S.DATA_SOURCE_TILE_EXPORTER


def _load_signed_credential_validity(run_dir: Path, fallback_info: dict | None = None) -> dict[str, int]:
    """Read signed ``credential_validity`` from ``run_dir/run-object.cbor`` (verified against protocol caps)."""
    ro_path = Path(run_dir) / 'run-object.cbor'
    if ro_path.is_file():
        from mesh.control import trunk_authority as _TA
        ro_body = _TA.verify_run_object_file(ro_path)
        cv = CV.optional(ro_body)
        if cv is not None:
            return cv
    if isinstance(fallback_info, dict) and fallback_info.get('credential_validity') is not None:
        return CV.validate_config(fallback_info['credential_validity'])
    return dict(CV.ACCEPTANCE_DEFAULTS)


def _parse_class_min_available_gib(raw: str | None) -> dict[str, int] | None:
    """--open-admission-class-min-available-gib: class=GiB[,class=GiB...] -> the sealed map, or None."""
    text = str(raw or '').strip()
    if not text:
        return None
    flag = '--open-admission-class-min-available-gib'
    out: dict[str, int] = {}
    for item in text.split(','):
        item = item.strip()
        if not item:
            continue
        cls_name, sep, gib_str = item.partition('=')
        if not sep:
            raise SystemExit(f'Invalid {flag} entry {item!r} (expected class=GiB)')
        try:
            gib = int(gib_str.strip())
        except ValueError as exc:
            raise SystemExit(f'Invalid integer in {flag}: {item!r}') from exc
        out[cls_name.strip()] = gib
    return out or None


def _parse_class_limits(raw: str | None) -> dict[str, int] | None:
    text = str(raw or '').strip()
    if not text:
        return None
    out: dict[str, int] = {}
    for item in text.split(','):
        item = item.strip()
        if not item:
            continue
        if '=' not in item:
            raise SystemExit(f'Invalid --open-admission-class-limits entry {item!r} (expected class=limit)')
        cls_name, lim_str = item.split('=', 1)
        cls_name = cls_name.strip()
        try:
            lim = int(lim_str.strip())
        except ValueError as exc:
            raise SystemExit(f'Invalid integer limit in --open-admission-class-limits: {item!r}') from exc
        if lim < 0:
            raise SystemExit(f'Negative limit in --open-admission-class-limits: {item!r}')
        out[cls_name] = lim
    return out or None


def _validate_open_admission_prepare_participants(
    *,
    open_admission_validators: int,
    participants_arg: str | None,
    reserve_participants_arg: str | None,
) -> list[str]:
    """Enforce zero pre-sealed learner identities and no reserved spares when open admission is enabled (H2)."""
    reserve_clean = str(reserve_participants_arg or '').strip()
    if open_admission_validators > 0:
        if reserve_clean:
            raise SystemExit('--reserve-participants is forbidden when open admission is enabled')
        if participants_arg is not None and str(participants_arg).strip():
            raise SystemExit(
                'pre-sealed --participants are forbidden when open admission is enabled; '
                'omit --participants (zero-learner start) and admit participants dynamically via validators'
            )
        return []
    raw_parts = 'spark-0,spark-1' if participants_arg is None else str(participants_arg)
    return [n.strip() for n in raw_parts.split(',') if n.strip()]


def _apply_sealed_trunk_scale_policy(
    lth_policy: dict,
    lth_tmpl: dict,
    *,
    explicit_trunk_homes: int | None,
    n_homes: int,
) -> dict:
    """Copy opt-in trunk scale switches from template into sealed ``lth_policy``.

    Unselected keys are NEVER written so default runs remain byte-identical to
    the base 589306942 policy schema.
    """
    from mesh.control import trunk_authority as _TA
    if explicit_trunk_homes is not None or 'n_homes' in lth_tmpl:
        lth_policy['n_homes'] = int(n_homes)
    for key in _TA.SEALED_SCALE_FLAG_KEYS:
        if key in lth_tmpl:
            lth_policy[key] = bool(lth_tmpl[key])
    for key in _TA.SEALED_SCALE_INT_KEYS:
        if key == 'n_homes':
            continue
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = int(lth_tmpl[key])
    for key in _TA.SEALED_SCALE_FLOAT_KEYS:
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = str(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_SCALE_MAP_KEYS', ()):
        if isinstance(lth_tmpl.get(key), dict):
            lth_policy[key] = dict(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_SCALE_NAME_KEYS', ()):
        if key in lth_tmpl:
            raw_name = lth_tmpl.get(key)
            if isinstance(raw_name, str) and raw_name.strip():
                lth_policy[key] = str(raw_name)
            elif key == 'publication_zstd_library' and (
                lth_policy.get('publication_zstd_level') is not None
                or lth_tmpl.get('publication_zstd_level') is not None
            ):
                raise SystemExit(
                    f'REFUSED_UNPINNED_ZSTD_LIBRARY: legacy_trunk_home.publication_zstd_library={raw_name!r} '
                    'cannot be null or empty when publication_zstd_level is set'
                )
    for key in getattr(_TA, 'SEALED_SCALE_LEARNER_FLAG_KEYS', ()):
        if key in lth_tmpl:
            lth_policy[key] = bool(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_SCALE_HOME_FLAG_KEYS', ()):
        if lth_tmpl.get(key) is True:
            lth_policy[key] = True
    for key in getattr(_TA, 'SEALED_SCALE_LEARNER_INT_KEYS', ()):
        if key in lth_tmpl and lth_tmpl[key] is not None and int(lth_tmpl[key]) > 0:
            lth_policy[key] = int(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_RELAY_STORAGE_KEYS', ()):
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = bool(lth_tmpl[key]) if key == 'relay_offer_copies' else int(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_INTAKE_CAP_KEYS', ()):
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = int(lth_tmpl[key])
    for key in getattr(_TA, 'SEALED_RELAY_INT_KEYS', ()) + getattr(_TA, 'SEALED_HOME_MEMORY_CAP_KEYS', ()):
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = int(lth_tmpl[key])
    # The home's aggregate publication bounds (parts per billion and the window): sealed when the template
    # names them, all four or none (trunk_authority.sealed_aggregate_bounds refuses a partial set).
    for key in getattr(_TA, 'AGGREGATE_BOUND_KEYS', ()):
        if key in lth_tmpl and lth_tmpl[key] is not None:
            lth_policy[key] = lth_tmpl[key]
    # Validator-signed lease terms (mesh.runtime.trunk_term_grant): sealed only when the template says true.
    # The run then needs one term signer per validator (`term-floor` at genesis, then `term-signer`).
    if lth_tmpl.get('signed_terms') is True:
        lth_policy['signed_terms'] = True
    # The operator key that alone resumes a halted fragment: sealed when named (the template, or
    # --trunk-halt-resume-pubkey through _apply_trunk_halt_resume_pubkey); never written otherwise.
    if lth_tmpl.get('halt_resume_pubkey') is not None:
        lth_policy['halt_resume_pubkey'] = lth_tmpl['halt_resume_pubkey']
    # The same operator key may pause and resume the whole run (operator_pause.py): sealed when named
    # (the template, or --trunk-home-flag operator_pause); never written otherwise.
    if lth_tmpl.get('operator_pause') is True:
        lth_policy['operator_pause'] = True
    for key in getattr(_TA, 'SEALED_RELAY_FLAG_KEYS', ()):
        if lth_tmpl.get(key) is True:
            lth_policy[key] = True
    return lth_policy


def _sealed_trunk_outage(args, lth_tmpl: dict, timing: dict | None = None) -> dict | None:
    """The run's trunk-outage policy to seal: the finalize flag ``--trunk-outage`` if given, else the
    template's ``legacy_trunk_home.outage`` map, else none (the run then behaves as before). With the
    run's ``timing`` a sealed ``relay_loss_wait_s`` that reaches ``T_rank`` is refused."""
    from mesh.control import trunk_outage as _TO
    flag = getattr(args, 'trunk_outage', None)
    sealed = None
    if flag:
        sealed = _TO.parse_flag(flag)
    elif isinstance(lth_tmpl.get('outage'), dict):
        sealed = _TO.validate(lth_tmpl['outage'])
    if sealed is not None and timing is not None:
        _TO.check_against_timing(sealed, timing)
    return sealed


def _apply_sealed_learner_host_policy(lth_policy: dict, args, lth_tmpl: dict) -> dict:
    """Seal the two learner-host parameters when the finalize command (or the template) selects them:
    ``view_handoff_budget_s`` (seconds a supervisor waits for its training process to take a fleet
    view) and ``clock_judge_offset`` (the clock self-check judges the measured offset). Unselected
    keys are never written."""
    budget = getattr(args, 'view_handoff_budget_s', None)
    if budget is None and 'view_handoff_budget_s' in lth_tmpl:
        budget = lth_tmpl['view_handoff_budget_s']
    if budget is not None:
        lth_policy['view_handoff_budget_s'] = int(budget)
    if getattr(args, 'clock_judge_offset', False) or lth_tmpl.get('clock_judge_offset') is True:
        lth_policy['clock_judge_offset'] = True
    return lth_policy


# Values of a trunk home's behaviour that launchers before the launch policy merge read from the work directory's
# trunk_home_config.json (written by finalize beside the run object) and that the launcher now reads from the
# verified run object only.
_LEGACY_HOME_CONFIG_KEYS = ('n_fragments', 'router_family', 'gdn2_scalar_sync', 'small_fleet_cohort', 'p1_partial',
                            'max_tokens_per_step')


def _home_policy_values(sealed_lth: dict, cfg: dict, *, allow_legacy_unmarked: bool) -> tuple[dict, list[str]]:
    """The six values above for one trunk home, and the names taken from the local home config.

    Default (no switch): the sealed run object only, with the launcher's defaults for keys it does not seal;
    the local config is never read. Under the operator's switch --allow-legacy-unmarked-run-object: a key the
    run object does NOT seal and the local config carries is taken from the config, as the launcher that
    started that run did. Without this a run sealed before the merge and restarted from this tree changes
    under the operator's hands: its run object does not seal max_tokens_per_step, the homes fell back to 16,384
    and admitted every learner with a bound below one training step, so no trunk version was ever published
    again (an unpublished measurement). A sealed key always wins."""
    sealed_lth = sealed_lth if isinstance(sealed_lth, dict) else {}
    cfg = cfg if isinstance(cfg, dict) else {}
    out = {
        'n_fragments': int(sealed_lth.get('n_fragments', 24)),
        'router_family': bool(sealed_lth.get('router_family', True)),
        'gdn2_scalar_sync': str(sealed_lth.get('gdn2_scalar_sync', 'trunk_avg')),
        'small_fleet_cohort': bool(sealed_lth.get('small_fleet_cohort', True)),
        'p1_partial': bool(sealed_lth.get('p1_partial', False)),
        'max_tokens_per_step': int(sealed_lth.get('max_tokens_per_step', 0) or 0),
    }
    taken: list[str] = []
    if allow_legacy_unmarked:
        for key in _LEGACY_HOME_CONFIG_KEYS:
            if key in sealed_lth or cfg.get(key) is None:
                continue
            want = type(out[key])(cfg[key])
            if want != out[key]:
                out[key] = want
                taken.append(key)
    return out, taken


# Run object files that the entry check of THIS process (``_enforce_subcommand_policy_and_flags``) verified and
# accepted under the operator's explicit ``--allow-legacy-unmarked-run-object``. The switch is refused together
# with ``--production`` before anything is added here. Later reads of the same file by the same command (the
# sealed trunk environment of ``relays`` and ``trunk-home``, the home map) hold it to the same rule as the entry
# did; without this a run sealed before the policy table passed the entry and then failed every relay start.
_LEGACY_SWITCH_ACCEPTED_RUN_OBJECTS: set[str] = set()


def _load_verified_sealed_trunk_env(ro_path: Path) -> tuple[dict | None, dict[str, str]]:
    """Signature-verify, decode, and validate ``run-object.cbor`` and derive sealed trunk scale env."""
    if not ro_path.is_file():
        return None, {}
    from mesh.control import production_policy as _PP, trunk_authority as _TA
    from mesh.wire.status import DynError as _DynError, DynStatus as _DynStatus
    try:
        ro = _PP.verify_and_enforce_run_object_file(
            ro_path,
            env=os.environ,
            allow_legacy_unmarked=(str(Path(ro_path).resolve()) in _LEGACY_SWITCH_ACCEPTED_RUN_OBJECTS),
            where="launch_common:trunk_env",
            as_system_exit=False,
        )
    except _PP.ProductionPolicyError as exc:
        status = _DynStatus.CERT_INVALID if exc.code == "REFUSED_UNTRUSTED_RUN_OBJECT" else _DynStatus.REFUSED_POLICY
        raise _DynError(status, str(exc)) from None
    _TA.optional(ro)
    return ro, _TA.sealed_scale_env(ro)


def _cmd_prepare(args) -> int:
    if getattr(args, 'canon_manifest', None) and (
        getattr(args, 'mix_weights_json', None) or getattr(args, 'signed_mix_weights', None)
    ):
        raise SystemExit(
            'REFUSED_CANON_MIX_WITH_PRESEALED_MANIFEST: cannot combine --canon-manifest with '
            '--mix-weights-json or --signed-mix-weights; a pre-sealed manifest already fixes '
            'member weights and quotas (omit the mix flag to use the sealed manifest weights, '
            'or omit --canon-manifest to build a new manifest from the mix weights).'
        )
    _SPK.prepare_hook(args)
    _PP.enforce_prepare_policy(args, template=None, production=bool(getattr(args, 'production', False)))
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    etcd_info_path = work / 'etcd_info.json'
    if etcd_info_path.is_file():
        etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
    else:
        etcd_info = {'nodes': [{'name': f'v{i}', 'client': ''} for i in range(3)]}
    template_path = resolve_template_path(
        shape=getattr(args, 'shape', None),
        template=getattr(args, 'template', None),
        single_node=bool(getattr(args, 'single_node', False)),
    )
    template = json.loads(template_path.read_text(encoding='utf-8'))
    _PP.enforce_prepare_policy(args, template, production=bool(getattr(args, 'production', False)))
    _check_launch_eligibility(
        template['shape'], template, require_production=bool(getattr(args, 'production', False))
    )
    canon_mode = bool(getattr(args, 'canon_root', None))
    dataset_arg = getattr(args, 'dataset', None)
    data_source = _check_data_source_policy(
        template['shape'],
        template,
        canon_mode=canon_mode,
        dataset_provided=bool(dataset_arg),
        require_production=bool(getattr(args, 'production', False)),
    )
    pxp2p_bin = Path(args.pxp2p).resolve()
    dataset_path = Path(dataset_arg).resolve() if dataset_arg else None

    now_ms = time.time_ns() // 1_000_000
    ident = _fresh_ids()
    _prep_run_mode = 'production' if bool(getattr(args, 'production', False)) else 'proof'
    _prep_genesis_nonce = os.urandom(16).hex()
    ident['run_genesis_id'] = S.compute_bound_run_genesis_id(
        run_mode=_prep_run_mode,
        genesis_nonce=_prep_genesis_nonce,
        run_id=ident['run_id'],
        lineage_id=ident['lineage_id'],
    )
    seeds = _privileged_keys(work)
    key_dir = work / 'keys'
    # Independent qualifier key (distinct from root, control-service, operator, and nodes)
    qual_seed = os.urandom(32)
    (key_dir / 'qualifier.seed').write_bytes(qual_seed)
    (key_dir / 'qualifier.pub').write_bytes(envelope.pubkey_of_seed(qual_seed))
    seeds['qualifier'] = qual_seed

    inv_count, inv_hosts = _parse_inventory_relay_hosts(getattr(args, 'inventory', None))
    raw_hosts_arg = getattr(args, 'relay_hosts', None) or template.get('relay_hosts')
    if isinstance(raw_hosts_arg, str) and raw_hosts_arg.strip():
        relay_hosts_prep = [h.strip() for h in raw_hosts_arg.split(',') if h.strip()]
    elif isinstance(raw_hosts_arg, (list, tuple)) and raw_hosts_arg:
        relay_hosts_prep = [str(h).strip() for h in raw_hosts_arg if str(h).strip()]
    else:
        relay_hosts_prep = inv_hosts
    relay_count = int(
        getattr(args, 'relay_count', None)
        or inv_count
        or template.get('relay_count', 3)
        or 3
    )
    if relay_count < 3:
        raise SystemExit(f'--relay-count must be >= 3, got {relay_count}')
    voter_count_prep = min(len(etcd_info['nodes']), 5 if len(etcd_info['nodes']) >= 5 else 3)
    seeds.update(
        _provision_relay_identities(
            work,
            relay_count=relay_count,
            control_seed=seeds['control-service'],
            voter_count=voter_count_prep,
        )
    )

    pki_info = None
    _prep_tls_on = bool(
        getattr(args, 'run_pki', False)
        or getattr(args, 'enable_tls', False)
        or getattr(args, 'production', False)
    )
    if _prep_tls_on:
        from urllib.parse import urlsplit as _urlsplit
        from mesh.runtime.backbone.tls import generate_run_ca, issue_run_cert
        run_gen_bytes = bytes.fromhex(str(ident['run_genesis_id']))
        pki_info = generate_run_ca(work / 'pki', run_genesis_id=run_gen_bytes)
        pki_info['run_genesis_digest_hex'] = run_gen_bytes.hex()
        etcd_voter_certs: dict[str, dict[str, str]] = {}
        _extra_san_ips = [
            ip.strip() for ip in str(getattr(args, 'tls_san_ips', '') or '').split(',') if ip.strip()
        ]
        for _ei_idx, _enode in enumerate(etcd_info.get('nodes') or ()):
            _ehost = _urlsplit(str(_enode.get('client', ''))).hostname or '127.0.0.1'
            _san_ips = ['127.0.0.1']
            _san_dns = ['localhost']
            for _cand_h in [_ehost, *_extra_san_ips]:
                try:
                    import ipaddress as _ipaddr
                    _ipaddr.ip_address(_cand_h)
                    if _cand_h not in _san_ips:
                        _san_ips.append(_cand_h)
                except ValueError:
                    if _cand_h and _cand_h not in _san_dns:
                        _san_dns.append(_cand_h)
            etcd_voter_certs[str(_ei_idx)] = issue_run_cert(
                work / 'pki' / 'etcd_voters',
                name=str(_enode.get('name') or f'etcd-{_ei_idx}'),
                role='store_voter',
                run_genesis_id=run_gen_bytes,
                ca_cert_path=pki_info['ca_cert_path'],
                ca_key_path=pki_info['ca_key_path'],
                san_ips=_san_ips,
                san_dns=_san_dns,
                is_server=True,
                is_client=True,
            )
        pki_info['etcd_voters'] = etcd_voter_certs
        _host_certs_spec = _per_host_certs_spec(args, pki_info)
        if _host_certs_spec is not None:
            # one control store client certificate per host (ops/launch/fine3/fleet/hostcerts.py): this host's own
            # at the path below, every other host's under pki/control_client/hosts/<host>/
            from ops.launch.fine3.fleet import hostcerts as _hostcerts
            pki_info['control_client'] = _hostcerts.issue_control_clients(work, pki_info, _host_certs_spec)
            pki_info['host_certs'] = _hostcerts.record(_host_certs_spec)
        else:
            pki_info['control_client'] = issue_run_cert(
                work / 'pki' / 'control_client',
                name='control-client',
                role='control_client',
                run_genesis_id=run_gen_bytes,
                ca_cert_path=pki_info['ca_cert_path'],
                ca_key_path=pki_info['ca_key_path'],
                san_ips=['127.0.0.1'],
                san_dns=['localhost'],
                is_server=False,
                is_client=True,
            )

    # Provision replica service identity only when canon_server mode is selected
    if data_source == S.DATA_SOURCE_CANON_SERVER:
        replica_seed = os.urandom(32)
        replica_seed_path = key_dir / 'canon-replica.seed'
        replica_seed_path.write_bytes(replica_seed)
        try:
            os.chmod(replica_seed_path, 0o600)
        except OSError:
            pass
        (key_dir / 'canon-replica.pub').write_bytes(envelope.pubkey_of_seed(replica_seed))

    n_val_pre = int(getattr(args, 'open_admission_validators', 0) or 0)
    val_pub_jsons_pre = list(getattr(args, 'validator_pubkey_json', None) or [])
    if val_pub_jsons_pre and n_val_pre <= 0:
        n_val_pre = len(val_pub_jsons_pre)
    participant_names = _validate_open_admission_prepare_participants(
        open_admission_validators=n_val_pre,
        participants_arg=getattr(args, 'participants', None),
        reserve_participants_arg=getattr(args, 'reserve_participants', ''),
    )
    for pname in participant_names:
        seeds[pname] = _provision_identity(work / 'participants' / pname, label=pname, key_dir=key_dir)
    mac_placeholder_seed = os.urandom(32)
    mac_placeholder_pub = envelope.pubkey_of_seed(mac_placeholder_seed)

    shape_id = template['shape']
    opt_flag = bool(template.get('optimized_recipe', True))
    ord_flag = bool(template.get('ordered_reductions', False))
    # Sealed model.join_transport: what the join export need not carry as it is ('' = everything, the base).
    join_transport = '+'.join(S.join_transport_features(template.get('join_transport') or ''))
    geom = dict(template['geometry'])
    total_blocks = int(geom['B'])

    # Package metadata & digest
    package_meta = {
        'v': 1,
        'kind': 'fine3-p12-production-package',
        'execution_profile': 'production',
        'shape_id': shape_id,
        'optimized_recipe': opt_flag,
        'ordered_reductions': ord_flag,
    }
    package_path = work / 'package-metadata.json'
    package_path.write_text(json.dumps(package_meta, sort_keys=True), encoding='utf-8')
    package_digest = hashlib.sha256(package_path.read_bytes()).digest()
    package_cid = ids.CID_PREFIX + package_digest

    # Seal corpus on the single selected data_source (canon_server vs tile_exporter).
    control_seed = (key_dir / 'control-service.seed').read_bytes()
    control_pub = envelope.pubkey_of_seed(control_seed)
    corpus_cfg = template.get('corpus') or {'seq_len': 4096, 'tile_tokens': 65536, 'part_tokens': 65536}
    seq_len = int(corpus_cfg.get('seq_len', 4096))
    tile_tokens = int(corpus_cfg.get('tile_tokens', 65536))
    part_tokens = int(corpus_cfg.get('part_tokens', 65536))

    canon_prep_info = None
    if data_source == S.DATA_SOURCE_CANON_SERVER:
        from mesh.data.canon_schedule import (
            S1_ADMITTED_STAGE_TOKENS,
            build_stage_manifest,
            verify_manifest,
        )
        from mesh.data.canon_server import generate_self_signed_tls
        from mesh.data.canon_trust import (
            build_run_canon_policy,
            sign_canon_manifest,
            sign_mix_weights,
            verify_mix_weights,
        )

        canon_root = Path(args.canon_root).resolve()
        val_dir = Path(args.val_dir).resolve() if getattr(args, 'val_dir', None) else None
        if val_dir is None or not val_dir.is_dir():
            raise SystemExit('--canon-root requires --val-dir containing sealed validation artifacts')
        cidx_cache_dir = (
            Path(args.cidx_cache_dir).resolve()
            if getattr(args, 'cidx_cache_dir', None)
            else (work / 'cidx_cache')
        )
        cidx_cache_dir.mkdir(parents=True, exist_ok=True)
        canon_stage = work / 'canon_stage'
        if canon_stage.exists():
            shutil.rmtree(canon_stage)
        canon_stage.mkdir(parents=True, exist_ok=True)

        canon_cfg = template.get('canon') or {}
        stage_name = str(canon_cfg.get('stage', 'S1'))
        stage_tokens_target = int(
            getattr(args, 'stage_tokens', 0)
            or canon_cfg.get('stage_tokens')
            or S1_ADMITTED_STAGE_TOKENS
        )

        signed_mix_env = None
        signed_mix_path = None
        if getattr(args, 'signed_mix_weights', None):
            signed_mix_env = Path(args.signed_mix_weights).resolve().read_bytes()
            verify_mix_weights(
                signed_mix_env,
                control_pubkey=control_pub,
                expected_binding=ident,
                expected_stage=stage_name,
            )
            signed_mix_path = canon_stage / 'canon-mix-weights.cbor'
            signed_mix_path.write_bytes(signed_mix_env)
        elif getattr(args, 'mix_weights_json', None):
            raw_mw = json.loads(Path(args.mix_weights_json).resolve().read_text(encoding='utf-8'))
            if isinstance(raw_mw, dict) and raw_mw.get('stage'):
                stage_name = str(raw_mw['stage']).strip()
            if isinstance(raw_mw, dict) and raw_mw.get('stage_tokens') is not None and not getattr(args, 'stage_tokens', 0):
                stage_tokens_target = int(raw_mw['stage_tokens'])
            mw_map = raw_mw['weights'] if isinstance(raw_mw, dict) and isinstance(raw_mw.get('weights'), dict) else {
                k: v for k, v in raw_mw.items()
                if k not in ('v', 'stage', 'stage_tokens', 'total_tokens', 'weight_scale', 'run_id', 'run_genesis_id', 'lineage_id', 'schema', 'notes', 'domain_shares')
                and not str(k).startswith('_')
            }
            signed_mix_env = sign_mix_weights(
                mw_map,
                binding=ident,
                stage=stage_name,
                stage_tokens=stage_tokens_target,
                seed=control_seed,
            )
            signed_mix_path = canon_stage / 'canon-mix-weights.cbor'
            signed_mix_path.write_bytes(signed_mix_env)

        if getattr(args, 'canon_manifest', None):
            mp = Path(args.canon_manifest).resolve()
            mraw = mp.read_bytes()
            try:
                manifest_obj = json.loads(mraw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                env_doc = cbor.decode(mraw)
                body_raw = env_doc['body'] if isinstance(env_doc, dict) else None
                body = cbor.decode(body_raw) if isinstance(body_raw, (bytes, bytearray)) else body_raw
                mjson = body.get('manifest_json') if isinstance(body, dict) else None
                if not isinstance(mjson, (bytes, bytearray)):
                    raise SystemExit(f'REFUSED_DIGEST: invalid signed canon manifest envelope: {mp}')
                manifest_obj = json.loads(bytes(mjson).decode('utf-8'))
            verify_manifest(manifest_obj)
            # Reuse sibling pre-sealed Mode-1 *.file_roots.json (1.3 MiB) if present so
            # canon-server origin boots in seconds without rebuilding .cidx files on startup.
            for _fr_dir in (mp.parent / 'file_roots', mp.parent):
                if _fr_dir.is_dir():
                    for _fr_src in _fr_dir.glob('*.file_roots.json'):
                        _fr_dst = cidx_cache_dir / _fr_src.name
                        if not _fr_dst.exists():
                            shutil.copy2(_fr_src, _fr_dst)
            # Always take stage_tokens from the manifest itself, never a template constant.
            stage_tokens_target = int(manifest_obj['stage_tokens'])
            stage_name = str(manifest_obj.get('stage') or stage_name)
            if signed_mix_env is not None:
                vw = verify_mix_weights(
                    signed_mix_env,
                    control_pubkey=control_pub,
                    expected_binding=ident,
                    expected_stage=stage_name,
                )
                if manifest_obj.get('mix_weights_cid') and str(manifest_obj.get('mix_weights_cid', '')) != vw['cid'].hex():
                    raise SystemExit('REFUSED_DIGEST: --canon-manifest mix_weights_cid differs from signed mix weights')
        else:
            val_contracts_file = val_dir / 'val_contracts.json'
            if val_contracts_file.is_file():
                val_contracts = json.loads(val_contracts_file.read_text(encoding='utf-8'))
            else:
                val_contracts = {}
                for sidecar in sorted(val_dir.glob('*.u32.bin.json')):
                    vname = sidecar.name[:-len('.u32.bin.json')]
                    raw_side = sidecar.read_bytes()
                    row = json.loads(raw_side.decode('utf-8'))
                    row.setdefault('sidecar_sha256', hashlib.sha256(raw_side).hexdigest())
                    val_contracts[vname] = row
            if not val_contracts:
                raise SystemExit(f'no val_contracts.json or *.u32.bin.json validation sidecars found in {val_dir}')
            manifest_obj = build_stage_manifest(
                canon_root,
                stage=stage_name,
                target_stage_tokens=stage_tokens_target,
                val_contracts=val_contracts,
                seal_block_merkle=True,
                merkle_cache_dir=cidx_cache_dir,
                allow_planned_late_reservation=(signed_mix_env is None),
                signed_mix_weights_env=signed_mix_env,
                control_pubkey=control_pub if signed_mix_env is not None else None,
                expected_binding=ident if signed_mix_env is not None else None,
            )
            if signed_mix_env is not None:
                vw_check = verify_mix_weights(
                    signed_mix_env,
                    control_pubkey=control_pub,
                    expected_binding=ident,
                    expected_stage=stage_name,
                )
                expected_w = vw_check['weights']
                realised_w = {str(m['member']): int(m['weight_int']) for m in (manifest_obj.get('members') or [])}
                if set(realised_w) != set(expected_w) or any(realised_w[k] != int(expected_w[k]) for k in expected_w):
                    diffs = [
                        f'{k}: mix={int(expected_w[k])} != realised={realised_w.get(k)}'
                        for k in sorted(expected_w)
                        if realised_w.get(k) != int(expected_w[k])
                    ]
                    raise SystemExit(
                        f'REFUSED_CANON_MIX_MISMATCH: staged manifest realised weight_int differs from mix: {"; ".join(diffs[:10])}'
                    )
            _dom_tot: dict[str, int] = {}
            _grand_w = 0
            for _m in (manifest_obj.get('members') or []):
                _wi = int(_m.get('weight_int', 0) or 0)
                if _wi > 0:
                    _d = str(_m.get('plan_domain') or _m.get('domain') or 'unknown')
                    _dom_tot[_d] = _dom_tot.get(_d, 0) + _wi
                    _grand_w += _wi
            if _grand_w > 0:
                _shares = {d: round(100.0 * v / _grand_w, 4) for d, v in sorted(_dom_tot.items())}
                print(f'CANON_MIX_DOMAIN_SHARES {json.dumps(_shares, sort_keys=True)}', flush=True)

        signed_manifest_env = sign_canon_manifest(manifest_obj, binding=ident, seed=control_seed)
        signed_manifest_path = canon_stage / 'canon-manifest.cbor'
        signed_manifest_path.write_bytes(signed_manifest_env)
        bound_manifest_obj = json.loads(
            cbor.decode(cbor.decode(signed_manifest_env)['body'])['manifest_json'].decode('utf-8')
        )
        staged_manifest_json = canon_stage / 'canon-manifest.json'
        staged_manifest_json.write_text(json.dumps(bound_manifest_obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')

        san_ips = [ip.strip() for ip in (getattr(args, 'tls_san_ips', None) or '127.0.0.1').split(',') if ip.strip()]
        if pki_info is not None and _per_host_certs_spec(args, pki_info) is not None:
            # one corpus server certificate per corpus host, each naming its own addresses only (hostcerts.py);
            # the pin every verifier holds stays the run CA's digest
            from ops.launch.fine3.fleet import hostcerts as _hostcerts
            origin_cert = _hostcerts.issue_corpus_servers(work, pki_info, _per_host_certs_spec(args, pki_info))
            tls_cert = Path(origin_cert['cert_path'])
            tls_key = Path(origin_cert['key_path'])
            tls_sha256 = bytes.fromhex(pki_info['ca_sha256_hex'])
        elif pki_info is not None:
            from mesh.runtime.backbone.tls import issue_run_cert
            origin_cert = issue_run_cert(
                work / 'tls',
                name='canon-origin',
                role='corpus_origin',
                run_genesis_id=bytes.fromhex(pki_info['run_genesis_digest_hex']),
                ca_cert_path=pki_info['ca_cert_path'],
                ca_key_path=pki_info['ca_key_path'],
                san_ips=san_ips,
                san_dns=['localhost'],
            )
            tls_cert = Path(origin_cert['cert_path'])
            tls_key = Path(origin_cert['key_path'])
            tls_sha256 = bytes.fromhex(pki_info['ca_sha256_hex'])
        else:
            tls_cert, tls_key, tls_sha256 = generate_self_signed_tls(work / 'tls', san_ips=san_ips)

        urls = [u.strip().rstrip('/') for u in (getattr(args, 'block_server_urls', None) or '').split(',') if u.strip()]
        if not urls:
            raise SystemExit(
                '--canon-root requires --block-server-urls '
                '(e.g. https://10.0.2.1:9601,https://10.0.2.1:9600)'
            )
        bpg_arg = getattr(args, 'blocks_per_grant', None)
        eval_every_arg = getattr(args, 'eval_every_steps', None)
        eval_win_arg = getattr(args, 'eval_windows_per_node', None)
        _canon_kw = dict(_SPK.canon_policy_kwargs(args))
        if 'grant_shards' not in _canon_kw and int(canon_cfg.get('grant_shards', 1) or 1) > 1:
            _canon_kw['grant_shards'] = int(canon_cfg['grant_shards'])
        policy_map = build_run_canon_policy(
            signed_manifest_env=signed_manifest_env,
            manifest=bound_manifest_obj,
            block_server_urls=urls,
            server_tls_sha256=tls_sha256,
            blocks_per_grant=int(bpg_arg if bpg_arg is not None else canon_cfg.get('blocks_per_grant', 4)),
            eval_every_steps=int(eval_every_arg if eval_every_arg is not None else canon_cfg.get('eval_every_steps', 1000)),
            eval_windows_per_node=int(eval_win_arg if eval_win_arg is not None else canon_cfg.get('eval_windows_per_node', 8)),
            corrupt_quarantine_threshold=int(canon_cfg.get('corrupt_quarantine_threshold', 2)),
            **_canon_kw,
        )
        policy_json = dict(policy_map)
        _canon_extra = dict(_SPK.canon_policy_extra(args))
        if 'grant_runtime' not in _canon_extra and isinstance(canon_cfg.get('grant_runtime'), dict):
            _canon_extra['grant_runtime'] = dict(canon_cfg['grant_runtime'])
        policy_json.update(_canon_extra)
        for bf in (
            'manifest_cid',
            'manifest_digest',
            'manifest_merkle_root',
            'tokenizer_sha256',
            'server_tls_sha256',
            'mix_weights_cid',
            'mix_weights_sha256',
        ):
            if bf in policy_json:
                policy_json[bf] = policy_json[bf].hex()
        policy_json['val_digests'] = [
            {
                **vr,
                'sha256': vr['sha256'].hex(),
                'sidecar_sha256': vr['sidecar_sha256'].hex(),
            }
            for vr in policy_map['val_digests']
        ]
        source_digest = bytes.fromhex(str(bound_manifest_obj['manifest_sha256']))
        corpus_members = []
        manifest_path = signed_manifest_path
        table_path = ''
        canon_prep_info = {
            'canon_root': str(canon_root),
            'manifest_json_path': str(staged_manifest_json),
            'signed_manifest_path': str(signed_manifest_path),
            **({'signed_mix_weights_path': str(signed_mix_path)} if signed_mix_path is not None else {}),
            'val_dir': str(val_dir),
            'cidx_cache_dir': str(cidx_cache_dir),
            'tls_cert': str(tls_cert),
            'tls_key': str(tls_key),
            'tls_sha256': tls_sha256.hex(),
            'block_server_urls': urls,
            'policy': policy_json,
        }
    else:
        tokens_per_shard = int(args.shard_tokens or corpus_cfg['shard_tokens_per_node'])
        n_shards = len(participant_names) if participant_names else max(2, int(template['geometry']['B']))
        shard_names = [f'shard_{i}' for i in range(n_shards)]
        assert dataset_path is not None
        corpus_members = _slice_corpus_shards(dataset_path, work / 'members', shard_names, tokens_per_shard)
        source_digest = hashlib.sha256(b''.join(Path(m['path']).read_bytes() for m in corpus_members)).digest()

        from mesh.data.tiles import CorpusMember, seal_corpus
        corpus_stage = work / 'corpus_stage'
        if corpus_stage.exists():
            shutil.rmtree(corpus_stage)
        corpus_stage.mkdir(parents=True, exist_ok=True)
        sealed_corpus = seal_corpus(
            [CorpusMember(m['name'], Path(m['path']), int(m['n_tokens'])) for m in corpus_members],
            ident,
            seq_len=seq_len,
            tile_tokens=tile_tokens,
            part_tokens=part_tokens,
            seed=control_seed,
            output_dir=corpus_stage,
        )
        manifest_path = corpus_stage / 'corpus-manifest.cbor'
        table_path = corpus_stage / 'corpus-member-table.cbor'

    # Emit preparation manifest with participant pubkeys and exact binding so qualification & export can run!
    from mesh.runtime.fleet_formats.tensors import pack as _pack
    from mesh.runtime.fleet_native_shape import descriptor as _shape_descriptor
    shape_raw = _pack(_shape_descriptor(shape_id, optimized_recipe=opt_flag))
    shape_cid = ids.cid(shape_raw)

    class_overrides: dict[str, str] = {}
    for entry in (getattr(args, 'participant_classes', '') or '').split(','):
        entry = entry.strip()
        if not entry:
            continue
        if '=' not in entry:
            raise SystemExit(f'Invalid --participant-classes entry {entry!r} (expected name=class)')
        k, v = entry.split('=', 1)
        class_overrides[k.strip()] = v.strip()

    participants_meta = []
    for idx, pname in enumerate(participant_names):
        pub = (key_dir / f'{pname}.pub').read_bytes()
        cap_class = class_overrides.get(pname, 'spark-gb10-128')
        if cap_class not in ('spark-gb10-128', 'm5max-128'):
            raise SystemExit(f'Unsupported capacity class {cap_class!r} for participant {pname!r}')
        participants_meta.append({
            'name': pname,
            'participant_id': ids.participant_id(pub),
            'peer_id': ids.peer_id(pub).hex(),
            'incarnation': 1,
            'block': idx,
            'composer_id': idx,
            'pubkey_file': str(key_dir / f'{pname}.pub'),
            'volume': str(work / 'participants' / pname),
            'capacity_class': cap_class,
        })

    reserved_meta = []
    seen_names = set(participant_names)
    for entry in (getattr(args, 'reserve_participants', '') or '').split(','):
        entry = entry.strip()
        if not entry:
            continue
        if '=' in entry:
            rname, rclass = entry.split('=', 1)
            rname, rclass = rname.strip(), rclass.strip()
        else:
            rname, rclass = entry, 'spark-gb10-128'
        if not rname or rname in seen_names:
            raise SystemExit(f'Duplicate or invalid reserved participant name {rname!r}')
        if rclass not in ('spark-gb10-128', 'm5max-128'):
            raise SystemExit(f'Unsupported capacity class {rclass!r} for reserved participant {rname!r}')
        seen_names.add(rname)
        rseed_path = key_dir / f'{rname}.seed'
        rpub_path = key_dir / f'{rname}.pub'
        rseed = os.urandom(32)
        rpub = envelope.pubkey_of_seed(rseed)
        fd = os.open(rseed_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, rseed)
            os.fsync(fd)
        finally:
            os.close(fd)
        rpub_path.write_bytes(rpub)
        reserved_meta.append({
            'name': rname,
            'participant_id': ids.participant_id(rpub),
            'peer_id': ids.peer_id(rpub).hex(),
            'incarnation': 1,
            'pubkey_file': str(rpub_path),
            'seed_file': str(rseed_path),
            'capacity_class': rclass,
        })
    reserved_meta.sort(key=lambda row: row['participant_id'])
    owner_base = (max(int(p['block']) for p in participants_meta) + 1) if participants_meta else 0
    for r_idx, rrow in enumerate(reserved_meta):
        rrow['composer_id'] = owner_base + r_idx

    from mesh.control import native_lr_schedule as _nls
    lr_schedule_cfg = _nls.extract_from_template(template)
    lr_schedule_json = getattr(args, 'lr_schedule_json', None)
    measured_tok_s = float(getattr(args, 'measured_tok_s', 0.0) or 0.0)
    if lr_schedule_json:
        raw_lr = json.loads(Path(lr_schedule_json).read_text(encoding='utf-8'))
        lr_schedule_cfg = _nls.validate_config(_nls.strip_template_comments(raw_lr))
    elif measured_tok_s > 0.0:
        lr_schedule_cfg = _nls.build_fine3_production_schedule(
            measured_fleet_tok_s=measured_tok_s,
            run_days=float(getattr(args, 'run_days', _nls.FINE3_DEFAULT_RUN_DAYS)),
            warmup_hours=float(getattr(args, 'warmup_hours', _nls.FINE3_DEFAULT_WARMUP_HOURS)),
            peak_lr=float(getattr(args, 'lr_peak', _nls.FINE3_PEAK_LR)),
        )
    if getattr(args, 'lr_warmup_tokens', 0):
        if lr_schedule_cfg is None:
            raise SystemExit('--lr-warmup-tokens requires a template with native_lr_schedule/production_lr_schedule')
        lr_schedule_cfg = dict(lr_schedule_cfg, warmup_tokens=int(args.lr_warmup_tokens))
        lr_schedule_cfg = _nls.validate_config(lr_schedule_cfg)

    cred_validity = CV.extract_from_template(template)
    join_cert_cap_ms = (
        S.join_cert_max_lifetime_ms(template)
        if 'join_cert_max_lifetime_ms' in template and template['join_cert_max_lifetime_ms'] is not None
        else None
    )

    open_admit_cfg = None
    val_pub_jsons = list(getattr(args, 'validator_pubkey_json', None) or [])
    n_val = int(getattr(args, 'open_admission_validators', 0) or 0)
    if val_pub_jsons or n_val > 0:
        from mesh.control import open_admission as _OA
        from mesh.control.open_admission_cli import _write_0600 as _oa_write_0600
        val_entries = []
        if val_pub_jsons:
            # Public-keys-only collection from independently provisioned validator hosts (Item 6/7)
            for jp in val_pub_jsons:
                raw_doc = json.loads(Path(jp).resolve().read_text(encoding='utf-8'))
                items = raw_doc if isinstance(raw_doc, list) else (raw_doc.get('validators') if isinstance(raw_doc, dict) and 'validators' in raw_doc else [raw_doc])
                for item in items:
                    vid = str(item['validator_id']).strip()
                    phex = str(item.get('pubkey') or item['pubkey_hex']).strip()
                    if len(bytes.fromhex(phex)) != 32:
                        raise SystemExit(f'validator {vid!r} pubkey must be 32 bytes')
                    val_entries.append({'validator_id': vid, 'pubkey': phex})
            val_entries = sorted(val_entries, key=lambda e: e['validator_id'])
            n_val = len(val_entries)
            if n_val < 1:
                raise SystemExit('--validator-pubkey-json produced zero validator entries')
        else:
            raise SystemExit(
                'REFUSED_ONE_HOST_VALIDATOR_KEYS: --open-admission-validators without --validator-pubkey-json '
                'is removed (Item 7); provision each validator independently on its own host directory with '
                "'launch_common.py init-validator --validator-id <id> --validator-dir <dir>' and pass "
                '--validator-pubkey-json'
            )
        q_thresh = int(getattr(args, 'open_admission_quorum', 0) or ((n_val // 2) + 1))
        if not (1 <= q_thresh <= n_val):
            raise SystemExit(f'--open-admission-quorum {q_thresh} must be in 1..{n_val}')
        rev_op_pubs: list[str] = []
        raw_rev_ops = list(getattr(args, 'revocation_operator_pubkey', None) or [])
        for op_spec in raw_rev_ops:
            p_cand = Path(op_spec)
            if p_cand.is_file():
                b = p_cand.read_bytes()
                if len(b) == 32:
                    rev_op_pubs.append(b.hex())
                else:
                    rev_op_pubs.append(bytes.fromhex(b.decode('utf-8').strip()).hex())
            else:
                b = bytes.fromhex(str(op_spec).strip())
                if len(b) != 32:
                    raise SystemExit('--revocation-operator-pubkey must be 32-byte hex or .pub file')
                rev_op_pubs.append(b.hex())
        if not rev_op_pubs:
            op_seed_path = key_dir / 'revocation-operator.seed'
            op_pub_path = key_dir / 'revocation-operator.pub'
            if op_seed_path.is_file():
                op_seed = op_seed_path.read_bytes()
            else:
                op_seed = os.urandom(32)
                _oa_write_0600(op_seed_path, op_seed)
            op_pub = _OA.public_from_seed(op_seed)
            op_pub_path.write_bytes(op_pub)
            rev_op_pubs = [op_pub.hex()]
        rev_op_pubs = sorted(set(rev_op_pubs))
        coord_pubs: list[str] = []
        raw_coord_pubs = list(getattr(args, 'coordinator_pubkey', None) or [])
        for c_spec in raw_coord_pubs:
            p_cand = Path(c_spec)
            if p_cand.is_file():
                b = p_cand.read_bytes()
                if len(b) == 32:
                    coord_pubs.append(b.hex())
                else:
                    coord_pubs.append(bytes.fromhex(b.decode('utf-8').strip()).hex())
            else:
                b = bytes.fromhex(str(c_spec).strip())
                if len(b) != 32:
                    raise SystemExit('--coordinator-pubkey must be 32-byte hex or .pub file')
                coord_pubs.append(b.hex())
        if not coord_pubs:
            coord_seed_path = key_dir / 'admission-coordinator.seed'
            coord_pub_path = key_dir / 'admission-coordinator.pub'
            if coord_seed_path.is_file():
                coord_seed = coord_seed_path.read_bytes()
            else:
                coord_seed = os.urandom(32)
                _oa_write_0600(coord_seed_path, coord_seed)
            coord_pub = _OA.public_from_seed(coord_seed)
            coord_pub_path.write_bytes(coord_pub)
            coord_pubs = [coord_pub.hex()]
        coord_pubs = sorted(set(coord_pubs))
        raw_tpl_classes = str(getattr(args, 'class_template_classes', '') or '').strip()
        if raw_tpl_classes:
            tpl_classes = [c.strip() for c in raw_tpl_classes.split(',') if c.strip()]
        else:
            tpl_classes = list(template.get('allowed_capacity_classes') or ['spark-gb10-128', 'm5max-128'])
        raw_oa_max = int(getattr(args, 'open_admission_max_nodes', 0) or 0)
        oa_max_nodes = raw_oa_max if raw_oa_max > 0 else int(template.get('max_nodes', 1000))
        oa_class_limits = _parse_class_limits(getattr(args, 'open_admission_class_limits', ''))
        oa_class_min_available = _parse_class_min_available_gib(
            getattr(args, 'open_admission_class_min_available_gib', ''))
        open_admit_cfg = {
            'v': 1,
            'enabled': True,
            'allow_zero_learners': True,
            'validators': val_entries,
            'quorum_threshold': q_thresh,
            'default_record_ttl_ms': _OA.DEFAULT_RECORD_TTL_MS,
            'max_record_ttl_ms': _OA.MAX_RECORD_TTL_MS,
            'require_attestation': bool(getattr(args, 'open_admission_require_attestation', False)),
            'attestation_allowlist_mode': 'validator_signed',
            'max_nodes': oa_max_nodes,
            'revocation_operator_pubkeys': rev_op_pubs,
            'coordinator_pubkeys': coord_pubs,
            **({'class_limits': oa_class_limits} if oa_class_limits is not None else {}),
            **({'class_min_available_gib': oa_class_min_available} if oa_class_min_available is not None else {}),
            'class_template_classes': tpl_classes,
        }

    prep_info = {
        'production': bool(getattr(args, 'production', False)),
        'run_mode': _prep_run_mode,
        'genesis_nonce': _prep_genesis_nonce,
        'binding': ident,
        'template_path': str(template_path),
        'now_ms': now_ms,
        'shape_id': shape_id,
        'shape_cid': shape_cid.hex(),
        'package_digest': package_digest.hex(),
        'package_digest_str': f'sha256:{package_digest.hex()}',
        'source_digest': source_digest.hex(),
        'total_blocks': total_blocks,
        'optimized_recipe': opt_flag,
        'ordered_reductions': ord_flag,
        **({'join_transport': join_transport} if join_transport else {}),
        **({'data_source': data_source} if canon_prep_info is not None else {}),
        'corpus': {
            'seq_len': seq_len,
            'tile_tokens': tile_tokens,
            'part_tokens': part_tokens,
            'members': corpus_members,
            'manifest_path': str(manifest_path),
            'member_table_path': str(table_path),
        },
        **({'canon_corpus': canon_prep_info} if canon_prep_info is not None else {}),
        **_SPK.prep_info_entry(args),
        'participants': participants_meta,
        'relay_count': relay_count,
        **({'pki': pki_info} if pki_info is not None else {}),
        'reserved_participants': reserved_meta,
        'mac_placeholder_pub': mac_placeholder_pub.hex(),
        'credential_validity': cred_validity,
        'relay_count': relay_count,
        **({'relay_hosts': relay_hosts_prep} if relay_hosts_prep else {}),
        **({'tls_enabled': True} if _prep_tls_on else {}),
        **({'join_cert_max_lifetime_ms': join_cert_cap_ms} if join_cert_cap_ms is not None else {}),
        **({'native_lr_schedule': lr_schedule_cfg} if lr_schedule_cfg is not None else {}),
        **({'open_admission': open_admit_cfg} if open_admit_cfg is not None else {}),
    }
    if open_admit_cfg is not None:
        export_dir = work / 'export'
        export_dir.mkdir(parents=True, exist_ok=True)
        export_cfg = _build_export_config_for_prep(work, prep_info)
        export_cfg_path = export_dir / 'export_cfg.json'
        export_cfg_path.write_text(json.dumps(export_cfg, indent=2), encoding='utf-8')
        prep_info['export_cfg_path'] = str(export_cfg_path)
    (work / 'prep_info.json').write_text(json.dumps(prep_info, indent=2), encoding='utf-8')

    if args.stage_only:
        print(f'[prepare] STAGE_READY work_dir={work} prep_info={work / "prep_info.json"}', flush=True)
        return 0

    return _finalize_ceremony(args, work, etcd_info, template, prep_info, pxp2p_bin)


def _zero_learner_class_step_sizing(
    *,
    seq_len: int,
    accum_rows: int = 1,
    microbatch_rows: int = 1,
) -> tuple[int, int, int, int]:
    """Return ``(spark_microbatch_tokens, spark_accum, mac_microbatch_tokens, mac_accum)``.

    Both classes execute the identical effective update batch ``microbatch_rows * accum_rows * seq_len``:
    - Spark (`spark-gb10-128`) pulls ``microbatch_rows * accum_rows`` rows per step and loops internally
      (``accumulation=1``).
    - Mac (`m5max-128`) pulls ``microbatch_rows`` rows per microstep and accumulates ``accum_rows``
      microsteps in ``GradientWindow`` (``accumulation=accum_rows``).
    """
    a = max(1, int(accum_rows))
    mb = max(1, int(microbatch_rows))
    s = int(seq_len)
    return (s * mb * a, 1, s * mb, a)


def _build_export_config_for_prep(
    work: Path,
    prep_info: dict,
    *,
    class_template_classes: list[str] | None = None,
    accumulation: int = 1,
    accumulation_by_class: dict[str, int] | None = None,
    owner_host_genesis_bank_dir: str | None = None,
    from_backbone_checkpoint: str | None = None,
) -> dict:
    """Build export_genesis config directly from staged prep_info.

    When open_admission is sealed, emits class_templates for the run's allowed classes so
    the kit produces a joinable run without any external driver export step (H4).
    """
    export_dir = Path(work) / 'export'
    oa_prep = prep_info.get('open_admission')
    oa_enabled = isinstance(oa_prep, dict) and bool(oa_prep.get('enabled', True))
    cfg: dict = {
        'binding': prep_info['binding'],
        'shape_id': prep_info['shape_id'],
        'total_blocks': int(prep_info['total_blocks']),
        'participants': list(prep_info.get('participants') or ()),
        'control_service_pub': str(Path(work) / 'keys' / 'control-service.pub'),
        'objects_dir': str(export_dir / 'objects'),
        'work_dir': str(export_dir / 'work'),
        'accumulation': int(accumulation),
        'optimized_recipe': bool(prep_info.get('optimized_recipe', True)),
        'ordered_reductions': bool(prep_info.get('ordered_reductions', False)),
        **({'join_transport': str(prep_info['join_transport'])} if prep_info.get('join_transport') else {}),
    }
    if accumulation_by_class:
        cfg['accumulation_by_class'] = {str(k): int(v) for k, v in accumulation_by_class.items()}
    if owner_host_genesis_bank_dir:
        # trusted owner hosts: the export also writes the experts' first versions for the owner slots
        cfg['owner_host_genesis_bank_dir'] = str(owner_host_genesis_bank_dir)
    if from_backbone_checkpoint:
        cfg['from_backbone_checkpoint'] = str(from_backbone_checkpoint)
    if prep_info.get('reserved_participants') and not oa_enabled:
        cfg['reserved_participants'] = list(prep_info['reserved_participants'])
    canon_info = prep_info.get('canon_corpus')
    if isinstance(canon_info, dict) and canon_info.get('signed_manifest_path'):
        cfg['canon_manifest'] = str(canon_info['signed_manifest_path'])
    elif isinstance(prep_info.get('corpus'), dict):
        corpus = prep_info['corpus']
        if corpus.get('manifest_path'):
            cfg['manifest'] = str(corpus['manifest_path'])
            cfg['corpus_manifest'] = str(corpus['manifest_path'])
        if corpus.get('member_table_path'):
            cfg['member_table'] = str(corpus['member_table_path'])
            cfg['corpus_member_table'] = str(corpus['member_table_path'])
        if corpus.get('members') is not None:
            cfg['corpus_members'] = corpus['members']
    if prep_info.get('native_lr_schedule'):
        cfg['native_lr_schedule'] = prep_info['native_lr_schedule']
    if oa_enabled:
        tpl_classes = (
            list(class_template_classes)
            if class_template_classes
            else list(oa_prep.get('class_template_classes') or ['spark-gb10-128', 'm5max-128'])
        )
        cfg['emit_class_templates'] = True
        cfg['class_template_classes'] = tpl_classes
    return cfg


def _require_open_admission_class_templates(oa_prep: dict | None, export_meta: dict) -> None:
    if isinstance(oa_prep, dict) and bool(oa_prep.get('enabled', True)):
        templates = export_meta.get('class_templates') or []
        if not templates:
            raise SystemExit(
                'open_admission run requires class_templates in export_meta; '
                'omit --export-json to let the kit emit them or run export_genesis with emit_class_templates=True'
            )


def _run_kit_export_genesis(
    work: Path,
    prep_info: dict,
    *,
    class_template_classes: list[str] | None = None,
    accumulation: int = 1,
    accumulation_by_class: dict[str, int] | None = None,
    owner_host_genesis_bank_dir: str | None = None,
    from_backbone_checkpoint: str | None = None,
) -> Path:
    export_dir = Path(work) / 'export'
    export_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_export_config_for_prep(
        work,
        prep_info,
        class_template_classes=class_template_classes,
        accumulation=accumulation,
        accumulation_by_class=accumulation_by_class,
        owner_host_genesis_bank_dir=owner_host_genesis_bank_dir,
        from_backbone_checkpoint=from_backbone_checkpoint,
    )
    cfg_path = export_dir / 'export_cfg.json'
    out_path = export_dir / 'export_meta.json'
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    cmd = [
        sys.executable,
        '-m',
        'mesh.participant.backends.spark_native.export_genesis',
        '--config-json',
        str(cfg_path),
        '--out-json',
        str(out_path),
    ]
    proc = subprocess.run(cmd, env=dict(os.environ), check=False)
    if proc.returncode != 0:
        raise SystemExit(f'kit export_genesis failed with exit code {proc.returncode}')
    return out_path


def _cmd_finalize(args) -> int:
    work = Path(args.work_dir).resolve()
    etcd_info_path = work / 'etcd_info.json'
    if not etcd_info_path.is_file():
        raise SystemExit(
            f'REFUSED_INVALID_ETCD_CLUSTER_ID: finalize requires {etcd_info_path} written by `launch_common.py etcd` '
            'after the 3 etcd voters have formed quorum'
        )
    etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
    _raw_cid = str(etcd_info.get('cluster_id_hex', '') or '').strip()
    try:
        _cid_val = int(_raw_cid, 16) if _raw_cid else 0
    except ValueError:
        _cid_val = 0
    if _cid_val == 0:
        raise SystemExit(
            f'REFUSED_INVALID_ETCD_CLUSTER_ID: etcd_info.json has missing or zero cluster_id_hex={_raw_cid!r}; '
            'start the 3-voter etcd cluster via `launch_common.py etcd` so it writes the real cluster_id_hex before finalize'
        )
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    template_path = resolve_template_path(
        shape=getattr(args, 'shape', None) or prep_info.get('shape_id'),
        template=getattr(args, 'template', None) or prep_info.get('template_path'),
        single_node=bool(getattr(args, 'single_node', False)),
    )
    template = json.loads(template_path.read_text(encoding='utf-8'))
    pxp2p_bin = Path(args.pxp2p).resolve()
    return _finalize_ceremony(args, work, etcd_info, template, prep_info, pxp2p_bin)


def compute_sealed_lead_tokens(
    *,
    participant_count: int,
    template: dict | None = None,
    blocks_per_grant: int = 4,
    block_tokens: int = 65_536,
    max_outstanding_ranges: int = 2,
    young_outstanding_ranges: int = 1,
    open_admission: bool = False,
    lead_fleet_override: int = 0,
) -> tuple[int, int, int]:
    """Compute (lead_fleet_tokens, lead_young_tokens, lead_young_inc_tokens) for a RunObject.

    - A default two-learner sealed finalize (open_admission=False, participant_count <= 2,
      no explicit override, 4-block grants) returns (1_000_000, 1_000_000, 1_000_000),
      matching 589306942 exactly.
    - Scaled fleets (open_admission=True or participant_count > 2) or large grant sizes
      derive lead caps from grant size (blocks_per_grant * block_tokens) * outstanding ranges
      * fleet size with 25% headroom so 16-block grants never hit REFUSED_LEAD.
    """
    base = 1_000_000
    bpg = max(1, int(blocks_per_grant or 4))
    btok = max(1, int(block_tokens or 65_536))
    grant_tok = bpg * btok
    max_out = max(1, int(max_outstanding_ranges or 2))
    young_out = max(1, int(young_outstanding_ranges or 1))
    young_inc_needed = max(base, int((young_out * grant_tok * 5 + 3) // 4))

    if int(lead_fleet_override or 0) > 0:
        ov = int(lead_fleet_override)
        return ov, ov, min(ov, young_inc_needed)

    tpl_max = int((template or {}).get('max_nodes', 0) or 0)
    if open_admission:
        fleet_n = max(int(participant_count or 0), tpl_max, 2)
    else:
        fleet_n = max(int(participant_count or 0), 2)
        if fleet_n <= 2 and grant_tok * max_out <= base:
            return base, base, base

    fleet_lead = max(base, int((fleet_n * max_out * grant_tok * 5 + 3) // 4))
    young_lead = max(base, int((fleet_n * young_out * grant_tok * 5 + 3) // 4))
    return fleet_lead, young_lead, young_inc_needed


def _validate_ownership_epochs_finalize_spec(spec: dict, prep_info: dict) -> None:
    """Fail-closed finalize check for sealed ``ownership_epochs``.

    Refuses pre-sealed participants/reserves and refuses missing or invalid validator quorum
    whenever ``ownership_epochs.enabled`` is True (never silently downgrades to off).
    """
    oe_cfg = spec.get('ownership_epochs')
    if not isinstance(oe_cfg, dict) or oe_cfg.get('enabled') is not True:
        return
    _ni = spec.get('native_initialization')
    _nc = spec.get('native_capability_v4')
    if (
        prep_info.get('participants')
        or prep_info.get('reserved_participants')
        or (isinstance(_ni, dict) and bool(_ni.get('subjects')))
        or (isinstance(_nc, dict) and bool(_nc.get('subjects')))
    ):
        raise SystemExit(
            'REFUSED_POLICY: ownership_epochs forbids pre-sealed participants or reserved identities; '
            'prepare with --participants "" and --open-admission-validators >= 3'
        )
    from mesh.control.ownership_epoch import extract_validator_quorum as _evq

    check_ro: dict = {
        'v': 2,
        'ownership_epochs': dict(oe_cfg),
    }
    if spec.get('allowed_capacity_classes'):
        check_ro['allowed_capacity_classes'] = list(spec['allowed_capacity_classes'])
    try:
        if spec.get('validator_quorum') is not None:
            vq = spec['validator_quorum']
            check_ro['validator_quorum'] = {
                'v': int(vq['v']),
                'threshold': int(vq['threshold']),
                'validators': [
                    {
                        'validator_id': str(v['validator_id']),
                        'pubkey': bytes.fromhex(v['pubkey']) if isinstance(v['pubkey'], str) else bytes(v['pubkey']),
                    }
                    for v in vq['validators']
                ],
            }
        if spec.get('open_admission') is not None:
            oa = dict(spec['open_admission'])
            if 'validators' in oa:
                oa['validators'] = [
                    {
                        'validator_id': str(v['validator_id']),
                        'pubkey': bytes.fromhex(v['pubkey']) if isinstance(v['pubkey'], str) else bytes(v['pubkey']),
                    }
                    for v in oa['validators']
                ]
            check_ro['open_admission'] = oa
        S._ownership_epochs_policy_check(check_ro)
        _evq(check_ro)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f'REFUSED_POLICY: ownership_epochs.enabled=True requires a valid sealed validator quorum: {exc}'
        ) from None


from mesh.control.trunk_authority import LEARNER_PEER_KEY_PREFIXES, learner_peer_keys as _learner_peer_keys


def _trunk_transport_flags(args) -> dict:
    """The trunk transport keys asked for on the finalize command line; empty when none was."""
    out: dict = {}
    level = getattr(args, 'trunk_publication_zstd_level', None)
    if level is not None:
        out['publication_zstd_level'] = level
    coding = getattr(args, 'trunk_offer_coding', None)
    if coding is not None:
        out['offer_coding'] = coding
    library = getattr(args, 'trunk_publication_zstd_library', None)
    if library is not None:
        out['publication_zstd_library'] = library
    grid = getattr(args, 'trunk_publication_grid', None)
    if grid is not None:
        out['publication_grid'] = _parse_publication_grid_flag(grid)
    additive = getattr(args, 'trunk_publication_additive', None)
    if additive is not None:
        out['publication_additive'] = _parse_publication_additive_flag(additive)
    router_additive = getattr(args, 'trunk_router_additive', None)
    if router_additive is not None:
        # the same map for the router fragment's gate weights (router_avg.additive_publication); no final_exact
        if len(str(router_additive).split(':')) in (6, 8) and str(router_additive).split(':')[5] != '0':
            raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-router-additive {router_additive!r}: no FINAL_EXACT part')
        out['router_additive'] = _parse_publication_additive_flag(router_additive, flag='--trunk-router-additive')
    cap = getattr(args, 'trunk_max_cohort_per_round', None)
    if cap is not None:
        out['max_cohort_per_round'] = cap
    clock = getattr(args, 'trunk_fixed_round_clock_s', None)
    if clock is not None:
        out['fixed_round_clock_s'] = str(float(clock))
    for item in (getattr(args, 'trunk_home_flag', None) or []):
        out.update(_parse_trunk_home_flag(item))
    return out


_TRUNK_HOME_FLAG_KEYS = {'publication_direct_fallback': bool, 'router_gate_bf16': bool, 'offer_send_min_kbps': int,
                         'relay_mirror_evict': bool, 'operator_pause': bool, 'offers_stay_compact': bool,
                         'relay_offer_hold_s': int, 'relay_offer_hold_max_mib': int}
# The keys the transport flags can seal, and of those the ones the launch policy table holds PROOF-ONLY (the
# table is the one place a class is written: this list used to repeat it by hand).
_TRANSPORT_FLAG_KEYS = ('publication_additive', 'router_additive', 'max_cohort_per_round', 'fixed_round_clock_s',
                        'publication_direct_fallback', 'router_gate_bf16', 'offer_send_min_kbps',
                        'relay_mirror_evict', 'operator_pause', 'offers_stay_compact',
                        'relay_offer_hold_s', 'relay_offer_hold_max_mib')
_PROOF_ONLY_TRANSPORT_FLAG_KEYS = tuple(
    k for k in _TRANSPORT_FLAG_KEYS
    if _PP.classify_key(f'legacy_trunk_home.{k}').policy_class == _PP.PolicyClass.PROOF_ONLY)


def _parse_trunk_home_flag(text) -> dict:
    """``--trunk-home-flag NAME`` (a yes) or ``--trunk-home-flag NAME=N`` (a number) for the keys of
    ``_TRUNK_HOME_FLAG_KEYS``. Refused here when the name is not one of them or the value is not valid."""
    name, _, value = str(text).partition('=')
    kind = _TRUNK_HOME_FLAG_KEYS.get(name)
    if kind is None:
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-home-flag {text!r}: known names are {sorted(_TRUNK_HOME_FLAG_KEYS)}')
    if kind is bool:
        if value not in ('', '1', 'true'):
            raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-home-flag {text!r}: {name} is a yes (no value)')
        return {name: True}
    try:
        number = int(value)
    except ValueError:
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-home-flag {text!r}: {name} needs an integer') from None
    if not 0 < number <= 1_000_000:
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-home-flag {text!r}: {name} must be 1..1000000')
    return {name: number}


def _parse_publication_additive_flag(text, flag='--trunk-publication-additive') -> dict:
    """``--trunk-publication-additive PER_BLOCK:BITS`` -> the sealed ``publication_additive`` map (for
    example ``128:1``: 128 values of every block of 4,096, a sign and one scale per block). With three
    more integers, ``PER_BLOCK:BITS:OUTLIER_X8:CAP_X8:KEEP_X256``, the bounded-remainder parameters of
    pub_additive.py are sealed too (0 = that one is not sealed; for example ``205:1:32:24:230``); a sixth
    ``1`` seals ``final_exact`` as well. Refused here when the run-object validator would refuse it."""
    from mesh.runtime.trunk_syncer import pub_additive as _pub_additive
    parts = str(text).split(':')
    try:
        if len(parts) not in (2, 5, 6, 8):
            raise ValueError('expected PER_BLOCK:BITS or PER_BLOCK:BITS:OUTLIER_X8:CAP_X8:KEEP_X256[:FINAL_EXACT[:HOT_X8:HOT_PER_BLOCK]]')
        sealed = {'v': 1, 'per_block': int(parts[0]), 'value_bits': int(parts[1])}
        if len(parts) == 8:
            # hot blocks (pub_additive.py "HOT BLOCKS"): both 0 or both set
            if (int(parts[6]) == 0) != (int(parts[7]) == 0):
                raise ValueError('HOT_X8 and HOT_PER_BLOCK are sealed together (both 0 or both set)')
            if int(parts[6]) != 0:
                sealed['hot_x8'], sealed['hot_per_block'] = int(parts[6]), int(parts[7])
        if len(parts) >= 6:
            # a sixth 1: final_exact (the FINAL record states the remainder: final_export.py)
            if parts[5] not in ('0', '1'):
                raise ValueError('FINAL_EXACT is 0 or 1')
            if parts[5] == '1':
                sealed['final_exact'] = 1
        if len(parts) >= 5:
            if (int(parts[3]) == 0) != (int(parts[4]) == 0):
                raise ValueError('CAP_X8 and KEEP_X256 are sealed together (both 0 or both set)')
            for key, raw in zip(('outlier_x8', 'remainder_cap_x8', 'remainder_keep_x256'), parts[2:]):
                if int(raw) != 0:
                    sealed[key] = int(raw)
        return _pub_additive.validate_sealed(sealed).to_sealed()
    except ValueError as exc:
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: {flag} {text!r}: {exc}')


def _parse_publication_grid_flag(text) -> dict:
    """``--trunk-publication-grid BITS:HYSTERESIS[:FLOOR]`` -> the sealed ``publication_grid`` map
    (for example ``5:0.25``). Refused here when the run-object validator would refuse it."""
    from mesh.runtime.trunk_syncer import pub_grid as _pub_grid
    parts = str(text).split(':')
    try:
        if len(parts) not in (2, 3):
            raise ValueError('expected BITS:HYSTERESIS or BITS:HYSTERESIS:FLOOR')
        h64 = float(parts[1]) * 64.0
        if h64 != int(h64):
            raise ValueError('HYSTERESIS must be a multiple of 1/64 in 0..0.5')
        value: dict = {'v': 1, 'significand_bits': int(parts[0]), 'hysteresis_64': int(h64)}
        if len(parts) == 3:
            value['floor_from_median'] = int(parts[2])
        return _pub_grid.validate_sealed(value).to_sealed()
    except ValueError as exc:
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-grid {text!r}: {exc}')


def _refuse_trunk_transport_flags_without_trunk_home(args, template) -> None:
    """The flags seal keys of legacy_trunk_home; a template without that trunk home has nowhere to put them."""
    asked = _trunk_transport_flags(args)
    if asked and template.get('trunk_authority') != S.TRUNK_AUTHORITY_LEGACY_HOME:
        raise SystemExit(
            'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-zstd-level and --trunk-offer-coding '
            f"seal keys of legacy_trunk_home; this template's trunk_authority is "
            f"{template.get('trunk_authority')!r}"
        )


def _apply_trunk_transport_flags(args, lth_tmpl: dict) -> dict:
    """Put the trunk transport keys asked for on the finalize command line into the template's
    legacy_trunk_home, from where they are sealed like every template key.

    ``--trunk-publication-zstd-level N`` -> ``publication_zstd_level`` (1..19) and
    ``--trunk-offer-coding compact1`` -> ``offer_coding``. Both may be sealed on a --production
    run. Without the flags ``lth_tmpl`` is returned as it came. A value the run-object validator
    would refuse, or one that contradicts what the template already says, is refused here.
    """
    from mesh.control import trunk_authority as _TA
    asked = _trunk_transport_flags(args)
    if 'publication_zstd_level' in asked:
        level = asked['publication_zstd_level']
        if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 19:
            raise SystemExit(
                f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-zstd-level must be 1..19, got {level!r}'
            )
    if 'publication_zstd_library' in asked:
        from mesh.runtime.trunk_syncer import zblob as _zblob
        try:
            _zblob.validate_library(asked['publication_zstd_library'])
        except ValueError as exc:
            raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-zstd-library: {exc}')
    if 'offer_coding' in asked and asked['offer_coding'] not in _TA.VALID_OFFER_CODINGS:
        raise SystemExit(
            f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-offer-coding must be one of {_TA.VALID_OFFER_CODINGS}, '
            f"got {asked['offer_coding']!r}"
        )
    if 'publication_grid' in asked and bool(getattr(args, 'production', False)):
        # finalize applies the flags after its --production refusals have read the template
        raise SystemExit(
            'REFUSED_UNPROVEN_TRUNK_TRANSPORT_KEY: legacy_trunk_home.publication_grid cannot be sealed on '
            '--production runs until a real-hardware run has used it; proof runs and trial runs '
            'on real hardware may seal it without --production'
        )
    for _key in _PROOF_ONLY_TRANSPORT_FLAG_KEYS:
        if _key in asked and bool(getattr(args, 'production', False)):
            raise SystemExit(
                f'REFUSED_UNPROVEN_TRUNK_TRANSPORT_KEY: legacy_trunk_home.{_key} cannot be sealed on '
                '--production runs until a real-hardware run has used it; proof runs and trial runs '
                'on real hardware may seal it without --production'
            )
    if 'max_cohort_per_round' in asked:
        cap = asked['max_cohort_per_round']
        if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 4096:
            raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-max-cohort-per-round must be 1..4096, got {cap!r}')
    if 'fixed_round_clock_s' in asked:
        if not 0.0 < float(asked['fixed_round_clock_s']) <= 600.0:
            raise SystemExit('REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-fixed-round-clock-s must be above 0 and at most 600')
        if 'max_cohort_per_round' not in asked and not int(lth_tmpl.get('max_cohort_per_round') or 0) > 0:
            raise SystemExit('REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-fixed-round-clock-s needs a cohort cap '
                             '(--trunk-max-cohort-per-round or legacy_trunk_home.max_cohort_per_round in the template)')
    if asked.get('publication_direct_fallback') is True and lth_tmpl.get('publication_direct') is not True:
        raise SystemExit('REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-home-flag publication_direct_fallback needs '
                         'legacy_trunk_home.publication_direct in the template')
    if 'publication_additive' in asked and (lth_tmpl.get('publication_direct') is True or 'publication_grid' in lth_tmpl
                                            or 'publication_grid' in asked or 'sync_compact' in lth_tmpl):
        raise SystemExit(
            'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-additive cannot be sealed together with '
            'publication_direct, publication_grid or sync_compact'
        )
    if 'router_additive' in asked and (lth_tmpl.get('router_gate_bf16') is True or asked.get('router_gate_bf16') is True
                                       or 'sync_compact' in lth_tmpl):
        raise SystemExit(
            'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-router-additive cannot be sealed together with '
            'router_gate_bf16 or sync_compact'
        )
    if 'publication_grid' in asked and lth_tmpl.get('exact_publication') is not True:
        raise SystemExit(
            'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-publication-grid needs legacy_trunk_home.exact_publication '
            'in the template (a version on the grid is always published as an exact delta)'
        )
    for key, value in asked.items():
        if key in lth_tmpl and lth_tmpl[key] is not None and lth_tmpl[key] != value:
            raise SystemExit(
                f'REFUSED_TRUNK_TRANSPORT_FLAG: the command line asks for legacy_trunk_home.{key}={value!r} '
                f'and the template says {lth_tmpl[key]!r}'
            )
        lth_tmpl[key] = value
    return lth_tmpl


def _admission_validator_ids_of(spec: dict) -> list[str]:
    """The validators whose admission signers get a TLS leaf at finalize: the set ``open_admission`` names,
    or, in a run that seals ``validator_quorum.rotation`` (the set is then taken out of ``open_admission``:
    ``_seal_validator_rotation``), the sealed ``validator_quorum``. Before, a rotation run got NO admission
    leaves at all, and every signer of a run that seals TLS ended at start with REFUSED_TLS_REQUIRED."""
    for block in ((spec.get('open_admission') or {}), (spec.get('validator_quorum') or {})):
        ids = [str(v['validator_id']) for v in (block.get('validators') or ())
               if isinstance(v, dict) and v.get('validator_id')]
        if ids:
            return ids
    return []


def _seal_validator_rotation(args, spec: dict) -> None:
    """``finalize --validator-rotation``: seal ``validator_quorum.rotation`` (mesh/control/validator_set.py), so
    that a validator whose key or host is lost can be replaced during the run. Two things follow from it.
    The validator set every verifier uses is the sealed ``validator_quorum`` followed by its signed chain,
    so ``open_admission`` no longer repeats the set (a set written there never rotates). And who may order a
    rotation is the run's ONE operator key, ``legacy_trunk_home.halt_resume_pubkey``: the rotation block
    carries no key list of its own, and without the operator key the flag is refused. Not given: nothing
    changes."""
    if not bool(getattr(args, 'validator_rotation', False)):
        return
    from mesh.control import validator_set as _VS

    vq, oa = spec.get('validator_quorum'), spec.get('open_admission')
    if not isinstance(vq, dict) or not isinstance(oa, dict):
        raise SystemExit('REFUSED_VALIDATOR_ROTATION: --validator-rotation needs the validators of an open-admission run '
                         '(prepare --validator-pubkey-json ... --open-admission-quorum N)')
    lth = spec.get('legacy_trunk_home')
    if not (isinstance(lth, dict) and lth.get(_VS.RUN_OPERATOR_KEY)):
        raise SystemExit('REFUSED_VALIDATOR_ROTATION: a rotation is ordered by the run\'s operator key: give finalize '
                         '--trunk-halt-resume-pubkey (legacy_trunk_home.halt_resume_pubkey) with --validator-rotation')
    if 2 * int(vq['threshold']) <= len(vq['validators']) or int(vq['threshold']) < 2:
        raise SystemExit('REFUSED_VALIDATOR_ROTATION: the quorum must be a majority of at least two validators')
    vq['rotation'] = {'v': 1}
    oa.pop('validators', None)
    oa.pop('quorum_threshold', None)
    print(f"[finalize] VALIDATOR_ROTATION_SEALED validators={len(vq['validators'])} threshold={int(vq['threshold'])} "
          f"operator_key={str(lth[_VS.RUN_OPERATOR_KEY])[:16]}... (one validator in, one out a step, ordered with the "
          'operator key and signed by a quorum of the current validators)', flush=True)


HALT_RESUME_SEED_FILE = 'halt-resume-operator.seed'
HALT_RESUME_PUB_FILE = 'halt-resume-operator.pub'


def _apply_trunk_halt_resume_pubkey(args, lth_tmpl: dict, *, work, seeds: dict) -> dict:
    """Seal ``legacy_trunk_home.halt_resume_pubkey`` at finalize (mesh/runtime/trunk_syncer/halt_resume.py):
    the operator key that alone resumes a fragment its home's circuit breaker stopped.

    ``--trunk-halt-resume-pubkey`` is the public key as 64 hex characters, a file holding it (hex text or
    the 32 raw bytes), or ``generate``: a NEW key pair written to ``<work>/keys/halt-resume-operator.seed``
    (mode 0600) and ``.pub``; the operator moves the seed off this host (the tool that signs a resume,
    resume_halted_fragment.py, reads it from a file). The key is a role of its own: one that equals the
    run's root key, control service key or ceremony operator key is refused here, and no seed of the run
    is ever reused for it. Nothing named: nothing is sealed and nothing is written."""
    from nacl.signing import SigningKey as _SigningKey

    from mesh.runtime.trunk_syncer import halt_resume as _HR

    def _refuse(msg: str):
        return SystemExit(f'REFUSED_HALT_RESUME_KEY: {msg}')

    named = getattr(args, 'trunk_halt_resume_pubkey', None)
    named = str(named).strip() if named is not None else ''
    from_template = lth_tmpl.get('halt_resume_pubkey')
    if not named and from_template is None:
        return lth_tmpl
    pub_hex = None
    if named == 'generate':
        key_dir = Path(work) / 'keys'
        seed_p, pub_p = key_dir / HALT_RESUME_SEED_FILE, key_dir / HALT_RESUME_PUB_FILE
        if pub_p.is_file():
            pub_hex = pub_p.read_text(encoding='utf-8').strip()        # this work directory made its key already
        else:
            key_dir.mkdir(parents=True, exist_ok=True)
            seed = os.urandom(32)
            if seed in set(seeds.values()):
                raise _refuse('the generated seed equals a seed of the run')
            fd = os.open(str(seed_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, seed)
            finally:
                os.close(fd)
            pub_hex = bytes(_SigningKey(seed).verify_key).hex()
            pub_p.write_text(pub_hex + '\n', encoding='utf-8')
            print(f'[finalize] HALT_RESUME_OPERATOR_KEY_GENERATED pub={pub_hex} seed_file={seed_p} '
                  '(move the seed off this host; only it can resume a halted fragment)', flush=True)
    elif named:
        if len(named) == 64 and all(c in '0123456789abcdef' for c in named):
            pub_hex = named
        else:
            path = Path(named)
            if not path.is_file():
                raise _refuse(f'--trunk-halt-resume-pubkey {named!r} is neither 64 lower case hex characters, '
                              "nor a file, nor 'generate'")
            raw = path.read_bytes()
            pub_hex = raw.hex() if len(raw) == 32 else raw.decode('utf-8', errors='replace').strip()
    if pub_hex is not None and from_template is not None and str(from_template) != pub_hex:
        raise _refuse('the command line and the template name different operator keys')
    if pub_hex is None:
        pub_hex = from_template
    try:
        pub = _HR.sealed_pubkey({'halt_resume_pubkey': pub_hex})
        _HR.check_distinct(
            pub, root_pubkey=bytes(_SigningKey(seeds['root']).verify_key),
            other={f'the {name} key of this run' if name != 'control-service' else 'the control service key':
                   bytes(_SigningKey(seed).verify_key) for name, seed in seeds.items() if name != 'root'})
    except ValueError as exc:
        raise _refuse(str(exc)) from None
    lth_tmpl['halt_resume_pubkey'] = pub_hex
    return lth_tmpl


def _apply_trunk_outer_arithmetic(args, lth_tmpl: dict) -> dict:
    """Seal ``legacy_trunk_home.outer_arithmetic`` at finalize (trunk_authority.py, merge.SyncerConfig)."""
    # Every NEW run seals the fixed-order arithmetic of the trunk outer step (outer_arithmetic = 1): the
    # published bytes are then the same on every processor type, vector width and thread count, so homes,
    # checkers and a successor home need not be one kind of host. `--trunk-outer-arithmetic 0` leaves the
    # key out (the earlier library arithmetic: every home of the run must then be one processor family,
    # one library build and one thread count). Value 0 is proof-only: refused with --production.
    arithmetic = getattr(args, 'trunk_outer_arithmetic', None)
    if arithmetic not in (None, 0, 1):
        raise SystemExit(f'REFUSED_TRUNK_TRANSPORT_FLAG: --trunk-outer-arithmetic must be 0 or 1, got {arithmetic!r}')
    if arithmetic == 0 and bool(getattr(args, 'production', False)):
        # production_policy.py: legacy_trunk_home.outer_arithmetic is REQUIRED (value 1) on a production run
        raise SystemExit(
            'REFUSED_PROOF_ONLY_FLAG: --trunk-outer-arithmetic 0 is proof-only and refused with --production '
            '(a production run seals legacy_trunk_home.outer_arithmetic = 1: its homes, checkers and '
            'successors may be different processor types)'
        )
    if arithmetic == 0:
        if lth_tmpl.get('outer_arithmetic') is not None:
            raise SystemExit(
                'REFUSED_TRUNK_TRANSPORT_FLAG: the command line asks for the library arithmetic '
                f"(--trunk-outer-arithmetic 0) and the template says outer_arithmetic={lth_tmpl['outer_arithmetic']!r}"
            )
        lth_tmpl.pop('outer_arithmetic', None)
    else:
        from mesh.control.trunk_authority import seal_new_run_defaults
        seal_new_run_defaults(lth_tmpl)   # the one table of default-sealed trunk keys (the simulator applies it too)
    return lth_tmpl


def _finalize_ceremony(args, work: Path, etcd_info: dict, template: dict, prep_info: dict, pxp2p_bin: Path) -> int:
    _sp_block = _SPK.finalize_hook(args, template, prep_info)
    _check_launch_eligibility(
        template['shape'], template, require_production=bool(getattr(args, 'production', False))
    )
    canon_info = prep_info.get('canon_corpus')
    _PP.enforce_finalize_policy(
        args,
        template,
        prep_info,
        canon_info,
        production=bool(getattr(args, 'production', False)),
        work_dir=work,
    )
    data_source = _check_data_source_policy(
        template['shape'],
        template,
        canon_mode=bool(canon_info),
        dataset_provided=(not bool(canon_info)),
        require_production=bool(getattr(args, 'production', False)),
    )
    # Fail fast BEFORE the long model export if --trunk-outage / template outage is invalid
    # or exceeds the template/minimum timing.T_rank (A-1).
    from ops.fleet.artifacts.layout import STAGE1_TIMING as _PRE_STAGE1_TIMING
    from ops.launch.fine3.timing import (
        DEFAULT_MARGIN_FACTOR as _PRE_MARGIN,
        DEFAULT_NETWORK_RATE_MIB_S as _PRE_RATE,
        compute_bootstrap_timing as _pre_compute_timing,
    )
    _pre_slots = int((template.get('geometry') or {}).get('slots', 0) or 0)
    _pre_derived = _pre_compute_timing(
        export_bytes=0,
        rate_mib_s=float(getattr(args, 'rate_mib_s', 0.0) or _PRE_RATE),
        fixed_overhead_s=max(60.0, 0.75 * _pre_slots),
        margin_factor=float(getattr(args, 'timing_margin', 0.0) or _PRE_MARGIN),
        max_block_state_bytes=0,
        t_hb_ms=int((template.get('timing') or {}).get('T_hb', 10_000)),
        t_hb_max_ms=int((template.get('timing') or {}).get('T_hb_max', 30_000)),
        t_reconnect_ms=int((template.get('timing') or {}).get('T_reconnect', 30_000)),
        t_observe_ms=int((template.get('timing') or {}).get('T_observe', 120_000)),
    )
    _pre_timing = dict(_PRE_STAGE1_TIMING)
    _pre_timing.update(_pre_derived['timing'])
    for _tk, _tv in (template.get('timing') or {}).items():
        if _tk in _pre_timing:
            _pre_timing[_tk] = (
                max(_pre_timing[_tk], int(_tv))
                if _tk in ('T_rank', 'T_coll', 'session_ttl', 'T_ready', 'T_open_max')
                else int(_tv)
            )
    _sealed_trunk_outage(args, dict(template.get('legacy_trunk_home') or {}), timing=_pre_timing)
    key_dir = work / 'keys'
    seeds = {
        'root': (key_dir / 'root.seed').read_bytes(),
        'control-service': (key_dir / 'control-service.seed').read_bytes(),
        'operator': (key_dir / 'operator.seed').read_bytes(),
        'qualifier': (key_dir / 'qualifier.seed').read_bytes(),
    }
    relay_count = max(
        3,
        int(
            getattr(args, 'relay_count', None)
            or prep_info.get('relay_count')
            or template.get('relay_count', 3)
            or 3
        ),
    )
    voter_count_fin = min(len(etcd_info['nodes']), 5 if len(etcd_info['nodes']) >= 5 else 3)
    seeds.update(
        _provision_relay_identities(
            work,
            relay_count=relay_count,
            control_seed=seeds['control-service'],
            voter_count=voter_count_fin,
        )
    )

    binding = prep_info['binding']
    now_ms = int(time.time_ns() // 1_000_000)
    shape_id = prep_info['shape_id']
    shape_cid = bytes.fromhex(prep_info['shape_cid'])
    package_digest = bytes.fromhex(prep_info['package_digest'])
    package_cid = ids.CID_PREFIX + package_digest
    oa_prep_early = prep_info.get('open_admission')
    all_qualified_parts = list(prep_info['participants']) + list(prep_info.get('reserved_participants') or [])
    zero_learner_open = bool(oa_prep_early is not None and oa_prep_early.get('enabled') and not all_qualified_parts)
    raw_export_arg = getattr(args, 'export_json', None)
    _owner_bank_arg = str(getattr(args, 'owner_host_genesis_bank', '') or '').strip()
    export_meta = None
    _skip_gpu_export_for_sim = False
    if (
        not raw_export_arg
        and zero_learner_open
        and getattr(args, 'trunk_genesis_json', None)
        and not bool(getattr(args, 'production', False))
        and S.is_production_launch_eligible(shape_id)
    ):
        try:
            import torch as _torch_chk
            _has_gb10 = (
                _torch_chk.cuda.is_available()
                and _torch_chk.cuda.device_count() >= 1
                and _torch_chk.cuda.get_device_capability(0) == (12, 1)
            )
        except Exception:
            _has_gb10 = False
        _skip_gpu_export_for_sim = not _has_gb10
    if raw_export_arg:
        export_meta_path = Path(raw_export_arg).resolve()
        export_meta = json.loads(export_meta_path.read_text(encoding='utf-8'))
        _require_open_admission_class_templates(oa_prep_early, export_meta)
    elif not _skip_gpu_export_for_sim:
        raw_tpl_fin = str(getattr(args, 'class_template_classes', '') or '').strip()
        fin_tpl_classes = [c.strip() for c in raw_tpl_fin.split(',') if c.strip()] if raw_tpl_fin else None
        _fin_accum_rows = max(1, int(getattr(args, 'accum_rows', 1) or 1))
        _fin_mb_rows = max(1, int(getattr(args, 'microbatch_rows', 1) or 1))
        _, _spark_exp_acc, _, _mac_exp_acc = _zero_learner_class_step_sizing(
            seq_len=int(prep_info['corpus']['seq_len']),
            accum_rows=_fin_accum_rows,
            microbatch_rows=_fin_mb_rows,
        )
        export_meta_path = _run_kit_export_genesis(
            work,
            prep_info,
            class_template_classes=fin_tpl_classes,
            accumulation=1,
            accumulation_by_class={
                'spark-gb10-128': _spark_exp_acc,
                'm5max-128': _mac_exp_acc,
            },
            owner_host_genesis_bank_dir=(
                str(Path(_owner_bank_arg).resolve()) if _owner_bank_arg else None
            ),
            from_backbone_checkpoint=(
                str(Path(getattr(args, 'from_backbone_checkpoint', '')).resolve())
                if str(getattr(args, 'from_backbone_checkpoint', '') or '').strip()
                else None
            ),
        )
        export_meta = json.loads(export_meta_path.read_text(encoding='utf-8'))
        _require_open_admission_class_templates(oa_prep_early, export_meta)
    # --owner-host-genesis-bank: the digest sealed below is the one of the bank THIS export wrote (or, with
    # --export-json, of the bank that export's record names); never a bank found in the directory.
    _owner_bank_digest = ''
    if _owner_bank_arg:
        _ohg = (export_meta or {}).get('owner_host_genesis') if isinstance(export_meta, dict) else None
        if not (isinstance(_ohg, dict) and len(str(_ohg.get('sha256', ''))) == 64):
            raise SystemExit(
                '--owner-host-genesis-bank: the model export wrote no genesis bank for owner hosts '
                '(no export ran, or --export-json names an export made without one)'
            )
        _bank_manifest = Path(_owner_bank_arg).resolve() / 'manifest.cbor'
        if (
            not _bank_manifest.is_file()
            or hashlib.sha256(_bank_manifest.read_bytes()).hexdigest() != str(_ohg['sha256'])
        ):
            raise SystemExit(f'--owner-host-genesis-bank: {_bank_manifest} is not the bank the export recorded')
        _owner_bank_digest = str(_ohg['sha256'])

    # Collect raw per-subject hardware/benchmark measurements BEFORE ceremony assembly;
    # independent qualifier signing uses run_dir/crl.cbor & control-service-cert.cbor right after assemble().
    qual_dirs: dict[str, list[Path]] = {}
    for item in (args.qual_dir or []):
        pname, path_str = item.split('=', 1)
        qpath = Path(path_str.strip()).resolve()
        inc_subs = sorted(
            [p for p in qpath.iterdir() if p.is_dir() and p.name.startswith('inc_') and (p / 'measurement.json').is_file()],
            key=lambda p: int(p.name.split('_', 1)[1]) if p.name.split('_', 1)[1].isdigit() else 0,
        ) if qpath.is_dir() else []
        if inc_subs:
            qual_dirs.setdefault(pname.strip(), []).extend(inc_subs)
        else:
            qual_dirs.setdefault(pname.strip(), []).append(qpath)

    from mesh.runtime.capability import SPARK_FLEX_RECIPE

    qual_docs: list[dict] = []
    subjects_v4 = []
    class_spark_row = None
    class_mac_row = None
    subject_measurements: list[tuple[bytes, bytes]] = []

    grant_target_s_arg = getattr(args, 'grant_target_s', None)
    if grant_target_s_arg is not None and int(grant_target_s_arg) > 0:
        _gts = int(grant_target_s_arg)
    else:
        _gts = None
    for part in all_qualified_parts:
        pname = part['name']
        pclass = str(part.get('capacity_class') or 'spark-gb10-128')
        if pname not in qual_dirs:
            raise SystemExit(f'Missing --qual-dir for declared participant {pname!r} ({pclass})')
        for qdir in qual_dirs[pname]:
            hw_bytes = (qdir / 'hardware.cbor').read_bytes()
            bench_bytes = (qdir / 'benchmark.cbor').read_bytes()
            summary = json.loads((qdir / 'measurement.json').read_text(encoding='utf-8'))
            qual_docs.append(dict(body=hw_bytes.hex(), capacity_class=pclass, kind='hardware'))
            qual_docs.append(dict(body=bench_bytes.hex(), capacity_class=pclass, kind='benchmark'))
            subject_measurements.append((hw_bytes, bench_bytes))
            tps = int(summary['tokens_per_s'])
            mb_tokens = int(summary['microbatch_tokens'])
            accum = int(summary['accumulation'])
            part_tokens = int(prep_info['corpus']['part_tokens'])
            if _gts is not None:
                from mesh.data.grants import compute_class_grant_sizing
                _bpg_cap = int((prep_info.get('canon_corpus') or {}).get('policy', {}).get('blocks_per_grant', 30))
                grant_cap = int(compute_class_grant_sizing(
                    measured_tokens_per_s=tps,
                    grant_target_s=_gts,
                    block_tokens=part_tokens,
                    max_parts_per_grant=min(30, _bpg_cap),
                )['grant_token_cap'])
            else:
                grant_cap = min(tps * 600, max(part_tokens * 4, mb_tokens * 4, 262144))
            owner_blocks = int(summary.get('owner_blocks', 0)) if summary.get('owner_result') == 'fit' else 0
            owner_eligible = owner_blocks > 0
            subj_inc = int(summary.get('incarnation', part['incarnation']))
            class_row = dict(
                hardware_cid=summary['hardware_cid'],
                benchmark_cid=summary['benchmark_cid'],
                measured_tokens_per_s=tps,
                min_vram_bytes=64 << 30,
                min_tokens_per_s=100 if pclass == 'spark-gb10-128' else 10,
                microbatch_tokens=mb_tokens,
                accumulation=accum,
                block_cap_1x=owner_blocks,
                block_cap_2x=owner_blocks,
                grant_token_cap=grant_cap,
                owner_eligible=owner_eligible,
            )
            if pclass == 'spark-gb10-128':
                class_row['execution_recipe_id'] = SPARK_FLEX_RECIPE
            subjects_v4.append(dict(
                participant_id=part['participant_id'],
                incarnation=subj_inc,
                capacity_class=pclass,
                class_row=class_row,
            ))
            def _prefer_rep(cand: dict, cur: dict | None) -> bool:
                if cur is None:
                    return True
                cand_key = (int(cand['block_cap_1x']), int(cand['block_cap_2x']), -int(cand['grant_token_cap']))
                cur_key = (int(cur['block_cap_1x']), int(cur['block_cap_2x']), -int(cur['grant_token_cap']))
                return cand_key > cur_key
            if pclass == 'spark-gb10-128':
                if _prefer_rep(class_row, class_spark_row):
                    class_spark_row = dict(class_row)
            elif pclass == 'm5max-128':
                if _prefer_rep(class_row, class_mac_row):
                    class_mac_row = dict(class_row)
    if class_spark_row is not None:
        common_grant_cap = int(class_spark_row['grant_token_cap'])
        for subj in subjects_v4:
            if subj['capacity_class'] == 'spark-gb10-128':
                subj['class_row']['grant_token_cap'] = min(int(subj['class_row']['grant_token_cap']), common_grant_cap)
    if class_mac_row is not None:
        common_mac_cap = int(class_mac_row['grant_token_cap'])
        for subj in subjects_v4:
            if subj['capacity_class'] == 'm5max-128':
                subj['class_row']['grant_token_cap'] = min(int(subj['class_row']['grant_token_cap']), common_mac_cap)

    oa_zero_learners = isinstance(oa_prep_early, dict) and bool(oa_prep_early.get('allow_zero_learners', False))
    if oa_zero_learners:
        # Zero-learner open admission: seal class-floor bounds with zero pre-sealed learner subjects (H2).
        from ops.fleet.artifacts.layout import STAGE1_LIMITS as _S1L
        part_tokens_z = int(prep_info['corpus']['part_tokens'])
        seq_len_z = int(prep_info['corpus']['seq_len'])
        accum_rows_z = max(1, int(getattr(args, 'accum_rows', 1) or 1))
        mb_rows_z = max(1, int(getattr(args, 'microbatch_rows', 1) or 1))
        spark_mb_z, spark_acc_z, mac_mb_z, mac_acc_z = _zero_learner_class_step_sizing(
            seq_len=seq_len_z,
            accum_rows=accum_rows_z,
            microbatch_rows=mb_rows_z,
        )
        grant_target_z = max(1, int(_S1L.get('grant_target_s', 600)))
        default_grant_cap = max(part_tokens_z * 4, spark_mb_z * 4, 262144)
        min_tps_for_cap = (default_grant_cap + grant_target_z - 1) // grant_target_z
        if class_spark_row is None:
            hw_s = cbor.encode({'v': 1, 'kind': 'class-floor-hw', 'class': 'spark-gb10-128'})
            bench_s = cbor.encode({'v': 1, 'kind': 'class-floor-bench', 'class': 'spark-gb10-128'})
            qual_docs.append(dict(body=hw_s.hex(), capacity_class='spark-gb10-128', kind='hardware'))
            qual_docs.append(dict(body=bench_s.hex(), capacity_class='spark-gb10-128', kind='benchmark'))
            class_spark_row = dict(
                hardware_cid=ids.cid(hw_s).hex(),
                benchmark_cid=ids.cid(bench_s).hex(),
                measured_tokens_per_s=max(1000, min_tps_for_cap),
                min_vram_bytes=64 << 30,
                min_tokens_per_s=100,
                microbatch_tokens=spark_mb_z,
                accumulation=spark_acc_z,
                block_cap_1x=0,
                block_cap_2x=0,
                grant_token_cap=default_grant_cap,
                owner_eligible=False,
                execution_recipe_id=SPARK_FLEX_RECIPE,
            )
        if class_mac_row is None:
            hw_m = cbor.encode({'v': 1, 'kind': 'class-floor-hw', 'class': 'm5max-128'})
            bench_m = cbor.encode({'v': 1, 'kind': 'class-floor-bench', 'class': 'm5max-128'})
            qual_docs.append(dict(body=hw_m.hex(), capacity_class='m5max-128', kind='hardware'))
            qual_docs.append(dict(body=bench_m.hex(), capacity_class='m5max-128', kind='benchmark'))
            class_mac_row = dict(
                hardware_cid=ids.cid(hw_m).hex(),
                benchmark_cid=ids.cid(bench_m).hex(),
                measured_tokens_per_s=max(500, min_tps_for_cap),
                min_vram_bytes=64 << 30,
                min_tokens_per_s=10,
                microbatch_tokens=mac_mb_z,
                accumulation=mac_acc_z,
                block_cap_1x=0,
                block_cap_2x=0,
                grant_token_cap=default_grant_cap,
                owner_eligible=False,
            )
        subjects_v4 = []
    elif args.qual_mac:
        qmac = Path(args.qual_mac).resolve()
        mac_hw = (qmac / 'hardware.cbor').read_bytes()
        mac_bench = (qmac / 'benchmark.cbor').read_bytes()
        mac_sum = json.loads((qmac / 'measurement.json').read_text(encoding='utf-8'))
        mac_pid = mac_sum['participant_id']
        mac_inc = int(mac_sum.get('incarnation', 1))
        subject_measurements.append((mac_hw, mac_bench))
        qual_docs.append(dict(body=mac_hw.hex(), capacity_class='m5max-128', kind='hardware'))
        qual_docs.append(dict(body=mac_bench.hex(), capacity_class='m5max-128', kind='benchmark'))
        mac_owner_blocks = int(mac_sum.get('owner_blocks', 0)) if mac_sum.get('owner_result') == 'fit' else 0
        mac_owner_eligible = mac_owner_blocks > 0
        class_mac_row = dict(
            hardware_cid=mac_sum['hardware_cid'],
            benchmark_cid=mac_sum['benchmark_cid'],
            measured_tokens_per_s=int(mac_sum['tokens_per_s']),
            min_vram_bytes=64 << 30,
            min_tokens_per_s=10,
            microbatch_tokens=int(mac_sum['microbatch_tokens']),
            accumulation=int(mac_sum['accumulation']),
            block_cap_1x=mac_owner_blocks,
            block_cap_2x=mac_owner_blocks,
            grant_token_cap=(
                int(compute_class_grant_sizing(
                    measured_tokens_per_s=int(mac_sum['tokens_per_s']),
                    grant_target_s=_gts,
                    block_tokens=int(prep_info['corpus']['part_tokens']),
                    max_parts_per_grant=min(30, int((prep_info.get('canon_corpus') or {}).get('policy', {}).get('blocks_per_grant', 30))),
                )['grant_token_cap'])
                if _gts is not None
                else min(int(mac_sum['tokens_per_s']) * 600, max(int(prep_info['corpus']['part_tokens']) * 4, 262144))
            ),
            owner_eligible=mac_owner_eligible,
        )
        subjects_v4.append(dict(
            participant_id=mac_pid,
            incarnation=mac_inc,
            capacity_class='m5max-128',
            class_row=dict(class_mac_row),
        ))
    elif class_mac_row is None and not zero_learner_open:
        mac_pub = bytes.fromhex(prep_info['mac_placeholder_pub'])
        mac_pid = ids.participant_id(mac_pub)
        mac_inc = 1
        mac_hw, mac_bench, mac_sum = _build_placeholder_mac_evidence(
            binding=binding,
            shape_cid=shape_cid,
            package_cid=package_cid,
            node_pubkey=mac_pub,
        )
        subject_measurements.append((mac_hw, mac_bench))
        qual_docs.append(dict(body=mac_hw.hex(), capacity_class='m5max-128', kind='hardware'))
        qual_docs.append(dict(body=mac_bench.hex(), capacity_class='m5max-128', kind='benchmark'))
        mac_owner_blocks = int(mac_sum.get('owner_blocks', 0)) if mac_sum.get('owner_result') == 'fit' else 0
        mac_owner_eligible = mac_owner_blocks > 0
        class_mac_row = dict(
            hardware_cid=mac_sum['hardware_cid'],
            benchmark_cid=mac_sum['benchmark_cid'],
            measured_tokens_per_s=int(mac_sum['tokens_per_s']),
            min_vram_bytes=64 << 30,
            min_tokens_per_s=10,
            microbatch_tokens=int(mac_sum['microbatch_tokens']),
            accumulation=int(mac_sum['accumulation']),
            block_cap_1x=mac_owner_blocks,
            block_cap_2x=mac_owner_blocks,
            grant_token_cap=(
                int(compute_class_grant_sizing(
                    measured_tokens_per_s=int(mac_sum['tokens_per_s']),
                    grant_target_s=_gts,
                    block_tokens=int(prep_info['corpus']['part_tokens']),
                    max_parts_per_grant=min(30, int((prep_info.get('canon_corpus') or {}).get('policy', {}).get('blocks_per_grant', 30))),
                )['grant_token_cap'])
                if _gts is not None
                else min(int(mac_sum['tokens_per_s']) * 600, max(int(prep_info['corpus']['part_tokens']) * 4, 262144))
            ),
            owner_eligible=mac_owner_eligible,
        )
        subjects_v4.append(dict(
            participant_id=mac_pid,
            incarnation=mac_inc,
            capacity_class='m5max-128',
            class_row=dict(class_mac_row),
        ))

    # Allocate relay ports across configured relay count / hosts / per-relay specs.
    relay_specs_arg = getattr(args, 'relay_specs_json', None)
    voter_count = min(len(etcd_info['nodes']), 5 if len(etcd_info['nodes']) >= 5 else 3)
    relays_meta: list[dict] = []
    relay_specs: list[dict] = []
    if relay_specs_arg:
        raw_specs = json.loads(Path(relay_specs_arg).resolve().read_text(encoding='utf-8'))
        if len(raw_specs) != relay_count:
            raise SystemExit(f'--relay-specs-json has {len(raw_specs)} relays, expected {relay_count}')
        n_parts_est = max(1, len(prep_info.get('participants') or []))
        default_cap_slots = max(64, n_parts_est * 8) if n_parts_est > 2 else 4
        for index, rspec in enumerate(raw_specs):
            r_pub = str(rspec['public_ip'])
            r_priv = str(rspec.get('private_ip') or r_pub)
            r_reg = str(rspec.get('region') or f'r{index}')
            r_voter = bool(rspec.get('is_voter', index < voter_count)) and index < len(etcd_info['nodes'])
            r_slots = int(rspec.get('capacity_slots', default_cap_slots))
            r_bps = int(rspec.get('capacity_bps', 10_000_000_000))
            relays_meta.append({
                'index': index,
                'region': r_reg,
                'public_ip': r_pub,
                'private_ip': r_priv,
                'discovery_port': int(rspec['discovery_port']),
                'backbone_port': int(rspec['backbone_port']),
                'public_params_port': int(rspec.get('public_params_port', 0)),
                'is_voter': r_voter,
                'host_name': str(rspec.get('host_name') or f'relay-host-{index}'),
                'work_dir': str(rspec.get('work_dir') or work),
            })
            relay_specs.append({
                'index': index,
                'host': r_pub,
                'region': r_reg,
                'voter': r_voter,
                'capacity_slots': r_slots,
                'capacity_bps': r_bps,
            })
        discovery_ports = [r['discovery_port'] for r in relays_meta]
        backbone_ports = [r['backbone_port'] for r in relays_meta]
        relay_hosts_list = [r['public_ip'] for r in relays_meta]
    else:
        raw_relay_hosts = (
            getattr(args, 'relay_hosts', None)
            or prep_info.get('relay_hosts')
            or template.get('relay_hosts')
        )
        if isinstance(raw_relay_hosts, str):
            relay_hosts_list = [h.strip() for h in raw_relay_hosts.split(',') if h.strip()]
        elif isinstance(raw_relay_hosts, (list, tuple)):
            relay_hosts_list = [str(h).strip() for h in raw_relay_hosts if str(h).strip()]
        else:
            relay_hosts_list = None
        relay_specs = build_relay_cluster_specs(
            relay_count=relay_count,
            relay_hosts=relay_hosts_list,
            relay_ip=args.relay_ip,
            max_nodes=(
                int(template['max_nodes'])
                if ('max_nodes' in template and (relay_count > 3 or template.get('relay_tier_policy')))
                else None
            ),
            voter_count=voter_count,
        )
        # These two ports of every relay are SEALED (the peer records, the bootstrap list) and bound later,
        # when the relays start: they cannot be moved then. They are therefore taken outside the range the
        # operating system hands out by itself (a free port of that range can be given to any other process
        # of the host, a connection's own end included, before the relays start).
        _relay_ports = _allocate_outside_ephemeral(args.relay_ip, 2 * relay_count)
        discovery_ports, backbone_ports = _relay_ports[:relay_count], _relay_ports[relay_count:]
        for index, rspec in enumerate(relay_specs):
            rhost = str(rspec['host'])
            relays_meta.append({
                'index': index,
                'region': str(rspec['region']),
                'public_ip': rhost,
                'private_ip': rhost,
                'discovery_port': discovery_ports[index],
                'backbone_port': backbone_ports[index],
                'public_params_port': 0,
                'is_voter': bool(rspec['voter']),
                'host_name': socket.gethostname(),
                'work_dir': str(work),
            })

    relays = []
    relay_pubkeys: dict[int, bytes] = {}
    for index, (rspec, rmeta) in enumerate(zip(relay_specs, relays_meta)):
        seed_key = f'node-{index}'
        if seed_key not in seeds:
            seeds.update(
                _provision_relay_identities(
                    work,
                    relay_count=relay_count,
                    control_seed=seeds['control-service'],
                    voter_count=voter_count,
                )
            )
        node_pub = envelope.pubkey_of_seed(seeds[seed_key])
        relay_pubkeys[index] = node_pub
        r_pub_ip = rmeta['public_ip']
        r_dp = rmeta['discovery_port']
        r_bp = rmeta['backbone_port']
        r_is_voter = bool(rmeta['is_voter']) and index < len(etcd_info['nodes'])
        entry = {
            'node_pubkey': node_pub.hex(),
            'region': rspec['region'],
            'capacity_class': 'spark-gb10-128' if index < 2 else 'm5max-128',
            'voter': r_is_voter,
            'capacity_slots': int(rspec['capacity_slots']),
            'capacity_bps': int(rspec['capacity_bps']),
            'multiaddrs': [
                f'/ip4/{r_pub_ip}/tcp/{r_dp}',
                f'/ip4/{r_pub_ip}/tcp/{r_bp}',
            ],
            'public_endpoints': [
                dict(
                    family='public',
                    service=service,
                    transport='tcp',
                    multiaddr=f'/ip4/{r_pub_ip}/tcp/{r_dp if service == "discovery" else r_bp}',
                )
                for service in ('discovery', 'bulk')
            ],
            'discovery_port': r_dp,
            'node_volume': str(work / 'volumes' / f'relay-{index}'),
            'package_digest': package_digest.hex(),
        }
        if r_is_voter:
            enode = etcd_info['nodes'][index]
            e_ep_host = '127.0.0.1'
            e_ep_port = int(etcd_info['client_ports'][index])
            from urllib.parse import urlsplit as _urlsplit
            parsed_ep = _urlsplit(enode['client'])
            if parsed_ep.hostname:
                e_ep_host = parsed_ep.hostname
            if parsed_ep.port:
                e_ep_port = int(parsed_ep.port)
            entry['peer_urls'] = [enode['peer']]
            entry['client_urls'] = [enode['client']]
            entry['etcd_endpoints'] = [{
                'family': 'public',
                'service': 'etcd',
                'transport': 'tcp',
                'multiaddr': f'/ip4/{_etcd_multiaddr_ipv4(e_ep_host)}/tcp/{e_ep_port}',
            }]
        relays.append(entry)

    from ops.fleet.artifacts.layout import STAGE1_LIMITS, STAGE1_TIMING
    from ops.launch.fine3.timing import (
        DEFAULT_MARGIN_FACTOR,
        DEFAULT_NETWORK_RATE_MIB_S,
        compute_bootstrap_timing,
    )
    export_obj_dir = Path(export_meta['objects_dir']) if (isinstance(export_meta, dict) and 'objects_dir' in export_meta) else None
    measured_export_bytes = int(export_meta.get('total_export_bytes', 0) or 0) if isinstance(export_meta, dict) else 0
    if measured_export_bytes <= 0 and export_obj_dir is not None and export_obj_dir.is_dir():
        measured_export_bytes = sum(
            p.stat().st_size for p in export_obj_dir.iterdir() if p.is_file()
        )
    n_parts = max(1, len(prep_info.get('participants') or []))
    per_node_export_bytes = measured_export_bytes // n_parts if measured_export_bytes > 0 else 0
    rate_mib_s = float(getattr(args, 'rate_mib_s', 0.0) or DEFAULT_NETWORK_RATE_MIB_S)
    margin_factor = float(getattr(args, 'timing_margin', 0.0) or DEFAULT_MARGIN_FACTOR)
    slots = int(template['geometry']['slots'])
    # Fixed overhead covers construct + readback + verify_initialization + refresh_execution.
    fixed_overhead_s = max(60.0, 0.75 * slots)
    derived = compute_bootstrap_timing(
        export_bytes=per_node_export_bytes,
        rate_mib_s=rate_mib_s,
        fixed_overhead_s=fixed_overhead_s,
        margin_factor=margin_factor,
        max_block_state_bytes=int(export_meta.get('max_state_bytes', 0) or 0) if isinstance(export_meta, dict) else 0,
        t_hb_ms=int((template.get('timing') or {}).get('T_hb', 10_000)),
        t_hb_max_ms=int((template.get('timing') or {}).get('T_hb_max', 30_000)),
        t_reconnect_ms=int((template.get('timing') or {}).get('T_reconnect', 30_000)),
        t_observe_ms=int((template.get('timing') or {}).get('T_observe', 120_000)),
    )
    timing = dict(STAGE1_TIMING)
    timing.update(derived['timing'])
    for k, v in (template.get('timing') or {}).items():
        if k in timing:
            timing[k] = max(timing[k], int(v)) if k in ('T_rank', 'T_coll', 'session_ttl', 'T_ready', 'T_open_max') else int(v)
    limits = dict(STAGE1_LIMITS)
    limits.update(derived['limits'])
    for k, v in (template.get('limits') or {}).items():
        if k in limits:
            limits[k] = max(limits[k], int(v))
    print(f'[finalize] TIMING_DERIVATION {json.dumps(derived["derivation"], sort_keys=True)} timing={json.dumps(timing, sort_keys=True)} limits={json.dumps(limits, sort_keys=True)}', flush=True)

    cred_validity = (
        CV.validate_config(prep_info['credential_validity'])
        if prep_info.get('credential_validity') is not None
        else CV.extract_from_template(template)
    )
    cert_nb, cert_na = CV.window_for(now_ms, cred_validity, 'cert_ttl_ms')
    role_nb, role_na = CV.window_for(now_ms, cred_validity, 'role_ttl_ms')

    join_cert_cap_ms = prep_info.get('join_cert_max_lifetime_ms')
    if join_cert_cap_ms is None and template.get('join_cert_max_lifetime_ms') is not None:
        join_cert_cap_ms = template['join_cert_max_lifetime_ms']
    if join_cert_cap_ms is not None:
        join_cert_cap_ms = S.join_cert_max_lifetime_ms({'join_cert_max_lifetime_ms': join_cert_cap_ms})

    oa_prep = prep_info.get('open_admission')
    max_nodes_val = min(
        S.MAX_NATIVE_MAX_NODES,
        max(
            int(template.get('max_nodes', 1000)),
            len(subjects_v4),
            int(oa_prep.get('max_nodes', 0)) if isinstance(oa_prep, dict) else 0,
        ),
    )
    _prep_parts = prep_info.get('participants') or ()
    _prep_reserved = prep_info.get('reserved_participants') or ()
    if oa_prep is not None:
        adm_capacity = max_nodes_val
    elif _prep_reserved or len(_prep_parts) > 4:
        adm_capacity = max(4, min(max_nodes_val, len(_prep_parts) + len(_prep_reserved) + 4))
    else:
        adm_capacity = 4
    adm_queue_bound = max(64, min(256, max_nodes_val)) if oa_prep is not None else 16
    spec = {
        **binding,
        'timing': timing,
        'limits': limits,
        'credential_validity': cred_validity,
        'relay_count': relay_count,
        **({'relay_hosts': relay_hosts_list} if relay_hosts_list else {}),
        **({'relay_tier_policy': dict(template['relay_tier_policy'])} if isinstance(template.get('relay_tier_policy'), dict) else {}),
        **({'tls_enabled': True} if bool(prep_info.get('tls_enabled') or prep_info.get('pki') or getattr(args, 'enable_tls', False) or getattr(args, 'production', False)) else {}),
        **({'join_cert_max_lifetime_ms': join_cert_cap_ms} if join_cert_cap_ms is not None else {}),
        'etcd_cluster_id': etcd_info['cluster_id_hex'],
        'created_unix_ms': 1,
        'now_ms': now_ms,
        'root_pubkey': envelope.pubkey_of_seed(seeds['root']).hex(),
        'control_service_pubkey': envelope.pubkey_of_seed(seeds['control-service']).hex(),
        'operator_pubkey': envelope.pubkey_of_seed(seeds['operator']).hex(),
        'operator_id': 'fine3-p12-operator',
        'admission_source': dict(
            prefixes=[
                dict(prefix='127.0.0.1/32', asn='64512'),
                dict(prefix='10.0.2.0/24', asn='64512'),
                dict(prefix='10.0.3.0/24', asn='64512'),
                dict(prefix='100.64.0.0/10', asn='64512'),
                dict(prefix='192.168.0.0/22', asn='64512'),
            ],
            prefix_bound=8,
            cache_bound=max(1024 if oa_prep is not None else 64, n_parts * 8),
            rate_per_s=max(64 if oa_prep is not None else 16, n_parts * 4),
            burst=max(64 if oa_prep is not None else 16, n_parts * 4),
            max_buckets=max(1024 if oa_prep is not None else 64, n_parts * 8),
            queue_bound=max(adm_queue_bound, n_parts * 4),
            capacity=max(adm_capacity, n_parts * 4 if n_parts > 2 else 4),
            service_time_ms=100,
        ),
        'allowed_capacity_classes': ['m5max-128', 'spark-gb10-128'],
        'rank_count': 1,
        'm_min': int(template.get('m_min', 1)),
        'reserve': int(template.get('reserve', 1)),
        'execution_profile': 'production',
        **({'production_launch': True, 'run_mode': 'production'} if bool(getattr(args, 'production', False)) else {'proof_run': True, 'run_mode': 'proof'}),
        **({'genesis_nonce': str(prep_info['genesis_nonce'])} if prep_info.get('genesis_nonce') else {}),
        'shape': shape_id,
        'optimized_recipe': bool(prep_info['optimized_recipe']),
        'ordered_reductions': bool(prep_info['ordered_reductions']),
        **({'join_transport': str(prep_info['join_transport'])} if prep_info.get('join_transport') else {}),
        'geometry': dict(template['geometry']),
        'max_nodes': max_nodes_val,
        'state_paging': _state_paging_v4(
            max(
                int(template.get('state_paging', {}).get('max_state_bytes', 8 << 30)),
                int(export_meta['state_paging']['max_state_bytes']) if isinstance(export_meta, dict) else 0,
            )
        ),
        **(
            {
                'class_policies': {
                    'spark-gb10-128': {
                        'measured_tokens_per_s': 131072,
                        'min_vram_bytes': 1 << 30,
                        'min_tokens_per_s': 1024,
                        'microbatch_tokens': 4096,
                        'accumulation': 1,
                        'block_cap_1x': 0,
                        'block_cap_2x': 0,
                        'grant_token_cap': 131072 * 60,
                        'owner_eligible': False,
                        'execution_recipe_id': 'spark-gb10-flex-v1',
                    },
                    'm5max-128': {
                        'measured_tokens_per_s': 65536,
                        'min_vram_bytes': 1 << 30,
                        'min_tokens_per_s': 512,
                        'microbatch_tokens': 4096,
                        'accumulation': 1,
                        'block_cap_1x': 0,
                        'block_cap_2x': 0,
                        'grant_token_cap': 65536 * 60,
                        'owner_eligible': False,
                    },
                },
                'native_input_completion': {'v': 1, 'mode': 'sealed-input-only-v1'},
            }
            if zero_learner_open and export_meta is None
            else {
                'native_owner_layout': S.NATIVE_OWNER_LAYOUT_V2,
                'native_exports_cid': export_meta['native_exports_cid'],
                'native_export_inventory_path': export_meta['inventory_path'],
                'native_export_objects_dir': export_meta['objects_dir'],
                'native_training_recipe_raw': export_meta['training_recipe_raw'],
                'native_initialization': export_meta['native_initialization'],
                'native_input_completion': {'v': 1, 'mode': 'sealed-input-only-v1'},
                'native_faa_paging': export_meta['native_faa_paging'],
                'native_faa_seed': export_meta['native_faa_seed'],
                'native_departure': export_meta['native_departure'],
                'native_capability_v4': dict(
                    classes={'spark-gb10-128': class_spark_row, 'm5max-128': class_mac_row},
                    subjects=subjects_v4,
                    documents=qual_docs,
                ),
            }
        ),
        'packages': [{'digest': package_digest.hex(), 'valid_from_token': 0}],
        'source_digest': prep_info['source_digest'],
        'genesis_seed': os.urandom(32).hex(),
        'cert_not_before_unix_ms': cert_nb,
        'cert_not_after_unix_ms': cert_na,
        'role_not_before_unix_ms': role_nb,
        'role_not_after_unix_ms': role_na,
        'peer_time_unix_ms': now_ms,
        'peer_expiry_unix_ms': now_ms + 595_000,
        'relays': relays,
        'corpus': {
            'seq_len': prep_info['corpus']['seq_len'],
            'tile_tokens': prep_info['corpus']['tile_tokens'],
            'part_tokens': prep_info['corpus']['part_tokens'],
            'members': prep_info['corpus']['members'],
        },
        **({'data_source': data_source, 'canon_corpus': canon_info} if canon_info is not None else {}),
        'attachment': {'blob_dir': str(work / 'blobs'), 'pxp2p_bin': str(pxp2p_bin)},
    }
    # Scale lead_fleet_tokens / lead_young_tokens only when explicitly overridden, open_admission
    # is enabled, participant_count > 2, or grant size exceeds the 1M base ceiling.
    _lead_arg = int(getattr(args, 'lead_fleet_tokens', 0) or 0)
    _bpg = int((canon_info or {}).get('blocks_per_grant', 4) or 4)
    _open_adm = bool(template.get('open_admission'))
    _lf, _ly, _lyi = compute_sealed_lead_tokens(
        participant_count=len(subjects_v4),
        template=template,
        blocks_per_grant=_bpg,
        open_admission=_open_adm,
        lead_fleet_override=_lead_arg,
    )
    if (_lf, _ly, _lyi) != (1_000_000, 1_000_000, 1_000_000):
        spec['lead_fleet_tokens'] = _lf
        spec['lead_young_tokens'] = _ly
        spec['lead_young_inc_tokens'] = _lyi
    from mesh.control import native_lr_schedule as _nls
    lr_schedule_cfg = prep_info.get('native_lr_schedule')
    if lr_schedule_cfg is None:
        lr_schedule_cfg = _nls.extract_from_template(template)
    if lr_schedule_cfg is not None:
        lr_schedule_cfg = _nls.validate_config(dict(lr_schedule_cfg))
        exp_lr = export_meta.get('native_lr_schedule') if isinstance(export_meta, dict) else None
        if exp_lr is not None and _nls.validate_config(dict(exp_lr)) != lr_schedule_cfg:
            raise SystemExit(
                f'export_meta native_lr_schedule disagrees with ceremony schedule: {exp_lr!r} != {lr_schedule_cfg!r}'
            )
        spec['native_lr_schedule'] = lr_schedule_cfg
    if oa_prep is not None:
        oa_validators_clean = sorted(
            [
                {'validator_id': str(v['validator_id']), 'pubkey': str(v['pubkey'])}
                for v in oa_prep['validators']
            ],
            key=lambda e: e['validator_id'],
        )
        spec['validator_quorum'] = {
            'v': 1,
            'threshold': int(oa_prep['quorum_threshold']),
            'validators': oa_validators_clean,
        }
        spec['open_admission'] = {
            'v': 1,
            'enabled': bool(oa_prep['enabled']),
            'allow_zero_learners': bool(oa_prep.get('allow_zero_learners', False)),
            'validators': oa_validators_clean,
            'quorum_threshold': int(oa_prep['quorum_threshold']),
            'default_record_ttl_ms': int(oa_prep['default_record_ttl_ms']),
            'max_record_ttl_ms': int(oa_prep['max_record_ttl_ms']),
            'require_attestation': bool(oa_prep['require_attestation']),
            'attestation_allowlist_mode': str(oa_prep['attestation_allowlist_mode']),
            'max_nodes': int(oa_prep.get('max_nodes', max_nodes_val)),
            **({'revocation_operator_pubkeys': list(oa_prep['revocation_operator_pubkeys'])} if oa_prep.get('revocation_operator_pubkeys') else {}),
            **({'coordinator_pubkeys': list(oa_prep['coordinator_pubkeys'])} if oa_prep.get('coordinator_pubkeys') else {}),
            **({'class_limits': dict(oa_prep['class_limits'])} if oa_prep.get('class_limits') is not None else {}),
            **({'class_min_available_gib': dict(oa_prep['class_min_available_gib'])}
               if oa_prep.get('class_min_available_gib') is not None else {}),
            **({'allow_zero_learners': True} if (bool(oa_prep.get('allow_zero_learners', False)) or zero_learner_open) else {}),
        }
        if bool(oa_prep.get('allow_zero_learners', False)) or zero_learner_open:
            spec['m_min'] = 0
            spec['reserve'] = 0
    elif getattr(args, 'validator_quorum_json', None):
        from mesh.control.open_admission import validate_validator_quorum as _vvq
        vq_raw = json.loads(Path(args.validator_quorum_json).resolve().read_text(encoding='utf-8'))
        vq = {
            'v': int(vq_raw.get('v', 1)),
            'threshold': int(vq_raw['threshold']),
            'validators': sorted(
                [
                    {
                        'validator_id': str(entry['validator_id']),
                        'pubkey': bytes.fromhex(str(entry.get('pubkey') or entry['pubkey_hex'])),
                    }
                    for entry in vq_raw['validators']
                ],
                key=lambda e: e['validator_id'],
            ),
        }
        _vvq(vq)
        spec['validator_quorum'] = {
            'v': vq['v'],
            'threshold': vq['threshold'],
            'validators': [
                {'validator_id': e['validator_id'], 'pubkey': e['pubkey'].hex()}
                for e in vq['validators']
            ],
        }
    pki_prep = prep_info.get('pki')
    _fin_tls_wanted = bool(
        (isinstance(pki_prep, dict) and pki_prep.get('ca_sha256_hex'))
        or prep_info.get('tls_enabled')
        or getattr(args, 'production', False)
        or os.environ.get('MESH_GRPC_TLS', '0').strip().lower() in ('1', 'true', 'yes', 'on')
    )
    if _fin_tls_wanted and not (isinstance(pki_prep, dict) and pki_prep.get('ca_sha256_hex')):
        from mesh.runtime.backbone.tls import generate_run_ca as _gen_fin_ca
        _fin_rg = bytes.fromhex(binding['run_genesis_id'])
        pki_prep = _gen_fin_ca(work / 'pki', run_genesis_id=_fin_rg)
        pki_prep['run_genesis_digest_hex'] = _fin_rg.hex()
    if isinstance(pki_prep, dict) and pki_prep.get('ca_sha256_hex'):
        spec['transport_security'] = {
            'v': 1,
            'tls_required': True,
            'run_ca_sha256': str(pki_prep['ca_sha256_hex']),
            'mtls_control': True,
        }
        if getattr(args, 'pq_kex', None):
            spec['transport_security']['pq_kex'] = str(args.pq_kex)
        if getattr(args, 'control_port_offset', None):
            spec['transport_security']['control_port_offset'] = int(args.control_port_offset)
        if str(getattr(args, 'content_keys', None) or 'off') == 'required':
            # Epoch content keys (proof-only): relays serve learners sealed envelopes. The publishers are the
            # relays themselves (their identity keys, made above); dealers, auditors and the gateway are named.
            _ck_dealers = [str(x).strip().lower() for x in (getattr(args, 'content_key_dealer', None) or [])]
            _ck_auditors = [str(x).strip().lower() for x in (getattr(args, 'content_key_auditor', None) or [])]
            _ck_gateways = [str(x).strip().rstrip('/') for x in (getattr(args, 'content_key_gateway', None) or [])]
            _ck_k = int(getattr(args, 'content_key_threshold', None) or 0)
            for _ck_hex in _ck_dealers + _ck_auditors:
                if len(_ck_hex) != 64 or any(c not in '0123456789abcdef' for c in _ck_hex):
                    raise SystemExit(f'REFUSED_CONTENT_KEY_POLICY: {_ck_hex!r} is not a 32-byte public key in hex')
            if _ck_k < 2 or not _ck_dealers or not _ck_gateways:
                raise SystemExit('REFUSED_CONTENT_KEY_POLICY: --content-keys required needs --content-key-threshold (2 or more), '
                                 'at least one --content-key-dealer and at least one --content-key-gateway (https URL)')
            spec['transport_security'].update({
                'content_keys': 'required',
                'content_key_threshold': _ck_k,
                'content_key_dealers': sorted(set(_ck_dealers)),
                'content_key_publishers': sorted({relay_pubkeys[i].hex() for i in relay_pubkeys}),
                'content_key_gateways': sorted(set(_ck_gateways)),
            })
            if _ck_auditors:
                spec['transport_security']['content_key_auditors'] = sorted(set(_ck_auditors))
            print('[finalize] CONTENT_KEYS sealed: relays serve learners sealed envelopes on the trunk reads '
                  '(version blobs, absolutes, blobs by id). LIMIT: the expert lane (SyncExperts, FetchBundle, expert '
                  'keyframes) still serves learners plaintext; the relay store is plaintext; deal epoch 1 with '
                  '`content-key-deal` before learners join', flush=True)
    lt_prep = prep_info.get('learner_tier')
    lt_tmpl = template.get('learner_tier')
    if lt_prep is not None or lt_tmpl is not None:
        # design ruling of 2026-12-18: run.learner_tier is REQUIRED on a production run, which therefore seals
        # it with or without the flag (the launch policy has already refused a production run that does not
        # seal it enabled). A run that is not production still needs the flag, as before.
        if not bool(getattr(args, 'experimental_learner_tier', False)) and not bool(getattr(args, 'production', False)):
            raise SystemExit(
                'REFUSED_EXPERIMENTAL_LEARNER_TIER: sealing learner_tier in kit finalize '
                'requires --experimental-learner-tier (not yet approved on the main lane per design ruling)'
            )
        from mesh.control import learner_tier as _LT
        spec['learner_tier'] = _LT.validate_policy(dict(lt_prep if lt_prep is not None else lt_tmpl))
        if bool(spec['learner_tier'].get('allow_zero_learners', False)) and not prep_info.get('participants'):
            spec['m_min'] = 0
    _oe_tmpl = template.get('ownership_epochs')
    if getattr(args, 'ownership_epochs', False) or (
        isinstance(_oe_tmpl, dict) and bool(_oe_tmpl.get('enabled', False))
    ):
        oe_block = dict(_oe_tmpl) if isinstance(_oe_tmpl, dict) else {'v': 1, 'enabled': True}
        oe_block.setdefault('v', 1)
        oe_block['enabled'] = True
        spec['ownership_epochs'] = oe_block
        _validate_ownership_epochs_finalize_spec(spec, prep_info)
    if isinstance(template.get('attestation'), dict) and bool(template['attestation'].get('enabled', False)):
        # sealed attestation of learners (mesh.control.attestation): the template's block, validated at the seal
        spec['attestation'] = dict(template['attestation'])
    for _trust_key in ('release_pins', 'learner_protection'):
        # the release keys a learner's package is verified against, and the protection library policy: the
        # template's maps, validated at the seal (ops/fleet/artifacts/v2.py); absent: nothing is sealed
        if isinstance(template.get(_trust_key), dict):
            spec[_trust_key] = dict(template[_trust_key])
    _ug_tmpl = template.get('update_guards')
    if _sp_block is not None:
        spec['update_guards'] = dict(_ug_tmpl)
        spec['scale_profile'] = dict(_sp_block)
        _SPK.native_kernels_hook(args, spec)
    elif isinstance(_ug_tmpl, dict) and bool(_ug_tmpl.get('enabled', False)):
        from mesh.control import update_guards as _UG
        _UG.optional({'update_guards': dict(_ug_tmpl)})
        spec['update_guards'] = dict(_ug_tmpl)
    _refuse_trunk_transport_flags_without_trunk_home(args, template)
    if template.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME:
        from mesh.control.trunk_authority import lambda_profile_policy
        from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey, write_ed25519_keypair
        from mesh.runtime.trunk_home_map import compute_home_map, home_map_document

        lth_tmpl = dict(template.get('legacy_trunk_home') or {})
        _apply_trunk_transport_flags(args, lth_tmpl)
        _apply_trunk_outer_arithmetic(args, lth_tmpl)
        _apply_trunk_halt_resume_pubkey(args, lth_tmpl, work=work, seeds=seeds)
        n_homes = int(args.trunk_homes or lth_tmpl.get('n_homes', 3))
        if n_homes < 1:
            raise SystemExit(f'--trunk-homes must be >= 1, got {n_homes}')
        relay_eps = [f'{rm["public_ip"]}:{rm["backbone_port"]}' for rm in relays_meta]
        home_eps = [relay_eps[i % len(relay_eps)] for i in range(n_homes)]
        n_frags = int(lth_tmpl.get('n_fragments', 24))
        home_map_dict = compute_home_map(relay_eps, n_fragments=n_frags, n_homes=n_homes)
        home_map_str = ','.join(f'{p}={home_map_dict[p]}' for p in range(n_frags))
        relays_env_str = ','.join(f'{rm["region"]}={relay_eps[i]}' for i, rm in enumerate(relays_meta))

        # Ensure roster + home keys + fail-closed relay auth file exist (or generate them now).
        roster_path = Path(args.trunk_roster).resolve() if args.trunk_roster else (work / 'trunk_roster.json')
        auth_path = work / 'trunk_auth.json'
        home_keys_dir = work / 'trunk_home_keys'
        accum_rows_val = int(getattr(args, 'accum_rows', 1) or 1)
        mb_rows_val = int(getattr(args, 'microbatch_rows', 1) or 1)
        if accum_rows_val < 1:
            raise SystemExit(f'--accum-rows must be >= 1, got {accum_rows_val}')
        if mb_rows_val < 1:
            raise SystemExit(f'--microbatch-rows must be >= 1, got {mb_rows_val}')
        seq_len_val = int((template.get('corpus') or {}).get('seq_len', 4096))
        batch_tokens_val = accum_rows_val * mb_rows_val * seq_len_val
        tmpl_max_tps = int(lth_tmpl.get('max_tokens_per_step', 16384))
        eff_max_tps = max(tmpl_max_tps, batch_tokens_val * 2) if batch_tokens_val > tmpl_max_tps else tmpl_max_tps
        _ensure_trunk_roster_and_auth(
            work=work,
            prep_info=prep_info,
            n_homes=n_homes,
            roster_path=roster_path,
            auth_path=auth_path,
            home_keys_dir=home_keys_dir,
            batch_tokens=batch_tokens_val,
            eff_max_tokens_per_step=eff_max_tps,
            explicit_roster=bool(args.trunk_roster),
            allow_empty_roster=zero_learner_open,
        )
        auth_doc = json.loads(auth_path.read_text(encoding='utf-8'))
        home_pubkeys = dict(auth_doc['home_pubkeys'])

        # Ensure legacy trunk genesis exists from the signed step-zero export, and bind its home_map.
        genesis_info_path = (
            Path(args.trunk_genesis_json).resolve()
            if args.trunk_genesis_json
            else (work / 'trunk_genesis_info.json')
        )
        if not genesis_info_path.is_file():
            if zero_learner_open and export_meta is None:
                raise SystemExit(
                    'REFUSED_ZERO_LEARNER_TRUNK_GENESIS: finalize refuses to fabricate random placeholder '
                    'values as a trunk genesis (left out per design ruling); supply --trunk-genesis-json '
                    'until the trunk lane provides real zero-learner trunk genesis'
                )
            _generate_trunk_genesis_from_export(
                work=work,
                prep_info=prep_info,
                export_meta=export_meta,
                out_dir=work / 'trunk_genesis',
                info_out=genesis_info_path,
                n_fragments=n_frags,
                router_family=bool(lth_tmpl.get('router_family', True)),
                gdn2_scalar_sync=str(lth_tmpl.get('gdn2_scalar_sync', 'trunk_avg')),
            )
        genesis_info = json.loads(genesis_info_path.read_text(encoding='utf-8'))
        genesis_dir = Path(genesis_info['genesis_dir']).resolve()
        genesis_sha256 = str(genesis_info['genesis_sha256'])
        # Stamp explicit home_map_binding into manifest.json (identity sha256 depends only on digests+layouts).
        hm_env = {'MESH_TRUNK_RELAYS': relays_env_str, 'MESH_TRUNK_HOME_MAP': home_map_str}
        hm_doc = home_map_document(int(lth_tmpl.get('run_epoch', 0)), env=hm_env, n_fragments=n_frags)
        man_path = genesis_dir / 'manifest.json'
        man_doc = json.loads(man_path.read_text(encoding='utf-8'))
        for k in ('home_map_digest', 'home_map'):
            if k in hm_doc:
                man_doc[k] = hm_doc[k]
        man_path.write_text(json.dumps(man_doc, indent=1, sort_keys=True), encoding='utf-8')

        ckpt_steps_override = getattr(args, 'checkpoint_every_steps', None)
        ckpt_steps_val = (
            int(ckpt_steps_override)
            if ckpt_steps_override is not None and int(ckpt_steps_override) >= 0
            else int(lth_tmpl.get('checkpoint_every_steps', 0))
        )
        checkpoint_free_val = bool(getattr(args, 'checkpoint_free', False)) or bool(lth_tmpl.get('checkpoint_free', False))
        ckpt_mins_override = getattr(args, 'checkpoint_every_minutes', None)
        ckpt_secs_val = (
            max(0, int(round(float(ckpt_mins_override) * 60.0)))
            if ckpt_mins_override is not None and float(ckpt_mins_override) >= 0.0
            else int(lth_tmpl.get('checkpoint_every_seconds', 0))
        )
        _req_expert_profile = lth_tmpl.get('expert_profile') or template.get('expert_lane_profile')
        lth_policy = lambda_profile_policy(
            run_id=binding['run_id'],
            relays=relay_eps,
            profile=str(lth_tmpl.get('successor_profile', 'eight-bee-successor-v4')),
            home_map=home_map_str,
            home_pubkeys=home_pubkeys,
            genesis_sha256=genesis_sha256,
            expert_lane=bool(lth_tmpl.get('expert_lane', True)),
            auth_mode=str(lth_tmpl.get('auth_mode', 'fleet_ed25519')),
            install_mode=str(lth_tmpl.get('install_mode', 'safe_point_journaled')),
            checkpoint_every_steps=0 if checkpoint_free_val else ckpt_steps_val,
            checkpoint_every_tokens=0 if checkpoint_free_val else int(lth_tmpl.get('checkpoint_every_tokens', 0)),
            checkpoint_every_seconds=0 if checkpoint_free_val else ckpt_secs_val,
            checkpoint_min_free_gib=0 if checkpoint_free_val else int(lth_tmpl.get('checkpoint_min_free_gib', 60)),
            checkpoint_keep_count=0 if checkpoint_free_val else int(lth_tmpl.get('checkpoint_keep_count', 0)),
            checkpoint_free=checkpoint_free_val,
            small_fleet_cohort=bool(lth_tmpl.get('small_fleet_cohort', True)),
            p1_partial=(bool(lth_tmpl['p1_partial']) if 'p1_partial' in lth_tmpl else None),
            run_epoch=int(lth_tmpl.get('run_epoch', 0)),
            expert_profile=(str(_req_expert_profile) if _req_expert_profile is not None else None),
            outage=_sealed_trunk_outage(args, lth_tmpl, timing=timing),
        )
        if isinstance(lth_tmpl.get('expert_lane_config'), dict) or isinstance(lth_tmpl.get('env'), dict):
            from mesh.runtime.legacy_expert_profile import (
                signed_expert_lane_config,
                validate_expert_lane_config,
            )
            tmpl_elc = lth_tmpl.get('expert_lane_config')
            if isinstance(tmpl_elc, dict) and isinstance(tmpl_elc.get('env'), dict):
                base_elc = dict(tmpl_elc)
                base_elc.setdefault('v', 1)
                base_elc.setdefault('profile', 'prior-run-expert-v1')
                base_env = {str(k): str(v) for k, v in tmpl_elc['env'].items()}
            else:
                base_elc = (
                    dict(lth_policy['expert_lane_config'])
                    if isinstance(lth_policy.get('expert_lane_config'), dict)
                    else signed_expert_lane_config()
                )
                base_env = dict(base_elc.get('env') or {})
                if isinstance(tmpl_elc, dict):
                    for k, v in tmpl_elc.items():
                        if k != 'env':
                            base_elc[k] = v
            tmpl_env = lth_tmpl.get('env')
            if isinstance(tmpl_env, dict):
                for k, v in tmpl_env.items():
                    base_env[str(k)] = str(v)
            if _owner_bank_digest:
                from mesh.runtime.expert_owner_host_genesis import SEALED_KEY as _OH_GENESIS_KEY
                if str(base_env.get(_OH_GENESIS_KEY, '') or '').strip().lower() not in ('', _owner_bank_digest):
                    raise SystemExit(
                        f'--owner-host-genesis-bank: the template already names another genesis bank ({_OH_GENESIS_KEY})'
                    )
                base_env[_OH_GENESIS_KEY] = _owner_bank_digest
            base_elc['env'] = base_env
            lth_policy['expert_lane_config'] = validate_expert_lane_config(base_elc)
        if _owner_bank_digest:
            from mesh.runtime import expert_owner_host_genesis as _OHG
            from mesh.runtime import expert_owner_hosts as _OHS
            _sealed_elc = lth_policy.get('expert_lane_config')
            if (
                not isinstance(_sealed_elc, dict)
                or _OHS.owner_hosting_policy(_sealed_elc) is None
                or _OHG.sealed_digest(_sealed_elc) != _owner_bank_digest
            ):
                raise SystemExit(
                    '--owner-host-genesis-bank needs a template whose expert_lane_config selects trusted owner hosts'
                )
            print(f'[finalize] OWNER_HOST_GENESIS_SEALED sha256={_owner_bank_digest} dir={Path(_owner_bank_arg).resolve()}', flush=True)
        _apply_sealed_learner_host_policy(lth_policy, args, lth_tmpl)
        _apply_sealed_trunk_scale_policy(
            lth_policy,
            lth_tmpl,
            explicit_trunk_homes=args.trunk_homes,
            n_homes=n_homes,
        )
        if 'n_fragments' in lth_tmpl:
            lth_policy['n_fragments'] = int(n_frags)
        if 'router_family' in lth_tmpl:
            lth_policy['router_family'] = bool(lth_tmpl['router_family'])
        if 'debt_lane' in lth_tmpl:
            lth_policy['debt_lane'] = bool(lth_tmpl['debt_lane'])
        if 'min_cohort' in lth_tmpl:
            lth_policy['min_cohort'] = int(lth_tmpl['min_cohort'])
        if 'close_budget' in lth_tmpl:
            lth_policy['close_budget'] = str(lth_tmpl['close_budget'])
        if 'ckpt_min_replicas' in lth_tmpl:
            lth_policy['ckpt_min_replicas'] = int(lth_tmpl['ckpt_min_replicas'])
        if 'weight_quality_exp' in lth_tmpl:
            lth_policy['weight_quality_exp'] = str(lth_tmpl['weight_quality_exp'])
        if accum_rows_val > 1:
            lth_policy['accum_rows'] = accum_rows_val
            lth_policy['microbatch_rows'] = mb_rows_val
        lth_policy['max_tokens_per_step'] = int(eff_max_tps)
        jv_mode = resolve_journal_verify(getattr(args, 'journal_verify', None), template)
        lth_policy['live_digest_compare'] = (jv_mode == 'compare')
        lth_policy.update(_SPK.trunk_flags(_sp_block))
        spec['trunk_authority'] = S.TRUNK_AUTHORITY_LEGACY_HOME
        spec['legacy_trunk_home'] = lth_policy
        _seal_validator_rotation(args, spec)
        port_base_arg = getattr(args, 'home_status_port_base', None)
        status_port_base = int(
            port_base_arg
            if port_base_arg is not None
            else os.environ.get('MESH_TRUNK_HOME_STATUS_PORT_BASE', '9610')
        )
        # which of the ports are free ports of this moment (nobody chose the number): only such a port is
        # replaced by the launcher when another process holds it at the home's start
        home_status_allocated = False
        if args.relay_ip == '127.0.0.1' and (port_base_arg is None or status_port_base <= 0):
            home_status_ports = _allocate('127.0.0.1', n_homes)
            home_status_allocated = True
        elif port_base_arg is not None and status_port_base > 0:
            home_status_ports = []
            for i in range(n_homes):
                cand = status_port_base + i
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.bind(('127.0.0.1', cand))
                    home_status_ports.append(cand)
                except OSError:
                    home_status_ports.append(_allocate('127.0.0.1', 1)[0])
        else:
            home_status_ports = [status_port_base + i for i in range(n_homes)]
        trunk_home_specs_arg = getattr(args, 'trunk_home_specs_json', None)
        if trunk_home_specs_arg:
            th_specs = json.loads(Path(trunk_home_specs_arg).resolve().read_text(encoding='utf-8'))
            homes_entries = [
                {
                    'home_index': int(hs['home_index']),
                    'holder_id': int(hs.get('holder_id', 100 + int(hs['home_index']))),
                    'self_relay': str(hs.get('self_relay') or home_eps[int(hs['home_index'])]),
                    'dial': str(hs.get('dial') or hs.get('self_relay') or home_eps[int(hs['home_index'])]),
                    'key_file': str(home_keys_dir / f'home-{int(hs["home_index"])}.key'),
                    'state_dir': str(hs.get('state_dir') or (work / 'trunk_home_state' / f'home-{int(hs["home_index"])}')),
                    'status_port': int(hs['status_port']),
                    'fragments': list(hs.get('fragments') or [p for p in range(n_frags) if p % n_homes == int(hs['home_index'])]),
                    'host_name': str(hs.get('host_name') or ''),
                }
                for hs in th_specs
            ]
        else:
            homes_entries = [
                {
                    'home_index': i,
                    'holder_id': 100 + i,
                    'self_relay': home_eps[i],
                    'dial': home_eps[i],
                    'key_file': str(home_keys_dir / f'home-{i}.key'),
                    'state_dir': str(work / 'trunk_home_state' / f'home-{i}'),
                    'status_port': int(home_status_ports[i]),
                    **({'status_port_allocated': True} if home_status_allocated else {}),
                    'fragments': [p for p in range(n_frags) if home_map_dict[p] == home_eps[i]],
                }
                for i in range(n_homes)
            ]
        trunk_home_cfg = {
            'run_id': binding['run_id'],
            'run_epoch': int(lth_policy.get('run_epoch', 0)),
            'successor_profile': str(lth_policy['successor_profile']),
            'relays_env': relays_env_str,
            'home_map': home_map_str,
            'n_homes': n_homes,
            'n_fragments': n_frags,
            'genesis_dir': str(genesis_dir),
            'genesis_origin': str(genesis_info.get('origin', 'compact_export')),
            'genesis_sha256': genesis_sha256,
            'roster_file': str(roster_path),
            'auth_file': str(auth_path),
            'small_fleet_cohort': bool(lth_policy.get('small_fleet_cohort', True)),
            'p1_partial': bool(lth_policy.get('p1_partial', False)),
            'gdn2_scalar_sync': str(lth_policy.get('gdn2_scalar_sync', 'trunk_avg')),
            'router_family': bool(lth_policy.get('router_family', True)),
            'open_admission_enabled': bool(oa_prep is not None and oa_prep.get('enabled', False)),
            'allow_zero_learners': bool(oa_prep is not None and oa_prep.get('allow_zero_learners', False)),
            # written only when on (the tier-off file stays as on the base commit); on when the spec or the prepare record enables it
            **({'learner_tier_enabled': True} if bool(
                (isinstance(spec.get('learner_tier'), dict) and spec['learner_tier'].get('enabled', False))
                or (lt_prep is not None and lt_prep.get('enabled', False))
            ) else {}),
            'max_tokens_per_step': int(eff_max_tps),
            'homes': homes_entries,
        }
        (work / 'trunk_home_config.json').write_text(json.dumps(trunk_home_cfg, indent=2), encoding='utf-8')
    else:
        trunk_home_cfg = None

    spec_path = work / 'spec.json'
    # Reconcile owner_eligible/block_cap fields in spec['native_capability_v4'] with parsed evidence.
    cap_v4 = spec.get('native_capability_v4')
    if isinstance(cap_v4, dict) and not bool((spec.get('open_admission') or {}).get('allow_zero_learners', False)):
        from mesh.node_supervisor.benchmark import parse_native_evidence as _parse_native_ev
        docs_by_cid = {
            ids.cid(bytes.fromhex(d['body'])).hex(): bytes.fromhex(d['body'])
            for d in cap_v4.get('documents', [])
        }
        def _sync_owner(row: dict) -> None:
            hw_b = docs_by_cid.get(row.get('hardware_cid', ''))
            bench_b = docs_by_cid.get(row.get('benchmark_cid', ''))
            if hw_b is not None and bench_b is not None:
                ev = _parse_native_ev(hw_b, bench_b)
                ok = bool(ev.measured_owner_eligible is True and int(ev.owner_blocks) > 0)
                row['owner_eligible'] = ok
                row['block_cap_1x'] = 1 if ok else 0
                row['block_cap_2x'] = int(ev.owner_blocks) if ok else 0
        for _row in cap_v4.get('classes', {}).values():
            _sync_owner(_row)
        for _subj in cap_v4.get('subjects', []):
            _sync_owner(_subj['class_row'])

    spec_path.write_text(json.dumps(spec, indent=2), encoding='utf-8')

    ceremony_work = work / 'ceremony'
    run_dir = work / 'run'
    print(f'[finalize] running offline ceremony for {shape_id} ...', flush=True)
    prepare(load_spec(spec_path), ceremony_work)
    _sign_returned(ceremony_work, seeds)
    assemble(ceremony_work, run_dir)

    if export_meta is not None:
        # Publish signed native exports into run_dir first (can take several minutes on 20-layer shapes),
        # then refresh genesis peer records with a fresh now_ms so relays boot with the full 595s peer TTL!
        print('[finalize] publishing signed native exports into run_dir ...', flush=True)
        publish_run_directory(
            run_dir,
            Path(export_meta['inventory_path']),
            Path(export_meta['objects_dir']),
            now_ms=now_ms,
            root_pubkey=envelope.pubkey_of_seed(seeds['root']),
        )
        now_ms = int(time.time_ns() // 1_000_000)
        cert_nb, cert_na = CV.window_for(now_ms, cred_validity, 'cert_ttl_ms')
        role_nb, role_na = CV.window_for(now_ms, cred_validity, 'role_ttl_ms')
        spec['now_ms'] = now_ms
        spec['cert_not_before_unix_ms'] = cert_nb
        spec['cert_not_after_unix_ms'] = cert_na
        spec['role_not_before_unix_ms'] = role_nb
        spec['role_not_after_unix_ms'] = role_na
        spec['peer_time_unix_ms'] = now_ms
        spec['peer_expiry_unix_ms'] = now_ms + 595_000
        etcd_info_path = work / 'etcd_info.json'
        if etcd_info_path.is_file():
            etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
            spec['etcd_cluster_id'] = etcd_info['cluster_id_hex']
            for idx, relay in enumerate(spec.get('relays', [])):
                if idx < len(etcd_info['nodes']):
                    relay['peer_urls'] = [etcd_info['nodes'][idx]['peer']]
                    relay['client_urls'] = [etcd_info['nodes'][idx]['client']]
                    relay['etcd_endpoints'] = [{
                        'family': 'public',
                        'service': 'etcd',
                        'transport': 'tcp',
                        'multiaddr': f'/ip4/127.0.0.1/tcp/{etcd_info["client_ports"][idx]}',
                    }]
        # Reconcile owner_eligible/block_cap fields in spec['native_capability_v4'] with parsed evidence.
        cap_v4 = spec.get('native_capability_v4')
        if isinstance(cap_v4, dict) and not bool((spec.get('open_admission') or {}).get('allow_zero_learners', False)):
            from mesh.node_supervisor.benchmark import parse_native_evidence as _parse_native_ev
            docs_by_cid = {
                ids.cid(bytes.fromhex(d['body'])).hex(): bytes.fromhex(d['body'])
                for d in cap_v4.get('documents', [])
            }
            def _sync_owner(row: dict) -> None:
                hw_b = docs_by_cid.get(row.get('hardware_cid', ''))
                bench_b = docs_by_cid.get(row.get('benchmark_cid', ''))
                if hw_b is not None and bench_b is not None:
                    ev = _parse_native_ev(hw_b, bench_b)
                    ok = bool(ev.measured_owner_eligible is True and int(ev.owner_blocks) > 0)
                    row['owner_eligible'] = ok
                    row['block_cap_1x'] = 1 if ok else 0
                    row['block_cap_2x'] = int(ev.owner_blocks) if ok else 0
            for _row in cap_v4.get('classes', {}).values():
                _sync_owner(_row)
            for _subj in cap_v4.get('subjects', []):
                _sync_owner(_subj['class_row'])

        spec_path.write_text(json.dumps(spec, indent=2), encoding='utf-8')
        fresh_ceremony = work / 'ceremony_fresh'
        fresh_run = work / 'run_fresh'
        if fresh_ceremony.exists():
            shutil.rmtree(fresh_ceremony)
        if fresh_run.exists():
            shutil.rmtree(fresh_run)
        prepare(load_spec(spec_path), fresh_ceremony)
        _sign_returned(fresh_ceremony, seeds)
        assemble(fresh_ceremony, fresh_run)
        for published_name in ('native-exports', 'native-export-inventory.cbor', 'native-exports-receipt.cbor'):
            src_p = run_dir / published_name
            dst_p = fresh_run / published_name
            if src_p.exists():
                if dst_p.exists():
                    shutil.rmtree(dst_p) if dst_p.is_dir() else dst_p.unlink()
                shutil.move(str(src_p), str(dst_p))
        shutil.rmtree(run_dir)
        shutil.move(str(fresh_run), str(run_dir))
        shutil.rmtree(fresh_ceremony, ignore_errors=True)
    crl_raw = (run_dir / 'crl.cbor').read_bytes()
    control_cert_raw = (run_dir / 'control-service-cert.cbor').read_bytes()
    root_pub = envelope.pubkey_of_seed(seeds['root'])
    if subject_measurements:
        qual_nb, qual_exp = CV.window_for(now_ms, cred_validity, 'qualification_ttl_ms')
        cert_cid, issuer_cid, issuer_deps_cid, issuer_blobs = sign_issuer_source(
            binding=binding,
            root_seed=seeds['root'],
            control_seed=seeds['control-service'],
            issuer_seed=seeds['qualifier'],
            crl_cid=ids.cid(crl_raw),
            not_before_unix_ms=cert_nb,
            expiry_unix_ms=cert_na,
            operator_id='fine3-p12-qualifier',
        )
        issuer_cert_raw = issuer_blobs[cert_cid][1]
        issuer_source_raw = issuer_blobs[issuer_cid][1]
        subject_artifacts = [
            sign_subject_qualification(
                hardware_bytes=hw_b,
                benchmark_bytes=bench_b,
                issuer_seed=seeds['qualifier'],
                issuer_cert_raw=issuer_cert_raw,
                issuer_source_raw=issuer_source_raw,
                not_before_unix_ms=qual_nb,
                expiry_unix_ms=qual_exp,
                root_pubkey=root_pub,
                control_cert_raw=control_cert_raw,
                crl_raw=crl_raw,
                now_ms=now_ms,
            )
            for hw_b, bench_b in subject_measurements
        ]
        stage_qualification_dir(
            run_dir,
            binding=binding,
            issuer_blobs=issuer_blobs,
            issuer_cid=issuer_cid,
            issuer_cert_cid=cert_cid,
            issuer_deps_cid=issuer_deps_cid,
            subjects=subject_artifacts,
        )
    # Refresh dependency-closure.cbor & ceremony-receipt.cbor so the staged per-subject
    # qualification closure (hw_cid, bench_cid, evidence, native-benchmark-result) is bound.
    from ops.fleet.artifacts import ceremony as _ceremony, v2 as _v2
    _route = cbor.decode((run_dir / 'route-spec.cbor').read_bytes())
    _plan = _v2.open_plan(
        run_dir, root_pub, (run_dir / 'run-object.cbor').read_bytes(), _route,
        (run_dir / 'cluster-genesis.cbor').read_bytes(), control_cert_raw, now_ms,
    )
    if data_source == S.DATA_SOURCE_CANON_SERVER:
        from mesh.data.canon_authority_state import CanonManifestStore
        _man = CanonManifestStore(
            (run_dir / 'canon-manifest.cbor').read_bytes(),
            _plan.control_service_pubkey,
            _plan.run_object,
            require_initial_pin=True,
        )
        _table_raw = None
        smw = canon_info.get('signed_mix_weights_path') if isinstance(canon_info, dict) else None
        if smw and Path(smw).is_file():
            shutil.copy2(smw, run_dir / 'canon-mix-weights.cbor')
    else:
        _man = CorpusManifest((run_dir / 'corpus-manifest.cbor').read_bytes(), _plan.control_service_pubkey)
        _table_raw = (run_dir / 'corpus-member-table.cbor').read_bytes()
    for _fname, _fdata in _v2.policy_and_closure(
        run_dir, _plan, _man, _table_raw,
    ).items():
        (run_dir / _fname).write_bytes(_fdata)
    (run_dir / _ceremony.RECEIPT_FILE).write_bytes(cbor.encode(_ceremony._hash_bundle(run_dir, load_spec(spec_path))))
    validated = validate_run_dir(run_dir, now_ms=now_ms, seq_len=int(prep_info['corpus']['seq_len']))
    print(f'[finalize] run_dir validated: ok={validated.get("ok")} v2={validated.get("v2_acceptance")}', flush=True)
    if not validated.get('ok'):
        raise RuntimeError(f'run_dir validation failed: {validated}')

    ro_assembled = S.RUN_OBJECTS.decode(
        envelope.verify(
            'run-object',
            (run_dir / 'run-object.cbor').read_bytes(),
            envelope.pubkey_of_seed(seeds['control-service']),
        ).body_bytes
    )
    _PP.enforce_run_object_policy(
        ro_assembled,
        production=bool(getattr(args, 'production', False)),
        where='finalize',
        as_system_exit=True,
    )
    seal_bytes = sign_admission_seal(
        binding=ro_assembled,
        policy_bytes=(run_dir / 'admission-policy.cbor').read_bytes(),
        sybil_bytes=cbor.encode(ro_assembled['sybil_policy']),
        signed_asn_snapshot=(run_dir / 'admission-asn.cbor').read_bytes(),
        root_seed=seeds['root'],
    )
    (run_dir / ADMISSION_SEAL_FILE).write_bytes(seal_bytes)

    if (work / 'trust').exists():
        shutil.rmtree(work / 'trust')
    trust_dir = _install_trust(work, run_dir, seeds['root'])
    image_class_file = work / 'IMAGE_CLASS'
    image_class_file.write_text('prod\n', encoding='utf-8')

    tok_nb, tok_exp = CV.window_for(now_ms, cred_validity, 'join_token_ttl_ms')
    participant_info = {}
    for part in prep_info['participants']:
        pname = part['name']
        pvol = Path(part['volume'])
        pub = Path(part['pubkey_file']).read_bytes()
        tok = pvol / 'join.token'
        if tok.exists():
            tok.unlink()
        minted = mint_token(
            run_dir=run_dir,
            node_pubkey=pub,
            issuer_seed=seeds['control-service'],
            capacity_class=part['capacity_class'],
            token_id=os.urandom(16).hex(),
            not_before_unix_ms=tok_nb,
            expiry_unix_ms=tok_exp,
            out=tok,
            now_ms=now_ms,
        )
        participant_info[pname] = {
            'volume': str(pvol),
            'token_file': str(tok),
            'participant_id': part['participant_id'],
            'peer_id': part['peer_id'],
            'token_id': minted.get('token_id'),
            'block': part['block'],
            'capacity_class': part['capacity_class'],
        }

    # Production relays forbid corpus tile disk staging inside run_dir; archive outside run_dir
    # so subsequent mint-token calls (e.g., node rejoin) can still validate cleanly.
    tiles_dir = run_dir / 'tiles'
    tiles_archive = work / 'tiles_archive'
    if tiles_dir.exists():
        if tiles_archive.exists():
            shutil.rmtree(tiles_archive)
        shutil.move(str(tiles_dir), str(tiles_archive))

    # Ensure relay and participant NodeIdentity volumes exist (idempotent restore from keys/*.seed)
    from nacl.signing import SigningKey as _SigningKey
    from mesh.identity.keys import _atomic_write as _id_write, _encode_node_key as _enc_nk, _prepare_volume as _prep_vol
    for _idx in range(relay_count):
        _rvol = work / 'volumes' / f'relay-{_idx}'
        if not (_rvol / 'node.key').exists():
            _rvol = _prep_vol(_rvol)
            _seed = seeds[f'node-{_idx}']
            _peer = ids.peer_id(bytes(_SigningKey(_seed).verify_key))
            _id_write(_rvol / 'node.key', _enc_nk(_seed))
            _id_write(_rvol / 'node.seq', cbor.encode({'peer_id': _peer, 'last_seq': 1}))
            _id_write(_rvol / 'launch_generation', b'1')
            _id_write(_rvol / 'join.seq', cbor.encode({'peer_id': _peer, 'sequences': {}}))
        if relays_meta[_idx].get('is_voter', _idx < voter_count):
            if not (_rvol / 'control.key').exists():
                _install_control_key(_rvol, seeds['control-service'])
        else:
            if (_rvol / 'control.key').exists():
                (_rvol / 'control.key').unlink()
    for _part in prep_info['participants']:
        _pvol = Path(_part['volume'])
        if not (_pvol / 'node.key').exists():
            _pvol = _prep_vol(_pvol)
            _seed = (work / 'keys' / f'{_part["name"]}.seed').read_bytes()
            _peer = ids.peer_id(bytes(_SigningKey(_seed).verify_key))
            _id_write(_pvol / 'node.key', _enc_nk(_seed))
            _id_write(_pvol / 'node.seq', cbor.encode({'peer_id': _peer, 'last_seq': 1}))
            _id_write(_pvol / 'launch_generation', b'1')
            _id_write(_pvol / 'join.seq', cbor.encode({'peer_id': _peer, 'sequences': {}}))

    tls_pki = None
    if _fin_tls_wanted:
        _th_hosts = (
            [str(h['self_relay']).rsplit(':', 1)[0] for h in trunk_home_cfg['homes']]
            if isinstance(trunk_home_cfg, dict) and trunk_home_cfg.get('homes')
            else None
        )
        tls_pki = _issue_cluster_tls_certs(
            work,
            run_genesis_id=bytes.fromhex(binding['run_genesis_id']),
            relay_specs=relay_specs,
            relay_pubkeys=relay_pubkeys,
            existing_ca=pki_prep if isinstance(pki_prep, dict) else None,
            n_homes=(int(trunk_home_cfg['n_homes']) if isinstance(trunk_home_cfg, dict) else 0),
            home_hosts=_th_hosts,
            etcd_nodes=list(etcd_info.get('nodes') or ()),
            relay_listen_ips={int(m['index']): str(m['private_ip']) for m in relays_meta
                              if m.get('private_ip') and str(m['private_ip']) != str(m['public_ip'])},
            admission_validator_ids=_admission_validator_ids_of(spec),
        )

    bootstraps = []
    for _idx, _rm in enumerate(relays_meta):
        _rpub = open_node_key(work / 'volumes' / f'relay-{_idx}').public_key
        bootstraps.append(textual_multiaddr(_rm['public_ip'], _rm['discovery_port'], ids.peer_id(_rpub)))
    bootstrap = bootstraps[0]
    pki_meta = pki_prep if isinstance(pki_prep, dict) else prep_info.get('pki')
    _ca_copy_src = (
        tls_pki['ca_cert_path']
        if isinstance(tls_pki, dict) and tls_pki.get('ca_cert_path')
        else (pki_meta['ca_cert_path'] if isinstance(pki_meta, dict) and pki_meta.get('ca_cert_path') else None)
    )
    if _ca_copy_src and Path(str(_ca_copy_src)).is_file():
        shutil.copy2(str(_ca_copy_src), trust_dir / 'tls_ca.crt')
    reserved_info = {
        r['name']: {
            'participant_id': r['participant_id'],
            'peer_id': r['peer_id'],
            'composer_id': r['composer_id'],
            'capacity_class': r['capacity_class'],
            'pubkey_file': r['pubkey_file'],
            'seed_file': r['seed_file'],
        }
        for r in (prep_info.get('reserved_participants') or [])
    }
    cluster_info = {
        'host': socket.gethostname(),
        'relay_ip': args.relay_ip,
        'relay_count': relay_count,
        'relays_meta': relays_meta,
        'relay_hosts': [str(rs['host']) for rs in relay_specs],
        'relay_specs': relay_specs,
        **({'tls_pki': tls_pki, 'tls_enabled': True} if tls_pki is not None else {}),
        'bootstrap': bootstrap,
        'bootstraps': bootstraps,
        'package_digest': prep_info['package_digest_str'],
        'trust_dir': str(trust_dir),
        'image_class_file': str(image_class_file),
        'run_dir': str(run_dir),
        'run_id': binding['run_id'],
        'run_genesis_id': binding['run_genesis_id'],
        'shape': shape_id,
        'optimized_recipe': bool(prep_info['optimized_recipe']),
        'ordered_reductions': bool(prep_info['ordered_reductions']),
        **({'join_transport': str(prep_info['join_transport'])} if prep_info.get('join_transport') else {}),
        'native_owner_layout': S.NATIVE_OWNER_LAYOUT_V2,
        'geometry': template['geometry'],
        'etcd_endpoints': etcd_info['endpoints'],
        'discovery_ports': discovery_ports,
        'backbone_ports': backbone_ports,
        'participants': participant_info,
        'reserved_participants': reserved_info,
        'corpus_members': prep_info['corpus']['members'],
        **({'data_source': data_source, 'canon_corpus': canon_info} if canon_info is not None else {}),
        **({'pki': pki_meta} if pki_meta is not None else {}),
        'pxp2p_bin': str(pxp2p_bin),
        'etcd_bin': etcd_info['etcd_bin'],
        'trunk_authority': template.get('trunk_authority'),
        'trunk_home_config': str(work / 'trunk_home_config.json') if trunk_home_cfg is not None else None,
        'trunk_auth_file': trunk_home_cfg['auth_file'] if trunk_home_cfg is not None else None,
        'trunk_home_map': trunk_home_cfg['home_map'] if trunk_home_cfg is not None else None,
        'trunk_relays_env': trunk_home_cfg['relays_env'] if trunk_home_cfg is not None else None,
        'trunk_router_family': bool(trunk_home_cfg.get('router_family', True)) if trunk_home_cfg is not None else None,
        'credential_validity': cred_validity,
    }
    (work / 'cluster_info.json').write_text(json.dumps(cluster_info, indent=2), encoding='utf-8')
    # Strictly public bootstrap parameters (zero private keys or internal secrets) for untrusted learners
    cluster_public = {
        'schema': 'fine3-public-params:1',
        'run_id': binding['run_id'],
        'run_genesis_id': binding['run_genesis_id'],
        'shape': shape_id,
        'package_digest': prep_info['package_digest_str'],
        'root_pub_sha256': hashlib.sha256((trust_dir / 'root.pub').read_bytes()).hexdigest(),
        'tls_ca_sha256': pki_meta['ca_sha256_hex'] if pki_meta else (canon_info['tls_sha256'] if canon_info else ''),
        'bootstraps': bootstraps,
        'relays': [
            {
                'index': rm['index'],
                'region': rm['region'],
                'public_ip': rm['public_ip'],
                'discovery_port': rm['discovery_port'],
                'backbone_port': rm['backbone_port'],
                'public_params_port': rm.get('public_params_port', 0),
                'bootstrap': bootstraps[i],
            }
            for i, rm in enumerate(relays_meta)
        ],
        'corpus_urls': list(canon_info.get('block_server_urls', [])) if canon_info else [],
        'trunk_authority': template.get('trunk_authority'),
        'release_stamp': os.environ.get('MESH_RELEASE_STAMP', ''),
    }
    if template.get('bootstrap_locations'):
        # well-known places a restarting learner may ASK for the signed bootstrap record (mesh.control.bootstrap_record)
        cluster_public['bootstrap_locations'] = [str(x) for x in template['bootstrap_locations']]
    (work / 'cluster_public.json').write_text(json.dumps(cluster_public, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'[finalize] RUN_DIR_READY bootstrap={bootstrap}', flush=True)
    return 0


def _refresh_bootstrap_source_if_needed(
    work: Path,
    run_dir: Path,
    *,
    min_remaining_ms: int = 3_600_000,
) -> bool:
    """Re-sign run_dir/bootstrap-source.cbor with incremented seq if expired or nearing expiry.

    Ceremony signs bootstrap-source.cbor with peer_expiry_unix_ms (~595s), so restarting
    relays more than 10 minutes after finalize fails sidecar validation (CERT_INVALID) unless
    a fresh root-signed bootstrap-source document with seq > stored floor is installed.
    """
    src_path = run_dir / 'bootstrap-source.cbor'
    root_seed_path = work / 'keys' / 'root.seed'
    root_pub_path = run_dir / 'root.pub'
    if not (src_path.is_file() and root_seed_path.is_file() and root_pub_path.is_file()):
        return False
    from nacl.signing import SigningKey
    from mesh.discovery.bootstrap import DOC_LIFETIME_MS, SOURCE_RECORD

    root_pub = root_pub_path.read_bytes()
    verified = envelope.verify(SOURCE_RECORD, src_path.read_bytes(), root_pub)
    body = dict(verified.body)
    now_ms = int(time.time_ns() // 1_000_000)
    if int(body.get('expiry_unix_ms', 0)) - now_ms >= int(min_remaining_ms):
        return False
    max_seq = int(body.get('seq', 0))
    volumes_dir = work / 'volumes'
    if volumes_dir.is_dir():
        for floor_path in volumes_dir.glob('relay-*/control-state/pxp2p/bootstrap-source.cbor'):
            try:
                fdoc = envelope.verify(SOURCE_RECORD, floor_path.read_bytes(), root_pub)
                max_seq = max(max_seq, int(fdoc.body.get('seq', 0)))
            except Exception:
                pass
    body['seq'] = max_seq + 1
    body['time_unix_ms'] = now_ms
    body['expiry_unix_ms'] = now_ms + int(DOC_LIFETIME_MS)
    sk = SigningKey(root_seed_path.read_bytes())
    fresh_env = envelope.sign(SOURCE_RECORD, body, sk)
    tmp_path = run_dir / f'.bootstrap-source.{os.getpid()}.tmp'
    tmp_path.write_bytes(fresh_env)
    tmp_path.replace(src_path)
    print(
        f'[relays] refreshed bootstrap-source.cbor seq={body["seq"]} ttl_s={DOC_LIFETIME_MS // 1000}',
        flush=True,
    )
    return True


def _restart_exited_home(state: dict, idx: int, proc, respawn, *, others, now=None, log=None,
                         first_s: float = 2.0, max_s: float = 60.0, stable_s: float = 300.0):
    """``trunk-home --supervise``: what the launcher does with ONE home that has exited.

    Called on every pass of the launcher's loop while ``proc`` is dead. The first call notes the exit
    and schedules the restart (a backoff that doubles to ``max_s``; a home that ran for ``stable_s``
    starts again at ``first_s``); the call at or after the due time starts the home again and returns
    the new process. ``None`` otherwise. Nothing here touches another home.
    """
    now = time.monotonic() if now is None else now
    if log is None:
        def log(text):
            print(f'{text} at={time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', flush=True)
    st = state.setdefault(idx, dict(backoff=first_s, due=None, started=None, restarts=0))
    if st['due'] is None:
        ran = None if st['started'] is None else now - st['started']
        if ran is not None and ran >= stable_s:
            st['backoff'] = first_s
        delay = st['backoff']
        st['backoff'] = min(max_s, st['backoff'] * 2.0)
        st['due'] = now + delay
        log(f'[trunk-home] home-{idx} EXITED code={proc.returncode} restart_in_s={delay:.0f} '
            f'others_running={sorted(others)} (not touched)')
        return None
    if now < st['due']:
        return None
    new_proc = respawn()
    st.update(due=None, started=now, restarts=st['restarts'] + 1)
    log(f'[trunk-home] home-{idx} RESTARTED pid={new_proc.pid} restarts={st["restarts"]}')
    return new_proc


def _wait_home_started(wait, state: dict, idx: int, proc, respawn, *, others, supervise: bool, stop=None,
                       log=None, first_s: float = 2.0, max_s: float = 60.0):
    """The launcher's wait for ONE trunk home in its start phase; returns the process that is up.

    ``wait(proc, started)`` returns when the home's status port is open and raises ``RuntimeError`` when
    its process has exited or its time is over (``started`` is ``None`` for the launcher's first wait and
    the restart time afterwards). Without ``--supervise`` that error is the launcher's, as before. With it,
    a home whose PROCESS HAS EXITED while it started (its relay did not listen yet, when every process of
    a host is started together) is started again alone after the backoff of ``_restart_exited_home`` and
    waited for again; a home that is alive and merely late still fails, and a stop request ends the wait.
    """
    started = None
    while True:
        try:
            wait(proc, started)
            return proc
        except RuntimeError:
            if not supervise or proc.poll() is None:
                raise
        while True:
            if stop is not None and stop():
                raise RuntimeError(f'trunk-home-{idx} stopped while it was being started again')
            new_proc = _restart_exited_home(state, idx, proc, respawn, others=others(), log=log,
                                            first_s=first_s, max_s=max_s)
            if new_proc is not None:
                proc, started = new_proc, time.monotonic()
                break
            time.sleep(0.1)


def _refresh_own_peer_record_if_sealed(work: Path, run_dir: Path, endpoints: str, index: int, relay_base: Path, log) -> None:
    """Sealed ``relay_tier_policy.blackout_reentry`` only. A relay that was down for longer than its peer
    record lives (600 s) cannot start: the record in its volume has run out, and only the root-key tools
    signed it again. The record is the relay's OWN (signed with its node key, which is on this host): the
    launcher has that one relay's record signed again with that key just before it starts the relay. No
    root key is read (``root_seed=None``: the bootstrap source document is not touched), and no volume of a
    relay that runs is opened."""
    try:
        from mesh.control import blackout_quorum as _BQ
        from mesh.wire import envelope as _env
        ro = _env.open_envelope((Path(run_dir) / 'run-object.cbor').read_bytes())['_body']
        if _BQ.policy(ro) is None:
            return
        from mesh.control import blackout_resume as _br
        from mesh.control.client import EtcdControlStore
        name = f'relay-{int(index)}'
        volumes = Path(relay_base) / 'volumes'
        if not (volumes / name).is_dir():
            volumes = Path(work) / 'volumes'
        store = EtcdControlStore([e for e in str(endpoints).split(',') if e])
        try:
            out = _br.refresh_expired_relay_peer_records(store, run_dir=Path(run_dir), volumes_dir=volumes,
                                                         root_seed=None, only={name})
        finally:
            store.close()
        for row in out['refreshed_peers']:
            log(f'[relays] {name} OWN_PEER_RECORD_SIGNED_AGAIN seq={row["seq"]} (it had run out; signed with the '
                f'relay\'s own node key)')
    except Exception as exc:  # never a reason not to start the relay: it says itself why it cannot serve
        log(f'[relays] relay-{index} OWN_PEER_RECORD_REFRESH_FAILED {type(exc).__name__}: {exc}')


def _relay_supervisor(args, work: Path, run_dir: Path, endpoints: str, relays_meta, relay_launch: dict, stop_flag: dict):
    """The per-relay supervisor of ``relays --supervise``; ``None`` without the flag (old behaviour)."""
    if not bool(getattr(args, 'supervise', False)):
        return None
    from ops.launch.fine3 import relay_supervision as RS

    def log(text):
        print(f'{text} at={time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', flush=True)

    def spawn(index):
        return relay_launch['fn'](index, 'ab')[1]

    def probe(index):
        rm = relays_meta[index]
        host = str(rm.get('private_ip') or rm['public_ip'])
        # (a relay key admitted during the run: its sidecar listens where its own record says, as it is launched)
        disc = _runtime_relay_discovery_port(work / 'volumes' / f'relay-{index}') or int(rm['discovery_port'])
        for port in (int(rm['backbone_port']), disc):
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    pass
            except OSError:
                return False
        return True

    def before_start(index, none_running):
        _refresh_bootstrap_source_if_needed(work, run_dir)
        _refresh_own_peer_record_if_sealed(work, run_dir, endpoints, index, relay_base, log)
        if none_running and bool(getattr(args, 'auto_resume', False)):
            # No relay of this host runs. If every relay was away for longer than the head's
            # staleness bound, none of them can publish the next head without the re-entry record.
            try:
                out = RS.resume_if_stale(work=work, run_dir=run_dir, endpoints=[e for e in endpoints.split(',') if e], log=log)
            except Exception as exc:
                # Never a reason not to start a relay: a relay that cannot serve shows in its progress
                # line, and the step is tried again while every relay is up and none serves.
                log(f'[relays] RESUME_FAILED {type(exc).__name__}: {exc}; starting relay-{index} anyway')
                out = None
            if out is not None:
                resume['until'] = time.monotonic() + 600.0

    resume = {'until': 0.0}
    relay_base = Path(getattr(args, 'relay_work_dir', None) or work).resolve()

    def none_serving(for_s):
        # Every relay is up and none serves: they came back together (or took longer to start than
        # the staleness bound). One record is issued and left to be used until it has expired.
        if not bool(getattr(args, 'auto_resume', False)) or time.monotonic() < resume['until']:
            return
        out = RS.resume_if_stale(work=work, run_dir=run_dir, endpoints=[e for e in endpoints.split(',') if e],
                                 log=log, refresh_volumes=False)
        if out is not None:
            resume['until'] = time.monotonic() + 600.0
            log(f'[relays] RESUME_FOR_RUNNING_RELAYS none served for_s={for_s:.0f}')

    def stale_step():
        # The re-entry step as a test of staleness for relays that are up: a record when the committed
        # head is stale, None when it is fresh (the library refuses, silently here).
        return RS.resume_if_stale(work=work, run_dir=run_dir, endpoints=[e for e in endpoints.split(',') if e],
                                  log=log, refresh_volumes=False)

    box = {}
    watch = RS.StaleHeadWatch(resume=stale_step,
                              restart=lambda kill: box["supervisor"].restart_all("head stale under serving relays", kill=kill),
                              restart_after_s=30.0,
                              youngest_start_s=lambda: box['supervisor'].youngest_start_s(),
                              log=log)

    def holder(index, pid):
        # READY and ALREADY_SERVING come from the relay's OWN processes on its ports (the process this
        # launcher started, or the relay that serves from this relay's volume), never from whatever listens.
        rm = relays_meta[index]
        host = str(rm.get('private_ip') or rm['public_ip'])
        volume = relay_base / 'volumes' / f'relay-{index}'
        if not volume.is_dir():
            volume = work / 'volumes' / f'relay-{index}'
        disc = _runtime_relay_discovery_port(volume) or int(rm['discovery_port'])
        ports = (int(rm['backbone_port']), disc)
        # Whose sockets they are is asked of the operating system (a look at every process): once it has
        # said "the relay's own", that stands for a few seconds as long as the ports still answer.
        kept = holder_kept.get(index)
        now = time.monotonic()
        if kept is not None and kept[0] == pid and now - kept[1] < 5.0:
            for port in ports:
                try:
                    with socket.create_connection((host, port), timeout=0.5):
                        pass
                except OSError:
                    holder_kept.pop(index, None)
                    return 'closed', f'{host}:{port} does not accept connections'
            return 'own', ''
        tree = RS.tree_pids(pid) if pid is not None else RS.relay_tree_from_volume(volume)
        out = RS.relay_ports_holder(host, ports, tree)
        if out[0] == 'own':
            holder_kept[index] = (pid, now)
        else:
            holder_kept.pop(index, None)
        return out

    holder_kept = {}

    box['supervisor'] = RS.RelaySupervisor(
        spawn=spawn, probe=probe, holder=holder, before_start=before_start,
        children=RS.descendants, end_leftovers=RS.end_leftovers,
        status=lambda index: RS.log_tail_line(relay_base / f'relay-{index}.log'),
        none_serving=none_serving, read_bytes=RS.process_read_bytes,
        stale_while_serving=watch.look if bool(getattr(args, 'auto_resume', False)) else None,
        log=log,
        backoff_s=float(getattr(args, 'restart_backoff_s', 1.0)),
        backoff_max_s=float(getattr(args, 'restart_backoff_max_s', 30.0)),
    )
    return box['supervisor']


def _watch_relays(relay_procs, stop_flag, end_at, supervisor=None) -> None:
    """The relay launcher's loop after its relays are up: until a stop signal or the end time.

    Without a supervisor (the default) one relay's exit ends the launcher, and with it every relay.
    With one (``relays --supervise``) that relay alone is started again; see relay_supervision.py.
    """
    while not stop_flag['stop']:
        if end_at is not None and time.monotonic() >= end_at:
            break
        if supervisor is not None:
            supervisor.poll()
        else:
            for index, proc, _, _, _, _ in relay_procs:
                if proc.poll() is not None:
                    raise RuntimeError(f'relay-{index} exited unexpectedly with code {proc.returncode}')
        time.sleep(0.25)


def _cmd_relays(args) -> int:
    work = Path(args.work_dir).resolve()
    # The launcher itself talks to the control store (the re-entry step of --auto-resume): on a run with the
    # run's own CA it needs the same client certificate its relays are given, or the step fails with a
    # certificate error and the relays come back refusing every control call with HEAD_STALE.
    _propagate_etcd_tls_env_from_work(work)
    info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    run_dir = Path(info['run_dir'])
    _refresh_bootstrap_source_if_needed(work, run_dir)
    pxp2p_bin = Path(info['pxp2p_bin'])
    relay_ip = info['relay_ip']
    discovery_ports = info['discovery_ports']
    backbone_ports = info['backbone_ports']
    etcd_info_path = work / 'etcd_info.json'
    if etcd_info_path.is_file():
        etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
        endpoints = ','.join(etcd_info['endpoints'])
    else:
        endpoints = ','.join(info['etcd_endpoints'])

    os.environ['MESH_DYN_PXP2P'] = str(pxp2p_bin)
    from mesh.control import production_policy as _PP, scale_profile as _SP, trunk_authority as _TA
    _pxp_compat_err = _PP.check_pxp2p_genesis_compatibility(pxp2p_bin, trust_or_run_dir=run_dir)
    if _pxp_compat_err:
        raise SystemExit(f'REFUSED_BINARY_TOO_OLD: launch_common:relays: {_pxp_compat_err}')
    ro_body = _PP.verify_and_enforce_run_object_file(
        run_dir / 'run-object.cbor',
        root_pub_path=(getattr(args, 'root_pub', None) or None),
        trust_root_sha256=(getattr(args, 'trust_root_sha256', None) or None),
        work_dir=work,
        env=os.environ,
        require_production=bool(getattr(args, 'production', False)),
        allow_legacy_unmarked=bool(getattr(args, 'allow_legacy_unmarked_run_object', False)),
        where='launch_common:relays',
        as_system_exit=True,
    )
    ro_data_source = S.data_source_of(ro_body)
    canon_info = info.get('canon_corpus')
    if ro_data_source == S.DATA_SOURCE_CANON_SERVER and not canon_info:
        raise SystemExit('REFUSED_POLICY: RunObject selects canon_server but cluster_info lacks canon_corpus')

    nas_only = bool(getattr(args, 'nas_only', False))
    relay_index = getattr(args, 'relay_index', None)
    nas_key_file = work / 'nas.key'
    nas_sock = work / 'nas.sock'

    nas_server = None
    if ro_data_source == S.DATA_SOURCE_TILE_EXPORTER and relay_index is None:
        now_ms = time.time_ns() // 1_000_000
        nas_key_bytes = os.urandom(32)
        if nas_key_file.exists():
            nas_key_file.unlink()
        fd = os.open(nas_key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as fh:
            fh.write(nas_key_bytes)

        control_pub = (work / 'keys' / 'control-service.pub').read_bytes()
        manifest = CorpusManifest((run_dir / 'corpus-manifest.cbor').read_bytes(), control_pub)
        member_table = CorpusMemberTable((run_dir / 'corpus-member-table.cbor').read_bytes(), control_pub)
        member_paths = {m['name']: Path(m['path']) for m in info['corpus_members']}
        nas_inv = ShardedMemberInventory(manifest, member_table, member_paths)
        cred_validity = _load_signed_credential_validity(run_dir, info)
        nas_server = UnixTileExporter(
            nas_sock,
            inventory=nas_inv,
            key=nas_key_bytes,
            valid_until_unix_ms=now_ms + cred_validity['nas_exporter_ttl_ms'],
            max_skew_ms=5000,
        )
        nas_thread = threading.Thread(target=nas_server.serve_forever, name='nas-unix-exporter', daemon=True)
        nas_thread.start()
        if nas_only:
            print(f'[relays] NAS_READY sock={nas_sock}', flush=True)
    elif nas_only and ro_data_source == S.DATA_SOURCE_CANON_SERVER:
        raise SystemExit('REFUSED_POLICY: --nas-only is not valid for canon_server runs')

    table = ProcessTable(track_descendants=True)
    stop_flag = {'stop': False}

    def _on_sig(_s, _f):
        stop_flag['stop'] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    supervisor = None
    relay_launch = {'fn': None}
    try:
        relay_procs = []
        if not nas_only:
            base_env = _SP.scrub_inherited(os.environ)
            base_env['MESH_DYN_PXP2P'] = str(pxp2p_bin)
            base_env['PYTHONDONTWRITEBYTECODE'] = '1'
            _ctrl_pub_file = work / 'keys' / 'control-service.pub'
            if _ctrl_pub_file.is_file() and 'MESH_CONTROL_SERVICE_PUBKEY_HEX' not in base_env:
                _cpk = _ctrl_pub_file.read_bytes()
                if len(_cpk) == 32:
                    base_env['MESH_CONTROL_SERVICE_PUBKEY_HEX'] = _cpk.hex()
            _relay_root_pub_arg = str(getattr(args, 'root_pub', '') or '').strip()
            _relay_root_pin_arg = str(getattr(args, 'trust_root_sha256', '') or '').strip()
            _relay_root_pub = _PP.resolve_pinned_root_pubkey(
                run_dir,
                root_pub_path=(_relay_root_pub_arg or None),
                trust_root_sha256=(_relay_root_pin_arg or None),
                work_dir=work,
                env=base_env,
            )
            if _relay_root_pub is not None and 'MESH_ROOT_PUBKEY_HEX' not in base_env:
                base_env['MESH_ROOT_PUBKEY_HEX'] = _relay_root_pub.hex()
            if _relay_root_pub_arg and 'MESH_ROOT_PUBKEY_PATH' not in base_env:
                base_env['MESH_ROOT_PUBKEY_PATH'] = str(Path(_relay_root_pub_arg).resolve())
            if _relay_root_pin_arg and 'MESH_TRUST_ROOT_SHA256' not in base_env:
                base_env['MESH_TRUST_ROOT_SHA256'] = _relay_root_pin_arg.lower()
            base_env.setdefault('PARALLAX_SCHEMA_PYTHON', sys.executable)
            if 'PYTHONPATH' in base_env:
                base_env.setdefault('PARALLAX_SCHEMA_PYTHONPATH', base_env['PYTHONPATH'])

            legacy_trunk = info.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME
            from mesh.runtime.backbone.admission_control import classed_admission_enabled
            classed_on = classed_admission_enabled(ro_body)
            # Base 589306942 uses 12 (legacy_trunk) / 8; classed mode sizes for 1k concurrency.
            default_workers = ('256' if legacy_trunk else '128') if classed_on else ('12' if legacy_trunk else '8')
            workers_str = str(max(4, int(os.environ.get('RELAY_WORKERS', default_workers))))
            _sp_relay_env: dict = {}
            workers_str = _SPK.relay_start(ro_body, workers_str, _sp_relay_env)
            relay_count = int(info.get('relay_count', len(backbone_ports)))
            relay_hosts_cfg = info.get('relay_hosts') or [relay_ip] * relay_count
            relays_meta = info.get('relays_meta') or [
                {
                    'index': i,
                    'region': f'r{i}',
                    'public_ip': relay_hosts_cfg[i] if i < len(relay_hosts_cfg) else relay_ip,
                    'private_ip': relay_hosts_cfg[i] if i < len(relay_hosts_cfg) else relay_ip,
                    'discovery_port': discovery_ports[i],
                    'backbone_port': backbone_ports[i],
                    'is_voter': (work / 'volumes' / f'relay-{i}' / 'control.key').is_file(),
                }
                for i in range(relay_count)
            ]
            local_host = getattr(args, 'local_host', None)
            if relay_index is not None:
                if not 0 <= int(relay_index) < relay_count:
                    raise SystemExit(f'--relay-index {relay_index} out of range 0..{relay_count - 1}')
                indices = [int(relay_index)]
            elif local_host:
                indices = [
                    i for i in range(relay_count)
                    if relays_meta[i].get('public_ip') == local_host or relays_meta[i].get('private_ip') == local_host
                ]
            else:
                indices = list(range(relay_count))
            tls_pki = info.get('tls_pki') if isinstance(info.get('tls_pki'), dict) else None
            relay_work_override = getattr(args, 'relay_work_dir', None)
            # All initial relays sealed in the run object must publish their initial-session
            # rows before initial_sessions.py can complete; spawning all relays with a brief
            # stagger avoids the Wave-1-waits-for-Wave-2 deadlock when relay_count > 3.
            launch_waves = [indices]

            deadline = time.monotonic() + 480.0
            supervisor = _relay_supervisor(args, work, run_dir, endpoints, relays_meta, relay_launch, stop_flag)
            for wave in launch_waves:
                wave_procs = []

                def _launch_relay(index, log_mode=None):
                    rm = relays_meta[index]
                    r_pub_ip = str(rm['public_ip'])
                    r_priv_ip = str(rm.get('private_ip') or r_pub_ip)
                    r_region = str(rm.get('region') or f'r{index}')
                    r_bp = int(rm['backbone_port'])
                    r_dp = int(rm['discovery_port'])
                    r_base_dir = Path(relay_work_override).resolve() if relay_work_override else work
                    r_vol_dir = r_base_dir / 'volumes' / f'relay-{index}'
                    if not r_vol_dir.is_dir():
                        r_vol_dir = work / 'volumes' / f'relay-{index}'
                    # A relay key admitted during the run (its volume holds runtime-relay.cbor): its sidecar listens
                    # where ITS OWN signed peer record says, not where the ceremony put the relay of this index. A
                    # new key in a lost relay's place takes another sidecar port on purpose: the root-signed
                    # bootstrap list still names the lost key at the old one, and a sidecar that finds another key
                    # there ends itself ("impostor peer id"); nothing answering there is only an unreachable source.
                    _rt_dp = _runtime_relay_discovery_port(r_vol_dir)
                    if _rt_dp is not None:
                        r_dp = _rt_dp
                    argv = [
                        sys.executable, '-m', 'mesh.runtime.backbone.run_backbone',
                        '--dyn-enable', '--region', r_region,
                        '--port', str(r_bp),
                        '--self', f'{r_pub_ip}:{r_bp}',
                        '--workers', workers_str,
                    ]
                    if bool(getattr(args, 'production', False)):
                        argv.append('--production')
                    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
                        argv.append('--allow-legacy-unmarked-run-object')
                    for other in range(relay_count):
                        if other != index:
                            om = relays_meta[other]
                            argv.extend(('--peer', f'{om["public_ip"]}:{om["backbone_port"]}={om.get("region", f"r{other}")}'))
                    ctrl_key_path = r_vol_dir / 'control.key'
                    r_is_voter = bool(rm.get('is_voter', ctrl_key_path.is_file()))
                    r_ctrl_key = str(ctrl_key_path) if (r_is_voter and ctrl_key_path.is_file()) else ''
                    renv = _child_env(
                        str(run_dir),
                        str(r_vol_dir),
                        str(r_vol_dir / 'blobs'),
                        endpoints,
                        r_priv_ip,
                        r_ctrl_key or None,
                        public_ip=r_pub_ip,
                        pxp2p_port=r_dp,
                        pxp2p_bin=str(pxp2p_bin),
                    )
                    if not r_ctrl_key:
                        renv.pop('MESH_DYN_CONTROL_KEY', None)
                    if 'MESH_ROOT_PUBKEY_HEX' in base_env:
                        renv['MESH_ROOT_PUBKEY_HEX'] = base_env['MESH_ROOT_PUBKEY_HEX']
                    if 'MESH_ROOT_PUBKEY_PATH' in base_env:
                        renv['MESH_ROOT_PUBKEY_PATH'] = base_env['MESH_ROOT_PUBKEY_PATH']
                    if 'MESH_TRUST_ROOT_SHA256' in base_env:
                        renv['MESH_TRUST_ROOT_SHA256'] = base_env['MESH_TRUST_ROOT_SHA256']
                    if r_priv_ip != r_pub_ip:
                        renv['MESH_DYN_BIND_HOST'] = r_priv_ip
                    if ro_data_source == S.DATA_SOURCE_CANON_SERVER:
                        renv['MESH_CANON_ROOT'] = str(canon_info['canon_root'])
                        renv['MESH_CANON_CIDX_DIR'] = str(canon_info['cidx_cache_dir'])
                    else:
                        renv['MESH_DYN_NAS_SOCKET'] = str(nas_sock)
                        renv['MESH_DYN_NAS_KEY_FILE'] = str(nas_key_file)
                    if legacy_trunk:
                        renv['MESH_BACKBONE_STORE'] = str(r_vol_dir / 'backbone.sqlite')
                        renv['MESH_BACKBONE_EVL'] = '1'
                        renv['MESH_EVL'] = '1'
                    # F1: relay blob GC MUST stay OFF by default everywhere unless explicitly
                    # requested by the operator via MESH_RELAY_BLOB_GC=1 or --enable-blob-gc.
                    if bool(getattr(args, 'enable_blob_gc', False)):
                        renv['MESH_RELAY_BLOB_GC'] = '1'
                    elif 'MESH_RELAY_BLOB_GC' in os.environ:
                        renv['MESH_RELAY_BLOB_GC'] = os.environ['MESH_RELAY_BLOB_GC']
                    # Item 3 / Item 7: sidecar_max_connections comes strictly from sealed relay_tier_policy.
                    relay_pol = ro_body.get('relay_tier_policy') if isinstance(ro_body, dict) else None
                    if isinstance(relay_pol, dict) and relay_pol.get('sidecar_max_connections'):
                        renv['MESH_PXP2P_MAX_CONNECTIONS'] = str(int(relay_pol['sidecar_max_connections']))
                    elif isinstance(relay_pol, dict) and relay_pol.get('classed_admission') is True:
                        renv['MESH_PXP2P_MAX_CONNECTIONS'] = '4096'
                    renv.update(_sp_relay_env)
                    # the signed releases the operator placed (the signers get the same directory)
                    renv.update(relay_attestation_env(work))
                    _ro_ts = ro_body.get('transport_security') if isinstance(ro_body, dict) else None
                    _ro_tls_sealed = bool(isinstance(_ro_ts, dict) and _ro_ts.get('tls_required'))
                    if tls_pki is not None and (_ro_tls_sealed or info.get('tls_enabled') or os.environ.get('MESH_GRPC_TLS', '0').strip().lower() in ('1', 'true', 'yes', 'on')):
                        rcert = (tls_pki.get('relays') or {}).get(str(index))
                        if isinstance(rcert, dict):
                            if not _ro_tls_sealed:
                                renv.setdefault('MESH_GRPC_TLS', '1')
                            renv.setdefault('MESH_GRPC_TLS_CA', str(tls_pki['ca_cert_path']))
                            renv.setdefault('MESH_GRPC_TLS_CERT', str(rcert['cert_path']))
                            renv.setdefault('MESH_GRPC_TLS_KEY', str(rcert['key_path']))
                            renv.setdefault('MESH_GRPC_TLS_RUN_GENESIS_ID', str(tls_pki['run_genesis_id_hex']))
                            renv.setdefault('MESH_ETCD_TLS_CA', str(tls_pki['ca_cert_path']))
                            renv.setdefault('MESH_ETCD_TLS_CERT', str(rcert['cert_path']))
                            renv.setdefault('MESH_ETCD_TLS_KEY', str(rcert['key_path']))
                    if legacy_trunk:
                        renv['MESH_TRUNK_AUTH_FILE'] = str(info['trunk_auth_file'])
                        renv['MESH_TRUNK_AUTH_REQUIRED'] = '1'
                        renv['MESH_TRUNK_HOME_MAP'] = str(info['trunk_home_map'])
                        renv['MESH_TRUNK_RELAYS'] = str(info['trunk_relays_env'])
                        _thc_r = None
                        if info.get('trunk_home_config') and Path(str(info['trunk_home_config'])).is_file():
                            _thc_r = json.loads(Path(str(info['trunk_home_config'])).read_text(encoding='utf-8'))
                        _rf_val = info.get('trunk_router_family')
                        if _rf_val is None and _thc_r is not None:
                            _rf_val = _thc_r.get('router_family', True)
                        renv['MESH_TRUNK_ROUTER_FAMILY'] = '1' if bool(True if _rf_val is None else _rf_val) else '0'
                        if _thc_r is not None and int(_thc_r.get('n_fragments', 24)) != 24:
                            renv['MESH_TRUNK_FRAGMENTS'] = str(int(_thc_r['n_fragments']))
                        renv['MESH_TRUNK_CKPT_MIN_REPLICAS'] = str(min(2, relay_count))
                        renv['MESH_TRUNK_KEEP_CHECKPOINTS'] = os.environ.get('MESH_TRUNK_KEEP_CHECKPOINTS', '2')
                        renv['MESH_TRUNK_KEEP_ABSOLUTES'] = os.environ.get('MESH_TRUNK_KEEP_ABSOLUTES', '2')
                        renv['MESH_TRUNK_KEEP_BLOBS'] = os.environ.get('MESH_TRUNK_KEEP_BLOBS', '12')
                        renv['MESH_BACKBONE_LOG'] = os.environ.get('MESH_BACKBONE_LOG', 'INFO')
                        _ro_p_r = work / 'run' / 'run-object.cbor'
                        _ro_r, _sealed_r = _load_verified_sealed_trunk_env(_ro_p_r)
                        _lth_r = (_ro_r.get('legacy_trunk_home') or {}) if isinstance(_ro_r, dict) else {}
                        if 'ckpt_min_replicas' in _lth_r:
                            renv['MESH_TRUNK_CKPT_MIN_REPLICAS'] = str(int(_lth_r['ckpt_min_replicas']))
                        # sealed relay storage keys win over the operator's environment (absent: unchanged)
                        from mesh.control.trunk_authority import sealed_relay_storage_env as _relay_storage_env
                        renv.update(_relay_storage_env(_lth_r))
                        for _rk in ('MESH_TRUNK_DYNAMIC_HOMES', 'MESH_TRUNK_N_HOMES'):
                            if _rk in _sealed_r:
                                renv[_rk] = _sealed_r[_rk]
                        if _ro_p_r.is_file() and (
                            _sealed_r.get('MESH_TRUNK_DYNAMIC_HOMES') == '1'
                            or _sealed_r.get('MESH_TRUNK_DYNAMIC_ROSTER') == '1'
                            or bool((_ro_r or {}).get('open_admission', {}).get('enabled'))
                        ):
                            renv['MESH_OPEN_ADMISSION_RUN_OBJECT'] = str(_ro_p_r)
                            _ei_p_r = work / 'etcd_info.json'
                            if _ei_p_r.is_file():
                                _ei_r = json.loads(_ei_p_r.read_text(encoding='utf-8'))
                                renv['MESH_OPEN_ADMISSION_ETCD_ENDPOINTS'] = ','.join(_ei_r['endpoints'])
                                renv['MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID'] = str(_ei_r.get('cluster_id_hex', ''))
                    full_env = base_env | renv
                    if legacy_trunk:
                        # Relays must not export MESH_CHECKPOINT_WALL_CLOCK (belongs to home processes).
                        full_env.pop('MESH_CHECKPOINT_WALL_CLOCK', None)
                    log_path = r_base_dir / f'relay-{index}.log'
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fh = log_path.open(log_mode or ('ab' if relay_index is not None else 'wb'))
                    proc = subprocess.Popen(
                        argv,
                        env=full_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    if supervisor is not None:
                        log_fh.close()  # the child holds its own descriptor; one per restart would leak
                    table.add(proc, argv, f'relay-{index}')
                    return (index, proc, r_priv_ip, r_bp, r_dp, log_fh)

                relay_launch['fn'] = _launch_relay
                if supervisor is not None:
                    # Every start, the first too, is the supervisor's: nothing here ends the launcher.
                    for index in wave:
                        supervisor.schedule(index)
                    while not stop_flag['stop'] and not all(supervisor.relays[i]['ready'] for i in wave):
                        supervisor.poll()
                        time.sleep(0.25)
                    continue
                for index in wave:
                    entry = _launch_relay(index)
                    relay_procs.append(entry)
                    wave_procs.append(entry)
                    if len(wave) > 3:
                        time.sleep(0.15)

                # Stagger between waves without blocking on TCP readiness inside a wave:
                # run_backbone does not bind bport or dport until dyn_runtime finishes
                # genesis head bootstrap, which requires ALL R initial relays to register
                # their initial-session rows first.
                if len(launch_waves) > 1:
                    time.sleep(0.75)

            from ops.launch.fine3 import relay_supervision as _RS

            def _relay_own_port(_index, _host, _port, _said=set()):
                # READY comes from THIS relay's processes on its port, never from whatever listens there
                def accept(p):
                    state, why = _RS.port_holder(_host, _port, _RS.tree_pids(p.pid))
                    if state == 'other' and (_index, _port) not in _said:
                        _said.add((_index, _port))
                        print(f'[relays] relay-{_index} PORT_TAKEN {why}; relay-{_index} pid={p.pid} is NOT ready',
                              flush=True)
                    return state in ('own', 'unknown'), why
                return accept

            for index, proc, bind_ip, bport, dport, _ in relay_procs:
                _wait_tcp(bind_ip, bport, deadline, proc, f'relay-{index} backbone',
                          accept=_relay_own_port(index, bind_ip, bport))
                _wait_tcp(bind_ip, dport, deadline, proc, f'relay-{index} pxp2p',
                          accept=_relay_own_port(index, bind_ip, dport))
                print(f'[relays] relay-{index} READY backbone={bind_ip}:{bport} pxp2p={bind_ip}:{dport}', flush=True)

            if supervisor is not None and not supervisor.all_ready():
                pass  # stopped while its relays were still starting
            elif relay_index is not None:
                print(f'[relays] RELAY_READY index={relay_index}', flush=True)
            else:
                print(f'[relays] RELAYS_READY bootstrap={info["bootstrap"]}', flush=True)
        end_at = None if args.duration_s <= 0 else time.monotonic() + float(args.duration_s)
        _watch_relays(relay_procs, stop_flag, end_at, supervisor=supervisor)
        print('[relays] shutting down cleanly ...', flush=True)
        return 0
    finally:
        if nas_server is not None:
            nas_server.shutdown()
            nas_server.server_close()
        table.close()


def _per_host_certs_spec(args, pki_info):
    """``prepare --per-host-certs-json FILE``: the validated file, or None when the flag is absent (then the tree
    is made as before: one control store client key, one corpus server key). Refused without a run CA."""
    path = getattr(args, 'per_host_certs_json', None)
    if not path:
        return None
    if pki_info is None:
        raise SystemExit('REFUSED_HOST_CERTS: --per-host-certs-json needs the run CA (--run-pki or --production)')
    from ops.launch.fine3.fleet import hostcerts as _hostcerts
    return _hostcerts.load_spec(path)


def _replica_own_tls(work: Path, args, cc: dict) -> tuple[str, str]:
    """The corpus replica's certificate and key: the flags, else this host's own pair (tls/canon-replica.*, a tree
    made with per-host certificates), else the one pair of a tree made before them."""
    cert, key = getattr(args, 'tls_cert', None), getattr(args, 'tls_key', None)
    if cert and key:
        return str(cert), str(key)
    from ops.launch.fine3.fleet import hostcerts as _hostcerts
    own = _hostcerts.replica_tls_files(work)
    if own is not None:
        return own
    return str(cert or cc['tls_cert']), str(key or cc['tls_key'])


def _cmd_canon_server(args) -> int:
    work = Path(args.work_dir).resolve()
    _propagate_etcd_tls_env_from_work(work)
    info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    etcd_info = json.loads((work / 'etcd_info.json').read_text(encoding='utf-8'))
    cc = info.get('canon_corpus')
    if not cc:
        raise SystemExit('cluster_info.json does not contain canon_corpus')
    ro_path = Path(info['run_dir']) / 'run-object.cbor'
    if ro_path.is_file():
        os.environ['MESH_CANON_RUN_OBJECT'] = str(ro_path)
    from mesh.data import canon_server
    tls_cert = getattr(args, 'tls_cert', None) or cc['tls_cert']
    tls_key = getattr(args, 'tls_key', None) or cc['tls_key']
    etcd_eps = getattr(args, 'etcd_endpoints', None) or ','.join(etcd_info['endpoints'])
    argv = [
        '--canon-root', str(cc['canon_root']),
        '--manifest', str(cc['manifest_json_path']),
        '--signed-manifest', str(cc['signed_manifest_path']),
        '--control-pubkey-file', str(work / 'keys' / 'control-service.pub'),
        '--val-dir', str(cc['val_dir']),
        '--cidx-cache-dir', str(cc['cidx_cache_dir']),
        '--host', str(args.host),
        '--port', str(args.port),
        '--tls-cert', str(tls_cert),
        '--tls-key', str(tls_key),
        '--run-dir', str(info['run_dir']),
        '--state-dir', str(work / 'canon_server_state'),
        '--etcd-endpoints', str(etcd_eps),
        '--etcd-cluster-id', str(etcd_info['cluster_id_hex']),
        '--allow-pubkey-file', str(work / 'keys' / 'canon-replica.pub'),
        '--io-workers', str(args.io_workers),
    ]
    for _allow in sorted((work / 'keys').glob('canon-allow-*.pub')):  # further operator readers of the corpus (the spot validator's token loader); none: nothing added
        argv.extend(['--allow-pubkey-file', str(_allow)])
    if getattr(args, 'cidx_max_bytes', None) is not None:
        argv.extend(['--cidx-max-bytes', str(args.cidx_max_bytes)])
    if bool(getattr(args, 'production', False)):
        argv.append('--production')
    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
        argv.append('--allow-legacy-unmarked-run-object')
    return canon_server.main(argv)


def _resolve_run_ca_cert_path(work: Path, info: dict | None = None) -> str:
    """Resolve the Run CA certificate path from cluster_info.json / prep_info.json / pki/tls_ca.crt."""
    if isinstance(info, dict):
        tls_pki = info.get('tls_pki') or {}
        ca_p = str(tls_pki.get('ca_cert_path') or '').strip()
        if ca_p and Path(ca_p).is_file():
            return ca_p
    prep_path = Path(work) / 'prep_info.json'
    if prep_path.is_file():
        try:
            prep = json.loads(prep_path.read_text(encoding='utf-8'))
            ca_p = str(((prep.get('pki') or {}).get('ca_cert_path')) or '').strip()
            if ca_p and Path(ca_p).is_file():
                return ca_p
        except Exception:
            pass
    default_ca = Path(work) / 'pki' / 'tls_ca.crt'
    if default_ca.is_file():
        return str(default_ca)
    return ''


def _cmd_canon_replica(args) -> int:
    work = Path(args.work_dir).resolve()
    _propagate_etcd_tls_env_from_work(work)
    info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    cc = info.get('canon_corpus')
    if not cc:
        raise SystemExit('cluster_info.json does not contain canon_corpus')
    ro_path = Path(info['run_dir']) / 'run-object.cbor'
    if ro_path.is_file():
        os.environ['MESH_CANON_RUN_OBJECT'] = str(ro_path)
    from mesh.data import canon_server
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (work / 'replica_cache')
    tls_cert = getattr(args, 'tls_cert', None) or cc['tls_cert']
    tls_key = getattr(args, 'tls_key', None) or cc['tls_key']
    run_ca_path = _resolve_run_ca_cert_path(work, info)
    ctrl_pub = work / 'keys' / 'control-service.pub'
    if not ctrl_pub.is_file():
        raise SystemExit(
            f'REFUSED_REPLICA_UNVERIFIED: required control key {ctrl_pub} is missing; refusing to start unverified replica'
        )
    tls_cert, tls_key = _replica_own_tls(work, args, cc)
    if bool(getattr(args, 'origin_replica', False)):
        argv = [
            '--origin-replica',
            '--canon-root', str(getattr(args, 'canon_root', None) or cc['canon_root']),
            '--manifest', str(getattr(args, 'manifest', None) or cc.get('manifest_json_path') or cc['manifest_path']),
            '--control-pubkey-file', str(ctrl_pub),
            '--upstream-tls-sha256', str(cc['tls_sha256']),
            '--replica-node-seed-file', str(work / 'keys' / 'canon-replica.seed'),
            '--host', str(args.host),
            '--port', str(args.port),
            '--tls-cert', str(tls_cert),
            '--tls-key', str(tls_key),
            '--run-dir', str(info['run_dir']),
            '--state-dir', str(work / 'canon_replica_state'),
            '--allow-pubkey-file', str(work / 'keys' / 'canon-replica.pub'),
            '--io-workers', str(args.io_workers),
        ]
        if getattr(args, 'upstream_url', None):
            argv.extend(['--upstream-auth-url', str(args.upstream_url)])
        if cc.get('val_dir'):
            argv.extend(['--val-dir', str(cc['val_dir'])])
        if cc.get('cidx_cache_dir'):
            argv.extend(['--cidx-cache-dir', str(cc['cidx_cache_dir'])])
    else:
        argv = [
            '--upstream-url', str(args.upstream_url),
            '--cache-dir', str(cache_dir),
            '--cache-max-bytes', str(args.cache_max_bytes),
            '--upstream-tls-sha256', str(cc['tls_sha256']),
            '--replica-node-seed-file', str(work / 'keys' / 'canon-replica.seed'),
            '--control-pubkey-file', str(ctrl_pub),
            '--host', str(args.host),
            '--port', str(args.port),
            '--tls-cert', str(tls_cert),
            '--tls-key', str(tls_key),
            '--run-dir', str(info['run_dir']),
            '--state-dir', str(work / 'canon_replica_state'),
            '--allow-pubkey-file', str(work / 'keys' / 'canon-replica.pub'),
            '--io-workers', str(args.io_workers),
        ]
    sm = cc.get('signed_manifest_path')
    if sm and Path(str(sm)).is_file():
        argv.extend(['--signed-manifest', str(sm)])
    if run_ca_path:
        argv.extend(['--upstream-tls-ca', run_ca_path])
    if int(getattr(args, 'hot_window_blocks', 0) or 0) > 0:
        argv.extend(['--hot-window-blocks', str(int(args.hot_window_blocks))])
    if int(getattr(args, 'fill_batch_blocks', 0) or 0) > 0:
        argv.extend(['--fill-batch-blocks', str(int(args.fill_batch_blocks))])
    if getattr(args, 'fill_rate_bps', None) is not None:
        argv.extend(['--fill-rate-bps', str(int(args.fill_rate_bps))])
    if getattr(args, 'fill_poll_s', None) is not None:
        argv.extend(['--fill-poll-s', str(float(args.fill_poll_s))])
    if int(getattr(args, 'replica_count', 1) or 1) > 1:
        argv.extend(['--replica-index', str(int(getattr(args, 'replica_index', 0) or 0))])
        argv.extend(['--replica-count', str(int(args.replica_count))])
    if getattr(args, 'peer_urls', None):
        argv.extend(['--peer-urls', str(args.peer_urls)])
    if getattr(args, 'max_inflight', None) is not None:
        argv.extend(['--max-inflight', str(int(args.max_inflight))])
    if getattr(args, 'auth_cache_ttl_s', None) is not None:
        argv.extend(['--auth-cache-ttl-s', str(float(args.auth_cache_ttl_s))])
    if getattr(args, 'auth_stale_grace_s', None) is not None:
        argv.extend(['--auth-stale-grace-s', str(float(args.auth_stale_grace_s))])
    # Note: do NOT pass loopback etcd_info.json endpoints to remote replicas (B1);
    # replicas authenticate fleet learners via the origin's /v1/auth/member/ endpoint
    # over their pinned Ed25519+TLS link unless explicit --etcd-endpoints are supplied.
    if getattr(args, 'etcd_endpoints', None):
        argv.extend(['--etcd-endpoints', str(args.etcd_endpoints)])
        etcd_info_path = work / 'etcd_info.json'
        if etcd_info_path.is_file():
            etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
            argv.extend(['--etcd-cluster-id', str(etcd_info['cluster_id_hex'])])
    return canon_server.main(argv)


def verify_canon_servers_block_fetch(
    work_dir: Path,
    *,
    urls: list[str],
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Preflight readiness verification (F6): authenticated fetch & cryptographic verification
    of one real block from EVERY canon server URL (origin and replica) through the exact
    learner client pipeline (CanonHttpClient + parse_block_frame + zstd_decompress +
    verify_block_commitment).
    """
    import urllib.parse
    from mesh.data.canon_server import parse_block_frame
    from mesh.data.canon_stream import CanonHttpClient
    from mesh.data.canon_trust import (
        sign_block_http_request,
        verify_block_commitment,
        verify_canon_manifest,
        verify_canon_record,
    )
    from mesh.data.canon_zstd import decompress as zstd_decompress
    from mesh.control import schema as _S
    from mesh.wire import envelope as _env

    work = Path(work_dir).resolve()
    info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    cc = info.get('canon_corpus') or {}
    if not cc:
        raise RuntimeError('CANON_PREFLIGHT_FETCH_FAILED: cluster_info.json missing canon_corpus')
    control_pub = (work / 'keys' / 'control-service.pub').read_bytes()
    replica_seed = (work / 'keys' / 'canon-replica.seed').read_bytes()
    tls_sha = bytes.fromhex(str(cc['tls_sha256']))
    signed_manifest = Path(cc['signed_manifest_path']).read_bytes()
    ro_path = Path(info.get('run_dir', work / 'run')) / 'run-object.cbor'
    if ro_path.is_file():
        ro = _S.RUN_OBJECTS.decode(_env.verify('run-object', ro_path.read_bytes(), control_pub).body_bytes)
        binding = _S.binding_of(ro)
        manifest, _rec = verify_canon_manifest(
            signed_manifest,
            control_pubkey=control_pub,
            run_object=ro,
            require_initial_pin=True,
        )
    else:
        binding = info.get('binding')
        if not isinstance(binding, dict):
            prep_path = work / 'prep_info.json'
            if prep_path.is_file():
                binding = json.loads(prep_path.read_text(encoding='utf-8')).get('binding')
        if not isinstance(binding, dict):
            raise RuntimeError(
                'CANON_PREFLIGHT_FETCH_FAILED: run binding missing from run-object.cbor, cluster_info.json, and prep_info.json'
            )
        ro = dict(binding)
        verified_rec = verify_canon_record('canon-manifest', signed_manifest, control_pub)
        manifest = json.loads(bytes(verified_rec.body['manifest_json']).decode('utf-8'))
    members = manifest.get('members') or []
    if not members:
        raise RuntimeError('CANON_PREFLIGHT_FETCH_FAILED: signed manifest has no active members')
    m_meta = members[0]
    member_name = str(m_meta['member'])
    block_idx = 0
    block_path = f'/v1/block/{urllib.parse.quote(member_name)}/{block_idx}'

    def _signer(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method,
            path=path,
            node_seed=replica_seed,
            incarnation=1,
            binding=binding,
            timestamp_ms=int(time.time() * 1000),
            nonce=os.urandom(12).hex(),
        )

    run_ca_path = _resolve_run_ca_cert_path(work, info)
    verified: list[dict[str, Any]] = []
    for raw_url in urls:
        url = str(raw_url).strip().rstrip('/')
        if not url:
            continue
        http = CanonHttpClient(
            [url],
            auth_signer=_signer,
            tls_cert_sha256=tls_sha,
            tls_ca_path=(run_ca_path or None),
            timeout_s=float(timeout_s),
        )
        try:
            status, _hdrs, raw_frame, used_url = http.get(block_path)
            if status != 200:
                raise RuntimeError(f'HTTP {status}')
            blk_ntok, blk_sha256, blk_class, _entries, entries_wire, zstd_view, proof_obj, end = parse_block_frame(raw_frame, 0)
            if end != len(raw_frame):
                raise ValueError(f'trailing bytes in CNBK frame ({len(raw_frame) - end})')
            raw_tokens = zstd_decompress(bytes(zstd_view), expected_size=blk_ntok * 4)
            if len(raw_tokens) != int(blk_ntok) * 4:
                raise ValueError(f'short decompressed block: got={len(raw_tokens)} want={int(blk_ntok) * 4}')
            verify_block_commitment(
                member_row=m_meta,
                block_idx=block_idx,
                blk_ntok=blk_ntok,
                blk_sha256=blk_sha256,
                blk_class=blk_class,
                entries_wire=entries_wire,
                raw_tokens=raw_tokens,
                proof_obj=proof_obj,
                control_pubkey=control_pub,
                run_object=ro,
            )
            verified.append({
                'url': used_url,
                'member': member_name,
                'block_idx': block_idx,
                'tokens': int(blk_ntok),
                'frame_bytes': len(raw_frame),
                'sha256': blk_sha256.hex(),
            })
        except Exception as exc:
            raise RuntimeError(
                f'CANON_PREFLIGHT_FETCH_FAILED url={url} member={member_name} block_idx={block_idx}: {exc}'
            ) from exc
        finally:
            http.close()

    if not verified:
        raise RuntimeError('CANON_PREFLIGHT_FETCH_FAILED: no canon server URLs provided')
    return {'ok': True, 'verified': verified}


def _cmd_verify_canon_servers(args) -> int:
    urls = [u.strip() for u in str(args.urls).split(',') if u.strip()]
    res = verify_canon_servers_block_fetch(
        Path(args.work_dir),
        urls=urls,
        timeout_s=float(args.timeout_s),
    )
    print(f'CANON_SERVERS_PREFLIGHT_VERIFIED {json.dumps(res, sort_keys=True)}', flush=True)
    return 0


def _active_relays_from_store(store, run_id: str) -> dict[bytes, bytes]:
    """Read live, unfenced, lease-backed active relay peer_id -> pubkey map from relays/0 (N9)."""
    from mesh.control import schema as _S
    from mesh.control.relay_sessions import RELAY_AUTH
    from mesh.wire import ids as _ids

    relays_part = _S.Partition(str(run_id), 'relays')
    relay_rows, _ = store.range_prefix(relays_part.key('relay/'))
    auth_rows, _ = store.range_prefix(relays_part.key('relay-auth/'))
    fence_rows, _ = store.range_prefix(relays_part.key('fence/relay/'))

    fenced_hex: set[str] = set()
    fence_pfx = relays_part.key('fence/relay/')
    for r in fence_rows:
        if r.key.startswith(fence_pfx):
            fenced_hex.add(r.key[len(fence_pfx):])

    auth_by_peer: dict[bytes, bytes] = {}
    for r in auth_rows:
        if int(getattr(r, 'lease', 0) or 0) <= 0:
            continue
        try:
            auth = RELAY_AUTH.decode(r.value)
        except Exception:
            continue
        peer = bytes(auth['peer_id'])
        pub = bytes(auth['pubkey'])
        if auth.get('role') == 'relay' and len(pub) == 32 and _ids.peer_id(pub) == peer:
            auth_by_peer[peer] = pub

    out: dict[bytes, bytes] = {}
    for r in relay_rows:
        try:
            rec = _S.RELAY_RECORD.decode(r.value)
        except Exception:
            continue
        if rec.get('status') != 'active':
            continue
        peer = bytes(rec['peer_id'])
        if peer.hex() in fenced_hex:
            continue
        pub = auth_by_peer.get(peer)
        if pub is not None:
            out[peer] = pub
    return out


def _open_live_canon_data_authority(
    work_dir: Path,
    *,
    require_leader: bool = True,
    clock=None,
):
    """Connect to live etcd for ``work_dir`` and construct a real ``DataAuthority`` on the grants partition."""
    from mesh.control import schema as _S, txn as _T
    from mesh.control.client import EtcdControlStore
    from mesh.data.canon_authority_state import CanonManifestStore
    from mesh.data.grants import DataAuthority
    from mesh.wire import envelope as _env

    work = Path(work_dir).resolve()
    etcd_info = json.loads((work / 'etcd_info.json').read_text(encoding='utf-8'))
    info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    cc = info.get('canon_corpus') or {}
    if not cc:
        raise RuntimeError('cluster_info.json does not contain canon_corpus')
    cid_hex = etcd_info.get('cluster_id_hex')
    expected_cid = int(str(cid_hex), 16) if cid_hex else None
    store = EtcdControlStore(list(etcd_info['endpoints']), expected_cluster_id=expected_cid)
    run_dir = Path(info.get('run_dir', work / 'run'))
    control_pub = (work / 'keys' / 'control-service.pub').read_bytes()
    ro = _S.RUN_OBJECTS.decode(_env.verify('run-object', (run_dir / 'run-object.cbor').read_bytes(), control_pub).body_bytes)
    binding = _S.lineage_binding(**_S.binding_of(ro))
    partition = _S.Partition(ro['run_id'], 'grants')
    signed_manifest = Path(cc['signed_manifest_path']).read_bytes()
    ms = CanonManifestStore(
        signed_manifest,
        control_pub,
        ro,
        require_initial_pin=True,
        canon_root=cc.get('canon_root'),
        cidx_cache_dir=cc.get('cidx_cache_dir'),
    )
    suffix = _S.svc_key('data', partition)
    row, _ = store.get(partition.key(suffix))
    if row is None:
        if require_leader:
            raise RuntimeError(
                'NO_ACTIVE_DATA_LEADER: no live svc/data election leader in etcd; '
                'start relays before resetting the canon quarantine circuit breaker'
            )
        guard = _T.ElectionGuard(suffix, 0, b'', 0)
    else:
        guard = _T.ElectionGuard(suffix, row.mod_revision, row.value, row.lease)
    learner_verifier = None
    from mesh.control import learner_tier as _LT
    if _LT.is_enabled(ro):
        adm_store = _LT.LearnerAdmissionStore(store, ro)
        learner_verifier = _LT.LearnerAuthVerifier(
            store,
            ro,
            active_relays=lambda: _active_relays_from_store(store, ro['run_id']),
            admission_store=adm_store,
            clock=clock,
        )
    auth = DataAuthority(
        store,
        partition,
        binding,
        guard,
        ro,
        ms,
        throughput=None,
        clock=clock,
        supported_run_versions=(ro['v'],),
        learner_verifier=learner_verifier,
    )
    return auth, store


def canon_quarantine_status(work_dir: Path) -> dict[str, Any]:
    """Read live canon scheduler and quarantine circuit-breaker status from etcd (Review A F6 / N3)."""
    auth, _store = _open_live_canon_data_authority(Path(work_dir), require_leader=False)
    return auth.canon_status()


def reset_canon_quarantine_halt(
    work_dir: Path,
    *,
    operator: str,
    reason: str,
    clear_quarantined: bool = False,
    clock=None,
) -> dict[str, Any]:
    """Operator CLI/API reset for a tripped canon quarantine circuit breaker (Review A F6 / N3)."""
    auth, _store = _open_live_canon_data_authority(Path(work_dir), require_leader=True, clock=clock)
    out = auth.reset_canon_quarantine_halt(
        operator=str(operator),
        reason=str(reason),
        clear_quarantined=bool(clear_quarantined),
    )
    return {
        'ok': bool(out.ok),
        'status_code': out.status.name,
        'detail': str(out.detail or ''),
        'status': auth.canon_status(),
    }


def auto_reset_canon_quarantine_halt(
    work_dir: Path,
    *,
    urls: list[str] | None = None,
    probe_fn=None,
    quarantine_window_ms: int | None = None,
    timeout_s: float = 30.0,
    clock=None,
) -> dict[str, Any]:
    """Automatic cooldown + verified block-fetch probe reset for a tripped canon quarantine breaker (Review A F6 / N3)."""
    from mesh.data.canon_authority_state import DEFAULT_QUARANTINE_WINDOW_MS

    work = Path(work_dir).resolve()
    auth, _store = _open_live_canon_data_authority(work, require_leader=True, clock=clock)
    if probe_fn is None:
        probe_urls = list(urls or [])
        if not probe_urls:
            ro_policy = auth.ro.get('canon_policy') or {}
            probe_urls = list(ro_policy.get('block_server_urls') or [])
        if not probe_urls:
            raise RuntimeError('auto-reset requires --urls or block_server_urls in RunObject canon_policy')

        def _real_probe(_sched):
            res = verify_canon_servers_block_fetch(work, urls=probe_urls, timeout_s=float(timeout_s))
            return True, f"verified_{len(res['verified'])}_servers"

        probe_fn = _real_probe

    win_ms = int(DEFAULT_QUARANTINE_WINDOW_MS if quarantine_window_ms is None else quarantine_window_ms)
    out = auth.try_auto_reset_canon_quarantine_halt(
        probe_fn=probe_fn,
        quarantine_window_ms=win_ms,
    )
    return {
        'ok': bool(out.ok),
        'status_code': out.status.name,
        'detail': str(out.detail or ''),
        'status': auth.canon_status(),
    }


def _cmd_canon_quarantine_status(args) -> int:
    st = canon_quarantine_status(Path(args.work_dir))
    print(json.dumps(st, indent=2, sort_keys=True, default=str), flush=True)
    return 0


def _cmd_reset_canon_quarantine_halt(args) -> int:
    res = reset_canon_quarantine_halt(
        Path(args.work_dir),
        operator=args.operator,
        reason=args.reason,
        clear_quarantined=bool(args.clear_quarantined),
    )
    print(json.dumps(res, indent=2, sort_keys=True, default=str), flush=True)
    return 0 if res['ok'] else 2


def _cmd_auto_reset_canon_quarantine_halt(args) -> int:
    urls = [u.strip() for u in str(args.urls or '').split(',') if u.strip()]
    res = auto_reset_canon_quarantine_halt(
        Path(args.work_dir),
        urls=urls or None,
        quarantine_window_ms=args.quarantine_window_ms,
        timeout_s=float(args.timeout_s),
    )
    print(json.dumps(res, indent=2, sort_keys=True, default=str), flush=True)
    return 0 if res['ok'] else 2


def _cmd_supervisor(args) -> int:
    volume = Path(args.volume).resolve()
    token_file = Path(args.token_file).resolve()
    trust_dir = Path(args.trust_dir).resolve()
    image_class_file = Path(args.image_class_file).resolve()
    pxp2p_bin = Path(args.pxp2p).resolve()
    from mesh.control import production_policy as _PP
    _sup_pxp_err = _PP.check_pxp2p_genesis_compatibility(pxp2p_bin, trust_or_run_dir=trust_dir)
    if _sup_pxp_err:
        raise SystemExit(f'REFUSED_BINARY_TOO_OLD: launch_common:supervisor: {_sup_pxp_err}')

    os.environ[ENV_TRUST_DIR] = str(trust_dir)
    _sup_root_pin = str(getattr(args, 'trust_root_sha256', '') or os.environ.get('PARALLAX_TRUST_ROOT_SHA256', '') or '').strip().lower()
    if _sup_root_pin:
        os.environ['PARALLAX_TRUST_ROOT_SHA256'] = _sup_root_pin
    os.environ['PARALLAX_PXP2P'] = str(pxp2p_bin)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    # F14: pass Run CA & run_genesis_id to learner processes when ceremony enabled TLS.
    ci_path = trust_dir.parent / 'cluster_info.json'
    if ci_path.is_file():
        try:
            ci = json.loads(ci_path.read_text(encoding='utf-8'))
            tpki = ci.get('tls_pki') if isinstance(ci, dict) else None
            if isinstance(tpki, dict) and ci.get('tls_enabled'):
                os.environ.setdefault('MESH_GRPC_TLS', '1')
                os.environ.setdefault('MESH_GRPC_TLS_CA', str(tpki['ca_cert_path']))
                os.environ.setdefault('MESH_GRPC_TLS_RUN_GENESIS_ID', str(tpki['run_genesis_id_hex']))
        except Exception:
            pass
    if getattr(args, 'allow_legacy_canon_cursor', False):
        os.environ['MESH_ALLOW_LEGACY_CANON_CURSOR'] = '1'
    os.environ.setdefault('PARALLAX_SCHEMA_PYTHON', sys.executable)
    if 'PYTHONPATH' in os.environ:
        os.environ.setdefault('PARALLAX_SCHEMA_PYTHONPATH', os.environ['PYTHONPATH'])

    observed_ranks = []

    def _observe_rank(proc, rank, generation):
        rec = {'pid': proc.pid, 'rank': rank, 'generation': generation, 'ts_unix_s': time.time()}
        observed_ranks.append(rec)
        print(f'[supervisor:{args.name}] OBSERVED_RANK {json.dumps(rec)}', flush=True)

    deps = Dependencies.production(local_clock_only=False)
    deps.observe_rank = _observe_rank
    cap = {'gpu_ids': '0'} if args.backend == 'cuda' else {'metal': '1'}

    raw_fbs: list[str] = []
    if os.environ.get('PARALLAX_BOOTSTRAP_FALLBACKS'):
        raw_fbs.extend(x.strip() for x in os.environ['PARALLAX_BOOTSTRAP_FALLBACKS'].split(',') if x.strip())
    for item in (getattr(args, 'bootstrap_fallback', None) or []):
        raw_fbs.extend(x.strip() for x in str(item).split(',') if x.strip())
    # sealed relay_tier_policy.signed_bootstrap: follow the fleet to the addresses of the newest
    # validator-signed relay list before starting (absent: the two values are returned unchanged)
    from mesh.control import bootstrap_record as _boot_rec
    args.bootstrap, raw_fbs = _boot_rec.learner_bootstraps_if_sealed(
        trust_dir, volume, args.bootstrap, raw_fbs, log=lambda m: print(f'[supervisor:{args.name}] {m}', flush=True))
    _boot_rec.start_cache_refresher_if_sealed(trust_dir, volume)   # keeps the cached record current while running
    config = SupervisorConfig(
        bootstrap=args.bootstrap,
        bootstrap_fallbacks=tuple(dict.fromkeys(raw_fbs)),
        volume=volume,
        rank_count=1,
        stagger_s=0.0,
        sigkill_grace_s=5.0,
        status_port=args.status_port,
        package_digest=args.package_digest,
        image_class_file=image_class_file,
        requested_image_class='prod',
        boot_deadline_s=420.0,
        cpu=False,
        token_file=token_file,
        capacity=cap,
        pxp2p_bin=pxp2p_bin,
        policy_version=2,
        capacity_class=args.capacity_class,
        backend=args.backend,
    )
    if args.backend == 'mlx-metal':
        os.environ.setdefault('MLX_ENABLE_TF32', '0')
    print(f'[supervisor:{args.name}] launching run_supervisor ({args.capacity_class}/{args.backend}) -> {args.bootstrap}', flush=True)
    code = run_supervisor(config, dependencies=deps)
    summary = {
        'name': args.name,
        'host': socket.gethostname(),
        'capacity_class': args.capacity_class,
        'backend': args.backend,
        'supervisor_exit_code': code,
        'observed_ranks': observed_ranks,
        'volume': str(volume),
    }
    exit_file = volume / 'supervisor_exit.json'
    if exit_file.is_file():
        summary['supervisor_exit_json'] = json.loads(exit_file.read_text(encoding='utf-8'))
    for log_name in ('supervisor.log', 'pxp2p.log', 'rank0.log'):
        lp = volume / 'logs' / log_name
        if lp.is_file():
            summary[log_name] = lp.read_text(encoding='utf-8', errors='replace')[-6000:]
    out_path = Path(args.summary_out) if args.summary_out else volume / 'participant_summary.json'
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[supervisor:{args.name}] DONE exit_code={code} summary={out_path}', flush=True)
    return code


def _cmd_handout_reserved(args) -> int:
    """Materialize a clean 0600 node volume + freshly minted join.token + trust bundle for a reserved identity."""
    from nacl.signing import SigningKey as _SigningKey
    from mesh.identity.keys import _atomic_write as _id_write, _encode_node_key as _enc_nk, _prepare_volume as _prep_vol

    work = Path(args.work_dir).resolve()
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    reserved_list = prep_info.get('reserved_participants') or []
    rpart = next((r for r in reserved_list if r['name'] == args.name), None)
    if rpart is None:
        raise SystemExit(f'unknown reserved participant {args.name!r} (declared: {[r["name"] for r in reserved_list]})')

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_dir = _prep_vol(out_dir / f'vol_{args.name}')
    seed = Path(rpart['seed_file']).read_bytes()
    pub = bytes(_SigningKey(seed).verify_key)
    peer = ids.peer_id(pub)
    if ids.participant_id(pub) != rpart['participant_id']:
        raise SystemExit(f'seed/pubkey mismatch for reserved participant {args.name!r}')

    node_key_path = vol_dir / 'node.key'
    _id_write(node_key_path, _enc_nk(seed))
    os.chmod(node_key_path, 0o600)
    _id_write(vol_dir / 'node.seq', cbor.encode({'peer_id': peer, 'last_seq': 1}))
    _id_write(vol_dir / 'launch_generation', b'1')
    _id_write(vol_dir / 'join.seq', cbor.encode({'peer_id': peer, 'sequences': {}}))

    token_out = vol_dir / 'join.token'
    _cmd_mint_token(argparse.Namespace(
        work_dir=str(work),
        name=args.name,
        capacity_class=rpart['capacity_class'],
        out=str(token_out),
    ))
    os.chmod(token_out, 0o600)

    trust_dst = out_dir / 'trust'
    if trust_dst.exists():
        shutil.rmtree(trust_dst)
    shutil.copytree(work / 'trust', trust_dst)
    shutil.copy2(work / 'IMAGE_CLASS', out_dir / 'IMAGE_CLASS')
    shutil.copy2(work / 'cluster_info.json', out_dir / 'cluster_info.json')

    print(
        f'[handout-reserved] READY name={args.name} class={rpart["capacity_class"]} '
        f'participant_id={rpart["participant_id"]} volume={vol_dir} token={token_out}',
        flush=True,
    )
    return 0


def _cmd_mint_token(args) -> int:
    work = Path(args.work_dir).resolve()
    run_dir = work / 'run'
    key_dir = work / 'keys'
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    pubkey_file_arg = getattr(args, 'pubkey_file', None)
    if pubkey_file_arg:
        pub = Path(pubkey_file_arg).resolve().read_bytes()
        cap_class = args.capacity_class or 'spark-gb10-128'
        default_vol = work / 'participants' / args.name
    else:
        all_parts = list(prep_info['participants']) + list(prep_info.get('reserved_participants') or [])
        part = next((p for p in all_parts if p['name'] == args.name), None)
        if part is None:
            raise SystemExit(f'unknown participant {args.name!r} (pass --pubkey-file for post-genesis keys)')
        pub = Path(part['pubkey_file']).read_bytes()
        cap_class = args.capacity_class or part['capacity_class']
        default_vol = Path(part['volume']) if 'volume' in part else (work / 'participants' / args.name)
    now_ms = int(time.time_ns() // 1_000_000)
    out = Path(args.out).resolve() if args.out else default_vol / 'join.token'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    mint_dir = run_dir
    tmp_view = None
    if not (run_dir / 'tiles').exists() and (work / 'tiles_archive').is_dir():
        tmp_view = work / f'.mint_view_{os.getpid()}'
        if tmp_view.exists():
            shutil.rmtree(tmp_view)
        tmp_view.mkdir()
        for child in run_dir.iterdir():
            (tmp_view / child.name).symlink_to(child)
        (tmp_view / 'tiles').symlink_to(work / 'tiles_archive')
        mint_dir = tmp_view
    cred_validity = _load_signed_credential_validity(run_dir, prep_info)
    tok_nb, tok_exp = CV.window_for(now_ms, cred_validity, 'join_token_ttl_ms')
    try:
        minted = mint_token(
            run_dir=mint_dir,
            node_pubkey=pub,
            issuer_seed=(key_dir / 'control-service.seed').read_bytes(),
            capacity_class=cap_class,
            token_id=os.urandom(16).hex(),
            not_before_unix_ms=tok_nb,
            expiry_unix_ms=tok_exp,
            out=out,
            now_ms=now_ms,
            check_genesis_peers=False,
        )
    finally:
        if tmp_view is not None and tmp_view.exists():
            shutil.rmtree(tmp_view)
    print(f'[mint-token] {args.name} token_id={minted.get("token_id")} out={out}', flush=True)
    return 0


def _generate_trunk_roster_and_auth(
    *,
    work: Path,
    prep_info: dict,
    n_homes: int,
    roster_out: Path,
    auth_out: Path,
    home_keys_dir: Path,
    max_tokens_per_step: int = 16384,
) -> tuple[dict, dict]:
    """Generate lambda trunk roster.json, per-home Ed25519 keys, and fail-closed relay trunk_auth.json."""
    from mesh.runtime.backbone.trunk_auth import (
        load_ed25519_keypair,
        node_id_for_pubkey,
        write_ed25519_keypair,
    )

    key_dir = work / 'keys'
    control_pub = (key_dir / 'control-service.pub').read_bytes()
    members: dict[str, dict] = {}
    admitted_nodes: dict[str, dict] = {}
    for part in prep_info['participants']:
        pub = Path(part['pubkey_file']).read_bytes()
        nid = node_id_for_pubkey(pub)
        members[str(nid)] = {
            'owner': True,
            'weight': 1.0,
            'max_tokens_per_step': int(max_tokens_per_step),
            'participant_id': part['participant_id'],
            'name': part['name'],
        }
        admitted_nodes[str(nid)] = {
            'participant_id': part['participant_id'],
            'pubkey_hex': pub.hex(),
            'name': part['name'],
        }
    for rpart in (prep_info.get('reserved_participants') or []):
        pub = Path(rpart['pubkey_file']).read_bytes()
        nid = node_id_for_pubkey(pub)
        members[str(nid)] = {
            'owner': False,
            'spare': True,
            'weight': 1.0,
            'max_tokens_per_step': int(max_tokens_per_step),
            'participant_id': rpart['participant_id'],
            'name': rpart['name'],
        }

    home_keys_dir.mkdir(parents=True, exist_ok=True)
    home_pubkeys: dict[str, str] = {}
    for i in range(int(n_homes)):
        holder_id = 100 + i
        kpath = home_keys_dir / f'home-{i}.key'
        if kpath.is_file():
            _seed, pub = load_ed25519_keypair(kpath)
        else:
            _seed, pub = write_ed25519_keypair(kpath)
        home_pubkeys[str(holder_id)] = pub.hex()

    roster_doc = {
        'roster_epoch': 0,
        'members': members,
    }
    auth_doc = {
        'require_auth': True,
        'control_service_pubkey_hex': control_pub.hex(),
        'admitted_nodes': admitted_nodes,
        'home_pubkeys': home_pubkeys,
    }
    roster_out.parent.mkdir(parents=True, exist_ok=True)
    roster_out.write_text(json.dumps(roster_doc, indent=2, sort_keys=True), encoding='utf-8')
    auth_out.parent.mkdir(parents=True, exist_ok=True)
    auth_out.write_text(json.dumps(auth_doc, indent=2, sort_keys=True), encoding='utf-8')
    return roster_doc, auth_doc


def _validate_trunk_roster_max_tokens(
    roster_path: Path,
    *,
    min_tokens_per_step: int,
    allow_empty: bool = False,
    allow_empty_roster: bool = False,
) -> dict:
    """Validate that a trunk roster JSON exists, is well-formed, and admits offers of `min_tokens_per_step`."""
    try:
        doc = json.loads(roster_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f'REFUSED_TRUNK_ROSTER_INVALID: cannot read trunk roster {roster_path}: {exc}'
        ) from exc
    if not isinstance(doc, dict) or not isinstance(doc.get('members'), dict) or (not doc['members'] and not (allow_empty or allow_empty_roster)):
        raise SystemExit(
            f'REFUSED_TRUNK_ROSTER_INVALID: trunk roster {roster_path} missing non-empty members map'
        )
    for nid, info in sorted(doc['members'].items()):
        if not isinstance(info, dict):
            raise SystemExit(
                f'REFUSED_TRUNK_ROSTER_INVALID: trunk roster {roster_path} member {nid!r} is not a dict'
            )
        raw_mtps = info.get('max_tokens_per_step')
        try:
            mtps = int(raw_mtps)
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f'REFUSED_TRUNK_ROSTER_INVALID: trunk roster {roster_path} member {nid!r} '
                f'has invalid max_tokens_per_step={raw_mtps!r}'
            ) from exc
        if mtps < int(min_tokens_per_step):
            raise SystemExit(
                f'REFUSED_TRUNK_ROSTER_TOKENS_BOUND: trunk roster {roster_path} member {nid!r} '
                f'has max_tokens_per_step={mtps} < batch_tokens={int(min_tokens_per_step)}; '
                f'offers would be refused with tokens_bound'
            )
    return doc


def _ensure_trunk_roster_and_auth(
    *,
    work: Path,
    prep_info: dict,
    n_homes: int,
    roster_path: Path,
    auth_path: Path,
    home_keys_dir: Path,
    batch_tokens: int,
    eff_max_tokens_per_step: int,
    explicit_roster: bool,
    allow_empty_roster: bool = False,
) -> dict:
    """Generate, regenerate (when auto-managed and stale), or refuse (when explicit/invalid) the trunk roster."""
    oa_cfg_r = prep_info.get('open_admission')
    allow_empty = bool(allow_empty_roster) or (isinstance(oa_cfg_r, dict) and bool(oa_cfg_r.get('allow_zero_learners', False)))
    need_generate = (not roster_path.is_file() or not auth_path.is_file())
    if not need_generate:
        if explicit_roster:
            return _validate_trunk_roster_max_tokens(roster_path, min_tokens_per_step=batch_tokens, allow_empty=allow_empty)
        try:
            doc = json.loads(roster_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f'REFUSED_TRUNK_ROSTER_INVALID: cannot read existing trunk roster {roster_path}: {exc}'
            ) from exc
        if not isinstance(doc, dict) or not isinstance(doc.get('members'), dict) or (not doc['members'] and not allow_empty):
            raise SystemExit(
                f'REFUSED_TRUNK_ROSTER_INVALID: existing trunk roster {roster_path} missing non-empty members map'
            )
        stale_members: list[tuple[str, int]] = []
        for nid, info in sorted(doc['members'].items()):
            if not isinstance(info, dict):
                raise SystemExit(
                    f'REFUSED_TRUNK_ROSTER_INVALID: existing trunk roster {roster_path} member {nid!r} is not a dict'
                )
            try:
                mtps = int(info.get('max_tokens_per_step'))
            except (TypeError, ValueError) as exc:
                raise SystemExit(
                    f'REFUSED_TRUNK_ROSTER_INVALID: existing trunk roster {roster_path} member {nid!r} '
                    f'has invalid max_tokens_per_step={info.get("max_tokens_per_step")!r}'
                ) from exc
            if mtps < int(batch_tokens):
                stale_members.append((str(nid), mtps))
        if stale_members:
            print(
                f'[finalize] TRUNK_ROSTER_REGENERATED path={roster_path} stale_members={stale_members} '
                f'batch_tokens={int(batch_tokens)} new_max_tokens_per_step={int(eff_max_tokens_per_step)}',
                flush=True,
            )
            need_generate = True
    if need_generate:
        _generate_trunk_roster_and_auth(
            work=work,
            prep_info=prep_info,
            n_homes=n_homes,
            roster_out=roster_path,
            auth_out=auth_path,
            home_keys_dir=home_keys_dir,
            max_tokens_per_step=int(eff_max_tokens_per_step),
        )
    return _validate_trunk_roster_max_tokens(roster_path, min_tokens_per_step=batch_tokens, allow_empty=allow_empty)


def _read_export_bytes(root: dict, objects_dir: Path, cid: bytes) -> bytes:
    """Read a content-addressed export payload (single blob or sliced payload via canonical payload_bytes)."""
    from mesh.runtime.fleet_native_initial import payload_bytes
    from mesh.runtime.fleet_native_payloads import table as payload_table

    def _fetch(obj_cid: bytes) -> bytes:
        p = objects_dir / obj_cid.hex()
        if not p.is_file():
            raise FileNotFoundError(f'export object missing: {obj_cid.hex()}')
        raw = p.read_bytes()
        if ids.cid(raw) != obj_cid:
            raise RuntimeError(f'export object digest mismatch for {obj_cid.hex()[:16]}')
        return raw

    direct = objects_dir / cid.hex()
    if direct.is_file():
        return _fetch(cid)
    if root:
        payloads = payload_table(root, _fetch)
        if cid in payloads:
            return payload_bytes(payloads, cid, _fetch)
    raise FileNotFoundError(f'export object missing: {cid.hex()}')


def _generate_trunk_genesis_from_export(
    *,
    work: Path,
    prep_info: dict,
    export_meta: dict,
    out_dir: Path,
    info_out: Path,
    n_fragments: int = 24,
    router_family: bool = True,
    gdn2_scalar_sync: str = 'trunk_avg',
) -> dict:
    """Extract version-0 canonical trunk genesis directly from the signed step-zero spark-main-v2 export."""
    import math
    import torch
    from mesh.backends.spark_gb10.checkpoint import REF
    from mesh.runtime.export_init import genesis_identity_sha256
    from mesh.runtime.fleet_formats.tensors import TensorBytes, unpack
    from mesh.runtime.legacy_trunk_binding import build_trunk_fragments
    from mesh.runtime.trunk_syncer import router_avg as _router_avg
    from mesh.runtime.trunk_syncer.learner import FragmentLayout
    from ops.a1 import genesis_manifest as gm

    os.environ['MESH_TRUNK_ROUTER_FAMILY'] = '1' if router_family else '0'
    os.environ['MESH_GDN2_SCALAR_SYNC'] = str(gdn2_scalar_sync)

    objects_dir = Path(export_meta['objects_dir']).resolve()
    cand_entries = list(export_meta.get('entries') or ()) + list(export_meta.get('class_templates') or ())
    if not cand_entries:
        raise RuntimeError('export_meta has neither entries nor class_templates for trunk genesis')
    spark_entry = next(
        (e for e in cand_entries if e.get('capacity_class') == 'spark-gb10-128'),
        cand_entries[0],
    )
    root_cid = bytes.fromhex(spark_entry['cid'])
    root = unpack(_read_export_bytes({}, objects_dir, root_cid))
    desc = root['descriptor']
    if desc.get('kind') not in ('spark-main-v1', 'spark-main-v2'):
        raise RuntimeError(f'unexpected export descriptor kind: {desc.get("kind")!r}')

    recipe = unpack(_read_export_bytes(root, objects_dir, desc['recipe']))
    trunk_opt_names = {
        str(n)
        for grp in recipe['trunk']['groups']
        for n in grp['params']
    }
    ckpt_row = unpack(_read_export_bytes(root, objects_dir, desc['checkpoint']))
    model_state = ckpt_row['state']['model']

    quantile_prefixes: set[str] = set()
    if router_family:
        for name in model_state:
            if _router_avg.beta_name(name) and name.endswith('router.qb_beta'):
                quantile_prefixes.add(name[:-len('router.qb_beta')])

    selected_names: list[str] = []
    for name in model_state:
        if '.packed.' in name or ('.experts.' in name and '.shared_experts.' not in name):
            continue
        if router_family and _router_avg.bias_name(name):
            prefix = name[:-len('router.expert_bias')] if name.endswith('router.expert_bias') else ''
            if prefix in quantile_prefixes:
                continue
            selected_names.append(name)
            continue
        if router_family and _router_avg.beta_name(name):
            selected_names.append(name)
            continue
        if name in trunk_opt_names:
            selected_names.append(name)

    if not selected_names:
        raise RuntimeError('no trunk tensors selected from step-zero export')

    from mesh.runtime.fleet_native_initial import payload_bytes
    from mesh.runtime.fleet_native_payloads import table as payload_table

    def _fetch_obj(obj_cid: bytes) -> bytes:
        p = objects_dir / obj_cid.hex()
        if not p.is_file():
            raise FileNotFoundError(f'export object missing: {obj_cid.hex()}')
        raw = p.read_bytes()
        if ids.cid(raw) != obj_cid:
            raise RuntimeError(f'export object digest mismatch for {obj_cid.hex()[:16]}')
        return raw

    root_payloads = payload_table(root, _fetch_obj)

    def _read_chunk(chunk_cid: bytes) -> bytes:
        p = objects_dir / chunk_cid.hex()
        if p.is_file():
            return _fetch_obj(chunk_cid)
        if chunk_cid in root_payloads:
            return payload_bytes(root_payloads, chunk_cid, _fetch_obj)
        raise FileNotFoundError(f'export chunk missing: {chunk_cid.hex()}')

    def _decode_ref(ref_obj: dict) -> torch.Tensor:
        dtype_name, shape, chunks = ref_obj[REF]
        tdtype = getattr(torch, dtype_name)
        result = torch.empty(shape, dtype=tdtype)
        offset = 0
        for digest_hex in chunks:
            chunk_cid = ids.CID_PREFIX + bytes.fromhex(digest_hex)
            raw = _read_chunk(chunk_cid)
            part = unpack(raw)
            if type(part) is not TensorBytes or part.dtype != dtype_name:
                raise RuntimeError(f'invalid chunk tensor metadata for {digest_hex}')
            if part.shape[0]:
                view = torch.frombuffer(bytearray(part.data), dtype=tdtype)
                result.reshape(-1)[offset:offset + part.shape[0]].copy_(view)
            offset += part.shape[0]
        if offset != math.prod(shape):
            raise RuntimeError(f'chunk length mismatch: {offset} != {math.prod(shape)}')
        return result

    t0 = time.monotonic()
    params = {name: _decode_ref(model_state[name]) for name in selected_names}
    fragments, sensitive_names = build_trunk_fragments(
        params,
        n_fragments=int(n_fragments),
        router_family=bool(router_family),
    )
    layouts: dict[int, FragmentLayout] = {}
    pubs: dict[int, torch.Tensor] = {}
    for p, views in enumerate(fragments):
        layout = FragmentLayout.from_views(p, views, params, sensitive_names=sensitive_names)
        sliced = {v.key: v.select(params[v.name]) for v in layout.views}
        pubs[p] = layout.flatten(sliced, dtype=_router_avg.wire_dtype_of(layout), device='cpu')
        layouts[p] = layout

    run_id = str(prep_info['binding']['run_id'])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    man_path = gm.write_manifest(
        out_dir,
        run_id=run_id,
        run_epoch=0,
        layouts=layouts,
        pubs=pubs,
        H=24,
        block_size=4096,
        value_bits=4,
        extra={
            'origin': {'kind': 'compact_export', 'export_cid': root_cid.hex()},
            'shape_id': prep_info['shape_id'],
            'router_family': bool(router_family),
            'gdn2_scalar_sync': str(gdn2_scalar_sync),
        },
    )
    manifest_doc = json.loads(man_path.read_text(encoding='utf-8'))
    genesis_sha = genesis_identity_sha256(manifest_doc)
    info = {
        'run_id': run_id,
        'shape_id': prep_info['shape_id'],
        'export_cid': root_cid.hex(),
        'genesis_dir': str(out_dir.resolve()),
        'manifest_path': str(man_path.resolve()),
        'origin': 'compact_export',
        'genesis_sha256': genesis_sha,
        'n_fragments': int(n_fragments),
        'n_tensors': len(params),
        'total_elements': sum(int(t.numel()) for t in params.values()),
        'router_family': bool(router_family),
        'gdn2_scalar_sync': str(gdn2_scalar_sync),
        'digests': manifest_doc['digests'],
        'elapsed_s': round(time.monotonic() - t0, 2),
    }
    info_out.parent.mkdir(parents=True, exist_ok=True)
    info_out.write_text(json.dumps(info, indent=2, sort_keys=True), encoding='utf-8')
    print(
        f'[gen-genesis] TRUNK_GENESIS_READY frags={n_fragments} tensors={len(params)} '
        f'elems={info["total_elements"]} sha256={genesis_sha[:16]} elapsed={info["elapsed_s"]}s',
        flush=True,
    )
    return info


def _cmd_gen_roster(args) -> int:
    work = Path(args.work_dir).resolve()
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    roster_out = Path(args.roster_out).resolve() if args.roster_out else (work / 'trunk_roster.json')
    auth_out = Path(args.auth_out).resolve() if args.auth_out else (work / 'trunk_auth.json')
    roster_doc, auth_doc = _generate_trunk_roster_and_auth(
        work=work,
        prep_info=prep_info,
        n_homes=int(args.n_homes),
        roster_out=roster_out,
        auth_out=auth_out,
        home_keys_dir=work / 'trunk_home_keys',
        max_tokens_per_step=int(args.max_tokens_per_step),
    )
    print(
        f'[gen-roster] TRUNK_ROSTER_READY members={len(roster_doc["members"])} '
        f'homes={len(auth_doc["home_pubkeys"])} roster={roster_out} auth={auth_out}',
        flush=True,
    )
    return 0


def _cmd_gen_genesis(args) -> int:
    work = Path(args.work_dir).resolve()
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    oa_prep_early = prep_info.get('open_admission')
    raw_export_arg = getattr(args, 'export_json', None)
    if raw_export_arg:
        export_meta_path = Path(raw_export_arg).resolve()
    else:
        raw_tpl_fin = str(getattr(args, 'class_template_classes', '') or '').strip()
        fin_tpl_classes = [c.strip() for c in raw_tpl_fin.split(',') if c.strip()] if raw_tpl_fin else None
        _fin_accum_rows2 = max(1, int(getattr(args, 'accum_rows', 1) or 1))
        _fin_mb_rows2 = max(1, int(getattr(args, 'microbatch_rows', 1) or 1))
        _, _spark_exp_acc2, _, _mac_exp_acc2 = _zero_learner_class_step_sizing(
            seq_len=int(prep_info['corpus']['seq_len']),
            accum_rows=_fin_accum_rows2,
            microbatch_rows=_fin_mb_rows2,
        )
        export_meta_path = _run_kit_export_genesis(
            work,
            prep_info,
            class_template_classes=fin_tpl_classes,
            accumulation=1,
            accumulation_by_class={
                'spark-gb10-128': _spark_exp_acc2,
                'm5max-128': _mac_exp_acc2,
            },
        )
    export_meta = json.loads(export_meta_path.read_text(encoding='utf-8'))
    _require_open_admission_class_templates(oa_prep_early, export_meta)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (work / 'trunk_genesis')
    info_out = Path(args.info_out).resolve() if args.info_out else (work / 'trunk_genesis_info.json')
    _generate_trunk_genesis_from_export(
        work=work,
        prep_info=prep_info,
        export_meta=export_meta,
        out_dir=out_dir,
        info_out=info_out,
        n_fragments=int(args.n_fragments),
        router_family=not bool(args.no_router_family),
        gdn2_scalar_sync=str(args.gdn2_scalar_sync),
    )
    return 0


def _ensure_checkpoint_wave_secret(work: Path) -> Path:
    """Create or reuse a 256-bit cryptographically random 0600 checkpoint wave secret."""
    wave_secret_file = Path(work) / 'checkpoint_wave.secret'
    if not wave_secret_file.is_file():
        try:
            fd = os.open(wave_secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                    fh.write(os.urandom(32).hex())
                    fh.flush()
                    os.fsync(fh.fileno())
            except BaseException:
                try:
                    os.unlink(wave_secret_file)
                except OSError:
                    pass
                raise
        except FileExistsError:
            pass
    os.chmod(wave_secret_file, 0o600)
    return wave_secret_file


def _load_validator_seeds(work: Path) -> dict[str, bytes]:
    """Load validator Ed25519 seeds from ``work/prep_info.json`` or ``work/keys/validators``."""
    out: dict[str, bytes] = {}
    prep_p = work / 'prep_info.json'
    if prep_p.is_file():
        prep = json.loads(prep_p.read_text(encoding='utf-8'))
        oa = prep.get('open_admission')
        if isinstance(oa, dict):
            for entry in oa.get('validators') or ():
                vid = str(entry.get('validator_id', '')).strip()
                sf = entry.get('seed_file')
                if vid and sf and Path(sf).is_file():
                    out[vid] = Path(sf).read_bytes()
    val_dir = work / 'keys' / 'validators'
    if not out and val_dir.is_dir():
        for sp in sorted(val_dir.glob('*.seed')):
            out[sp.stem] = sp.read_bytes()
    return out


def _home_status_base_url(h: dict[str, Any]) -> tuple[str, str, int] | None:
    """Resolve ``(base_url, host, port)`` for a trunk home (supports remote hosts)."""
    from urllib.parse import urlparse

    raw_url = str(h.get('status_url', '') or '').strip().rstrip('/')
    if raw_url:
        parsed = urlparse(raw_url)
        host = parsed.hostname or '127.0.0.1'
        port = int(parsed.port or (443 if parsed.scheme == 'https' else 80))
        return raw_url, host, port
    sport = h.get('status_port')
    if not sport:
        return None
    host = str(h.get('status_host', '') or h.get('status_bind', '') or '127.0.0.1').strip()
    if host in ('0.0.0.0', '::', ''):
        host = '127.0.0.1'
    port = int(sport)
    return f'http://{host}:{port}', host, port


def _not_this_home(st: Any, h: dict[str, Any]) -> str:
    """Why the answer ``st`` of a status port is NOT the status document of trunk home ``h`` (its schema, and
    its holder id when the home's row names one); '' when it is that home's."""
    if not isinstance(st, dict) or st.get('schema') != HOME_STATUS_SCHEMA:
        return "the answer on /status is not a trunk home's status document (another process holds the port)"
    want = h.get('holder_id')
    if want is not None and str(st.get('holder_id')) != str(want):
        return f'a trunk home answers there, but another one: holder_id={st.get("holder_id")}, not {want}'
    return ''


def _home_control_token(h: dict[str, Any]) -> str:
    """Resolve control token for a local or remote trunk home."""
    inline = str(h.get('control_token', '') or '').strip()
    if inline:
        return inline
    tok_file = str(h.get('control_token_file', '') or '').strip()
    if tok_file and Path(tok_file).is_file():
        return Path(tok_file).read_text(encoding='utf-8').strip()
    state_dir = h.get('state_dir')
    if state_dir:
        tp = Path(str(state_dir)) / 'control.token'
        if tp.is_file():
            return tp.read_text(encoding='utf-8').strip()
    return ''


def probe_trunk_homes_health(
    homes_cfg: list[dict[str, Any]],
    *,
    timeout_s: float = 2.0,
) -> dict[str, dict[str, Any]]:
    """Probe trunk home liveness over HTTP/TCP for local and remote hosts."""
    import concurrent.futures
    import socket as _sock
    import urllib.request

    def _probe(h: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        self_relay = str(h.get('self_relay', '')).strip()
        ep = _home_status_base_url(h)
        if not self_relay or ep is None:
            return None
        base_url, host, port = ep
        try:
            with _sock.create_connection((host, port), timeout=min(0.5, float(timeout_s))):
                pass
        except OSError as exc:
            return self_relay, {'alive': False, 'fragments': [], 'error': f'tcp:{exc}'}
        try:
            with urllib.request.urlopen(f'{base_url}/status', timeout=float(timeout_s)) as resp:
                st = json.loads(resp.read().decode('utf-8'))
            not_home = _not_this_home(st, h)
            if not_home:
                # another process answers on the home's port: that is not a living home
                return self_relay, {'alive': False, 'fragments': [], 'error': f'not_the_home:{not_home}'}
            frags_raw = st.get('fragments') or {}
            frags = sorted(int(f) for f in (frags_raw.keys() if isinstance(frags_raw, dict) else frags_raw))
            return self_relay, {'alive': True, 'fragments': frags, 'error': ''}
        except Exception as exc:
            return self_relay, {'alive': False, 'fragments': [], 'error': f'http:{type(exc).__name__}:{exc}'}

    out: dict[str, dict[str, Any]] = {}
    if not homes_cfg:
        return out
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(homes_cfg))) as pool:
        for res in pool.map(_probe, homes_cfg):
            if res is not None:
                out[res[0]] = res[1]
    return out


def _handoff_departing_homes(
    cfg: dict[str, Any],
    home_map: dict[int, str],
    *,
    timeout_s: float = 60.0,
    allow_failover_skip_dead: bool = False,
) -> dict[str, Any]:
    """Ask every departing home (local or remote, in parallel) to finish its
    boundary round and replicate a departure checkpoint BEFORE the signed
    home_map flips in etcd.

    When ``allow_failover_skip_dead=False`` (planned move), any unreachable home
    that is expected to depart or any hand-off error / remaining pending
    fragment is recorded under ``results`` so ``publish_signed_home_map``
    refuses to flip the map.
    """
    import concurrent.futures
    import socket as _sock
    import urllib.request

    results: dict[str, Any] = {}
    if timeout_s <= 0.0:
        return results

    def _one(h: dict[str, Any]) -> tuple[str, Any] | None:
        self_relay = str(h.get('self_relay', '')).strip()
        ep = _home_status_base_url(h)
        if not self_relay or ep is None:
            return None
        base_url, host, port = ep
        try:
            with _sock.create_connection((host, port), timeout=1.0):
                pass
        except OSError as exc:
            if allow_failover_skip_dead:
                return None
            # Check if this unreachable home is supposed to lose fragments in cfg
            cfg_frags = [int(f) for f in (h.get('fragments') or [])]
            departing_cfg = [p for p in cfg_frags if p in home_map and str(home_map[p]) != self_relay]
            if departing_cfg:
                return self_relay, {'error': f'unreachable:{exc}', 'requested': departing_cfg, 'pending': departing_cfg}
            return None
        try:
            with urllib.request.urlopen(f'{base_url}/status', timeout=max(10.0, float(timeout_s))) as resp:
                st = json.loads(resp.read().decode('utf-8'))
        except Exception as exc:
            if allow_failover_skip_dead:
                return None
            return self_relay, {'error': f'status_failed:{type(exc).__name__}:{exc}', 'pending': []}
        not_home = _not_this_home(st, h)
        if not_home:
            # The control token is the home's secret: it is posted only to a peer whose /status is that home's
            # own status document. Whatever else holds the port (another process took it) gets nothing.
            cfg_frags = [int(f) for f in (h.get('fragments') or [])]
            wanted = [p for p in cfg_frags if p in home_map and str(home_map[p]) != self_relay]
            if allow_failover_skip_dead:
                return None
            # (as a status that could not be read: an error, so that a planned move does not flip the map)
            return self_relay, {'error': f'not_the_home:{base_url}: {not_home}', 'requested': wanted, 'pending': wanted}
        frags_raw = st.get('fragments') or {}
        cur_frags = sorted(int(f) for f in (frags_raw.keys() if isinstance(frags_raw, dict) else frags_raw))
        departing = [p for p in cur_frags if p in home_map and str(home_map[p]) != self_relay]
        if not departing:
            return None
        token = _home_control_token(h)
        if not token:
            return self_relay, {'error': 'missing_control_token', 'requested': departing, 'pending': departing}
        payload = json.dumps({'fragments': departing, 'timeout_s': float(timeout_s)}).encode('utf-8')
        req = urllib.request.Request(
            f'{base_url}/handoff',
            data=payload,
            method='POST',
            headers={
                'Content-Type': 'application/json',
                'X-Mesh-Control-Token': token,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s) + 10.0) as resp:
                return self_relay, json.loads(resp.read().decode('utf-8'))
        except Exception as exc:
            return self_relay, {'error': f'{type(exc).__name__}: {exc}', 'requested': departing, 'pending': departing}

    homes_list = list(cfg.get('homes') or [])
    if not homes_list:
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(homes_list))) as pool:
        for res in pool.map(_one, homes_list):
            if res is not None:
                results[res[0]] = res[1]
    return results


def _resolve_validator_urls(work: Path, cfg: dict[str, Any], explicit: Sequence[str] | None = None) -> list[str]:
    if explicit:
        urls = [str(u).strip().rstrip('/') for u in explicit if str(u).strip()]
        if urls:
            return urls
    for env_key in ('MESH_VALIDATOR_SIGNER_URLS', 'MESH_TRUNK_VALIDATOR_URLS'):
        env_raw = str(os.environ.get(env_key, '') or '').strip()
        if env_raw:
            urls = [u.strip().rstrip('/') for u in env_raw.split(',') if u.strip()]
            if urls:
                return urls
    svc_p = work / 'admission_service.json'
    if svc_p.is_file():
        try:
            doc = json.loads(svc_p.read_text(encoding='utf-8'))
            urls = [str(u).strip().rstrip('/') for u in (doc.get('validator_urls') or []) if str(u).strip()]
            if urls:
                return urls
        except Exception:
            pass
    cfg_urls = cfg.get('validator_urls') or []
    if cfg_urls:
        return [str(u).strip().rstrip('/') for u in cfg_urls if str(u).strip()]
    prep_p = work / 'prep_info.json'
    if prep_p.is_file():
        try:
            prep = json.loads(prep_p.read_text(encoding='utf-8'))
            p_urls = prep.get('validator_signer_urls') or (prep.get('open_admission') or {}).get('validator_urls') or []
            if p_urls:
                return [str(u).strip().rstrip('/') for u in p_urls if str(u).strip()]
        except Exception:
            pass
    return []


def _resolve_signer_caller_seed(
    work: Path,
    caller_seed: bytes | None = None,
    caller_seed_file: Path | str | None = None,
) -> bytes | None:
    if caller_seed is not None:
        return bytes(caller_seed)
    candidates: list[Path] = []
    if caller_seed_file:
        candidates.append(Path(caller_seed_file).resolve())
    env_p = os.environ.get('MESH_SIGNER_CALLER_SEED_FILE', '').strip()
    if env_p:
        candidates.append(Path(env_p).resolve())
    candidates.append(work / 'keys' / 'revocation-operator.seed')
    candidates.append(work / 'keys' / 'admission-coordinator.seed')
    for cand in candidates:
        if cand.is_file():
            return cand.read_bytes()
    return None


def publish_signed_home_map(
    work: Path,
    *,
    home_map: dict[int, str] | None = None,
    active_homes: list[str] | None = None,
    epoch: int | None = None,
    store: Any = None,
    handoff_timeout_s: float | None = None,
    allow_failover_skip_dead: bool = False,
    validator_urls: Sequence[str] | None = None,
    caller_seed: bytes | None = None,
    caller_seed_file: Path | str | None = None,
    rpc_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Build and publish a validator-quorum-signed dynamic home map to etcd (Item 7 / trunk4).

    - Refuses to flip the map when a planned hand-off returns an error or leaves
      fragments pending (open round still active on departing home).
    - Uses distributed validator HTTP signers (``validator_urls``) so the home
      supervisor holds ZERO validator private keys; prefers mutually authenticated
      ``/sign-home-map`` whenever a sealed operator/coordinator seed is available.
    """
    from mesh.control.client import EtcdControlStore, Put
    from mesh.control import validator_admission_service as _VAS
    from mesh.runtime.trunk_home_map import (
        build_signed_home_map,
        collect_quorum_signed_home_map,
        compute_failover_home_map,
        compute_home_map,
        verify_signed_home_map,
    )

    ro_p = work / 'run' / 'run-object.cbor'
    ro, _sealed = _load_verified_sealed_trunk_env(ro_p)
    if ro is None:
        raise RuntimeError(f'missing verified run-object.cbor under {work}')
    cfg_p = work / 'trunk_home_config.json'
    cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.is_file() else {}
    n_frags = int(cfg.get('n_fragments', (ro.get('legacy_trunk_home') or {}).get('n_fragments', 24)))

    if store is None:
        ei_p = work / 'etcd_info.json'
        if not ei_p.is_file():
            raise RuntimeError(f'missing etcd_info.json under {work}')
        ei = json.loads(ei_p.read_text(encoding='utf-8'))
        cid_hex = str(ei.get('cluster_id_hex', '')).strip()
        eps = [(e if '://' in e else f'http://{e}') for e in ei['endpoints']]
        store = EtcdControlStore(eps, timeout=5.0, expected_cluster_id=int(cid_hex, 16) if cid_hex else None)

    key = f"/{ro['run_id']}/trunk/home_map"
    cur_doc = None
    cur_epoch = 0
    row, _ = store.get(key)
    if row is not None:
        try:
            cur_doc = verify_signed_home_map(bytes(row.value), run_object=ro, min_epoch=1, n_fragments=n_frags)
            cur_epoch = int(cur_doc['epoch'])
        except Exception:
            cur_doc = None
            cur_epoch = 0
    if epoch is None:
        epoch = cur_epoch + 1

    if home_map is None:
        if not active_homes:
            raise ValueError('publish_signed_home_map requires home_map or non-empty active_homes')
        if allow_failover_skip_dead:
            cur_map: dict[int, str] = {}
            if cur_doc is not None and isinstance(cur_doc.get('home_map'), dict):
                cur_map = {int(k): str(v) for k, v in cur_doc['home_map'].items()}
            elif cfg.get('home_map'):
                for item in str(cfg['home_map']).split(','):
                    if '=' in item:
                        k_s, v_s = item.split('=', 1)
                        cur_map[int(k_s.strip())] = v_s.strip()
            if cur_map:
                home_map = compute_failover_home_map(cur_map, active_homes, n_fragments=n_frags)
            else:
                home_map = compute_home_map(active_homes, n_fragments=n_frags)
        else:
            home_map = compute_home_map(active_homes, n_fragments=n_frags)
    else:
        home_map = {int(k): str(v) for k, v in home_map.items()}

    if handoff_timeout_s is None:
        _sealed_ht = (ro.get('legacy_trunk_home') or {}).get('handoff_timeout_s')
        handoff_timeout_s = float(_sealed_ht) if _sealed_ht is not None else 60.0
    handoff = _handoff_departing_homes(
        cfg,
        home_map,
        timeout_s=float(handoff_timeout_s),
        allow_failover_skip_dead=bool(allow_failover_skip_dead),
    )
    # Fail closed: NEVER flip the signed home map when a live departing home
    # returned a hand-off error or still holds pending fragments with open rounds.
    incomplete: dict[str, Any] = {}
    for ep_k, hres in handoff.items():
        if not isinstance(hres, dict):
            incomplete[ep_k] = hres
            continue
        if hres.get('error') or (hres.get('pending') or []):
            incomplete[ep_k] = hres
    if incomplete:
        raise RuntimeError(f'handoff incomplete; refusing to flip home map: {incomplete}')

    v_urls = _resolve_validator_urls(work, cfg, explicit=validator_urls)
    if v_urls:
        auth_seed = _resolve_signer_caller_seed(work, caller_seed=caller_seed, caller_seed_file=caller_seed_file)
        if auth_seed is not None:
            norm_map = {str(int(k)): str(v).strip() for k, v in sorted(((int(k), v) for k, v in home_map.items()))}
            payload: dict[str, Any] = {
                'v': 1,
                'run_id': str(ro['run_id']),
                'run_genesis_id': str(ro['run_genesis_id']),
                'lineage_id': str(ro['lineage_id']),
                'epoch': int(epoch),
                'home_map': norm_map,
                'issued_at_ms': int(time.time_ns() // 1_000_000),
            }
            if active_homes is not None:
                payload['active_homes'] = [str(h).strip() for h in active_homes if str(h).strip()]
            _hm_tls = None
            if any(str(u).lower().startswith('https://') for u in v_urls):
                _hm_adm = _admission_tls_from_work(work)
                _hm_cli = _hm_adm.get('coordinator_client') if isinstance(_hm_adm.get('coordinator_client'), dict) else {}
                if not _hm_adm.get('ca'):
                    raise RuntimeError('REFUSED_TLS_CONFIG: https validator signer URLs need the admission leaves of the kit (cluster_info.json tls_pki.admission)')
                _hm_tls = _VAS._SignerTLS.build(
                    ca_path=str(_hm_adm['ca']), cert_path=_hm_cli.get('cert_path'), key_path=_hm_cli.get('key_path'),
                    run_object=ro,
                )
            raw = _VAS.collect_quorum_home_map_signature(
                run_object=ro,
                home_map_payload=payload,
                validator_urls=v_urls,
                caller_seed=auth_seed,
                rpc_timeout_s=float(rpc_timeout_s),
                signer_tls=_hm_tls,
            )
            verified = verify_signed_home_map(raw, run_object=ro, min_epoch=int(epoch), n_fragments=n_frags)
        else:
            raw, verified = collect_quorum_signed_home_map(
                run_object=ro,
                epoch=int(epoch),
                home_map=home_map,
                validator_urls=v_urls,
                active_homes=active_homes,
            )
    else:
        from mesh.control import open_admission as _OA_hm
        if _OA_hm.is_enabled(ro):
            # With open admission sealed, validators are known by public key only and each key
            # lives in its own signer process: the publisher never reads validator seeds.
            raise RuntimeError(
                'REFUSED_MULTI_SEED_HOME_MAP: open admission is sealed; the home map is signed by the validator '
                'signer processes. Configure their URLs (--validator-url or the work directory) instead of '
                'placing validator seeds on the publisher host'
            )
        val_seeds = _load_validator_seeds(work)
        if not val_seeds:
            raise RuntimeError(
                f'no validator_urls configured and no validator seeds found under {work}/keys/validators for signed home map'
            )
        raw = build_signed_home_map(
            run_object=ro,
            epoch=int(epoch),
            home_map=home_map,
            validator_seeds=val_seeds,
            active_homes=active_homes,
        )
        verified = verify_signed_home_map(raw, run_object=ro, min_epoch=int(epoch), n_fragments=n_frags)
    if hasattr(store, 'put'):
        store.put(key, raw)
    else:
        res = store.txn([], [Put(key, raw)])
        if not getattr(res, 'succeeded', True):
            raise RuntimeError(f'etcd txn failed writing {key}')
    return {
        'key': key,
        'epoch': int(epoch),
        'home_map': home_map,
        'handoff': handoff,
        'signers': list(verified.get('signers') or ()),
    }


def reconcile_remote_trunk_homes_failover(
    work: Path,
    cfg: dict[str, Any],
    *,
    store: Any = None,
    validator_urls: list[str] | None = None,
    probe_timeout_s: float = 2.0,
    fail_threshold: int = 3,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One liveness-reconcile pass over ALL configured homes (local or remote).

    Detects dead remote hosts via HTTP/TCP probes (without requiring local child
    processes) and publishes a validator-quorum-signed failover map excluding
    homes that have failed ``fail_threshold`` consecutive probes.
    """
    homes_cfg = list(cfg.get('homes') or [])
    if state is None:
        state = {}
    miss_counts: dict[str, int] = state.setdefault('miss_counts', {})
    last_active: list[str] | None = state.get('last_active')

    health = probe_trunk_homes_health(homes_cfg, timeout_s=probe_timeout_s)
    ordered_eps = [str(h.get('self_relay', '')).strip() for h in homes_cfg if str(h.get('self_relay', '')).strip()]
    surviving: list[str] = []
    dead: list[str] = []
    for ep in ordered_eps:
        info = health.get(ep) or {'alive': False}
        if info.get('alive'):
            miss_counts[ep] = 0
            surviving.append(ep)
        else:
            miss_counts[ep] = int(miss_counts.get(ep, 0)) + 1
            if miss_counts[ep] >= max(1, int(fail_threshold)):
                dead.append(ep)
            else:
                surviving.append(ep)

    published = None
    if surviving and last_active is not None and surviving != last_active:
        published = publish_signed_home_map(
            work,
            active_homes=surviving,
            store=store,
            allow_failover_skip_dead=bool(dead),
            handoff_timeout_s=0.0 if dead else 60.0,
            validator_urls=validator_urls,
        )
        state['last_active'] = list(surviving)
    elif surviving and last_active is None:
        if dead:
            published = publish_signed_home_map(
                work,
                active_homes=surviving,
                store=store,
                allow_failover_skip_dead=True,
                handoff_timeout_s=0.0,
                validator_urls=validator_urls,
            )
        state['last_active'] = list(surviving)
    return {'health': health, 'surviving': surviving, 'dead': dead, 'published': published}


def _cmd_trunk_failover_monitor(args) -> int:
    work = Path(args.work_dir).resolve()
    cfg = json.loads((work / 'trunk_home_config.json').read_text(encoding='utf-8'))
    v_urls = [u.strip() for u in str(args.validator_urls or '').split(',') if u.strip()] or None
    state: dict[str, Any] = {}
    stop = {'flag': False}

    def _on_sig(_s, _f):
        stop['flag'] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    end_at = None if float(args.duration_s) <= 0 else time.monotonic() + float(args.duration_s)
    while not stop['flag']:
        if end_at is not None and time.monotonic() >= end_at:
            break
        res = reconcile_remote_trunk_homes_failover(
            work,
            cfg,
            validator_urls=v_urls,
            probe_timeout_s=float(args.probe_timeout_s),
            fail_threshold=int(args.fail_threshold),
            state=state,
        )
        if res['published'] is not None:
            print(
                f"[trunk-failover-monitor] published epoch={res['published']['epoch']} "
                f"surviving={res['surviving']} dead={res['dead']} signers={res['published'].get('signers')}",
                flush=True,
            )
        time.sleep(max(0.2, float(args.poll_s)))
    return 0


def _cmd_trunk_rebalance(args) -> int:
    work = Path(args.work_dir).resolve()
    hmap = None
    active = None
    if args.home_map:
        hmap = {}
        for item in str(args.home_map).split(','):
            item = item.strip()
            if not item:
                continue
            k, v = item.split('=', 1)
            hmap[int(k.strip())] = v.strip()
    elif args.active_homes:
        active = [x.strip() for x in str(args.active_homes).split(',') if x.strip()]
    else:
        raise SystemExit('trunk-rebalance requires --active-homes or --home-map')
    v_urls = [u.strip() for u in str(args.validator_urls or '').split(',') if u.strip()] or None
    res = publish_signed_home_map(
        work,
        home_map=hmap,
        active_homes=active,
        epoch=args.epoch,
        handoff_timeout_s=float(args.handoff_timeout_s),
        allow_failover_skip_dead=bool(args.allow_failover_skip_dead),
        validator_urls=v_urls,
    )
    print(json.dumps(res, sort_keys=True), flush=True)
    return 0


def _home_capture_args(args, home_index: int) -> list:
    """Offer-capture flags for one trunk home (default: none). Each home records under its own subdirectory."""
    root = getattr(args, 'capture_offers_dir', None)
    if not root:
        return []
    return [
        '--capture-offers-dir', str(Path(root).resolve() / f'home-{int(home_index)}'),
        '--capture-offers-max-mb', str(int(getattr(args, 'capture_offers_max_mb', 2048))),
    ]


def _cmd_trunk_home(args) -> int:
    """Launch one or all sharded legacy trunk homes (`ops/a1/run_syncer_home.py --resume auto`)."""
    from mesh.runtime.trunk_syncer import successor

    work = Path(args.work_dir).resolve()
    cfg = json.loads((work / 'trunk_home_config.json').read_text(encoding='utf-8'))
    homes = list(cfg['homes'])
    if str(args.home_index).lower() != 'all':
        idx = int(args.home_index)
        homes = [h for h in homes if int(h['home_index']) == idx]
        if not homes:
            raise SystemExit(f'unknown home_index {idx}; valid: {[h["home_index"] for h in cfg["homes"]]}')

    ro_p = work / 'run' / 'run-object.cbor'
    ctrl_pub_p = work / 'keys' / 'control-service.pub'
    _pinned_ctrl_pub_hex: str | None = None
    if ctrl_pub_p.is_file():
        _raw_cp = ctrl_pub_p.read_bytes()
        if len(_raw_cp) == 32:
            _pinned_ctrl_pub_hex = _raw_cp.hex()
    _root_pub_arg = str(getattr(args, 'root_pub', '') or '').strip()
    _root_pin_arg = str(getattr(args, 'trust_root_sha256', '') or '').strip()
    _root_pub_p: Path | None = Path(_root_pub_arg).resolve() if _root_pub_arg else None
    _pinned_root_pub_bytes = _PP.resolve_pinned_root_pubkey(
        ro_p.parent,
        root_pub_path=_root_pub_p,
        trust_root_sha256=(_root_pin_arg or None),
        work_dir=work,
        env=os.environ,
    )
    _pinned_root_pub_hex: str | None = _pinned_root_pub_bytes.hex() if _pinned_root_pub_bytes is not None else None
    _pinned_root_sha256: str = (
        _root_pin_arg.lower()
        or str(os.environ.get('MESH_TRUST_ROOT_SHA256', '') or '').strip().lower()
    )
    _verified_ro, _sealed_env = _load_verified_sealed_trunk_env(ro_p)
    _verified_lth = (_verified_ro.get('legacy_trunk_home') or {}) if isinstance(_verified_ro, dict) else {}
    profile = str(
        _verified_lth.get('successor_profile') or 'eight-bee-successor-v4'
        if isinstance(_verified_ro, dict)
        else cfg['successor_profile']
    )
    home_pins = successor.pins('home', profile=profile)
    repo_root = Path(__file__).resolve().parents[3]
    home_script = repo_root / 'ops' / 'a1' / 'run_syncer_home.py'

    table = ProcessTable(track_descendants=True)
    stop_flag = {'stop': False}

    def _on_sig(_s, _f):
        stop_flag['stop'] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        procs = []
        home_spawn = {}
        home_restart = {}
        home_status = {}    # per home: its status port now, the bind address, whether finalize allocated the port
        home_last = {}      # per home: the process started last

        def _home_accept(_idx):
            # READY comes from THIS home's answer on its status port, never from whatever listens there
            return lambda p: _home_status_is_child('127.0.0.1', home_status[_idx]['port'], p,
                                                   home_status[_idx]['holder_id'])

        def _status_port_before_restart(_idx):
            """A home whose last process ended because its status port was not free (its exit code 4)
            while another process holds the port now. A port that finalize allocated (a free port of that
            moment, a number nobody chose and nothing sealed holds) is replaced by a free one, written to
            ``trunk_home_config.json`` for the port's readers. A port the operator fixed stays: the line
            names it, and the home is started again with it (it comes back when the port is free)."""
            hs, exited = home_status[_idx], home_last.get(_idx)
            if exited is None or exited.returncode != 4 or _status_port_bindable(hs['bind'], hs['port']):
                return
            old = int(hs['port'])
            probe_host = '127.0.0.1' if hs['bind'] in ('0.0.0.0', '::', '') else hs['bind']
            kind, doc, _why = _home_status_answer(probe_host, old)
            if kind == 'silent':        # asked once more: a busy home answers late
                time.sleep(1.0)
                kind, doc, _why = _home_status_answer(probe_host, old)
            if kind == 'home':
                # Another TRUNK HOME holds the port (a home of an earlier launcher that still runs, or a
                # home of another run): never moved, a second home of this holder must not start beside it.
                print(
                    f'[trunk-home] home-{_idx} STATUS_PORT_TAKEN {hs["bind"]}:{old} is held by another trunk '
                    f'home (pid={doc.get("pid")} holder_id={doc.get("holder_id")} run_id={doc.get("run_id")}): '
                    f'not moved. If that is this home left running by an earlier launcher, stop it (or this '
                    f'launcher); the home is started again with the same port at every restart', flush=True)
                return
            if not hs['allocated']:
                print(
                    f'[trunk-home] home-{_idx} STATUS_PORT_TAKEN {hs["bind"]}:{old} is held by another process '
                    f'and the home cannot start without it. This port was fixed by the operator (finalize '
                    f'--home-status-port-base or --trunk-home-specs-json, or the run was finalized before '
                    f'allocated ports were marked): it is not moved. Free the port; the home is started '
                    f'again with it at every restart', flush=True)
                return
            new = int(_allocate(hs['bind'], 1)[0])
            r_argv, r_env, r_log = home_spawn[_idx]
            r_argv, r_env = list(r_argv), dict(r_env)
            r_argv[r_argv.index('--status-port') + 1] = str(new)
            r_env['MESH_TRUNK_STATUS_PORT'] = str(new)
            _record_home_status_port(work, _idx, old, new)
            home_spawn[_idx] = (r_argv, r_env, r_log)
            hs['port'] = new
            for _h in homes:
                if int(_h['home_index']) == _idx:
                    _h['status_port'] = new
            print(
                f'[trunk-home] home-{_idx} STATUS_PORT_TAKEN {hs["bind"]}:{old} is held by another process; '
                f'the port was a free port allocated at finalize: moved to {hs["bind"]}:{new} '
                f'(written to {work / "trunk_home_config.json"})', flush=True)

        from mesh.control import scale_profile as _SP
        base_env = _SP.scrub_inherited(os.environ)
        base_env['PYTHONDONTWRITEBYTECODE'] = '1'
        _ci_p = work / 'cluster_info.json'
        _ci_doc = json.loads(_ci_p.read_text(encoding='utf-8')) if _ci_p.is_file() else {}
        _th_tls_pki = _ci_doc.get('tls_pki') if isinstance(_ci_doc, dict) and isinstance(_ci_doc.get('tls_pki'), dict) else None
        _th_ro_ts = _verified_ro.get('transport_security') if isinstance(_verified_ro, dict) else None
        _th_tls_sealed = bool(isinstance(_th_ro_ts, dict) and _th_ro_ts.get('tls_required'))
        for h in homes:
            idx = int(h['home_index'])
            henv = dict(base_env)
            for k, v in home_pins.items():
                henv[str(k)] = str(v)
            if _th_tls_pki is not None and (_th_tls_sealed or _ci_doc.get('tls_enabled')):
                _hcert = (
                    (_th_tls_pki.get('trunk_homes') or {}).get(str(idx))
                    or (_th_tls_pki.get('relays') or {}).get(str(idx))
                    or _th_tls_pki.get('control_client')
                )
                if isinstance(_hcert, dict):
                    if not _th_tls_sealed:
                        henv.setdefault('MESH_GRPC_TLS', '1')
                    henv.setdefault('MESH_GRPC_TLS_CA', str(_th_tls_pki['ca_cert_path']))
                    henv.setdefault('MESH_GRPC_TLS_CERT', str(_hcert['cert_path']))
                    henv.setdefault('MESH_GRPC_TLS_KEY', str(_hcert['key_path']))
                    henv.setdefault('MESH_GRPC_TLS_RUN_GENESIS_ID', str(_th_tls_pki['run_genesis_id_hex']))
                    henv.setdefault('MESH_ETCD_TLS_CA', str(_th_tls_pki['ca_cert_path']))
                    henv.setdefault('MESH_ETCD_TLS_CERT', str(_hcert['cert_path']))
                    henv.setdefault('MESH_ETCD_TLS_KEY', str(_hcert['key_path']))
            henv['MESH_TRUNK_RUN_ID'] = str(cfg['run_id'])
            henv['MESH_TRUNK_RUN_EPOCH'] = str(cfg['run_epoch'])
            henv['MESH_TRUNK_RELAYS'] = str(cfg['relays_env'])
            henv['MESH_TRUNK_HOME_MAP'] = str(cfg['home_map'])
            henv['MESH_TRUNK_SELF_RELAY'] = str(h['self_relay'])
            henv['MESH_TRUNK_DIAL'] = str(h.get('dial') or h['self_relay'])
            henv['MESH_TRUNK_GENESIS_DIR'] = str(cfg['genesis_dir'])
            henv['MESH_TRUNK_GENESIS_ORIGIN'] = str(cfg['genesis_origin'])
            henv['MESH_TRUNK_GENESIS_SHA256'] = str(cfg['genesis_sha256'])
            henv['MESH_TRUNK_SYNCER_ROSTER'] = str(cfg['roster_file'])
            henv['MESH_TRUNK_SYNCER_HOLDER_ID'] = str(h['holder_id'])
            home_work_override = getattr(args, 'home_work_dir', None)
            state_dir = (
                str(Path(home_work_override).resolve() / 'trunk_home_state' / f'home-{idx}')
                if home_work_override
                else str(h['state_dir'])
            )
            henv['MESH_TRUNK_SYNCER_STATE_DIR'] = state_dir
            henv['MESH_TRUNK_HOME_KEY_FILE'] = str(h['key_file'])
            status_bind = str(h.get('status_bind') or os.environ.get('MESH_TRUNK_STATUS_BIND', '') or '127.0.0.1').strip()
            henv['MESH_TRUNK_STATUS_PORT'] = str(h['status_port'])
            henv['MESH_TRUNK_STATUS_BIND'] = status_bind
            if _pinned_ctrl_pub_hex:
                henv['MESH_CONTROL_SERVICE_PUBKEY_HEX'] = _pinned_ctrl_pub_hex
            if ctrl_pub_p.is_file():
                henv['MESH_TRUNK_CONTROL_PUBKEY_PATH'] = str(ctrl_pub_p)
            if _pinned_root_pub_hex:
                henv['MESH_ROOT_PUBKEY_HEX'] = _pinned_root_pub_hex
            if _root_pub_p is not None and _root_pub_p.is_file():
                henv['MESH_ROOT_PUBKEY_PATH'] = str(_root_pub_p)
            if _pinned_root_sha256:
                henv['MESH_TRUST_ROOT_SHA256'] = _pinned_root_sha256
            if isinstance(_verified_ro, dict):
                # Derive every behaviour variable strictly from the verified signed RunObject
                # (never from the unsigned local trunk_home_config.json).
                from mesh.control import learner_tier as _LT, open_admission as _OA

                _sealed_lth = _verified_lth
                _oa_on = _OA.is_enabled(_verified_ro)
                _oa_zero = _OA.allow_zero_learners(_verified_ro)
                _lt_on = _LT.is_enabled(_verified_ro)
                _hpv, _hpv_taken = _home_policy_values(
                    _sealed_lth, cfg,
                    allow_legacy_unmarked=bool(getattr(args, 'allow_legacy_unmarked_run_object', False)),
                )
                if _hpv_taken and h is homes[0]:
                    print(
                        f'LEGACY_UNMARKED_RUN_OBJECT_HOME_CONFIG: launch_common:trunk-home: the run object does not seal '
                        f'{_hpv_taken}; taken from trunk_home_config.json as the launcher that started this run did: '
                        + json.dumps({k: _hpv[k] for k in _hpv_taken}, sort_keys=True),
                        file=sys.stderr, flush=True,
                    )
                henv['MESH_TRUNK_FRAGMENTS'] = str(_hpv['n_fragments'])
                henv['MESH_TRUNK_ROUTER_FAMILY'] = '1' if _hpv['router_family'] else '0'
                henv['MESH_GDN2_SCALAR_SYNC'] = _hpv['gdn2_scalar_sync']
                henv['MESH_TRUNK_SMALL_FLEET_COHORT'] = '1' if _hpv['small_fleet_cohort'] else '0'
                henv['MESH_TRUNK_P1_PARTIAL'] = '1' if (_hpv['p1_partial'] or _oa_on) else '0'
            else:
                _sealed_lth = {}
                _hpv = {'max_tokens_per_step': 0}
                _oa_on = bool(cfg.get('open_admission_enabled', False))
                _oa_zero = bool(cfg.get('allow_zero_learners', False))
                _lt_on = bool(cfg.get('learner_tier_enabled', False))
                henv['MESH_TRUNK_FRAGMENTS'] = str(cfg['n_fragments'])
                henv['MESH_TRUNK_ROUTER_FAMILY'] = '1' if cfg.get('router_family', True) else '0'
                henv['MESH_GDN2_SCALAR_SYNC'] = str(cfg.get('gdn2_scalar_sync', 'trunk_avg'))
                henv['MESH_TRUNK_SMALL_FLEET_COHORT'] = '1' if cfg.get('small_fleet_cohort', True) else '0'
                henv['MESH_TRUNK_P1_PARTIAL'] = '1' if (cfg.get('p1_partial', False) or _oa_on) else '0'
            for _sk, _sv in _sealed_env.items():
                henv[_sk] = _sv
            if ro_p.is_file():
                henv['MESH_TRUNK_RUN_OBJECT'] = str(ro_p)
                henv['MESH_TRUNK_RUN_OBJECT_PATH'] = str(ro_p)
            _sealed_dyn_roster = bool(_sealed_lth.get('dynamic_roster', False))
            _sealed_dyn_homes = bool(_sealed_lth.get('dynamic_homes', False))
            if _lt_on:
                henv.setdefault('MESH_TRUNK_LEARNERS_NON_QUORUM', '1')
            if _oa_on or _lt_on or _sealed_dyn_roster or _sealed_dyn_homes:
                if (_oa_on or _lt_on) and not _sealed_dyn_roster:
                    henv['MESH_TRUNK_AUTO_LEARNERS'] = '1'
                etcd_info_p = work / 'etcd_info.json'
                if etcd_info_p.is_file() and ro_p.is_file():
                    if _oa_on and not _sealed_dyn_roster:
                        henv['MESH_TRUNK_AUTO_LEARNERS'] = '1'
                        if _oa_zero:
                            _lth_mtps = max(
                                int(_sealed_lth.get('max_tokens_per_step', 0) or 0),
                                int(_hpv.get('max_tokens_per_step', 0) or 0),   # the local config's, under the legacy switch only
                                16384,
                            )
                            henv['MESH_TRUNK_QUORUM_OWNERS'] = '0'
                            henv['MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS'] = '1'
                            henv['MESH_TRUNK_AUTO_LEARNER_MAX_TOKENS'] = str(max(4096, _lth_mtps))
                    _ei = json.loads(etcd_info_p.read_text(encoding='utf-8'))
                    henv['MESH_OPEN_ADMISSION_ETCD_ENDPOINTS'] = ','.join(_ei['endpoints'])
                    henv['MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID'] = str(_ei.get('cluster_id_hex', ''))
                    henv['MESH_OPEN_ADMISSION_RUN_OBJECT'] = str(ro_p)
            henv['MESH_TRUNK_SYNCER_THREADS'] = str(args.threads)
            wave_secret_file = _ensure_checkpoint_wave_secret(work)
            henv.setdefault('MESH_FLEET_GENERATION', f"gen-{str(cfg['run_id'])[:12]}")
            henv['MESH_CHECKPOINT_RELAY_ID'] = f'r{idx}'
            henv['MESH_CHECKPOINT_WAVE_SECRET_FILE'] = str(wave_secret_file)

            argv = [
                sys.executable, '-u', str(home_script),
                '--resume', str(args.resume),
                '--status-port', str(h['status_port']),
                '--status-bind', status_bind,
            ] + _home_capture_args(args, idx)
            _ref_spool_root = str(getattr(args, 'reference_spool', '') or '').strip()
            if _ref_spool_root:
                _home_spool = Path(_ref_spool_root).resolve() / f'home-{idx}'
                _home_spool.mkdir(parents=True, exist_ok=True)
                argv += ['--reference-spool', str(_home_spool)]
            if bool(getattr(args, 'production', False)):
                argv.append('--production')
            if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
                argv.append('--allow-legacy-unmarked-run-object')
            log_dir = Path(home_work_override).resolve() if home_work_override else work
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f'trunk-home-{idx}.log'
            log_fh = log_path.open('ab')
            proc = subprocess.Popen(
                argv,
                env=henv,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            table.add(proc, argv, f'trunk-home-{idx}')
            procs.append((idx, proc, int(h['status_port']), log_fh, h['fragments']))
            home_spawn[idx] = (argv, henv, log_path)
            home_last[idx] = proc
            home_status[idx] = dict(port=int(h['status_port']), bind=status_bind, holder_id=h['holder_id'],
                                    allocated=bool(h.get('status_port_allocated', False)))

        status_started = time.monotonic()
        status_timeout_s = float(getattr(args, 'status_port_timeout_s', 180.0))
        status_extend_s = float(getattr(args, 'status_port_progress_extend_s', 0.0))
        status_max_s = float(getattr(args, 'status_port_max_s', 0.0))
        deadline = status_started + 180.0
        for pos, (idx, proc, sport, home_log_fh, frags) in enumerate(list(procs)):
            def _wait_one(p, restarted_at, _idx=idx, _fh=home_log_fh):
                _sport = home_status[_idx]['port']
                if status_timeout_s == 180.0 and status_extend_s <= 0.0:
                    _wait_tcp('127.0.0.1', _sport, deadline if restarted_at is None else restarted_at + 180.0,
                              p, f'trunk-home-{_idx} status', accept=_home_accept(_idx))
                else:
                    _wait_home_status(
                        '127.0.0.1', _sport, p, f'trunk-home-{_idx} status', log_path=Path(_fh.name),
                        started=status_started if restarted_at is None else restarted_at,
                        timeout_s=status_timeout_s, extend_s=status_extend_s, max_s=status_max_s,
                        accept=_home_accept(_idx),
                    )

            def _respawn_starting(_idx=idx):
                _status_port_before_restart(_idx)
                r_argv, r_env, r_log = home_spawn[_idx]
                with r_log.open('ab') as r_fh:
                    r_proc = subprocess.Popen(r_argv, env=r_env, stdout=r_fh, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                table.add(r_proc, r_argv, f'trunk-home-{_idx}')
                home_last[_idx] = r_proc
                return r_proc

            proc = _wait_home_started(
                _wait_one, home_restart, idx, proc, _respawn_starting,
                others=lambda _idx=idx: [o for o, op, _, _, _ in procs if o != _idx and op.poll() is None],
                supervise=bool(getattr(args, 'supervise', False)), stop=lambda: stop_flag['stop'])
            sport = home_status[idx]['port']
            procs[pos] = (idx, proc, sport, home_log_fh, frags)
            print(
                f'[trunk-home] home-{idx} READY pid={proc.pid} status=127.0.0.1:{sport} '
                f'fragments={frags} resume={args.resume}',
                flush=True,
            )

        print(f'[trunk-home] TRUNK_HOMES_READY count={len(procs)}', flush=True)
        home_meta_by_idx = {int(h['home_index']): h for h in homes}
        ro_p_sup = work / 'run' / 'run-object.cbor'
        _ro_sup, _sealed_sup = _load_verified_sealed_trunk_env(ro_p_sup)
        dyn_homes_auto = bool(_sealed_sup.get('MESH_TRUNK_DYNAMIC_HOMES') == '1') and len(procs) >= 2
        end_at = None if args.duration_s <= 0 else time.monotonic() + float(args.duration_s)
        while not stop_flag['stop']:
            if end_at is not None and time.monotonic() >= end_at:
                break
            for pos, (idx, proc, sport, log_fh, frags) in enumerate(list(procs)):
                if proc.poll() is not None:
                    if not dyn_homes_auto and bool(getattr(args, 'supervise', False)):
                        # One home's exit is that home's: it is started again alone, from its durable
                        # state, after a backoff. The other homes are never signalled.
                        def _respawn(_idx=idx):
                            _status_port_before_restart(_idx)
                            r_argv, r_env, r_log = home_spawn[_idx]
                            with r_log.open('ab') as r_fh:
                                r_proc = subprocess.Popen(r_argv, env=r_env, stdout=r_fh, stderr=subprocess.STDOUT,
                                                          start_new_session=True)
                            table.add(r_proc, r_argv, f'trunk-home-{_idx}')
                            home_last[_idx] = r_proc
                            return r_proc
                        new_proc = _restart_exited_home(home_restart, idx, proc, _respawn,
                                                        others=[o for o, op, _, _, _ in procs if o != idx and op.poll() is None])
                        if new_proc is not None:
                            procs[pos] = (idx, new_proc, home_status[idx]['port'], log_fh, frags)
                        continue
                    if not dyn_homes_auto:
                        raise RuntimeError(f'trunk-home-{idx} exited unexpectedly with code {proc.returncode}')
                    print(
                        f'[trunk-home] home-{idx} LOST rc={proc.returncode}; '
                        'kit publishing signed failover home map to surviving homes ...',
                        flush=True,
                    )
                    surviving_eps = [
                        str(home_meta_by_idx[o_idx]['self_relay'])
                        for o_idx, o_proc, _, _, _ in procs
                        if o_idx != idx and o_proc.poll() is None
                    ]
                    if surviving_eps:
                        try:
                            fo = publish_signed_home_map(
                                work, active_homes=surviving_eps, allow_failover_skip_dead=True,
                            )
                            print(f'[trunk-home] failover signed home map published epoch={fo["epoch"]} signers={fo.get("signers")}', flush=True)
                        except Exception as exc:
                            print(f'[trunk-home] WARNING: failover signed home map failed: {exc}', flush=True)
                    # Wait briefly (configurable, default 0s for immediate respawn, or >0s to let surviving homes commit rounds on dead home's fragments before rebalancing back!)
                    respawn_delay_s = float(os.environ.get('MESH_TRUNK_RESPAWN_DELAY_S', '0') or 0.0)
                    if respawn_delay_s > 0.0:
                        dl_respawn = time.monotonic() + respawn_delay_s
                        while not stop_flag['stop'] and time.monotonic() < dl_respawn:
                            time.sleep(0.25)
                        if stop_flag['stop']:
                            break
                    # Respawn replacement home via the kit with --resume auto
                    h = home_meta_by_idx[idx]
                    r_status_bind = str(h.get('status_bind') or os.environ.get('MESH_TRUNK_STATUS_BIND', '') or '127.0.0.1').strip()
                    r_env = dict(base_env)
                    for k, v in home_pins.items():
                        r_env[str(k)] = str(v)
                    r_env['MESH_TRUNK_RUN_ID'] = str(cfg['run_id'])
                    r_env['MESH_TRUNK_RUN_EPOCH'] = str(cfg['run_epoch'])
                    r_env['MESH_TRUNK_RELAYS'] = str(cfg['relays_env'])
                    r_env['MESH_TRUNK_HOME_MAP'] = str(cfg['home_map'])
                    r_env['MESH_TRUNK_SELF_RELAY'] = str(h['self_relay'])
                    r_env['MESH_TRUNK_DIAL'] = str(h['self_relay'])
                    r_env['MESH_TRUNK_GENESIS_DIR'] = str(cfg['genesis_dir'])
                    r_env['MESH_TRUNK_GENESIS_ORIGIN'] = str(cfg['genesis_origin'])
                    r_env['MESH_TRUNK_GENESIS_SHA256'] = str(cfg['genesis_sha256'])
                    r_env['MESH_TRUNK_SYNCER_ROSTER'] = str(cfg['roster_file'])
                    r_env['MESH_TRUNK_SYNCER_HOLDER_ID'] = str(h['holder_id'])
                    r_env['MESH_TRUNK_SYNCER_STATE_DIR'] = str(h['state_dir'])
                    r_env['MESH_TRUNK_HOME_KEY_FILE'] = str(h['key_file'])
                    r_env['MESH_TRUNK_STATUS_PORT'] = str(h['status_port'])
                    r_env['MESH_TRUNK_STATUS_BIND'] = r_status_bind
                    r_env['MESH_TRUNK_FRAGMENTS'] = str(cfg['n_fragments'])
                    r_env['MESH_TRUNK_ROUTER_FAMILY'] = '1' if cfg.get('router_family', True) else '0'
                    r_env['MESH_GDN2_SCALAR_SYNC'] = str(cfg.get('gdn2_scalar_sync', 'trunk_avg'))
                    r_env['MESH_TRUNK_SMALL_FLEET_COHORT'] = '1' if cfg.get('small_fleet_cohort', True) else '0'
                    r_env['MESH_TRUNK_P1_PARTIAL'] = (
                        '1' if (cfg.get('p1_partial', False) or cfg.get('open_admission_enabled', False)) else '0'
                    )
                    if isinstance(_ro_sup, dict):
                        try:
                            from mesh.control import learner_tier as _LT
                            if _LT.is_enabled(_ro_sup):
                                r_env.setdefault('MESH_TRUNK_LEARNERS_NON_QUORUM', '1')
                        except Exception:
                            pass
                    for _sk, _sv in _sealed_sup.items():
                        r_env[_sk] = _sv
                    if ro_p_sup.is_file():
                        r_env['MESH_TRUNK_RUN_OBJECT'] = str(ro_p_sup)
                        r_env['MESH_TRUNK_RUN_OBJECT_PATH'] = str(ro_p_sup)
                    r_ctrl_pub_p = work / 'keys' / 'control-service.pub'
                    if r_ctrl_pub_p.is_file():
                        r_env['MESH_TRUNK_CONTROL_PUBKEY_PATH'] = str(r_ctrl_pub_p)
                    if _pinned_ctrl_pub_hex:
                        r_env['MESH_CONTROL_SERVICE_PUBKEY_HEX'] = _pinned_ctrl_pub_hex
                    if _pinned_root_pub_hex:
                        r_env['MESH_ROOT_PUBKEY_HEX'] = _pinned_root_pub_hex
                    if _root_pub_p is not None and _root_pub_p.is_file():
                        r_env['MESH_ROOT_PUBKEY_PATH'] = str(_root_pub_p)
                    if _pinned_root_sha256:
                        r_env['MESH_TRUST_ROOT_SHA256'] = _pinned_root_sha256
                    etcd_info_p = work / 'etcd_info.json'
                    if etcd_info_p.is_file() and ro_p_sup.is_file():
                        _ei = json.loads(etcd_info_p.read_text(encoding='utf-8'))
                        r_env['MESH_OPEN_ADMISSION_ETCD_ENDPOINTS'] = ','.join(_ei['endpoints'])
                        r_env['MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID'] = str(_ei.get('cluster_id_hex', ''))
                        r_env['MESH_OPEN_ADMISSION_RUN_OBJECT'] = str(ro_p_sup)
                    r_env['MESH_TRUNK_SYNCER_THREADS'] = str(args.threads)
                    r_env.setdefault('MESH_FLEET_GENERATION', f"gen-{str(cfg['run_id'])[:12]}")
                    r_env['MESH_CHECKPOINT_RELAY_ID'] = f'r{idx}'
                    r_env['MESH_CHECKPOINT_WAVE_SECRET_FILE'] = str(_ensure_checkpoint_wave_secret(work))
                    r_argv = [
                        sys.executable, '-u', str(home_script),
                        '--resume', 'auto',
                        '--status-port', str(h['status_port']),
                        '--status-bind', r_status_bind,
                    ] + _home_capture_args(args, idx)
                    _r_ref_spool_root = str(getattr(args, 'reference_spool', '') or '').strip()
                    if _r_ref_spool_root:
                        _r_home_spool = Path(_r_ref_spool_root).resolve() / f'home-{idx}'
                        _r_home_spool.mkdir(parents=True, exist_ok=True)
                        r_argv += ['--reference-spool', str(_r_home_spool)]
                    if bool(getattr(args, 'production', False)):
                        r_argv.append('--production')
                    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
                        r_argv.append('--allow-legacy-unmarked-run-object')
                    new_proc = subprocess.Popen(
                        r_argv,
                        env=r_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    table.add(new_proc, r_argv, f'trunk-home-{idx}-respawn')
                    home_last[idx] = new_proc
                    _wait_tcp('127.0.0.1', sport, time.monotonic() + 90.0, new_proc, f'trunk-home-{idx} respawn',
                              accept=_home_accept(idx))
                    procs[pos] = (idx, new_proc, sport, log_fh, frags)
                    print(f'[trunk-home] home-{idx} REPLACED pid={new_proc.pid} status=127.0.0.1:{sport}', flush=True)
                    all_eps = [str(home_meta_by_idx[o_idx]['self_relay']) for o_idx, _, _, _, _ in procs]
                    _rb_ok = False
                    for _rb_try in range(1, 4):
                        try:
                            rb = publish_signed_home_map(work, active_homes=all_eps)
                            print(f'[trunk-home] rebalance signed home map published epoch={rb["epoch"]}', flush=True)
                            _rb_ok = True
                            break
                        except Exception as exc:
                            print(f'[trunk-home] WARNING: rebalance signed home map attempt {_rb_try}/3 failed: {exc}', flush=True)
                            if _rb_try < 3 and not stop_flag['stop']:
                                time.sleep(5.0)
                    if not _rb_ok:
                        print('[trunk-home] WARNING: rebalance signed home map failed after 3 attempts', flush=True)
            time.sleep(0.25)
        print('[trunk-home] shutting down cleanly ...', flush=True)
        return 0
    finally:
        table.close()


def _cmd_refresh_peers(args) -> int:
    """Re-sign ceremony peer records with a fresh 595s TTL while preserving published native-exports/."""
    work = Path(args.work_dir).resolve()
    key_dir = work / 'keys'
    spec_path = work / 'spec.json'
    prep_info = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
    cluster_info = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
    run_dir = Path(cluster_info['run_dir'])
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    binding = prep_info['binding']
    seeds = {
        'root': (key_dir / 'root.seed').read_bytes(),
        'control-service': (key_dir / 'control-service.seed').read_bytes(),
        'operator': (key_dir / 'operator.seed').read_bytes(),
        'qualifier': (key_dir / 'qualifier.seed').read_bytes(),
    }
    refresh_relay_count = int(cluster_info.get('relay_count', prep_info.get('relay_count', len(cluster_info.get('backbone_ports', (0, 1, 2))))))
    for index in range(refresh_relay_count):
        seeds[f'node-{index}'] = (key_dir / f'node-{index}.seed').read_bytes()

    cred_validity = _load_signed_credential_validity(run_dir, spec)
    now_ms = int(time.time_ns() // 1_000_000)
    cert_nb, cert_na = CV.window_for(now_ms, cred_validity, 'cert_ttl_ms')
    role_nb, role_na = CV.window_for(now_ms, cred_validity, 'role_ttl_ms')
    spec['now_ms'] = now_ms
    spec['credential_validity'] = cred_validity
    spec['cert_not_before_unix_ms'] = cert_nb
    spec['cert_not_after_unix_ms'] = cert_na
    spec['role_not_before_unix_ms'] = role_nb
    spec['role_not_after_unix_ms'] = role_na
    spec['peer_time_unix_ms'] = now_ms
    spec['peer_expiry_unix_ms'] = now_ms + 595_000
    etcd_info_path = work / 'etcd_info.json'
    if etcd_info_path.is_file():
        etcd_info = json.loads(etcd_info_path.read_text(encoding='utf-8'))
        spec['etcd_cluster_id'] = etcd_info['cluster_id_hex']
        for idx, relay in enumerate(spec.get('relays', [])):
            if idx < len(etcd_info['nodes']):
                relay['peer_urls'] = [etcd_info['nodes'][idx]['peer']]
                relay['client_urls'] = [etcd_info['nodes'][idx]['client']]
                relay['etcd_endpoints'] = [{
                    'family': 'public',
                    'service': 'etcd',
                    'transport': 'tcp',
                    'multiaddr': f'/ip4/127.0.0.1/tcp/{etcd_info["client_ports"][idx]}',
                }]
    # Reconcile owner_eligible/block_cap fields in spec['native_capability_v4'] with parsed evidence.
    cap_v4 = spec.get('native_capability_v4')
    if isinstance(cap_v4, dict) and not bool((spec.get('open_admission') or {}).get('allow_zero_learners', False)):
        from mesh.node_supervisor.benchmark import parse_native_evidence as _parse_native_ev
        docs_by_cid = {
            ids.cid(bytes.fromhex(d['body'])).hex(): bytes.fromhex(d['body'])
            for d in cap_v4.get('documents', [])
        }
        def _sync_owner(row: dict) -> None:
            hw_b = docs_by_cid.get(row.get('hardware_cid', ''))
            bench_b = docs_by_cid.get(row.get('benchmark_cid', ''))
            if hw_b is not None and bench_b is not None:
                ev = _parse_native_ev(hw_b, bench_b)
                ok = bool(ev.measured_owner_eligible is True and int(ev.owner_blocks) > 0)
                row['owner_eligible'] = ok
                row['block_cap_1x'] = 1 if ok else 0
                row['block_cap_2x'] = int(ev.owner_blocks) if ok else 0
        for _row in cap_v4.get('classes', {}).values():
            _sync_owner(_row)
        for _subj in cap_v4.get('subjects', []):
            _sync_owner(_subj['class_row'])

    spec_path.write_text(json.dumps(spec, indent=2), encoding='utf-8')

    fresh_ceremony = work / 'ceremony_refresh'
    fresh_run = work / 'run_refresh'
    if fresh_ceremony.exists():
        shutil.rmtree(fresh_ceremony)
    if fresh_run.exists():
        shutil.rmtree(fresh_run)
    prepare(load_spec(spec_path), fresh_ceremony)
    _sign_returned(fresh_ceremony, seeds)
    assemble(fresh_ceremony, fresh_run)

    # Carry over already-published native-exports without re-hashing 37 GB;
    # re-sign native-qualification against the fresh crl.cbor and control-service-cert.cbor!
    for published_name in ('native-exports', 'native-export-inventory.cbor', 'native-exports-receipt.cbor'):
        src_p = run_dir / published_name
        dst_p = fresh_run / published_name
        if src_p.exists():
            if dst_p.exists():
                shutil.rmtree(dst_p) if dst_p.is_dir() else dst_p.unlink()
            shutil.move(str(src_p), str(dst_p))
    shutil.rmtree(run_dir)
    shutil.move(str(fresh_run), str(run_dir))
    shutil.rmtree(fresh_ceremony, ignore_errors=True)

    root_pub = envelope.pubkey_of_seed(seeds['root'])
    crl_raw = (run_dir / 'crl.cbor').read_bytes()
    control_cert_raw = (run_dir / 'control-service-cert.cbor').read_bytes()
    subject_measurements: list[tuple[bytes, bytes]] = []
    docs_by_cid = {}
    for doc in spec.get('native_capability_v4', {}).get('documents', []):
        raw_doc = bytes.fromhex(doc['body'])
        docs_by_cid[ids.cid(raw_doc).hex()] = raw_doc
    seen_pairs: set[tuple[str, str]] = set()
    for subj in spec.get('native_capability_v4', {}).get('subjects', []):
        crow = subj.get('class_row', {})
        hw_cid = crow.get('hardware_cid')
        bench_cid = crow.get('benchmark_cid')
        if hw_cid in docs_by_cid and bench_cid in docs_by_cid and (hw_cid, bench_cid) not in seen_pairs:
            seen_pairs.add((hw_cid, bench_cid))
            subject_measurements.append((docs_by_cid[hw_cid], docs_by_cid[bench_cid]))
    for part in prep_info['participants']:
        qdir = work / 'qual' / part['name']
        hw_b = (qdir / 'hardware.cbor').read_bytes()
        bench_b = (qdir / 'benchmark.cbor').read_bytes()
        pair = (ids.cid(hw_b).hex(), ids.cid(bench_b).hex())
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            subject_measurements.append((hw_b, bench_b))
    qual_nb, qual_exp = CV.window_for(now_ms, cred_validity, 'qualification_ttl_ms')
    cert_cid, issuer_cid, issuer_deps_cid, issuer_blobs = sign_issuer_source(
        binding=binding,
        root_seed=seeds['root'],
        control_seed=seeds['control-service'],
        issuer_seed=seeds['qualifier'],
        crl_cid=ids.cid(crl_raw),
        not_before_unix_ms=cert_nb,
        expiry_unix_ms=cert_na,
        operator_id='fine3-p12-qualifier',
    )
    issuer_cert_raw = issuer_blobs[cert_cid][1]
    issuer_source_raw = issuer_blobs[issuer_cid][1]
    subject_artifacts = [
        sign_subject_qualification(
            hardware_bytes=hw_b,
            benchmark_bytes=bench_b,
            issuer_seed=seeds['qualifier'],
            issuer_cert_raw=issuer_cert_raw,
            issuer_source_raw=issuer_source_raw,
            not_before_unix_ms=qual_nb,
            expiry_unix_ms=qual_exp,
            root_pubkey=root_pub,
            control_cert_raw=control_cert_raw,
            crl_raw=crl_raw,
            now_ms=now_ms,
        )
        for hw_b, bench_b in subject_measurements
    ]
    stage_qualification_dir(
        run_dir,
        binding=binding,
        issuer_blobs=issuer_blobs,
        issuer_cid=issuer_cid,
        issuer_cert_cid=cert_cid,
        issuer_deps_cid=issuer_deps_cid,
        subjects=subject_artifacts,
    )

    # Refresh policy_and_closure, ceremony-receipt, admission-seal, trust/, and join tokens.
    from ops.fleet.artifacts import ceremony as _ceremony, v2 as _v2
    _route = cbor.decode((run_dir / 'route-spec.cbor').read_bytes())
    _plan = _v2.open_plan(
        run_dir, root_pub, (run_dir / 'run-object.cbor').read_bytes(), _route,
        (run_dir / 'cluster-genesis.cbor').read_bytes(), control_cert_raw, now_ms,
    )
    if S.data_source_of(_plan.run_object) == S.DATA_SOURCE_CANON_SERVER:
        from mesh.data.canon_authority_state import CanonManifestStore
        _man = CanonManifestStore(
            (run_dir / 'canon-manifest.cbor').read_bytes(),
            _plan.control_service_pubkey,
            _plan.run_object,
            require_initial_pin=True,
        )
        _table_raw = None
    else:
        _man = CorpusManifest((run_dir / 'corpus-manifest.cbor').read_bytes(), _plan.control_service_pubkey)
        _table_raw = (run_dir / 'corpus-member-table.cbor').read_bytes()
    for _fname, _fdata in _v2.policy_and_closure(
        run_dir, _plan, _man, _table_raw,
    ).items():
        (run_dir / _fname).write_bytes(_fdata)
    (run_dir / _ceremony.RECEIPT_FILE).write_bytes(cbor.encode(_ceremony._hash_bundle(run_dir, load_spec(spec_path))))

    ro_assembled = S.RUN_OBJECTS.decode(
        envelope.verify(
            'run-object',
            (run_dir / 'run-object.cbor').read_bytes(),
            envelope.pubkey_of_seed(seeds['control-service']),
        ).body_bytes
    )
    _PP.enforce_run_object_policy(
        ro_assembled,
        production=bool(getattr(args, 'production', False)) or S.is_production_run(ro_assembled),
        where='finalize',
        as_system_exit=True,
    )
    seal_bytes = sign_admission_seal(
        binding=ro_assembled,
        policy_bytes=(run_dir / 'admission-policy.cbor').read_bytes(),
        sybil_bytes=cbor.encode(ro_assembled['sybil_policy']),
        signed_asn_snapshot=(run_dir / 'admission-asn.cbor').read_bytes(),
        root_seed=seeds['root'],
    )
    (run_dir / ADMISSION_SEAL_FILE).write_bytes(seal_bytes)

    if (work / 'trust').exists():
        shutil.rmtree(work / 'trust')
    _install_trust(work, run_dir, seeds['root'])

    tok_nb, tok_exp = CV.window_for(now_ms, cred_validity, 'join_token_ttl_ms')
    for part in prep_info['participants']:
        pvol = Path(part['volume'])
        pub = Path(part['pubkey_file']).read_bytes()
        tok = pvol / 'join.token'
        if tok.exists():
            tok.unlink()
        mint_token(
            run_dir=run_dir,
            node_pubkey=pub,
            issuer_seed=seeds['control-service'],
            capacity_class=part['capacity_class'],
            token_id=os.urandom(16).hex(),
            not_before_unix_ms=tok_nb,
            expiry_unix_ms=tok_exp,
            out=tok,
            now_ms=now_ms,
        )

    tiles_dir = run_dir / 'tiles'
    tiles_archive = work / 'tiles_archive'
    if tiles_dir.exists():
        if tiles_archive.exists():
            shutil.rmtree(tiles_archive)
        shutil.move(str(tiles_dir), str(tiles_archive))
    if etcd_info_path.is_file():
        cluster_info['etcd_endpoints'] = etcd_info['endpoints']
        (work / 'cluster_info.json').write_text(json.dumps(cluster_info, indent=2), encoding='utf-8')
    print(f'[refresh-peers] PEERS_REFRESHED now_ms={now_ms} peer_expiry_ms={now_ms + 595_000}', flush=True)
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    default_work_bin = Path(os.environ.get('MESH_WORK_BIN', str(Path.home() / 'mesh_work' / 'bin')))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_etcd = sub.add_parser('etcd')
    p_etcd.add_argument('--work-dir', required=True)
    p_etcd.add_argument('--etcd', default=os.environ.get('DYN_ETCD_BIN', str(default_work_bin / 'etcd')))
    p_etcd.add_argument('--duration-s', type=float, default=0.0)
    p_etcd.add_argument('--voter-hosts', default='', help='Test fixture: three loopback addresses, one per voter (default: all on 127.0.0.1)')
    p_etcd.add_argument('--resume', action='store_true', help='Resume persisted 3-voter etcd cluster in-place')
    p_etcd.add_argument('--auto-compaction-mode', default=None, help=f'etcd auto-compaction mode (default {DEFAULT_ETCD_COMPACTION_MODE})')
    p_etcd.add_argument('--auto-compaction-retention', default=None, help=f'etcd auto-compaction retention (default {DEFAULT_ETCD_COMPACTION_RETENTION})')
    p_etcd.add_argument('--quota-backend-bytes', type=int, default=None, help=f'etcd backend quota bytes (default {DEFAULT_ETCD_QUOTA_BACKEND_BYTES})')
    p_etcd.add_argument('--snapshot-count', type=int, default=None, help=f'etcd raft snapshot count to bound WALs (default {DEFAULT_ETCD_SNAPSHOT_COUNT})')
    p_etcd.add_argument('--max-wals', type=int, default=None, help=f'etcd max retained WAL files per voter (default {DEFAULT_ETCD_MAX_WALS})')
    p_etcd.add_argument('--heartbeat-interval', type=int, default=50, help='raft heartbeat of the three one-host voters, ms (default 50)')
    p_etcd.add_argument('--election-timeout', type=int, default=500, help='raft election timeout of the three one-host voters, ms (default 500)')
    p_etcd.add_argument('--max-snapshots', type=int, default=None, help=f'etcd max retained snapshot files per voter (default {DEFAULT_ETCD_MAX_SNAPSHOTS})')

    p_ev = sub.add_parser('etcd-voter')
    p_ev.add_argument('--work-dir', required=True)
    p_ev.add_argument('--etcd', default=os.environ.get('DYN_ETCD_BIN', str(default_work_bin / 'etcd')))
    p_ev.add_argument('--voter-name', required=True)
    p_ev.add_argument('--data-dir', default=None)
    p_ev.add_argument('--client-url', required=True)
    p_ev.add_argument('--peer-url', required=True)
    p_ev.add_argument('--metrics-url', required=True)
    p_ev.add_argument('--initial-cluster', required=True)
    p_ev.add_argument('--initial-cluster-token', default='mesh-etcd-cluster')
    p_ev.add_argument('--initial-cluster-state', default='new', choices=('new', 'existing'))
    p_ev.add_argument('--resume', action='store_true')
    p_ev.add_argument('--tls-ca', default=None)
    p_ev.add_argument('--tls-cert', default=None)
    p_ev.add_argument('--tls-key', default=None)
    p_ev.add_argument('--heartbeat-interval', type=int, default=100)
    p_ev.add_argument('--election-timeout', type=int, default=1000)
    p_ev.add_argument('--auto-compaction-mode', default=os.environ.get('MESH_ETCD_COMPACTION_MODE', DEFAULT_ETCD_COMPACTION_MODE))
    p_ev.add_argument('--auto-compaction-retention', default=os.environ.get('MESH_ETCD_COMPACTION_RETENTION', '30m'))
    p_ev.add_argument('--quota-backend-bytes', type=int, default=int(os.environ.get('MESH_ETCD_QUOTA_BACKEND_BYTES', str(DEFAULT_ETCD_QUOTA_BACKEND_BYTES))))
    p_ev.add_argument('--snapshot-count', type=int, default=DEFAULT_ETCD_SNAPSHOT_COUNT)
    p_ev.add_argument('--max-wals', type=int, default=DEFAULT_ETCD_MAX_WALS)
    p_ev.add_argument('--max-snapshots', type=int, default=DEFAULT_ETCD_MAX_SNAPSHOTS)
    p_ev.add_argument('--duration-s', type=float, default=0.0)

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--work-dir', required=True)
    p_prep.add_argument('--shape', default=None, help='Shape id in ops/launch/fine3/templates/<shape>.json')
    p_prep.add_argument('--single-node', action='store_true', help='Use <shape>_single_node.json template')
    p_prep.add_argument('--template', default=None, help='Explicit policy template JSON path (overrides --shape)')
    p_prep.add_argument('--production', action='store_true', help='Enforce production-eligible shapes only')
    p_prep.add_argument('--dataset', default=None, help='Flat token dataset (non-production tile_exporter only)')
    p_prep.add_argument('--canon-root', default=None, help='Read-only canon_blocks:1 corpus root (canon_server)')
    p_prep.add_argument('--canon-manifest', default=None, help='Optional pre-built dataserve_manifest:2 JSON')
    p_prep.add_argument('--val-dir', default=None, help='Directory containing sealed val_mix_s1 / val_primary_s1 artifacts')
    p_prep.add_argument('--cidx-cache-dir', default=None, help='Local NVMe cache directory for .cidx mmap indexes')
    p_prep.add_argument('--block-server-urls', default=None, help='Comma-separated pinned canon server/replica HTTPS URLs')
    p_prep.add_argument('--tls-san-ips', default='127.0.0.1', help='Comma-separated SAN IPs for canon server TLS cert')
    p_prep.add_argument('--per-host-certs-json', default=None, help='File {v:1, self, hosts:[{name, addresses, corpus}]}: one control store client certificate per host and one corpus server certificate per corpus host (ops/launch/fine3/fleet/hostcerts.py); absent: one of each for the whole fleet, as before')
    p_prep.add_argument('--mix-weights-json', default=None, help='Owner per-member mix weights JSON to sign and bind')
    p_prep.add_argument('--signed-mix-weights', default=None, help='Pre-signed canon-mix-weights CBOR envelope')
    p_prep.add_argument('--stage-tokens', type=int, default=0, help='Override target stage tokens (default from template/S1)')
    p_prep.add_argument('--blocks-per-grant', type=int, default=None, help='Override canon blocks_per_grant (default from template)')
    p_prep.add_argument('--eval-every-steps', type=int, default=None, help='Override canon eval_every_steps (default from template)')
    p_prep.add_argument('--eval-windows-per-node', type=int, default=None, help='Override canon eval_windows_per_node (default from template)')
    p_prep.add_argument('--participants', default=None, help='Comma-separated founding participants (defaults to spark-0,spark-1 for legacy runs; forbidden when open admission is enabled)')
    p_prep.add_argument('--relay-count', type=int, default=None, help='Total relays >= 3 (default 3 or from inventory/template)')
    p_prep.add_argument('--relay-hosts', default=None, help='Comma-separated relay host IPs/hostnames across hosts')
    p_prep.add_argument('--inventory', default=None, help='Path to fine3-inventory:1 JSON file for multi-host relays')
    p_prep.add_argument('--run-pki', action='store_true', help='Generate run-bound TLS CA and pin CA digest for canon/gRPC TLS')
    p_prep.add_argument('--enable-tls', action='store_true', default=False, help='Issue run-bound TLS CA and per-relay certs during ceremony')
    p_prep.add_argument('--participant-classes', default='', help='Optional comma-separated name=class overrides (e.g. spark-0=spark-gb10-128,mac-0=m5max-128)')
    p_prep.add_argument('--reserve-participants', default='', help='Optional comma-separated name=class reserved non-founding identities (e.g. mac-0=m5max-128,spark-2=spark-gb10-128)')
    p_prep.add_argument('--open-admission-validators', type=int, default=0, help='Seal N validator keys into RunObject for open admission')
    p_prep.add_argument('--validator-pubkey-json', action='append', default=[], help='Public-key JSON file(s) from init-validator on independent validator hosts (seals public keys only)')
    p_prep.add_argument('--revocation-operator-pubkey', action='append', default=[], help='Sealed revocation operator Ed25519 pubkey (32-byte hex or .pub file)')
    p_prep.add_argument('--coordinator-pubkey', action='append', default=[], help='Sealed admission coordinator Ed25519 pubkey (32-byte hex or .pub file)')
    p_prep.add_argument('--open-admission-quorum', type=int, default=0, help='Validator quorum threshold (default floor(N/2)+1)')
    p_prep.add_argument('--open-admission-require-attestation', action='store_true', help='Require attestation digest allow-list verification on admission')
    p_prep.add_argument('--open-admission-max-nodes', type=int, default=0, help='Seal open_admission.max_nodes fleet limit (default template max_nodes)')
    p_prep.add_argument('--open-admission-class-limits', default='', help='Optional comma-separated class=limit caps (e.g. spark-gb10-128=500,m5max-128=500)')
    p_prep.add_argument('--open-admission-class-min-available-gib', default='',
                        help='Optional comma-separated class=GiB: seals open_admission.class_min_available_gib, the available host '
                             'memory a learner of that class must find at its admission self-check (e.g. m5max-128=100); '
                             'omitted: not sealed, every class checks what it did before')
    p_prep.add_argument('--class-template-classes', default='', help='Comma-separated capacity classes for emitted class templates')
    p_prep.add_argument('--shard-tokens', type=int, default=0)
    p_prep.add_argument('--lr-warmup-tokens', type=int, default=0, help='Override template native_lr_schedule.warmup_tokens')
    p_prep.add_argument('--measured-tok-s', type=float, default=0.0, help='Measured aggregate fleet tokens/sec to derive signed fine-3 production LR schedule')
    p_prep.add_argument('--run-days', type=float, default=28.0, help='Planned run length in days for --measured-tok-s LR schedule derivation (default 28.0)')
    p_prep.add_argument('--warmup-hours', type=float, default=12.0, help='Warm-up duration in hours for --measured-tok-s LR schedule derivation (default 12.0)')
    p_prep.add_argument('--lr-peak', type=float, default=6e-4, help='Peak LR for --measured-tok-s fine-3 schedule derivation (default 6e-4; OP-16 owner decision)')
    p_prep.add_argument('--lr-schedule-json', default=None, help='Path to an explicit signed native_lr_schedule JSON file')
    p_prep.add_argument('--journal-verify', default=None, help='Trunk install journal verification mode: independent (default) or compare')
    p_prep.add_argument('--pxp2p', default=os.environ.get('PARALLAX_PXP2P', str(default_work_bin / 'pxp2p')))
    p_prep.add_argument('--stage-only', action='store_true')

    _SPK.add_arguments(p_prep)
    p_fin = sub.add_parser('finalize')
    _SPK.add_arguments(p_fin)
    p_fin.add_argument('--work-dir', required=True)
    p_fin.add_argument('--shape', default=None, help='Shape id in ops/launch/fine3/templates/<shape>.json (defaults to prep_info.shape_id)')
    p_fin.add_argument('--single-node', action='store_true', help='Use <shape>_single_node.json template')
    p_fin.add_argument('--template', default=None, help='Explicit policy template JSON path (overrides --shape)')
    p_fin.add_argument('--production', action='store_true', help='Enforce production-eligible shapes only')
    p_fin.add_argument('--rate-mib-s', type=float, default=0.0, help='Measured restore rate (MiB/s) for bootstrap timeout derivation')
    p_fin.add_argument('--timing-margin', type=float, default=0.0, help='Safety margin multiplier for bootstrap timeouts (default 2.0)')
    p_fin.add_argument('--relay-ip', default='127.0.0.1')
    p_fin.add_argument('--relay-specs-json', default=None, help='Optional JSON file with per-relay {public_ip, private_ip, discovery_port, backbone_port, region, is_voter}')
    p_fin.add_argument('--trunk-home-specs-json', default=None, help='Optional JSON file with per-home {home_index, holder_id, self_relay, dial, status_port, fragments, state_dir}')
    p_fin.add_argument('--export-json', default=None, help='Optional pre-built export_meta.json (omitted: kit runs export_genesis directly)')
    p_fin.add_argument('--class-template-classes', default='', help='Comma-separated capacity classes for emitted class templates')
    p_fin.add_argument('--owner-host-genesis-bank', default='',
                       help='Trusted owner hosts: directory the model export writes the experts\' first versions to '
                            '(a genesis bank for the owner slots); its digest is sealed in the expert profile '
                            '(MESH_EVL_OWNER_HOST_GENESIS) and every owner host is then started with --genesis-bank')
    p_fin.add_argument('--qual-dir', action='append', default=[])
    p_fin.add_argument('--qual-mac', default=None)
    p_fin.add_argument('--trunk-homes', type=int, default=0)
    p_fin.add_argument('--trunk-roster', default=None)
    p_fin.add_argument('--trunk-genesis-json', default=None)
    p_fin.add_argument('--home-status-port-base', type=int, default=None)
    p_fin.add_argument('--checkpoint-every-steps', '--checkpoint-every-updates', dest='checkpoint_every_steps', type=int, default=None, help='Override template legacy_trunk_home.checkpoint_every_steps (updates)')
    p_fin.add_argument('--checkpoint-every-minutes', type=float, default=None, help='Override template legacy_trunk_home.checkpoint_every_seconds (in minutes)')
    p_fin.add_argument('--checkpoint-free', action='store_true', default=False, help='Seal legacy_trunk_home.checkpoint_free=True (REQUIRED on production runs: learners write no local checkpoints)')
    p_fin.add_argument('--from-backbone-checkpoint', default='', help='Verified mesh-backbone-checkpoint:1 directory to seed the new run step-0 trunk, router, and expert banks from')
    p_fin.add_argument('--trunk-outage', default=None,
                       help='seal legacy_trunk_home.outage: name=value,... (mesh/control/trunk_outage.py); default: not sealed')
    p_fin.add_argument('--view-handoff-budget-s', type=int, default=None,
                       help='seal legacy_trunk_home.view_handoff_budget_s (default: not sealed)')
    p_fin.add_argument('--clock-judge-offset', action='store_true',
                       help='seal legacy_trunk_home.clock_judge_offset (default: not sealed)')
    p_fin.add_argument('--accum-rows', type=int, default=1, help='Gradient accumulation rows per optimizer update (default 1)')
    p_fin.add_argument('--microbatch-rows', type=int, default=1, help='Per-forward/backward microbatch rows (default 1)')
    p_fin.add_argument('--journal-verify', default=None, help='Trunk install journal verification mode: independent (default) or compare')
    p_fin.add_argument('--trunk-publication-zstd-level', type=int, default=None, help='Seal legacy_trunk_home.publication_zstd_level: published blobs go through zstd at this level (1..19) when that is smaller. Allowed with --production. Omitted: not sealed')
    p_fin.add_argument('--trunk-publication-zstd-library', default=None, help='Seal legacy_trunk_home.publication_zstd_library, "<binding>:<libzstd version>" (for example zstandard:1.6.0): every home publishes compressed blobs with exactly that zstd and refuses to start with another. Required with --production when --trunk-publication-zstd-level is sealed. Omitted: not sealed')
    p_fin.add_argument('--trunk-outer-arithmetic', type=int, default=None, choices=(0, 1), help='legacy_trunk_home.outer_arithmetic. Default: 1 is sealed (every scalar of the trunk outer step from fixed-order double precision sums: the same published bytes on every host type and thread count). 0: not sealed (library reductions: all homes of the run must be one processor family, library build and thread count); proof-only, refused with --production')
    p_fin.add_argument('--validator-rotation', action='store_true', default=False, help='Seal validator_quorum.rotation: a lost validator key or host can be replaced during the run, one a step, ordered with the operator key (--trunk-halt-resume-pubkey, required with this flag) and signed by a quorum of the current validators. open_admission then does not repeat the validator set (the sealed validator_quorum and its signed chain are the set). Proof-only.')
    p_fin.add_argument('--trunk-halt-resume-pubkey', default=None, metavar='HEX|FILE|generate', help="Seal legacy_trunk_home.halt_resume_pubkey: the operator's Ed25519 public key (64 hex characters, or a file holding it), or 'generate' for a new key pair under <work>/keys (move the seed off the host). With it sealed a fragment its home's circuit breaker stopped stays stopped over every restart and takeover until a resume statement signed by this key is given (ops/launch/fine3/resume_halted_fragment.py). Never the root key, the control service key, the ceremony operator key or a home key. Default: not sealed (a halted fragment is reopened by a restart, as before)")
    p_fin.add_argument('--trunk-publication-grid', default=None, metavar='BITS:HYSTERESIS[:FLOOR]', help='Seal legacy_trunk_home.publication_grid (for example 5:0.25): the home publishes bf16 values that keep BITS significand bits (3..8) and changes a published value only when its exact state has moved more than (0.5 + HYSTERESIS) of a grid step away (HYSTERESIS a multiple of 1/64 in 0..0.5); optional FLOOR: floor_from_median. Home side only. Needs exact_publication in the template. Refused with --production. Omitted: not sealed, the published value is chosen as before.')
    p_fin.add_argument('--trunk-publication-additive', default=None, metavar='PER_BLOCK:BITS', help='Seal legacy_trunk_home.publication_additive (for example 128:1): the home publishes, for at most PER_BLOCK values of every block of 4,096 (1..2048), a low-bit additive value with one scale per block (BITS 1 = sign, 2 = ternary, 4 = 4-bit) and keeps the remainder; learners install by adding. A proof run only: refused with --production. Not with publication_direct, publication_grid or sync_compact. Omitted: not sealed')
    p_fin.add_argument('--trunk-router-additive', default=None, metavar='PER_BLOCK:BITS', help='Seal legacy_trunk_home.router_additive (for example 410:1, or 410:1:32:24:230 with the bounded-remainder parameters): the home publishes the router fragment\'s gate weights as a sparse low-bit additive update and keeps the remainder; the other values of the family exactly. A proof run only (refused with --production); not with router_gate_bf16 or sync_compact. Omitted: not sealed.')
    p_fin.add_argument('--trunk-max-cohort-per-round', type=int, default=None, help='Seal legacy_trunk_home.max_cohort_per_round (1..4096): at most this many offers are merged into one version; with the fixed round clock this is the publication cadence (versions per fragment per hour = 3600 / clock when the fleet fills the rounds). A proof run only: refused with --production. Omitted: not sealed')
    p_fin.add_argument('--trunk-fixed-round-clock-s', type=float, default=None, help='Seal legacy_trunk_home.fixed_round_clock_s (above 0, at most 600): a round closes this many seconds after it opened (needs a cohort cap). 60 is one version per fragment per minute; 180 to 240 with a cap of 192 to 256 is 15 to 20 per hour. A proof run only: refused with --production. Omitted: not sealed')
    p_fin.add_argument('--trunk-home-flag', action='append', default=None, metavar='NAME[=N]', help='Seal one proof-only key of legacy_trunk_home (repeatable): publication_direct_fallback, router_gate_bf16, offer_send_min_kbps=N. Refused with --production. Omitted: not sealed')
    p_fin.add_argument('--trunk-offer-coding', default=None, choices=('compact1',), help='Seal legacy_trunk_home.offer_coding: learners upload offer frames in this coding and relays expand them. Allowed with --production. Omitted: not sealed')
    p_fin.add_argument('--lead-fleet-tokens', type=int, default=0, help='Override RunObject lead_fleet_tokens (0 = auto-scale with fleet size for N>2)')
    p_fin.add_argument('--control-port-offset', type=int, default=None,
                       help='Seal transport_security.control_port_offset: every TLS gRPC server also listens on port+offset where a run CA client certificate is required (proof-only)')
    p_fin.add_argument('--pq-kex', choices=('off', 'preferred', 'required'), default=None,
                       help='Seal transport_security.pq_kex: hybrid post-quantum key exchange (X25519MLKEM768) on every TLS link (proof-only)')
    p_fin.add_argument('--content-keys', choices=('off', 'required'), default=None,
                       help='Seal transport_security.content_keys: relays serve learners sealed envelopes on the trunk reads; epoch keys are released k of n by the validators (proof-only). The relays\' identity keys are sealed as the publishers')
    p_fin.add_argument('--content-key-threshold', type=int, default=None, help='Seal transport_security.content_key_threshold: k of the k-of-n key release (2 or more; proof-only)')
    p_fin.add_argument('--content-key-dealer', action='append', default=None, metavar='PUBHEX', help='Seal one Ed25519 public key that may deal an epoch (repeatable; proof-only)')
    p_fin.add_argument('--content-key-auditor', action='append', default=None, metavar='PUBHEX', help='Seal one Ed25519 public key that is released to as auditor (repeatable; proof-only)')
    p_fin.add_argument('--content-key-gateway', action='append', default=None, metavar='URL', help='Seal one https URL of the key release gateway, the admission coordinator (repeatable; proof-only)')
    p_fin.add_argument('--experimental-learner-tier', action='store_true', default=False, help='Explicitly permit sealing learner_tier from a finalize template (needed on a run that is not production; a production run seals the tier, which it requires, with or without this flag)')
    p_fin.add_argument('--grant-target-s', type=int, default=None, help='Optional sealed grant duration target in seconds (e.g. 60-120) for class-based larger grants')
    p_fin.add_argument('--validator-quorum-json', default=None, help='Optional JSON file sealing validator_quorum into RunObject for dynamic ownership epochs')
    p_fin.add_argument('--pxp2p', default=os.environ.get('PARALLAX_PXP2P', str(default_work_bin / 'pxp2p')))

    p_rel = sub.add_parser('relays')
    p_rel.add_argument('--work-dir', required=True)
    p_rel.add_argument('--duration-s', type=float, default=0.0)
    p_rel.add_argument('--nas-only', action='store_true')
    p_rel.add_argument('--relay-index', type=int, default=None)
    p_rel.add_argument('--relay-work-dir', default=None, help='Optional per-host work directory for this relay')
    p_rel.add_argument('--local-host', default=None, help='Launch only relays assigned to this host in multi-host inventory')
    p_rel.add_argument('--supervise', action='store_true', default=False,
                       help='Supervise each relay on its own: a relay that exits is started again alone, '
                            'with backoff; the others are never touched (default: one exit ends all)')
    p_rel.add_argument('--restart-backoff-s', type=float, default=1.0)
    p_rel.add_argument('--restart-backoff-max-s', type=float, default=30.0)
    p_rel.add_argument('--auto-resume', action='store_true', default=False,
                       help='With --supervise, on the control host: when no relay of this host runs and the '
                            'committed head is stale, issue the root-signed single-use re-entry record '
                            'before the first relay is started')
    p_rel.add_argument('--enable-blob-gc', action='store_true', default=False,
                       help='Explicit operator flag to enable relay blob GC (default OFF)')
    p_rel.add_argument('--production', action='store_true', default=False,
                       help='Require a verified production_launch=True RunObject and enforce full production policy')
    p_rel.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False,
                       help='Operator-only switch to restart relays from an older unmarked RunObject carrying proof-only keys (logged loudly on every start; refused with --production)')
    p_rel.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_rel.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')

    p_sup = sub.add_parser('supervisor')
    p_sup.add_argument('--name', required=True)
    p_sup.add_argument('--bootstrap', required=True)
    p_sup.add_argument('--bootstrap-fallback', action='append', default=[])
    p_sup.add_argument('--volume', required=True)
    p_sup.add_argument('--token-file', required=True)
    p_sup.add_argument('--package-digest', required=True)
    p_sup.add_argument('--trust-dir', required=True)
    p_sup.add_argument(
        '--trust-root-sha256',
        default=os.environ.get('PARALLAX_TRUST_ROOT_SHA256', ''),
        help='Pinned 64-hex SHA-256 fingerprint of root.pub from the join bundle',
    )
    p_sup.add_argument('--image-class-file', required=True)
    p_sup.add_argument('--capacity-class', required=True)
    p_sup.add_argument('--backend', required=True)
    p_sup.add_argument('--pxp2p', default=os.environ.get('PARALLAX_PXP2P', str(default_work_bin / 'pxp2p')))
    p_sup.add_argument('--status-port', type=int, default=0)
    p_sup.add_argument('--summary-out', default=None)
    p_sup.add_argument(
        '--allow-legacy-canon-cursor',
        action='store_true',
        help='Allow resuming a pre-98b838993 canon checkpoint cursor lacking completed_units',
    )

    p_tok = sub.add_parser('mint-token')
    p_tok.add_argument('--work-dir', required=True)
    p_tok.add_argument('--name', required=True)
    p_tok.add_argument('--pubkey-file', default=None, help='Arbitrary Ed25519 32-byte pubkey file for post-genesis keys')
    p_tok.add_argument('--capacity-class', default=None)
    p_tok.add_argument('--out', default=None)

    p_hand = sub.add_parser('handout-reserved')
    p_hand.add_argument('--work-dir', required=True)
    p_hand.add_argument('--name', required=True)
    p_hand.add_argument('--out-dir', required=True)

    p_rost = sub.add_parser('gen-roster')
    p_rost.add_argument('--work-dir', required=True)
    p_rost.add_argument('--n-homes', type=int, default=3)
    p_rost.add_argument('--max-tokens-per-step', type=int, default=16384)
    p_rost.add_argument('--roster-out', default=None)
    p_rost.add_argument('--auth-out', default=None)

    p_gen = sub.add_parser('gen-genesis')
    p_gen.add_argument('--work-dir', required=True)
    p_gen.add_argument('--export-json', required=True)
    p_gen.add_argument('--out-dir', default=None)
    p_gen.add_argument('--info-out', default=None)
    p_gen.add_argument('--n-fragments', type=int, default=24)
    p_gen.add_argument('--no-router-family', action='store_true')
    p_gen.add_argument('--gdn2-scalar-sync', default='trunk_avg')

    p_home = sub.add_parser('trunk-home')
    p_home.add_argument('--work-dir', required=True)
    p_home.add_argument('--home-index', default='all')
    p_home.add_argument('--home-work-dir', default=None, help='Optional per-host work directory for this trunk home')
    p_home.add_argument('--resume', default='auto', choices=('auto', 'never', 'require'))
    p_home.add_argument('--threads', type=int, default=4)
    p_home.add_argument('--capture-offers-dir', default=None,
                        help='record accepted offers of each home under <dir>/home-<index> (default: off)')
    p_home.add_argument('--capture-offers-max-mb', type=int, default=2048)
    p_home.add_argument('--supervise', action='store_true', default=False,
                        help='a home that exits is started again alone, from its durable state, after a backoff; '
                             'the other homes are never touched (default: one exit ends all)')
    p_home.add_argument('--status-port-timeout-s', type=float, default=180.0,
                        help='seconds every home has to open its status port (default: 180, as before)')
    p_home.add_argument('--status-port-progress-extend-s', type=float, default=0.0,
                        help='a home that is still working at the timeout gets this many seconds more, '
                             'repeatedly, up to --status-port-max-s (default 0: no extension)')
    p_home.add_argument('--status-port-max-s', type=float, default=0.0,
                        help='hard limit of the wait with the extension (default 0: the timeout itself)')
    p_home.add_argument('--duration-s', type=float, default=0.0)
    p_home.add_argument('--production', action='store_true', default=False,
                        help='Require a verified production_launch=True RunObject and enforce full production policy')
    p_home.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False,
                        help='Operator-only switch to restart trunk homes from an older unmarked RunObject carrying proof-only keys (logged loudly on every start; refused with --production)')
    p_home.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_home.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_home.add_argument('--reference-spool', default='', help='Shared spool root for update_guards reference worker (per-home subdir <dir>/home-<idx>)')
    p_rb = sub.add_parser('trunk-rebalance')
    p_rb.add_argument('--work-dir', required=True)
    p_rb.add_argument('--home-map', default='')
    p_rb.add_argument('--active-homes', default='')
    p_rb.add_argument('--epoch', type=int, default=None)
    p_rb.add_argument('--handoff-timeout-s', type=float, default=60.0)
    p_rb.add_argument('--allow-failover-skip-dead', action='store_true')
    p_rb.add_argument('--validator-urls', default='')
    p_rb.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_rb.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_ref = sub.add_parser('refresh-peers')
    p_ref.add_argument('--work-dir', required=True)
    # the manual commands of a production run name the root key pin by a flag, as every role's command does
    p_ref.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_ref.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_are = sub.add_parser('authorize-reentry', help='OPERATOR: authorize the relays to re-enter after a control store stall, with the run\'s operator key (sealed relay_tier_policy.blackout_reentry); the relays may be running; holds no root key')
    p_are.add_argument('--work-dir', required=True)
    p_are.add_argument('--operator-key', required=True, help='File with the operator\'s 32-byte key (raw or 64 hex): the key sealed in legacy_trunk_home.halt_resume_pubkey')
    p_are.add_argument('--etcd-endpoints', default='', help='Comma-separated control store endpoints (default: from the work directory)')
    # the root PUBLIC key pin by a flag, as the other manual commands take it (the same pin the variable gives)
    p_are.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_are.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')

    p_cs = sub.add_parser('canon-server')
    p_cs.add_argument('--work-dir', required=True)
    p_cs.add_argument('--host', default='0.0.0.0')
    p_cs.add_argument('--port', type=int, default=9600)
    p_cs.add_argument('--io-workers', type=int, default=32)
    p_cs.add_argument('--cidx-max-bytes', type=int, default=None)
    p_cs.add_argument('--tls-cert', default=None)
    p_cs.add_argument('--tls-key', default=None)
    p_cs.add_argument('--etcd-endpoints', default=None)
    p_cs.add_argument('--production', action='store_true', default=False)
    p_cs.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False)
    p_cs.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_cs.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')

    p_cr = sub.add_parser('canon-replica')
    p_cr.add_argument('--work-dir', required=True)
    p_cr.add_argument('--upstream-url', required=True)
    p_cr.add_argument('--cache-dir', default=None)
    p_cr.add_argument('--cache-max-bytes', type=int, default=8 << 30)
    p_cr.add_argument('--host', default='0.0.0.0')
    p_cr.add_argument('--port', type=int, default=9601)
    p_cr.add_argument('--io-workers', type=int, default=32)
    p_cr.add_argument('--etcd-endpoints', default=None)
    p_cr.add_argument('--tls-cert', default=None)
    p_cr.add_argument('--tls-key', default=None)
    p_cr.add_argument('--hot-window-blocks', type=int, default=0)
    p_cr.add_argument('--fill-batch-blocks', type=int, default=8)
    p_cr.add_argument('--fill-rate-bps', type=int, default=None)
    p_cr.add_argument('--fill-poll-s', type=float, default=None)
    p_cr.add_argument('--replica-index', type=int, default=0)
    p_cr.add_argument('--replica-count', type=int, default=1)
    p_cr.add_argument('--peer-urls', default=None)
    p_cr.add_argument('--origin-replica', action='store_true')
    p_cr.add_argument('--canon-root', default=None)
    p_cr.add_argument('--manifest', default=None)
    p_cr.add_argument('--max-inflight', type=int, default=None)
    p_cr.add_argument('--auth-cache-ttl-s', type=float, default=None)
    p_cr.add_argument('--auth-stale-grace-s', type=float, default=None)
    p_cr.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_cr.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')


    p_vcs = sub.add_parser('verify-canon-servers')
    p_vcs.add_argument('--work-dir', required=True)
    p_vcs.add_argument('--urls', required=True, help='Comma-separated canon server URLs (origin and replica)')
    p_vcs.add_argument('--timeout-s', type=float, default=30.0)
    p_vcs.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_vcs.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')

    p_cqs = sub.add_parser('canon-quarantine-status')
    p_cqs.add_argument('--work-dir', required=True)

    p_cqr = sub.add_parser('reset-canon-quarantine-halt')
    p_cqr.add_argument('--work-dir', required=True)
    p_cqr.add_argument('--operator', required=True)
    p_cqr.add_argument('--reason', required=True)
    p_cqr.add_argument('--clear-quarantined', action='store_true')

    p_cqa = sub.add_parser('auto-reset-canon-quarantine-halt')
    p_cqa.add_argument('--work-dir', required=True)
    p_cqa.add_argument('--urls', default='', help='Optional comma-separated canon server URLs to probe')
    p_cqa.add_argument('--quarantine-window-ms', type=int, default=None)
    p_cqa.add_argument('--timeout-s', type=float, default=30.0)

    p_ov = sub.add_parser('ownership-validator', help='Run one independent trusted validator process with its own key and host dir')
    p_ov.add_argument('--validator-id', required=True, help='Validator ID sealed in RunObject validator_quorum')
    p_ov.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator key and durable ledger')
    p_ov.add_argument('--seed-file', default='', help='Optional path to this validator 32-byte Ed25519 seed (defaults to <validator-dir>/validator.seed)')
    p_ov.add_argument('--work-dir', default='', help='Optional kit work-dir to read run-object, etcd, and relay endpoints')
    p_ov.add_argument('--run-object', default='', help='Explicit path to signed run-object.cbor')
    p_ov.add_argument('--etcd-endpoints', default='', help='Explicit comma-separated etcd endpoints')
    p_ov.add_argument('--relay-endpoints', default='', help='Explicit comma-separated relay gRPC endpoints')
    p_ov.add_argument('--state-file', default='', help='Optional durable non-equivocation ledger path (defaults to <validator-dir>/validator_state.json)')
    p_ov.add_argument('--poll-s', type=float, default=0.5)
    p_ov.add_argument('--lease-grace-ms', type=int, default=0)
    p_ov.add_argument('--heartbeat-timeout-ms', type=int, default=None)
    p_ov.add_argument('--no-auto-adopt', action='store_true')
    p_ov.add_argument('--no-admit-requests', action='store_true')
    p_ov.add_argument('--once', action='store_true')
    p_ov.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_ov.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')

    p_rv = sub.add_parser(
        'relay-validator',
        help='Run one independent trusted relay-membership validator process with its own single-key dir and TLS (U2/U6)',
    )
    p_rv.add_argument('--validator-id', required=True, help='Validator ID sealed in RunObject validator_quorum')
    p_rv.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator key')
    p_rv.add_argument('--seed-file', default='', help='Optional path to this validator 32-byte Ed25519 seed (defaults to <validator-dir>/<validator-id>.seed or validator.seed)')
    p_rv.add_argument('--work-dir', default='', help='Optional kit work-dir to resolve run-dir, root.pub, etcd_endpoints, and TLS certs')
    p_rv.add_argument('--run-dir', default='', help='Explicit run directory containing run-object.cbor and cluster-genesis.cbor')
    p_rv.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_rv.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_rv.add_argument('--binding-file', default='', help='Explicit CBOR binding file (optional if --run-dir or --work-dir is given)')
    p_rv.add_argument('--etcd-endpoints', default='', help='Comma-separated etcd endpoints for validator own relay view')
    p_rv.add_argument('--listen', required=True, help='host:port to bind gRPC server (uses run-bound TLS when MESH_GRPC_TLS=1)')
    p_rv.add_argument('--min-capacity-slots', type=int, default=16)
    p_rv.add_argument('--max-window-ms', type=int, default=3_600_000)
    p_rv.add_argument('--revoke-authority-pub', action='append', default=[], help='32-byte pubkey path or 64-hex for quorum-policy revoke')
    p_rv.add_argument('--tls-cert', default='')
    p_rv.add_argument('--tls-key', default='')
    p_rv.add_argument('--tls-ca', default='')
    p_rv.add_argument('--admission-http-bind', default='127.0.0.1')
    p_rv.add_argument('--admission-http-port', type=int, default=0, help='Co-host ValidatorSignerHTTPServer in the same single-key validator process')
    p_rv.add_argument('--testing', action='store_true')
    p_rv.add_argument('--production', action='store_true', default=False)
    p_rv.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False)
    p_sr = sub.add_parser('source-reissue', help='Run ONE validator\'s bootstrap source re-issue loop with its own single key (selected by a sealed relay_tier_policy)')
    p_sr.add_argument('--validator-id', required=True, help='Validator ID sealed in RunObject validator_quorum')
    p_sr.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator key')
    p_sr.add_argument('--seed-file', default='', help='Optional path to this validator 32-byte Ed25519 seed (defaults to <validator-dir>/<validator-id>.seed or validator.seed)')
    p_sr.add_argument('--run-dir', required=True, help='Run directory with root.pub, control-service-cert.cbor, run-object.cbor and bootstrap-source.cbor')
    p_sr.add_argument('--out-dir', default='', help='Where <validator-id>.cbor is published (default <run-dir>/bootstrap-source-reissue)')
    p_sr.add_argument('--once', action='store_true')
    p_sr.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_sr.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_iv = sub.add_parser('init-validator', help='Generate ONE validator Ed25519 key in its own isolated host directory (public key exported for finalize)')
    p_iv.add_argument('--validator-id', required=True, help='Validator ID (e.g. val-00)')
    p_iv.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator key')

    p_as = sub.add_parser('admission-signer', help='Run ONE isolated open-admission validator signer process (refuses dir with >1 seed)')
    p_as.add_argument('--validator-id', required=True, help='Validator ID sealed in RunObject open_admission.validators')
    p_as.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator seed')
    p_as.add_argument('--seed-file', default='', help='Optional path to this validator 32-byte Ed25519 seed')
    p_as.add_argument('--work-dir', default='', help='Optional kit work-dir to read run-object and etcd endpoints')
    p_as.add_argument('--run-object', default='', help='Explicit path to signed run-object.cbor')
    p_as.add_argument('--etcd-endpoints', default='', help='Explicit comma-separated etcd endpoints')
    p_as.add_argument('--etcd-cluster-id', default='', help='Optional expected etcd cluster id hex')
    p_as.add_argument('--bind', default='127.0.0.1')
    p_as.add_argument('--port', required=True, type=int)
    p_as.add_argument('--state-file', default='')
    p_as.add_argument('--admit-rate', type=float, default=200.0)
    p_as.add_argument('--admit-burst', type=int, default=400)
    p_as.add_argument('--revoke-rate', type=float, default=100.0)
    p_as.add_argument('--revoke-burst', type=int, default=200)
    p_as.add_argument('--joiner-rate', type=float, default=10.0)
    p_as.add_argument('--joiner-burst', type=int, default=20)
    p_as.add_argument('--pending-join-ttl-ms', type=int, default=60_000)
    p_as.add_argument('--production', action='store_true', default=False)
    p_as.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False)
    p_as.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_as.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_as.add_argument('--tls-ca', default='', help='Run CA; default: the kit work-dir (required when the run seals tls_required)')
    p_as.add_argument('--tls-cert', default='', help="This signer's run CA leaf; default: the one the ceremony issued for --validator-id")
    p_as.add_argument('--tls-key', default='')

    for _name, _help in (
        ('term-floor', "Write ONE validator's term record file, the operator's step (term 0 at genesis; refuses to replace a file)"),
        ('term-signer', "Run ONE validator's trunk term signer (sealed legacy_trunk_home.signed_terms): the term authority is the validators"),
        ('term-status', 'Read the term authority from the control store: signer addresses and the grant of every fragment, each verified'),
    ):
        p_ts = sub.add_parser(_name, help=_help)
        p_ts.add_argument('--work-dir', required=True, help='Kit work-dir (run object, control store endpoints and client certificate)')
        p_ts.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
        p_ts.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
        if _name != 'term-status':
            p_ts.add_argument('--validator-id', required=True, help='Validator ID sealed in RunObject validator_quorum')
            p_ts.add_argument('--validator-dir', required=True, help='Dedicated host directory holding ONLY this validator seed')
            p_ts.add_argument('--seed-file', default='', help='Optional path to this validator 32-byte Ed25519 seed')
            p_ts.add_argument('--state-file', default='', help='The term record file (default <validator-dir>/term_signer/terms.json)')
        if _name == 'term-floor':
            p_ts.add_argument('--term', type=int, required=True, help='0 at genesis; for a validator that lost its file and cannot learn the others\' floors, a term at or above every term that may have been granted')
        if _name == 'term-signer':
            p_ts.add_argument('--bind', default='127.0.0.1')
            p_ts.add_argument('--port', required=True, type=int)
            p_ts.add_argument('--advertise-url', default='', help='The address homes reach this signer at (default http://<bind>:<port>); written to the control store signed with the validator key')
        if _name == 'term-status':
            p_ts.add_argument('--require-all-fragments', action='store_true', help='Exit 1 unless every fragment has a verified grant')
            p_ts.add_argument('--json-out', default='')

    for _name, _help in (
        ('validator-rotate', "The operator's step of a run that seals validator rotation: one validator out, one in, ordered with the operator key and signed by a quorum of the CURRENT validators in their own processes"),
        ('validator-set', 'Read the validator set the control store holds now (the sealed set and every committed link, each verified)'),
    ):
        p_vr = sub.add_parser(_name, help=_help)
        p_vr.add_argument('--work-dir', required=True, help='Kit work-dir (run object, control store endpoints and client certificate)')
        p_vr.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
        p_vr.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
        if _name == 'validator-rotate':
            p_vr.add_argument('--remove', default='', help='Validator id to take out')
            p_vr.add_argument('--add-pubkey-json', default='', help='The <id>.pub.json of the validator to put in (init-validator made it on that validator\'s host)')
            p_vr.add_argument('--validator-url', action='append', default=[], help='Admission signer address of a CURRENT validator (repeat): each is asked for its signature of the step')
            p_vr.add_argument('--operator-seed-file', default='', help="The operator's key file (the run's operator key, legacy_trunk_home.halt_resume_pubkey); needed for everything but --dry-run")
            p_vr.add_argument('--dry-run', action='store_true', default=False)
        else:
            p_vr.add_argument('--json-out', default='')

    p_ckd = sub.add_parser('content-key-deal', help='Deal one epoch content key to the validators through the gateway (sealed transport_security.content_keys); rotation is dealing the next epoch')
    p_ckd.add_argument('--work-dir', required=True, help='Kit work-dir (signed run object, run CA)')
    p_ckd.add_argument('--epoch', required=True, type=int, help='Epoch number to deal (1, then 2, ...); an epoch is dealt once')
    p_ckd.add_argument('--dealer-seed-file', required=True, help='32-byte Ed25519 seed of a dealer sealed in content_key_dealers')
    p_ckd.add_argument('--admission-url', required=True, help='https URL of the admission coordinator (the gateway)')
    p_ckd.add_argument('--root-pub', default='', help='Pinned root public key file (outside the work tree)')
    p_ckd.add_argument('--run-object', default='', help='Explicit path to signed run-object.cbor (default: <work-dir>/run/run-object.cbor)')
    p_ckd.add_argument('--tls-ca', default='', help='Run CA; default: the one in the kit work-dir')

    p_ac = sub.add_parser('admission-coordinator', help='Run stateless open-admission quorum coordinator (holds zero validator keys)')
    p_ac.add_argument('--work-dir', default='', help='Optional kit work-dir to read run-object, capability table, and etcd endpoints')
    p_ac.add_argument('--run-object', default='', help='Explicit path to signed run-object.cbor')
    p_ac.add_argument('--capability-table', default='', help='Optional path to capability-limits.cbor')
    p_ac.add_argument('--etcd-endpoints', default='', help='Explicit comma-separated etcd endpoints')
    p_ac.add_argument('--etcd-cluster-id', default='', help='Optional expected etcd cluster id hex')
    p_ac.add_argument('--state-dir', default='', help='Persistent directory for coordinator open-admission HWM')
    p_ac.add_argument('--coordinator-seed-file', default='', help='Path to 32-byte Ed25519 coordinator seed sealed in RunObject coordinator_pubkeys')
    p_ac.add_argument('--validator-url', action='append', required=True, help='Validator signer HTTP URL (repeatable)')
    p_ac.add_argument('--bind', default='127.0.0.1')
    p_ac.add_argument('--port', required=True, type=int)
    p_ac.add_argument('--admit-rate', type=float, default=50.0)
    p_ac.add_argument('--admit-burst', type=int, default=100)
    p_ac.add_argument('--revoke-rate', type=float, default=100.0)
    p_ac.add_argument('--revoke-burst', type=int, default=200)
    p_ac.add_argument('--pending-join-ttl-ms', type=int, default=60_000)
    p_ac.add_argument('--rpc-timeout-s', type=float, default=2.0)
    p_ac.add_argument('--max-batch-size', type=int, default=32)
    p_ac.add_argument('--no-bootstrap-head', action='store_true')
    p_ac.add_argument('--production', action='store_true', default=False)
    p_ac.add_argument('--allow-legacy-unmarked-run-object', action='store_true', default=False)
    p_ac.add_argument('--root-pub', default='', help='Operator-provisioned path to root.pub strictly outside the work tree')
    p_ac.add_argument('--trust-root-sha256', default='', help='Pinned 64-hex SHA-256 fingerprint of root.pub')
    p_ac.add_argument('--tls-ca', default='', help='Run CA; default: the kit work-dir (required when the run seals tls_required)')
    p_ac.add_argument('--tls-cert', default='', help="The coordinator's server leaf; default: the one the ceremony issued")
    p_ac.add_argument('--tls-key', default='')
    p_ac.add_argument('--tls-client-cert', default='', help="The coordinator's client leaf for the validator signers; default: the ceremony's")
    p_ac.add_argument('--tls-client-key', default='')
    return parser


def _ensure_single_validator_key_dir(validator_dir: Path, seed_file: Path) -> None:
    """Refuse to start if a validator host directory holds more than one validator seed."""
    from ops.launch.fine3.run_ownership_validator import _ensure_single_validator_key_dir as _check

    _check(Path(validator_dir), Path(seed_file))


def _cmd_ownership_validator(args) -> int:
    from ops.launch.fine3 import run_ownership_validator as _rov

    vdir = Path(args.validator_dir).resolve()
    vdir.mkdir(parents=True, exist_ok=True)
    seed_path = Path(args.seed_file).resolve() if args.seed_file else (
        (vdir / f'{args.validator_id}.seed') if (vdir / f'{args.validator_id}.seed').is_file()
        else (vdir / 'validator.seed')
    )
    _ensure_single_validator_key_dir(vdir, seed_path)

    run_object = args.run_object
    etcd_endpoints = args.etcd_endpoints
    relay_endpoints = args.relay_endpoints
    if args.work_dir:
        work = Path(args.work_dir).resolve()
        _propagate_etcd_tls_env_from_work(work)
        if not run_object and (work / 'cluster_info.json').is_file():
            cinfo = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
            run_object = str(Path(cinfo['run_dir']) / 'run-object.cbor')
            if not relay_endpoints:
                relays = cinfo.get('relays') or []
                eps = [
                    str(r.get('backbone_endpoint') or r.get('endpoint') or '').strip()
                    for r in relays
                    if isinstance(r, dict)
                ]
                eps = [e for e in eps if e]
                if not eps and cinfo.get('relay_ip') and cinfo.get('backbone_ports'):
                    rip = str(cinfo['relay_ip']).strip()
                    eps = [f'{rip}:{int(p)}' for p in cinfo['backbone_ports']]
                relay_endpoints = ','.join(eps)
        if not etcd_endpoints and (work / 'etcd_info.json').is_file():
            einfo = json.loads((work / 'etcd_info.json').read_text(encoding='utf-8'))
            etcd_endpoints = ','.join(str(e) for e in (einfo.get('endpoints') or []))
    if not run_object or not etcd_endpoints:
        raise SystemExit('ownership-validator requires --run-object and --etcd-endpoints (or --work-dir)')

    argv = [
        '--validator-id', str(args.validator_id),
        '--validator-dir', str(vdir),
        '--seed-file', str(seed_path),
        '--run-object', str(run_object),
        '--etcd-endpoints', str(etcd_endpoints),
        '--poll-s', str(args.poll_s),
        '--lease-grace-ms', str(args.lease_grace_ms),
    ]
    if relay_endpoints:
        argv += ['--relay-endpoints', str(relay_endpoints)]
    if args.state_file:
        argv += ['--state-file', str(args.state_file)]
    if args.heartbeat_timeout_ms is not None:
        argv += ['--heartbeat-timeout-ms', str(args.heartbeat_timeout_ms)]
    if args.no_auto_adopt:
        argv.append('--no-auto-adopt')
    if args.no_admit_requests:
        argv.append('--no-admit-requests')
    if args.once:
        argv.append('--once')
    if getattr(args, 'root_pub', ''):
        argv += ['--root-pub', str(args.root_pub)]
    if getattr(args, 'trust_root_sha256', ''):
        argv += ['--trust-root-sha256', str(args.trust_root_sha256)]
    return _rov.main(argv)

def _cmd_init_validator(args) -> int:
    from mesh.control import open_admission as _OA
    from mesh.control.open_admission_cli import _write_0600 as _oa_write_0600

    vid = str(args.validator_id).strip()
    if not vid or '/' in vid:
        raise SystemExit(f'invalid --validator-id {vid!r}')
    vdir = Path(args.validator_dir).resolve()
    vdir.mkdir(parents=True, exist_ok=True)
    seed_path = vdir / f'{vid}.seed'
    existing_seeds = [p.resolve() for p in sorted(vdir.glob('*.seed'))]
    if any(p != seed_path.resolve() for p in existing_seeds):
        raise SystemExit(
            f'REFUSED_MULTI_KEY_DIR: {vdir} already contains other validator seed(s): '
            f'{[p.name for p in existing_seeds]}'
        )
    if seed_path.is_file():
        seed = seed_path.read_bytes()
    else:
        seed = os.urandom(32)
        _oa_write_0600(seed_path, seed)
    pub = _OA.public_from_seed(seed)
    pub_path = vdir / f'{vid}.pub'
    pub_json_path = vdir / f'{vid}.pub.json'
    pub_path.write_bytes(pub)
    doc = {'validator_id': vid, 'pubkey': pub.hex()}
    pub_json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({**doc, 'validator_dir': str(vdir), 'pubkey_json': str(pub_json_path)}, sort_keys=True), flush=True)
    return 0


def _propagate_etcd_tls_env_from_work(work_dir: Path | None) -> None:
    """Populate host-local etcd mTLS file paths from cluster_info/prep_info when unset."""
    if work_dir is None:
        return
    work = Path(work_dir).resolve()
    pki_doc = None
    ci_p = work / 'cluster_info.json'
    if ci_p.is_file():
        try:
            ci = json.loads(ci_p.read_text(encoding='utf-8'))
            if isinstance(ci.get('tls_pki'), dict):
                pki_doc = ci['tls_pki']
        except Exception:
            pass
    if pki_doc is None and (work / 'prep_info.json').is_file():
        try:
            pi = json.loads((work / 'prep_info.json').read_text(encoding='utf-8'))
            if isinstance(pi.get('pki'), dict):
                pki_doc = pi['pki']
        except Exception:
            pass
    if not isinstance(pki_doc, dict) or not pki_doc.get('ca_cert_path'):
        return
    cc = pki_doc.get('control_client')
    if isinstance(cc, dict) and cc.get('cert_path') and cc.get('key_path'):
        os.environ.setdefault('MESH_ETCD_TLS_CA', str(pki_doc['ca_cert_path']))
        os.environ.setdefault('MESH_ETCD_TLS_CERT', str(cc['cert_path']))
        os.environ.setdefault('MESH_ETCD_TLS_KEY', str(cc['key_path']))


def _cmd_authorize_reentry(args) -> int:
    """The operator's re-entry after a control store stall (mesh/control/blackout_quorum.py): one record
    signed with the run's operator key, for the committed head as it stands. No relay is stopped."""
    from mesh.control import blackout_quorum as _BQ
    from mesh.control import open_admission_cli as _OAC
    from mesh.control import production_policy as _PP
    from mesh.wire.status import DynError as _DynError

    work = Path(args.work_dir).resolve()
    _propagate_etcd_tls_env_from_work(work)
    run_dir = work / 'run'
    ro = _PP.verify_and_enforce_run_object_file(run_dir / 'run-object.cbor', env=os.environ, where='authorize-reentry',
                                                as_system_exit=True)
    from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls
    _set_sealed_tls(ro)
    root_pub = _PP.resolve_pinned_root_pubkey(run_dir, work_dir=work, env=os.environ)
    if root_pub is None:
        raise SystemExit('REFUSED_MISSING_PINNED_ROOT_KEY: authorize-reentry: the root public key pin is needed to read the '
                         'signed ClusterGenesis (--root-pub, MESH_ROOT_PUBKEY_PATH or MESH_ROOT_PUBKEY_HEX; the PUBLIC key only)')
    genesis = _PP._verify_cluster_genesis_under_root(root_pub, run_dir)
    raw = Path(args.operator_key).read_bytes()
    seed = raw if len(raw) == 32 else bytes.fromhex(raw.decode('ascii').strip())
    eps = [e.strip() for e in str(args.etcd_endpoints or '').split(',') if e.strip()]
    store = _OAC.open_etcd_store(work_dir=(None if eps else work), etcd_endpoints=(eps or None))
    try:
        out = _BQ.authorize_operator(store, ro, operator_seed=seed, etcd_cluster_id=str(genesis['etcd_cluster_id']))
    except _DynError as exc:
        print(f'REFUSED_REENTRY: {exc.status.name}: {exc}', flush=True)
        return 2
    finally:
        store.close()
    print(f'BLACKOUT_REENTRY_AUTHORIZED {json.dumps(out, sort_keys=True)}', flush=True)
    return 0


def attestation_release_dir_of(work_dir) -> str | None:
    """The signed releases the operator placed for the trusted roles of this host
    (``<work>/attestation_releases/<name>/``: the manifest, its signatures, the verify library of THIS
    host's platform, the golden measurements or code identity, and beside the manifest the release's
    ``GUARD_SECRET``), or None when the operator placed none: nothing changes then (releases are read from
    the control store only; no protection-library component can be verified and no library secret is
    released). ONE rule for the admission signers and for the relays."""
    if not work_dir:
        return None
    path = Path(work_dir).resolve() / 'attestation_releases'
    return str(path) if path.is_dir() else None


def relay_attestation_env(work_dir) -> dict:
    """What a relay started by this launcher is given so that a protected learner can RENEW with library
    proofs at it (the relay verifies the proof with the verify library and hands the release's library
    secret to an admitted hardware-class session): the release directory, by the name the relay's
    configuration reads. Empty without the directory."""
    path = attestation_release_dir_of(work_dir)
    return {'MESH_DYN_ATTEST_RELEASE_DIR': path} if path else {}


def _cmd_admission_signer(args) -> int:
    from mesh.control import validator_admission_service as _VAS

    if args.work_dir:
        _propagate_etcd_tls_env_from_work(Path(args.work_dir))

    vdir = Path(args.validator_dir).resolve()
    seed_path = Path(args.seed_file).resolve() if args.seed_file else (
        (vdir / f'{args.validator_id}.seed') if (vdir / f'{args.validator_id}.seed').is_file()
        else (vdir / 'validator.seed')
    )
    _ensure_single_validator_key_dir(vdir, seed_path)
    argv = [
        'signer',
        '--validator-id', str(args.validator_id),
        '--validator-dir', str(vdir),
        '--seed-file', str(seed_path),
        '--bind', str(args.bind),
        '--port', str(args.port),
        '--admit-rate', str(args.admit_rate),
        '--admit-burst', str(args.admit_burst),
        '--revoke-rate', str(args.revoke_rate),
        '--revoke-burst', str(args.revoke_burst),
        '--joiner-rate', str(args.joiner_rate),
        '--joiner-burst', str(args.joiner_burst),
        '--pending-join-ttl-ms', str(args.pending_join_ttl_ms),
    ]
    if args.work_dir:
        argv += ['--work-dir', str(Path(args.work_dir).resolve())]
        # The signed releases the operator placed for this validator (<work>/attestation_releases/<name>/:
        # the manifest, its signatures, the verify library of THIS host's platform, the golden measurements
        # or code identity). Without the directory nothing changes: the signer reads releases from the
        # control store only and cannot verify a protection-library component.
        _att_rel = attestation_release_dir_of(args.work_dir)
        if _att_rel:
            argv += ['--attestation-release-dir', _att_rel]
    if args.run_object:
        argv += ['--run-object', str(Path(args.run_object).resolve())]
    if args.etcd_endpoints:
        argv += ['--etcd-endpoints', str(args.etcd_endpoints)]
    if args.etcd_cluster_id:
        argv += ['--etcd-cluster-id', str(args.etcd_cluster_id)]
    if args.state_file:
        argv += ['--state-file', str(Path(args.state_file).resolve())]
    if bool(getattr(args, 'production', False)):
        argv.append('--production')
    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
        argv.append('--allow-legacy-unmarked-run-object')
    _adm = _admission_tls_from_work(args.work_dir)
    _own = (_adm.get('signers') or {}).get(str(args.validator_id)) if isinstance(_adm.get('signers'), dict) else None
    _own = _own if isinstance(_own, dict) else {}
    for _flag, _val in (
        ('--tls-ca', getattr(args, 'tls_ca', '') or _adm.get('ca') or ''),
        ('--tls-cert', getattr(args, 'tls_cert', '') or _own.get('cert_path') or ''),
        ('--tls-key', getattr(args, 'tls_key', '') or _own.get('key_path') or ''),
    ):
        if _val:
            argv += [_flag, str(Path(str(_val)).resolve())]
    return _VAS.main(argv)


def _term_authority_context(args, cmd: str, *, need_store: bool = True):
    """(verified run object, control store or None) for the term authority commands. The run object is
    verified under the pinned root key (a role without a pin refuses), TLS comes from the sealed
    transport security and the control store's client certificate from the work tree."""
    from mesh.control import production_policy as _PP
    from mesh.runtime import trunk_term_grant as _TG

    work = Path(args.work_dir).resolve()
    if not (str(getattr(args, 'root_pub', '') or '').strip() or str(getattr(args, 'trust_root_sha256', '') or '').strip()):
        raise SystemExit(f'REFUSED_MISSING_PINNED_ROOT_KEY: launch_common:{cmd}: give --root-pub (a file outside the work tree)')
    ro = _PP.verify_and_enforce_run_object_file(
        work / 'run' / 'run-object.cbor',
        root_pub_path=(str(args.root_pub) or None),
        trust_root_sha256=(str(args.trust_root_sha256) or None),
        work_dir=work, env=os.environ, where=f'launch_common:{cmd}', as_system_exit=True,
    )
    if not _TG.enabled(ro):
        raise SystemExit(f'REFUSED_POLICY: launch_common:{cmd}: this run does not seal legacy_trunk_home.signed_terms')
    store = None
    if need_store:
        from mesh.control import open_admission_cli as _OAC
        from mesh.control.client import follow_members_if_sealed
        from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls

        _propagate_etcd_tls_env_from_work(work)
        _set_sealed_tls(ro)
        store = _OAC.open_etcd_store(work_dir=work)
        follow_members_if_sealed(store, ro)
    return ro, store


def _term_signer_paths(args) -> tuple[Path, Path, Path]:
    vdir = Path(args.validator_dir).resolve()
    seed_path = Path(args.seed_file).resolve() if args.seed_file else (
        (vdir / f'{args.validator_id}.seed') if (vdir / f'{args.validator_id}.seed').is_file()
        else (vdir / 'validator.seed')
    )
    _ensure_single_validator_key_dir(vdir, seed_path)
    state = Path(args.state_file).resolve() if args.state_file else vdir / 'term_signer' / 'terms.json'
    return vdir, seed_path, state


def _term_signer_seed(ro: dict, args, seed_path: Path) -> bytes:
    from mesh.control import open_admission as _OA

    seed = seed_path.read_bytes()[:32]
    vmap, _threshold, _policy = _OA.validator_map(dict(ro))
    if vmap.get(str(args.validator_id)) != _OA.public_from_seed(seed):
        raise SystemExit(f'REFUSED_SIGNATURE: {seed_path} is not the key the run seals for validator {args.validator_id}')
    return seed


def _cmd_term_floor(args) -> int:
    """The operator's step: the term record file of ONE validator. A term signer never makes this file
    out of nothing (a validator that forgot what it signed could sign a second home for a term)."""
    from mesh.runtime import trunk_term_grant as _TG

    ro, _store = _term_authority_context(args, 'term-floor', need_store=False)
    _vdir, seed_path, state = _term_signer_paths(args)
    _term_signer_seed(ro, args, seed_path)
    state.parent.mkdir(parents=True, exist_ok=True)
    if state.exists():
        raise SystemExit(f'REFUSED_STATE: {state} exists: a term record file is never replaced '
                         '(a validator that lost it recovers its floors from the others, or is given a NEW file path)')
    _TG.write_operator_floor(str(state), ro, int(args.term))
    print(f'TERM_FLOOR_WRITTEN validator={args.validator_id} term={int(args.term)} state={state}', flush=True)
    return 0


def _cmd_term_signer(args) -> int:
    """One validator's part of the term authority, as a process: its one seed, its durable record, a
    bounded listener, and its address written to the control store signed with its key (homes are
    given no validator address). Started without a record file it is RECOVERING: it signs nothing
    until it holds the signed floors of enough other validators (that is how a signer replaced on
    another host, without the old host's disk, comes back)."""
    import signal as _signal
    import threading as _threading

    from mesh.runtime import trunk_term_grant as _TG

    ro, store = _term_authority_context(args, 'term-signer')
    _vdir, seed_path, state = _term_signer_paths(args)
    seed = _term_signer_seed(ro, args, seed_path)
    state.parent.mkdir(parents=True, exist_ok=True)
    had_record = state.exists()
    signer = _TG.TermSigner(ro, validator_id=str(args.validator_id), validator_seed=seed, state_path=str(state), store=store)
    _srv, url = _TG.start_term_signer_http(signer, host=str(args.bind), port=int(args.port))
    advertise = str(args.advertise_url or '').strip() or url
    if '://0.0.0.0' in advertise or '://[::]' in advertise:
        raise SystemExit('REFUSED_ADDRESS: --bind is a wildcard address: give --advertise-url, the address homes reach this signer at')
    signer.announce(advertise)
    print(f'TERM_SIGNER_READY validator={args.validator_id} url={advertise} record_file={"present" if had_record else "ABSENT"} '
          f'recovering={str(bool(signer.recovering)).lower()} state={state}', flush=True)
    stop = _threading.Event()
    for _sig in (_signal.SIGTERM, _signal.SIGINT):
        _signal.signal(_sig, lambda *_a: stop.set())
    was = bool(signer.recovering)
    while not stop.wait(2.0):
        if was:
            # a signer that started without its record asks the other validators until it has their floors
            signer._ready()
            if not signer.recovering:
                was = False
                print(f'TERM_SIGNER_RECOVERED validator={args.validator_id} floors_from_the_other_validators=written state={state}', flush=True)
    return 0


def _cmd_term_status(args) -> int:
    """What the control store holds of the term authority, each row verified against the sealed keys:
    the validators' signed listener addresses and, per fragment, the quorum-signed grant."""
    from mesh.runtime import trunk_term_grant as _TG

    ro, store = _term_authority_context(args, 'term-status')
    vmap, threshold = _TG._validators(ro)
    urls = _TG.read_signer_urls(store, ro)
    n_fragments = int((ro.get('legacy_trunk_home') or {}).get('n_fragments', 24))
    grants, missing, split = {}, [], []
    for f in range(n_fragments):
        cur, _raw, _mod = _TG.read_grant(store, ro, f)
        if _TG.read_split(store, ro, f) is not None:
            split.append(f)
        if cur is None:
            missing.append(f)
        else:
            grants[str(f)] = {'term': int(cur['term']), 'holder_id': int(cur['holder_id']), 'signers': sorted(cur['signers'])}
    doc = {'validators': sorted(vmap), 'threshold': int(threshold),
           'signer_addresses': {v: urls[v][0] for v in sorted(urls)},
           'fragments': n_fragments, 'grants': grants, 'fragments_without_a_grant': missing, 'fragments_stopped_by_a_split': split}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    terms = sorted({g['term'] for g in grants.values()})
    holders = sorted({g['holder_id'] for g in grants.values()})
    print(f'TERM_STATUS validators={len(vmap)} threshold={threshold} signer_addresses={len(urls)} fragments={n_fragments} '
          f'granted={len(grants)} terms={terms} holders={holders} without_grant={missing} split={split}', flush=True)
    if split or (args.require_all_fragments and missing):
        return 1
    return 0


def _validator_set_context(args, cmd: str):
    """(verified run object, control store) for the validator set commands of a run that seals rotation."""
    from mesh.control import open_admission_cli as _OAC
    from mesh.control import production_policy as _PP
    from mesh.control import validator_set as _VS
    from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls

    work = Path(args.work_dir).resolve()
    if not (str(getattr(args, 'root_pub', '') or '').strip() or str(getattr(args, 'trust_root_sha256', '') or '').strip()):
        raise SystemExit(f'REFUSED_MISSING_PINNED_ROOT_KEY: launch_common:{cmd}: give --root-pub (a file outside the work tree)')
    ro = _PP.verify_and_enforce_run_object_file(
        work / 'run' / 'run-object.cbor', root_pub_path=(str(args.root_pub) or None),
        trust_root_sha256=(str(args.trust_root_sha256) or None), work_dir=work, env=os.environ,
        where=f'launch_common:{cmd}', as_system_exit=True)
    if not _VS.enabled(ro):
        raise SystemExit(f'REFUSED_POLICY: launch_common:{cmd}: this run does not seal validator_quorum.rotation: its '
                         'validator keys are fixed for the run')
    _propagate_etcd_tls_env_from_work(work)
    _set_sealed_tls(ro)
    return ro, _OAC.open_etcd_store(work_dir=work)


def _cmd_validator_set(args) -> int:
    from mesh.control import validator_set as _VS

    ro, store = _validator_set_context(args, 'validator-set')
    chain = _VS.Chain(ro)
    chain.extend_many(_VS.read_links(store, ro))
    cur = chain.current
    doc = {'seq': int(cur.seq), 'threshold': int(cur.threshold), 'effective_unix_ms': int(cur.effective_unix_ms),
           'validators': {v: p.hex() for v, p in cur.validators},
           'sealed_validators': sorted(v for v, _p in chain.sets()[0].validators),
           'operator_key': (_VS.run_operator_key(ro) or b'').hex()}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f"VALIDATOR_SET seq={doc['seq']} threshold={doc['threshold']} validators={sorted(doc['validators'])} "
          f"sealed={doc['sealed_validators']}", flush=True)
    return 0


def _cmd_validator_rotate(args) -> int:
    """One validator key out, one in. This command holds NO validator key: it builds the next link of the
    validator set, signs the order with the operator key (the run's one operator key; the root key orders
    nothing), asks the current validators' admission signers for their signatures and commits the link when
    a quorum signed. Every verifier that follows the control store then holds the new set; learners get the
    link from their relays."""
    from mesh.control import validator_set as _VS
    from mesh.wire.status import DynError as _DynError

    ro, store = _validator_set_context(args, 'validator-rotate')
    conflict = _VS.operator_key_conflict(ro)
    if conflict:
        raise SystemExit(f'REFUSED_POLICY: launch_common:validator-rotate: {conflict}')
    add = None
    if args.add_pubkey_json:
        doc = json.loads(Path(args.add_pubkey_json).read_text(encoding='utf-8'))
        add = (str(doc['validator_id']), bytes.fromhex(str(doc['pubkey'])))
    op_seed = None
    if args.operator_seed_file:
        op_seed = Path(args.operator_seed_file).read_bytes()[:32]
    elif not args.dry_run:
        raise SystemExit("REFUSED_SIGNATURE: launch_common:validator-rotate: a rotation is ordered with the operator's key: "
                         '--operator-seed-file (the key sealed as legacy_trunk_home.halt_resume_pubkey)')
    urls = [str(u).rstrip('/') for u in (args.validator_url or ()) if str(u).strip()]
    # The signers of a run that seals TLS answer over the run's TLS only, and under mutual TLS only a caller
    # that shows the admission coordinator's client leaf: this command dials them as the coordinator does,
    # with the leaves the ceremony issued (cluster_info.json, tls_pki.admission). A kit without them: plain HTTP.
    work = Path(args.work_dir).resolve()
    adm = _admission_tls_from_work(work)
    signer_tls = None
    if adm.get('ca') and any(u.startswith('https://') for u in urls):
        from mesh.control import validator_admission_service as _VAS
        cli = adm.get('coordinator_client') if isinstance(adm.get('coordinator_client'), dict) else {}
        signer_tls = _VAS._SignerTLS.build(ca_path=adm['ca'], cert_path=(cli.get('cert_path') or None),
                                           key_path=(cli.get('key_path') or None), run_object=ro)
    try:
        report = _VS.rotate(store, ro, urls, add=add, remove=(args.remove or None), tls_sha256=None,
                            dry_run=bool(args.dry_run), operator_seed=op_seed, signer_tls=signer_tls)
    except _DynError as exc:
        print(f'VALIDATOR_ROTATE_REFUSED {exc.status.name}: {exc}', flush=True)
        return 2
    if add is not None and not args.dry_run:
        report['admission_signer_leaf'] = _issue_admission_leaf_for_new_validator(work, add[0])
    print('VALIDATOR_ROTATED ' + json.dumps(report, sort_keys=True), flush=True)
    return 0


def _issue_admission_leaf_for_new_validator(work: Path, validator_id: str) -> str:
    """A validator put in place by a rotation has no TLS leaf of the ceremony, and its admission signer cannot
    start in a run that seals TLS. Where the run CA's key is on this host (the kit's work directory: a proof
    run; in production the CA key is where the ceremony left it) the leaf is issued here, with the names of the
    other signers' leaves, and written beside them in cluster_info.json. Returns what was done, in one word
    and a reason."""
    try:
        ci_path = work / 'cluster_info.json'
        ci = json.loads(ci_path.read_text(encoding='utf-8'))
        pki = ci.get('tls_pki') if isinstance(ci, dict) else None
        adm = pki.get('admission') if isinstance(pki, dict) else None
        if not (isinstance(adm, dict) and isinstance(adm.get('signers'), dict) and adm['signers']):
            return 'not_needed: this kit has no admission TLS leaves'
        if str(validator_id) in adm['signers']:
            return 'kept: a leaf of this validator exists'
        ca_key = Path(str(pki.get('ca_key_path') or ''))
        if not (pki.get('ca_key_path') and ca_key.is_file()):
            return ('NOT_ISSUED: the run CA key is not on this host; issue a signer leaf for this validator where it '
                    'is, or its admission signer refuses to start (REFUSED_TLS_REQUIRED)')
        from cryptography import x509 as _x509
        from mesh.control.validator_admission_service import signer_cert_name as _signer_cert_name
        from mesh.runtime.backbone.tls import ROLE_ADMISSION_SIGNER, issue_run_cert
        model = next(iter(adm['signers'].values()))
        san = _x509.load_pem_x509_certificate(Path(str(model['cert_path'])).read_bytes()).extensions.get_extension_for_class(
            _x509.SubjectAlternativeName).value
        leaf = issue_run_cert(
            work / 'pki' / 'admission', run_genesis_id=bytes.fromhex(str(pki['run_genesis_id_hex'])),
            ca_cert_path=pki['ca_cert_path'], ca_key_path=str(ca_key), name=_signer_cert_name(str(validator_id)),
            role=ROLE_ADMISSION_SIGNER, san_ips=[str(x) for x in san.get_values_for_type(_x509.IPAddress)],
            san_dns=list(san.get_values_for_type(_x509.DNSName)), is_server=True, is_client=False)
        adm['signers'][str(validator_id)] = leaf
        tmp = ci_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(ci, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, ci_path)
        return 'issued'
    except Exception as exc:  # noqa: BLE001 - the rotation is committed; the leaf is said, not raised
        return f'NOT_ISSUED: {type(exc).__name__}: {exc}'[:300]


def _cmd_admission_coordinator(args) -> int:
    from mesh.control import validator_admission_service as _VAS

    if args.work_dir:
        _propagate_etcd_tls_env_from_work(Path(args.work_dir))

    _adm = _admission_tls_from_work(args.work_dir)
    _srv = _adm.get('coordinator') if isinstance(_adm.get('coordinator'), dict) else {}
    _cli = _adm.get('coordinator_client') if isinstance(_adm.get('coordinator_client'), dict) else {}
    _tls_args = [
        (_flag, str(Path(str(_val)).resolve()))
        for _flag, _val in (
            ('--tls-ca', getattr(args, 'tls_ca', '') or _adm.get('ca') or ''),
            ('--tls-cert', getattr(args, 'tls_cert', '') or _srv.get('cert_path') or ''),
            ('--tls-key', getattr(args, 'tls_key', '') or _srv.get('key_path') or ''),
            ('--tls-client-cert', getattr(args, 'tls_client_cert', '') or _cli.get('cert_path') or ''),
            ('--tls-client-key', getattr(args, 'tls_client_key', '') or _cli.get('key_path') or ''),
        )
        if _val
    ]
    _coord_scheme = 'https' if any(f == '--tls-cert' for f, _ in _tls_args) else 'http'
    argv = [
        'coordinator',
        '--bind', str(args.bind),
        '--port', str(args.port),
        '--admit-rate', str(args.admit_rate),
        '--admit-burst', str(args.admit_burst),
        '--revoke-rate', str(args.revoke_rate),
        '--revoke-burst', str(args.revoke_burst),
        '--pending-join-ttl-ms', str(args.pending_join_ttl_ms),
        '--rpc-timeout-s', str(getattr(args, 'rpc_timeout_s', 2.0)),
        '--max-batch-size', str(getattr(args, 'max_batch_size', 32)),
    ]
    for url in args.validator_url:
        argv += ['--validator-url', str(url)]
    if args.work_dir:
        work_p = Path(args.work_dir).resolve()
        argv += ['--work-dir', str(work_p)]
        try:
            work_p.mkdir(parents=True, exist_ok=True)
            (work_p / 'admission_service.json').write_text(
                json.dumps(
                    {
                        'coordinator_url': f'{_coord_scheme}://{args.bind}:{int(args.port)}',
                        'validator_urls': [str(u).rstrip('/') for u in args.validator_url],
                    },
                    indent=2,
                    sort_keys=True,
                ) + '\n',
                encoding='utf-8',
            )
        except Exception:
            pass
    if args.run_object:
        argv += ['--run-object', str(Path(args.run_object).resolve())]
    if args.capability_table:
        argv += ['--capability-table', str(Path(args.capability_table).resolve())]
    if args.etcd_endpoints:
        argv += ['--etcd-endpoints', str(args.etcd_endpoints)]
    if args.etcd_cluster_id:
        argv += ['--etcd-cluster-id', str(args.etcd_cluster_id)]
    if args.state_dir:
        argv += ['--state-dir', str(Path(args.state_dir).resolve())]
    if getattr(args, 'coordinator_seed_file', ''):
        argv += ['--coordinator-seed-file', str(Path(args.coordinator_seed_file).resolve())]
    if args.no_bootstrap_head:
        argv.append('--no-bootstrap-head')
    if bool(getattr(args, 'production', False)):
        argv.append('--production')
    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
        argv.append('--allow-legacy-unmarked-run-object')
    for _flag, _val in _tls_args:
        argv += [_flag, _val]
    return _VAS.main(argv)


def _cmd_relay_validator(args) -> int:
    from mesh.control import relay_validator_service as _rvs

    vdir = Path(args.validator_dir).resolve()
    vdir.mkdir(parents=True, exist_ok=True)
    seed_path = Path(args.seed_file).resolve() if args.seed_file else (
        (vdir / f'{args.validator_id}.seed') if (vdir / f'{args.validator_id}.seed').is_file()
        else (vdir / 'validator.seed')
    )
    _ensure_single_validator_key_dir(vdir, seed_path)

    run_dir = args.run_dir
    root_pub = args.root_pub
    etcd_endpoints = args.etcd_endpoints
    if args.work_dir:
        work = Path(args.work_dir).resolve()
        _propagate_etcd_tls_env_from_work(work)
        if not run_dir and (work / 'cluster_info.json').is_file():
            cinfo = json.loads((work / 'cluster_info.json').read_text(encoding='utf-8'))
            if cinfo.get('run_dir'):
                run_dir = str(Path(cinfo['run_dir']).resolve())
        if not run_dir and (work / 'run' / 'run-object.cbor').is_file():
            run_dir = str((work / 'run').resolve())
        if not etcd_endpoints and (work / 'etcd_info.json').is_file():
            einfo = json.loads((work / 'etcd_info.json').read_text(encoding='utf-8'))
            etcd_endpoints = ','.join(str(e) for e in (einfo.get('endpoints') or []))

    argv = [
        '--validator-id', str(args.validator_id),
        '--validator-dir', str(vdir),
        '--seed-file', str(seed_path),
        '--listen', str(args.listen),
        '--min-capacity-slots', str(args.min_capacity_slots),
        '--max-window-ms', str(args.max_window_ms),
    ]
    if run_dir:
        argv += ['--run-dir', str(run_dir)]
    if root_pub:
        argv += ['--root-pub', str(root_pub)]
    if getattr(args, 'trust_root_sha256', ''):
        argv += ['--trust-root-sha256', str(args.trust_root_sha256)]
    if args.binding_file:
        argv += ['--binding-file', str(Path(args.binding_file).resolve())]
    if etcd_endpoints:
        argv += ['--etcd-endpoints', str(etcd_endpoints)]
    for rp in (args.revoke_authority_pub or ()):
        argv += ['--revoke-authority-pub', str(rp)]
    if args.tls_cert:
        argv += ['--tls-cert', str(Path(args.tls_cert).resolve())]
    if args.tls_key:
        argv += ['--tls-key', str(Path(args.tls_key).resolve())]
    if args.tls_ca:
        argv += ['--tls-ca', str(Path(args.tls_ca).resolve())]
    if int(getattr(args, 'admission_http_port', 0) or 0) > 0:
        _rv_adm = _admission_tls_from_work(args.work_dir)
        _rv_leaf = (_rv_adm.get('signers') or {}).get(str(args.validator_id)) if isinstance(_rv_adm.get('signers'), dict) else None
        if isinstance(_rv_leaf, dict) and _rv_leaf.get('cert_path') and _rv_leaf.get('key_path'):
            argv += ['--admission-tls-cert', str(_rv_leaf['cert_path']), '--admission-tls-key', str(_rv_leaf['key_path'])]
        argv += ['--admission-http-bind', str(args.admission_http_bind), '--admission-http-port', str(int(args.admission_http_port))]
    if args.testing:
        argv.append('--testing')
    if bool(getattr(args, 'production', False)):
        argv.append('--production')
    if bool(getattr(args, 'allow_legacy_unmarked_run_object', False)):
        argv.append('--allow-legacy-unmarked-run-object')
    return _rvs.main(argv)


_IN_PROCESS_SCRUB_COMMANDS = frozenset({
    'validator-rotate',
    'validator-set',
    'term-floor',
    'term-signer',
    'term-status',
    'admission-signer',
    'admission-coordinator',
    'relay-validator',
    'ownership-validator',
    'canon-server',
    'canon-replica',
    'trunk-rebalance',
    'source-reissue',
})


def _scrub_process_env() -> list[str]:
    """Scrub unsealed governed MESH_*/RELAY_* env vars from the current process environment."""
    from mesh.control import scale_profile as _SP

    kept = _SP.scrub_inherited(os.environ)
    dropped = sorted(k for k in list(os.environ.keys()) if k not in kept)
    for k in dropped:
        os.environ.pop(k, None)
    return dropped


def _enforce_subcommand_policy_and_flags(args: argparse.Namespace) -> None:
    """Verify any RunObject for a launch_common subcommand and enforce POLICY_TABLE CLI flag rows."""
    cmd = str(getattr(args, 'cmd', '') or '')
    if cmd in ('prepare', 'finalize', 'etcd', 'etcd-voter', 'init-validator'):
        return
    from mesh.control import production_policy as _PP

    ro_path: Path | None = None
    work_dir: Path | None = None
    trust_root_pub: bytes | None = None
    if getattr(args, 'run_object', None):
        ro_path = Path(str(args.run_object)).resolve()
    elif getattr(args, 'run_dir', None):
        cand = Path(str(args.run_dir)).resolve() / 'run-object.cbor'
        if cand.is_file():
            ro_path = cand
    if getattr(args, 'work_dir', None):
        work_dir = Path(str(args.work_dir)).resolve()
        if ro_path is None and (work_dir / 'run' / 'run-object.cbor').is_file():
            ro_path = work_dir / 'run' / 'run-object.cbor'
    elif getattr(args, 'trust_dir', None):
        tdir = Path(str(args.trust_dir)).resolve()
        pin_sha = str(
            getattr(args, 'trust_root_sha256', '')
            or os.environ.get('PARALLAX_TRUST_ROOT_SHA256', '')
            or ''
        ).strip().lower()
        t_cg_ver = _PP.peek_cluster_genesis_version(tdir)
        if pin_sha:
            if len(pin_sha) != 64:
                raise SystemExit(
                    f'REFUSED_UNTRUSTED_ROOT_KEY_PIN: launch_common:{cmd}: --trust-root-sha256 must be 64 hex chars'
                )
            rpub_f = tdir / 'root.pub'
            if not rpub_f.is_file():
                raise SystemExit(
                    f'REFUSED_MISSING_PINNED_ROOT_KEY: launch_common:{cmd}: missing {rpub_f}'
                )
            rbytes = rpub_f.read_bytes()
            if len(rbytes) != 32 or hashlib.sha256(rbytes).hexdigest() != pin_sha:
                raise SystemExit(
                    f'REFUSED_UNTRUSTED_ROOT_KEY_PIN: launch_common:{cmd}: {rpub_f} disagrees with pinned trust-root-sha256'
                )
            trust_root_pub = rbytes
        elif t_cg_ver is not None and (t_cg_ver >= 3 or t_cg_ver < 0):
            raise SystemExit(
                f'REFUSED_MISSING_PINNED_ROOT_KEY: launch_common:{cmd}: trust directory {tdir} contains a '
                'version 3 (or invalid) cluster-genesis.cbor; refusing to start learner without pinned '
                '--trust-root-sha256 / PARALLAX_TRUST_ROOT_SHA256 from the join bundle'
            )
        elif (tdir / 'root.pub').is_file():
            trust_root_pub = (tdir / 'root.pub').read_bytes()
        if ro_path is None:
            for cand in (tdir / 'run-object.cbor', tdir.parent / 'run' / 'run-object.cbor'):
                if cand.is_file():
                    ro_path = cand
                    break

    req_prod = bool(getattr(args, 'production', False))
    allow_legacy = bool(getattr(args, 'allow_legacy_unmarked_run_object', False))
    if req_prod and allow_legacy:
        raise SystemExit(
            f'REFUSED_CONFLICTING_FLAGS: launch_common:{cmd}: --allow-legacy-unmarked-run-object '
            'cannot be combined with --production'
        )
    ro: dict[str, Any] | None = None
    if ro_path is not None and ro_path.is_file():
        root_pub: bytes | None = trust_root_pub
        root_pub_path_arg: str | None = None
        trust_pin_arg: str | None = None
        if cmd != 'supervisor':
            if getattr(args, 'root_pub', None):
                root_pub_path_arg = str(args.root_pub)
                root_pub = None
            if getattr(args, 'trust_root_sha256', None):
                trust_pin_arg = str(args.trust_root_sha256)
        ro = _PP.verify_and_enforce_run_object_file(
            ro_path,
            root_pubkey=root_pub,
            root_pub_path=root_pub_path_arg,
            trust_root_sha256=trust_pin_arg,
            work_dir=work_dir,
            env=os.environ,
            require_production=req_prod,
            allow_legacy_unmarked=allow_legacy,
            where=f'launch_common:{cmd}',
            as_system_exit=True,
        )
        # the sub-command's own TLS clients (control store, probes) are under the sealed pq_kex
        from mesh.runtime.backbone import tls as _kex_tls
        _kex_tls.adopt_sealed_pq_kex(ro)
        if allow_legacy:
            _LEGACY_SWITCH_ACCEPTED_RUN_OBJECTS.add(str(ro_path.resolve()))
        if cmd != 'supervisor':
            _resolved_root = _PP.resolve_pinned_root_pubkey(
                ro_path.parent,
                root_pubkey=root_pub,
                root_pub_path=root_pub_path_arg,
                trust_root_sha256=trust_pin_arg,
                work_dir=work_dir,
                env=os.environ,
            )
            if _resolved_root is not None:
                os.environ['MESH_ROOT_PUBKEY_HEX'] = _resolved_root.hex()
            if root_pub_path_arg:
                os.environ['MESH_ROOT_PUBKEY_PATH'] = str(Path(root_pub_path_arg).resolve())
            if trust_pin_arg:
                os.environ['MESH_TRUST_ROOT_SHA256'] = trust_pin_arg.strip().lower()
    elif req_prod:
        raise SystemExit(f'REFUSED_MISSING_RUN_OBJECT: {cmd} --production requires a verified signed run-object.cbor')

    is_prod: bool | None = True if req_prod else None
    if is_prod is None and ro is None and work_dir is not None and (work_dir / 'prep_info.json').is_file():
        try:
            prep_doc = json.loads((work_dir / 'prep_info.json').read_text(encoding='utf-8'))
            if isinstance(prep_doc, dict) and prep_doc.get('production') is True:
                is_prod = True
        except Exception:
            pass
    _PP.enforce_command_flags(
        cmd,
        args,
        ro,
        prefix='flag',
        production=is_prod,
        allow_legacy_unmarked=allow_legacy,
        as_system_exit=True,
    )


def main(argv=None) -> int:
    # `launch_common.py fleet ...`: the operator's commands for a trusted node under attack
    # (ops/launch/fine3/fleet_ops.py: relay admit|retire|move|seat, voter replace, validator rotate,
    # bootstrap publish, status); see RUNBOOK_UNDER_ATTACK.md.
    _argv = list(sys.argv[1:] if argv is None else argv)
    if _argv[:1] == ['fleet']:
        from ops.launch.fine3 import fleet_ops as _fleet_ops
        return int(_fleet_ops.main(_argv[1:]) or 0)
    if argv and argv[0] in ('join_fleet', 'revoke', 'allowlist_attestation'):
        from mesh.control import open_admission_cli
        return open_admission_cli.main(argv)
    if argv is None and len(sys.argv) > 1 and sys.argv[1] in ('join_fleet', 'revoke', 'allowlist_attestation'):
        from mesh.control import open_admission_cli
        return open_admission_cli.main(sys.argv[1:])
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _rv_tls_requested = (
        args.cmd == 'relay-validator'
        and os.environ.get('MESH_GRPC_TLS', '0').strip().lower() in ('1', 'true', 'yes', 'on')
    )
    if args.cmd in _IN_PROCESS_SCRUB_COMMANDS:
        _scrub_process_env()
    if _rv_tls_requested:
        os.environ['MESH_GRPC_TLS'] = '1'
    _enforce_subcommand_policy_and_flags(args)
    if args.cmd == 'etcd':
        return _cmd_etcd(args)
    if args.cmd == 'etcd-voter':
        return _cmd_etcd_voter(args)
    if args.cmd == 'prepare':
        return _cmd_prepare(args)
    if args.cmd == 'finalize':
        return _cmd_finalize(args)
    if args.cmd == 'relays':
        return _cmd_relays(args)
    if args.cmd == 'mint-token':
        return _cmd_mint_token(args)
    if args.cmd == 'handout-reserved':
        return _cmd_handout_reserved(args)
    if args.cmd == 'gen-roster':
        return _cmd_gen_roster(args)
    if args.cmd == 'gen-genesis':
        return _cmd_gen_genesis(args)
    if args.cmd == 'trunk-home':
        return _cmd_trunk_home(args)
    if args.cmd == 'trunk-rebalance':
        return _cmd_trunk_rebalance(args)
    if args.cmd == 'authorize-reentry':
        return _cmd_authorize_reentry(args)
    if args.cmd == 'refresh-peers':
        return _cmd_refresh_peers(args)
    if args.cmd == 'canon-server':
        return _cmd_canon_server(args)
    if args.cmd == 'canon-replica':
        return _cmd_canon_replica(args)
    if args.cmd == 'verify-canon-servers':
        return _cmd_verify_canon_servers(args)
    if args.cmd == 'canon-quarantine-status':
        return _cmd_canon_quarantine_status(args)
    if args.cmd == 'reset-canon-quarantine-halt':
        return _cmd_reset_canon_quarantine_halt(args)
    if args.cmd == 'auto-reset-canon-quarantine-halt':
        return _cmd_auto_reset_canon_quarantine_halt(args)
    if args.cmd == 'ownership-validator':
        return _cmd_ownership_validator(args)
    if args.cmd == 'relay-validator':
        return _cmd_relay_validator(args)
    if args.cmd == 'source-reissue':
        from mesh.discovery import source_reissue as _SR
        _vdir = Path(args.validator_dir).resolve()
        _seed = Path(args.seed_file).resolve() if args.seed_file else (
            (_vdir / f'{args.validator_id}.seed') if (_vdir / f'{args.validator_id}.seed').is_file()
            else (_vdir / 'validator.seed'))
        _ensure_single_validator_key_dir(_vdir, _seed)
        _argv = ['issue', '--validator-id', str(args.validator_id), '--seed-file', str(_seed), '--run-dir', str(args.run_dir)]
        if args.out_dir:
            _argv += ['--out-dir', str(args.out_dir)]
        if args.once:
            _argv.append('--once')
        return _SR.main(_argv)
    if args.cmd == 'init-validator':
        return _cmd_init_validator(args)
    if args.cmd == 'admission-signer':
        return _cmd_admission_signer(args)
    if args.cmd == 'admission-coordinator':
        return _cmd_admission_coordinator(args)
    if args.cmd == 'validator-rotate':
        return _cmd_validator_rotate(args)
    if args.cmd == 'validator-set':
        return _cmd_validator_set(args)
    if args.cmd == 'term-floor':
        return _cmd_term_floor(args)
    if args.cmd == 'term-signer':
        return _cmd_term_signer(args)
    if args.cmd == 'term-status':
        return _cmd_term_status(args)
    if args.cmd == 'content-key-deal':
        from mesh.control import content_key_service as _CKS
        return _CKS.dealer_main(
            work_dir=args.work_dir, epoch=int(args.epoch), dealer_seed_file=args.dealer_seed_file,
            admission_url=str(args.admission_url).rstrip('/'), root_pub=args.root_pub, run_object=args.run_object,
            ca_file=args.tls_ca)
    return _cmd_supervisor(args)


if __name__ == '__main__':
    raise SystemExit(main())
