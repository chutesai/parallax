"""NAS-only tile export and relay-only ingress. No corpus byte disk cache.

The private transport is length-framed canonical CBOR over a plain SSH reverse
forward. HMAC authenticates the delegated relay transport; it grants no training
authority. LiveGrantSource checks the existing G rows before AND after every
read. The public request stays the existing authenticated DynBlob.Get {cid}.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import socket
import socketserver
import stat
import struct
import threading
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.data.grants import RANGE, REQUEST_INDEX, validate_range_binding, validate_range_record
from mesh.data.tiles import require, verify_le_u32_tile
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

MAX_TILE = S.BULK_BYTES
MAX_REQUEST = 4096
CHUNK = 65536
MAX_INFLIGHT = 2
BYTES_PER_SECOND = 4 * 1024 * 1024  # Administrative ceiling, not a measured seal.
REQUEST_MS = 5000


def private_key(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as handle:
        st = os.fstat(handle.fileno())
        require(stat.S_ISREG(st.st_mode) and not st.st_mode & 0o077,
                D.REFUSED_AUTH, 'NAS transport key must be private regular file')
        key = handle.read(33)
    require(len(key) == 32, D.REFUSED_AUTH, 'NAS transport key length')
    return key


def _check(deadline, cancel=None):
    require(time.monotonic() < deadline and not (cancel and cancel.is_set()),
            D.REFUSED_DEADLINE, 'original NAS request deadline')


def _recv(sock, count):
    out = bytearray(count)
    view = memoryview(out)
    while view:
        n = sock.recv_into(view)
        require(n > 0, D.RETRY_UNAVAILABLE, 'NAS truncated frame')
        view = view[n:]
    return bytes(out)


def _mac(key, *parts):
    value = hmac.new(key, digestmod=hashlib.sha256)
    for part in parts:
        value.update(part)
    return value.digest()


class NasTileClient:
    """One private Unix socket, visible inside ds's network namespace too.

    No URLs, redirect, HTTP proxy environment, persistent connection, or cache.
    The socket and secret must never be mounted into a trainer container.
    """
    def __init__(self, socket_path, key, *, manifest, member_table):
        require(Path(socket_path).is_absolute() and len(os.fsencode(socket_path)) < 104,
                D.REFUSED_BINDING, 'NAS reverse socket path')
        require(type(key) is bytes and len(key) == 32, D.REFUSED_AUTH)
        self.socket_path, self.key = str(socket_path), key
        self.manifest, self.table = manifest, member_table
        self._slots = threading.BoundedSemaphore(MAX_INFLIGHT)

    def fetch(self, member, index, *, deadline, cancel=None):
        _check(deadline, cancel)
        require(self._slots.acquire(blocking=False), D.RELAY_BUSY, 'NAS relay buffers occupied')
        sock, done, watcher = None, threading.Event(), None
        try:
            tile = self.manifest.body['tiles'][index]
            require(0 < tile['token_count'] * 4 <= MAX_TILE, D.REFUSED_LIMIT)
            expires = time.time_ns() // 1_000_000 + min(REQUEST_MS, int((deadline-time.monotonic()) * 1000))
            request = dict(v=1, **S.binding_of(self.manifest.body), manifest_cid=self.manifest.cid,
                member_table_cid=self.table.cid, member=member, tile_index=index,
                cid=tile['cid'], token_count=tile['token_count'], expires_unix_ms=expires, nonce=os.urandom(16))
            raw = cbor.encode(request)
            require(len(raw) <= MAX_REQUEST, D.REFUSED_LIMIT)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, CHUNK)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, CHUNK)
            sock.settimeout(min(REQUEST_MS/1000, max(.001, deadline-time.monotonic())))
            def watch():
                while not done.wait(.01):
                    if time.monotonic() >= deadline or (cancel and cancel.is_set()):
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        return
            watcher = threading.Thread(target=watch, name='nas-read-cancel')
            watcher.start()
            sock.connect(self.socket_path)
            sock.sendall(struct.pack('!I', len(raw)) + raw + _mac(self.key, b'request', raw))
            size = struct.unpack('!I', _recv(sock, 4))[0]
            require(0 < size <= MAX_REQUEST, D.REFUSED_LIMIT)
            header_raw = _recv(sock, size)
            header = cbor.decode(header_raw)
            require(type(header) is dict and set(header) == {'status', 'n_bytes', 'nonce'}
                    and header['nonce'] == request['nonce'] and type(header['status']) is int
                    and type(header['n_bytes']) is int and 0 <= header['n_bytes'] <= MAX_TILE,
                    D.REFUSED_BINDING, 'NAS reply framing')
            try:
                status = D(header['status'])
            except ValueError:
                raise DynError(D.RECORD_REJECTED, 'NAS reply status') from None
            require(header['n_bytes'] == (tile['token_count'] * 4 if status == D.OK else 0),
                    D.REFUSED_DIGEST, 'NAS reply tile length')
            payload = _recv(sock, header['n_bytes'])
            require(hmac.compare_digest(_recv(sock, 32), _mac(self.key, b'reply', header_raw, payload)),
                    D.BAD_SIGNATURE, 'NAS reply authentication')
            _check(deadline, cancel)
            require(status == D.OK, status)
            return verify_le_u32_tile(tile, payload, vocab=201216)
        except (OSError, TimeoutError):
            _check(deadline, cancel)
            raise DynError(D.RETRY_UNAVAILABLE, 'NAS transport unavailable') from None
        except DynError:
            _check(deadline, cancel)
            raise
        finally:
            done.set()
            if sock is not None:
                sock.close()
            if watcher is not None:
                watcher.join()
            self._slots.release()


class TileExporter(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """NAS loopback-only server; capped threads, buffers, age, and aggregate rate."""
    daemon_threads = False
    block_on_close = True
    allow_reuse_address = False
    request_queue_size = MAX_INFLIGHT

    def __init__(self, address, *, inventory, key, valid_until_unix_ms, max_skew_ms):
        require(address[0] == '127.0.0.1', D.REFUSED_AUTH, 'NAS exporter must bind loopback')
        require(type(key) is bytes and len(key) == 32, D.REFUSED_AUTH)
        require(type(max_skew_ms) is int and max_skew_ms >= 0,
                D.REFUSED_POLICY, 'NAS exporter requires sealed clock skew')
        require(type(valid_until_unix_ms) is int and valid_until_unix_ms > time.time_ns()//1_000_000,
                D.EXPIRED, 'NAS deployment authorization expired')
        self.inventory, self.key = inventory, key
        self.valid_until_unix_ms = valid_until_unix_ms
        self.max_skew_ms = max_skew_ms
        self._slots = threading.BoundedSemaphore(MAX_INFLIGHT)
        self._rate_lock = threading.Lock()
        self._stopping = threading.Event()
        self._next_send = 0
        super().__init__(address, _TileHandler)

    def get_request(self):
        sock, address = super().get_request()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, CHUNK)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, CHUNK)
        return sock, address

    def process_request(self, request, address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        # Never log requests, auth bytes or corpus contents.
        pass

    def authorized_request(self, raw, tag):
        require(hmac.compare_digest(tag, _mac(self.key, b'request', raw)), D.BAD_SIGNATURE)
        b = cbor.decode(raw)
        require(type(b) is dict and set(b) == {'v', 'run_genesis_id', 'run_id', 'lineage_id',
            'manifest_cid', 'member_table_cid', 'member', 'tile_index', 'cid', 'token_count',
            'expires_unix_ms', 'nonce'} and type(b['v']) is int and b['v'] == 1,
            D.RECORD_REJECTED, 'NAS request fields')
        inv = self.inventory
        require(S.binding_of(b) == S.binding_of(inv.manifest.body)
                and b['manifest_cid'] == inv.manifest.cid and b['member_table_cid'] == inv.table.cid,
                D.WRONG_RUN)
        require(type(b['nonce']) is bytes and len(b['nonce']) == 16
                and type(b['expires_unix_ms']) is int and type(b['member']) is str and bool(b['member'])
                and type(b['tile_index']) is int and b['tile_index'] >= 0 and ids.is_cid(b['cid'])
                and type(b['token_count']) is int and 0 < b['token_count'] * 4 <= MAX_TILE,
                D.RECORD_REJECTED)
        self.fresh(b)
        return b

    def fresh(self, b):
        now = time.time_ns() // 1_000_000
        # Relay and NAS wall clocks may differ by the signed RunObject seal.
        # Skew never raises the deployment's authorized expiry stamp.
        require(now < b['expires_unix_ms'] + self.max_skew_ms
                and b['expires_unix_ms'] <= min(now + REQUEST_MS + self.max_skew_ms,
                                               self.valid_until_unix_ms)
                and not self._stopping.is_set(), D.REFUSED_DEADLINE, 'stale NAS relay request')

    def read(self, b):
        self.fresh(b)
        inv = self.inventory
        raw = inv.read_tile(b['member'], b['tile_index'], b['cid'], b['token_count'])
        self.fresh(b)
        return raw

    def tile(self, raw, tag):
        b = self.authorized_request(raw, tag)
        return b, self.read(b)

    def send(self, sock, raw, *, expires):
        for offset in range(0, len(raw), CHUNK):
            chunk = memoryview(raw)[offset:offset+CHUNK]
            with self._rate_lock:
                send_at = max(time.monotonic(), self._next_send)
                self._next_send = send_at + len(chunk)/BYTES_PER_SECOND
            # A slow socket cannot hold the other worker's scheduling lock.
            # Each worker reserves at most one chunk; late sends can therefore
            # bunch at most MAX_INFLIGHT * CHUNK bytes, never unbounded credit.
            require(not self._stopping.wait(max(0, send_at-time.monotonic())), D.RETRY_UNAVAILABLE)
            require(time.time_ns()//1_000_000 < expires, D.REFUSED_DEADLINE)
            sock.sendall(chunk)

    def server_close(self):
        self._stopping.set()
        super().server_close()


class _TileHandler(socketserver.BaseRequestHandler):
    def handle(self):
        # A per-recv timeout alone can be refreshed by a trickling caller.
        # Bound the entire connection, including framing before authentication.
        def expire():
            try:
                self.request.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        timer = threading.Timer(REQUEST_MS/1000, expire)
        timer.name = 'nas-request-expiry'
        timer.start()
        try:
            self._handle()
        finally:
            timer.cancel()
            timer.join()

    def _handle(self):
        sock, server = self.request, self.server
        sock.settimeout(REQUEST_MS/1000)
        size = struct.unpack('!I', _recv(sock, 4))[0]
        require(0 < size <= MAX_REQUEST, D.REFUSED_LIMIT)
        raw, tag = _recv(sock, size), _recv(sock, 32)
        # All auth/closed-shape checks precede the reply path and filesystem.
        # Invalid framing/fields and invalid MACs both close without a frame.
        b = server.authorized_request(raw, tag)
        payload, status = b'', D.OK
        try:
            payload = server.read(b)
        except DynError as exc:
            status = exc.status
        header = cbor.encode(dict(status=int(status), n_bytes=len(payload), nonce=b.get('nonce', b'')))
        sock.sendall(struct.pack('!I', len(header)) + header)
        server.send(sock, payload, expires=b.get('expires_unix_ms', 0))
        sock.sendall(_mac(server.key, b'reply', header, payload))


class LiveGrantSource:
    """Read-only G source. No election, mutations, saved-grant authorization or cache.

    Existing request-index bounds candidate ranges to at most eight. Every live
    row, auth lease, pterm and fence is read in one linearizable snapshot. Repeat
    after NAS delivery, discarding bytes on revocation/retirement or cancellation.
    """
    def __init__(self, *, store, run_object, manifest, member_table, upstream, assert_relay):
        member_table.bind(manifest, run_object, seq_len=run_object.get('model', {}).get('sequence_length'))
        self.store, self.ro, self.manifest, self.table = store, run_object, manifest, member_table
        self.upstream, self.assert_relay = upstream, assert_relay
        self.partition = S.Partition(run_object['run_id'], 'grants')
        self.cids = frozenset(tile['cid'] for tile in manifest.body['tiles'])

    def _select(self, pid, inc, cid, *, selected=None):
        key = S.rest('request-index', pid, inc)
        index_row, _ = self.store.get(self.partition.key(key))
        require(index_row is not None, D.REFUSED_AUTH, 'no current issued grant')
        index = REQUEST_INDEX.decode(index_row.value)
        candidates = [reply['range'] for reply in index['replies']]
        keys = ['lineage', key, S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc)]
        keys += [S.rest('range', g['range_id']) for g in candidates]
        r = T.read(self.store, self.partition, keys)
        require(r.get(key) is not None and r.get(key).value == index_row.value,
                D.RETRY_UNAVAILABLE, 'grant window changed')
        require(r.get('lineage') is not None
                and r.get('lineage').value == S.LINEAGE_BINDING.encode(dict(v=1, **S.binding_of(self.ro))), D.WRONG_RUN)
        auth, pt = r.decoded(S.rest('auth', pid, inc), M.AUTH_KEY), r.decoded(S.rest('pterm', pid), M.PARTICIPANT_TERM)
        live_auth = r.get(S.rest('auth', pid, inc))
        require(auth is not None and pt is not None and r.get(S.rest('fence', pid, inc)) is None
                and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live')
                and (auth['participant_id'], auth['incarnation'], auth['participant_term']) == (pid, inc, pt['participant_term'])
                and live_auth.lease == int(auth['lease_id']) and live_auth.lease > 0,
                D.REFUSED_AUTH, 'grant auth expired, fenced or superseded')
        require(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant', D.REFUSED_ROLE)
        for original in candidates:
            grant = r.decoded(S.rest('range', original['range_id']), RANGE)
            if grant is None:
                continue  # Retained receipts alone never authorize corpus reads.
            validate_range_record(grant)
            validate_range_binding(grant, self.ro)
            require(grant['visit_interval']['tile_end'] - grant['visit_interval']['tile_start']
                    <= self.ro['max_parts_per_range'] and grant['token_count'] <= self.ro['max_range_tokens'],
                    D.REFUSED_LIMIT, 'grant read extent')
            require((grant['participant_id'], grant['incarnation']) == (pid, inc)
                    and all(grant[k] == original[k] for k in ('range_id', 'visit_interval', 'tile_parts_cid',
                        'part_count', 'token_count', 'request_seq', 'issued_clock', 'clock_seq')),
                    D.REFUSED_BINDING, 'live grant differs from original issue')
            parts = self.manifest.parts(grant['visit_interval'])
            require(len(parts) == grant['part_count'] <= self.ro['max_parts_per_range']
                    and sum(p['tokens'] for p in parts) == grant['token_count'] <= self.ro['max_range_tokens']
                    and ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'], D.REFUSED_DIGEST)
            for part in parts:
                visit = part['tile_index']
                index = visit % len(self.manifest.body['tiles'])
                member = next(m for m in self.table.body['members'] if m['tile_start'] <= index < m['tile_end'])
                indices = [index]
                # C-RC2-26 lookahead only at the end of a granted tile, within
                # this same sealed member, never an extra member or raw range.
                if part['tile_part'] + 1 == self.manifest.tile(visit)['part_count'] and index+1 < member['tile_end']:
                    indices.append(index+1)
                for tile_index in indices:
                    choice = (grant['range_id'], member['name'], tile_index)
                    if self.manifest.body['tiles'][tile_index]['cid'] == cid and (selected is None or selected == choice):
                        return choice
        raise DynError(D.REFUSED_AUTH, 'tile outside live grant/member or range retired')

    def read(self, cid, *, participant_id, incarnation, deadline, cancel=None):
        require(ids.is_hex64(participant_id) and type(incarnation) is int and incarnation > 0,
                D.REFUSED_AUTH, 'original authenticated trainer identity required')
        _check(deadline, cancel)
        self.assert_relay()
        require(cid in self.cids, D.REFUSED_BINDING, 'tile outside signed corpus')
        selected = self._select(participant_id, incarnation, cid)
        _, member, index = selected
        raw = self.upstream.fetch(member, index, deadline=deadline, cancel=cancel)
        _check(deadline, cancel)
        self.assert_relay()
        self._select(participant_id, incarnation, cid, selected=selected)
        _check(deadline, cancel)
        return verify_le_u32_tile(self.manifest.body['tiles'][index], raw, vocab=201216)
