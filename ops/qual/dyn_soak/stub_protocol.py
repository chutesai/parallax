"""STUB — replaced by Stage 1 packages X/Y/A/B. Bounded NDJSON, no libp2p/Noise."""
import asyncio
import json
import socket
from .keys import canonical

MAX_LINE = 1024 * 1024
OK = 'OK'
BAD_REQUEST = 'BAD_REQUEST'
BAD_SIGNATURE = 'BAD_SIGNATURE'
BAD_TOKEN = 'BAD_TOKEN'
NOT_MEMBER = 'NOT_MEMBER'
STALE_INCARNATION = 'STALE_INCARNATION'
STALE_SEQUENCE = 'STALE_SEQUENCE'
OVERLOADED = 'OVERLOADED'
CONTROL_UNAVAILABLE = 'CONTROL_UNAVAILABLE'
VERSION_MISMATCH = 'VERSION_MISMATCH'
CODES = frozenset((OK, BAD_REQUEST, BAD_SIGNATURE, BAD_TOKEN, NOT_MEMBER, STALE_INCARNATION,
                   STALE_SEQUENCE, OVERLOADED, CONTROL_UNAVAILABLE, VERSION_MISMATCH))


def encode(message):
    raw = canonical(message) + b'\n'
    if len(raw) > MAX_LINE:
        raise ValueError('line exceeds 1 MiB')
    return raw


def decode(raw):
    if len(raw) > MAX_LINE or not raw.endswith(b'\n'):
        raise ValueError('invalid framing')
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError('message must be an object')
    return obj


def check_reply(reply, ident):
    if reply.get('v') != 1 or reply.get('id') != ident or reply.get('code') not in CODES or type(reply.get('ok')) is not bool:
        raise ValueError('invalid reply')
    return reply


class StubClient:
    def __init__(self, host, port, timeout=5.0):
        self.host, self.port, self.timeout = host, int(port), timeout
        self._socket = self._file = None
        self._id = 0

    def call(self, op, **fields):
        if self._socket is None:
            self._socket = socket.create_connection((self.host, self.port), self.timeout)
            self._file = self._socket.makefile('rb')
        self._id += 1
        try:
            self._socket.sendall(encode({**fields, 'v': 1, 'op': op, 'id': self._id}))
            return check_reply(decode(self._file.readline(MAX_LINE + 1)), self._id)
        except Exception:
            self.close()
            raise

    def close(self):
        if self._file:
            self._file.close()
        if self._socket:
            self._socket.close()
        self._socket = self._file = None


class AsyncStubClient:
    def __init__(self, host, port, timeout=5.0):
        self.host, self.port, self.timeout = host, int(port), timeout
        self._reader = self._writer = None
        self._id = 0
        self._lock = asyncio.Lock()

    async def connect(self):
        if self._writer is None:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port, limit=MAX_LINE), self.timeout)
        return self

    async def call(self, op, **fields):
        async with self._lock:
            try:
                await self.connect()
                self._id += 1
                self._writer.write(encode({**fields, 'v': 1, 'op': op, 'id': self._id}))
                await asyncio.wait_for(self._writer.drain(), self.timeout)
                raw = await asyncio.wait_for(self._reader.readline(), self.timeout)
                return check_reply(decode(raw), self._id)
            except Exception:
                await self.close()
                raise

    async def close(self):
        if self._writer:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except (OSError, ConnectionError):
                pass
        self._reader = self._writer = None


def split_addr(addr):
    host, port = addr.rsplit(':', 1)
    return host.strip('[]'), int(port)


def preferred_addr(record, backend_network_id=None):
    """Relay-only path selection; trainers use public_addrs exclusively."""
    if backend_network_id:
        for item in record.get('backend_addrs', []):
            if item['backend_network_id'] == backend_network_id:
                return item['addr']
    return record['public_addrs'][0]
