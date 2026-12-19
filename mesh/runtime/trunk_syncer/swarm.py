"""Peer-assisted fetch of published, content-addressed blobs (sealed
``legacy_trunk_home.trunk_swarm``; TRUNK_SWARM.md).

What is moved this way is PUBLIC and already signed: a published trunk version
is a blob whose content id is in the home-signed record. A learner may
therefore take the BYTES from anybody and check them: a peer can fail to
deliver, it cannot change what is installed.

Three roles, one wire protocol (a request and an answer per TCP connection, a
4-byte length and a JSON header each, the answer followed by its payload):

* a SEED runs on a trusted relay host. It holds the blobs its relay holds,
  cuts each into chunks, signs the list of chunk digests, answers "who holds
  this blob" (the tracker), and serves chunks under an egress budget: each
  chunk of a blob at most ``seed_copies`` times, except to a learner whose
  deadline has passed (``force``), which is always served and counted apart.
* every LEARNER runs a node that serves the chunks it holds to other learners
  and fetches what it needs from them first.
* nothing else is trusted: the chunk list is checked against the sealed seed
  keys, every chunk against the list, the whole blob against the content id
  the caller took from the signed record.

Bounded harm from a hostile peer: a chunk that fails its digest bans the peer
for this node for good and costs the bytes of that chunk; a peer that does not
answer within ``chunk_timeout_ms`` is banned for ``ban_s`` after
``strikes_to_ban`` such requests; whatever is still missing at
``peer_deadline_ms`` is taken from the seed. A learner that reaches no peer at
all (or only hostile ones) gets everything from the seed, and when the seed is
unreachable the caller falls back to the relay RPC as before.

Fairness between learners (simple, local): a node serves at most
``upload_slots`` requests at once and ``peer_rate_chunks_s`` chunks per second
to one requester; while more than half of its slots are busy it refuses a
requester that has taken more than ``free_chunks`` chunks beyond what it gave.

Not here (see TRUNK_SWARM.md): transport security and peer identity (the
production transport is the node's p2p sidecar; this prototype uses plain TCP
and takes the requester's node id on trust), NAT traversal, authenticated
announces.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import socketserver
import struct
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "ChunkList", "SwarmConfig", "SwarmError", "SwarmIdentity", "SwarmNode", "SwarmSeed", "FetchResult",
    "chunk_list_of", "cid_of", "config_from_sealed", "sign_chunk_list", "validate_sealed", "verify_chunk_list",
]

_MAGIC = b"MTSW1"
_SIGN_DOMAIN = b"mesh-trunk-swarm-chunk-list-v1\x00"
_MAX_HEADER = 1 << 20
_MAX_PAYLOAD = 64 << 20


class SwarmError(RuntimeError):
    pass


def cid_of(payload: bytes) -> str:
    """The relay store's content id (``BlobStore.cid_of``)."""
    return "b2:" + hashlib.blake2b(payload, digest_size=32).hexdigest()


def _digest(payload: bytes) -> bytes:
    return hashlib.blake2b(payload, digest_size=32).digest()


# --------------------------------------------------------------------------
# sealed configuration
# --------------------------------------------------------------------------

_INT_KEYS: dict[str, tuple[int, int]] = {
    "v": (1, 1),
    "chunk_bytes": (64, 4 << 20),
    "peer_deadline_ms": (50, 600_000),
    "seed_wait_ms": (0, 600_000),
    "chunk_timeout_ms": (20, 120_000),
    "max_parallel": (1, 32),
    "max_peers": (1, 256),
    "seed_copies": (0, 64),
    "seed_refill_after": (0, 4096),
    "upload_slots": (1, 256),
    "free_chunks": (0, 1 << 20),
    "peer_rate_chunks_s": (1, 1 << 20),
    "strikes_to_ban": (1, 16),
    "ban_s": (1, 86_400),
    "hold_blobs": (1, 4096),
    "node_hold_blobs": (0, 4096),              # how many blobs a LEARNER's node holds; 0 = hold_blobs (the seeds' limit)
    # how a request that got no answer counts against its peer (section "false bans"):
    #   1 = every such request is a strike, strikes_to_ban of them ban the peer for ban_s (the first policy)
    #   2 = the deadline of a peer follows the latency seen from it, a strike fades, one event never bans,
    #       a delivery clears the peer, and strikes are not counted while most requests fail
    "ban_policy": (1, 2),
    "chunk_timeout_max_ms": (0, 600_000),      # policy 2: the longest a peer's deadline may grow; 0 = peer_deadline_ms
    "strike_decay_s": (1, 86_400),             # policy 2: a strike halves in this many seconds
    # 1 = every request names its sender with a ticket a seed issued to an ADMITTED learner key and is
    # signed with that key; the tracker lists only such senders. 0 = ids are taken on trust (the prototype).
    "auth": (0, 1),
    "ticket_ttl_s": (30, 86_400),
    "clock_skew_s": (1, 3600),
    # how the nodes talk (TRUNK_SWARM.md section 18): 1 = a connection, a thread and a signature per request,
    # the tracker asked per blob (the first design, kept as it was measured); 2 = a bounded set of neighbours
    # on persistent connections, announced holdings, first holders by hash, a busy answer, no ban for slowness
    "wire": (1, 2),
    "neighbours": (2, 64),                     # wire 2: connections a node dials and keeps
    "max_inbound": (0, 256),                   # wire 2: connections a node accepts; 0 = twice ``neighbours``
    "first_holders": (0, 64),                  # wire 2: nodes per seed that take a new blob from the seed at once; 0 = twice ``seed_copies``
    # wire 2: 1 = a blob is fetched in the background as soon as a neighbour announces it (and by its first
    # holders as soon as the seed says it holds it), so that it is already there when the learner asks
    "prefetch": (0, 1),
}
_DEFAULTS: dict[str, int] = {
    "chunk_bytes": 1 << 20, "peer_deadline_ms": 4000, "seed_wait_ms": 1000, "chunk_timeout_ms": 1500, "max_parallel": 4, "max_peers": 24,
    "seed_copies": 2, "seed_refill_after": 0, "upload_slots": 4, "free_chunks": 8, "peer_rate_chunks_s": 64, "strikes_to_ban": 1, "ban_s": 60,
    "hold_blobs": 96, "ban_policy": 2, "chunk_timeout_max_ms": 0, "strike_decay_s": 30, "node_hold_blobs": 0,
    "auth": 0, "ticket_ttl_s": 600, "clock_skew_s": 120,
    "wire": 1, "neighbours": 8, "max_inbound": 0, "first_holders": 0, "prefetch": 0,
}


def validate_sealed(value: Any) -> None:
    """Refuse a malformed sealed ``trunk_swarm`` value (ValueError). Called by the run-object
    validator; every key but ``v`` and ``seed_keys`` is optional."""
    if not isinstance(value, dict):
        raise ValueError("trunk_swarm must be a map")
    unknown = sorted(set(value) - set(_INT_KEYS) - {"seed_keys"})
    if unknown:
        raise ValueError(f"trunk_swarm has unknown keys {unknown}")
    if value.get("v") != 1:
        raise ValueError("trunk_swarm.v must be 1")
    for key, raw in value.items():
        if key == "seed_keys":
            continue
        lo, hi = _INT_KEYS[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or not lo <= raw <= hi:
            raise ValueError(f"trunk_swarm.{key} must be an integer in {lo}..{hi}")
    keys = value.get("seed_keys")
    if not isinstance(keys, list) or not keys or len(keys) > 64:
        raise ValueError("trunk_swarm.seed_keys must be a list of 1 to 64 public keys")
    for k in keys:
        if not isinstance(k, str) or len(k) != 64:
            raise ValueError("trunk_swarm.seed_keys entries must be 32-byte keys in hex")
        try:
            bytes.fromhex(k)
        except ValueError as exc:
            raise ValueError("trunk_swarm.seed_keys entries must be 32-byte keys in hex") from exc


@dataclass(frozen=True)
class SwarmConfig:
    chunk_bytes: int = _DEFAULTS["chunk_bytes"]
    peer_deadline_ms: int = _DEFAULTS["peer_deadline_ms"]
    seed_wait_ms: int = _DEFAULTS["seed_wait_ms"]      # how long to wait for a seed that does not hold the blob yet
    chunk_timeout_ms: int = _DEFAULTS["chunk_timeout_ms"]
    max_parallel: int = _DEFAULTS["max_parallel"]
    max_peers: int = _DEFAULTS["max_peers"]
    seed_copies: int = _DEFAULTS["seed_copies"]
    # a chunk whose budget is spent is served once more when this many different learners were refused it
    # (the copies went to peers that do not pass them on); 0 = never
    seed_refill_after: int = _DEFAULTS["seed_refill_after"]
    upload_slots: int = _DEFAULTS["upload_slots"]
    free_chunks: int = _DEFAULTS["free_chunks"]
    peer_rate_chunks_s: int = _DEFAULTS["peer_rate_chunks_s"]
    strikes_to_ban: int = _DEFAULTS["strikes_to_ban"]
    ban_s: int = _DEFAULTS["ban_s"]
    hold_blobs: int = _DEFAULTS["hold_blobs"]
    node_hold_blobs: int = _DEFAULTS["node_hold_blobs"]
    ban_policy: int = _DEFAULTS["ban_policy"]
    chunk_timeout_max_ms: int = _DEFAULTS["chunk_timeout_max_ms"]
    strike_decay_s: int = _DEFAULTS["strike_decay_s"]
    auth: int = _DEFAULTS["auth"]
    ticket_ttl_s: int = _DEFAULTS["ticket_ttl_s"]
    clock_skew_s: int = _DEFAULTS["clock_skew_s"]
    wire: int = _DEFAULTS["wire"]
    neighbours: int = _DEFAULTS["neighbours"]
    max_inbound: int = _DEFAULTS["max_inbound"]
    first_holders: int = _DEFAULTS["first_holders"]
    prefetch: int = _DEFAULTS["prefetch"]
    seed_keys: tuple[bytes, ...] = ()


def config_from_sealed(value: Any) -> SwarmConfig | None:
    """The configuration a sealed ``trunk_swarm`` value selects; None when the key is absent."""
    if value is None:
        return None
    validate_sealed(value)
    kw = {k: int(value[k]) for k in _DEFAULTS if k in value}
    return SwarmConfig(seed_keys=tuple(bytes.fromhex(k) for k in value["seed_keys"]), **kw)


def node_class(cfg: "SwarmConfig") -> type:
    """The learner's node for the sealed ``wire``."""
    if cfg.wire == 2:
        from mesh.runtime.trunk_syncer.swarm2 import MeshNode
        return MeshNode
    return SwarmNode


def seed_class(cfg: "SwarmConfig") -> type:
    """The seed for the sealed ``wire``."""
    if cfg.wire == 2:
        from mesh.runtime.trunk_syncer.swarm2 import MeshSeed
        return MeshSeed
    return SwarmSeed


# --------------------------------------------------------------------------
# the signed chunk list
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkList:
    cid: str
    total: int
    chunk_bytes: int
    digests: tuple[bytes, ...]

    @property
    def n(self) -> int:
        return len(self.digests)

    def chunk_len(self, i: int) -> int:
        if not 0 <= i < self.n:
            raise IndexError(i)
        return min(self.chunk_bytes, self.total - i * self.chunk_bytes)

    def body(self) -> bytes:
        cid_b = self.cid.encode("ascii")
        return b"".join([_MAGIC, struct.pack(">H", len(cid_b)), cid_b,
                         struct.pack(">QII", self.total, self.chunk_bytes, self.n), *self.digests])

    @classmethod
    def from_body(cls, body: bytes) -> "ChunkList":
        try:
            if body[:5] != _MAGIC:
                raise ValueError("magic")
            (ln,) = struct.unpack(">H", body[5:7])
            cid = body[7:7 + ln].decode("ascii")
            total, chunk_bytes, n = struct.unpack(">QII", body[7 + ln:7 + ln + 16])
            rest = body[7 + ln + 16:]
            if chunk_bytes < 1 or len(rest) != 32 * n or n != (total + chunk_bytes - 1) // chunk_bytes or total < 1:
                raise ValueError("geometry")
        except (ValueError, struct.error, UnicodeDecodeError) as exc:
            raise SwarmError(f"malformed chunk list: {exc}") from exc
        return cls(cid=cid, total=int(total), chunk_bytes=int(chunk_bytes),
                   digests=tuple(rest[32 * i:32 * i + 32] for i in range(n)))


def chunk_list_of(blob: bytes, chunk_bytes: int, *, cid: str | None = None) -> ChunkList:
    if not blob:
        raise SwarmError("an empty blob has no chunk list")
    cb = int(chunk_bytes)
    return ChunkList(cid=cid or cid_of(blob), total=len(blob), chunk_bytes=cb,
                     digests=tuple(_digest(blob[i:i + cb]) for i in range(0, len(blob), cb)))


def sign_chunk_list(cl: ChunkList, signing_key: Any) -> bytes:
    """``body | 64-byte Ed25519 signature`` (``signing_key``: a ``nacl.signing.SigningKey``)."""
    body = cl.body()
    return body + bytes(signing_key.sign(_SIGN_DOMAIN + body).signature)


def verify_chunk_list(signed: bytes, seed_keys: Sequence[bytes], *, expect_cid: str) -> ChunkList:
    """The chunk list of ``expect_cid`` when one of the sealed seed keys signed it; SwarmError otherwise."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if len(signed) < 64 + 30:
        raise SwarmError("chunk list too short")
    body, sig = bytes(signed[:-64]), bytes(signed[-64:])
    ok = False
    for key in seed_keys:
        try:
            VerifyKey(bytes(key)).verify(_SIGN_DOMAIN + body, sig)
            ok = True
            break
        except (BadSignatureError, ValueError):
            continue
    if not ok:
        raise SwarmError("chunk list is not signed by a sealed seed key")
    cl = ChunkList.from_body(body)
    if cl.cid != str(expect_cid):
        raise SwarmError("chunk list is for another blob")
    return cl


# --------------------------------------------------------------------------
# who is asking (sealed ``auth: 1``)
# --------------------------------------------------------------------------
# A learner proves to a seed (a trusted host) that it holds an ADMITTED node key: it signs a hello with
# that key and the seed checks the key against the run's admission the way its relay does. The seed
# answers with a ticket: its own signature over (run, node id, key, expiry). Every later request, to a
# seed or to another learner, carries the ticket and a signature by the node key over what is asked,
# of whom and when. A node id is derived from the key, so nobody can ask, announce or be listed under
# an id whose key it does not hold, and nobody without an admitted key gets a ticket at all.

_TICKET_DOMAIN = b"mesh-trunk-swarm-ticket-v1\x00"
_HELLO_DOMAIN = b"mesh-trunk-swarm-hello-v1\x00"
_REQUEST_DOMAIN = b"mesh-trunk-swarm-request-v1\x00"


def node_id_of_key(pubkey: bytes) -> int:
    """The node id of a learner key (``trunk_auth.node_id_for_pubkey``)."""
    from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey

    return int(node_id_for_pubkey(bytes(pubkey)))


@dataclass(frozen=True)
class SwarmIdentity:
    """A learner's own key in a run: what its node signs with."""
    run_id: str
    seed: bytes                     # the 32-byte Ed25519 seed of the learner's node key
    participant_id: str = ""
    incarnation: int = 1

    @property
    def pubkey(self) -> bytes:
        from nacl.signing import SigningKey
        return bytes(SigningKey(bytes(self.seed)).verify_key)

    @property
    def node_id(self) -> int:
        return node_id_of_key(self.pubkey)


def _hello_message(run_id: str, node: int, pubkey: bytes, participant_id: str, incarnation: int, ts_ms: int) -> bytes:
    return _HELLO_DOMAIN + json.dumps([str(run_id), int(node), bytes(pubkey).hex(), str(participant_id), int(incarnation),
                                       int(ts_ms)], separators=(",", ":")).encode("utf-8")


def _request_message(run_id: str, node: int, to: str, op: str, cid: str, i: int, addr: str, ts_ms: int,
                     nonce: str = "") -> bytes:
    """What a request's signature covers. ``nonce`` makes two requests for the same thing in the same
    millisecond two different signed requests (a signature seen twice is a replay)."""
    return _REQUEST_DOMAIN + json.dumps([str(run_id), int(node), str(to), str(op), str(cid), int(i), str(addr),
                                         int(ts_ms), str(nonce)], separators=(",", ":")).encode("utf-8")


def make_ticket(signing_key: Any, run_id: str, node: int, pubkey: bytes, expires_ms: int) -> dict:
    body = json.dumps({"exp": int(expires_ms), "node": int(node), "pub": bytes(pubkey).hex(), "run": str(run_id)},
                      sort_keys=True, separators=(",", ":"))
    return {"b": body, "s": bytes(signing_key.sign(_TICKET_DOMAIN + body.encode("utf-8")).signature).hex()}


def verify_ticket(ticket: Any, seed_keys: Sequence[bytes], *, run_id: str, now_ms: int) -> tuple[int, bytes, int]:
    """(node id, node key, expiry) of a ticket a sealed seed key signed for this run and that has not
    expired; SwarmError otherwise."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    try:
        body, sig = str(ticket["b"]), bytes.fromhex(str(ticket["s"]))
        if len(body) > 512 or len(sig) != 64:
            raise ValueError("size")
        doc = json.loads(body)
        node, pub, exp, run = int(doc["node"]), bytes.fromhex(str(doc["pub"])), int(doc["exp"]), str(doc["run"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SwarmError("malformed ticket") from exc
    ok = False
    for key in seed_keys:
        try:
            VerifyKey(bytes(key)).verify(_TICKET_DOMAIN + body.encode("utf-8"), sig)
            ok = True
            break
        except (BadSignatureError, ValueError):
            continue
    if not ok:
        raise SwarmError("ticket is not signed by a sealed seed key")
    if run != str(run_id) or exp <= int(now_ms) or len(pub) != 32 or node != node_id_of_key(pub):
        raise SwarmError("ticket is for another run, has expired or does not match its key")
    return node, pub, exp


# --------------------------------------------------------------------------
# wire
# --------------------------------------------------------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(min(1 << 16, n - len(buf)))
        if not part:
            raise SwarmError("connection closed")
        buf += part
    return bytes(buf)


def _send_msg(sock: socket.socket, header: Mapping[str, Any], payload: bytes = b"") -> int:
    head = json.dumps(dict(header, n=len(payload)), separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(head)) + head + payload)
    return 4 + len(head) + len(payload)


def _recv_msg(sock: socket.socket) -> tuple[dict, bytes]:
    (hl,) = struct.unpack(">I", _recv_exact(sock, 4))
    if hl > _MAX_HEADER:
        raise SwarmError("header too large")
    header = json.loads(_recv_exact(sock, hl).decode("utf-8"))
    n = int(header.get("n", 0))
    if not 0 <= n <= _MAX_PAYLOAD:
        raise SwarmError("payload too large")
    return header, (_recv_exact(sock, n) if n else b"")


class SwarmStats:
    """What a node measured of its own requests: histograms of milliseconds in powers of two (bucket b
    holds values in [2^(b-1), 2^b) ms, bucket 0 everything under 1 ms), high-water marks and counts.
    Measurement only: nothing reads it to decide anything."""

    BUCKETS = 18

    def __init__(self) -> None:
        self.hist: dict[str, list[int]] = {}
        self.high: dict[str, int] = {}
        self.count: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self._level: dict[str, int] = defaultdict(int)

    def t(self, name: str, seconds: float) -> None:
        b = min(self.BUCKETS - 1, max(0, int(seconds * 1000.0)).bit_length())
        with self._lock:
            row = self.hist.get(name)
            if row is None:
                row = self.hist[name] = [0] * self.BUCKETS
            row[b] += 1

    def n(self, name: str, by: int = 1) -> None:
        with self._lock:
            self.count[name] += by

    def top(self, name: str, value: int) -> None:
        with self._lock:
            if value > self.high.get(name, 0):
                self.high[name] = int(value)

    def enter(self, name: str) -> None:
        with self._lock:
            self._level[name] += 1
            if self._level[name] > self.high.get(name, 0):
                self.high[name] = self._level[name]

    def leave(self, name: str) -> None:
        with self._lock:
            self._level[name] -= 1

    def snapshot(self) -> dict:
        with self._lock:
            return {"hist_ms_pow2": {k: list(v) for k, v in sorted(self.hist.items())},
                    "high": dict(sorted(self.high.items())), "count": dict(sorted(self.count.items()))}


def _failure_kind(exc: BaseException) -> str:
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, ConnectionRefusedError):
        return "refused"
    if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
        return "reset"
    if isinstance(exc, SwarmError):
        return "closed"
    return type(exc).__name__


def request(addr: str, header: Mapping[str, Any], *, timeout_s: float, payload: bytes = b"",
            stats: "SwarmStats | None" = None, kind: str = "") -> tuple[dict, bytes, int]:
    """One request to ``host:port``: (answer header, answer payload, bytes received). With ``stats`` the
    request is timed stage by stage and a failure is counted by the stage it died in."""
    host, _, port = str(addr).rpartition(":")
    if stats is None:
        with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            _send_msg(sock, header, payload)
            head, body = _recv_msg(sock)
        return head, body, len(body)
    stage = "connect"
    t0 = time.monotonic()
    # measurement only (not signed, never trusted): when this request began on the requester's clock and
    # how long the requester will wait, so the serving node can say WHERE a request it answered too late was
    header = dict(header, tq=time.time(), dl=float(timeout_s))
    stats.enter(f"cli_open_{kind}")
    stats.n(f"cli_{kind}_requests")
    stats.n(f"cli_{kind}_connections")
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
            t1 = time.monotonic()
            stats.t(f"cli_{kind}_connect", t1 - t0)
            sock.settimeout(timeout_s)
            stage = "send"
            _send_msg(sock, header, payload)
            stage = "answer"
            head, body = _recv_msg(sock)
            stats.t(f"cli_{kind}_answer_after_send", time.monotonic() - t1)
    except Exception as exc:
        stats.n(f"cli_{kind}_failed_{stage}_{_failure_kind(exc)}")
        stats.t(f"cli_{kind}_failed_after", time.monotonic() - t0)
        raise
    finally:
        stats.leave(f"cli_open_{kind}")
    stats.t(f"cli_{kind}_total", time.monotonic() - t0)
    return head, body, len(body)


def _listen_queue(sock: socket.socket) -> int:
    """Connections the kernel has completed that this listener has not accepted yet (Linux; -1 elsewhere)."""
    try:
        info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 32)
        return int(struct.unpack_from("I", info, 24)[0])
    except (OSError, AttributeError, struct.error):
        return -1


def _fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


# --------------------------------------------------------------------------
# what a node holds
# --------------------------------------------------------------------------

class _FileChunks:
    """The chunks of a blob kept in a file instead of in memory (a large blob: the initial model state
    a joiner downloads). Looks like the list ``_Held.chunks`` is: ``[i]`` is the chunk or None,
    ``[i] = data`` stores it, iterating yields None for a missing chunk and True for one present."""

    def __init__(self, path: str, cl: ChunkList, *, complete: bool) -> None:
        self.path, self._cl = str(path), cl
        self._present = bytearray(b"\x01" * cl.n if complete else cl.n)
        if complete:
            self._fd = os.open(self.path, os.O_RDONLY)
            if os.fstat(self._fd).st_size != cl.total:
                os.close(self._fd)
                raise SwarmError("the file does not have the length its chunk list names")
        else:
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(self._fd, cl.total)

    def __len__(self) -> int:
        return self._cl.n

    def __getitem__(self, i: int) -> bytes | None:
        if not self._present[i]:
            return None
        return os.pread(self._fd, self._cl.chunk_len(i), i * self._cl.chunk_bytes)

    def __setitem__(self, i: int, data: bytes) -> None:
        os.pwrite(self._fd, data, i * self._cl.chunk_bytes)
        self._present[i] = 1

    def __iter__(self):
        return (True if flag else None for flag in self._present)

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass


def _file_chunk_list(path: str, chunk_bytes: int) -> ChunkList:
    """The chunk list of a file, read once in pieces (the content id is over the whole file)."""
    whole = hashlib.blake2b(digest_size=32)
    digests = []
    total = 0
    with open(path, "rb") as fh:
        while True:
            piece = fh.read(int(chunk_bytes))
            if not piece:
                break
            whole.update(piece)
            digests.append(_digest(piece))
            total += len(piece)
    if not total:
        raise SwarmError("an empty file has no chunk list")
    return ChunkList(cid="b2:" + whole.hexdigest(), total=total, chunk_bytes=int(chunk_bytes), digests=tuple(digests))


class _Held:
    __slots__ = ("cl", "signed", "chunks", "have")

    def __init__(self, cl: ChunkList, signed: bytes, *, path: str | None = None, complete: bool = False) -> None:
        self.cl = cl
        self.signed = signed
        if path is None:
            self.chunks: Any = [None] * cl.n
            self.have = 0
        else:
            self.chunks = _FileChunks(path, cl, complete=complete)
            self.have = cl.n if complete else 0

    def close(self) -> None:
        if isinstance(self.chunks, _FileChunks):
            self.chunks.close()


class _Store:
    """The newest ``hold_blobs`` blobs (whole or partial) a node holds and serves."""

    def __init__(self, hold_blobs: int) -> None:
        self._max = max(1, int(hold_blobs))
        self._held: "OrderedDict[str, _Held]" = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, cl: ChunkList, signed: bytes, *, path: str | None = None, complete: bool = False) -> _Held:
        with self._lock:
            held = self._held.get(cl.cid)
            if held is None:
                held = self._held[cl.cid] = _Held(cl, signed, path=path, complete=complete)
                while len(self._held) > self._max:
                    _cid, old = self._held.popitem(last=False)
                    old.close()
            return held

    def get(self, cid: str) -> _Held | None:
        with self._lock:
            return self._held.get(cid)

    def put_chunk(self, held: _Held, i: int, data: bytes) -> bool:
        with self._lock:
            if held.chunks[i] is not None:
                return False
            held.chunks[i] = data
            held.have += 1
            return True

    def bitmap(self, cid: str) -> str:
        held = self.get(cid)
        if held is None:
            return ""
        return "".join("1" if c is not None else "0" for c in held.chunks)

    def cids(self) -> list[str]:
        with self._lock:
            return list(self._held)


@dataclass
class FetchResult:
    blob: bytes | None
    why: str = ""
    seconds: float = 0.0
    bytes_peer: int = 0
    bytes_seed: int = 0
    bytes_seed_forced: int = 0
    bytes_wasted: int = 0
    chunks_peer: int = 0
    chunks_seed: int = 0
    chunks_seed_forced: int = 0
    banned_garbage: int = 0
    banned_stall: int = 0
    timeouts: int = 0
    path: str = ""                    # fetch to a file: where the verified blob is
    peers_seen: int = 0
    used_deadline: bool = False


# --------------------------------------------------------------------------
# the node every learner runs
# --------------------------------------------------------------------------

class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:  # one request per connection
        node: "SwarmNode" = self.server.node  # type: ignore[attr-defined]
        st = node.stats
        t_start, w_start = time.monotonic(), time.time()
        t_acc, w_acc = self.server.accepted.pop(id(self.request), (t_start, w_start))  # type: ignore[attr-defined]
        st.t("srv_accept_to_thread", t_start - t_acc)
        st.enter("srv_open_inbound")
        stage = "read"
        tq = dl = None
        op = "?"
        try:
            self.request.settimeout(node.io_timeout_s)
            header, payload = _recv_msg(self.request)
            t_read = time.monotonic()
            st.t("srv_read", t_read - t_start)
            op = str(header.get("op", "?"))
            try:
                tq, dl = float(header["tq"]), float(header["dl"])
            except (KeyError, TypeError, ValueError):
                tq = dl = None
            if tq is not None:
                st.t("srv_accepted_after_requester_began", max(0.0, w_acc - tq))
                if w_acc - tq > dl:
                    st.n(f"srv_{op}_accepted_after_requester_gave_up")
                elif time.time() - tq > dl:
                    st.n(f"srv_{op}_read_after_requester_gave_up")
            stage = "serve"
            node._serve(self.request, header, payload)
            t_done = time.monotonic()
            st.t(f"srv_{op}_serve", t_done - t_read)
            st.t(f"srv_{op}_accept_to_done", t_done - t_acc)
            st.n(f"srv_{op}_requests")
            if tq is not None and time.time() - tq > dl and not (w_acc - tq > dl):
                st.n(f"srv_{op}_answered_after_requester_gave_up")
        except Exception as exc:  # noqa: BLE001 - a broken requester costs this node nothing more
            node.counters["serve_errors"] += 1
            st.n(f"srv_error_{stage}_{_failure_kind(exc)}")
        finally:
            st.leave("srv_open_inbound")


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    def get_request(self):  # the accept: stamped, and the listener's queue sampled
        sock, addr = super().get_request()
        self.accepted[id(sock)] = (time.monotonic(), time.time())
        node = self.node  # type: ignore[attr-defined]
        node.stats.n("srv_accepts")
        q = _listen_queue(self.socket)
        if q >= 0:
            node.stats.top("srv_listen_queue_after_accept", q)
            if q > 0:
                node.stats.n("srv_accepts_with_others_waiting")
        return sock, addr


class SwarmNode:
    """Serves the chunks it holds and fetches blobs from peers first, then from its seed."""

    role = "learner"

    def __init__(self, node_id: int, cfg: SwarmConfig, seeds: Sequence[str], *, bind_host: str = "127.0.0.1",
                 advertise_host: str | None = None, rng: random.Random | None = None,
                 identity: SwarmIdentity | None = None, run_id: str = "") -> None:
        self.node_id = int(node_id)
        self.cfg = cfg
        # sealed auth: this node's own key (a learner) and the run every signature names
        self.identity = identity
        self.run_id = str(identity.run_id if identity is not None else run_id)
        if cfg.auth and self.role == "learner":
            if identity is None:
                raise SwarmError("trunk_swarm.auth is sealed: a learner's node needs its key")
            if identity.node_id != self.node_id:
                raise SwarmError("the node id is not the id of the learner's key")
        self._signer: Any = None
        self._ticket: dict | None = None
        self._ticket_exp_ms = 0
        self._ticket_lock = threading.Lock()
        self._tickets_seen: dict[str, tuple[int, bytes, int]] = {}     # verified tickets by their signature
        self._requests_seen: dict[str, float] = {}                     # request signatures inside the window
        self.seeds = [str(s) for s in seeds]
        self.io_timeout_s = max(0.02, cfg.chunk_timeout_ms / 1000.0)
        self._store = _Store(cfg.hold_blobs if self.role == "seed" else (cfg.node_hold_blobs or cfg.hold_blobs))
        self._rng = rng or random.Random(self.node_id)
        self._bind_host = bind_host
        self._advertise_host = advertise_host or bind_host
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self.addr = ""
        self.counters: dict[str, int] = defaultdict(int)
        self.stats = SwarmStats()
        self.ban_events: list[tuple[int, str]] = []
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(cfg.upload_slots)
        self._busy_slots = 0
        self._given: dict[int, int] = defaultdict(int)       # chunks served to a requester
        self._taken: dict[int, int] = defaultdict(int)       # chunks a peer delivered to this node
        self._rate: dict[int, tuple[float, float]] = {}      # requester -> (tokens, last time)
        self._banned: dict[int, float] = {}                  # peer -> until (inf for garbage)
        self._strikes: dict[int, int] = defaultdict(int)
        # ban_policy 2: a peer that has never delivered a chunk to this node and does not answer is left
        # alone for a time that doubles with every such request (it is asked again afterwards, and one
        # delivery clears it); and of a fetch's parallel requests at most one waits on such a peer
        self._unproven_fail: dict[int, int] = {}
        self._hold_until: dict[int, float] = {}
        # ban_policy 2: what this node has seen of each peer
        self._timeout_base_s = max(0.02, cfg.chunk_timeout_ms / 1000.0)
        self._timeout_max_s = max(self._timeout_base_s, (cfg.chunk_timeout_max_ms or cfg.peer_deadline_ms) / 1000.0)
        self._rto: dict[int, float] = {}                     # peer -> its deadline now
        self._srtt: dict[int, tuple[float, float]] = {}      # peer -> (smoothed latency, its deviation)
        self._rto_new = self._timeout_base_s                 # the deadline a peer never heard from starts with
        self._strike_f: dict[int, tuple[float, float]] = {}  # peer -> (strikes, when they were last counted)
        self._recent: list[bool] = []                        # the last requests to peers: answered or not

    # -- life cycle --------------------------------------------------------------------------
    def start(self) -> str:
        server = _Server((self._bind_host, 0), _Handler)
        server.node = self  # type: ignore[attr-defined]
        server.accepted = {}  # type: ignore[attr-defined]
        self._server = server
        self.addr = f"{self._advertise_host}:{server.server_address[1]}"
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2},
                                        name=f"swarm-{self.node_id}", daemon=True)
        self._thread.start()
        return self.addr

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # -- sealed auth: signing what this node asks, checking who asks it ---------------------------
    def _sign(self, message: bytes) -> str:
        if self._signer is None:
            from nacl.signing import SigningKey
            self._signer = SigningKey(bytes(self.identity.seed))
        return bytes(self._signer.sign(message).signature).hex()

    def _my_ticket(self) -> dict | None:
        """This learner's ticket, asked of a seed when there is none or it is about to expire."""
        now_ms = int(time.time() * 1000)
        with self._ticket_lock:
            # asked for again 30 s before it expires (a quarter of its life when that is shorter)
            if self._ticket is not None and self._ticket_exp_ms - min(30_000, 250 * self.cfg.ticket_ttl_s) > now_ms:
                return self._ticket
            ident = self.identity
            for seed in self._seed_order():
                ts = int(time.time() * 1000)
                hello = {"op": "ticket", "from": self.node_id, "pub": ident.pubkey.hex(), "pid": ident.participant_id,
                         "inc": int(ident.incarnation), "ts": ts,
                         "sig": self._sign(_hello_message(self.run_id, self.node_id, ident.pubkey, ident.participant_id,
                                                          ident.incarnation, ts))}
                try:
                    head, _b, _n = request(seed, hello, timeout_s=max(self.io_timeout_s, 2.0))
                except (OSError, SwarmError, ValueError):
                    self.counters["seed_unreachable"] += 1
                    continue
                if not head.get("ok"):
                    self.counters["ticket_refused"] += 1
                    continue
                try:
                    _node, _pub, exp = verify_ticket(head.get("tk"), self.cfg.seed_keys, run_id=self.run_id, now_ms=ts)
                except SwarmError:
                    self.counters["ticket_refused"] += 1
                    continue
                self._ticket, self._ticket_exp_ms = dict(head["tk"]), int(exp)
                self.counters["tickets_obtained"] += 1
                return self._ticket
            return None

    def _ask(self, addr: str, header: Mapping[str, Any], *, timeout_s: float) -> tuple[dict, bytes, int]:
        """One request; under sealed auth it carries this node's ticket and its signature over what is
        asked, of whom (the address dialled) and when."""
        kind = ("seed_" if addr in self.seeds else "peer_") + str(header.get("op", ""))
        if not self.cfg.auth or self.role != "learner":
            return request(addr, header, timeout_s=timeout_s, stats=self.stats, kind=kind)
        t_tk = time.monotonic()
        ticket = self._my_ticket()
        self.stats.t("cli_ticket_wait", time.monotonic() - t_tk)
        if ticket is None:
            raise SwarmError("no ticket")
        ts = int(time.time() * 1000)
        try:
            index = int(header.get("i", -1))
        except (TypeError, ValueError):
            index = -1
        nonce = "%016x" % self._rng.getrandbits(64)
        signed = dict(header, tk=ticket, ts=ts, to=str(addr), nonce=nonce, **{"from": self.node_id})
        signed["sig"] = self._sign(_request_message(self.run_id, self.node_id, str(addr), str(header.get("op", "")),
                                                    str(header.get("cid", "")), index, str(header.get("addr", "")), ts,
                                                    nonce))
        return request(addr, signed, timeout_s=timeout_s, stats=self.stats, kind=kind)

    def _requester(self, header: dict) -> int | None:
        """The node id a request comes from. Without sealed auth: what the header says. With it: the id
        of the key that holds a seed's ticket and signed this very request to this very node, once;
        None when any of that does not hold."""
        if not self.cfg.auth:
            return int(header.get("from", 0) or 0)
        from nacl.exceptions import BadSignatureError
        from nacl.signing import VerifyKey

        now = time.time()
        now_ms = int(now * 1000)
        try:
            ticket = header.get("tk")
            sig_hex = str(header.get("sig", ""))
            ts = int(header.get("ts", 0))
            if not isinstance(ticket, dict) or len(sig_hex) != 128 or abs(now_ms - ts) > 1000 * self.cfg.clock_skew_s:
                return None
            if str(header.get("to", "")) != self.addr:
                return None                                  # signed for another node: a replay
            known = self._tickets_seen.get(str(ticket.get("s", "")))
            if known is not None and known[2] > now_ms and json.loads(str(ticket["b"]))["node"] == known[0]:
                node, pub = known[0], known[1]
            else:
                node, pub, exp = verify_ticket(ticket, self.cfg.seed_keys, run_id=self.run_id, now_ms=now_ms)
                with self._lock:
                    if len(self._tickets_seen) > 8192:
                        self._tickets_seen.clear()
                    self._tickets_seen[str(ticket["s"])] = (node, pub, exp)
            index = int(header.get("i", -1))
            nonce = str(header.get("nonce", ""))
            if len(nonce) > 64:
                return None
            message = _request_message(self.run_id, node, self.addr, str(header.get("op", "")), str(header.get("cid", "")),
                                       index, str(header.get("addr", "")), ts, nonce)
            VerifyKey(pub).verify(message, bytes.fromhex(sig_hex))
        except (SwarmError, BadSignatureError, KeyError, TypeError, ValueError):
            return None
        with self._lock:
            if sig_hex in self._requests_seen:
                return None                                  # the same signed request a second time
            if len(self._requests_seen) > 65536:
                cutoff = now - 2 * self.cfg.clock_skew_s
                for key in [k for k, t in self._requests_seen.items() if t < cutoff]:
                    del self._requests_seen[key]
                if len(self._requests_seen) > 65536:
                    self._requests_seen.clear()
            self._requests_seen[sig_hex] = now
        return int(node)

    def _refuse_auth(self, sock: socket.socket) -> None:
        self.counters["refused_auth"] += 1
        _send_msg(sock, {"ok": False, "why": "auth"})

    # -- serving -----------------------------------------------------------------------------
    def _allow_rate(self, requester: int) -> bool:
        now = time.monotonic()
        cap = float(self.cfg.peer_rate_chunks_s)
        with self._lock:
            tokens, last = self._rate.get(requester, (cap, now))
            tokens = min(cap, tokens + (now - last) * cap)
            if tokens < 1.0:
                self._rate[requester] = (tokens, now)
                return False
            self._rate[requester] = (tokens - 1.0, now)
            if len(self._rate) > 4096:
                self._rate.clear()
            return True

    def _serve(self, sock: socket.socket, header: dict, payload: bytes) -> None:
        op = header.get("op")
        if op in ("have", "get"):
            t_auth = time.monotonic()
            requester = self._requester(header)
            self.stats.t("srv_auth", time.monotonic() - t_auth)
            if requester is None:
                self._refuse_auth(sock)
                return
            if op == "have":
                _send_msg(sock, {"ok": True, "bitmap": self._store.bitmap(str(header.get("cid", "")))})
                self.counters["have_served"] += 1
                return
            self._serve_get(sock, header, requester)
            return
        _send_msg(sock, {"ok": False, "why": "unknown_op"})

    def _chunk_for(self, header: dict) -> tuple[bytes | None, str]:
        held = self._store.get(str(header.get("cid", "")))
        try:
            i = int(header.get("i", -1))
        except (TypeError, ValueError):
            return None, "missing"
        if held is None or not 0 <= i < held.cl.n or held.chunks[i] is None:
            return None, "missing"
        return held.chunks[i], ""

    def _serve_get(self, sock: socket.socket, header: dict, requester: int) -> None:
        data, why = self._chunk_for(header)
        if data is None:
            _send_msg(sock, {"ok": False, "why": why})
            return
        if not self._allow_rate(requester):
            self.counters["refused_rate"] += 1
            _send_msg(sock, {"ok": False, "why": "rate"})
            return
        with self._lock:
            contended = self._busy_slots * 2 > self.cfg.upload_slots
            owes = self._given[requester] - self._taken[requester]
        if contended and owes > self.cfg.free_chunks:
            self.counters["refused_choked"] += 1
            _send_msg(sock, {"ok": False, "why": "choked"})
            return
        t_slot = time.monotonic()
        if not self._slots.acquire(timeout=self.io_timeout_s / 2.0):
            self.counters["refused_busy"] += 1
            self.stats.t("srv_slot_wait_refused", time.monotonic() - t_slot)
            _send_msg(sock, {"ok": False, "why": "busy"})
            return
        t_send = time.monotonic()
        self.stats.t("srv_slot_wait", t_send - t_slot)
        with self._lock:
            self._busy_slots += 1
        try:
            _send_msg(sock, {"ok": True}, data)
            self.stats.t("srv_send", time.monotonic() - t_send)
            with self._lock:
                self._given[requester] += 1
            self.counters["chunks_served"] += 1
            self.counters["bytes_served"] += len(data)
        finally:
            with self._lock:
                self._busy_slots -= 1
            self._slots.release()

    # -- what a request that got no answer means (ban_policy 2) -------------------------------
    def peer_timeout_s(self, peer: int) -> float:
        """How long this node waits for ``peer`` now: its own deadline when one was learned, else the
        deadline new peers start with (which follows what the others needed)."""
        if self.cfg.ban_policy != 2:
            return self.io_timeout_s
        with self._lock:
            return float(self._rto.get(peer, self._rto_new))

    def strikes_of(self, peer: int) -> float:
        with self._lock:
            return self._strikes_locked(peer, time.monotonic())

    def _strikes_locked(self, peer: int, now: float) -> float:
        strikes, at = self._strike_f.get(peer, (0.0, now))
        return strikes * 0.5 ** (max(0.0, now - at) / float(self.cfg.strike_decay_s))

    def _note_recent(self, answered: bool) -> None:
        self._recent.append(bool(answered))
        if len(self._recent) > 16:
            del self._recent[0]

    def _note_peer_success(self, peer: int, seconds: float) -> None:
        """A valid chunk arrived: the peer is cleared (strikes, a ban for not answering) and its
        deadline follows the latency seen (smoothed latency plus four deviations, as a TCP timer does)."""
        if self.cfg.ban_policy != 2:
            return
        with self._lock:
            self._note_recent(True)
            self._strike_f.pop(peer, None)
            self._unproven_fail.pop(peer, None)
            self._hold_until.pop(peer, None)
            if self._banned.get(peer, 0.0) != float("inf") and self._banned.pop(peer, None) is not None:
                self.counters["bans_lifted_by_delivery"] += 1
            srtt, var = self._srtt.get(peer, (seconds, seconds / 2.0))
            var = 0.75 * var + 0.25 * abs(srtt - seconds)
            srtt = 0.875 * srtt + 0.125 * seconds
            self._srtt[peer] = (srtt, var)
            rto = min(self._timeout_max_s, max(self._timeout_base_s, srtt + 4.0 * var))
            self._rto[peer] = rto
            self._rto_new = min(self._timeout_max_s, max(self._timeout_base_s, 0.9 * self._rto_new + 0.1 * rto))
            if len(self._rto) > 8192:
                self._rto.clear()
                self._srtt.clear()

    def _strike_floor_locked(self) -> float:
        """The shortest deadline whose running out counts against a peer: four times the base timeout, or
        eight times the typical latency of the peers heard from (at least three) when that is longer;
        never more than the longest deadline. A request that waits that long holds no place among the
        parallel requests (it was asked for again elsewhere after the base timeout), so being patient
        with a peer costs a waiting thread, not the fetch."""
        floor = 4.0 * self._timeout_base_s
        typical = sorted(v[0] for v in self._srtt.values())
        if len(typical) >= 3:
            floor = max(floor, 8.0 * typical[len(typical) // 2])
        return min(self._timeout_max_s, floor)

    def _note_peer_failure(self, peer: int, res: "FetchResult | None", waited_s: float | None = None) -> None:
        """A request to ``peer`` got no answer within ``waited_s`` (its deadline then; None: a deadline
        long enough to count). Its deadline doubles (it may simply be slower than assumed); it is asked
        again, after the peers nothing is held against. A strike is counted only when the deadline was generous
        (``_strike_floor_locked``) and most recent requests to peers were answered (else the cause is
        here, not there); it is banned, for ``ban_s``, only by a second strike (or the
        ``strikes_to_ban``-th, when that is more) within the fading time."""
        now = time.monotonic()
        with self._lock:
            self.counters["peer_timeouts"] += 1
            if res is not None:
                res.timeouts += 1
            self._note_recent(False)
            if waited_s is None:
                waited_s = self._timeout_max_s
            if self._taken.get(peer, 0) == 0:
                # nothing ever came from this peer: whatever the cause, this node stops spending requests
                # on it for a while (0.8 s, 1.6 s, ... up to ban_s at a base timeout of 0.4 s). This is not a
                # ban: it is asked again, and it does not depend on how the other requests are going.
                fails = self._unproven_fail.get(peer, 0) + 1
                self._unproven_fail[peer] = fails
                self._hold_until[peer] = now + min(float(self.cfg.ban_s), self._timeout_base_s * 2.0 ** min(fails, 30))
                self.counters["unproven_backoffs"] += 1
                if len(self._unproven_fail) > 8192:
                    self._unproven_fail.clear()
                    self._hold_until.clear()
            self._rto[peer] = min(self._timeout_max_s, 2.0 * self._rto.get(peer, self._rto_new))
            self._rto_new = min(self._timeout_max_s, 1.1 * self._rto_new)
            failing = len(self._recent) >= 4 and 2 * sum(1 for ok in self._recent if not ok) > len(self._recent)
            if failing:
                self.counters["strikes_not_counted_most_requests_failing"] += 1
                return
            if waited_s < self._strike_floor_locked():
                # the deadline that ran out was short against what peers are seen to need (or against
                # anything known yet): the peer may only be slower than assumed. Its deadline has
                # doubled; it is asked again later and nothing is held against it.
                self.counters["strikes_not_counted_short_deadline"] += 1
                return
            strikes = self._strikes_locked(peer, now) + 1.0
            self._strike_f[peer] = (strikes, now)
            self.counters["strikes_counted"] += 1
            # "two or more": the second strike must fall within one fading time of the first
            if strikes >= max(2.0, float(self.cfg.strikes_to_ban)) - 0.5:
                self._banned[peer] = now + float(self.cfg.ban_s)
                self._note_ban(peer, "no_answer")
                self._strike_f.pop(peer, None)
                self.counters["banned_stall"] += 1
                if res is not None:
                    res.banned_stall += 1
            if len(self._strike_f) > 8192:
                self._strike_f.clear()

    def _note_ban(self, peer: int, why: str) -> None:
        """Who this node banned and why (kept for the record: a run can then say whether an honest peer
        was ever banned)."""
        if len(self.ban_events) < 4096:
            self.ban_events.append((int(peer), str(why)))

    # -- fetching ----------------------------------------------------------------------------
    def _is_banned(self, peer: int) -> bool:
        until = self._banned.get(peer)
        if until is None:
            return False
        if until <= time.monotonic():
            self._banned.pop(peer, None)
            self._strikes.pop(peer, None)
            return False
        return True

    def _seed_order(self) -> list[str]:
        if not self.seeds:
            return []
        k = self.node_id % len(self.seeds)
        return self.seeds[k:] + self.seeds[:k]

    def _manifest(self, cid: str, held_only: bool = False) -> tuple[ChunkList, bytes] | None:
        held = self._store.get(cid)
        if held is not None:
            return held.cl, held.signed
        if held_only:
            return None
        for seed in self._seed_order():
            try:
                head, body, _n = self._ask(seed, {"op": "manifest", "cid": cid, "from": self.node_id}, timeout_s=self.io_timeout_s)
            except (OSError, SwarmError, ValueError):
                self.counters["seed_unreachable"] += 1
                continue
            self.counters["bytes_seed_control"] += len(body)
            if not head.get("ok"):
                continue
            try:
                return verify_chunk_list(body, self.cfg.seed_keys, expect_cid=cid), body
            except SwarmError:
                self.counters["bad_chunk_list"] += 1
        return None

    def _peers(self, cid: str, announce: bool) -> dict[int, str]:
        out: dict[int, str] = {}
        for seed in self._seed_order():
            try:
                head, _b, _n = self._ask(seed, {"op": "peers", "cid": cid, "from": self.node_id, "addr": self.addr,
                                                "announce": bool(announce), "max": self.cfg.max_peers}, timeout_s=self.io_timeout_s)
            except (OSError, SwarmError, ValueError):
                continue
            for node, addr in head.get("peers", ()):
                if int(node) != self.node_id:
                    out[int(node)] = str(addr)
            break                                   # one tracker answered: the others are only for failover
        return out

    def fetch_file(self, cid: str, dest: str, *, deadline_s: float | None = None) -> FetchResult:
        """A large blob (a file of the initial model state) into ``dest``, chunk by chunk, each chunk
        checked against the signed list and the whole file against ``cid`` at the end. ``blob`` stays
        None; ``path`` is ``dest`` when the file is complete and verified. ``deadline_s`` replaces
        ``peer_deadline_ms`` (a file of gigabytes is not fetched in seconds)."""
        return self.fetch(cid, dest=str(dest), deadline_s=deadline_s)

    def hold_file(self, path: str, signed_chunk_list: bytes) -> str:
        """Serve a file this node already holds (every learner holds the initial state it joined with).
        The file is read once and must match the signed list chunk for chunk. Returns its content id."""
        cl = _file_chunk_list(path, self.cfg.chunk_bytes)
        signed_cl = verify_chunk_list(signed_chunk_list, self.cfg.seed_keys, expect_cid=cl.cid)
        if signed_cl != cl:
            raise SwarmError("the file does not match its signed chunk list")
        self._store.begin(cl, signed_chunk_list, path=str(path), complete=True)
        return cl.cid

    def fetch(self, cid: str, *, wait_manifest_s: float | None = None, dest: str | None = None,
              deadline_s: float | None = None) -> FetchResult:
        """The blob ``cid`` (checked against it), or ``blob=None`` with the reason. Peers first; the seed
        for chunks nobody delivered; after ``peer_deadline_ms`` everything still missing from the seed."""
        cfg = self.cfg
        res = FetchResult(blob=None)
        t0 = time.monotonic()
        deadline = t0 + (cfg.peer_deadline_ms / 1000.0 if deadline_s is None else float(deadline_s))
        wait_manifest = t0 + (min(cfg.seed_wait_ms, cfg.peer_deadline_ms) / 1000.0 if wait_manifest_s is None
                              else float(wait_manifest_s))
        man = self._manifest(cid)
        while man is None and time.monotonic() < wait_manifest:
            time.sleep(0.05)
            man = self._manifest(cid)
        if man is None:
            res.why = "no_chunk_list"
            res.seconds = time.monotonic() - t0
            return res
        cl, signed = man
        self.stats.t("fetch_chunk_list", time.monotonic() - t0)
        held = self._store.begin(cl, signed, path=dest)
        lock = threading.Lock()
        missing = {i for i in range(cl.n) if held.chunks[i] is None}
        inflight: dict[int, list] = {}                  # chunk -> [(when asked, peer or None)] still outstanding
        finished = threading.Event()
        hedge_after = self._timeout_base_s if cfg.ban_policy == 2 else float("inf")
        peers: dict[int, str] = {}
        bitmaps: dict[int, str] = {}
        peer_busy: dict[int, int] = defaultdict(int)
        seed_refused: dict[int, float] = {}
        state = {"refresh": 0.0, "seed_down": 0, "refresh_n": 0}
        seed = (self._seed_order() or [""])[0]

        def refresh(force: bool = False) -> None:
            now = time.monotonic()
            with lock:
                if not force and now < state["refresh"]:
                    return
                state["refresh"] = now + 0.25
                announce = held.have > 0
            found = self._peers(cid, announce)
            self.stats.n("fetch_peer_list_requests")
            if state["refresh_n"] == 0:
                # how many holders the tracker knew when this fetch began (the value, not a time): none means
                # this node is at the front of the crowd for a new blob
                self.stats.t("fetch_holders_listed_at_start_count", len(found) / 1000.0)
            state["refresh_n"] += 1
            with lock:
                for node in [n_ for n_, bm in bitmaps.items() if "0" in bm or not bm]:
                    bitmaps.pop(node, None)             # a partial holder gains chunks: ask it again
                for node, addr in found.items():
                    if node not in peers:
                        peers[node] = addr
                res.peers_seen = len(peers)

        def pick() -> tuple[int, int | None] | None:
            """(chunk, peer or None for the seed) under the lock; None when nothing can be asked now."""
            now = time.monotonic()
            late = now >= deadline
            want = [i for i in missing if i not in inflight]
            asked: dict[int, set] = {}
            if not want:
                # policy 2: a chunk whose one request has been out longer than the base timeout is asked
                # for once more, elsewhere. The first request keeps its long deadline (so a slow peer is
                # learned, and cleared when it delivers); the chunk does not wait for it.
                want = [i for i in missing if len(inflight.get(i, ())) == 1 and now - inflight[i][0][0] >= hedge_after]
                asked = {i: {inflight[i][0][1]} for i in want}
                if not want:
                    return None
            self._rng.shuffle(want)
            cands = [p for p in peers if not self._is_banned(p) and peer_busy[p] < 1]
            if cfg.ban_policy == 2:
                cands = [p for p in cands if self._hold_until.get(p, 0.0) <= now]
            # peers that delivered before first, then the rest in random order (policy 2: a peer with
            # strikes after those without)
            self._rng.shuffle(cands)
            cands.sort(key=lambda p: (self._strike_f.get(p, (0.0, 0.0))[0] > 0.0, -self._taken[p]))
            if not late:
                for i in want:
                    for p in cands:
                        if p in asked.get(i, ()):
                            continue
                        bm = bitmaps.get(p)
                        if bm is None or (i < len(bm) and bm[i] == "1"):
                            return i, p
            if seed and state["seed_down"] < 3:
                for i in want:
                    if None in asked.get(i, ()):
                        continue
                    if late or seed_refused.get(i, 0.0) <= now:
                        return i, None
            return None

        def ask_peer(i: int, p: int) -> None:
            addr = peers[p]
            wait_s = self.peer_timeout_s(p)
            t_ask = time.monotonic()
            try:
                if p not in bitmaps:
                    head, _b, _n = self._ask(addr, {"op": "have", "cid": cid, "from": self.node_id}, timeout_s=wait_s)
                    with lock:
                        bitmaps[p] = str(head.get("bitmap", ""))
                    bm = bitmaps[p]
                    if not (i < len(bm) and bm[i] == "1"):
                        # asked what it holds, and it does not hold this chunk (yet): a request spent on a guess
                        self.stats.n("cli_have_answer_without_the_chunk" if "1" in bm else "cli_have_answer_holds_nothing")
                        return
                    t_ask = time.monotonic()
                head, body, _n = self._ask(addr, {"op": "get", "cid": cid, "i": i, "from": self.node_id}, timeout_s=wait_s)
            except (OSError, SwarmError, ValueError):
                if cfg.ban_policy == 2:
                    self._note_peer_failure(p, res, wait_s)
                    return
                with lock:
                    self._strikes[p] += 1
                    if self._strikes[p] >= cfg.strikes_to_ban:
                        self._banned[p] = time.monotonic() + cfg.ban_s
                        self._note_ban(p, "no_answer")
                        res.banned_stall += 1
                        self.counters["banned_stall"] += 1
                return
            if not head.get("ok"):
                with lock:
                    why = str(head.get("why", ""))
                    if why == "missing":
                        bitmaps.pop(p, None)          # ask again what it holds
                    self.counters[f"peer_refused_{why or 'unknown'}"] += 1
                return
            if len(body) != cl.chunk_len(i) or _digest(body) != cl.digests[i]:
                with lock:
                    self._banned[p] = float("inf")
                    self._note_ban(p, "garbage")
                    res.banned_garbage += 1
                    res.bytes_wasted += len(body)
                    self.counters["banned_garbage"] += 1
                return
            self._note_peer_success(p, time.monotonic() - t_ask)
            fresh = self._store.put_chunk(held, i, body)
            with lock:
                self._taken[p] += 1
                if fresh:
                    missing.discard(i)
                    res.bytes_peer += len(body)
                    res.chunks_peer += 1
                else:
                    res.bytes_wasted += len(body)
                    self.counters["bytes_duplicate_chunks"] += len(body)

        def ask_seed(i: int) -> None:
            force = time.monotonic() >= deadline
            try:
                head, body, _n = self._ask(seed, {"op": "get", "cid": cid, "i": i, "from": self.node_id, "force": force},
                                           timeout_s=max(self.io_timeout_s, 2.0))
            except (OSError, SwarmError, ValueError):
                with lock:
                    state["seed_down"] += 1
                return
            if not head.get("ok"):
                with lock:
                    seed_refused[i] = time.monotonic() + 0.3
                return
            if len(body) != cl.chunk_len(i) or _digest(body) != cl.digests[i]:
                with lock:
                    state["seed_down"] += 1
                    res.bytes_wasted += len(body)
                return
            fresh = self._store.put_chunk(held, i, body)
            with lock:
                if not fresh:
                    res.bytes_wasted += len(body)
                    return
                missing.discard(i)
                if head.get("forced"):
                    res.bytes_seed_forced += len(body)
                    res.chunks_seed_forced += 1
                else:
                    res.bytes_seed += len(body)
                    res.chunks_seed += 1

        def worker() -> None:
            idle = 0
            while True:
                with lock:
                    if not missing:
                        finished.set()
                        return
                    if time.monotonic() >= deadline and (not seed or state["seed_down"] >= 3):
                        return                          # no seed to fall back to: the caller uses the relay RPC
                    # at most max_parallel requests that are still young: one that has waited longer than the
                    # base timeout (policy 2 lets a slow peer's deadline grow) carries nothing and holds no place
                    t_now = time.monotonic()
                    young = sum(1 for entries in inflight.values() for (t_asked, _peer) in entries if t_now - t_asked < hedge_after)
                    choice = pick() if young < cfg.max_parallel else None
                    if choice is not None:
                        i, p = choice
                        entry = (time.monotonic(), p)
                        inflight.setdefault(i, []).append(entry)
                        if p is not None:
                            peer_busy[p] += 1
                if choice is None:
                    idle += 1
                    refresh()
                    time.sleep(min(0.2, 0.02 * idle))
                    if time.monotonic() > deadline + 30.0:
                        return
                    continue
                idle = 0
                try:
                    if p is None:
                        ask_seed(i)
                    else:
                        ask_peer(i, p)
                finally:
                    with lock:
                        left = [e for e in inflight.get(i, ()) if e is not entry]
                        if left:
                            inflight[i] = left
                        else:
                            inflight.pop(i, None)
                        if p is not None:
                            peer_busy[p] -= 1
                        if not missing:
                            finished.set()
                with lock:
                    announce_now = held.have == 1
                if announce_now:
                    refresh(force=True)

        refresh(force=True)
        n_workers = min(cfg.max_parallel, max(1, len(missing)))
        if cfg.ban_policy == 2:
            n_workers = min(3 * cfg.max_parallel, max(1, len(missing)) + cfg.max_parallel)   # room for requests waiting on slow peers
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
        for t in threads:
            t.start()
        # done when every chunk is in, or when every worker gave up; a worker still waiting out a long
        # deadline on a peer (policy 2) is not waited for: it ends on its own and clears or strikes its peer
        while not finished.is_set() and any(t.is_alive() for t in threads):
            finished.wait(0.02)
        if cfg.ban_policy != 2:
            for t in threads:
                t.join()
        res.used_deadline = time.monotonic() >= deadline
        res.seconds = time.monotonic() - t0
        self.stats.t("fetch_total", res.seconds)
        self.stats.top("process_open_files", _fd_count())
        self.stats.top("process_threads", threading.active_count())
        if missing:
            res.why = "incomplete"
            return res
        if isinstance(held.chunks, _FileChunks):
            # a file: its content id is recomputed from the file as it lies on disk
            whole = hashlib.blake2b(digest_size=32)
            with open(held.chunks.path, "rb") as fh:
                for piece in iter(lambda: fh.read(1 << 20), b""):
                    whole.update(piece)
            if "b2:" + whole.hexdigest() != cid:
                res.why = "blob_does_not_match_its_content_id"
                return res
            self._peers(cid, True)
            res.path = held.chunks.path
        else:
            blob = b"".join(held.chunks)  # type: ignore[arg-type]
            if cid_of(blob) != cid:
                res.why = "blob_does_not_match_its_content_id"
                return res
            self._peers(cid, True)            # now a complete holder
            res.blob = blob
        for name in ("bytes_peer", "bytes_seed", "bytes_seed_forced", "bytes_wasted", "chunks_peer", "chunks_seed",
                     "chunks_seed_forced"):
            self.counters[name] += int(getattr(res, name))
        return res

    def adopt(self, cid: str, blob: bytes) -> None:
        """A blob the caller took from the relay RPC because the swarm did not deliver it. Wire 1 does
        nothing with it (as before); wire 2 holds and announces it once it has the signed list."""
        return None

    def hold(self, blob: bytes, signed_chunk_list: bytes) -> None:
        """Serve a blob this node obtained another way (the relay RPC), once it has the signed list."""
        cl = verify_chunk_list(signed_chunk_list, self.cfg.seed_keys, expect_cid=cid_of(blob))
        held = self._store.begin(cl, signed_chunk_list)
        for i in range(cl.n):
            self._store.put_chunk(held, i, blob[i * cl.chunk_bytes:(i + 1) * cl.chunk_bytes])


# --------------------------------------------------------------------------
# the seed on a trusted relay host
# --------------------------------------------------------------------------

class SwarmSeed(SwarmNode):
    """Tracker, signer of chunk lists and budgeted source of chunks, beside one relay."""

    role = "seed"

    def __init__(self, cfg: SwarmConfig, signing_key: Any, *, bind_host: str = "127.0.0.1", port: int = 0,
                 max_announced_per_blob: int = 4096, run_id: str = "",
                 admitted: Callable[[str, int, bytes], bool] | None = None) -> None:
        super().__init__(0, cfg, [], bind_host=bind_host, run_id=run_id)
        self._signing_key = signing_key
        # sealed auth: ``admitted(participant id, incarnation, node key)`` says whether the run admits this
        # learner key now (the seed process asks the control store, as its relay does). Without one no
        # ticket is ever issued.
        self._admitted = admitted
        self._port = int(port)
        self._announced: "OrderedDict[str, OrderedDict[int, str]]" = OrderedDict()
        self._served: dict[str, list[int]] = {}
        self._starved: dict[tuple[str, int], set[int]] = {}
        self._max_announced = int(max_announced_per_blob)
        self._slots = threading.BoundedSemaphore(256)

    def start(self) -> str:
        server = _Server((self._bind_host, self._port), _Handler)
        server.node = self  # type: ignore[attr-defined]
        server.accepted = {}  # type: ignore[attr-defined]
        self._server = server
        self.addr = f"{self._advertise_host}:{server.server_address[1]}"
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="swarm-seed", daemon=True)
        self._thread.start()
        return self.addr

    def add_blob(self, blob: bytes, *, cid: str | None = None) -> str:
        """Hold a blob of the relay and sign its chunk list. Returns its content id."""
        cid = cid or cid_of(blob)
        if self._store.get(cid) is not None:
            return cid
        cl = chunk_list_of(blob, self.cfg.chunk_bytes, cid=cid)
        held = self._store.begin(cl, sign_chunk_list(cl, self._signing_key))
        for i in range(cl.n):
            self._store.put_chunk(held, i, blob[i * cl.chunk_bytes:(i + 1) * cl.chunk_bytes])
        with self._lock:
            self._served[cid] = [0] * cl.n
            live = set(self._store.cids())
            for old in [c for c in self._served if c not in live]:
                self._served.pop(old, None)
                self._announced.pop(old, None)
            for key in [k for k in self._starved if k[0] not in live]:
                self._starved.pop(key, None)
        self.counters["blobs_held"] += 1
        return cid

    def _issue_ticket(self, sock: socket.socket, header: dict) -> None:
        """A ticket for a learner that signed a fresh hello with a key the run admits."""
        from nacl.exceptions import BadSignatureError
        from nacl.signing import VerifyKey

        now_ms = int(time.time() * 1000)
        try:
            pub = bytes.fromhex(str(header.get("pub", "")))
            node, ts, inc = int(header.get("from", 0)), int(header.get("ts", 0)), int(header.get("inc", 0))
            pid = str(header.get("pid", ""))
            if len(pub) != 32 or node != node_id_of_key(pub) or abs(now_ms - ts) > 1000 * self.cfg.clock_skew_s:
                raise ValueError("key, id or time")
            VerifyKey(pub).verify(_hello_message(self.run_id, node, pub, pid, inc, ts), bytes.fromhex(str(header.get("sig", ""))))
            ok = self._admitted is not None and bool(self._admitted(pid, inc, pub))
        except (BadSignatureError, TypeError, ValueError):
            ok = False
        except Exception:  # noqa: BLE001 - an admission source that cannot answer admits nobody
            self.counters["admission_errors"] += 1
            ok = False
        if not ok:
            self.counters["tickets_refused"] += 1
            _send_msg(sock, {"ok": False, "why": "not_admitted"})
            return
        ticket = make_ticket(self._signing_key, self.run_id, node, pub, now_ms + 1000 * self.cfg.ticket_ttl_s)
        n = _send_msg(sock, {"ok": True, "tk": ticket})
        self.counters["bytes_control"] += n
        self.counters["tickets_issued"] += 1

    def add_file(self, path: str) -> str:
        """Hold a large blob that lies in a file on the relay host (a file of the run's initial state)
        without reading it into memory: the chunk list is computed in one pass and signed, chunks are
        read from the file when asked for. Returns its content id."""
        cl = _file_chunk_list(str(path), self.cfg.chunk_bytes)
        if self._store.get(cl.cid) is not None:
            return cl.cid
        self._store.begin(cl, sign_chunk_list(cl, self._signing_key), path=str(path), complete=True)
        with self._lock:
            self._served[cl.cid] = [0] * cl.n
        self.counters["blobs_held"] += 1
        self.counters["files_held"] += 1
        return cl.cid

    def _serve(self, sock: socket.socket, header: dict, payload: bytes) -> None:
        op = header.get("op")
        cid = str(header.get("cid", ""))
        if op == "ticket" and self.cfg.auth:
            self._issue_ticket(sock, header)
            return
        t_auth = time.monotonic()
        requester = self._requester(header) if op in ("manifest", "peers", "get", "have") else 0
        self.stats.t("srv_auth", time.monotonic() - t_auth)
        if requester is None:
            self._refuse_auth(sock)                          # sealed auth: no ticket, no chunk list, no peers, no chunks
            return
        if op == "manifest":
            held = self._store.get(cid)
            if held is None:
                _send_msg(sock, {"ok": False, "why": "unknown"})
                return
            n = _send_msg(sock, {"ok": True}, held.signed)
            self.counters["bytes_control"] += n
            self.counters["manifests_served"] += 1
            return
        if op == "peers":
            node = int(requester)                            # under sealed auth: the id of the key that signed
            want = max(1, min(int(header.get("max", self.cfg.max_peers) or 1), 256))
            with self._lock:
                table = self._announced.setdefault(cid, OrderedDict())
                if header.get("announce") and node and header.get("addr") and (node in table or len(table) < self._max_announced):
                    table[node] = str(header["addr"])
                while len(self._announced) > 4 * self.cfg.hold_blobs:
                    self._announced.popitem(last=False)
                others = [(n_, a) for n_, a in table.items() if n_ != node]
            sample = self._rng.sample(others, min(want, len(others)))
            n = _send_msg(sock, {"ok": True, "peers": sample})
            self.counters["bytes_control"] += n
            self.counters["peer_lists_served"] += 1
            return
        if op == "get":
            data, why = self._chunk_for(header)
            if data is None:
                _send_msg(sock, {"ok": False, "why": why})
                return
            i = int(header["i"])
            force = bool(header.get("force"))
            refill = False
            with self._lock:
                served = self._served.setdefault(cid, [0] * (i + 1))
                within = served[i] < self.cfg.seed_copies
                if not within and not force and self.cfg.seed_refill_after > 0:
                    refused = self._starved.setdefault((cid, i), set())
                    refused.add(int(requester))
                    if len(refused) >= self.cfg.seed_refill_after:
                        refused.clear()
                        refill = True
                if within or force or refill:
                    served[i] += 1
            if not within and not force and not refill:
                self.counters["refused_budget"] += 1
                _send_msg(sock, {"ok": False, "why": "budget"})
                return
            _send_msg(sock, {"ok": True, "forced": bool(force and not within)}, data)
            key = "budget" if within else ("refill" if refill else "forced")
            self.counters[f"chunks_served_{key}"] += 1
            self.counters[f"bytes_served_{key}"] += len(data)
            return
        if op == "have":
            _send_msg(sock, {"ok": True, "bitmap": self._store.bitmap(cid)})
            return
        _send_msg(sock, {"ok": False, "why": "unknown_op"})
