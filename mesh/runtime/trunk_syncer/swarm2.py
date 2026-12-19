"""Wire 2 of the swarm (sealed ``legacy_trunk_home.trunk_swarm.wire: 2``; TRUNK_SWARM.md section 18).

Wire 1 (``swarm.py``) opens a TCP connection, starts a thread and signs a message for every request,
asks the tracker again and again who holds a blob, and asks peers what they hold before it asks them
for anything. Measured at 256 learner processes (section 18): about 55 connections per fetched blob,
most of the time of a request spent waiting to be accepted, a fifth of the requests to peers dead in
the connect, and a fetch of a 2 kB blob taking 1.5 s. This module replaces how the nodes TALK, not
what they trust:

* **A bounded set of neighbours, one persistent connection each.** A node keeps ``neighbours``
  connections it dialled to members the tracker listed, and accepts at most ``max_inbound``. Both ends
  prove who they are once, at the handshake (the seed's ticket and a signature with the node key under
  sealed auth); after it the two exchange frames with request ids in both directions. Nothing is
  dialled, started or signed per request. The size of the fleet changes how many nodes exist, not what
  one node does.
* **Nobody is asked on a guess.** A node tells its neighbours what it holds when it gets it (``have``,
  pushed over the connection that proved who it is). A chunk is requested only from a neighbour that
  announced it. A node that knows no holder of a blob asks its neighbours once (``q``).
* **A new blob spreads as a tree.** Only a few nodes per blob take its CHUNKS from the seed at once:
  those for which a hash of the blob's id and their own id falls under ``first_holders x seeds /
  fleet`` ("first holders"). Everybody else waits for a neighbour to announce it, for a time that
  follows how long that took before, and only then turns to the seed. Chunks are asked for rarest
  first. (The signed chunk list is one small answer: any node that knows no holder asks its seed for
  it at once, and if the seed does not hold the blob yet the node gives up after ``seed_wait_ms`` and
  its caller uses the relay RPC; the blob it got there is held and announced once the seed has signed
  its list: ``adopt``.)
* **Sealed ``prefetch``.** The seed tells its learners of a blob it has just taken in; the first
  holders fetch it in the background at once, every other node when a neighbour announces it, from
  peers only. The learner's fetch then finds it in the store. Only a blob whose chunk list a sealed
  seed key signed is fetched this way.
* **Busy is an answer.** A node that cannot serve now (upload slots, the requester's rate, a pure
  taker while busy) says so at once; the requester asks another holder and comes back after a short,
  growing pause. Nothing waits for a timeout to find out.
* **Slowness is never a ban.** A request that gets no answer in the peer's deadline is asked for again
  elsewhere after the hedge time and the peer is left alone for a time that doubles (and, after three
  in a row, replaced as a neighbour); one delivery clears it. A ban is only for bytes that are provably
  wrong: a chunk that fails its digest in the signed list, a chunk list no sealed seed key signed, a
  frame that is not the protocol.
* **The seed is the fallback, as before.** Whatever is missing at ``peer_deadline_ms`` is taken from
  the seed with ``force``; when no seed answers, the caller uses the relay RPC.

What is unchanged from wire 1: the signed chunk list, the check of every chunk and of the whole blob,
the seed's budget and refills, tickets, the fairness limits, the store, the accounting.
"""
from __future__ import annotations

import hashlib
import json
import queue
import random
import socket
import struct
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Callable

from mesh.runtime.trunk_syncer import swarm as _s
from mesh.runtime.trunk_syncer.swarm import (FetchResult, SwarmError, SwarmNode, SwarmSeed, _digest, _recv_msg,
                                             _request_message, verify_chunk_list, verify_ticket)

_SEED_HELLO = b"mesh-trunk-swarm-seed-hello-v2\x00"
_ALL = -1                                    # a peer that says it holds every chunk of a blob


def _frame(header: dict, payload: bytes = b"") -> bytes:
    head = json.dumps(dict(header, n=len(payload)), separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(head)) + head + payload


def _send_timeout(sock: socket.socket, seconds: float) -> None:
    """A limit on SENDING only (a peer that stops reading must not hold a thread of ours for ever);
    reading blocks until a frame or the end of the connection."""
    sock.settimeout(None)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", int(seconds), int((seconds % 1) * 1e6)))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


class _Conn:
    """One persistent connection to a neighbour or a seed."""

    def __init__(self, sock: socket.socket, peer: int, addr: str, *, outbound: bool, seed: bool = False, exp_ms: int = 0) -> None:
        self.sock, self.peer, self.addr, self.outbound, self.seed = sock, int(peer), str(addr), bool(outbound), bool(seed)
        self.exp_ms = int(exp_ms)              # when the ticket the other end showed runs out (0: no auth)
        self.alive = True
        self.opened = time.monotonic()
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self._pending: dict[int, Callable[[dict | None, bytes], None]] = {}
        self._next = 1
        self.have: "OrderedDict[str, int]" = OrderedDict()   # what the other end announced: blob -> bits
        self.hold_until = 0.0                  # left alone until then (it did not answer)
        self.busy_until = 0.0                  # it said it was busy
        self.busy_n = 0
        self.inflight = 0

    def send_raw(self, frame: bytes) -> bool:
        if not self.alive:
            return False
        try:
            with self._wlock:
                self.sock.sendall(frame)
            return True
        except OSError:
            self.close()
            return False

    def send(self, header: dict, payload: bytes = b"") -> bool:
        return self.send_raw(_frame(header, payload))

    def call(self, header: dict, cb: Callable[[dict | None, bytes], None]) -> bool:
        """A request whose answer (or None when the connection ends first) goes to ``cb``."""
        with self._plock:
            if not self.alive:
                return False
            rid = self._next
            self._next += 1
            self._pending[rid] = cb
        if self.send(dict(header, id=rid)):
            return True
        with self._plock:
            self._pending.pop(rid, None)
        return False

    def take(self, rid: Any) -> Callable[[dict | None, bytes], None] | None:
        with self._plock:
            return self._pending.pop(rid, None) if isinstance(rid, int) else None

    def close(self) -> None:
        with self._plock:
            if not self.alive:
                return
            self.alive = False
            pending, self._pending = list(self._pending.values()), {}
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        for cb in pending:
            try:
                cb(None, b"")
            except Exception:  # noqa: BLE001
                pass

    def has(self, cid: str, i: int) -> bool:
        bits = self.have.get(cid, 0)
        return bits == _ALL or bool((bits >> i) & 1)

    def note_have(self, cid: str, bits: int, *, replace: bool = False) -> None:
        old = self.have.pop(cid, 0)
        self.have[cid] = bits if (replace or bits == _ALL) else (old if old == _ALL else (old | bits))
        while len(self.have) > 4096:
            self.have.popitem(last=False)


class _Req:
    __slots__ = ("i", "conn", "t_sent", "rto", "forced")

    def __init__(self, i: int, conn: _Conn, t_sent: float, rto: float, forced: bool = False) -> None:
        self.i, self.conn, self.t_sent, self.rto, self.forced = i, conn, t_sent, rto, forced


class _Fetch:
    def __init__(self, cid: str, t0: float) -> None:
        self.cid, self.t0 = cid, t0
        self.results: deque = deque()
        self.inflight: list[_Req] = []
        self.done = False
        self.first_have_t: float | None = None
        self.background = False                # a prefetch: peers only (and the seed for a first holder), no force
        self.cancel = False                    # the learner's own fetch of this blob takes over


# --------------------------------------------------------------------------
# the node
# --------------------------------------------------------------------------

def _close_listener(listener: socket.socket) -> None:
    """Close a listening socket whose accept loop runs in another thread, so that the port is free when this
    returns. On Linux ``close()`` alone leaves the socket bound while a thread still blocks in ``accept()`` on
    it (the blocked call holds it): a node or seed stopped and started again on the same port in one process
    then failed with "Address already in use". ``shutdown`` wakes that thread there; where a listening
    socket cannot be shut down (macOS: not connected) the error is ignored and ``close()`` wakes it."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        listener.close()
    except OSError:
        pass


class MeshNode(SwarmNode):
    """A learner's node on wire 2: same store, same checks, same accounting as ``SwarmNode``."""

    wire = 2

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = self.cfg
        self._mx = threading.RLock()
        self._cv = threading.Condition(self._mx)
        self._conns: dict[int, _Conn] = {}
        self._seed_conn: _Conn | None = None
        self._seed_i = 0
        self._seed_next_dial = 0.0
        self._known: dict[int, str] = {}
        self._fleet = 0
        self._avoid: dict[int, float] = {}
        self._refuse_until: dict[int, float] = {}      # peers whose connections are refused (frames that were not the protocol)
        self._adopting: dict[str, tuple[bytes, float, float]] = {}   # blobs from the relay RPC that wait for their signed list
        # sealed ``prefetch``: blobs a neighbour (or, for a first holder, the seed) announced are fetched in the
        # background before the learner asks for them
        self._wanted: set[str] = set()
        self._prefetch_q: "queue.Queue[str]" = queue.Queue()
        self._origin: "OrderedDict[str, FetchResult]" = OrderedDict()   # where a prefetched blob's bytes came from
        self._slow: dict[int, int] = {}
        self._fetching: dict[str, _Fetch] = {}
        self._stopping = threading.Event()
        self._listener: socket.socket | None = None
        self._k = int(cfg.neighbours)
        self._max_in = int(cfg.max_inbound or 2 * cfg.neighbours)
        self._next_members = 0.0
        self._next_members_all = 0.0
        # how long it took, on blobs nobody near had yet, until a neighbour announced one: (mean, deviation)
        # (before anything was seen: the base timeout)
        self._spread = (self._timeout_base_s / 2.0, self._timeout_base_s / 8.0)

    # -- life cycle --------------------------------------------------------------------------
    def start(self) -> str:
        listener = socket.create_server((self._bind_host, 0), backlog=128)
        self._listener = listener
        self.addr = f"{self._advertise_host}:{listener.getsockname()[1]}"
        threading.Thread(target=self._accept_loop, name=f"swarm2-accept-{self.node_id}", daemon=True).start()
        threading.Thread(target=self._keep_loop, name=f"swarm2-keep-{self.node_id}", daemon=True).start()
        if self.cfg.prefetch:
            for _ in range(4):
                threading.Thread(target=self._prefetch_loop, name=f"swarm2-pre-{self.node_id}", daemon=True).start()
        return self.addr

    # -- prefetch (sealed ``prefetch``) ------------------------------------------------------------
    def _want(self, cid: str) -> None:
        """Queue a blob somebody announced for a background fetch, once."""
        if not self.cfg.prefetch or self._stopping.is_set():
            return
        held = self._store.get(cid)
        if held is not None and held.have >= held.cl.n:
            return
        with self._mx:
            if cid in self._wanted or cid in self._fetching or len(self._wanted) >= 256:
                return
            self._wanted.add(cid)
        self._prefetch_q.put(cid)

    def _prefetch_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                cid = self._prefetch_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                held = self._store.get(cid)
                with self._mx:
                    busy = cid in self._fetching
                if not busy and not (held is not None and held.have >= held.cl.n):
                    self.stats.n("prefetch_started")
                    self.fetch(cid, deadline_s=min(1.5, self.cfg.peer_deadline_ms / 1000.0), _background=True)
            except Exception:  # noqa: BLE001 - a prefetch that fails costs nothing: the learner's fetch does the work
                self.counters["prefetch_errors"] += 1
            finally:
                with self._mx:
                    self._wanted.discard(cid)

    def _from_prefetch(self, cid: str, res: FetchResult, t0: float) -> FetchResult | None:
        """The learner asks for a blob: when a prefetch already brought it, it is returned from the store
        (with the account of where its bytes came from); when a prefetch of it is under way it is given a
        moment and then told to stop, and what it brought so far is carried into this fetch."""
        with self._cv:
            bg = self._fetching.get(cid)
            if bg is not None and bg.background and not bg.done:
                self.stats.n("fetch_found_a_prefetch_under_way")
                end = time.monotonic() + 0.05
                while not bg.done and time.monotonic() < end:
                    self._cv.wait(0.005)
                if not bg.done:
                    bg.cancel = True
                    end = time.monotonic() + 0.5
                    while not bg.done and time.monotonic() < end:
                        self._cv.wait(0.01)
            prev = self._origin.pop(cid, None)
        if prev is not None:
            for name in ("bytes_peer", "bytes_seed", "bytes_seed_forced", "bytes_wasted", "chunks_peer", "chunks_seed",
                         "chunks_seed_forced", "banned_garbage", "timeouts"):
                setattr(res, name, int(getattr(res, name)) + int(getattr(prev, name)))
        held = self._store.get(cid)
        if held is not None and held.have >= held.cl.n and not isinstance(held.chunks, _s._FileChunks):
            blob = b"".join(held.chunks)  # type: ignore[arg-type]
            if _s.cid_of(blob) == cid:
                res.blob = blob
                res.seconds = time.monotonic() - t0
                self.stats.n("fetch_found_prefetched")
                self.stats.t("fetch_total", res.seconds)
                return res
        return None

    def stop(self) -> None:
        self._stopping.set()
        if self._listener is not None:
            _close_listener(self._listener)
            self._listener = None
        with self._mx:
            conns = list(self._conns.values()) + ([self._seed_conn] if self._seed_conn is not None else [])
            self._conns.clear()
            self._seed_conn = None
        for c in conns:
            c.close()

    # -- connections ---------------------------------------------------------------------------
    def _hello(self, to_addr: str, op: str = "hello", nonce: str | None = None) -> dict:
        ts = int(time.time() * 1000)
        nonce = nonce or "%016x" % self._rng.getrandbits(64)
        head: dict[str, Any] = {"op": op, "v": 2, "from": self.node_id, "addr": self.addr, "ts": ts, "to": str(to_addr), "nonce": nonce}
        if self.cfg.auth:
            ticket = self._my_ticket()
            if ticket is None:
                raise SwarmError("no ticket")
            head["tk"] = ticket
            head["sig"] = self._sign(_request_message(self.run_id, self.node_id, str(to_addr), op, "", -1, self.addr, ts, nonce))
        return head

    def _check_hello_ok(self, head: dict, *, expect: int | None, nonce: str, seed: bool) -> tuple[int, int] | None:
        """(the other end's node id, when its ticket runs out) when its answer to our hello holds."""
        if head.get("op") != "hello_ok":
            return None
        if not self.cfg.auth:
            return int(head.get("from", 0) or 0), 0
        from nacl.exceptions import BadSignatureError
        from nacl.signing import VerifyKey
        try:
            if seed:
                pub = bytes.fromhex(str(head.get("pub", "")))
                if pub not in self.cfg.seed_keys:
                    return None
                VerifyKey(pub).verify(_SEED_HELLO + f"{self.run_id}\x00{nonce}\x00{self.node_id}".encode(), bytes.fromhex(str(head.get("sig", ""))))
                return 0, 0
            now_ms = int(time.time() * 1000)
            node, pub, exp = verify_ticket(head.get("tk"), self.cfg.seed_keys, run_id=self.run_id, now_ms=now_ms)
            if expect is not None and node != expect:
                return None
            ts = int(head.get("ts", 0))
            if abs(now_ms - ts) > 1000 * self.cfg.clock_skew_s:
                return None
            VerifyKey(pub).verify(_request_message(self.run_id, node, self.addr, "hello_ok", "", -1, str(head.get("addr", "")), ts, nonce),
                                  bytes.fromhex(str(head.get("sig", ""))))
            return int(node), int(exp)
        except (SwarmError, BadSignatureError, KeyError, TypeError, ValueError):
            return None

    def _dial(self, peer: int | None, addr: str, *, seed: bool = False) -> _Conn | None:
        kind = "seed" if seed else "peer"
        host, _, port = str(addr).rpartition(":")
        t0 = time.monotonic()
        sock = None
        try:
            hello = self._hello(addr)
            sock = socket.create_connection((host, int(port)), timeout=max(self.io_timeout_s, 2.0))
            sock.settimeout(max(self.io_timeout_s, 2.0))
            sock.sendall(_frame(hello))
            head, _b = _recv_msg(sock)
        except (OSError, SwarmError, ValueError) as exc:
            self.stats.n(f"cli_dial_{kind}_failed_{_s._failure_kind(exc)}")
            if sock is not None:
                sock.close()
            return None
        got = self._check_hello_ok(head, expect=peer, nonce=str(hello["nonce"]), seed=seed)
        if got is None:
            self.stats.n(f"cli_dial_{kind}_refused_{str(head.get('why', 'auth'))[:16]}")
            sock.close()
            return None
        _send_timeout(sock, 5.0)
        conn = _Conn(sock, 0 if seed else got[0], addr, outbound=True, seed=seed, exp_ms=got[1])
        self.stats.n(f"cli_connections_{kind}")
        self.stats.t(f"cli_dial_{kind}", time.monotonic() - t0)
        if not seed and not self._register(conn):
            conn.close()
            return None
        threading.Thread(target=self._read_loop, args=(conn,), name=f"swarm2-r-{self.node_id}", daemon=True).start()
        if not seed:
            self._tell_recent(conn)
        return conn

    def _tell_recent(self, conn: _Conn) -> None:
        """A new neighbour is told the blobs this node holds whole (the newest 256), so that neither end
        has to ask about what was published before they met."""
        whole = [cid for cid in self._store.cids()[-256:] if (lambda h: h is not None and h.have >= h.cl.n)(self._store.get(cid))]
        if whole:
            conn.send({"op": "haves", "cids": whole})

    def _register(self, conn: _Conn) -> bool:
        """One connection per pair of nodes: when both dialled, the one the smaller id dialled stays."""
        with self._mx:
            if self._stopping.is_set():
                return False
            old = self._conns.get(conn.peer)
            if old is not None and old.alive and old.outbound != conn.outbound:
                new_wins = (conn.outbound and self.node_id < conn.peer) or (not conn.outbound and conn.peer < self.node_id)
                if not new_wins:
                    return False
            self._conns[conn.peer] = conn
            self.stats.top("conns_open", len(self._conns))
        if old is not None and old is not conn:
            old.close()
        return True

    def _accept_loop(self) -> None:
        listener = self._listener
        while not self._stopping.is_set() and listener is not None:
            try:
                sock, _addr = listener.accept()
            except OSError:
                return
            self.stats.n("srv_accepts")
            q = _s._listen_queue(listener)
            if q >= 0:
                self.stats.top("srv_listen_queue_after_accept", q)
            threading.Thread(target=self._inbound, args=(sock,), name=f"swarm2-in-{self.node_id}", daemon=True).start()

    def _inbound(self, sock: socket.socket) -> None:
        try:
            sock.settimeout(max(self.io_timeout_s, 2.0))
            head, _b = _recv_msg(sock)
            if head.get("op") != "hello":
                sock.close()
                return
            peer = self._requester(head)
            why = ""
            if peer is None:
                self.counters["refused_auth"] += 1
                why = "auth"
            elif peer == self.node_id or self._refuse_until.get(peer, 0.0) > time.monotonic():
                # (a peer banned for garbage is still SERVED: it is never asked for anything again, but
                # an admitted learner that this node refused would take its bytes from the trusted seed)
                why = "no"
            else:
                with self._mx:
                    n_in = sum(1 for c in self._conns.values() if not c.outbound and c.alive)
                    if n_in >= self._max_in and peer not in self._conns:
                        why = "full"
            if why:
                self.stats.n(f"srv_hello_refused_{why}")
                sock.sendall(_frame({"op": "hello_no", "why": why}))
                sock.close()
                return
            exp = 0
            if self.cfg.auth:
                exp = int(self._tickets_seen.get(str((head.get("tk") or {}).get("s", "")), (0, b"", 0))[2])
            conn = _Conn(sock, int(peer), str(head.get("addr", "")), outbound=False, exp_ms=exp)
            if not self._register(conn):
                sock.sendall(_frame({"op": "hello_no", "why": "dup"}))
                sock.close()
                return
            answer = self._hello(str(head.get("addr", "")), op="hello_ok", nonce=str(head.get("nonce", "")))
            sock.sendall(_frame(answer))
            _send_timeout(sock, 5.0)
            self._tell_recent(conn)
        except (OSError, SwarmError, ValueError):
            try:
                sock.close()
            except OSError:
                pass
            return
        self._read_loop(conn)

    def _read_loop(self, conn: _Conn) -> None:
        violation = False
        try:
            while conn.alive:
                head, body = _recv_msg(conn.sock)
                if not isinstance(head, dict):
                    raise ValueError("frame")
                rid = head.get("re")
                if rid is not None:
                    cb = conn.take(rid)
                    if cb is not None:
                        cb(head, body)
                    continue
                self._on_message(conn, head, body)
        except (ValueError, struct.error):
            violation = conn.alive                       # a frame that is not the protocol
        except (OSError, SwarmError):
            pass
        finally:
            conn.close()
            with self._cv:
                if self._conns.get(conn.peer) is conn:
                    del self._conns[conn.peer]
                if self._seed_conn is conn:
                    self._seed_conn = None
                if violation and not conn.seed:
                    self._banned[conn.peer] = time.monotonic() + float(self.cfg.ban_s)
                    self._refuse_until[conn.peer] = self._banned[conn.peer]
                    self._note_ban(conn.peer, "protocol")
                    self.counters["banned_protocol"] += 1
                self._cv.notify_all()

    def _peer_conns(self) -> list[_Conn]:
        return [c for c in self._conns.values() if c.alive]

    def _seed(self) -> _Conn | None:
        """The connection to a seed, dialled when there is none (the next seed in this node's order when
        one does not answer)."""
        conn = self._seed_conn
        if conn is not None and conn.alive:
            return conn
        now = time.monotonic()
        with self._mx:
            if now < self._seed_next_dial or self._stopping.is_set():
                return None
            self._seed_next_dial = now + 0.5
        order = self._seed_order()
        for k in range(len(order)):
            addr = order[(self._seed_i + k) % len(order)]
            conn = self._dial(None, addr, seed=True)
            if conn is not None:
                with self._mx:
                    self._seed_i = (self._seed_i + k) % len(order)
                    self._seed_conn = conn
                return conn
            self.counters["seed_unreachable"] += 1
        return None

    def _members(self, now: float) -> None:
        """Register this node's address with the tracker and learn members to dial and the fleet's size."""
        want = {"op": "members", "addr": self.addr, "max": 3 * self._k}
        heads: list[dict] = []
        seed = self._seed()
        if seed is not None:
            box: list = []
            ev = threading.Event()
            if seed.call(want, lambda h, _b: (box.append(h), ev.set())):
                ev.wait(max(self.io_timeout_s, 2.0))
                if box and box[0]:
                    heads.append(box[0])
        if now >= self._next_members_all:
            # the other seeds keep their own table: tell them too, now and then (one signed request each)
            self._next_members_all = now + 30.0
            for addr in self.seeds:
                if seed is not None and addr == seed.addr:
                    continue
                try:
                    head, _b, _n = self._ask(addr, dict(want, **{"from": self.node_id}), timeout_s=max(self.io_timeout_s, 2.0))
                    heads.append(head)
                except (OSError, SwarmError, ValueError):
                    pass
        with self._mx:
            for head in heads:
                if not head.get("ok"):
                    continue
                for node, addr in head.get("peers", ()):
                    if int(node) != self.node_id:
                        self._known[int(node)] = str(addr)
            counts = [int(h.get("count", 0) or 0) for h in heads if h.get("ok")]
            if counts:
                self._fleet = max(1, max(counts))
            while len(self._known) > 4096:
                self._known.pop(next(iter(self._known)))

    def _keep_loop(self) -> None:
        """Keeps the neighbour set: the ticket, the seed connection, the members, the dials."""
        while not self._stopping.is_set():
            try:
                now = time.monotonic()
                with self._mx:
                    out = sum(1 for c in self._conns.values() if c.outbound and c.alive)
                    total = len(self._conns)
                if now >= self._next_members:
                    self._members(now)
                    self._next_members = now + (1.0 if out < self._k else 30.0)
                if out < self._k and total < self._k + self._max_in:
                    with self._mx:
                        cands = [(n, a) for n, a in self._known.items() if n not in self._conns and not self._is_banned(n)
                                 and self._avoid.get(n, 0.0) <= now]
                    self._rng.shuffle(cands)
                    for node, addr in cands[:max(1, self._k - out)]:
                        if self._stopping.is_set():
                            break
                        if self._dial(node, addr) is None:
                            self._avoid[node] = time.monotonic() + 2.0
                if self._adopting:
                    self._adopt_tick(time.monotonic())
                if self.cfg.auth:
                    now_ms = int(time.time() * 1000)
                    with self._mx:
                        stale = [c for c in self._conns.values() if c.exp_ms and c.exp_ms < now_ms]
                    for c in stale:
                        c.close()                         # its ticket ran out: it dials again with a new one
            except Exception:  # noqa: BLE001 - the keeper must not die
                self.counters["keep_errors"] += 1
            self._stopping.wait(0.1 if self._adopting else (0.25 if not self._conns else 0.5))

    # -- what the other end asks of this node ------------------------------------------------------
    def _bits_of(self, held: Any) -> int:
        bits = 0
        for i, c in enumerate(held.chunks):
            if c is not None and c is not False:
                bits |= 1 << i
        return bits

    def _on_message(self, conn: _Conn, head: dict, body: bytes) -> None:
        op = head.get("op")
        cid = str(head.get("cid", ""))
        if conn.seed:
            # the seed tells its learners of a blob it has just taken in (sealed prefetch): the first holders
            # fetch it at once, everybody else when a neighbour announces it
            if op == "new" and self.cfg.prefetch and cid and self._first_holder(cid):
                self._want(cid)
            return
        if op == "have":
            if head.get("all"):
                bits = _ALL
            elif "bits" in head:
                bits = int(str(head["bits"]), 16)
            else:
                bits = 0
                for i in head.get("i", ()):
                    bits |= 1 << int(i)
            with self._cv:
                conn.note_have(cid, bits, replace="bits" in head)
                f = self._fetching.get(cid)
                if f is not None:
                    if f.first_have_t is None:
                        f.first_have_t = time.monotonic()
                    self._cv.notify_all()
            if f is None and bits and self.cfg.prefetch and not self._is_banned(conn.peer):
                self._want(cid)                      # sealed prefetch: fetched in the background, from peers
            return
        if op == "haves":
            with self._cv:
                for c in list(head.get("cids", ()))[:256]:
                    conn.note_have(str(c), _ALL)
                self._cv.notify_all()
            return
        if op == "q":
            held = self._store.get(cid)
            if held is not None and held.have > 0:
                conn.send({"op": "have", "cid": cid, "bits": "%x" % self._bits_of(held)})
            return
        rid = head.get("id")
        if op == "man":
            held = self._store.get(cid)
            if held is None:
                conn.send({"re": rid, "ok": False, "why": "missing"})
            else:
                conn.send({"re": rid, "ok": True}, held.signed)
                self.counters["chunk_lists_served"] += 1
            return
        if op == "get":
            self._on_get(conn, head, rid)
            return
        if rid is not None:
            conn.send({"re": rid, "ok": False, "why": "unknown_op"})

    def _on_get(self, conn: _Conn, head: dict, rid: Any) -> None:
        t0 = time.monotonic()
        try:
            if time.time() - float(head["tq"]) > float(head["dl"]):
                self.stats.n("srv_get_read_after_requester_gave_up")
        except (KeyError, TypeError, ValueError):
            pass
        data, why = self._chunk_for(head)
        requester = conn.peer
        if data is None:
            conn.send({"re": rid, "ok": False, "why": why})
            return
        if not self._allow_rate(requester):
            self.counters["refused_rate"] += 1
            conn.send({"re": rid, "ok": False, "why": "rate"})
            return
        with self._lock:
            contended = self._busy_slots * 2 > self.cfg.upload_slots
            owes = self._given[requester] - self._taken[requester]
            full = self._busy_slots >= self.cfg.upload_slots
            choked = contended and owes > self.cfg.free_chunks
            if not full and not choked:
                self._busy_slots += 1
        if choked or full:
            # said at once: the requester asks another holder now instead of waiting for a timeout
            self.counters["refused_choked" if choked else "refused_busy"] += 1
            conn.send({"re": rid, "ok": False, "why": "choked" if choked else "busy"})
            return
        try:
            if conn.send({"re": rid, "ok": True}, data):
                with self._lock:
                    self._given[requester] += 1
                self.counters["chunks_served"] += 1
                self.counters["bytes_served"] += len(data)
        finally:
            with self._lock:
                self._busy_slots -= 1
        self.stats.t("srv_get_serve", time.monotonic() - t0)
        self.stats.n("srv_get_requests")

    # -- what this node learned of its peers -------------------------------------------------------
    def _good(self, conn: _Conn, seconds: float) -> None:
        """A valid chunk arrived: the peer is cleared and its deadline follows the latency seen."""
        peer = conn.peer
        with self._mx:
            self._slow.pop(peer, None)
            conn.hold_until = 0.0
            conn.busy_n = 0
            srtt, var = self._srtt.get(peer, (seconds, seconds / 2.0))
            var = 0.75 * var + 0.25 * abs(srtt - seconds)
            srtt = 0.875 * srtt + 0.125 * seconds
            self._srtt[peer] = (srtt, var)
            self._rto[peer] = min(self._timeout_max_s, max(self._timeout_base_s, srtt + 4.0 * var))
            if len(self._rto) > 8192:
                self._rto.clear()
                self._srtt.clear()
        self.stats.t("cli_peer_get_total", seconds)

    def _no_answer(self, conn: _Conn, res: FetchResult | None) -> None:
        """A request to a peer ran past its deadline. Never a ban: the peer's deadline doubles, it is left
        alone for a time that doubles with every such request in a row (up to ``ban_s``), and after three
        in a row it is replaced as a neighbour (and may be dialled again when its pause is over)."""
        peer = conn.peer
        now = time.monotonic()
        with self._mx:
            self.counters["peer_timeouts"] += 1
            if res is not None:
                res.timeouts += 1
            n = self._slow.get(peer, 0) + 1
            self._slow[peer] = n
            self._rto[peer] = min(self._timeout_max_s, 2.0 * self._rto.get(peer, self._timeout_base_s))
            pause = min(float(self.cfg.ban_s), self._timeout_base_s * 2.0 ** min(n, 30))
            conn.hold_until = now + pause
            self.counters["peer_pauses"] += 1
            drop = n >= 3
            if drop:
                self._avoid[peer] = now + pause
                self.counters["neighbours_replaced_for_not_answering"] += 1
            if len(self._slow) > 8192:
                self._slow.clear()
        if drop:
            conn.close()

    def _hedge_s(self) -> float:
        """After this long without an answer a chunk is asked for once more, elsewhere: four times the
        typical latency of the peers heard from, between 20 ms and the base timeout."""
        with self._mx:
            typical = sorted(v[0] for v in self._srtt.values())
        if len(typical) < 3:
            return self._timeout_base_s / 4.0
        return min(self._timeout_base_s, max(0.02, 4.0 * typical[len(typical) // 2]))

    def _first_wait_s(self) -> float:
        """How long a node that is not a first holder waits for a neighbour to announce a new blob before
        it turns to the seed: what that took before, plus four deviations, between 20 ms and the base
        timeout, and a random half on top so that the waiting nodes do not all turn at once."""
        mean, dev = self._spread
        wait = min(self._timeout_base_s, max(0.02, mean + 4.0 * dev))
        return wait * (1.0 + 0.5 * self._rng.random())

    def _first_holder(self, cid: str) -> bool:
        """Whether this node takes ``cid`` from the seed without waiting: a hash of the blob's id and the
        node's id under ``first_holders x seeds / fleet`` (every node when the fleet's size is unknown)."""
        fleet = self._fleet
        if fleet <= 0:
            return True
        want = float(self.cfg.first_holders or max(2, 2 * self.cfg.seed_copies)) * max(1, len(self.seeds))
        h = int.from_bytes(hashlib.blake2b(f"{cid}/{self.node_id}".encode(), digest_size=8).digest(), "big") / float(1 << 64)
        return h < want / float(fleet)

    def _push_have(self, cid: str, n: int, new: list[int], held: Any) -> None:
        if not new:
            return
        if n <= 256:
            frame = _frame({"op": "have", "cid": cid, "bits": "%x" % self._bits_of(held)})
        else:
            frame = _frame({"op": "have", "cid": cid, "i": list(new)})
        with self._mx:
            conns = self._peer_conns()
        for c in conns:
            c.send_raw(frame)
        self.stats.n("have_frames_sent", len(conns))

    def _ban_garbage(self, conn: _Conn, res: FetchResult | None, n_bytes: int, why: str = "garbage") -> None:
        with self._mx:
            if self._banned.get(conn.peer) != float("inf"):
                self._banned[conn.peer] = float("inf")
                self._note_ban(conn.peer, why)
                self.counters["banned_garbage"] += 1
            if res is not None:
                res.banned_garbage += 1
                res.bytes_wasted += n_bytes

    # -- fetching ----------------------------------------------------------------------------------
    def hold(self, blob: bytes, signed_chunk_list: bytes) -> None:
        super().hold(blob, signed_chunk_list)
        held = self._store.get(_s.cid_of(blob))
        if held is not None:
            self._push_have(held.cl.cid, held.cl.n, list(range(held.cl.n)), held)

    def adopt(self, cid: str, blob: bytes) -> None:
        """A blob this node took from the relay RPC because the swarm did not have it yet. The node keeps
        it for a few seconds and asks its seed for the signed chunk list; when the list comes (and is the
        list of exactly this blob) the node holds the blob and announces it like any other."""
        if self._store.get(cid) is not None:
            return
        with self._mx:
            self._adopting[str(cid)] = (bytes(blob), time.monotonic(), 0.0)
            while len(self._adopting) > 64:
                self._adopting.pop(next(iter(self._adopting)))

    def _adopt_tick(self, now: float) -> None:
        with self._mx:
            due = [(cid, blob) for cid, (blob, t0, nxt) in self._adopting.items() if nxt <= now and now - t0 <= 10.0]
            for cid in [c for c, (_b, t0, _n) in self._adopting.items() if now - t0 > 10.0]:
                self._adopting.pop(cid, None)
            for cid, _blob in due:
                blob, t0, _nxt = self._adopting[cid]
                self._adopting[cid] = (blob, t0, now + 0.2)
        if not due:
            return
        seed = self._seed()
        if seed is None:
            return

        def got(cid: str, blob: bytes) -> Callable[[dict | None, bytes], None]:
            def answer(head: dict | None, body: bytes) -> None:
                if head is None or not head.get("ok"):
                    return
                try:
                    SwarmNode.hold(self, blob, body)       # checks the list against the sealed keys and the blob
                except (SwarmError, ValueError):
                    self.counters["bad_chunk_list"] += 1
                    return
                with self._mx:
                    self._adopting.pop(cid, None)
                self.counters["blobs_adopted"] += 1
                held = self._store.get(cid)
                if held is not None:
                    self._push_have(cid, held.cl.n, list(range(held.cl.n)), held)
            return answer

        for cid, blob in due:
            seed.call({"op": "manifest", "cid": cid}, got(cid, blob))

    def hold_file(self, path: str, signed_chunk_list: bytes) -> str:
        cid = super().hold_file(path, signed_chunk_list)
        held = self._store.get(cid)
        if held is not None:
            frame = _frame({"op": "have", "cid": cid, "all": True})
            for c in self._peer_conns():
                c.send_raw(frame)
        return cid

    def _chunk_list(self, f: _Fetch, res: FetchResult, until: float, first: bool) -> tuple[Any, bytes] | None:
        """The signed chunk list of ``f.cid``: from a neighbour that announced the blob, else from the seed.
        The list is one small answer on a connection that is already open, so a node that knows no holder
        asks its seed for it at once (it is the CHUNKS that only first holders take from the seed at once).
        When the seed does not hold the blob yet and no neighbour announced it, the blob is not in the swarm:
        after ``seed_wait_ms`` the node gives up and its caller uses the relay RPC, as it would without the
        swarm, instead of waiting for the seed to catch up with its relay."""
        cid = f.cid
        held = self._store.get(cid)
        if held is not None:
            return held.cl, held.signed
        with self._mx:
            known = any(c.have.get(cid) for c in self._peer_conns())
        self.stats.n("fetch_started_with_a_holder_known" if known else "fetch_started_with_no_holder_known")
        hedge = self._hedge_s()
        # a neighbour that announced it is asked first, and the seed 10 ms later if no list has come: a peer
        # that announces what it does not hold must not be what decides whether the swarm has the blob
        seed_at = f.t0 if not known else f.t0 + min(hedge, 0.01)
        hard_until = max(until, f.t0 + 0.05)                 # an answer on its way is waited for this long
        queried = False
        seed_retry = 0.0
        seed_unknown = 0
        tried: set[int] = set()
        out: deque = deque()
        asked: list[tuple[float, _Conn]] = []

        def cb(conn: _Conn) -> Callable[[dict | None, bytes], None]:
            def got(head: dict | None, body: bytes) -> None:
                with self._cv:
                    out.append((conn, head, body))
                    self._cv.notify_all()
            return got

        while True:
            with self._cv:
                batch = list(out)
                out.clear()
            for conn, head, body in batch:
                asked[:] = [a for a in asked if a[1] is not conn]
                if head is None:
                    continue
                if conn.seed:
                    self.counters["bytes_seed_control"] += len(body)
                if not head.get("ok"):
                    if conn.seed:
                        # the seed does not hold the blob yet (it follows its relay): asked again after
                        # 20 ms, 40 ms, ... 320 ms
                        seed_unknown += 1
                        seed_retry = time.monotonic() + 0.01 * 2.0 ** min(seed_unknown, 5)
                        with self._mx:
                            announced = any(c.have.get(cid) and not self._is_banned(c.peer) and c.peer not in tried
                                            for c in self._peer_conns())
                        if not announced and time.monotonic() >= until:
                            self.stats.n("fetch_gave_up_seed_does_not_hold_it_yet")
                            return None
                    continue
                try:
                    return verify_chunk_list(body, self.cfg.seed_keys, expect_cid=cid), body
                except SwarmError:
                    self.counters["bad_chunk_list"] += 1
                    if not conn.seed:
                        self._ban_garbage(conn, res, len(body), "bad_chunk_list")
            now = time.monotonic()
            if now >= hard_until or self._stopping.is_set() or f.cancel:
                return None
            for a in list(asked):
                if not a[1].seed and now - a[0] >= float(self._rto.get(a[1].peer, self._timeout_base_s)):
                    asked.remove(a)
                    self._no_answer(a[1], res)
            target: _Conn | None = None
            if not queried and now >= seed_at:
                # nobody near announced it in the time that usually takes: ask the neighbours once what they
                # hold of it (a blob from before this node met them), and turn to the seed
                queried = True
                with self._mx:
                    conns = [] if any(c.have.get(cid) for c in self._peer_conns()) else self._peer_conns()
                if conns:
                    ask = _frame({"op": "q", "cid": cid})
                    for c in conns:
                        c.send_raw(ask)
                    self.stats.n("q_frames_sent", len(conns))
            with self._cv:
                waiting = [a for a in asked if now - a[0] < hedge]
                if not waiting:
                    cands = [c for c in self._peer_conns() if c.have.get(cid) and c.peer not in tried
                             and c.hold_until <= now and not self._is_banned(c.peer)]
                    if cands:
                        target = self._rng.choice(cands)
                        tried.add(target.peer)
            if target is None and now >= seed_at and now >= seed_retry and not any(a[1].seed for a in asked):
                target = self._seed()
                if target is None:
                    seed_retry = now + 0.1
            if target is not None:
                if target.call({"op": "man", "cid": cid} if not target.seed else {"op": "manifest", "cid": cid}, cb(target)):
                    asked.append((now, target))
                    if target.seed:
                        seed_retry = now + hedge
                continue
            with self._cv:
                if not out:
                    nxt = min([hard_until, seed_at if seed_at > now else hard_until, seed_retry if seed_retry > now else hard_until]
                              + [a[0] + hedge for a in asked])
                    self._cv.wait(timeout=max(0.002, min(0.05, nxt - now)))

    def fetch(self, cid: str, *, wait_manifest_s: float | None = None, dest: str | None = None,
              deadline_s: float | None = None, _background: bool = False) -> FetchResult:
        cfg = self.cfg
        res = FetchResult(blob=None)
        t0 = time.monotonic()
        if cfg.prefetch and not _background and dest is None:
            got = self._from_prefetch(cid, res, t0)          # (what a stopped prefetch brought is then in ``res``)
            if got is not None:
                return got
        deadline = t0 + (cfg.peer_deadline_ms / 1000.0 if deadline_s is None else float(deadline_s))
        f = _Fetch(cid, t0)
        f.background = bool(_background)
        first = self._first_holder(cid)
        with self._cv:
            if _background and cid in self._fetching:
                return res                           # the learner's own fetch of this blob is under way
            self._fetching[cid] = f
            known0 = sum(1 for c in self._peer_conns() if c.have.get(cid))
            res.peers_seen = len(self._conns)
        self.stats.t("fetch_holders_known_at_start_count", known0 / 1000.0)
        try:
            wait_manifest = t0 + (min(cfg.seed_wait_ms, cfg.peer_deadline_ms) / 1000.0 if wait_manifest_s is None
                                  else float(wait_manifest_s))
            man = self._chunk_list(f, res, wait_manifest, first)
            if man is None:
                res.why = "no_chunk_list"
                res.seconds = time.monotonic() - t0
                return res
            cl, signed = man
            self.stats.t("fetch_chunk_list", time.monotonic() - t0)
            held = self._store.begin(cl, signed, path=dest)
            self._fetch_chunks(f, res, cl, held, deadline, first)
        finally:
            with self._cv:
                f.done = True
                if self._fetching.get(cid) is f:
                    self._fetching.pop(cid, None)
                for req in f.inflight:
                    req.conn.inflight -= 1
                f.inflight.clear()
                if _background:
                    # where this blob's bytes came from, for the learner's fetch that will find it in the store
                    self._origin[cid] = res
                    while len(self._origin) > 4096:
                        self._origin.popitem(last=False)
                self._cv.notify_all()
        if _background:
            self.stats.t("prefetch_total", time.monotonic() - t0)
        if not _background and known0 == 0 and f.first_have_t is not None:
            # how long a blob nobody near had took to appear at a neighbour: the wait of the next one follows it
            sample = max(0.0, f.first_have_t - t0)
            mean, dev = self._spread
            self._spread = (0.875 * mean + 0.125 * sample, 0.75 * dev + 0.25 * abs(mean - sample))
            self.stats.t("fetch_first_neighbour_announced_after", sample)
        res.used_deadline = (not _background) and time.monotonic() >= deadline
        res.seconds = time.monotonic() - t0
        if not _background:
            self.stats.t("fetch_total", res.seconds)
        self.stats.top("process_open_files", _s._fd_count())
        self.stats.top("process_threads", threading.active_count())
        if any(c is None or c is False for c in held.chunks):
            res.why = "incomplete"
            return res
        if isinstance(held.chunks, _s._FileChunks):
            whole = hashlib.blake2b(digest_size=32)
            with open(held.chunks.path, "rb") as fh:
                for piece in iter(lambda: fh.read(1 << 20), b""):
                    whole.update(piece)
            if "b2:" + whole.hexdigest() != cid:
                res.why = "blob_does_not_match_its_content_id"
                return res
            res.path = held.chunks.path
        else:
            blob = b"".join(held.chunks)  # type: ignore[arg-type]
            if _s.cid_of(blob) != cid:
                res.why = "blob_does_not_match_its_content_id"
                return res
            if _background:
                self.stats.n("prefetch_complete")
            else:
                res.blob = blob
        for name in ("bytes_peer", "bytes_seed", "bytes_seed_forced", "bytes_wasted", "chunks_peer", "chunks_seed",
                     "chunks_seed_forced"):
            self.counters[name] += int(getattr(res, name))
        return res

    def _fetch_chunks(self, f: _Fetch, res: FetchResult, cl: Any, held: Any, deadline: float, first: bool) -> None:
        cfg = self.cfg
        cid = f.cid
        missing = {i for i in range(cl.n) if held.chunks[i] is None or held.chunks[i] is False}
        seed_refused: dict[int, float] = {}
        seed_missing = 0
        seed_hold = 0.0
        seed_at = f.t0 if first else f.t0 + self._first_wait_s()
        seed_fail = 0
        hedge = self._hedge_s()

        def cb(req: _Req) -> Callable[[dict | None, bytes], None]:
            def got(head: dict | None, body: bytes) -> None:
                t_done = time.monotonic()
                with self._cv:
                    if not f.done:
                        f.results.append((req, head, body, t_done))
                        self._cv.notify_all()
                        return
                # the fetch is over: a late valid chunk still clears its peer
                if head is not None and head.get("ok") and not req.conn.seed and len(body) == cl.chunk_len(req.i) \
                        and _digest(body) == cl.digests[req.i]:
                    self._good(req.conn, t_done - req.t_sent)
            return got

        while True:
            with self._cv:
                batch = list(f.results)
                f.results.clear()
            new: list[int] = []
            for req, head, body, t_done in batch:
                conn, i = req.conn, req.i
                with self._mx:
                    if req in f.inflight:
                        f.inflight.remove(req)
                        conn.inflight -= 1
                if head is None:
                    if conn.seed:
                        seed_fail += 1
                    continue
                if not head.get("ok"):
                    why = str(head.get("why", "")) or "unknown"
                    now = time.monotonic()
                    if conn.seed:
                        self.counters[f"seed_refused_{why}"] += 1
                        if why == "missing":
                            # the seed does not hold this blob (yet: it follows its relay, and the chunk list
                            # may have come from a neighbour whose seed was earlier): NO chunk of this blob is
                            # asked of it for 20 ms, 40 ms, ... 320 ms
                            seed_missing += 1
                            seed_hold = now + 0.01 * 2.0 ** min(seed_missing, 5)
                        else:
                            seed_refused[i] = now + 0.3 * (1.0 + self._rng.random())
                    else:
                        self.counters[f"peer_refused_{why}"] += 1
                        with self._mx:
                            if why == "missing":
                                bits = conn.have.get(cid, 0)
                                conn.have[cid] = 0 if bits == _ALL else bits & ~(1 << i)
                            else:
                                conn.busy_n = min(conn.busy_n + 1, 6)
                                conn.busy_until = now + min(0.3, 0.005 * 2.0 ** conn.busy_n) * (0.5 + self._rng.random())
                    continue
                if len(body) != cl.chunk_len(i) or _digest(body) != cl.digests[i]:
                    if conn.seed:
                        seed_fail += 1
                        res.bytes_wasted += len(body)
                    else:
                        self._ban_garbage(conn, res, len(body))
                    continue
                if not conn.seed:
                    self._good(conn, t_done - req.t_sent)
                fresh = self._store.put_chunk(held, i, body)
                with self._mx:
                    if not conn.seed:
                        self._taken[conn.peer] += 1
                    missing.discard(i)                   # it is in the store, whoever brought it
                    if not fresh:
                        res.bytes_wasted += len(body)
                        self.counters["bytes_duplicate_chunks"] += len(body)
                        continue
                    new.append(i)
                    if not conn.seed:
                        res.bytes_peer += len(body)
                        res.chunks_peer += 1
                    elif head.get("forced"):
                        res.bytes_seed_forced += len(body)
                        res.chunks_seed_forced += 1
                    else:
                        res.bytes_seed += len(body)
                        res.chunks_seed += 1
            self._push_have(cid, cl.n, new, held)
            if isinstance(held.chunks, list):
                # another fetch of the same blob on this node (a prefetch, a second caller) may have stored
                # chunks meanwhile: what is in the store is not asked for
                missing.difference_update([i for i in missing if held.chunks[i] is not None])
            if not missing:
                return
            now = time.monotonic()
            late = now >= deadline
            if self._stopping.is_set() or now > deadline + 30.0 or (late and seed_fail >= 3):
                return
            if f.cancel or (f.background and late):
                return                                   # a prefetch never forces: the learner's own fetch may
            seed = None
            sends: list[tuple[_Req, dict]] = []
            with self._cv:
                # requests past their peer's deadline: counted, the peer paused; they stay answerable
                for req in list(f.inflight):
                    if now - req.t_sent >= req.rto:
                        f.inflight.remove(req)
                        req.conn.inflight -= 1
                        if req.conn.seed:
                            seed_fail += 1
                        else:
                            self._no_answer(req.conn, res)
                per_chunk: dict[int, list[_Req]] = defaultdict(list)
                for req in f.inflight:
                    per_chunk[req.i].append(req)
                young = sum(1 for req in f.inflight if now - req.t_sent < hedge)
                room = cfg.max_parallel - young
                if room > 0:
                    free = [c for c in self._peer_conns() if c.inflight < 1 and c.hold_until <= now and c.busy_until <= now
                            and c.have.get(cid) and not self._is_banned(c.peer)]
                    want = [i for i in missing if not per_chunk.get(i)]
                    again = [i for i in missing if len(per_chunk.get(i, ())) == 1 and now - per_chunk[i][0].t_sent >= hedge]
                    # rarest first: the chunk fewest neighbours announced, ties in random order
                    self._rng.shuffle(want)
                    count = {i: sum(1 for c in free if c.has(cid, i)) for i in want}
                    want.sort(key=lambda i: count[i] if count[i] > 0 else 1 << 30)
                    self._rng.shuffle(again)
                    need_seed = False
                    for i in want + again:
                        if room <= 0:
                            break
                        used = {r.conn for r in per_chunk.get(i, ())}
                        cands = [c for c in free if c.has(cid, i) and c not in used]
                        if cands:
                            c = min(cands, key=lambda c_: (self._slow.get(c_.peer, 0), self._rng.random()))
                            free.remove(c)
                            req = _Req(i, c, now, float(self._rto.get(c.peer, self._timeout_base_s)))
                            sends.append((req, {"op": "get", "cid": cid, "i": i, "tq": time.time(), "dl": req.rto}))
                        elif (first or not f.background) \
                                and (late or (now >= seed_at and now >= seed_hold and seed_refused.get(i, 0.0) <= now)) and seed_fail < 3 \
                                and not any(r.conn.seed for r in per_chunk.get(i, ())):
                            need_seed = True
                            sends.append((_Req(i, None, now, max(self.io_timeout_s, 2.0), forced=late),  # type: ignore[arg-type]
                                          {"op": "get", "cid": cid, "i": i, "force": bool(late)}))
                        else:
                            continue
                        room -= 1
                    for req, _h in sends:
                        if req.conn is not None:
                            f.inflight.append(req)
                            req.conn.inflight += 1
            if any(req.conn is None for req, _h in sends):
                seed = self._seed()
                if seed is None:
                    seed_fail += 1
            for req, header in sends:
                if req.conn is None:
                    if seed is None:
                        seed_refused[req.i] = now + 0.1
                        continue
                    req.conn = seed
                    with self._mx:
                        f.inflight.append(req)
                        seed.inflight += 1
                if not req.conn.call(header, cb(req)):
                    with self._cv:
                        f.results.append((req, None, b"", time.monotonic()))
                else:
                    self.stats.n("cli_requests_seed_get" if req.conn.seed else "cli_requests_peer_get")
            with self._cv:
                if not f.results:
                    timers = [deadline if not late else now + 0.05, seed_at if seed_at > now else now + 0.05]
                    if seed_hold > now:
                        timers.append(seed_hold)
                    timers += [r.t_sent + min(r.rto, hedge) for r in f.inflight if now - r.t_sent < hedge]
                    timers += [r.t_sent + r.rto for r in f.inflight]
                    self._cv.wait(timeout=max(0.002, min(0.05, min(timers) - now)))


# --------------------------------------------------------------------------
# the seed
# --------------------------------------------------------------------------

class MeshSeed(SwarmSeed):
    """The seed on wire 2: the same signer, budget and tickets; learners hold one connection to it, and
    the tracker lists MEMBERS (who is in the swarm), not who holds which blob."""

    wire = 2

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._members_seen: "OrderedDict[int, tuple[str, float]]" = OrderedDict()
        self._listener: socket.socket | None = None
        self._stopping = threading.Event()
        self._seed_conns: set = set()
        self._pushers: dict = {}                 # connection -> how to send it a frame (learners that said hello)

    def add_blob(self, blob: bytes, *, cid: str | None = None) -> str:
        cid = cid or _s.cid_of(blob)
        fresh = self._store.get(cid) is None
        out = super().add_blob(blob, cid=cid)
        if fresh and self.cfg.prefetch:
            frame = _frame({"op": "new", "cid": out})
            with self._lock:
                pushers = list(self._pushers.values())
            for push in pushers:
                push(frame)
            self.counters["new_blob_frames_sent"] += len(pushers)
        return out

    def start(self) -> str:
        listener = socket.create_server((self._bind_host, self._port), backlog=1024)
        self._listener = listener
        self.addr = f"{self._advertise_host}:{listener.getsockname()[1]}"
        threading.Thread(target=self._accept_loop, name="swarm2-seed-accept", daemon=True).start()
        return self.addr

    def stop(self) -> None:
        self._stopping.set()
        if self._listener is not None:
            _close_listener(self._listener)
            self._listener = None
        with self._lock:
            socks = list(self._seed_conns)
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
                s.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        listener = self._listener
        while not self._stopping.is_set() and listener is not None:
            try:
                sock, _addr = listener.accept()
            except OSError:
                return
            self.stats.n("srv_accepts")
            q = _s._listen_queue(listener)
            if q >= 0:
                self.stats.top("srv_listen_queue_after_accept", q)
            threading.Thread(target=self._serve_conn, args=(sock,), name="swarm2-seed-conn", daemon=True).start()

    def _serve_conn(self, sock: socket.socket) -> None:
        authed: int | None = None
        wlock = threading.Lock()
        with self._lock:
            self._seed_conns.add(sock)
        self.stats.enter("srv_open_inbound")

        def reply(head: dict, fields: dict, payload: bytes = b"") -> int:
            if head.get("id") is not None:
                fields = dict(fields, re=head["id"])
            frame = _frame(fields, payload)
            with wlock:
                sock.sendall(frame)
            return len(frame)

        try:
            sock.settimeout(max(self.io_timeout_s, 5.0))
            first = True
            while not self._stopping.is_set():
                head, _body = _recv_msg(sock)
                if first:
                    first = False
                op = head.get("op")
                t0 = time.monotonic()
                if op == "ticket" and self.cfg.auth:
                    self._issue_ticket(sock, head)
                    continue
                if op == "hello":
                    node = self._requester(head) if self.cfg.auth else int(head.get("from", 0) or 0)
                    if node is None:
                        self._refuse_auth(sock)
                        return
                    authed = int(node)
                    answer: dict[str, Any] = {"op": "hello_ok", "from": 0}
                    if self.cfg.auth:
                        answer["pub"] = bytes(self._signing_key.verify_key).hex()
                        answer["sig"] = bytes(self._signing_key.sign(
                            _SEED_HELLO + f"{self.run_id}\x00{head.get('nonce', '')}\x00{authed}".encode()).signature).hex()
                    self.counters["bytes_control"] += reply(head, answer)
                    _send_timeout(sock, 5.0)

                    def push(frame: bytes) -> None:
                        try:
                            with wlock:
                                sock.sendall(frame)
                        except OSError:
                            pass

                    with self._lock:
                        self._pushers[sock] = push
                    continue
                if authed is not None:
                    requester: int | None = authed
                else:
                    requester = self._requester(head) if self.cfg.auth else int(head.get("from", 0) or 0)
                if requester is None:
                    self.counters["refused_auth"] += 1
                    reply(head, {"ok": False, "why": "auth"})
                    continue
                self._serve_op(op, head, int(requester), reply)
                self.stats.t(f"srv_{op}_serve", time.monotonic() - t0)
                self.stats.n(f"srv_{op}_requests")
        except (OSError, SwarmError, ValueError, struct.error):
            pass
        finally:
            self.stats.leave("srv_open_inbound")
            with self._lock:
                self._seed_conns.discard(sock)
                self._pushers.pop(sock, None)
            try:
                sock.close()
            except OSError:
                pass

    def _serve_op(self, op: Any, head: dict, requester: int, reply: Callable[..., int]) -> None:
        cid = str(head.get("cid", ""))
        if op in ("manifest", "man"):
            held = self._store.get(cid)
            if held is None:
                reply(head, {"ok": False, "why": "unknown"})
                return
            self.counters["bytes_control"] += reply(head, {"ok": True}, held.signed)
            self.counters["manifests_served"] += 1
            return
        if op == "members":
            now = time.monotonic()
            want = max(1, min(int(head.get("max", 16) or 1), 256))
            with self._lock:
                if requester and head.get("addr"):
                    self._members_seen.pop(requester, None)
                    self._members_seen[requester] = (str(head["addr"]), now)
                while self._members_seen and (len(self._members_seen) > 65536
                                              or next(iter(self._members_seen.values()))[1] < now - 180.0):
                    self._members_seen.popitem(last=False)
                others = [(n_, a) for n_, (a, _t) in self._members_seen.items() if n_ != requester]
                count = len(self._members_seen)
            sample = self._rng.sample(others, min(want, len(others)))
            self.counters["bytes_control"] += reply(head, {"ok": True, "peers": sample, "count": count})
            self.counters["peer_lists_served"] += 1
            return
        if op == "get":
            data, why = self._chunk_for(head)
            if data is None:
                reply(head, {"ok": False, "why": why})
                return
            i = int(head["i"])
            force = bool(head.get("force"))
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
                reply(head, {"ok": False, "why": "budget"})
                return
            reply(head, {"ok": True, "forced": bool(force and not within)}, data)
            key = "budget" if within else ("refill" if refill else "forced")
            self.counters[f"chunks_served_{key}"] += 1
            self.counters[f"bytes_served_{key}"] += len(data)
            return
        reply(head, {"ok": False, "why": "unknown_op"})
