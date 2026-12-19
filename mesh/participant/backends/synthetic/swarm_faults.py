"""Hostile swarm peers for the simulator (TRUNK_SWARM.md): a learner whose node lies about what it
holds and then serves garbage, or accepts requests and never answers. Used only by synthetic
learners whose behaviour says so; the production node is ``mesh.runtime.trunk_syncer.swarm.SwarmNode``."""
from __future__ import annotations

import os
import socket
import time

from mesh.runtime.trunk_syncer import swarm as _swarm
from mesh.runtime.trunk_syncer import swarm2 as _swarm2

FAULTS = ("garbage", "stall")


class HostileSwarmNode(_swarm.SwarmNode):
    """Fetches honestly for itself, announces itself for every blob it hears of, and answers other
    learners with garbage of the right length (``garbage``) or not at all (``stall``)."""

    def __init__(self, *args, fault: str, **kwargs) -> None:
        if fault not in FAULTS:
            raise ValueError(f"unknown swarm fault {fault!r}")
        super().__init__(*args, **kwargs)
        self.fault = fault

    def _peers(self, cid: str, announce: bool) -> dict[int, str]:
        return super()._peers(cid, True)           # claims to hold it from the first moment

    def _serve(self, sock: socket.socket, header: dict, payload: bytes) -> None:
        self.counters["hostile_requests"] += 1
        if self.fault == "stall":
            time.sleep(self.io_timeout_s * 4.0)    # holds the connection past the requester's timeout
            return
        op = header.get("op")
        if op == "have":
            _swarm._send_msg(sock, {"ok": True, "bitmap": "1" * 65536})
            return
        if op == "get":
            held = self._store.get(str(header.get("cid", "")))
            n = self.cfg.chunk_bytes
            try:
                if held is not None:
                    n = held.cl.chunk_len(int(header.get("i", 0)))
            except (IndexError, TypeError, ValueError):
                pass
            _swarm._send_msg(sock, {"ok": True}, os.urandom(n))
            self.counters["garbage_chunks_served"] += 1
            return
        _swarm._send_msg(sock, {"ok": False, "why": "unknown_op"})


class HostileMeshNode(_swarm2.MeshNode):
    """The same two behaviours on wire 2: it tells its neighbours it holds every chunk of every blob the
    moment it hears of the blob, and then answers requests with garbage of the right length
    (``garbage``) or not at all (``stall``). It fetches honestly for itself."""

    def __init__(self, *args, fault: str, **kwargs) -> None:
        if fault not in FAULTS:
            raise ValueError(f"unknown swarm fault {fault!r}")
        super().__init__(*args, **kwargs)
        self.fault = fault

    def _claim(self, cid: str) -> None:
        frame = _swarm2._frame({"op": "have", "cid": cid, "all": True})
        with self._mx:
            conns = self._peer_conns()
        for c in conns:
            c.send_raw(frame)

    def fetch(self, cid: str, **kwargs):
        self._claim(cid)                               # claims to hold it from the first moment
        return super().fetch(cid, **kwargs)

    def _push_have(self, cid, n, new, held) -> None:
        return                                         # it already said it holds everything

    def _on_message(self, conn, head: dict, body: bytes) -> None:
        op = head.get("op")
        if conn.seed:
            if op == "new":
                self._claim(str(head.get("cid", "")))  # the moment the seed says a blob exists
            return super()._on_message(conn, head, body)
        if op in ("have", "haves"):
            return super()._on_message(conn, head, body)
        self.counters["hostile_requests"] += 1
        cid = str(head.get("cid", ""))
        if op == "q":
            conn.send({"op": "have", "cid": cid, "all": True})
            return
        if self.fault == "stall":
            return                                     # reads the request and never answers
        rid = head.get("id")
        held = self._store.get(cid)
        if op == "man":
            if held is not None:
                conn.send({"re": rid, "ok": True}, held.signed)
            return
        if op == "get":
            n = self.cfg.chunk_bytes
            try:
                if held is not None:
                    n = held.cl.chunk_len(int(head.get("i", 0)))
            except (IndexError, TypeError, ValueError):
                pass
            conn.send({"re": rid, "ok": True}, os.urandom(n))
            self.counters["garbage_chunks_served"] += 1


def hostile_class(cfg) -> type:
    return HostileMeshNode if cfg.wire == 2 else HostileSwarmNode
