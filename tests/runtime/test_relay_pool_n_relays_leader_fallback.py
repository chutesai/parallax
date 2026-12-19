"""Failing-first regression test for RelayPool.call() when R > 3 relays exist.

RelaySelector assigns 1 primary + 2 standbys (3 relays). When a cluster has
R > 3 relays (e.g. 3 control-plane voters + 1+ edge non-voter relays), a
learner's 3-relay subset may omit the relay holding a singleton service lease
(opening, publication, FAA, grants, etc.). Without falling back to the
remaining active relays in the accepted RelaySet, every retry hits the same
3 non-leaders and fails with RETRY_NOT_LEADER until deadline.
"""
from __future__ import annotations

import os
import threading
import unittest
from unittest import mock

from mesh.participant.rpc import RpcReply
from mesh.participant.session import RelayPool
from mesh.wire.status import DynError, DynStatus


class _FakeSelector:
    def __init__(self, primary: bytes, standbys: tuple[bytes, ...], endpoints: dict[bytes, str]):
        self._primary = primary
        self._standbys = standbys
        self._endpoints = endpoints

    def assignment(self):
        return type("A", (), {"primary": self._primary, "standbys": self._standbys})()

    def is_eligible(self, peer: bytes, now_ms: int) -> bool:
        return True

    def observe(self, peer: bytes, *, ok: bool, rtt_us: int | None = None, **kwargs) -> None:
        return None

    def endpoint(self, peer: bytes, service: str) -> dict:
        return {"multiaddr": self._endpoints[peer]}

    def dial(self, ep: dict) -> dict:
        return ep

    def note_refusal(self, peer: bytes, retry_after_ms: int, suggestions) -> None:
        return None

    def retry_deadline_ms(self, peer: bytes) -> int | None:
        return None


class RelayPoolNRelaysLeaderFallbackTest(unittest.TestCase):
    def _make_pool(self, leader_peer: bytes):
        peers = [bytes([i]) * 38 for i in (1, 2, 3, 4)]
        endpoints = {p: f"/ip4/127.0.0.1/tcp/{19000 + idx}".encode("ascii") for idx, p in enumerate(peers)}
        # Selected 3 relays are peers[3] (edge non-voter), peers[0], peers[1]; leader is peers[2]!
        selected = (peers[3], peers[0], peers[1])
        entries = [
            {"peer_id": p, "status": "active", "voter": (idx < 3), "multiaddrs": [endpoints[p]]}
            for idx, p in enumerate(peers)
        ]

        pool = RelayPool.__new__(RelayPool)
        pool._lock = threading.RLock()
        pool._closed = False
        pool._clock = lambda: 1_000_000
        pool.selector = _FakeSelector(selected[0], selected[1:], endpoints)
        pool.relay_set = {"entries": entries}
        pool._clients = {}
        pool._notify_primary = lambda: None
        pool.tick = lambda: None
        calls: list[bytes] = []
        ep_to_peer = {f"127.0.0.1:{19000 + idx}": p for idx, p in enumerate(peers)}

        class _Client:
            def __init__(self, ep: str):
                self.peer = ep_to_peer[ep]

        pool._rpc_factory = _Client

        def invoke(client, timeout_s, cancel):
            calls.append(client.peer)
            if client.peer == leader_peer:
                return RpcReply(DynStatus.OK, 0, b"leader-ok")
            return RpcReply(DynStatus.RETRY_NOT_LEADER, 0, b"")

        return pool, peers, calls, invoke

    def test_falls_back_to_fourth_relay_when_selected_three_are_not_leader(self) -> None:
        leader = bytes([3]) * 38
        pool, peers, calls, invoke = self._make_pool(leader)

        serving, reply = pool.call(invoke, budget_s=5.0, attempt_s=1.0, tick=False)
        self.assertEqual(serving, leader)
        self.assertEqual(reply.status, DynStatus.OK)
        self.assertEqual(reply.body, b"leader-ok")
        # Tried primary+standbys first, then reached the 4th relay in the accepted RelaySet.
        self.assertEqual(calls[:3], [peers[3], peers[0], peers[1]])
        self.assertEqual(calls[3], leader)

    def test_kill_switch_disables_extended_fallback(self) -> None:
        leader = bytes([3]) * 38
        pool, peers, calls, invoke = self._make_pool(leader)
        with mock.patch.dict(os.environ, {"MESH_RELAY_POOL_EXTENDED_FALLBACK": "0"}):
            with self.assertRaises(DynError) as cm:
                pool.call(invoke, budget_s=5.0, attempt_s=1.0, tick=False)
        self.assertEqual(cm.exception.status, DynStatus.RETRY_NOT_LEADER)
        self.assertEqual(calls, [peers[3], peers[0], peers[1]])


if __name__ == "__main__":
    unittest.main()
