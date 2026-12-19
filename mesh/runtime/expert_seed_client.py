"""A push-only learner's client of the expert delta seeds (owner's rule, 2026-12-16: "learners need
to be push only, we can't count on firewall holes and port mappings and so on, push only to our
trusted fleet of syncer nodes").

It opens connections, to the sealed seed addresses and to nothing else.  It binds no listening
socket, announces nothing, and never connects to another learner.  It asks a seed the signed index
question ("I hold these versions: which blobs take me forward"), fetches each blob from the seed
chunk by chunk, checks every chunk against the chunk list a sealed seed key signed and the whole
blob against its content id, and returns the published frame.  Installing it is the caller's (the
kit's own install path).

A seed's index entry may carry the slot holder's statement of the version and name owner host maps
(``expert_delta_seed``: ``ws``, ``om``); ``owner_map`` fetches a map by its sha-256 id.  This client
judges neither: the caller hands both to the kit's client, which verifies them itself.

Under the transport's sealed authentication every request carries the seed's ticket for the
learner's own admitted key and a signature by that key over what is asked, of whom and when
(the transport's own rule; the signing code is the transport's, on a node object that is never
started).

On the transport's wire 2 a seed serves many requests on one connection: the client keeps one
connection per seed and opens it again when it was closed.  On wire 1 a seed serves one request per
connection.
"""
from __future__ import annotations

import socket
import threading
import time
from typing import Any, Mapping, Sequence

from mesh.runtime import expert_delta_seed as _eds
from mesh.runtime.trunk_syncer import swarm as _swarm


class ExpertSeedClient:
    """The same questions and results as ``expert_delta_seed.ExpertDeltaClient`` (``ask``, ``frame``,
    ``stats``), from seeds only, over connections this process opens."""

    def __init__(self, policy: Any, seeds: Sequence[str], *, run_id: str, numel: int, node_id: int = 0,
                 identity: Any | None = None) -> None:
        self.policy = policy
        self.cfg = policy.cfg
        self.seeds = [str(s) for s in seeds if str(s)]
        if not self.seeds:
            raise _eds.ExpertSwarmError("no seed address")
        self.run_id = str(run_id)
        self.numel = int(numel)
        self.identity = identity
        self.auth = bool(int(getattr(self.cfg, "auth", 0) or 0))
        if self.auth and identity is None:
            raise _eds.ExpertSwarmError("the transport seals authentication: the learner's key is needed")
        self.node_id = int(identity.node_id) if identity is not None else int(node_id)
        # The transport's signer: a node object that is NEVER started (no socket is bound by its constructor).
        self._signer = _swarm.SwarmNode(self.node_id, self.cfg, self.seeds, identity=identity, run_id=self.run_id) if self.auth else None
        self.persistent = _eds.wire_of(self.cfg) == 2
        self.timeout_s = max(2.0, float(self.cfg.peer_deadline_ms) / 1000.0)
        self._socks: dict[str, socket.socket] = {}
        self._lock = threading.Lock()
        self._first = self.node_id % len(self.seeds)
        self.stats = {
            "questions": 0, "questions_failed": 0, "answer_bytes": 0, "blobs": 0, "blobs_failed": 0,
            "bytes_from_peers": 0, "bytes_from_seeds": 0, "bytes_from_seeds_after_the_deadline": 0,
            "bytes_wasted": 0, "frames_unpacked": 0, "frame_bytes": 0, "peers_banned_for_bad_bytes": 0,
            "peers_banned_for_stalling": 0, "connections_opened": 0, "requests": 0, "requests_failed": 0,
            "chunks_bad": 0, "tickets_missing": 0,
        }

    def start(self) -> None:  # nothing to start: no listener, no background thread
        return None

    def stop(self) -> None:
        with self._lock:
            socks, self._socks = list(self._socks.values()), {}
        for sock in socks:
            try:
                sock.close()
            except OSError:
                pass

    # -- one request to one seed ------------------------------------------------------------------
    def _signed(self, seed: str, header: Mapping[str, Any]) -> dict | None:
        head = dict(header)
        head["from"] = self.node_id
        if not self.auth:
            return head
        node = self._signer
        ticket = node._my_ticket()
        if ticket is None:
            self.stats["tickets_missing"] += 1
            return None
        ts = int(time.time() * 1000)
        try:
            index = int(head.get("i", -1))
        except (TypeError, ValueError):
            index = -1
        nonce = "%016x" % node._rng.getrandbits(64)
        head.update(tk=ticket, ts=ts, to=str(seed), nonce=nonce)
        head["sig"] = node._sign(_swarm._request_message(
            self.run_id, self.node_id, str(seed), str(head.get("op", "")), str(head.get("cid", "")), index,
            str(head.get("addr", "")), ts, nonce))
        return head

    def _connect(self, seed: str) -> socket.socket:
        host, _, port = seed.rpartition(":")
        sock = socket.create_connection((host, int(port)), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        self.stats["connections_opened"] += 1
        return sock

    def _call(self, seed: str, header: Mapping[str, Any]) -> tuple[dict, bytes] | None:
        with self._lock:
            self.stats["requests"] += 1
            for attempt in range(2 if self.persistent else 1):
                head = self._signed(seed, header)      # a signed request is used once: signed again for a second try
                if head is None:
                    break
                sock = self._socks.pop(seed, None) if self.persistent else None
                fresh = sock is None
                try:
                    if sock is None:
                        sock = self._connect(seed)
                    _swarm._send_msg(sock, head)
                    answer, body = _swarm._recv_msg(sock)
                except (OSError, ValueError, _swarm.SwarmError):
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                    if fresh:
                        break                           # a new connection failed: this seed does not answer now
                    continue                            # a kept connection had been closed by the seed: once more
                if self.persistent:
                    self._socks[seed] = sock
                else:
                    try:
                        sock.close()
                    except OSError:
                        pass
                return dict(answer), bytes(body)
            self.stats["requests_failed"] += 1
            return None

    def _order(self) -> list[str]:
        return self.seeds[self._first:] + self.seeds[:self._first]

    def seed_call(self, header: Mapping[str, Any], *, timeout_s: float | None = None) -> tuple[dict, bytes] | None:
        """One question to a seed and its answer; None when no seed answered."""
        for seed in self._order():
            got = self._call(seed, header)
            if got is not None:
                return got
        return None

    # -- the two things a learner needs ---------------------------------------------------------
    def ask(self, have: Mapping[str, int]) -> dict[str, list[dict[str, Any]]] | None:
        """Paths for the experts named (held version, -1 for none); None when no seed answered."""
        got = self.seed_call({"op": "expert_index", "have": {str(k): int(v) for k, v in have.items()}})
        if got is not None and got[0].get("ok"):
            try:
                paths = _eds.verify_answer(got[1], self.cfg.seed_keys, run_id=self.run_id)
            except (ValueError, _swarm.SwarmError):
                paths = None
            if paths is not None:
                self.stats["questions"] += 1
                self.stats["answer_bytes"] += len(got[1])
                return {wk: path for wk, path in paths.items() if wk in have}
        self.stats["questions_failed"] += 1
        return None

    def owner_map(self, sha: str) -> bytes | None:
        """The bytes with this sha-256 id (an owner host map an index entry names), from a seed; None
        when no seed gave exactly those bytes.  Whether they are a map of the run is the caller's
        check (the kit's client verifies the sealed validator quorum): a seed only carries."""
        for seed in self._order():
            got = self._call(seed, {"op": "expert_owner_map", "cid": str(sha)})
            if got is None or not got[0].get("ok"):
                continue
            raw = _eds.owner_map_checked(str(sha), got[1])
            if raw is not None:
                self.stats["owner_maps"] = self.stats.get("owner_maps", 0) + 1
                return raw
            self.stats["bytes_wasted"] += len(got[1])
        return None

    def _blob(self, seed: str, cid: str) -> bytes | None:
        got = self._call(seed, {"op": "manifest", "cid": cid})
        if got is None or not got[0].get("ok"):
            return None
        try:
            cl = _swarm.verify_chunk_list(got[1], self.cfg.seed_keys, expect_cid=cid)
        except _swarm.SwarmError:
            return None
        parts: list[bytes] = []
        for i in range(cl.n):
            # every chunk comes from the seed: a push-only learner has no peer to take it from first
            got = self._call(seed, {"op": "get", "cid": cid, "i": i, "force": True})
            if got is None or not got[0].get("ok"):
                return None
            chunk = got[1]
            if len(chunk) != cl.chunk_len(i) or _swarm._digest(chunk) != cl.digests[i]:
                self.stats["chunks_bad"] += 1
                self.stats["bytes_wasted"] += len(chunk)
                return None
            parts.append(chunk)
        blob = b"".join(parts)
        if _swarm.cid_of(blob) != cid:
            self.stats["bytes_wasted"] += len(blob)
            return None
        return blob

    def frame(self, entry: Mapping[str, Any]) -> bytes | None:
        """The published frame an index entry names, from a seed; None when no seed gave it intact."""
        cid = str(entry["cid"])
        blob = None
        for seed in self._order():
            blob = self._blob(seed, cid)
            if blob is not None:
                break
        if blob is None:
            self.stats["blobs_failed"] += 1
            return None
        self.stats["blobs"] += 1
        self.stats["bytes_from_seeds"] += len(blob)
        if int(entry.get("z", 0)):
            from mesh.runtime.trunk_syncer import zblob

            try:
                blob = zblob.unwrap(blob, numel=self.numel)
            except zblob.ZBlobError:
                self.stats["blobs_failed"] += 1
                return None
            self.stats["frames_unpacked"] += 1
        self.stats["frame_bytes"] += len(blob)
        return blob
