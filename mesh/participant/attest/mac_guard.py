"""The Mac package's attestor: the learner asks the guard that started it.

Inside the Mac application the learner is a child of the guard (the application's main executable) and
inherits one connected socket (its number in ``MESH_GUARD_FD``). The guard holds the Secure Enclave device
key, measures this process from outside and answers one JSON line per request. Same methods as the other
attestors (``subject``, ``open_challenge``, ``evidence``). Standard library only: the packaged smoke entry
point uses this file as it is.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
from typing import Any, Mapping


class GuardAttestor:
    kind = "enclave-key"

    def __init__(self, fd: int | None = None) -> None:
        # A COPY of the inherited descriptor: when this object is dropped (the join command makes one and then
        # replaces itself with the node supervisor) the inherited descriptor itself must stay open, because
        # the training process that follows reaches the same guard through it.
        self._sock = socket.socket(fileno=os.dup(int(os.environ["MESH_GUARD_FD"]) if fd is None else int(fd)))
        self._reader = self._sock.makefile("rb")
        self._lock = threading.Lock()

    def _ask(self, request: Mapping[str, Any]) -> bytes:
        with self._lock:
            self._sock.sendall(json.dumps(request).encode() + b"\n")
            line = self._reader.readline()
        if not line:
            raise RuntimeError("the guard closed the evidence channel")
        return line.rstrip(b"\n")

    def subject(self) -> dict[str, bytes]:
        doc = json.loads(self._ask({"op": "keys"}))
        return {str(k): base64.b64decode(v) for k, v in doc["subject"].items()}

    def open_challenge(self, ch: Mapping[str, Any]) -> bytes:
        return base64.b64decode(ch["c_b64"])

    def evidence(self, qualifying: bytes, *, renewal: bool) -> bytes:
        blob = self._ask({"op": "evidence", "nonce": bytes(qualifying).hex(), "renew": bool(renewal)})
        if json.loads(blob).get("error"):
            raise RuntimeError("the guard refused the evidence request: " + str(json.loads(blob)["error"]))
        return blob
