"""Localhost status endpoint. The bind address is fixed at 127.0.0.1 (AT-17)."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from mesh.node_supervisor.status_codes import ConfigError


class StatusServer:
    def __init__(self, snapshot: Callable[[], dict], port: int):
        handler = _handler(snapshot)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        # Request threads must not keep the process alive or block close.
        self.httpd.daemon_threads = True
        self.httpd.block_on_close = False
        host, bound = self.httpd.server_address[:2]
        if host != "127.0.0.1":
            self.httpd.server_close()
            raise ConfigError("status socket is not 127.0.0.1")
        self.port = int(bound)

        def _serve() -> None:
            self.httpd.serve_forever(poll_interval=0.05)

        self._thread = threading.Thread(target=_serve, name="parallax-status", daemon=True)
        self._thread.start()

    def close(self) -> None:
        # server_close unblocks the accept loop. shutdown waits on that loop;
        # bound the wait so a missed wake cannot hold PID 1.
        try:
            self.httpd.server_close()
        except OSError:
            pass
        worker = threading.Thread(target=self._shutdown, name="parallax-status-shutdown", daemon=True)
        worker.start()
        worker.join(timeout=1.0)
        self._thread.join(timeout=1.0)

    def _shutdown(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:
            return


def _handler(snapshot: Callable[[], dict]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in {"/status", "/health"}:
                body = b'{"error":"not found"}'
                self._send(404, body)
                return
            body = json.dumps(snapshot()).encode("utf-8")
            self._send(200, body)

        def _send(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args) -> None:
            return

    return Handler


def assert_loopback_socket(sock: socket.socket) -> None:
    host = sock.getsockname()[0]
    if host != "127.0.0.1":
        raise ConfigError(f"socket bound {host}")
