"""The join command's admission request survives a connection that is cut: it asks again with a NEW request.

The defect (the sweep of the learner's time limits): the admission client repeats a request only after the
service's "busy" answers (HTTP 429, 503). A connection that is refused, cut or timed out, which a home link
does now and then and which the coordinator does itself to the 65th connection of one address, ended the join.
With sealed ``relay_tier_policy.wide_area.admit_connect_retry_s`` such a request is followed by a freshly built
one (the service refuses a repeated request as a replay).

A real HTTP server in its own thread that cuts the first two connections without an answer and answers the
third; the product's client function. The server only counts and answers: it admits nobody.
"""
from __future__ import annotations

import http.server
import json
import threading
import urllib.error

import pytest

from mesh.control import open_admission_cli as CLI


class _CutsTwice(http.server.BaseHTTPRequestHandler):
    seen: list[str] = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        type(self).seen.append(json.loads(body)["admission_request_b64"])
        if len(type(self).seen) <= 2:
            self.connection.close()                 # no answer at all
            return
        raw = json.dumps({"ok": True, "answered_request": type(self).seen[-1]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    _CutsTwice.seen = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CutsTwice)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _ask(url, connect_retry_s):
    built = []

    def fresh():
        built.append(f"request-{len(built) + 2}")
        return {"admission_request_b64": built[-1]}

    post = getattr(CLI, "post_admit_through_connection_errors", None)
    if post is None:                                # the tree before: one request
        return CLI._post_json(url, "/admit", {"admission_request_b64": "request-1"}, timeout_s=5.0, retry_budget_s=0.0)
    return post(url, {"admission_request_b64": "request-1"}, fresh_payload=fresh, timeout_s=5.0, retry_budget_s=0.0,
                connect_retry_s=connect_retry_s, sleep=lambda _s: None)


def test_a_cut_connection_is_followed_by_a_new_request_until_one_is_answered(server):
    answer = _ask(server, 60.0)
    assert answer == {"ok": True, "answered_request": "request-3"}
    assert _CutsTwice.seen == ["request-1", "request-2", "request-3"]       # never the same request twice


def test_without_the_sealed_time_one_cut_connection_ends_it(server):
    with pytest.raises((urllib.error.URLError, OSError)):
        _ask(server, 0.0)
    assert _CutsTwice.seen == ["request-1"]


def test_an_answer_of_the_service_is_never_asked_again():
    seen = []

    class Refuses(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen.append(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            raw = b'{"ok": false, "error": "refused"}'
            self.send_response(403)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuses)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError, match="HTTP 403"):
            CLI.post_admit_through_connection_errors(
                f"http://127.0.0.1:{srv.server_address[1]}", {"admission_request_b64": "r"}, fresh_payload=lambda: {},
                timeout_s=5.0, retry_budget_s=0.0, connect_retry_s=60.0, sleep=lambda _s: None)
    finally:
        srv.shutdown()
    assert len(seen) == 1


def test_the_field_is_sealed_and_absent_by_default():
    from mesh.control import wide_area as W

    assert W.value({"relay_tier_policy": {"v": 1}}, "admit_connect_retry_s") is None
    assert W.value({"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "admit_connect_retry_s": 120}}}, "admit_connect_retry_s") == 120
