"""Tests for trunk home HTTP client disconnect handling and light_heads grants/0/req/ exclusion."""
from __future__ import annotations

import io
from types import SimpleNamespace

from mesh.control import heads
from ops.a1.run_syncer_home import make_handler


def test_syncer_home_handler_ignores_broken_pipe_on_send() -> None:
    home = SimpleNamespace(status=lambda: {"ok": True}, healthy=lambda: True, control_token="tok")
    handler_cls = make_handler(home)
    inst = handler_cls.__new__(handler_cls)
    inst.request_version = "HTTP/1.1"
    inst.requestline = "GET /status HTTP/1.1"
    inst.command = "GET"
    inst.path = "/status"
    inst.headers = {}
    inst._headers_buffer = []

    class _BrokenWriter(io.BytesIO):
        def write(self, b):  # noqa: D401
            raise BrokenPipeError(32, "Broken pipe")

    inst.wfile = _BrokenWriter()
    inst.send_response = lambda code: None
    inst.send_header = lambda k, v: None
    inst.end_headers = lambda: None
    # Must not raise BrokenPipeError when /status client closes early.
    inst._send(200, {"ok": True})


def test_light_head_excludes_grants_req_prefix() -> None:
    policy = {
        "open_admission": {
            "enabled": True,
            "validator_quorum": 2,
            "validators": [],
            "max_fleet_size": 1024,
        },
    }
    assert heads.light_head_excludes(policy, "grants", "req/learner-0/1/0") is True
    assert heads.light_head_excludes(policy, "grants", "range/abc") is True
    assert heads.light_head_excludes(policy, "grants", "counters") is False
