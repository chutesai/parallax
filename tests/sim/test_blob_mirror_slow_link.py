"""The blob mirror client on a slow home downlink: its 10 s is a time-out per read, not per blob.

The external review (section 2) read ``MirrorClient`` (mesh/participant/blob_mirror.py) as failing every blob
that takes longer than 10 s (16 MiB at 10 Mbit/s = 12.8 s). Measured here with a real HTTP server, the delay
proxy with a 4 Mbit/s downlink (its own process) and the product's client: an 8 MiB blob takes about 17 s and
ARRIVES: NOT confirmed. What the reading is right about, and is pinned here too: the client has no way to
continue a blob (it asks for no byte range), so a transfer that is cut starts again from the first byte.
"""
from __future__ import annotations

import http.server
import importlib.util
import inspect
import os
import sys
import threading
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)


def test_an_8_mib_blob_over_4_mbit_takes_longer_than_the_time_out_and_arrives(tmp_path):
    from mesh.participant import blob_mirror as BM
    from mesh.wire import ids

    blob = os.urandom(8 << 20)
    cid = ids.cid(blob)
    root = tmp_path / "blobs"
    root.mkdir()
    (root / cid.hex()).write_bytes(blob)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    listen = SUP.free_port()
    proxy = SUP.Proxy(tmp_path, [{"name": "home", "listen": ["127.0.0.1", listen], "upstream": ["127.0.0.1", server.server_address[1]],
                                  "fwd_ms": 100.0, "rev_ms": 100.0, "down_kbps": 4000}])
    proxy.wait_listening(listen)
    try:
        client = BM.MirrorClient([f"http://127.0.0.1:{listen}"])
        assert client.timeout_s == 10.0
        t = time.monotonic()
        got = client.get(cid, 16 << 20)
        took = time.monotonic() - t
    finally:
        proxy.stop()
        server.shutdown()
    print(f"8 MiB through a 4 Mbit/s downlink at 200 ms: {took:.1f} s with a 10 s time-out; arrived: {got == blob}")
    assert got == blob and took > 12.0
    # no byte range is ever asked for: a cut transfer starts again from the first byte
    assert "Range" not in inspect.getsource(BM.MirrorClient)
