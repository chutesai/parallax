"""The latency shim's connect redirect library (Linux: it is preloaded into simulator processes)."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "ops" / "launch" / "fine3" / "wan_shim" / "wan_connect.c"
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="LD_PRELOAD fixture is Linux only")


def _banner_server(text: bytes) -> tuple[socket.socket, int]:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    s.listen(16)

    def run() -> None:
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            c.sendall(text)
            c.close()

    threading.Thread(target=run, daemon=True).start()
    return s, s.getsockname()[1]


CHILD = r"""
import socket, sys, time
def ask(port, family=socket.AF_INET):
    s = socket.socket(family)
    s.settimeout(5)
    s.connect(("::ffff:127.0.0.1", port) if family == socket.AF_INET6 else ("127.0.0.1", port))
    d = s.recv(16); s.close(); return d.decode()
a, b = int(sys.argv[1]), int(sys.argv[2])
print(ask(a), ask(b), ask(a, socket.AF_INET6), flush=True)
sys.stdin.readline()
time.sleep(0.25)
print(ask(a), ask(b), flush=True)
"""


def test_listed_destinations_are_redirected_and_the_file_is_followed(tmp_path):
    lib = tmp_path / "libwanconnect.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-o", str(lib), str(SRC), "-ldl", "-lpthread"], check=True)
    sa, pa = _banner_server(b"A")
    sb, pb = _banner_server(b"B")
    sc, pc = _banner_server(b"C")
    m = tmp_path / "map.txt"
    m.write_text(f"127.0.0.1 {pa} 127.0.0.1 {pc}\n")
    env = {**os.environ, "LD_PRELOAD": str(lib), "WANSHIM_MAP": str(m)}
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(pa), str(pb)], env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().split() == ["C", "B", "C"]     # A is listed (plain and v4-mapped), B is not
    tmp = tmp_path / "map.tmp"
    tmp.write_text(f"127.0.0.1 {pa} 127.0.0.1 {pc}\n127.0.0.1 {pb} 127.0.0.1 {pc}\n")
    os.replace(tmp, m)
    time.sleep(0.05)
    p.stdin.write("\n")
    p.stdin.flush()
    assert p.stdout.readline().split() == ["C", "C"]          # the destination added later is covered
    p.wait(timeout=10)
    # without the library nothing changes
    out = subprocess.run([sys.executable, "-c", CHILD, str(pa), str(pb)], input="\n", capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "WANSHIM_MAP")}).stdout.split()
    assert out == ["A", "B", "A", "A", "B"]
    for s in (sa, sb, sc):
        s.close()
