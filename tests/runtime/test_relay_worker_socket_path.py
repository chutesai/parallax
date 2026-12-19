"""Found by the first run on Linux x86_64: the relay's worker processes could not start when the temporary
directory of the process has a long path.

``relay_workers._socket_path`` puts the writer's local socket beside the store when that path is short, and
otherwise in a fresh private directory "short enough for every platform". That directory was made under the
process's temporary directory, whatever its length: with a TMPDIR of about 90 bytes the socket path passed
the limit of a local socket address (108 bytes on Linux, 104 on macOS) and the relay failed with
"Failed to bind to address unix:..." (9 errors in tests/runtime/test_relay_worker_processes.py on the Linux
host, whose per-test TMPDIR was long; 13 passed there with a short one).
"""
from __future__ import annotations

import os
import shutil
import socket
import tempfile
from pathlib import Path

from mesh.runtime.backbone import relay_workers

LIMIT = 104          # the smaller of the two platforms' limits for a local socket address


def test_the_private_socket_directory_is_short_whatever_the_temporary_directory(tmp_path, monkeypatch):
    short_root = Path(tempfile.mkdtemp(prefix="fxl-", dir="/tmp"))     # the test's own names must not be long
    made = []
    try:
        long_tmp = short_root / ("t" * 40) / ("u" * 40)
        long_tmp.mkdir(parents=True)
        assert len(str(long_tmp).encode()) > 80
        monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
        long_store = short_root / ("s" * 60) / ("r" * 60) / "store"
        long_store.parent.mkdir(parents=True)
        path = relay_workers._socket_path(str(long_store), 65535)
        made.append(Path(path).parent)
        assert len(path.encode()) < LIMIT, (len(path.encode()), path)
        assert Path(path).parent.name.startswith("mrw-")
        assert (os.stat(Path(path).parent).st_mode & 0o777) == 0o700
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.bind(path)                      # the kernel accepts the address
        finally:
            s.close()
    finally:
        for d in made:
            if d.name.startswith("mrw-"):
                shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(short_root, ignore_errors=True)


def test_a_short_temporary_directory_is_still_used(tmp_path, monkeypatch):
    short_root = Path(tempfile.mkdtemp(prefix="fxl-", dir="/tmp"))
    made = []
    try:
        monkeypatch.setattr(tempfile, "tempdir", str(short_root))
        long_store = short_root / ("s" * 60) / ("r" * 60) / "store"
        long_store.parent.mkdir(parents=True)
        path = relay_workers._socket_path(str(long_store), 4000)
        made.append(Path(path).parent)
        assert Path(path).parent.parent == short_root.resolve() or Path(path).parent.parent == short_root
    finally:
        for d in made:
            shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(short_root, ignore_errors=True)


def test_a_short_store_path_keeps_the_socket_beside_the_store(tmp_path):
    short_root = Path(tempfile.mkdtemp(prefix="fxl-", dir="/tmp"))
    try:
        path = relay_workers._socket_path(str(short_root / "store"), 4000)
        assert Path(path).parent == short_root.resolve() / "relay_workers"
    finally:
        shutil.rmtree(short_root, ignore_errors=True)
