"""Ninth integration shift: a wire 2 seed or node that was stopped has freed its port.

``MeshSeed.stop`` and ``MeshNode.stop`` closed the listening socket while their accept loop, in another thread,
was blocked in ``accept()`` on it. On Linux the blocked call keeps the socket, so the port stayed bound for the
life of the process: a seed started again on the same port (the expert seed tests seal the seed's address first
and start the seed on it afterwards) failed with ``OSError: [Errno 98] Address already in use``. The eighth
shift's strict expected-failure marks hid that on the Linux host (the files reported "5 xfailed" and "1
xfailed" for another defect); when the production-shape lane fixed that defect the marks lifted and three files
failed there (an unpublished measurement), while they pass on macOS, where ``close()``
wakes the accept. A separate OS process was never affected: its ports go with it.
"""
from __future__ import annotations

import socket
import time

import pytest
from nacl.signing import SigningKey

from mesh.runtime.trunk_syncer import swarm as S
from mesh.runtime.trunk_syncer import swarm2 as S2


def _cfg():
    return S.SwarmConfig(wire=2)


def _bound_elsewhere(port: int) -> bool:
    """True when a NEW listening socket cannot bind the port (the way the seed itself binds)."""
    try:
        s = socket.create_server(("127.0.0.1", port), backlog=8)
    except OSError:
        return True
    s.close()
    return False


def test_a_stopped_wire2_seed_can_be_started_again_on_the_same_port():
    key = SigningKey.generate()
    first = S.seed_class(_cfg())(_cfg(), key, bind_host="127.0.0.1", port=0)
    assert isinstance(first, S2.MeshSeed)
    addr = first.start()
    port = int(addr.rsplit(":", 1)[1])
    time.sleep(0.3)                      # the accept loop is inside accept() by now
    first.stop()
    assert not _bound_elsewhere(port), "the stopped seed still holds its port"
    second = S.seed_class(_cfg())(_cfg(), key, bind_host="127.0.0.1", port=port)
    try:
        assert second.start() == addr
    finally:
        second.stop()
    assert not _bound_elsewhere(port)


def test_closing_a_listener_frees_the_port_while_a_thread_is_in_accept():
    import threading

    listener = socket.create_server(("127.0.0.1", 0), backlog=8)
    port = listener.getsockname()[1]
    woke = threading.Event()

    def loop():
        try:
            listener.accept()
        except OSError:
            pass
        woke.set()

    threading.Thread(target=loop, daemon=True).start()
    time.sleep(0.3)
    S2._close_listener(listener)
    assert woke.wait(5.0), "the accept loop was not woken"
    assert not _bound_elsewhere(port)
