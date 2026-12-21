"""Sealed `relay_tier_policy.request_line` turned a handler's `StoreUnavailable` into one warning line with
no limit: a control store that was DOWN logged no error at all, for as long as it was down. The warning is
for a refusal while the store serves others; a run of failures that lasts over 10 s with no answer of the
store in between is an outage and its lines are the errors they were.

`AmbiguousCommit`: the integration branch already keeps it the error everywhere in an elected service's turn
except the lease revoke of a retiring lead (pinned here as found); that one place is under the same 10 s rule.

The first test runs the REAL control store binary and the real store client: the store is killed (exact pid)
while a handler of the real dispatcher class reads from it once a second.
"""
from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import request_line as RL
from mesh.control.client import AmbiguousCommit, EtcdControlStore, StoreUnavailable
from mesh.runtime.backbone import dyn_service as DS
from mesh.runtime.backbone.dyn_relay import runtime as RT
from mesh.wire.status import DynStatus as S

SEALED = {"relay_tier_policy": {"v": 1, "request_line": {"v": 1, "trunk_reads_outside_the_line": True}}}
ETCD = os.environ.get("DYN_ETCD_BIN") or "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(data: Path, client: int, peer: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [ETCD, "--name", "a5", "--data-dir", str(data),
         "--listen-client-urls", f"http://127.0.0.1:{client}", "--advertise-client-urls", f"http://127.0.0.1:{client}",
         "--listen-peer-urls", f"http://127.0.0.1:{peer}", "--initial-advertise-peer-urls", f"http://127.0.0.1:{peer}",
         "--initial-cluster", f"a5=http://127.0.0.1:{peer}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc


def _dispatcher(store, evaluate):
    sv = object.__new__(DS.DynDispatcher)
    sv._run_object = SEALED
    # as `configure_servicer` builds it: `control_store` is the control store client, `store` the relay's
    # own record store (which says nothing of the control store's replies)
    sv.context = SimpleNamespace(control_store=store, store=object(), relay_runtime=None)
    sv._evaluate = evaluate
    return sv


def _levels(sv, caplog):
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=DS.__name__):
        out = sv._safe_evaluate("DynSession", "Heartbeat", b"", 1e18)
    # The operations lane counts every refusal in one more line of the same logger ("OPS_SAID ..."): that line
    # is its count, not the refusal line whose level this test is about (thirteenth integration shift: with
    # both lanes in one tree two of these tests counted it and failed).
    return out.status, [(r.levelname, r.exc_info is not None) for r in caplog.records
                        if r.name == DS.__name__ and not r.getMessage().startswith("OPS_SAID ")]


@pytest.mark.skipif(not Path(ETCD).is_file(), reason="the control store binary is not on this host")
def test_real_store_killed_the_warning_lines_become_errors_after_ten_seconds_and_warnings_again_once_it_answers(tmp_path, caplog):
    client, peer = _port(), _port()
    proc = _start(tmp_path / "etcd", client, peer)
    store = EtcdControlStore([f"http://127.0.0.1:{client}"], timeout=1.0)
    try:
        t_end = time.monotonic() + 30
        while True:
            try:
                store.get("sec6/a5")
                break
            except StoreUnavailable:
                assert time.monotonic() < t_end, "the control store did not come up"
                time.sleep(0.2)
        sv = _dispatcher(store, lambda *_a: (store.get("sec6/a5"), DS.HandlerResult(S.OK))[1])
        assert _levels(sv, caplog) == (S.OK, [])
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=20)
        t0 = time.monotonic()
        seen = []
        while time.monotonic() - t0 < 14.0:
            status, lines = _levels(sv, caplog)
            assert status == S.RETRY_UNAVAILABLE and len(lines) == 1
            seen.append((round(time.monotonic() - t0, 1), lines[0]))
            time.sleep(1.0)
        early = [line for t, line in seen if t < 9.0]
        late = [line for t, line in seen if t > 11.5]
        assert early and set(early) == {("WARNING", False)}, seen
        assert late and set(late) == {("ERROR", True)}, seen       # the outage is an error with its traceback
        # the store answers again: the next refusal is a refusal again
        proc = _start(tmp_path / "etcd", client, peer)
        t_end = time.monotonic() + 30
        while True:
            try:
                store.get("sec6/a5")
                break
            except StoreUnavailable:
                assert time.monotonic() < t_end, "the control store did not come back"
                time.sleep(0.2)
        assert _levels(sv, caplog) == (S.OK, [])
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=20)
        assert _levels(sv, caplog) == (S.RETRY_UNAVAILABLE, [("WARNING", False)])
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=20)


def _clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(RL, "_monotonic", lambda: now[0])
    return now


def test_a_handler_refused_under_load_stays_a_warning_however_long_while_the_store_answers(monkeypatch, caplog):
    now = _clock(monkeypatch)
    store = SimpleNamespace(last_reply_monotonic=now[0])

    def boom(*_a):
        raise StoreUnavailable("http://127.0.0.1:1: deadline reached before send")

    sv = _dispatcher(store, boom)
    for _ in range(60):                               # a minute of refusals, the store answering others
        now[0] += 1.0
        store.last_reply_monotonic = now[0] - 0.5
        assert _levels(sv, caplog)[1] == [("WARNING", False)]
    for step in range(1, 16):                         # then the store stops answering
        now[0] += 1.0
        want = [("WARNING", False)] if step <= 10 else [("ERROR", True)]
        assert _levels(sv, caplog)[1] == want, step
    store.last_reply_monotonic = now[0] + 0.1         # it answers again
    now[0] += 1.0
    assert _levels(sv, caplog)[1] == [("WARNING", False)]


def test_a_store_object_that_does_not_say_when_it_answered_a_run_ends_after_ten_quiet_seconds(monkeypatch, caplog):
    now = _clock(monkeypatch)

    def boom(*_a):
        raise StoreUnavailable("no endpoints")

    sv = _dispatcher(object(), boom)
    got = []
    for _ in range(13):
        got.append(_levels(sv, caplog)[1][0][0])
        now[0] += 1.0
    assert got == ["WARNING"] * 11 + ["ERROR"] * 2
    now[0] += 11.0
    assert _levels(sv, caplog)[1] == [("WARNING", False)]


def _turn(rt, exc, caplog):
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=RT.__name__):
        try:
            raise exc
        except (StoreUnavailable, AmbiguousCommit) as caught:
            rt._service_store_trouble(("grants", "members-proj"), caught)
    return [(r.levelname, r.exc_info is not None) for r in caplog.records if r.name == RT.__name__]


def _marked(cls, place):
    exc = cls("the control store did not confirm")
    exc.request_line_place = place
    return exc


def test_an_elected_service_s_named_places_are_errors_again_when_the_failures_last(monkeypatch, caplog):
    from mesh.control.client import PLACE_READ_DEADLINE

    now = _clock(monkeypatch)
    rt = object.__new__(RT.RelayRuntime)
    rt.ro = SEALED
    rt.store = SimpleNamespace(last_reply_monotonic=now[0])
    revoke = RT.RelayRuntime.PLACE_RETIRING_LEAD_LEASE_REVOKE
    # as found on the integration branch: an ambiguous commit anywhere else is the error at once
    assert _turn(rt, AmbiguousCommit("a head whose outcome is unknown"), caplog) == [("ERROR", True)]
    assert _turn(rt, StoreUnavailable("connection refused"), caplog) == [("ERROR", True)]
    for cls, place in ((AmbiguousCommit, revoke), (StoreUnavailable, revoke), (StoreUnavailable, PLACE_READ_DEADLINE)):
        rt._store_trouble = RL.StoreTrouble()
        for step in range(0, 14):
            want = [("WARNING", False)] if step <= 10 else [("ERROR", True)]
            assert _turn(rt, _marked(cls, place), caplog) == want, (cls.__name__, place, step)
            now[0] += 1.0
        rt.store.last_reply_monotonic = now[0]        # the store answers: a refusal again
        now[0] += 1.0
        assert _turn(rt, _marked(cls, place), caplog) == [("WARNING", False)]
    # without the key nothing is a warning, as before
    rt.ro = {"relay_tier_policy": {"v": 1}}
    assert _turn(rt, _marked(StoreUnavailable, PLACE_READ_DEADLINE), caplog) == [("ERROR", True)]
