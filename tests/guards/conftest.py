"""Hard per-test deadline for everything under tests/guards.

A previous run of this directory blocked for 50 minutes at zero CPU with nothing to end it.
Every test here now runs under a watchdog: when a test exceeds the deadline the watchdog
writes the test id and every thread's stack to stderr and ends the process with status 124.
The deadline is the ini option `guards_test_deadline_s` (default 150 seconds), settable with
`-o guards_test_deadline_s=N`. It is a property of the test harness only.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import threading

import pytest

DEFAULT_DEADLINE_S = 150.0
EXIT_DEADLINE = 124


def pytest_addoption(parser) -> None:
    parser.addini(
        "guards_test_deadline_s",
        "hard per-test deadline in seconds for tests/guards (process exits 124 when exceeded)",
        default=str(DEFAULT_DEADLINE_S),
    )


def _expire(nodeid: str, deadline_s: float, config=None) -> None:
    try:
        # Output capture redirects file descriptor 2; lift it so the report reaches the caller.
        try:
            capman = config.pluginmanager.getplugin("capturemanager") if config is not None else None
            if capman is not None:
                capman.suspend_global_capture(in_=True)
        except Exception:
            pass
        sys.stderr.write(f"\nGUARDS_TEST_DEADLINE_EXCEEDED {nodeid} after {deadline_s:.0f}s\n")
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        sys.stderr.flush()
    finally:
        os._exit(EXIT_DEADLINE)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    try:
        deadline_s = float(item.config.getini("guards_test_deadline_s") or DEFAULT_DEADLINE_S)
    except (ValueError, TypeError):
        deadline_s = DEFAULT_DEADLINE_S
    timer = threading.Timer(deadline_s, _expire, args=(item.nodeid, deadline_s, item.config))
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
