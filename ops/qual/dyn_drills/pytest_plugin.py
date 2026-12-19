"""Evidence observer. It changes no package APIs, statuses or effect compares."""
import json
import inspect
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest

from .support import write_json

pytest.register_assert_rewrite('tests.dyn')
_lock = threading.Lock()
_node = None
_tests = {}
_processes = []
_rules = []
_original_init = subprocess.Popen.__init__


def event(event_type, **fields):
    dest = os.environ.get('M_DYN_EVENTS')
    if dest:
        row = dict(event=event_type, monotonic=time.monotonic(), pid=os.getpid(),
                   nodeid=_node, declared_rule_ids=_rules, **fields)
        with _lock, open(dest, 'a') as stream:
            stream.write(json.dumps(row, default=str)+'\n')


def pytest_configure(config):
    global _rules
    _rules = json.loads(os.environ.get('M_DYN_RULES', '[]'))
    def init(proc, *args, **kwargs):
        _original_init(proc, *args, **kwargs)
        command = args[0] if args else kwargs.get('args', ())
        argv = command if isinstance(command, (list, tuple)) else [str(command)]
        _processes.append(proc)
        event('process', child_pid=proc.pid, argv=[str(a) for a in argv],
              cwd=str(kwargs.get('cwd') or Path.cwd()))
    subprocess.Popen.__init__ = init
    config.addinivalue_line('markers', 'heavy: explicit acceptance run; campaign HEAVY owned by M runner')


def pytest_runtest_setup(item):
    global _node
    _node = item.nodeid


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if os.environ.get('M_DYN_AT'):
        for item in items:
            item.add_marker(pytest.mark.heavy)


def pytest_assertion_pass(item, lineno, orig, expl):
    # Do not serialize expanded values: they can contain credentials.
    frame = inspect.currentframe().f_back
    source = str(item.path)
    while frame is not None:
        filename = frame.f_code.co_filename
        if '/tests/dyn/' in filename or '/tests/qual/dyn_drills/' in filename:
            source = filename
            break
        frame = frame.f_back
    del frame
    event('assertion', outcome='passed', source=source, line=lineno,
          expression=orig)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    row = _tests.setdefault(item.nodeid, dict(nodeid=item.nodeid, outcome='passed', phases=[]))
    row['phases'].append(dict(when=report.when, outcome=report.outcome, duration_s=report.duration))
    if report.failed:
        row['outcome'] = 'failed'
        event('assertion', outcome='failed', when=report.when,
              failure=str(report.longrepr))
    elif report.skipped and row['outcome'] != 'failed':
        row['outcome'] = 'skipped'
        event('skip', reason=str(report.longrepr))


def pytest_sessionfinish(session, exitstatus):
    subprocess.Popen.__init__ = _original_init
    # Close the sampling gap for direct children born just before worker exit.
    # The exact live Popen cannot be confused with a reused PID. A fixture leak
    # remains a failure even when this emergency teardown successfully reaps it.
    unclosed = [proc for proc in _processes if proc.poll() is None]
    for proc in unclosed:
        proc.terminate()
    deadline = time.monotonic()+5
    for proc in unclosed:
        try:
            proc.wait(timeout=max(.01, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
    for proc in unclosed:
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    if unclosed:
        session.exitstatus = 1
    for proc in _processes:
        event('process_exit', child_pid=proc.pid, returncode=proc.poll())
    report = os.environ.get('M_DYN_REPORT')
    if report:
        write_json(report, dict(exit_code=int(session.exitstatus), tests=list(_tests.values()),
            unclosed_child_pids=[proc.pid for proc in unclosed],
            remaining_child_pids=[proc.pid for proc in unclosed if proc.poll() is None],
            collected=session.testscollected, duration_s=time.monotonic()-session.config._m_started))


def pytest_sessionstart(session):
    session.config._m_started = time.monotonic()
