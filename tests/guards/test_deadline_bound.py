"""Nothing under tests/guards may block without a deadline.

1. A test that blocks forever is ended by the directory's watchdog with status 124 and a stack dump.
2. No test file in this directory calls a blocking primitive without a timeout.
"""
from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

_BLOCKING_TEST = '''
import threading

def test_blocks_forever():
    threading.Event().wait()
'''


def test_blocking_test_is_ended_by_the_watchdog(tmp_path) -> None:
    conftest = HERE / "conftest.py"
    if conftest.is_file():
        shutil.copy(conftest, tmp_path / "conftest.py")
    (tmp_path / "test_blocker.py").write_text(_BLOCKING_TEST)
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                "--rootdir", str(tmp_path), "-o", "guards_test_deadline_s=3",
                str(tmp_path / "test_blocker.py"),
            ],
            capture_output=True, text=True, timeout=40, cwd=str(tmp_path),
        )
    except subprocess.TimeoutExpired:
        raise AssertionError("a blocking test under the guards conftest was not ended within 40 s")
    elapsed = time.monotonic() - started
    assert proc.returncode == 124, (proc.returncode, proc.stdout[-400:], proc.stderr[-400:])
    assert "GUARDS_TEST_DEADLINE_EXCEEDED" in proc.stderr
    assert "test_blocks_forever" in proc.stderr
    assert elapsed < 30.0


_SUBPROCESS_CALLS = {"run", "call", "check_call", "check_output"}
_ZERO_ARG_BLOCKERS = {"join", "wait", "communicate", "acquire", "get", "result", "recv", "accept"}


def _unbounded_calls(path: Path) -> list[str]:
    out: list[str] = []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        # A call that is bounded by other means says so on its own line: "# bounded: <why>".
        if "# bounded:" in lines[node.lineno - 1]:
            continue
        name = node.func.attr
        kw = {k.arg for k in node.keywords}
        owner = node.func.value
        if (
            name in _SUBPROCESS_CALLS
            and isinstance(owner, ast.Name)
            and owner.id == "subprocess"
            and "timeout" not in kw
        ):
            out.append(f"{path.name}:{node.lineno} subprocess.{name} without timeout")
        elif name == "Popen" and isinstance(owner, ast.Name) and owner.id == "subprocess":
            out.append(f"{path.name}:{node.lineno} subprocess.Popen (use subprocess.run with timeout)")
        elif name in _ZERO_ARG_BLOCKERS and not node.args and "timeout" not in kw and not kw:
            out.append(f"{path.name}:{node.lineno} .{name}() without timeout")
    return out


def test_no_unbounded_blocking_call_in_this_directory() -> None:
    offenders: list[str] = []
    for path in sorted(HERE.glob("*.py")):
        offenders.extend(_unbounded_calls(path))
    assert offenders == [], offenders
