"""Review finding H7: a compressed publication (and a compact offer section) must be ONE zstd frame and
nothing else on every zstd binding, and the decompressor must never produce or allocate more than the caller
allows, whatever the frame header says.

Each binding runs in its own child process with the real ``canon_zstd`` and ``zblob`` modules
(``_zstd_backend_probe.py``): the C library through ctypes in this interpreter, ``compression.zstd`` in
a Python 3.14 found on the machine, ``zstandard`` in this interpreter when importable or from the directory
named by TEST_ZSTANDARD_PATH (a test-only locator of an installed package, read by this test alone).
A binding that this machine does not have is skipped and named.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("_zstd_backend_probe.py")
BINDINGS = ("ctypes-libzstd", "compression.zstd", "zstandard")
FUZZ_CASES = 4000
MIB = 1 << 20


def _interpreter(binding: str):
    if binding == "ctypes-libzstd":
        return sys.executable, None
    if binding == "compression.zstd":
        if sys.version_info >= (3, 14):
            return sys.executable, None
        for cand in (shutil.which("python3.14"), "/usr/local/bin/python3.14", "/opt/homebrew/bin/python3.14"):
            if cand and Path(cand).exists():
                return cand, None
        return None, None
    try:
        import zstandard  # noqa: F401
        return sys.executable, None
    except ImportError:
        extra = os.environ.get("TEST_ZSTANDARD_PATH", "")
        return (sys.executable, extra) if extra and (Path(extra) / "zstandard").exists() else (None, None)


def _run(binding: str, request: dict):
    exe, extra = _interpreter(binding)
    if exe is None:
        return None
    cmd = [exe, str(PROBE), str(REPO), binding] + ([extra] if extra else [])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, input=json.dumps(request), capture_output=True, text=True, timeout=110, env=env)
    assert proc.returncode == 0, f"{binding} probe failed:\n{proc.stderr[-3000:]}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return None if out.get("unavailable") else out


@functools.lru_cache(maxsize=None)
def _results():
    first = {b: _run(b, {"seed": 7, "fuzz": 0}) for b in BINDINGS}
    out = {}
    for b in BINDINGS:
        if first[b] is None:
            out[b] = None
            continue
        foreign = {f"{other}/{name}": hx for other in BINDINGS if other != b and first[other]
                   for name, hx in first[other]["own"].items()}
        out[b] = _run(b, {"seed": 7, "fuzz": FUZZ_CASES, "foreign": foreign})
    return out


def _res(binding: str) -> dict:
    res = _results()[binding]
    if res is None:
        pytest.skip(f"NOT RUN: {_why_missing(binding)}. The single-frame rule is UNTESTED for the {binding} "
                    f"binding on this machine")
    return res


def _why_missing(binding: str) -> str:
    if binding == "compression.zstd":
        return "no Python 3.14 interpreter was found (python3.14 on PATH, /usr/local/bin, /opt/homebrew/bin)"
    if binding == "zstandard":
        return ("the zstandard package is not importable here; set TEST_ZSTANDARD_PATH to a site-packages "
                "directory that holds it")
    return "libzstd was not found"


def test_every_binding_ran_or_the_gap_is_reported():
    """A binding that did not run is a warning in the summary of every run of this file, and a failure
    where the run says all three must be there (TEST_REQUIRE_ALL_ZSTD_BINDINGS=1)."""
    missing = [b for b in BINDINGS if _results()[b] is None]
    if not missing:
        return
    text = "; ".join(f"{b}: {_why_missing(b)}" for b in missing)
    if os.environ.get("TEST_REQUIRE_ALL_ZSTD_BINDINGS", "") == "1":
        pytest.fail(f"zstd bindings NOT TESTED: {text}")
    import warnings
    warnings.warn(pytest.PytestWarning(f"zstd bindings NOT TESTED on this machine: {text}"))


def test_at_least_the_c_library_binding_ran():
    assert _results()["ctypes-libzstd"] is not None, "no libzstd on this machine: nothing was tested"
    print("bindings tested:", {b: (r["library"] if r else None) for b, r in _results().items()})


@pytest.mark.parametrize("binding", BINDINGS)
def test_honest_containers_round_trip_and_bytes_are_stable(binding):
    res = _res(binding)
    assert all(res["roundtrip"].values()), res["roundtrip"]
    assert res["plain_roundtrip"] is True
    assert res["empty_expected0"] == ""


@pytest.mark.parametrize("binding", BINDINGS)
def test_containers_written_by_the_other_bindings_unwrap_here(binding):
    res = _res(binding)
    assert all(res["foreign"].values()), res["foreign"]


@pytest.mark.parametrize("binding", BINDINGS)
def test_anything_after_the_one_frame_is_refused(binding):
    """The review's two probes (an appended empty frame, an appended skippable frame) and two more."""
    res = _res(binding)
    accepted = sorted(k for k, v in res["appended"].items() if v != "ZBlobError")
    assert not accepted, f"{binding} unwrapped containers with bytes after the frame: {accepted}"


@pytest.mark.parametrize("binding", BINDINGS)
def test_a_frame_without_a_content_size_cannot_expand_past_the_expected_size(binding):
    """A 2 KiB frame that expands to 64 MiB, given to decompress() with expected sizes 0, 1 and 4096 (zero is
    the size a compact offer with no positions declares)."""
    res = _res(binding)
    assert set(res["bomb"]) == {"0", "1", "4096"}, f"{binding}: the probe did not try every expected size: {sorted(res['bomb'])}"
    for expected, row in res["bomb"].items():
        assert row["verdict"] == ["raised", "ValueError"], (binding, expected, row)
        assert row["peak"] < 2 * MIB, f"{binding}: expected_size={expected} allocated {row['peak']} bytes"


@pytest.mark.parametrize("binding", BINDINGS)
def test_a_header_that_declares_more_than_expected_allocates_nothing(binding):
    res = _res(binding)
    assert res["liar"]["verdict"] == ["raised", "ValueError"], res["liar"]
    assert res["liar"]["peak"] < 2 * MIB, res["liar"]


@pytest.mark.parametrize("binding", BINDINGS)
def test_fuzzed_containers_give_the_declared_blob_or_the_documented_error_in_bounded_memory(binding):
    res = _res(binding)["fuzz"]
    assert res["cases"] == FUZZ_CASES
    assert res["n_bad"] == 0, res["bad"]
    # the largest honest inner blob here is 70,000 bytes and the fragment's cap is res["cap"] (about 590 KiB)
    assert res["max_peak"] < res["cap"] + 2 * MIB, res
    print(binding, "fuzz:", res)
