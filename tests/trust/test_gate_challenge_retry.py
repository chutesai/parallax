"""Found by the emulated Spark join: the learner asked for its attestation challenge once; the coordinator
answered RETRY_UNAVAILABLE (fewer validators than the threshold had answered within its own short wait, on a
host busy emulating the machine) and the join ended, naming none of what the validators had said. A busy
validator set is not a refusal: the challenge is asked again a bounded number of times, and a final failure
names each validator's answer. A real refusal is not retried.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from mesh.control import attestation as A  # noqa: E402
from mesh.participant.attest import client as C  # noqa: E402

RO = {"run_genesis_id": "ab" * 16, "run_id": "cd" * 16, "lineage_id": "ef" * 16}


class _Attestor:
    kind = A.CLASS_SOFTWARE

    def subject(self):
        return {"key": b"\x01" * 32}

    def open_challenge(self, ch):
        raise _Reached()


class _Reached(Exception):
    pass


def _run(replies, monkeypatch):
    monkeypatch.setattr(C, "CHALLENGE_RETRY_WAIT_S", 0.0, raising=False)
    calls = []

    def post(path, body):
        calls.append(path)
        return replies[min(len(calls), len(replies)) - 1]
    try:
        C.attest_for_admission(run_object=RO, attestor=_Attestor(), release=b"\x11" * 32, node_seed=b"\x02" * 32, post=post)
    except _Reached:
        return calls, None
    except RuntimeError as exc:
        return calls, str(exc)
    return calls, "returned"


BUSY = {"ok": False, "status": "RETRY_UNAVAILABLE", "error": "0 validators answered the challenge, 2 needed",
        "errors": {"https://127.0.0.1:9701": "timed out", "https://127.0.0.1:9702": "timed out"}}
OK = {"ok": True, "challenges": [{"verifier": "val-00", "c_b64": "AAAA"}]}


def test_busy_validators_are_asked_again_and_the_join_goes_on(monkeypatch):
    calls, err = _run([BUSY, BUSY, OK], monkeypatch)
    assert err is None and calls == ["/attest-challenge"] * 3


def test_validators_that_stay_busy_end_the_join_with_what_each_one_said(monkeypatch):
    calls, err = _run([BUSY], monkeypatch)
    assert len(calls) == C.CHALLENGE_ATTEMPTS and 2 <= C.CHALLENGE_ATTEMPTS <= 10
    assert "REFUSED_ATTESTATION: challenge: 0 validators answered" in err and "timed out" in err and "9701" in err


def test_a_refusal_is_not_asked_again(monkeypatch):
    calls, err = _run([{"ok": False, "status": "REFUSED_AUTH", "error": "attest_class_not_admitted"}], monkeypatch)
    assert calls == ["/attest-challenge"] and "attest_class_not_admitted" in err
