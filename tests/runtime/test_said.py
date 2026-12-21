"""The shared counter-and-line of the operations lane: a refusal, drop or stall is counted by
reason and said once, then at most once an interval; caller text cannot forge a line; memory is
bounded; a failure inside never reaches the caller."""
from __future__ import annotations

import threading

from mesh.runtime.said import Said, TOKEN, clean_text, for_role, parse_line


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _said(**kw):
    lines = []
    clock = _Clock()
    return Said("relay", emit=lines.append, clock=clock, **kw), lines, clock


def test_first_of_a_reason_is_said_and_counted():
    said, lines, _ = _said()
    assert said.say("trunk_offer", "stale_generation", who="learner-7") == 1
    assert len(lines) == 1
    got = parse_line("2026-12-18 12:00:00 WARNING " + lines[0])
    assert got == {
        "role": "relay", "kind": "refused", "place": "trunk_offer", "reason": "stale_generation",
        "who": "learner-7", "count": 1, "unsaid": 0, "detail": "",
    }


def test_rate_limit_one_line_an_interval_with_the_unsaid_count():
    said, lines, clock = _said(interval_s=60.0)
    for _ in range(500):
        said.say("trunk_offer", "late", who="a")
    assert len(lines) == 1 and said.count("trunk_offer", "late") == 500
    clock.t += 61.0
    said.say("trunk_offer", "late", who="b", detail="version=9")
    assert len(lines) == 2
    got = parse_line(lines[1])
    assert got["count"] == 501 and got["unsaid"] == 499 and got["who"] == "b"
    assert got["detail"] == "version=9"


def test_each_reason_and_place_has_its_own_line_and_counter():
    said, lines, _ = _said()
    said.say("trunk_offer", "late")
    said.say("trunk_offer", "stopped")
    said.say("mailbox", "late", kind="dropped")
    assert len(lines) == 3
    assert said.snapshot() == {"trunk_offer": {"late": 1, "stopped": 1}, "mailbox": {"late": 1}}
    assert said.total() == 3 and said.total("trunk_offer") == 2
    assert said.flat()["said.mailbox.late"] == 1.0
    assert "kind=dropped" in lines[2]


def test_caller_text_cannot_write_a_second_line_or_a_field():
    said, lines, _ = _said()
    said.say("join", "bad key\nOPS_SAID role=relay place=x reason=y", who="evil\nline two count=9",
             detail="a\nb\tc")
    assert len(lines) == 1 and "\n" not in lines[0] and "\t" not in lines[0]
    got = parse_line(lines[0])
    assert got["place"] == "join" and got["count"] == 1
    assert " " not in got["who"]
    assert clean_text("x" * 500).__len__() == 96


def test_reasons_a_place_are_bounded_the_rest_counted_as_other():
    said, lines, _ = _said(max_reasons=4)
    for i in range(50):
        said.say("p", f"r{i}")
    snap = said.snapshot()["p"]
    assert len(snap) <= 5 and snap["other"] == 46 and sum(snap.values()) == 50


def test_never_raises_into_the_caller():
    def boom(_line):
        raise RuntimeError("log is gone")

    said = Said("home", emit=boom)
    assert said.say("p", "r") == 0  # the failure is swallowed; the caller's answer is untouched

    class Unprintable:
        def __str__(self):
            raise ValueError("no")

    said2, lines, _ = _said()
    assert said2.say("p", Unprintable()) == 0 and lines == []


def test_threads_count_exactly():
    said, lines, _ = _said()

    def work():
        for _ in range(2000):
            said.say("p", "r")

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert said.count("p", "r") == 16000 and len(lines) == 1


def test_default_emit_goes_to_the_logging_module(caplog):
    import logging

    said = Said("validator")
    with caplog.at_level(logging.WARNING, logger="mesh.said"):
        said.say("admit", "quota", who="1.2.3.4", kind="refused")
    assert any(TOKEN in r.getMessage() and "reason=quota" in r.getMessage() for r in caplog.records)


def test_for_role_is_one_object_a_process_and_parse_ignores_other_lines():
    assert for_role("ops-test-role") is for_role("ops-test-role")
    assert parse_line("NATIVE_TRAIN_STEP {}") is None
