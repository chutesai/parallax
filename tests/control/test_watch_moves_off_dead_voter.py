"""A control store WATCH must not stay on a dead voter (an internal lane, named item (e)).

The store client opened every watch on its FIRST endpoint, every time. With three voters and the first one
dead (the pilot's layout: three voter processes on one host) the reads and writes of the same client moved to
the next voter, and its watches never opened again: a consumer that opens the stream again after it ends
asked the dead voter again, for good. A voter that stands still but still accepts connections (a dead peer
that looks alive) was the same after the stream's own idle bound ended it.

Every test here runs THREE REAL voters (the real control store binary). A consumer in these tests does what
the product's consumers do: when the stream ends it opens the watch again from the revision after the last
one it was given.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from mesh.control.client import Compacted, Delete, Put
from tests.control._three_voters import three_voters

PREFIX = "test/watched/"
TIMEOUT_S = 2.0                         # the trunk home's store timeout: the stream's own idle bound
MOVE_BOUND_S = 2 * TIMEOUT_S + 3.0      # one idle bound to notice, one to give up on the voter, and slack


class Consumer:
    """Opens the watch again whenever its stream ends, from the revision after the last one it was given."""

    def __init__(self, store, start_revision: int):
        self.store, self.next_revision = store, int(start_revision)
        self.seen: list[tuple[int, str, str]] = []        # (revision, PUT or DELETE, key)
        self.seen_at: dict[str, float] = {}
        self.opened_on: list[str] = []
        self.compacted: Compacted | None = None
        self.stop = threading.Event()
        self._watch = None
        self.thread = threading.Thread(target=self._run, name="test-consumer", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                w = self._watch = self.store.watch(PREFIX, self.next_revision)
                for batch in w:
                    if not self.opened_on or self.opened_on[-1] != w.endpoint:
                        self.opened_on.append(w.endpoint)
                    for ev in batch.events:
                        self.seen.append((batch.revision, ev.type, ev.row.key))
                        self.seen_at.setdefault(f"{ev.type} {ev.row.key}", time.monotonic())
                    self.next_revision = batch.revision + 1
            except Compacted as exc:
                self.compacted = exc
                return
            except Exception:  # noqa: BLE001 - as the product's consumers: try again
                pass
            self.stop.wait(0.2)

    def wait_for(self, what: str, bound_s: float) -> float | None:
        """Seconds until ``what`` ("PUT key" / "DELETE key") was given to the consumer, None if not in the bound."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < bound_s:
            if what in self.seen_at:
                return self.seen_at[what] - t0
            time.sleep(0.02)
        return None

    def close(self) -> None:
        self.stop.set()
        if self._watch is not None:
            self._watch.close()
        self.thread.join(timeout=10.0)


def _key(name: str) -> str:
    return PREFIX + name


def test_all_voters_alive_the_watch_is_on_the_first_endpoint_as_before(tmp_path: Path):
    with three_voters(tmp_path) as world:
        store, writer = world.store(timeout=TIMEOUT_S), world.store(first="v1", timeout=TIMEOUT_S)
        before = {n: world.watch_streams_opened(n) for n in ("v0", "v1", "v2")}
        consumer = Consumer(store, store.revision() + 1)
        try:
            writer.txn([], [Put(_key("a"), b"1")])
            assert consumer.wait_for("PUT " + _key("a"), 5.0) is not None
            time.sleep(TIMEOUT_S + 1.0)               # one idle bound: the stream ends and is opened again
            writer.txn([], [Put(_key("b"), b"1")])
            assert consumer.wait_for("PUT " + _key("b"), 5.0) is not None
            after = {n: world.watch_streams_opened(n) for n in ("v0", "v1", "v2")}
            assert after["v0"] - before["v0"] >= 2
            assert after["v1"] == before["v1"] and after["v2"] == before["v2"]
            assert consumer.opened_on == [world.client["v0"]]
        finally:
            consumer.close()
            store.close()
            writer.close()


def test_a_new_watch_opens_on_a_live_voter_when_the_first_endpoint_is_dead(tmp_path: Path):
    with three_voters(tmp_path) as world:
        store, writer = world.store(timeout=TIMEOUT_S), world.store(first="v1", timeout=TIMEOUT_S)
        world.kill("v0")
        consumer = Consumer(store, writer.revision() + 1)
        try:
            writer.txn([], [Put(_key("a"), b"1")])
            waited = consumer.wait_for("PUT " + _key("a"), MOVE_BOUND_S)
            assert waited is not None, (
                f"the first voter is dead, two are alive, a row under the watched prefix changed and the watch "
                f"gave nothing in {MOVE_BOUND_S} s (the same client READS through the live voters: "
                f"revision {store.revision()})")
            assert consumer.opened_on == [world.client["v1"]]
        finally:
            consumer.close()
            store.close()
            writer.close()


def test_the_voter_under_a_watch_is_killed_the_watch_moves_and_resumes_without_loss_or_repeat(tmp_path: Path):
    with three_voters(tmp_path) as world:
        store, writer = world.store(timeout=TIMEOUT_S), world.store(first="v1", timeout=TIMEOUT_S)
        consumer = Consumer(store, store.revision() + 1)
        try:
            writer.txn([], [Put(_key("a"), b"1")])
            assert consumer.wait_for("PUT " + _key("a"), 5.0) is not None
            world.kill("v0")
            # the changes the consumer must be given, made while its stream is gone: a new row, a DELETED row
            # (no read of the rows that changed can show a deletion: only the stream can), a row written twice
            made = []
            for op, what in ((Put(_key("b"), b"1"), "PUT"), (Delete(_key("a")), "DELETE"),
                             (Put(_key("c"), b"1"), "PUT"), (Put(_key("c"), b"2"), "PUT")):
                for _ in range(40):                  # the killed voter may have been the leader
                    try:
                        made.append((writer.txn([], [op]).revision, what, op.key))
                        break
                    except Exception:  # noqa: BLE001
                        time.sleep(0.25)
            assert len(made) == 4
            waited = consumer.wait_for("DELETE " + _key("a"), MOVE_BOUND_S)
            assert waited is not None, (
                f"the voter under the watch was killed {MOVE_BOUND_S} s ago, two voters are alive, and the "
                f"consumer was not given the deletion made after the kill; it was given {consumer.seen}")
            time.sleep(1.0)
            assert consumer.seen[1:] == made, "every change once, in the store's order"
            assert consumer.opened_on == [world.client["v0"], world.client["v1"]]

            # the killed voter comes back: nothing breaks, nothing is given twice, the stream stays where it is
            world.start_again("v0")
            later = [(writer.txn([], [Put(_key("d"), b"1")]).revision, "PUT", _key("d")),
                     (writer.txn([], [Delete(_key("b"))]).revision, "DELETE", _key("b"))]
            assert consumer.wait_for("DELETE " + _key("b"), MOVE_BOUND_S) is not None
            time.sleep(TIMEOUT_S + 1.5)               # an idle bound passes: the stream is opened again
            later.append((writer.txn([], [Put(_key("e"), b"1")]).revision, "PUT", _key("e")))
            assert consumer.wait_for("PUT " + _key("e"), MOVE_BOUND_S) is not None
            assert consumer.seen[1:] == made + later
            assert sorted(r for r, _, _ in consumer.seen) == [r for r, _, _ in consumer.seen]
            assert consumer.opened_on == [world.client["v0"], world.client["v1"]]
        finally:
            consumer.close()
            store.close()
            writer.close()


def test_a_voter_that_stands_still_but_accepts_connections_does_not_hold_the_watch(tmp_path: Path):
    """A dead peer that looks alive: the voter's process is stopped, its port still accepts connections. The
    stream's own idle bound ends it; the watch is then opened on a voter that answers."""
    with three_voters(tmp_path) as world:
        world.move_leader_off("v0")
        store, writer = world.store(timeout=TIMEOUT_S), world.store(first="v1", timeout=TIMEOUT_S)
        consumer = Consumer(store, store.revision() + 1)
        try:
            writer.txn([], [Put(_key("a"), b"1")])
            assert consumer.wait_for("PUT " + _key("a"), 5.0) is not None
            world.stand_still("v0")
            rev_b = writer.txn([], [Put(_key("b"), b"1")]).revision
            rev_del = writer.txn([], [Delete(_key("a"))]).revision
            waited = consumer.wait_for("DELETE " + _key("a"), MOVE_BOUND_S)
            assert waited is not None, (
                f"the first voter stands still (its port accepts connections), two voters answer, and "
                f"{MOVE_BOUND_S} s after a deletion the consumer was given only {consumer.seen}")
            assert consumer.seen[1:] == [(rev_b, "PUT", _key("b")), (rev_del, "DELETE", _key("a"))]
            # the next opening does not pay the dead voter's bound again
            time.sleep(TIMEOUT_S + 1.0)
            writer.txn([], [Put(_key("c"), b"1")])
            again = consumer.wait_for("PUT " + _key("c"), MOVE_BOUND_S)
            assert again is not None and again < 1.5, f"the stream was opened on the voter that stands still again: {again}"
        finally:
            consumer.close()
            store.close()
            writer.close()


def test_a_compacted_resume_revision_is_said_also_when_the_first_voter_is_dead(tmp_path: Path, caplog):
    """The consumer was away while rows changed and the history was compacted past its revision: the stream
    must refuse with the compaction (the consumer then reads everything again), not end without a word."""
    with three_voters(tmp_path) as world:
        store, writer = world.store(timeout=TIMEOUT_S), world.store(first="v1", timeout=TIMEOUT_S)
        resume_at = store.revision() + 1
        for i in range(5):
            writer.txn([], [Put(_key(f"k{i}"), b"1")])
        world.kill("v0")
        head = 0
        for _ in range(40):
            try:
                head = writer.txn([], [Put(_key("last"), b"1")]).revision
                break
            except Exception:  # noqa: BLE001 - the killed voter may have been the leader
                time.sleep(0.25)
        assert head > resume_at
        world.compact(head)
        with caplog.at_level(logging.INFO, logger="mesh.control.client"):
            consumer = Consumer(store, resume_at)
            try:
                deadline = time.monotonic() + MOVE_BOUND_S
                while consumer.compacted is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert consumer.compacted is not None, (
                    f"the revision to resume from ({resume_at}) is compacted (history starts at {head}) and the "
                    f"watch did not say so in {MOVE_BOUND_S} s: given {consumer.seen}")
                assert consumer.compacted.compact_revision == head
                assert consumer.seen == []
            finally:
                consumer.close()
                store.close()
                writer.close()


def test_an_endpoint_the_caller_names_is_used_alone(tmp_path: Path):
    """A caller that names the watch's endpoint gets that endpoint or nothing, as before."""
    with three_voters(tmp_path) as world:
        store = world.store(timeout=TIMEOUT_S)
        try:
            world.kill("v0")
            w = store.watch(PREFIX, 1, endpoint=world.client["v0"])
            assert list(w) == [] and w.error is not None and w.endpoint == world.client["v0"]
        finally:
            store.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
