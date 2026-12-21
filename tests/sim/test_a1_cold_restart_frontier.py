"""An honest home that starts again WITHOUT its state, serving fewer fragments than before, was reported by
the checker (`guard_ledger_frontier_not_allowed`): it had committed records of a fragment it no longer
serves after the last record of the fragment it serves now, nothing named them to it, and the checker holds
every home to its own earlier records. Nothing in a record shows a restart, so the checker cannot tell this
from a home that leaves its own records out; the home is what changes: once per process, before it stamps,
it reads every fragment of the run to the relays' head. The checker's rule is untouched.

The scenes run the home's own functions (the guard, the ledger, the function that reads the relays at a
start or an adoption) and the checker's index; the relays are a list of committed records.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mesh.control.update_guards import UpdateGuardsPolicy, public_v2_policy
from mesh.guards import recorded_ledger as RL
from mesh.guards.engine import TrunkUpdateGuard
from mesh.runtime.trunk_syncer import syncer as SY

HOME = "home-H"


def _policy(**kw):
    return UpdateGuardsPolicy.from_sealed(public_v2_policy(recorded_ledger=True, **kw))


def _rec(g, u, stats, rows):
    return SimpleNamespace(
        fragment_id=g, version=u, kind="UPDATE", reason="", final=False, term=1, stats=dict(stats),
        contributors=[SimpleNamespace(node_id=n, disposition=d, offer_id=f"o{g}-{u}-{n}", per_class={}) for n, d in rows])


class _Relays:
    """The committed records, as `poll_records` gives them."""

    def __init__(self):
        self.chain: dict[int, list] = {}
        self.holder: dict[tuple[int, int], str] = {}
        self.polled: list[tuple[int, int]] = []
        self.away: set[int] = set()

    def commit(self, guard, g, u, rows=((1, "accepted"),)):
        guard.begin_round(g, u)
        rec = _rec(g, u, guard.round_stamp_stats(g, u), rows)
        guard.observe_replayed_record(g, rec)
        self.chain.setdefault(g, []).append(rec)
        self.holder[(g, u)] = HOME
        return rec

    def poll(self, g, since, include_blobs=False):
        self.polled.append((int(g), int(since)))
        if int(g) in self.away:
            raise OSError("relay away")
        out = [(r, None) for r in self.chain.get(int(g), ()) if int(r.version) > int(since)]
        self.served = getattr(self, "served", 0) + len(out)
        return out

    def faults(self, pol):
        return RL.RecordedLedgerIndex(pol, self.chain).frontier_faults(self.holder)


def _start_again(pol, relays, clock, serves, *, run_fragments):
    """A new process of the same home: it replays the fragments it serves and reads the relays through the
    home's own function, as `TrunkSyncer.__init__` and an adoption do."""
    guard = TrunkUpdateGuard(pol)
    guard.recorded._clock_ms = lambda: clock[0]
    syncer = SimpleNamespace(update_guards=guard, ledger_run_fragments=tuple(run_fragments))
    for p in serves:
        state = SimpleNamespace(meta={}, _replayed_records=list(relays.chain.get(p, ())))
        fetched = SY._predecessor_ledger_records(syncer, p, state, relays.poll)
        for rec in state._replayed_records:
            guard.observe_replayed_record(p, rec)
        for g, rec in fetched:
            guard.observe_ledger_record(g, rec)
        if getattr(state, "_ledger_whole", False):
            guard.recorded.own_history_read = True
            guard.recorded.whole_read_cache = None
    return guard, syncer


def _before_the_crash(pol, clock, first_of_fragment_0=True):
    relays = _Relays()
    h1 = TrunkUpdateGuard(pol)
    h1.recorded._clock_ms = lambda: clock[0]
    if first_of_fragment_0:
        clock[0] += 1000
        relays.commit(h1, 0, 1)
    for v in range(1, 5):
        clock[0] += 1000
        relays.commit(h1, 1, v, rows=((1, "accepted"), (9, "rejected:guard_norm_outlier")))
    return relays


def test_an_honest_home_that_starts_cold_on_a_subset_of_its_fragments_is_not_reported():
    pol, clock = _policy(), [0]
    relays = _before_the_crash(pol, clock)
    h2, _s = _start_again(pol, relays, clock, serves=(0,), run_fragments=(0, 1))
    assert h2.ledger_frontier() == {0: 1, 1: 4}                 # it holds again what it had committed
    for v in (2, 3):
        clock[0] += 1000
        relays.commit(h2, 0, v)
    assert relays.faults(pol) == []
    # and the strikes it had recorded on the fragment it no longer serves still count on the one it serves
    assert h2.ledger_read(0, 3, "9").action != "normal"


def test_the_same_when_the_fragment_it_serves_has_no_record_yet():
    pol, clock = _policy(), [0]
    relays = _before_the_crash(pol, clock, first_of_fragment_0=False)
    h2, _s = _start_again(pol, relays, clock, serves=(0,), run_fragments=(0, 1))
    for v in (1, 2, 3):
        clock[0] += 1000
        relays.commit(h2, 0, v)
    assert relays.faults(pol) == []


def test_the_whole_run_is_read_once_per_process_and_nothing_is_best_effort():
    pol, clock = _policy(), [0]
    relays = _before_the_crash(pol, clock)
    relays.away = {1}
    with pytest.raises(SY.ReplayError):
        _start_again(pol, relays, clock, serves=(0,), run_fragments=(0, 1))     # the home tries again
    relays.away = set()
    h2, syncer = _start_again(pol, relays, clock, serves=(0,), run_fragments=(0, 1))
    assert h2.recorded.own_history_read
    relays.polled.clear()
    # a later adoption by the same process reads what the last record names, as before
    state = SimpleNamespace(meta={}, _replayed_records=list(relays.chain[0]))
    assert SY._predecessor_ledger_records(syncer, 0, state, relays.poll) == [] and relays.polled == []
    assert not getattr(state, "_ledger_whole", False)


def test_without_the_key_and_without_the_run_s_fragments_nothing_changes():
    plain = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(public_v2_policy()))
    relays = _Relays()
    state = SimpleNamespace(meta={}, _replayed_records=[])
    assert SY._predecessor_ledger_records(SimpleNamespace(update_guards=plain, ledger_run_fragments=(0, 1)), 0, state, relays.poll) == []
    sealed = TrunkUpdateGuard(_policy())
    assert SY._predecessor_ledger_records(SimpleNamespace(update_guards=sealed), 0, state, relays.poll) == []
    assert relays.polled == []


def test_the_checker_still_reports_a_home_that_leaves_its_own_records_out():
    """The rule is not weakened: the same chain as the cold start's, written by a home that did NOT read
    the relays (or that leaves the records out on purpose), is reported as before."""
    pol, clock = _policy(), [0]
    relays = _before_the_crash(pol, clock)
    h2, _s = _start_again(pol, relays, clock, serves=(0,), run_fragments=())
    for v in (2, 3):
        clock[0] += 1000
        relays.commit(h2, 0, v)
    assert {(g, u, k) for g, u, k, _e, _a in relays.faults(pol)} == {(0, 3, "guard_ledger_frontier_not_allowed")}



def test_a_home_that_takes_several_fragments_at_a_start_reads_the_run_once():
    """The runner prepares every arriving fragment before it adds the first (ops/a1/run_syncer_home.py):
    the whole-run read is made by the first and reused by the others."""
    pol, clock = _policy(), [0]
    relays = _Relays()
    h1 = TrunkUpdateGuard(pol)
    h1.recorded._clock_ms = lambda: clock[0]
    for v in range(1, 4):
        for g in (0, 1, 2, 3):
            clock[0] += 1000
            relays.commit(h1, g, v)
    guard = TrunkUpdateGuard(pol)
    guard.recorded._clock_ms = lambda: clock[0]
    syncer = SimpleNamespace(update_guards=guard, ledger_run_fragments=(0, 1, 2, 3))
    prepared = []
    for p in (0, 1, 2):                                   # three prepared, none added yet
        state = SimpleNamespace(meta={}, _replayed_records=list(relays.chain[p]))
        prepared.append((p, state, SY._predecessor_ledger_records(syncer, p, state, relays.poll)))
    assert relays.served == 12, relays.served             # 4 fragments of 3 records: every record read once, not three times
    assert all(getattr(state, "_ledger_whole", False) for _p, state, _f in prepared)
    for p, state, fetched in prepared:
        for rec in state._replayed_records:
            guard.observe_replayed_record(p, rec)
        for g, rec in fetched:
            guard.observe_ledger_record(g, rec)
        guard.recorded.own_history_read = True
        guard.recorded.whole_read_cache = None
    assert guard.ledger_frontier() == {0: 3, 1: 3, 2: 3, 3: 3}
    for p in (0, 1, 2):
        clock[0] += 1000
        relays.commit(guard, p, 4)
    assert relays.faults(pol) == []
