"""The supervisor's start reads are made again ONLY when the accepted head has moved forward.

``mesh/runtime/fleet_provider._start_reads_on_one_head`` wraps the committed start reads of
``supervisor_service`` (the verified cut, the documents read through it, the join gate). A read that ends
``HEAD_BELOW_FLOOR`` because the learner's own keeper adopted the NEXT head under it is made again on that
head. Everything else ends the start exactly as before; in particular nothing here can accept an older head:

* the same head still current: the refusal is not about a publication, it is raised;
* a head with a LOWER sequence, or of another lineage, or one that is not the acceptor's adopted floor: raised;
* any other status: raised, the read is not made again;
* the boot deadline passed, or the start cancelled: raised.

The keeper below is a stand-in that only answers ``current()`` and carries an acceptor's two fields: these
tests are about the rule of the helper. The interplay with real relays, a real control store and a real
learner is tests/node_supervisor/test_head_published_under_the_start_reads.py.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mesh.runtime import fleet_provider as FP
from mesh.wire.status import DynError, DynStatus as D


def _head(seq, lineage="lin-a"):
    return SimpleNamespace(head_cid=b"h%d-%s" % (seq, lineage.encode()), head={"seq": seq, "lineage_id": lineage})


class _Keeper:
    def __init__(self, accepted):
        self.acceptor = SimpleNamespace(adopted=None, floor=None)
        self.adopt(accepted)

    def adopt(self, accepted, *, as_floor=True):
        self.accepted = accepted
        if as_floor and accepted is not None:
            self.acceptor.adopted = accepted
            self.acceptor.floor = SimpleNamespace(head_cid=accepted.head_cid, seq=accepted.head["seq"])

    def current(self):
        return self.accepted


def _reads(keeper, script):
    """A read that plays ``script``: each entry is (what the keeper holds after the read began, outcome)."""
    calls = []

    def read():
        change, outcome = script[len(calls)]
        calls.append(keeper.current())
        change(keeper)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return read, calls


def _run(keeper, read, *, deadline_in_s=30.0, cancel=None):
    return FP._start_reads_on_one_head(keeper, read, deadline=time.monotonic() + deadline_in_s,
                                       cancel=cancel or threading.Event())


def _below(detail="accepted cut changed"):
    return DynError(D.HEAD_BELOW_FLOOR, detail)


def test_a_newer_head_adopted_under_the_read_is_followed():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8)), _below()), (lambda k: None, "inputs")])
    assert _run(keeper, read) == "inputs"
    assert [c.head["seq"] for c in calls] == [7, 8]


def test_every_head_of_a_row_of_publications_is_followed_until_one_holds():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8)), _below("committed join inputs")),
                                  (lambda k: k.adopt(_head(9)), _below()),
                                  (lambda k: None, "inputs")])
    assert _run(keeper, read) == "inputs"
    assert [c.head["seq"] for c in calls] == [7, 8, 9]


def test_the_refusal_stays_when_the_head_did_not_move():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: None, _below("cut is not the accepted floor")), (lambda k: None, "never")])
    with pytest.raises(DynError) as err:
        _run(keeper, read)
    assert err.value.status == D.HEAD_BELOW_FLOOR and "cut is not the accepted floor" in str(err.value)
    assert len(calls) == 1


def test_an_older_head_is_never_followed():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(6)), _below()), (lambda k: None, "never")])
    with pytest.raises(DynError) as err:
        _run(keeper, read)
    assert err.value.status == D.HEAD_BELOW_FLOOR and len(calls) == 1


def test_a_head_of_another_lineage_is_not_followed():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8, "lin-b")), _below()), (lambda k: None, "never")])
    with pytest.raises(DynError):
        _run(keeper, read)
    assert len(calls) == 1


def test_a_head_that_is_not_the_acceptors_adopted_floor_is_not_followed():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8), as_floor=False), _below()), (lambda k: None, "never")])
    with pytest.raises(DynError):
        _run(keeper, read)
    assert len(calls) == 1
    # and a floor that names another head than the adopted one
    keeper = _Keeper(_head(7))

    def split(k):
        k.adopt(_head(8))
        k.acceptor.floor = SimpleNamespace(head_cid=b"other", seq=8)

    read, calls = _reads(keeper, [(split, _below()), (lambda k: None, "never")])
    with pytest.raises(DynError):
        _run(keeper, read)
    assert len(calls) == 1


def test_no_usable_head_after_the_refusal_is_not_followed():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(None), _below()), (lambda k: None, "never")])
    with pytest.raises(DynError):
        _run(keeper, read)
    assert len(calls) == 1


@pytest.mark.parametrize("status", [D.HEAD_STALE, D.REFUSED_DIGEST, D.REFUSED_POLICY, D.WRONG_INCARNATION,
                                    D.RETRY_UNAVAILABLE, D.REFUSED_AUTH])
def test_any_other_refusal_ends_the_start_as_before(status):
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8)), DynError(status, "x")), (lambda k: None, "never")])
    with pytest.raises(DynError) as err:
        _run(keeper, read)
    assert err.value.status == status and len(calls) == 1


def test_an_error_that_is_not_a_refusal_passes_through():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8)), ValueError("x")), (lambda k: None, "never")])
    with pytest.raises(ValueError):
        _run(keeper, read)
    assert len(calls) == 1


def test_after_the_boot_deadline_the_refusal_is_raised():
    keeper = _Keeper(_head(7))
    read, calls = _reads(keeper, [(lambda k: k.adopt(_head(8)), _below()), (lambda k: None, "never")])
    with pytest.raises(DynError) as err:
        _run(keeper, read, deadline_in_s=-1.0)
    assert err.value.status == D.HEAD_BELOW_FLOOR and len(calls) == 1


def test_a_cancelled_start_raises_the_refusal():
    keeper, cancel = _Keeper(_head(7)), threading.Event()

    def adopt_and_cancel(k):
        k.adopt(_head(8))
        cancel.set()

    read, calls = _reads(keeper, [(adopt_and_cancel, _below()), (lambda k: None, "never")])
    with pytest.raises(DynError):
        _run(keeper, read, cancel=cancel)
    assert len(calls) == 1
