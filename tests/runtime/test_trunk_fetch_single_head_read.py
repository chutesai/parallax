"""A mirror answered every version fetch with two reads of the fragment's public head.

`records_since` on a relay that is not the fragment's home checked the head for a regressed chain
before reading the rows and again after, each a database read (measured: 12 percent of a relay's
sampled work at 85 learners, an unpublished measurement). With `single_head_check` set (the relay
sets it under a sealed relay tier policy) the check runs once, after the rows are read: a regressed
chain is still refused before anything is returned. Unset, both reads happen as before.
"""
import types

import pytest

from mesh.runtime.backbone import trunk_home as TH


def _mirror(single):
    home = object.__new__(TH.TrunkHome)
    calls = {"guard": 0, "sync": 0, "rows": 0}
    home.single_head_check = single
    home.is_home = lambda f: False
    order = []

    def guard(run_id, f):
        calls["guard"] += 1
        order.append("guard")
        if home.regressed:
            raise TH.MirrorRegressed("regressed")
        return {"version": 3}

    def rows(run_id, f, since, limit=0):
        calls["rows"] += 1
        order.append("rows")
        return []

    home.regressed = False
    home._guarded_head = guard
    home._mirror_sync = lambda run_id, f: calls.__setitem__("sync", calls["sync"] + 1)
    home.store = types.SimpleNamespace(trunk_public_versions_since=rows)
    home._record = lambda *a, **k: None
    return home, calls, order


def test_single_head_check_reads_the_head_once_after_the_rows():
    home, calls, order = _mirror(True)
    out, head = home.records_since("run", 0, 0)
    assert out == [] and head == {"version": 3}
    assert calls == {"guard": 1, "sync": 1, "rows": 1} and order == ["rows", "guard"]


def test_single_head_check_still_refuses_a_regressed_chain_and_returns_nothing():
    home, calls, _ = _mirror(True)
    home.regressed = True
    with pytest.raises(TH.MirrorRegressed):
        home.records_since("run", 0, 0)
    assert calls["guard"] == 1


def test_default_keeps_both_head_checks():
    home, calls, order = _mirror(False)
    home.records_since("run", 0, 0)
    assert calls["guard"] == 2 and order == ["guard", "rows", "guard"]
    assert TH.TrunkHome.single_head_check is False
