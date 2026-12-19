"""EVL page contract (b129 RCA, evl_lag_s): a relay page is ``truncated``
unless EVERY differing key up to its frontier is on the page. A key whose
absolute cannot be encoded used to be skipped silently while the page
reported complete, and the consumer then advanced its catch-up clock
(adopter readiness) without holding that key."""
from __future__ import annotations

import types

from tests.runtime.test_evl_client import (  # noqa: F401 - fixtures/helpers
    _Controller,
    _FakePb,
    _FetchBlobStub,
    _artifact,
    _mesh,
    _receiver,
    _serve_item,
)
from tests.runtime.test_expert_log import (  # noqa: F401 - pytest fixtures
    KEY2,
    WIRE2,
    _feed,
    _history,
    evl_on,
    make_log,
    store,
)

from mesh.runtime.backbone import client as client_mod


def test_relay_marks_a_page_with_an_unencodable_key_truncated(make_log, monkeypatch):
    log = make_log()
    _codes, frames = _history(3)
    _feed(log, frames)
    _codes2, frames2 = _history(3, key=KEY2, seed=1)
    _feed(log, frames2)
    items, truncated = log.plan([], want_all=True)
    assert len(items) == 2 and not truncated
    real = log._absolute

    def fail_one(key, view, **kwargs):
        return None if key == WIRE2 else real(key, view, **kwargs)

    monkeypatch.setattr(log, "_absolute", fail_one)
    items, truncated = log.plan([], want_all=True)
    assert [i.wire_key for i in items] != [] and WIRE2 not in {i.wire_key for i in items}
    assert truncated                                   # incomplete => never "complete"
    assert log.metrics()["evl_plan_omitted_unencodable"] == 1


def test_client_does_not_advance_the_catch_up_clock_on_a_truncated_page(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    item = _serve_item(_artifact(0, kind="patch", base=1, new=3))

    def page(truncated):
        mesh.conn.stub = _FetchBlobStub([
            types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
            types.SimpleNamespace(root_match=False, relay_root="y", items=[item], truncated=truncated),
        ])
        return mesh._evl_sync_once()

    got, truncated = page(True)                        # relay omitted an unencodable key
    assert got == 1 and truncated
    assert getattr(mesh, "_evl_caught_up_at", None) is None
    ctl.seen.clear()
    got, truncated = page(False)                       # provably complete page
    assert getattr(mesh, "_evl_caught_up_at", None) is not None


def test_consumer_ahead_on_a_key_is_missing_nothing_and_the_page_stays_complete(make_log):
    """Ahead is not behind: the consumer holds a newer version than this
    replica, so it holds everything the relay had (and replicas routinely
    lead each other -- truncating would hot-loop anti-entropy pulls)."""
    from tests.runtime.test_expert_log import WIRE

    log = make_log()
    _codes, frames = _history(3)
    _feed(log, frames)
    _codes2, frames2 = _history(3, key=KEY2, seed=1)
    _feed(log, frames2)
    items, truncated = log.plan([(WIRE, 99, "future"), (WIRE2, -1, "")], want_all=False)
    assert {i.wire_key for i in items} == {WIRE2}
    assert not truncated
    assert log.metrics()["evl_consumer_ahead"] == 1


def test_complete_page_counts_as_caught_up_for_the_capacity_monitor(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    item = _serve_item(_artifact(0, kind="patch", base=1, new=3))
    mesh.conn.stub = _FetchBlobStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="y", items=[item], truncated=False),
    ])
    mesh._evl_sync_once()
    assert mesh._evl_monitor().evaluate()["root_match_age_s"] < 5.0


def test_empty_untruncated_page_counts_as_caught_up(tmp_path, monkeypatch):
    """An ahead-only consumer gets an empty, untruncated page (the relay
    contract marks every unserved differing key truncated): caught up."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    mesh.conn.stub = _FetchBlobStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="y", items=[], truncated=False),
    ])
    mesh._evl_sync_once()
    assert getattr(mesh, "_evl_caught_up_at", None) is not None
    # ...but an empty TRUNCATED page (relay omitted an unencodable key) is not
    mesh._evl_caught_up_at = None
    mesh.conn.stub = _FetchBlobStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="y", items=[], truncated=True),
    ])
    mesh._evl_sync_once()
    assert mesh._evl_caught_up_at is None
