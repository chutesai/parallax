"""The trunk transport takes its relay list and each relay's address from a provider (trunk seats).

Before this change a transport dialled the list it was constructed with for life: a learner
started with three addresses could never send an offer to a relay admitted later, and a trunk
home could never reach its seat at a new address. The provider is set only by a run that seals
``legacy_trunk_home.relay_ids``; without it the transport is exactly as before (last test).
"""
from __future__ import annotations

import pytest

from mesh.runtime.backbone import tls as btls
from mesh.runtime.backbone import trunk_transport as tt


class _Channel:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def _m(self, *a, **k):
        return lambda *a2, **k2: self.endpoint

    unary_unary = unary_stream = stream_unary = stream_stream = _m

    def close(self):
        pass


@pytest.fixture
def dialled(monkeypatch):
    seen: list[str] = []

    def fake(endpoint, options=None, **kw):
        seen.append(str(endpoint))
        return _Channel(str(endpoint))

    monkeypatch.setattr(btls, "make_grpc_channel", fake)
    return seen


def test_a_learner_transport_follows_the_relay_set_to_a_relay_admitted_later(dialled):
    t = tt.RelayLearnerTransport(["127.0.1.1:9500", "127.0.1.2:9500"], run_id="r", node_id=0, start=False,
                                 prefer_local=False)
    current = {"list": ["127.0.1.1:9500", "127.0.1.2:9500"]}
    t.use_seats(source=lambda: current["list"])
    assert t._stubs.endpoints == ["127.0.1.1:9500", "127.0.1.2:9500"]
    # relay 2 is lost; a relay at an address the learner was never started with is admitted
    current["list"] = ["127.0.1.1:9500", "127.0.9.21:40001"]
    assert t._stubs.endpoints == ["127.0.1.1:9500", "127.0.9.21:40001"]
    for i in range(2):
        t._stubs.stub_at(i)
    assert "127.0.9.21:40001" in dialled and "127.0.1.2:9500" not in dialled
    # a provider that fails or returns nothing keeps the last list (it never empties the transport)
    current["list"] = []
    assert t._stubs.endpoints == ["127.0.1.1:9500", "127.0.9.21:40001"]
    t.use_seats(source=lambda: (_ for _ in ()).throw(RuntimeError("no head")))
    assert t._stubs.endpoints == ["127.0.1.1:9500", "127.0.9.21:40001"]
    t.close()


def test_a_home_transport_dials_the_current_address_of_its_seat(dialled):
    t = tt.RelaySyncerTransport(["127.0.1.2:9500"], run_id="r", holder_id=101, auto_renew=False)
    where = {"addr": "127.0.1.2:9500"}

    def resolve(_name):
        if where["addr"] is None:
            raise RuntimeError("the seat's holder has no address")
        return where["addr"]

    t.use_seats(resolve=resolve)
    t._stubs.stub()
    assert dialled == ["127.0.1.2:9500"]
    where["addr"] = "127.0.9.21:40001"                 # the seat was signed over to a relay elsewhere
    t._stubs.stub()
    assert dialled[-1] == "127.0.9.21:40001"
    assert t._stubs.endpoints == ["127.0.1.2:9500"]    # the NAME did not change
    where["addr"] = None                               # no holder with an address right now: the last one is kept
    t._stubs.stub()
    assert dialled[-1] == "127.0.9.21:40001" and len(dialled) == 2
    t.close()


def test_a_seat_that_never_had_an_address_is_an_error_not_a_guess(dialled):
    t = tt.RelaySyncerTransport(["127.0.1.2:9500"], run_id="r", holder_id=101, auto_renew=False)
    t.use_seats(resolve=lambda _n: (_ for _ in ()).throw(RuntimeError("unresolved")))
    with pytest.raises(tt.TrunkTransportError):
        t._stubs.stub()
    assert dialled == []                               # in particular the sealed string was not dialled
    t.close()


def test_without_a_provider_the_construction_list_is_dialled_as_before(dialled):
    t = tt.RelayLearnerTransport(["127.0.1.1:9500", "127.0.1.2:9500"], run_id="r", node_id=0, start=False,
                                 prefer_local=False)
    assert getattr(t._stubs, "_source", None) is None and getattr(t._stubs, "_resolve", None) is None
    assert t._stubs.endpoints == ["127.0.1.1:9500", "127.0.1.2:9500"]
    t._stubs.stub_at(1)
    assert dialled == ["127.0.1.2:9500"]
    t.close()
