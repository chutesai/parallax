"""What a relay that burns lease terms costs (the term rows of ``legacy_trunk_home.relay_ids``).

The rows are written with the store credentials every relay holds, so a compromised relay can
raise a fragment's term as often as it likes. This file MEASURES that against the real row rule
(mesh/runtime/trunk_seats.py), the real relay-side trunk home on a file store and the real control
store, with the burner as its own process, and pins what the burn can and cannot do:

- nothing bounds or slows the burner (it is never refused): printed as terms per second;
- a home that keeps renewing its lease keeps its term: a burn costs it nothing while it runs;
- the home's next lease that is not a renewal (its restart, its relay's restart) comes back with
  ONE term change, to one above everything burned, however many terms were burned: one abandoned
  set of open rounds (the host mobility lane measured about 95 s for that in its runs trunk7 to
  trunk12); the burner can repeat this only as often as the home takes a fresh lease;
- no term the burner writes is ever handed to a home twice, and with ``signed_terms`` sealed the
  burned rows do not stop the next home from getting its grant (the two homes file tests that).
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from mesh.runtime import trunk_seats as TS
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BackboneStore
from mesh.wire import ids
from tests.runtime.test_term_authority_signed_grants import HERE, World, _env

RUN_ID = "b7" * 16
SEATS = ["10.0.0.1:9500", "10.0.0.2:9500"]
RELAY_ID = ids.peer_id(bytes([2]) * 32).hex()


class _Seats:
    """What the relay's trunk home needs of the seat directory: who holds its seat, and the store."""

    epoch = 0     # no signed seat record was ever published: the seats are as the run seals them (third
    #               review, S8: only then, or on its own store's lease, does a relay spare itself the
    #               takeover sync; the unsigned term row can no longer spare it)

    def __init__(self, store):
        self._store, self.run_object, self.run_id = store, {"run_id": RUN_ID}, RUN_ID

    def holder(self, seat):
        return RELAY_ID if seat == SEATS[1] else None

    def adopt(self, verified):
        return False


def _relay(directory, store, monkeypatch) -> th.TrunkHome:
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", "0=10.0.0.1:9500,1=10.0.0.2:9500,2=10.0.0.1:9500,3=10.0.0.2:9500")
    monkeypatch.setenv("MESH_TRUNK_FRAGMENTS", "4")
    monkeypatch.setenv("MESH_TRUNK_DYNAMIC_HOMES", "1")
    directory.mkdir(exist_ok=True)
    home = th.TrunkHome(store=BackboneStore(str(directory / "store.db")), relays=SEATS, self_relay=SEATS[1],
                        peer_stub=lambda ep: None, verify_csrc=False)
    home.seat_takeover_wait_s = 0.3
    home.attach_seats(_Seats(store), RELAY_ID)
    return home


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def test_burned_terms_cost_one_term_change_at_the_next_fresh_lease_and_nothing_bounds_the_burner(world, tmp_path, monkeypatch, capsys):
    relay = _relay(tmp_path / "relay", world.store, monkeypatch)
    first = relay.lease(RUN_ID, [1, 3], 101)
    assert first["granted"] and first["term"] == 1

    out = subprocess.run([sys.executable, str(HERE / "_term_burner.py"), world.endpoints, RUN_ID, "1,3", "5"],
                         env=_env(), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    burn = json.loads(out.stdout.strip().splitlines()[-1])
    assert burn["burned"] > 0 and burn["refused"] == 0            # nothing bounds the burner (measured, not wanted)
    rows = TS.read_terms(world.store, RUN_ID, [1, 3])
    assert all(r["term"] == burn["last_term"] and r["holder_id"] == 666 for r in rows.values())

    # the running home renews: same term, the burn is not even seen
    renewed = relay.lease(RUN_ID, [1, 3], 101, token=first["token"])
    assert renewed["granted"] and renewed["reason"] == "renewed" and renewed["term"] == 1

    # the home restarts (no token): one term change, to one above everything burned
    again = relay.lease(RUN_ID, [1, 3], 101)
    assert again["granted"] and again["term"] == burn["last_term"] + 1
    rows = TS.read_terms(world.store, RUN_ID, [1, 3])
    assert all(r["term"] == again["term"] and r["holder_id"] == 101 and r["relay_id"] == RELAY_ID for r in rows.values())
    steady = relay.lease(RUN_ID, [1, 3], 101)                      # and again without a burn in between: no change
    assert steady["term"] == again["term"]

    # the honest relay restarts on its own disk after a second burn: what does its first lease answer?
    out2 = subprocess.run([sys.executable, str(HERE / "_term_burner.py"), world.endpoints, RUN_ID, "1,3", "1"],
                          env=_env(), capture_output=True, text=True, timeout=120)
    burn2 = json.loads(out2.stdout.strip().splitlines()[-1])
    relay.store.close()
    restarted = _relay(tmp_path / "relay", world.store, monkeypatch)
    after = restarted.lease(RUN_ID, [1, 3], 101)
    with capsys.disabled():
        print("\nMEASURED " + json.dumps({
            "burn_5s": burn, "burn_1s": burn2, "home_term_before": 1, "home_term_after_restart": again["term"],
            "term_changes_seen_by_the_home": 1,
            "restarted_honest_relay_first_lease": {k: after[k] for k in ("granted", "reason", "term")},
        }, sort_keys=True))
    # whatever it answers, it never hands out a term at or below one already in the rows
    assert (not after["granted"]) or after["term"] > burn2["last_term"]
