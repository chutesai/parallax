"""A relay's memory per pulled blob (an internal work item, item C): the memo of finished pulls kept one entry for every
published blob and every absolute a relay ever pulled from a peer, for the life of the process. The memo
answers only "did a pull of this key finish within the last second or while I waited": old entries change no
answer. They are now dropped once the memo passes 4,096 entries and they are older than 15 minutes.

A real relay servicer object (the fixture of the offer hold test); the clock is the relay's own.
"""
from __future__ import annotations

from tests.runtime.test_relay_offer_hold import RUN, _relay


def test_the_pull_memo_stops_growing_and_still_answers(tmp_path, monkeypatch):
    servicer, home, clock, _vol = _relay(tmp_path, monkeypatch)
    try:
        # five days of a relay that mirrors 16 fragments at a version every 20 s: 21,600 blobs a fragment-day
        sizes = []
        for n in range(40_000):
            key = ("blob", RUN, f"b2:{n:064x}")
            assert home._single_flight(key, 0.0) is True
            home._single_flight_done(key)
            clock[0] += 1.0
            if n % 5000 == 4999:
                sizes.append(len(home._pull_last))
        # a level with a sawtooth (swept at 4,096 entries down to the last 15 minutes), not a slope:
        # without the sweep the memo holds 40,000 entries here
        assert max(sizes) <= 4097 and len(home._pull_last) <= 4097, sizes

        # the answers are the ones the memo gave before: a pull that just finished is not repeated inside
        # its interval, is repeated after it, and a second caller of a running pull is told it finished
        key = ("records", RUN, 3)
        assert home._single_flight(key, 1.0) is True
        home._single_flight_done(key)
        assert home._single_flight(key, 1.0) is False
        clock[0] += 1.5
        assert home._single_flight(key, 1.0) is True
        # a pull that is still running is never swept, however old its last entry is
        clock[0] += 10_000.0
        for n in range(5000):
            k = ("blob", RUN, f"b2:late{n}")
            assert home._single_flight(k, 0.0) is True
            home._single_flight_done(k)
        assert key in home._pull_inflight
        home._single_flight_done(key)
        assert home._single_flight(key, 1.0) is False
    finally:
        servicer.shutdown()
