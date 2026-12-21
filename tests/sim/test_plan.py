"""The regions plan's learner links: loss, home uplinks, places (pure: no process is started)."""
from __future__ import annotations

import pytest

from ops.launch.fine3.wan_shim import plan as P


def _plan(tmp_path, spec, workers=16, seed=7):
    w = P.WanPlan(spec, tmp_path, seed=seed)
    w.register(None, 20001, "h0", "relay-0")
    w.register(None, 20002, "h3", "relay-3")
    for i in range(workers):
        w.add_worker_site("w%03d" % i)
    return w


def test_a_spec_without_the_new_items_draws_and_links_as_before(tmp_path):
    old = _plan(tmp_path / "a", "learner_rtt_ms=20-350")
    new = _plan(tmp_path / "b", "learner_rtt_ms=20-350;capped_share=0.25;learner_loss_pct=0")
    assert old.worker_rtt == new.worker_rtt                      # the further draws do not move the first
    assert not old.worker_capped and not old.worker_place
    for link in old.links():
        assert not {"loss_pct", "up_kbps", "down_kbps", "bucket"} & set(link)
    assert all(20.0 <= v <= 350.0 for v in old.worker_rtt.values())


def test_loss_on_every_learner_link_and_on_no_trusted_link(tmp_path):
    w = _plan(tmp_path, "learner_loss_pct=2")
    for link in w.links():
        assert (link.get("loss_pct") == 2.0) == link["proxy"].startswith("w"), link["name"]


def test_a_share_of_the_workers_has_a_home_uplink_shared_by_all_its_links(tmp_path):
    w = _plan(tmp_path, "capped_share=0.25", workers=64)
    capped = {s for s, c in w.worker_capped.items() if c}
    assert 6 <= len(capped) <= 28
    for link in w.links():
        if link["proxy"] in capped:
            assert (link["up_kbps"], link["down_kbps"], link["bucket"], link["loss_pct"]) == (20000.0, 100000.0, link["proxy"], 2.0)
        else:
            assert "up_kbps" not in link and "loss_pct" not in link


def test_places_make_a_learner_near_some_hosts_and_far_from_others(tmp_path):
    w = _plan(tmp_path, "learner_places=1;learner_rtt_ms=10-40", workers=64)
    assert set(w.worker_place.values()) == {"relay_a", "hongkong", "relay_d", "relay_c", *P.LEARNER_PLACES}
    for site, place in w.worker_place.items():
        access = w.worker_rtt[site]
        to = {h: w.rtt_ms(site, h) for h in ("h0", "h1", "h2", "h3")}       # relay_a, hongkong, relay_d, relay_c
        if place == "relay_a":
            assert to == {"h0": access, "h1": 50 + access, "h2": 90 + access, "h3": 230 + access}
        if place == "saopaulo":
            assert to == {"h0": 270 + access, "h1": 310 + access, "h2": 180 + access, "h3": 230 + access}
        assert min(to.values()) < max(to.values())
    d = w.describe()
    assert d["worker_place"] == w.worker_place and set(d["worker_rtt_ms_to_hosts"]) == set(w.worker_rtt)


def test_bad_values_are_refused():
    for spec in ("capped_share=1.5", "learner_loss_pct=-1", "learner_places=2", "capped_up_kbps=0"):
        with pytest.raises(ValueError):
            P.parse_spec(spec)
