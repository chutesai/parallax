"""The regions plan of the latency shim (pure: no process is started)."""
from __future__ import annotations

import json

import pytest

from ops.launch.fine3.wan_shim import plan as P


def _plan(tmp_path, spec="default"):
    return P.WanPlan(spec, tmp_path, seed=7)


def test_default_matrix_is_the_stated_assumption(tmp_path):
    w = _plan(tmp_path)
    assert w.spec["hosts"] == ["relay_a", "hongkong", "relay_d", "relay_c"]
    assert w.voter_sites == ["h0", "h1", "h2"]
    want = {("h0", "h2"): 90, ("h0", "h1"): 50, ("h0", "h3"): 230, ("h2", "h3"): 160, ("h2", "h1"): 140, ("h3", "h1"): 190}
    for (a, b), ms in want.items():
        assert w.rtt_ms(a, b) == ms == w.rtt_ms(b, a)
    assert w.rtt_ms("h1", "h1") == 0.0


def test_processes_land_on_four_hosts(tmp_path):
    assert [P.host_index_of(f"relay-{i}", "relay") for i in range(12)] == [0, 1, 2, 3] * 3
    assert P.host_index_of("home-5", "trunk_home") == 1 and P.host_index_of("owner-1", "expert_owner") == 1
    assert P.host_index_of("validator-2", "validator_signer") == 2 and P.host_index_of("admission-gateway", "admission_gateway") == 0
    assert P.host_index_of("canon-origin", "corpus") == 0 and P.host_index_of("canon-replica-0", "corpus_replica") == 1
    assert P.host_index_of("worker-003", "learner_worker") is None
    w = _plan(tmp_path)
    assert w.site_of("worker-003", "learner_worker") == "w003" and w.site_of("learner-pxp2p", "sidecar") == "edge"


def test_every_cross_site_pair_has_one_listener_and_same_site_has_none(tmp_path):
    w = _plan(tmp_path)
    w.register(None, 20001, "h0", "relay-0")
    w.register(None, 20002, "h3", "relay-3")
    w.register(None, 20003, "h1", "store-peer-1", same_port=True, only_from=["h0", "h1", "h2"])
    links = w.links()
    by = {(l["proxy"], l["upstream"][1]): l for l in links}
    assert ("h0", 20001) not in by and ("h3", 20002) not in by
    assert by[("h3", 20001)]["rtt_ms"] == 230 and by[("h3", 20001)]["fwd_ms"] == 115 and by[("h3", 20001)]["rev_ms"] == 115
    assert by[("h1", 20002)]["rtt_ms"] == 190 and by[("edge", 20001)]["rtt_ms"] == 90
    assert ("h3", 20003) not in by and ("edge", 20003) not in by            # voter peer links: between voter sites only
    assert by[("h0", 20003)]["listen"] == [w.site_ip("h0"), 20003]           # reached by name: same port, the site's address
    assert len({tuple(l["listen"]) for l in links}) == len(links)
    w._write()
    m = (tmp_path / "wan" / "map_h3.txt").read_text().split()
    assert m[:2] == ["127.0.0.1", "20001"] and m[2] == w.site_ip("h3") and "20003" not in m


def test_voters_in_one_region_and_five_voters(tmp_path):
    one = _plan(tmp_path / "a", "voters=relay_a,relay_a,relay_a")
    assert one.voter_sites == ["h0", "h0", "h0"]
    vp = one.voter_plan([1, 2, 3], [4, 5, 6], [7, 8, 9])
    assert all("127.0.0.1 v" in line for v in vp["voters"] for line in open(v["hosts_file"]).read().splitlines()[1:])
    five = _plan(tmp_path / "b", "voters=relay_a,relay_a,hongkong,hongkong,relay_d")
    assert five.voter_sites == ["h0", "h0", "h1", "h1", "h2"]
    vp = five.voter_plan(range(1, 6), range(11, 16), range(21, 26))
    hosts0 = dict(reversed(l.split()) for l in open(vp["voters"][0]["hosts_file"]).read().splitlines())
    assert hosts0["v1.wan"] == "127.0.0.1" and hosts0["v2.wan"] == five.site_ip("h0") == hosts0["v4.wan"]
    with pytest.raises(ValueError):
        _plan(tmp_path / "c", "voters=relay_a,relay_d")


def test_block_puts_the_control_relays_on_one_host(tmp_path):
    assert [P.host_index_of(f"relay-{i}", "relay", 4, "block", 12) for i in range(12)] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert [P.host_index_of(f"relay-{i}", "relay", 4, "block", 6) for i in range(6)] == [0, 0, 1, 2, 2, 3]
    assert P.host_index_of("owner-1", "expert_owner", 4, "block", 12) == 0 and P.host_index_of("home-11", "trunk_home", 4, "block", 12) == 3
    w = P.WanPlan("voters=relay_a,relay_a,relay_a;relay_hosts=block;leader=0", tmp_path, n_relays=12)
    assert w.site_of("relay-2", "relay") == "h0" and w.site_of("relay-3", "relay") == "h1" and w.spec["leader"] == 0
    with pytest.raises(ValueError):
        P.parse_spec("leader=4")


def test_control0_puts_three_control_relays_on_host_0_and_spreads_the_rest_evenly():
    for n in (12, 20):
        hosts = [P.host_index_of(f"relay-{i}", "relay", 4, "control0", n) for i in range(n)]
        assert hosts[:3] == [0, 0, 0] and [hosts.count(h) for h in range(4)] == [n // 4] * 4
        assert [hosts[:12].count(h) for h in range(4)] == [3, 3, 3, 3]          # the relays that have a trunk home


def test_scale_zero_keeps_the_proxies_and_removes_the_delay(tmp_path):
    w = _plan(tmp_path, "scale=0")
    w.register(None, 20001, "h0", "relay-0")
    assert all(l["fwd_ms"] == 0 and l["rev_ms"] == 0 and l["jitter_ms"] == 0 for l in w.links()) and w.links()


def test_role_pins_give_voters_and_relays_a_physical_core_and_the_rest_a_pool(tmp_path):
    # host 0: 8 physical cores (cpus 0-7 with second threads 100-107); hosts 1-3: 4 physical cores each
    hc = [list(range(0, 8)) + list(range(100, 108))] + [list(range(10 * h, 10 * h + 4)) + list(range(100 + 10 * h, 104 + 10 * h)) for h in (1, 2, 3)]
    w = P.WanPlan("voters=relay_a,relay_a,relay_a;relay_hosts=control0;home_load=10;owner_load=5", tmp_path, host_cores=hc, role_pins=True, n_relays=12)
    assert w.cpus_for("voter-0", "etcd_voter") == [0, 100] and w.cpus_for("voter-2", "etcd_voter") == [2, 102]
    assert w.cpus_for("relay-0", "relay") == [3, 103] and w.cpus_for("relay-2", "relay") == [5, 105]
    pool0 = w.cpus_for("home-0", "trunk_home")
    assert pool0 == [6, 7, 106, 107] == w.cpus_for("validator-0", "validator_signer") == w.cpus_for("hostload-home-0", "host_load_home")
    assert w.cpus_for("relay-3", "relay") == [10, 110] and w.cpus_for("home-3", "trunk_home") == [13, 113]
    assert w.cpus_for("worker-000", "learner_worker") is None
    free = P.WanPlan("default", tmp_path / "x", host_cores=hc, n_relays=12)
    assert free.cpus_for("relay-6", "relay") == hc[2] and free.cpus_for("hostload-owner-3", "host_load_owner") == hc[3]
    assert json.loads((tmp_path / "wan" / "plan.json").read_text())["hosts"]["h3"] == "relay_c"
