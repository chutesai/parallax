"""Sealed ``install_on_turn``: a relay serves the absolute of exactly the
version a learner asks for.

A learner that installs a fragment once per rotation needs ``Pub(v)`` for the
version ``v`` of its turn. The relay holds absolutes only at the home's
checkpoint versions; before, it answered with the newest one at or below
``v`` and the learner fetched the blobs after it as well. With ``compose``
the relay applies those blobs itself, with the install contract the homes and
learners run, stores the result as the absolute of ``v`` and serves it: one
absolute per install, no suffix. Checked here against a real relay store and a
real home loop: the composed bytes are bit for bit the home's own state at
that version, and nothing is composed when a blob in between is gone.
"""
from __future__ import annotations

from pathlib import Path

import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_client import STATE_MAGIC, decode_state_blob
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE
from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

RUN = "run-composed-absolute"


def _flat(blob: bytes) -> torch.Tensor:
    if blob[:4] != STATE_MAGIC:                       # raw bf16 bytes of the flat vector
        return torch.frombuffer(bytearray(blob), dtype=torch.bfloat16)
    _fid, tensors = decode_state_blob(blob)
    assert len(tensors) == 1
    return next(iter(tensors.values())).reshape(-1)


def _run_home(tmp_path: Path, monkeypatch, rounds: int, absolute_every: int = 2):
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid = 0                                            # homed at r0
    views = _views_for(fid)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=True)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=absolute_every,
    )
    now = [100.0]
    st = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _HomeSyncerTransport(homes["r0"], run_id=RUN, holder_id=100)
    syncer = TrunkSyncer(
        transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("composed", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg, cfg=cfg,
        views={fid: views}, clock=lambda: now[0],
    )
    syncer.start(now=now[0])
    pubs, digests = {0: pub0.clone()}, {0: syncer.state(fid).digest}
    for v in range(rounds):
        dig = syncer.state(fid).digest
        for nid in (1, 2):
            env, pkts = _make_offer(fragment_id=fid, version=v, node_id=nid, incarnation=1, base_digest=dig,
                                    views=views, term=syncer.term, seed=1000 + 10 * v + nid)
            assert homes["r0"].submit_envelope(RUN, env, pkts)["accepted"] is True
        syncer.tick(now=now[0])
        now[0] += 60.0
        recs = syncer.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == v + 1
        pubs[v + 1] = syncer.state(fid).pub.clone().reshape(-1)
        digests[v + 1] = syncer.state(fid).digest
    return homes["r0"], fid, pubs, digests


def test_relay_composes_the_absolute_of_the_requested_version_bit_for_bit(tmp_path: Path, monkeypatch):
    home, fid, pubs, digests = _run_home(tmp_path, monkeypatch, rounds=5)     # absolutes at 2 and 4, head 5
    plain = home.absolute(RUN, fid, 5)
    assert plain is not None and int(plain["version"]) == 4                    # before: the older one, plus a suffix
    assert home.metrics.get("absolutes_composed", 0) == 0

    got = home.absolute(RUN, fid, 5, compose=True)
    assert got is not None and int(got["version"]) == 5 and str(got["digest"]) == digests[5]
    assert torch.equal(_flat(got["blob"]), pubs[5]), "the composed absolute is not the home's state at that version"
    assert home.metrics["absolutes_composed"] == 1 and home.metrics["absolute_compose_blobs"] == 1
    # stored like any absolute: a second request is a plain read, also without compose
    again = home.absolute(RUN, fid, 5)
    assert int(again["version"]) == 5 and home.metrics["absolutes_composed"] == 1
    # every published version changed the state in this run (so equality above is not trivial)
    assert not torch.equal(pubs[5], pubs[4])


def test_nothing_is_composed_when_a_blob_in_between_is_gone_or_the_gap_is_too_large(tmp_path: Path, monkeypatch):
    home, fid, pubs, digests = _run_home(tmp_path, monkeypatch, rounds=7, absolute_every=4)   # absolute at 4, head 7
    assert int(home.absolute(RUN, fid, 7)["version"]) == 4
    # two versions past the absolute, but the relay may bring an absolute forward by one version only
    home.keep_blobs = 1
    held = home.absolute(RUN, fid, 6, compose=True)
    assert int(held["version"]) == 4 and home.metrics["absolute_compose_gap_too_large"] == 1
    assert home.metrics.get("absolutes_composed", 0) == 0
    # the blob of version 5 is released: nothing is invented, the older absolute is served as before
    home.keep_blobs = 8
    home.store.trunk_version_evict_blobs(RUN, fid, 2)                          # keeps the blobs of versions 6 and 7
    missing = home.absolute(RUN, fid, 6, compose=True)
    assert int(missing["version"]) == 4 and torch.equal(_flat(missing["blob"]), pubs[4])
    assert home.metrics.get("absolute_compose_blob_missing", 0) + home.metrics.get("absolute_compose_records_missing", 0) >= 1
    assert home.metrics.get("absolutes_composed", 0) == 0


def test_two_versions_are_composed_in_order(tmp_path: Path, monkeypatch):
    home, fid, pubs, digests = _run_home(tmp_path, monkeypatch, rounds=7, absolute_every=4)
    got = home.absolute(RUN, fid, 6, compose=True)
    assert int(got["version"]) == 6 and str(got["digest"]) == digests[6]
    assert torch.equal(_flat(got["blob"]), pubs[6]) and home.metrics["absolute_compose_blobs"] == 2
    # the next request starts from the composed one
    nxt = home.absolute(RUN, fid, 7, compose=True)
    assert int(nxt["version"]) == 7 and torch.equal(_flat(nxt["blob"]), pubs[7])
    assert home.metrics["absolute_compose_blobs"] == 3


def test_a_relay_composes_only_when_the_run_seals_install_on_turn(tmp_path: Path, monkeypatch):
    import socket
    from types import SimpleNamespace

    from mesh.runtime.backbone.server import BackboneConfig, serve

    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    try:
        def attach(lth):
            ro = {"run_id": RUN, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True, **lth}}
            svc.dyn_dispatcher = SimpleNamespace(
                context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
                close_store_when_idle=lambda store: store.close(),
            )

        assert svc._trunk_install_on_turn_sealed(RUN) is False                 # no run object attached
        attach({})
        assert svc._trunk_install_on_turn_sealed(RUN) is False                 # default: unchanged
        attach({"coverage_spread": True, "install_on_turn": False})
        assert svc._trunk_install_on_turn_sealed(RUN) is False
        attach({"coverage_spread": True, "install_on_turn": True})
        assert svc._trunk_install_on_turn_sealed(RUN) is True
        assert svc._trunk_install_on_turn_sealed("another-run") is False
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)
