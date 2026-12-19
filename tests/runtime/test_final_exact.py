"""The end of a run under additive publication: the exported model must not silently lack the remainder.

Sealed ``publication_additive.final_exact = 1`` (mesh/runtime/trunk_syncer/final_export.py):
  * the home's FINAL record says what the published state lacks (the norm and the largest value of the
    remainder) and carries the content id of the remainder's bytes; the home writes a checkpoint at the
    final version;
  * ``final_export.exact_state_from_checkpoint`` gives fp32(Pub) + R from that signed checkpoint after
    checking the checkpoint against the FINAL record (digest, payload ids, the remainder's content id),
    and refuses a remainder that is not the one the FINAL record names, a checkpoint of another state,
    and a FINAL record without the statement;
  * without the parameter the FINAL record is what it was.
The run is the real home loop of tests/runtime/test_additive_publication.py (real relay homes, the real
control store is not involved in this path).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer import pub_additive as A
from mesh.wire.status import DynError


def _run_to_final(tmp_path: Path, monkeypatch, sealed_additive: dict, rounds: int = 6):
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE
    from ops.a1.run_syncer_home import apply_sealed_publication_additive
    from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

    run = "run-final"
    sealed_run = {"trunk_authority": "legacy_home",
                  "legacy_trunk_home": {"v": 1, "run_id": run, "relays": ["127.0.0.1:10001"], "exact_publication": True,
                                        "publication_additive": dict(sealed_additive)}}
    TA.validate(sealed_run)
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    g = torch.Generator().manual_seed(3)
    pub0 = (torch.randn(192, generator=g) * 0.5).to(torch.bfloat16)
    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=True)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True,
                       debt_density_ratio=0.25, publication_residual=True)
    loop = SyncerLoopConfig(H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
                            density_policy=False, deadline_participation=False, live_seed_roster=False,
                            absolute_every=64, exact_publication=True)
    now = [100.0]
    transport = _HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100)
    st = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    home = TrunkSyncer(transport=transport, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                       bounds=Bounds("xd", min_quorum_owners=1), run_epoch=0, loop_cfg=loop, cfg=cfg,
                       views={fid: views}, clock=lambda: now[0])
    apply_sealed_publication_additive(home, sealed_run)
    home.start(now=now[0])
    for v in range(rounds):
        dig = home.state(fid).digest
        for nid in (1, 2):
            env, pkts = _make_offer(fragment_id=fid, version=v, node_id=nid, incarnation=1, base_digest=dig,
                                    views=views, term=home.term, seed=500 + 10 * v + nid)
            assert homes["r0"].submit_envelope(run, env, pkts)["accepted"] is True
        home.tick(now=now[0])
        now[0] += 60.0
        recs = home.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    pub_end = home.state(fid).pub.clone()
    res_end = None if home.state(fid).publication_residual is None else home.state(fid).publication_residual.clone()
    home.finalize(now=now[0])
    rows, _head = homes["r0"].records_since(run, fid, rounds, include_blobs=True)
    final = [r for r in rows if r["record"].get("final")]
    assert len(final) == 1
    return home, transport, fid, views, final[0]["record"], pub_end, res_end


SEALED = {"v": 1, "per_block": 8, "value_bits": 1}


def test_the_sealed_parameter_is_validated():
    def run(add):
        return {"trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": "r", "relays": ["127.0.0.1:10001"], "publication_additive": add}}
    TA.validate(run(dict(SEALED, final_exact=1)))
    rule = A.validate_sealed(dict(SEALED, final_exact=1))
    assert rule.final_exact == 1 and rule.mode == "add:8:1" and rule.to_sealed() == dict(SEALED, final_exact=1)
    assert A.validate_sealed(SEALED).final_exact == 0 and A.validate_sealed(SEALED).to_sealed() == SEALED
    for bad in (0, 2, True, 1.0, "1"):
        with pytest.raises(DynError):
            TA.validate(run(dict(SEALED, final_exact=bad)))


def test_the_final_record_names_the_remainder_and_the_exact_state_comes_from_the_signed_checkpoint(tmp_path, monkeypatch):
    from mesh.runtime.trunk_syncer import final_export as FE
    home, transport, fid, views, final, pub_end, res_end = _run_to_final(tmp_path, monkeypatch, dict(SEALED, final_exact=1))
    stats = final["stats"]
    said = FE.remainder_of_final_stats(stats)
    assert said is not None
    assert said["norm"] == pytest.approx(float(res_end.double().norm()), rel=1e-12) and said["norm"] > 0.0
    assert said["max_abs"] == float(res_end.abs().max())
    found = transport.get_checkpoint(fid, int(final["version"]))
    assert found is not None, "the home must write a checkpoint at the final version"
    ckpt, payloads = found
    exact = FE.exact_state_from_checkpoint(final, ckpt, payloads, views=views)
    assert exact.dtype == torch.float32
    assert torch.equal(exact.reshape(-1), pub_end.float().reshape(-1) + res_end.reshape(-1))
    assert not torch.equal(exact.reshape(-1), pub_end.float().reshape(-1))        # the published state alone lacks it
    # a remainder that is not the one the FINAL record names is refused
    from mesh.runtime.trunk_client import decode_state_blob, encode_state_blob
    _f, us = decode_state_blob(payloads["u"] if "u" in payloads else payloads[ckpt.u_cid])
    us = dict(us)
    us["__publication_residual"] = us["__publication_residual"] * 0.5
    forged = encode_state_blob(fid, us)
    with pytest.raises(FE.FinalExportError):
        FE.exact_state_from_checkpoint(final, ckpt, dict(payloads, u=forged), views=views)
    with pytest.raises(FE.FinalExportError):
        FE.exact_state(pub_end, res_end * 0.5, stats)
    # a FINAL record of another state is refused
    other = dict(final, digest="0" * 32)
    with pytest.raises(FE.FinalExportError):
        FE.exact_state_from_checkpoint(other, ckpt, payloads, views=views)
    assert torch.equal(FE.exact_state(pub_end, res_end, stats).reshape(-1), exact.reshape(-1))


def test_without_the_parameter_the_final_record_is_what_it_was(tmp_path, monkeypatch):
    from mesh.runtime.trunk_syncer import final_export as FE
    _home, _transport, _fid, _views, final, pub_end, res_end = _run_to_final(tmp_path, monkeypatch, dict(SEALED))
    assert not any(k.startswith("final.r") for k in final["stats"])
    assert FE.remainder_of_final_stats(final["stats"]) is None
    with pytest.raises(FE.FinalExportError):
        FE.exact_state(pub_end, res_end, final["stats"])          # nothing in the record to check the remainder against


def test_a_fragment_that_never_published_states_a_zero_remainder_and_exports_its_published_state(tmp_path, monkeypatch):
    from mesh.runtime.trunk_syncer import final_export as FE
    _home, transport, fid, views, final, pub_end, res_end = _run_to_final(tmp_path, monkeypatch, dict(SEALED, final_exact=1), rounds=0)
    said = FE.remainder_of_final_stats(final["stats"])
    assert said is not None and said["norm"] == 0.0 and said["max_abs"] == 0.0 and said["numel"] == int(pub_end.numel())
    ckpt, payloads = transport.get_checkpoint(fid, int(final["version"]))
    exact = FE.exact_state_from_checkpoint(final, ckpt, payloads, views=views)
    assert torch.equal(exact.reshape(-1), pub_end.float().reshape(-1))
