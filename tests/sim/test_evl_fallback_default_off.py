"""Failing-first tests proving MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK defaults OFF.

The open-admission EVL identity-era fallback relaxes the ``ownership/own/<block>``
control-store presence check in ``BackboneServicer._dyn_ownership_block_term``
(deferring instead to the identity-era per-key fence ``writer_term == 0`` and
``physical_owner == composer_id``). It must remain OFF by default in runtime code
and be selectable only through ``SimCluster(evl_open_admission_identity_fallback=True)``.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.runtime.backbone.server import BackboneServicer
from mesh.sim.cluster import SimCluster


def _make_servicer(*, open_admission_enabled: bool = True) -> BackboneServicer:
    sv = object.__new__(BackboneServicer)
    store = SimpleNamespace(get=lambda _key: (None, 1))
    ro = {
        "run_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"expert_lane": True},
        "geometry": {"layers": 2, "experts": 8, "B": 4},
        "open_admission": {"v": 1, "enabled": open_admission_enabled},
    }
    rt = SimpleNamespace(ro=ro, store=store)
    ctx = SimpleNamespace(relay_runtime=rt)
    sv.dyn_dispatcher = SimpleNamespace(context=ctx)
    return sv


def test_evl_open_admission_fallback_defaults_off(monkeypatch):
    monkeypatch.delenv("MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK", raising=False)
    sv = _make_servicer(open_admission_enabled=True)
    err, term = sv._dyn_ownership_block_term("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "moe0.expert0")
    assert err == "not_key_holder"
    assert term is None


def test_evl_open_admission_fallback_opt_in_only_for_open_admission(monkeypatch):
    monkeypatch.setenv("MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK", "1")
    sv_open = _make_servicer(open_admission_enabled=True)
    err, term = sv_open._dyn_ownership_block_term("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "moe0.expert0")
    assert err == ""
    assert term is None

    # Closed run must still fail closed even if env var is set
    sv_closed = _make_servicer(open_admission_enabled=False)
    err2, term2 = sv_closed._dyn_ownership_block_term("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "moe0.expert0")
    assert err2 == "not_key_holder"
    assert term2 is None


def test_sim_cluster_defaults_evl_fallback_off(tmp_path):
    dummy_bin = tmp_path / "dummy"
    dummy_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cluster = SimCluster(
        work_dir=tmp_path / "w",
        shape_id="fine3_p2_e8_k2_d128_cpu",
        etcd_bin=dummy_bin,
        pxp2p_bin=dummy_bin,
    )
    assert cluster.evl_open_admission_identity_fallback is False
