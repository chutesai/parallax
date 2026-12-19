"""Regression test: Tier-2 learners must route NativeIssuedRanges.resolve/resolve_complete
through RETRY_UNAVAILABLE -> join_provider._resolve_via_leader instead of failing with
REFUSED_STATE trying to read members/0/part or grants/0/range from signed heads.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT
from mesh.runtime.fleet_native_grant_reads import NativeIssuedRanges
from mesh.wire.status import DynError, DynStatus as D


def _make_fake_native_issued(*, tier_enabled: bool, has_proof_provider: bool):
    ro = {
        "v": 2,
        "run_id": "r-test",
        "max_parts_per_range": 60,
        "max_part_tokens": 131072,
    }
    if tier_enabled:
        ro["learner_tier"] = LT.default_policy(enabled=True, allow_zero_learners=True)
    learner = SimpleNamespace(
        run_object=ro,
        _learner_proof_provider=(lambda: b"proof") if has_proof_provider else None,
        _check=lambda: None,
    )
    fleet = SimpleNamespace(
        learner=learner,
        reads=SimpleNamespace(cut=lambda **kw: (_ for _ in ()).throw(DynError(D.REFUSED_STATE, "absent from head"))),
    )
    nir = object.__new__(NativeIssuedRanges)
    nir.fleet = fleet
    nir._id = lambda req: "0" * 32
    nir.complete_identity = lambda req: "0" * 32
    return nir


def test_tier2_resolve_raises_retry_unavailable_to_trigger_leader_resolution():
    nir = _make_fake_native_issued(tier_enabled=True, has_proof_provider=True)
    with pytest.raises(DynError) as exc_issue:
        nir.resolve({"participant_id": "a" * 64, "incarnation": 1, "request_seq": 1}, deadline=1e12, cancel=None)
    assert exc_issue.value.status == D.RETRY_UNAVAILABLE

    with pytest.raises(DynError) as exc_comp:
        nir.resolve_complete({"range_id": "0" * 32, "part": 0, "tokens": 4096}, deadline=1e12, cancel=None)
    assert exc_comp.value.status == D.RETRY_UNAVAILABLE


def test_tier1_or_tier_off_resolve_still_reads_head_cut():
    nir_off = _make_fake_native_issued(tier_enabled=False, has_proof_provider=False)
    with pytest.raises(DynError) as exc_off:
        nir_off.resolve({"participant_id": "a" * 64, "incarnation": 1, "request_seq": 1}, deadline=1e12, cancel=None)
    assert exc_off.value.status != D.RETRY_UNAVAILABLE
