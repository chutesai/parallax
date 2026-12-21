"""Adversarial review tests for an internal lane router round-cap exemption and empty-offer rule.

Covers three router-replacement exploits found during adversarial review of commit 639174e1ea:
1. Invalid replacement flood: 1 valid router capture followed by invalid replacements
   (bad packet / oversized element) must charge the per-round counter so the flood
   hits guard_round_cap at max_submissions_per_round (not max_submissions_per_hour).
2. Valid replacement flood: repeated valid router recaptures within one open round must
   remain bounded well below max_submissions_per_hour while allowing honest learners
   (up to max(16, max_submissions_per_round * 8) recaptures per round).
3. Post-cap bypass: an identity that already exhausted max_submissions_per_round cannot
   bypass guard_round_cap by submitting a router replacement.
4. Empty-offer credit tightening: accepted_row_is_empty treats a class with g_norm == 0
   as empty even if n_used > 0.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.recorded_ledger import accepted_row_is_empty
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.runtime.trunk_syncer import router_avg, wire
from ops.a1 import genesis_manifest as gm


@pytest.fixture()
def router_ctx(tmp_path: Path):
    gen_dir = tmp_path / "gen"
    write_synthetic_genesis(gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="aa" * 16, n_fragments=4, seed=1337)
    layouts, digests, _ = load_layouts_from_genesis(gen_dir)
    man = gm.load_manifest(gen_dir)
    rfid = next(int(f) for f, lay in sorted(layouts.items()) if lay.is_router_fragment)
    rlay = layouts[rfid]
    views = gm.class_views_of(man, rfid)
    return rfid, rlay, views, digests[rfid]


def _router_offer(
    rlay,
    view,
    *,
    base_digest: str,
    node_id: int = 7001,
    incarnation: int = 1,
    version: int = 0,
    gen: int = 1,
    bad_elem: bool = False,
    corrupt_bytes: bytes | None = None,
    offer_id: str | None = None,
):
    val = torch.full((int(view.numel),), 1e7 if bad_elem else 0.01 * gen, dtype=router_avg.wire_dtype_of(rlay))
    oid = offer_id or f"off-r-{node_id}-g{gen}"
    env_args = dict(
        offer_id=oid,
        fragment_id=int(rlay.fragment_id),
        node_id=node_id,
        incarnation=incarnation,
        run_epoch=0,
        term=1,
        version=version,
        base_digest=base_digest,
        c_tokens=4096,
        c_steps=24,
        fragment_generation=gen,
    )
    pkt = corrupt_bytes if corrupt_bytes is not None else router_avg.encode(val, **env_args, keys=list(rlay.key_order))
    lp = wire.LanePacket(
        cls=router_avg.FAMILY,
        fresh_cid=wire.cid_of(pkt),
        fresh_bytes=len(pkt),
        debt_cid="",
        debt_bytes=0,
        g_norm=float(val.float().norm().item()),
        e_norm=0.0,
    )
    env = wire.Envelope(**env_args, lanes=(lp,), step_s=0.1, density=1.0)
    return env, {router_avg.FAMILY: (pkt, b"")}


def _policy(*, max_per_round: int = 2, max_per_hour: int = 600) -> UpdateGuardsPolicy:
    return UpdateGuardsPolicy(
        enabled=True,
        enforce_grant_scope=False,
        max_submissions_per_round=max_per_round,
        max_submissions_per_hour=max_per_hour,
        max_elem_abs=10.0,
    )


def test_invalid_router_replacement_flood_hits_round_cap(router_ctx) -> None:
    """Exploit 1: 1 admitted router offer + invalid replacements must hit guard_round_cap."""
    _rfid, rlay, views, bdig = router_ctx
    view = views[router_avg.FAMILY]
    guard = TrunkUpdateGuard(_policy(max_per_round=2, max_per_hour=600))
    base_pub = torch.zeros(int(view.numel), dtype=torch.float32)

    # First valid router offer uses slot 1 of 2
    env1, lanes1 = _router_offer(rlay, view, base_digest=bdig, gen=1)
    v1 = guard.check_intake(
        env=env1, lanes=lanes1, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=False, now_s=100.0,
    )
    assert v1.ok, v1

    # First invalid replacement (corrupt packet) must be rejected AND charge the round counter (now 2/2)
    env2, lanes2 = _router_offer(rlay, view, base_digest=bdig, gen=2, corrupt_bytes=b"bad-router-bytes")
    v2 = guard.check_intake(
        env=env2, lanes=lanes2, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=True, now_s=101.0,
    )
    assert not v2.ok and v2.reason.startswith("guard_router_invalid"), v2

    # Second invalid replacement (oversized elem) must hit guard_round_cap immediately
    env3, lanes3 = _router_offer(rlay, view, base_digest=bdig, gen=3, bad_elem=True)
    v3 = guard.check_intake(
        env=env3, lanes=lanes3, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=True, now_s=102.0,
    )
    assert not v3.ok and v3.reason.startswith("guard_round_cap"), v3


def test_valid_router_replacement_flood_is_bounded_per_round(router_ctx) -> None:
    """Exploit 2: valid router replacements allow honest recaptures (e.g. 12) but block floods."""
    _rfid, rlay, views, bdig = router_ctx
    view = views[router_avg.FAMILY]
    guard = TrunkUpdateGuard(_policy(max_per_round=2, max_per_hour=600))
    base_pub = torch.zeros(int(view.numel), dtype=torch.float32)

    env1, lanes1 = _router_offer(rlay, view, base_digest=bdig, gen=1)
    assert guard.check_intake(
        env=env1, lanes=lanes1, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=False, now_s=100.0,
    ).ok

    # Honest learner recaptures several times inside one open round
    for g in range(2, 14):
        env, lanes = _router_offer(rlay, view, base_digest=bdig, gen=g)
        v = guard.check_intake(
            env=env, lanes=lanes, views=views, head_version=0,
            base_pub=base_pub, replaces_admitted_router=True, now_s=100.0 + g,
        )
        assert v.ok, f"honest recapture gen={g} refused: {v}"

    # Hostile learner flooding 100 valid recaptures in the same round MUST hit guard_round_cap
    refused_at = None
    for g in range(14, 120):
        env, lanes = _router_offer(rlay, view, base_digest=bdig, gen=g)
        v = guard.check_intake(
            env=env, lanes=lanes, views=views, head_version=0,
            base_pub=base_pub, replaces_admitted_router=True, now_s=100.0 + g,
        )
        if not v.ok:
            assert v.reason.startswith("guard_round_cap"), v
            refused_at = g
            break
    assert refused_at is not None and refused_at <= 30, f"expected bounded replacement cap, refused_at={refused_at}"


def test_already_capped_identity_cannot_bypass_via_router_replacement(router_ctx) -> None:
    """Exploit 3: an identity at cur_r >= max_submissions_per_round cannot bypass via replacement."""
    _rfid, rlay, views, bdig = router_ctx
    view = views[router_avg.FAMILY]
    guard = TrunkUpdateGuard(_policy(max_per_round=2, max_per_hour=600))
    base_pub = torch.zeros(int(view.numel), dtype=torch.float32)

    # 1 valid + 1 non-replacement invalid -> cur_r == 2 == max_per_round
    env1, lanes1 = _router_offer(rlay, view, base_digest=bdig, gen=1)
    assert guard.check_intake(
        env=env1, lanes=lanes1, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=False, now_s=100.0,
    ).ok
    env2, lanes2 = _router_offer(rlay, view, base_digest=bdig, gen=1, corrupt_bytes=b"bad", offer_id="off-r-7001-bad")
    v2 = guard.check_intake(
        env=env2, lanes=lanes2, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=False, now_s=101.0,
    )
    assert not v2.ok

    # Now cur_r == 2: even a valid router replacement must be refused with guard_round_cap
    env3, lanes3 = _router_offer(rlay, view, base_digest=bdig, gen=2)
    v3 = guard.check_intake(
        env=env3, lanes=lanes3, views=views, head_version=0,
        base_pub=base_pub, replaces_admitted_router=True, now_s=102.0,
    )
    assert not v3.ok and v3.reason.startswith("guard_round_cap"), v3


def test_accepted_row_is_empty_when_g_norm_is_zero_even_if_n_used_nonzero() -> None:
    """Tightening: a class entry with g_norm == 0.0 must be treated as empty even if n_used > 0."""
    row = SimpleNamespace(per_class={"avg": {"n_used": 1.0, "g_norm": 0.0}})
    assert accepted_row_is_empty(row) is True
    nonempty = SimpleNamespace(per_class={"avg": {"n_used": 1.0, "g_norm": 0.25}})
    assert accepted_row_is_empty(nonempty) is False
