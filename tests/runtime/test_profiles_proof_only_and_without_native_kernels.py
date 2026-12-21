"""design ruling: every sealed scale profile name stays proof-run only, and no profile seals native kernels.

The approval: "Profiles stay proof-run only" and "native_kernels: take the sealing path as code, but it must NOT
be in any profile (no gain, one unexplained oracle divergence)". The third shift's test covered the one name
that existed then (``scale_1k_v1``); the merge adds ``scale_1k_v2``. This file goes through every name the
module knows, so a profile name added later is covered without another test.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mesh.control import scale_profile as SP
from ops.launch.fine3 import scale_profile_kit as SPK


def _args(**kw):
    base = dict(production=True, profile=None, proof_run=False, expected_learners=0, placement="spec_hosts",
                native_kernels="")
    base.update(kw)
    return SimpleNamespace(**base)


def test_the_new_profile_is_among_the_known_names():
    assert "scale_1k_v2" in SP.PROFILE_NAMES and "scale_1k_v1" in SP.PROFILE_NAMES


@pytest.mark.parametrize("name", SP.PROFILE_NAMES)
def test_production_refuses_every_profile_name(name):
    for hook in (lambda a: SPK.prepare_hook(a), lambda a: SPK.finalize_hook(a, {}, {})):
        with pytest.raises(SystemExit) as exc:
            hook(_args(profile=name, proof_run=True, expected_learners=256))
        assert "REFUSED_PROOF_RUN_PROFILE" in str(exc.value) and "--production" in str(exc.value)
    # without --proof-run it is refused too, production or not
    with pytest.raises(SystemExit) as exc:
        SPK._requested(_args(production=False, profile=name, proof_run=False, expected_learners=256))
    assert "REFUSED_PROOF_RUN_PROFILE" in str(exc.value)
    # a proof run may request it (so the refusals above are not a refusal of everything)
    block = SPK._requested(_args(production=False, profile=name, proof_run=True, expected_learners=256))
    assert block["name"] == name
    # and a production launch refuses a run object that seals it (via unified production_policy)
    from mesh.control import production_policy as PP
    with pytest.raises(PP.ProductionPolicyError) as exc2:
        PP.enforce_no_proof_only_keys({SP.BLOCK_KEY: block}, where="test")
    assert "REFUSED_PROOF_RUN_PROFILE" in str(exc2.value)
    PP.enforce_run_object_policy({SP.BLOCK_KEY: block}, production=False, where="test")
    PP.enforce_no_proof_only_keys({}, where="test")


@pytest.mark.parametrize("name", SP.PROFILE_NAMES)
@pytest.mark.parametrize("learners", [128, 256, 512, 1024])
def test_no_profile_selects_native_kernels(name, learners):
    block = SP.derive(name, learners, SP.PLACEMENT_SPEC_HOSTS)
    selected = SP.selected_blocks(block)
    text = json.dumps({"block": block, "selected": selected}, sort_keys=True, default=str)
    assert "native_kernels" not in selected
    assert "native_kernel" not in text, "a profile must not seal native kernels (design ruling)"


def test_native_kernels_are_sealed_only_when_the_operator_names_them():
    spec: dict = {}
    SPK.native_kernels_hook(_args(native_kernels=""), spec)
    assert spec == {}, "absent by default: no flag, nothing sealed"


# ---- design ruling: relay worker processes and sectioned head delivery are proof-only


@pytest.mark.parametrize("key,value", [("worker_processes", 2), ("head_sections", {"v": 1, "full_every": 8, "batched_inventory": True})])
def test_production_refuses_the_relay_worker_and_head_section_keys(key, value):
    """Both are PROOF-ONLY keys of ``relay_tier_policy``, refused on --production runs via unified production_policy."""
    from mesh.control import production_policy as PP

    # with the two keys REQUIRED in production since design ruling
    base_rtp = {"v": 1, "relay_count": 3, "classed_admission": True, "relay_session_recovery": True, "authority_loss_exit_s": 120}
    with pytest.raises(SystemExit) as exc:
        PP._enforce_relay_tier_policy_production({**base_rtp, key: value}, where="test", as_system_exit=True)
    assert "REFUSED_PROOF_ONLY_KEY" in str(exc.value)
    assert key in str(exc.value)
    PP._enforce_relay_tier_policy_production(base_rtp, where="test", as_system_exit=True)
    PP.enforce_run_object_policy({"relay_tier_policy": {**base_rtp, key: value}}, production=False, where="test")
    with pytest.raises(PP.ProductionPolicyError, match="REFUSED_PROOF_ONLY_KEY"):
        PP.enforce_no_proof_only_keys({"relay_tier_policy": {**base_rtp, key: value}}, where="test")


def test_only_the_named_variants_select_relay_workers_or_head_sections():
    """``scale_1k_v1``, ``scale_1k_v2`` and the diagnostic names select neither; the lane's variants
    (``_w2`` .. ``_w4``, ``_hs``) do, are proof-run profiles like every name (refused above), and are the only
    way a profile seals them."""
    workers = set(getattr(SP, "RELAY_WORKER_PROCESSES_BY_PROFILE", {}))
    sections = set(getattr(SP, "HEAD_SECTIONS_PROFILES", ()))
    # The scale lane's later suffixes (a quorum hold, the relay's pure memo) add their own key to ANY of the
    # names above and change nothing else: the name without them decides workers and head sections.
    # A later suffix again (the trunk home's additive publication) is the outermost one and seals a key of
    # the trunk home, none of the relay tier policy.
    # The latest suffix (what a relay death needs, seventh scale shift) is outside that one and adds two keys
    # of its own to the relay tier policy: the name without it decides everything else.
    extra = tuple(getattr(SP, k) for k in ("PUBLICATION_ADDITIVE_SUFFIX", "PURE_MEMO_SUFFIX", "QUORUM_HOLD_SUFFIX")
                  if hasattr(SP, k))
    outer = getattr(SP, "PUBLICATION_ADDITIVE_SUFFIX", "\0")
    outermost = getattr(SP, "RELAY_DEATH_SUFFIX", "\0")
    for full_name in SP.PROFILE_NAMES:
        policy = SP.selected_blocks(SP.derive(full_name, 256, SP.PLACEMENT_SPEC_HOSTS)).get("relay_tier_policy") or {}
        # The suffix after that one (time limits for wide area links, the latency lane) is outside every other
        # and adds one key of its own: the name without it decides everything else.
        wide = getattr(SP, "WIDE_AREA_SUFFIX", "\0")
        near = getattr(SP, "NEAR_RELAY_SUFFIX", "\0")      # outside the wide area suffix: relays by measured round trip
        sealed_name = full_name
        # The store lane's suffix (recovery of the control store) is outside every other and adds three keys of
        # its own to the relay tier policy: the name without it decides everything else.
        recovery = getattr(SP, "STORE_RECOVERY_SUFFIX", "\0")
        with_recovery, full_name = full_name, (full_name[:-len(recovery)] if full_name.endswith(recovery) else full_name)
        assert ("store_recovery" in policy) == ("blackout_reentry" in policy) == ("relay_session_recovery" in policy) \
            == (with_recovery != full_name), sealed_name
        regions = getattr(SP, "VOTER_REGIONS_SUFFIX", "\0")     # after a wide area name only: two more wide area fields
        with_regions, full_name = full_name, (full_name[:-len(regions)] if full_name.endswith(regions) else full_name)
        assert ("grant_queue_ms" in (policy.get("wide_area") or {})) == ("anchor_reads_together" in (policy.get("wide_area") or {})) \
            == (with_regions != full_name), sealed_name
        is_near = full_name.endswith(near)
        full_name = full_name[:-len(near)] if is_near else full_name
        assert ("relay_band_ms" in (policy.get("wide_area") or {})) == is_near, sealed_name
        with_wide, full_name = full_name, (full_name[:-len(wide)] if full_name.endswith(wide) else full_name)
        assert ("wide_area" in policy) == (with_wide != full_name), sealed_name
        # A relay capacity suffix (relay capacity lane) stands outside the relay death suffix and adds one
        # key of its own to the relay tier policy: the name without it decides everything else.
        capacity = getattr(SP, "RELAY_CAPACITY_PROFILES", {}).get(full_name)
        assert ("relay_capacity" in policy) == (capacity is not None), sealed_name
        policy.pop("relay_capacity", None)
        # two later measurement names (the offers' path, keys of the trunk home only) take every relay tier
        # value from the relay death name they extend
        offer_path = full_name in getattr(SP, "OFFER_PATH_PROFILES", ())
        full_name = getattr(SP, "OFFER_PATH_BASE", "") if offer_path else full_name
        full_name = full_name[:-len(capacity)] if capacity else full_name
        name = full_name[:-len(outermost)] if full_name.endswith(outermost) else full_name
        assert ("grant_shard_balance" in policy) == ("head_publication" in policy) == (name != full_name), full_name
        assert ("request_line" in policy) == (name != full_name), full_name
        plain = name
        for suffix in extra:
            plain = plain[:-len(suffix)] if plain.endswith(suffix) else plain
        base = plain[:-3] if plain in sections else plain
        assert ("worker_processes" in policy) == (base in workers), name
        assert ("head_sections" in policy) == (plain in sections), name
        inner = name[:-len(outer)] if name.endswith(outer) else name
        assert ("pure_memo" in policy) == inner.endswith(getattr(SP, "PURE_MEMO_SUFFIX", "\0")), name
    for name in ("scale_1k_v1", "scale_1k_v2"):
        assert name not in workers and name not in sections
