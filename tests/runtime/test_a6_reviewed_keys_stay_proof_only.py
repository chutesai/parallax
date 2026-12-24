"""The keys the external review of 2026-12-18 names (section 5, internal list, item 6) are PROOF-ONLY on the
merged tree: a production run object that seals one of them is refused. They stay so until the coordinator
rules otherwise (the fixes of this shift are in for the mirror release and the request line; the additive
schemes wait for hardware)."""
from __future__ import annotations

import pytest

from mesh.control import production_policy as PP

KEYS = (
    "legacy_trunk_home.router_additive",
    "relay_tier_policy.request_line",
    "relay_tier_policy.grant_shard_balance",
)

# The coordinator has since ruled on two of the review's keys (design ruling 2, 2026-12-19): they change no
# published state and a run cannot last a week without them: ALLOWED and sealed by the production template; they
# become REQUIRED after the next production-mode hardware soak.
# legacy_trunk_home.publication_additive was promoted to ALLOWED after cross-host vector parity and real1k_28_additive
# GB10 launch-shape hardware proof (C1-C7 PASS, ADDITIVE_HW_VERDICT: PASS).
RULED_ALLOWED = (
    "legacy_trunk_home.relay_mirror_evict",
    "relay_tier_policy.services_archive_prune_retain_revs",
    "legacy_trunk_home.publication_additive",
    "flag.finalize.trunk_publication_additive",
)


@pytest.mark.parametrize("key", RULED_ALLOWED)
def test_the_two_keys_the_coordinator_ruled_on_are_allowed_and_not_required(key):
    row = PP.classify_key(key)
    assert row.policy_class is PP.PolicyClass.ALLOWED, (key, row)


@pytest.mark.parametrize("key", KEYS)
def test_the_key_is_proof_only(key):
    row = PP.classify_key(key)
    assert row.policy_class is PP.PolicyClass.PROOF_ONLY, (key, row)


def test_their_sub_keys_and_flags_are_proof_only_too():
    table = PP._build_policy_table()
    subs = [name for name in table if name.startswith(("grant_shard_balance.", "request_line."))]
    assert len(subs) == 5, subs
    for name in subs + ["flag.finalize.trunk_router_additive"]:
        assert table[name].policy_class is PP.PolicyClass.PROOF_ONLY, (name, table[name])
