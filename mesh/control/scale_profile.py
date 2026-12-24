"""One sealed scale profile for a whole fleet run.

A run object may carry an optional ``scale_profile`` block. The block names a profile and the
expected number of learners; every other value in it, and every other sealed block the profile
selects (open admission limits, learner tier, relay tier policy, grant shards and grant runtime,
update guards, trunk scale switches), is a pure function of those two inputs, written in this
file and nowhere else. A run object whose blocks disagree with that function is refused.

With the block absent nothing here is consulted and behaviour is unchanged.

The profile may only be sealed by a proof run (``proof_run`` is always true in the block): a
launch that asks for production refuses it, and a process started for production refuses a run
object that carries it.

Sizing formulas and where each number was measured are in ``SIZING_SOURCES`` below and are
printed by ``python -m mesh.control.scale_profile describe --expected-learners N``.
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Mapping

logger = logging.getLogger(__name__)

PROFILE_SCALE_1K_V1 = "scale_1k_v1"
# Diagnostic variants: identical to scale_1k_v1 except that ONE selected block is left out (and
# must then be absent from the run object). They exist only to attribute a failure of a whole-fleet
# run to one block; no result of a variant counts as a result of the profile.
DIAGNOSTIC_OMITS: dict[str, str] = {
    "scale_1k_v1_diag_no_guards": "update_guards",
    "scale_1k_v1_diag_no_relay_policy": "relay_tier_policy",
    "scale_1k_v1_diag_no_grant_runtime": "grant_runtime",
}
# scale_1k_v2: scale_1k_v1 with one grant shard per about 85 learners instead of 170 (see
# SIZING_SOURCES["grant_shards_v2"]). Every other value is the v1 value.
PROFILE_SCALE_1K_V2 = "scale_1k_v2"
# Variants of scale_1k_v2 that also seal relay worker processes (relay_tier_policy.worker_processes:
# mesh/runtime/backbone/relay_workers.py, RELAY_WORKERS.md). Every other value is the v2 value. The
# count per name is fixed here; an unpublished measurement holds the measurements behind it.
RELAY_WORKER_PROCESSES_BY_PROFILE: dict[str, int] = {
    "scale_1k_v2_w2": 2,
    "scale_1k_v2_w3": 3,
    "scale_1k_v2_w4": 4,
}
# Variants that also seal the sectioned head delivery and the batched key inventory of the head export
# (relay_tier_policy.head_sections: mesh/control/head_sections.py, RELAY_WORKERS.md part 2): the name of
# scale_1k_v2 or of one of its worker variants plus "_hs". Every other value is the value of that name.
HEAD_SECTIONS_SUFFIX = "_hs"
HEAD_SECTIONS_SCALE_1K: dict[str, Any] = {"v": 1, "full_every": 8, "batched_inventory": True}
HEAD_SECTIONS_PROFILES: tuple[str, ...] = tuple(
    base + HEAD_SECTIONS_SUFFIX for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE))
# Variants that also seal the trunk home's owner quorum hold (legacy_trunk_home.quorum_hold_s:
# mesh/runtime/trunk_syncer/syncer.py, unpublished engineering notes section 1): any scale_1k_v2 name above plus
# "_qh". Every other value is the value of that name. 120 s is half of the trunk round's nominal period
# (24 steps of 10 s): in six runs of 1,024 learners the owner offers that missed a round arrived within
# one such period (an unpublished measurement).
QUORUM_HOLD_SUFFIX = "_qh"
QUORUM_HOLD_S_SCALE_1K = "120.0"      # a decimal string, as every sealed duration of this block
QUORUM_HOLD_PROFILES: tuple[str, ...] = tuple(
    base + QUORUM_HOLD_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES))
# Variants that also seal the relay's memory of pure functions (relay_tier_policy.pure_memo:
# mesh/control/relay_memo.py, unpublished engineering notes section 2): any scale_1k_v2 name above plus "_pm".
# Every other value is the value of that name. 4,096 remembered signatures: a role proof verifies 24
# per head and a relay's request path a few per learner session (an unpublished measurement).
PURE_MEMO_SUFFIX = "_pm"
PURE_MEMO_SCALE_1K: dict[str, Any] = {"v": 1, "signatures": 4096}
PURE_MEMO_PROFILES: tuple[str, ...] = tuple(
    base + PURE_MEMO_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                 *QUORUM_HOLD_PROFILES))
# Variants that also seal the trunk home's sparse additive publication (legacy_trunk_home.publication_additive:
# mesh/runtime/trunk_syncer/pub_additive.py): any scale_1k_v2 name above plus "_pa5". Every other value is
# the value of that name. 205 values of each block of 4,096 (5 percent) in the sign form (value_bits 1).
PUBLICATION_ADDITIVE_SUFFIX = "_pa5"
PUBLICATION_ADDITIVE_SCALE_1K: dict[str, Any] = {"v": 1, "per_block": 205, "value_bits": 1}
PUBLICATION_ADDITIVE_PROFILES: tuple[str, ...] = tuple(
    base + PUBLICATION_ADDITIVE_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                 *QUORUM_HOLD_PROFILES, *PURE_MEMO_PROFILES))
# Variants that also seal what a relay death needs (unpublished engineering notes): any scale_1k_v2 name above plus
# "_rd". Every other value is the value of that name. relay_tier_policy.grant_shard_balance
# (mesh/control/services/shard_balance.py): a relay over its share of grant shards for 30 s hands one over,
# and the grant shard elections' lease is 6 s instead of 15 (a dead leader's shard is vacant after at most
# 6 s; the learner's sealed retry rule waits 1 to 2, 2 to 4 and 4 to 8 s). 30 s: a relay that leads two
# shards times out its commit queue under load (an unpublished measurement: 93 to 661 requests a rung), so the time
# it does is kept short; and a relay that has just restarted is given half a minute before it leads again.
# Rungs with 5 s and with 120 s are in unpublished engineering notes section 5.
RELAY_DEATH_SUFFIX = "_rd"
GRANT_SHARD_BALANCE_SCALE_1K: dict[str, Any] = {"v": 1, "settle_s": 30, "lease_ttl_s": 6}
# relay_tier_policy.head_publication (mesh/control/head_publication.py): the heads leader's publication goes
# ahead of the line at the relay's blob store, and a head stamped more than 15 s (a quarter of the sealed
# staleness limit of 60 s) before its publication ended is followed by the next head, not by a blob sweep.
HEAD_PUBLICATION_SCALE_1K: dict[str, Any] = {"v": 1, "store_priority": True, "fresh_first_s": 15}
# relay_tier_policy.request_line (mesh/control/request_line.py): the trunk offer intake's and the mirrors'
# single-row reads use the relay store's read-only connections instead of a turn each in the line of its lock.
REQUEST_LINE_SCALE_1K: dict[str, Any] = {"v": 1, "trunk_reads_outside_the_line": True}
RELAY_DEATH_PROFILES: tuple[str, ...] = tuple(
    base + RELAY_DEATH_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                 *QUORUM_HOLD_PROFILES, *PURE_MEMO_PROFILES, *PUBLICATION_ADDITIVE_PROFILES))
# Variants that also seal relay_tier_policy.relay_capacity (mesh/control/relay_capacity.py,
# unpublished engineering notes): any relay death name above plus one of the suffixes below. Every other value is the
# value of that name. Each suffix is one fixed block; an unpublished measurement holds the rungs behind each.
RELAY_CAPACITY_BY_SUFFIX: dict[str, dict[str, Any]] = {
    "_c1": {"v": 1, "native_encoder": True},
    "_c2": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250},
    "_c2p": {"v": 1, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250},
    "_cs": {"v": 1, "switch_interval_us": 1000},
    "_c6": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250,
            "mirror_pull_min_ms": 3000, "switch_interval_us": 1000, "store_deadline_watch": True,
            "worker_health_probe_ms": 2000},
    "_ch": {"v": 1, "worker_health_probe_ms": 2000},
    "_c7": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250,
            "mirror_pull_min_ms": 3000, "switch_interval_us": 1000, "store_deadline_watch": True,
            "worker_health_probe_ms": 2000, "forward_close_grace_ms": 2000},
    "_c3": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250,
            "mirror_pull_min_ms": 3000},
    "_c4": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250,
            "mirror_pull_min_ms": 3000, "switch_interval_us": 1000},
    "_c5": {"v": 1, "native_encoder": True, "shard_follower_poll_ms": 250, "shard_leader_tick_ms": 250,
            "mirror_pull_min_ms": 3000, "switch_interval_us": 1000, "store_deadline_watch": True},
}
RELAY_CAPACITY_PROFILES: dict[str, str] = {
    base + suffix: suffix for base in RELAY_DEATH_PROFILES for suffix in RELAY_CAPACITY_BY_SUFFIX}
# Two measurement variants of ONE name (scale_1k_v2_qh_rd, the profile of the seventh scale shift's series) for
# the offers' path through the relays: "_oc" also seals legacy_trunk_home.offer_coding compact1 (learners
# upload the compact coding, relays expand and keep the expanded frame); "_ok" seals that and
# legacy_trunk_home.offers_stay_compact (relays keep, copy and hand on the frame as uploaded; the home expands
# it). Every other value is the value of scale_1k_v2_qh_rd.
OFFER_CODING_SUFFIX = "_oc"
OFFERS_KEPT_SUFFIX = "_ok"
OFFER_PATH_BASE = PROFILE_SCALE_1K_V2 + QUORUM_HOLD_SUFFIX + RELAY_DEATH_SUFFIX
OFFER_PATH_PROFILES: tuple[str, ...] = (OFFER_PATH_BASE + OFFER_CODING_SUFFIX, OFFER_PATH_BASE + OFFERS_KEPT_SUFFIX)
# Variants that also seal the time limits for links that cross regions and home internet
# (relay_tier_policy.wide_area: mesh/control/wide_area.py, unpublished engineering notes): any scale_1k_v2 name above
# plus "_wa". Every other value is the value of that name. connect_deadline_ms 5000: three round trips of
# 500 ms and one lost opening packet (the system sends it again after 1 s) fit. join_fanout 8: the
# widest the production trunk learner's own sealed hydrate_workers may be.
WIDE_AREA_SUFFIX = "_wa"
# keepalive 25 s with 60 s for the answer: under the 30 s after which the quickest home routers forget a silent
# connection, and long enough for an answer that waits behind an upload. head_reads_together: a head publication's
# reads at one revision in one request (it needs the head sections variant's batched inventory to have an effect).
# Relay side: store_attempt_ms 5000 (one voter gets 5 s to connect or to answer a read before the next is
# asked), store_home_s 60 (back to the first voter of the list after a minute), relay_store_fanout 8 (a vouch
# commit's removals side by side), peer_probe_ms 2000 (a first probe of a relay 230 ms away needs 0.93 s).
WIDE_AREA_SCALE_1K: dict[str, Any] = {"v": 1, "connect_deadline_ms": 5000, "join_fanout": 8, "keepalive_s": 25,
                                      "keepalive_timeout_s": 60, "head_reads_together": 1, "member_reads_together": 1,
                                      "store_attempt_ms": 5000,
                                      "store_home_s": 60, "relay_store_fanout": 8, "peer_probe_ms": 2000,
                                      "admit_connect_retry_s": 120}
WIDE_AREA_PROFILES: tuple[str, ...] = tuple(
    base + WIDE_AREA_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                 *QUORUM_HOLD_PROFILES, *PURE_MEMO_PROFILES, *PUBLICATION_ADDITIVE_PROFILES,
                 *RELAY_DEATH_PROFILES))
# Variants of the wide area variants that also seal the learner's choice of relays by its own measured round
# trip: any "_wa" name plus "_nr". Every other value is the value of that name. relay_band_ms 25: relays less
# than 25 ms farther than the nearest are equally near (the relays of one host or one region); relay_probe_s
# 60: measured again every minute (a proof run of eleven minutes must show a learner coming back; a real run
# would seal minutes); nearest_relays 3: the trunk lane uses three relays. And learner_tier.
# max_learners_per_relay becomes twice a relay's even share of the expected learners (at least 8) instead of
# 4,096: a relay that already serves that many refuses a new session and the learner takes its next nearest,
# so a crowded region spills over instead of overloading its relays.
NEAR_RELAY_SUFFIX = "_nr"
NEAR_RELAY_SCALE_1K: dict[str, Any] = {"relay_band_ms": 25, "relay_probe_s": 60, "nearest_relays": 3}
NEAR_RELAY_PROFILES: tuple[str, ...] = tuple(base + NEAR_RELAY_SUFFIX for base in WIDE_AREA_PROFILES)
# Variants of the wide area variants for a control store whose VOTERS are in several regions (every store
# round then takes 50 to 250 ms; unpublished engineering notes part 2): any "_wa" name plus "_vr". Every other value is
# the value of that name. grant_queue_ms 12000: a grant waits up to 12 s in a relay's queue instead of 4.2 s
# (the simulator seals a 15 s query deadline, of which 0.85 is the ceiling); anchor_reads_together: a process
# reads a new head's delivery for its admission checks once, not once per checking thread.
VOTER_REGIONS_SUFFIX = "_vr"
VOTER_REGIONS_SCALE_1K: dict[str, Any] = {"grant_queue_ms": 12000, "anchor_reads_together": 1}
VOTER_REGIONS_PROFILES: tuple[str, ...] = tuple(base + VOTER_REGIONS_SUFFIX for base in WIDE_AREA_PROFILES)
# Variants that also seal the recovery of the control store after the loss of its voters' host
# (relay_tier_policy.store_recovery: mesh/control/store_recovery.py, unpublished engineering notes): any scale_1k_v2 name
# above plus "_sr". Every other value is the value of that name. With it go the two keys a re-entry needs:
# relay_tier_policy.blackout_reentry (the operator key orders a re-entry; the validators sign by themselves for
# a plain outage up to 1800 s) and relay_session_recovery (a running relay recovers its own session).
# store_recovery.standby_peer_urls is NOT a profile value (it is an address of the host): a run seals its own,
# and the coherence check leaves that one field out of the comparison.
STORE_RECOVERY_SUFFIX = "_sr"
STORE_RECOVERY_SCALE_1K: dict[str, Any] = {"v": 1, "max_lost_heads": 2}
BLACKOUT_REENTRY_SCALE_1K: dict[str, Any] = {"v": 1, "max_outage_s": 1800}
STORE_RECOVERY_PROFILES: tuple[str, ...] = tuple(
    base + STORE_RECOVERY_SUFFIX
    for base in (PROFILE_SCALE_1K_V2, *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                 *QUORUM_HOLD_PROFILES, *PURE_MEMO_PROFILES, *PUBLICATION_ADDITIVE_PROFILES,
                 *RELAY_DEATH_PROFILES, *WIDE_AREA_PROFILES, *NEAR_RELAY_PROFILES, *VOTER_REGIONS_PROFILES))
PROFILE_NAMES: tuple[str, ...] = (PROFILE_SCALE_1K_V1, PROFILE_SCALE_1K_V2, *DIAGNOSTIC_OMITS,
                                  *RELAY_WORKER_PROCESSES_BY_PROFILE, *HEAD_SECTIONS_PROFILES,
                                  *QUORUM_HOLD_PROFILES, *PURE_MEMO_PROFILES, *PUBLICATION_ADDITIVE_PROFILES,
                                  *RELAY_DEATH_PROFILES, *WIDE_AREA_PROFILES, *NEAR_RELAY_PROFILES,
                                  *STORE_RECOVERY_PROFILES, *VOTER_REGIONS_PROFILES, *OFFER_PATH_PROFILES,
                                  *RELAY_CAPACITY_PROFILES)


def _without_store_recovery(name: str) -> str:
    """The profile name whose values a store recovery variant takes."""
    return name[:-len(STORE_RECOVERY_SUFFIX)] if name in STORE_RECOVERY_PROFILES else name


def _without_voter_regions(name: str) -> str:
    """The profile name whose values a voters-in-regions variant takes (a store recovery variant: of its base)."""
    name = _without_store_recovery(name)
    return name[:-len(VOTER_REGIONS_SUFFIX)] if name in VOTER_REGIONS_PROFILES else name


def _without_relay_capacity(name: str) -> str:
    """The profile name whose values a relay capacity variant takes."""
    suffix = RELAY_CAPACITY_PROFILES.get(name)
    return name[:-len(suffix)] if suffix else name


def _without_offer_path(name: str) -> str:
    """The profile name whose values an offer path variant takes."""
    return OFFER_PATH_BASE if name in OFFER_PATH_PROFILES else name


def near_relay_capacity(expected_learners: int, relays: int) -> int:
    """Sealed learner_tier.max_learners_per_relay of a "_nr" variant: twice a relay's even share, at least 8."""
    return max(8, int(math.ceil(2.0 * int(expected_learners) / max(1, int(relays)))))


def _without_near_relay(name: str) -> str:
    """The profile name whose values a near relay variant takes (a store recovery variant: of its base)."""
    name = _without_voter_regions(name)
    return name[:-len(NEAR_RELAY_SUFFIX)] if name in NEAR_RELAY_PROFILES else name


def _without_wide_area(name: str) -> str:
    """The profile name whose values a wide area variant takes (a near relay variant: of its base)."""
    name = _without_near_relay(name)
    return name[:-len(WIDE_AREA_SUFFIX)] if name in WIDE_AREA_PROFILES else name


def _without_relay_death(name: str) -> str:
    """The profile name whose values a relay death variant takes (a relay capacity, offer path or wide area
    variant: of its base). The wide area suffixes stand on names without a relay capacity or offer path
    suffix: no name carries both."""
    name = _without_offer_path(_without_relay_capacity(_without_wide_area(name)))
    return name[:-len(RELAY_DEATH_SUFFIX)] if name in RELAY_DEATH_PROFILES else name


def _without_publication_additive(name: str) -> str:
    """The profile name whose values an additive publication variant takes (a relay death variant: of its base)."""
    name = _without_relay_death(name)
    return name[:-len(PUBLICATION_ADDITIVE_SUFFIX)] if name in PUBLICATION_ADDITIVE_PROFILES else name


def _without_pure_memo(name: str) -> str:
    """The profile name whose values a pure memo variant takes (an additive publication variant: of its base)."""
    name = _without_publication_additive(name)
    return name[:-len(PURE_MEMO_SUFFIX)] if name in PURE_MEMO_PROFILES else name


def _without_quorum_hold(name: str) -> str:
    """The profile name whose values a quorum hold variant takes (a pure memo variant: of its base)."""
    name = _without_pure_memo(name)
    return name[:-len(QUORUM_HOLD_SUFFIX)] if name in QUORUM_HOLD_PROFILES else name


def _without_head_sections(name: str) -> str:
    """The profile name whose values a head sections variant takes (a quorum hold variant: of its base)."""
    name = _without_quorum_hold(name)
    return name[:-len(HEAD_SECTIONS_SUFFIX)] if name in HEAD_SECTIONS_PROFILES else name
BLOCK_KEY = "scale_profile"

MIN_EXPECTED_LEARNERS = 1
MAX_EXPECTED_LEARNERS = 4096

# One grant of 65,536 tokens about every 40 s per learner (the task's real-machine cadence).
GRANT_PERIOD_S = 40
# Measured grant capacity per shard, grants per second (see SIZING_SOURCES["grant_shards"]).
GRANTS_PER_SHARD_PER_S = 6.0
GRANTS_PER_SHARD_PER_S_BY_PROFILE: dict[str, float] = {
    PROFILE_SCALE_1K_V2: 3.0, "scale_1k_v2_w2": 3.0, "scale_1k_v2_w3": 3.0, "scale_1k_v2_w4": 3.0,
}
# Voters in several regions (the `_vr` names): see SIZING_SOURCES["grant_shards_voter_regions"].
GRANTS_PER_SHARD_PER_S_VOTER_REGIONS = 0.75
GRANT_HEADROOM = 1.4

SIZING_SOURCES: dict[str, str] = {
    "relays": (
        "6 up to 128 learners, 12 up to 1,024, 24 above. Source: SPEC_1K.md section 1.2 on "
        "the spec lane (relay count 6 at N=128, 12 at N=512 and at N=1,000 with 25 GbE). This "
        "branch's ladder at 1,024 learners: 12 relays with 38 service cores gave 81 to 99 % of learners "
        "granted per window (an unpublished measurement); 24 relays with 40 service "
        "cores gave 68 to 97 % and head publish p50 6.0 s (be71d062a_h1_n1024r24, run with a 24-relay "
        "formula that was then withdrawn). Neither passes; 12 stays."
    ),
    "placement_one_host": (
        "placement=one_host (every trusted process on one host with 10 cores for services): 6 relays, "
        "6 trunk homes, 1 corpus replica at every fleet size. Source: this branch, "
        "an unpublished measurement: with 12 relays and 12 homes the 10 service cores were 8.4 busy on "
        "the run's own services at 256 learners and grants reached 59 % in the worst window "
        "(6830ed642_g1_n256); with 6 and 6 they were 5.5 busy and every window before the first kill "
        "was 100 % (6ecb32c8e_d_cfg128_n256). SPEC_1K.md sizes one relay host at 8 to 16 cores."
    ),
    "trunk_homes": (
        "Equal to the relay count up to 12 (24 fragments, a whole number per home). Source: "
        "SPEC_1K.md section 1.2 (trunk_home 6 at N=128, 12 at N=512 and N=1,000)."
    ),
    "corpus_replicas": (
        "2 up to 512 learners, 3 above. Source: SPEC_1K.md section 1.2 (1 origin + 2 replicas at "
        "N=128 and N=512, 1 origin + 3 replicas at N=1,000)."
    ),
    "grant_shards": (
        "ceil(1.4 * (N / 40 s) / 6 grants per second per shard), between 1 and 16. Demand: one "
        "grant per learner per 40 s (25.6 per second at 1,024). Capacity: about 36 grants per "
        "second at 1,024 with six shards, so 6 per shard."
    ),
    "grant_shards_v2": (
        "scale_1k_v2 only: ceil(1.4 * (N / 40 s) / 3 grants per second per shard), between 1 and 16 "
        "(12 at 1,024, 6 at 512). With 6 per shard each shard leader carried the grants of about "
        "170 learners beside its relay work, ran at 0.9 to 1.0 of a core, and after a shard leader "
        "kill every leader refused completions at its commit queue for minutes. Source: "
        "an unpublished measurement and a53fabe75_c1_n512 (unpublished engineering notes)."
    ),
    "grant_shards_voter_regions": (
        "the `_vr` names only: ceil(1.4 * (N / 40 s) / 0.75 grants per second per shard), between 1 and 16 "
        "(12 at 256; 16, the most there are, from 343 learners up: above that the shards are again too "
        "few and this layout is NOT sized). A relay has one grant worker thread; a batch is a store read, "
        "the transaction and for an issue one more read, each a round to the voters: 78 to 223 ms with "
        "voters 50 to 230 ms apart against about 1 ms on one host. Three shards carried 2.9 grants per "
        "second between them at their limit and refused 2,708 completions at the 12 s queue bound. "
        "Source: an unpublished measurement and "
        "73b4f593a_n32_3reg_samp/stack_samples_relay-1.txt (unpublished engineering notes)."
    ),
    "grant_runtime": (
        "group commit, issue batching, forward and auth caches on; batches of 32; backlog caps "
        "512. Source: unpublished engineering notes 'Scale (item 6)' (the settings of every run in its "
        "table from row 3 on) and unpublished engineering notes (the keys and their bounds)."
    ),
    "relay_request_slots": (
        "next power of two at or above N/4, between 64 and 1,024. Source: unpublished engineering notes "
        "'Scale (item 6)': 256 slots per relay carried 1,024 learners; 16 slots carried none."
    ),
    "relay_request_workers": (
        "twice the request slots. Source: unpublished engineering notes 'Scale (item 6)': 512 workers with "
        "256 slots at 1,024 learners; 12 workers issued no grant at 128 learners."
    ),
    "relay_join_prep_slots": (
        "a quarter of the request slots, between 16 and 64. Source: "
        "scripts/prove_trunk_kit_sim_scale.py:975 (24 below 256 learners, 64 from 256) and the "
        "bound in mesh/runtime/backbone/dyn_relay/admission.py:_join_prep_slots (at most 64)."
    ),
    "learner_tier": (
        "two tier, session lease 20 s, vouch period 5 s, at most 4,096 learners per relay: the "
        "simulator's values in every learner-tier rung (mesh/sim/__main__.py)."
    ),
    "open_admission_max_nodes": (
        "twice the expected learners, at least 2,048: the simulator's value "
        "(mesh/sim/runner.py, max_nodes=max(2048, learners * 2)); leaves room for churn."
    ),
    "update_guards": "the named profile public_v1 of mesh/control/update_guards.py, unchanged.",
    "trunk_cadence": (
        "the trunk scale switches selectable on the integration branch (dynamic roster, live "
        "roster rounds, fold at intake, paged ingest, compact record statistics). The sealed "
        "cohort cap and fixed round clock of the trunk lane are NOT on the integration "
        "branch; the block records trunk_cadence='main_default' until they are."
    ),
    "expert_profile": (
        "'base': the scale_1k expert profile is merged as code no run may select "
        "(design ruling), so the profile records the base expert lane."
    ),
}

GRANT_RUNTIME_SCALE_1K_V1: dict[str, Any] = {
    "group_commit": True,
    "issue_batch": True,
    "forward_cache": True,
    "auth_cache": True,
    "max_issue_batch": 32,
    "max_complete_batch": 32,
    "issue_backlog_cap": 512,
    "complete_backlog_cap": 512,
}

TRUNK_SCALE_FLAGS_SCALE_1K_V1: dict[str, bool] = {
    "dynamic_roster": True,
    "live_roster_rounds": True,
    "fold_at_intake": True,
    "paged_ingest": True,
    "compact_record_stats": True,
}

PLACEMENT_SPEC_HOSTS = "spec_hosts"   # one trusted process per host, host counts of SPEC_1K.md
PLACEMENT_ONE_HOST = "one_host"       # every trusted process on one host with about 10 cores for services
# A single-relay load bench: the simulator's smallest cluster (3 relays, 3 trunk homes, 1 corpus replica); the
# bench driver sends every learner to one of the relays (an unpublished measurement, unpublished engineering notes section 1).
PLACEMENT_RELAY_BENCH = "relay_bench"
# A measurement of the relay count alone: the counts of spec_hosts with 16 relays instead of the formula's
# 12 or 24 (the homes stay at 12, the grant shards and every size follow the expected learners as always).
PLACEMENT_SPEC_HOSTS_16_RELAYS = "spec_hosts_r16"
# Dedicated control relays: the counts of spec_hosts plus THREE relays that are the control voters and nothing
# else. Under this sealed placement a voter relay contends for no grant shard (dyn_relay/composition.py) and is
# left out of the shard balance; the simulator seats no trunk home on a voter and sends no learner to one. The
# relays of the formula (12 up to 1,024 learners) then each lead one grant shard and carry no voter work.
PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS = "spec_hosts_cv"
CONTROL_RELAYS_DEDICATED = 3
PLACEMENTS: tuple[str, ...] = (PLACEMENT_SPEC_HOSTS, PLACEMENT_ONE_HOST, PLACEMENT_RELAY_BENCH,
                               PLACEMENT_SPEC_HOSTS_16_RELAYS, PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS)


def control_relays_dedicated(run_object) -> bool:
    """True only when the run object seals a scale profile with the dedicated control relay placement."""
    block = run_object.get(BLOCK_KEY) if isinstance(run_object, Mapping) else None
    return isinstance(block, Mapping) and block.get("placement") == PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS

_BLOCK_KEYS = (
    "v", "name", "expected_learners", "placement", "proof_run", "relays", "trunk_homes", "corpus_replicas",
    "grant_shards", "relay_request_slots", "relay_request_workers", "relay_join_prep_slots",
    "expert_profile", "trunk_cadence",
)


class ScaleProfileError(ValueError):
    """A scale profile block is malformed, or sealed blocks disagree with it."""


def _pow2_at_least(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _check_inputs(name: str, expected_learners: int) -> None:
    if name not in PROFILE_NAMES:
        raise ScaleProfileError(f"unknown scale profile {name!r}; known: {list(PROFILE_NAMES)}")
    if type(expected_learners) is not int or not (
        MIN_EXPECTED_LEARNERS <= expected_learners <= MAX_EXPECTED_LEARNERS
    ):
        raise ScaleProfileError(
            f"expected_learners must be an integer {MIN_EXPECTED_LEARNERS}..{MAX_EXPECTED_LEARNERS}"
        )


def derive(name: str, expected_learners: int, placement: str = PLACEMENT_SPEC_HOSTS) -> dict[str, Any]:
    """Return the complete sealed ``scale_profile`` block for a profile and fleet size.

    This is the one place where counts and sizes are computed from the expected fleet size.
    """
    _check_inputs(name, expected_learners)
    n = int(expected_learners)
    if placement not in PLACEMENTS:
        raise ScaleProfileError(f"unknown placement {placement!r}; known: {list(PLACEMENTS)}")
    if placement == PLACEMENT_ONE_HOST:
        # See SIZING_SOURCES["placement_one_host"]: counts a single shared host can carry.
        relays, homes, replicas = 6, 6, 1
    elif placement == PLACEMENT_RELAY_BENCH:
        relays, homes, replicas = 3, 3, 1
    else:
        relays = 6 if n <= 128 else (12 if n <= 1024 else 24)
        if placement == PLACEMENT_SPEC_HOSTS_16_RELAYS:
            relays = 16
        homes = min(12, relays)
        if placement == PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS:
            relays += CONTROL_RELAYS_DEDICATED      # the homes stay on the relays of the formula
        replicas = 2 if n <= 512 else 3
    per_shard = GRANTS_PER_SHARD_PER_S_BY_PROFILE.get(_without_head_sections(name), GRANTS_PER_SHARD_PER_S)
    if _without_store_recovery(name) in VOTER_REGIONS_PROFILES:
        per_shard = GRANTS_PER_SHARD_PER_S_VOTER_REGIONS
    shards = max(1, min(16, int(math.ceil(GRANT_HEADROOM * (n / float(GRANT_PERIOD_S)) / per_shard))))
    slots = max(64, min(1024, _pow2_at_least(int(math.ceil(n / 4.0)))))
    workers = 2 * slots
    join_prep = max(16, min(64, slots // 4))
    return {
        "v": 1,
        "name": name,
        "expected_learners": n,
        "placement": placement,
        "proof_run": True,
        "relays": relays,
        "trunk_homes": homes,
        "corpus_replicas": replicas,
        "grant_shards": shards,
        "relay_request_slots": slots,
        "relay_request_workers": workers,
        "relay_join_prep_slots": join_prep,
        "expert_profile": "base",
        "trunk_cadence": "main_default",
    }


def validate(block: Mapping[str, Any]) -> dict[str, Any]:
    """Check a sealed block and return it; every derived value must equal ``derive``."""
    if not isinstance(block, Mapping):
        raise ScaleProfileError("scale_profile must be a map")
    unknown = sorted(set(block) - set(_BLOCK_KEYS))
    if unknown:
        raise ScaleProfileError(f"scale_profile has unknown keys {unknown}")
    missing = sorted(set(_BLOCK_KEYS) - set(block))
    if missing:
        raise ScaleProfileError(f"scale_profile lacks keys {missing}")
    if block["proof_run"] is not True:
        raise ScaleProfileError("scale_profile.proof_run must be true: the profile is for proof runs only")
    want = derive(str(block["name"]), block["expected_learners"], str(block["placement"]))
    got = dict(block)
    if got != want:
        diff = {k: {"sealed": got.get(k), "derived": want[k]} for k in _BLOCK_KEYS if got.get(k) != want[k]}
        raise ScaleProfileError(f"scale_profile values differ from the profile's formulas: {diff}")
    return want


def selected_blocks(block: Mapping[str, Any]) -> dict[str, Any]:
    """Return every other sealed block the profile selects, as plain values."""
    b = validate(block)
    n = int(b["expected_learners"])
    slots = int(b["relay_request_slots"])
    max_nodes = max(2048, 2 * n)
    from mesh.control import update_guards as _ug

    omit = DIAGNOSTIC_OMITS.get(str(b["name"]))
    out = {
        "max_nodes": max_nodes,
        "open_admission": {
            "enabled": True,
            "allow_zero_learners": True,
            "max_nodes": max_nodes,
        },
        "learner_tier": {
            "v": 1,
            "enabled": True,
            "mode": "two_tier",
            "session_lease_ms": 20000,
            "vouch_period_ms": 5000,
            "max_learners_per_relay": 4096,
            "allow_zero_learners": True,
        },
        "relay_tier_policy": {
            "v": 1,
            "relay_count": int(b["relays"]),
            "classed_admission": True,
            "class_slots": {"control": slots, "join": slots, "trunk": slots, "blob": max(32, slots // 2)},
            "join_prep_slots": int(b["relay_join_prep_slots"]),
            "sidecar_max_connections": max(4096, 4 * n),
        },
        "update_guards": _ug.public_v1_policy(),
        "canon_corpus": {
            "grant_shards": int(b["grant_shards"]),
            "grant_runtime": dict(GRANT_RUNTIME_SCALE_1K_V1),
        },
        "legacy_trunk_home": {**TRUNK_SCALE_FLAGS_SCALE_1K_V1, "n_homes": int(b["trunk_homes"])},
    }
    _workers = RELAY_WORKER_PROCESSES_BY_PROFILE.get(_without_head_sections(str(b["name"])))
    if _workers:
        out["relay_tier_policy"]["worker_processes"] = int(_workers)
    if _without_quorum_hold(str(b["name"])) in HEAD_SECTIONS_PROFILES:
        out["relay_tier_policy"]["head_sections"] = dict(HEAD_SECTIONS_SCALE_1K)
    if _without_pure_memo(str(b["name"])) in QUORUM_HOLD_PROFILES:
        out["legacy_trunk_home"]["quorum_hold_s"] = str(QUORUM_HOLD_S_SCALE_1K)
    if _without_publication_additive(str(b["name"])) in PURE_MEMO_PROFILES:
        out["relay_tier_policy"]["pure_memo"] = dict(PURE_MEMO_SCALE_1K)
    if _without_relay_death(str(b["name"])) in PUBLICATION_ADDITIVE_PROFILES:
        out["legacy_trunk_home"]["publication_additive"] = dict(PUBLICATION_ADDITIVE_SCALE_1K)
    if str(b["name"]) in RELAY_CAPACITY_PROFILES:
        out["relay_tier_policy"]["relay_capacity"] = dict(RELAY_CAPACITY_BY_SUFFIX[RELAY_CAPACITY_PROFILES[str(b["name"])]])
    if _without_offer_path(_without_relay_capacity(_without_wide_area(str(b["name"])))) in RELAY_DEATH_PROFILES:
        out["relay_tier_policy"]["grant_shard_balance"] = dict(GRANT_SHARD_BALANCE_SCALE_1K)
        out["relay_tier_policy"]["head_publication"] = dict(HEAD_PUBLICATION_SCALE_1K)
        out["relay_tier_policy"]["request_line"] = dict(REQUEST_LINE_SCALE_1K)
    if _without_near_relay(str(b["name"])) in WIDE_AREA_PROFILES:
        out["relay_tier_policy"]["wide_area"] = dict(WIDE_AREA_SCALE_1K)
    if str(b["name"]) in STORE_RECOVERY_PROFILES:
        out["relay_tier_policy"]["store_recovery"] = dict(STORE_RECOVERY_SCALE_1K)
        out["relay_tier_policy"]["blackout_reentry"] = dict(BLACKOUT_REENTRY_SCALE_1K)
        out["relay_tier_policy"]["relay_session_recovery"] = True
    if _without_store_recovery(str(b["name"])) in VOTER_REGIONS_PROFILES:
        out["relay_tier_policy"]["wide_area"].update(VOTER_REGIONS_SCALE_1K)
    if _without_voter_regions(str(b["name"])) in NEAR_RELAY_PROFILES:
        out["relay_tier_policy"]["wide_area"].update(NEAR_RELAY_SCALE_1K)
        out["learner_tier"]["max_learners_per_relay"] = near_relay_capacity(int(b["expected_learners"]), int(b["relays"]))
    if str(b["name"]) in OFFER_PATH_PROFILES:
        out["legacy_trunk_home"]["offer_coding"] = "compact1"
        if str(b["name"]).endswith(OFFERS_KEPT_SUFFIX):
            out["legacy_trunk_home"]["offers_stay_compact"] = True
    if omit in ("update_guards", "relay_tier_policy"):
        out[omit] = None
    elif omit == "grant_runtime":
        out["canon_corpus"]["grant_runtime"] = None
    return out


def optional(run_or_policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the validated block of a run object, or None when it is absent."""
    if not isinstance(run_or_policy, Mapping):
        return None
    raw = run_or_policy.get(BLOCK_KEY)
    if raw is None:
        return None
    return validate(raw)


def is_sealed(run_or_policy: Mapping[str, Any] | None) -> bool:
    return isinstance(run_or_policy, Mapping) and run_or_policy.get(BLOCK_KEY) is not None


def _without_standby_address(rp: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed relay tier policy without store_recovery.standby_peer_urls (an address of the run's own
    hosts, not a profile value)."""
    out = dict(rp)
    if isinstance(out.get("store_recovery"), Mapping):
        out["store_recovery"] = {k: v for k, v in out["store_recovery"].items() if k != "standby_peer_urls"}
    return out


def coherence_errors(run: Mapping[str, Any]) -> list[str]:
    """List every disagreement between a run object's blocks and its sealed profile."""
    block = optional(run)
    if block is None:
        return []
    want = selected_blocks(block)
    errs: list[str] = []

    oa = run.get("open_admission")
    if not isinstance(oa, Mapping):
        errs.append("open_admission is absent")
    else:
        for k, v in want["open_admission"].items():
            if oa.get(k) != v:
                errs.append(f"open_admission.{k}: sealed={oa.get(k)!r} profile={v!r}")
    if "max_nodes" in run and run["max_nodes"] != want["max_nodes"]:
        errs.append(f"max_nodes: sealed={run['max_nodes']!r} profile={want['max_nodes']!r}")

    lt = run.get("learner_tier")
    if not isinstance(lt, Mapping) or dict(lt) != want["learner_tier"]:
        errs.append(f"learner_tier: sealed={dict(lt) if isinstance(lt, Mapping) else lt!r} profile={want['learner_tier']!r}")

    rp = run.get("relay_tier_policy")
    if want["relay_tier_policy"] is None:
        if rp is not None:
            errs.append("relay_tier_policy must be absent under this diagnostic variant")
    elif not isinstance(rp, Mapping) or _without_standby_address(rp) != want["relay_tier_policy"]:
        errs.append(f"relay_tier_policy: sealed={dict(rp) if isinstance(rp, Mapping) else rp!r} profile={want['relay_tier_policy']!r}")

    ug = run.get("update_guards")
    if want["update_guards"] is None:
        if ug is not None:
            errs.append("update_guards must be absent under this diagnostic variant")
    elif not isinstance(ug, Mapping):
        errs.append("update_guards is absent")
    else:
        from mesh.control import update_guards as _ug

        try:
            if _ug.validate_policy(dict(ug)) != _ug.validate_policy(dict(want["update_guards"])):
                errs.append("update_guards differs from the public_v1 profile")
        except Exception as exc:  # the block's own validator reports the detail
            errs.append(f"update_guards invalid: {exc}")

    cc = run.get("canon_corpus")
    if not isinstance(cc, Mapping):
        errs.append("canon_corpus is absent")
    else:
        got_shards = int(cc.get("grant_shards", 1) or 1)
        if got_shards != want["canon_corpus"]["grant_shards"]:
            errs.append(f"canon_corpus.grant_shards: sealed={got_shards} profile={want['canon_corpus']['grant_shards']}")
        got_rt = cc.get("grant_runtime")
        if want["canon_corpus"]["grant_runtime"] is None:
            if got_rt is not None:
                errs.append("canon_corpus.grant_runtime must be absent under this diagnostic variant")
        elif not isinstance(got_rt, Mapping) or dict(got_rt) != want["canon_corpus"]["grant_runtime"]:
            errs.append(f"canon_corpus.grant_runtime: sealed={dict(got_rt) if isinstance(got_rt, Mapping) else got_rt!r} profile={want['canon_corpus']['grant_runtime']!r}")

    lth = run.get("legacy_trunk_home")
    if not isinstance(lth, Mapping):
        errs.append("legacy_trunk_home is absent")
    else:
        for k, v in want["legacy_trunk_home"].items():
            if k == "n_homes" and k not in lth:
                continue  # older trunk policies do not carry the count; the home map does
            if lth.get(k) != v:
                errs.append(f"legacy_trunk_home.{k}: sealed={lth.get(k)!r} profile={v!r}")
    return errs


def check_run_object(run: Mapping[str, Any]) -> None:
    """Refuse a run object whose blocks disagree with its sealed profile. No-op when absent."""
    errs = coherence_errors(run)
    if errs:
        raise ScaleProfileError("scale_profile coherence: " + "; ".join(errs))


def apply_to_spec(spec: dict[str, Any], name: str, expected_learners: int,
                  placement: str = PLACEMENT_SPEC_HOSTS) -> dict[str, Any]:
    """Write the profile and every block it selects into a ceremony spec, in place.

    A value already present in the spec that disagrees with the profile is an error: under a
    profile nothing is chosen anywhere else.
    """
    block = derive(name, expected_learners, placement)
    want = selected_blocks(block)

    def _set(container: dict, key: str, value: Any, label: str) -> None:
        if key in container and container[key] is not None and container[key] != value:
            raise ScaleProfileError(
                f"{label} is already set to {container[key]!r}; the profile requires {value!r}"
            )
        container[key] = value

    spec[BLOCK_KEY] = block
    spec["max_nodes"] = want["max_nodes"]
    oa = spec.setdefault("open_admission", {})
    if not isinstance(oa, dict):
        raise ScaleProfileError("spec open_admission must be a map")
    oa["enabled"] = True
    oa["allow_zero_learners"] = True
    oa["max_nodes"] = want["max_nodes"]
    if isinstance(oa.get("class_limits"), dict):
        oa["class_limits"] = {k: want["max_nodes"] for k in oa["class_limits"]}
    _set(spec, "learner_tier", want["learner_tier"], "learner_tier")
    for _k in ("relay_tier_policy", "update_guards"):
        if want[_k] is None:
            spec.pop(_k, None)
        else:
            _set(spec, _k, want[_k], _k)
    lth = spec.get("legacy_trunk_home")
    if isinstance(lth, dict):
        for k, v in want["legacy_trunk_home"].items():
            if k == "n_homes":
                continue
            lth[k] = v
    cc = spec.get("canon_corpus")
    pol = cc.get("policy") if isinstance(cc, dict) and isinstance(cc.get("policy"), dict) else cc
    if isinstance(pol, dict):
        if want["canon_corpus"]["grant_shards"] > 1:
            pol["grant_shards"] = want["canon_corpus"]["grant_shards"]
        else:
            pol.pop("grant_shards", None)  # one shard is sealed by absence, as at base
        if want["canon_corpus"]["grant_runtime"] is None:
            pol.pop("grant_runtime", None)
        else:
            pol["grant_runtime"] = dict(want["canon_corpus"]["grant_runtime"])
    return spec


# ---------------------------------------------------------------------------
# Process environment under a sealed profile
# ---------------------------------------------------------------------------

# Exact allowlist of host-local environment variables (paths, ports, addresses,
# pinned trust/TLS material, process identities, and explicit operator logging switches).
# Matched by exact name ONLY — never by suffix wildcard — so behaviour switches such as
# MESH_HEAD_PUBLISH_FAST_PATH or MESH_TRUNK_*_FILE cannot slip past scrub_inherited.
ENV_ALLOW_NAMES: frozenset[str] = frozenset({
    # Binaries, directories, volumes, and local run-object / store paths
    "DYN_ETCD_BIN",
    "MESH_DYN_PXP2P",
    "PARALLAX_PXP2P",
    "PARALLAX_SCHEMA_PYTHON",
    "PARALLAX_SCHEMA_PYTHONPATH",
    "PARALLAX_BLOB_CACHE_DIR",
    "PARALLAX_VOLUME",
    "MESH_WORK_BIN",
    "MESH_BACKBONE_STORE",
    "MESH_CANON_CIDX_DIR",
    "MESH_CANON_ROOT",
    "MESH_CANON_STATE_DIR",
    "MESH_CANON_TLS_CA",
    "MESH_CUTLASS_DIR",
    "MESH_DYN_RUN_DIR",
    "MESH_DYN_ATTEST_RELEASE_DIR",      # where the operator placed the signed releases for this host's relay
    "MESH_START_LINE_DIR",
    "MESH_TRUNK_GENESIS_DIR",
    "MESH_TRUNK_SYNCER_STATE_DIR",
    "MESH_TRUNK_MIGRATED_STATE_DIR",
    "MESH_OPEN_ADMISSION_HWM_DIR",
    "MESH_TRUNK_RUN_OBJECT",
    "MESH_TRUNK_RUN_OBJECT_PATH",
    "MESH_OPEN_ADMISSION_RUN_OBJECT",
    "MESH_CANON_RUN_OBJECT",
    # Pinned trust roots, TLS credentials, and local node/service keys
    "MESH_CONTROL_SERVICE_PUBKEY_HEX",
    "MESH_CONTROL_PUBKEY_FILE",
    "MESH_TRUNK_CONTROL_PUBKEY_HEX",
    "MESH_TRUNK_CONTROL_PUBKEY_PATH",
    "MESH_ROOT_PUBKEY_HEX",
    "MESH_ROOT_PUBKEY_FILE",
    "MESH_ROOT_PUBKEY_PATH",
    "MESH_TRUST_ROOT_SHA256",
    "PARALLAX_TRUST_ROOT_SHA256",
    "MESH_DYN_CONTROL_KEY",
    "MESH_DYN_NAS_KEY_FILE",
    "MESH_CHECKPOINT_WAVE_SECRET_FILE",
    "MESH_SIGNER_CALLER_SEED_FILE",
    "MESH_TRUNK_HOME_KEY_FILE",
    "MESH_ETCD_TLS_CA",
    "MESH_ETCD_TLS_CERT",
    "MESH_ETCD_TLS_KEY",
    "MESH_GRPC_TLS_CA",
    "MESH_GRPC_TLS_CERT",
    "MESH_GRPC_TLS_KEY",
    "MESH_GRPC_TLS_RUN_GENESIS_ID",
    "MESH_GRPC_TLS_SERVER_NAME",
    "MESH_BACKBONE_DIAL_MAP",
    # Host-local network bindings, endpoints, run bindings, and role identity
    "MESH_DYN_BIND_HOST",
    "MESH_OPEN_ADMISSION_ETCD_ENDPOINTS",
    "MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID",
    "MESH_TRUNK_RUN_ID",
    "MESH_TRUNK_RUN_EPOCH",
    "MESH_FLEET_GENERATION",
    "MESH_CHECKPOINT_RELAY_ID",
    "MESH_TRUNK_RELAYS",
    "MESH_TRUNK_SELF_RELAY",
    "MESH_TRUNK_DIAL",
    "MESH_TRUNK_HOME_MAP",
    "MESH_TRUNK_SYNCER_ROSTER",
    "MESH_TRUNK_SYNCER_HOLDER_ID",
    "MESH_TRUNK_GENESIS_SHA256",
    "MESH_TRUNK_CONTROL_TOKEN",
    "MESH_TRUNK_STATUS_BIND",
    "MESH_TRUNK_STATUS_PORT",
    "MESH_TRUNK_VALIDATOR_URLS",
    "MESH_VALIDATOR_SIGNER_URLS",
    "MESH_NODE_ROLE",
    # Explicit diagnostic logging switches (never affect signed output or consensus)
    "MESH_HEAD_PUBLISH_LOG_ALL",
    "MESH_TRUNK_SYNCER_LOG_LEVEL",
})

ENV_ALLOW_PATTERNS: tuple[str, ...] = tuple(f"^{re.escape(name)}$" for name in sorted(ENV_ALLOW_NAMES))
_LOGGED_DROPPED_ENV: set[str] = set()

# The one variable every process on the shared proving host must carry (host rule, not behaviour
# of the run: it stops the training hosts' page-cache reclaim from running there).
ENV_HOST_RULE: dict[str, str] = {"MESH_HOST_MEMORY_RECLAIM": "0"}

GOVERNED_PREFIXES: tuple[str, ...] = ("MESH_", "RELAY_")


def is_governed(name: str) -> bool:
    return name.startswith(GOVERNED_PREFIXES)


def is_allow_listed(name: str) -> bool:
    return name in ENV_ALLOW_NAMES


def role_env(run: Mapping[str, Any], role: str) -> dict[str, str]:
    """Behaviour variables of one role, derived only from the sealed run object.

    Roles: relay, trunk_home. Other roles have none: they read the run object directly.
    """
    block = optional(run)
    if block is None:
        return {}
    if role == "relay":
        return {
            "MESH_DYN_MAX_CONCURRENCY": str(int(block["relay_request_slots"])),
            "MESH_SCALE_RELAY_SLOTS": "1",
            "MESH_DYN_JOIN_PREP_SLOTS": str(int(block["relay_join_prep_slots"])),
        }
    if role == "trunk_home":
        from mesh.control import trunk_authority as _ta

        return dict(_ta.sealed_scale_env(dict(run)))
    return {}


def shell_environment_errors(environ: Mapping[str, str]) -> list[str]:
    """Governed variables a launcher's own environment may not carry under a sealed profile."""
    bad = []
    for name in sorted(environ):
        if not is_governed(name):
            continue
        if name in ENV_HOST_RULE and str(environ[name]) == ENV_HOST_RULE[name]:
            continue
        if is_allow_listed(name):
            continue
        bad.append(f"{name}={environ[name]!r}")
    return bad


def scrub_inherited(environ: Mapping[str, str], *, log_dropped: bool = True) -> dict[str, str]:
    """Copy an environment without any governed variable except explicitly allow-listed names."""
    out = {}
    dropped: list[str] = []
    for name, value in environ.items():
        if is_governed(name) and not is_allow_listed(name) and name not in ENV_HOST_RULE:
            dropped.append(name)
            continue
        out[name] = value
    if dropped and log_dropped:
        newly = [n for n in sorted(set(dropped)) if n not in _LOGGED_DROPPED_ENV]
        if newly:
            _LOGGED_DROPPED_ENV.update(newly)
            logger.warning("scrub_inherited dropped unsealed governed env vars: %s", ", ".join(newly))
    return out


def classify_process_env(run: Mapping[str, Any], role: str, environ: Mapping[str, str],
                         launcher_constants: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Sort every governed variable of a process into its class.

    Classes: ``allow_listed`` (paths, ports, identities), ``host_rule``, ``sealed_derived`` (equal
    to ``role_env``), ``launcher_constant`` (set by the launcher's code to a fixed value, the same
    in every run; passed in by the launcher), and ``unexplained`` (anything else, or a derived or
    constant variable with a different value). A process with a non-empty ``unexplained`` list is
    not running from the sealed run object alone.
    """
    derived = role_env(run, role)
    consts = dict(launcher_constants or {})
    out: dict[str, Any] = {"allow_listed": [], "host_rule": {}, "sealed_derived": {}, "launcher_constant": {}, "unexplained": {}}
    for name in sorted(environ):
        if not is_governed(name):
            continue
        value = str(environ[name])
        if name in derived:
            if value == derived[name]:
                out["sealed_derived"][name] = value
            else:
                out["unexplained"][name] = {"value": value, "sealed_derived": derived[name]}
        elif name in ENV_HOST_RULE and value == ENV_HOST_RULE[name]:
            out["host_rule"][name] = value
        elif is_allow_listed(name):
            out["allow_listed"].append(name)
        elif name in consts and value == str(consts[name]):
            out["launcher_constant"][name] = value
        else:
            out["unexplained"][name] = {"value": value}
    for name, value in derived.items():
        if name not in environ:
            out["unexplained"][name] = {"value": None, "sealed_derived": value}
    return out


def enforce_process_env(run: Mapping[str, Any] | None, role: str, environ: Mapping[str, str]) -> None:
    """Called by a service at start: under a sealed profile its derived variables must match.

    No-op when the profile is absent.
    """
    if not is_sealed(run):
        return
    check_run_object(run)  # type: ignore[arg-type]
    derived = role_env(run, role)  # type: ignore[arg-type]
    bad = {k: {"env": environ.get(k), "sealed": v} for k, v in derived.items() if str(environ.get(k, "")) != v}
    if bad:
        raise ScaleProfileError(
            f"{role}: environment disagrees with the sealed scale profile: {json.dumps(bad, sort_keys=True)}"
        )


def sealed_relay_sizes(run: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """Return (request workers, request slots) from a sealed profile, or None when absent."""
    block = optional(run)
    if block is None:
        return None
    return int(block["relay_request_workers"]), int(block["relay_request_slots"])


def load_run_object_file(path: str, *, verify: bool = True) -> dict[str, Any] | None:
    """Decode and verify a signed run object file for start-time checks."""
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return None
    if verify:
        from mesh.control import production_policy as _PP

        return _PP.verify_and_enforce_run_object_file(p, where="scale_profile")
    from mesh.wire import cbor as _cbor, envelope as _env

    raw = p.read_bytes()
    try:
        body = _cbor.decode(_env.open_envelope(raw)["body"])
    except Exception:
        body = _cbor.decode(raw)
    return body if isinstance(body, dict) else None


# The 1,000-learner production scale profile (design ruling + REVIEW_relaycap.md fixes):
# 10 of 10 seeds passed at 1,024 learners on the sealed layout at 8cbd3b2c5
# (an unpublished measurement).
# Note: 1,536 learners on 12 relays failed twice (n1536_s101 and n1536_s101_r2); this profile is
# proven for 1,024 learners on 12 relays, NOT 1,536.
PRODUCTION_1K_PROFILE = "scale_1k_v2_w2_hs_qh_pm_rd_c7"


def build_scale_profile(
    name: str = PRODUCTION_1K_PROFILE,
    *,
    expected_learners: int = 1024,
    placement: str = PLACEMENT_SPEC_HOSTS,
) -> dict[str, Any]:
    """Build the derived scale profile and its selected run-object blocks."""
    block = derive(name, expected_learners, placement)
    sel = selected_blocks(block)
    return {"profile": str(name), "scale_profile": block, **sel}


def describe(name: str, expected_learners: int, placement: str = PLACEMENT_SPEC_HOSTS) -> dict[str, Any]:
    block = derive(name, expected_learners, placement)
    return {"scale_profile": block, "selects": selected_blocks(block), "sources": dict(SIZING_SOURCES),
            "relay_env": role_env({BLOCK_KEY: block}, "relay")}


def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m mesh.control.scale_profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="print the block, what it selects and the sources of each number")
    d.add_argument("--profile", default=PROFILE_SCALE_1K_V1)
    d.add_argument("--expected-learners", type=int, required=True)
    d.add_argument("--placement", default=PLACEMENT_SPEC_HOSTS, choices=PLACEMENTS)
    e = sub.add_parser("env", help="print the sealed-derived variables of one role from a run object file")
    e.add_argument("--run-object", required=True)
    e.add_argument("--role", required=True, choices=("relay", "trunk_home"))
    args = ap.parse_args(argv)
    if args.cmd == "describe":
        print(json.dumps(describe(args.profile, args.expected_learners, args.placement), indent=2, sort_keys=True, default=str))
        return 0
    run = load_run_object_file(args.run_object)
    if run is None:
        raise SystemExit(f"cannot read run object {args.run_object}")
    check_run_object(run)
    for k, v in sorted(role_env(run, args.role).items()):
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
