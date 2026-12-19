"""Trunk syncer package (`ops/a0/SYNCER_ALGORITHM_20260904.md` v6;
ownership in `ops/a0/SYNCER_BUILD_TRACKS_20260904.md`).

  wire        S1a  Envelope / LanePacket / Contributor / VersionRecord / Checkpoint (torch-free)
  admission   S1a  admit(), ThroughputClass, SeenLedger, RoundClock, Cohort (torch-free)
  syncer      S1a  TrunkSyncer, SyncerLoopConfig, SyncerEngine, replay (torch)
  merge / outer / publish / install   S1b
  learner / accum_align               S2

The torch-free relay imports only `wire` (and `admission`); the syncer
module is re-exported lazily so `import mesh.runtime.trunk_syncer.wire`
never loads torch.
"""
from __future__ import annotations

import importlib

from mesh.runtime.trunk_syncer.admission import (
    LANE_STAT_KEYS,
    REFUSAL_REASONS,
    CloseDecision,
    Cohort,
    RoundClock,
    SeenLedger,
    ThroughputClass,
    admit,
    binding_of,
    contributor_weight,
)
from mesh.runtime.trunk_syncer.wire import (
    ACCEPTED,
    CLASSES,
    CLS_AVG,
    CLS_RDA,
    KIND_NOOP,
    KIND_UPDATE,
    LANE_DEBT,
    LANE_FRESH,
    NOOP_REASONS,
    REASON_COHORT,
    REASON_HALT,
    REASON_QUORUM,
    REDUCTION,
    Checkpoint,
    Contributor,
    Envelope,
    LanePacket,
    VersionRecord,
    WireError,
    cid_of,
    rejected,
    rejection_reason,
    sort_contributors,
)

_LAZY = {
    "TrunkSyncer", "SyncerLoopConfig", "SyncerEngine", "SyncerTransport", "FragmentSyncState",
    "NotLeader", "SyncerError", "ReplayError", "DefaultControllerCodec", "replay", "restore_state",
    "cohort_from_record", "syncer_config_from_env", "csrc_lane_stats", "csrc_packet_identity",
    "default_code_version", "Lease", "lease_from_grant", "pub_digest", "default_controller",
    "decode_pub_bytes", "CHECKPOINT_PAYLOAD_NAMES", "default_holder", "base_record_stats",
    "RECORD_STAT_KEYS", "CLASS_STAT_KEYS", "LEASE_FILE", "POINTER_FILE", "CONFIG_FILE", "RECONFIGURABLE",
    "RUN_EPOCH_KEYS",
}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module("mesh.runtime.trunk_syncer.syncer"), name)
    raise AttributeError(name)


__all__ = [
    "ACCEPTED", "CLASSES", "CLS_AVG", "CLS_RDA", "KIND_NOOP", "KIND_UPDATE", "LANE_DEBT", "LANE_FRESH",
    "NOOP_REASONS", "REASON_COHORT", "REASON_HALT", "REASON_QUORUM", "REDUCTION",
    "Checkpoint", "Contributor", "Envelope", "LanePacket", "VersionRecord", "WireError",
    "cid_of", "rejected", "rejection_reason", "sort_contributors",
    "LANE_STAT_KEYS", "REFUSAL_REASONS", "CloseDecision", "Cohort", "RoundClock", "SeenLedger",
    "ThroughputClass", "admit", "binding_of", "contributor_weight",
    *sorted(_LAZY),
]
