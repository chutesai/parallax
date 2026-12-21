"""Durable storage for the backbone: content-addressed blobs + a tiny index.

Why not "just SQLite"
---------------------
The first cut put payloads in SQLite and that was the wrong tool. Our values
are megabyte-to-hundred-megabyte blobs with high churn, and SQLite is built
for small rows:

  * WAL writes every blob TWICE (log, then checkpoint into the main file).
  * DELETE does not reclaim space; reclaiming needs VACUUM, which locks the
    database and rewrites the whole file -- pathological for a mailbox that
    churns continuously.
  * All writes serialize on one writer while gRPC delivers from a 64-thread
    pool.

So payloads live on the filesystem, addressed by content, and SQLite keeps
only the index -- rows of a few dozen bytes, which is exactly what it is good
at, and where its transactions genuinely help.

Content addressing pays for itself twice
----------------------------------------
1. **Deduplication.** `send_state` fans the SAME artifact to every other
   composer. Addressed by content, a 23-way fanout stores ONE blob and 23
   index rows, not 23 copies of a multi-megabyte payload.
2. **Integrity.** The address IS the hash, so a read verifies itself. In a
   permissionless network a backbone can be faulty or hostile; a consumer
   that can check what it received does not have to trust the hop.

Blob collection is deferred; filesystem unlinks run without database locks.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from functools import wraps
from pathlib import Path
from mesh.runtime.backbone.fair_lock import FairRLock
from mesh.runtime.checkpoint_authority import fenced_authority_write
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import struct
import queue
import threading
import time
import zlib

logger = logging.getLogger(__name__)


ESCROW_RELEASE_DIGEST_SEP = "#digest="


class EvidenceStale(ValueError):
    """Adoption evidence verified before the CAS is below (or forks) the content
    floor / a durable head as of the CAS transaction itself."""


class EvidenceRebindRefused(ValueError):
    """A proposal of a digest whose bound adoption evidence names other candidate
    tuples: refused atomically (nothing written)."""


def is_reserved_head_key(key: str) -> bool:
    """Heads only the authority's CAS transaction writes (digest-bound evidence)."""
    text = str(key or "")
    return text.startswith("adoption_evidence:") and ":digest=" in text


def split_escrow_release_key(key: str) -> tuple[str, str]:
    """``ReleaseEscrow`` wire key -> (escrow key, bound digest). A digest-bound
    release (``<key>#digest=<assignment digest>``) deletes only a row whose
    binding names that digest; an old relay sees an unknown key and releases
    nothing (the pin is collected with the digest's burn)."""
    text = str(key or "")
    if ESCROW_RELEASE_DIGEST_SEP in text:
        base, _, digest = text.rpartition(ESCROW_RELEASE_DIGEST_SEP)
        return base, digest
    return text, ""


def provisional_head_source(key: str, record) -> tuple | None:
    """The SOURCE content (base, scale, checksum) a per-key promotion head
    relabels, or None for a non-expert head. A promotion head carries
    ``target_base = source base + 1`` and ``target_scale = source scale``
    (promotion.CanonicalSelection); records written since 2026-09-23 carry
    ``source_base``/``source_scale`` explicitly."""
    if not isinstance(record, dict) or ":" in str(key).split(".", 1)[0]:
        return None
    try:
        base = int(record["base_version"])
        scale = int(record["scale_version"])
        checksum = str(record["checksum"])
    except (KeyError, TypeError, ValueError):
        return None
    try:
        source_base = int(record.get("source_base", base - 1))
        source_scale = int(record.get("source_scale", scale))
    except (TypeError, ValueError):
        return None
    if source_base < 0 or not checksum:
        return None
    return (source_base, source_scale, checksum)

_MAIL_SCHEMA = """
CREATE TABLE IF NOT EXISTS mailbox (
    run_id      TEXT    NOT NULL,
    composer_id INTEGER NOT NULL,
    sequence    INTEGER NOT NULL,
    idem_key    TEXT,
    kind        TEXT,
    header      BLOB    NOT NULL,
    cid         TEXT    NOT NULL,
    nbytes      INTEGER NOT NULL,
    stored_at   REAL    NOT NULL,
    PRIMARY KEY (run_id, composer_id, sequence)
);
CREATE INDEX IF NOT EXISTS mailbox_idem ON mailbox (run_id, composer_id, idem_key);
CREATE INDEX IF NOT EXISTS mailbox_age  ON mailbox (stored_at);
CREATE INDEX IF NOT EXISTS mailbox_cid  ON mailbox (cid);

"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    run_id       TEXT    NOT NULL,
    round_key    TEXT    NOT NULL,
    dtype        TEXT    NOT NULL,
    cid          TEXT    NOT NULL,
    nbytes       INTEGER NOT NULL,
    weight       REAL    NOT NULL,
    contributors INTEGER NOT NULL,
    committed_at REAL    NOT NULL,
    arrived_at   REAL,
    included_digests BLOB,
    PRIMARY KEY (run_id, round_key)
);
CREATE INDEX IF NOT EXISTS rounds_age ON rounds (committed_at);
-- v32 note: arrived_at added; pre-v32 stores are migrated at open by
-- the guarded ALTER in _open (a NULL column addition is O(1)).
CREATE INDEX IF NOT EXISTS rounds_cid ON rounds (cid);
-- Live-csrda partial index (integration r2 NOTE): the budget enforcement
-- pass runs inline on every csrda put_round; without this it scanned the
-- 30-day terminal-marker rows too — a latency cliff that grows for a
-- month. The predicate matches the enforcement SELECT exactly.
-- v38: reasoned terminal markers ("terminal:<reason>") joined the
-- terminal set; the predicate (and both maintenance queries, which must
-- match it TEXTUALLY) exempts them so budget/TTL passes never rewrite a
-- safe-skip marker into a fatal 'expired'. Renamed v2 so pre-v38 stores
-- drop the stale-predicate index instead of silently not matching.
DROP INDEX IF EXISTS rounds_csrda_live;
CREATE INDEX IF NOT EXISTS rounds_csrda_live_v2
    ON rounds (committed_at)
    WHERE round_key LIKE 'csrda%'
      AND dtype NOT IN ('tombstone', 'expired', 'poison')
      AND dtype NOT LIKE 'terminal:%';

-- Per-box csrda progress (integration r2 #4): the max boundary each box
-- has CONTRIBUTED to, per (run, key-namespace+fragment group). The
-- retention anchor is the MIN over boxes — protection follows the
-- laggard, so a fast quorum cannot advance eviction past a registered
-- participant still within the protected span.
CREATE TABLE IF NOT EXISTS csrda_progress (
    run_id   TEXT    NOT NULL,
    grp      TEXT    NOT NULL,
    box_id   INTEGER NOT NULL,
    boundary INTEGER NOT NULL,
    PRIMARY KEY (run_id, grp, box_id)
);

-- B2 (b010 expiry-cascade fix): max boundary each box has APPLIED
-- (post confirm_applied), reported via batched ApplyAck. Contribution
-- progress alone let a stalled pure consumer's needed bytes expire —
-- retention now follows the laggard of BOTH tables.
-- B5: owner-assignment records. ONE relay (first of the sorted
-- backbone set) is the durable first-wins CAS authority; the UNIQUE
-- constraint on (run_id, prev_digest) IS the linearization point — two
-- same-predecessor proposals cannot both insert.
CREATE TABLE IF NOT EXISTS leases (
    run_id          TEXT NOT NULL,
    channel         TEXT NOT NULL,
    holder_composer INTEGER NOT NULL,
    holder_node     INTEGER NOT NULL,
    term            INTEGER NOT NULL,
    granted_at      REAL NOT NULL,
    expires_at      REAL NOT NULL,
    PRIMARY KEY (run_id, channel)
);
CREATE TABLE IF NOT EXISTS bundles (
    run_id       TEXT NOT NULL,
    channel      TEXT NOT NULL,
    version      INTEGER NOT NULL,
    term         INTEGER NOT NULL,
    cid          TEXT NOT NULL,
    checksum     TEXT NOT NULL,
    nbytes       INTEGER NOT NULL,
    published_at REAL NOT NULL,
    PRIMARY KEY (run_id, channel)
);
CREATE INDEX IF NOT EXISTS bundles_cid ON bundles (cid);
CREATE TABLE IF NOT EXISTS owner_assignments (
    run_id      TEXT NOT NULL,
    digest      TEXT NOT NULL,
    prev_digest TEXT NOT NULL,
    revision    INTEGER NOT NULL,
    status      TEXT NOT NULL,   -- 'pending' | 'active' | 'superseded'
    json        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (run_id, digest),
    UNIQUE (run_id, prev_digest)
);

-- B5 step 8: durable per-key promotion heads at the assignment
-- authority. record_json binds (assignment_digest, writer_term, base,
-- scale, checksum, cid, watermark, master_digest); writes are term-
-- monotonic per key. Deliberately NOT purged with stale generations —
-- failover history, like owner_assignments (R-track).
CREATE TABLE IF NOT EXISTS promotion_heads (
    run_id      TEXT NOT NULL,
    key         TEXT NOT NULL,
    writer_term INTEGER NOT NULL,
    record_json TEXT NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (run_id, key)
);

-- B5 step 7: escrowed promotion keyframes. NON-TTL and GC-rooted: the
-- blob liveness check consults this table, so an escrowed cid can never
-- be collected until the row is explicitly released (post-activation
-- cleanup or pre-CAS abort).
CREATE TABLE IF NOT EXISTS promotion_escrow (
    run_id       TEXT NOT NULL,
    key          TEXT NOT NULL,
    cid          TEXT NOT NULL,
    binding_json TEXT NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (run_id, key)
);

CREATE INDEX IF NOT EXISTS promotion_escrow_cid ON promotion_escrow (cid);

-- B5 higher-term retry: a PENDING that failed AFTER its CAS and was
-- superseded by the retry's proposal is BURNED — it never activated, so
-- the per-key promotion heads and escrow rows it persisted describe
-- content nobody runs. They are purged at supersede time and the digest
-- is remembered so a late/replayed head under it is never consulted by
-- the adoption-evidence check again.
CREATE TABLE IF NOT EXISTS promotion_burned (
    run_id        TEXT NOT NULL,
    digest        TEXT NOT NULL,
    superseded_by TEXT NOT NULL,
    created_at    REAL NOT NULL,
    PRIMARY KEY (run_id, digest)
);

-- B5 committed content floor (2026-09-23 slot-13 incident): the verified
-- SOURCE content (base, scale, checksum) per expert key of every adoption
-- the authority accepted -- the evidence candidate tuples at CAS time and
-- the source tuple of every provisional promotion head a burn purges.
-- Monotonic per key (a higher (base, scale) replaces). The adoption-evidence
-- check consults it as a source like a durable head, so excluding a failed
-- PENDING's provisional (relabelled) heads never lowers the content floor.
CREATE TABLE IF NOT EXISTS promotion_content_floor (
    run_id        TEXT NOT NULL,
    key           TEXT NOT NULL,
    base_version  INTEGER NOT NULL,
    scale_version INTEGER NOT NULL,
    checksum      TEXT NOT NULL,
    source        TEXT NOT NULL,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (run_id, key)
);

-- B5 withdrawal (2026-09-12): a burned PENDING whose adopter abandoned it
-- (promotion_retry directive) and for which no replacement adopter exists
-- is WITHDRAWN by the coordinator/operator through ProposeAssignment
-- (candidate_json = assignment_withdraw:1). The row is superseded without
-- activation and burned like a retry-superseded one; this table is the
-- audit trail (who withdrew what, on which directive).
CREATE TABLE IF NOT EXISTS assignment_withdrawals (
    run_id         TEXT NOT NULL,
    digest         TEXT NOT NULL,
    slot           INTEGER NOT NULL,
    adopter        INTEGER NOT NULL,
    term_floor     INTEGER NOT NULL,
    directive_json TEXT NOT NULL,
    record_json    TEXT NOT NULL DEFAULT '',
    ancestors_json TEXT NOT NULL DEFAULT '[]',   -- superseded chain rows deleted with it (digest + json)
    reason         TEXT NOT NULL,
    requested_by   TEXT NOT NULL,
    created_at     REAL NOT NULL,
    PRIMARY KEY (run_id, digest)
);

-- B5 activation: composers RETIRED by a committed promotion. A zombie
-- old owner's Register is NACKed and ordinary contact never heals it
-- back into expected sets (state fences alone left its csrda offers
-- counting). Durable so a relay restart cannot resurrect it.
-- RC7 (b129 2026-09-23): the departure VERDICT is judged once, at retirement
-- time, and persisted with the row (``verdict`` cooperative | noncooperative |
-- evicted; ``node`` = the departing holder, ``term`` = the block's new writer
-- term). The lane fences derive from this verdict ALONE: a later, unrelated
-- drain head of the same block can never unfence a dead holder again. A
-- ``cooperative`` row (a drained handoff) is positive evidence only: it is not
-- a retirement (Register and the fences ignore it) and a later non-cooperative
-- departure of the same composer upgrades it; a non-cooperative row never
-- changes.
CREATE TABLE IF NOT EXISTS retired_members (
    run_id      TEXT NOT NULL,
    composer_id INTEGER NOT NULL,
    reason      TEXT NOT NULL,
    created_at  REAL NOT NULL,
    verdict     TEXT NOT NULL DEFAULT 'noncooperative',
    node        INTEGER NOT NULL DEFAULT -1,
    term        INTEGER NOT NULL DEFAULT -1,
    PRIMARY KEY (run_id, composer_id)
);

-- Deferred retirement (2026-09-12, Review round 4 #4): the OUTGOING composers of
-- a block whose ``holder_drained`` lookup FAILED at activation time (a mirror
-- could not reach the authority) are retired on a later pass, judged against
-- the parent/term they had THEN (a block that moved again meanwhile is still
-- judged against the handoff it drained from). Durable so a relay restart
-- re-evaluates instead of forgetting them (server._retry_deferred_retirements).
-- Keyed by the unit's full identity (block, parent node, new term): a node that
-- held the block twice (A -> B -> A -> C) leaves two units that must never
-- overwrite each other (the older term would exempt the later departure).
CREATE TABLE IF NOT EXISTS retire_deferred (
    run_id      TEXT NOT NULL,
    block       INTEGER NOT NULL,
    parent_node INTEGER NOT NULL,
    new_term    INTEGER NOT NULL,
    cids_json   TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (run_id, block, parent_node, new_term)
);

-- B2: the immutable locator of an expired round's ORIGINAL bytes.
-- Expiry frees the blob but must never lose the hash — exact-byte
-- read-repair from a peer validates against this and rehydrates.
CREATE TABLE IF NOT EXISTS expired_round_cids (
    run_id    TEXT NOT NULL,
    round_key TEXT NOT NULL,
    orig_cid  TEXT NOT NULL,
    PRIMARY KEY (run_id, round_key)
);

CREATE TABLE IF NOT EXISTS csrda_apply_progress (
    run_id   TEXT    NOT NULL,
    grp      TEXT    NOT NULL,
    box_id   INTEGER NOT NULL,
    boundary INTEGER NOT NULL,
    PRIMARY KEY (run_id, grp, box_id)
);

CREATE TABLE IF NOT EXISTS members (
    run_id      TEXT    NOT NULL,
    composer_id INTEGER NOT NULL,
    node_id     INTEGER NOT NULL,
    weight      REAL    NOT NULL,
    region      TEXT    NOT NULL,
    world_size  INTEGER NOT NULL,
    last_seen   REAL    NOT NULL,
    PRIMARY KEY (run_id, composer_id)
);

-- Pack-free learner hydration (HYDRATION_DESIGN.md): the LATEST owner
-- KEYFRAME per (run, expert wire key), plus the key's live VERSION TAIL.
-- Head fields (cid/base_version/...) are captured passively from state
-- fan-out ingest of keyframes and refreshed by direct owner
-- PutKeyframeHead publishes; tail fields advance on EVERY state artifact
-- including patches, so "head is behind the live chain" is directly
-- observable -- coverage alone never proves freshness (Review hydration
-- review #1). The blob is the FULL ExpertStateArtifact frame,
-- byte-identical to what the state lane fans out, so a joiner installs
-- it through the exact join-pack v2 decode/install path. Rows are blob
-- GC ROOTS (like promotion_escrow): a head's frame stays fetchable
-- until the head is superseded or the run is purged. Updates are
-- (epoch, writer_term, version)-monotonic per key -- a zombie old owner
-- can never regress a head. cid='' = tail-only row (no keyframe seen).
CREATE TABLE IF NOT EXISTS store_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS keyframe_heads (
    run_id           TEXT    NOT NULL,
    wire_key         TEXT    NOT NULL,
    membership_epoch INTEGER NOT NULL,
    base_version     INTEGER NOT NULL,
    scale_version    INTEGER NOT NULL,
    writer_term      INTEGER NOT NULL,
    state_checksum   TEXT    NOT NULL,
    cid              TEXT    NOT NULL,
    nbytes           INTEGER NOT NULL,
    source_step      INTEGER NOT NULL,
    updated_at       REAL    NOT NULL,
    tail_epoch       INTEGER NOT NULL,
    tail_term        INTEGER NOT NULL,
    tail_version     INTEGER NOT NULL,
    tail_checksum    TEXT    NOT NULL,
    tail_updated_at  REAL    NOT NULL,
    lineage_epoch    INTEGER NOT NULL DEFAULT 0,
    tail_lineage     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, wire_key)
);
CREATE INDEX IF NOT EXISTS keyframe_heads_cid ON keyframe_heads (cid);


CREATE TABLE IF NOT EXISTS rap_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rap_consensus (
    run_id       TEXT    NOT NULL,
    generation   TEXT    NOT NULL,
    plane        TEXT    NOT NULL,
    term         INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    parent_sha   TEXT    NOT NULL,
    sha          TEXT    NOT NULL,
    artifact     TEXT    NOT NULL,
    cid          TEXT,
    nbytes       INTEGER NOT NULL,
    committed_at REAL    NOT NULL,
    PRIMARY KEY (run_id, generation, plane, term, seq)
);
CREATE INDEX IF NOT EXISTS rap_consensus_head
    ON rap_consensus (run_id, generation, plane, term DESC, seq DESC);

CREATE INDEX IF NOT EXISTS rap_consensus_cid ON rap_consensus (cid);

-- Canonical trunk chain (M0, NEXT_RUN_CONTRACT 2026-09-04 sections 1 and
-- 10; relay side in trunk_chain.py). ONE record per (run, fragment, seq):
-- the PRIMARY KEY is the exactly-once linearization point -- a second
-- append at the same seq cannot insert. record_json is the record's
-- canonical JSON (mesh.runtime.canonical_root.ChainRecord.to_dict) and
-- record_hash its content hash; delta_cid is the UPDATE's canonical delta
-- blob (a GC root: see _collect_blobs). trunk_root holds the CURRENT
-- GlobalRoot per run plus the authority term and the durable halted flag;
-- it is written in the SAME transaction as the record that advanced it.
CREATE TABLE IF NOT EXISTS trunk_records (
    run_id       TEXT    NOT NULL,
    fragment_id  INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    kind         TEXT    NOT NULL,
    record_hash  TEXT    NOT NULL,
    record_json  TEXT    NOT NULL,
    delta_cid    TEXT    NOT NULL DEFAULT '',
    appended_at  REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, seq)
);
CREATE INDEX IF NOT EXISTS trunk_records_cid ON trunk_records (delta_cid);

CREATE TABLE IF NOT EXISTS trunk_root (
    run_id     TEXT    NOT NULL PRIMARY KEY,
    root_json  TEXT    NOT NULL,
    root_hash  TEXT    NOT NULL,
    term       INTEGER NOT NULL,
    halted     INTEGER NOT NULL DEFAULT 0,
    updated_at REAL    NOT NULL
);

-- CID-addressed trunk payloads other than round deltas: the absolute
-- fragment snapshots the canonical-state holder hands the relay (catch-up
-- = absolute snapshot + suffix replay; the relay never composes deltas).
-- The bytes are written under their CID FIRST, then this row names them:
-- a GC root (see _collect_blobs), run-scoped (purge_run).
CREATE TABLE IF NOT EXISTS trunk_blobs (
    run_id    TEXT    NOT NULL,
    cid       TEXT    NOT NULL,
    kind      TEXT    NOT NULL,
    nbytes    INTEGER NOT NULL,
    label     TEXT    NOT NULL DEFAULT '',
    stored_at REAL    NOT NULL,
    PRIMARY KEY (run_id, cid)
);
CREATE INDEX IF NOT EXISTS trunk_blobs_cid ON trunk_blobs (cid);

-- Trunk HOMES (S3, trunk_home.py; SYNCER_ALGORITHM_20260904 sections 2,
-- 4.3, 6, 7, 15.1). Every fragment has ONE home relay; the home retains the
-- learners' envelopes (packets under CID, one row per (node, incarnation,
-- fragment, version): a box that hydrates mid-version bumps its incarnation
-- and MUST be able to resubmit; one admitted offer per (member, fragment,
-- version) is admission's rule, not the relay's) until the syncer's
-- retain_until covers them, and commits the
-- syncer's version records in the documented order: blob + packets durable
-- and verified -> record row fsync'd UNCOMMITTED -> head swap + committed
-- flag in ONE transaction. Mirrors install committed records/blobs/
-- absolutes pulled through from the home. All CID columns are GC roots
-- (_collect_blobs); every table is run-scoped (purge_run).
CREATE TABLE IF NOT EXISTS trunk_envelopes (
    run_id        TEXT    NOT NULL,
    fragment_id   INTEGER NOT NULL,
    seq           INTEGER NOT NULL,   -- per (run, fragment) home sequence (never reused)
    version       INTEGER NOT NULL,   -- the Pub version the box held (EXACT)
    node_id       INTEGER NOT NULL,
    incarnation   INTEGER NOT NULL,
    offer_id      TEXT    NOT NULL,
    term          INTEGER NOT NULL,
    envelope_json TEXT    NOT NULL,   -- Envelope as canonical JSON
    packets_json  TEXT    NOT NULL,   -- [{cls, kind, cid, nbytes}] in stream order
    nbytes        INTEGER NOT NULL,
    received_at   REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, seq)
);
-- Generation-aware uniqueness is created by the transactional migration
-- below, after legacy tables have acquired fragment_generation.
CREATE UNIQUE INDEX IF NOT EXISTS trunk_envelopes_offer
    ON trunk_envelopes (run_id, offer_id);
CREATE INDEX IF NOT EXISTS trunk_envelopes_seq ON trunk_envelopes (run_id, seq);
-- ONE run-global envelope sequence (row fragment_id = -1): a syncer resumes
-- from one scalar cursor over all its home fragments and a pull page is
-- globally ordered, so no fragment's rows can hide behind another's.
CREATE TABLE IF NOT EXISTS trunk_env_cursors (
    run_id      TEXT    NOT NULL,
    fragment_id INTEGER NOT NULL,
    next_seq    INTEGER NOT NULL,     -- survives retention: seq never restarts
    PRIMARY KEY (run_id, fragment_id)
);
CREATE TABLE IF NOT EXISTS trunk_packets (
    run_id      TEXT    NOT NULL,
    fragment_id INTEGER NOT NULL,
    seq         INTEGER NOT NULL,
    cid         TEXT    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, seq, cid)
);
CREATE INDEX IF NOT EXISTS trunk_packets_cid ON trunk_packets (cid);
CREATE TABLE IF NOT EXISTS trunk_home_maps (
    run_id TEXT NOT NULL, run_epoch INTEGER NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY (run_id, run_epoch)
);
CREATE TABLE IF NOT EXISTS trunk_versions (
    run_id        TEXT    NOT NULL,
    fragment_id   INTEGER NOT NULL,
    version       INTEGER NOT NULL,
    term          INTEGER NOT NULL,
    kind          TEXT    NOT NULL,   -- UPDATE | NOOP
    digest        TEXT    NOT NULL,
    prev_digest   TEXT    NOT NULL,
    blob_cid      TEXT    NOT NULL DEFAULT '',
    blob_bytes    INTEGER NOT NULL DEFAULT 0,
    blob_retained INTEGER NOT NULL DEFAULT 1,   -- 0 once KEEP_BLOBS evicted the bytes
    record_json   TEXT    NOT NULL,
    record_hash   TEXT    NOT NULL,
    committed     INTEGER NOT NULL DEFAULT 0,   -- served only when 1
    appended_at   REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, version)
);
CREATE INDEX IF NOT EXISTS trunk_versions_cid ON trunk_versions (blob_cid);
CREATE TABLE IF NOT EXISTS trunk_heads (
    run_id       TEXT    NOT NULL,
    fragment_id  INTEGER NOT NULL,
    version      INTEGER NOT NULL,
    digest       TEXT    NOT NULL,
    term         INTEGER NOT NULL,
    retain_until INTEGER NOT NULL DEFAULT 0,   -- envelopes with version < this are collected
    sealed       INTEGER NOT NULL DEFAULT 0,   -- FINAL record committed: no envelope, no record after it
    updated_at   REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id)
);
CREATE TABLE IF NOT EXISTS trunk_absolutes (
    run_id      TEXT    NOT NULL,
    fragment_id INTEGER NOT NULL,
    version     INTEGER NOT NULL,
    digest      TEXT    NOT NULL,
    cid         TEXT    NOT NULL,
    term        INTEGER NOT NULL,
    nbytes      INTEGER NOT NULL,
    stored_at   REAL    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, version)
);
CREATE INDEX IF NOT EXISTS trunk_absolutes_cid ON trunk_absolutes (cid);
CREATE TABLE IF NOT EXISTS trunk_checkpoints (
    run_id          TEXT    NOT NULL,
    fragment_id     INTEGER NOT NULL,
    version         INTEGER NOT NULL,
    term            INTEGER NOT NULL,
    checkpoint_json TEXT    NOT NULL,
    payloads_json   TEXT    NOT NULL,   -- [{name, cid, nbytes}]
    replicas        INTEGER NOT NULL DEFAULT 0,   -- peer relays that acknowledged the copy
    stored_at       REAL    NOT NULL,
    -- The writing home's signed statement over this row and its payload ids
    -- (the x-mesh-trunk-home-content-auth value of its put), kept so a home
    -- that reads the checkpoint back can verify who wrote it. '' = none.
    content_auth    TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, fragment_id, version)
);
-- The home's term lease (one per run per home): opaque token, minted by
-- TrunkLease only; every publication carries (holder, term, token) and
-- the commit CAS checks them, unexpired, in the head-swap transaction.
CREATE TABLE IF NOT EXISTS trunk_leases (
    run_id     TEXT    NOT NULL PRIMARY KEY,
    holder_id  INTEGER NOT NULL,
    term       INTEGER NOT NULL,
    token      TEXT    NOT NULL,
    granted_at REAL    NOT NULL,
    expires_at REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS trunk_checkpoint_cids (
    run_id      TEXT    NOT NULL,
    fragment_id INTEGER NOT NULL,
    version     INTEGER NOT NULL,
    cid         TEXT    NOT NULL,
    PRIMARY KEY (run_id, fragment_id, version, cid)
);
CREATE INDEX IF NOT EXISTS trunk_checkpoint_cids_cid ON trunk_checkpoint_cids (cid);
"""

# Expert Version Log index: its OWN sqlite file + connection (see
# BackboneStore.__init__): the log writer's explicit BEGIN must never collide
# with a mailbox/round transaction on the shared connection, and its group
# commits must never queue behind mailbox fsyncs.
_EVL_SCHEMA = """
-- Expert Version Log (EXPERT_VERSION_LOG.md section 3.1): the relay's
-- per-run append log of owner state artifacts (one row per unique
-- publication, blob = the COMPLETE MEXP1 frame), the relay's own
-- absolute snapshots per key (retention anchors; a keyframe row's own
-- cid doubles as its snapshot), and the consolidated-patch cache
-- (have -> tail, keyed by the consumer's (version, checksum)). All
-- three tables are blob GC ROOTS behind MESH_BACKBONE_EVL=1 and are
-- generation-scoped (purged with the run). `applied` = processed by
-- the replica-bank applier (installed, or dropped as stale); an
-- unapplied row is either queued or parked behind a version gap.
CREATE TABLE IF NOT EXISTS expert_log (
    lsn              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           TEXT    NOT NULL,
    wire_key         TEXT    NOT NULL,
    kind             TEXT    NOT NULL,
    base_version     INTEGER NOT NULL,
    new_version      INTEGER NOT NULL,
    base_checksum    TEXT    NOT NULL,
    new_checksum     TEXT    NOT NULL,
    writer_term      INTEGER NOT NULL,
    membership_epoch INTEGER NOT NULL,
    update_id        TEXT    NOT NULL,
    cid              TEXT    NOT NULL,
    nbytes           INTEGER NOT NULL,
    stored_at        REAL    NOT NULL,
    applied          INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS expert_log_key
    ON expert_log (run_id, wire_key, new_version);
CREATE INDEX IF NOT EXISTS expert_log_cid ON expert_log (cid);
CREATE INDEX IF NOT EXISTS expert_log_uid
    ON expert_log (run_id, wire_key, new_version, update_id);

CREATE TABLE IF NOT EXISTS expert_snapshots (
    run_id     TEXT    NOT NULL,
    wire_key   TEXT    NOT NULL,
    version    INTEGER NOT NULL,
    checksum   TEXT    NOT NULL,
    cid        TEXT    NOT NULL,
    nbytes     INTEGER NOT NULL,
    created_at REAL    NOT NULL,
    PRIMARY KEY (run_id, wire_key, version)
);
CREATE INDEX IF NOT EXISTS expert_snapshots_cid ON expert_snapshots (cid);

CREATE TABLE IF NOT EXISTS evl_cursor (
    run_id TEXT NOT NULL,
    worker INTEGER NOT NULL,
    lsn    INTEGER NOT NULL,
    PRIMARY KEY (run_id, worker)
);
CREATE TABLE IF NOT EXISTS evl_cache (
    run_id        TEXT    NOT NULL,
    wire_key      TEXT    NOT NULL,
    from_version  INTEGER NOT NULL,
    from_checksum TEXT    NOT NULL,
    to_version    INTEGER NOT NULL,
    cid           TEXT    NOT NULL,
    nbytes        INTEGER NOT NULL,
    created_at    REAL    NOT NULL,
    PRIMARY KEY (run_id, wire_key, from_version, from_checksum, to_version)
);
CREATE INDEX IF NOT EXISTS evl_cache_cid ON evl_cache (cid);
CREATE TABLE IF NOT EXISTS evl_quarantine (
    run_id         TEXT    NOT NULL,
    lsn            INTEGER NOT NULL,
    wire_key       TEXT    NOT NULL,
    kind           TEXT    NOT NULL,
    base_version   INTEGER NOT NULL,
    new_version    INTEGER NOT NULL,
    cid            TEXT    NOT NULL,
    reason         TEXT    NOT NULL,
    error          TEXT    NOT NULL,
    quarantined_at REAL    NOT NULL,
    retry_count    INTEGER NOT NULL DEFAULT 0,
    last_retry_at  REAL    NOT NULL DEFAULT 0.0,
    PRIMARY KEY (run_id, lsn)
);
CREATE INDEX IF NOT EXISTS evl_quarantine_key ON evl_quarantine (run_id, wire_key);
CREATE TABLE IF NOT EXISTS evl_writer_stmt (
    run_id      TEXT    NOT NULL,
    wire_key    TEXT    NOT NULL,
    new_version INTEGER NOT NULL,
    checksum    TEXT    NOT NULL,
    stmt        BLOB    NOT NULL,
    map_sha     TEXT    NOT NULL,
    PRIMARY KEY (run_id, wire_key, new_version, checksum)
);
CREATE TABLE IF NOT EXISTS evl_owner_map (
    run_id TEXT NOT NULL,
    sha    TEXT NOT NULL,
    raw    BLOB NOT NULL,
    PRIMARY KEY (run_id, sha)
);
"""



class TrunkAppendConflict(RuntimeError):
    """A trunk record at this (run, fragment, seq) is already durable. The
    caller's append LOST: it must reload the standing record, never
    publish its own."""


class CorruptBlob(RuntimeError):
    """A blob's bytes do not match the address it was stored under."""


def evl_partition(wire_key, workers) -> int:
    """EVL applier worker owning ``wire_key``: crc32 % workers. Shared by
    ExpertVersionLog and the store's ``evl_part`` SQL function."""
    return zlib.crc32(str(wire_key).encode()) % max(1, int(workers))


def _blob_mutation(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._mutation_lock:
            return method(self, *args, **kwargs)
    return locked


class BlobStore:
    """Content-addressed files. Write once, read many, unlink to reclaim."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.metrics: dict[str, float] = {}
        # Serializes unlink/detach/dispose (and the blob collector's
        # reference check + detach). put never takes it (see put).
        self._mutation_lock = threading.RLock()
        # put's publish (exists + rename), the byte accounting, the pins
        # and detach's pin check + rename; never held across a write, an
        # fsync or a database query.
        self._publish_lock = threading.Lock()
        # cid -> holders between put and the commit of the row naming it
        # (``hold``): detach refuses a pinned cid, so a collect can never
        # retire bytes a caller is about to reference.
        self._pins: dict[str, int] = {}
        self._bytes = 0
        # One startup walk seeds accounting and finishes interrupted retirement.
        for directory, _, files in os.walk(self.root):
            for name in files:
                path = os.path.join(directory, name)
                if ".retired." in name or name.endswith(".tmp"):
                    os.unlink(path)
                else:
                    self._bytes += os.path.getsize(path)

    @staticmethod
    def cid_of(payload: bytes) -> str:
        return "b2:" + hashlib.blake2b(payload, digest_size=32).hexdigest()

    @staticmethod
    def blob_relpath(cid: str) -> str:
        # Two levels of fan-out: a single directory with a million entries is
        # slow to list and slow to unlink from on most filesystems.
        digest = cid.split(":", 1)[-1]
        return os.path.join(digest[:2], digest[2:4], digest)

    def _path(self, cid: str) -> str:
        return os.path.join(self.root, self.blob_relpath(cid))

    def put(self, payload: bytes, *, durable: bool = False) -> str:
        """Store and return the content address. Idempotent by construction.

        ``durable=True`` fsyncs the file before the rename and the directory
        after it (trunk homes, S3: a version blob / envelope packet must be
        on disk BEFORE the index row that names it is committed, so a crash
        between the two leaves an orphan blob, never a row without bytes).

        Never takes the mutation lock (b134 relay_d: ~150 mailbox writers
        queued on it behind planners' multi-MB writes and the blob
        collector, which holds it across its sqlite reference check). The
        bytes go to a tmp name private to this thread, outside every lock;
        only the publish (exists check + rename + byte accounting) takes
        the small publish lock, which nothing holds across other work. A
        collector detach racing the publish is the same put-vs-collect race
        every caller already restores after (its row is not committed yet).
        """
        cid = self.cid_of(payload)
        path = self._path(cid)
        if os.path.exists(path):
            # Same content already here -- the 23-way state fanout lands
            # here 22 times out of 23 and costs nothing.
            self._record_dedup_hit()
            return cid
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # tmp + rename: a reader must never observe a partially written blob,
        # and rename is atomic within a filesystem.
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as handle:
            handle.write(payload)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        with self._publish_lock:
            published = not os.path.exists(path)
            if published:
                os.replace(tmp, path)
                self._bytes += len(payload)
                if durable:
                    self.metrics["blob_durable_writes"] = (
                        self.metrics.get("blob_durable_writes", 0.0) + 1.0
                    )
                self.metrics["blob_writes"] = self.metrics.get("blob_writes", 0.0) + 1.0
                self.metrics["blob_bytes"] = (
                    self.metrics.get("blob_bytes", 0.0) + float(len(payload))
                )
        if not published:
            # A concurrent writer of the same bytes published first.
            os.unlink(tmp)
            self._record_dedup_hit()
            return cid
        if durable:
            try:
                dfd = os.open(os.path.dirname(path), os.O_RDONLY)
            except OSError:
                dfd = -1
            if dfd >= 0:
                try:
                    os.fsync(dfd)
                except OSError:
                    pass
                finally:
                    os.close(dfd)
        return cid

    # detach() result for a cid a caller holds (see ``hold``).
    PINNED = "pinned"

    @contextmanager
    def hold(self, payload: bytes, *, durable: bool = False):
        """``put`` whose bytes cannot be collected until the block exits.

        Wrap put + the commit of the row that names the cid: a concurrent
        collect that finds no reference yet (the row is not committed)
        cannot detach a pinned cid, and a detach that ran BEFORE the pin
        leaves the path missing, so this put republishes it. Callers that
        restore missing bytes under their own db lock (put_mail, EVL,
        keyframe heads, rounds) do not need it."""
        cid = self.cid_of(payload)
        with self._publish_lock:
            self._pins[cid] = self._pins.get(cid, 0) + 1
        try:
            yield self.put(payload, durable=durable)
        finally:
            with self._publish_lock:
                left = self._pins.get(cid, 0) - 1
                if left > 0:
                    self._pins[cid] = left
                else:
                    self._pins.pop(cid, None)

    @contextmanager
    def hold_cid(self, cid: str):
        """Pin an already-stored ``cid`` so blob GC cannot detach it until exit."""
        cid = str(cid)
        with self._publish_lock:
            self._pins[cid] = self._pins.get(cid, 0) + 1
        try:
            yield cid
        finally:
            with self._publish_lock:
                left = self._pins.get(cid, 0) - 1
                if left > 0:
                    self._pins[cid] = left
                else:
                    self._pins.pop(cid, None)

    def open_stream_writer(
        self,
        *,
        expected_cid: str | None = None,
        expected_nbytes: int | None = None,
        max_bytes: int | None = None,
        durable: bool = False,
    ) -> "_BlobStreamWriter":
        """Open a streaming writer that hashes chunks incrementally to a temp file
        and atomically publishes into ``BlobStore`` without buffering the full blob in RAM.
        """
        return _BlobStreamWriter(
            self,
            expected_cid=expected_cid,
            expected_nbytes=expected_nbytes,
            max_bytes=max_bytes,
            durable=durable,
        )

    def iter_chunks(
        self, cid: str, *, chunk_size: int = 1 << 20, verify: bool = True
    ):
        """Stream a blob from disk in ``chunk_size`` slices while verifying blake2b."""
        path = self._path(cid)
        step = max(4096, int(chunk_size))
        hasher = hashlib.blake2b(digest_size=32) if verify else None
        yielded = False
        with open(path, "rb") as handle:
            while True:
                piece = handle.read(step)
                if not piece:
                    break
                if hasher is not None:
                    hasher.update(piece)
                yielded = True
                yield piece
        if hasher is not None and ("b2:" + hasher.hexdigest()) != cid:
            self.metrics["blob_corrupt"] = (
                self.metrics.get("blob_corrupt", 0.0) + 1.0
            )
            raise CorruptBlob(f"blob {cid} failed verification on streaming read")
        if not yielded:
            yield b""

    def size_of(self, cid: str) -> int:
        return os.path.getsize(self._path(cid))

    def _record_dedup_hit(self) -> None:
        with self._publish_lock:
            self.metrics["blob_dedup_hits"] = (
                self.metrics.get("blob_dedup_hits", 0.0) + 1.0
            )

    def _account_unlink(self, size: int) -> None:
        with self._publish_lock:
            self._bytes -= size
            self.metrics["blob_unlinks"] = (
                self.metrics.get("blob_unlinks", 0.0) + 1.0
            )

    def get(self, cid: str, *, verify: bool = True) -> bytes:
        with open(self._path(cid), "rb") as handle:
            payload = handle.read()
        if verify and self.cid_of(payload) != cid:
            # Silent corruption would propagate a wrong tensor into training
            # with nothing raising. Fail loudly instead.
            self.metrics["blob_corrupt"] = (
                self.metrics.get("blob_corrupt", 0.0) + 1.0
            )
            raise CorruptBlob(f"blob {cid} failed verification on read")
        return payload

    def has(self, cid: str) -> bool:
        return os.path.exists(self._path(cid))

    @_blob_mutation
    def unlink(self, cid: str) -> bool:
        try:
            size = os.path.getsize(self._path(cid))
            os.unlink(self._path(cid))
            self._account_unlink(size)
            return True
        except FileNotFoundError:
            return False

    @_blob_mutation
    def detach(self, cid: str) -> str | None:
        """Atomically retire a path; caller protects index references.

        Disposal of the renamed inode happens without any index lock.
        A racing dedup writer sees a missing canonical path and restores it.
        Returns ``PINNED`` (and retires nothing) while a ``hold`` is open.
        """
        path = self._path(cid)
        with self._publish_lock:
            if cid in self._pins:
                return self.PINNED
            try:
                retired = path + f".retired.{time.monotonic_ns()}"
                os.replace(path, retired)
                # Retired bytes remain counted until actual disposal.
                return retired
            except FileNotFoundError:
                return None

    @_blob_mutation
    def dispose(self, path: str) -> bool:
        try:
            size = os.path.getsize(path)
            os.unlink(path)
            self._account_unlink(size)
            return True
        except FileNotFoundError:
            return False

    def size_bytes(self) -> int:
        with self._publish_lock:
            return self._bytes


# Digit fields BOUNDED (1..9 digits): the minted keys carry small ints, and
# an unbounded \d+ let a hostile 5,000-digit "boundary" raise ValueError
# inside int() and ABORT the whole enforcement pass — with the malformed
# row already committed, both inline enforcement and cleanup would fail
# forever (Review ramp-r2). Anything outside the bound parses as None =
# never protected, always evictable.
_CSRDA_KEY_RE = re.compile(
    r"^(?P<prefix>csrda.*)-f(?P<frag>\d{1,9})b(?P<boundary>\d{1,9})$"
)


def _csrda_round_identity(run_id: str, round_key: str):
    """Parse the minted `csrda-{ns}-f{frag}b{boundary}` key into
    ((run_id, namespace-prefix, fragment), boundary) for boundary-window
    protection. None for foreign/malformed key shapes (never protected —
    a shape no compliant client can be replaying)."""
    try:
        match = _CSRDA_KEY_RE.match(round_key)
        if match is None:
            return None
        return (
            (run_id, match.group("prefix"), int(match.group("frag"))),
            int(match.group("boundary")),
        )
    except (ValueError, TypeError):  # pragma: no cover - belt for exotica
        return None


# --------------------------------------------------------------------------
# Pack-free hydration: relay-side keyframe-head frame parsing.
#
# The state lane's wire object (mesh/runtime/async_expert_state.py) is
#   b"MEXP1\0" + u32 manifest_len + JSON manifest + FRS2 payload
# and the FRS2 payload (mesh/runtime/federated_relora_state.py) opens with
# a fixed struct whose LAST field is the scale version. Both layouts are
# stable wire contracts (magic/version gated on the trainer side), so the
# relay can lift every head field it needs with struct+json only -- no
# torch, matching this module's dependency rule.
# --------------------------------------------------------------------------

_ARTIFACT_MAGIC = b"MEXP1\0"
_ARTIFACT_HEADER = struct.Struct("<6sI")
# mesh/runtime/federated_relora_state.py _HEADER: magic, version, kind,
# flags, patch_len, alpha_count, carry_count, sequence_count, scale_version.
_FRS2_HEADER = struct.Struct("<4sBBHQQQQq")
_FRS2_MAGIC = b"FRS2"
_FRS2_VERSION = 2
# FRS3 (T2 row scales, 2026-09-19): same header struct, magic/version 3, a
# fixed <IIIII> row-scale layout right after the header and FP16 scales.
_FRS3_MAGIC = b"FRS3"
_FRS3_VERSION = 3
_FRS3_ROW_LAYOUT = struct.Struct("<IIIII")
_FRS2_KIND_PATCH = 0
_FRS2_KIND_KEYFRAME = 1
_FRS2_KNOWN_FLAGS = 0x1 | 0x2  # restart_after_apply | bootstrap_keyframe
# SQLite INTEGER / proto int64 bound; also rejects json floats like 1e999
# smuggled through int() (Review hydration review #10).
_INT63 = (1 << 63) - 1


def _bounded_int(value, low: int = 0, high: int = _INT63) -> int:
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"non-integral numeric field {value!r}")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"field {result} outside [{low}, {high}]")
    return result


def _keyframe_decode_gate():
    """Bounded concurrency for the relay-side keyframe re-decode.

    start021 (2026-09-08): the full torch decode of every transiting
    keyframe ran on an unbounded gRPC pool; on the relay serving the
    slow-uplink boxes 700-850 threads convoyed behind it and the relay's
    own trunk home starved. ``MESH_BACKBONE_KEYFRAME_DECODE_WORKERS``
    (default 2) bounds the decoders; ``0`` skips the nested decode entirely
    (the joiner's install gate still verifies the checksum on install).
    """
    gate = getattr(_keyframe_decode_gate, "_gate", None)
    if gate is None:
        workers = int(
            os.environ.get("MESH_BACKBONE_KEYFRAME_DECODE_WORKERS", "2") or 2
        )
        gate = _keyframe_decode_gate._gate = (
            threading.BoundedSemaphore(max(1, workers)) if workers > 0 else False
        )
    return gate


def _verify_keyframe_nested_decode(
    payload: bytes, *, new_version: int, state_checksum: str
) -> bool:
    gate = _keyframe_decode_gate()
    if gate is False:
        return True
    with gate:
        return _verify_keyframe_nested_decode_unbounded(
            payload, new_version=new_version, state_checksum=state_checksum
        )


def _verify_keyframe_nested_decode_unbounded(
    payload: bytes, *, new_version: int, state_checksum: str
) -> bool:
    """Full nested decode of one keyframe body (Review final review B16c).

    Structural envelope checks alone admitted a probe frame whose section
    lengths tiled correctly but whose body could not actually DECODE --
    and such a head SHADOWS a valid one (the monotonic law keeps the
    forged high tuple). True only when the FRS2 payload decodes through
    the production trainer codec, which recomputes
    ``federated_expert_state_checksum`` over the decoded codes/alphas/
    carry and requires it to equal the manifest checksum -- exactly the
    joiner's install gate, run before admission instead of after.

    Torch-importing by necessity (the codec is the trainer's); imported
    lazily so this module stays torch-free until a keyframe head is
    actually being admitted, and a torch-less host fails CLOSED (no head
    beats an uninstallable head).
    """
    try:
        import torch

        from mesh.runtime.federated_relora_state import (
            decode_federated_expert_state,
        )
    except Exception:  # noqa: BLE001 - torch-less relay: fail closed
        return False
    try:
        decode_federated_expert_state(
            payload,
            torch.empty(0, dtype=torch.int8),
            expected_kind="keyframe",
            expected_base_version=-1,
            expected_new_version=int(new_version),
            expected_state_checksum=str(state_checksum),
            device="cpu",
        )
    except Exception:  # noqa: BLE001 - any decode failure = not a head
        return False
    return True


def keyframe_head_fields_from_frame(
    frame: bytes, *, verify_nested_decode: bool = True
) -> dict | None:
    """Head/tail-row fields of ONE serialized ExpertStateArtifact, or None.

    Validates the COMPLETE torch-free wire envelope (Review hydration
    review #10) -- outer magic, manifest/payload hash binding, FRS2
    magic+version+flags, inner/outer kind agreement, structural section
    lengths, and int64 bounds -- so a relabeled patch, a truncated body,
    or a hostile manifest can never shadow a good head. Returns a dict
    with ``kind`` in {"keyframe", "patch"} (patches feed TAIL tracking
    only); None means "not capturable". Deliberately returns None rather
    than raising -- callers sit on the relay's Deliver ingest path.

    ``verify_nested_decode`` (default ON -- Review final review B16c):
    keyframes additionally run the FULL trainer-codec decode, which
    recomputes ``federated_expert_state_checksum`` over the decoded
    state and binds it to the manifest checksum, so an envelope-valid
    but undecodable body can never stand as a head. Every HEAD-admitting
    caller (PutKeyframeHead, passive capture) keeps the default; the
    journal tap's telemetry-only catalog shadow opts out (its codec
    validation is tracked separately as A0 finding B8, and the tap
    writer thread must not pay trainer-codec decode).
    """
    try:
        raw = bytes(frame)
        if len(raw) < _ARTIFACT_HEADER.size:
            return None
        magic, manifest_len = _ARTIFACT_HEADER.unpack_from(raw)
        if magic != _ARTIFACT_MAGIC:
            return None
        payload_offset = _ARTIFACT_HEADER.size + int(manifest_len)
        if payload_offset > len(raw):
            return None
        manifest = json.loads(raw[_ARTIFACT_HEADER.size:payload_offset])
        if not isinstance(manifest, dict):
            return None
        kind = str(manifest.get("kind"))
        if kind not in ("keyframe", "patch"):
            return None
        payload = raw[payload_offset:]
        if _bounded_int(manifest.get("payload_bytes", -1)) != len(payload):
            return None
        if hashlib.sha256(payload).hexdigest() != str(
            manifest.get("payload_sha256")
        ):
            # A head must never bind a checksum to bytes that do not
            # carry it; the joiner's decode would fail loudly later, but
            # the stale head would shadow a good capture meanwhile.
            return None
        if len(payload) < _FRS2_HEADER.size:
            return None
        (frs_magic, frs_version, frs_kind, frs_flags, patch_len,
         alpha_count, carry_count, sequence_count,
         scale_version) = _FRS2_HEADER.unpack_from(payload)
        if (frs_magic, int(frs_version)) not in (
            (_FRS2_MAGIC, _FRS2_VERSION), (_FRS3_MAGIC, _FRS3_VERSION)
        ):
            return None
        row_scales = frs_magic == _FRS3_MAGIC
        layout_size = _FRS3_ROW_LAYOUT.size if row_scales else 0
        if row_scales:
            if len(payload) < _FRS2_HEADER.size + layout_size:
                return None
            fmt, up, down, up_offset, down_offset = _FRS3_ROW_LAYOUT.unpack_from(
                payload, _FRS2_HEADER.size
            )
            if (fmt != 1 or up <= 0 or down <= 0 or (up_offset, down_offset) != (0, up)
                    or up + down != _bounded_int(alpha_count)):
                return None
        if int(frs_flags) & ~_FRS2_KNOWN_FLAGS:
            return None
        # Inner/outer kind agreement: a patch body relabeled "keyframe"
        # in the outer manifest must not become a head.
        expected_inner = (
            _FRS2_KIND_KEYFRAME if kind == "keyframe" else _FRS2_KIND_PATCH
        )
        if int(frs_kind) != expected_inner:
            return None
        # Structural section lengths must tile the payload exactly
        # (alphas f32, or f16 row scales behind the FRS3 layout; carry
        # bf16, sequences i64).
        structural = (
            _FRS2_HEADER.size
            + layout_size
            + _bounded_int(patch_len)
            + _bounded_int(alpha_count) * (2 if row_scales else 4)
            + _bounded_int(carry_count) * 2
            + _bounded_int(sequence_count) * 8
        )
        if structural != len(payload):
            return None
        base_version = _bounded_int(manifest["base_version"], low=-1)
        new_version = _bounded_int(manifest["new_version"])
        if kind == "keyframe" and base_version != -1:
            return None
        if kind == "patch" and (
            base_version < 0 or new_version <= base_version
        ):
            return None
        key = manifest.get("key")
        if not isinstance(key, dict):
            return None
        layer_index = _bounded_int(key["layer_index"], high=10 ** 6)
        expert_id = _bounded_int(key["expert_id"], high=10 ** 9)
        # Review final review B16c: keyframes must actually DECODE (nested
        # ternary container + trainer checksum law) before their fields
        # can stand as a head -- a structurally tiled but undecodable
        # body would otherwise shadow a valid head under the monotonic
        # law. Patches skip this (they need the base codes only trainers
        # hold, and they feed TAIL tracking, never a fetchable head).
        if (
            verify_nested_decode
            and kind == "keyframe"
            and not _verify_keyframe_nested_decode(
                payload,
                new_version=new_version,
                state_checksum=str(manifest["new_checksum"]),
            )
        ):
            return None
        return {
            "kind": kind,
            "run_id": str(manifest["run_id"]),
            "membership_epoch": _bounded_int(
                manifest.get("membership_epoch", 0)
            ),
            "wire_key": f"moe{layer_index}.expert{expert_id}",
            "base_version": new_version,
            "scale_version": _bounded_int(scale_version, low=-_INT63),
            "writer_term": _bounded_int(manifest.get("writer_term", 0)),
            "lineage_epoch": _bounded_int(manifest.get("lineage_epoch", 0)),
            # relay-generated frames (evl-*) from a relay that predates the
            # lineage stamp carry 0 = unknown, not inferior
            "lineage_known": not (
                str(manifest.get("update_id", "")).startswith("evl-")
                and _bounded_int(manifest.get("lineage_epoch", 0)) == 0
            ),
            "state_checksum": str(manifest["new_checksum"]),
            "source_step": _bounded_int(manifest.get("source_step", 0)),
            "nbytes": len(raw),
        }
    except (KeyError, TypeError, ValueError, OverflowError,
            json.JSONDecodeError, UnicodeDecodeError, struct.error):
        return None


class MailboxQueueFull(RuntimeError):
    """put_mail refused: the coalescer queue is at
    MESH_BACKBONE_MAIL_BATCH_QUEUE_MAX. Fail fast so the caller rolls its RAM twin back and the
    client retries later instead of pinning payloads in an unbounded
    queue."""


class _MailWrite:
    """One queued mailbox row: the index tuple, the payload (for the
    blob-restore-after-race check), and the caller's completion event.
    ``cancelled``/``taken`` (guarded by the store's cancel lock) make an
    abandoned wait exact: a caller that gives up before the writer TOOK
    the row (under the mailbox lock, right before the INSERT) cancels it and
    the row never lands; once taken, the caller waits for the imminent
    commit and reports its true outcome."""

    __slots__ = ("row", "payload", "done", "error", "cancelled", "taken", "delete", "result", "enqueued")

    def __init__(self, row: tuple, payload: bytes):
        self.row = row
        self.payload = payload
        self.done = threading.Event()
        self.error: BaseException | None = None
        self.cancelled = False
        self.taken = False
        self.delete = None
        self.result = 0
        self.enqueued = time.monotonic()


class _BlobStreamWriter:
    """Incremental file writer + blake2b hasher for streaming large blobs to ``BlobStore``."""

    def __init__(
        self,
        store: BlobStore,
        *,
        expected_cid: str | None = None,
        expected_nbytes: int | None = None,
        max_bytes: int | None = None,
        durable: bool = False,
    ) -> None:
        self._store = store
        self._expected_cid = str(expected_cid) if expected_cid else None
        self._expected_nbytes = None if expected_nbytes is None else int(expected_nbytes)
        self._max_bytes = None if max_bytes is None else int(max_bytes)
        self._durable = bool(durable)
        self._hasher = hashlib.blake2b(digest_size=32)
        self.nbytes = 0
        self._closed = False
        self._committed = False
        self._tmp = os.path.join(
            store.root,
            f".stream.{os.getpid()}.{threading.get_ident()}.{id(self)}.tmp",
        )
        self._fh = open(self._tmp, "wb")

    def write(self, data: bytes) -> None:
        if self._closed:
            raise ValueError("stream writer already closed")
        if not data:
            return
        self.nbytes += len(data)
        if self._max_bytes is not None and self.nbytes > self._max_bytes:
            self.abort()
            raise ValueError("too_large")
        if self._expected_nbytes is not None and self.nbytes > self._expected_nbytes:
            self.abort()
            raise ValueError("length_mismatch")
        self._hasher.update(data)
        self._fh.write(data)

    def commit(self) -> tuple[str, int]:
        if self._closed:
            raise ValueError("stream writer already closed")
        self._closed = True
        try:
            if self._expected_nbytes is not None and self.nbytes != self._expected_nbytes:
                raise ValueError("length_mismatch")
            cid = "b2:" + self._hasher.hexdigest()
            if self._expected_cid is not None and cid != self._expected_cid:
                raise ValueError("cid_mismatch")
            if self._durable:
                self._fh.flush()
                os.fsync(self._fh.fileno())
            self._fh.close()
        except Exception:
            try:
                self._fh.close()
            except Exception:
                pass
            try:
                os.unlink(self._tmp)
            except OSError:
                pass
            raise

        path = self._store._path(cid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._store._publish_lock:
            published = not os.path.exists(path)
            if published:
                os.replace(self._tmp, path)
                self._store._bytes += self.nbytes
                if self._durable:
                    self._store.metrics["blob_durable_writes"] = (
                        self._store.metrics.get("blob_durable_writes", 0.0) + 1.0
                    )
                self._store.metrics["blob_writes"] = (
                    self._store.metrics.get("blob_writes", 0.0) + 1.0
                )
                self._store.metrics["blob_bytes"] = (
                    self._store.metrics.get("blob_bytes", 0.0) + float(self.nbytes)
                )
        if not published:
            try:
                os.unlink(self._tmp)
            except OSError:
                pass
            self._store._record_dedup_hit()
            self._committed = True
            return cid, self.nbytes
        if self._durable:
            try:
                dfd = os.open(os.path.dirname(path), os.O_RDONLY)
            except OSError:
                dfd = -1
            if dfd >= 0:
                try:
                    os.fsync(dfd)
                except OSError:
                    pass
                finally:
                    os.close(dfd)
        self._committed = True
        return cid, self.nbytes

    def abort(self) -> None:
        if self._committed:
            return
        self._closed = True
        try:
            self._fh.close()
        except Exception:
            pass
        try:
            os.unlink(self._tmp)
        except OSError:
            pass


class BackboneStore:
    """Durable mailbox + committed results, with bounded retention.

    Payloads go to the content-addressed blob store; only small index rows
    touch SQLite.
    """

    dyn_enable = False
    dyn_run_object = None

    def __init__(
        self,
        path: str,
        *,
        mailbox_ttl_s: float = 86_400.0,
        round_ttl_s: float = 3_600.0,
        max_bytes: int | None = None,
    ) -> None:
        self.path = path
        self.mailbox_ttl_s = float(mailbox_ttl_s)
        self.round_ttl_s = float(round_ttl_s)
        # csrda terminal markers outlive payloads by design (section 5.3 of
        # WSC_CSRDA_MERGE.md): a compact row must keep answering "this key
        # WAS committed/tombstoned" long after the bytes age out.
        self.csrda_terminal_ttl_s = float(
            os.environ.get(
                "MESH_BACKBONE_CSRDA_TERMINAL_TTL_S", str(30 * 86_400)
            )
        )
        # HARD byte budget over retained committed csrda payloads (atlas-h:
        # f32 CSRR results at one fragment round per step outran the
        # TTL-only cleanup 44.8 GB in 40 minutes -- TTL bounds AGE, and age
        # bounds bytes only at a byte rate the lane is not obliged to keep).
        # Beyond the budget the OLDEST committed rounds are converted to the
        # same compact terminal markers TTL expiry uses, so fence/fetch truth
        # is preserved (a client that still needed an evicted round latches
        # `csrda_committed_result_expired` LOUDLY instead of the relay disk
        # filling silently). Sizing rule, from WSC_CSRDA_MERGE.md §12.3:
        # the client-reachable window is a per-fragment BOUNDARY span
        # (`csrda_protect_boundaries` below), so its byte need is
        # CADENCE-INVARIANT — ~59.4 GB at hq4 (3168 x 18.75 MB at the
        # ramp-launch span 132) whether steps run 6.2 s or ~0.83 s — and
        # the 96 GiB default
        # holds it at ANY cadence while hard-capping the disk (early-ramp
        # hq4 ingest is ~22 MB/s; TTL alone would retain ~80 GB/h of it).
        # The f32 qualification arm (~123-127 MB rounds) must run POST-RAMP
        # at full batch (h=6/P=16 re-shrink) with ~56 GiB; under-budgeted
        # it evicts INSIDE the boundary window BY DESIGN: lagging boxes latch
        # csrda_committed_result_expired loudly and
        # `csrda_budget_evicted_young` pages the operator — the loud
        # alternative to the atlas-h silent disk-fill.
        self.csrda_round_budget_bytes = int(
            os.environ.get(
                "MESH_BACKBONE_CSRDA_STORE_BUDGET_BYTES",
                str(96 * 1024 ** 3),
            )
        )
        # BOUNDARY-based client-window protection (batch-ramp fix, WSC
        # §12.3): the consumer contract is per-fragment and count-based —
        # a compliant client latches fatal beyond replay_horizon (6)
        # boundaries per fragment (`csrda_client.settle_missed`), at ANY
        # step cadence. Protection therefore keys on each round's OWN
        # (run, fragment, boundary), parsed from the minted round key
        # `csrda-{ns}-f{frag}b{boundary}`: a round is protected while its
        # boundary is within `csrda_protect_boundaries` of ITS fragment's
        # maximum committed boundary in ITS run. This is invariant to
        # cadence, to commit-ORDER skew (a 120 s deadline straggler at
        # ramp-peak cadence commits ~144 rows late in committed_at order —
        # a global newest-N suffix mis-classified exactly those), and to
        # other runs' rows on a shared relay. A wall-time window (the
        # original ttl/4 rule) was cadence-DEPENDENT: at the ramp's
        # ~0.83 s steps it implied ~20 GiB > the 8 GiB budget and
        # in-window evictions. SPAN DERIVATION — the ONE joint inequality
        # system (WSC §12.3; launcher scripts/launch_c32_borealis.sh pins
        # every input; trainer csrda ramp-window guard validates at launch
        # and the client handshake verifies the deployed value):
        #   D  = client deadline (MESH_BACKBONE_RDA_TIMEOUT_S) = 120 s,
        #        right-sized to the server csrda round deadline;
        #   fetch chain = 2D + the ONE pinned drain margin (180) = 420 s
        #        (a legitimate two-relay commit runs ~2D);
        #   S  = SERVER csrda round deadline (gen-5's missing row) = 480
        #        >= design cross-box spread 422 + CSRP hop; worst chained
        #        commit ~ 2S; fetch chain = 2S + margin 180 = 1140;
        #   pending chain = 2 contribute attempts (120 s) + 1140 = 1380 s
        #        <= ttl/4 = 1800 s (ttl raised to 7200; 1.30x);
        #   h  = replay horizon >= floor(1380/B) + 1 = 70 at the ramp
        #        boundary interval B = 19.8 s -> launch sets 72;
        #   lead = ceil(scaled_defer/every) = ceil(1380/24) = 58 (defer
        #        184 sized so its ramp-scaled coverage exceeds the 1140 s
        #        chained horizon);
        #   P  >= h + lead + 1 = 131 = MESH_PX_CSRDA_REQUIRED_SPAN
        #        (protection is `boundary > max - P`, +1 = off-by-one).
        #        Default 132 = required + 1; per generation <= fragments
        #        x 132 = 3168 rounds ~= 59.4 GB at hq4, inside the 96 GiB
        #        budget at any cadence (5 TB relay disks). A client lagging beyond the validated envelope
        #        latches the loud horizon/staleness fatal — never a
        #        silent gap. The RELAY-side truth of this span is exposed
        #        in Health (`csrda_protect_boundaries` gauge) and every
        #        client HANDSHAKES it against its own horizon at startup.
        self.csrda_protect_boundaries = int(
            os.environ.get("MESH_BACKBONE_CSRDA_PROTECT_BOUNDARIES", "132")
        )
        env_cap = os.environ.get("MESH_BACKBONE_STORE_MAX_BYTES", "").strip()
        if env_cap and (max_bytes is None or int(max_bytes) == 32 * 1024 ** 3):
            max_bytes = int(env_cap)
        if max_bytes is None:
            raw_mb = os.environ.get("MESH_BACKBONE_MAX_BYTES", "").strip()
            self.max_bytes = int(raw_mb) if raw_mb else (32 * 1024 ** 3)
        else:
            self.max_bytes = int(max_bytes)
        self._dyn_prepare_lock = threading.RLock()
        # In-flight csrda payloads staged on disk before their index row
        # exists (put_round writes outside the index lock by design). The
        # budget cannot see them; this counter can (gauge:
        # `csrda_staged_bytes`), and the open-round cap bounds it.
        self._staged_lock = threading.Lock()
        self._csrda_staged_bytes = 0
        directory = os.path.dirname(os.path.abspath(path)) or "."
        os.makedirs(directory, exist_ok=True)
        self.blobs = BlobStore(os.path.join(directory, "blobs"))
        # Trunk-chain offer staging (trunk_chain.py): admitted offer
        # payloads wait here, on disk, until their round closes (RAM stays
        # O(one contribution) at close time). They are round-scoped and
        # M0 rounds do not survive a relay restart (M3 = restart WAL), so
        # the directory is emptied at open. Named by the index file so two
        # stores in one directory never share it.
        self.trunk_staging_root = os.path.join(
            directory, f"{os.path.basename(path)}.trunk_staging"
        )
        shutil.rmtree(self.trunk_staging_root, ignore_errors=True)
        self.trunk_staging = BlobStore(self.trunk_staging_root)
        self._lock = FairRLock()
        self._lock.watch_name = "relay-store"      # measurement only: long holds and long waits are logged
        # (run_id, fragment_id) -> deque[(version, appended_at)] of the last committed versions,
        # maintained at commit/install time so the Health RPC never scans version rows under
        # the store lock (review I5); warmed once from the DB per key.
        self._trunk_stamps: dict = {}
        self._trunk_stamps_lock = threading.Lock()
        # run_id -> (active_json, pending_json). Every Deliver/Poll consults
        # the assignment rows three times (holder set, pending fence, local
        # membership); on a convoyed relay those reads were 100+ of the
        # threads queued on this lock (start021 relay_d). Writers below drop
        # the entry before mutating. The locked fallback still fills the
        # cache; the RO path does not (a WAL snapshot taken before a
        # concurrent commit must not resurrect a popped entry).
        self._assign_cache: dict = {}
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
        self._db.executescript(_SCHEMA)
        with self._db:
            retired_columns = {row[1] for row in self._db.execute('PRAGMA table_info(retired_members)')}
            if 'verdict' not in retired_columns:
                # a pre-RC7 store: every standing row was a non-cooperative retirement
                self._db.execute("ALTER TABLE retired_members ADD COLUMN verdict TEXT NOT NULL DEFAULT 'noncooperative'")
            if 'node' not in retired_columns:
                self._db.execute('ALTER TABLE retired_members ADD COLUMN node INTEGER NOT NULL DEFAULT -1')
            if 'term' not in retired_columns:
                self._db.execute('ALTER TABLE retired_members ADD COLUMN term INTEGER NOT NULL DEFAULT -1')
            lease_columns = {row[1] for row in self._db.execute('PRAGMA table_info(trunk_leases)')}
            if 'protocol_revision' not in lease_columns:
                self._db.execute('ALTER TABLE trunk_leases ADD COLUMN protocol_revision INTEGER NOT NULL DEFAULT 0')
            if 'successor_config_sha256' not in lease_columns:
                self._db.execute("ALTER TABLE trunk_leases ADD COLUMN successor_config_sha256 TEXT NOT NULL DEFAULT ''")
            ckpt_columns = {row[1] for row in self._db.execute('PRAGMA table_info(trunk_checkpoints)')}
            if 'content_auth' not in ckpt_columns:
                # a store from before checkpoints kept their home's statement: old rows have none
                self._db.execute("ALTER TABLE trunk_checkpoints ADD COLUMN content_auth TEXT NOT NULL DEFAULT ''")
            # Review round-14 P1 (2026-09-10): keyframe heads carry the owner
            # lineage; admission orders by (epoch, term, lineage, version).
        # Review round-14..17: keyframe heads carry the owner lineage; rows that
        # predate the columns are UNRESOLVED (-1) until the backfill reads
        # their retained frame. Columns, markers and the pending status commit
        # in ONE transaction (DDL does not open one on its own): an
        # interrupted upgrade either did nothing or left a pending status.
        head_columns = {row[1] for row in self._db.execute('PRAGMA table_info(keyframe_heads)')}
        if 'lineage_epoch' not in head_columns or 'tail_lineage' not in head_columns:
            self._db.execute('BEGIN IMMEDIATE')
            try:
                # re-inspect under the lock: a concurrent opener may have
                # migrated between the inspection above and the lock
                head_columns = {row[1] for row in self._db.execute('PRAGMA table_info(keyframe_heads)')}
                if 'lineage_epoch' in head_columns and 'tail_lineage' in head_columns:
                    self._db.execute('COMMIT')
                else:
                    if 'lineage_epoch' not in head_columns:
                        self._db.execute('ALTER TABLE keyframe_heads ADD COLUMN lineage_epoch INTEGER NOT NULL DEFAULT 0')
                    if 'tail_lineage' not in head_columns:
                        self._db.execute('ALTER TABLE keyframe_heads ADD COLUMN tail_lineage INTEGER NOT NULL DEFAULT 0')
                    self._db.execute('UPDATE keyframe_heads SET lineage_epoch=-1, tail_lineage=-1')
                    self._db.execute("INSERT OR REPLACE INTO store_meta (key, value) VALUES ('keyframe_heads_lineage_backfill', 'pending')")
                    self._db.execute('COMMIT')
            except BaseException:
                self._db.execute('ROLLBACK')
                raise
        _status = self._db.execute("SELECT value FROM store_meta WHERE key='keyframe_heads_lineage_backfill'").fetchone()
        self._backfill_heads_pending = bool(_status and _status[0] != 'done')
        # Fragment-local hydrate fences extend the uniqueness key. Preserve all
        # legacy rows as generation zero; do the schema/index swap atomically.
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            columns = {row[1] for row in self._db.execute('PRAGMA table_info(trunk_envelopes)')}
            if 'fragment_generation' not in columns:
                self._db.execute('ALTER TABLE trunk_envelopes ADD COLUMN fragment_generation INTEGER NOT NULL DEFAULT 0')
            index_columns = [row[2] for row in self._db.execute('PRAGMA index_info(trunk_envelopes_slot)')]
            if index_columns != ['run_id', 'node_id', 'incarnation', 'fragment_id', 'version', 'fragment_generation']:
                # Also repair a store left between ALTER and index replacement
                # by an earlier, nontransactional development build.
                self._db.execute('DROP INDEX IF EXISTS trunk_envelopes_slot')
                self._db.execute('CREATE UNIQUE INDEX trunk_envelopes_slot ON trunk_envelopes '
                                 '(run_id, node_id, incarnation, fragment_id, version, fragment_generation)')
        try:
            # v32 migration: pre-existing stores gain arrived_at (NULL for
            # historical rows; O(1) column add). Idempotent by exception.
            self._db.execute("ALTER TABLE rounds ADD COLUMN arrived_at REAL")
            self._db.commit()
        except Exception:  # noqa: BLE001 - column already exists
            pass
        try:
            # v8 collective inclusion: exact set of 32-byte contrib digests
            # folded into this committed result. Survives relay restart so
            # a client can still ask "was I in this mean?" after GC of the
            # RAM round. NULL on historical rows = unknown (old clients).
            self._db.execute(
                "ALTER TABLE rounds ADD COLUMN included_digests BLOB"
            )
            self._db.commit()
        except Exception:  # noqa: BLE001 - column already exists
            pass
        self._db.execute("PRAGMA journal_mode=WAL")
        # The index holds no payloads, so a WAL checkpoint is cheap and
        # NORMAL is the right durability/throughput trade: at most the last
        # few index writes are lost on a power cut, and their blobs are still
        # on disk, so the sender's retry re-indexes them.
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._apply_wal_limits(self._db)
        self._db.commit()
        self.metrics: dict[str, float] = {
            "mail_writer_turns": 0.0, "mail_writer_wait_ms_max": 0.0,
            "mail_put_latency_ms_max": 0.0, "blob_collect_deferred": 0.0,
            "blob_collect_unlinked": 0.0,
        }
        legacy = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mailbox'"
        ).fetchone()
        if legacy and self._db.execute("SELECT 1 FROM mailbox LIMIT 1").fetchone():
            self._db.close()
            raise RuntimeError(
                "Legacy mailbox in state.db is non-empty; drain it with the old relay "
                "before opening the isolated mailbox store (state.mail.db)."
            )
        if legacy:
            self._db.execute("DROP TABLE mailbox")
            self._db.commit()
        self.mail_path = self._mail_db_path(path)
        self._mail_lock = FairRLock()
        self._mail_db = sqlite3.connect(self.mail_path, check_same_thread=False, timeout=30.0)
        self._mail_db.executescript(_MAIL_SCHEMA)
        self._mail_db.execute("PRAGMA journal_mode=WAL")
        self._mail_db.execute("PRAGMA synchronous=NORMAL")
        self._apply_wal_limits(self._mail_db)
        self._mail_db.commit()
        # Read-only WAL connections for the hot INDEX-ONLY reads: trunk
        # fetch (load_round / round_dtype) and Deliver/GetAssignment fence
        # consults (load_assignments, load_promotion_heads, retired
        # members, ...). WAL readers never wait on the writer, and these
        # reads never take `self._lock`, so a FetchResult / Deliver fence
        # no longer queues behind evidence put_mail / ack_mail holds
        # (51f5 relay_d 2026-09-04: 62 fetch handlers parked on the index
        # lock behind one ack_mail unlinking blobs; every client fetch
        # overran its RPC deadline; the fleet trunk applied nothing for
        # 45 min after a restart. start021 / epsilon r27: hundreds of
        # Deliver workers parked in load_retired_member_reasons). Bounded
        # pool, lazily built; any failure falls back to the locked
        # writer-connection read. Exhaustion is counted as
        # `store_ro_pool_exhausted` (Health exports store.metrics).
        self._ro_pool: "queue.LifoQueue" = queue.LifoQueue()
        self._ro_pool_size = max(
            1, int(os.environ.get("MESH_BACKBONE_STORE_RO_CONNS", "64") or 64)
        )
        self._ro_created = 0
        self._ro_closed = False
        self._ro_create_lock = threading.Lock()
        # Mailbox write coalescer (relaybatch, 2026-09-20): every Deliver
        # used to take the index lock once per row (INSERT + commit). Under
        # a fold-window burst 500-930 grpc workers parked on that lock and
        # the ceiling was the lock HANDOFF rate (~200 acquisitions/s, one
        # per GIL switch interval), not the disk. One daemon writer now
        # persists many rows per lock hold + commit; put_mail still returns
        # only after its row is committed, so Deliver ACKs stay durable.
        self._mail_batch_rows = self._mail_batch_rows_env()
        self._mail_batch_s = self._mail_batch_ms_env() / 1000.0
        self._mail_batch_wait_s = self._mail_batch_wait_env()
        self._mail_queue_max = self._mail_queue_max_env()
        self._mail_queue: "queue.SimpleQueue" = queue.SimpleQueue()
        self._mail_enqueue_lock = threading.Lock()
        self._mail_cancel_lock = threading.Lock()
        self._mail_writer: threading.Thread | None = None
        self._mail_closed = False
        # Expert Version Log index: its OWN database file + connection +
        # lock (``<store>.evl.db`` next to the mailbox index). The log's
        # group-commit writer opens an explicit transaction; on the shared
        # connection that collided with whatever implicit transaction
        # another thread had left open ("cannot start a transaction within
        # a transaction": relay_a 2026-09-03 22:34Z onwards, then relay->relay
        # forwards refused with commit_failed on relay_b/relay_c -> replication
        # gaps). A private connection makes the collision impossible and
        # keeps log commits from queueing behind mailbox fsyncs. Lock order
        # is ALWAYS index lock -> evl lock (never the reverse): EVL methods
        # release the evl lock before collecting blobs under the index lock.
        self.evl_path = self._evl_db_path(path)
        self._evl_lock = threading.RLock()
        self._evl_db = sqlite3.connect(
            self.evl_path, check_same_thread=False, timeout=30.0
        )
        self._evl_db.executescript(_EVL_SCHEMA)
        # The applier's key partition (ExpertVersionLog._partition) as SQL,
        # so each worker reads only its own rows (evl_rows_after).
        self._evl_db.create_function(
            "evl_part", 2, evl_partition, deterministic=True,
        )
        self._evl_db.execute("PRAGMA journal_mode=WAL")
        self._evl_db.execute("PRAGMA synchronous=NORMAL")
        self._apply_wal_limits(self._evl_db)
        self._evl_db.commit()
        # A private read-only reference reader can check all three WAL files
        # in one indexed statement. Locks make the cross-file snapshot atomic
        # against this process's writers; the connection never writes a row.
        self._blob_ref_db = None
        if path != ":memory:":
            self._blob_ref_db = sqlite3.connect(":memory:", check_same_thread=False, uri=True)
            for alias, filename in (("idx", path), ("mail", self.mail_path), ("evl", self.evl_path)):
                self._blob_ref_db.execute(f"ATTACH DATABASE ? AS {alias}",
                                         (Path(filename).absolute().as_uri() + "?mode=ro",))
            self._blob_ref_db.execute("PRAGMA query_only=ON")
        self._blob_collect_queue = queue.Queue()
        self._blob_collect_thread = None
        self._blob_collect_lock = threading.Lock()
        self._blob_collect_closed = False
        self._migrate_legacy_evl_tables()
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS dyn_publication_blobs (
                    binding BLOB NOT NULL, cid BLOB NOT NULL,
                    storage_cid TEXT NOT NULL, kind TEXT NOT NULL,
                    nbytes INTEGER NOT NULL, PRIMARY KEY(binding,cid));
                CREATE TABLE IF NOT EXISTS dyn_publication_records (
                    binding BLOB NOT NULL, kind TEXT NOT NULL, record_key TEXT NOT NULL,
                    record BLOB NOT NULL, source_revision INTEGER NOT NULL,
                    PRIMARY KEY(binding,kind,record_key));
                CREATE TABLE IF NOT EXISTS dyn_publication_staging (
                    binding BLOB NOT NULL, cid BLOB NOT NULL, participant TEXT NOT NULL,
                    last_write REAL NOT NULL, committed INTEGER NOT NULL DEFAULT 0,
                    storage_cid TEXT NOT NULL, nbytes INTEGER NOT NULL, refs BLOB NOT NULL,
                    PRIMARY KEY(binding,cid,participant));
                CREATE INDEX IF NOT EXISTS dyn_publication_staging_participant
                    ON dyn_publication_staging(binding,participant,committed);
                CREATE INDEX IF NOT EXISTS dyn_publication_storage
                    ON dyn_publication_blobs(storage_cid);
            """)
            self._db.commit()
            # E r2 volumes used one attribution per CID. Preserve every charge,
            # reference and committed bit while allowing separately charged
            # participants to share the same content-addressed byte pin.
            columns = self._db.execute('PRAGMA table_info(dyn_publication_staging)').fetchall()
            if not next(c[5] for c in columns if c[1] == 'participant'):
                with self._durable_transaction():
                    self._db.execute('BEGIN IMMEDIATE')
                    self._db.execute('ALTER TABLE dyn_publication_staging RENAME TO dyn_publication_staging_old')
                    self._db.execute('CREATE TABLE dyn_publication_staging ('
                        'binding BLOB NOT NULL, cid BLOB NOT NULL, participant TEXT NOT NULL, '
                        'last_write REAL NOT NULL, committed INTEGER NOT NULL DEFAULT 0, '
                        'storage_cid TEXT NOT NULL, nbytes INTEGER NOT NULL, refs BLOB NOT NULL, '
                        'PRIMARY KEY(binding,cid,participant))')
                    self._db.execute('INSERT INTO dyn_publication_staging SELECT * FROM dyn_publication_staging_old')
                    self._db.execute('DROP TABLE dyn_publication_staging_old')
            with self._durable_transaction():
                self._db.execute('CREATE INDEX IF NOT EXISTS dyn_publication_staging_participant '
                                 'ON dyn_publication_staging(binding,participant,committed)')
                self._db.execute('CREATE INDEX IF NOT EXISTS dyn_publication_staging_expiry '
                                 'ON dyn_publication_staging(binding,committed,last_write)')
        if getattr(self, "_backfill_heads_pending", False):
            self._backfill_keyframe_head_lineage()
            self._backfill_heads_pending = False
        # Gauge: the deployed protection span, served through relay Health
        # so clients can verify the retention contract they depend on (the
        # r5 gap: a trainer-side env check enforces nothing on the relay
        # process; this is the value the relay actually runs).
        self.metrics["csrda_protect_boundaries"] = float(
            self.csrda_protect_boundaries
        )
        # A0 passive journal tap (STATELESS_FLEET.md §7): default OFF = zero
        # new objects, byte-identical behavior. maybe_create never raises.
        self.journal_tap = None
        if os.environ.get("MESH_JOURNAL_TAP") == "1":
            from mesh.runtime.backbone.journal_tap import maybe_create
            self.journal_tap = maybe_create(self)

    def _record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    @staticmethod
    def _mail_db_path(path: str) -> str:
        """``state.db`` -> ``state.mail.db`` (sibling of the index)."""
        if path == ":memory:":
            return ":memory:"
        root, ext = os.path.splitext(path)
        return f"{root}.mail{ext or '.db'}"

    @staticmethod
    def _evl_db_path(path: str) -> str:
        """``state.db`` -> ``state.evl.db`` (sibling of the index, so two
        stores in one directory never share a log file)."""
        if path == ":memory:":
            return ":memory:"
        root, ext = os.path.splitext(path)
        return f"{root}.evl{ext or '.db'}"

    _EVL_TABLES = ("expert_log", "expert_snapshots", "evl_cache", "evl_cursor")

    def _migrate_legacy_evl_tables(self) -> None:
        """One-shot move of EVL rows that an older relay wrote into the
        shared index file. Copies only into an EMPTY log db (so a crash
        between copy and drop cannot double-apply), preserves ``lsn`` (the
        durable applier cursors reference it), then drops the legacy
        tables so the shared file stops carrying dead weight. Never
        raises: a failed migration leaves both files untouched and the
        relay starts with an empty log (the owners' repair path refills
        it), which is the same outcome as a fresh store."""
        try:
            with self._lock:
                legacy = {
                    r[0] for r in self._db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name IN ('expert_log','expert_snapshots',"
                        "'evl_cache','evl_cursor')"
                    ).fetchall()
                }
            if not legacy:
                return
            with self._evl_lock:
                empty = all(
                    self._evl_db.execute(
                        f"SELECT 1 FROM {t} LIMIT 1"
                    ).fetchone() is None
                    for t in self._EVL_TABLES
                )
                copied = 0
                if empty and self.path != ":memory:":
                    self._evl_db.execute(
                        "ATTACH DATABASE ? AS legacy", (self.path,)
                    )
                    try:
                        self._evl_db.execute("BEGIN")
                        for table in self._EVL_TABLES:
                            if table not in legacy:
                                continue
                            cols = [
                                r[1] for r in self._evl_db.execute(
                                    f"PRAGMA legacy.table_info({table})"
                                ).fetchall()
                            ]
                            if not cols:
                                continue
                            col_list = ", ".join(cols)
                            cur = self._evl_db.execute(
                                f"INSERT OR IGNORE INTO {table} ({col_list}) "
                                f"SELECT {col_list} FROM legacy.{table}"
                            )
                            copied += int(cur.rowcount or 0)
                        self._evl_db.commit()
                    except Exception:
                        self._evl_db.rollback()
                        raise
                    finally:
                        self._evl_db.execute("DETACH DATABASE legacy")
                elif not empty:
                    logger.warning(
                        "EVL migration skipped: %s already holds rows; "
                        "legacy tables in %s left untouched (%s)",
                        self.evl_path, self.path, sorted(legacy),
                    )
                    return
            with self._lock:
                for table in legacy:
                    self._db.execute(f"DROP TABLE IF EXISTS {table}")
                self._db.commit()
            self._record("evl_rows_migrated", float(copied))
            logger.warning(
                "EVL index migrated: %d rows moved from %s into %s; legacy "
                "tables %s dropped", copied, self.path, self.evl_path,
                sorted(legacy),
            )
        except Exception as exc:  # noqa: BLE001
            # Review restart review 2026-09-03: serving an EMPTY log after a
            # failed migration is a silent lie -- consumers get a valid,
            # stale root match and clear their repair debt. Refuse to start
            # instead; the legacy tables are untouched, so a retry (or a
            # manual copy) recovers everything.
            self._record("evl_migration_failures")
            logger.exception("EVL index migration failed; refusing to start")
            raise RuntimeError(
                f"EVL index migration from {self.path} to {self.evl_path} "
                f"failed: {exc!r}"
            ) from exc

    # ------------------------------------------------------------ mailbox --
    _MAIL_INSERT_SQL = (
        "INSERT OR REPLACE INTO mailbox (run_id, composer_id, "
        "sequence, idem_key, kind, header, cid, nbytes, stored_at) "
        "VALUES (?,?,?,?,?,?,?,?,?)"
    )
    _MAIL_STOP = object()
    _MAIL_TAKEN_WAIT_S = 60.0

    @staticmethod
    def _mail_batch_rows_env() -> int:
        """``MESH_BACKBONE_MAIL_BATCH=0`` selects one operation per writer
        transaction; otherwise ``MESH_BACKBONE_MAIL_BATCH_ROWS``
        caps rows per commit (default 512)."""
        try:
            if os.environ.get("MESH_BACKBONE_MAIL_BATCH", "1").strip() in ("0", "off", "false", "no"):
                return 1
            return max(1, int(os.environ.get("MESH_BACKBONE_MAIL_BATCH_ROWS", "512") or 512))
        except ValueError:
            return 512

    @staticmethod
    def _mail_batch_ms_env() -> float:
        try:
            return max(0.0, float(os.environ.get("MESH_BACKBONE_MAIL_BATCH_MS", "1") or 1))
        except ValueError:
            return 1.0

    @staticmethod
    def _mail_batch_wait_env() -> float:
        """Bounded wait for the row's commit (default 30 s, the sqlite busy
        timeout the legacy path could block for)."""
        try:
            return max(0.1, float(os.environ.get("MESH_BACKBONE_MAIL_BATCH_WAIT_S", "30") or 30))
        except ValueError:
            return 30.0

    @staticmethod
    def _mail_queue_max_env() -> int:
        """Rows the coalescer queue may hold before put_mail fails fast
        with ``MailboxQueueFull`` (default 4096; 0 = unbounded)."""
        try:
            return max(0, int(os.environ.get("MESH_BACKBONE_MAIL_BATCH_QUEUE_MAX", "4096") or 4096))
        except ValueError:
            return 4096

    @staticmethod
    def _mail_error_copy(exc: BaseException) -> BaseException:
        """A private exception object per waiter: ``raise item.error`` in
        N caller threads would mutate one shared ``__traceback__``."""
        try:
            copy = type(exc)(*exc.args)
        except Exception:  # noqa: BLE001
            copy = RuntimeError(repr(exc))
        copy.__cause__ = exc.__cause__
        return copy

    def put_mail(
        self, *, run_id: str, composer_id: int, sequence: int, idem_key: str,
        kind: str, header: bytes, payload: bytes, stored_at: float,
    ) -> None:
        started = time.monotonic()
        if self._mail_closed:
            raise RuntimeError("BackboneStore is closed; mailbox row not persisted")
        cid = self.blobs.put(payload)   # outside the index lock, by design
        row = (run_id, int(composer_id), int(sequence), idem_key or None,
               kind, header, cid, len(payload), float(stored_at))
        item = _MailWrite(row, payload)
        try:
            self._mail_submit(item)
        except BaseException:
            self._defer_collect({cid})
            raise
        self._record("mail_persisted")
        self._record("mail_persisted_bytes", float(len(payload)))
        self.metrics["mail_put_latency_ms_max"] = max(
            self.metrics.get("mail_put_latency_ms_max", 0.0),
            (time.monotonic() - started) * 1000,
        )

    def _mail_submit(self, item):
        with self._mail_enqueue_lock:
            if self._mail_closed:
                raise RuntimeError("BackboneStore is closed; mailbox row not persisted")
            if self._mail_queue_max and self._mail_queue.qsize() >= self._mail_queue_max:
                self._record("mail_batch_queue_full")
                raise MailboxQueueFull(
                    f"mailbox write queue full ({self._mail_queue_max} rows); "
                    "operation not persisted"
                )
            if self._mail_writer is None or not self._mail_writer.is_alive():
                # Start BEFORE enqueueing: a failed Thread.start (thread
                # ulimit on a 1024-worker relay) must not strand a row
                # in a queue nobody drains.
                writer = threading.Thread(
                    target=self._mail_writer_loop, name="backbone-mail-writer",
                    daemon=True,
                )
                writer.start()
                self._mail_writer = writer
            self._mail_queue.put(item)
        if not item.done.wait(self._mail_batch_wait_s):
            with self._mail_cancel_lock:
                if not item.taken:
                    item.cancelled = True
                    item.payload = None   # the row cap must bound bytes too (review residual #2)
                    item.row = None
            if item.cancelled:
                # The writer never reached this row: it is withdrawn
                # (skipped when its batch is built), so the caller's
                # rollback of the RAM twin leaves no orphan behind.
                # Never ACK an unconfirmed row.
                self._record("mail_batch_wait_timeouts")
                raise TimeoutError(
                    "mailbox operation not "
                    f"committed within {self._mail_batch_wait_s:.0f}s"
                )
            # Taken = the writer holds the mailbox lock and is about to
            # INSERT it: wait for that commit's real outcome (bounded
            # only by the writer's own sqlite busy timeout; done is set
            # in the writer's finally, so this cannot hang).
            if not item.done.wait(self._MAIL_TAKEN_WAIT_S):
                self._record("mail_batch_wait_timeouts")
                raise TimeoutError(
                    "mailbox operation "
                    f"taken by the writer but not committed within "
                    f"{self._MAIL_TAKEN_WAIT_S:.0f}s"
                )
        if item.error is not None:
            raise item.error


    def _mail_delete(self, where: str, params: tuple) -> int:
        item = _MailWrite(None, None)
        item.delete = (where, params)
        self._mail_submit(item)
        return item.result

    def _mail_notify_tap(self, row: tuple, payload: bytes) -> None:
        tap = self.journal_tap
        if tap is not None:
            # A0 tap: notify at INSERT time WITH the payload bytes
            # (copy-before-ACK for real, review A0 #4a: an ACK deleting
            # the blob later cannot un-capture them; payloads over the
            # tap's per-descriptor inline cap fall back to writer-side
            # cid fetch, MISS if this race is lost — review final B1).
            # Non-blocking, lock-free, never raises.
            tap.notify_mail(
                row[0], int(row[1]), int(row[2]), row[4], row[6],
                len(payload), payload,
            )

    def _mail_commit_rows_locked(self, rows: list) -> None:
        """Persist ``rows`` in ONE transaction + ONE commit. Caller holds
        ``self._mail_lock``."""
        candidates = set()
        try:
            self._mail_db.execute("BEGIN IMMEDIATE")
            for item in rows:
                if item.delete is not None:
                    where, params = item.delete
                    found = self._mail_db.execute(
                        f"SELECT cid FROM mailbox WHERE {where}", params).fetchall()
                    candidates.update(r[0] for r in found)
                    item.result = self._mail_db.execute(
                        f"DELETE FROM mailbox WHERE {where}", params).rowcount
                else:
                    row = item.row
                    prior = self._mail_db.execute(
                        "SELECT cid FROM mailbox WHERE run_id=? AND composer_id=? AND sequence=?",
                        row[:3]).fetchone()
                    if prior and prior[0] != row[6]:
                        candidates.add(prior[0])
                    try:
                        self._mail_restore_blob_locked(row[6], item.payload)
                    except Exception:
                        self._record("mail_blob_restore_failures")
                        raise
                    self._mail_db.execute(self._MAIL_INSERT_SQL, row)
            self._mail_db.commit()
            self._record("mail_writer_turns")
        except BaseException:
            self._mail_db.rollback()
            raise
        self._defer_collect(candidates)

    def _mail_restore_blob_locked(self, cid: str, payload: bytes) -> None:
        """Blob-restore-after-race check for one committed row. Caller
        holds ``self._mail_lock``."""
        if not self.blobs.has(cid):
            # Same put-vs-collect race as put_round: the lockless put
            # dedup-hit a file cleanup collected before we took the
            # lock. Unlike put_round there is no read-back to catch it,
            # so an unrestored blob would surface only as a recovery
            # error after the next restart. Restore under the lock
            # (the row now references the cid, so no collector can
            # take it again).
            self._record("mail_blob_restored_after_race")
            self.blobs.put(payload)

    def _mail_writer_loop(self) -> None:
        """Single mailbox writer: drains the queue in batches of at most
        ``MESH_BACKBONE_MAIL_BATCH_ROWS`` rows or ``MESH_BACKBONE_MAIL_BATCH_MS``
        after the first row arrived, one lock hold + one commit per batch.
        Survives every exception (callers get it via their item), exits on
        the stop sentinel that ``close`` enqueues behind the last row."""
        q = self._mail_queue
        stop = self._MAIL_STOP
        while True:
            first = q.get()
            if first is stop:
                return
            batch = [first]
            stopping = False
            deadline = time.monotonic() + self._mail_batch_s
            while len(batch) < self._mail_batch_rows:
                remaining = deadline - time.monotonic()
                try:
                    if remaining <= 0:
                        item = q.get_nowait()
                    else:
                        item = q.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is stop:
                    stopping = True
                    break
                batch.append(item)
            self._mail_flush_batch(batch)
            if stopping:
                return

    def _mail_flush_batch(self, batch: list) -> None:
        live: list = []
        try:
            with self._mail_lock:
                # Withdraw rows whose callers gave up (timeout / close):
                # their RAM twins are rolled back, so landing them would
                # leave orphan rows with no counters and no tap capture.
                # Marking the rest TAKEN here, under the mailbox lock, is
                # what makes a late caller wait for the imminent commit.
                with self._mail_cancel_lock:
                    for it in batch:
                        if it.cancelled:
                            self._record("mail_batch_cancelled")
                        else:
                            self.metrics["mail_writer_wait_ms_max"] = max(
                                self.metrics.get("mail_writer_wait_ms_max", 0.0),
                                (time.monotonic() - it.enqueued) * 1000)
                            it.taken = True
                            live.append(it)
                if not live:
                    return
                try:
                    self._mail_commit_rows_locked(live)
                except Exception as exc:  # noqa: BLE001
                    self._record("mail_batch_failures")
                    if len(live) == 1 or isinstance(exc, sqlite3.ProgrammingError):
                        # One row: nothing to split. ProgrammingError: the
                        # connection is closed (shutdown race) -- retrying
                        # per row would only repeat the failure N times.
                        for it in live:
                            it.error = self._mail_error_copy(exc)
                        logger.exception("mailbox persist of %d row(s) failed", len(live))
                        return
                    # A whole-batch failure blames every caller for one bad
                    # row; retry row by row (legacy semantics) so only the
                    # rows that really cannot be written fail, and log once.
                    logger.warning(
                        "mailbox batch of %d rows failed (%r); retrying per row",
                        len(live), exc,
                    )
                    try:
                        self._mail_db.rollback()
                    except Exception:  # noqa: BLE001
                        pass
                    for it in live:
                        try:
                            self._mail_commit_rows_locked([it])
                        except Exception as exc2:  # noqa: BLE001
                            it.error = self._mail_error_copy(exc2)
                            logger.exception("mailbox row persist failed")
                    live = [it for it in live if it.error is None]
                # Committed. The restore check is per row and its failure
                # (e.g. ENOSPC re-creating the blob) is that row's alone:
                # the batch is never re-committed or reported as failed.
                for it in live:
                    if it.delete is not None:
                        continue
                    try:
                        self._mail_restore_blob_locked(it.row[6], it.payload)
                    except Exception as exc3:  # noqa: BLE001
                        self._record("mail_blob_restore_failures")
                        it.error = self._mail_error_copy(exc3)
                        logger.exception(
                            "mailbox row %s/%s seq %s committed but its blob "
                            "could not be restored", it.row[0], it.row[1], it.row[2],
                        )
            self._record("mail_batches")
            live = [it for it in live if it.delete is None]
            self._record("mail_batch_rows", float(len(live)))
            if len(live) > self.metrics.get("mail_batch_rows_max", 0.0):
                self.metrics["mail_batch_rows_max"] = float(len(live))
            # Outside the index lock, before the waiters are released.
            for it in live:
                if it.error is None:
                    try:
                        self._mail_notify_tap(it.row, it.payload)
                    except Exception:  # noqa: BLE001 - observe-only
                        logger.exception("journal tap notify_mail failed (ignored)")
        except BaseException as exc:  # noqa: BLE001 - never leave a waiter hanging
            for it in batch:
                if it.error is None:
                    it.error = self._mail_error_copy(exc)
            logger.exception("mailbox writer batch failed")
        finally:
            for it in batch:
                it.done.set()

    def _mail_writer_shutdown(self, timeout: float | None = None) -> None:
        """Flush every enqueued row (or fail its waiter) BEFORE the sqlite
        connection closes: the old process died with "Cannot operate on a
        closed database" from other threads at shutdown. Idempotent."""
        with self._mail_enqueue_lock:
            if self._mail_closed:
                return
            self._mail_closed = True
            writer = self._mail_writer
            if writer is not None and writer.is_alive():
                self._mail_queue.put(self._MAIL_STOP)
        if writer is not None and writer.is_alive():
            writer.join(self._mail_batch_wait_s if timeout is None else timeout)
            if writer.is_alive():
                self._record("mail_writer_shutdown_timeouts")
                logger.error("mailbox writer did not drain within the close deadline")
        if writer is not None and writer.is_alive():
            return
        # Anything still queued (writer wedged, or rows enqueued before the
        # writer ever started) fails its caller instead of hanging.
        closed_err = RuntimeError("BackboneStore closed before the mailbox row was committed")
        while True:
            try:
                item = self._mail_queue.get_nowait()
            except queue.Empty:
                break
            if item is self._MAIL_STOP:
                continue
            with self._mail_cancel_lock:
                item.cancelled = True
                item.payload = None
                item.row = None
            item.error = self._mail_error_copy(closed_err)
            item.done.set()

    def delete_mail(
        self, *, run_id: str, composer_id: int, sequence: int
    ) -> None:
        """Delete ONE mailbox row (superseded rap consensus prune).

        Without this the RAM-only prune resurrected every superseded
        multi-MB consensus on relay restart, and cleanup never removed them
        until TTL. Targeted and additive; ack/TTL paths are unchanged.
        """
        self._delete_mail_rows(run_id=run_id, composer_id=composer_id,
                               where="sequence=?", params=(int(sequence),))

    def _delete_mail_rows(self, *, run_id: str, composer_id: int,
                          where: str, params: tuple) -> int:
        return self._mail_delete(
            f"run_id=? AND composer_id=? AND {where}",
            (run_id, int(composer_id), *params))

    def delete_mail_many(
        self, *, run_id: str, composer_id: int, sequences
    ) -> int:
        """Delete several rows of one composer (the topic-cap eviction of
        ``_store_mailbox_item``): one transaction per chunk, blobs
        collected. The persisted twin of an in-memory eviction -- without
        it the lane-home's step-heartbeat rows outlived their cap forever
        (170k rows / +19k per hour on relay_d, start022)."""
        seqs = [int(s) for s in sequences]
        removed = 0
        for start in range(0, len(seqs), 500):
            chunk = seqs[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            removed += self._delete_mail_rows(
                run_id=run_id, composer_id=composer_id,
                where=f"sequence IN ({marks})", params=tuple(chunk),
            )
        if removed:
            self._record("mail_deleted", float(removed))
        return removed

    def delete_mail_below(
        self, *, run_id: str, composer_id: int, sequence: int
    ) -> int:
        """Delete every row of one composer with ``sequence`` below the
        given one (the recovery sweep of an over-cap topic slot)."""
        removed = self._delete_mail_rows(
            run_id=run_id, composer_id=composer_id,
            where="sequence<?", params=(int(sequence),),
        )
        if removed:
            self._record("mail_deleted", float(removed))
        return removed

    def count_mail(self, *, run_id: str, composer_id: int) -> int:
        """Persisted rows of one composer's mailbox."""
        with self._mail_lock:
            row = self._mail_db.execute(
                "SELECT COUNT(*) FROM mailbox WHERE run_id=? AND composer_id=?",
                (run_id, int(composer_id)),
            ).fetchone()
        return int(row[0]) if row else 0

    def ack_mail(self, *, run_id: str, composer_id: int, through: int) -> int:
        """Drop everything the consumer installed, then any orphaned blobs."""
        if through <= 0:
            return 0
        removed = self._delete_mail_rows(run_id=run_id, composer_id=composer_id,
                                         where="sequence<=?", params=(int(through),))
        if removed:
            self._record("mail_acked", float(removed))
        return removed

    def _mail_fetch(self, sql, params=()):
        with self._mail_lock:
            return self._mail_db.execute(sql, params).fetchall()

    def _collect_blobs(self, candidates: set) -> None:
        """Schedule collection; safe even inside an uncommitted index write.

        The worker must acquire the index lock after the caller releases it,
        so it sees the caller's committed roots. No serving thread unlinks.
        """
        self._defer_collect(candidates)

    def _defer_collect(self, candidates):
        candidates = {str(cid) for cid in candidates if str(cid).startswith("b2:")}
        if not candidates:
            return
        with self._blob_collect_lock:
            if self._blob_collect_closed:
                return
            if self._blob_collect_thread is None:
                worker = threading.Thread(target=self._blob_collector_loop,
                                          name="backbone-blob-collector", daemon=True)
                worker.start()
                self._blob_collect_thread = worker
            self._record("blob_collect_deferred", len(candidates))
            self._blob_collect_queue.put(candidates)

    _BLOB_ROOTS = (
        ("dyn_publication_blobs", "storage_cid", ""),
        ("rounds", "cid", ""), ("rap_consensus", "cid", ""),
        ("promotion_escrow", "cid", ""), ("bundles", "cid", ""),
        ("trunk_records", "delta_cid", ""), ("trunk_blobs", "cid", ""),
        ("trunk_packets", "cid", ""),
        ("trunk_versions", "blob_cid", " AND blob_retained=1"),
        ("trunk_absolutes", "cid", ""), ("trunk_checkpoint_cids", "cid", ""),
        ("keyframe_heads", "cid", ""),
    )
    _BLOB_REFERENCED_SQL = "SELECT " + " OR ".join(
        f"EXISTS(SELECT 1 FROM {table} WHERE {col}=?{extra})"
        for table, col, extra in _BLOB_ROOTS
    )

    _ALL_BLOB_ROOTS = tuple((f"idx.{table}", col, extra) for table, col, extra in _BLOB_ROOTS) + (
        ("mail.mailbox", "cid", ""), ("evl.expert_log", "cid", ""),
        ("evl.expert_snapshots", "cid", ""), ("evl.evl_cache", "cid", ""),
    )
    _ALL_BLOB_REFERENCED_SQL = "SELECT " + " OR ".join(
        f"EXISTS(SELECT 1 FROM {table} WHERE {col}=?{extra})"
        for table, col, extra in _ALL_BLOB_ROOTS
    )

    @classmethod
    def blob_root_specs(cls) -> tuple[tuple[str, str, str], ...]:
        """Authoritative ``(alias.table, cid_col, extra_where)`` roots shared by GC and offloader capture."""
        out: list[tuple[str, str, str]] = list(cls._ALL_BLOB_ROOTS)
        seen = set(out)
        for table, col, extra in cls._BLOB_ROOTS:
            entry = (f"idx.{table}", col, extra)
            if entry not in seen:
                out.append(entry)
                seen.add(entry)
        return tuple(out)

    @classmethod
    def enumerate_referenced_blobs(
        cls,
        main_db_path: str | Path,
        *,
        mail_db_path: str | Path | None = None,
        evl_db_path: str | Path | None = None,
        timeout_s: float = 0.5,
        strict: bool = False,
        immutable: bool = False,
    ) -> dict[str, int] | None:
        """Return ``{cid_str: nbytes}`` for every blob referenced across all store root tables.

        Reads the main index, mail, and EVL SQLite databases read-only without walking ``blobs/``.
        Returns ``None`` when ``main_db_path`` does not exist or has none of the recognized root tables.
        Raises ``ValueError`` if ``blob_root_specs()`` names an unknown database alias, and raises
        ``RuntimeError`` on SQLite open/query errors when ``strict=True``.
        """
        main_p = Path(main_db_path)
        if not main_p.is_file():
            return None
        mail_p = Path(mail_db_path) if mail_db_path is not None else Path(cls._mail_db_path(str(main_p)))
        evl_p = Path(evl_db_path) if evl_db_path is not None else Path(cls._evl_db_path(str(main_p)))
        alias_paths: dict[str, Path] = {"idx": main_p, "mail": mail_p, "evl": evl_p}

        by_alias: dict[str, list[tuple[str, str, str]]] = {}
        for full_table, col, extra in cls.blob_root_specs():
            if "." not in full_table:
                raise ValueError(f"Unqualified blob root table {full_table!r}; expected '<alias>.<table>'")
            alias, tbl = full_table.split(".", 1)
            if alias not in alias_paths:
                raise ValueError(f"Unknown blob root database alias {alias!r} for {full_table!r}")
            by_alias.setdefault(alias, []).append((tbl, col, extra))

        cids: dict[str, int] = {}
        recognized = False
        busy_ms = max(50, int(float(timeout_s) * 1000))
        open_timeout = max(0.05, float(timeout_s))

        for alias, specs in by_alias.items():
            db_path = alias_paths[alias]
            if not db_path.is_file():
                if alias == "idx":
                    return None
                continue
            con: sqlite3.Connection | None = None
            try:
                uri = f"file:{db_path}?mode=ro&immutable=1" if immutable else f"file:{db_path}?mode=ro"
                con = sqlite3.connect(uri, uri=True, timeout=open_timeout)
                con.execute("PRAGMA query_only = ON")
                if not immutable:
                    con.execute(f"PRAGMA busy_timeout = {busy_ms}")
                tables = {
                    row[0]
                    for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                for tbl, col, extra in specs:
                    if tbl not in tables:
                        continue
                    if alias == "idx":
                        recognized = True
                    cols = {r[1] for r in con.execute(f"PRAGMA table_info({tbl})").fetchall()}
                    if col not in cols:
                        continue
                    size_col = "nbytes" if "nbytes" in cols else ("blob_bytes" if "blob_bytes" in cols else None)
                    where_sql = f"{col} IS NOT NULL AND {col} != ''{extra}"
                    sql = (
                        f"SELECT {col}, {size_col} FROM {tbl} WHERE {where_sql}"
                        if size_col is not None
                        else f"SELECT {col}, 0 FROM {tbl} WHERE {where_sql}"
                    )
                    for cid, nb in con.execute(sql):
                        if not cid:
                            continue
                        c = cid.hex() if isinstance(cid, (bytes, bytearray)) else str(cid)
                        if c:
                            cids[c] = max(cids.get(c, 0), int(nb or 0))
            except sqlite3.Error as exc:
                if strict:
                    raise RuntimeError(f"failed reading blob roots from {db_path}: {exc}") from exc
                if alias == "idx":
                    return None
            finally:
                if con is not None:
                    try:
                        con.close()
                    except sqlite3.Error:
                        pass

        if not recognized:
            return None
        return cids

    def _blob_referenced(self, cid):
        if self._blob_ref_db is not None:
            return self._blob_ref_db.execute(
                self._ALL_BLOB_REFERENCED_SQL, (cid,) * len(self._ALL_BLOB_ROOTS)
            ).fetchone()[0]
        # Independent :memory: connections cannot be attached to the reader.
        return (self._db.execute(self._BLOB_REFERENCED_SQL,
                                 (cid,) * len(self._BLOB_ROOTS)).fetchone()[0]
                or self._mail_db.execute("SELECT 1 FROM mailbox WHERE cid=? LIMIT 1",
                                         (cid,)).fetchone()
                or self._evl_references(cid))

    def dyn_cpu_contribution(self,binding,pid,inc,sequence,*,prepared=None,quota=None):
        """Durable preparation index, never accepted-set or replay authority.

        E's existing stream/sequence vector locates the original signed packet.
        Its signature, all G/T2/T5 sources and the accepted root are independently
        checked again at the actual E CAS. Changed bytes cannot replace an
        ambiguous or expired original packet under this identity.
        """
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        context = cbor.encode(S.binding_of(binding))
        with self._dyn_prepare_lock,self._lock:
            self._db.execute('CREATE TABLE IF NOT EXISTS dyn_cpu_contribution '
                '(binding BLOB NOT NULL,pid TEXT NOT NULL,inc INTEGER NOT NULL,sequence INTEGER NOT NULL,'
                'packet BLOB NOT NULL,payload BLOB NOT NULL,PRIMARY KEY(binding,pid,inc,sequence))')
            old = self._db.execute('SELECT packet,payload FROM dyn_cpu_contribution '
                'WHERE binding=? AND pid=? AND inc=? AND sequence=?',(context,pid,inc,sequence)).fetchone()
            if prepared is not None:
                signed,payload = prepared
                cids = (ids.cid(signed),ids.cid(payload))
                if old is not None and tuple(old) != cids:
                    raise DynError(D.PAYLOAD_FORK,'CPU stream/sequence preparation changed')
                self.dyn_stage_preparations(binding,[('cpu-contribution',signed),('cpu-contribution-payload',payload)],
                    participant=pid,quota=quota,refs=[])
                self._db.execute('INSERT OR IGNORE INTO dyn_cpu_contribution VALUES (?,?,?,?,?,?)',
                    (context,pid,inc,sequence,*cids))
                self._db.commit()
                old = cids
            if old is None:
                raise DynError(D.REFUSED_PREDECESSOR,'original CPU stream/sequence packet unavailable')
            return tuple(self.dyn_read_blob(binding,cid) for cid in old)

    def dyn_stage_preparations(self, binding, items, *, participant, quota, refs, before_pin=None, budget=None, verify_existing=True):
        """C-RC2-36: reserve a participant's complete batch before pinning bytes.

        Trusted local preparations without this API stay conservative pins.
        Repeated writes refresh age without charging that participant twice.
        Distinct participants share a pin, with separate charges/references.
        """
        from concurrent.futures import ThreadPoolExecutor
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        context = cbor.encode(S.binding_of(binding))
        for _kind, raw in items:
            if not isinstance(raw, bytes):
                raise DynError(D.RECORD_REJECTED, 'blob is not bytes')
        if len(items) >= 4:
            def _hash_chunk(chunk):
                out = []
                with ids.digesting_scope():
                    for kind, raw in chunk:
                        cid = ids.cid(raw)
                        out.append((cid, kind, raw, self.blobs.cid_of(raw)))
                return out
            workers = min(8, len(items))
            batch = []
            storage_cids = {}
            with ThreadPoolExecutor(workers, thread_name_prefix='dyn-prep-hash') as pool:
                chunks = [items[i::workers] for i in range(workers)]
                hashed = [fut.result() for fut in [pool.submit(_hash_chunk, c) for c in chunks]]
            # Preserve exact input order
            by_pos = [None] * len(items)
            for w_idx, res in enumerate(hashed):
                for j, entry in enumerate(res):
                    by_pos[w_idx + j * workers] = entry
            for cid, kind, raw, scid in by_pos:
                batch.append((cid, kind, raw))
                storage_cids[cid] = scid
        else:
            batch = []
            storage_cids = {}
            for kind, raw in items:
                cid = ids.cid(raw)
                batch.append((cid, kind, raw))
                storage_cids[cid] = self.blobs.cid_of(raw)
        unique = {cid: raw for cid, _, raw in batch}
        def _prepare_lock():
            return self._dyn_prepare_lock if budget is None else budget.locked(self._dyn_prepare_lock)

        def _index_lock():
            return self._lock if budget is None else budget.locked(self._lock)

        if len(batch) > 1 and before_pin is None:
            unique_cids = list(unique.keys())
            new_bytes = sum(len(raw) for cid, raw in unique.items()
                if not os.path.exists(self.blobs._path(storage_cids[cid])))
            with _prepare_lock():
                if budget is not None:
                    budget.check()
                with _index_lock():
                    used = self._db.execute('SELECT COALESCE(SUM(s.nbytes),0) FROM dyn_publication_staging s '
                        'WHERE s.binding=? AND s.participant=? AND s.committed=0',
                        (context, participant)).fetchone()[0]
                    existing_for_pid = {}
                    existing_blobs = {}
                    existing_any_staging = set()
                    for off in range(0, len(unique_cids), 400):
                        chunk = unique_cids[off:off + 400]
                        ph = ','.join('?' for _ in chunk)
                        for row_cid, raw_refs in self._db.execute(
                            f'SELECT cid,refs FROM dyn_publication_staging '
                            f'WHERE binding=? AND participant=? AND cid IN ({ph})',
                            (context, participant, *chunk),
                        ):
                            existing_for_pid[bytes(row_cid)] = raw_refs
                        for row_cid, row_kind in self._db.execute(
                            f'SELECT cid,kind FROM dyn_publication_blobs '
                            f'WHERE binding=? AND cid IN ({ph})',
                            (context, *chunk),
                        ):
                            existing_blobs[bytes(row_cid)] = str(row_kind)
                        for (row_cid,) in self._db.execute(
                            f'SELECT DISTINCT cid FROM dyn_publication_staging '
                            f'WHERE binding=? AND cid IN ({ph})',
                            (context, *chunk),
                        ):
                            existing_any_staging.add(bytes(row_cid))
                    additional = sum(
                        len(raw) for cid, raw in unique.items() if cid not in existing_for_pid
                    )
                    if used + additional > quota:
                        self._record('dyn_staging_quota_refusals')
                        raise DynError(D.REFUSED_CAPACITY, 'participant staging quota exceeded')
                    if self.blobs.size_bytes() + new_bytes > self.max_bytes:
                        self._record('dyn_staging_capacity_refusals')
                        raise DynError(D.REFUSED_CAPACITY, 'relay staging capacity exceeded')
                    now = time.time()
                    stage_rows = []
                    promote_kinds = []
                    seen_stage = set()
                    for cid, item_kind, raw in batch:
                        if cid in seen_stage:
                            continue
                        seen_stage.add(cid)
                        if (
                            existing_blobs.get(cid) == 'accepted-closure'
                            and str(item_kind) != 'accepted-closure'
                        ):
                            promote_kinds.append((str(item_kind), context, cid))
                        old_refs = existing_for_pid.get(cid)
                        if old_refs is None and cid in existing_blobs and cid not in existing_any_staging:
                            continue
                        all_refs = cbor.decode(old_refs) if old_refs is not None else []
                        all_refs += [ref for ref in refs if ref not in all_refs]
                        stage_rows.append((context, cid, participant, now, storage_cids[cid], len(raw), cbor.encode(all_refs)))
                    if stage_rows or promote_kinds:
                        with self._durable_transaction():
                            if promote_kinds:
                                self._db.executemany(
                                    "UPDATE dyn_publication_blobs SET kind=? "
                                    "WHERE binding=? AND cid=? AND kind='accepted-closure'",
                                    promote_kinds,
                                )
                            if stage_rows:
                                self._db.executemany(
                                    'INSERT INTO dyn_publication_staging '
                                    '(binding,cid,participant,last_write,storage_cid,nbytes,refs) VALUES (?,?,?,?,?,?,?) '
                                    'ON CONFLICT(binding,cid,participant) DO UPDATE SET last_write=excluded.last_write,refs=excluded.refs',
                                    stage_rows,
                                )
            # Release both _dyn_prepare_lock and _lock across multi-GiB disk I/O
            # and readback verification. Attribution rows already protect these
            # CIDs from reclamation, and dyn_stage_blobs_batch re-acquires
            # _dyn_prepare_lock only for blobs not yet persisted.
            by_kind = {}
            for cid, kind, raw in batch:
                by_kind.setdefault(kind, []).append((cid, raw))
            for kind, kind_items in by_kind.items():
                if budget is not None:
                    budget.check()
                self.dyn_stage_blobs_batch(binding, kind, kind_items, verify_existing=verify_existing)
            if budget is not None:
                budget.check()
            with _index_lock():
                self.metrics['dyn_staging_bytes'] = float(self._db.execute(
                    'SELECT COALESCE(SUM(nbytes),0) FROM dyn_publication_staging '
                    'WHERE binding=? AND committed=0', (context,)).fetchone()[0])
            return [cid for cid, _, _ in batch]
        with _prepare_lock(), _index_lock():
            used = self._db.execute('SELECT COALESCE(SUM(s.nbytes),0) FROM dyn_publication_staging s '
                'WHERE s.binding=? AND s.participant=? AND s.committed=0',
                (context, participant)).fetchone()[0]
            additional = 0
            for cid, raw in unique.items():
                old = self._db.execute('SELECT 1 FROM dyn_publication_staging '
                    'WHERE binding=? AND cid=? AND participant=?', (context, cid, participant)).fetchone()
                if old is None:
                    additional += len(raw)
            if used+additional > quota:
                self._record('dyn_staging_quota_refusals')
                raise DynError(D.REFUSED_CAPACITY, 'participant staging quota exceeded')
            # Capacity and the attribution row name the same immutable input.
            # The file publication and physical readback verify it separately.
            new_bytes = sum(len(raw) for cid, raw in unique.items()
                if not os.path.exists(self.blobs._path(storage_cids[cid])))
            if self.blobs.size_bytes()+new_bytes > self.max_bytes:
                self._record('dyn_staging_capacity_refusals')
                raise DynError(D.REFUSED_CAPACITY, 'relay staging capacity exceeded')
            result = []
            for cid, kind, raw in batch:
                # Once a pin begins, finish its attribution, fsync and readback.
                # A cancelled caller must release the writer before the next pin.
                if budget is not None:
                    budget.check()
                if before_pin is not None:
                    before_pin()
                # Persist attribution BEFORE pin creation, including fsync failures.
                old = self._db.execute('SELECT refs FROM dyn_publication_staging '
                    'WHERE binding=? AND cid=? AND participant=?', (context, cid, participant)).fetchone()
                if old is None and self._db.execute('SELECT 1 FROM dyn_publication_blobs '
                        'WHERE binding=? AND cid=?', (context, cid)).fetchone() is not None and not self._db.execute(
                        'SELECT 1 FROM dyn_publication_staging WHERE binding=? AND cid=?', (context, cid)).fetchone():
                    # A pre-existing conservative pin may already be committed.
                    result.append(self._dyn_stage_blob(binding, kind, raw))
                    continue
                all_refs = cbor.decode(old[0]) if old else []
                all_refs += [ref for ref in refs if ref not in all_refs]
                with self._durable_transaction():
                    self._db.execute('INSERT INTO dyn_publication_staging '
                        '(binding,cid,participant,last_write,storage_cid,nbytes,refs) VALUES (?,?,?,?,?,?,?) '
                        'ON CONFLICT(binding,cid,participant) DO UPDATE SET last_write=excluded.last_write,refs=excluded.refs',
                        (context, cid, participant, time.time(), storage_cids[cid], len(raw), cbor.encode(all_refs)))
                result.append(self._dyn_stage_blob(binding, kind, raw))
            self.metrics['dyn_staging_bytes'] = float(self._db.execute(
                'SELECT COALESCE(SUM(nbytes),0) FROM dyn_publication_staging '
                'WHERE binding=? AND committed=0', (context,)).fetchone()[0])
            return result

    def dyn_reference_preparations(self, binding, cids, ref, *, committed=False, participant=None):
        """Persist the operation identity before T.commit, including lost replies."""
        from mesh.control import schema as S
        from mesh.wire import cbor
        context = cbor.encode(S.binding_of(binding))
        with self._dyn_prepare_lock, self._lock, self._durable_transaction():
            for cid in cids:
                rows = self._db.execute('SELECT participant,refs FROM dyn_publication_staging '
                    'WHERE binding=? AND cid=?' + ('' if participant is None else ' AND participant=?'),
                    (context, cid) if participant is None else (context, cid, participant)).fetchall()
                for owner, raw_refs in rows:
                    refs = cbor.decode(raw_refs)
                    if ref not in refs:
                        refs.append(ref)
                    self._db.execute('UPDATE dyn_publication_staging SET refs=?,committed=MAX(committed,?) '
                        'WHERE binding=? AND cid=? AND participant=?',
                        (cbor.encode(refs), int(committed), context, cid, owner))

    def dyn_reclaim_preparations(self, binding, *, ttl_s, reference_committed, now=None):
        """C-RC2-36: reclaim expired UNCOMMITTED attributions and their last pin.

        All local publication commits share _dyn_prepare_lock. The callback
        checks durable operation references after restart/lost replies. If the
        authority read fails, no pins are removed. Committed pins never expire.
        """
        from mesh.control import schema as S
        from mesh.wire import cbor
        context = cbor.encode(S.binding_of(binding))
        now = time.time() if now is None else now
        removed, nbytes, candidates = 0, 0, set()
        with self._dyn_prepare_lock, self._lock:
            rows = self._db.execute('SELECT s.cid,s.participant,s.refs,s.storage_cid,s.nbytes '
                'FROM dyn_publication_staging s '
                'WHERE s.binding=? AND s.committed=0 AND s.last_write<=?', (context, now-ttl_s)).fetchall()
            # Complete ALL authority reads before the first local mutation.
            decisions = [(row, reference_committed(cbor.decode(row[2]))) for row in rows]
            with self._durable_transaction():
                unpinned = {}
                for (cid, participant, refs, storage_cid, size), committed in decisions:
                    if committed:
                        self._db.execute('UPDATE dyn_publication_staging SET committed=1 '
                            'WHERE binding=? AND cid=? AND participant=?', (context, cid, participant))
                    else:
                        # Attribution also covers a crash/fsync failure before
                        # the dynamic blob index exists. Such orphan bytes have
                        # no committed reference and still consume quota.
                        self._db.execute('DELETE FROM dyn_publication_staging '
                            'WHERE binding=? AND cid=? AND participant=?', (context, cid, participant))
                        removed += 1
                        nbytes += size
                        unpinned[cid] = storage_cid
                for cid, storage_cid in unpinned.items():
                    if self._db.execute('SELECT 1 FROM dyn_publication_staging '
                            'WHERE binding=? AND cid=?', (context, cid)).fetchone():
                        continue
                    try:
                        raw = self.blobs.get(storage_cid)
                    except FileNotFoundError:
                        raw = None
                    if raw is not None:
                        self._db.execute('DELETE FROM dyn_publication_records '
                            'WHERE binding=? AND kind=? AND record=?', (context, 'mailbox', raw))
                    self._db.execute('DELETE FROM dyn_publication_blobs WHERE binding=? AND cid=?', (context, cid))
                    candidates.add(storage_cid)
            self._record('dyn_staging_reclaimed_blobs', removed)
            self._record('dyn_staging_reclaimed_bytes', nbytes)
            self.metrics['dyn_staging_bytes'] = float(self._db.execute(
                'SELECT COALESCE(SUM(s.nbytes),0) FROM dyn_publication_staging s '
                'WHERE s.binding=? AND s.committed=0',
                (context,)).fetchone()[0])
        self._collect_blobs(candidates)
        return removed

    def _sqlite_wal_checkpoint_enabled(self) -> bool:
        raw = os.environ.get("MESH_SQLITE_WAL_CHECKPOINT", "1").strip().lower()
        enabled = raw not in ("0", "false", "no", "off")
        if not getattr(self, "_wal_ckpt_logged", False):
            self._wal_ckpt_logged = True
            max_b = int(os.environ.get("MESH_SQLITE_WAL_MAX_BYTES", str(4 << 20)))
            interval_s = float(os.environ.get("MESH_SQLITE_WAL_CHECKPOINT_INTERVAL_S", "60.0"))
            logger.info(
                "SQLITE_WAL_CHECKPOINT enabled=%d max_bytes=%d interval_s=%.1f",
                int(enabled),
                max_b,
                interval_s,
            )
        return enabled

    def _apply_wal_limits(self, conn: sqlite3.Connection) -> None:
        if not self._sqlite_wal_checkpoint_enabled():
            return
        max_b = max(64 << 10, int(os.environ.get("MESH_SQLITE_WAL_MAX_BYTES", str(4 << 20))))
        try:
            conn.execute(f"PRAGMA journal_size_limit={max_b}")
            conn.execute("PRAGMA wal_autocheckpoint=256")
        except sqlite3.Error:
            pass

    def checkpoint_wals(self, *, force: bool = False) -> dict[str, object]:
        """Periodically truncate WAL files for idx, mail, and evl SQLite databases.

        Without periodic TRUNCATE checkpoints and journal_size_limit, SQLite WAL files
        stay at their high-water mark and can grow without bound under sustained writes.
        Controlled by kill switch ``MESH_SQLITE_WAL_CHECKPOINT`` (default 1).
        """
        if not self._sqlite_wal_checkpoint_enabled():
            return {"checkpointed": False}
        now = time.monotonic()
        interval_s = max(1.0, float(os.environ.get("MESH_SQLITE_WAL_CHECKPOINT_INTERVAL_S", "60.0")))
        last = getattr(self, "_last_wal_checkpoint_at", 0.0)
        if not force and (now - last) < interval_s:
            return {"checkpointed": False, "throttled": True}
        self._last_wal_checkpoint_at = now
        results: dict[str, object] = {"checkpointed": True}
        for name, lock, conn in (
            ("idx", self._lock, self._db),
            ("mail", self._mail_lock, self._mail_db),
            ("evl", self._evl_lock, self._evl_db),
        ):
            try:
                with lock:
                    row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    results[name] = tuple(row) if row is not None else None
            except sqlite3.Error as exc:
                results[name] = f"err:{exc}"
        return results

    _OFFLOAD_GC_HOLD_LOCK = ".offload_gc_hold.lock"

    @contextmanager
    def _try_offload_gc_lock(self):
        """Acquire non-blocking exclusive lock against checkpoint_offload relay capture.

        Yields True if GC may proceed, or False if an offload snapshot of this relay store
        is currently holding a shared lock.
        """
        if self.path == ":memory:":
            yield True
            return
        lock_path = Path(self.path).resolve().parent / self._OFFLOAD_GC_HOLD_LOCK
        fd = -1
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                fd = -1
                yield False
                return
            yield True
        finally:
            if fd >= 0:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def set_sealed_blob_gc(self, enabled: bool | None) -> None:
        """Set sealed RunObject blob-collection policy (Item 3c / U7).

        A sealed policy decides: ``MESH_RELAY_BLOB_GC`` in the environment is read only by a relay
        that holds no sealed policy (design ruling, design ruling: no environment variable
        decides beside a sealed value; the variable used to switch a sealed collection off).
        """
        self._sealed_blob_gc = None if enabled is None else bool(enabled)
        self._relay_blob_gc_logged = False

    def _relay_blob_gc_enabled(self) -> bool:
        raw_env = os.environ.get("MESH_RELAY_BLOB_GC")
        if getattr(self, "_sealed_blob_gc", None) is not None:
            enabled = bool(self._sealed_blob_gc)
            source = "sealed_policy"
        elif raw_env is not None and raw_env.strip() != "":
            enabled = raw_env.strip().lower() not in ("0", "false", "no", "off")
            source = "env"
        else:
            enabled = False
            source = "default"
        if not getattr(self, "_relay_blob_gc_logged", False):
            self._relay_blob_gc_logged = True
            logger.info("RELAY_BLOB_GC enabled=%s source=%s", int(enabled), source)
        return enabled

    @staticmethod
    def _detect_protected_blob_kind(raw: bytes) -> str | None:
        """Inspect blob bytes by content (never trusting old DB labels) for committed state kinds."""
        import struct
        from mesh.control import schema as S
        from mesh.wire import cbor, envelope
        from mesh.wire.status import DynError

        try:
            S.BLOCK_STATE_PAGE.decode(raw)
            return "block-state-page"
        except (DynError, cbor.CanonicalError, TypeError, ValueError, KeyError):
            pass
        try:
            S.BLOCK_STATE_PAGES.decode(raw)
            return "block-state-page"
        except (DynError, cbor.CanonicalError, TypeError, ValueError, KeyError):
            pass
        try:
            from .dyn_handlers import publication as E
            E.HEAD.decode(raw)
            return "head"
        except (DynError, cbor.CanonicalError, TypeError, ValueError, KeyError):
            pass
        if len(raw) > 4:
            hdr_len = struct.unpack(">I", raw[:4])[0]
            if 0 < hdr_len < len(raw) - 4:
                try:
                    from .dyn_handlers import publication as E
                    opened = envelope.open_envelope(raw[4:4 + hdr_len])
                    E.EVL_HEADER.validate(opened["_body"])
                    return "evl-frame"
                except (DynError, cbor.CanonicalError, TypeError, ValueError, KeyError):
                    pass
        return None

    @staticmethod
    def _extract_referenced_cids(raw: bytes) -> frozenset[bytes]:
        """Extract every Mesh CID referenced inside a blob or record by content."""
        import struct
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError

        # Fast path for state pages: v5 index pages carry explicit data_cids;
        # leaf data pages carry only opaque state bytes and no child page CIDs.
        try:
            page = S.BLOCK_STATE_PAGE.decode(raw)
            if isinstance(page, dict):
                if page.get("v") == 5 and page.get("kind") == "index":
                    return frozenset(c for c in page.get("data_cids", ()) if ids.is_cid(c))
                return frozenset()
        except (DynError, cbor.CanonicalError, TypeError, ValueError, KeyError):
            pass

        found: set[bytes] = set()

        def _visit(val, depth: int) -> None:
            if depth > 16:
                return
            if isinstance(val, dict):
                for k, item in val.items():
                    if k == "data" and isinstance(item, bytes) and len(item) > 65536:
                        continue
                    _visit(item, depth + 1)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _visit(item, depth + 1)
            elif isinstance(val, bytes):
                if ids.is_cid(val):
                    found.add(val)
                elif len(val) >= 4:
                    decoded = False
                    try:
                        inner = cbor.decode(val, max_size=max(len(val), 1 << 20))
                        decoded = True
                        _visit(inner, depth + 1)
                    except (DynError, cbor.CanonicalError, TypeError, ValueError):
                        pass
                    if not decoded and len(val) > 4:
                        n = struct.unpack(">I", val[:4])[0]
                        if 0 < n < len(val) - 4:
                            for part in (val[4:4 + n], val[4 + n:]):
                                try:
                                    _visit(cbor.decode(part, max_size=max(len(part), 1 << 20)), depth + 1)
                                except (DynError, cbor.CanonicalError, TypeError, ValueError):
                                    pass

        decoded_top = False
        try:
            top = cbor.decode(raw, max_size=max(len(raw), 1 << 20))
            decoded_top = True
            _visit(top, 0)
        except (DynError, cbor.CanonicalError, TypeError, ValueError):
            pass

        if not decoded_top and len(raw) > 4:
            n = struct.unpack(">I", raw[:4])[0]
            if 0 < n < len(raw) - 4:
                for part in (raw[4:4 + n], raw[4 + n:]):
                    try:
                        _visit(cbor.decode(part, max_size=max(len(part), 1 << 20)), 0)
                        decoded_top = True
                    except (DynError, cbor.CanonicalError, TypeError, ValueError):
                        pass

        if not decoded_top:
            prefix = ids.CID_PREFIX
            cid_len = len(prefix) + 32
            pos = raw.find(prefix)
            while pos != -1 and pos + cid_len <= len(raw):
                cand = raw[pos:pos + cid_len]
                if ids.is_cid(cand):
                    found.add(cand)
                pos = raw.find(prefix, pos + 1)

        return frozenset(found)

    def _gc_refs_for_blob(self, storage_cid: str) -> frozenset[bytes] | None:
        """Return cached child CIDs referenced by immutable ``storage_cid``, or None on read error."""
        from mesh.control import cache_budget as _cb
        max_bytes = _cb.cache_budget_bytes("gc_content_refs")
        cache = getattr(self, "_gc_content_refs_cache", None)
        if not isinstance(cache, _cb.ByteBoundedOrderedDict):
            cache = self._gc_content_refs_cache = _cb.ByteBoundedOrderedDict("gc_content_refs")
        if max_bytes > 0:
            cached = cache.get(storage_cid)
            if cached is not None:
                cache.move_to_end(storage_cid)
                return cached
        elif len(cache) > 0:
            cache.clear()
        try:
            raw = self.blobs.get(storage_cid)
        except FileNotFoundError:
            return frozenset()
        except (OSError, CorruptBlob):
            return None
        refs = self._extract_referenced_cids(raw)
        if max_bytes > 0:
            cost = 192 + len(storage_cid) + 88 * len(refs)
            cache.put_sized(storage_cid, refs, cost, max_bytes=max_bytes)
        return refs

    def dyn_gc_accepted_closure(
        self,
        binding,
        *,
        evict_cids: set[bytes] | None = None,
        keep_cids: set[bytes] | None = None,
        min_age_s: float = 0.0,
        now: float | None = None,
        hold_lock_acquired: bool = False,
    ) -> dict[str, int]:
        """Evict only explicitly superseded ``kind='accepted-closure'`` CIDs (``previous - keep``).

        Never sweeps arbitrary rows outside ``evict_cids``. Never trusts old ``accepted-closure``
        labels on pre-upgrade rows: verifies each candidate's own content (protecting and
        promoting state pages, heads, and EVL frames) and checks live references by content across
        ``dyn_publication_records``, non-``accepted-closure`` blobs in ``dyn_publication_blobs``,
        and ``keep_cids`` blobs, in addition to ``dyn_publication_staging``, ``dyn_cpu_contribution``,
        and ``.offload_gc_hold.lock``.
        Controlled by kill switch ``MESH_RELAY_BLOB_GC`` (default 0).
        """
        if not self._relay_blob_gc_enabled():
            return {"removed_rows": 0, "removed_bytes": 0}
        if not evict_cids:
            return {"removed_rows": 0, "removed_bytes": 0}
        keep = set(keep_cids or ())
        targets = [cid for cid in set(evict_cids) if cid not in keep]
        if not targets:
            return {"removed_rows": 0, "removed_bytes": 0}
        from mesh.control import schema as S
        from mesh.wire import cbor
        context = cbor.encode(S.binding_of(binding))
        now_s = time.time() if now is None else float(now)
        cutoff = now_s - max(0.0, float(min_age_s))
        evict_rows: list[bytes] = []
        candidates: set[str] = set()
        removed_bytes = 0
        @contextmanager
        def _already_held():
            yield True

        lock_ctx = _already_held() if hold_lock_acquired else self._try_offload_gc_lock()
        with lock_ctx as acquired:
            if not acquired:
                return {"removed_rows": 0, "removed_bytes": 0, "skipped_offload_hold": 1}
            with self._dyn_prepare_lock, self._lock:
                staged_cids: set[bytes] = set()
                cpu_contrib_cids: set[bytes] = set()
                has_cpu_contrib = (
                    self._db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dyn_cpu_contribution'"
                    ).fetchone()
                    is not None
                )
                matched_rows: list[tuple[bytes, str, int]] = []
                for off in range(0, len(targets), 400):
                    chunk = targets[off:off + 400]
                    ph = ",".join("?" for _ in chunk)
                    for (r_cid,) in self._db.execute(
                        f"SELECT DISTINCT cid FROM dyn_publication_staging "
                        f"WHERE binding=? AND cid IN ({ph})",
                        (context, *chunk),
                    ).fetchall():
                        staged_cids.add(bytes(r_cid))
                    if has_cpu_contrib:
                        for pkt, pay in self._db.execute(
                            f"SELECT packet, payload FROM dyn_cpu_contribution "
                            f"WHERE binding=? AND (packet IN ({ph}) OR payload IN ({ph}))",
                            (context, *chunk, *chunk),
                        ).fetchall():
                            cpu_contrib_cids.add(bytes(pkt))
                            cpu_contrib_cids.add(bytes(pay))
                    for raw_cid, storage_cid, nbytes in self._db.execute(
                        f"SELECT cid, storage_cid, nbytes FROM dyn_publication_blobs "
                        f"WHERE binding=? AND kind='accepted-closure' AND cid IN ({ph})",
                        (context, *chunk),
                    ).fetchall():
                        matched_rows.append((bytes(raw_cid), str(storage_cid), int(nbytes or 0)))

                pre_candidates: list[tuple[bytes, str, int]] = []
                for cid_b, storage_cid, nbytes in matched_rows:
                    if cid_b in keep or cid_b in staged_cids or cid_b in cpu_contrib_cids:
                        continue
                    if min_age_s > 0.0:
                        try:
                            if os.path.getmtime(self.blobs._path(storage_cid)) > cutoff:
                                continue
                        except OSError:
                            pass
                    pre_candidates.append((cid_b, storage_cid, nbytes))

                promote_kinds: list[tuple[str, bytes, bytes]] = []
                protected_cids: set[bytes] = set()
                live_refs: set[bytes] = set()
                candidate_raws: dict[bytes, bytes] = {}
                fail_closed_all = False

                # Step 1: inspect candidate bytes directly (do not trust pre-upgrade labels).
                for cid_b, storage_cid, _nbytes in pre_candidates:
                    try:
                        raw = self.blobs.get(storage_cid)
                    except FileNotFoundError:
                        raw = None
                    except (OSError, CorruptBlob):
                        # Fail closed on unreadable/corrupt candidate bytes.
                        protected_cids.add(cid_b)
                        continue
                    if raw is None:
                        continue
                    candidate_raws[cid_b] = raw
                    detected = self._detect_protected_blob_kind(raw)
                    if detected is not None:
                        protected_cids.add(cid_b)
                        promote_kinds.append((detected, context, cid_b))
                        live_refs.update(self._extract_referenced_cids(raw))

                # Step 2: check live references by content across committed records,
                # non-accepted-closure blobs, and kept closure blobs.
                remaining_cids = {cid_b for cid_b, _scid, _nb in pre_candidates if cid_b not in protected_cids}
                if remaining_cids:
                    for (rec_raw,) in self._db.execute(
                        "SELECT record FROM dyn_publication_records WHERE binding=?",
                        (context,),
                    ).fetchall():
                        if isinstance(rec_raw, (bytes, memoryview)):
                            live_refs.update(self._extract_referenced_cids(bytes(rec_raw)))

                    for (ref_scid,) in self._db.execute(
                        "SELECT storage_cid FROM dyn_publication_blobs "
                        "WHERE binding=? AND kind!='accepted-closure'",
                        (context,),
                    ).fetchall():
                        refs = self._gc_refs_for_blob(str(ref_scid))
                        if refs is None:
                            fail_closed_all = True
                            break
                        if refs:
                            live_refs.update(refs)

                    if not fail_closed_all and keep:
                        keep_list = list(keep)
                        for off in range(0, len(keep_list), 400):
                            chunk = keep_list[off:off + 400]
                            ph = ",".join("?" for _ in chunk)
                            for (ref_scid,) in self._db.execute(
                                f"SELECT storage_cid FROM dyn_publication_blobs "
                                f"WHERE binding=? AND cid IN ({ph})",
                                (context, *chunk),
                            ).fetchall():
                                refs = self._gc_refs_for_blob(str(ref_scid))
                                if refs is None:
                                    fail_closed_all = True
                                    break
                                if refs:
                                    live_refs.update(refs)
                            if fail_closed_all:
                                break

                if fail_closed_all:
                    protected_cids.update(cid_b for cid_b, _scid, _nb in pre_candidates)
                else:
                    # Step 3: transitive closure across protected candidates.
                    changed = True
                    while changed:
                        changed = False
                        for cid_b, _scid, _nb in pre_candidates:
                            if cid_b not in protected_cids and cid_b in live_refs:
                                protected_cids.add(cid_b)
                                changed = True
                                raw = candidate_raws.get(cid_b)
                                if raw is not None:
                                    live_refs.update(self._extract_referenced_cids(raw))

                for cid_b, storage_cid, nbytes in pre_candidates:
                    if cid_b in protected_cids:
                        continue
                    evict_rows.append(cid_b)
                    candidates.add(storage_cid)
                    removed_bytes += nbytes

                if promote_kinds or evict_rows:
                    with self._durable_transaction():
                        if promote_kinds:
                            self._db.executemany(
                                "UPDATE dyn_publication_blobs SET kind=? "
                                "WHERE binding=? AND cid=? AND kind='accepted-closure'",
                                promote_kinds,
                            )
                        if evict_rows:
                            for off in range(0, len(evict_rows), 400):
                                chunk = evict_rows[off:off + 400]
                                ph = ",".join("?" for _ in chunk)
                                self._db.execute(
                                    f"DELETE FROM dyn_publication_blobs "
                                    f"WHERE binding=? AND kind='accepted-closure' AND cid IN ({ph})",
                                    (context, *chunk),
                                )
                    if evict_rows:
                        self._record("dyn_accepted_closure_gc_blobs", len(evict_rows))
                        self._record("dyn_accepted_closure_gc_bytes", removed_bytes)
            if candidates:
                self._collect_blobs(candidates)
        return {"removed_rows": len(evict_rows), "removed_bytes": removed_bytes}

    def dyn_prune_committed_staging(
        self,
        binding,
        *,
        max_age_s: float = 1800.0,
        now: float | None = None,
    ) -> int:
        """Prune aged ``committed=1`` attribution rows from ``dyn_publication_staging``.

        Committed blobs remain durably indexed in ``dyn_publication_blobs``; keeping old
        ``committed=1`` staging rows grows ``backbone.sqlite`` monotonically without bound.
        Controlled by kill switch ``MESH_RELAY_BLOB_GC`` (default 0).
        """
        if not self._relay_blob_gc_enabled():
            return 0
        from mesh.control import schema as S
        from mesh.wire import cbor
        context = cbor.encode(S.binding_of(binding))
        cutoff = (time.time() if now is None else float(now)) - max(0.0, float(max_age_s))
        with self._dyn_prepare_lock, self._lock:
            with self._durable_transaction():
                cur = self._db.execute(
                    "DELETE FROM dyn_publication_staging "
                    "WHERE binding=? AND committed=1 AND last_write<=? "
                    "AND EXISTS (SELECT 1 FROM dyn_publication_blobs b "
                    "WHERE b.binding=dyn_publication_staging.binding AND b.cid=dyn_publication_staging.cid) "
                    "AND NOT EXISTS (SELECT 1 FROM dyn_publication_staging u "
                    "WHERE u.binding=dyn_publication_staging.binding "
                    "AND u.cid=dyn_publication_staging.cid AND u.committed=0)",
                    (context, cutoff),
                )
                removed = int(cur.rowcount or 0)
            if removed:
                self._record("dyn_committed_staging_pruned", removed)
                if removed >= 256:
                    try:
                        self._db.execute("PRAGMA wal_checkpoint(PASSIVE)")
                    except sqlite3.Error:
                        pass
        return removed

    def dyn_stage_blob(self, binding, kind, payload, *, budget=None):
        """Bound preparation by the store's existing byte budget."""
        from mesh.wire.status import DynError, DynStatus as D
        if not isinstance(payload, bytes):
            raise DynError(D.RECORD_REJECTED, 'blob is not bytes')
        with (self._dyn_prepare_lock if budget is None else budget.locked(self._dyn_prepare_lock)):
            exists = os.path.exists(self.blobs._path(self.blobs.cid_of(payload)))
            if not exists and self.blobs.size_bytes()+len(payload) > self.max_bytes:
                raise DynError(D.REFUSED_CAPACITY, 'publication preparation exceeds relay byte budget')
            if budget is None:
                return self._dyn_stage_blob(binding, kind, payload)
            return self._dyn_stage_blob(binding, kind, payload, budget=budget)

    def _dyn_stage_blob(self, binding, kind, payload, *, budget=None):
        """A1-07 strict fsync(bytes,index), readback; returns B1.5 SHA-256 CID.

        The private b2 storage address remains an implementation detail.
        Committed pins require an exact GC decision. C-RC2-36 separately
        permits local expiry of attributed uncommitted preparations.
        """
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        context = cbor.encode(S.binding_of(binding))
        if not isinstance(payload, bytes):
            raise DynError(D.RECORD_REJECTED, 'blob is not bytes')
        cid = ids.cid(payload)
        with self.blobs.hold(payload, durable=True) as storage_cid:
            # BlobStore.put's dedup branch and legacy directory-fsync handling
            # are intentionally permissive. A signed receipt cannot be: fsync
            # even pre-existing bytes, propagate every failure, fsync parents.
            path = self.blobs._path(storage_cid)
            with open(path, 'rb') as handle:
                os.fsync(handle.fileno())
            parent = Path(path).parent
            while True:
                fd = os.open(str(parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if parent == Path(self.blobs.root):
                    break
                parent = parent.parent
            with (self._lock if budget is None else budget.locked(self._lock)):
                with self._durable_transaction():
                    self._db.execute(
                        "INSERT INTO dyn_publication_blobs "
                        "(binding,cid,storage_cid,kind,nbytes) VALUES (?,?,?,?,?) "
                        "ON CONFLICT(binding,cid) DO UPDATE SET kind=excluded.kind "
                        "WHERE dyn_publication_blobs.kind='accepted-closure' "
                        "AND excluded.kind!='accepted-closure'",
                        (context, cid, storage_cid, str(kind), len(payload)),
                    )
                # Index file creation must survive a directory crash as well.
                if self.path != ':memory:':
                    fd = os.open(str(Path(self.path).resolve().parent), os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
            if budget is None:
                readback = self.dyn_read_blob(binding, cid)
            else:
                readback = self.dyn_read_blob(binding, cid, budget=budget)
            if readback != payload:
                raise DynError(D.REFUSED_DIGEST, 'durable blob readback differs')
        return cid

    def dyn_stage_blobs_batch(self, binding, kind, rows, *, verify_existing=True):
        """Batch A1-07 strict fsync(bytes,dirs,index) + readback for closure blobs."""
        from concurrent.futures import ThreadPoolExecutor
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D

        items = list(rows)
        if not items:
            return
        context = cbor.encode(S.binding_of(binding))
        unique = {}
        for cid, payload in items:
            if not isinstance(payload, bytes):
                raise DynError(D.RECORD_REJECTED, 'blob is not bytes')
            if not ids.is_cid(cid) or ids.cid(payload) != cid:
                raise DynError(D.REFUSED_DIGEST, 'blob CID mismatch')
            if cid in unique and unique[cid] != payload:
                raise DynError(D.REFUSED_DIGEST, 'duplicate CID with differing bytes')
            unique[cid] = payload

        cids = list(unique.keys())
        existing_map = {}
        with self._lock:
            for off in range(0, len(cids), 400):
                chunk = cids[off:off + 400]
                placeholders = ','.join('?' for _ in chunk)
                for row_cid, storage_cid, nbytes, row_kind in self._db.execute(
                    f'SELECT cid,storage_cid,nbytes,kind FROM dyn_publication_blobs '
                    f'WHERE binding=? AND cid IN ({placeholders})',
                    (context, *chunk),
                ):
                    existing_map[bytes(row_cid)] = (storage_cid, int(nbytes), str(row_kind))

        def verify_batch(batch):
            with ids.digesting_scope():
                for cid, storage_cid, nbytes, payload in batch:
                    try:
                        raw = self.blobs.get(storage_cid)
                    except (OSError, CorruptBlob) as exc:
                        raise DynError(D.REFUSED_DIGEST, str(exc)) from exc
                    if len(raw) != nbytes or ids.cid(raw) != cid or raw != payload:
                        raise DynError(D.REFUSED_DIGEST, 'DynBlob closure readback differs')

        if verify_existing:
            existing_checks = [
                (cid, existing_map[cid][0], existing_map[cid][1], unique[cid])
                for cid in cids if cid in existing_map
            ]
            if len(existing_checks) > 1:
                workers = min(8, len(existing_checks))
                with ThreadPoolExecutor(workers, thread_name_prefix='dyn-verify') as pool:
                    futs = [pool.submit(verify_batch, existing_checks[i::workers]) for i in range(workers)]
                    for fut in futs:
                        fut.result()
            elif existing_checks:
                verify_batch(existing_checks)

        if str(kind) != 'accepted-closure':
            upgrade_cids = [
                cid for cid in cids
                if cid in existing_map and existing_map[cid][2] == 'accepted-closure'
            ]
            if upgrade_cids:
                with self._lock:
                    with self._durable_transaction():
                        for off in range(0, len(upgrade_cids), 400):
                            chunk = upgrade_cids[off:off + 400]
                            placeholders = ','.join('?' for _ in chunk)
                            self._db.execute(
                                f"UPDATE dyn_publication_blobs SET kind=? "
                                f"WHERE binding=? AND kind='accepted-closure' AND cid IN ({placeholders})",
                                (str(kind), context, *chunk),
                            )

        missing = [(cid, unique[cid]) for cid in cids if cid not in existing_map]
        if not missing:
            # A1-07/IP-5: even when all blobs are already indexed, verify
            # durable storage flush succeeds before a caller can sign a receipt.
            for directory in (Path(self.blobs.root), *(
                (Path(self.path).resolve().parent,) if self.path != ':memory:' else ()
            )):
                fd = os.open(str(directory), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            return

        with self._dyn_prepare_lock:
            prepared = []
            new_bytes = 0
            for cid, payload in missing:
                storage_cid = self.blobs.cid_of(payload)
                path = self.blobs._path(storage_cid)
                if not os.path.exists(path):
                    new_bytes += len(payload)
                prepared.append((cid, storage_cid, path, payload))
            if self.blobs.size_bytes() + new_bytes > self.max_bytes:
                raise DynError(D.REFUSED_CAPACITY, 'publication preparation exceeds relay byte budget')

            pinned = []
            with self.blobs._publish_lock:
                for _, storage_cid, _, _ in prepared:
                    self.blobs._pins[storage_cid] = self.blobs._pins.get(storage_cid, 0) + 1
                    pinned.append(storage_cid)
            try:
                def write_and_sync(batch):
                    for _, storage_cid, path, payload in batch:
                        got = self.blobs.put(payload, durable=False)
                        if got != storage_cid:
                            raise DynError(D.REFUSED_DIGEST, 'blob storage CID differs')
                        with open(path, 'rb') as handle:
                            os.fsync(handle.fileno())

                if len(prepared) > 1:
                    workers = min(8, len(prepared))
                    with ThreadPoolExecutor(workers, thread_name_prefix='dyn-stage') as pool:
                        futs = [pool.submit(write_and_sync, prepared[i::workers]) for i in range(workers)]
                        for fut in futs:
                            fut.result()
                else:
                    write_and_sync(prepared)

                dirs = set()
                root_path = Path(self.blobs.root)
                for _, _, path, _ in prepared:
                    parent = Path(path).parent
                    while True:
                        dirs.add(parent)
                        if parent == root_path:
                            break
                        parent = parent.parent
                def _fsync_dir(directory):
                    fd = os.open(str(directory), os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)

                by_depth = {}
                for directory in dirs:
                    by_depth.setdefault(len(directory.parts), []).append(directory)
                for depth in sorted(by_depth, reverse=True):
                    level_dirs = by_depth[depth]
                    if len(level_dirs) > 1:
                        with ThreadPoolExecutor(min(8, len(level_dirs)), thread_name_prefix='dyn-dirsync') as pool:
                            for fut in [pool.submit(_fsync_dir, d) for d in level_dirs]:
                                fut.result()
                    else:
                        _fsync_dir(level_dirs[0])

                with self._lock:
                    with self._durable_transaction():
                        self._db.executemany(
                            "INSERT INTO dyn_publication_blobs "
                            "(binding,cid,storage_cid,kind,nbytes) VALUES (?,?,?,?,?) "
                            "ON CONFLICT(binding,cid) DO UPDATE SET kind=excluded.kind "
                            "WHERE dyn_publication_blobs.kind='accepted-closure' "
                            "AND excluded.kind!='accepted-closure'",
                            [(context, cid, storage_cid, str(kind), len(payload))
                             for cid, storage_cid, _, payload in prepared],
                        )
                    if self.path != ':memory:':
                        fd = os.open(str(Path(self.path).resolve().parent), os.O_RDONLY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
            finally:
                with self.blobs._publish_lock:
                    for storage_cid in pinned:
                        left = self.blobs._pins.get(storage_cid, 0) - 1
                        if left > 0:
                            self.blobs._pins[storage_cid] = left
                        else:
                            self.blobs._pins.pop(storage_cid, None)

        verify_new = [
            (cid, storage_cid, len(payload), payload)
            for cid, storage_cid, _, payload in prepared
        ]
        if len(verify_new) > 1:
            workers = min(8, len(verify_new))
            with ThreadPoolExecutor(workers, thread_name_prefix='dyn-readback') as pool:
                futs = [pool.submit(verify_batch, verify_new[i::workers]) for i in range(workers)]
                for fut in futs:
                    fut.result()
        else:
            verify_batch(verify_new)

    def dyn_resolve_blob_paths(self, binding, cids, *, budget=None):
        """Resolve binding-scoped staged blob CIDs to on-disk paths and sizes without reading bytes."""
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D

        unique = list(dict.fromkeys(cids))
        if not unique:
            return {}
        for cid in unique:
            if not ids.is_cid(cid):
                raise DynError(D.RECORD_REJECTED, 'invalid blob CID')
        context = cbor.encode(S.binding_of(binding))
        rows = {}
        with (self._lock if budget is None else budget.locked(self._lock)):
            for off in range(0, len(unique), 400):
                chunk = unique[off:off + 400]
                placeholders = ','.join('?' for _ in chunk)
                for row_cid, storage_cid, nbytes in self._db.execute(
                    f'SELECT cid,storage_cid,nbytes FROM dyn_publication_blobs '
                    f'WHERE binding=? AND cid IN ({placeholders})',
                    (context, *chunk),
                ):
                    rows[bytes(row_cid)] = (self.blobs._path(storage_cid), str(storage_cid), int(nbytes))
        if len(rows) != len(unique):
            raise DynError(D.REFUSED_PREDECESSOR, 'prepared bytes absent')
        return rows

    def dyn_attach_staged_refs(self, binding, cids, *, participant, quota, refs, budget=None):
        """Attach fold/preparation attribution refs to already-indexed blobs without loading bytes into RAM."""
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D

        unique = list(dict.fromkeys(cids))
        if not unique:
            return
        for cid in unique:
            if not ids.is_cid(cid):
                raise DynError(D.RECORD_REJECTED, 'invalid blob CID')
        context = cbor.encode(S.binding_of(binding))
        with (self._dyn_prepare_lock if budget is None else budget.locked(self._dyn_prepare_lock)):
            if budget is not None:
                budget.check()
            with (self._lock if budget is None else budget.locked(self._lock)):
                used = self._db.execute(
                    'SELECT COALESCE(SUM(s.nbytes),0) FROM dyn_publication_staging s '
                    'WHERE s.binding=? AND s.participant=? AND s.committed=0',
                    (context, participant),
                ).fetchone()[0]
                blob_meta = {}
                existing_for_pid = {}
                existing_any_staging = set()
                for off in range(0, len(unique), 400):
                    chunk = unique[off:off + 400]
                    ph = ','.join('?' for _ in chunk)
                    for row_cid, storage_cid, nbytes in self._db.execute(
                        f'SELECT cid,storage_cid,nbytes FROM dyn_publication_blobs '
                        f'WHERE binding=? AND cid IN ({ph})',
                        (context, *chunk),
                    ):
                        blob_meta[bytes(row_cid)] = (str(storage_cid), int(nbytes))
                    for row_cid, raw_refs in self._db.execute(
                        f'SELECT cid,refs FROM dyn_publication_staging '
                        f'WHERE binding=? AND participant=? AND cid IN ({ph})',
                        (context, participant, *chunk),
                    ):
                        existing_for_pid[bytes(row_cid)] = raw_refs
                    for (row_cid,) in self._db.execute(
                        f'SELECT DISTINCT cid FROM dyn_publication_staging '
                        f'WHERE binding=? AND cid IN ({ph})',
                        (context, *chunk),
                    ):
                        existing_any_staging.add(bytes(row_cid))
                if len(blob_meta) != len(unique):
                    raise DynError(D.REFUSED_PREDECESSOR, 'prepared bytes absent')
                additional = sum(
                    blob_meta[cid][1] for cid in unique if cid not in existing_for_pid
                )
                if used + additional > quota:
                    self._record('dyn_staging_quota_refusals')
                    raise DynError(D.REFUSED_CAPACITY, 'participant staging quota exceeded')
                now = time.time()
                stage_rows = []
                for cid in unique:
                    old_refs = existing_for_pid.get(cid)
                    if old_refs is None and cid not in existing_any_staging:
                        continue
                    all_refs = cbor.decode(old_refs) if old_refs is not None else []
                    all_refs += [ref for ref in refs if ref not in all_refs]
                    storage_cid, nbytes = blob_meta[cid]
                    stage_rows.append((context, cid, participant, now, storage_cid, nbytes, cbor.encode(all_refs)))
                if stage_rows:
                    with self._durable_transaction():
                        self._db.executemany(
                            'INSERT INTO dyn_publication_staging '
                            '(binding,cid,participant,last_write,storage_cid,nbytes,refs) VALUES (?,?,?,?,?,?,?) '
                            'ON CONFLICT(binding,cid,participant) DO UPDATE SET last_write=excluded.last_write,refs=excluded.refs',
                            stage_rows,
                        )
                self.metrics['dyn_staging_bytes'] = float(self._db.execute(
                    'SELECT COALESCE(SUM(nbytes),0) FROM dyn_publication_staging '
                    'WHERE binding=? AND committed=0', (context,)).fetchone()[0])

    def dyn_read_blobs_batch(self, binding, cids, *, budget=None):
        """Batch-read and verify staged publication blobs across worker threads."""
        from concurrent.futures import ThreadPoolExecutor
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D

        unique = list(dict.fromkeys(cids))
        if not unique:
            return {}
        for cid in unique:
            if not ids.is_cid(cid):
                raise DynError(D.RECORD_REJECTED, 'invalid blob CID')
        context = cbor.encode(S.binding_of(binding))
        rows = {}
        with (self._lock if budget is None else budget.locked(self._lock)):
            for off in range(0, len(unique), 400):
                chunk = unique[off:off + 400]
                placeholders = ','.join('?' for _ in chunk)
                for row_cid, storage_cid, nbytes in self._db.execute(
                    f'SELECT cid,storage_cid,nbytes FROM dyn_publication_blobs '
                    f'WHERE binding=? AND cid IN ({placeholders})',
                    (context, *chunk),
                ):
                    rows[bytes(row_cid)] = (storage_cid, int(nbytes))
        if len(rows) != len(unique):
            raise DynError(D.REFUSED_PREDECESSOR, 'prepared bytes absent')

        def load_chunk(chunk_items):
            out = {}
            with ids.digesting_scope():
                for cid, storage_cid, nbytes in chunk_items:
                    if budget is not None:
                        budget.check()
                    try:
                        raw = self.blobs.get(storage_cid)
                    except (OSError, CorruptBlob) as exc:
                        raise DynError(D.REFUSED_DIGEST, str(exc)) from exc
                    if len(raw) != nbytes or ids.cid(raw) != cid:
                        raise DynError(D.REFUSED_DIGEST, 'blob CID/readback mismatch')
                    out[cid] = raw
            return out

        items = [(cid, rows[cid][0], rows[cid][1]) for cid in unique]
        if len(items) > 1:
            workers = min(8, len(items))
            result = {}
            with ThreadPoolExecutor(workers, thread_name_prefix='dyn-read') as pool:
                futs = [pool.submit(load_chunk, items[i::workers]) for i in range(workers)]
                for fut in futs:
                    result.update(fut.result())
            return result
        return load_chunk(items)

    def dyn_read_blob(self, binding, cid, *, budget=None):
        from mesh.control import schema as S
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynError, DynStatus as D
        if not ids.is_cid(cid):
            raise DynError(D.RECORD_REJECTED, 'invalid blob CID')
        context = cbor.encode(S.binding_of(binding))
        with (self._lock if budget is None else budget.locked(self._lock)):
            row = self._db.execute('SELECT storage_cid,nbytes FROM dyn_publication_blobs '
                                   'WHERE binding=? AND cid=?', (context, cid)).fetchone()
        if row is None:
            raise DynError(D.REFUSED_PREDECESSOR, 'prepared bytes absent')
        try:
            raw = self.blobs.get(row[0])
        except (OSError, CorruptBlob) as exc:
            raise DynError(D.REFUSED_DIGEST, str(exc)) from exc
        if len(raw) != row[1] or ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, 'blob CID/readback mismatch')
        return raw

    def dyn_record(self, binding, kind, key, raw, source_revision):
        """Durable B3 record cache only. Reject regression and equal-rev forks."""
        from mesh.control import schema as S
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus as D
        from .dyn_handlers import publication as E
        schemas = dict(head=E.HEAD, mailbox=E.MAIL_ROW, commit=E.MAIL_COMMIT,
                       cursor=E.MAIL_CURSOR, catalog=E.STREAM_CATALOG, receipt=E.RECEIPT_SET)
        if kind not in schemas or type(source_revision) is not int or source_revision <= 0:
            raise DynError(D.RECORD_REJECTED, 'record kind/revision')
        schemas[kind].decode(raw)
        context = cbor.encode(S.binding_of(binding))
        with self._lock:
            with self._durable_transaction():
                old = self._db.execute('SELECT record,source_revision FROM dyn_publication_records '
                    'WHERE binding=? AND kind=? AND record_key=?', (context, kind, key)).fetchone()
                if old is not None and (old[1] > source_revision or (old[1] == source_revision and old[0] != raw)):
                    raise DynError(D.REFUSED_PREDECESSOR if old[1] > source_revision else D.PAYLOAD_FORK)
                self._db.execute('INSERT OR REPLACE INTO dyn_publication_records VALUES (?,?,?,?,?)',
                                (context, kind, str(key), raw, source_revision))

    def dyn_load_record(self, binding, kind, key):
        from mesh.control import schema as S
        from mesh.wire import cbor
        with self._lock:
            return self._db.execute('SELECT record,source_revision FROM dyn_publication_records '
                'WHERE binding=? AND kind=? AND record_key=?',
                (cbor.encode(S.binding_of(binding)), kind, str(key))).fetchone()

    def dyn_mailbox_candidates(self, binding, stream_id, seq):
        """Retained conflicting canonical rows; never pick a fork winner."""
        from mesh.control import schema as S
        from mesh.wire import cbor
        with self._lock:
            return [r[0] for r in self._db.execute('SELECT record FROM dyn_publication_records '
                'WHERE binding=? AND kind=? AND record_key LIKE ?',
                (cbor.encode(S.binding_of(binding)), 'mailbox', f'{stream_id}/{seq}/%'))]

    # Contention backoff of the collector (b134 relay_d: a fixed 1 ms retry
    # re-took the index lock per candidate ~1000x/s against a mail/EVL/blob
    # lock convoy and unlinked 2% of the deferred blobs). Doubles while a
    # pass makes no progress, resets on progress; never holds a lock.
    _BLOB_COLLECT_BACKOFF_MIN_S = 0.001
    _BLOB_COLLECT_BACKOFF_MAX_S = 1.0

    def _blob_collector_loop(self):
        backoff = 0.0
        while True:
            candidates = self._blob_collect_queue.get()
            try:
                if candidates is None:
                    return
                retry = set()
                progressed = False
                pending = iter(candidates)
                for cid in pending:
                    retired = None
                    # Index -> mail -> EVL -> filesystem mutation. Never wait
                    # for another database lock while holding mail, and never
                    # acquire the index lock from inside mail/EVL. One indexed
                    # compound SELECT and one retirement rename per index hold.
                    with self._lock:
                        if not self._mail_lock.acquire(blocking=False):
                            retry.add(cid)
                            retry.update(pending)   # contended: back off, not spin
                            break
                        try:
                            if not self._evl_lock.acquire(blocking=False):
                                retry.add(cid)
                                retry.update(pending)
                                break
                            try:
                                if not self.blobs._mutation_lock.acquire(blocking=False):
                                    retry.add(cid)
                                    retry.update(pending)
                                    break
                                try:
                                    progressed = True
                                    if self._blob_referenced(cid):
                                        continue
                                    retired = self.blobs.detach(cid)
                                    if retired == self.blobs.PINNED:
                                        # A caller is committing a row
                                        # that names it: re-check later.
                                        self._record("blob_collect_pinned")
                                        retry.add(cid)
                                        retired = None
                                        continue
                                finally:
                                    self.blobs._mutation_lock.release()
                            finally:
                                self._evl_lock.release()
                        finally:
                            self._mail_lock.release()
                    if retired and self.blobs.dispose(retired):
                        self._record("blobs_collected")
                        self._record("blob_collect_unlinked")
                if retry:
                    # No database lock during backoff. Retry before the queue's
                    # shutdown sentinel so close drains every accepted candidate.
                    backoff = (
                        self._BLOB_COLLECT_BACKOFF_MIN_S if progressed or not backoff
                        else min(self._BLOB_COLLECT_BACKOFF_MAX_S, backoff * 2.0)
                    )
                    self._record("blob_collect_contended")
                    time.sleep(backoff)
                    self._blob_collect_queue.put(retry)
                else:
                    backoff = 0.0
            except Exception:
                self._record("blob_collect_failures")
                logger.exception("deferred blob collection failed")
            finally:
                self._blob_collect_queue.task_done()

    def drain_blob_collection(self):
        """Maintenance/test barrier; never call while holding an index lock."""
        self._blob_collect_queue.join()

    def pending_mail(self, run_id: str, composer_id: int, *, after: int = 0,
                     limit: int = 512) -> list[dict]:
        """Indexed Poll-style read. The caller ACKs only after installing rows."""
        with self._mail_lock:
            rows = self._mail_db.execute(
                "SELECT sequence, cid FROM mailbox WHERE run_id=? AND composer_id=? "
                "AND sequence>? ORDER BY sequence LIMIT ?",
                (run_id, int(composer_id), int(after), int(limit))).fetchall()
            return [{"sequence": int(seq), "payload": self.blobs.get(cid)} for seq, cid in rows]

    def load_mail(self, run_id: str, *, skip_payloads_from: int | None = None) -> dict:
        """Persisted mailbox rows per composer. ``skip_payloads_from``:
        composer ids at or above it (the pub/sub topic band) come back with
        an empty payload and no blob read -- recovery only needs their
        sequence/idem bookkeeping, and reading 170k heartbeat blobs made
        the lane-home's restart minutes long (start022 relay_d)."""
        with self._mail_lock:
            rows = self._mail_db.execute(
                "SELECT composer_id, sequence, idem_key, kind, header, cid, "
                "stored_at FROM mailbox WHERE run_id=? "
                "ORDER BY composer_id, sequence",
                (run_id,),
            ).fetchall()
        out: dict = {}
        # Content addressing dedupes a fan-out to ONE stored blob referenced
        # by N rows; recovery must preserve that in RAM too. Reading the blob
        # once per ROW rehydrated N private copies -- a 24-composer state
        # fan-out came back 24x its disk size after every relay restart
        # (measured 6.5 GB rows vs 4.0 GB unique on the 2026-08-09 relay_d
        # relay). One bytes object per cid, shared across every row.
        loaded: dict = {}
        for composer_id, sequence, idem, kind, header, cid, stored in rows:
            try:
                if skip_payloads_from is not None and int(composer_id) >= int(skip_payloads_from):
                    payload = b""
                else:
                    payload = loaded.get(cid)
                    if payload is None:
                        payload = self.blobs.get(cid)
                        loaded[cid] = payload
            except (OSError, CorruptBlob) as exc:
                # An index row whose blob is gone or corrupt: report it rather
                # than resurrect a wrong payload.
                self._record("mail_recover_failures")
                logger.error(
                    "mailbox row %s/%s seq %s references unusable blob %s: %s",
                    run_id, composer_id, sequence, cid, exc,
                )
                continue
            out.setdefault(int(composer_id), []).append(
                {
                    "sequence": int(sequence), "idem_key": idem or "",
                    "kind": kind or "", "header": header,
                    "payload": payload, "stored_at": float(stored),
                }
            )
        return out

    def runs(self) -> list:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT run_id FROM rounds "
                "UNION SELECT DISTINCT run_id FROM members "
                "UNION SELECT DISTINCT run_id FROM keyframe_heads"
            ).fetchall()
        with self._evl_lock:
            evl_rows = self._evl_db.execute(
                "SELECT DISTINCT run_id FROM expert_log"
            ).fetchall()
        with self._mail_lock:
            mail_rows = self._mail_db.execute("SELECT DISTINCT run_id FROM mailbox").fetchall()
        seen: list = []
        for r in list(rows) + list(evl_rows) + mail_rows:
            if r[0] not in seen:
                seen.append(r[0])
        return seen

    # ------------------------------------------------------------- rounds --
    _TOMBSTONE_DTYPE = "tombstone"
    # Terminal marker for a csrda committed result whose PAYLOAD aged out:
    # the row survives (compact, payload-free) so a later fence/fetch can
    # answer "a commit existed here that you can no longer read" -- fatal on
    # the client -- instead of the indistinguishable-from-never-committed
    # hole that deleting the row leaves (WSC_CSRDA_MERGE.md section 5.3).
    _EXPIRED_DTYPE = "expired"

    def propose_assignment(
        self, run_id: str, digest: str, prev_digest: str,
        revision: int, payload_json: str, now: float,
        adoption_terms: dict | None = None,
        require_pending_parent: bool = False,
        content_floor: dict | None = None,
        evidence_binding: tuple | None = None,
        exclude_head_digest: str = "",
    ) -> tuple[bool, str]:
        """CAS against the CURRENT head (B5): returns (won, standing_json).

        Decision order, atomically under the store lock:
        - identical re-proposal of the standing PENDING wins (idempotent);
        - a candidate chaining ONTO the standing pending (higher-term
          retry after a post-CAS failure) supersedes that parent and
          wins — a superseded row can never activate, so a delayed
          activation of the failed parent cannot roll ownership back;
        - any other proposal while a pending stands loses first-wins;
        - with no pending, prev_digest must name the current ACTIVE head
          (a fabricated predecessor cannot open a second lineage); before
          any active row exists (genesis era) the UNIQUE(run_id,
          prev_digest) insert is the first-wins decision point.

        ``require_pending_parent``: the caller verified adoption evidence
        EXCLUDING the provisional heads of the PENDING named by
        ``prev_digest``; the proposal only wins by superseding exactly that
        PENDING (it loses when the PENDING activated, was withdrawn or was
        replaced in the meantime) -- or as the idempotent re-proposal.

        SUPERSESSION IS ONE TRANSACTION (2026-09-23 review P0): marking the
        parent superseded, burning it (marker + per-key heads + escrow rows)
        and inserting the replacement commit together or not at all; the
        burned escrow blobs are collected only after the commit.

        ``content_floor`` {key: (base, scale, checksum)}: the verified source
        content of this adoption (its evidence candidate tuples), merged
        monotonically into ``promotion_content_floor`` in the SAME transaction
        as a winning insert. ``evidence_binding`` (key, record_json): the
        adoption evidence bound to THIS digest (``adoption_evidence:slot=S:
        digest=D``), written with the winning insert so the activation-time
        frontier check reads the evidence of the attempt it activates.
        """
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        with self._lock, self._db:
            self._assign_cache.pop(run_id, None)
            # Withdrawal guards INSIDE the CAS transaction (Review round 2 #1): the
            # server's named refusals run before the store lock, so a proposal
            # validated before a concurrent withdrawal must still lose here -- a
            # burned digest never stands again, and an ADOPTION of a withdrawn
            # block below its floor never lands. ``adoption_terms`` = {block: new
            # term} for every block the candidate adopts (server-computed).
            if self._db.execute(
                "SELECT 1 FROM promotion_burned WHERE run_id=? AND digest=?", (run_id, str(digest)),
            ).fetchone() is not None:
                self._record("assignments_burned_replay", 1.0)
                act = self._db.execute(
                    "SELECT json FROM owner_assignments WHERE run_id=? AND status='active' "
                    "ORDER BY revision DESC LIMIT 1", (run_id,),
                ).fetchone()
                return False, str(act[0]) if act else ""
            if adoption_terms:
                for blk, term in dict(adoption_terms).items():
                    floor = self._db.execute(
                        "SELECT MAX(term_floor) FROM assignment_withdrawals WHERE run_id=? AND slot=?",
                        (run_id, int(blk)),
                    ).fetchone()
                    if floor is not None and floor[0] is not None and int(term) < int(floor[0]):
                        self._record("assignments_below_withdrawal_floor", 1.0)
                        act = self._db.execute(
                            "SELECT json FROM owner_assignments WHERE run_id=? AND status='active' "
                            "ORDER BY revision DESC LIMIT 1", (run_id,),
                        ).fetchone()
                        return False, str(act[0]) if act else ""
            pen = self._db.execute(
                "SELECT digest, json FROM owner_assignments "
                "WHERE run_id=? AND status='pending' "
                "ORDER BY revision DESC LIMIT 1", (run_id,),
            ).fetchone()
            if require_pending_parent and (
                pen is None or str(pen[0]) not in (str(prev_digest), str(digest))
            ):
                # the PENDING the caller excluded from the evidence check activated,
                # was withdrawn or replaced between the verification and this CAS
                self._record("assignments_cas_parent_moved", 1.0)
                act = self._db.execute(
                    "SELECT json FROM owner_assignments WHERE run_id=? AND status='active' "
                    "ORDER BY revision DESC LIMIT 1", (run_id,),
                ).fetchone()
                return False, str(pen[1]) if pen is not None else (str(act[0]) if act else "")
            if content_floor:
                # the evidence was verified BEFORE this transaction: re-check it against
                # the floor and the durable heads AS OF NOW (round 5 P0: a fresher PENDING
                # committed + withdrawn in between must never let a stale bank win)
                self._evidence_current_sql(run_id, content_floor, {str(exclude_head_digest), str(digest)})
            burned_cids: set = set()
            burned_heads = 0
            superseded = False
            try:
                if pen is not None:
                    if str(pen[0]) == str(digest):
                        # idempotent re-proposal: ONLY with the evidence this digest was
                        # accepted with (round 4 P0) -- other candidate tuples are a new
                        # attempt, refused before anything (floor included) is written
                        if evidence_binding and not self._bind_evidence_sql(run_id, evidence_binding, now):
                            self._db.rollback()
                            raise EvidenceRebindRefused(
                                f"adoption_evidence_rebind_refused:{str(digest)[:16]}"
                            )
                        if content_floor or evidence_binding:
                            self._merge_content_floor_sql(run_id, content_floor, f"proposal:{str(digest)[:16]}", now)
                            self._db.commit()
                        return True, str(pen[1])
                    if str(prev_digest) != str(pen[0]):
                        self._record("assignments_cas_lost", 1.0)
                        return False, str(pen[1])
                    self._db.execute(
                        "UPDATE owner_assignments SET status='superseded' "
                        "WHERE run_id=? AND digest=?", (run_id, str(pen[0])),
                    )
                    # The superseded PENDING never activated: burn it and drop
                    # everything it persisted per key (heads, escrow) -- in THIS
                    # transaction (no commit until the replacement is inserted).
                    burned_heads, burned_cids = self._burn_assignment_sql(
                        run_id, str(pen[0]), str(digest), float(now)
                    )
                    superseded = True
                else:
                    act = self._db.execute(
                        "SELECT digest, json FROM owner_assignments "
                        "WHERE run_id=? AND status='active' "
                        "ORDER BY revision DESC LIMIT 1", (run_id,),
                    ).fetchone()
                    if act is not None and str(act[0]) != str(prev_digest):
                        self._record("assignments_cas_stale_prev", 1.0)
                        return False, str(act[1])
                self._db.execute(
                    "INSERT INTO owner_assignments (run_id, digest, "
                    "prev_digest, revision, status, json, created_at) "
                    "VALUES (?,?,?,?,'pending',?,?)",
                    (run_id, digest, prev_digest, int(revision),
                     payload_json, float(now)),
                )
                if evidence_binding and not self._bind_evidence_sql(run_id, evidence_binding, now):
                    raise EvidenceRebindRefused(f"adoption_evidence_rebind_refused:{str(digest)[:16]}")
                self._merge_content_floor_sql(run_id, content_floor, f"proposal:{str(digest)[:16]}", now)
                self._db.commit()
            except sqlite3.IntegrityError:
                # the supersede + burn roll back with the failed insert: the parent
                # is still PENDING, unburned, with its heads and escrow intact
                self._db.rollback()
                row = self._db.execute(
                    "SELECT digest, json, status FROM owner_assignments "
                    "WHERE run_id=? AND prev_digest=?",
                    (run_id, prev_digest),
                ).fetchone()
                if (
                    row is not None
                    and str(row[0]) == str(digest)
                    and str(row[2]) == "pending"
                ):
                    return True, str(row[1])  # idempotent re-proposal
                self._record("assignments_cas_lost", 1.0)
                return False, str(row[1]) if row is not None else ""
            except BaseException:
                self._db.rollback()
                self._record("assignments_cas_aborted", 1.0)
                raise
            self._record("assignments_proposed", 1.0)
            if superseded:
                self._record("assignments_superseded", 1.0)
                self._record("assignments_burned", 1.0)
                self._record("promotion_heads_burned", float(burned_heads))
        if burned_cids:
            # after the commit: the collector must see the committed roots
            self._collect_blobs(burned_cids)
        return True, payload_json

    def _head_source_conflict_sql(self, run_id: str, key: str, record_json: str) -> str:
        """'' unless ``record_json`` is a per-key promotion head bound to a digest whose
        digest-bound evidence names ANOTHER candidate tuple for this key."""
        import json as _json

        try:
            record = _json.loads(record_json)
        except Exception:  # noqa: BLE001 - handled by the caller's parse
            return ""
        if not isinstance(record, dict):
            return ""
        digest = str(record.get("assignment_digest", "") or "")
        source = provisional_head_source(key, record)
        if not digest or source is None:
            return ""
        rows = self._db.execute(
            "SELECT record_json FROM promotion_heads WHERE run_id=? AND key LIKE ?",
            (run_id, f"adoption_evidence:slot=%:digest={digest}"),
        ).fetchall()
        for (evidence_json,) in rows:
            tuples = self.evidence_candidate_tuples(evidence_json)
            want = tuples.get(key)
            if want and [int(want[0]), int(want[1]), str(want[2])] != [int(source[0]), int(source[1]), str(source[2])]:
                return f"source {list(source)} != bound candidate {want}"
        return ""

    def _evidence_current_sql(self, run_id: str, candidate: dict, exclude_digests=()) -> None:
        """Raise EvidenceStale when a candidate tuple sits below the content floor or a
        live durable head for its key, or names another checksum at the same version."""
        import json as _json

        burned = {str(r[0]) for r in self._db.execute(
            "SELECT digest FROM promotion_burned WHERE run_id=?", (run_id,)).fetchall()}
        for key, value in dict(candidate).items():
            try:
                base, scale, checksum = int(value[0]), int(value[1]), str(value[2])
            except (TypeError, ValueError, IndexError):
                continue
            refs = []
            row = self._db.execute(
                "SELECT base_version, scale_version, checksum FROM promotion_content_floor WHERE run_id=? AND key=?",
                (run_id, str(key)),
            ).fetchone()
            if row is not None:
                refs.append(("floor", int(row[0]), int(row[1]), str(row[2])))
            head = self._db.execute(
                "SELECT record_json FROM promotion_heads WHERE run_id=? AND key=?", (run_id, str(key)),
            ).fetchone()
            if head is not None:
                try:
                    rec = _json.loads(head[0])
                    bound = str(rec.get("assignment_digest", ""))
                    if bound not in burned and bound not in set(exclude_digests):
                        refs.append(("head", int(rec["base_version"]), int(rec["scale_version"]), str(rec["checksum"])))
                    elif bound in set(exclude_digests):
                        # an excluded (provisional) head still binds its SOURCE content
                        # (round 7 P0): the relabel is ignored, the source never is
                        source = provisional_head_source(str(key), rec)
                        if source is not None:
                            refs.append(("excluded_head_source", int(source[0]), int(source[1]), str(source[2])))
                except Exception:  # noqa: BLE001 - verified by the server's own check
                    pass
            for kind, rb, rs, rc in refs:
                # PARTIAL order (the verifier's rule): base AND scale must both be at or
                # above the reference; a crossed pair is never a dominating tuple
                if base < rb or scale < rs:
                    raise EvidenceStale(
                        f"stale_candidate_bank: key {key}: candidate ({base},{scale}) does not dominate the "
                        f"{kind} ({rb},{rs}) at the CAS"
                    )
                if (base, scale) == (rb, rs) and checksum != rc:
                    raise EvidenceStale(f"forked_candidate_bank: key {key}: ({base},{scale}) checksum differs from the {kind}")

    def _merge_content_floor_sql(self, run_id: str, floor: dict | None, source: str, now: float) -> int:
        """Monotonic upsert of the committed content floor (no commit). A tuple
        at a HIGHER (base, scale) replaces; an equal or lower one is ignored
        (the evidence check already refused a same-version checksum fork)."""
        merged = 0
        for key, value in dict(floor or {}).items():
            try:
                base, scale, checksum = int(value[0]), int(value[1]), str(value[2])
            except (TypeError, ValueError, IndexError):
                continue
            row = self._db.execute(
                "SELECT base_version, scale_version FROM promotion_content_floor WHERE run_id=? AND key=?",
                (run_id, str(key)),
            ).fetchone()
            if row is not None and not (base >= int(row[0]) and scale >= int(row[1])):
                # only a DOMINATING tuple replaces the floor (partial order); a crossed
                # one never lowers either component (the CAS recheck refuses it first)
                if base < int(row[0]) or scale < int(row[1]):
                    if base > int(row[0]) or scale > int(row[1]):
                        self._record("promotion_content_floor_crossed", 1.0)
                continue
            if row is not None and (base, scale) == (int(row[0]), int(row[1])):
                continue
            self._db.execute(
                "INSERT INTO promotion_content_floor (run_id, key, base_version, scale_version, checksum, source, updated_at) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(run_id, key) DO UPDATE SET base_version=excluded.base_version, "
                "scale_version=excluded.scale_version, checksum=excluded.checksum, source=excluded.source, "
                "updated_at=excluded.updated_at",
                (run_id, str(key), base, scale, checksum, str(source)[:80], float(now)),
            )
            merged += 1
        return merged

    @staticmethod
    def evidence_candidate_tuples(record_json) -> dict:
        """{key: [base, scale, checksum]} of an adoption-evidence record (the part a
        digest binding may never change)."""
        import json as _json

        try:
            record = _json.loads(record_json) if isinstance(record_json, str) else dict(record_json)
            return {str(k): list(v.get("candidate") or []) for k, v in dict(record.get("keys") or {}).items()
                    if isinstance(v, dict)}
        except Exception:  # noqa: BLE001
            return {}

    def _bind_evidence_sql(self, run_id: str, binding: tuple | None, now: float) -> bool:
        """Write the digest-bound evidence ONCE (round 3 P0-3): an existing binding
        is never replaced by evidence claiming other candidate tuples (the activation
        frontier check must read the evidence of the bytes the adopter installed)."""
        if not binding:
            return True
        key, record_json = binding
        import json as _json

        try:
            term = int(_json.loads(record_json).get("writer_term", 0) or 0)
        except Exception:  # noqa: BLE001 - an unparseable binding is not written
            return False
        row = self._db.execute(
            "SELECT record_json FROM promotion_heads WHERE run_id=? AND key=?", (run_id, str(key)),
        ).fetchone()
        if row is not None:
            if self.evidence_candidate_tuples(row[0]) != self.evidence_candidate_tuples(record_json):
                self._record("adoption_evidence_rebind_refused", 1.0)
            return self.evidence_candidate_tuples(row[0]) == self.evidence_candidate_tuples(record_json)
        self._db.execute(
            "INSERT INTO promotion_heads (run_id, key, writer_term, record_json, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(run_id, key) DO UPDATE SET writer_term=excluded.writer_term, "
            "record_json=excluded.record_json, updated_at=excluded.updated_at",
            (run_id, str(key), term, str(record_json), float(now)),
        )
        return True

    def content_floor_sources(self, run_id: str) -> set:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT source FROM promotion_content_floor WHERE run_id=?", (run_id,),
            ).fetchall()
        return {str(r[0]) for r in rows}

    def bind_standing_evidence(self, run_id: str, digest: str, key: str, record_json: str, floor: dict,
                               now: float | None = None) -> bool:
        """Migration (round 3 P0-4): bind a standing PENDING's evidence (accepted by a
        pre-upgrade authority, still under the mutable slot key) to its digest and merge
        its candidate tuples into the content floor, in ONE transaction, iff it is still
        the standing PENDING and nothing is bound yet."""
        now = time.time() if now is None else float(now)
        with self._lock, self._db:
            pen = self._db.execute(
                "SELECT digest FROM owner_assignments WHERE run_id=? AND status='pending' ORDER BY revision DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if pen is None or str(pen[0]) != str(digest):
                return False
            if self._db.execute("SELECT 1 FROM promotion_heads WHERE run_id=? AND key=?", (run_id, str(key))).fetchone():
                return False
            try:
                self._bind_evidence_sql(run_id, (key, record_json), now)
                self._merge_content_floor_sql(run_id, floor, f"migrated:{str(digest)[:16]}", now)
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise
        self._record("adoption_evidence_migrated", 1.0)
        return True

    def load_content_floor(self, run_id: str) -> dict:
        """{key: (base, scale, checksum)} -- the committed content floor."""
        query = "SELECT key, base_version, scale_version, checksum FROM promotion_content_floor WHERE run_id=?"
        ok, rows = self._ro_fetchall(query, (run_id,))
        if not ok:
            with self._lock:
                rows = self._db.execute(query, (run_id,)).fetchall()
        return {str(r[0]): (int(r[1]), int(r[2]), str(r[3])) for r in rows}

    def resolve_assignment(self, run_id: str, digest: str, *, burn_if_absent: bool = False,
                           now: float | None = None, head: tuple | None = None) -> dict:
        """AUTHORITATIVE digest-specific outcome of an assignment attempt (the
        2026-09-23 review P0: an ambiguous CAS/activation reply is resolved here,
        never from a possibly stale GetAssignment read). Atomic under the store
        lock. ``status``:

        - ``pending``           the digest is the standing PENDING;
        - ``active``            the digest is the ACTIVE head;
        - ``superseded_active`` it WAS active and a later activation replaced it;
        - ``burned``            superseded without activation, withdrawn, or
                                tombstoned -- it can never activate;
        - ``absent``            never held here (and, with ``burn_if_absent``,
                                now TOMBSTONED: a late/in-flight proposal of it
                                loses the CAS, so absence becomes final:
                                ``tombstoned=True``).

        ``head`` (key, record_json, writer_term): an abandonment head written in the
        SAME transaction as the tombstone (the adopter's retry directive for an
        attempt whose proposal never landed is never lost to a crash).
        """
        now = time.time() if now is None else float(now)
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT status, revision FROM owner_assignments WHERE run_id=? AND digest=?",
                (run_id, str(digest)),
            ).fetchone()
            burned = self._db.execute(
                "SELECT superseded_by FROM promotion_burned WHERE run_id=? AND digest=?",
                (run_id, str(digest)),
            ).fetchone()
            act = self._db.execute(
                "SELECT digest, revision FROM owner_assignments WHERE run_id=? AND status='active' "
                "ORDER BY revision DESC LIMIT 1", (run_id,),
            ).fetchone()
            pen = self._db.execute(
                "SELECT digest, revision FROM owner_assignments WHERE run_id=? AND status='pending' "
                "ORDER BY revision DESC LIMIT 1", (run_id,),
            ).fetchone()
            tombstoned = False
            if row is not None and str(row[0]) == "pending":
                status = "pending"
            elif row is not None and str(row[0]) == "active":
                status = "active"
            elif burned is not None:
                status = "burned"
            elif row is not None and str(row[0]) == "superseded":
                # superseded WITHOUT a burn marker: only an activation of a later
                # record supersedes an ACTIVE row (the propose path always burns)
                status = "superseded_active"
            else:
                status = "absent"
                if burn_if_absent:
                    self._db.execute(
                        "INSERT OR IGNORE INTO promotion_burned (run_id, digest, superseded_by, created_at) "
                        "VALUES (?,?,?,?)",
                        (run_id, str(digest), "resolved_absent", now),
                    )
                    if head is not None:
                        # the abandonment directive commits WITH the tombstone
                        self._upsert_head_sql(run_id, head, now)
                    self._db.commit()
                    self._record("assignments_resolved_absent_tombstoned", 1.0)
                    tombstoned = True
            self._record(f"assignments_resolved_{status}", 1.0)
        return {
            "digest": str(digest), "status": status, "tombstoned": tombstoned,
            "revision": int(row[1]) if row is not None else -1,
            "burned_by": str(burned[0]) if burned is not None else "",
            "active_digest": str(act[0]) if act is not None else "",
            "active_revision": int(act[1]) if act is not None else -1,
            "pending_digest": str(pen[0]) if pen is not None else "",
            "pending_revision": int(pen[1]) if pen is not None else -1,
        }

    def _burn_assignment_locked(
        self, run_id: str, digest: str, superseded_by: str, now: float
    ) -> dict:
        """Record a superseded-without-activation PENDING as burned and GC
        the per-key promotion heads + escrow rows bound to it (their
        ``assignment_digest``). Caller holds the store lock; this commits."""
        heads, cids = self._burn_assignment_sql(run_id, digest, superseded_by, now)
        self._db.commit()
        if cids:
            self._collect_blobs(cids)
        self._record("assignments_burned", 1.0)
        self._record("promotion_heads_burned", float(heads))
        return {"heads": heads, "escrow": len(cids)}

    def _burn_assignment_sql(
        self, run_id: str, digest: str, superseded_by: str, now: float
    ) -> tuple[int, set]:
        """The burn's SQL only (no commit, no blob GC): the caller composes it
        into ONE transaction (the withdrawal) or commits it itself."""
        import json as _json

        self._db.execute(
            "INSERT OR IGNORE INTO promotion_burned "
            "(run_id, digest, superseded_by, created_at) VALUES (?,?,?,?)",
            (run_id, str(digest), str(superseded_by), float(now)),
        )
        heads = 0
        floor: dict = {}
        for key, record_json in self._db.execute(
            "SELECT key, record_json FROM promotion_heads WHERE run_id=?",
            (run_id,),
        ).fetchall():
            try:
                record = _json.loads(record_json)
                bound = str(record.get("assignment_digest", ""))
            except Exception:  # noqa: BLE001 - unparseable rows are not ours
                continue
            if bound == str(digest):
                source = provisional_head_source(str(key), record)
                if source is not None:
                    # the provisional head relabels its SOURCE content one base
                    # higher: the relabel dies with the burn, the source content
                    # stays a floor (never lower the committed high-water)
                    floor[str(key)] = source
                self._db.execute(
                    "DELETE FROM promotion_heads WHERE run_id=? AND key=?",
                    (run_id, str(key)),
                )
                heads += 1
        if floor:
            self._merge_content_floor_sql(run_id, floor, f"burned_head:{str(digest)[:16]}", now)
        cids = set()
        for key, cid, binding_json in self._db.execute(
            "SELECT key, cid, binding_json FROM promotion_escrow WHERE run_id=?",
            (run_id,),
        ).fetchall():
            try:
                bound = str(_json.loads(binding_json).get("assignment_digest", ""))
            except Exception:  # noqa: BLE001
                continue
            if bound == str(digest):
                self._db.execute(
                    "DELETE FROM promotion_escrow WHERE run_id=? AND key=?",
                    (run_id, str(key)),
                )
                cids.add(str(cid))
        return heads, cids

    def load_burned_assignments(self, run_id: str) -> set:
        """Digests of PENDINGs superseded without activation (never a
        source of promotion heads for the adoption-evidence check)."""
        # Pure SELECT. Callers (GetAssignment mirror install, Propose
        # refusals, _durable_promotion_heads) never hold self._lock, and
        # no store method reads this after an uncommitted write on the
        # writer connection — RO is safe.
        query = "SELECT digest FROM promotion_burned WHERE run_id=?"
        ok, rows = self._ro_fetchall(query, (run_id,))
        if not ok:
            with self._lock:
                rows = self._db.execute(query, (run_id,)).fetchall()
        return {str(r[0]) for r in rows}

    def purge_burned_promotion_state(self, run_id: str, digest: str) -> dict:
        """Explicit GC entry point (idempotent) for a burned digest."""
        with self._lock, self._db:
            return self._burn_assignment_locked(run_id, str(digest), "", time.time())

    def withdraw_pending_assignment(
        self, run_id: str, digest: str, directive_json: str, *,
        reason: str = "", requested_by: str = "", now: float | None = None,
        head: tuple | None = None,
    ) -> dict:
        """WITHDRAW the standing PENDING ``digest`` (B5, 2026-09-12) in ONE
        durable transaction: delete the row, delete the SUPERSEDED chain rows
        between it and the ACTIVE head (a burned retry chain ``ACTIVE -> A ->
        B``: A still owned the UNIQUE ``(run, prev_digest = ACTIVE)`` edge and
        every later proposal from ACTIVE would lose the CAS), burn every deleted
        digest (per-key heads / escrow rows GC'd; a replay of a burned digest
        is refused by the proposal handler; a late activation is refused as
        unknown), and write the audit row (directive, the withdrawn record,
        the deleted ancestors). A crash cannot leave the PENDING gone without
        the burn marker or the audit. The CALLER (server.ProposeAssignment)
        verified the proof. Idempotent: a digest already withdrawn or burned
        answers ``withdrawn=True, already=True``; a digest that is ACTIVE or
        unknown is never touched (``withdrawn=False``)."""
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        import json as _json

        now = time.time() if now is None else float(now)
        try:
            directive = _json.loads(directive_json) if directive_json else {}
        except ValueError:
            directive = {}
        if not isinstance(directive, dict):
            directive = {}

        def _int(value, default):
            try:
                return default if value is None else int(value)
            except (TypeError, ValueError):
                return default

        with self._lock, self._db:
            self._assign_cache.pop(run_id, None)
            row = self._db.execute(
                "SELECT status, json, prev_digest FROM owner_assignments WHERE run_id=? AND digest=?",
                (run_id, str(digest)),
            ).fetchone()
            burned = self._db.execute(
                "SELECT 1 FROM promotion_burned WHERE run_id=? AND digest=?",
                (run_id, str(digest)),
            ).fetchone() is not None
            if row is None and not burned:
                # A digest this store never held (a mirror that never replicated it):
                # the withdrawal is still a FACT decided at the authority -- record the
                # burn marker + audit so a delayed pre-withdrawal answer can never
                # install it here (Review round 3 #3). ``tombstoned`` tells the caller
                # nothing standing was removed.
                self._db.execute(
                    "INSERT OR IGNORE INTO promotion_burned (run_id, digest, superseded_by, created_at) VALUES (?,?,?,?)",
                    (run_id, str(digest), "withdrawn", now),
                )
                self._db.execute(
                    "INSERT OR IGNORE INTO assignment_withdrawals "
                    "(run_id, digest, slot, adopter, term_floor, directive_json, record_json, ancestors_json, "
                    "reason, requested_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, str(digest), _int(directive.get("checkpoint_slot"), -1),
                     _int(directive.get("node"), -1), _int(directive.get("term_floor"), 0),
                     str(directive_json or ""), "", "[]",
                     str(reason or "")[:120], str(requested_by or "")[:60], now),
                )
                self._db.commit()
                return {"withdrawn": True, "already": True, "tombstoned": True, "heads": 0, "escrow": 0, "ancestors": []}
            status = str(row[0]) if row is not None else "burned"
            record_json = str(row[1]) if row is not None else ""
            if status == "active":
                return {"withdrawn": False, "reason": "active"}
            already = status != "pending"
            heads = 0
            cids: set = set()
            ancestors: list = []
            if not already:
                # the superseded chain rows this PENDING descends from, down to (excluding)
                # the ACTIVE head: deleted with it so the parent edge is free again
                parent = str(row[2])
                seen = {str(digest)}
                while parent and parent not in seen:
                    seen.add(parent)
                    prow = self._db.execute(
                        "SELECT status, json, prev_digest FROM owner_assignments WHERE run_id=? AND digest=?",
                        (run_id, parent),
                    ).fetchone()
                    if prow is None or str(prow[0]) != "superseded":
                        break
                    ancestors.append({"digest": parent, "json": str(prow[1])})
                    parent = str(prow[2])
                try:
                    for victim in [str(digest)] + [a["digest"] for a in ancestors]:
                        self._db.execute(
                            "DELETE FROM owner_assignments WHERE run_id=? AND digest=? AND status IN ('pending', 'superseded')",
                            (run_id, victim),
                        )
                        h, c = self._burn_assignment_sql(run_id, victim, "withdrawn", now)
                        heads += int(h)
                        cids |= set(c)
                    self._db.execute(
                        "INSERT OR IGNORE INTO assignment_withdrawals "
                        "(run_id, digest, slot, adopter, term_floor, directive_json, record_json, ancestors_json, "
                        "reason, requested_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, str(digest), _int(directive.get("checkpoint_slot"), -1),
                         _int(directive.get("node"), -1), _int(directive.get("term_floor"), 0),
                         str(directive_json or ""), record_json, _json.dumps(ancestors, sort_keys=True),
                         str(reason or "")[:120], str(requested_by or "")[:60], now),
                    )
                    if head is not None:
                        # the abandonment head (the adopter's retry directive / the
                        # coordinator's fence) commits WITH the withdrawal (2026-09-23
                        # review P1: a crash between them lost the directive)
                        self._upsert_head_sql(run_id, head, now)
                    self._db.commit()
                except Exception:
                    self._db.rollback()
                    raise
                self._record("assignments_withdrawn", 1.0)
                self._record("assignments_burned", 1.0 + float(len(ancestors)))
                self._record("promotion_heads_burned", float(heads))
                if cids:
                    self._collect_blobs(cids)
            else:
                # already withdrawn/burned: make sure the marker + audit exist (a replay
                # after a partial earlier attempt), nothing else moves
                self._db.execute(
                    "INSERT OR IGNORE INTO promotion_burned (run_id, digest, superseded_by, created_at) VALUES (?,?,?,?)",
                    (run_id, str(digest), "withdrawn", now),
                )
                self._db.execute(
                    "INSERT OR IGNORE INTO assignment_withdrawals "
                    "(run_id, digest, slot, adopter, term_floor, directive_json, record_json, ancestors_json, "
                    "reason, requested_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, str(digest), _int(directive.get("checkpoint_slot"), -1),
                     _int(directive.get("node"), -1), _int(directive.get("term_floor"), 0),
                     str(directive_json or ""), record_json, "[]",
                     str(reason or "")[:120], str(requested_by or "")[:60], now),
                )
                self._db.commit()
        return {"withdrawn": True, "already": already, "heads": int(heads), "escrow": len(cids),
                "ancestors": [a["digest"] for a in ancestors]}

    def _upsert_head_sql(self, run_id: str, head: tuple, now: float) -> bool:
        """Term-monotonic head upsert (no commit): (key, record_json, writer_term)."""
        key, record_json, term = head
        row = self._db.execute(
            "SELECT writer_term FROM promotion_heads WHERE run_id=? AND key=?", (run_id, str(key)),
        ).fetchone()
        if row is not None and int(row[0]) > int(term):
            return False
        self._db.execute(
            "INSERT INTO promotion_heads (run_id, key, writer_term, record_json, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(run_id, key) DO UPDATE SET writer_term=excluded.writer_term, "
            "record_json=excluded.record_json, updated_at=excluded.updated_at",
            (run_id, str(key), int(term), str(record_json), float(now)),
        )
        return True

    def repair_withdrawal_head(self, run_id: str, digest: str, head: tuple, now: float | None = None) -> bool:
        """Replay repair: a digest WITHDRAWN by an abandonment whose audit row names
        the same directive gets its abandonment head (re)written, term-monotonic.
        False when the digest was not withdrawn or the audit names another directive."""
        import json as _json

        now = time.time() if now is None else float(now)
        key, record_json, term = head
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT directive_json FROM assignment_withdrawals WHERE run_id=? AND digest=?", (run_id, str(digest)),
            ).fetchone()
            if row is None:
                return False
            try:
                audited = _json.loads(row[0] or "{}")
                offered = _json.loads(record_json)
            except ValueError:
                return False
            fields = ("schema", "against_digest", "checkpoint_slot", "node", "term_floor")
            if not isinstance(audited, dict) or any(audited.get(f) != offered.get(f) for f in fields):
                return False
            wrote = self._upsert_head_sql(run_id, head, now)
            self._db.commit()
        return wrote

    def load_withdrawal_floors(self, run_id: str) -> dict:
        """{block: max term_floor} over every withdrawn PENDING of ``run_id``: a
        later adoption of a withdrawn block must carry a term at or above it
        (the proposal handler enforces it against old clients too)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT slot, term_floor FROM assignment_withdrawals WHERE run_id=? AND slot >= 0",
                (run_id,),
            ).fetchall()
        floors: dict = {}
        for slot, floor in rows:
            floors[int(slot)] = max(int(floors.get(int(slot), 0)), int(floor))
        return floors

    def load_assignment_withdrawals(self, run_id: str) -> list[dict]:
        """The audit rows of every withdrawn PENDING of ``run_id`` (oldest first)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT digest, slot, adopter, term_floor, directive_json, record_json, ancestors_json, reason, "
                "requested_by, created_at FROM assignment_withdrawals WHERE run_id=? ORDER BY created_at, digest", (run_id,),
            ).fetchall()
        import json as _json

        return [
            {"digest": str(r[0]), "slot": int(r[1]), "adopter": int(r[2]), "term_floor": int(r[3]),
             "directive_json": str(r[4]), "record_json": str(r[5]), "ancestors": _json.loads(r[6] or "[]"),
             "reason": str(r[7]), "requested_by": str(r[8]), "created_at": float(r[9])}
            for r in rows
        ]

    @fenced_authority_write
    def activate_assignment(self, run_id: str, digest: str) -> bool:
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        with self._lock, self._db:
            self._assign_cache.pop(run_id, None)
            cur = self._db.execute(
                "UPDATE owner_assignments SET status='active' "
                "WHERE run_id=? AND digest=? AND status='pending'",
                (run_id, digest),
            )
            if cur.rowcount:
                # Exactly one active per run: retire the predecessor.
                self._db.execute(
                    "UPDATE owner_assignments SET status='superseded' "
                    "WHERE run_id=? AND status='active' AND digest != ?",
                    (run_id, digest),
                )
                self._db.commit()
                self._record("assignments_activated", 1.0)
                return True
            row = self._db.execute(
                "SELECT status FROM owner_assignments "
                "WHERE run_id=? AND digest=?", (run_id, digest),
            ).fetchone()
            return bool(row is not None and row[0] == "active")

    def load_assignments(self, run_id: str) -> tuple[str, str]:
        """(active_json, pending_json) — empty strings when absent."""
        hit = self._assign_cache.get(run_id)
        if hit is not None:
            return hit
        # One statement so active+pending share a WAL snapshot. Two
        # sequential RO queries could tear across a commit; under
        # self._lock that cannot happen because writers share the lock.
        # Callers (Deliver fence, GetAssignment, Poll-adjacent holder
        # cache) never hold self._lock, and no store method calls this
        # after an uncommitted writer-connection write — RO is safe.
        query = (
            "SELECT "
            "(SELECT json FROM owner_assignments "
            " WHERE run_id=? AND status='active' "
            " ORDER BY revision DESC LIMIT 1), "
            "(SELECT json FROM owner_assignments "
            " WHERE run_id=? AND status='pending' "
            " ORDER BY revision DESC LIMIT 1)"
        )
        params = (run_id, run_id)

        def _pair(row) -> tuple[str, str]:
            if not row:
                return ("", "")
            return (
                str(row[0]) if row[0] is not None else "",
                str(row[1]) if row[1] is not None else "",
            )

        ok, row = self._ro_fetchone(query, params)
        if not ok:
            with self._lock:
                hit = self._assign_cache.get(run_id)
                if hit is not None:
                    return hit
                row = self._db.execute(query, params).fetchone()
                result = _pair(row)
                self._assign_cache[run_id] = result
            return result
        # Do not fill the cache from a RO snapshot: a writer pops the
        # entry before mutating, and a snapshot taken before that commit
        # must not resurrect the old pair after the pop.
        return _pair(row)

    def mirror_assignments(
        self, run_id: str, active_json: str, pending_json: str, now: float
    ) -> None:
        """Persist a READ replica of the authority's assignment state on a
        non-authority relay (r2 P0-2): the Deliver-side ownership fences
        consult the local store, and without a replica they only ever
        fired on the authority. CAS decisions still live exclusively at
        the authority — this upserts what it already decided."""
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        import json as _json

        with self._lock, self._db:
            self._assign_cache.pop(run_id, None)
            for status, payload in (
                ("active", active_json),
                ("pending", pending_json),
            ):
                if not payload:
                    continue
                try:
                    rec = _json.loads(payload)
                    digest_src = payload
                except Exception:
                    continue
                from mesh.runtime.owner_assignment import (
                    OwnerAssignment,
                    assignment_digest,
                )

                try:
                    parsed = OwnerAssignment.from_json_dict(rec)
                    digest = assignment_digest(parsed)
                    prev = str(parsed.prev_digest)
                    revision = int(parsed.revision)
                except Exception:
                    continue
                self._db.execute(
                    "UPDATE owner_assignments SET status='superseded' "
                    "WHERE run_id=? AND status=? AND digest!=?",
                    (run_id, status, digest),
                )
                try:
                    self._db.execute(
                        "INSERT INTO owner_assignments (run_id, digest, "
                        "prev_digest, revision, status, json, created_at) "
                        "VALUES (?,?,?,?,?,?,?) "
                        "ON CONFLICT(run_id, digest) DO UPDATE SET "
                        "status=excluded.status, json=excluded.json",
                        (run_id, digest, prev, revision, status,
                         digest_src, float(now)),
                    )
                except sqlite3.IntegrityError:
                    # (run_id, prev_digest) collision: a superseded rival
                    # replica already holds that edge — replace it with
                    # what the authority actually serves.
                    self._db.execute(
                        "DELETE FROM owner_assignments "
                        "WHERE run_id=? AND prev_digest=?",
                        (run_id, prev),
                    )
                    self._db.execute(
                        "INSERT INTO owner_assignments (run_id, digest, "
                        "prev_digest, revision, status, json, created_at) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (run_id, digest, prev, revision, status,
                         digest_src, float(now)),
                    )
            self._db.commit()

    def supersede_stale_pending(
        self, run_id: str, active_digest: str
    ) -> int:
        """Mark mirrored 'pending' rows other than ``active_digest`` as
        superseded (B13a mirror follow-through): once the authority
        serves an ACTIVE with no pending, a mirror-only relay must not
        keep an old pending row alive — its composer fence would never
        lift here.  Authority-side rows are unaffected in practice: the
        propose path already supersedes a chained-onto pending, and this
        is only invoked from the mirror install."""
        with self._lock, self._db:
            self._assign_cache.pop(run_id, None)
            cur = self._db.execute(
                "UPDATE owner_assignments SET status='superseded' "
                "WHERE run_id=? AND status='pending' AND digest != ?",
                (run_id, str(active_digest)),
            )
            self._db.commit()
        return int(cur.rowcount)

    def load_assignment_json_by_digest(
        self, run_id: str, digest: str
    ) -> str:
        # Pure SELECT. Callers (_pending_fenced_composers, Propose parent
        # lookup) never hold self._lock; no store method reads this after
        # an uncommitted write on the writer connection — RO is safe.
        query = (
            "SELECT json FROM owner_assignments "
            "WHERE run_id=? AND digest=?"
        )
        params = (run_id, digest)
        ok, row = self._ro_fetchone(query, params)
        if not ok:
            with self._lock:
                row = self._db.execute(query, params).fetchone()
        return str(row[0]) if row else ""

    def finalized_checkpoint_step_visible(
        self,
        run_id: str,
        step: int,
        *,
        scan_limit: int = 6000,
        max_blob_bytes: int = 1 << 16,
    ) -> bool:
        """Whether a fleet-checkpoint FINAL record for ``step`` is visible
        in this relay's pub/sub mailbox (B13b: `at_step` for assignment
        activation must equal a FINALIZED commit step the relay can SEE,
        never an operator-typed number).

        Fleet-checkpoint barriers ride BackbonePubSub topics, which are
        reserved mailbox slots (client.topic_slot: ids 1_000_000..
        1_099_999).  The pointer wire records are small JSON envelopes
        {"payload": {"kind": "final"|"final-ack", "step": N, ...}, "sig"}.
        The signature is the fleet's HMAC, which the relay cannot verify —
        this is a typo fence for honest operators (the declared threat
        model), not an authentication boundary.  Read-only; bounded scan
        of the newest rows; failures parse as "not visible".
        """
        import json as _json

        want = int(step)
        # The barrier publishes its pointers to the DURABLE checkpoint-heads
        # lane (px/fleet_checkpoint._publish -> checkpoint_heads_put ->
        # promotion_heads, key fleet_checkpoint:<topic>:<identity>:<step>:
        # <kind>:<slot>) since the durable-heads transport landed; the
        # mailbox scan below is the legacy path (v11 soak 2026-09-10: the
        # probe never saw a FINAL record, and failover's at_step check
        # reads this same probe).
        with self._lock:
            heads = self._db.execute(
                "SELECT record_json FROM promotion_heads WHERE run_id=? "
                "AND key LIKE 'fleet_checkpoint:%' AND (key LIKE ? OR key LIKE ?)",
                (run_id, f"%:{want}:final:%", f"%:{want}:final-ack:%"),
            ).fetchall()
        for (record_json,) in heads:
            try:
                record = _json.loads(record_json)
                pointer = record.get("pointer") if isinstance(record, dict) else None
                payload = pointer.get("payload") if isinstance(pointer, dict) else None
                if (
                    isinstance(payload, dict)
                    and str(payload.get("kind")) in ("final", "final-ack")
                    and int(payload.get("step", -1)) == want
                ):
                    return True
            except Exception:  # noqa: BLE001 - unreadable rows are skipped
                continue
        with self._mail_lock:
            rows = self._mail_db.execute(
                "SELECT cid, nbytes FROM mailbox "
                "WHERE run_id=? AND kind='pubsub' "
                "AND composer_id >= 1000000 AND composer_id < 1100000 "
                "ORDER BY sequence DESC LIMIT ?",
                (run_id, int(scan_limit)),
            ).fetchall()
        for cid, nbytes in rows:
            if int(nbytes) > int(max_blob_bytes):
                continue
            try:
                envelope = _json.loads(
                    self.blobs.get(str(cid)).decode("utf-8", "replace")
                )
                payload = envelope.get("payload")
                if not isinstance(payload, dict):
                    continue
                if str(payload.get("kind")) not in ("final", "final-ack"):
                    continue
                if int(payload.get("step", -1)) == want:
                    return True
            except Exception:  # noqa: BLE001 - unreadable rows are skipped
                continue
        return False

    def put_promotion_heads(
        self, run_id: str, items: list[tuple[str, str]], now: float
    ) -> list[tuple[str, str]]:
        """Term-monotonic upsert of per-key promotion heads.

        items = [(key, record_json)]; record_json must carry an integer
        "writer_term". A regression (term < standing) keeps the standing
        row. Returns the standing (key, record_json) for every input key
        so callers always see the durable truth.
        """
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        import json as _json

        if any(str(key).startswith(("fleet_checkpoint:", "fleet_snapshot_active:")) for key, _ in items):
            if not all(str(key).startswith(("fleet_checkpoint:", "fleet_snapshot_active:")) for key, _ in items):
                raise ValueError("checkpoint records cannot share a promotion-head batch")
            return self._put_checkpoint_heads(run_id, items, now)

        out: list[tuple[str, str]] = []
        with self._lock, self._db:
            for key, record_json in items:
                if is_reserved_head_key(str(key)):
                    # digest-bound evidence is written ONLY by the CAS transaction
                    # (round 6 P0): an ordinary head write never replaces it
                    self._record("promotion_head_reserved_refused", 1.0)
                    row = self._db.execute(
                        "SELECT record_json FROM promotion_heads WHERE run_id=? AND key=?", (run_id, key),
                    ).fetchone()
                    out.append((key, str(row[0]) if row else ""))
                    continue
                conflict = self._head_source_conflict_sql(run_id, str(key), record_json)
                if conflict:
                    # a per-key head whose source contradicts the digest-bound evidence it
                    # names is never durable truth (round 7 P0)
                    self._record("promotion_head_source_conflict_refused", 1.0)
                    row = self._db.execute(
                        "SELECT record_json FROM promotion_heads WHERE run_id=? AND key=?", (run_id, key),
                    ).fetchone()
                    out.append((key, str(row[0]) if row else ""))
                    continue
                try:
                    term = int(_json.loads(record_json)["writer_term"])
                except Exception:
                    self._record("promotion_head_unparseable", 1.0)
                    row = self._db.execute(
                        "SELECT record_json FROM promotion_heads "
                        "WHERE run_id=? AND key=?", (run_id, key),
                    ).fetchone()
                    out.append((key, str(row[0]) if row else ""))
                    continue
                row = self._db.execute(
                    "SELECT writer_term, record_json FROM promotion_heads "
                    "WHERE run_id=? AND key=?", (run_id, key),
                ).fetchone()
                if row is not None and int(row[0]) > term:
                    self._record("promotion_head_term_regression", 1.0)
                    out.append((key, str(row[1])))
                    continue
                self._db.execute(
                    "INSERT INTO promotion_heads "
                    "(run_id, key, writer_term, record_json, updated_at) "
                    "VALUES (?,?,?,?,?) "
                    "ON CONFLICT(run_id, key) DO UPDATE SET "
                    "writer_term=excluded.writer_term, "
                    "record_json=excluded.record_json, "
                    "updated_at=excluded.updated_at",
                    (run_id, key, term, record_json, float(now)),
                )
                out.append((key, record_json))
            self._db.commit()
        return out

    def _put_checkpoint_heads(self, run_id, items, now):
        """Write-once checkpoint heads, fsynced BEFORE acknowledging receipt.

        FULL must be selected before the write transaction starts; an empty
        commit after a NORMAL commit would not establish power-loss durability.
        """
        import json as _json
        out = []
        with self._lock:
            with self._durable_transaction():
                for key, record_json in items:
                    terminal = str(key).startswith('fleet_checkpoint:model_export_final:')
                    if terminal:
                        from mesh.runtime.model_export_final import verify_record
                        # Authenticate BEFORE inserting an immutable head. A
                        # network caller cannot poison a future receipt slot.
                        verify_record(str(key), record_json, run_id=str(run_id))
                    term = int(_json.loads(record_json)["writer_term"])
                    row = self._db.execute(
                        "SELECT record_json,writer_term FROM promotion_heads WHERE run_id=? AND key=?",
                        (run_id, key)).fetchone()
                    if row is not None:
                        if terminal:
                            try:
                                verify_record(str(key), str(row[0]), run_id=str(run_id))
                            except ValueError:
                                # Repair unsigned/forged records left by an
                                # older unauthenticated deployment. A valid
                                # signed standing record remains immutable.
                                self._db.execute(
                                    "UPDATE promotion_heads SET writer_term=?,record_json=?,updated_at=? WHERE run_id=? AND key=?",
                                    (term,record_json,float(now),run_id,key))
                                out.append((key,record_json))
                                continue
                        if str(key).startswith("fleet_snapshot_active:") and term > int(row[1]):
                            standing = _json.loads(row[0]).get("document", {})
                            incoming = _json.loads(record_json).get("document", {})
                            if (standing.get("wave_id") == incoming.get("wave_id")
                                    and standing.get("phase") in ("RELEASE", "ABORT")):
                                # Terminal decisions are irrevocable. A stale
                                # veto racing certified release must not split
                                # owners into released and aborted captures.
                                out.append((key, str(row[0])))
                                continue
                            self._db.execute(
                                "UPDATE promotion_heads SET writer_term=?,record_json=?,updated_at=? WHERE run_id=? AND key=?",
                                (term,record_json,float(now),run_id,key))
                            if incoming.get("phase") in ("RELEASE", "ABORT"):
                                decision_key = "fleet_checkpoint:snapshot:" + str(key).split(":", 1)[1] + ":" + str(int(incoming["wave_id"])) + ":decision:terminal"
                                self._db.execute(
                                    "INSERT OR IGNORE INTO promotion_heads (run_id,key,writer_term,record_json,updated_at) VALUES (?,?,?,?,?)",
                                    (run_id,decision_key,term,record_json,float(now)))
                            out.append((key,record_json))
                            continue
                        if str(row[0]) != record_json:
                            self._record("checkpoint_head_conflict", 1.0)
                        out.append((key, str(row[0])))
                        continue
                    self._db.execute(
                        "INSERT INTO promotion_heads (run_id,key,writer_term,record_json,updated_at) "
                        "VALUES (?,?,?,?,?)", (run_id, key, term, record_json, float(now)))
                    out.append((key, record_json))
        return out

    def load_promotion_heads(
        self, run_id: str, keys: list[str] | None = None
    ) -> list[tuple[str, str]]:
        # Pure SELECT. Deliver fence / GetAssignment finality / Poll do
        # not hold self._lock across an uncommitted write then this read
        # (server.py never takes store._lock; store writers inline their
        # own SELECTs under the lock instead of calling this). RO is safe.
        # `if keys` is falsy for [] / None — empty list still means ALL,
        # matching the locked path.
        keys = list(keys) if keys else keys   # any iterable, as the locked path accepted
        if keys:
            found: dict = {}
            ok_all = True
            chunk_size = 400
            for i in range(0, len(keys), chunk_size):
                chunk = keys[i:i + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                query = (
                    "SELECT key, record_json FROM promotion_heads "
                    f"WHERE run_id=? AND key IN ({placeholders})"
                )
                params = (run_id, *chunk)
                ok, fetched = self._ro_fetchall(query, params)
                if not ok:
                    ok_all = False
                    break
                for row in fetched:
                    found[row[0]] = row
            if ok_all:
                rows = [found[k] for k in keys if k in found]
            else:
                with self._lock:
                    rows = []
                    for key in keys:
                        row = self._db.execute(
                            "SELECT key, record_json FROM promotion_heads "
                            "WHERE run_id=? AND key=?", (run_id, key),
                        ).fetchone()
                        if row is not None:
                            rows.append(row)
        else:
            query = (
                "SELECT key, record_json FROM promotion_heads "
                "WHERE run_id=? ORDER BY key"
            )
            ok, rows = self._ro_fetchall(query, (run_id,))
            if not ok:
                with self._lock:
                    rows = self._db.execute(query, (run_id,)).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def escrow_keyframe(
        self, run_id: str, key: str, payload: bytes,
        binding_json: str, now: float,
    ) -> str:
        """Pin one promotion keyframe outside every TTL. Idempotent for
        byte-identical payloads; a DIFFERENT payload for a standing
        (run, key) escrow is refused (escrow is write-once until
        released — a half-promoted retry must release first or match)."""
        import json as _json

        def _bound(binding) -> str:
            try:
                return str(_json.loads(binding or "{}").get("assignment_digest", "") or "")
            except Exception:  # noqa: BLE001 - an unreadable binding binds nothing
                return ""

        with self._lock, self._db:
            cid = self.blobs.put(payload)
            row = self._db.execute(
                "SELECT cid, binding_json FROM promotion_escrow "
                "WHERE run_id=? AND key=?", (run_id, key),
            ).fetchone()
            if row is not None:
                if str(row[0]) == cid and _bound(row[1]) == _bound(binding_json):
                    return cid
                if str(row[0]) == cid:
                    # identical bytes pinned for ANOTHER assignment digest (a same-term
                    # contender): never a receipt for this digest -- the owner's bound
                    # release would delete the pin under it (2026-09-23 review P0)
                    raise ValueError(
                        f"escrow_conflict: {key} is pinned for another assignment digest"
                    )
                raise ValueError(
                    f"escrow_conflict: {key} holds {row[0]}, got {cid}"
                )
            self._db.execute(
                "INSERT INTO promotion_escrow "
                "(run_id, key, cid, binding_json, created_at) "
                "VALUES (?,?,?,?,?)",
                (run_id, key, cid, binding_json, float(now)),
            )
            self._db.commit()
            self._record("promotion_escrow_pinned", 1.0)
        return cid

    def release_escrow(self, run_id: str, key: str = "", digest: str = "") -> int:
        """Release escrow rows (one key, or every row for the run when
        key is empty) and GC now-unreferenced blobs.

        ``digest`` (2026-09-23 review P0): release ONLY a row whose binding
        names this assignment digest -- a same-term contender's abort can
        never delete the winner's pinned keyframe."""
        with self._lock, self._db:
            if key and digest:
                import json as _json

                rows = []
                for cid, binding_json in self._db.execute(
                    "SELECT cid, binding_json FROM promotion_escrow WHERE run_id=? AND key=?", (run_id, key),
                ).fetchall():
                    try:
                        bound = str(_json.loads(binding_json).get("assignment_digest", ""))
                    except Exception:  # noqa: BLE001 - an unreadable binding is never ours
                        bound = ""
                    if bound == str(digest):
                        rows.append((cid,))
                if not rows:
                    self._record("promotion_escrow_release_not_owner", 1.0)
                    return 0
                self._db.execute(
                    "DELETE FROM promotion_escrow WHERE run_id=? AND key=?", (run_id, key),
                )
            elif key:
                rows = self._db.execute(
                    "SELECT cid FROM promotion_escrow "
                    "WHERE run_id=? AND key=?", (run_id, key),
                ).fetchall()
                self._db.execute(
                    "DELETE FROM promotion_escrow "
                    "WHERE run_id=? AND key=?", (run_id, key),
                )
            else:
                rows = self._db.execute(
                    "SELECT cid FROM promotion_escrow WHERE run_id=?",
                    (run_id,),
                ).fetchall()
                self._db.execute(
                    "DELETE FROM promotion_escrow WHERE run_id=?", (run_id,)
                )
            self._db.commit()
            cids = {str(r[0]) for r in rows}
            if cids:
                self._collect_blobs(cids)
        return len(cids)

    # ---------------------------------------------------- keyframe heads --
    # Pack-free learner hydration (HYDRATION_DESIGN.md). One row per
    # (run, expert wire key) holding the LATEST owner keyframe frame the
    # relay has seen: passive capture from state fan-out ingest, plus the
    # direct PutKeyframeHead refresh lane. Retention: heads carry no TTL;
    # a superseded head's blob is collected at upsert, and purge_run
    # drops the whole run's heads with the rest of the generation.

    _KEYFRAME_HEAD_COLUMNS = (
        "wire_key", "membership_epoch", "base_version", "scale_version",
        "writer_term", "state_checksum", "cid", "nbytes", "source_step",
        "updated_at", "tail_epoch", "tail_term", "tail_version",
        "tail_checksum", "tail_updated_at", "lineage_epoch", "tail_lineage",
    )
    _KEYFRAME_HEAD_SELECT = (
        "SELECT wire_key, membership_epoch, base_version, scale_version, "
        "writer_term, state_checksum, cid, nbytes, source_step, "
        "updated_at, tail_epoch, tail_term, tail_version, tail_checksum, "
        "tail_updated_at, lineage_epoch, tail_lineage FROM keyframe_heads "
    )

    def _keyframe_head_row(self, row) -> dict:
        out = dict(zip(self._KEYFRAME_HEAD_COLUMNS, row))
        for field in (
            "membership_epoch", "base_version", "scale_version",
            "writer_term", "nbytes", "source_step", "tail_epoch",
            "tail_term", "tail_version", "lineage_epoch", "tail_lineage",
        ):
            out[field] = int(out[field])
        for field in ("wire_key", "state_checksum", "cid", "tail_checksum"):
            out[field] = str(out[field])
        for field in ("updated_at", "tail_updated_at"):
            out[field] = float(out[field])
        return out

    def _keyframe_head_select(self, run_id: str, wire_key: str):
        return self._db.execute(
            self._KEYFRAME_HEAD_SELECT + "WHERE run_id=? AND wire_key=?",
            (run_id, str(wire_key)),
        ).fetchone()

    @staticmethod
    def _head_order(fields_or_row: dict, tail: bool = False) -> tuple:
        # (epoch, term, lineage, version): the consumer's authority model
        # (Review round-14 P1) -- a lineage reset re-roots the key, versions
        # are monotonic within a lineage (resets mint above the floor).
        if tail:
            return (
                int(fields_or_row["tail_epoch"]),
                int(fields_or_row["tail_term"]),
                int(fields_or_row.get("tail_lineage", 0)),
                int(fields_or_row["tail_version"]),
            )
        return (
            int(fields_or_row["membership_epoch"]),
            int(fields_or_row["writer_term"]),
            int(fields_or_row.get("lineage_epoch", 0)),
            int(fields_or_row["base_version"]),
        )

    @fenced_authority_write
    def put_keyframe_head(
        self, run_id: str, payload: bytes, fields: dict, now: float
    ) -> tuple[bool, bool, dict | None]:
        """Monotonic upsert of one key's latest-keyframe head.

        ``fields`` must come from ``keyframe_head_fields_from_frame`` on
        the SAME ``payload`` with kind "keyframe" (the caller may have
        parsed it already; this keeps the ingest path to one parse).
        Ordering key is (membership_epoch, writer_term, base_version) --
        the consumer stage() law plus the B5 term fence plus epoch
        scoping (Review hydration review #9):

          * lower tuple than standing -> refused (zombie/stale);
          * higher tuple -> accepted (a promotion or new-epoch keyframe
            re-roots the key at any version);
          * equal tuple, same checksum -> DUPLICATE: no-op on the row,
            but the blob put above already restored a missing/corrupt
            standing blob (idempotent retry repair, review #6);
          * equal tuple, DIFFERENT checksum -> accepted, counted
            (`keyframe_head_conflict_overwrites`): the same-version owner
            repair class stage() must admit. Last-arrival ordering here
            exactly mirrors the live lane's own semantics for this class;
            the durable owner publication sequence is phase-1 work.

        Returns (accepted, duplicate, standing-row-after-the-call).
        """
        if str(fields.get("kind", "keyframe")) != "keyframe":
            raise ValueError("put_keyframe_head requires a keyframe frame")
        wire_key = str(fields["wire_key"])
        # Blob write outside the index lock, same as put_mail/put_round.
        cid = self.blobs.put(bytes(payload))
        with self._lock, self._db:
            row = self._keyframe_head_select(run_id, wire_key)
            standing = self._keyframe_head_row(row) if row else None
            offered = self._offered_head_order(fields, standing, tail=False)
            checksum = str(fields["state_checksum"])
            has_frame = standing is not None and standing["cid"]
            if has_frame:
                have = self._head_order(standing)
                if offered < have:
                    self._record("keyframe_head_stale_refused")
                    self._collect_blobs({cid})
                    return False, False, standing
                if offered == have:
                    if checksum == standing["state_checksum"]:
                        # A byte-identical retry's blobs.put above already
                        # re-materialized a missing standing blob. A same-
                        # state frame with DIFFERENT bytes (fresh update_id)
                        # must not leak its unreferenced blob.
                        self._record("keyframe_head_duplicates")
                        if cid != standing["cid"]:
                            self._collect_blobs({cid})
                        _retained_gone = not self.blobs.has(str(standing["cid"]))
                        if (
                            int(standing.get("lineage_epoch", 0)) < 0
                            and fields.get("lineage_known", True)
                            and (cid == standing["cid"] or _retained_gone)
                        ):
                            # Review round-17/18: the retry carries the authority
                            # the migration could not read -- resolve the row
                            # (and its tail when the tail is this state) from
                            # the RETAINED frame (same cid), or adopt the retry
                            # frame as the retained one when the original blob
                            # is gone (the row and its frame stay consistent).
                            _lin = int(fields.get("lineage_epoch", 0))
                            _tail_is_head = (
                                int(standing["tail_version"]) == int(standing["base_version"])
                                and int(standing["tail_epoch"]) == int(standing["membership_epoch"])
                                and int(standing["tail_term"]) == int(standing["writer_term"])
                                and str(standing["tail_checksum"]) == checksum
                            )
                            if cid != standing["cid"]:
                                # adopt the retry frame as the retained one
                                if not self.blobs.has(cid):
                                    self.blobs.put(bytes(payload))
                                self._db.execute(
                                    "UPDATE keyframe_heads SET cid=?, nbytes=?, updated_at=? WHERE run_id=? AND wire_key=?",
                                    (cid, int(fields["nbytes"]), float(now), run_id, wire_key),
                                )
                            self._db.execute(
                                "UPDATE keyframe_heads SET lineage_epoch=?, tail_lineage=CASE WHEN ? THEN ? ELSE tail_lineage END "
                                "WHERE run_id=? AND wire_key=?",
                                (_lin, 1 if _tail_is_head else 0, _lin, run_id, wire_key),
                            )
                            self._db.commit()
                            self._record("keyframe_head_lineage_resolved_by_retry")
                            standing = self._keyframe_head_row(self._keyframe_head_select(run_id, wire_key))
                        return False, True, standing
                    # Equal authority + version, DIFFERENT bytes: the
                    # producer equivocated. The live lane refuses this class
                    # (51f2 fail-closed) and so does the relay's expert log;
                    # the head keeps what it verified first (Review round-14
                    # P1: last-arrival used to overwrite an authoritative
                    # head with superseded bytes).
                    self._record("keyframe_head_conflict_refused")
                    self._collect_blobs({cid})
                    return False, False, standing
            superseded = (
                standing["cid"]
                if standing is not None
                and standing["cid"]
                and standing["cid"] != cid
                else None
            )
            # Tail advances with the keyframe too (a keyframe IS the
            # newest chain element the relay has proof of).
            tail = (
                self._head_order(standing, tail=True)
                if standing is not None
                else (-1, -1, -1, -1)
            )
            new_tail = max(tail, offered)
            tail_checksum = (
                checksum
                if new_tail == offered
                else standing["tail_checksum"]
            )
            # An offer judged without lineage (unresolved standing row)
            # lands with the FRAME's own lineage; a tail advanced by this
            # frame carries the same.
            stored_lineage = (
                int(offered[2]) if int(offered[2]) >= 0
                else (int(fields.get("lineage_epoch", 0)) if fields.get("lineage_known", True) else -1)
            )
            stored_tail_lineage = stored_lineage if new_tail == offered else int(new_tail[2])
            tail_updated = (
                float(now)
                if new_tail == offered
                else standing["tail_updated_at"]
            )
            # Restore-before-commit (review #8): the row must never
            # become durable while its blob is missing -- a crash between
            # commit and restore would leave a dangling GC root.
            if not self.blobs.has(cid):
                self._record("keyframe_head_blob_restored_after_race")
                self.blobs.put(bytes(payload))
            self._db.execute(
                "INSERT INTO keyframe_heads (run_id, wire_key, "
                "membership_epoch, base_version, scale_version, "
                "writer_term, state_checksum, cid, nbytes, source_step, "
                "updated_at, tail_epoch, tail_term, tail_version, "
                "tail_checksum, tail_updated_at, lineage_epoch, tail_lineage) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id, wire_key) DO UPDATE SET "
                "membership_epoch=excluded.membership_epoch, "
                "base_version=excluded.base_version, "
                "scale_version=excluded.scale_version, "
                "writer_term=excluded.writer_term, "
                "state_checksum=excluded.state_checksum, "
                "cid=excluded.cid, nbytes=excluded.nbytes, "
                "source_step=excluded.source_step, "
                "updated_at=excluded.updated_at, "
                "tail_epoch=excluded.tail_epoch, "
                "tail_term=excluded.tail_term, "
                "tail_version=excluded.tail_version, "
                "tail_checksum=excluded.tail_checksum, "
                "tail_updated_at=excluded.tail_updated_at, "
                "lineage_epoch=excluded.lineage_epoch, "
                "tail_lineage=excluded.tail_lineage",
                (run_id, wire_key, int(fields["membership_epoch"]),
                 int(fields["base_version"]), int(fields["scale_version"]),
                 int(fields["writer_term"]), checksum, cid,
                 int(fields["nbytes"]), int(fields["source_step"]),
                 float(now), new_tail[0], new_tail[1], new_tail[3],
                 tail_checksum, tail_updated,
                 stored_lineage, stored_tail_lineage),
            )
            self._db.commit()
            if superseded:
                self._collect_blobs({superseded})
            self._record("keyframe_heads_stored")
            self._record("keyframe_heads_stored_bytes", float(len(payload)))
            return True, False, self._keyframe_head_row(
                self._keyframe_head_select(run_id, wire_key)
            )

    def note_state_tail(self, run_id: str, fields: dict, now: float) -> bool:
        """Advance one key's live version TAIL from any state artifact.

        Patches cannot become heads (a relay cannot apply them) but they
        PROVE the chain moved -- recording (epoch, term, new_version) per
        key makes head staleness directly observable to joiners and to
        the probe (review #1: coverage never proves freshness). Rows
        created here carry cid='' until a keyframe arrives.
        """
        wire_key = str(fields["wire_key"])
        with self._lock, self._db:
            row = self._keyframe_head_select(run_id, wire_key)
            standing = self._keyframe_head_row(row) if row is not None else None
            offered = self._offered_head_order(fields, standing, tail=True)
            if row is not None:
                if offered <= self._head_order(standing, tail=True):
                    return False
                _tail_lineage = (
                    int(offered[2]) if int(offered[2]) >= 0
                    else (int(fields.get("lineage_epoch", 0)) if fields.get("lineage_known", True) else -1)
                )
                self._db.execute(
                    "UPDATE keyframe_heads SET tail_epoch=?, tail_term=?, "
                    "tail_version=?, tail_checksum=?, tail_updated_at=?, "
                    "tail_lineage=? WHERE run_id=? AND wire_key=?",
                    (offered[0], offered[1], offered[3],
                     str(fields["state_checksum"]), float(now), _tail_lineage,
                     run_id, wire_key),
                )
            else:
                self._db.execute(
                    "INSERT INTO keyframe_heads (run_id, wire_key, "
                    "membership_epoch, base_version, scale_version, "
                    "writer_term, state_checksum, cid, nbytes, source_step, "
                    "updated_at, tail_epoch, tail_term, tail_version, "
                    "tail_checksum, tail_updated_at, lineage_epoch, tail_lineage) "
                    "VALUES (?,?,0,-1,-1,0,'','',0,0,0,?,?,?,?,?,0,?)",
                    (run_id, wire_key, offered[0], offered[1], offered[3],
                     str(fields["state_checksum"]), float(now), offered[2]),
                )
            self._db.commit()
            self._record("keyframe_tails_advanced")
        return True

    def _backfill_keyframe_head_lineage(self) -> None:
        """Schema migration companion (Review round-15 P1): rows that predate
        the lineage columns get their head lineage from the RETAINED frame
        (its manifest is authoritative); the tail lineage is the head's
        when the tail IS the head, else unknown (0) -- a later note from a
        stamped patch raises it."""
        # Under an IMMEDIATE transaction (Review round-19: a concurrent opener
        # that finished its backfill and accepted a newer head must not have
        # its authority overwritten); every update is conditional on the row
        # still being the unresolved row this pass read.
        self._db.execute('BEGIN IMMEDIATE')
        try:
            self._backfill_keyframe_head_lineage_locked()
            self._db.execute('COMMIT')
        except BaseException:
            self._db.execute('ROLLBACK')
            raise

    def _backfill_keyframe_head_lineage_locked(self) -> None:
        rows = self._db.execute(
            "SELECT run_id, wire_key, cid, base_version, tail_version, membership_epoch, writer_term, "
            "state_checksum, tail_epoch, tail_term, tail_checksum FROM keyframe_heads WHERE lineage_epoch < 0"
        ).fetchall()
        fixed = 0
        unresolved = 0
        for (run_id, wire_key, cid, base_version, tail_version, membership_epoch, writer_term,
             state_checksum, tail_epoch, tail_term, tail_checksum) in rows:
            fields = None
            if cid:
                try:
                    if self.blobs.has(str(cid)):
                        fields = keyframe_head_fields_from_frame(
                            self.blobs.get(str(cid)), verify_nested_decode=False
                        )
                except Exception:  # noqa: BLE001 - unreadable frame: stays unresolved
                    fields = None
            if not fields:
                if cid:
                    unresolved += 1
                    continue
                # a tail-only row (no frame yet): nothing to recover, the
                # next stamped note sets its authority
                self._db.execute(
                    "UPDATE keyframe_heads SET lineage_epoch=0, tail_lineage=-1 WHERE run_id=? AND wire_key=? AND cid='' AND lineage_epoch < 0",
                    (run_id, wire_key),
                )
                fixed += 1
                continue
            # a retained relay-generated frame (evl-*, lineage 0) carries no
            # lineage: the row stays UNKNOWN (-1), never an authoritative 0
            lineage = int(fields.get("lineage_epoch", 0)) if fields.get("lineage_known", True) else -1
            # the tail is the head only when epoch, term, version AND checksum
            # identify the same state (Review round-17: version alone copied a
            # term-3 lineage onto a term-4 tail)
            tail_is_head = (
                int(tail_version) == int(base_version)
                and int(tail_epoch) == int(membership_epoch)
                and int(tail_term) == int(writer_term)
                and str(tail_checksum) == str(state_checksum)
            )
            tail_lineage = lineage if tail_is_head else -1
            if lineage < 0:
                # resolved AS unknown: nothing more to learn from this frame,
                # a stamped successor sets the authority
                self._db.execute(
                    "UPDATE keyframe_heads SET tail_lineage=? WHERE run_id=? AND wire_key=? AND cid=? AND lineage_epoch < 0",
                    (tail_lineage, run_id, wire_key, str(cid)),
                )
                self._record("keyframe_head_lineage_unknown_frames", 1.0)
                fixed += 1
                continue
            self._db.execute(
                "UPDATE keyframe_heads SET lineage_epoch=?, tail_lineage=? WHERE run_id=? AND wire_key=? AND cid=? AND lineage_epoch < 0",
                (lineage, tail_lineage, run_id, wire_key, str(cid)),
            )
            fixed += 1
        self._db.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('keyframe_heads_lineage_backfill', ?)",
            ("done" if unresolved == 0 else "pending",),
        )
        if fixed:
            self._record("keyframe_head_lineage_backfilled", float(fixed))
        if unresolved:
            self._record("keyframe_head_lineage_unresolved", float(unresolved))

    @staticmethod
    def _offered_head_order(fields: dict, standing: dict | None, *, tail: bool) -> tuple:
        """The offered (epoch, term, lineage, version) for admission. A
        relay-generated frame with lineage 0 (``lineage_known`` False) has
        UNKNOWN lineage: under the standing row's epoch+term it inherits the
        standing lineage (head or tail), never lowering it (Review round-15)."""
        offered = BackboneStore._head_order(fields)
        if standing is None:
            if fields.get("lineage_known", True):
                return offered
            # first arrival with UNKNOWN lineage: unresolved, never a 0 authority
            return (offered[0], offered[1], -1, offered[3])
        head = BackboneStore._head_order(standing)
        tail_have = BackboneStore._head_order(standing, tail=True)
        have = tail_have if tail else head
        same_authority = (offered[0], offered[1]) == (have[0], have[1])
        known = bool(fields.get("lineage_known", True))
        if known:
            if int(have[2]) < 0 and same_authority:
                # the standing authority is UNRESOLVED (migration could not
                # read the frame): judge a stamped offer by version; it
                # lands with its own lineage and resolves the row
                return (offered[0], offered[1], -1, offered[3])
            return offered
        # UNKNOWN lineage (relay-generated, legacy peer): inherit the HIGHEST
        # lineage learned under the offered epoch+term across head and tail
        # (Review round-16/17); with nothing learned it stays UNRESOLVED
        # against an unresolved standing row (never a raw 0 authority).
        learned = max(
            [t[2] for t in (head, tail_have) if (t[0], t[1]) == (offered[0], offered[1]) and t[2] >= 0],
            default=None,
        )
        if learned is not None:
            return (offered[0], offered[1], learned, offered[3])
        # nothing learned under this epoch+term: UNRESOLVED (Review round-19)
        return (offered[0], offered[1], -1, offered[3])

    def load_keyframe_heads(
        self, run_id: str, wire_keys: list[str] | None = None
    ) -> list[dict]:
        """Head+tail METADATA rows (no payloads) for coverage/freshness."""
        with self._lock:
            if wire_keys:
                rows = []
                for wire_key in wire_keys:
                    row = self._keyframe_head_select(run_id, wire_key)
                    if row is not None:
                        rows.append(row)
            else:
                rows = self._db.execute(
                    self._KEYFRAME_HEAD_SELECT
                    + "WHERE run_id=? ORDER BY wire_key",
                    (run_id,),
                ).fetchall()
        return [self._keyframe_head_row(row) for row in rows]

    def get_keyframe_head(
        self, run_id: str, wire_key: str
    ) -> tuple[dict, bytes] | None:
        """One head row plus its verified artifact frame bytes.

        Retries once on a blob miss (review #8): a concurrent
        supersession can unlink the selected cid between the row read
        and the blob read; re-selecting picks up the NEWER head instead
        of reporting a false missing.
        """
        for attempt in range(2):
            with self._lock:
                row = self._keyframe_head_select(run_id, str(wire_key))
            if row is None:
                return None
            head = self._keyframe_head_row(row)
            if not head["cid"]:
                return None  # tail-only row: chain seen, no keyframe yet
            try:
                payload = self.blobs.get(head["cid"])
            except (OSError, CorruptBlob) as exc:
                if attempt == 0:
                    continue
                # A GC-rooted blob should never be missing; report loudly
                # rather than serve a joiner nothing silently.
                self._record("keyframe_head_blob_failures")
                logger.error(
                    "keyframe head %s/%s references unusable blob %s: %s",
                    run_id, wire_key, head["cid"], exc,
                )
                return None
            return head, payload
        return None

    # ------------------------------------------- expert version log (EVL) --
    # EXPERT_VERSION_LOG.md section 3.1. Index rows only; the replica bank,
    # applier thread and consolidation live in
    # mesh/runtime/backbone/expert_log.py. Every method takes the index
    # lock and commits, mirroring put_keyframe_head/note_state_tail.
    _EVL_LOG_COLUMNS = (
        "lsn", "run_id", "wire_key", "kind", "base_version", "new_version",
        "base_checksum", "new_checksum", "writer_term", "membership_epoch",
        "update_id", "cid", "nbytes", "stored_at", "applied",
    )
    _EVL_LOG_SELECT = (
        "SELECT lsn, run_id, wire_key, kind, base_version, new_version, "
        "base_checksum, new_checksum, writer_term, membership_epoch, "
        "update_id, cid, nbytes, stored_at, applied FROM expert_log "
    )
    _EVL_SNAPSHOT_COLUMNS = (
        "run_id", "wire_key", "version", "checksum", "cid", "nbytes",
        "created_at",
    )
    _EVL_CACHE_COLUMNS = (
        "run_id", "wire_key", "from_version", "from_checksum", "to_version",
        "cid", "nbytes", "created_at",
    )

    def _evl_log_row(self, row) -> dict:
        out = dict(zip(self._EVL_LOG_COLUMNS, row))
        for field in (
            "lsn", "base_version", "new_version", "writer_term",
            "membership_epoch", "nbytes", "applied",
        ):
            out[field] = int(out[field])
        for field in (
            "run_id", "wire_key", "kind", "base_checksum", "new_checksum",
            "update_id", "cid",
        ):
            out[field] = str(out[field])
        out["stored_at"] = float(out["stored_at"])
        return out

    @fenced_authority_write
    def evl_append(
        self, run_id: str, fields: dict, cid: str, nbytes: int, now: float,
        payload: bytes | None = None,
    ) -> int:
        """Append one log row; returns its lsn. ``fields`` carries wire_key,
        kind, base_version, new_version, base_checksum, new_checksum,
        writer_term, membership_epoch, update_id (parsed by the caller from
        the frame's manifest). The blob must already be stored under
        ``cid``; when ``payload`` is given, restore-before-commit keeps the
        row from becoming a dangling GC root if a concurrent collect raced
        the lockless put (same law as put_keyframe_head)."""
        with self._evl_lock:
            if payload is not None and not self.blobs.has(cid):
                self._record("evl_blob_restored_after_race")
                self.blobs.put(bytes(payload))
            cursor = self._evl_db.execute(
                "INSERT INTO expert_log (run_id, wire_key, kind, "
                "base_version, new_version, base_checksum, new_checksum, "
                "writer_term, membership_epoch, update_id, cid, nbytes, "
                "stored_at, applied) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (run_id, str(fields["wire_key"]), str(fields["kind"]),
                 int(fields["base_version"]), int(fields["new_version"]),
                 str(fields["base_checksum"]), str(fields["new_checksum"]),
                 int(fields["writer_term"]), int(fields["membership_epoch"]),
                 str(fields["update_id"]), str(cid), int(nbytes),
                 float(now)),
            )
            self._evl_db.commit()
            self._record("evl_rows_appended")
            self._record("evl_rows_appended_bytes", float(nbytes))
            return int(cursor.lastrowid)

    @fenced_authority_write
    def evl_append_batch(self, run_id: str, items: list) -> list:
        """GROUP COMMIT (51f5 census burst): ``items`` are dicts with
        ``fields`` (as evl_append), ``cid``, ``nbytes``, ``stored_at``,
        ``payload``. ONE lock hold, ONE transaction, ONE fsync for the whole
        batch. Dedupe is evaluated inside the transaction against the
        table AND the batch itself (a retry inside one batch dedupes; the
        same identity with different bytes is an equivocation). Returns,
        per item in order: ("appended", lsn) | ("duplicate", row) |
        ("equivocation", row)."""
        out: list = []
        if not items:
            return out
        with self._evl_lock:
            seen_cid: dict = {}
            seen_identity: dict = {}
            if self._evl_db.in_transaction:
                # Cannot happen on the private connection (every EVL method
                # commits under the evl lock); if it ever does, drop the
                # orphan instead of failing the whole batch (the 51f5 relay_a
                # failure mode) and count it so the watchers see it.
                self._evl_db.rollback()
                self._record("evl_orphan_transaction_reset")
            try:
                self._evl_db.execute("BEGIN")
                for item in items:
                    fields = item["fields"]
                    cid = str(item["cid"])
                    wire_key = str(fields["wire_key"])
                    identity = (wire_key, int(fields["new_version"]), str(fields["update_id"]))
                    standing = seen_cid.get(cid)
                    if standing is None:
                        row = self._evl_db.execute(
                            self._EVL_LOG_SELECT + "WHERE run_id=? AND cid=? "
                            "ORDER BY lsn LIMIT 1", (run_id, cid),
                        ).fetchone()
                        standing = self._evl_log_row(row) if row is not None else None
                    if standing is not None:
                        out.append(("duplicate", standing))
                        continue
                    other = seen_identity.get(identity)
                    if other is None:
                        row = self._evl_db.execute(
                            self._EVL_LOG_SELECT + "WHERE run_id=? AND wire_key=? "
                            "AND new_version=? AND update_id=? ORDER BY lsn LIMIT 1",
                            (run_id, wire_key, identity[1], identity[2]),
                        ).fetchone()
                        other = self._evl_log_row(row) if row is not None else None
                    if other is not None:
                        out.append(("equivocation", other))
                        continue
                    payload = item.get("payload")
                    if payload is not None and not self.blobs.has(cid):
                        self._record("evl_blob_restored_after_race")
                        self.blobs.put(bytes(payload))
                    cursor = self._evl_db.execute(
                        "INSERT INTO expert_log (run_id, wire_key, kind, "
                        "base_version, new_version, base_checksum, new_checksum, "
                        "writer_term, membership_epoch, update_id, cid, nbytes, "
                        "stored_at, applied) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                        (run_id, wire_key, str(fields["kind"]),
                         int(fields["base_version"]), int(fields["new_version"]),
                         str(fields["base_checksum"]), str(fields["new_checksum"]),
                         int(fields["writer_term"]), int(fields["membership_epoch"]),
                         str(fields["update_id"]), cid, int(item["nbytes"]),
                         float(item["stored_at"])),
                    )
                    lsn = int(cursor.lastrowid)
                    row_dict = {
                        "lsn": lsn, "run_id": run_id, "wire_key": wire_key,
                        "kind": str(fields["kind"]),
                        "base_version": int(fields["base_version"]),
                        "new_version": int(fields["new_version"]),
                        "base_checksum": str(fields["base_checksum"]),
                        "new_checksum": str(fields["new_checksum"]),
                        "writer_term": int(fields["writer_term"]),
                        "membership_epoch": int(fields["membership_epoch"]),
                        "update_id": str(fields["update_id"]), "cid": cid,
                        "nbytes": int(item["nbytes"]),
                        "stored_at": float(item["stored_at"]), "applied": 0,
                    }
                    seen_cid[cid] = row_dict
                    seen_identity[identity] = row_dict
                    out.append(("appended", lsn))
                self._evl_db.commit()
            except Exception:
                self._evl_db.rollback()
                raise
            appended = sum(1 for r in out if r[0] == "appended")
            if appended:
                self._record("evl_rows_appended", float(appended))
                self._record("evl_batches_committed")
        return out

    def evl_rows_after(
        self, run_id: str, after_lsn: int, limit: int = 512, *,
        partition: tuple[int, int] | None = None,
    ) -> list[dict]:
        """Log rows with lsn > ``after_lsn`` in lsn order (the applier's
        durable cursor read). ``partition`` = (worker, workers): only the
        rows of that applier worker's keys (b134 relay_d: every worker read
        and discarded the other workers' 3/4 of the log)."""
        if partition is None:
            where, params = "", ()
        else:
            where = "AND evl_part(wire_key, ?)=? "
            params = (int(partition[1]), int(partition[0]))
        with self._evl_lock:
            rows = self._evl_db.execute(
                self._EVL_LOG_SELECT + "WHERE run_id=? AND lsn>? " + where
                + "ORDER BY lsn LIMIT ?",
                (run_id, int(after_lsn), *params, int(limit)),
            ).fetchall()
        return [self._evl_log_row(row) for row in rows]

    def evl_get_cursor(self, run_id: str, worker: int) -> int | None:
        with self._evl_lock:
            row = self._evl_db.execute(
                "SELECT lsn FROM evl_cursor WHERE run_id=? AND worker=?",
                (run_id, int(worker)),
            ).fetchone()
        return int(row[0]) if row is not None else None

    def evl_set_cursor(self, run_id: str, worker: int, lsn: int) -> None:
        with self._evl_lock:
            self._evl_db.execute(
                "INSERT INTO evl_cursor (run_id, worker, lsn) VALUES (?,?,?) "
                "ON CONFLICT(run_id, worker) DO UPDATE SET lsn=excluded.lsn",
                (run_id, int(worker), int(lsn)),
            )
            self._evl_db.commit()

    def evl_find_duplicate(
        self, run_id: str, wire_key: str, new_version: int, update_id: str,
        cid: str,
    ) -> dict | None:
        """The standing row this publication duplicates, or None: same cid
        already logged for the run, or same (wire_key, new_version,
        update_id) with different bytes (a re-encoded retry)."""
        with self._evl_lock:
            row = self._evl_db.execute(
                self._EVL_LOG_SELECT + "WHERE run_id=? AND cid=? "
                "ORDER BY lsn LIMIT 1",
                (run_id, str(cid)),
            ).fetchone()
            if row is None:
                row = self._evl_db.execute(
                    self._EVL_LOG_SELECT + "WHERE run_id=? AND wire_key=? "
                    "AND new_version=? AND update_id=? ORDER BY lsn LIMIT 1",
                    (run_id, str(wire_key), int(new_version), str(update_id)),
                ).fetchone()
        return self._evl_log_row(row) if row is not None else None

    def evl_rows(
        self, run_id: str, wire_key: str | None = None,
        min_version: int | None = None, unapplied_only: bool = False,
    ) -> list[dict]:
        """Log rows ordered by (wire_key, new_version, lsn)."""
        clauses = ["run_id=?"]
        params: list = [run_id]
        if wire_key is not None:
            clauses.append("wire_key=?")
            params.append(str(wire_key))
        if min_version is not None:
            clauses.append("new_version>=?")
            params.append(int(min_version))
        if unapplied_only:
            clauses.append("applied=0")
        with self._evl_lock:
            rows = self._evl_db.execute(
                self._EVL_LOG_SELECT + "WHERE " + " AND ".join(clauses)
                + " ORDER BY wire_key, new_version, lsn",
                tuple(params),
            ).fetchall()
        return [self._evl_log_row(row) for row in rows]

    def evl_row(self, lsn: int) -> dict | None:
        with self._evl_lock:
            row = self._evl_db.execute(
                self._EVL_LOG_SELECT + "WHERE lsn=?", (int(lsn),)
            ).fetchone()
        return self._evl_log_row(row) if row is not None else None

    def evl_keys(self, run_id: str) -> list[str]:
        """Every wire_key with a log row OR a snapshot for the run."""
        with self._evl_lock:
            rows = self._evl_db.execute(
                "SELECT DISTINCT wire_key FROM expert_log WHERE run_id=? "
                "UNION SELECT DISTINCT wire_key FROM expert_snapshots "
                "WHERE run_id=? ORDER BY wire_key",
                (run_id, run_id),
            ).fetchall()
        return [str(r[0]) for r in rows]

    def evl_mark_applied(self, lsn: int) -> None:
        with self._evl_lock:
            self._evl_db.execute(
                "UPDATE expert_log SET applied=1 WHERE lsn=?", (int(lsn),)
            )
            self._evl_db.commit()

    @fenced_authority_write
    def evl_apply_bookkeeping(self, run_id: str, ops: list) -> set[str]:
        """ONE evl-lock hold and ONE transaction for an applier batch's
        bookkeeping, executed in order (b134 relay_d: ~6 lock round-trips
        per applied row kept the applier at 0.65x of arrivals). Ops:

        ("applied", lsn)                                  evl_mark_applied
        ("snapshot", key, version, checksum, cid, nbytes, now, payload)
                                                          evl_put_snapshot
        ("retain", key, retain_snapshots, tail_version)   keep the newest
            ``retain_snapshots`` snapshots, prune below the oldest kept
        ("cursor", worker, lsn)                           evl_set_cursor

        All or nothing: a crash or error leaves none of the batch durable,
        so no row is ever marked applied (and no cursor passes it) unless
        the whole batch it belongs to committed. Returns the cids no EVL
        row references any more (the caller collects them)."""
        if not ops:
            return set()
        with self._evl_lock:
            if self._evl_db.in_transaction:
                self._evl_db.rollback()
                self._record("evl_orphan_transaction_reset")
            released: set[str] = set()
            try:
                self._evl_db.execute("BEGIN")
                for op in ops:
                    released |= self._evl_bookkeeping_op_locked(run_id, op)
                self._evl_db.commit()
            except BaseException:
                self._evl_db.rollback()
                raise
            self._record("evl_bookkeeping_batches")
            self._record("evl_bookkeeping_ops", float(len(ops)))
            return self._evl_unreferenced(released) if released else set()

    def _evl_bookkeeping_op_locked(self, run_id: str, op: tuple) -> set[str]:
        kind = op[0]
        if kind == "applied":
            self._evl_db.execute(
                "UPDATE expert_log SET applied=1 WHERE lsn=?", (int(op[1]),)
            )
            return set()
        if kind == "snapshot":
            _kind, key, version, checksum, cid, nbytes, now, payload = op
            released = self._evl_put_snapshot_locked(
                run_id, key, version, checksum, cid, nbytes, now, payload,
            )
            self._record("evl_snapshot_rows")
            return released
        if kind == "retain":
            _kind, key, retain_snapshots, tail_version = op
            keep = [
                int(r[0]) for r in self._evl_db.execute(
                    "SELECT version FROM expert_snapshots WHERE run_id=? AND "
                    "wire_key=? ORDER BY version DESC LIMIT ?",
                    (run_id, str(key), int(retain_snapshots)),
                ).fetchall()
            ]
            if not keep:
                return set()
            return self._evl_prune_locked(
                run_id, key, keep, keep[-1], int(tail_version),
            )
        if kind == "cursor":
            self._evl_db.execute(
                "INSERT INTO evl_cursor (run_id, worker, lsn) VALUES (?,?,?) "
                "ON CONFLICT(run_id, worker) DO UPDATE SET lsn=excluded.lsn",
                (run_id, int(op[1]), int(op[2])),
            )
            return set()
        raise ValueError(f"unknown EVL bookkeeping op {kind!r}")

    def evl_drop_rows(self, run_id: str, lsns) -> set[str]:
        """Delete log rows that can never apply (stale patches/keyframes
        superseded by an install). Returns the cids no longer referenced by
        ANY EVL row so the caller can collect them (evl_collect)."""
        wanted = [int(x) for x in lsns]
        if not wanted:
            return set()
        with self._evl_lock:
            cids: set[str] = set()
            for lsn in wanted:
                row = self._evl_db.execute(
                    "SELECT cid FROM expert_log WHERE run_id=? AND lsn=?",
                    (run_id, lsn),
                ).fetchone()
                if row is not None:
                    cids.add(str(row[0]))
                self._evl_db.execute(
                    "DELETE FROM expert_log WHERE run_id=? AND lsn=?",
                    (run_id, lsn),
                )
            self._evl_db.commit()
            return self._evl_unreferenced(cids)

    def evl_last_lsn(self, run_id: str) -> int:
        with self._evl_lock:
            row = self._evl_db.execute(
                "SELECT MAX(lsn) FROM expert_log WHERE run_id=?", (run_id,)
            ).fetchone()
        return int(row[0]) if row is not None and row[0] is not None else 0

    @fenced_authority_write
    def evl_put_snapshot(
        self, run_id: str, wire_key: str, version: int, checksum: str,
        cid: str, nbytes: int, now: float, payload: bytes | None = None,
    ) -> None:
        """Register (or replace: owner repair at the same version) one
        key's absolute at ``version``. A replaced cid that no row
        references any more is collected here. ``payload`` restores a
        blob a concurrent collect unlinked between the lockless put and
        this commit (restore-before-commit, as put_keyframe_head)."""
        with self._evl_lock:
            replaced = self._evl_put_snapshot_locked(
                run_id, wire_key, version, checksum, cid, nbytes, now, payload,
            )
            self._evl_db.commit()
            self._record("evl_snapshot_rows")
            if replaced:
                self._collect_blobs(self._evl_unreferenced(replaced))

    def _evl_put_snapshot_locked(
        self, run_id, wire_key, version, checksum, cid, nbytes, now, payload,
    ) -> set[str]:
        """evl_put_snapshot's writes, uncommitted (evl lock held). Returns
        the replaced cid, if any, for the caller's reference check."""
        if payload is not None and not self.blobs.has(cid):
            self._record("evl_blob_restored_after_race")
            self.blobs.put(bytes(payload))
        prior = self._evl_db.execute(
            "SELECT cid FROM expert_snapshots WHERE run_id=? AND "
            "wire_key=? AND version=?",
            (run_id, str(wire_key), int(version)),
        ).fetchone()
        self._evl_db.execute(
            "INSERT OR REPLACE INTO expert_snapshots (run_id, wire_key, "
            "version, checksum, cid, nbytes, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (run_id, str(wire_key), int(version), str(checksum),
             str(cid), int(nbytes), float(now)),
        )
        if prior is not None and str(prior[0]) != str(cid):
            return {str(prior[0])}
        return set()

    def evl_snapshots(self, run_id: str, wire_key: str) -> list[dict]:
        """One key's snapshot rows, newest version first."""
        with self._evl_lock:
            rows = self._evl_db.execute(
                "SELECT run_id, wire_key, version, checksum, cid, nbytes, "
                "created_at FROM expert_snapshots WHERE run_id=? AND "
                "wire_key=? ORDER BY version DESC",
                (run_id, str(wire_key)),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(zip(self._EVL_SNAPSHOT_COLUMNS, row))
            item["version"] = int(item["version"])
            item["nbytes"] = int(item["nbytes"])
            item["created_at"] = float(item["created_at"])
            for field in ("run_id", "wire_key", "checksum", "cid"):
                item[field] = str(item[field])
            out.append(item)
        return out

    def evl_prune(
        self, run_id: str, wire_key: str, *, keep_snapshot_versions: list,
        drop_log_below: int, drop_cache_below: int,
    ) -> set[str]:
        """Retention for one key: delete snapshot rows whose version is not
        in ``keep_snapshot_versions``, log rows with
        new_version < ``drop_log_below`` (callers pass the oldest retained
        snapshot version: rows below it are covered by that snapshot; the
        row AT it stays so retried publications inside the window still
        dedupe), and cache rows with to_version < ``drop_cache_below``
        (callers pass the bank's tail version: a consolidation to an
        older tail can never be served again). Returns the cids no EVL
        row references any more; the caller collects them."""
        with self._evl_lock:
            cids = self._evl_prune_locked(
                run_id, wire_key, keep_snapshot_versions, drop_log_below,
                drop_cache_below,
            )
            self._evl_db.commit()
            return self._evl_unreferenced(cids)

    def _evl_prune_locked(
        self, run_id, wire_key, keep_snapshot_versions, drop_log_below,
        drop_cache_below,
    ) -> set[str]:
        """evl_prune's deletes, uncommitted (evl lock held). Returns every
        cid a deleted row referenced."""
        keep = [int(v) for v in keep_snapshot_versions]
        cids: set[str] = set()
        if keep:
            marks = ",".join("?" for _ in keep)
            rows = self._evl_db.execute(
                "SELECT cid FROM expert_snapshots WHERE run_id=? AND "
                f"wire_key=? AND version NOT IN ({marks})",
                (run_id, str(wire_key), *keep),
            ).fetchall()
            cids |= {str(r[0]) for r in rows}
            self._evl_db.execute(
                "DELETE FROM expert_snapshots WHERE run_id=? AND "
                f"wire_key=? AND version NOT IN ({marks})",
                (run_id, str(wire_key), *keep),
            )
        rows = self._evl_db.execute(
            "SELECT cid FROM expert_log WHERE run_id=? AND wire_key=? "
            "AND new_version<?",
            (run_id, str(wire_key), int(drop_log_below)),
        ).fetchall()
        cids |= {str(r[0]) for r in rows}
        self._evl_db.execute(
            "DELETE FROM expert_log WHERE run_id=? AND wire_key=? "
            "AND new_version<?",
            (run_id, str(wire_key), int(drop_log_below)),
        )
        rows = self._evl_db.execute(
            "SELECT cid FROM evl_cache WHERE run_id=? AND wire_key=? "
            "AND to_version<?",
            (run_id, str(wire_key), int(drop_cache_below)),
        ).fetchall()
        cids |= {str(r[0]) for r in rows}
        self._evl_db.execute(
            "DELETE FROM evl_cache WHERE run_id=? AND wire_key=? "
            "AND to_version<?",
            (run_id, str(wire_key), int(drop_cache_below)),
        )
        return cids

    def _evl_references(self, cid: str) -> bool:
        """True when any EVL table still references ``cid`` (a logged
        frame must outlive the mailbox copies that carried it). Takes the
        evl lock (re-entrant; callers under the index lock nest it in the
        index -> evl order)."""
        with self._evl_lock:
            for table in ("expert_log", "expert_snapshots", "evl_cache"):
                if self._evl_db.execute(
                    f"SELECT 1 FROM {table} WHERE cid=? LIMIT 1", (cid,)
                ).fetchone():
                    return True
        return False

    def _evl_unreferenced(self, cids: set) -> set[str]:
        """Subset of ``cids`` that no EVL table references (evl lock held)."""
        return {str(cid) for cid in cids if not self._evl_references(cid)}

    def _evl_purge_run_rows(self, run_id: str) -> set[str]:
        """Delete every EVL row of ``run_id`` (log, snapshots, cache,
        cursors) and return the cids they referenced so the caller can
        collect them with the mailbox/round cids of the same purge.
        Callers hold the index lock; the evl lock nests inside it."""
        cids: set[str] = set()
        with self._evl_lock:
            for table in ("expert_log", "expert_snapshots", "evl_cache"):
                cids |= {
                    str(r[0])
                    for r in self._evl_db.execute(
                        f"SELECT cid FROM {table} WHERE run_id=?", (run_id,)
                    ).fetchall()
                }
                self._evl_db.execute(
                    f"DELETE FROM {table} WHERE run_id=?", (run_id,)
                )
            self._evl_db.execute(
                "DELETE FROM evl_cursor WHERE run_id=?", (run_id,)
            )
            self._evl_db.execute(
                "DELETE FROM evl_quarantine WHERE run_id=?", (run_id,)
            )
            self._evl_db.commit()
        return cids

    def evl_quarantine_put(self, run_id: str, record: dict) -> None:
        """Persist a quarantined EVL log row in SQLite so it survives restarts and is visible to health watchers."""
        with self._evl_lock:
            self._evl_db.execute(
                "INSERT INTO evl_quarantine ("
                "run_id, lsn, wire_key, kind, base_version, new_version, cid, "
                "reason, error, quarantined_at, retry_count, last_retry_at"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id, lsn) DO UPDATE SET "
                "reason=excluded.reason, error=excluded.error, "
                "quarantined_at=excluded.quarantined_at, "
                "retry_count=excluded.retry_count, last_retry_at=excluded.last_retry_at",
                (
                    str(run_id),
                    int(record["lsn"]),
                    str(record["wire_key"]),
                    str(record.get("kind", "")),
                    int(record.get("base_version", -1)),
                    int(record.get("new_version", 0)),
                    str(record.get("cid", "")),
                    str(record.get("reason", "")),
                    str(record.get("error", ""))[:512],
                    float(record.get("quarantined_at", time.time())),
                    int(record.get("retry_count", 0)),
                    float(record.get("last_retry_at", 0.0)),
                ),
            )
            self._evl_db.commit()

    def evl_quarantine_list(self, run_id: str) -> list[dict]:
        """Return all persisted quarantined EVL rows for ``run_id`` ordered by lsn."""
        with self._evl_lock:
            rows = self._evl_db.execute(
                "SELECT lsn, wire_key, kind, base_version, new_version, cid, "
                "reason, error, quarantined_at, retry_count, last_retry_at "
                "FROM evl_quarantine WHERE run_id=? ORDER BY lsn",
                (str(run_id),),
            ).fetchall()
        cols = (
            "lsn", "wire_key", "kind", "base_version", "new_version", "cid",
            "reason", "error", "quarantined_at", "retry_count", "last_retry_at",
        )
        return [dict(zip(cols, row)) for row in rows]

    def evl_quarantine_delete(self, run_id: str, lsn: int) -> None:
        """Remove a healed or superseded row from the persisted EVL quarantine table."""
        with self._evl_lock:
            self._evl_db.execute(
                "DELETE FROM evl_quarantine WHERE run_id=? AND lsn=?",
                (str(run_id), int(lsn)),
            )
            self._evl_db.commit()

    def evl_quarantine_bump_retry(self, run_id: str, lsn: int, now: float) -> None:
        """Increment retry count and record retry timestamp for a quarantined EVL row."""
        with self._evl_lock:
            self._evl_db.execute(
                "UPDATE evl_quarantine SET retry_count = retry_count + 1, last_retry_at=? "
                "WHERE run_id=? AND lsn=?",
                (float(now), str(run_id), int(lsn)),
            )
            self._evl_db.commit()

    # ---- the writers' statements of expert versions (trusted owner hosting) ----
    EVL_WRITER_STMT_KEEP_VERSIONS = 64
    EVL_OWNER_MAPS_KEEP = 64

    def evl_writer_stmt_put(self, run_id: str, wire_key: str, new_version: int, checksum: str,
                            stmt: bytes, map_sha: str, map_raw: bytes) -> None:
        """Keep the slot host's statement of one version, and the validator-signed owner host
        map under which it verifies.  The newest ``EVL_WRITER_STMT_KEEP_VERSIONS`` versions of
        a key are kept (the log serves nothing older) and at most ``EVL_OWNER_MAPS_KEEP`` maps
        still named by a kept statement."""
        with self._evl_lock:
            db = self._evl_db
            db.execute(
                "INSERT OR REPLACE INTO evl_writer_stmt (run_id, wire_key, new_version, checksum, stmt, map_sha) "
                "VALUES (?,?,?,?,?,?)",
                (str(run_id), str(wire_key), int(new_version), str(checksum), bytes(stmt), str(map_sha)),
            )
            db.execute(
                "INSERT OR IGNORE INTO evl_owner_map (run_id, sha, raw) VALUES (?,?,?)",
                (str(run_id), str(map_sha), bytes(map_raw)),
            )
            db.execute(
                "DELETE FROM evl_writer_stmt WHERE run_id=? AND wire_key=? AND new_version <= ?",
                (str(run_id), str(wire_key), int(new_version) - int(self.EVL_WRITER_STMT_KEEP_VERSIONS)),
            )
            n_maps = db.execute("SELECT COUNT(*) FROM evl_owner_map WHERE run_id=?", (str(run_id),)).fetchone()[0]
            if int(n_maps) > int(self.EVL_OWNER_MAPS_KEEP):
                db.execute(
                    "DELETE FROM evl_owner_map WHERE run_id=? AND sha NOT IN "
                    "(SELECT DISTINCT map_sha FROM evl_writer_stmt WHERE run_id=?)",
                    (str(run_id), str(run_id)),
                )
            db.commit()

    def evl_writer_stmt_get(self, run_id: str, wire_key: str, new_version: int, checksum: str):
        """``(statement bytes, map sha)`` of one version, or None."""
        with self._evl_lock:
            row = self._evl_db.execute(
                "SELECT stmt, map_sha FROM evl_writer_stmt WHERE run_id=? AND wire_key=? AND new_version=? "
                "AND checksum=?",
                (str(run_id), str(wire_key), int(new_version), str(checksum)),
            ).fetchone()
        return None if row is None else (bytes(row[0]), str(row[1]))

    def evl_owner_map_get(self, run_id: str, sha: str) -> bytes | None:
        with self._evl_lock:
            row = self._evl_db.execute(
                "SELECT raw FROM evl_owner_map WHERE run_id=? AND sha=?", (str(run_id), str(sha)),
            ).fetchone()
        return None if row is None else bytes(row[0])

    def evl_cache_get(
        self, run_id: str, wire_key: str, from_version: int,
        from_checksum: str, to_version: int,
    ) -> dict | None:
        with self._evl_lock:
            row = self._evl_db.execute(
                "SELECT run_id, wire_key, from_version, from_checksum, "
                "to_version, cid, nbytes, created_at FROM evl_cache WHERE "
                "run_id=? AND wire_key=? AND from_version=? AND "
                "from_checksum=? AND to_version=?",
                (run_id, str(wire_key), int(from_version), str(from_checksum),
                 int(to_version)),
            ).fetchone()
        if row is None:
            return None
        item = dict(zip(self._EVL_CACHE_COLUMNS, row))
        for field in ("from_version", "to_version", "nbytes"):
            item[field] = int(item[field])
        item["created_at"] = float(item["created_at"])
        for field in ("run_id", "wire_key", "from_checksum", "cid"):
            item[field] = str(item[field])
        return item

    def evl_cache_put(
        self, run_id: str, wire_key: str, from_version: int,
        from_checksum: str, to_version: int, cid: str, nbytes: int,
        now: float, payload: bytes | None = None,
    ) -> None:
        with self._evl_lock:
            if payload is not None and not self.blobs.has(cid):
                self._record("evl_blob_restored_after_race")
                self.blobs.put(bytes(payload))
            prior = self._evl_db.execute(
                "SELECT cid FROM evl_cache WHERE run_id=? AND wire_key=? "
                "AND from_version=? AND from_checksum=? AND to_version=?",
                (run_id, str(wire_key), int(from_version), str(from_checksum),
                 int(to_version)),
            ).fetchone()
            self._evl_db.execute(
                "INSERT OR REPLACE INTO evl_cache (run_id, wire_key, "
                "from_version, from_checksum, to_version, cid, nbytes, "
                "created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, str(wire_key), int(from_version), str(from_checksum),
                 int(to_version), str(cid), int(nbytes), float(now)),
            )
            self._evl_db.commit()
            self._record("evl_cache_rows")
            dead: set[str] = set()
            if prior is not None and str(prior[0]) != str(cid):
                dead = self._evl_unreferenced({str(prior[0])})
        # Collect OUTSIDE the evl lock, under the index lock (index -> evl
        # is the only lock order; the collector re-enters evl for its
        # reference check).
        if dead:
            with self._lock:
                self._collect_blobs(dead)

    def evl_collect(self, cids) -> None:
        """Collect blobs no index row references any more (EVL retention)."""
        wanted = {str(c) for c in cids if c}
        self._record("evl_collect_deferred", len(wanted))
        self._defer_collect(wanted)

    def record_apply_progress(
        self, run_id: str, grp: str, box_id: int, boundary: int
    ) -> None:
        """Idempotent MAX-upsert of a consumer's applied boundary (B2)."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO csrda_apply_progress "
                "(run_id, grp, box_id, boundary) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id, grp, box_id) DO UPDATE SET "
                "boundary=MAX(boundary, excluded.boundary)",
                (run_id, grp, int(box_id), int(boundary)),
            )
            self._db.commit()

    def put_round(
        self, *, run_id: str, round_key: str, dtype: str, payload: bytes,
        weight: float, contributors: int, committed_at: float,
        csrda_boxes: tuple | None = None,
        arrived_at: float | None = None,
        included_digests: bytes | None = None,
        cid_out: list | None = None,
        meta_out: dict | None = None,
    ) -> bytes | None:
        """Persist a COMMITTED result; the rounds-table row is the authority.

        ``meta_out``: optional caller-owned dict; on a successful return it
        is filled with the DURABLE row's ``dtype`` / ``weight`` /
        ``contributors`` (Track B, Review r1): the commit site reloads the
        winner's metadata only when its bytes differ, so an equal-bytes
        re-commit would otherwise journal the recomputation's metadata
        instead of the promise's. Read from the same locked SELECT the
        cid comes from; None (the default) costs nothing.

        The INSERT is the linearization point for both races this key can
        lose:
          - another commit already landed (crash-recovery re-commit): the
            STORED bytes win and are returned -- the caller must publish
            those, never its own recomputation;
          - a fence tombstone already landed: returns None -- the commit
            LOST and must not become visible anywhere.
        Returns the authoritative payload to publish, or None if fenced.

        ``cid_out``: optional caller-owned list; on a successful (non-
        fenced) return the AUTHORITATIVE row cid is appended. Exists for
        the A0 journal tap (review A0 #4b): the commit site captures the
        content id already computed here instead of re-hashing multi-MB
        payloads on the commit thread. None (the default) costs nothing.
        """
        if dtype == self._TOMBSTONE_DTYPE:
            raise ValueError("put_round cannot write tombstones; use put_tombstone")
        # Staged-bytes truth (Review r2 #2): the payload is materialized on
        # disk BEFORE the index lock (deliberately -- multi-hundred-MB
        # writes must not serialize behind the global lock, the 2026-08-04
        # freeze class), so concurrent writers hold UNINDEXED bytes the
        # budget cannot see. The bound is the OBSERVED gauge plus one
        # 60 s-floor window of ingress -- not a MAX_ACTIVE invariant:
        # commit-path stagers are capped by open rounds (~1.2 GB at hq4),
        # but shell-less result pulls also stage through put_round, so the
        # theoretical ceiling is the gRPC worker pool (~9.5 GB at 512
        # workers x hq4). The gauge (`csrda_staged_bytes`) is the truth;
        # alarm on it, never assume the cap.
        is_csrda = round_key.startswith("csrda")
        if is_csrda:
            with self._staged_lock:
                self._csrda_staged_bytes += len(payload)
                self.metrics["csrda_staged_bytes"] = float(
                    self._csrda_staged_bytes
                )
        try:
            cid = self.blobs.put(payload)
            # Read-back stays under the SAME lock as the insert: cleanup
            # deletes rows and collects blobs under this lock, so a row
            # selected here cannot lose its blob mid-operation.
            with self._lock, self._db:
                self._db.execute(
                    "INSERT OR IGNORE INTO rounds (run_id, round_key, dtype, "
                    "cid, nbytes, weight, contributors, committed_at, "
                    "arrived_at, included_digests) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (run_id, round_key, dtype, cid, len(payload),
                     float(weight), int(contributors), float(committed_at),
                     float(arrived_at) if arrived_at is not None else None,
                     included_digests),
                )
                self._db.commit()
                row = self._db.execute(
                    "SELECT dtype, cid, weight, contributors FROM rounds "
                    "WHERE run_id=? AND round_key=?",
                    (run_id, round_key),
                ).fetchone()
                if row is None:
                    # The row we just wrote (or the one that beat us) is
                    # gone: the promise cannot be established. FAIL CLOSED
                    # -- a commit published without a durable authority
                    # lets concurrent re-committers expose different bytes.
                    self._record("round_persist_anomalies")
                    raise RuntimeError(
                        f"round {round_key}: rounds row vanished during "
                        "commit persistence; refusing to publish"
                    )
                if str(row[1]) != cid:
                    # OUR write LOST the linearization (a fence tombstone,
                    # expired/poison marker, or a different committed
                    # result owns the key). The blob we staged is
                    # referenced by NO index row -- collect it NOW or it
                    # leaks on disk forever, invisible below the
                    # index-driven budget (Review r2 #1). _collect_blobs
                    # keeps it if any other row shares the content.
                    self._record("round_put_lost_blobs_collected")
                    self._collect_blobs({cid})
                elif not self.blobs.has(cid):
                    # We WON but the lockless put above dedup-hit a file
                    # that a concurrent cleanup (under this lock, before we
                    # acquired it) collected as its last indexed reference.
                    # We still hold the payload; restore the file inside
                    # the lock, where collection cannot run again until we
                    # release.
                    self._record("round_blob_restored_after_race")
                    self.blobs.put(payload)
                if is_csrda and csrda_boxes and str(row[1]) == cid:
                    # Progress bookkeeping (min-anchor retention,
                    # integration r2 #4): record each contributor box's max
                    # committed boundary for this (run, group). Only when
                    # OUR bytes won the linearization -- a different-bytes
                    # winner's contributor set is the authoritative one and
                    # arrives via its own put.
                    identity = _csrda_round_identity(run_id, round_key)
                    if identity is not None:
                        (_run, prefix, frag), boundary = identity
                        grp = f"{prefix}|f{frag}"
                        for box in csrda_boxes:
                            self._db.execute(
                                "INSERT INTO csrda_progress "
                                "(run_id, grp, box_id, boundary) "
                                "VALUES (?,?,?,?) "
                                "ON CONFLICT(run_id, grp, box_id) DO "
                                "UPDATE SET boundary=MAX(boundary, "
                                "excluded.boundary)",
                                (run_id, grp, int(box), int(boundary)),
                            )
                        self._db.commit()
                if is_csrda and self.csrda_round_budget_bytes > 0:
                    # INGEST-RATE budget enforcement (atlas-h): the
                    # sweeper's cleanup_interval (300 s) alone would admit
                    # ~6 GB of overshoot at the incident's f32 rate between
                    # sweeps. The just-inserted row is inside the 60 s
                    # min-age floor, so this can never evict the round
                    # being committed.
                    evicted, freed = self._enforce_csrda_budget_locked(
                        time.time()
                    )
                    if freed:
                        self._collect_blobs(freed)
                    if evicted:
                        # RE-SELECT the authoritative row (Review r3 #1):
                        # when OUR insert LOST to an old committed row,
                        # the enforcement we just ran can have converted
                        # that very winner to an expired marker and
                        # collected its blob -- the pre-enforcement
                        # (dtype, cid) would then be a stale read: either
                        # an "unreadable blob" crash or, worse, bytes
                        # served for a key that is now durably expired.
                        row = self._db.execute(
                            "SELECT dtype, cid, weight, contributors "
                            "FROM rounds WHERE run_id=? AND round_key=?",
                            (run_id, round_key),
                        ).fetchone()
                        if row is None:
                            self._record("round_persist_anomalies")
                            raise RuntimeError(
                                f"round {round_key}: rounds row vanished "
                                "during budget enforcement; refusing to "
                                "publish"
                            )
                if self._is_terminal_dtype(str(row[0])) or str(row[0]) in (
                    self._EXPIRED_DTYPE, "poison"
                ):
                    # Terminal rows hold the key — EXCEPT the B2
                    # rehydration case: an EXPIRED row may be restored by
                    # bytes whose CID equals the retained original (the
                    # exact committed bytes, fetched from a peer). Same
                    # bytes, same diagnosis-free content; different bytes
                    # stay fenced.
                    if str(row[0]) == self._EXPIRED_DTYPE:
                        orig = self._db.execute(
                            "SELECT orig_cid FROM expired_round_cids "
                            "WHERE run_id=? AND round_key=?",
                            (run_id, round_key),
                        ).fetchone()
                        if orig is not None and payload:
                            incoming_cid = self.blobs.cid_of(payload)
                            if str(incoming_cid) == str(orig[0]):
                                stored_cid = self.blobs.put(payload)
                                self._db.execute(
                                    "UPDATE rounds SET dtype=?, cid=?, "
                                    "nbytes=? WHERE run_id=? AND "
                                    "round_key=?",
                                    (dtype, stored_cid, len(payload),
                                     run_id, round_key),
                                )
                                self._db.commit()
                                self._record("csrda_rounds_rehydrated")
                                if cid_out is not None:
                                    cid_out.append(str(stored_cid))
                                if meta_out is not None:
                                    # The row PRESERVES the original
                                    # commit's weight/contributors (the
                                    # expiry marker conversion touches
                                    # only dtype/cid/nbytes, and this
                                    # UPDATE only restores dtype/cid);
                                    # report those, not the incoming
                                    # recomputation's (Review Track B r2).
                                    meta_out.update(
                                        dtype=str(dtype), weight=float(row[2]),
                                        contributors=int(row[3]),
                                    )
                                return stored_cid
                    self._record("round_commits_fenced")
                    return None
                try:
                    stored = self.blobs.get(row[1])
                except (OSError, CorruptBlob) as exc:
                    # The authoritative blob is unreadable: publishing our
                    # own recomputation could differ from bytes another
                    # committer already served. FAIL CLOSED.
                    self._record("round_persist_anomalies")
                    raise RuntimeError(
                        f"round {round_key}: authoritative blob unreadable "
                        f"({exc}); refusing to publish a recomputation"
                    ) from exc
                if cid_out is not None:
                    cid_out.append(str(row[1]))
                if meta_out is not None:
                    # The durable winner's metadata, from the same locked
                    # read as its cid -- never the recomputation's.
                    meta_out.update(
                        dtype=str(row[0]), weight=float(row[2]),
                        contributors=int(row[3]),
                    )
        finally:
            if is_csrda:
                with self._staged_lock:
                    self._csrda_staged_bytes -= len(payload)
                    self.metrics["csrda_staged_bytes"] = float(
                        max(self._csrda_staged_bytes, 0)
                    )
        if stored != payload:
            self._record("round_commit_conflicts")
            logger.warning(
                "round %s re-committed with different bytes; stored row wins",
                round_key,
            )
        self._record("rounds_persisted")
        return stored

    def put_tombstone(
        self, *, run_id: str, round_key: str, fenced_at: float,
        reason: str = "legacy",
    ) -> bool:
        """Atomically fence a round unless a commit already holds the key.

        The same INSERT OR IGNORE linearization as put_round, from the other
        side: returns True if the tombstone holds (fence won -- no commit can
        ever become visible for this key), False if a committed row already
        occupies it (commit won -- the caller must fetch and apply it).
        Survives restart: it is an ordinary rounds-table row.

        TRUNK_LANE_REDESIGN v7 §2: terminal rows carry a REASON so clients
        can dispatch skip-vs-rebase instead of seeing NOT_READY forever.
        The dtype is "terminal:<reason>"; the legacy bare tombstone dtype
        remains readable (treated as reason "legacy", a safe skip).
        """
        _dtype = (
            self._TOMBSTONE_DTYPE
            if reason == "legacy"
            else f"terminal:{reason}"
        )
        with self.blobs.hold(b"") as cid, self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO rounds (run_id, round_key, dtype, cid, "
                "nbytes, weight, contributors, committed_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (run_id, round_key, _dtype, cid, 0, 0.0, 0,
                 float(fenced_at)),
            )
            self._db.commit()
            row = self._db.execute(
                "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
                (run_id, round_key),
            ).fetchone()
        _held = str(row[0]) if row is not None else ""
        fenced = _held == _dtype or self._is_terminal_dtype(_held)
        self._record("rounds_fenced" if fenced else "round_fences_lost")
        if fenced and self.journal_tap is not None:
            # A0 tap (review A0 #5a): terminalization event, AFTER the
            # durable state change. Every server tombstone/fence site
            # funnels through here. Non-blocking, never raises.
            self.journal_tap.notify_round_terminal(
                run_id, round_key, "terminal", reason=reason
            )
        return fenced

    @classmethod
    def _is_terminal_dtype(cls, dtype: str) -> bool:
        return dtype == cls._TOMBSTONE_DTYPE or dtype.startswith("terminal:")

    def round_status(self, *, run_id: str, round_key: str) -> str | None:
        """None (never persisted) | 'committed' | 'tombstone'.

        Terminal-reason rows ("terminal:<reason>") collapse to 'tombstone'
        here for legacy callers; use `round_terminal_reason` for the
        granular v7 answer.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
                (run_id, round_key),
            ).fetchone()
        if row is None:
            return None
        return (
            self._TOMBSTONE_DTYPE
            if self._is_terminal_dtype(str(row[0]))
            else "committed"
        )

    def round_terminal_reason(
        self, *, run_id: str, round_key: str
    ) -> str | None:
        """v7 granular terminal answer: None (no row or committed) |
        the reason string ("legacy" for bare tombstones, else the suffix
        of "terminal:<reason>", or "expired"/"poison" verbatim)."""
        with self._lock:
            row = self._db.execute(
                "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
                (run_id, round_key),
            ).fetchone()
        if row is None:
            return None
        dtype = str(row[0])
        if dtype == self._TOMBSTONE_DTYPE:
            return "legacy"
        if dtype.startswith("terminal:"):
            return dtype.split(":", 1)[1]
        if dtype in ("expired", "poison"):
            return dtype
        return None

    # ---------------------------------------------------- lock-free reads --
    def _ro_acquire(self, timeout: float | None = None):
        """A pooled read-only connection, or None when closed/busy. The wait on an
        exhausted pool is short by default (MESH_BACKBONE_STORE_RO_WAIT_S, 0.2 s):
        the Deliver fence loaders must fall back to the locked read quickly, not
        add a 2 s stall in front of the old convoy (review 2026-09-20)."""
        if timeout is None:
            timeout = float(os.environ.get("MESH_BACKBONE_STORE_RO_WAIT_S", "0.2") or 0.2)
        """A pooled read-only connection, or None when closed/busy."""
        with self._ro_create_lock:
            if self._ro_closed:
                return None
            try:
                return self._ro_pool.get_nowait()
            except queue.Empty:
                pass
            if self._ro_created < self._ro_pool_size:
                uri = "file:%s?mode=ro" % os.path.abspath(self.path)
                conn = sqlite3.connect(
                    uri, uri=True, check_same_thread=False, timeout=30.0
                )
                try:
                    conn.execute("PRAGMA query_only=1")
                except BaseException:
                    conn.close()
                    raise
                self._ro_created += 1
                return conn
        try:
            return self._ro_pool.get(timeout=timeout)
        except queue.Empty:
            return None

    def _ro_release(self, conn, *, discard: bool = False) -> None:
        with self._ro_create_lock:
            if discard or self._ro_closed:
                try:
                    conn.close()
                except Exception:  # close errors must not defeat locked fallback
                    pass
                self._ro_created = max(0, self._ro_created - 1)
            else:
                self._ro_pool.put(conn)

    def _ro_fetchone(self, query: str, params: tuple):
        """(ok, row) from a read-only WAL connection, WITHOUT `self._lock`.

        ok=False means "use the locked writer-connection read instead":
        pool exhausted, connection could not be opened, or the read failed
        (a failed connection is discarded, never returned to the pool).
        """
        try:
            conn = self._ro_acquire()
        except sqlite3.Error as exc:
            self._record("store_ro_open_failures")
            logger.warning("store read-only connection: %s", exc)
            return False, None
        if conn is None:
            self._record("store_ro_pool_exhausted")
            return False, None
        try:
            # the cursor is closed here, not when the collector gets to it: a query that matches more
            # than one row leaves a statement open after fetchone, and an open statement of a pooled
            # connection pins the WAL read mark (as `_ro_fetchall` below closes its own)
            cursor = conn.execute(query, params)
            try:
                row = cursor.fetchone()
            finally:
                cursor.close()
        except sqlite3.Error as exc:
            self._record("store_ro_read_failures")
            logger.warning("store read-only read failed: %s", exc)
            self._ro_release(conn, discard=True)
            return False, None
        self._ro_release(conn)
        self._record("store_ro_reads")
        return True, row

    def _ro_fetchall(self, query: str, params: tuple):
        """Bounded pooled WAL read; failures retain the existing locked fallback."""
        try:
            conn = self._ro_acquire()
        except sqlite3.Error:
            self._record("store_ro_open_failures")
            return False, None
        if conn is None:
            self._record("store_ro_pool_exhausted")
            return False, None
        try:
            cursor = conn.execute(query, params)
            try:
                rows = cursor.fetchall()
            finally:
                cursor.close()
        except sqlite3.Error:
            self._record("store_ro_read_failures")
            self._ro_release(conn, discard=True)
            return False, None
        self._ro_release(conn)
        self._record("store_ro_reads")
        return True, rows

    def round_dtype(self, *, run_id: str, round_key: str) -> str | None:
        """Raw dtype of the rounds row -- index only, no blob read.

        Distinct from `round_status`, which collapses the terminal markers
        into 'committed': the durable-load share cache needs the EXACT
        dtype to detect a committed row mutating into an expired marker
        under it (cleanup converts in place at round TTL).
        """
        query = "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?"
        ok, row = self._ro_fetchone(query, (run_id, round_key))
        if not ok:
            with self._lock:
                row = self._db.execute(query, (run_id, round_key)).fetchone()
        return None if row is None else str(row[0])

    def round_keys(self, run_id: str) -> list[str]:
        """Every persisted round key (committed AND tombstoned) for a run."""
        with self._lock:
            rows = self._db.execute(
                "SELECT round_key FROM rounds WHERE run_id=?", (run_id,)
            ).fetchall()
        return [str(row[0]) for row in rows]

    def load_round(self, *, run_id: str, round_key: str):
        # Index select under the lock; the (multi-MB) blob read OUTSIDE it.
        # 51f5 relay_d 2026-09-04: with the blob read under the index lock
        # every result fetch held the lock for a disk read while evidence
        # writes queued behind it -- 99 threads waiting in put_mail, 266 on
        # the run lock, ~3,000 handler threads. The race the old comment
        # guarded (cleanup deleting the row and collecting the blob
        # mid-read) is closed by re-reading under the lock when the
        # unlocked read fails: a row that still exists still has its blob
        # (cleanup deletes row and blob together under this lock).
        query = (
            "SELECT dtype, cid, weight, contributors, included_digests "
            "FROM rounds WHERE run_id=? AND round_key=?"
        )
        # Index read off the writer lock (WAL snapshot); the locked re-read
        # below still covers the row-vs-blob cleanup race.
        ok, row = self._ro_fetchone(query, (run_id, round_key))
        if not ok:
            with self._lock:
                row = self._db.execute(query, (run_id, round_key)).fetchone()
        if row is None:
            return None
        try:
            payload = self.blobs.get(row[1])
        except (OSError, CorruptBlob):
            with self._lock:
                row = self._db.execute(query, (run_id, round_key)).fetchone()
                if row is None:
                    return None
                try:
                    payload = self.blobs.get(row[1])
                except (OSError, CorruptBlob) as exc:
                    self._record("round_recover_failures")
                    logger.error("round %s blob unusable: %s", round_key, exc)
                    return None
        self._record("rounds_recovered")
        included = row[4] if len(row) > 4 else None
        return {
            "dtype": row[0], "payload": payload,
            "weight": float(row[2]), "contributors": int(row[3]),
            "included_digests": bytes(included) if included else b"",
        }

    # ------------------------------------------------------------ members --
    # ------------------------------------------------------------ leases --
    def put_lease(
        self, *, run_id: str, channel: str, holder_composer: int,
        holder_node: int, term: int, granted_at: float, expires_at: float,
    ) -> None:
        """Durable leader lease for an exact-publication channel (51f5 R3).
        One row per (run, channel); a relay restart must not forget who
        holds the indexer lease or which term fences stale publications."""
        from mesh.control.services import require_static_store
        require_static_store(self)  # A1 I-05 / AT-21, J §8.8 mount
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO leases (run_id, channel, "
                "holder_composer, holder_node, term, granted_at, expires_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (run_id, str(channel), int(holder_composer), int(holder_node),
                 int(term), float(granted_at), float(expires_at)),
            )
            self._db.commit()

    def load_lease(self, run_id: str, channel: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT holder_composer, holder_node, term, granted_at, "
                "expires_at FROM leases WHERE run_id=? AND channel=?",
                (run_id, str(channel)),
            ).fetchone()
        if row is None:
            return None
        return {
            "holder_composer": int(row[0]), "holder_node": int(row[1]),
            "term": int(row[2]), "granted_at": float(row[3]),
            "expires_at": float(row[4]),
        }

    # ----------------------------------------------------------- bundles --
    @fenced_authority_write
    def put_bundle(
        self, *, run_id: str, channel: str, version: int, term: int,
        payload: bytes, checksum: str, published_at: float,
    ) -> str:
        """Durable exact-publication bundle (51f5 R3): ONE row per
        (run, channel) holding the newest version; the previous blob is
        collected once the row no longer references it. Returns the cid."""
        with self.blobs.hold(payload) as cid, self._lock, self._db:
            prev = self._db.execute(
                "SELECT cid FROM bundles WHERE run_id=? AND channel=?",
                (run_id, str(channel)),
            ).fetchone()
            self._db.execute(
                "INSERT OR REPLACE INTO bundles (run_id, channel, version, "
                "term, cid, checksum, nbytes, published_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (run_id, str(channel), int(version), int(term), str(cid),
                 str(checksum), len(payload), float(published_at)),
            )
            self._db.commit()
            if prev is not None and str(prev[0]) != str(cid):
                self._collect_blobs({str(prev[0])})
        self._record("bundles_persisted")
        return str(cid)

    def load_bundle(self, run_id: str, channel: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT version, term, cid, checksum, nbytes, published_at "
                "FROM bundles WHERE run_id=? AND channel=?",
                (run_id, str(channel)),
            ).fetchone()
        if row is None:
            return None
        return {
            "version": int(row[0]), "term": int(row[1]), "cid": str(row[2]),
            "checksum": str(row[3]), "nbytes": int(row[4]),
            "published_at": float(row[5]),
        }

    def put_member(
        self, *, run_id: str, composer_id: int, node_id: int, weight: float,
        region: str, world_size: int, last_seen: float,
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO members (run_id, composer_id, "
                "node_id, weight, region, world_size, last_seen) "
                "VALUES (?,?,?,?,?,?,?)",
                (run_id, int(composer_id), int(node_id), float(weight),
                 region, int(world_size), float(last_seen)),
            )
            self._db.commit()

    RETIRE_VERDICTS = ("cooperative", "noncooperative", "evicted")

    def retire_members(
        self, run_id: str, composer_ids, reason: str, now: float, *,
        verdict: str = "noncooperative", node: int = -1, term: int = -1,
    ) -> None:
        """Durable departure verdict (RC7): judged once by the caller. A
        non-cooperative / evicted row is immutable (the first verdict stands);
        a ``cooperative`` row (drained handoff: evidence, not a retirement) is
        upgraded by a later non-cooperative departure of the same composer."""
        if verdict not in self.RETIRE_VERDICTS:
            raise ValueError(f"retirement verdict must be one of {self.RETIRE_VERDICTS}")
        with self._lock, self._db:
            for cid in composer_ids:
                self._db.execute(
                    "INSERT INTO retired_members "
                    "(run_id, composer_id, reason, created_at, verdict, node, term) "
                    "VALUES (?,?,?,?,?,?,?) "
                    "ON CONFLICT(run_id, composer_id) DO UPDATE SET reason=excluded.reason, "
                    "created_at=excluded.created_at, verdict=excluded.verdict, node=excluded.node, term=excluded.term "
                    "WHERE retired_members.verdict='cooperative' AND excluded.verdict!='cooperative'",
                    (run_id, int(cid), str(reason), float(now), str(verdict), int(node), int(term)),
                )
            self._db.commit()

    def load_retired_member_verdicts(self, run_id: str) -> dict:
        """{composer_id: {"reason", "verdict", "node", "term"}} (RC7: the lane fences' only input)."""
        query = "SELECT composer_id, reason, verdict, node, term FROM retired_members WHERE run_id=?"
        ok, rows = self._ro_fetchall(query, (run_id,))
        if not ok:
            with self._lock:
                rows = self._db.execute(query, (run_id,)).fetchall()
        return {int(r[0]): {"reason": str(r[1] or ""), "verdict": str(r[2] or "noncooperative"),
                            "node": int(r[3] if r[3] is not None else -1), "term": int(r[4] if r[4] is not None else -1)}
                for r in rows}

    def load_retired_members(self, run_id: str) -> set:
        # Pure SELECT. Deliver `_keyframe_put_fence` / `_lane_fenced` and
        # recovery never hold self._lock; retire_members commits before
        # any other thread should observe the row. RO is safe.
        query = "SELECT composer_id FROM retired_members WHERE run_id=? AND verdict!='cooperative'"
        ok, rows = self._ro_fetchall(query, (run_id,))
        if not ok:
            with self._lock:
                rows = self._db.execute(query, (run_id,)).fetchall()
        return {int(r[0]) for r in rows}

    def load_retired_member_reasons(self, run_id: str) -> dict:
        """{composer_id: reason} for every promotion-retired composer (the
        reason names the block: mesh.runtime.assignment_finality.retirement_reason)."""
        # Pure SELECT. Deliver `_lane_fenced_refresh` is the hot caller
        # (relay_d: 355 grpc workers parked here behind mailbox commits).
        # No caller holds self._lock with an uncommitted write — RO is safe.
        query = (
            "SELECT composer_id, reason FROM retired_members WHERE run_id=? AND verdict!='cooperative'"
        )
        ok, rows = self._ro_fetchall(query, (run_id,))
        if not ok:
            with self._lock:
                rows = self._db.execute(query, (run_id,)).fetchall()
        return {int(r[0]): str(r[1] or "") for r in rows}

    # -- deferred retirement (2026-09-12) ---------------------------------------
    def defer_retirement(
        self, run_id: str, block: int, composer_ids, parent_node: int, new_term: int, now: float
    ) -> None:
        """Remember (durably, idempotently) that ``composer_ids`` -- the outgoing
        holders of ``block`` whose parent was ``parent_node`` at the activation
        that moved/retired it, the block's new term ``new_term`` -- could not be
        judged on this pass (drained-head lookup failed). Keyed by (run, block,
        parent_node, new_term): a block that moved twice while the lookup
        failed keeps both units, and a replay never overwrites a standing one
        (the composers of a unit are a function of its key)."""
        import json as _json

        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO retire_deferred (run_id, block, parent_node, new_term, cids_json, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (run_id, int(block), int(parent_node), int(new_term),
                 _json.dumps(sorted(int(c) for c in composer_ids)), float(now)),
            )
            self._db.commit()
        self._record("retirements_deferred", 1.0)

    def clear_deferred_retirement(self, run_id: str, block: int, parent_node: int, new_term: int) -> bool:
        """The unit was judged (its retirement is durable, or it was exempted):
        forget it. True when it stood."""
        with self._lock, self._db:
            cur = self._db.execute(
                "DELETE FROM retire_deferred WHERE run_id=? AND block=? AND parent_node=? AND new_term=?",
                (run_id, int(block), int(parent_node), int(new_term)),
            )
            self._db.commit()
            return int(cur.rowcount or 0) > 0

    def load_deferred_retirements(self, run_id: str) -> list[dict]:
        """Every deferred unit of ``run_id`` (oldest first):
        {block, cids, parent_node, new_term, created_at}."""
        import json as _json

        with self._lock:
            rows = self._db.execute(
                "SELECT block, parent_node, cids_json, new_term, created_at FROM retire_deferred "
                "WHERE run_id=? ORDER BY created_at, block, parent_node, new_term", (run_id,),
            ).fetchall()
        return [
            {"block": int(r[0]), "parent_node": int(r[1]), "cids": [int(c) for c in _json.loads(r[2] or "[]")],
             "new_term": int(r[3]), "created_at": float(r[4])}
            for r in rows
        ]

    def load_deferred_retirement_runs(self) -> list[str]:
        """Run ids holding at least one deferred unit (the sweeper's re-evaluation scan)."""
        with self._lock:
            rows = self._db.execute("SELECT DISTINCT run_id FROM retire_deferred ORDER BY run_id").fetchall()
        return [str(r[0]) for r in rows]

    def load_members(self, run_id: str) -> list:
        with self._lock:
            rows = self._db.execute(
                "SELECT composer_id, node_id, weight, region, world_size, "
                "last_seen FROM members WHERE run_id=?",
                (run_id,),
            ).fetchall()
        return [
            {
                "composer_id": int(r[0]), "node_id": int(r[1]),
                "weight": float(r[2]), "region": r[3],
                "world_size": int(r[4]), "last_seen": float(r[5]),
            }
            for r in rows
        ]

    # ------------------------------------------------ per-node queue purge --
    # Fleet-assignment eviction paths (mesh/runtime/fleet_assignment.py +
    # ops/fleet/fleet_assignment.py). Every method here is scoped to ONE
    # node's composers / node id, idempotent, and discards only queue
    # entries that can never be delivered or admitted again once the node
    # is retired or departed in the LIVE assignment: mailbox rows addressed
    # TO its composers (a consumer that never returns), its member rows, a
    # leader lease it still holds, and trunk-home envelopes it offered (the
    # syncer refuses them `not_member`). Committed work (rounds, trunk
    # records/versions, EVL rows, promotion heads/escrow, assignments) is
    # NEVER touched here. The caller (the servicer or the CLI) decides the
    # safety verdict; the store only executes and counts.

    def node_queue_counts(self, run_id: str, composer_ids, node_id: int) -> dict:
        """Read-only per-queue backlog for one node (``show`` / dry-run)."""
        cids = [int(c) for c in composer_ids]
        out: dict = {"mailbox_rows": 0, "mailbox_bytes": 0, "members": 0, "retired_members": 0,
                     "leases_held": [], "trunk_envelopes": 0, "trunk_envelope_bytes": 0}
        with self._lock:
            for cid in cids:
                row = self._mail_fetch(
                    "SELECT COUNT(*), COALESCE(SUM(nbytes), 0) FROM mailbox "
                    "WHERE run_id=? AND composer_id=?", (run_id, cid),
                )[0]
                out["mailbox_rows"] += int(row[0])
                out["mailbox_bytes"] += int(row[1])
                if self._db.execute(
                    "SELECT 1 FROM members WHERE run_id=? AND composer_id=?", (run_id, cid)
                ).fetchone():
                    out["members"] += 1
                if self._db.execute(
                    "SELECT 1 FROM retired_members WHERE run_id=? AND composer_id=? AND verdict!='cooperative'", (run_id, cid)
                ).fetchone():
                    out["retired_members"] += 1
            out["leases_held"] = [
                str(r[0]) for r in self._db.execute(
                    "SELECT channel FROM leases WHERE run_id=? AND holder_node=?",
                    (run_id, int(node_id)),
                ).fetchall()
            ]
            row = self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(nbytes), 0) FROM trunk_envelopes "
                "WHERE run_id=? AND node_id=?", (run_id, int(node_id)),
            ).fetchone()
            out["trunk_envelopes"] = int(row[0])
            out["trunk_envelope_bytes"] = int(row[1])
        return out

    def purge_composer_mailboxes(self, run_id: str, composer_ids) -> int:
        """Drop EVERY durable mailbox row addressed to ``composer_ids`` (the
        consumer is gone for good) and collect the orphaned blobs. Returns
        the number of rows removed."""
        cids = [int(c) for c in composer_ids]
        if not cids:
            return 0
        removed = sum(self._mail_delete("run_id=? AND composer_id=?", (run_id, cid))
                      for cid in cids)
        if removed:
            self._record("mail_purged_departed", float(removed))
        return removed

    def delete_members(self, run_id: str, composer_ids) -> int:
        """Drop the member rows of a departed node's composers (the retired_
        members row, when present, stays: a zombie Register must still be
        NACKed). Returns the number of rows removed."""
        cids = [int(c) for c in composer_ids]
        if not cids:
            return 0
        removed = 0
        with self._lock, self._db:
            for cid in cids:
                cur = self._db.execute(
                    "DELETE FROM members WHERE run_id=? AND composer_id=?",
                    (run_id, cid),
                )
                removed += int(cur.rowcount or 0)
            self._db.commit()
        if removed:
            self._record("members_purged_departed", float(removed))
        return removed

    def release_lease_if_holder(self, run_id: str, holder_node: int) -> list:
        """Release every exact-publication lease (indexer bundle lane) whose
        holder is ``holder_node``; the next claimant mints a new term.
        Returns the released channel names (idempotent)."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT channel FROM leases WHERE run_id=? AND holder_node=?",
                (run_id, int(holder_node)),
            ).fetchall()
            channels = [str(r[0]) for r in rows]
            for channel in channels:
                self._db.execute(
                    "DELETE FROM leases WHERE run_id=? AND channel=? AND holder_node=?",
                    (run_id, channel, int(holder_node)),
                )
            self._db.commit()
        if channels:
            self._record("leases_released_departed", float(len(channels)))
        return channels

    def trunk_env_drop_node(self, run_id: str, node_id: int) -> int:
        """Drop every trunk-home envelope (held offer) a departed node
        submitted, with its packet roots; unreferenced packet blobs are
        unlinked. A departed node's offers can never be admitted (the
        syncer refuses ``not_member``), so they only pin bytes and make
        every pull page carry dead rows. Returns the envelopes dropped."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT fragment_id, seq FROM trunk_envelopes WHERE run_id=? AND node_id=?",
                (run_id, int(node_id)),
            ).fetchall()
            dropped = 0
            cids: set = set()
            for fragment_id, seq in rows:
                cids |= {
                    str(r[0]) for r in self._db.execute(
                        "SELECT cid FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                        (run_id, int(fragment_id), int(seq)),
                    ).fetchall()
                }
                cur = self._db.execute(
                    "DELETE FROM trunk_envelopes WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), int(seq)),
                )
                self._db.execute(
                    "DELETE FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), int(seq)),
                )
                dropped += int(cur.rowcount or 0)
            self._db.commit()
            if cids:
                self._collect_blobs(cids)
        if dropped:
            self._record("trunk_env_dropped_departed", float(dropped))
        return dropped

    # ---------------------------------------------------------------- rap --
    # RAP v3 (RELAY_AGGREGATED_PLANES.md): the home relay persists
    # (generation, plane, term, seq, sha, C_blob) BEFORE any fanout row, and
    # every write CASes on (term, seq, parent_sha). SEQ_ADVANCE rows carry no
    # payload but still advance the durable watermark, so a failover home
    # resumes at the right seq.

    def rap_restart_counter(self) -> int:
        """Monotonic per-store restart count. Combined with the boot clock it
        yields a term that is durable and monotonic across failovers."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT value FROM rap_meta WHERE key='restart_counter'"
            ).fetchone()
            counter = (int(row[0]) if row else 0) + 1
            self._db.execute(
                "INSERT OR REPLACE INTO rap_meta (key, value) "
                "VALUES ('restart_counter', ?)",
                (str(counter),),
            )
            self._db.commit()
        return counter

    def rap_retired_generations(
        self, run_id: str, plane: str
    ) -> tuple[str, ...]:
        """Durably retired generations for one (run, plane) (finding #9).

        Retirement is memory-only otherwise; a relay restart (or home
        failover to a peer with an empty map) would let delayed traffic
        from a dead generation retake the plane.
        """
        import json as _json

        with self._lock:
            row = self._db.execute(
                "SELECT value FROM rap_meta WHERE key=?",
                (f"retired:{run_id}:{plane}",),
            ).fetchone()
        if not row:
            return ()
        try:
            values = _json.loads(row[0])
        except (TypeError, ValueError):
            return ()
        return tuple(str(value) for value in values)

    def rap_retire_generation(
        self, run_id: str, plane: str, generation: str
    ) -> None:
        """Append one generation to the durable retired set (bounded)."""
        import json as _json

        key = f"retired:{run_id}:{plane}"
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT value FROM rap_meta WHERE key=?", (key,)
            ).fetchone()
            values: list[str] = []
            if row:
                try:
                    values = [str(v) for v in _json.loads(row[0])]
                except (TypeError, ValueError):
                    values = []
            if generation not in values:
                values.append(str(generation))
            # Bounded: only recent retirements matter (stragglers die off
            # within a launch or two); keep the newest 64.
            values = values[-64:]
            self._db.execute(
                "INSERT OR REPLACE INTO rap_meta (key, value) VALUES (?, ?)",
                (key, _json.dumps(values)),
            )
            self._db.commit()

    def rap_current_generation(self, run_id: str, plane: str) -> str:
        """The generation last adopted as current for one (run, plane)."""
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM rap_meta WHERE key=?",
                (f"current:{run_id}:{plane}",),
            ).fetchone()
        return str(row[0]) if row else ""

    def rap_set_current_generation(
        self, run_id: str, plane: str, generation: str
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO rap_meta (key, value) VALUES (?, ?)",
                (f"current:{run_id}:{plane}", str(generation)),
            )
            self._db.commit()

    def _rap_lineage_sha(self, run_id: str, generation: str, plane: str):
        """Latest COMMITTED consensus sha (term-majored), or None."""
        row = self._db.execute(
            "SELECT sha FROM rap_consensus WHERE run_id=? AND generation=? "
            "AND plane=? AND artifact='consensus' "
            "ORDER BY term DESC, seq DESC LIMIT 1",
            (run_id, generation, plane),
        ).fetchone()
        return row[0] if row else None

    def rap_cas_put(
        self, *, run_id: str, generation: str, plane: str, term: int,
        seq: int, parent_sha: str, sha: str, artifact: str,
        payload, committed_at: float,
    ) -> str:
        """Compare-and-set write of one window outcome.

        Returns 'ok' | 'duplicate' (same row, same sha -- a retry) |
        'conflict' (same (term, seq), DIFFERENT sha -- fatal upstream) |
        'stale' (parent or ordering lost the race -- another home advanced).
        """
        with self._lock, self._db:
            existing = self._db.execute(
                "SELECT sha FROM rap_consensus WHERE run_id=? AND "
                "generation=? AND plane=? AND term=? AND seq=?",
                (run_id, generation, plane, int(term), int(seq)),
            ).fetchone()
            if existing is not None:
                return "duplicate" if existing[0] == sha else "conflict"
            head = self._db.execute(
                "SELECT term, seq FROM rap_consensus WHERE run_id=? AND "
                "generation=? AND plane=? ORDER BY term DESC, seq DESC "
                "LIMIT 1",
                (run_id, generation, plane),
            ).fetchone()
            lineage = self._rap_lineage_sha(run_id, generation, plane)
            expected_parent = lineage if lineage is not None else "GENESIS"
            if parent_sha != expected_parent:
                return "stale"
            if head is not None and (int(term), int(seq)) <= (
                int(head[0]), int(head[1])
            ):
                return "stale"
            cid = self.blobs.put(payload) if payload else None
            self._db.execute(
                "INSERT INTO rap_consensus (run_id, generation, plane, term, "
                "seq, parent_sha, sha, artifact, cid, nbytes, committed_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, generation, plane, int(term), int(seq), parent_sha,
                 sha, artifact, cid, len(payload) if payload else 0,
                 float(committed_at)),
            )
            self._db.commit()
        self._record("rap_persisted")
        return "ok"

    def rap_head(self, *, run_id: str, generation: str, plane: str):
        """Durable head: newest (term, seq) row plus the latest committed
        consensus payload (which may be older than the head when the newest
        rows are SEQ_ADVANCEs)."""
        with self._lock:
            head = self._db.execute(
                "SELECT term, seq, parent_sha, sha, artifact FROM "
                "rap_consensus WHERE run_id=? AND generation=? AND plane=? "
                "ORDER BY term DESC, seq DESC LIMIT 1",
                (run_id, generation, plane),
            ).fetchone()
            if head is None:
                return None
            committed_row = self._db.execute(
                "SELECT term, seq, sha, cid FROM rap_consensus WHERE "
                "run_id=? AND generation=? AND plane=? AND "
                "artifact='consensus' ORDER BY term DESC, seq DESC LIMIT 1",
                (run_id, generation, plane),
            ).fetchone()
        committed = None
        if committed_row is not None and committed_row[3]:
            try:
                payload = self.blobs.get(committed_row[3])
            except (OSError, CorruptBlob) as exc:
                self._record("rap_recover_failures")
                logger.error(
                    "rap consensus blob unusable for %s/%s/%s: %s",
                    run_id, generation, plane, exc,
                )
                return None
            committed = {
                "term": int(committed_row[0]),
                "seq": int(committed_row[1]),
                "sha": committed_row[2],
                "payload": payload,
            }
        return {
            "term": int(head[0]),
            "seq": int(head[1]),
            "parent_sha": head[2],
            "sha": head[3],
            "artifact": head[4],
            "committed": committed,
        }

    # ------------------------------------------------------------ cleanup --
    # Budget eviction never touches rounds younger than this. Two reasons:
    # (1) the put_round -> _try_commit window — a row markerized between the
    # durable insert and the Round object's committed/durable assignment
    # would publish RAM bytes whose only durable form is already a marker;
    # (2) freshly committed rounds are the fleet's ACTIVE fetch set. The
    # overshoot this floor admits is bounded: 60 s of ingest (~1.1 GB even
    # at the atlas-h f32 flood rate) on top of the budget, because
    # enforcement also runs inline at every csrda put_round.
    _CSRDA_BUDGET_MIN_AGE_S = 60.0

    def _enforce_csrda_budget_locked(self, wall: float) -> tuple:
        """Hard byte budget over retained committed csrda payloads.

        Caller holds self._lock. Oldest committed rounds beyond
        `csrda_round_budget_bytes` become the same compact terminal markers
        TTL expiry uses (serving truth preserved: a later fetch answers
        `expired`, never a hole). Returns (evicted_count, freed_blob_cids)
        — the CALLER must route the cids into a `_collect_blobs` call in
        the same critical section, or the evicted payload bytes leak on
        disk permanently (their cids are candidates only once).

        Refreshes the gauge pair every call: `csrda_round_bytes` (retained
        after eviction) and `csrda_store_over_budget` (PRE-eviction
        pressure — a post-eviction comparison would be structurally mute
        since the loop always ends <= budget).
        """
        budget_evicted = 0
        budget_evicted_young = 0
        freed: set = set()
        tap_terminals: list = []  # (run_id, round_key), notified post-commit
        # LITERAL terminal dtypes, matching the rounds_csrda_live partial
        # index predicate exactly (integration r3 #6): SQLite's planner
        # only proves a partial index covers a query when the predicate
        # matches TEXTUALLY — bound parameters defeat it and the scan
        # falls back to the 30-day marker rows. The set is fixed by the
        # schema; a drift would be a schema change anyway. Verified by
        # EXPLAIN QUERY PLAN in the store-budget suite.
        csrda_rows = self._db.execute(
            "SELECT run_id, round_key, cid, nbytes, committed_at "
            "FROM rounds WHERE round_key LIKE 'csrda%' "
            "AND dtype NOT IN ('tombstone', 'expired', 'poison') "
            "AND dtype NOT LIKE 'terminal:%' "
            "ORDER BY committed_at ASC",
        ).fetchall()
        csrda_bytes = float(sum(int(r[3]) for r in csrda_rows))
        csrda_bytes_before = csrda_bytes
        if (
            self.csrda_round_budget_bytes > 0
            and csrda_bytes > self.csrda_round_budget_bytes
        ):
            empty_cid = self.blobs.put(b"")
            # BOUNDARY-based protection (cadence/skew/run-invariant): a
            # round is inside the client window iff its boundary is within
            # `csrda_protect_boundaries` of its own (run, fragment)'s max
            # committed boundary — the exact per-fragment count contract
            # `settle_missed` enforces client-side. Two-tier eviction:
            # UNPROTECTED rounds oldest-first (housekeeping), then — only
            # if the budget still cannot close — PROTECTED rounds
            # oldest-first as the alarmed emergency. The 60 s min-age
            # floor guards the mid-commit race in both tiers (overshoot
            # stays bounded by 60 s of ingress).
            identities = [
                _csrda_round_identity(row[0], row[1]) for row in csrda_rows
            ]
            max_boundary: dict = {}
            for identity in identities:
                if identity is None:
                    continue
                group, boundary = identity
                if boundary > max_boundary.get(group, -1):
                    max_boundary[group] = boundary
            # MIN-ANCHOR (integration r2 #4, mechanical fast-peer-lead
            # enforcement): the protection window anchors at the SLOWEST
            # registered participant's max contributed boundary, never the
            # fastest commit — a fast quorum cannot advance eviction past
            # a laggard still inside the span. Fallback to the group max
            # when no progress rows exist (bootstrap, foreign groups). A
            # participant more than P behind the anchor still gets the
            # loud expired-fatal; a DEAD box pins its group's anchor and
            # retention grows until the byte budget's alarmed emergency
            # tier — bounded by W, never silent.
            progress_min: dict = {}
            for run_id_p, grp_p, min_boundary in self._db.execute(
                "SELECT run_id, grp, MIN(boundary) FROM ("
                    "SELECT run_id, grp, boundary FROM csrda_progress "
                    "UNION ALL SELECT run_id, grp, boundary "
                    "FROM csrda_apply_progress) "
                "GROUP BY run_id, grp"
            ).fetchall():
                progress_min[(run_id_p, grp_p)] = int(min_boundary)
            protect_span = max(int(self.csrda_protect_boundaries), 1)

            def _anchor(group) -> int:
                run_id_g, prefix_g, frag_g = group
                minimum = progress_min.get(
                    (run_id_g, f"{prefix_g}|f{frag_g}")
                )
                if minimum is None:
                    return max_boundary[group]
                return min(minimum, max_boundary[group])

            def _protected(identity) -> bool:
                # Unparseable keys (foreign format) are never protected:
                # they cannot be a compliant client's replay target.
                if identity is None:
                    return False
                group, boundary = identity
                return boundary > _anchor(group) - protect_span

            age_floor = wall - self._CSRDA_BUDGET_MIN_AGE_S
            for emergency in (False, True):
                if csrda_bytes <= self.csrda_round_budget_bytes:
                    break
                for row, identity in zip(csrda_rows, identities):
                    run_id, round_key, cid, nbytes, committed = row
                    if csrda_bytes <= self.csrda_round_budget_bytes:
                        break
                    if _protected(identity) != emergency:
                        continue
                    if float(committed) > age_floor:
                        # Mid-commit / active-fetch guard: rows this young
                        # are never markerized; the residual overshoot is
                        # bounded by 60 s of ingest and enforcement re-runs
                        # next put.
                        continue
                    self._db.execute(
                        "UPDATE rounds SET dtype=?, cid=?, nbytes=0 "
                        "WHERE run_id=? AND round_key=?",
                        (self._EXPIRED_DTYPE, empty_cid, run_id, round_key),
                    )
                    # A0 tap notify is DEFERRED to after the commit
                    # below (review final B2): a terminal record must
                    # never exist for a row that rolled back.
                    tap_terminals.append((run_id, round_key))
                    csrda_bytes -= float(nbytes)
                    budget_evicted += 1
                    if emergency:
                        budget_evicted_young += 1
                    if cid != empty_cid:
                        freed.add(cid)
            if budget_evicted:
                self._db.commit()
                if self.journal_tap is not None:
                    # A0 tap (review A0 #5a, review final B2): expiry
                    # events fire only now that the marker conversions
                    # are DURABLE — same discipline as the round-commit
                    # hook: durable first, notify last on the success
                    # path. A raise from the commit above skips these.
                    # O(1) each, lock-free, never raises.
                    for _tap_run, _tap_key in tap_terminals:
                        self.journal_tap.notify_round_terminal(
                            _tap_run, _tap_key, "expired", reason="budget"
                        )
                self._record("csrda_rounds_evicted_budget",
                             float(budget_evicted))
                logger.warning(
                    "csrda store budget: evicted %d committed round(s) to "
                    "markers (%.2f GB retained > %.2f GB budget)",
                    budget_evicted, csrda_bytes_before / 1e9,
                    self.csrda_round_budget_bytes / 1e9,
                )
            if budget_evicted_young:
                self._record("csrda_budget_evicted_young",
                             float(budget_evicted_young))
                logger.error(
                    "csrda store budget evicted %d round(s) INSIDE the "
                    "client-reachable window (boundary within %d of its "
                    "fragment's max = replay horizon + margin) -- lagging "
                    "boxes will latch csrda_committed_result_expired; the "
                    "result dtype is outrunning the budget",
                    budget_evicted_young, self.csrda_protect_boundaries,
                )
        self.metrics["csrda_round_bytes"] = float(max(csrda_bytes, 0.0))
        self.metrics["csrda_store_over_budget"] = float(
            1.0
            if self.csrda_round_budget_bytes > 0
            and csrda_bytes_before > self.csrda_round_budget_bytes
            else 0.0
        )
        return budget_evicted, freed

    def cleanup(self) -> dict:
        """Bounded retention. Rounds expire fast; mail expires slowly.

        Mail is real work, so age-based deletion is a backstop for a consumer
        that never returns -- not the normal path, which is ACK.
        """
        wall = time.time()
        with self._lock, self._db:
            # csrda terminality (WSC_CSRDA_MERGE.md section 5.3): an expiring
            # COMMITTED csrda row is converted to a compact terminal marker
            # (payload dropped, row retained) rather than deleted; csrda
            # tombstones are likewise retained. Both age out only at the much
            # longer terminal TTL. Every other lane keeps the historical
            # delete-at-TTL behavior untouched.
            # gdn2c terminality (gridlock defect #6, C=24 box-B step 230: a
            # LATE contributor's fetch for a round committed long before
            # got NOT_READY forever once the row aged out -- deleted rows
            # are indistinguishable from never-committed rounds, so the
            # client's proven-commit hold could never resolve). The
            # canonical gather lane now gets the SAME marker discipline as
            # csrda: expiring committed rows convert to compact "expired"
            # markers (payload dropped, row retained) that FetchResult
            # serves as a CONSUMABLE terminal verdict, deleted only at the
            # terminal TTL. Retention window for the BYTES themselves:
            # round_ttl_s (deploy pins 14400s) >> the max legal skew window
            # (commit_deadline 105s + skew_ceiling 12 x ~6s step ~= 180s;
            # ~80x headroom), so a legally-skewed box always fetches real
            # bytes -- the marker is the beyond-any-legal-skew backstop.
            expiring_csrda = self._db.execute(
                "SELECT run_id, round_key, cid, dtype, contributors, "
                "committed_at FROM rounds "
                "WHERE committed_at < ? AND (round_key LIKE 'csrda%' "
                "OR round_key LIKE 'rda-gather-gdn2c%')",
                (wall - self.round_ttl_s,),
            ).fetchall()
            expired_markers = 0
            retention_deferred = 0
            marker_blobs = set()
            # (run_id, round_key) whose tap terminal notify is deferred
            # until the marker conversions COMMIT (review final B2).
            ttl_tap_terminals: list = []
            # v34 RETENTION GATE (v32 empirical: 153 FULL-QUORUM commits
            # expired to markers -> a cross-hop box could never fetch what
            # its peers applied — real reference divergence): a COMMITTED
            # row (contributors > 0) may only marker-ize once EVERY
            # registered box's replay cursor has passed it (the min-anchor
            # over csrda_progress). Tombstones (contributors = 0,
            # fleet-uniform skips) keep the wall-age path untouched. The
            # absolute cap stays: past csrda_terminal_ttl the delete path
            # below removes rows regardless — retention is bounded.
            _gate_progress: dict = {}
            if expiring_csrda:
                for _rp, _gp, _mb in self._db.execute(
                    "SELECT run_id, grp, MIN(boundary) FROM ("
                    "SELECT run_id, grp, boundary FROM csrda_progress "
                    "UNION ALL SELECT run_id, grp, boundary "
                    "FROM csrda_apply_progress) "
                    "GROUP BY run_id, grp"
                ).fetchall():
                    _gate_progress[(_rp, _gp)] = int(_mb)
            if expiring_csrda:
                empty_cid = self.blobs.put(b"")
                for (run_id, round_key, cid, dtype, contributors,
                     row_committed_at) in expiring_csrda:
                    if str(dtype) in (
                        self._TOMBSTONE_DTYPE, self._EXPIRED_DTYPE
                    ) or self._is_terminal_dtype(dtype):
                        continue
                    if int(contributors or 0) > 0 and (
                        float(row_committed_at)
                        >= wall - self.csrda_terminal_ttl_s
                    ):
                        _identity = _csrda_round_identity(run_id, round_key)
                        if _identity is not None:
                            _group, _boundary = _identity
                            _min_b = _gate_progress.get(
                                (run_id, f"{_group[1]}|f{_group[2]}")
                            )
                            if _min_b is None or _boundary >= _min_b:
                                # a registered box may still need these
                                # bytes (or nobody has reported progress —
                                # fail SAFE toward fetchability)
                                retention_deferred += 1
                                continue
                    # run_id is part of the row's primary key and MUST be in
                    # the filter: two runs can share a round_key (fragment
                    # and boundary indices restart at 0 per run), and the
                    # unfiltered UPDATE was expiring the OTHER run's still-
                    # fresh committed row along with this stale one.
                    if cid != empty_cid:
                        # B2: retain the immutable locator for read-repair.
                        self._db.execute(
                            "INSERT OR REPLACE INTO expired_round_cids "
                            "(run_id, round_key, orig_cid) VALUES (?,?,?)",
                            (run_id, round_key, str(cid)),
                        )
                    self._db.execute(
                        "UPDATE rounds SET dtype=?, cid=?, nbytes=0 "
                        "WHERE run_id=? AND round_key=? AND committed_at < ?",
                        (self._EXPIRED_DTYPE, empty_cid, run_id, round_key,
                         wall - self.round_ttl_s),
                    )
                    # A0 tap notify is DEFERRED to after the commit
                    # below (review final B2): a terminal record must
                    # never exist for a row that rolled back.
                    ttl_tap_terminals.append((run_id, round_key))
                    expired_markers += 1
                    if cid != empty_cid:
                        marker_blobs.add(cid)
            # Marker-retaining lanes (csrda AND gdn2c) survive to the
            # terminal TTL; every other lane keeps the historical
            # delete-at-TTL. Without the gdn2c exclusion the markers
            # minted above (committed_at unchanged by the UPDATE) would be
            # deleted by this very statement in the same pass.
            round_cids = {
                r[0] for r in self._db.execute(
                    "SELECT cid FROM rounds WHERE committed_at < ? "
                    "AND ((round_key NOT LIKE 'csrda%' "
                    "AND round_key NOT LIKE 'rda-gather-gdn2c%') "
                    "OR committed_at < ?)",
                    (wall - self.round_ttl_s, wall - self.csrda_terminal_ttl_s),
                ).fetchall()
            }
            removed_rounds = self._db.execute(
                "DELETE FROM rounds WHERE committed_at < ? "
                "AND ((round_key NOT LIKE 'csrda%' "
                "AND round_key NOT LIKE 'rda-gather-gdn2c%') "
                "OR committed_at < ?)",
                (wall - self.round_ttl_s, wall - self.csrda_terminal_ttl_s),
            ).rowcount or 0
            round_cids |= marker_blobs
            if expired_markers:
                self._db.commit()
                if self.journal_tap is not None:
                    # A0 tap (review A0 #5a, review final B2): TTL expiry
                    # events fire only now that the marker conversions
                    # are DURABLE — durable first, notify last on the
                    # success path; a raise from the commit above skips
                    # these. O(1) each, lock-free, never raises.
                    for _tap_run, _tap_key in ttl_tap_terminals:
                        self.journal_tap.notify_round_terminal(
                            _tap_run, _tap_key, "expired", reason="ttl"
                        )
                self._record("csrda_rounds_expired_to_markers",
                             float(expired_markers))
            if retention_deferred:
                # v34 retention gate: committed rows a registered box may
                # still need — chartable so the gate's pressure is visible
                self._record("csrda_expiry_retention_deferred",
                             float(retention_deferred))
            # csrda BYTE budget (the atlas-h guard): TTL bounds age; this
            # bounds bytes. Shared with the put_round inline enforcement so
            # the cap is applied at INGEST rate, not at the sweep interval.
            budget_evicted, budget_cids = self._enforce_csrda_budget_locked(
                wall
            )
            round_cids |= budget_cids
            # Progress hygiene: drop per-box progress rows whose (run,
            # group) no longer has any LIVE csrda round (generation ended)
            # — tiny rows, but a dead generation must not pin anchors.
            live_groups: set = set()
            for run_id_g, key_g in self._db.execute(
                "SELECT run_id, round_key FROM rounds "
                "WHERE round_key LIKE 'csrda%' "
                "AND dtype NOT IN ('tombstone', 'expired', 'poison') "
                "AND dtype NOT LIKE 'terminal:%'",
            ).fetchall():
                identity = _csrda_round_identity(run_id_g, key_g)
                if identity is not None:
                    (_r, prefix_g, frag_g), _b = identity
                    live_groups.add((run_id_g, f"{prefix_g}|f{frag_g}"))
            for run_id_p, grp_p in self._db.execute(
                "SELECT DISTINCT run_id, grp FROM csrda_progress"
            ).fetchall():
                if (run_id_p, grp_p) not in live_groups:
                    self._db.execute(
                        "DELETE FROM csrda_progress WHERE run_id=? AND grp=?",
                        (run_id_p, grp_p),
                    )
            removed_mail = self._mail_delete("stored_at < ?", (wall - self.mailbox_ttl_s,))
            # budget_evicted MUST be in this condition: its rows became
            # markers above, and their old payload cids exist in round_cids
            # ONLY this sweep -- skipping collection here would leak the
            # evicted bytes on disk permanently (the exact growth the budget
            # exists to bound), because later sweeps recompute candidates
            # from the TTL selects and never see these cids again.
            if removed_rounds or removed_mail or expired_markers or budget_evicted:
                self._db.commit()
                self._collect_blobs(round_cids)
        if removed_mail:
            # Loud: expiring mail means a consumer never came back and real
            # work was dropped. Silent deletion looks like healthy operation.
            logger.warning(
                "backbone store expired %d mailbox item(s) older than %.0fs "
                "-- their consumers never acknowledged them",
                removed_mail, self.mailbox_ttl_s,
            )
            self._record("mail_expired", float(removed_mail))
        if removed_rounds:
            self._record("rounds_expired", float(removed_rounds))
        size = self.size_bytes()
        # Gauge, not counter: the live store footprint, surfaced through the
        # relay Health map so dashboards can alarm on absolute size and on
        # slope -- the atlas-h flood was visible only via `df` at the time.
        if size > self.max_bytes:
            purged = self._purge_foreign_runs()
            if purged:
                size = self.size_bytes()
        self.metrics["store_bytes"] = float(size)
        if size > self.max_bytes:
            logger.error(
                "backbone store is %.1f GB, over the %.1f GB cap -- a "
                "consumer is not keeping up", size / 1e9, self.max_bytes / 1e9,
            )
            self._record("store_over_cap")
        return {
            "rounds_expired": removed_rounds,
            "mail_expired": removed_mail,
            "bytes": size,
        }

    def purge_run(self, run_id: str) -> None:
        """Delete every durable row for one run (generation sweeper, b010
        fix): rounds, mailbox, members, csrda_progress + blob GC. Without
        this, dropped stale-generation runs rehydrated at every restart.
        """
        with self._lock, self._db:
            cids = {
                r[0]
                for r in self._db.execute(
                    "SELECT cid FROM rounds WHERE run_id=?", (run_id,)
                ).fetchall()
            }
            # Hydration heads are generation-scoped: they die with the run
            # (unlike promotion_heads, which are R-track failover history).
            cids |= {
                r[0]
                for r in self._db.execute(
                    "SELECT cid FROM keyframe_heads WHERE run_id=?",
                    (run_id,),
                ).fetchall()
            }
            # Expert Version Log rows are generation-scoped too (own db;
            # index -> evl lock order).
            cids |= self._evl_purge_run_rows(run_id)
            # The canonical trunk chain is generation-scoped like the rest.
            cids |= {
                r[0]
                for r in self._db.execute(
                    "SELECT delta_cid FROM trunk_records WHERE run_id=? "
                    "AND delta_cid != ''",
                    (run_id,),
                ).fetchall()
            }
            cids |= {
                r[0]
                for r in self._db.execute(
                    "SELECT cid FROM trunk_blobs WHERE run_id=?", (run_id,)
                ).fetchall()
            }
            self._db.execute(
                "DELETE FROM trunk_records WHERE run_id=?", (run_id,)
            )
            self._db.execute("DELETE FROM trunk_blobs WHERE run_id=?", (run_id,))
            self._db.execute("DELETE FROM trunk_root WHERE run_id=?", (run_id,))
            # Trunk HOME rows (S3) are generation-scoped like the chain.
            for table, col in (
                ("trunk_packets", "cid"), ("trunk_versions", "blob_cid"),
                ("trunk_absolutes", "cid"), ("trunk_checkpoint_cids", "cid"),
            ):
                cids |= {
                    r[0]
                    for r in self._db.execute(
                        f"SELECT {col} FROM {table} WHERE run_id=? AND {col} != ''",
                        (run_id,),
                    ).fetchall()
                }
            for table in self._TRUNK_HOME_TABLES:
                self._db.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
            self._db.execute("DELETE FROM rounds WHERE run_id=?", (run_id,))
            self._mail_delete("run_id=?", (run_id,))
            self._db.execute("DELETE FROM members WHERE run_id=?", (run_id,))
            self._db.execute(
                "DELETE FROM keyframe_heads WHERE run_id=?", (run_id,)
            )
            self._db.execute(
                "DELETE FROM csrda_progress WHERE run_id=?", (run_id,)
            )
            self._db.execute(
                "DELETE FROM csrda_apply_progress WHERE run_id=?", (run_id,)
            )
            self._db.commit()
            if cids:
                self._collect_blobs(cids)
            self._record("store_stale_runs_purged", 1.0)

    def _purge_foreign_runs(self) -> int:
        """Drop older run_ids when the store is over cap.

        aa28 Relay_d sat at 54 GB / 34 GB: current-gen CSRDA+GDN2C plus
        leftover generations. Evicting in-window current-gen rows 404s
        live fetches; deleting a dead generation does not.
        """
        with self._lock, self._db:
            # Run discovery must see head-only runs too (Review hydration
            # review #11): a generation whose only remaining rows are
            # keyframe heads can hold tens of GiB of GC-rooted blobs; if
            # discovery keys on `rounds` alone it survives every over-cap
            # pass invisibly.
            rows = self._db.execute(
                "SELECT run_id, MAX(stamp) FROM ("
                "  SELECT run_id, COALESCE(MAX(committed_at), 0) AS stamp"
                "    FROM rounds GROUP BY run_id"
                "  UNION ALL"
                "  SELECT run_id, COALESCE(MAX(updated_at), 0) AS stamp"
                "    FROM keyframe_heads GROUP BY run_id"
                ") GROUP BY run_id"
            ).fetchall()
            # Expert Version Log stamps live in the log's own db; merge by
            # run (a generation whose only rows are log entries still
            # counts, exactly as the head-only case above).
            stamps: dict = {str(r[0]): float(r[1] or 0) for r in rows}
            with self._evl_lock:
                for run_id, stamp in self._evl_db.execute(
                    "SELECT run_id, COALESCE(MAX(stored_at), 0) "
                    "FROM expert_log GROUP BY run_id"
                ).fetchall():
                    stamps[str(run_id)] = max(
                        stamps.get(str(run_id), 0.0), float(stamp or 0)
                    )
            rows = list(stamps.items())
            if len(rows) < 2:
                return 0
            ordered = sorted(rows, key=lambda r: (float(r[1]), str(r[0])))
            removed = 0
            for run_id, _stamp in ordered[:-1]:
                cids = {
                    r[0]
                    for r in self._db.execute(
                        "SELECT cid FROM rounds WHERE run_id=?",
                        (run_id,),
                    ).fetchall()
                }
                cids |= {
                    r[0]
                    for r in self._db.execute(
                        "SELECT cid FROM keyframe_heads WHERE run_id=?",
                        (run_id,),
                    ).fetchall()
                }
                cids |= self._evl_purge_run_rows(run_id)
                self._db.execute(
                    "DELETE FROM rounds WHERE run_id=?", (run_id,)
                )
                self._mail_delete("run_id=?", (run_id,))
                self._db.execute(
                    "DELETE FROM members WHERE run_id=?", (run_id,)
                )
                self._db.execute(
                    "DELETE FROM keyframe_heads WHERE run_id=?", (run_id,)
                )
                self._db.execute(
                    "DELETE FROM csrda_progress WHERE run_id=?", (run_id,)
                )
                self._db.commit()
                if cids:
                    self._collect_blobs(cids)
                removed += 1
                self._record("store_old_runs_purged", 1.0)
                logger.warning(
                    "backbone store purged old run_id %s to reclaim the "
                    "byte cap (kept newest generation)",
                    run_id,
                )
                if self.size_bytes() <= self.max_bytes:
                    break
            return removed

    # ---------------------------------------------- canonical trunk chain --
    # M0 trunk contract (trunk_chain.py). Rows are tiny (canonical JSON);
    # UPDATE deltas live in the blob store under delta_cid. Every write is
    # ONE transaction on the index connection under the index lock; the
    # record row's PRIMARY KEY is the exactly-once point.

    @staticmethod
    def _trunk_row(row) -> dict:
        return {
            "fragment_id": int(row[0]),
            "seq": int(row[1]),
            "kind": str(row[2]),
            "hash": str(row[3]),
            "record": json.loads(row[4]),
            "delta_cid": str(row[5] or ""),
            "appended_at": float(row[6]),
        }

    _TRUNK_COLS = (
        "fragment_id, seq, kind, record_hash, record_json, delta_cid, "
        "appended_at"
    )

    def trunk_load_root(self, run_id: str) -> dict | None:
        """The durable current root: {"root": dict, "root_hash", "term",
        "halted"} or None when this run has no chain yet."""
        with self._lock:
            row = self._db.execute(
                "SELECT root_json, root_hash, term, halted FROM trunk_root "
                "WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "root": json.loads(row[0]),
            "root_hash": str(row[1]),
            "term": int(row[2]),
            "halted": bool(row[3]),
        }

    def trunk_put_root(
        self, run_id: str, root_json: str, root_hash: str, *, term: int,
        halted: bool, now: float,
    ) -> None:
        """Write the current root row (genesis, or a term/halt update that
        appends no record)."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO trunk_root "
                "(run_id, root_json, root_hash, term, halted, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, root_json, root_hash, int(term), 1 if halted else 0,
                 float(now)),
            )
            self._db.commit()

    def trunk_append(
        self, run_id: str, *, fragment_id: int, seq: int, kind: str,
        record_hash: str, record_json: str, delta_cid: str,
        root_json: str, root_hash: str, term: int, halted: bool, now: float,
    ) -> None:
        """Append ONE chain record and advance the root, atomically and
        durably (committed before this returns; the caller publishes
        only after). Raises TrunkAppendConflict when (run, fragment, seq)
        already holds a record: exactly-once, the loser never publishes."""
        with self._lock, self._db:
            try:
                self._db.execute(
                    "INSERT INTO trunk_records (run_id, fragment_id, seq, "
                    "kind, record_hash, record_json, delta_cid, appended_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, int(fragment_id), int(seq), str(kind),
                     str(record_hash), record_json, str(delta_cid or ""),
                     float(now)),
                )
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_root "
                    "(run_id, root_json, root_hash, term, halted, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, root_json, root_hash, int(term),
                     1 if halted else 0, float(now)),
                )
                self._db.commit()
            except sqlite3.IntegrityError as exc:
                self._db.rollback()
                self._record("trunk_append_conflicts")
                raise TrunkAppendConflict(
                    f"trunk record exists: run={run_id} fragment={fragment_id} "
                    f"seq={seq}"
                ) from exc
            except Exception:
                self._db.rollback()
                raise
        self._record("trunk_records_appended")

    def trunk_record(self, run_id: str, fragment_id: int, seq: int) -> dict | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {self._TRUNK_COLS} FROM trunk_records "
                "WHERE run_id=? AND fragment_id=? AND seq=?",
                (run_id, int(fragment_id), int(seq)),
            ).fetchone()
        return self._trunk_row(row) if row is not None else None

    def trunk_last_record(self, run_id: str, fragment_id: int) -> dict | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {self._TRUNK_COLS} FROM trunk_records "
                "WHERE run_id=? AND fragment_id=? ORDER BY seq DESC LIMIT 1",
                (run_id, int(fragment_id)),
            ).fetchone()
        return self._trunk_row(row) if row is not None else None

    def trunk_records_since(
        self, run_id: str, fragment_id: int, since_seq: int, limit: int = 1024,
    ) -> list[dict]:
        """Records with seq > since_seq, ascending, at most `limit`."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._TRUNK_COLS} FROM trunk_records "
                "WHERE run_id=? AND fragment_id=? AND seq>? "
                "ORDER BY seq ASC LIMIT ?",
                (run_id, int(fragment_id), int(since_seq), int(limit)),
            ).fetchall()
        return [self._trunk_row(r) for r in rows]

    def trunk_offer_ids(self, run_id: str) -> set:
        """Every offer id an UPDATE record of this run has consumed (the
        durable half of the duplicate check after a restart)."""
        out: set = set()
        with self._lock:
            rows = self._db.execute(
                "SELECT record_json FROM trunk_records "
                "WHERE run_id=? AND kind='UPDATE'",
                (run_id,),
            ).fetchall()
        for (record_json,) in rows:
            try:
                out.update(str(o) for o in json.loads(record_json).get("offer_ids", ()))
            except Exception:  # noqa: BLE001 - a corrupt row is loud elsewhere
                continue
        return out

    def trunk_put_blob(
        self, run_id: str, payload: bytes, *, kind: str, label: str = "",
        now: float,
    ) -> str:
        """Store a CID-addressed trunk payload (an absolute snapshot from the
        canonical-state holder). The bytes land under their CID BEFORE the
        row that names them; the row is the GC root. Idempotent."""
        with self.blobs.hold(payload) as cid, self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO trunk_blobs "
                "(run_id, cid, kind, nbytes, label, stored_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, cid, str(kind), len(payload), str(label or ""),
                 float(now)),
            )
            self._db.commit()
        self._record("trunk_blobs_put")
        return cid

    def trunk_blob_rows(self, run_id: str, kind: str | None = None) -> list[dict]:
        with self._lock:
            if kind is None:
                rows = self._db.execute(
                    "SELECT cid, kind, nbytes, label, stored_at FROM trunk_blobs "
                    "WHERE run_id=? ORDER BY stored_at ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT cid, kind, nbytes, label, stored_at FROM trunk_blobs "
                    "WHERE run_id=? AND kind=? ORDER BY stored_at ASC",
                    (run_id, str(kind)),
                ).fetchall()
        return [
            {"cid": str(r[0]), "kind": str(r[1]), "nbytes": int(r[2]),
             "label": str(r[3]), "stored_at": float(r[4])}
            for r in rows
        ]

    def trunk_names_blob(self, run_id: str, cid: str) -> bool:
        """True when this run's chain names `cid`: an UPDATE delta or a put
        blob. The trunk fetch path serves nothing else."""
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM trunk_records WHERE run_id=? AND delta_cid=? LIMIT 1",
                (run_id, cid),
            ).fetchone()
            if row is None:
                row = self._db.execute(
                    "SELECT 1 FROM trunk_blobs WHERE run_id=? AND cid=? LIMIT 1",
                    (run_id, cid),
                ).fetchone()
        return row is not None

    # ---------------------------------------------- trunk homes (S3) --
    # Index rows for mesh/runtime/backbone/trunk_home.py. Torch-free, small
    # rows only; payloads (packets, version blobs, absolutes, checkpoint
    # payloads) live in the blob store under their CID and are written
    # durable=True by the home BEFORE any of these rows names them.
    _TRUNK_HOME_TABLES = (
        "trunk_envelopes", "trunk_env_cursors", "trunk_packets",
        "trunk_versions", "trunk_heads", "trunk_absolutes",
        "trunk_checkpoints", "trunk_checkpoint_cids", "trunk_leases",
    )
    _TRUNK_GLOBAL_CURSOR = -1

    # -- lease ------------------------------------------------------------
    _TRUNK_LEASE_SQL = ("SELECT holder_id, term, token, granted_at, expires_at, protocol_revision, "
                        "successor_config_sha256 FROM trunk_leases WHERE run_id=?")

    def trunk_lease_load(self, run_id: str) -> dict | None:
        ok, row = self._trunk_ro_row(self._TRUNK_LEASE_SQL, (run_id,))     # sealed request_line only
        if ok:
            return self._trunk_lease_row(row)
        with self._lock:
            return self._trunk_lease_locked(run_id)

    def _trunk_lease_locked(self, run_id: str) -> dict | None:
        return self._trunk_lease_row(self._db.execute(self._TRUNK_LEASE_SQL, (run_id,)).fetchone())

    @staticmethod
    def _trunk_lease_row(row) -> dict | None:
        if row is None:
            return None
        return {
            "holder_id": int(row[0]), "term": int(row[1]), "token": str(row[2]),
            "granted_at": float(row[3]), "expires_at": float(row[4]),
            "protocol_revision": int(row[5]), "successor_config_sha256": str(row[6]),
        }

    def trunk_lease_put(
        self, run_id: str, *, holder_id: int, term: int, token: str, granted_at: float, expires_at: float,
        protocol_revision: int = 0, successor_config_sha256: str = "",
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO trunk_leases (run_id, holder_id, term, token, granted_at, "
                "expires_at, protocol_revision, successor_config_sha256) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, int(holder_id), int(term), str(token), float(granted_at), float(expires_at),
                 int(protocol_revision), str(successor_config_sha256)),
            )
            self._db.commit()

    @staticmethod
    def _trunk_lease_ok(lease: dict | None, holder_id: int, term: int, token: str, now: float) -> bool:
        return (
            lease is not None and int(lease["holder_id"]) == int(holder_id)
            and int(lease["term"]) == int(term) and str(lease["token"]) == str(token)
            and float(lease["expires_at"]) > float(now)
        )

    def trunk_lease_valid(self, run_id: str, holder_id: int, term: int, token: str, now: float) -> bool:
        with self._lock:
            return self._trunk_lease_ok(self._trunk_lease_locked(run_id), holder_id, term, token, now)

    def trunk_lease_release(self, run_id: str, holder_id: int, token: str, now: float) -> bool:
        """The holder gives its lease up (expiry := now): True when (holder,
        token) matched the live lease; the next claimant mints term + 1."""
        with self._lock, self._db:
            cur = self._trunk_lease_locked(run_id)
            if cur is None or int(cur["holder_id"]) != int(holder_id) or str(cur["token"]) != str(token):
                return False
            self._db.execute(
                "UPDATE trunk_leases SET expires_at=? WHERE run_id=?", (float(now), run_id),
            )
            self._db.commit()
        self._record("trunk_lease_released")
        return True

    def _trunk_home_references(self, cid: str) -> bool:
        """Lock held. True when a trunk-home row still names `cid`."""
        for query in (
            "SELECT 1 FROM trunk_packets WHERE cid=? LIMIT 1",
            "SELECT 1 FROM trunk_versions WHERE blob_cid=? AND blob_retained=1 LIMIT 1",
            "SELECT 1 FROM trunk_absolutes WHERE cid=? LIMIT 1",
            "SELECT 1 FROM trunk_checkpoint_cids WHERE cid=? LIMIT 1",
        ):
            if self._db.execute(query, (cid,)).fetchone():
                return True
        return False

    def trunk_home_names_cid(self, run_id: str, cid: str) -> dict | None:
        """{"kind", "fragment_id"} when a trunk-home row of this run names
        `cid` (a retained version blob, an absolute, a checkpoint payload or
        a retained envelope packet); None otherwise. The trunk home serves
        nothing else by CID."""
        with self._lock:
            row = self._db.execute(
                "SELECT fragment_id FROM trunk_versions WHERE run_id=? AND "
                "blob_cid=? AND blob_retained=1 AND committed=1 LIMIT 1",
                (run_id, cid),
            ).fetchone()
            if row is not None:
                return {"kind": "version", "fragment_id": int(row[0])}
            row = self._db.execute(
                "SELECT fragment_id FROM trunk_absolutes WHERE run_id=? AND cid=? LIMIT 1",
                (run_id, cid),
            ).fetchone()
            if row is not None:
                return {"kind": "absolute", "fragment_id": int(row[0])}
            row = self._db.execute(
                "SELECT fragment_id FROM trunk_checkpoint_cids WHERE run_id=? AND cid=? LIMIT 1",
                (run_id, cid),
            ).fetchone()
            if row is not None:
                return {"kind": "checkpoint", "fragment_id": int(row[0])}
            row = self._db.execute(
                "SELECT fragment_id FROM trunk_packets WHERE run_id=? AND cid=? LIMIT 1",
                (run_id, cid),
            ).fetchone()
            if row is not None:
                return {"kind": "packet", "fragment_id": int(row[0])}
        return None

    def trunk_collect_cids(self, cids) -> None:
        """Unlink any of `cids` no index row references (orphans left by a
        refused envelope/publish whose bytes were already put)."""
        with self._lock:
            self._collect_blobs({str(c) for c in cids if c})

    @contextmanager
    def _durable_transaction(self):
        """WAL fsync on the actual write commit, with the store lock held.

        SQLite forbids changing synchronous inside a transaction. Select FULL
        before the first mutation, roll back failures, and restore the exact
        caller policy only after commit/rollback completes.
        """
        if self._db.in_transaction:
            raise RuntimeError("durable transaction must begin before any writes")
        previous = int(self._db.execute("PRAGMA synchronous").fetchone()[0])
        self._db.execute("PRAGMA synchronous=FULL")
        try:
            yield
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise
        finally:
            self._db.execute(f"PRAGMA synchronous={previous}")

    # -- envelopes ---------------------------------------------------------
    def trunk_env_lookup(self, run_id: str, *, offer_id: str = "", fragment_id: int | None = None,
                         version: int | None = None, node_id: int | None = None,
                         incarnation: int | None = None) -> dict | None:
        """The envelope row for an offer id, or for the slot (fragment,
        version, node, incarnation)."""
        if offer_id:
            query = f"SELECT {self._TRUNK_ENV_COLS} FROM trunk_envelopes WHERE run_id=? AND offer_id=?"
            params = (run_id, str(offer_id))
        else:
            query = (f"SELECT {self._TRUNK_ENV_COLS} FROM trunk_envelopes "
                     "WHERE run_id=? AND fragment_id=? AND version=? AND node_id=? AND incarnation=?")
            params = (run_id, int(fragment_id), int(version), int(node_id), int(incarnation))
        ok, row = self._trunk_ro_row(query, params)                        # sealed request_line only
        if not ok:
            with self._lock:
                row = self._db.execute(query, params).fetchone()
        return self._trunk_env_row(row) if row is not None else None

    _TRUNK_ENV_COLS = (
        "fragment_id, seq, version, node_id, incarnation, offer_id, term, "
        "envelope_json, packets_json, nbytes, received_at"
    )

    @staticmethod
    def _trunk_env_row(row) -> dict:
        return {
            "fragment_id": int(row[0]), "seq": int(row[1]), "version": int(row[2]),
            "node_id": int(row[3]), "incarnation": int(row[4]), "offer_id": str(row[5]),
            "term": int(row[6]), "envelope": json.loads(row[7]),
            "packets": json.loads(row[8]), "nbytes": int(row[9]),
            "received_at": float(row[10]),
        }

    def trunk_env_append(
        self, run_id: str, *, fragment_id: int, version: int, node_id: int,
        incarnation: int, offer_id: str, term: int, envelope_json: str,
        packets: list, nbytes: int, now: float,
    ) -> tuple[int, str]:
        """Append ONE envelope at the next per-fragment sequence, atomically
        with its packet GC roots. (seq, "accepted"), or the standing row's
        seq with "duplicate" (same offer id) / "duplicate_version" (the same
        (node, incarnation) already offered this (fragment, version); a new
        incarnation is a new slot). Packet bytes must already be durable
        under their cids."""
        generation = int(json.loads(envelope_json).get('fragment_generation', 0))
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT seq FROM trunk_envelopes WHERE run_id=? AND offer_id=?",
                (run_id, str(offer_id)),
            ).fetchone()
            if row is not None:
                self._record("trunk_env_duplicates")
                return int(row[0]), "duplicate"
            row = self._db.execute(
                "SELECT seq FROM trunk_envelopes WHERE run_id=? AND fragment_id=? "
                "AND version=? AND node_id=? AND incarnation=? AND fragment_generation=?",
                (run_id, int(fragment_id), int(version), int(node_id), int(incarnation), generation),
            ).fetchone()
            if row is not None:
                self._record("trunk_env_duplicate_versions")
                return int(row[0]), "duplicate_version"
            cur = self._db.execute(
                "SELECT next_seq FROM trunk_env_cursors WHERE run_id=? AND fragment_id=?",
                (run_id, self._TRUNK_GLOBAL_CURSOR),
            ).fetchone()
            seq = int(cur[0]) if cur is not None else 1
            try:
                self._db.execute(
                    "INSERT INTO trunk_envelopes (run_id, fragment_id, seq, version, "
                    "node_id, incarnation, offer_id, term, envelope_json, packets_json, "
                    "nbytes, received_at, fragment_generation) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, int(fragment_id), seq, int(version), int(node_id),
                     int(incarnation), str(offer_id), int(term), envelope_json,
                     json.dumps(list(packets), sort_keys=True, separators=(",", ":")),
                     int(nbytes), float(now), generation),
                )
                for pkt in packets:
                    self._db.execute(
                        "INSERT OR IGNORE INTO trunk_packets (run_id, fragment_id, seq, cid) "
                        "VALUES (?,?,?,?)",
                        (run_id, int(fragment_id), seq, str(pkt["cid"])),
                    )
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_env_cursors (run_id, fragment_id, next_seq) "
                    "VALUES (?,?,?)",
                    (run_id, self._TRUNK_GLOBAL_CURSOR, seq + 1),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        self._record("trunk_env_appended")
        self._record("trunk_env_bytes", float(nbytes))
        return seq, "accepted"

    def trunk_env_since(self, run_id: str, fragment_ids, since_seq: int, limit: int = 256) -> list[dict]:
        """Envelope rows of the given fragments with seq > since_seq, in
        GLOBAL seq order (one page a scalar cursor can advance over safely)."""
        frags = sorted({int(f) for f in fragment_ids})
        if not frags:
            return []
        marks = ",".join("?" for _ in frags)
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._TRUNK_ENV_COLS} FROM trunk_envelopes "
                f"WHERE run_id=? AND seq>? AND fragment_id IN ({marks}) ORDER BY seq ASC LIMIT ?",
                (run_id, int(since_seq), *frags, int(limit)),
            ).fetchall()
        return [self._trunk_env_row(r) for r in rows]

    def trunk_env_since_cursors(self, run_id: str, cursors, limit: int = 256) -> list[dict]:
        """One globally ordered page over per-fragment cursors {fragment:
        since_seq}: rows with seq > their own fragment's cursor, ascending
        by seq. Rows the caller already holds never consume the page, so a
        caller that advances each cursor to the last seq it received can
        never livelock behind another fragment's traffic."""
        items = sorted((int(f), int(c)) for f, c in dict(cursors).items())
        if not items:
            return []
        clause = " OR ".join("(fragment_id=? AND seq>?)" for _ in items)
        params: list = [run_id]
        for f, c in items:
            params.extend((f, c))
        params.append(int(limit))
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._TRUNK_ENV_COLS} FROM trunk_envelopes "
                f"WHERE run_id=? AND ({clause}) ORDER BY seq ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._trunk_env_row(r) for r in rows]

    def trunk_env_drop(self, run_id: str, fragment_id: int, seq: int) -> bool:
        """Drop ONE envelope row (its packet bytes are gone for good) so a
        pull can move past it; its remaining packet roots are collected."""
        with self._lock, self._db:
            cids = {
                str(r[0]) for r in self._db.execute(
                    "SELECT cid FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), int(seq)),
                ).fetchall()
            }
            cur = self._db.execute(
                "DELETE FROM trunk_envelopes WHERE run_id=? AND fragment_id=? AND seq=?",
                (run_id, int(fragment_id), int(seq)),
            )
            self._db.execute(
                "DELETE FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                (run_id, int(fragment_id), int(seq)),
            )
            self._db.commit()
            self._collect_blobs(cids)
        dropped = cur.rowcount > 0
        if dropped:
            self._record("trunk_env_dropped")
        return dropped

    def trunk_env_count(self, run_id: str, fragment_id: int) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM trunk_envelopes WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
        return int(row[0])

    _TRUNK_ENV_HELD_DDL = (
        "CREATE TABLE IF NOT EXISTS trunk_env_held ("
        "run_id TEXT NOT NULL, fragment_id INTEGER NOT NULL, seq INTEGER NOT NULL, version INTEGER NOT NULL, "
        "node_id INTEGER NOT NULL, incarnation INTEGER NOT NULL, offer_id TEXT NOT NULL, term INTEGER NOT NULL, "
        "envelope_json TEXT NOT NULL, packets_json TEXT NOT NULL, nbytes INTEGER NOT NULL, received_at REAL NOT NULL, "
        "held_at REAL NOT NULL, PRIMARY KEY (run_id, fragment_id, seq))"
    )

    def _trunk_env_release_held(self, rows) -> set:
        """Delete held offers ``(run_id, fragment_id, seq)`` and their packet roots (index lock held, in a
        transaction); returns the packet blob ids to collect."""
        cids: set = set()
        for run_id, fragment_id, seq in rows:
            cids |= {
                str(r[0]) for r in self._db.execute(
                    "SELECT cid FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), int(seq)),
                ).fetchall()
            }
            self._db.execute("DELETE FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                             (run_id, int(fragment_id), int(seq)))
            self._db.execute("DELETE FROM trunk_env_held WHERE run_id=? AND fragment_id=? AND seq=?",
                             (run_id, int(fragment_id), int(seq)))
        return cids

    def trunk_env_collect_held(self, run_id: str, fragment_id: int, below_version: int, *, now: float,
                               hold_s: float, max_bytes: int) -> dict:
        """Retention under the sealed offer hold: every envelope of the fragment whose version is below
        ``below_version`` LEAVES the offer table at once (the home's pulls, the pending caps and the
        standing-offer lookups no longer see it: exactly as if it had been dropped) and is kept, with its
        packet roots, in ``trunk_env_held`` for ``hold_s`` seconds for the independent checker's copy. Each
        call also releases, over every fragment of the run, the held offers older than ``hold_s`` and then
        the oldest ones until the held bytes are within ``max_bytes``. The table is made here, on first
        use: a store of a run without the sealed key never has it.

        Returns ``{"collected": n, "released": n, "released_over_cap": n, "held": n, "held_bytes": n}``.
        """
        with self._lock, self._db:
            self._db.execute(self._TRUNK_ENV_HELD_DDL)
            moved = self._db.execute(
                "INSERT OR REPLACE INTO trunk_env_held (run_id, fragment_id, seq, version, node_id, incarnation, "
                "offer_id, term, envelope_json, packets_json, nbytes, received_at, held_at) "
                "SELECT run_id, fragment_id, seq, version, node_id, incarnation, offer_id, term, envelope_json, "
                "packets_json, nbytes, received_at, ? FROM trunk_envelopes "
                "WHERE run_id=? AND fragment_id=? AND version<?",
                (float(now), run_id, int(fragment_id), int(below_version)),
            ).rowcount
            if moved:
                self._db.execute("DELETE FROM trunk_envelopes WHERE run_id=? AND fragment_id=? AND version<?",
                                 (run_id, int(fragment_id), int(below_version)))
            aged = self._db.execute(
                "SELECT run_id, fragment_id, seq FROM trunk_env_held WHERE run_id=? AND held_at<=?",
                (run_id, float(now) - float(hold_s)),
            ).fetchall()
            cids = self._trunk_env_release_held(aged)
            over = []
            total = int(self._db.execute("SELECT COALESCE(SUM(nbytes),0) FROM trunk_env_held WHERE run_id=?",
                                         (run_id,)).fetchone()[0])
            if total > int(max_bytes):
                for r in self._db.execute(
                        "SELECT run_id, fragment_id, seq, nbytes FROM trunk_env_held WHERE run_id=? "
                        "ORDER BY held_at ASC, seq ASC", (run_id,)).fetchall():
                    if total <= int(max_bytes):
                        break
                    over.append((r[0], r[1], r[2]))
                    total -= int(r[3])
                cids |= self._trunk_env_release_held(over)
            held = int(self._db.execute("SELECT COUNT(*) FROM trunk_env_held WHERE run_id=?", (run_id,)).fetchone()[0])
            self._db.commit()
            self._collect_blobs(cids)
        if moved:
            self._record("trunk_env_collected", float(moved))
            self._record("trunk_env_held", float(moved))
        if aged:
            self._record("trunk_env_hold_released", float(len(aged)))
        if over:
            self._record("trunk_env_hold_released_over_cap", float(len(over)))
        return {"collected": int(moved or 0), "released": len(aged), "released_over_cap": len(over),
                "held": held, "held_bytes": total}

    def trunk_env_collect(self, run_id: str, fragment_id: int, below_version: int) -> int:
        """Retention: drop every envelope of the fragment whose version is
        below `below_version` (the syncer's checkpoint covers them), with
        its packet roots; unreferenced packet blobs are unlinked. Returns
        the number of envelopes dropped."""
        with self._lock, self._db:
            seqs = [
                int(r[0]) for r in self._db.execute(
                    "SELECT seq FROM trunk_envelopes WHERE run_id=? AND fragment_id=? "
                    "AND version<?",
                    (run_id, int(fragment_id), int(below_version)),
                ).fetchall()
            ]
            if not seqs:
                return 0
            cids: set = set()
            for seq in seqs:
                cids |= {
                    str(r[0]) for r in self._db.execute(
                        "SELECT cid FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                        (run_id, int(fragment_id), seq),
                    ).fetchall()
                }
                self._db.execute(
                    "DELETE FROM trunk_packets WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), seq),
                )
                self._db.execute(
                    "DELETE FROM trunk_envelopes WHERE run_id=? AND fragment_id=? AND seq=?",
                    (run_id, int(fragment_id), seq),
                )
            self._db.commit()
            self._collect_blobs(cids)
        self._record("trunk_env_collected", float(len(seqs)))
        return len(seqs)

    # -- heads --------------------------------------------------------------
    def trunk_public_head(self, run_id: str, fragment_id: int) -> tuple[dict | None, dict | None]:
        """Committed advisory head + lease identity from ONE WAL snapshot.

        Only public polling uses this path. Mutation/lease fencing continues
        through trunk_head/current_term and the locked transaction helpers.
        A singleton LEFT JOIN preserves a lease even before the first head.
        """
        query = (
            "SELECT h.version,h.digest,h.term,h.retain_until,h.updated_at,h.sealed,"
            "l.term,l.protocol_revision,l.successor_config_sha256 "
            "FROM (SELECT 1) AS singleton "
            "LEFT JOIN trunk_heads h ON h.run_id=? AND h.fragment_id=? "
            "LEFT JOIN trunk_leases l ON l.run_id=?"
        )
        params = (run_id, int(fragment_id), run_id)
        ok, row = self._ro_fetchone(query, params)
        if not ok:
            with self._lock:
                row = self._db.execute(query, params).fetchone()
        head = None if row[0] is None else {
            "version": int(row[0]), "digest": str(row[1]), "term": int(row[2]),
            "retain_until": int(row[3]), "updated_at": float(row[4]), "sealed": bool(row[5]),
        }
        lease = None if row[6] is None else {
            "term": int(row[6]), "protocol_revision": int(row[7]),
            "successor_config_sha256": str(row[8]),
        }
        return head, lease

    def trunk_public_version_state(self, run_id: str, fragment_id: int, version: int) -> dict:
        """Durable response/reconciliation snapshot, never a mutation fence.

        A durable staged row is reported as uncommitted. SQLite transactions
        still in flight are invisible, and version/head/lease cannot straddle
        different commits because this is one SELECT statement.
        """
        query = (
            "SELECT v.committed,v.record_hash,v.term,v.blob_cid,"
            "h.version,h.digest,h.sealed,h.term,l.term "
            "FROM (SELECT 1) AS singleton "
            "LEFT JOIN trunk_versions v ON v.run_id=? AND v.fragment_id=? AND v.version=? "
            "LEFT JOIN trunk_heads h ON h.run_id=? AND h.fragment_id=? "
            "LEFT JOIN trunk_leases l ON l.run_id=?"
        )
        params = (run_id, int(fragment_id), int(version), run_id, int(fragment_id), run_id)
        ok, row = self._ro_fetchone(query, params)
        if not ok:
            with self._lock:
                row = self._db.execute(query, params).fetchone()
        return {
            "outcome": "absent" if row[0] is None else ("committed" if row[0] else "uncommitted"),
            "record_hash": str(row[1]) if row[1] is not None else "",
            "term": int(row[2]) if row[2] is not None else 0,
            "blob_cid": str(row[3] or ""),
            "head_version": int(row[4]) if row[4] is not None else 0,
            "head_digest": str(row[5]) if row[5] is not None else "",
            "sealed": bool(row[6]) if row[6] is not None else False,
            "head_term": int(row[7]) if row[7] is not None else 0,
            "lease_term": int(row[8]) if row[8] is not None else 0,
        }

    def trunk_public_versions_since(
        self, run_id: str, fragment_id: int, since_version: int, limit: int = 512,
    ) -> list[dict]:
        """Public committed-only history; never used to decide a mutation."""
        query = (
            f"SELECT {self._TRUNK_VER_COLS} FROM trunk_versions "
            "WHERE run_id=? AND fragment_id=? AND version>? AND committed=1 "
            "ORDER BY version ASC LIMIT ?"
        )
        params = (run_id, int(fragment_id), int(since_version), int(limit))
        ok, rows = self._ro_fetchall(query, params)
        if not ok:
            with self._lock:
                rows = self._db.execute(query, params).fetchall()
        return [self._trunk_ver_row(row) for row in rows]

    # Sealed relay_tier_policy.request_line (mesh.control.request_line), set by the relay: the three
    # single-row reads of the trunk offer intake and of the mirrors (the head, the lease, an envelope
    # lookup) use the store's pooled read-only connections (``_ro_fetchone``, as the mailbox fence
    # loaders do) instead of a turn in the line of ``_lock``. False: every read takes the lock, as before.
    trunk_ro_reads = False

    def _trunk_ro_row(self, query: str, params: tuple):
        """(ok, row) from a read-only connection, or (False, None) for "read under the lock": the key is
        not sealed, the pool has no connection, or THIS thread holds the store's lock (a read inside the
        thread's own open transaction must see its uncommitted rows, which another connection does not)."""
        if not self.trunk_ro_reads or self._lock._is_owned():
            return False, None
        return self._ro_fetchone(query, params)

    _TRUNK_HEAD_SQL = ("SELECT version, digest, term, retain_until, updated_at, sealed FROM trunk_heads "
                       "WHERE run_id=? AND fragment_id=?")

    @staticmethod
    def _trunk_head_row(row) -> dict | None:
        if row is None:
            return None
        return {
            "version": int(row[0]), "digest": str(row[1]), "term": int(row[2]),
            "retain_until": int(row[3]), "updated_at": float(row[4]), "sealed": bool(row[5]),
        }

    def trunk_head(self, run_id: str, fragment_id: int) -> dict | None:
        ok, row = self._trunk_ro_row(self._TRUNK_HEAD_SQL, (run_id, int(fragment_id)))
        if ok:
            return self._trunk_head_row(row)
        with self._lock:
            return self._trunk_head_locked(run_id, int(fragment_id))

    def _trunk_head_locked(self, run_id: str, fragment_id: int) -> dict | None:
        return self._trunk_head_row(self._db.execute(self._TRUNK_HEAD_SQL, (run_id, int(fragment_id))).fetchone())

    def trunk_heads(self, run_id: str) -> dict:
        with self._lock:
            rows = self._db.execute(
                "SELECT fragment_id, version, digest, term, retain_until, updated_at, sealed "
                "FROM trunk_heads WHERE run_id=? ORDER BY fragment_id",
                (run_id,),
            ).fetchall()
        return {
            int(r[0]): {
                "version": int(r[1]), "digest": str(r[2]), "term": int(r[3]),
                "retain_until": int(r[4]), "updated_at": float(r[5]), "sealed": bool(r[6]),
            }
            for r in rows
        }

    def trunk_head_genesis(self, run_id: str, fragment_id: int, digest: str, now: float) -> str:
        """Register the genesis digest (version 0) of a fragment: creates the
        version-0 head row or fills its digest; a fragment with a published
        version keeps its head untouched. Returns the digest in force."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT version, digest FROM trunk_heads WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO trunk_heads (run_id, fragment_id, version, digest, term, "
                    "retain_until, sealed, updated_at) VALUES (?,?,?,?,?,?,0,?)",
                    (run_id, int(fragment_id), 0, str(digest), 0, 0, float(now)),
                )
                self._db.commit()
                return str(digest)
            if int(row[0]) == 0 and str(row[1]) != str(digest):
                self._db.execute(
                    "UPDATE trunk_heads SET digest=?, updated_at=? WHERE run_id=? AND fragment_id=?",
                    (str(digest), float(now), run_id, int(fragment_id)),
                )
                self._db.commit()
                return str(digest)
            return str(row[1]) if int(row[0]) == 0 else ""

    def trunk_head_retain(self, run_id: str, fragment_id: int, retain_until: int, now: float) -> int:
        """Advance retain_until (monotone); a fragment without a head row
        yet gets the genesis row (version 0, digest ''). Returns the value
        now in force."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT version, digest, term, retain_until FROM trunk_heads "
                "WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
            if row is None:
                value = max(0, int(retain_until))
                self._db.execute(
                    "INSERT INTO trunk_heads (run_id, fragment_id, version, digest, term, "
                    "retain_until, sealed, updated_at) VALUES (?,?,?,?,?,?,0,?)",
                    (run_id, int(fragment_id), 0, "", 0, value, float(now)),
                )
            else:
                value = max(int(row[3]), int(retain_until))
                self._db.execute(
                    "UPDATE trunk_heads SET retain_until=?, updated_at=? "
                    "WHERE run_id=? AND fragment_id=?",
                    (value, float(now), run_id, int(fragment_id)),
                )
            self._db.commit()
        return value

    def trunk_bind_home_map(self, run_id: str, run_epoch: int, digest: str) -> None:
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT digest FROM trunk_home_maps WHERE run_id=? AND run_epoch=?",
                (run_id, run_epoch)).fetchone()
            if row is not None and row[0] != digest:
                raise ValueError("trunk home map changed within run epoch")
            if digest and row is None:
                self._db.execute("INSERT INTO trunk_home_maps VALUES (?,?,?)", (run_id, run_epoch, digest))
                self._db.commit()

    # -- versions -----------------------------------------------------------
    _TRUNK_VER_COLS = (
        "fragment_id, version, term, kind, digest, prev_digest, blob_cid, blob_bytes, "
        "blob_retained, record_json, record_hash, committed, appended_at"
    )

    @staticmethod
    def _trunk_ver_row(row) -> dict:
        return {
            "fragment_id": int(row[0]), "version": int(row[1]), "term": int(row[2]),
            "kind": str(row[3]), "digest": str(row[4]), "prev_digest": str(row[5]),
            "blob_cid": str(row[6] or ""), "blob_bytes": int(row[7]),
            "blob_retained": bool(row[8]), "record_json": str(row[9]),
            "record_hash": str(row[10]), "committed": bool(row[11]),
            "appended_at": float(row[12]),
        }

    def trunk_version_row(self, run_id: str, fragment_id: int, version: int) -> dict | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {self._TRUNK_VER_COLS} FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version=?",
                (run_id, int(fragment_id), int(version)),
            ).fetchone()
        return self._trunk_ver_row(row) if row is not None else None

    TRUNK_STAMP_WINDOW = 202   # 201 committed-version gaps per fragment

    def _trunk_stamp(self, run_id: str, fragment_id: int, version: int, appended_at: float) -> None:
        """Called with ``self._lock`` HELD (commit/install): the warm read below also runs under
        it, so a commit can neither slip between the warm query and the populate nor be
        appended twice (review r2 N2); a version not above the deque's last is ignored."""
        with self._trunk_stamps_lock:
            key = (run_id, int(fragment_id))
            cached = self._trunk_stamps.get(key)
            if cached is None:
                return   # not warmed: the first reader loads the history (this row included) from the DB
            if cached and int(version) <= cached[-1][0]:
                return
            cached.append((int(version), float(appended_at)))

    def trunk_recent_stamps(self, run_id: str, fragment_id: int) -> list[tuple[int, float]]:
        """The last TRUNK_STAMP_WINDOW committed (version, appended_at) pairs of a
        fragment, ascending, from the write-time cache: one DB read per
        (run, fragment) to warm it, never a scan on the Health path."""
        from collections import deque
        key = (run_id, int(fragment_id))
        with self._trunk_stamps_lock:
            cached = self._trunk_stamps.get(key)
            if cached is not None:
                return list(cached)
        with self._lock:   # writers append under this lock: the warm query + populate are atomic against them
            rows = self._db.execute(
                "SELECT version, appended_at FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND committed=1 ORDER BY version DESC LIMIT ?",
                (run_id, int(fragment_id), int(self.TRUNK_STAMP_WINDOW)),
            ).fetchall()
            with self._trunk_stamps_lock:
                cached = self._trunk_stamps.get(key)
                if cached is None:
                    cached = self._trunk_stamps[key] = deque(
                        ((int(v), float(t)) for v, t in reversed(rows)), maxlen=self.TRUNK_STAMP_WINDOW)
                return list(cached)

    def trunk_versions_since(
        self, run_id: str, fragment_id: int, since_version: int, limit: int = 512,
        *, committed_only: bool = True,
    ) -> list[dict]:
        """Version rows with version > since_version, ascending; committed
        rows only unless asked otherwise (an uncommitted row is INVISIBLE to
        every reader: it is the half of a publish that never finished)."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._TRUNK_VER_COLS} FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version>? "
                + ("AND committed=1 " if committed_only else "")
                + "ORDER BY version ASC LIMIT ?",
                (run_id, int(fragment_id), int(since_version), int(limit)),
            ).fetchall()
        return [self._trunk_ver_row(r) for r in rows]

    def trunk_version_stage(
        self, run_id: str, fragment_id: int, version: int, *, term: int, kind: str,
        digest: str, prev_digest: str, blob_cid: str, blob_bytes: int,
        record_json: str, record_hash: str, now: float,
    ) -> str:
        """Commit-order step (2): the record row, fsync'd, UNCOMMITTED. An
        uncommitted row at the same version (a publish that crashed before
        step 3) is replaced; a COMMITTED row is never touched: "duplicate"
        when it carries the same record hash, "version_conflict" otherwise.
        Returns "staged" | "duplicate" | "version_conflict"."""
        with self._lock:
            row = self._db.execute(
                "SELECT committed, record_hash FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version=?",
                (run_id, int(fragment_id), int(version)),
            ).fetchone()
            if row is not None and int(row[0]):
                return "duplicate" if str(row[1]) == str(record_hash) else "version_conflict"
            with self._durable_transaction():
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_versions (run_id, fragment_id, version, "
                    "term, kind, digest, prev_digest, blob_cid, blob_bytes, blob_retained, "
                    "record_json, record_hash, committed, appended_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,1,?,?,0,?)",
                    (run_id, int(fragment_id), int(version), int(term), str(kind),
                     str(digest), str(prev_digest), str(blob_cid or ""), int(blob_bytes),
                     record_json, str(record_hash), float(now)),
                )
        self._record("trunk_versions_staged")
        return "staged"

    def trunk_version_commit(
        self, run_id: str, fragment_id: int, version: int, *, digest: str, term: int, now: float,
        record_hash: str | None = None, prev_digest: str | None = None,
        lease: tuple | None = None, seal: bool = False,
    ) -> str:
        """Commit-order step (3): committed flag + head swap (+ the sealed
        flag for a FINAL record) in ONE durable transaction, as a
        compare-and-swap on (fragment, prev_version = version - 1,
        prev_digest, term) AND -- when ``lease`` = (holder_id, term, token)
        is given -- on the exact unexpired lease, read in the SAME
        transaction: "committed" when it flipped; "duplicate" when the row
        was already committed with this hash / digest; "record_missing",
        "record_mismatch", "version_gap", "prev_digest_mismatch",
        "stale_term", "sealed", "lease_lost" -- nothing changes on a refusal."""
        with self._lock:
            row = self._db.execute(
                "SELECT digest, record_hash, committed, term FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version=?",
                (run_id, int(fragment_id), int(version)),
            ).fetchone()
            if row is None:
                return "record_missing"
            same = str(row[0]) == str(digest) and (record_hash is None or str(row[1]) == str(record_hash))
            if int(row[2]):
                return "duplicate" if same else "version_conflict"
            if not same:
                return "record_mismatch"
            head = self._db.execute(
                "SELECT version, retain_until, digest, term, sealed FROM trunk_heads "
                "WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
            head_version = int(head[0]) if head is not None else 0
            if head is not None and int(head[4]):
                return "sealed"
            if int(version) != head_version + 1:
                return "version_gap"
            if (
                prev_digest is not None and head is not None and head_version > 0
                and str(head[2]) != str(prev_digest)
            ):
                return "prev_digest_mismatch"
            if head is not None and int(row[3]) < int(head[3]):
                return "stale_term"
            if lease is not None:
                holder_id, lease_term, token = lease
                current = self._trunk_lease_locked(run_id)
                if (
                    not self._trunk_lease_ok(current, holder_id, lease_term, token, now)
                    or int(term) != int(lease_term) or int(row[3]) != int(lease_term)
                ):
                    self._record("trunk_commit_lease_lost")
                    return "lease_lost"
            retain = int(head[1]) if head is not None else 0
            with self._durable_transaction():
                self._db.execute(
                    "UPDATE trunk_versions SET committed=1 "
                    "WHERE run_id=? AND fragment_id=? AND version=?",
                    (run_id, int(fragment_id), int(version)),
                )
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_heads (run_id, fragment_id, version, digest, "
                    "term, retain_until, sealed, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, int(fragment_id), int(version), str(digest), int(term), retain,
                     1 if seal else 0, float(now)),
                )
            self._trunk_stamp(run_id, int(fragment_id), int(version), float(now))
        self._record("trunk_versions_committed")
        if seal:
            self._record("trunk_fragments_sealed")
        return "committed"

    def trunk_version_install(
        self, run_id: str, fragment_id: int, version: int, *, term: int, kind: str,
        digest: str, prev_digest: str, blob_cid: str, blob_bytes: int,
        record_json: str, record_hash: str, now: float, seal: bool = False,
    ) -> str:
        """Mirror install of a record the HOME already committed: row +
        head advance in one transaction, only at head+1 with a matching
        prev_digest ("installed" | "duplicate" | "version_gap" |
        "prev_digest_mismatch" | "sealed" | "version_conflict")."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT committed, record_hash FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version=?",
                (run_id, int(fragment_id), int(version)),
            ).fetchone()
            if row is not None and int(row[0]):
                return "duplicate" if str(row[1]) == str(record_hash) else "version_conflict"
            head = self._db.execute(
                "SELECT version, digest, retain_until, sealed FROM trunk_heads "
                "WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
            head_version = int(head[0]) if head is not None else 0
            if head is not None and int(head[3]):
                return "sealed"
            if int(version) != head_version + 1:
                return "version_gap"
            if head is not None and int(head[0]) > 0 and str(head[1]) != str(prev_digest):
                return "prev_digest_mismatch"
            retain = int(head[2]) if head is not None else 0
            try:
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_versions (run_id, fragment_id, version, "
                    "term, kind, digest, prev_digest, blob_cid, blob_bytes, blob_retained, "
                    "record_json, record_hash, committed, appended_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,1,?,?,1,?)",
                    (run_id, int(fragment_id), int(version), int(term), str(kind),
                     str(digest), str(prev_digest), str(blob_cid or ""), int(blob_bytes),
                     record_json, str(record_hash), float(now)),
                )
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_heads (run_id, fragment_id, version, digest, "
                    "term, retain_until, sealed, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, int(fragment_id), int(version), str(digest), int(term), retain,
                     1 if seal else 0, float(now)),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            self._trunk_stamp(run_id, int(fragment_id), int(version), float(now))
        self._record("trunk_versions_mirrored")
        return "installed"

    def trunk_mirror_reset(self, run_id: str, fragment_id: int) -> int:
        """A MIRROR's rebuild: drop the fragment's version rows, head and
        absolutes (blobs collected) so the next sync re-pulls the home's
        chain from genesis. Never called at a home."""
        with self._lock, self._db:
            cids = {
                str(r[0]) for r in self._db.execute(
                    "SELECT blob_cid FROM trunk_versions WHERE run_id=? AND fragment_id=? "
                    "AND blob_cid != ''",
                    (run_id, int(fragment_id)),
                ).fetchall()
            }
            cids |= {
                str(r[0]) for r in self._db.execute(
                    "SELECT cid FROM trunk_absolutes WHERE run_id=? AND fragment_id=?",
                    (run_id, int(fragment_id)),
                ).fetchall()
            }
            n = self._db.execute(
                "SELECT COUNT(*) FROM trunk_versions WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()[0]
            for table in ("trunk_versions", "trunk_heads", "trunk_absolutes"):
                self._db.execute(
                    f"DELETE FROM {table} WHERE run_id=? AND fragment_id=?", (run_id, int(fragment_id)),
                )
            self._db.commit()
            self._collect_blobs(cids)
        with self._trunk_stamps_lock:
            self._trunk_stamps.pop((run_id, int(fragment_id)), None)
        self._record("trunk_mirror_resets")
        return int(n)

    def trunk_version_evict_blobs(self, run_id: str, fragment_id: int, keep: int, *,
                                  not_past_absolute: bool = False) -> int:
        """KEEP_BLOBS retention: the bytes of committed UPDATE versions older
        than head - keep are released (rows stay: the record history is
        small and a learner that finds no blob hydrates from an absolute).
        Returns the number of blobs released.

        ``not_past_absolute`` (a mirroring relay's release, sealed
        relay_mirror_evict): nothing above the newest absolute THIS relay
        holds is released, whatever ``keep`` says. A joiner builds the head
        from an absolute and every blob after it; with ``keep`` below the
        absolute cadence, or with the home's absolutes not arriving here,
        every relay released blobs no absolute covered yet and a join could
        not complete (for good, once the fragment was sealed). A relay that
        holds no absolute releases nothing (the genesis is version 0)."""
        with self._lock, self._db:
            head = self._db.execute(
                "SELECT version FROM trunk_heads WHERE run_id=? AND fragment_id=?",
                (run_id, int(fragment_id)),
            ).fetchone()
            if head is None:
                return 0
            cutoff = int(head[0]) - max(0, int(keep))
            if not_past_absolute:
                newest_abs = self._db.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM trunk_absolutes WHERE run_id=? AND fragment_id=?",
                    (run_id, int(fragment_id)),
                ).fetchone()
                cutoff = min(cutoff, int(newest_abs[0]))
                if int(newest_abs[0]) < int(head[0]) - max(0, int(keep)):
                    self._record("trunk_version_evict_held_for_absolute")
            rows = self._db.execute(
                "SELECT version, blob_cid FROM trunk_versions WHERE run_id=? AND fragment_id=? "
                "AND version<=? AND blob_retained=1 AND blob_cid != ''",
                (run_id, int(fragment_id), cutoff),
            ).fetchall()
            if not rows:
                return 0
            self._db.execute(
                "UPDATE trunk_versions SET blob_retained=0 WHERE run_id=? AND fragment_id=? "
                "AND version<=? AND blob_retained=1",
                (run_id, int(fragment_id), cutoff),
            )
            self._db.commit()
            self._collect_blobs({str(r[1]) for r in rows})
        self._record("trunk_version_blobs_evicted", float(len(rows)))
        return len(rows)

    # -- absolutes ----------------------------------------------------------
    def trunk_absolute_put(
        self, run_id: str, fragment_id: int, version: int, *, digest: str, cid: str,
        term: int, nbytes: int, now: float,
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO trunk_absolutes (run_id, fragment_id, version, digest, "
                "cid, term, nbytes, stored_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, int(fragment_id), int(version), str(digest), str(cid), int(term),
                 int(nbytes), float(now)),
            )
            self._db.commit()
        self._record("trunk_absolutes_put")

    def trunk_absolute_newest(self, run_id: str, fragment_id: int, max_version: int | None = None) -> dict | None:
        """The newest absolute at or below `max_version` (None = newest)."""
        with self._lock:
            if max_version is None:
                row = self._db.execute(
                    "SELECT version, digest, cid, term, nbytes, stored_at FROM trunk_absolutes "
                    "WHERE run_id=? AND fragment_id=? ORDER BY version DESC LIMIT 1",
                    (run_id, int(fragment_id)),
                ).fetchone()
            else:
                row = self._db.execute(
                    "SELECT version, digest, cid, term, nbytes, stored_at FROM trunk_absolutes "
                    "WHERE run_id=? AND fragment_id=? AND version<=? ORDER BY version DESC LIMIT 1",
                    (run_id, int(fragment_id), int(max_version)),
                ).fetchone()
        if row is None:
            return None
        return {
            "version": int(row[0]), "digest": str(row[1]), "cid": str(row[2]),
            "term": int(row[3]), "nbytes": int(row[4]), "stored_at": float(row[5]),
        }

    def trunk_absolute_evict(self, run_id: str, fragment_id: int, keep: int) -> int:
        """Keep the newest `keep` absolutes of the fragment; release the
        rest -- except, on a SEALED fragment, the newest absolute at or
        below the FINAL version, which is retained forever."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT version, cid FROM trunk_absolutes WHERE run_id=? AND fragment_id=? "
                "ORDER BY version DESC",
                (run_id, int(fragment_id)),
            ).fetchall()
            victims = rows[max(1, int(keep)):]
            head = self._trunk_head_locked(run_id, int(fragment_id))
            if head is not None and head["sealed"]:
                final = [r for r in rows if int(r[0]) <= int(head["version"])]
                if final:
                    victims = [r for r in victims if r != final[0]]
            if not victims:
                return 0
            for version, _cid in victims:
                self._db.execute(
                    "DELETE FROM trunk_absolutes WHERE run_id=? AND fragment_id=? AND version=?",
                    (run_id, int(fragment_id), int(version)),
                )
            self._db.commit()
            self._collect_blobs({str(c) for _v, c in victims})
        self._record("trunk_absolutes_evicted", float(len(victims)))
        return len(victims)

    # -- checkpoints --------------------------------------------------------
    def trunk_checkpoint_put(
        self, run_id: str, fragment_id: int, version: int, *, term: int,
        checkpoint_json: str, payloads: list, now: float, replicas: int = 0,
        content_auth: str = "",
    ) -> None:
        """payloads: [{name, cid, nbytes}] already durable under their cids.
        ``content_auth`` is the writing home's signed statement over this row
        and its payload ids, stored as given. A copy of the SAME row that
        arrives without one keeps the statement already stored; a different
        row at the same version never inherits it."""
        payloads_json = json.dumps(list(payloads), sort_keys=True, separators=(",", ":"))
        content_auth = str(content_auth or "")
        with self._lock, self._db:
            try:
                if not content_auth:
                    prior = self._db.execute(
                        "SELECT checkpoint_json, payloads_json, content_auth FROM trunk_checkpoints "
                        "WHERE run_id=? AND fragment_id=? AND version=?",
                        (run_id, int(fragment_id), int(version)),
                    ).fetchone()
                    if prior is not None and prior[0] == checkpoint_json and prior[1] == payloads_json:
                        content_auth = str(prior[2] or "")
                self._db.execute(
                    "INSERT OR REPLACE INTO trunk_checkpoints (run_id, fragment_id, version, "
                    "term, checkpoint_json, payloads_json, replicas, stored_at, content_auth) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (run_id, int(fragment_id), int(version), int(term), checkpoint_json,
                     payloads_json, int(replicas), float(now), content_auth),
                )
                for item in payloads:
                    self._db.execute(
                        "INSERT OR IGNORE INTO trunk_checkpoint_cids (run_id, fragment_id, "
                        "version, cid) VALUES (?,?,?,?)",
                        (run_id, int(fragment_id), int(version), str(item["cid"])),
                    )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        self._record("trunk_checkpoints_put")

    _TRUNK_CKPT_COLS = "version, term, checkpoint_json, payloads_json, stored_at, replicas, content_auth"

    @staticmethod
    def _trunk_ckpt_row(row) -> dict:
        return {
            "version": int(row[0]), "term": int(row[1]),
            "checkpoint": json.loads(row[2]), "payloads": json.loads(row[3]),
            "stored_at": float(row[4]), "replicas": int(row[5]),
            "content_auth": str(row[6] or ""),
        }

    def trunk_checkpoint_get(self, run_id: str, fragment_id: int, version: int | None = None) -> dict | None:
        """The checkpoint row at `version` (None = newest)."""
        with self._lock:
            if version is None:
                row = self._db.execute(
                    f"SELECT {self._TRUNK_CKPT_COLS} FROM trunk_checkpoints "
                    "WHERE run_id=? AND fragment_id=? ORDER BY version DESC LIMIT 1",
                    (run_id, int(fragment_id)),
                ).fetchone()
            else:
                row = self._db.execute(
                    f"SELECT {self._TRUNK_CKPT_COLS} FROM trunk_checkpoints "
                    "WHERE run_id=? AND fragment_id=? AND version=?",
                    (run_id, int(fragment_id), int(version)),
                ).fetchone()
        return self._trunk_ckpt_row(row) if row is not None else None

    def trunk_checkpoint_set_replicas(self, run_id: str, fragment_id: int, version: int, replicas: int) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE trunk_checkpoints SET replicas=? WHERE run_id=? AND fragment_id=? AND version=?",
                (int(replicas), run_id, int(fragment_id), int(version)),
            )
            self._db.commit()

    def trunk_checkpoint_newest_replicated(self, run_id: str, fragment_id: int, min_replicas: int) -> dict | None:
        """The newest checkpoint of the fragment acknowledged by at least
        `min_replicas` peers: the retention ceiling."""
        with self._lock:
            row = self._db.execute(
                f"SELECT {self._TRUNK_CKPT_COLS} FROM trunk_checkpoints "
                "WHERE run_id=? AND fragment_id=? AND replicas>=? ORDER BY version DESC LIMIT 1",
                (run_id, int(fragment_id), int(min_replicas)),
            ).fetchone()
        return self._trunk_ckpt_row(row) if row is not None else None

    def trunk_checkpoint_evict(self, run_id: str, fragment_id: int, keep: int) -> int:
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT version FROM trunk_checkpoints WHERE run_id=? AND fragment_id=? "
                "ORDER BY version DESC",
                (run_id, int(fragment_id)),
            ).fetchall()
            victims = [int(r[0]) for r in rows[max(1, int(keep)):]]
            if not victims:
                return 0
            cids: set = set()
            for version in victims:
                cids |= {
                    str(r[0]) for r in self._db.execute(
                        "SELECT cid FROM trunk_checkpoint_cids WHERE run_id=? AND "
                        "fragment_id=? AND version=?",
                        (run_id, int(fragment_id), version),
                    ).fetchall()
                }
                self._db.execute(
                    "DELETE FROM trunk_checkpoint_cids WHERE run_id=? AND fragment_id=? "
                    "AND version=?",
                    (run_id, int(fragment_id), version),
                )
                self._db.execute(
                    "DELETE FROM trunk_checkpoints WHERE run_id=? AND fragment_id=? AND version=?",
                    (run_id, int(fragment_id), version),
                )
            self._db.commit()
            self._collect_blobs(cids)
        self._record("trunk_checkpoints_evicted", float(len(victims)))
        return len(victims)

    def size_bytes(self) -> int:
        total = self.blobs.size_bytes()
        for base in (self.path, self.evl_path, self.mail_path):
            for suffix in ("", "-wal", "-shm"):
                try:
                    total += os.path.getsize(base + suffix)
                except OSError:
                    pass
        return total

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        # A0 tap lifecycle (review A0 #15): orderly store shutdown drains
        # and seals the tap (idempotent; a wedged writer is abandoned at
        # the deadline, leaving a recoverable .open segment). Outside the
        # index lock -- the tap must never couple to serving locks.
        # Drain the mailbox coalescer FIRST: rows accepted before this
        # point commit (or their callers fail) and their tap notifications
        # fire while the tap is still open; nothing enqueued after it is
        # accepted, so the writer never touches a closed connection.
        try:
            self._mail_writer_shutdown()
        except Exception:  # noqa: BLE001 - never block shutdown
            logger.exception("mailbox writer shutdown failed")
        tap = self.journal_tap
        if tap is not None:
            try:
                tap.close()
            except Exception:  # noqa: BLE001 - observe-only, fail open
                logger.exception("journal tap close failed (ignored)")
        deferred = getattr(self, "_evl_collect_deferred", None)
        if deferred:
            try:
                with self._lock:
                    self._collect_blobs(set(deferred))
                deferred.clear()
            except Exception:  # noqa: BLE001 - never block shutdown
                logger.exception("deferred blob collection at close failed")
        if self._mail_writer is not None and self._mail_writer.is_alive():
            raise RuntimeError("mailbox writer still active; refusing to close its database")
        with self._blob_collect_lock:
            self._blob_collect_closed = True
            collector = self._blob_collect_thread
        if collector is not None:
            self.drain_blob_collection()
            self._blob_collect_queue.put(None)
            collector.join()
        if self._blob_ref_db is not None:
            self._blob_ref_db.close()
        with self._mail_lock:
            self._mail_db.close()
        self._closed = True
        # Retire idle readers now; an in-flight reader owns its connection
        # until _ro_release, which closes it after seeing this flag.
        with self._ro_create_lock:
            self._ro_closed = True
            while True:
                try:
                    conn = self._ro_pool.get_nowait()
                except queue.Empty:
                    break
                conn.close()
                self._ro_created = max(0, self._ro_created - 1)
        with self._lock:
            self._db.close()
        with self._evl_lock:
            self._evl_db.close()
