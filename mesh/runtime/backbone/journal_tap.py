"""A0 passive journal tap: an observe-only tee of committed backbone state.

STATELESS_FLEET.md §7 "A0" (dual-GO 2026-09-01, review r3 N6/N8 + review r3
R2/R7, review A0 code review #1-#5): the live serving/commit paths stay
BYTE-IDENTICAL in behavior. The tap can only observe; any tap failure
DROPS data and pages — it never blocks, never raises into a caller,
never touches the serving process.

Producer contract (review A0 #1)
-------------------------------
``notify_*`` — the ONLY code that runs on serving threads — is lock-free,
filesystem-free, log-free and bounded-time:

  - the queue is a bounded ``collections.deque(maxlen=N)`` of small
    descriptors (append is thread-safe and non-blocking in CPython);
    overflow evicts the OLDEST descriptor with a counter bump — no
    exception, no lock, no wait;
  - ADMISSION IS COUNT-BASED ONLY on the CSRDA/round/catalog lanes
    (review final B1): the deque maxlen is the single HARD bound, and it
    is exact under the GIL — a wait-free append, never a compound
    read-modify-write on shared counters. The retained-payload BYTE
    ceiling on those lanes is guaranteed STRUCTURALLY, not by counters:
    an inline payload may never exceed
    ``MESH_JOURNAL_TAP_MAX_DESC_BYTES``, so pinned payload memory is
    <= maxlen x that cap BY CONSTRUCTION (``structural_ceiling_bytes``);
  - THE MAIL LANE IS THE ONE EXCEPTION (A0 flip item 3b): ordinary
    expert state mails are multi-MiB, so the 64 KiB structural inline
    cap sent them to writer-side cid fetch where the ACK race turned
    real coverage into MISS holes. Mail admission therefore runs an
    ACCURATE pinned-byte budget under a SHORT MUTEX (``_mail_lock``):
    payloads up to ``MESH_JOURNAL_TAP_MAIL_MAX_BYTES`` (default 96 MiB —
    Review r3 tracked residual: production ``state_batch`` frames measured
    48/64 MiB, over the old 32 MiB cap, and the cid-fetch fallback is
    the MISS-on-ACK race this lane exists to avoid) ride inline while
    ``MESH_JOURNAL_TAP_MAIL_BUDGET_MB`` (default 768, sized to the
    raised cap: >= 8 max-size frames in flight) of payload bytes are
    pinned; over-budget mail is DROPPED with an
    explicit counter (``budget_dropped``) — never converted into a
    deferred cid fetch whose MISS would masquerade as coverage. The
    lock is legal HERE AND ONLY HERE because ``put_mail`` runs on gRPC
    handler threads, NOT the csrda commit thread; ``notify_round`` (the
    commit-thread hook) never touches the lock and keeps the wait-free
    count-based path bit-for-bit. A payload above the mail cap still
    falls back to writer cid fetch — exactly the old mail path,
    MISS-on-race if the ACK deletes the blob first — counted distinctly
    (``oversize_cid_fallback``);
  - the kill switch is an in-memory bool. The WRITER thread polls the
    disable FILE every few seconds and flips the flag; producers read a
    plain attribute and never stat anything;
  - byte counters (``_bytes_enq``/``_bytes_done`` and the per-lane
    stats) are plain int increments, racy by design and TELEMETRY ONLY:
    lost increments under concurrency are acceptable because NO
    admission or drop decision ever reads them. ALL logging and paging
    happens on the writer/watchdog threads;
  - descriptor construction does no filesystem lookups: mail descriptors
    carry the payload BYTES already in memory at the hook (copy-before-
    ACK for real — an ACK deleting the blob later cannot un-capture
    them) whenever the bytes fit the per-descriptor cap; round
    descriptors carry the authoritative CID captured at the commit site.

Writer thread
-------------
A daemon WRITER pops descriptors and appends length-prefixed, typed,
blake2b-8-checksummed records to segment files under
``MESH_JOURNAL_TAP_DIR``. Round payloads are fetched by their captured
cid through the lock-free blob read path and validated: fetched length
must equal the declared length and the content must hash to the cid
(a TTL sweep swapping the row to the empty marker blob yields a MISS
with a reason, never a valid-looking DATA record — review A0 #4b).
State-fanout mail (N identical per-recipient copies) is deduplicated
writer-side by content id: each artifact is journaled ONCE and the
extra recipients are recorded as counters (review A0 #5b). The writer
also maintains an in-memory expert catalog shadow (key → version,
checksum, writer_term, assignment_revision, membership_epoch) parsed
from state frames with the store's existing torn-proof manifest reader,
promoted under the expert applier's authority ordering — membership
epoch equal-pin, (writer_term, assignment_revision) lexicographic
no-regress, then version/checksum — with the manifest codec id checked
against the known-good set (A0 flip item 6; the full nested-decode
opt-out stays), persisted periodically as CATALOG records labeled
``shadow: true`` (review A0 #5c), and per-lane/per-kind byte histograms
in the stats line (#5d — the telemetry that sizes A1).

Segment identity + crash-tail recovery (review final B3)
-------------------------------------------------------
Segment names carry the SOURCE-RELAY identity:
``seg__{relay}__{generation}__{lane}__{seq}__{firstkey}.seg`` with
``relay`` from ``MESH_JOURNAL_TAP_RELAY_ID`` (default: the hostname), so
two relays forwarding into the SAME tracker ingest dir can never collide
or overwrite each other. At startup the tap RECOVERS ``.seg.open`` crash
tails instead of skipping past them: the complete checksummed record
prefix is sealed into a real ``.seg`` (truncate + fsync + rename) and
the torn suffix is discarded; a tail with no complete records seals to
an EMPTY segment so its sequence number stays claimed on disk and at the
tracker (never reused). Recovered records forward like any sealed
segment.

Sequence high-water survives forwarder deletion (A0 flip item 3a): the
forwarder DELETES forwarded segments, so a directory scan alone can
restart sequence numbering at zero after a relay restart — colliding at
the tracker ingest dirs with the already-shipped segments of the same
(relay, generation, lane). The tap therefore persists a tiny fsynced
high-water file per stream (``seq__{relay}__{generation}__{lane}.hw``,
tmp+fsync+rename, updated at EVERY seal including crash-tail recovery
seals) and ``_next_seq`` resumes from
``max(directory scan, high-water file + 1)``. The ``.hw`` suffix keeps
the file invisible to the forwarder's ``*.seg``-only selection.

Isolation (review A0 #3)
-----------------------
The tap directory must live on a DIFFERENT filesystem (st_dev) than the
serving store; same-device is allowed only with
``MESH_JOURNAL_TAP_ALLOW_SAME_DEV=1`` (tests). A tiny WATCHDOG thread
(no filesystem access at all) monitors the writer's heartbeat and flips
the kill flag + pages if the writer stalls — a hung tap mount degrades
to tee-off, never to producer impact or unbounded queue growth.

KNOWN A0 LIMITATION: the writer runs as a THREAD of the relay process,
not a separate process/cgroup, so it still shares CPU/GIL/RAM/fds with
serving. That residual coupling is mitigated by the non-blocking
producer contract above plus the watchdog; full process isolation is an
A1 item. Off-relay forwarding of sealed segments is a SEPARATE process
(``mesh/runtime/backbone/journal_forward.py`` via
``ops/a0/journal_forward.sh``), never this thread.

TREE LANE (Track B, 2026-09-02): production tree planes ride the
backbone relay, not the px gossip mesh -- ``BackboneCollective``
(mesh/runtime/backbone/client.py:661, "drop-in replacement for
TreeCollective in every tree plane") submits every plane fragment as a
relay-committed ``merge="mean"`` round keyed
``{plane}{round_ns}-f{fragment}r{round}`` (px/tree_plane.py:637; the
namespace is ``-<launch generation>`` under round-namespace v2,
c_sweep:30431), so the committed RESULT bytes every trainer decodes
(``_from_wire``, client.py:52) ARE relay-side and pass through the
same post-publication ``notify_round`` hook as csrda (server.py
``_try_commit``, the last success action). The earlier "coverage gap"
note described the px-gossip transport, which production does not use.
``notify_round`` classifies a tree-plane key (``parse_tree_round_key``)
into lane ``"tree"``; the writer journals its validated payload as an
``RTYPE_TREE_RESULT`` record whose header carries the apply identity
(plane, namespace, fragment, round, the relay's result dtype,
committed weight and contributor count), and a tree key's tombstone /
poison / expiry lands as a lane-``"tree"`` TERMINAL with the same
identity fields -- so the tracker skips exactly the rounds the fleet
skips. Segments captured BEFORE a tree-capable relay deploy hold the
same bytes under lane ``"round"`` (no dtype/contributor identity); the
daemon routes those by key as a labeled legacy path.

Env contract
------------
  MESH_JOURNAL_TAP              master gate, default 0. Checked at the
                                HOOK sites only: unset means zero tap
                                objects, zero new threads, zero new work.
  MESH_JOURNAL_TAP_DIR          segment directory (dedicated volume).
                                REQUIRED; refuses the serving store's
                                directory tree AND (without the
                                same-dev override) its device.
  MESH_JOURNAL_TAP_ALLOW_SAME_DEV  "1" skips the st_dev check (tests).
  MESH_JOURNAL_TAP_QUEUE_DESCS  default 4096. THE hard admission bound
                                (the deque maxlen): descriptor count,
                                exact and wait-free under the GIL.
  MESH_JOURNAL_TAP_MAX_DESC_BYTES  default 65536. Per-descriptor INLINE
                                payload cap enforced at enqueue on the
                                count-based lanes; larger payloads ride
                                WITHOUT bytes and the writer fetches
                                them by cid (MISS-on-race). Structural
                                retained-payload ceiling = QUEUE_DESCS
                                x this cap (256 MiB at the defaults).
                                The MAIL lane uses the pair below
                                instead (item 3b).
  MESH_JOURNAL_TAP_MAIL_MAX_BYTES  default 100663296 (96 MiB; raised
                                from 32 MiB per Review r3 — measured
                                state_batch frames of 48/64 MiB were
                                falling to the MISS-on-race cid path).
                                MAIL-lane per-descriptor inline payload
                                cap: an ordinary expert state frame
                                rides inline (copy-before-ACK holds),
                                larger falls back to writer cid fetch
                                (``oversize_cid_fallback``).
  MESH_JOURNAL_TAP_MAIL_BUDGET_MB  default 768 (sized with the 96 MiB
                                cap: >= 8 max-size frames pinned).
                                MAIL-lane pinned-bytes budget, enforced
                                ACCURATELY under the mail mutex;
                                admission past it DROPS the mail with
                                the ``budget_dropped`` counter (never a
                                deferred MISS).
  MESH_JOURNAL_TAP_RELAY_ID     source-relay component of segment names
                                (default: hostname). MUST differ across
                                relays sharing a tracker ingest dir.
  MESH_JOURNAL_TAP_SEGMENT_MB   default 512. Seal a segment at size.
  MESH_JOURNAL_TAP_SEGMENT_S    default 600. Seal a segment at age.
  MESH_JOURNAL_TAP_STALL_S      default 30. Writer-heartbeat age at
                                which the watchdog flips the kill flag.
  MESH_JOURNAL_TAP_CATALOG_S    default 300. Catalog persist cadence.
  MESH_JOURNAL_TAP_DISABLE      kill-switch FILE PATH, polled by the
                                WRITER (never producers). Default
                                ``<MESH_JOURNAL_TAP_DIR>/DISABLE``.

``maybe_create`` (the only constructor the hooks use) never raises: any
misconfiguration or startup failure logs one line and returns None.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import dataclasses
import hashlib
import json
import logging
import os
import re
import socket
import struct
import threading
import time
from collections import OrderedDict, deque

from mesh.runtime.backbone.store import (
    _ARTIFACT_HEADER,
    _ARTIFACT_MAGIC,
    BlobStore,
    CorruptBlob,
    keyframe_head_fields_from_frame,
)

logger = logging.getLogger(__name__)

RTYPE_DATA = 1
RTYPE_MISS = 2
# Round terminalization events: kind in {"terminal", "poison", "expired"}
# (review A0 #5a). Payload is empty; the header carries kind + reason.
RTYPE_TERMINAL = 3
# Periodic expert-catalog-shadow snapshot (review A0 #5c). Payload is a
# JSON object {wire_key: {version, checksum, writer_term,
# assignment_revision, source_step, kind}}.
RTYPE_CATALOG = 4
# Tree-plane committed RESULT (Track B): the relay-merged mean wire bytes
# of one ``{plane}{ns}-f{F}r{R}`` round, journaled from the same
# post-publication commit hook as csrda. Header: {lane: "tree", run, key,
# plane, ns, fragment, round, kind: "committed", dtype, weight,
# contributors, declared_nbytes, cid, enq_ts, ts}. Payload: the exact
# bytes every trainer decodes through client._from_wire.
RTYPE_TREE_RESULT = 5
# Owner-assignment revision change (C6, adoption drill): ONE small
# record emitted at the authority's real PENDING->ACTIVE flip
# (server.ActivateAssignment, post-commit — the terminal-notify
# pattern). Payload is empty; the header carries {lane: "assignment",
# run, revision, digest}. The tracker daemon performs a deliberate
# labeled cut on it: finalize roots at the old revision, advance the
# csrda applier's RootIdentity assignment_revision, continue (no state
# discard — csrda/tree state is revision-independent; the expert lane
# already fences per-slot via manifest (term, revision) pairs).
RTYPE_ASSIGNMENT = 6

_VERSION = 1
# body = version(1) + rtype(1) + hlen(4) + header + plen(8) + payload + sum(8)
_FIXED_BODY = 1 + 1 + 4 + 8 + 8
_MAX_BODY = 1 << 31  # corruption guard for the reader's length prefix
# A descriptor's queue cost is its declared payload size with a floor, so
# a flood of tiny notifies is still byte-bounded too.
_MIN_DESC_COST = 1024
_PAGE_INTERVAL_S = 60.0

_SAFE_RE = re.compile(r"[^A-Za-z0-9.-]")

_TERMINAL_KINDS = ("terminal", "poison", "expired")
# A5: expert STATE mail kinds deduped by (run_id, cid) at notify time --
# one journal record per publication however many mailbox rows the
# fan-out writes. Evidence and every other kind are never deduped.
_MAIL_DEDUP_KINDS = frozenset({"state", "state_batch", "state_keyframe"})


def _safe(fragment: str) -> str:
    """Filename-safe name component. '_' is the field separator, so it is
    substituted along with everything else outside [A-Za-z0-9.-]."""
    return _SAFE_RE.sub("-", str(fragment))[:80] or "-"


# Tree-plane round key law (px/tree_plane.py:637 and :1338):
#   f"{self.name}{self._round_ns}-f{fragment_id}r{round_id}"
# with ``name`` a family-plan name ([A-Za-z0-9_], never a dash) and
# ``_round_ns`` either empty or "-<namespace>" (v2: "-<launch hex id>";
# legacy: "-g<start_step>[-<launch>]" -- MAY contain dashes, hence the
# non-greedy middle). csrda keys end in "f<F>b<B>" (b, not r), gdn2c
# gathers are "rda-gather-..." with a bare "-r<N>" tail and the QB plane
# keys "{name}{ns}-r{round}" (no "-f<F>") -- none can match; the prefix
# refusal below is belt-and-braces for future lanes.
_TREE_KEY_RE = re.compile(
    r"(?P<plane>[A-Za-z][A-Za-z0-9_]*)(?P<ns>-.+?)?-f(?P<fragment>\d+)r(?P<round>\d+)"
)
_NON_TREE_KEY_PREFIXES = ("csrda", "rda-gather", "qb_", "rap_")


def parse_tree_round_key(round_key) -> dict | None:
    """{plane, ns, fragment, round} for a tree-plane round key, else None.

    The ONE classifier for "is this committed round a tree-plane RESULT"
    -- the tap's producer hook, its writer, and the tracker daemon all
    dispatch through it. ``ns`` is the namespace WITHOUT its leading dash
    ("" when the plane was constructed with no namespace). Bounded-time:
    one anchored regex over a short key, legal on the commit thread."""
    key = str(round_key or "")
    if not key or key.startswith(_NON_TREE_KEY_PREFIXES):
        return None
    match = _TREE_KEY_RE.fullmatch(key)
    if match is None:
        return None
    ns = match.group("ns") or ""
    return {
        "plane": match.group("plane"),
        "ns": ns[1:] if ns else "",
        "fragment": int(match.group("fragment")),
        "round": int(match.group("round")),
    }


def _round_lane(round_key: str) -> str:
    """Lane of a committed/terminalized round key: csrda | tree | round."""
    if round_key.startswith("csrda"):
        return "csrda"
    if parse_tree_round_key(round_key) is not None:
        return "tree"
    return "round"


def encode_record(rtype: int, header: dict, payload: bytes) -> bytes:
    """Length-prefixed, typed, blake2b-8-checksummed record."""
    hjson = json.dumps(
        header, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    body = (
        struct.pack("<BBI", _VERSION, int(rtype), len(hjson))
        + hjson
        + struct.pack("<Q", len(payload))
        + payload
    )
    body += hashlib.blake2b(body, digest_size=8).digest()
    return struct.pack("<I", len(body)) + body


def _iter_records(data: bytes):
    """Yield (rtype, header, payload, end_offset) for every complete,
    checksum-valid record in ``data``, stopping at the first incomplete
    or checksum-failing record (the torn tail a crash leaves)."""
    offset = 0
    while True:
        if offset + 4 > len(data):
            return
        (body_len,) = struct.unpack_from("<I", data, offset)
        if body_len < _FIXED_BODY + 2 or body_len > _MAX_BODY:
            return
        if offset + 4 + body_len > len(data):
            return  # torn tail: the prefix promises more bytes than exist
        body = data[offset + 4 : offset + 4 + body_len]
        if hashlib.blake2b(body[:-8], digest_size=8).digest() != body[-8:]:
            return  # checksum failure: treat as torn from here on
        version, rtype, hlen = struct.unpack_from("<BBI", body, 0)
        pos = 6
        if version != _VERSION or pos + hlen + 8 + 8 > body_len:
            return
        header = json.loads(body[pos : pos + hlen].decode("utf-8"))
        pos += hlen
        (plen,) = struct.unpack_from("<Q", body, pos)
        pos += 8
        if pos + plen + 8 != body_len:
            return
        offset += 4 + body_len
        yield int(rtype), header, body[pos : pos + plen], offset


def read_segment(path: str) -> list:
    """Recover [(rtype, header, payload), ...] from a segment file.

    Reads sealed segments and torn ``.open`` segments alike: parsing
    stops at the first incomplete or checksum-failing record (the torn
    tail a crash leaves), returning every complete record before it.
    Record types unknown to this reader (e.g. the reserved
    ``RTYPE_TREE_RESULT``) are returned, not rejected — forward
    compatibility is the caller's dispatch problem.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    return [
        (rtype, header, payload)
        for rtype, header, payload, _end in _iter_records(data)
    ]


def read_segment_verified(path: str) -> tuple[list, int]:
    """``([(rtype, header, payload), ...], torn_bytes)`` for a segment.

    Complete-consumption support (Review r3 A0 flip 2): ``read_segment``
    stops silently at the first incomplete/checksum-failing record, so a
    corrupt record MID-segment turns the valid prefix into what looks
    like the whole segment. ``torn_bytes`` is the count of bytes past
    the longest complete-record prefix; for a SEALED ``.seg`` it must be
    0 (seals and crash-tail recovery both truncate to the complete
    prefix), so nonzero means post-seal corruption and the caller must
    HOLD its cursor rather than ingest a partial prefix as decided
    history. Raises OSError like any read.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    records = []
    end = 0
    for rtype, header, payload, rec_end in _iter_records(data):
        records.append((rtype, header, payload))
        end = rec_end
    return records, len(data) - end


def complete_prefix_len(data: bytes) -> int:
    """Byte length of the longest prefix of ``data`` made entirely of
    complete, checksum-valid records — the seal point for crash-tail
    recovery (review final B3a). Everything past it is torn suffix."""
    end = 0
    for _rtype, _header, _payload, rec_end in _iter_records(data):
        end = rec_end
    return end


def tap_segments(tap_dir: str, *, include_open: bool = True) -> list:
    """Sorted absolute paths of the segments in a tap directory."""
    names = []
    for name in os.listdir(tap_dir):
        if name.endswith(".seg") or (
            include_open and name.endswith(".seg.open")
        ):
            names.append(os.path.join(tap_dir, name))
    return sorted(names)


def parse_segment_name(path: str) -> dict | None:
    """(relay, generation, lane, seq, first_key) from a segment file
    name: ``seg__{relay}__{generation}__{lane}__{seq}__{firstkey}.seg``
    (review final B3b — the relay component makes names globally unique
    across source relays sharing one tracker ingest dir). Names without
    the relay component (pre-identity format) return None."""
    name = os.path.basename(path)
    if name.endswith(".open"):
        name = name[: -len(".open")]
    if not (name.startswith("seg__") and name.endswith(".seg")):
        return None
    parts = name[len("seg__") : -len(".seg")].split("__")
    if len(parts) != 5 or not parts[3].isdigit():
        return None
    return {
        "relay": parts[0],
        "generation": parts[1],
        "lane": parts[2],
        "seq": int(parts[3]),
        "first_key": parts[4],
    }


def default_relay_id() -> str:
    """Source-relay identity for segment names: env
    ``MESH_JOURNAL_TAP_RELAY_ID`` or the hostname, filename-safe."""
    relay = os.environ.get("MESH_JOURNAL_TAP_RELAY_ID", "").strip()
    if not relay:
        try:
            relay = socket.gethostname()
        except OSError:
            relay = ""
    return _safe(relay or "relay")


# The known-good expert state codec set (A0 flip item 6): the ONE codec
# the live receiver admits (mesh/model/federated_relora_async.py:2671
# "unsupported federated ReLoRA state codec") and the tracker-side
# expert applier fences (mesh/tracker/expert_applier.py _CODEC). A
# literal, not an import — the tap must not pull the model runtime. This
# is the CHEAP manifest-header check only; the full nested trainer-codec
# decode opt-out (verify_nested_decode=False) stays: the writer thread
# never pays per-keyframe decode.
_CATALOG_CODECS = frozenset({"federated-relora-state-v2"})


def _manifest_shadow_fields(frame: bytes) -> tuple[int, str]:
    """(assignment_revision, codec) from a serialized ExpertStateArtifact.

    The store's ``keyframe_head_fields_from_frame`` (the validated head
    reader) does not lift these fields; this supplemental read shares its
    envelope structs and is writer-thread-only. Returns (0, "") on any
    parse trouble — the codec gate then excludes the frame."""
    try:
        magic, manifest_len = _ARTIFACT_HEADER.unpack_from(bytes(frame))
        if magic != _ARTIFACT_MAGIC:
            return 0, ""
        start = _ARTIFACT_HEADER.size
        manifest = json.loads(frame[start : start + int(manifest_len)])
        return (
            int(manifest.get("assignment_revision", 0)),
            str(manifest.get("codec", "")),
        )
    except Exception:  # noqa: BLE001 - shadow telemetry only
        return 0, ""


@dataclasses.dataclass(slots=True)
class _Desc:
    lane: str
    run_id: str
    key: str
    cid: str | None
    nbytes: int
    kind: str = ""
    enq_ts: float = 0.0
    # Mail payload bytes captured AT the hook (copy-before-ACK). A bytes
    # object is immutable, so this is a reference, not a copy. An inline
    # payload NEVER exceeds max_desc_bytes (B1: oversize falls back to
    # writer-side cid fetch), so pinned payload memory is structurally
    # bounded by maxlen x max_desc_bytes.
    payload: bytes | None = None
    event: str = "data"  # "data" | "terminal" | "assignment"
    reason: str = ""
    # "assignment" events only: the newly ACTIVE record's revision.
    revision: int = -1
    # Committed-round result identity captured at the commit site (Track
    # B, tree lane): the relay's result dtype label (the encoding every
    # fetcher decodes by), the committed weight and contributor count.
    # "" / -1 = not supplied (legacy callers, terminals).
    dtype: str = ""
    weight: float = -1.0
    contributors: int = -1

    @property
    def cost(self) -> int:
        return max(int(self.nbytes), _MIN_DESC_COST)

    def plane_label(self) -> str:
        """Plane name for per-plane counters (writer thread only)."""
        parsed = parse_tree_round_key(self.key)
        return parsed["plane"] if parsed else "unknown"


@dataclasses.dataclass(slots=True)
class _Segment:
    handle: object
    open_path: str
    final_path: str
    opened_ts: float
    run_id: str = ""
    lane: str = ""
    seq: int = -1
    nbytes: int = 0
    records: int = 0


def maybe_create(store):
    """Build the process tap from env, or None. NEVER raises: the A0
    contract is that tap trouble drops data and pages — it must not be
    able to fail a relay launch or a live commit."""
    try:
        tap_dir = os.environ.get("MESH_JOURNAL_TAP_DIR", "").strip()
        if not tap_dir:
            logger.error(
                "journal tap requested (MESH_JOURNAL_TAP=1) but "
                "MESH_JOURNAL_TAP_DIR is unset; tap stays OFF"
            )
            return None
        return JournalTap(tap_dir, store.path, store.blobs.root)
    except Exception as exc:  # noqa: BLE001 - observe-only, fail open
        logger.error("journal tap failed to start (%s); tap stays OFF", exc)
        return None


class JournalTap:
    """Bounded lock-free queue + writer thread + watchdog appending
    checksummed segments.

    Owned by the relay process; every public entry point is non-raising
    and non-blocking. Construct via ``maybe_create`` in production.
    """

    # Test observability: hooks-off runs must never bump this.
    created_instances = 0

    def __init__(
        self,
        tap_dir: str,
        serving_db_path: str,
        serving_blob_root: str,
        *,
        max_desc_bytes: int | None = None,
        mail_max_bytes: int | None = None,
        mail_budget_bytes: int | None = None,
        queue_descs: int | None = None,
        relay_id: str | None = None,
        segment_bytes: int | None = None,
        segment_s: float | None = None,
        disable_path: str | None = None,
        allow_same_dev: bool | None = None,
        stall_s: float | None = None,
        tick_s: float = 0.05,
        disable_poll_s: float = 2.0,
        watchdog_tick_s: float = 0.25,
        stats_interval_s: float = 60.0,
        catalog_interval_s: float | None = None,
    ) -> None:
        tap_real = os.path.realpath(os.path.abspath(tap_dir))
        serving_dirs = (
            os.path.dirname(os.path.abspath(serving_db_path)),
            serving_blob_root,
        )
        for serving in serving_dirs:
            serving_real = os.path.realpath(os.path.abspath(serving))
            if (
                tap_real == serving_real
                or tap_real.startswith(serving_real + os.sep)
                or serving_real.startswith(tap_real + os.sep)
            ):
                # The whole point of the tap volume is that journal IO
                # and journal ENOSPC can never touch the serving store.
                raise ValueError(
                    f"MESH_JOURNAL_TAP_DIR {tap_dir!r} overlaps the "
                    f"serving store path {serving!r}; the tap requires a "
                    "dedicated volume"
                )
        if allow_same_dev is None:
            allow_same_dev = (
                os.environ.get("MESH_JOURNAL_TAP_ALLOW_SAME_DEV", "") == "1"
            )
        if not allow_same_dev:
            # Volume isolation (review A0 #3a): journal ENOSPC / IO
            # pressure must be physically incapable of starving serving.
            tap_dev = os.stat(self._existing_ancestor(tap_real)).st_dev
            for serving in serving_dirs:
                probe = self._existing_ancestor(
                    os.path.realpath(os.path.abspath(serving))
                )
                if os.stat(probe).st_dev == tap_dev:
                    raise ValueError(
                        f"MESH_JOURNAL_TAP_DIR {tap_dir!r} is on the same "
                        f"filesystem (st_dev) as serving path {serving!r}; "
                        "the tap requires a dedicated volume (set "
                        "MESH_JOURNAL_TAP_ALLOW_SAME_DEV=1 to override, "
                        "tests only)"
                    )
        os.makedirs(tap_dir, exist_ok=True)

        def _env_f(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, "") or default)
            except ValueError:
                return default

        self.tap_dir = tap_real
        self._db_path = os.path.abspath(serving_db_path)
        self._blob_reader = BlobStore(serving_blob_root)
        self.relay_id = (
            _safe(str(relay_id)) if relay_id else default_relay_id()
        )
        self.queue_descs = int(
            queue_descs
            if queue_descs is not None
            else _env_f("MESH_JOURNAL_TAP_QUEUE_DESCS", 4096.0)
        )
        self.max_desc_bytes = int(
            max_desc_bytes
            if max_desc_bytes is not None
            else _env_f("MESH_JOURNAL_TAP_MAX_DESC_BYTES", 65536.0)
        )
        # B1: the byte ceiling is STRUCTURAL — count bound x inline cap —
        # never a racy-counter comparison. Telemetry only below. (Mail is
        # the budgeted exception, item 3b.)
        self.structural_ceiling_bytes = (
            self.queue_descs * self.max_desc_bytes
        )
        # Item 3b: MAIL-lane accurate pinned-byte budget. put_mail runs on
        # gRPC handler threads, NOT the csrda commit thread, so a SHORT
        # mutex is acceptable there — and ONLY there. notify_round (the
        # commit-thread hook) never touches _mail_lock.
        # Defaults raised per Review r3 tracked residual: state_batch
        # frames measured 48/64 MiB in production exceeded the old
        # 32 MiB inline cap and fell back to the MISS-on-ACK-race cid
        # path; 96 MiB covers them with headroom, and the pinned budget
        # scales to 768 MiB so >= 8 max-size frames ride concurrently.
        self.mail_max_bytes = int(
            mail_max_bytes
            if mail_max_bytes is not None
            else _env_f(
                "MESH_JOURNAL_TAP_MAIL_MAX_BYTES", float(96 * 1024 * 1024)
            )
        )
        self.mail_budget_bytes = int(
            mail_budget_bytes
            if mail_budget_bytes is not None
            else _env_f("MESH_JOURNAL_TAP_MAIL_BUDGET_MB", 768.0)
            * 1024 * 1024
        )
        self._mail_lock = threading.Lock()
        # A5 (EXPERT_VERSION_LOG.md §2): notify-time dedupe of expert
        # STATE mail by (run_id, cid). The mailbox fan-out hands the tap
        # one put_mail per destination row (25 copies of every artifact on
        # 51f4; the forwarder fell 54 min behind); the tracker applies
        # frames idempotently, so ONE record per publication suffices.
        # Separate from the writer-thread `_dedup` catalog map: this one
        # is consulted on gRPC handler threads under its own short lock,
        # before any descriptor is built or any byte pinned.
        self._mail_seen: OrderedDict = OrderedDict()   # (run, cid) -> True
        self._mail_seen_lock = threading.Lock()
        self._mail_seen_cap = 262144
        self._mail_dedup_enabled = (
            os.environ.get("MESH_JOURNAL_TAP_MAIL_DEDUP", "1") != "0"
        )
        # Bytes of mail payload currently pinned by queued descriptors.
        # Exact at admission (mutex) and at writer release; a descriptor
        # evicted by the deque maxlen leaks its pinned count until the
        # writer next observes an EMPTY queue and heals the counter to
        # zero (conservative in between: over-counting can only cause
        # extra budget drops, never a budget breach).
        self._mail_pinned = 0
        self.segment_bytes = int(
            segment_bytes
            if segment_bytes is not None
            else _env_f("MESH_JOURNAL_TAP_SEGMENT_MB", 512.0) * 1024 * 1024
        )
        self.segment_s = float(
            segment_s
            if segment_s is not None
            else _env_f("MESH_JOURNAL_TAP_SEGMENT_S", 600.0)
        )
        self.stall_s = float(
            stall_s
            if stall_s is not None
            else _env_f("MESH_JOURNAL_TAP_STALL_S", 30.0)
        )
        self.catalog_interval_s = float(
            catalog_interval_s
            if catalog_interval_s is not None
            else _env_f("MESH_JOURNAL_TAP_CATALOG_S", 300.0)
        )
        self.disable_path = (
            disable_path
            if disable_path is not None
            else os.environ.get("MESH_JOURNAL_TAP_DISABLE", "").strip()
            or os.path.join(tap_real, "DISABLE")
        )
        self._tick_s = float(tick_s)
        self._disable_poll_s = float(disable_poll_s)
        self._watchdog_tick_s = float(watchdog_tick_s)
        self.stats_interval_s = float(stats_interval_s)

        # ----- producer-visible state: plain attributes, NO locks -----
        # Kill switch (in-memory): producers read these bools only. The
        # WRITER polls the disable file; the WATCHDOG flips `_stalled`.
        # Startup state may consult the fs once — __init__ is not a
        # producer path.
        self._disabled = os.path.exists(self.disable_path)
        self._stalled = False
        self._closing = False
        self._queue: deque = deque(maxlen=self.queue_descs)
        # Monotonic byte counters: producers add to _bytes_enq, the
        # writer adds to _bytes_done; pending = enq - done. TELEMETRY
        # ONLY (B1): lost increments under races are acceptable because
        # nothing reads these for admission — the hard bound is the
        # deque maxlen and the ceiling is structural. The writer
        # re-zeros the pair when it observes an empty queue, healing
        # drift from maxlen evictions it never processed.
        self._bytes_enq = 0
        self._bytes_done = 0
        # Plain-int counters per lane (racy by design, telemetry-grade).
        self.counters: dict = {
            lane: {} for lane in ("mail", "csrda", "tree", "round", "catalog")
        }
        self.paged = False
        self._last_page_ts = 0.0
        self._last_stats_ts = time.monotonic()
        self._last_stats_snap: dict = {}

        # ----- writer-thread-only state -----
        self._segments: dict = {}
        self._seq: dict = {}
        self._last_disable_poll = 0.0
        self._dedup: OrderedDict = OrderedDict()  # (run, kind, cid) -> count
        self._dedup_cap = 1024
        self._catalog: dict = {}          # run_id -> {wire_key: head dict}
        self._catalog_dirty: set = set()
        self._last_catalog_ts = time.monotonic()
        self._close_deadline = float("inf")

        # ----- watchdog-shared state -----
        self._writer_heartbeat = time.monotonic()
        self._watch_stop = threading.Event()
        self._last_drop_totals = 0
        self._closed = False

        # B3a: seal crash tails BEFORE any thread starts — recovered
        # records become forwardable and their seqs stay claimed.
        self._recover_open_tails()

        JournalTap.created_instances += 1
        self._writer = _mesh_threads.Thread(
            target=self._writer_loop, name="journal-tap", daemon=True
        )
        self._writer.start()
        self._watchdog = _mesh_threads.Thread(
            target=self._watchdog_loop, name="journal-tap-watchdog",
            daemon=True,
        )
        self._watchdog.start()
        logger.info(
            "journal tap ON dir=%s relay=%s queue=%dd x %dB inline cap "
            "(structural ceiling %dB) segment=%dB/%.0fs stall=%.0fs "
            "disable=%s",
            self.tap_dir, self.relay_id, self.queue_descs,
            self.max_desc_bytes, self.structural_ceiling_bytes,
            self.segment_bytes, self.segment_s, self.stall_s,
            self.disable_path,
        )

    @staticmethod
    def _existing_ancestor(path: str) -> str:
        probe = path
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        return probe or os.sep

    def _recover_open_tails(self) -> None:
        """Crash-tail recovery (review final B3a): every ``.seg.open``
        left by a dead incarnation is SEALED into a real ``.seg``
        holding its complete checksummed record prefix — truncate to
        the seal point, fsync, atomic rename — and the torn suffix is
        discarded. A tail with NO complete records seals to an EMPTY
        segment rather than being unlinked, so its sequence number
        stays claimed on disk and at the tracker (the forwarder ships
        the empty file; a reader sees zero records). Never raises: a
        file that cannot be recovered is left as ``.open`` (which the
        forwarder ignores) and logged. Startup-only — runs before the
        writer thread exists, so no live handle races it."""
        try:
            names = sorted(os.listdir(self.tap_dir))
        except OSError:
            return
        for name in names:
            if not name.endswith(".seg.open"):
                continue
            open_path = os.path.join(self.tap_dir, name)
            final_path = open_path[: -len(".open")]
            try:
                with open(open_path, "rb") as handle:
                    data = handle.read()
                keep = complete_prefix_len(data)
                records = sum(1 for _ in _iter_records(data))
                if keep < len(data):
                    with open(open_path, "r+b") as handle:
                        handle.truncate(keep)
                        handle.flush()
                        os.fsync(handle.fileno())
                # Item 3a + Review r3 A0 flip 3: a recovery seal claims
                # the tail's sequence in the durable high-water BEFORE
                # publishing — the forwarder may delete the sealed file
                # at any moment after the rename. A failed high-water
                # write refuses publication (left as .open, paged,
                # retried at the next restart).
                meta = parse_segment_name(final_path)
                if meta is not None and meta["relay"] == self.relay_id:
                    if not self._persist_seq_highwater(
                        meta["generation"], meta["lane"], int(meta["seq"])
                    ):
                        self._page(
                            "crash-tail recovery refused to publish "
                            f"{name} (high-water write failed); left .open"
                        )
                        continue
                os.replace(open_path, final_path)
                logger.warning(
                    "journal tap recovered crash tail %s: sealed %d "
                    "record(s) (%dB), discarded %dB torn suffix",
                    name, records, keep, len(data) - keep,
                )
            except OSError as exc:
                logger.warning(
                    "journal tap could not recover crash tail %s (%r); "
                    "left as .open", name, exc,
                )

    # ----------------------------------------------- seq high-water (3a) --
    def _highwater_path(self, run_id: str, lane: str) -> str:
        """Durable per-(relay, run, lane) sequence high-water file. The
        ``.hw`` suffix keeps it invisible to the forwarder (``*.seg``
        only) and to ``tap_segments``."""
        return os.path.join(
            self.tap_dir,
            f"seq__{self.relay_id}__{_safe(run_id)}__{_safe(lane)}.hw",
        )

    def _read_seq_highwater(self, run_id: str, lane: str) -> int:
        """Highest sequence ever SEALED for the stream, or -1. Never
        raises (writer/startup threads only)."""
        try:
            with open(self._highwater_path(run_id, lane), "r",
                      encoding="ascii") as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return -1

    def _persist_seq_highwater(self, run_id: str, lane: str, seq: int) -> bool:
        """Item 3a: record ``seq`` as sealed, monotonic, tmp+fsync+rename
        + parent-dir fsync. Review r3 A0 flip 3 orders this BEFORE the
        ``.seg`` rename publishes (see ``_seal``): the seal used to
        publish first, and a forwarder deleting the fresh segment inside
        that window left a restart free to reuse its sequence number at
        the tracker ingest dirs. Never raises; returns True iff the
        high-water durably covers ``seq`` — False means the caller must
        REFUSE publication (keep ``.open``; recovery retries)."""
        if self._read_seq_highwater(run_id, lane) >= int(seq):
            return True
        path = self._highwater_path(run_id, lane)
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="ascii") as handle:
                handle.write(str(int(seq)))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            # Directory metadata fsync (flip 3): the rename itself must
            # survive a crash, or the durable file may vanish with it.
            dirfd = os.open(os.path.dirname(path) or os.sep, os.O_RDONLY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        except OSError as exc:
            self._page(f"seq high-water persist failed: {exc!r}")
            return False
        return True

    # ------------------------------------------------------------ hot path --
    # Everything below down to the writer section runs on SERVING threads:
    # no locks, no filesystem, no logging, no exceptions out (review A0 #1) —
    # with the ONE documented exception of the MAIL lane's short admission
    # mutex (item 3b): put_mail runs on gRPC handler threads, never the
    # csrda commit thread, so _enqueue_mail may take _mail_lock briefly.
    # notify_round stays wait-free and lock-free.

    def notify_round(
        self, run_id, round_key, nbytes, cid=None, *,
        dtype="", weight=None, contributors=None,
    ) -> None:
        """Committed-round descriptor from the server commit site, AFTER
        the in-memory publication. ``cid`` is the authoritative content
        id captured by ``put_round`` — no hashing here (the commit
        thread must not hash multi-MB payloads) and no row re-read on
        fetch (a TTL sweep can swap the row's cid under the writer).

        ``dtype`` / ``weight`` / ``contributors`` (Track B): the result's
        wire dtype label and committed merge metadata, three scalars the
        commit site already holds -- journaled as the tree RESULT's apply
        identity. Tree-plane keys (``parse_tree_round_key``) classify
        into lane "tree" here so they get their own segment stream and
        record type; the check is one anchored regex, wait-free."""
        try:
            key = str(round_key)
            self._enqueue(
                _Desc(
                    lane=_round_lane(key), run_id=str(run_id), key=key,
                    cid=str(cid) if cid else None,
                    nbytes=int(nbytes), kind="committed",
                    enq_ts=time.time(),
                    dtype=str(dtype or ""),
                    weight=float(weight) if weight is not None else -1.0,
                    contributors=(
                        int(contributors) if contributors is not None else -1
                    ),
                )
            )
        except Exception:  # noqa: BLE001 - never raises into the commit path
            self._bump("round", "notify_errors")

    def notify_mail(
        self, run_id, composer_id, sequence, kind, cid, nbytes, payload
    ) -> None:
        """Mail-insert descriptor from the store's put_mail site. The
        payload BYTES ride the descriptor (copy-before-ACK for real,
        review A0 #4a): an ACK deleting the blob later cannot un-capture
        them. Item 3b: mail payloads up to ``mail_max_bytes`` ride
        inline under the mail lane's accurate pinned-byte budget (a
        short mutex — legal because put_mail runs on gRPC handler
        threads, never the csrda commit thread); over-budget mail drops
        with an explicit counter, and only payloads ABOVE the mail cap
        fall back to writer cid fetch — the old mail path, MISS if the
        ACK wins the race — counted distinctly."""
        try:
            if self._closing or self._disabled or self._stalled:
                # Kill switch / stall BEFORE the dedup map: a copy refused
                # here was never journaled, so its cid must stay unseen
                # for the copy that arrives after re-enable.
                self._bump("mail", "disabled")
                return
            seen_key = None
            if (
                self._mail_dedup_enabled
                and cid
                and str(kind or "") in _MAIL_DEDUP_KINDS
            ):
                seen_key = (str(run_id), str(cid))
                with self._mail_seen_lock:
                    hit = seen_key in self._mail_seen
                    if hit:
                        self._mail_seen.move_to_end(seen_key)
                    else:
                        self._mail_seen[seen_key] = True
                        while len(self._mail_seen) > self._mail_seen_cap:
                            self._mail_seen.popitem(last=False)
                if hit:
                    self._bump("mail", "dedup_skipped")
                    return
            admitted = self._enqueue(
                _Desc(
                    lane="mail", run_id=str(run_id),
                    key=f"c{int(composer_id)}s{int(sequence)}",
                    cid=str(cid) if cid else None, nbytes=int(nbytes),
                    kind=str(kind or ""), enq_ts=time.time(),
                    payload=payload if payload is not None else None,
                )
            )
            if admitted is False and seen_key is not None:
                # Budget-dropped at admission: nothing was journaled, so
                # the NEXT copy of this artifact must not be skipped.
                self._mail_unmark(str(run_id), str(cid))
        except Exception:  # noqa: BLE001 - never raises into the mail path
            self._bump("mail", "notify_errors")

    def notify_round_terminal(
        self, run_id, round_key, kind, reason: str = ""
    ) -> None:
        """Round terminalization event (review A0 #5a): ``kind`` in
        {"terminal", "poison", "expired"}. Hooked after the durable
        state change at the tombstone/poison/expiry sites. Tree-plane
        keys land on lane "tree" (Track B) so the tracker settles the
        fleet's legal tree skips (empty / never_born tombstones)."""
        try:
            key = str(round_key)
            self._enqueue(
                _Desc(
                    lane=_round_lane(key), run_id=str(run_id), key=key,
                    cid=None,
                    nbytes=0, kind=str(kind), enq_ts=time.time(),
                    event="terminal", reason=str(reason or "")[:256],
                )
            )
        except Exception:  # noqa: BLE001 - never raises into serving
            self._bump("round", "notify_errors")

    def notify_assignment(self, run_id, revision, digest) -> None:
        """Owner-assignment revision change (C6): hooked AFTER the
        authority's durable PENDING->ACTIVE flip (the terminal-notify
        post-commit pattern; idempotent re-activations never call this).
        The tracker daemon cuts + relabels its roots on it."""
        try:
            self._enqueue(
                _Desc(
                    lane="assignment", run_id=str(run_id),
                    key=str(digest or ""), cid=None, nbytes=0,
                    kind="activated", enq_ts=time.time(),
                    event="assignment", revision=int(revision),
                )
            )
        except Exception:  # noqa: BLE001 - never raises into activation
            self._bump("assignment", "notify_errors")

    def _enqueue(self, desc: _Desc):
        """Returns True when the descriptor was queued, False when the
        mail budget refused it (explicit drop), None when the tap is
        disabled/stalled. Only notify_mail consults the value."""
        if self._closing or self._disabled or self._stalled:
            self._bump(desc.lane, "disabled")
            return None
        if desc.lane == "mail" and desc.payload is not None:
            # Item 3b: the ONE budgeted lane (short mutex, see below).
            return self._enqueue_mail(desc)
        if (
            desc.payload is not None
            and len(desc.payload) > self.max_desc_bytes
        ):
            # B1 HARD byte ceiling, enforced STRUCTURALLY: an oversized
            # payload is never carried inline. Strip the bytes and let
            # the writer fetch by cid — exactly the old mail path, with
            # an honest MISS if an ACK deletes the blob first. Counted
            # distinctly so coverage loss to the race is chartable.
            desc.payload = None
            self._bump(desc.lane, "oversize_cid_fallback")
        # Admission is the descriptor-COUNT bound only (B1): the deque
        # maxlen is exact under the GIL and the append is wait-free.
        # With inline payloads capped above, retained payload memory is
        # <= queue_descs x max_desc_bytes by construction — no racy
        # byte-counter comparison is ever consulted.
        queue = self._queue
        if len(queue) >= self.queue_descs:
            # The append below will evict the OLDEST descriptor (deque
            # maxlen semantics): count it. Concurrent appends can make
            # this count approximate — telemetry-grade by design.
            self._bump(desc.lane, "evicted")
            try:
                self._mail_unmark_desc(queue.popleft())
            except IndexError:
                pass
        self._bytes_enq += desc.cost  # telemetry only, never admission
        queue.append(desc)
        self._bump(desc.lane, "enqueued")
        return True

    def _enqueue_mail(self, desc: _Desc) -> bool:
        """Item 3b MAIL admission: accurate pinned-byte budget under a
        SHORT mutex. Legal because put_mail runs on gRPC handler
        threads, NOT the csrda commit thread — the csrda lane keeps the
        lock-free count-based ``_enqueue`` path untouched.

        - payload <= mail_max_bytes: inline iff the pinned budget
          admits it; over budget = EXPLICIT drop (``budget_dropped``),
          never a deferred cid fetch whose MISS would masquerade as
          coverage (the review's B1 blessing bug);
        - payload > mail_max_bytes: writer cid fetch (the old path,
          MISS-on-race, ``oversize_cid_fallback``)."""
        size = len(desc.payload)
        if size > self.mail_max_bytes:
            desc.payload = None
            self._bump(desc.lane, "oversize_cid_fallback")
            queue = self._queue
            if len(queue) >= self.queue_descs:
                self._bump(desc.lane, "evicted")
                try:
                    self._mail_unmark_desc(queue.popleft())
                except IndexError:
                    pass
            self._bytes_enq += desc.cost
            queue.append(desc)
            self._bump(desc.lane, "enqueued")
            return True
        queue = self._queue
        with self._mail_lock:
            admitted = self._mail_pinned + size <= self.mail_budget_bytes
            if admitted:
                self._mail_pinned += size
                if len(queue) >= self.queue_descs:
                    self._bump(desc.lane, "evicted")
                    try:
                        self._mail_unmark_desc(queue.popleft())
                    except IndexError:
                        pass
                # Append INSIDE the lock so the writer's empty-queue heal
                # (which zeroes _mail_pinned) can never race a counted-
                # but-not-yet-queued mail descriptor.
                queue.append(desc)
        if not admitted:
            # Over budget: drop loudly. The watchdog pages on this
            # counter like any other drop.
            self._bump(desc.lane, "budget_dropped")
            return False
        self._bytes_enq += desc.cost
        self._bump(desc.lane, "enqueued")
        return True

    def _mail_unmark(self, run_id: str, cid) -> None:
        """Forget a (run, cid) dedupe mark: the copy it stood for was NOT
        journaled (budget drop, queue eviction, write failure), so the next
        copy must land (Review EVL r2 P0)."""
        if not cid:
            return
        try:
            with self._mail_seen_lock:
                self._mail_seen.pop((str(run_id), str(cid)), None)
        except Exception:  # noqa: BLE001 - never raises
            pass

    def _mail_unmark_desc(self, desc) -> None:
        if desc is not None and getattr(desc, "lane", "") == "mail":
            self._mail_unmark(getattr(desc, "run_id", ""), getattr(desc, "cid", None))

    def _release_mail_bytes(self, size: int) -> None:
        """Writer-side budget release for one processed mail payload."""
        with self._mail_lock:
            self._mail_pinned = max(0, self._mail_pinned - int(size))

    def _bump(self, lane: str, name: str, value: int = 1) -> None:
        """Plain-int counter increment. NO lock: races lose increments,
        which is acceptable for telemetry (review A0 #1c)."""
        try:
            lane_counters = self.counters.get(lane)
            if lane_counters is None:
                lane_counters = self.counters.setdefault(lane, {})
            lane_counters[name] = lane_counters.get(name, 0) + value
        except Exception:  # noqa: BLE001 - stats must never hurt anyone
            pass

    # ------------------------------------------------------- writer thread --
    def _writer_loop(self) -> None:
        while True:
            now = time.monotonic()
            self._writer_heartbeat = now
            self._poll_disable_file(now)
            if self._closing and now > self._close_deadline:
                break
            desc = None
            try:
                desc = self._queue.popleft()
            except IndexError:
                if self._closing:
                    break
                # Idle: heal byte-accounting drift from maxlen evictions
                # the writer never processed.
                self._bytes_done = self._bytes_enq
                # Item 3b: heal mail-budget drift from evicted mail
                # descriptors the writer never saw. Exact — the queue is
                # observed EMPTY under the mail lock (mail producers
                # append under the same lock) and this thread holds no
                # unprocessed descriptor at this point.
                with self._mail_lock:
                    if not self._queue:
                        self._mail_pinned = 0
            try:
                if desc is not None:
                    self._write_one(desc)
                self._seal_stale_segments()
                self._persist_catalog()
                self._maybe_emit_stats()
            except Exception as exc:  # noqa: BLE001 - writer must survive
                if desc is not None:
                    self._bump(desc.lane, "dropped")
                self._page(f"writer error: {exc!r}")
            finally:
                if desc is not None:
                    self._bytes_done += desc.cost
                    if desc.lane == "mail" and desc.payload is not None:
                        # Item 3b: release the pinned budget exactly once
                        # per processed mail payload, success or error.
                        self._release_mail_bytes(len(desc.payload))
            if desc is None and not self._closing:
                time.sleep(self._tick_s)
        try:
            self._persist_catalog(force=True)
            self._seal_all()
            self._maybe_emit_stats(force=True)
        except Exception:  # noqa: BLE001 - best effort on the way out
            pass

    def _poll_disable_file(self, now: float) -> None:
        """Writer-side disable-file poll (review A0 #1a): producers only
        ever read the in-memory flag this flips."""
        if now - self._last_disable_poll < self._disable_poll_s:
            return
        self._last_disable_poll = now
        try:
            disabled = os.path.exists(self.disable_path)
        except OSError:
            disabled = self._disabled
        if disabled != self._disabled:
            self._disabled = disabled
            logger.warning(
                "journal tap %s via disable file %s",
                "DISABLED" if disabled else "re-enabled", self.disable_path,
            )

    @staticmethod
    def _tree_identity(desc: _Desc) -> dict:
        """Header identity fields for a lane-"tree" descriptor (Track B):
        the parsed round key, so the tracker never re-derives plane /
        fragment / round from a string it did not classify."""
        parsed = parse_tree_round_key(desc.key) or {}
        return {
            "plane": parsed.get("plane", ""),
            "ns": parsed.get("ns", ""),
            "fragment": parsed.get("fragment", -1),
            "round": parsed.get("round", -1),
        }

    def _write_one(self, desc: _Desc) -> None:
        if desc.event == "terminal":
            header = {
                "lane": desc.lane,
                "run": desc.run_id,
                "key": desc.key,
                "kind": desc.kind,
                "reason": desc.reason,
                "enq_ts": round(desc.enq_ts, 3),
                "ts": round(time.time(), 3),
            }
            if desc.lane == "tree":
                header.update(self._tree_identity(desc))
            self._append(desc, encode_record(RTYPE_TERMINAL, header, b""))
            self._bump(desc.lane, f"terminal.{desc.kind}")
            return
        if desc.event == "assignment":
            # C6: one small revision-change record; the daemon's labeled
            # root cut keys on header["revision"].
            header = {
                "lane": desc.lane,
                "run": desc.run_id,
                "revision": int(desc.revision),
                "digest": desc.key,
                "kind": desc.kind,
                "enq_ts": round(desc.enq_ts, 3),
                "ts": round(time.time(), 3),
            }
            self._append(
                desc, encode_record(RTYPE_ASSIGNMENT, header, b"")
            )
            self._bump(desc.lane, "activated")
            return
        # State-fanout dedup (review A0 #5b): the per-recipient mail
        # insert taps N identical copies; journal each artifact once,
        # count the rest. Producers stay dumb — dedup is writer-side.
        dedup_key = None
        if desc.lane == "mail" and desc.cid:
            dedup_key = (desc.run_id, desc.kind, desc.cid)
            hit = self._dedup.get(dedup_key)
            if hit is not None:
                self._dedup[dedup_key] = hit + 1
                self._dedup.move_to_end(dedup_key)
                self._bump(desc.lane, "dedup_suppressed")
                return
        payload, miss, cid = self._fetch_payload(desc)
        header = {
            "lane": desc.lane,
            "run": desc.run_id,
            "key": desc.key,
            "kind": desc.kind,
            "declared_nbytes": desc.nbytes,
            "enq_ts": round(desc.enq_ts, 3),
            "ts": round(time.time(), 3),
        }
        if cid:
            header["cid"] = cid
        if desc.lane == "tree":
            # Track B: the apply identity rides the header -- the parsed
            # key plus the relay's result dtype (the label every fetcher
            # decodes by; the tracker verifies it against its pinned
            # wire dtype) and the committed merge metadata.
            header.update(self._tree_identity(desc))
            header["dtype"] = desc.dtype
            header["weight"] = desc.weight
            header["contributors"] = desc.contributors
        if miss is not None:
            # The payload could not be validated against its declared
            # identity (vanished blob, TTL empty-marker swap, length or
            # content mismatch): a MISS row with a reason — never a
            # valid-looking DATA record (review A0 #4b).
            header["miss"] = miss
            record = encode_record(RTYPE_MISS, header, b"")
            self._bump(desc.lane, "missed")
        elif desc.lane == "tree":
            # The committed RESULT wire bytes, typed so readers dispatch
            # to the tree applier without re-classifying the key.
            record = encode_record(RTYPE_TREE_RESULT, header, payload)
            self._bump(desc.lane, "bytes.result", len(payload))
            self._bump(desc.lane, f"results.{desc.plane_label()}")
        else:
            record = encode_record(RTYPE_DATA, header, payload)
            # Per-lane/per-kind byte histogram (review A0 #5d): the A0
            # telemetry that sizes A1 disks and codecs.
            self._bump(desc.lane, f"bytes.{desc.kind or 'other'}",
                       len(payload))
            self._update_catalog(desc, payload)
        written = self._append(desc, record)
        if written and dedup_key is not None and miss is None:
            # Writer-side dedupe marks ONLY a durably appended copy (Review
            # EVL r3 P0): a write failure leaves the key unmarked so the
            # next copy lands.
            self._dedup[dedup_key] = 1
            while len(self._dedup) > self._dedup_cap:
                self._dedup.popitem(last=False)

    def _fetch_payload(self, desc: _Desc):
        """(payload | None, miss_reason | None, cid | None).

        Mail payloads ride the descriptor (captured at the hook). Round
        payloads are fetched by the cid captured at the commit site
        through the lock-free blob read path, then validated: length
        must equal the declared length and (BlobStore.get verifies)
        content must hash to the cid. TTL swapping the row to the empty
        marker can therefore only ever produce a reasoned MISS."""
        if desc.payload is not None:
            if len(desc.payload) != desc.nbytes:
                return None, "length-mismatch", desc.cid
            return desc.payload, None, desc.cid
        cid = desc.cid
        if cid is None:
            return None, "cid-missing", None
        try:
            payload = self._blob_reader.get(str(cid))
        except CorruptBlob:
            return None, "blob-corrupt", str(cid)
        except OSError:
            return None, "blob-missing", str(cid)
        if len(payload) != desc.nbytes:
            # e.g. the TTL sweep swapped the round row to the empty
            # marker blob and something handed us that cid.
            return None, "length-mismatch", str(cid)
        return payload, None, str(cid)

    # ----------------------------------------------------- catalog shadow --
    def _update_catalog(self, desc: _Desc, payload: bytes) -> None:
        """Expert catalog shadow (review A0 #5c): per-key head map lifted
        from state frames with the store's validated manifest reader."""
        if desc.lane != "mail" or desc.kind not in ("state", "state_batch"):
            return
        frames = (payload,)
        if desc.kind == "state_batch":
            try:
                from mesh.runtime.federated_relora_state_batch import (
                    unpack_state_batch,
                )

                frames = tuple(f for _idem, f in unpack_state_batch(payload))
            except Exception:  # noqa: BLE001 - shadow telemetry only
                self._bump("catalog", "batch_unpack_failures")
                return
        for frame in frames:
            try:
                # Telemetry-only shadow: envelope validation without the
                # B16c nested trainer-codec decode (that gate protects
                # HEAD admission; the writer thread must not pay
                # per-keyframe decode — the cheap manifest codec-id
                # check below is item 6's B8 mirror, the full-decode
                # opt-out stays).
                fields = keyframe_head_fields_from_frame(
                    frame, verify_nested_decode=False
                )
            except Exception:  # noqa: BLE001 - reader is non-raising anyway
                fields = None
            if fields is None:
                continue
            assignment_revision, codec = _manifest_shadow_fields(frame)
            if codec not in _CATALOG_CODECS:
                # Item 6: the manifest's codec id must be in the
                # known-good set (the live receiver's refusal, mirrored
                # header-cheap). Unknown codec = counted + excluded,
                # never a shadow head.
                self._bump("catalog", "unknown_codec")
                continue
            entry = {
                "version": int(fields["base_version"]),
                "checksum": str(fields["state_checksum"]),
                "writer_term": int(fields["writer_term"]),
                "assignment_revision": int(assignment_revision),
                "membership_epoch": int(fields["membership_epoch"]),
                "source_step": int(fields["source_step"]),
                "kind": str(fields["kind"]),
            }
            heads = self._catalog.setdefault(desc.run_id, {})
            current = heads.get(fields["wire_key"])
            if current is None:
                heads[fields["wire_key"]] = entry
                self._catalog_dirty.add(desc.run_id)
                self._bump("catalog", "head_updates")
                continue
            # Item 6: mirror the expert applier's authority ordering
            # (mesh/tracker/expert_applier.py apply()) instead of bare
            # version>=. Membership epoch is an EQUAL-PIN (the applier
            # pins it at construction; the first admitted frame pins the
            # shadow's); within it the (writer_term,
            # assignment_revision) pair orders lexicographically and a
            # LOWER pair never regresses the head (zombie-owner /
            # stale-assignment fence); only then do the version/checksum
            # rules run — newer version advances, an equal-version
            # different-checksum KEYFRAME is the live receiver's legal
            # owner-repair (last-writer-wins), behind-or-duplicate is
            # stale. Review r3 A0 flip 4: the repair exception is
            # KEYFRAME-ONLY, mirroring the live applier
            # (async_expert_state.py owner-repair / expert_applier.py
            # apply()'s `manifest.kind == "keyframe"` guard) — a patch
            # claiming an installed version with a different checksum is
            # never a repair and must not replace the head.
            if entry["membership_epoch"] != current["membership_epoch"]:
                self._bump("catalog", "epoch_excluded")
                continue
            if (
                entry["writer_term"], entry["assignment_revision"]
            ) < (
                current["writer_term"], current["assignment_revision"]
            ):
                self._bump("catalog", "authority_regressed")
                continue
            if entry["version"] > current["version"] or (
                entry["version"] == current["version"]
                and entry["checksum"] != current["checksum"]
                and entry["kind"] == "keyframe"
            ):
                heads[fields["wire_key"]] = entry
                self._catalog_dirty.add(desc.run_id)
                self._bump("catalog", "head_updates")
            else:
                self._bump("catalog", "stale_skipped")

    def _persist_catalog(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_catalog_ts < self.catalog_interval_s:
            return
        self._last_catalog_ts = now
        for run_id in sorted(self._catalog_dirty):
            heads = self._catalog.get(run_id) or {}
            payload = json.dumps(
                heads, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            header = {
                "lane": "catalog",
                "run": run_id,
                "key": "heads",
                "keys": len(heads),
                # Item 6: CATALOG records are the tap's telemetry SHADOW
                # of the expert head state, never head authority — the
                # label makes that machine-readable downstream.
                "shadow": True,
                "ts": round(time.time(), 3),
            }
            desc = _Desc(
                lane="catalog", run_id=run_id, key="heads", cid=None,
                nbytes=len(payload),
            )
            self._append(desc, encode_record(RTYPE_CATALOG, header, payload))
            self._bump("catalog", "persisted")
        self._catalog_dirty.clear()

    # ----------------------------------------------------------- segments --
    def _append(self, desc: _Desc, record: bytes) -> bool:
        seg_key = (desc.run_id, desc.lane)
        segment = self._segments.get(seg_key)
        if segment is None:
            segment = self._open_segment(desc)
            self._segments[seg_key] = segment
        try:
            segment.handle.write(record)
            segment.handle.flush()
        except OSError as exc:
            # ENOSPC/EIO on the TAP volume: drop the record, abandon the
            # torn segment (reader recovers its complete prefix), page.
            self._bump(desc.lane, "dropped")
            self._mail_unmark_desc(desc)
            self._page(f"segment write failed: {exc!r}")
            self._abandon(seg_key)
            return False
        segment.nbytes += len(record)
        segment.records += 1
        self._bump(desc.lane, "written")
        self._bump(desc.lane, "bytes", len(record))
        if segment.nbytes >= self.segment_bytes:
            self._seal(seg_key)
        return True

    def _open_segment(self, desc: _Desc) -> _Segment:
        seq = self._next_seq(desc.run_id, desc.lane)
        # B3b: the relay component makes the name globally unique across
        # source relays forwarding into one tracker ingest dir.
        name = (
            f"seg__{self.relay_id}__{_safe(desc.run_id)}"
            f"__{_safe(desc.lane)}__{seq:06d}__{_safe(desc.key)}.seg"
        )
        final_path = os.path.join(self.tap_dir, name)
        open_path = final_path + ".open"
        return _Segment(
            handle=open(open_path, "wb"),
            open_path=open_path,
            final_path=final_path,
            opened_ts=time.monotonic(),
            run_id=desc.run_id,
            lane=desc.lane,
            seq=seq,
        )

    def _next_seq(self, run_id: str, lane: str) -> int:
        """Monotonic per-(relay, run, lane) sequence, resumed by
        directory scan AND the durable high-water file (item 3a): the
        forwarder deletes forwarded segments, so surviving files alone
        can under-count and a restart would reuse already-shipped
        sequence numbers at the tracker ingest dirs. Crash tails count
        too: startup recovery seals them to ``.seg`` (empty if fully
        torn) and bumps the high-water BEFORE the writer starts."""
        seq_key = (run_id, lane)
        if seq_key not in self._seq:
            prefix = (
                f"seg__{self.relay_id}__{_safe(run_id)}__{_safe(lane)}__"
            )
            best = self._read_seq_highwater(run_id, lane)
            try:
                for name in os.listdir(self.tap_dir):
                    if name.startswith(prefix):
                        digits = name[len(prefix):].split("__", 1)[0]
                        if digits.isdigit():
                            best = max(best, int(digits))
            except OSError:
                pass
            self._seq[seq_key] = best + 1
        seq = self._seq[seq_key]
        self._seq[seq_key] = seq + 1
        return seq

    def _seal(self, seg_key) -> None:
        segment = self._segments.pop(seg_key, None)
        if segment is None:
            return
        try:
            segment.handle.flush()
            os.fsync(segment.handle.fileno())
            segment.handle.close()
        except OSError as exc:
            # Leave whatever survives as .open; the reader recovers it.
            self._page(f"segment seal failed: {exc!r}")
            return
        # Item 3a hardened per Review r3 A0 flip 3: the sequence claim is
        # durable BEFORE the rename publishes the segment. Publishing
        # first left a window where the forwarder shipped+deleted the
        # segment and a crash-before-hw restart reused its sequence at
        # the tracker ingest dirs. A failed high-water write REFUSES
        # publication: the record bytes stay in ``.open`` (paged, never
        # forwarded) and startup recovery re-attempts the same
        # hw-then-publish ordering.
        if segment.seq >= 0 and not self._persist_seq_highwater(
            segment.run_id, segment.lane, segment.seq
        ):
            self._page(
                f"segment publication refused (high-water write failed) "
                f"for {os.path.basename(segment.final_path)}; kept .open"
            )
            return
        try:
            os.replace(segment.open_path, segment.final_path)
        except OSError as exc:
            self._page(f"segment seal failed: {exc!r}")
            return

    def _abandon(self, seg_key) -> None:
        segment = self._segments.pop(seg_key, None)
        if segment is None:
            return
        try:
            segment.handle.close()
        except OSError:
            pass

    def _seal_stale_segments(self) -> None:
        now = time.monotonic()
        for seg_key in list(self._segments):
            segment = self._segments[seg_key]
            if segment.records and now - segment.opened_ts >= self.segment_s:
                self._seal(seg_key)

    def _seal_all(self) -> None:
        for seg_key in list(self._segments):
            self._seal(seg_key)

    # -------------------------------------------------------------- stats --
    def counters_snapshot(self) -> dict:
        # Lock-free counters mean a concurrent producer can resize an
        # inner dict mid-copy; retry rather than lock (telemetry-grade).
        for _ in range(8):
            try:
                return {lane: dict(c) for lane, c in self.counters.items()}
            except RuntimeError:
                continue
        return {}

    def _drop_totals(self) -> int:
        total = 0
        for lane_counters in self.counters.values():
            total += int(lane_counters.get("dropped", 0))
            total += int(lane_counters.get("evicted", 0))
            # Item 3b: over-budget mail drops page like any other drop.
            total += int(lane_counters.get("budget_dropped", 0))
        return total

    def _maybe_emit_stats(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_stats_ts < self.stats_interval_s:
            return
        self._last_stats_ts = now
        snapshot = self.counters_snapshot()
        snapshot["queue"] = {
            "depth": len(self._queue),
            "pending_bytes": max(self._bytes_enq - self._bytes_done, 0),
            # Item 3b: the mail lane's accurately-accounted pinned bytes.
            "mail_pinned_bytes": int(self._mail_pinned),
        }
        if snapshot != self._last_stats_snap and any(
            counters for lane, counters in snapshot.items() if lane != "queue"
        ):
            self._last_stats_snap = snapshot
            logger.info(
                "journal-tap stats %s",
                json.dumps(snapshot, sort_keys=True, separators=(",", ":")),
            )

    def _page(self, message: str) -> None:
        """Rate-limited page. Writer/watchdog threads ONLY — never a
        producer (review A0 #1c)."""
        self.paged = True
        now = time.monotonic()
        if now - self._last_page_ts >= _PAGE_INTERVAL_S:
            self._last_page_ts = now
            logger.warning("JOURNAL-TAP PAGE: %s", message)

    # ----------------------------------------------------------- watchdog --
    def _watchdog_loop(self) -> None:
        """Second tiny thread (review A0 #3b): flips the kill flag +
        pages when the writer heartbeat stalls (hung tap mount degrades
        to tee-off, stopping queue growth), and pages on producer drop
        counters (producers themselves never log). Does NO filesystem
        access, ever."""
        while not self._watch_stop.wait(self._watchdog_tick_s):
            try:
                age = time.monotonic() - self._writer_heartbeat
                if age > self.stall_s:
                    if not self._stalled:
                        self._stalled = True
                        self._page(
                            f"writer stalled {age:.0f}s (> {self.stall_s:.0f}s"
                            "); tap degraded to tee-off"
                        )
                elif self._stalled:
                    self._stalled = False
                    logger.info(
                        "journal tap writer recovered after stall; "
                        "tee re-enabled"
                    )
                drops = self._drop_totals()
                if drops > self._last_drop_totals:
                    self._page(
                        f"{drops - self._last_drop_totals} notifications "
                        f"dropped (total {drops})"
                    )
                    self._last_drop_totals = drops
            except Exception:  # noqa: BLE001 - watchdog must survive
                pass

    # ---------------------------------------------------------- lifecycle --
    def close(self, timeout: float = 10.0) -> None:
        """Drain with a deadline, seal, stop both threads. IDEMPOTENT
        (review A0 #15) — BackboneStore.close() and tests may call it
        repeatedly; a crashed process simply leaves a recoverable .open
        segment."""
        if self._closed:
            return
        self._closed = True
        self._close_deadline = time.monotonic() + max(float(timeout), 0.0)
        self._closing = True
        self._writer.join(timeout)
        self._watch_stop.set()
        self._watchdog.join(min(float(timeout), 2.0))
