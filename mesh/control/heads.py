"""Control heads: export/import of coherent snapshots, T-43 publish, and head acceptance.

CONTRACTS.md: T-43, A7-06..A7-09, B3.3 (ControlHead, HeadPointer, head retention rows,
HeadRecordBundle, source/dependency vectors), B3.12 (snapshot bytes, publisher and
receiver checks), B4.6 (head acceptance).

Publisher (the elected ``heads`` leader on a relay holding a head-signer cert):

1. ``export_snapshots`` reads every source partition at ONE etcd revision. Stage 1 has
   one etcd cluster, so a single read revision is a genuinely coherent cut; each source
   still gets its own source-vector entry ``{domain, partition, lineage_id, revision, digest}``
   so a later multi-cluster deployment keeps the same bytes (A7-07).
2. ``import_snapshot`` (the PX-15 T-58 import) CAS-installs ``snapshot/current`` after the
   compatible-successor check against the previous source vector.
3. ``publish`` runs T-43 under the heads election compare, writes the unsigned canonical
   body at ``heads/<n+1>`` (create-only), then signs exactly that body. A successor
   leader re-signs the same committed body; it never replaces a sequence (A7-06).

Receiver (trainers, relays): ``HeadAcceptor`` applies B4.6 with a persisted floor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache, wraps
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus
from mesh.control import trunk_outage as _trunk_outage

from . import cache_budget as _cb
from . import schema as S
from . import txn as T
from .client import Compacted, EtcdControlStore, Row, StoreError, StoreUnavailable, prefix_end

log = logging.getLogger(__name__)

ZERO_DIGEST = bytes(32)

# Snapshot kinds (ControlHead field -> (domains, key prefix)). Fences: every partition's copy.
SNAPSHOT_SOURCES: dict[str, tuple[tuple[str, ...], str]] = {
    "own_snapshot_cid": (("ownership",), "own/"),
    "home_snapshot_cid": (("placement",), "home/"),
    "tile_snapshot_cid": (("placement",), "tile/"),
    "mbox_snapshot_cid": (("placement",), "mbox/"),
    "participant_term_snapshot_cid": (("members",), "pterm/"),
    "fence_snapshot_cid": (S.DOMAINS, "fence/"),
    "xfer_snapshot_cid": (("ownership",), "xfer/"),
}
MAX_SNAPSHOT_BYTES = 4 << 20   # B3.12.2 publisher item 7 (C-RC2-29: 4 MiB in Stage 1)
V2_SNAPSHOT_BYTES = 1 << 20   # same cap at publisher, receiver and DynBlob.Get

# Additional read-only source rows are carried in the combined authenticated cut.
READ_SOURCE_PREFIXES = {
    "members": ("part/", "sess/", "auth/", "owner-evidence/", "admission-"),
    "ownership": ("head/", "owner-evidence/", "owner-eligibility/"),
    "grants": ("grant-index/", "range/", "completion/", "completion-index/", "completed/", "op/", "replay/", "part/", "grant/", "archive/"),
    "services": ("productive-work/", "admission-decision/", "source/productive-work/", "source/admission-decision/"),
}
READ_SOURCE_KEYS = {"grants": ("counters", "corpus"), "members": ("admission-queue/state",)}


def parse_grant_shard_counters_key(key: str) -> int | None:
    """Return grant shard id for ``counters`` (0) or ``s/<s>/counters`` (1..15), else None."""
    if key == "counters":
        return 0
    if isinstance(key, str) and key.startswith("s/") and key.endswith("/counters"):
        mid = key[2:-9]
        if mid.isascii() and mid.isdigit() and not mid.startswith("0"):
            s = int(mid)
            if 1 <= s < 16:
                return s
    return None


def grant_shard_counters_source_included(policy, domain: str, key: str) -> bool:
    """True when ``(domain, key)`` is an active secondary shard counter row ``s/<s>/counters``."""
    if domain != "grants":
        return False
    s = parse_grant_shard_counters_key(key)
    if s is None or s == 0:
        return False
    from . import canon_corpus_policy as _CCP
    return s < _CCP.grant_shard_count(policy)
# Membership evidence for the CPU Join -> R1 observer.
CPU_R1_SOURCE_PREFIXES = ('op/join.', 'liveness-delta/', 'liveness-relay/')


def _cpu_retirement_receipt(domain, q):
    if not isinstance(q, str):
        return False
    if domain == 'ownership' and q.startswith('planner.0.'):
        return q.endswith('.T-13')
    return q.startswith('revoke.') or domain == 'ownership' and q.startswith('handoff.0.')


def cpu_retirement_source(domain, key, raw=None):
    """Original CPU handoff and retirement decisions, including T63 receipts."""
    if domain in ('ownership', 'placement'):
        if key.startswith('replay/archive/'):
            # Fetch candidate pages in the keys-only scan, then publish only
            # pages carrying one of the original lifecycle decisions.
            return raw is None or any(_cpu_retirement_receipt(domain, entry['q'])
                for entry in T.decode_archive_page(raw))
        return key.startswith('op/') and _cpu_retirement_receipt(domain, key[3:])
    return (domain == 'grants' and key.startswith('abandon-complete/')
        or domain == 'members' and key.startswith(('op/ack.', 'op/finish.', 'replay/archive/')))


def cpu_r1_export(value):
    """Inventory selector only; the complete signed-policy check still owns authority."""
    return (type(value) is dict and value.get('v') == 2
        and value.get('execution_profile') in ('cpu', 'sim')
        and value.get('cpu_execution', {}).get('v') == 2)


_SERVICES_HOUSEKEEPING_RECEIPT_PREFIXES = (
    'elect.',
    'release.',
    'expire.',
    'replay-archive.',
    'head.',
    'head-prune.',
    'snapimport.',
)


def _services_exported_receipt(q):
    return isinstance(q, str) and not q.startswith(_SERVICES_HOUSEKEEPING_RECEIPT_PREFIXES)


def services_replay_source(domain, key, raw=None):
    """Export services op/ and replay/ receipts while omitting unbounded leader/head/archive housekeeping."""
    if domain != 'services':
        return False
    if key.startswith('replay/index/'):
        return True
    if key.startswith('op/'):
        return _services_exported_receipt(key[3:])
    if key.startswith('replay/archive/'):
        return raw is None or any(
            _services_exported_receipt(entry['q'])
            for entry in T.decode_archive_page(raw)
        )
    return False


_LEGACY_GRANTS_OMITTED_OP_PREFIXES = (
    'archive-terminal-issue.',
    'archive-terminal-parts.',
    'archive-part.',
    'replay-archive.',
    'elect.',
    'release.',
    'expire.',
    'source.',
    'auth.',
    'cohort.',
)
_LEGACY_GRANTS_PRESERVED_ARCHIVE_PREFIXES = (
    'native-training.',
    'native-training-commit.',
    'native-verification-issue.',
    'native-verification-complete.',
    'native-checkpoint.',
)


def legacy_grants_cut_enabled(policy) -> bool:
    """True when v2 legacy_home bounded grants cut selection applies."""
    return isinstance(policy, dict) and policy.get('v') == 2 and S.legacy_trunk_home_enabled(policy)


def legacy_grants_archive_scan_required(policy) -> bool:
    """True when legacy_home also requires scanning grants archives for verification/training receipts."""
    return isinstance(policy, dict) and ('native_training' in policy or 'verification_policy' in policy)


def legacy_grants_fenced_subjects(suffixes: Iterable[str]) -> set[tuple[str, int]]:
    """Extract fenced (participant_id, incarnation) pairs from grants partition key suffixes."""
    fenced: set[tuple[str, int]] = set()
    for suffix in suffixes:
        if not suffix.startswith('fence/'):
            continue
        parts = suffix.split('/')
        if len(parts) == 3 and parts[2].isdigit():
            fenced.add((parts[1], int(parts[2])))
    return fenced


def legacy_grants_retained_window(policy, request_index_rows: dict[str, bytes],
                                  fenced_subjects: set[tuple[str, int]]) -> set[str]:
    """Return replay/grant-results/ suffixes needed in the cut for live non-fenced subjects.

    For each live non-fenced (participant_id, incarnation) with a committed
    request-index/<pid>/<inc> at sequence S, retain only archived grant-results
    within [S - W + 1, S] (W = max(2, max_outstanding_ranges)) that are no longer
    live in request-index['replies']. All older sequences stay archived in etcd
    for direct replay consumers.
    """
    window = max(2, int(policy.get('max_outstanding_ranges', 2)))
    retained: set[str] = set()
    for key, raw in request_index_rows.items():
        if not key.startswith('request-index/'):
            continue
        parts = key.split('/')
        if len(parts) != 3 or not parts[2].isdigit():
            continue
        pid, inc = parts[1], int(parts[2])
        if (pid, inc) in fenced_subjects:
            continue
        decoded = cbor.decode(raw)
        seq_hi = int(decoded['sequence'])
        live_seqs = {int(rep['request_seq']) for rep in decoded.get('replies', ())}
        scope = f'grants.{pid}.{inc}'
        for seq in range(max(0, seq_hi - window + 1), seq_hi + 1):
            if seq not in live_seqs:
                retained.add(S.rest('replay', 'grant-results', scope, seq))
    return retained


def legacy_grants_retained_complete_qs(grant_result_rows: dict[str, bytes],
                                       retained_result_keys: set[str]) -> tuple[set[str], set[str]]:
    """Return (complete_qs, archive_buckets) for retained archived grant results."""
    complete_qs: set[str] = set()
    buckets: set[str] = set()
    for key in retained_result_keys:
        raw = grant_result_rows.get(key)
        if raw is None:
            continue
        saved = cbor.decode(raw)
        grant = saved['range']
        rid = grant['range_id']
        part_count = int(grant['part_count'])
        for part in range(part_count):
            q = T.q_key('complete', rid, part)
            complete_qs.add(q)
            buckets.add(T.archive_bucket(q))
    return complete_qs, buckets


def legacy_grants_row_included(key: str, raw: bytes | None, *,
                               retained_result_keys: set[str],
                               retained_complete_qs: set[str],
                               preserve_training_archives: bool = False) -> bool:
    """Filter unbounded grants retention/archive rows out of legacy_home head cuts."""
    if key.startswith('op/'):
        return not key[3:].startswith(_LEGACY_GRANTS_OMITTED_OP_PREFIXES)
    if key.startswith('replay/grant-results/'):
        return key in retained_result_keys
    if key.startswith('replay/archive/'):
        if raw is None:
            return preserve_training_archives or bool(retained_complete_qs)
        try:
            entries = T.decode_archive_page(raw)
        except DynError:
            return False
        for entry in entries:
            q = entry.get('q')
            if not isinstance(q, str):
                continue
            if q in retained_complete_qs:
                return True
            if preserve_training_archives and q.startswith(_LEGACY_GRANTS_PRESERVED_ARCHIVE_PREFIXES):
                return True
        return False
    return True


V2_EFFECT_SOURCE_PREFIXES = {
    "ownership": ("native-fold-packet/", "op/native-fold-packet.", "native-trained-publication-time/", "native-trained-publication-receipt/", "native-original-verifier/", "native-first-publication-time/", "native-initial-origin", "native-initial-parent/", "native-initial-group/", "native-owner-bootstrap/", "op/native-initial-origin.", "op/native-owner-bootstrap.", "op/native-trained-verifier.", "op/native-fold-observation.", "op/native-trained-proof.", "op/native-first-verifier.", "op/native-first-proof.", "cpu-handoff-input/", "safe-point/", "capacity-copy", "reservation-copy/", "donor-slot/", "target-slot/", "terminal-slot/", "op/planner.", "op/copy.", "cpu-screen-cut", "cpu-work-batch/", "cpu-owner-", "op/cpu-owner-bootstrap.", "op/genesis-assignment.", "op/opening-ready.", "verifier/", "proof-", "candidate-proof/", "aggregation/", "root/aggregation/", "aggregation-decision/", "async-source/",
        "assignment/", "ready/", "receipt/", "relay-copy/", "revoke/", "revoke-ack/", "auth/", "sess/", "pterm/", "source/"),
    "services": ("native-faa-preparation/", "native-faa-origin/", "native-faa-assignment/", "native-faa-assignment-source/", "cpu-screen-cut", "aggregation/", "root/aggregation/", "cpu-work-batch/", "cpu-faa-work-cert/", "verification/", "aggregation-decision/", "async-source/", "reputation/", "faa-admit/", "replay/index/",
        "faa/", "faa-pending/", "faa-seed/", "faa-outcome/", "root/faa/", "opening-", "run-state", "readiness/", "ready/", "receipt/", "relay-copy/",
        "revoke/", "revoke-ack/", "auth/", "sess/", "pterm/", "source/", "clock/", "aggregate/"),
    "grants": ("productive-work/", "verification/", "issue/", "terminal-work/", "request-index/", "proven-window/", "native-budget/", "cpu-budget/", "cpu-work/", "cpu-work-observation/", "cpu-progress/",
        "auth/", "sess/", "pterm/", "source/", "clock/", "aggregate/", "shard-clock/", "revoke/", "revoke-ack/"),
    "members": ("native-retire-request/", "native-departure-proof/", "op/native-departure-proof.", "cpu-retire-request/", "cpu-departure-proof/", "terminal-slot/", "capacity-counter/", "capacity-reservation/", "op/capacity.", "op/cpu-capacity.", "op/fence.", "op/cpu-departure-proof.", "op/copy.", "revoke/", "revoke-ack/", "proven-window/", "source/"),
    "relays": ("relay-eligibility/", "relay-auth/", "relay-sess/", "relay-copy/", "auth/", "sess/", "pterm/", "source/", "revoke/", "revoke-ack/"),
    "placement": ("cpu-trunk-seed/", "trunk-parent/", "trunk-head/", "op/cpu-trunk-seed.",
        "ready/", "receipt/", "relay-copy/", "auth/", "sess/", "pterm/", "source/", "revoke/", "revoke-ack/"),
}
for _domain in S.DOMAINS:
    V2_EFFECT_SOURCE_PREFIXES[_domain] += ('src/member/',)
for _domain in ('members', 'ownership', 'grants', 'placement', 'services'):
    V2_EFFECT_SOURCE_PREFIXES[_domain] += tuple(p for p in
        ('relay-auth/', 'relay-sess/', 'relay-eligibility/', 'relay-copy/')
        if p not in V2_EFFECT_SOURCE_PREFIXES[_domain])


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


class BlobSink(Protocol):
    """Where CID-addressed head-closure bytes go (relay blob store / DHT provider)."""

    def put(self, cid: bytes, data: bytes) -> None: ...


class MemorySink:
    def __init__(self):
        self.blobs: dict[bytes, bytes] = {}
        self._lock = threading.Lock()

    def put(self, cid: bytes, data: bytes) -> None:
        if ids.cid(data) != cid:
            raise ValueError("blob does not hash to its CID")
        with self._lock:
            self.blobs[cid] = data

    def get(self, cid: bytes) -> bytes | None:
        return self.blobs.get(cid)



# Signed documents every head cites, with their B1.4 record names (dependency vector).
CITED_DOCS = (("relay_set_cid", "relay-set"), ("run_object_cid", "run-object"), ("crl_cid", "crl"),
              ("voter_list_cid", "voter-list"))
MAX_LINEAGE_GENERATION = 4    # B3.11.1: hop count above 4 ends the run


@dataclass
class SnapshotExport:
    revision: int
    snapshots: dict[str, bytes]           # ControlHead field -> canonical snapshot array bytes
    source_vector: bytes
    source_entries: list[dict]
    dependency_vector: bytes
    combined: bytes                       # B3.12.1 array of every exported element (SnapshotIndex.snapshot_cid)
    combined_count: int
    active_relays: list[bytes]            # canonical RelayRecord bytes with status=active at `revision`
    policy_bytes: bytes = b""             # services/0 PolicyCopy at `revision` (binds coherent_policy_generation)
    dependencies: list = field(default_factory=list)
    objects: dict[bytes, bytes] = field(default_factory=dict)

    def with_dependencies(self, dependencies: Iterable[tuple[bytes, str]]) -> SnapshotExport:
        """Attach the document inventory derived from these exact snapshot bytes."""
        dependencies = list(dependencies)
        return replace(self, dependencies=dependencies, dependency_vector=_dependency_vector(dependencies))


def _dependency_vector(dependencies):
    rows = cbor.sorted_iarray([dict(cid=cid, record=record) for cid, record in dependencies], ("cid",))
    return S.dependency_vector_bytes(rows)


def _source_key(domain, key, *, version, cpu_r1, sharded, raw=None):
    return (any(domain in domains and key.startswith(prefix) for domains, prefix in SNAPSHOT_SOURCES.values())
                or key in READ_SOURCE_KEYS.get(domain, ()) or key.startswith(READ_SOURCE_PREFIXES.get(domain, ()))
                or version == 2 and (key.startswith(V2_EFFECT_SOURCE_PREFIXES.get(domain, ()))
                    or services_replay_source(domain, key, raw))
                or cpu_r1 and (domain == 'members' and key.startswith(CPU_R1_SOURCE_PREFIXES)
                    or cpu_retirement_source(domain, key, raw))
                or version == 2 and key == 'policy'
                or domain == "relays" and key.startswith("relay/")
                or sharded and key in ("lineage", "genesis", "route", "policy"))


_LIGHT_HEAD_EXCLUDED_MEMBERS: tuple[str, ...] = (
    "part/",
    "sess/",
    "auth/",
    "pterm/",
    "liveness/",
    "liveness-delta/",
    "join/",
    "join-artifact/",
    "token/",
    "composer/",
    "open-admit/",
    "open-revoke/",
    "open-admit-req/",
    "cap-page/",
    "learner-fence/",
    "learner-session/",
    "learner-departed/",
    "admission-",
    "op/",
    "replay/",
    "source/",
)
_LIGHT_HEAD_EXCLUDED_GRANTS: tuple[str, ...] = (
    "grant-index/",
    "range/",
    "req/",
    "request-index/",
    "issue/",
    "native-budget/",
    "part/",
    "completion/",
    "completion-index/",
    "completed/",
    "completed-grant/",
    "op/",
    "replay/",
    "proven-window/",
    "terminal-work/",
    "archive/",
    "grant/",
    "age/",
    "age-copy/",
    "auth/",
    "sess/",
    "pterm/",
    "source/",
)
_LIGHT_HEAD_EXCLUDED_PROJ: tuple[str, ...] = (
    "auth/",
    "sess/",
    "pterm/",
    "source/auth/",
    "source/sess/",
    "source/pterm/",
)


def _founding_owner_pids(policy) -> frozenset[str]:
    """Return founding Tier-1 owner participant_ids from sealed native_initialization.owners (empty if none)."""
    if not isinstance(policy, dict):
        return frozenset()
    init = policy.get("native_initialization")
    if not isinstance(init, dict):
        return frozenset()
    owners = init.get("owners")
    if not isinstance(owners, (list, tuple)) or not owners:
        return frozenset()
    pids: set[str] = set()
    for entry in owners:
        if isinstance(entry, dict):
            pid = entry.get("participant_id")
            if isinstance(pid, str) and pid:
                pids.add(pid)
    return frozenset(pids)


def _key_subject_pid(key: str) -> str:
    parts = key.split("/", 2)
    return parts[1] if len(parts) >= 2 else ""


def light_head_excludes(policy, domain: str, key: str) -> bool:
    """True when (domain, key) is O(N) per-learner transient state omitted from light heads.

    Enabled when ``open_admission`` is sealed in ``policy`` and
    ``MESH_SCALE_LIGHT_HEADS != "0"`` (compatible with ``learner_tier`` enabled so
    owner rows remain bounded in mixed fleets up to 128+ owners). Preserves all
    O(1)/O(R) control rows, all ``fence/`` and ``revoke/`` safety rows, and (when
    founding Tier-1 owners are sealed in ``native_initialization.owners``) ONLY those
    founding owners' minimal opening/view rows while keeping all non-founding members,
    all Tier-2 learners, and all ``grants/0`` per-learner rows out of signed heads.
    """
    from . import open_admission as OA

    if not OA.light_heads_enabled(policy):
        return False
    founding = _founding_owner_pids(policy)
    if domain == "members":
        if founding and key.startswith(("part/", "sess/", "pterm/")) and _key_subject_pid(key) in founding:
            return False
        return key.startswith(_LIGHT_HEAD_EXCLUDED_MEMBERS)
    if domain == "grants":
        return key.startswith(_LIGHT_HEAD_EXCLUDED_GRANTS)
    if domain in ("ownership", "services"):
        if founding and key.startswith(("auth/", "pterm/")) and _key_subject_pid(key) in founding:
            return False
        return key.startswith(_LIGHT_HEAD_EXCLUDED_PROJ)
    if domain == "placement":
        return key.startswith(_LIGHT_HEAD_EXCLUDED_PROJ)
    return False


def _native_source_key(policy, domain, key):
    from mesh.control.native_checkpoint_source import enabled
    from mesh.control.native_faa_paging import checkpoint_samples
    from mesh.control.native_departure_policy import exports as departure
    from mesh.control.native_training_policy import exports as training
    from mesh.control.native_training_source import exports as training_source
    from mesh.control.native_owner_seal import exports as owner_seal
    from mesh.control.native_trunk_model import exports as trunk
    return ((domain == 'grants' and enabled(policy) and key.startswith((
                'native-canonical-checkpoint/', 'native-verification-assignment/', 'native-verification-result/')))
            or departure(policy, domain, key) or training(policy, domain, key) or training_source(policy, domain, key)
            or owner_seal(policy, domain, key) or trunk(policy, domain, key)
            or (checkpoint_samples(policy) and domain == 'services' and key.startswith('native-faa-work-cert/'))
            or ('native_ready_groups' in policy and domain == 'ownership' and key.startswith('native-ready-group/')))


def head_source_key_included(
    policy: Mapping[str, Any] | None,
    domain: str,
    key: str,
    *,
    version: int,
    cpu_r1: bool,
    sharded: bool,
    raw: bytes | None = None,
    include_relay_extra: bool = False,
) -> bool:
    """Single shared head inventory predicate used by publisher, receiver validator, and router (F4)."""
    if domain == "members" and key == "open-admit-log-head":
        from . import open_admission as _OA_h
        if _OA_h.is_enabled(policy):
            return True
    if domain == "members" and key.startswith("validator-set-link/"):
        # the validator set links of a run that seals rotation: every judge of the admission log's
        # head needs them beside it (absent the sealed key: not a row of any cut, as before)
        from . import validator_set as _VS_h
        return _VS_h.cut_exports(policy, domain, key)
    if grant_shard_counters_source_included(policy, domain, key):
        return True
    from . import learner_tier as _LT
    tier_on = _LT.is_enabled(policy)
    if tier_on and _LT.head_excludes_key(policy, domain, key):
        return False
    if tier_on and _LT.head_includes_key(policy, domain, key):
        return True
    if light_head_excludes(policy, domain, key):
        return False
    if _source_key(domain, key, version=version, cpu_r1=cpu_r1, sharded=sharded, raw=raw):
        return True
    if version == 2 and isinstance(policy, dict) and _native_source_key(policy, domain, key):
        return True
    if include_relay_extra and domain == "relays" and key.startswith(("relay/", "relay-auth/", "relay-sess/", "op/", "replay/")):
        return True
    return False


_LOG = logging.getLogger(__name__)
_LOGGED_HEAD_FLAGS: set[str] = set()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = default
    else:
        val = raw.strip().lower() not in ("0", "false", "off", "no")
    if name not in _LOGGED_HEAD_FLAGS:
        _LOGGED_HEAD_FLAGS.add(name)
        _LOG.info("head_cache_config %s=%s", name, "1" if val else "0")
    return val


def _archive_cache_enabled() -> bool:
    return _env_flag("MESH_HEAD_ARCHIVE_CACHE", True)


def _extended_archive_cache_enabled() -> bool:
    return _env_flag("MESH_HEAD_EXTENDED_ARCHIVE_CACHE", True)


def _archive_parallel_fetch_enabled() -> bool:
    return _env_flag("MESH_HEAD_ARCHIVE_PARALLEL_FETCH", True)


def _archive_fetch_workers() -> int:
    raw = os.environ.get("MESH_HEAD_ARCHIVE_FETCH_WORKERS", "").strip()
    try:
        n = int(raw) if raw else 8
    except ValueError:
        n = 8
    return max(1, min(16, n))


def archive_prewarm_enabled() -> bool:
    return _env_flag("MESH_HEAD_ARCHIVE_PREWARM", True)


def archive_prewarm_interval_s() -> float:
    raw = os.environ.get("MESH_HEAD_ARCHIVE_PREWARM_INTERVAL_S", "").strip()
    try:
        v = float(raw) if raw else 15.0
    except ValueError:
        v = 15.0
    return max(1.0, v)


def archive_prewarm_timeout_s() -> float:
    raw = os.environ.get("MESH_HEAD_ARCHIVE_PREWARM_TIMEOUT_S", "").strip()
    try:
        v = float(raw) if raw else 20.0
    except ValueError:
        v = 20.0
    return max(0.0, v)


def _reuse_verified_export_enabled() -> bool:
    return _env_flag("MESH_HEAD_REUSE_VERIFIED_EXPORT", True)


_EXPORT_PROVENANCE_LOCK = threading.Lock()
_EXPORT_PROVENANCE: weakref.WeakKeyDictionary[object, OrderedDict[tuple, tuple]] = weakref.WeakKeyDictionary()
_EXPORT_PROVENANCE_MAX = 16


def _export_provenance_key(run_id: str, exp: SnapshotExport) -> tuple:
    return (
        run_id,
        exp.revision,
        tuple((e["domain"], e["partition"], e["revision"]) for e in exp.source_entries),
    )


def _dependencies_fingerprint(dependencies: Iterable[tuple[bytes, str]]) -> tuple[tuple[bytes, str], ...]:
    return tuple((bytes(cid), str(rec)) for cid, rec in dependencies)


def _export_fingerprint(
    exp: SnapshotExport,
    *,
    dependencies: Iterable[tuple[bytes, str]] | None = None,
) -> tuple:
    deps = exp.dependencies if dependencies is None else dependencies
    return (
        sha256(exp.combined),
        sha256(exp.source_vector),
        exp.combined_count,
        sha256(exp.policy_bytes),
        tuple((k, sha256(v)) for k, v in sorted(exp.snapshots.items())),
        tuple((cid, sha256(raw)) for cid, raw in sorted(exp.objects.items())),
        tuple(sha256(r) for r in exp.active_relays),
        sha256(cbor.encode(exp.source_entries)),
        _dependencies_fingerprint(deps),
    )


def _record_export_provenance(store: object, run_id: str, exp: SnapshotExport) -> None:
    max_bytes = _cb.cache_budget_bytes("export_provenance")
    if max_bytes <= 0:
        try:
            with _EXPORT_PROVENANCE_LOCK:
                hist = _EXPORT_PROVENANCE.get(store)
                if hist is not None:
                    hist.clear()
        except TypeError:
            pass
        return
    try:
        pkey = _export_provenance_key(run_id, exp)
        fp = _export_fingerprint(exp, dependencies=())
        size_bytes = _cb.estimate_bytes(pkey, _max_depth=4) + _cb.estimate_bytes(fp, _max_depth=4)
        with _EXPORT_PROVENANCE_LOCK:
            hist = _EXPORT_PROVENANCE.get(store)
            if hist is None or not isinstance(hist, _cb.ByteBoundedOrderedDict):
                hist = _cb.ByteBoundedOrderedDict("export_provenance")
                _EXPORT_PROVENANCE[store] = hist
            hist.put_sized(
                pkey,
                fp,
                size_bytes,
                max_bytes=max_bytes,
                max_entries=_EXPORT_PROVENANCE_MAX,
            )
    except TypeError:
        # Store object is not weak-referenceable; skip provenance recording cleanly.
        return


def _matches_export_provenance(
    store: object,
    run_id: str,
    exp: SnapshotExport,
    *,
    expected_dependencies: Iterable[tuple[bytes, str]] | None = None,
) -> bool:
    if _cb.cache_budget_bytes("export_provenance") <= 0:
        return False
    try:
        pkey = _export_provenance_key(run_id, exp)
        with _EXPORT_PROVENANCE_LOCK:
            hist = _EXPORT_PROVENANCE.get(store)
            if hist is None:
                return False
            cached = hist.get(pkey)
            if cached is not None:
                hist.move_to_end(pkey)
        if cached is None or cached != _export_fingerprint(exp, dependencies=()):
            return False
        if expected_dependencies is not None:
            if _export_fingerprint(exp) != _export_fingerprint(exp, dependencies=expected_dependencies):
                return False
        return True
    except (TypeError, ValueError, KeyError, DynError):
        return False


_HEAD_PUBLISH_FAST_PATH_LOGGED = False
_VERIFIED_V2_POLICY_CLOSURES: _cb.ByteBoundedOrderedDict = _cb.ByteBoundedOrderedDict("policy_closures")
_VERIFIED_V2_POLICY_CLOSURES_LOCK = threading.Lock()
_VERIFIED_V2_POLICY_CLOSURES_MAX = 32


# Sealed relay tier policy: the value of a source row fetched once is kept under (key, modification
# revision) and not fetched again by a later export. A modification revision names one immutable
# version of a key in the control store (value, create revision, version and lease included), so the
# exported rows are byte for byte what a full fetch returns. Bounded by bytes, per store object.
_SOURCE_ROW_CACHE_BYTES = 64 << 20
_SOURCE_ROW_CACHE_LOCK = threading.Lock()
_SOURCE_ROW_CACHE: weakref.WeakKeyDictionary[object, list] = weakref.WeakKeyDictionary()


def _source_row_cache_enabled(policy) -> bool:
    return isinstance(policy, dict) and isinstance(policy.get('relay_tier_policy'), dict)


def _source_row_cache_used_bytes(store) -> int:
    with _SOURCE_ROW_CACHE_LOCK:
        entry = _SOURCE_ROW_CACHE.get(store)
        return 0 if entry is None else int(entry[1])


def _source_row_cache_take(store, wanted: dict[str, int]) -> dict[str, Row]:
    """Cached rows for {key: modification revision}; only exact matches."""
    out: dict[str, Row] = {}
    with _SOURCE_ROW_CACHE_LOCK:
        entry = _SOURCE_ROW_CACHE.get(store)
        if entry is None:
            return out
        rows = entry[0]
        for key, mod in wanted.items():
            hit = rows.get((key, mod))
            if hit is not None:
                rows.move_to_end((key, mod))
                out[key] = hit
    return out


def _source_row_cache_put(store, found: dict[str, Row]) -> None:
    with _SOURCE_ROW_CACHE_LOCK:
        entry = _SOURCE_ROW_CACHE.get(store)
        if entry is None:
            entry = [OrderedDict(), 0]
            try:
                _SOURCE_ROW_CACHE[store] = entry
            except TypeError:
                return
        rows = entry[0]
        for key, row in found.items():
            if row is None or not int(row.mod_revision):
                continue
            ck = (key, int(row.mod_revision))
            if ck in rows:
                continue
            rows[ck] = row
            entry[1] += 128 + len(key) + len(row.value or b"")
        while entry[1] > _SOURCE_ROW_CACHE_BYTES and rows:
            (old_key, _mod), old = rows.popitem(last=False)
            entry[1] -= 128 + len(old_key) + len(old.value or b"")


def head_publish_fast_path_enabled() -> bool:
    """Kill switch for S49 head import/publish fast path (default ON)."""
    global _HEAD_PUBLISH_FAST_PATH_LOGGED
    raw = os.environ.get("MESH_HEAD_PUBLISH_FAST_PATH", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _HEAD_PUBLISH_FAST_PATH_LOGGED:
        _HEAD_PUBLISH_FAST_PATH_LOGGED = True
        _LOG.info("HEAD_PUBLISH_FAST_PATH enabled=%d env=%r", int(enabled), raw)
    return enabled


def log_head_cache_config() -> None:
    _LOG.info(
        "head_cache_startup archive_cache=%d extended_archive_cache=%d parallel_fetch=%d "
        "fetch_workers=%d prewarm=%d prewarm_interval_s=%.1f prewarm_timeout_s=%.1f "
        "reuse_verified_export=%d fast_path=%d cache_max=%d",
        int(_archive_cache_enabled()),
        int(_extended_archive_cache_enabled()),
        int(_archive_parallel_fetch_enabled()),
        _archive_fetch_workers(),
        int(archive_prewarm_enabled()),
        archive_prewarm_interval_s(),
        archive_prewarm_timeout_s(),
        int(_reuse_verified_export_enabled()),
        int(head_publish_fast_path_enabled()),
        int(_SERVICES_ARCHIVE_CACHE_MAX),
    )


def _legacy_grants_preserved_archive_page(_suffix: str, raw: bytes) -> bool:
    try:
        entries = T.decode_archive_page(raw)
    except DynError:
        return False
    return any(
        isinstance(entry.get("q"), str)
        and entry["q"].startswith(_LEGACY_GRANTS_PRESERVED_ARCHIVE_PREFIXES)
        for entry in entries
    )


_SERVICES_ARCHIVE_CACHE_LOCK = threading.Lock()
_SERVICES_ARCHIVE_CACHES: weakref.WeakKeyDictionary[
    EtcdControlStore, OrderedDict[str, tuple[int, int, int, str, Row | None]]
] = weakref.WeakKeyDictionary()
_SERVICES_ARCHIVE_CURSORS: weakref.WeakKeyDictionary[
    EtcdControlStore, dict[str, tuple[int, dict[str, Row]]]
] = weakref.WeakKeyDictionary()
_SERVICES_ARCHIVE_CACHE_MAX = 250_000
_KEYS_ONLY_PAGE = 10_000
_INCREMENTAL_SCAN_LOGGED = False


def incremental_archive_scan_enabled() -> bool:
    """Kill switch for O(1) incremental services/grants archive scans (default ON)."""
    global _INCREMENTAL_SCAN_LOGGED
    raw = os.environ.get("MESH_HEAD_INCREMENTAL_ARCHIVE_SCAN", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _INCREMENTAL_SCAN_LOGGED:
        _INCREMENTAL_SCAN_LOGGED = True
        log.info("HEAD_INCREMENTAL_ARCHIVE_SCAN enabled=%s env=%r", int(enabled), raw)
    return enabled


def _supports_bounded_range(store: object) -> bool:
    if not isinstance(store, EtcdControlStore):
        return False
    return hasattr(store, "endpoints") or (type(store).range is not EtcdControlStore.range)


def _range_prefix_excluding(
    store: EtcdControlStore,
    prefix: str,
    exclude_subprefixes: Sequence[str],
    *,
    revision: int,
    page: int,
    keys_only: bool = True,
    batched: bool = False,
    spans_out: list | None = None,
) -> list[Row]:
    """Scan ``prefix`` excluding lexicographically ordered subprefixes in O(1) extra RPCs.

    ``batched`` (sealed ``relay_tier_policy.head_sections.batched_inventory``, pinned revision only): the
    ranges between the excluded subprefixes are read in one read-only transaction instead of one request
    each; the rows are the same rows in the same order.

    ``spans_out`` (with ``batched``; sealed ``relay_tier_policy.wide_area.head_reads_together``): the
    ranges are not read here but appended to this list and nothing is returned: the caller reads the
    ranges of every partition in one request (``_read_inventory_together``).
    """
    base_b = prefix.encode()
    end_b = prefix_end(base_b)
    excluded = sorted(
        (
            (prefix + sub).encode(),
            prefix_end((prefix + sub).encode()),
        )
        for sub in exclude_subprefixes
    )
    out: list[Row] = []
    cur = base_b
    if batched and revision and hasattr(store, "ranges_bounded"):
        spans = []
        for ex_start, ex_end in excluded:
            if ex_start > cur:
                spans.append((cur, min(ex_start, end_b)))
            if ex_end > cur:
                cur = ex_end
        if cur < end_b:
            spans.append((cur, end_b))
        if spans_out is not None:
            spans_out.extend(spans)
            return out
        for rows in store.ranges_bounded(spans, revision=revision, page=page, keys_only=keys_only, max_ops=64):
            out.extend(rows)
        return out
    for ex_start, ex_end in excluded:
        if ex_start > cur:
            rows, actual = store.range_bounded(
                cur, min(ex_start, end_b), revision=revision, page=page, keys_only=keys_only
            )
            if actual != revision:
                raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory revision differs")
            out.extend(rows)
        if ex_end > cur:
            cur = ex_end
    if cur < end_b:
        rows, actual = store.range_bounded(
            cur, end_b, revision=revision, page=page, keys_only=keys_only
        )
        if actual != revision:
            raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory revision differs")
        out.extend(rows)
    return out


def evict_archive_cache_keys(store: object, keys: Iterable[str]) -> int:
    """Immediately remove deleted/pruned archive page keys from per-store head caches."""
    key_list = [k for k in keys if isinstance(k, str)]
    if not key_list:
        return 0
    raw_store = (
        store.store
        if hasattr(store, "store") and isinstance(getattr(store, "store"), EtcdControlStore)
        else store
    )
    removed = 0
    targets = (store,) if raw_store is store else (store, raw_store)
    with _SERVICES_ARCHIVE_CACHE_LOCK:
        for target in targets:
            try:
                cache = _SERVICES_ARCHIVE_CACHES.get(target)
            except TypeError:
                cache = None
            if cache is not None:
                for k in key_list:
                    if cache.pop(k, None) is not None:
                        removed += 1
            try:
                cursors = _SERVICES_ARCHIVE_CURSORS.get(target)
            except TypeError:
                cursors = None
            if cursors is not None:
                to_drop = [
                    pfx
                    for pfx, (_rev, kept_map) in cursors.items()
                    if any(k in kept_map for k in key_list)
                ]
                for pfx in to_drop:
                    cursors.pop(pfx, None)
    return removed


def prune_missing_archive_cache_keys(
    store: object, prefix: str, live_keys: set[str] | frozenset[str]
) -> int:
    """Evict cached entries under ``prefix`` that no longer appear in a full prefix listing."""
    raw_store = (
        store.store
        if hasattr(store, "store") and isinstance(getattr(store, "store"), EtcdControlStore)
        else store
    )
    removed = 0
    targets = (store,) if raw_store is store else (store, raw_store)
    with _SERVICES_ARCHIVE_CACHE_LOCK:
        for target in targets:
            try:
                cache = _SERVICES_ARCHIVE_CACHES.get(target)
            except TypeError:
                cache = None
            if cache is None:
                continue
            dead = [k for k in cache if k.startswith(prefix) and k not in live_keys]
            for k in dead:
                cache.pop(k, None)
                removed += 1
    return removed


def _archive_cursor_size_bytes(arch_prefix: str, kept_map: dict[str, Row]) -> int:
    total = 128 + len(arch_prefix)
    for k, row in kept_map.items():
        total += 64 + len(k) + _cb.estimate_row_bytes(row)
    return total


def _archive_entry_size_bytes(key: str, predicate_tag: str, val: Row | None) -> int:
    return 192 + len(key) + len(predicate_tag) + (_cb.estimate_row_bytes(val) if val is not None else 0)


def _store_archive_cursor(store: EtcdControlStore, arch_prefix: str, revision: int, kept: dict[str, Row]) -> None:
    max_bytes = _cb.cache_budget_bytes("archive_cursors")
    with _SERVICES_ARCHIVE_CACHE_LOCK:
        cursors = _SERVICES_ARCHIVE_CURSORS.get(store)
        if max_bytes <= 0:
            if cursors is not None:
                cursors.clear()
            return
        if cursors is None or not isinstance(cursors, _cb.ByteBoundedOrderedDict):
            cursors = _cb.ByteBoundedOrderedDict("archive_cursors")
            _SERVICES_ARCHIVE_CURSORS[store] = cursors
        existing = cursors.get(arch_prefix)
        if existing is None or revision >= existing[0]:
            kept_copy = dict(kept)
            cost = _archive_cursor_size_bytes(arch_prefix, kept_copy)
            cursors.put_sized(arch_prefix, (revision, kept_copy), cost, max_bytes=max_bytes)


def resolve_services_archive_rows(
    store: EtcdControlStore,
    partition: S.Partition,
    *,
    revision: int,
    batch_size: int,
) -> dict[str, Row]:
    """Resolve services/*/replay/archive/* rows in O(delta) via etcd min_mod_revision.

    Mathematically identical to a full prefix scan:
    - Any key absent from ``kept`` at ``cursor_rev`` cannot satisfy ``services_replay_source``
      at ``revision > cursor_rev`` unless modified in ``(cursor_rev, revision]``, which
      ``min_mod_revision=cursor_rev + 1`` is guaranteed to return.
    - Any key present in ``kept`` at ``cursor_rev`` and absent from ``delta`` is verified
      at ``revision`` via ``get_many`` so deletions are also detected accurately.
    """
    arch_prefix = partition.key("replay/archive/")
    cursor_budget = _cb.cache_budget_bytes("archive_cursors")
    use_inc = (
        _archive_cache_enabled()
        and incremental_archive_scan_enabled()
        and _supports_bounded_range(store)
        and cursor_budget > 0
    )
    if use_inc:
        with _SERVICES_ARCHIVE_CACHE_LOCK:
            cursors = _SERVICES_ARCHIVE_CURSORS.get(store)
            cursor = cursors.get(arch_prefix) if cursors is not None else None
            if cursor is not None and isinstance(cursors, _cb.ByteBoundedOrderedDict):
                cursors.move_to_end(arch_prefix)
        if cursor is not None:
            cursor_rev, prev_kept = cursor
            if revision == cursor_rev:
                return dict(prev_kept)
            if revision > cursor_rev:
                delta, actual = store.range_prefix(
                    arch_prefix,
                    revision=revision,
                    page=_KEYS_ONLY_PAGE,
                    min_mod_revision=cursor_rev + 1,
                )
                if actual != revision:
                    raise DynError(DynStatus.REFUSED_RECEIPT, "services archive delta revision differs")
                delta_keys = {r.key for r in delta}
                next_kept: dict[str, Row] = {}
                verify_keys = [k for k in prev_kept if k not in delta_keys]
                if verify_keys:
                    step = max(1, int(batch_size))
                    for off in range(0, len(verify_keys), step):
                        grp = verify_keys[off:off + step]
                        found, v_actual = store.get_many(grp, revision=revision)
                        if v_actual != revision:
                            raise DynError(DynStatus.REFUSED_RECEIPT, "services archive verify revision differs")
                        for k in grp:
                            row = found.get(k)
                            if row is not None and services_replay_source("services", partition.suffix_of(row.key), raw=row.value):
                                next_kept[k] = row
                for row in delta:
                    if services_replay_source("services", partition.suffix_of(row.key), raw=row.value):
                        next_kept[row.key] = row
                _store_archive_cursor(store, arch_prefix, revision, next_kept)
                return next_kept
    inv, actual = store.range_prefix(
        arch_prefix,
        revision=revision,
        page=_KEYS_ONLY_PAGE,
        keys_only=True,
    )
    if actual != revision:
        raise DynError(DynStatus.REFUSED_RECEIPT, "services archive inventory revision differs")
    if _archive_cache_enabled():
        prune_missing_archive_cache_keys(store, arch_prefix, {r.key for r in inv})
    kept = fetch_filtered_services_archive_rows(
        store,
        [(r, partition.suffix_of(r.key)) for r in inv],
        revision=revision,
        batch_size=batch_size,
    )
    if use_inc:
        _store_archive_cursor(store, arch_prefix, revision, kept)
    return kept


def fetch_filtered_archive_rows(
    store: EtcdControlStore,
    archive_items: list[tuple[Row, str]],
    *,
    revision: int,
    batch_size: int,
    predicate: Callable[[str, bytes], bool],
    predicate_tag: str = "",
    use_cache: bool | None = None,
    max_workers: int | None = None,
) -> dict[str, Row]:
    """Resolve archive/replay rows via an MVCC-immutable page-key cache.

    In etcd MVCC, a key's bytes for a fixed (mod_revision, version, create_revision) are immutable;
    any rewrite strictly advances mod_revision and version, replacing the superseded entry in place
    under the page key. Returns only pages for which ``predicate(suffix, row.value)`` is true.
    """
    if not archive_items:
        return {}
    max_bytes = _cb.cache_budget_bytes("archive_cache")
    cache_enabled = (_archive_cache_enabled() if use_cache is None else bool(use_cache)) and max_bytes > 0
    kept: dict[str, Row] = {}
    to_fetch: list[tuple[Row, str, bool]] = []
    if cache_enabled:
        with _SERVICES_ARCHIVE_CACHE_LOCK:
            cache = _SERVICES_ARCHIVE_CACHES.get(store)
            if cache is None or not isinstance(cache, _cb.ByteBoundedOrderedDict):
                cache = _cb.ByteBoundedOrderedDict("archive_cache")
                _SERVICES_ARCHIVE_CACHES[store] = cache
            for inv_row, suffix in archive_items:
                cacheable = inv_row.mod_revision > 0 and inv_row.version > 0
                if cacheable:
                    entry = cache.get(inv_row.key)
                    if (
                        entry is not None
                        and entry[0] == inv_row.mod_revision
                        and entry[1] == inv_row.version
                        and entry[2] == inv_row.create_revision
                        and entry[3] == predicate_tag
                    ):
                        cache.move_to_end(inv_row.key)
                        if entry[4] is not None:
                            kept[inv_row.key] = entry[4]
                        continue
                to_fetch.append((inv_row, suffix, cacheable))
    else:
        if max_bytes <= 0:
            with _SERVICES_ARCHIVE_CACHE_LOCK:
                cache = _SERVICES_ARCHIVE_CACHES.get(store)
                if cache is not None:
                    cache.clear()
        to_fetch = [(inv_row, suffix, False) for inv_row, suffix in archive_items]
    if not to_fetch:
        return kept
    step = max(1, int(batch_size))
    chunks = [to_fetch[off:off + step] for off in range(0, len(to_fetch), step)]
    has_req_ctx = hasattr(store, "_local") and hasattr(store, "request_context")
    req_deadline, req_cancelled = store.request_context if has_req_ctx else (None, None)

    def _fetch_chunk(
        chunk: list[tuple[Row, str, bool]],
        *,
        propagate_ctx: bool = False,
    ) -> tuple[dict[str, Row], list[tuple[Row, Row | None]]]:
        grp = [inv_row.key for inv_row, _, _ in chunk]
        if propagate_ctx and has_req_ctx and (req_cancelled is not None or req_deadline is not None):
            with store.request_cancellation(req_cancelled):
                if req_deadline is not None:
                    with store.request_deadline(req_deadline):
                        found, actual = store.get_many(grp, revision=revision)
                else:
                    found, actual = store.get_many(grp, revision=revision)
        else:
            found, actual = store.get_many(grp, revision=revision)
        if actual != revision or any(found.get(k) is None or found[k].key != k for k in grp):
            raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
        chunk_kept: dict[str, Row] = {}
        chunk_updates: list[tuple[Row, Row | None]] = []
        for inv_row, suffix, cacheable in chunk:
            row = found[inv_row.key]
            if predicate(suffix, row.value):
                chunk_kept[row.key] = row
                if cacheable:
                    chunk_updates.append((inv_row, row))
            elif cacheable:
                chunk_updates.append((inv_row, None))
        return chunk_kept, chunk_updates

    workers = (
        _archive_fetch_workers()
        if max_workers is None
        else max(1, min(16, int(max_workers)))
    )
    fetched_updates: list[tuple[Row, Row | None]] = []
    if len(chunks) > 1 and workers > 1 and _archive_parallel_fetch_enabled():
        with ThreadPoolExecutor(
            max_workers=min(workers, len(chunks)),
            thread_name_prefix="head-archive-fetch",
        ) as pool:
            results = list(pool.map(lambda ch: _fetch_chunk(ch, propagate_ctx=True), chunks))
        for chunk_kept, chunk_updates in results:
            kept.update(chunk_kept)
            fetched_updates.extend(chunk_updates)
    else:
        for chunk in chunks:
            chunk_kept, chunk_updates = _fetch_chunk(chunk, propagate_ctx=False)
            kept.update(chunk_kept)
            fetched_updates.extend(chunk_updates)
    if cache_enabled and fetched_updates:
        live_keys = {inv_row.key for inv_row, _ in archive_items}
        max_entries = max(1, int(_SERVICES_ARCHIVE_CACHE_MAX))
        batch_items = [
            (
                inv_row.key,
                (inv_row.mod_revision, inv_row.version, inv_row.create_revision, predicate_tag, val),
                _archive_entry_size_bytes(inv_row.key, predicate_tag, val),
            )
            for inv_row, val in fetched_updates
        ]
        with _SERVICES_ARCHIVE_CACHE_LOCK:
            cache = _SERVICES_ARCHIVE_CACHES.get(store)
            if cache is None or not isinstance(cache, _cb.ByteBoundedOrderedDict):
                cache = _cb.ByteBoundedOrderedDict("archive_cache")
                _SERVICES_ARCHIVE_CACHES[store] = cache
            cache.put_sized_batch(
                batch_items,
                max_bytes=max_bytes,
                max_entries=max_entries,
                pin_keys=live_keys,
            )
    return kept


def fetch_filtered_services_archive_rows(
    store: EtcdControlStore,
    archive_items: list[tuple[Row, str]],
    *,
    revision: int,
    batch_size: int,
    max_workers: int | None = None,
) -> dict[str, Row]:
    """Resolve services/*/replay/archive/* rows via the MVCC-immutable page-key cache."""
    return fetch_filtered_archive_rows(
        store,
        archive_items,
        revision=revision,
        batch_size=batch_size,
        predicate=lambda suffix, raw: services_replay_source("services", suffix, raw=raw),
        predicate_tag="services",
        max_workers=max_workers,
    )


def _legacy_grants_needed_buckets_for_part(
    raw_store: EtcdControlStore,
    p: S.Partition,
    policy: dict,
    *,
    revision: int,
    batch_size: int,
) -> set[str]:
    """Compute legacy_home needed grants archive buckets for partition ``p`` at ``revision``."""
    fence_inv, actual = raw_store.range_prefix(
        p.key("fence/"), revision=revision, page=_KEYS_ONLY_PAGE, keys_only=True
    )
    if actual != revision:
        raise DynError(DynStatus.REFUSED_RECEIPT, "grants fence warm revision differs")
    req_rows, actual = raw_store.range_prefix(
        p.key("request-index/"), revision=revision, page=_KEYS_ONLY_PAGE, keys_only=False
    )
    if actual != revision:
        raise DynError(DynStatus.REFUSED_RECEIPT, "grants request-index warm revision differs")
    fenced = legacy_grants_fenced_subjects(p.suffix_of(r.key) for r in fence_inv)
    req_map = {p.suffix_of(r.key): r.value for r in req_rows}
    retained = legacy_grants_retained_window(policy, req_map, fenced)
    if not retained:
        return set()
    res_map: dict[str, bytes] = {}
    sorted_ret = sorted(retained)
    step = max(1, int(batch_size))
    for off in range(0, len(sorted_ret), step):
        sufs = sorted_ret[off:off + step]
        fks = [p.key(s) for s in sufs]
        found, actual = raw_store.get_many(fks, revision=revision)
        if actual != revision:
            raise DynError(DynStatus.REFUSED_RECEIPT, "grants retained results warm revision differs")
        for s, fk in zip(sufs, fks):
            row = found.get(fk)
            if row is not None:
                res_map[s] = row.value
    if not res_map:
        return set()
    _, buckets = legacy_grants_retained_complete_qs(res_map, retained)
    return buckets


def warm_archive_cache(
    store: EtcdControlStore,
    run_id: str,
    *,
    revision: int = 0,
    parts: Iterable[S.Partition] | None = None,
    max_workers: int | None = None,
) -> dict[str, int]:
    """Pre-populate the per-store archive filter cache outside the head publish path.

    Intended to be called on a background timer by every relay (leader and standbys) and once
    before a relay campaigns for heads leadership, so a restart or leader change never hits
    a cold O(pages) body fetch on its first head publish.
    """
    raw_store = store.store if hasattr(store, "store") and isinstance(getattr(store, "store"), EtcdControlStore) else store
    if not _archive_cache_enabled() or not isinstance(raw_store, EtcdControlStore):
        return {"revision": 0, "scanned": 0, "kept": 0}
    part_list = tuple(parts) if parts is not None else tuple(getattr(raw_store, "partitions", S.all_partitions(run_id)))
    batch_sz = T.Txn(S.Partition(run_id, "services")).max_ops
    ext_cache = _extended_archive_cache_enabled()
    for attempt in range(3):
        try:
            cut = revision or raw_store.revision()
            scanned = 0
            kept_total = 0
            policy: dict = {}
            if ext_cache:
                pol_row, _ = raw_store.get(S.Partition(run_id, "services").key("policy"), revision=cut)
                if pol_row is not None:
                    policy = S.POLICY_COPIES.decode(pol_row.value)
            cpu_r1_active = cpu_r1_export(policy)
            legacy_grants = legacy_grants_cut_enabled(policy)
            preserve_training = legacy_grants_archive_scan_required(policy) if legacy_grants else False
            for p in part_list:
                if p.domain == "services":
                    arch_prefix = p.key("replay/archive/")
                    inv, actual = raw_store.range_prefix(
                        arch_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                    )
                    if actual != cut:
                        raise DynError(DynStatus.REFUSED_RECEIPT, "services archive warm revision differs")
                    prune_missing_archive_cache_keys(raw_store, arch_prefix, {r.key for r in inv})
                    kept: dict[str, Row] = {}
                    if inv:
                        scanned += len(inv)
                        kept = fetch_filtered_services_archive_rows(
                            raw_store,
                            [(r, p.suffix_of(r.key)) for r in inv],
                            revision=cut,
                            batch_size=batch_sz,
                            max_workers=max_workers,
                        )
                        kept_total += len(kept)
                    if incremental_archive_scan_enabled() and _supports_bounded_range(raw_store):
                        _store_archive_cursor(raw_store, arch_prefix, cut, kept)
                elif ext_cache and p.domain in ("ownership", "placement", "members") and cpu_r1_active:
                    arch_prefix = p.key("replay/archive/")
                    inv, actual = raw_store.range_prefix(
                        arch_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                    )
                    if actual != cut:
                        raise DynError(DynStatus.REFUSED_RECEIPT, f"{p.domain} archive warm revision differs")
                    prune_missing_archive_cache_keys(raw_store, arch_prefix, {r.key for r in inv})
                    if inv:
                        scanned += len(inv)
                        if p.domain == "members":
                            pred, tag = (lambda _s, _raw: True), "keep_all"
                        else:
                            dom = p.domain
                            pred, tag = (
                                lambda s, raw, _d=dom: cpu_retirement_source(_d, s, raw=raw)
                            ), f"cpu_retire:{dom}"
                        kept = fetch_filtered_archive_rows(
                            raw_store,
                            [(r, p.suffix_of(r.key)) for r in inv],
                            revision=cut,
                            batch_size=batch_sz,
                            predicate=pred,
                            predicate_tag=tag,
                            max_workers=max_workers,
                        )
                        kept_total += len(kept)
                elif ext_cache and p.domain == "grants":
                    if not legacy_grants:
                        arch_prefix = p.key("replay/archive/")
                        inv, actual = raw_store.range_prefix(
                            arch_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                        )
                        if actual != cut:
                            raise DynError(DynStatus.REFUSED_RECEIPT, "grants archive warm revision differs")
                        prune_missing_archive_cache_keys(raw_store, arch_prefix, {r.key for r in inv})
                        if inv:
                            scanned += len(inv)
                            kept = fetch_filtered_archive_rows(
                                raw_store,
                                [(r, p.suffix_of(r.key)) for r in inv],
                                revision=cut,
                                batch_size=batch_sz,
                                predicate=lambda _s, _raw: True,
                                predicate_tag="keep_all",
                                max_workers=max_workers,
                            )
                            kept_total += len(kept)
                    else:
                        buckets = _legacy_grants_needed_buckets_for_part(
                            raw_store, p, policy, revision=cut, batch_size=batch_sz
                        )
                        if preserve_training:
                            arch_prefix = p.key("replay/archive/")
                            inv, actual = raw_store.range_prefix(
                                arch_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                            )
                            if actual != cut:
                                raise DynError(DynStatus.REFUSED_RECEIPT, "grants archive warm revision differs")
                            prune_missing_archive_cache_keys(raw_store, arch_prefix, {r.key for r in inv})
                            if inv:
                                scanned += len(inv)
                                need_items: list[tuple[Row, str]] = []
                                pres_items: list[tuple[Row, str]] = []
                                for r in inv:
                                    suf = p.suffix_of(r.key)
                                    aparts = suf.split("/")
                                    if len(aparts) == 4 and aparts[2] in buckets:
                                        need_items.append((r, suf))
                                    else:
                                        pres_items.append((r, suf))
                                if need_items:
                                    kept_total += len(
                                        fetch_filtered_archive_rows(
                                            raw_store,
                                            need_items,
                                            revision=cut,
                                            batch_size=batch_sz,
                                            predicate=lambda _s, _raw: True,
                                            predicate_tag="keep_all",
                                            max_workers=max_workers,
                                        )
                                    )
                                if pres_items:
                                    kept_total += len(
                                        fetch_filtered_archive_rows(
                                            raw_store,
                                            pres_items,
                                            revision=cut,
                                            batch_size=batch_sz,
                                            predicate=_legacy_grants_preserved_archive_page,
                                            predicate_tag="grants_preserved",
                                            max_workers=max_workers,
                                        )
                                    )
                        elif buckets:
                            for b in sorted(buckets):
                                bucket_prefix = p.key(f"replay/archive/{b}/")
                                inv, actual = raw_store.range_prefix(
                                    bucket_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                                )
                                if actual != cut:
                                    raise DynError(
                                        DynStatus.REFUSED_RECEIPT, "grants archive bucket warm revision differs"
                                    )
                                prune_missing_archive_cache_keys(raw_store, bucket_prefix, {r.key for r in inv})
                                if inv:
                                    scanned += len(inv)
                                    kept_total += len(
                                        fetch_filtered_archive_rows(
                                            raw_store,
                                            [(r, p.suffix_of(r.key)) for r in inv],
                                            revision=cut,
                                            batch_size=batch_sz,
                                            predicate=lambda _s, _raw: True,
                                            predicate_tag="keep_all",
                                            max_workers=max_workers,
                                        )
                                    )
            return {"revision": cut, "scanned": scanned, "kept": kept_total}
        except Compacted:
            if revision != 0 or attempt == 2:
                raise
    return {"revision": 0, "scanned": 0, "kept": 0}


def _physical_source_rows(store, run_id, parts, revision):
    root = f"/{run_id}/"
    if not isinstance(store, EtcdControlStore):
        return store.range_prefix(root, revision=revision)
    for attempt in range(3):
        try:
            return _physical_source_rows_once(store, run_id, parts, revision)
        except Compacted:
            if revision != 0 or attempt == 2:
                raise


def _read_inventory_together(store, inventory, spans, placed, cut):
    """The key ranges of every partition in one request per 64 ranges at revision ``cut``; each partition's
    rows go where its own request would have put them."""
    read = store.ranges_bounded(spans, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True, max_ops=64)
    out: list[Row] = []
    taken = 0
    for position, first, count in placed:
        out.extend(inventory[taken:position])
        taken = position
        for rows in read[first:first + count]:
            out.extend(rows)
    out.extend(inventory[taken:])
    return out


def _physical_source_rows_once(store, run_id, parts, revision):
    root = f"/{run_id}/"
    partitions = {(p.domain, p.partition): p for p in parts}
    policy_key = S.Partition(run_id, 'services').key('policy')
    prefetched: dict[str, Row] = {}
    batch = T.Txn(S.Partition(run_id, "services")).max_ops
    use_incremental = _archive_cache_enabled() and incremental_archive_scan_enabled() and _supports_bounded_range(store)
    if use_incremental:
        policy_row, hdr_rev = store.get(policy_key, revision=revision)
        if revision:
            if hdr_rev < revision:
                raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot policy revision differs")
            cut = revision
        else:
            cut = hdr_rev
        policy = S.POLICY_COPIES.decode(policy_row.value) if policy_row is not None else {}
        if policy_row is not None:
            prefetched[policy_key] = policy_row
        legacy_grants = legacy_grants_cut_enabled(policy)
        preserve_training = legacy_grants_archive_scan_required(policy) if legacy_grants else False
        from . import learner_tier as _LT, open_admission as OA
        learner_tier_on = _LT.is_enabled(policy)
        light_heads = OA.light_heads_enabled(policy)
        from . import head_sections as _HSEC
        batched_inventory = bool((_HSEC.settings(policy) or {}).get("batched_inventory"))
        founding_owners = _founding_owner_pids(policy) if light_heads else frozenset()
        proj_excl_for_owners = tuple(
            p for p in _LIGHT_HEAD_EXCLUDED_PROJ if p not in ("auth/", "pterm/")
        )
        mem_excl_for_owners = tuple(
            p for p in _LIGHT_HEAD_EXCLUDED_MEMBERS if p not in ("part/", "sess/", "pterm/")
        )
        inventory: list[Row] = []
        # Sealed relay_tier_policy.wide_area.head_reads_together (with batched_inventory): the key ranges of
        # ALL partitions are read in one read-only transaction per 64 ranges at the pinned revision, instead
        # of one per partition. The rows are the same rows; they are put in the inventory in the same
        # order (partition by partition), after the loop.
        from . import wide_area as _WAREA
        together: list | None = (
            [] if batched_inventory and cut and hasattr(store, "ranges_bounded")
            and _WAREA.value(policy, "head_reads_together") else None)
        together_at: list[tuple[int, int, int]] = []        # (position in the inventory, first range, ranges)
        for p in parts:
            _before = len(together) if together is not None else 0
            if together is not None:
                together_at.append((len(inventory), _before, 0))
            if p.domain == "services":
                excl_s = (
                    ("heads/delivery/", "replay/archive/", *(proj_excl_for_owners if founding_owners else _LIGHT_HEAD_EXCLUDED_PROJ))
                    if light_heads
                    else ("heads/delivery/", "replay/archive/")
                )
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        excl_s,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif p.domain == "ownership" and light_heads:
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        proj_excl_for_owners if founding_owners else _LIGHT_HEAD_EXCLUDED_PROJ,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif p.domain == "placement" and light_heads:
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        _LIGHT_HEAD_EXCLUDED_PROJ,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif p.domain == "grants" and (learner_tier_on or light_heads):
                excl_g = (
                    tuple(sorted(set(_LT.LEARNER_EXCLUDED_GRANTS_PREFIXES) | (set(_LIGHT_HEAD_EXCLUDED_GRANTS) if light_heads else set())))
                    if learner_tier_on
                    else _LIGHT_HEAD_EXCLUDED_GRANTS
                )
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        excl_g,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif p.domain == "members" and (learner_tier_on or light_heads):
                _base_light_m = mem_excl_for_owners if founding_owners else _LIGHT_HEAD_EXCLUDED_MEMBERS
                excl_m = (
                    tuple(sorted(set(_LT.LEARNER_EXCLUDED_MEMBERS_PREFIXES) | (set(_base_light_m) if light_heads else set())))
                    if learner_tier_on
                    else _base_light_m
                )
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        excl_m,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif p.domain == "grants" and legacy_grants:
                excl = ["replay/grant-results/"]
                if not preserve_training:
                    excl.append("replay/archive/")
                inventory.extend(
                    _range_prefix_excluding(
                        store,
                        p.prefix,
                        excl,
                        revision=cut,
                        page=_KEYS_ONLY_PAGE,
                        keys_only=True,
                        batched=batched_inventory,
                        spans_out=together,
                    )
                )
            elif together is not None:
                together.append((p.prefix.encode(), prefix_end(p.prefix.encode())))
            else:
                prows, pactual = store.range_prefix(
                    p.prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                )
                if pactual != cut:
                    raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot partition inventory revision differs")
                inventory.extend(prows)
            if together is not None:
                together_at[-1] = (together_at[-1][0], _before, len(together) - _before)
        if together:
            inventory = _read_inventory_together(store, inventory, together, together_at, cut)
    else:
        # Header revision of the first page pins this inventory and every value
        # read below. Even an independent re-export at an old revision must go
        # back to etcd (and refuse compaction). Delivery history is never loaded
        # just to discard its bytes. Use the union of all supported inventories
        # until the actual services policy in this same cut determines selection.
        inventory, cut = store.range_prefix(root, revision=revision, page=_KEYS_ONLY_PAGE, keys_only=True)
        policy = {}
        if any(row.key == policy_key for row in inventory):
            selected, actual = store.get_many([policy_key], revision=cut)
            policy_row = selected[policy_key]
            if actual != cut or policy_row is None or policy_row.key != policy_key:
                raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot policy differs at its pinned revision")
            policy = S.POLICY_COPIES.decode(policy_row.value)
        legacy_grants = legacy_grants_cut_enabled(policy)
        preserve_training = legacy_grants_archive_scan_required(policy) if legacy_grants else False
        from . import learner_tier as _LT
        learner_tier_on = _LT.is_enabled(policy)
    retained_results_by_part: dict[str, set[str]] = {}
    needed_buckets_by_part: dict[str, set[str]] = {}
    if legacy_grants:
        inv_keys = {row.key for row in inventory}
        grants_fences: dict[str, list[str]] = {}
        req_idx_keys: list[tuple[str, str, str]] = []
        for row in inventory:
            domain, part = row.key[len(root):].split("/", 2)[:2]
            if domain != "grants" or (domain, part) not in partitions:
                continue
            suffix = partitions[(domain, part)].suffix_of(row.key)
            if suffix.startswith("fence/"):
                grants_fences.setdefault(part, []).append(suffix)
            elif suffix.startswith("request-index/"):
                req_idx_keys.append((part, suffix, row.key))
        req_idx_by_part: dict[str, dict[str, bytes]] = {}
        if req_idx_keys:
            all_req_full = [fk for _, _, fk in req_idx_keys]
            for off in range(0, len(all_req_full), batch):
                grp = all_req_full[off:off + batch]
                found, actual = store.get_many(grp, revision=cut)
                if actual != cut or any(found.get(k) is None or found[k].key != k for k in grp):
                    raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
                prefetched.update(found)
            for part, suffix, fk in req_idx_keys:
                req_idx_by_part.setdefault(part, {})[suffix] = prefetched[fk].value
        result_fetch: list[tuple[str, str, str]] = []
        for p in parts:
            if p.domain != "grants":
                continue
            fenced = legacy_grants_fenced_subjects(grants_fences.get(p.partition, ()))
            retained = legacy_grants_retained_window(policy, req_idx_by_part.get(p.partition, {}), fenced)
            retained_results_by_part[p.partition] = retained
            for suffix in sorted(retained):
                fk = p.key(suffix)
                if use_incremental or fk in inv_keys:
                    result_fetch.append((p.partition, suffix, fk))
        if result_fetch:
            all_res_full = [fk for _, _, fk in result_fetch]
            for off in range(0, len(all_res_full), batch):
                grp = all_res_full[off:off + batch]
                found, actual = store.get_many(grp, revision=cut)
                if actual != cut:
                    raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
                for k in grp:
                    row = found.get(k)
                    if row is None:
                        if not use_incremental:
                            raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
                        continue
                    if row.key != k:
                        raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
                    prefetched[k] = row
            res_by_part: dict[str, dict[str, bytes]] = {}
            for part, suffix, fk in result_fetch:
                if fk in prefetched:
                    res_by_part.setdefault(part, {})[suffix] = prefetched[fk].value
            for part, retained in retained_results_by_part.items():
                _, buckets = legacy_grants_retained_complete_qs(res_by_part.get(part, {}), retained)
                needed_buckets_by_part[part] = buckets
    keys = []
    svc_archive_items: list[tuple[Row, str]] = []
    own_archive_items: list[tuple[Row, str]] = []
    plc_archive_items: list[tuple[Row, str]] = []
    mem_archive_items: list[tuple[Row, str]] = []
    grants_keep_archive_items: list[tuple[Row, str]] = []
    grants_preserved_archive_items: list[tuple[Row, str]] = []
    ext_cache = _extended_archive_cache_enabled()
    cpu_r1_active = cpu_r1_export(policy)
    for row in inventory:
        domain, part = row.key[len(root):].split("/", 2)[:2]
        p = partitions.get((domain, part))
        if p is None:
            continue
        suffix = p.suffix_of(row.key)
        if legacy_grants and domain == "grants":
            if suffix.startswith("op/") and suffix[3:].startswith(_LEGACY_GRANTS_OMITTED_OP_PREFIXES):
                continue
            if suffix.startswith("replay/grant-results/") and suffix not in retained_results_by_part.get(part, ()):
                continue
            if suffix.startswith("replay/archive/"):
                aparts = suffix.split("/")
                in_needed = len(aparts) == 4 and aparts[2] in needed_buckets_by_part.get(part, ())
                if not preserve_training:
                    if not in_needed:
                        continue
                    if ext_cache:
                        grants_keep_archive_items.append((row, suffix))
                        continue
                elif ext_cache:
                    if in_needed:
                        grants_keep_archive_items.append((row, suffix))
                    else:
                        grants_preserved_archive_items.append((row, suffix))
                    continue
        if domain == "services" and suffix.startswith("replay/archive/"):
            svc_archive_items.append((row, suffix))
            continue
        if ext_cache:
            if domain == "grants" and suffix.startswith(("replay/archive/", "archive/")):
                grants_keep_archive_items.append((row, suffix))
                continue
            if domain in ("ownership", "placement", "members") and suffix.startswith("replay/archive/"):
                if not cpu_r1_active:
                    continue
                if domain == "ownership":
                    own_archive_items.append((row, suffix))
                elif domain == "placement":
                    plc_archive_items.append((row, suffix))
                else:
                    mem_archive_items.append((row, suffix))
                continue
        if head_source_key_included(
            policy,
            domain,
            suffix,
            version=policy.get('v', 2) if isinstance(policy, dict) else 2,
            cpu_r1=cpu_r1_active if ext_cache else True,
            sharded=True,
        ):
            keys.append(row.key)
    if _archive_cache_enabled():
        inv_key_set = {row.key for row in inventory}
        for p in parts:
            if use_incremental and p.domain == "services":
                continue
            if use_incremental and p.domain == "grants" and legacy_grants and not preserve_training:
                continue
            arch_prefix = p.key("replay/archive/")
            live_for_prefix = {k for k in inv_key_set if k.startswith(arch_prefix)}
            prune_missing_archive_cache_keys(store, arch_prefix, live_for_prefix)
    if use_incremental:
        # Include retained grant-results and needed grant archive buckets excluded from the inventory scan.
        if legacy_grants:
            for p in parts:
                if p.domain != "grants":
                    continue
                for suffix in sorted(retained_results_by_part.get(p.partition, ())):
                    fk = p.key(suffix)
                    if fk in prefetched:
                        keys.append(fk)
                if not preserve_training:
                    for b in sorted(needed_buckets_by_part.get(p.partition, ())):
                        bucket_prefix = p.key(f"replay/archive/{b}/")
                        if ext_cache:
                            b_inv, b_actual = store.range_prefix(
                                bucket_prefix, revision=cut, page=_KEYS_ONLY_PAGE, keys_only=True
                            )
                            if b_actual != cut:
                                raise DynError(DynStatus.REFUSED_RECEIPT, "grants archive bucket revision differs")
                            prune_missing_archive_cache_keys(store, bucket_prefix, {r.key for r in b_inv})
                            if b_inv:
                                kept_b = fetch_filtered_archive_rows(
                                    store,
                                    [(r, p.suffix_of(r.key)) for r in b_inv],
                                    revision=cut,
                                    batch_size=batch,
                                    predicate=lambda _s, _raw: True,
                                    predicate_tag="keep_all",
                                )
                                prefetched.update(kept_b)
                                keys.extend(sorted(kept_b))
                        else:
                            b_rows, b_actual = store.range_prefix(
                                bucket_prefix, revision=cut, page=_KEYS_ONLY_PAGE
                            )
                            if b_actual != cut:
                                raise DynError(DynStatus.REFUSED_RECEIPT, "grants archive bucket revision differs")
                            for brow in b_rows:
                                prefetched[brow.key] = brow
                                keys.append(brow.key)
        for p in parts:
            if p.domain != "services":
                continue
            svc_kept = resolve_services_archive_rows(store, p, revision=cut, batch_size=batch)
            prefetched.update(svc_kept)
            keys.extend(sorted(svc_kept))
    elif svc_archive_items:
        svc_kept = fetch_filtered_services_archive_rows(
            store, svc_archive_items, revision=cut, batch_size=batch
        )
        prefetched.update(svc_kept)
        keys.extend(sorted(svc_kept))
    for items, pred, tag in (
        (own_archive_items, lambda s, raw: cpu_retirement_source("ownership", s, raw=raw), "cpu_retire:ownership"),
        (plc_archive_items, lambda s, raw: cpu_retirement_source("placement", s, raw=raw), "cpu_retire:placement"),
        (mem_archive_items, lambda _s, _raw: True, "keep_all"),
        (grants_keep_archive_items, lambda _s, _raw: True, "keep_all"),
        (grants_preserved_archive_items, _legacy_grants_preserved_archive_page, "grants_preserved"),
    ):
        if items:
            kept_rows = fetch_filtered_archive_rows(
                store, items, revision=cut, batch_size=batch, predicate=pred, predicate_tag=tag
            )
            prefetched.update(kept_rows)
            keys.extend(sorted(kept_rows))
    keys = sorted(set(keys))
    fetch_keys = [k for k in keys if k not in prefetched]
    row_cache = _source_row_cache_enabled(policy)
    if row_cache and fetch_keys:
        # The key inventory of this pinned revision carries each row's modification revision.
        listed = {row.key: int(row.mod_revision) for row in inventory if int(row.mod_revision)}
        kept = _source_row_cache_take(store, {k: listed[k] for k in fetch_keys if k in listed})
        if kept:
            prefetched.update(kept)
            fetch_keys = [k for k in fetch_keys if k not in kept]
    for offset in range(0, len(fetch_keys), batch):
        group = fetch_keys[offset:offset+batch]
        found, actual = store.get_many(group, revision=cut)
        if actual != cut or any(found.get(key) is None or found[key].key != key for key in group):
            raise DynError(DynStatus.REFUSED_RECEIPT, "snapshot key inventory differs at its pinned revision")
        prefetched.update(found)
        if row_cache:
            _source_row_cache_put(store, found)
    rows = [prefetched[key] for key in keys]
    return rows, cut


def export_snapshots(store, run_id: str, *, dependencies: Iterable[tuple[bytes, str]] = (),
                     revision: int = 0, source_revisions=None) -> SnapshotExport:
    """Read one physical revision, or explicit per-partition routed revisions."""
    routed = hasattr(store, "partitions") and hasattr(store, "for_partition")
    parts = tuple(store.partitions) if routed else S.all_partitions(run_id)
    if not parts or any(p.run_id != run_id for p in parts):
        raise DynError(DynStatus.REFUSED_BINDING, "snapshot router belongs to another run")
    by_part, revisions = {}, {}
    if routed:
        if source_revisions is not None and set(source_revisions) != {(p.domain, p.partition) for p in parts}:
            raise DynError(DynStatus.REFUSED_BINDING, "routed revision cover differs")
        for p in parts:
            rows, rev = store.for_partition(p).range_prefix(p.prefix,
                revision=0 if source_revisions is None else source_revisions[p.domain, p.partition])
            by_part[p.domain, p.partition] = rows
            revisions[p.domain, p.partition] = rev
        rev = revisions["services", "0"]
    else:
        rows, rev = _physical_source_rows(store, run_id, parts, revision)
        for r in rows:
            dom, part = r.key[len(f"/{run_id}/"):].split("/", 2)[:2]
            by_part.setdefault((dom, part), []).append(r)
        revisions = {(p.domain, p.partition): rev for p in parts}
    dependencies = list(dependencies)
    services = S.Partition(run_id, "services")
    pol = [r.value for r in by_part.get(("services", "0"), []) if services.suffix_of(r.key) == "policy"]
    policy = S.POLICY_COPIES.decode(pol[0]) if pol else None
    version = policy["v"] if policy else 1
    # Qualification's independent heartbeat consumer needs the ORIGINAL R1
    # body hash committed with SessionRecord. Keep the ordinary fleet/v1
    # snapshot inventory unchanged; this is the authenticated CPU/sim profile.
    cpu_r1 = cpu_r1_export(policy)
    sharded = version == 2 and "cluster_geneses_cid" in policy
    if routed and not sharded:
        raise DynError(DynStatus.REFUSED_POLICY, "routed export requires an authenticated v2 genesis cover")
    cap = V2_SNAPSHOT_BYTES if version == 2 else MAX_SNAPSHOT_BYTES
    legacy_grants = legacy_grants_cut_enabled(policy)
    preserve_training = legacy_grants_archive_scan_required(policy) if legacy_grants else False
    from . import learner_tier as _LT
    learner_tier_on = _LT.is_enabled(policy)
    snapshots, per_source, elements, active = {}, {}, [], []
    for p in parts:
        part_rows = by_part.get((p.domain, p.partition), [])
        retained_results: set[str] = set()
        retained_complete_qs: set[str] = set()
        if legacy_grants and not learner_tier_on and p.domain == "grants":
            suffix_map = {p.suffix_of(r.key): r.value for r in part_rows}
            fenced = legacy_grants_fenced_subjects(suffix_map)
            retained_results = legacy_grants_retained_window(policy, suffix_map, fenced)
            retained_complete_qs, _ = legacy_grants_retained_complete_qs(suffix_map, retained_results)
        source_rows = []
        for row in part_rows:
            key = p.suffix_of(row.key)
            if legacy_grants and not learner_tier_on and p.domain == "grants" and not legacy_grants_row_included(
                    key, row.value,
                    retained_result_keys=retained_results,
                    retained_complete_qs=retained_complete_qs,
                    preserve_training_archives=preserve_training):
                continue
            if head_source_key_included(
                policy,
                p.domain,
                key,
                version=version,
                cpu_r1=cpu_r1,
                sharded=sharded,
                raw=row.value,
            ):
                source_rows.append(dict(domain=p.domain, partition=p.partition, k=key, row=row.value))
            if p.domain == "relays" and key.startswith("relay/") and S.RELAY_RECORD.decode(row.value)["status"] == "active":
                active.append(row.value)
        per_source[p.domain, p.partition] = cbor.sorted_iarray(source_rows, ("domain", "partition", "k"))
        elements.extend(source_rows)
    elements = cbor.sorted_iarray(elements, ("domain", "partition", "k"))
    extra_objects = {}
    for name, (domains, prefix) in SNAPSHOT_SOURCES.items():
        selected = [e for e in elements if e["domain"] in domains and e["k"].startswith(prefix)]
        snapshots[name] = S.snapshot_bytes(selected)
        if sharded and name == "fence_snapshot_cid":
            snapshots[name], extra_objects = fence_bundle_objects(elements, {(p.domain, p.partition) for p in parts})
        if len(snapshots[name]) > cap:
            raise DynError(DynStatus.REFUSED_LIMIT, f"{name} snapshot exceeds {cap} bytes")
    entries = []
    for p in parts:
        lin = [r for r in by_part.get((p.domain, p.partition), []) if p.suffix_of(r.key) == "lineage"]
        if not lin:
            raise DynError(DynStatus.REFUSED_STATE, f"partition {p.label} has no lineage binding")
        lineage = S.LINEAGE_BINDING.decode(lin[0].value)["lineage_id"]
        entries.append(dict(domain=p.domain, partition=p.partition, lineage_id=lineage,
            revision=revisions[p.domain, p.partition], digest=sha256(S.snapshot_bytes(per_source[p.domain, p.partition]))))
    entries = cbor.sorted_iarray(entries, ("domain", "partition", "lineage_id"))
    combined = S.snapshot_bytes(elements)
    if version == 2 and len(combined) > cap:
        raise DynError(DynStatus.REFUSED_LIMIT, "v2 combined cut needs approved paging")
    result = SnapshotExport(rev, snapshots, S.source_vector_bytes(entries), entries, _dependency_vector(dependencies),
        combined, len(elements), active, pol[0] if pol else b"", dependencies, extra_objects)
    _record_export_provenance(store, run_id, result)
    return result


def fence_bundle_objects(elements, partitions):
    descriptors, objects = [], {}
    for domain, partition in partitions:
        shard = S.snapshot_bytes([e for e in elements if (e['domain'], e['partition']) == (domain, partition)
                                 and e['k'].startswith('fence/')])
        if len(shard) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'fence shard needs approved paging')
        cid = ids.cid(shard)
        objects[cid] = shard
        descriptors.append(dict(domain=domain, partition=partition, cid=cid, digest=sha256(shard),
            count=len(cbor.decode(shard)), byte_length=len(shard)))
    return cbor.encode(cbor.sorted_iarray(descriptors, ('domain', 'partition'))), objects


def compatible_successor(prev: list[dict], new: list[dict], *, linked: Callable[[str, str], bool] = lambda a, b: False) -> bool:
    """B3.3.5 source-vector compatible successor (lineage links via verified successions only)."""
    for e in prev:
        cands = [n for n in new if (n["domain"], n["partition"]) == (e["domain"], e["partition"])
                 and (n["lineage_id"] == e["lineage_id"] or linked(e["lineage_id"], n["lineage_id"]))]
        if not any(n["revision"] > e["revision"] or (n["revision"] == e["revision"] and n["digest"] == e["digest"])
                   for n in cands):
            return False
    return True


# Which source partition exports each cited document kind (dependency provenance, B3.3.5).
DOC_SOURCE = {"relay-set": ("relays", "0"), "run-object": ("services", "0"), "crl": ("services", "0"),
              "voter-list": ("services", "0")}


def dependency_successor(prev: list[dict], new: list[dict], *, prev_sources: list[dict],
                         new_sources: list[dict], lineage_id: str,
                         previous_exporters=None, current_exporters=None) -> bool:
    """B3.3.5 / C-RC2-19 dependency-vector successor: a dropped cid is allowed only when THE source that
    exported it -- the source-vector entry with the fixed (domain, partition) AT THE HEAD'S LINEAGE --
    advanced to a strictly newer revision and the new vector carries a document of the same kind."""
    new_pairs = {(e["cid"], e["record"]) for e in new}
    new_kinds = {e["record"] for e in new}
    p_rev = {(e["domain"], e["partition"]): e["revision"] for e in prev_sources if e["lineage_id"] == lineage_id}
    n_rev = {(e["domain"], e["partition"]): e["revision"] for e in new_sources if e["lineage_id"] == lineage_id}
    for e in prev:
        if (e["cid"], e["record"]) in new_pairs:          # exact {cid, record} retained (no relabeling)
            continue
        if previous_exporters is not None:
            # V2 attribution comes ONLY from the accepted source cut and
            # independently known root-document sources. Never guess shard 0.
            exporters = previous_exporters.get(e['cid'], ())
        else:
            src = DOC_SOURCE.get(e['record'])
            exporters = () if src is None else (src,)
        if not exporters or e["record"] not in new_kinds:
            return False
        for src in exporters:
            if src not in p_rev or src not in n_rev or n_rev[src] <= p_rev[src]:
                return False
            if current_exporters is not None and not any(n['record'] == e['record']
                    and src in current_exporters.get(n['cid'], ()) for n in new):
                return False
    return True


def _head_crl_issuers(crl_cid, dep_list, fetch):
    """Return fixed-document pairs for qualified-issuer-source entries citing this head's CRL."""
    out = []
    for dep in dep_list:
        if dep.get("record") != "qualified-issuer-source":
            continue
        raw_iss = fetch(dep["cid"])
        if raw_iss is None:
            continue
        try:
            iss_body = S.QUALIFIED_ISSUER_SOURCE.decode(envelope.open_envelope(raw_iss)["body"])
        except Exception:
            continue
        if iss_body["crl_cid"] == crl_cid:
            out.append((dep["cid"], "qualified-issuer-source"))
    return out


def dependency_exporters(combined, *, fixed_documents=(), run_object=None, fetch=None):
    """Attribute CID references to the exact authenticated partition rows exporting them."""
    S.snapshot_bytes(combined)
    result = {}
    work_sources = None
    for row in combined:
        source = (row['domain'], row['partition'])
        if run_object is not None and 'native_faa_paging' in run_object and fetch is not None:
            from mesh.runtime.native_faa_pages import current_row, source_index
            if current_row(row):
                result.setdefault(source_index(row, run_object, fetch), set()).add(source)
        if (run_object is not None and S.is_native_owner_layout(run_object)
                and source == ('services','0') and row['k'] in ('root/faa/indexer','root/faa/router')):
            retained = S.RETENTION_ROOT.decode(row['row'])
            if retained['root_kind'] == 'faa' and row['k'] == 'root/'+retained['object']:
                result.setdefault(retained['cid'], set()).add(source)
        if (run_object is not None and run_object.get('execution_profile') == 'production'
                and fetch is not None and row['domain'] == 'members' and row['k'].startswith('owner-evidence/')):
            from mesh.runtime.native_qualification_closure import dependencies
            for cid in dependencies(row, run_object, fetch):
                result.setdefault(cid, set()).add(source)
        result.setdefault(ids.cid(row['row']), set()).add(source)
        value = cbor.decode(row['row'])
        if source == ('services','0') and row['k'].startswith('cpu-faa-work-cert/'):
            from mesh.runtime.cpu_faa_closure import WorkSources
            from mesh.runtime.cpu_faa_packets import verify_certificate
            cert,work,_ = verify_certificate(row['row'],run=run_object)
            if work_sources is None:
                work_sources = WorkSources(combined, run_object)
            work_sources.verify(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work), run=run_object, rows=combined)
            for original in (cert['work'],cert['metadata']):
                result.setdefault(ids.cid(original),set()).add(source)
        if type(value) is dict:
            aggregation_root=(source[0] in ('ownership','services') and row['k'].startswith('root/aggregation/')
                and value.get('root_kind')=='aggregation' and ids.is_cid(value.get('cid'))
                and value.get('source_decision')==value['cid'][4:])
            for key, cid in value.items():
                if type(key) is not str:
                    continue
                candidates = cid if key.endswith('_cids') and type(cid) is list else [cid]
                if key.endswith(('_cid', '_cids')) or key == 'dependencies' or key=='cid' and aggregation_root:
                    for candidate in candidates:
                        if ids.is_cid(candidate):
                            result.setdefault(candidate, set()).add(source)
    if run_object is not None and fetch is not None:
        from mesh.runtime import fleet_state_pages as pages
        from mesh.runtime.backbone.dyn_handlers import publication as E
        import struct
        from mesh.runtime.native_trained_history import retained_parent
        for row in combined:
            if ('state_paging' not in run_object or row['domain'] != 'ownership'
                    or not (row['k'].startswith('head/') or retained_parent(row, run_object, combined))):
                continue
            head = E.HEAD.decode(row['row'])
            for frame_cid in head['frame_cids']:
                frame = fetch(frame_cid)
                if frame is None:
                    continue
                if type(frame) is not bytes or ids.cid(frame) != frame_cid:
                    raise DynError(DynStatus.REFUSED_DIGEST, 'committed frame CID differs')
                size = struct.unpack('>I', frame[:4])[0]
                descriptor = pages.describe(E._payload(frame[4+size:])['model'], run_object=run_object,
                    block=head['block'], term=head['term'], fold_seq=head['fold_seq'])
                if descriptor is not None:
                    for page_cid in descriptor['page_cids']:
                        result.setdefault(page_cid, set()).add((row['domain'], row['partition']))
        for row in combined:
            if row['domain'] != 'ownership' or row['k'] != 'safe-point/0':continue
            point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(row['row'])['body'])
            source=(row['domain'],row['partition'])
            result.setdefault(ids.cid(point['manifest']),set()).add(source)
            descriptor=cbor.decode(point['model'])
            for page_cid in descriptor['page_cids']:result.setdefault(page_cid,set()).add(source)
        # Direct CIDs were attributed above without requiring their bytes.
        # Older accepted cuts may predate ownership blob export. Expand only
        # available manifests here; current-cut publication checks availability
        # independently in ownership_dependencies.
        from mesh.runtime.owner_assignment import OWN_ROW
        for row in combined:
            if row['domain'] != 'ownership' or not row['k'].startswith('own/'):
                continue
            own = OWN_ROW.decode(row['row'])
            if row['k'] != f"own/{own['block']}":
                raise DynError(DynStatus.REFUSED_BINDING, 'ownership source path differs from block')
            cid = own.get('retained_manifest_cid')
            if cid is None:
                continue
            raw = fetch(cid)
            if raw is None:
                continue
            if type(raw) is not bytes or ids.cid(raw) != cid:
                raise DynError(DynStatus.REFUSED_DIGEST, 'retained manifest CID differs')
            if len(raw) > S.BULK_BYTES:
                raise DynError(DynStatus.REFUSED_LIMIT, 'handoff-manifest requires approved paging')
            body = S.ownership_schema('handoff-manifest', run_object).decode(envelope.open_envelope(raw)['body'])
            if S.binding_of(body) != S.binding_of(run_object) or body['block'] != own['block']:
                raise DynError(DynStatus.REFUSED_BINDING, 'retained manifest source differs')
            if body['v'] == 3:
                from mesh.runtime.fleet_native_pages import descriptor
                model = descriptor(cbor.decode(body['state_model']),run_object)
                for cid in model['page_cids']:
                    result.setdefault(cid,set()).add((row['domain'],row['partition']))
                continue
            for component in body['components']:
                result.setdefault(component['cid'], set()).add((row['domain'], row['partition']))
    # Only independently authenticated head/RunObject roots may supply these
    # fixed documents. References add constraints, never replace them.
    for cid, record in fixed_documents:
        source = DOC_SOURCE.get(record)
        if source is None:
            raise DynError(DynStatus.REFUSED_BINDING, 'fixed document source is not defined')
        result.setdefault(cid, set()).add(source)
    return result


DOC_SOURCE.update({rec: ("ownership", "0") for rec in
    ("head-record", "consumed-vector", "evl-frame", "block-state-page", "handoff-manifest", "handoff-component", "cpu-handoff-safe-point", "handoff-capacity")})
DOC_SOURCE.update({rec: ("services", "0") for rec in ("capability-limits", "t1-cluster-map", "route-spec",
    "admission-policy", "model-shape", "training-recipe", "recompute-certification", "cluster-genesis-cover", "corpus-manifest", "corpus-member-table", "owner-capability-evidence", "qualified-issuer-source", "admission-asn", "hardware", "benchmark", "native-benchmark-result", "source-dependency-vector", "operator-cert")})
DOC_SOURCE.update({"productive-work-evidence": ("grants", "0"), "relay-operator-policy": ("relays", "0"),
                   "relay-eligibility-source": ("relays", "0")})
DOC_SOURCE.update({name: ('services', '0') for name in ('cpu-three-step-recipe', 'package-amendment', 'rollout-health-policy')})
DOC_SOURCE['cpu-corpus-tile']=('grants','0')
DOC_SOURCE['bootstrap-contributors']=('services','0')
DOC_SOURCE['native-export-inventory-v1']=('services','0')
DOC_SOURCE['native-trained-history-v1']=('ownership','0')
DOC_SOURCE['native-first-history-v1']=('ownership','0')
DOC_SOURCE['native-fold-certification-v1']=('services','0')
DOC_SOURCE['native-rank-export-v1']=('services','0')
DOC_SOURCE['canon-manifest']=('services','0')

PRUNE_BATCH = 4           # bodies per T-43.F/G conjunction (3 rows x (2 compares + delete) each, under max_txn_ops)


class _JournalObjects:
    """Sealed ``legacy_trunk_home.outage.heads_journal_resume`` only: the policy objects of head inputs that
    were restored from the publisher's journal. The journal keeps the four signed documents of the inputs and
    the COMPLETE closure of the head (every dependency's bytes, staged before the head was submitted) and not
    the inputs' ``policy_objects`` map; this reads an object from that closure, then from the sink the closure
    was staged in. Read-only, by content id: every reader checks the bytes against the id it asked for."""

    def __init__(self, closure: dict, sink):
        self._closure, self._sink = closure, sink

    def get(self, cid, default=None):
        raw = self._closure.get(cid)
        if raw is None:
            raw = self._sink.get(cid)
        return default if raw is None or ids.cid(raw) != cid else raw

    def __contains__(self, cid) -> bool:
        return self.get(cid) is not None

    def __getitem__(self, cid):
        raw = self.get(cid)
        if raw is None:
            raise KeyError(cid)
        return raw

    def __bool__(self) -> bool:
        return True


@dataclass
class HeadInputs:
    """Signed documents a head cites (each provided by its owning service)."""

    relay_set_env: bytes
    run_object_env: bytes
    crl_env: bytes
    voter_list_env: bytes
    single_region: bool = True
    policy_objects: dict[bytes, bytes] = field(default_factory=dict)
    member_table_env: bytes | None = None
    source_dependencies: tuple[tuple[bytes, str], ...] = ()
    corpus_sources: tuple[bytes, ...] = ()

    def cids(self) -> dict[str, bytes]:
        return {"relay_set_cid": ids.cid(self.relay_set_env), "run_object_cid": ids.cid(self.run_object_env),
                "crl_cid": ids.cid(self.crl_env), "voter_list_cid": ids.cid(self.voter_list_env)}

    def dependencies(self) -> list[tuple[bytes, str]]:
        c = self.cids()
        ro = S.RUN_OBJECTS.decode(envelope.open_envelope(self.run_object_env)["body"])
        deps = [(c[f], rec) for f, rec in CITED_DOCS] + S.run_policy_dependencies(ro)
        if "corpus_manifest_cid" in ro:
            deps.append((ro["corpus_manifest_cid"], "corpus-manifest"))
        if self.member_table_env is not None:
            deps.append((ids.cid(self.member_table_env), "corpus-member-table"))
        deps.extend((ids.cid(raw),'cpu-corpus-tile') for raw in self.corpus_sources)
        if 'native_exports_cid' in ro:
            from mesh.runtime.fleet_native_registry import dependencies
            deps.extend(dependencies(ro,self.policy_objects.get))
        if ro['v'] == 2 and ro['rate_limits'] in self.policy_objects:
            from mesh.identity.asn_source import source_cid
            admission = S.ADMISSION_POLICY.decode(self.policy_objects[ro['rate_limits']])
            asn_cid = source_cid(admission['asn_source'])
            if asn_cid in self.policy_objects:
                deps.append((asn_cid, 'admission-asn'))
        if ro['v'] == 2 and ro['capability_limits'] in self.policy_objects:
            caps = S.validate_capability_limits(self.policy_objects[ro['capability_limits']], ro)
            cap_rows = list(caps['classes'].values())
            if caps.get('v') == 4:
                cap_rows.extend(entry['class_row'] for entry in caps['subjects'])
            for row in cap_rows:
                for key, rec_name in (('hardware_cid', 'hardware'), ('benchmark_cid', 'benchmark')):
                    cid = row[key]
                    if cid in self.policy_objects:
                        deps.append((cid, rec_name))
        # Source closures can cite the same immutable RunObject/certificates as
        # the root closure. One CID has one owning schema throughout the cut.
        records = {}
        for cid, record in deps + list(self.source_dependencies):
            if cid in records and records[cid] != record:
                raise DynError(DynStatus.REFUSED_BINDING, 'conflicting head dependency labels')
            records[cid] = record
        return sorted(records.items())


class HeadService:
    """Publisher side. ``guard`` is the heads-election ElectionGuard of the current leader."""

    def __init__(self, store: EtcdControlStore, run_id: str, binding: dict, *, control_seed: bytes,
                 sink: BlobSink, cluster_id: str, identities: dict, lineage_generation: int = 0,
                 live_window: int = 256, max_skew_ms: int = 5_000, state_path: str | os.PathLike | None = None,
                 cluster_genesis: dict, supported_run_versions=(1,), root_pubkey=None, source_router=None,
                 relay_delivery=False, source_authority=None, head_sections=None, store_recovery=None):
        self.relay_delivery = relay_delivery
        # The verified run object when it seals relay_tier_policy.store_recovery, else None (then nothing below
        # is entered). With it, the first head after the operator's store restore statement takes the
        # sequence the statement leaves free (store_recovery.resume_seq): no sequence the statement declares
        # lost is ever used again.
        self.store_recovery = store_recovery
        # Sealed relay_tier_policy.head_sections (head_sections.settings) or None. With it, a head whose
        # predecessor this process delivered carries only what changed since (head_sections.build).
        self.head_sections = head_sections
        self._delivered: dict | None = None
        self.delivery_counts = {"full": 0, "sectioned": 0}
        self.source_authority = source_authority
        self.root_pubkey = root_pubkey
        self.run_schemas = S.VersionedSchemas(*(s for s in (S.RUN_OBJECT, S.RUN_OBJECT_V2) if s.version in S.supported_versions(supported_run_versions)))
        self.store = store
        self.source_store = source_router or store
        if source_router is not None:
            home = source_router.for_partition(S.Partition(run_id, "services"))
            home.revision()
            store.revision()
            if home.cluster_id != store.cluster_id:
                raise DynError(DynStatus.REFUSED_BINDING, "publisher store differs from routed services home")
        self.p = S.Partition(run_id, "services")
        self.run_id = run_id
        self.binding = S.LINEAGE_BINDING.validate(dict(binding, v=1))
        self.seed = control_seed
        self.pub = envelope.pubkey_of_seed(control_seed)
        self.signer_kid = ids.kid(self.pub)
        self.sink = sink
        if getattr(sink, "get", None) is None:
            raise ValueError("sink must support get() for publisher-side checks")
        self.cluster_id = cluster_id
        self.lineage_generation = lineage_generation
        self.live_window = live_window
        self.max_skew_ms = max_skew_ms
        self._pending: dict | None = None
        self._completed: dict | None = None
        self._last_import_exporters: tuple[tuple, dict] | None = None
        self.identities = identities
        self.state_path = Path(state_path) if state_path else None
        self.cluster_genesis = S.CLUSTER_GENESIS.validate(cluster_genesis)   # root-verified by the caller (B4.6/T-57)
        self._load_pending()

    # -- publisher-side document checks (B3.12.2) ----------------------------------------
    def _context_ok(self, body: dict) -> bool:
        return all(body.get(k) == self.binding[k] for k in ("run_genesis_id", "run_id", "lineage_id"))

    def _check_inputs(self, inputs: HeadInputs, *, policy: dict, membership: dict | None,
                      export_active: list[bytes], prev_head: dict | None, now_ms: int,
                      member_added: dict | None = None) -> None:
        def verify(record, env, schema):
            body = schema.decode(envelope.verify(record, env, self.pub).body_bytes)
            if not self._context_ok(body):
                raise T.Refuse(DynStatus.REFUSED_BINDING, f"{record} effect context differs from the head")
            return body
        ro = verify("run-object", inputs.run_object_env, self.run_schemas)
        S.validate_policy_binding(policy, ro, inputs.run_object_env)
        if ro["v"] == 2:
            S.validate_policy_binding(policy, ro, inputs.run_object_env)
            validate_v2_policy_closure(ro, policy, self.sink.get,
                                       expected_etcd_cluster_id=self.cluster_genesis["etcd_cluster_id"],
                                       root_pubkey=self.root_pubkey, expected_cluster_genesis=self.cluster_genesis)
        if ids.cid(inputs.run_object_env) != policy["run_object_cid"]:
            raise T.Refuse(DynStatus.REFUSED_DIGEST, "RunObject is not PolicyCopy.run_object_cid (B3.12.2 item 3)")
        rs = verify("relay-set", inputs.relay_set_env, S.RELAY_SET)
        if sorted(cbor.encode(e) for e in rs["entries"]) != sorted(export_active):
            raise T.Refuse(DynStatus.REFUSED_STATE, "RelaySet is not exactly the active RelayRecords (B3.2.3)")
        crl = verify("crl", inputs.crl_env, S.CRL_DOC)
        if abs(crl["time_unix_ms"] - now_ms) > self.max_skew_ms:   # B2.2: within max_skew of the citing head
            raise T.Refuse(DynStatus.REFUSED_STATE, "new CRL time is not within max_skew of the head (B2.2)")
        if prev_head is not None:
            prev_crl_bytes = self.sink.get(prev_head["crl_cid"])
            if prev_crl_bytes is None:
                raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "previous head's CRL bytes unavailable")
            prev_crl = S.CRL_DOC.decode(envelope.verify("crl", prev_crl_bytes, self.pub).body_bytes)
            if not S.crl_successor_ok(prev_crl, crl):
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "CRL regresses seq or drops a revocation (B2.2.1)")
        vl = verify("voter-list", inputs.voter_list_env, S.VOTER_LIST)
        if membership is None:
            raise T.Refuse(DynStatus.REFUSED_STATE, "cluster/membership not initialized")
        cg = self.cluster_genesis
        if cg["cluster_id"] != self.cluster_id or any(cg[k] != self.binding[k] for k in ("run_genesis_id", "run_id")) \
                or cg["etcd_cluster_id"] != membership["etcd_cluster_id"]:
            raise T.Refuse(DynStatus.REFUSED_BINDING, "membership/run differ from the authenticated ClusterGenesis")
        if vl["cluster_id"] != self.cluster_id or membership["cluster_id"] != self.cluster_id:
            raise T.Refuse(DynStatus.REFUSED_BINDING, "voter list / membership for another cluster")
        # B3.12.2(5): refuse a stale signed list before looking up its members' rows.
        # A removed peer need not occur in the current membership's pinned read set.
        if (sorted(m["peer_id"] for m in vl["voters"]) != sorted(membership["voter_ids"])
                or sorted(m["peer_id"] for m in vl["learners"]) != sorted(membership["learner_ids"])
                or vl["membership_revision"] != membership["membership_revision"]
                or vl["etcd_cluster_id"] != membership["etcd_cluster_id"]):
            raise T.Refuse(DynStatus.REFUSED_STATE, "VoterList differs from the committed cluster membership")
        added_keys = {k for k in (member_added or {})}
        if added_keys != {f"cluster/member-added/{p.hex()}" for p in membership["voter_ids"] + membership["learner_ids"]}:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "membership moved during the read; rebuild")
        for mm in vl["voters"] + vl["learners"]:
            row = (member_added or {}).get(f"cluster/member-added/{mm['peer_id'].hex()}")
            if row is None or cbor.decode(row.value) != mm["membership_revision"]:
                raise T.Refuse(DynStatus.REFUSED_STATE, "VoterList member addition revision is not the committed one")
        # B3.12.2 item 5: authoritative API readback + certified identities, exact roles and ids.
        try:
            members = self.store.member_list(linearizable=True)
        except StoreUnavailable as exc:
            raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, f"authoritative member readback unavailable: {exc}") from exc
        if format(self.store.cluster_id or 0, "x") != vl["etcd_cluster_id"]:
            raise T.Refuse(DynStatus.REFUSED_BINDING, "etcd cluster id differs from the VoterList")
        from .quorum import map_members
        try:
            # sealed relay_tier_policy.store_recovery.standby_peer_urls only (self.store_recovery is the relay's
            # verified run object when it seals the block, else None): the one non-voting standby member is
            # set aside (refused if it votes); unsealed the list is unchanged
            from . import store_recovery as _store_recovery
            members = _store_recovery.without_sealed_standby(self.store_recovery, members)
            mapping = map_members(self.identities, members)        # exact bijection member <-> identity
        except DynError as e:
            raise T.Refuse(e.status, str(e)) from None
        listed = [(m, "voter") for m in vl["voters"]] + [(m, "learner") for m in vl["learners"]]
        if sorted(m["peer_id"] for m, _ in listed) != sorted(mapping) \
                or len({m["etcd_member_id"] for m, _ in listed}) != len(listed):
            raise T.Refuse(DynStatus.REFUSED_STATE, "VoterList peers/member ids are not exactly the etcd members")
        for m, role in listed:
            api = mapping[m["peer_id"]]
            ident = self.identities[m["peer_id"]]
            if format(api.id, "x") != m["etcd_member_id"] or api.is_learner != (role == "learner") \
                    or m["operator_id"] != ident.operator_id or m["role_cert_cid"] != ident.role_cert_cid:
                raise T.Refuse(DynStatus.REFUSED_STATE, "VoterList member does not match the readback/identity")

    # -- PX-15 import (T-58 copy of the exported snapshot) ----------------------------------
    def import_snapshot(self, exp: SnapshotExport, inputs: HeadInputs, *, guard: T.ElectionGuard,
                        validation_chunk_receipts: bytes | None = None) -> T.Outcome:
        """Install snapshot/current; the dependency vector names exactly ``inputs``' documents."""
        fast_path = head_publish_fast_path_enabled()
        dep_vec = cbor.decode(exp.dependency_vector)
        if dep_vec != cbor.sorted_iarray(
                [{"cid": c, "record": r} for c, r in inputs.dependencies()], ("cid",)):
            raise ValueError("export dependencies must be inputs.dependencies() (use export_snapshots(dependencies=...))")
        # Receipt first (A0-16): a committed identical import returns its original result even after the
        # historical export revision has been compacted.
        vcr0 = validation_chunk_receipts or ids.cid(cbor.encode([]))
        q0 = T.q_key("snapimport", exp.revision, sha256(exp.source_vector)[:8])
        phash0 = T.payload_hash({"source_vector_cid": ids.cid(exp.source_vector), "snapshot_cid": ids.cid(exp.combined),
                                 "dependency_vector_cid": ids.cid(exp.dependency_vector),
                                 "validation_chunk_receipts": vcr0, "policy_digest": sha256(exp.policy_bytes),
                                 **S.binding_of(self.binding)})
        prior, prev_rev = T.get_receipt(self.store, self.p, q0)
        if prior is not None:
            return T._receipt_outcome(prior, phash0, prev_rev)
        # Never trust a supplied export: verify it was produced by export_snapshots() on this
        # exact source_store at this uncompacted MVCC revision (with cryptographic fingerprint
        # match across all quorum-derived fields), or re-derive it from the quorum (A7-07).
        reused = False
        if (
            _reuse_verified_export_enabled()
            and exp.dependency_vector == _dependency_vector(inputs.dependencies())
            and _matches_export_provenance(
                self.source_store,
                self.run_id,
                exp,
                expected_dependencies=inputs.dependencies(),
            )
        ):
            try:
                probe_store = (
                    self.source_store.for_partition(self.p)
                    if hasattr(self.source_store, "for_partition")
                    else self.source_store
                )
                probe_row, probe_rev = probe_store.get(self.p.key("lineage"), revision=exp.revision)
                if probe_row is not None and probe_rev >= exp.revision:
                    reused = True
            except StoreError as e:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"cannot re-read the pinned export revision: {e}")
        if not reused:
            try:
                proof = export_snapshots(self.source_store, self.run_id, dependencies=inputs.dependencies(), revision=exp.revision,
                    source_revisions={(e['domain'], e['partition']): e['revision'] for e in exp.source_entries}
                        if self.source_store is not self.store else None)
            except StoreError as e:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"cannot re-read the pinned export revision: {e}")
            if (proof.combined, proof.source_vector, proof.dependency_vector, proof.combined_count, proof.policy_bytes) != \
                    (exp.combined, exp.source_vector, exp.dependency_vector, exp.combined_count, exp.policy_bytes):
                return T.Outcome(DynStatus.REFUSED_DIGEST, detail="export does not match the quorum at its revision")
            exp = proof
        ro = self.run_schemas.decode(envelope.verify("run-object", inputs.run_object_env, self.pub).body_bytes)
        vcr = validation_chunk_receipts or ids.cid(cbor.encode([]))
        q = T.q_key("snapimport", exp.revision, sha256(exp.source_vector)[:8])
        if any(ids.cid(raw) != cid for cid, raw in inputs.policy_objects.items()):
            return T.Outcome(DynStatus.REFUSED_DIGEST, detail="policy object CID mismatch")
        objects = dict(inputs.policy_objects)
        objects.update({ids.cid(raw):raw for raw in inputs.corpus_sources})
        objects.update(exp.objects)
        if inputs.member_table_env is not None:
            objects[ids.cid(inputs.member_table_env)] = inputs.member_table_env
        if ro["v"] == 2 and any(len(raw) > V2_SNAPSHOT_BYTES for raw in objects.values()):
            return T.Outcome(DynStatus.REFUSED_LIMIT, detail="opaque dependency exceeds v2 bulk cap")
        batch = [
            (ids.cid(data), data)
            for data in (exp.combined, exp.source_vector, exp.dependency_vector, *exp.snapshots.values(),
                         inputs.relay_set_env, inputs.run_object_env, inputs.crl_env, inputs.voter_list_env, *objects.values())
        ]
        if hasattr(self.sink, "put_delivery"):
            self.sink.put_delivery(batch)
        else:
            for cid, data in batch:
                self.sink.put(cid, data)
        dep_vec = cbor.decode(exp.dependency_vector) if not fast_path else dep_vec
        combined_rows = cbor.decode(exp.combined) if fast_path else None
        validate_read_dependencies(ro, dep_vec, self.sink.get, self.pub)
        if ro["v"] == 2:
            validate_v2_policy_closure(ro, S.POLICY_COPIES.decode(exp.policy_bytes), self.sink.get,
                expected_etcd_cluster_id=self.cluster_genesis['etcd_cluster_id'], root_pubkey=self.root_pubkey,
                expected_cluster_genesis=self.cluster_genesis)
            validate_v2_snapshot_cover(ro, exp.source_entries,
                {k: cbor.decode(v) for k, v in exp.snapshots.items()},
                combined_rows if fast_path else cbor.decode(exp.combined),
                fetch=self.sink.get, run_object_env=inputs.run_object_env)
            validate_dependency_availability(dep_vec, self.sink.get)
            validate_source_dependencies(
                combined_rows if fast_path else cbor.decode(exp.combined),
                dep_vec,
                self.sink.get, policy_cid=ids.cid(exp.policy_bytes), run_object=ro)

        def new_index(r: T.Reads) -> dict:
            pol = r.decoded("policy", S.POLICY_COPIES)
            cur = r.decoded("snapshot/current", S.SNAPSHOT_INDEX)
            return {"v": 1, "term": (cur["term"] + 1) if cur else 1, "snapshot_cid": ids.cid(exp.combined),
                    "snapshot_count": exp.combined_count, "validation_chunk_receipts": vcr,
                    "source_vector_cid": ids.cid(exp.source_vector), "source_vector_digest": sha256(exp.source_vector),
                    "dependency_vector_cid": ids.cid(exp.dependency_vector),
                    "coherent_policy_generation": pol["policy_seq"]}

        phash = T.payload_hash({"source_vector_cid": ids.cid(exp.source_vector), "snapshot_cid": ids.cid(exp.combined),
                                "dependency_vector_cid": ids.cid(exp.dependency_vector),
                                "validation_chunk_receipts": vcr, "policy_digest": sha256(exp.policy_bytes),
                                **S.binding_of(self.binding)})

        orphan_seq: list = [None]     # sealed outage.heads_orphan_import, second attempt only: the published head's seq

        def build(r: T.Reads) -> T.Txn:
            if r.get("policy") is None or r.get("policy").value != exp.policy_bytes:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "policy changed since the export; re-export")
            cur = r.decoded("snapshot/current", S.SNAPSHOT_INDEX)
            over_orphan = False
            if cur is not None:
                if orphan_seq[0] is not None and any(self.sink.get(cur[f]) is None for f in (
                        "source_vector_cid", "dependency_vector_cid", *(("snapshot_cid",) if ro["v"] == 2 else ()))):
                    # The predecessor every check below reads is then the published head's cut, not the
                    # row's: the row is kept as the compare and gives the term.
                    cur = self._published_cut_under_an_orphan_import(r, cur, orphan_seq[0], exp)
                    over_orphan = True
                prev_vec = self.sink.get(cur["source_vector_cid"])
                prev_dep = self.sink.get(cur["dependency_vector_cid"])
                if prev_vec is None or prev_dep is None:
                    raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "previous vectors unavailable")
                prev_entries = cbor.decode(prev_vec)
                if not compatible_successor(prev_entries, exp.source_entries):
                    raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "source vector is not a compatible successor")
                prev_dependencies = cbor.decode(prev_dep)
                exporters = {}
                if ro["v"] == 2:
                    previous_combined = self.sink.get(cur["snapshot_cid"])
                    if previous_combined is None:
                        raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "previous source cut unavailable")
                    if any(ids.cid(raw) != cur[field] for raw, field in (
                            (previous_combined, "snapshot_cid"), (prev_vec, "source_vector_cid"),
                            (prev_dep, "dependency_vector_cid"))):
                        raise T.Refuse(DynStatus.REFUSED_DIGEST, "previous source closure CID differs")
                    # snapshot/current pins the previous dependency vector;
                    # recover its signed roots rather than using the new run.
                    fixed_records = {record for _, record in CITED_DOCS}
                    cur_deps = dep_vec if fast_path else cbor.decode(exp.dependency_vector)
                    previous_fixed = [(e["cid"], e["record"]) for e in prev_dependencies
                                      if e["record"] in fixed_records]
                    prev_crls = [cid for cid, record in previous_fixed if record == "crl"]
                    for prev_crl in prev_crls:
                        previous_fixed = previous_fixed + _head_crl_issuers(
                            prev_crl, prev_dependencies, self.sink.get)
                    previous_runs = [cid for cid, record in previous_fixed if record == "run-object"]
                    if len(previous_runs) != 1:
                        raise T.Refuse(DynStatus.REFUSED_BINDING, "previous RunObject is ambiguous or absent")
                    previous_run_env = self.sink.get(previous_runs[0])
                    if previous_run_env is None:
                        raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "previous RunObject unavailable")
                    if ids.cid(previous_run_env) != previous_runs[0]:
                        raise T.Refuse(DynStatus.REFUSED_DIGEST, "previous RunObject CID differs")
                    previous_run = S.RUN_OBJECTS.decode(envelope.verify(
                        "run-object", previous_run_env, self.pub).body_bytes)
                    current_fixed = [(inputs.cids()[field], record) for field, record in CITED_DOCS] + _head_crl_issuers(
                        inputs.cids()["crl_cid"], cur_deps, self.sink.get)
                    prev_exp_key = (
                        cur["snapshot_cid"],
                        cur["source_vector_cid"],
                        cur["dependency_vector_cid"],
                        tuple(previous_fixed),
                    )
                    cur_exp_key = (
                        ids.cid(exp.combined),
                        ids.cid(exp.source_vector),
                        ids.cid(exp.dependency_vector),
                        tuple(current_fixed),
                    )
                    cached_last = getattr(self, "_last_import_exporters", None)
                    if fast_path and cached_last is not None and cached_last[0] == prev_exp_key:
                        prev_exporters_val = cached_last[1]
                    else:
                        prev_exporters_val = dependency_exporters(
                            cbor.decode(previous_combined),
                            fixed_documents=(*previous_fixed, *S.run_policy_dependencies(previous_run)),
                            run_object=previous_run,
                            fetch=self.sink.get,
                        )
                    cur_exporters_val = dependency_exporters(
                        combined_rows if fast_path else cbor.decode(exp.combined),
                        fixed_documents=(*current_fixed, *S.run_policy_dependencies(ro)),
                        run_object=ro,
                        fetch=self.sink.get,
                    )
                    if fast_path:
                        self._last_import_exporters = (cur_exp_key, cur_exporters_val)
                    exporters = dict(
                        previous_exporters=prev_exporters_val,
                        current_exporters=cur_exporters_val,
                    )
                if not dependency_successor(prev_dependencies, dep_vec if fast_path else cbor.decode(exp.dependency_vector),
                                            prev_sources=prev_entries, new_sources=exp.source_entries,
                                            lineage_id=self.binding["lineage_id"], **exporters):
                    raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "dependency vector drops a cid without a newer source")
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="heads")
            if self.source_authority is not None:
                tx.compares.extend(self.source_authority())
            tx.policy(r.get("policy"), supported_versions=self.run_schemas.schemas)
            tx.row("snapshot/current", r.get("snapshot/current"))
            if over_orphan:
                # no head may be committed between the read that showed the orphan and this commit
                tx.row("heads/current", r.get("heads/current"))
            tx.put("snapshot/current", S.SNAPSHOT_INDEX.encode(new_index(r)))
            tx.charge_replay("heads", r.get("replay/index/heads"), live_window=self.live_window,
                             source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        out = T.commit(self.store, self.p, q=q, phash=phash,
                       read_suffixes=["snapshot/current", "policy", "replay/index/heads"], build=build,
                       classify=lambda r: DynStatus.RETRY_NOT_LEADER)
        if (not out.ok and out.status == DynStatus.RETRY_UNAVAILABLE
                and out.detail in ("previous vectors unavailable", "previous source cut unavailable")
                and self.source_store is self.store
                and _trunk_outage.sealed_true(ro, "heads_orphan_import")):
            # Sealed outage.heads_orphan_import only, and only after the ordinary import was refused for
            # missing predecessor bytes (the ordinary path reads nothing more than it did): once more,
            # with the published head and its bundle in the same read.
            try:
                head_row, _ = self.store.get(self.p.key("heads/current"))
            except StoreError:
                return out
            if head_row is None:
                return out
            orphan_seq[0] = S.HEADS_CURRENT.decode(head_row.value)["seq"]
            out = T.commit(self.store, self.p, q=q, phash=phash,
                           read_suffixes=["snapshot/current", "policy", "replay/index/heads", "heads/current",
                                          f"heads/bundle/{orphan_seq[0]}"], build=build,
                           classify=lambda r: DynStatus.RETRY_NOT_LEADER)
            if out.ok:
                log.warning("HEADS_ORPHAN_IMPORT_REPLACED head_seq=%d: snapshot/current named vectors no head "
                             "cites and this relay does not hold; the import was checked against the "
                             "published head's vectors", orphan_seq[0])
        return out

    def _published_cut_under_an_orphan_import(self, r: T.Reads, cur: dict, head_seq: int, exp) -> dict:
        """Sealed ``legacy_trunk_home.outage.heads_orphan_import`` only. ``snapshot/current`` (``cur``)
        names bytes this leader does not hold. Returns ``cur`` with the three content ids of the cut the
        PUBLISHED head cites, when all of this is shown from the one read ``r``; refuses as before otherwise.

        * ``heads/current`` is still the head ``head_seq`` and its committed bundle row is read;
        * that bundle cites a different cut than ``cur``: no head cites the row's vectors, so no relay
          and no learner was ever given them. They are what a leader leaves behind that committed its
          import and never committed the head (the caller holds the heads lease, so no other publisher
          is between its two commits now). When the bundle cites the SAME cut the bytes are the
          published head's own and this relay must take that head's delivery first: refused as before;
        * the export was read at or after the revision that committed the row, in the same store, so it
          is not older than the export the row came from.

        Every check of the import then runs against the published head's vectors, which is the
        succession every acceptor of the next head verifies (head to head)."""
        refuse = T.Refuse(DynStatus.RETRY_UNAVAILABLE, "previous vectors unavailable")
        head = r.decoded("heads/current", S.HEADS_CURRENT)
        bundle_row = r.get(f"heads/bundle/{head_seq}")
        if head is None or head["seq"] != head_seq or bundle_row is None:
            raise refuse
        bundle = S.HEAD_BUNDLE.decode(bundle_row.value)
        if bundle["seq"] != head_seq:
            raise refuse
        fields = ("snapshot_cid", "source_vector_cid", "dependency_vector_cid")
        if all(bundle[f] == cur[f] for f in fields):
            raise refuse
        row = r.get("snapshot/current")
        if row is None or int(row.mod_revision) > int(exp.revision):
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "the export is older than the unpublished import; re-export")
        return {**cur, **{f: bundle[f] for f in fields}}

    # -- T-43 ----------------------------------------------------------------------------
    def _check_windows(self, floor: dict, win: dict) -> None:
        """B3.3.5: both retention rows carry the sealed RunObject retained_head_window (64 in Stage 1)."""
        sealed = T.sealed_head_window(self.p.run_id)
        if floor["retained_window"] != win["retained_window"] or (
                sealed is not None and win["retained_window"] != sealed):
            raise T.Refuse(DynStatus.REFUSED_STATE, "heads floor/window retained_window differs from the sealed RunObject")

    # -- sealed relay_tier_policy.store_recovery: the sequence after an operator's store restore ----------
    def _store_restore_statement(self, row, cur: dict | None) -> dict | None:
        """The verified statement in ``row`` when it names exactly the committed head ``cur`` as the restored
        head and gives sequences up; else None (no statement, another head, nothing lost: the next
        sequence is the ordinary one)."""
        if self.store_recovery is None or row is None or cur is None:
            return None
        from . import store_recovery as _SR
        try:
            p = _SR.verify_statement(self.store_recovery, row.value)
        except DynError:
            return None
        if p["etcd_cluster_id"] != format(self.store.cluster_id or 0, "x"):
            return None
        if (p["restored_head_seq"] != cur["seq"] or p["restored_head_body_cid"] != cur["body_cid"]
                or p["restored_head_body_digest"] != cur["body_digest"]):
            return None
        return p if _SR.resume_seq(p) > cur["seq"] + 1 else None

    def store_restore_resume_seq(self, cur_row=None) -> int | None:
        """For the caller that prepares the inputs (the voter list carries the head's sequence): the sequence
        the next head must take under a store restore statement, or None for the ordinary next one."""
        if self.store_recovery is None:
            return None
        from . import store_recovery as _SR
        if cur_row is None:
            cur_row, _ = self.store.get(self.p.key("heads/current"))
        if cur_row is None:
            return None
        row, _ = self.store.get(self.p.key(_SR.STATEMENT_KEY))
        p = self._store_restore_statement(row, S.HEADS_CURRENT.decode(cur_row.value))
        return None if p is None else _SR.resume_seq(p)

    def _declared_lost(self, seq: int) -> bool:
        """True when ``seq`` is a sequence a logged, verified store restore statement gave up."""
        if self.store_recovery is None:
            return False
        from . import store_recovery as _SR
        return _SR.declared_lost(self.store, self.p, self.store_recovery, seq)

    def _reads(self, seq_hint: int | None) -> list[str]:
        r = ["heads/current", "snapshot/current", "policy", "cluster/membership", "heads/floor", "heads/window",
             "heads/retained", "replay/index/heads", "quorum-active"]
        if seq_hint is not None:
            r += [f"heads/{seq_hint}", f"heads/{seq_hint + 1}"]
        else:
            r += ["heads/1"]
        return r

    def _construct(self, r: T.Reads, inputs: HeadInputs, now_ms: int) -> dict:
        """Build the head from ONE consistent read; every publisher-side check runs here."""
        c = r.decoded("heads/current", S.HEADS_CURRENT)
        snap = r.decoded("snapshot/current", S.SNAPSHOT_INDEX)
        pol = r.decoded("policy", S.POLICY_COPIES)
        memb = r.decoded("cluster/membership", S.CLUSTER_MEMBERSHIP)
        floor = r.decoded("heads/floor", S.HEADS_FLOOR)
        win = r.decoded("heads/window", S.HEADS_WINDOW)
        if snap is None:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "no imported snapshot (run import_snapshot)")
        if floor is None or win is None or pol is None:
            raise T.Refuse(DynStatus.REFUSED_STATE, "heads floor/window/policy missing (genesis not installed)")
        self._check_windows(floor, win)
        seq = (c["seq"] + 1) if c else 1
        if self.store_recovery is not None and c is not None:
            from . import store_recovery as _SR
            restore = self._store_restore_statement(r.get(_SR.STATEMENT_KEY), c)
            if r.get(_SR.PENDING_KEY) is not None:
                # the restore tool's marker: a restored store publishes nothing until the operator's
                # statement is in (the statement's own transaction takes the marker out)
                raise T.Refuse(DynStatus.REFUSED_STATE,
                               "the control store was restored (store-restore/pending): no head until the operator's "
                               "store restore statement")
            if restore is not None:
                seq = _SR.resume_seq(restore)
                if self.p.key(f"heads/{seq}") not in r.rows:
                    raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "store restore statement moved during the read; rebuild")
        if r.get(f"heads/{seq}") is not None:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, f"heads/{seq} exists without heads/current")
        if seq < floor["seq"]:
            raise T.Refuse(DynStatus.REFUSED_FLOOR, "seq below heads/floor")
        if win["occupancy"] + 1 > win["retained_window"]:
            raise T.Refuse(DynStatus.REFUSED_LIMIT, "heads window full (head pruning T-43.F required)")
        if snap["coherent_policy_generation"] != pol["policy_seq"]:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "snapshot policy generation is stale; re-import")
        combined = self.sink.get(snap["snapshot_cid"])
        dep_bytes = self.sink.get(snap["dependency_vector_cid"])
        if combined is None or dep_bytes is None:
            raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "snapshot bytes unavailable")
        if ids.cid(combined) != snap['snapshot_cid'] or ids.cid(dep_bytes) != snap['dependency_vector_cid']:
            raise T.Refuse(DynStatus.REFUSED_DIGEST, 'imported snapshot/dependency bytes changed')
        if cbor.decode(dep_bytes) != cbor.sorted_iarray([{"cid": x, "record": n} for x, n in inputs.dependencies()],
                                                        ("cid",)):
            raise T.Refuse(DynStatus.REFUSED_DIGEST, "inputs are not the documents the imported snapshot depends on")
        elements = cbor.decode(combined)
        if len(elements) != snap["snapshot_count"]:
            raise T.Refuse(DynStatus.REFUSED_DIGEST, "snapshot_count differs from the snapshot length")
        active = [e["row"] for e in elements if e["domain"] == "relays" and e["k"].startswith("relay/")
                  and S.RELAY_RECORD.decode(e["row"])["status"] == "active"]
        prev_head = None
        if c is not None:
            prev_row = r.get(f"heads/{c['seq']}")
            if prev_row is None:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "previous head body missing")
            prev_head = S.CONTROL_HEAD.decode(prev_row.value)
        member_added = {k[len(self.p.prefix):]: v for k, v in r.rows.items()
                        if k.startswith(self.p.prefix + "cluster/member-added/")}
        self._check_inputs(inputs, policy=pol, membership=memb, export_active=active, prev_head=prev_head,
                           now_ms=now_ms, member_added=member_added)
        # B3.3.4: 4/6 voters only inside the matching unfinished replacement workflow (read in this txn).
        arow = r.get("quorum-active")
        crow = r.get(f"quorum-change/{arow.value.decode()}") if arow is not None else None
        if arow is not None and self.p.key(f"quorum-change/{arow.value.decode()}") not in r.rows:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "quorum workflow moved during the read; rebuild")
        from .quorum import check_voter_cardinality
        try:
            check_voter_cardinality(len(memb["voter_ids"]), arow, crow)
        except DynError as e:
            raise T.Refuse(e.status, str(e)) from None
        ro = self.run_schemas.decode(envelope.open_envelope(inputs.run_object_env)['body'])
        snap_bytes, fields = {}, {}
        for fld, (domains, prefix) in SNAPSHOT_SOURCES.items():
            elems = [e for e in elements if e["domain"] in domains and e["k"].startswith(prefix)]
            snap_bytes[fld] = S.snapshot_bytes(elems)
            if fld == 'fence_snapshot_cid' and 'cluster_geneses_cid' in ro:
                source_raw = self.sink.get(snap['source_vector_cid'])
                if source_raw is None or ids.cid(source_raw) != snap['source_vector_cid']:
                    raise T.Refuse(DynStatus.REFUSED_DIGEST, 'routed source vector unavailable/corrupt')
                sources = cbor.decode(source_raw)
                snap_bytes[fld], shards = fence_bundle_objects(elements, {(e['domain'], e['partition']) for e in sources})
                for cid, raw in shards.items():
                    self.sink.put(cid, raw)
            if len(snap_bytes[fld]) > (V2_SNAPSHOT_BYTES if ro['v'] == 2 else MAX_SNAPSHOT_BYTES):
                raise T.Refuse(DynStatus.REFUSED_LIMIT, f"{fld} snapshot exceeds versioned cap")
            fields[fld] = ids.cid(snap_bytes[fld])
        policy_bytes = r.get("policy").value
        vl_seq = S.VOTER_LIST.decode(envelope.open_envelope(inputs.voter_list_env)["body"])["seq"]
        if vl_seq != seq:
            raise T.Refuse(DynStatus.REFUSED_STATE, "the cited VoterList must carry this head's seq (B3.3)")
        commitments = {**inputs.cids(), "policy_cid": ids.cid(policy_bytes), **fields}
        bundle = {"v": 1, "seq": seq, "snapshot_commitments": commitments, "snapshot_cid": snap["snapshot_cid"],
                  "snapshot_count": snap["snapshot_count"], "source_vector_cid": snap["source_vector_cid"],
                  "dependency_vector_cid": snap["dependency_vector_cid"],
                  "coherent_policy_generation": snap["coherent_policy_generation"]}
        bundle_bytes = S.HEAD_BUNDLE.encode(bundle)
        body = {"v": 1, **S.binding_of(self.binding), "lineage_generation": self.lineage_generation, "seq": seq,
                "predecessor_digest": c["body_digest"] if c else ZERO_DIGEST, "time_unix_ms": int(now_ms),
                "signer_key_id": self.signer_kid, **commitments, "head_bundle_cid": ids.cid(bundle_bytes),
                "single_region": inputs.single_region}
        body_bytes = S.CONTROL_HEAD.encode(body)
        return {"seq": seq, "cur": c, "win": win, "body_bytes": body_bytes, "bundle_bytes": bundle_bytes,
                "snap_bytes": snap_bytes, "policy_bytes": policy_bytes}

    # Durable pending publication (A0-16/A0-17 across restart). The semantic request (q, payload hash, body,
    # bundle and the exact pinned input rows) is written BEFORE submission and removed only once resolved.
    def _save_pending(self, pend: dict | None, *, before_allocate=None) -> None:
        if pend is None:
            if self.state_path is not None and self.state_path.exists():
                self.state_path.unlink()
            self._pending = None
            return
        pend['closure'] = self._closure_of(pend)

        def stage_blobs():
            if hasattr(self.sink, "put_delivery"):
                self.sink.put_delivery(pend['closure'].items())
            else:
                for object_cid, blob in pend['closure'].items():
                    self.sink.put(object_cid, blob)

        if self.state_path is None:
            stage_blobs()
            if before_allocate is not None:
                before_allocate()
            self._pending = pend
            return
        # The COMPLETE closure this head cites (documents, policy, bundle, per-field snapshots, combined
        # snapshot, source and dependency vectors) is stored in the sink and persisted with the pending
        # identity BEFORE submission: a resumed publication always delivers exactly what it committed.
        inp = pend["inputs"]
        # absent rows are encoded as a one-element [key] entry (no CBOR null in the profile)
        doc = {"inputs": [inp.relay_set_env, inp.run_object_env, inp.crl_env, inp.voter_list_env,
                          1 if inp.single_region else 0, inp.member_table_env or b"", [list(e) for e in inp.source_dependencies],list(inp.corpus_sources)],
               "seq": pend["seq"], "q": pend["q"], "phash": pend["phash"], "reads": pend["reads"],
               "r0_revision": pend["r0"].revision,
               "rows": [[k] if v is None else [k, v.mod_revision, v.value] for k, v in sorted(pend["r0"].rows.items())],
               "h": {k: pend["h"][k] for k in ("body_bytes", "bundle_bytes", "policy_bytes")},
               "snaps": [[k, v] for k, v in sorted(pend["h"]["snap_bytes"].items())],
               "closure": [[c_, b_] for c_, b_ in sorted(pend["closure"].items())]}
        tmp = self.state_path.with_suffix(".tmp")

        def write_journal():
            with open(tmp, "wb") as fh:
                cbor.dump(doc, fh)
                fh.flush()
                os.fsync(fh.fileno())

        # Both destinations retain the complete original bytes. Only expose
        # the journal after its private file and all sink writes have settled.
        # In particular, an I/O refusal must never leave a resumable request
        # in memory that can reach the transaction before a durable retry.
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='head-journal') as writer:
                journal = writer.submit(write_journal)
                stage_blobs()
                journal.result()
            if before_allocate is not None:
                before_allocate()
            os.replace(tmp, self.state_path)
            dfd = os.open(self.state_path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        finally:
            tmp.unlink(missing_ok=True)
        self._pending = pend

    @contextmanager
    def _completing(self, pend: dict, signed: tuple[bytes, bytes], out: T.Outcome):
        """Keep the original pending identity until closure delivery and journal sync both finish."""
        completed = {"seq": pend["seq"], "q": pend["q"], "head_env": signed[0], "ptr_env": signed[1],
                     "receipt": S.OPERATION_RECEIPT.encode(out.receipt), "revision": out.revision,
                     "closure": [[c_, b_] for c_, b_ in sorted(pend["closure"].items())]}
        if self.state_path is None:
            yield
        else:
            tmp = self.state_path.with_suffix(".tmp")

            def write_journal():
                with open(tmp, "wb") as fh:
                    cbor.dump({"completed": completed}, fh)
                    fh.flush()
                    os.fsync(fh.fileno())

            try:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix='head-completed') as writer:
                    staged = writer.submit(write_journal)
                    yield
                    staged.result()
                os.replace(tmp, self.state_path)
                dfd = os.open(self.state_path.parent, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            finally:
                tmp.unlink(missing_ok=True)
        self._completed = completed
        self._pending = None

    def ack(self, seq: int) -> None:
        """The caller has durably delivered head ``seq``; the next publish may allocate another sequence."""
        if self._completed is not None and self._completed["seq"] == seq:
            self._completed = None
            if self.state_path is not None and self.state_path.exists():
                self.state_path.unlink()

    def drop_superseded_journal(self) -> int | None:
        """Sealed ``legacy_trunk_home.outage.heads_journal_resume`` only (the caller reads the key; nothing
        else calls this). Called by a relay that leads ``services/heads`` before it acts on its journal.

        The journal (``head-pending.cbor``: a head about to be committed, or a committed head not yet
        acknowledged) is read when this relay first publishes after its start, which can be long after it was
        written: the relay was killed around the commit of head N, came back, and another relay led and
        committed N+1 meanwhile. Acting on that journal then means signing and adopting head N under a
        committed N+1: this relay's own acceptor, which follows the store, refuses it
        (``SEQ_REGRESSION``: the CRL of N under the CRL of the accepted head; before that head is past the
        staleness bound nothing acknowledges the journal), once every turn, and the leader publishes nothing.

        One linearizable read of ``heads/current`` (a store that cannot be read: nothing is done, the journal
        is handled as before). When the committed sequence is ABOVE the journal's, the
        journal is removed and nothing of it is signed, delivered or proposed: head N, if it was committed,
        is in the store with its delivery, and the committed head that follows it was built on it. When the
        committed sequence equals the journal's (the journal's head may be the committed one and is then
        finished as before) or is below it (the journal's head is the next one to propose), nothing is done.
        Returns the committed sequence when the journal was dropped, else None."""
        journal = self._completed if self._completed is not None else self._pending
        if journal is None:
            return None
        try:
            row, _ = self.store.get(self.p.key("heads/current"))
        except (StoreUnavailable, StoreError):
            return None
        if row is None:
            return None
        committed = int(S.HEADS_CURRENT.decode(row.value)["seq"])
        if committed <= int(journal["seq"]):
            return None
        log.warning("HEAD_JOURNAL_SUPERSEDED_DROPPED seq=%d committed_seq=%d kind=%s: the journal's head is below "
                    "the committed head; nothing of it is signed or proposed, a new head is built",
                    int(journal["seq"]), committed, "completed" if self._completed is not None else "pending")
        self._save_pending(None)          # removes the journal file first: if that fails, nothing is forgotten
        self._completed = None
        self._delivered = None
        return committed

    def _load_pending(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        doc = cbor.decode(self.state_path.read_bytes())
        if "completed" in doc:
            self._completed = doc["completed"]
            for c_, b_ in self._completed.get("closure", []):   # retained until ack(seq)
                self.sink.put(c_, b_)
            for env in (self._completed["head_env"], self._completed["ptr_env"]):
                self.sink.put(ids.cid(env), env)
            return
        rows = {}
        for ent in doc["rows"]:
            rows[ent[0]] = None if len(ent) == 1 else Row(ent[0], ent[2], ent[1], 0, 0, 0)
        r0 = T.Reads(self.p, doc["r0_revision"], rows)
        h = dict(doc["h"], snap_bytes=dict(doc["snaps"]), seq=doc["seq"],
                 cur=r0.decoded("heads/current", S.HEADS_CURRENT), win=r0.decoded("heads/window", S.HEADS_WINDOW))
        i = doc["inputs"]
        self._pending = {"seq": doc["seq"], "q": doc["q"], "phash": doc["phash"], "h": h, "reads": doc["reads"],
                         "r0": r0, "inputs": HeadInputs(i[0], i[1], i[2], i[3], bool(i[4]), member_table_env=(i[5] or None) if len(i) > 5 else None, source_dependencies=tuple(tuple(e) for e in i[6]) if len(i) > 6 else (),corpus_sources=tuple(i[7]) if len(i) > 7 else ()),
                         "closure": {c_: b_ for c_, b_ in doc["closure"]}}
        for c_, b_ in self._pending["closure"].items():      # a fresh sink after restart gets every blob back
            self.sink.put(c_, b_)

    @staticmethod
    def _same_row(a: Row | None, b: Row | None) -> bool:
        if a is None or b is None:
            return a is b
        return a.key == b.key and a.mod_revision == b.mod_revision and a.value == b.value

    def _builder(self, guard: T.ElectionGuard, pend: dict):
        h, seq, reads, r0, q, phash = pend["h"], pend["seq"], pend["reads"], pend["r0"], pend["q"], pend["phash"]

        def build(r: T.Reads) -> T.Txn:
            for k in reads:
                if not self._same_row(r.get(k), r0.get(k)):
                    raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, f"input {k} moved; rebuild")
            c, win = h["cur"], h["win"]
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="heads")
            if self.source_authority is not None:
                tx.compares.extend(self.source_authority())
            tx.policy(r.get("policy"), supported_versions=self.run_schemas.schemas)
            for k in ("heads/current", "snapshot/current", "cluster/membership", "heads/floor", "heads/window",
                      "heads/retained", "quorum-active",
                      *[x for x in reads if x.startswith(("cluster/member-added/", "quorum-change/", "store-restore/"))]):
                tx.row(k, r.get(k))
            # B3.3.5: HeadsFloor.closure_digest covers the retained body CIDs (+ succession chain: none in
            # Stage 1 without T-54); the retained list rides in heads/retained, both updated atomically.
            retained = cbor.decode(r.get("heads/retained").value) if r.get("heads/retained") else []
            retained = retained + [ids.cid(h["body_bytes"])]
            floor = r.decoded("heads/floor", S.HEADS_FLOOR)
            tx.put("heads/retained", cbor.encode(retained))
            tx.put("heads/floor", S.HEADS_FLOOR.encode(dict(
                floor, term=floor["term"] + 1,
                closure_digest=sha256(cbor.encode({"retained": retained, "successions": []})))))
            if c is not None:
                tx.row(f"heads/{c['seq']}", r.get(f"heads/{c['seq']}"))
            tx.absent(f"heads/{seq}")
            tx.put(f"heads/{seq}", h["body_bytes"])
            tx.absent(f"heads/bundle/{seq}")
            tx.put(f"heads/bundle/{seq}", h["bundle_bytes"])
            tx.put("heads/current", S.HEADS_CURRENT.encode({
                "v": 1, "term": (c["term"] + 1) if c else 1, "lineage_id": self.binding["lineage_id"],
                "seq": seq, "body_cid": ids.cid(h["body_bytes"]), "body_digest": sha256(h["body_bytes"])}))
            tx.absent(f"root/head/{seq}")
            tx.put(f"root/head/{seq}", S.RETENTION_ROOT.encode({
                "v": 1, "term": 1, "object": str(seq), "root_kind": "head", "cid": ids.cid(h["body_bytes"]),
                "source_decision": sha256(h["body_bytes"]), "pin_generation": seq}))
            tx.put("heads/window", S.HEADS_WINDOW.encode(dict(win, occupancy=win["occupancy"] + 1,
                                                              term=win["term"] + 1)))
            tx.charge_replay("heads", r.get("replay/index/heads"), live_window=self.live_window,
                             source_lineage=self.binding["lineage_id"])
            # T.commit repeats this idempotently. Include the ORIGINAL route
            # guard now so delivery packs against the whole final conjunction.
            T.apply_enablement(tx,r)
            # Local source authority can repeat the original L/Q predicates.
            # Coalesce exact predicates before delivery packs the COMPLETE
            # transaction against its original operation and byte caps.
            tx.compares = list(dict.fromkeys(tx.compares))
            if self.relay_delivery:
                from . import head_delivery
                base = self._delivery_base(pend, r)
                built = head_delivery.add(tx,h['body_bytes'],pend['closure'],self.seed,
                    finalize=lambda candidate:candidate.receipt(q,phash,'OK',self.binding),base=base)
                if self.head_sections is not None:
                    pend['delivery_kind'] = ('sectioned' if base is not None and base.get('used') else 'full')
                return built
            tx.receipt(q, phash, "OK", self.binding)
            return tx
        return build

    def _submit(self, guard: T.ElectionGuard, pend: dict, inputs: HeadInputs):
        """Submit (or resubmit) one durable pending publication; the receipt always wins. The pending
        identity is retired only by its receipt or by a linearizable proof (receipt absent AND a pinned
        input moved, at one revision) that its conjunction can never succeed."""
        r0 = pend["r0"]
        out = T.commit(self.store, self.p, q=pend["q"], phash=pend["phash"], read_suffixes=pend["reads"],
                       build=self._builder(guard, pend),
                       classify=lambda rr: DynStatus.REFUSED_PREDECESSOR if any(
                           not self._same_row(rr.get(k), r0.get(k)) for k in ("heads/current", "snapshot/current",
                                                                             "policy", "cluster/membership"))
                       else DynStatus.RETRY_NOT_LEADER, attempts=1)
        if out.status in (DynStatus.OK, DynStatus.IDEMPOTENT_REPLAY):
            self._note_delivered(pend, out)
            return out, *self._sign_and_publish(pend, out)
        if out.status == DynStatus.PAYLOAD_FORK:
            self._save_pending(None)                     # q is resolved: committed with another body
            return out, None, None
        try:
            op = S.rest("op", pend["q"])
            now = T.read(self.store, self.p, [op, *pend["reads"]])
            rec = now.get(op) or T.archived_receipt(self.store, self.p, pend["q"], now.revision)
        except (StoreUnavailable, StoreError, DynError):
            return out, None, None                       # inconclusive: keep the durable pending identity
        if rec is not None:
            return self._finish_receipt(rec, now.revision, pend, inputs)
        if any(not self._same_row(now.get(k), r0.get(k)) for k in pend["reads"]):
            self._save_pending(None)                     # proven uncommittable
        return out, None, None

    # -- sectioned delivery (sealed relay_tier_policy.head_sections) --------------------------------------
    @staticmethod
    def _section_roles(pend: dict) -> dict[str, bytes]:
        """The blobs of a head that are delivered as row deltas: the combined cut and the typed snapshots."""
        h = pend["h"]
        roles = {name: ids.cid(raw) for name, raw in h["snap_bytes"].items()}
        roles["combined"] = S.HEAD_BUNDLE.decode(h["bundle_bytes"])["snapshot_cid"]
        return roles

    def _delivery_base(self, pend: dict, r: T.Reads) -> dict | None:
        """What head_delivery needs to write a sectioned delivery for ``pend``, or None for a full one:
        no sealed key, no memory of the predecessor's delivery (first head after election or restart),
        the full delivery is ``full_every`` heads back, it is below the heads floor, or the retained head
        window is short for the sealed interval (pruning keeps ``retained_window - 1`` heads; the full
        delivery a current head rests on must never be among the pruned ones)."""
        done = self._delivered
        if self.head_sections is None or done is None or done["seq"] != pend["seq"] - 1:
            return None
        if pend["seq"] - done["full_seq"] >= self.head_sections["full_every"]:
            return None
        floor = r.decoded("heads/floor", S.HEADS_FLOOR)
        if floor is None or floor["seq"] > done["full_seq"]:
            return None
        if floor["retained_window"] < 2 * self.head_sections["full_every"] + 2:
            return None
        roles = self._section_roles(pend)
        pairs = [(cid, done["roles"][name]) for name, cid in sorted(roles.items()) if name in done["roles"]]
        return {"seq": done["seq"], "full_seq": done["full_seq"], "cids": done["cids"], "blob": self.sink.get,
                "pairs": pairs}

    def _note_delivered(self, pend: dict, out: T.Outcome) -> None:
        """Remember the delivery this process just committed; anything else forgets (next one is full)."""
        if self.head_sections is None:
            return
        kind = pend.get("delivery_kind") if out.status == DynStatus.OK else None
        if kind in self.delivery_counts:
            self.delivery_counts[kind] += 1
            total = sum(self.delivery_counts.values())
            if total == 2 or total % 100 == 0:       # a line early in a run and one per hundred heads
                _LOG.info("HEAD_SECTIONS seq=%d delivery=%s full=%d sectioned=%d full_every=%d", pend["seq"], kind,
                          self.delivery_counts["full"], self.delivery_counts["sectioned"],
                          self.head_sections["full_every"])
        done = self._delivered
        if kind == "sectioned" and done is not None and done["seq"] == pend["seq"] - 1:
            full_seq = done["full_seq"]
        elif kind == "full":
            full_seq = pend["seq"]
        else:
            self._delivered = None
            return
        self._delivered = {"seq": pend["seq"], "full_seq": full_seq, "cids": frozenset(pend["closure"]),
                           "roles": self._section_roles(pend)}

    def _finish_receipt(self, rec_row: Row, revision: int, pend: dict, inputs: HeadInputs):
        self._delivered = None             # resolved by a receipt: which delivery was committed is not known
        out = T._receipt_outcome(rec_row, pend["phash"], revision)
        if out.status != DynStatus.IDEMPOTENT_REPLAY:
            self._save_pending(None)
            return out, None, None
        return out, *self._sign_and_publish(pend, out)

    def publish(self, inputs: HeadInputs, *, guard: T.ElectionGuard, now_ms: int,
                attempts: int = 3, before_allocate: Callable[[], None] | None = None
                ) -> tuple[T.Outcome, bytes | None, bytes | None]:
        """Commit heads/<n+1> and return (outcome, ControlHead envelope, HeadPointer envelope).

        Any pending (possibly committed) publication from this process OR a previous incarnation of it
        (``state_path``) is resolved first; no other sequence is allocated while it is unresolved. The
        head is constructed from one linearizable read and the transaction compares exactly those rows.
        before_allocate may interrupt a new selection after staging, before its journal is visible.
        Pending and completed replays never invoke it.
        """
        if self._completed is not None:
            # A completed-but-unacknowledged publication is returned again (A0-15); advancing the
            # periodic sequence is a distinct request issued after ack(seq).
            c = self._completed
            rec = S.OPERATION_RECEIPT.decode(c["receipt"])
            return (T.Outcome(DynStatus.IDEMPOTENT_REPLAY, c["revision"], rec["result"], rec,
                              f"head {c['seq']} awaiting ack"), c["head_env"], c["ptr_env"])
        if self._pending is not None:
            pend = self._pending
            op = S.rest("op", pend["q"])
            now = rec = None
            for _ in range(3):        # receipt + pinned inputs + archive at ONE revision; restart on compaction
                try:
                    now = T.read(self.store, self.p, [op, *pend["reads"]])
                    rec = now.get(op) or T.archived_receipt(self.store, self.p, pend["q"], now.revision)
                    break
                except Compacted:
                    now = None
                except (StoreUnavailable, StoreError, DynError) as exc:
                    # inconclusive: keep the durable pending identity, report retry
                    return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"pending lookup: {exc}"), None, None
            if now is None:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="pending lookup kept racing compaction"), None, None
            if rec is not None:
                return self._finish_receipt(rec, now.revision, pend, inputs)
            if any(not self._same_row(now.get(k), pend["r0"].get(k)) for k in pend["reads"]):
                self._save_pending(None)          # the pinned conjunction can no longer succeed
            elif self._journal_head_is_stale(pend, now_ms):
                # Sealed outage.heads_journal_resume only. No receipt: the journaled head was never committed.
                # Its body carries the time it was built at; committed now it is stale at birth, every
                # acceptor (this relay's own included) refuses it with HEAD_STALE, and a blackout re-entry
                # record that names the head before it can then never be completed. A new head is built for
                # the same sequence number below; its transaction compares the same rows.
                log.warning("HEAD_JOURNAL_STALE_DROPPED seq=%d: the journaled head was not committed and is past "
                            "the staleness bound; a new head is built", pend["seq"])
                self._save_pending(None)
                # not with THESE inputs: the caller resumed a journal and passed the journal's own
                return (T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="stale journaled head dropped; publish again"),
                        None, None)
            else:
                return self._submit(guard, pend, inputs)   # identical request; only E is current
        for _ in range(max(1, attempts)):
            cur_row, _ = self.store.get(self.p.key("heads/current"))
            hint = S.HEADS_CURRENT.decode(cur_row.value)["seq"] if cur_row else None
            mrow, _ = self.store.get(self.p.key("cluster/membership"))
            members = []
            if mrow is not None:
                m = S.CLUSTER_MEMBERSHIP.decode(mrow.value)
                members = m["voter_ids"] + m["learner_ids"]
            reads = self._reads(hint) + [f"cluster/member-added/{p.hex()}" for p in members]
            if self.store_recovery is not None:
                from . import store_recovery as _SR
                reads += [_SR.STATEMENT_KEY, _SR.PENDING_KEY]     # compared in the head transaction (see _builder)
                resume = self.store_restore_resume_seq(cur_row)
                if resume is not None:
                    reads.append(f"heads/{resume}")
            arow, _ = self.store.get(self.p.key("quorum-active"))
            if arow is not None:
                reads.append(f"quorum-change/{arow.value.decode()}")
            r0 = T.read(self.store, self.p, reads)
            try:
                h = self._construct(r0, inputs, now_ms)
            except T.Refuse as ref:
                return T.Outcome(ref.status, r0.revision, detail=ref.detail), None, None
            except DynError as e:
                return T.Outcome(e.status, r0.revision, detail=str(e)), None, None
            seq = h["seq"]
            pend = {"seq": seq, "q": T.q_key("head", self.binding["lineage_id"], seq),
                    "phash": T.payload_hash({"body_cid": ids.cid(h["body_bytes"])}), "h": h, "reads": reads,
                    "r0": r0, "inputs": inputs}
            try:
                self._save_pending(pend, before_allocate=before_allocate)
            except T.Refuse as ref:
                return T.Outcome(ref.status, r0.revision, detail=ref.detail), None, None
            res = self._submit(guard, pend, inputs)
            if res[0].status == DynStatus.REFUSED_PREDECESSOR and self._pending is None:
                continue
            return res
        return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="inputs kept moving"), None, None

    def _journal_head_is_stale(self, pend: dict, now_ms: int) -> bool:
        """Sealed ``legacy_trunk_home.outage.heads_journal_resume`` only (False without it): the pending
        head's own time is older than the run's staleness bound less the allowed clock skew."""
        ro = self.run_schemas.decode(envelope.open_envelope(pend["inputs"].run_object_env)["body"])
        if not _trunk_outage.sealed_true(ro, "heads_journal_resume"):
            return False
        built_ms = int(S.CONTROL_HEAD.decode(pend["h"]["body_bytes"])["time_unix_ms"])
        return int(now_ms) - built_ms > int(ro["timing"]["T_stale"]) - int(self.max_skew_ms)

    def _closure_of(self, pend: dict) -> dict[bytes, bytes]:
        """Every blob of the pending head's closure, read from the sink (import_snapshot stored the export)."""
        h, inp = pend["h"], pend["inputs"]
        blobs = [inp.relay_set_env, inp.run_object_env, inp.crl_env, inp.voter_list_env, h["policy_bytes"],
                 h["bundle_bytes"], *h["snap_bytes"].values()]
        out = {ids.cid(x): x for x in blobs}
        b = S.HEAD_BUNDLE.decode(h["bundle_bytes"])
        for c_ in (b["snapshot_cid"], b["source_vector_cid"], b["dependency_vector_cid"]):
            data = self.sink.get(c_)
            if data is None:
                raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "export blobs unavailable (run import_snapshot)")
            if ids.cid(data) != c_:
                raise T.Refuse(DynStatus.REFUSED_DIGEST, 'export closure blob CID differs')
            out[c_] = data
        ro = self.run_schemas.decode(envelope.open_envelope(inp.run_object_env)["body"])
        for cid, record in inp.dependencies():
            raw = self.sink.get(cid)
            if raw is None or ids.cid(raw) != cid:
                raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, f"missing durable {record} closure")
            out[cid] = raw
        rs_body = envelope.open_envelope(inp.relay_set_env)["_body"]
        if int(rs_body.get("set_seq", 1)) > 1:
            relays_p = S.Partition(self.binding["run_id"], "relays")
            for entry in rs_body.get("entries", ()):
                for cert_cid in (
                    entry.get("role_cert_cid"),
                    *entry.get("certificates", ()),
                    entry.get("probe_receipts_cid"),
                ):
                    if isinstance(cert_cid, (bytes, bytearray)) and bytes(cert_cid) not in out:
                        cid_b = bytes(cert_cid)
                        raw = self.sink.get(cid_b)
                        if raw is None:
                            row, _ = self.store.get(relays_p.key("cert-blob/" + cid_b.hex()))
                            if row is not None and row.value and ids.cid(row.value) == cid_b:
                                raw = bytes(row.value)
                                self.sink.put(cid_b, raw)
                        if raw is not None and ids.cid(raw) == cid_b:
                            out[cid_b] = raw
                        else:
                            raise T.Refuse(
                                DynStatus.RETRY_UNAVAILABLE,
                                f"missing runtime relay closure blob {cid_b.hex()}",
                            )
        vl_body = envelope.open_envelope(inp.voter_list_env)["_body"]
        relays_p = S.Partition(self.binding["run_id"], "relays")
        for v_entry in (*vl_body.get("voters", ()), *vl_body.get("learners", ())):
            cert_cid = v_entry.get("role_cert_cid")
            if isinstance(cert_cid, (bytes, bytearray)) and bytes(cert_cid) not in out:
                cid_b = bytes(cert_cid)
                raw = self.sink.get(cid_b)
                if raw is None:
                    row, _ = self.store.get(relays_p.key("cert-blob/" + cid_b.hex()))
                    if row is not None and row.value and ids.cid(row.value) == cid_b:
                        raw = bytes(row.value)
                        self.sink.put(cid_b, raw)
                if raw is not None and ids.cid(raw) == cid_b:
                    out[cid_b] = raw
        if self.relay_delivery:
            # The policy commits the order array by CID. The combined snapshot
            # need not contain the order rows. Each serving relay needs the
            # original catalog to sign even a subject's empty order selection.
            policy = S.POLICY_COPIES.decode(h["policy_bytes"])
            cid = policy["orders_cid"]
            orders = self.sink.get(cid)
            if orders is None or ids.cid(orders) != cid:
                raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, "committed order catalog unavailable")
            out[cid] = orders
        if 'cluster_geneses_cid' in ro:
            for descriptor in cbor.decode(h['snap_bytes']['fence_snapshot_cid']):
                raw = self.sink.get(descriptor['cid'])
                if raw is None or ids.cid(raw) != descriptor['cid']:
                    raise T.Refuse(DynStatus.RETRY_UNAVAILABLE, 'durable fence shard unavailable')
                out[descriptor['cid']] = raw
        return out

    def _sign_and_publish(self, pend: dict, out: T.Outcome) -> tuple[bytes, bytes]:
        seq, inputs, h = pend["seq"], pend["inputs"], pend["h"]
        committed, _ = self.store.get(self.p.key(f"heads/{seq}"))
        if committed is not None:
            body = committed.value
        else:
            # Pruned after commit (T-43.G). Only reached after a matching receipt: its payload hash binds
            # the pending body CID, so the persisted body IS the committed body.
            body = h["body_bytes"]
        from .head_delivery import signed
        head_env, ptr_env = signed(body, self.seed)
        hb = S.CONTROL_HEAD.decode(body)
        bundle_row, _ = self.store.get(self.p.key(f"heads/bundle/{seq}"))
        bundle = bundle_row.value if bundle_row is not None else h["bundle_bytes"]
        if hb["head_bundle_cid"] != ids.cid(bundle):
            raise DynError(DynStatus.REFUSED_DIGEST, "head bundle bytes do not match the committed body")
        with self._completing(pend, (head_env, ptr_env), out):
            blobs = [head_env, ptr_env, bundle, inputs.relay_set_env, inputs.run_object_env, inputs.crl_env,
                     inputs.voter_list_env]
            if body == h["body_bytes"]:
                blobs += [h["policy_bytes"], *h["snap_bytes"].values()]
            rows = [(ids.cid(data), data) for data in blobs] + list(pend["closure"].items())
            if hasattr(self.sink, "put_delivery"):
                self.sink.put_delivery(rows)
            else:
                for c_, b_ in rows:
                    self.sink.put(c_, b_)
            # Recovered success only with a deliverable closure: every blob the head and its bundle cite.
            b = S.HEAD_BUNDLE.decode(bundle)
            need = [hb[f] for f in S.SNAPSHOT_FIELDS] + [hb["head_bundle_cid"], b["snapshot_cid"],
                                                           b["source_vector_cid"], b["dependency_vector_cid"]]
            ro = self.run_schemas.decode(envelope.open_envelope(inputs.run_object_env)["body"])
            if (not inputs.policy_objects and pend.get("closure")
                    and _trunk_outage.sealed_true(ro, "heads_journal_resume")):
                # Sealed outage.heads_journal_resume only. These inputs were restored from the journal of a
                # previous incarnation (_load_pending), which does not keep their policy objects: without them
                # dependencies() cannot read the run's native exports and refuses REFUSED_DIGEST on every
                # call, after the head has been committed, so the journal is never resolved and this relay
                # can never publish again. The objects are in the journal's closure.
                inputs = replace(inputs, policy_objects=_JournalObjects(pend["closure"], self.sink))
            need += [cid for cid, _ in inputs.dependencies()]
            if 'cluster_geneses_cid' in ro:
                fence_bytes = self.sink.get(hb['fence_snapshot_cid'])
                if fence_bytes is None or ids.cid(fence_bytes) != hb['fence_snapshot_cid']:
                    raise DynError(DynStatus.RETRY_UNAVAILABLE, 'fence bundle closure unavailable')
                need += [d['cid'] for d in cbor.decode(fence_bytes)]
            missing = [c_ for c_ in need if self.sink.get(c_) is None]
            if missing:
                raise DynError(DynStatus.RETRY_UNAVAILABLE, f"{len(missing)} closure blobs unavailable for head {seq}")
        return head_env, ptr_env

    # -- T-43.F + T-43.G (C-RC2-17): raise heads/floor and delete bodies below it ----------------------
    def prune(self, guard: T.ElectionGuard, *, batch: int = PRUNE_BATCH) -> T.Outcome:
        """Keep the newest ``retained_window - 1`` head bodies so the next T-43 creation always fits.

        One conjunction raises HeadsFloor (monotone, under R(heads/current)), trims heads/retained and its
        closure digest, deletes ``heads/<s>``, ``heads/bundle/<s>`` and ``root/head/<s>`` for every pruned
        ``s < new floor`` (each C-09 compared) and decrements HeadsWindow occupancy. Bodies at or above the
        floor stay create-only. Stage 1 has no successions, so the retained closure is the retained body
        list. Returns OK with result NOOP when nothing is prunable."""
        base = T.read(self.store, self.p, ["heads/current", "heads/floor", "heads/window"])
        if self.relay_delivery:
            batch = min(batch, 1)  # Delivery pages are part of the same bounded prune CAS.
        cur = base.decoded("heads/current", S.HEADS_CURRENT)
        floor = base.decoded("heads/floor", S.HEADS_FLOOR)
        win = base.decoded("heads/window", S.HEADS_WINDOW)
        if cur is None or floor is None or win is None:
            return T.Outcome(DynStatus.OK, base.revision, "NOOP", detail="no heads yet")
        target = min(cur["seq"] - win["retained_window"] + 2, floor["seq"] + max(1, batch))
        if target <= floor["seq"]:
            return T.Outcome(DynStatus.OK, base.revision, "NOOP", detail="window not full")
        pruned = list(range(floor["seq"], target))
        q = T.q_key("head-prune", self.binding["lineage_id"], target)
        phash = T.payload_hash({"from": floor["seq"], "to": target, **S.binding_of(self.binding)})
        per = [k for s_ in pruned for k in (f"heads/{s_}", f"heads/bundle/{s_}", f"root/head/{s_}")]
        from . import head_delivery
        for s_ in pruned:
            dk = head_delivery.key(s_)
            row, _ = self.store.get(self.p.key(dk), revision=base.revision)
            if row is not None:
                per.append(dk)
                per.extend(f"{dk}/{n}" for n in range(len(head_delivery.index(row.value)["pages"])))
        reads = ["heads/current", "heads/floor", "heads/window", "heads/retained", "policy", "replay/index/heads", *per]

        def build(r: T.Reads) -> T.Txn:
            f = r.decoded("heads/floor", S.HEADS_FLOOR)
            w = r.decoded("heads/window", S.HEADS_WINDOW)
            c = r.decoded("heads/current", S.HEADS_CURRENT)
            if f is None or f["seq"] != floor["seq"] or c is None or c["seq"] < target + w["retained_window"] - 2:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "heads floor/current moved; re-plan the prune")
            self._check_windows(f, w)
            retained = cbor.decode(r.get("heads/retained").value) if r.get("heads/retained") else []
            k = len(pruned)
            if len(retained) < k:
                raise T.Refuse(DynStatus.REFUSED_STATE, "heads/retained shorter than the pruned range")
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="heads")
            tx.policy(r.get("policy"), supported_versions=self.run_schemas.schemas)
            for key in ("heads/current", "heads/floor", "heads/window", "heads/retained"):
                tx.row(key, r.get(key))
            i = -1
            for s_ in pruned:
                body = r.get(f"heads/{s_}")
                if body is None and self._declared_lost(s_):
                    # sealed relay_tier_policy.store_recovery: a sequence the operator's store restore
                    # statement gave up was never committed in this store; it holds no place in the
                    # retained list and nothing is deleted for it
                    for key in (f"heads/{s_}", f"heads/bundle/{s_}", f"root/head/{s_}"):
                        tx.absent(key)
                    k -= 1
                    continue
                i += 1
                if body is None or ids.cid(body.value) != retained[i]:
                    raise T.Refuse(DynStatus.REFUSED_STATE, f"heads/{s_} is not the retained body")
                for key in (f"heads/{s_}", f"heads/bundle/{s_}", f"root/head/{s_}"):
                    if r.get(key) is not None:
                        tx.row(key, r.get(key))
                        tx.delete(key)
                dk = head_delivery.key(s_)
                delivery = r.get(dk)
                if delivery is not None:
                    tx.row(dk, delivery)
                    tx.delete(dk)
                    for n, expected_cid in enumerate(head_delivery.index(delivery.value)["pages"]):
                        pk = f"{dk}/{n}"
                        page_row = r.get(pk)
                        if page_row is None:
                            tx.absent(pk)
                        else:
                            # Delivery pages are create-only transport copies whose exact CIDs
                            # are pinned by the row-compared index `dk`. Compare MOD_REVISION
                            # (after verifying CID) instead of echoing up to ~1 MiB of raw page
                            # bytes inside Compare.value, which exceeds etcd's 1 MiB request cap
                            # once heads/retained reaches the full 64-head window.
                            if ids.cid(page_row.value) != expected_cid:
                                raise T.Refuse(DynStatus.REFUSED_DIGEST, f"{pk} digest differs from delivery index")
                            tx.mod(pk, page_row.mod_revision)
                            tx.delete(pk)
            kept = retained[k:]
            tx.put("heads/retained", cbor.encode(kept))
            tx.put("heads/floor", S.HEADS_FLOOR.encode(dict(
                f, seq=target, term=f["term"] + 1,
                closure_digest=sha256(cbor.encode({"retained": kept, "successions": []})))))
            tx.put("heads/window", S.HEADS_WINDOW.encode(dict(w, occupancy=w["occupancy"] - k, term=w["term"] + 1)))
            tx.charge_replay("heads", r.get("replay/index/heads"), live_window=self.live_window,
                             source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=reads, build=build,
                        classify=lambda rr: DynStatus.REFUSED_PREDECESSOR)

    def maintain(self, guard: T.ElectionGuard) -> list[T.Outcome]:
        """Per-tick upkeep the heads leader runs after publish: T-43.F/G pruning, then T-63 archiving of the
        ``heads`` replay scope (C-RC2-16/17). Without both, a 10 s head cadence fills the 64-body window in
        ~11 min and the 256-key replay window in ~43 min."""
        from . import replay
        outcomes = [
            self.prune(guard),
            replay.archive(
                self.store,
                self.p,
                "heads",
                guard=guard,
                binding=self.binding,
                live_window=self.live_window,
                service="heads",
                supported_policy_versions=self.run_schemas.schemas,
            ),
        ]
        try:
            replay.prune_housekeeping_archive(
                self.store,
                self.p,
                guard=guard,
                is_housekeeping=lambda q: not _services_exported_receipt(q),
            )
        except Exception:
            log.warning("services archive housekeeping prune failed", exc_info=True)
        return outcomes

    def resign(self, seq: int) -> bytes:
        """A successor signer re-signs an already committed body; it cannot change it."""
        row, _ = self.store.get(self.p.key(f"heads/{seq}"))
        if row is None:
            raise DynError(DynStatus.REFUSED_STATE, f"heads/{seq} not committed")
        return envelope.sign("control-head", row.value, self.seed)



# ---------------------------------------------------------------------------
# Receiver: B4.6 head acceptance with a persisted floor and persisted equivocation evidence
# ---------------------------------------------------------------------------

@dataclass
class Floor:
    run_genesis_id: str
    lineage_id: str
    generation: int
    seq: int
    head_cid: bytes

    def to_json(self) -> dict:
        return {"run_genesis_id": self.run_genesis_id, "lineage_id": self.lineage_id, "generation": self.generation,
                "seq": self.seq, "head_cid": self.head_cid.hex()}

    @classmethod
    def from_json(cls, d: dict) -> "Floor":
        return cls(d["run_genesis_id"], d["lineage_id"], int(d["generation"]), int(d["seq"]), bytes.fromhex(d["head_cid"]))


@dataclass
class Accepted:
    head: dict
    head_env: bytes
    head_cid: bytes
    single_operator: bool
    relay_set: dict
    run_object: dict
    voter_list: dict
    crl: dict
    policy: dict


def own_assignment(accepted: Accepted, *, fetch: Callable[[bytes], bytes | None], geometry, composers):
    """A-L3-2 / INV-2: read OwnRows from the accepted head's CID closure on relays.

    The caller obtains Accepted through HeadAcceptor.offer (B4.6). This is a
    read of that head's coherent cut; participant effects still compare current
    own/auth/term at their relay. No trainer ControlStore connection is needed.
    """
    from mesh.runtime.owner_assignment import BlockAssignment, OWN_ROW

    if type(accepted) is not Accepted:
        raise DynError(DynStatus.REFUSED_AUTH, "an accepted ControlHead is required")
    head = S.CONTROL_HEAD.validate(accepted.head)
    if ids.cid(accepted.head_env) != accepted.head_cid or envelope.open_envelope(accepted.head_env)['body'] != S.CONTROL_HEAD.encode(head):
        raise DynError(DynStatus.REFUSED_DIGEST, "accepted head body changed")
    run = S.RUN_OBJECTS.validate(accepted.run_object)
    if S.binding_of(run) != S.binding_of(head) or geometry.blocks != tuple(range(run['geometry']['B'])) or geometry.rank_count != run['rank_count']:
        raise DynError(DynStatus.REFUSED_BINDING, "assignment geometry differs from the accepted run")
    raw = fetch(head["own_snapshot_cid"])
    if raw is None:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "accepted own page unavailable")
    if ids.cid(raw) != head["own_snapshot_cid"]:
        raise DynError(DynStatus.REFUSED_DIGEST, "own page differs from the accepted head")
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise DynError(DynStatus.SIZE_LIMIT, "own page exceeds the head snapshot cap")
    elements = cbor.decode(raw)
    S.snapshot_bytes(elements)
    own_rows = []
    for element in elements:
        own = OWN_ROW.decode(element["row"])
        if (element["domain"], element["partition"], element["k"]) != ("ownership", "0", f"own/{own['block']}"):
            raise DynError(DynStatus.RECORD_REJECTED, "own page domain/partition/block mismatch")
        own_rows.append(own)
    # B3.3.5 pins the source revision as well as the page CID. It is not a
    # synthetic etcd revision derived from the head sequence.
    bundle_bytes = fetch(head['head_bundle_cid'])
    if bundle_bytes is None:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "accepted head bundle unavailable")
    if ids.cid(bundle_bytes) != head['head_bundle_cid']:
        raise DynError(DynStatus.REFUSED_DIGEST, "head bundle differs from the accepted head")
    bundle = S.HEAD_BUNDLE.decode(bundle_bytes)
    if bundle['seq'] != head['seq'] or bundle['snapshot_commitments']['own_snapshot_cid'] != head['own_snapshot_cid']:
        raise DynError(DynStatus.REFUSED_BINDING, "own page differs from the head bundle")
    vector = fetch(bundle["source_vector_cid"])
    if vector is None:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "accepted source vector unavailable")
    if ids.cid(vector) != bundle["source_vector_cid"]:
        raise DynError(DynStatus.REFUSED_DIGEST, "source vector differs from the accepted head")
    sources = cbor.decode(vector)
    S.source_vector_bytes(sources)
    source = [s for s in sources if (s["domain"], s["partition"], s["lineage_id"]) ==
              ("ownership", "0", head["lineage_id"])]
    if len(source) != 1:
        raise DynError(DynStatus.REFUSED_BINDING, "ownership source revision absent")
    return BlockAssignment.create(binding=S.binding_of(head), revision=source[0]["revision"],
                                  geometry=geometry, own_rows=own_rows, composers=composers)


def _copy_outcome(method):
    @wraps(method)
    def call(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except T.Refuse as exc:
            return T.Outcome(exc.status, detail=exc.detail)
        except (StoreUnavailable, StoreError) as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
    return call


class CommittedCopies:
    """T-58 fold/relay imports; authenticate the exact source decision and dependency floor.

    Source verification is required. A successful byte fetch never grants authority.
    """

    def __init__(self, store, partition, binding, run_object, *, leader, verify_source, read_blob,
                 supported_run_versions=(1,)):
        from . import members, projection

        self._members, self._projection = members, projection
        self.store, self.p, self.binding = store, partition, S.LINEAGE_BINDING.validate(binding)
        self.ro = S.RUN_OBJECTS.validate(run_object)
        if self.ro['v'] not in S.supported_versions(supported_run_versions):
            raise DynError(DynStatus.UNKNOWN_FIELD, 'unsupported RunObject at copy boundary')
        if partition.run_id != self.ro['run_id'] or S.binding_of(self.ro) != S.binding_of(binding):
            raise DynError(DynStatus.REFUSED_BINDING, 'copy destination/run mismatch')
        T.require_service(leader, partition, 'source-proj')
        self.leader, self.verify_source, self.read_blob = leader, verify_source, read_blob

    def _import(self, key, raw, source, keys, validate, *, immutable):
        # Canonicalize once: source verification and the request hash see the
        # same bytes, including every source/dependency field.
        source = cbor.decode(cbor.encode(source))
        raw = bytes(raw)
        cursor_key = 'source/' + key
        scope = 'source-copy'
        index = 'replay/index/' + scope
        payload = dict(key=key, value=raw, source=source, **S.binding_of(self.binding))
        phash = T.payload_hash(payload)
        q = T.q_key('copy', phash.hex())

        def build(r):
            self._members.require(set(source) == {'domain', 'partition', 'lineage_id', 'generation', 'revision',
                                      'decision_digest', 'dependencies'}, DynStatus.REFUSED_BINDING)
            S.SOURCE_VECTOR_ENTRY.validate(dict(v=1, domain=source['domain'], partition=source['partition'],
                lineage_id=source['lineage_id'], revision=source['revision'], digest=source['decision_digest']))
            self._members.require(source['lineage_id'] == self.binding['lineage_id']
                and type(source['generation']) is int and source['generation'] > 0
                and source['revision'] > 0, DynStatus.REFUSED_PREDECESSOR)
            self._members.require(isinstance(source['dependencies'], bytes) and ids.is_cid(source['dependencies']), DynStatus.REFUSED_DIGEST)
            self._members.require(self.verify_source(cbor.decode(cbor.encode(payload))) is True, DynStatus.REFUSED_RECEIPT)
            previous = r.decoded(cursor_key, self._members.PROJECTION_CURSOR)
            if previous:
                self._members.require(previous['source_partition'] == source['partition']
                    and previous['source_lineage'] == source['lineage_id']
                    and source['generation'] >= previous['floor_generation']
                    and source['revision'] > previous['source_revision'], DynStatus.REFUSED_PREDECESSOR)
            tx = T.Txn(self.p).lineage(self.binding).leader(self.leader, service='source-proj').policy(r.get('policy'), supported_versions=(self.ro['v'],))
            policy = S.POLICY_COPIES.decode(r.get('policy').value)
            S.validate_policy_context(policy, self.binding)
            self._members.require(policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(self.ro)),
                                  DynStatus.REFUSED_BINDING)
            if immutable:
                self._members.require(r.get(key) is None, DynStatus.REFUSED_RECEIPT)
            validate(r, tx, raw, source)
            tx.row(key, r.get(key)).put(key, raw).row(cursor_key, r.get(cursor_key))
            cursor = dict(v=1, term=1 if previous is None else previous['term'] + 1,
                source_partition=source['partition'], source_lineage=source['lineage_id'],
                source_generation=source['generation'], source_revision=source['revision'],
                source_digest=source['decision_digest'], floor_generation=source['generation'],
                dependencies=source['dependencies'], heartbeat_seq=0, fresh_until=0, lease_generation=0)
            tx.put(cursor_key, self._members.PROJECTION_CURSOR.encode(cursor))
            tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                            source_lineage=self.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', self.binding)
            return tx

        try:
            return T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=['policy', key, cursor_key, index, *keys], build=build,
                retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))

    @_copy_outcome
    def cpu_work_batch(self, raw, *, source, control_key, source_authority=None):
        """Closed CPU-v2 batch import; original source-proj and replay CAS."""
        from .services.cpu_work_batch import verify_batch, key_for
        if ('cpu_ownership' not in self.ro or self.ro['v'] != 2
                or self.p.domain not in ('ownership','services')
                or self.p.partition != '0' or source['domain'] != 'grants' or source['partition'] != '0'):
            return T.Outcome(DynStatus.REFUSED_POLICY)
        value = verify_batch(raw,run=self.ro,fetch=self.read_blob,control_key=control_key)
        self._members.require(value['source_generation'] == S.cpu_batch_steps(self.ro, self.p.domain),
                              DynStatus.REFUSED_POLICY)
        key = key_for(value['participant_id'],value['incarnation'])
        def validate(r, tx, raw, src):
            self._members.require((src['generation'],src['revision'],src['decision_digest'],src['dependencies']) ==
                (value['source_generation'],value['source_revision'],value['source_digest'],value['dependencies']),
                DynStatus.REFUSED_BINDING)
            verify_batch(raw,run=self.ro,fetch=self.read_blob,control_key=control_key)
            source_head = S.CONTROL_HEAD.decode(envelope.verify('control-head',
                self.read_blob(value['source_head_cid']),control_key).body_bytes)
            self._members.require(ids.cid(r.get('policy').value) == source_head['policy_cid'],
                DynStatus.REFUSED_POLICY)
            if source_authority is not None:
                tx.compares.extend(source_authority())
        return self._import(key,raw,source,[],validate,immutable=True)

    @_copy_outcome
    def cpu_screen_cut(self, raw, *, source, control_key, source_authority=None):
        from .services.cpu_screen import verify, KEY
        if self.p.domain == 'services':
            from mesh.runtime.cpu_lifecycle import work_policy
            work_policy(self.ro)
        self._members.require(self.ro['v'] == 2 and 'cpu_ownership' in self.ro
            and self.p.domain in ('ownership','services') and self.p.partition == '0'
            and (source['domain'],source['partition']) == ('services','0'),DynStatus.REFUSED_POLICY)
        value,head,_ = verify(raw,run=self.ro,fetch=self.read_blob,control_key=control_key)
        def validate(r,tx,raw,src):
            self._members.require((src['generation'],src['revision'],src['decision_digest'],src['dependencies']) ==
                (value['source_generation'],value['source_revision'],value['source_digest'],value['dependencies']),DynStatus.REFUSED_BINDING)
            verify(raw,run=self.ro,fetch=self.read_blob,control_key=control_key)
            self._members.require(ids.cid(r.get('policy').value) == head['policy_cid'],DynStatus.REFUSED_POLICY)
            if source_authority is not None:
                tx.compares.extend(source_authority())
        return self._import(KEY,raw,source,[],validate,immutable=False)

    @_copy_outcome
    def evidence(self, key, raw, *, source):
        """T-58 closed source metadata. Importing it never grants eligibility.

        The source verifier authenticates the current accepted producer cut.
        Every immutable dependency is fetched, CID checked and retained; the
        final consumer still compares current member/session/fence and policy.
        """
        schemas = {'owner-evidence': S.OWNER_CAPABILITY_SOURCE,
                   'admission-decision': S.ADMISSION_DECISION,
                   'productive-work': S.PRODUCTIVE_WORK_EVIDENCE,
                   'relay-eligibility': S.RELAY_ELIGIBILITY_SOURCE}
        prefix = key.split('/', 1)[0]
        if self.ro['v'] != 2 or prefix not in schemas or '/' not in key:
            return T.Outcome(DynStatus.REFUSED_POLICY, detail='closed v2 source required')
        schema = schemas[prefix]
        value = schema.decode(raw)
        if prefix == 'productive-work':
            S.validate_productive_work(value)
        binding = value.get('binding', value)
        if S.binding_of(binding) != S.binding_of(self.binding):
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='source metadata belongs to another run')
        if prefix == 'productive-work' and (self.p.domain != 'services' or source['domain'] != 'grants'):
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='productive work must import G into services')
        if prefix == 'admission-decision' and self.p.domain != 'members':
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='admission decision destination must be members')
        def validate(r, tx, raw, src):
            self._members.require(value['source_generation'] == src['generation']
                and value['source_revision'] == src['revision'] and value['dependencies'] == src['dependencies'],
                DynStatus.REFUSED_BINDING)
            deps_raw = self.read_blob(src['dependencies'])
            self._members.require(deps_raw is not None and ids.cid(deps_raw) == src['dependencies'], DynStatus.REFUSED_DIGEST)
            deps = cbor.decode(deps_raw)
            S.dependency_vector_bytes(deps)
            if prefix == 'relay-eligibility':
                validate_relay_operator_dependencies(value, deps, self.read_blob)
            needed = []
            for field_name in ('evidence_cid', 'payload_cid', 'grant_cid', 'completion_cid', 'assignment_cid',
                          'role_cert_cid', 'operator_cert_cid'):
                if field_name in value:
                    needed.append(value[field_name])
            self._members.require(set(needed) <= {e['cid'] for e in deps}, DynStatus.REFUSED_RECEIPT)
            for entry in deps:
                data = self.read_blob(entry['cid'])
                self._members.require(data is not None and ids.cid(data) == entry['cid'], DynStatus.REFUSED_DIGEST)
                self._members.require(len(data) <= V2_SNAPSHOT_BYTES, DynStatus.REFUSED_LIMIT)
            for cid_field, digest_field in (('evidence_cid', 'evidence_digest'), ('payload_cid', 'payload_digest')):
                if cid_field in value and digest_field in value:
                    self._members.require(ids.sha256(self.read_blob(value[cid_field])) == value[digest_field],
                                          DynStatus.REFUSED_DIGEST)
            policy = S.POLICY_COPIES.decode(r.get('policy').value)
            if 'policy_cid' in value:
                self._members.require(value['policy_cid'] == ids.cid(r.get('policy').value), DynStatus.REFUSED_BINDING)
            if prefix == 'owner-evidence':
                self._members.require(value['capability_limits_cid'] == policy['capability_limits']
                    and value['run_object_cid'] == policy['run_object_cid'], DynStatus.REFUSED_BINDING)
            # Keep joint activation closed until all E/I/N consumers mount
            # txn.candidate_effect and servicefinish reviews the bundle.
            self._members.require('verification_policy' not in self.ro, DynStatus.REFUSED_RECEIPT)
        return self._import(key, raw, source, [], validate,
                            immutable=prefix in ('admission-decision', 'productive-work'))

    @_copy_outcome
    def relay(self, peer, raw, *, source):
        """T-58.C/U relay-copy/<peer>; verify and pin the exact source tuple."""
        from mesh.runtime.backbone.dyn_handlers.publication import source_copy_digest

        key = S.rest('relay-copy', peer)

        def validate(r, tx, raw, source):
            value = self._projection.SOURCE_COPY.decode(raw)
            old = r.decoded(key, self._projection.SOURCE_COPY)
            if old is not None:
                self._members.require(value['source_lineage'] == old['source_lineage']
                    and value['source_generation'] >= old['source_generation']
                    and value['source_revision'] > old['source_revision'], DynStatus.REFUSED_PREDECESSOR)
            self._members.require(value['copy_kind'] == 'relay' and value['source_domain'] == source['domain'] == 'relays'
                and value['source_partition'] == source['partition']
                and value['source_lineage'] == source['lineage_id']
                and value['source_generation'] == source['generation']
                and value['source_revision'] == source['revision']
                and value['dependencies'] == source['dependencies']
                and value['decision_digest'] == source_copy_digest(value), DynStatus.REFUSED_RECEIPT)
            self._members.require(value['term'] == (1 if old is None else old['term'] + 1), DynStatus.REFUSED_TERM)
            payload = self.read_blob(value['payload_cid'])
            self._members.require(payload is not None and ids.cid(payload) == value['payload_cid']
                and ids.sha256(payload) == value['payload_digest'], DynStatus.REFUSED_DIGEST)
            relay = S.RELAY_RECORD.decode(payload)
            self._members.require(relay['peer_id'] == peer, DynStatus.REFUSED_BINDING)

        return self._import(key, raw, source, [], validate, immutable=False)

    @_copy_outcome
    def fold(self, q, raw, *, source, heads, frames, publication):
        """T-58 receipt/fold/<q>; E verifies the exact two-domain fsync receipts.

        ``publication`` is the destination's real E PublicationService. The
        carried receipt is verified as a candidate; the CAS compares its actual
        absence. Every relay-copy compare from E remains in the conjunction.
        """
        from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET, PublicationService

        if type(publication) is not PublicationService or publication.store is not self.store or publication.p != self.p or publication.binding != self.binding:
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='publication verifier is not the destination')
        key = S.rest('receipt', 'fold', q)
        rs = RECEIPT_SET.decode(raw)
        if source.get('domain') != 'ownership' or self.p.domain != 'ownership':
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='fold source/destination must be ownership')
        keys = [S.rest('relay-copy', peer) for peer in rs['replica_ids']]
        heads, frames = cbor.decode(cbor.encode(heads)), tuple(frames)

        def validate(r, tx, raw, source):
            candidate = Row(self.p.key(key), raw, 0, 0, 0, 0)
            reads = replace(r, rows=dict(r.rows, **{self.p.key(key): candidate}))

            class CandidateCompares:
                def row(_, suffix, row):
                    return tx.row(suffix, r.get(key) if suffix == key else row)

            publication._receipts(reads, CandidateCompares(), q, heads, frames)

        return self._import(key, raw, source, keys, validate, immutable=True)


class Trust(Protocol):
    """Receiver trust anchors (package B TrustStore over the image root + CRL)."""

    def control_service_key(self, lineage_id: str, kid: bytes) -> bytes | None:
        """The live, unrevoked control-service pubkey for this lineage and kid, chained to the root."""

    def genesis(self, run_genesis_id: str) -> dict | None:
        """The authenticated ClusterGenesis body (lineage generation 0) for this run."""

    def succession_path(self, from_lineage: str, to_lineage: str) -> list[dict] | None:
        """Verified root-signed LineageSuccession hops from -> to, or None if not linked."""

    def relay_operators(self, relay_set: dict) -> dict[bytes, str]:
        """peer_id -> operator_id from each entry's verified relay RoleCert."""


OBSERVED_HISTORY = 64     # = sealed RunObject retained_head_window (Stage 1 seal); C-RC2-15


class HeadAcceptor:
    """B4.6 rules 1-6. ``fetch(cid)`` returns closure bytes (verified by CID here)."""

    def __init__(self, trust: Trust, *, run_genesis_id: str, t_stale_ms: int = 60_000, max_skew_ms: int = 5_000,
                 floor_path: str | os.PathLike | None = None, supported_run_versions=(1,), root_pubkey=None):
        self.root_pubkey = root_pubkey
        self.run_schemas = S.VersionedSchemas(*(s for s in (S.RUN_OBJECT, S.RUN_OBJECT_V2) if s.version in S.supported_versions(supported_run_versions)))
        self.trust = trust
        self.run_genesis_id = run_genesis_id
        self.t_stale_ms = t_stale_ms
        self.max_skew_ms = max_skew_ms
        self.floor_path = Path(floor_path) if floor_path else None
        self.floor: Floor | None = None
        self.seen: dict[tuple[str, str, int], bytes] = {}       # (genesis, lineage, seq) -> body bytes
        self.evidence: list[tuple[bytes, bytes]] = []          # conflicting envelope pairs (persisted)
        self.disqualified: set[bytes] = set()                  # head CIDs (persisted)
        self.adopted: Accepted | None = None
        self.single_operator = False
        self._envs: dict[tuple[str, str, int], bytes] = {}
        self._adopted_envs_hex: list[str] = []
        self._prev_vectors: tuple[bytes, bytes] | None = None   # (source vector, dependency vector) of the floor head
        if self.floor_path and self.floor_path.exists():
            d = json.loads(self.floor_path.read_text())
            if d.get("floor"):
                self.floor = Floor.from_json(d["floor"])
            self._adopted_envs_hex = list(d.get("adopted_envs", []))
            if d.get("prev_vectors"):
                self._prev_vectors = tuple(bytes.fromhex(x) for x in d["prev_vectors"])
            self.disqualified = {bytes.fromhex(x) for x in d.get("disqualified", [])}
            self.evidence = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in d.get("evidence", [])]
            observed = [bytes.fromhex(x) for x in d.get("observed_envs", [])]
            # Rebuild conflict tracking from every persisted signed envelope (rule 5 survives restart),
            # including authenticated envelopes that a later rule rejected.
            for env in ([bytes.fromhex(x) for x in d.get("adopted_envs", [])] + observed
                        + [e for pair in self.evidence for e in pair if e]):
                try:
                    body = envelope.open_envelope(env)["body"]
                    hb = S.CONTROL_HEAD.decode(body)
                except DynError:
                    continue
                ident = (hb["run_genesis_id"], hb["lineage_id"], hb["seq"])
                if env in observed and self.floor is not None and hb["lineage_id"] == self.floor.lineage_id \
                        and hb["seq"] < self.floor.seq - OBSERVED_HISTORY:
                    continue                     # out-of-window ordinary observation (C-RC2-15)
                self.seen.setdefault(ident, body)
                self._envs.setdefault(ident, env)

    def _persist(self) -> None:
        """Crash-safe: write tmp, fsync, rename, fsync the directory."""
        if self.floor_path is None:
            return
        d = {"floor": self.floor.to_json() if self.floor else None,
             "adopted_envs": [self.adopted.head_env.hex()] if self.adopted else self._adopted_envs_hex,
             "disqualified": sorted(x.hex() for x in self.disqualified),
             "evidence": [[a.hex(), b.hex()] for a, b in self.evidence],
             "observed_envs": sorted(e.hex() for e in self._envs.values()),
             "prev_vectors": [b.hex() for b in self._prev_vectors] if self._prev_vectors else None}
        tmp = self.floor_path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            fh.write(json.dumps(d))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.floor_path)
        dfd = os.open(self.floor_path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    def _verify_doc(self, fetch, cid: bytes, record: str, schema: S.Schema, key: bytes, ctx: dict) -> dict:
        b = fetch(cid)
        if b is None or ids.cid(b) != cid:
            raise DynError(DynStatus.RECORD_REJECTED, f"{record} missing from the fetched closure")
        body = schema.decode(envelope.verify(record, b, key).body_bytes)
        if any(body.get(k) != ctx[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
            raise DynError(DynStatus.RECORD_REJECTED, f"{record} effect context differs from the head")
        return body

    def _blob(self, fetch, cid: bytes, what: str) -> bytes:
        b = fetch(cid)
        if b is None or ids.cid(b) != cid:
            raise DynError(DynStatus.RECORD_REJECTED, f"{what} bytes do not resolve to the cited CID")
        return b

    def offer(self, head_env: bytes, *, fetch: Callable[[bytes], bytes | None], served_by: set[bytes],
              receipt_ms: int, prefetch=None) -> Accepted:
        """Judge one head envelope served by the given relay peer ids. Raises DynError(HEAD_*/...)."""
        head_cid = ids.cid(head_env)
        if head_cid in self.disqualified:
            raise DynError(DynStatus.HEAD_EQUIVOCATION, "head is disqualified equivocation evidence")
        opened = envelope.open_envelope(head_env)
        hb = S.CONTROL_HEAD.decode(opened["body"])
        key = self.trust.control_service_key(hb["lineage_id"], hb["signer_key_id"])
        if key is None:
            raise DynError(DynStatus.CERT_INVALID, "signer is not a live control-service key for this lineage")
        ver = envelope.verify("control-head", head_env, key)
        if ver.signer_key_id != hb["signer_key_id"]:
            raise DynError(DynStatus.RECORD_REJECTED, "envelope signer differs from the body's signer_key_id")
        if hb["run_genesis_id"] != self.run_genesis_id:
            raise DynError(DynStatus.WRONG_RUN, "head is for another run")
        # C-RC2-15: more than OBSERVED_HISTORY below the floor on its lineage -> plain BELOW_FLOOR, nothing
        # recorded (bounded history; such a head can never be adopted).
        if self.floor is not None and hb["lineage_id"] == self.floor.lineage_id \
                and hb["seq"] < self.floor.seq - OBSERVED_HISTORY and head_cid not in self.disqualified:
            raise DynError(DynStatus.HEAD_BELOW_FLOOR, f"seq {hb['seq']} is outside the retained history window")
        # Rule 5: two bodies at (run_genesis_id, lineage_id, seq) -> persist evidence, disqualify both
        ident = (hb["run_genesis_id"], hb["lineage_id"], hb["seq"])
        prior_env = self._env_for(ident)
        evidenced = any(ident == self._ident_of(e) for pair in self.evidence for e in pair if e)
        # B4.6 rule 5 compares ENVELOPE bytes (Ed25519 is deterministic: one key re-signing one body
        # reproduces the same bytes, so a byte difference is a different signer or body).
        if (prior_env is not None and prior_env != head_env) or (evidenced and head_cid not in self.disqualified):
            prior_env = self._env_for(ident)
            self.evidence.append((prior_env or b"", head_env))
            self.disqualified |= {head_cid} | ({ids.cid(prior_env)} if prior_env else set())
            if self.adopted is not None and self.adopted.head_cid in self.disqualified:
                self.adopted = None
            self._persist()
            raise DynError(DynStatus.HEAD_EQUIVOCATION, f"two bodies at seq {hb['seq']}")
        # Any correctly signed envelope is equivocation evidence material, even if later rules reject it:
        # it is durably recorded BEFORE any later rule can refuse it, so a restart cannot forget it.
        self.seen[ident] = opened["body"]
        if ident not in self._envs:
            self._envs[ident] = head_env
            self._persist()
        # Rule 3: freshness / skew
        delta = receipt_ms - hb["time_unix_ms"]
        if delta < -self.max_skew_ms:
            raise DynError(DynStatus.HEAD_SKEW, f"head is {-delta} ms in the future")
        if delta > self.t_stale_ms + self.max_skew_ms:
            raise DynError(DynStatus.HEAD_STALE, f"head is {delta} ms old")
        # Rule 2 / B3.11.1: generation derived from the verified genesis + succession chain
        gen = self.trust.genesis(hb["run_genesis_id"])
        if gen is None:
            raise DynError(DynStatus.CERT_INVALID, "no authenticated ClusterGenesis")
        if gen.get("run_genesis_id") != hb["run_genesis_id"] or gen.get("run_id") != hb["run_id"]:
            raise DynError(DynStatus.WRONG_RUN, "ClusterGenesis names another run")
        if hb["lineage_id"] == gen["lineage_id"]:
            derived = 0
        else:
            hops = self.trust.succession_path(gen["lineage_id"], hb["lineage_id"])
            if hops is None:
                raise DynError(DynStatus.RECORD_REJECTED, "lineage is not linked to genesis by verified successions")
            for i, h in enumerate(hops):
                if h["new_generation"] != i + 1:
                    raise DynError(DynStatus.RECORD_REJECTED, "succession generation is not absolute")
            derived = len(hops)
        if derived > MAX_LINEAGE_GENERATION:
            raise DynError(DynStatus.RECORD_REJECTED, "lineage generation above 4 ends the run (B3.11.1)")
        if hb["lineage_generation"] != derived:
            raise DynError(DynStatus.RECORD_REJECTED, "lineage_generation differs from the derived generation")
        # Floor rules (2, 6)
        f = self.floor
        if f is not None:
            if f.run_genesis_id != hb["run_genesis_id"]:
                raise DynError(DynStatus.WRONG_RUN, "floor is for another run")
            if hb["lineage_id"] == f.lineage_id:
                if hb["seq"] < f.seq:
                    raise DynError(DynStatus.HEAD_BELOW_FLOOR, f"seq {hb['seq']} < floor {f.seq}")
                if hb["seq"] == f.seq and head_cid != f.head_cid:
                    raise DynError(DynStatus.HEAD_BELOW_FLOOR, "equal floor seq with a different head CID")
            else:
                hops = self.trust.succession_path(f.lineage_id, hb["lineage_id"])
                if hops is None or derived <= f.generation:
                    raise DynError(DynStatus.HEAD_BELOW_FLOOR, "lineage change without a verified succession chain")
                if hops[0]["predecessor_final_seq"] < f.seq:
                    raise DynError(DynStatus.HEAD_BELOW_FLOOR, "floor is above the predecessor's final seq")
        if prefetch is not None:
            # Read only immutable CIDs cited by the verified head. Prefetch is
            # transport preparation. All receiver checks still read each blob.
            prefetch([hb["voter_list_cid"], hb["head_bundle_cid"], *(hb[k] for k in S.SNAPSHOT_FIELDS)])
        # Receiver checks B3.12.2: every cited signed document, schema, context, CID
        ctx = S.binding_of(hb)
        ro = self._verify_doc(fetch, hb["run_object_cid"], "run-object", self.run_schemas, key, ctx)
        if ro["run_genesis_id"] != gen["run_genesis_id"] or ro["run_id"] != gen["run_id"]:
            raise DynError(DynStatus.WRONG_RUN, "RunObject and ClusterGenesis name different runs")
        from mesh.control import production_policy as _PP
        if int(gen.get("v", 1)) >= 3 and self.root_pubkey is None:
            raise DynError(
                DynStatus.CERT_INVALID,
                "REFUSED_MISSING_PINNED_ROOT_KEY: HeadAcceptor requires pinned root_pubkey for version 3 ClusterGenesis",
            )
        try:
            _PP.enforce_genesis_run_mode_binding(gen, ro, where="head_acceptor")
        except _PP.ProductionPolicyError as exc:
            raise DynError(DynStatus.REFUSED_POLICY, str(exc)) from None
        crl = self._verify_doc(fetch, hb["crl_cid"], "crl", S.CRL_DOC, key, ctx)
        vl = self._verify_doc(fetch, hb["voter_list_cid"], "voter-list", S.VOTER_LIST, key, ctx)
        if vl["seq"] != hb["seq"]:
            raise DynError(DynStatus.RECORD_REJECTED, "VoterList seq differs from the head seq (B3.3, C-RC2-11)")
        if vl["cluster_id"] != gen["cluster_id"] or vl["etcd_cluster_id"] != gen["etcd_cluster_id"]:
            raise DynError(DynStatus.RECORD_REJECTED, "voter list cluster differs from ClusterGenesis")
        rs = self._verify_doc(fetch, hb["relay_set_cid"], "relay-set", S.RELAY_SET, key, ctx)
        if abs(crl["time_unix_ms"] - hb["time_unix_ms"]) > self.max_skew_ms:
            raise DynError(DynStatus.RECORD_REJECTED, "CRL time is not within max_skew of the head (B2.2)")
        policy = S.POLICY_COPIES.decode(self._blob(fetch, hb["policy_cid"], "policy"))
        S.validate_policy_binding(policy, ro, self._blob(fetch, hb["run_object_cid"], "run-object"))
        if ro["v"] == 2:
            validate_v2_policy_closure(ro, policy, fetch, expected_etcd_cluster_id=gen["etcd_cluster_id"],
                                       root_pubkey=self.root_pubkey, expected_cluster_genesis=gen)
        if policy["run_object_cid"] != hb["run_object_cid"]:
            raise DynError(DynStatus.RECORD_REJECTED, "policy cites a different RunObject")
        bundle = S.HEAD_BUNDLE.decode(self._blob(fetch, hb["head_bundle_cid"], "head bundle"))
        if bundle["seq"] != hb["seq"] or any(bundle["snapshot_commitments"][k] != hb[k] for k in S.SNAPSHOT_FIELDS):
            raise DynError(DynStatus.RECORD_REJECTED, "bundle commitments differ from the head")
        if bundle["coherent_policy_generation"] != policy["policy_seq"]:
            raise DynError(DynStatus.RECORD_REJECTED, "bundle policy generation differs from the cited policy")
        if prefetch is not None:
            prefetch([bundle[k] for k in ("snapshot_cid", "source_vector_cid", "dependency_vector_cid")])
        combined_elems = cbor.decode(self._blob(fetch, bundle["snapshot_cid"], "snapshot"))
        S.snapshot_bytes(combined_elems)
        if len(combined_elems) != bundle["snapshot_count"]:
            raise DynError(DynStatus.RECORD_REJECTED, "bundle snapshot_count differs from the snapshot length")
        sv_bytes = self._blob(fetch, bundle["source_vector_cid"], "source vector")
        sources = cbor.decode(sv_bytes)
        S.source_vector_bytes(sources)
        dv_bytes = self._blob(fetch, bundle["dependency_vector_cid"], "dependency vector")
        deps = cbor.decode(dv_bytes)
        S.dependency_vector_bytes(deps)
        # B3.3.5 / C-RC2-19: vectors are compatible successors of the previously accepted head's vectors.
        if self.floor is not None:
            if self._prev_vectors is None:
                raise DynError(DynStatus.RETRY_UNAVAILABLE, "previous accepted vectors unavailable")
            p_src, p_dep = (cbor.decode(b) for b in self._prev_vectors)
            linked = lambda a, b: self.trust.succession_path(a, b) is not None   # noqa: E731
            if not compatible_successor(p_src, sources, linked=linked):
                raise DynError(DynStatus.RECORD_REJECTED, "source vector is not a compatible successor")
            exporters = {}
            if ro['v'] == 2:
                previous_env = self._env_for((self.floor.run_genesis_id, self.floor.lineage_id, self.floor.seq))
                if previous_env is None or ids.cid(previous_env) != self.floor.head_cid:
                    raise DynError(DynStatus.RETRY_UNAVAILABLE, 'previous accepted source closure unavailable')
                previous_head = S.CONTROL_HEAD.decode(envelope.open_envelope(previous_env)['body'])
                previous_bundle = S.HEAD_BUNDLE.decode(self._blob(fetch, previous_head['head_bundle_cid'], 'previous bundle'))
                previous_combined = cbor.decode(self._blob(fetch, previous_bundle['snapshot_cid'], 'previous source cut'))
                previous_run = S.RUN_OBJECTS.decode(envelope.open_envelope(
                    self._blob(fetch, previous_head['run_object_cid'], 'previous RunObject'))['body'])
                previous_fixed = [(previous_head[field], record) for field, record in CITED_DOCS] + _head_crl_issuers(
                    previous_head["crl_cid"], p_dep, fetch)
                current_fixed = [(hb[field], record) for field, record in CITED_DOCS] + _head_crl_issuers(
                    hb["crl_cid"], deps, fetch)
                exporters = dict(previous_exporters=dependency_exporters(previous_combined,
                                     fixed_documents=(*previous_fixed, *S.run_policy_dependencies(previous_run)),
                                     run_object=previous_run, fetch=fetch),
                                 current_exporters=dependency_exporters(combined_elems,
                                     fixed_documents=(*current_fixed, *S.run_policy_dependencies(ro)),
                                     run_object=ro, fetch=fetch))
            if not dependency_successor(p_dep, deps, prev_sources=p_src, new_sources=sources,
                                        lineage_id=hb["lineage_id"], **exporters):
                raise DynError(DynStatus.RECORD_REJECTED, "dependency vector drops a cid without its source advancing")
        if ro["v"] == 2:
            if prefetch is not None:
                prefetch([entry["cid"] for entry in deps])
            validate_dependency_availability(deps, fetch)
            validate_source_dependencies(combined_elems, deps, fetch, policy_cid=hb["policy_cid"], run_object=ro)
            validate_v2_snapshot_cover(ro, sources, {fld: cbor.decode(self._blob(fetch, hb[fld], fld))
                for fld in SNAPSHOT_SOURCES}, combined_elems, fetch=fetch,
                run_object_env=self._blob(fetch, hb["run_object_cid"], "run-object"))
            if not set(S.run_policy_dependencies(ro)) <= {(e["cid"], e["record"]) for e in deps}:
                raise DynError(DynStatus.REFUSED_RECEIPT, "head omits sealed policy dependencies")
        validate_read_dependencies(ro, deps, fetch, key)
        dep_cids = {e["cid"]: e["record"] for e in deps}
        for fld, rec in CITED_DOCS:
            if dep_cids.get(hb[fld]) != rec:
                raise DynError(DynStatus.RECORD_REJECTED, f"dependency vector lacks {fld}")
        for fld in SNAPSHOT_SOURCES:
            if fld == 'fence_snapshot_cid' and 'cluster_geneses_cid' in ro:
                # The authenticated v2 cover above checked this descriptor
                # bundle and every shard; it is not a legacy snapshot array.
                continue
            S.snapshot_bytes(cbor.decode(self._blob(fetch, hb[fld], fld)))
        # Rule 4: operator diversity of the servers
        ops = self.trust.relay_operators(rs)
        if set(ops) != {e["peer_id"] for e in rs["entries"]}:
            raise DynError(DynStatus.RECORD_REJECTED, "relay operators do not cover the RelaySet")
        all_ops = set(ops.values())
        if not served_by or not served_by <= set(ops):
            raise DynError(DynStatus.NOT_IN_RELAY_SET, "head served by a relay outside the RelaySet")
        served_ops = {ops[p] for p in served_by}
        single = len(all_ops) < 2
        if not single and len(served_ops) < 2:
            raise DynError(DynStatus.DIVERSITY_UNMET, "head must be served by relays of two different operators")
        acc = Accepted(hb, head_env, head_cid, single, rs, ro, vl, crl, policy)
        self.single_operator = single
        self.floor = Floor(hb["run_genesis_id"], hb["lineage_id"], derived, hb["seq"], head_cid)
        self._prev_vectors = (sv_bytes, dv_bytes)          # persisted atomically with the floor below
        self.adopted = acc
        # C-RC2-15: authenticated observations are retained for the OBSERVED_HISTORY seqs at/below the
        # floor on its lineage (rule 5 detection there, before the floor rule); older ones can never be
        # adopted (rule 6) and are dropped to bound the index. Evidence pairs are kept regardless.
        for k in [k for k in self._envs if k[1] == hb["lineage_id"] and k[2] < hb["seq"] - OBSERVED_HISTORY]:
            del self._envs[k]
            self.seen.pop(k, None)
        self._persist()
        return acc

    @staticmethod
    def _ident_of(env: bytes):
        try:
            hb = S.CONTROL_HEAD.decode(envelope.open_envelope(env)["body"])
        except DynError:
            return None
        return (hb["run_genesis_id"], hb["lineage_id"], hb["seq"])

    def _env_for(self, ident) -> bytes | None:
        env = self._envs.get(ident)
        if env is None and self.adopted is not None and (self.adopted.head["lineage_id"], self.adopted.head["seq"]) == ident[1:]:
            env = self.adopted.head_env
        return env


def validate_v2_policy_closure(ro, policy, fetch, *, expected_etcd_cluster_id=None, root_pubkey=None,
                             expected_cluster_genesis=None):
    """Fetch CID-bound policy data; no fetched object independently grants authority."""
    from . import genesis
    from mesh.identity.bootstrap_contributors import check_commitment, verify as verify_bootstrap
    if expected_cluster_genesis is not None:
        check_commitment(ro, expected_cluster_genesis)
    deps = tuple(S.run_policy_dependencies(ro))
    fast_path = head_publish_fast_path_enabled()
    blobs = {}
    for cid, record in deps:
        raw = fetch(cid)
        if raw is None:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, f"missing {record} dependency")
        if ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, f"wrong {record} dependency CID")
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, f"{record} dependency exceeds v2 bulk cap")
        if not fast_path:
            cbor.check(raw)
        blobs[record] = raw
    policy_cache_budget = _cb.cache_budget_bytes("policy_closures")
    cache_key = None
    if fast_path and policy_cache_budget > 0:
        try:
            cache_key = (
                S.RUN_OBJECTS.encode(ro),
                deps,
                expected_etcd_cluster_id,
                root_pubkey,
                None if expected_cluster_genesis is None else cbor.encode(expected_cluster_genesis),
            )
        except Exception:
            cache_key = None
        if cache_key is not None:
            with _VERIFIED_V2_POLICY_CLOSURES_LOCK:
                if cache_key in _VERIFIED_V2_POLICY_CLOSURES:
                    _VERIFIED_V2_POLICY_CLOSURES.move_to_end(cache_key)
                    if policy["capability_limits"] != ro["capability_limits"]:
                        raise DynError(DynStatus.REFUSED_BINDING, "policy capability map differs")
                    return
    if fast_path:
        for raw in blobs.values():
            cbor.check(raw)
    if 'bootstrap_contributors_cid' in ro:
        if root_pubkey is None or expected_cluster_genesis is None:
            raise DynError(DynStatus.REFUSED_AUTH, 'bootstrap closure requires authenticated genesis/root')
        verify_bootstrap(blobs['bootstrap-contributors'], run=ro,
            genesis=expected_cluster_genesis, root_pubkey=root_pubkey)
    if 'native_exports_cid' in ro:
        from mesh.runtime.fleet_native_registry import inventory
        inventory(blobs['native-export-inventory-v1'],ro)
    if 'native_fold_replay' in ro:
        from mesh.control import native_fold_policy, native_numerical_policy
        native_numerical_policy.certification(ro, blobs['recompute-certification'])
        native_fold_policy.certification(ro, blobs[native_fold_policy.RECORD])
    S.validate_capability_limits(blobs["capability-limits"], ro)
    routes = cbor.decode(blobs["route-spec"])
    genesis.verify_route_spec(ro, routes)
    mapping = genesis.verify_cluster_map(cbor.decode(blobs["t1-cluster-map"]), ro, routes)
    if len(mapping["clusters"]) != 1 or "cluster_geneses_cid" in ro:
        if root_pubkey is None:
            raise DynError(DynStatus.REFUSED_AUTH, "multi-cluster head needs the authenticated root key")
        roots = genesis.verify_cluster_genesis_cover(ro, mapping, blobs.get("cluster-genesis-cover"), root_pubkey=root_pubkey)
        if expected_cluster_genesis is not None and expected_cluster_genesis not in roots.values():
            raise DynError(DynStatus.REFUSED_BINDING, "genesis cover differs from authenticated cluster root")
    if expected_etcd_cluster_id is not None and expected_etcd_cluster_id not in {
            format(e["cluster_id"], "x") for e in mapping["clusters"]}:
        raise DynError(DynStatus.REFUSED_BINDING, "head map differs from authenticated genesis cluster")
    if policy["capability_limits"] != ro["capability_limits"]:
        raise DynError(DynStatus.REFUSED_BINDING, "policy capability map differs")
    if fast_path and cache_key is not None and policy_cache_budget > 0:
        key_bytes = _cb.estimate_bytes(cache_key, _max_depth=4)
        with _VERIFIED_V2_POLICY_CLOSURES_LOCK:
            _VERIFIED_V2_POLICY_CLOSURES.put_sized(
                cache_key,
                None,
                key_bytes,
                max_bytes=policy_cache_budget,
                max_entries=_VERIFIED_V2_POLICY_CLOSURES_MAX,
            )


def require_coherent_policies(sources, combined):
    policies = [row['row'] for row in combined if row['k'] == 'policy']
    if len(policies) != len(sources) or len(set(policies)) != 1:
        raise DynError(DynStatus.REFUSED_POLICY, 'source partition policies are not coherent')


_SINGLETON_PROJECTION_CACHE = _cb.ByteBoundedOrderedDict("singleton_projections")
_SINGLETON_PROJECTION_LOCK = threading.Lock()
_SINGLETON_PROJECTION_MAX = 8


def _singleton_projection_bytes(combined_raw):
    """Derive immutable partition digests and named projections from canonical rows."""
    max_bytes = _cb.cache_budget_bytes("singleton_projections")
    if max_bytes > 0:
        with _SINGLETON_PROJECTION_LOCK:
            hit = _SINGLETON_PROJECTION_CACHE.get(combined_raw)
            if hit is not None:
                _SINGLETON_PROJECTION_CACHE.move_to_end(combined_raw)
                return hit
    else:
        with _SINGLETON_PROJECTION_LOCK:
            if _SINGLETON_PROJECTION_CACHE:
                _SINGLETON_PROJECTION_CACHE.clear()
    combined = cbor.decode(combined_raw)
    if type(combined) is not list or S.snapshot_bytes(combined) != combined_raw:
        raise DynError(DynStatus.REFUSED_DIGEST, 'invalid combined snapshot array')
    by_domain = {domain: [] for domain in S.DOMAINS}
    for row in combined:
        if row['partition'] != '0':
            raise DynError(DynStatus.REFUSED_BINDING, 'snapshot row outside the singleton cover')
        by_domain[row['domain']].append(row)
    # Filtering a validated iarray preserves its order and canonical row bytes.
    digests = tuple((domain, ids.sha256(cbor.encode(rows))) for domain, rows in by_domain.items())
    projections = tuple((name, cbor.encode([row for row in combined
        if row['domain'] in domains and row['k'].startswith(prefix)]))
        for name, (domains, prefix) in SNAPSHOT_SOURCES.items())
    policies = tuple(row['row'] for row in combined if row['k'] == 'policy')
    result = (digests, projections, policies)
    if max_bytes > 0:
        cost = (
            40 + len(combined_raw)
            + sum(128 + len(d) + len(h) for d, h in digests)
            + sum(128 + len(n) + len(b) for n, b in projections)
            + sum(64 + len(p) for p in policies)
            + 256
        )
        with _SINGLETON_PROJECTION_LOCK:
            _SINGLETON_PROJECTION_CACHE.put_sized(
                combined_raw,
                result,
                cost,
                max_bytes=max_bytes,
                max_entries=_SINGLETON_PROJECTION_MAX,
            )
    return result


def _clear_singleton_projection_cache() -> None:
    with _SINGLETON_PROJECTION_LOCK:
        _SINGLETON_PROJECTION_CACHE.clear()


_singleton_projection_bytes.cache_clear = _clear_singleton_projection_cache


def validate_singleton_snapshot_bytes(ro, sources, snapshots, combined_raw):
    """Compare every commitment of a v2 singleton cut with its exact fetched bytes."""
    if ro['v'] != 2 or 'cluster_geneses_cid' in ro:
        raise DynError(DynStatus.REFUSED_BINDING, 'expected a v2 singleton source cover')
    if len(combined_raw) > V2_SNAPSHOT_BYTES:
        raise DynError(DynStatus.REFUSED_LIMIT, 'v2 combined cut exceeds bulk cap')
    digests, projections, policies = _singleton_projection_bytes(combined_raw)
    if len(policies) != len(sources) or len(set(policies)) != 1:
        raise DynError(DynStatus.REFUSED_POLICY, 'source partition policies are not coherent')
    S.source_vector_bytes(sources)
    expected = dict(digests)
    if (len(sources) != len(expected) or {s['domain'] for s in sources} != expected.keys()
            or any(s['partition'] != '0' or s['lineage_id'] != ro['lineage_id'] for s in sources)):
        raise DynError(DynStatus.REFUSED_BINDING, 'head source vector has incomplete partition/lineage cover')
    for source in sources:
        if source['digest'] != expected[source['domain']]:
            raise DynError(DynStatus.REFUSED_DIGEST, 'source digest differs from the coherent snapshot')
    for name, projection in projections:
        raw = snapshots[name]
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'v2 snapshot exceeds per-object 1 MiB cap')
        if raw != projection:
            # Preserve canonical/schema refusals of damaged standalone objects.
            S.snapshot_bytes(cbor.decode(raw))
            raise DynError(DynStatus.REFUSED_DIGEST, 'snapshot/fence object differs from coherent combined cut')


def validate_v2_snapshot_cover(ro, sources, snapshots, combined, *, fetch=None, run_object_env=None):
    """W1 singleton coherent source/fence cover, including explicitly empty partitions."""
    if ro['v'] == 2 and 'cluster_geneses_cid' not in ro:
        # Callers supplying Python values still undergo the original schema
        # checks, including types that have the same wire encoding.
        validate_singleton_snapshot_bytes(ro, sources,
            {name: S.snapshot_bytes(snapshots[name]) for name in SNAPSHOT_SOURCES},
            S.snapshot_bytes(combined))
        return
    if ro['v'] == 2:
        require_coherent_policies(sources, combined)
    if "cluster_geneses_cid" in ro:
        return validate_sharded_snapshot_cover(ro, sources, snapshots, combined,
            fetch=fetch, run_object_env=run_object_env)
    expected = {(d, "0") for d in S.DOMAINS}
    if ({(e["domain"], e["partition"]) for e in sources} != expected or len(sources) != len(expected)
            or any(e["lineage_id"] != ro["lineage_id"] for e in sources)):
        raise DynError(DynStatus.REFUSED_BINDING, "head source vector has incomplete partition/lineage cover")
    S.source_vector_bytes(sources)
    per_source = {key: [] for key in expected}
    for e in combined:
        key = (e["domain"], e["partition"])
        if key not in expected:
            raise DynError(DynStatus.REFUSED_BINDING, "snapshot row is outside configured partitions")
        per_source[key].append(e)
    for e in sources:
        rows = per_source[(e["domain"], e["partition"])]
        rows = cbor.sorted_iarray(rows, ("domain", "partition", "k"))
        raw = S.snapshot_bytes(rows)
        if ids.sha256(raw) != e["digest"]:
            raise DynError(DynStatus.REFUSED_DIGEST, "source digest differs from the coherent snapshot")
    for name, (domains, prefix) in SNAPSHOT_SOURCES.items():
        elems = snapshots[name]
        if len(S.snapshot_bytes(elems)) > (V2_SNAPSHOT_BYTES if ro["v"] == 2 else MAX_SNAPSHOT_BYTES):
            raise DynError(DynStatus.REFUSED_LIMIT, "v2 snapshot exceeds per-object 1 MiB cap")
        wanted = [e for e in combined if e["domain"] in domains and e["k"].startswith(prefix)]
        if elems != wanted:
            raise DynError(DynStatus.REFUSED_DIGEST, "snapshot/fence object differs from coherent combined cut")


def validate_read_dependencies(ro, deps, fetch, control_key):
    """Signed corpus documents remain in the durable accepted dependency cut."""
    from mesh.data.tiles import CorpusManifest, CorpusMemberTable
    if 'native_exports_cid' in ro:
        from mesh.runtime.fleet_native_registry import dependencies
        required = dependencies(ro,fetch)
        if not set(required) <= {(e['cid'],e['record']) for e in deps}:
            raise DynError(DynStatus.REFUSED_RECEIPT,'head omits signed native export roots')
    tables = [e for e in deps if e['record'] == 'corpus-member-table']
    if 'canon_corpus' in ro:
        ccid = ro['canon_corpus']['manifest_cid']
        if {'cid': ccid, 'record': 'canon-manifest'} not in deps:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'head omits sealed canon manifest')
        raw_cm = fetch(ccid)
        if raw_cm is None or ids.cid(raw_cm) != ccid:
            raise DynError(DynStatus.REFUSED_DIGEST, 'canon manifest dependency missing/corrupt')
        if len(raw_cm) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'canon manifest exceeds snapshot limit')
        from mesh.data.canon_trust import verify_canon_manifest
        verify_canon_manifest(raw_cm, control_pubkey=control_key, run_object=ro, require_initial_pin=True)
    if 'corpus_manifest_cid' not in ro:
        if tables:
            raise DynError(DynStatus.REFUSED_BINDING, 'member table without sealed corpus')
        return
    cid = ro['corpus_manifest_cid']
    if ro["v"] == 1 and not tables:
        return
    if ro["v"] == 2 and {'cid': cid, 'record': 'corpus-manifest'} not in deps:
        raise DynError(DynStatus.REFUSED_RECEIPT, 'head omits sealed corpus manifest')
    def blob(cid):
        raw = fetch(cid)
        if raw is None or ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, 'corpus dependency missing/corrupt')
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'corpus document needs approved paging')
        return raw
    manifest = CorpusManifest(blob(cid), control_key)
    if S.binding_of(manifest.body) != S.binding_of(ro):
        raise DynError(DynStatus.REFUSED_BINDING, 'corpus run differs')
    if len(tables) > 1:
        raise DynError(DynStatus.REFUSED_BINDING, 'ambiguous member tables')
    for entry in tables:
        CorpusMemberTable(blob(entry['cid']), control_key).bind(manifest, ro,
            seq_len=ro.get('model', {}).get('sequence_length'))
    if 'cpu_execution' in ro:
        from mesh.data.cpu_corpus import payloads
        payloads(ro,deps,blob,control_key)


def validate_dependency_availability(deps, fetch):
    """Every declared v2 dependency is real bytes; a vector entry is insufficient."""
    S.dependency_vector_bytes(deps)
    for entry in deps:
        raw = fetch(entry['cid'])
        if raw is None:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, 'declared dependency is unavailable')
        if type(raw) is not bytes or ids.cid(raw) != entry['cid']:
            raise DynError(DynStatus.REFUSED_DIGEST, 'declared dependency CID differs')
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'declared dependency needs approved paging')


def validate_source_dependencies(combined, deps, fetch, *, policy_cid, run_object=None):
    """Retain the actual proof bytes of closed imported source metadata."""
    from mesh.control.native_training_source import SOURCE as NATIVE_TRAINING_SOURCE
    schemas = {'owner-evidence': S.OWNER_CAPABILITY_SOURCE,
        'admission-decision': S.ADMISSION_DECISION, 'productive-work': S.PRODUCTIVE_WORK_EVIDENCES,
        'relay-eligibility': S.RELAY_ELIGIBILITY_SOURCE, 'async-source': S.ASYNC_SOURCE,
        'proven-window': S.PROVEN_G_WINDOW, 'issue': S.ISSUED_RANGE_SOURCE,
        'terminal-work': S.TERMINAL_WORK, 'cpu-work-batch': S.CPU_WORK_BATCH,
        'cpu-screen-cut': S.CPU_SCREEN_CUT, 'cpu-handoff-input': S.CPU_HANDOFF_INPUT,
        'native-training-source': NATIVE_TRAINING_SOURCE}
    from mesh.control.native_checkpoint_metadata import validate_inventory
    validate_inventory(combined, run_object, deps, fetch)
    declared = {e['cid'] for e in deps} | {policy_cid}
    from mesh.control.native_faa_paging import accepted_work, checkpoint_samples
    paged = {}
    if accepted_work(run_object):
        from mesh.runtime.native_faa_work_pages import validated_payloads
        paged = validated_payloads(combined, deps, fetch, run=run_object)
    if checkpoint_samples(run_object):
        from mesh.runtime.native_faa_pending import validate_dependencies as validate_faa_queue
        validate_faa_queue(combined, deps, fetch, run=run_object)
    if run_object is not None and 'native_faa_paging' in run_object:
        from mesh.runtime.native_faa_pages import INDEX, PAGE, current_row, retained_indexes, source_index
        actual = {(e['cid'], e['record']) for e in deps if e['record'] in (INDEX, PAGE)}
        expected = {(source_index(row, run_object, fetch), INDEX) for row in combined if current_row(row)}
        expected.update(retained_indexes(combined, run_object, fetch))
        if expected != actual:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'native FAA page inventory differs from accepted services')
    if run_object is not None and run_object.get('cpu_lifecycle',{}).get('v')==2:
        from mesh.runtime.cpu_faa_pending import validate_dependencies as pending_dependencies
        pending_dependencies(combined,deps,fetch,run=run_object)
    if (run_object or {}).get('native_trunk_model', {}).get('v') in (3, 4, 5):
        from mesh.runtime.native_trunk_retention import validate_dependencies
        validate_dependencies(combined, deps, fetch, run=run_object)
    elif any(e['domain'] == 'placement' and e['k'].startswith(('cpu-trunk-seed/', 'trunk-parent/')) for e in combined):
        from mesh.runtime.cpu_trunk_seed import validate_dependencies
        validate_dependencies(combined, deps, fetch, run_object=run_object)
    for row in combined:
        prefix = row['k'].split('/', 1)[0]
        if prefix not in schemas:
            continue
        value = schemas[prefix].decode(row['row'])
        if prefix == 'productive-work':
            S.validate_productive_work(value)
        logical = paged.get(value.get('work_id')) if prefix == 'productive-work' and row['domain'] == 'services' else None
        cited = [v for k, v in value.items() if (k.endswith('_cid') or k == 'dependencies') and
                 not (logical is not None and k == 'payload_cid' and v == logical)]
        cited += [cid for k, values in value.items() if k.endswith('_cids') for cid in values]
        if not set(cited) <= declared:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'head omits imported source proof dependencies')
        raw = fetch(value['dependencies'])
        if raw is None or ids.cid(raw) != value['dependencies']:
            raise DynError(DynStatus.REFUSED_DIGEST, 'imported source vector missing/corrupt')
        source_deps = cbor.decode(raw)
        S.dependency_vector_bytes(source_deps)
        if (value['v'] == 2 or prefix == 'native-training-source') and {'cid': value['dependencies'], 'record': 'source-dependency-vector'} not in deps:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'head dependency label differs from imported source vector')
        if prefix == 'relay-eligibility':
            validate_relay_operator_dependencies(value, source_deps, fetch)
        required = {e['cid'] for e in source_deps if not (
            logical is not None and e == {'cid': logical, 'record': 'faa-packet-data'})}
        if not required <= declared:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'head omits nested source dependencies')


def validate_relay_operator_dependencies(value, deps, fetch):
    entries = [e for e in deps if e['record'] == 'relay-operator-policy']
    if len(entries) != 1:
        raise DynError(DynStatus.REFUSED_RECEIPT, 'relay source requires exactly one our-operator policy')
    raw = fetch(entries[0]['cid'])
    if raw is None or ids.cid(raw) != entries[0]['cid']:
        raise DynError(DynStatus.REFUSED_DIGEST, 'relay operator policy missing/corrupt')
    policy = S.RELAY_OPERATOR_POLICY.decode(raw)
    if S.binding_of(policy) != value['binding']:
        raise DynError(DynStatus.REFUSED_BINDING, 'relay operator policy belongs to another run')
    return policy


def verify_read_result(result, *, request, acceptor, fetch):
    """Check an RPC response against the caller's current adopted cut.

    The caller owns freshness/deadline/cancellation checks around this function.
    A response can only prove facts already in that head, including absence.
    """
    S.READ_REQUESTS.validate(request)
    S.READ_RESULTS.validate(result)
    if any(result[k] != v for k, v in request.items()):
        raise DynError(DynStatus.REFUSED_BINDING, 'read response identity differs')
    acc = acceptor.adopted
    if (type(acc) is not Accepted or acceptor.floor is None or acceptor.floor.head_cid != acc.head_cid
            or request['head_cid'] != acc.head_cid or acc.head_cid in acceptor.disqualified):
        raise DynError(DynStatus.HEAD_BELOW_FLOOR, 'read cut is no longer adopted')
    if S.binding_of(acc.head) != S.binding_of(request):
        raise DynError(DynStatus.REFUSED_BINDING, 'read run differs')
    control_key = lambda kid: acceptor.trust.control_service_key(request['lineage_id'], kid)
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head', acc.head_env, control_key).body_bytes)
    if ids.cid(acc.head_env) != acc.head_cid or head != acc.head:
        raise DynError(DynStatus.REFUSED_DIGEST, 'adopted head bytes changed')
    def blob(cid):
        raw = fetch(cid)
        if raw is None or ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, 'read closure missing/corrupt')
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'read object needs approved paging')
        return raw
    run = S.RUN_OBJECTS.decode(envelope.verify('run-object', blob(head['run_object_cid']), control_key).body_bytes)
    if request['v'] == 2 and run['v'] != 2:
        raise DynError(DynStatus.REFUSED_POLICY, 'v2 read requires a signed v2 RunObject')
    bundle = S.HEAD_BUNDLE.decode(blob(acc.head['head_bundle_cid']))
    proof = result['proof']
    if (proof['bundle_cid'] != acc.head['head_bundle_cid']
            or proof['source_vector_cid'] != bundle['source_vector_cid']
            or proof['dependency_vector_cid'] != bundle['dependency_vector_cid']):
        raise DynError(DynStatus.REFUSED_RECEIPT, 'read proof cites another cut')
    sources = cbor.decode(blob(bundle['source_vector_cid']))
    S.source_vector_bytes(sources)
    source = {k: proof[k] for k in ('domain', 'partition', 'lineage_id', 'revision', 'digest')}
    if source not in sources or proof['lineage_id'] != request['lineage_id']:
        raise DynError(DynStatus.REFUSED_RECEIPT, 'read source is not authenticated')
    combined = cbor.decode(blob(bundle['snapshot_cid']))
    if len(S.snapshot_bytes(combined)) > V2_SNAPSHOT_BYTES:
        raise DynError(DynStatus.REFUSED_LIMIT, 'sharded combined cut needs approved paging')
    elements = [e for e in combined if (e['domain'], e['partition']) == (proof['domain'], proof['partition'])]
    if sha256(S.snapshot_bytes(elements)) != proof['digest']:
        raise DynError(DynStatus.REFUSED_DIGEST, 'read source digest differs')
    from . import learner_tier as _LT, members as M
    term_rows = [e for e in combined if (e['domain'], e['partition'], e['k']) ==
        ('members', '0', 'pterm/' + request['participant_id'])]
    is_tier1_owner = any(
        o.get('participant_id') == request['participant_id']
        for o in (run.get('native_initialization') or {}).get('owners', ())
    )
    skip_pterm = _LT.is_enabled(run) and not is_tier1_owner
    if not skip_pterm:
        if len(term_rows) != 1:
            raise DynError(DynStatus.REFUSED_AUTH, 'read participant lacks current source')
        term = M.PARTICIPANT_TERM.decode(term_rows[0]['row'])
        if (term['participant_id'], term['incarnation'], term['status']) != (request['participant_id'], request['incarnation'], 'live'):
            raise DynError(DynStatus.WRONG_INCARNATION, 'read participant is no longer live')
    fence_key = S.rest('fence', request['participant_id'], request['incarnation'])
    if any(e['k'] == fence_key for e in combined):
        raise DynError(DynStatus.REFUSED_AUTH, 'read participant fenced')
    kind, sel = request['kind'], request['selector']
    if kind == 'head' and 'verification_policy' in run:
        raise DynError(DynStatus.REFUSED_RECEIPT, 'enabled head needs proofguard predicates')
    if kind in ('corpus-manifest', 'member', 'member-table', 'relay-set', 'policy'):
        deps = cbor.decode(blob(bundle['dependency_vector_cid']))
        S.dependency_vector_bytes(deps)
        if proof['domain'] != ('relays' if kind == 'relay-set' else 'services') or proof['partition'] != '0':
            raise DynError(DynStatus.REFUSED_BINDING, 'document read source differs')
        expected = {'corpus-manifest': run.get('corpus_manifest_cid'),
            'member': sel.get('table_cid'), 'member-table': sel.get('table_cid'),
            'relay-set': acc.head['relay_set_cid'], 'policy': acc.head['policy_cid']}[kind]
        label = 'corpus-member-table' if kind in ('member', 'member-table') else kind
        if (proof['mode'] != 'dependency' or result.get('record_cid') != expected
                or (kind != 'policy' and {'cid': expected, 'record': label} not in deps)):
            raise DynError(DynStatus.REFUSED_RECEIPT, 'read document dependency differs')
        return blob(expected)
    key, domain = read_row_key(request)
    if proof['domain'] != domain:
        raise DynError(DynStatus.REFUSED_BINDING, 'read domain differs')
    if domain == 'ownership' and kind == 'relay-copy':
        if proof['partition'] != sel['partition']:
            raise DynError(DynStatus.REFUSED_BINDING, 'relay-copy selector differs from authenticated partition')
    elif domain == 'ownership':
        from .genesis import verify_route_spec
        # Reconstruct the run from the exact signed closure, rather than a
        # caller-visible mutable Accepted.run_object map.
        run = S.RUN_OBJECTS.decode(envelope.verify('run-object', blob(head['run_object_cid']), control_key).body_bytes)
        block = sel['block']
        if block >= run['geometry']['B']:
            raise DynError(DynStatus.REFUSED_BINDING, 'ownership read block is outside the run')
        if run['v'] == 1:
            home = '0'
        else:
            routes = cbor.decode(blob(run['route_map_cid']))
            verify_route_spec(run, routes)
            home = S.ownership_home(run, routes, block)
        if home is None or proof['partition'] != home:
            raise DynError(DynStatus.REFUSED_BINDING, 'ownership proof is not from the block home')
    matches = [e for e in elements if e['k'] == key]
    if kind == 'head-absence':
        if matches:
            raise DynError(DynStatus.REFUSED_STATE, 'head exists in the authenticated cut')
        return None
    if proof['mode'] != 'row' or len(matches) != 1:
        raise DynError(DynStatus.REFUSED_RECEIPT, 'read row missing from source cut')
    raw = matches[0]['row']
    if ids.cid(raw) != result['record_cid'] or ('record_bytes' in result and result['record_bytes'] != raw):
        raise DynError(DynStatus.REFUSED_DIGEST, 'read row differs')
    if kind == 'serving' and cbor.decode(raw).get('epoch') != sel['caller_epoch']:
        raise DynError(DynStatus.REFUSED_EPOCH, 'serving caller epoch differs from accepted row')
    if kind in ('issued-range', 'terminal-work'):
        retained = (S.ISSUED_RANGE_SOURCE if kind == 'issued-range' else S.TERMINAL_WORK).decode(raw)
        if S.binding_of(retained) != S.binding_of(request) or any(retained[k] != v for k, v in sel.items()):
            raise DynError(DynStatus.REFUSED_BINDING, 'retained work/issue selector differs')
    if kind in ('session', 'owner-evidence'):
        value = cbor.decode(raw)
        if not isinstance(value, dict) or (value.get('participant_id'), value.get('incarnation')) != (sel['participant_id'], sel['incarnation']):
            raise DynError(DynStatus.WRONG_INCARNATION, 'read row subject/incarnation differs')
    return raw


def read_row_key(request):
    kind, sel = request['kind'], request['selector']
    if request['v'] == 2:
        if kind == 'issued-range':
            return S.rest('issue', sel['range_id']), 'grants'
        if kind == 'request-index':
            return S.rest('request-index', sel['participant_id'], sel['incarnation']), 'grants'
        if kind == 'terminal-work':
            return S.rest('terminal-work', sel['work_id'].hex()), 'grants'
        if kind == 'sharded-clock':
            return 'shard-clock/aggregate', 'grants'
        if kind == 'ready':
            return S.rest('ready', sel['block'], sel['attempt_id']), 'ownership'
        if kind == 'receipt':
            return S.rest('receipt', sel['object_kind'], sel['block'], sel['attempt_id']), 'ownership'
        if kind in ('relay-copy', 'relay-eligibility'):
            return S.rest(kind, sel['peer_id']), 'relays' if kind == 'relay-eligibility' else 'ownership'
        if kind == 'revoke':
            return S.rest('revoke', sel['revoke_id']), 'members'
    if kind in ('clock', 'counter'):
        return 'counters', 'grants'
    if kind in ('range', 'grant'):
        return 'range/' + sel['range_id'], 'grants'
    if kind == 'completion':
        return S.rest('completion-index', sel['range_id'], sel['part']), 'grants'
    if kind in ('own', 'head', 'head-absence', 'attempt'):
        return S.rest({'head-absence': 'head', 'attempt': 'xfer'}.get(kind, kind), sel['block']), 'ownership'
    if kind in ('current-member', 'session', 'owner-evidence'):
        prefix = {'current-member': 'part', 'session': 'sess', 'owner-evidence': 'owner-evidence'}[kind]
        return S.rest(prefix, sel['participant_id']), 'members'
    if kind == 'serving':
        return S.rest({'trunk-home': 'home', 'tile': 'tile', 'mailbox': 'mbox'}[sel['kind']], sel['object_id']), 'placement'
    raise DynError(DynStatus.UNKNOWN_FIELD, 'not a row read')


def validate_sharded_snapshot_cover(ro, sources, snapshots, combined, *, fetch, run_object_env):
    """T1 exact route/genesis/policy/source/fence cover; no global revision."""
    from . import genesis
    from .router import verify_fence_snapshots
    if fetch is None or run_object_env is None:
        raise DynError(DynStatus.MISSING_FIELD, 'sharded cover needs authenticated closure bytes')
    def blob(cid):
        raw = fetch(cid)
        if raw is None or ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, 'sharded closure missing/corrupt')
        if len(raw) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'sharded object needs approved paging')
        return raw
    routes = cbor.decode(blob(ro['route_map_cid']))
    genesis.verify_route_spec(ro, routes)
    genesis.verify_cluster_map(cbor.decode(blob(ro['cluster_map_cid'])), ro, routes)
    expected = {(e['domain'], e['partition']) for e in routes}
    S.source_vector_bytes(sources)
    if len(S.snapshot_bytes(combined)) > V2_SNAPSHOT_BYTES:
        raise DynError(DynStatus.REFUSED_LIMIT, "sharded combined cut needs approved paging")
    if ({(e['domain'], e['partition']) for e in sources} != expected or len(sources) != len(expected)
            or any(e['lineage_id'] != ro['lineage_id'] or e['revision'] <= 0 for e in sources)
            or any((e['domain'], e['partition']) not in expected for e in combined)):
        raise DynError(DynStatus.REFUSED_BINDING, 'sharded source/lineage cover differs')
    fence_raw = cbor.encode(snapshots['fence_snapshot_cid'])
    fence_cid = ids.cid(fence_raw)
    def fence_blob(cid):
        return fence_raw if cid == fence_cid else blob(cid)
    parts = [S.Partition(ro['run_id'], d, p) for d, p in expected]
    fences = verify_fence_snapshots({'fence_snapshot_cid': fence_cid}, fence_blob, partitions=parts)
    for source in sources:
        pair = source['domain'], source['partition']
        elements = [e for e in combined if (e['domain'], e['partition']) == pair]
        if ids.sha256(S.snapshot_bytes(elements)) != source['digest']:
            raise DynError(DynStatus.REFUSED_DIGEST, 'sharded source digest differs')
        rows = {e['k']: e['row'] for e in elements}
        for element in elements:
            prefix, _, number = element['k'].partition('/')
            if pair[0] == 'ownership' and prefix in ('own', 'head', 'xfer'):
                if not number.isascii() or not number.isdecimal() or str(int(number)) != number:
                    raise DynError(DynStatus.REFUSED_BINDING, 'ownership row has a malformed block key')
                if S.ownership_home(ro, routes, int(number)) != pair[1]:
                    raise DynError(DynStatus.REFUSED_BINDING, 'ownership row is outside its signed home')
        if not {'lineage', 'genesis', 'route', 'policy'} <= rows.keys():
            raise DynError(DynStatus.MISSING_FIELD, 'sharded source lacks genesis/route/policy/lineage')
        if rows['lineage'] != S.LINEAGE_BINDING.encode(S.lineage_binding(**S.binding_of(ro))):
            raise DynError(DynStatus.REFUSED_BINDING, 'sharded source lineage differs')
        gen = S.GENESIS_INSTALL.decode(rows['genesis'])
        route = S.ROUTE_RECORD.decode(rows['route'])
        policy = S.POLICY_COPIES.decode(rows['policy'])
        S.validate_policy_binding(policy, ro, run_object_env)
        sealed = next(e for e in routes if (e['domain'], e['partition']) == pair)
        if (S.binding_of(gen) != S.binding_of(ro) or gen['state'] != 'COMPLETE'
                or gen['route_generation'] != ro['route_generation'] or gen['run_object_cid'] != ids.cid(run_object_env)
                or route['run_object_cid'] != gen['run_object_cid'] or any(route[k] != v for k, v in sealed.items())):
            raise DynError(DynStatus.REFUSED_BINDING, 'sharded source genesis/route differs')
        if fences[pair] != [e for e in elements if e['k'].startswith('fence/')]:
            raise DynError(DynStatus.REFUSED_DIGEST, 'fence bundle mixes source cuts')
    for name, (domains, prefix) in SNAPSHOT_SOURCES.items():
        if name == 'fence_snapshot_cid':
            continue
        wanted = [e for e in combined if e['domain'] in domains and e['k'].startswith(prefix)]
        if snapshots[name] != wanted:
            raise DynError(DynStatus.REFUSED_DIGEST, 'sharded snapshot differs from combined cut')
        if len(S.snapshot_bytes(wanted)) > V2_SNAPSHOT_BYTES:
            raise DynError(DynStatus.REFUSED_LIMIT, 'sharded snapshot needs approved paging')
