"""A5: the single grants/0 data authority. All effects use A1 conjunctions.

No local WAL, served counter, or inference from a missing heartbeat authorizes
allocation. Mutable inputs are revision/value guarded in the executing partition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict, deque
import hashlib
import logging
import os
import threading
import time
import traceback
from time import monotonic

from mesh.control import schema as S, txn as T, members as M
from mesh.control.client import AmbiguousCommit, Compacted, StoreUnavailable, StoreError, Put
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from .tiles import CorpusManifest, require
from . import grant_profile as _GP
from .canon_authority_state import (
    CANON_ACTIVE_MANIFEST_KEY,
    TRUSTED_BLOCK_HEALTHY,
    CANON_PENDING_REV_KEY,
    CANON_SCHED_CHUNK_PREFIX,
    CANON_SCHED_KEY,
    DEFAULT_CORRUPT_REPORT_MIN_INTERVAL_MS,
    DEFAULT_QUARANTINE_WINDOW_MS,
    CanonManifestStore,
    activate_canon_revision,
    allocate_canon_range,
    canon_parts_from_interval,
    compress_manifest_env,
    decode_canon_sched_rows,
    decompress_manifest_env,
    encode_canon_sched_rows,
    init_canon_sched,
    maybe_auto_reset_quarantine_halt,
    quarantine_quiet_window_elapsed,
    reclaim_canon_parts,
    record_corrupt_report,
    reset_quarantine_halt,
    validate_canon_visit_interval,
)


COUNTERS = M.record('grant-counters', 'served:uint completed:uint abandoned:uint outstanding:uint allocation_cursor:uint clock_seq:uint young_outstanding:uint quota:uint young_quota:uint active_range_counts:uint index_cid:cid term:uint')
INDEX = M.record('grant-index', 'term:uint participant_id:tstr incarnation?:uint active_count:uint young_count:uint')
ABANDON_COMPLETE = M.record('abandon-complete',
    'revoke_id:hex32 participant_id:tstr incarnation:uint fence_id:hex32 outstanding:uint '
    'abandon_receipt_digest:digest settled_ranges_cid:cid cursor:uint term:uint',
    validator=lambda row: require(row['fence_id'] == row['revoke_id'] and row['outstanding'] == 0,
        message='grants settlement differs from its terminal fence'))


def _completion_site(exc,operation='cpu-complete'):
    # Program counters only: no exception text, request, signature or tensor.
    status=getattr(exc,'status',D.RETRY_UNAVAILABLE)
    logging.getLogger(__name__).warning('g.%s refused %s at %s',operation,status.name,
        [(frame.name,frame.lineno) for frame in traceback.extract_tb(exc.__traceback__)[-32:]])
AGE = M.record('age-copy', 'term:uint participant_id:tstr incarnation:uint admitted_unix_ms:unix_ms age_policy_digest:digest source_term:uint')
RANGE = M.record('grant-range', 'range_id:hex32 participant_id:tstr incarnation:uint request_seq:uint visit_interval:map tile_parts_cid:cid part_count:uint token_count:uint remaining_tokens:uint reserved_completion_slots:uint charged_young:bool quota_generation:uint state:tstr issued_clock:uint clock_seq:uint term:uint')
PART = M.record('grant-part', 'range_id:hex32 part:uint tokens:uint')
COMPLETION = M.record('completion-index', 'term:uint range_id:hex32 part:uint tokens:uint payload_hash:digest result:tstr', context=True)
RECEIPT = M.record('grant-receipt', 'range_id:hex32 request_seq:uint participant_id:tstr incarnation:uint payload_hash:digest token_count:uint result:tstr remaining_tokens:uint cursor:uint term:uint')
QUOTA = M.record('grant-quota', 'term:uint shard:uint generation:uint tokens:uint young_tokens:uint shrink_ack:bool install_ack:bool cursor_interval:map transfer_id:tstr')
AGGREGATE = M.record('clock-aggregate', 'term:uint clock_seq:uint source_vector_cid:cid source_vector_digest:digest served:uint completed:uint abandoned:uint outstanding:uint')
CORPUS = M.record('grant-corpus', 'manifest_cid:cid')


def validate_range_record(row):
    """Closed grant shape, independent of the manifest's byte/layout checks."""
    interval = row['visit_interval']
    if isinstance(interval, dict) and interval.get('kind') == 'canon_range':
        validate_canon_visit_interval(interval)
        require(row['part_count'] == len(interval['block_indices'])
                and row['token_count'] == sum(interval['part_tokens']),
                message='canon grant range extent mismatch')
    else:
        require(set(interval) in ({'tile_start', 'tile_end'},
            {'tile_start', 'tile_end', 'start_part', 'end_part'}), message='grant interval fields')
        for name, value in interval.items():
            S._check_scalar(name, S.UINT, value)
        require(interval['tile_start'] < interval['tile_end'], message='grant interval extent')
        if 'start_part' in interval:
            require(interval['end_part'] > 0 and (interval['tile_end'] > interval['tile_start'] + 1
                    or interval['start_part'] < interval['end_part']), message='grant partial interval')
    require(row['state'] == 'OUTSTANDING' and row['part_count'] > 0
        and 0 < row['remaining_tokens'] <= row['token_count']
        and 0 < row['reserved_completion_slots'] <= 2 * row['part_count']
        and row['reserved_completion_slots'] % 2 == 0, message='grant range extent/state')


def validate_range_binding(row, run_object):
    expected = T.payload_hash(dict(participant_id=row['participant_id'], incarnation=row['incarnation'],
        request_seq=row['request_seq'], **S.binding_of(run_object))).hex()[:32]
    require(row['range_id'] == expected, message='grant original issue/run identity')


# Original bounded request-index/replay reply bytes (A5's retained exact reply).
REPLY_BODY = M.record('grant-reply-body', 'clock_seq:uint served:uint range_id:hex32 issued_clock:uint aggregate_seq:uint shard:uint')
SAVED_REPLY = S.Schema('grant-saved-reply', (
    S.F('v', S.UINT, required=False), S.F('request_seq', S.UINT),
    S.F('range', S.MAP, schema=RANGE), S.F('body', S.MAP, schema=REPLY_BODY)),
    validator=lambda r: require(r['request_seq'] == r['range']['request_seq']
        and all(r['body'][k] == r['range'][k] for k in ('range_id', 'issued_clock', 'clock_seq'))
        and r['body']['aggregate_seq'] == r['body']['clock_seq']
        and r['body']['served'] == r['body']['issued_clock'] and r['body']['shard'] == 0,
        message='retained grant reply differs'))


def validate_saved_reply(reply):
    # SAVED_REPLY is an unversioned nested map in the original on-disk record.
    require(type(reply) is dict and 'v' not in reply, message='nested grant reply version')
    SAVED_REPLY.validate(dict(reply, v=1))
    validate_range_record(reply['range'])
    require(reply['range']['remaining_tokens'] == reply['range']['token_count']
            and reply['range']['reserved_completion_slots'] == 2 * reply['range']['part_count'],
            message='retained reply is not the original issued range')


REQUEST_INDEX = S.Schema('grant-request-index', (
    S.F('v', S.UINT), S.F('sequence', S.UINT), S.F('replies', S.ARRAY,
        elem=S.F('reply', S.MAP, check=validate_saved_reply), max_len=8)),
    validator=lambda r: require(
        [x['request_seq'] for x in r['replies']] == sorted({x['request_seq'] for x in r['replies']})
        and all(x['request_seq'] <= r['sequence'] for x in r['replies']),
        message='retained grant reply sequence'))


def validate_issued_source(value, run_object):
    """The retained issue is exactly the issuer's original range and identity."""
    S.ISSUED_RANGE_SOURCE.validate(value)
    grant = RANGE.decode(value['grant_bytes'])
    validate_range_record(grant)
    validate_range_binding(grant, run_object)
    payload = dict(participant_id=value['participant_id'], incarnation=value['incarnation'],
                   request_seq=value['request_sequence'])
    require((grant['range_id'], grant['participant_id'], grant['incarnation'], grant['request_seq']) ==
        (value['range_id'], value['participant_id'], value['incarnation'], value['request_sequence'])
        and grant['remaining_tokens'] == grant['token_count']
        and value['original_q'] == T.q_key('issue', value['participant_id'], value['incarnation'], value['request_sequence'])
        and value['original_payload_hash'] == T.payload_hash(payload), message='retained original issue identity')
    return value
_DEADLINE = ContextVar('grant_request_deadline', default=None)


def age_policy_digest(ro):
    return T.payload_hash({'probation_windows': ro['probation_windows']})


def _settlement_part_limit(ro):
    # Largest T-31.U continuation, including a simultaneous budget alarm.
    compares = dict(election=4, lineage=1, policy=3, route=2, fence=2, counters=2,
                    pid_index=2, inc_index=2, range=2, abandon_summary=2,
                    chunk_absent=1, complete_absent=1, replay_index=2,
                    budget_action=2, operation_absent=1)
    writes = dict(counters=1, pid_index=1, inc_index=1, range_delete=1,
                  replay_index=1, chunk=1, summary=1, budget_action=1, operation=1)
    return max(0, min(ro['max_parts_per_range'],
        (ro['limits']['max_txn_ops'] - sum(compares.values()) - sum(writes.values())) // 2))


def compute_class_grant_sizing(
    *,
    measured_tokens_per_s: int,
    grant_target_s: int = 90,
    block_tokens: int = 65_536,
    max_parts_per_grant: int = 30,
    max_range_tokens: int = 64_000_000,
) -> dict[str, float | int]:
    """Compute class-based grant sizing so a learner needs a grant every 60-120 s at its speed.

    Derived strictly from sealed parameters (``measured_tokens_per_s``, ``limits.grant_target_s``,
    ``canon_corpus.blocks_per_grant``, ``max_range_tokens``, and ``settlement_part_limit``) so
    fast hardware receives proportionally larger grants while slow hardware receives smaller grants,
    keeping per-grant duration near ``grant_target_s`` and mid-grant crash reclaim atomic within
    ``max_txn_ops``.
    """
    rate = max(1, int(measured_tokens_per_s))
    target_s = max(1, int(grant_target_s))
    btok = max(1, int(block_tokens))
    max_parts = max(1, min(32, int(max_parts_per_grant)))
    raw_cap = min(rate * target_s, int(max_range_tokens))
    # Cap grant_token_cap cleanly within rate * grant_target_s (required by NativeGrantExecution)
    grant_token_cap = max(btok, raw_cap) if btok <= rate * target_s else rate * target_s
    blocks_fit = max(1, min(max_parts, grant_token_cap // btok))
    actual_tokens = blocks_fit * btok
    return {
        "measured_tokens_per_s": rate,
        "grant_target_s": target_s,
        "grant_token_cap": int(grant_token_cap),
        "target_blocks": int(blocks_fit),
        "target_tokens": int(actual_tokens),
        "target_duration_s": round(actual_tokens / float(rate), 2),
    }


def effective_live_lead_cap(
    ro: dict,
    *,
    live_learners: int,
    block_tokens: int = 65_536,
    headroom_num: int = 5,
    headroom_den: int = 4,
) -> int:
    """Compute the live-fleet lead token ceiling derived from grant size and live learner count.

    - Bounded above by the sealed ``ro['lead_fleet_tokens']`` and below by ``1_000_000``.
    - At ``blocks_per_grant=16`` (1,048,576 tokens/grant) and ``max_outstanding_ranges=2``,
      every live learner needs at least 2,097,152 tokens of lead; this helper scales
      proportionally with ``live_learners * max_outstanding_ranges * blocks_per_grant * block_tokens``.
    """
    sealed_cap = int(ro["lead_fleet_tokens"])
    if not ro.get("open_admission"):
        return sealed_cap
    bpg = int((ro.get("canon_corpus") or {}).get("blocks_per_grant", 4) or 4)
    max_out = max(1, int(ro.get("max_outstanding_ranges", 2) or 2))
    grant_tok = max(1, bpg) * max(1, int(block_tokens))
    n_live = max(1, int(live_learners))
    needed = (n_live * max_out * grant_tok * headroom_num + headroom_den - 1) // headroom_den
    return min(sealed_cap, max(1_000_000, needed))


COMPLETED_GRANT_PREFIX = 'completed-grant/'
COMPLETED_GRANT_RECORD = M.record(
    'completed-grant',
    'range_id:hex32 participant_id:tstr incarnation:uint tokens:uint visit_interval:map completed_unix_ms:unix_ms schedule_pos:uint shard_id:uint',
)


def completed_grant_key(range_id: str) -> str:
    """Durable completed-grant record key inside ``grants/0`` (survives archival & batch-retire; prunable by schedule_pos)."""
    return S.rest('completed-grant', str(range_id))


def read_completed_grant_records(
    store,
    run_id: str,
    *,
    participant_id: str | None = None,
    min_schedule_pos: int = 0,
    revision: int = 0,
) -> list[dict]:
    """Read durable completed-grant records for guards intake (survives archival and batch-retire)."""
    p = S.Partition(run_id, 'grants', '0')
    rows, _ = store.range_prefix(p.key(COMPLETED_GRANT_PREFIX), revision=revision)
    out: list[dict] = []
    for row in rows:
        try:
            rec = COMPLETED_GRANT_RECORD.decode(row.value)
        except Exception:
            continue
        if participant_id is not None and rec['participant_id'] != str(participant_id):
            continue
        if int(rec['schedule_pos']) < int(min_schedule_pos):
            continue
        out.append(rec)
    out.sort(key=lambda r: (int(r['schedule_pos']), int(r['completed_unix_ms']), str(r['range_id'])))
    return out


def shard_lead_quota(total_tokens: int, shard_id: int, shard_count: int) -> int:
    """Partition a fleet-wide sealed lead token cap across K shards so sum(shard quotas) == total_tokens."""
    k = max(1, int(shard_count))
    s = int(shard_id)
    base, rem = divmod(int(total_tokens), k)
    return base + (1 if s < rem else 0)


def grant_shard_service_name(shard_id: int) -> str:
    """Election service name inside ``grants/0`` for grant shard ``shard_id``."""
    s = int(shard_id)
    return 'data' if s == 0 else f'data-{s}'


def grant_shard_retention_service_name(shard_id: int) -> str:
    """Retention election service name inside ``grants/0`` for grant shard ``shard_id``."""
    s = int(shard_id)
    return 'retention' if s == 0 else f'retention-{s}'


def grant_shard_counters_key(shard_id: int) -> str:
    s = int(shard_id)
    return 'counters' if s == 0 else f's/{s}/counters'


def grant_shard_canon_sched_key(shard_id: int) -> str:
    s = int(shard_id)
    return CANON_SCHED_KEY if s == 0 else f's/{s}/{CANON_SCHED_KEY}'


def grant_shard_canon_sched_chunk_prefix(shard_id: int) -> str:
    s = int(shard_id)
    return CANON_SCHED_CHUNK_PREFIX if s == 0 else f's/{s}/{CANON_SCHED_CHUNK_PREFIX}'


def grant_shard_id_from_guard(leader) -> int:
    """Decode grant shard id (0 for 'data', s for 'data-<s>') from an ElectionGuard."""
    rec = S.LEADER_RECORD.decode(leader.value)
    svc = str(rec.get('service') or '')
    if svc == 'data':
        return 0
    if svc.startswith('data-'):
        rest = svc[5:]
        if rest.isdigit() and int(rest) > 0:
            return int(rest)
    raise DynError(D.RETRY_NOT_LEADER, f'LeaderRecord service {svc!r} is not a grants data shard')


def genesis_rows(ro: dict, manifest, *, shard_id: int | None = None, shard_count: int | None = None):
    """Rows for T-57 bootstrap_rows['grants/0']; never initialize/reset on issue.

    When ``grant_shards == 1`` (default), output is byte-identical to 589306942.
    When ``grant_shards > 1`` and ``shard_id is None``, seeds shard 0 at its
    canonical keys plus shards ``1..K-1`` at disjoint ``s/<s>/*`` and ``quota/<s>``
    keys inside ``grants/0`` so every shard runs under the real T-55 relay
    eligibility projection without adding extra partitions to ``route_spec``.
    """
    from mesh.control import canon_corpus_policy as CCP
    k = CCP.grant_shard_count(ro) if shard_count is None else int(shard_count)
    target_shards = [int(shard_id)] if shard_id is not None else list(range(k))
    require(1 <= k <= 16 and all(0 <= s < k for s in target_shards), D.REFUSED_STATE, f'invalid grant shard {shard_id}/{k}')
    for key in ('lead_fleet_tokens', 'lead_young_tokens', 'lead_young_inc_tokens'):
        require(type(ro.get(key)) is int and ro[key] > 0, D.REFUSED_POLICY, 'unsealed ' + key)
    is_canon = isinstance(manifest, CanonManifestStore)
    if is_canon:
        policy = ro.get('canon_corpus')
        require(policy is not None and policy['manifest_cid'] == manifest.cid, D.REFUSED_DIGEST)
        require(_settlement_part_limit(ro) >= 1, D.REFUSED_POLICY, 'settlement part limit too small')
    else:
        require(k == 1 and target_shards == [0], D.REFUSED_POLICY, 'multi-shard grants require canon_corpus')
        require(ro.get('corpus_manifest_cid') == manifest.cid, D.REFUSED_DIGEST)
        # A5-08's minimum one part can exceed the duration target, but never a
        # token/lead cap. B3.9.4 splits tiles; seconds are not a token bound.
        part_limit = min(ro['max_part_tokens'], ro['max_range_tokens'],
                         ro['lead_young_inc_tokens'],
                         ro['lead_young_tokens'], ro['lead_fleet_tokens'])
        require(_settlement_part_limit(ro) >= 1 and all(t['part_count'] <= ro['max_parts_per_range']
                    and t['token_count'] <= ro['max_range_tokens']
                    and max(t['part_tokens']) <= part_limit for t in manifest.body['tiles']),
                D.REFUSED_POLICY, 'sealed tile has no young token/settlement part fit')
    rows: list[tuple[str, bytes]] = []
    for s in target_shards:
        s_quota = shard_lead_quota(ro['lead_fleet_tokens'], s, k)
        s_yquota = shard_lead_quota(ro['lead_young_tokens'], s, k)
        c = dict(v=1, term=1, served=0, completed=0, abandoned=0, outstanding=0,
                 allocation_cursor=0, clock_seq=0, young_outstanding=0,
                 quota=s_quota, young_quota=s_yquota,
                 active_range_counts=0, index_cid=ids.cid(cbor.encode([])))
        quota = dict(v=1, term=1, shard=s, generation=1, tokens=c['quota'], young_tokens=c['young_quota'],
                     shrink_ack=False, install_ack=True, cursor_interval=dict(start=0, end=(1 << 64) - 1),
                     transfer_id='genesis')
        rows.append((grant_shard_counters_key(s), COUNTERS.encode(c)))
        rows.append((f'quota/{s}', QUOTA.encode(quota)))
        if s == 0:
            rows.append(('corpus', CORPUS.encode(dict(v=1, manifest_cid=manifest.cid))))
        if is_canon:
            sched = init_canon_sched(manifest.manifest, str(ro['run_genesis_id']), shard_id=s, shard_count=k)
            sched_main, sched_chunks, _ = encode_canon_sched_rows(
                sched, prev_chunks=0, chunk_prefix=grant_shard_canon_sched_chunk_prefix(s)
            )
            rows.append((grant_shard_canon_sched_key(s), sched_main))
            for ck, cv in sorted(sched_chunks.items()):
                rows.append((ck, cv))
            if s == 0:
                rows.append((CANON_ACTIVE_MANIFEST_KEY, compress_manifest_env(manifest.raw)))
        elif s == 0:
            rows.append(('cursor-part', cbor.encode(dict(v=1, tile=0, part=0))))
    if 0 in target_shards and 'native_numerical_work' in ro:
        from mesh.data.native_verification import genesis_rows as native_verification_rows
        rows.extend(native_verification_rows(ro))
    return rows


def ensure_grant_shard_partition(store, ro, manifest, binding, *, shard_id: int, shard_count: int) -> None:
    """Idempotently ensure secondary shard ``shard_id`` genesis rows exist inside ``grants/0``."""
    s = int(shard_id)
    k = int(shard_count)
    require(1 <= s < k <= 16, D.REFUSED_STATE, f'invalid secondary grant shard {s}/{k}')
    p0 = S.Partition(binding['run_id'], 'grants', '0')
    ck = grant_shard_counters_key(s)
    existing, _ = store.get(p0.key(ck))
    if existing is not None:
        return
    shard_rows = genesis_rows(ro, manifest, shard_id=s, shard_count=k)
    tx = T.Txn(p0)
    for k_suf, val in shard_rows:
        tx.absent(k_suf)
        tx.put(k_suf, val)
    res = store.txn(tx.compares, tx.success)
    if not res.succeeded:
        check, _ = store.get(p0.key(ck))
        if check is None:
            raise DynError(D.RETRY_UNAVAILABLE, f'failed to bootstrap grant shard {s} in grants/0')


@dataclass
class GrantResult:
    outcome: T.Outcome
    body: dict = field(default_factory=dict)
    range: dict | None = None

    @property
    def status(self):
        return self.outcome.status

    @property
    def ok(self):
        return self.outcome.ok

    @property
    def detail(self):
        return self.outcome.detail

    @property
    def refusal_reason(self):
        return self.outcome.refusal_reason


class _BatchResolvedNoWrite(Exception):
    """Internal signal: every item in a multi-item batch resolved without an etcd write txn."""


class DataAuthority:
    shard_id: int = 0
    _shard_count: int = 1
    _service_name: str = 'data'
    _retention_service_name: str = 'retention'
    _counters_key: str = 'counters'
    _canon_sched_key: str = CANON_SCHED_KEY
    _canon_sched_chunk_prefix: str = CANON_SCHED_CHUNK_PREFIX
    _quota_key: str = 'quota/0'
    _retention_replay_scope: str = 'grants.retention'
    _retention_replay_key: str = 'replay/index/grants.retention'
    _aggregate_replay_scope: str = 'grants.aggregate'
    _aggregate_replay_key: str = 'replay/index/grants.aggregate'

    def __init__(self, store, partition, binding, leader, run_object, manifest,
                 *, throughput, clock=None, retention_guard=None, supported_run_versions=(1,), cpu_execution=None,
                 native_execution=None, learner_verifier=None):
        from mesh.control import canon_corpus_policy as CCP
        shard_count = CCP.grant_shard_count(run_object)
        require(partition.domain == 'grants' and partition.partition == '0', D.REFUSED_STATE)
        self.shard_id = 0 if shard_count == 1 else grant_shard_id_from_guard(leader)
        require(0 <= self.shard_id < shard_count, D.REFUSED_STATE)
        self._shard_count = shard_count
        self._service_name = grant_shard_service_name(self.shard_id)
        self._retention_service_name = grant_shard_retention_service_name(self.shard_id)
        self._counters_key = grant_shard_counters_key(self.shard_id)
        self._other_counters_keys = tuple(
            grant_shard_counters_key(s) for s in range(self._shard_count) if s != self.shard_id
        )
        self._canon_sched_key = grant_shard_canon_sched_key(self.shard_id)
        self._canon_sched_chunk_prefix = grant_shard_canon_sched_chunk_prefix(self.shard_id)
        self._quota_key = f'quota/{self.shard_id}'
        self._retention_replay_scope = 'grants.retention' if self.shard_id == 0 else f'grants-s{self.shard_id}.retention'
        self._retention_replay_key = f'replay/index/{self._retention_replay_scope}'
        self._aggregate_replay_scope = 'grants.aggregate' if self.shard_id == 0 else f'grants-s{self.shard_id}.aggregate'
        self._aggregate_replay_key = f'replay/index/{self._aggregate_replay_scope}'
        self._max_reclaim_queue = 8192 if (isinstance(run_object, dict) and run_object.get('open_admission')) else None
        T.require_service(leader, partition, self._service_name)
        self.store = _GP.ProfilingStoreProxy(store) if _GP.ENABLED else store
        self.p, self.binding, self.leader = partition, binding, leader
        self.supported_run_versions = S.supported_versions(supported_run_versions)
        self.ro = S.RUN_OBJECTS.validate(run_object)
        require(self.ro['v'] in self.supported_run_versions, D.UNSUPPORTED_VERSION,
                'G requires explicit authenticated version opt-in')
        self.manifest, self.throughput = manifest, throughput
        self.cpu_execution = cpu_execution
        self.native_execution = native_execution
        self.learner_verifier = learner_verifier
        require(cpu_execution is None or native_execution is None, D.REFUSED_POLICY)
        if native_execution is not None:
            from mesh.control.services.native_execution import NativeGrantExecution
            require(type(native_execution) is NativeGrantExecution and
                native_execution.raw == S.RUN_OBJECTS.encode(self.ro) and
                native_execution.store is store, D.REFUSED_BINDING)
        self.clock = clock or (lambda: int(time.time() * 1000))
        self.retention_guard = retention_guard
        self.last_op_count = 0
        self.last_request_bytes = 0
        self.transactions = 0
        self._index_cache = OrderedDict()
        self._cache_lock = threading.RLock()
        self._audit_error = None
        self._maintenance_lock = threading.Lock()
        self._maintenance_marker = None
        self._maintenance_audited_at = None
        self._maintenance_pending = deque()
        self._maintenance_after = ''
        self._two_tier_retire_queue = deque()
        self._two_tier_retire_seen: set[tuple[str, int, int]] = set()
        self._two_tier_retire_lock = threading.Lock()
        self._two_tier_batch_retired: int = 0
        self._range_issued_at_ms: dict[str, tuple[str, int, int]] = {}
        self._canon_mode = isinstance(manifest, CanonManifestStore)
        require(S.binding_of(manifest.body) == S.binding_of(binding), D.WRONG_RUN)
        if self._canon_mode:
            policy = run_object.get('canon_corpus')
            require(policy is not None, D.MISSING_FIELD, 'canon manifest requires RunObject.canon_corpus')
            # P1-4 restart safety: if etcd already holds a persisted active canon manifest
            # (e.g. after revision admission + authority restart or leader failover), restore it
            # and refuse any mismatched/downgraded manifest.
            try:
                active_row, _ = self.store.get(self.p.key(CANON_ACTIVE_MANIFEST_KEY))
                sched_row, _ = self.store.get(self.p.key(self._canon_sched_key))
            except (StoreUnavailable, StoreError):
                active_row, sched_row = None, None
            if active_row is not None:
                persisted_env = decompress_manifest_env(active_row.value)
                persisted_store = CanonManifestStore(
                    persisted_env,
                    manifest.control_pubkey,
                    self.ro,
                    require_initial_pin=False,
                    canon_root=manifest._size_lookup.canon_root,
                    cidx_cache_dir=manifest._size_lookup.cidx_cache_dir,
                )
                if sched_row is not None:
                    sched_doc, _ = self._decode_canon_sched_at(sched_row, revision=None, tx=None)
                    require(
                        int(sched_doc['revision']) == persisted_store.revision
                        and str(sched_doc['manifest_digest']) == persisted_store.manifest_digest,
                        D.REFUSED_DIGEST,
                        'persisted canon-sched disagrees with persisted canon-manifest-active',
                    )
                if manifest.revision > persisted_store.revision:
                    raise DynError(D.REFUSED_STATE, 'manifest revision ahead of etcd active revision')
                if manifest.revision == persisted_store.revision:
                    require(manifest.manifest_digest == persisted_store.manifest_digest, D.REFUSED_DIGEST,
                            'constructor canon manifest digest disagrees with etcd active manifest')
                # Always adopt the persisted signed active revision from etcd (survives restart/failover)
                self.manifest = persisted_store
            else:
                require(policy['manifest_cid'] == manifest.cid, D.REFUSED_DIGEST)
        else:
            require(run_object.get('corpus_manifest_cid') == manifest.cid, D.REFUSED_DIGEST)
        for key in ('max_parts_per_range', 'archive_reserve_keys', 'replay_window_keys'):
            require(run_object[key] == run_object['limits'][key], D.REFUSED_POLICY)
        T.seal_limits(partition.run_id, max_txn_ops=self.ro['limits']['max_txn_ops'],
                      replay_window_keys=self.ro['replay_window_keys'])
        # In-memory index of active learner ranges keyed by (pid, inc) to avoid
        # O(ranges) prefix scans on every reclaim tick (N11).
        self._learner_ranges_by_subject: dict[tuple[str, int], set[str]] = {}
        self._learner_ranges_seeded: bool = False
        self._relay_lease_first_seen_ms: dict[tuple[bytes, int], int] = {}
        self._verified_proof_cache: OrderedDict[bytes, tuple[object, bytes, bytes, int]] = OrderedDict()
        # Bounded prefetch hint cache (rid -> (part_count, remaining_tokens)) for complete_batch key planning.
        # Purely an optimization hint; never trusted for authorization or accounting.
        self._range_hint_cache: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._verified_vouch_cache: dict[bytes, dict | None] = {}
        self._departed_cache: dict[tuple[str, int], dict] = {}
        self._departed_rev: int = 0
        self._reclaim_cursor: tuple[str, int] | None = None
        self._writer_lock = threading.RLock()
        self._archive_empty: bool = False
        self._archive_bucket_next: dict[str, int] = {}
        self._maintenance_saved_hint: dict[tuple[str, int, int], dict] = {}
        self._maintenance_empty_cooldown_until: float = 0.0
        self._retention_ops_since_hk: int = 0
        self._retention_hk_initialized: bool = False
        from mesh.control import learner_tier as _LT_init
        self._dynamic_fleet: bool = bool(
            isinstance(run_object, dict) and (run_object.get('open_admission') or _LT_init.is_enabled(run_object))
        )
        # update_guards hook (sealed; absent = as before): the durable completed-grant record is
        # written on every completing path, also when the fleet is not flagged dynamic, and is kept
        # for `grant_record_retention_tokens` of the fleet token clock (0 = never pruned).
        from mesh.control import update_guards as _UG_init
        _ug_pol = _UG_init.UpdateGuardsPolicy.from_run_object(run_object) if isinstance(run_object, dict) else None
        self._grant_scope_sealed: bool = bool(_ug_pol is not None and (_ug_pol.enforce_grant_scope or _ug_pol.require_grant_ids))
        self._completed_grant_records: bool = bool(self._dynamic_fleet or self._grant_scope_sealed)
        self._grant_record_retention_tokens: int = int(getattr(_ug_pol, 'grant_record_retention_tokens', 0) or 0) if _ug_pol is not None else 0
        self._last_completed_grant_prune_at: float = 0.0
        # Sealed duplicate assignment (update guards layer 4): the probability that a grant's block
        # window is also given to a second learner. 0 (absent) = allocation exactly as before.
        _dup_on = bool(_ug_pol is not None and self._grant_scope_sealed
                       and _ug_pol.math_validation_mode in ('redundant_assignment', 'redundant_and_commit'))
        self._dup_rate_ppm: int = int(round(float(_ug_pol.redundant_assign_rate) * 1_000_000)) if _dup_on else 0
        self._dup_hold_ms: int = int(getattr(_ug_pol, 'redundant_pair_hold_ms', 30_000) or 30_000) if _dup_on else 0
        self._dup_secret_cache: bytes | None = None
        if self._dynamic_fleet:
            try:
                _arch_pfx = self.p.key('replay/archive/')
                _arch_rows = None
                if hasattr(self.store, 'range'):
                    try:
                        from mesh.control.client import prefix_end as _pfx_end
                        _arch_rows, _, _, _ = self.store.range(
                            _arch_pfx, _pfx_end(_arch_pfx.encode()), limit=1, keys_only=True
                        )
                    except (TypeError, ValueError):
                        _arch_rows = None
                if _arch_rows is None:
                    _arch_rows, _ = self.store.range_prefix(_arch_pfx)
                self._archive_empty = len(_arch_rows) == 0
            except Exception:
                self._archive_empty = False

    def _remember_range_hint(self, rid: str, part_count: int, remaining_tokens: int) -> None:
        rid_s = str(rid)
        if int(remaining_tokens) <= 0:
            self._range_hint_cache.pop(rid_s, None)
            return
        self._range_hint_cache[rid_s] = (int(part_count), int(remaining_tokens))
        self._range_hint_cache.move_to_end(rid_s)
        while len(self._range_hint_cache) > 8192:
            self._range_hint_cache.popitem(last=False)

    def _forget_range_hint(self, rid: str) -> None:
        self._range_hint_cache.pop(str(rid), None)

    @staticmethod
    def scope(pid, inc):
        return T.q_key('grants', pid, inc)

    @staticmethod
    def part_q(rid, part):
        return T.q_key('complete', rid, part)

    def replay_index(self, pid, inc):
        row, _ = self.store.get(self.p.key(S.rest('replay', 'index', self.scope(pid, inc))))
        return None if row is None else S.REPLAY_INDEX.decode(row.value)

    def _owns_participant(self, pid: str) -> bool:
        if self._shard_count <= 1:
            return True
        from mesh.control import canon_corpus_policy as _CCP
        return _CCP.shard_for_participant(str(pid), self._shard_count) == self.shard_id

    def _shard_lead_fleet_cap(self) -> int:
        return shard_lead_quota(self.ro['lead_fleet_tokens'], self.shard_id, self._shard_count)

    def _shard_lead_young_cap(self) -> int:
        return shard_lead_quota(self.ro['lead_young_tokens'], self.shard_id, self._shard_count)

    def grant_max_age_ms(self) -> int:
        """Maximum age (ms) an outstanding range may be held by a live learner before age-based reclaim."""
        from mesh.control import canon_corpus_policy as _CCP
        cfg_age = _CCP.grant_runtime_config(self.ro).get('max_age_ms')
        if cfg_age is not None:
            return max(10_000, int(cfg_age))
        target_s = int((self.ro.get('limits') or {}).get('grant_target_s', 60) or 60)
        t_rec = int((self.ro.get('timing') or {}).get('T_reconnect', 30_000) or 30_000)
        return max(300_000, target_s * 6_000, t_rec * 4)

    def _note_range_issued(self, pid: str, inc: int, rid: str) -> None:
        d = getattr(self, '_range_issued_at_ms', None)
        if d is None:
            d = {}
            self._range_issued_at_ms = d
        d.setdefault(str(rid), (str(pid), int(inc), int(self.clock())))

    def _forget_range_issued(self, rid: str) -> None:
        d = getattr(self, '_range_issued_at_ms', None)
        if d is not None:
            d.pop(str(rid), None)

    def _other_shard_clock_totals(self, r) -> tuple[int, int]:
        """Committed (served, clock_seq) of all OTHER shards at the read revision of ``r``.

        Read-only: no compare is placed on another shard's row, so shards never contend. Added to
        this shard's in-transaction counters it gives the fleet token clock stamped into a grant.
        """
        if not self._other_counters_keys:
            return 0, 0
        from .clock import fleet_token_clock
        rows = []
        for other_key in self._other_counters_keys:
            row = r.get(other_key)
            require(row is not None, D.REFUSED_PREDECESSOR, f'missing shard counters {other_key}')
            rows.append(row.value)
        others = fleet_token_clock(rows, revision=r.revision)
        return others['served'], others['clock_seq']

    def counters(self):
        row, _ = self.store.get(self.p.key(self._counters_key))
        require(row is not None, D.REFUSED_PREDECESSOR, 'missing counters; never reset')
        return COUNTERS.decode(row.value)

    def _base(self, r, *, guard=None, service=None):
        line = r.get('lineage')
        require(line is not None and line.value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        g = guard or self.leader
        if service is None:
            svc = self._service_name
        elif service == 'retention':
            svc = self._retention_service_name
        else:
            svc = service
        live = r.get(g.suffix)
        require(live is not None and live.value == g.value and live.mod_revision == g.leader_revision
                and live.lease == g.lease_id, D.RETRY_NOT_LEADER)
        return (T.Txn(self.p).lineage(self.binding).leader(g, service=svc)
                .policy(r.get('policy'), supported_versions=self.supported_run_versions))

    @staticmethod
    def _auth_cache_enabled(ro: dict | None) -> bool:
        from mesh.control import canon_corpus_policy as _CCP
        return bool(_CCP.grant_runtime_config(ro)['auth_cache'])

    def _verify_two_tier_proof_cached(self, pid, inc, learner_proof, *, local_fence_check=None):
        """Watch-invalidated verification of a two-tier learner_proof.

        Caches the cryptographic Ed25519 + Merkle + admission-record verification keyed by
        ``sha256(learner_proof)``, while checking live watch-maintained revocation, fence,
        relay-vouch liveness, session-pointer match, and expiry in O(1) memory on every call.
        Falls back to full ``learner_verifier.verify()`` whenever the watch cache is stopped
        or any watch stream is unhealthy (fail-closed).
        """
        from mesh.control import learner_tier as _LT
        require(_LT.is_enabled(self.ro), D.REFUSED_POLICY, 'learner_tier not enabled for two-tier grant auth')
        require(self.learner_verifier is not None, D.REFUSED_AUTH, 'two-tier learner verifier unavailable')
        now = int(self.clock())
        verifier = self.learner_verifier
        cache = getattr(verifier, '_cache', None)
        cache_ready = (
            self._auth_cache_enabled(self.ro)
            and bool(getattr(verifier, '_cache_started', False))
            and cache is not None
            and bool(cache._all_watches_healthy())
        )
        if cache_ready:
            # Healthy flags are not freshness: a watch can stall silently. Bound the cache's age
            # here, on the grant path, before any cached state is trusted (no store read while
            # every stream is within the staleness bound). If it cannot be made fresh, verify in
            # full, which fails closed.
            try:
                cache.ensure_fresh()
            except Exception:
                cache_ready = False

        def _relay_still_active(relay_peer_id):
            try:
                return bytes(relay_peer_id) in verifier.active_relays()
            except Exception:
                return False

        proof_key = hashlib.sha256(learner_proof).digest() if cache_ready else None
        if cache_ready:
            if cache.is_revoked(pid, int(inc)):
                raise DynError(D.REVOKED, 'learner revoked')
            if cache.is_fenced(pid, int(inc)):
                raise DynError(D.REFUSED_AUTH, 'learner incarnation is fenced')
            if local_fence_check is not None and local_fence_check(pid, int(inc)):
                raise DynError(D.REFUSED_AUTH, 'learner fenced in local partition')
            proof_cache = getattr(self, '_verified_proof_cache', None)
            if proof_cache is None:
                proof_cache = OrderedDict()
                self._verified_proof_cache = proof_cache
            with self._cache_lock:
                hit = proof_cache.get(proof_key)
                if hit is not None:
                    proof_cache.move_to_end(proof_key)
            if hit is not None:
                verified, leaf_nonce, leaf_token, vouch_exp_ms = hit[:4]
                hit_lease_id = str(hit[4]) if len(hit) > 4 else ''
                if verified.participant_id == pid and int(verified.incarnation) == int(inc):
                    if now >= int(verified.session_expires_ms) or (vouch_exp_ms > 0 and now >= vouch_exp_ms):
                        with self._cache_lock:
                            proof_cache.pop(proof_key, None)
                        raise DynError(D.REFUSED_AUTH, 'learner session or vouch expired')
                    vouch_entry = cache.get_vouch(verified.relay_peer_id)
                    # A hit is only as good as the vouch it was verified under: the vouching
                    # relay must still be one of the run's relays and its committed vouch must
                    # still sit under the SAME relay lease. Anything else is verified in full.
                    if (
                        vouch_entry is not None and int(vouch_entry[1]) > 0
                        and hit_lease_id and str(vouch_entry[1]) == hit_lease_id
                        and _relay_still_active(verified.relay_peer_id)
                    ):
                        ptr = cache.get_session_pointer(pid)
                        if ptr is None:
                            with self._cache_lock:
                                proof_cache.pop(proof_key, None)
                            raise DynError(D.REFUSED_AUTH, 'learner active session pointer absent')
                        if not (
                            int(ptr['incarnation']) == int(inc)
                            and bytes(ptr['relay_peer_id']) == bytes(verified.relay_peer_id)
                            and int(ptr['session_epoch']) == int(verified.session_epoch)
                            and bytes(ptr['session_nonce']) == leaf_nonce
                            and bytes(ptr['session_token']) == leaf_token
                        ):
                            with self._cache_lock:
                                proof_cache.pop(proof_key, None)
                            raise DynError(D.REFUSED_TERM, 'learner session superseded by a newer session')
                        return verified
                    # Vouch absent/expired in watch cache -> fall through to full fail-closed verify
                    with self._cache_lock:
                        proof_cache.pop(proof_key, None)

        # Watch-invalidated shared-vouch fast path + per-vouch single-flight:
        # When a relay rotates its vouch, up to 256 learners share identical vouch_bytes.
        # Only ONE thread executes full Ed25519 + committed-vouch verification for a given
        # vouch_bytes; peers verify their Merkle inclusion + cached admission + live watch
        # state (revocation, fence, relay lease, session pointer) in ~0.05 ms with 0 etcd RPCs.
        parsed_proof = None
        vouch_key = None
        if cache_ready and hasattr(cache, 'verify_admission_cached'):
            try:
                parsed_proof = _LT.decode_session_proof(learner_proof)
            except (DynError, Exception):
                parsed_proof = None
        if parsed_proof is not None:
            leaf = parsed_proof['leaf']
            require(
                leaf['participant_id'] == pid and int(leaf['incarnation']) == int(inc),
                D.REFUSED_BINDING,
                'proof subject does not match caller',
            )
            require(now < int(leaf['session_expires_ms']), D.REFUSED_AUTH, 'learner session expired')
            vouch_bytes = parsed_proof['vouch_bytes']
            vouch_key = hashlib.sha256(vouch_bytes).digest()

            auth_vouch_cache = getattr(self, '_auth_vouch_cache', None)
            if auth_vouch_cache is None:
                with self._cache_lock:
                    auth_vouch_cache = getattr(self, '_auth_vouch_cache', None)
                    if auth_vouch_cache is None:
                        auth_vouch_cache = OrderedDict()
                        self._auth_vouch_cache = auth_vouch_cache

            def _try_vouch_fastpath():
                with self._cache_lock:
                    vent = auth_vouch_cache.get(vouch_key)
                    if vent is not None:
                        auth_vouch_cache.move_to_end(vouch_key)
                if vent is None:
                    return None
                v_relay_peer, v_seq, v_root, v_exp_ms, v_lease_id = vent
                if now >= v_exp_ms:
                    with self._cache_lock:
                        auth_vouch_cache.pop(vouch_key, None)
                    raise DynError(D.REFUSED_AUTH, 'relay vouch expired')
                require(
                    bytes(leaf['relay_peer_id']) == v_relay_peer,
                    D.REFUSED_BINDING,
                    'session leaf relay_peer_id differs from vouching relay',
                )
                # Confirm the vouching relay's lease is STILL live in the watch cache!
                live_vouch = cache.get_vouch(v_relay_peer)
                if (
                    live_vouch is None or int(live_vouch[1]) <= 0 or str(live_vouch[1]) != v_lease_id
                    or not _relay_still_active(v_relay_peer)
                ):
                    with self._cache_lock:
                        auth_vouch_cache.pop(vouch_key, None)
                    return None
                require(
                    _LT.verify_merkle_proof(leaf, parsed_proof['merkle_path'], v_root),
                    D.REFUSED_AUTH,
                    'invalid learner Merkle inclusion proof',
                )
                if 'admission_record_bytes' not in parsed_proof:
                    return None
                admit_raw = parsed_proof['admission_record_bytes']
                admit = cache.verify_admission_cached(
                    admit_raw, participant_id=pid, incarnation=int(inc), now_ms=now
                )
                require(
                    hashlib.sha256(admit_raw).digest() == leaf['admission_record_digest']
                    and bytes(admit['node_pubkey']) == bytes(leaf['node_pubkey']),
                    D.REFUSED_BINDING,
                    'admission record digest or key mismatch',
                )
                if cache.is_revoked(pid, int(inc)):
                    raise DynError(D.REVOKED, 'learner revoked')
                if cache.is_fenced(pid, int(inc)):
                    raise DynError(D.REFUSED_AUTH, 'learner incarnation is fenced')
                if local_fence_check is not None and local_fence_check(pid, int(inc)):
                    raise DynError(D.REFUSED_AUTH, 'learner fenced in local partition')
                ptr = cache.get_session_pointer(pid)
                if ptr is None or int(ptr['session_epoch']) < int(leaf['session_epoch']):
                    # Brand-new session pointer not yet delivered by watch -> fall back to full verify.
                    return None
                require(
                    int(ptr['incarnation']) == int(inc)
                    and bytes(ptr['relay_peer_id']) == v_relay_peer
                    and int(ptr['session_epoch']) == int(leaf['session_epoch'])
                    and bytes(ptr['session_nonce']) == bytes(leaf['session_nonce'])
                    and bytes(ptr['session_token']) == bytes(leaf['session_token']),
                    D.REFUSED_TERM,
                    'learner session superseded by a newer session',
                )
                verified_fast = _LT.VerifiedLearnerSession(
                    participant_id=pid,
                    incarnation=int(inc),
                    node_pubkey=bytes(leaf['node_pubkey']),
                    relay_peer_id=v_relay_peer,
                    vouch_seq=int(v_seq),
                    session_expires_ms=int(leaf['session_expires_ms']),
                    capacity_class=str(admit['capacity_class']),
                    admitted_at_ms=int(admit['admitted_at_ms']),
                    session_epoch=int(leaf['session_epoch']),
                    session_token=bytes(leaf['session_token']),
                )
                with self._cache_lock:
                    proof_cache[proof_key] = (
                        verified_fast,
                        bytes(leaf['session_nonce']),
                        bytes(leaf['session_token']),
                        v_exp_ms,
                        str(v_lease_id),
                    )
                    proof_cache.move_to_end(proof_key)
                    while len(proof_cache) > 8192:
                        proof_cache.popitem(last=False)
                return verified_fast

            fast_res = _try_vouch_fastpath()
            if fast_res is not None:
                return fast_res

            # Per-vouch single-flight lock: collapse concurrent misses sharing the same new relay vouch.
            with self._cache_lock:
                sf_locks = getattr(self, '_vouch_sf_locks', None)
                if sf_locks is None:
                    sf_locks = OrderedDict()
                    self._vouch_sf_locks = sf_locks
                v_lock = sf_locks.get(vouch_key)
                if v_lock is None:
                    v_lock = threading.Lock()
                    sf_locks[vouch_key] = v_lock
                    while len(sf_locks) > 512:
                        sf_locks.popitem(last=False)
                else:
                    sf_locks.move_to_end(vouch_key)
            # Fast short-lived negative cache (0.5s) for dead/expired relay vouches so a relay
            # SIGKILL does not cause 200 concurrent learners to stampede verifier.verify().
            neg_vouch_cache = getattr(self, '_neg_vouch_cache', None)
            if neg_vouch_cache is None:
                with self._cache_lock:
                    neg_vouch_cache = getattr(self, '_neg_vouch_cache', None)
                    if neg_vouch_cache is None:
                        neg_vouch_cache = OrderedDict()
                        self._neg_vouch_cache = neg_vouch_cache
            now_mono_neg = monotonic()
            with self._cache_lock:
                neg_ent = neg_vouch_cache.get(vouch_key)
                if neg_ent is not None and now_mono_neg >= neg_ent[0]:
                    neg_vouch_cache.pop(vouch_key, None)
                    neg_ent = None
            if neg_ent is not None:
                raise DynError(neg_ent[1], neg_ent[2])

            with v_lock:
                fast_res = _try_vouch_fastpath()
                if fast_res is not None:
                    return fast_res
                now_mono_neg = monotonic()
                with self._cache_lock:
                    neg_ent = neg_vouch_cache.get(vouch_key)
                    if neg_ent is not None and now_mono_neg >= neg_ent[0]:
                        neg_vouch_cache.pop(vouch_key, None)
                        neg_ent = None
                if neg_ent is not None:
                    raise DynError(neg_ent[1], neg_ent[2])
                try:
                    verified = verifier.verify(
                        learner_proof,
                        participant_id=pid,
                        incarnation=inc,
                        now_ms=now,
                        local_fence_check=local_fence_check,
                    )
                except DynError as exc:
                    if exc.status in (D.REFUSED_AUTH, D.REFUSED_SIGNATURE) and (
                        'vouch' in str(exc).lower() or 'relay' in str(exc).lower()
                    ):
                        with self._cache_lock:
                            neg_vouch_cache[vouch_key] = (monotonic() + 0.5, exc.status, str(exc))
                            neg_vouch_cache.move_to_end(vouch_key)
                            while len(neg_vouch_cache) > 256:
                                neg_vouch_cache.popitem(last=False)
                    raise
                # Record the verified vouch envelope in _auth_vouch_cache for sibling learners.
                try:
                    venv = cbor.decode(vouch_bytes)
                    vpayload = cbor.decode(venv['payload']) if isinstance(venv, dict) and isinstance(venv.get('payload'), bytes) else None
                    if isinstance(vpayload, dict) and isinstance(vpayload.get('session_set_root'), bytes):
                        v_exp_ms = int(vpayload['expires_unix_ms'])
                        with self._cache_lock:
                            auth_vouch_cache[vouch_key] = (
                                bytes(vpayload['relay_peer_id']),
                                int(vpayload['vouch_seq']),
                                bytes(vpayload['session_set_root']),
                                v_exp_ms,
                                str(vpayload['relay_lease_id']),
                            )
                            auth_vouch_cache.move_to_end(vouch_key)
                            while len(auth_vouch_cache) > 256:
                                auth_vouch_cache.popitem(last=False)
                    else:
                        v_exp_ms = 0
                    with self._cache_lock:
                        proof_cache[proof_key] = (
                            verified,
                            bytes(leaf['session_nonce']),
                            bytes(leaf['session_token']),
                            v_exp_ms,
                            str(vpayload.get('relay_lease_id', '')) if isinstance(vpayload, dict) else '',
                        )
                        proof_cache.move_to_end(proof_key)
                        while len(proof_cache) > 8192:
                            proof_cache.popitem(last=False)
                except Exception:
                    pass
                return verified

        verified = verifier.verify(
            learner_proof,
            participant_id=pid,
            incarnation=inc,
            now_ms=now,
            local_fence_check=local_fence_check,
        )
        if cache_ready and proof_key is not None:
            try:
                decoded = cbor.decode(learner_proof)
                leaf = decoded['leaf']
                leaf_nonce = bytes(leaf['session_nonce'])
                leaf_token = bytes(leaf['session_token'])
                vouch_exp_ms = 0
                vouch_lease_id = ''
                try:
                    venv = cbor.decode(decoded['vouch_bytes'])
                    if isinstance(venv, dict) and isinstance(venv.get('payload'), bytes):
                        vbody = cbor.decode(venv['payload'])
                    elif isinstance(venv, dict) and isinstance(venv.get('body'), bytes):
                        vbody = cbor.decode(venv['body'])
                    else:
                        vbody = None
                    if isinstance(vbody, dict) and isinstance(vbody.get('expires_unix_ms'), int):
                        vouch_exp_ms = int(vbody['expires_unix_ms'])
                    if isinstance(vbody, dict):
                        vouch_lease_id = str(vbody.get('relay_lease_id', ''))
                except Exception:
                    vouch_exp_ms = 0
                proof_cache = getattr(self, '_verified_proof_cache', None)
                if proof_cache is None:
                    proof_cache = OrderedDict()
                    self._verified_proof_cache = proof_cache
                with self._cache_lock:
                    proof_cache[proof_key] = (verified, leaf_nonce, leaf_token, vouch_exp_ms, vouch_lease_id)
                    proof_cache.move_to_end(proof_key)
                    while len(proof_cache) > 8192:
                        proof_cache.popitem(last=False)
            except Exception:
                pass
        return verified

    def pre_verify_learner_proof(self, pid, inc, learner_proof):
        """Pre-verify a two-tier learner_proof on the caller/RPC thread before group commit."""
        _tv0 = monotonic() if _GP.ENABLED else 0.0
        try:
            return self._verify_two_tier_proof_cached(pid, inc, learner_proof)
        finally:
            if _GP.ENABLED:
                _GP.PROFILER.observe('auth.pre_verify_ms', (monotonic() - _tv0) * 1000.0)

    @staticmethod
    def _check_learner_reclaimed(r, pid, inc, session_epoch):
        """Enforce learner-reclaimed rule consistently across single & batched Issue/Complete.

        Permanent reclaims (revoked/fenced/incarnation_superseded or epoch<=0) are always refused.
        Session-lapse reclaims allow the same incarnation to resume iff verified session_epoch > reclaimed_epoch.
        Returns the existing ``learner-reclaimed`` row (to be pinned via ``tx.row``) or None (pin via ``tx.absent``).
        """
        rk = S.rest('learner-reclaimed', pid, inc)
        rec_row = r.get(rk)
        if rec_row is None:
            return None
        rec_doc = cbor.decode(rec_row.value)
        rec_reason = str(rec_doc.get('reason', ''))
        reclaimed_epoch = int(rec_doc.get('reclaimed_session_epoch', 0))
        if (
            reclaimed_epoch <= 0
            or rec_reason.startswith(('revoked', 'fenced', 'incarnation_superseded'))
        ):
            require(False, D.REFUSED_AUTH, 'learner incarnation reclaimed after departure')
        require(
            int(session_epoch) > reclaimed_epoch,
            D.REFUSED_AUTH,
            'learner session epoch already reclaimed after departure',
        )
        return rec_row

    @staticmethod
    def _request_predates_reclaim(rec_row, request_seq) -> bool:
        """True when ``request_seq`` was issued before this learner's session was reclaimed.

        Every range the learner held then was reclaimed (or had already completed), so a saved
        reply for such a request names a grant that no longer exists. Replaying it would hand a
        resumed learner blocks it can train but never complete, while the same blocks are granted
        to someone else.
        """
        if rec_row is None:
            return False
        try:
            floor = cbor.decode(rec_row.value).get('reclaimed_request_seq')
        except Exception:
            return False
        return type(floor) is int and int(request_seq) <= floor

    _REQUEST_RECLAIMED_DETAIL = 'request predates the reclaim of its session; its grant no longer exists'

    def _auth_learner(self, tx, r, pid, inc, learner_proof):
        from mesh.control import learner_tier as _LT
        require(_LT.is_enabled(self.ro), D.REFUSED_POLICY, 'learner_tier not enabled for two-tier grant auth')
        require(self.learner_verifier is not None, D.REFUSED_AUTH, 'two-tier learner verifier unavailable')
        fk = S.rest('fence', pid, inc)
        rk = S.rest('learner-reclaimed', pid, inc)
        require(r.get(fk) is None, D.REFUSED_AUTH, 'learner fenced in grants/0')
        _tv0 = monotonic() if _GP.ENABLED else 0.0
        verified = self._verify_two_tier_proof_cached(
            pid,
            inc,
            learner_proof,
            local_fence_check=lambda p, i: r.get(S.rest('fence', p, i)) is not None,
        )
        if _GP.ENABLED:
            _GP.PROFILER.observe('auth.learner_verify_ms', (monotonic() - _tv0) * 1000.0)
        rec_row = self._check_learner_reclaimed(r, pid, inc, verified.session_epoch)
        if rec_row is not None:
            tx.absent(fk).row(rk, rec_row)
        else:
            tx.absent(fk).absent(rk)
        return verified

    def _auth_keys(self, pid, inc):
        return [S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc)]

    def _auth(self, tx, r, pid, inc):
        from mesh.control import learner_tier as LT
        from mesh.control import open_admission as OA
        is_founding_owner = any(
            isinstance(o, dict) and o.get('participant_id') == pid
            for o in (self.ro.get('native_initialization') or {}).get('owners', ())
        )
        if OA.light_heads_enabled(self.ro) and self.native_execution is not None and not is_founding_owner:
            fk = S.rest('fence', pid, inc)
            require(r.get(fk) is None, D.REFUSED_AUTH, 'incarnation fenced in grants')
            tx.absent(fk)
            return {'participant_id': pid, 'incarnation': inc, 'status': 'live',
                    'role': 'trainer', 'effect_scope': 'participant'}
        ak, pk, fk = self._auth_keys(pid, inc)
        auth = r.decoded(ak, M.AUTH_KEY)
        pt = r.decoded(pk, M.PARTICIPANT_TERM)
        if (
            auth is None
            and r.get(fk) is None
            and (
                pt is None
                or (pt['participant_id'] == pid and int(pt['incarnation']) <= inc)
            )
        ):
            from mesh.control.projection import is_live_unfenced_member_session
            from mesh.wire.status import RefusalReason
            if is_live_unfenced_member_session(
                self.store,
                self.p.run_id,
                pid,
                inc,
                clock=self.clock,
                require_training_entitled=self.native_execution is not None,
            ):
                raise DynError(
                    D.REFUSED_AUTH,
                    'projected auth lease absent (unfenced)',
                    refusal_reason=RefusalReason.AUTH_LEASE_ABSENT_UNFENCED,
                )
        require(auth is not None and pt is not None and r.get(fk) is None
                and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live')
                and (auth['participant_id'], auth['incarnation'], auth['participant_term']) ==
                (pid, inc, pt['participant_term']) and r.get(ak).lease == int(auth['lease_id'])
                and r.get(ak).lease > 0, D.REFUSED_AUTH)
        require(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant', D.REFUSED_ROLE)
        tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).row(pk, r.get(pk)).absent(fk)
        return pt

    def _rows(self, r, prefix, schema):
        rows, _ = self.store.range_prefix(self.p.key(prefix), revision=r.revision)
        return [(self.p.suffix_of(row.key), row, schema.decode(row.value)) for row in rows]

    def _index_array(self, revision, *, tx=None):
        rows, _ = self.store.range_prefix(self.p.key('grant-index/'), revision=revision)
        index = {}
        for row in rows:
            val = INDEX.decode(row.value)
            if self._owns_participant(val['participant_id']):
                index[row.key] = val
        if tx is not None:
            for op in tx.success:
                if isinstance(op, Put) and op.key.startswith(self.p.key('grant-index/')):
                    val = INDEX.decode(op.value)
                    if self._owns_participant(val['participant_id']):
                        index[op.key] = val
        # [DECISION] The pid row sorts as incarnation 0; real incarnations are
        # positive. This fixes the unspecified ordering of GrantIndex's two forms.
        return sorted(index.values(), key=lambda value: (value['participant_id'], value.get('incarnation', 0)))

    @staticmethod
    def _index_digest(index):
        # Reuse canonical row bytes; hashing the flat contract CID still costs
        # O(encoded bytes), without decoding/encoding or reading the fleet.
        _td0 = monotonic() if _GP.ENABLED else 0.0
        header = cbor.encode(len(index))
        raw = bytes([header[0] | 0x80]) + header[1:] + b''.join(index[k] for k in sorted(index))
        out = ids.cid(raw)
        if _GP.ENABLED:
            _GP.PROFILER.observe('grants.index_digest_ms', (monotonic() - _td0) * 1000.0)
        return out

    def _cached_index(self, r, c):
        with self._cache_lock:
            state = self._index_cache.get(c['index_cid'])
            if state is None:
                values = self._index_array(r.revision)  # once on takeover/cache miss
                state = {(x['participant_id'], x.get('incarnation', 0)): INDEX.encode(x) for x in values}
                require(self._index_digest(state) == c['index_cid'], message='ACCOUNTING_MISMATCH index CID')
                self._remember_index(c['index_cid'], state)
            return state

    def _remember_index(self, digest, state):
        with self._cache_lock:
            self._index_cache[digest] = state
            self._index_cache.move_to_end(digest)
            while len(self._index_cache) > 4:
                self._index_cache.popitem(last=False)

    def _validate_range(self, key, grant):
        parts = self.manifest.parts(grant['visit_interval'])
        require(key == S.rest('range', grant['range_id']) and grant['state'] == 'OUTSTANDING'
                and grant['part_count'] == len(parts) <= self.ro['max_parts_per_range']
                and ids.cid(cbor.encode(parts)) == grant['tile_parts_cid']
                and sum(x['tokens'] for x in parts) == grant['token_count'] <= self.ro['max_range_tokens']
                and 0 < grant['remaining_tokens'] <= grant['token_count']
                and 0 < grant['reserved_completion_slots'] <= 2*len(parts)
                and grant['reserved_completion_slots'] % 2 == 0, message='ACCOUNTING_MISMATCH range')

    def _accounting(self, tx, r):
        c = r.decoded(self._counters_key, COUNTERS)
        require(c is not None, D.REFUSED_PREDECESSOR, 'missing counters; never reset')
        require(self._audit_error is None, message=self._audit_error or '')
        require(c['served'] == c['completed'] + c['abandoned'] + c['outstanding']
                and c['outstanding'] >= c['young_outstanding'] >= 0, message='ACCOUNTING_MISMATCH')
        self._cached_index(r, c)
        tx.row(self._counters_key, r.get(self._counters_key))
        return dict(c)

    def audit(self):
        """A5-07 full same-revision audit, outside the grant transaction path."""
        r = T.read(self.store, self.p, [self._counters_key])
        c, _ = self._audit_snapshot(r)
        return c

    def _audit_snapshot(self, r):
        c = r.decoded(self._counters_key, COUNTERS)
        require(c is not None, D.REFUSED_PREDECESSOR)
        ranges = [x for x in self._rows(r, 'range/', RANGE) if self._owns_participant(x[2]['participant_id'])]
        try:
            for key, _, grant in ranges:
                self._validate_range(key, grant)
            index = self._index_array(r.revision)
            require(c['served'] == c['completed'] + c['abandoned'] + c['outstanding']
                and c['outstanding'] == sum(x['remaining_tokens'] for _, _, x in ranges)
                and c['young_outstanding'] == sum(x['remaining_tokens'] for _, _, x in ranges if x['charged_young'])
                and c['active_range_counts'] == len(ranges)
                and c['index_cid'] == ids.cid(cbor.encode(index)),
                message='ACCOUNTING_MISMATCH')
            by_pid: dict[str, list[dict]] = {}
            by_pid_inc: dict[tuple[str, int], list[dict]] = {}
            for _, _, g in ranges:
                pid_g = g['participant_id']
                by_pid.setdefault(pid_g, []).append(g)
                by_pid_inc.setdefault((pid_g, g['incarnation']), []).append(g)
            for item in index:
                if 'incarnation' in item:
                    own = by_pid_inc.get((item['participant_id'], item['incarnation']), ())
                else:
                    own = by_pid.get(item['participant_id'], ())
                require(item['active_count'] == len(own) and item['young_count'] == sum(g['charged_young'] for g in own),
                        message='ACCOUNTING_MISMATCH index')
        except DynError as exc:
            self._audit_error = str(exc)
            raise
        return c, {grant['range_id'] for _, _, grant in ranges}

    def _own_ranges(self, r, pid, inc, *, prefetched_ranges=None):
        row = r.get(S.rest('request-index', pid, inc))
        replies = [] if row is None else cbor.decode(row.value)['replies']
        if not replies:
            return []
        range_suffixes = [S.rest('range', reply['range']['range_id']) for reply in replies]
        if prefetched_ranges is None:
            full_keys = [self.p.key(k) for k in range_suffixes]
            fetched, _ = self.store.get_many(full_keys, revision=r.revision)
        else:
            fetched = prefetched_ranges
        result = []
        for key in range_suffixes:
            live = fetched.get(self.p.key(key))
            if live is not None:
                grant = RANGE.decode(live.value)
                self._validate_range(key, grant)
                require((grant['participant_id'], grant['incarnation']) == (pid, inc))
                result.append((key, live, grant))
        return result

    def _index(self, r, pid, inc=None):
        key = S.rest('grant-index', pid) if inc is None else S.rest('grant-index', pid, inc)
        old = r.decoded(key, INDEX)
        if old is None:
            old = dict(v=1, term=0, participant_id=pid, active_count=0, young_count=0)
            if inc is not None:
                old['incarnation'] = inc
        require(old['participant_id'] == pid and old.get('incarnation') == inc)
        c = r.decoded(self._counters_key, COUNTERS)
        state = self._cached_index(r, c)
        require(state.get((pid, inc or 0)) == (None if r.get(key) is None else r.get(key).value),
                message='ACCOUNTING_MISMATCH touched index')
        return key, old

    def _update_index(self, tx, r, key, old, active_delta, young_delta):
        new = dict(old, term=old['term'] + 1, active_count=old['active_count'] + active_delta,
                   young_count=old['young_count'] + young_delta)
        require(new['active_count'] >= new['young_count'] >= 0, message='ACCOUNTING_MISMATCH index')
        tx.row(key, r.get(key)).put(key, INDEX.encode(new))

    def _counter_write(self, tx, c, reads):
        c['term'] += 1
        c['clock_seq'] += 1
        require(c['served'] == c['completed'] + c['abandoned'] + c['outstanding']
                and c['outstanding'] >= c['young_outstanding'] >= 0, message='ACCOUNTING_MISMATCH post')
        state = dict(self._cached_index(reads, reads.decoded(self._counters_key, COUNTERS)))
        for op in tx.success:
            if isinstance(op, Put) and op.key.startswith(self.p.key('grant-index/')):
                value = INDEX.decode(op.value)
                state[(value['participant_id'], value.get('incarnation', 0))] = op.value
        c['index_cid'] = self._index_digest(state)
        # Transaction-local until T.commit proves this attempt succeeded. E0
        # workers' failed/speculative builds must not evict committed CID state.
        tx._grant_index_state = (c['index_cid'], state)
        tx.put(self._counters_key, COUNTERS.encode(c))

    def _commit_fast_no_archive(
        self, q, phash, read_suffixes, build, *, retry_min_ms, retry_max_ms, deadline=None, skip_archive_fn=None
    ):
        """Identical to T.commit A0-15..A0-17 receipt protocol, skipping provably impossible archive scans."""
        import random
        op_suffix = S.rest('op', q)
        suffixes = [op_suffix, *read_suffixes, 'route']
        delay = retry_min_ms / 1000.0
        last_detail = ''
        for _ in range(8):
            if deadline is not None and time.monotonic() >= deadline:
                return T.Outcome(D.REFUSED_DEADLINE)
            try:
                reads = T.read(self.store, self.p, suffixes)
            except StoreUnavailable as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            rec = reads.get(op_suffix)
            skip_arch = self._archive_empty or (skip_archive_fn is not None and skip_archive_fn(reads))
            if rec is None and not skip_arch:
                try:
                    rec = T.archived_receipt(self.store, self.p, q, reads.revision)
                except Compacted:
                    last_detail = 'archive lookup raced compaction; re-read'
                    continue
                except (StoreUnavailable, StoreError, DynError) as exc:
                    return T.Outcome(D.RETRY_UNAVAILABLE, detail=f'receipt archive unavailable: {exc}')
            if rec is not None:
                return T._receipt_outcome(rec, phash, reads.revision)
            try:
                txn = T.apply_enablement(build(reads), reads)
            except T.Refuse as r:
                return T.Outcome(r.status, reads.revision, detail=r.detail, refusal_reason=r.refusal_reason)
            except DynError as e:
                return T.Outcome(e.status, reads.revision, detail=str(e), refusal_reason=e.refusal_reason)
            if not any(c.key == self.p.key(op_suffix) for c in txn.compares):
                raise ValueError('builder must call Txn.receipt(q, ...) (A0-15)')
            txn.check_budget()
            if deadline is not None and time.monotonic() >= deadline:
                return T.Outcome(D.REFUSED_DEADLINE)
            try:
                res = self.store.txn(txn.compares, txn.success)
            except StoreUnavailable as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            except StoreError as exc:
                st = {3: D.REFUSED_LIMIT, 5: D.REFUSED_STATE}.get(exc.code, D.RETRY_UNAVAILABLE)
                return T.Outcome(st, detail=str(exc))
            except AmbiguousCommit as exc:
                return T.resolve_unknown(self.store, self.p, q, phash, attempts=5,
                                         detail=str(exc), deadline=deadline)
            if res.succeeded:
                bucket_updates = getattr(txn, '_archive_bucket_updates', None)
                if bucket_updates:
                    for b_key, nxt_num in bucket_updates.items():
                        prev_num = self._archive_bucket_next.get(b_key, 0)
                        if nxt_num > prev_num:
                            self._archive_bucket_next[b_key] = nxt_num
                stored = [o for o in txn.success if isinstance(o, Put) and o.key == self.p.key(op_suffix)][0]
                rec = S.OPERATION_RECEIPT.decode(stored.value)
                return T.Outcome(D.OK, res.revision, rec['result'], rec)
            bucket_updates = getattr(txn, '_archive_bucket_updates', None)
            if bucket_updates:
                for b_key in bucket_updates:
                    self._archive_bucket_next.pop(b_key, None)
            try:
                after = T.read(self.store, self.p, [op_suffix, *txn.guarded])
                rec = after.get(op_suffix)
                if rec is None and not self._archive_empty:
                    rec = T.archived_receipt(self.store, self.p, q, after.revision)
            except (StoreUnavailable, StoreError, DynError) as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            if rec is not None:
                return T._receipt_outcome(rec, phash, after.revision)
            last_detail = 'guarded rows changed; rebuilt'
            pause = delay * (0.5 + random.random())
            if deadline is not None:
                pause = min(pause, max(0, deadline - time.monotonic()))
            time.sleep(pause)
            delay = min(delay * 2, retry_max_ms / 1000.0)
        return T.Outcome(D.RETRY_UNAVAILABLE, detail=f'contention after 8 attempts: {last_detail}')

    def _commit_multi(self, keys, build, *, guard=None, deadline=None, extra_full_keys=()):
        """Atomic multi-item commit for ``_issue_multi_txn`` and ``_complete_multi_txn``.

        Unlike single-op ``T.commit(q=q0, ...)``, does not short-circuit on ``op/q0`` before
        ``build(r)`` and does not require item 0 to be committed (item 0 may be refused or
        ``IDEMPOTENT_REPLAY`` while peers commit). Every committed item writes its own
        ``tx.receipt(...)``. Raises nothing on ``_BatchResolvedNoWrite`` (returns ``D.OK``
        with 0 etcd write txns).

        When ``extra_full_keys`` is supplied, fetches partition keys and ``extra_full_keys``
        together in ONE single ``store.get_many`` RTT at a consistent revision and exposes
        the raw map on ``reads._extra_full_rows`` so ``build(r)`` avoids extra etcd RTTs.
        """
        import random
        from mesh.wire.status import RefusalReason

        g = guard or self.leader
        suffixes = list(dict.fromkeys(['lineage', 'policy', g.suffix, *keys, 'route']))
        extra_dedup = list(dict.fromkeys(extra_full_keys)) if extra_full_keys else []
        delay = self.ro['limits']['cas_retry_min_ms'] / 1000.0
        retry_max_s = self.ro['limits']['cas_retry_max_ms'] / 1000.0
        last_detail = ''
        pending_index = None
        # Receipt keys written by attempts whose outcome the store never reported. While this is
        # non-empty an earlier transaction of this call may have landed or may still land, so the
        # only truthful answers are a read-back that settles it or UNKNOWN_COMMIT. It is settled
        # when one of its receipts is read back (it landed; the rebuild then answers every item
        # from the stored rows) or when a later transaction of this call commits (that changes
        # this shard's counters row, which every attempt compares, so none can apply afterwards).
        unsettled: list[str] = []
        unsettled_detail = ''

        def unresolved(detail):
            return T.Outcome(D.UNKNOWN_COMMIT, detail=f'commit outcome unknown ({unsettled_detail}); {detail}')

        for _ in range(8):
            dl = deadline if deadline is not None else _DEADLINE.get()
            if dl is not None and time.monotonic() >= dl:
                return unresolved('deadline before read-back') if unsettled else T.Outcome(D.REFUSED_DEADLINE)
            try:
                read_suffixes = list(dict.fromkeys([*suffixes, *unsettled])) if unsettled else suffixes
                if extra_dedup:
                    part_full = [self.p.key(s) for s in read_suffixes]
                    combined_full = list(dict.fromkeys([*part_full, *extra_dedup]))
                    all_rows, rev = self.store.get_many(combined_full)
                    reads = T.Reads(self.p, rev, all_rows)
                    reads._extra_full_rows = all_rows
                else:
                    reads = T.read(self.store, self.p, read_suffixes)
            except StoreUnavailable as exc:
                return unresolved(f'read-back unavailable: {exc}') if unsettled else T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            except (StoreError, Compacted) as exc:
                return unresolved(f'read-back failed: {exc}') if unsettled else T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            if unsettled and any(reads.get(s) is not None for s in unsettled):
                unsettled = []
            try:
                require(_DEADLINE.get() is None or time.monotonic() < _DEADLINE.get(), D.REFUSED_DEADLINE)
                tx = build(reads)
                pending_index = getattr(tx, '_grant_index_state', None)
                T.apply_enablement(tx, reads).check_budget()
                if getattr(tx, '_native_grant_source', None) is not None:
                    from mesh.control.services.native_execution import NativeGrantExecution
                    require(type(self.native_execution) is NativeGrantExecution, D.REFUSED_AUTH)
                    self.native_execution.before_commit(tx)
                require(_DEADLINE.get() is None or time.monotonic() < _DEADLINE.get(), D.REFUSED_DEADLINE)
                self.last_op_count = tx.op_count
                self.last_request_bytes = tx.request_bytes()
                self.transactions += 1
            except _BatchResolvedNoWrite:
                if unsettled:
                    return unresolved('not landed at read-back and nothing written since')
                return T.Outcome(D.OK, reads.revision, 'OK')
            except (T.Refuse, DynError) as exc:
                if unsettled:
                    return unresolved(f'not landed at read-back; rebuild refused: {exc}')
                return T.Outcome(
                    exc.status,
                    reads.revision,
                    detail=str(exc),
                    refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED),
                )
            except (StoreUnavailable, StoreError, Compacted) as exc:
                if unsettled:
                    return unresolved(f'not landed at read-back; rebuild failed: {exc}')
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            try:
                res = self.store.txn(tx.compares, tx.success)
            except StoreUnavailable as exc:
                if unsettled:
                    return unresolved(f'not landed at read-back; store unavailable: {exc}')
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            except StoreError as exc:
                if unsettled:
                    return unresolved(f'not landed at read-back; store refused: {exc}')
                st = {3: D.REFUSED_LIMIT, 5: D.REFUSED_STATE}.get(exc.code, D.RETRY_UNAVAILABLE)
                return T.Outcome(st, detail=str(exc))
            except AmbiguousCommit as exc:
                # The transaction may have landed. Never guess: remember its receipts and let the
                # next pass read them back at a fresh linearizable revision.
                op_pfx = self.p.key('op/')
                receipts = [o.key[len(self.p.prefix):] for o in tx.success
                            if isinstance(o, Put) and o.key.startswith(op_pfx)]
                unsettled_detail = str(exc)
                if not receipts:
                    return T.Outcome(D.UNKNOWN_COMMIT, detail=f'commit outcome unknown ({exc}); no receipt to read back')
                unsettled = list(dict.fromkeys([*unsettled, *receipts]))
                last_detail = 'commit outcome unknown; reading back'
                continue
            if res.succeeded:
                if pending_index is not None:
                    self._remember_index(*pending_index)
                return T.Outcome(D.OK, res.revision, 'OK')
            last_detail = 'guarded rows changed; rebuilt'
            pause = delay * (0.5 + random.random())
            if dl is not None:
                pause = min(pause, max(0, dl - time.monotonic()))
            time.sleep(pause)
            delay = min(delay * 2, retry_max_s)
        if unsettled:
            return unresolved('read-back attempts exhausted')
        return T.Outcome(D.RETRY_UNAVAILABLE, detail=f'contention after 8 attempts: {last_detail}')

    def _commit(self, q, payload, keys, build, *, guard=None, deadline=None, skip_archive_fn=None):
        g = guard or self.leader
        pending_index = None
        diagnostic=self.ro['v']==2 and q.startswith(('complete.','issue.'))
        operation=('native-' if self.native_execution is not None else 'cpu-') + \
            ('issue' if q.startswith('issue.') else 'complete')
        started,stage=monotonic(),'lookup'
        def checked(r):
            nonlocal pending_index,stage
            stage='build'
            try:
                require(_DEADLINE.get() is None or time.monotonic() < _DEADLINE.get(), D.REFUSED_DEADLINE)
                tx = build(r)
                pending_index = getattr(tx, '_grant_index_state', None)
                T.apply_enablement(tx, r).check_budget()
                if getattr(tx, '_native_grant_source', None) is not None:
                    from mesh.control.services.native_execution import NativeGrantExecution
                    require(type(self.native_execution) is NativeGrantExecution, D.REFUSED_AUTH)
                    self.native_execution.before_commit(tx)
                require(_DEADLINE.get() is None or time.monotonic() < _DEADLINE.get(), D.REFUSED_DEADLINE)
                self.last_op_count = tx.op_count
                self.last_request_bytes = tx.request_bytes()
                self.transactions += 1
                stage='cas'
                return tx
            except (T.Refuse,DynError,StoreUnavailable,StoreError,Compacted) as exc:
                if diagnostic:_completion_site(exc,operation)
                raise
        try:
            phash = T.payload_hash(payload)
            is_dyn_commit = bool(getattr(self, '_dynamic_fleet', False))
            if is_dyn_commit and ((getattr(self, '_archive_empty', False) and guard is None) or skip_archive_fn is not None):
                out = self._commit_fast_no_archive(
                    q, phash, ['lineage', 'policy', g.suffix, *keys], checked,
                    retry_min_ms=self.ro['limits']['cas_retry_min_ms'],
                    retry_max_ms=self.ro['limits']['cas_retry_max_ms'],
                    deadline=deadline,
                    skip_archive_fn=skip_archive_fn,
                )
            else:
                out = T.commit(self.store, self.p, q=q, phash=phash,
                               read_suffixes=['lineage', 'policy', g.suffix, *keys], build=checked,
                               retry_min_ms=self.ro['limits']['cas_retry_min_ms'],
                               retry_max_ms=self.ro['limits']['cas_retry_max_ms'], deadline=deadline)
            # Replay/lost-reply resolution may prove another worker's attempt;
            # let the next snapshot load its actual CID instead of guessing.
            if out.status == D.OK and not out.detail and pending_index is not None:
                self._remember_index(*pending_index)
            if diagnostic and not out.ok:
                logging.getLogger(__name__).warning('g.%s returned %s stage=%s elapsed_s=%.3f detail=%s',
                    operation,out.status.name,stage,monotonic()-started,getattr(out,'detail',''))
            return out
        except (T.Refuse, DynError) as exc:
            if diagnostic:
                _completion_site(exc,operation)
                logging.getLogger(__name__).warning('g.%s refused %s stage=%s elapsed_s=%.3f detail=%s',
                    operation,exc.status.name,stage,monotonic()-started,str(exc))
            from mesh.wire.status import RefusalReason
            return T.Outcome(
                exc.status,
                detail=str(exc),
                refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED),
            )
        except (StoreUnavailable, StoreError, Compacted) as exc:
            if diagnostic:_completion_site(exc,operation)
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))

    @contextmanager
    def deadline(self, monotonic_deadline):
        """Bind one E0 request deadline without sharing it across worker threads."""
        token = _DEADLINE.set(monotonic_deadline)
        try:
            yield
        finally:
            _DEADLINE.reset(token)

    def _replay(self, tx, r, pid, inc, *, slots, reserve=0, reserved=False):
        scope = self.scope(pid, inc)
        key = S.rest('replay', 'index', scope)
        tx.charge_replay(scope, r.get(key), slots=slots, reserve=reserve, reserved=reserved,
                         live_window=self.ro['replay_window_keys'], source_lineage=self.binding['lineage_id'])

    def settlement_part_limit(self):
        """Exact op fit for the largest per-range T-31.U conjunction.

        Both live and indexed evidence need two compares per part. The
        continuation arm and a simultaneous budget alarm are the largest fixed
        path. T-30's last fresh part uses 34+2N ops and is smaller. Byte/value
        limits are separately checked on every actual transaction.
        """
        return _settlement_part_limit(self.ro)

    def issue_verification(self, request: bytes, *, deadline: float):
        """VerificationGrantPort: separate duplicate work, never training Issue.

        The closed verification selection/source import and its original local
        CAS are not allocated on this cut. LT can bind this API now; activation
        must wait for those reviewed sources, not fabricate a training grant.
        """
        require(type(deadline) in (int, float) and time.monotonic() < deadline < float('inf'),
            D.REFUSED_DEADLINE)
        require(type(request) is bytes and bool(request), D.RECORD_REJECTED)
        require(len(request) <= self.ro['limits']['max_request_bytes'], D.REFUSED_LIMIT)
        if 'native_numerical_work' in self.ro:
            from mesh.data.native_verification import NativeVerification
            return NativeVerification(self).issue(request, deadline=deadline)
        raise DynError(D.RETRY_UNAVAILABLE, 'authenticated verification selection/source CAS unavailable')

    def complete_verification(self, work, result: bytes, *, deadline: float):
        """No training Complete, productive credit, FAA or allocation-clock effect."""
        require(type(deadline) in (int, float) and time.monotonic() < deadline < float('inf'),
            D.REFUSED_DEADLINE)
        if 'native_numerical_work' in self.ro:
            from mesh.data.native_verification import NativeVerification
            return NativeVerification(self).complete(work, result, deadline=deadline)
        from mesh.runtime.fleet_verify import VerificationWork
        require(type(work) is VerificationWork and type(result) is bytes and bool(result), D.RECORD_REJECTED)
        require(len(result) <= self.ro['limits']['max_request_bytes'], D.REFUSED_LIMIT)
        raise DynError(D.RETRY_UNAVAILABLE, 'authenticated verification result/accounting CAS unavailable')

    def _resolve_two_tier_execution(self, verified_learner, executor):
        _te0 = monotonic() if _GP.ENABLED else 0.0
        from mesh.control.services.native_execution import NativeGrantExecution
        if self.ro['v'] == 2 and type(executor) is NativeGrantExecution:
            cap_cid = self.ro.get('capability_limits')
            cap_table = getattr(self, '_two_tier_cap_table', None)
            if cap_table is None or cap_table[0] != cap_cid:
                cap_bytes = None
                fetcher = getattr(executor.reads, 'fetch', None)
                if callable(fetcher):
                    cap_bytes = fetcher(cap_cid)
                if cap_bytes is None and getattr(executor.reads, 'keeper', None) is not None:
                    cap_bytes = executor.reads.keeper.fetch(cap_cid)
                require(
                    isinstance(cap_bytes, (bytes, bytearray)) and bool(cap_bytes)
                    and ids.cid(bytes(cap_bytes)) == cap_cid,
                    D.REFUSED_POLICY,
                    'sealed capability_limits unavailable for two-tier grant',
                )
                cap_table = (cap_cid, S.validate_capability_limits(bytes(cap_bytes), self.ro))
                self._two_tier_cap_table = cap_table
            cls_name = str(verified_learner.capacity_class)
            cls_row = cap_table[1].get('classes', {}).get(cls_name)
            require(cls_name in S.PRODUCTION_CLASSES and cls_row is not None, D.REFUSED_ROLE,
                    f'unknown two-tier capacity_class {cls_name!r}')
            rate = int(cls_row['measured_tokens_per_s'])
            cap = int(cls_row['grant_token_cap'])
            require(rate > 0 and cap > 0 and cap <= rate * self.ro['limits']['grant_target_s'],
                    D.REFUSED_CAPACITY)
            if _GP.ENABLED:
                _GP.PROFILER.observe('grants.entitlement_lookup_ms', (monotonic() - _te0) * 1000.0)
            return (rate, cap)
        return None

    def issue(self, pid, inc, request_seq, *, learner_proof=None):
        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control.services.native_execution import NativeGrantExecution
        from mesh.control import learner_tier as _LT
        two_tier = learner_proof is not None
        executor = self.cpu_execution if self.native_execution is None else self.native_execution
        if two_tier:
            if not _LT.is_enabled(self.ro) or self.learner_verifier is None:
                return GrantResult(T.Outcome(D.REFUSED_AUTH,
                    detail='two-tier learner_proof requires enabled learner_tier and learner_verifier'))
            if (
                self.ro['v'] == 2
                and ('native_input_completion' in self.ro or 'cpu_execution' in self.ro)
                and type(executor) not in (CpuExecution, NativeGrantExecution)
            ):
                return GrantResult(T.Outcome(D.REFUSED_CAPACITY,
                    detail='qualified class source/reservation CAS unavailable; needs seal'))
        elif self.ro['v'] == 2 and type(executor) not in (CpuExecution, NativeGrantExecution):
            # Class producers on this base deliberately refuse unsealed rates.
            # Do not let an embedding's integer callback bypass the required
            # policy/member/session/evidence AND capacity/reservation CAS.
            return GrantResult(T.Outcome(D.REFUSED_CAPACITY,
                detail='qualified class source/reservation CAS unavailable; needs seal'))
        try:
            require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64
                    and type(request_seq) is int and 0 <= request_seq < 1 << 64, D.REFUSED_BINDING)
            S.component(pid)
        except (DynError, ValueError) as exc:
            return GrantResult(T.Outcome(D.REFUSED_BINDING, detail=str(exc)))
        payload = dict(participant_id=pid, incarnation=inc, request_seq=request_seq)
        q, phash = T.q_key('issue', pid, inc, request_seq), T.payload_hash(payload)
        req = S.rest('req', pid, inc, request_seq)
        rk = S.rest('request-index', pid, inc)
        agek = S.rest('age-copy', pid, inc)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            verified_learner = None
            if two_tier:
                verified_learner = self._auth_learner(tx, r, pid, inc, learner_proof)
                pt = None
                _te0 = monotonic() if _GP.ENABLED else 0.0
                execution = None
                if self.ro['v'] == 2 and type(executor) is NativeGrantExecution:
                    execution = executor.resolve_learner_tier(
                        tx,
                        r,
                        self.ro,
                        pid,
                        inc,
                        verified_learner=verified_learner,
                        now_ms=self.clock(),
                        issuing=True,
                        deadline=_DEADLINE.get(),
                    )
                elif self.ro['v'] == 2 and type(executor) is CpuExecution:
                    execution = executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock())
                if _GP.ENABLED:
                    _GP.PROFILER.observe('grants.entitlement_lookup_ms', (monotonic() - _te0) * 1000.0)
            else:
                pt = self._auth(tx, r, pid, inc)
                execution = (executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock(),
                    **({'deadline': _DEADLINE.get()} if type(executor) is NativeGrantExecution else {}))
                             if self.ro['v'] == 2 else None)
            c = self._accounting(tx, r)
            quota = r.decoded(self._quota_key, QUOTA)
            require(quota is not None and quota['install_ack'] and quota['shard'] == self.shard_id
                    and quota['tokens'] == c['quota'] and quota['young_tokens'] == c['young_quota'], D.REFUSED_CAPACITY)
            tx.row(self._quota_key, r.get(self._quota_key))
            corpus = r.get('corpus')
            if self._canon_mode:
                require(corpus is not None, D.REFUSED_DIGEST)
                tx.row('corpus', corpus)
            else:
                require(corpus is not None and cbor.decode(corpus.value) == dict(v=1, manifest_cid=self.manifest.cid), D.REFUSED_DIGEST)
                tx.row('corpus', corpus)
            from mesh.control import learner_tier as _LT_mod, open_admission as OA
            if two_tier:
                admitted_ms = int(verified_learner.admitted_at_ms)
                require(admitted_ms > 0 and admitted_ms <= self.clock(), D.REFUSED_AUTH, 'invalid learner admission timestamp')
                young = self.clock() - admitted_ms < self.ro['probation_windows'] * 1000
                age = {'admitted_unix_ms': admitted_ms}
            elif OA.light_heads_enabled(self.ro) and getattr(tx, '_open_admission_admitted_ms', None) is not None:
                admitted_ms = int(tx._open_admission_admitted_ms)
                require(admitted_ms <= self.clock(), D.REFUSED_AUTH, 'stale committed member age')
                young = self.clock() - admitted_ms < self.ro['probation_windows'] * 1000
            else:
                age = r.decoded(agek, AGE)
                require(age is not None and (age['participant_id'], age['incarnation'], age['source_term']) ==
                        (pid, inc, pt['participant_term']) and age['age_policy_digest'] == age_policy_digest(self.ro)
                        and age['admitted_unix_ms'] <= self.clock(), D.REFUSED_AUTH, 'missing/stale committed member age')
                young = self.clock() - age['admitted_unix_ms'] < self.ro['probation_windows'] * 1000
                tx.row(agek, r.get(agek))
            old_request = None if r.get(rk) is None else cbor.decode(r.get(rk).value)
            require(old_request is None or request_seq > old_request['sequence'], D.REFUSED_REPLAY)
            tx.row(rk, r.get(rk)).absent(req)
            _, pidx = self._index(r, pid)
            _, iidx = self._index(r, pid, inc)
            actual = [x for _, _, x in self._own_ranges(r, pid, inc)]
            require(iidx['active_count'] == len(actual)
                    and iidx['young_count'] == sum(x['charged_young'] for x in actual),
                    message='ACCOUNTING_MISMATCH index')
            if self._canon_mode:
                require(pidx['active_count'] == iidx['active_count'], D.RETRY_UNAVAILABLE,
                        'prior incarnation canon ranges pending settlement')
            require(pidx['active_count'] < (self.ro['young_outstanding_ranges'] if young else self.ro['max_outstanding_ranges'])
                    and (not young or iidx['active_count'] < self.ro['young_outstanding_ranges']), D.REFUSED_LEAD)
            budget = None if r.get('budget-action') is None else cbor.decode(r.get('budget-action').value)
            tx.row('budget-action', r.get('budget-action'))
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
                budget = None
            if young and budget and old_request is None:
                require(self.clock() >= age['admitted_unix_ms'] + budget['delay_ms'], D.RATE_LIMITED, 'ABANDONMENT_BUDGET')
            lead = min(self._shard_lead_fleet_cap(), c['quota']) - c['outstanding']
            if young:
                own = sum(x['remaining_tokens'] for x in actual)
                lead = min(lead, min(self._shard_lead_young_cap(), c['young_quota']) - c['young_outstanding'],
                           self.ro['lead_young_inc_tokens'] - own)
            require(lead > 0, D.REFUSED_LEAD)
            rate = self.throughput(pid, inc) if execution is None else execution[0]
            require(type(rate) is int and rate > 0, D.REFUSED_CAPACITY, 'no measured throughput')
            target = min(rate * self.ro['limits']['young_grant_s' if young else 'grant_target_s'],
                         self.ro['max_range_tokens'], lead)
            if execution is not None:
                target = min(target, execution[1])
            replay = r.decoded(ix, S.REPLAY_INDEX)
            free = self.ro['replay_window_keys'] if replay is None else replay['live_window'] - replay['occupancy'] - replay['reserved_slots']
            part_cap = min(self.ro['max_parts_per_range'], (free - 2 - self.ro['archive_reserve_keys']) // 2)
            require(part_cap >= 1, D.REFUSED_LIMIT)
            part_cap = min(part_cap, self.settlement_part_limit())
            start = c['allocation_cursor']
            if self._canon_mode:
                sched_row = r.get(self._canon_sched_key)
                active_row = r.get(CANON_ACTIVE_MANIFEST_KEY)
                pending_row = r.get(CANON_PENDING_REV_KEY)
                require(sched_row is not None and active_row is not None,
                        message='ACCOUNTING_MISMATCH missing canon-sched or canon-manifest-active')
                tx.row(self._canon_sched_key, sched_row).row(CANON_ACTIVE_MANIFEST_KEY, active_row).row(CANON_PENDING_REV_KEY, pending_row)
                sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                active_env = decompress_manifest_env(active_row.value)
                active_store = self.manifest
                if active_store.raw != active_env:
                    active_store = CanonManifestStore(
                        active_env,
                        self.manifest.control_pubkey,
                        self.ro,
                        require_initial_pin=False,
                        canon_root=self.manifest._size_lookup.canon_root,
                        cidx_cache_dir=self.manifest._size_lookup.cidx_cache_dir,
                    )
                    self.manifest = active_store
                # Atomically activate any staged signed revision whose clock fence is reached (P1-4).
                if pending_row is not None:
                    pend = cbor.decode(pending_row.value)
                    _other_served_pend, _ = self._other_shard_clock_totals(r)
                    if int(_other_served_pend + c['served']) >= int(pend['activate_at_clock']):
                        new_env = decompress_manifest_env(pend['signed_manifest_blob'])
                        upgraded = active_store.upgrade(new_env)
                        sched = activate_canon_revision(sched, upgraded.manifest, str(self.binding['run_genesis_id']))
                        active_store = upgraded
                        self.manifest = upgraded
                        tx.put(CANON_ACTIVE_MANIFEST_KEY, pend['signed_manifest_blob'])
                        tx.put('corpus', CORPUS.encode(dict(v=1, manifest_cid=upgraded.cid)))
                        tx.delete(CANON_PENDING_REV_KEY)
                bpg = int((self.ro.get('canon_corpus') or {}).get('blocks_per_grant', 4))
                owner_hold_ms = max(120_000, int((self.ro.get('timing') or {}).get('T_reconnect', 30_000)) * 4)
                # Under dynamic ownership epochs, read the verified ownership epoch so data authority
                # knows current live block owners and does not hold reclaimed corpus blocks for dead/fenced writers.
                try:
                    from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled, read_live_own_rows

                    if dynamic_ownership_epochs_enabled(self.ro):
                        live_own = read_live_own_rows(self.store, self.ro)
                        if live_own is not None:
                            _rows, live_ep, _rev = live_own
                            self._last_ownership_epoch = int(live_ep.epoch)
                            rq_list = sched.get('reclaim_queue') or []
                            active_writers = {b['writer_pid'] for b in live_ep.blocks if b['state'] == 'ACTIVE'}
                            if rq_list and all(
                                str(u.get('owner_pid') or '') not in active_writers for u in rq_list if u.get('owner_pid')
                            ):
                                owner_hold_ms = 0
                        # Record relay-observed grant activity for dynamic owner promotion (throttled per pid).
                        from mesh.control.ownership_planner import record_relay_observation as _rec_obs
                        _obs_last = getattr(self, '_ownership_obs_last_ms', None)
                        if _obs_last is None:
                            _obs_last = self._ownership_obs_last_ms = {}
                        _now_obs_ms = int(self.clock())
                        if (_now_obs_ms - int(_obs_last.get(pid, 0))) >= 5_000:
                            _obs_last[pid] = _now_obs_ms
                            _rec_obs(
                                self.store,
                                self.ro,
                                participant_id=str(pid),
                                incarnation=int(inc),
                                completed_grants_delta=1,
                                observed_unix_ms=_now_obs_ms,
                                relay_id='grants',
                            )
                except Exception:
                    pass
                prev_total_alloc = int(sched.get('total_allocated_tokens', 0))
                new_sched, interval, part_map, n = allocate_canon_range(
                    sched,
                    active_store,
                    pid=pid,
                    run_genesis_id=str(self.binding['run_genesis_id']),
                    target_tokens=target,
                    max_parts=part_cap,
                    max_range_tokens=self.ro['max_range_tokens'],
                    max_part_tokens=self.ro['max_part_tokens'],
                    lead_tokens=lead,
                    blocks_per_grant=bpg,
                    now_ms=self.clock(),
                    owner_hold_ms=owner_hold_ms,
                    **self._dup_kwargs(pid, 0, verified_learner),
                )
                is_canon_reclaim = int(new_sched.get('total_allocated_tokens', 0)) == prev_total_alloc
                parts = len(part_map)
                end = start + parts
                require(quota['cursor_interval']['start'] <= start < end <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                if execution is not None and len(execution) >= 3 and execution[2] is not None:
                    executor.reserve(tx, self.ro, pid, inc, execution[2], n)
                self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
            else:
                from mesh.control import learner_tier as _LT
                is_canon_reclaim = False
                reclaim_row = r.get('reclaim-queue') if _LT.is_enabled(self.ro) else None
                reclaim_items = list(cbor.decode(reclaim_row.value).get('items', ())) if reclaim_row is not None else []
                popped_idx = None
                for idx_q, qitem in enumerate(reclaim_items):
                    q_n = int(qitem['tokens'])
                    q_parts = int(qitem['part_count'])
                    if q_parts <= part_cap and q_n <= min(lead, self.ro['max_range_tokens']):
                        popped_idx = idx_q
                        break
                if popped_idx is not None:
                    qitem = reclaim_items.pop(popped_idx)
                    interval = dict(qitem['visit_interval'])
                    part_map = self.manifest.parts(interval)
                    parts = len(part_map)
                    n = sum(p['tokens'] for p in part_map)
                    end = start  # Do not advance cursor when reissuing reclaimed range
                    is_canon_reclaim = True
                    if execution is not None and len(execution) >= 3 and execution[2] is not None:
                        executor.reserve(tx, self.ro, pid, inc, execution[2], n)
                    tx.row('reclaim-queue', reclaim_row)
                    if reclaim_items:
                        tx.put('reclaim-queue', cbor.encode({'v': 1, 'items': reclaim_items}))
                    else:
                        tx.delete('reclaim-queue')
                else:
                    if reclaim_row is not None:
                        tx.row('reclaim-queue', reclaim_row)
                    require(r.get('cursor-part') is not None, message='ACCOUNTING_MISMATCH missing part cursor')
                    cursor = cbor.decode(r.get('cursor-part').value)
                    require(cursor['tile'] == start and 0 <= cursor['part'] < self.manifest.tile(start)['part_count'],
                            message='ACCOUNTING_MISMATCH cursor')
                    # [DECISION] B3.9's tile cursor plus a CAS-guarded local part row
                    # represents the next unallocated (tile, part). Partial intervals
                    # use B3.9.4 exactly; a later visit resumes the unallocated suffix.
                    end, part, n, parts = start, cursor['part'], 0, 0
                    while parts < part_cap:
                        tile = self.manifest.tile(end)
                        require(all(x <= self.ro['max_part_tokens'] for x in tile['part_tokens']),
                                message='ACCOUNTING_MISMATCH sealed part token cap')
                        # Prefer a whole-tile boundary after already allocating work.
                        if n and part == 0 and (n + tile['token_count'] > target or parts + tile['part_count'] > part_cap):
                            break
                        tokens = tile['part_tokens'][part]
                        if n + tokens > min(lead, self.ro['max_range_tokens']) or (n and n + tokens > target):
                            break
                        n, parts, part = n + tokens, parts + 1, part + 1
                        if part == tile['part_count']:
                            end, part = end + 1, 0
                    require(n > 0, D.REFUSED_LEAD)
                    if execution is not None and len(execution) >= 3 and execution[2] is not None:
                        executor.reserve(tx, self.ro, pid, inc, execution[2], n)
                    interval = dict(tile_start=start, tile_end=end + bool(part))
                    if cursor['part'] or part:
                        interval.update(start_part=cursor['part'], end_part=part or self.manifest.tile(end-1)['part_count'])
                    require(quota['cursor_interval']['start'] <= start < interval['tile_end'] <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                    tx.row('cursor-part', r.get('cursor-part')).put('cursor-part', cbor.encode(dict(v=1, tile=end, part=part)))
                    part_map = self.manifest.parts(interval)
            reclaim_from_abandoned = n if (is_canon_reclaim and c['abandoned'] >= n) else 0
            served_delta = n - reclaim_from_abandoned
            other_served, other_clock_seq = self._other_shard_clock_totals(r)
            rid = T.payload_hash(dict(payload, **S.binding_of(self.binding))).hex()[:32]
            value = dict(v=1, range_id=rid, participant_id=pid, incarnation=inc, request_seq=request_seq,
                         visit_interval=interval, tile_parts_cid=ids.cid(cbor.encode(part_map)),
                         part_count=parts, token_count=n, remaining_tokens=n, reserved_completion_slots=2*parts,
                         charged_young=young, quota_generation=quota['generation'], state='OUTSTANDING',
                         issued_clock=other_served+c['served']+served_delta,
                         clock_seq=other_clock_seq+c['clock_seq']+1, term=1)
            body = dict(v=1, clock_seq=value['clock_seq'], served=value['issued_clock'], range_id=rid,
                        issued_clock=value['issued_clock'], aggregate_seq=value['clock_seq'], shard=0)
            range_key = S.rest('range', rid)
            tx.absent(range_key).put(range_key, RANGE.encode(value))
            self._update_index(tx, r, pk, pidx, 1, int(young))
            self._update_index(tx, r, ik, iidx, 1, int(young))
            c.update(served=c['served']+served_delta, abandoned=c['abandoned']-reclaim_from_abandoned,
                     outstanding=c['outstanding']+n, allocation_cursor=end,
                     young_outstanding=c['young_outstanding']+(n if young else 0), active_range_counts=c['active_range_counts']+1)
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
            self._counter_write(tx, c, r)
            tx.put(req, RECEIPT.encode(dict(v=1, range_id=rid, request_seq=request_seq, participant_id=pid,
                    incarnation=inc, payload_hash=phash, token_count=n, result='ISSUED', remaining_tokens=n, cursor=end, term=1)))
            # [DECISION] Part A requires request-index but Part B gives no fields.
            # Its bounded reply window retains exact original range/clock bytes;
            # a receipt replay never substitutes the current mutable range.
            replies = [] if old_request is None else old_request['replies']
            require(len(replies) < 8, D.REFUSED_LIMIT, 'request reply window requires terminal archival')
            tx.put(rk, cbor.encode(dict(v=1, sequence=request_seq,
                   replies=replies+[dict(request_seq=request_seq, range=value, body=body)])))
            self._replay(tx, r, pid, inc, slots=2, reserve=2*parts)
            tx.receipt(q, phash, 'OK', self.binding)
            built_reply.append((body, value))
            return tx

        issue_keys = [req, rk, ix, pk, ik, self._counters_key, *self._other_counters_keys, self._quota_key, 'corpus',
                      'budget-action',
                      *([S.rest('fence', pid, inc), S.rest('learner-reclaimed', pid, inc)] if two_tier else [agek, *self._auth_keys(pid, inc)]),
                      *(
                          [S.rest('native-budget', pid, inc)]
                          if (self.ro['v'] == 2 and two_tier and type(executor) is NativeGrantExecution)
                          else (executor.keys(pid, inc) if (self.ro['v'] == 2 and type(executor) in (CpuExecution, NativeGrantExecution)) else ())
                      )]
        if self._canon_mode:
            issue_keys.extend([self._canon_sched_key, CANON_ACTIVE_MANIFEST_KEY, CANON_PENDING_REV_KEY])
        else:
            from mesh.control import learner_tier as _LT
            issue_keys.append('cursor-part')
            if _LT.is_enabled(self.ro):
                issue_keys.append('reclaim-queue')
        _prev_op = self.store.set_op('issue') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
        _ti0 = monotonic() if _GP.ENABLED else 0.0
        def _skip_issue_arch(reads_r):
            rk_r = reads_r.get(rk)
            if rk_r is None:
                return True
            try:
                return request_seq > int(cbor.decode(rk_r.value)['sequence'])
            except Exception:
                return False
        try:
            out = self._commit(q, payload, issue_keys, build, skip_archive_fn=_skip_issue_arch)
        finally:
            if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy):
                self.store.set_op(_prev_op)
                _GP.PROFILER.observe('issue.single_commit_ms', (monotonic() - _ti0) * 1000.0)
        if not out.ok:
            return GrantResult(out)
        if out.status == D.OK and built_reply and bool(getattr(self, '_dynamic_fleet', False)):
            rep_body, rep_range = built_reply[0]
            if two_tier:
                self._learner_ranges_by_subject.setdefault((str(pid), int(inc)), set()).add(
                    str(rep_body['range_id'])
                )
            self._note_range_issued(pid, inc, rep_body['range_id'])
            self._remember_range_hint(
                rep_body['range_id'],
                int(rep_range['part_count']),
                int(rep_range['remaining_tokens']),
            )
            return GrantResult(out, rep_body, rep_range)
        try:
            if two_tier:
                reclaimed_row, _ = self.store.get(self.p.key(S.rest('learner-reclaimed', pid, inc)))
                if self._request_predates_reclaim(reclaimed_row, request_seq):
                    return GrantResult(T.Outcome(D.REFUSED_REPLAY, detail=self._REQUEST_RECLAIMED_DETAIL))
            row, _ = self.store.get(self.p.key(rk))
            saved = [] if row is None else cbor.decode(row.value)['replies']
            for reply in saved:
                if reply['request_seq'] == request_seq:
                    if two_tier:
                        self._learner_ranges_by_subject.setdefault((str(pid), int(inc)), set()).add(
                            str(reply['body']['range_id'])
                        )
                    self._remember_range_hint(
                        reply['body']['range_id'],
                        int(reply['range']['part_count']),
                        int(reply['range']['remaining_tokens']),
                    )
                    return GrantResult(out, reply['body'], reply['range'])
            archived, _ = self.store.get(self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), request_seq)))
            if archived is not None:
                reply = cbor.decode(archived.value)
                return GrantResult(out, reply['body'], reply['range'])
            return GrantResult(T.Outcome(D.REFUSED_RECEIPT, detail='original issue reply unavailable'))
        except (StoreUnavailable, StoreError) as exc:
            return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc)))

    def issue_many(self, pid, inc, request_seqs):
        """Issue multiple consecutive ranges for ``(pid, inc)`` in one atomic etcd CAS transaction.

        Preserves exact per-sequence ``req/`` and ``op/`` receipts, ``request-index`` replay
        entries, accounting conservation, and archive_terminal compatibility. Automatically
        bisects on ``REFUSED_LIMIT`` (max_txn_ops / max_request_bytes) so every valid prefix
        commits without sacrificing any invariant.
        """
        seqs = list(request_seqs)
        if not seqs:
            return []
        if len(seqs) == 1:
            return [self.issue(pid, inc, seqs[0])]
        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control.services.native_execution import NativeGrantExecution
        executor = self.cpu_execution if self.native_execution is None else self.native_execution
        if self.ro['v'] == 2 and type(executor) not in (CpuExecution, NativeGrantExecution):
            return [GrantResult(T.Outcome(D.REFUSED_CAPACITY,
                detail='qualified class source/reservation CAS unavailable; needs seal')) for _ in seqs]
        try:
            require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64, D.REFUSED_BINDING)
            S.component(pid)
            for idx_s, s in enumerate(seqs):
                require(type(s) is int and 0 <= s < 1 << 64, D.REFUSED_BINDING)
                if idx_s > 0:
                    require(s > seqs[idx_s - 1], D.REFUSED_REPLAY, 'issue_many request_seqs must be strictly increasing')
        except (DynError, ValueError) as exc:
            return [GrantResult(T.Outcome(exc.status, detail=str(exc))) for _ in seqs]

        rk = S.rest('request-index', pid, inc)
        outputs: list[GrantResult | None] = [None] * len(seqs)

        def _load_saved_replies() -> dict[int, dict]:
            row, _ = self.store.get(self.p.key(rk))
            saved = [] if row is None else cbor.decode(row.value)['replies']
            return {int(r['request_seq']): r for r in saved}

        # Resolve any already-committed prefix/entries as idempotent replays first.
        pending_indices: list[int] = []
        try:
            saved_map = _load_saved_replies()
            for i, s in enumerate(seqs):
                if s in saved_map:
                    outputs[i] = GrantResult(T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), saved_map[s]['body'], saved_map[s]['range'])
                else:
                    archived, _ = self.store.get(self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), s)))
                    if archived is not None:
                        rep = cbor.decode(archived.value)
                        outputs[i] = GrantResult(T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), rep['body'], rep['range'])
                    else:
                        pending_indices.append(i)
        except (StoreUnavailable, StoreError) as exc:
            return [GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))) for _ in seqs]

        while pending_indices:
            take = list(pending_indices)
            while take:
                batch_seqs = [seqs[i] for i in take]
                if len(batch_seqs) == 1:
                    outputs[take[0]] = self.issue(pid, inc, batch_seqs[0])
                    pending_indices = pending_indices[1:]
                    break
                out = self._issue_batch_txn(pid, inc, batch_seqs, executor)
                if out.status in (D.REFUSED_LIMIT, D.REFUSED_LEAD) and len(take) > 1:
                    take = take[:max(1, len(take) // 2)]
                    continue
                if not out.ok:
                    for i in take:
                        outputs[i] = GrantResult(out)
                    pending_indices = pending_indices[len(take):]
                    break
                try:
                    saved_map = _load_saved_replies()
                    for i in take:
                        s = seqs[i]
                        rep = saved_map.get(s)
                        if rep is None:
                            archived, _ = self.store.get(self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), s)))
                            rep = None if archived is None else cbor.decode(archived.value)
                        if rep is not None:
                            outputs[i] = GrantResult(out, rep['body'], rep['range'])
                        else:
                            outputs[i] = GrantResult(T.Outcome(D.REFUSED_RECEIPT, detail='batched issue reply unavailable'))
                except (StoreUnavailable, StoreError) as exc:
                    for i in take:
                        outputs[i] = GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc)))
                pending_indices = pending_indices[len(take):]
                break

        return [o if o is not None else GrantResult(T.Outcome(D.REFUSED_STATE, detail='unfilled issue_many slot')) for o in outputs]

    def _issue_batch_txn(self, pid, inc, batch_seqs, executor):
        from mesh.control.services.native_execution import NativeGrantExecution
        first_seq = batch_seqs[0]
        first_payload = dict(participant_id=pid, incarnation=inc, request_seq=first_seq)
        q0 = T.q_key('issue', pid, inc, first_seq)
        req_keys = [S.rest('req', pid, inc, s) for s in batch_seqs]
        rk = S.rest('request-index', pid, inc)
        agek = S.rest('age-copy', pid, inc)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
        m = len(batch_seqs)

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            pt = self._auth(tx, r, pid, inc)
            execution = (executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock(),
                **({'deadline': _DEADLINE.get()} if type(executor) is NativeGrantExecution else {}))
                         if self.ro['v'] == 2 else None)
            c = self._accounting(tx, r)
            quota = r.decoded(self._quota_key, QUOTA)
            require(quota is not None and quota['install_ack'] and quota['shard'] == self.shard_id
                    and quota['tokens'] == c['quota'] and quota['young_tokens'] == c['young_quota'], D.REFUSED_CAPACITY)
            tx.row(self._quota_key, r.get(self._quota_key))
            corpus = r.get('corpus')
            if self._canon_mode:
                require(corpus is not None, D.REFUSED_DIGEST)
                tx.row('corpus', corpus)
            else:
                require(corpus is not None and cbor.decode(corpus.value) == dict(v=1, manifest_cid=self.manifest.cid), D.REFUSED_DIGEST)
                tx.row('corpus', corpus)
            age = r.decoded(agek, AGE)
            require(age is not None and (age['participant_id'], age['incarnation'], age['source_term']) ==
                    (pid, inc, pt['participant_term']) and age['age_policy_digest'] == age_policy_digest(self.ro)
                    and age['admitted_unix_ms'] <= self.clock(), D.REFUSED_AUTH, 'missing/stale committed member age')
            young = self.clock() - age['admitted_unix_ms'] < self.ro['probation_windows'] * 1000
            tx.row(agek, r.get(agek))
            old_request = None if r.get(rk) is None else cbor.decode(r.get(rk).value)
            require(old_request is None or first_seq > old_request['sequence'], D.REFUSED_REPLAY)
            tx.row(rk, r.get(rk))
            for req_k in req_keys:
                tx.absent(req_k)
            _, pidx = self._index(r, pid)
            _, iidx = self._index(r, pid, inc)
            actual = [x for _, _, x in self._own_ranges(r, pid, inc)]
            require(iidx['active_count'] == len(actual)
                    and iidx['young_count'] == sum(x['charged_young'] for x in actual),
                    message='ACCOUNTING_MISMATCH index')
            if self._canon_mode:
                require(pidx['active_count'] == iidx['active_count'], D.RETRY_UNAVAILABLE,
                        'prior incarnation canon ranges pending settlement')
            max_active = self.ro['young_outstanding_ranges'] if young else self.ro['max_outstanding_ranges']
            require(pidx['active_count'] + m <= max_active
                    and (not young or iidx['active_count'] + m <= self.ro['young_outstanding_ranges']), D.REFUSED_LEAD)
            replies = [] if old_request is None else list(old_request['replies'])
            require(len(replies) + m <= 8, D.REFUSED_LIMIT, 'request reply window requires terminal archival')

            budget = None if r.get('budget-action') is None else cbor.decode(r.get('budget-action').value)
            tx.row('budget-action', r.get('budget-action'))
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
                budget = None
            if young and budget and old_request is None:
                require(self.clock() >= age['admitted_unix_ms'] + budget['delay_ms'], D.RATE_LIMITED, 'ABANDONMENT_BUDGET')

            rate = self.throughput(pid, inc) if execution is None else execution[0]
            require(type(rate) is int and rate > 0, D.REFUSED_CAPACITY, 'no measured throughput')
            replay = r.decoded(ix, S.REPLAY_INDEX)
            free = self.ro['replay_window_keys'] if replay is None else replay['live_window'] - replay['occupancy'] - replay['reserved_slots']
            # Reserve 2 slots per issue receipt + 2 slots per part across the entire batch.
            avail_part_slots = (free - 2 * m - self.ro['archive_reserve_keys']) // 2
            require(avail_part_slots >= m, D.REFUSED_LIMIT)
            settlement_cap = self.settlement_part_limit()
            own_young_tokens = sum(x['remaining_tokens'] for x in actual) if young else 0

            if self._canon_mode:
                sched_row = r.get(self._canon_sched_key)
                active_row = r.get(CANON_ACTIVE_MANIFEST_KEY)
                pending_row = r.get(CANON_PENDING_REV_KEY)
                require(sched_row is not None and active_row is not None,
                        message='ACCOUNTING_MISMATCH missing canon-sched or canon-manifest-active')
                tx.row(self._canon_sched_key, sched_row).row(CANON_ACTIVE_MANIFEST_KEY, active_row).row(CANON_PENDING_REV_KEY, pending_row)
                sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                active_env = decompress_manifest_env(active_row.value)
                active_store = self.manifest
                if active_store.raw != active_env:
                    active_store = CanonManifestStore(
                        active_env,
                        self.manifest.control_pubkey,
                        self.ro,
                        require_initial_pin=False,
                        canon_root=self.manifest._size_lookup.canon_root,
                        cidx_cache_dir=self.manifest._size_lookup.cidx_cache_dir,
                    )
                    self.manifest = active_store
                if pending_row is not None:
                    pend = cbor.decode(pending_row.value)
                    _other_served_pend, _ = self._other_shard_clock_totals(r)
                    if int(_other_served_pend + c['served']) >= int(pend['activate_at_clock']):
                        new_env = decompress_manifest_env(pend['signed_manifest_blob'])
                        upgraded = active_store.upgrade(new_env)
                        sched = activate_canon_revision(sched, upgraded.manifest, str(self.binding['run_genesis_id']))
                        active_store = upgraded
                        self.manifest = upgraded
                        tx.put(CANON_ACTIVE_MANIFEST_KEY, pend['signed_manifest_blob'])
                        tx.put('corpus', CORPUS.encode(dict(v=1, manifest_cid=upgraded.cid)))
                        tx.delete(CANON_PENDING_REV_KEY)
                bpg = int((self.ro.get('canon_corpus') or {}).get('blocks_per_grant', 4))
                owner_hold_ms = max(120_000, int((self.ro.get('timing') or {}).get('T_reconnect', 30_000)) * 4)
            else:
                require(r.get('cursor-part') is not None, message='ACCOUNTING_MISMATCH missing part cursor')
                cursor = cbor.decode(r.get('cursor-part').value)
                require(cursor['tile'] == c['allocation_cursor'] and 0 <= cursor['part'] < self.manifest.tile(c['allocation_cursor'])['part_count'],
                        message='ACCOUNTING_MISMATCH cursor')
                cur_tile, cur_part = cursor['tile'], cursor['part']

            other_served, other_clock_seq = self._other_shard_clock_totals(r)
            total_parts_all = 0
            total_tokens_all = 0
            new_replies = list(replies)
            base_clock_seq = int(c['clock_seq'])
            cur_clock_seq = base_clock_seq

            for idx_s, s in enumerate(batch_seqs):
                lead = min(self._shard_lead_fleet_cap(), c['quota']) - c['outstanding']
                if young:
                    lead = min(lead, min(self._shard_lead_young_cap(), c['young_quota']) - c['young_outstanding'],
                               self.ro['lead_young_inc_tokens'] - own_young_tokens)
                require(lead > 0, D.REFUSED_LEAD)
                target = min(rate * self.ro['limits']['young_grant_s' if young else 'grant_target_s'],
                             self.ro['max_range_tokens'], lead)
                if execution is not None:
                    target = min(target, max(0, execution[1] - total_tokens_all))
                rem_items = m - idx_s
                rem_part_budget = avail_part_slots - total_parts_all - (rem_items - 1)
                part_cap = min(self.ro['max_parts_per_range'], settlement_cap, rem_part_budget)
                require(part_cap >= 1, D.REFUSED_LIMIT)
                start = c['allocation_cursor']

                if self._canon_mode:
                    prev_total_alloc = int(sched.get('total_allocated_tokens', 0))
                    sched, interval, part_map, n = allocate_canon_range(
                        sched,
                        active_store,
                        pid=pid,
                        run_genesis_id=str(self.binding['run_genesis_id']),
                        target_tokens=target,
                        max_parts=part_cap,
                        max_range_tokens=self.ro['max_range_tokens'],
                        max_part_tokens=self.ro['max_part_tokens'],
                        lead_tokens=lead,
                        blocks_per_grant=bpg,
                        now_ms=self.clock(),
                        owner_hold_ms=owner_hold_ms,
                        **self._dup_kwargs(pid),
                    )
                    is_canon_reclaim = int(sched.get('total_allocated_tokens', 0)) == prev_total_alloc
                    parts = len(part_map)
                    end = start + parts
                    require(quota['cursor_interval']['start'] <= start < end <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                else:
                    is_canon_reclaim = False
                    end, part, n, parts = cur_tile, cur_part, 0, 0
                    while parts < part_cap:
                        tile = self.manifest.tile(end)
                        require(all(x <= self.ro['max_part_tokens'] for x in tile['part_tokens']),
                                message='ACCOUNTING_MISMATCH sealed part token cap')
                        if n and part == 0 and (n + tile['token_count'] > target or parts + tile['part_count'] > part_cap):
                            break
                        tokens = tile['part_tokens'][part]
                        if n + tokens > min(lead, self.ro['max_range_tokens']) or (n and n + tokens > target):
                            break
                        n, parts, part = n + tokens, parts + 1, part + 1
                        if part == tile['part_count']:
                            end, part = end + 1, 0
                    require(n > 0, D.REFUSED_LEAD)
                    interval = dict(tile_start=start, tile_end=end + bool(part))
                    if cur_part or part:
                        interval.update(start_part=cur_part, end_part=part or self.manifest.tile(end - 1)['part_count'])
                    require(quota['cursor_interval']['start'] <= start < interval['tile_end'] <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                    cur_tile, cur_part = end, part
                    part_map = self.manifest.parts(interval)

                reclaim_from_abandoned = n if (is_canon_reclaim and c['abandoned'] >= n) else 0
                served_delta = n - reclaim_from_abandoned
                cur_clock_seq += 1
                s_payload = dict(participant_id=pid, incarnation=inc, request_seq=s)
                s_phash = T.payload_hash(s_payload)
                s_q = T.q_key('issue', pid, inc, s)
                rid = T.payload_hash(dict(s_payload, **S.binding_of(self.binding))).hex()[:32]
                value = dict(v=1, range_id=rid, participant_id=pid, incarnation=inc, request_seq=s,
                             visit_interval=interval, tile_parts_cid=ids.cid(cbor.encode(part_map)),
                             part_count=parts, token_count=n, remaining_tokens=n, reserved_completion_slots=2 * parts,
                             charged_young=young, quota_generation=quota['generation'], state='OUTSTANDING',
                             issued_clock=other_served + c['served'] + served_delta,
                             clock_seq=other_clock_seq + cur_clock_seq, term=1)
                body = dict(v=1, clock_seq=value['clock_seq'], served=value['issued_clock'], range_id=rid,
                            issued_clock=value['issued_clock'], aggregate_seq=value['clock_seq'], shard=0)
                range_key = S.rest('range', rid)
                tx.absent(range_key).put(range_key, RANGE.encode(value))
                c.update(served=c['served'] + served_delta, abandoned=c['abandoned'] - reclaim_from_abandoned,
                         outstanding=c['outstanding'] + n, allocation_cursor=end,
                         young_outstanding=c['young_outstanding'] + (n if young else 0),
                         active_range_counts=c['active_range_counts'] + 1)
                if young:
                    own_young_tokens += n
                tx.put(req_keys[idx_s], RECEIPT.encode(dict(v=1, range_id=rid, request_seq=s, participant_id=pid,
                        incarnation=inc, payload_hash=s_phash, token_count=n, result='ISSUED', remaining_tokens=n, cursor=end, term=1)))
                # The request-index row is written once, after this loop, in this same transaction: the
                # receipt names it as the single-request path's does (a learner that reads its original
                # receipt back accepts it only if it names the range row and the request-index row).
                tx.receipt(s_q, s_phash, 'OK', self.binding, extra_affected=(rk,))
                new_replies.append(dict(request_seq=s, range=value, body=body))
                total_parts_all += parts
                total_tokens_all += n

            if execution is not None:
                executor.reserve(tx, self.ro, pid, inc, execution[2], total_tokens_all)
            if self._canon_mode:
                self._put_canon_sched(tx, sched_row, sched, prev_sched_chunks)
            else:
                tx.row('cursor-part', r.get('cursor-part')).put('cursor-part', cbor.encode(dict(v=1, tile=cur_tile, part=cur_part)))

            self._update_index(tx, r, pk, pidx, m, m if young else 0)
            self._update_index(tx, r, ik, iidx, m, m if young else 0)
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
            # _counter_write increments clock_seq by 1, so set to cur_clock_seq - 1 beforehand.
            c['clock_seq'] = cur_clock_seq - 1
            self._counter_write(tx, c, r)
            tx.put(rk, cbor.encode(dict(v=1, sequence=batch_seqs[-1], replies=new_replies)))
            self._replay(tx, r, pid, inc, slots=2 * m, reserve=2 * total_parts_all)
            return tx

        issue_keys = [*req_keys, rk, agek, ix, pk, ik, self._counters_key, *self._other_counters_keys, self._quota_key, 'corpus',
                      'budget-action', *self._auth_keys(pid, inc),
                      *(executor.keys(pid, inc) if self.ro['v'] == 2 else ())]
        if self._canon_mode:
            issue_keys.extend([self._canon_sched_key, CANON_ACTIVE_MANIFEST_KEY, CANON_PENDING_REV_KEY])
        else:
            issue_keys.append('cursor-part')
        return self._commit(q0, first_payload, issue_keys, build)

    def issue_batch(self, requests):
        """Issue a list of ``(pid, inc, request_seq[, learner_proof])`` tuples across one or more learners.

        Commits up to ``max_per_txn`` learners in a single atomic etcd CAS transaction
        while keeping ONE exact fleet-wide ``served`` counter (``shard == 0``), exact
        per-sequence ``req/`` and ``op/`` receipts, and automatic bisection so a single
        fenced/over-lead/bad-seq learner never fails other valid learners in the batch.
        Supports both R1 membership-authenticated requests and two-tier ``learner_proof``
        requests (which require no per-learner membership rows and pack up to 5 learners
        into a single 100-op etcd CAS transaction).
        """
        reqs = list(requests)
        if not reqs:
            return []
        if len(reqs) == 1:
            item0 = reqs[0]
            if len(item0) != 4 or item0[3] is None:
                p0, i0, s0 = item0[0], item0[1], item0[2]
                return [self.issue(p0, i0, s0)]
        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control.services.native_execution import NativeGrantExecution
        from mesh.control import learner_tier as _LT
        executor = self.cpu_execution if self.native_execution is None else self.native_execution
        lt_ready = _LT.is_enabled(self.ro) and self.learner_verifier is not None
        r1_exec_ok = not (self.ro['v'] == 2 and type(executor) not in (CpuExecution, NativeGrantExecution))

        outputs: list[GrantResult | None] = [None] * len(reqs)
        # Validate inputs and deduplicate exact (pid, inc, seq) triples.
        valid_groups: dict[tuple[str, int, int], list[int]] = {}
        proof_map: dict[tuple[str, int, int], bytes | None] = {}
        ordered_keys: list[tuple[str, int, int]] = []
        for idx, item in enumerate(reqs):
            try:
                if len(item) == 4:
                    pid, inc, seq, lproof = item
                else:
                    pid, inc, seq = item
                    lproof = None
                require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64
                        and type(seq) is int and 0 <= seq < 1 << 64, D.REFUSED_BINDING)
                if lproof is not None:
                    require(isinstance(lproof, bytes), D.REFUSED_BINDING)
                S.component(pid)
            except (DynError, ValueError, TypeError) as exc:
                st = exc.status if isinstance(exc, DynError) else D.REFUSED_BINDING
                outputs[idx] = GrantResult(T.Outcome(st, detail=str(exc)))
                continue
            if lproof is not None and not lt_ready:
                outputs[idx] = GrantResult(T.Outcome(D.REFUSED_AUTH,
                    detail='two-tier learner_proof requires enabled learner_tier and learner_verifier'))
                continue
            if lproof is None and not r1_exec_ok:
                outputs[idx] = GrantResult(T.Outcome(D.REFUSED_CAPACITY,
                    detail='qualified class source/reservation CAS unavailable; needs seal'))
                continue
            k = (pid, inc, seq)
            if k not in valid_groups:
                valid_groups[k] = []
                ordered_keys.append(k)
                proof_map[k] = lproof
            elif proof_map[k] is None and lproof is not None:
                proof_map[k] = lproof
            valid_groups[k].append(idx)

        def _assign(k: tuple[str, int, int], res: GrantResult) -> None:
            for idx in valid_groups[k]:
                outputs[idx] = res

        def _load_saved_map(pid: str, inc: int) -> dict[int, dict]:
            row, _ = self.store.get(self.p.key(S.rest('request-index', pid, inc)))
            saved = [] if row is None else cbor.decode(row.value)['replies']
            return {int(r['request_seq']): r for r in saved}

        all_two_tier = bool(ordered_keys) and all(proof_map.get(k) is not None for k in ordered_keys)
        pending_keys: list[tuple[str, int, int]] = []
        if all_two_tier:
            # Skip redundant pre-read get_many: _issue_multi_txn resolves IDEMPOTENT_REPLAY,
            # per-item refusals (REFUSED_LEAD / REFUSED_AUTH / REFUSED_REPLAY), and fresh
            # commits together in ONE single T.read + <=1 etcd txn.
            pending_keys = list(ordered_keys)
        else:
            # Resolve already-committed requests as IDEMPOTENT_REPLAY first using ONE batched get_many.
            saved_cache: dict[tuple[str, int], tuple[int | None, dict[int, dict]]] = {}
            try:
                distinct_pi_order = list(dict.fromkeys((pid, inc) for pid, inc, _ in ordered_keys))
                rk_full_keys = [self.p.key(S.rest('request-index', pid, inc)) for pid, inc in distinct_pi_order]
                rk_rows, _ = self.store.get_many(rk_full_keys)
                for (pid, inc), full_k in zip(distinct_pi_order, rk_full_keys):
                    row = rk_rows.get(full_k)
                    if row is None:
                        saved_cache[(pid, inc)] = (None, {})
                    else:
                        doc = cbor.decode(row.value)
                        saved_cache[(pid, inc)] = (
                            int(doc['sequence']),
                            {int(r['request_seq']): r for r in doc['replies']},
                        )
                for pid, inc, seq in ordered_keys:
                    high_seq, smap = saved_cache[(pid, inc)]
                    if proof_map.get((pid, inc, seq)) is not None and high_seq is not None and seq <= high_seq:
                        reclaimed_row, _ = self.store.get(self.p.key(S.rest('learner-reclaimed', pid, inc)))
                        if self._request_predates_reclaim(reclaimed_row, seq):
                            _assign((pid, inc, seq), GrantResult(
                                T.Outcome(D.REFUSED_REPLAY, detail=self._REQUEST_RECLAIMED_DETAIL)))
                            continue
                    rep = smap.get(seq)
                    if rep is not None:
                        _assign((pid, inc, seq), GrantResult(
                            T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), rep['body'], rep['range']))
                    elif high_seq is not None and seq <= high_seq:
                        archived, _ = self.store.get(
                            self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), seq)))
                        if archived is not None:
                            arep = cbor.decode(archived.value)
                            _assign((pid, inc, seq), GrantResult(
                                T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), arep['body'], arep['range']))
                        else:
                            pending_keys.append((pid, inc, seq))
                    else:
                        pending_keys.append((pid, inc, seq))
            except (StoreUnavailable, StoreError) as exc:
                for k in ordered_keys:
                    if outputs[valid_groups[k][0]] is None:
                        _assign(k, GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))))
                return [o for o in outputs if o is not None]

        from mesh.control import open_admission as OA
        max_ops = int((self.ro.get('limits') or {}).get('max_txn_ops', 100) or 100)
        is_v2_exec = self.ro['v'] == 2 and (self.native_execution is not None or self.cpu_execution is not None)
        if is_v2_exec:
            r1_per_learner_ops = 32 if OA.light_heads_enabled(self.ro) else 38
        else:
            r1_per_learner_ops = 18 if OA.light_heads_enabled(self.ro) else 25
        per_extra_seq_ops = 10 if is_v2_exec else 8
        work_queue: list[list[tuple[str, int, int]]] = []
        if all_two_tier:
            # Up to 8 two-tier requests share ONE T.read; _issue_multi_txn isolates refusals/replays
            # in 0 txn ops and packs valid commits tightly within max_ops, deferring any excess.
            for start in range(0, len(pending_keys), 8):
                work_queue.append(pending_keys[start:start + 8])
        else:
            cur_chunk: list[tuple[str, int, int]] = []
            cur_learners: set[tuple[str, int]] = set()
            cur_ops = 24
            for item in pending_keys:
                pi = (item[0], item[1])
                item_two_tier = proof_map.get(item) is not None
                per_l = 22 if item_two_tier else r1_per_learner_ops
                add_ops = (8 if item_two_tier else per_extra_seq_ops) if pi in cur_learners else per_l
                if cur_chunk and (cur_ops + add_ops > max_ops or len(cur_chunk) >= 8):
                    work_queue.append(cur_chunk)
                    cur_chunk = []
                    cur_learners = set()
                    cur_ops = 24
                    add_ops = per_l
                cur_chunk.append(item)
                cur_learners.add(pi)
                cur_ops += add_ops
            if cur_chunk:
                work_queue.append(cur_chunk)

        while work_queue:
            chunk = work_queue.pop(0)
            if not chunk:
                continue
            if len(chunk) == 1 and not all_two_tier:
                pid, inc, seq = chunk[0]
                _assign(chunk[0], self.issue(pid, inc, seq, learner_proof=proof_map.get(chunk[0])))
                continue
            # If the same (pid, inc) appears multiple times in chunk, enforce strictly increasing order.
            per_pi_last: dict[tuple[str, int], int] = {}
            order_ok = True
            for pid, inc, seq in chunk:
                prev_s = per_pi_last.get((pid, inc))
                if prev_s is not None and seq <= prev_s:
                    order_ok = False
                    break
                per_pi_last[(pid, inc)] = seq
            if not order_ok:
                mid = len(chunk) // 2
                work_queue.insert(0, chunk[mid:])
                work_queue.insert(0, chunk[:mid])
                continue

            out, committed, item_outcomes, deferred = self._issue_multi_txn(chunk, executor, proof_map=proof_map)
            if out.ok:
                for k, res in item_outcomes.items():
                    if res.ok and proof_map.get(k) is not None and isinstance(res.body, dict) and res.body.get('range_id'):
                        rid_rep = str(res.body['range_id'])
                        if isinstance(res.range, dict) and res.range.get('state') == 'OUTSTANDING':
                            self._learner_ranges_by_subject.setdefault((str(k[0]), int(k[1])), set()).add(rid_rep)
                            self._remember_range_hint(
                                rid_rep, int(res.range['part_count']), int(res.range['remaining_tokens'])
                            )
                    _assign(k, res)
                if committed:
                    if out.status == D.OK:
                        for k, (body, val) in committed.items():
                            if proof_map.get(k) is not None:
                                self._learner_ranges_by_subject.setdefault((str(k[0]), int(k[1])), set()).add(
                                    str(body['range_id'])
                                )
                            self._note_range_issued(k[0], k[1], body['range_id'])
                            self._remember_range_hint(
                                body['range_id'], int(val['part_count']), int(val['remaining_tokens'])
                            )
                            _assign(k, GrantResult(out, body, val))
                    else:
                        # IDEMPOTENT_REPLAY on q0: read back saved replies for committed items.
                        try:
                            refreshed: dict[tuple[str, int], dict[int, dict]] = {}
                            for k in committed:
                                pid, inc, seq = k
                                pi = (pid, inc)
                                if pi not in refreshed:
                                    refreshed[pi] = _load_saved_map(pid, inc)
                                rep = refreshed[pi].get(seq)
                                if rep is None:
                                    archived, _ = self.store.get(
                                        self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), seq)))
                                    rep = None if archived is None else cbor.decode(archived.value)
                                if rep is not None:
                                    if proof_map.get(k) is not None:
                                        self._learner_ranges_by_subject.setdefault((str(pid), int(inc)), set()).add(
                                            str(rep['body']['range_id'])
                                        )
                                    self._remember_range_hint(
                                        rep['body']['range_id'],
                                        int(rep['range']['part_count']),
                                        int(rep['range']['remaining_tokens']),
                                    )
                                    _assign(k, GrantResult(out, rep['body'], rep['range']))
                                else:
                                    _assign(k, self.issue(pid, inc, seq, learner_proof=proof_map.get(k)))
                        except (StoreUnavailable, StoreError) as exc:
                            for k in committed:
                                _assign(k, GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))))
                if deferred:
                    if len(deferred) == len(chunk):
                        # Safety guard against infinite re-queue if a single item cannot fit.
                        for pid, inc, seq in deferred:
                            _assign((pid, inc, seq), self.issue(pid, inc, seq, learner_proof=proof_map.get((pid, inc, seq))))
                    else:
                        work_queue.insert(0, deferred)
            elif out.status in (D.RETRY_UNAVAILABLE, D.UNKNOWN_COMMIT, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER):
                for k in chunk:
                    _assign(k, GrantResult(out))
            elif out.status == D.REFUSED_DEADLINE and _DEADLINE.get() is not None and time.monotonic() >= _DEADLINE.get():
                for k in chunk:
                    _assign(k, GrantResult(out))
            elif out.status == D.REFUSED_CAPACITY and 'schedule exhausted' in str(out.detail or ''):
                for k in chunk:
                    _assign(k, GrantResult(out))
            elif len(chunk) == 1:
                pid, inc, seq = chunk[0]
                _assign(chunk[0], self.issue(pid, inc, seq, learner_proof=proof_map.get(chunk[0])))
            else:
                mid = len(chunk) // 2
                work_queue.insert(0, chunk[mid:])
                work_queue.insert(0, chunk[:mid])

        return [o if o is not None else GrantResult(T.Outcome(D.REFUSED_STATE, detail='unfilled issue_batch slot'))
                for o in outputs]

    def _issue_multi_txn(self, batch_items, executor, *, proof_map=None):
        """Commit a batch of ``(pid, inc, request_seq)`` requests across >=1 learners in ONE etcd CAS txn.

        Per-learner refusals (e.g. REFUSED_LEAD, REFUSED_AUTH, REFUSED_REPLAY) and already-committed
        replays (IDEMPOTENT_REPLAY) are isolated inside ``build(r)`` into ``item_outcomes`` with 0
        etcd ops so they never abort valid peers or force bisection. Valid items beyond ``max_txn_ops``
        are returned in ``deferred`` for the next txn.
        """
        from mesh.control import open_admission as OA
        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control.services.native_execution import NativeGrantExecution
        from mesh.wire.status import RefusalReason

        proof_map = proof_map or {}
        pid0, inc0, seq0 = batch_items[0]
        first_payload = dict(participant_id=pid0, incarnation=inc0, request_seq=seq0)
        q0 = T.q_key('issue', pid0, inc0, seq0)

        distinct_pi: list[tuple[str, int]] = []
        seen_pi: set[tuple[str, int]] = set()
        distinct_pids: list[str] = []
        seen_pids: set[str] = set()
        pi_proof: dict[tuple[str, int], bytes | None] = {}
        for pid, inc, seq in batch_items:
            pi = (pid, inc)
            lp = proof_map.get((pid, inc, seq))
            if pi not in seen_pi:
                seen_pi.add(pi)
                distinct_pi.append(pi)
                pi_proof[pi] = lp
            elif lp is not None:
                pi_proof[pi] = lp
            if pid not in seen_pids:
                seen_pids.add(pid)
                distinct_pids.append(pid)

        committed: dict[tuple[str, int, int], tuple[dict, dict]] = {}
        item_outcomes: dict[tuple[str, int, int], GrantResult] = {}
        deferred: list[tuple[str, int, int]] = []
        retirable_on_ok: list[tuple[str, int, int, dict]] = []
        _fleet_statuses = (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER, D.WRONG_RUN)

        def _is_fleet_error(exc: Exception) -> bool:
            st = getattr(exc, 'status', None)
            if st in _fleet_statuses:
                return True
            if st == D.REFUSED_CAPACITY and 'schedule exhausted' in str(exc):
                return True
            if st == D.REFUSED_DEADLINE and _DEADLINE.get() is not None and monotonic() >= _DEADLINE.get():
                return True
            return False

        def build(r):
            committed.clear()
            item_outcomes.clear()
            deferred.clear()
            retirable_on_ok.clear()
            tx = self._base(r)
            c = self._accounting(tx, r)
            quota = r.decoded(self._quota_key, QUOTA)
            require(quota is not None and quota['install_ack'] and quota['shard'] == self.shard_id
                    and quota['tokens'] == c['quota'] and quota['young_tokens'] == c['young_quota'], D.REFUSED_CAPACITY)
            tx.row(self._quota_key, r.get(self._quota_key))
            corpus = r.get('corpus')
            if self._canon_mode:
                require(corpus is not None, D.REFUSED_DIGEST)
                tx.row('corpus', corpus)
            else:
                require(corpus is not None and cbor.decode(corpus.value) == dict(v=1, manifest_cid=self.manifest.cid), D.REFUSED_DIGEST)
                tx.row('corpus', corpus)

            budget = None if r.get('budget-action') is None else cbor.decode(r.get('budget-action').value)
            tx.row('budget-action', r.get('budget-action'))
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
                budget = None

            if self._canon_mode:
                sched_row = r.get(self._canon_sched_key)
                active_row = r.get(CANON_ACTIVE_MANIFEST_KEY)
                pending_row = r.get(CANON_PENDING_REV_KEY)
                require(sched_row is not None and active_row is not None,
                        message='ACCOUNTING_MISMATCH missing canon-sched or canon-manifest-active')
                tx.row(self._canon_sched_key, sched_row).row(CANON_ACTIVE_MANIFEST_KEY, active_row).row(CANON_PENDING_REV_KEY, pending_row)
                sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                active_env = decompress_manifest_env(active_row.value)
                active_store = self.manifest
                if active_store.raw != active_env:
                    active_store = CanonManifestStore(
                        active_env,
                        self.manifest.control_pubkey,
                        self.ro,
                        require_initial_pin=False,
                        canon_root=self.manifest._size_lookup.canon_root,
                        cidx_cache_dir=self.manifest._size_lookup.cidx_cache_dir,
                    )
                    self.manifest = active_store
                if pending_row is not None:
                    pend = cbor.decode(pending_row.value)
                    _other_served_pend, _ = self._other_shard_clock_totals(r)
                    if int(_other_served_pend + c['served']) >= int(pend['activate_at_clock']):
                        new_env = decompress_manifest_env(pend['signed_manifest_blob'])
                        upgraded = active_store.upgrade(new_env)
                        sched = activate_canon_revision(sched, upgraded.manifest, str(self.binding['run_genesis_id']))
                        active_store = upgraded
                        self.manifest = upgraded
                        tx.put(CANON_ACTIVE_MANIFEST_KEY, pend['signed_manifest_blob'])
                        tx.put('corpus', CORPUS.encode(dict(v=1, manifest_cid=upgraded.cid)))
                        tx.delete(CANON_PENDING_REV_KEY)
                bpg = int((self.ro.get('canon_corpus') or {}).get('blocks_per_grant', 4))
                owner_hold_ms = max(120_000, int((self.ro.get('timing') or {}).get('T_reconnect', 30_000)) * 4)
            else:
                require(r.get('cursor-part') is not None, message='ACCOUNTING_MISMATCH missing part cursor')
                cursor = cbor.decode(r.get('cursor-part').value)
                require(cursor['tile'] == c['allocation_cursor'] and 0 <= cursor['part'] < self.manifest.tile(c['allocation_cursor'])['part_count'],
                        message='ACCOUNTING_MISMATCH cursor')
                cur_tile, cur_part = cursor['tile'], cursor['part']

            settlement_cap = self.settlement_part_limit()
            max_ops = int(tx.max_ops)
            # Single batched get_many for ALL saved reply range keys across ALL learners in the chunk!
            all_range_full_keys: list[str] = []
            rk_decoded: dict[tuple[str, int], dict | None] = {}
            for pid, inc in distinct_pi:
                rk_row = r.get(S.rest('request-index', pid, inc))
                doc = None if rk_row is None else cbor.decode(rk_row.value)
                rk_decoded[(pid, inc)] = doc
                if doc is not None:
                    for rep in doc['replies']:
                        all_range_full_keys.append(self.p.key(S.rest('range', rep['range']['range_id'])))
            extra_rows = getattr(r, '_extra_full_rows', None)
            prefetched_ranges: dict = {}
            if all_range_full_keys:
                dedup_range_keys = list(dict.fromkeys(all_range_full_keys))
                if extra_rows is not None:
                    missing_range_keys = [rk_f for rk_f in dedup_range_keys if rk_f not in extra_rows]
                    for rk_f in dedup_range_keys:
                        if rk_f in extra_rows:
                            prefetched_ranges[rk_f] = extra_rows[rk_f]
                    if missing_range_keys:
                        fetched_missing, _ = self.store.get_many(missing_range_keys, revision=r.revision)
                        prefetched_ranges.update(fetched_missing)
                else:
                    prefetched_ranges, _ = self.store.get_many(dedup_range_keys, revision=r.revision)

            # Resolve IDEMPOTENT_REPLAY items first (0 txn ops) before touching tx for any learner.
            candidate_items: list[tuple[str, int, int]] = []
            for k in batch_items:
                pid, inc, seq = k
                doc = rk_decoded[(pid, inc)]
                if doc is not None:
                    if (
                        pi_proof.get((pid, inc)) is not None
                        and seq <= int(doc['sequence'])
                        and self._request_predates_reclaim(r.get(S.rest('learner-reclaimed', pid, inc)), seq)
                    ):
                        item_outcomes[k] = GrantResult(
                            T.Outcome(D.REFUSED_REPLAY, detail=self._REQUEST_RECLAIMED_DETAIL))
                        continue
                    rep_map = {int(rep['request_seq']): rep for rep in doc['replies']}
                    rep = rep_map.get(seq)
                    if rep is not None:
                        item_outcomes[k] = GrantResult(
                            T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), rep['body'], rep['range']
                        )
                        continue
                    if seq <= int(doc['sequence']):
                        archived, _ = self.store.get(
                            self.p.key(S.rest('replay', 'grant-results', self.scope(pid, inc), seq)),
                            revision=r.revision,
                        )
                        if archived is not None:
                            arep = cbor.decode(archived.value)
                            item_outcomes[k] = GrantResult(
                                T.Outcome(D.IDEMPOTENT_REPLAY, result='OK'), arep['body'], arep['range']
                            )
                        else:
                            item_outcomes[k] = GrantResult(T.Outcome(D.REFUSED_REPLAY))
                        continue
                candidate_items.append(k)

            if not candidate_items:
                raise _BatchResolvedNoWrite()

            pid_index_state: dict[str, dict] = {}
            pid_deltas: dict[str, list[int]] = {}
            for pid in distinct_pids:
                _, pidx = self._index(r, pid)
                pid_index_state[pid] = pidx
                pid_deltas[pid] = [0, 0]

            # Pre-validate per-learner state WITHOUT mutating tx yet (so refused/deferred learners add 0 ops!).
            pi_state: dict[tuple[str, int], dict] = {}
            pi_error: dict[tuple[str, int], GrantResult] = {}
            light_on = OA.light_heads_enabled(self.ro)
            cand_pis = list(dict.fromkeys((pid, inc) for pid, inc, _ in candidate_items))
            for pid, inc in cand_pis:
                lp = pi_proof.get((pid, inc))
                try:
                    if lp is not None:
                        verified_learner = self._verify_two_tier_proof_cached(pid, inc, lp)
                        require(r.get(S.rest('fence', pid, inc)) is None, D.REFUSED_AUTH, 'learner fenced in grants')
                        reclaimed_row = self._check_learner_reclaimed(r, pid, inc, verified_learner.session_epoch)
                        admitted_ms = int(verified_learner.admitted_at_ms)
                        require(admitted_ms > 0 and admitted_ms <= self.clock(), D.REFUSED_AUTH, 'invalid learner admission timestamp')
                        execution_preview = None
                        if self.ro['v'] == 2 and type(executor) is NativeGrantExecution:
                            # NativeGrantExecution.resolve_learner_tier mutates tx; call only when accepted into tx.
                            execution_preview = 'native_two_tier'
                        elif self.ro['v'] == 2 and type(executor) is CpuExecution:
                            execution_preview = 'cpu_two_tier'
                        rate = self.throughput(pid, inc) if execution_preview is None else None
                    else:
                        verified_learner = None
                        execution_preview = 'r1'
                        rate = None
                    old_request = rk_decoded[(pid, inc)]
                    _, iidx = self._index(r, pid, inc)
                    actual = [x for _, _, x in self._own_ranges(r, pid, inc, prefetched_ranges=prefetched_ranges)]
                    require(iidx['active_count'] == len(actual)
                            and iidx['young_count'] == sum(x['charged_young'] for x in actual),
                            message='ACCOUNTING_MISMATCH index')
                    if self._canon_mode:
                        require(pid_index_state[pid]['active_count'] == iidx['active_count'], D.RETRY_UNAVAILABLE,
                                'prior incarnation canon ranges pending settlement')
                    if lp is not None:
                        young = self.clock() - admitted_ms < self.ro['probation_windows'] * 1000
                        if young and budget and old_request is None:
                            require(self.clock() >= admitted_ms + budget['delay_ms'], D.RATE_LIMITED, 'ABANDONMENT_BUDGET')
                        if execution_preview is None:
                            require(type(rate) is int and rate > 0, D.REFUSED_CAPACITY, 'no measured throughput')
                    else:
                        young = False
                        admitted_ms = 0
                    ix = S.rest('replay', 'index', self.scope(pid, inc))
                    replay = r.decoded(ix, S.REPLAY_INDEX)
                    free = self.ro['replay_window_keys'] if replay is None else replay['live_window'] - replay['occupancy'] - replay['reserved_slots']
                    replies = [] if old_request is None else list(old_request['replies'])
                    live_rids_pi = {x['range_id'] for x in actual}
                    pi_state[(pid, inc)] = {
                        'two_tier': lp is not None,
                        'verified_learner': verified_learner,
                        'reclaimed_row': reclaimed_row if lp is not None else None,
                        'execution_preview': execution_preview,
                        'execution': None,
                        'admitted_ms': admitted_ms,
                        'young': young,
                        'rate': rate,
                        'old_request': old_request,
                        'last_seq': None if old_request is None else int(old_request['sequence']),
                        'replies': replies,
                        'live_rids': live_rids_pi,
                        'iidx': iidx,
                        'own_young_tokens': sum(x['remaining_tokens'] for x in actual) if young else 0,
                        'free_replay': free,
                        'delta_active': 0,
                        'delta_young': 0,
                        'delta_parts': 0,
                        'delta_tokens': 0,
                        'count': 0,
                        'tx_bound': False,
                    }
                except (T.Refuse, DynError) as exc:
                    if _is_fleet_error(exc):
                        raise
                    pi_error[(pid, inc)] = GrantResult(T.Outcome(
                        exc.status,
                        detail=str(exc),
                        refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED),
                    ))

            # Hoist NativeGrantExecution cut + head pin + member-row get_many ONCE for all native_two_tier learners.
            native_lt_ctx = None
            native_lt_pis = [
                pi for pi in cand_pis
                if pi in pi_state and pi_state[pi]['execution_preview'] == 'native_two_tier'
            ]
            if native_lt_pis:
                _te0 = monotonic() if _GP.ENABLED else 0.0
                native_lt_ctx = executor.prepare_learner_tier_batch(
                    tx, r, self.ro, native_lt_pis,
                    now_ms=self.clock(), issuing=True, deadline=_DEADLINE.get(),
                    prefetched_phys=getattr(r, '_extra_full_rows', None),
                )
                if _GP.ENABLED:
                    _GP.PROFILER.observe('grants.entitlement_lookup_ms', (monotonic() - _te0) * 1000.0)

            # Trailing shared ops: canon-sched/cursor-part put (1..2) + counters put (1) = 3 (route already in tx).
            trailing_shared_ops = 3
            reserved_pi_write_ops = 0
            active_pis: list[tuple[str, int]] = []
            active_pids: list[str] = []
            active_pids_set: set[str] = set()
            cur_clock_seq = int(c['clock_seq'])

            for pid, inc, seq in candidate_items:
                k = (pid, inc, seq)
                if (pid, inc) in pi_error:
                    item_outcomes[k] = pi_error[(pid, inc)]
                    continue
                st = pi_state[(pid, inc)]
                pidx_st = pid_index_state[pid]
                p_delta = pid_deltas[pid]
                try:
                    # Exact op-count estimate using actual row presence in r (1 cmp if absent, 2 if present).
                    est_new_ops = 6  # req(2) + range(2) + op(2)
                    est_new_tail = 0
                    if not st['tx_bound']:
                        rk_cmp = 1 if r.get(S.rest('request-index', pid, inc)) is None else 2
                        ik_cmp = 1 if r.get(S.rest('grant-index', pid, inc)) is None else 2
                        ix_cmp = 1 if r.get(S.rest('replay', 'index', self.scope(pid, inc))) is None else 2
                        if st['two_tier']:
                            # fence(1) + learner-reclaimed(1) + rk_cmp + rk put(1) + ik_cmp+1 + ix_cmp+1
                            est_new_ops += 2 + rk_cmp
                            est_new_tail += 1 + (ik_cmp + 1) + (ix_cmp + 1)
                            if st['execution_preview'] == 'native_two_tier':
                                # _head(4) already pinned ONCE in tx; per learner = members(5) + budget(cmp+put)
                                bk_cmp = 1 if r.get(S.rest('native-budget', pid, inc)) is None else 2
                                est_new_ops += 5 + bk_cmp
                                est_new_tail += 1
                            elif st['execution_preview'] == 'cpu_two_tier':
                                est_new_ops += 8
                        else:
                            est_new_ops += 16
                            est_new_tail += 1 + (ik_cmp + 1) + (ix_cmp + 1)
                        if pid not in active_pids_set:
                            pk_cmp = 1 if r.get(S.rest('grant-index', pid)) is None else 2
                            est_new_tail += pk_cmp + 1
                    if tx.op_count + reserved_pi_write_ops + trailing_shared_ops + est_new_ops + est_new_tail > max_ops:
                        if committed:
                            deferred.append(k)
                            continue

                    # Fast per-item lead/replay/window checks BEFORE binding learner into tx!
                    require(st['last_seq'] is None or seq > st['last_seq'], D.REFUSED_REPLAY)
                    if st['two_tier']:
                        young = st['young']
                        max_active = self.ro['young_outstanding_ranges'] if young else self.ro['max_outstanding_ranges']
                        require(pidx_st['active_count'] + p_delta[0] + 1 <= max_active
                                and (not young or st['iidx']['active_count'] + st['delta_active'] + 1 <= self.ro['young_outstanding_ranges']),
                                D.REFUSED_LEAD)
                        require(len(st['replies']) + 1 <= 8, D.REFUSED_LIMIT, 'request reply window requires terminal archival')
                        avail_part_slots = (st['free_replay'] - 2 * (st['count'] + 1) - 2 * st['delta_parts'] - self.ro['archive_reserve_keys']) // 2
                        part_cap = min(self.ro['max_parts_per_range'], settlement_cap, avail_part_slots)
                        require(part_cap >= 1, D.REFUSED_LIMIT)
                        lead = min(self._shard_lead_fleet_cap(), c['quota']) - c['outstanding']
                        if young:
                            lead = min(lead, min(self._shard_lead_young_cap(), c['young_quota']) - c['young_outstanding'],
                                       self.ro['lead_young_inc_tokens'] - st['own_young_tokens'])
                        require(lead > 0, D.REFUSED_LEAD)

                    # Bind learner-level compares into tx once it has passed per-item checks.
                    if not st['tx_bound']:
                        if st['two_tier']:
                            if st['execution_preview'] == 'native_two_tier':
                                # bind_learner validates ALL member/session/budget invariants BEFORE mutating tx,
                                # so a revoked/superseded learner raises cleanly with 0 tx mutations.
                                st['execution'] = native_lt_ctx.bind_learner(
                                    tx, r, pid, inc,
                                    verified_learner=st['verified_learner'],
                                    issuing=True,
                                )
                                st['rate'] = st['execution'][0]
                            elif st['execution_preview'] == 'cpu_two_tier':
                                st['execution'] = executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock())
                                st['rate'] = st['execution'][0]
                            tx.absent(S.rest('fence', pid, inc))
                            rk_rec = S.rest('learner-reclaimed', pid, inc)
                            if st.get('reclaimed_row') is not None:
                                tx.row(rk_rec, st['reclaimed_row'])
                            else:
                                tx.absent(rk_rec)
                        else:
                            pt = self._auth(tx, r, pid, inc)
                            if hasattr(tx, '_open_admission_admitted_ms'):
                                tx._open_admission_admitted_ms = None
                            st['execution'] = (executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock(),
                                **({'deadline': _DEADLINE.get()} if type(executor) is NativeGrantExecution else {}))
                                               if self.ro['v'] == 2 else None)
                            agek = S.rest('age-copy', pid, inc)
                            if light_on and getattr(tx, '_open_admission_admitted_ms', None) is not None:
                                admitted_ms = int(tx._open_admission_admitted_ms)
                                require(admitted_ms <= self.clock(), D.REFUSED_AUTH, 'stale committed member age')
                            else:
                                age = r.decoded(agek, AGE)
                                require(age is not None and (age['participant_id'], age['incarnation'], age['source_term']) ==
                                        (pid, inc, pt['participant_term']) and age['age_policy_digest'] == age_policy_digest(self.ro)
                                        and age['admitted_unix_ms'] <= self.clock(), D.REFUSED_AUTH, 'missing/stale committed member age')
                                admitted_ms = int(age['admitted_unix_ms'])
                                tx.row(agek, r.get(agek))
                            st['admitted_ms'] = admitted_ms
                            st['young'] = self.clock() - admitted_ms < self.ro['probation_windows'] * 1000
                            if st['young'] and budget and st['old_request'] is None:
                                require(self.clock() >= admitted_ms + budget['delay_ms'], D.RATE_LIMITED, 'ABANDONMENT_BUDGET')
                            st['rate'] = self.throughput(pid, inc) if st['execution'] is None else st['execution'][0]
                            require(type(st['rate']) is int and st['rate'] > 0, D.REFUSED_CAPACITY, 'no measured throughput')
                            young = st['young']
                            max_active = self.ro['young_outstanding_ranges'] if young else self.ro['max_outstanding_ranges']
                            require(pidx_st['active_count'] + p_delta[0] + 1 <= max_active
                                    and (not young or st['iidx']['active_count'] + st['delta_active'] + 1 <= self.ro['young_outstanding_ranges']),
                                    D.REFUSED_LEAD)
                            require(len(st['replies']) + 1 <= 8, D.REFUSED_LIMIT, 'request reply window requires terminal archival')
                            avail_part_slots = (st['free_replay'] - 2 * (st['count'] + 1) - 2 * st['delta_parts'] - self.ro['archive_reserve_keys']) // 2
                            part_cap = min(self.ro['max_parts_per_range'], settlement_cap, avail_part_slots)
                            require(part_cap >= 1, D.REFUSED_LIMIT)
                            lead = min(self._shard_lead_fleet_cap(), c['quota']) - c['outstanding']
                            if young:
                                lead = min(lead, min(self._shard_lead_young_cap(), c['young_quota']) - c['young_outstanding'],
                                           self.ro['lead_young_inc_tokens'] - st['own_young_tokens'])
                            require(lead > 0, D.REFUSED_LEAD)

                        rk = S.rest('request-index', pid, inc)
                        tx.row(rk, r.get(rk))
                        st['tx_bound'] = True
                        active_pis.append((pid, inc))
                        ik_cmp_a = 1 if r.get(S.rest('grant-index', pid, inc)) is None else 2
                        ix_cmp_a = 1 if r.get(S.rest('replay', 'index', self.scope(pid, inc))) is None else 2
                        reserved_pi_write_ops += 1 + (ik_cmp_a + 1) + (ix_cmp_a + 1)
                        if st['execution'] is not None and len(st['execution']) >= 3 and st['execution'][2] is not None:
                            reserved_pi_write_ops += 1
                        if pid not in active_pids_set:
                            active_pids_set.add(pid)
                            active_pids.append(pid)
                            pk_cmp_a = 1 if r.get(S.rest('grant-index', pid)) is None else 2
                            reserved_pi_write_ops += pk_cmp_a + 1

                    req_k = S.rest('req', pid, inc, seq)
                    young = st['young']
                    target = min(st['rate'] * self.ro['limits']['young_grant_s' if young else 'grant_target_s'],
                                 self.ro['max_range_tokens'], lead)
                    if st['execution'] is not None:
                        target = min(target, max(0, st['execution'][1] - st['delta_tokens']))

                    start = c['allocation_cursor']
                    if self._canon_mode:
                        prev_total_alloc = int(sched.get('total_allocated_tokens', 0))
                        sched, interval, part_map, n = allocate_canon_range(
                            sched,
                            active_store,
                            pid=pid,
                            run_genesis_id=str(self.binding['run_genesis_id']),
                            target_tokens=target,
                            max_parts=part_cap,
                            max_range_tokens=self.ro['max_range_tokens'],
                            max_part_tokens=self.ro['max_part_tokens'],
                            lead_tokens=lead,
                            blocks_per_grant=bpg,
                            now_ms=self.clock(),
                            owner_hold_ms=owner_hold_ms,
                            **self._dup_kwargs(pid, st.get('admitted_ms', 0), st.get('verified_learner')),
                        )
                        is_canon_reclaim = int(sched.get('total_allocated_tokens', 0)) == prev_total_alloc
                        parts = len(part_map)
                        end = start + parts
                        require(quota['cursor_interval']['start'] <= start < end <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                    else:
                        is_canon_reclaim = False
                        end, part, n, parts = cur_tile, cur_part, 0, 0
                        while parts < part_cap:
                            tile = self.manifest.tile(end)
                            require(all(x <= self.ro['max_part_tokens'] for x in tile['part_tokens']),
                                    message='ACCOUNTING_MISMATCH sealed part token cap')
                            if n and part == 0 and (n + tile['token_count'] > target or parts + tile['part_count'] > part_cap):
                                break
                            tokens = tile['part_tokens'][part]
                            if n + tokens > min(lead, self.ro['max_range_tokens']) or (n and n + tokens > target):
                                break
                            n, parts, part = n + tokens, parts + 1, part + 1
                            if part == tile['part_count']:
                                end, part = end + 1, 0
                        require(n > 0, D.REFUSED_LEAD)
                        interval = dict(tile_start=start, tile_end=end + bool(part))
                        if cur_part or part:
                            interval.update(start_part=cur_part, end_part=part or self.manifest.tile(end - 1)['part_count'])
                        require(quota['cursor_interval']['start'] <= start < interval['tile_end'] <= quota['cursor_interval']['end'], D.REFUSED_CAPACITY)
                        cur_tile, cur_part = end, part
                        part_map = self.manifest.parts(interval)

                    tx.absent(req_k)
                    reclaim_from_abandoned = n if (is_canon_reclaim and c['abandoned'] >= n) else 0
                    served_delta = n - reclaim_from_abandoned
                    cur_clock_seq += 1
                    s_payload = dict(participant_id=pid, incarnation=inc, request_seq=seq)
                    s_phash = T.payload_hash(s_payload)
                    s_q = T.q_key('issue', pid, inc, seq)
                    rid = T.payload_hash(dict(s_payload, **S.binding_of(self.binding))).hex()[:32]
                    other_served, other_clock_seq = self._other_shard_clock_totals(r)
                    value = dict(v=1, range_id=rid, participant_id=pid, incarnation=inc, request_seq=seq,
                                 visit_interval=interval, tile_parts_cid=ids.cid(cbor.encode(part_map)),
                                 part_count=parts, token_count=n, remaining_tokens=n, reserved_completion_slots=2 * parts,
                                 charged_young=young, quota_generation=quota['generation'], state='OUTSTANDING',
                                 issued_clock=other_served + c['served'] + served_delta,
                                 clock_seq=other_clock_seq + cur_clock_seq, term=1)
                    body = dict(v=1, clock_seq=value['clock_seq'], served=value['issued_clock'], range_id=rid,
                                issued_clock=value['issued_clock'], aggregate_seq=value['clock_seq'], shard=0)
                    range_key = S.rest('range', rid)
                    tx.absent(range_key).put(range_key, RANGE.encode(value))
                    c.update(served=c['served'] + served_delta, abandoned=c['abandoned'] - reclaim_from_abandoned,
                             outstanding=c['outstanding'] + n, allocation_cursor=end,
                             young_outstanding=c['young_outstanding'] + (n if young else 0),
                             active_range_counts=c['active_range_counts'] + 1)
                    tx.put(req_k, RECEIPT.encode(dict(v=1, range_id=rid, request_seq=seq, participant_id=pid,
                            incarnation=inc, payload_hash=s_phash, token_count=n, result='ISSUED', remaining_tokens=n, cursor=end, term=1)))
                    # As in the single-learner batch: the request-index row is written after this loop.
                    tx.receipt(s_q, s_phash, 'OK', self.binding, extra_affected=(S.rest('request-index', pid, inc),))

                    st['last_seq'] = seq
                    st['replies'].append(dict(request_seq=seq, range=value, body=body))
                    st['delta_active'] += 1
                    st['delta_young'] += 1 if young else 0
                    st['delta_parts'] += parts
                    st['delta_tokens'] += n
                    st['count'] += 1
                    if young:
                        st['own_young_tokens'] += n
                    p_delta[0] += 1
                    p_delta[1] += 1 if young else 0
                    committed[k] = (body, value)
                except (T.Refuse, DynError) as exc:
                    if _is_fleet_error(exc) or st['tx_bound']:
                        # If learner already mutated tx (e.g. R1/native mid-item), let bisection isolate cleanly.
                        raise
                    item_outcomes[k] = GrantResult(T.Outcome(
                        exc.status,
                        detail=str(exc),
                        refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED),
                    ))

            if not committed:
                raise _BatchResolvedNoWrite()

            # Write per-learner and per-pid updates ONCE per active committed learner.
            for pid in active_pids:
                pidx_st = pid_index_state[pid]
                p_delta = pid_deltas[pid]
                self._update_index(tx, r, S.rest('grant-index', pid), pidx_st, p_delta[0], p_delta[1])
            for pid, inc in active_pis:
                st = pi_state[(pid, inc)]
                if st['execution'] is not None and len(st['execution']) >= 3 and st['execution'][2] is not None:
                    executor.reserve(tx, self.ro, pid, inc, st['execution'][2], st['delta_tokens'])
                self._update_index(tx, r, S.rest('grant-index', pid, inc), st['iidx'], st['delta_active'], st['delta_young'])
                tx.put(S.rest('request-index', pid, inc), cbor.encode(dict(v=1, sequence=st['last_seq'], replies=st['replies'])))
                self._replay(tx, r, pid, inc, slots=2 * st['count'], reserve=2 * st['delta_parts'])
                if st['two_tier'] and st['old_request'] is not None:
                    live_rids_pi = st['live_rids']
                    new_seq = int(st['last_seq'])
                    for old_saved in st['old_request']['replies']:
                        old_seq = int(old_saved['request_seq'])
                        if old_seq < new_seq and old_saved['range']['range_id'] not in live_rids_pi:
                            retirable_on_ok.append((pid, inc, old_seq, old_saved))

            if self._canon_mode:
                self._put_canon_sched(tx, sched_row, sched, prev_sched_chunks)
            else:
                tx.row('cursor-part', r.get('cursor-part')).put('cursor-part', cbor.encode(dict(v=1, tile=cur_tile, part=cur_part)))
            if budget and not self._budget_breached(c):
                tx.delete('budget-action')
            c['clock_seq'] = cur_clock_seq - 1
            self._counter_write(tx, c, r)
            return tx

        issue_keys = [self._counters_key, *self._other_counters_keys, self._quota_key, 'corpus', 'budget-action']
        if self._canon_mode:
            issue_keys.extend([self._canon_sched_key, CANON_ACTIVE_MANIFEST_KEY, CANON_PENDING_REV_KEY])
        else:
            issue_keys.append('cursor-part')
        for pid in distinct_pids:
            issue_keys.append(S.rest('grant-index', pid))
        for pid, inc in distinct_pi:
            if pi_proof.get((pid, inc)) is not None:
                issue_keys.extend([
                    S.rest('request-index', pid, inc),
                    S.rest('replay', 'index', self.scope(pid, inc)),
                    S.rest('grant-index', pid, inc),
                    S.rest('fence', pid, inc),
                    S.rest('learner-reclaimed', pid, inc),
                ])
                if self.ro['v'] == 2 and type(executor) is NativeGrantExecution:
                    issue_keys.append(S.rest('native-budget', pid, inc))
                elif self.ro['v'] == 2 and type(executor) is CpuExecution:
                    issue_keys.extend(executor.keys(pid, inc))
            else:
                issue_keys.extend([
                    S.rest('request-index', pid, inc),
                    S.rest('age-copy', pid, inc),
                    S.rest('replay', 'index', self.scope(pid, inc)),
                    S.rest('grant-index', pid, inc),
                    *self._auth_keys(pid, inc),
                    *(executor.keys(pid, inc) if self.ro['v'] == 2 else ()),
                ])
        for pid, inc, seq in batch_items:
            issue_keys.append(S.rest('req', pid, inc, seq))
        dedup_keys = list(dict.fromkeys(issue_keys))
        # Coalesce cached active range keys AND native two-tier head/member keys into the
        # SINGLE _commit_multi get_many RTT (cuts 3-4 serial etcd read RTTs down to 1!).
        extra_full_keys: list[str] = []
        tt_pis = [pi for pi in distinct_pi if pi_proof.get(pi) is not None]
        for pi in tt_pis:
            for cached_rid in self._learner_ranges_by_subject.get(pi, ()):
                extra_full_keys.append(self.p.key(S.rest('range', cached_rid)))
        if tt_pis and self.ro['v'] == 2 and type(executor) is NativeGrantExecution and hasattr(executor, 'prefetch_learner_tier_keys'):
            extra_full_keys.extend(executor.prefetch_learner_tier_keys(self.ro, tt_pis))
        _prev_op = self.store.set_op('issue') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
        _tm0 = monotonic() if _GP.ENABLED else 0.0
        try:
            out = self._commit_multi(dedup_keys, build, deadline=_DEADLINE.get(), extra_full_keys=extra_full_keys)
        finally:
            if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy):
                self.store.set_op(_prev_op)
                _GP.PROFILER.observe('issue.multi_commit_ms', (monotonic() - _tm0) * 1000.0)
        if out.ok and retirable_on_ok and self._two_tier_batch_retire_enabled():
            for r_pid, r_inc, r_seq, r_saved in retirable_on_ok:
                self._enqueue_two_tier_retire(r_pid, r_inc, r_seq, r_saved)
        return out, committed, item_outcomes, deferred

    def completion_bodies(self, grant):
        parts = self.manifest.parts(grant['visit_interval'])
        require(ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'], D.REFUSED_DIGEST)
        bodies = []
        for p, item in enumerate(parts):
            body = dict(range_id=grant['range_id'], part=p, tokens=item['tokens'])
            bodies.append(dict(body, payload_hash=T.payload_hash(body)))
        return bodies

    def lookup_range(self, rid):
        """Read the issued immutable grant from the committed request window."""
        row, rev = self.store.get(self.p.key(S.rest('range', rid)))
        require(row is not None, D.REFUSED_STATE, 'range is terminal or absent')
        grant = RANGE.decode(row.value)
        key = S.rest('request-index', grant['participant_id'], grant['incarnation'])
        index_row, _ = self.store.get(self.p.key(key), revision=rev)
        require(index_row is not None, D.REFUSED_RECEIPT)
        for saved in cbor.decode(index_row.value)['replies']:
            if saved['range']['range_id'] == rid:
                return saved['range']
        raise DynError(D.REFUSED_RECEIPT)

    def _native_input_completion(self):
        from mesh.control.services.native_execution import NativeGrantExecution
        # Sealed relay tier policy: the answer depends only on these three objects; keep it while
        # they are the same objects instead of encoding and validating the run object per call.
        sealed = isinstance(self.ro, dict) and isinstance(self.ro.get('relay_tier_policy'), dict)
        if sealed:
            memo = getattr(self, '_native_input_completion_memo', None)
            if (memo is not None and memo[0] is self.native_execution and memo[1] is self.ro
                    and memo[2] is self.store):
                return memo[3]
        value = (type(self.native_execution) is NativeGrantExecution and
            self.native_execution.raw == S.RUN_OBJECTS.encode(self.ro) and
            self.native_execution.store is self.store and
            self.native_execution.supports_input_completion)
        if sealed:
            self._native_input_completion_memo = (self.native_execution, self.ro, self.store, value)
        return value

    def _cpu_work_completion(self):
        from mesh.control.services.cpu_execution import CpuExecution
        return (
            self.ro['v'] == 2
            and not self._native_input_completion()
            and isinstance(self.cpu_execution, CpuExecution)
            and self.cpu_execution.supports_work
        )

    def _validate_body(self, body, *, two_tier: bool = False):
        expected = {'range_id', 'part', 'tokens', 'payload_hash'}
        needs_cpu_work = self._cpu_work_completion() or (
            self.ro['v'] == 2 and not self._native_input_completion() and not two_tier
        )
        if needs_cpu_work:
            expected.add('cpu_work')
        require(isinstance(body, dict) and set(body) == expected
                and ids.is_hex32(body['range_id']) and type(body['part']) is int and body['part'] >= 0
                and type(body['tokens']) is int and body['tokens'] > 0, D.REFUSED_BINDING)
        require(body['payload_hash'] == T.payload_hash({k: body[k] for k in ('range_id', 'part', 'tokens')}), D.REFUSED_BINDING)
        if needs_cpu_work:
            require(type(body['cpu_work']) is bytes and 0 < len(body['cpu_work']) <= 4096, D.REFUSED_BINDING)

    @staticmethod
    def _input_report(body):
        return {k: body[k] for k in ('range_id', 'part', 'tokens', 'payload_hash')}

    def complete(self, pid, inc, body, *, learner_proof=None):
        return self.complete_many(pid, inc, [body], learner_proof=learner_proof)[0]

    def _completed(self, r, body):
        rid, p = body['range_id'], body['part']
        pk, ck = S.rest('part', rid, p), S.rest('completion-index', rid, p)
        part, index = r.decoded(pk, PART), r.decoded(ck, COMPLETION)
        require(not (part and index), message='ACCOUNTING_MISMATCH double evidence')
        if part is not None:
            require(part == dict(v=1, range_id=rid, part=p, tokens=body['tokens']), D.PAYLOAD_FORK)
            op = r.get(S.rest('op', self.part_q(rid, p)))
            require(op is not None, D.REFUSED_RECEIPT)
            receipt = S.OPERATION_RECEIPT.decode(op.value)
            require(S.binding_of(receipt) == S.binding_of(self.binding), D.WRONG_RUN)
            require(receipt['payload_hash'] == T.payload_hash(body), D.PAYLOAD_FORK)
            return T.Outcome(D.IDEMPOTENT_REPLAY, op.mod_revision, receipt['result'], receipt)
        if index is not None:
            require(S.binding_of(index) == S.binding_of(self.binding), D.WRONG_RUN)
            require((index['range_id'], index['part'], index['tokens'], index['payload_hash']) ==
                    (rid, p, body['tokens'], body['payload_hash']), D.PAYLOAD_FORK)
            if self.ro['v'] == 2:
                # Input-token indices do not bind the original CPU report.
                # Keep resolving the exact original full operation receipt.
                q = self.part_q(rid, p)
                op = r.get(S.rest('op', q)) or T.archived_receipt(self.store, self.p, q, r.revision)
                require(op is not None, D.REFUSED_RECEIPT)
                return T._receipt_outcome(op, T.payload_hash(body), r.revision)
            return T.Outcome(D.IDEMPOTENT_REPLAY, r.get(ck).mod_revision, index['result'])
        # Terminal live evidence may have been archived with its range ONLY after range/{rid} is closed.
        # When range/{rid} is still OUTSTANDING in r, any completed part MUST be present at live
        # part/{rid}/{p} or completion-index/{rid}/{p} (already checked above), never only in replay/archive/.
        if r.get(S.rest('range', rid)) is None and not getattr(self, '_archive_empty', False):
            archived = T.archived_receipt(self.store, self.p, self.part_q(rid, p), r.revision)
            if archived is not None:
                return T._receipt_outcome(archived, T.payload_hash(body), r.revision)
        return None

    def complete_batch(self, requests):
        """Commit a batch of ``(pid, inc, body[, learner_proof])`` completions across >=1 learners.

        Packs up to 6 distinct two-tier learners' non-terminal completions (or 3-4 terminal
        range closes) into ONE atomic etcd CAS transaction within ``limits.max_txn_ops``.
        Guarantees idempotent Complete: already-completed parts return ``IDEMPOTENT_REPLAY``
        (never ``UNKNOWN_COMMIT``), mismatched bodies return ``PAYLOAD_FORK``, and bad/fenced
        learners are isolated by bisection without failing valid peers in the batch.
        """
        reqs = list(requests)
        if not reqs:
            return []
        if len(reqs) == 1:
            item0 = reqs[0]
            if len(item0) != 4 or item0[3] is None:
                return [self.complete(item0[0], item0[1], item0[2])]

        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control import learner_tier as _LT
        lt_ready = _LT.is_enabled(self.ro) and self.learner_verifier is not None
        r1_ok = self.ro['v'] == 1 or self._native_input_completion() or (
            type(self.cpu_execution) is CpuExecution and self.cpu_execution.supports_work
        )

        outputs: list[GrantResult | None] = [None] * len(reqs)
        by_ident: dict[tuple[str, int], list] = {}
        ordered_idents: list[tuple[str, int]] = []
        for idx, item in enumerate(reqs):
            if len(item) == 4:
                pid, inc, body, lproof = item
            else:
                pid, inc, body = item
                lproof = None
            two_tier = lproof is not None
            if two_tier and not lt_ready:
                outputs[idx] = GrantResult(T.Outcome(D.REFUSED_AUTH,
                    detail='two-tier learner_proof requires enabled learner_tier and learner_verifier'))
                continue
            if not two_tier and not r1_ok:
                outputs[idx] = GrantResult(T.Outcome(D.UNSUPPORTED_VERSION,
                    detail='v2 training completion source/CAS unavailable'))
                continue
            try:
                self._validate_body(body, two_tier=two_tier)
                require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64, D.REFUSED_BINDING)
                S.component(pid)
            except (DynError, ValueError, TypeError) as exc:
                st = exc.status if isinstance(exc, DynError) else D.REFUSED_BINDING
                outputs[idx] = GrantResult(T.Outcome(st, detail=str(exc)))
                continue
            ident = (pid, inc, body['range_id'], int(body['part']))
            prev = by_ident.get(ident)
            if prev is not None:
                if prev[2] != body:
                    outputs[idx] = GrantResult(T.Outcome(D.PAYLOAD_FORK))
                else:
                    prev[4].append(idx)
            else:
                by_ident[ident] = [pid, inc, body, lproof, [idx]]
                ordered_idents.append(ident)

        def _assign(ident: tuple[str, int, str, int], res: GrantResult) -> None:
            for idx in by_ident[ident][4]:
                outputs[idx] = res

        if not ordered_idents:
            return [o for o in outputs if o is not None]

        _prev_op = self.store.set_op('complete') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
        try:
            all_two_tier = all(by_ident[ident][3] is not None for ident in ordered_idents)
            if all_two_tier:
                # Single-read fast path: skip redundant pre-read T.read(keys) and let
                # _complete_multi_txn resolve IDEMPOTENT_REPLAY, per-item refusals, and fresh
                # commits together in ONE T.read + <=1 etcd txn.
                work_queue: list[list[tuple[str, int]]] = [
                    ordered_idents[start:start + 8] for start in range(0, len(ordered_idents), 8)
                ]
                while work_queue:
                    chunk = work_queue.pop(0)
                    if not chunk:
                        continue
                    out, committed_idents, item_outcomes, deferred = self._complete_multi_txn(
                        [(by_ident[ident][0], by_ident[ident][1], by_ident[ident][2], by_ident[ident][3]) for ident in chunk],
                        range_hints=None,
                    )
                    if out.ok:
                        for ident, res in item_outcomes.items():
                            _assign(ident, res)
                        if committed_idents:
                            if out.status == D.OK:
                                for ident in committed_idents:
                                    _assign(ident, GrantResult(T.Outcome(D.OK, out.revision, 'OK')))
                            elif len(chunk) == 1:
                                ident0 = chunk[0]
                                pid0, inc0, body0, lp0, _ = by_ident[ident0]
                                _assign(ident0, self.complete_many(pid0, inc0, [body0], learner_proof=lp0)[0])
                            else:
                                mid = len(chunk) // 2
                                work_queue.insert(0, chunk[mid:])
                                work_queue.insert(0, chunk[:mid])
                        if deferred:
                            if len(deferred) == len(chunk):
                                for ident0 in deferred:
                                    pid0, inc0, body0, lp0, _ = by_ident[ident0]
                                    _assign(ident0, self.complete_many(pid0, inc0, [body0], learner_proof=lp0)[0])
                            else:
                                work_queue.insert(0, deferred)
                    elif out.status in (D.RETRY_UNAVAILABLE, D.UNKNOWN_COMMIT, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER):
                        for ident in chunk:
                            _assign(ident, GrantResult(out))
                    elif out.status == D.REFUSED_DEADLINE and _DEADLINE.get() is not None and time.monotonic() >= _DEADLINE.get():
                        for ident in chunk:
                            _assign(ident, GrantResult(out))
                    elif len(chunk) == 1:
                        ident0 = chunk[0]
                        pid0, inc0, body0, lp0, _ = by_ident[ident0]
                        _assign(ident0, self.complete_many(pid0, inc0, [body0], learner_proof=lp0)[0])
                    else:
                        mid = len(chunk) // 2
                        work_queue.insert(0, chunk[mid:])
                        work_queue.insert(0, chunk[:mid])
                return [o if o is not None else GrantResult(T.Outcome(D.REFUSED_STATE, detail='unfilled complete_batch slot'))
                        for o in outputs]

            keys = ['lineage']
            rids_seen = set()
            for ident in ordered_idents:
                _pid, _inc, rid, part = ident
                keys.append(S.rest('part', rid, part))
                keys.append(S.rest('completion-index', rid, part))
                keys.append(S.rest('op', self.part_q(rid, part)))
                if rid not in rids_seen:
                    rids_seen.add(rid)
                    keys.append(S.rest('range', rid))
            try:
                r = T.read(self.store, self.p, keys)
                require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
            except (DynError, T.Refuse) as exc:
                for ident in ordered_idents:
                    _assign(ident, GrantResult(T.Outcome(exc.status, detail=str(exc))))
                return [o for o in outputs if o is not None]
            except (StoreUnavailable, StoreError, Compacted) as exc:
                for ident in ordered_idents:
                    _assign(ident, GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))))
                return [o for o in outputs if o is not None]

            fresh_items: list[tuple[tuple[str, int], dict]] = []
            range_cache: dict[str, dict | None] = {}
            reports_cache: dict[str, list[dict]] = {}
            for ident in ordered_idents:
                pid, inc, body, lproof, _ = by_ident[ident]
                rid, part = ident[2], ident[3]
                try:
                    done = self._completed(r, body)
                except (DynError, T.Refuse) as exc:
                    _assign(ident, GrantResult(T.Outcome(exc.status, detail=str(exc))))
                    continue
                if done is not None:
                    _assign(ident, GrantResult(done))
                    continue
                try:
                    if rid not in range_cache:
                        range_cache[rid] = r.decoded(S.rest('range', rid), RANGE)
                    grant = range_cache[rid]
                    require(grant is not None and grant['state'] == 'OUTSTANDING', D.REFUSED_STATE)
                    require((grant['participant_id'], grant['incarnation']) == (pid, inc), D.REFUSED_AUTH)
                    if rid not in reports_cache:
                        reports_cache[rid] = self.completion_bodies(grant)
                    reports = reports_cache[rid]
                    require(part < len(reports) and reports[part] == self._input_report(body), D.PAYLOAD_FORK)
                except (DynError, T.Refuse) as exc:
                    _assign(ident, GrantResult(T.Outcome(exc.status, detail=str(exc))))
                    continue
                fresh_items.append((ident, grant))

            if not fresh_items:
                return [o for o in outputs if o is not None]

            tt_fresh: list[tuple[tuple[str, int], dict]] = []
            r1_by_pi: dict[tuple[str, int], list[tuple[str, int]]] = {}
            for ident, grant in fresh_items:
                pid, inc, _b, lproof, _ = by_ident[ident]
                if lproof is not None:
                    tt_fresh.append((ident, grant))
                else:
                    r1_by_pi.setdefault((pid, inc), []).append(ident)

            for (pid, inc), idents in r1_by_pi.items():
                bodies_pi = [by_ident[ident][2] for ident in idents]
                res_pi = self.complete_many(pid, inc, bodies_pi)
                for ident, res in zip(idents, res_pi):
                    _assign(ident, res)

            if not tt_fresh:
                return [o for o in outputs if o is not None]

            work_queue = [
                [ident for ident, _ in tt_fresh[start:start + 8]]
                for start in range(0, len(tt_fresh), 8)
            ]
            while work_queue:
                chunk = work_queue.pop(0)
                if not chunk:
                    continue
                if len(chunk) == 1:
                    ident0 = chunk[0]
                    pid0, inc0, body0, lp0, _ = by_ident[ident0]
                    _assign(ident0, self.complete_many(pid0, inc0, [body0], learner_proof=lp0)[0])
                    continue
                out, committed_idents, item_outcomes, deferred = self._complete_multi_txn(
                    [(by_ident[ident][0], by_ident[ident][1], by_ident[ident][2], by_ident[ident][3]) for ident in chunk],
                    range_hints=range_cache,
                )
                if out.ok:
                    for ident, res in item_outcomes.items():
                        _assign(ident, res)
                    if committed_idents:
                        if out.status == D.OK:
                            for ident in committed_idents:
                                _assign(ident, GrantResult(T.Outcome(D.OK, out.revision, 'OK')))
                        else:
                            mid = len(chunk) // 2
                            work_queue.insert(0, chunk[mid:])
                            work_queue.insert(0, chunk[:mid])
                    if deferred:
                        if len(deferred) == len(chunk):
                            for ident0 in deferred:
                                pid0, inc0, body0, lp0, _ = by_ident[ident0]
                                _assign(ident0, self.complete_many(pid0, inc0, [body0], learner_proof=lp0)[0])
                        else:
                            work_queue.insert(0, deferred)
                elif out.status in (D.RETRY_UNAVAILABLE, D.UNKNOWN_COMMIT, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER):
                    for ident in chunk:
                        _assign(ident, GrantResult(out))
                elif out.status == D.REFUSED_DEADLINE and _DEADLINE.get() is not None and time.monotonic() >= _DEADLINE.get():
                    for ident in chunk:
                        _assign(ident, GrantResult(out))
                else:
                    mid = len(chunk) // 2
                    work_queue.insert(0, chunk[mid:])
                    work_queue.insert(0, chunk[:mid])
        finally:
            if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy):
                self.store.set_op(_prev_op)

        return [o if o is not None else GrantResult(T.Outcome(D.REFUSED_STATE, detail='unfilled complete_batch slot'))
                for o in outputs]

    def _complete_multi_txn(self, items, *, range_hints=None):
        """Commit multiple two-tier ``(pid, inc, body, learner_proof)`` completions in ONE atomic etcd CAS txn.

        Per-item ``IDEMPOTENT_REPLAY`` and refusals (``PAYLOAD_FORK``, ``REFUSED_AUTH``,
        ``REFUSED_STATE``, ``REVOKED``) are isolated inside ``build(r)`` with 0 etcd ops so they
        never abort valid peers or trigger bisection. Valid items beyond ``max_txn_ops`` are
        returned in ``deferred`` for the next txn.
        """
        from mesh.wire.status import RefusalReason

        range_hints = range_hints or {}
        first_body = items[0][2]
        q0 = self.part_q(first_body['range_id'], first_body['part'])

        distinct_pi: list[tuple[str, int]] = []
        pi_proof: dict[tuple[str, int], bytes] = {}
        ridset: list[str] = []
        rids_seen: set[str] = set()
        items_by_rid: dict[str, list[tuple[str, int, dict, bytes]]] = {}
        for pid, inc, body, lproof in items:
            pi = (pid, inc)
            if pi not in pi_proof:
                distinct_pi.append(pi)
                pi_proof[pi] = lproof
            rid = body['range_id']
            if rid not in rids_seen:
                rids_seen.add(rid)
                ridset.append(rid)
            items_by_rid.setdefault(rid, []).append((pid, inc, body, lproof))

        may_close_rids: set[str] = set()
        may_close_pids: set[str] = set()
        may_close_pis: set[tuple[str, int]] = set()
        hint_part_counts: dict[str, int] = {}
        default_canon_pc = (
            int((self.ro.get('canon_corpus') or {}).get('blocks_per_grant', 4) or 0)
            if self._canon_mode
            else 0
        )
        for rid in ridset:
            gh = range_hints.get(rid)
            fresh_tok = sum(int(x[2]['tokens']) for x in items_by_rid[rid])
            if gh is not None:
                pc, rem = int(gh['part_count']), int(gh['remaining_tokens'])
                hint_part_counts[rid] = pc
            elif rid in self._range_hint_cache:
                pc, rem = self._range_hint_cache[rid]
                hint_part_counts[rid] = pc
            else:
                pc, rem = 0, 0
                if 0 < default_canon_pc <= 16:
                    max_part_seen = max(int(x[2]['part']) for x in items_by_rid[rid])
                    if max_part_seen < default_canon_pc:
                        pc = default_canon_pc
                        hint_part_counts[rid] = pc
            if rem <= fresh_tok:
                may_close_rids.add(rid)
                pid_r, inc_r = items_by_rid[rid][0][0], items_by_rid[rid][0][1]
                may_close_pids.add(pid_r)
                may_close_pis.add((pid_r, inc_r))

        keys = [self._counters_key]
        for pid, inc in distinct_pi:
            keys.extend([
                S.rest('replay', 'index', self.scope(pid, inc)),
                S.rest('fence', pid, inc),
                S.rest('learner-reclaimed', pid, inc),
            ])
        for pid in sorted(may_close_pids):
            keys.append(S.rest('grant-index', pid))
        for pid, inc in sorted(may_close_pis):
            keys.append(S.rest('grant-index', pid, inc))
        for rid in ridset:
            keys.append(S.rest('range', rid))
            pc = hint_part_counts.get(rid, 0)
            if rid in may_close_rids and 0 < pc <= 32:
                for p_i in range(pc):
                    keys.append(S.rest('part', rid, p_i))
                    keys.append(S.rest('completion-index', rid, p_i))
                    if self._canon_mode:
                        keys.append(S.rest('corrupt-part', rid, p_i))
        for _pid, _inc, b, _lp in items:
            keys.append(S.rest('part', b['range_id'], b['part']))
            keys.append(S.rest('completion-index', b['range_id'], b['part']))
            keys.append(S.rest('op', self.part_q(b['range_id'], b['part'])))
        dedup_keys = list(dict.fromkeys(keys))

        completed_terminal: list[tuple[str, int, str]] = []
        updated_hints: list[tuple[str, int, int]] = []
        committed_idents: set[tuple[str, int]] = set()
        item_outcomes: dict[tuple[str, int], GrantResult] = {}
        deferred: list[tuple[str, int]] = []
        _fleet_statuses = (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER, D.WRONG_RUN)

        def build(r):
            completed_terminal.clear()
            updated_hints.clear()
            committed_idents.clear()
            item_outcomes.clear()
            deferred.clear()
            tx = self._base(r)
            c = self._accounting(tx, r)
            max_ops = int(tx.max_ops)

            # Pre-check learner proofs without mutating tx yet (so bad/replayed learners add 0 ops).
            pi_auth_err: dict[tuple[str, int], GrantResult] = {}
            pi_reclaimed_row: dict[tuple[str, int], object] = {}
            for pid, inc in distinct_pi:
                try:
                    verified_c = self._verify_two_tier_proof_cached(pid, inc, pi_proof[(pid, inc)])
                    require(r.get(S.rest('fence', pid, inc)) is None, D.REFUSED_AUTH, 'learner fenced in grants')
                    pi_reclaimed_row[(pid, inc)] = self._check_learner_reclaimed(r, pid, inc, verified_c.session_epoch)
                except (T.Refuse, DynError) as exc:
                    if getattr(exc, 'status', None) in _fleet_statuses:
                        raise
                    pi_auth_err[(pid, inc)] = GrantResult(T.Outcome(
                        exc.status,
                        detail=str(exc),
                        refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED),
                    ))

            term_by_pid: dict[str, list[int]] = {}
            term_by_pi: dict[tuple[str, int], list[int]] = {}
            total_terminal = 0
            active_pis: list[tuple[str, int]] = []
            active_pis_set: set[tuple[str, int]] = set()
            active_items_by_pi: dict[tuple[str, int], list[dict]] = {}
            active_bodies: list[dict] = []
            reserved_tail_ops = 4  # route(2) + counters put(1) + safety(1)

            for rid in ridset:
                rid_items = items_by_rid[rid]
                fresh_for_rid: list[tuple[str, int, dict, bytes]] = []
                for pid_i, inc_i, b_i, lp_i in rid_items:
                    ident_i = (pid_i, inc_i, b_i['range_id'], int(b_i['part']))
                    if (pid_i, inc_i) in pi_auth_err:
                        item_outcomes[ident_i] = pi_auth_err[(pid_i, inc_i)]
                        continue
                    # Check range ownership before idempotent replay so a non-owner cannot probe or hijack.
                    live_grant = r.decoded(S.rest('range', rid), RANGE)
                    if live_grant is not None and (live_grant['participant_id'], live_grant['incarnation']) != (pid_i, inc_i):
                        item_outcomes[ident_i] = GrantResult(T.Outcome(D.REFUSED_AUTH, detail='range belongs to another participant'))
                        continue
                    try:
                        done = self._completed(r, b_i)
                    except (DynError, T.Refuse) as exc:
                        if getattr(exc, 'status', None) in _fleet_statuses:
                            raise
                        item_outcomes[ident_i] = GrantResult(T.Outcome(exc.status, detail=str(exc)))
                        continue
                    if done is not None:
                        item_outcomes[ident_i] = GrantResult(done)
                        continue
                    fresh_for_rid.append((pid_i, inc_i, b_i, lp_i))

                if not fresh_for_rid:
                    continue

                key = S.rest('range', rid)
                try:
                    grant = r.decoded(key, RANGE)
                    require(grant is not None and grant['state'] == 'OUTSTANDING', D.REFUSED_STATE)
                    self._validate_range(key, grant)
                    pid, inc = grant['participant_id'], grant['incarnation']
                    owner_items = []
                    for pid_i, inc_i, b_i, lp_i in fresh_for_rid:
                        if (pid_i, inc_i) != (pid, inc):
                            item_outcomes[(pid_i, inc_i, rid, int(b_i['part']))] = GrantResult(
                                T.Outcome(D.REFUSED_AUTH, detail='range belongs to another participant')
                            )
                        else:
                            owner_items.append((pid_i, inc_i, b_i, lp_i))
                    if not owner_items:
                        continue
                    reports = self.completion_bodies(grant)
                    group = [x[2] for x in owner_items]
                    valid_group: list[dict] = []
                    for b in group:
                        ident_b = (pid, inc, b['range_id'], int(b['part']))
                        try:
                            require(b['part'] < len(reports) and reports[b['part']] == self._input_report(b), D.PAYLOAD_FORK)
                            require(r.get(S.rest('part', rid, b['part'])) is None and
                                    r.get(S.rest('completion-index', rid, b['part'])) is None, D.REFUSED_DUPLICATE)
                            valid_group.append(b)
                        except (DynError, T.Refuse) as exc:
                            item_outcomes[ident_b] = GrantResult(T.Outcome(exc.status, detail=str(exc)))
                    if not valid_group:
                        continue
                    n = sum(b['tokens'] for b in valid_group)
                    require(grant['remaining_tokens'] >= n and grant['reserved_completion_slots'] >= 2 * len(valid_group),
                            message='ACCOUNTING_MISMATCH completion reservation')
                except (DynError, T.Refuse) as exc:
                    if getattr(exc, 'status', None) in _fleet_statuses:
                        raise
                    for p_f, i_f, b_f, _lp in fresh_for_rid:
                        ident_f = (p_f, i_f, b_f['range_id'], int(b_f['part']))
                        if ident_f not in item_outcomes:
                            item_outcomes[ident_f] = GrantResult(T.Outcome(exc.status, detail=str(exc)))
                    continue

                will_close = int(grant['remaining_tokens']) == n
                # Exact op-budget estimate before mutating tx for this range.
                est_ops = 3 + 5 * len(valid_group)  # range(2+1) + per-part(part 2 + ci 1 + op 2)
                est_tail_add = 0
                if (pid, inc) not in active_pis_set:
                    est_ops += 2  # fence(1) + learner-reclaimed(1)
                    est_tail_add += 3  # replay/index(2+1)
                if will_close:
                    other_parts = max(0, len(reports) - len(valid_group))
                    est_ops += 2 * other_parts + (1 if getattr(self, '_completed_grant_records', False) else 0)
                    if (pid, inc) not in term_by_pi:
                        est_tail_add += 3
                    if pid not in term_by_pid:
                        est_tail_add += 3
                if tx.op_count + reserved_tail_ops + est_ops + est_tail_add > max_ops:
                    if committed_idents:
                        for b in valid_group:
                            deferred.append((pid, inc, b['range_id'], int(b['part'])))
                        continue

                if (pid, inc) not in active_pis_set:
                    tx.absent(S.rest('fence', pid, inc))
                    rk_rec = S.rest('learner-reclaimed', pid, inc)
                    rec_row_c = pi_reclaimed_row.get((pid, inc))
                    if rec_row_c is not None:
                        tx.row(rk_rec, rec_row_c)
                    else:
                        tx.absent(rk_rec)
                    active_pis_set.add((pid, inc))
                    active_pis.append((pid, inc))
                    reserved_tail_ops += 3

                tx.row(key, r.get(key))
                grant = dict(grant, remaining_tokens=grant['remaining_tokens'] - n,
                             reserved_completion_slots=grant['reserved_completion_slots'] - 2 * len(valid_group),
                             term=grant['term'] + 1)
                if grant['remaining_tokens'] == 0:
                    fresh_set = {b['part'] for b in valid_group}
                    pc_hint = hint_part_counts.get(rid, 0)
                    if rid in may_close_rids and pc_hint == len(reports) <= 32:
                        ev_tok = 0
                        for rep in reports:
                            if rep['part'] in fresh_set:
                                ev_tok += rep['tokens']
                                continue
                            pk_p = S.rest('part', rid, rep['part'])
                            ck_p = S.rest('completion-index', rid, rep['part'])
                            cpk_p = S.rest('corrupt-part', rid, rep['part']) if self._canon_mode else None
                            part_r = r.get(pk_p)
                            idx_r = r.get(ck_p)
                            cp_r = r.get(cpk_p) if cpk_p is not None else None
                            require(sum(bool(x) for x in (part_r, idx_r, cp_r)) <= 1,
                                    message='ACCOUNTING_MISMATCH duplicate evidence')
                            if part_r is not None:
                                require(PART.decode(part_r.value) == dict(
                                    v=1, range_id=rid, part=rep['part'], tokens=rep['tokens']), D.REFUSED_DIGEST)
                                tx.row(pk_p, part_r)
                                ev_tok += rep['tokens']
                            elif idx_r is not None:
                                val_i = COMPLETION.decode(idx_r.value)
                                require((val_i['range_id'], val_i['part']) == (rid, rep['part'])
                                        and val_i['payload_hash'] == rep['payload_hash']
                                        and val_i['tokens'] == rep['tokens']
                                        and S.binding_of(val_i) == S.binding_of(self.binding), D.REFUSED_DIGEST)
                                tx.absent(pk_p).value(ck_p, idx_r.value)
                                ev_tok += rep['tokens']
                            elif cp_r is not None:
                                tx.absent(pk_p).absent(ck_p).row(cpk_p, cp_r)
                                ev_tok += rep['tokens']
                            else:
                                tx.absent(pk_p).absent(ck_p)
                    else:
                        ev_tok = self._evidence(tx, r.revision, grant, fresh=fresh_set)
                    require(ev_tok == grant['token_count'], message='ACCOUNTING_MISMATCH terminal evidence')
                    require(grant['reserved_completion_slots'] == 0, message='ACCOUNTING_MISMATCH terminal slots')
                    tx.delete(key)
                    if getattr(self, '_completed_grant_records', False):
                        tx.put(
                            completed_grant_key(rid),
                            COMPLETED_GRANT_RECORD.encode(dict(
                                v=1,
                                range_id=rid,
                                participant_id=pid,
                                incarnation=int(inc),
                                tokens=int(grant['token_count']),
                                visit_interval=grant['visit_interval'],
                                completed_unix_ms=int(self.clock()),
                                schedule_pos=int(grant['issued_clock']),
                                shard_id=int(self.shard_id),
                            )),
                        )
                    total_terminal += 1
                    yc = int(grant['charged_young'])
                    if pid not in term_by_pid:
                        reserved_tail_ops += 3
                    d_p = term_by_pid.setdefault(pid, [0, 0])
                    d_p[0] += 1
                    d_p[1] += yc
                    if (pid, inc) not in term_by_pi:
                        reserved_tail_ops += 3
                    d_pi = term_by_pi.setdefault((pid, inc), [0, 0])
                    d_pi[0] += 1
                    d_pi[1] += yc
                    completed_terminal.append((pid, inc, rid))
                    updated_hints.append((rid, int(grant['part_count']), 0))
                else:
                    tx.put(key, RANGE.encode(grant))
                    updated_hints.append((rid, int(grant['part_count']), int(grant['remaining_tokens'])))

                c['outstanding'] -= n
                c['completed'] += n
                c['young_outstanding'] -= n if grant['charged_young'] else 0
                for b in valid_group:
                    active_items_by_pi.setdefault((pid, inc), []).append(b)
                    active_bodies.append(b)
                    committed_idents.add((pid, inc, b['range_id'], int(b['part'])))

            if not committed_idents:
                raise _BatchResolvedNoWrite()

            if total_terminal > 0:
                for pid, (dt, dy) in term_by_pid.items():
                    pk, pidx = self._index(r, pid)
                    self._update_index(tx, r, pk, pidx, -dt, -dy)
                for (pid, inc), (dt, dy) in term_by_pi.items():
                    ik, iidx = self._index(r, pid, inc)
                    self._update_index(tx, r, ik, iidx, -dt, -dy)
                c['active_range_counts'] -= total_terminal
                self._counter_write(tx, c, r)
            else:
                c['term'] += 1
                c['clock_seq'] += 1
                require(c['served'] == c['completed'] + c['abandoned'] + c['outstanding']
                        and c['outstanding'] >= c['young_outstanding'] >= 0, message='ACCOUNTING_MISMATCH post')
                tx.put(self._counters_key, COUNTERS.encode(c))

            for pid, inc in active_pis:
                self._replay(tx, r, pid, inc, slots=2 * len(active_items_by_pi[(pid, inc)]), reserved=True)
            for b in active_bodies:
                tx.absent(S.rest('part', b['range_id'], b['part'])).absent(S.rest('completion-index', b['range_id'], b['part']))
                tx.put(S.rest('part', b['range_id'], b['part']),
                       PART.encode(dict(v=1, range_id=b['range_id'], part=b['part'], tokens=b['tokens'])))
                tx.receipt(self.part_q(b['range_id'], b['part']), T.payload_hash(b), 'OK', self.binding)
            return tx

        _tc0 = monotonic() if _GP.ENABLED else 0.0
        try:
            deadline = _DEADLINE.get()
            if deadline is not None and callable(getattr(self.store, 'request_deadline', None)):
                with self.store.request_deadline(deadline):
                    out = self._commit_multi(dedup_keys, build, deadline=deadline)
            else:
                out = self._commit_multi(dedup_keys, build, deadline=deadline)
        finally:
            if _GP.ENABLED:
                _GP.PROFILER.observe('complete.multi_commit_ms', (monotonic() - _tc0) * 1000.0)
        if out.ok:
            for rid_h, pc_h, rem_h in updated_hints:
                self._remember_range_hint(rid_h, pc_h, rem_h)
            if completed_terminal:
                for pid, inc, rid in completed_terminal:
                    self._forget_range_issued(rid)
                    skey = (str(pid), int(inc))
                    tracked = self._learner_ranges_by_subject.get(skey)
                    if tracked is not None:
                        tracked.discard(str(rid))
                        if not tracked:
                            self._learner_ranges_by_subject.pop(skey, None)
        return out, committed_idents, item_outcomes, deferred

    def complete_many(self, pid, inc, bodies, *, learner_proof=None):
        """Disjoint reports, replay arms returned separately; fresh parts batched."""
        from mesh.control.services.cpu_execution import CpuExecution
        from mesh.control import learner_tier as _LT
        two_tier = learner_proof is not None
        if two_tier:
            if not _LT.is_enabled(self.ro) or self.learner_verifier is None:
                return [GrantResult(T.Outcome(D.REFUSED_AUTH,
                    detail='two-tier learner_proof requires enabled learner_tier and learner_verifier')) for _ in bodies]
        elif self.ro['v'] != 1 and not (self._native_input_completion() or
                type(self.cpu_execution) is CpuExecution and self.cpu_execution.supports_work):
            return [GrantResult(T.Outcome(D.UNSUPPORTED_VERSION,
                detail='v2 training completion source/CAS unavailable')) for _ in bodies]
        if not bodies:
            return []
        try:
            for b in bodies:
                self._validate_body(b, two_tier=two_tier)
            require(len({(b['range_id'], b['part']) for b in bodies}) == len(bodies), D.REFUSED_DUPLICATE)
        except DynError as exc:
            return [GrantResult(T.Outcome(exc.status, detail=str(exc))) for _ in bodies]
        outputs = [None] * len(bodies)
        for start in range(0, len(bodies), self.ro['limits']['tile_completion_batch']):
            pending = list(range(start, min(len(bodies), start+self.ro['limits']['tile_completion_batch'])))
            while pending:
                try:
                    keys = [k for i in pending for k in (
                        S.rest('part', bodies[i]['range_id'], bodies[i]['part']),
                        S.rest('completion-index', bodies[i]['range_id'], bodies[i]['part']),
                        S.rest('op', self.part_q(bodies[i]['range_id'], bodies[i]['part'])))]
                    keys += [S.rest('range', rid) for rid in {bodies[i]['range_id'] for i in pending}]
                    r = T.read(self.store, self.p, ['lineage', *keys])
                    require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
                    fresh = []
                    for i in pending:
                        live_g = r.decoded(S.rest('range', bodies[i]['range_id']), RANGE)
                        if live_g is not None and (live_g['participant_id'], live_g['incarnation']) != (pid, inc):
                            outputs[i] = GrantResult(T.Outcome(D.REFUSED_AUTH, detail='range belongs to another participant'))
                            continue
                        try:
                            done = self._completed(r, bodies[i])
                        except (DynError, T.Refuse) as exc:
                            outputs[i] = GrantResult(T.Outcome(exc.status, detail=str(exc)))
                            continue
                        if done:
                            outputs[i] = GrantResult(done)
                        else:
                            # Isolate invalid identities once, before planning
                            # the batch. A fork at its front cannot force N
                            # rebuilds that discard valid bodies at the end.
                            try:
                                grant = r.decoded(S.rest('range', bodies[i]['range_id']), RANGE)
                                require(grant is not None, D.REFUSED_STATE)
                                require((grant['participant_id'], grant['incarnation']) == (pid, inc), D.REFUSED_AUTH)
                                reports = self.completion_bodies(grant)
                                require(bodies[i]['part'] < len(reports)
                                    and reports[bodies[i]['part']] == self._input_report(bodies[i]), D.PAYLOAD_FORK)
                            except (DynError, T.Refuse) as exc:
                                outputs[i] = GrantResult(T.Outcome(exc.status, detail=str(exc)))
                                continue
                            fresh.append(i)
                    pending = fresh
                    if not fresh:
                        break
                    # Reduce only the exact batch fit, never a predicate.
                    take = list(fresh)
                    while take:
                        out = self._complete_batch(pid, inc, [bodies[i] for i in take], learner_proof=learner_proof)
                        if out.status == D.REFUSED_LIMIT and len(take) > 1:
                            take = take[:max(1, len(take)//2)]
                            continue
                        break
                    if out.ok:
                        if out.status == D.OK:
                            for i in take:
                                outputs[i] = GrantResult(T.Outcome(D.OK, out.revision, 'OK'))
                            pending = [i for i in pending if i not in take]
                            continue
                        # The engine may resolve the first part's receipt after a
                        # concurrent overlapping batch. Re-read each identity.
                        continue
                    if out.status == D.REFUSED_DUPLICATE:
                        continue  # overlapping equal batch won; resolve per-part receipts
                    for i in take:
                        outputs[i] = GrantResult(out)
                    pending = [i for i in pending if i not in take]
                except (DynError, T.Refuse) as exc:
                    if self.ro['v']==2:_completion_site(exc)
                    from mesh.wire.status import RefusalReason
                    reason = getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
                    for i in pending:
                        outputs[i] = GrantResult(T.Outcome(exc.status, detail=str(exc), refusal_reason=reason))
                    break
                except (StoreUnavailable, StoreError, Compacted) as exc:
                    if self.ro['v']==2:_completion_site(exc)
                    for i in pending:
                        outputs[i] = GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc)))
                    break
        return outputs

    def _evidence(self, tx, revision, grant, *, fresh=(), count_parts=False, return_settled_set=False):
        """T-30 terminal / T-31 Cartesian per-part conjunctions, no OR."""
        reports = self.completion_bodies(grant)
        rows = {}
        prefixes = ('part', 'completion-index', 'corrupt-part') if self._canon_mode else ('part', 'completion-index')
        if len(reports) <= 32:
            ev_keys = [
                self.p.key(S.rest(prefix, grant['range_id'], b['part']))
                for b in reports
                if b['part'] not in fresh
                for prefix in prefixes
            ]
            if ev_keys:
                fetched, _ = self.store.get_many(ev_keys, revision=revision)
                rows = {k: v for k, v in fetched.items() if v is not None}
        else:
            for prefix in prefixes:
                found, _ = self.store.range_prefix(self.p.key(S.rest(prefix, grant['range_id']))+'/', revision=revision)
                rows.update({row.key: row for row in found})
        completed, completed_parts = 0, 0
        settled_indices: set[int] = set()
        for b in reports:
            if b['part'] in fresh:
                completed += b['tokens']
                completed_parts += 1
                settled_indices.add(b['part'])
                continue
            pk, ck = S.rest('part', b['range_id'], b['part']), S.rest('completion-index', b['range_id'], b['part'])
            cpk = S.rest('corrupt-part', b['range_id'], b['part']) if self._canon_mode else None
            part, index = rows.get(self.p.key(pk)), rows.get(self.p.key(ck))
            cpart = rows.get(self.p.key(cpk)) if cpk is not None else None
            require(sum(bool(x) for x in (part, index, cpart)) <= 1, message='ACCOUNTING_MISMATCH duplicate evidence')
            if part:
                require(PART.decode(part.value) == dict(v=1, range_id=b['range_id'], part=b['part'], tokens=b['tokens']), D.REFUSED_DIGEST)
                tx.row(pk, part)
                completed += b['tokens']
                completed_parts += 1
                settled_indices.add(b['part'])
            elif index:
                value = COMPLETION.decode(index.value)
                require((value['range_id'], value['part']) == (grant['range_id'], b['part'])
                        and value['payload_hash'] == b['payload_hash'] and value['tokens'] == b['tokens']
                        and S.binding_of(value) == S.binding_of(self.binding), D.REFUSED_DIGEST)
                tx.absent(pk).value(ck, index.value)
                completed += b['tokens']
                completed_parts += 1
                settled_indices.add(b['part'])
            elif cpart:
                tx.absent(pk).absent(ck).row(cpk, cpart)
                completed += b['tokens']
                completed_parts += 1
                settled_indices.add(b['part'])
            else:
                tx.absent(pk).absent(ck)
        if return_settled_set:
            return completed, completed_parts, settled_indices
        return (completed, completed_parts) if count_parts else completed

    def _complete_batch(self, pid, inc, bodies, *, learner_proof=None):
        two_tier = learner_proof is not None
        native_input = self._native_input_completion()
        executor = self.native_execution if native_input else self.cpu_execution
        first = bodies[0]
        q = self.part_q(first['range_id'], first['part'])
        ridset = sorted({b['range_id'] for b in bodies})
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
        keys = [self._counters_key, ix, pk, ik,
                *([S.rest('fence', pid, inc), S.rest('learner-reclaimed', pid, inc)] if two_tier else self._auth_keys(pid, inc)),
                *[S.rest('range', rid) for rid in ridset],
                *[k for b in bodies for k in (S.rest('part', b['range_id'], b['part']),
                     S.rest('completion-index', b['range_id'], b['part']), S.rest('op', self.part_q(b['range_id'], b['part'])))]]
        needs_cpu_work = self._cpu_work_completion() or (self.ro['v'] == 2 and not native_input and not two_tier)
        if self.ro['v'] == 2:
            if two_tier:
                if native_input:
                    keys += [S.rest('native-budget', pid, inc)]
                elif needs_cpu_work:
                    keys += executor.keys(pid, inc)
                    keys += [k for rid in ridset for k in self.cpu_execution.work_keys(pid, inc, rid)]
            else:
                keys += executor.keys(pid, inc)
                if not native_input:
                    keys += [k for rid in ridset for k in self.cpu_execution.work_keys(pid, inc, rid)]

        completed_terminal_rids: list[str] = []

        def build(r):
            completed_terminal_rids.clear()
            tx = self._base(r)
            if two_tier:
                verified_learner = self._auth_learner(tx, r, pid, inc, learner_proof)
                if self.ro['v'] == 2 and native_input:
                    executor.resolve_learner_tier(
                        tx,
                        r,
                        self.ro,
                        pid,
                        inc,
                        verified_learner=verified_learner,
                        now_ms=self.clock(),
                        issuing=False,
                        deadline=_DEADLINE.get(),
                    )
                elif needs_cpu_work:
                    executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock(), issuing=False)
            else:
                self._auth(tx, r, pid, inc)
                if self.ro['v'] == 2:
                    executor.resolve(tx, r, self.ro, pid, inc, now_ms=self.clock(), issuing=False,
                        **(dict(deadline=_DEADLINE.get()) if native_input else {}))
            c = self._accounting(tx, r)
            _, pidx = self._index(r, pid)
            _, iidx = self._index(r, pid, inc)
            terminal, young_terminal = 0, 0
            deleted = []
            for rid in ridset:
                key = S.rest('range', rid)
                grant = r.decoded(key, RANGE)
                require(grant is not None and grant['state'] == 'OUTSTANDING', D.REFUSED_STATE)
                self._validate_range(key, grant)
                require((grant['participant_id'], grant['incarnation']) == (pid, inc), D.REFUSED_AUTH)
                reports = self.completion_bodies(grant)
                group = [b for b in bodies if b['range_id'] == rid]
                for b in group:
                    require(b['part'] < len(reports) and reports[b['part']] == self._input_report(b), D.PAYLOAD_FORK)
                    require(r.get(S.rest('part', rid, b['part'])) is None and
                            r.get(S.rest('completion-index', rid, b['part'])) is None, D.REFUSED_DUPLICATE)
                if needs_cpu_work:
                    require(len(group) == 1, D.REFUSED_BINDING)
                    numerical_started=monotonic()
                    logging.getLogger(__name__).warning('g.cpu-complete numerical start')
                    self.cpu_execution.complete(tx, r, self.ro, pid, inc, grant, group[0]['cpu_work'], clock=self.clock)
                    logging.getLogger(__name__).warning('g.cpu-complete numerical verified elapsed_s=%.3f',
                        monotonic()-numerical_started)
                n = sum(b['tokens'] for b in group)
                require(grant['remaining_tokens'] >= n and grant['reserved_completion_slots'] >= 2*len(group),
                        message='ACCOUNTING_MISMATCH completion reservation')
                tx.row(key, r.get(key))
                grant = dict(grant, remaining_tokens=grant['remaining_tokens']-n,
                             reserved_completion_slots=grant['reserved_completion_slots']-2*len(group), term=grant['term']+1)
                if grant['remaining_tokens'] == 0:
                    require(self._evidence(tx, r.revision, grant, fresh={b['part'] for b in group}) == grant['token_count'],
                            message='ACCOUNTING_MISMATCH terminal evidence')
                    require(grant['reserved_completion_slots'] == 0, message='ACCOUNTING_MISMATCH terminal slots')
                    tx.delete(key)
                    if getattr(self, '_completed_grant_records', False):
                        tx.put(
                            completed_grant_key(rid),
                            COMPLETED_GRANT_RECORD.encode(dict(
                                v=1,
                                range_id=rid,
                                participant_id=pid,
                                incarnation=int(inc),
                                tokens=int(grant['token_count']),
                                visit_interval=grant['visit_interval'],
                                completed_unix_ms=int(self.clock()),
                                schedule_pos=int(grant['issued_clock']),
                                shard_id=int(self.shard_id),
                            )),
                        )
                    terminal += 1
                    young_terminal += int(grant['charged_young'])
                    deleted.append(rid)
                    completed_terminal_rids.append(rid)
                else:
                    tx.put(key, RANGE.encode(grant))
                c['outstanding'] -= n
                c['completed'] += n
                c['young_outstanding'] -= n if grant['charged_young'] else 0
            self._update_index(tx, r, pk, pidx, -terminal, -young_terminal)
            self._update_index(tx, r, ik, iidx, -terminal, -young_terminal)
            c['active_range_counts'] -= terminal
            self._counter_write(tx, c, r)
            self._replay(tx, r, pid, inc, slots=2*len(bodies), reserved=True)
            for b in bodies:
                tx.absent(S.rest('part', b['range_id'], b['part'])).absent(S.rest('completion-index', b['range_id'], b['part']))
                tx.put(S.rest('part', b['range_id'], b['part']), PART.encode(dict(v=1, range_id=b['range_id'], part=b['part'], tokens=b['tokens'])))
                tx.receipt(self.part_q(b['range_id'], b['part']), T.payload_hash(b), 'OK', self.binding)
            return tx
        _prev_op = self.store.set_op('complete') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
        _tc0 = monotonic() if _GP.ENABLED else 0.0
        try:
            if self.ro['v'] == 2:
                deadline = _DEADLINE.get()
                if needs_cpu_work:
                    expiry_ms = min(self.cpu_execution.work_report(self.ro, pid, b['cpu_work'])['original_deadline_unix_ms']
                        for b in bodies)
                    # CPU Complete credits numerical work under its signed cutoff.
                    # Native input Complete accounts only for delivered corpus parts.
                    mono, now_ms = monotonic(), self.clock()
                    require(now_ms < expiry_ms, D.REFUSED_DEADLINE)
                    expiry = mono + (expiry_ms - now_ms - 1) / 1000
                    deadline = expiry if deadline is None else min(expiry, deadline)
                if deadline is not None:
                    with self.store.request_deadline(deadline):
                        out = self._commit(q, first, keys, build, deadline=deadline)
                else:
                    out = self._commit(q, first, keys, build)
            else:
                out = self._commit(q, first, keys, build)
        finally:
            if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy):
                self.store.set_op(_prev_op)
                _GP.PROFILER.observe('complete.batch_commit_ms', (monotonic() - _tc0) * 1000.0)
        if out.ok and two_tier and completed_terminal_rids:
            skey = (str(pid), int(inc))
            tracked = self._learner_ranges_by_subject.get(skey)
            if tracked is not None:
                for rid in completed_terminal_rids:
                    tracked.discard(str(rid))
                if not tracked:
                    self._learner_ranges_by_subject.pop(skey, None)
        return out

    def budget_action(self):
        row, _ = self.store.get(self.p.key('budget-action'))
        return None if row is None else cbor.decode(row.value)

    def _decode_canon_sched_at(self, sched_row, *, revision: int | None, tx=None) -> tuple[dict, int]:
        """Decode ``canon-sched`` (raw, zstd, or zstd-chunked) at one revision, guarding chunk rows in ``tx``."""
        def _load_chunk(idx: int) -> bytes:
            ck = f"{self._canon_sched_chunk_prefix}{idx}"
            if revision is None:
                crow, _ = self.store.get(self.p.key(ck))
            else:
                crow, _ = self.store.get(self.p.key(ck), revision=revision)
            require(crow is not None, message=f'ACCOUNTING_MISMATCH missing {ck}')
            if tx is not None:
                tx.row(ck, crow)
            return crow.value

        return decode_canon_sched_rows(sched_row.value, _load_chunk)

    def _put_canon_sched(self, tx, sched_row, new_sched: dict, prev_chunks: int) -> None:
        """Prune and persist ``canon-sched`` (+ optional chunks) strictly under etcd's 64 KiB cap."""
        main_raw, chunk_puts, chunk_deletes = encode_canon_sched_rows(
            new_sched,
            prev_chunks=prev_chunks,
            max_reclaim_queue=self._max_reclaim_queue,
            fail_on_overflow=bool(getattr(self, '_dynamic_fleet', False)),
            chunk_prefix=self._canon_sched_chunk_prefix,
        )
        if self._canon_sched_key in tx.guarded:
            tx.put(self._canon_sched_key, main_raw)
        else:
            tx.row(self._canon_sched_key, sched_row).put(self._canon_sched_key, main_raw)
        for ck, cv in sorted(chunk_puts.items()):
            tx.put(ck, cv)
        for ck in chunk_deletes:
            tx.delete(ck)

    def _budget_breached(self, counters):
        return counters['abandoned'] > self.ro['max_range_tokens'] and (
            counters['abandoned'] * 1_000_000 > counters['served'] * self.ro['abandon_budget_ppm'])

    def aggregate(self):
        """T-32.S1: exact sealed shard set {counters}; no asynchronous sum."""
        try:
            row, _ = self.store.get(self.p.key(self._counters_key))
            require(row is not None, D.REFUSED_PREDECESSOR)
            snapshot = COUNTERS.decode(row.value)
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        vector = [dict(shard=self.shard_id, lineage_id=self.binding['lineage_id'], seq=snapshot['clock_seq'], served=snapshot['served'])]
        payload = dict(source_vector_digest=T.payload_hash(vector))
        q = T.q_key('aggregate', snapshot['clock_seq'])
        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            current = r.decoded(self._counters_key, COUNTERS)
            old = r.decoded('aggregate', AGGREGATE)
            quota = r.decoded(self._quota_key, QUOTA)
            require(current is not None and current == snapshot, D.REFUSED_PREDECESSOR)
            require(current['served'] == current['completed'] + current['abandoned'] + current['outstanding'],
                    message='ACCOUNTING_MISMATCH aggregate')
            require(quota is not None and quota['shard'] == self.shard_id and quota['install_ack'], D.REFUSED_RECEIPT)
            previous = None if r.get('aggregate-vector') is None else cbor.decode(r.get('aggregate-vector').value)
            if old is not None:
                require(previous is not None and len(previous) == 1 and previous[0]['shard'] == self.shard_id
                        and previous[0]['lineage_id'] == self.binding['lineage_id']
                        and ids.cid(cbor.encode(previous)) == old['source_vector_cid']
                        and T.payload_hash(previous) == old['source_vector_digest'], D.REFUSED_RECEIPT)
                require(vector[0]['seq'] >= previous[0]['seq'] and vector[0]['served'] >= previous[0]['served']
                        and current['served'] >= old['served'], D.REFUSED_PREDECESSOR)
            tx.row(self._counters_key, r.get(self._counters_key)).row('aggregate', r.get('aggregate'))
            tx.row(self._quota_key, r.get(self._quota_key)).row('aggregate-vector', r.get('aggregate-vector'))
            # [DECISION] Single bounded quorum vector row holds the current CID
            # preimage; no per-tick clock history or second clock writer.
            tx.put('aggregate-vector', cbor.encode(vector))
            tx.put('aggregate', AGGREGATE.encode(dict(v=1, term=1 if old is None else old['term']+1,
                clock_seq=current['clock_seq'], source_vector_cid=ids.cid(cbor.encode(vector)),
                source_vector_digest=T.payload_hash(vector), **{k: current[k] for k in ('served', 'completed', 'abandoned', 'outstanding')})))
            tx.charge_replay(self._aggregate_replay_scope, r.get(self._aggregate_replay_key),
                live_window=self.ro['replay_window_keys'], source_lineage=self.binding['lineage_id'])
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx
        return self._commit(q, payload, [self._counters_key, 'aggregate', 'aggregate-vector', self._quota_key, self._aggregate_replay_key], build)

    def settle(self, pid, inc, rid):
        """R0-compatible seam: settle only this grants-local fence/incarnation."""
        cpu=self.ro['v']==2 and self.cpu_execution is not None
        native=self.ro['v']==2 and self.native_execution is not None
        if self.ro['v'] != 1 and not (cpu or native):
            return T.Outcome(D.UNSUPPORTED_VERSION, detail='v2 settlement source/CAS unavailable')
        try:
            require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64
                    and ids.is_hex32(rid), D.REFUSED_BINDING)
            S.component(pid)
        except (DynError, ValueError) as exc:
            return T.Outcome(D.REFUSED_BINDING, detail=str(exc))
        fk, ak = S.rest('fence', pid, inc), S.rest('abandon', pid, inc)
        done = S.rest('abandon-complete', rid)
        # Two-range cap plus exact per-range fit: settle one range per chunk.
        for chunk in range(self.ro['max_outstanding_ranges'] + 1):
            ck = S.rest('abandon', pid, inc, rid, chunk)
            q = T.q_key('abandon', pid, inc, rid, chunk)
            payload = dict(participant_id=pid, incarnation=inc, fence_id=rid, chunk=chunk)
            pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
            ix = S.rest('replay', 'index', self.scope(pid, inc))
            def build(r):
                tx = self._base(r)
                fence = r.decoded(fk, M.FENCE_RECORD)
                require(fence is not None and (fence['participant_id'], fence['incarnation'], fence['revoke_id']) ==
                        (pid, inc, rid), D.REFUSED_STATE, 'matching grants-local fence required')
                tx.row(fk, r.get(fk))
                if cpu:
                    from mesh.data.cpu_settlement import conjoin
                    conjoin(self,tx,r,pid,inc,rid,fence)
                elif native:
                    from mesh.data.native_settlement import conjoin
                    conjoin(self,tx,r,pid,inc,rid,fence)
                c = self._accounting(tx, r)
                _, pidx = self._index(r, pid)
                _, iidx = self._index(r, pid, inc)
                summary = None if r.get(ak) is None else cbor.decode(r.get(ak).value)
                if chunk == 0:
                    require(summary is None, D.REFUSED_RECEIPT)
                    tx.absent(ak)
                else:
                    require(summary is not None and summary['cursor'] == chunk and summary['fence_id'] == rid, D.REFUSED_RECEIPT)
                    tx.row(ak, r.get(ak))
                tx.absent(ck).absent(done)
                own = self._own_ranges(r, pid, inc)
                require(iidx['active_count'] == len(own), message='ACCOUNTING_MISMATCH abandon index')
                selected = own[:1]
                n, released, young_n, young_count = 0, 0, 0, 0
                sched_row = r.get(self._canon_sched_key) if self._canon_mode else None
                if sched_row is not None:
                    new_sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                else:
                    new_sched, prev_sched_chunks = None, 0
                for key, row, grant in selected:
                    completed, completed_parts, settled_set = self._evidence(
                        tx, r.revision, grant, count_parts=True, return_settled_set=True
                    )
                    require(completed + grant['remaining_tokens'] == grant['token_count']
                            and grant['reserved_completion_slots'] == 2*(grant['part_count']-completed_parts),
                            message='ACCOUNTING_MISMATCH abandonment evidence')
                    n += grant['remaining_tokens']
                    released += grant['reserved_completion_slots']
                    young_n += grant['remaining_tokens'] if grant['charged_young'] else 0
                    young_count += int(grant['charged_young'])
                    tx.row(key, row).delete(key)
                    if self._canon_mode and new_sched is not None:
                        new_sched = reclaim_canon_parts(
                            new_sched,
                            grant,
                            settled_set,
                            owner_pid=pid,
                            reclaimed_at_ms=self.clock(),
                            max_reclaim_queue=self._max_reclaim_queue,
                        )
                if self._canon_mode and sched_row is not None and selected:
                    self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
                index = r.decoded(ix, S.REPLAY_INDEX)
                if index is None:
                    require(not selected, message='ACCOUNTING_MISMATCH missing replay reservations')
                    self._replay(tx, r, pid, inc, slots=1)
                else:
                    require(index['reserved_slots'] >= released, message='ACCOUNTING_MISMATCH negative reserved slots')
                    require(index['occupancy'] + index['reserved_slots'] - released + 1 <= index['live_window'], D.REFUSED_LIMIT)
                    tx.row(ix, r.get(ix)).put(ix, S.REPLAY_INDEX.encode(dict(index, term=index['term']+1,
                          reserved_slots=index['reserved_slots']-released, occupancy=index['occupancy']+1)))
                self._update_index(tx, r, pk, pidx, -len(selected), -young_count)
                self._update_index(tx, r, ik, iidx, -len(selected), -young_count)
                c.update(abandoned=c['abandoned']+n, outstanding=c['outstanding']-n,
                         young_outstanding=c['young_outstanding']-young_n,
                         active_range_counts=c['active_range_counts']-len(selected))
                deleted = [x['range_id'] for _, _, x in selected]
                self._counter_write(tx, c, r)
                chunk_value = dict(v=1, participant_id=pid, incarnation=inc, fence_id=rid, chunk=chunk,
                    range_ids=deleted, tokens_settled=n, cursor=chunk+1, outstanding_after=c['outstanding'], term=chunk+1)
                # A5-06: DONE is a distinct, guarded EMPTY sweep. Deleting the
                # last range is not yet the grants projection's terminal ack.
                finished = not own
                tx.put(ck, cbor.encode(chunk_value))
                tx.put(ak, cbor.encode(dict(v=1, participant_id=pid, incarnation=inc, fence_id=rid,
                    cursor=chunk+1, term=chunk+1, result='DONE' if finished else 'PENDING')))
                if finished:
                    rows, _ = self.store.range_prefix(self.p.key(S.rest('abandon', pid, inc, rid))+'/', revision=r.revision)
                    chunks = sorted([cbor.decode(x.value) for x in rows]+[chunk_value], key=lambda x: x['chunk'])
                    require([x['chunk'] for x in chunks] == list(range(chunk+1)), D.REFUSED_RECEIPT)
                    for row in rows:
                        tx.row(self.p.suffix_of(row.key), row)
                    tx.put(done, ABANDON_COMPLETE.encode(dict(v=1, participant_id=pid, incarnation=inc, fence_id=rid,
                        revoke_id=rid, outstanding=0, cursor=chunk+1, term=1,
                        abandon_receipt_digest=T.payload_hash(chunks),
                        settled_ranges_cid=ids.cid(cbor.encode([x for ch in chunks for x in ch['range_ids']])))))
                # [DECISION] The sealed ppm allowance is checked against served
                # tokens. A breach commits a separate local policy action; no
                # reset/refund, and admitted older incarnations remain live.
                action = None if r.get('budget-action') is None else cbor.decode(r.get('budget-action').value)
                if n and self._budget_breached(c):
                    delay = 60_000 if action is None else min(900_000, 2*action['delay_ms'])
                    tx.row('budget-action', r.get('budget-action')).put('budget-action', cbor.encode(
                        dict(v=1, term=1 if action is None else action['term']+1, alarm='ABANDONMENT_BUDGET',
                             delay_ms=delay, abandoned=c['abandoned'], declared_unix_ms=self.clock())))
                elif action and not self._budget_breached(c):
                    tx.row('budget-action', r.get('budget-action')).delete('budget-action')
                tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
                return tx
            extra=[]
            if cpu:
                from mesh.data.cpu_settlement import keys
                extra=keys(pid,inc,rid)
            elif native:
                from mesh.data.native_settlement import keys
                extra=keys(pid,inc,rid)
            settle_keys = [fk, ak, ck, done, pk, ik, ix, self._counters_key, 'budget-action',
                           S.rest('request-index', pid, inc), *extra]
            if self._canon_mode:
                settle_keys.append(self._canon_sched_key)
            out = self._commit(q, payload, settle_keys, build)
            if not out.ok:
                return out
            proof, _ = self.store.get(self.p.key(done))
            if proof is not None:
                return out
        return T.Outcome(D.REFUSED_LIMIT, detail='abandon chunks exceeded sealed range cap')

    def _uncompleted_tile_intervals(self, grant: dict, settled_set: set[int]) -> list[dict]:
        """Convert uncompleted part indices of a tile-mode grant into contiguous visit_interval entries."""
        all_parts = self.manifest.parts(grant['visit_interval'])
        remaining_indices = [i for i in range(len(all_parts)) if i not in settled_set]
        if not remaining_indices:
            return []
        runs: list[list[dict]] = []
        cur: list[dict] = []
        prev_idx = None
        for idx in remaining_indices:
            if prev_idx is not None and idx != prev_idx + 1:
                runs.append(cur)
                cur = []
            cur.append(all_parts[idx])
            prev_idx = idx
        if cur:
            runs.append(cur)
        out: list[dict] = []
        for run in runs:
            first_p = run[0]
            last_p = run[-1]
            t_start = int(first_p['tile_index'])
            t_end = int(last_p['tile_index']) + 1
            s_part = int(first_p['tile_part'])
            e_part = int(last_p['tile_part']) + 1
            interval: dict = {'tile_start': t_start, 'tile_end': t_end}
            last_tile_parts = int(self.manifest.tile(t_end - 1)['part_count'])
            if s_part != 0 or e_part != last_tile_parts:
                interval['start_part'] = s_part
                interval['end_part'] = e_part
            out.append({
                'visit_interval': interval,
                'part_count': len(run),
                'tokens': sum(int(p['tokens']) for p in run),
            })
        return out

    @staticmethod
    def _is_permanent_reclaim(reason: str, epoch: int) -> bool:
        """True when a learner-reclaimed row permanently closes ``(pid, inc)``."""
        return int(epoch) <= 0 or str(reason).startswith(('revoked', 'fenced', 'incarnation_superseded'))

    def reclaim_departed_learner(
        self,
        pid: str,
        inc: int,
        *,
        reason: str = 'session_ended',
        session_epoch: int | None = None,
    ) -> T.Outcome:
        """Atomically reclaim all uncompleted ranges of a departed two-tier learner.

        Records ``reclaimed_session_epoch`` so old proofs from the departed session remain refused,
        while allowing the same incarnation to open a new session (higher ``session_epoch``) after
        a non-revocation session lapse (Item 5 / N6). When the same incarnation later departs again
        or is permanently superseded/revoked/fenced, any grants acquired after the prior session-lapse
        reclaim are still reclaimed and ``learner-reclaimed`` is updated with a monotonic ``reclaim_gen``.
        """
        from mesh.control import learner_tier as _LT
        if not _LT.is_enabled(self.ro):
            return T.Outcome(D.REFUSED_POLICY, detail='learner_tier not enabled')
        try:
            require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64, D.REFUSED_BINDING)
            S.component(pid)
        except (DynError, ValueError) as exc:
            return T.Outcome(D.REFUSED_BINDING, detail=str(exc))

        target_epoch = int(session_epoch or 0)
        if target_epoch <= 0 and self.learner_verifier is not None:
            ptr = self.learner_verifier.admission_store.read_session_pointer(pid)
            if ptr is not None and int(ptr['incarnation']) == int(inc):
                target_epoch = int(ptr['session_epoch'])

        req_permanent = self._is_permanent_reclaim(reason, target_epoch)
        if req_permanent:
            target_epoch = 0

        rec_key = S.rest('learner-reclaimed', pid, inc)
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
        existing_rec_row = self.store.get(self.p.key(rec_key))[0]
        existing_iidx_row = self.store.get(self.p.key(ik))[0]
        ex_active = 0
        if existing_iidx_row is not None:
            try:
                ex_active = int(cbor.decode(existing_iidx_row.value).get('active_count', 0))
            except Exception:
                ex_active = 1
        ex_gen = 0
        if existing_rec_row is not None:
            try:
                ex_doc = cbor.decode(existing_rec_row.value)
                ex_epoch = int(ex_doc.get('reclaimed_session_epoch', 0))
                ex_reason = str(ex_doc.get('reason', ''))
                ex_gen = int(ex_doc.get('reclaim_gen', 0))
            except Exception:
                ex_epoch = 0
                ex_reason = ''
                ex_gen = 0
            ex_permanent = self._is_permanent_reclaim(ex_reason, ex_epoch)
            if ex_active == 0 and (ex_permanent or (not req_permanent and ex_epoch >= target_epoch)):
                self._learner_ranges_by_subject.pop((str(pid), int(inc)), None)
                return T.Outcome(D.OK)

        next_gen = ex_gen + 1
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        for chunk in range(self.ro['max_outstanding_ranges'] + 1):
            q = T.q_key('lt-reclaim', pid, inc, 'perm' if req_permanent else target_epoch, next_gen, chunk)
            payload = dict(
                participant_id=pid,
                incarnation=inc,
                reason=str(reason),
                session_epoch=target_epoch,
                reclaim_gen=next_gen,
                chunk=chunk,
            )

            def build(r):
                tx = self._base(r)
                cur_rec_row = r.get(rec_key)
                own = self._own_ranges(r, pid, inc)
                cur_ep = 0
                cur_gen = 0
                cur_permanent = False
                if cur_rec_row is not None:
                    cur_doc = cbor.decode(cur_rec_row.value)
                    cur_ep = int(cur_doc.get('reclaimed_session_epoch', 0))
                    cur_reason = str(cur_doc.get('reason', ''))
                    cur_gen = int(cur_doc.get('reclaim_gen', 0))
                    cur_permanent = self._is_permanent_reclaim(cur_reason, cur_ep)
                    if not own and (cur_permanent or (not req_permanent and cur_ep >= target_epoch)):
                        tx.row(rec_key, cur_rec_row)
                        tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
                        return tx
                c = self._accounting(tx, r)
                _, pidx = self._index(r, pid)
                _, iidx = self._index(r, pid, inc)
                require(iidx['active_count'] == len(own), message='ACCOUNTING_MISMATCH lt-reclaim index')
                selected = own[:1]
                n, released, young_n, young_count = 0, 0, 0, 0
                sched_row = r.get(self._canon_sched_key) if self._canon_mode else None
                new_sched, prev_sched_chunks = (
                    self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                    if sched_row is not None else (None, 0)
                )
                reclaim_row = None if self._canon_mode else r.get('reclaim-queue')
                reclaim_items = (
                    list(cbor.decode(reclaim_row.value).get('items', ()))
                    if (not self._canon_mode and reclaim_row is not None) else []
                )
                for key, row, grant in selected:
                    completed, completed_parts, settled_set = self._evidence(
                        tx, r.revision, grant, count_parts=True, return_settled_set=True
                    )
                    require(
                        completed + grant['remaining_tokens'] == grant['token_count']
                        and grant['reserved_completion_slots'] == 2 * (grant['part_count'] - completed_parts),
                        message='ACCOUNTING_MISMATCH lt-reclaim evidence',
                    )
                    n += grant['remaining_tokens']
                    released += grant['reserved_completion_slots']
                    young_n += grant['remaining_tokens'] if grant['charged_young'] else 0
                    young_count += int(grant['charged_young'])
                    tx.row(key, row).delete(key)
                    if self._canon_mode and new_sched is not None:
                        new_sched = reclaim_canon_parts(
                            new_sched, grant, settled_set, owner_pid=pid, reclaimed_at_ms=self.clock()
                        )
                    elif not self._canon_mode:
                        reclaim_items.extend(self._uncompleted_tile_intervals(grant, settled_set))
                if self._canon_mode and sched_row is not None and selected:
                    self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
                elif not self._canon_mode and selected:
                    tx.row('reclaim-queue', reclaim_row)
                    if reclaim_items:
                        tx.put('reclaim-queue', cbor.encode({'v': 1, 'items': reclaim_items}))
                index = r.decoded(ix, S.REPLAY_INDEX)
                if index is not None and released:
                    require(index['reserved_slots'] >= released, message='ACCOUNTING_MISMATCH negative reserved slots')
                    tx.row(ix, r.get(ix)).put(
                        ix,
                        S.REPLAY_INDEX.encode(
                            dict(index, term=index['term'] + 1, reserved_slots=index['reserved_slots'] - released)
                        ),
                    )
                if selected:
                    self._update_index(tx, r, pk, pidx, -len(selected), -young_count)
                    self._update_index(tx, r, ik, iidx, -len(selected), -young_count)
                    c.update(
                        abandoned=c['abandoned'] + n,
                        outstanding=c['outstanding'] - n,
                        young_outstanding=c['young_outstanding'] - young_n,
                        active_range_counts=c['active_range_counts'] - len(selected),
                    )
                    self._counter_write(tx, c, r)
                if len(own) <= len(selected):
                    if req_permanent:
                        new_epoch = 0
                    elif cur_rec_row is not None and not cur_permanent and target_epoch <= cur_ep and selected:
                        new_epoch = cur_ep + 1
                    else:
                        new_epoch = target_epoch
                    rec_doc = {
                        'v': 1,
                        'participant_id': pid,
                        'incarnation': int(inc),
                        'reason': str(reason),
                        'reclaimed_session_epoch': new_epoch,
                        'reclaim_gen': max(next_gen, cur_gen + 1),
                        'reclaimed_unix_ms': int(self.clock()),
                    }
                    req_index_row = r.get(S.rest('request-index', pid, inc))
                    if req_index_row is not None:
                        # Requests up to here were answered before this reclaim; none of their
                        # grants is live any more (see _request_predates_reclaim).
                        rec_doc['reclaimed_request_seq'] = int(cbor.decode(req_index_row.value)['sequence'])
                    if cur_rec_row is None:
                        tx.absent(rec_key).put(rec_key, cbor.encode(rec_doc))
                    else:
                        tx.row(rec_key, cur_rec_row).put(rec_key, cbor.encode(rec_doc))
                tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
                return tx

            r_keys = [rec_key, pk, ik, ix, self._counters_key, S.rest('request-index', pid, inc)]
            r_keys.append(self._canon_sched_key if self._canon_mode else 'reclaim-queue')
            wlock = getattr(self, '_writer_lock', None)
            if wlock is not None:
                with wlock:
                    out = self._commit(q, payload, r_keys, build)
            else:
                out = self._commit(q, payload, r_keys, build)
            if not out.ok:
                return out
            check_row = self.store.get(self.p.key(rec_key))[0]
            check_iidx = self.store.get(self.p.key(ik))[0]
            c_active = 0
            if check_iidx is not None:
                try:
                    c_active = int(cbor.decode(check_iidx.value).get('active_count', 0))
                except Exception:
                    c_active = 1
            if check_row is not None and c_active == 0:
                try:
                    c_doc = cbor.decode(check_row.value)
                    c_ep = int(c_doc.get('reclaimed_session_epoch', 0))
                    c_reason = str(c_doc.get('reason', ''))
                    c_gen = int(c_doc.get('reclaim_gen', 0))
                except Exception:
                    c_ep = 0
                    c_reason = ''
                    c_gen = 0
                c_permanent = self._is_permanent_reclaim(c_reason, c_ep)
                if c_permanent or (not req_permanent and c_ep >= target_epoch and c_gen >= next_gen):
                    self._learner_ranges_by_subject.pop((str(pid), int(inc)), None)
                    return out
        return T.Outcome(D.REFUSED_LIMIT, detail='lt-reclaim exceeded outstanding range bound')

    def _seed_learner_range_index(self) -> None:
        if self._learner_ranges_seeded:
            return
        rows, _ = self.store.range_prefix(self.p.key('range/'))
        for row in rows:
            try:
                grant = RANGE.decode(row.value)
            except Exception:
                continue
            if not self._owns_participant(str(grant['participant_id'])):
                continue
            self._learner_ranges_by_subject.setdefault(
                (str(grant['participant_id']), int(grant['incarnation'])), set()
            ).add(str(grant['range_id']))
            self._note_range_issued(str(grant['participant_id']), int(grant['incarnation']), str(grant['range_id']))
        self._learner_ranges_seeded = True

    def reclaim_expired_range(self, pid: str, inc: int, rid: str, *, reason: str = 'grant_age_expired') -> T.Outcome:
        """Atomically reclaim ONE age-expired range held by a live learner without fencing the learner."""
        from mesh.control import learner_tier as _LT, open_admission as _OA
        if not (_LT.is_enabled(self.ro) or _OA.is_enabled(self.ro)):
            return T.Outcome(D.REFUSED_POLICY, detail='age-based live reclaim requires dynamic fleet')
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        rkey = S.rest('range', rid)
        q = T.q_key('age-reclaim', rid)
        payload = dict(participant_id=pid, incarnation=inc, range_id=rid, reason=str(reason))

        def build(r):
            tx = self._base(r)
            c = self._accounting(tx, r)
            row = r.get(rkey)
            if row is None:
                tx.absent(rkey)
                tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
                return tx
            grant = RANGE.decode(row.value)
            require(grant['state'] == 'OUTSTANDING', D.REFUSED_STATE)
            require((grant['participant_id'], grant['incarnation']) == (pid, inc), D.REFUSED_AUTH)
            _, pidx = self._index(r, pid)
            _, iidx = self._index(r, pid, inc)
            completed, completed_parts, settled_set = self._evidence(
                tx, r.revision, grant, count_parts=True, return_settled_set=True
            )
            require(
                completed + grant['remaining_tokens'] == grant['token_count']
                and grant['reserved_completion_slots'] == 2 * (grant['part_count'] - completed_parts),
                message='ACCOUNTING_MISMATCH age-reclaim evidence',
            )
            n = int(grant['remaining_tokens'])
            released = int(grant['reserved_completion_slots'])
            young_n = n if grant['charged_young'] else 0
            young_count = int(grant['charged_young'])
            tx.row(rkey, row).delete(rkey)
            sched_row = r.get(self._canon_sched_key) if self._canon_mode else None
            if self._canon_mode and sched_row is not None:
                new_sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
                # owner_pid='' so reclaimed blocks from an expired live hoarder are immediately eligible for others.
                new_sched = reclaim_canon_parts(
                    new_sched, grant, settled_set, owner_pid='', reclaimed_at_ms=0
                )
                self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
            elif not self._canon_mode:
                reclaim_row = r.get('reclaim-queue')
                reclaim_items = (
                    list(cbor.decode(reclaim_row.value).get('items', ()))
                    if reclaim_row is not None else []
                )
                reclaim_items.extend(self._uncompleted_tile_intervals(grant, settled_set))
                tx.row('reclaim-queue', reclaim_row)
                if reclaim_items:
                    tx.put('reclaim-queue', cbor.encode({'v': 1, 'items': reclaim_items}))
            index = r.decoded(ix, S.REPLAY_INDEX)
            if index is not None:
                tx.row(ix, r.get(ix))
                index = dict(
                    index,
                    reserved_slots=max(0, index['reserved_slots'] - released),
                    term=index['term'] + 1,
                )
                tx.put(ix, S.REPLAY_INDEX.encode(index))
            self._update_index(tx, r, pk, pidx, -1, -young_count)
            self._update_index(tx, r, ik, iidx, -1, -young_count)
            c.update(
                abandoned=c['abandoned'] + n,
                outstanding=c['outstanding'] - n,
                young_outstanding=c['young_outstanding'] - young_n,
                active_range_counts=c['active_range_counts'] - 1,
            )
            self._counter_write(tx, c, r)
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx

        r_keys = [rkey, pk, ik, ix, self._counters_key, self._canon_sched_key if self._canon_mode else 'reclaim-queue']
        wlock = getattr(self, '_writer_lock', None)
        if wlock is not None:
            with wlock:
                out = self._commit(q, payload, r_keys, build)
        else:
            out = self._commit(q, payload, r_keys, build)
        if out.ok:
            self._forget_range_issued(rid)
            tracked = self._learner_ranges_by_subject.get((str(pid), int(inc)))
            if tracked is not None:
                tracked.discard(str(rid))
                if not tracked:
                    self._learner_ranges_by_subject.pop((str(pid), int(inc)), None)
        return out

    def _reclaim_tick_limits(self, max_per_tick, max_budget_s) -> tuple[int, float]:
        """Per-tick reclaim bounds: explicit arguments, else the sealed grant runtime parameters."""
        from mesh.control import canon_corpus_policy as _CCP
        cfg = _CCP.grant_runtime_config(self.ro)
        return (int(cfg['reclaim_max_per_tick']) if max_per_tick is None else int(max_per_tick),
                float(cfg['reclaim_budget_ms']) / 1000.0 if max_budget_s is None else float(max_budget_s))

    def reclaim_stale_live_ranges(self, *, max_per_tick: int | None = None, max_budget_s: float | None = None) -> list[str]:
        """Reclaim outstanding ranges held past grant_max_age_ms by live learners (anti-hoarding)."""
        from mesh.control import learner_tier as _LT, open_admission as _OA
        if not (_LT.is_enabled(self.ro) or _OA.is_enabled(self.ro)):
            return []
        max_per_tick, max_budget_s = self._reclaim_tick_limits(max_per_tick, max_budget_s)
        self._seed_learner_range_index()
        issued_map = getattr(self, '_range_issued_at_ms', None)
        if not issued_map:
            return []
        now = int(self.clock())
        max_age = self.grant_max_age_ms()
        limit = max(1, int(max_per_tick))
        tick_deadline = monotonic() + float(max_budget_s) if max_budget_s and max_budget_s > 0 else None
        reclaimed_rids: list[str] = []
        for rid, (pid, inc, issued_ms) in list(issued_map.items()):
            if len(reclaimed_rids) >= limit:
                break
            if tick_deadline is not None and monotonic() >= tick_deadline:
                break
            if now - int(issued_ms) < max_age:
                continue
            out = self.reclaim_expired_range(pid, inc, rid)
            if out.ok:
                reclaimed_rids.append(rid)
        return reclaimed_rids

    def reclaim_departed_learners(self, *, max_per_tick: int | None = None, max_budget_s: float | None = None) -> list[tuple[str, int]]:
        """Reclaim active ranges owned by departed, revoked, fenced, superseded, or relay-restart-lost tier learners.

        Uses the per-learner active range index (seeded once; no O(ranges) prefix scan per tick).
        When the verifier's watch cache is running and healthy, reads session pointers, revocations,
        fences, and relay vouches from the in-memory watch cache (0 etcd RPCs) and performs only an
        incremental ``departed/`` delta read. Bounds reclaims to ``max_per_tick`` AND ``max_budget_s``
        per tick with a round-robin cursor so post-failover departure bursts cannot starve active grants.
        """
        from mesh.control import learner_tier as _LT
        if self.learner_verifier is None or not _LT.is_enabled(self.ro):
            return []
        max_per_tick, max_budget_s = self._reclaim_tick_limits(max_per_tick, max_budget_s)
        self._seed_learner_range_index()
        if not self._learner_ranges_by_subject:
            return []
        adm = self.learner_verifier.admission_store
        pol = _LT.optional(self.ro) or {}
        lease_ms = int(pol.get('session_lease_ms', _LT.DEFAULT_SESSION_LEASE_MS))
        now = int(self.clock())
        limit = max(1, int(max_per_tick))
        tick_deadline = monotonic() + float(max_budget_s) if max_budget_s and max_budget_s > 0 else None

        _prev_op = self.store.set_op('reclaim') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
        _tr0 = monotonic() if _GP.ENABLED else 0.0
        vcache = getattr(self.learner_verifier, '_cache', None)
        use_vcache = (
            vcache is not None
            and bool(getattr(vcache, '_started', False) or getattr(self.learner_verifier, '_cache_started', False))
            and bool(vcache._all_watches_healthy())
        )
        verified_vouch_cache = getattr(self, '_verified_vouch_cache', None)
        if verified_vouch_cache is None:
            verified_vouch_cache = {}
            self._verified_vouch_cache = verified_vouch_cache

        def _verify_vouch_cached(raw_val: bytes) -> dict | None:
            if raw_val in verified_vouch_cache:
                return verified_vouch_cache[raw_val]
            try:
                parsed = _LT.verify_relay_vouch(
                    raw_val, run_object=self.ro, active_relays=None, check_expiry=False
                )
            except DynError:
                parsed = None
            if len(verified_vouch_cache) > 256:
                verified_vouch_cache.clear()
            verified_vouch_cache[raw_val] = parsed
            return parsed

        sessions_by_pid: dict[str, dict] = {}
        revoked_min_inc: dict[str, int] = {}
        fenced_pairs: set[tuple[str, int]] = set()
        departed_by_pi: dict[tuple[str, int], dict] = {}
        vouch_present: set[bytes] = set()
        verified_vouches: dict[bytes, dict | None] = {}

        if use_vcache:
            with vcache._lock:
                sessions_by_pid = dict(vcache._sessions)
                revoked_min_inc = dict(vcache._revoked)
                fenced_pairs = set(vcache._fenced)
                raw_vouches = {bytes(k): bytes(v[0]) for k, v in vcache._vouches.items() if int(v[1]) > 0}
                has_departed_watch = hasattr(vcache, '_departed')
                if has_departed_watch:
                    departed_by_pi = dict(vcache._departed)
            for rpeer_b, raw_val in raw_vouches.items():
                vouch_present.add(rpeer_b)
                verified_vouches[rpeer_b] = _verify_vouch_cached(raw_val)
            if not has_departed_watch:
                dep_pfx = adm.departed_prefix()
                dep_cache = getattr(self, '_departed_cache', None)
                if dep_cache is None:
                    dep_cache = {}
                    self._departed_cache = dep_cache
                dep_rev = int(getattr(self, '_departed_rev', 0))
                try:
                    if dep_rev > 0:
                        try:
                            dep_rows, new_rev = adm.store.range_prefix(dep_pfx, min_mod_revision=dep_rev + 1)
                        except TypeError:
                            dep_rows, new_rev = adm.store.range_prefix(dep_pfx)
                            dep_cache.clear()
                        except Compacted:
                            dep_rows, new_rev = adm.store.range_prefix(dep_pfx)
                            dep_cache.clear()
                    else:
                        dep_rows, new_rev = adm.store.range_prefix(dep_pfx)
                    self._departed_rev = int(new_rev)
                except DynError:
                    raise
                except (StoreUnavailable, StoreError) as exc:
                    raise DynError(D.RETRY_UNAVAILABLE, f'control store departed read failed: {exc}') from None
                for row in dep_rows:
                    if row.key.startswith(dep_pfx):
                        parts = row.key[len(dep_pfx):].split('/')
                        if len(parts) == 2 and parts[1].isdigit():
                            dpid, dinc = parts[0], int(parts[1])
                            try:
                                doc = _LT._decode_cbor(row.value, max_size=4096, status=D.REFUSED_STATE)
                                dep_cache[(dpid, dinc)] = (
                                    doc if isinstance(doc, dict) else {'v': 1, 'participant_id': dpid, 'incarnation': dinc}
                                )
                            except DynError:
                                dep_cache[(dpid, dinc)] = {'v': 1, 'participant_id': dpid, 'incarnation': dinc}
                departed_by_pi = dep_cache
        else:
            # Fallback when watch cache is not running/healthy: 5 constant-count prefix reads.
            try:
                sess_pfx = adm.session_prefix()
                rev_pfx = adm.revoke_prefix()
                fence_pfx = adm.fence_prefix()
                dep_pfx = adm.departed_prefix()
                vouch_pfx = adm.vouch_prefix()
                sess_rows, _ = adm.store.range_prefix(sess_pfx)
                rev_rows, _ = adm.store.range_prefix(rev_pfx)
                fence_rows, _ = adm.store.range_prefix(fence_pfx)
                dep_rows, _ = adm.store.range_prefix(dep_pfx)
                vouch_rows, _ = adm.store.range_prefix(vouch_pfx)
            except DynError:
                raise
            except (StoreUnavailable, StoreError) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f'control store batch read failed: {exc}') from None

            for row in sess_rows:
                if row.key.startswith(sess_pfx):
                    spid = row.key[len(sess_pfx):]
                    try:
                        sessions_by_pid[spid] = adm._decode_session_pointer(row.value, participant_id=spid)
                    except DynError:
                        pass

            for row in rev_rows:
                if row.key.startswith(rev_pfx):
                    rpid = row.key[len(rev_pfx):]
                    try:
                        rev_doc = _LT._verify_revoke(row.value, run_object=adm.ro, participant_id=rpid)
                        revoked_min_inc[rpid] = int(rev_doc['min_incarnation'])
                    except DynError:
                        revoked_min_inc[rpid] = 1  # fail closed on corrupt revocation row

            for row in fence_rows:
                if row.key.startswith(fence_pfx):
                    parts = row.key[len(fence_pfx):].split('/')
                    if len(parts) == 2 and parts[1].isdigit():
                        fenced_pairs.add((parts[0], int(parts[1])))

            for row in dep_rows:
                if row.key.startswith(dep_pfx):
                    parts = row.key[len(dep_pfx):].split('/')
                    if len(parts) == 2 and parts[1].isdigit():
                        dpid, dinc = parts[0], int(parts[1])
                        try:
                            doc = _LT._decode_cbor(row.value, max_size=4096, status=D.REFUSED_STATE)
                            departed_by_pi[(dpid, dinc)] = (
                                doc if isinstance(doc, dict) else {'v': 1, 'participant_id': dpid, 'incarnation': dinc}
                            )
                        except DynError:
                            departed_by_pi[(dpid, dinc)] = {'v': 1, 'participant_id': dpid, 'incarnation': dinc}

            for row in vouch_rows:
                if row.key.startswith(vouch_pfx):
                    hex_peer = row.key[len(vouch_pfx):]
                    try:
                        rpeer_b = bytes.fromhex(hex_peer)
                    except ValueError:
                        continue
                    vouch_present.add(rpeer_b)
                    verified_vouches[rpeer_b] = _verify_vouch_cached(bytes(row.value))

        # Round-robin order across subjects so bounded per-tick reclaim never starves tail subjects.
        all_subjects = sorted(self._learner_ranges_by_subject)
        cursor = getattr(self, '_reclaim_cursor', None)
        if cursor is not None and all_subjects:
            ordered = [s for s in all_subjects if s > cursor] + [s for s in all_subjects if s <= cursor]
        else:
            ordered = all_subjects

        reclaimed: list[tuple[str, int]] = []
        for pid, inc in ordered:
            if len(reclaimed) >= limit:
                break
            if reclaimed and tick_deadline is not None and monotonic() >= tick_deadline:
                break
            reason: str | None = None
            ptr = sessions_by_pid.get(pid)
            target_epoch = int(ptr['session_epoch']) if (ptr is not None and int(ptr['incarnation']) == inc) else 0
            min_rev_inc = revoked_min_inc.get(pid)
            if min_rev_inc is not None and int(inc) >= min_rev_inc:
                reason = f'revoked_or_fenced:{D.REVOKED.name}'
            elif (pid, int(inc)) in fenced_pairs:
                reason = f'revoked_or_fenced:{D.REFUSED_AUTH.name}'
            if reason is None and ptr is not None and int(ptr['incarnation']) > inc:
                reason = 'incarnation_superseded'
            if reason is None:
                dep = departed_by_pi.get((pid, int(inc)))
                if dep is not None:
                    dep_epoch = int(dep.get('session_epoch', 0))
                    dep_relay = dep.get('relay_peer_id')
                    # Decide departure from the fleet-wide session pointer (N6):
                    # ignore stale departure markers if the learner already opened a newer live session.
                    if ptr is None:
                        reason = 'session_departed'
                        if dep_epoch > 0:
                            target_epoch = dep_epoch
                    elif dep_epoch > 0:
                        if int(ptr['session_epoch']) <= dep_epoch and int(ptr['incarnation']) == inc:
                            reason = 'session_departed'
                            target_epoch = dep_epoch
                    elif not dep_relay or ptr['relay_peer_id'] == bytes(dep_relay):
                        reason = 'session_departed'
            if reason is None and ptr is not None and int(ptr['incarnation']) == inc:
                rpeer = bytes(ptr['relay_peer_id'])
                if rpeer not in vouch_present:
                    if now >= int(ptr['opened_unix_ms']) + lease_ms:
                        reason = 'relay_vouch_expired'
                else:
                    vouch = verified_vouches.get(rpeer)
                    if vouch is None or int(vouch['expires_unix_ms']) < now:
                        reason = 'relay_vouch_expired'
                    else:
                        ptr_lease = int(ptr.get('relay_lease_id', 0))
                        v_lease = int(vouch['relay_lease_id'])
                        if ptr_lease > 0 and v_lease > 0 and v_lease != ptr_lease:
                            first_seen = self._relay_lease_first_seen_ms.setdefault((rpeer, v_lease), now)
                            if now >= first_seen + lease_ms:
                                reason = 'relay_restart_session_lost'
            if reason is not None:
                self._reclaim_cursor = (pid, inc)
                out = self.reclaim_departed_learner(pid, inc, reason=reason, session_epoch=target_epoch)
                if out.ok:
                    reclaimed.append((pid, inc))
                    if ptr is not None and int(ptr['incarnation']) == inc:
                        adm.delete_session_pointer_if_match(
                            pid,
                            expected_incarnation=inc,
                            max_session_epoch=(target_epoch if target_epoch > 0 else int(ptr['session_epoch'])),
                        )
        last_reap = getattr(self, '_last_stale_pointer_reap_ms', None)
        if last_reap is None:
            # Avoid O(N) store scan on first tick; subsequent periodic reaps use
            # the in-memory watch/prefix snapshot (0 extra etcd GETs).
            self._last_stale_pointer_reap_ms = now
        elif now - last_reap >= lease_ms:
            self._last_stale_pointer_reap_ms = now
            reaped_ptrs = 0
            reap_cap = min(limit, 4)
            for spid, cur in list(sessions_by_pid.items()):
                if reaped_ptrs >= reap_cap:
                    break
                if tick_deadline is not None and monotonic() >= tick_deadline:
                    break
                try:
                    sinc = int(cur['incarnation'])
                    rpeer = bytes(cur['relay_peer_id'])
                    opened = int(cur.get('opened_unix_ms', 0))
                    sepoch = int(cur.get('session_epoch', 0))
                except (KeyError, TypeError, ValueError):
                    continue
                stale = False
                min_rev = revoked_min_inc.get(spid)
                if (min_rev is not None and sinc >= min_rev) or (spid, sinc) in fenced_pairs:
                    stale = True
                elif rpeer not in vouch_present:
                    if now >= opened + lease_ms:
                        stale = True
                else:
                    vdoc = verified_vouches.get(rpeer)
                    if vdoc is None or int(vdoc['expires_unix_ms']) < now:
                        if now >= opened + lease_ms:
                            stale = True
                    else:
                        ptr_lease = int(cur.get('relay_lease_id', 0))
                        v_lease = int(vdoc['relay_lease_id'])
                        if ptr_lease > 0 and v_lease > 0 and ptr_lease != v_lease and now >= opened + lease_ms:
                            stale = True
                if stale:
                    try:
                        if adm.delete_session_pointer_if_match(
                            spid,
                            expected_incarnation=sinc,
                            max_session_epoch=sepoch,
                        ):
                            reaped_ptrs += 1
                    except Exception:
                        continue
        # Also enforce age-based reclaim for live learners holding grants past grant_max_age_ms.
        if tick_deadline is None or monotonic() < tick_deadline:
            rem_budget = max(0.01, tick_deadline - monotonic()) if tick_deadline is not None else 0.25
            self.reclaim_stale_live_ranges(max_per_tick=limit, max_budget_s=rem_budget)
        if _GP.ENABLED:
            if isinstance(self.store, _GP.ProfilingStoreProxy):
                self.store.set_op(_prev_op)
            _GP.PROFILER.observe('reclaim.scan_ms', (monotonic() - _tr0) * 1000.0)
            if reclaimed:
                _GP.PROFILER.inc('reclaim.learners_reclaimed', len(reclaimed))
        return reclaimed

    def prune_completed_grant_records(self, *, min_schedule_pos: int, max_delete: int = 64) -> int:
        """Delete completed-grant records owned by this shard with ``schedule_pos < min_schedule_pos``.

        One read of the prefix, then transactions of at most 64 deletions each until ``max_delete``
        records are gone (a single transaction when ``max_delete`` <= 64, as before).
        """
        if not getattr(self, '_completed_grant_records', False):
            return 0
        cutoff = max(0, int(min_schedule_pos))
        cap = max(1, int(max_delete))
        rows, _ = self.store.range_prefix(self.p.key(COMPLETED_GRANT_PREFIX))
        all_victims: list[str] = []
        for row in rows:
            if len(all_victims) >= cap:
                break
            try:
                rec = COMPLETED_GRANT_RECORD.decode(row.value)
            except Exception:
                continue
            if int(rec['shard_id']) != int(self.shard_id):
                continue
            if int(rec['schedule_pos']) < cutoff:
                all_victims.append(completed_grant_key(rec['range_id']))
        deleted = 0
        for start in range(0, len(all_victims), 64):
            victim_suffixes = all_victims[start:start + 64]

            def build(r, victim_suffixes=victim_suffixes):
                tx = self._base(r)
                deleted_any = False
                for suf in victim_suffixes:
                    cur = r.get(suf)
                    if cur is not None:
                        tx.row(suf, cur).delete(suf)
                        deleted_any = True
                if not deleted_any:
                    raise _BatchResolvedNoWrite()
                return tx

            wlock = getattr(self, '_writer_lock', None)
            if wlock is not None:
                with wlock:
                    out = self._commit_multi(victim_suffixes, build)
            else:
                out = self._commit_multi(victim_suffixes, build)
            if not out.ok:
                break
            deleted += len(victim_suffixes)
        return deleted

    def _duplicate_secret(self) -> bytes:
        """The run's duplicate-assignment secret: one row in the grants partition, created once.

        Learners cannot read the control store, and no reply carries it. Every authority (any
        shard, any successor) reads the same row, so a window's draw does not change on failover.
        """
        if self._dup_secret_cache is not None:
            return self._dup_secret_cache
        key = self.p.key('dup-secret')
        row, _ = self.store.get(key)
        if row is None:
            import os as _os
            from mesh.control.client import Cmp, Put
            self.store.txn([Cmp(key, 'CREATE', 'EQUAL', 0)], [Put(key, _os.urandom(32))], [])
            row, _ = self.store.get(key)
        require(row is not None and len(bytes(row.value)) == 32, D.RETRY_UNAVAILABLE, 'duplicate-assignment secret unavailable')
        self._dup_secret_cache = bytes(row.value)
        return self._dup_secret_cache

    def _dup_kwargs(self, pid: str, admitted_ms: int = 0, verified_learner=None) -> dict:
        """Keyword arguments for `allocate_canon_range`: ``{}`` unless duplicate assignment is sealed."""
        if not self._dup_rate_ppm:
            return {}
        relay = getattr(verified_learner, 'relay_peer_id', b'') or b''
        return {'duplicate': {
            'rate_ppm': self._dup_rate_ppm, 'secret': self._duplicate_secret(), 'hold_ms': self._dup_hold_ms,
            'relay': bytes(relay).hex(), 'admitted_ms': int(admitted_ms or getattr(verified_learner, 'admitted_at_ms', 0) or 0),
        }}

    def duplicate_assignment_stats(self) -> dict:
        """Counters kept in this shard's schedule row: windows drawn, handed out twice, dropped."""
        row, _ = self.store.get(self.p.key(self._canon_sched_key))
        sched = self._decode_canon_sched_at(row, revision=None)[0] if row is not None else {}
        return {k: int(sched.get(k, 0)) for k in ('dup_drawn', 'dup_issued', 'dup_dropped')} | {
            'queued': len(sched.get('dup_queue') or ()), 'recent': list(sched.get('dup_recent') or ())[-8:]}

    def completed_grant_prune_cutoff(self) -> int | None:
        """Schedule position below which a completed-grant record may be deleted, or ``None``.

        Tied to the sealed schedule position: the fleet token clock now, minus the sealed
        `grant_record_retention_tokens`. The trunk home refuses (retryably, no strike) any offer
        citing a grant older than HALF that window, so a record is never pruned while a round that
        may still commit cites it. Retention 0 (the default) means never pruned.
        """
        keep = int(getattr(self, '_grant_record_retention_tokens', 0) or 0)
        if keep <= 0 or not getattr(self, '_completed_grant_records', False):
            return None
        from .clock import read_fleet_token_clock
        now_pos = int(read_fleet_token_clock(self.store, self.p, shard_count=self._shard_count)['served'])
        return max(0, now_pos - keep)

    def prune_completed_grant_records_by_schedule(self, *, min_interval_s: float = 30.0, max_delete: int = 4096) -> int:
        """Maintenance step: prune records behind the sealed retention window (no-op unless sealed)."""
        if int(getattr(self, '_grant_record_retention_tokens', 0) or 0) <= 0:
            return 0
        now_m = monotonic()
        if (now_m - float(getattr(self, '_last_completed_grant_prune_at', 0.0))) < float(min_interval_s):
            return 0
        self._last_completed_grant_prune_at = now_m
        try:
            cutoff = self.completed_grant_prune_cutoff()
            if cutoff is None or cutoff <= 0:
                return 0
            return self.prune_completed_grant_records(min_schedule_pos=cutoff, max_delete=max_delete)
        except DynError:
            return 0

    def stage_canon_revision(self, signed_manifest_env: bytes) -> T.Outcome:
        """Persist a signed canon manifest revision in etcd ``grants/0`` (P1-4 restart/failover safe)."""
        require(self._canon_mode, D.REFUSED_STATE, 'authority is not in canon mode')
        active_row, _ = self.store.get(self.p.key(CANON_ACTIVE_MANIFEST_KEY))
        require(active_row is not None, D.REFUSED_STATE, 'missing active canon manifest')
        active_store = CanonManifestStore(
            decompress_manifest_env(active_row.value),
            self.manifest.control_pubkey,
            self.ro,
            require_initial_pin=False,
        )
        upgraded = active_store.upgrade(bytes(signed_manifest_env))
        blob = compress_manifest_env(bytes(signed_manifest_env))
        payload = dict(
            revision=upgraded.revision,
            manifest_digest=upgraded.manifest_digest,
            activate_at_clock=int(upgraded.manifest.get('activate_at_clock', 0)),
        )
        q = T.q_key('canon-stage-rev', upgraded.revision, upgraded.manifest_digest[:16])

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            cur_active = r.get(CANON_ACTIVE_MANIFEST_KEY)
            require(cur_active is not None, D.REFUSED_STATE)
            tx.row(CANON_ACTIVE_MANIFEST_KEY, cur_active)
            tx.row(CANON_PENDING_REV_KEY, r.get(CANON_PENDING_REV_KEY))
            tx.put(
                CANON_PENDING_REV_KEY,
                cbor.encode(
                    {
                        'v': 1,
                        'revision': upgraded.revision,
                        'manifest_digest': upgraded.manifest_digest,
                        'manifest_merkle_root': upgraded.manifest_merkle_root,
                        'activate_at_clock': int(upgraded.manifest.get('activate_at_clock', 0)),
                        'signed_manifest_blob': blob,
                    }
                ),
            )
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx

        return self._commit(q, payload, [CANON_ACTIVE_MANIFEST_KEY, CANON_PENDING_REV_KEY], build)

    def report_corrupt_block(self, pid: str, inc: int, range_id: str, part: int, reason: str = 'digest_mismatch',
                             *, learner_proof=None) -> T.Outcome:
        """Handle a live node's signed corrupt-block report without fencing the node (P1-6).

        A learner's report is never evidence of corruption: it moves the block away from the
        reporter and nothing else. Only this host's own check of the block against the sealed
        digest (when it holds a corpus copy) quarantines a block or counts toward the fleet
        halt; a report that check contradicts is a strike against the reporter.
        """
        require(self._canon_mode, D.REFUSED_STATE, 'corrupt-block reporting requires canon mode')
        from mesh.control import learner_tier as _LT
        from mesh.control import open_admission as _OA
        two_tier = learner_proof is not None
        tier_ready = _LT.is_enabled(self.ro) and self.learner_verifier is not None
        if two_tier and not tier_ready:
            return T.Outcome(D.REFUSED_AUTH,
                detail='two-tier learner_proof requires enabled learner_tier and learner_verifier')
        if not two_tier and tier_ready and _OA.light_heads_enabled(self.ro) and self.native_execution is not None \
                and not any(isinstance(o, dict) and o.get('participant_id') == pid
                            for o in (self.ro.get('native_initialization') or {}).get('owners', ())):
            # A learner of the learner tier proves its live session like it does for Issue and
            # Complete; the fence-only check of _auth is not enough to act on a report.
            return T.Outcome(D.REFUSED_AUTH, detail='corrupt-block report requires learner_proof')
        verdicts: dict[tuple[str, int], str | None] = {}
        strikes = self.__dict__.setdefault('_false_corrupt_reports', {})
        strikes_lock = self.__dict__.setdefault('_false_corrupt_reports_lock', threading.Lock())

        def trusted_verify(member, block_idx):
            key = (str(member), int(block_idx))
            if key not in verdicts:
                check = getattr(self.manifest, 'verify_block_trusted', None)
                try:
                    verdicts[key] = check(*key) if callable(check) else None
                except Exception as exc:  # cannot check is never a verdict
                    logging.getLogger(__name__).warning('trusted corrupt-block check failed for %s[%d]: %s', key[0], key[1], exc)
                    verdicts[key] = None
            return verdicts[key]
        try:
            require(isinstance(pid, str) and type(inc) is int and 0 < inc < 1 << 64
                    and ids.is_hex32(range_id) and type(part) is int and part >= 0, D.REFUSED_BINDING)
            S.component(pid)
        except (DynError, ValueError) as exc:
            return T.Outcome(D.REFUSED_BINDING, detail=str(exc))
        payload = dict(kind='corrupt_block', participant_id=pid, incarnation=inc,
                       range_id=range_id, part=part, reason=str(reason)[:128])
        q = T.q_key('corrupt', range_id, part, pid[:16])
        rk_key = S.rest('range', range_id)
        cpk = S.rest('corrupt-part', range_id, part)
        pk_part = S.rest('part', range_id, part)
        ck_part = S.rest('completion-index', range_id, part)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        pk, ik = S.rest('grant-index', pid), S.rest('grant-index', pid, inc)
        threshold = int((self.ro.get('canon_corpus') or {}).get('corrupt_quarantine_threshold', 2))

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            if two_tier:
                self._auth_learner(tx, r, pid, inc, learner_proof)
            else:
                self._auth(tx, r, pid, inc)
            c = self._accounting(tx, r)
            sched_row = r.get(self._canon_sched_key)
            require(sched_row is not None, D.REFUSED_STATE)
            grant_row = r.get(rk_key)
            require(grant_row is not None, D.REFUSED_STATE, 'range absent or already settled')
            grant = RANGE.decode(grant_row.value)
            require((grant['participant_id'], grant['incarnation']) == (pid, inc), D.REFUSED_AUTH)
            require(r.get(pk_part) is None and r.get(ck_part) is None and r.get(cpk) is None, D.IDEMPOTENT_REPLAY)
            reports = self.completion_bodies(grant)
            require(0 <= part < len(reports), D.REFUSED_BINDING)
            tok = int(reports[part]['tokens'])

            sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
            new_sched, _quarantined, _ukey = record_corrupt_report(
                sched,
                grant,
                part,
                reporter_pid=pid,
                reason=str(reason),
                threshold=threshold,
                now_ms=self.clock(),
                min_report_interval_ms=DEFAULT_CORRUPT_REPORT_MIN_INTERVAL_MS,
                max_reclaim_queue=self._max_reclaim_queue,
                trusted_verify=trusted_verify,
                false_reports=strikes,
            )
            self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
            tx.absent(pk_part).absent(ck_part).absent(cpk)
            tx.put(cpk, cbor.encode(dict(v=1, range_id=range_id, part=part, tokens=tok, reason=str(reason)[:128])))

            new_rem = grant['remaining_tokens'] - tok
            new_slots = grant['reserved_completion_slots'] - 2
            require(new_rem >= 0 and new_slots >= 0, message='ACCOUNTING_MISMATCH corrupt-part')
            c['abandoned'] += tok
            c['outstanding'] -= tok
            if grant['charged_young']:
                c['young_outstanding'] -= tok
            if new_rem == 0:
                completed, completed_parts = self._evidence(tx, r.revision, grant, fresh=(part,), count_parts=True)
                require(completed == grant['token_count'] and completed_parts == grant['part_count'],
                        message='ACCOUNTING_MISMATCH corrupt-part range close')
                tx.row(rk_key, grant_row).delete(rk_key)
                _, pidx = self._index(r, pid)
                _, iidx = self._index(r, pid, inc)
                self._update_index(tx, r, pk, pidx, -1, -int(grant['charged_young']))
                self._update_index(tx, r, ik, iidx, -1, -int(grant['charged_young']))
                c['active_range_counts'] -= 1
            else:
                updated = dict(grant, remaining_tokens=new_rem, reserved_completion_slots=new_slots)
                tx.row(rk_key, grant_row).put(rk_key, RANGE.encode(updated))
            self._counter_write(tx, c, r)
            index = r.decoded(ix, S.REPLAY_INDEX)
            if index is not None:
                require(index['reserved_slots'] >= 2, message='ACCOUNTING_MISMATCH corrupt replay slots')
                tx.row(ix, r.get(ix)).put(ix, S.REPLAY_INDEX.encode(dict(
                    index, term=index['term'] + 1, reserved_slots=index['reserved_slots'] - 2,
                    occupancy=index['occupancy'] + 1)))
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx

        out = self._commit(
            q, payload,
            [self._counters_key, self._canon_sched_key, rk_key, cpk, pk_part, ck_part, ix, pk, ik,
             *([S.rest('fence', pid, inc), S.rest('learner-reclaimed', pid, inc)] if two_tier else self._auth_keys(pid, inc))],
            build,
        )
        if out.status == D.OK and any(v == TRUSTED_BLOCK_HEALTHY for v in verdicts.values()):
            # A committed report the trusted check contradicts is a false report. Strikes are
            # kept by this authority process (bounded), not in the schedule row.
            with strikes_lock:
                strikes[pid] = strikes.pop(pid, 0) + 1
                while len(strikes) > 4096:
                    strikes.pop(min(strikes, key=strikes.get))
        return out

    def reset_canon_quarantine_halt(
        self,
        *,
        operator: str,
        reason: str,
        clear_quarantined: bool = False,
    ) -> T.Outcome:
        """Operator reset for a tripped canon quarantine circuit breaker (N3). Atomically logged in etcd."""
        require(self._canon_mode, D.REFUSED_STATE, 'quarantine reset requires canon mode')
        op = str(operator or '').strip()
        rsn = str(reason or '').strip()
        if not op or not rsn:
            return T.Outcome(D.REFUSED_BINDING, detail='operator and reason are required')
        now_ms = int(self.clock())
        payload = dict(
            kind='reset_quarantine_halt',
            operator=op[:64],
            reason=rsn[:128],
            clear_quarantined=bool(clear_quarantined),
            ts_ms=now_ms,
        )
        q = T.q_key('qreset', op[:16], now_ms, int(bool(clear_quarantined)))

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            sched_row = r.get(self._canon_sched_key)
            require(sched_row is not None, D.REFUSED_STATE, 'canon-sched missing')
            sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
            new_sched = reset_quarantine_halt(
                sched,
                operator=op,
                reason=rsn,
                now_ms=now_ms,
                clear_quarantined=clear_quarantined,
            )
            self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx

        return self._commit(q, payload, [self._canon_sched_key], build)

    def try_auto_reset_canon_quarantine_halt(
        self,
        *,
        probe_fn,
        quarantine_window_ms: int = DEFAULT_QUARANTINE_WINDOW_MS,
    ) -> T.Outcome:
        """Automatically reset quarantine halt ONLY when the quiet window elapsed AND ``probe_fn`` proves clear (N3)."""
        require(self._canon_mode, D.REFUSED_STATE, 'quarantine auto-reset requires canon mode')
        r0 = T.read(self.store, self.p, [self._canon_sched_key])
        sched_row0 = r0.get(self._canon_sched_key)
        if sched_row0 is None:
            return T.Outcome(D.REFUSED_STATE, detail='canon-sched missing')
        sched0, _ = self._decode_canon_sched_at(sched_row0, revision=r0.revision, tx=None)
        if not sched0.get('quarantine_halted'):
            return T.Outcome(D.IDEMPOTENT_REPLAY, detail='quarantine breaker not halted')
        now_ms = int(self.clock())
        elapsed, quiet_ms = quarantine_quiet_window_elapsed(
            sched0,
            now_ms=now_ms,
            quarantine_window_ms=quarantine_window_ms,
        )
        if not elapsed:
            return T.Outcome(
                D.REFUSED_STATE,
                detail=f'quarantine quiet window not elapsed ({quiet_ms}ms < {int(quarantine_window_ms)}ms)',
            )
        try:
            probe_ok, probe_detail = probe_fn(sched0)
        except Exception as exc:
            return T.Outcome(D.REFUSED_STATE, detail=f'quarantine clearance probe failed: {exc}')
        if not probe_ok:
            return T.Outcome(D.REFUSED_STATE, detail=f'quarantine cause not cleared: {probe_detail}')

        now_commit_ms = int(self.clock())
        detail = str(probe_detail or 'verified_integrity_probe_ok')[:128]
        payload = dict(kind='auto_reset_quarantine_halt', reason=detail, ts_ms=now_commit_ms)
        q = T.q_key('qautoreset', now_commit_ms, sched_row0.mod_revision)

        built_reply: list[tuple[dict, dict]] = []

        def build(r):
            built_reply.clear()
            tx = self._base(r)
            sched_row = r.get(self._canon_sched_key)
            require(sched_row is not None, D.REFUSED_STATE, 'canon-sched missing')
            sched, prev_sched_chunks = self._decode_canon_sched_at(sched_row, revision=r.revision, tx=tx)
            if not sched.get('quarantine_halted'):
                raise DynError(D.IDEMPOTENT_REPLAY, 'quarantine breaker already cleared')
            new_sched, did_reset = maybe_auto_reset_quarantine_halt(
                sched,
                now_ms=now_commit_ms,
                quarantine_window_ms=quarantine_window_ms,
                probe_verified=True,
                probe_detail=detail,
            )
            require(did_reset, D.REFUSED_STATE, 'quarantine quiet window invalidated concurrently')
            self._put_canon_sched(tx, sched_row, new_sched, prev_sched_chunks)
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx

        return self._commit(q, payload, [self._canon_sched_key], build)

    def canon_status(self) -> dict:
        """Read-only summary of etcd canon schedule, conservation counters, and quarantine state."""
        require(self._canon_mode, D.REFUSED_STATE)
        r = T.read(self.store, self.p, [self._counters_key, self._canon_sched_key, CANON_PENDING_REV_KEY])
        c = r.decoded(self._counters_key, COUNTERS)
        sched = (
            self._decode_canon_sched_at(r.get(self._canon_sched_key), revision=r.revision, tx=None)[0]
            if r.get(self._canon_sched_key) is not None
            else {}
        )
        pend = cbor.decode(r.get(CANON_PENDING_REV_KEY).value) if r.get(CANON_PENDING_REV_KEY) is not None else None
        return {
            'counters': c,
            'conservation_ok': bool(c and c['served'] == c['completed'] + c['abandoned'] + c['outstanding']),
            'revision': sched.get('revision'),
            'manifest_digest': sched.get('manifest_digest'),
            'global_step': sched.get('global_step'),
            'total_allocated_tokens': sched.get('total_allocated_tokens'),
            'stage_exhausted': sched.get('stage_exhausted'),
            'reclaim_queue_len': len(sched.get('reclaim_queue') or []),
            'quarantined': list(sched.get('quarantined') or []),
            'quarantine_halted': bool(sched.get('quarantine_halted', False)),
            'quarantine_halt_reason': str(sched.get('quarantine_halt_reason', '')),
            'quarantine_halted_at_ms': int(sched.get('quarantine_halted_at_ms', 0)),
            'quarantines_in_window': len(sched.get('quarantine_timestamps_ms') or []),
            'corrupt_false_reports_by_pid': dict(self.__dict__.get('_false_corrupt_reports') or {}),
            'last_quarantine_reset': dict(sched['last_quarantine_reset']) if sched.get('last_quarantine_reset') else None,
            'pending_revision': None if pend is None else {
                'revision': pend['revision'],
                'activate_at_clock': pend['activate_at_clock'],
                'manifest_digest': pend['manifest_digest'],
            },
            'members_allocated': {
                m: int(st['allocated_tokens'])
                for m, st in (sched.get('members') or {}).items()
                if int(st.get('allocated_tokens', 0)) > 0
            },
        }

    def _archive_page(self, tx, revision, bucket, entries):
        """C-RC2-16: share A1's eight-digit page namespace under E(retention)."""
        self._archive_empty = False
        raw = cbor.encode(sorted(entries, key=lambda entry: entry['q']))
        require(0 < len(entries) <= 10 and (len(entries) == 1 or len(raw) <= 16*1024), D.REFUSED_LIMIT)
        prefix = S.rest('replay', 'archive', bucket)
        cached_next = self._archive_bucket_next.get(bucket) if getattr(self, '_dynamic_fleet', False) else None
        if cached_next is None:
            full_prefix = self.p.key(prefix) + '/'
            try:
                rows, _ = self.store.range_prefix(full_prefix, revision=revision, keys_only=True)
            except TypeError:
                rows, _ = self.store.range_prefix(full_prefix, revision=revision)
            number = 0
            if rows:
                name = rows[-1].key.rsplit('/', 1)[1]
                require(len(name) == 8 and name.isascii() and name.isdigit(),
                        message='noncanonical replay archive page')
                number = int(name)+1
        else:
            number = cached_next
        require(number < 100_000_000, D.REFUSED_LIMIT)
        page = prefix+'/'+f'{number:08d}'
        # A concurrent G/A1 allocation of this page loses Z and rebuilds; never
        # overwrite an existing page or weaken any evidence/index conjunction.
        tx.absent(page).put(page, raw)
        updates = getattr(tx, '_archive_bucket_updates', None)
        if updates is None:
            updates = {}
            tx._archive_bucket_updates = updates
        updates[bucket] = max(updates.get(bucket, 0), number + 1)

    def archive_part(self, rid, part):
        """T-63.L: quorum archive page + immutable index, atomic with pruning."""
        if self.retention_guard is None:
            return T.Outcome(D.RETRY_NOT_LEADER, detail='E(retention) required')
        g = self.retention_guard
        q = T.q_key('archive-part', rid, part)
        payload = dict(range_id=rid, part=part)
        pk, ck, rk = S.rest('part', rid, part), S.rest('completion-index', rid, part), S.rest('range', rid)
        opk = S.rest('op', self.part_q(rid, part))
        bucket = T.archive_bucket(self.part_q(rid, part))

        def build(r):
            tx = self._base(r, guard=g, service=self._retention_service_name)
            grant = r.decoded(rk, RANGE)
            part_value = r.decoded(pk, PART)
            op = r.decoded(opk, S.OPERATION_RECEIPT)
            require(grant is not None and part_value is not None and op is not None, D.REFUSED_STATE)
            report = self.completion_bodies(grant)[part]
            require(part_value == dict(v=1, range_id=rid, part=part, tokens=report['tokens'])
                    and op['payload_hash'] == T.payload_hash(report), D.REFUSED_DIGEST)
            tx.row(rk, r.get(rk)).row(pk, r.get(pk)).row(opk, r.get(opk)).absent(ck)
            value = dict(v=1, term=1, **S.binding_of(self.binding), range_id=rid, part=part,
                         tokens=report['tokens'], payload_hash=report['payload_hash'], result=op['result'])
            entry = dict(q=op['q'], receipt=r.get(opk).value, revision=r.get(opk).mod_revision)
            self._archive_page(tx, r.revision, bucket, [entry])
            tx.put(ck, COMPLETION.encode(value)).delete(pk).delete(opk)
            ix = S.rest('replay', 'index', self.scope(grant['participant_id'], grant['incarnation']))
            # The index is discovered from a guarded range, read at this revision.
            index_row, _ = self.store.get(self.p.key(ix), revision=r.revision)
            index = None if index_row is None else S.REPLAY_INDEX.decode(index_row.value)
            require(index is not None and index['occupancy'] >= 2, message='ACCOUNTING_MISMATCH archive slots')
            # Archive operation receipts use the separate bounded retention scope;
            # grant occupancy is exactly two keys replaced by one index.
            tx.row(ix, index_row).put(ix, S.REPLAY_INDEX.encode(dict(index, term=index['term']+1,
                    occupancy=index['occupancy']-1, archive_cid=ids.cid(cbor.encode([index['archive_cid'], entry])))))
            retain_ix = self._retention_replay_key
            tx.charge_replay(self._retention_replay_scope, r.get(retain_ix), live_window=self.ro['replay_window_keys'],
                            source_lineage=self.binding['lineage_id'])
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx
        return self._commit(q, payload, [rk, pk, ck, opk, self._retention_replay_key], build, guard=g)

    def install_member_age(self, pid, inc, *, source_guard):
        """T-58 age proof, anchored to the locally projected ParticipantTerm.

        Stage 1 shares the etcd cluster; a members snapshot is authenticated by
        the exact source_digest already committed in grants' ParticipantTerm.
        This method never accepts a participant-supplied admission timestamp.
        """
        from mesh.control.projection import read_member_source
        try:
            source = read_member_source(self.store, S.Partition(self.p.run_id, 'members'), pid,
                                        binding=self.binding)
            member = source.member
            require(member['incarnation'] == inc and member['status'] == 'live', D.REFUSED_AUTH)
        except (T.Refuse, DynError) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        key, ptkey = S.rest('age-copy', pid, inc), S.rest('pterm', pid)
        payload = dict(participant_id=pid, incarnation=inc, source_term=member['term'],
                       admitted_unix_ms=member['admitted_unix_ms'], age_policy_digest=age_policy_digest(self.ro))
        q = T.q_key('member-age', pid, inc, member['term'])
        scope = self.scope(pid, inc)
        ix = S.rest('replay', 'index', scope)
        def build(r):
            tx = self._base(r, guard=source_guard, service='source-proj')
            pt = r.decoded(ptkey, M.PARTICIPANT_TERM)
            require(pt is not None and pt['incarnation'] == inc and pt['status'] == 'live'
                    and pt['participant_term'] == member['term']
                    and pt['source_digest'] == M.digest(member), D.REFUSED_PREDECESSOR)
            old = r.decoded(key, AGE)
            require(old is None or old['admitted_unix_ms'] == member['admitted_unix_ms'], D.PAYLOAD_FORK)
            tx.row(ptkey, r.get(ptkey)).absent(S.rest('fence', pid, inc)).row(key, r.get(key))
            tx.put(key, AGE.encode(dict(v=1, term=1 if old is None else old['term']+1, **payload)))
            self._replay(tx, r, pid, inc, slots=1)
            tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)
            return tx
        return self._commit(q, payload, [key, ptkey, S.rest('fence', pid, inc), ix], build, guard=source_guard)

    def _retention_receipt(self, tx, r, q, payload):
        tx.charge_replay(self._retention_replay_scope, r.get(self._retention_replay_key),
                        live_window=self.ro['replay_window_keys'], source_lineage=self.binding['lineage_id'])
        tx.receipt(q, T.payload_hash(payload), 'OK', self.binding)

    def _two_tier_enabled(self) -> bool:
        from mesh.control import learner_tier as _LT
        return bool(_LT.is_enabled(self.ro))

    def _two_tier_batch_retire_enabled(self) -> bool:
        """Sealed ``canon_corpus.grant_runtime.batch_retire`` (default on); learner-tier runs only."""
        from mesh.control import canon_corpus_policy as _CCP
        return self._two_tier_enabled() and bool(_CCP.grant_runtime_config(self.ro)['batch_retire'])

    def _enqueue_two_tier_retire(self, pid: str, inc: int, request_seq: int, saved: dict) -> None:
        key = (str(pid), int(inc), int(request_seq))
        with self._two_tier_retire_lock:
            if key not in self._two_tier_retire_seen:
                self._two_tier_retire_seen.add(key)
                self._two_tier_retire_queue.append((str(pid), int(inc), int(request_seq), saved))

    def _pop_two_tier_retire_batch(self, max_items: int = 6) -> list[tuple[str, int, int, dict]]:
        batch: list[tuple[str, int, int, dict]] = []
        with self._two_tier_retire_lock:
            while self._two_tier_retire_queue and len(batch) < max_items:
                item = self._two_tier_retire_queue.popleft()
                self._two_tier_retire_seen.discard((item[0], item[1], item[2]))
                batch.append(item)
        return batch

    def _requeue_two_tier_retire(self, items: list[tuple[str, int, int, dict]], *, front: bool = False) -> None:
        if not items:
            return
        with self._two_tier_retire_lock:
            seq_iter = reversed(items) if front else items
            for item in seq_iter:
                key = (item[0], item[1], item[2])
                if key not in self._two_tier_retire_seen:
                    self._two_tier_retire_seen.add(key)
                    if front:
                        self._two_tier_retire_queue.appendleft(item)
                    else:
                        self._two_tier_retire_queue.append(item)

    def _retire_terminal_batch_two_tier(self, batch_items: list[tuple[str, int, int, dict]]):
        """Two-tier batched terminal grant retirement: retire up to 3-4 superseded terminal grants in ONE etcd txn.

        Deletes live part/, completion-index/, op/, and req/ rows, removes retired entries from
        request-index/<pid>/<inc>, and decrements replay/index/<scope> occupancy while advancing
        retired_sequence_floor and chaining archive_cid. Writes ZERO replay/archive/ or
        replay/grant-results/ keys so grants/0 stays O(N) flat and _archive_empty stays True.
        Only retires grants strictly superseded by a newer request_seq (or when len(replies) >= 2),
        preserving live IDEMPOTENT_REPLAY for the learner's most recent grant.
        """
        if self.retention_guard is None:
            return T.Outcome(D.RETRY_NOT_LEADER, detail='E(retention) required'), [], [], []
        g = self.retention_guard
        if not batch_items:
            return T.Outcome(D.OK, result='NOOP'), [], [], []

        # Deduplicate and pre-compute per-grant key plans.
        plan_items: list[tuple[str, int, int, dict, dict, list[dict]]] = []
        seen_k: set[tuple[str, int, int]] = set()
        keys: list[str] = []
        for pid, inc, seq, saved in batch_items:
            k = (str(pid), int(inc), int(seq))
            if k in seen_k or not isinstance(saved, dict):
                continue
            seen_k.add(k)
            grant = saved.get('range')
            if not isinstance(grant, dict):
                continue
            try:
                reports = self.completion_bodies(grant)
            except Exception:
                continue
            rid = grant['range_id']
            plan_items.append((str(pid), int(inc), int(seq), saved, grant, reports))
            keys.extend([
                S.rest('request-index', pid, inc),
                S.rest('replay', 'index', self.scope(pid, inc)),
                S.rest('fence', pid, inc),
                S.rest('range', rid),
                S.rest('req', pid, inc, seq),
                S.rest('op', T.q_key('issue', pid, inc, seq)),
            ])
            for b in reports:
                p_idx = b['part']
                keys.extend([
                    S.rest('part', rid, p_idx),
                    S.rest('completion-index', rid, p_idx),
                    S.rest('op', self.part_q(rid, p_idx)),
                ])
        if not plan_items:
            return T.Outcome(D.OK, result='NOOP'), [], [], []
        dedup_keys = list(dict.fromkeys(keys))

        retired_items: list[tuple[str, int, int, dict]] = []
        deferred_items: list[tuple[str, int, int, dict]] = []
        fallback_items: list[tuple[str, int, int, dict]] = []

        def build(r):
            retired_items.clear()
            deferred_items.clear()
            fallback_items.clear()
            tx = self._base(r, guard=g, service=self._retention_service_name)
            max_ops = int(tx.max_ops)
            reserved_tail = 2  # route(2)

            pi_state: dict[tuple[str, int], dict] = {}
            touched_pis: list[tuple[str, int]] = []

            for pid, inc, seq, saved, grant, reports in plan_items:
                rid = grant['range_id']
                range_key = S.rest('range', rid)
                if r.get(range_key) is not None:
                    # Range still live; skip cleanly.
                    continue
                pi = (pid, inc)
                st = pi_state.get(pi)
                if st is None:
                    rk = S.rest('request-index', pid, inc)
                    ix = S.rest('replay', 'index', self.scope(pid, inc))
                    rk_row = r.get(rk)
                    ix_row = r.get(ix)
                    if rk_row is None or ix_row is None:
                        pi_state[pi] = {'missing': True}
                        continue
                    current = cbor.decode(rk_row.value)
                    index = S.REPLAY_INDEX.decode(ix_row.value)
                    st = {
                        'missing': False,
                        'rk': rk,
                        'rk_row': rk_row,
                        'ix': ix,
                        'ix_row': ix_row,
                        'sequence': int(current['sequence']),
                        'replies': list(current['replies']),
                        'index': index,
                        'fenced': r.get(S.rest('fence', pid, inc)) is not None,
                        'removed': 0,
                        'retired_saved': [],
                        'max_retired_seq': int(index['retired_sequence_floor']),
                        'touched': False,
                    }
                    pi_state[pi] = st
                if st.get('missing'):
                    continue

                matched_idx = None
                for i_rep, rep in enumerate(st['replies']):
                    if int(rep['request_seq']) == seq and rep['range']['range_id'] == rid:
                        matched_idx = i_rep
                        break
                if matched_idx is None:
                    # Already retired.
                    continue
                # Preserve live IDEMPOTENT_REPLAY for the sole newest grant unless fenced.
                if not st['fenced'] and seq >= st['sequence'] and len(st['replies']) < 2:
                    continue

                # Validate live keys and count exact ops before mutating tx.
                req_k = S.rest('req', pid, inc, seq)
                issue_q = T.q_key('issue', pid, inc, seq)
                issue_opk = S.rest('op', issue_q)
                req_row = r.get(req_k)
                iop_row = r.get(issue_opk)
                if req_row is None or iop_row is None:
                    fallback_items.append((pid, inc, seq, saved))
                    continue
                req_val = RECEIPT.decode(req_row.value)
                if req_val['range_id'] != rid:
                    fallback_items.append((pid, inc, seq, saved))
                    continue

                to_delete: list[tuple[str, object]] = []
                removed = 0
                valid = True
                for b in reports:
                    p_idx = b['part']
                    pk = S.rest('part', rid, p_idx)
                    ck = S.rest('completion-index', rid, p_idx)
                    opk = S.rest('op', self.part_q(rid, p_idx))
                    p_row, c_row, o_row = r.get(pk), r.get(ck), r.get(opk)
                    if p_row is not None and c_row is not None:
                        valid = False
                        break
                    if p_row is not None:
                        pval = PART.decode(p_row.value)
                        oval = None if o_row is None else S.OPERATION_RECEIPT.decode(o_row.value)
                        if (
                            pval != dict(v=1, range_id=rid, part=p_idx, tokens=b['tokens'])
                            or oval is None
                            or oval['payload_hash'] != T.payload_hash(b)
                        ):
                            valid = False
                            break
                        to_delete.append((pk, p_row))
                        to_delete.append((opk, o_row))
                        removed += 2
                    elif c_row is not None:
                        cval = COMPLETION.decode(c_row.value)
                        if cval['payload_hash'] != b['payload_hash'] or cval['tokens'] != b['tokens'] or o_row is not None:
                            valid = False
                            break
                        to_delete.append((ck, c_row))
                        removed += 1
                    else:
                        if o_row is not None:
                            valid = False
                            break
                if not valid:
                    fallback_items.append((pid, inc, seq, saved))
                    continue
                to_delete.append((req_k, req_row))
                to_delete.append((issue_opk, iop_row))
                removed += 2

                if int(st['index']['occupancy']) - st['removed'] < removed:
                    fallback_items.append((pid, inc, seq, saved))
                    continue

                est_ops = 1 + 2 * len(to_delete)  # absent(range) + (mod + delete) per key
                pi_tail_add = 0 if st['touched'] else 6  # request-index(row+put=3) + replay/index(row+put=3)
                if tx.op_count + reserved_tail + est_ops + pi_tail_add > max_ops:
                    if retired_items:
                        deferred_items.append((pid, inc, seq, saved))
                    else:
                        fallback_items.append((pid, inc, seq, saved))
                    continue

                tx.absent(range_key)
                for del_k, del_row in to_delete:
                    tx.mod(del_k, del_row.mod_revision).delete(del_k)

                matched_saved = st['replies'].pop(matched_idx)
                st['removed'] += removed
                st['retired_saved'].append(matched_saved)
                st['max_retired_seq'] = max(st['max_retired_seq'], seq)
                if not st['touched']:
                    st['touched'] = True
                    touched_pis.append(pi)
                    reserved_tail += 6
                retired_items.append((pid, inc, seq, saved))

            if not retired_items:
                raise _BatchResolvedNoWrite()

            for pi in touched_pis:
                st = pi_state[pi]
                idx = st['index']
                arch_cid = idx['archive_cid']
                for s_item in st['retired_saved']:
                    arch_cid = ids.cid(cbor.encode([arch_cid, s_item]))
                tx.row(st['rk'], st['rk_row']).put(
                    st['rk'],
                    cbor.encode(dict(v=1, sequence=st['sequence'], replies=st['replies'])),
                )
                tx.row(st['ix'], st['ix_row']).put(
                    st['ix'],
                    S.REPLAY_INDEX.encode(
                        dict(
                            idx,
                            term=idx['term'] + 1,
                            occupancy=idx['occupancy'] - st['removed'],
                            retired_sequence_floor=st['max_retired_seq'],
                            archive_cid=arch_cid,
                        )
                    ),
                )
            return tx

        out = self._commit_multi(dedup_keys, build, guard=g)
        if out.ok and retired_items:
            self._two_tier_batch_retired = int(getattr(self, '_two_tier_batch_retired', 0)) + len(retired_items)
        return out, list(retired_items), list(deferred_items), list(fallback_items)

    def _archive_terminal_single_txn(self, pid, inc, request_seq, saved, grant, reports, g):
        """Two-tier fast path: archive all parts + issue receipt + request-index entry in ONE etcd txn.

        Preserves every exact A1 archive page, replay/grant-results entry, and replay/index occupancy
        invariant; falls back to the 2-step path on D.REFUSED_LIMIT (e.g. >6 parts or oversized page).
        """
        rid = grant['range_id']
        rk = S.rest('request-index', pid, inc)
        result_key = S.rest('replay', 'grant-results', self.scope(pid, inc), request_seq)
        range_key = S.rest('range', rid)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        req = S.rest('req', pid, inc, request_seq)
        issue_q = T.q_key('issue', pid, inc, request_seq)
        issue_opk = S.rest('op', issue_q)
        q = T.q_key('archive-terminal-issue', rid)
        payload = dict(range_id=rid, participant_id=pid, incarnation=inc, request_seq=request_seq)
        part_keys = [
            k
            for b in reports
            for k in (
                S.rest('part', rid, b['part']),
                S.rest('completion-index', rid, b['part']),
                S.rest('op', self.part_q(rid, b['part'])),
            )
        ]
        all_buckets = sorted(
            {T.archive_bucket(issue_q)}
            | {T.archive_bucket(self.part_q(rid, b['part'])) for b in reports}
        )

        def build(r):
            tx = self._base(r, guard=g, service=self._retention_service_name)
            require(r.get(range_key) is None, D.REFUSED_STATE, 'range still live')
            tx.absent(range_key)
            removed = 0
            entries = []
            for b in reports:
                part = b['part']
                pk, ck = S.rest('part', rid, part), S.rest('completion-index', rid, part)
                opk = S.rest('op', self.part_q(rid, part))
                pvalue, cvalue = r.decoded(pk, PART), r.decoded(ck, COMPLETION)
                op = r.decoded(opk, S.OPERATION_RECEIPT)
                require(not (pvalue and cvalue), message='ACCOUNTING_MISMATCH archive evidence')
                if pvalue:
                    require(
                        pvalue == dict(v=1, range_id=rid, part=part, tokens=b['tokens'])
                        and op is not None
                        and op['payload_hash'] == T.payload_hash(b),
                        D.REFUSED_RECEIPT,
                    )
                    tx.row(pk, r.get(pk)).row(opk, r.get(opk)).absent(ck)
                    entries.append(dict(q=op['q'], receipt=r.get(opk).value, revision=r.get(opk).mod_revision))
                    tx.delete(pk).delete(opk)
                    removed += 2
                elif cvalue:
                    require(
                        cvalue['payload_hash'] == b['payload_hash'] and cvalue['tokens'] == b['tokens'],
                        D.REFUSED_DIGEST,
                    )
                    receipt = T.archived_receipt(self.store, self.p, self.part_q(rid, part), r.revision)
                    require(
                        receipt is not None
                        and S.OPERATION_RECEIPT.decode(receipt.value)['payload_hash'] == T.payload_hash(b),
                        D.REFUSED_RECEIPT,
                    )
                    tx.absent(pk).value(ck, r.get(ck).value).absent(opk).delete(ck)
                    removed += 1
                else:
                    require(op is None, D.REFUSED_RECEIPT)
                    tx.absent(pk).absent(ck).absent(opk)
            request = r.decoded(req, RECEIPT)
            issue_op = r.decoded(issue_opk, S.OPERATION_RECEIPT)
            require(request is not None and request['range_id'] == rid and issue_op is not None, D.REFUSED_RECEIPT)
            entries.append(dict(q=issue_op['q'], receipt=r.get(issue_opk).value, revision=r.get(issue_opk).mod_revision))
            removed += 2
            index = r.decoded(ix, S.REPLAY_INDEX)
            require(index is not None and index['occupancy'] >= removed, message='ACCOUNTING_MISMATCH terminal single-txn slots')
            current = cbor.decode(r.get(rk).value)
            require(saved in current['replies'], D.REFUSED_RECEIPT)
            tx.row(req, r.get(req)).row(issue_opk, r.get(issue_opk)).row(rk, r.get(rk)).row(ix, r.get(ix))
            tx.absent(result_key)
            for bucket in all_buckets:
                chunk = sorted([e for e in entries if T.archive_bucket(e['q']) == bucket], key=lambda e: e['q'])
                if chunk:
                    self._archive_page(tx, r.revision, bucket, chunk)
            tx.put(result_key, cbor.encode(saved))
            tx.delete(req).delete(issue_opk)
            tx.put(rk, cbor.encode(dict(current, replies=[x for x in current['replies'] if x != saved])))
            tx.put(
                ix,
                S.REPLAY_INDEX.encode(
                    dict(
                        index,
                        term=index['term'] + 1,
                        occupancy=index['occupancy'] - removed,
                        retired_sequence_floor=max(index['retired_sequence_floor'], request_seq),
                        archive_cid=ids.cid(cbor.encode([index['archive_cid'], saved])),
                    )
                ),
            )
            self._retention_receipt(tx, r, q, payload)
            return tx

        out = self._commit(
            q,
            payload,
            [range_key, *part_keys, req, issue_opk, rk, ix, result_key, self._retention_replay_key],
            build,
            guard=g,
        )
        if out.ok:
            self._two_tier_single_txn_archived = int(getattr(self, '_two_tier_single_txn_archived', 0)) + 1
        return out

    def archive_terminal(self, pid, inc, request_seq):
        """T-63 bounded terminal receipt pruning; no live part/index is removed.

        Original op receipts use A1's quorum archive pages. Exact issue replies
        move from the bounded request index to immutable quorum archive values.
        No time-only deletion, run-closure retention, or unavailable-archive guess.
        """
        if self.retention_guard is None:
            return T.Outcome(D.RETRY_NOT_LEADER, detail='E(retention) required')
        g = self.retention_guard
        rk = S.rest('request-index', pid, inc)
        result_key = S.rest('replay', 'grant-results', self.scope(pid, inc), request_seq)
        hint_map = getattr(self, '_maintenance_saved_hint', None)
        hinted = hint_map.pop((pid, inc, request_seq), None) if hint_map is not None else None
        if hinted is not None:
            saved = hinted
        else:
            saved_row, _ = self.store.get(self.p.key(rk))
            if saved_row is None:
                return T.Outcome(D.REFUSED_RECEIPT)
            decoded_rk = cbor.decode(saved_row.value)['replies']
            saved = next((x for x in decoded_rk if x['request_seq'] == request_seq), None)
            if saved is None:
                row, rev = self.store.get(self.p.key(result_key))
                return T.Outcome(D.IDEMPOTENT_REPLAY if row is not None else D.REFUSED_RECEIPT, rev)
            if decoded_rk[0] != saved:
                return T.Outcome(D.REFUSED_STATE, detail='archive only the oldest contiguous request prefix')
        grant = saved['range']
        rid = grant['range_id']
        range_key = S.rest('range', rid)
        ix = S.rest('replay', 'index', self.scope(pid, inc))
        reports = self.completion_bodies(grant)
        if self._two_tier_enabled() and len(reports) <= 6:
            fast_out = self._archive_terminal_single_txn(pid, inc, request_seq, saved, grant, reports, g)
            if fast_out.status != D.REFUSED_LIMIT:
                return fast_out
        if getattr(self, '_dynamic_fleet', False) and len(reports) <= 8:
            try:
                out_fast = self._archive_terminal_combined(
                    pid, inc, request_seq, saved, grant, reports, rk, result_key, ix, g
                )
            except T.LimitExceeded:
                out_fast = T.Outcome(D.REFUSED_LIMIT, detail='combined terminal archive exceeded txn budget')
            if out_fast.status != D.REFUSED_LIMIT:
                return out_fast
        # C-RC2-16: up to ten receipts, shrinking only to the exact sealed
        # conjunction/page fit. Terminal evidence forms remain individually CAS
        # guarded; a live range can never lose its local completion index.
        offset = 0
        while offset < len(reports):
            count = min(10, len(reports)-offset)
            while count:
                group = reports[offset:offset+count]
                out = self._archive_terminal_chunk(grant, group, ix, g)
                if out.status != D.REFUSED_LIMIT:
                    break
                count -= 1
            if not count or not out.ok:
                return out
            offset += count
        req, opk = S.rest('req', pid, inc, request_seq), S.rest('op', T.q_key('issue', pid, inc, request_seq))
        q = T.q_key('archive-terminal-issue', rid)
        payload = dict(range_id=rid, participant_id=pid, incarnation=inc, request_seq=request_seq)
        bucket = T.archive_bucket(T.q_key('issue', pid, inc, request_seq))
        def finish(r):
            tx = self._base(r, guard=g, service=self._retention_service_name)
            require(r.get(range_key) is None, D.REFUSED_STATE)
            tx.absent(range_key)
            request = r.decoded(req, RECEIPT)
            op = r.decoded(opk, S.OPERATION_RECEIPT)
            require(request is not None and request['range_id'] == rid and op is not None, D.REFUSED_RECEIPT)
            index = r.decoded(ix, S.REPLAY_INDEX)
            require(index is not None and index['occupancy'] >= 2, message='ACCOUNTING_MISMATCH terminal issue slots')
            current = cbor.decode(r.get(rk).value)
            require(saved in current['replies'], D.REFUSED_RECEIPT)
            tx.row(req, r.get(req)).row(opk, r.get(opk)).row(rk, r.get(rk)).row(ix, r.get(ix))
            tx.absent(result_key)
            self._archive_page(tx, r.revision, bucket,
                [dict(q=op['q'], receipt=r.get(opk).value, revision=r.get(opk).mod_revision)])
            tx.put(result_key, cbor.encode(saved))
            tx.delete(req).delete(opk)
            tx.put(rk, cbor.encode(dict(current, replies=[x for x in current['replies'] if x != saved])))
            tx.put(ix, S.REPLAY_INDEX.encode(dict(index, term=index['term']+1, occupancy=index['occupancy']-2,
                  retired_sequence_floor=max(index['retired_sequence_floor'], request_seq),
                  archive_cid=ids.cid(cbor.encode([index['archive_cid'], saved])))))
            self._retention_receipt(tx, r, q, payload)
            return tx
        return self._commit(
            q, payload, [range_key, req, opk, rk, ix, result_key, self._retention_replay_key], finish, guard=g,
            skip_archive_fn=lambda r: r.get(result_key) is None and r.get(req) is not None,
        )

    def _archive_terminal_combined(self, pid, inc, request_seq, saved, grant, reports, rk, result_key, ix, guard):
        """Single-transaction T-63 terminal archival of all parts + issue receipt for dynamic fleets."""
        rid = grant['range_id']
        range_key = S.rest('range', rid)
        req = S.rest('req', pid, inc, request_seq)
        opk_issue = S.rest('op', T.q_key('issue', pid, inc, request_seq))
        q = T.q_key('archive-terminal-issue', rid)
        payload = dict(range_id=rid, participant_id=pid, incarnation=inc, request_seq=request_seq)
        part_keys = [
            k for b in reports for k in (
                S.rest('part', rid, b['part']),
                S.rest('completion-index', rid, b['part']),
                S.rest('op', self.part_q(rid, b['part'])),
            )
        ]

        def build(r):
            tx = self._base(r, guard=guard, service='retention')
            require(r.get(range_key) is None, D.REFUSED_STATE, 'range still live')
            tx.absent(range_key)
            rk_row = r.get(rk)
            require(rk_row is not None, D.REFUSED_RECEIPT)
            current = cbor.decode(rk_row.value)
            replies = current['replies']
            require(saved in replies, D.REFUSED_RECEIPT)
            require(replies[0] == saved, D.REFUSED_STATE, 'archive only the oldest contiguous request prefix')
            request = r.decoded(req, RECEIPT)
            op_issue = r.decoded(opk_issue, S.OPERATION_RECEIPT)
            require(request is not None and request['range_id'] == rid and op_issue is not None, D.REFUSED_RECEIPT)
            removed = 0
            entries = []
            for b in reports:
                part = b['part']
                pk, ck = S.rest('part', rid, part), S.rest('completion-index', rid, part)
                opk = S.rest('op', self.part_q(rid, part))
                pvalue, cvalue = r.decoded(pk, PART), r.decoded(ck, COMPLETION)
                op = r.decoded(opk, S.OPERATION_RECEIPT)
                require(not (pvalue and cvalue), message='ACCOUNTING_MISMATCH archive evidence')
                if pvalue:
                    require(
                        pvalue == dict(v=1, range_id=rid, part=part, tokens=b['tokens'])
                        and op is not None
                        and op['payload_hash'] == T.payload_hash(b),
                        D.REFUSED_RECEIPT,
                    )
                    tx.row(pk, r.get(pk)).row(opk, r.get(opk)).absent(ck)
                    entries.append(dict(q=op['q'], receipt=r.get(opk).value, revision=r.get(opk).mod_revision))
                    tx.delete(pk).delete(opk)
                    removed += 2
                elif cvalue:
                    require(cvalue['payload_hash'] == b['payload_hash'] and cvalue['tokens'] == b['tokens'], D.REFUSED_DIGEST)
                    receipt = T.archived_receipt(self.store, self.p, self.part_q(rid, part), r.revision)
                    require(
                        receipt is not None and S.OPERATION_RECEIPT.decode(receipt.value)['payload_hash'] == T.payload_hash(b),
                        D.REFUSED_RECEIPT,
                    )
                    tx.absent(pk).value(ck, r.get(ck).value).absent(opk).delete(ck)
                    removed += 1
                else:
                    require(op is None, D.REFUSED_RECEIPT)
                    tx.absent(pk).absent(ck).absent(opk)
            entries.append(dict(q=op_issue['q'], receipt=r.get(opk_issue).value, revision=r.get(opk_issue).mod_revision))
            buckets = sorted({T.archive_bucket(e['q']) for e in entries})
            for bucket in buckets:
                chunk = sorted([e for e in entries if T.archive_bucket(e['q']) == bucket], key=lambda e: e['q'])
                if chunk:
                    self._archive_page(tx, r.revision, bucket, chunk)
            index = r.decoded(ix, S.REPLAY_INDEX)
            total_removed = removed + 2
            require(index is not None and index['occupancy'] >= total_removed, message='ACCOUNTING_MISMATCH terminal issue slots')
            tx.row(req, r.get(req)).row(opk_issue, r.get(opk_issue)).row(rk, rk_row).row(ix, r.get(ix))
            tx.absent(result_key)
            tx.put(result_key, cbor.encode(saved))
            tx.delete(req).delete(opk_issue)
            tx.put(rk, cbor.encode(dict(current, replies=[x for x in replies if x != saved])))
            tx.put(ix, S.REPLAY_INDEX.encode(dict(
                index,
                term=index['term'] + 1,
                occupancy=index['occupancy'] - total_removed,
                retired_sequence_floor=max(index['retired_sequence_floor'], request_seq),
                archive_cid=ids.cid(cbor.encode([index['archive_cid'], saved])),
            )))
            self._retention_receipt(tx, r, q, payload)
            return tx

        return self._commit(
            q,
            payload,
            [range_key, *part_keys, req, opk_issue, rk, ix, result_key, self._retention_replay_key],
            build,
            guard=guard,
            skip_archive_fn=lambda r: r.get(result_key) is None and r.get(req) is not None,
        )

    def _archive_terminal_chunk(self, grant, group, ix, guard):
        rid = grant['range_id']
        range_key = S.rest('range', rid)
        payload = dict(range_id=rid, parts=[b['part'] for b in group])
        tag = T.payload_hash(payload).hex()[:16]
        q = T.q_key('archive-terminal-parts', rid, tag)
        buckets = sorted({T.archive_bucket(self.part_q(rid, b['part'])) for b in group})
        keys = [k for b in group for k in (S.rest('part', rid, b['part']),
                S.rest('completion-index', rid, b['part']), S.rest('op', self.part_q(rid, b['part'])))]
        def build(r):
            tx = self._base(r, guard=guard, service=self._retention_service_name)
            require(r.get(range_key) is None, D.REFUSED_STATE, 'range still live')
            tx.absent(range_key)
            removed, entries = 0, []
            for b in group:
                part = b['part']
                pk, ck = S.rest('part', rid, part), S.rest('completion-index', rid, part)
                opk = S.rest('op', self.part_q(rid, part))
                pvalue, cvalue = r.decoded(pk, PART), r.decoded(ck, COMPLETION)
                op = r.decoded(opk, S.OPERATION_RECEIPT)
                require(not (pvalue and cvalue), message='ACCOUNTING_MISMATCH archive evidence')
                if pvalue:
                    require(pvalue == dict(v=1, range_id=rid, part=part, tokens=b['tokens']) and op is not None
                            and op['payload_hash'] == T.payload_hash(b), D.REFUSED_RECEIPT)
                    tx.row(pk, r.get(pk)).row(opk, r.get(opk)).absent(ck)
                    entries.append(dict(q=op['q'], receipt=r.get(opk).value, revision=r.get(opk).mod_revision))
                    tx.delete(pk).delete(opk)
                    removed += 2
                elif cvalue:
                    require(cvalue['payload_hash'] == b['payload_hash'] and cvalue['tokens'] == b['tokens'], D.REFUSED_DIGEST)
                    receipt = T.archived_receipt(self.store, self.p, self.part_q(rid, part), r.revision)
                    require(receipt is not None and S.OPERATION_RECEIPT.decode(receipt.value)['payload_hash'] == T.payload_hash(b), D.REFUSED_RECEIPT)
                    tx.absent(pk).value(ck, r.get(ck).value).absent(opk).delete(ck)
                    removed += 1
                else:
                    require(op is None, D.REFUSED_RECEIPT)
                    tx.absent(pk).absent(ck).absent(opk)
            for bucket in buckets:
                chunk = sorted([e for e in entries if T.archive_bucket(e['q']) == bucket], key=lambda e: e['q'])
                if chunk:
                    self._archive_page(tx, r.revision, bucket, chunk)
            index = r.decoded(ix, S.REPLAY_INDEX)
            require(index is not None and index['occupancy'] >= removed, message='ACCOUNTING_MISMATCH archive occupancy')
            tx.row(ix, r.get(ix)).put(ix, S.REPLAY_INDEX.encode(dict(index, term=index['term']+1,
                occupancy=index['occupancy']-removed,
                archive_cid=ids.cid(cbor.encode([index['archive_cid'], payload])))))
            self._retention_receipt(tx, r, q, payload)
            return tx
        return self._commit(
            q, payload, [range_key, *keys, ix, self._retention_replay_key], build, guard=guard,
            skip_archive_fn=lambda r: any(r.get(S.rest('part', rid, b['part'])) is not None for b in group),
        )

    def _base_maintenance(self) -> bool:
        """True on the default path (one shard, no open admission, no learner tier).

        There retention maintenance keeps the order and cadence of 589306942: plain round-robin
        discovery that rescans whenever the counters moved, retention housekeeping before every
        archived range, and the stored request index re-read for every range.
        """
        return not getattr(self, '_dynamic_fleet', False) and self._shard_count == 1

    def _maintenance_snapshot(self):
        now = monotonic()
        audit_s = min(self.ro['limits']['young_grant_s'], self.ro['limits']['grant_target_s'])
        audit_due = self._maintenance_audited_at is None or now - self._maintenance_audited_at >= audit_s
        # Avoid redundant O(learners) prefix scans while pending terminal archival
        # backlog already exists and no cadence audit is due, or during a short
        # empty-queue cooldown under dynamic fleets (prevents scanning 2k+ request-index
        # rows every second while legacy_keep retains all replies).
        base_path = self._base_maintenance()
        if self._maintenance_pending and not audit_due and not base_path:
            return
        if (
            not audit_due
            and getattr(self, '_dynamic_fleet', False)
            and now < getattr(self, '_maintenance_empty_cooldown_until', 0.0)
        ):
            return
        r = T.read(self.store, self.p, [self._counters_key])
        row = r.get(self._counters_key)
        require(row is not None, D.REFUSED_PREDECESSOR)
        require(self._audit_error is None, message=self._audit_error or '')
        marker = (row.mod_revision, row.value)
        # A5-07: audit on the cadence even during continuous counter churn.
        # Discovery between audits reads only ids and the terminal reply queue;
        # archive transactions still validate their own complete guarded inputs.
        batch_retire_on = self._two_tier_batch_retire_enabled()
        if audit_due:
            _, live = self._audit_snapshot(r)
            self._maintenance_audited_at = now
        elif (
            self._two_tier_enabled()
            and (self._maintenance_pending or self._two_tier_retire_queue or (batch_retire_on and (now - float(getattr(self, '_maintenance_snap_at', 0.0))) < 10.0))
            and (now - float(getattr(self, '_maintenance_snap_at', 0.0))) < 10.0
        ):
            return
        elif marker != self._maintenance_marker:
            rows, _ = self.store.range_prefix(self.p.key('range/'), revision=r.revision)
            live = {row.key.rsplit('/', 1)[-1] for row in rows}
        else:
            return
        all_req_rows, _ = self.store.range_prefix(self.p.key('request-index/'), revision=r.revision)
        if self._shard_count > 1:
            rows = [
                rq for rq in all_req_rows
                if (parts := self.p.suffix_of(rq.key).split('/')) and len(parts) >= 2 and self._owns_participant(parts[1])
            ]
        else:
            rows = all_req_rows
        legacy_keep = min(int(self.ro['max_outstanding_ranges']), 2) if S.legacy_trunk_home_enabled(self.ro) else 0
        fenced_subjects: set[tuple[str, int]] = set()
        if legacy_keep > 0 or batch_retire_on:
            fence_rows, _ = self.store.range_prefix(self.p.key('fence/'), revision=r.revision)
            for frow in fence_rows:
                fparts = self.p.suffix_of(frow.key).split('/')
                if len(fparts) == 3 and fparts[0] == 'fence' and fparts[2].isdigit():
                    fenced_subjects.add((fparts[1], int(fparts[2])))
        ix_rows_by_key: dict[str, object] = {}
        if legacy_keep > 0 and not batch_retire_on:
            ix_needed: list[str] = []
            for row in rows:
                rparts = self.p.suffix_of(row.key).split('/')
                if len(rparts) == 3 and rparts[2].isdigit():
                    subj = (rparts[1], int(rparts[2]))
                    if subj not in fenced_subjects:
                        ix_needed.append(self.p.key(S.rest('replay', 'index', self.scope(*subj))))
            if ix_needed:
                ix_rows_by_key, _ = self.store.get_many(list(dict.fromkeys(ix_needed)), revision=r.revision)
        pending = []
        for row in rows:
            doc = cbor.decode(row.value)
            replies = doc['replies']
            latest_seq = int(doc['sequence'])
            terminal = []
            terminal_saved = []
            for saved in replies:
                grant = saved['range']
                if grant['range_id'] in live:
                    break  # Only each member's contiguous terminal prefix.
                terminal.append(grant if base_path else saved)
            if batch_retire_on:
                if terminal:
                    rparts = self.p.suffix_of(row.key).split('/')
                    subj = (rparts[1], int(rparts[2])) if len(rparts) == 3 and rparts[2].isdigit() else None
                    is_fenced = subj in fenced_subjects if subj is not None else False
                    keep_newest = 0 if is_fenced else (1 if len(replies) == len(terminal) else 0)
                    limit = len(terminal) - keep_newest
                    for saved in terminal[:max(0, limit)]:
                        g_item = saved['range']
                        if is_fenced or int(saved['request_seq']) < latest_seq or len(replies) >= 2:
                            self._enqueue_two_tier_retire(
                                g_item['participant_id'],
                                int(g_item['incarnation']),
                                int(saved['request_seq']),
                                saved,
                            )
                continue
            if terminal and legacy_keep > 0 and not self._two_tier_enabled():
                rparts = self.p.suffix_of(row.key).split('/')
                subj = (rparts[1], int(rparts[2])) if len(rparts) == 3 and rparts[2].isdigit() else None
                if subj is not None and subj not in fenced_subjects and len(replies) < 6:
                    ix_full = self.p.key(S.rest('replay', 'index', self.scope(*subj)))
                    ix_row = ix_rows_by_key.get(ix_full)
                    ix_val = None if ix_row is None else S.REPLAY_INDEX.decode(ix_row.value)
                    if ix_val is None or (ix_val['occupancy'] + ix_val['reserved_slots']) < self.ro['replay_window_keys'] // 2:
                        terminal = terminal[:-legacy_keep] if len(terminal) > legacy_keep else []
            if terminal:
                pending.append((len(replies), row.key, deque(terminal)))
        # Prioritize learners approaching the 8-reply window cap (len >= 5) first so no
        # learner hits REFUSED_LIMIT, preserving round-robin fairness within each tier.
        if base_path:
            # Default path: plain round-robin by key, exactly as at 589306942.
            plain = [(k, q) for _nrep, k, q in pending]
            ordered = ([x for x in plain if x[0] > self._maintenance_after]
                       + [x for x in plain if x[0] <= self._maintenance_after])
        else:
            urgent = [(k, q) for nrep, k, q in pending if nrep >= 5]
            normal = [(k, q) for nrep, k, q in pending if nrep < 5]
            ordered = (
                [x for x in urgent if x[0] > self._maintenance_after]
                + [x for x in urgent if x[0] <= self._maintenance_after]
                + [x for x in normal if x[0] > self._maintenance_after]
                + [x for x in normal if x[0] <= self._maintenance_after]
            )
        self._maintenance_pending = deque(ordered)
        self._maintenance_marker = marker
        self._maintenance_snap_at = now
        if getattr(self, '_dynamic_fleet', False):
            self._maintenance_empty_cooldown_until = (now + 5.0) if not ordered else 0.0

    def _maintain_retention(self, *, prune_housekeeping: bool = False):
        from mesh.control import replay
        results = []
        for _ in range(self.ro['replay_window_keys']):
            row, _ = self.store.get(self.p.key(self._retention_replay_key))
            if row is None or S.REPLAY_INDEX.decode(row.value)['occupancy'] < self.ro['replay_window_keys']//2:
                break
            out = replay.archive(self.store, self.p, self._retention_replay_scope, guard=self.retention_guard,
                                 binding=self.binding, live_window=self.ro['replay_window_keys'],
                                 service=self._retention_service_name,
                                 supported_policy_versions=self.supported_run_versions)
            results.append(out)
            if not out.ok:
                break
        if prune_housekeeping and self.retention_guard is not None:
            prune_grants_housekeeping_archive(self.store, self.p, guard=self.retention_guard)
        return results

    def maintain(self, *, drain_s=0.5):
        """A5-07 cadence audit; round-robin archival within an active-time budget.

        [DECISION] Start no further range after drain_s; an in-flight guarded
        archive and its receipt housekeeping finish atomically. Service supplies
        maintenance_s/2. Each transaction retains the sealed op/byte/slot limits.
        """
        require(isinstance(drain_s, (int, float)) and 0 < drain_s < float('inf'), D.REFUSED_POLICY)
        if self.retention_guard is None:
            return [T.Outcome(D.RETRY_NOT_LEADER)]
        with self._maintenance_lock:
            _prev_op = self.store.set_op('maintain') if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy) else None
            _tmt0 = monotonic() if _GP.ENABLED else 0.0
            try:
                self._maintenance_snapshot()
            except DynError as exc:
                if _GP.ENABLED and isinstance(self.store, _GP.ProfilingStoreProxy):
                    self.store.set_op(_prev_op)
                return [T.Outcome(exc.status, detail=str(exc))]
            results = []
            refused = []
            deadline = monotonic() + drain_s
            live_win = int(self.ro['replay_window_keys'])
            relay_b_every = min(24, max(8, live_win // 8)) if live_win >= 32 else 1
            if not hasattr(self, '_retention_hk_initialized'):
                self._retention_hk_initialized = False
            if not hasattr(self, '_retention_ops_since_hk'):
                self._retention_ops_since_hk = 0
            if not hasattr(self, '_maintenance_saved_hint'):
                self._maintenance_saved_hint = {}
            is_dyn = bool(getattr(self, '_dynamic_fleet', False))
            try:
                if self._base_maintenance():
                    while monotonic() < deadline:
                        # Keep the retention scope below its threshold between ranges;
                        # a full call must not exhaust its own receipt slots.
                        housekeeping = self._maintain_retention(prune_housekeeping=True)
                        results.extend(housekeeping)
                        if any(not out.ok for out in housekeeping) or not self._maintenance_pending:
                            break
                        key, grants = self._maintenance_pending.popleft()
                        grant = grants[0]
                        out = self.archive_terminal(grant['participant_id'], grant['incarnation'], grant['request_seq'])
                        results.append(out)
                        self._maintenance_after = key
                        if out.ok:
                            grants.popleft()
                            if grants:
                                self._maintenance_pending.append((key, grants))
                        else:
                            refused.append((key, grants))  # Retry next call, without starving other rows.
                    self._maintenance_pending.extend(refused)
                    return results or [T.Outcome(D.OK, result='NOOP')]
                batch_retire_on = self._two_tier_batch_retire_enabled()
                if batch_retire_on:
                    retry_later: list[tuple[str, int, int, dict]] = []
                    fallback_archive: list[tuple[str, int, int, dict]] = []
                    while monotonic() < deadline:
                        batch = self._pop_two_tier_retire_batch(max_items=6)
                        if not batch:
                            break
                        out, _retired, deferred, fallback = self._retire_terminal_batch_two_tier(batch)
                        results.append(out)
                        if out.ok:
                            if deferred:
                                self._requeue_two_tier_retire(deferred, front=True)
                            if fallback:
                                fallback_archive.extend(fallback)
                        else:
                            if len(batch) > 1 and out.status == D.RETRY_UNAVAILABLE:
                                mid = len(batch) // 2
                                self._requeue_two_tier_retire(batch[mid:], front=True)
                                self._requeue_two_tier_retire(batch[:mid], front=True)
                            else:
                                retry_later.extend(batch)
                            if out.status in (D.RETRY_NOT_LEADER, D.WRONG_RUN, D.REFUSED_POLICY):
                                break
                    if retry_later:
                        self._requeue_two_tier_retire(retry_later, front=False)
                    for f_pid, f_inc, f_seq, _f_saved in fallback_archive:
                        if monotonic() >= deadline:
                            self._requeue_two_tier_retire([(f_pid, f_inc, f_seq, _f_saved)], front=False)
                            continue
                        f_out = self.archive_terminal(f_pid, f_inc, f_seq)
                        results.append(f_out)
                    now_p = monotonic()
                    last_ret = float(getattr(self, '_last_ret_housekeeping_at', 0.0))
                    if (now_p - last_ret) >= 30.0:
                        self._last_ret_housekeeping_at = now_p
                        results.extend(self._maintain_retention(prune_housekeeping=True))
                    return results or [T.Outcome(D.OK, result='NOOP')]

                while monotonic() < deadline:
                    # Keep the retention scope below its threshold without doing
                    # an etcd GET on every single archived range when live_window >= 32.
                    if not self._retention_hk_initialized or self._retention_ops_since_hk >= relay_b_every:
                        housekeeping = self._maintain_retention()
                        self._retention_hk_initialized = True
                        self._retention_ops_since_hk = 0
                        results.extend(housekeeping)
                        if any(not out.ok for out in housekeeping):
                            break
                    if not self._maintenance_pending:
                        break
                    key, grants = self._maintenance_pending.popleft()
                    item = grants[0]
                    if isinstance(item, dict) and 'range' in item and 'request_seq' in item:
                        saved_hint = item
                        grant = item['range']
                    else:
                        saved_hint = None
                        grant = item
                    hint_key = (grant['participant_id'], grant['incarnation'], grant['request_seq'])
                    if saved_hint is not None:
                        self._maintenance_saved_hint[hint_key] = saved_hint
                    try:
                        out = self.archive_terminal(grant['participant_id'], grant['incarnation'], grant['request_seq'])
                    finally:
                        self._maintenance_saved_hint.pop(hint_key, None)
                    results.append(out)
                    self._retention_ops_since_hk += 1 if is_dyn else 2
                    self._maintenance_after = key
                    if out.ok:
                        grants.popleft()
                        if grants:
                            self._maintenance_pending.append((key, grants))
                    else:
                        refused.append((key, grants))  # Retry next call, without starving other rows.
                if self._retention_ops_since_hk >= relay_b_every:
                    results.extend(self._maintain_retention())
                    self._retention_ops_since_hk = 0
                self._maintenance_pending.extend(refused)
                now_p = monotonic()
                last_prune = float(getattr(self, '_last_housekeeping_prune_at', 0.0))
                if not self._two_tier_enabled() or (now_p - last_prune) >= 15.0:
                    self._last_housekeeping_prune_at = now_p
                    prune_grants_housekeeping_archive(self.store, self.p, guard=self.retention_guard)
                return results or [T.Outcome(D.OK, result='NOOP')]
            finally:
                if getattr(self, '_grant_record_retention_tokens', 0):  # update_guards hook (sealed only)
                    self.prune_completed_grant_records_by_schedule()
                if _GP.ENABLED:
                    if isinstance(self.store, _GP.ProfilingStoreProxy):
                        self.store.set_op(_prev_op)
                    _GP.PROFILER.observe('maintain.total_ms', (monotonic() - _tmt0) * 1000.0)


_GRANTS_HOUSEKEEPING_ARCHIVE_PREFIXES = (
    'archive-terminal-issue.',
    'archive-terminal-parts.',
    'archive-part.',
    'replay-archive.',
    'aggregate.',
    'member-age.',
    'elect.',
    'release.',
    'expire.',
    'source.',
    'auth.',
    'cohort.',
)


def prune_grants_housekeeping_archive(store, p, *, guard) -> int:
    """Prune aged housekeeping-only grants/0/replay/archive/* pages without touching client receipts."""
    from mesh.control import replay
    return replay.prune_housekeeping_archive(
        store,
        p,
        guard=guard,
        is_housekeeping=lambda q: isinstance(q, str) and q.startswith(_GRANTS_HOUSEKEEPING_ARCHIVE_PREFIXES),
        enabled_fn=replay.grants_archive_prune_enabled,
    )
