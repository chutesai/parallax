"""Native G sizing from the original independently qualified capability cut.

The signed production class policy already binds the measured rate and grant
cap. This adapter adds their source/lease/fence compares to G's original CAS;
an integer throughput callback cannot substitute for it. Its separately signed
T-30 input settlement grants no numerical or productive-work authority.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
import threading
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.identity.owner_capability import CapabilitySubject, verify_data_capability
from mesh.runtime.committed_reads import CommittedReads, CommittedReadCut
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


BUDGET = S.Schema('native-grant-budget', (
    S.F('v', S.UINT, choices=(1,)), *S.context_fields(),
    S.F('participant_id', S.HEX64), S.F('incarnation', S.UINT, check=S._positive),
    S.F('term', S.UINT, check=S._positive), S.F('issued_tokens', S.UINT, check=S._positive),
    S.F('capability_limits_cid', S.CID)))


@dataclass(frozen=True)
class Reservation:
    key: str
    previous: object
    cap: int
    capability_limits_cid: bytes


@dataclass(frozen=True)
class GrantSource:
    cut: object
    assessment: object
    rate: int


def admit_verify_cache_enabled(run_object=None) -> bool:
    """Kill switch MESH_SCALE_CACHE_ADMIT_VERIFY (default ON under open_admission)."""
    raw = os.environ.get("MESH_SCALE_CACHE_ADMIT_VERIFY")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    if run_object is not None:
        from mesh.control import open_admission as OA
        return OA.is_open_admission(run_object)
    return False


class _NativeLearnerTierBatchContext:
    """Batch-scoped native learner-tier resolution context (single cut, single head pin, single get_many)."""

    __slots__ = ('executor', 'run_object', 'cut', 'table', 'mp', 'phys', 'adm_store')

    def __init__(self, *, executor, run_object, cut, table, mp, phys, adm_store):
        self.executor = executor
        self.run_object = run_object
        self.cut = cut
        self.table = table
        self.mp = mp
        self.phys = phys
        self.adm_store = adm_store

    def bind_learner(self, tx, reads, pid, inc, *, verified_learner, issuing=True):
        """Validate a learner from the batch-prefetched rows and pin its rows into ``tx``.

        Validates ALL invariants BEFORE mutating ``tx`` so a refused learner adds zero
        etcd ops and never aborts valid peers in the same batch transaction.
        """
        from mesh.control import learner_tier as _LT, open_admission as OA

        mp = self.mp
        phys = self.phys
        run_object = self.run_object
        rk = OA.revoked_participant_key(pid)
        lfk = S.rest(_LT.PREFIX_LEARNER_FENCE, pid, inc)
        lsk = S.rest(_LT.PREFIX_LEARNER_SESSION, pid)
        pk = S.rest('part', pid)

        rev_row = phys[mp.key(rk)]
        OA.check_revocation_row(rev_row, run_object=run_object, participant_id=pid, incarnation=inc)
        require(phys[mp.key(lfk)] is None, D.REFUSED_AUTH, 'learner incarnation fenced')
        require(phys[mp.key(pk)] is None, D.REFUSED_AUTH, 'Tier-1 member must use member grant path')
        sess_row = phys[mp.key(lsk)]
        require(sess_row is not None, D.REFUSED_AUTH, 'learner active session pointer absent')
        ptr = self.adm_store._decode_session_pointer(sess_row.value, participant_id=pid)
        require(
            int(ptr['incarnation']) == int(inc)
            and bytes(ptr['relay_peer_id']) == bytes(verified_learner.relay_peer_id)
            and int(ptr['session_epoch']) == int(verified_learner.session_epoch)
            and bytes(ptr['session_token']) == bytes(verified_learner.session_token),
            D.REFUSED_TERM,
            'learner session superseded before grant commit',
        )

        name = str(verified_learner.capacity_class)
        require(name in S.PRODUCTION_CLASSES and name in self.table['classes'], D.REFUSED_ROLE)
        row = self.table['classes'][name]
        rate = int(row['measured_tokens_per_s'])
        cap = int(row['grant_token_cap'])
        require(rate > 0 and cap > 0 and cap <= rate * run_object['limits']['grant_target_s'], D.REFUSED_CAPACITY)

        _sk, _ck, bk = self.executor.keys(pid, inc)
        budget = reads.decoded(bk, BUDGET)
        if budget is not None:
            require(
                S.binding_of(budget) == S.binding_of(run_object)
                and (budget['participant_id'], budget['incarnation'], budget['capability_limits_cid'])
                == (pid, inc, run_object['capability_limits']),
                D.REFUSED_BINDING,
            )
        require(issuing or budget is not None, D.REFUSED_PREDECESSOR)

        # All checks passed: pin member rows + native-budget row into tx.
        self.executor._pin(tx, {rk: rev_row, lfk: None, pk: None, lsk: sess_row}, mp)
        tx.row(bk, reads.get(bk))
        return rate, cap, Reservation(bk, budget, cap, run_object['capability_limits'])


class NativeGrantExecution:
    """Concrete read authority; no caller-supplied capability verifier.

    The first native run has one etcd cluster. All capability sources and
    fence absences must be comparable there. Cross-cluster imports need their
    own T58 producer and refuse here instead of comparing a different store.
    """
    def __init__(self, run_object, *, owner_policy, reads, store, selection_secret=None, corpus_source=None,
                 replay_blob=None):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        require(type(owner_policy) is OwnerPolicy and
            owner_policy.raw == S.RUN_OBJECTS.encode(run_object), D.REFUSED_POLICY)
        shape_id = run_object['model']['shape_id']
        valid_shape = (
            shape_id in S.OPTIMIZED_PRODUCTION_SHAPES
            if S.optimized_recipe_enabled(run_object)
            else shape_id == 'fine3_f7168_k10'
        )
        from mesh.control.open_admission import is_open_admission as _is_open_admit
        require(run_object['v'] == 2 and run_object['execution_profile'] == 'production' and
            run_object['rank_count'] == 1 and
            valid_shape and
            ('native_exports_cid' in run_object or _is_open_admit(run_object)) and 'cpu_execution' not in run_object,
            D.REFUSED_POLICY)
        require(type(reads) is CommittedReads, D.REFUSED_AUTH)
        require(format(store.cluster_id, 'x') == owner_policy.cluster_id, D.REFUSED_BINDING)
        self.raw, self.owner_policy = owner_policy.raw, owner_policy
        self.reads, self.store = reads, store
        self.selection_secret, self.corpus_source = selection_secret, corpus_source
        self.replay_blob = replay_blob
        self._cache_lock = threading.Lock()
        self._admit_verify_cache: OrderedDict[tuple[int, bytes], dict] = OrderedDict()
        self._pid_record_id: dict[str, str] = {}
        self._cid_decode_cache: dict[tuple[str, bytes], object] = {}

    @property
    def supports_input_completion(self):
        from mesh.control.native_input_policy import validate
        run = S.RUN_OBJECTS.decode(self.raw)
        if 'native_input_completion' not in run:
            return False
        validate(run)
        return True

    @staticmethod
    def keys(pid, inc):
        return [S.rest('src', 'member', pid), S.rest('source', 'member', pid),
                S.rest('native-budget', pid, inc)]

    @staticmethod
    def _pin(tx, rows, partition):
        other = T.Txn(partition)
        for key, row in rows.items():
            other.row(key, row)
        tx.compares.extend(other.compares)

    def _join(self, cut, revision):
        member = cut.current_participant(cut.participant_id).value
        p = S.Partition(cut.binding['run_id'], 'members')
        key = S.rest('join', cut.participant_id, member['launch_generation'])
        from mesh.runtime.native_training_reads import read_rows
        original = read_rows(self.store, [p.key(key)], revision=revision, budget=cut.budget)[p.key(key)]
        require(original is not None, D.REFUSED_RECEIPT)
        outcome = M.JOIN_OUTCOME.decode(original.value)
        require((outcome['participant_id'], outcome['launch_generation'],
                 outcome['launch_nonce_digest'], outcome['result']) ==
                (cut.participant_id, member['launch_generation'],
                 member['launch_nonce_digest'], 'OK'), D.REFUSED_BINDING)
        artifact_key = S.rest('join-artifact', outcome['join_reply_cid'])
        row = read_rows(self.store, [p.key(artifact_key)], revision=revision, budget=cut.budget)[p.key(artifact_key)]
        require(row is not None, D.REFUSED_RECEIPT)
        value = M.JOIN_ARTIFACT.decode(row.value)
        require(ids.cid(value['join_reply']) == outcome['join_reply_cid'], D.REFUSED_DIGEST)
        return value['join_cert'], p, {key: original, artifact_key: row}

    # Longest wait, inside one grant request, for this relay to adopt the committed head.
    HEAD_CATCH_UP_S = 2.0

    def _wake_head_observer(self):
        """Ask this relay's head observer to fetch and adopt the committed head now."""
        keeper = getattr(getattr(self, 'reads', None), 'keeper', None)
        wake = getattr(getattr(keeper, 'runtime', None), '_head_changed', None)
        if wake is not None:
            try:
                wake.set()
            except Exception:
                pass
        return keeper

    def _cut_for(self, run_object, pid, inc, end, revision):
        """Read cut for one grant, caught up with the committed head when the relay is behind.

        Returns ``(cut, rows)``; ``rows`` holds ``heads/<seq>`` and ``heads/current`` at
        ``revision`` when they were read here (``_head`` then reads nothing again).

        Without a sealed relay tier policy this is exactly ``self.reads._cut(...)``.
        With it: a relay whose adopted head is older than the head committed at ``revision``
        (the one to two seconds between a commit and this relay adopting it) does not refuse
        the learner. It wakes its head observer, waits at most ``HEAD_CATCH_UP_S`` inside the
        request deadline for the adoption, and takes a fresh cut. If the relay is still behind,
        the unchanged ``_head`` check refuses with the retryable ``HEAD_BELOW_FLOOR`` as before.
        Every check of ``_head`` still runs on whichever cut is returned.
        """
        def take():
            return self.reads._cut(binding=S.binding_of(run_object), participant_id=pid,
                                   incarnation=inc, deadline=end)
        cut = take()
        if not isinstance(run_object.get('relay_tier_policy'), dict) or not isinstance(cut, CommittedReadCut):
            return cut, None
        from mesh.runtime.native_training_reads import read_rows
        p = S.Partition(cut.binding['run_id'], 'services')
        keys = [p.key('heads/' + str(cut._head['seq'])), p.key('heads/current')]
        rows = read_rows(self.store, keys, revision=revision, budget=cut.budget)
        current = rows[keys[1]]
        if current is None:
            return cut, rows
        try:
            value = S.HEADS_CURRENT.decode(current.value)
        except DynError:
            return cut, rows
        want = int(value['seq'])
        if (value['term'] <= 0 or value['lineage_id'] != cut.binding['lineage_id']
                or want <= int(cut._head['seq'])):
            return cut, rows
        limit = min(end, time.monotonic() + self.HEAD_CATCH_UP_S)
        while True:
            keeper = self._wake_head_observer()
            adopted = getattr(getattr(keeper, 'acceptor', None), 'adopted', None)
            head = getattr(adopted, 'head', None)
            if isinstance(head, dict) and int(head.get('seq', -1)) >= want:
                return take(), None
            if time.monotonic() >= limit:
                return cut, rows
            time.sleep(0.02)

    def _head(self, tx, cut, revision, *, prefetched_rows=None, budget=None):
        # The CRL, issuer and policy closure must remain the ORIGINAL current
        # committed head in this CAS, even if another relay publishes a newer
        # head after the local closing check and before store.txn.
        p = S.Partition(cut.binding['run_id'], 'services')
        key = 'heads/'+str(cut._head['seq'])
        from mesh.runtime.native_training_reads import read_rows
        current_key = p.key('heads/current')
        if prefetched_rows is not None and p.key(key) in prefetched_rows and current_key in prefetched_rows:
            rows = prefetched_rows
        else:
            rows = read_rows(self.store, [p.key(key), current_key], revision=revision,
                             budget=cut.budget if budget is None else budget)
        head, current = rows[p.key(key)], rows[current_key]
        require(current is not None, D.REFUSED_RECEIPT)
        value = S.HEADS_CURRENT.decode(current.value)
        if head is None:
            # reads.revision predates cut._head when another relay published a newer
            # control head between _commit's initial snapshot and self.reads._cut().
            require(
                value['term'] > 0
                and value['lineage_id'] == cut.binding['lineage_id']
                and int(value['seq']) < int(cut._head['seq']),
                D.REFUSED_RECEIPT,
            )
            raise DynError(
                D.HEAD_BELOW_FLOOR,
                'native grant reads revision predates current committed head',
            )
        if (value['term'] > 0 and value['lineage_id'] == cut.binding['lineage_id']
                and int(value['seq']) > int(cut._head['seq'])):
            # This relay is behind the committed head. The refusal below is retryable;
            # make the retry succeed sooner by adopting the committed head now.
            self._wake_head_observer()
        body = S.CONTROL_HEAD.encode(cut._head)
        require(head.value == body and value['term'] > 0 and
            (value['lineage_id'], value['seq'], value['body_cid'], value['body_digest']) ==
            (cut.binding['lineage_id'], cut._head['seq'], ids.cid(body), ids.sha256(body)),
            D.HEAD_BELOW_FLOOR, 'native grant requires the original committed current head')
        self._pin(tx, {key: head, 'heads/current': current}, p)

    def _head_learner_tier(self, tx, cut, revision, policy_raw, *, prefetched_rows=None, budget=None):
        """Fail-closed head and live-policy check for learner_tier grant batches.

        Under learner_tier, every learner's revocation, fence, session, and part rows are
        read and CAS-pinned live from ``members/`` at ``revision``, while ``run_object``,
        ``cluster_map``, and ``capability_limits`` are sealed at genesis. When
        ``services/policy`` at ``revision`` still equals the verified TRAINING ``policy_raw``
        from ``cut``, advancing ``heads/current`` from unrelated relay/member/grant activity
        must not stall grants behind HeadKeeper's asynchronous head adoption or cause CAS
        conflicts on ``heads/current``. Any policy change, lineage mismatch, term<=0,
        rollback, or missing ``services/policy`` fails closed immediately.
        """
        p = S.Partition(cut.binding['run_id'], 'services')
        key = 'heads/' + str(cut._head['seq'])
        current_key = p.key('heads/current')
        policy_key = p.key('policy')
        from mesh.runtime.native_training_reads import read_rows
        if (
            prefetched_rows is not None
            and p.key(key) in prefetched_rows
            and current_key in prefetched_rows
            and policy_key in prefetched_rows
        ):
            rows = prefetched_rows
        else:
            rows = read_rows(
                self.store,
                [p.key(key), current_key, policy_key],
                revision=revision,
                budget=cut.budget if budget is None else budget,
            )
        head = rows[p.key(key)]
        current = rows[current_key]
        svc_policy = rows.get(policy_key)
        require(current is not None, D.REFUSED_RECEIPT)
        value = S.HEADS_CURRENT.decode(current.value)
        if head is None:
            require(
                value['term'] > 0
                and value['lineage_id'] == cut.binding['lineage_id']
                and int(value['seq']) < int(cut._head['seq']),
                D.REFUSED_RECEIPT,
            )
            raise DynError(
                D.HEAD_BELOW_FLOOR,
                'native grant reads revision predates current committed head',
            )
        body = S.CONTROL_HEAD.encode(cut._head)
        require(
            head.value == body
            and value['term'] > 0
            and value['lineage_id'] == cut.binding['lineage_id'],
            D.HEAD_BELOW_FLOOR,
            'native grant requires a valid committed head in the run lineage',
        )
        cur_seq = int(value['seq'])
        cut_seq = int(cut._head['seq'])
        if cur_seq == cut_seq:
            require(
                (value['body_cid'], value['body_digest']) == (ids.cid(body), ids.sha256(body)),
                D.HEAD_BELOW_FLOOR,
                'native grant requires the original committed current head',
            )
            if svc_policy is not None and policy_raw is not None:
                require(
                    svc_policy.value == policy_raw,
                    D.REFUSED_STATE,
                    'services/policy diverged from grants policy',
                )
                self._pin(tx, {key: head, 'policy': svc_policy}, p)
            else:
                self._pin(tx, {key: head, 'heads/current': current}, p)
            return
        if cur_seq > cut_seq and not (
                svc_policy is not None and policy_raw is not None and svc_policy.value == policy_raw):
            # Behind the committed head across a policy change: the retryable refusal below
            # stands until this relay adopts that head, so ask for the adoption now.
            self._wake_head_observer()
        require(
            cur_seq > cut_seq
            and svc_policy is not None
            and policy_raw is not None
            and svc_policy.value == policy_raw,
            D.HEAD_BELOW_FLOOR,
            'native grant requires the original committed current head',
        )
        self._pin(tx, {key: head, 'policy': svc_policy}, p)

    def resolve(self, tx, reads, run_object, pid, inc, *, now_ms, issuing=True, deadline=None):
        from mesh.control import canon_corpus_policy as _CCP
        _shards = _CCP.grant_shard_count(run_object)
        require(S.RUN_OBJECTS.encode(run_object) == self.raw and reads.partition == tx.p and
            tx.p.domain == 'grants' and reads.partition.partition.isdigit() and
            0 <= int(reads.partition.partition) < _shards, D.REFUSED_POLICY)
        from mesh.control import open_admission as OA
        if OA.is_open_admission(run_object) and (OA.light_heads_enabled(run_object) or 'native_exports_cid' not in run_object):
            return self._resolve_open_admission(
                tx, reads, run_object, pid, inc, now_ms=now_ms, issuing=issuing, deadline=deadline
            )
        from mesh.control.native_learner_roster import admit
        from mesh.control import open_admission as OA
        _rt_ne = getattr(getattr(getattr(self, 'reads', None), 'keeper', None), 'runtime', None)
        _hwm_ne = getattr(_rt_ne, 'open_admission_hwm_path', None)
        _head_ne = getattr(_rt_ne, 'signed_head_open_admit_log_head', None)
        if not callable(_head_ne):
            _head_ne = None
        admit_reader = (
            OA.OpenAdmissionStoreReader(
                self.store, run_object, hwm_path=_hwm_ne, head_log_head_provider=_head_ne,
            )
            if OA.is_enabled(run_object)
            else None
        )
        is_open_admitted = False
        if admit_reader is not None:
            admit_reader.verify_participant(pid, inc, now_ms=now_ms, revision=reads.revision)
            is_open_admitted = True
        else:
            admit(run_object, pid, inc)
        end = time.monotonic() + run_object['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None:
            end = min(end, deadline)
        cut, head_rows = self._cut_for(run_object, pid, inc, end, reads.revision)
        require(type(cut) is CommittedReadCut and S.RUN_OBJECTS.encode(cut._run) == self.raw,
            D.WRONG_RUN)
        if admit_reader is not None:
            cut._open_admission_reader = admit_reader
        with cut.budget.locked(cut._lock):
            self._head(tx, cut, reads.revision, prefetched_rows=head_rows)
            policy = self.owner_policy.check(run_object, reads.get('policy'), cut.blob)
            require(policy['run_status'] == 'TRAINING' and cut.policy().raw == reads.get('policy').value,
                D.REFUSED_STATE)
            if issuing:
                from mesh.control.native_departure_policy import new_work
                new_work(run_object, policy, cut.blob, ((pid, inc),))
            mapping = cbor.decode(cut.blob(run_object['cluster_map_cid']))
            require(all(r['cluster_id'] == self.store.cluster_id for r in mapping['routes']),
                D.RETRY_UNAVAILABLE, 'native class sources require their real same-cluster CAS')
            member = cut.current_participant(pid).value
            require(member['incarnation'] == inc and member['status'] == 'live', D.REFUSED_AUTH)
            name = member['capacity_class']
            from mesh.runtime.fleet_native_registry import inventory
            inv = inventory(cut.blob(run_object['native_exports_cid']), run_object)
            exports = inv['exports']
            legacy_rejoin = (
                S.trunk_authority_of(run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME
                or 'canon_corpus' in run_object
            ) and inc > 1
            in_genesis_exports = any(
                (e['participant_id'], e['capacity_class']) == (pid, name)
                and (e['incarnation'] == inc or (legacy_rejoin and e['incarnation'] == 1))
                for e in exports
            )
            if not in_genesis_exports:
                require(
                    is_open_admitted and any(t['capacity_class'] == name for t in (inv.get('class_templates') or ())),
                    D.REFUSED_ROLE,
                    'native grants require this subject in the signed original initializer inventory or a valid open-admission class template',
                )
            table = S.validate_capability_limits(cut.blob(run_object['capability_limits']), run_object)
            require(name in S.PRODUCTION_CLASSES and name in table['classes'], D.REFUSED_ROLE)
            from mesh.control.native_capability_policy import subject_row
            row = subject_row(table, name, pid, inc, run_object=run_object,
                              admission_reader=admit_reader, now_ms=now_ms)
            subject = CapabilitySubject(pid, inc, member['node_pubkey'], name,
                'cuda' if name == 'spark-gb10-128' else 'mlx-metal', run_object['model']['shape_cid'],
                member['package_digest'], row['hardware_cid'], row['benchmark_cid'])
            certificate, join_home, joins = self._join(cut, reads.revision)
            assessment, rate = verify_data_capability(cut, trust=cut.keeper.trust,
                subject=subject, join_certificate=certificate)
            require(assessment.sources is not None and type(rate) is int and rate > 0 and
                row['grant_token_cap'] <= rate*run_object['limits']['grant_target_s'], D.REFUSED_CAPACITY)
            # Every exact capability input participates in the SAME original
            # G effect. Signed evidence, current CRL and live leases remain
            # checked by the original verifier above, including false owner fit.
            self._pin(tx, joins, join_home)
            if is_open_admitted and admit_reader is not None:
                m_part = S.Partition(run_object['run_id'], 'members')
                admit_row, _ = self.store.get(m_part.key(admit_reader.admit_suffix(pid)), revision=reads.revision)
                revoke_row, _ = self.store.get(m_part.key(admit_reader.revoke_suffix(pid)), revision=reads.revision)
                lh_row, _ = self.store.get(m_part.key(OA.KEY_LOG_HEAD), revision=reads.revision)
                require(admit_row is not None and revoke_row is None, D.REVOKED)
                pin_rows = {admit_reader.admit_suffix(pid): admit_row, admit_reader.revoke_suffix(pid): None}
                if lh_row is not None:
                    pin_rows[OA.KEY_LOG_HEAD] = lh_row
                self._pin(tx, pin_rows, m_part)
            from mesh.runtime.native_training_reads import read_rows
            records = [(S.Partition(run_object['run_id'], domain, partition), key, expected)
                       for domain, partition, key, expected in assessment.sources.records]
            fences = [(S.Partition(run_object['run_id'], proof.domain, proof.partition), S.rest('fence', pid, inc))
                      for proof in assessment.sources.fence_absences]
            physical = read_rows(self.store, [p.key(key) for p, key, _ in records] +
                                 [p.key(key) for p, key in fences], revision=reads.revision, budget=cut.budget)
            sess_key = S.Partition(run_object['run_id'], 'members').key('sess/' + pid)
            for p, key, expected in records:
                actual = physical[p.key(key)]
                if actual is None:
                    if p.domain == 'members' and key == 'sess/' + pid:
                        raise DynError(D.REFUSED_AUTH, 'session record absent')
                    raise DynError(D.REFUSED_PREDECESSOR)
                if actual.value != expected.raw:
                    if p.domain == 'members' and key == 'sess/' + pid:
                        cur = M.SESSION_RECORD.decode(actual.value)
                        old = M.SESSION_RECORD.decode(expected.raw)
                        if cur['participant_id'] != old['participant_id'] or cur['incarnation'] != old['incarnation']:
                            raise DynError(D.WRONG_INCARNATION, 'session incarnation changed')
                        if cur['lease_id'] != old['lease_id'] or actual.lease <= 0 or str(actual.lease) != cur['lease_id']:
                            raise DynError(D.REFUSED_AUTH, 'session lease changed')
                        if cur['training_entitled'] is not True:
                            raise DynError(D.REFUSED_AUTH, 'session training entitlement lost')
                        require(
                            cur['rank_baseline'] == old['rank_baseline']
                            and cur['heartbeat_seq'] >= old['heartbeat_seq']
                            and cur['fresh_until'] >= old['fresh_until'],
                            D.REFUSED_PREDECESSOR,
                        )
                    elif p.domain == 'members' and key == 'owner-evidence/' + pid:
                        cur = S.OWNER_CAPABILITY_SOURCE.decode(actual.value)
                        old = S.OWNER_CAPABILITY_SOURCE.decode(expected.raw)
                        sess_actual = physical.get(sess_key)
                        require(
                            sess_actual is not None
                            and cur['session_digest'] == ids.sha256(sess_actual.value)
                            and cur['source_revision'] >= old['source_revision']
                            and {k: v for k, v in cur.items() if k not in ('session_digest', 'source_revision')}
                                == {k: v for k, v in old.items() if k not in ('session_digest', 'source_revision')},
                            D.REFUSED_PREDECESSOR,
                        )
                    elif p.domain == 'grants' and (key == 'counters' or (key.startswith('s/') and key.endswith('/counters'))):
                        from mesh.data.grants import COUNTERS
                        cur = COUNTERS.decode(actual.value)
                        old = COUNTERS.decode(expected.raw)
                        require(
                            cur['served'] >= old['served']
                            and cur['completed'] >= old['completed']
                            and cur['abandoned'] >= old['abandoned']
                            and cur['allocation_cursor'] >= old['allocation_cursor']
                            and cur['clock_seq'] >= old['clock_seq']
                            and cur['term'] >= old['term'],
                            D.REFUSED_PREDECESSOR,
                        )
                    else:
                        require(False, D.REFUSED_PREDECESSOR)
                self._pin(tx, {key: actual}, p)
                if p.domain == 'members' and key == 'sess/'+pid:
                    session = M.SESSION_RECORD.decode(actual.value)
                    require(actual.lease > 0 and str(actual.lease) == session['lease_id'] and
                        session['fresh_until'] > now_ms and session['training_entitled'], D.REFUSED_AUTH)
                    lease = T.Txn(p).lease(key, actual.lease)
                    tx.compares.extend(lease.compares)
            for p, key in fences:
                require(physical[p.key(key)] is None, D.REFUSED_AUTH)
                self._pin(tx, {key: None}, p)
            sk, ck, bk = self.keys(pid, inc)
            source = reads.decoded(sk, M.SOURCE_MEMBER)
            cursor = reads.decoded(ck, M.PROJECTION_CURSOR)
            term = reads.decoded(S.rest('pterm', pid), M.PARTICIPANT_TERM)
            from mesh.control import native_member_projection
            native_member_projection.pin(self.store, tx, reads, cut, term, now_ms=now_ms)
            require(source is not None and cursor is not None and term is not None and
                (source['participant_id'], source['incarnation'], source['status'], source['role'],
                 source['effect_scope'], source['participant_term'], source['source_digest']) ==
                (pid, inc, 'live', 'trainer', 'participant', member['term'], ids.sha256(
                    cut.current_participant(pid).raw)) and
                source['source_generation'] == term['source_generation'] == cursor['source_generation']
                    >= cursor['floor_generation'] and
                source['source_revision'] == term['source_revision'] == cursor['source_revision'] and
                source['source_digest'] == term['source_digest'] == cursor['source_digest'] and
                source['participant_term'] == term['participant_term'] and
                cursor['source_lineage'] == run_object['lineage_id'] and cursor['source_partition'] == '0' and
                min(source['fresh_until'], cursor['fresh_until']) > now_ms, D.REFUSED_AUTH)
            tx.row(sk, reads.get(sk)).row(ck, reads.get(ck)).row(bk, reads.get(bk))
            budget = reads.decoded(bk, BUDGET)
            if budget is not None:
                require(S.binding_of(budget) == S.binding_of(run_object) and
                    (budget['participant_id'], budget['incarnation'], budget['capability_limits_cid']) ==
                    (pid, inc, run_object['capability_limits']), D.REFUSED_BINDING)
            require(issuing or budget is not None, D.REFUSED_PREDECESSOR)
            cut._participant_fences()
            cut._check_current()
            tx._native_grant_source = GrantSource(cut, assessment, rate)
            return rate, row['grant_token_cap'], Reservation(bk, budget, row['grant_token_cap'],
                                                           run_object['capability_limits'])

    def _ensure_caches(self):
        lock = getattr(self, '_cache_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._cache_lock = lock
            self._admit_verify_cache = OrderedDict()
            self._pid_record_id = {}
            self._cid_decode_cache = {}
        return lock

    def _resolve_open_admission(self, tx, reads, run_object, pid, inc, *, now_ms, issuing=True, deadline=None):
        """Resolve grant capability under validator-quorum open admission (zero pre-sealed identities)."""
        from mesh.control import open_admission as OA
        from mesh.runtime.native_training_reads import read_rows
        end = time.monotonic() + run_object['limits']['rpc_query_deadline_ms'] / 1000
        if deadline is not None:
            end = min(end, deadline)
        cut, head_rows = self._cut_for(run_object, pid, inc, end, reads.revision)
        require(type(cut) is CommittedReadCut and S.RUN_OBJECTS.encode(cut._run) == self.raw,
                D.WRONG_RUN)
        cache_lock = self._ensure_caches()
        use_cache = admit_verify_cache_enabled(run_object)
        cmap_cid = run_object['cluster_map_cid']
        cap_cid = run_object['capability_limits']
        exports_cid = run_object.get('native_exports_cid')
        # Hold runtime._head_lock (cut._lock) ONLY for the tiny in-memory head/policy/blob snapshot;
        # release it BEFORE synchronous etcd read_rows and Ed25519 signature verification so
        # concurrent grant RPCs never starve HeadPublish or heartbeats.
        with cut.budget.locked(cut._lock):
            policy = self.owner_policy.check(run_object, reads.get('policy'), cut.blob)
            require(policy['run_status'] == 'TRAINING' and cut.policy().raw == reads.get('policy').value,
                    D.REFUSED_STATE)
            cut._participant_fences()
            ctrl_log_head_raw = cut._rows.get(('members', '0', OA.KEY_LOG_HEAD))
            with cache_lock:
                mapping = self._cid_decode_cache.get(('cmap', cmap_cid))
                table = self._cid_decode_cache.get(('cap', cap_cid))
                inv = self._cid_decode_cache.get(('exports', exports_cid)) if exports_cid else None
            if mapping is None:
                mapping = cbor.decode(cut.blob(cmap_cid))
                with cache_lock:
                    self._cid_decode_cache[('cmap', cmap_cid)] = mapping
            if table is None:
                table = S.validate_capability_limits(cut.blob(cap_cid), run_object)
                with cache_lock:
                    self._cid_decode_cache[('cap', cap_cid)] = table
            if exports_cid and inv is None:
                from mesh.runtime.fleet_native_registry import inventory
                inv = inventory(cut.blob(exports_cid), run_object)
                with cache_lock:
                    self._cid_decode_cache[('exports', exports_cid)] = inv
        self._head(tx, cut, reads.revision, prefetched_rows=head_rows)
        require(all(r['cluster_id'] == self.store.cluster_id for r in mapping['routes']),
                D.RETRY_UNAVAILABLE, 'native class sources require their real same-cluster CAS')
        mp = S.Partition(run_object['run_id'], 'members')
        ak = OA.admit_key(pid)
        rk = OA.revoked_participant_key(pid)
        lhk = OA.KEY_LOG_HEAD
        pk = S.rest('part', pid)
        ssk = S.rest('sess', pid)
        fk = S.rest('fence', pid, inc)
        read_keys = [ak, rk, lhk, pk, ssk, fk]
        phys = read_rows(
            self.store,
            [mp.key(k) for k in read_keys],
            revision=reads.revision,
            budget=cut.budget,
        )
        rev_row = phys[mp.key(rk)]
        lh_row = phys[mp.key(lhk)]
        OA.check_revocation_row(rev_row, run_object=run_object, participant_id=pid, incarnation=inc)
        admit_row = phys[mp.key(ak)]
        require(admit_row is not None, D.REFUSED_AUTH, 'validator-signed admission record absent')
        _hwm_path = getattr(getattr(getattr(self, 'reads', None), 'keeper', None), 'runtime', None)
        _hwm_path = getattr(_hwm_path, 'open_admission_hwm_path', None)
        _verify_open_admission_log_state(
            store=self.store,
            run_object=run_object,
            pid=pid,
            inc=inc,
            admit_row=admit_row,
            rev_row=rev_row,
            revision=reads.revision,
            head_log_head_raw=ctrl_log_head_raw,
            hwm_path=_hwm_path,
        )
        part_row = phys[mp.key(pk)]
        require(part_row is not None, D.REFUSED_AUTH, 'participant record absent')
        member = M.PARTICIPANT_RECORD.decode(part_row.value)
        require(member['incarnation'] == inc and member['status'] == 'live', D.REFUSED_AUTH)
        name = member['capacity_class']
        if inv is not None:
            in_genesis_exports = any(
                (e['participant_id'], e['capacity_class']) == (pid, name)
                for e in (inv.get('exports') or ())
            )
            if not in_genesis_exports:
                require(
                    any(t['capacity_class'] == name for t in (inv.get('class_templates') or ())),
                    D.REFUSED_ROLE,
                    'native grants require a valid open-admission class template for this class',
                )
        admit_body = None
        cache_key = None
        if use_cache:
            cache_key = (int(admit_row.mod_revision), hashlib.sha256(admit_row.value).digest())
            with cache_lock:
                cached = self._admit_verify_cache.get(cache_key)
                if cached is not None:
                    self._admit_verify_cache.move_to_end(cache_key)
                    admit_body = cached
        if admit_body is not None:
            # Re-check all dynamic invariants live even on verified-signature cache hit.
            require(
                admit_body['participant_id'] == pid
                and admit_body['node_pubkey'] == member['node_pubkey']
                and admit_body['capacity_class'] == name
                and admit_body['incarnation_min'] <= inc <= admit_body['incarnation_max']
                and int(admit_body['expires_at_ms']) > int(now_ms),
                D.REFUSED_AUTH,
                'cached admission record mismatch or expired',
            )
        else:
            admit_body = OA.verify_admission_record(
                admit_row.value,
                run_object=run_object,
                participant_id=pid,
                node_pubkey=member['node_pubkey'],
                incarnation=inc,
                capacity_class=name,
                now_ms=now_ms,
            )
            if use_cache and cache_key is not None:
                with cache_lock:
                    self._admit_verify_cache[cache_key] = admit_body
                    self._admit_verify_cache.move_to_end(cache_key)
                    while len(self._admit_verify_cache) > 8192:
                        self._admit_verify_cache.popitem(last=False)
                    self._pid_record_id[pid] = admit_body['record_id']
        require(phys[mp.key(fk)] is None, D.REFUSED_AUTH, 'incarnation fenced')
        sess_row = phys[mp.key(ssk)]
        require(sess_row is not None, D.REFUSED_AUTH, 'session record absent')
        session = M.SESSION_RECORD.decode(sess_row.value)
        require(
            session['participant_id'] == pid
            and session['incarnation'] == inc
            and sess_row.lease > 0
            and str(sess_row.lease) == session['lease_id']
            and session['fresh_until'] > now_ms
            and session['training_entitled'] is True,
            D.REFUSED_AUTH,
            'session lease absent, expired, or not training_entitled',
        )
        pin_rows = {ak: admit_row, rk: rev_row, pk: part_row, ssk: sess_row, fk: None}
        if lh_row is not None:
            pin_rows[lhk] = lh_row
        self._pin(tx, pin_rows, mp)
        tx.compares.extend(T.Txn(mp).lease(ssk, sess_row.lease).compares)
        require(name in S.PRODUCTION_CLASSES and name in table['classes'], D.REFUSED_ROLE)
        row = table['classes'][name]
        rate = int(row['measured_tokens_per_s'])
        require(rate > 0 and row['grant_token_cap'] <= rate * run_object['limits']['grant_target_s'],
                D.REFUSED_CAPACITY)
        sk, ck, bk = self.keys(pid, inc)
        tx.row(bk, reads.get(bk))
        budget = reads.decoded(bk, BUDGET)
        if budget is not None:
            require(S.binding_of(budget) == S.binding_of(run_object) and
                    (budget['participant_id'], budget['incarnation'], budget['capability_limits_cid']) ==
                    (pid, inc, run_object['capability_limits']), D.REFUSED_BINDING)
        require(issuing or budget is not None, D.REFUSED_PREDECESSOR)
        tx._open_admission_admitted_ms = int(member['admitted_unix_ms'])
        tx._native_grant_source = ('open_admission', cut, rate)
        return rate, row['grant_token_cap'], Reservation(bk, budget, row['grant_token_cap'],
                                                         run_object['capability_limits'])

    def _get_lt_admission_store(self, run_object):
        from mesh.control import learner_tier as _LT
        cache_lock = self._ensure_caches()
        with cache_lock:
            adm = getattr(self, '_lt_admission_store', None)
        if adm is None:
            adm = _LT.LearnerAdmissionStore(self.store, run_object)
            with cache_lock:
                self._lt_admission_store = adm
        return adm

    def prefetch_learner_tier_keys(self, run_object, learner_items) -> list[str]:
        """Return the exact full etcd keys needed by ``prepare_learner_tier_batch`` for single-RTT prefetch.

        Uses the lock-free adopted ``head_cid`` and cached ``_cached_lt_head_cut`` when warm;
        if cold or rotated, returns only the deterministic ``members/`` keys (still saving
        those keys or letting ``prepare_learner_tier_batch`` fall back seamlessly).
        """
        from mesh.control import learner_tier as _LT, open_admission as OA
        if not _LT.is_enabled(run_object):
            return []
        items = list(dict.fromkeys((str(p), int(i)) for p, i in learner_items))
        if not items:
            return []
        full_keys: list[str] = []
        cache_lock = self._ensure_caches()
        keeper = getattr(self.reads, 'keeper', None)
        acceptor = getattr(keeper, 'acceptor', None)
        adopted = getattr(acceptor, 'adopted', None)
        live_head_cid = getattr(adopted, 'head_cid', None) if adopted is not None else None
        with cache_lock:
            cached = getattr(self, '_cached_lt_head_cut', None)
            if cached is not None and (
                (len(cached) >= 5 and cached[4])
                or (live_head_cid is not None and cached[0] == live_head_cid)
            ):
                cut = cached[2]
                sp = S.Partition(cut.binding['run_id'], 'services')
                full_keys.append(sp.key('heads/' + str(cut._head['seq'])))
                full_keys.append(sp.key('heads/current'))
                full_keys.append(sp.key('policy'))
        mp = S.Partition(run_object['run_id'], 'members')
        for pid_i, inc_i in items:
            full_keys.extend([
                mp.key(OA.revoked_participant_key(pid_i)),
                mp.key(S.rest(_LT.PREFIX_LEARNER_FENCE, pid_i, inc_i)),
                mp.key(S.rest(_LT.PREFIX_LEARNER_SESSION, pid_i)),
                mp.key(S.rest('part', pid_i)),
            ])
        return list(dict.fromkeys(full_keys))

    def prepare_learner_tier_batch(
        self,
        tx,
        reads,
        run_object,
        learner_items,
        *,
        now_ms,
        issuing=True,
        deadline=None,
        prefetched_phys=None,
    ):
        """Hoist head cut, head CAS pin, policy/table check, and member-row reads ONCE per grant batch.

        Caches the verified ``CommittedReadCut`` + policy/table closure across batches while
        ``keeper.acceptor.adopted.head_cid`` and ``reads.get('policy').value`` are unchanged,
        eliminating repeated ``_head_lock`` acquisitions and Ed25519 head re-verifications.
        Still reads and CAS-pins ``heads/<seq>``, ``heads/current``, and all learners' member
        rows together in ONE single etcd ``get_many`` RTT (failing closed and invalidating the
        cache immediately if etcd's committed head rotated).
        """
        from mesh.control import learner_tier as _LT, open_admission as OA
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.native_training_reads import read_rows

        from mesh.control import canon_corpus_policy as _CCP
        _shards = _CCP.grant_shard_count(run_object)
        require(
            S.RUN_OBJECTS.encode(run_object) == self.raw
            and reads.partition == tx.p
            and tx.p.domain == 'grants'
            and reads.partition.partition.isdigit()
            and 0 <= int(reads.partition.partition) < _shards,
            D.REFUSED_POLICY,
        )
        require(_LT.is_enabled(run_object), D.REFUSED_POLICY, 'learner_tier not enabled')
        items = list(dict.fromkeys((str(p), int(i)) for p, i in learner_items))
        require(bool(items), D.REFUSED_BINDING, 'empty learner batch')
        pid0, inc0 = items[0]
        end = time.monotonic() + run_object['limits']['rpc_query_deadline_ms'] / 1000
        if deadline is not None:
            end = min(end, deadline)
        batch_budget = ReadBudget(end)
        cache_lock = self._ensure_caches()
        policy_row = reads.get('policy')
        policy_raw = None if policy_row is None else policy_row.value

        keeper = getattr(self.reads, 'keeper', None)
        acceptor = getattr(keeper, 'acceptor', None)
        adopted = getattr(acceptor, 'adopted', None)
        live_head_cid = getattr(adopted, 'head_cid', None) if adopted is not None else None

        cut = None
        table = None
        if policy_raw is not None:
            with cache_lock:
                cached = getattr(self, '_cached_lt_head_cut', None)
                if (
                    cached is not None
                    and cached[1] == policy_raw
                    and ((len(cached) >= 5 and cached[4]) or (live_head_cid is not None and cached[0] == live_head_cid))
                ):
                    cut, table = cached[2], cached[3]

        if cut is None:
            cut = self.reads._cut(
                binding=S.binding_of(run_object),
                participant_id=pid0,
                incarnation=inc0,
                deadline=end,
            )
            require(type(cut) is CommittedReadCut and S.RUN_OBJECTS.encode(cut._run) == self.raw, D.WRONG_RUN)
            cmap_cid = run_object['cluster_map_cid']
            cap_cid = run_object['capability_limits']
            # Hold cut._lock ONLY for the tiny in-memory policy/cid snapshot; release BEFORE etcd RPCs.
            with cut.budget.locked(cut._lock):
                policy = self.owner_policy.check(run_object, policy_row, cut.blob)
                require(
                    policy['run_status'] == 'TRAINING' and cut.policy().raw == policy_raw,
                    D.REFUSED_STATE,
                )
                with cache_lock:
                    mapping = self._cid_decode_cache.get(('cmap', cmap_cid))
                    table = self._cid_decode_cache.get(('cap', cap_cid))
                if mapping is None:
                    mapping = cbor.decode(cut.blob(cmap_cid))
                    with cache_lock:
                        self._cid_decode_cache[('cmap', cmap_cid)] = mapping
                if table is None:
                    table = S.validate_capability_limits(cut.blob(cap_cid), run_object)
                    with cache_lock:
                        self._cid_decode_cache[('cap', cap_cid)] = table
            require(
                all(r['cluster_id'] == self.store.cluster_id for r in mapping['routes']),
                D.RETRY_UNAVAILABLE,
                'native class sources require their real same-cluster CAS',
            )
            cut_hcid = getattr(cut, 'head_cid', None)
            if cut_hcid is not None and policy_raw is not None:
                with cache_lock:
                    self._cached_lt_head_cut = (cut_hcid, policy_raw, cut, table)

        # Fetch [heads/<seq>, heads/current, services/policy] AND all learners'
        # [revoked, learner-fence, learner-session, part] rows together in ONE single
        # etcd get_many RTT (outside cut._lock).
        sp = S.Partition(cut.binding['run_id'], 'services')
        head_seq_full = sp.key('heads/' + str(cut._head['seq']))
        head_cur_full = sp.key('heads/current')
        svc_policy_full = sp.key('policy')
        mp = S.Partition(run_object['run_id'], 'members')
        full_keys: list[str] = [head_seq_full, head_cur_full, svc_policy_full]
        for pid_i, inc_i in items:
            full_keys.extend([
                mp.key(OA.revoked_participant_key(pid_i)),
                mp.key(S.rest(_LT.PREFIX_LEARNER_FENCE, pid_i, inc_i)),
                mp.key(S.rest(_LT.PREFIX_LEARNER_SESSION, pid_i)),
                mp.key(S.rest('part', pid_i)),
            ])
        dedup_full_keys = list(dict.fromkeys(full_keys))
        if prefetched_phys is not None and all(k in prefetched_phys for k in dedup_full_keys):
            phys = prefetched_phys
        else:
            phys = read_rows(
                self.store,
                dedup_full_keys,
                revision=reads.revision,
                budget=batch_budget,
            )
        try:
            self._head_learner_tier(
                tx,
                cut,
                reads.revision,
                policy_raw,
                prefetched_rows=phys,
                budget=batch_budget,
            )
            svc_policy_row = phys.get(svc_policy_full)
            if svc_policy_row is not None and policy_raw is not None and svc_policy_row.value == policy_raw:
                cut_hcid = getattr(cut, 'head_cid', None)
                if cut_hcid is not None:
                    with cache_lock:
                        self._cached_lt_head_cut = (cut_hcid, policy_raw, cut, table, True)
        except DynError as exc:
            # Never clear _cached_lt_head_cut on HEAD_BELOW_FLOOR/HEAD_STALE when keeper's
            # live_head_cid is unchanged: doing so forces repeated reads._cut() calls on the
            # same stale head_cid, holding HeadKeeper._lock and starving background adoption
            # of the newer head. When keeper adopts the new head, live_head_cid automatically
            # mismatches cached[0] and refreshes cut cleanly in one shot.
            if exc.status == D.REFUSED_RECEIPT:
                with cache_lock:
                    self._cached_lt_head_cut = None
            raise
        adm_store = self._get_lt_admission_store(run_object)
        tx._native_grant_source = ('open_admission_budget', cut, batch_budget)
        return _NativeLearnerTierBatchContext(
            executor=self,
            run_object=run_object,
            cut=cut,
            table=table,
            mp=mp,
            phys=phys,
            adm_store=adm_store,
        )

    def resolve_learner_tier(
        self,
        tx,
        reads,
        run_object,
        pid,
        inc,
        *,
        verified_learner,
        now_ms,
        issuing=True,
        deadline=None,
    ):
        """Resolve and CAS-pin grant capability for a two-tier learner (Item 4).

        Runs the same head/policy/TRAINING/cluster-map/capability_limits/native-budget
        checks and reservation CAS as ``_resolve_open_admission``, while pinning
        Tier-2 revocation absence, fence absence, Tier-1 part absence, and live
        ``learner-session/<pid>`` equality inside the SAME grant transaction.
        """
        batch_ctx = self.prepare_learner_tier_batch(
            tx,
            reads,
            run_object,
            [(pid, inc)],
            now_ms=now_ms,
            issuing=issuing,
            deadline=deadline,
        )
        rate, cap, reservation = batch_ctx.bind_learner(
            tx,
            reads,
            pid,
            inc,
            verified_learner=verified_learner,
            issuing=issuing,
        )
        # Preserve prepare_learner_tier_batch()'s ('open_admission_budget', cut, batch_budget)
        # so before_commit() checks THIS request's fresh budget rather than the cached cut's
        # original (expired) budget.
        return rate, cap, reservation

    @staticmethod
    def before_commit(tx):
        from mesh.identity.owner_capability import CapabilityAssessment
        source = getattr(tx, '_native_grant_source', None)
        if type(source) is tuple and len(source) == 3 and source[0] == 'open_admission_budget':
            _, cut, batch_budget = source
            require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
            batch_budget.check()
            return
        if type(source) is tuple and len(source) == 3 and source[0] == 'open_admission':
            _, cut, _rate = source
            require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
            cut.budget.check()
            return
        require(type(source) is GrantSource and type(source.cut) is CommittedReadCut and
            type(source.assessment) is CapabilityAssessment and source.assessment._cut is source.cut,
            D.REFUSED_AUTH)
        cut = source.cut
        cut.budget.check()
        require(source.assessment.data_throughput(cut.participant_id, cut.incarnation) == source.rate,
            D.REFUSED_CAPACITY)
        cut._participant_fences()
        cut._check_current()

    @staticmethod
    def reserve(tx, run_object, pid, inc, reservation, tokens):
        require(type(reservation) is Reservation and type(tokens) is int and
            0 < tokens <= reservation.cap, D.REFUSED_CAPACITY)
        old = reservation.previous
        value = dict(v=1, **S.binding_of(run_object), participant_id=pid, incarnation=inc,
            term=1 if old is None else M.successor(old['term']),
            issued_tokens=tokens+(0 if old is None else old['issued_tokens']),
            capability_limits_cid=reservation.capability_limits_cid)
        tx.put(reservation.key, BUDGET.encode(value))


def _verify_open_admission_log_state(
    *,
    store,
    run_object,
    pid: str,
    inc: int,
    admit_row,
    rev_row,
    revision: int | None = None,
    head_log_head_raw: bytes | None = None,
    hwm_path=None,
) -> None:
    """Enforce H3 tamper-evident admission/revocation log consistency on open-admission grants."""
    from mesh.control import open_admission as OA
    reader = OA.OpenAdmissionStoreReader(
        store,
        run_object,
        head_log_head_provider=(lambda: head_log_head_raw) if head_log_head_raw is not None else None,
        hwm_path=hwm_path,
    )
    _head_doc, log_state = reader.verify_log_integrity(revision=revision)
    if log_state is None:
        return
    st = log_state.get(pid)
    if st is None:
        if _head_doc is not None:
            raise DynError(D.REFUSED_DIGEST, 'participant admission absent from validator-signed log')
        return
    if bytes(st.get('revoke_digest') or OA.ZERO_DIGEST) != OA.ZERO_DIGEST:
        min_inc = int(st.get('revoke_min_incarnation', 1))
        if rev_row is None:
            raise DynError(D.REVOKED, 'revocation row deleted from store (tamper detected by signed log)')
        if ids.sha256(rev_row.value) != bytes(st['revoke_digest']):
            raise DynError(D.REVOKED, 'revocation row digest mismatch against signed log')
        if int(inc) >= min_inc:
            raise DynError(D.REVOKED, 'participant revoked in validator-signed log')
    expected_admit = bytes(st.get('admit_digest') or OA.ZERO_DIGEST)
    if expected_admit != OA.ZERO_DIGEST:
        if admit_row is None or ids.sha256(admit_row.value) != expected_admit:
            raise DynError(D.REFUSED_DIGEST, 'admission record rollback or tamper detected against signed log')


class _NativeKeeper:
    def __init__(self, runtime):
        self.runtime, self._lock = runtime, runtime._head_lock

    @property
    def trust(self):
        return self.runtime.trust

    @property
    def acceptor(self):
        return self.runtime.acceptor

    def current(self):
        return self.runtime.current_head()


def for_runtime(runtime, owner_policy):
    """Installed relay composition over its original current adoption/trust."""
    def corpus(cid, count, **kwargs):
        # Resolve lazily: G is constructed before the original production
        # composition has finished mounting its bounded corpus reader.
        composition = getattr(runtime, 'composition', None)
        require(composition is not None, D.RETRY_UNAVAILABLE)
        return composition.read_corpus_tile(cid, **kwargs)
    def selection_secret():
        inputs = getattr(getattr(runtime, 'composition', None), 'inputs', None)
        return getattr(getattr(inputs, 'verification', None), 'selection_secret', None)
    return NativeGrantExecution(runtime.ro, owner_policy=owner_policy, store=runtime.store,
        reads=CommittedReads(_NativeKeeper(runtime), fetch=runtime.sink.required_get),
        selection_secret=selection_secret, corpus_source=corpus,
        replay_blob=getattr(runtime, '_publication_blob', None))
