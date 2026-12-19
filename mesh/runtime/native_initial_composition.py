"""Original relay elections and opening source for signed native initialization."""
import os

from mesh.control import schema as S, txn as T
from mesh.control.services import ElectedService
from mesh.control.services.native_initial_ownership import NativeInitialization, NativeInitialOwnership, ORIGIN, receipt
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def cleanup_witness_keys(store, partition, witness_suffixes, *, leader_compares=()) -> None:
    """Best-effort removal of paged-genesis witness keys (guarded by leader compares when given)."""
    from mesh.control.client import Delete

    suffixes = [str(s) for s in (witness_suffixes or ()) if str(s)]
    if not suffixes:
        return
    lead = list(leader_compares or ())
    chunk_sz = max(1, 90 - len(lead))
    for idx in range(0, len(suffixes), chunk_sz):
        chunk = suffixes[idx : idx + chunk_sz]
        ops = [Delete(partition.key(s)) for s in chunk]
        try:
            store.txn(lead, ops)
        except Exception:  # noqa: BLE001 - cleanup must not mask original refusal
            pass


def commit_paged_lease_checks(
    store,
    partition,
    lease_pins,
    *,
    max_inline: int = 48,
    page_size: int = 64,
    leader_compares=(),
    witness_suffixes_out: list[str] | None = None,
):
    """Verify owner auth leases inside committing transactions under the 100-op txn cap.

    1. Deduplicates ONLY identical ``Cmp`` predicates (never collapsing distinct auth
       keys that happen to share a lease ID, so deleting one auth row is still caught).
    2. If all distinct predicates fit within ``max_inline``, returns ``(unique, [])``
       so every check rides atomically inside the single genesis commit txn.
    3. Otherwise commits leading pages as leader-guarded witness-write transactions
       (each strictly ``<= 100`` ops: ``leader_compares + chunk + Put(witness)``), binds
       each witness page's ``MOD`` revision into the returned ``inline`` compares,
       records every witness suffix in ``witness_suffixes_out`` so the final commit
       atomically deletes them, and returns ``(inline, overflow)`` so the guarded
       commit verifies ``overflow`` at the exact commit revision before projecting GENESIS.
    """
    from mesh.control.client import Cmp, Put

    unique = list(dict.fromkeys(lease_pins))
    limit = max(1, int(max_inline))
    if len(unique) <= limit:
        return unique, []
    lead = list(leader_compares)
    chunk_sz = max(1, min(90 - len(lead) - 1, int(page_size)))
    overflow = unique[:-limit]
    inline = list(unique[-limit:])
    written_suffixes: list[str] = []
    for page_idx, idx in enumerate(range(0, len(overflow), chunk_sz)):
        chunk = overflow[idx : idx + chunk_sz]
        witness_suffix = f"opening-lease-check/{page_idx}"
        witness_key = partition.key(witness_suffix)
        res = store.txn(
            [*lead, *chunk],
            [Put(witness_key, f"{page_idx}:{len(chunk)}".encode())],
        )
        if not bool(getattr(res, "succeeded", False)):
            cleanup_witness_keys(store, partition, written_suffixes, leader_compares=lead)
            require(
                False,
                D.REFUSED_AUTH,
                "owner lease expired, auth row missing, or leader lost during paged genesis commit",
            )
        written_suffixes.append(witness_suffix)
        inline.append(Cmp(witness_key, "MOD", "EQUAL", int(res.revision)))
    if witness_suffixes_out is not None:
        witness_suffixes_out.extend(written_suffixes)
    return inline, overflow


def verify_lease_pins_at_revision(
    store,
    overflow_pins,
    *,
    revision: int,
    page_size: int = 64,
) -> None:
    """Re-verify every paged-out auth lease pin at the exact etcd commit ``revision``."""
    pins = list(overflow_pins)
    if not pins:
        return
    rev = int(revision)
    chunk_sz = max(1, min(90, int(page_size)))
    for idx in range(0, len(pins), chunk_sz):
        chunk = pins[idx : idx + chunk_sz]
        keys = [c.key for c in chunk]
        rows, _actual_rev = store.get_many(keys, revision=rev)
        for cmp_op in chunk:
            row = rows.get(cmp_op.key)
            require(
                row is not None and int(row.lease) == int(cmp_op.value),
                D.REFUSED_AUTH,
                f"owner lease expired before commit revision {rev}: {cmp_op.key}",
            )


def _block_groups(run):
    block_count = run['geometry']['B']
    return block_count, (block_count + 15) // 16


def _active_block_groups(run):
    active = S.active_owner_blocks(run)
    grouped = {}
    for b in active:
        grouped.setdefault(b // 16, []).append(b)
    return active, tuple((g, tuple(bs)) for g, bs in sorted(grouped.items()))


def requires_opening_ceremony(
    run,
    participant_id,
    incarnation,
    *,
    open_admission_record=None,
    admission_reader=None,
    now_ms=None,
):
    """Return True if subject is a founding owner required for OPENING -> GENESIS.

    Returns False for signed reserved learners and verified validator-admitted
    open joiners (a joiner never needs the opening ceremony). Fails closed with
    D.REFUSED_CAPACITY for any unadmitted identity.
    """
    init = run.get('native_initialization') if isinstance(run, dict) else None
    if isinstance(init, dict):
        for row in init.get('owners') or ():
            if row.get('participant_id') == participant_id:
                return True
    if S.is_native_reserved(run, participant_id, incarnation):
        return False
    from mesh.control import open_admission as OA
    if OA.is_enabled(run):
        if open_admission_record is not None:
            require(
                type(open_admission_record) is dict
                and open_admission_record.get('participant_id') == participant_id
                and open_admission_record.get('binding') == S.binding_of(run)
                and open_admission_record['incarnation_min'] <= int(incarnation) <= open_admission_record['incarnation_max'],
                D.REFUSED_CAPACITY,
                'open admission record does not authorize this subject',
            )
            return False
        if admission_reader is not None:
            admission_reader.verify_participant(participant_id, incarnation, now_ms=now_ms)
            return False
    require(False, D.REFUSED_CAPACITY, 'participant is neither a founding owner nor an admitted joiner')


def opening_work(runtime):
    """Find work for the supervisor without taking its election while owners publish.

    A nonempty result is only a scheduling hint. The elected writer rereads
    the origin, the complete groups and their original receipts.
    """
    own = S.Partition(runtime.ro['run_id'], 'ownership')
    services = runtime.services_partition
    _, active_groups = _active_block_groups(runtime.ro)
    groups = [own.key(S.rest('native-initial-group', g)) for g, _ in active_groups]
    policy = services.key('policy')
    source = services.key('opening-source')
    origin = own.key(ORIGIN)
    member_policy = S.Partition(runtime.ro['run_id'], 'members').key('policy')
    rows, _ = runtime.store.get_many([policy, member_policy, source, origin, *groups])
    require(rows[policy] is not None, D.RETRY_UNAVAILABLE)
    current = S.POLICY_COPIES.decode(rows[policy].value)
    require(S.binding_of(current) == S.binding_of(runtime.ro), D.WRONG_RUN)
    if current['run_status'] != 'OPENING':
        # GENESIS still needs the full READY decision. At later states v2
        # reconcile only checks T-47's exact members/0 policy copy. An unrelated
        # Supervisor tick need not reopen the original E inventory to do that.
        if (current['run_status'] != 'GENESIS' and rows[member_policy] is not None
                and rows[member_policy].value == rows[policy].value):
            return None
        return 'reconcile'
    if rows[source] is None:
        return 'origin' if rows[origin] is not None else None
    require(rows[origin] is not None, D.REFUSED_RECEIPT)
    for (group, group_blocks), key in zip(active_groups, groups, strict=True):
        row = rows[key]
        if row is None:
            return None
        value = S.NATIVE_INITIAL_GROUP.decode(row.value)
        require(value['group'] == group and S.binding_of(value) == S.binding_of(runtime.ro)
                and value['inventory_cid'] == runtime.ro['native_exports_cid'], D.REFUSED_BINDING)
        if len(value['heads']) < len(group_blocks):
            return None
    return 'reconcile'


def local_verifier(runtime, service):
    """Resolve the elected verifier on the relay that owns its publication bytes."""
    from mesh.control.services.native_initial_verifier import NativeInitialVerifier
    election = getattr(getattr(runtime, 'composition', None), 'native_first_verifier', None)
    actor = None if election is None else election.authority
    require(type(actor) is NativeInitialVerifier, D.RETRY_NOT_LEADER)
    require(actor.store is runtime.store is service.store and actor.p == service.p
            and actor.initial.policy.signed == service.owner_policy.signed, D.REFUSED_BINDING)
    require(actor.service.disk is service.disk, D.RETRY_NOT_LEADER,
            'native verifier is elected on another physical publication store')
    return actor


def elected(composition, *, verifier=False):
    r=composition.runtime
    if verifier:
        from mesh.control.services.native_initial_verifier import NativeInitialVerifier
        actor, role = NativeInitialVerifier, 'replicas'
    else:
        actor, role = NativeInitialOwnership, 'planner'
    election=r.service_election('ownership',role)
    if election is None:return None
    initial=NativeInitialization(r.ro,owner_policy=composition.owner_policy,fetch=r._publication_blob)
    def build(guard):
        from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
        services=[getattr(ctx,'publication_service',None) for ctx in composition._contexts]
        service=next((s for s in services if type(s) is PublicationService and s.store is r.store
            and s.ro == r.ro and s.p == election.p),None)
        require(service is not None,D.RETRY_UNAVAILABLE,'original native publication context unavailable')
        return actor(r.store,election.p,guard,r.ro,initialization=initial,
                                      clock=r.clock,service=service)
    return ElectedService(election,r.ro,build,candidate_check=r._assert_relay,
                           idle_replays=True,idle_poll_s=2)


class NativeOpeningSources:
    """One original persisted origin, consumed by the existing OpeningService."""
    def __init__(self, composition):
        self.c,self.r=composition,composition.runtime
        self.p=S.Partition(self.r.ro['run_id'],'services')
        self.own=S.Partition(self.r.ro['run_id'],'ownership')
        self.initial=NativeInitialization(self.r.ro,owner_policy=composition.owner_policy,
                                          fetch=self.r._publication_blob)

    def publication_service(self):
        from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
        service = next((ctx.publication_service for ctx in self.c._contexts
            if type(getattr(ctx, 'publication_service', None)) is PublicationService
            and ctx.publication_service.store is self.r.store and ctx.publication_service.p == self.own
            and ctx.publication_service.owner_policy.signed == self.initial.policy.signed), None)
        require(service is not None, D.RETRY_UNAVAILABLE, 'native opening requires its ownership home')
        return service

    def members(self, rows, *, revision, now_ms, tx=None):
        """Measure eligible owners against the actual ownership-home projection."""
        from mesh.control import members as M
        from mesh.control.client import Cmp, prefix_end
        from mesh.runtime.native_ready_publication import keys
        service = self.publication_service()
        members = S.Partition(self.r.ro['run_id'], 'members')
        homes = {(row['domain'], row['partition']): row['cluster_id'] for row in self.r.plan.cluster_map['routes']}
        require(all(homes.get((p.domain, p.partition)) == self.r.store.cluster_id
                    for p in (members, self.own, self.p)), D.REFUSED_BINDING)
        roster = {(e['participant_id'], e['incarnation']):block for block, e in self.initial.owners.items()}
        require(0 < revision < (1 << 63)-1, D.REFUSED_PREDECESSOR)
        prefix = members.key('part/')
        part_end = prefix_end(prefix.encode()).decode()
        sorted_rows = sorted(rows, key=lambda item: item.key)
        compact_census = len(sorted_rows) > 16
        inventory, count = [], 0
        pins = [Cmp(prefix, 'MOD' if compact_census else 'CREATE', 'LESS', revision+1, range_end=part_end)]
        owner_part_pins = []
        owner_auth_compares = []
        owner_lease_pins = []
        policy_compares = []
        for row in sorted_rows:
            rec = M.PARTICIPANT_RECORD.decode(row.value)
            pid, inc = rec['participant_id'], rec['incarnation']
            require(row.key == members.key('part/'+pid), D.REFUSED_BINDING)
            require(0 < row.mod_revision <= revision, D.REFUSED_PREDECESSOR)
            if not compact_census:
                pins.append(Cmp(row.key, 'MOD', 'EQUAL', row.mod_revision))
            inventory.append([row.key, row.value])
            if (pid, inc) not in roster or rec['status'] != 'live' or not rec['owner_eligibility']:
                continue
            require(not rec.get('pending_revoke_id'), D.REVOKED)
            names = ['policy', *service.auth_keys(pid, inc), *keys(pid)]
            observed, actual_revision = self.r.store.get_many([self.own.key(k) for k in names], revision=revision)
            require(actual_revision == revision, D.REFUSED_PREDECESSOR)
            reads = T.Reads(self.own, revision, observed)
            self.initial.policy.check(self.r.ro, reads.get('policy'), service._cpu_source_blob)
            require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'OPENING', D.REFUSED_POLICY)
            authority = T.Txn(self.own).row('policy', reads.get('policy'))
            if not policy_compares:
                policy_compares = list(authority.compares)
            actual = self.initial.authorize(service, authority, reads, roster[pid, inc], checked_ms=now_ms)
            require(M.PARTICIPANT_RECORD.encode(actual) == row.value, D.REFUSED_AUTH)
            if compact_census:
                owner_part_pins.append(Cmp(row.key, 'MOD', 'EQUAL', row.mod_revision))
            owner_auth_compares.extend(authority.compares)
            auth_row = reads.get(S.rest('auth', pid, inc))
            require(auth_row is not None and auth_row.lease > 0, D.REFUSED_AUTH)
            owner_lease_pins.append(Cmp(auth_row.key, 'LEASE', 'EQUAL', auth_row.lease))
            count += 1
        if count <= 2:
            pins.extend(owner_part_pins)
            pins.extend(owner_auth_compares)
        else:
            # Collapse per-owner ownership-home predicates into bounded prefix
            # MOD/CREATE guards plus each qualified owner's leased auth guard.
            if len(owner_part_pins) <= 16:
                pins.extend(owner_part_pins)
            pins.extend(policy_compares)
            fence_prefix = self.own.key('fence/')
            pins.append(Cmp(fence_prefix, 'CREATE', 'LESS', revision+1,
                            range_end=prefix_end(fence_prefix.encode()).decode()))
            for suffix in ('pterm/', 'owner-eligibility/', 'src/member/', 'source/member/', 'auth/'):
                own_prefix = self.own.key(suffix)
                pins.append(Cmp(own_prefix, 'MOD', 'LESS', revision+1,
                                range_end=prefix_end(own_prefix.encode()).decode()))
            if tx is not None and os.environ.get('MESH_OPENING_BOUNDED_GENESIS_TXN', '1') != '0':
                witness_suffixes: list[str] = []
                inline_leases, overflow_leases = commit_paged_lease_checks(
                    self.r.store,
                    self.p,
                    owner_lease_pins,
                    max_inline=48,
                    page_size=64,
                    leader_compares=getattr(tx, '_leader_compares', ()),
                    witness_suffixes_out=witness_suffixes,
                )
                pins.extend(inline_leases)
                for ws in witness_suffixes:
                    tx.delete(ws)
                if witness_suffixes:
                    tx._witness_suffixes = list(witness_suffixes)
                if overflow_leases:
                    tx._overflow_lease_pins = list(overflow_leases)
            else:
                pins.extend(owner_lease_pins)
        if tx is not None:
            require(tx.p == self.p, D.REFUSED_BINDING)
            tx.compares.extend(dict.fromkeys(pins))
        return count, ids.sha256(cbor.encode(inventory))

    def ready_source_revisions(self, index, ceiling):
        """Resolve the physical source revisions proved by the T58 snapshot import."""
        from mesh.control.genesis import verify_cluster_map
        from mesh.runtime.fleet_native_objects import checked
        run = self.r.ro
        raw = checked(self.r._publication_blob, index['source_vector_cid'])
        require(ids.sha256(raw) == index['source_vector_digest'], D.REFUSED_DIGEST)
        entries = cbor.decode(raw)
        require(S.source_vector_bytes(entries) == raw, D.REFUSED_DIGEST)
        routes = verify_cluster_map(self.r.plan.cluster_map, run, self.r.plan.route_spec)['routes']
        homes = {(r['domain'], r['partition']):r['cluster_id'] for r in routes}
        revisions = {(e['domain'], e['partition']):e['revision'] for e in entries}
        require(revisions.keys() == homes.keys() and len(revisions) == len(entries)
                and all(e['lineage_id'] == run['lineage_id'] for e in entries), D.REFUSED_BINDING)
        parts = [self.own, self.p, S.Partition(run['run_id'], 'members')]
        if run.get('native_trunk_model', {}).get('v') in (3, 4, 5):
            parts.append(S.Partition(run['run_id'], 'placement'))
        for part in parts:
            key = (part.domain, part.partition)
            require(homes[key] == self.r.store.cluster_id and 0 < revisions[key] <= ceiling,
                    D.REFUSED_PREDECESSOR, 'opening source revision outside the original home')
        return revisions

    def ready_fences(self, proof, *, revision):
        """Conjoin every ready holder's fence absence with the original mutation.

        A present fence not seen in the historical range must have a later
        CREATE revision, including a deleted and recreated key. One range per
        signed home suffices, independently of the number of holders.
        """
        from mesh.control.client import Cmp, prefix_end
        from mesh.control.genesis import verify_cluster_map
        run = self.r.ro
        S.READINESS_PROOF.validate(proof)
        blocks = list(S.active_owner_blocks(run))
        require(S.binding_of(proof) == S.binding_of(run) and
                [r['block'] for r in proof['entries']] == blocks
                and proof['sealed_block_set_digest'] == ids.sha256(cbor.encode(blocks))
                and 0 < revision < (1 << 63)-1, D.REFUSED_BINDING)
        holders = {S.rest('fence', row['holder_pid'], row['holder_inc']) for row in proof['entries']}
        mapping = verify_cluster_map(self.r.plan.cluster_map, run, self.r.plan.route_spec)
        require(all(row['cluster_id'] == self.r.store.cluster_id for row in mapping['routes']),
                D.REFUSED_BINDING, 'release needs the original colocated partition fences')
        parts = [S.Partition(run['run_id'], row['domain'], row['partition']) for row in mapping['routes']]
        prefixes = [part.key('fence/') for part in parts]
        wanted = {part.key(suffix) for part in parts for suffix in holders}
        limits = run['limits']
        rows = self.r.store.prefix_key_revisions(prefixes, revision=revision, page=128,
            max_ops=limits['max_txn_ops'], max_request_bytes=limits['max_request_bytes'])
        require(not any(key in wanted for key, _ in rows), D.REFUSED_AUTH, 'original READY holder fenced')
        return tuple(Cmp(prefix, 'CREATE', 'LESS', revision+1, range_end=prefix_end(prefix.encode()).decode())
                     for prefix in prefixes)

    def proof_pins(self, proof, index, *, revision):
        """Bind the original READY imports and, when signed, both physical FAA sources."""
        guards = self.ready_pins(proof, index, revision=revision)
        run = self.r.ro
        if 'native_ready_groups' not in run or 'native_faa_paging' not in run:
            return guards
        from mesh.runtime.native_faa_reader import CommittedNativeMetadata
        revisions = self.ready_source_revisions(index, revision)
        reader = CommittedNativeMetadata(self.r, self.initial.policy)
        for name in ('indexer', 'router'):
            pins = reader.genesis_pins(self.r.store, run['run_id'], name,
                                       source_revision=revisions['services', '0'])
            require(pins, D.REFUSED_RECEIPT, 'physical native FAA genesis is unavailable')
            guards += pins
        if run.get('native_trunk_model', {}).get('v') in (3, 4, 5):
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.native_opening_trunk import placement_pins
            import time
            end = time.monotonic() + run['limits']['rpc_query_deadline_ms'] / 1000
            with self.r.store.request_deadline(end):
                deadline, cancel = self.r.store.request_context
                guards += placement_pins(self.r, self.initial.run_cid, revisions, revision=revision,
                                         budget=ReadBudget(deadline, cancel))
        return tuple(dict.fromkeys(guards))

    def ready_pins(self, proof, index, *, revision):
        require(index['source_vector_digest'] == proof['source_vector_digest'], D.REFUSED_DIGEST)
        pins = self.ready_fences(proof, revision=revision)
        if 'native_ready_groups' not in self.r.ro:
            return pins
        revisions = self.ready_source_revisions(index, revision)
        original = revisions[self.own.domain, self.own.partition]
        members = S.Partition(self.r.ro['run_id'], 'members')
        holders = {r.key:r for r in self.r.store.range_prefix(members.key('part/'), revision=revision)[0]}
        _, active_groups = _active_block_groups(self.r.ro)
        keys = [S.rest('native-ready-group', g) for g, _ in active_groups]
        rows, _ = self.r.store.get_many([self.own.key(k) for k in keys], revision=revision)
        sources = {}
        for prefix in ('ready/', 'receipt/ready/', 'op/opening-ready.'):
            inventory, _ = self.r.store.range_prefix(self.own.key(prefix), revision=revision)
            sources.update((r.key, r) for r in inventory)
        guard = T.Txn(self.own)
        replicas = {self.own.suffix_of(r.key):r for r in
                    self.r.store.range_prefix(self.own.key('relay-copy/'), revision=revision)[0]}
        consumed_replicas = set()
        binding = S.binding_of(self.r.ro)
        proof_by_block = {entry['block']: entry for entry in proof['entries']}
        for (g, group_blocks), key in zip(active_groups, keys, strict=True):
            row = rows[self.own.key(key)]
            require(row is not None, D.RETRY_UNAVAILABLE, 'original native READY group missing')
            group = S.NATIVE_READY_GROUP.decode(row.value)
            require(row.lease == 0 and row.version == group['term'] == len(group_blocks) and row.mod_revision <= original
                    and group['group'] == g and group['run_object_cid'] == self.initial.run_cid
                    and S.binding_of(group) == binding, D.REFUSED_RECEIPT)
            last = 0
            group_entries = [proof_by_block[b] for b in group_blocks]
            for entry, stored in zip(group_entries, group['entries'], strict=True):
                op_revision, replica_rows = self._original_ready_import(
                    entry, stored, key, row.mod_revision, sources, holders, replicas, revisions['members', '0'])
                consumed_replicas.update(replica_rows)
                last = max(last, op_revision)
            require(last == row.mod_revision, D.REFUSED_RECEIPT)
            guard.row(key, row)
        for key in sorted(consumed_replicas):
            row = replicas[key]
            require(row.mod_revision <= original, D.REFUSED_PREDECESSOR)
            guard.row(key, row)
        return (*pins, *guard.compares)

    def _original_ready_import(self, entry, stored, key, group_revision, sources, holders, replicas, member_revision):
        from mesh.control import members as M
        from mesh.runtime.dyn_ownership.receipts import replica_keys, validate_set
        from mesh.wire import envelope
        binding = S.binding_of(self.r.ro)
        members = S.Partition(self.r.ro['run_id'], 'members')
        b = entry['block']
        holder = self.initial.owners[b]
        require((holder['participant_id'], holder['incarnation']) ==
                (entry['holder_pid'], entry['holder_inc']), D.REFUSED_TERM)
        attempt = ids.sha256(cbor.encode(dict(**binding, block=b, holder_pid=entry['holder_pid'],
            holder_inc=entry['holder_inc'], own_term=1))).hex()[:32]
        require(entry['own_term'] == 1 and (b, entry['ready_cid']) ==
                (stored['block'], stored['ready_cid']), D.REFUSED_PREDECESSOR)
        q = T.q_key('opening-ready', b, attempt)
        ready_key, copies_key = S.rest('ready', b, attempt), S.rest('receipt','ready',b,attempt)
        cohort = [sources.get(self.own.key(k)) for k in (ready_key, copies_key, 'op/'+q)]
        require(all(r is not None for r in cohort), D.REFUSED_RECEIPT)
        ready, copies, op = cohort
        require(all(r.lease == 0 and r.version == 1 and
                    r.create_revision == r.mod_revision == ready.create_revision <= group_revision
                    for r in cohort), D.REFUSED_RECEIPT)
        member_row = holders.get(members.key(S.rest('part', entry['holder_pid'])))
        require(member_row is not None and member_row.mod_revision <= member_revision,
                D.REFUSED_PREDECESSOR)
        member = M.PARTICIPANT_RECORD.decode(member_row.value)
        require((member['participant_id'],member['incarnation'],member['status'],
                 ids.participant_id(member['node_pubkey'])) ==
                (entry['holder_pid'],entry['holder_inc'],'live',entry['holder_pid']), D.REFUSED_AUTH)
        body = S.ownership_schema('ready', self.r.ro).decode(envelope.verify(
            'ready', ready.value, member['node_pubkey']).body_bytes)
        require(S.binding_of(body) == binding and (body['block'], body['attempt_id'], body['participant_id'],
                body['target_pid'], body['target_inc'], body['expected_own_term']) ==
                (b, attempt, entry['holder_pid'], entry['holder_pid'], entry['holder_inc'], 1),
                D.REFUSED_BINDING)
        validate_set(replicas, receipt_set=copies.value, binding=binding, kind='ready', block=b,
                     attempt_id=attempt, raw=ready.value, body=body, read_blob=self.r._publication_blob)
        decision = S.OPERATION_RECEIPT.decode(op.value)
        require(ids.cid(ready.value) == entry['ready_cid'] and ids.cid(copies.value) == stored['replicas_cid']
                and S.binding_of(decision) == binding and decision['q'] == q and decision['result'] == 'OK'
                and {key, ready_key, copies_key} <= set(decision['affected_keys'])
                and decision['payload_hash'] == T.payload_hash(dict(ready=ready.value, receipt_set=copies.value))
                and decision['decision_digest'] == T.payload_hash({k:decision[k] for k in
                    ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
        return op.mod_revision, replica_keys(copies.value)

    def _origin(self):
        reads=T.read(self.r.store,self.own,[ORIGIN,'op/'+self.initial.origin_q])
        value=self.initial.check_origin(reads)
        return reads,value

    def ensure(self, guard):
        T.require_service(guard,self.p,'supervisor')
        original,origin=self._origin()
        q=T.q_key('opening-source',self.initial.run_cid.hex())
        active_blocks = list(S.active_owner_blocks(self.r.ro))
        source=dict(v=2,**S.binding_of(self.r.ro),run_object_cid=self.initial.run_cid,
            opened_unix_ms=origin['opened_unix_ms'],sealed_blocks=active_blocks,q=q)
        semantic={k:v for k,v in source.items() if k not in ('v','q')}
        replay=S.rest('replay','index','opening-source')
        def build(reads):
            require(reads.get('opening-source') is None,D.REFUSED_PREDECESSOR)
            tx=T.Txn(self.p).lineage(self.r.binding).policy(reads.get('policy'),supported_versions=(2,))
            self.initial.policy.check(self.r.ro,reads.get('policy'),self.r._publication_blob)
            require(reads.decoded('policy',S.POLICY_COPIES)['run_status']=='OPENING',D.REFUSED_STATE)
            tx.leader(guard,service='supervisor')
            other=T.Txn(self.own)
            for key in (ORIGIN,'op/'+self.initial.origin_q):other.row(key,original.get(key))
            tx.compares.extend(other.compares)
            tx.absent('opening-source').put('opening-source',S.OPENING_SOURCE.encode(source))
            tx.charge_replay('opening-source',reads.get(replay),live_window=self.r.ro['replay_window_keys'],
                            source_lineage=self.r.ro['lineage_id'])
            tx.receipt(q,T.payload_hash(semantic),'OK',self.r.binding)
            return tx
        keys=['lineage','policy','opening-source','op/'+q,replay]
        prior=T.read(self.r.store,self.p,keys)
        if prior.get('opening-source') is not None:
            require(prior.decoded('opening-source',S.OPENING_SOURCE)==source,D.REFUSED_RECEIPT)
            receipt(prior,'opening-source',source,affected=())
            return T._receipt_outcome(prior.get('op/'+q),T.payload_hash(semantic),prior.revision)
        return T.commit(self.r.store,self.p,q=q,phash=T.payload_hash(semantic),
                        read_suffixes=keys,build=build,attempts=1)

    def inputs(self):
        from mesh.runtime.backbone.dyn_relay.composition import OpeningInputs
        original,origin=self._origin()
        q=T.q_key('opening-source',self.initial.run_cid.hex())
        rows=T.read(self.r.store,self.p,['opening-source','op/'+q])
        source=rows.decoded('opening-source',S.OPENING_SOURCE)
        active_blocks = list(S.active_owner_blocks(self.r.ro))
        require(source is not None and S.binding_of(source)==S.binding_of(self.r.ro)
            and source['q']==q and source['run_object_cid']==self.initial.run_cid
            and source['opened_unix_ms']==origin['opened_unix_ms'] and source['sealed_blocks']==active_blocks,
            D.REFUSED_RECEIPT)
        receipt(rows,'opening-source',source,affected=())
        tx=T.Txn(self.p)
        for key in ('opening-source','op/'+q):tx.row(key,rows.get(key))
        other=self._complete_groups(origin)
        return OpeningInputs(source['opened_unix_ms'],tuple(source['sealed_blocks']),source['opened_unix_ms']),\
            tuple([*tx.compares,*other.compares])

    def _complete_groups(self, origin):
        """Read every original E assignment at one cut before pinning its group."""
        from mesh.control.client import Cmp, prefix_end

        _, active_groups = _active_block_groups(self.r.ro)
        keys = [S.rest('native-initial-group', g) for g, _ in active_groups]
        origin_keys = (ORIGIN, 'op/'+self.initial.origin_q)
        stamped = self.r.ro['native_initialization']['v'] == 3
        cut = T.read(self.r.store, self.own, [*keys, *origin_keys])
        require(self.initial.check_origin(cut) == origin, D.REFUSED_RECEIPT)
        tx = T.Txn(self.own)
        for (group, blocks), key in zip(active_groups, keys, strict=True):
            row = cut.get(key)
            require(row is not None, D.RETRY_UNAVAILABLE, 'all original native E heads are required')
            value = S.NATIVE_INITIAL_GROUP.decode(row.value)
            require(S.binding_of(value) == S.binding_of(self.r.ro) and value['group'] == group
                    and value['run_object_cid'] == self.initial.run_cid
                    and value['inventory_cid'] == self.r.ro['native_exports_cid'], D.REFUSED_RECEIPT)
            require([h['block'] for h in value['heads']] == list(blocks),
                    D.RETRY_UNAVAILABLE, 'native E prefix is incomplete')
            require(row.lease == 0 and row.version == value['term'] == len(blocks), D.REFUSED_RECEIPT)
            suffixes = [k for block in blocks for k in self._assignment_keys(block)]
            if stamped:
                from mesh.runtime.native_first_proof import time_key
                suffixes.extend(time_key(block) for block in blocks)
            rows, revision = self.r.store.get_many([self.own.key(k) for k in suffixes], revision=cut.revision)
            require(revision == cut.revision, D.REFUSED_PREDECESSOR)
            reads = T.Reads(self.own, revision, rows)
            commits = {h['block']: self._original_assignment(reads, key, h, origin) for h in value['heads']}
            require(len(set(commits.values())) == len(blocks)
                    and min(commits.values()) == row.create_revision
                    and max(commits.values()) == row.mod_revision == commits[value['last_block']],
                    D.REFUSED_RECEIPT)
            tx.row(key, row)
        for key in origin_keys:
            tx.row(key, cut.get(key))
        # In addition to the group's own CAS, reject a concurrent rewrite or
        # recreation of an original assignment/receipt, including identical bytes.
        prefixes = ['assignment/', 'op/genesis-assignment.']
        if stamped:
            prefixes.append('native-first-publication-time/')
        for suffix in prefixes:
            prefix = self.own.key(suffix)
            tx.compares.append(Cmp(prefix, 'MOD', 'LESS', cut.revision+1,
                                   range_end=prefix_end(prefix.encode()).decode()))
        return tx

    @staticmethod
    def _assignment_keys(block):
        return S.rest('assignment', block, 1), 'op/'+T.q_key('genesis-assignment', block, 1)

    def _original_assignment(self, reads, group_key, head, origin):
        block = head['block']
        key, op_key = self._assignment_keys(block)
        row, op = reads.get(key), reads.get(op_key)
        require(row is not None and op is not None and row.lease == op.lease == 0
                and row.version == op.version == 1
                and row.create_revision == row.mod_revision == op.create_revision == op.mod_revision,
                D.REFUSED_RECEIPT)
        assignment = S.OPENING_ASSIGNMENT.decode(row.value)
        owner = self.initial.owners[block]
        require(S.binding_of(assignment) == S.binding_of(self.r.ro)
                and assignment['run_object_cid'] == self.initial.run_cid
                and assignment['block'] == block and assignment['own_term'] == 1
                and assignment['holder_pid'] == owner['participant_id']
                and assignment['holder_inc'] == owner['incarnation']
                and assignment['assigned_unix_ms'] == origin['opened_unix_ms']
                and 'op/'+assignment['q'] == op_key and assignment['head_digest'] == head['head_digest'],
                D.REFUSED_RECEIPT)
        receipt(reads, key, assignment, affected=(group_key, f'head/{block}', f'own/{block}'))
        if self.r.ro['native_initialization']['v'] == 3:
            self._publication_stamp(reads, assignment, row.mod_revision)
        return row.mod_revision

    def _publication_stamp(self, reads, assignment, revision):
        from mesh.runtime.backbone.dyn_handlers.publication import fold_q
        from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key

        block = assignment['block']
        row = reads.get(time_key(block))
        require(row is not None and row.version == 1 and row.lease == 0
                and row.create_revision == row.mod_revision == revision, D.REFUSED_RECEIPT)
        stamp = PUBLICATION_TIME.decode(row.value)
        start = assignment['assigned_unix_ms']
        require(stamp['v'] == 2 and S.binding_of(stamp) == S.binding_of(assignment)
                and stamp['run_object_cid'] == assignment['run_object_cid']
                and stamp['block'] == block and stamp['head_digest'] == assignment['head_digest']
                and stamp['q'] == fold_q(assignment['holder_pid'], assignment['holder_inc'], 0, 0)
                and start <= stamp['checked_unix_ms'] < start + self.r.ro['timing']['T_ready'],
                D.REFUSED_RECEIPT)
