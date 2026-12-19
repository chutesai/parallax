"""Elected read of a productive N batch from the accepted queue and its original live sources."""
from dataclasses import dataclass
from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import accepted_work
from mesh.control.services.native_execution import for_runtime
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_training_screen import NativeTrainingScreenSource
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class PreparedRound:
    version: int
    sources: tuple
    view: bytes
    state: bytes | None
    expiry_ms: int


def inputs(issuer, *, subject, budget):
    return _read(issuer, subject=subject, budget=budget, calculate=False)


def _read(issuer, *, subject, budget, calculate, seal=None, preparing=False):
    """Close all live guards before returning a numerical preparation or its inputs."""
    source, name = issuer.source, issuer.name
    r, p = source.r, source.p
    require(accepted_work(r.ro), D.REFUSED_POLICY)
    with r.store.request_deadline(budget.deadline), r.store.request_cancellation(budget.cancel):
        budget.check()
        authority = issuer.authority(budget, committed=True)
        kernel = authority.canonical_source
        subject_pid, subject_inc = subject
        execution = for_runtime(r, source.policy)
        from mesh.runtime.committed_reads import CommittedReads
        reader = CommittedReads(execution.reads.keeper, fetch=r.current_sources.blob)
        cut = reader._cut(binding=S.binding_of(r.ro), participant_id=subject_pid, incarnation=subject_inc,
                                  deadline=budget.deadline, cancel=budget.cancel)
        require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
        parent = cut.record('services', authority.fk, S.FAA_RECORD_V2)
        installed, _, check_parent, _ = source.original(name, budget)
        require(installed == parent.value, D.REFUSED_PREDECESSOR)
        floor = cut._source('services', '0')['revision']
        queue = cut.record('services', authority.ik, S.FAA_PENDING_V2)
        entries = cbor.decode(cut.blob(queue.value['entries_cid']))
        services = {k:v for (d, part, k), v in cut._rows.items() if (d, part) == ('services','0')}
        from mesh.runtime.native_faa_pending import authenticated
        requests = authenticated(r.ro, services, name, entries)
        count = min(len(entries), r.ro['limits']['faa_contributor_batch'])
        require(count > 0, D.RETRY_UNAVAILABLE)
        contributors = tuple((q['participant_id'], q['incarnation']) for q in requests[:count])
        screen = NativeTrainingScreenSource(r, kernel, cut, name=name, contributors=contributors)
        keys = [authority.fk, authority.ik, issuer.guard.suffix, 'route', *screen.keys()]
        selected = []
        from mesh.runtime.async_canonical_faa import FaaAsyncAdmission
        for k, request in zip(entries[:count], requests[:count], strict=True):
            budget.check()
            wk = kernel.work_key(request)
            pid, inc, seq = request['participant_id'], request['incarnation'], request['seq']
            admission = FaaAsyncAdmission.from_cut(cut, name=name, participant_id=pid, incarnation=inc,
                sequence=seq, work_key=wk, deadline=budget.deadline)
            receipt = 'op/'+T.q_key('faa-admit', name, pid, inc, seq)
            imported = kernel.admission_keys(request)
            keys.extend([k, receipt, *imported, *authority.checks.read_keys(request)])
            selected.append((k, receipt, request, admission, imported))
        reads = T.read(r.store, p, list(dict.fromkeys(keys)))
        tx = authority._base_tx(reads)
        tx.enabled(reads.get('route'))
        tx.compares.extend(check_parent())
        for k, raw in ((authority.fk, parent.raw), (authority.ik, queue.raw)):
            row = reads.get(k)
            require(row is not None and row.value == raw and row.lease == 0 and row.mod_revision <= floor, D.REFUSED_PREDECESSOR)
            tx.row(k, row)
        from mesh.runtime.fleet_screen import AuthenticatedContribution, load_aggregation_policy, snapshot_weight
        policy_cid = ids.cid(cbor.encode(load_aggregation_policy(r.ro)))
        observed = []
        originals = []
        factors = {}
        expires = []
        for k, receipt, request, admission, imported in selected:
            budget.check()
            row, original = reads.get(k), reads.get(receipt)
            require(row is not None and original is not None and original.value == services[receipt]
                    and row.value == admission.raw and row.create_revision == row.mod_revision ==
                    original.create_revision == original.mod_revision and row.version == original.version == 1
                    and row.lease == original.lease == 0 and row.mod_revision <= floor, D.REFUSED_RECEIPT)
            tx.row(k, row).row(receipt, original)
            for key in imported:
                if key in services:
                    require(reads.get(key) is not None and reads.get(key).value == services[key]
                            and reads.get(key).mod_revision <= floor, D.REFUSED_PREDECESSOR)
                tx.row(key, reads.get(key))
            kernel.verify_packet_copies(reads, tx, request, admission.packet)
            authority.checks.evidence(reads, tx, request, admission.packet,
                                      measured_work=kernel._certificate(request, reads)['work'])
            pid, inc, _ = admission.identity
            now = r.clock()
            snap = screen.snapshot(tx, reads, pid, inc, now_ms=now)
            work = kernel.work(request)
            expires.append(work['original_deadline_unix_ms'])
            contribution = AuthenticatedContribution(pid, inc, request['seq'], admission.packet,
                cbor.from_f64be(work['norm']), admission.actual_tokens, admission.staleness)
            weight = snapshot_weight(contribution, snap, run=r.ro, policy_cid=policy_cid, now_ms=now)
            if preparing:
                from mesh.runtime.fleet_screen import weight_factors
                factors[admission.raw] = weight_factors(contribution, snap, run=r.ro, policy_cid=policy_cid, now_ms=now)
            originals.append((k, admission, contribution, work))
            observed.append(dict(admission_cid=ids.cid(admission.raw), work_cid=request['work_cid'],
                packet_cid=request['packet_cid'], actual_tokens=admission.actual_tokens,
                proven=snap.admission.eligible(now, run_object=r.ro), ejected=snap.ejected, weight=weight))
        from mesh.runtime.native_faa_round_screen import screen_round
        filtered, additions = screen_round(screen, kernel, tx, reads, parent=parent, originals=originals, budget=budget)
        if calculate:
            from mesh.runtime.native_faa_pages import assemble
            from mesh.runtime.native_faa_round_math import update
            base = assemble(parent.value, r.ro, kernel.read, boundary=budget.check)
            try:
                candidate = update(r.ro, parent.value, base, filtered, boundary=budget.check)
            except DynError as exc:
                if exc.status != D.REFUSED_QUORUM:
                    raise
                # Even a held batch must close its original live comparison
                # before the worker can wait for a new queue or head.
                candidate = None
        execution._head(tx, cut, reads.revision)
        from mesh.runtime.native_training_reads import pin_checked_versions
        pin_checked_versions(r.store, tx, revision=reads.revision, budget=budget)
        tx.check_budget()
        require(not tx.success, D.REFUSED_AUTH)
        require(r.clock() < min(expires), D.REFUSED_DEADLINE)
        cut._participant_fences()
        cut._check_current()
        require(r.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        cut._check_current()
        require(r.clock() < min(expires), D.REFUSED_DEADLINE)
        budget.check()
        view = dict(v=1, name=name, head_cid=cut.head_cid, parent_cid=ids.cid(parent.raw),
                    queue_cid=ids.cid(queue.raw), selected=observed,
                    accepted=filtered.accepted_entries, decisions=filtered.decisions, weights=list(filtered.weights))
        if seal is not None:
            from mesh.runtime.native_faa_round_replay import ReplayedRound
            require(calculate and candidate is not None, D.REFUSED_QUORUM)
            evidence = cbor.encode(sorted({row['packet_cid'] for row in observed}))
            measured = ReplayedRound(parent.raw, queue.raw, filtered, candidate, evidence, min(expires))
            # Keep the actual election, head, FIFO, original sources and
            # qualification compares through the caller's writing transaction.
            if preparing:
                from mesh.runtime.native_faa_round_bundle import build
                bundle = build(kernel, measured, selected, factors, additions, reads, screen.keys(), budget)
                return seal(tx, measured, bundle)
            return seal(tx, measured)
        return (view, candidate, min(expires)) if calculate else view


def reconcile(issuer, parent, queue, budget):
    """Keep one bounded candidate in the elected worker until the source changes."""
    from mesh.control.native_learner_roster import admit
    from mesh.control.native_faa_paging import validate
    r = issuer.source.r
    budget.check()
    accepted = r.current_head()
    require(accepted is not None, D.RETRY_UNAVAILABLE)
    keys = (ids.cid(accepted.head_env), ids.cid(parent.value), ids.cid(queue.value))
    fields = ('head_cid','parent_cid','queue_cid')
    saved = issuer._numerical_candidate
    if saved is not None and saved.sources == keys:
        if r.clock() < saved.expiry_ms:
            return
        require(False, D.REFUSED_DEADLINE)
    issuer._numerical_candidate = None
    # The first queued subject only selects a read context. The original
    # signed queue and all participants are authenticated again in _read.
    value = S.FAA_PENDING_V2.decode(queue.value)
    entries = cbor.decode(r.current_sources.blob(value['entries_cid']))
    require(type(entries) is list and len(entries) == value['count'] > 0 and type(entries[0]) is str,
            D.REFUSED_RECEIPT)
    parts = entries[0].split('/')
    require(len(parts) == 5 and parts[:2] == ['faa-admit', issuer.name] and parts[3].isdecimal(),
            D.REFUSED_BINDING)
    subject = parts[2], int(parts[3])
    admit(r.ro, *subject)
    view, raw, expiry = _read(issuer, subject=subject, budget=budget, calculate=True)
    require(tuple(view[k] for k in fields) == keys, D.REFUSED_PREDECESSOR)
    require(raw is None or len(raw) <= validate(r.ro)['max_state_bytes'], D.REFUSED_LIMIT)
    budget.check()
    issuer._numerical_candidate = PreparedRound(S.FAA_RECORD_V2.decode(parent.value)['version'] + 1,
                                                keys, cbor.encode(view), raw, expiry)


def describe_candidate(issuer, *, subject, budget, head):
    """Return a candidate identity only after rechecking the original source and election."""
    saved = issuer._numerical_candidate
    require(saved is not None, D.RETRY_UNAVAILABLE)
    require(ids.is_cid(head) and head == saved.sources[0], D.HEAD_BELOW_FLOOR)
    view = inputs(issuer, subject=subject, budget=budget)
    require(cbor.encode(view) == saved.view, D.REFUSED_PREDECESSOR)
    require(saved.state is not None, D.REFUSED_QUORUM, 'the signed N kernel held this batch')
    state = ids.cid(saved.state)
    budget.check()
    require(issuer._numerical_candidate is saved and issuer.source.r.clock() < saved.expiry_ms, D.REFUSED_PREDECESSOR)
    return dict(v=1, name=issuer.name, version=saved.version, head_cid=head, parent_cid=view['parent_cid'],
                queue_cid=view['queue_cid'], state_cid=state, state_digest=state[len(ids.CID_PREFIX):],
                byte_length=len(saved.state))
