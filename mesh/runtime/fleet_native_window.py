"""Rank LR observations checked by the supervisor's existing class consumer.

The rank has no TrustStore, signer or control-store access. Each operation
crosses the generation MAC and executes consume_class_accumulation against a
fresh original TargetPolicyReader. No captured class table authorizes a step.
"""
from dataclasses import asdict
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.runtime.fleet_lr import AccumulationReceipt, AccumulationWindow
from mesh.runtime.join_control_pack import require
from mesh.node_supervisor.benchmark import EvidenceBinding, Progress, ResidencyCapture
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


OPERATIONS = frozenset(('NativeClass', 'NativeClassCheck'))


def qualified_owner(reader):
    """Resolve ownership through the REAL capability verifier, never class caps.

    TargetClassLimits.owner_eligible deliberately stays false: it describes
    capacity, not ownership authority. A native physical owner must additionally
    authenticate the independently issued live native qualification and policy,
    member/session, CRL, source floors and fence through this existing reader.
    This read alone still authorizes no placement or reservation transaction.
    """
    from mesh.control.services.classes import TargetPolicyReader
    from mesh.identity.owner_capability import CapabilityAssessment, verify_owner_capability
    require(type(reader) is TargetPolicyReader, D.REFUSED_AUTH)
    policy = reader.policy()
    row = reader.assess(reader.subject.capacity_class)
    if policy.execution_profile != 'production' or row.measured_owner_eligible is not True:
        return False
    # verify_owner_capability() already runs verify_capability_inputs + _qualification
    # under capability_cut and refuses unless production + owner_eligible + policy_owner_eligible.
    result = verify_owner_capability(reader.cut,trust=reader.trust,subject=reader.subject,
        join_certificate=reader.join_certificate)
    require(type(result) is CapabilityAssessment and result.sources is not None
            and result.inputs.policy_owner_eligible is True, D.REFUSED_CAPACITY)
    reader.cut._participant_fences()
    reader.cut._check_current()
    return True


def reader_for(fleet, cut):
    from mesh.control.services.classes import TargetPolicyReader
    from mesh.identity.owner_capability import CapabilitySubject
    k, run = fleet.learner, cut._run
    member = cut.current_participant(k.pid).value
    require(member['incarnation'] == k.inc and member['status'] == 'live', D.REFUSED_AUTH)
    table = S.validate_capability_limits(cut.blob(run['capability_limits']), run)
    name = member['capacity_class']
    require(name in S.PRODUCTION_CLASSES, D.REFUSED_POLICY)
    from mesh.control.native_capability_policy import subject_row
    admit_reader = getattr(cut, '_open_admission_reader', None)
    row = subject_row(table, name, k.pid, k.inc, run_object=run,
                      admission_reader=admit_reader, now_ms=cut._head.get('time_unix_ms'))
    subject = CapabilitySubject(k.pid, k.inc, member['node_pubkey'], name,
        'cuda' if name == 'spark-gb10-128' else 'mlx-metal', run['model']['shape_cid'],
        member['package_digest'], row['hardware_cid'], row['benchmark_cid'])
    with cut._lock:
        cut._check_current()
        trust = cut.keeper.trust
    return TargetPolicyReader(cut, trust=trust, subject=subject,
        join_certificate=k.session.join.reply['join_cert'],
        allow_recorded=run['execution_profile'] in ('cpu', 'sim'))


def _supervisor_class_tier_learner(fleet, cut, op, body, *, budget):
    """Resolve NativeClass / NativeClassCheck for a Tier-2 learner using its verified admission record + head closure."""
    from types import MappingProxyType
    from mesh.control import learner_tier as _LT, open_admission as _OA
    from mesh.control.services.classes import (
        ClassLimits,
        ClassPolicy,
        SPARK_DENSE_RECIPE,
        TARGET_ARCHITECTURES,
        TargetClassLimits,
    )
    from mesh.node_supervisor.benchmark import parse_native_evidence, parse_recorded_evidence
    from mesh.runtime.fleet_lr import consume_class_accumulation
    from mesh.wire import cbor as _cbor

    k, run = fleet.learner, cut._run
    require(_LT.is_enabled(run), D.REFUSED_POLICY)
    provider = getattr(k, '_learner_proof_provider', None)
    proof = provider() if callable(provider) else None
    require(isinstance(proof, (bytes, bytearray)) and bool(proof), D.REFUSED_AUTH, 'tier learner proof required')
    proof_doc = _cbor.decode(bytes(proof))
    admit_raw = proof_doc.get('admission_record_bytes') if isinstance(proof_doc, dict) else None
    require(isinstance(admit_raw, (bytes, bytearray)) and bool(admit_raw), D.REFUSED_AUTH, 'admission record absent in proof')
    head_time_ms = cut._head.get('time_unix_ms') if isinstance(cut._head, dict) else None
    admit = _OA.verify_admission_record(
        bytes(admit_raw),
        run_object=run,
        participant_id=k.pid,
        incarnation=k.inc,
        node_pubkey=bytes(k.identity.node_pubkey),
        now_ms=head_time_ms,
    )
    name = str(admit['capacity_class'])
    require(name in S.PRODUCTION_CLASSES and name in TARGET_ARCHITECTURES, D.REFUSED_POLICY)
    accepted_policy = S.POLICY_COPIES.decode(cut.blob(cut._head['policy_cid']))
    table = S.validate_capability_limits(cut.blob(run['capability_limits']), run)
    require(name in table['classes'], D.REFUSED_ROLE)
    package_digest = bytes(k.session.poller.signer.package_digest)
    backend = 'cuda' if name == 'spark-gb10-128' else 'mlx-metal'
    profile = run['execution_profile']
    if _OA.allow_zero_learners(run):
        # Zero-learner open admission seals class-floor rows with zero founding
        # qualified subjects, so hardware/benchmark evidence blobs are not part
        # of the head closure (same contract as _supervisor_class_once light-head path).
        from mesh.runtime.capability import TARGET_ARCHITECTURES as _CAP_ARCH
        crow = table['classes'][name]
        cap_backend, architecture = _CAP_ARCH[name]
        require(cap_backend == backend, D.REFUSED_BINDING, 'evidence backend differs')
        binding = EvidenceBinding(
            **cut.binding,
            shape_cid=run['model']['shape_cid'],
            package_cid=ids.CID_PREFIX + package_digest,
            participant_id=k.pid,
            incarnation=k.inc,
            node_pubkey=bytes(k.identity.node_pubkey),
            capacity_class=name,
            backend=backend,
            architecture=architecture,
            execution_profile=profile,
        )
        accumulation = int(crow['accumulation'])
        microbatch_tokens = int(crow['microbatch_tokens'])
        execution_recipe_id = str(
            crow.get('execution_recipe_id') or (SPARK_DENSE_RECIPE if name == 'spark-gb10-128' else '')
        )
        if op == 'NativeClassCheck':
            require(type(body) is dict and set(body) == {'before', 'after', 'actual_tokens', 'binding'}, D.REFUSED_BINDING)
            require(body['binding'] == asdict(binding), D.REFUSED_BINDING)
            for sample in (body['before'], body['after']):
                require(type(sample) is dict and set(sample) == {'tokens', 'elapsed_ns'}, D.REFUSED_BINDING)
            binding.validate()
            before = Progress(**body['before'], binding=binding)
            after = Progress(**body['after'], binding=binding)
            actual_tokens = body['actual_tokens']
            require(
                type(accumulation) is int and accumulation > 0,
                D.REFUSED_POLICY,
                'positive authenticated accumulation required',
            )
            require(
                type(actual_tokens) is int and 0 <= actual_tokens < (1 << 64)
                and all(
                    type(v) is int and 0 <= v < (1 << 64)
                    for p in (before, after)
                    for v in (p.tokens, p.elapsed_ns)
                ),
                D.RECORD_REJECTED,
                'uint64 productive counters required',
            )
            require(
                after.tokens - before.tokens == actual_tokens
                and after.elapsed_ns >= before.elapsed_ns
                and (actual_tokens == 0 or after.elapsed_ns > before.elapsed_ns),
                D.REFUSED_STATE,
                'actual progress delta/time differs',
            )
        else:
            require(op == 'NativeClass' and body == {}, D.REFUSED_BINDING)
        result = dict(
            binding=asdict(binding),
            accumulation=accumulation,
            microbatch_tokens=microbatch_tokens,
            owner_eligible=False,
            execution_recipe_id=execution_recipe_id,
            capability_limits=run['capability_limits'],
            source_head_cid=cut.head_cid,
            run=S.RUN_OBJECTS.encode(cut._run),
        )
        cut._participant_fences()
        cut._check_current()
        budget.check()
        return result
    rows = {}
    for cname, crow in table['classes'].items():
        hw, bench = cut.blob(crow['hardware_cid']), cut.blob(crow['benchmark_cid'])
        ev = (parse_native_evidence if profile == 'production' else parse_recorded_evidence)(hw, bench)
        b = ev.binding
        require(
            (b.run_genesis_id, b.run_id, b.lineage_id, b.shape_cid, b.execution_profile, b.capacity_class)
            == (cut.binding['run_genesis_id'], cut.binding['run_id'], cut.binding['lineage_id'],
                run['model']['shape_cid'], profile, cname),
            D.REFUSED_BINDING,
            'evidence run/shape/profile/class differs',
        )
        require(
            b.package_cid not in {ids.CID_PREFIX + p for p in accepted_policy['packages_revoked']},
            D.REFUSED_POLICY,
            'evidence package revoked',
        )
        require(
            (crow['measured_tokens_per_s'], crow['microbatch_tokens'], crow['accumulation'])
            == (ev.tokens_per_s, ev.microbatch_tokens, ev.accumulation),
            D.REFUSED_BINDING,
            'policy differs from actual benchmark',
        )
        rows[cname] = TargetClassLimits(
            **{key: crow[key] for key in ClassLimits.__dataclass_fields__},
            backend=b.backend,
            architecture=b.architecture,
            residency=ev.residency,
            measured_owner_eligible=False,
            owner_result=ev.owner_result,
            qualification=ev.qualification,
            execution_recipe_id=(crow.get('execution_recipe_id', SPARK_DENSE_RECIPE) if cname == 'spark-gb10-128' else None),
        )
    policy = ClassPolicy(
        run['capability_limits'],
        run['model']['shape_cid'],
        MappingProxyType(rows),
        version=2,
        execution_profile=profile,
        reader=None,
    )
    row = rows[name]
    require(row.backend == backend, D.REFUSED_BINDING, 'evidence backend differs')
    binding = EvidenceBinding(
        **cut.binding,
        shape_cid=run['model']['shape_cid'],
        package_cid=ids.CID_PREFIX + package_digest,
        participant_id=k.pid,
        incarnation=k.inc,
        node_pubkey=bytes(k.identity.node_pubkey),
        capacity_class=name,
        backend=backend,
        architecture=row.architecture,
        execution_profile=profile,
    )
    residency = ResidencyCapture(row.residency, True, 'disjoint-high-water', binding)
    if op == 'NativeClassCheck':
        require(type(body) is dict and set(body) == {'before', 'after', 'actual_tokens', 'binding'}, D.REFUSED_BINDING)
        require(body['binding'] == asdict(binding), D.REFUSED_BINDING)
        for sample in (body['before'], body['after']):
            require(type(sample) is dict and set(sample) == {'tokens', 'elapsed_ns'}, D.REFUSED_BINDING)
        binding.validate()
        residency.residency.validate()
        before = Progress(**body['before'], binding=binding)
        after = Progress(**body['after'], binding=binding)
        actual_tokens = body['actual_tokens']
        require(
            type(row.accumulation) is int and row.accumulation > 0,
            D.REFUSED_POLICY,
            'positive authenticated accumulation required',
        )
        require(
            type(actual_tokens) is int and 0 <= actual_tokens < (1 << 64)
            and all(
                type(v) is int and 0 <= v < (1 << 64)
                for p in (before, after)
                for v in (p.tokens, p.elapsed_ns)
            ),
            D.RECORD_REJECTED,
            'uint64 productive counters required',
        )
        require(
            after.tokens - before.tokens == actual_tokens
            and after.elapsed_ns >= before.elapsed_ns
            and (actual_tokens == 0 or after.elapsed_ns > before.elapsed_ns),
            D.REFUSED_STATE,
            'actual progress delta/time differs',
        )
    else:
        require(op == 'NativeClass' and body == {}, D.REFUSED_BINDING)
    result = dict(
        binding=asdict(binding),
        accumulation=row.accumulation,
        microbatch_tokens=row.microbatch_tokens,
        owner_eligible=False,
        execution_recipe_id=row.execution_recipe_id or '',
        capability_limits=policy.capability_limits,
        source_head_cid=cut.head_cid,
        run=S.RUN_OBJECTS.encode(cut._run),
    )
    cut._participant_fences()
    cut._check_current()
    budget.check()
    return result


def _supervisor_class_once(fleet, op, body, *, budget, deadline, cancel):
    from mesh.control import learner_tier as _LT, open_admission as OA
    from mesh.control.services.classes import same_cut_scope
    from mesh.runtime.fleet_lr import consume_class_accumulation
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    run = cut._run
    if (
        _LT.is_enabled(run)
        and getattr(fleet.learner, '_learner_proof_provider', None) is not None
        and 'join_cert' not in fleet.learner.session.join.reply
    ):
        return _supervisor_class_tier_learner(fleet, cut, op, body, budget=budget)
    if OA.is_enabled(run) and OA.light_heads_enabled(run):
        from mesh.identity.owner_capability import check_join_token
        k = fleet.learner
        admit_reader = getattr(cut, '_open_admission_reader', None)
        require(admit_reader is not None, D.REFUSED_AUTH, 'open admission reader required under light heads')
        admit_rec, _ = admit_reader.verify_participant(
            k.pid,
            k.inc,
            now_ms=cut._head.get('time_unix_ms'),
        )
        name = str(admit_rec['capacity_class'])
        require(name in S.PRODUCTION_CLASSES, D.REFUSED_POLICY)
        with cut._lock:
            cut._check_current()
            trust = cut.keeper.trust
        join = trust.verify_join_certificate(
            k.session.join.reply['join_cert'],
            node_pubkey=admit_rec['node_pubkey'],
            incarnation=k.inc,
            capacity_classes={name},
            max_lifetime_ms=S.join_cert_max_lifetime_ms(run),
        )
        from mesh.wire import envelope as _env
        crl = S.CRL_DOC.decode(_env.verify(
            'crl',
            cut.blob(cut._head['crl_cid']),
            lambda kid: trust.control_service_key(cut.binding['lineage_id'], kid),
        ).body_bytes)
        check_join_token(join.body, crl)
        head_ms = int(cut._head['time_unix_ms'])
        now_ms = max(head_ms, int(trust.clock()))
        require(
            join.body['not_before_unix_ms'] <= now_ms < join.body['expiry_unix_ms']
            and head_ms < join.body['expiry_unix_ms'],
            D.CERT_INVALID,
            'Join certificate outside accepted time',
        )
        if cut.policy().value.get('run_status') == 'TRAINING':
            sess_row, _ = admit_reader.store.get(admit_reader.partition.key(f'sess/{k.pid}'))
            require(sess_row is not None, D.REFUSED_AUTH, 'session record absent under light heads')
            from mesh.control import members as _M
            sess_doc = _M.SESSION_RECORD.decode(sess_row.value)
            require(
                sess_doc['participant_id'] == k.pid
                and sess_doc['incarnation'] == k.inc
                and sess_doc.get('training_entitled') is True,
                D.REFUSED_AUTH,
                'session not training_entitled under light heads',
            )
        table = S.validate_capability_limits(cut.blob(run['capability_limits']), run)
        require(name in table['classes'], D.REFUSED_ROLE)
        row = table['classes'][name]
        from mesh.runtime.capability import TARGET_ARCHITECTURES
        pkg_digest = bytes(k.session.poller.signer.package_digest)
        backend, architecture = TARGET_ARCHITECTURES[name]
        binding = EvidenceBinding(
            **cut.binding,
            shape_cid=run['model']['shape_cid'],
            package_cid=ids.CID_PREFIX + pkg_digest,
            participant_id=k.pid,
            incarnation=k.inc,
            node_pubkey=bytes(admit_rec['node_pubkey']),
            capacity_class=name,
            backend=backend,
            architecture=architecture,
            execution_profile=run['execution_profile'],
        )
        if op == 'NativeClassCheck':
            require(
                type(body) is dict and set(body) == {'before', 'after', 'actual_tokens', 'binding'},
                D.REFUSED_BINDING,
            )
            require(body['binding'] == asdict(binding), D.REFUSED_BINDING)
            for sample in (body['before'], body['after']):
                require(type(sample) is dict and set(sample) == {'tokens', 'elapsed_ns'}, D.REFUSED_BINDING)
            require(
                type(body['actual_tokens']) is int and body['actual_tokens'] >= 0
                and body['after']['tokens'] - body['before']['tokens'] == body['actual_tokens']
                and body['after']['elapsed_ns'] >= body['before']['elapsed_ns']
                and (body['actual_tokens'] == 0 or body['after']['elapsed_ns'] > body['before']['elapsed_ns']),
                D.REFUSED_STATE,
            )
        else:
            require(op == 'NativeClass' and body == {}, D.REFUSED_BINDING)
        result = dict(
            binding=asdict(binding),
            accumulation=int(row['accumulation']),
            microbatch_tokens=int(row['microbatch_tokens']),
            owner_eligible=False,
            execution_recipe_id=str(row.get('execution_recipe_id') or ''),
            capability_limits=run['capability_limits'],
            source_head_cid=cut.head_cid,
            run=S.RUN_OBJECTS.encode(cut._run),
        )
        cut._participant_fences()
        cut._check_current()
        budget.check()
        return result
    reader = reader_for(fleet, cut)
    with same_cut_scope():
        policy, subject = reader.policy(), reader.subject
        name = subject.capacity_class
        row = reader.assess(name)
        binding = EvidenceBinding(**cut.binding, shape_cid=subject.shape_cid,
            package_cid=ids.CID_PREFIX+subject.package_digest, participant_id=subject.participant_id,
            incarnation=subject.incarnation, node_pubkey=subject.node_pubkey,
            capacity_class=name, backend=subject.backend, architecture=row.architecture,
            execution_profile=policy.execution_profile)
        residency = ResidencyCapture(row.residency, True, 'disjoint-high-water', binding)
        if op == 'NativeClassCheck':
            require(type(body) is dict and set(body) == {'before', 'after', 'actual_tokens', 'binding'},
                    D.REFUSED_BINDING)
            require(body['binding'] == asdict(binding), D.REFUSED_BINDING)
            for sample in (body['before'], body['after']):
                require(type(sample) is dict and set(sample) == {'tokens', 'elapsed_ns'}, D.REFUSED_BINDING)
            consume_class_accumulation(name, body['actual_tokens'], policy=policy,
                before=Progress(**body['before'], binding=binding),
                after=Progress(**body['after'], binding=binding), residency=residency)
        else:
            require(op == 'NativeClass' and body == {}, D.REFUSED_BINDING)
        result = dict(binding=asdict(binding), accumulation=row.accumulation,
            microbatch_tokens=row.microbatch_tokens, owner_eligible=qualified_owner(reader),
            execution_recipe_id=row.execution_recipe_id or '', capability_limits=policy.capability_limits,
            source_head_cid=cut.head_cid, run=S.RUN_OBJECTS.encode(cut._run))
    cut._participant_fences()
    cut._check_current()
    budget.check()
    return result


def supervisor_class(fleet, op, body, *, deadline, cancel):
    import time
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.wire.status import DynError
    budget = ReadBudget(deadline, cancel)
    for attempt in range(6):
        budget.check()
        try:
            fleet.learner._check()
            return _supervisor_class_once(fleet, op, body, budget=budget, deadline=deadline, cancel=cancel)
        except DynError as exc:
            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 5:
                raise
            budget.check()
            wait_s = min(0.1 * (attempt + 1), max(0.0, deadline - time.monotonic()))
            if wait_s > 0:
                if cancel is not None and hasattr(cancel, 'wait'):
                    cancel.wait(wait_s)
                else:
                    time.sleep(wait_s)
            budget.check()


class _RankReader:
    def __init__(self, client, run, initial):
        self.client, self.initial = client, initial
        self.cut = SimpleNamespace(_run=run)

    def assess(self, name):
        current = self.client.request('NativeClass', {})
        validate_class(current, client=self.client, run=self.cut._run)
        require(current['binding'] == self.initial['binding'] and
            current['capability_limits'] == self.initial['capability_limits'] and
            current['accumulation'] == self.initial['accumulation'] and
            current['microbatch_tokens'] == self.initial['microbatch_tokens'] and
            current['execution_recipe_id'] == self.initial['execution_recipe_id'] and
            name == current['binding']['capacity_class'], D.REFUSED_POLICY)
        return SimpleNamespace(**current)


def validate_class(value, *, client, run):
    require(type(value) is dict and set(value) == {'binding', 'accumulation', 'microbatch_tokens',
        'owner_eligible', 'execution_recipe_id', 'capability_limits', 'source_head_cid', 'run'}, D.REFUSED_BINDING)
    require(type(value['binding']) is dict and set(value['binding']) == set(EvidenceBinding.__dataclass_fields__),
            D.REFUSED_BINDING)
    binding = EvidenceBinding(**value['binding'])
    binding.validate()
    require(S.binding_of(run) == S.binding_of(value['binding']) == S.binding_of(client.context) and
        (binding.participant_id, binding.incarnation) ==
        (client.context['participant_id'], client.context['incarnation']) and
        value['run'] == S.RUN_OBJECTS.encode(run) and binding.execution_profile == run['execution_profile'] and
        ids.is_cid(value['capability_limits']) and ids.is_cid(value['source_head_cid']) and
        type(value['accumulation']) is int and value['accumulation'] > 0 and
        type(value['microbatch_tokens']) is int and value['microbatch_tokens'] > 0 and
        type(value['owner_eligible']) is bool and type(value['execution_recipe_id']) is str,
        D.REFUSED_BINDING)
    return binding


class RankAccumulationWindow(AccumulationWindow):
    """Same accumulation/idempotency/failure state machine, remote auth only."""
    def __init__(self, client, run, *, initial):
        from mesh.node_supervisor.rank_bridge import RankClient
        require(type(client) is RankClient, D.REFUSED_AUTH)
        require(type(initial) is Progress, D.REFUSED_BINDING)
        self.client, self.run = client, run
        self.source = client.request('NativeClass', {})
        binding = validate_class(self.source, client=client, run=run)
        reader = _RankReader(client, run, self.source)
        policy = SimpleNamespace(reader=reader, capability_limits=self.source['capability_limits'])
        # The original consumer checks the residency and binding upstream on
        # EVERY call, before this inherited state machine records any credit.
        super().__init__(policy, binding.capacity_class,
            initial=Progress(initial.tokens, initial.elapsed_ns, binding), residency=None)

    def _consume(self, tokens, before, after):
        require(type(before) is Progress and type(after) is Progress, D.REFUSED_BINDING)
        require(before.binding == after.binding == EvidenceBinding(**self.source['binding']), D.REFUSED_BINDING)
        current = self._class_check(dict(
            before=dict(tokens=before.tokens, elapsed_ns=before.elapsed_ns),
            after=dict(tokens=after.tokens, elapsed_ns=after.elapsed_ns),
            actual_tokens=tokens, binding=asdict(before.binding)))
        validate_class(current, client=self.client, run=self.run)
        require(all(current[k] == self.source[k] for k in
            ('binding', 'accumulation', 'capability_limits', 'microbatch_tokens', 'execution_recipe_id')),
            D.REFUSED_POLICY)
        return AccumulationReceipt(before.binding, current['accumulation'], tokens, before, after,
                                   current['source_head_cid'])

    def _class_check(self, body):
        """The supervisor's class check of this window, under the run's sealed relay-loss wait.

        The check follows the trainer-providers read in every step, and that read can pass on the
        view the supervisor still holds while its session with the relays is already gone: relays
        that were stopped a few seconds ago refuse or drop its next heartbeat, the session client
        opens a new session and has no proof until a heartbeat is accepted again, and the supervisor
        refuses the class check for it (``REFUSED_AUTH: tier learner proof required``). Before, that
        one refusal ended the training process and its supervisor (a hardware run, 2026-12-16: 9 s after
        a clean relay restart). With ``outage.relay_loss_wait_s`` sealed the same check is asked
        again inside the same wait as the providers read, with its alarm and cleared lines; a fence
        or revocation the supervisor itself holds ends it at once. The check records nothing on
        the supervisor, so asking it again is the same question. Without the sealed key: one
        request, as before."""
        from mesh.runtime.join_provider import (_read_through_relay_loss, _sealed_relay_loss_wait_s,
                                                _supervisor_fence_probe)
        wait_s = _sealed_relay_loss_wait_s(self.run)
        if wait_s is None:
            return self.client.request('NativeClassCheck', body)
        return _read_through_relay_loss(
            lambda _deadline: self.client.request('NativeClassCheck', body), 30.0, wait_s,
            cancel=self.client.endpoint.cancel, what='class check',
            fenced=_supervisor_fence_probe(lambda: self.client.request('Fence', {})))

    def refresh_policy(self, policy):
        require(policy is self.policy, D.REFUSED_POLICY)
        return self.check_progress()
