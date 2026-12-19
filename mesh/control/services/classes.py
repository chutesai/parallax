"""Versioned class policy validation and planner/grant read interfaces.

Legacy v1 reads retain their fixture contract; issuance requires canonical IDs.
TargetPolicyReader uses signed accepted-cut reads and independently certified
native or recorded evidence. Numeric production seals remain absent, so class
issuance/throughput/placement refuse. No store writes or second grant authority.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields
from types import MappingProxyType
from typing import Mapping

_SAME_CUT_READ: ContextVar[dict | None] = ContextVar("target-policy-reader-same-cut", default=None)


@contextmanager
def same_cut_scope():
    """Share one TargetPolicyReader._read() verification within a single RPC.

    Subsequent _read() calls on the same reader within the scope still enter
    capability_cut(), re-verify head_cid, CRL CID, fences, current floor, and
    session clock freshness, and nothing survives the scope.
    """
    token = _SAME_CUT_READ.set({})
    try:
        yield
    finally:
        _SAME_CUT_READ.reset(token)

from mesh.control import schema as S
from mesh.runtime.capability import (
    ClassLimits, ClassPolicy, benchmark_values, block_cap_for, class_for, gpu_class_id,
    TARGET_ARCHITECTURES, TargetClassLimits, _known, SPARK_DENSE_RECIPE,
)
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _require(condition, status=D.REFUSED_POLICY, message='class policy mismatch'):
    if not condition:
        raise DynError(status, message)


def _limits(run_object):
    _require(type(run_object) is dict, D.RECORD_REJECTED)
    limits = run_object.get('limits', {})
    _require(type(limits) is dict, D.RECORD_REJECTED)
    # C-RC2-41(6): N-26 is G's existing sealed integer, not an R6 duration
    # or a second class-derived cap. Reject the withdrawn draft key explicitly.
    _require('class_young_cap_s' not in limits, D.RECORD_REJECTED,
             'class_young_cap_s is not a RunObject limit')
    for key in ('max_value_bytes', 'grant_target_s'):
        _require(type(limits.get(key)) is int and 0 < limits[key] <= cbor.UINT64_MAX,
                 message='unsealed ' + key)
    return limits


def issuer_class(hw_report: bytes, benchmark: bytes, *, capacity_class: str,
                 policy: ClassPolicy):
    """Compare requested issuance class before signing; never invoked by Join."""
    _require(type(capacity_class) is str, D.RECORD_REJECTED, 'issuance class id')
    _require(type(policy) is ClassPolicy and type(policy.version) is int
             and policy.version in (1, 2), message='unsupported class policy version')
    _require(gpu_class_id(capacity_class) == capacity_class,
             message='issuance requires a canonical class id')
    if policy.version == 2 or capacity_class in TARGET_ARCHITECTURES:
        # No legacy threshold path can issue a frozen production architecture.
        _require(policy.version == 2, message='target issuance requires v2 policy')
        row = _known(policy, capacity_class)
        _require(type(hw_report) is bytes and type(benchmark) is bytes, D.RECORD_REJECTED)
        _require((row.hardware_cid, row.benchmark_cid) == (ids.cid(hw_report), ids.cid(benchmark)),
                 D.REFUSED_DIGEST, 'issuance evidence differs')
        raise DynError(D.REFUSED_CAPACITY, 'UNSEALED: H01/H04 measured native policy seal required')
    result = class_for(hw_report, benchmark, classes=policy.classes, shape_cid=policy.shape_cid)
    _require(result.class_id == gpu_class_id(capacity_class), message='requested issuance class differs')
    return result


def _validated_rows(actual, evidence, run_object, *, shape_cid):
    limits = _limits(run_object)
    _require(isinstance(evidence, Mapping), D.RECORD_REJECTED)
    _require(type(actual) is dict and set(actual) == {'v', 'shape_cid', 'classes'}, D.RECORD_REJECTED)
    _require(type(actual['v']) is int and actual['v'] == 1
             and ids.is_cid(shape_cid) and actual['shape_cid'] == shape_cid)
    allowed = run_object.get('allowed_capacity_classes')
    _require(type(allowed) is list and all(type(x) is str and x for x in allowed)
             and len(set(allowed)) == len(allowed) and bool(allowed)
             and type(actual['classes']) is dict, message='class evidence coverage')
    # Stage 1 RunObjects may still name pro6000; the CID-bound map and external
    # evidence use its single canonical row. Non-GPU rows need their own schema.
    _require({gpu_class_id(name) for name in allowed} == set(evidence) == set(actual['classes']),
             message='class evidence coverage')
    result = {}
    for name, row in actual['classes'].items():
        _require(gpu_class_id(name) == name, message='GPU table requires canonical class ids')
        _require(type(row) is dict and set(row) == {f.name for f in fields(ClassLimits)}, D.RECORD_REJECTED)
        for field, value in row.items():
            if field.endswith('_cid'):
                _require(ids.is_cid(value), D.RECORD_REJECTED)
            else:
                _require(type(value) is int and 0 < value <= cbor.UINT64_MAX, D.RECORD_REJECTED)
        _require(row['block_cap_1x'] <= row['block_cap_2x'])
        result[name] = ClassLimits(**row)
    # There is no second class table: compare only external evidence, sealed
    # grant duration, and residency at the map's own 2x block cap.
    for name, row in result.items():
        pair = evidence[name]
        _require(isinstance(pair, (tuple, list)) and len(pair) == 2, D.RECORD_REJECTED)
        hw, benchmark = pair
        _require(type(hw) is bytes and type(benchmark) is bytes, D.RECORD_REJECTED)
        b = benchmark_values(benchmark, shape_cid=shape_cid)
        rate = b['tokens'] * 1000 // b['elapsed_ms']
        _require(row.benchmark_cid == ids.cid(benchmark) and row.hardware_cid == ids.cid(hw))
        _require(row.measured_tokens_per_s == rate)
        _require(row.grant_token_cap <= rate * limits['grant_target_s'])
        _require(class_for(hw, benchmark, classes=result, shape_cid=shape_cid).class_id == name)
    return MappingProxyType(result)


def build_capability_limits(evidence: Mapping[str, tuple[bytes, bytes]], *, run_object: dict,
                            classes: Mapping[str, ClassLimits], shape_cid: bytes) -> bytes:
    """Encode supplied policy DATA after external checks; never supply thresholds."""
    _require(isinstance(classes, Mapping) and all(isinstance(row, ClassLimits) for row in classes.values()),
             D.RECORD_REJECTED)
    body = dict(v=1, shape_cid=shape_cid, classes={name: asdict(row) for name, row in classes.items()})
    _validated_rows(body, evidence, run_object, shape_cid=shape_cid)
    try:
        return cbor.encode(body, max_size=_limits(run_object)['max_value_bytes'])
    except cbor.CanonicalError as exc:
        raise DynError(D[exc.status], str(exc)) from exc


def validate_policy_copy(run_object: dict, policy_copy: dict, raw: bytes, *,
                         evidence: Mapping[str, tuple[bytes, bytes]], shape_cid: bytes) -> ClassPolicy:
    """Validate the class-map projection of an ALREADY authenticated policy.

    The caller remains responsible for RunObject signatures/CID/digest, T-58
    source floors and transaction pinning; this helper cannot install a copy.
    No embedded rate in an untrusted map can certify itself: evidence is external.
    """
    _require(run_object.get('v', 1) == 1, message='v2 requires accepted-cut TargetPolicyReader')
    S.POLICY_COPY.validate(policy_copy)
    limits = _limits(run_object)
    _require(type(raw) is bytes, D.RECORD_REJECTED)
    _require(len(raw) <= limits['max_value_bytes'], D.SIZE_LIMIT)
    cid = ids.cid(raw)
    _require(run_object.get('capability_limits') == cid == policy_copy['capability_limits'], D.REFUSED_DIGEST)
    try:
        actual = cbor.decode(raw, max_size=limits['max_value_bytes'])
    except cbor.CanonicalError as exc:
        raise DynError(D[exc.status], str(exc)) from exc
    rows = _validated_rows(actual, evidence, run_object, shape_cid=shape_cid)
    return ClassPolicy(cid, shape_cid, rows)


def planner_caps(policy: ClassPolicy, capacity_class: str, *, load: int) -> int:
    """R6-PLAN read: authenticated class + validated, transaction-pinned policy.

    J must apply the returned integer to its existing reserved block capacity;
    this function neither supplies a reservation nor verifies owner eligibility.
    """
    return block_cap_for(policy, capacity_class, load)


@dataclass(frozen=True)
class PolicySources:
    """Inputs to a consumer's source-row compares, not a CAS authorization token.

    Services must resolve the source proof and pin its policy/member/session/
    fence/evidence rows in the existing transaction. A read-side check alone
    does not close SVC-06 or authorize a reservation/grant.
    """

    closure: object
    participant_source: object
    participant_key: str
    participant_raw: bytes
    policy_raw: bytes
    capability_limits_raw: bytes
    class_sources: Mapping[str, object]


@dataclass(frozen=True)
class TargetPolicyReader:
    """Real signed accepted-cut adapter; recorded use requires explicit opt-in.

    No caller-supplied verifier/boolean is accepted. Production remains closed
    pending H01/H04 numeric seals and native evidence. A signed sim map alone
    cannot authenticate measurements, hardware provenance or ownership.
    """

    cut: object
    trust: object
    subject: object
    join_certificate: bytes
    allow_recorded: bool = False

    def _recorded_source(self, inputs, evidence):
        """Verify a class sample's independent issuer AND its current source.

        A recorded fit result is diagnostic. The separately signed qualification
        must remain owner-ineligible on CPU/sim, even for positive map caps.
        """
        from mesh.discovery import records as R
        from mesh.identity.owner_capability import CapabilitySources
        from mesh.runtime.committed_reads import CommittedReadCut

        b = evidence.binding
        cut = CommittedReadCut(self.cut.keeper, binding=self.cut.binding,
            participant_id=b.participant_id, incarnation=b.incarnation,
            budget=self.cut.budget, cache=self.cut.cache, fetch=self.cut._fetch)
        _require(cut.head_cid == inputs.closure.head_cid, D.HEAD_BELOW_FLOOR)
        source = cut.owner_evidence(b.participant_id, b.incarnation)
        value = source.value
        raw = cut.blob(value['evidence_cid'])
        _require(value['evidence_digest'] == ids.sha256(raw), D.REFUSED_DIGEST)
        head_deps = cbor.decode(cut.blob(inputs.closure.dependency_vector_cid))
        declared = {(e['cid'], e['record']) for e in head_deps}

        def dependencies(cid):
            _require((cid, 'source-dependency-vector') in declared, D.REFUSED_RECEIPT)
            deps = cbor.decode(cut.blob(cid))
            S.dependency_vector_bytes(deps)
            _require({(e['cid'], e['record']) for e in deps} <= declared, D.REFUSED_RECEIPT)
            for entry in deps:
                cut.blob(entry['cid'])
            return deps

        deps = dependencies(value['dependencies'])
        issuers = [e for e in deps if e['record'] == 'qualified-issuer-source']
        _require(len(issuers) == 1, D.REFUSED_RECEIPT, 'one current independent issuer required')
        from mesh.identity.owner_capability import resolve_live_qualified_issuer
        issuer_raw = resolve_live_qualified_issuer(cut, self.trust, cut.blob(issuers[0]['cid']), head_deps)
        issuer = self.trust.verify_qualified_issuer_source(issuer_raw).body
        _require(issuer['issuer_pubkey'] != b.node_pubkey, D.ROLE_DENIED, 'self qualification')
        dependencies(issuer['dependencies'])
        certificate = cut.blob(issuer['issuer_certificate_cid'])
        required = {(value['evidence_cid'], 'owner-capability-evidence'),
            (issuer['issuer_certificate_cid'], 'operator-cert'),
            (evidence.hardware_cid, 'hardware'), (evidence.benchmark_cid, 'benchmark')}
        _require(required <= {(e['cid'], e['record']) for e in deps}, D.REFUSED_RECEIPT)
        signed = self.trust.verify_qualification(raw, issuer_certificate=certificate,
            qualified_issuer_source=issuer_raw).body
        expected = dict(**cut.binding, participant_id=b.participant_id, incarnation=b.incarnation,
            node_pubkey=b.node_pubkey, capacity_class=b.capacity_class, backend=b.backend,
            architecture='arm64', rank_count=1, accelerator_count=1,
            shape_cid=b.shape_cid, package_digest=b.package_cid[len(ids.CID_PREFIX):],
            hardware_cid=evidence.hardware_cid, benchmark_cid=evidence.benchmark_cid,
            execution_profile=b.execution_profile, measured_tokens_per_s=evidence.tokens_per_s,
            owner_eligible=(evidence.measured_owner_eligible is True
                            if b.execution_profile == 'production' else False),
            owner_blocks=evidence.owner_blocks)
        _require(all(signed[k] == v for k, v in expected.items()), D.REFUSED_BINDING,
                 'independent class evidence differs')
        _require(signed['not_before_unix_ms'] <= cut._head['time_unix_ms'] < signed['expiry_unix_ms'],
                 D.CERT_INVALID, 'qualification outside accepted time')
        part = cut.current_participant(b.participant_id)
        session = cut.session(b.participant_id, b.incarnation)
        term = cut.record('members', 'pterm/' + b.participant_id, R.PTERM)
        p, s, t = part.value, session.value, term.value
        _require((p['node_pubkey'], p['incarnation'], p['capacity_class'], p['package_digest'], p['status'])
                 == (b.node_pubkey, b.incarnation, b.capacity_class, b.package_cid[len(ids.CID_PREFIX):], 'live'),
                 D.REFUSED_BINDING, 'class member identity differs')
        if b.capacity_class == self.subject.capacity_class:
            _require(p['token_id'] == inputs.token_id, D.CERT_INVALID, 'member/Join token differs')
        # The second architecture is a different member, not an exemption
        # from token revocation. Join certs do not carry a token issuer, so use
        # the same conservative current-CRL token-ID rule as the subject.
        _require(not any(r['token_id'] == p['token_id'] for r in
                         self.trust.current_crl.body['revoked_tokens']), D.REVOKED,
                 'class sample token revoked')
        _require(value['participant_term'] == t['participant_term'] == p['term']
                 and value['member_digest'] == ids.sha256(part.raw)
                 and value['session_digest'] == ids.sha256(session.raw), D.REFUSED_BINDING,
                 'class member/session source differs')
        _require(value['source_generation'] == t['source_generation']
                 and t['source_revision'] <= value['source_revision'] <= source.proof.revision,
                 D.REFUSED_PREDECESSOR, 'class source floor differs')
        _require(value['fence_digest'] == bytes(32), D.REFUSED_AUTH, 'class source fenced')
        policy = cut.policy()
        _require(cut._head['time_unix_ms'] < s['fresh_until'] and self.trust.clock() < s['fresh_until']
                 and (policy.value['run_status'] != 'TRAINING' or s['training_entitled'] is True),
                 D.REFUSED_AUTH, 'class session unavailable')
        cut._participant_fences()
        if b.execution_profile == 'production':
            from mesh.identity.owner_capability import verify_native_sources
            verify_native_sources(cut, self.trust, signed, deps, issuer_raw, certificate)
        records = tuple(('members', '0', key + b.participant_id, record) for key, record in
            (('part/', part), ('sess/', session), ('pterm/', term), ('owner-evidence/', source)))
        absences = tuple(cut._proof(s['domain'], s['partition'], 'absence') for s in cut._sources)
        cut._check_current()
        return CapabilitySources(records, absences, raw, issuer_raw, certificate)

    def _read(self):
        from mesh.identity.owner_capability import capability_cut
        with capability_cut(self.cut, self.trust):
            cache = _SAME_CUT_READ.get()
            if cache is not None:
                crl_cid = self.trust.current_crl.record_cid
                key = (id(self), self.cut.head_cid, crl_cid)
                hit = cache.get(key)
                if hit is not None:
                    min_fresh_until, cached_result = hit
                    if self.trust.clock() < min_fresh_until:
                        self.cut._participant_fences()
                        self.cut._check_current()
                        return cached_result
            result = self._read_locked()
            if cache is not None:
                inputs, _, _, sources = result
                bounds = [inputs.expiry_unix_ms]
                for src in sources.values():
                    if src is None:
                        continue
                    for _, _, rec_key, rec in src.records:
                        if rec_key.startswith('sess/'):
                            bounds.append(rec.value['fresh_until'])
                cache[(id(self), self.cut.head_cid, self.trust.current_crl.record_cid)] = (
                    min(bounds),
                    result,
                )
            return result

    def _read_locked(self):
        from mesh.identity.owner_capability import verify_capability_inputs
        from mesh.node_supervisor.benchmark import parse_recorded_evidence, parse_native_evidence
        from mesh.wire import envelope

        inputs = verify_capability_inputs(self.cut, trust=self.trust, subject=self.subject,
                                          join_certificate=self.join_certificate)
        _require(inputs.execution_profile == 'production' or
                 (self.allow_recorded is True and inputs.execution_profile in ('cpu', 'sim')),
                 D.REFUSED_CAPACITY, 'UNSEALED: authenticated hardware qualification unavailable')
        run = S.RUN_OBJECTS.decode(envelope.open_envelope(self.cut.blob(inputs.closure.run_object_cid))['body'])
        raw = self.cut.blob(inputs.closure.capability_limits_cid)
        table = S.validate_capability_limits(raw, run)
        accepted_policy = S.POLICY_COPIES.decode(self.cut.blob(inputs.closure.policy_cid))
        rows, sources = {}, {}
        from mesh.control.native_capability_policy import subject_row
        admit_reader = getattr(self.cut, '_open_admission_reader', None)
        head_obj = getattr(self.cut, '_head', None)
        head_time_ms = head_obj.get('time_unix_ms') if isinstance(head_obj, dict) else None
        subject_in_genesis = (
            table['v'] != 4
            or any(
                (s['participant_id'], s['incarnation'], s['capacity_class'])
                == (self.subject.participant_id, self.subject.incarnation, self.subject.capacity_class)
                for s in table['subjects']
            )
        )
        selected = dict(table['classes'])
        selected[self.subject.capacity_class] = subject_row(
            table,
            self.subject.capacity_class,
            self.subject.participant_id,
            self.subject.incarnation,
            run_object=run,
            admission_reader=admit_reader,
            now_ms=head_time_ms,
        )
        is_open_admitted_subject = not subject_in_genesis
        for name, row in selected.items():
            hw, bench = self.cut.blob(row['hardware_cid']), self.cut.blob(row['benchmark_cid'])
            e = (parse_native_evidence if inputs.execution_profile == 'production' else
                 parse_recorded_evidence)(hw, bench)
            b = e.binding
            _require((b.run_genesis_id, b.run_id, b.lineage_id, b.shape_cid, b.execution_profile, b.capacity_class)
                     == (inputs.run_genesis_id, inputs.run_id, inputs.lineage_id, self.subject.shape_cid,
                         inputs.execution_profile, name), D.REFUSED_BINDING, 'evidence run/shape/profile/class differs')
            _require(b.package_cid in {ids.CID_PREFIX + p['digest'] for p in accepted_policy['packages']
                                      if p['valid_from_token'] <= inputs.committed_token_clock},
                     D.REFUSED_BINDING, 'evidence package differs or is not yet valid')
            _require(b.package_cid not in {ids.CID_PREFIX + p for p in
                     accepted_policy['packages_revoked']},
                     D.REFUSED_POLICY, 'evidence package revoked')
            _require((row['measured_tokens_per_s'], row['microbatch_tokens'], row['accumulation'])
                     == (e.tokens_per_s, e.microbatch_tokens, e.accumulation),
                     D.REFUSED_BINDING, 'policy differs from actual benchmark')
            _require(e.residency.physical_memory_bytes >= row['min_vram_bytes']
                     and e.tokens_per_s >= row['min_tokens_per_s'], D.REFUSED_CAPACITY, 'recorded class floor')
            _require(row['grant_token_cap'] <= e.tokens_per_s * run['limits']['grant_target_s'],
                     D.REFUSED_CAPACITY, 'class grant cap exceeds measured target')
            open_non_owner = (name == self.subject.capacity_class and is_open_admitted_subject)
            if open_non_owner:
                _require(
                    row['owner_eligible'] is False and row['block_cap_1x'] == 0 and row['block_cap_2x'] == 0,
                    D.REFUSED_CAPACITY,
                    'open-admitted non-owner subject must not claim owner eligibility',
                )
            else:
                _require(row['owner_eligible'] == (e.measured_owner_eligible is True),
                         D.REFUSED_CAPACITY, 'inconsistent owner measurement')
                _require(row['block_cap_2x'] <= e.owner_blocks, D.REFUSED_CAPACITY,
                         'block reservation cap exceeds measured owner load')
            if name == self.subject.capacity_class:
                if open_non_owner:
                    _require(admit_reader is not None, D.REFUSED_CAPACITY, 'open admission reader required')
                    admit_reader.verify_participant(
                        self.subject.participant_id,
                        self.subject.incarnation,
                        capacity_class=name,
                        node_pubkey=self.subject.node_pubkey,
                        now_ms=head_time_ms,
                    )
                    _require(b.backend == self.subject.backend, D.REFUSED_BINDING, 'evidence backend differs')
                    part = self.cut.current_participant(self.subject.participant_id)
                    session = self.cut.session(self.subject.participant_id, self.subject.incarnation)
                    p, sess = part.value, session.value
                    _require(
                        (p['node_pubkey'], p['incarnation'], p['capacity_class'], p['package_digest'], p['status'])
                        == (self.subject.node_pubkey, self.subject.incarnation, self.subject.capacity_class,
                            self.subject.package_digest, 'live'),
                        D.REFUSED_BINDING,
                        'open-admitted member identity/package differs',
                    )
                    _require(p['token_id'] == inputs.token_id, D.CERT_INVALID, 'open-admitted member/Join token differs')
                    _require(
                        head_time_ms < sess['fresh_until'] and self.trust.clock() < sess['fresh_until'],
                        D.REFUSED_AUTH,
                        'open-admitted session not fresh',
                    )
                    _require(
                        accepted_policy['run_status'] != 'TRAINING' or sess['training_entitled'] is True,
                        D.REFUSED_AUTH,
                        'open-admitted training session not entitled',
                    )
                    sources[name] = None
                else:
                    _require((b.participant_id, b.incarnation, b.node_pubkey, b.backend, b.package_cid)
                             == (self.subject.participant_id, self.subject.incarnation, self.subject.node_pubkey,
                                 self.subject.backend, ids.CID_PREFIX + self.subject.package_digest),
                             D.REFUSED_BINDING, 'evidence subject/backend/package differs')
                    sources[name] = self._recorded_source(inputs, e)
            else:
                other_ready_same_inc = False
                pterm_raw = self.cut._rows.get(('members', '0', 'pterm/' + b.participant_id))
                part_raw = self.cut._rows.get(('members', '0', 'part/' + b.participant_id))
                sess_raw = self.cut._rows.get(('members', '0', 'sess/' + b.participant_id))
                ev_raw = self.cut._rows.get(('members', '0', 'owner-evidence/' + b.participant_id))
                if part_raw is not None:
                    from mesh.control import members as _M
                    part_doc = _M.PARTICIPANT_RECORD.decode(part_raw)
                    _require(not any(r['token_id'] == part_doc['token_id'] for r in
                                     self.trust.current_crl.body['revoked_tokens']), D.REVOKED,
                             'class sample token revoked')
                if pterm_raw is not None and part_raw is not None and sess_raw is not None and ev_raw is not None:
                    from mesh.control import members as _M
                    from mesh.discovery import records as R
                    pt = R.PTERM.decode(pterm_raw)
                    sess_doc = _M.SESSION_RECORD.decode(sess_raw)
                    other_ready_same_inc = (
                        pt.get('status') == 'live'
                        and pt.get('participant_id') == b.participant_id
                        and pt.get('incarnation') == b.incarnation
                        and self.cut._head['time_unix_ms'] < sess_doc['fresh_until']
                        and self.trust.clock() < sess_doc['fresh_until']
                        and (accepted_policy['run_status'] != 'TRAINING' or sess_doc['training_entitled'] is True)
                    )
                if table['v'] == 4 and inputs.execution_profile == 'production' and not other_ready_same_inc:
                    sources[name] = None
                else:
                    sources[name] = self._recorded_source(inputs, e)
            rows[name] = TargetClassLimits(**{key: row[key] for key in ClassLimits.__dataclass_fields__},
                backend=b.backend, architecture=b.architecture, residency=e.residency,
                measured_owner_eligible=(False if open_non_owner else e.measured_owner_eligible),
                owner_result=e.owner_result,
                qualification=e.qualification,
                execution_recipe_id=(row.get('execution_recipe_id', SPARK_DENSE_RECIPE)
                    if name == 'spark-gb10-128' else None))
        self.cut._check_current()
        return inputs, raw, MappingProxyType(rows), MappingProxyType(sources)

    def policy(self) -> ClassPolicy:
        inputs, _, rows, _ = self._read()
        _require(all(row.measured_owner_eligible is not None for row in rows.values()),
                 D.REFUSED_CAPACITY, 'unknown/unsupported owner assessment; policy incomplete')
        return ClassPolicy(inputs.closure.capability_limits_cid, self.subject.shape_cid, rows,
                           version=2, execution_profile=inputs.execution_profile, reader=self)

    def assess(self, capacity_class: str) -> TargetClassLimits:
        """Live diagnostic, preserving unknown/unsupported as None and incomplete.

        A returned row is not a policy or placement/rate permission. Missing or
        invalid authentication raises; it never becomes a measured false result.
        """
        _require(type(capacity_class) is str and capacity_class in TARGET_ARCHITECTURES)
        _, _, rows, _ = self._read()
        return rows[capacity_class]

    def sources(self) -> PolicySources:
        from mesh.discovery import records as R
        inputs, raw, _, sources = self._read()
        key = 'pterm/' + self.subject.participant_id
        part = self.cut.record('members', key, R.PTERM)
        result = PolicySources(inputs.closure, part.proof, key, part.raw,
            self.cut.blob(inputs.closure.policy_cid), raw, sources)
        self.cut._check_current()
        return result

    def data_throughput(self, pid: str, inc: int) -> int:
        self._read()
        _require(type(inc) is int and (pid, inc) == (self.subject.participant_id, self.subject.incarnation),
                 D.WRONG_INCARNATION, 'throughput subject differs')
        raise DynError(D.REFUSED_CAPACITY, 'UNSEALED: recorded throughput cannot authorize G')


def grant_token_bound(policy: ClassPolicy, capacity_class: str, *, measured_target: int,
                      global_lead_remaining: int, outstanding_headroom: int) -> int:
    """Sizing only: class AND measured target AND existing G bounds apply.

    Consumers still require qualified data_throughput and the source CAS. G
    computes young/fleet/incarnation lead and range/part headroom as today;
    pass their remaining token bound here. No class young-cap is introduced.
    """
    row = _known(policy, capacity_class)
    for value in (measured_target, global_lead_remaining, outstanding_headroom):
        _require(type(value) is int and 0 <= value <= cbor.UINT64_MAX,
                 D.RECORD_REJECTED, 'remaining grant bound')
    return min(row.grant_token_cap, measured_target, global_lead_remaining, outstanding_headroom)


@dataclass(frozen=True)
class PlannerClassDecision:
    allowed: bool
    block_cap: int
    within_cap: bool
    sources: PolicySources


def planner_policy(reader: TargetPolicyReader, *, pid: str, inc: int,
                   load: int, owned: int, reserved: int, requested: int) -> PlannerClassDecision:
    """Normal/failure cap includes all existing reservations; no owner default.

    Reservations must come from compared J capacity/reservation rows, never
    participant input. This read interface cannot authenticate a reservation or
    commit placement. Until independent qualification lands, allowed is false.
    """
    _require(type(reader) is TargetPolicyReader, message='authenticated policy reader')
    _require(type(inc) is int and (pid, inc) == (reader.subject.participant_id, reader.subject.incarnation),
             D.WRONG_INCARNATION, 'planner subject differs')
    for value in (owned, reserved, requested):
        _require(type(value) is int and 0 <= value <= cbor.UINT64_MAX,
                 D.RECORD_REJECTED, 'block reservation accounting')
    policy = reader.policy()
    cap = block_cap_for(policy, reader.subject.capacity_class, load)
    within_cap = owned + reserved + requested <= cap
    # This interface has no numeric production seal or reservation CAS. Neither
    # a signed map flag nor arithmetic within_cap can authorize placement.
    return PlannerClassDecision(False, cap, within_cap, reader.sources())
