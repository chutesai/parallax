"""Independent owner evidence from one live accepted source/dependency cut.

Results are read-side facts. Services must compare the returned exact source
rows, session lease, policy and every fence absence in the actual T-06.E CAS.
CPU/sim records authenticate test data and never authorize production capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager

from mesh.control import schema as S
from mesh.discovery import records as R
from mesh.identity.certificates import TrustStore
from mesh.runtime.committed_reads import CommittedReadCut, RecordRead, SourceProof
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _require(ok, status=D.REFUSED_BINDING, detail="capability binding differs"):
    if not ok:
        raise DynError(status, detail)


@dataclass(frozen=True)
class CapabilitySubject:
    """Explicit caller expectations; these are local inputs, not an attestation.

    The independent signed evidence must attest this backend and installed
    package digest. Supplying either here conveys no authority.
    """

    participant_id: str
    incarnation: int
    node_pubkey: bytes
    capacity_class: str
    backend: str
    shape_cid: bytes
    package_digest: bytes
    hardware_cid: bytes
    benchmark_cid: bytes

    def validate(self):
        _require(type(self.node_pubkey) is bytes and len(self.node_pubkey) == 32,
                 D.RECORD_REJECTED, "node public key")
        _require(self.participant_id == ids.participant_id(self.node_pubkey),
                 D.CERT_INVALID, "participant/key mismatch")
        _require(type(self.incarnation) is int and 0 < self.incarnation <= cbor.UINT64_MAX,
                 D.WRONG_INCARNATION, "incarnation")
        _require(self.capacity_class in S.PRODUCTION_CLASSES, D.ROLE_DENIED, "class")
        _require(self.backend in ("cuda", "mlx-metal"), D.REFUSED_POLICY, "backend")
        _require(type(self.package_digest) is bytes and len(self.package_digest) == 32,
                 D.RECORD_REJECTED, "package digest")
        _require(all(ids.is_cid(x) for x in (self.shape_cid, self.hardware_cid, self.benchmark_cid)),
                 D.RECORD_REJECTED, "shape/hardware/benchmark CID")


@dataclass(frozen=True)
class PolicyClosure:
    """Exact accepted documents; not a transaction source-row compare token."""

    head_cid: bytes
    run_object_cid: bytes
    policy_cid: bytes
    capability_limits_cid: bytes
    head_bundle_cid: bytes
    source_vector_cid: bytes
    dependency_vector_cid: bytes
    policy_seq: int


@dataclass(frozen=True)
class VerifiedCapabilityInputs:
    """Authenticated identity + policy metadata, NEVER hardware qualification.

    The policy's reported fields are metadata. Only CapabilityAssessment
    independently verifies node evidence; these inputs alone confer no authority.
    """

    run_genesis_id: str
    run_id: str
    lineage_id: str
    subject: CapabilitySubject
    execution_profile: str
    closure: PolicyClosure
    participant_source: SourceProof
    join_certificate_cid: bytes
    identity_issuer_kid: bytes
    identity_serial: int
    token_id: str
    not_before_unix_ms: int
    expiry_unix_ms: int
    crl_cid: bytes
    policy_owner_eligible: bool
    policy_tokens_per_s: int
    committed_token_clock: int


@contextmanager
def capability_cut(cut, trust):
    """Use the keeper's own current trust/clock; serialize CRL changes too."""
    _require(type(cut) is CommittedReadCut and type(trust) is TrustStore,
             D.CERT_INVALID, "authenticated read cut and TrustStore required")
    with cut._lock:
        cut._check_current()
        _require(cut.keeper.trust is trust, D.CERT_INVALID, "keeper trust required")
        _require(trust.current_crl is not None, D.CERT_INVALID, "unknown accepted-head CRL")
        with trust.current_head(cut._head["crl_cid"], is_current=lambda: _current(cut)):
            yield
            cut._check_current()


def _current(cut):
    cut._check_current()
    return True


def check_join_token(join, crl):
    # JoinCertificate carries the token ID but not its issuer. Refuse any
    # matching revoked ID rather than guessing that the join issuer minted it.
    _require(not any(r["token_id"] == join["token_id"] for r in crl["revoked_tokens"]),
             D.REVOKED, "Join token revoked")


@dataclass(frozen=True)
class CapabilitySources:
    """Exact accepted bytes/proofs for the consumer's SAME-CAS compares.

    Source revisions are accepted-cut revisions, not etcd mod revisions. The
    service must resolve and compare its local rows/leases and imported source
    floors; this object does not grant transaction authority.
    """
    records: tuple[tuple[str, str, str, RecordRead], ...]
    fence_absences: tuple[SourceProof, ...]
    evidence_raw: bytes
    issuer_source_raw: bytes
    issuer_certificate_raw: bytes


@dataclass(frozen=True)
class CapabilityAssessment:
    inputs: VerifiedCapabilityInputs
    sources: CapabilitySources | None
    _cut: CommittedReadCut = field(repr=False, compare=False)
    _trust: TrustStore = field(repr=False, compare=False)
    _join: bytes = field(repr=False, compare=False)

    def __bool__(self):
        raise TypeError("CapabilityAssessment is not a boolean; use owner_eligible explicitly")

    def _result(self):
        with capability_cut(self._cut, self._trust):
            inputs = verify_capability_inputs(self._cut, trust=self._trust,
                subject=self.inputs.subject, join_certificate=self._join)
            evidence, sources = _qualification(self._cut, self._trust, inputs)
            return inputs, evidence, sources

    @property
    def qualification(self) -> str:
        _, evidence, _ = self._result()
        return "unavailable" if evidence is None else (
            "qualified" if evidence["execution_profile"] == "production" else "recorded")

    @property
    def owner_eligible(self) -> bool:
        inputs, evidence, _ = self._result()
        return (evidence is not None and evidence["execution_profile"] == "production"
                and evidence["owner_eligible"] is True and inputs.policy_owner_eligible is True)

    def data_throughput(self, pid: str | None = None, inc: int | None = None) -> int:
        if pid is not None or inc is not None:
            _require(type(inc) is int and (pid, inc) ==
                (self.inputs.subject.participant_id, self.inputs.subject.incarnation),
                D.WRONG_INCARNATION, "throughput subject differs")
        _, evidence, _ = self._result()
        _require(evidence is not None and evidence["execution_profile"] == "production",
                 D.REFUSED_CAPACITY, "independent production throughput qualification unavailable")
        return evidence["measured_tokens_per_s"]


def _verify_capability_inputs(cut: CommittedReadCut, *, trust: TrustStore,
                             subject: CapabilitySubject,
                             join_certificate: bytes) -> VerifiedCapabilityInputs:
    """Read one live accepted cut and reverify identity/chain/current CRL.

    Requires the real read implementation and TrustStore, not arbitrary-byte
    verifier callbacks or caller-constructed RecordRead/Verified objects. The
    caller must obtain its keeper/trust from authenticated boot/composition.
    Node hardware/backend/installed-package attestation is verified separately
    by assess_owner_capability; this input-only result confers no authority.
    """
    _require(type(cut) is CommittedReadCut and type(trust) is TrustStore,
             D.CERT_INVALID, "authenticated read cut and TrustStore required")
    _require(type(subject) is CapabilitySubject, D.RECORD_REJECTED, "capability subject")
    cut._check_current()
    _require(cut.keeper.trust is trust, D.CERT_INVALID, "keeper trust required")
    subject.validate()
    _require((cut.participant_id, cut.incarnation) == (subject.participant_id, subject.incarnation),
             D.WRONG_INCARNATION, "read subject differs")
    _require(S.binding_of(trust.binding) == cut.binding, D.WRONG_RUN, "trust/read run differs")
    accepted = cut.keeper.current()
    _require(ids.cid(accepted.head_env) == cut.head_cid, D.REFUSED_DIGEST, "head CID changed")
    # Verify signature again instead of trusting the mutable Accepted.head map.
    head = S.CONTROL_HEAD.decode(envelope.verify("control-head", accepted.head_env,
        lambda k: trust.control_service_key(cut.binding["lineage_id"], k)).body_bytes)
    _require(S.binding_of(head) == cut.binding, D.WRONG_RUN, "head run differs")
    _require(trust.current_crl is not None, D.CERT_INVALID, "unknown accepted-head CRL")
    crl_raw = cut.blob(head["crl_cid"])
    _require(trust.current_crl.envelope_bytes == crl_raw, D.CERT_INVALID, "CRL differs from accepted head")
    crl = S.CRL_DOC.decode(envelope.verify("crl", crl_raw,
        lambda k: trust.control_service_key(cut.binding["lineage_id"], k)).body_bytes)
    _require(S.binding_of(crl) == cut.binding, D.WRONG_RUN, "CRL run differs")
    _require(abs(crl["time_unix_ms"] - head["time_unix_ms"]) <= trust.max_skew_ms,
             D.CERT_INVALID, "CRL/head time differs")
    raw_run = cut.blob(head["run_object_cid"])
    run = S.RUN_OBJECTS.decode(envelope.verify("run-object", raw_run,
        lambda k: trust.control_service_key(cut.binding["lineage_id"], k)).body_bytes)
    _require(run["v"] == 2, D.REFUSED_POLICY, "v2 capability policy required")
    policy = S.POLICY_COPIES.decode(cut.blob(head["policy_cid"]))
    S.validate_policy_binding(policy, run, raw_run)
    _require(policy["run_status"] in ("OPENING", "GENESIS", "TRAINING"), D.REFUSED_POLICY, "run unavailable")
    _require(run["model"]["shape_cid"] == subject.shape_cid, detail="shape differs")
    clock = cut.clock_source()
    packages = [p for p in policy["packages"] if p["digest"] == subject.package_digest]
    _require(len(packages) == 1 and subject.package_digest not in policy["packages_revoked"],
             D.REFUSED_POLICY, "package not allowed by accepted policy")
    _require(clock["served"] >= packages[0]["valid_from_token"]
             and clock["served"] >= policy["valid_from_tokens"],
             D.PACKAGE_NOT_YET_VALID, "package/policy token height not reached")
    table = S.validate_capability_limits(cut.blob(run["capability_limits"]), run)
    from mesh.control.native_capability_policy import subject_row
    admit_reader = getattr(cut, "_open_admission_reader", None)
    row = subject_row(table, subject.capacity_class, subject.participant_id, subject.incarnation,
                      run_object=run, admission_reader=admit_reader, now_ms=head["time_unix_ms"])
    _require((row["hardware_cid"], row["benchmark_cid"]) == (subject.hardware_cid, subject.benchmark_cid),
             detail="hardware/benchmark policy commitments differ")
    # Fetch exact bytes as well: a commitment without closure is unavailable.
    cut.blob(subject.hardware_cid)
    cut.blob(subject.benchmark_cid)
    join = trust.verify_join_certificate(join_certificate, node_pubkey=subject.node_pubkey,
        incarnation=subject.incarnation, capacity_classes={subject.capacity_class},
        max_lifetime_ms=S.join_cert_max_lifetime_ms(run))
    check_join_token(join.body, crl)
    _require(head["time_unix_ms"] >= join.body["not_before_unix_ms"]
             and head["time_unix_ms"] < join.body["expiry_unix_ms"], D.CERT_INVALID, "Join outside accepted time")
    _require(join.body["participant_id"] == subject.participant_id, D.CERT_INVALID, "Join subject differs")
    term = cut.record("members", "pterm/" + subject.participant_id, R.PTERM)
    _require((term.value["participant_id"], term.value["incarnation"], term.value["status"])
             == (subject.participant_id, subject.incarnation, "live"), D.REFUSED_AUTH, "subject not live")
    bundle = S.HEAD_BUNDLE.decode(cut.blob(head["head_bundle_cid"]))
    # Re-read fence/floor/deadline after every external read and signature check.
    cut._check_current()
    return VerifiedCapabilityInputs(**cut.binding, subject=subject,
        execution_profile=run["execution_profile"],
        closure=PolicyClosure(cut.head_cid, head["run_object_cid"], head["policy_cid"], run["capability_limits"],
            head["head_bundle_cid"], bundle["source_vector_cid"], bundle["dependency_vector_cid"], policy["policy_seq"]),
        participant_source=term.proof, join_certificate_cid=ids.cid(join_certificate),
        identity_issuer_kid=join.signer_key_id, identity_serial=join.body["serial"], token_id=join.body["token_id"],
        not_before_unix_ms=join.body["not_before_unix_ms"], expiry_unix_ms=join.body["expiry_unix_ms"],
        crl_cid=head["crl_cid"], policy_owner_eligible=row["owner_eligible"],
        policy_tokens_per_s=row["measured_tokens_per_s"], committed_token_clock=clock["served"])


def verify_capability_inputs(cut: CommittedReadCut, *, trust: TrustStore,
                             subject: CapabilitySubject,
                             join_certificate: bytes) -> VerifiedCapabilityInputs:
    with capability_cut(cut, trust):
        return _verify_capability_inputs(cut, trust=trust, subject=subject,
                                         join_certificate=join_certificate)


def resolve_live_qualified_issuer(cut, trust, orig_issuer_raw, head_deps):
    """Resolve the current head's control-signed qualified-issuer-source for this qualifier.

    When heads advance, ``head['crl_cid']`` rotates with each head timestamp while
    ``members/0/owner-evidence/<pid>`` remains immutable. If ``orig_issuer_raw`` already
    cites ``trust.current_crl.record_cid``, return it directly. Otherwise, look up the
    head's live control-signed ``qualified-issuer-source`` citing ``current_crl`` for the
    exact same qualifier operator identity and verify it through ``trust.verify_qualified_issuer_source``.
    """
    orig = trust._metadata(
        "qualified-issuer-source",
        orig_issuer_raw,
        lambda k: trust._control(k, "sign-head"),
    ).body
    if trust.current_crl is not None and orig["crl_cid"] == trust.current_crl.record_cid:
        return orig_issuer_raw
    identity_fields = (
        "issuer_pubkey",
        "issuer_certificate_cid",
        "operator_certificate_cid",
        "operator_id",
        "asn",
        "capability",
        "dependencies",
    )
    for entry in head_deps:
        if entry.get("record") != "qualified-issuer-source":
            continue
        cand_raw = cut.blob(entry["cid"])
        try:
            cand = trust.verify_qualified_issuer_source(cand_raw).body
        except DynError:
            continue
        if all(cand[k] == orig[k] for k in identity_fields):
            return cand_raw
    return orig_issuer_raw


def _open_admitted_qualification(cut, trust, inputs):
    from mesh.control import open_admission as OA
    from mesh.control.native_capability_policy import subject_row
    subject = inputs.subject
    run = S.RUN_OBJECTS.decode(envelope.open_envelope(cut.blob(inputs.closure.run_object_cid))["body"])
    admit_reader = getattr(cut, "_open_admission_reader", None)
    if not OA.is_enabled(run) or admit_reader is None:
        return None, None
    head_time = cut._head["time_unix_ms"]
    _admit_rec, admit_raw = admit_reader.verify_participant(
        subject.participant_id,
        subject.incarnation,
        capacity_class=subject.capacity_class,
        node_pubkey=subject.node_pubkey,
        now_ms=head_time,
    )
    table = S.validate_capability_limits(cut.blob(inputs.closure.capability_limits_cid), run)
    row = subject_row(
        table,
        subject.capacity_class,
        subject.participant_id,
        subject.incarnation,
        run_object=run,
        admission_reader=admit_reader,
        now_ms=head_time,
    )
    _require(row["owner_eligible"] is False and row["block_cap_1x"] == 0 and row["block_cap_2x"] == 0,
             D.REFUSED_CAPACITY, "open-admitted learner must not claim owner eligibility")
    part = cut.current_participant(subject.participant_id)
    session = cut.session(subject.participant_id, subject.incarnation)
    term_key = "pterm/" + subject.participant_id
    term = cut.record("members", term_key, R.PTERM)
    p, sess, t = part.value, session.value, term.value
    _require(
        (p["node_pubkey"], p["incarnation"], p["capacity_class"], p["package_digest"], p["status"])
        == (subject.node_pubkey, subject.incarnation, subject.capacity_class, subject.package_digest, "live"),
        detail="installed open-admitted member identity/package differs",
    )
    _require(p["token_id"] == inputs.token_id, D.CERT_INVALID, "member/Join token differs")
    _require(t["status"] == "live" and t["incarnation"] == subject.incarnation and t["participant_term"] == p["term"],
             D.REFUSED_AUTH, "open-admitted pterm not live")
    policy = cut.policy()
    _require(head_time < sess["fresh_until"] and trust.clock() < sess["fresh_until"],
             D.REFUSED_AUTH, "session not fresh")
    _require(policy.value["run_status"] != "TRAINING" or sess["training_entitled"] is True,
             D.REFUSED_AUTH, "training session not entitled")
    _require(row["measured_tokens_per_s"] >= row["min_tokens_per_s"],
             D.REFUSED_CAPACITY, "rate below class floor")
    _require(row["grant_token_cap"] <= row["measured_tokens_per_s"] * run["limits"]["grant_target_s"],
             D.REFUSED_CAPACITY, "grant cap exceeds measurement")
    cut._participant_fences()
    absences = tuple(cut._proof(s["domain"], s["partition"], "absence") for s in cut._sources)
    records = (
        ("members", "0", "part/" + subject.participant_id, part),
        ("members", "0", "sess/" + subject.participant_id, session),
        ("members", "0", term_key, term),
        ("services", "0", "policy", policy),
    )
    from mesh.data.grants import COUNTERS
    records += tuple(("grants", s["partition"], "counters", cut.record("grants", "counters", COUNTERS,
        partition=s["partition"])) for s in cut._sources if s["domain"] == "grants")
    if sum(s["domain"] == "grants" for s in cut._sources) > 1:
        from mesh.control.services.shard_clock import AGGREGATE, AGGREGATE_KEY
        records += (("grants", "0", AGGREGATE_KEY, cut.record("grants", AGGREGATE_KEY, AGGREGATE)),)
    cut._check_current()
    evidence = {
        "execution_profile": inputs.execution_profile,
        "measured_tokens_per_s": row["measured_tokens_per_s"],
        "owner_eligible": False,
        "owner_blocks": 0,
    }
    return evidence, CapabilitySources(records, absences, admit_raw, b"", b"")


def _qualification(cut, trust, inputs):
    subject = inputs.subject
    try:
        source = cut.owner_evidence(subject.participant_id, subject.incarnation)
    except DynError as exc:
        if exc.status == D.REFUSED_STATE:
            return _open_admitted_qualification(cut, trust, inputs)
        raise
    value = source.value
    _require(value["evidence_digest"] == ids.sha256(cut.blob(value["evidence_cid"])),
             D.REFUSED_DIGEST, "evidence digest differs")
    head_deps = cbor.decode(cut.blob(inputs.closure.dependency_vector_cid))
    declared = {(e["cid"], e["record"]) for e in head_deps}

    def dependencies(cid):
        _require((cid, "source-dependency-vector") in declared, D.REFUSED_RECEIPT, "source vector not in cut")
        deps = cbor.decode(cut.blob(cid))
        S.dependency_vector_bytes(deps)
        _require({(e["cid"], e["record"]) for e in deps} <= declared,
                 D.REFUSED_RECEIPT, "typed source dependencies not in accepted cut")
        for e in deps:
            cut.blob(e["cid"])
        return deps

    deps = dependencies(value["dependencies"])
    issuers = [e for e in deps if e["record"] == "qualified-issuer-source"]
    _require(len(issuers) == 1, D.REFUSED_RECEIPT, "one current qualified issuer source required")
    issuer_raw = resolve_live_qualified_issuer(cut, trust, cut.blob(issuers[0]["cid"]), head_deps)
    issuer = trust.verify_qualified_issuer_source(issuer_raw).body
    dependencies(issuer["dependencies"])
    certificate_raw = cut.blob(issuer["issuer_certificate_cid"])
    required = {(value["evidence_cid"], "owner-capability-evidence"),
        (issuer["issuer_certificate_cid"], "operator-cert"),
        (subject.hardware_cid, "hardware"), (subject.benchmark_cid, "benchmark")}
    _require(required <= {(e["cid"], e["record"]) for e in deps}, D.REFUSED_RECEIPT,
             "qualification dependencies incomplete")
    raw = cut.blob(value["evidence_cid"])
    evidence = trust.verify_qualification(raw, issuer_certificate=certificate_raw,
                                          qualified_issuer_source=issuer_raw).body
    for name, expected in dict(**cut.binding, participant_id=subject.participant_id,
            incarnation=subject.incarnation, node_pubkey=subject.node_pubkey,
            capacity_class=subject.capacity_class, backend=subject.backend, shape_cid=subject.shape_cid,
            package_digest=subject.package_digest, hardware_cid=subject.hardware_cid,
            benchmark_cid=subject.benchmark_cid, execution_profile=inputs.execution_profile).items():
        _require(evidence[name] == expected, detail="evidence " + name + " differs")
    _require(issuer["issuer_pubkey"] != subject.node_pubkey, D.ROLE_DENIED, "self qualification")
    if evidence['execution_profile'] == 'production':
        verify_native_sources(cut, trust, evidence, deps, issuer_raw, certificate_raw)
    head_time = cut._head["time_unix_ms"]
    _require(evidence["not_before_unix_ms"] <= head_time < evidence["expiry_unix_ms"],
             D.CERT_INVALID, "evidence outside accepted time")
    part = cut.current_participant(subject.participant_id)
    session = cut.session(subject.participant_id, subject.incarnation)
    term_key = "pterm/" + subject.participant_id
    term = cut.record("members", term_key, R.PTERM)
    p, sess, t = part.value, session.value, term.value
    _require((p["node_pubkey"], p["incarnation"], p["capacity_class"], p["package_digest"], p["status"])
        == (subject.node_pubkey, subject.incarnation, subject.capacity_class, subject.package_digest, "live"),
        detail="installed member identity/package differs")
    _require(p["token_id"] == inputs.token_id, D.CERT_INVALID, "member/Join token differs")
    _require(value["participant_term"] == t["participant_term"] == p["term"]
        and value["member_digest"] == ids.sha256(part.raw)
        and value["session_digest"] == ids.sha256(session.raw), detail="member/session source differs")
    _require(value["source_generation"] == t["source_generation"]
        and t["source_revision"] <= value["source_revision"] <= source.proof.revision,
        D.REFUSED_PREDECESSOR, "evidence source floor differs")
    _require(value["fence_digest"] == bytes(32), D.REFUSED_AUTH, "fenced qualification")
    policy = cut.policy()
    _require(head_time < sess["fresh_until"] and trust.clock() < sess["fresh_until"],
        D.REFUSED_AUTH, "session not fresh")
    # B3.5.4: OPENING/GENESIS sessions deliberately lack training entitlement;
    # their qualified owners are needed for J's transition into GENESIS.
    _require(policy.value["run_status"] != "TRAINING" or sess["training_entitled"] is True,
        D.REFUSED_AUTH, "training session not entitled")
    run = S.RUN_OBJECTS.decode(envelope.open_envelope(cut.blob(inputs.closure.run_object_cid))["body"])
    from mesh.control.native_capability_policy import subject_row
    table = S.validate_capability_limits(cut.blob(inputs.closure.capability_limits_cid), run)
    row = subject_row(table, subject.capacity_class, subject.participant_id, subject.incarnation,
                      run_object=run, admission_reader=getattr(cut, "_open_admission_reader", None),
                      now_ms=head_time)
    _require(evidence["measured_tokens_per_s"] == row["measured_tokens_per_s"]
        and evidence["measured_tokens_per_s"] >= row["min_tokens_per_s"],
        D.REFUSED_CAPACITY, "rate differs from sealed measurement")
    _require(row["grant_token_cap"] <= evidence["measured_tokens_per_s"] * run["limits"]["grant_target_s"],
        D.REFUSED_CAPACITY, "grant cap exceeds measurement")
    _require(not row["owner_eligible"] or (evidence["owner_eligible"]
        and row["block_cap_2x"] <= evidence["owner_blocks"]),
        D.REFUSED_CAPACITY, "owner cap exceeds independent result")
    # Fence absence is proved by every complete accepted partition, including
    # empty partitions. Consumers must carry these absences into their CAS.
    cut._participant_fences()
    absences = tuple(cut._proof(s["domain"], s["partition"], "absence") for s in cut._sources)
    records = (("members", "0", "part/" + subject.participant_id, part),
        ("members", "0", "sess/" + subject.participant_id, session),
        ("members", "0", term_key, term),
        ("members", "0", "owner-evidence/" + subject.participant_id, source),
        ("services", "0", "policy", policy))
    from mesh.data.grants import COUNTERS
    records += tuple(("grants", s["partition"], "counters", cut.record("grants", "counters", COUNTERS,
        partition=s["partition"])) for s in cut._sources if s["domain"] == "grants")
    if sum(s["domain"] == "grants" for s in cut._sources) > 1:
        from mesh.control.services.shard_clock import AGGREGATE, AGGREGATE_KEY
        records += (("grants", "0", AGGREGATE_KEY, cut.record("grants", AGGREGATE_KEY, AGGREGATE)),)
    cut._check_current()
    return evidence, CapabilitySources(records, absences, raw, issuer_raw, certificate_raw)


def assess_owner_capability(cut: CommittedReadCut, *, trust: TrustStore,
                            subject: CapabilitySubject, join_certificate: bytes) -> CapabilityAssessment:
    with capability_cut(cut, trust):
        inputs = verify_capability_inputs(cut, trust=trust, subject=subject, join_certificate=join_certificate)
        _, sources = _qualification(cut, trust, inputs)
        return CapabilityAssessment(inputs, sources, cut, trust, join_certificate)


def verify_data_capability(cut: CommittedReadCut, *, trust: TrustStore, subject: CapabilitySubject,
                           join_certificate: bytes) -> tuple[CapabilityAssessment, int]:
    """Resolve production throughput and its exact source guards on one live cut."""
    with capability_cut(cut, trust):
        inputs = verify_capability_inputs(cut, trust=trust, subject=subject, join_certificate=join_certificate)
        evidence, sources = _qualification(cut, trust, inputs)
        _require(evidence is not None and sources is not None and evidence['execution_profile'] == 'production'
            and evidence['measured_tokens_per_s'] > 0, D.REFUSED_CAPACITY, 'positive native throughput required')
        return CapabilityAssessment(inputs, sources, cut, trust, join_certificate), evidence['measured_tokens_per_s']


def verify_owner_capability(cut: CommittedReadCut, *, trust: TrustStore,
                            subject: CapabilitySubject, join_certificate: bytes) -> CapabilityAssessment:
    """Explicit eligible result; T-06.E must still compare all sources in its CAS."""
    # Eligibility, rate and the returned compare bundle come from ONE
    # recomputation under the keeper/trust lock, including the closing check.
    with capability_cut(cut, trust):
        inputs = verify_capability_inputs(cut, trust=trust, subject=subject,
                                          join_certificate=join_certificate)
        evidence, sources = _qualification(cut, trust, inputs)
        _require(evidence is not None and sources is not None
            and evidence['execution_profile'] == 'production'
            and evidence['owner_eligible'] is True and inputs.policy_owner_eligible is True,
            D.REFUSED_CAPACITY, 'owner qualification unavailable or ineligible')
        return CapabilityAssessment(inputs, sources, cut, trust, join_certificate)


def verify_native_sources(cut, trust, evidence, deps, issuer_raw, certificate_raw):
    """Additional native attestation; old qualification/map flags cannot replace it."""
    from mesh.node_supervisor.benchmark import native_result_body, parse_native_evidence
    hw, bench = (cut.blob(evidence[k]) for k in ('hardware_cid', 'benchmark_cid'))
    captured = parse_native_evidence(hw, bench)
    _require(captured.tokens_per_s == evidence['measured_tokens_per_s']
        and captured.owner_blocks == evidence['owner_blocks']
        and captured.measured_owner_eligible is evidence['owner_eligible'],
        D.REFUSED_BINDING, 'native and signed owner measurements differ')
    native = [e['cid'] for e in deps if e['record'] == 'native-benchmark-result']
    _require(len(native) == 1, D.REFUSED_RECEIPT, 'one independently signed native result required')
    expected_raw = native_result_body(hw, bench,
        issuer_certificate_cid=evidence['issuer_certificate_cid'],
        not_before_unix_ms=evidence['not_before_unix_ms'], expiry_unix_ms=evidence['expiry_unix_ms'])
    expected = S.NATIVE_BENCHMARK_RESULT.decode(expected_raw)
    for k in S.QUALIFICATION_FIELDS:
        _require(expected[k.name] == evidence[k.name], D.REFUSED_BINDING,
                 'native qualification identity differs')
    trust.verify_native_benchmark(cut.blob(native[0]), issuer_certificate=certificate_raw,
        qualified_issuer_source=issuer_raw, expected=expected)
    return captured
