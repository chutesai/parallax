"""Offline signing, verification, and run-directory staging of native qualification closures.

Each participant supplies its own real HardwareReport and BenchmarkReceipt
produced on its hardware through BenchmarkProducer. An independent qualifier
operator (distinct from every participant node key, certified by root with
capability ``qualify-owner``) signs ``owner-capability-evidence`` and
``native-benchmark-result``, while the control service signs
``qualified-issuer-source``. All resulting content-addressed blobs are staged
under ``run_dir/native-qualification/`` so relays carry ``hw_cid`` and
``bench_cid`` (and their signed proofs) in every head dependency vector.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mesh.control import schema as S
from mesh.identity.certificates import OperatorCert, TrustStore
from mesh.node_supervisor.benchmark import native_result_body, parse_native_evidence
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

QUALIFICATION_DIR = 'native-qualification'
MANIFEST_FILE = 'manifest.cbor'


@dataclass(frozen=True)
class SignedSubjectQualification:
    participant_id: str
    incarnation: int
    capacity_class: str
    hardware_cid: bytes
    benchmark_cid: bytes
    evidence_cid: bytes
    native_result_cid: bytes
    dependencies_cid: bytes
    blobs: dict[bytes, tuple[str, bytes]]


def sign_issuer_source(
    *,
    binding: dict,
    root_seed: bytes,
    control_seed: bytes,
    issuer_seed: bytes,
    crl_cid: bytes,
    not_before_unix_ms: int,
    expiry_unix_ms: int,
    operator_id: str = 'independent-qualifier',
    asn: int = 64512,
    serial: int = 50,
    source_generation: int = 1,
    source_revision: int = 1,
) -> tuple[bytes, bytes, bytes, dict[bytes, tuple[str, bytes]]]:
    """Sign an independent qualifier OperatorCert and control-signed QualifiedIssuerSource."""
    issuer_pub = envelope.pubkey_of_seed(issuer_seed)
    cert_raw = OperatorCert(
        serial,
        operator_id,
        issuer_pub,
        ('qualify-owner',),
        not_before_unix_ms,
        expiry_unix_ms,
    ).sign(root_seed)
    cert_cid = ids.cid(cert_raw)
    issuer_deps_raw = S.dependency_vector_bytes([dict(cid=cert_cid, record='operator-cert')])
    issuer_deps_cid = ids.cid(issuer_deps_raw)
    issuer_body = dict(
        v=1,
        **S.binding_of(binding),
        issuer_pubkey=issuer_pub,
        issuer_certificate_cid=cert_cid,
        operator_certificate_cid=cert_cid,
        operator_id=operator_id,
        asn=asn,
        capability='qualify-owner',
        crl_cid=crl_cid,
        status='live',
        source_generation=source_generation,
        source_revision=source_revision,
        dependencies=issuer_deps_cid,
    )
    S.QUALIFIED_ISSUER_SOURCE.validate(issuer_body)
    issuer_raw = envelope.sign('qualified-issuer-source', issuer_body, control_seed)
    issuer_cid = ids.cid(issuer_raw)
    blobs = {
        cert_cid: ('operator-cert', cert_raw),
        issuer_deps_cid: ('source-dependency-vector', issuer_deps_raw),
        issuer_cid: ('qualified-issuer-source', issuer_raw),
    }
    return cert_cid, issuer_cid, issuer_deps_cid, blobs


def sign_subject_qualification(
    *,
    hardware_bytes: bytes,
    benchmark_bytes: bytes,
    issuer_seed: bytes,
    issuer_cert_raw: bytes,
    issuer_source_raw: bytes,
    not_before_unix_ms: int,
    expiry_unix_ms: int,
    root_pubkey: bytes,
    control_cert_raw: bytes,
    crl_raw: bytes,
    max_skew_ms: int = 5000,
    now_ms: int | None = None,
) -> SignedSubjectQualification:
    """Verify real native measurements and sign per-subject qualification envelopes."""
    parsed = parse_native_evidence(hardware_bytes, benchmark_bytes)
    b = parsed.binding
    require(parsed.measured_owner_eligible is not None, D.REFUSED_CAPACITY,
            'owner fit assessment required for signed qualification')
    issuer_pub = envelope.pubkey_of_seed(issuer_seed)
    require(issuer_pub != b.node_pubkey, D.ROLE_DENIED, 'self qualification refused')

    issuer_body = S.QUALIFIED_ISSUER_SOURCE.decode(envelope.open_envelope(issuer_source_raw)['body'])
    require(issuer_body['issuer_pubkey'] == issuer_pub, D.REFUSED_BINDING, 'issuer key differs')
    cert_cid = ids.cid(issuer_cert_raw)
    require(issuer_body['issuer_certificate_cid'] == cert_cid, D.REFUSED_BINDING, 'issuer cert CID differs')
    issuer_cid = ids.cid(issuer_source_raw)

    evidence_body = dict(
        v=1,
        run_genesis_id=b.run_genesis_id,
        run_id=b.run_id,
        lineage_id=b.lineage_id,
        shape_cid=b.shape_cid,
        package_digest=b.package_cid[len(ids.CID_PREFIX):],
        participant_id=b.participant_id,
        incarnation=b.incarnation,
        node_pubkey=b.node_pubkey,
        capacity_class=b.capacity_class,
        backend=b.backend,
        architecture='arm64',
        rank_count=1,
        accelerator_count=1,
        execution_profile=b.execution_profile,
        hardware_cid=parsed.hardware_cid,
        benchmark_cid=parsed.benchmark_cid,
        issuer_certificate_cid=cert_cid,
        issuer_operator_id=issuer_body['operator_id'],
        issuer_asn=issuer_body['asn'],
        owner_eligible=bool(parsed.measured_owner_eligible),
        owner_blocks=parsed.owner_blocks,
        measured_tokens_per_s=parsed.tokens_per_s,
        not_before_unix_ms=not_before_unix_ms,
        expiry_unix_ms=expiry_unix_ms,
    )
    S.OWNER_CAPABILITY_EVIDENCE.validate(evidence_body)
    evidence_raw = envelope.sign('owner-capability-evidence', evidence_body, issuer_seed)
    evidence_cid = ids.cid(evidence_raw)

    native_body_raw = native_result_body(
        hardware_bytes,
        benchmark_bytes,
        issuer_certificate_cid=cert_cid,
        not_before_unix_ms=not_before_unix_ms,
        expiry_unix_ms=expiry_unix_ms,
    )
    native_result_raw = envelope.sign('native-benchmark-result', native_body_raw, issuer_seed)
    native_result_cid = ids.cid(native_result_raw)

    # Verify with the real TrustStore before emitting.
    clock_ms = (not_before_unix_ms + 1) if now_ms is None else now_ms
    trust = TrustStore(
        [root_pubkey],
        binding=dict(run_genesis_id=b.run_genesis_id, run_id=b.run_id, lineage_id=b.lineage_id),
        max_skew_ms=max_skew_ms,
        clock=lambda: clock_ms,
    )
    trust.add_control_service(control_cert_raw)
    trust.add_operator(issuer_cert_raw)
    trust.install_crl(crl_raw, head_time_unix_ms=clock_ms)
    with trust.current_head(ids.cid(crl_raw), is_current=lambda: True):
        trust.verify_qualified_issuer_source(issuer_source_raw)
        trust.verify_qualification(
            evidence_raw,
            issuer_certificate=issuer_cert_raw,
            qualified_issuer_source=issuer_source_raw,
        )
        trust.verify_native_benchmark(
            native_result_raw,
            issuer_certificate=issuer_cert_raw,
            qualified_issuer_source=issuer_source_raw,
            expected=S.NATIVE_BENCHMARK_RESULT.decode(native_body_raw),
        )

    deps = cbor.sorted_iarray(
        [
            dict(cid=evidence_cid, record='owner-capability-evidence'),
            dict(cid=issuer_cid, record='qualified-issuer-source'),
            dict(cid=cert_cid, record='operator-cert'),
            dict(cid=parsed.hardware_cid, record='hardware'),
            dict(cid=parsed.benchmark_cid, record='benchmark'),
            dict(cid=native_result_cid, record='native-benchmark-result'),
        ],
        ('cid',),
    )
    deps_raw = S.dependency_vector_bytes(deps)
    deps_cid = ids.cid(deps_raw)

    blobs = {
        parsed.hardware_cid: ('hardware', hardware_bytes),
        parsed.benchmark_cid: ('benchmark', benchmark_bytes),
        evidence_cid: ('owner-capability-evidence', evidence_raw),
        native_result_cid: ('native-benchmark-result', native_result_raw),
        deps_cid: ('source-dependency-vector', deps_raw),
    }
    return SignedSubjectQualification(
        participant_id=b.participant_id,
        incarnation=b.incarnation,
        capacity_class=b.capacity_class,
        hardware_cid=parsed.hardware_cid,
        benchmark_cid=parsed.benchmark_cid,
        evidence_cid=evidence_cid,
        native_result_cid=native_result_cid,
        dependencies_cid=deps_cid,
        blobs=blobs,
    )


def stage_qualification_dir(
    run_dir: Path,
    *,
    binding: dict,
    issuer_blobs: dict[bytes, tuple[str, bytes]],
    issuer_cid: bytes,
    issuer_cert_cid: bytes,
    issuer_deps_cid: bytes,
    subjects: list[SignedSubjectQualification],
) -> Path:
    """Write content-addressed qualification blobs and manifest under run_dir/native-qualification/."""
    qdir = Path(run_dir) / QUALIFICATION_DIR
    qdir.mkdir(parents=True, exist_ok=True)
    all_blobs: dict[bytes, tuple[str, bytes]] = {}
    for cid, item in issuer_blobs.items():
        all_blobs[cid] = item
    subject_rows = []
    for sub in subjects:
        for cid, item in sub.blobs.items():
            if cid in all_blobs:
                require(all_blobs[cid] == item, D.REFUSED_BINDING, 'conflicting qualification blob')
            else:
                all_blobs[cid] = item
        subject_rows.append(dict(
            participant_id=sub.participant_id,
            incarnation=sub.incarnation,
            capacity_class=sub.capacity_class,
            hardware_cid=sub.hardware_cid,
            benchmark_cid=sub.benchmark_cid,
            evidence_cid=sub.evidence_cid,
            native_result_cid=sub.native_result_cid,
            dependencies_cid=sub.dependencies_cid,
        ))
    entries = []
    for cid in sorted(all_blobs):
        record, raw = all_blobs[cid]
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST, 'qualification blob CID mismatch')
        (qdir / f'{cid.hex()}.cbor').write_bytes(raw)
        entries.append(dict(cid=cid, record=record))
    manifest = dict(
        v=1,
        **S.binding_of(binding),
        issuer_cid=issuer_cid,
        issuer_cert_cid=issuer_cert_cid,
        issuer_dependencies_cid=issuer_deps_cid,
        subjects=cbor.sorted_iarray(subject_rows, ('participant_id', 'incarnation')),
        entries=cbor.sorted_iarray(entries, ('cid',)),
    )
    (qdir / MANIFEST_FILE).write_bytes(cbor.encode(manifest))
    return qdir


def load_qualification_dir(run_dir: Path, binding: dict) -> tuple[dict, dict[bytes, tuple[str, bytes]]] | None:
    """Load and digest-check staged qualification blobs from run_dir/native-qualification/."""
    qdir = Path(run_dir) / QUALIFICATION_DIR
    mpath = qdir / MANIFEST_FILE
    if not mpath.is_file():
        return None
    manifest = cbor.decode(mpath.read_bytes())
    require(type(manifest) is dict and manifest.get('v') == 1, D.REFUSED_BINDING)
    require(S.binding_of(manifest) == S.binding_of(binding), D.WRONG_RUN)
    blobs: dict[bytes, tuple[str, bytes]] = {}
    for entry in manifest['entries']:
        cid = entry['cid']
        record = entry['record']
        path = qdir / f'{cid.hex()}.cbor'
        require(path.is_file(), D.RETRY_UNAVAILABLE, f'qualification blob missing: {record}')
        raw = path.read_bytes()
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST, f'qualification blob corrupted: {record}')
        blobs[cid] = (record, raw)
    return manifest, blobs
