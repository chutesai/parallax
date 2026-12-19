"""Production R4 inputs and durable alarms, on the existing control graph."""
import threading

from mesh.control import heads, schema as S, txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


class LiveTrust:
    """R4 retains no obsolete TrustStore when the relay adopts a newer CRL."""
    def __init__(self, runtime):
        self.runtime = runtime

    def __getattr__(self, name):
        r = self.runtime
        with r.current_sources.cut():
            value = getattr(r.trust, name)
            if not callable(value):
                return value
        def call(*args, **kwargs):
            with r.current_sources.cut():
                return getattr(r.trust, name)(*args, **kwargs)
        return call


ADMISSION_SEAL_DOMAIN = b'parallax/admission-seal/v1\x00'
ADMISSION_SEAL_FILE = 'admission-seal.cbor'


def sign_admission_seal(*, binding, policy_bytes, sybil_bytes, signed_asn_snapshot, root_seed):
    """Sign an offline coordinator admission seal binding policy, sybil, and ASN snapshot bytes."""
    from nacl.signing import SigningKey
    body = dict(
        v=1,
        **S.binding_of(binding),
        policy_sha256=ids.sha256(policy_bytes),
        sybil_policy_sha256=ids.sha256(sybil_bytes),
        asn_snapshot_sha256=ids.sha256(signed_asn_snapshot),
    )
    body_bytes = cbor.encode(body)
    sig = SigningKey(bytes(root_seed)).sign(ADMISSION_SEAL_DOMAIN + body_bytes).signature
    return cbor.encode(dict(v=1, alg='Ed25519', body=body_bytes, sig=bytes(sig)))


def verify_admission_seal(raw, *, root_pubkey, binding, policy_bytes, sybil_bytes, signed_asn_snapshot) -> bool:
    """Fail-closed Ed25519 verification of an offline coordinator admission seal."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey
    try:
        env = cbor.decode(raw, max_size=4096)
        if (type(env) is not dict or set(env) != {'v', 'alg', 'body', 'sig'}
                or env['v'] != 1 or env['alg'] != 'Ed25519'
                or type(env['body']) is not bytes or type(env['sig']) is not bytes
                or len(env['sig']) != 64):
            return False
        VerifyKey(bytes(root_pubkey)).verify(ADMISSION_SEAL_DOMAIN + env['body'], env['sig'])
        body = cbor.decode(env['body'], max_size=4096)
        if (type(body) is not dict or set(body) != {
                'v', 'run_genesis_id', 'run_id', 'lineage_id',
                'policy_sha256', 'sybil_policy_sha256', 'asn_snapshot_sha256'}
                or body['v'] != 1
                or S.binding_of(body) != S.binding_of(binding)
                or body['policy_sha256'] != ids.sha256(policy_bytes)
                or body['sybil_policy_sha256'] != ids.sha256(sybil_bytes)
                or body['asn_snapshot_sha256'] != ids.sha256(signed_asn_snapshot)):
            return False
        return True
    except (BadSignatureError, DynError, cbor.CanonicalError, ValueError, TypeError, OSError):
        return False


class AdmissionMount:
    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.RLock()
        self.guard = None
        self.head = None

    def _verify_production_seal(self, *, policy_bytes, sybil_bytes, signed_asn_snapshot) -> bool:
        r = self.runtime
        seal_path = r.config.run_dir / ADMISSION_SEAL_FILE
        if seal_path.is_symlink() or not seal_path.is_file():
            return False
        try:
            raw = seal_path.read_bytes()
            root_pubkey = (r.config.run_dir / 'root.pub').read_bytes()
        except OSError:
            return False
        return verify_admission_seal(
            raw,
            root_pubkey=root_pubkey,
            binding=r.ro,
            policy_bytes=policy_bytes,
            sybil_bytes=sybil_bytes,
            signed_asn_snapshot=signed_asn_snapshot,
        )

    def prepare(self):
        from mesh.identity.asn_source import source_cid
        from mesh.runtime.backbone.dyn_handlers.identity import install_admission_ingress
        r = self.runtime
        with self.lock:
            if self.head is not None:
                return
            with r.current_sources.cut() as accepted:
                record = S.ADMISSION_POLICY.decode(r.current_sources.blob(accepted.policy['rate_limits']))
                raw = r.sink.required_get(source_cid(record['asn_source']))
                if raw is None:
                    raise DynError(D.RETRY_UNAVAILABLE, 'operator-signed admission ASN source unavailable')
                body = S.ADMISSION_ASN.decode(envelope.open_envelope(raw)['body'])
                operators = {v['operator_cert'] for v in r.relays.values()
                    if ids.cid(v['operator_cert']) == body['operator_certificate_cid']}
                if len(operators) != 1:
                    raise DynError(D.CERT_INVALID, 'ASN operator certificate unavailable')
                install_admission_ingress(r, policy_copy=accepted.policy, policy_record=record,
                    signed_asn_snapshot=raw, operator_certificate=operators.pop(),
                    alarm_sink=self.persist_alarm,
                    committed_head_digest=ids.sha256(envelope.open_envelope(accepted.head_env)['body']),
                    verify_seal=self._verify_production_seal,
                    trust_store=LiveTrust(r))
                self.head = accepted
            service = r.members_service
            if service is not None:
                self.bind_members(service)

    def bind_members(self, service):
        from mesh.runtime.backbone.dyn_handlers.identity import bind_admission_members
        with self.lock:
            if self.head is not None:
                bind_admission_members(self.runtime, service.members)
                for aggregator in service.aggregators.values():
                    aggregator.admission_reader = service.members.admission_reader

    def pending(self):
        limiter = getattr(self.runtime, 'admission_rate_limiter', None)
        return limiter is not None and any(limiter.alerts.pending_counts.values())

    def flush(self, guard):
        with self.lock:
            self.guard = guard
            try:
                limiter = getattr(self.runtime, 'admission_rate_limiter', None)
                return 0 if limiter is None else limiter.flush_alerts()
            finally:
                self.guard = None

    def persist_alarm(self, notification, evidence):
        """Original incident/evidence commit under E(supervisor), with receipt.

        The retained head names the policy cut used to construct this producer;
        it never authorizes admission or refreshes the current trust store.
        A missing/pruned source or moved policy refuses rather than re-signing
        the incident against another head.
        """
        from mesh.control.services.placement import ALARM
        from mesh.runtime.backbone.dyn_handlers.ratelimit import admission_alarm_record
        r, p, guard, original = self.runtime, self.runtime.services_partition, self.guard, self.head
        if guard is None or original is None:
            raise DynError(D.RETRY_NOT_LEADER, 'admission alarm requires existing supervisor election')
        current = r.current_sources.read()
        if current.policy['rate_limits'] != original.policy['rate_limits']:
            raise DynError(D.REFUSED_POLICY, 'admission alarm source policy moved')
        incident = notification['incident_id']
        peer = r.node.peer_id.hex()
        scope = 'admission/'+peer
        alarm_id = ids.sha256(cbor.encode(['admission-alarm', incident])).hex()[:32]
        descriptor, alarm, blob = ('admission-alarm/'+peer+'/'+alarm_id, 'alarm/'+peer+'/'+alarm_id,
            'admission-evidence/'+peer+'/'+ids.cid(evidence).hex())
        source = f"heads/{original.head['seq']}"
        index = 'replay/index/admission.alarms'
        keys = ['policy', 'route', source, descriptor, alarm, blob, index]
        q, phash = T.q_key('admission-alarm', peer, incident), T.payload_hash(dict(notification=notification, evidence=evidence))
        def build(reads):
            policy = S.POLICY_COPIES.decode(reads.get('policy').value)
            if policy['rate_limits'] != r.admission_settings.record_cid:
                raise T.Refuse(D.REFUSED_POLICY)
            head = reads.get(source)
            raw = envelope.open_envelope(original.head_env)['body']
            if head is None or head.value != raw:
                raise T.Refuse(D.REFUSED_PREDECESSOR, 'original admission alarm head unavailable')
            bundle = S.HEAD_BUNDLE.decode(r.sink.required_get(original.head['head_bundle_cid']))
            encoded = admission_alarm_record(notification, evidence, settings=r.admission_settings,
                head_cid=original.head_cid, head_env=original.head_env, policy_copy=original.policy,
                scope=scope, observed_unix_ms=cbor.decode(evidence)['first_refused_ms'],
                source_generation=original.policy['policy_seq'], source_revision=head.mod_revision,
                dependencies=bundle['dependency_vector_cid'])
            tx = T.Txn(p).lineage(r.binding).leader(guard, service='supervisor')
            tx.policy(reads.get('policy'), supported_versions=(2,)).enabled(reads.get('route'))
            tx.row(source, head)
            for key, value in ((descriptor, encoded), (blob, evidence), (alarm, ALARM.encode(dict(v=1,
                    term=1, scope=scope, reason='degraded', missing_cids=[], incident_id=alarm_id,
                    state='OPEN', first_evidence=notification['first_evidence'],
                    decision_binding=ids.sha256(cbor.encode(dict(incident_id=alarm_id,
                        reason=notification['reason'], committed_head_digest=notification['committed_head_digest']))),
                    committed_head_digest=notification['committed_head_digest'])))):
                tx.absent(key).put(key, value)
            tx.charge_replay('admission.alarms', reads.get(index), live_window=r.ro['replay_window_keys'],
                source_lineage=r.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', r.binding)
            return tx
        out = T.commit(r.store, p, q=q, phash=phash, read_suffixes=keys, build=build,
            classify=lambda reads: D.REFUSED_PREDECESSOR)
        if not out.ok:
            raise DynError(out.status, out.detail)
