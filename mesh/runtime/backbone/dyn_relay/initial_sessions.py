"""Authenticated cold-v2 relay sources under the original A0-09 elections.

This finite bootstrap has no application-service effects. Each real relay
publishes a node-signed request bound to its own live lease. The original
partition leaders first close bootstrap durably, then the elected registry
installs the source, then the original projectors import it. Only after the
whole graph exists can the original heads leader publish the first head.
Normal service work and every subsequent election use EligibleRelayReader.
No expired session, accepted floor, or prior closure reopens this protocol.
"""
import os

from mesh.control import members as M, projection as P, schema as S, txn as T
from mesh.control.lease import LeaseKeeper
from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
from mesh.control.services.placement import source_copy_digest
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, detail, status=D.REFUSED_AUTH):
    if not ok:
        raise DynError(status, detail)


class InitialRelaySessions:
    """One immutable original session request per fresh relay process."""

    def __init__(self, runtime):
        self.r = r = runtime
        self.p = S.Partition(r.binding['run_id'], 'relays')
        self.keeper = None
        self.raw = None
        self.peers = tuple(sorted(r.relays))
        self.owners = {'members': 'members', 'relays': 'registry',
            **{d: 'source-proj' for d in P.AUTHORIZING}}

    def _certify(self, peer, *, require_voter=False):
        r = self.r
        require(peer in self.peers and peer in r.relays, 'initial relay required', D.ROLE_DENIED)
        r._bootstrap_role(peer, 'relay')
        if require_voter or peer in r.voters:
            require(peer in r.voters, 'initial voter required', D.ROLE_DENIED)
            r._bootstrap_role(peer, 'control-member')
        artifact = r.relays[peer]
        role = r.trust.verify_role(artifact['relay_cert'], node_pubkey=artifact['node_pubkey'],
            handshake_peer_id=peer, role='relay')
        require(not r.trust.is_revoked(role), 'initial relay role revoked', D.REVOKED)

    def _validate(self, raw, row, peer, *, admitting=True):
        r = self.r
        self._certify(peer)
        artifact = r.relays[peer]
        value = S.INITIAL_RELAY_SESSION.validate(envelope.verify(
            'initial-relay-session', raw, artifact['node_pubkey']).body)
        require(S.binding_of(value) == S.binding_of(r.binding)
            and value['peer_id'] == peer and value['pubkey'] == artifact['node_pubkey']
            and value['term'] == 1 and value['run_object_cid'] == r.plan.run_object_cid
            and value['cluster_genesis_cid'] == ids.cid((r.config.run_dir/'cluster-genesis.cbor').read_bytes())
            and value['relay_set_cid'] == ids.cid(r.initial_relay_set_env)
            and value['role_cert_cid'] == ids.cid(artifact['relay_cert'])
            and value['operator_cert_cid'] == ids.cid(artifact['operator_cert']),
            'initial session closure differs', D.REFUSED_BINDING)
        require(row is not None and row.value == raw and row.lease == int(value['lease_id']) > 0,
            'initial session lease absent or changed')
        if admitting:
            require(r.clock() < value['original_deadline_unix_ms'], 'original initial session deadline expired', D.REFUSED_DEADLINE)
        return value

    def _requests(self):
        rows = T.read(self.r.store, self.p, [f'initial-session/{p.hex()}' for p in self.peers])
        result = []
        for peer in self.peers:
            row = rows.get(f'initial-session/{peer.hex()}')
            require(row is not None, 'waiting for real initial relay session', D.RETRY_UNAVAILABLE)
            result.append((peer, row, self._validate(row.value, row, peer)))
        return result

    def prepare(self):
        """Publish a proof request, never an authorization row or seeded source."""
        r = self.r
        require(r._genesis_bootstrap_open() and r.acceptor.floor is None,
            'previous relay authority/floor cannot reopen initial sessions')
        crl = (r.config.run_dir/'crl.cbor').read_bytes()
        # There is no citing head in this explicitly guarded cold window.
        # This is the original signed offline checkpoint, as in v2._assert_crl;
        # launch wall time is not a head timestamp. Verify its exact certified
        # signer before using its authenticated checkpoint time. install_crl
        # still checks the live issuer, binding, monotone sequence and complete
        # revocations. Every REAL head later supplies its own citing time.
        checkpoint = envelope.verify('crl',crl,r.plan.control_service_pubkey)
        r.trust.install_crl(crl, head_time_unix_ms=checkpoint.body['time_unix_ms'])
        self._certify(r.node.peer_id)
        path = r.config.state_dir/'initial-session.cbor'
        require(not path.exists(), 'original initial session already exists; recovery must retain its identity')
        lease, ttl = r.store.lease_grant(30)
        self.keeper = LeaseKeeper(r.store, lease, ttl).start()
        value = dict(v=2, **S.binding_of(r.binding), peer_id=r.node.peer_id,
            pubkey=r.node.node_pubkey, term=1, lease_id=str(lease), nonce=os.urandom(16).hex(),
            run_object_cid=r.plan.run_object_cid,
            cluster_genesis_cid=ids.cid((r.config.run_dir/'cluster-genesis.cbor').read_bytes()),
            relay_set_cid=ids.cid(r.initial_relay_set_env),
            role_cert_cid=ids.cid(r.relays[r.node.peer_id]['relay_cert']),
            operator_cert_cid=ids.cid(r.relays[r.node.peer_id]['operator_cert']),
            original_deadline_unix_ms=r.clock()+r.ro['timing']['T_stale'])
        S.INITIAL_RELAY_SESSION.validate(value)
        self.raw = envelope.sign('initial-relay-session', value, r.node.seed)
        from .runtime import atomic_write
        atomic_write(path, self.raw)
        key, closed = f'initial-session/{r.node.peer_id.hex()}', r._v2_bootstrap_suffixes()['closed']
        q = T.q_key('initial-session', r.node.peer_id, value['nonce'])
        phash = T.payload_hash(self.raw)
        def build(reads):
            require(r.clock() < value['original_deadline_unix_ms'], 'initial request deadline', D.REFUSED_DEADLINE)
            tx = T.Txn(self.p).lineage(r.binding).policy(reads.get('policy'), supported_versions=(2,))
            tx.absent(key).absent(closed).absent('fence/relay/'+r.node.peer_id.hex())
            tx.put(key, self.raw, lease=lease)
            tx.charge_replay('initial.requests', reads.get('replay/index/initial.requests'),
                live_window=r.ro['replay_window_keys'], source_lineage=r.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', r.binding)
            return tx
        out = T.commit(r.store, self.p, q=q, phash=phash,
            read_suffixes=['policy', key, closed, 'fence/relay/'+r.node.peer_id.hex(),
                'replay/index/initial.requests'], build=build, attempts=8,
            retry_min_ms=r.ro['limits']['cas_retry_min_ms'],
            retry_max_ms=r.ro['limits']['cas_retry_max_ms'])
        require(out.ok, out.detail or out.status.name, out.status)

    def stop(self):
        if self.keeper is not None:
            self.keeper.stop(revoke=True)

    def _effect(self, domain, service, lead, kind, peer, request, values, *, extra=()):
        """Original guarded, receipted, partition-local CAS for every phase."""
        r = self.r
        p = S.Partition(r.binding['run_id'], domain)
        require(lead.partition == p and lead.service == service and not lead.lost,
            'original live bootstrap election required', D.RETRY_NOT_LEADER)
        require(lead.record['principal_peer_id'] == r.node.peer_id
            and lead.record['election_generation'] == 1, 'initial election generation differs')
        self._certify(r.node.peer_id, require_voter=True)
        q = T.q_key('initial', kind, peer, ids.sha256(request.value).hex())
        phash = T.payload_hash(dict(kind=kind, request=request.value,
            values=[dict(key=k, value=v, lease=lid) for k, v, lid in values]))
        scope = 'initial.'+kind
        index = 'replay/index/'+scope
        keys = ['policy', index, *extra, *(k for k, _, _ in values)]
        request_key = f'initial-session/{peer.hex()}'
        if p == self.p:
            keys.append(request_key)
        def build(reads):
            self._validate(request.value, request, peer)
            # Validate source liveness again, while every local copied key and
            # lease is conjoined below; remote rows are never local compares.
            current, _ = r.store.get(self.p.key(f'initial-session/{peer.hex()}'))
            require(current == request, 'original session request moved')
            tx = T.Txn(p).lineage(r.binding).leader(lead.guard, service=service)
            tx.policy(reads.get('policy'), supported_versions=(2,))
            if p == self.p:
                require(reads.get(request_key) == request, 'original local request changed')
                tx.row(request_key, request).lease(request_key, request.lease)
            for key in extra:
                if key.startswith('fence/'):
                    require(reads.get(key) is None, 'initial relay fenced')
                if key.startswith('relay-bootstrap-closed/'):
                    require(reads.get(key) is not None and reads.get(key).lease == 0
                        and reads.get(key).value == self._auth(S.INITIAL_RELAY_SESSION.decode(
                            envelope.open_envelope(request.value)['body'])), 'durable bootstrap closure differs')
                if key.startswith('relay/'):
                    approved = S.RELAY_SET.decode(envelope.verify('relay-set', r.initial_relay_set_env,
                        r.plan.control_service_pubkey).body_bytes)
                    record = next(row for row in approved['entries'] if row['peer_id'] == peer)
                    require(reads.get(key) is not None and reads.get(key).value == S.RELAY_RECORD.encode(record),
                        'initial relay changed from signed genesis', D.REFUSED_PREDECESSOR)
                tx.row(key, reads.get(key))
            for key, raw, lid in values:
                old = reads.get(key)
                require(old is None or old.value == raw and old.lease == lid,
                    'initial source/closure cannot be overwritten', D.REFUSED_PREDECESSOR)
                if key.startswith('relay-bootstrap-closed/') and old is not None:
                    require(lead.guard.mod_revision < old.create_revision,
                        'election acquired after durable bootstrap closure')
                tx.row(key, old).put(key, raw, lease=lid)
            tx.charge_replay(scope, reads.get(index), live_window=r.ro['replay_window_keys'],
                source_lineage=r.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', r.binding)
            return tx
        out = T.commit(r.store, p, q=q, phash=phash, read_suffixes=keys,
            build=build, attempts=1)
        require(out.ok, out.detail or out.status.name, out.status)

    @staticmethod
    def _auth(value):
        return RELAY_AUTH.encode(dict(v=1, peer_id=value['peer_id'], pubkey=value['pubkey'],
            role='relay', term=value['term'], lease_id=value['lease_id']))

    def _leaders_ready(self):
        r = self.r
        for domain, service in self.owners.items():
            p = S.Partition(r.binding['run_id'], domain)
            row, _ = r.store.get(p.key(S.svc_key(service, p)))
            if row is None or row.lease <= 0:
                return False
            value = S.LEADER_RECORD.decode(row.value)
            require(value['election_generation'] == 1 and value['principal_peer_id'] in r.voters,
                'first source requires original initial-voter election')
        hp = r.services_partition
        row, _ = r.store.get(hp.key(S.svc_key('heads', hp)))
        return row is not None and row.lease > 0 and S.LEADER_RECORD.decode(row.value)['election_generation'] == 1

    def _closed_everywhere(self, requests):
        for domain in S.DOMAINS:
            p = S.Partition(self.p.run_id, domain)
            rows = T.read(self.r.store, p, [S.rest('relay-bootstrap-closed', peer) for peer, _, _ in requests])
            for peer, _, value in requests:
                row = rows.get(S.rest('relay-bootstrap-closed', peer))
                if row is None or row.lease != 0 or row.value != self._auth(value):
                    return False
        return True

    def _dependencies(self, peer, request, value):
        r = self.r
        artifact = r.relays[peer]
        policy = S.RELAY_OPERATOR_POLICY.encode(dict(v=1, **S.binding_of(r.binding),
            operator_ids=sorted({S.RELAY_RECORD.decode(row.value)['operator_id']
                for row in r.store.range_prefix(self.p.key('relay/'))[0]}), third_party_relays=False))
        # The operator set is explicitly authorized by the original control-
        # signed RelaySet, not by network topology or the presence of a socket.
        approved = S.RELAY_SET.decode(envelope.verify('relay-set', r.initial_relay_set_env,
            r.plan.control_service_pubkey).body_bytes)
        require(cbor.decode(policy)['operator_ids'] == sorted({row['operator_id'] for row in approved['entries']}),
            'operator policy differs from signed initial RelaySet', D.REFUSED_POLICY)
        objects = [(r.plan.run_object_env, 'run-object'), (r.initial_relay_set_env, 'relay-set'),
            (artifact['operator_cert'], 'operator-cert'), (artifact['relay_cert'], 'role-cert'),
            ((r.config.run_dir/'cluster-genesis.cbor').read_bytes(), 'cluster-genesis'),
            ((r.config.run_dir/'crl.cbor').read_bytes(), 'crl'),
            ((r.config.run_dir/'control-service-cert.cbor').read_bytes(), 'control-service-cert'),
            (request.value, 'initial-relay-session'), (policy, 'relay-operator-policy')]
        q = T.q_key('genesis', r.ro['run_genesis_id'], 'relays', '0', 0)
        receipt, _ = T.get_receipt(r.store, self.p, q)
        require(receipt is not None, 'original relay genesis receipt required', D.REFUSED_RECEIPT)
        objects.append((receipt.value, 'operation-receipt'))
        q = T.q_key('initial-session', peer, value['nonce'])
        receipt, _ = T.get_receipt(r.store, self.p, q)
        require(receipt is not None and S.OPERATION_RECEIPT.decode(receipt.value)['payload_hash'] == T.payload_hash(request.value),
            'original signed session request receipt required', D.REFUSED_RECEIPT)
        objects.append((receipt.value, 'operation-receipt'))
        for raw, _ in objects:
            r.sink.put(ids.cid(raw), raw)
        deps = S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=ids.cid(raw), record=record) for raw, record in objects], ('cid',)))
        r.sink.put(ids.cid(deps), deps)
        return ids.cid(deps)

    def _sources(self, requests, lead):
        for peer, request, value in requests:
            dep = self._dependencies(peer, request, value)
            source = S.RELAY_ELIGIBILITY_SOURCE.encode(dict(v=1, binding=S.binding_of(self.r.binding),
                peer_id=peer, pubkey=value['pubkey'], role_cert_cid=value['role_cert_cid'],
                operator_cert_cid=value['operator_cert_cid'], term=1, lease_id=value['lease_id'],
                status='live', source_generation=1, source_revision=request.mod_revision,
                dependencies=dep, fence=bytes(32)))
            suffix = peer.hex()
            values = [(S.rest('relay-auth', peer), self._auth(value), int(value['lease_id'])),
                (S.rest('relay-sess', peer), RELAY_SESSION.encode(dict(v=1, peer_id=peer,
                    term=1, lease_id=value['lease_id'])), int(value['lease_id'])),
                ('relay-eligibility/'+suffix, source, 0)]
            self._effect('relays', 'registry', lead, 'source', peer, request, values,
                extra=('relay/'+suffix, S.rest('relay-bootstrap-closed', peer), 'fence/relay/'+suffix))

    def _project(self, domain, service, lead, requests):
        for peer, request, value in requests:
            suffix = peer.hex()
            source = T.read(self.r.store, self.p, ['relay/'+suffix, 'relay-eligibility/'+suffix,
                S.rest('relay-auth', peer), S.rest('relay-sess', peer), 'fence/relay/'+suffix])
            raw = source.get('relay-eligibility/'+suffix)
            if raw is None:
                return
            evidence = S.RELAY_ELIGIBILITY_SOURCE.decode(raw.value)
            expected = dict(v=1, binding=S.binding_of(self.r.binding), peer_id=peer,
                pubkey=value['pubkey'], role_cert_cid=value['role_cert_cid'], operator_cert_cid=value['operator_cert_cid'],
                term=1, lease_id=value['lease_id'], status='live', source_generation=1,
                source_revision=request.mod_revision, dependencies=self._dependencies(peer, request, value), fence=bytes(32))
            require(evidence == expected, 'committed initial source differs from original signed request', D.REFUSED_RECEIPT)
            require(source.get('fence/relay/'+suffix) is None, 'initial source fenced')
            relay = source.get('relay/'+suffix)
            require(relay is not None, 'initial relay record missing')
            copy = dict(v=1, term=1, copy_kind='relay', source_domain='relays', source_partition='0',
                source_lineage=self.r.binding['lineage_id'], source_generation=1,
                source_revision=evidence['source_revision'], payload_cid=ids.cid(relay.value),
                payload_digest=ids.sha256(relay.value), dependencies=evidence['dependencies'])
            copy['decision_digest'] = source_copy_digest(copy)
            self.r.sink.put(ids.cid(relay.value), relay.value)
            cursor = M.PROJECTION_CURSOR.encode(dict(v=1, term=1, source_partition='0',
                source_lineage=self.r.binding['lineage_id'], source_generation=1,
                source_revision=evidence['source_revision'], source_digest=copy['decision_digest'],
                floor_generation=1, heartbeat_seq=0, fresh_until=0,
                dependencies=evidence['dependencies'], lease_generation=0))
            values = [('relay-eligibility/'+suffix, raw.value, 0),
                ('relay-copy/'+suffix, P.SOURCE_COPY.encode(copy), 0),
                ('source/relay-eligibility/'+suffix, cursor, 0), ('source/relay-copy/'+suffix, cursor, 0)]
            for key in (S.rest('relay-auth', peer), S.rest('relay-sess', peer)):
                row = source.get(key)
                require(row is not None and row.lease == int(value['lease_id']), 'initial source lease lost')
                values.append((key, row.value, row.lease))
            self._effect(domain, service, lead, 'projection', peer, request, values,
                extra=(S.rest('relay-bootstrap-closed', peer), 'fence/relay/'+suffix))

    def step(self, key, lead):
        """Finish this original bootstrap operation, then ordinary checks resume."""
        r = self.r
        require(r.acceptor.floor is None and r.sink.pointer() is None, 'bootstrap already ended')
        require(self.keeper is not None and not self.keeper.lost.is_set(), 'local initial session lease lost')
        if not self._leaders_ready():
            return
        requests = self._requests()
        domain, service = key
        if self.owners.get(domain) == service:
            for peer, request, value in requests:
                self._effect(domain, service, lead, 'closure', peer, request,
                    [(S.rest('relay-bootstrap-closed', peer), self._auth(value), 0)])
        if not self._closed_everywhere(requests):
            return
        if key == ('services', 'quorum'):
            out = r.quorum.init_membership(lead.guard)
            require(out.ok, out.detail or out.status.name, out.status)
        if key == ('relays', 'registry'):
            self._sources(requests, lead)
            # Later local registry/policy elections consume the same complete
            # projected relay closure as every other partition. Original
            # source rows alone omit its copy/cursor conjunction.
            self._project('relays','registry',lead,requests)
        if domain in P.AUTHORIZING and service == 'source-proj':
            self._project(domain, service, lead, requests)
        if key == ('members','members'):
            # R1 performs real relay-lease effects in members/0 as well. Its
            # original E(members) must receive the same original authenticated
            # relay copies before the first head, under the same CAS protocol.
            self._project(domain,service,lead,requests)
        if key == ('services', 'heads'):
            for d in ('members',*P.AUTHORIZING):
                p = S.Partition(self.p.run_id, d)
                rows = T.read(r.store, p, [f'source/relay-eligibility/{peer.hex()}' for peer, _, _ in requests])
                if any(row is None for row in rows.rows.values()):
                    return
            for peer, request, value in requests:
                self._dependencies(peer, request, value)
            # This is the existing elected publisher and original pending
            # publication operation. Its normal source/receipt/closure validators
            # authenticate this cut; no alternate head writer is introduced.
            r._publish(lead)
