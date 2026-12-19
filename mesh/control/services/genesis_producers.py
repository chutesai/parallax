"""C12 read-only producers over one authenticated planner/owner source cut.

No ownership/head/receipt is installed here. T-57.1 belongs to the planner and
publication actors, and release belongs to OpeningService's T-46.G. The missing
schema-owned origin records refuse explicitly; observing an assignment never
starts or restarts its clock. See tests/dyn/fin_opening/REQUESTS.md.
"""
from __future__ import annotations

from dataclasses import dataclass

from mesh.control import schema as S, txn as T
from mesh.control.controls import RUN_STATE
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='opening source differs'):
    if not ok:
        raise DynError(status, detail)


def contract(name):
    """Consume only schema's allocated record; never install a local schema."""
    value = getattr(S, name, None)
    require(isinstance(value, S.Schema), D.RETRY_UNAVAILABLE,
            f'{name}: schema/owner opening source mount unavailable')
    return value


def compare_frame_state_objects(state, committed, head_bytes, *, binding, run):
    """Compare all received components against an already-verified committed BlockInstallState."""
    from mesh.runtime.dyn_ownership.handoff import validate_exact_state
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
    validate_exact_state(state, head_bytes=head_bytes, binding=binding, run_object=run)
    for name in BLOCK_COMPONENTS:
        received, expected = state.component(name), committed.component(name)
        if name == 'publication_lineage':
            received = [(l, e, data) for l, e, data in state._rows(received) if l is not None]
            expected = [(l, e, data) for l, e, data in committed._rows(expected) if l is not None]
        require(received == expected, D.REFUSED_DIGEST, 'installed bytes differ from committed ' + name)


def compare_frame_state(state, raw, head_bytes, *, binding, run, expected_digest=None):
    """Compare all received components with a previously authenticated full frame.

    This is only a byte comparison. Its caller owns frame authentication,
    the accepted cut, current holder, geometry, and the final live-cut check.
    """
    from mesh.runtime.fleet_formats.adapters import load_block
    from mesh.runtime.promotion_adoption import BlockInstallState
    committed = load_block(raw, geometry=state.geometry, block=state.block,
        expected_digest=ids.sha256(raw) if expected_digest is None else expected_digest, state_type=BlockInstallState)
    compare_frame_state_objects(state, committed, head_bytes, binding=binding, run=run)


@dataclass(frozen=True)
class AssignmentReceipt:
    """Local projection, not a new signed or quorum record."""
    own_bytes: bytes
    head_bytes: bytes
    receipt_bytes: bytes
    assigned_unix_ms: int
    head_cid: bytes


class GenesisProducers:
    """Shared read adapter for servicefinish and supervisor opening consumers.

    ``reads`` is the authenticated source's existing CommittedReadCut factory.
    ``replacement_for`` is the planner's existing qualified selection source;
    absence stays None, never means exhaustion. This object elects nothing.
    All multi-row methods take ONE cut and recheck its live floor at exit.
    """
    def __init__(self, reads, *, replacement_for=None, trunk_readiness=None, native_faa_read=None):
        require(replacement_for is None or callable(replacement_for))
        self.reads, self.replacement_for = reads, replacement_for
        self.trunk_readiness = trunk_readiness
        self.native_faa_read = native_faa_read

    def cut(self, *, deadline=None, cancel=None):
        cut = self.reads.cut(deadline=deadline, cancel=cancel)
        self.check(cut)
        return cut

    def check(self, cut):
        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH, 'accepted opening cut required')
        require(cut.keeper is self.reads.keeper, D.REFUSED_AUTH, 'opening source keeper differs')
        require(cut.binding == S.binding_of(self.reads.binding), D.WRONG_RUN)
        require((cut.participant_id, cut.incarnation) ==
                (self.reads.participant_id, self.reads.incarnation), D.WRONG_INCARNATION)
        cut._check_current()

    def own(self, cut, block):
        self.check(cut)
        return self._own_at(cut, block, cut._home(block))

    def _own_at(self, cut, block, home):
        row = cut._ownership_at(block, home)
        own = row.value
        require(own['state'] == 'ACTIVE' and own['term'] > 0 and own['holder_inc'] > 0,
                D.REFUSED_STATE, 'opening holder is not ACTIVE')
        self.check(cut)
        return row

    def head(self, cut, block):
        self.check(cut)
        home = cut._home(block)
        return self._head_at(cut, block, home, self._own_at(cut, block, home).value)

    def _head_at(self, cut, block, home, own):
        row = cut._head_at(block, home)
        if row.value['term'] != own['term']:
            # T-12.R reassigns the same installed genesis head without
            # re-signing its predecessor frames under the replacement key.
            xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', cut._run), partition=home).value
            self._replacement(own, xfer)
            require(row.value['term'] < own['term'] and xfer.get('head_digest') == ids.sha256(row.raw)
                    and xfer['cut_fold_seq'] == row.value['fold_seq'],
                    D.REFUSED_TERM, 'replacement does not pin exact predecessor head')
        self.check(cut)
        return row

    def validate_installed_state(self, cut, state):
        """Return the physical state after verifying it against the accepted E frame."""
        self.validated_install_page_source(cut, state)
        return state

    def validated_install_page_source(self, cut, state):
        """Verify the installed state and return the paged frame's original descriptor, if any.

        The block-wide lineage pin advances to the accepted head after publication.
        Every numerical, optimizer, intake and slot-lineage byte must equal the
        authenticated full-state payload.
        """
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.fleet_handoff import validate_geometry
        from mesh.runtime.promotion_adoption import BlockInstallState, verify_committed_frames
        from mesh.wire.status import DynError
        self.check(cut)
        require(type(state) is BlockInstallState, D.REFUSED_BINDING)
        validate_geometry(state.geometry, cut._run)
        own, head = self.own(cut, state.block).value, self.head(cut, state.block)
        require(head.value['term'] == own['term'], D.RETRY_UNAVAILABLE,
                'replacement READY requires its authenticated original publisher source')
        member = cut.current_participant(own['holder_pid']).value
        require((member['incarnation'], member['status']) == (own['holder_inc'], 'live')
                and ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
        for _attempt in range(4):
            try:
                payloads = verify_committed_frames(head.raw, binding=cut.binding, pubkey=member['node_pubkey'],
                    block=state.block, fetch_blob=cut.blob)
                break
            except DynError as exc:
                if (exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3
                        or not callable(getattr(self.reads, 'cut', None))):
                    raise
                fresh = self.reads.cut(deadline=cut.budget.deadline, cancel=cut.budget.cancel)
                require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
                require(self.own(fresh, state.block).value == own
                        and self.head(fresh, state.block).raw == head.raw
                        and fresh.current_participant(own['holder_pid']).value == member,
                        D.REFUSED_PREDECESSOR)
                cut = fresh
        require(len(payloads) == 1, D.REFUSED_BINDING, 'one full committed frame required')
        model = E._payload(payloads[0])['model']
        from mesh.runtime import fleet_state_pages as pages
        descriptor = pages.describe(model, run_object=cut._run,
            block=state.block, term=head.value['term'], fold_seq=head.value['fold_seq'])
        if descriptor is not None:
            cached = getattr(self.reads, '_verified_state_pages', None)
            mem_pages = (
                cached[1]
                if (isinstance(cached, tuple) and len(cached) == 2 and cached[0] == head.raw and isinstance(cached[1], dict))
                else None
            )
            local_pages = getattr(self.reads, '_local_state_pages', None)
            def _fetch_page(cid):
                if mem_pages is not None:
                    hit = mem_pages.get(cid)
                    if hit is not None and ids.cid(hit) == cid:
                        return hit
                if local_pages is not None and hasattr(local_pages, 'try_read'):
                    hit = local_pages.try_read(cid, deadline=cut.budget.deadline, cancel=cut.budget.cancel)
                    if hit is not None:
                        return hit
                return cut.blob(cid)
            if descriptor.get('v') == 5:
                from mesh.runtime.fleet_native_pages import read_verified_state
                committed = read_verified_state(
                    descriptor, _fetch_page, run_object=cut._run,
                    deadline=cut.budget.deadline, cancel=cut.budget.cancel,
                )
                require(committed.geometry == state.geometry and committed.block == state.block
                        and committed.state_digest == descriptor['state_digest'], D.REFUSED_DIGEST)
                compare_frame_state_objects(state, committed, head.raw, binding=cut.binding, run=cut._run)
                del committed
            else:
                raw, _ = pages.read(descriptor, _fetch_page, run_object=cut._run,
                    deadline=cut.budget.deadline, cancel=cut.budget.cancel, collect=True, retain_pages=False)
                compare_frame_state(state, raw, head.raw, binding=cut.binding, run=cut._run,
                    expected_digest=descriptor['state_digest'])
                del raw
        else:
            compare_frame_state(state, model, head.raw, binding=cut.binding, run=cut._run, expected_digest=None)
        try:
            self.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR or not callable(getattr(self.reads, 'cut', None)):
                raise
            # A routine heartbeat may advance head_cid during multi-hundred-MiB
            # page verification. Re-verify the exact own/head/member/fences on
            # the current head instead of livelocking.
            fresh = self.reads.cut(deadline=cut.budget.deadline, cancel=cut.budget.cancel)
            require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
            require(self.own(fresh, state.block).value == own
                    and self.head(fresh, state.block).raw == head.raw
                    and fresh.current_participant(own['holder_pid']).value == member,
                    D.REFUSED_PREDECESSOR)
            fresh._participant_fences()
            self.check(fresh)
        return model if descriptor is not None else None

    def _receipt(self, cut, domain, key, body, *, partition='0', affected=()):
        q = body['q']
        semantic = {k: v for k, v in body.items() if k not in ('v', 'q')}
        row = cut.record(domain, S.rest('op', q), S.OPERATION_RECEIPT, partition=partition)
        receipt = row.value
        require(S.binding_of(receipt) == cut.binding and receipt['q'] == q
                and receipt['result'] == 'OK'
                and receipt['payload_hash'] == T.payload_hash(semantic)
                and {key, *affected} <= set(receipt['affected_keys']),
                D.REFUSED_RECEIPT, 'opening source lacks its exact committed operation receipt')
        decision = {k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}
        require(receipt['decision_digest'] == ids.sha256(cbor.encode(decision)), D.REFUSED_RECEIPT)
        self.check(cut)
        return row

    def _opening_head(self, cut, block, home, own, *, released):
        head = self._head_at(cut, block, home, own)
        return self._initial_head(cut, block, home, own['term'], head, released=released)

    def _initial_head(self, cut, block, home, term, head, *, released):
        if (released and cut._run.get('native_initialization', {}).get('v') == 3 and
                'verification_policy' in cut._run and 'native_fold_round' in cut._run and
                (term, head.value['term'], head.value['fold_seq']) == (1, 1, 2)):
            from mesh.runtime.backbone.dyn_handlers.publication import HEAD
            from mesh.runtime.native_fold_observation_store import keys
            # _head_at has checked both signed E frames and their W6 and
            # replica receipts. READY named the retained first frame.
            require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
            parent_key = keys(cut._head['run_object_cid'], block)[2]
            parent = cut.record('ownership', parent_key, HEAD, partition=home)
            require((parent.value['block'], parent.value['term'], parent.value['fold_seq']) == (block, 1, 1)
                    and ids.sha256(parent.raw) == head.value['previous_head_digest'], D.REFUSED_PREDECESSOR)
            return parent
        return head

    def _released_handoff(self, cut, block, home, own, *, released):
        if not (released and cut._run.get('native_initialization', {}).get('v') == 3
                and 'verification_policy' in cut._run and ('ownership', home, f'xfer/{block}') in cut._rows):
            return None
        xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', cut._run), partition=home).value
        if xfer['kind'] != 'handoff':
            return None
        from mesh.runtime.fleet_native_target_state import observe
        head, verified = observe(cut, block)
        require(verified == xfer and head.value['term'] == 1 and
                (own['holder_pid'], own['holder_inc'], own['term']) ==
                (xfer['to_pid'], xfer['to_inc'], xfer['expected_own_term']+1), D.REFUSED_TERM)
        origin = (xfer['from_pid'], xfer['from_inc'], 1)
        initial = self._initial_head(cut, block, home, 1, head, released=True)
        _, assigned = self._assignment(cut, block, home, origin, initial)
        return origin, initial, assigned

    def assignment_receipt(self, cut, block, *, released=False):
        self.check(cut)
        home = cut._home(block)
        own = self._own_at(cut, block, home)
        head = self._opening_head(cut, block, home, own.value, released=released)
        holder = (own.value['holder_pid'], own.value['holder_inc'], own.value['term'])
        receipt, assigned = self._assignment(cut, block, home, holder, head)
        return AssignmentReceipt(own.raw, head.raw, receipt.raw, assigned, cut.head_cid)

    def _assignment(self, cut, block, home, holder, head):
        key = S.rest('assignment', block, holder[2])
        source = cut.record('ownership', key, contract('OPENING_ASSIGNMENT'), partition=home).value
        require(S.binding_of(source) == cut.binding
                and source['run_object_cid'] == cut._head['run_object_cid']
                and (source['block'], source['holder_pid'], source['holder_inc'], source['own_term']) ==
                    (block, *holder)
                and source['head_digest'] == ids.sha256(head.raw)
                and source['q'] == T.q_key('genesis-assignment', block, holder[2]),
                D.REFUSED_RECEIPT, 'assignment receipt does not name current owner/head')
        receipt = self._receipt(cut, 'ownership', key, source, partition=home,
                                affected=(f'own/{block}', f'head/{block}'))
        self.check(cut)
        return receipt, source['assigned_unix_ms']

    def ready_origin(self, cut, block, *, released=False):
        """Original assignment receipt, or the exact DONE T-12.R start."""
        own = self.own(cut, block).value
        # Only authenticated absence takes the epoch-1 path. Corruption and
        # unavailable source proofs must propagate rather than reset a clock.
        try:
            xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', cut._run), partition=cut._home(block)).value
        except DynError as exc:
            if exc.status != D.REFUSED_STATE:
                raise
            require('xfer_attempt' not in own, D.REFUSED_RECEIPT, 'replacement origin absent')
            return self.assignment_receipt(cut, block, released=released).assigned_unix_ms
        if released and xfer['kind'] == 'handoff':
            home = cut._home(block)
            original = self._released_handoff(cut, block, home, own, released=True)
            require(original is not None, D.REFUSED_RECEIPT)
            return original[2]
        self._replacement(own, xfer)
        self.check(cut)
        return xfer['started_at_unix_ms']

    @staticmethod
    def _replacement(own, xfer):
        require(xfer['status'] == 'DONE' and xfer['kind'] == 'failover'
                and xfer['attempt_id'] == own.get('xfer_attempt')
                and (xfer['to_pid'], xfer['to_inc'], xfer['expected_own_term']) ==
                    (own['holder_pid'], own['holder_inc'], own['term']),
                D.REFUSED_RECEIPT, 'replacement origin does not name current assignment')

    def opening_inputs(self, cut):
        """SVC-07: construct the existing ServiceInputs opening slot.

        OPENING_SOURCE / OPENING_ASSIGNMENT are receiving-schema requests,
        intentionally unavailable on this base. No untyped callback, local
        timestamp, or operation-revision-to-time conversion can supply them.
        """
        from mesh.runtime.backbone.dyn_relay.composition import OpeningInputs
        self.check(cut)
        source = cut.record('services', 'opening-source', contract('OPENING_SOURCE')).value
        blocks = tuple(source['sealed_blocks'])
        require(S.binding_of(source) == cut.binding
                and source['run_object_cid'] == cut._head['run_object_cid']
                and blocks == S.active_owner_blocks(cut._run)
                and source['q'] == T.q_key('opening-source', cut._head['run_object_cid'].hex()))
        self._receipt(cut, 'services', 'opening-source', source)
        origin = None
        if cut.policy().value['run_status'] != 'OPENING':
            origins = []
            for block, home in cut.ownership_homes(blocks):
                # Read the immutable ORIGINAL receipt even if all holders have
                # since been replaced. A current T-12.R start is not that clock.
                key = S.rest('assignment', block, 1)
                initial = cut.record('ownership', key, contract('OPENING_ASSIGNMENT'),
                                     partition=home).value
                require(S.binding_of(initial) == cut.binding
                        and initial['run_object_cid'] == cut._head['run_object_cid']
                        and (initial['block'], initial['own_term']) == (block, 1)
                        and initial['q'] == T.q_key('genesis-assignment', block, 1),
                        D.REFUSED_RECEIPT, 'original assignment origin differs')
                self._receipt(cut, 'ownership', key, initial, partition=home,
                              affected=(f'own/{block}', f'head/{block}'))
                origins.append(initial['assigned_unix_ms'])
            require(bool(origins) and len(set(origins)) == 1
                    and origins[0] >= source['opened_unix_ms'], D.REFUSED_RECEIPT, 'ready-origin-unknown')
            origin = origins[0]
        self.check(cut)
        return OpeningInputs(source['opened_unix_ms'], blocks, origin, self.replacement_for)

    def readiness_proof(self, cut):
        """Export signed proof bytes from T-46.G; this alone never releases ranks.

        Schema must allocate the existing B3.10.1 proof validator and final
        transaction guards. Returning bytes is evidence, not an FAA/F predicate.
        """
        self.check(cut)
        schema = contract('READINESS_PROOF')
        state = cut.record('services', 'run-state', RUN_STATE).value
        require(state['barrier'] == 'open', D.REFUSED_STATE, 'T-46.G barrier is closed')
        cid = state['ready_proof_cid']

        class SignedProof:
            @staticmethod
            def decode(raw):
                verified = envelope.verify('readiness-proof', raw,
                    lambda kid: cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid))
                return schema.decode(verified.body_bytes)

        proof = cut.record('services', S.rest('readiness', cid.hex()), SignedProof)
        body = SignedProof.decode(proof.raw)
        require(ids.cid(proof.raw) == cid and ids.sha256(proof.raw) == state['ready_proof_digest']
                and S.binding_of(body) == cut.binding, D.REFUSED_DIGEST)
        receipt = cut.record('services', S.rest('op', T.q_key('t46g', cid.hex())), S.OPERATION_RECEIPT).value
        require(S.binding_of(receipt) == cut.binding and receipt['q'] == T.q_key('t46g', cid.hex())
                and receipt['result'] == 'OK'
                and {'run-state', 'policy'} <= set(receipt['affected_keys']), D.REFUSED_RECEIPT)
        self.check(cut)
        return proof.raw


    def validate_readiness(self, cut, proof, *, released=False):
        """Re-read exact owner, head, READY, two-copy and both FAA state at this cut."""
        from types import SimpleNamespace
        from mesh.control import projection as P
        from mesh.runtime.dyn_ownership.receipts import validate_set
        from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
        from mesh.runtime.indexer_faa_authority import _verify_receipts
        from mesh.runtime.fleet_proofs import FaaSnapshot
        self.check(cut)
        body = S.READINESS_PROOF.decode(envelope.verify('readiness-proof', proof,
            lambda kid: cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid)).body_bytes)
        blocks = list(S.active_owner_blocks(cut._run))
        require(S.binding_of(body) == cut.binding, D.WRONG_RUN)
        require([r['block'] for r in body['entries']] == blocks and
                body['sealed_block_set_digest'] == ids.sha256(cbor.encode(blocks)), D.REFUSED_RECEIPT)
        for entry, (b, home) in zip(body['entries'], cut.ownership_homes(blocks), strict=True):
            own = self._own_at(cut, b, home).value
            original = self._released_handoff(cut, b, home, own, released=released)
            if original is None:
                holder = own['holder_pid'], own['holder_inc'], own['term']
                head = self._opening_head(cut, b, home, own, released=released)
            else:
                holder, head, _ = original
                require(self.readiness_proof(cut) == proof, D.REFUSED_RECEIPT)
            require((entry['holder_pid'], entry['holder_inc'], entry['own_term']) ==
                    holder, D.REFUSED_TERM)
            pid, inc, term = holder
            participant = cut.current_participant(pid).value
            legacy_released = (
                released
                and cut._run.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME
            )
            inc_ok = (
                participant['incarnation'] >= inc
                if legacy_released
                else participant['incarnation'] == inc
            )
            require(inc_ok and ids.participant_id(participant['node_pubkey']) == pid, D.REFUSED_AUTH)
            if original is None and participant['status'] != 'live':
                raise DynError(
                    D.RETRY_UNAVAILABLE if legacy_released else D.REFUSED_AUTH,
                    'opening holder temporarily not live during rejoin' if legacy_released else 'opening holder not live',
                )
            ready_raw = cut.blob(entry['ready_cid'])
            ready = S.ownership_schema('ready', cut._run).decode(envelope.verify(
                'ready', ready_raw, participant['node_pubkey']).body_bytes)
            require(S.binding_of(ready) == cut.binding and ready['participant_id'] == pid
                    and (ready['block'], ready['target_pid'], ready['target_inc'], ready['expected_own_term']) ==
                    (b, pid, inc, term)
                    and ready.get('head_digest') == ids.sha256(head.raw), D.REFUSED_RECEIPT)
            key = S.rest('ready', b, ready['attempt_id'])
            class Ready:
                @staticmethod
                def decode(raw):
                    return S.ownership_schema('ready', cut._run).decode(envelope.verify('ready', raw, participant['node_pubkey']).body_bytes)
            require(cut.record('ownership', key, Ready, partition=home).raw == ready_raw,
                    D.REFUSED_RECEIPT)
            # Published ready rows retain their original signed envelope; build only scratch compares.
            receipt_key = S.rest('receipt', 'ready', b, ready['attempt_id'])
            receipt = cut.record('ownership', receipt_key, RECEIPT_SET, partition=home).raw
            class Copies:
                def get(self, suffix):
                    row = cut.record('ownership', suffix, P.SOURCE_COPY, partition=home)
                    return SimpleNamespace(value=row.raw)
            validate_set(Copies(), receipt_set=receipt, binding=cut.binding, kind='ready', block=b,
                attempt_id=ready['attempt_id'], raw=ready_raw, body=ready, read_blob=cut.blob)
        for name in ('indexer', 'router'):
            row = cut.record('services', 'faa/' + name, S.FAA_RECORD_V2)
            record = row.value
            if S.is_native_owner_layout(cut._run):
                from mesh.runtime.fleet_native_faa import accepted_version
                accepted_version(cut, row, name)
            if 'native_faa_paging' in cut._run:
                require(callable(self.native_faa_read), D.RETRY_UNAVAILABLE, 'native exact FAA peer unavailable')
                raw = self.native_faa_read(cut, row)
            else:
                raw = cut.blob(record['state_cid'])
            snapshot = FaaSnapshot.from_record(name, raw, record, run=cut._run)
            class FaaRows:
                def get(self, suffix):
                    schema = RECEIPT_SET if suffix.startswith('receipt/') else P.SOURCE_COPY
                    row = cut.record('services', suffix, schema)
                    return SimpleNamespace(value=row.raw)
            _verify_receipts(FaaRows(), name=name, version=record['version'], record=record,
                binding=cut.binding, read_blob=cut.blob, raw=snapshot.raw)
        if cut._run.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME:
            from mesh.control.trunk_authority import validate as validate_trunk_authority
            validate_trunk_authority(cut._run)
            conflicting = [key for domain, _, key in cut._rows
                           if domain == 'placement' and key.startswith('home/') and key[5:].isdigit()]
            require(not conflicting, D.REFUSED_POLICY, 'legacy_home trunk authority forbids placement home rows')
            self.check(cut)
            return True
        require(callable(self.trunk_readiness), D.RETRY_UNAVAILABLE, 'authenticated full F readiness source unavailable')
        from mesh.runtime.backbone.dyn_handlers.trunk import HOME, HEAD
        from mesh.runtime.fleet_formats.consumer import PreparedInstall
        from mesh.runtime.fleet_formats.identity import complete_state_identity
        snapshots = self.trunk_readiness(cut)
        require(type(snapshots) is tuple and bool(snapshots), D.REFUSED_RECEIPT,
                'measured full F snapshots required; a cached boolean cannot establish readiness')
        homes = {(partition, int(key[5:])) for domain, partition, key in cut._rows
                 if domain == 'placement' and key.startswith('home/') and key[5:].isdigit()}
        require(homes and {(partition, frag) for frag, partition, _ in snapshots} == homes
                and len(snapshots) == len(homes), D.REFUSED_RECEIPT, 'full F home inventory differs')
        native_models = {}
        for frag, partition, prepared in snapshots:
            require(type(prepared) is PreparedInstall, D.REFUSED_RECEIPT, 'complete measured F state required')
            home = cut.record('placement', S.rest('home', frag), HOME, partition=partition).value
            head = cut.record('placement', S.rest('trunk-head', frag), HEAD, partition=partition).value
            parent = cut.record('placement', S.rest('trunk-parent', frag), S.TRUNK_PARENT_V2, partition=partition).value
            if 'native_trunk_model' in cut._run:
                require(frag not in native_models, D.REFUSED_RECEIPT)
                native_models[frag] = parent
            identity = complete_state_identity(prepared)
            require('open_round' not in home and S.binding_of(parent) == cut.binding
                    and (head['frag'], head['term'], head['version'], head['model_digest']) ==
                        (frag, parent['term'], parent['version'], parent['model_digest'])
                    and prepared.raw == self._trunk_state(cut, parent, prepared)
                    and identity.owner_state == parent['state_digest']
                    and list(identity.ranks) == parent['rank_digests'], D.REFUSED_DIGEST,
                    'current complete F state/parent differs')
            for kind in ('model', 'outcome'):
                require(ids.sha256(cut.blob(parent[kind + '_cid'])) == parent[kind + '_digest'], D.REFUSED_DIGEST)
        if 'native_trunk_model' in cut._run:
            from mesh.runtime.native_trunk_model import verify_opening
            verify_opening(cut, native_models, receivers={frag:state for frag,_,state in snapshots})
        self.check(cut)
        return True

    @staticmethod
    def _trunk_state(cut, parent, prepared):
        if cut._run.get('native_trunk_model', {}).get('v') in (2, 3, 4, 5):
            from mesh.runtime.native_trunk_receiver_pages import read_parent
            return read_parent(cut, parent, prepared)
        require('state_pages_cid' not in parent or 'cpu_lifecycle' in cut._run,
                D.REFUSED_POLICY, 'paged trunk state requires its signed receiver format')
        from mesh.runtime.cpu_trunk_seed import read_parent_state
        return read_parent_state(parent, run_object=cut._run, fetch=cut.blob, deadline=cut.budget.deadline, expected=prepared.raw)
