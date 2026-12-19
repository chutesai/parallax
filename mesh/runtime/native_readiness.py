"""Authenticate the native genesis release against the relay's accepted head."""
import os
import time
from types import SimpleNamespace

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import Cmp, prefix_end
from mesh.control.services.genesis_producers import GenesisProducers
from mesh.runtime.committed_reads import CommittedReads, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_ready_publication import keys as owner_keys
from mesh.runtime.native_training_reads import pin_local_versions, read_rows
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _allow_hb_advance(run_object: dict | None) -> bool:
    """Return True only when the sealed RunObject explicitly enables monotonic hb advance."""
    if not isinstance(run_object, dict):
        return False
    groups = run_object.get("native_ready_groups")
    return isinstance(groups, dict) and groups.get("allow_hb_advance") is True


def _session_matches_projection(
    *,
    raw_sess: bytes,
    session: dict,
    projection: dict,
    pid: str,
    inc: int,
    member_term: int,
    now_ms: int,
    run_object: dict | None = None,
) -> None:
    """Verify ownership/0 src/member projection matches live members/0 session.

    Strict by default (matching 589306942): requires exact session_digest,
    heartbeat_seq, and fresh_until equality. Relaxation for monotonic heartbeat
    advance is permitted ONLY when explicitly sealed into ``run_object`` via
    ``native_ready_groups.allow_hb_advance = True`` (never via environment).
    """
    require(
        (
            projection["participant_id"],
            projection["incarnation"],
            projection["participant_term"],
            projection["status"],
            projection["role"],
            projection["effect_scope"],
        )
        == (pid, inc, member_term, "live", "trainer", "participant"),
        D.REFUSED_AUTH,
    )
    if not _allow_hb_advance(run_object) or projection["heartbeat_seq"] == session["heartbeat_seq"]:
        require(
            projection["session_digest"] == ids.sha256(raw_sess)
            and (projection["heartbeat_seq"], projection["fresh_until"])
            == (session["heartbeat_seq"], session["fresh_until"]),
            D.REFUSED_AUTH,
        )
        return
    require(
        session["heartbeat_seq"] > projection["heartbeat_seq"]
        and session["fresh_until"] >= projection["fresh_until"] > now_ms,
        D.REFUSED_AUTH,
    )


def _compact_holder_guards(own_part, members_part, *, revision: int, holder_leases: list) -> tuple:
    """Collapse per-holder GENESIS->TRAINING compares for N > 2 to stay under Txn.max_ops (100)."""
    guards = []
    for suffix in (
        "own/", "head/", "xfer/", "ready/", "receipt/ready/", "assignment/",
        "pterm/", "owner-eligibility/",
    ):
        own_prefix = own_part.key(suffix)
        guards.append(
            Cmp(
                own_prefix, "MOD", "LESS", revision + 1,
                range_end=prefix_end(own_prefix.encode()).decode(),
            )
        )
    for part in (own_part, members_part):
        f_prefix = part.key("fence/")
        guards.append(
            Cmp(
                f_prefix, "CREATE", "LESS", revision + 1,
                range_end=prefix_end(f_prefix.encode()).decode(),
            )
        )
    for suffix in ("part/", "pterm/"):
        m_prefix = members_part.key(suffix)
        guards.append(
            Cmp(
                m_prefix, "MOD", "LESS", revision + 1,
                range_end=prefix_end(m_prefix.encode()).decode(),
            )
        )
    guards.extend(holder_leases)
    return tuple(dict.fromkeys(guards))


class NativeReadinessSources:
    def __init__(self, opening):
        self.opening = opening
        self.runtime = opening.r

    def __call__(self, signed, body):
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.native_trunk_retention import snapshots
        run, r = self.runtime.ro, self.runtime
        require(S.READINESS_PROOF.decode(envelope.verify('readiness-proof', signed,
                r.plan.control_service_pubkey).body_bytes) == body and
                S.binding_of(body) == S.binding_of(run), D.REFUSED_RECEIPT)
        end = time.monotonic() + run['limits']['rpc_query_deadline_ms'] / 1000
        with r.store.request_deadline(end):
            budget = ReadBudget(*r.store.request_context)
            with budget.locked(r._head_lock), cbor.decoding_scope():
                keeper = RelayReadKeeper(r)
                # The read subject selects the existing cut API. Every actual
                # holder is independently checked below against its own identity.
                subject = self.opening.initial.owners[0]
                reads = SimpleNamespace(keeper=keeper, binding=r.binding,
                    participant_id=subject['participant_id'], incarnation=subject['incarnation'])
                cut = CommittedReads(keeper, fetch=r._publication_blob)._cut(binding=r.binding,
                    participant_id=reads.participant_id, incarnation=reads.incarnation,
                    deadline=budget.deadline, cancel=budget.cancel)
                require(cut._run == run and cut._head['run_object_cid'] == self.opening.initial.run_cid
                        and cut.policy().value['run_status'] == 'GENESIS'
                        and ids.sha256(cut.blob(cut._bundle['source_vector_cid'])) == body['source_vector_digest'],
                        D.REFUSED_PREDECESSOR, 'readiness requires the original accepted GENESIS source vector')
                trunk_cb = None if run.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME else snapshots
                sources = GenesisProducers(reads, trunk_readiness=trunk_cb, native_faa_read=self._faa_state)
                sources.opening_inputs(cut)
                sources.validate_readiness(cut, signed)
                guards = self._live_sources(cut, body)
                cut._check_current()
                return guards

    def _faa_state(self, cut, row):
        from mesh.runtime.fleet_native_faa import accepted_version
        from mesh.runtime.native_faa_pages import assemble
        from mesh.runtime.native_faa_reader import CommittedNativeMetadata
        reader = CommittedNativeMetadata(self.runtime, self.opening.initial.policy)
        name = row.value['name']
        record, metadata, current, _ = reader.original(name, cut.budget)
        require(record == row.value and record['version'] == 0, D.REFUSED_PREDECESSOR)
        self.runtime.trust.verify_native_faa_metadata(metadata,
            elected_signer_kid=ids.kid(self.runtime.plan.control_service_pubkey),
            expected={f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields},
            run_object_env=self.opening.initial.policy.signed, run_object_cid=self.runtime.plan.run_object_cid)
        accepted_version(cut, row, name, metadata=metadata)
        raw = assemble(record, cut._run, self.runtime._publication_blob, boundary=cut._check_current)
        current()
        return raw

    def _live_sources(self, cut, body):
        """Keep every live authority and positive receipt that can disappear before the decision."""
        r, opening = self.runtime, self.opening
        service = opening.publication_service()
        members = S.Partition(cut.binding['run_id'], 'members')
        pointer, revision = r.store.get(opening.p.key('heads/current'))
        require(pointer is not None, D.HEAD_BELOW_FLOOR)
        current = S.HEADS_CURRENT.decode(pointer.value)
        head = S.CONTROL_HEAD.encode(cut._head)
        require((current['seq'], current['lineage_id'], current['body_cid'], current['body_digest']) ==
                (cut._head['seq'], cut.binding['lineage_id'], ids.cid(head), ids.sha256(head)), D.HEAD_BELOW_FLOOR)
        guards = T.Txn(opening.p).mod('heads/current', pointer.mod_revision)
        policy = self._checked(cut, opening.own, ['policy'], revision)
        require(policy.get('policy') is not None and
                policy.decoded('policy', S.POLICY_COPIES)['run_status'] == 'GENESIS', D.REFUSED_POLICY)
        opening.initial.policy.check(cut._run, policy.get('policy'), r._publication_blob)
        policy_guard = T.Txn(opening.own).mod('policy', policy.get('policy').mod_revision)
        guards.compares.extend(policy_guard.compares)
        entries = body['entries']
        compact = len(entries) > 2
        holder_leases = []
        for entry in entries:
            compares, leases = self._holder_pins(cut, entry, revision, service, members, return_leases=True)
            if not compact:
                guards.compares.extend(compares)
            else:
                holder_leases.extend(leases)
        if compact:
            guards.compares.extend(
                _compact_holder_guards(opening.own, members, revision=revision, holder_leases=holder_leases)
            )
        cut.budget.check()
        return tuple(dict.fromkeys(guards.compares))

    def _checked(self, cut, part, keys, revision, *, liveness_keys=()):
        rows = read_rows(self.runtime.store, [part.key(k) for k in keys], revision=revision, budget=cut.budget)
        liveness_set = set(liveness_keys)
        for key in keys:
            row = rows[part.key(key)]
            raw = cut._rows.get((part.domain, part.partition, key))
            if (row is None and raw is None) or (
                row is not None and raw == row.value
                and row.mod_revision <= cut._source(part.domain, part.partition)['revision']
            ):
                continue
            if key in liveness_set and row is not None and raw is not None:
                # Routine heartbeats and liveness projections monotonically advance
                # freshness/revisions on the same live participant identity between
                # head publications. Require unchanged identity/status/source_digest
                # and non-decreasing liveness; caller still re-verifies live auth & pins.
                if part.domain == 'members' and key.startswith('sess/'):
                    old = M.SESSION_RECORD.decode(raw)
                    cur = M.SESSION_RECORD.decode(row.value)
                    require(
                        (cur['participant_id'], cur['incarnation']) == (old['participant_id'], old['incarnation'])
                        and cur['heartbeat_seq'] >= old['heartbeat_seq']
                        and cur['fresh_until'] >= old['fresh_until'],
                        D.REFUSED_PREDECESSOR, 'native opening session regressed from accepted cut',
                    )
                    continue
                if part.domain == 'ownership' and key.startswith('src/member/'):
                    old = M.SOURCE_MEMBER.decode(raw)
                    cur = M.SOURCE_MEMBER.decode(row.value)
                    require(
                        (cur['participant_id'], cur['incarnation'], cur['participant_term'],
                         cur['status'], cur['role'], cur['effect_scope'], cur['source_digest'])
                        == (old['participant_id'], old['incarnation'], old['participant_term'],
                            old['status'], old['role'], old['effect_scope'], old['source_digest'])
                        and cur['heartbeat_seq'] >= old['heartbeat_seq']
                        and cur['fresh_until'] >= old['fresh_until'],
                        D.REFUSED_PREDECESSOR, 'native opening member projection changed identity',
                    )
                    continue
                if part.domain == 'ownership' and key.startswith('source/member/'):
                    old = M.PROJECTION_CURSOR.decode(raw)
                    cur = M.PROJECTION_CURSOR.decode(row.value)
                    require(
                        (cur['source_lineage'], cur['source_partition'], cur['source_digest'])
                        == (old['source_lineage'], old['source_partition'], old['source_digest'])
                        and cur['fresh_until'] >= old['fresh_until'],
                        D.REFUSED_PREDECESSOR, 'native opening cursor changed source digest',
                    )
                    continue
                if part.domain == 'ownership' and key.startswith('pterm/'):
                    old = M.PARTICIPANT_TERM.decode(raw)
                    cur = M.PARTICIPANT_TERM.decode(row.value)
                    require(
                        (cur['participant_id'], cur['incarnation'], cur['participant_term'],
                         cur['status'], cur['role'], cur['effect_scope'], cur['source_digest'])
                        == (old['participant_id'], old['incarnation'], old['participant_term'],
                            old['status'], old['role'], old['effect_scope'], old['source_digest']),
                        D.REFUSED_PREDECESSOR, 'native opening participant term changed identity',
                    )
                    continue
            raise DynError(D.REFUSED_PREDECESSOR, f'native opening source differs from accepted cut ({part.domain}/{key})')
        return T.Reads(part, revision, rows)

    def _holder_pins(self, cut, entry, revision, service, members, *, return_leases: bool = False):
        opening = self.opening
        ownership = T.Txn(opening.own)
        member_guard = T.Txn(members)
        b, pid, inc = entry['block'], entry['holder_pid'], entry['holder_inc']
        holder = opening.initial.owners[b]
        require((pid, inc) == (holder['participant_id'], holder['incarnation']), D.REFUSED_TERM)
        ready = S.ownership_schema('ready', cut._run).decode(envelope.open_envelope(
            cut.blob(entry['ready_cid']))['body'])
        attempt = ready['attempt_id']
        decision = T.q_key('opening-ready', b, attempt)
        originals = [f'own/{b}', f'head/{b}', f'xfer/{b}', S.rest('ready', b, attempt),
                     S.rest('receipt', 'ready', b, attempt), 'op/'+decision,
                     S.rest('assignment', b, 1), 'op/'+T.q_key('genesis-assignment', b, 1)]
        own_keys = ['policy', *service.auth_keys(pid, inc), *owner_keys(pid), *originals]
        auth = self._checked(
            cut, opening.own, own_keys, revision,
            liveness_keys=('src/member/' + pid, 'source/member/' + pid, 'pterm/' + pid),
        )
        now_ms = self.runtime.clock()
        member = opening.initial.authorize(service, ownership, auth, b, checked_ms=now_ms)
        require(member['status'] == 'live' and not member.get('pending_revoke_id'), D.REVOKED)
        for key in originals:
            require((auth.get(key) is None) == (key == f'xfer/{b}'), D.REFUSED_PREDECESSOR)
            ownership.row(key, auth.get(key))
        keys = [S.rest('part', pid), S.rest('sess', pid), S.rest('pterm', pid)]
        live = self._checked(cut, members, keys, revision, liveness_keys=(keys[1],))
        require(all(live.get(k) is not None for k in keys) and live.get(keys[0]).value ==
                M.PARTICIPANT_RECORD.encode(member), D.REFUSED_AUTH)
        session = live.decoded(keys[1], M.SESSION_RECORD)
        term = live.decoded(keys[2], M.PARTICIPANT_TERM)
        projection = auth.decoded('src/member/'+pid, M.SOURCE_MEMBER)
        _session_matches_projection(
            raw_sess=live.get(keys[1]).value,
            session=session,
            projection=projection,
            pid=pid,
            inc=inc,
            member_term=member['term'],
            now_ms=now_ms,
            run_object=cut._run,
        )
        require((session['participant_id'], session['incarnation']) == (pid, inc)
                and 0 < live.get(keys[1]).lease == int(session['lease_id'])
                and session['fresh_until'] > now_ms
                and (term['participant_id'], term['incarnation'], term['participant_term'], term['status'],
                     term['role'], term['effect_scope']) == (pid, inc, member['term'], 'live', 'trainer', 'participant'), D.REFUSED_AUTH)
        for key in keys:
            member_guard.row(key, live.get(key))
        member_guard.lease(keys[1], live.get(keys[1]).lease)
        # A positive physical MOD binds the checked value as well as its
        # version. Preserve lease and absence checks across the final decision.
        pin_local_versions(ownership, auth)
        pin_local_versions(member_guard, live)
        compares = (*ownership.compares, *member_guard.compares)
        if not return_leases:
            return compares
        leases = [Cmp(members.key(keys[1]), 'LEASE', 'EQUAL', live.get(keys[1]).lease)]
        auth_row = auth.get(S.rest('auth', pid, inc))
        if auth_row is not None and auth_row.lease > 0:
            leases.append(Cmp(opening.own.key(S.rest('auth', pid, inc)), 'LEASE', 'EQUAL', auth_row.lease))
        return compares, leases
