"""Authenticated drain planning and operator lifecycle, with no trainer etcd.

A drain request is not release authority. Only I's exact DONE/READY/two-copy
receipts authorize a completed block. Session shutdown additionally requires a
committed members departure, all-domain authorization loss and stopped ranks.
Physical owners supply the service/supervisor adapter; absent mounts refuse.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace

from mesh.control import members as M, projection as P, schema as S, txn as T
from mesh.control.controls import ORDER, PARTICIPANT_TERM, write_order, refresh_policy
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget, require
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.runtime.promotion_adoption import verify_block_manifest
from mesh.runtime.dyn_ownership.receipts import verify_set
from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class DrainObservation:
    binding_bytes: bytes
    participant_id: str
    incarnation: int
    order_bytes: bytes
    head_cid: bytes
    held_blocks: tuple[int, ...]
    states: tuple[tuple[int, str, int, str | None], ...]
    completed_blocks: tuple[int, ...]

    @property
    def complete(self):
        return not self.held_blocks and len(self.completed_blocks) == len(self.states)

    @property
    def identity(self):
        return ids.sha256(self.binding_bytes + self.order_bytes)


class FleetDrainProvider:
    """One live cut per observation, including transitional held blocks.

    controls supplies a pulled delivery hint; every order byte must also be in
    the accepted policy's orders_cid closure. An absent/stale source never means empty.
    The original order and every observed held block survive withdrawal in
    this instance. The owner must persist its existing handoff journal before
    any transition, retaining these original bytes through process restart.
    """
    def __init__(self, reads, controls, *, geometry, binding, run_object,
                 participant_id, incarnation, clock_ms, journal=None):
        self.reads, self.controls, self.geometry = reads, controls, geometry
        self.binding, self.run = S.binding_of(binding), S.RUN_OBJECTS.validate(run_object)
        self.pid, self.inc, self.clock_ms = participant_id, incarnation, clock_ms
        require(ids.is_hex64(self.pid) and type(self.inc) is int and self.inc > 0, D.WRONG_INCARNATION)
        require(S.binding_of(self.run) == self.binding and self.run['rank_count'] == geometry.rank_count,
                D.REFUSED_BINDING, 'drain geometry/run differs')
        require(tuple(geometry.blocks) == tuple(range(self.run['geometry']['B'])),
                D.REFUSED_BINDING, 'drain must cover every sealed block')
        require(callable(clock_ms), D.RETRY_UNAVAILABLE, 'authenticated unix clock required')
        from mesh.runtime.fleet_geometry import validate_geometry
        validate_geometry(geometry, self.run)
        require(journal is None or type(journal) is DrainReplayJournal, D.REFUSED_BINDING)
        self.journal = journal
        self._journal_key = ids.sha256(cbor.encode(dict(binding=self.binding, pid=self.pid, inc=self.inc,
            run=S.RUN_OBJECTS.encode(self.run), slots=[list(s) for s in geometry.slots])))
        saved = None if journal is None else journal.load(self._journal_key)
        self._order, self._seen, self._lock = (None if saved is None else saved['order']), (
            {} if saved is None else {r['block']: (r['term'], r.get('attempt')) for r in saved['seen']}), threading.RLock()

    def _cut(self, deadline=None, *, cancel=None):
        cut = self.reads.cut(deadline=deadline, **({} if cancel is None else dict(cancel=cancel)))
        require(type(cut) is CommittedReadCut and cut.binding == self.binding
                and (cut.participant_id, cut.incarnation) == (self.pid, self.inc)
                and S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run),
                D.REFUSED_AUTH, 'drain requires current accepted participant cut')
        cut._check_current()
        cut._participant_fences()
        return cut

    def _select(self, cut):
        # Budget-aware sources spend this SAME accepted read allocation;
        # existing static/no-argument control sources keep their interface.
        select = getattr(self.controls, 'pulled_order_with_budget', None)
        hint = self.controls.pulled_order() if select is None else select(cut.budget)
        if hint is None:
            require(self._order is None, D.HEAD_STALE, 'drain delivery withdrawn; retain state')
            return None
        run_id, raw = hint
        order = ORDER.decode(raw)
        require(run_id == self.binding['run_id'], D.WRONG_RUN)
        if order['action'] not in ('drain', 'stop'):
            require(self._order is None, D.REFUSED_STATE, 'drain cannot be cleared by rejoin')
            return None
        pt = cut.record('members', 'pterm/' + self.pid, PARTICIPANT_TERM).value
        require((pt['participant_id'], pt['incarnation'], pt['status']) == (self.pid, self.inc, 'live'),
                D.REFUSED_AUTH)
        require((order['participant_id'], order['incarnation'], order['participant_term']) ==
                (self.pid, self.inc, pt['participant_term']), D.REFUSED_TERM,
                'drain requires exact participant/incarnation/term; wildcard is not a departure')
        orders = cbor.decode(cut.blob(cut.policy().value['orders_cid']))
        cbor.check_iarray(orders, ('participant_id',))
        committed = [ORDER.encode(ORDER.validate(o)) for o in orders if o.get('participant_id') == self.pid]
        require(committed == [raw], D.REFUSED_BINDING, 'pulled order differs from committed policy order')
        now = self.clock_ms()
        require(type(now) is int and now < order['expiry_unix_ms'], D.REFUSED_DEADLINE)
        require(self._order is None or self._order == raw, D.PAYLOAD_FORK,
                'pending drain retains its original identity and deadline')
        return raw

    def observe(self, *, deadline=None, record=True, cancel=None):
        budget = ReadBudget(float('inf') if deadline is None else deadline, cancel)
        with self._lock if deadline is None and cancel is None else budget.locked(self._lock):
            require(not record or self.run['v'] == 1 or self.journal is not None, D.RETRY_UNAVAILABLE,
                    'rank-one drain requires its durable replay journal')
            cut = self._cut(deadline, cancel=cancel)
            raw = self._select(cut)
            if raw is None:
                cut._check_current()
                return None
            held, states, completed = [], [], []
            seen = dict(self._seen)
            for block in self.geometry.blocks:
                own = OWN_ROW.decode(cut.ownership(block).raw)
                mine = (own['holder_pid'], own['holder_inc']) == (self.pid, self.inc)
                home = cut._home(block)
                xraw = cut._rows.get(('ownership', home, f'xfer/{block}'))
                x = S.ownership_schema("xfer", self.run).decode(xraw) if xraw is not None else None
                if mine:
                    require(own['state'] in ('ACTIVE', 'HANDOFF', 'SEALED'), D.REFUSED_STATE,
                            'drain encountered unresolved ownership state')
                    held.append(block)
                    # ACTIVE can retain a prior terminal attempt. Only the current
                    # transitional attempt is relevant to this held term.
                    attempt = own.get('xfer_attempt') if own['state'] != 'ACTIVE' else None
                    if own['state'] != 'ACTIVE':
                        require(x is not None and x['block'] == block and x['attempt_id'] == attempt
                                and x['kind'] == 'handoff' and x['status'] == 'OPEN'
                                and (x['from_pid'], x['from_inc'], x['source_term']) ==
                                    (self.pid, self.inc, ORDER.decode(raw)['participant_term'])
                                and x['expected_own_term'] == own['term'], D.REFUSED_ATTEMPT)
                        require(x['started_at_unix_ms'] <= self.clock_ms() < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
                    seen[block] = (own['term'], attempt)
                    states.append((block, own['state'], own['term'], attempt))
                elif block in seen or (x is not None and x['kind'] == 'handoff'
                        and (x['from_pid'], x['from_inc'], x['source_term']) ==
                            (self.pid, self.inc, ORDER.decode(raw)['participant_term'])):
                    prior_term, attempt = seen[block] if block in seen else (x['expected_own_term'], x['attempt_id'])
                    require(x is not None and x['block'] == block and x['kind'] == 'handoff'
                            and x['status'] == 'DONE' and not x['attempt_active']
                            and (x['from_pid'], x['from_inc'], x['source_term']) ==
                                (self.pid, self.inc, ORDER.decode(raw)['participant_term'])
                            and (attempt is None or x['attempt_id'] == attempt)
                            and own['state'] == 'ACTIVE'
                            and (own['holder_pid'], own['holder_inc']) == (x['to_pid'], x['to_inc'])
                            and own['term'] == x['expected_own_term'] + 1
                            and x['expected_own_term'] >= prior_term, D.REFUSED_ATTEMPT,
                            'ownership movement alone is not exact handoff completion')
                    self._completion(cut, block, x, home)
                    seen[block] = (x['expected_own_term'], x['attempt_id'])
                    completed.append(block)
                    states.append((block, 'DONE', own['term'], x['attempt_id']))
            expiry = ORDER.decode(raw)['expiry_unix_ms']
            def check_source():
                cut._check_current()
                require(self.clock_ms() < expiry, D.REFUSED_DEADLINE)
            check_source()
            if record:
                with ExitStack() as stack:
                    if self.journal is not None:
                        from mesh.runtime.fleet_state_transfer import _bounded_statements
                        stack.enter_context(cut.budget.locked(self.journal.lock))
                        execute = stack.enter_context(_bounded_statements(self.journal.db,
                            cut.budget.deadline, cut.budget.cancel, check_source=check_source))
                        self.journal.save(self._journal_key, raw, seen, execute=execute)
                    # A commit remains durable if the closing source check refuses.
                    self._order, self._seen = raw, seen
            observation = DrainObservation(S.LINEAGE_BINDING.encode(dict(v=1, **self.binding)), self.pid, self.inc,
                raw, cut.head_cid, tuple(held), tuple(states), tuple(completed))
            # Retention can finish after this read's source or allocation has
            # changed. Keep committed history, but do not return it as current.
            check_source()
            return observation

    def _completion(self, cut, block, x, home):
        return verify_handoff_completion(cut,block,x,home,participant_id=self.pid,
            binding=self.binding,geometry=self.geometry,run=self.run)

    def drain_source(self):
        observation = self.observe()
        return () if observation is None else observation.held_blocks


def verify_handoff_completion(cut,block,x,home,*,participant_id,binding,geometry,run):
    """Reuse I/E verification; the scratch transaction is never executed."""
    require('manifest_cid' in x and 'head_digest' not in x, D.REFUSED_RECEIPT)
    donor = cut.current_participant(participant_id).value
    target = cut.current_participant(x['to_pid']).value
    require((target['incarnation'], target['status']) == (x['to_inc'], 'live'), D.REFUSED_AUTH)
    manifest_raw = cut.blob(x['manifest_cid'])
    manifest_body = envelope.verify('handoff-manifest', manifest_raw, donor['node_pubkey']).body
    manifest = verify_block_manifest(manifest_raw, donor['node_pubkey'], binding=binding,
        geometry=geometry, block=block, term=manifest_body['term'], cut_fold_seq=x['cut_fold_seq'],
        consumed_vector_cid=manifest_body['consumed_vector_cid'], run_object=run)
    if 'cpu_ownership' in run:
        from mesh.runtime.cpu_handoff import retained_state
        # The retained manifest can describe identical physical bytes in
        # several authentic donor points. Drain must use the point actually
        # imported by the original T58/T13 source, including when a later
        # target retry keeps that original manifest and preparation.
        source = cut.record('ownership', 'cpu-handoff-input/0', S.CPU_HANDOFF_INPUT, partition=home).value
        point = cut._rows.get(('ownership', home, 'safe-point/0'))
        require(type(point) is bytes and source['point'] == point
            and source['attempt_id'] == ids.sha256(point)[:16].hex(), D.REFUSED_ATTEMPT,
            'retained CPU point differs from original handoff source')
        state = retained_state(cut,manifest_cid=x['manifest_cid'])
    else:
        state = manifest.load(cut.blob)  # full original12-component and positional-rank checks
    ready_key = S.rest('ready', block, x['attempt_id'])
    cut._source('ownership', home)
    ready_raw = cut._rows.get(('ownership', home, ready_key))
    require(ready_raw is not None, D.REFUSED_RECEIPT, 'exact installed READY missing')
    ready = S.ownership_schema('ready', run).validate(envelope.verify('ready', ready_raw, target['node_pubkey']).body)
    expected = dict(binding, block=block, attempt_id=x['attempt_id'], target_pid=x['to_pid'],
        target_inc=x['to_inc'], expected_own_term=x['expected_own_term'], manifest_cid=x['manifest_cid'],
        cut_fold_seq=x['cut_fold_seq'], rank_count=x['rank_count'], state_digest=state.state_digest)
    require(all(ready.get(k) == v for k, v in expected.items())
            and ready['rank_digests'] == list(state.rank_digests())
            and x.get('state_digest') == state.state_digest
            and x.get('ready_digest') == ids.sha256(cbor.encode(ready['rank_digests'])),
            D.REFUSED_RECEIPT, 'READY differs from complete installed state')
    for kind, payload, body in (('manifest', manifest_raw, manifest_body), ('ready', ready_raw, ready)):
        key = S.rest('receipt', kind, block, x['attempt_id'])
        receipt = cut.record('ownership', key, RECEIPT_SET, partition=home).raw
        partition = S.Partition(binding['run_id'], 'ownership', home)
        class Copies:
            def get(self, suffix):
                if suffix == key:
                    return None
                row = cut.record('ownership', suffix, P.SOURCE_COPY, partition=home)
                # Only feed the verifier's scratch compare builder. A source
                # revision is not an etcd row MOD revision; this builder
                # must never be submitted to a store.
                return SimpleNamespace(value=row.raw, key=partition.key(suffix), mod_revision=row.proof.revision)
        proof = T.Txn(partition)
        verify_set(Copies(), proof, key=key, receipt_set=receipt, binding=binding, kind=kind,
            block=block, attempt_id=x['attempt_id'], raw=payload, body=body, read_blob=cut.blob)
    cut._check_current()



def drain_source(participant_id, incarnation, *, provider):
    """Explicit provider binding; no process-global holdings or environment authority."""
    require(type(provider) is FleetDrainProvider and (participant_id, incarnation) ==
            (provider.pid, provider.inc), D.WRONG_INCARNATION)
    return provider.drain_source()


def submit_order(store, binding, guard, order, *, effective_token, now_ms):
    """Operator/service authority adapter over existing T-45 and T-46.

    Callers persist the explicit sequence/ID/expiry before invoking this function.
    UNKNOWN_COMMIT is returned unchanged; retry the same order, never a successor.
    """
    row = ORDER.validate(order)
    require(row['action'] in ('drain', 'stop') and row['participant_id'] != '*', D.REFUSED_STATE)
    out = write_order(store, binding['run_id'], binding, guard, row['participant_id'], row['incarnation'],
        row['participant_term'], row['action'], row['reason'], row['expiry_unix_ms'], effective_token,
        order_seq=row['order_seq'], order_id=row['order_id'], now_ms=now_ms)
    if not out.ok:
        return out
    return refresh_policy(store, binding['run_id'], guard, binding)


def verify_retired_member(rows, order, fence, pt, part, *, participant_id, incarnation):
    """Check the signed members rows used by both live and retained departure evidence."""
    pid, inc = participant_id, incarnation
    require(('members', '0', 'sess/' + pid) not in rows
            and ('members', '0', S.rest('sess', pid, inc)) not in rows,
            D.REFUSED_AUTH, 'target session remains committed')
    require((fence['participant_id'], fence['incarnation']) == (pid, inc)
            and fence['participant_term'] > order['participant_term']
            and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'revoked')
            # T-06 advances the retired participant/pterm once beyond the fence.
            and pt['participant_term'] == fence['participant_term'] + 1
            and part['term'] == pt['participant_term']
            and pt['source_generation'] == part['term']
            and pt['source_digest'] == ids.sha256(M.PARTICIPANT_RECORD.encode(part))
            and (part['participant_id'], part['incarnation'], part['status']) == (pid, inc, 'retired')
            and part['owner_eligibility'] is False and 'pending_revoke_id' not in part,
            D.REFUSED_AUTH, 'retired participant or revoked term differs from the fence')


def verify_departure(cut, observation):
    """Read with a live observer identity after the target's own cut is revoked.

    No heartbeat absence or handoff event frees admission capacity. The caller
    must keep the session/ranks alive until committed authorization loss is
    proven; reaping and session shutdown follow this independent observation.
    """
    require(type(observation) is DrainObservation and observation.complete, D.REFUSED_STATE,
            'departure before exact handoff completion')
    require(type(cut) is CommittedReadCut and cut.binding == S.binding_of(cbor.decode(observation.binding_bytes)),
            D.REFUSED_AUTH, 'departure requires a current authenticated observer cut')
    pid, inc = observation.participant_id, observation.incarnation
    order = ORDER.decode(observation.order_bytes)
    fence_key = S.rest('fence', pid, inc)
    fence = cut.record('members', fence_key, M.FENCE_RECORD).value
    pt = cut.record('members', 'pterm/' + pid, PARTICIPANT_TERM).value
    part = cut.current_participant(pid).value
    verify_retired_member(cut._rows, order, fence, pt, part, participant_id=pid, incarnation=inc)
    revoke = cut.record('members', 'revoke/' + fence['revoke_id'], M.SUPERSESSION_RECORD).value
    destinations = ['grants/0', 'ownership/0', 'placement/0', 'services/0']
    require(fence['destination_count'] == 4
            and fence['destination_set_cid'] == ids.cid(cbor.encode(destinations))
            and revoke['ack_set_digest'] == ids.sha256(cbor.encode(destinations)), D.REFUSED_RECEIPT,
            'departure must acknowledge the exact four authorizing destinations')
    require(revoke['participant_id'] == pid and revoke['old_inc'] == inc and revoke['stage'] == 'COMPLETE'
            and revoke['destination_set_cid'] == fence['destination_set_cid']
            and revoke['ack_count'] == revoke['destination_count'] == fence['destination_count'],
            D.REFUSED_RECEIPT, 'departure projection acknowledgements incomplete')
    for source in cut._sources:
        domain, partition = source['domain'], source['partition']
        cut._source(domain, partition)
        # Relay sources use relay fences; a participant fence is optional there.
        if domain != 'relays' or (domain, partition, fence_key) in cut._rows:
            projected = cut.record(domain, fence_key, M.FENCE_RECORD, partition=partition).value
            require(projected == fence, D.REFUSED_AUTH, 'participant fence differs from members source')
        require((domain, partition, S.rest('auth', pid, inc)) not in cut._rows,
                D.REFUSED_AUTH, 'training authorization remains in a source partition')
    cut._check_current()
    return fence['revoke_id']


def run_lifecycle(adapter, *, deadline, cancel=None, poll_s=0.1):
    """Device-free handshake, using an owner-mounted local supervisor adapter.

    adapter.provider is FleetDrainProvider. request_order/abandon_pending/
    stop_training/commit_departure/stop_session return existing txn.Outcome;
    stopped_training proves the supervisor reaped its exact rank/bridge PIDs,
    AFTER committed departure and independent authorization-loss verification.
    departure_cut uses a separate live observer, never the revoked participant.
    All operations receive the original deadline/cancel. A failure has no
    force-release/finally-stop path. The adapter journals pending RPC identities.
    """
    require(type(deadline) in (int, float) and math.isfinite(deadline)
            and type(poll_s) in (int, float) and math.isfinite(poll_s) and 0 < poll_s <= 1,
            D.REFUSED_DEADLINE)
    require(type(adapter.provider) is FleetDrainProvider, D.REFUSED_BINDING)
    requested = ORDER.validate(adapter.order)
    require((requested['participant_id'], requested['incarnation']) ==
            (adapter.provider.pid, adapter.provider.inc) and requested['action'] in ('drain', 'stop'),
            D.REFUSED_BINDING, 'lifecycle request differs from provider target')
    now = adapter.provider.clock_ms()
    require(type(now) is int and now < requested['expiry_unix_ms'], D.REFUSED_DEADLINE)
    # An operator wait budget cannot extend the original committed order.
    deadline = min(deadline, time.monotonic() + (requested['expiry_unix_ms'] - now)/1000)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    def call(name):
        budget.check()
        fn = getattr(adapter, name, None)
        require(callable(fn), D.RETRY_UNAVAILABLE, name + ' mount unavailable')
        out = fn(deadline=deadline, cancel=cancel)
        require(type(out) is T.Outcome, D.RECORD_REJECTED, name + ' must return Outcome')
        require(out.ok, out.status, out.detail)
        budget.check()
    if adapter.provider.journal is not None:
        deadline = adapter.provider.journal.pin_deadline(adapter.provider._journal_key, ORDER.encode(requested), deadline)
        budget = ReadBudget(deadline, cancel)
    call('request_order')
    while True:
        budget.check()
        observation = adapter.provider.observe(deadline=deadline)
        if observation is not None:
            observed = ORDER.decode(observation.order_bytes)
            require(observed == requested,
                    D.PAYLOAD_FORK, 'observed completion belongs to another drain request')
        if observation is not None and observation.complete:
            break
        if cancel is None:
            time.sleep(min(poll_s, max(0, deadline - time.monotonic())))
        else:
            cancel.wait(min(poll_s, max(0, deadline - time.monotonic())))
    call('abandon_pending')
    call('commit_departure')
    budget.check()
    revoke_id = verify_departure(adapter.departure_cut(deadline=deadline, cancel=cancel), observation)
    budget.check()
    call('stop_training')
    require(adapter.stopped_training() is True, D.REFUSED_STATE, 'owned training ranks still running')
    call('stop_session')
    return dict(status=D.OK.name, held_blocks=list(observation.held_blocks),
                states=[list(row) for row in observation.states], order_id=ORDER.decode(observation.order_bytes)['order_id'],
                committed_departure=revoke_id, authorization_lost=True, training_stopped=True,
                session_stopped=True, clean_leave=True)


def hardware_argv(*, participant_id, incarnation, timeout_s=60):
    """Build only; hwbind must execute and inspect the result on its host."""
    require(ids.is_hex64(participant_id) and type(incarnation) is int and incarnation > 0, D.WRONG_INCARNATION)
    require(type(timeout_s) in (int, float) and math.isfinite(timeout_s) and timeout_s > 0, D.REFUSED_DEADLINE)
    return [sys.executable, '-m', 'ops.fleet.drain', 'drain', '--participant-id', participant_id,
            '--incarnation', str(incarnation), '--timeout-s', str(timeout_s)]


class DrainReplayJournal:
    """Synchronous durable order/attempt history. Status reads never advance it."""
    def __init__(self, path):
        import os
        import sqlite3
        from pathlib import Path
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS drain (key BLOB PRIMARY KEY, value BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS budget (key BLOB PRIMARY KEY, order_bytes BLOB NOT NULL, boot BLOB NOT NULL, deadline REAL NOT NULL)')
        self.boot = OwnerRpcJournal._boot_identity()
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def load(self, key):
        with self.lock:
            row = self.db.execute('SELECT value FROM drain WHERE key=?', (key,)).fetchone()
            return None if row is None else cbor.decode(row[0])

    def save(self, key, order, seen, *, execute=None):
        value = cbor.encode(dict(order=order, seen=[dict(block=b, term=term, **({} if attempt is None else dict(attempt=attempt)))
                    for b, (term, attempt) in sorted(seen.items())]))
        with self.lock:
            if execute is None:
                execute = self.db.execute
            lookup = 'SELECT value FROM drain WHERE key=?'
            # Each observation has already reconstructed the current order
            # and ownership history. Only a change needs the SQLite writer.
            if execute(lookup, (key,)).fetchone() == (value,):
                return
            execute('BEGIN IMMEDIATE')
            try:
                row = execute(lookup, (key,)).fetchone()
                old = None if row is None else cbor.decode(row[0])
                require(old is None or old['order'] == order, D.PAYLOAD_FORK, 'original drain order changed')
                if old is not None:
                    for row in old['seen']:
                        b, term, attempt = row['block'], row['term'], row.get('attempt')
                        require(b in seen and seen[b][0] >= term, D.HEAD_STALE, 'drain history regressed')
                        require(seen[b][0] != term or attempt is None or seen[b][1] == attempt,
                                D.PAYLOAD_FORK, 'drain attempt history changed')
                execute('INSERT OR REPLACE INTO drain VALUES(?,?)', (key, value))
                execute('COMMIT')
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute('ROLLBACK')
                raise

    def pin_deadline(self, key, order, deadline):
        with self.lock:
            self.db.execute('INSERT OR IGNORE INTO budget VALUES(?,?,?,?)', (key, order, self.boot, deadline))
            row = self.db.execute('SELECT order_bytes,boot,deadline FROM budget WHERE key=?', (key,)).fetchone()
            require(row[0] == order, D.PAYLOAD_FORK, 'drain retry changed original order')
            require(row[1] == self.boot, D.UNKNOWN_COMMIT, 'drain reboot cannot renew original budget')
            return min(deadline, row[2])

    def close(self):
        with self.lock:
            self.db.close()
