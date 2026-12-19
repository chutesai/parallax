"""Native step-zero READY using the original opening and durability protocol.

There is no native release rule here. The supervisor's GenesisProducers and
T-46.G still require the full assignment, F, both FAA states and all READYs.
This module publishes this rank's physical READY and observes its original
operation receipt. Successful copies alone never permit training.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import time

from mesh.control import projection as P, schema as S, txn as T
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_cpu_opening import CpuStep0Ready
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATIONS = frozenset(('NativeOpeningReadyObserve','NativeOpeningComplete'))


class OpeningPollBackoff:
    """Bounded exponential backoff with deterministic jitter for opening polls (W12 row 2.7).

    Kill switch: ``MESH_OPENING_POLL_BACKOFF=0`` restores legacy fixed 0.02s/0.05s polling.
    """

    def __init__(self, *, legacy_s: float = 0.05, seed_key: str = "") -> None:
        self.legacy_s = max(0.001, float(legacy_s))
        self._seed_key = str(seed_key)
        self._attempt = 0

    def reset(self) -> None:
        self._attempt = 0

    def next_wait(self, *, remaining_s: float | None = None) -> float:
        enabled = os.environ.get("MESH_OPENING_POLL_BACKOFF", "1") != "0"
        if not enabled:
            wait_s = self.legacy_s
        else:
            try:
                initial_s = max(0.01, float(os.environ.get("MESH_OPENING_POLL_INITIAL_S", "0.05") or 0.05))
                max_s = max(initial_s, float(os.environ.get("MESH_OPENING_POLL_MAX_S", "5.0") or 5.0))
                factor = max(1.0, float(os.environ.get("MESH_OPENING_POLL_FACTOR", "1.5") or 1.5))
            except ValueError:
                initial_s, max_s, factor = 0.05, 5.0, 1.5
            raw = min(max_s, initial_s * (factor ** self._attempt))
            # Deterministic +/- 15% jitter per (seed_key, attempt) to prevent fleet thundering herds
            h = hashlib.blake2b(f"{self._seed_key}:{self._attempt}".encode("utf-8"), digest_size=4).digest()
            unit = int.from_bytes(h, "big") / float(1 << 32)  # [0, 1)
            wait_s = min(max_s, raw * (0.85 + 0.30 * unit))
        self._attempt += 1
        if remaining_s is not None:
            wait_s = min(wait_s, max(0.0, float(remaining_s)))
        return wait_s


def observe_complete(fleet, body, *, deadline, cancel):
    """Wait for all original E inputs before requesting the full opening proof.

    Missing heads are a closed bootstrap phase, not invalid authority and not
    a successful permission. Every successful observation still goes through
    the original full supervisor opening snapshot on this SAME current cut.
    """
    budget=ReadBudget(deadline,cancel)
    budget.check()
    require(body == {} and 'native_initialization' in fleet.learner.run_object,D.REFUSED_POLICY)
    g=geometry(fleet.learner.run_object)
    fleet.learner._check()
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run)==S.RUN_OBJECTS.encode(fleet.learner.run_object),D.WRONG_RUN)
    complete=True
    for _, head in cut.head_inventory(S.active_owner_blocks(fleet.learner.run_object)):
        if head is None:complete=False
    ready=False
    if complete:
        snapshot=fleet._opening_snapshot(deadline=deadline,cancel=cancel,cut=cut)
        ready=snapshot['run_status']=='TRAINING' and type(snapshot['proof']) is bytes and bool(snapshot['proof'])
    cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
    return dict(ready=ready,source_head_cid=cut.head_cid)


def observe_ready(fleet, body, *, deadline, cancel):
    """Same signed READY, r=2 copies and operation receipt as the CPU host."""
    from mesh.control.services.genesis_producers import GenesisProducers
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    from mesh.runtime.dyn_ownership.receipts import validate_set

    run = fleet.learner.run_object
    g = geometry(run)
    require(type(body) is dict and set(body) in ({'block'}, {'block', 'released_head'})
            and ('released_head' not in body or ids.is_cid(body['released_head'])) and type(body['block']) is int
            and body['block'] in g.blocks, D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    fleet.learner._check()
    sources = GenesisProducers(fleet.reads)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
    if 'released_head' in body:
        require(cut.head_cid == body['released_head'], D.HEAD_BELOW_FLOOR)
        require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    block = body['block']
    own, head = sources.own(cut, block).value, sources.head(cut, block)
    require((own['holder_pid'], own['holder_inc']) == (fleet.learner.pid, fleet.learner.inc), D.REFUSED_TERM)
    origin = sources.assignment_receipt(cut, block)
    attempt = ids.sha256(cbor.encode(dict(**cut.binding, block=block,
        holder_pid=own['holder_pid'], holder_inc=own['holder_inc'], own_term=own['term']))).hex()[:32]
    member = cut.current_participant(own['holder_pid']).value

    class SignedReady:
        @staticmethod
        def decode(raw):
            return S.ownership_schema('ready', run).decode(
                envelope.verify('ready', raw, member['node_pubkey']).body_bytes)

    key, receipt_key = S.rest('ready', block, attempt), S.rest('receipt', 'ready', block, attempt)
    try:
        ready = cut.record('ownership', key, SignedReady, partition=cut._home(block))
    except DynError as exc:
        if exc.status != D.REFUSED_STATE:
            raise
        sources.check(cut)
        cut._participant_fences()
        fleet.learner._check()
        budget.check()
        return dict(ready=b'')
    value = SignedReady.decode(ready.raw)
    require(S.binding_of(value) == cut.binding and
        (value['participant_id'], value['block'], value['attempt_id'], value['target_pid'],
         value['target_inc'], value['expected_own_term'], value['cut_fold_seq'], value['rank_count']) ==
        (fleet.learner.pid, block, attempt, own['holder_pid'], own['holder_inc'], own['term'],
         head.value['fold_seq'], 1) and value.get('head_digest') == ids.sha256(head.raw) and
        origin.assigned_unix_ms <= time.time_ns() // 1_000_000, D.REFUSED_RECEIPT)
    receipts = cut.record('ownership', receipt_key, RECEIPT_SET, partition=cut._home(block))

    class Copies:
        def get(self, key):
            return SimpleNamespace(value=cut.record('ownership', key, P.SOURCE_COPY,
                                                    partition=cut._home(block)).raw)

    validate_set(Copies(), receipt_set=receipts.raw, binding=cut.binding, kind='ready', block=block,
        attempt_id=attempt, raw=ready.raw, body=value, read_blob=cut.blob)
    q = T.q_key('opening-ready', block, attempt)
    receipt = cut.record('ownership', 'op/' + q, S.OPERATION_RECEIPT, partition=cut._home(block))
    require(S.binding_of(receipt.value) == cut.binding and receipt.value['q'] == q and
        receipt.value['result'] == 'OK' and receipt.value['payload_hash'] ==
        T.payload_hash(dict(ready=ready.raw, receipt_set=receipts.raw)) and
        {key, receipt_key} <= set(receipt.value['affected_keys']) and
        receipt.value['decision_digest'] == T.payload_hash({k: receipt.value[k]
            for k in ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
    with budget.locked(fleet.journal.lock):
        readback = fleet.native_owner_readback
        require(cancel is not None and readback is not None and readback[0] is cancel
                and readback[1:] == (block, ids.sha256(head.raw), value['state_digest']),
                D.REFUSED_RECEIPT, 'current rank generation must acknowledge its physical owner install')
        fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_initial_install '
            '(block INTEGER NOT NULL, head_digest BLOB NOT NULL, state_digest BLOB NOT NULL, '
            'report BLOB NOT NULL, PRIMARY KEY(block,head_digest))')
        local = fleet.journal.db.execute('SELECT state_digest FROM trainer_native_initial_install '
            'WHERE block=? AND head_digest=?', (block, ids.sha256(head.raw))).fetchone()
    require(local is not None and local[0] == value['state_digest'], D.REFUSED_DIGEST,
            'committed native READY differs from actual same-boot initial installation')
    sources.check(cut)
    cut._participant_fences()
    fleet.learner._check()
    budget.check()
    return dict(ready=ready.raw, receipt_digest=ids.sha256(receipt.raw),
        state_digest=value['state_digest'], source_head_cid=cut.head_cid)


class NativeStep0Ready(CpuStep0Ready):
    """Reuse the CPU host's durable copy/import workflow, with native sources.

    Only ``publish`` and ``save`` are inherited: their original per-recipient
    signed request, ambiguous retry, deadline and retirement logic is shared.
    Neither the CPU qualification policy nor its contributor trust is used.
    """
    def __init__(self, bootstrap, backend):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.bootstrap, self.backend = bootstrap, backend
        self.fleet, self.run = bootstrap.fleet, bootstrap.inputs.run_object
        self.geometry = geometry(self.run)
        self.block = bootstrap.snapshot['block']
        self.journal = OwnerRpcJournal(Path(bootstrap.state_path).with_suffix('.native-ready.sqlite'))
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_ready '
                '(id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            saved = self.journal.db.execute('SELECT raw FROM cpu_ready WHERE id=1').fetchone()
            self.value = None if saved is None else cbor.decode(saved[0])
            require(self.value is None or self.value.get('layout') == 'native-step0-ready-v1' and
                self.value.get('run') == S.RUN_OBJECTS.encode(self.run) and
                self.value.get('source') == bootstrap.source and self.value.get('block') == self.block,
                D.PAYLOAD_FORK)
            # The inherited publisher only uses these hooks when preparing
            # its FIRST signature. Native construction stages that request
            # below, before calling the shared byte-only copy/import driver.
            self.owner = None
        except BaseException:
            self.journal.close()
            raise

    def _signal_training_ready(self):
        """Confirm committed TRAINING via supervisor OpeningObserve and report live readiness."""
        obs = self.bootstrap.request('OpeningObserve', {})
        if not (type(obs) is dict and obs.get('run_status') == 'TRAINING'):
            return False
        backend = getattr(self, 'backend', None)
        progress = backend.progress() if backend is not None else None
        health = backend.health() if backend is not None else {}
        if health.get('tainted') or health.get('fault'):
            return False
        steps = int(health.get('optimizer_steps', 0))
        tokens = int(progress.tokens) if progress is not None else 0
        elapsed_ns = int(progress.elapsed_ns) if progress is not None else 0
        self.bootstrap.request('NativeReport', dict(
            steps=steps, tokens=tokens, elapsed_ns=elapsed_ns,
            healthy=True, phase='training_ready',
        ))
        return True

    def retry(self, call, deadline):
        require(deadline <= self.bootstrap._end, D.PAYLOAD_FORK)
        client = self.fleet.client
        backoff = OpeningPollBackoff(legacy_s=0.02, seed_key=f"retry:{getattr(self, 'block', 0)}")
        while True:
            require(time.monotonic() < deadline, D.UNKNOWN_COMMIT)
            try:
                with client.operation_deadline(deadline):
                    self.bootstrap.check()
                    require(time.monotonic() < deadline, D.UNKNOWN_COMMIT)
                    result = call()
                    require(not client.endpoint.cancel.is_set(), D.REVOKED)
                    require(time.monotonic() < deadline, D.UNKNOWN_COMMIT)
                    return result
            except DynError as exc:
                if exc.status == D.REFUSED_AUTH and callable(getattr(self, '_signal_training_ready', None)):
                    try:
                        signaled = self._signal_training_ready()
                    except DynError as obs_exc:
                        signaled = obs_exc.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE)
                    if signaled:
                        require(not self.fleet.client.endpoint.cancel.wait(min(.5,
                            max(0, deadline-time.monotonic()))), D.REVOKED)
                        continue
                    raise
                if exc.status not in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                                      D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.UNKNOWN_COMMIT):
                    raise
                wait_s = backoff.next_wait(remaining_s=max(0.0, deadline - time.monotonic()))
                require(not self.fleet.client.endpoint.cancel.wait(wait_s), D.REVOKED)

    def preparation_target(self, peer):
        result = self.bootstrap.request('OwnerRelays', dict(peer_id=peer))
        require(result['relay']['peer_id'] == peer, D.NOT_IN_RELAY_SET)
        return result

    def prepare(self):
        """Stage and recapture before funding the first immutable mutation."""
        current = self.bootstrap.check()
        backoff = OpeningPollBackoff(legacy_s=0.05, seed_key=f"prepare:{getattr(self, 'block', 0)}")
        while current['run_status'] == 'OPENING':
            wait_s = backoff.next_wait()
            require(not self.fleet.client.endpoint.cancel.wait(wait_s), D.REVOKED)
            current = self.bootstrap.check()
        if current['run_status'] == 'TRAINING':
            return current
        require(current['run_status'] == 'GENESIS', D.REFUSED_STATE)
        require(self.backend.health()['optimizer_steps'] == 0 and self.backend.progress().tokens == 0,
                D.REFUSED_STATE)
        if self.value is not None:
            return
        relays = self.retry(lambda: self.bootstrap.request('OwnerRelays', {}), self.bootstrap._end)['relays']
        from mesh.runtime.fleet_native_initial_publish import publication_peers
        peers = publication_peers(relays)[:2]
        def read(block):
            self.bootstrap.check()
            return self.backend.capture_block(block, head_bytes=current['head'])
        digest_reader = None
        if callable(getattr(self.backend, 'capture_block_digests', None)):
            def digest_reader(block):
                self.bootstrap.check()
                return self.backend.capture_block_digests(block, head_bytes=current['head'])
        prepared = self.fleet.stage_opening_ready(block=self.block, geometry=self.geometry,
            state_reader=read, step=0, deadline=self.bootstrap._end, digest_reader=digest_reader)
        self.preparation_target(peers[0])
        deadline = min(self.bootstrap._end,
            time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
        # Retain the candidate identity BEFORE requesting a signature. A lost
        # reply can retry exactly this state and deadline after reconstruction.
        self.value = dict(layout='native-step0-ready-v1', run=S.RUN_OBJECTS.encode(self.run),
            source=self.bootstrap.source, block=self.block, phase='preparing', peers=peers,
            pending=b'', ready=b'', receipts=[], copy_index=0, deadline=cbor.f64be(deadline),
            reply=b'', prepared_state=prepared)
        self.save()

    def run_ready(self):
        try:
            released = self.prepare()
            if released is not None:
                def recover():
                    # retry() just verified the full barrier on this cut.
                    current = self.bootstrap.snapshot
                    require(current['run_status'] == 'TRAINING', D.REFUSED_STATE)
                    result = self.bootstrap.request('NativeOpeningReadyObserve',
                        dict(block=self.block, released_head=current['source_head_cid']))
                    require(bool(result['ready']), D.REFUSED_RECEIPT)
                    if self.value is not None and self.value['ready']:
                        require(result['ready'] == self.value['ready'], D.PAYLOAD_FORK)
                    return result
                return self.retry(recover, self.bootstrap._end)
            v = self.value
            if v['phase'] == 'preparing':
                current = self.bootstrap.check()
                digest_reader = (
                    (lambda b: self.backend.capture_block_digests(b, head_bytes=current['head']))
                    if callable(getattr(self.backend, 'capture_block_digests', None))
                    else None
                )
                def _prepare_ready():
                    return self.fleet.prepare_opening_ready(
                        block=self.block,
                        geometry=self.geometry,
                        state_reader=lambda b: self.backend.capture_block(b, head_bytes=current['head']),
                        step=self.backend.health()['optimizer_steps'],
                        deadline=self.bootstrap._end,
                        prepared_state=v['prepared_state'],
                        rpc_deadline_fn=lambda: min(
                            self.bootstrap._end,
                            time.monotonic() + self.run['limits']['rpc_submit_deadline_ms'] / 1000,
                        ),
                        digest_reader=digest_reader,
                    )
                pending = self.retry(_prepare_ready, self.bootstrap._end)
                v.update(pending=pending, ready=pending['ready'], phase='ready')
                self.save()
            self.publish(deadline_limit=self.bootstrap._end)
            print(f'NativeStep0Ready published block={self.block}; awaiting TRAINING release', flush=True)
            out = self.retry(lambda: self._committed(), self.bootstrap._end)
            print(f'NativeStep0Ready committed TRAINING block={self.block}', flush=True)
            if self.run.get('data_source') == S.DATA_SOURCE_CANON_SERVER or self.run.get('canon_corpus') is not None:
                def _await_entitled():
                    self._signal_training_ready()
                    snap = self.bootstrap.check()
                    require(snap['run_status'] == 'TRAINING', D.RETRY_UNAVAILABLE,
                            'awaiting TRAINING status and training_entitled')
                    return snap
                self.retry(_await_entitled, self.bootstrap._end)
            return out
        finally:
            self.journal.close()

    def _committed(self):
        result = self.bootstrap.request('NativeOpeningReadyObserve', dict(block=self.block))
        require(bool(result['ready']), D.RETRY_UNAVAILABLE, 'original READY is not committed')
        require(result['ready'] == self.value['ready'], D.REFUSED_DIGEST)
        if 'native_initialization' in self.run:
            complete=self.bootstrap.request('NativeOpeningComplete',{})
            require(type(complete) is dict and set(complete)=={'ready','source_head_cid'}
                and type(complete['ready']) is bool and ids.is_cid(complete['source_head_cid']),D.REFUSED_BINDING)
            require(complete['ready'],D.RETRY_UNAVAILABLE,
                    'native READY waits for the original complete 128-owner opening proof')
            require(complete['source_head_cid'] == result['source_head_cid'], D.HEAD_BELOW_FLOOR)
            return result
        snapshot = self.fleet.opening_snapshot(deadline=self.bootstrap._end)
        require(S.RUN_OBJECTS.encode(snapshot['run_object']) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
        require(snapshot['run_status'] == 'TRAINING' and type(snapshot['proof']) is bytes
                and bool(snapshot['proof']), D.RETRY_UNAVAILABLE,
                'native READY waits for the original complete F/FAA/READY opening proof')
        return result
