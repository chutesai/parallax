"""Externally rooted native departure and the actual PID owner's reap record.

A donor signature reports process completion only. The external operator must
also authenticate the live target's original relay-read transcripts and repeat
the complete native I/T03/T06 reader against that independently accepted cut.
"""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import time

from mesh.control import schema as S
from mesh.control.native_departure_policy import validate
from mesh.runtime import native_departure as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D


DOMAIN = 'native-node-drain-exit'
FILENAME = DOMAIN + '.cbor'
FINAL = S.Schema(DOMAIN, (
    S.F('v', S.UINT), *S.context_fields(), S.F('run_object_cid', S.CID),
    S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'),
    S.F('proof', S.BSTR, max_len=S.CONTROL_BYTES),
    S.F('pids', S.ARRAY, elem=S.F('pid', S.UINT), max_len=8),
    *(S.F(key, S.BOOL) for key in ('training_stopped', 'session_stopped', 'authorization_lost', 'clean_leave')),
    S.F('revoke_id', S.HEX32)), version=1)


def write_reaped(volume, identity, lifecycle, procs, *, session_stopped):
    from mesh.runtime.fleet_native_lifecycle import NativeDrainLifecycle
    require(type(lifecycle) is NativeDrainLifecycle and lifecycle.authorized_reap() and
        session_stopped is True, D.REFUSED_AUTH)
    require(ids.participant_id(envelope.pubkey_of_seed(identity.seed)) == lifecycle.pid, D.REFUSED_SIGNATURE)
    require(procs and len(procs) <= 8 and len({proc.pid for proc in procs}) == len(procs) and
        all(proc.pid > 1 and proc.poll() is not None for proc in procs), D.REFUSED_STATE)
    for proc in procs:
        proc.wait(timeout=.1)
    body = dict(v=1, **S.binding_of(lifecycle.run), run_object_cid=ids.cid(S.RUN_OBJECTS.encode(lifecycle.run)),
        participant_id=lifecycle.pid, incarnation=lifecycle.inc, proof=lifecycle.value['proof'],
        pids=sorted(proc.pid for proc in procs), training_stopped=True, session_stopped=True,
        authorization_lost=True, clean_leave=True, revoke_id=lifecycle.verified['revoke_id'])
    from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
    atomic_write(Path(volume)/'dyn'/FILENAME, envelope.sign(DOMAIN, FINAL.encode(body), identity.seed))


def verify(oracle, checked, signed, *, participant_id, incarnation, deadline):
    validate(oracle.run)
    # Extract only the claimed target identity. Its key, live authorization,
    # request signature, full transfer and all receipts come from the cut.
    hint = FINAL.decode(envelope.open_envelope(signed)['body'])
    claim = P.PROOF_ENVELOPE.decode(hint['proof'])
    target = claim['observer_pid'], claim['observer_inc']
    require(target in checked.native_subjects, D.REFUSED_AUTH,
        'the independent live target must supply its original native reads')
    cut = oracle.committed_cut(checked, participant_id=target[0], incarnation=target[1], deadline=deadline)
    donor = P._member(cut, participant_id, incarnation, live=False)
    body = FINAL.decode(envelope.verify(DOMAIN, signed, donor['node_pubkey']).body_bytes)
    require(S.binding_of(body) == S.binding_of(oracle.run) and
        body['run_object_cid'] == ids.cid(S.RUN_OBJECTS.encode(oracle.run)) and
        (body['participant_id'], body['incarnation']) == (participant_id, incarnation) and
        all(body[key] is True for key in
            ('training_stopped', 'session_stopped', 'authorization_lost', 'clean_leave')), D.REFUSED_AUTH)
    proof = P.verify_proof(body['proof'], cut)
    original = P.verify_request(proof['request'], cut)
    require((proof['participant_id'], proof['incarnation']) == (participant_id, incarnation) and
        proof['revoke_id'] == body['revoke_id'] and
        cut.record('members', P.proof_key(original), P.PROOF_ENVELOPE).raw == body['proof'], D.REFUSED_RECEIPT)
    require(body['pids'] and body['pids'] == sorted(set(body['pids'])) and
        all(type(pid) is int and pid > 1 for pid in body['pids']), D.REFUSED_STATE)
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return body, proof


class NativeNodeDrainObserver:
    remote = True

    def __init__(self, volume, pid, inc, *, run_dir, causal_export):
        from mesh.node_supervisor.drain import NodeDrainObserver
        self._bytes = NodeDrainObserver._bytes
        self.volume = Path(volume).absolute()
        self.run_dir, self.causal_export = Path(run_dir).absolute(), Path(causal_export).absolute()
        self.pid, self.inc, self._oracle = pid, inc, None
        require(self.volume.is_dir() and not self.volume.is_symlink() and ids.is_hex64(pid) and
            type(inc) is int and inc > 0, D.REFUSED_BINDING)
        key = self.volume/'node.key'
        require(key.is_file() and not key.is_symlink() and key.stat().st_uid == os.getuid() and
            key.stat().st_mode & 0o777 == 0o600, D.REFUSED_AUTH)
        from mesh.node_supervisor.node_key import decode_libp2p_private
        _, pub = decode_libp2p_private(self._bytes(key, 4096))
        require(ids.participant_id(pub) == pid, D.REFUSED_SIGNATURE)

    def status(self, *, deadline):
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        path = self.volume/'dyn'/FILENAME
        if not path.exists():
            journal = self.volume/'dyn'/f'owner-rpc-{self.inc}.sqlite'
            require(journal.is_file() and not journal.is_symlink(), D.RETRY_UNAVAILABLE)
            with closing(sqlite3.connect(journal.as_uri()+'?mode=ro', uri=True, timeout=.1)) as db:
                try:
                    row = db.execute('SELECT raw FROM trainer_native_departure WHERE id=1').fetchone()
                except sqlite3.Error as exc:
                    raise DynError(D.RETRY_UNAVAILABLE, 'native PID lifecycle journal unavailable') from exc
            return dict(status=D.PENDING.name, clean_leave=False, authorization_lost=False,
                phase='waiting-real-rank' if row is None else 'awaiting-independent-departure')
        from mesh.runtime.native_cut_evidence import NativeSignedCutOracle
        from mesh.runtime.accepted_cut_export import MAX_BYTES
        if self._oracle is None:
            from mesh.node_supervisor.status_codes import FirstContactError
            try:
                self._oracle = NativeSignedCutOracle(root_pubkey=self._bytes(self.run_dir/'root.pub', 32),
                    cluster_genesis_env=self._bytes(self.run_dir/'cluster-genesis.cbor', 128 << 10),
                    control_service_cert_env=self._bytes(self.run_dir/'control-service-cert.cbor', 128 << 10),
                    run_object_env=self._bytes(self.run_dir/'run-object.cbor', 128 << 10))
            except FirstContactError as exc:
                raise DynError(D.CERT_INVALID, 'external native departure trust anchors refused') from exc
        checked = self._oracle.verify_attested(self._bytes(self.causal_export, MAX_BYTES), deadline=deadline)
        body, proof = verify(self._oracle, checked, self._bytes(path, S.CONTROL_BYTES),
            participant_id=self.pid, incarnation=self.inc, deadline=deadline)
        for pid in body['pids']:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            raise DynError(D.REFUSED_STATE, 'an exact owned native PID remains present')
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        return dict(status=D.OK.name, participant_id=self.pid, incarnation=self.inc,
            committed_departure=proof['revoke_id'], clean_leave=True, authorization_lost=True,
            training_stopped=True, session_stopped=True, pids=body['pids'])

    def run(self, *, deadline, cancel=None):
        while True:
            ReadBudget(deadline, cancel).check()
            result = self.status(deadline=deadline)
            if result['clean_leave']:
                return result
            time.sleep(min(.05, max(0, deadline-time.monotonic())))
