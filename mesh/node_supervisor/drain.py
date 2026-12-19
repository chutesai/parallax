"""Device-free observation of the PID owner's real persistent CPU drain.

The operator first authorizes T45. Drain/stop wait for the rank-driven protocol
and the supervisor's signed exact-PID reap record; they cannot force a Leave.
"""
import os
from pathlib import Path
import sqlite3
import stat
import time

from mesh.runtime.cpu_departure import PROOF
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D

FINAL='cpu-drain-exit.cbor'


def write_reaped(volume,identity,lifecycle,procs,*,session_stopped):
    """Only after exact rank/bridge reap and successful session close."""
    require(lifecycle.authorized_reap() and session_stopped is True,D.REFUSED_AUTH)
    require(lifecycle.verified['participant_id'] == lifecycle.pid,D.REFUSED_AUTH)
    require(procs and all(proc.poll() is not None for proc in procs),D.REFUSED_STATE)
    for proc in procs:proc.wait(timeout=.1)
    signed=lifecycle.value['proof']
    if not signed:
        from mesh.runtime.cpu_departure import verify_request,proof_key
        keeper=lifecycle.fleet.reads.keeper
        accepted=keeper.acceptor.adopted
        bundle=cbor.decode(keeper.store.get(accepted.head['head_bundle_cid']))
        rows=cbor.decode(keeper.store.get(bundle['snapshot_cid']))
        key=proof_key(verify_request(lifecycle.value['request'],lifecycle.run))
        found=[r['row'] for r in rows if (r['domain'],r['partition'],r['k']) == ('members','0',key)]
        require(len(found) == 1,D.REFUSED_RECEIPT)
        signed=found[0]
    body=dict(v=1,participant_id=lifecycle.pid,incarnation=1,proof=signed,
        observer_pubkey=next(s['node_pubkey'] for s in lifecycle.run['cpu_execution']['subjects']
            if s['participant_id'] == lifecycle.target),
        pids=sorted(proc.pid for proc in procs),training_stopped=True,session_stopped=True,
        authorization_lost=True,clean_leave=True,revoke_id=lifecycle.verified['revoke_id'])
    from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
    atomic_write(Path(volume)/'dyn'/FINAL,envelope.sign('cpu-node-drain-exit',body,identity.seed))


class NodeDrainObserver:
    remote=True
    def __init__(self,volume,pid,inc,*,run_dir=None,causal_export=None):
        self.volume,self.pid,self.inc=Path(volume).absolute(),pid,inc
        self.run_dir=None if run_dir is None else Path(run_dir).absolute()
        self.causal_export=None if causal_export is None else Path(causal_export).absolute()
        self._oracle=None
        require(self.volume.is_dir() and not self.volume.is_symlink(),D.RETRY_UNAVAILABLE)
        key=self.volume/'node.key'
        require(key.is_file() and not key.is_symlink(),D.RETRY_UNAVAILABLE)
        require(key.stat().st_uid == os.getuid() and key.stat().st_mode & 0o777 == 0o600,D.REFUSED_AUTH)
        from mesh.node_supervisor.node_key import decode_libp2p_private
        _,self.pub=decode_libp2p_private(key.read_bytes())
        require(ids.participant_id(self.pub) == pid and inc == 1,D.WRONG_INCARNATION)

    @staticmethod
    def _bytes(path,limit):
        """Read only bounded regular evidence, without following its symlink."""
        try:
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            with os.fdopen(fd,'rb') as handle:
                meta=os.fstat(handle.fileno())
                require(stat.S_ISREG(meta.st_mode) and 0<meta.st_size<=limit,D.REFUSED_LIMIT)
                raw=handle.read(limit+1)
                require(len(raw)==meta.st_size,D.REFUSED_DIGEST)
                return raw
        except OSError as exc:
            raise DynError(D.RETRY_UNAVAILABLE,'departure evidence unavailable') from exc

    def _final(self,*,deadline):
        path=self.volume/'dyn'/FINAL
        if not path.exists():return None
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 64 << 10,D.REFUSED_LIMIT)
        require(self.run_dir is not None and self.causal_export is not None,D.REFUSED_AUTH,
            'final departure requires external --run-dir and current --causal-export')
        from mesh.runtime.accepted_cut_oracle import SignedCutOracle
        from mesh.runtime.cpu_departure_evidence import verify
        from mesh.runtime.accepted_cut_export import MAX_BYTES
        if self._oracle is None:
            from mesh.node_supervisor.status_codes import FirstContactError
            try:
                self._oracle=SignedCutOracle(root_pubkey=self._bytes(self.run_dir/'root.pub',32),
                    cluster_genesis_env=self._bytes(self.run_dir/'cluster-genesis.cbor',128<<10),
                    control_service_cert_env=self._bytes(self.run_dir/'control-service-cert.cbor',128<<10),
                    run_object_env=self._bytes(self.run_dir/'run-object.cbor',128<<10))
            except FirstContactError as exc:
                raise DynError(D.CERT_INVALID,'external departure trust anchors refused') from exc
        checked=self._oracle.verify_attested(self._bytes(self.causal_export,MAX_BYTES),deadline=deadline)
        body,proof=verify(self._oracle,checked,self._bytes(path,64<<10),participant_id=self.pid,
            incarnation=self.inc,deadline=deadline)
        for pid in body['pids']:
            require(type(pid) is int and pid > 1,D.REFUSED_BINDING)
            try:os.kill(pid,0)
            except ProcessLookupError:continue
            raise DynError(D.REFUSED_STATE,'an exact owned PID is still present')
        require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
        return dict(status=D.OK.name,participant_id=self.pid,incarnation=self.inc,
            committed_departure=proof['revoke_id'],authorization_lost=True,
            training_stopped=True,session_stopped=True,clean_leave=True,pids=body['pids'])

    def status(self,*,deadline):
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        final=self._final(deadline=deadline)
        if final is not None:return final
        path=self.volume/'dyn'/f'owner-rpc-{self.inc}.sqlite'
        require(path.is_file() and not path.is_symlink(),D.RETRY_UNAVAILABLE)
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.1)
        try:row=db.execute('SELECT raw FROM trainer_cpu_departure WHERE id=1').fetchone()
        except sqlite3.Error as exc:
            raise DynError(D.RETRY_UNAVAILABLE,'real supervisor lifecycle journal unavailable') from exc
        finally:db.close()
        return dict(status=D.PENDING.name,clean_leave=False,authorization_lost=False,
            phase='waiting-real-rank' if row is None else 'awaiting-independent-departure')

    def run(self,*,deadline,cancel=None):
        while True:
            require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            result=self.status(deadline=deadline)
            if result['clean_leave']:return result
            time.sleep(min(.05,max(0,deadline-time.monotonic())))
