"""Publication-side checkpoint fences and durable, independently restorable cuts.

Only signed terminal decisions release a fence. Reading a dead coordinator does
not. Home drain receipts precede the final trunk commit fence, so preaccepted
work obtains an ordinary disposition before the authority snapshot is certified.
"""
from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

from functools import wraps
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

from mesh.runtime.checkpoint_wave import WaveController, TERMINAL, canonical


def _sha(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _atomic(path, doc):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as stream:
        stream.write(canonical(doc));stream.flush();os.fsync(stream.fileno())
    os.chmod(tmp,0o600);os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


class PublicationFence:
    """Wave transitions drain admitted writes without serializing steady traffic.

    The RLock protects wave publication, persistence and draining during a wave;
    it is never held for normal FAA/EVL/trunk mutations. A writer registers a
    completion event *before* checking blocked(kind). hold() publishes the hold
    *before* collecting registered events. Thus a racing writer either observes
    the hold and refuses, or is included in the drain before hold() returns and
    the checkpoint frontier/snapshot is read. Completion never needs the RLock,
    including on exceptions or nested decorated calls.

    Registry insertion/removal and list(dict.items()) rely on atomic builtins
    in the deployed GIL-enabled CPython runtime. No check-then-increment counter
    or Python-level dictionary iteration is used; other runtimes need separate
    concurrency qualification.
    """
    def __init__(self,path,*,run_id,generation):
        self.path=Path(path);self.run_id=run_id;self.generation=generation
        self.lock=threading.RLock();self.wave=None;self.commits=False
        self._active={}
        self._saved=None
        if self.path.exists():
            saved=json.loads(self.path.read_text())
            if (saved['wave']['run_id'],saved['wave']['generation'])!=(run_id,generation):
                raise ValueError('foreign persisted checkpoint fence')
            self.wave=saved['wave'];self.commits=bool(saved['commits'])
            self._saved=saved

    def hold(self,wave,*,commits=False):
        with self.lock:
            if (wave['run_id'],wave['generation'])!=(self.run_id,self.generation):
                raise ValueError('foreign checkpoint fence')
            if self.wave and wave['wave_id']<self.wave['wave_id']:
                raise ValueError('checkpoint fence regressed')
            self.wave=dict(wave);self.commits=bool(commits)
            saved={'wave':self.wave,'commits':self.commits}
            if saved!=self._saved:
                _atomic(self.path,saved)
                self._saved=saved
            for done,kind in list(self._active.items()):
                if self.blocked(kind):done.wait()

    def enter(self,kind):
        done=threading.Event()
        self._active[done]=kind
        if self.blocked(kind):
            self.leave(done)
            return None
        return done

    def leave(self,done):
        done.set()
        del self._active[done]

    def blocked(self,kind):
        return bool(self.wave and self.wave['phase'] not in TERMINAL
                    and (kind!='trunk_commit' or self.commits))


def fenced_trunk_write(kind):
    """Register/drain mutations as described by PublicationFence; no write mutex."""
    def decorate(fn):
        @wraps(fn)
        def wrapped(self,run_id,*args,**kwargs):
            fence=getattr(self,'checkpoint_fence',None)
            if fence is None or run_id!=fence.run_id:return fn(self,run_id,*args,**kwargs)
            done=fence.enter(kind)
            if done is None:return {'accepted':False,'reason':'checkpoint_hold','retryable':True}
            try:return fn(self,run_id,*args,**kwargs)
            finally:fence.leave(done)
        return wrapped
    return decorate


def fenced_authority_write(fn):
    """Lock-free admission via PublicationFence.enter; holds fail retryably."""
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        run_id = kwargs.get('run_id', args[0] if args else None)
        fence = getattr(self, 'checkpoint_fence', None)
        if fence is None or run_id != fence.run_id:
            return fn(self, *args, **kwargs)
        done=fence.enter('authority')
        if done is None:raise RuntimeError('checkpoint_hold')
        try:return fn(self, *args, **kwargs)
        finally:fence.leave(done)
    return wrapped


def authority_snapshot(store,destination,*,wave,relay_id,home_receipt,faa_store=None,reserve_bytes=8<<30):
    """Snapshot DBs + pin immutable content by hardlink; no tensor expansion.

    The caller has fenced canonical mutations. SQLite backup gives each DB a
    WAL-consistent image. Hardlinks preserve immutable CID payloads across live
    GC, but retain their disk space until the snapshot is retired. No active
    data or prior recovery point is ever deleted to make space here.
    """
    from mesh.runtime.indexer_faa_store import authority_connect
    dest=Path(destination)
    if dest.exists():
        manifest=verify_authority_snapshot(dest)
        if manifest['wave_id']!=wave['wave_id']:raise ValueError('snapshot wave conflict')
        return manifest
    dest.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest.parent).free < reserve_bytes:
        raise OSError('insufficient checkpoint authority disk reserve')
    tmp=dest.with_name(dest.name+'.partial')
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir(mode=0o700)
    files={};dbmap={}
    try:
        databases={'relay.sqlite':str(store.path),'expert.sqlite':str(store.evl_path)}
        if faa_store is not None:databases['indexer.sqlite']=str(faa_store.path)
        for name,source in databases.items():
            if not Path(source).is_file():raise ValueError('missing authority database '+name)
            # Estimate SQLite copy + reserve before each DB. WAL can contain
            # additional live pages, so include its actual current length.
            required=Path(source).stat().st_size
            wal=Path(source+'-wal')
            if wal.exists():required+=wal.stat().st_size
            if shutil.disk_usage(tmp).free < reserve_bytes+required:
                raise OSError('insufficient authority snapshot capacity')
            src=authority_connect(Path(source).resolve().as_uri()+'?mode=ro',uri=True)
            dst=authority_connect(tmp/name)
            try:
                src.backup(dst,pages=1024,sleep=.01)
                if dst.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('authority DB integrity')
            finally:dst.close();src.close()
            dbmap[name]=Path(source).name
            with open(tmp/name,'rb') as stream:os.fsync(stream.fileno())
            files[name]={'sha256':_sha(tmp/name),'bytes':(tmp/name).stat().st_size,'kind':'database'}
        root=Path(store.blobs.root)
        for source in root.rglob('*'):
            if source.is_symlink():raise ValueError('symlink in immutable blob store')
            if not source.is_file():continue
            relative=Path('blobs')/source.relative_to(root)
            target=tmp/relative;target.parent.mkdir(parents=True,exist_ok=True)
            os.link(source,target)  # missing/raced GC aborts instead of certifying a hole
            files[str(relative)]={'sha256':_sha(target),'bytes':target.stat().st_size,'kind':'blob'}
        required=set()
        for fragment in home_receipt['fragments'].values():
            required.update(fragment[k] for k in ('pub_cid','u_cid','controller_cid','meta_cid'))
        expert=authority_connect(tmp/'expert.sqlite')
        try:
            for table in ('expert_log','expert_snapshots'):
                required.update(row[0] for row in expert.execute(
                    'SELECT cid FROM '+table+' WHERE run_id=?',(wave['run_id'],)))
        finally:expert.close()
        for cid in required:
            digest=str(cid).removeprefix('b2:')
            relative=str(Path('blobs')/digest[:2]/digest[2:4]/digest)
            if relative not in files:raise ValueError('authority snapshot missing referenced payload '+str(cid))
        relay=authority_connect(tmp/'relay.sqlite')
        try:
            for fragment,c in home_receipt['fragments'].items():
                head=relay.execute('SELECT version,digest FROM trunk_heads WHERE run_id=? AND fragment_id=?',
                    (wave['run_id'],int(fragment))).fetchone()
                if head is None or (head[0],head[1])!=(c['version'],c['digest']):
                    raise ValueError('authority snapshot/head frontier mismatch')
        finally:relay.close()
        indexer=None
        if faa_store is not None:
            from mesh.runtime.indexer_faa_backup import _validate
            index=authority_connect(tmp/'indexer.sqlite')
            try:indexer=_validate(index,faa_store.run_id,faa_store.generation)
            finally:index.close()
        manifest={'schema':'fleet_authority_snapshot_v1','run_id':wave['run_id'],'generation':wave['generation'],
            'wave_id':wave['wave_id'],'relay_id':relay_id,'home':home_receipt,
            'database_names':dbmap,'files':files,'indexer':indexer}
        _atomic(tmp/'manifest.json',manifest)
        os.rename(tmp,dest)
        directory=os.open(dest.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
        return manifest
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise


def verify_authority_snapshot(source):
    source=Path(source);manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('schema')!='fleet_authority_snapshot_v1':raise ValueError('authority snapshot schema')
    for relative,row in manifest['files'].items():
        path=source/relative
        if (Path(relative).is_absolute() or '..' in Path(relative).parts or path.is_symlink()
                or not path.resolve().is_relative_to(source.resolve()) or not path.is_file()):
            raise ValueError('unsafe/missing authority artifact')
        if path.stat().st_size!=row['bytes'] or _sha(path)!=row['sha256']:
            raise ValueError('authority artifact digest mismatch')
    return manifest


def restore_authority_snapshot(source,destination,*,run_id,generation,manifest_sha256=None):
    """Restore only into a NEW directory. Existing live state is never replaced."""
    source,destination=Path(source),Path(destination)
    if manifest_sha256 is not None and _sha(source/'manifest.json') != manifest_sha256:
        raise ValueError('authority receipt/manifest digest mismatch')
    manifest=verify_authority_snapshot(source)
    if (manifest['run_id'],manifest['generation'])!=(run_id,generation):raise ValueError('foreign authority restore')
    if destination.exists() or destination.is_symlink():raise FileExistsError('restore destination exists')
    names=list(manifest['database_names'].values())
    if len(names)!=len(set(names)):raise ValueError('authority database destination collision')
    destination.mkdir(parents=True,mode=0o700)
    try:
        for relative,row in manifest['files'].items():
            mapped=manifest['database_names'].get(relative,relative)
            if Path(mapped).name!=mapped and row['kind']=='database':raise ValueError('unsafe database name')
            target=destination/mapped;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/relative,target)  # DBs must never share mutable inodes
            with open(target,'rb') as stream:os.fsync(stream.fileno())
        _atomic(destination/'restored-wave.json',{'run_id':run_id,'generation':generation,'wave_id':manifest['wave_id']})
        return manifest
    except BaseException:
        shutil.rmtree(destination,ignore_errors=True);raise


def wave_secret():
    file=os.environ.get('MESH_CHECKPOINT_WAVE_SECRET_FILE')
    secret=Path(file).read_text().strip() if file else os.environ.get('MESH_PX_RDA_SECRET',os.environ.get('MESH_FEDERATED_RELORA_HTTP_IDENTITY_SECRET',''))
    if not secret:raise ValueError('checkpoint wave signing secret missing')
    return secret


def control_transport(stub,run_id):
    from mesh.runtime.backbone.client import BackbonePubSub
    return BackbonePubSub(SimpleNamespace(stub=stub,run_id=run_id))


class RelayCheckpointWorker:
    def __init__(self,*,controller,identity,home,store,faa_store,path):
        self.controller=controller;self.identity=identity;self.home=home;self.store=store;self.faa=faa_store
        self.path=Path(path);self.fence=PublicationFence(self.path/'fence.json',run_id=controller.run_id,generation=controller.generation)
        self.home.checkpoint_fence=self.fence
        self.store.checkpoint_fence=self.fence
        if self.faa is not None:
            for store in self.faa._objects.values():store.checkpoint_fence=self.fence
        self.first_seen={};self.acknowledged=set();self.stop=threading.Event();self.error=''

    def _release(self,wave):
        with self.fence.lock:
            if wave['phase'] not in TERMINAL:
                raise ValueError('terminal checkpoint decision required')
            # Validate lineage/order and persist the terminal fence before
            # opening any durable gate observed by independent FAA workers.
            self.fence.hold(wave,commits=False)
            # Restored DBs can retain the durable gate without a local fence
            # file. A verified terminal decision releases those gates too.
            self._faa_hold(False)

    def _faa_hold(self,held):
        """Durable admission gate for separate FAA worker connections.

        Each mutation checks this row inside BEGIN IMMEDIATE, so publishing the
        row drains earlier transactions and prevents later canonical changes.
        The in-process fence has already drained before installing these gates.
        """
        if self.faa is None:return
        for store in self.faa._objects.values():
            with store.lock:
                store.db.execute('BEGIN IMMEDIATE')
                try:
                    current=store.db.execute('SELECT held FROM checkpoint_hold WHERE id=1').fetchone()
                    if bool(current and current[0])==held:
                        store.db.execute('COMMIT')
                        continue
                    if not held:
                        store.db.execute("UPDATE rounds SET deadline=? WHERE status IN ('open','ready')",
                                         (store.clock()+store.window_s,))
                    store.db.execute('INSERT OR REPLACE INTO checkpoint_hold VALUES(1,?)',(int(held),))
                    store.db.execute('COMMIT')
                except BaseException:
                    store.db.execute('ROLLBACK');raise

    def poll(self):
        wave=self.controller.current()
        if wave is None:return
        previous=self.fence.wave
        if previous and previous['phase'] not in TERMINAL and previous['wave_id']<wave['wave_id']:
            decision=self.controller.decision(previous)
            if decision is None:raise ValueError('checkpoint fence lacks previous terminal decision')
            self._release(decision)
        if self.identity not in wave['relays']:raise ValueError('relay missing from checkpoint wave')
        if wave['phase'] in TERMINAL:
            self._release(wave);return
        if wave['phase']=='HOLD':return
        # Install the mutation fence before reading the assignment. Otherwise
        # activation can race between validation and the ingress receipt.
        with self.fence.lock:
            self.fence.hold(wave,commits=self.fence.commits)
            self._faa_hold(True)
        from mesh.runtime.owner_assignment import OwnerAssignment, assignment_digest, validate_assignment
        active,pending=self.store.load_assignments(self.controller.run_id)
        assignment=OwnerAssignment.from_json_dict(json.loads(active)) if active else None
        if assignment is None and not pending and (os.environ.get('MESH_CHECKPOINT_GENESIS_ASSIGNMENT') or os.environ.get('MESH_CHECKPOINT_GENESIS_ASSIGNMENT_FILE')):
            from mesh.runtime.model_export_final import sealed_genesis_from_env
            assignment=sealed_genesis_from_env(os.environ,run_id=self.controller.run_id,generation=self.controller.generation)
            validate_assignment(assignment)
        seen_path=self.path/'assignment_seen.json'
        seen=json.loads(seen_path.read_text()) if seen_path.exists() else None
        if assignment is not None:
            current={'revision':assignment.revision,'digest':assignment_digest(assignment)}
            if seen and (current['revision']<seen['revision'] or (current['revision']==seen['revision'] and current['digest']!=seen['digest'])):
                raise ValueError('checkpoint assignment authority regressed or forked')
            if current!=seen:_atomic(seen_path,current)
        if (assignment is None or assignment.revision!=wave['assignment_revision']
                or assignment_digest(assignment)!=wave['assignment_digest'] or pending):
            self.controller.receipt(wave,'abort_authority',self.identity,{'reason':'owner assignment changed or handoff pending'})
            self.controller.drive(wave);return
        if wave['wave_id'] in self.acknowledged:
            self.controller.drive(wave);return
        self.first_seen.setdefault(wave['wave_id'],time.monotonic())
        if time.monotonic()-self.first_seen[wave['wave_id']]>wave['timeout_s']:
            self.controller.receipt(wave,'abort_authority',self.identity,{'reason':'authority checkpoint timeout'})
            self.controller.drive(wave);return
        self.controller.receipt(wave,'ingress',self.identity,{'ready':True})
        receipts=self.controller.receipts(wave,'home',[self.identity])
        if self.identity not in receipts:return
        self.fence.hold(wave,commits=True)
        # FAA mutation lock observes the same persisted fence via call().
        receipt=receipts[self.identity]['payload']
        target=self.path/f"wave-{wave['wave_id']}"
        try:
            manifest=authority_snapshot(self.store,target,wave=wave,relay_id=self.identity,
                home_receipt=receipt,faa_store=self.faa,
                reserve_bytes=int(os.environ.get('MESH_CHECKPOINT_AUTHORITY_RESERVE_BYTES',str(8<<30))))
        except (OSError,ValueError) as exc:
            self.controller.receipt(wave,'abort_authority',self.identity,{'reason':f'authority snapshot failed: {type(exc).__name__}: {str(exc)[:120]}'})
            self.controller.drive(wave);return
        self.controller.receipt(wave,'authority',self.identity,{
            'ready':True,'artifacts':[{'kind':'authority_directory','path_or_cid':str(target),
                'sha256':_sha(target/'manifest.json'),'files':len(manifest['files'])}],
            'frontiers':{'fragments':receipt['fragments'],'indexer':manifest['indexer']}})
        self.acknowledged.add(wave['wave_id'])
        self.controller.drive(wave)

    def start(self):
        def loop():
            while not self.stop.is_set():
                try:self.poll();self.error=''
                except Exception as exc:
                    previous=self.error;self.error=f'{type(exc).__name__}: {exc}'
                    if previous!=self.error:logging.getLogger(__name__).error('checkpoint authority poll failed: %s',self.error)
                self.stop.wait(1)
        self.thread=_mesh_threads.Thread(target=loop,name='checkpoint-authority',daemon=True);self.thread.start()


def fenced_faa_write(fn):
    """Lock-free admission with the register-before-check drain in PublicationFence."""
    @wraps(fn)
    def wrapped(self,action,*args,**kwargs):
        fence=getattr(self,'checkpoint_fence',None)
        if fence is None or action not in ('seed','submit','cohort','commit','hold'):
            return fn(self,action,*args,**kwargs)
        done=fence.enter('indexer')
        if done is None:raise RuntimeError('checkpoint_hold')
        try:return fn(self,action,*args,**kwargs)
        finally:fence.leave(done)
    return wrapped


class HomeCheckpointWorker:
    """Runs on the home's existing tick thread, never alongside outer updates."""
    def __init__(self,controller,identity):
        self.controller=controller;self.identity=identity;self.completed={};self.prepared={};self.active=None;self.first_seen={};self.held_since=None

    def tick(self,syncer):
        try:
            return self._tick(syncer)
        except Exception as exc:
            if self.active is None:raise
            # Failure aborts this optional save, not the home process. An
            # unreachable control authority keeps the existing fence closed.
            try:
                self.controller.receipt(self.active,'abort_authority',self.identity,
                    {'reason':f'home snapshot failed: {type(exc).__name__}: {str(exc)[:120]}'})
                self.controller.drive(self.active)
            except Exception:
                logging.getLogger(__name__).exception('home checkpoint abort delivery failed')
            return True

    def _tick(self,syncer):
        try:wave=self.controller.current()
        except Exception:
            if self.active is not None:
                syncer._lease_tick(syncer._now(None))
                return True
            return False
        if wave is None:return False
        if self.active and self.active['wave_id']<wave['wave_id']:
            previous=self.controller.decision(self.active)
            if previous is None:raise ValueError('home lacks previous checkpoint terminal decision')
            self._unhold(syncer)
        if wave['phase'] in TERMINAL:
            self._unhold(syncer);return False
        if wave['phase']=='HOLD':return False
        self.active=wave
        now=syncer._now(None)
        if self.held_since is None:self.held_since=now
        syncer._lease_tick(now)  # holds never stop renewing the home lease
        self.first_seen.setdefault(wave['wave_id'],time.monotonic())
        if time.monotonic()-self.first_seen[wave['wave_id']]>wave['timeout_s']:
            self.controller.receipt(wave,'abort_authority',self.identity,{'reason':'home checkpoint timeout'})
            self.controller.drive(wave);return True
        if wave['wave_id'] in self.completed:
            self.controller.drive(wave);return True
        # Wait for the relay's ingress fence acknowledgement before reading
        # the last stored envelopes; no new offers can race the final drain.
        ingress=self.controller.receipts(wave,'ingress',[self.identity])
        if self.identity not in ingress:return True
        for p in syncer.fragments:
            if p in syncer._inflight and syncer._retry_inflight(p,now) is None:return True
        syncer._ingest(now)
        from mesh.runtime.trunk_syncer.admission import CloseDecision
        for p in syncer.fragments:
            rnd=syncer._rounds[p]
            if rnd is not None and (rnd.admitted or rnd.rejected):
                clock=syncer._clocks[p]
                decision=CloseDecision(reason='period',owners=sum(a.owner for a in rnd.admitted.values()),
                    cohort=len(rnd.admitted),grace_s=0,waited_s=max(0,now-clock.opened_at),period_s=clock.period_s)
                syncer._close_round(p,decision,now)
                if p in syncer._inflight:return True
        fragments=self.prepared.setdefault(wave['wave_id'],{})
        if len(fragments)!=len(syncer.fragments):
            for p in syncer.fragments:
                if str(p) in fragments:continue
                ckpt=syncer.checkpoint_now(p)
                if ckpt is None:return True
                fragments[str(p)]=ckpt.to_dict()
        # Local persistence alone does not prove the configured replica count.
        state_fn=getattr(syncer.transport,'checkpoint_state',None)
        if syncer.loop_cfg.ckpt_min_replicas > 0:
            if not callable(state_fn):raise RuntimeError('checkpoint replication status unavailable')
            for p,c in fragments.items():
                if not syncer._checkpoint_durable(state_fn(int(p),c['version'])):return True
        payload={'ready':True,'fragments':fragments,'artifacts':[
            {'kind':'trunk_checkpoint','fragment':int(p),'pub_cid':c['pub_cid'],
             'u_cid':c['u_cid'],'controller_cid':c['controller_cid'],'meta_cid':c['meta_cid']}
            for p,c in fragments.items()]}
        self.controller.receipt(wave,'home',self.identity,payload)
        self.completed[wave['wave_id']]=payload
        return True

    def _unhold(self,syncer):
        if self.held_since is not None:
            elapsed=max(0.,syncer._now(None)-self.held_since)
            for clock in syncer._clocks.values():
                if clock.is_open:
                    clock.opened_at+=elapsed
                    if clock.cohort_met_at is not None:clock.cohort_met_at+=elapsed
            self.held_since=None
        self.active=None


def make_home_worker(home):
    if os.environ.get('MESH_CHECKPOINT_WALL_CLOCK','0')!='1':return None
    run_id=home.cfg.run_id;generation=os.environ['MESH_FLEET_GENERATION']
    identity=os.environ['MESH_CHECKPOINT_RELAY_ID']
    transport=control_transport(home.transport._stubs.stub(),run_id)
    return HomeCheckpointWorker(WaveController(transport,run_id=run_id,generation=generation,secret=wave_secret()),identity)


def start_relay_worker(servicer,*,start=True):
    if os.environ.get('MESH_CHECKPOINT_WALL_CLOCK','0')!='1':return None
    import grpc
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
    run_id=os.environ.get('MESH_FLEET_RUN_ID') or os.environ['MESH_TRUNK_RUN_ID']
    generation=os.environ['MESH_FLEET_GENERATION'];identity=os.environ['MESH_CHECKPOINT_RELAY_ID']
    from mesh.runtime.backbone.tls import make_grpc_channel
    channel=make_grpc_channel(f'127.0.0.1:{servicer.config.port}', apply_dial_map=False)
    transport=control_transport(pb_grpc.BackboneStub(channel),run_id)
    controller=WaveController(transport,run_id=run_id,generation=generation,secret=wave_secret())
    path=Path(servicer.store.path).parent/'checkpoint-authority'/generation
    worker=RelayCheckpointWorker(controller=controller,identity=identity,
        home=servicer.trunk_home(),store=servicer.store,
        faa_store=getattr(servicer,'indexer_faa_store',None),path=path)
    worker.channel=channel
    if start:worker.start()
    return worker
