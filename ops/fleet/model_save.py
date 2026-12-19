#!/usr/bin/env python3
"""Supervised CPU weights-only exports, with local runtime file controls.

run --config FILE; status --config FILE; control --config FILE
  [--enabled 0|1] [--every-seconds N] [--every-steps N]
  [--request-now | --request-step N]

Scheduling uses minimum committed trunk version times H. Save labels use the
higher of that trunk_step and the median exported expert source_step. No GPU process or checkpoint
barrier is contacted. A save captures a named vector of published lane versions.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from mesh.runtime.model_save import ModelSaveScheduler, atomic_json, validate_schedule


class FinalModelSave:
    """Fail-closed terminal export; incomplete receipts never seal a fleet.

    Dependency injection keeps the qualification probe on real protocol records
    without opening a remote connection. Production uses the same methods.
    """
    def __init__(self,config,*,transport,assignment,home_call,export,verify,frontiers):
        from mesh.runtime.model_export_final import _trust_secret
        _trust_secret()  # The saver must be able to authenticate before launch.
        self.config=config;self.transport=transport;self.assignment=assignment;self.home_call=home_call
        self.export=export;self.verify=verify;self.frontiers=frontiers
        self.root=Path(config['root']);self.path=self.root/'final_state.json'
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {
            'run_id':config['run_id'],'generation':config['generation'],'phase':'WAIT_INTENT','failures':0}
        if (self.state.get('run_id'),self.state.get('generation'))!=(config['run_id'],config['generation']):
            raise ValueError('foreign final model-save state')
        self.last_error=''
        self._verified_ack=False

    def _receipts(self,nodes,*,intent):
        from mesh.runtime.model_export_final import receipt_key, verify_record
        from mesh.runtime.owner_assignment import assignment_digest
        digest=getattr(self,'_receipt_digest',None) or assignment_digest(self.assignment())
        keys={receipt_key(self.config['run_id'],self.config['generation'],n,intent=intent,assignment_digest=digest):n for n in nodes}
        if not keys:return {}
        if not keys:
            return {}
        out={}
        for key,raw in self.transport.checkpoint_heads_get(list(keys)):
            if key not in keys:continue
            row=verify_record(key,raw,run_id=self.config['run_id']);node=keys[key]
            schema='model_export_final_intent_v1' if intent else 'model_export_final_receipt_v1'
            if (row.get('schema')!=schema or row.get('run_id')!=self.config['run_id']
                    or row.get('generation')!=self.config['generation'] or row.get('node_id')!=node):
                raise ValueError('foreign terminal receipt')
            out[node]=(row,hashlib.sha256(raw.encode()).hexdigest())
        return out

    def participant_nodes(self):
        """Discover only sealed join admissions; this never changes owner quorum."""
        nodes=set(map(int,self.config.get('trainer_nodes',())))
        nodes.update(map(int,self.state.get('admitted_joiner_nodes',())))
        filename=self.config.get('joiner_receipts_file')
        if not filename or not Path(filename).exists():return nodes
        try:
            from mesh.runtime.start_line import validate_plan,digest
            from mesh.runtime.join_admission import validate_joiner_receipts
            path=Path(filename);plan_path=Path(self.config['start_line_plan'])
            if path.is_symlink() or plan_path.is_symlink() or path.stat().st_size>4<<20 or plan_path.stat().st_size>4<<20:
                raise ValueError('unsafe or oversized join admission document')
            plan=json.loads(plan_path.read_text());validate_plan(plan)
            if any(plan.get(field)!=self.config.get(field) for field in ('run_id','generation','source_sha256')):
                raise ValueError('join admission launch identity mismatch')
            if plan.get('launch_id')!=self.config.get('start_line_id'):
                raise ValueError('join admission launch ID mismatch')
            plan_digest=digest(plan)
            if self.state.get('joiner_plan_digest') not in (None,plan_digest):
                raise ValueError('join admission launch plan changed')
            document=validate_joiner_receipts(plan,json.loads(path.read_text()))
            sequence=int(document['sequence']);fingerprint=digest(document)
            prior=int(self.state.get('joiner_admission_sequence',0))
            if sequence<prior or (sequence==prior and fingerprint!=self.state.get('joiner_admission_digest')):
                raise ValueError('join admission sequence regressed or forked')
            admitted=set(map(int,document['joiners']))
            if any(node<0 for node in admitted):raise ValueError('invalid admitted node ID')
            nodes.update(admitted)
            if sequence>prior:
                self.state.update(admitted_joiner_nodes=sorted(set(self.state.get('admitted_joiner_nodes',()))|admitted),
                    joiner_admission_sequence=sequence,joiner_admission_digest=fingerprint,joiner_plan_digest=plan_digest)
                atomic_json(self.path,self.state)
            self.state.pop('joiner_admission_error',None)
        except (OSError,ValueError,KeyError,TypeError) as error:
            # Invalid optional membership cannot authorize an ACK, or stop
            # active owners saving the model. Previously validated IDs survive.
            self.state['joiner_admission_error']=type(error).__name__+': '+str(error)[:180]
        return nodes

    def _save(self,phase,**values):
        self.state.update(phase=phase,**values);atomic_json(self.path,self.state)

    def discard_unacknowledged_attempt(self):
        from mesh.runtime.model_export_final import ack_key
        key=ack_key(self.config['run_id'],self.config['generation'],assignment_digest=self.state.get('assignment_digest'))
        if self.transport.checkpoint_heads_get([key]):return
        value=self.state.get('artifact')
        if not value:return
        path=Path(value)
        if path.parent!=self.root or not path.name.startswith('final-model-') or path.is_symlink():
            raise ValueError('unsafe failed final export path')
        if path.exists():shutil.rmtree(path)

    @staticmethod
    def check_frontiers(row,published,final_trunk):
        node_trunk=row.get('trunk_frontiers',{})
        if isinstance(node_trunk,list):node_trunk={str(r['fragment_id']):{'version':r['version'],'digest':r['digest']} for r in node_trunk}
        if node_trunk!=final_trunk:raise ValueError('terminal receipt misses final trunk state')
        experts=row.get('expert_frontiers',{})
        if isinstance(experts,list):experts={r['wire_key']:r for r in experts}
        for key,frontier in experts.items():
            actual=published['experts'].get(key)
            if actual is None or any(actual.get(field)!=frontier[field] for field in ('version','scale_version') if field in frontier):
                raise ValueError('terminal export omits final expert publication')
        return set(experts)

    def acknowledge_late_learners(self):
        from mesh.runtime.model_export_final import ack_key,encoded,sign_record
        from mesh.runtime.owner_assignment import assignment_digest
        ack=self.state['ack']
        if assignment_digest(self.assignment())!=ack['assignment_digest']:raise ValueError('assignment changed after final model')
        done=set(map(int,ack['receipt_sha256']))|set(self.state.get('late_acked',[]))
        pending=self.participant_nodes()-done
        receipts=self._receipts(pending,intent=False)
        if not receipts:return ack
        self.verify(Path(ack['artifact']))
        published=self.frontiers(Path(ack['artifact']))
        for node,(row,sha) in receipts.items():
            if (row.get('is_owner') or not row.get('owner_drained') or row.get('assignment_digest')!=ack['assignment_digest']
                    or row.get('assignment_revision')!=ack['assignment_revision']):
                self.state['ignored_optional_receipts']=sorted(set(self.state.get('ignored_optional_receipts',[]))|{node})
                continue
            try:
                if self.check_frontiers(row,published,published['trunk']):raise ValueError('late learner claimed owned experts')
            except ValueError:
                self.state['ignored_optional_receipts']=sorted(set(self.state.get('ignored_optional_receipts',[]))|{node})
                continue
            node_ack=dict(ack,receipt_sha256={str(node):sha})
            node_key=ack_key(self.config['run_id'],self.config['generation'],assignment_digest=ack['assignment_digest'])+':node:'+str(node)
            self.transport.checkpoint_heads_put(node_key,encoded(sign_record(node_key,node_ack)))
            done.add(node)
        self._save('COMPLETE',late_acked=sorted(done-set(map(int,ack['receipt_sha256']))))
        return ack

    def recover_existing_ack(self):
        """A reply-loss or crash must reuse an immutable ACK byte for byte."""
        from mesh.runtime.model_export_final import ack_key,verify_record
        from mesh.runtime.owner_assignment import assignment_digest
        assignment=self.assignment();digest=assignment_digest(assignment);self._receipt_digest=digest
        key=ack_key(self.config['run_id'],self.config['generation'],assignment_digest=digest)
        values=dict(self.transport.checkpoint_heads_get([key]))
        if key not in values:
            if self.state.get('phase')=='COMPLETE':raise ValueError('local final completion lacks durable ACK')
            return False
        try:
            ack=verify_record(key,values[key],run_id=self.config['run_id'])
        except ValueError:
            # A pre-upgrade forged head is not a recovery certificate. After
            # real artifact verification a new signed ACK repairs its slot.
            self.state['phase']='WAIT_INTENT'
            return None
        if (ack.get('schema')!='model_export_final_ack_v1' or ack.get('run_id')!=self.config['run_id']
                or ack.get('generation')!=self.config['generation'] or ack.get('verified') is not True
                or ack.get('degraded') is not False or ack.get('assignment_digest')!=digest
                or ack.get('assignment_revision')!=assignment.revision):
            raise ValueError('invalid durable terminal ACK identity')
        target=Path(ack['artifact'])
        if target.parent!=self.root or target.is_symlink() or not target.name.startswith('final-model-'):
            raise ValueError('unsafe durable terminal artifact')
        if hashlib.sha256((target/'manifest.json').read_bytes()).hexdigest()!=ack.get('sha256'):
            raise ValueError('durable terminal ACK artifact checksum mismatch')
        metadata=self.verify(target);published=self.frontiers(target)
        if ((metadata.get('run_id'),metadata.get('generation'))!=(self.config['run_id'],self.config['generation'])
                or published!=ack.get('frontiers')):raise ValueError('durable terminal artifact frontier mismatch')
        owners={node for slot,node in assignment.checkpoint_slot_to_node if slot not in assignment.retired_slots}
        receipts=self._receipts(owners,intent=False)
        if set(receipts)!=owners:raise ValueError('durable terminal ACK lacks required owner receipts')
        covered=set()
        for node,(row,sha) in receipts.items():
            if (ack.get('receipt_sha256',{}).get(str(node))!=sha or not row.get('is_owner') or not row.get('owner_drained')
                    or row.get('owner_master_flush') is not True
                    or row.get('assignment_digest')!=digest or row.get('assignment_revision')!=assignment.revision):
                raise ValueError('durable terminal ACK owner receipt mismatch')
            covered.update(self.check_frontiers(row,published,published['trunk']))
        if covered!=set(published['experts']):raise ValueError('durable terminal ACK owner coverage incomplete')
        self._save('COMPLETE',ack=ack,assignment_digest=digest,assignment_revision=assignment.revision);self._verified_ack=True
        return True

    def register_amendments(self):
        """Source amendments (hot patches): accept terminal records from nodes
        running an authorized patched hash. The coordinator delivers
        ``amendments.json`` next to the plan on this service host; a broken
        ledger is reported and authorizes nothing (records from the plan's own
        hash keep verifying)."""
        from mesh.runtime.model_export_final import register_source_authority
        plan_path=self.config.get('start_line_plan')
        if not plan_path or not Path(plan_path).exists():return None
        try:
            from mesh.runtime.source_amendment import Ledger
            from mesh.runtime.start_line import validate_plan
            plan=validate_plan(json.loads(Path(plan_path).read_text()))
            ledger=Ledger.load_delivered(Path(plan_path).parent,plan)
            register_source_authority(plan['source_sha256'],ledger)
            self.state.pop('amendments_error',None)
            return ledger
        except Exception as error:  # noqa: BLE001 - reported, never fatal for the plan's own hash
            self.state['amendments_error']=type(error).__name__+': '+str(error)[:180]
            register_source_authority(self.config.get('source_sha256',''),None)
            return None

    def tick(self):
        from mesh.runtime.model_export_final import ack_key,encoded,finalizing_key,sign_record
        from mesh.runtime.owner_assignment import assignment_digest
        self.register_amendments()
        assignment=self.assignment();digest=assignment_digest(assignment);self._receipt_digest=digest
        previous=self.state.get('assignment_digest') or (self.state.get('ack') or {}).get('assignment_digest')
        if previous and previous!=digest:
            self._save('WAIT_INTENT',assignment_digest=digest,assignment_revision=assignment.revision,
                ack=None,artifact=None,late_acked=[],reported=False)
            self._verified_ack=False
        if not self._verified_ack:self.recover_existing_ack()
        if self.state.get('phase')=='COMPLETE':return self.acknowledge_late_learners()
        owners=set(dict(assignment.checkpoint_slot_to_node).values())
        retired=set(assignment.retired_slots)
        owners={n for slot,n in assignment.checkpoint_slot_to_node if slot not in retired}
        nodes=self.participant_nodes()|owners
        if not nodes:raise ValueError('terminal export has no active cohort')
        intents=self._receipts(nodes,intent=True)
        if not intents:return None
        if not owners.issubset(intents):
            self._save('WAIT_INTENT',missing=sorted(owners-set(intents)));return None
        def validate(rows):
            for node,(row,_) in rows.items():
                if (row.get('assignment_revision')!=assignment.revision or row.get('assignment_digest')!=digest
                        or bool(row.get('is_owner'))!=(node in owners)):
                    raise ValueError('terminal receipt assignment changed')
        validate({node:value for node,value in intents.items() if node in owners})
        control_key=finalizing_key(self.config['run_id'],self.config['generation'],assignment_digest=digest)
        source_identity=({'source_sha256':self.config['source_sha256']} if self.config.get('source_sha256') else {})
        self.transport.checkpoint_heads_put(control_key,
            encoded(sign_record(control_key,dict(schema='model_export_finalizing_v1',writer_term=1,run_id=self.config['run_id'],generation=self.config['generation'],
                owners=sorted(owners),assignment_revision=assignment.revision,assignment_digest=digest,policy='canonical-owner-completion',**source_identity))))
        homes=self.config.get('homes',[])
        if len(homes)!=4 or len({h['identity'] for h in homes})!=4:
            raise ValueError('terminal export requires four explicit home controls')
        # Idempotent requests; restart retries every home, never relies on a
        # local completion flag for a remote sealing operation.
        if self.state.get('phase') in ('WAIT_INTENT','FINALIZE_HOMES'):
            self._save('FINALIZE_HOMES',assignment_digest=digest,assignment_revision=assignment.revision)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda h:self.home_call(h,'finalize'),homes))
            self._save('WAIT_DRAINED')
        drained=self._receipts(nodes,intent=False)
        if not owners.issubset(drained):
            self._save('WAIT_DRAINED',missing=sorted(owners-set(drained)));return None
        validate({node:value for node,value in drained.items() if node in owners})
        if any(drained[node][0].get('owner_master_flush') is not True for node in owners):
            raise ValueError('terminal owner has not certified its latest master publication')
        optional_bad=[]
        for node,(row,_) in list(drained.items()):
            if node in owners:continue
            try:
                validate({node:drained[node]})
                if not row.get('owner_drained'):raise ValueError('undrained optional node')
            except ValueError:
                optional_bad.append(node);del drained[node]
        if optional_bad:self.state['ignored_optional_receipts']=sorted(set(self.state.get('ignored_optional_receipts',[]))|set(optional_bad))
        if any(not row.get('owner_drained') for row,_ in drained.values()):
            raise ValueError('terminal receipt has undrained owner work')
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses=list(pool.map(lambda h:self.home_call(h,'status'),homes))
        final_trunk={}
        for status in statuses:
            if status.get('run_id')!=self.config['run_id']:raise ValueError('foreign final home')
            for p,row in status.get('fragments',{}).items():
                if not row.get('sealed'):return None
                value={'version':int(row['version']),'digest':row['digest']}
                if str(p) in final_trunk and final_trunk[str(p)]!=value:raise ValueError('final home frontier fork')
                final_trunk[str(p)]=value
        expected_fragments=int(self.config.get('fragments',24))
        if set(final_trunk)!=set(map(str,range(expected_fragments))):raise ValueError('final home coverage incomplete')
        if assignment_digest(self.assignment())!=digest:raise ValueError('owner assignment changed during final drain')
        target=self.root/('final-model-'+digest[:24])
        self._save('EXPORTING',artifact=str(target))
        if not target.exists():self.export(target)
        metadata=self.verify(target)
        if (metadata.get('run_id'),metadata.get('generation'))!=(self.config['run_id'],self.config['generation']):
            raise ValueError('terminal model identity mismatch')
        published=self.frontiers(target)
        if published['trunk']!=final_trunk:raise ValueError('terminal export omits a final trunk publication')
        expected_experts=set()
        for node,(row,_) in list(drained.items()):
            try:keys=self.check_frontiers(row,published,final_trunk)
            except ValueError:
                if node in owners:raise
                self.state['ignored_optional_receipts']=sorted(set(self.state.get('ignored_optional_receipts',[]))|{node})
                del drained[node];continue
            if node in owners:expected_experts.update(keys)
            elif keys:raise ValueError('learner claimed final expert ownership')
        if expected_experts!=set(published['experts']):raise ValueError('terminal owner expert coverage incomplete')
        if assignment_digest(self.assignment())!=digest:raise ValueError('owner assignment changed during final export')
        manifest=target/'manifest.json'
        ack=dict(schema='model_export_final_ack_v1',writer_term=1,run_id=self.config['run_id'],generation=self.config['generation'],
            verified=True,degraded=False,artifact=str(target),sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            policy='canonical-owner-completion',indexer_policy='latest_committed_FAA',
            assignment_revision=assignment.revision,assignment_digest=digest,
            receipt_sha256={str(n):sha for n,(_,sha) in drained.items()},frontiers=published,**source_identity)
        signed_key=ack_key(self.config['run_id'],self.config['generation'],assignment_digest=digest)
        ack=sign_record(signed_key,ack)
        self.transport.checkpoint_heads_put(signed_key,encoded(ack))
        self._save('COMPLETE',ack=ack);self._verified_ack=True;self.last_error=''
        return ack


def home_control(home,action):
    """Run the authenticated loopback API remotely; never print its token."""
    import shlex
    code='''import json, pathlib, urllib.request, sys
c=json.load(sys.stdin)
headers={}
if c['action']=='finalize':headers['X-Mesh-Control-Token']=pathlib.Path(c['token_file']).read_text().strip()
r=urllib.request.Request('http://127.0.0.1:'+str(c['port'])+'/'+c['action'],data=b'{}' if c['action']=='finalize' else None,headers=headers)
with urllib.request.urlopen(r,timeout=20) as response:print(response.read().decode())
'''
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-p',str(home.get('ssh_port',22))]
    if home.get('ssh_identity_file'):command+=['-i',str(Path(home['ssh_identity_file']).expanduser())]
    command+=[home.get('ssh_user','root')+'@'+home['ssh_host'],'python3 -c '+shlex.quote(code)]
    payload=dict(action=action,port=int(home['control_port']),token_file=home['control_token_file'])
    result=subprocess.run(command,input=json.dumps(payload),capture_output=True,text=True,check=True,timeout=40)
    return json.loads(result.stdout)


def final_service(config,export):
    if not config.get('final_enabled',False):return None,None
    import grpc
    from mesh.runtime.backbone import backbone_pb2 as pb,backbone_pb2_grpc as rpc
    from mesh.runtime.checkpoint_authority import control_transport
    from mesh.runtime.owner_assignment import assignment_digest
    from mesh.runtime.relay_model_export import verify_compact_export,compact_frontiers
    producer=json.loads(Path(config['producer_config']).read_text())
    endpoint=config.get('control_endpoint') or producer['evl_relay']
    channel=grpc.insecure_channel(endpoint);stub=rpc.BackboneStub(channel)
    def assignment():
        result=stub.GetAssignment(pb.AssignmentQuery(run_id=config['run_id']),timeout=15)
        value=resolve_final_assignment(result,config)
        path=Path(config['root'])/'assignment_seen.json'
        observed=json.loads(path.read_text()) if path.exists() else None
        digest=assignment_digest(value)
        if observed and (value.revision<observed['revision'] or (value.revision==observed['revision'] and digest!=observed['digest'])):
            raise ValueError('final assignment authority regressed or forked')
        if observed is None or observed['digest']!=digest:
            atomic_json(path,{'revision':value.revision,'digest':digest})
        return value
    return FinalModelSave(config,transport=control_transport(stub,config['run_id']),assignment=assignment,
        home_call=home_control,export=export,verify=verify_compact_export,frontiers=compact_frontiers),channel


def resolve_final_assignment(result,config):
    """A successful empty genesis reply may use the sealed initial mapping."""
    from mesh.runtime.owner_assignment import OwnerAssignment,assignment_digest,validate_assignment
    if result.pending_json:raise ValueError('pending owner handoff during final export')
    if result.active_json:
        value=OwnerAssignment.from_json_dict(json.loads(result.active_json))
    else:
        if not config.get('genesis_assignment'):raise ValueError('missing sealed genesis assignment')
        value=OwnerAssignment.from_json_dict(config['genesis_assignment'])
        raw=json.dumps(config['genesis_assignment'],sort_keys=True,separators=(',',':')).encode()
        if value.revision!=0 or hashlib.sha256(raw).hexdigest()!=config.get('genesis_assignment_sha256'):
            raise ValueError('invalid sealed genesis assignment identity')
    validate_assignment(value)
    if (value.run_id,value.generation)!=(config['run_id'],config['generation']):raise ValueError('foreign final assignment')
    return value


def load_config(path):
    config = json.loads(Path(path).read_text())
    if config.get('schema') != 1 or not config.get('run_id') or not config.get('generation'):
        raise ValueError('invalid model-save service configuration')
    return config


def published_step(config):
    from mesh.runtime.pack_producer import PackStore
    producer = json.loads(Path(config['producer_config']).read_text())
    store = PackStore(producer['root'], run_id=config['run_id'], generation=config['generation'])
    _, manifest = store.validate_pointer()
    return int(manifest['committed_state']['trunk_version_min'])*int(config.get('H',24))


def export_train_step(target, trunk_step):
    """Label a verified compact export from its published expert source steps."""
    import statistics
    path = Path(target) / 'relay_pack' / 'manifest.json'
    if not path.exists():
        return int(trunk_step)
    manifest = json.loads(path.read_text())
    steps = [int(row['source_step']) for row in manifest.get('experts', {}).values()
             if row.get('source_step') is not None]
    return max(int(trunk_step), int(statistics.median(steps))) if steps else int(trunk_step)


def probe_faa_identity(config):
    """Start-up check (start023 ledger row 79): the exporter's FAA identity must be registered with the
    authority, else every hourly save dies after its pack build. Returns '' or the error text; the
    service keeps running (heartbeat + status file) so the operator sees the reason immediately."""
    try:
        producer=json.loads(Path(config['producer_config']).read_text())
        if not producer.get('faa_endpoint'):
            return ''
        from ops.fleet.export_relay_model import faa_identity
        from mesh.runtime.indexer_faa_transport import FAAClient
        token=Path(producer['faa_token_file']).read_text().strip()
        client=FAAClient(producer['faa_endpoint'],token=token,timeout_s=60)
        try:
            client.call('status',dict(faa_identity(producer),include_bundle=False))
        finally:
            client.close()
        print('model_save=FAA_IDENTITY_OK node_id=%d'%int(producer.get('producer_node_id',900)),flush=True)
        return ''
    except Exception as error:  # noqa: BLE001 - reported, never fatal at start-up
        text='FAA identity probe failed: '+type(error).__name__+': '+str(error)[:200]
        print('model_save=FAA_IDENTITY_ERROR '+text,flush=True)
        return text


EXPORT_TIMEOUT_S = 3600        # compact exports take 18-21 min on relay_b; 1800 s left no headroom for a slow pack
EXPORT_LOGS_KEEP = 72          # one log per attempt (three days of hourly saves), oldest pruned first
EXPORT_LOG_TAIL_LINES = 40


def export_log_tail(path, lines=EXPORT_LOG_TAIL_LINES):
    try:
        with open(path, 'rb') as handle:
            handle.seek(0, os.SEEK_END); size = handle.tell()
            handle.seek(max(0, size - 65536))
            text = handle.read().decode('utf-8', 'replace')
    except OSError as error:
        return '<log unreadable: '+str(error)+'>'
    return '\n'.join(text.splitlines()[-lines:])


def prune_export_logs(directory, keep=EXPORT_LOGS_KEEP):
    logs = sorted(p for p in Path(directory).glob('*.log') if p.is_file() and not p.is_symlink())
    for old in logs[:max(0, len(logs) - keep)]:
        old.unlink(missing_ok=True)


def run(config, *, once=False):
    root = Path(config['root']); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'.publisher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for abandoned in root.glob('.export-attempt-*'):
        if abandoned.is_dir() and not abandoned.is_symlink():shutil.rmtree(abandoned)
    from mesh.runtime.relay_model_export import verify_compact_export
    export_logs=root/'export_logs';export_logs.mkdir(exist_ok=True)

    def export(target):
        # Subprocess timeouts cannot run its finally block. Every temporary
        # payload is confined to this attempt's directory and reclaimed here.
        work=root/('.export-attempt-'+uuid.uuid4().hex);work.mkdir(mode=0o700)
        temporary=work/'tmp';temporary.mkdir()
        staged=work/'artifact'
        command = [sys.executable, '-m', 'ops.fleet.export_relay_model', '--compact',
                   '--producer-config', config['producer_config'], '--coverage', config['coverage'],
                   '--model-config', config['model_config'], '--output', str(staged)]
        if config.get('constants'): command += ['--constants',config['constants']]
        if config.get('token_clock_url'): command += ['--token-clock-url',config['token_clock_url']]  # bench headline x-axis (NEXT.md section 7)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',TMPDIR=str(temporary))
        # One log per attempt (a single overwritten log lost every failed attempt's evidence).
        log_path=export_logs/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+work.name[-8:]+'.log')
        try:
            try:
                with log_path.open('w') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=float(config.get('timeout_s',EXPORT_TIMEOUT_S)))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raise RuntimeError(str(error)+' log='+str(log_path)+' tail:\n'+export_log_tail(log_path)) from error
            verify_compact_export(staged)
            if target.exists():raise FileExistsError('model export destination exists')
            os.rename(staged,target)
        finally:
            shutil.rmtree(work,ignore_errors=True)
            try:prune_export_logs(export_logs)
            except OSError:pass

    faa_identity_error = probe_faa_identity(config)
    from ops.fleet.model_save_backup import BackupWorker, retain_artifact
    scheduler = ModelSaveScheduler(root, run_id=config['run_id'], generation=config['generation'],
        export=export, verify=verify_compact_export, label_step=export_train_step, default_every_seconds=float(config.get('every_seconds',3600)),
        keep=int(config.get('retention_keep',2)),
        retain=lambda name,saves:retain_artifact(config,name,saves),
        reserve_bytes=int(config.get('disk_reserve_bytes',16<<30)))
    def final_export(target):
        # Space preflight for the FINAL export (reviewer 2026-09-12): reclaim
        # what retention allows, then refuse visibly (FINAL_RETRY) instead of
        # starting an export that dies half-way for lack of space.
        short=scheduler.ensure_space(scheduler.workspace_bytes(),reason='final')
        if short is not None:
            raise OSError('final export needs '+str(short['needed_bytes'])+' free bytes, '+str(short.get('free_bytes'))+' available after pruning '+json.dumps(short.get('pruned',[])))
        export(target)
    final,final_channel=final_service(config,final_export)
    # Off-host copies (2026-09-12) run on their OWN bounded thread: the
    # service loop only kicks it and reads a snapshot, so a slow or hung
    # transfer can never delay FINAL export servicing. Pending work is
    # derived from durable receipts on every pass (FINAL first), so a
    # restart between ACK and backup resumes by itself.
    backup=BackupWorker(config,saves=lambda:list(scheduler.state.get('saves',[])),
        final_state=lambda:None if final is None else dict(final.state)).start()
    backup_status=backup.snapshot()
    status_lock=threading.Lock();heartbeat_stop=threading.Event()
    if faa_identity_error:
        scheduler.last_error=faa_identity_error
    status_snapshot=dict(scheduler.status(),source_sha256=config.get('source_sha256'),
        service={'unit':config.get('unit'),'supervised':bool(os.environ.get('INVOCATION_ID'))},final=None,
        faa_identity_error=faa_identity_error,backup=dict(backup_status))
    def heartbeat():
        # Only immutable CPU service metadata, never trainer/GPU objects.
        while not heartbeat_stop.is_set():
            try:
                with status_lock:
                    atomic_json(root/'status.json',dict(status_snapshot,heartbeat_at=time.time(),pid=os.getpid()))
            except OSError as error:print('model_save=HEARTBEAT_STORAGE_ERROR '+str(error),flush=True)
            heartbeat_stop.wait(10)
    heartbeat_thread=threading.Thread(target=heartbeat,name='model-save-heartbeat',daemon=True)
    heartbeat_thread.start()
    stop = [False]
    def halt(*_): stop[0] = True
    signal.signal(signal.SIGTERM, halt); signal.signal(signal.SIGINT, halt)
    try:
        while not stop[0]:
            try:
                # A stale systemd unit cannot publish into another run.
                generation_file = config.get('live_generation_file')
                if generation_file and Path(generation_file).read_text().strip() != config['generation']:
                    raise RuntimeError('model-save live generation mismatch')
                if final is not None:
                    try:
                        ack=final.tick()
                        if ack and not final.state.get('reported'):
                            # MODEL_VERIFIED: the trainers may exit now. The
                            # independent copy (BACKUP_VERIFIED) follows on
                            # the worker; GPUs never wait on an archive.
                            print('model_save=FINAL_VERIFIED '+json.dumps(ack),flush=True)
                            final._save('COMPLETE',reported=True)
                            backup.kick()
                    except Exception as error:
                        if final.state.get('phase')=='EXPORTING':
                            try:final.discard_unacknowledged_attempt()
                            except Exception:pass  # uncertain ACK must retain the artifact
                        final.last_error=type(error).__name__+': '+str(error)
                        final.state['failures']=final.state.get('failures',0)+1
                        atomic_json(final.path,dict(final.state,last_error=final.last_error))
                        print('model_save=FINAL_RETRY '+final.last_error,flush=True)
                if final is None or final.state.get('phase')=='WAIT_INTENT':
                    # Missing producer/frontier state is an unavailable
                    # scheduling input, never a genuine publication step 0.
                    # Final-save processing above remains independent of it.
                    try:
                        step = published_step(config)
                    except (OSError,ValueError,KeyError) as error:
                        scheduler.last_error='publication frontier unavailable: '+repr(error)[:240]
                        scheduler.state['schedule_input_error']=scheduler.last_error
                        print('model_save=SCHEDULE_INPUT_RETRY '+scheduler.last_error,flush=True)
                    else:
                        scheduler.state.pop('schedule_input_error',None)
                        failures = scheduler.state['failures']
                        row = scheduler.tick(step=step)
                        if row:
                            print('model_save=COMPLETE '+json.dumps(row), flush=True)
                            backup.kick()
                        elif scheduler.state['failures'] > failures:
                            # A failed attempt is visible in the journal with its cause (the export log tail).
                            print('model_save=RETRY failures=%d %s'%(scheduler.state['failures'],scheduler.last_error), flush=True)
                backup_status=backup.snapshot()
                with status_lock:
                    # Serialize once on the owning service thread. Heartbeat
                    # never inspects a ledger while an export mutates it.
                    status_snapshot=json.loads(json.dumps(dict(scheduler.status(),
                        source_sha256=config.get('source_sha256'),
                        service={'unit':config.get('unit'),'supervised':bool(os.environ.get('INVOCATION_ID'))},
                        final=None if final is None else dict(final.state,last_error=final.last_error),
                        backup=dict(backup_status))))
                    atomic_json(root/'status.json',dict(status_snapshot,heartbeat_at=time.time(),pid=os.getpid()))
            except OSError as error:
                print('model_save=STORAGE_ERROR '+str(error), flush=True)
            if once: break
            deadline = time.monotonic()+float(config.get('poll_s',5))
            while not stop[0] and time.monotonic() < deadline: time.sleep(min(1,max(0,deadline-time.monotonic())))
    finally:
        heartbeat_stop.set();heartbeat_thread.join(timeout=2)
        backup.stop()
        if final_channel is not None:final_channel.close()
        lock.close()


def control(config, args):
    root = Path(config['root']); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'.controls.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = dict(schema=1, run_id=config['run_id'], generation=config['generation'], sequence=0,
                       enabled=True, every_seconds=config.get('every_seconds',3600), every_steps=0,
                       request_id='', request_step=0)
        for path in (root/'state.json', root/'schedule.json'):
            if path.exists():
                doc = json.loads(path.read_text()); doc = doc.get('schedule',doc)
                if doc.get('sequence',0) > current['sequence']: current = doc
        current = dict(current, sequence=current['sequence']+1)
        for name in ('enabled','every_seconds','every_steps'):
            value = getattr(args,name,None)
            if value is not None: current[name] = bool(value) if name == 'enabled' else value
        if args.request_now or args.request_step is not None:
            current.update(request_id=uuid.uuid4().hex, request_step=args.request_step or 0, enabled=True)
        validate_schedule(current, run_id=config['run_id'], generation=config['generation'])
        atomic_json(root/'schedule.json', current)
        return current
    finally: lock.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run','status','control'))
    parser.add_argument('--config',required=True)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--enabled',type=int,choices=(0,1))
    parser.add_argument('--every-seconds',type=float)
    parser.add_argument('--every-steps',type=int)
    request=parser.add_mutually_exclusive_group()
    request.add_argument('--request-now',action='store_true')
    request.add_argument('--request-step',type=int)
    args=parser.parse_args(argv); config=load_config(args.config)
    if args.command=='run': run(config,once=args.once)
    elif args.command=='control': print(json.dumps(control(config,args),sort_keys=True))
    else: print((Path(config['root'])/'status.json').read_text())


if __name__=='__main__': main()
