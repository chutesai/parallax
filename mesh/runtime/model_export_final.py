"""Durable terminal receipts and positively verified weights-export ACKs.

Intent is not a claim that a model was saved. The service waits for its active
cohort, seals canonical lanes, then accepts drained receipts and verifies an
export before acknowledging. Owners retain RAM while waiting for that ACK.
"""
from __future__ import annotations

from mesh.runtime import threads as _mesh_threads
import hashlib
import json
import time
import threading
import os
from pathlib import Path
import tempfile
import hmac

TERMINAL_PREFIX = 'fleet_checkpoint:model_export_final:'
AUTH_DOMAIN = 'parallax-terminal-export-v2'

# Source amendments (hot patches): a signed record may come from a node running
# an AUTHORIZED patched hash, not only the reader's own. The boot path (trainer)
# and the model-save service register the verified ledger's authorizations
# here; without a registration only the reader's own hash is accepted.
_ACCEPTED_SOURCES: set = set()
_SOURCE_AUTHORITY = None   # callable(node) -> set of hashes that node may run


def register_source_authority(plan_sha256, ledger=None):
    """Accept records from every hash the plan or an ACTIVE amendment
    authorizes; per node, exactly the hashes that node may run."""
    global _SOURCE_AUTHORITY
    accepted = {str(plan_sha256)}
    if ledger is not None:
        accepted |= {e['source_sha256'] for e in ledger.active_amendments()}
    _ACCEPTED_SOURCES.clear(); _ACCEPTED_SOURCES.update(accepted)
    if ledger is not None:
        from mesh.runtime.source_amendment import AMENDABLE_ROLES
        def authority(node):
            out = {str(plan_sha256)}
            for role in AMENDABLE_ROLES:
                out |= ledger.authorized_hashes(int(node), role)
            return out
        _SOURCE_AUTHORITY = authority
    else:
        _SOURCE_AUTHORITY = None


def accepted_sources(node=None):
    expected = os.environ.get('MESH_START_LINE_SOURCE_SHA256')
    allowed = set(_ACCEPTED_SOURCES) | ({expected} if expected else set())
    if node is not None and _SOURCE_AUTHORITY is not None:
        allowed = (allowed - set(_ACCEPTED_SOURCES)) | set(_SOURCE_AUTHORITY(node))
    return allowed


def _trust_secret():
    filename = os.environ.get('MESH_CHECKPOINT_WAVE_SECRET_FILE')
    secret = (Path(filename).read_text().strip() if filename else
              os.environ.get('MESH_PX_RDA_SECRET', os.environ.get('MESH_FEDERATED_RELORA_HTTP_IDENTITY_SECRET', '')))
    if not secret:
        raise ValueError('terminal authentication requires the checkpoint-wave trust secret')
    return secret.encode()


def _record_source(key, doc):
    if not doc.get('run_id') or not doc.get('generation') or int(doc.get('writer_term', -1)) != 1:
        raise ValueError('invalid terminal authentication identity')
    schema = doc.get('schema')
    scope = doc.get('assignment_digest')
    if not scope or type(doc.get('assignment_revision')) is not int or doc['assignment_revision'] < 0:
        raise ValueError('terminal authentication requires an assignment binding')
    if schema in ('model_export_final_intent_v1', 'model_export_final_receipt_v1'):
        node = int(doc['node_id'])
        expected = receipt_key(doc['run_id'], doc['generation'], node,
                               intent=schema == 'model_export_final_intent_v1', assignment_digest=scope)
        actor = f'node:{node}'
    elif schema == 'model_export_finalizing_v1':
        expected = finalizing_key(doc['run_id'], doc['generation'], scope)
        actor = 'model-saver'
    elif schema == 'model_export_final_ack_v1':
        expected = ack_key(doc['run_id'], doc['generation'], scope)
        if key.startswith(expected + ':node:'):
            node = int(key[len(expected + ':node:'):])
            if set(doc.get('receipt_sha256', {})) != {str(node)}:
                raise ValueError('terminal per-node ACK source mismatch')
            expected += ':node:' + str(node)
        actor = 'model-saver'
    else:
        raise ValueError('unknown authenticated terminal schema')
    if key != expected:
        raise ValueError('terminal authenticated head key does not match its document')
    return actor


def sign_record(key, document):
    """Authenticate trusted-fleet provenance, using the existing wave key.

    This shared-key contract excludes unauthenticated callers; it does not
    protect against a compromised fleet process that possesses that key.
    """
    from mesh.runtime.trunk_syncer.successor import expected_config_sha256
    doc = {k:v for k,v in document.items() if k != '_terminal_auth'}
    context = {'domain': AUTH_DOMAIN, 'source': _record_source(key, doc),
               'config_sha256': expected_config_sha256()}
    if os.environ.get('MESH_START_LINE_SOURCE_SHA256'):
        doc.setdefault('source_sha256', os.environ['MESH_START_LINE_SOURCE_SHA256'])
    signed = encoded({'key': key, 'context': context, 'document': doc}).encode()
    signature = hmac.new(_trust_secret(), signed, hashlib.sha256).hexdigest()
    return dict(doc, _terminal_auth=dict(context, signature=signature))


def verify_record(key, value, *, run_id=None):
    from mesh.runtime.trunk_syncer.successor import expected_config_sha256
    try:
        doc = json.loads(value) if isinstance(value, str) else dict(value)
        if not isinstance(doc,dict):raise ValueError('terminal record is not an object')
        source = _record_source(key, doc)
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError('invalid terminal authenticated record structure') from exc
    auth = doc.pop('_terminal_auth', None)
    if not isinstance(auth, dict):
        raise ValueError('unsigned terminal record refused')
    # boxes/homes: the profile their env names; relays: the overlay's sealed MESH_SUCCESSOR_CONFIG_SHA256
    context = {'domain': AUTH_DOMAIN, 'source': source,
               'config_sha256': expected_config_sha256()}
    if any(auth.get(k) != v for k,v in context.items()):
        raise ValueError('terminal authentication context mismatch')
    if run_id is not None and doc['run_id'] != run_id:
        raise ValueError('terminal authentication run mismatch')
    expected_source=os.environ.get('MESH_START_LINE_SOURCE_SHA256')
    if expected_source and doc.get('source_sha256')!=expected_source:
        # A writer on an authorized PATCHED hash (source amendment): node-
        # scoped records must come from a hash THAT node may run; fleet-scoped
        # ones (finalizing / ACK) from any authorized hash. Never silently.
        node = int(doc['node_id']) if doc.get('schema') in ('model_export_final_intent_v1','model_export_final_receipt_v1') else None
        if doc.get('source_sha256') not in accepted_sources(node):
            raise ValueError('terminal authenticated source archive mismatch')
    signed = encoded({'key': key, 'context': context, 'document': doc}).encode()
    want = hmac.new(_trust_secret(), signed, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want, str(auth.get('signature', ''))):
        raise ValueError('invalid terminal authentication signature')
    return dict(doc, _terminal_auth=auth)


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def key_prefix(run_id,generation):
    return 'fleet_checkpoint:model_export_final:'+hashlib.sha256((str(run_id)+'|'+str(generation)).encode()).hexdigest()[:24]


def receipt_key(run_id,generation,node_id,*,intent=False,assignment_digest=None):
    return key_prefix(run_id,generation)+(':'+('intent' if intent else 'node')+':'+str(int(node_id)))+(
        ':assignment:'+str(assignment_digest) if assignment_digest else '')


def ack_key(run_id,generation,assignment_digest=None):
    return key_prefix(run_id,generation)+':ack'+(':assignment:'+str(assignment_digest) if assignment_digest else '')


def finalizing_key(run_id,generation,assignment_digest=None):
    return key_prefix(run_id,generation)+':finalizing'+(':assignment:'+str(assignment_digest) if assignment_digest else '')


def resolve_terminal_assignment(state,genesis,*,run_id,generation):
    """Only a successful empty authority reply permits sealed genesis."""
    from mesh.runtime.owner_assignment import OwnerAssignment
    if state is None:raise ValueError('terminal assignment authority unavailable')
    if state.pending_json:raise ValueError('terminal assignment transition pending')
    record=(OwnerAssignment.from_json_dict(json.loads(state.active_json))
            if state.active_json else genesis)
    if record is None or record.run_id!=run_id or record.generation!=generation:
        raise ValueError('terminal assignment has foreign lineage')
    return record


def sealed_genesis_from_env(env,*,run_id,generation):
    from mesh.runtime.owner_assignment import OwnerAssignment
    file=env.get('MESH_CHECKPOINT_GENESIS_ASSIGNMENT_FILE','')
    raw=Path(file).read_text() if file else env.get('MESH_CHECKPOINT_GENESIS_ASSIGNMENT','')
    want=env.get('MESH_CHECKPOINT_GENESIS_ASSIGNMENT_SHA256','')
    if not raw or not want or hashlib.sha256(raw.encode()).hexdigest()!=want:
        raise ValueError('sealed checkpoint genesis assignment hash mismatch')
    record=OwnerAssignment.from_json_dict(json.loads(raw))
    if record.run_id!=run_id or record.generation!=generation or record.revision!=0:
        raise ValueError('sealed checkpoint genesis assignment identity mismatch')
    return record


_STATUS_ERRORS=set()


def terminal_log(message):
    try:print(message,flush=True)
    except OSError:pass


def best_effort_status(path,value,*,durable=False):
    """Monitoring I/O must not destroy the owner state it is describing."""
    target=Path(path);temporary=None
    try:
        target.parent.mkdir(parents=True,exist_ok=True)
        fd,temporary=tempfile.mkstemp(prefix=target.name+'.',dir=target.parent)
        with os.fdopen(fd,'w') as handle:json.dump(value,handle,sort_keys=True)
        os.replace(temporary,target)
        return True
    except OSError as exc:
        key=(str(target),exc.errno)
        if key not in _STATUS_ERRORS:
            try:print('model_export_final_STATUS_WRITE_FAILED_PENDING='+str(exc),flush=True)
            except OSError:pass
            _STATUS_ERRORS.add(key)
        return False
    finally:
        if temporary is not None:
            try:os.unlink(temporary)
            except OSError:pass


def write_local_control(path,value,*,durable=False,poll_s=5.):
    """Local release delivery retries disk-full without freeing owner RAM."""
    while not best_effort_status(path,value):time.sleep(float(poll_s))


def publish_receipt(transport,document,*,intent=False):
    doc=dict(document,writer_term=1,schema='model_export_final_intent_v1' if intent else 'model_export_final_receipt_v1')
    if not doc.get('run_id') or not doc.get('generation') or int(doc.get('completed_step',-1))<0:
        raise ValueError('invalid terminal receipt identity')
    if not intent and not doc.get('owner_drained'):
        raise ValueError('cannot certify terminal state before local drains')
    key=receipt_key(doc['run_id'],doc['generation'],doc['node_id'],intent=intent,
                    assignment_digest=doc.get('assignment_digest'))
    doc=sign_record(key,doc)
    value=encoded(doc)
    transport.checkpoint_heads_put(key,value)
    return doc,hashlib.sha256(value.encode()).hexdigest()


def verified_ack(transport,document,receipt_sha256):
    key=ack_key(document['run_id'],document['generation'],document.get('assignment_digest'))
    node_key=key+':node:'+str(int(document['node_id']))
    rows=dict(transport.checkpoint_heads_get([key,node_key]))
    choices=[verify_record(k,rows[k],run_id=document['run_id']) for k in (node_key,key) if k in rows]
    ack=next((row for row in choices if (row.get('receipt_sha256') or {}).get(str(document['node_id']))==receipt_sha256),None)
    if ack is None:
        if node_key in rows or any(str(document['node_id']) in (row.get('receipt_sha256') or {}) for row in choices):
            raise ValueError('unverified terminal ACK does not bind this receipt')
        return None  # global owner ACK may precede this late learner's drain
    if (ack.get('schema')!='model_export_final_ack_v1'
            or ack.get('run_id')!=document['run_id'] or ack.get('generation')!=document['generation']
            or ack.get('assignment_digest')!=document.get('assignment_digest')
            or ack.get('assignment_revision')!=document.get('assignment_revision')
            or (document.get('source_sha256') and ack.get('source_sha256')!=document['source_sha256']
                and ack.get('source_sha256') not in accepted_sources())
            or ack.get('verified') is not True or ack.get('degraded') is not False
            or not ack.get('artifact') or not ack.get('sha256')
            or (ack.get('receipt_sha256') or {}).get(str(document['node_id']))!=receipt_sha256):
        raise ValueError('terminal export ACK is unverified or does not bind this owner')
    return ack


def wait_for_verified_export(transport,document,*,timeout_s=0,poll_s=5.,log=print,status=None):
    """Retry delivery/read errors; timeout leaves the durable request intact.

    No success is returned without an artifact verification receipt. Caller
    decides whether a timeout holds owner RAM or exits with an explicit error.
    """
    started=time.monotonic()
    deadline=started+float(timeout_s) if float(timeout_s)>0 else float('inf')
    last_error=None;first_error=None;doc=None;receipt_hash=None
    def report(value):
        if status is not None:
            try:status(value)
            except Exception as exc:
                try:log('model_export_final_STATUS_FAILED_PENDING='+str(exc)[:160])
                except Exception:pass
    while time.monotonic()<deadline:
        try:
            if doc is None:doc,receipt_hash=publish_receipt(transport,document)
            ack=verified_ack(transport,doc,receipt_hash)
            if ack is not None:
                report({'phase':'VERIFIED','elapsed_s':time.monotonic()-started,'ack':ack})
                return ack
        except Exception as exc:
            error=f'{type(exc).__name__}: {str(exc)[:160]}'
            if error!=last_error:
                try:log('model_export_final_RETRY='+error)
                except Exception:pass
            last_error=error
            if first_error is None:first_error=error
        report({'phase':'FAILED_PENDING' if last_error else 'PENDING',
            'first_error':first_error,'last_error':last_error,'elapsed_s':time.monotonic()-started,
            'last_attempt_at':time.time()})
        time.sleep(float(poll_s))
    raise TimeoutError('terminal weights export has no verified ACK; durable request remains pending')


class TerminalExportWatcher:
    """Poll service finalization in the background; never a training-thread RPC."""
    def __init__(self,transport,*,run_id,generation,poll_s=5.,assignment=None):
        _trust_secret()  # Refuse a missing launch trust key before training.
        self.transport=transport;self.run_id=run_id;self.generation=generation
        self.document=None;self._stop=threading.Event();self.poll_s=float(poll_s)
        self.assignment=assignment
        self._thread=_mesh_threads.Thread(target=self._run,name='final-export-control',daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                current=self.assignment() if self.assignment is not None else None
                expected_digest=current.digest() if current is not None else None
                key=finalizing_key(self.run_id,self.generation,expected_digest)
                raw=dict(self.transport.checkpoint_heads_get([key])).get(key)
                if raw:
                    doc=verify_record(key,raw,run_id=self.run_id)
                    if doc.get('schema')!='model_export_finalizing_v1' or doc.get('run_id')!=self.run_id or doc.get('generation')!=self.generation:
                        raise ValueError('foreign terminal control document')
                    if current is not None and (doc.get('assignment_digest')!=expected_digest or doc.get('assignment_revision')!=current.revision):
                        raise ValueError('terminal control assignment mismatch')
                    self.document=doc
                else:self.document=None
            except Exception as exc:
                # Control absence/failure cannot be interpreted as completion.
                self.document=None
            self._stop.wait(self.poll_s)

    def close(self):
        self._stop.set();self._thread.join(timeout=2.)
