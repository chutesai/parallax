"""Durable wall-clock checkpoint wave control, independent of local step skew.

Only canonical-publication fences establish a recovery cut. HOLD first stops
all owner optimizers at model-safe boundaries. Authority receipts certify a
frozen publication/optimizer cut; only then may owners capture local shards.
All participants can advance certified phases, so the requester is not a
single coordinator required for progress. Timeout/participant veto aborts.
"""
from __future__ import annotations
import hashlib
import hmac
import json

SCHEMA='fleet_snapshot_wave_v1'
PHASES={'HOLD':1,'FENCING':2,'CAPTURE':3,'RELEASE':4,'ABORT':5}
TERMINAL=frozenset(('RELEASE','ABORT'))


def canonical(document):
    return json.dumps(document,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def namespace(run_id,generation):
    return hashlib.sha256((str(run_id)+'|'+str(generation)).encode()).hexdigest()[:24]


def active_key(run_id,generation):
    return 'fleet_snapshot_active:'+namespace(run_id,generation)


def receipt_key(wave,kind,identity):
    return f"fleet_checkpoint:snapshot:{namespace(wave['run_id'],wave['generation'])}:{int(wave['wave_id'])}:{kind}:{identity}"


def encode(document,secret,*,writer_term):
    signature=hmac.new(str(secret).encode(),canonical(document),hashlib.sha256).hexdigest()
    return canonical({'writer_term':int(writer_term),'document':document,'signature':signature}).decode()


def decode(encoded,secret):
    envelope=json.loads(encoded)
    document=envelope['document']
    want=hmac.new(str(secret).encode(),canonical(document),hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want,str(envelope.get('signature',''))):
        raise ValueError('checkpoint wave signature mismatch')
    if document.get('schema')!=SCHEMA:
        raise ValueError('checkpoint wave schema mismatch')
    return document


def validate_wave(wave,*,run_id,generation):
    if wave.get('run_id')!=run_id or wave.get('generation')!=generation:
        raise ValueError('foreign checkpoint wave')
    if type(wave.get('wave_id')) is not int or wave['wave_id']<=0 or wave.get('phase') not in PHASES:
        raise ValueError('invalid checkpoint wave identity')
    for name in ('owners','relays'):
        values=wave.get(name)
        if not isinstance(values,list) or not values or len(values)!=len(set(values)):
            raise ValueError('invalid checkpoint wave cohort '+name)
    if any(type(node) is not int or node<0 for node in wave['owners']):
        raise ValueError('invalid checkpoint owner IDs')
    if not 0<float(wave.get('timeout_s',0))<=3600:
        raise ValueError('checkpoint wave timeout must be within owner hold bound')
    return wave


class WaveController:
    def __init__(self,transport,*,run_id,generation,secret):
        if not run_id or not generation or not secret:
            raise ValueError('checkpoint waves require generation and signing identity')
        self.transport=transport;self.run_id=str(run_id);self.generation=str(generation);self.secret=str(secret)

    def _get(self,keys):
        return {key:decode(value,self.secret) for key,value in self.transport.checkpoint_heads_get(keys)}

    def current(self):
        key=active_key(self.run_id,self.generation)
        result=self._get([key]).get(key)
        return None if result is None else validate_wave(result,run_id=self.run_id,generation=self.generation)

    def decision(self,wave):
        key=receipt_key(wave,'decision','terminal')
        value=self._get([key]).get(key)
        if value is not None:
            validate_wave(value,run_id=self.run_id,generation=self.generation)
            if value['wave_id']!=wave['wave_id'] or value['phase'] not in TERMINAL:
                raise ValueError('checkpoint terminal decision binding mismatch')
        return value

    def _publish(self,wave):
        validate_wave(wave,run_id=self.run_id,generation=self.generation)
        try:
            self.transport.checkpoint_heads_put(active_key(self.run_id,self.generation),
                encode(wave,self.secret,writer_term=wave['wave_id']*10+PHASES[wave['phase']]))
        except ValueError:
            # Another participant can advance the same certified phase.
            # Never roll that durable decision backwards or mistake it for
            # a transport failure requiring a new wave.
            current=self.current()
            if current is not None and current['wave_id']==wave['wave_id'] and (current['phase'] in TERMINAL or PHASES[current['phase']]>=PHASES[wave['phase']]):
                return current
            raise
        return wave

    def request(self,*,wave_id,owners,relays,assignment_revision,assignment_digest,root_node,timeout_s=900):
        previous=self.current()
        if previous is not None:
            if previous['wave_id']>=int(wave_id):return previous
            if previous['phase'] not in TERMINAL:
                raise ValueError('another checkpoint wave is still active')
        return self._publish(dict(schema=SCHEMA,run_id=self.run_id,generation=self.generation,
            wave_id=int(wave_id),phase='HOLD',owners=sorted(owners),relays=sorted(relays),
            assignment_revision=int(assignment_revision),assignment_digest=str(assignment_digest),
            root_node=int(root_node),timeout_s=float(timeout_s)))

    def receipt(self,wave,kind,identity,payload):
        validate_wave(wave,run_id=self.run_id,generation=self.generation)
        if kind in ('authority','home','ingress','abort_authority'):
            if identity not in wave['relays']:raise ValueError('foreign checkpoint relay')
        elif identity not in wave['owners']:
            raise ValueError('foreign checkpoint owner')
        document=dict(schema=SCHEMA,run_id=self.run_id,generation=self.generation,wave_id=wave['wave_id'],
            kind=kind,identity=identity,payload=payload,assignment_digest=wave['assignment_digest'])
        self.transport.checkpoint_heads_put(receipt_key(wave,kind,identity),
            encode(document,self.secret,writer_term=wave['wave_id']))
        return document

    def receipts(self,wave,kind,identities):
        keys={receipt_key(wave,kind,identity):identity for identity in identities}
        out={}
        for key,document in self._get(list(keys)).items():
            if key not in keys:continue
            identity=keys[key]
            if any(document.get(k)!=v for k,v in dict(run_id=self.run_id,generation=self.generation,
                wave_id=wave['wave_id'],kind=kind,identity=identity,assignment_digest=wave['assignment_digest']).items()):
                raise ValueError('checkpoint receipt binding mismatch')
            out[identity]=document
        return out

    def drive(self,wave=None):
        current=self.current()
        if wave is None or (current is not None and current['wave_id']==wave['wave_id']):
            wave=current
        if wave is None or wave['phase'] in TERMINAL:return wave
        if self.receipts(wave,'abort',wave['owners']) or self.receipts(wave,'abort_authority',wave['relays']):
            return self._publish(dict(wave,phase='ABORT'))
        phase=wave['phase']
        kind,identities,next_phase={
            'HOLD':('hold',wave['owners'],'FENCING'),
            'FENCING':('authority',wave['relays'],'CAPTURE'),
            'CAPTURE':('capture',wave['owners'],'RELEASE'),
        }[phase]
        receipts=self.receipts(wave,kind,identities)
        if set(receipts)==set(identities):
            if kind=='authority' and any(not row['payload'].get('ready') or not row['payload'].get('artifacts') for row in receipts.values()):
                raise ValueError('checkpoint authority lacks a durable snapshot artifact')
            # Exact coverage, not a quorum: missing owners/authorities can
            # never be silently omitted from a recoverable checkpoint.
            return self._publish(dict(wave,phase=next_phase))
        return wave

    def release_bundle(self,wave):
        current=self.decision(wave) or self.current()
        if current is None or current['wave_id']!=wave['wave_id'] or current['phase']!='RELEASE':
            raise ValueError('checkpoint wave is not released')
        authorities=self.receipts(current,'authority',current['relays'])
        captures=self.receipts(current,'capture',current['owners'])
        if set(authorities)!=set(current['relays']) or set(captures)!=set(current['owners']):
            raise ValueError('checkpoint release lacks complete recovery receipts')
        return {'release':current,'authority_receipts':[authorities[k] for k in sorted(authorities)],
                'capture_receipts':[captures[k] for k in sorted(captures)]}

    def capture_bundle(self,wave):
        current=self.decision(wave) or self.current()
        if current is None or current['wave_id']!=wave['wave_id'] or current['phase'] not in ('CAPTURE','RELEASE'):
            raise ValueError('checkpoint authorities are not fenced')
        authorities=self.receipts(current,'authority',current['relays'])
        if set(authorities)!=set(current['relays']):raise ValueError('checkpoint authority coverage incomplete')
        return {'wave':dict(current,phase='CAPTURE'),
                'authority_receipts':[authorities[k] for k in sorted(authorities)]}

    def abort(self,wave,identity,reason):
        current=self.current()
        if current is not None and current['wave_id']==wave['wave_id'] and current['phase'] in TERMINAL:
            return current
        self.receipt(wave,'abort',identity,{'reason':str(reason)[:200]})
        return self.drive(wave)
