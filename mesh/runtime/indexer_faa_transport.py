"""Bounded streaming transport for the Torch-free FAA authority.

Generic gRPC handlers intentionally avoid a second generated protobuf dependency:
first message is canonical JSON metadata, subsequent messages are 1MiB raw chunks.
The method has its own bounded framing, checksum, and optional deployment token.

Local smokes for either object may set MESH_INDEXER_FAA_ALLOW_INSECURE_LOCAL=1
or pass register(..., token='', allow_insecure_local=True), bind the gRPC server
with add_insecure_port('127.0.0.1:PORT'), and use FAAClient(..., token=''). No
TLS or token is needed in this explicit mode; tokenless RPCs are restricted to
loopback peers. The default still requires a token, and a configured token is
always checked, even in local mode. FAAStore itself has no network listener.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import os
import stat
import threading
import time
from pathlib import Path

CHUNK = 1 << 20
MAX_TOTAL = 1536 << 20
METHOD = '/mesh.IndexerFAA/Exchange'

def encode(meta, blobs, *, chunk_bytes=CHUNK):
    if type(chunk_bytes) is not int or not 1024<=chunk_bytes<=CHUNK:raise ValueError('invalid FAA chunk size')
    sizes=[len(b) for b in blobs]
    if sum(sizes)>MAX_TOTAL or len(sizes)>257:raise ValueError('FAA transport budget exceeded')
    header=json.dumps({'meta':meta,'sizes':sizes,'sha256':[hashlib.sha256(b).hexdigest() for b in blobs]},sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(header)>CHUNK:raise ValueError('FAA metadata oversized')
    yield header
    for blob in blobs:
        for start in range(0,len(blob),chunk_bytes):yield blob[start:start+chunk_bytes]

def decode(stream):
    it=iter(stream);header=next(it)
    if len(header)>CHUNK:raise ValueError('FAA metadata oversized')
    h=json.loads(header);sizes=h['sizes']
    if not isinstance(sizes,list) or len(sizes)>257 or any(type(s) is not int or s<0 for s in sizes) or sum(sizes)>MAX_TOTAL:raise ValueError('FAA transport budget exceeded')
    if len(h['sha256'])!=len(sizes):raise ValueError('FAA checksum count mismatch')
    blobs=[]
    for size,sha in zip(sizes,h['sha256']):
        result=bytearray()
        while len(result)<size:
            chunk=next(it)
            if not chunk or len(chunk)>CHUNK or len(result)+len(chunk)>size:raise ValueError('FAA invalid chunk boundary')
            result.extend(chunk)
        blob=bytes(result)
        if hashlib.sha256(blob).hexdigest()!=sha:raise ValueError('FAA transport checksum mismatch')
        blobs.append(blob)
    if next(it,None) is not None:raise ValueError('FAA trailing bytes')
    return h['meta'],blobs

class UploadCancelled(RuntimeError):pass

class BytePacer:
    """One-chunk burst followed by a monotonic byte budget; thread safe."""
    def __init__(self,mbps,*,clock=time.monotonic):
        if not 0<float(mbps)<=100000:raise ValueError('invalid FAA pacing rate')
        self.bytes_per_s=float(mbps)*1_000_000/8;self.clock=clock
        self.next_time=clock();self.lock=threading.Lock()
    def delay(self,size):
        with self.lock:
            now=self.clock();due=max(now,self.next_time)
            self.next_time=due+size/self.bytes_per_s
            return max(0.,due-now)

def wait_cancelable(delay,*,cancelled=None,sleep=time.sleep):
    remaining=max(0.,delay)
    while remaining>0:
        if cancelled is not None and cancelled():raise UploadCancelled('stale FAA upload cancelled')
        step=min(.1,remaining);sleep(step);remaining-=step
    if cancelled is not None and cancelled():raise UploadCancelled('stale FAA upload cancelled')

def paced_frames(frames,*,pacer=None,global_pacer=None,jitter_s=0.,cancelled=None,sleep=time.sleep):
    wait_cancelable(jitter_s,cancelled=cancelled,sleep=sleep)
    for index,frame in enumerate(frames):
        if cancelled is not None and cancelled():raise UploadCancelled('stale FAA upload cancelled')
        if index:
            if pacer is not None:wait_cancelable(pacer.delay(len(frame)),cancelled=cancelled,sleep=sleep)
            if global_pacer is not None:wait_cancelable(global_pacer.delay(len(frame)),cancelled=cancelled,sleep=sleep)
        yield frame

def node_jitter(metadata,maximum):
    identity=str(metadata.get('run_id',''))+':'+str(metadata.get('node_id',''))
    return float(maximum)*int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big')/(1<<64)

def resolve_token(*, dyn_enable=False, run_dir=None, run_object=None):
    from mesh.runtime.indexer_faa_authority import faa_legacy_token_refused
    faa_legacy_token_refused(dyn_enable=dyn_enable, run_dir=run_dir, run_object=run_object)
    path=os.environ.get('MESH_INDEXER_FAA_TOKEN_FILE','').strip()
    if not path:return os.environ.get('MESH_INDEXER_FAA_TOKEN','')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode & 0o077 or st.st_size>4096:
            raise ValueError('FAA token file must be private owned regular file')
        token=os.read(fd,4097).decode().strip()
        if not token or len(token)>4096:raise ValueError('invalid FAA token file')
        return token
    finally:os.close(fd)

class FAAClient:
    def __init__(self, endpoint, *, timeout_s=60., token=None, dyn_enable=False, run_dir=None, run_object=None):
        from mesh.runtime.indexer_faa_authority import faa_legacy_token_refused
        faa_legacy_token_refused(dyn_enable=dyn_enable, run_dir=run_dir, run_object=run_object)
        # This control client is also used by the Torch-free authority's
        # readiness/monitor process. Do not import trainer Backbone helpers.
        from mesh.runtime.backbone.tls import make_grpc_channel
        self.channel=make_grpc_channel(endpoint,options=[
            ('grpc.max_send_message_length',4<<20),('grpc.max_receive_message_length',4<<20),
            ('grpc.keepalive_time_ms',60000),('grpc.keepalive_timeout_ms',30000),
            ('grpc.keepalive_permit_without_calls',1),('grpc.initial_reconnect_backoff_ms',200),
            ('grpc.max_reconnect_backoff_ms',5000)])
        self.rpc=self.channel.stream_stream(METHOD,request_serializer=lambda x:x,response_deserializer=lambda x:x)
        self.timeout_s=float(timeout_s)
        self.token=resolve_token() if token is None else token
    def call(self,action,metadata,blobs=(),*,cancelled=None):
        meta=dict(metadata,action=action)
        md=(('x-mesh-faa-token',self.token),) if self.token else ()
        chunk=int(os.environ.get('MESH_INDEXER_FAA_CHUNK_BYTES','65536'))
        frames=encode(meta,blobs,chunk_bytes=chunk)
        timeout=self.timeout_s
        if metadata.get('object_id','indexer')=='router':
            frames=paced_frames(frames,cancelled=cancelled)
        elif action=='submit':
            # Uploads are never rate-capped ("bandwidth: target, never cap"; the 1.2 Mbps pacer stretched every
            # evidence upload). MESH_INDEXER_FAA_UPLOAD_MBPS stays pinned in the successor profile (its fingerprint)
            # but is inert. The per-node start jitter and per-frame cancellation remain.
            jitter=node_jitter(metadata,float(os.environ.get('MESH_INDEXER_FAA_JITTER_S','3')))
            frames=paced_frames(frames,jitter_s=jitter,cancelled=cancelled)
            timeout=max(timeout,float(os.environ.get('MESH_INDEXER_FAA_UPLOAD_TIMEOUT_S','90')))
        elif action=='status':
            timeout=(float(os.environ.get('MESH_INDEXER_FAA_DOWNLOAD_TIMEOUT_S','60')) if metadata.get('include_bundle',True) else min(timeout,10.))
        out,payload=decode(self.rpc(frames,timeout=timeout,metadata=md))
        if not out.get('ok'):raise RuntimeError('FAA '+str(out.get('error','rejected')))
        return out['result'],payload
    def close(self):self.channel.close()

def register(server, store, *, token, allow_insecure_local=None, dyn_enable=False, run_dir=None, run_object=None):
    from mesh.runtime.indexer_faa_authority import faa_legacy_token_refused
    faa_legacy_token_refused(dyn_enable=dyn_enable, run_dir=run_dir, run_object=run_object)
    import grpc
    from mesh.runtime.grpc.auth import is_loopback_endpoint
    if allow_insecure_local is None:
        allow_insecure_local=os.environ.get('MESH_INDEXER_FAA_ALLOW_INSECURE_LOCAL','0')=='1'
    if not token and not allow_insecure_local:raise ValueError('FAA authority requires MESH_INDEXER_FAA_TOKEN')
    downloads=threading.BoundedSemaphore(int(os.environ.get('MESH_INDEXER_FAA_DOWNLOAD_CONCURRENCY','16')))
    global_download=BytePacer(float(os.environ.get('MESH_INDEXER_FAA_DOWNLOAD_GLOBAL_MBPS','64')))
    def exchange(requests,context):
        received=dict(context.invocation_metadata()).get('x-mesh-faa-token','')
        if token:
            if not hmac.compare_digest(received,token):context.abort(grpc.StatusCode.UNAUTHENTICATED,'FAA credential rejected')
        elif not is_loopback_endpoint(context.peer()):
            context.abort(grpc.StatusCode.UNAUTHENTICATED,'FAA tokenless mode requires loopback peer')
        acquired=False
        try:
            meta,blobs=decode(requests)
            action=meta.pop('action')
            if action=='status' and meta.get('include_bundle',True) and meta.get('object_id','indexer')!='router':
                acquired=downloads.acquire(blocking=False)
                if not acquired:
                    yield from encode({'ok':False,'error':'download_busy'},[]);return
            selected=store[meta.get('object_id','indexer')] if isinstance(store,dict) else store
            result,out=selected.call(action,meta,blobs)
            frames=encode({'ok':True,'result':result},out,chunk_bytes=int(os.environ.get('MESH_INDEXER_FAA_CHUNK_BYTES','65536')))
            if action=='status' and out and meta.get('object_id','indexer')!='router':
                yield from paced_frames(frames,pacer=BytePacer(float(os.environ.get('MESH_INDEXER_FAA_DOWNLOAD_MBPS','4'))),global_pacer=global_download,cancelled=lambda:not context.is_active())
            else:yield from frames
        except UploadCancelled:return
        except (ValueError,KeyError,StopIteration,TypeError) as exc:
            yield from encode({'ok':False,'error':str(exc)[:400]},[])
        finally:
            if acquired:downloads.release()
    handler=grpc.stream_stream_rpc_method_handler(exchange,request_deserializer=lambda x:x,response_serializer=lambda x:x)
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('mesh.IndexerFAA',{'Exchange':handler}),))

def register_from_env(server, backbone_config, *, dyn_enable=False, run_dir=None, run_object=None):
    indexer_enabled=os.environ.get('MESH_INDEXER_FAA','0')=='1'
    router_enabled=os.environ.get('MESH_ROUTER_FAA','0')=='1'
    if not indexer_enabled and not router_enabled:return None
    from mesh.runtime.indexer_faa_authority import faa_legacy_token_refused
    faa_legacy_token_refused(dyn_enable=dyn_enable or bool(getattr(backbone_config, 'dyn_enable', False)),
                             run_dir=run_dir or getattr(backbone_config, 'dyn_run_dir', None),
                             run_object=run_object)
    from mesh.runtime.indexer_faa_store import FAAStore
    def ids(name):return [int(x) for x in os.environ[name].split(',') if x.strip()]
    path=os.environ.get('MESH_INDEXER_FAA_STORE','')
    if not path:raise ValueError('FAA requires explicit durable store path')
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    router_config=None
    if router_enabled:
        from mesh.runtime.router_faa import RouterFAAConfig
        defaults=RouterFAAConfig()
        fields={'lr':'LR','bias_lr':'BIAS_LR','wire':'WIRE',
            'min_nodes':'MIN_NODES','min_tokens':'MIN_TOKENS','window_s':'WINDOW_S',
            'max_evidence_age_steps':'MAX_EVIDENCE_AGE_STEPS','progress_alarm_s':'PROGRESS_ALARM_S',
            'quorum_fraction':'QUORUM_FRACTION','live_s':'LIVE_S'}
        router_config=RouterFAAConfig(lr_follows_schedule=os.environ.get('MESH_ROUTER_FAA_LR_FOLLOWS_SCHEDULE','1')=='1',
            **{name:type(getattr(defaults,name))(
            os.environ.get('MESH_ROUTER_FAA_'+suffix,getattr(defaults,name))) for name,suffix in fields.items()}).validate()
    store=FAAStore(path,object_id='indexer' if indexer_enabled else 'router',router_config=router_config,run_id=os.environ['MESH_INDEXER_FAA_RUN_ID'],generation=os.environ['MESH_INDEXER_FAA_GENERATION'],
        nodes=ids('MESH_INDEXER_FAA_NODES'),owners=ids('MESH_INDEXER_FAA_OWNERS'),
        updaters=ids('MESH_INDEXER_FAA_UPDATERS'),min_nodes=int(os.environ['MESH_INDEXER_FAA_MIN_NODES']),
        readers=[int(x) for x in os.environ.get('MESH_INDEXER_FAA_READERS','').split(',') if x.strip()],
        min_queries=int(os.environ['MESH_INDEXER_FAA_MIN_QUERIES']),window_s=float(os.environ.get('MESH_INDEXER_FAA_WINDOW_S','120')),
        cohort_policy=os.environ.get('MESH_INDEXER_FAA_COHORT_POLICY','quorum'),
        lease_s=float(os.environ.get('MESH_INDEXER_FAA_LEASE_S','120')),seed_node=int(os.environ.get('MESH_INDEXER_FAA_SEED_NODE','0')))
    register(server,store,token=resolve_token())
    return store
