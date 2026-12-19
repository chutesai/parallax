#!/usr/bin/env python3
"""Stage and supervise the launch start line; never launches a trainer.

The coordinator remains running to renew required-owner leases. Its durable phase
files make a restart idempotent. SSH is one bounded concurrent wave for 36 hosts;
lease renewal never waits on learner readiness after the initial full cohort ACK.

Owner loss (2026-09-07): once the release is sealed the supervision loop is
``ops/fleet/owner_failover.OwnerSupervisor``. With relay endpoints known (sealed
MESH_BACKBONE_CSRDA_RELAYS, or MESH_START_LINE_RELAYS) leases are assignment-aware
(schema 3): the required owner set follows the relay AssignmentStore, a dead owner's
block is fenced/retired on positive evidence and adopted automatically
(MESH_OWNER_LOSS_POLICY=failover, the default; ``hold`` keeps today's behavior of
holding the fleet until every original owner heartbeats), and the ``handoff`` action
performs a planned, cooperative ownership change through the same store. Without
relay endpoints the loop is byte-identical to the legacy owners-only supervision.
All flags are documented in ops/fleet/owner_failover.py; the runbook is
docs/ops/OWNER_FAILOVER_RUNBOOK.md. Ownership finality never waits for a training
checkpoint (assignment-finality certificates, mesh/runtime/assignment_finality.py)
and a hung-but-alive owner is fenced by the bounded no-progress policy; with
MESH_OWNER_STALL_STOP=1 the coordinator sends the ``STOP`` receiver verb (below)
to terminate exactly the fenced lineage.

Late join (2026-09-07): post-release, ``ops/fleet/join_admission.JoinAdmitter``
runs one pass per supervision tick -- joiner host rows under
``<launch>/joiners/`` (ops/fleet/join_node.py) receive the decided launch
documents and the lease, their join receipts are sealed into
``joiner_receipts.json`` and delivered fleet-wide; ``status.json`` carries
``fleet_step`` (max owner heartbeat step) and a ``joiners`` block. Without
joiner rows the loop is byte-identical to before.

Automatic-failover profile (R3, 2026-09-07, mesh/runtime/failover_profile.py):
``create`` reads the generator's sealed declarations -- every wrapper env's
MESH_START_LINE_LEASE_SCHEMA / MESH_FAILOVER_PROFILE, the per-wrapper
``standby`` flag, WRAPPERS.json['standby'] (cold hosts) and the services'
``lease_schema`` -- and REFUSES a mixed generation (some parties declaring a
lease schema and others not, two different schemas, or a schema other than 3).
When the boxes seal the profile the plan carries ``owner_loss`` (policy
failover, lease_schema 3, stall_stop), ``failover_profile`` (name + sha256),
``min_adopter_pool`` (``--min-adopter-pool``, default 2), ``required_capabilities``
and the standby declarations; ``release_document`` then refuses a launch whose
receipts do not attest the demanded capabilities or whose eligible adopter pool
is too small. A wrapper set without any declaration creates the legacy plan.

Pack producer (R5, ops/fleet/pack_producer.py): a plan whose services carry
a ``pack_producer`` block (sealed by release_bundle.emit_pack_producer into
START_LINE_SERVICES.json) is RELEASED only once every declared producer
verifies (deployed identity, supervised, endpoint answering, an initial
artifact of this generation); ``status.json`` shows ``service_blockers``
while it does not, and the deadline aborts the launch with the reason. The
join admitter's ``pack_gate`` then refuses NEW admissions while the pack is
stale / unavailable. Plans without the block are byte-identical to before.
"""
from __future__ import annotations

import argparse
import fcntl
import inspect
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mesh.runtime.start_line import (SCHEMA, atomic_json, digest, release_document,
                                     validate_plan, phase_document, owner_lease)
from mesh.runtime.boot_identity import boot_id


def remote(member, code, payload=None):
    target = member['ssh_target']
    match = re.fullmatch(r'([A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+)(?::([0-9]+))?', target)
    if not match:
        raise ValueError('Invalid roster SSH target')
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
               '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=1']
    if member.get('ssh_identity'):
        command += ['-i', str(Path(member['ssh_identity']).expanduser()), '-o', 'IdentitiesOnly=yes']
    command += ['-p', match[2] or '22', match[1], 'python3 -c ' + shlex.quote(code)]
    result = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True, timeout=12)
    if result.returncode:
        raise RuntimeError(f'SSH operation failed for {target}: exit {result.returncode}')
    return json.loads(result.stdout)


BOOT_ID_CODE = inspect.getsource(boot_id) + '\n'
WRITE = BOOT_ID_CODE + '''import json,sys,os,pathlib,secrets,time,fcntl
p=json.load(sys.stdin); d=pathlib.Path(p['directory']);d.mkdir(parents=True,exist_ok=True)
target=d/p['name']; value=p['value']
lock=open(d/'delivery.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX)
if p['name']=='owner_lease.json':
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('plan_sha256')!=value['plan_sha256']:raise RuntimeError('conflicting lease generation')
  if old.get('sequence',-1)>=value['sequence']:print(json.dumps({'written':True}));sys.exit(0)
 value=dict(value,_received_monotonic=time.monotonic(),_boot_id=boot_id())
elif p['name'] in ('owner_assignment.json','adopter_receipts.json'):
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('plan_sha256')!=value['plan_sha256']:raise RuntimeError('conflicting assignment generation')
  if int(old.get('sequence',-1))>int(value.get('sequence',-1)):print(json.dumps({'written':True}));sys.exit(0)
  if int(old.get('sequence',-1))==int(value.get('sequence',-1)) and old!=value:raise RuntimeError('conflicting assignment document at equal sequence')
elif p['name']=='joiner_receipts.json':
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('plan_sha256')!=value['plan_sha256']:raise RuntimeError('conflicting joiner receipts generation')
  if old.get('sequence',-1)>value['sequence']:print(json.dumps({'written':True}));sys.exit(0)
elif p['name']=='fleet_step.json':
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('plan_sha256')!=value['plan_sha256']:raise RuntimeError('conflicting fleet step generation')
  if int(old.get('sequence',-1))>=int(value.get('sequence',-1)):print(json.dumps({'written':True}));sys.exit(0)
elif p['name']=='amendments.json':
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('plan_sha256')!=value['plan_sha256']:raise RuntimeError('conflicting amendments generation')
  if int(old.get('sequence',-1))>int(value.get('sequence',-1)):print(json.dumps({'written':True}));sys.exit(0)
  if int(old.get('sequence',-1))==int(value.get('sequence',-1)) and old!=value:raise RuntimeError('conflicting amendments document at equal sequence')
elif p['name']=='join_host.json':
 if target.exists():
  old=json.loads(target.read_text())
  if old.get('node')==value.get('node') and old!=value and float(old.get('allocated_at',0))>float(value.get('allocated_at',0)):raise RuntimeError('stale join host row refused')
  if old.get('node')!=value.get('node'):
   keep=d/('join_host.json.replaced-n'+str(old.get('node')));keep.write_text(json.dumps(old))
elif target.exists() and json.loads(target.read_text()) != value:raise RuntimeError('refusing conflicting start-line file')
t=d/(p['name']+'.'+secrets.token_hex(8)+'.tmp')
with t.open('x') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())
os.replace(t,target)
fd=os.open(d,os.O_RDONLY);os.fsync(fd);os.close(fd)
print(json.dumps({'written':True}))
'''
READ = BOOT_ID_CODE + '''import json,sys,pathlib,os,time
p=json.load(sys.stdin);d=pathlib.Path(p['directory']);rows=[]
boot=boot_id()
for f in d.glob('heartbeat-r*.json'):
 try:
  r=json.loads(f.read_text());pid=r['pid']
  stat=pathlib.Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
  if stat[0]=='Z':continue
  incarnation=boot+':'+str(pid)+':'+stat[19]
  if r.get('incarnation')!=incarnation or r.get('boot_id')!=boot:continue
  if not 0<=time.monotonic()-r['heartbeat_monotonic']<10:continue
  rows.append(r)
 except (OSError,KeyError,ValueError):continue
print(json.dumps(rows))
'''

# STOP verb (R2, 2026-09-07): terminate exactly the trainer lineage rooted at
# (run, generation, node) -- every live /proc process whose environment carries
# the payload's C24_RUN_ID / MESH_FLEET_GENERATION / C24_NODE_ID -- SIGTERM first,
# SIGKILL after ``grace_s``. REFUSED unless the coordinator has already fenced or
# retired that node's slot: the request presents the coordinator's ``fenced``
# receipt (slot, node, retire_digest) and the receiver verifies it against the
# ``owner_assignment.json`` the coordinator itself delivered to this directory
# (a record retiring the slot with that digest and still mapping it to this
# node, or the ACTIVE adoption chained onto that retirement mapping the slot to
# ANOTHER node). Payload: {lineage, receipt, directory, grace_s, proc_root?}.
# Output: {refused: reason|null, targets, terminated, killed, slot, node}.
STOP = '''import json,sys,os,pathlib,time,signal
p=json.load(sys.stdin);want={k:str(v) for k,v in p['lineage'].items()};receipt=p.get('receipt') or {}
d=pathlib.Path(p['directory']);proc=pathlib.Path(p.get('proc_root','/proc'));grace=float(p.get('grace_s',20))
def refuse(r):print(json.dumps({'refused':r,'targets':[],'terminated':[],'killed':[]}));sys.exit(0)
try:doc=json.loads((d/'owner_assignment.json').read_text())
except (OSError,ValueError):refuse('assignment_not_delivered')
try:node=int(want['C24_NODE_ID']);slot=int(receipt['slot']);digest=str(receipt['retire_digest'])
except (KeyError,TypeError,ValueError):refuse('receipt_malformed')
if int(receipt.get('node',-1))!=node or not digest:refuse('receipt_malformed')
ok=False
for rec,dg in ((doc.get('pending'),doc.get('pending_digest')),(doc.get('active'),doc.get('assignment_digest'))):
 if not isinstance(rec,dict) or not dg:continue
 holder=int(rec.get('checkpoint_slot_to_node',{}).get(str(slot),-1));retired=slot in [int(s) for s in rec.get('retired_slots',[])]
 if dg==digest and retired and holder==node:ok=True
 if rec.get('prev_digest')==digest and holder!=node and not retired:ok=True
if not ok:refuse('fence_not_delivered')
me=os.getpid()
def lineage():
 alive=[]
 for q in proc.glob('[0-9]*'):
  try:raw=(q/'environ').read_bytes();stat=(q/'stat').read_text().rsplit(')',1)[1].split()
  except OSError:continue
  if stat[0]=='Z':continue
  env=dict(e.split('=',1) for e in raw.decode('utf-8','replace').split('\\0') if '=' in e)
  if all(env.get(k)==v for k,v in want.items()):alive.append(int(q.name))
 return sorted(x for x in alive if x!=me and x>1)
def live(pid):
 try:os.kill(pid,0)
 except OSError:return False
 try:return (proc/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except OSError:return False
targets=[pid for pid in lineage() if live(pid)]
for pid in targets:
 try:os.kill(pid,signal.SIGTERM)
 except OSError:pass
deadline=time.monotonic()+grace
while time.monotonic()<deadline and any(live(x) for x in targets):time.sleep(0.2)
terminated=[];killed=[]
for pid in targets:
 if live(pid):
  try:os.kill(pid,signal.SIGKILL);killed.append(pid)
  except OSError:terminated.append(pid)
 else:terminated.append(pid)
print(json.dumps({'refused':None,'targets':targets,'terminated':terminated,'killed':killed,'slot':slot,'node':node}))
'''


# D3' prepare acknowledgement from a trunk HOME service (ops/a1/run_syncer_home.publish_roster_ack):
# the home publishes a presence row (``heartbeat-rhome.json``) in its start-line directory under the
# exact liveness contract of the frozen READ program above, so it is read through the existing
# restricted transport and a dead home acknowledges nothing.
ROSTER_ACK_SCHEMA = 'joiner_roster_ack:1'


class JoinerRowCache:
    """The join admitter's LAST presence rows of its joiner hosts, for the supervisor
    (``build_supervisor(collect_joiners=...)``): ``read`` wraps the admitter's
    ``read_hosts`` (it runs on the admitter's worker), ``rows(plan)`` hands the
    supervisor a flat list without an SSH round trip on the lease tick. Rows older
    than ``max_age_s`` (the admitter stalled) are dropped: a joiner is then absent,
    never present on a stale read."""

    def __init__(self, read_hosts, *, max_age_s=45.0, clock=time.monotonic):
        self._read_hosts = read_hosts
        self.max_age_s = float(max_age_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._rows, self._at = [], None

    def read(self, hosts):
        rows_by_node, errors = self._read_hosts(hosts)
        flat = [dict(r) for rows in (rows_by_node or {}).values() for r in (rows or ())]
        with self._lock:
            self._rows, self._at = flat, self._clock()
        return rows_by_node, errors

    def rows(self, plan=None):
        with self._lock:
            if self._at is None or self._clock() - self._at > self.max_age_s:
                return []
            return list(self._rows)


def relay_joiner_ack(record, row):
    """'' when a relay's ``identity_fence:1`` record (mesh/runtime/backbone/server.py
    ``_identity_fence_heads``: exactly what Register and the lane fences refuse) shows
    the joiner's composer block CLEAN on that relay -- no composer retired (a
    cooperative verdict is evidence, not a retirement), none fenced, the node not
    fenced, no composer registered under ANOTHER node id; else the reason."""
    if not isinstance(record, dict) or record.get('schema') != 'identity_fence:1':
        return 'no identity_fence:1 record'
    node, base, ranks = int(row['node']), int(row['composer_base']), int(row['ranks'])
    cids = {str(c) for c in range(base, base + ranks)}
    if cids & set(record.get('retired') or {}):
        return 'composer retired'
    if {int(c) for c in cids} & {int(c) for c in record.get('fenced_composers') or ()}:
        return 'composer fenced'
    if node in {int(n) for n in record.get('fenced_nodes') or ()}:
        return 'node fenced'
    registered = record.get('registered') or {}
    if any(int(registered[c]) != node for c in cids if c in registered):
        return 'composer registered by another node'
    return ''


class RosterAckCollector:
    """D3' ``collect_roster_acks(plan) -> {service: {node: joiner_row_digest}}`` for the
    coordinator's joiner-adopter gate (ops/fleet/owner_failover._joiner_acknowledged).

    * a trunk HOME (``plan['services']``) acknowledges the rows its OWN validated lease
      carried and that its roster can make owners (run_syncer_home.publish_roster_ack): its
      live presence row in its start-line directory (the frozen READ program's liveness
      rule), accepted only for THIS plan;
    * a RELAY (the sealed relay endpoints) acknowledges a row when its live identity view
      (``identity_fence:``) shows the joiner's block clean (``relay_joiner_ack``); the
      relay's spare homing is sealed (mailbox_homes spare rule), not per joiner.

    Refreshed on a daemon worker every ``refresh_s`` (started on first use: zero cost
    until a joiner is a candidate), so the lease tick never waits on SSH/gRPC; an
    unreachable party simply acknowledges nothing (the joiner stays ineligible). A
    snapshot older than ``max_age_s`` is no acknowledgement at all, so a home that
    withdraws its row stops counting within refresh + READ liveness (10 s) + that bound."""

    def __init__(self, plan, *, rows_fn, relays=(), run_id='', read_service=None, relay_heads=None,
                 refresh_s=10.0, max_age_s=30.0, clock=time.monotonic):
        self.plan = plan
        self.rows_fn = rows_fn
        self.relays = list(relays)
        self.run_id = str(run_id)
        self.read_service = read_service or (lambda member: remote(member, READ, {'directory': member['directory']}))
        self.relay_heads = relay_heads or _relay_identity_fence
        self.refresh_s = float(refresh_s)
        self.max_age_s = float(max_age_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._acks, self._at = {}, None
        self._thread = None
        self.errors = {}

    def __call__(self, plan=None):
        self._ensure_worker()
        with self._lock:
            if self._at is None or self._clock() - self._at > self.max_age_s:
                return {}
            return {k: dict(v) for k, v in self._acks.items()}

    def _ensure_worker(self):
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._loop, daemon=True, name='roster-acks')
        self._thread.start()

    def _loop(self):
        while True:
            try:
                self.refresh()
            except Exception as exc:  # noqa: BLE001 - an ack pass never kills the worker
                self.errors = {'refresh': f'{type(exc).__name__}: {exc}'[:200]}
            time.sleep(self.refresh_s)

    def refresh(self):
        with self._refresh_lock:      # one pass at a time: an older pass never overwrites a newer snapshot
            return self._refresh()

    def confirm(self, plan=None):
        """A synchronous, FRESH collection (the supervisor calls it once, right before it
        names a joiner adopter): the snapshot the gate then reads is at most this old."""
        return self.refresh()

    def _refresh(self):
        from mesh.runtime.start_line import joiner_row_digest
        rows = list(self.rows_fn() or ())
        acks, errors = {}, {}
        plan_sha = digest(self.plan)
        for name, member in sorted((self.plan.get('services') or {}).items()):
            try:
                rows_read = list(self.read_service(member) or ())
            except Exception as exc:  # noqa: BLE001 - unreachable: no ack
                errors[str(name)] = str(exc)[:160]
                continue
            docs = [r for r in rows_read if isinstance(r, dict) and r.get('schema') == ROSTER_ACK_SCHEMA
                    and r.get('plan_sha256') == plan_sha and isinstance(r.get('rows'), dict)]
            if len(docs) == 1:          # exactly one live home process speaks for the service
                acks[str(name)] = {str(k): str(v) for k, v in docs[0]['rows'].items()}
        if rows and self.relays:
            for relay in self.relays:
                try:
                    record = self.relay_heads(relay, self.run_id)
                except Exception as exc:  # noqa: BLE001 - unreachable: no ack
                    errors[str(relay)] = str(exc)[:160]
                    continue
                acks[str(relay)] = {str(int(r['node'])): joiner_row_digest(r) for r in rows
                                    if relay_joiner_ack(record, r) == ''}
        with self._lock:
            self._acks, self._at, self.errors = acks, self._clock(), errors
        return acks


def _relay_identity_fence(relay, run_id, *, timeout_s=10.0):
    import grpc
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import backbone_pb2_grpc as pbg
    with grpc.insecure_channel(relay) as channel:
        state = pbg.BackboneStub(channel).GetPromotionHeads(
            pb.PromotionHeadQuery(run_id=str(run_id), keys=['identity_fence:']), timeout=timeout_s)
    for item in state.items:
        if item.key == 'identity_fence:':
            return json.loads(item.record_json)
    return None


def each(plan, function, *, services=False, owners_only=False, standby=False, standby_only=False):
    members = dict(plan['members'])
    if owners_only:
        members = {n: m for n, m in members.items() if m['role'] == 'owner'}
    if standby_only:
        members = {}
    if standby or standby_only:
        # Declared cold standby hosts (plan['standby']): adoption targets that
        # were never startup participants; they receive deliveries and are
        # polled for adopter presence only.
        members.update({n: m for n, m in (plan.get('standby') or {}).items()})
    if services:
        members.update({'service:' + n: m for n, m in plan.get('services', {}).items()})
    with ThreadPoolExecutor(max_workers=min(64, max(1, len(members)))) as pool:
        futures = {node: pool.submit(function, node, member) for node, member in members.items()}
        results, errors = {}, {}
        for node, future in futures.items():
            try:
                results[node] = future.result()
            except Exception as error:
                errors[node] = str(error)
        return results, errors


def put(plan, name, value):
    return each(plan, lambda node, member: remote(member, WRITE, {
        'directory': member['directory'], 'name': name, 'value': value}), services=True, standby=True)


def collect_standby(plan):
    """Presence rows from declared cold standby hosts only (adopter receipts)."""
    observed, errors = each(plan, lambda node, member: remote(member, READ, {
        'directory': member['directory']}), standby_only=True)
    receipts = []
    for node, rows in observed.items():
        if any(r.get('node') != int(node) for r in rows):
            raise RuntimeError(f'Wrong node identity in receipts from standby {node}')
        receipts.extend(rows)
    return receipts, errors


def put_joiners(name, value, hosts):
    """Deliver one document to joiner hosts only (the admitter's lane; never on
    the owners' lease path)."""
    if not hosts:
        return {}
    with ThreadPoolExecutor(max_workers=min(64, len(hosts))) as pool:
        futures = {node: pool.submit(remote, member, WRITE, {
            'directory': member['directory'], 'name': name, 'value': value}) for node, member in hosts.items()}
        errors = {}
        for node, future in futures.items():
            try:
                future.result()
            except Exception as error:
                errors[str(node)] = str(error)
        return errors


def collect_joiners(hosts):
    """Presence rows from joiner hosts: {node: rows}, {node: error}."""
    rows, errors = {}, {}
    if not hosts:
        return rows, errors
    with ThreadPoolExecutor(max_workers=min(64, len(hosts))) as pool:
        futures = {node: pool.submit(remote, member, READ, {'directory': member['directory']})
                   for node, member in hosts.items()}
        for node, future in futures.items():
            try:
                observed = future.result()
            except Exception as error:
                errors[str(node)] = str(error)
                continue
            if any(r.get('node') != int(node) for r in observed):
                errors[str(node)] = 'Wrong node identity in join receipts'
                continue
            rows[str(node)] = observed
    return rows, errors


def _sealed_spare_ids(wrappers, spare_ids, members):
    """The plan's sealed spare ids: explicit, else release_bundle's topology rule. Refuses a
    spare id that is a launch member or a cold standby host (it could never be a FRESH identity)."""
    if spare_ids is None:
        from ops.a1.release_bundle import spare_node_ids
        spare_ids = spare_node_ids(Path('/nonexistent-release-dir'), wrappers)   # no roster.json: topology rule
    ids = sorted({int(n) for n in spare_ids})
    taken = set(members) | {str(int(n)) for n in (wrappers.get('standby') or {})}
    clash = [n for n in ids if str(n) in taken or n < 0]
    if clash:
        raise ValueError(f'sealed spare ids {clash} collide with launch members / cold standby hosts')
    return ids


def _check_owner_wave(members):
    """I8: a box sealing MESH_PROMOTION_REQUIRE_OWNER_CAPACITY=1 refuses adoption unless it can prove an
    owner-wave capacity; the wave must be ONE positive MESH_CHECKPOINT_OWNER_WAVE_BYTES on every box
    (ops/fleet/checkpoint_budget.owner_wave_bytes via the generator's --checkpoint-budget)."""
    from ops.fleet.checkpoint_budget import OWNER_WAVE_KEY
    envs = {n: m['required_env'] for n, m in members.items()}
    if not any(e.get('MESH_PROMOTION_REQUIRE_OWNER_CAPACITY') == '1' for e in envs.values()):
        return
    values = {n: str(e.get(OWNER_WAVE_KEY, '')) for n, e in envs.items()}
    bad = sorted((n for n, v in values.items() if not v.isdigit() or int(v) <= 0), key=int)
    if bad or len(set(values.values())) != 1:
        raise ValueError(f'{OWNER_WAVE_KEY} must be one positive value on every box (generate with '
                         f'--checkpoint-budget); missing on {bad[:12]}, values {sorted(set(values.values()))[:4]}')
    wave = int(next(iter(values.values())))
    initial = [int(str(members[n]['required_env'].get('MESH_CHECKPOINT_INITIAL_WAVE_BYTES', '0') or 0))
               for n in members if members[n]['role'] == 'owner']
    if initial and wave < max(initial):
        raise ValueError(f'{OWNER_WAVE_KEY}={wave} is below the largest owner MESH_CHECKPOINT_INITIAL_WAVE_BYTES '
                         f'{max(initial)}: an adopter would prove capacity for less than an owner wave')


def create(wrappers, *, now, services=None, min_adopter_pool=None, ranks=8,
           start_line_root='/opt/parallax/start_line', graphs_required=True,
           not_before_s=1200, deadline_s=3600, spare_ids=None):
    """Seal the launch plan from the generator's WRAPPERS.json (module
    docstring: the automatic-failover profile and lease-schema coherence are
    derived from the sealed declarations; ``min_adopter_pool`` overrides the
    profile default only under the profile).

    ``ranks``, ``start_line_root`` (``{node}`` expands to the member's node
    id), ``graphs_required`` and the launch window (``not_before_s`` /
    ``deadline_s`` after ``now``; 60 min since start024r: a cold 8-GPU box needs 13-30 min
    from dispatch to ``start_line=ready``) exist for the CPU qualification soak
    (ops/qual/soak_fleet.py): the same plan schema over local directories,
    two gloo ranks per box and no CUDA graph capture
    (``plan['graphs_required'] = False`` is sealed into the plan digest, see
    mesh/runtime/start_line.graphs_required). The defaults are the
    production contract, byte-identical to before.

    ``spare_ids`` (D3' join-world ownership): the release's SEALED spare node ids
    (ops/a1/release_bundle.spare_node_ids; ``main`` reads them from the release's
    roster.json). Under the automatic-failover profile the plan seals them as
    ``plan['spare_ids']`` (under plan_sha256): only an admitted joiner on one of these
    ids may ever own a block. None derives them from the wrappers' topology
    (``spare_slots`` ids after the highest member id, as the generator does).
    """
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    from mesh.runtime import failover_profile as fp
    members, source, launch, resume = {}, set(), set(), set()
    runtimes = {}
    for row in wrappers['wrappers'].values():
        env = row['env']
        directory = env.get('MESH_START_LINE_DIR', '')
        root = str(start_line_root).rstrip('/').replace('{node}', str(int(row['node_id'])))
        if not re.fullmatch(re.escape(root) + r'/[A-Za-z0-9_-]{16,80}', directory):
            raise ValueError('Generate wrappers with --start-line-id first')
        launch.add(directory.rsplit('/', 1)[1])
        source.add(env['MESH_START_LINE_SOURCE_SHA256'])
        resume.add(int(env.get('MESH_START_LINE_RESUME_STEP', '0')))
        members[str(row['node_id'])] = {
            'role': row['role'], 'ranks': int(ranks), 'ssh_target': row['ssh_target'],
            'directory': directory, 'required_env': env,
            **({'ssh_identity': row['ssh_identity']} if row.get('ssh_identity') else {}),
            **({'standby': True} if row.get('standby') else {}),
        }
        if row.get('standby') and row['role'] != 'learner':
            raise ValueError(f"node {row['node_id']}: only a learner can be a standby adopter")
        runtimes[digest(row.get('runtime', {}))] = row.get('runtime', {})
    if len(source) != 1 or len(launch) != 1 or len(resume) != 1:
        raise ValueError('Wrapper launch identities disagree')
    if len(members) != len(wrappers['topology']['composer_map']):
        raise ValueError('Cannot create a start line from --stage2 subset wrappers')
    if len(runtimes) != 1:
        raise ValueError('start-line fleet runtime must be uniform')
    launch_id = launch.pop()
    plan = {
        'schema': SCHEMA, 'launch_id': launch_id, 'run_id': wrappers['run_id'],
        'generation': wrappers['generation'], 'source_sha256': source.pop(),
        'warmup_steps': 2, 'resume_step': resume.pop(), 'opened_at': now, 'ready_deadline': now + float(not_before_s),
        'not_before': now + float(not_before_s), 'deadline': now + float(deadline_s),
        'participant_timeout_s': 2400, 'owner_lease_s': 90,
        'required_runtime': next(iter(runtimes.values())),
        'members': members, 'services': services or {},
        **({} if graphs_required else {'graphs_required': False}),
    }
    # ---- one coherent lease/wire/config generation (module docstring) ----
    schema = fp.check_lease_schema_coherence({n: m['required_env'] for n, m in members.items()},
                                             services or {}, expected=fp.LEASE_SCHEMA)
    profiles = {m['required_env'].get('MESH_FAILOVER_PROFILE') for m in members.values()}
    if len(profiles) > 1:
        raise ValueError('mixed failover profile generation: boxes declare ' + ', '.join(sorted(map(str, profiles))))
    profile = profiles.pop()
    if profile and profile != fp.PROFILE:
        raise ValueError(f'unknown failover profile {profile!r} (this coordinator seals {fp.PROFILE!r})')
    if profile:
        for node, member in members.items():
            wrong = fp.box_env(member['required_env'])
            if wrong:
                raise ValueError(f'node {node} does not seal the failover profile: ' + json.dumps(wrong, sort_keys=True))
        declared = wrappers.get('failover_profile') or {}
        if declared and declared.get('sha256') != fp.fingerprint():
            raise ValueError('WRAPPERS.json failover profile digest disagrees with this coordinator')
        for name, service in (services or {}).items():
            if service.get('failover_profile_sha256') not in (None, fp.fingerprint()):
                raise ValueError(f'service {name} declares another failover profile digest')
        # schema-3 leases need the relay assignment authority: the sealed relay
        # pin is what makes the coordinator assignment-aware (owner_failover.py)
        from ops.fleet.owner_failover import relays_from_members
        if not relays_from_members(plan):
            raise ValueError('automatic-failover profile sealed but no member seals MESH_BACKBONE_CSRDA_RELAYS '
                             '(the coordinator would fall back to schema-2 leases)')
        plan['owner_loss'] = dict(fp.PLAN['owner_loss'])
        plan['failover_profile'] = {'profile': fp.PROFILE, 'sha256': fp.fingerprint(),
                                    'retired_launch_args_sha256': fp.retired_args_digest(declared['retired_launch_args'])
                                    if declared.get('retired_launch_args') else ''}
        plan['min_adopter_pool'] = int(fp.PLAN['min_adopter_pool'] if min_adopter_pool is None else min_adopter_pool)
        if plan['min_adopter_pool'] < 1:
            raise ValueError('min_adopter_pool must be >= 1 for an automatic-failover launch')
        plan['required_capabilities'] = json.loads(json.dumps(fp.PLAN['required_capabilities']))
        plan['spare_ids'] = _sealed_spare_ids(wrappers, spare_ids, members)
        _check_owner_wave(members)
    elif schema is not None:
        plan['owner_loss'] = {'lease_schema': int(schema)}
    elif min_adopter_pool is not None:
        raise ValueError('--min-adopter-pool needs wrappers that seal the failover profile')
    # ---- declared cold standby hosts (WRAPPERS.json['standby']) ----
    standby = {}
    for node, host in (wrappers.get('standby') or {}).items():
        if str(int(node)) != str(node) or str(node) in members:
            raise ValueError(f'cold standby host {node} is invalid or duplicates a launch member')
        if not host.get('ssh_target'):
            raise ValueError(f'cold standby host {node} has no ssh target')
        standby[str(node)] = {
            'role': 'learner', 'ranks': int(host.get('ranks', 8)), 'ssh_target': host['ssh_target'],
            'directory': '/opt/parallax/start_line/' + launch_id, 'name': host.get('name', ''),
            'cold': True, 'standby': True,
            **({'ssh_identity': host['ssh_identity']} if host.get('ssh_identity') else {}),
        }
    if standby:
        plan['standby'] = standby
    # ---- sealed multi-phase schedule (WP C -> WP F consumers) ----
    # The generator records the authority-facing phase table (mesh/data/phase_table, WRAPPERS.json['phase_table']);
    # the plan carries it so phase-aware joiners / adopters / the box preflight render and verify the CURRENT
    # phase from the sealed table (ops/fleet/join_node.py --phase, ops/fleet/launch_preflight.py). A release
    # without one (every launch before the table) seals nothing here: the plan is byte-identical to before.
    if wrappers.get('phase_table') is not None:
        from mesh.data.phase_table import PhaseTable, PhaseTableError
        try:
            table = PhaseTable.from_payload(wrappers['phase_table'])
        except PhaseTableError as exc:
            raise ValueError(f'WRAPPERS.json phase_table is malformed: {exc}') from exc
        if table.generation != plan['generation'] or table.run_id != plan['run_id']:
            raise ValueError('WRAPPERS.json phase_table names another generation / run id than the wrappers')
        first = table.first()
        for node, member in members.items():
            env = member['required_env']
            declared = env.get('MESH_PHASE_ID')
            if declared is not None and declared != first.phase_id:
                raise ValueError(f'node {node} seals MESH_PHASE_ID={declared!r} but the table starts in {first.phase_id!r}')
        plan['phase_table'] = json.loads(json.dumps(table.to_payload(), sort_keys=True))
    return validate_plan(plan)


def runtime_contract(document, node_ids):
    """One compiled-runtime contract; metadata version aliases are provenance."""
    if 'runtime' in document:
        runtime = document['runtime']
        if document.get('runtime_sha256') != digest(runtime):
            raise ValueError('fleet runtime manifest digest mismatch')
    else:
        # Read old node-keyed documents only when every declared build agrees.
        values = [document.get(str(n), {}) for n in node_ids]
        if not values or any(value != values[0] for value in values):
            raise ValueError('start-line fleet runtime must be uniform')
        runtime = values[0]
    fields = ('torch', 'torch_cuda', 'torch_git_version', 'torch_binary_sha256',
              'triton', 'nvidia-cutlass-dsl', 'quack-kernels')
    if not isinstance(runtime, dict) or any(not isinstance(runtime.get(p), str) or not runtime[p] for p in fields):
        raise ValueError('missing compiled-runtime identity in fleet manifest')
    if len(runtime['torch_binary_sha256']) != 64 or any(c not in '0123456789abcdef' for c in runtime['torch_binary_sha256']):
        raise ValueError('invalid Torch binary identity')
    return {p: runtime[p] for p in fields}


def collect(plan, *, owners_only=False, reused=None):
    """Presence rows from every member (owners only when asked).

    Identity-aware sweep (2026-09-12): a member directory holding heartbeats of
    ANOTHER node id never fails the whole sweep any more (one misconfigured or
    re-purposed box used to raise ``Wrong node identity`` and skip the tick for
    every member). The foreign rows are dropped; the member counts as absent.
    ``reused`` = ``{member node: joiner node}`` (mesh/runtime/join_admission
    .reused_member_dirs): a departed member whose box came back under a NEW
    node id through the join door shares the launch directory with the joiner
    -- its rows carry the joiner's identity and are dropped silently. Any other
    foreign identity is reported in ``errors[node]`` (blocks a release like an
    unreachable host; post-release the member is simply not present)."""
    reused = {int(k): int(v) for k, v in (reused or {}).items()}
    observed, errors = each(plan, lambda node, member: remote(member, READ, {
        'directory': member['directory']}), owners_only=owners_only)
    receipts = []
    for node, rows in observed.items():
        mine = [r for r in rows if r.get('node') == int(node)]
        foreign = sorted({r.get('node') for r in rows if r.get('node') != int(node)}, key=str)
        unexpected = [n for n in foreign if reused.get(int(node)) != n]
        if unexpected:
            errors[node] = f'Wrong node identity in receipts from {node}: foreign nodes {unexpected}'
        receipts.extend(mine)
    return receipts, errors


def acknowledged(plan, release, rows, phase, *, owners_only=False):
    expected = {k: v for k, v in release['receipts'].items()
                if not owners_only or plan['members'][k.split(':')[0]]['role'] == 'owner'}
    actual = {}
    for r in rows:
        key = f"{r['node']}:{r['rank']}"
        if key not in expected:
            continue
        if key in actual:
            return False
        if (r.get('plan_sha256') != digest(plan) or r.get('receipt_id') != expected[key]
                or r.get('release_sha256') != digest(release) or r.get('phase') != phase):
            return False
        actual[key] = r['receipt_id']
    return actual == expected


def durable_decision(output, name, value):
    path = output / name
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError('conflicting durable launch decision: ' + name)
    else:
        atomic_json(path, value)


def _release_config_sha256(output):
    """The sealed release's config identity when the launch directory carries a
    RELEASE_MANIFEST.json (or names its release via release.path); None = not
    checked (the source identity from the plan still is)."""
    for candidate in (Path(output) / 'RELEASE_MANIFEST.json', Path(output) / 'release' / 'RELEASE_MANIFEST.json'):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text()).get('config_sha256')
            except (OSError, ValueError):
                return None
    pointer = Path(output) / 'release.path'
    if pointer.exists():
        try:
            return json.loads((Path(pointer.read_text().strip()) / 'RELEASE_MANIFEST.json').read_text()).get('config_sha256')
        except (OSError, ValueError):
            return None
    return None


def learner_presence(supervisor, rows, status):
    """Observability only, over the owner's already freshness-filtered sweep.

    Keep learner progress separate from failover evidence and lease state. Use
    the owner's stall duration and fleet-advance threshold, including bounded
    intentional holds; receipt changes start a new observation window.
    """
    import statistics
    now = float(status.get('checked_at', supervisor.clock.time()))
    path = supervisor.output / 'learner_progress.json'
    try:
        previous = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        previous = {}  # restart the observation window if telemetry was lost
    progress, missing, stalled = {}, [], []
    owners = set(status.get('required_owners', ()))
    for key, member in supervisor.plan['members'].items():
        node = int(key)
        if member['role'] != 'learner' or node in owners:
            continue
        expected = supervisor._release_receipts(node)
        if not expected or not supervisor._node_present(rows, node, expected):
            missing.append(node)
            continue
        own = supervisor._node_rows(rows, node)
        steps = [int(r['completed_step']) for r in own if r.get('completed_step') is not None]
        fleet = [int(r['completed_step']) for r in rows if r.get('node') != node
                 and r.get('completed_step') is not None and r.get('plan_sha256') == digest(supervisor.plan)]
        step = min(steps) if steps else None
        median = int(statistics.median(fleet)) if fleet else None
        prior = previous.get(key, {})
        changed = (prior.get('receipts') != expected or prior.get('step') != step)
        record = dict(receipts=expected, step=step,
                      changed_at=now if changed else prior.get('changed_at', now),
                      fleet_at_change=median if changed else prior.get('fleet_at_change'))
        if record['fleet_at_change'] is None:
            record['fleet_at_change'] = median
        hold = supervisor._hold_signal(rows, node)
        if hold is not None:
            first = now if changed else prior.get('hold_first_seen_at', now)
            record['hold_first_seen_at'] = first
            if now - first < supervisor.cfg.hold_max_s and hold['age_s'] < supervisor.cfg.hold_max_s:
                record['changed_at'] = now
                record['fleet_at_change'] = median
        progress[key] = record
        if (step is not None and median is not None and record['fleet_at_change'] is not None
                and now - record['changed_at'] >= supervisor.cfg.stall_after_s
                and median - record['fleet_at_change'] >= supervisor.cfg.stall_steps):
            stalled.append(node)
    atomic_json(path, progress)
    return {'learners_missing': sorted(missing), 'learners_stalled': sorted(stalled)}


def coordinate(plan, output, *, supervise=True):
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "coordinator.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another coordinator owns this launch directory") from exc
        return _coordinate(plan, output, supervise=supervise)


def _coordinate(plan, output, *, supervise=True):
    """Resume the exact durable decision; never abort after an arm was recorded.

    supervise=False exists only for bounded qualification. Production supervisors
    must remain alive (or restart within the owner lease duration).
    """
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    output = Path(output)
    release_path = output / 'release.json'
    if (output / 'abort.json').exists():
        raise RuntimeError('launch already aborted; use a fresh launch identity')
    from ops.fleet.pack_producer import pack_gate_for, verify_plan_services
    expected_config_sha256 = _release_config_sha256(output)
    while not release_path.exists():
        rows, errors = collect(plan)
        now = time.time()
        snapshot = {'checked_at': now, 'receipt_count': len(rows), 'errors': errors}
        blockers = verify_plan_services(plan, now=now, expected_config_sha256=expected_config_sha256)
        if blockers:
            snapshot['service_blockers'] = blockers
        atomic_json(output / 'status.json', snapshot)
        print(json.dumps(snapshot), flush=True)
        if now >= plan['not_before']:
            try:
                if blockers:
                    if now > plan['deadline']:
                        raise ValueError('pack producer service not verified: ' + json.dumps(blockers, sort_keys=True))
                    time.sleep(5)
                    continue
                release = release_document(plan, rows, now=now)
            except ValueError as error:
                abort = {'plan_sha256': digest(plan), 'reason': str(error)}
                durable_decision(output, 'abort.json', abort)
                put(plan, 'abort.json', abort)
                raise
            durable_decision(output, 'release.json', release)
        else:
            time.sleep(min(5, max(0, plan['not_before'] - now)))
    release = json.loads(release_path.read_text())
    if release.get('plan_sha256') != digest(plan):
        raise RuntimeError('saved release belongs to another plan')
    # Each phase is replayable after coordinator failure. Continuing ranks retain
    # the immutable receipt; a restarted rank can never satisfy the old decision.
    for filename, value, required_phase in (
            ('release.json', release, 'armed'),
            ('commit.json', phase_document(release, 'commit'), 'committed'),
            ('run.json', phase_document(release, 'run'), 'running')):
        # A later durable phase implies earlier ACKs succeeded. Re-deliver each
        # prior phase, but do not demand ranks regress their current phase.
        next_name = {'release.json': 'commit.json', 'commit.json': 'run.json'}.get(filename)
        durable_decision(output, filename, value)
        if (output / 'owner_lease.json').exists() or (next_name and (output / next_name).exists()):
            put(plan, filename, value)
            continue
        while True:
            _, errors = put(plan, filename, value)
            rows, read_errors = collect(plan)
            if not errors and not read_errors and acknowledged(plan, release, rows, required_phase):
                break
            if time.time() > plan['deadline'] and not (output / 'owner_lease.json').exists():
                raise TimeoutError('launch phase incomplete; no owner lease issued: ' + filename)
            time.sleep(2)
    lease_path = output / 'owner_lease.json'
    sequence = json.loads(lease_path.read_text())['sequence'] if lease_path.exists() else 0
    # Supervision: assignment-aware leases + owner failover/handoff (module
    # docstring). The transports are looked up at call time so drills can
    # substitute them; without relay endpoints the loop is the legacy one.
    from ops.fleet.owner_failover import build_supervisor
    # Late join admission (module docstring): joiner host rows under
    # <launch>/joiners/ are delivered to, polled and sealed by the admitter --
    # on its own worker while supervising, so joiner SSH never delays the
    # owners' lease; synchronously in bounded qualification mode.
    from ops.fleet.join_admission import JoinAdmitter
    joiner_rows = JoinerRowCache(collect_joiners)
    admitter = JoinAdmitter(plan, output, read_hosts=joiner_rows.read, put_hosts=put_joiners,
                            put_all=lambda name, value: put(plan, name, value)[1],
                            pack_gate=pack_gate_for(plan))

    def collect_members(plan_, **kw):
        # Same box, new node id (2026-09-12): a VALIDATED joiner row declaring /
        # implying that it replaced a plan member frees that member's directory
        # for the joiner's identity in the member sweep (module docstring of
        # collect). The admitter's last accepted map is the only source (Review
        # round 1 #4: admission and collection use one validated mapping).
        return collect(plan_, reused=dict(admitter.reused), **kw)
    # D3' join-world ownership (plan seals spare_ids): the admitter's cached joiner rows and
    # the homes'/relays' roster acknowledgements feed the joiner-adopter gate
    from mesh.runtime.start_line import joiner_ownership_enabled, joiner_roster_rows
    holder = {}
    acks = RosterAckCollector(plan, rows_fn=lambda: joiner_roster_rows(plan, holder['s']._joiner_document()))
    ownership = joiner_ownership_enabled(plan)
    supervisor = build_supervisor(
        plan, release, output, sequence=sequence,
        collect=collect_members, put=lambda *a: put(*a),
        remote=lambda *a: remote(*a), collect_standby=lambda plan_: collect_standby(plan_),
        collect_joiners=joiner_rows.rows if ownership else None,
        collect_roster_acks=acks if ownership else None)
    holder['s'] = supervisor
    # the SAME relay endpoints / run id the gate's default ack-service list names (FailoverConfig)
    acks.relays = [str(r) for r in (getattr(supervisor.cfg, 'relays', None) or ())]
    acks.run_id = str(getattr(supervisor.cfg, 'run_id', '') or '')
    while True:
        status = supervisor.tick()
        if (status or {}).get('phase') == 'complete':
            # A verified terminal model is an end-of-run decision. Do not
            # admit joiners or adopt owners that exited normally afterward.
            atomic_json(output / 'status.json', status)
            return
        rows = list(getattr(supervisor, 'last_rows', None) or ())
        if supervise:
            joiners = admitter.tick_async(rows)
        else:
            try:
                joiners = admitter.tick(rows)
            except Exception as error:  # noqa: BLE001 - join admission never stops lease renewal
                joiners = {'error': f'{type(error).__name__}: {error}'}
                print(f'join_admission=error {joiners["error"]!r}', flush=True)
        status = dict(status or {})
        if getattr(supervisor, "last_rows", None) is not None:
            try:
                status.update(learner_presence(supervisor, rows, status))
            except Exception as error:  # telemetry must not stop owner lease renewal
                status['learners_error'] = f'{type(error).__name__}: {error}'
        status['fleet_step'] = joiners.get('fleet_step') if isinstance(joiners, dict) else None
        status['joiners'] = joiners
        atomic_json(output / 'status.json', status)
        if not supervise:
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'stage', 'coordinate', 'handoff'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--wrappers', type=Path)
    parser.add_argument('--runtime-manifest', type=Path, help='One fleet-wide compiled-runtime contract and digest')
    parser.add_argument('--services', type=Path, help='JSON map of all home endpoints: ssh_target, directory, optional ssh_identity')
    parser.add_argument('--slot', type=int, help='handoff: the checkpoint slot to move')
    parser.add_argument('--to-node', type=int, help='handoff: the live non-owner (or standby) target node id')
    parser.add_argument('--reason', default='maintenance', help='handoff: recorded in the receipts')
    parser.add_argument('--min-adopter-pool', type=int, default=None,
                        help='create: eligible adopters (learners attesting adopter_eligible + cold standby hosts) the '
                             'release requires; default mesh/runtime/failover_profile.MIN_ADOPTER_POOL_DEFAULT (2)')
    args = parser.parse_args()
    if args.action == 'handoff':
        # Planned, cooperative ownership change; the running coordinator consumes
        # the durable request (ops/fleet/owner_failover.py, runbook section 3).
        from ops.fleet.owner_failover import request_handoff
        if args.slot is None or args.to_node is None:
            parser.error('handoff needs --slot and --to-node')
        plan = validate_plan(json.loads(args.plan.read_text()))
        request = request_handoff(args.plan.parent, plan, slot=args.slot, to_node=args.to_node, reason=args.reason)
        print(json.dumps(request, sort_keys=True))
        return
    if args.action == 'create':
        if args.plan.exists():
            raise SystemExit('Refusing to replace a launch plan; use a new launch identity')
        if not args.wrappers:
            parser.error('create needs --wrappers WRAPPERS.json')
        if not args.services:
            parser.error('create needs --services for the home pre-start/owner gate')
        if not args.runtime_manifest:
            parser.error('create needs --runtime-manifest with all host kernel-critical versions')
        wrappers = json.loads(args.wrappers.read_text())
        runtime = runtime_contract(json.loads(args.runtime_manifest.read_text()),
                                   [row['node_id'] for row in wrappers['wrappers'].values()])
        for row in wrappers['wrappers'].values():
            row['runtime'] = dict(runtime)
        services = json.loads(args.services.read_text())
        if len(services) != 4:
            parser.error('successor launch requires all four home services')
        from ops.a1.release_bundle import spare_node_ids
        plan = create(wrappers, now=time.time(), services=services, min_adopter_pool=args.min_adopter_pool,
                      spare_ids=spare_node_ids(args.wrappers.resolve().parent, wrappers))
        atomic_json(args.plan, plan)
        print(f"Created 20-minute launch window for {len(plan['members'])} hosts"
              + (f"; failover profile {plan['failover_profile']['sha256'][:16]} min_adopter_pool={plan['min_adopter_pool']}"
                 f" cold_standby={sorted(plan.get('standby') or {})}" if plan.get('failover_profile') else '; legacy plan'))
    else:
        plan = validate_plan(json.loads(args.plan.read_text()))
        if args.action == 'stage':
            if time.time() >= plan['ready_deadline']:
                raise SystemExit('Launch preparation window expired')
            _, errors = put(plan, 'plan.json', plan)
            if errors:
                raise SystemExit(json.dumps(errors))
        else:
            coordinate(plan, args.plan.parent)


if __name__ == '__main__':
    main()
