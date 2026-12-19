"""Torch-free durable FAA mailbox and fenced canonical-state commit.

One configured authority owns this SQLite database. Compute-leader failover is
supported; moving the authority requires restoring this database, never creating
an independent empty authority. Acknowledgements follow WAL commits with
synchronous=NORMAL (process-crash safe; the latest commits can be lost on host
power failure). Router objects use separate router_* tables in this SAME file,
including canonical state, rounds, leases, contacts and counters; the indexer
keeps its original tables.

A single status call with object_id='router', include_bundle=False exposes:
version (-1 before genesis), tokens_seen (0 before genesis), layout_sha (None
before genesis), lr_scale_median (last committed cohort; None before an update),
held_rounds (durable count), last_commit_time (Unix seconds, including genesis;
None before genesis), contacted_live (distinct training nodes seen within live_s),
and quorum_needed (max(min_nodes, ceil(quorum_fraction * contacted_live))).
The older contacted_live_nodes/quorum_nodes names remain aliases.
A round's deadline is fixed at its first admitted contribution.
"""
from __future__ import annotations
import hashlib
import array
import sys
import json
import math
import re
import copy
import statistics
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from mesh.runtime.checkpoint_authority import fenced_faa_write

MAX_BLOB = 128 << 20
SQLITE_TIMEOUT_S = 60.0
STATUS_CACHE_S = 1.0
CONTACT_WRITE_S = 20.0


def authority_connect(path, **kwargs):
    """Every FAA connection, including the separate updater, shares this policy."""
    db = sqlite3.connect(path, timeout=SQLITE_TIMEOUT_S, **kwargs)
    db.execute('PRAGMA synchronous=NORMAL')
    return db


def fresh_evidence(rows, limit):
    """Median contributor step, iterated until admission and worker agree.

    Future/fast contributors are retained, but one outlier cannot set the age
    reference of an established cohort. No previous round's maximum leaks in.
    """
    rows = list(rows)
    while rows:
        reference = statistics.median(row['source_step'] for row in rows)
        kept = [row for row in rows if reference-row['source_step'] <= limit]
        if len(kept) == len(rows):
            return kept
        rows = kept
    return rows


def digest(payload):
    return hashlib.sha256(payload).hexdigest()

def wire_header(payload, schema):
    if not isinstance(payload, bytes) or len(payload) > MAX_BLOB:
        raise ValueError('wire payload budget exceeded')
    pos = payload.find(b'\n', 0, 1 << 20)
    if pos < 0: raise ValueError('missing bounded wire header')
    def unique(pairs):
        out={}
        for key,value in pairs:
            if key in out:raise ValueError('duplicate wire field')
            out[key]=value
        return out
    h = json.loads(payload[:pos],object_pairs_hook=unique); body = payload[pos + 1:]
    if schema.startswith('router_faa_'):
        return _router_wire_header(h, body, schema)
    schemas=(schema,'indexer_faa_gradient_int8_v1') if schema=='indexer_faa_gradient_v1' else (schema,)
    quantized=h.get('schema')=='indexer_faa_gradient_int8_v1'
    if h.get('schema') not in schemas or digest(body) != h.get('wire_sha256'):
        raise ValueError('wire schema/checksum mismatch')
    entries = h.get('wire_entries', [])
    if not entries or len(entries) > 512: raise ValueError('invalid tensor entries')
    total = 0; names = set(); decoded=0
    block=h.get('block_size',256)
    if quantized and (type(block) is not int or not 16<=block<=4096):raise ValueError('invalid int8 block size')
    for group, name, shape, size in entries:
        if (group, name) in names or not isinstance(name, str): raise ValueError('duplicate tensor')
        names.add((group, name))
        if len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape): raise ValueError('invalid shape')
        numel=math.prod(shape);decoded+=numel*4
        if decoded>MAX_BLOB:raise ValueError('decoded tensor budget exceeded')
        expected=((numel+block-1)//block)*4+numel if quantized else numel*4
        if type(size) is not int or size != expected: raise ValueError('invalid tensor size')
        if total+size>len(body):raise ValueError('truncated tensor')
        floats=array.array('f');nfloat=((numel+block-1)//block) if quantized else numel
        floats.frombytes(body[total:total+nfloat*4])
        if sys.byteorder!='little':floats.byteswap()
        if any(not math.isfinite(x) or (quantized and (x<=0 or x>3.402823466e38/127)) for x in floats):raise ValueError('nonfinite tensor/scales')
        if quantized and b'\x80' in body[total+nfloat*4:total+size]:raise ValueError('invalid int8 code')
        total += size
    if total != len(body): raise ValueError('wire size mismatch')
    return h

class FAAStore:
    def __init__(self, path, *, run_id, generation, nodes, owners, min_nodes,
                 min_queries=0, window_s=None, lease_s=120., seed_node=0, cohort_policy='quorum', updaters=(1000000,1000001,1000002,1000003), readers=(), clock=None,
                 object_id='indexer', router_config=None, min_tokens=None, _recover=True):
        if object_id not in ('indexer', 'router'):raise ValueError('unknown FAA object_id')
        self.object_id = object_id; self._objects = {object_id: self}
        if window_s is None:window_s=120.
        if object_id == 'router':
            from mesh.runtime.router_faa import RouterFAAConfig
            router_config = router_config or RouterFAAConfig(min_nodes=min_nodes, min_tokens=1_000_000 if min_tokens is None else min_tokens, window_s=window_s)
            router_config.validate()
            min_nodes, min_queries, window_s = router_config.min_nodes, router_config.min_tokens, router_config.window_s
            cohort_policy = 'quorum'
        self.router_config = router_config
        self.run_id = str(run_id); self.generation = str(generation)
        self.nodes = frozenset(int(x) for x in nodes); self.owners = frozenset(int(x) for x in owners)
        self.updaters = frozenset(int(x) for x in updaters)
        # Status-only identities (the relay-side pack producer / model exporter, 2026-09-09 start023
        # ledger row 79): they read the canonical bundle but never lead, seed, submit or commit.
        self.readers = frozenset(int(x) for x in readers)
        self.min_nodes = int(min_nodes); self.min_queries = int(min_queries)
        self.cohort_policy = str(cohort_policy)
        if self.cohort_policy not in ('quorum','deadline_or_full'):raise ValueError('invalid FAA cohort policy')
        self.window_s = float(window_s); self.lease_s = float(lease_s); self.seed_node = int(seed_node)
        if not (self.owners <= self.nodes and self.seed_node in self.owners and self.updaters and not self.updaters & self.nodes and not self.readers & (self.nodes | self.updaters) and 1 <= self.min_nodes <= len(self.nodes)
                and (self.min_queries >= 0 if object_id == 'router' else self.min_queries > 0) and 0 < self.window_s <= 3600 and 0 < self.lease_s <= 3600):
            raise ValueError('invalid FAA authority configuration')
        self._headers={}
        self._cohort_cache = None
        self._status_cache = {}
        self._contact_written = {}
        self.path = str(path)
        self.clock = clock or time.monotonic; self.lock = threading.RLock()
        self.db = authority_connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if object_id == 'router':self.db = _ObjectConnection(self.db)
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS canonical (id INTEGER PRIMARY KEY, version INTEGER, sha TEXT, state BLOB, bundle BLOB);
        CREATE TABLE IF NOT EXISTS lease (id INTEGER PRIMARY KEY, term INTEGER, node INTEGER, incarnation TEXT, expires REAL);
        CREATE TABLE IF NOT EXISTS rounds (id TEXT PRIMARY KEY, base INTEGER, base_sha TEXT, deadline REAL, status TEXT, cohort_sha TEXT);
        CREATE TABLE IF NOT EXISTS packets (round_id TEXT, node INTEGER, incarnation TEXT, packet_id TEXT, sha TEXT, mass INTEGER, payload BLOB, PRIMARY KEY(round_id,node));
        CREATE TABLE IF NOT EXISTS commits (round_id TEXT PRIMARY KEY, receipt TEXT);
        CREATE TABLE IF NOT EXISTS stats (name TEXT PRIMARY KEY, value INTEGER);
        CREATE TABLE IF NOT EXISTS node_stats (node INTEGER PRIMARY KEY, committed INTEGER NOT NULL, last_version INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS checkpoint_hold (id INTEGER PRIMARY KEY, held INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS node_seen (node INTEGER PRIMARY KEY);
        ''')
        self._migrate_packet_metadata()
        if object_id == 'router':
            self.db.execute('CREATE TABLE IF NOT EXISTS router_contacts (node INTEGER PRIMARY KEY, seen REAL NOT NULL)')
        # Registered nodes that have ever authenticated a call (docs/ops/FLEET_40.md): a sealed roster reserves
        # slots for boxes that join mid-run (MESH_INDEXER_FAA_NODES carries the spare ids so a joiner is not an
        # 'unregistered participant'), and a slot nobody has ever filled must not hold every cohort to its
        # deadline. ``_expected_nodes`` (the 'full' close and the status view) is registered AND contacted.
        self._seen=set(int(r[0]) for r in self.db.execute('SELECT node FROM node_seen'))
        config_data = dict(run_id=self.run_id,generation=self.generation,nodes=sorted(self.nodes),owners=sorted(self.owners),
                min_nodes=self.min_nodes,min_queries=self.min_queries,window_s=self.window_s,lease_s=self.lease_s,seed_node=self.seed_node,updaters=sorted(self.updaters))
        if object_id == 'router':
            from dataclasses import asdict
            config_data.update(object_id='router', router_config=asdict(router_config))
        # Legacy databases omit this field. A policy transition is explicit,
        # never silently performed by authority startup.
        if self.cohort_policy!='quorum':config_data['cohort_policy']=self.cohort_policy
        # readers (row 79) are an access list, never protocol identity: an authority restart may change them.
        config = json.dumps(config_data,sort_keys=True)
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                old = self.db.execute('SELECT value FROM config WHERE id=1').fetchone()
                if old and old[0] != config: raise ValueError('persisted FAA configuration mismatch')
                self.db.execute('INSERT OR IGNORE INTO config VALUES(1,?)',(config,))
                # An authority process restart revokes old leases, without touching
                # canonical state or a frozen cohort waiting for leader failover.
                self.db.execute('INSERT OR IGNORE INTO lease VALUES(1,0,-1,\'\',0)')
                if _recover:self.db.execute('UPDATE lease SET term=term+1,node=-1,incarnation=\'\',expires=0 WHERE id=1')
                # Monotonic deadlines cannot be carried through an authority
                # reboot. Router rounds (open or ready) retire cleanly; indexer
                # frozen cohorts retain their existing recovery behavior.
                restore_marker=Path(path).parent/'restored-wave.json'
                restored=json.loads(restore_marker.read_text()) if restore_marker.exists() else None
                persisted_hold=self.db.execute('SELECT held FROM checkpoint_hold WHERE id=1').fetchone()
                preserve_open=bool((persisted_hold and persisted_hold[0]) or
                    (restored and (restored.get('run_id'),restored.get('generation'))==(self.run_id,self.generation)))
                recover_status = "status IN ('open','ready')" if object_id == 'router' else "status='open'"
                for r in (self.db.execute('SELECT * FROM rounds WHERE '+recover_status).fetchall() if _recover else []):
                    if preserve_open and self.object_id!='router':
                        self.db.execute('UPDATE rounds SET deadline=? WHERE id=?',(self.clock()+self.window_s,r['id']))
                        continue
                    rows,_,_=self._cohort(r)
                    if self.object_id=='router':self._count('held_rounds')
                    self._count('authority_restart_rounds')
                    self._count('authority_restart_dropped_contributions',len(rows))
                    self.db.execute("UPDATE rounds SET status='authority_restart' WHERE id=?",(r['id'],))
                    self.db.execute('DELETE FROM packets WHERE round_id=?',(r['id'],))
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK')
                raise

        if object_id == 'indexer' and router_config is not None:
            self._objects['router'] = FAAStore(path, run_id=run_id, generation=generation,
                nodes=self.nodes, owners=self.owners, min_nodes=router_config.min_nodes,
                lease_s=lease_s, seed_node=seed_node, updaters=self.updaters, readers=self.readers,
                clock=clock, object_id='router', router_config=router_config)

    def for_object(self, object_id):
        if object_id not in self._objects:raise ValueError('unconfigured FAA object_id: '+str(object_id))
        return self._objects[object_id]

    @classmethod
    def open_router(cls, path, *, config=None):
        db = authority_connect(path)
        try:row=db.execute('SELECT value FROM router_config WHERE id=1').fetchone()
        finally:db.close()
        if row is None:raise ValueError('router store has no persisted configuration')
        saved=json.loads(row[0]); persisted=saved.pop('router_config')
        from mesh.runtime.router_faa import RouterFAAConfig
        from dataclasses import asdict
        if config is not None and json.dumps(persisted,sort_keys=True)!=json.dumps(asdict(config),sort_keys=True):
            raise ValueError('persisted router configuration mismatch')
        saved['router_config']=RouterFAAConfig(**persisted)
        return cls(path, _recover=False, **saved)

    def close(self):
        for child in self._objects.values():
            if child is not self:child.close()
        self.db.close()

    def _record_commit_time(self):
        self.db.execute('INSERT INTO stats VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value',
                        ('last_commit_time',time.time()))


    def _identity(self, m):
        if m.get('run_id') != self.run_id or m.get('generation') != self.generation: raise ValueError('wrong run generation')
        if type(m.get('node_id')) is not int or m['node_id'] not in self.nodes | self.updaters | self.readers: raise ValueError('unregistered participant')
        if not isinstance(m.get('incarnation'),str) or not 1 <= len(m['incarnation']) <= 256: raise ValueError('missing incarnation')

    def _lease(self, m):
        row = self.db.execute('SELECT * FROM lease WHERE id=1').fetchone()
        if (row['node'],row['incarnation'],row['term']) != (m['node_id'],m['incarnation'],m.get('term')) or row['expires'] <= self.clock():
            raise ValueError('stale leader fence')

    def _header(self,sha):
        if sha not in self._headers:
            # Canonical bytes were validated before publication. Status needs
            # only their JSON metadata, including after a cold process restart.
            header=self.db.execute("SELECT substr(state,1,instr(state,x'0a')-1) FROM canonical WHERE id=1").fetchone()[0]
            self._headers={sha:json.loads(header)}
        return self._headers[sha]

    def _canonical(self): return self.db.execute('SELECT id,version,sha FROM canonical WHERE id=1').fetchone()

    def _round(self):
        return self.db.execute("SELECT * FROM rounds WHERE status IN ('open','ready') ORDER BY rowid DESC LIMIT 1").fetchone()

    def _migrate_packet_metadata(self):
        # Serialize DDL only; legacy payload decoding never holds a write
        # transaction. Existing rows receive metadata before serving any RPCs.
        self.db.execute('BEGIN IMMEDIATE')
        try:
            columns={row[1] for row in self.db.execute('PRAGMA table_info(packets)')}
            for name,kind in (('t_counts','TEXT'),('source_step','INTEGER')):
                if name not in columns:self.db.execute(f'ALTER TABLE packets ADD COLUMN {name} {kind}')
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK');raise
        if self.object_id != 'router':return
        while True:
            row=self.db.execute('SELECT round_id,node,sha,payload FROM packets WHERE t_counts IS NULL OR source_step IS NULL LIMIT 1').fetchone()
            if row is None:break
            h=wire_header(bytes(row['payload']),'router_faa_evidence_v1')
            self.db.execute('UPDATE packets SET t_counts=?,source_step=? WHERE round_id=? AND node=? AND sha=?',
                            (json.dumps(h['T'],sort_keys=True),h['source_step'],row['round_id'],row['node'],row['sha']))

    def _cache_token(self):
        # total_changes catches this connection's writes; data_version catches
        # commits by the independent worker/backbone connection to the WAL.
        return self.db.total_changes,self.db.execute('PRAGMA data_version').fetchone()[0]

    def _cohort(self, r, *, payload=False):
        token=(r['id'],self._cache_token())
        if self._cohort_cache is not None and self._cohort_cache[0]==token:
            rows,mass,sha=self._cohort_cache[1]
        else:
            rows=self.db.execute('SELECT round_id,node,incarnation,packet_id,sha,mass,t_counts,source_step FROM packets WHERE round_id=? ORDER BY node',(r['id'],)).fetchall()
            mass=sum(x['mass'] for x in rows)
            if self.object_id=='router' and rows:
                totals={}
                for row in rows:
                    if row['t_counts'] is None:
                        raise ValueError('router packet metadata missing; reopen authority to migrate')
                    for name,count in json.loads(row['t_counts']).items():totals[name]=totals.get(name,0)+count
                mass=next(iter(totals.values())) if len(set(totals.values()))==1 else 0
            sha=digest(json.dumps([[x['node'],x['incarnation'],x['packet_id'],x['sha']] for x in rows],separators=(',',':')).encode())
            self._cohort_cache=(token,(rows,mass,sha))
        if payload:
            rows=self.db.execute('SELECT * FROM packets WHERE round_id=? ORDER BY node',(r['id'],)).fetchall()
        return rows,mass,sha

    def _expected_nodes(self, base_version=1):
        """The nodes a 'full' cohort needs. The genesis window (base version 0, the launch itself) keeps the
        legacy rule -- every registered node -- so the first cohort is exactly as fair as before; from the first
        canonical commit on, a registered slot that has never contacted this authority (a sealed spare, filled
        later by a joiner) is reserved, not awaited. A node is expected from its first authenticated call (the
        initial-bundle status poll every box makes at its start line), before it ever submits."""
        if self.object_id == 'router':return self._live_nodes()
        if int(base_version) <= 0: return self.nodes
        return self.nodes & self._seen

    def _live_nodes(self):
        now=self.clock()
        return {int(r[0]) for r in self.db.execute(
            'SELECT node FROM router_contacts WHERE seen>=? AND seen<=?',
            (now-self.router_config.live_s,now))} & self.nodes

    def _quorum_nodes(self):
        if self.object_id != 'router':return self.min_nodes
        return max(self.min_nodes, math.ceil(self.router_config.quorum_fraction*len(self._live_nodes())))

    def _note_seen(self, node):
        """Autocommitted before the call's own transaction: a refused call still counts as contact."""
        now=self.clock()
        interval=min(CONTACT_WRITE_S,self.router_config.live_s/4) if self.router_config else CONTACT_WRITE_S
        last=self._contact_written.get(node)
        if self.object_id == 'router' and node in self.nodes and (last is None or now<last or now-last>=interval):
            self.db.execute('INSERT INTO router_contacts VALUES(?,?) ON CONFLICT(node) DO UPDATE SET seen=excluded.seen',
                            (node,now))
            self._contact_written[node]=now
        if node in self.nodes and node not in self._seen:
            self.db.execute('INSERT OR IGNORE INTO node_seen VALUES(?)',(int(node),))
            self._seen.add(int(node))

    @fenced_faa_write
    def call(self, action, m, blobs=()):
        selected=m.get('object_id',self.object_id)
        if selected != self.object_id:return self.for_object(selected).call(action,m,blobs)
        self._identity(m)
        blobs=list(blobs)
        prepared={}
        # Tensor validation and hashing are independent of mutable authority
        # state. Admission rechecks the canonical identity under the lock.
        if action=='submit' and len(blobs)==1:
            try:
                if self.object_id=='router':
                    from mesh.runtime.router_faa import decode_packet
                    prepared['packet']=decode_packet(blobs[0])
                else:prepared['packet']=wire_header(blobs[0],'indexer_faa_gradient_v1')
                prepared['sha']=digest(blobs[0])
            except ValueError as exc:prepared['packet_error']=exc
        if action in ('seed','commit') and len(blobs)==2:
            try:
                if not isinstance(blobs[0],bytes) or len(blobs[0])>MAX_BLOB:
                    raise ValueError('wire payload budget exceeded')
                end=blobs[0].find(b'\n',0,1<<20)
                if end<0:raise ValueError('missing bounded wire header')
                version=json.loads(blobs[0][:end]).get('version')
                prepared['state']=self._validate_state_bundle(blobs[0],blobs[1],version)
            except ValueError as exc:prepared['state_error']=exc
        with self.lock:
            self._note_seen(m['node_id'])
            cacheable=action=='status' and m.get('include_bundle') is False
            token=self._cache_token()
            cache_key=m['node_id'] in self.updaters
            cached=self._status_cache.get(cache_key) if cacheable else None
            if cached and cached[1]==token and 0<=self.clock()-cached[0]<STATUS_CACHE_S:
                return self._status_for_node(copy.deepcopy(cached[2]),m['node_id'])
            # Read-only status does not contend for SQLite's writer slot.
            # Router status can close a round, so only that case needs a write.
            write=action!='status' or (self.object_id=='router' and self._round() is not None)
            self.db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            try:
                held=self.db.execute('SELECT held FROM checkpoint_hold WHERE id=1').fetchone()
                held=bool(held and held[0])
                if held and action in ('seed','submit','cohort','commit','hold'):
                    raise RuntimeError('checkpoint_hold')
                prepared['checkpoint_held']=held
                result = self._call(action,m,blobs,prepared)
                if action in ('submit','commit','cohort'):self._prune_history()
                self.db.execute('COMMIT')
                if cacheable:self._status_cache[cache_key]=(self.clock(),token,copy.deepcopy(result))
                else:self._status_cache.clear()
                return self._status_for_node(result,m['node_id']) if action=='status' else result
            except BaseException:
                self.db.execute('ROLLBACK')
                self._cohort_cache=None;self._status_cache.clear()
                raise

    def _status_for_node(self,result,node):
        """The 1s cache is shared by role; contribution counters remain private."""
        out,blobs=result
        if out['initialized']:
            stats=self.db.execute('SELECT committed,last_version FROM node_stats WHERE node=?',(node,)).fetchone()
            out.update(committed_contributions=stats['committed'] if stats else 0,
                       last_committed_version=stats['last_version'] if stats else -1)
        return out,blobs

    def _count(self,name,amount=1):
        self.db.execute('INSERT INTO stats VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=value+excluded.value',(name,int(amount)))

    def _no_quorum(self,r):
        rows,mass,_=self._cohort(r)
        if self.object_id == 'router':self._count('held_rounds')
        self._count('no_quorum_rounds');self._count('deadline_dropped_contributions',len(rows));self._count('deadline_dropped_query_floor',mass)
        self.db.execute("UPDATE rounds SET status='no_quorum' WHERE id=?",(r['id'],))
        self.db.execute('DELETE FROM packets WHERE round_id=?',(r['id'],))

    def _advance_round(self,r,now):
        """Freeze once, at quorum in legacy mode or full/deadline in fair mode.

        The deadline is anchored to the first admitted complete packet. It
        never moves for slow/missing nodes. Only exact-current-base evidence
        may enter; GPU training never waits on this coordinator decision.
        """
        if self.object_id == 'router' and r is not None and now >= r['deadline']:
            self._no_quorum(r)
            return None
        if r is None or r['status']!='open':return r
        rows,mass,sha=self._cohort(r)
        quorum=len(rows)>=self._quorum_nodes() and mass>=self.min_queries
        full=self._expected_nodes(r['base'])<={x['node'] for x in rows}
        due=now>=r['deadline']
        if quorum and (self.cohort_policy=='quorum' or full or due):
            reason='full' if full else ('deadline' if due else 'quorum')
            self.db.execute("UPDATE rounds SET status='ready',cohort_sha=? WHERE id=?",(sha,r['id']))
            self._count('cohort_close_'+reason)
            return self._round()
        if due:
            self._no_quorum(r)
            return None
        return r

    def _prune_history(self):
        self.db.execute('DELETE FROM commits WHERE round_id NOT IN (SELECT round_id FROM commits ORDER BY rowid DESC LIMIT 128)')
        self.db.execute("DELETE FROM rounds WHERE status NOT IN ('open','ready') AND id NOT IN (SELECT id FROM rounds ORDER BY rowid DESC LIMIT 256)")

    def _call(self, action, m, blobs, prepared):
        c = self._canonical(); now = self.clock()
        if action == 'claim':
            if m['node_id'] not in self.updaters: raise ValueError('only declared syncer updater may lead')
            l = self.db.execute('SELECT * FROM lease WHERE id=1').fetchone()
            same = (l['node'],l['incarnation']) == (m['node_id'],m['incarnation'])
            if l['expires'] > now and not same: return {'granted':False,'term':l['term']},[]
            term = l['term'] + int(not same or l['expires'] <= now)
            self.db.execute('UPDATE lease SET node=?,incarnation=?,term=?,expires=? WHERE id=1',(m['node_id'],m['incarnation'],term,now+self.lease_s))
            return {'granted':True,'term':term,'lease_s':self.lease_s},[]
        if action == 'release' and self.object_id == 'router':
            row=self.db.execute('SELECT * FROM lease WHERE id=1').fetchone()
            if (row['node'],row['incarnation'])==(m['node_id'],m['incarnation']):
                self.db.execute("UPDATE lease SET expires=0,node=-1,incarnation='' WHERE id=1")
                return {'released':True},[]
            return {'released':False},[]
        if action == 'status':
            if self.object_id == 'router' and not prepared['checkpoint_held']:self._advance_round(self._round(),now)
            r = self._round(); out = {'initialized':c is not None,'version':c['version'] if c else -1,
                'cohort_policy':self.cohort_policy,'window_s':self.window_s,'min_nodes':self.min_nodes,'expected_nodes':len(self.nodes),
                'contacted_nodes':len(self.nodes&self._seen),'reserved_nodes':sorted(self.nodes-self._seen)}
            if self.object_id == 'router':
                stats={x['name']:x['value'] for x in self.db.execute('SELECT name,value FROM stats')}
                last=stats.get('last_commit_time')
                contacted_live=len(self._live_nodes())
                quorum_needed=max(self.min_nodes,math.ceil(self.router_config.quorum_fraction*contacted_live))
                out.update(object_id='router',min_tokens=self.min_queries,held_rounds=stats.get('held_rounds',0),
                    contacted_live_nodes=contacted_live,quorum_nodes=quorum_needed,
                    contacted_live=contacted_live,quorum_needed=quorum_needed,
                    lr_scale_median=None,tokens_seen=0,layout_sha=None,
                    quorum_fraction=self.router_config.quorum_fraction,live_s=self.router_config.live_s,
                    last_commit_time=last,progress_alarm=last is not None and time.time()-last>=self.router_config.progress_alarm_s)
            if r:
                rows,mass,_ = self._cohort(r)
                out.update(round_id=r['id'],round_status=r['status'],nodes=len(rows),queries=mass,deadline_remaining_s=max(0,r['deadline']-now),
                    round_age_s=max(0.,now-(r['deadline']-self.window_s)),quorum_met=len(rows)>=self._quorum_nodes() and mass>=self.min_queries,
                    missing_nodes=sorted(self.nodes-{x['node'] for x in rows}))
            if c:
                h=self._header(c['sha'])
                out.update(state_sha256=c['sha'],base_weights_sha256=h['base_weights_sha256'],layout_hash=h['layout_hash'],optimizer_step=h['optimizer_step'],last_receipt=h.get('last_receipt'))
                if self.object_id == 'router':
                    out.update(layout_sha=h['layout_sha'],tokens_seen=h['tokens_seen'],
                        lr_scale_median=(h.get('last_receipt') or {}).get('lr_scale_median'))
                out['counters']={x['name']:x['value'] for x in self.db.execute('SELECT name,value FROM stats')}
                if m['node_id'] in self.updaters:out['node_commits']={str(n):{'committed':0,'last_version':-1} for n in self.nodes};out['node_commits'].update({str(x['node']):{'committed':x['committed'],'last_version':x['last_version']} for x in self.db.execute('SELECT * FROM node_stats')})
                if m.get('include_bundle',True) and m.get('have_version',-1) < c['version']:
                    return out,[bytes(self.db.execute('SELECT bundle FROM canonical WHERE id=1').fetchone()[0])]
            return out,[]
        if action == 'seed':
            if self.object_id == 'router':raise ValueError('router requires local sealed genesis precommit')
            if m['node_id'] != self.seed_node: raise ValueError('only declared genesis producer may seed')
            if c:
                if blobs and digest(blobs[0]) != c['sha']: raise ValueError('genesis already committed with different state')
                return {'initialized':True,'version':c['version'],'state_sha256':c['sha']},[]
            if len(blobs)!=2: raise ValueError('seed needs state and bundle')
            if 'state_error' in prepared:raise prepared['state_error']
            h=prepared['state']
            if h['version']!=0:raise ValueError('canonical lineage/version mismatch')
            self.db.execute('INSERT INTO canonical VALUES(1,0,?,?,?)',(digest(blobs[0]),blobs[0],blobs[1]))
            return {'initialized':True,'version':0,'state_sha256':digest(blobs[0])},[]
        if c is None: raise ValueError('initial bundle unavailable')
        if action == 'submit':
            if m['node_id'] not in self.nodes: raise ValueError('updater cannot submit training evidence')
            if len(blobs)!=1: raise ValueError('submit needs one packet')
            if 'packet_error' in prepared:raise prepared['packet_error']
            if self.object_id == 'router':
                h,mass=self._router_packet(prepared['packet'],m,c)
            else:
                h=prepared['packet']; sh=self._header(c['sha'])
                if any(key in h for key in ('weights','momentum','gradient_sums')):raise ValueError('gradient wire tensor field collision')
                for key,value in [('run_id',self.run_id),('generation',self.generation),('node_id',m['node_id']),('base_version',c['version']),('layout_hash',sh['layout_hash']),('base_weights_sha256',sh['base_weights_sha256'])]:
                    if h.get(key)!=value: raise ValueError('packet '+key+' mismatch')
                names={x[1] for x in h['wire_entries']}
                if sorted([[n,shape] for _,n,shape,_ in h['wire_entries']]) != sorted([[n,shape] for group,n,shape,_ in sh['wire_entries'] if group=='weights']):raise ValueError('gradient shape coverage mismatch')
                if any(x[0]!='gradient_sums' for x in h['wire_entries']) or set(h.get('query_counts',{}))!=names: raise ValueError('query coverage mismatch')
                if any(type(x) is not int or not 0<=x<=(1<<53)//len(self.nodes) for x in h['query_counts'].values()): raise ValueError('invalid query count')
                mass=min(h['query_counts'].values())
                if mass<=0: raise ValueError('empty factor evidence')
                if not isinstance(h.get('packet_id'),str) or not 1<=len(h['packet_id'])<=256: raise ValueError('invalid packet identity')
            r=self._advance_round(self._round(),now)
            if not r:
                rid=uuid.uuid4().hex
                self.db.execute('INSERT INTO rounds VALUES(?,?,?,?,?,?)',(rid,c['version'],c['sha'],now+self.window_s,'open',''))
                r=self._round()
            old=self.db.execute('SELECT incarnation,packet_id,sha FROM packets WHERE round_id=? AND node=?',(r['id'],m['node_id'])).fetchone()
            sha=prepared['sha']
            if old:
                if (old['incarnation'],old['packet_id'],old['sha']) != (m['incarnation'],h['packet_id'],sha):
                    return {'accepted':False,'reason':'node_already_contributed','round_id':r['id']},[]
                return {'accepted':True,'duplicate':True,'round_id':r['id']},[]
            if r['status']=='ready': return {'accepted':False,'reason':'cohort_frozen','round_id':r['id']},[]
            if self.object_id == 'router':
                rejected=self._router_age(r,h)
                if rejected:return {'accepted':False,'reason':'evidence_too_old','round_id':r['id']},[]
            collision=self.db.execute('SELECT node FROM packets WHERE round_id=? AND packet_id=?',(r['id'],h['packet_id'])).fetchone()
            if collision:raise ValueError('packet identity reused by another node')
            self.db.execute('INSERT INTO packets (round_id,node,incarnation,packet_id,sha,mass,payload,t_counts,source_step) VALUES(?,?,?,?,?,?,?,?,?)',(r['id'],m['node_id'],m['incarnation'],h['packet_id'],sha,mass,blobs[0],json.dumps(h['T'],sort_keys=True) if self.object_id=='router' else None,h.get('source_step')))
            if self.object_id == 'router':
                self.db.execute('INSERT INTO stats VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=MAX(value,excluded.value)',('newest_source_step',h['source_step']))
            self._count('admitted_contributions')
            rows,mass,sha=self._cohort(r)
            r=self._advance_round(r,now)
            ready=r is not None and r['status']=='ready'
            return {'accepted':True,'ready':ready,'round_id':r['id'],'nodes':len(rows),'queries':mass},[]
        if action == 'cohort':
            self._lease(m);previous=self._round();r=self._advance_round(previous,now)
            if previous is not None and r is None:return {'ready':False,'reason':'no_quorum'},[]
            if not r or r['status']!='ready':return {'ready':False},[]
            rows,mass,sha=self._cohort(r,payload=True)
            return {'ready':True,'round_id':r['id'],'cohort_sha256':sha,'base_version':c['version'],'state_sha256':c['sha'],'queries':mass,'nodes':len(rows)},[bytes(self.db.execute('SELECT state FROM canonical WHERE id=1').fetchone()[0])]+[bytes(x['payload']) for x in rows]
        if action == 'hold' and self.object_id == 'router':
            self._lease(m)
            r=self._round()
            if not r or r['id']!=m.get('round_id') or r['cohort_sha']!=m.get('cohort_sha256'):
                raise ValueError('cohort fence mismatch')
            if m.get('base_version')!=c['version'] or m.get('state_sha256')!=c['sha']:
                raise ValueError('canonical CAS mismatch')
            if m.get('reason') not in ('nonfinite','no_quorum'):raise ValueError('invalid hold reason')
            self._count('held_rounds');self._count(m['reason']+'_rounds')
            self.db.execute("UPDATE rounds SET status='held' WHERE id=?",(r['id'],))
            self.db.execute('DELETE FROM packets WHERE round_id=?',(r['id'],))
            return {'committed':False,'held':True,'reason':m['reason'],'version':c['version']},[]
        if action == 'commit':
            self._lease(m)
            previous=self.db.execute('SELECT receipt FROM commits WHERE round_id=?',(m.get('round_id'),)).fetchone()
            if previous:
                receipt=json.loads(previous[0])
                if len(blobs)!=2 or digest(blobs[0])!=receipt['state_sha256'] or digest(blobs[1])!=receipt['bundle_sha256']:raise ValueError('conflicting commit retry')
                return dict(receipt,duplicate=True),[]
            r=self._round()
            if self.object_id == 'router' and r is not None and now>=r['deadline']:
                self._no_quorum(r)
                return {'committed':False,'held':True,'reason':'deadline','version':c['version']},[]
            if not r or r['status']!='ready' or r['id']!=m.get('round_id') or r['cohort_sha']!=m.get('cohort_sha256'): raise ValueError('cohort fence mismatch')
            if m.get('base_version')!=c['version'] or m.get('state_sha256')!=c['sha']:raise ValueError('canonical CAS mismatch')
            if len(blobs)!=2:raise ValueError('commit needs state and bundle')
            if 'state_error' in prepared:raise prepared['state_error']
            h=prepared['state']
            if h['version']!=c['version']+1:raise ValueError('canonical lineage/version mismatch')
            old=self._header(c['sha'])
            if h['optimizer_step']!=old['optimizer_step']+1 or h['config']!=old['config'] or h['layout_hash']!=old['layout_hash']:raise ValueError('optimizer state continuity mismatch')
            members,_,_=self._cohort(r)
            last=h.get('last_receipt') or {}
            if last.get('round_id')!=r['id'] or last.get('base_version')!=c['version'] or sorted(last.get('packet_ids',[]))!=sorted(x['packet_id'] for x in members):raise ValueError('optimizer receipt cohort mismatch')
            receipt={'consumed':[[x['node'],x['incarnation'],x['packet_id'],x['sha']] for x in members],'committed':True,'round_id':r['id'],'version':h['version'],'state_sha256':digest(blobs[0]),'bundle_sha256':digest(blobs[1]),'term':m['term']}
            self.db.execute('UPDATE canonical SET version=?,sha=?,state=?,bundle=? WHERE id=1',(h['version'],receipt['state_sha256'],blobs[0],blobs[1]))
            self.db.execute('INSERT INTO commits VALUES(?,?)',(r['id'],json.dumps(receipt,sort_keys=True)))
            if self.object_id == 'router':
                self._record_commit_time()
            self._count('committed_rounds');self._count('committed_contributions',len(members))
            for member in members:
                self.db.execute('INSERT INTO node_stats VALUES(?,1,?) ON CONFLICT(node) DO UPDATE SET committed=committed+1,last_version=excluded.last_version',(member['node'],h['version']))
            self.db.execute("UPDATE rounds SET status='committed' WHERE id=?",(r['id'],));self.db.execute('DELETE FROM packets WHERE round_id=?',(r['id'],))
            return receipt,[]
        raise ValueError('unknown FAA operation')

    def _validate_state_bundle(self,state,bundle,version):
        if getattr(self,'object_id','indexer') == 'router':return self._router_state_bundle(state,bundle,version)
        h=wire_header(state,'indexer_faa_state_v1')
        if (h.get('run_id'),h.get('generation'),h.get('version'))!=(self.run_id,self.generation,version): raise ValueError('canonical lineage/version mismatch')
        if type(h.get('optimizer_step')) is not int or h['optimizer_step']<0 or (version==0 and h['optimizer_step']!=0):raise ValueError('invalid optimizer step')
        if any(key in h for key in ('weights','momentum','gradient_sums')):raise ValueError('wire tensor field collision')
        shapes={group:{name:shape for g,name,shape,_ in h['wire_entries'] if g==group} for group in ('weights','momentum')}
        if not shapes['weights'] or shapes['weights']!=shapes['momentum'] or any(g not in shapes for g,_,_,_ in h['wire_entries']):raise ValueError('optimizer tensor coverage mismatch')
        config=h.get('config',{})
        if set(config)!=set(('lr','momentum','nesterov','ns_steps','weight_decay','quantization_guard')):raise ValueError('optimizer configuration coverage mismatch')
        if not all(type(config[k]) in (int,float) and math.isfinite(config[k]) for k in ('lr','momentum','weight_decay','quantization_guard')):raise ValueError('invalid optimizer configuration')
        if not (config['quantization_guard']>=1 and config['lr']>0 and 0<=config['momentum']<1 and config['weight_decay']>=0 and config['lr']*config['weight_decay']<1 and type(config['nesterov']) is bool and type(config['ns_steps']) is int and 1<=config['ns_steps']<=20):raise ValueError('invalid optimizer configuration')
        p=bundle.find(b'\n',0,1<<20)
        if p<0:raise ValueError('missing bundle header')
        b=json.loads(bundle[:p]);body=bundle[p+1:]
        if b.get('schema')!='indexer_bundle_v1' or b.get('dtype')!='torch.bfloat16' or b.get('step')!=version or b.get('term')!=0:raise ValueError('bundle canonical version mismatch')
        if hashlib.blake2b(body,digest_size=16).hexdigest()!=b.get('checksum'):raise ValueError('bundle checksum mismatch')
        layout=sorted([[n,s] for g,n,s,_ in h['wire_entries'] if g=='weights'])
        if sorted([[n,s] for n,s,_ in b.get('entries',[])])!=layout or sum(int(n)*2 for _,_,n in b['entries'])!=len(body):raise ValueError('bundle layout mismatch')
        # Published anchor binds the bytes clients differentiate to the same
        # canonical state identity used by gradient admission.
        by_name={};pos=0
        for n,s,count in b['entries']:
            if count!=math.prod(s) or n in by_name:raise ValueError('invalid bundle entries')
            by_name[n]=body[pos:pos+count*2];pos+=count*2
        anchor=hashlib.sha256(h['layout_hash'].encode())
        for n in sorted(by_name):anchor.update(by_name[n])
        if anchor.hexdigest()!=h.get('base_weights_sha256'):raise ValueError('state/bundle anchor mismatch')
        state_body=state[state.index(b'\n')+1:];offset=0
        for group,name,shape,size in h['wire_entries']:
            if group=='weights':
                bits=array.array('I');bits.frombytes(state_body[offset:offset+size])
                if sys.byteorder!='little':bits.byteswap()
                bf=array.array('H',(((x+0x7fff+((x>>16)&1))>>16)&0xffff for x in bits))
                if sys.byteorder!='little':bf.byteswap()
                if bf.tobytes()!=by_name[name]:raise ValueError('published bundle differs from FP32 canonical weights')
            offset+=size
        return h

    def _router_packet(self, packet, metadata, canonical):
        state=self._header(canonical['sha'])
        # decode_packet already validated all tensors outside the lock. Only
        # identity and shape coverage depend on the current canonical state.
        for key in ('run_id','generation','layout_sha','base_weights_sha256'):
            if packet[key]!=state[key]:raise ValueError('packet '+key+' mismatch')
        if packet['base_version']!=canonical['version']:raise ValueError('stale or future packet base_version')
        shapes={n:tuple(shape) for g,n,shape,_ in state['wire_entries'] if g=='weights'}
        if {n:tuple(t.shape) for n,t in packet['G_lm'].items()}!=shapes:raise ValueError('G_lm shape coverage mismatch')
        if packet['node_id']!=metadata['node_id']:raise ValueError('packet node_id mismatch')
        if any(count>(1<<53)//len(self.nodes) for count in packet['T'].values()):raise ValueError('invalid token count')
        mass=min(packet['T'].values())
        if mass<=0:raise ValueError('empty router evidence')
        return packet,mass

    def _router_age(self, r, packet):
        rows=self.db.execute('SELECT node,source_step FROM packets WHERE round_id=?',(r['id'],)).fetchall()
        candidate={'node':packet['node_id'],'source_step':packet['source_step']}
        kept={row['node'] for row in fresh_evidence([*rows,candidate],self.router_config.max_evidence_age_steps)}
        if candidate['node'] not in kept:
            self._count('age_rejected_contributions')
            return True
        for row in rows:
            if row['node'] not in kept:
                self.db.execute('DELETE FROM packets WHERE round_id=? AND node=?',(r['id'],row['node']))
                self._count('age_rejected_contributions')
        return False

    def _router_state_bundle(self, state, bundle, version):
        from mesh.runtime import router_faa as core
        value=core.decode_state(state)
        if (value['run_id'],value['generation'],value['version'])!=(self.run_id,self.generation,version):
            raise ValueError('canonical lineage/version mismatch')
        from dataclasses import asdict
        if json.dumps(value['config'],sort_keys=True)!=json.dumps(asdict(self.router_config),sort_keys=True):
            raise ValueError('router configuration mismatch')
        if version==0 and (value['optimizer_step'] or value['tokens_seen']):
            raise ValueError('invalid router genesis counters')
        if core.state_to_bundle(value)!=bundle:raise ValueError('router state/bundle anchor mismatch')
        return wire_header(state,core.STATE_SCHEMA)


class _ObjectConnection:
    """Fixed router table namespace; legacy indexer SQL/schema stays untouched."""
    _tables=('config','canonical','lease','rounds','packets','commits','stats',
             'node_stats','checkpoint_hold','node_seen')
    _pattern=re.compile(r'\b('+'|'.join(_tables)+r')\b')

    def __init__(self, connection):self.connection=connection
    def _sql(self, sql):return self._pattern.sub(lambda m:'router_'+m.group(),sql)
    def execute(self, sql, parameters=()):return self.connection.execute(self._sql(sql),parameters)
    def executescript(self, sql):return self.connection.executescript(self._sql(sql))
    def close(self):self.connection.close()
    def __getattr__(self, name):return getattr(self.connection,name)


def _router_wire_header(h, body, schema):
    """Bound/check tensors before allocation, using the same FAA wire framing."""
    if h.get('schema')!=schema or digest(body)!=h.get('wire_sha256'):
        raise ValueError('router wire schema/checksum mismatch')
    groups={
        'router_faa_state_v1':{'weights','exp_avg','exp_avg_sq','expert_bias'},
        'router_faa_evidence_v1':{'G_lm','F','C','Q'},
        'router_faa_bundle_v1':{'weights','expert_bias'},
    }.get(schema)
    if groups is None:raise ValueError('unsupported router schema')
    entries=h.get('wire_entries');dtypes=h.get('wire_dtypes');block=h.get('block_size')
    if not isinstance(entries,list) or not 1<=len(entries)<=1280 or not isinstance(dtypes,dict):
        raise ValueError('invalid router tensor table')
    if not set(dtypes)<=groups or any(g in h for g in groups):raise ValueError('wire tensor field collision')
    if type(block)is not int or not 16<=block<=4096:raise ValueError('invalid router block size')
    total=0;decoded=0;seen=set()
    for entry in entries:
        if not isinstance(entry,list) or len(entry)!=4:raise ValueError('invalid router tensor entry')
        group,name,shape,size=entry
        if group not in dtypes or not isinstance(name,str) or not 1<=len(name)<=256 or (group,name) in seen:
            raise ValueError('invalid or duplicate router tensor')
        seen.add((group,name))
        ndim=2 if group in ('weights','exp_avg','exp_avg_sq','G_lm') else 1
        if not isinstance(shape,list) or len(shape)!=ndim or any(type(x)is not int or x<=0 for x in shape):
            raise ValueError('invalid router tensor shape')
        numel=math.prod(shape);decoded+=numel*(8 if group=='C' else 4)
        if decoded>MAX_BLOB:raise ValueError('decoded router tensor budget exceeded')
        dtype=dtypes[group]
        allowed={'int64'} if group=='C' else ({'fp32','bf16','int8'} if group == 'G_lm' else {'fp32'})
        if schema=='router_faa_bundle_v1' and group=='weights':allowed={'bf16'}
        if dtype not in allowed:raise ValueError('invalid router wire dtype')
        scales=shape[0]*((shape[1]+block-1)//block) if dtype=='int8' else 0
        expected=scales*4+numel if scales else numel*{'fp32':4,'bf16':2,'int64':8}[dtype]
        if type(size)is not int or size!=expected or total+size>len(body):raise ValueError('invalid router tensor extent')
        raw=body[total:total+size];total+=size
        if dtype in ('fp32','int8'):
            floats=np.frombuffer(raw[:scales*4] if scales else raw,dtype='<f4')
            # Promote scales for the exact Python-float upper-bound comparison.
            if not np.isfinite(floats).all() or (scales and ((floats<=0).any() or (floats.astype(np.float64)>3.402823466e38/127).any())):
                raise ValueError('nonfinite router tensor/scales')
            if scales and b'\x80' in raw[scales*4:]:raise ValueError('invalid int8 code')
        elif dtype=='bf16':
            if ((np.frombuffer(raw,dtype='<u2')&0x7f80)==0x7f80).any():
                raise ValueError('nonfinite router bf16 tensor')
        else:
            integers=np.frombuffer(raw,dtype='<i8')
            if ((integers<0)|(integers>(1<<53))).any():raise ValueError('invalid router integer range')
    if total!=len(body):raise ValueError('router wire size mismatch')
    if set(dtypes)!={g for g,_ in seen}:raise ValueError('empty router tensor group')
    return h
