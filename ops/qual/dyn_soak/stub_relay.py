"""STUB — replaced by Stage 1 packages X/Y/A/B. No production transport or auth projection.
Stub etcd load is not the Stage 1 design load; SS-2 relay-aggregated liveness is Stage 2."""
import argparse
import asyncio
import hashlib
import json
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .etcd_http import Compare, EtcdClient, EtcdUnavailable, Op
from .keys import (canonical, load_key, public_hex, sign, verify, verify_chain, BadSignature,
                   RECORD_DOMAIN, HEAD_DOMAIN, TOKEN_DOMAIN, POP_DOMAIN, JOIN_DOMAIN)
from .stub_protocol import *


_log_lock = threading.Lock()


def log(event, **fields):
    with _log_lock:
        print(json.dumps({'time': time.time(), 'event': event, **fields}), flush=True)


def write_status(path, obj):
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + '.tmp')
        temp.write_bytes(canonical(obj))
        temp.replace(target)


class Refused(Exception):
    def __init__(self, code, **fields):
        self.code, self.fields = code, fields


class Relay:
    def __init__(self, args):
        self.args = args
        self.key = load_key(args.key)
        self.cert = json.loads(Path(args.cert).read_text())
        self.operator = json.loads(Path(args.operator_cert).read_text())
        self.anchors = json.loads(Path(args.anchors).read_text())
        self.etcd = EtcdClient(args.etcd, timeout=0.7)
        self.base = '/' + args.run_id
        self.members = self.base + '/members/m/'
        self.services = self.base + '/services/s/'
        self.registry = self.base + '/relays/r/relays/'
        self.lease = 0
        self.last_keepalive = 0.0
        self.last_registration = None
        self.head = None
        self.entries = []
        self.head_key = load_key(args.head_key) if args.head_key else None
        self.head_cert = json.loads(Path(args.head_cert).read_text()) if args.head_cert else None
        self.stats = dict(connections=0, joins=0, heartbeats=0, etcd_txns=0, etcd_errors=0, refused=0)
        self.record = self.make_record()
        verify_chain(self.record, self.cert, self.operator, self.anchors['root_pub'], role='relay', now=time.time())

    def make_record(self):
        a = self.args
        return sign(self.key, RECORD_DOMAIN, {'peer_id': public_hex(self.key), 'roles': ['relay'],
            'public_addrs': [a.advertise or a.listen], 'backend_addrs':
            [{'addr': addr, 'backend_network_id': a.backend_network_id or ''} for addr in a.backend_addr],
            'protocol_versions': ['dynsoak/1'], 'region': a.region, 'capacity': a.capacity,
            'load': 0, 'seq': time.time_ns(), 'expiry': time.time() + 3600})

    def txn(self, compares, writes):
        self.stats['etcd_txns'] += 1
        return self.etcd.txn(compares, writes)[0]

    def get(self, key):
        raw, rev, _ = self.etcd.get(key)
        return (json.loads(raw) if raw else None), raw, rev

    def read_keys(self, *keys):
        return [(json.loads(raw) if raw else None, raw, rev)
                for raw, rev, _ in self.etcd.get_many(keys)]

    @staticmethod
    def retry_window():
        deadline = time.monotonic() + 5
        delay = 0.005
        yield
        while time.monotonic() < deadline:
            time.sleep(min(random.uniform(delay / 2, delay), max(0, deadline - time.monotonic())))
            if time.monotonic() >= deadline:
                return
            yield
            delay = min(0.2, delay * 2)

    def member(self, pid, inc):
        (part, raw, _), (sess, sraw, _) = self.read_keys(
            self.members + 'part/' + pid, self.members + 'sess/' + pid)
        if part is None or sess is None:
            raise Refused(NOT_MEMBER)
        if part['inc'] != inc or sess['inc'] != inc:
            raise Refused(STALE_INCARNATION)
        return part, raw, sess, sraw

    def join(self, req):
        try:
            token = verify(req['token'], TOKEN_DOMAIN)
            pub = req['node_pub']
            pubbytes = bytes.fromhex(pub)
            nonce = req['launch_nonce']
            if len(pubbytes) != 32 or not (type(nonce) is int and nonce >= 0 or isinstance(nonce, str) and nonce):
                raise ValueError('invalid key/nonce')
            if (req['token']['signer'] != self.anchors['root_pub'] or token['run_id'] != self.args.run_id
                or token['expiry'] <= time.time() or token['node_pubkey_digest'] != hashlib.sha256(pubbytes).hexdigest()):
                raise Refused(BAD_TOKEN)
            pop = verify(req['pop'], POP_DOMAIN)
            if req['pop']['signer'] != pub or pop != {'node_pub': pub, 'launch_nonce': nonce, 'token_id': token['token_id']}:
                raise Refused(BAD_SIGNATURE)
        except BadSignature as exc:
            raise Refused(BAD_SIGNATURE) from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise Refused(BAD_TOKEN) from exc
        pid = hashlib.sha256(pubbytes).hexdigest()[:16]
        pk, sk, tk = (self.members + x for x in ('part/' + pid, 'sess/' + pid, 'token/' + token['token_id']))
        for _ in self.retry_window():
            (praw, rev, _), (used, _, _), (old_raw, _, _) = self.etcd.get_many([pk, tk, sk])
            part = json.loads(praw) if praw else None
            old_session = json.loads(old_raw) if old_raw else None
            if used is not None and used != pub.encode():
                raise Refused(BAD_TOKEN)
            if part:
                if type(nonce) is not type(part['launch_nonce']):
                    raise Refused(BAD_REQUEST)
                if nonce < part['launch_nonce']:
                    raise Refused(STALE_INCARNATION)
                if nonce == part['launch_nonce']:
                    sess, sraw = old_session, old_raw
                    if not sess or sess['inc'] != part['inc']:
                        raise Refused(NOT_MEMBER)
                    if self.txn([Compare.value(pk, '=', praw), Compare.value(sk, '=', sraw)], []):
                        return self.join_reply(pid, part['inc'])
                    continue
            # Plan §2.2 refusal is advisory. Count-only admission avoids a
            # relay-wide CAS; concurrent joins may overshoot by at most the
            # executor width (one in-flight admission per worker).
            attached = self.etcd.count(self.members + 'attach/' + self.args.relay_id + '/')
            if old_session and old_session['relay_id'] == self.args.relay_id:
                attached -= 1
            if attached >= self.args.capacity:
                suggestions = [r['body']['public_addrs'][0] for r in self.entries
                               if r['body']['peer_id'] != public_hex(self.key)]
                raise Refused(OVERLOADED, retry_after_s=1, suggestions=suggestions)
            inc = part['inc'] + 1 if part else 1
            lease = self.etcd.lease_grant(self.args.session_ttl)
            newpart = {'inc': inc, 'term': (part['term'] + 1 if part else 1), 'launch_nonce': nonce}
            session = {'inc': inc, 'lease': lease, 'relay_id': self.args.relay_id}
            compares = [Compare.mod_revision(pk, '=', rev),
                        Compare.version(tk, '=', 0) if used is None else Compare.value(tk, '=', used)]
            writes = [Op.put(pk, canonical(newpart)), Op.put(sk, canonical(session), lease),
                      Op.put(self.members + f'attach/{self.args.relay_id}/{pid}', canonical({'inc': inc}), lease),
                      Op.put(tk, pub.encode()), Op.put(self.members + 'hbseq/' + pid,
                      canonical({'inc': inc, 'seq': 0, 'progress': 0}))]
            if old_session and old_session['relay_id'] != self.args.relay_id:
                writes.append(Op.delete(self.members + f'attach/{old_session["relay_id"]}/{pid}'))
            if part:
                writes.append(Op.put(self.members + f'fence/{pid}/{part["inc"]}', canonical({'inc': part['inc'], 'term': newpart['term']})))
            if self.txn(compares, writes):
                # A heartbeat can move the old attachment after our snapshot.
                # Revoke the superseded lease to remove every old attachment
                # without adding session compares to the Join CAS.
                if old_session:
                    self.etcd.lease_revoke(old_session['lease'])
                self.stats['joins'] += 1
                log('join', pid=pid, inc=inc)
                return self.join_reply(pid, inc)
            self.etcd.lease_revoke(lease)
        raise Refused(CONTROL_UNAVAILABLE)

    def join_reply(self, pid, inc):
        return {'pid': pid, 'inc': inc, 'lease_ttl': self.args.session_ttl,
                'join_cert': sign(self.key, JOIN_DOMAIN, {'pid': pid, 'inc': inc, 'expiry': time.time() + self.args.session_ttl})}

    def heartbeat(self, req):
        pid, inc, seq, progress = (req[k] for k in ('pid', 'inc', 'seq', 'progress'))
        if type(seq) is not int or type(progress) is not int:
            raise Refused(BAD_REQUEST)
        for _ in self.retry_window():
            relay_b = self.members + 'hbseq/' + pid
            (part, praw, _), (session, sraw, _), (hb, hraw, _) = self.read_keys(
                self.members + 'part/' + pid, self.members + 'sess/' + pid, relay_b)
            if part is None or session is None:
                log('not_member', pid=pid, inc=inc, seq=seq,
                    reason='missing_session' if part else 'missing_part')
                raise Refused(NOT_MEMBER)
            if part['inc'] != inc or session['inc'] != inc:
                raise Refused(STALE_INCARNATION)
            if not hb or hb['inc'] != inc:
                raise Refused(STALE_INCARNATION)
            if seq <= hb['seq'] or progress <= hb['progress']:
                log('heartbeat_refused', pid=pid, inc=inc, seq=seq, last_seq=hb['seq'])
                raise Refused(STALE_SEQUENCE)
            updated = {**session, 'relay_id': self.args.relay_id}
            compares = [Compare.value(self.members + 'part/' + pid, '=', praw),
                        Compare.value(self.members + 'sess/' + pid, '=', sraw), Compare.value(relay_b, '=', hraw)]
            writes = [Op.put(relay_b, canonical({'inc': inc, 'seq': seq, 'progress': progress})),
                      Op.put(self.members + 'sess/' + pid, canonical(updated), session['lease'])]
            if session['relay_id'] != self.args.relay_id:
                attached = self.etcd.count(self.members + 'attach/' + self.args.relay_id + '/')
                if attached >= self.args.capacity:
                    raise Refused(OVERLOADED, retry_after_s=1, suggestions=[r['body']['public_addrs'][0]
                                  for r in self.entries if r['signer'] != public_hex(self.key)])
                writes.extend([Op.delete(self.members + f'attach/{session["relay_id"]}/{pid}'),
                               Op.put(self.members + f'attach/{self.args.relay_id}/{pid}',
                                      canonical({'inc': inc}), session['lease'])])
            if self.txn(compares, writes):
                ttl = self.etcd.lease_keepalive(session['lease'])
                if ttl <= 0:
                    log('not_member', pid=pid, inc=inc, seq=seq, reason='expired_lease')
                    raise Refused(NOT_MEMBER)
                self.stats['heartbeats'] += 1
                log('session_refresh', pid=pid, inc=inc, seq=seq, previous_seq=hb['seq'])
                return {'ttl': ttl}
        raise Refused(CONTROL_UNAVAILABLE)

    def leave(self, req):
        pid, inc = req['pid'], req['inc']
        part, praw, session, sraw = self.member(pid, inc)
        if not self.txn([Compare.value(self.members + 'part/' + pid, '=', praw),
                         Compare.value(self.members + 'sess/' + pid, '=', sraw)],
                        [Op.delete(self.members + 'sess/' + pid),
                         Op.delete(self.members + f'attach/{session["relay_id"]}/{pid}'),
                         Op.put(self.members + f'fence/{pid}/{inc}', canonical({'inc': inc, 'term': part['term']}))]):
            raise Refused(STALE_INCARNATION)
        self.etcd.lease_revoke(session['lease'])
        return {}

    def grant(self, req):
        # STUB: no partition auth projection or data leader; only allocation CAS.
        self.member(req['pid'], req['inc'])
        base = self.base + '/grants/g/'
        ident = f'{req["pid"]}/{req["inc"]}/{req["request_seq"]}'
        key = base + 'requests/' + ident
        for _ in range(40):
            existing, _, _ = self.get(key)
            if existing:
                return existing
            raw, rev, _ = self.etcd.get(base + 'counter')
            start = int(raw or b'0')
            result = {'range_id': ident, 'start': start, 'length': 1024}
            if self.txn([Compare.version(key, '=', 0), Compare.mod_revision(base + 'counter', '=', rev)],
                        [Op.put(key, canonical(result)), Op.put(base + 'counter', str(start + 1024).encode())]):
                return result
        raise Refused(CONTROL_UNAVAILABLE)

    def dispatch(self, req):
        op = req['op']
        if op == 'hello':
            return {'record': self.record, 'role_cert': self.cert, 'operator_cert': self.operator}
        if op == 'relay_set':
            if self.head is None:
                raise Refused(CONTROL_UNAVAILABLE)
            return self.head
        if op == 'stats':
            return {**self.stats, 'etcd_ops': self.etcd.ops, 'etcd_ops_by_type': self.etcd.op_counts()}
        if op in ('join', 'heartbeat', 'leave', 'grant'):
            return getattr(self, op)(req)
        raise Refused(BAD_REQUEST)

    def maintain(self):
        if self.lease and time.monotonic() - self.last_keepalive >= 3:
            if self.etcd.lease_keepalive(self.lease) <= 0:
                self.lease = 0
            self.last_keepalive = time.monotonic()
        if not self.lease:
            self.lease = self.etcd.lease_grant(10)
            self.last_keepalive = time.monotonic()
        if self.record['body']['expiry'] < time.time() + 3500:
            self.record = self.make_record()
        # Registry value is exactly a signed record; certificates are separate discovery hints.
        registration = (self.lease, self.record['body']['seq'])
        if registration != self.last_registration:
            self.etcd.put(self.registry + self.args.relay_id, canonical(self.record), self.lease)
            self.etcd.put(self.base + '/relays/r/certs/' + public_hex(self.key),
                          canonical({'role_cert': self.cert, 'operator_cert': self.operator}), self.lease)
            self.last_registration = registration
        records = [json.loads(value) for _, value, _, _ in self.etcd.range(self.registry)]
        certs = {}
        for record in records:
            bundle, _, _ = self.get(self.base + '/relays/r/certs/' + record['signer'])
            if bundle:
                try:
                    verify_chain(record, bundle['role_cert'], bundle['operator_cert'], self.anchors['root_pub'], role='relay', now=time.time())
                    certs[record['signer']] = bundle
                except BadSignature:
                    continue
        records = [r for r in records if r['signer'] in certs]
        self.entries = records
        election = self.services + 'svc/heads'
        if self.head_key:
            leader = canonical({'relay_id': self.args.relay_id, 'lease': self.lease})
            self.txn([Compare.version(election, '=', 0)], [Op.put(election, leader, self.lease)])
            current, _, _ = self.etcd.get(election)
            if current == leader:
                heads = self.etcd.range(self.services + 'heads/', limit=1, sort_desc=True)
                latest = json.loads(heads[0][1]) if heads else None
                digest = hashlib.sha256(canonical(records)).hexdigest()
                if latest is None or latest['head']['body']['relay_set_digest'] != digest or latest['head']['body']['time'] < time.time() - 10:
                    seq = latest['head']['body']['seq'] + 1 if latest else 1
                    head = sign(self.head_key, HEAD_DOMAIN, {'lineage': self.args.run_id, 'seq': seq, 'time': time.time(),
                                'expiry': time.time() + 60, 'relay_set': records, 'relay_set_digest': digest})
                    bundle = {'head': head, 'role_cert': self.head_cert, 'operator_cert': self.operator, 'certificates': certs}
                    self.txn([Compare.value(election, '=', leader), Compare.version(self.services + f'heads/{seq:020d}', '=', 0)],
                             [Op.put(self.services + f'heads/{seq:020d}', canonical(bundle)),
                              Op.delete(self.services + 'heads/',
                                        self.services + f'heads/{max(0, seq - 32):020d}')])
        heads = self.etcd.range(self.services + 'heads/', limit=1, sort_desc=True)
        if heads:
            self.head = json.loads(heads[0][1])

    async def handle(self, reader, writer):
        self.stats['connections'] += 1
        try:
            while True:
                try:
                    ident = None
                    raw = await reader.readline()
                    if not raw:
                        break
                    req = decode(raw)
                    ident = req.get('id')
                    if req.get('v') != 1:
                        raise Refused(VERSION_MISMATCH)
                    if type(ident) is not int or not isinstance(req.get('op'), str):
                        raise Refused(BAD_REQUEST)
                    fields = await asyncio.to_thread(self.dispatch, req)
                    response = {'v': 1, 'id': ident, 'ok': True, 'code': OK, **fields}
                except Refused as exc:
                    self.stats['refused'] += 1
                    response = {'v': 1, 'id': locals().get('ident'), 'ok': False, 'code': exc.code, **exc.fields}
                except (EtcdUnavailable, OSError) as exc:
                    self.stats['etcd_errors'] += 1
                    log('etcd_error', error=str(exc))
                    response = {'v': 1, 'id': locals().get('ident'), 'ok': False, 'code': CONTROL_UNAVAILABLE}
                except (ValueError, KeyError, TypeError):
                    response = {'v': 1, 'id': locals().get('ident'), 'ok': False, 'code': BAD_REQUEST}
                writer.write(encode(response))
                await writer.drain()
        except (OSError, ValueError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    async def run(self):
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=self.args.etcd_workers,
                                                     thread_name_prefix="etcd"))
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        listeners = list(dict.fromkeys([self.args.listen, *self.args.backend_addr]))
        servers = [await asyncio.start_server(self.handle, *split_addr(addr), limit=MAX_LINE) for addr in listeners]
        log('started', relay_id=self.args.relay_id, stub=True)
        try:
            while not stop.is_set():
                try:
                    await asyncio.to_thread(self.maintain)
                except (EtcdUnavailable, OSError) as exc:
                    self.stats['etcd_errors'] += 1
                    log('etcd_error', error=str(exc))
                write_status(self.args.status_file, {**self.stats, 'etcd_ops': self.etcd.ops, 'etcd_ops_by_type': self.etcd.op_counts(), 'relay_id': self.args.relay_id,
                             'head_seq': self.head['head']['body']['seq'] if self.head else 0, 'stub': True})
                try:
                    await asyncio.wait_for(stop.wait(), 1)
                except asyncio.TimeoutError:
                    pass
        finally:
            for server in servers:
                server.close()
                await server.wait_closed()
            if self.lease:
                try:
                    await asyncio.to_thread(self.etcd.lease_revoke, self.lease)
                except (EtcdUnavailable, OSError):
                    pass


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('relay-id', 'key', 'cert', 'operator-cert', 'anchors', 'listen', 'run-id'):
        p.add_argument('--' + name, required=True)
    for name in ('advertise', 'backend-network-id', 'status-file', 'head-key', 'head-cert'):
        p.add_argument('--' + name)
    p.add_argument('--backend-addr', action='append', default=[])
    p.add_argument('--etcd', action='append', required=True)
    p.add_argument('--region', default='local')
    p.add_argument('--etcd-workers', type=int, default=64)
    p.add_argument('--capacity', type=int, default=1000)
    p.add_argument('--session-ttl', type=int, default=15)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.etcd_workers < 1:
        p.error('--etcd-workers must be positive')
    if bool(args.head_key) != bool(args.head_cert):
        p.error('--head-key and --head-cert must be paired')
    asyncio.run(Relay(args).run())


if __name__ == '__main__':
    main()
