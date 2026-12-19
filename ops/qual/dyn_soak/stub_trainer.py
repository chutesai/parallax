"""STUB — replaced by Stage 1 packages X/Y/A/B. Dial-only trainer, synthetic progress."""
import argparse
import asyncio
import hashlib
import json
import os
import signal
import time
from pathlib import Path
from .keys import (canonical, load_key, public_hex, sign, verify, verify_chain, BadSignature,
                   RECORD_DOMAIN, HEAD_DOMAIN, POP_DOMAIN)
from .stub_protocol import AsyncStubClient, split_addr, OVERLOADED, STALE_SEQUENCE, NOT_MEMBER, STALE_INCARNATION
from .stub_relay import write_status, log


class Trainer:
    def __init__(self, args):
        self.args = args
        self.anchors = json.loads(Path(args.anchors).read_text())
        self.key = load_key(args.key)
        self.pub = public_hex(self.key)
        self.token = json.loads(Path(args.token).read_text())
        self.nonce = time.time_ns()  # STUB total ordering; not a production nonce protocol.
        self.clients = {}
        self.records = {}
        self.floor = 0
        self.lineage = self.anchors['run_id']
        self.state = {'pid': hashlib.sha256(bytes.fromhex(self.pub)).hexdigest()[:16], 'inc': None,
                      'primary': None, 'standbys': [], 'head_seq': 0, 'relays_known': 0,
                      'joined': False, 'failovers': 0, 'rejoins': 0, 'last_error': None, 'bootstrap_only': True}
        if args.state_dir:
            path = Path(args.state_dir) / 'peers.json'
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['lineage'] != self.lineage:
                    raise BadSignature('WRONG_LINEAGE')
                self.floor = saved['floor']
                self.accept_head(saved['bundle'], persist=False, cached=True)

    def status(self):
        write_status(self.args.status_file, self.state)

    def client(self, addr):
        if addr not in self.clients:
            self.clients[addr] = AsyncStubClient(*split_addr(addr), timeout=0.8)
        return self.clients[addr]

    def certify(self, response):
        verify(response['record'], RECORD_DOMAIN)
        record = verify_chain(response['record'], response['role_cert'], response['operator_cert'],
                              self.anchors['root_pub'], role='relay', now=time.time())
        return record

    def accept_head(self, response, persist=True, cached=False):
        head = verify(response['head'], HEAD_DOMAIN)
        verify_chain(response['head'], response['role_cert'], response['operator_cert'],
                     self.anchors['root_pub'], role='head', now=time.time())
        if head['lineage'] != self.lineage:
            raise BadSignature('WRONG_LINEAGE')
        if head['seq'] < self.floor:
            raise BadSignature('HEAD_BELOW_FLOOR')
        if abs(time.time() - head['time']) > 60 and not cached:
            raise BadSignature('HEAD_TIME_SKEW')
        if hashlib.sha256(canonical(head['relay_set'])).hexdigest() != head['relay_set_digest']:
            raise BadSignature('RELAY_SET_DIGEST')
        records = {}
        for signed in head['relay_set']:
            certs = response['certificates'][signed['signer']]
            record = self.certify({'record': signed, **certs})
            for addr in record['public_addrs']:
                records[addr] = record
        self.records = records
        self.floor = head['seq']
        self.state.update(head_seq=self.floor, relays_known=len(records))
        if persist and self.args.state_dir:
            write_status(str(Path(self.args.state_dir) / 'peers.json'),
                         {'lineage': self.lineage, 'floor': self.floor, 'bundle': response})

    async def discover(self, addr):
        client = self.client(addr)
        hello = await client.call('hello')
        if not hello['ok']:
            raise BadSignature('BOOTSTRAP_UNCERTIFIED')
        record = self.certify(hello)
        # Bind the socket candidate to the signed peer, including advertised addresses.
        if addr in self.records and record['peer_id'] != self.records[addr]['peer_id']:
            raise BadSignature('WRONG_PEER_ID')
        response = await client.call('relay_set')
        if not response['ok']:
            raise ConnectionError(response['code'])
        self.accept_head(response)

    async def probe(self):
        async def measure(addr):
            start = time.monotonic()
            try:
                response = await self.client(addr).call('hello')
                record = self.certify(response)
                if record['peer_id'] != self.records[addr]['peer_id']:
                    raise BadSignature('WRONG_PEER_ID')
                return time.monotonic() - start, addr
            except (OSError, ValueError, KeyError, asyncio.TimeoutError):
                return float('inf'), addr
        measurements = await asyncio.gather(*(measure(addr) for addr in self.records))
        return [addr for latency, addr in sorted(measurements) if latency != float('inf')]

    async def join(self, candidates):
        pop = sign(self.key, POP_DOMAIN, {'node_pub': self.pub, 'launch_nonce': self.nonce,
                                        'token_id': self.token['body']['token_id']})
        attempted = set()
        pending = list(candidates)
        while pending:
            addr = pending.pop(0)
            if addr in attempted or addr not in self.records:
                continue
            attempted.add(addr)
            try:
                reply = await self.client(addr).call('join', token=self.token, node_pub=self.pub,
                                                     launch_nonce=self.nonce, pop=pop)
            except (OSError, ValueError, asyncio.TimeoutError):
                continue
            if reply['ok']:
                self.state.update(pid=reply['pid'], inc=reply['inc'], primary=addr, joined=True, last_error=None,
                                  standbys=[a for a in candidates if a != addr][:2])
                return True
            self.state['last_error'] = reply['code']
            if reply['code'] == OVERLOADED:
                pending = [a for a in reply.get('suggestions', []) if a in self.records] + pending
        return False

    def require_rejoin(self):
        if self.state['joined']:
            self.nonce = max(time.time_ns(), self.nonce + 1)
            self.state['joined'] = False

    def loss_remaining(self, loss_since):
        return max(0, self.args.relay_loss_exit_s - (time.monotonic() - loss_since))

    async def recovery_candidates(self, loss_since):
        try:
            return await asyncio.wait_for(self._recovery_candidates(), self.loss_remaining(loss_since))
        except asyncio.TimeoutError:
            return []

    async def _recovery_candidates(self):
        reachable = await self.probe()
        if reachable:
            return reachable
        # Discovery may introduce relays that were absent from our cached head.
        for source in dict.fromkeys([*self.records, self.args.bootstrap]):
            try:
                await self.discover(source)
                reachable = await self.probe()
                if reachable:
                    return reachable
            except (OSError, ValueError, KeyError, asyncio.TimeoutError):
                continue
        return []

    async def run(self):
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        try:
            loss_since = time.monotonic()
            discovered = False
            while not discovered and not stop.is_set():
                for source in dict.fromkeys([*self.records, self.args.bootstrap]):
                    try:
                        await asyncio.wait_for(self.discover(source), self.loss_remaining(loss_since))
                        discovered = True
                        break
                    except (BadSignature, KeyError, TypeError, ValueError) as exc:
                        self.state['last_error'] = 'BOOTSTRAP_UNCERTIFIED'
                        log('bootstrap_uncertified', reason=str(exc))
                        self.status()
                        return 3
                    except (OSError, asyncio.TimeoutError):
                        continue
                if not discovered:
                    self.state['last_error'] = 'NO_REACHABLE_RELAYS'
                    self.status()
                    if time.monotonic() - loss_since >= self.args.relay_loss_exit_s:
                        return 4
                    try:
                        await asyncio.wait_for(stop.wait(), min(0.2, self.args.heartbeat_s))
                    except asyncio.TimeoutError:
                        pass
            if stop.is_set():
                return 0
            candidates = await self.recovery_candidates(loss_since)
            while not candidates and not stop.is_set():
                if time.monotonic() - loss_since >= self.args.relay_loss_exit_s:
                    self.state['last_error'] = 'NO_REACHABLE_RELAYS'
                    self.status()
                    return 4
                await asyncio.sleep(min(0.2, self.args.heartbeat_s))
                candidates = await self.recovery_candidates(loss_since)
            if stop.is_set():
                return 0
            if not await self.join(candidates):
                self.status()
                return 5
            self.status()
            loss_since = None
            seq = progress = errors = 0
            refresh = time.monotonic() + 10
            while not stop.is_set():
                seq += 1
                progress += 1
                try:
                    if not self.state['joined']:
                        raise ConnectionError('REJOIN_REQUIRED')
                    client = self.client(self.state['primary'])
                    reply = await asyncio.wait_for(
                        client.call('heartbeat', pid=self.state['pid'], inc=self.state['inc'],
                                    seq=seq, progress=progress),
                        client.timeout if loss_since is None else min(client.timeout, self.loss_remaining(loss_since)))
                    if not reply['ok']:
                        if reply['code'] in (NOT_MEMBER, STALE_INCARNATION):
                            self.require_rejoin()
                        raise ConnectionError(reply['code'])
                    errors = 0
                    loss_since = None
                    self.state['last_error'] = None
                except (OSError, ValueError, asyncio.TimeoutError) as exc:
                    errors += 1
                    loss_since = loss_since if loss_since is not None else time.monotonic()
                    self.state['last_error'] = str(exc)
                    if errors >= 3 or not self.state['joined']:
                        reachable = await self.recovery_candidates(loss_since)
                        if not self.state['joined']:
                            old_inc = self.state['inc']
                            try:
                                rejoined = await asyncio.wait_for(self.join(reachable), self.loss_remaining(loss_since))
                            except asyncio.TimeoutError:
                                rejoined = False
                            if rejoined:
                                self.state['rejoins'] += 1
                                log('rejoin', pid=self.state['pid'], previous_inc=old_inc, inc=self.state['inc'])
                                seq = progress = errors = 0
                                loss_since = None
                        else:
                            for candidate in reachable:
                                try:
                                    seq += 1
                                    progress += 1
                                    reply = await asyncio.wait_for(
                                        self.client(candidate).call('heartbeat', pid=self.state['pid'],
                                            inc=self.state['inc'], seq=seq, progress=progress),
                                        self.loss_remaining(loss_since))
                                    if not reply['ok']:
                                        if reply['code'] in (NOT_MEMBER, STALE_INCARNATION):
                                            self.require_rejoin()
                                            break
                                        continue
                                    old = self.state['primary']
                                    self.state.update(primary=candidate,
                                                      standbys=[a for a in reachable if a != candidate][:2],
                                                      failovers=self.state['failovers'] + int(old != candidate), last_error=None)
                                    if old != candidate:
                                        log('failover', previous=old, primary=candidate, inc=self.state['inc'])
                                    errors = 0
                                    loss_since = None
                                    break
                                except (OSError, ValueError, asyncio.TimeoutError):
                                    continue
                if loss_since is not None and self.loss_remaining(loss_since) <= 0:
                    self.state['last_error'] = 'NO_REACHABLE_RELAYS'
                    self.status()
                    return 4
                if loss_since is None and time.monotonic() >= refresh:
                    try:
                        await self.discover(self.state['primary'])
                        reachable = await self.probe()
                        self.state['standbys'] = [a for a in reachable if a != self.state['primary']][:2]
                    except (OSError, ValueError, KeyError, asyncio.TimeoutError) as exc:
                        self.state['last_error'] = str(exc)
                    refresh = time.monotonic() + 10
                self.status()
                try:
                    await asyncio.wait_for(stop.wait(), min(self.args.heartbeat_s, self.loss_remaining(loss_since))
                                           if loss_since is not None else self.args.heartbeat_s)
                except asyncio.TimeoutError:
                    pass
            for addr in [self.state['primary'], *self.state['standbys']]:
                try:
                    response = await self.client(addr).call('leave', pid=self.state['pid'], inc=self.state['inc'])
                    if response['ok']:
                        break
                except (OSError, ValueError, asyncio.TimeoutError):
                    pass
            self.state['joined'] = False
            self.status()
            return 0
        finally:
            await asyncio.gather(*(client.close() for client in self.clients.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bootstrap', default=os.environ.get('DYN_BOOTSTRAP'))
    p.add_argument('--token', default=os.environ.get('DYN_JOIN_TOKEN_FILE'))
    for name in ('anchors', 'key', 'status-file'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--heartbeat-s', type=float, default=2)
    p.add_argument('--state-dir')
    p.add_argument('--relay-loss-exit-s', type=float, default=120)
    args = p.parse_args()
    if args.relay_loss_exit_s <= 0:
        p.error('--relay-loss-exit-s must be positive')
    if not args.bootstrap or not args.token:
        p.error('bootstrap and token file are required (flags or DYN_BOOTSTRAP/DYN_JOIN_TOKEN_FILE)')
    try:
        code = asyncio.run(Trainer(args).run())
    except (BadSignature, KeyError, ValueError) as exc:
        write_status(args.status_file, {'joined': False, 'last_error': 'BOOTSTRAP_UNCERTIFIED', 'reason': str(exc), 'bootstrap_only': True})
        code = 3
    raise SystemExit(code)


if __name__ == '__main__':
    main()
