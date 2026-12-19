"""Keyless real-process replay probe of an ORIGINAL completed G Issue.

Only a range independently replayed from the signed G3 source may be probed;
the probe cannot request new work. An operator supplies an original RpcAuth,
never a signing callback/key. Dial only a certified run's loopback bulk route,
then verify a real native signed read from that SAME endpoint after the call.
Unsigned RPC statuses are retained only as this process's transport history.
T03/T06 and the registered PID-owner exit remain separate M1 premises.
"""
import argparse
from dataclasses import dataclass
import ipaddress
import json
from pathlib import Path
import sqlite3
import stat
import time

import grpc

from mesh.control import schema as S
from mesh.data.grants import RANGE
from mesh.data.trainer import GrpcGrantTransport
from mesh.identity.signing import _rpc_schema
from mesh.node_supervisor.status_codes import FirstContactError
from mesh.participant.rpc import DynRpcClient, multiaddr_hostport
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
from ops.qual.dyn_fin.causal_departure_journal import ObservedDeparture
from ops.qual.dyn_fin.causal_work import verify as verify_work
from ops.qual.dyn_fin.causal_journal import JournalPending, journal_read_pending
from ops.qual.dyn_fin.causal_relay_health import verify_loopback_health_reply
from ops.qual.dyn_fin.m1 import CleanupIncomplete


class NativeReadAdvanced(DynError):
    """The real native Get refused its old source; it supplied no health.

    Only that transport boundary raises this distinction. Signature, G,
    source, receipt, authority and deadline refusals remain terminal.
    """

    def __init__(self, status, peer_id):
        super().__init__(status, 'original native read needs a new exported source')
        self.peer_id = peer_id


def drain_recipient(checked, cut):
    # Choose once, before the Issue. Only a retained read by this adopter
    # about its own serving replica can be repeated on the same endpoint.
    members = {row['peer_id'] for row in cut._relay_candidates()['entries']}
    require(members, D.NOT_IN_RELAY_SET)
    peers = []
    for raw in checked.native_reads:
        item = cbor.decode(raw)
        request = S.READ_REQUEST_V2.decode(item['request'])
        serving = item['serving_peer']
        if (serving in members and request['selector']['peer_id'] == serving
                and (request['participant_id'], request['incarnation']) == (cut.participant_id, cut.incarnation)):
            peers.append(serving)
    require(peers, D.REFUSED_RECEIPT, 'no original adopter health request for its physical recipient')
    return min(peers)


class IssueNotRetained(JournalPending):
    """The donor journal has no original transport wrapper yet."""


class IssueJournalBusy(JournalPending):
    """SQLite could not open a read snapshot of the original wrappers."""


class _IssueResponseChannel:
    """Keep the bytes delivered to the generated Issue response parser."""

    def __init__(self, channel):
        self.channel = channel
        self.response = None

    def unary_unary(self, method, *, response_deserializer, **options):
        def read_issue(raw):
            reply = response_deserializer(raw)
            self.response = raw
            return reply

        parser = read_issue if method == '/mesh.dyn.v1.DynGrant/Issue' else response_deserializer
        return self.channel.unary_unary(method, response_deserializer=parser, **options)


def verify_issue_denial(raw, status_name):
    from google.protobuf.message import DecodeError
    from mesh.runtime.backbone import dyn_pb2

    try:
        reply = dyn_pb2.StatusReply.FromString(raw)
    except DecodeError as exc:
        raise DynError(D.REFUSED_RECEIPT, 'invalid Issue response frame') from exc
    require(reply.status in (D.INCARNATION_STALE, D.REFUSED_AUTH)
        and D(reply.status).name == status_name and not reply.body,
        D.REFUSED_RECEIPT, 'Issue response differs from the observed drain refusal')


def verified_issue(run, request, auth):
    """Authenticate the retained donor's original Issue body and RPC wrapper."""
    pid = run['cpu_ownership']['initial_holder']
    subject = next(s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid)
    body = cbor.decode(request)
    require(type(body) is dict and set(body) == {'participant_id', 'incarnation', 'request_seq'}
        and type(body['participant_id']) is str and type(body['incarnation']) is int
        and type(body['request_seq']) is int and 0 <= body['request_seq'] < 1 << 64
        and (body['participant_id'], body['incarnation']) == (pid, 1), D.REFUSED_BINDING)
    signed = envelope.verify('rpc-auth', auth, subject['node_pubkey']).body
    _rpc_schema(signed)  # Original closed wrapper schema; no live-key assertion.
    require(S.binding_of(signed) == S.binding_of(run)
        and (signed['participant_id'], signed['incarnation'], signed['method']) == (pid, 1, 'Issue')
        and signed['payload_digest'] == ids.sha256(request)
        and signed['package_digest'] in [p['digest'] for p in run['packages']]
        and signed['protocol_version'] == 1, D.REFUSED_BINDING)
    return body


def retained_issue(journal, run):
    """Read bounded original wrappers; no key, signer or success flag input."""
    from mesh.runtime.cpu_lifecycle import work_policy
    work_policy(run)
    path = Path(journal).absolute()
    try: before = path.lstat()
    except FileNotFoundError as exc: raise IssueNotRetained('original Issue wrapper journal absent') from exc
    require(stat.S_ISREG(before.st_mode) and before.st_size <= 4 << 30, D.REFUSED_LIMIT)
    if not before.st_size: raise IssueNotRetained('original Issue wrapper journal not initialized')
    db = None
    try:
        db = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.05)
        db.execute('PRAGMA query_only=ON'); db.execute('PRAGMA trusted_schema=OFF'); db.execute('BEGIN')
        table = db.execute("SELECT name,type FROM sqlite_master WHERE name='trainer_cpu_grant_probe'").fetchall()
        if not table: raise IssueNotRetained('original Issue wrappers not retained')
        require(table == [('trainer_cpu_grant_probe', 'table')], D.RECORD_REJECTED)
        count = S.cpu_qualification_steps(run)
        lengths = db.execute('SELECT request_seq,length(request),length(auth) '
            'FROM trainer_cpu_grant_probe ORDER BY request_seq LIMIT ?', (count+1,)).fetchall()
        require(len(lengths) <= count and len({row[0] for row in lengths}) == len(lengths), D.REFUSED_LIMIT)
        if not lengths: raise IssueNotRetained('original Issue wrapper absent')
        for seq, raw_size, auth_size in lengths:
            require(type(seq) is str and len(seq) == 20 and seq.isascii() and seq.isdigit()
                and type(raw_size) is int and 0 < raw_size <= 4096
                and type(auth_size) is int and 0 < auth_size <= 4096, D.REFUSED_LIMIT)
        rows = db.execute('SELECT request_seq,request,auth FROM trainer_cpu_grant_probe ORDER BY request_seq LIMIT ?', (count+1,)).fetchall()
        require(len(rows) == len(lengths), D.PAYLOAD_FORK)
        for (seq, raw, auth), sizes in zip(rows, lengths, strict=True):
            require(type(raw) is bytes and type(auth) is bytes and (seq, len(raw), len(auth)) == sizes,
                D.REFUSED_RECEIPT)
            body = verified_issue(run, raw, auth)
            require(seq == f"{body['request_seq']:020d}", D.REFUSED_BINDING)
        after = path.lstat()
        require(stat.S_ISREG(after.st_mode) and (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino), D.REFUSED_AUTH)
        return rows[0][1:]
    except sqlite3.OperationalError as exc:
        if journal_read_pending(exc):
            raise IssueJournalBusy('original Issue wrapper commit in progress') from exc
        raise
    finally:
        if db is not None: db.close()


@dataclass(frozen=True, init=False)
class ObservedGrantProbe:
    checked: object
    source: bytes
    request: bytes
    auth: bytes
    issue_response: bytes
    peer_id: bytes
    native_request: bytes
    native_auth: bytes
    native_result: bytes
    status: D
    issue_started_ns: int
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use GrantProbe.observe')


@dataclass(frozen=True, init=False)
class ObservedDepartureDenial:
    departure: object
    probe: object
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use GrantProbe.departure')


class GrantProbe:
    def __init__(self, *, run_dir):
        self.oracle = external_oracle(run_dir)
        self.original_issue = None

    def pin_issue(self, journal, *, deadline=None):
        """Keep the first authenticated request and RpcAuth observed by this probe."""
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try:
                current = retained_issue(journal, self.oracle.run)
                break
            except IssueJournalBusy:
                # Retry only the local read, including after the real Issue and Get.
                time.sleep(min(.01, max(0, end-time.monotonic())))
            except IssueNotRetained as exc:
                if self.original_issue is None:
                    raise
                raise DynError(D.PAYLOAD_FORK, 'original Issue wrapper disappeared') from exc
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        if self.original_issue is None:
            self.original_issue = current
        require(self.original_issue == current, D.PAYLOAD_FORK, 'original Issue wrapper changed')
        return current

    def retained(self, source, journal, *, peer_id, observer_id, deadline=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        request, auth = retained_issue(journal, self.oracle.run)
        # This original consumer still independently proves completed G3,
        # sends the real original request, then checks native relay health.
        return self.observe(source, request, auth, peer_id=peer_id, observer_id=observer_id, deadline=end)

    def retained_departure(self, departed, source, journal, *, peer_id, deadline=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        request, auth = retained_issue(journal, self.oracle.run)
        return self.departure(departed, source, request, auth, peer_id=peer_id, deadline=end)

    def retained_current(self, journal, source_journal, *, observer_id, peer_id=None,
            departed=None, deadline=None):
        """Observe a NEW authentic source after a real native head advance.

        The original completed Issue bytes never change. No old native proof
        is refreshed or retried as health: another source must come from the
        live original exporter, and ALL consumers repeat within ONE budget.
        """
        from ops.qual.dyn_fin.causal_fold_journal import _latest
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(departed is None or (type(departed) is ObservedDeparture
            and departed.target_pid == observer_id), D.REFUSED_AUTH)
        require(departed is None or self.original_issue is not None, D.REFUSED_RECEIPT,
            'original Issue was not observed during donor training')
        original = self.pin_issue(journal, deadline=end)
        pending_source = None
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try:
                checkpoint = _latest(source_journal, limit=self.oracle.run['retained_head_window'],
                    pending_source=pending_source)
            except JournalPending:
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            _, head, source = checkpoint
            self.pin_issue(journal, deadline=end)
            try:
                with cbor.decoding_scope():
                    if departed is None:
                        observed = self._observe(source, *original, peer_id=peer_id,
                            observer_id=observer_id, deadline=end, expected_head=head)
                    else:
                        observed = self._departure(departed, source, *original, peer_id=peer_id,
                            deadline=end, expected_head=head)
            except NativeReadAdvanced as advanced:
                # Only the identical previously checked row may wait for a
                # successor. Keep the first physical recipient and deadline.
                peer_id = advanced.peer_id
                pending_source = checkpoint
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            self.pin_issue(journal, deadline=end)
            return observed

    def observe(self, source, request, auth, *, peer_id, observer_id, deadline=None):
        # One original observation owns only immutable decode/hash work.
        # Native, G replay, signatures, live fences and the real wire health
        # probe still run under the caller's unchanged original deadline.
        with cbor.decoding_scope():
            return self._observe(source, request, auth, peer_id=peer_id,
                observer_id=observer_id, deadline=deadline)

    def _departure_source(self, source, departed, *, deadline):
        """Check the original donor work while the adopter's departure proof is verified."""
        from concurrent.futures import ThreadPoolExecutor
        from mesh.runtime.cpu_departure_evidence import verify
        first = self.oracle.verify_attested(source, deadline=deadline)
        pid = self.oracle.run['cpu_ownership']['initial_holder']
        require(departed.donor_pid == pid, D.REFUSED_AUTH)

        def replay():
            with cbor.decoding_scope():
                return verify_work(first, pid)

        with ThreadPoolExecutor(1, thread_name_prefix='retired-grant-replay') as worker:
            work = worker.submit(replay)
            verify(self.oracle, first, departed.final, participant_id=pid, incarnation=1, deadline=deadline)
            # Repeat the native signature, clock, accepted floor and subject
            # checks after departure validation. Bind the independent work
            # to these exact physical bytes before any Issue or health call.
            current = self.oracle.verify_attested(source, deadline=deadline)
            require((current.run_env, current.head_env, current.native_source_digest)
                == (first.run_env, first.head_env, first.native_source_digest), D.REFUSED_BINDING)
            result = work.result()
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        return current, result

    def _observe(self, source, request, auth, *, peer_id, observer_id, deadline=None,
            require_denial=False, expected_head=None, departed=None):
        run = self.oracle.run
        end = time.monotonic()+run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        if departed is None:
            checked = self.oracle.verify_attested(source, deadline=end)
        else:
            checked, work = self._departure_source(source, departed, deadline=end)
        require(expected_head is None or checked.head_cid == expected_head, D.REFUSED_BINDING,
            'original grant probe journal cites another signed head')
        require((observer_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
        cut = self.oracle.committed_cut(checked, participant_id=observer_id, incarnation=1, deadline=end)
        _live_cut(cut)
        pid = run['cpu_ownership']['initial_holder']
        body = verified_issue(run, request, auth)
        if departed is None:
            work = verify_work(checked, pid)
        grants = [RANGE.decode(S.CPU_WORK_RESULT.decode(raw)['grant_bytes'])
            for (domain, _, key), raw in checked.rows.items()
            if domain == 'grants' and key.startswith('cpu-work/')
            and S.CPU_WORK_RESULT.decode(raw)['participant_id'] == pid]
        selected = [g for g in grants if g['request_seq'] == body['request_seq']]
        require(len(selected) == 1 and selected[0]['range_id'] in work['range_ids'], D.REFUSED_RECEIPT,
            'probe must replay one original fully completed G3 Issue')
        grant = selected[0]
        require(request == cbor.encode({key: grant[key] for key in
            ('participant_id', 'incarnation', 'request_seq')}), D.REFUSED_BINDING,
            'the probe must preserve every original Issue body byte')
        if peer_id is None:
            peer_id = drain_recipient(checked, cut)
        replicas = [r for r in cut._relay_candidates()['entries'] if r['peer_id'] == peer_id]
        require(len(replicas) == 1, D.NOT_IN_RELAY_SET)
        endpoints = [e for e in replicas[0]['public_endpoints'] if e['service'] == 'bulk' and e['transport'] == 'tcp']
        require(len(endpoints) == 1, D.REFUSED_BINDING)
        endpoint = multiaddr_hostport(endpoints[0]['multiaddr'])
        # The finishing lane is explicitly local-only. Production fleet
        # routes are not probed by this CPU qualification component.
        require(ipaddress.ip_address(endpoint.rsplit(':', 1)[0].strip('[]')).is_loopback, D.REFUSED_POLICY)
        reads = [cbor.decode(raw) for raw in checked.native_reads]
        reads = [r for r in reads if r['serving_peer'] == peer_id
            and S.READ_REQUEST_V2.decode(r['request'])['participant_id'] == observer_id]
        require(len(reads) == 1, D.REFUSED_RECEIPT)
        native = reads[0]
        health_request = S.READ_REQUEST_V2.decode(native['request'])
        require(health_request['incarnation'] == 1 and health_request['selector']['peer_id'] == peer_id,
            D.REFUSED_BINDING, 'health read must cover the relay receiving the retired Issue')
        def original_auth(method, raw):
            require(method == 'Issue' and raw == request, D.PAYLOAD_FORK)
            return auth
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        channel = grpc.insecure_channel(endpoint)
        client = DynRpcClient(endpoint)
        try:
            capture = _IssueResponseChannel(channel)
            transport = GrpcGrantTransport(capture, original_auth, timeout_s=end-time.monotonic())
            issue_started_ns = time.monotonic_ns()
            result = transport('Issue', body)  # Exactly one real original wire call.
            require(type(capture.response) is bytes, D.REFUSED_RECEIPT, 'missing original Issue response')
            require(result.status in (D.OK, D.IDEMPOTENT_REPLAY, D.INCARNATION_STALE, D.REFUSED_AUTH), result.status)
            if require_denial:
                # A later stale health read can select a new source. It must
                # never erase an already observed post-departure authorization.
                require(result.status in (D.INCARNATION_STALE, D.REFUSED_AUTH), D.REFUSED_AUTH,
                    'original retired donor request was still authorized')
            if result.ok:
                expected = dict(v=1, range_id=grant['range_id'], served=grant['issued_clock'],
                    issued_clock=grant['issued_clock'], clock_seq=grant['clock_seq'],
                    aggregate_seq=grant['clock_seq'], shard=0)
                require(result.body == expected, D.REFUSED_RECEIPT)
            sent_ms = time.time_ns()//1_000_000
            reply = client.read(native['auth'], native['request'], timeout_s=end-time.monotonic())
            received_ms = time.time_ns()//1_000_000
            if reply.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                raise NativeReadAdvanced(reply.status, peer_id)
            verify_loopback_health_reply(cut, native, reply, peer_id=peer_id,
                sent_ms=sent_ms, received_ms=received_ms)
        finally:
            client.close(); channel.close()
        # The adopter's session can expire while the two real RPCs are in flight.
        _live_cut(cut)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        observed = object.__new__(ObservedGrantProbe)
        for key, value in dict(checked=checked, source=source, request=request, auth=auth,
                issue_response=capture.response, peer_id=peer_id, native_request=native['request'],
                native_auth=native['auth'],
                native_result=reply.body, status=result.status, issue_started_ns=issue_started_ns,
                observed_ns=time.monotonic_ns()).items():
            object.__setattr__(observed, key, value)
        return observed

    def departure(self, departed, source, request, auth, *, peer_id, deadline=None):
        # The complete departure consumer and the real denial must consume
        # the same bytes without retaining any authority between calls.
        with cbor.decoding_scope():
            return self._departure(departed, source, request, auth,
                peer_id=peer_id, deadline=deadline)

    def _departure(self, departed, source, request, auth, *, peer_id, deadline=None, expected_head=None):
        require(type(departed) is ObservedDeparture, D.REFUSED_AUTH,
            'original same-process complete T03/T06 observation required')
        require(departed.checked.run_env == self.oracle.run_env, D.WRONG_RUN)
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        # Repeat the current target/root/full departure consumer before ANY
        # new probe. A revoked lease by itself cannot qualify T03/T06.
        observed = self._observe(source, request, auth, peer_id=peer_id, observer_id=departed.target_pid,
            deadline=end, require_denial=True, expected_head=expected_head, departed=departed)
        bound = object.__new__(ObservedDepartureDenial)
        for key, value in dict(departure=departed, probe=observed,
                observed_ns=time.monotonic_ns()).items(): object.__setattr__(bound, key, value)
        return bound


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('run-dir', 'export'):
        parser.add_argument('--'+flag, type=Path, required=True)
    original = parser.add_mutually_exclusive_group(required=True)
    original.add_argument('--request', type=Path)
    original.add_argument('--journal', type=Path)
    parser.add_argument('--rpc-auth', type=Path)
    parser.add_argument('--peer-id', required=True)
    parser.add_argument('--observer-id', required=True)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--target-journal', type=Path)
    args = parser.parse_args(argv)
    if (args.final is None) != (args.target_journal is None):
        parser.error('--final and --target-journal must be supplied together')
    try:
        probe = GrantProbe(run_dir=args.run_dir)
        end = time.monotonic()+probe.oracle.run['limits']['rpc_query_deadline_ms']/1000
        source = read_bytes(args.export, MAX_BYTES)
        departed = None
        if args.final is not None:
            from ops.qual.dyn_fin.causal_departure_journal import DepartureObserver
            departed = DepartureObserver(run_dir=args.run_dir, journal=args.target_journal,
                final=args.final, participant_id=args.observer_id).poll(deadline=end)
        if args.journal is not None:
            require(args.rpc_auth is None, D.REFUSED_BINDING)
            if departed is None:
                observed = probe.retained(source, args.journal, peer_id=bytes.fromhex(args.peer_id),
                    observer_id=args.observer_id, deadline=end)
            else:
                bound = probe.retained_departure(departed, source, args.journal,
                    peer_id=bytes.fromhex(args.peer_id), deadline=end)
                observed = bound.probe
        else:
            require(args.rpc_auth is not None, D.REFUSED_BINDING)
            request, auth = read_bytes(args.request, 64 << 10), read_bytes(args.rpc_auth, 4096)
            if departed is None:
                observed = probe.observe(source, request, auth,
                    peer_id=bytes.fromhex(args.peer_id), observer_id=args.observer_id, deadline=end)
            else:
                observed = probe.departure(departed, source, request, auth,
                    peer_id=bytes.fromhex(args.peer_id), deadline=end).probe
    except (DynError, FirstContactError, OSError, ValueError, sqlite3.Error, JournalPending, CleanupIncomplete) as exc:
        print(json.dumps(dict(component_verified=False, acceptance_pass=False, refusal=str(exc)[:240])))
        return 3
    result = dict(component_verified=True, acceptance_pass=False, status=observed.status.name,
        source_head_cid=observed.checked.head_cid.hex(), request_cid=ids.cid(observed.request).hex(),
        post_departure_control_qualified=False)
    if departed is not None: result['departure_component_verified'] = True
    print(json.dumps(result))
    return 0


if __name__ == '__main__': raise SystemExit(main())
