"""Keyless live native relay observation for the real process controls.

An earlier signed transcript selects the exact original pure read. It never
substitutes for the NEW network response, the original certified route, or
the full current signature/source/lease/fence/floor verifier. This component
does not send a heartbeat, retry an effect, or qualify a whole control.
"""
from dataclasses import dataclass
import ipaddress
import time

from mesh.control import schema as S
from mesh.participant.relay_reads import verify_relay_read
from mesh.participant.rpc import DynRpcClient, multiaddr_hostport
from mesh.runtime.accepted_cut_export import unpack_with_reads
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle


class NativeHealthReadAdvanced(DynError):
    """Only the actual new network read refused its formerly current head."""


class NativeHealthSourcePending(DynError):
    """A fully verified source predates the requested observation boundary."""


def verify_loopback_health_reply(cut, original, reply, *, peer_id, sent_ms, received_ms):
    """Prove that the local relay signed its answer during this Get."""
    require(reply.ok, reply.status, 'the original relay did not answer the new native read')
    request = S.READ_REQUEST_V2.decode(original['request'])
    result = S.READ_RESULT_V2.decode(reply.body)
    verify_relay_read(cut, request, envelope.open_envelope(original['auth'])['_body'],
        result, serving_peer=peer_id, now_ms=time.time_ns()//1_000_000)
    # Both processes use this host's wall clock. A still-fresh signature in
    # the WAL can pass every source and signature check for the same request.
    signed = result['relay_read']
    attestation = envelope.open_envelope(signed)['_body']
    require(signed != S.READ_RESULT_V2.decode(original['result'])['relay_read']
        and sent_ms <= attestation['observed_unix_ms'] <= received_ms,
        D.REFUSED_RECEIPT, 'relay attestation must come from the new loopback health call')


def wait_for_signed_head(oracle, journal, *, after_ms, deadline):
    """Wait locally for the prerequisite journal entry, before starting any RPC."""
    from ops.qual.dyn_fin.causal_fold_journal import _latest
    from ops.qual.dyn_fin.causal_journal import JournalPending

    pending_source = None
    while time.monotonic() < deadline:
        try:
            checkpoint = _latest(journal, limit=oracle.run['retained_head_window'], pending_source=pending_source)
        except JournalPending:
            time.sleep(min(.1, max(0, deadline-time.monotonic())))
            continue
        _, selected, raw = checkpoint
        head, _, reads = unpack_with_reads(raw)
        body = S.CONTROL_HEAD.decode(envelope.verify('control-head', head, oracle.anchors.control_pubkey).body_bytes)
        require(reads and ids.cid(head) == selected and body['run_object_cid'] == ids.cid(oracle.run_env)
            and S.binding_of(body) == oracle.anchors.binding, D.REFUSED_BINDING)
        if body['time_unix_ms'] > after_ms:
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            return  # Scheduling only. The live verifier must consume its own current input.
        pending_source = checkpoint
        time.sleep(min(.1, max(0, deadline-time.monotonic())))
    raise DynError(D.REFUSED_DEADLINE, 'no post-cutoff peer head while the refused heartbeat was fresh')


@dataclass(frozen=True, init=False)
class ObservedRelayHealth:
    checked: object
    source: bytes
    peer_id: bytes
    endpoint: str
    observer_id: str
    native_request: bytes
    native_auth: bytes
    native_result: bytes
    started_ns: int
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use RelayHealthProbe.observe')


class RelayHealthProbe:
    def __init__(self, *, run_dir):
        self.oracle = external_oracle(run_dir)
        run = self.oracle.run
        require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
            and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2,
            D.REFUSED_POLICY)

    def retained_current(self, journal, *, peer_id, observer_id, deadline=None,
            head_after_unix_ms=None):
        """Wait for NEW original native bytes after a real head refusal.

        A fixed historical transcript still refuses. Only the original
        exporter's newly committed journal entry can select another request;
        it receives the remainder of this same original query allocation.
        """
        from ops.qual.dyn_fin.causal_fold_journal import _latest
        from ops.qual.dyn_fin.causal_journal import JournalPending
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(head_after_unix_ms is None or (type(head_after_unix_ms) is int
            and head_after_unix_ms >= 0), D.RECORD_REJECTED)
        pending_source = None
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try:
                checkpoint = _latest(journal, limit=self.oracle.run['retained_head_window'],
                    pending_source=pending_source)
            except JournalPending:
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            _, head, source = checkpoint
            try:
                observed = self.observe(source, peer_id=peer_id, observer_id=observer_id,
                    deadline=end, head_after_unix_ms=head_after_unix_ms, expected_head=head)
            except (NativeHealthReadAdvanced, NativeHealthSourcePending):
                pending_source = checkpoint
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            return observed

    def observe(self, source, *, peer_id, observer_id, deadline=None,
            head_after_unix_ms=None, expected_head=None):
        started = time.monotonic_ns()
        end = started/1e9+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(head_after_unix_ms is None or (type(head_after_unix_ms) is int
            and head_after_unix_ms >= 0), D.RECORD_REJECTED)
        with cbor.decoding_scope():
            checked = self.oracle.verify_attested(source, deadline=end)
            require(expected_head is None or checked.head_cid == expected_head, D.REFUSED_BINDING,
                'original relay health journal cites another signed head')
            require((observer_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
            cut = self.oracle.committed_cut(checked, participant_id=observer_id,
                incarnation=1, deadline=end)
            _live_cut(cut)
            peers = [row for row in cut._relay_candidates()['entries'] if row['peer_id'] == peer_id]
            require(len(peers) == 1, D.NOT_IN_RELAY_SET)
            routes = [row for row in peers[0]['public_endpoints']
                if row['service'] == 'bulk' and row['transport'] == 'tcp']
            require(len(routes) == 1, D.REFUSED_BINDING)
            endpoint = multiaddr_hostport(routes[0]['multiaddr'])
            require(ipaddress.ip_address(endpoint.rsplit(':', 1)[0].strip('[]')).is_loopback,
                D.REFUSED_POLICY)
            _, _, encoded = unpack_with_reads(source)
            reads = [cbor.decode(raw) for raw in encoded]
            reads = [row for row in reads if row['serving_peer'] == peer_id
                and (S.READ_REQUEST_V2.decode(row['request'])['participant_id'],
                    S.READ_REQUEST_V2.decode(row['request'])['incarnation']) == (observer_id, 1)]
            require(len(reads) == 1, D.REFUSED_RECEIPT)
            original = reads[0]
            request = S.READ_REQUEST_V2.decode(original['request'])
            # A proof about a different target does not prove this physical
            # recipient's own current relay eligibility.
            require(request['selector']['peer_id'] == peer_id, D.REFUSED_BINDING)
            _live_cut(cut)
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            # A fresh request can still cite a genuinely current head from
            # BEFORE the stopped rank's cutoff. Keep every original source,
            # route and selector check above; only a NEW original checkpoint
            # can supply the required later head, within this SAME query.
            if head_after_unix_ms is not None:
                head = S.CONTROL_HEAD.decode(envelope.open_envelope(checked.head_env)['body'])
                require(time.monotonic() < end, D.REFUSED_DEADLINE)
                if head['time_unix_ms'] <= head_after_unix_ms:
                    raise NativeHealthSourcePending(D.RETRY_UNAVAILABLE,
                        'original signed head has not crossed the requested observation boundary')
            client = DynRpcClient(endpoint)
            try:
                sent_ms = time.time_ns()//1_000_000
                reply = client.read(original['auth'], original['request'],
                    timeout_s=end-time.monotonic())
                received_ms = time.time_ns()//1_000_000
            finally:
                client.close()
            if reply.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                raise NativeHealthReadAdvanced(reply.status, 'new native export required for current health')
            verify_loopback_health_reply(cut, original, reply, peer_id=peer_id,
                sent_ms=sent_ms, received_ms=received_ms)
            _live_cut(cut)
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            observed = object.__new__(ObservedRelayHealth)
            for key, value in dict(checked=checked, source=source, peer_id=peer_id, endpoint=endpoint,
                    observer_id=observer_id, native_request=original['request'],
                    native_auth=original['auth'], native_result=reply.body,
                    started_ns=started, observed_ns=time.monotonic_ns()).items():
                object.__setattr__(observed, key, value)
            return observed


def main(argv=None):
    import argparse
    import json
    import sqlite3
    from pathlib import Path
    from mesh.node_supervisor.status_codes import FirstContactError
    from mesh.runtime.accepted_cut_export import MAX_BYTES
    from ops.qual.dyn_fin.causal_check import read_bytes
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--export', type=Path)
    source.add_argument('--journal', type=Path)
    parser.add_argument('--peer-id', required=True)
    parser.add_argument('--observer-id', required=True)
    args = parser.parse_args(argv)
    try:
        probe = RelayHealthProbe(run_dir=args.run_dir)
        end = time.monotonic()+probe.oracle.run['limits']['rpc_query_deadline_ms']/1000
        kwargs = dict(peer_id=bytes.fromhex(args.peer_id), observer_id=args.observer_id, deadline=end)
        observed = (probe.observe(read_bytes(args.export, MAX_BYTES), **kwargs) if args.export is not None
            else probe.retained_current(args.journal, **kwargs))
    except (DynError, FirstContactError, OSError, ValueError, sqlite3.Error) as exc:
        print(json.dumps(dict(component_verified=False, live_read_verified=False, work_verified=False,
            acceptance_pass=False, whole_process_control_qualified=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True, live_read_verified=True, work_verified=False,
        acceptance_pass=False, whole_process_control_qualified=False, peer_id=observed.peer_id.hex(),
        observer_id=observed.observer_id, source_head_cid=observed.checked.head_cid.hex())))
    return 0


if __name__ == '__main__': raise SystemExit(main())
