"""Operator drain/stop/status commands. No Leave RPC or trainer store client."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from mesh.runtime.fleet_drain import run_lifecycle
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def main(argv=None, *, lifecycle_factory=None, out=print):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    authorize = sub.add_parser('authorize-cpu',help='root-authorize one immutable trained CPU drain intent')
    authorize.add_argument('--run-dir',type=Path,required=True)
    authorize.add_argument('--root-seed',type=Path,required=True)
    authorize.add_argument('--expiry-unix-ms',type=int,required=True)
    request = sub.add_parser('request', help='existing T-45 authority CLI; arguments follow --')
    request.add_argument('authority_args', nargs=argparse.REMAINDER)
    for name in ('drain', 'stop', 'status'):
        command = sub.add_parser(name)
        command.add_argument('--participant-id', required=True)
        command.add_argument('--incarnation', type=int, required=True)
        command.add_argument('--timeout-s', type=float, default=60)
        command.add_argument('--volume',type=Path)
        command.add_argument('--run-dir',type=Path,help='external trusted signed run for final departure')
        command.add_argument('--causal-export',type=Path,help='current full native-attested adopter cut')
    args = parser.parse_args(argv)
    try:
        if args.command == 'authorize-cpu':
            from mesh.runtime.cpu_drain_order import authorize,verify,FILENAME
            from mesh.control import schema as S
            from mesh.wire import envelope
            from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
            root=(args.run_dir/'root.pub').read_bytes()
            cert=envelope.verify('control-service-cert',
                (args.run_dir/'control-service-cert.cbor').read_bytes(),root)
            raw=(args.run_dir/'run-object.cbor').read_bytes()
            run=S.RUN_OBJECTS.decode(envelope.verify('run-object',raw,cert.body['subject_pubkey']).body_bytes)
            if args.expiry_unix_ms <= time.time_ns()//1_000_000:
                raise DynError(D.REFUSED_DEADLINE,'original intent expiry must be in the future')
            signed=authorize(raw,root_seed=args.root_seed.read_bytes(),expiry_unix_ms=args.expiry_unix_ms)
            verify(signed,run=run,run_env=raw,root_pubkey=root)
            destination=args.run_dir/FILENAME
            if destination.exists() and destination.read_bytes() != signed:
                raise DynError(D.PAYLOAD_FORK,'the original root intent cannot be replaced')
            atomic_write(destination,signed)
            out(json.dumps(dict(status=D.OK.name,intent=str(destination),clean_leave=False),sort_keys=True))
            return 0
        if args.command == 'request':
            # Existing authority owns durable replay journal, candidate/root
            # validation, T-45, publication and UNKNOWN_COMMIT resolution.
            from ops.fleet.push_runtime_controls import build_parser, main as authority_main
            forwarded = list(args.authority_args)
            if forwarded[:1] == ['--']:
                forwarded.pop(0)
            parsed = build_parser().parse_args(['--dyn', *forwarded])
            if parsed.command not in ('order', 'resubmit', 'receipt'):
                raise DynError(D.REFUSED_STATE, 'request requires order, resubmit, or receipt')
            if parsed.command == 'order' and (parsed.action not in ('drain', 'stop') or parsed.participant_id == '*'):
                raise DynError(D.REFUSED_STATE, 'exact participant drain/stop order required')
            return authority_main(['--dyn', *forwarded], out=out)
        if not ids.is_hex64(args.participant_id) or args.incarnation <= 0:
            raise DynError(D.WRONG_INCARNATION, 'exact participant identity required')
        if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
            raise DynError(D.REFUSED_DEADLINE, 'positive finite timeout required')
        deadline = time.monotonic() + args.timeout_s
        if lifecycle_factory is None:
            from mesh.node_supervisor import supervisor
            lifecycle_factory = getattr(supervisor, 'drain_lifecycle', None)
        if not callable(lifecycle_factory):
            raise DynError(D.RETRY_UNAVAILABLE, 'supervisor drain_lifecycle mount unavailable')
        adapter = lifecycle_factory(command=args.command, participant_id=args.participant_id,
                                    incarnation=args.incarnation, deadline=deadline,
                                    **({} if args.volume is None else dict(volume=args.volume)),
                                    **({} if args.run_dir is None else dict(run_dir=args.run_dir)),
                                    **({} if args.causal_export is None else dict(causal_export=args.causal_export)))
        if getattr(adapter,'remote',False):
            result=adapter.status(deadline=deadline) if args.command == 'status' else adapter.run(deadline=deadline)
            out(json.dumps(result,sort_keys=True))
            return 0
        if (adapter.provider.pid, adapter.provider.inc) != (args.participant_id, args.incarnation):
            raise DynError(D.WRONG_INCARNATION, 'supervisor drain target differs')
        if args.command == 'status':
            state = adapter.provider.observe(deadline=deadline, record=False)
            out(json.dumps(dict(status=D.OK.name, held_blocks=[] if state is None else list(state.held_blocks),
                states=[] if state is None else [list(row) for row in state.states],
                handoff_complete=False if state is None else state.complete, clean_leave=False), sort_keys=True))
            return 0
        out(json.dumps(run_lifecycle(adapter, deadline=deadline), sort_keys=True))
        return 0
    except DynError as exc:
        out(json.dumps(dict(status=exc.status.name, detail=str(exc), clean_leave=False,
                            authorization_lost=False), sort_keys=True))
        return 3
    except KeyboardInterrupt:
        out(json.dumps(dict(status=D.RETRY_UNAVAILABLE.name, detail='cancelled; retain drain state',
                            clean_leave=False), sort_keys=True))
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
