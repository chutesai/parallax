"""Independent process consumer for original CPU causal component evidence.

Trust comes from an external run directory and current native transcripts.
Successful component verification is never whole-run M1 acceptance. This CLI
has no mutation transport, signing key, clock override or supplied peer list.
"""
import argparse
import json
import os
from pathlib import Path
import stat
import time

from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.wire import ids
from mesh.wire.status import DynError,DynStatus as D
from ops.qual.dyn_fin.causal import SignedCutOracle


def read_bytes(path,limit):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as handle:
        meta=os.fstat(handle.fileno())
        require(stat.S_ISREG(meta.st_mode) and 0<meta.st_size<=limit,D.REFUSED_LIMIT)
        raw=handle.read(limit+1)
        require(len(raw)==meta.st_size,D.REFUSED_DIGEST)
        return raw


def external_oracle(run_dir):
    run=Path(run_dir)
    return SignedCutOracle(root_pubkey=read_bytes(run/'root.pub',32),
        cluster_genesis_env=read_bytes(run/'cluster-genesis.cbor',128<<10),
        control_service_cert_env=read_bytes(run/'control-service-cert.cbor',128<<10),
        run_object_env=read_bytes(run/'run-object.cbor',128<<10))


def check(args):
    oracle=external_oracle(args.run_dir)
    deadline=time.monotonic()+oracle.run['limits']['rpc_query_deadline_ms']/1000
    checked=oracle.verify_attested(read_bytes(args.export,MAX_BYTES),deadline=deadline)
    facts=dict(source_head_cid=checked.head_cid.hex(),
        native_subjects=[[pid,inc] for pid,inc in checked.native_subjects])
    if args.stage=='bootstrap':
        from ops.qual.dyn_fin.causal_bootstrap import verify
        facts.update(verify(oracle,checked,participant_id=args.participant_id,deadline=deadline))
    elif args.stage=='work':
        from ops.qual.dyn_fin.causal_work import verify
        require((args.participant_id,1) in checked.native_subjects,D.REFUSED_AUTH)
        work=verify(checked,args.participant_id)
        facts.update(steps=work['steps'],productive_unmasked_tokens=work['productive_unmasked_tokens'],
            numerical_digest=work['numerical_digest'].hex())
    elif args.stage=='progress':
        from ops.qual.dyn_fin.causal_progress import verify
        require(all(path is not None for path in (args.join_request,args.join_reply,args.heartbeat)),D.REFUSED_RECEIPT)
        progress=verify(oracle,checked,participant_id=args.participant_id,
            request=read_bytes(args.join_request,64<<10),reply=read_bytes(args.join_reply,64<<10),
            heartbeat=read_bytes(args.heartbeat,64<<10),deadline=deadline)
        steps = len(progress.range_ids)
        facts.update(participant_id=progress.participant_id,steps=steps,input_tokens=8*steps,productive_unmasked_tokens=7*steps,
            certificate_cid=progress.certificate_cid.hex(),range_ids=list(progress.range_ids),
            completion_cids=[cid.hex() for cid in progress.completion_cids],heartbeat_sequence=progress.heartbeat_sequence,
            numerical_digest=progress.numerical_digest.hex(),
            before_parameters_sha256=ids.sha256(progress.before_parameters).hex(),
            after_parameters_sha256=ids.sha256(progress.after_parameters).hex())
    elif args.stage=='faa':
        from ops.qual.dyn_fin.causal_faa_replay import verify
        replay=verify(oracle,checked,name=args.faa_name,participant_id=args.participant_id,deadline=deadline)
        facts.update(name=replay['name'],weights=list(replay['weights']),
            state_sha256=ids.sha256(replay['state']).hex(),parent_cid=replay['parent_cid'].hex())
    elif args.stage=='install':
        from ops.qual.dyn_fin.causal_install import verify
        require(args.signed_install is not None and args.physical_state is not None,D.REFUSED_RECEIPT)
        installed=verify(oracle,checked,read_bytes(args.signed_install,64<<10),
            read_bytes(args.physical_state,oracle.run['state_paging']['max_state_bytes']),
            participant_id=args.participant_id,deadline=deadline)
        facts.update(state_sha256=ids.sha256(installed['state']).hex(),
            e_head_sha256=ids.sha256(installed['head']).hex())
    elif args.stage in ('handoff','departure'):
        from ops.qual.dyn_fin.causal_handoff import verify
        handoff=verify(checked)
        require(handoff['cut_fold_seq']==2 and (handoff['target_pid'],1) in checked.native_subjects,D.REFUSED_AUTH)
        facts.update(attempt_id=handoff['attempt_id'],state_sha256=handoff['state_digest'].hex())
        if args.stage=='departure':
            from ops.qual.dyn_fin.causal_departure import verify as verify_departure
            require(args.final is not None,D.REFUSED_RECEIPT)
            body,proof=verify_departure(oracle,checked,read_bytes(args.final,64<<10),
                participant_id=args.participant_id,incarnation=1,deadline=deadline)
            for pid in body['pids']:
                try:os.kill(pid,0)
                except ProcessLookupError:continue
                raise DynError(D.REFUSED_STATE,'an original owned PID is still present')
            facts['revoke_id']=proof['revoke_id']
    require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    return facts


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--export',type=Path,required=True)
    parser.add_argument('--stage',choices=('cut','bootstrap','work','progress','faa','install','handoff','departure'),required=True)
    parser.add_argument('--participant-id')
    parser.add_argument('--faa-name',choices=('indexer','router'))
    parser.add_argument('--join-request',type=Path)
    parser.add_argument('--join-reply',type=Path)
    parser.add_argument('--heartbeat',type=Path)
    parser.add_argument('--signed-install',type=Path)
    parser.add_argument('--physical-state',type=Path)
    parser.add_argument('--final',type=Path)
    args=parser.parse_args(argv)
    try:
        facts=check(args)
    except (DynError,FirstContactError,OSError,ValueError) as exc:
        print(json.dumps(dict(stage=args.stage,component_verified=False,acceptance_pass=False,
            refusal=str(exc)[:240]),sort_keys=True))
        return 3
    print(json.dumps(dict(stage=args.stage,component_verified=True,acceptance_pass=False,facts=facts),sort_keys=True))
    return 0


if __name__=='__main__':raise SystemExit(main())
