"""Capacity-triggered, same-run checkpoint retention after a durable fleet commit.

This never scans sibling runs and never deletes the committed cut or anything
newer. Only a quiescent rank-zero checkpoint preparation phase may call reclaim.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import struct

from .checkpoint_capacity import capacity_plan, structural_cut, record_verified_cut, prune_verified_older


def validate_rank(path, rank, step):
    """Validate actual serialized state and every fast-blob reference on CPU.

    No CUDA context, optimizer replay, or file mutation. Hash binding and stable
    file identity are applied by record_verified_cut after all ranks pass.
    """
    import torch
    path=Path(path)
    data=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if data.get('completed_step')!=step or not data.get('model') or not data.get('optimizer') or not data.get('rng_state'):
        raise ValueError('checkpoint missing complete training state')
    federated=data.get('federated_relora',{})
    if not isinstance(federated,dict) or not federated.get('owned_masters') or not federated.get('optimizer'):
        raise ValueError('checkpoint missing full-rank owner masters or optimizer')
    blob=Path(str(path)+'.fastblob')
    with blob.open('rb') as stream:
        from .fast_shard_format import MAGIC_V1, MAGIC_V2, validate_index
        magic=stream.read(len(MAGIC_V1))
        if magic not in (MAGIC_V1,MAGIC_V2):raise ValueError('invalid fast shard header')
        size=struct.unpack('<Q',stream.read(8))[0]
        if not 0<size<100_000_000:raise ValueError('invalid fast shard index size')
        index=json.loads(stream.read(size));base=stream.tell()
        end=base+validate_index(index,version=1 if magic==MAGIC_V1 else 2)
        if blob.stat().st_size!=end+32:raise ValueError('truncated or trailing fast shard bytes')
        stream.seek(end)
        if stream.read(32).decode()!=data.get('__fast_pair_nonce__'):raise ValueError('fast pair nonce mismatch')
    def walk(value):
        if isinstance(value,dict):
            for item in value.values():walk(item)
        elif isinstance(value,(tuple,list)):
            if len(value)==2 and isinstance(value[0],str) and value[0]=='__FAST_TENSOR__':
                if value[1] not in index:raise ValueError('unresolved fast tensor')
            else:
                for item in value:walk(item)
    walk(data)
    return True


def reclaim_before_save(directory, *, committed_step, expected_ranks=8, writers_quiesced=False, validator=None):
    """Rank zero only; caller has joined prior writes and holds every writer.

    A structurally complete uncommitted newer cut is NOT a deletion authority.
    The retained exact fleet-committed cut must exist locally and validate.
    """
    if not writers_quiesced:raise ValueError('checkpoint writers must be quiesced')
    directory=Path(directory)
    if committed_step is None or int(committed_step)<0:
        return {'removed':[],'reason':'no_verified_commit_floor'}
    committed_step=int(committed_step)
    keep=structural_cut(directory,committed_step,expected_ranks)
    if not keep:return {'removed':[],'reason':'committed_cut_not_local_complete'}
    older=[]
    for marker in directory.glob('.wave_attempt_*'):
        try:step=int(marker.name.rsplit('_',1)[1])
        except ValueError:continue
        if step<committed_step and structural_cut(directory,step,expected_ranks):older.append(step)
    if not older:return {'removed':[],'reason':'no_older_complete_cuts'}
    validator=validate_rank if validator is None else validator
    # Validate the retained cut first. A malformed cut never authorizes cleanup.
    record_verified_cut(directory,committed_step,validator,expected_ranks)
    for step in sorted(older):record_verified_cut(directory,step,validator,expected_ranks)
    result=prune_verified_older(directory,committed_step)
    result['reason']='older_verified_same_run_cuts_pruned'
    return result
