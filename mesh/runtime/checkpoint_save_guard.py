"""All-local-rank storage failure votes for a checkpoint save, with no CUDA init.

Each phase ends in exactly one vote even if one writer raises. Recoverable disk
errors skip the checkpoint, while model/optimizer programming errors still fail.
The caller retains ownership of lane reopen/commit and the previous checkpoint.
"""
from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path
import uuid
from .checkpoint_capacity import capacity_plan, classify_storage_error, assert_new_attempt, discard_aborted_attempt


class CheckpointCapacitySkip(Exception):
    pass


@dataclass
class PhaseResult:
    ok: bool
    value: object = None
    reason: str = ''


def storage_phase(operation, *, world_size=1, device='cpu', group=None):
    """Every rank calls once, including ranks with a no-op operation this wave."""
    failure=None;kind=0;value=None
    try:
        if operation is not None:value=operation()
    except Exception as error:
        failure=error
        kind=1 if isinstance(error,CheckpointCapacitySkip) or classify_storage_error(error) else 2
    if world_size>1:
        import torch
        import torch.distributed as dist
        vote=torch.tensor(kind,dtype=torch.int32,device=device)
        dist.all_reduce(vote,op=dist.ReduceOp.MAX,group=group)
        collective_kind=int(vote.item())
    else:collective_kind=kind
    if collective_kind==2:
        if failure is not None and kind==2:raise failure
        raise RuntimeError('peer checkpoint writer raised a non-storage error')
    if collective_kind==1:
        return PhaseResult(False,reason=(str(failure) if isinstance(failure,CheckpointCapacitySkip) else classify_storage_error(failure) or type(failure).__name__) if failure else 'peer_storage_failure')
    return PhaseResult(True,value=value)


def check_capacity(directory, *, expected_ranks=8, reference_directory=None,
                   initial_wave_bytes=None, reserve_bytes=8<<30, growth_factor=1.10,
                   reclaim_same_run=False, committed_step=None, writers_quiesced=False, archive_manager=None):
    if archive_manager is not None and archive_manager.busy():
        raise CheckpointCapacitySkip('checkpoint_archive_in_progress')
    baseline=initial_wave_bytes
    if reference_directory:
        # Reference is read-only sizing evidence, NEVER a cleanup destination.
        prior=capacity_plan(reference_directory,expected_ranks=expected_ranks,reserve_bytes=0,growth_factor=1.0)
        measured=prior.get('latest_complete_bytes')
        if measured:baseline=max(int(baseline or 0),int(measured))
    result=capacity_plan(directory,expected_ranks=expected_ranks,reserve_bytes=reserve_bytes,
                         growth_factor=growth_factor,initial_wave_bytes=baseline)
    if not result['can_save'] and reclaim_same_run and committed_step is not None:
        from .checkpoint_retention import reclaim_before_save
        try:
            reclaimed=reclaim_before_save(directory,committed_step=committed_step,
                expected_ranks=expected_ranks,writers_quiesced=writers_quiesced)
        except Exception as error:
            # Invalid/corrupt old state is never permission to delete it. A
            # cleanup refusal is a skipped save, not destruction of live RAM.
            raise CheckpointCapacitySkip('checkpoint_reclamation_refused:'+type(error).__name__) from error
        result=capacity_plan(directory,expected_ranks=expected_ranks,reserve_bytes=reserve_bytes,
                             growth_factor=growth_factor,initial_wave_bytes=baseline)
        result['reclamation']=reclaimed
    if not result['can_save']:
        raise CheckpointCapacitySkip(result['reason'])
    return result


def create_attempt(directory,step):
    """Refuse replacing any existing attempt; publish one fsynced wave identity."""
    directory=Path(directory);assert_new_attempt(directory,step)
    attempt=uuid.uuid4().hex
    marker=directory/f'.wave_attempt_{int(step):07d}'
    tmp=marker.with_name(marker.name+'.'+attempt+'.tmp')
    try:
        with tmp.open('x') as stream:
            stream.write(attempt);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,marker)
        fd=os.open(directory,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:tmp.unlink(missing_ok=True)
    return attempt


def cleanup_aborted(directory,step,*,attempt=None,expected_ranks=8):
    """Rank zero only, AFTER the collective phase vote quiesced every writer.

    No marker means the initialization phase failed before any shard write.
    A complete cut is never deleted, even if a final fsync reported an error.
    """
    directory=Path(directory);marker=directory/f'.wave_attempt_{int(step):07d}'
    if not marker.exists():return {'removed':[],'reason':'no_published_attempt'}
    if marker.is_symlink():raise ValueError('symlinked attempt marker')
    if not attempt or marker.read_text().strip()!=attempt:
        raise ValueError('this process does not own the aborted attempt')
    return discard_aborted_attempt(directory,step,attempt,
        expected_ranks=expected_ranks,writers_quiesced=True)


def storage_only_abstention(nodes):
    """Only explicit signed storage reasons may bypass the ordinary failure streak."""
    return bool(nodes) and all(isinstance(reason,str) and reason.startswith('checkpoint_storage:') for reason in nodes.values())


def abstain_storage_commit(coordinator, step, error, *, already_committed=False):
    """Handle only explicit local storage faults in manifest/CAS publication.

    Remote protocol, integrity, transport, and programming errors are not mapped
    to storage abstentions. A second storage error publishing the abstention is
    visible in the return value; it must not destroy the live owner state.
    """
    reason=classify_storage_error(error)
    if reason is None:
        return None
    if already_committed:
        # A diagnostic write after a successful commit cannot revoke that cut.
        coordinator._bg_commit_failed=None
        coordinator._bg_commit_abstain_streak=0
        return {'step':int(step),'reason':reason,'committed':True,'abstain_published':False}
    coordinator._bg_commit_storage_skipped=int(step)
    coordinator._bg_commit_failed=None
    result={'step':int(step),'reason':reason,'abstain_published':False}
    try:
        coordinator.abstain(completed_step=int(step),reason='checkpoint_storage:'+reason)
    except Exception as notification_error:
        if classify_storage_error(notification_error) is None:
            coordinator._bg_commit_failed=int(step)
            raise
        result['notification_error']=classify_storage_error(notification_error)
    else:
        result['abstain_published']=True
    return result


class StorageTelemetry:
    """Cumulative per-rank diagnostics, shared safely with commit threads.

    A later successful step still carries the last failure; a five-minute
    collector cannot miss an incident merely because it happened between polls.
    """
    def __init__(self):
        import threading
        self._lock=threading.Lock()
        self._skipped=set();self._cleanup=set();self._telemetry=0
        self._last_step=-1;self._last_reason=''

    def record(self,step,reason,*,cleanup=False,telemetry=False):
        with self._lock:
            if cleanup:self._cleanup.add(int(step))
            elif telemetry:self._telemetry+=1
            else:self._skipped.add(int(step))
            if int(step)>=self._last_step:
                self._last_step=int(step);self._last_reason=str(reason)

    def snapshot(self):
        with self._lock:
            reason=self._last_reason
            # Numeric code is retained by collectors that accept only numbers.
            code=(2 if 'write_failure' in reason else 1 if 'capacity' in reason or 'inode' in reason
                  else 3 if 'wave_size_unknown' in reason else 4 if reason else 0)
            return {'checkpoint_storage_skipped_total':len(self._skipped),
                    'checkpoint_storage_cleanup_failed_total':len(self._cleanup),
                    'telemetry_storage_failed_total':self._telemetry,
                    'checkpoint_storage_last_step':self._last_step,
                    'checkpoint_storage_last_reason':reason,
                    'checkpoint_storage_last_reason_code':code}
