"""Model-safe checkpoint of the real learner Pub/EF and pending offer ledger.

Legacy coupled-RDA buffers are not this state. Snapshot holds all fragment locks
while the trainer has stopped changing parameters; restore precedes all workers.
No pending offer is recredited or silently replayed merely because a process
restarted. Its original offer id remains bound to the relay disposition.

Payload key ``migration_epoch`` ({fragment: lane epoch}, written by the GDN2
ownership migration, mesh/runtime/gdn2_migration.py): restore refuses a slot
whose ``fragment_generation`` is below its epoch and installs the map on the
learner (``_migration_epoch``); absent / {} == never migrated (no fence).
"""
from __future__ import annotations
import dataclasses
from contextlib import ExitStack
import hashlib
import json
import math
import time
import torch

SCHEMA='trunk_learner_checkpoint_v1'
_SKIP={'layout','lock','job','order_queued','pending_fold'}
_CLOCK_FIELDS={'created_at','sent_at','ready_at','last_record_at','last_poll_at',
               'terminal_deadline','hydrate_started_at','hydrate_needed_since','hydrate_retry_at','throttled_since'}



# Only P1 additions may be absent in pre-P1 v1 checkpoints.
_P1_SLOT_DEFAULTS = dict(carried_steps=0, carried_tokens=0, captured_steps=0,
    captured_tokens=0, p1_carried_tokens_clamped=0, p1_carried_tokens_dropped=0,
    p1_stamp_version=-1, p1_close_wall=0.0, p1_generation=0, send_s_ema=0.0)
_P1_PENDING_DEFAULTS = dict(capture_weight=None, accepted_before_drop=None, captured_steps=0, captured_tokens=0,
    consumed_steps=0, consumed_tokens=0, envelope_steps=0, envelope_tokens=0,
    clamped_tokens=0)
_TERMINAL_PENDING_DEFAULTS = dict(terminal_deadline=None, terminal_prescale=None)
_P1_DEBIT_DEFAULTS = dict(carried_steps=0, carried_tokens=0, envelope_steps=0,
    envelope_tokens=0, clamped_tokens=0)

def _layout(learner):
    return hashlib.sha256(json.dumps([{'id':s.fragment_id,'keys':s.layout.key_order,
        'shapes':s.layout.shapes,'sensitive':sorted(s.layout.sensitive_keys)} for s in learner._slots],sort_keys=True).encode()).hexdigest()


def _classes():
    from mesh.runtime.trunk_syncer.learner import _PendingClass,_Pending,_Debit,_Ready,_EncodeJob,DensityPolicy
    return {cls.__name__:cls for cls in (_PendingClass,_Pending,_Debit,_Ready,_EncodeJob,DensityPolicy)}


def _pack(value,memo,*,clone_to_cpu=True):
    if isinstance(value,torch.Tensor):
        if id(value) not in memo:
            memo[id(value)] = value.detach().to('cpu').clone() if clone_to_cpu else value.detach()
        return memo[id(value)]
    if dataclasses.is_dataclass(value):
        if type(value).__name__ not in _classes():raise ValueError('unsupported trunk checkpoint object')
        return {'__trunk_type__':type(value).__name__,'fields':{f.name:_pack(getattr(value,f.name),memo,clone_to_cpu=clone_to_cpu) for f in dataclasses.fields(value)
            if not (type(value).__name__ == '_Pending' and f.name in ('terminal_deadline', 'terminal_prescale')
                    and value.terminal_deadline is None)}}
    if isinstance(value,dict):return {k:_pack(v,memo,clone_to_cpu=clone_to_cpu) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(_pack(v,memo,clone_to_cpu=clone_to_cpu) for v in value)
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise ValueError('unsupported trunk checkpoint value '+type(value).__name__)


def _unpack(value,device,clock_shift,*,clone_tensors=True):
    if isinstance(value,torch.Tensor):
        t = value.detach()
        if str(t.device) != str(device):
            return t.to(device)
        return t.clone() if clone_tensors else t
    if isinstance(value,dict):
        if '__trunk_type__' in value:
            cls=_classes().get(value['__trunk_type__'])
            saved = dict(value.get('fields', {}))
            defaults = {'_Pending': {**_P1_PENDING_DEFAULTS, **_TERMINAL_PENDING_DEFAULTS}, '_Debit': _P1_DEBIT_DEFAULTS}.get(value['__trunk_type__'], {})
            for key, default in defaults.items():
                saved.setdefault(key, default)
            if cls is None or set(saved)!={f.name for f in dataclasses.fields(cls)}:raise ValueError('invalid trunk checkpoint object schema')
            fields={k:_unpack(v,device,clock_shift,clone_tensors=clone_tensors) for k,v in saved.items()}
            for k in _CLOCK_FIELDS:
                if fields.get(k) is not None and isinstance(fields[k],(int,float)):fields[k]+=clock_shift
            return cls(**fields)
        return {k:_unpack(v,device,clock_shift,clone_tensors=clone_tensors) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(_unpack(v,device,clock_shift,clone_tensors=clone_tensors) for v in value)
    return value


def snapshot(learner, *, lock_timeout_s=30.0):
    """Capture quiescent parameters, with one bounded budget for all mutexes.

    This bounds lock acquisition only, not tensor copying or storage durability.
    A timeout enters the trainer's existing coordinated checkpoint skip vote.
    """
    return _snapshot_impl(learner, lock_timeout_s=lock_timeout_s, clone_to_cpu=True)


def streaming_threshold_bytes(default_bytes: int = 1 << 30) -> int:
    """Byte threshold above which non-blocking checkpointing streams trunk state to disk."""
    import os as _os
    raw = _os.environ.get('MESH_CKPT_TRUNK_STREAM_THRESHOLD_BYTES', '').strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return int(default_bytes)


class _BoundedPageCacheWriter:
    """File-like wrapper for torch.save that periodically fdatasyncs + advises DONTNEED."""

    def __init__(self, fh, *, sync_interval_bytes: int = 64 << 20):
        self._fh = fh
        self._interval = max(1024, int(sync_interval_bytes))
        self._since_sync = 0
        self.sync_count = 0

    def write(self, data):
        n = self._fh.write(data)
        if n:
            self._since_sync += n
            if self._since_sync >= self._interval:
                self.flush_and_drop()
        return n

    def flush_and_drop(self):
        import os as _os
        self._fh.flush()
        fd = self._fh.fileno()
        fdatasync = getattr(_os, 'fdatasync', _os.fsync)
        fdatasync(fd)
        if hasattr(_os, 'posix_fadvise') and hasattr(_os, 'POSIX_FADV_DONTNEED'):
            try:
                _os.posix_fadvise(fd, 0, 0, _os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        self._since_sync = 0
        self.sync_count += 1

    def flush(self):
        self._fh.flush()

    def tell(self):
        return self._fh.tell()

    def seek(self, offset, whence=0):
        return self._fh.seek(offset, whence)

    def seekable(self):
        return self._fh.seekable()

    def writable(self):
        return True

    def fileno(self):
        return self._fh.fileno()


def save_streaming(learner, path, *, lock_timeout_s=30.0, sync_interval_bytes=64 << 20):
    """Stream TrunkLearner state directly to disk one tensor storage at a time.

    Avoids cloning all 7+ GiB of Pub/EF buffers into RAM simultaneously at p20;
    peak extra RAM is bounded by a single tensor storage (~212 MiB at p20) plus
    dirty page cache bounded by ``sync_interval_bytes`` (default 64 MiB).
    Produces the exact same `trunk_learner_checkpoint_v1` torch archive format.
    """
    import os as _os
    from pathlib import Path as _Path
    target = _Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f'.{target.name}.{_os.getpid()}.{time.time_ns()}.tmp'
    try:
        _snapshot_impl(
            learner,
            lock_timeout_s=lock_timeout_s,
            clone_to_cpu=False,
            write_path=tmp,
            sync_interval_bytes=sync_interval_bytes,
        )
        _os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _snapshot_impl(learner, *, lock_timeout_s=30.0, clone_to_cpu=True, write_path=None, sync_interval_bytes=64 << 20):
    import os as _os
    from mesh.runtime.checkpoint_save_guard import CheckpointCapacitySkip
    timeout=float(lock_timeout_s)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('checkpoint lock timeout must be finite and positive')
    deadline=time.monotonic()+timeout
    memo={}
    # Poll scheduling holds _work_lock before a fragment lock. Preserve that
    # order while capturing slots and their queue atomically; taking it after
    # all slots creates a checkpoint/poller deadlock.
    with ExitStack() as locks:
        def ordered_locks():
            yield 'swap',learner._swap_lock
            yield 'fence',learner._fence_lock
            yield 'work',learner._work_lock
            # Read slot identities after the outer guards are acquired.
            for slot in learner._slots:
                yield 'fragment_'+str(slot.fragment_id),slot.lock
        for name,lock in ordered_locks():
            remaining=deadline-time.monotonic()
            if remaining <= 0 or not lock.acquire(timeout=remaining):
                raise CheckpointCapacitySkip('trunk_snapshot_lock_timeout:'+name)
            locks.callback(lock.release)
        fold_err = getattr(learner, '_fold_error', None)
        if fold_err is not None:
            raise fold_err
        await_fold = getattr(learner, '_await_pending_fold', None)
        if callable(await_fold):
            for slot in learner._slots:
                await_fold(slot)
        for slot in learner._slots:
            # under every lock: a state the restore would refuse is not written (the capture is skipped
            # with its reason and the previous checkpoint stays the newest)
            try:
                _pending_rules(slot, _same_live, relink=False)
            except ValueError as refusal:
                learner._bump('checkpoint_capture_not_restorable')
                print('TRUNK_CHECKPOINT_CAPTURE_NOT_RESTORABLE '+json.dumps({'fragment': int(slot.fragment_id),
                      'reason': str(refusal), 'version': int(slot.version),
                      'pending_version': None if slot.pending is None else int(slot.pending.version),
                      'router': bool(slot.layout.router)}, sort_keys=True), flush=True)
                raise CheckpointCapacitySkip('trunk_snapshot_not_restorable:'+str(refusal)) from refusal
        slots=[]
        for slot in learner._slots:
            values={f.name:_pack(getattr(slot,f.name),memo,clone_to_cpu=clone_to_cpu) for f in dataclasses.fields(slot) if f.name not in _SKIP}
            values['job']=_pack(slot.job,memo,clone_to_cpu=clone_to_cpu)
            slots.append(values)
        job_order = list(learner._job_order)
        # GDN2 migration stamp (mesh/runtime/gdn2_migration.py): per fragment,
        # the lane epoch (fragment_generation) below which a pending is
        # pre-migration and settles without re-credit. {} == never migrated.
        migration_epoch = {str(int(p)): int(v) for p, v in dict(getattr(learner, '_migration_epoch', {}) or {}).items()}
        payload = dict(schema=SCHEMA,node_id=learner.node_id,
            run_id=str(getattr(learner.transport,'run_id','')),run_epoch=learner.run_epoch,
            layout_hash=_layout(learner),config=dataclasses.asdict(learner.cfg),
            step=learner._step,nominal_tokens_per_step=learner._nominal_tokens_per_step,
            captured_clock=learner._clock(),job_order=job_order,slots=slots,
            incarnation=learner.incarnation, step_s_ema=learner._step_s_ema,
            step_s_p50=learner._step_s_p50, step_s_p50_seen=learner._step_s_p50_seen,
            migration_epoch=migration_epoch,
            **({"terminal_flush_started": getattr(learner, "_terminal_flush_started", False),
                "terminal_flush_active": getattr(learner, "_terminal_flush_active", False)}
               if learner.cfg.terminal_drain else {}))
        if write_path is not None:
            with open(write_path, 'wb') as fh:
                writer = _BoundedPageCacheWriter(fh, sync_interval_bytes=sync_interval_bytes)
                torch.save(payload, writer)
                writer.flush_and_drop()
            return None
        return payload


def _router_lagging(slot):
    """A router fragment's capture the home may still admit one round late (the lag rule: base =
    current - 1). The live learner keeps this pending across the install of the version it missed
    (``_resolve_pending``: ``router_pending_lagging``), so the slot's version is the pending's plus
    one until the next record, the next boundary or a hydrate settles it: a state every checkpoint
    taken in between holds."""
    pend = slot.pending
    return bool(slot.layout.router and pend is not None and type(pend.version) is int
                and pend.version == slot.version - 1)


def _pending_rules(slot, same, *, relink, dropped=None):
    """The rules a slot's pending offer and its queued encode job obey, in one place for the two sides:
    ``restore`` applies them to what it read (``same`` = equal tensors, ``relink`` = True: shared
    tensors are made one object again), and the capture applies them to the live slot before it is
    written (``relink`` = False: nothing is changed), so that a checkpoint this learner writes is one
    it loads. Raises ValueError with the restore's own message."""
    pend = slot.pending
    lagging = _router_lagging(slot)
    if pend is not None:
        if pend.version != slot.version and not lagging:
            raise ValueError('trunk checkpoint pending version mismatch')
        if lagging and slot.window_base is None:
            # The install of the missed version cleared the window anchor; the capture keeps its own
            # snapshot (it is what a queued job still encodes, against the capture's base).
            if pend.debit is not None and not same(pend.debit.pub, slot.pub):
                # Handed to the send lane against the publication since replaced, and the outcome of
                # that send is not part of a checkpoint: the live learner's send commit drops such a
                # pending (the capture stays in ``router_captures`` for a record that names it).
                if relink:
                    slot.pending = None
                    slot.job = None
                    if dropped is not None:
                        dropped.append(slot.fragment_id)
                    return
            elif pend.debit is not None:
                if pend.per_class:
                    raise ValueError('trunk checkpoint contains both deferred and applied debit ledgers')
                if relink:
                    pend.debit.pub = slot.pub
        else:
            if pend.snapshot is not None:
                if slot.window_base is None or any(not same(pend.snapshot[k], slot.window_base[k]) for k in slot.layout.key_order):
                    raise ValueError('trunk checkpoint pending window anchor mismatch')
                if relink:
                    pend.snapshot = slot.window_base
            if pend.debit is not None:
                if pend.per_class:
                    raise ValueError('trunk checkpoint contains both deferred and applied debit ledgers')
                if not same(pend.debit.pub, slot.pub):
                    raise ValueError('trunk checkpoint pending debit anchor mismatch')
                if relink:
                    pend.debit.pub = slot.pub
    if slot.job is not None:
        if pend is None:
            raise ValueError('trunk checkpoint orphan encode job')
        anchor = pend.snapshot if (lagging and slot.window_base is None) else slot.window_base
        if anchor is None or any(not same(slot.job.snapshot[k], anchor[k]) for k in slot.layout.key_order):
            raise ValueError('trunk checkpoint queued snapshot mismatch')
        if relink:
            slot.job.snapshot = anchor
            slot.job.pending = pend
            if pend.encoded or pend.inflight:
                slot.job = None


def _same_live(a, b):
    return a is b or bool(torch.equal(a, b))


def restore(learner,payload):
    """Transactional validation then restore, before any worker can use slots.

    Model parameters retain the checkpoint's local drift. Only alias reference
    buffers are reconstructed from each saved Pub, never copied over parameters.
    """
    from mesh.runtime.trunk_syncer.learner import _Slot
    if any(t is not None and t.is_alive() for t in (learner._thread,learner._poll_thread,learner._hydrate_thread)):
        raise ValueError('restore must precede trunk workers')
    expected=dict(schema=SCHEMA,node_id=learner.node_id,run_id=str(getattr(learner.transport,'run_id','')),
                  run_epoch=learner.run_epoch,layout_hash=_layout(learner),config=dataclasses.asdict(learner.cfg))
    saved_config = dict(payload.get('config', {}))
    for key, default in dict(terminal_drain=False, terminal_flush_wait_s=None, p1_partial=False, p1_margin_s=2.0, slack_steps=(learner.cfg.slack_steps if learner.cfg.slack_steps in (0, learner.cfg.H) else None)).items():
        if key not in saved_config and expected['config'][key] == default:
            saved_config[key] = default
    for k,v in expected.items():
        actual = saved_config if k == 'config' else payload.get(k)
        if actual!=v:raise ValueError('trunk checkpoint '+k+' mismatch')
    if len(payload.get('slots',[]))!=len(learner._slots):raise ValueError('trunk checkpoint fragment coverage mismatch')
    if type(payload.get('step')) is not int or payload['step']<0:raise ValueError('invalid trunk checkpoint step')
    if type(payload.get('incarnation')) is not int or payload['incarnation'] < 0:
        raise ValueError('invalid trunk checkpoint incarnation')
    shift=learner._clock()-float(payload['captured_clock']);slots=[]
    valid_fields={f.name for f in dataclasses.fields(_Slot)}-_SKIP|{'job'}
    import os as _os
    from concurrent.futures import ThreadPoolExecutor as _TPE
    fast_restore = _os.environ.get('MESH_CKPT_FAST_RESTORE', '0').strip().lower() not in ('0', 'false', 'no', 'off', '')

    dropped=[]

    def _restore_one_slot(pair):
        old, saved = pair
        saved = dict(saved)
        for key, default in _P1_SLOT_DEFAULTS.items():
            saved.setdefault(key, default)
        if set(saved)!=valid_fields:raise ValueError('trunk checkpoint slot field mismatch')
        fields={k:_unpack(v,learner.device,shift,clone_tensors=not fast_restore) for k,v in saved.items()}
        for k in _CLOCK_FIELDS:
            if fields.get(k) is not None and isinstance(fields[k],(int,float)):fields[k]+=shift
        slot=_Slot(layout=old.layout,**fields)
        from mesh.runtime.trunk_syncer import router_avg as _router_avg
        expected_pub_dtype = _router_avg.wire_dtype_of(slot.layout)
        if slot.pub.dtype!=expected_pub_dtype or slot.e.dtype!=torch.float32 or slot.pub.numel()!=slot.layout.numel or slot.e.shape!=slot.pub.shape:
            raise ValueError('trunk checkpoint Pub/EF shape mismatch')
        if not bool(torch.isfinite(slot.pub).all()) or not bool(torch.isfinite(slot.e).all()):raise ValueError('nonfinite trunk checkpoint Pub/EF')
        if learner._digest_fn(slot.pub,slot.layout)!=slot.digest:raise ValueError('trunk checkpoint publication digest mismatch')
        for key in ('version','fragment_generation','term','c_tokens','c_steps',
                    'carried_steps','carried_tokens','captured_steps','captured_tokens',
                    'p1_carried_tokens_clamped','p1_carried_tokens_dropped'):
            if type(getattr(slot,key)) is not int or getattr(slot,key) < 0:
                raise ValueError('invalid trunk checkpoint '+key)
        if not math.isfinite(slot.p1_close_wall):
            raise ValueError('invalid trunk checkpoint P1 wall stamp')
        if slot.ready is not None:
            ready=slot.ready
            if ready.pub_next.dtype!=expected_pub_dtype or ready.pub_next.shape!=slot.pub.shape or not bool(torch.isfinite(ready.pub_next).all()):
                raise ValueError('invalid trunk checkpoint staged publication')
            if learner._digest_fn(ready.pub_next,slot.layout)!=ready.digest or ready.version<slot.version or (ready.version==slot.version and ready.kind!='hydrate'):
                raise ValueError('trunk checkpoint staged publication digest/version mismatch')
        for values in (slot.window_base, slot.pending.snapshot if slot.pending is not None else None):
            if values is not None:
                if set(values)!=set(slot.layout.key_order):raise ValueError('trunk checkpoint window coverage mismatch')
                for key,shape in zip(slot.layout.key_order,slot.layout.shapes):
                    if tuple(values[key].shape)!=tuple(shape) or not bool(torch.isfinite(values[key]).all()):
                        raise ValueError('invalid trunk checkpoint window tensor')
        _pending_rules(slot, torch.equal, relink=True, dropped=dropped)
        # The downloader thread itself does not survive; preserve hydrate intent.
        if slot.hydrating:slot.hydrating=False;slot.needs_hydrate=True;slot.hydrate_retry_at=0.
        return slot

    pairs = list(zip(learner._slots, payload['slots'], strict=True))
    if fast_restore and len(pairs) > 1:
        workers = min(8, len(pairs), max(2, _os.cpu_count() or 2))
        with _TPE(max_workers=workers, thread_name_prefix='trunk-ckpt-restore') as pool:
            slots = list(pool.map(_restore_one_slot, pairs))
    else:
        slots = [_restore_one_slot(p) for p in pairs]
    order_check = payload.get('job_order', [])
    if not isinstance(order_check, list) or any(type(i) is not int or i < 0 or i >= len(slots) for i in order_check):
        raise ValueError('invalid trunk checkpoint encode order')
    # Migration stamp: absent / {} on a checkpoint that was never migrated
    # (the current production behavior: no pending is ever fenced by it).
    raw_epoch = payload.get('migration_epoch') or {}
    if not isinstance(raw_epoch, dict):
        raise ValueError('invalid trunk checkpoint migration_epoch')
    migration_epoch = {}
    for k, v in raw_epoch.items():
        if type(v) is not int or v < 0 or int(k) < 0 or int(k) >= len(slots):
            raise ValueError('invalid trunk checkpoint migration_epoch')
        migration_epoch[int(k)] = v
    for slot in slots:
        floor = migration_epoch.get(slot.fragment_id, 0)
        if floor and slot.fragment_generation < floor:
            raise ValueError('trunk checkpoint slot generation below its migration epoch')
    with learner._swap_lock,learner._fence_lock,learner._work_lock,ExitStack() as locks:
        for old in learner._slots:locks.enter_context(old.lock)
        learner._slots=slots;learner._job_order.clear()
        pending_ids = {slot.fragment_id for slot in slots if slot.job is not None}
        order = list(payload.get('job_order', []))
        if any(type(i) is not int or i < 0 or i >= len(slots) for i in order):
            raise ValueError('invalid trunk checkpoint encode order')
        order = list(dict.fromkeys(i for i in order if i in pending_ids))
        order.extend(sorted(pending_ids - set(order)))
        learner._job_order.extend(order)
        for slot in slots:
            slot.order_queued=slot.job is not None
        for _fragment in dropped:
            # a dispatched one-round-late router capture whose publication had moved: what the live
            # learner's send commit does with it (pub_moved_drops); the capture itself is kept
            learner._bump('restore_router_pending_dropped')
        learner._step=payload['step'];learner._nominal_tokens_per_step=int(payload['nominal_tokens_per_step'])
        if learner.cfg.terminal_drain:
            learner._terminal_flush_started = bool(payload.get('terminal_flush_started', True))
            learner._terminal_flush_active = bool(payload.get('terminal_flush_active', True))
        learner._last_step_at=None
        learner._incarnation=payload['incarnation']
        learner._migration_epoch=migration_epoch
        learner._step_s_ema=payload.get('step_s_ema')
        learner._step_s_p50=payload.get('step_s_p50',0.)
        learner._step_s_p50_seen=payload.get('step_s_p50_seen')
        with torch.no_grad():
            for slot in slots:
                named=slot.layout.named(slot.pub)
                for alias in learner._aliases[1:]:
                    for view in slot.layout.views:
                        if view.name in alias:
                            target=view.select(alias[view.name]);target.copy_(named[view.key].to(target))
    return {'fragments':len(slots),'residual_elements':sum(s.e.numel() for s in slots),
            'pending':sum(s.pending is not None for s in slots),'step':learner._step}


def snapshot_wiring(wiring):
    if wiring.fragment_rewarm.active:
        raise RuntimeError('cannot checkpoint midway through fragment optimizer rewarm')
    fanout = wiring.fanout
    local = None
    if fanout is not None:
        with fanout._lock:
            local = dict(rewarm=float(fanout.rewarm), fragment_scales=dict(fanout.fragment_scales),
                         installed_ids=sorted(fanout.installed_ids))
    return dict(schema='trunk_wiring_checkpoint_v1', node_id=wiring.node_id, rank=wiring.rank,
                learner=snapshot(wiring.learner) if wiring.learner is not None else None, fanout=local)


def restore_wiring(wiring, payload):
    if payload.get('schema') != 'trunk_wiring_checkpoint_v1' or payload.get('node_id') != wiring.node_id or payload.get('rank') != wiring.rank:
        raise ValueError('trunk checkpoint local-rank identity mismatch')
    leader = payload.get('learner')
    if (leader is None) != (wiring.learner is None):
        raise ValueError('trunk checkpoint learner ownership mismatch')
    local = payload.get('fanout')
    if (local is None) != (wiring.fanout is None):
        raise ValueError('trunk checkpoint local fanout mismatch')
    if local is not None:
        if set(local) != {'rewarm','fragment_scales','installed_ids'}:
            raise ValueError('invalid local fanout checkpoint')
        if not 0 <= local['rewarm'] <= 1 or any(type(k) is not int or k < 0 or k >= len(wiring.fragments) or not 0 <= v <= 1 for k,v in local['fragment_scales'].items()):
            raise ValueError('invalid local fragment rewarm checkpoint')
        if any(type(i) is not int or i < 0 or i >= len(wiring.fragments) for i in local['installed_ids']):
            raise ValueError('invalid installed fragment checkpoint')
    result = restore(wiring.learner, leader) if leader is not None else {'follower': True}
    if local is not None:
        with wiring.fanout._lock:
            wiring.fanout.rewarm = local['rewarm']
            wiring.fanout.fragment_scales = dict(local['fragment_scales'])
            wiring.fanout.installed_ids = set(local['installed_ids'])
    return result
