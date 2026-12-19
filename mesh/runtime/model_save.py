"""Bounded, independently controlled weights-only save scheduling.

Runs on a relay, never on a training thread. Step cadence means the published
minimum trunk version times H, not any host's unrelated optimizer step.
"""
from __future__ import annotations
import hashlib
import copy
import json
import math
import os
from pathlib import Path
import shutil
import time


def atomic_json(path, document):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    try:
        with temporary.open('w') as handle:
            json.dump(document, handle, sort_keys=True, allow_nan=False)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def validate_schedule(document, *, run_id, generation):
    if document.get('schema') != 1 or document.get('run_id') != run_id or document.get('generation') != generation:
        raise ValueError('foreign model-save schedule')
    allowed = {'schema','run_id','generation','sequence','enabled','every_seconds','every_steps','request_id','request_step'}
    if set(document)-allowed:
        raise ValueError('unknown model-save control')
    for name, minimum in (('sequence',1), ('every_steps',0), ('request_step',0)):
        value = document.get(name, 0)
        if type(value) is not int or not minimum <= value < 2**53:
            raise ValueError('invalid model-save '+name)
    seconds = document.get('every_seconds', 0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int,float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('invalid model-save seconds')
    if type(document.get('enabled')) is not bool:
        raise ValueError('invalid model-save enabled')
    request = document.get('request_id', '')
    if not isinstance(request, str) or len(request) > 128:
        raise ValueError('invalid model-save request ID')
    return dict(document)


class ModelSaveScheduler:
    def __init__(self, root, *, run_id, generation, export, verify, clock=time.time,
                 default_every_seconds=3600, retry_seconds=60, keep=2, retain=None, label_step=None,
                 reserve_bytes=0, disk_usage=shutil.disk_usage, initial_artifact_bytes=3<<30):
        """``retain(name, saves)`` -> True keeps a committed artifact beyond
        ``keep`` (2026-09-12: an artifact whose off-host backup is not yet
        verified is the only verified copy and must not be pruned).
        ``reserve_bytes``: free space kept for the FINAL export; an OPTIONAL
        (time/step) save is skipped, reported and retried later when the
        export would eat into it (an explicit operator request still runs).
        ``label_step(target, trunk_step)`` optionally labels the verified export;
        scheduling continues on the original trunk clock."""
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.retain = retain
        self.label_step = label_step
        self.reserve_bytes = int(reserve_bytes); self.disk_usage = disk_usage
        # Conservative workspace estimate before any artifact exists (the
        # export needs ~3x the artifact: temporary pack + staged + committed).
        self.initial_artifact_bytes = int(initial_artifact_bytes)
        self.run_id, self.generation = run_id, generation
        self.export, self.verify, self.clock = export, verify, clock
        self.retry_seconds, self.keep = float(retry_seconds), max(1,int(keep))
        self.state_file = self.root/'state.json'
        self.control_file = self.root/'schedule.json'
        self.schedule = dict(schema=1, run_id=run_id, generation=generation, sequence=0,
                             enabled=True, every_seconds=default_every_seconds, every_steps=0,
                             request_id='', request_step=0)
        self.state = dict(run_id=run_id, generation=generation, created_at=clock(), saves=[],
                          last_attempt=0., last_success=0., failures=0, completed_requests=[])
        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text())
            if self.state.get('run_id') != run_id or self.state.get('generation') != generation:
                raise ValueError('foreign model-save state directory')
            self.schedule = self.state.get('schedule', self.schedule)
        self.last_error = ''

    def _persist(self):
        self.state['schedule'] = self.schedule
        atomic_json(self.state_file, self.state)

    def poll_controls(self):
        if not self.control_file.exists(): return
        try:
            if self.control_file.stat().st_size > 16384: raise ValueError('model-save control too large')
            raw = json.loads(self.control_file.read_text())
            candidate = validate_schedule(raw, run_id=self.run_id, generation=self.generation)
            if candidate['sequence'] > self.schedule['sequence']:
                self.schedule = candidate; self._persist()
            elif candidate['sequence'] == self.schedule['sequence'] and candidate != self.schedule:
                raise ValueError('model-save sequence fork')
        except (ValueError, OSError) as error:
            self.last_error = 'control: '+str(error)[:240]

    def due(self, step):
        s = self.schedule
        if not s['enabled']: return None
        if self.state.get('pending'):
            return self.state['pending']['reason']
        request = s.get('request_id', '')
        if request and request not in self.state['completed_requests'] and step >= s.get('request_step',0):
            return 'request:'+request
        seconds = s.get('every_seconds',0)
        # The interval runs from the START of the last successful attempt: anchoring it at completion
        # stretched an hourly cadence by the export's own duration (~95 min between hourly saves).
        anchor = self.state.get('last_success_started') or self.state['last_success'] or self.state['created_at']
        if seconds and self.clock() - anchor >= seconds:
            return 'time:'+str(int((self.clock()-self.state['created_at'])//seconds))
        cadence = s.get('every_steps',0)
        last = max((row.get('trunk_step', row['step']) for row in self.state['saves']), default=0)
        if cadence and step//cadence > last//cadence:
            return 'step:'+str(step//cadence)
        return None

    def workspace_bytes(self):
        """What one export needs on disk: ~3x the largest artifact so far, or
        3x the conservative initial estimate before any exists."""
        last = max((int(r.get('bytes', 0)) for r in self.state['saves']), default=0)
        return 3*max(last, self.initial_artifact_bytes)

    def free_bytes(self):
        return int(self.disk_usage(str(self.root)).free)

    def prune(self, *, saves_floor=None):
        """Retention independent of a successful save (reviewer 2026-09-12):
        delete the oldest prunable rows beyond ``keep`` (a retained row --
        not yet backed up -- is skipped, never deleted; under disk pressure
        the retain guard itself keeps only the newest waiting copy). Returns
        the pruned names. Safe to call any time; the ledger is persisted after
        every deletion."""
        keep = self.keep if saves_floor is None else max(1, int(saves_floor))
        pruned = []
        while len(self.state['saves']) > keep:
            candidates = [r for r in self.state['saves'][:-keep]
                          if not (self.retain and self.retain(r['path'], list(self.state['saves'])))]
            if not candidates: break
            old = candidates[0]
            path = self.root/old['path']
            if path.parent != self.root or not path.name.startswith('model-') or path.is_symlink():
                raise ValueError('unsafe model-save retention path')
            if path.exists(): shutil.rmtree(path)
            self.state['saves'] = [r for r in self.state['saves'] if r['path'] != old['path']]
            self._persist()
            pruned.append(old['path'])
        return pruned

    def ensure_space(self, needed_bytes, *, reason='export'):
        """Space preflight for ANY export (optional, explicit or FINAL):
        prune first when short, then re-check. Returns None when
        ``needed_bytes`` are free, else the budget record (visible in status
        and the journal) so the caller skips or retries -- never an export
        that fails half-way for lack of space, never a silent skip."""
        try:
            free = self.free_bytes()
            pruned = []
            if free < needed_bytes:
                pruned = self.prune()
                free = self.free_bytes()
        except OSError as error:
            return dict(reason=reason, error=str(error)[:120], at=self.clock())
        if free >= needed_bytes:
            return None
        return dict(reason=reason, free_bytes=int(free), needed_bytes=int(needed_bytes), pruned=pruned, at=self.clock())

    def disk_budget(self, reason):
        """None when the export may run. Optional (time/step) saves must
        leave the FINAL export's reserve untouched: reserve + workspace.
        Explicit requests may use the reserve but still need the workspace
        (an export that runs out of space half-way helps nobody). Reclaims
        prunable artifacts BEFORE deciding (pressure cleanup never waits for
        a successful save)."""
        if self.reserve_bytes <= 0:
            return None
        explicit = str(reason).startswith('request:')
        needed = self.workspace_bytes() + (0 if explicit else self.reserve_bytes)
        budget = self.ensure_space(needed, reason=reason)
        if budget is not None:
            budget['reserve_bytes'] = self.reserve_bytes
            budget['explicit'] = explicit
        return budget

    def tick(self, *, step=0):
        self.poll_controls()
        reason = self.due(int(step))
        now = self.clock()
        if reason is None or (self.state['last_attempt'] and now-self.state['last_attempt'] < self.retry_seconds):
            return None
        budget = self.disk_budget(reason)
        if budget is not None:
            # Save skipped for space (after reclaiming what retention allows):
            # throttled like a failed attempt, reported in status, retried when
            # space returns. An explicit request stays pending, never dropped.
            self.state['disk_budget'] = budget; self.state['last_attempt'] = now
            self.last_error = 'disk budget: save skipped (' + ('explicit request' if budget.get('explicit') else 'optional') + ')'
            print('model_save=DISK_BUDGET_SKIP '+json.dumps(budget), flush=True)
            try: self._persist()
            except OSError: pass
            return None
        self.state.pop('disk_budget', None)
        # Stable name makes a process crash after export/before ledger commit
        # recoverable without creating another multi-GB artifact.
        attempt = self.state.get('pending') or dict(reason=reason, step=int(step),
            key=hashlib.sha256((str(self.schedule['sequence'])+'|'+reason).encode()).hexdigest()[:24])
        attempt['started_at'] = now   # THIS physical attempt: a retry that lands late anchors the cadence at its own start
        self.state['pending'] = attempt
        key = attempt['key']
        target = self.root/('model-'+key)
        self.state['last_attempt'] = now
        pending = copy.deepcopy(self.state)
        try:
            self._persist()  # refuse new work if its ledger cannot be written
            if target.exists():
                if target.is_symlink():
                    raise ValueError('unsafe model-save target')
                try:
                    self.verify(target)
                except Exception:
                    # Only an unfinished attempt belongs to this request. A
                    # committed artifact is never disposable retry scratch.
                    if any(r['path'] == target.name for r in self.state['saves']):
                        raise
                    shutil.rmtree(target)
            if not target.exists(): self.export(target)
            metadata = self.verify(target)
            if metadata.get('run_id') != self.run_id or metadata.get('generation') != self.generation:
                raise ValueError('model export identity mismatch')
            size = sum(p.stat().st_size for p in target.rglob('*') if p.is_file())
            row = dict(path=target.name, step=attempt['step'], saved_at=self.clock(), bytes=size, reason=reason)
            if self.label_step is not None:
                row['trunk_step'] = attempt['step']
                row['step'] = max(attempt['step'], int(self.label_step(target, attempt['step'])))
            committed = copy.deepcopy(self.state)
            committed['saves'] = [r for r in committed['saves'] if r['path'] != target.name] + [row]
            committed['last_success'] = row['saved_at']
            committed['last_success_started'] = attempt['started_at']
            committed.pop('pending', None)
            if reason.startswith('request:'):
                committed['completed_requests'].append(reason[len('request:'):])
                committed['completed_requests'] = committed['completed_requests'][-1024:]
            # Publish the verified artifact before acknowledging the request.
            # A crash between these writes leaves a retryable request whose
            # deterministic artifact can be verified and committed again.
            atomic_json(self.root/'LATEST.json', dict(run_id=self.run_id, generation=self.generation, **row))
            committed['schedule'] = self.schedule
            atomic_json(self.state_file, committed)
            self.state = committed
            pending = copy.deepcopy(committed)
            self.last_error = ''
            # Prune only our own committed artifacts, after publishing the new
            # one. Never delete the previous point to gamble on a failing save.
            self.prune()
            return row
        except Exception as error:
            self.state = pending
            self.last_error = type(error).__name__+': '+str(error)
            self.state['failures'] += 1
            try: self._persist()
            except OSError: pass
            return None

    def status(self):
        return dict(run_id=self.run_id, generation=self.generation, enabled=self.schedule['enabled'],
                    schedule=self.schedule, last_error=self.last_error, failures=self.state['failures'],
                    last_success=self.state['last_success'], saves=self.state['saves'],
                    disk_budget=self.state.get('disk_budget'), reserve_bytes=self.reserve_bytes,
                    step_clock='minimum published trunk version * H', artifact='weights_only_no_optimizer')
