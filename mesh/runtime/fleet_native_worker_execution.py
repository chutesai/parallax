"""Recipient-side qualified native replay with fixed factories and signed caps.

This returns a numerical OBSERVATION, never a numerical-WORK receipt. The
relay selection/dispatch transport and original result/productive CAS must
authenticate their own immutable assignment and original deadline. Neither
this object nor its independently computed result can open TrainerMounts.
"""
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import stat
import threading
import time

from mesh.control import schema as S, members as M
from mesh.control.native_worker_policy import worker
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import unpack
from mesh.runtime.fleet_native_worker_source import CONTEXT_OPERATION, READ_OPERATION
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class NativeWorkerExecution:
    def __init__(self, client, manifest, *, join_certificate, scratch, deadline, original_job=None):
        from mesh.node_supervisor.rank_bridge import RankClient
        from mesh.runtime.fleet_native_recompute_factories import input_fields
        from mesh.runtime.fleet_native_recompute_worker import NativeReplayWorker, MAX_OBJECT
        require(type(client) is RankClient and type(manifest) is bytes and
            0 < len(manifest) <= MAX_OBJECT, D.REFUSED_AUTH)
        self.client, self.manifest = client, manifest
        self.budget = ReadBudget(deadline, client.endpoint.cancel)
        self.budget.check()
        job = unpack(manifest)
        self.run_object = input_fields(job)
        self.clock_job, self.clock_rows = None, ()
        if job['v'] in (2, 3):
            from mesh.control import native_replay_job as J
            from mesh.wire import envelope
            require(type(original_job) is dict and set(original_job) ==
                {'job', 'join_certificate', 'worker_join_certificate'} and
                original_job['join_certificate'] == join_certificate, D.REFUSED_AUTH)
            signed = J.job(envelope.open_envelope(original_job['job'])['_body'], self.run_object)
            require(signed['v'] == job['v'] and J.manifest(manifest, signed) == job, D.REFUSED_BINDING)
            self.clock_job = deepcopy(original_job)
            self.clock_rows = deepcopy(tuple(zip(job['clocks'], job['rates'], strict=True)))
        from mesh.runtime.fleet_native_predecessor import declared
        from mesh.runtime.native_faa_replay_updates import part_ids
        self.faa_part_ids = part_ids(job)
        self.faa_parts = None
        self.checkpoint_parts = declared(job)
        require(type(job['values']) is dict and len(job['values']) <= 256_000 and all(ids.is_cid(cid) and
            type(parts) is tuple and 0 < len(parts) <= 32 and all(ids.is_cid(part) for part in parts)
            for cid, parts in job['values'].items()) and type(job['objects']) is tuple and
            len(job['objects']) <= 300_000 and all(ids.is_cid(cid) for cid in job['objects']) and
            len(set(job['objects'])) == len(job['objects']) and
            set(job['objects']) == {part for parts in job['values'].values() for part in parts} |
                self.checkpoint_parts | self.faa_part_ids, D.REFUSED_BINDING)
        from mesh.runtime.fleet_native_artifacts import SLICE_BYTES
        self.locations = {}
        for cid, parts in job['values'].items():
            for index, part in enumerate(parts):self.locations.setdefault(part, (cid, index * SLICE_BYTES))
        require(S.binding_of(self.run_object) == S.binding_of(client.context), D.WRONG_RUN)
        row = worker(self.run_object, client.context['participant_id'], client.context['incarnation'])
        require(job['capacity_class'] == row['capacity_class'] and
            job['participant_id'] != row['participant_id'], D.REFUSED_POLICY)
        require(time.monotonic() < deadline <= time.monotonic() +
            self.run_object['limits']['active_workflow_budget_ms'] / 1000, D.REFUSED_DEADLINE)
        self.body = dict(participant_id=job['participant_id'], incarnation=job['incarnation'],
            source=job['source'], job_digest=ids.sha256(manifest), join_certificate=join_certificate)
        # Current source/qualification refuses BEFORE scratch creation and
        # child startup. Device admission remains in the original factories.
        self.original = self._source()
        self._parts = {}
        self._object_positions = {cid:i for i,cid in enumerate(job['objects'])}
        self._objects = job['objects']
        self.slot = None
        self.worker = None
        root = Path(scratch).resolve()
        private = os.environ.get('FIN_TMP')
        require(type(private) is str and (root == Path(private).resolve() or
            Path(private).resolve() in root.parents), D.REFUSED_POLICY)
        require(row['max_scratch_bytes'] > 8192, D.REFUSED_LIMIT)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            self.slot = os.open(root / 'slot', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            info = os.fstat(self.slot)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 4096, D.REFUSED_LIMIT)
            try:
                fcntl.flock(self.slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                require(False, D.RETRY_UNAVAILABLE, 'the original native worker slot is already occupied')
            jobs = root / 'jobs'
            require(not jobs.is_symlink() and {p.name for p in root.iterdir()} <= {'slot', 'jobs'},
                D.REFUSED_STATE)
            jobs.mkdir(mode=0o700, exist_ok=True)
            require(not any(jobs.iterdir()), D.UNKNOWN_COMMIT,
                'retain unreconciled native worker scratch; never erase it to admit another replica')
            self.worker = NativeReplayWorker(row['capacity_class'], scratch=jobs,
                max_bytes=row['max_scratch_bytes'] - 8192, max_memory_bytes=row['max_memory_bytes'],
                max_cpu_seconds=row['max_cpu_seconds'])
        except BaseException:
            if self.slot is not None:
                os.close(self.slot)
                self.slot = None
            raise
        self._closed = self._running = False
        self._close_lock = threading.RLock()

    def _source(self):
        self.budget.check()
        if self.clock_job is None:
            value = self.client.request(CONTEXT_OPERATION, self.body, deadline=self.budget.deadline)
        else:
            sources = self.client.request('NativeReplayWorkerSources', dict(original=self.clock_job,
                certificates=[raw for raw, _ in self.clock_rows]), deadline=self.budget.deadline)
            require(type(sources) is dict and set(sources) == {'context', 'clocks'} and
                type(sources['clocks']) is list and len(sources['clocks']) == len(self.clock_rows),
                D.REFUSED_BINDING)
            value = sources['context']
            for clock, (_, rate) in zip(sources['clocks'], self.clock_rows, strict=True):
                require(type(rate) is dict and clock == rate.get('clock'), D.REFUSED_DIGEST,
                    'native replay rates require the relay-certified original clock')
            # Context uses sha256(manifest), while the original descriptor uses
            # its CID. Both refer to exactly the authenticated same manifest.
            require(type(value) is dict and value.get('original') == self.body, D.REFUSED_BINDING)
        return self._validate_context(value)

    def _validate_context(self, value):
        require(type(value) is dict and set(value) == {'v', 'worker', 'worker_member', 'member',
            'join_certificate', 'original', 'source_head_cid', 'run', 'hardware_cid', 'benchmark_cid'} and
            type(value['v']) is int and value['v'] == 1 and value['original'] == self.body and
            value['run'] == S.RUN_OBJECTS.encode(self.run_object) and
            all(ids.is_cid(value[k]) for k in ('source_head_cid', 'hardware_cid', 'benchmark_cid')),
            D.REFUSED_BINDING)
        row = worker(self.run_object, self.client.context['participant_id'], self.client.context['incarnation'])
        require(value['worker'] == row, D.REFUSED_POLICY)
        actual, original = (M.PARTICIPANT_RECORD.decode(value[key]) for key in ('worker_member', 'member'))
        require((actual['participant_id'], actual['incarnation'], actual['capacity_class'], actual['package_digest'],
            actual['status']) == (row['participant_id'], row['incarnation'], row['capacity_class'],
                row['package_digest'], 'live') and
            (original['participant_id'], original['incarnation'], original['capacity_class'],
             original['package_digest'], original['status']) ==
                (self.body['participant_id'], self.body['incarnation'], row['capacity_class'], row['package_digest'], 'live'),
            D.REFUSED_BINDING)
        self.budget.check()
        return deepcopy(value)

    def recheck(self):
        require(not self._closed, D.REVOKED)
        current = self._source()
        require(all(current[k] == self.original[k] for k in self.original if k != 'source_head_cid'),
            D.HEAD_BELOW_FLOOR, 'native worker cannot replace its original job, source or recipient')
        require(not self._closed, D.REVOKED)
        return current

    def _load_faa_parts(self):
        if self.faa_parts is None:
            from mesh.runtime.native_faa_replay_updates import rank_sources
            job = unpack(self.manifest)
            self.recheck()
            updates, parts = rank_sources(self.client, self.run_object, job, deadline=self.budget.deadline)
            require(updates == job['faa_updates'] and set(parts) == self.faa_part_ids, D.REFUSED_DIGEST)
            self.recheck()
            self.faa_parts = parts
        return self.faa_parts

    def _faa_part(self, cid):
        self.recheck()
        data = self._checked_part(cid, self._load_faa_parts()[cid])
        self.recheck()
        return data

    def read(self, cid):
        self.budget.check()
        if cid in self.faa_part_ids:
            return self._faa_part(cid)
        if cid in self.checkpoint_parts:
            require(not self._closed and self.clock_job is not None, D.REFUSED_BINDING)
            value = self.client.request(READ_OPERATION, dict(v=2,original=self.clock_job,cid=cid),
                deadline=self.budget.deadline)
            from mesh.control import native_replay_job as J
            from mesh.wire import envelope
            job = J.job(envelope.open_envelope(self.clock_job['job'])['_body'],self.run_object)
            require(type(value) is dict and set(value) == {'v','cid','raw','predecessor'} and
                type(value['v']) is int and value['v'] == 2 and value['cid'] == cid and
                value['predecessor'] == job['predecessor']['record_cid'] and
                type(value['raw']) is bytes and 0 < len(value['raw']) <= 512 << 10 and
                ids.cid(value['raw']) == cid,D.REFUSED_DIGEST)
            self.budget.check()
            require(not self._closed, D.REVOKED)
            return value['raw']
        require(not self._closed and cid in self.locations, D.REFUSED_BINDING)
        original, offset = self.locations[cid]
        value = self.client.request(READ_OPERATION, dict(original=self.body, cid=original, offset=offset),
            deadline=self.budget.deadline)
        from mesh.runtime.fleet_native_artifacts import SLICE_BYTES
        require(type(value) is dict and set(value) == {'cid', 'offset', 'size', 'raw', 'source'} and
            value['cid'] == original and value['source'] == self.body['source'] and value['offset'] == offset and
            type(value['size']) is int and type(value['raw']) is bytes and
            len(value['raw']) == min(SLICE_BYTES, value['size'] - offset) and
            ids.cid(value['raw']) == cid, D.REFUSED_DIGEST)
        self.budget.check()
        require(not self._closed, D.REVOKED)
        return value['raw']

    def run(self):
        with self._close_lock:
            require(not self._closed, D.REVOKED)
            require(not self._running, D.RETRY_UNAVAILABLE)
            self._running = True
        try:
            return self._run()
        finally:
            with self._close_lock:
                self._running = False
                if self._closed:
                    self._release_slot()

    def _run(self):
        from mesh.runtime.fleet_native_recompute_worker import NativeReplayWorker, FACTORIES
        require(type(self.worker) is NativeReplayWorker and self.worker.isolated is True and
            self.worker.factory == FACTORIES[self.original['worker']['capacity_class']], D.REFUSED_POLICY)
        row = self.original['worker']
        require((self.worker.max_bytes, self.worker.memory, self.worker.cpu) ==
            (row['max_scratch_bytes'] - 8192, row['max_memory_bytes'], row['max_cpu_seconds']), D.REFUSED_LIMIT)
        self.recheck()
        result = self.worker.run(self.manifest, self._grouped_read, deadline=self.budget.deadline,
            cancel=self.client.endpoint.cancel, recheck=self.recheck)
        self.recheck()
        return result

    def _grouped_read(self, cid):
        """One bounded immutable lookahead; no current-source verdict is cached."""
        self.budget.check()
        require(not self._closed and cid in self._object_positions, D.REFUSED_BINDING)
        checkpoint = cid in self.checkpoint_parts
        # The group reader repeats the original scalar reader's context and
        # closing checks on a miss. A hit repeats those SAME context checks;
        # never cache their verdict with the immutable bytes. Checkpoint hits
        # additionally retain the complete signed predecessor/receipt route.
        # NativeReplayWorker keeps its separate full per-object recheck too.
        if cid in self._parts:
            current = (self._source() if checkpoint else self._validate_context(self.client.request(
                CONTEXT_OPERATION, self.body, deadline=self.budget.deadline)))
            require(all(current[k] == self.original[k] for k in self.original if k != 'source_head_cid'),
                D.HEAD_BELOW_FLOOR)
        else:
            self._parts.clear()
            self._parts = self._read_group(cid)
        raw = self._checked_part(cid, self._parts[cid])
        del self._parts[cid]
        return raw

    def staged_inputs(self, job, local):
        """Stage each bounded read under a fresh check of the complete original job.

        The grouped MAC read authenticates the bytes. Immediately before each
        disk write, the worker rechecks both participants, job and clocks, and
        for a warm job its original predecessor and receipts as well.
        """
        require(job['objects'] == self._objects, D.REFUSED_BINDING)
        parts = {}
        for cid in self._objects:
            local()
            if cid in self.faa_part_ids:
                # rank_sources jointly authenticates both installed FAA bases
                # and returns their complete immutable parts. Keep the same
                # live job check before each write as for ordinary grouped reads.
                require(not parts, D.REFUSED_BINDING)
                raw = self._load_faa_parts()[cid]
            else:
                if not parts:
                    self.recheck()
                    parts = self._read_group(cid)
                require(cid in parts, D.REFUSED_BINDING)
                raw = parts.pop(cid)
            local()
            self.recheck()
            local()
            yield cid, self._checked_part(cid, raw)
        require(not parts, D.REFUSED_BINDING)

    def _read_group(self, cid):
        from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, SLICE_BYTES
        from mesh.runtime.fleet_native_worker_groups import MAX_GROUP
        from mesh.wire import cbor

        self.budget.check()
        require(not self._closed and cid in self._object_positions, D.REFUSED_BINDING)
        checkpoint = cid in self.checkpoint_parts
        if cid in self.faa_part_ids:
            return {cid: self._faa_part(cid)}
        group = []
        for part in self._objects[self._object_positions[cid]:self._object_positions[cid]+MAX_GROUP]:
            if part in self.faa_part_ids or (part in self.checkpoint_parts) != checkpoint:break
            group.append(part)
        requests = ([dict(cid=part) for part in group] if checkpoint else
            [dict(cid=self.locations[part][0], offset=self.locations[part][1]) for part in group])
        value = self.client.request(READ_OPERATION, dict(v=4 if checkpoint else 3,
            original=self.clock_job if checkpoint else self.body, requests=requests),
            deadline=self.budget.deadline)
        source = self.body['source']
        if checkpoint:
            from mesh.control import native_replay_job as J
            from mesh.wire import envelope
            signed = J.job(envelope.open_envelope(self.clock_job['job'])['_body'], self.run_object)
            source = signed['predecessor']['record_cid']
        require(type(value) is dict and set(value) == {'v','source','parts'} and
            type(value['v']) is int and value['v'] == (4 if checkpoint else 3) and
            value['source'] == source and type(value['parts']) is list and
            0 < len(value['parts']) <= len(group), D.REFUSED_BINDING)
        require(len(cbor.encode(value)) <= ROOT_BYTES, D.REFUSED_LIMIT)
        parts = {}
        for part, request, row in zip(group, requests, value['parts']):
            if checkpoint:
                require(type(row) is dict and set(row) == {'v','cid','raw','predecessor'} and
                    type(row['v']) is int and row['v'] == 2 and row['cid'] == part and
                    row['predecessor'] == source, D.REFUSED_BINDING)
            else:
                require(type(row) is dict and set(row) == {'cid','offset','size','raw','source'} and
                    row['cid'] == request['cid'] and row['source'] == source and
                    type(row['offset']) is int and row['offset'] == request['offset'] and
                    type(row['size']) is int and row['size'] > row['offset'] and
                    type(row['raw']) is bytes and
                    len(row['raw']) == min(SLICE_BYTES,row['size']-row['offset']), D.REFUSED_BINDING)
            require(type(row['raw']) is bytes and 0 < len(row['raw']) <= SLICE_BYTES and
                ids.cid(row['raw']) == part, D.REFUSED_DIGEST)
            parts[part] = row['raw']
        self.budget.check()
        return parts

    def _checked_part(self, cid, raw):
        from mesh.runtime.fleet_native_artifacts import SLICE_BYTES
        require(type(raw) is bytes and 0 < len(raw) <= SLICE_BYTES and ids.cid(raw) == cid,
            D.REFUSED_DIGEST)
        self.budget.check()
        require(not self._closed, D.REVOKED)
        return raw

    def close(self):
        with self._close_lock:
            if self.slot is None:
                return
            self._closed = True
            self.worker.stop()
            # The active run still owns staging memory and scratch while a
            # cancelled read returns or its reaped child's cleanup unwinds.
            if not self._running:
                self._release_slot()

    def _release_slot(self):
        self._parts.clear()
        self.faa_parts = None
        os.close(self.slot)
        self.slot = None
