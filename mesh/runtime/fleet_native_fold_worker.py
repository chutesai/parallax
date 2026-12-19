"""Fixed isolated native fold observation over original content-hashed inputs.

This worker owns no fleet credentials or publication capability. Its caller
still owes the independent authenticated recipient/assignment/certification
and original W6 source. The training WORK worker never selects this grammar.
"""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import signal
import sys
import threading
import time

from mesh.control import schema as S
from mesh.control.native_fold_policy import FACTORIES
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_fold_transport import decode
from mesh.runtime.fleet_native_recompute import Recomputed
from mesh.runtime.fleet_native_recompute_worker import (
    NativeReplayWorker, MAX_OBJECT, CONTROLLER_MEMORY, read_object, object_name, publication_guard)
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


OUTPUT_BYTES = MAX_OBJECT
OUTPUT_FILES = 4096


@dataclass(frozen=True)
class NativeFoldObservation:
    training: Recomputed
    state: object
    input_digest: bytes


class NativeFoldReplayWorker(NativeReplayWorker):
    """Separate closed job/result grammar; reuse the original process fences."""
    result_bytes = OUTPUT_BYTES
    runtime_files = OUTPUT_FILES

    def __init__(self, capacity_class, *, scratch, max_bytes, max_memory_bytes, max_cpu_seconds):
        super().__init__(capacity_class, scratch=scratch, max_bytes=max_bytes,
            max_memory_bytes=max_memory_bytes, max_cpu_seconds=max_cpu_seconds)
        self.factory = FACTORIES[capacity_class]
        self._limits = self.max_bytes, self.memory, self.cpu
        self._run_lock = threading.Lock()
        self._inputs = self._input_digest = None
        self.local_recheck = None

    def run(self, manifest, objects, *, deadline, cancel, recheck):
        require(callable(recheck) and self._run_lock.acquire(blocking=False), D.RETRY_UNAVAILABLE)
        def current():
            def expiry():
                if self._inputs is not None:
                    require(time.time_ns()//1_000_000 < self._inputs.original_expiry_unix_ms,
                        D.REFUSED_DEADLINE)
            expiry()
            recheck()
            expiry()
        try:
            return super().run(manifest, objects, deadline=deadline, cancel=cancel, recheck=current)
        finally:
            self._inputs = self._input_digest = None
            self._run_lock.release()

    def bootstrap(self):
        from mesh.runtime import fleet_native_recompute_worker as W
        return W.BOOTSTRAP.replace('mesh.runtime.fleet_native_recompute_worker',
            'mesh.runtime.fleet_native_fold_worker')

    def job(self, manifest, objects, check):
        require(self.factory == FACTORIES[self.capacity_class] and self.isolated is True and
            (self.max_bytes, self.memory, self.cpu) == self._limits and
            self.result_bytes == OUTPUT_BYTES and self.runtime_files == OUTPUT_FILES, D.REFUSED_POLICY)
        source = self.installed_source(objects)
        if source is not None:
            # Its constructor already decoded and validated the complete
            # metadata grammar against this exact immutable manifest.
            inputs, inventory = source.validated_inputs(manifest, capacity_class=self.capacity_class,
                limit=min(self.max_bytes,self.memory-CONTROLLER_MEMORY))
            self._inputs, self._input_digest = inputs, ids.sha256(manifest)
            return inventory
        inputs, replay = decode(manifest, read=objects, boundary=check,
            max_input_bytes=min(self.max_bytes, self.memory-CONTROLLER_MEMORY))
        require(replay['capacity_class'] == self.capacity_class, D.REFUSED_POLICY)
        self._inputs, self._input_digest = inputs, ids.sha256(manifest)
        return unpack(manifest)

    @staticmethod
    def installed_source(objects):
        from mesh.runtime.fleet_native_fold_source import RankNativeFoldSource
        source = getattr(objects,'__self__',None)
        if type(source) is RankNativeFoldSource and getattr(objects,'__func__',None) is RankNativeFoldSource.read:
            return source
        return None

    def input_objects(self, job, objects, check, local):
        source = self.installed_source(objects)
        if source is None:
            yield from super().input_objects(job,objects,check,local)
            return
        from collections import deque
        from itertools import islice
        pending = deque(job['objects'])
        resident = source.resident_inputs() if source.body['v'] == 3 else {}
        while pending:
            # Get checks the current elected root, both qualified subjects,
            # leases and fences, then checks each requested fragment at E.
            # A full-sized part can leave room for smaller later parts. Keep
            # every deferred CID in original order until it is physically read.
            local()
            asked = list(islice(pending, 32))
            group = source.batch(asked, resident=resident, fill=source.body['v'] == 3)
            require(group and next(iter(group)) == asked[0]
                    and list(group) == [cid for cid in asked if cid in group], D.REFUSED_BINDING)
            for _ in asked:
                pending.popleft()
            pending.extendleft(cid for cid in reversed(asked) if cid not in group)
            for cid, raw in group.items():
                local()
                require(callable(self.local_recheck), D.REFUSED_BINDING)
                self.local_recheck()
                require(time.time_ns()//1_000_000 < self._inputs.original_expiry_unix_ms, D.REFUSED_DEADLINE)
                yield cid,bytes(raw)

    def result(self, value, root, check):
        from mesh.runtime.fleet_native_pages import policy, state
        require(type(value) is dict and set(value) == {'training', 'state', 'input_digest'} and
            value['input_digest'] == self._input_digest, D.REFUSED_STATE)
        from mesh.runtime.fleet_native_recompute import decode_result
        training = decode_result(value['training'])
        run = S.RUN_OBJECTS.decode(self._inputs.run)
        row = value['state']
        require(type(row) is dict and set(row) == {'cid', 'size', 'parts'} and ids.is_cid(row['cid']) and
            type(row['size']) is int and type(row['parts']) is tuple and
            all(ids.is_cid(cid) for cid in row['parts']), D.REFUSED_BINDING,
            'invalid native fold output descriptor')
        require(0 < row['size'] <= policy(run)['max_state_bytes'], D.REFUSED_LIMIT,
            'native fold output exceeds its original state bound')
        require(len(row['parts']) == (row['size']+MAX_OBJECT-1)//MAX_OBJECT, D.REFUSED_DIGEST,
            'native fold output part count differs')
        directory = root/'runtime'/'fold-output'
        require(directory.is_dir() and not directory.is_symlink() and
            {p.name for p in directory.iterdir()} == {object_name(cid) for cid in row['parts']}, D.REFUSED_STATE)
        parts = []
        for index, cid in enumerate(row['parts']):
            check()
            raw = read_object(directory, cid)
            require(len(raw) == min(MAX_OBJECT, row['size']-index*MAX_OBJECT), D.REFUSED_DIGEST)
            parts.append(raw)
            check()
        raw = b''.join(parts)
        require(ids.cid(raw) == row['cid'], D.REFUSED_DIGEST)
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        head = HEAD.decode(self._inputs.parent)
        candidate = state(raw, run, head['block'])
        # The parent does not accept even a well-formed child observation
        # for a different original numerical operation or intake vector.
        from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
        from mesh.wire import cbor, envelope
        packet = CONTRIBUTION.decode(envelope.open_envelope(self._inputs.packet)['body'])
        require(training.after['digest'] == packet['rng_context'] and
            training.after['steps'] == self._inputs.source_step and training.optimizer_committed and
            training.actual_tokens == packet['actual_tokens'], D.REFUSED_DIGEST)
        vector = cbor.encode([dict(stream_id=packet['participant_id'], seq=packet['sequence'])])
        for component in ('consumed_sequences', 'evidence_watermarks'):
            require(candidate._rows(candidate.component(component)) == [(None, None, vector)], D.REFUSED_DIGEST)
        check()
        return NativeFoldObservation(training, candidate, self._input_digest)


def spark(inputs, replay, *, read, root, budget):
    require(replay['capacity_class'] == 'spark-gb10-128', D.REFUSED_POLICY)
    from mesh.runtime.fleet_native_fold_recompute import recompute
    return recompute(inputs, replay, read=read, root=root,
        deadline=budget.deadline, recheck=budget.check)


def mlx(inputs, replay, *, read, root, budget):
    require(replay['capacity_class'] == 'm5max-128', D.REFUSED_POLICY)
    from mesh.runtime.fleet_native_fold_recompute import recompute
    return recompute(inputs, replay, read=read, root=root,
        deadline=budget.deadline, recheck=budget.check)


def _compute(factory, job, root, digest, budget):
    inputs, replay = decode(job, read=lambda cid:read_object(root, cid), boundary=budget.check)
    require(factory == FACTORIES[replay['capacity_class']], D.REFUSED_POLICY)
    target = {FACTORIES['spark-gb10-128']:spark, FACTORIES['m5max-128']:mlx}[factory]
    result = target(inputs, replay, read=lambda cid:read_object(root, cid), root=root, budget=budget)
    budget.check()
    raw = result.state.to_bytes()
    from mesh.runtime.fleet_native_pages import policy
    require(0 < len(raw) <= policy(S.RUN_OBJECTS.decode(inputs.run))['max_state_bytes'],
        D.REFUSED_LIMIT, 'native fold output exceeds its original state bound')
    directory = root/'runtime'/'fold-output'
    directory.mkdir(mode=0o700)
    parts = []
    for offset in range(0, len(raw), MAX_OBJECT):
        budget.check()
        part = raw[offset:offset+MAX_OBJECT]
        cid = ids.cid(part)
        path = directory/object_name(cid)
        if path.exists():require(read_object(directory, cid) == part, D.REFUSED_DIGEST)
        else:
            with path.open('xb') as stream:
                stream.write(part)
                stream.flush(); os.fsync(stream.fileno())
        parts.append(cid)
    budget.check()
    return dict(training=asdict(result.training),
        state=dict(cid=ids.cid(raw), size=len(raw), parts=tuple(parts)), input_digest=digest)


def main():
    factory, directory, digest, deadline = sys.argv[1:]
    root, budget = Path(directory), ReadBudget(float(deadline), None)
    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            try:os.waitpid(-1, 0)
            except ChildProcessError:raise SystemExit(1)
    signal.signal(signal.SIGTERM, terminate)
    result, status, digest = b'', D.REFUSED_STATE, bytes.fromhex(digest)
    try:
        budget.check()
        require(factory in FACTORIES.values(), D.REFUSED_POLICY)
        target = root/'job'
        with open(target, 'rb', opener=lambda path, flags:os.open(path, flags | os.O_NOFOLLOW)) as stream:
            raw = stream.read(MAX_OBJECT+1)
        require(0 < len(raw) <= MAX_OBJECT and ids.sha256(raw) == digest, D.REFUSED_DIGEST)
        from mesh.runtime.fleet_native_worker_files import file_scope
        with file_scope(root, budget):
            result = _compute(factory, raw, root, digest, budget)
        budget.check()
        status = D.OK
    except DynError as exc:status = exc.status
    except Exception:status = D.REFUSED_STATE
    raw = pack(dict(status=int(status), result=result, job=digest))
    require(len(raw) <= OUTPUT_BYTES, D.REFUSED_LIMIT)
    with publication_guard(root, budget, write=True):
        with (root/'result.tmp').open('xb') as stream:
            stream.write(raw)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(root/'result.tmp', root/'result')
    # Keep this child and its group leader owned until the parent's exact
    # teardown; the shared controller also covers compiler/kernel children.
    while time.monotonic() < budget.deadline:time.sleep(.02)
    return 1


if __name__ == '__main__':raise SystemExit(main())
