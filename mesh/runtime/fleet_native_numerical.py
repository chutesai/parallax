"""Actual native numerical readback, using the original checkpoint grammars.

These local observations are input to independent numerical verification. A
digest, even one obtained from the real device, is not G productive evidence,
a T2/T5 acceptance or an E/F/FAA/install permit. No device is imported until
an already attached backend is captured.
"""
from dataclasses import asdict
from contextlib import nullcontext
from functools import lru_cache
from threading import get_ident

from mesh.runtime.fleet_formats.tensors import pack
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


SPARK = 'spark-full-numerical-chunks-v1'
MLX = 'mlx-full-numerical-records-v1'


@lru_cache(maxsize=8192, typed=True)
def _short_record_preimage(name, size, checksum):
    return pack((name, size, checksum))


def mlx_record_preimage(name, size, checksum):
    # Bytes fed to the original stream hash. Never retain tensor data,
    # a resulting stream root, or a decision about the current checkpoint.
    if (type(name) is str and len(name) <= 128 and type(checksum) is bytes and len(checksum) == 32
            and type(size) is int and 0 <= size < 1 << 32):
        return _short_record_preimage(name, size, checksum)
    return pack((name, size, checksum))


def validate(value):
    require(type(value) is dict and set(value) ==
        {'v', 'format', 'digest', 'steps', 'productive_tokens', 'microsteps'} and
        type(value['v']) is int and value['v'] == 1 and value['format'] in (SPARK, MLX) and
        type(value['digest']) is bytes and len(value['digest']) == 32 and
        all(type(value[k]) is int and 0 <= value[k] <= (1 << 64)-1
            for k in ('steps', 'productive_tokens', 'microsteps')), D.REFUSED_BINDING)
    return value


def check_accumulation(before, result, class_row):
    """Check one authenticated numerical observation against the learner's signed window."""
    count = class_row['accumulation']
    start = before['microsteps']
    require(type(count) is int and count > 0 and 0 <= start < count, D.REFUSED_DIGEST)
    advanced = start + int(result['actual_tokens'] > 0)
    committed = advanced == count
    require(result['optimizer_committed'] is committed and
            result['after']['microsteps'] == (0 if committed else advanced), D.REFUSED_DIGEST,
            'optimizer commit or accumulated gradient count differs from the signed class')


def capture(backend, *, pulling=False, boundary=lambda: None, checkpoint=None):
    """Hash every actual model/optimizer/owner/RNG/accumulation checkpoint leaf.

    Spark excludes ONLY its top-level elapsed_ns, which is not numerical
    state. Its original bounded tensor-chunk writer hashes all payload bits;
    the sink discards chunks after hashing, without writing checkpoint files.
    MLX already excludes wall time and streams its complete original records.
    The caller holds NativeExecution's operation lock. The original backend
    safe point still owns every physical read, including live bookkeeping.
    """
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.participant.backends.mlx import MLXParticipant
    require(type(backend) in (SparkAttachment, MLXParticipant), D.REFUSED_BINDING)
    require(type(pulling) is bool, D.REFUSED_BINDING)
    require(callable(boundary), D.REFUSED_BINDING)
    if checkpoint is not None:
        from mesh.runtime.fleet_native_replay_archive import _Capture
        require(type(checkpoint) is _Capture, D.REFUSED_BINDING)
    boundary()
    if pulling:
        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
        stream = backend.backend.stream if type(backend) is SparkAttachment else backend.provider
        journal = getattr(stream, 'numerical_journal', None)
        require(type(journal) is NativeNumericalJournal and journal.backend is backend and
            journal._active is not None and journal._active.thread == get_ident() and
            journal._active.original is None, D.REFUSED_STATE,
            'before-math readback requires the original real stream dispatch thread')
    if type(backend) is SparkAttachment:
        from mesh.backends.spark_gb10.checkpoint import _tree
        from mesh.backends.spark_gb10.tensors import snapshot_tree
        import torch
        b = backend.backend
        with nullcontext() if pulling else b._safe_point():
            if pulling:
                # The real stream invokes this on its dispatch thread INSIDE
                # SparkBackend.step's original non-reentrant safe-point lock,
                # after selecting input and before tensor conversion/math.
                require(b._lock.locked() and b._status == 'training' and b._phase == 'before_pull' and
                    not b._tainted and not b._cancel.is_set() and not b._drain.is_set(), D.REFUSED_STATE)
            else:
                b._usable()
            b.permission()
            b._model_state_layout_only()
            # Do not reuse storage/version caches across captures. Every
            # observation must read actual resident bytes again.
            # The original chunk sink provides a cheap local cancellation /
            # unchanged-budget check at every bounded payload, not a network
            # permission query per tensor chunk.
            def chunk(digest, raw):
                boundary()
                if checkpoint is not None:
                    checkpoint.spark_chunk(digest, raw)
            state = {n: _tree(getattr(obj, 'checkpoint_state', obj.state_dict)(), chunk)
                     for n, obj in b.bindings.state_objects.items()}
            rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
            if b.bindings.device.startswith('cuda'):
                rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(b.bindings.device))
            raw = pack(dict(format='spark-local-chunks-v1', context=asdict(b.context),
                state=state, rng=rng, steps=b._steps, tokens=b._tokens))
            result = dict(v=1, format=SPARK, digest=ids.sha256(raw), steps=b._steps,
                productive_tokens=b._tokens, microsteps=b.window.microsteps if b.window else 0)
            if checkpoint is not None:
                from mesh.runtime.fleet_formats.tensors import unpack
                checkpoint.spark_manifest(pack(dict(unpack(raw), elapsed_ns=b.progress().elapsed_ns)))
            b.permission()
    else:
        with backend._lock:
            require((backend._active and backend._phase == 'pull' if pulling else not backend._active) and
                backend._fault is None and
                not backend._cancel.is_set() and not backend._drain.is_set(), D.REFUSED_STATE)
            # Preserve the host phase while its real pull is still executing.
            backend._boundary('pull' if pulling else 'numerical_capture')
            # This refreshes the ORIGINAL physical RNG/intake producer and
            # serializes the full actual session, owner and schedule.
            def record(value):
                boundary()
                if checkpoint is not None:
                    checkpoint.mlx_record(value)
            if pulling:
                from mesh.participant.backends.mlx_state import stream_checkpoint
                backend._refresh_physical_bookkeeping()
                receipt = stream_checkpoint(backend._ensure_session(), record)
            else:
                receipt = backend.capture_state(record)
            session = backend._session
            result = dict(v=1, format=MLX, digest=receipt.root,
                steps=session.counters['steps'], productive_tokens=session.counters['productive_tokens'],
                microsteps=session.window.microsteps)
            backend._boundary('pull' if pulling else 'numerical_capture')
    boundary()
    return validate(result)
