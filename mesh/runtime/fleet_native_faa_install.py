"""Install both exact cold canonical FAA states at the native bootstrap safe point."""
from contextlib import closing, contextmanager
from pathlib import Path

from mesh.control.native_faa_seed import NAMES, validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_faa import rank_state
from mesh.runtime.fleet_native_faa_basis import targets
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_seed import encode_initial
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


@contextmanager
def _resident(backend, budget, *, phase='faa_initial_install'):
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.participant.backends.mlx import MLXParticipant
    if type(backend) is SparkAttachment:
        import torch
        native = backend.backend
        with native._safe_point():
            def boundary():
                budget.check()
                native._usable()
                native.require_optimizer_boundary()
                native.permission()
                require(not native._drain.is_set() and native.health()['optimizer_steps'] == 0
                        and native.progress().tokens == 0, D.REFUSED_STATE)
            model = native.bindings.model
            def tensor(name, shape, price=False, *, dtype='float32', axes=None):
                value = (model.get_buffer(name.replace('.router.gate.weight', '.router.qb_beta')) if price
                         else model.get_parameter(name))
                require(str(value.dtype) == 'torch.'+dtype and tuple(value.shape) == shape, D.REFUSED_BINDING)
                return value.detach().to(device='cpu', copy=True)
            boundary()
            yield tensor, boundary
            boundary()
    else:
        from mesh.runtime.fleet_formats.torch_tensors import tensor_from_bytes
        from mesh.participant.backends.mlx_native.native import from_device
        from mesh.runtime.fleet_formats.tensors import TensorSpec
        require(type(backend) is MLXParticipant, D.REFUSED_BINDING)
        with budget.locked(backend._lock):
            session = backend._session
            require(session is not None, D.REFUSED_STATE, 'original restored MLX session required')
            def boundary():
                budget.check()
                require(not backend._active and not backend._stopped and backend._fault is None
                        and session is backend._session and not session._active and not session._checkpointing
                        and session.window.microsteps == 0 and backend.health()['optimizer_steps'] == 0
                        and backend.progress().tokens == 0, D.REFUSED_STATE)
                backend._boundary(phase)
            def tensor(name, shape, price=False, *, dtype='float32', axes=None):
                value = session.model.beta[int(name.split('.')[1])] if price else session.model.params[name]
                spec = TensorSpec(name, dtype, shape, axes if axes is not None else (('expert',) if price else ('output', 'input')))
                return tensor_from_bytes(from_device(value, spec))
            boundary()
            yield tensor, boundary
            boundary()


def install(bootstrap, backend):
    """The source, physical comparison, durable write and final check share the original allocation."""
    run, fleet = bootstrap.inputs.run_object, bootstrap.fleet
    policy = validate(run)
    budget = ReadBudget(bootstrap._end, fleet.client.endpoint.cancel)
    from mesh.participant.backends.spark import SparkAttachment
    require(bootstrap._active and (backend.bootstrap if type(backend) is SparkAttachment else
            getattr(backend, '_bootstrap', None)) is bootstrap, D.REFUSED_STATE)
    def current_targets():
        from mesh.wire.status import DynError
        while True:
            budget.check()
            try:
                return targets(fleet.client, deadline=budget.deadline, paired=run.get('native_faa_backward', {}).get('v') == 3)
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    raise
                wait_s = 0.25 if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) else 0.05
                if fleet.client.endpoint.cancel.wait(wait_s):
                    raise DynError(D.REVOKED) from None
    bootstrap.check()
    source = current_targets()
    received = {}
    from mesh.wire.status import DynError
    for name in NAMES:
        while name not in received:
            budget.check()
            try:
                value = rank_state(fleet, source[name], deadline=budget.deadline)
                require(value.version == 0 and ids.cid(value.raw) == policy['states'][name], D.REFUSED_PREDECESSOR)
                received[name] = value.raw
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    raise
                wait_s = 0.25 if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) else 0.05
                if fleet.client.endpoint.cancel.wait(wait_s):
                    raise DynError(D.REVOKED) from None
                source = current_targets()

    from mesh.runtime.fleet_native_faa_successor import identity
    subject = identity(bootstrap)
    with _resident(backend, budget) as (tensor, boundary):
        measured_states = {}
        for name in NAMES:
            measured = encode_initial(run, name=name, config=policy['configs'][name], tensor=tensor, boundary=boundary)
            require(measured == received[name], D.REFUSED_DIGEST, 'native cold numerical FAA state differs')
            measured_states[name] = ids.cid(measured)
        def current():
            nonlocal source
            boundary()
            bootstrap.check()
            now_targets = current_targets()
            if policy['v'] == 1 or run.get('native_initialization', {}).get('v') == 1:
                require(
                    all(now_targets[n]['record_cid'] == source[n]['record_cid'] for n in NAMES),
                    D.HEAD_BELOW_FLOOR,
                )
                source = now_targets
            else:
                require(now_targets == source, D.HEAD_BELOW_FLOOR)
        _persist(bootstrap.state_path, subject, source, received, budget, current, successors=policy['v'] == 2)
        if policy['v'] == 2:
            from mesh.runtime.fleet_native_faa_receiver import OPERATION
            records = {name:source[name]['record_cid'] for name in NAMES}
            while True:
                budget.check()
                report = dict(source_head_cid=source[NAMES[0]]['source_head_cid'], records=records, states=measured_states)
                try:
                    reply = fleet.client.request(OPERATION, report, deadline=budget.deadline)
                    break
                except DynError as exc:
                    if (
                        exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE)
                        or run.get('native_initialization', {}).get('v') != 1
                    ):
                        raise
                    if fleet.client.endpoint.cancel.wait(0.1):
                        raise DynError(D.REVOKED) from None
                    current()
            require(reply == dict(records=records), D.REFUSED_RECEIPT)
            current()
    budget.check()
    return {name:target['record_cid'] for name, target in source.items()}


def _persist(path, identity, source, received, budget, current, *, successors=False):
    with closing(OwnerRpcJournal(Path(path).with_suffix('.native-faa.sqlite'))) as journal:
        require(journal.same_boot, D.UNKNOWN_COMMIT)
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        with _bounded_statements(journal.db, budget.deadline, budget.cancel) as execute:
            execute('CREATE TABLE IF NOT EXISTS native_faa_initial '
                    '(name TEXT PRIMARY KEY, subject BLOB NOT NULL, record_cid BLOB NOT NULL, raw BLOB NOT NULL)')
            execute('BEGIN IMMEDIATE')
            try:
                if successors:
                    execute('CREATE TABLE IF NOT EXISTS native_faa_successor '
                            '(name TEXT PRIMARY KEY, subject BLOB NOT NULL, record_cid BLOB NOT NULL, raw BLOB NOT NULL)')
                    require(execute('SELECT name FROM native_faa_successor LIMIT 1').fetchone() is None,
                            D.REFUSED_PREDECESSOR, 'cold bootstrap cannot reset an installed FAA successor')
                for name in NAMES:
                    record = (identity, source[name]['record_cid'], received[name])
                    execute('INSERT OR IGNORE INTO native_faa_initial VALUES (?,?,?,?)', (name, *record))
                    require(execute('SELECT subject,record_cid,raw FROM native_faa_initial WHERE name=?',
                                    (name,)).fetchone() == record, D.PAYLOAD_FORK)
                current()
                execute('COMMIT')
            except BaseException:
                if journal.db.in_transaction:
                    journal.db.rollback()
                raise
