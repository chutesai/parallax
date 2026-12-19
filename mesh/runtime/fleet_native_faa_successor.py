"""Physical native FAA successor install at an original optimizer boundary."""
from contextlib import closing, contextmanager
from pathlib import Path
import json
import sqlite3
import time

from mesh.control import schema as S
from mesh.control.native_faa_seed import NAMES, validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_faa import TARGET, _faa_target_cache_enabled, rank_version
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def identity(bootstrap):
    return cbor.encode(dict(run_cid=ids.cid(S.RUN_OBJECTS.encode(bootstrap.inputs.run_object)),
        source=bootstrap.source, participant_id=bootstrap.inputs.participant_id,
        incarnation=bootstrap.inputs.incarnation))


def targets(snapshot, previous, policy, *, shape_id=None):
    """Resolve only the published anchors for the original signed model layout."""
    from mesh.participant.backends.mlx_native import frozen
    from mesh.runtime import indexer_faa, router_faa
    from mesh.runtime.fleet_formats.tensors import unpack
    import torch
    name = snapshot.name
    require(name in NAMES and name == previous.name and snapshot.version == previous.version + 1
            and (snapshot.run_id, snapshot.lineage_id) == (previous.run_id, previous.lineage_id),
            D.REFUSED_PREDECESSOR)
    kernel = indexer_faa if name == 'indexer' else router_faa
    state, base = kernel.decode_state(snapshot.raw), kernel.decode_state(previous.raw)
    if shape_id is None or shape_id == frozen.SHAPE:
        pattern = frozen.PATTERN
        specs = frozen.parameter_specs()
    else:
        cfg = frozen.config_for(shape_id)
        pattern = cfg['hybrid_override_pattern']
        specs = frozen.parameter_specs(cfg)
    keys = {k for k in specs if (k.endswith('.router.gate.weight') if name == 'router' else
            any(k.endswith('.index_'+suffix+'.weight') for suffix in ('q_down','q_up','k_down','k_up')))}
    expected_count = pattern.count('E') if name == 'router' else 4 * pattern.count('*')
    require(len(keys) == expected_count and
            set(state['weights']) == set(base['weights']) == keys and state['layout_hash'] == base['layout_hash']
            and state['last_receipt'] is not None
            and state['config'] == base['config']
            and json.dumps(state['config'], sort_keys=True) == json.dumps(unpack(policy['configs'][name]), sort_keys=True),
            D.REFUSED_BINDING)
    weights = kernel.published_weights(state)
    values = {}
    for key in sorted(keys):
        shape = specs[key].shape
        require(tuple(weights[key].shape) == tuple(base['weights'][key].shape) == shape, D.REFUSED_BINDING)
        values[key, False] = weights[key].to(torch.float32)
        if name == 'router':
            price = state['expert_bias'][key]
            require(price.dtype == torch.float32 and tuple(price.shape) == (shape[0],), D.REFUSED_BINDING)
            values[key, True] = -price
    return values


def _bits_equal(left, right):
    import torch
    return left.contiguous().view(torch.int32).equal(right.contiguous().view(torch.int32))


@contextmanager
def physical(backend, values, budget, check):
    """Hold the actual resident lock through durable commit. Undo any failed write."""
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.participant.backends.mlx import MLXParticipant
    import torch
    budget.check()
    if type(backend) is SparkAttachment:
        native = backend.backend
        with native._safe_point(), torch.no_grad():
            native._usable()
            native.require_optimizer_boundary()
            native.permission()
            require(not native._drain.is_set(), D.REVOKED)
            model = native.bindings.model
            live, saved = {}, {}
            for item, value in values.items():
                budget.check()
                key, price = item
                param = (model.get_buffer(key.replace('.router.gate.weight', '.router.qb_beta')) if price
                         else model.get_parameter(key))
                require(param.dtype == torch.float32 and param.shape == value.shape, D.REFUSED_BINDING)
                live[item], saved[item] = param, param.detach().to(device='cpu', copy=True)
            # The same stop lock linearizes the local mutation against a
            # cancel/drain request throughout readback and journal commit.
            with budget.locked(native._control_lock):
                require(not native._cancel.is_set() and not native._drain.is_set(), D.REVOKED)
                check()
                try:
                    for item, param in live.items():
                        budget.check()
                        param.copy_(values[item])
                    for item, param in live.items():
                        budget.check()
                        require(_bits_equal(param.detach().cpu(), values[item]), D.REFUSED_DIGEST)
                    native.permission()
                    check()
                    yield
                except BaseException:
                    for item, param in live.items():
                        param.copy_(saved[item])
                    raise
        return

    from mesh.runtime.fleet_formats.torch_tensors import capture_tensor, tensor_from_bytes
    from mesh.participant.backends.mlx_native.native import from_device, to_device
    from mesh.runtime.fleet_formats.tensors import TensorSpec
    require(type(backend) is MLXParticipant, D.REFUSED_BINDING)
    with budget.locked(backend._lock):
        session = backend._session
        require(session is not None and not backend._active and not backend._stopped
                and backend._fault is None and not session._active and not session._checkpointing
                and session.window.microsteps == 0, D.REFUSED_STATE)
        require(not backend._drain.is_set(), D.REVOKED)
        backend._boundary('faa_successor_install')
        model = session.model
        prior, prior_prices = model.params, model.beta
        params, prices = dict(prior), dict(prior_prices)
        reads = []
        for (key, price), value in values.items():
            budget.check()
            index = int(key.split('.')[1]) if price else key
            table = prices if price else params
            spec = TensorSpec(key, 'float32', tuple(value.shape), ('expert',) if price else ('output', 'input'))
            require(index in table, D.REFUSED_BINDING)
            from_device(table[index], spec)
            table[index] = to_device(capture_tensor(value.contiguous(), source_spec=spec, expected_spec=spec))
            reads.append((price, index, spec, value))
        with backend._commit_guard(budget=budget):
            require(not backend._drain.is_set(), D.REVOKED)
            check()
            model.params, model.beta = params, prices
            try:
                for price, index, spec, value in reads:
                    budget.check()
                    installed = (model.beta if price else model.params)[index]
                    require(_bits_equal(tensor_from_bytes(from_device(installed, spec)), value), D.REFUSED_DIGEST)
                check()
                yield
            except BaseException:
                model.params, model.beta = prior, prior_prices
                raise


def _base(execute, name, subject, *, full):
    fields = 'subject,record_cid' + (',raw' if full else '')
    for table in ('native_faa_successor', 'native_faa_initial'):
        row = execute(f'SELECT {fields} FROM {table} WHERE name=?', (name,)).fetchone()
        if row is not None:
            require(row[0] == subject and ids.is_cid(row[1]), D.PAYLOAD_FORK)
            return row[1:]
    require(False, D.REFUSED_PREDECESSOR, 'original local cold FAA installation required')


def _install_next(bootstrap, backend, budget, check):
    """Read pages before taking the write reservation. Recheck the exact predecessor under it."""
    fleet = bootstrap.fleet
    policy = validate(fleet.run)
    subject = identity(bootstrap)
    path = Path(bootstrap.state_path).with_suffix('.native-faa.sqlite')
    require(path.is_file(), D.REFUSED_PREDECESSOR, 'cold FAA journal required')
    boot = OwnerRpcJournal._boot_identity()
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=rw', uri=True, timeout=0)) as db:
            with _bounded_statements(db, budget.deadline, budget.cancel) as execute:
                def same_boot():
                    require(execute('SELECT boot FROM owner_boot WHERE id=1').fetchone() == (boot,), D.UNKNOWN_COMMIT)
                same_boot()
                for name in NAMES:
                    installed, = _base(execute, name, subject, full=False)
                    poll_body = (
                        dict(name=name, poll_installed_cid=installed)
                        if _faa_target_cache_enabled()
                        else dict(name=name)
                    )
                    query = None
                    for attempt in range(60):
                        try:
                            query = fleet.client.request(TARGET, poll_body, deadline=budget.deadline)
                            break
                        except DynError as exc:
                            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) or attempt >= 59:
                                raise
                            budget.check()
                            remaining = budget.deadline - time.monotonic()
                            if remaining <= 0.0:
                                raise
                            if fleet.client.endpoint.cancel.wait(min(0.25, remaining)):
                                raise DynError(D.REVOKED) from None
                    require(type(query) is dict and set(query) == {'name','source_head_cid','record_cid','peer_id'}
                            and query['name'] == name and ids.is_cid(query['source_head_cid'])
                            and ids.is_cid(query['record_cid']) and type(query['peer_id']) is bytes, D.REFUSED_BINDING)
                    if installed == query['record_cid']:
                        continue
                    original, raw = _base(execute, name, subject, full=True)
                    require(original == installed, D.REFUSED_PREDECESSOR)
                    previous = FaaSnapshot(name, raw)
                    _, snapshot = rank_version(fleet, query, deadline=budget.deadline, predecessor=(original, previous))
                    values = targets(snapshot, previous, policy, shape_id=fleet.run['model']['shape_id'])
                    before = backend.health()['optimizer_steps'], backend.progress().tokens
                    require(type(before[0]) is int and 0 <= before[0] <= cbor.UINT64_MAX, D.REFUSED_STATE)
                    def current():
                        budget.check()
                        check()
                        steps = backend.health()['optimizer_steps']
                        require(type(steps) is int and (steps, backend.progress().tokens) == before,
                                D.REFUSED_PREDECESSOR)
                        require(fleet.client.request(TARGET, dict(name=name), deadline=budget.deadline) == query,
                                D.HEAD_BELOW_FLOOR)
                    execute('BEGIN IMMEDIATE')
                    try:
                        same_boot()
                        require(_base(execute, name, subject, full=True) == (original, raw), D.REFUSED_PREDECESSOR)
                        with physical(backend, values, budget, current):
                            execute('INSERT OR REPLACE INTO native_faa_successor VALUES (?,?,?,?)',
                                    (name, subject, query['record_cid'], snapshot.raw))
                            current()
                            execute('COMMIT')
                    except BaseException:
                        if db.in_transaction:
                            db.rollback()
                        raise
                    return True
    except sqlite3.DatabaseError as exc:
        raise DynError(D.UNKNOWN_COMMIT, 'cannot establish the original native FAA installation') from exc
    return False


def poll(bootstrap, execution):
    """Install at most one next canonical kernel before admitting another native step."""
    from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
    from mesh.runtime.fleet_provider import NativeExecution
    require(type(bootstrap) is NativeBootstrap and type(execution) is NativeExecution
            and execution.inputs is bootstrap.inputs and not bootstrap._active, D.REFUSED_BINDING)
    fleet = bootstrap.fleet
    policy = validate(fleet.run)
    require(policy['v'] == 2 and ids.is_cid(bootstrap.source)
            and S.RUN_OBJECTS.encode(execution.inputs.run_object) == S.RUN_OBJECTS.encode(fleet.run)
            and (execution._backend.bootstrap if execution.spark else execution._backend._bootstrap)
            is bootstrap, D.REFUSED_POLICY)
    budget = ReadBudget(time.monotonic()+fleet.client.query_budget, fleet.client.endpoint.cancel)
    with budget.locked(execution._operations), budget.locked(execution._lock):
        if execution._backend.health()['microsteps_in_window'] != 0:
            return False
        execution._check()
        return _install_next(bootstrap, execution._backend, budget, execution._check)
