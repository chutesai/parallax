"""Installed launcher batch size from the original qualified class reader.

An omitted CLI count selects the signed microbatch, never a local default.
This read grants no attachment, ownership or training permission. The source
composer still repeats its original accumulation and exact batch checks.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def rows(client, run, *, backend):
    from mesh.node_supervisor.rank_bridge import RankClient
    require(type(client) is RankClient and backend in ('cuda','mlx-metal'),D.REFUSED_BINDING)
    valid_shape = (
        run['model']['shape_id'] in S.OPTIMIZED_PRODUCTION_SHAPES
        if S.optimized_recipe_enabled(run)
        else run['model']['shape_id'] == 'fine3_f7168_k10'
    )
    require(run['execution_profile'] == 'production' and run['rank_count'] == 1 and
        valid_shape and run['model']['sequence_length'] == 4096,
        D.REFUSED_POLICY)
    import os
    import time
    from mesh.wire.status import DynError
    from mesh.runtime.fleet_native_window import validate_class
    timing = run.get('timing') or {}
    t_ready_s = float(timing.get('T_ready', 180_000)) / 1000.0
    t_open_s = float(timing.get('T_open_max', 600_000)) / 1000.0
    budget_s = min(600.0, max(180.0, t_ready_s, t_open_s))
    raw_override = os.environ.get('MESH_NATIVE_BATCH_DEADLINE_S', '').strip()
    if raw_override:
        try:
            budget_s = max(5.0, min(600.0, float(raw_override)))
        except ValueError:
            pass
    deadline = time.monotonic() + budget_s
    _TRANSIENT = (
        D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
        D.RELAY_BUSY, D.RATE_LIMITED, D.REFUSED_DEADLINE, D.REFUSED_PREDECESSOR,
    )
    def _is_transient(err: DynError) -> bool:
        return err.status in _TRANSIENT or (
            err.status == D.REFUSED_LIMIT and 'rank bridge' in str(err)
        )
    while True:
        try:
            current = client.request('NativeClass', {})
            break
        except DynError as exc:
            if time.monotonic() >= deadline:
                raise
            if _is_transient(exc):
                require(not client.endpoint.cancel.wait(0.5), D.REVOKED)
                continue
            if exc.status == D.REFUSED_AUTH:
                try:
                    obs = client.request('OpeningObserve', {})
                except DynError as obs_exc:
                    if _is_transient(obs_exc):
                        from mesh.control import open_admission as _OA_batch
                        if _OA_batch.is_enabled(run):
                            try:
                                client.request('NativeReport', dict(
                                    steps=0, tokens=0, elapsed_ns=0, healthy=True, phase='training_ready',
                                ))
                            except DynError:
                                pass
                        require(not client.endpoint.cancel.wait(0.5), D.REVOKED)
                        continue
                    raise exc from None
                if type(obs) is dict and obs.get('run_status') == 'TRAINING':
                    try:
                        client.request('NativeReport', dict(
                            steps=0, tokens=0, elapsed_ns=0, healthy=True, phase='training_ready',
                        ))
                    except DynError as rep_exc:
                        if not _is_transient(rep_exc):
                            raise
                    require(not client.endpoint.cancel.wait(1.0), D.REVOKED)
                    continue
            raise
    binding = validate_class(current,client=client,run=run)
    require(binding.capacity_class == {'cuda':'spark-gb10-128','mlx-metal':'m5max-128'}[backend] and
        binding.backend == backend and current['capability_limits'] == run['capability_limits'] and
        binding.execution_profile == 'production' and S.binding_of(run) == S.binding_of(client.context),
        D.REFUSED_POLICY)
    count,remainder = divmod(current['microbatch_tokens'],run['model']['sequence_length'])
    require(count > 0 and remainder == 0,D.REFUSED_POLICY,
        'signed native microbatch must contain complete frozen sequences')
    require(not client.endpoint.cancel.is_set(),D.REVOKED)
    return count
