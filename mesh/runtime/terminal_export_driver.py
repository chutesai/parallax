"""Mandatory final save with assignment-aware stopped-rank control epochs.

Every network operation finishes outside GPU collectives. Failed commands keep
the model resident and return to assignment polling, including after INTENT.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .model_export_final import (best_effort_status, finalizing_key, publish_receipt,
                                 resolve_terminal_assignment, terminal_log, verified_ack, verify_record)
from .promotion_trigger import node_holds
from .terminal_epoch import TerminalEpochPump


class TerminalExportAborted(RuntimeError):
    """An explicit operator decision ended the wait without a verified save."""


def terminal_abort_request(path, *, run_id, generation, launch_id, attempt_id):
    """Read an attempt-scoped local control file, never infer abort from age.

    The caller has write access to the trainer's protected control directory.
    A positive request ID identifies the action; the random attempt binding
    prevents replay across restarts even when the launch ID is reused.
    """
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError('terminal abort control must be a JSON object')
    expected = {'schema': 'terminal_export_abort_v1', 'run_id': str(run_id),
                'generation': str(generation), 'launch_id': str(launch_id),
                'attempt_id': str(attempt_id), 'action': 'abort'}
    if not launch_id or any(value.get(key) != item for key, item in expected.items()):
        raise ValueError('terminal abort control identity mismatch')
    request_id = value.get('request_id')
    if type(request_id) is not int or request_id <= 0:
        raise ValueError('terminal abort control requires a positive integer request_id')
    if value.get('acknowledge_unsaved') is not True:
        raise ValueError('terminal abort requires acknowledge_unsaved=true')
    return dict(expected, request_id=request_id, acknowledge_unsaved=True,
                reason=str(value.get('reason', 'operator requested termination'))[:1000])


def run_terminal_export(*, directory, rank, world_size, document, transport,
                        assignment_query, genesis, promotion_site, controller,
                        trunk, local_finish, retry_s=5., action_timeout_s=15.,
                        pump=None, abort_file=None, launch_id=None):
    """Return only a positively verified final artifact for the current assignment.

    ``local_finish`` joins local worker activity once. It must not contain WAN
    collectives. ``trunk`` supplies separate bounded local settle and final
    node fanout; promotion runs through the pump's filesystem lockstep.
    """
    directory = Path(directory)
    pump = pump or TerminalEpochPump(directory, rank, world_size, timeout_s=0)
    base = dict(document)
    launch_id = str(launch_id or base.get('launch_id', ''))
    abort_file = Path(abort_file) if abort_file else directory / 'operator_abort.json'
    phase = 'QUIESCE'
    scope = None
    current = None
    receipt = None
    receipt_sha = None
    frontiers = []
    started = time.monotonic()
    first_error = None
    last_error_log = float('-inf')

    def decision():
        nonlocal current
        try:
            request = terminal_abort_request(abort_file, run_id=base['run_id'],
                generation=base['generation'], launch_id=launch_id, attempt_id=directory.name)
        except (OSError, ValueError, TypeError) as exc:
            # A stale/malformed local file cannot authorize exit or prevent a
            # valid final save. Surface the rejected control without changing
            # the canonical save state.
            best_effort_status(directory / 'abort-control-rejected.json',
                               {'error': str(exc), 'last_attempt_at': time.time()})
            request = None
        if request is not None:
            return {'action': 'ABORT', 'payload': request}
        if phase == 'QUIESCE':
            return {'action': phase, 'payload': {}}
        state = assignment_query()
        if state.pending_json:
            return {'action': 'PROMOTE', 'payload': {'pending': True}}
        active = resolve_terminal_assignment(state, genesis() if callable(genesis) else genesis,
            run_id=base['run_id'], generation=base['generation'])
        current = dict(base, assignment_revision=int(active.revision),
                       assignment_digest=active.digest(),
                       is_owner=bool(node_holds(active, int(base['node_id']))), owner_drained=False)
        if scope != active.digest():
            return {'action': 'PROMOTE', 'payload': {'document': current, 'pending': False}}
        if phase == 'WAIT_FINALIZING':
            key = finalizing_key(base['run_id'], base['generation'], scope)
            raw = dict(transport.checkpoint_heads_get([key])).get(key)
            value = verify_record(key,raw,run_id=base['run_id']) if raw else None
            if value:
                if (value.get('schema') != 'model_export_finalizing_v1'
                        or value.get('run_id') != base['run_id']
                        or value.get('generation') != base['generation']
                        or value.get('assignment_digest') != scope):
                    raise ValueError('foreign terminal finalizing record')
                return {'action': 'SETTLE_LOCAL', 'payload': {'document': current}}
            return {'action': 'WAIT', 'payload': {}}
        if phase == 'ACK':
            ack = verified_ack(transport, receipt, receipt_sha)
            if ack is not None:
                return {'action': 'COMPLETE', 'payload': {'ack': ack}}
            return {'action': 'WAIT', 'payload': {}}
        return {'action': phase, 'payload': {'document': current}}

    def promote(payload):
        if promotion_site is None:
            if payload.get('pending') or payload.get('document', {}).get('assignment_revision', 0) != 0:
                raise RuntimeError('terminal reassignment requires the promotion site')
            return None
        result = pump.promote(promotion_site, int(base['completed_step']))
        if not payload.get('pending'):
            installed = promotion_site._active or promotion_site.identity_record()
            if installed.digest() != payload['document']['assignment_digest']:
                raise RuntimeError('terminal promotion did not install the current assignment')
        return result

    def intent(payload):
        if rank == 0:
            publish_receipt(transport, payload['document'], intent=True)
        return None

    def drain(payload):
        if controller is None:
            return {'ready': True}
        controller.request_checkpoint_drain()
        if not controller.checkpoint_ready:
            controller.poll(completed_step=controller._terminal_control_step(int(base['completed_step'])))
        return {'ready': bool(controller.checkpoint_ready)}

    def flush(payload):
        if controller is None:
            if payload['document']['is_owner']:
                raise RuntimeError('active terminal owner has no expert controller')
            return []
        controller.flush_final_owner_masters(int(base['completed_step']), timeout_s=action_timeout_s)
        controller.freeze_for_fleet_snapshot(int(base['completed_step']), timeout_s=action_timeout_s)
        bridge = controller.bridge
        rows = []
        for runtime_index, runtime in enumerate(bridge.coordinator.runtimes):
            for expert_id in runtime.owner_expert_ids:
                wire_key = bridge.wire_key_for(runtime_index, int(expert_id))
                key = bridge.key_for_wire(wire_key)
                rows.append({'wire_key': wire_key, 'layer_index': int(key.layer_index),
                             'expert_id': int(expert_id), 'version': int(bridge.issued_floor(key)),
                             'scale_version': int(bridge.issued_scale_floor(key))})
        return rows

    def settle_local(payload):
        if trunk is not None and trunk.learner is not None:
            trunk.learner.final_settle(timeout_s=action_timeout_s)
        return None

    def fanout(payload):
        if trunk is not None:
            return trunk.final_settle(int(base['completed_step']), local_settled=True,
                terminal_directory=pump.active_epoch / 'settled')
        return None

    def drained(payload):
        nonlocal receipt, receipt_sha
        if rank != 0:
            return None
        trunk_rows = []
        if trunk is not None and trunk.learner is not None:
            learner = trunk.learner
            trunk_rows = [{'fragment_id': int(p), 'version': int(learner.version(p)),
                           'digest': str(learner.digest(p))} for p in learner.fragment_ids]
        value = dict(payload['document'], owner_drained=True, trunk_frontiers=trunk_rows,
                     owner_master_flush=controller is not None, expert_frontiers=frontiers)
        receipt, receipt_sha = publish_receipt(transport, value)
        return None

    handlers = {'QUIESCE': lambda _: local_finish(), 'PROMOTE': promote, 'INTENT': intent,
                'DRAIN': drain, 'FLUSH': flush, 'SETTLE_LOCAL': settle_local, 'FANOUT': fanout,
                'DRAINED': drained, 'WAIT': lambda _: None, 'COMPLETE': lambda p: p['ack'],
                'ABORT': lambda p: p}
    while True:
        try:
            command, results = pump.cycle(decision, handlers)
            action, payload = command['action'], command['payload']
            if action == 'ABORT':
                # cycle() has collected every rank's completion, and no GPU
                # collective is outstanding. Keep artifacts and pending
                # receipts intact; this is an unsaved termination, not ACK.
                status = dict(payload, phase='FAILED_ABORTED', verified=False,
                              assignment_digest=scope, last_attempt_at=time.time())
                best_effort_status(directory / f'progress-rank-{rank}.json', status)
                terminal_log('model_export_final_FAILED_ABORTED=' + json.dumps(status, sort_keys=True))
                raise TerminalExportAborted('mandatory final export aborted by operator; save not acknowledged')
            if action == 'QUIESCE':
                phase = 'INTENT'
            elif action == 'PROMOTE':
                scope = None if payload.get('pending') else payload['document']['assignment_digest']
                receipt = receipt_sha = None
                frontiers = []
                phase = 'INTENT'
            elif action == 'INTENT':
                phase = 'DRAIN'
            elif action == 'DRAIN' and all(row['ready'] for row in results):
                phase = 'FLUSH'
            elif action == 'FLUSH':
                frontiers = [row for rows in results for row in rows]
                phase = 'WAIT_FINALIZING'
            elif action == 'SETTLE_LOCAL':
                phase = 'FANOUT'
            elif action == 'FANOUT':
                phase = 'DRAINED'
            elif action == 'DRAINED':
                phase = 'ACK'
            elif action == 'COMPLETE':
                return payload['ack']
            best_effort_status(directory / f'progress-rank-{rank}.json',
                {'phase': phase, 'assignment_digest': scope, 'elapsed_s': time.monotonic()-started,
                 'last_attempt_at': time.time(), 'first_error': first_error})
            if action in ('WAIT', 'PROMOTE', 'DRAIN'):
                time.sleep(max(0., retry_s))
        except TerminalExportAborted:
            raise
        except Exception as exc:
            error = repr(exc)[:1000]
            if first_error is None:
                first_error = error
            if time.monotonic() - last_error_log >= 60.:
                terminal_log('model_export_final_FAILED_PENDING=' + error)
                last_error_log = time.monotonic()
            best_effort_status(directory / f'progress-rank-{rank}.json',
                {'phase': 'FAILED_PENDING', 'action': phase, 'assignment_digest': scope,
                 'first_error': first_error, 'last_error': error,
                 'elapsed_s': time.monotonic()-started, 'last_attempt_at': time.time()})
            time.sleep(max(0., retry_s))
