#!/usr/bin/env python3
"""Coordinator-side eligible-adopter pool watch (R3, 2026-09-07).

One additive call per ``OwnerSupervisor.tick`` (ops/fleet/owner_failover.py):

    from ops.fleet import adopter_pool
    adopter_pool.after_tick(self, cohort, rows, errors, status)

Under an automatic-failover plan (``plan['min_adopter_pool']`` sealed by
``ops/fleet/start_line.py create``) it recomputes the LIVE eligible pool from
this tick's presence rows -- learners holding no block whose every rank
heartbeats ``capabilities.promotion_trigger.adopter_eligible`` (the readiness
receipt's attestation rides every heartbeat) plus reachable cold
``plan['standby']`` hosts -- publishes it as ``status['adopter_pool']`` and
alarms ``adopter_pool_exhausted`` (stable ``MESH_COORDINATOR_ALARM`` reason,
once per minute while it holds) when the pool is below the minimum. Legacy
plans (no ``min_adopter_pool``) are untouched: no status key, no alarm.
Exception-safe: a failure here is logged as ``adopter_pool_error`` and never
stops lease renewal.
"""
from __future__ import annotations

from mesh.runtime.failover_profile import live_adopter_pool


def after_tick(supervisor, cohort, rows, errors, status) -> dict | None:
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    plan = supervisor.plan
    if plan.get('min_adopter_pool') is None:
        return None
    try:
        holders = set(cohort.get('required', ())) | set(cohort.get('degraded', ()))
        pool = live_adopter_pool(plan, list(rows), owners=holders, errors=dict(errors or {}),
                                 fresh=lambda node: supervisor._learner_fresh(rows, node))
    except Exception as exc:  # noqa: BLE001 - the pool watch never stops lease renewal
        supervisor.alarm('adopter_pool_error', detail=repr(exc)[:200])
        return None
    status['adopter_pool'] = pool
    if pool['exhausted']:
        supervisor.alarm('adopter_pool_exhausted', pool=int(pool['size']), minimum=int(pool['min']),
                         eligible=list(pool['eligible']), cold=list(pool['standby_cold']),
                         ineligible=dict(pool['ineligible']))
    return pool
