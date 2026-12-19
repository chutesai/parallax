"""Real four-home gRPC launch hold/release/owner-loss integration.

The model is a CPU double; admission, wire, relays, merge, publication and learner
are production objects. The twenty-minute prestart uses the harness virtual clock.
"""
import json
import time
import sys

from mesh.runtime.start_line import (SCHEMA, atomic_json, ready_receipt, release_document,
                                     phase_document, owner_lease, stamp_local_delivery)
from tests.runtime import trunk_syncer_soak as soak


def test_four_real_homes_hold_start_restart_and_owner_loss(tmp_path, monkeypatch):
    if sys.platform == 'darwin':
        # This test exercises home clocks, not PID attestation (covered by the
        # protocol tests). Avoid the macOS ps/sysctl subprocess fallback while
        # gRPC threads are live; fork is unsafe in a multithreaded gRPC process.
        monkeypatch.setattr('mesh.runtime.start_line.boot_id', lambda: 'test-boot')
        monkeypatch.setattr('mesh.runtime.start_line.process_incarnation', lambda pid=None: 'test-process')
    directory = tmp_path / 'launch'
    plan = {'schema': SCHEMA, 'launch_id': 'qualified-launch-001', 'run_id': 'soak',
            'generation': 'test-generation', 'source_sha256': 'a' * 64,
            'warmup_steps': 2, 'not_before': 1200., 'deadline': 1800.,
            'members': {str(n): {'role': 'owner' if n < 2 else 'learner', 'ranks': 1} for n in range(4)}}
    atomic_json(directory / 'plan.json', plan)
    monkeypatch.setenv('MESH_START_LINE_DIR', str(directory))
    backend = soak.RealBackend()
    cfg = soak.SoakConfig(n_learners=4, owners=(0, 1), n_homes=4, n_fragments=8,
                          H=24, period_s=305., absolute_every=2, keep_blobs=8)
    fleet = soak.Fleet(cfg, backend)
    try:
        heads = {p: s.head(p)[0] for s in fleet.syncers.values() for p in s.fragments}
        for _ in range(60):
            fleet.clock.advance(20.)
            assert not fleet.tick_syncers()
        assert not fleet.syncer_errors
        assert all(s.head(p)[0] == heads[p] for s in fleet.syncers.values() for p in s.fragments)
        assert all(not s.clock(p).is_open for s in fleet.syncers.values() for p in s.fragments)
        # Restart a home at the head while the fleet waits; checkpoint and relay
        # persistence use the real restore/replay path, not copied Python state.
        old = fleet.syncers[0]
        transport = fleet.syncer_spies[0]
        fleet.syncers[0] = backend.restart_syncer(fleet, 0, old, transport)
        assert not fleet.syncers[0].tick(fleet.clock())
        rows = [ready_receipt(plan, node=n, rank=0, completed=2, graph_count=1) for n in range(4)]
        release = release_document(plan, rows, now=1200.)
        atomic_json(directory / 'release.json', release)
        atomic_json(directory / 'commit.json', phase_document(release, 'commit'))
        atomic_json(directory / 'run.json', phase_document(release, 'run'))
        assert not fleet.tick_syncers()  # release delivery without owner lease
        atomic_json(directory / 'owner_lease.json', stamp_local_delivery(owner_lease(plan, release, sequence=1)))
        assert not fleet.tick_syncers()
        assert all(s.clock(p).opened_at == fleet.clock() for s in fleet.syncers.values() for p in s.fragments)
        for n, box in fleet.boxes.items():
            # Staggered arrivals within the nominal period, after the long wait.
            box.next_step_at = fleet.clock() + cfg.step_s + n * .25
        # Simulate the launch coordinator throughout healthy training. One
        # real-time 90s lease must not accidentally expire because CPU/gRPC
        # qualification is slower than GPU wall time under concurrent gates.
        original_tick = fleet.tick_syncers
        sequence = [1]
        def renewed_tick():
            sequence[0] += 1
            atomic_json(directory / 'owner_lease.json', stamp_local_delivery(
                owner_lease(plan, release, sequence=sequence[0])))
            return original_tick()
        fleet.tick_syncers = renewed_tick
        fleet.run_periods(1.5)
        fleet.tick_syncers = original_tick
        assert not fleet.syncer_errors, fleet.syncer_errors
        updates = [r for r in fleet.records if r.kind == 'UPDATE']
        assert set(fleet.homes) <= {cfg.home_of(r.fragment_id) for r in updates}
        assert {0, 1, 2, 3} <= {row.node_id for record in updates for row in record.accepted()}
        before = {p: s.head(p)[0] for s in fleet.syncers.values() for p in s.fragments}
        opened = {p: s.clock(p).opened_at for s in fleet.syncers.values() for p in s.fragments}
        expired = stamp_local_delivery(owner_lease(plan, release, sequence=sequence[0] + 1))
        expired['_received_monotonic'] -= 91.
        atomic_json(directory / 'owner_lease.json', expired)
        assert not fleet.tick_syncers()
        fleet.clock.advance(120.)
        assert not fleet.tick_syncers()
        assert all(s.head(p)[0] == before[p] for s in fleet.syncers.values() for p in s.fragments)
        atomic_json(directory / 'owner_lease.json', stamp_local_delivery(owner_lease(plan, release, sequence=sequence[0] + 2)))
        assert not fleet.tick_syncers()
        assert all(s.clock(p).opened_at == opened[p] + 120. for s in fleet.syncers.values() for p in s.fragments)
        assert not fleet.syncer_errors
    finally:
        backend.close(fleet)
