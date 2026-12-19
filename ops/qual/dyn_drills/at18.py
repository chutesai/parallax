"""AT-18 S4 development client churn. Complete S5 qualification stays pending."""
from .model import Drill, FIXTURE_RELEASE

HISTORICAL_DRILL = Drill(
    'AT-18', ('A1', 'B', 'R0', 'E0', 'G', 'I', 'Q', 'N', 'J', 'L5'),
    ('tests/qual/dyn_drills/test_churn.py::test_AT18_S4_real_client_dev_churn',),
    ('C-RC2-27', 'C-RC2-30', 'C-RC2-31', 'C-RC2-50', 'C-RC2-51'),
    ('L5 pending: S4 dev fleet has no real FAA authorities, opening proof or T-46.G.',
     'CPU owner banks are local fixture workload, without committed ownership or publication. '
     'Full-fleet exact handoff, mid-run block delivery, voter replacement during a move and bounded block recovery are NOT-done.',
     'One-way IP-3 is NOT-done: W0.3 Proxy applies the same policy in both socket pumps.',
     'R0 run_backbone fleet is real; ComposedRelayRuntime/G ownership composition is NOT-done in this dev fleet. '
     'Missing own/head/faa/round/range rows never yield vacuous invariant PASS.',
     'Development churn uses sealed T_observe phase spacing; it does not qualify the C-RC2-50 gate churn rates.'),
    timeout_s=900, test_authority=FIXTURE_RELEASE,
)

# Explicit integrator-scheduled mode. The historical development recipe stays available.
HISTORICAL_FULL_DRILL = Drill(
    'AT-18', HISTORICAL_DRILL.packages,
    ('tests/qual/dyn_drills/test_full_churn.py::test_AT18_S5_full_churn_two_hours_CPU',),
    HISTORICAL_DRILL.rules + ('C-RC2-52', 'C-RC2-54'),
    ('L5/N test authorities: epoch-1 own/head install, READY import, capability verifier, '
     'supervisor handle, FAA schemas/work proofs/receipts and fixture WIRE-4 route.',
     'CPU optimizer banks are fixture workload; exact block handoff/publication, '
     'mid-move voter replacement, trainer SIGKILL/SIGSTOP, etcd leader kill and IP-3 remain unqualified.',
     'L5 relay replacement stops/starts real identities from the sealed RelaySet; '
     'Registry drain/gone/admit and production Ping/BACK self-probe are not composed.',
     'L5 SinkSidecar discovery is a loopback fixture; X2 sidecar networking is not qualified.'),
    timeout_s=10800,
    test_authority=FIXTURE_RELEASE + ('Full churn itself uses J T-46.G, N FAA and L5 composition; '
        'K release_fixture is confined to the separate common precursor. AT-1 sizing is placeholder.',),
    required_paths=('tests/dyn/l5/helpers.py', 'mesh/control/services/opening.py',
                    'mesh/runtime/backbone/dyn_handlers/faa.py',
                    'ops/qual/dyn_sim/process.py', 'tests/dyn/_harness/etcd.py'),
)


def grant_overlaps(grants):
    """Half-open visit/part intervals, including split tiles (B3.9.4)."""
    spans = []
    for grant in grants:
        if grant['state'] != 'OUTSTANDING':
            continue
        v = grant['visit_interval']
        start = (v['tile_start'], v.get('start_part', 0))
        end = ((v['tile_end']-1, v['end_part']) if 'end_part' in v else (v['tile_end'], 0))
        if end <= start:
            raise ValueError('invalid committed grant interval')
        spans.append((start, end, grant['range_id']))
    spans.sort()
    return [(a[2], b[2]) for i, a in enumerate(spans) for b in spans[i+1:]
        if max(a[0], b[0]) < min(a[1], b[1])]


def sample_committed(store, run_id, *, previous_clock=None):
    """Real CBOR rows from a revision-pinned Range, never watch events.

    Missing lanes are NOT-done; a data-less fleet cannot pass an invariant.
    Head ownership is read at the publication's commit revision, not the
    latest ownership term. FAA/round election provenance needs the owner seam.
    """
    from mesh.control import schema as S
    from mesh.data.grants import AGGREGATE, RANGE
    from mesh.runtime.owner_assignment import OWN_ROW
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.wire import ids
    rows, revision = store.range_prefix('/'+run_id+'/')
    own_p = S.Partition(run_id, 'ownership')
    grants_p = S.Partition(run_id, 'grants')
    checks = {}
    owners = [OWN_ROW.decode(row.value) for row in rows if row.key.startswith(own_p.key('own/'))]
    checks['dual-holder'] = dict(status='NOT-done' if not owners else 'SAMPLED', count=len(owners),
        non_active=[row['block'] for row in owners if row['state'] != 'ACTIVE'])
    stale, heads = [], 0
    for row in rows:
        if row.key.startswith(own_p.key('head/')):
            head = HEAD.decode(row.value)
            own, _ = store.get(own_p.key('own/'+row.key.rsplit('/', 1)[1]), revision=row.mod_revision)
            heads += 1
            if own is None or OWN_ROW.decode(own.value)['term'] != head['term']:
                stale.append(dict(key=row.key, commit_revision=row.mod_revision))
    checks['stale-term-head'] = dict(status=('FAIL' if stale else 'SAMPLED') if heads else 'NOT-done',
        count=heads, stale=stale)
    checks['stale-term-faa-round'] = dict(status='NOT-done',
        reason='FAA missing; F round.term is a row counter, not the svc election generation')
    aggregate = next((row for row in rows if row.key == grants_p.key('aggregate')), None)
    clock = AGGREGATE.decode(aggregate.value)['served'] if aggregate else None
    checks['monotone-clock'] = dict(status='NOT-done' if clock is None else (
        'FAIL' if previous_clock is not None and clock < previous_clock else 'SAMPLED'), value=clock)
    grants = [RANGE.decode(row.value) for row in rows if row.key.startswith(grants_p.key('range/'))]
    overlaps = grant_overlaps(grants)
    checks['grant-overlap'] = dict(status=('FAIL' if overlaps else 'SAMPLED') if grants else 'NOT-done',
        count=len(grants), overlaps=overlaps)
    return dict(read_revision=revision, clock=clock, checks=checks,
        rows=[dict(key=row.key, mod_revision=row.mod_revision, sha256=ids.sha256(row.value).hex()) for row in rows])


# Default dispatch calls the sole production registry; old authorities are historical.
from .model import production_drill
DRILL = production_drill('AT-18')
