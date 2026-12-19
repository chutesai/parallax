"""Sole production acceptance registry. Historical plans are explicit opt-ins.

Producer registry functions are called, never copied. No pytest report or
caller-controlled metadata substitutes for authenticated production evidence.
"""
from dataclasses import dataclass
from importlib import import_module
import sys

COMMON = 'tests/qual/dyn_fin/stage1/test_production.py::test_production_m1_prerequisite'
HISTORICAL_COMMON = 'tests/qual/dyn_drills/test_cases.py::test_real_join_grants_CPU_trainer_seam'
FIXTURE_RELEASE = ('HISTORICAL: K release_fixture supplies lifecycle authority; never acceptance.',)
E_AUTHORITY = ('HISTORICAL: test-owned E ownership/auth/home/head/source rows.',)
I_AUTHORITY = ('HISTORICAL: test-owned I closure/READY/projections.',)
Q_AUTHORITY = ('HISTORICAL: Q ByteReplicas/probe/receipt/projections.',)

_STAGE1 = tuple(f'AT-{s}' for s in ('1','2','3','4','5','6','7','8','9','10','11','12','13','14',
    '15a','15b','16','17','18','19','20','21','22','23','23-FAA','24','25','26','27','28a','28b','29','30','31'))
_STAGE2 = tuple(f'AT-32{s}' for s in 'abcdf')
_STAGE3 = tuple(f'AT-{s}' for s in ('33a','33a.scaled','33a.sign_flipped','33a.replayed',
    '33a.stale','33b','33c','33d','33e','33f','33g','33h','34'))
ATS = (*_STAGE1, *_STAGE2, *_STAGE3, 'AT-35')
ALIASES = {'AT-33o.1': 'AT-33b', '33o.1': 'AT-33b', 'AT-23-EVL': 'AT-23',
    **{at.replace('.', '_'): at for at in _STAGE3 if '.' in at}}


@dataclass(frozen=True)
class Drill:
    at: str
    packages: tuple[str, ...]
    nodes: tuple[str, ...]
    rules: tuple[str, ...]
    gaps: tuple[str, ...] = ()
    timeout_s: int = 600
    test_authority: tuple[str, ...] = FIXTURE_RELEASE
    required_paths: tuple[str, ...] = ()


def validate_aliases(canonical=ATS, aliases=None):
    aliases = ALIASES if aliases is None else aliases
    names = {at.casefold(): at for at in canonical}
    if len(names) != len(canonical):
        raise ValueError('canonical AT collision')
    seen = set(names)
    for alias, target in aliases.items():
        if alias.casefold() in seen or target not in canonical:
            raise ValueError(f'alias collision or unknown target: {alias}')
        seen.add(alias.casefold())


def canonical_at(at):
    validate_aliases()
    if not isinstance(at, str) or at != at.strip():
        raise ValueError('AT must be a nonempty exact selector')
    names = {name.casefold(): name for name in ATS}
    names.update({name.casefold(): target for name, target in ALIASES.items()})
    if at.casefold() not in names:
        raise ValueError(f'unsupported AT: {at}; R5/AT-32e excluded')
    return names[at.casefold()]


def hardware_legs():
    from .fin_stage1 import hardware_legs as producer
    legs = producer()
    legs['at1-fit'] = dict(study_id='fit', evidence_label='h01-fit', at=['AT-1'],
        minimum_trainers=1, classes=['spark-gb10-128','m5max-128'], shape='fine3_f7168_k10',
        rank_count=1, full_replica=True, requires_signed_size=True, numeric_limits='UNSEALED',
        smoke_satisfies=False, cpu_acceptance=False, hardware_pass=False, execution_owner='hwbind')
    for row in legs.values():
        from ops.qual.dyn_hardware.catalog import get
        if get(row['study_id']).evidence_label != row['evidence_label']:
            raise ValueError('hardware study/label handoff drift')
        row['plan_argv'] = [sys.executable, '-m', 'ops.qual.dyn_hardware.run', '--study', row['study_id'],
            '--shape', row['shape'], '--classes', ','.join(row['classes']), '--ranks', '1',
            '--accelerators', '1', '--nodes', str(row['minimum_trainers']), '--plan-only', '--out', 'FRESH']
        row['execute_requires'] = ['hwbind actual parameterized command/evidence binding',
            'signed run/package/source and measured bands/size', 'coordinator host slot']
        row['executed'] = False
    legs['h05-first-smoke']['composition'] = {'spark-gb10-128': 2, 'm5max-128': 1}
    return legs


def registry_mapping():
    from . import fin_stage1 as s1
    from ops.qual.dyn_sim.stage2 import production as s2
    from ops.qual.dyn_sim.stage3 import production as s3
    one, two, three = s1.registry_mapping(), s2.registry_mapping(), s3.registry_mapping()
    if one['common'] != COMMON or two['prerequisite_selector'] != one['prerequisite_selector'] or three['common'] != COMMON:
        raise ValueError('producer COMMON mismatch; fixture COMMON forbidden')
    rows = {}
    selectors = s1.production_selectors()
    if selectors != one['selectors']:
        raise ValueError('Stage1 selector handoff drift')
    for at in _STAGE1:
        cases = s1.select_cases(at)
        rows[at] = dict(nodes=selectors[at], packages=['Stage1'], rules=['frozen target', 'T02'],
            gaps=['positive Stage1 action executor and gate-M1 accepted-cut verifier remain incomplete',
                  *sorted({c.scope + ' separate execution required' for c in cases if c.scope != 'cpu'})],
            timeout_s=max(c.timeout_s for c in cases), test_authority=['actual signed command cuts only'],
            required_paths=['ops/qual/dyn_drills/fin_stage1.py', 'ops/qual/dyn_fin/m1.py', 'ops/fleet/test_environment.py'],
            command=[sys.executable,'-m','ops.qual.dyn_drills.fin_stage1','--at',at,'--execute','--out','FRESH'],
            scope=cases[0].scope, executor_bound=False)
    for at in _STAGE2:
        a = two['adapters'][at]
        rows[at] = dict(nodes=two['selectors'][at], packages=[a['package'], 'R7'], rules=['T03'],
            gaps=['S2-RUN signed observer/handles and S2-PRODUCT current mounts incomplete',
                  'S2-EXEC per-AT action execution unbound'], timeout_s=a['timeout_s'],
            test_authority=['actual production command and signed source only'],
            required_paths=['ops/qual/dyn_sim/stage2/production.py','ops/fleet/test_environment.py','ops/qual/dyn_fin/m1.py'],
            command=a['command'], negative_controls=a['negative_controls'], scope='cpu', executor_bound=a['executor_bound'])
    for at in _STAGE3:
        a = three['adapters'][at]
        rows[at] = dict(nodes=three['selectors'][at], packages=a['packages'], rules=['T04', 'B3.8', *(['33o.1'] if at == 'AT-33b' else [])],
            gaps=['S3-RUN/S3-G/S3-LT/S3-PROOF/S3-T1 live sources and S3-EXEC actions incomplete', *a['outstanding_legs']],
            timeout_s=a['timeout_s'], test_authority=['actual production ingress/current signed same-CAS cuts only'],
            required_paths=['ops/qual/dyn_sim/stage3/production.py', 'ops/fleet/test_environment.py','ops/qual/dyn_fin/m1.py'],
            command=a['command'], negative_controls=a['negative_controls'], scope='cpu', executor_bound=False)
    legs = hardware_legs()
    for at, key in [('AT-1','at1-fit'), ('AT-19','at19-churn'), ('AT-20','at20-capacity')]:
        rows[at].update(nodes=[f'tests/qual/dyn_fin/stage3/test_production.py::test_hardware_delegate[{at}]'],
            command=legs[key]['plan_argv'], scope='hardware', hardware=legs[key],
            gaps=['physical execution and authenticated measured size/bands required; plan/CPU/smoke cannot qualify'])
    rows['AT-35'] = dict(nodes=['tests/qual/dyn_fin/stage3/test_production.py::test_payload_delegate'],
        packages=['E','F','G','LT'], rules=['T08','AT-35'], timeout_s=900,
        gaps=['actual four-node streaming trunk/EVL/mailbox upload/receipt/fetch and EF mounts incomplete',
              'signed R-BUDGET/native packed word inventory and gate-scheduled full traffic need seal'],
        test_authority=['actual four-node traffic and receipt bytes; descriptors/readiness never acceptance'],
        required_paths=['ops/qual/dyn_sim/fin_payload.py'], scope='cpu', executor_bound=False,
        command=[sys.executable,'-m','ops.qual.dyn_sim.fin_payload','--nodes','4','--streaming',
                 '--shape','fine3_f7168_k10','--out','FRESH'], planes=['trunk','evl','mailbox'], minimum_nodes=4)
    if tuple(rows) != ATS:
        raise ValueError('missing/unknown production AT selector')
    seen = set()
    for at, row in rows.items():
        if not row['nodes'] or any(n == HISTORICAL_COMMON or not n.startswith('tests/qual/dyn_fin/') for n in row['nodes']):
            raise ValueError(f'fixture or missing production selector: {at}')
        for node in row['nodes']:
            if node in seen:
                raise ValueError(f'production selector collision: {node}')
            seen.add(node)
        row.update(heavy=True, execution_owner='scale' if at=='AT-31' else 'hwbind' if row['scope']=='hardware' else 'gate',
            scheduled=False, acceptance_pass=False)
    return dict(common=COMMON, prerequisite_selector=one['prerequisite_selector'],
        rows=rows, selectors={at: list(row['nodes']) for at,row in rows.items()},
        aliases=dict(ALIASES), excluded={'AT-32e':'unused/optional'},
        hardware_legs=legs, source_registries=['S1-REGISTRY','S2-REGISTRY','PAYLOAD-STAGE3','HW-AT-REGISTRY'],
        acceptance_pass=False, historical_drills_are_acceptance=False)


def production_selectors():
    return registry_mapping()['selectors']


def common_for(at):
    """Hardware delegates must not inherit a CPU precursor as qualification."""
    row = registry_mapping()['rows'][canonical_at(at)]
    return () if row['scope'] == 'hardware' else (COMMON,)


def validate_collection(at, nodeids):
    """Verify the exact collection, including COMMON; readiness only.

    The command runner must call this before executing its actual collected
    items. A list supplied by a caller is not authenticated run evidence.
    """
    at = canonical_at(at)
    expected = {*common_for(at), *production_selectors()[at]}
    actual = list(nodeids)
    if not actual or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('unknown/missing/duplicate production selectors')
    return None


def production_drill(at):
    at = canonical_at(at)
    row = registry_mapping()['rows'][at]
    return Drill(at, tuple(row['packages']), tuple(row['nodes']), tuple(row['rules']), tuple(row['gaps']),
        row['timeout_s'], tuple(row['test_authority']), tuple(row['required_paths']))


def load_drill(at):
    at = canonical_at(at)
    if at in ('AT-1','AT-31'):
        return production_drill(at)  # No unowned at01.py/at31.py addition.
    suffix = at[3:].lower().replace('-', '_').replace('.', '_')
    module = import_module(f'{__package__}.at{suffix.zfill(2) if suffix.isdigit() else suffix}')
    drill = module.DRILL
    if drill != production_drill(at):
        raise ValueError(f'stale/fixture production declaration: {at}')
    return drill


def load_historical_drill(at, *, full_churn=False):
    """Explicit opt-in; historical test reports never authorize acceptance."""
    at = canonical_at(at)
    suffix = at[3:].lower().replace('-', '_').replace('.', '_')
    module = import_module(f'{__package__}.at{suffix.zfill(2) if suffix.isdigit() else suffix}')
    name = 'HISTORICAL_FULL_DRILL' if full_churn else 'HISTORICAL_DRILL'
    if not hasattr(module, name):
        raise ValueError(f'no historical plan for {at}')
    return getattr(module, name)


def verdict(report, gaps):
    """Necessary pytest checks only; no positive gate-M1 verifier exists yet."""
    tests = report.get('tests', [])
    if report.get('exit_code') != 0 or not tests or report.get('cleanup_ok') is not True:
        return 'FAIL'
    if any(t.get('outcome') != 'passed' or t.get('wasxfail') for t in tests):
        return 'FAIL'
    nodes = [t.get('nodeid') for t in tests]
    if any(not isinstance(n,str) or not n.startswith('tests/qual/dyn_fin/') for n in nodes) or len(set(nodes)) != len(nodes):
        return 'FAIL'
    # Forged acceptance_pass/fixture_sourced/evidence_class flags confer nothing.
    return 'PARTIAL'
