"""Real, bounded CPU M1 bring-up through the installed production package.

This module supplies lifecycle plumbing only. Socket and process readiness do
not constitute acceptance; the causal transcript must pass the M1 consumers.
"""
from contextlib import contextmanager
import hashlib
import json
import tempfile
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import time

from ops.fleet import test_environment as environment

# Bound the complete installed-package startup, three numerical steps and
# departure. This is a harness resource budget, never an operation deadline or
# permission source. Individual signed/IPC/native deadlines remain unchanged.
# The signed CPU/opening allowance is 600s. Real cold boot, the original 120s
# observation, full FAA installation and READY can consume the old 300s watch
# envelope: T-46.G committed just as that watcher stopped a healthy run.
# Observe within the existing signed lifetime; no actor receives a longer
# authority lifetime or a repriced operation budget.
SESSION_BUDGET_S = 600
QUALIFICATION_HIDDEN = 2


@contextmanager
def host_awake():
    """Keep local wall-clock leases runnable through macOS maintenance sleep.

    An idle-sleep assertion alone does not hold a dark-wake session awake.
    Both assertions are scoped to this process and reaped on every exit;
    no power setting or protocol clock is changed.
    """
    if sys.platform != 'darwin':
        yield
        return
    child = subprocess.Popen(['/usr/bin/caffeinate', '-s', '-i', '-w', str(os.getpid())],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        if child.poll() is None:
            child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _native_source_prefix(root: Path) -> Path:
    # Lane checkouts share a campaign prefix with their provisioned tools.
    # A standalone checkout only owns its own source directory.
    root = root.resolve()
    if root.parent.name == 'fin' and root.parent.parent != Path(root.anchor):
        return root.parent.parent
    return root


def _native_path_flags(root: Path, cargo_home: str | None) -> str:
    source_prefix = _native_source_prefix(root)
    cargo_home = Path(cargo_home or Path.home()/'.cargo')
    cargo_home = (root / cargo_home).resolve()
    flags = [f'--remap-path-prefix={source_prefix}=/mesh']
    if not cargo_home.is_relative_to(source_prefix):
        # Rust also embeds file!() locations from registry and git crates.
        # A worktree may use the same registry outside its own campaign.
        flags.append(f'--remap-path-prefix={cargo_home}=/cargo')
    return '\x1f'.join(flags)


def _cargo_transport(messages, manifest: Path) -> Path:
    # Cargo can select a target through either the environment or its config.
    # Use only files this invocation reports for the transport crate.
    outputs = set()
    messages.seek(0)
    for line in messages:
        record = json.loads(line)
        if record.get('reason') == 'compiler-artifact' and record['manifest_path'] == str(manifest):
            outputs.update(map(Path, record['filenames']))
    binaries = [path for path in outputs if path.name == 'pxp2p']
    if len(binaries) != 1:
        raise environment.TestEnvIncomplete('native build must produce one pxp2p executable')
    binary = binaries[0]
    library = binary.with_name('libpxp2p.dylib')
    if library not in outputs or not library.is_file() or not binary.is_file():
        raise environment.TestEnvIncomplete('native build did not produce the executable and its macOS library together')
    return binary


def native_transport(root: Path, out: Path) -> Path:
    """Build the native transport from this tree, at most eight compiler jobs."""
    target = root / os.environ.get('CARGO_TARGET_DIR', '.artifacts/fin/m1drive/cargo')
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL='0',
        CARGO_PROFILE_DEV_DEBUG='0', CARGO_BUILD_JOBS='8')
    # Both compilers map the same source prefix. The package verifier
    # independently checks the resulting binaries for embedded host paths.
    source_prefix = _native_source_prefix(root)
    # Cargo passes registry paths to rustc using the spelling of CARGO_HOME.
    # Give it the same physical path that the compiler's prefix map covers.
    cache = Path(env.get('CARGO_HOME') or Path.home()/'.cargo')
    env['CARGO_HOME'] = str((root / cache).resolve())
    env['CARGO_ENCODED_RUSTFLAGS'] = _native_path_flags(root, env['CARGO_HOME'])
    cargo = shutil.which('cargo', path=env.get('PATH'))
    if cargo is None:
        raise environment.TestEnvIncomplete('native transport build requires cargo')
    manifest = (root/'pxp2p/Cargo.toml').resolve()
    argv = [cargo, 'build', '--release', '--locked', '--offline', '--message-format=json-render-diagnostics',
        '--manifest-path', str(manifest), '--bin', 'pxp2p', '--lib', '-j', '8']
    table = environment.ProcessTable(track_descendants=True)
    try:
        with tempfile.TemporaryFile(dir=out) as messages:
            proc = environment.spawn_logged(argv, log=out/'native-build.log', stdout=messages, cwd=root, env=env,
                on_spawn=lambda child: table.add(child, argv, 'native-build'))
            if proc.wait(timeout=1200) != 0:
                raise environment.TestEnvIncomplete('native transport build failed; see native-build.log')
            binary = _cargo_transport(messages, manifest)
        clang=shutil.which('clang',path=env.get('PATH'))
        if clang is None:
            raise environment.TestEnvIncomplete('native canonical encoding build requires clang')
        argv=[clang,'-O3','-DNDEBUG','-dynamiclib','-undefined','dynamic_lookup',
            '-Wl,-install_name,@loader_path/libmesh_wire_math.dylib',
            '-ffile-prefix-map='+str(source_prefix)+'=/mesh',
            '-I'+sysconfig.get_path('include'),str(root/'mesh/wire/_cbor_native.c'),
            '-o',str(binary.with_name('libmesh_wire_math.dylib'))]
        proc=environment.spawn_logged(argv,log=out/'wire-math-build.log',cwd=root,env=env,
            on_spawn=lambda child: table.add(child, argv, 'native-wire-math-build'))
        if proc.wait(timeout=120) != 0:
            raise environment.TestEnvIncomplete('native canonical encoding build failed; see wire-math-build.log')
    finally:
        table.close()
    return binary


def local_clock_status():
    """Read the real local sensor through either integrated clock API.

    The driver's original reader is strictly local and takes no arguments.
    The newer reader exposes an explicit network option, which CPU controls
    disable. Return the original measurement unchanged; never substitute a
    clock value or reinterpret an internal sensor error as an API fallback.
    """
    import inspect
    from mesh.node_supervisor.self_check import system_clock_status

    options = ({'allow_network_query': False}
        if 'allow_network_query' in inspect.signature(system_clock_status).parameters else {})
    return system_clock_status(**options)


def install_package(root: Path, out: Path, binary: Path) -> Path:
    from ops.build import participant_macos as package

    # Use the same production ceremony as the live session. Its temporary
    # voters are reaped before starting the acceptance voters.
    ceremony = out/'package-ceremony'
    manifest = environment.local_cpu(ceremony, authority=None, run_binding=None, deadline_s=15,
        pxp2p_bin=binary.absolute())
    participant = manifest['commands']['participant']['argv']
    bootstrap = participant[participant.index('--bootstrap')+1]
    prefix = out/'installed'
    package.fresh_install(prefix=prefix, volume=out/'install-volume', trust_dir=out/'install-trust',
        bootstrap=bootstrap, root_pub=(ceremony/'run/root.pub').read_bytes(),
        crl=(ceremony/'run/crl.cbor').read_bytes(), image_class='sim',
        clock=local_clock_status,
        repo=root, pxp2p_bin=binary,
        ed25519_lib=binary.with_name('libpxp2p.dylib'),
        wire_math_lib=binary.with_name('libmesh_wire_math.dylib'))
    _, installed = environment._installed_cpu_package(prefix)
    verify_package_inputs(root, prefix, binary, installed['sha256'])
    return prefix


def verify_package_inputs(root, prefix, binary, package_sha256):
    """Bind the verified installation to this checkout and this native build."""
    from mesh.wire import cbor
    from ops.build import participant_macos as package
    from ops.qual.dyn_fin.causal_check import read_bytes
    from ops.qual.dyn_fin.m1 import EvidenceError

    manifest = read_bytes(prefix/'package-manifest.cbor', 2 << 20)
    if hashlib.sha256(manifest).hexdigest() != package_sha256:
        raise EvidenceError('installed CPU package changed after verification')
    # The builder caches staging inputs by checkout path. Re-read the originals
    # including its normal provenance normalization and runtime binding.
    sources = package._load_source_closure(root)
    sources['bin/pxp2p'] = (0o755, binary.read_bytes())
    for library in ('libpxp2p.dylib', 'libmesh_wire_math.dylib'):
        sources['src/mesh/wire/'+library] = (0o555, binary.with_name(library).read_bytes())
    # The package verifier already checked the generated inventory and class.
    payload = [row for row in cbor.decode(manifest)['files']
        if row['path'] not in ('inventory.cbor', 'IMAGE_CLASS')]
    if payload != package._rows(sources):
        raise EvidenceError('installed CPU source differs from the checkout or native build')


def qualification_policy(*, steps=3):
    """Explicit M1 opt-in to the owner-approved finite CPU founding cohort.

    The ordinary environment default stays off. The actual root ceremony
    signs exact subjects/run/incarnations; no historical G work is invented.
    """
    # Full E2 closure uses the already versioned lossless bulk-sized pages
    # inside the original 1MiB object/64-followup limits.
    if type(steps) is not int or steps not in (3, 4):
        raise environment.TestEnvIncomplete('CPU qualification requires three or four signed steps')
    return dict(bootstrap_contributors=True, state_paging_version=3, cpu_steps=steps, cpu_hidden=QUALIFICATION_HIDDEN)


@contextmanager
def prepared_cpu(root: Path, out: Path):
    from ops.qual.dyn_drills.support import campaign_scope

    with host_awake(), campaign_scope('m1drive-cpu', hold_s=1500) as lock:
        previous = os.environ.get('M_DYN_LOCK_OWNER')
        os.environ['M_DYN_LOCK_OWNER'] = lock['owner']
        try:
            prefix = install_package(root, out, native_transport(root, out))
            yield prefix
        finally:
            if previous is None:
                os.environ.pop('M_DYN_LOCK_OWNER', None)
            else:
                os.environ['M_DYN_LOCK_OWNER'] = previous


@contextmanager
def production_cpu(root: Path, out: Path):
    with prepared_cpu(root, out) as prefix:
        with environment.production_session(
            sealed_topology=root/'ops/qual/dyn_fin/topologies/local-cpu.json',
            out=out/'session', deadline_s=SESSION_BUDGET_S, process_limit=16,
            installed_package=prefix, diagnostic_trace=os.environ.get('MESH_DYN_TRACE')=='1',
            measured_session_join=True, **qualification_policy()) as session:
            yield session


def implementation(hashes):
    from ops.qual.dyn_fin.m1 import EvidenceError
    fields = ('git_head', 'git_tree', 'source_manifest_sha256')
    if (hashes.get('git_dirty') is not False or hashes.get('source_files_match_git_tree') is not True
            or any(not hashes.get(key) for key in fields)
            or not hashes.get('source_files') or not all(hashes['source_files'].values())):
        raise EvidenceError('qualification requires an identified clean committed implementation')
    return tuple(hashes[key] for key in fields)


def verify_controller_receipt(raw, receipt):
    """Bind the export to the original controller's private output descriptor."""
    from ops.qual.dyn_fin.m1 import EvidenceError
    if receipt != hashlib.sha256(raw).hexdigest().encode():
        raise EvidenceError('independent controller receipt differs from exported evidence')


def controller_refusal(output):
    """Preserve the installed controller's bounded diagnostic on exit 3."""
    lines = output.strip().splitlines()
    if lines and len(lines[-1]) <= 4096:
        try:
            row = json.loads(lines[-1])
        except (ValueError, RecursionError):
            row = None
        if (isinstance(row, dict) and all(row.get(key) is False for key in
                ('component_verified', 'acceptance_pass', 'whole_process_controls_qualified'))):
            detail = row.get('refusal')
            if isinstance(detail, str) and 0 < len(detail) <= 240 and detail.isprintable():
                return 'independent causal controller refused: '+detail
    return 'independent causal controller refused; inspect controller.log'


def verify_tamper_receipt(row):
    """Check that the controller exported each required refusal and byte change."""
    import re
    from mesh.node_supervisor.status_codes import SupervisorExit
    from ops.qual.dyn_fin.m1 import EvidenceError

    def changed(before, after):
        return (before != after and all(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)
            for digest in (before, after)))

    if (row.get('control') != 'package-tamper' or row.get('supervisor_returncode') != int(SupervisorExit.CONFIG)
            or not changed(row.get('original_source_sha256'), row.get('changed_source_sha256'))):
        raise EvidenceError('tamper receipt lacks the installed package refusal')
    cases = row.get('trust_controls')
    for name, status in (('root.pub', 'CERT_INVALID'), ('crl.cbor', 'BAD_SIGNATURE')):
        case = cases.get(name) if isinstance(cases, dict) else None
        if (not isinstance(case, dict) or case.get('status') != status
                or not changed(case.get('original_sha256'), case.get('changed_sha256'))):
            raise EvidenceError(f'tamper receipt lacks the {name} refusal')


def verify_tamper_files(run_dir, prefix, victim, row):
    """Reopen the exact baseline trust files, installed source and refused copy."""
    from ops.qual.dyn_fin.control_tamper import SOURCE, trust_mutations
    from ops.qual.dyn_fin.m1 import EvidenceError, evidence_bytes

    cases = row['trust_controls']
    def original(name, limit):
        return evidence_bytes(run_dir, dict(path=name, sha256=cases[name]['original_sha256']), limit=limit)
    for name, changed, _ in trust_mutations(original('root.pub', 32), original('crl.cbor', 128 << 10)):
        if hashlib.sha256(changed).hexdigest() != cases[name]['changed_sha256']:
            raise EvidenceError(f'tamper receipt differs from the changed {name} input')
    source = evidence_bytes(prefix, dict(path=SOURCE, sha256=row['original_source_sha256']), limit=1 << 20)
    changed = evidence_bytes(victim/'installed', dict(path=SOURCE, sha256=row['changed_source_sha256']),
        limit=1 << 20)
    if changed == source or changed != source.replace(b'\n', b'\r', 1):
        raise EvidenceError('tamper receipt differs from the single-byte changed source')


def verify_drain_receipt(report):
    """Match the live denial to the exported donor, wire bytes and process table."""
    import re
    from ops.qual.dyn_fin.causal_completion import probe_follows_exit
    from ops.qual.dyn_fin.m1 import EvidenceError

    receipt = report['controls']['drain-authorization']
    if not probe_follows_exit(receipt.get('exit_observed_ns'), receipt.get('issue_started_ns'),
            receipt.get('health_verified_ns')):
        raise EvidenceError('drain control requires the Issue to start after the observed donor exit')
    steps = report.get('causal_steps_observed')
    processes = report.get('processes_started')
    if not isinstance(steps, list) or not isinstance(processes, list):
        raise EvidenceError('drain receipt requires causal steps and the process table')
    joined = [r for r in steps if isinstance(r, dict) and r.get('step_id') == 'signed_join']
    leaves = [r for r in steps if isinstance(r, dict) and r.get('step_id') == 'drain_handoff_leave']
    if len(joined) != 1 or len(leaves) != 1:
        raise EvidenceError('drain receipt requires one donor Join and departure')
    leave = leaves[0]
    donor = receipt.get('retired_participant')
    pid = receipt.get('natural_exit_pid')
    if (not isinstance(donor, str) or donor not in report['participant_progress']
            or joined[0].get('participant_id') != donor or leave.get('denial_status') != receipt['refusal']
            or type(pid) is not int or pid <= 1 or leave.get('registered_root_pid') != pid):
        raise EvidenceError('drain receipt differs from the observed donor exit or denial')
    roots = [r for r in processes if isinstance(r, dict) and r.get('pid') == pid]
    if (len(roots) != 1 or roots[0].get('role') not in ('participant-0', 'participant-1')
            or roots[0].get('state') != 'reaped' or type(roots[0].get('returncode')) is not int
            or roots[0]['returncode'] != 0):
        raise EvidenceError('drain receipt requires the reaped participant supervisor with exit code zero')
    join = joined[0].get('request')
    if (not isinstance(join, dict) or not isinstance(join.get('sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', join['sha256'])
            or roots[0].get('join_request_sha256') != join['sha256']
            or sum(isinstance(row, dict) and row.get('join_request_sha256') == join['sha256']
                   for row in processes) != 1):
        raise EvidenceError('drain receipt requires the supervisor that made the original donor Join')
    receiver_role = 'participant-1' if roots[0]['role'] == 'participant-0' else 'participant-0'
    receivers = [row for row in processes if isinstance(row, dict) and row.get('role') == receiver_role]
    if (len(receivers) != 1 or receivers[0].get('state') != 'reaped'
            or type(receivers[0].get('returncode')) is not int or receivers[0]['returncode'] != 0):
        raise EvidenceError('drain receipt requires a clean baseline receiver exit')
    retained = receipt.get('retained_sha256')
    expected = {'manifest', 'ready', 'final', 'proof', 'operator_intent', 'native_source', 'handoff_native_source',
        'denial_native_source', 'original_rpc_auth', 'issue_response', 'relay_health_request', 'relay_health_auth'}
    descendants = receipt.get('registered_descendants')
    peer = receipt.get('relay_peer')
    if (not isinstance(retained, dict) or retained.keys() != expected
            or not isinstance(descendants, list) or len(descendants) < 2
            or any(type(child) is not int or child <= 1 or child == pid for child in descendants)
            or leave.get('registered_descendants') != descendants
            or not isinstance(peer, str) or not re.fullmatch('[0-9a-f]{76}', peer)
            or leave.get('relay_peer') != peer):
        raise EvidenceError('drain receipt requires the original process tree, relay and signed records')
    for name, digest in dict(retained, original_issue=receipt.get('original_issue_sha256'),
            relay_health_result=receipt.get('relay_health_sha256')).items():
        reference = leave.get(name)
        if (not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
                or reference != dict(path='causal-bytes/'+digest, sha256=digest)):
            raise EvidenceError('drain receipt differs from the retained '+name)


def controller_report(raw, receipt):
    from ops.qual.dyn_fin.m1 import EvidenceError
    verify_controller_receipt(raw, receipt)
    report = json.loads(raw)
    if (type(report) is not dict or type(report.get('controls')) is not dict
            or set(report['controls']) != {'tamper', 'stopped-trainer', 'drain-authorization'}
            or report.get('whole_process_controls_qualified') is not True
            or report.get('acceptance_pass') is not True):
        raise EvidenceError('missing whole-process controls in controller receipt')
    baseline = report.get('baseline')
    if type(baseline) is not dict or type(report.get('participant_progress')) is not dict:
        raise EvidenceError('missing committed-cut baseline')
    participants = report['participant_progress']
    facts = ['fold', 'upload', 'install', 'handoff', 'departure']
    for subject in participants:
        facts.extend(['progress/'+subject, 'faa/'+subject+'/indexer', 'faa/'+subject+'/router'])
    if len(participants) != 2 or baseline.get('facts') != sorted(facts):
        raise EvidenceError('missing original eleven-fact inventory')
    controls = report['controls']
    package = baseline.get('package_sha256')
    if (type(package) is not str or len(package) != 64
            or any(type(row) is not dict for row in controls.values())
            or controls['stopped-trainer'].get('package_sha256') != package
            or controls['tamper'].get('installed_package_sha256') != package
            or controls['drain-authorization'] != baseline.get('drain_authorization')
            or controls['drain-authorization'].get('refusal') not in ('INCARNATION_STALE', 'REFUSED_AUTH')
            or controls['stopped-trainer'].get('refusal') != 'REFUSED_DEADLINE'):
        raise EvidenceError('control receipt differs from the observed package or refusal')
    verify_tamper_receipt(controls['tamper'])
    if (not baseline.get('run_object_sha256')
            or controls['tamper'].get('run_object_sha256') != baseline['run_object_sha256']):
        raise EvidenceError('tamper victim differs from the signed baseline run')
    from mesh.wire.status import DynError
    from ops.qual.dyn_fin.causal_authorization import verify_stopped_receipt
    stopped = controls['stopped-trainer']
    try:
        verify_stopped_receipt(stopped)
    except DynError as exc:
        raise EvidenceError(str(exc)) from exc
    if stopped['run_object_sha256'] == baseline.get('run_object_sha256'):
        raise EvidenceError('stopped trainer and baseline require distinct signed runs')
    verify_drain_receipt(report)
    installs = report.get('faa_installs')
    if not isinstance(installs, dict) or set(installs) != {key for key in facts if key.startswith('faa/')}:
        raise EvidenceError('missing original FAA installation records')
    return report


def verify_retained_sources(out, report):
    """Reopen every distinct committed byte reference after both sessions."""
    from ops.qual.dyn_fin.m1 import EvidenceError, evidence_bytes
    checked = set()
    pending = [report]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            if 'path' not in value:
                pending.extend(value.values())
                continue
            digest = value.get('sha256')
            if not isinstance(digest, str) or value['path'] != 'causal-bytes/'+digest:
                raise EvidenceError('invalid committed causal byte path')
            if digest not in checked:
                evidence_bytes(out, value)
                checked.add(digest)


class QualifiedCpu:
    """Only execute() constructs this after controller exit and verified teardown."""
    def __init__(self, *args, **kwargs):
        from ops.qual.dyn_fin.m1 import EvidenceError
        raise EvidenceError('independent causal authorization oracle required')


def execute(root: Path, out: Path, *, steps: int, participants: int, relay_count: int) -> QualifiedCpu:
    if type(steps) is not int or steps not in (3, 4) or (participants, relay_count) != (2, 3):
        raise environment.TestEnvIncomplete('production CPU topology requires 3 or 4 signed steps, 2 participants, 3 relays')
    from ops.qual.dyn_fin.causal_check import read_bytes
    from ops.qual.dyn_fin.causal_artifacts import verify_public_transcript, verify_requested_recipe
    from ops.qual.dyn_fin.causal_runtime import start
    from ops.qual.dyn_fin.m1 import EvidenceError, OwnedProcesses, provenance_hashes, sha256_file
    from mesh.wire.status import DynError
    original = implementation(provenance_hashes(root))
    # The child owns BOTH the actual lifecycle table and all typed causal
    # observations. No serialized PIDs/facts are reattached in the parent.
    with prepared_cpu(root, out) as prefix, OwnedProcesses() as registry:
        with (out/'controller.log').open('xb') as log, tempfile.TemporaryFile(dir=out) as channel:
            child = start(registry, root=root, prefix=prefix,
                module='ops.qual.dyn_fin.causal_controller',
                args=['--root', str(root.absolute()), '--prefix', str(prefix), '--out', str(out.absolute()),
                    '--steps', str(steps)],
                stdout=channel)
            # Two sequential production sessions have separate signed runs.
            # Neither session inherits time from the other.
            try:
                code = child.wait(timeout=2*SESSION_BUDGET_S+60)
            finally:
                channel.seek(0)
                output = channel.read(64 << 10)
                log.write(output)
            truncated = channel.read(1)
            if code or truncated:
                raise environment.TestEnvIncomplete(controller_refusal(output if code == 3 and not truncated else b''))
        lines = output.splitlines()
        if not lines:
            raise EvidenceError('original controller emitted no private receipt')
        if not re.fullmatch(rb'[0-9a-f]{64}', lines[-1]):
            raise EvidenceError('original controller emitted a malformed private receipt')
        try:
            raw = read_bytes(out/'controller-result.json', 2 << 20)
            transcript = controller_report(raw, lines[-1])
        except (DynError, ValueError) as exc:
            raise environment.TestEnvIncomplete('controller evidence unavailable or invalid') from exc
        _, installed = environment._installed_cpu_package(prefix)
        if (transcript['baseline']['package_sha256'] != installed['sha256']
                or transcript['baseline']['run_object_sha256'] != sha256_file(out/'artifacts/run-object.cbor')):
            raise EvidenceError('installed package or signed run differs from controller observation')
        verify_tamper_files(out/'artifacts', prefix, out/'tamper', transcript['controls']['tamper'])
        from ops.qual.dyn_fin.causal_check import external_oracle
        from ops.qual.dyn_fin.causal_stopped_wire import verify as verify_stopped_wire
        stopped = transcript['controls']['stopped-trainer']
        stopped_dir = out/'stopped-session/run'
        oracle = external_oracle(stopped_dir)
        verify_requested_recipe(stopped_dir, oracle, steps, hidden=QUALIFICATION_HIDDEN)
        if [row['digest'] for row in oracle.run['packages']] != [bytes.fromhex(installed['sha256'])]:
            raise EvidenceError('stopped trainer RunObject names another installed package')
        verify_stopped_wire(out/'stopped-session/stopped-wire', stopped, oracle)
    verify_retained_sources(out, transcript)
    if implementation(provenance_hashes(root)) != original:
        raise EvidenceError('committed implementation changed during qualification')
    model_config = verify_public_transcript(out, transcript, requested_steps=steps, requested_hidden=QUALIFICATION_HIDDEN)
    result = object.__new__(QualifiedCpu)
    result.transcript, result.implementation, result.out = transcript, original, out.absolute()
    result.transport_sha256 = installed['pxp2p_sha256']
    result.model_config = model_config
    return result
