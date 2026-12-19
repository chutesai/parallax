"""Released local study orchestration over pinned packaged participant commands.

Each operation must write its own observation file. Exit zero, a caller's
pre-existing JSON, or a preflight receipt is insufficient. Hardware assessment
remains separate from software execution and cannot be granted by this module.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

from ops.qual.dyn_hardware.binding import VerifiedInputs, require
from ops.qual.dyn_hardware.catalog import get, phase_ids
from ops.qual.dyn_hardware.evidence import assess_phase
from ops.qual.dyn_hardware.installed import InstalledState
from ops.qual.dyn_hardware.packages import BoundPackage, PackageInputs
from ops.qual.dyn_hardware.process import spawn_if_released, refuse_argv


def _mixed_bytes(path):
    """Capture one bounded regular file buffer without following symlinks."""
    import os
    import stat
    from .mixed_commands import absolute
    path = Path(absolute(str(path)))
    require(not any(p.is_symlink() for p in path.parents), 'symlink input parent refused')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= 2 << 20, 'bounded regular release input required')
        raw = stream.read((2 << 20) + 1)
    require(len(raw) <= 2 << 20, 'release input grew beyond cap')
    return raw


def read_mixed_json(path, expected_sha256=None):
    """Operator checklist JSON, never a signed runtime record."""
    import hashlib
    from .mixed_commands import hexpin
    raw = _mixed_bytes(path)
    if expected_sha256 is not None:
        require(hashlib.sha256(raw).hexdigest() == hexpin(expected_sha256), 'independent release pin differs')

    def pairs(rows):
        out = {}
        for key, value in rows:
            require(key not in out, 'duplicate JSON key')
            out[key] = value
        return out

    def bad_constant(value):
        raise ValueError('nonfinite JSON value: ' + value)

    doc = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)
    require(type(doc) is dict, 'release object required')
    return doc


MIXED_PREREQUISITES = frozenset({
    'cpu-acceptance', 'control-no-training', 'control-no-upload', 'control-no-install',
    'smoke-spark-0', 'smoke-spark-1', 'smoke-mac', 'owner-coverage', 'corpus',
    'canonical-initial-state', 'relay-package', 'network', 'slots-and-clocks',
    'checkpoint-budget', 'lifecycle-mounts', 'sparkperf4-release',
})


def mixed_release_problems(document, *, now_ms):
    """Return checklist gaps; existence/passing booleans alone never authorize launch."""
    from .mixed_commands import CLASSES, hexpin, inventory
    problems = []
    try:
        require(document.get('schema') == 'hwfirst-release-v1', 'versioned mixed release required')
        hexpin(document['source_commit'], 40)
        hexpin(document['source_sha256'])
        rows = inventory(document)
        actual = [c.public() for c in rows]
        # JSON round-trip only normalizes tuple/list representation.
        require(document.get('commands') == json.loads(json.dumps(actual)), 'materialized command inventory differs')
        require(document.get('participants') == {'spark-gb10-128': 2, 'm5max-128': 1}, 'composition differs')
        require(document.get('third_party_relays') is False and document.get('trainer_peer_dials') is False,
                'relay-only own-network policy required')
        require(document.get('single_operator') is True and document.get('failure_domain') == 'ds',
                'truthful reduced diversity required')
        evidence = document.get('evidence_files', {})
        require(type(evidence) is dict, 'original prerequisite references required')
        for name in sorted(MIXED_PREREQUISITES):
            if name not in evidence:
                problems.append('missing original prerequisite: ' + name)
                continue
            ref = evidence[name]
            record = read_mixed_json(ref['path'], ref['sha256'])
            require(record.get('source_commit') == document['source_commit'], 'stale source: ' + name)
            require(record.get('provenance') == 'original-execution' and record.get('result') == 'PASS',
                    'fixture/missing/failed prerequisite: ' + name)
            profile = 'cpu' if name.startswith(('cpu-', 'control-')) else 'production'
            require(record.get('execution_profile') == profile, 'execution profile differs: ' + name)
            require(type(record.get('time_unix_ms')) is int and 0 <= record['time_unix_ms'] <= now_ms,
                    'future/missing prerequisite time: ' + name)
            if name == 'slots-and-clocks':
                require(now_ms - record['time_unix_ms'] <= 60_000, 'stale slot/clock observations')
            if name.startswith('smoke-'):
                node = name.removeprefix('smoke-')
                require(record.get('node') == node and record.get('class_id') == CLASSES[node] and
                        record.get('package_sha256') == document['nodes'][node]['package_sha256'] and
                        record.get('shape') == 'fine3_f7168_k10' and type(record.get('updates')) is int and
                        record['updates'] >= 3 and
                        record.get('full_restore_readback') is True, 'unqualified packaged full smoke: ' + node)
        if document.get('status') != 'READY' or type(document.get('open_items')) is not int or document['open_items'] != 0:
            problems.append('operator release is not READY with zero open items')
    except OSError:
        problems.append('prerequisite I/O unavailable')
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(str(exc))
    return problems


def _mixed_git(repo, *args):
    """Observational Git without inherited config or repository executables.

    These commands never invoke diff/textconv; external diff and fsmonitor
    configuration cannot turn a release path into operator code execution.
    """
    import subprocess
    env = dict(PATH='/usr/bin:/bin', GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_SYSTEM='/dev/null',
               GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0', GIT_OPTIONAL_LOCKS='0',
               GIT_NO_REPLACE_OBJECTS='1')
    return subprocess.run(['/usr/bin/git', '-c', 'core.fsmonitor=false', '-c', 'core.hooksPath=/dev/null',
        '-c', 'diff.external=', '-c', 'core.pager=cat', '-C', repo, *args],
        env=env, check=True, capture_output=True, text=True).stdout


def _mixed_run_body(raw, cert_raw, *, trusted_root, expected_sha256, report):
    """Bind the profile/pin to the SAME signed bytes and validated closure."""
    from mesh.wire import envelope, ids
    from .mixed_commands import hexpin
    cert = envelope.verify('control-service-cert', cert_raw, trusted_root)
    verified = envelope.verify('run-object', raw, cert.body['subject_pubkey'])
    require(ids.sha256(raw).hex() == hexpin(expected_sha256), 'original signed run pin differs')
    require(report.get('ok') is True and report.get('run_object_cid') == ids.cid(raw) and
            report.get('control_service_cert_cid') == ids.cid(cert_raw), 'validated artifact buffers differ')
    ro = verified.body
    require(ro.get('v') == 2 and ro.get('execution_profile') == 'production' and
            ro.get('rank_count') == 1 and ro.get('model', {}).get('sequence_length') == 4096 and
            ro['model'].get('shape_id') == 'fine3_f7168_k10', 'production signed shape/sequence/rank required')
    return ro


def validate_mixed_release(document, *, now_ms):
    """Validate reviewed operator checklist AND original production artifacts.

    Runtime authorizations stay in the existing artifact/participant validators.
    This routine cannot produce a release from a candidate with missing inputs.
    """
    from ops.fleet.artifacts import validate_run_dir
    from .mixed_commands import absolute, hexpin

    problems = mixed_release_problems(document, now_ms=now_ms)
    require(not problems, '; '.join(problems))
    repo = absolute(document['repo'])
    head = _mixed_git(repo, 'rev-parse', '--verify', 'HEAD^{commit}').strip()
    dirty = _mixed_git(repo, 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=all')
    require(head == document['source_commit'] and not dirty, 'release requires the clean integrated source cut')
    root = Path(absolute(document['run_dir']))
    # Independent public pin, never trust root.pub merely because it was found.
    trusted_root = _mixed_bytes(root / 'root.pub')
    require(trusted_root.hex() == hexpin(document['root_pubkey']), 'operator root pin differs')
    raw = _mixed_bytes(root / 'run-object.cbor')
    cert_raw = _mixed_bytes(root / 'control-service-cert.cbor')
    from .bounds import _txn_limit_snapshot, _txn_limit_restore
    previous = _txn_limit_snapshot()
    try:
        report = validate_run_dir(root, now_ms=now_ms, seq_len=None)
    finally:
        _txn_limit_restore(previous)
    _mixed_run_body(raw, cert_raw, trusted_root=trusted_root,
                    expected_sha256=document['run_object_sha256'], report=report)
    return report


@dataclass(frozen=True)
class PhaseCommand:
    class_id: str
    argv: tuple[str, ...]
    observation: Path


@dataclass(frozen=True)
class ReleasedExecution:
    released: bool
    verified: VerifiedInputs
    current: object
    clock: object
    packages: tuple[PackageInputs, ...]
    installed: tuple[InstalledState, ...]
    commands: tuple[tuple[str, PhaseCommand], ...]
    timeout_s: float


def execute(study, job, execution, *, cancel=None):
    require(type(execution) is ReleasedExecution, 'typed released execution required')
    result = dict(study=study.id, evidence_label=study.evidence_label, verdict='INCOMPLETE',
        hardware_pass=False, software_complete=False, spawned=False, phases={},
        stopping_cause='unreleased', cleanup_ok=True, released=execution.released is True)
    # No file reads, device imports, package staging, or mutation on refusal.
    if execution.released is not True:
        return result
    require(job.mode == 'execute', 'released command needs execute mode')
    require(study == get(study.id), 'released study differs from catalog')
    if study.requires_both_classes:
        require(set(job.classes) == {'spark-gb10-128', 'm5max-128'}, 'mixed study needs both classes')
    if study.trainer_policy == 'larger-than-smoke':
        require(type(job.nodes) is int and job.nodes > 3, 'smoke cannot execute the larger study')
    require(type(execution.verified) is VerifiedInputs and callable(execution.current) and
            callable(execution.clock), 'current verified execution inputs required')
    require(type(execution.timeout_s) in (float, int) and 0 < execution.timeout_s <= 30,
            'local execution timeout outside 30s software ceiling')
    verified = execution.verified
    require(job.shape == verified.pins.shape and set(job.classes) == set(verified.pins.classes),
            'job class/shape differs from current pins')
    require(job.expect_source == verified.pins.source_sha256.hex(), 'job source differs from current pins')
    commands = dict(execution.commands)
    require(len(commands) == len(execution.commands) and set(commands) == set(phase_ids(study.id)),
            'every released phase needs exactly one command')
    require(len(execution.packages) == len(job.classes) and
            {p.class_id for p in execution.packages} == set(job.classes), 'every class needs a package binding')
    require(len(execution.installed) == len(job.classes) and
            {r.class_id for r in execution.installed} == set(job.classes) and
            all(type(r) is InstalledState for r in execution.installed), 'every class needs installed warm state')

    def check():
        pins, source = execution.current()
        fresh = verified.recheck(current_pins=pins, source_sha256=source, now_ms=execution.clock())
        packages = {p.class_id: BoundPackage(p, verified=fresh, repo=job.repo) for p in execution.packages}
        for receipt in execution.installed:
            receipt.check(fresh, now_ms=execution.clock())
        return packages

    packages = check()
    paths = set()
    for phase in study.phases:
        command = commands[phase.id]
        require(type(command) is PhaseCommand and command.class_id in packages, 'phase package class differs')
        argv = command.argv
        prefix = packages[command.class_id].learner_argv
        require(type(argv) is tuple and argv[:len(prefix)] == prefix,
                'phase must consume packaged hardware_argv')
        refuse_argv(argv)
        path = Path(command.observation)
        require(path.is_absolute() and path not in paths and not path.exists() and not path.is_symlink(),
                'fresh distinct phase observation path required')
        paths.add(path)
    deadline = time.monotonic() + execution.timeout_s
    for phase in study.phases:
        if cancel is not None and cancel.is_set():
            result['stopping_cause'] = 'cancelled'
            return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result['stopping_cause'] = 'timeout'
            return result
        # Reauthenticate the current cut/package/receipt before every effect.
        check()
        command = commands[phase.id]
        spawned = spawn_if_released(command.argv, released=True, timeout_s=remaining, cancel=cancel)
        result['spawned'] |= spawned['spawned']
        result['cleanup_ok'] &= spawned['cleanup']['ok']
        result['phases'][phase.id] = dict(process=spawned, verdict='incomplete')
        if not result['cleanup_ok']:
            result.update(verdict='FAIL', stopping_cause='cleanup')
            return result
        if spawned['error'] is not None:
            result['stopping_cause'] = spawned['error']
            return result
        if spawned['returncode'] != 0:
            result.update(verdict='FAIL', stopping_cause='error')
            return result
        check()
        path = Path(command.observation)
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1 << 20,
                'fresh bounded phase observation missing')
        observation = json.loads(path.read_bytes())
        require(type(observation) is dict and observation.get('study') == study.id and
                observation.get('phase') == phase.id and observation.get('evidence_label') == study.evidence_label,
                'phase observation binding differs')
        require(observation.get('seal_sha256') == verified.pins.seal_sha256.hex() and
                observation.get('run_object_sha256') == verified.pins.run_object_sha256.hex() and
                observation.get('package_sha256') == packages[command.class_id].package_digest.hex() and
                observation.get('native_sha256') == packages[command.class_id].native_sha256.hex() and
                observation.get('class_id') == command.class_id and
                observation.get('source_sha256') == verified.pins.source_sha256.hex(),
                'phase observation current seal/run/package differs')
        verified.check_receipt(class_id=command.class_id,
            package_digest=packages[command.class_id].package_digest,
            seal_sha256=verified.pins.seal_sha256, run_object_sha256=verified.pins.run_object_sha256,
            time_unix_ms=observation.get('time_unix_ms'), now_ms=execution.clock())
        verdict = assess_phase(phase, observation)
        result['phases'][phase.id].update(verdict=verdict, observation=observation)
        if verdict != 'pass':
            result.update(verdict='FAIL' if verdict == 'fail' else 'INCOMPLETE', stopping_cause='phase-' + phase.id)
            return result
    result.update(software_complete=True, stopping_cause='hardware-assessment-required')
    return result
