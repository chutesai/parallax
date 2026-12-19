"""Off-host copies of verified compact model artifacts (hourly and FINAL).

USER requirement (2026-09-12): a phase end must leave the model saved AND
backed up to the syncers, not only on the one relay that runs the model-save
service. The service calls ``run_backups`` after every verified hourly
COMPLETE row and after the FINAL export's positively verified ACK; each
configured target (``backup_targets`` in the sealed service config: the
partner archive relay over the private VPC) receives a byte-exact copy
that is verified REMOTELY with the artifact's own file digests before a
receipt is written on both sides. No receipt = not backed up; the service
retries on its next pass and reports ``backup`` in status.json.

Contract:
  * never mutates the verified artifact directory (the receipt lives next
    to it: ``<root>/.backup/<artifact>.<target>.json`` and
    ``<target root>/<artifact>.backup_receipt.json``);
  * copies over the VPC address the release sealed for the target, with
    rsync (partial transfers resume) and NO rate cap (bandwidth is a target,
    never a cap -- fix payloads instead);
  * verification = ``sha256sum -c`` on the remote against digests computed
    locally after the export was verified: a torn or wrong-byte copy never
    receives a receipt;
  * FINAL artifacts are never pruned remotely; hourly copies keep the newest
    ``backup_keep`` (default 24) per target;
  * a ``local_root`` target (tests, single-host drills) uses the same code
    path without ssh.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import time

from mesh.runtime.start_line import atomic_json

FINAL_PREFIX = 'final-model-'
HOURLY_PREFIX = 'model-'


class BackupError(RuntimeError):
    pass


def artifact_digests(artifact):
    """``sha256sum``-style lines for EVERY regular file under the artifact,
    paths relative to the artifact root (symlinks and stray entries refuse:
    a verified export contains only regular files)."""
    artifact = Path(artifact)
    if artifact.is_symlink() or not artifact.is_dir():
        raise BackupError('backup source must be a real artifact directory')
    lines = []
    for path in sorted(p for p in artifact.rglob('*')):
        if path.is_symlink():
            raise BackupError('backup source contains a symlink: ' + str(path))
        if path.is_dir():
            continue
        if not path.is_file():
            raise BackupError('backup source contains a non-regular file: ' + str(path))
        digest = hashlib.sha256()
        with path.open('rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                digest.update(chunk)
        lines.append(digest.hexdigest() + '  ' + path.relative_to(artifact).as_posix())
    if not lines:
        raise BackupError('backup source is empty')
    return lines


def artifact_kind(name):
    if name.startswith(FINAL_PREFIX):
        return 'final'
    if name.startswith(HOURLY_PREFIX):
        return 'hourly'
    raise BackupError('unknown artifact kind: ' + name)


def receipt_path(root, artifact_name, target):
    return Path(root) / '.backup' / (artifact_name + '.' + str(target['identity']) + '.json')


def artifact_manifest_sha256(artifact):
    manifest = Path(artifact) / 'manifest.json'
    if not manifest.is_file():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def receipt_valid(config, artifact, target, *, manifest_sha256=None):
    """THE predicate (reviewer 2026-09-12): a receipt counts only when it is
    parsable, names exactly this artifact and target, records verified files
    and matches the artifact's manifest digest. Completion, retry selection
    and retention all use it; an invalid receipt is treated as ABSENT (the
    next pass copies again and overwrites it)."""
    artifact = Path(artifact)
    if manifest_sha256 is None:
        manifest_sha256 = artifact_manifest_sha256(artifact)
        if manifest_sha256 is None:
            return False
    path = receipt_path(config['root'], artifact.name, target)
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(receipt, dict) and receipt.get('schema') == 'model_save_backup_receipt:1'
            and receipt.get('artifact') == artifact.name and receipt.get('target') == str(target['identity'])
            and receipt.get('manifest_sha256') == manifest_sha256 and int(receipt.get('files', 0) or 0) > 0)


def _ssh_base(target):
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30',
               '-p', str(int(target.get('ssh_port', 22)))]
    if target.get('ssh_identity_file'):
        command += ['-i', str(Path(target['ssh_identity_file']).expanduser())]
        if target.get('ssh_identities_only'):
            # A dedicated forced-command key must be the only key offered.
            command += ['-o', 'IdentitiesOnly=yes']
    return command


def _ssh_destination(target):
    return str(target.get('ssh_user', 'parallax')) + '@' + str(target['ssh_host'])


class _Remote:
    """One target's transport: ssh+rsync, or a local directory (tests)."""

    def __init__(self, target, runner=subprocess.run, timeout_s=3600.0):
        self.target = target
        self.runner = runner
        self.timeout_s = float(timeout_s)
        self.local_root = target.get('local_root')
        if not self.local_root and not target.get('ssh_host'):
            raise BackupError('backup target needs ssh_host or local_root')
        if self.local_root and not Path(self.local_root).is_dir():
            # An archive root that is not there is an unmounted or
            # misconfigured target, never something to create silently.
            raise BackupError('backup target root missing: ' + str(self.local_root))
        self.root = str(target['root'] if not self.local_root else self.local_root)

    def copy(self, artifact):
        artifact = Path(artifact)
        if self.local_root:
            destination = Path(self.local_root) / artifact.name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(artifact, destination, symlinks=False)
            return
        remote_dir = str(self.target.get('rsync_root', self.root)).rstrip('/') + '/' + artifact.name
        if not self.target.get('precreated_root'):
            self._ssh('mkdir -p ' + shlex.quote(remote_dir))
        ssh = ' '.join(shlex.quote(part) for part in _ssh_base(self.target))
        # --partial resumes an interrupted multi-GB copy; --delete makes the
        # copy exact (a stale partial file cannot survive next to the fresh
        # payload); NO --bwlimit by fleet rule.
        command = ['rsync', '-a', '--partial']
        if self.target.get('exact_copy', True):
            command += ['--delete']
        command += ['-e', ssh,
                   str(artifact) + '/', _ssh_destination(self.target) + ':' + remote_dir + '/']
        result = self.runner(command, capture_output=True, text=True, timeout=self.timeout_s)
        if result.returncode != 0:
            raise BackupError('rsync failed: ' + (result.stderr or result.stdout or '')[-400:])

    def verify(self, artifact_name, digest_lines):
        payload = ('\n'.join(digest_lines) + '\n')
        if self.local_root:
            base = Path(self.local_root) / artifact_name
            for line in digest_lines:
                digest, rel = line.split('  ', 1)
                path = base / rel
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise BackupError('backup verification failed: ' + rel)
            return len(digest_lines)
        remote_dir = self.root.rstrip('/') + '/' + artifact_name
        # --quiet prints only failures; the exit status carries the verdict.
        output = self._ssh('cd ' + shlex.quote(remote_dir) + ' && sha256sum -c --quiet --strict -', stdin=payload)
        if output.strip():
            raise BackupError('backup verification failed: ' + output.strip()[:400])
        return len(digest_lines)

    def fetch_files(self, relative_paths, destination):
        """Read-only rsync pull of an explicit immutable capture inventory.

        Used by the permanent archive collector on the archive host. The key
        can be forced to rrsync -ro for this target root. No shell on sources.
        """
        names = [str(p) for p in relative_paths]
        if not names or any(Path(p).is_absolute() or '..' in Path(p).parts or '\n' in p for p in names):
            raise BackupError('unsafe backup pull inventory')
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        if self.local_root:
            for name in names:
                source = Path(self.local_root) / name
                if source.is_symlink() or not source.is_file():
                    raise BackupError('pull source must be regular')
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            return
        ssh = ' '.join(shlex.quote(part) for part in _ssh_base(self.target))
        command = ['rsync', '-a', '--partial', '--files-from=-', '-e', ssh,
                   _ssh_destination(self.target) + ':' + self.root.rstrip('/') + '/', str(destination) + '/']
        result = self.runner(command, input='\n'.join(names) + '\n', capture_output=True, text=True, timeout=self.timeout_s)
        if result.returncode != 0:
            raise BackupError('rsync pull failed: ' + (result.stderr or result.stdout or '')[-400:])

    def write_receipt(self, artifact_name, receipt):
        text = json.dumps(receipt, sort_keys=True) + '\n'
        if self.local_root:
            atomic_json(Path(self.local_root) / (artifact_name + '.backup_receipt.json'), receipt)
            return
        path = self.root.rstrip('/') + '/' + artifact_name + '.backup_receipt.json'
        self._ssh('cat > ' + shlex.quote(path + '.tmp') + ' && mv -f ' + shlex.quote(path + '.tmp') + ' ' + shlex.quote(path),
                  stdin=text)

    def prune_hourly(self, keep):
        """Keep the newest ``keep`` hourly copies (by name order of the
        receipts' saved_at, newest first); FINAL copies are never touched."""
        keep = int(keep)
        if keep <= 0:
            return []
        if self.local_root:
            base = Path(self.local_root)
            entries = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(HOURLY_PREFIX)]
            entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            removed = []
            for path in entries[keep:]:
                shutil.rmtree(path)
                receipt = base / (path.name + '.backup_receipt.json')
                if receipt.exists():
                    receipt.unlink()
                removed.append(path.name)
            return removed
        script = (
            'cd ' + shlex.quote(self.root) + ' && ls -1dt ' + shlex.quote(HOURLY_PREFIX) + '*/ 2>/dev/null | '
            'sed "s#/\\$##" | tail -n +' + str(keep + 1) + ' | while read -r d; do '
            'case "$d" in ' + HOURLY_PREFIX + '*) rm -rf -- "$d" "$d.backup_receipt.json"; echo "$d";; esac; done')
        output = self._ssh(script)
        return [line.strip() for line in output.splitlines() if line.strip()]

    def _ssh(self, script, stdin=None):
        command = _ssh_base(self.target) + [_ssh_destination(self.target), script]
        result = self.runner(command, input=stdin, capture_output=True, text=True, timeout=self.timeout_s)
        if result.returncode != 0:
            raise BackupError('remote command failed: ' + (result.stderr or result.stdout or '')[-400:])
        return result.stdout or ''


def backup_artifact(config, artifact, *, runner=subprocess.run, clock=time.time):
    """Copy + verify one artifact to every configured target that lacks a
    receipt. Returns the list of receipts written this call; raises
    BackupError on the FIRST failing target (the caller records it and
    retries on its next pass; earlier targets keep their receipts)."""
    artifact = Path(artifact)
    kind = artifact_kind(artifact.name)
    root = Path(config['root'])
    targets = list(config.get('backup_targets') or [])
    written = []
    digests = None
    for target in targets:
        receipt_file = receipt_path(root, artifact.name, target)
        if receipt_valid(config, artifact, target):
            continue
        if digests is None:
            digests = artifact_digests(artifact)
        remote = _Remote(target, runner=runner, timeout_s=float(config.get('backup_timeout_s', 3600)))
        started = clock()
        remote.copy(artifact)
        files = remote.verify(artifact.name, digests)
        receipt = dict(schema='model_save_backup_receipt:1', run_id=config['run_id'], generation=config['generation'],
                       artifact=artifact.name, kind=kind, target=str(target['identity']), target_root=remote.root,
                       files=int(files), bytes=sum(p.stat().st_size for p in artifact.rglob('*') if p.is_file()),
                       manifest_sha256=hashlib.sha256((artifact / 'manifest.json').read_bytes()).hexdigest(),
                       digests_sha256=hashlib.sha256('\n'.join(digests).encode()).hexdigest(),
                       verified_at=clock(), seconds=round(clock() - started, 3))
        remote.write_receipt(artifact.name, receipt)
        receipt_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(receipt_file, receipt)
        if kind == 'hourly':
            receipt['pruned'] = remote.prune_hourly(int(config.get('backup_keep', 24)))
        written.append(receipt)
    return written


def pending_artifacts(config, saves, final_state):
    """Artifacts that still lack a VALID receipt for at least one target: the
    scheduler's committed hourly saves (ledger rows) and the FINAL artifact
    once the service holds its verified ACK (phase COMPLETE)."""
    root = Path(config['root'])
    targets = list(config.get('backup_targets') or [])
    if not targets:
        return []
    names = [row['path'] for row in (saves or []) if row.get('path')]
    if final_state and final_state.get('phase') == 'COMPLETE' and final_state.get('artifact'):
        final = Path(final_state['artifact'])
        if final.parent == root:
            names.append(final.name)
    pending = []
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_dir():
            continue
        if any(not receipt_valid(config, path, target) for target in targets):
            pending.append(path)
    return pending


def _ordered_pending(config, saves, final_state):
    pending = pending_artifacts(config, saves() if callable(saves) else saves,
                                final_state() if callable(final_state) else final_state)
    pending.sort(key=lambda p: (0 if p.name.startswith(FINAL_PREFIX) else 1, -p.stat().st_mtime))
    return pending


def backup_verified(config, artifact, *, manifest_sha256=None):
    """POSITIVE completion check (reviewer 2026-09-12): True only when EVERY
    configured target holds a VALID receipt (``receipt_valid``) for exactly
    this artifact. An empty pending list is a monitoring hint, never proof."""
    targets = list(config.get('backup_targets') or [])
    if not targets:
        return False
    return all(receipt_valid(config, artifact, target, manifest_sha256=manifest_sha256) for target in targets)


def run_backups(config, *, saves, final_state, status, runner=subprocess.run, clock=time.time):
    """One service pass: back up whatever lacks receipts, newest FINAL first.
    ``saves`` / ``final_state`` may be callables: the pending list is
    REFRESHED after every artifact, so a final that lands while an hourly
    backlog drains runs next (the current transfer is never interrupted).
    ``status`` (the service's mutable ``backup`` block) records receipts,
    failures, the last error and the POSITIVE ``final_backup_verified``
    verdict; every outcome is printed as a ``model_save=BACKUP_*`` line."""
    done = set()
    while True:
        pending = [p for p in _ordered_pending(config, saves, final_state) if p.name not in done]
        if not pending:
            break
        artifact = pending[0]
        done.add(artifact.name)
        try:
            receipts = backup_artifact(config, artifact, runner=runner, clock=clock)
        except (BackupError, OSError, subprocess.SubprocessError) as error:
            status['failures'] = int(status.get('failures', 0)) + 1
            status['last_error'] = type(error).__name__ + ': ' + str(error)[:240]
            status['last_failure_at'] = clock()
            print('model_save=BACKUP_FAILED ' + json.dumps(dict(artifact=artifact.name, error=status['last_error'])), flush=True)
            break
        for receipt in receipts:
            status['last_error'] = ''
            status['last_success'] = receipt['verified_at']
            status.setdefault('receipts', [])
            status['receipts'] = ([r for r in status['receipts'] if (r['artifact'], r['target']) != (receipt['artifact'], receipt['target'])]
                                  + [receipt])[-64:]
            print('model_save=BACKUP_OK ' + json.dumps(receipt, sort_keys=True), flush=True)
    status['pending'] = [p.name for p in _ordered_pending(config, saves, final_state)]
    current = final_state() if callable(final_state) else final_state
    final_artifact = (current or {}).get('artifact') if (current or {}).get('phase') == 'COMPLETE' else None
    status['final_artifact'] = Path(final_artifact).name if final_artifact else None
    status['final_backup_verified'] = bool(final_artifact) and backup_verified(config, Path(final_artifact))
    return status


def unbacked_hourly(config, saves):
    """Hourly ledger rows (oldest first) that still lack a receipt for at
    least one configured target."""
    root = Path(config['root'])
    targets = list(config.get('backup_targets') or [])
    if not targets:
        return []
    return [row['path'] for row in (saves or [])
            if row.get('path') and any(not receipt_valid(config, root / row['path'], t) for t in targets)]


def free_bytes(path, disk_usage=shutil.disk_usage):
    try:
        return int(disk_usage(str(path)).free)
    except OSError:
        return None


def retain_artifact(config, name, saves, *, disk_usage=shutil.disk_usage):
    """Retention guard for the hourly scheduler (reviewer 2026-09-12 #3/#4):
    a committed artifact whose backup has not been verified on every target
    is kept -- the local copy is the ONLY verified copy. Two bounds, disk
    first: (a) under DISK PRESSURE (free space below ``disk_reserve_bytes``,
    the reserve the FINAL export needs) only the NEWEST waiting artifact --
    the latest verified recovery asset -- is retained and older waiting
    copies may be pruned, logged as BACKUP_RETENTION_PRESSURE; (b) otherwise
    a secondary count cap ``backup_retain_max`` (48, ~2 days of hourly saves)
    prunes the oldest overflow, logged as BACKUP_RETENTION_OVERFLOW. FINAL
    artifacts are never pruned by the scheduler at all (they are not ledger
    rows), so the sole verified final copy survives an archive outage for as
    long as it takes."""
    waiting = unbacked_hourly(config, saves)
    if name not in waiting:
        return False
    newest = waiting[-1]
    free = free_bytes(config['root'], disk_usage)
    reserve = int(config.get('disk_reserve_bytes', 16 << 30))
    if free is not None and reserve > 0 and free < reserve and name != newest:
        print('model_save=BACKUP_RETENTION_PRESSURE ' + json.dumps(dict(artifact=name, free_bytes=free, reserve_bytes=reserve,
                                                                         kept=newest, waiting=len(waiting))), flush=True)
        return False
    cap = int(config.get('backup_retain_max', 48))
    if cap > 0 and len(waiting) > cap and name in waiting[:len(waiting) - cap]:
        print('model_save=BACKUP_RETENTION_OVERFLOW ' + json.dumps(dict(artifact=name, waiting=len(waiting), cap=cap)), flush=True)
        return False
    return True


class BackupWorker:
    """One bounded background thread that owns every off-host transfer.

    The service loop never blocks on a transfer (a 3,600 s rsync timeout
    could otherwise delay a subsequently requested FINISH): the loop only
    ``kick()``s the worker after a COMPLETE row or a verified FINAL ACK, and
    reads a snapshot of its status. Pending work is derived from durable
    receipts on every pass, so a service restart between ACK and backup
    resumes exactly where it stopped (FINAL first). One transfer at a time;
    a failure is recorded and retried on the next pass (``poll_s``).
    """

    def __init__(self, config, *, saves, final_state, runner=subprocess.run, clock=time.time, poll_s=60.0):
        self.config = config
        self._saves = saves              # callable -> list of ledger rows (snapshot)
        self._final_state = final_state  # callable -> final_state dict or None
        self.runner = runner
        self.clock = clock
        self.poll_s = float(poll_s)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        # pending=None until the first pass: an empty list must never be
        # read as "nothing to do" before the worker has looked (reviewer).
        self.status = {'targets': [str(t.get('identity')) for t in (config.get('backup_targets') or [])],
                       'failures': 0, 'last_error': '', 'receipts': [], 'pending': None, 'passes': 0,
                       'busy': False, 'last_pass_at': 0.0, 'final_artifact': None, 'final_backup_verified': False}
        self._thread = threading.Thread(target=self._run, name='model-save-backup', daemon=True)

    def start(self):
        if self.status['targets']:
            self._thread.start()
        return self

    def kick(self):
        self._wake.set()

    def stop(self, timeout=5.0):
        self._stop.set(); self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def snapshot(self):
        with self._lock:
            return json.loads(json.dumps(self.status))

    def run_pass(self):
        """One synchronous pass (also used by tests and the drill)."""
        with self._lock:
            self.status['busy'] = True
        work = dict(self.status)
        try:
            # Callables: the pending list is refreshed after every artifact so
            # a FINAL that lands mid-pass runs next.
            run_backups(self.config, saves=lambda: list(self._saves() or []), final_state=self._final_state,
                        status=work, runner=self.runner, clock=self.clock)
        except Exception as error:  # noqa: BLE001 - the worker must survive anything
            work['failures'] = int(work.get('failures', 0)) + 1
            work['last_error'] = type(error).__name__ + ': ' + str(error)[:240]
            print('model_save=BACKUP_WORKER_ERROR ' + work['last_error'], flush=True)
        work['passes'] = int(work.get('passes', 0)) + 1
        work['last_pass_at'] = self.clock()
        work['busy'] = False
        with self._lock:
            self.status = work
        return self.snapshot()

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(self.poll_s)
            self._wake.clear()
            if self._stop.is_set():
                return
            self.run_pass()
