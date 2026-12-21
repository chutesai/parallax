"""A learner whose newest local checkpoint cannot be loaded starts from the one before it.

Learner-local option ``ckpt_fallback_previous`` (absent: the base behaviour, nothing here runs and
nothing extra is written). With it:

- the checkpoint writer keeps, in every step directory, a copy of what it writes to ``latest.json``
  (``checkpoint_meta.json``), so that an older directory can be selected by itself;
- before a start selects ``latest.json``, the trunk state of the directory it names is read and held
  to the rules of the restore that need no model (``preflight``). A directory that fails is SET ASIDE
  (renamed ``refused_<name>`` with the reason in ``refused.json``; only the newest refused directory
  is kept) and ``latest.json`` is pointed at the newest older directory that passes, with one line
  ``LEGACY_TRUNK_LOCAL_CHECKPOINT_REFUSED``; the start goes on from that directory;
- a refusal that only the full restore can find (it needs the model: digests, layout) sets the
  directory aside in the same way and ends the process as retryable: the next start selects the
  older directory and is not refused again.

A learner loses at most the steps between two checkpoints, which is what it loses when it is killed
just before a checkpoint is promoted. Nothing here is read by a trusted host.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

META_NAME = 'checkpoint_meta.json'
REFUSED_NAME = 'refused.json'
REFUSED_PREFIX = 'refused_'
TRUNK_STATE_NAME = 'trunk_learner_state.pt'
LINE = 'LEGACY_TRUNK_LOCAL_CHECKPOINT_REFUSED'


def enabled() -> bool:
    try:
        from mesh.participant import local_options
        return bool(local_options.get('ckpt_fallback_previous'))
    except Exception:  # noqa: BLE001 - an options module that cannot answer means the base behaviour
        return False


def write_dir_meta(step_dir: Path, meta: dict, write) -> None:
    """Writer thread, before ``latest.json`` is promoted: the directory's own copy of its description."""
    write(Path(step_dir) / META_NAME, json.dumps(meta, sort_keys=True).encode('utf-8'))


def _step_key(path: Path) -> tuple[int, str]:
    parts = path.name.split('_')
    try:
        return int(parts[1]), path.name
    except (IndexError, ValueError):
        return -1, path.name


def preflight_payload(payload) -> None:
    """The restore's rules for a pending offer and its queued job, on a trunk state as it was read,
    without a learner. Raises ValueError with the restore's message. Whether a fragment is the router
    family is not written in the file: a fragment that ever captured a router snapshot says so by its
    fields, and a fragment without them is held to the stricter rules of the other fragments."""
    from mesh.runtime.trunk_syncer import checkpoint as C
    import torch
    if not isinstance(payload, dict) or payload.get('schema') != C.SCHEMA:
        raise ValueError('trunk checkpoint schema mismatch')
    slots = payload.get('slots')
    if not isinstance(slots, list) or not slots:
        raise ValueError('trunk checkpoint fragment coverage mismatch')
    if type(payload.get('step')) is not int or payload['step'] < 0:
        raise ValueError('invalid trunk checkpoint step')
    for saved in slots:
        if not isinstance(saved, dict):
            raise ValueError('trunk checkpoint slot field mismatch')
        fields = {k: C._unpack(saved.get(k), 'cpu', 0.0, clone_tensors=False)
                  for k in ('pending', 'job', 'window_base', 'pub', 'version', 'fragment_id', 'router_captures',
                            'router_installed', 'router_last_capture_step')}
        if type(fields['version']) is not int or fields['version'] < 0:
            raise ValueError('invalid trunk checkpoint version')
        anchor = fields['window_base'] or (fields['pending'].snapshot if fields['pending'] is not None else None) or {}
        router = bool(fields['router_captures'] or fields['router_installed'] is not None
                      or fields['router_last_capture_step'])
        slot = SimpleNamespace(pending=fields['pending'], job=fields['job'], window_base=fields['window_base'],
                               pub=fields['pub'], version=fields['version'], fragment_id=fields['fragment_id'],
                               layout=SimpleNamespace(router=router, key_order=list(anchor)))
        if slot.job is not None and slot.pending is not None:
            slot.job.pending = slot.pending
        C._pending_rules(slot, torch.equal, relink=False)


def preflight_file(path: Path) -> None:
    """Read one ``trunk_learner_state.pt`` (mapped, not copied: the tensors of the publication and the
    residual are never touched) and hold it to ``preflight_payload``. A file that cannot be read at
    all is refused with the reader's error."""
    import torch
    try:
        try:
            payload = torch.load(str(path), map_location='cpu', weights_only=False, mmap=True)
        except (RuntimeError, ValueError, TypeError) as first:
            if 'mmap' not in str(first):
                raise
            with open(path, 'rb') as fh:
                payload = torch.load(fh, map_location='cpu', weights_only=False)
    except Exception as exc:  # noqa: BLE001 - truncated, not an archive, an object of another build
        raise ValueError(f'trunk checkpoint unreadable: {type(exc).__name__}: {exc}'[:300]) from exc
    preflight_payload(payload)


def _older_candidates(root: Path, than: Path | None) -> list[Path]:
    """Step directories that can be selected by themselves, newest first."""
    out = []
    for cand in root.iterdir():
        if not cand.is_dir() or not cand.name.startswith('step_') or (than is not None and cand.resolve() == than.resolve()):
            continue
        if (cand / META_NAME).is_file() and ((cand / 'manifest.cbor').is_file() or (cand / 'mlx_checkpoint.bin').is_file()):
            out.append(cand)
    return sorted(out, key=_step_key, reverse=True)


def _replace_latest(root: Path, meta_bytes: bytes | None) -> None:
    latest = root / 'latest.json'
    if meta_bytes is None:
        if latest.is_file():
            os.replace(latest, root / 'latest.refused.json')
        return
    tmp = root / f'.latest.{os.getpid()}.{threading.get_ident()}.fallback.tmp'
    with open(tmp, 'wb') as fh:
        fh.write(meta_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, latest)


def set_aside(root: Path, ckpt_dir: Path, reason: str, *, stage: str) -> dict:
    """Rename the refused directory out of the selection (its files are kept for the diagnosis; an
    earlier refused directory is removed), point ``latest.json`` at the newest older directory that
    passes the preflight (or put it aside when there is none), and print the named line."""
    root, ckpt_dir = Path(root), Path(ckpt_dir)
    for old in root.iterdir():
        if old.is_dir() and old.name.startswith(REFUSED_PREFIX):
            shutil.rmtree(old, ignore_errors=True)
    kept_as = root / (REFUSED_PREFIX + ckpt_dir.name)
    if ckpt_dir.is_dir():
        os.replace(ckpt_dir, kept_as)
        (kept_as / REFUSED_NAME).write_text(json.dumps(
            {'reason': str(reason), 'stage': stage, 'unix_s': round(time.time(), 3)}, sort_keys=True), encoding='utf-8')
    fallback = None
    passed_over = []
    for cand in _older_candidates(root, None):
        trunk = cand / TRUNK_STATE_NAME
        try:
            if trunk.is_file():
                preflight_file(trunk)
            meta_bytes = (cand / META_NAME).read_bytes()
            meta = json.loads(meta_bytes)
            if Path(str(meta.get('dir'))).resolve() != cand.resolve():
                raise ValueError('checkpoint_meta.json names another directory')
        except (ValueError, OSError) as exc:
            passed_over.append({'dir': str(cand), 'reason': str(exc)[:200]})
            continue
        _replace_latest(root, meta_bytes)
        fallback = cand
        break
    if fallback is None:
        _replace_latest(root, None)
    line = {'dir': str(ckpt_dir), 'kept_as': str(kept_as), 'reason': str(reason)[:300], 'stage': stage,
            'fallback_dir': str(fallback) if fallback is not None else None,
            'fallback_steps': _step_key(fallback)[0] if fallback is not None else None,
            'refused_steps': _step_key(ckpt_dir)[0], 'passed_over': passed_over}
    print(f'\n{LINE} {json.dumps(line, sort_keys=True)}', flush=True)
    return line


def preflight_latest(root: Path) -> list[dict]:
    """Before a start reads ``latest.json``: while the directory it names fails the preflight, set it
    aside and let ``latest.json`` name the one before. Returns the lines printed (empty: nothing refused)."""
    if not enabled():
        return []
    root = Path(root)
    lines = []
    for _ in range(8):
        latest = root / 'latest.json'
        if not latest.is_file():
            break
        try:
            ckpt_dir = Path(str(json.loads(latest.read_text(encoding='utf-8')).get('dir')))
        except (ValueError, OSError):
            break
        trunk = ckpt_dir / TRUNK_STATE_NAME
        if not trunk.is_file():
            break
        try:
            preflight_file(trunk)
            break
        except ValueError as exc:
            lines.append(set_aside(root, ckpt_dir, str(exc), stage='before_the_model_is_read'))
    return lines


def refused_by_restore(trunk_state_path, error: Exception) -> dict | None:
    """The full restore refused the trunk state of the selected directory (the model is already read
    from it): set the directory aside for the next start. Returns the line, or None when the option is
    off or the file is not inside a local checkpoint directory."""
    if not enabled() or trunk_state_path is None:
        return None
    path = Path(trunk_state_path)
    ckpt_dir = path.parent
    if path.name != TRUNK_STATE_NAME or not ckpt_dir.name.startswith('step_'):
        return None
    return set_aside(ckpt_dir.parent, ckpt_dir, f'{type(error).__name__}: {error}', stage='restore')
