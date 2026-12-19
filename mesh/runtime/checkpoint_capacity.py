"""Checkpoint space planning and whole-cut retention; no CUDA or background deletion.

Mutation APIs require a stopped writer wave or independently validated complete
cut. Monitoring only uses capacity_plan(), which never hashes/loads model tensors.
"""
from __future__ import annotations
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

_PATTERN = re.compile(r'^stepckpt_r(\d+)_(\d+)\.(pt(?:\.fastblob|\.dependencies\.json)?(?:\.pending|\.tmp[a-zA-Z0-9_-]*)?|done(?:\.tmp)?)$')


def _atomic(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(value,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path);_fsync(path.parent)
    finally:tmp.unlink(missing_ok=True)


def _fsync(directory):
    fd=os.open(directory,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _regular(path):
    value=path.lstat()
    if not stat.S_ISREG(value.st_mode) or value.st_nlink!=1:
        raise ValueError('checkpoint artifact is not a private regular file: '+path.name)
    return value


def _hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()


def classify_storage_error(error):
    """Preserve uncertainty: generic Torch writer failure need not be ENOSPC."""
    seen=set(); current=error; writer=False
    while current is not None and id(current) not in seen:
        seen.add(id(current));message=str(current).lower()
        if getattr(current,'errno',None) in (errno.ENOSPC,errno.EDQUOT):return 'capacity'
        if getattr(current,'errno',None) in (errno.EIO,errno.EROFS):return 'write_failure'
        if 'no space left on device' in message or 'disk quota exceeded' in message:return 'capacity'
        writer |= any(x in message for x in ('pytorchstreamwriter failed writing','file write failed','unexpected pos'))
        current=current.__cause__ or current.__context__
    return 'write_failure' if writer else None


def safe_append_jsonl(path,row,on_error=None):
    """Telemetry failure never destroys training; unrelated programming errors do."""
    try:
        # Preserve the trainer's existing diagnostic NaN/Infinity semantics.
        # Optional telemetry must not introduce a new fatal serialization gate.
        data=json.dumps(row)+'\n'
        with Path(path).open('a') as f:f.write(data);f.flush()
        return True
    except OSError as error:
        if classify_storage_error(error) is None:raise
        if on_error:
            try:on_error(error)
            except OSError:pass
        return False


def _artifacts(directory,step):
    result=[]
    for path in Path(directory).iterdir():
        m=_PATTERN.fullmatch(path.name)
        if m and int(m[2])==int(step):result.append(path)
    marker=Path(directory)/f'.wave_attempt_{int(step):07d}'
    if marker.exists() or marker.is_symlink():result.append(marker)
    return sorted(result)


def assert_new_attempt(directory,step):
    existing=_artifacts(Path(directory),step)
    if existing:raise FileExistsError('checkpoint step already has artifacts: '+','.join(p.name for p in existing))
    return True


def structural_cut(directory,step,expected_ranks=8):
    """Cheap completeness estimate. This is not semantic restore validation."""
    directory=Path(directory);marker=directory/f'.wave_attempt_{int(step):07d}'
    if not marker.is_file() or marker.is_symlink():return None
    attempt=marker.read_text().strip()
    if not attempt:return None
    files=[marker];total=0
    dependency_paths=[directory/f'stepckpt_r{rank}_{int(step):07d}.pt.dependencies.json'
                      for rank in range(expected_ranks)]
    has_dependencies=any(path.exists() for path in dependency_paths)
    for rank in range(expected_ranks):
        side=directory/f'stepckpt_r{rank}_{int(step):07d}.pt'
        blob=Path(str(side)+'.fastblob');done=side.with_suffix('.done')
        try:
            if done.read_text().strip()!=attempt:return None
            for path in ((side,blob,done,dependency_paths[rank]) if has_dependencies else (side,blob,done)):
                metadata=_regular(path)
                if metadata.st_size==0:return None
                files.append(path);total+=metadata.st_size
        except (OSError,ValueError):return None
    return dict(step=int(step),attempt=attempt,bytes=total,files=[p.name for p in files])


def archived_wave_sizes(directory,expected_ranks):
    """Bounded metadata sizing; not a substitute for restore verification."""
    result=[];directory=Path(directory).resolve()
    for catalog in directory.glob('archive_*/catalog.json'):
        if catalog.is_symlink() or catalog.stat().st_size>1_000_000:continue
        try:
            state=json.loads(catalog.read_text())
            if (state.get('schema')!='mesh_exact_checkpoint_archive_v1' or not state.get('complete')
                or state.get('directory')!=str(directory) or state.get('expected_ranks')!=expected_ranks):continue
            result.append({'step':int(state['step']),'bytes':sum(int(e['bytes']) for e in state['files'].values()),'catalog':str(catalog)})
        except (ValueError,KeyError,TypeError,OSError):continue
    return result


def capacity_plan(directory,expected_ranks=8,reserve_bytes=8<<30,growth_factor=1.10,
                  initial_wave_bytes=None,quota_remaining_bytes=None):
    directory=Path(directory)
    if expected_ranks<1 or reserve_bytes<0 or not math.isfinite(growth_factor) or growth_factor<1:
        raise ValueError('invalid checkpoint capacity policy')
    probe=directory
    while not probe.exists() and probe!=probe.parent:probe=probe.parent
    fs=os.statvfs(probe)
    available=fs.f_bavail*fs.f_frsize
    if quota_remaining_bytes is not None:available=min(available,max(0,int(quota_remaining_bytes)))
    steps=set()
    if directory.exists():
        for path in directory.glob('.wave_attempt_*'):
            try:steps.add(int(path.name.rsplit('_',1)[1]))
            except ValueError:continue
    cuts=[cut for step in sorted(steps) if (cut:=structural_cut(directory,step,expected_ranks))]
    baseline=max((cut['bytes'] for cut in cuts),default=0)
    archives=archived_wave_sizes(directory,expected_ranks) if directory.exists() else []
    baseline=max(baseline,max((item['bytes'] for item in archives),default=0))
    # Initial provisioning is deliberately conservative. Once this run has
    # a measured complete cut (dense or exact archive), use its real byte size
    # plus growth reserve; retaining the genesis bound forever can deadlock
    # all later saves on otherwise adequately sized disks.
    if not baseline and initial_wave_bytes is not None:baseline=int(initial_wave_bytes)
    estimated=math.ceil(baseline*growth_factor) if baseline else None
    required=estimated+reserve_bytes if estimated is not None else None
    inode_required=expected_ranks*5+32
    inode_ok=fs.f_favail==0 and fs.f_files==0 or fs.f_favail>=inode_required
    can_save=required is not None and available>=required and inode_ok
    reason='ready' if can_save else ('wave_size_unknown' if required is None else 'insufficient_inodes' if not inode_ok else 'insufficient_checkpoint_capacity')
    return dict(can_save=can_save,reason=reason,available_bytes=available,required_bytes=required,
                estimated_wave_bytes=estimated,reserve_bytes=reserve_bytes,free_inodes=fs.f_favail,
                required_inodes=inode_required,complete_steps=[c['step'] for c in cuts],
                latest_complete_bytes=cuts[-1]['bytes'] if cuts else (max(archives,key=lambda x:x['step'])['bytes'] if archives else None),
                archived_complete_steps=sorted(item['step'] for item in archives),
                completeness='markers_only_not_restore_verified',needs_offload_or_expansion=not can_save)


def discard_aborted_attempt(directory,step,attempt,expected_ranks=8,writers_quiesced=False,protected_steps=()):
    directory=Path(directory)
    if not writers_quiesced:raise ValueError('all writers must have quiesced before cleanup')
    if int(step) in {int(s) for s in protected_steps}:raise ValueError('protected checkpoint cut')
    if structural_cut(directory,step,expected_ranks):raise ValueError('complete checkpoint cut cannot be aborted cleanup')
    marker=directory/f'.wave_attempt_{int(step):07d}'
    _regular(marker)
    if not attempt or marker.read_text().strip()!=str(attempt):raise ValueError('aborted attempt identity mismatch')
    paths=_artifacts(directory,step)
    # Validate every entry before removing any entry; symlinks never grant scope.
    sizes={p.name:_regular(p).st_size for p in paths}
    for path in paths:
        m=_PATTERN.fullmatch(path.name)
        if m and int(m[1])>=expected_ranks:raise ValueError('foreign rank artifact')
    removed=[]
    for path in paths:
        if path==marker:continue
        path.unlink();removed.append(path.name)
    marker.unlink();removed.append(marker.name);_fsync(directory)
    return dict(step=int(step),attempt=attempt,removed=removed,freed_bytes=sum(sizes.values()))


def record_verified_cut(directory,step,validate_rank,expected_ranks=8):
    """Bind caller's real semantic/restore validator to exact durable file bytes.

    validate_rank(sidecar_path, rank, step) must return True only after full validation, and raise or return False on any
    invalid model/optimizer/owner-master/pair identity. Filename checks alone are
    deliberately insufficient to issue a deletion-authorizing manifest.
    """
    directory=Path(directory);cut=structural_cut(directory,step,expected_ranks)
    if not cut:raise ValueError('incomplete checkpoint cut')
    metadata={name:_regular(directory/name) for name in cut['files']}
    for rank in range(expected_ranks):
        if validate_rank(directory/f'stepckpt_r{rank}_{int(step):07d}.pt',rank,int(step)) is not True:
            raise ValueError('checkpoint semantic validator refused')
    entries=[]
    for name in cut['files']:
        path=directory/name;before=metadata[name];sha=_hash(path);after=_regular(path)
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('checkpoint changed during validation')
        entries.append(dict(name=name,bytes=after.st_size,sha256=sha))
    result=dict(schema=1,step=int(step),attempt=cut['attempt'],expected_ranks=expected_ranks,
                semantic_verified=True,files=entries,verified_at=time.time())
    _atomic(directory/'.checkpoint_capacity'/f'cut_{int(step):07d}.json',result)
    return result


def verify_manifest(directory,manifest):
    directory=Path(directory)
    if manifest.get('schema')!=1 or manifest.get('semantic_verified') is not True:raise ValueError('unverified manifest')
    cut=structural_cut(directory,manifest['step'],manifest['expected_ranks'])
    if not cut or cut['attempt']!=manifest['attempt']:raise ValueError('cut identity changed')
    if set(cut['files'])!={e['name'] for e in manifest['files']}:raise ValueError('cut coverage changed')
    for entry in manifest['files']:
        path=directory/entry['name']
        if _regular(path).st_size!=entry['bytes'] or _hash(path)!=entry['sha256']:raise ValueError('cut bytes changed')
    return True


def prune_verified_older(directory,keep_step):
    """Prune only manifest-verified older COMPLETE sets; newest remains intact."""
    directory=Path(directory);manifests=directory/'.checkpoint_capacity'
    keep=json.loads((manifests/f'cut_{int(keep_step):07d}.json').read_text());verify_manifest(directory,keep)
    older=[]
    for path in manifests.glob('cut_*.json'):
        manifest=json.loads(path.read_text())
        if manifest['step']<int(keep_step):verify_manifest(directory,manifest);older.append((path,manifest))
    removed=[]
    for manifest_path,manifest in older:
        # All eight ranks are selected as one set. A crash partway leaves the
        # retained newer verified set whole; never removes its only good rank.
        for entry in manifest['files']:(directory/entry['name']).unlink();removed.append(entry['name'])
        manifest_path.unlink()
    _fsync(directory)
    return dict(kept_step=int(keep_step),removed=removed)


def offload_verified_cut(directory,destination,step):
    """Copy to a separately provisioned mounted store and verify before returning.

    This never deletes the source. A caller may only free it after validating the
    returned destination manifest and preserving access to that restore source.
    """
    directory=Path(directory);destination=Path(destination)
    if destination.resolve()==directory.resolve():raise ValueError('offload destination equals source')
    manifest=json.loads((directory/'.checkpoint_capacity'/f'cut_{int(step):07d}.json').read_text())
    verify_manifest(directory,manifest);destination.mkdir(parents=True,exist_ok=True)
    assert_new_attempt(destination,step)
    for entry in manifest['files']:
        target=destination/entry['name'];tmp=target.with_name(target.name+'.offload.tmp')
        with (directory/entry['name']).open('rb') as source,tmp.open('xb') as out:
            shutil.copyfileobj(source,out,8<<20);out.flush();os.fsync(out.fileno())
        os.replace(tmp,target)
    _fsync(destination);verify_manifest(destination,manifest)
    _atomic(destination/'.checkpoint_capacity'/f'cut_{int(step):07d}.json',manifest)
    return dict(verified=True,destination=str(destination.resolve()),manifest=manifest)


def evict_verified_offloaded_cut(directory,destination,step,writers_quiesced=False):
    """Free a last local cut only with an accessible verified independent-device copy.

    A receipt or remote pathname alone is insufficient: both complete copies are
    checked now. Same-filesystem copies cannot create checkpoint capacity and are
    refused. The caller must preserve the destination as a restore source.
    """
    directory=Path(directory);destination=Path(destination)
    if not writers_quiesced:raise ValueError('writers must be quiesced before local eviction')
    if directory.stat().st_dev==destination.stat().st_dev:
        raise ValueError('offloaded copy must be on independent storage')
    name=f'cut_{int(step):07d}.json'
    local=json.loads((directory/'.checkpoint_capacity'/name).read_text())
    remote=json.loads((destination/'.checkpoint_capacity'/name).read_text())
    if local!=remote:raise ValueError('offloaded manifest mismatch')
    verify_manifest(directory,local);verify_manifest(destination,remote)
    # Record the surviving restore location durably before touching the local cut.
    _atomic(directory/'.checkpoint_capacity'/f'offloaded_{int(step):07d}.json',
            dict(destination=str(destination.resolve()),manifest=remote,verified_at=time.time()))
    for entry in local['files']:(directory/entry['name']).unlink()
    (directory/'.checkpoint_capacity'/name).unlink();_fsync(directory)
    return dict(evicted_step=int(step),restore_directory=str(destination.resolve()),
                freed_bytes=sum(e['bytes'] for e in local['files']))
