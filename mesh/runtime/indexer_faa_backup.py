"""Offline-safe FAA database backup/restore; never constructs a live FAAStore.

SQLite's online backup API includes a consistent canonical state and its matching
optimizer/cohort transaction even while WAL writes continue. A restore creates a
new destination only. Normal authority startup then revokes the copied lease.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace

from mesh.runtime.indexer_faa_store import authority_connect


def _regular(path):
    path=Path(path)
    s=path.lstat()
    if not stat.S_ISREG(s.st_mode):raise ValueError('FAA database must be a regular non-symlink file')
    return path


def _validate(db,run_id,generation):
    if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('FAA SQLite integrity failure')
    config=json.loads(db.execute('SELECT value FROM config WHERE id=1').fetchone()[0])
    if (config.get('run_id'),config.get('generation'))!=(run_id,generation):raise ValueError('FAA backup lineage mismatch')
    row=db.execute('SELECT version,sha,state,bundle FROM canonical WHERE id=1').fetchone()
    if row is None:raise ValueError('FAA initial canonical state missing')
    from mesh.runtime.indexer_faa_store import wire_header,FAAStore
    if hashlib.sha256(row[2]).hexdigest()!=row[1]:raise ValueError('FAA canonical state checksum mismatch')
    # Invoke the pure validator without constructing a store/claiming a lease.
    h=FAAStore._validate_state_bundle(SimpleNamespace(run_id=run_id,generation=generation),bytes(row[2]),bytes(row[3]),row[0])
    if (h['run_id'],h['generation'],h['version'])!=(run_id,generation,row[0]):raise ValueError('FAA canonical state lineage mismatch')
    return {'run_id':run_id,'generation':generation,'version':row[0],'optimizer_step':h['optimizer_step'],'state_sha256':row[1],
            'bundle_sha256':hashlib.sha256(row[3]).hexdigest()}


def backup_database(source,destination,*,run_id,generation):
    source=_regular(source);destination=Path(destination)
    if destination.exists() or destination.is_symlink():raise FileExistsError('FAA backup destination already exists')
    destination.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd,name=tempfile.mkstemp(prefix='.faa-backup-',dir=destination.parent);os.close(fd)
    src=dst=None
    try:
        src=authority_connect(source.resolve().as_uri()+'?mode=ro',uri=True)
        dst=authority_connect(name)
        src.backup(dst,pages=1024,sleep=.01)
        receipt=_validate(dst,run_id,generation)
        dst.close();dst=None;src.close();src=None
        with open(name,'rb') as f:
            os.fsync(f.fileno());sha=hashlib.file_digest(f,'sha256').hexdigest()
        # link is atomic and refuses an existing destination; no overwrite race.
        os.link(name,destination);os.unlink(name)
        directory=os.open(destination.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
        receipt.update(path=str(destination),bytes=destination.stat().st_size,database_sha256=sha)
        return receipt
    finally:
        if src is not None:src.close()
        if dst is not None:dst.close()
        if os.path.exists(name):os.unlink(name)


def restore_database(backup,destination,*,run_id,generation):
    """Restore only to a new database path, preserving the original backup."""
    destination=Path(destination)
    for suffix in ('','-wal','-shm'):
        p=Path(str(destination)+suffix)
        if p.exists() or p.is_symlink():raise FileExistsError('FAA restore destination or WAL already exists')
    receipt=backup_database(backup,destination,run_id=run_id,generation=generation)
    receipt['restored']=True
    return receipt
