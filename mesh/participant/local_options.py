"""Learner-local options.

A learner may choose, for itself, HOW it fetches, caches, restores and writes its own
copy of the model.  None of these choices can change what a trusted host commits: every
byte a learner uses is still checked against a digest bound to the signed run, and the
local checkpoint is read only by the learner that wrote it.

The options live in one JSON file in the learner's volume, written by the join command
from explicit command-line flags.  They are not sealed run parameters and they are not
environment variables.  An absent file, or an absent key, means the behaviour of the
base commit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

FILE_NAME = 'learner_local_options.json'

# name -> (type, default).  The default is the base behaviour.
SCHEMA = {
    # Build the model from empty placeholders and let the verified checkpoint restore
    # fill every tensor, instead of first fetching the genesis initializer tensors.
    'construct_from_checkpoint': (bool, False),
    # Untrusted static HTTP servers that hold content-addressed blobs under <url>/<cid hex>.
    'blob_mirror_urls': (list, []),
    # Directory of content-addressed blobs (<cid hex> files) read before the network.
    'blob_cache_dirs': (list, []),
    # Store every verified blob fetched from a mirror or a relay in blob_cache_dirs[0].
    'blob_cache_write': (bool, False),
    # Concurrent export reads between the training process and its supervisor.
    'source_read_parallelism': (int, 0),
    # At restore, do not re-derive an expert bank's second encoding for the final comparison when
    # the load already proved it: every row's binding checked, and the bank object loaded from the
    # same checkpoint found exactly those bytes resident.  The resident bank is still hashed.
    'reuse_verified_expert_banks': (bool, False),
    # Directory for compiled device kernels that is kept across restarts ('' = discard at exit).
    'jit_cache_dir': (str, ''),
    # When restoring a checkpoint that has to be fetched: do not fetch the coordinator's copy of an
    # expert bank; re-code it from the bank object's chunks and use it only if every derived chunk
    # has the digest the manifest lists (mesh/backends/spark_gb10/join_diet.py).
    'join_derive_coordinator_banks': (bool, False),
    # When restoring a checkpoint that has to be fetched: keep chunks the manifest references more
    # than once in this directory instead of fetching them again ('' = base behaviour).
    'join_spill_dir': (str, ''),
    # Reading the native export: a thread that misses a blob another thread is already fetching
    # waits for that fetch instead of fetching the blob a second time.
    'export_read_single_flight': (bool, False),
    # Reading the native export of an MLX learner: do not fetch an expert's int8 code tensors.
    # The row that names them also carries the same codes in pair form; unpack that and use a
    # derived chunk only if it has exactly the CID the row lists (otherwise the chunk is fetched).
    'export_derive_expert_codes': (bool, False),
    # With blob_cache_write: the most the cache directory may hold, in GiB (0 = no bound).  Blobs
    # the current export did not use go first; when nothing can go, the blob is not kept.
    'blob_cache_max_gib': (int, 0),
    # With blob_cache_write: keep nothing more while the cache's disk has less free space than
    # this many GiB (0 = no floor).
    'blob_cache_min_free_gib': (int, 0),
    # MLX learner: how many GiB of freed buffers the device allocator may keep for reuse (-1 = the
    # base behaviour, 8).  It is speed bought with memory: the kept buffers stand on top of the
    # step's own peak.
    'mlx_allocator_cache_gib': (int, -1),
    # Print one line a minute, while the export is read, of how many blobs and bytes came from the
    # cache, the mirrors and the relays (EXPORT_READ_SOURCES).
    'export_read_report': (bool, False),
    # Checkpoint capture: an expert bank that is provably the one of this process's last capture
    # (its resident bytes hash to the same chunks, and its row identities, versions, scale layout
    # and carry rows are the same) is not derived again, and its chunks are not read back either:
    # the writer places the files of the earlier local checkpoint (existence and exact size checked
    # first; a missing file means the bank is derived as usual).
    'ckpt_link_unchanged_banks': (bool, False),
    # With ckpt_link_unchanged_banks: every N-th capture derives every bank in full and compares it
    # with what would have been reused (0 = every 8th capture; 1 = every capture, so nothing is reused).
    'ckpt_reuse_audit_every': (int, 0),
    # Bytes of packed checkpoint chunks that may wait in memory for the disk before the capturing
    # thread has to wait (MiB; 0 = the base 256 MiB and 64 items).  Extra memory while a checkpoint
    # is written is at most this budget plus one chunk.
    'ckpt_write_queue_mib': (int, 0),
    # Checkpoint capture: the training thread copies the changed state out and goes on; packing and
    # hashing the copies, the manifest and latest.json follow on other threads.  The value is the MiB
    # of copies that may wait in memory (0 = off: the thread is held for the hashing, as before); with
    # less than the changed bytes the thread waits for the difference.
    'ckpt_deferred_hash_mib': (int, 0),
    # A newest local checkpoint that this learner cannot load is set aside (kept, renamed) and the start
    # goes on from the checkpoint before it; every checkpoint directory then carries its own description
    # (mesh/runtime/local_checkpoint_fallback.py).  Off: such a start ends, as before.
    'ckpt_fallback_previous': (bool, False),
    # Native Mac learner: write the local checkpoint as content-addressed chunks of whole records
    # through the writer's queue instead of one file built in memory.  Both layouts are restored.
    'ckpt_mlx_chunked': (bool, False),
}

_ACTIVE: dict = {}
_VOLUME: list = []      # the learner volume the options were installed from, when one was


def validate(options) -> dict:
    if type(options) is not dict:
        raise ValueError('learner-local options must be a JSON object')
    out = {}
    for name, value in options.items():
        if name not in SCHEMA:
            raise ValueError(f'unknown learner-local option: {name}')
        kind, _default = SCHEMA[name]
        if type(value) is not kind:
            raise ValueError(f'learner-local option {name} must be {kind.__name__}')
        if kind is list:
            if not all(type(item) is str and item for item in value):
                raise ValueError(f'learner-local option {name} must list non-empty strings')
            if name == 'blob_mirror_urls' and not all(
                    item.startswith(('http://', 'https://')) for item in value):
                raise ValueError('blob mirror URLs must be http or https')
        if name == 'jit_cache_dir' and not os.path.isabs(value):
            raise ValueError('jit_cache_dir must be an absolute path')
        if name == 'join_spill_dir' and value and not os.path.isabs(value):
            raise ValueError('join_spill_dir must be an absolute path')
        if name == 'source_read_parallelism' and not 0 <= value <= 64:
            raise ValueError('source_read_parallelism must be between 0 and 64')
        if name in ('blob_cache_max_gib', 'blob_cache_min_free_gib') and not 0 <= value <= 4096:
            raise ValueError(f'{name} must be between 0 and 4096')
        if name == 'mlx_allocator_cache_gib' and not -1 <= value <= 64:
            raise ValueError('mlx_allocator_cache_gib must be between -1 and 64')
        if name == 'ckpt_reuse_audit_every' and not 0 <= value <= 1000:
            raise ValueError('ckpt_reuse_audit_every must be between 0 and 1000')
        if name == 'ckpt_deferred_hash_mib' and not (value == 0 or 16 <= value <= 262144):
            raise ValueError('ckpt_deferred_hash_mib must be 0 or between 16 and 262144')
        if name == 'ckpt_write_queue_mib' and not (value == 0 or 16 <= value <= 65536):
            raise ValueError('ckpt_write_queue_mib must be 0 or between 16 and 65536')
        out[name] = list(value) if kind is list else value
    if out.get('blob_cache_write') and not out.get('blob_cache_dirs'):
        raise ValueError('blob_cache_write needs a blob cache directory')
    if (out.get('blob_cache_max_gib') or out.get('blob_cache_min_free_gib')) and not out.get('blob_cache_write'):
        raise ValueError('a blob cache bound needs blob_cache_write')
    if out.get('ckpt_reuse_audit_every') and not out.get('ckpt_link_unchanged_banks'):
        raise ValueError('ckpt_reuse_audit_every needs ckpt_link_unchanged_banks')
    return out


def write(volume, options) -> Path:
    """Write the options file for one learner volume (atomic). Empty options remove nothing."""
    options = validate(options)
    path = Path(volume) / FILE_NAME
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(options, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, path)
    return path


def load(volume) -> dict:
    """Read and validate the options of one learner volume; {} when there is no file."""
    path = Path(volume) / FILE_NAME
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    return validate(json.loads(raw))


def install(volume) -> dict:
    """Load the volume's options into this process. Called once by each learner process."""
    options = load(volume)
    _ACTIVE.clear()
    _ACTIVE.update(options)
    _VOLUME[:] = [str(volume)]
    if options:
        print('LEARNER_LOCAL_OPTIONS ' + json.dumps(options, sort_keys=True), flush=True)
    return dict(options)


def get(name):
    """The installed value of one option, or its base-behaviour default."""
    kind, default = SCHEMA[name]
    value = _ACTIVE.get(name, default)
    return list(value) if kind is list else value


def volume() -> str:
    """The learner volume of this process ('' when no options were installed from one)."""
    return _VOLUME[0] if _VOLUME else ''


def reset() -> None:
    _ACTIVE.clear()
    _VOLUME.clear()


def apply_blob_sources(reads, volume, *, default_cache_dir=None) -> dict:
    """Supervisor side: install the volume's options and hand its blob sources to the reads object.

    When ``default_cache_dir`` is provided (checkpoint-free runs) and the learner did not explicitly
    configure ``blob_cache_dirs``, enables a write-through digest-verified published blob cache at
    ``default_cache_dir`` and turns on ``export_read_report`` so cache hit vs network bytes are logged.
    """
    options = install(volume)
    cache_dirs = list(options.get('blob_cache_dirs') or [])
    mirror_urls = list(options.get('blob_mirror_urls') or [])
    cache_write = bool(options.get('blob_cache_write', False))
    auto_cache = False
    if not cache_dirs and default_cache_dir is not None:
        cache_dirs = [str(Path(default_cache_dir).resolve())]
        cache_write = True
        auto_cache = True
    if cache_dirs or mirror_urls:
        bounds = {}
        if options.get('blob_cache_max_gib') or options.get('blob_cache_min_free_gib'):
            bounds = dict(cache_max_bytes=int(options.get('blob_cache_max_gib', 0)) << 30,
                          cache_min_free_bytes=int(options.get('blob_cache_min_free_gib', 0)) << 30)
        reads.use_local_sources(
            cache_dirs=tuple(cache_dirs),
            mirror_urls=tuple(mirror_urls),
            cache_write=cache_write,
            **bounds,
        )
    if options.get('export_read_single_flight'):
        reads.cache.single_flight = True
    if options.get('export_read_report') or auto_cache:
        reads.export_read_report = True
    return options
