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
}

_ACTIVE: dict = {}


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
        out[name] = list(value) if kind is list else value
    if out.get('blob_cache_write') and not out.get('blob_cache_dirs'):
        raise ValueError('blob_cache_write needs a blob cache directory')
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
    if options:
        print('LEARNER_LOCAL_OPTIONS ' + json.dumps(options, sort_keys=True), flush=True)
    return dict(options)


def get(name):
    """The installed value of one option, or its base-behaviour default."""
    kind, default = SCHEMA[name]
    value = _ACTIVE.get(name, default)
    return list(value) if kind is list else value


def reset() -> None:
    _ACTIVE.clear()


def apply_blob_sources(reads, volume) -> dict:
    """Supervisor side: install the volume's options and hand its blob sources to the reads object."""
    options = install(volume)
    cache_dirs = options.get('blob_cache_dirs') or []
    mirror_urls = options.get('blob_mirror_urls') or []
    if cache_dirs or mirror_urls:
        reads.use_local_sources(
            cache_dirs=tuple(cache_dirs),
            mirror_urls=tuple(mirror_urls),
            cache_write=bool(options.get('blob_cache_write', False)),
        )
    return options
