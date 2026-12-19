"""Offline common-initializer bridge with explicit independent receiver mapping.

No common aggregate hash replaces the production per-expert FRS checksum.
The common initializer contains no warm optimizer; the caller supplies all
twelve components under the authenticated main recipe, even at genesis.
"""
from dataclasses import dataclass

from mesh.runtime.fleet_formats.tensors import TensorBytes, require, pack
from mesh.wire import ids
from .state import LearnerState
from .research_loader import load_research


@dataclass(frozen=True)
class TensorMapping:
    source: str
    row: int | None = None


def from_common_checkpoint(directory, expected, *, schema, mapping, source_specs,
                           warm, extra_tensors=None):
    """Read verified source chunks once, without synthetic construction.

    mapping[backend_name]=TensorMapping(common_name, optional expert row).
    source_specs pins the complete source namespace independently of contents;
    schema pins every destination name/dtype/shape/orientation/FRS identity.
    The accepted authority in schema is separately supplied by the caller.
    expected is the trusted expectations dict, never an adjacent-file default.
    Full source config must equal schema.config['common_config']; tied-head /
    shared-expert extensions therefore require an explicit authoritative export.
    """
    import numpy as np
    require(type(expected) is dict and type(mapping) is dict and type(source_specs) is dict,
            'trusted expectations and explicit namespace maps required')
    reader = load_research('common_checkpoint').CommonCheckpoint(directory, expected)
    require(reader.manifest['config'] == schema.config.get('common_config'), 'common initializer config differs')
    authority = reader.manifest['authority']
    require(authority == schema.config.get('common_authority'), 'common authority differs from receiver')
    for expert in schema.experts:
        identity = expert.identity
        require((identity.run_id, identity.base_version, identity.scale_version, identity.head_epoch, identity.anchor_sequence) ==
                tuple(authority[name] for name in ('run_id', 'base_version', 'scale_version', 'head_epoch', 'anchor_sequence')),
                'common initializer expert identity/versions differ')
    require(set(reader.records) == set(source_specs), 'common source inventory differs')
    extras = dict(extra_tensors or {})
    pins = schema.config.get('initialization_extra_digests', {})
    require(type(pins) is dict and set(pins) == set(extras), 'initializer extra tensors need independent content pins')
    require(all(type(value) is TensorBytes and pins[name] == ids.sha256(pack(value))
                for name, value in extras.items()), 'initializer extra tensor content differs')
    require(not set(mapping).intersection(extras) and set(mapping) | set(extras) == set(schema.specs),
            'initializer must supply every destination tensor exactly once')
    destinations = {}
    for name, item in mapping.items():
        require(type(item) is TensorMapping and item.source in source_specs and
                (item.row is None or type(item.row) is int and item.row >= 0), 'invalid source tensor mapping')
        source, target = source_specs[item.source], schema.specs[name]
        shape = source.shape if item.row is None else source.shape[1:]
        axes = source.axes if item.row is None else source.axes[1:]
        require(item.row is None or source.shape and item.row < source.shape[0], 'source row outside tensor')
        require((target.dtype, target.shape, target.axes) == (source.dtype, shape, axes),
                'initializer mapping dtype/shape/orientation differs')
        destinations.setdefault(item.source, []).append((name, item.row))
    require(set(destinations) == set(source_specs), 'unused initializer source tensor')
    buffers = {name: bytearray() for name in mapping}
    for source, spec in source_specs.items():
        record = reader.records[source]
        require(spec.name == source and (record['dtype'], tuple(record['shape'])) == (spec.dtype, spec.shape),
                'initializer source dtype/shape differs')
        position = 0
        for chunk in reader.chunks(source):
            for target, row in destinations[source]:
                selected = chunk if row is None else chunk[row - position:row - position + 1] if position <= row < position + len(chunk) else None
                if selected is not None:
                    # Only the original logical dtype is copied. No FP32
                    # conversion for BF16, bases, or other storage kinds.
                    wanted = {'float32': np.dtype('<f4'), 'int8': np.dtype('i1')}.get(spec.dtype)
                    require(wanted is not None and selected.dtype == wanted, 'common logical dtype differs')
                    buffers[target].extend(selected.tobytes(order='C'))
            position += len(chunk)
    tensors = dict(extras)
    for name, data in buffers.items():
        spec = schema.specs[name]
        tensors[name] = TensorBytes(spec.dtype, spec.shape, bytes(data))
    state = LearnerState(tensors, warm)
    state.validate(schema)
    return state
