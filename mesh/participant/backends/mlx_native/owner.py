"""Fixed frozen-model positions at the canonical 22-layer owner boundary.

MLX parameter names count every mixer and MoE module. E/I/FHE use the 22
routed-layer ordinals. This mapping changes identity coordinates only after
checking the ORIGINAL accepted model-coordinate identity and checksum. It
never converts a received state into an accepted state or qualifies an owner.
"""
from dataclasses import replace

from mesh.runtime.fleet_formats.tensors import require
from . import frozen


def positions(pattern=None):
    pat = frozen.PATTERN if pattern is None else pattern
    result = tuple(i for i, kind in enumerate(pat) if kind == 'E')
    require(bool(result), 'MLX routed-layer inventory is empty')
    if pattern is None:
        require(len(result) == 22, 'frozen MLX routed-layer inventory differs')
    return result


def model_layer(ordinal, *, pattern=None):
    pos = positions(pattern)
    require(type(ordinal) is int and 0 <= ordinal < len(pos),
            f'canonical owner layer must be in 0..{len(pos) - 1}')
    return pos[ordinal]


def owner_layer(position, *, pattern=None):
    pos = positions(pattern)
    require(type(position) is int and position in pos, 'model position is not a routed layer')
    return pos.index(position)


def canonical_expert(expert, *, expected_identity, expected_checksum, pattern=None):
    from .codec import CanonicalExpert
    require(type(expert) is CanonicalExpert and expert.identity == expected_identity and
            expert.checksum == expected_checksum, 'original MLX expert authority differs')
    ordinal = owner_layer(expected_identity.layer, pattern=pattern)
    return replace(expert, identity=replace(expected_identity, layer=ordinal))


def numerical_capture(expert, *, expected_identity, expected_checksum, metadata, codec_name,
                      rank, width, hidden, error_feedback=None, pattern=None):
    from mesh.participant.backends import mlx_state
    mapped = canonical_expert(expert, expected_identity=expected_identity,
                              expected_checksum=expected_checksum, pattern=pattern)
    return mlx_state.numerical_capture(mapped, expected_identity=mapped.identity,
        expected_checksum=expected_checksum, metadata=metadata, codec_name=codec_name,
        rank=rank, width=width, hidden=hidden, error_feedback=error_feedback)
