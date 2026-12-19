"""Parameter-family predicates.

This module is the single source shared by the clip and sched streams.
"""
from __future__ import annotations

TINY_SUFFIX = (
    "A_log", "dt_bias", "conv1d.weight", "o_norm.weight", "g_proj.1.bias",
    "mixer.norm.weight",
)


def _layer_index(name: str) -> int | None:
    if not name.startswith("layers."):
        return None
    rest = name[7:]
    dot = rest.find(".")
    if dot <= 0:
        return None
    try:
        return int(rest[:dot])
    except ValueError:
        return None


def is_gdn2_name(name: str, gdn2_layers: set[int]) -> bool:
    index = _layer_index(name)
    if index is None or index not in gdn2_layers:
        return False
    return ".latent_shared_mixer." not in name


def is_gdn2_tiny(name: str, ndim: int, gdn2_layers: set[int]) -> bool:
    """Harness ``is_tiny``: a GDN2 parameter that is not a 2-D matrix, or a
    2-D name with a tiny suffix. ``layers.N.norm.weight`` is tiny because it
    is 1-D (the harness calls that tensor ``mixer.norm.weight``)."""
    if not is_gdn2_name(name, gdn2_layers):
        return False
    return int(ndim) != 2 or name.endswith(TINY_SUFFIX)
