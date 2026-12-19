"""Source-built original-axis specialization; the compact API stays separate.

The only exported operation consumes the existing canonical packed source.
It retains the same tensor-scale key, SR seed, MMA order and epilogue. The
build macro removes an unused integer decode branch, not a numerical step.
"""
import functools

from .consumer_backend import _build_source163


@functools.lru_cache(None)
def load_extension():
    return _build_source163(original_only=True)
