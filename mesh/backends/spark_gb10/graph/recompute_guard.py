"""Signals whether the current forward is an activation-checkpoint replay.

`torch.utils.checkpoint(..., use_reentrant=False)` runs the wrapped function
twice: once during the forward pass, and again during backward to rebuild the
activations it discarded.  The replay re-enables grad
(`torch/utils/checkpoint.py`, `torch.autograd.enable_grad()` around the
recompute), so `torch.is_grad_enabled()` and `module.training` are both True in
*both* passes and neither can distinguish them.

Any forward-path statement that accumulates into persistent state must
therefore be skipped explicitly on the replay, or it is applied twice.  The
checkpoint wrapper marks the replay with `recomputing()`; call sites consult
`is_recompute()`.

Thread-local: the replay executes on the autograd backward thread while the
forward pass ran on the main thread, so a plain module global would leak the
flag across threads.
"""

from __future__ import annotations

import contextlib
import os
import threading

_state = threading.local()


def is_recompute() -> bool:
    """True while an activation-checkpoint replay is executing on this thread.

    MESH_RECOMPUTE_GUARD=0 forces this to False, which restores the unguarded
    behaviour so the double-counting the guard prevents can be demonstrated
    side by side rather than argued.  Do not set it in production.
    """
    if os.environ.get("MESH_RECOMPUTE_GUARD", "1") == "0":
        return False
    return getattr(_state, "depth", 0) > 0


@contextlib.contextmanager
def recomputing():
    """Mark the enclosed forward as a checkpoint replay."""
    from mesh.model import recompute_guard as _main_guard

    _state.depth = getattr(_state, "depth", 0) + 1
    with _main_guard.recomputing():
        try:
            yield
        finally:
            _state.depth -= 1
