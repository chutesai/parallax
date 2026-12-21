"""mesh learner protection library loader (mesh_guard ABI version 1).

See GUARD_ABI.md (handoff dir) section 4. Default-safe: nothing here loads
unless the learner is started with the sealed ``learner_protection`` key.
"""
from .loader import Guard, GuardError, load_guard, ABI_VERSION

__all__ = ["Guard", "GuardError", "load_guard", "ABI_VERSION"]
