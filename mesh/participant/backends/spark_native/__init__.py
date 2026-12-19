"""Spark learner seam. Importing this package imports no tensor framework."""

from importlib import import_module

_EXPORTS = {
    'SparkBackend': '.backend', 'LearnerBindings': '.backend',
    'CheckpointAuthority': '.backend', 'BackendContext': '.backend',
    'capture_initial_checkpoint': '.backend',
    'BridgeNumerics': '.numerics', 'ExpertExpectation': '.numerics',
    'capture_tensor': '.tensors', 'install_tensor': '.tensors',
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
