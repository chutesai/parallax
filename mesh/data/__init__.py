"""Data pipeline for Mesh: deterministic loading from pre-tokenized shards."""

__all__ = ["TokenDataset", "BatchIterator"]


def __getattr__(name):
    # Control/discovery imports grants and tiles without constructing a
    # numerical data loader. Loading torch in every bounded schema process
    # consumes the native publication deadline before any tensor is needed.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module('.loader', __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
