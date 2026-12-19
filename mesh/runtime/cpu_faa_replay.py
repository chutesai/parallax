"""Private numerical buffers for one original FAA effect, never authority."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar

_replays = ContextVar('cpu_faa_original_numerical_replays', default=None)


def current_replays():
    return _replays.get()


@contextmanager
def replay_scope():
    if _replays.get() is not None:
        yield
        return
    token = _replays.set(OrderedDict())
    try:
        yield
    finally:
        _replays.reset(token)
