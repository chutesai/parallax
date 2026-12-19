"""Coordinate native rendezvous files with the original complete scratch scan.

This local worker context carries its SAME ReadBudget, never a certificate or
new allowance. Direct in-process factories have no isolated scratch scanner.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


_FILES = ContextVar('native_worker_file_scope', default=None)


@contextmanager
def file_scope(root, budget):
    require(type(budget) is ReadBudget and _FILES.get() is None, D.REFUSED_BINDING)
    budget.check()
    token = _FILES.set((Path(root).resolve(), budget))
    try:yield
    finally:_FILES.reset(token)


@contextmanager
def resource_guard(root):
    scope = _FILES.get()
    if scope is None:
        yield
        return
    directory, budget = scope
    require(Path(root).resolve() == directory, D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_recompute_worker import publication_guard
    # Initialization and teardown can create/unlink Gloo's rendezvous file.
    # Hold the EXISTING job-inode lock only around those transitions; all
    # native math and every unchanged cap scan remain concurrent as before.
    with publication_guard(directory, budget, write=True):yield
