"""Bounded pure checkpoint parsing across a supervisor's native requests.

Only immutable bytes and their detached typed parse trees survive a request.
Signatures, schemas, accepted cuts, qualification, leases, fences and clocks
are checked by the original callers every time. No authority verdict is held.
The existing TypedDecodeCache bounds and canonical equality checks apply.
"""
from contextlib import contextmanager
from functools import wraps
from threading import Lock
from weakref import WeakKeyDictionary,ref

from mesh.control.schema import native_policy_scope
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.fleet_native_owner_decode import OwnerDecode, decoding


_PARSES, _LOCK = WeakKeyDictionary(), Lock()


def scoped(function):
    @wraps(function)
    def call(fleet,*args,**kwargs):
        with request_scope(fleet,deadline=kwargs['deadline'],cancel=kwargs['cancel']):
            return function(fleet,*args,**kwargs)
    return call


@contextmanager
def request_scope(fleet, *, deadline, cancel, owner_decode=None):
    budget = ReadBudget(deadline, cancel)
    budget.check()
    journal = getattr(fleet, 'journal', None)
    cache = None
    try:
        ref(journal);hash(journal)
    except TypeError:
        pass  # A malformed caller still reaches its original grammar refusal.
    else:
        with budget.locked(_LOCK):
            caches = _PARSES.get(journal)
            if caches is None:
                caches = V.TypedDecodeCache(), OwnerDecode()
                _PARSES[journal] = caches
            cache, local_owner = caches
            if owner_decode is None:
                owner_decode = local_owner
    with V.unpacking_scope(shared=cache), decoding(owner_decode), native_policy_scope():
        budget.check()
        yield
        budget.check()
