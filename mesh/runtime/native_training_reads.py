"""Bounded original-revision IO; no validation or authorization cache."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident

from mesh.control.client import Compacted
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynError, DynStatus as D


_physical = ContextVar('native_fold_physical_reads', default=None)


@contextmanager
def physical_reads(store):
    """Share immutable exact-revision etcd rows within this ONE elected source request."""
    token = _physical.set((store, get_ident(), {}))
    try:
        yield
    finally:
        _physical.reset(token)


def read_rows(store, keys, *, revision, budget):
    require(type(revision) is int and revision > 0 and type(keys) in (tuple, list) and
        all(type(key) is str and key for key in keys), D.REFUSED_BINDING)
    budget.check()
    wanted = tuple(dict.fromkeys(keys))
    scope = _physical.get()
    cache = scope[2] if scope is not None and scope[0] is store and scope[1] == get_ident() else None
    result = {} if cache is None else {k:cache[revision,k] for k in wanted if (revision,k) in cache}
    missing = [k for k in wanted if k not in result]
    for start in range(0, len(missing), 32):
        budget.check()
        group = missing[start:start+32]
        try:
            rows, actual = store.get_many(group, revision=revision)
        except Compacted as exc:
            raise DynError(D.RETRY_UNAVAILABLE, str(exc)) from exc
        require(actual == revision and set(rows) == set(group), D.REFUSED_PREDECESSOR)
        result.update(rows)
        if cache is not None:
            # At most 4 MiB of row bytes. Large immutable objects still use
            # the caller's original read, and no live CAS result is retained.
            for key, row in rows.items():
                if len(cache) < 512 and (row is None or len(row.value) <= 8192):
                    cache[revision,key] = row
        budget.check()
    budget.check()
    return {key:result[key] for key in wanted}


def _pin_versions(tx, read):
    """Conjoin identical MVCC versions once for native whole-block sources.

    A positive MOD binds the row's bytes and version. Only remove a redundant
    predicate after reading that exact MOD and verifying the predicate itself. Lease,
    absence, election and other original predicates continue to compare in
    the same final transaction. A same-byte rewrite changes MOD.
    """
    original = tuple(dict.fromkeys(tx.compares))
    versions = {c.key:c for c in original if c.range_end is None and
                c.target == 'MOD' and c.result == 'EQUAL' and c.value > 0}
    pairs = [c for c in original if c.range_end is None and c.key in versions and
             ((c.target in ('VALUE', 'VERSION') and c.result == 'EQUAL') or
              (c.target == 'VERSION' and c.result == 'GREATER' and c.value == 0))]
    rows = read([c.key for c in pairs])
    redundant = set()
    for c in pairs:
        if c.key not in rows:
            continue
        row = rows[c.key]
        require(row is not None and row.mod_revision == versions[c.key].value, D.REFUSED_PREDECESSOR)
        actual = row.value if c.target == 'VALUE' else row.version
        require(actual == c.value if c.result == 'EQUAL' else actual > c.value, D.REFUSED_PREDECESSOR)
        redundant.add(c)
    tx.compares[:] = [c for c in original if c not in redundant]


def pin_checked_versions(store, tx, *, revision, budget):
    _pin_versions(tx, lambda keys: read_rows(store, keys, revision=revision, budget=budget))


def pin_local_versions(tx, reads):
    """Use the effect's original MVCC read for local rows. Keep every external predicate."""
    require(tx.p == reads.partition and reads.revision > 0, D.REFUSED_BINDING)
    _pin_versions(tx, lambda keys: reads.rows)
