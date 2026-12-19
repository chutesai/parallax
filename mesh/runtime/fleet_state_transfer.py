"""Bounded rank/supervisor state transfer, without publication authority.

The existing rank MAC binds the caller; the original E/I source must still
authenticate every reconstructed byte before READY or installation. These
durable local preparation pages never confer ownership or count as replicas.
"""
from contextlib import contextmanager, nullcontext
import sqlite3
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime import fleet_state_pages as P
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@contextmanager
def paired_page_reader(fleet, descriptor, budget, *, per_read_seconds=None):
    """Keep at most two original reads in flight, consuming in descriptor order."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def read(cid):
        budget.check()
        deadline = budget.deadline
        if per_read_seconds is not None:
            deadline = min(deadline, time.monotonic() + per_read_seconds)
        return fleet.client.request('StatePageRead', dict(cid=cid), deadline=deadline)['raw']

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='install-page') as workers:
        pending = deque()
        cids = iter(descriptor['page_cids'])

        def fetch(cid):
            budget.check()
            while len(pending) < 2:
                page = next(cids, None)
                if page is None:
                    break
                pending.append((page, workers.submit(read, page)))
            P.require(pending and pending[0][0] == cid, D.REFUSED_DIGEST)
            _, future = pending.popleft()
            return future.result()

        # P.read authenticates each envelope and the full state. No successor
        # is scheduled until it asks for the next CID. Join started reads on exit.
        try:
            yield fetch
        finally:
            for _, future in pending:
                future.cancel()


def check(deadline, cancel):
    P.require(not (cancel and cancel.is_set()), D.RETRY_UNAVAILABLE, 'state transfer cancelled')
    P.require(type(deadline) in (int, float) and time.monotonic() < deadline < float('inf'),
        D.REFUSED_DEADLINE)


@contextmanager
def _bounded_statements(db, deadline, cancel, *, check_source=None):
    # The caller owns the journal lock throughout. SQLite's connection-wide
    # busy handler otherwise waits up to five seconds inside one statement.
    timeout_ms, = db.execute('PRAGMA busy_timeout').fetchone()
    db.execute('PRAGMA busy_timeout=0')

    def execute(sql, parameters=()):
        while True:
            check(deadline, cancel)
            if check_source is not None:
                check_source()
            try:
                return db.execute(sql, parameters)
            except sqlite3.OperationalError as error:
                # Python 3.10 exposes only SQLite's diagnostic string.
                code = getattr(error, 'sqlite_errorcode', None)
                if code is None:
                    busy = str(error) == 'database is locked'
                else:
                    busy = (code & 0xff) == sqlite3.SQLITE_BUSY
                if not busy:
                    raise
                delay = max(0, min(.01, deadline-time.monotonic()))
                time.sleep(delay)

    try:
        yield execute
    finally:
        db.execute(f'PRAGMA busy_timeout={timeout_ms}')
    # The commit or a retained-page read can finish after the caller stops.
    # A committed immutable page remains available to the next exact replay.
    check(deadline, cancel)


def _missing_pages(fleet, model, selected, declared, deadline, scope):
    P.require(set(selected) <= declared, D.REFUSED_BINDING)
    selectors = {} if set(selected) == declared else dict(cids=list(selected))
    inventory = fleet.client.request('StatePageInventory', dict(model=model, **selectors, **scope), deadline=deadline)
    P.require(type(inventory) is dict and set(inventory) == {'missing'}
        and type(inventory['missing']) is list and all(ids.is_cid(cid) for cid in inventory['missing'])
        and len(inventory['missing']) == len(set(inventory['missing']))
        and set(inventory['missing']) <= set(selected), D.REFUSED_BINDING)
    return inventory['missing']


def stage_local_pages(fleet, run, model, pages, deadline, *, owner=None, inventory_exclusive=False):
    """Check for reusable pages on shared stores or when replaying an exclusive install."""
    shared = P.policy(run)['v'] >= 2
    scope = dict(owner=owner) if shared and owner is not None else {}
    missing = pages.keys()
    if shared or inventory_exclusive:
        declared = set(P.descriptor_schema(run).decode(model)['page_cids'])
        missing = _missing_pages(fleet, model, pages, declared, deadline, scope)
    if scope:
        scope['model'] = model
    for cid in missing:
        P.require(fleet.client.request('StatePageStage', dict(raw=pages[cid], **scope), deadline=deadline) == dict(cid=cid),
            D.REFUSED_DIGEST)


def restore_capture_pages(fleet, resident, model, purpose, deadline):
    """A closing head race may follow a durable release and eviction. Repin the original input."""
    run = resident.backend.run
    if P.policy(run)['v'] < 2:
        return
    doc = P.descriptor_schema(run).decode(model)
    declared = set(doc['page_cids'])
    missing = _missing_pages(fleet, model, declared, declared, deadline, dict(owner=purpose))
    if missing:
        # The caller still owns the numerical lock. Recreate only from its
        # physical readback, and compare the full original descriptor.
        measured = resident.capture_block()
        P.require(measured == resident.capture_block(), D.REFUSED_DIGEST)
        restored, pages = P.prepare(measured.to_bytes(), run_object=run, block=doc['block'],
            term=doc['term'], fold_seq=doc['fold_seq'])
        P.require(restored == model, D.REFUSED_DIGEST)
        for cid in missing:
            reply = fleet.client.request('StatePageStage', dict(raw=pages[cid], owner=purpose, model=model),
                                        deadline=deadline)
            P.require(reply == dict(cid=cid), D.REFUSED_DIGEST)


class LocalStatePages:
    def __init__(self, run_object, journal, *, budget=None):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.run = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        self.policy = P.policy(self.run)
        P.require(type(journal) is OwnerRpcJournal, D.REFUSED_BINDING)
        self.journal = journal
        self._usage_cache = None
        statements = (nullcontext(journal.db.execute) if budget is None else
                      _bounded_statements(journal.db, budget.deadline, budget.cancel))
        lock = journal.lock if budget is None else budget.locked(journal.lock)
        with lock, statements as execute:
            # Reopening a retained store only requires a reader. SQLite can
            # acquire a writer even for CREATE TABLE IF NOT EXISTS.
            if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_state_page'").fetchone() is None:
                execute('CREATE TABLE IF NOT EXISTS trainer_state_page '
                        '(cid BLOB PRIMARY KEY, raw BLOB NOT NULL)')

            if self.policy['v'] >= 2 and not execute(
                    "SELECT 1 FROM sqlite_master WHERE name='trainer_page_ref'").fetchone():
                # Rows from the old schema have implicit anonymous custody.
                execute('CREATE TABLE IF NOT EXISTS trainer_page_ref (cid BLOB, owner TEXT, '
                        'model BLOB, PRIMARY KEY(cid,owner,model)) WITHOUT ROWID')

    def _custody(self, model, owner, cids):
        if owner is None:
            return '', b''
        P.require(self.policy['v'] in (2, 3) and owner in (
            'capture', 'initial', 'opening', 'hydration', 'install', 'handoff', 'fold', 'contribution'), D.REFUSED_BINDING)
        P.require(type(model) is bytes and 0 < len(model) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        doc = P.descriptor_schema(self.run).decode(model)
        P.require(S.binding_of(doc) == S.binding_of(self.run)
            and doc['block'] < self.run['geometry']['B'] and set(cids) <= set(doc['page_cids']), D.REFUSED_BINDING)
        if owner == 'fold':
            P.require((doc['block'], doc['term'], doc['fold_seq']) == (0, 1, 2), D.REFUSED_PREDECESSOR)
        return owner, ids.cid(model)

    @staticmethod
    def _unclaimed(execute, cids, custody):
        placeholders = ','.join('?' for _ in cids)
        # Only shared-page users have explicit refs. Keep the old raw-only
        # stage path one physical insert per page, including on migration.
        explicit = 'EXISTS (SELECT 1 FROM trainer_page_ref WHERE cid=p.cid)'
        sql = f'SELECT p.cid, {explicit} FROM trainer_state_page AS p WHERE p.cid IN ({placeholders}) '
        if custody == ('', b''):
            sql += f'AND {explicit} '
        return execute(sql + 'AND NOT EXISTS (SELECT 1 FROM trainer_page_ref WHERE cid=p.cid '
                       'AND owner=? AND model=?)', (*cids, *custody)).fetchall()

    def _claim(self, execute, cids, custody, inserted=()):
        missing_refs = self._unclaimed(execute, cids, custody)
        if not missing_refs:
            return
        refs = []
        for cid, explicit in missing_refs:
            if not explicit and cid not in inserted:
                refs.append((cid, '', b''))  # Preserve a preexisting anonymous holder.
            refs.append((cid, *custody))
        # The new holder replaces each idle marker in this write transaction.
        # A refusal rolls back the removals along with the rest of the claim.
        placeholders = ','.join('?' for _ in missing_refs)
        execute(f"DELETE FROM trainer_page_ref WHERE owner='idle' AND cid IN ({placeholders})",
                tuple(cid for cid, _ in missing_refs))
        limit = 2 * self.policy['max_pages'] ** 2
        count, = execute('SELECT COUNT(*) FROM trainer_page_ref').fetchone()
        if count + len(refs) > limit:
            self._evict_idle(execute, cids)
            count, = execute('SELECT COUNT(*) FROM trainer_page_ref').fetchone()
        P.require(count + len(refs) <= limit, D.REFUSED_LIMIT)
        values = ','.join('(?,?,?)' for _ in refs)
        execute(f'INSERT INTO trainer_page_ref VALUES {values}', tuple(item for ref in refs for item in ref))

    @staticmethod
    def _evict_idle(execute, reserved):
        # An unreferenced immutable page can satisfy an immediate successor
        # or an exact replay. Reclaim it when staging needs bytes or references.
        placeholders = ','.join('?' for _ in reserved)
        execute("DELETE FROM trainer_state_page WHERE cid IN (SELECT cid FROM trainer_page_ref "
                f"WHERE owner='idle' AND cid NOT IN ({placeholders}))", reserved)
        execute("DELETE FROM trainer_page_ref WHERE owner='idle' AND NOT EXISTS "
                "(SELECT 1 FROM trainer_state_page WHERE cid=trainer_page_ref.cid)")

    def _page_cid(self, raw, deadline, cancel):
        check(deadline, cancel)
        P.require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        page = P.page_schema(self.run).decode(raw)
        P.require(S.binding_of(page) == S.binding_of(self.run)
            and page['block'] < self.run['geometry']['B'], D.WRONG_RUN)
        return ids.cid(raw)

    def stage(self, raw, *, deadline, cancel, model=None, owner=None):
        cid = self._page_cid(raw, deadline, cancel)
        self._store_pages(((cid, raw),), deadline, cancel, self._custody(model, owner, [cid]))
        return cid

    def stage_pages(self, pages, *, deadline, cancel, write_scope=None, model=None, owner=None):
        """Durably stage the pages of a locally prepared snapshot within one allocation."""
        check(deadline, cancel)
        P.require(type(pages) is dict and 0 < len(pages) <= self.policy['max_pages'], D.REFUSED_LIMIT)
        checked = []
        for cid, raw in pages.items():
            P.require(self._page_cid(raw, deadline, cancel) == cid, D.REFUSED_DIGEST)
            checked.append((cid, raw))
        # Validation above uses only immutable input bytes. Keep the
        # supervisor journal open from the first disk read through commit.
        with write_scope if write_scope is not None else nullcontext():
            self._store_pages(checked, deadline, cancel, self._custody(model, owner, pages))

    def _store_pages(self, pages, deadline, cancel, custody):
        db = self.journal.db
        with ReadBudget(deadline,cancel).locked(self.journal.lock), _bounded_statements(db, deadline, cancel) as execute:
            def retained(cid, raw):
                existing = self._get(cid, execute)
                if existing is None:
                    return False
                P.require(existing == raw, D.REFUSED_DIGEST)
                return True

            cids = [cid for cid, _ in pages]
            if self.policy['v'] >= 2:
                # A concurrent journal opener may reclaim a released page.
                # Check both the original bytes and custody in one read cut.
                execute('SAVEPOINT state_page_replay')
                try:
                    complete = True
                    if len(cids) > 1:
                        present = 0
                        for off in range(0, len(cids), 400):
                            chunk = cids[off:off + 400]
                            placeholders = ','.join('?' for _ in chunk)
                            present += execute('SELECT COUNT(*) FROM trainer_state_page '
                                f'WHERE cid IN ({placeholders})', chunk).fetchone()[0]
                        complete = present == len(cids)
                    scoped = bool(custody[0])
                    if complete and scoped:
                        # A new holder needs the writer anyway. Compare the
                        # full bodies once, under that final transaction.
                        complete = not self._unclaimed(execute, cids, custody)
                    if (complete and all(retained(cid, raw) for cid, raw in pages)
                            and (scoped or not self._unclaimed(execute, cids, custody))):
                        check(deadline, cancel)
                        return
                finally:
                    db.execute('RELEASE state_page_replay')
            execute('BEGIN IMMEDIATE')
            try:
                count = None
                inserted = set()
                for cid, raw in pages:
                    if retained(cid, raw):
                        continue
                    if count is None:
                        ver = self._page_version(execute)
                        if self._usage_cache is not None and self._usage_cache[:2] == ver:
                            count, size = self._usage_cache[2], self._usage_cache[3]
                        else:
                            count, size = execute('SELECT COUNT(*),COALESCE(SUM(length(raw)),0) '
                                'FROM trainer_state_page').fetchone()
                    if self.policy['v'] >= 2 and (count + 1 > 2*self.policy['max_pages']
                            or size + len(raw) > self.policy['staging_quota_bytes']):
                        self._evict_idle(execute, cids)
                        count, size = execute('SELECT COUNT(*),COALESCE(SUM(length(raw)),0) '
                            'FROM trainer_state_page').fetchone()
                    count += 1
                    size += len(raw)
                    P.require(count <= 2*self.policy['max_pages']
                        and size <= self.policy['staging_quota_bytes'], D.REFUSED_LIMIT)
                    execute('INSERT INTO trainer_state_page VALUES (?,?)', (cid, raw))
                    inserted.add(cid)
                if self.policy['v'] >= 2:
                    self._claim(execute, cids, custody, inserted)
                check(deadline, cancel)
                execute('COMMIT')
                if count is not None:
                    self._usage_cache = (*self._page_version(execute), count, size)
            except BaseException:
                self._usage_cache = None
                db.execute('ROLLBACK')
                raise

    def _get(self, cid, execute):
        row = execute('SELECT substr(raw,1,?) FROM trainer_state_page WHERE cid=?',
            (S.BULK_BYTES+1,cid)).fetchone()
        return None if row is None else row[0]

    def try_read(self, cid, *, deadline, cancel, snapshot_scope=None):
        """Return CID-verified local bytes if already staged, None if absent, refuse if corrupt."""
        check(deadline, cancel)
        P.require(ids.is_cid(cid), D.REFUSED_BINDING)
        with (snapshot_scope if snapshot_scope is not None else nullcontext()):
            with ReadBudget(deadline,cancel).locked(self.journal.lock), _bounded_statements(
                    self.journal.db, deadline, cancel) as execute:
                raw = self._get(cid, execute)
        if raw is None:
            return None
        P.require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        check(deadline, cancel)
        return raw

    def read(self, cid, *, deadline, cancel, snapshot_scope=None):
        check(deadline, cancel)
        P.require(ids.is_cid(cid), D.REFUSED_BINDING)
        with (snapshot_scope if snapshot_scope is not None else nullcontext()):
            with ReadBudget(deadline,cancel).locked(self.journal.lock), _bounded_statements(
                    self.journal.db, deadline, cancel) as execute:
                raw = self._get(cid, execute)
        P.require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        check(deadline, cancel)
        return raw

    def assemble(self, descriptor, *, block, deadline, cancel, snapshot_scope=None):
        check(deadline, cancel)
        P.require(type(descriptor) is bytes and 0 < len(descriptor) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        doc = P.descriptor_schema(self.run).decode(descriptor)
        P.require(doc['block'] == block, D.REFUSED_BINDING)
        P.require(S.binding_of(doc) == S.binding_of(self.run) and block < self.run['geometry']['B'])
        with (snapshot_scope if snapshot_scope is not None else nullcontext()):
            if self.policy['v'] == 4:
                # The descriptor names indexes. Read their data pages from the
                # same SQLite snapshot without buffering a second full state.
                with self._journal_access(ReadBudget(deadline, cancel)) as execute, self._page_transaction(execute):
                    raw, _ = P.read(doc, lambda cid: self._get(cid, execute),
                        run_object=self.run, deadline=deadline, cancel=cancel,
                        collect=True, retain_pages=False)
                check(deadline, cancel)
                return raw
            snapshot = self._snapshot(doc['page_cids'], deadline, cancel)
        raw, _ = P.read(doc, snapshot.pop, run_object=self.run, deadline=deadline, cancel=cancel,
            collect=True, retain_pages=False)
        check(deadline, cancel)
        return raw

    def assemble_state(self, descriptor, *, block, deadline, cancel, snapshot_scope=None):
        """Assemble and validate a v5 paged state directly into BlockInstallState without duplicating raw bytes."""
        check(deadline, cancel)
        P.require(type(descriptor) is bytes and 0 < len(descriptor) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        doc = P.descriptor_schema(self.run).decode(descriptor)
        P.require(doc['block'] == block, D.REFUSED_BINDING)
        P.require(S.binding_of(doc) == S.binding_of(self.run) and block < self.run['geometry']['B'])
        if self.policy['v'] == 4:
            from mesh.runtime.fleet_native_pages import read_verified_state
            with (snapshot_scope if snapshot_scope is not None else nullcontext()):
                with self._journal_access(ReadBudget(deadline, cancel)) as execute, self._page_transaction(execute):
                    state = read_verified_state(
                        doc, lambda cid: self._get(cid, execute),
                        run_object=self.run, deadline=deadline, cancel=cancel,
                    )
            check(deadline, cancel)
            return state
        from mesh.runtime.fleet_formats.adapters import load_block
        from mesh.runtime.owner_assignment import BlockGeometry
        from mesh.runtime.promotion_adoption import BlockInstallState
        raw = self.assemble(descriptor, block=block, deadline=deadline, cancel=cancel, snapshot_scope=snapshot_scope)
        g = self.run['geometry']
        geometry = BlockGeometry(tuple(sorted((n % g['B'], l, e)
            for n, (l, e) in enumerate((l, e) for l in range(g['layers'])
                                     for e in range(g['experts'])))), self.run['rank_count'], self.run['v'])
        return load_block(raw, geometry=geometry, block=block,
            expected_digest=ids.sha256(raw), state_type=BlockInstallState)

    def missing(self, descriptor, *, deadline, cancel, cids=None, owner=None, snapshot_scope=nullcontext):
        _, missing = self._inventory(descriptor, deadline, cancel, cids, owner, snapshot_scope)
        return missing

    def inventory_snapshot(self, descriptor, *, deadline, cancel, cids=None, owner=None):
        """Read the bounded original bytes from a single committed page set."""
        snapshot, _ = self._inventory(descriptor, deadline, cancel, cids, owner, nullcontext)
        return snapshot

    def _inventory(self, descriptor, deadline, cancel, cids, owner, snapshot_scope):
        check(deadline,cancel)
        P.require(type(descriptor) is bytes and 0<len(descriptor)<=S.CONTROL_BYTES,D.REFUSED_LIMIT)
        doc=P.descriptor_schema(self.run).decode(descriptor)
        P.require(S.binding_of(doc)==S.binding_of(self.run)
            and doc['block']<self.run['geometry']['B'],D.WRONG_RUN)
        declared = doc['page_cids']
        if cids is None:
            cids = declared
        else:
            P.require(type(cids) is list and 0 < len(cids) <= len(declared)
                and all(ids.is_cid(cid) for cid in cids) and len(cids) == len(set(cids))
                and set(cids) <= set(declared), D.REFUSED_BINDING)
        if self.policy['v'] == 4:
            P.require(owner is None, D.REFUSED_BINDING)
            with snapshot_scope(), self._journal_access(ReadBudget(deadline, cancel)) as execute, self._page_transaction(execute):
                absent = self._native_inventory(doc, cids, execute, deadline, cancel)
            return absent, list(absent)
        P.require(owner is None or self.policy['v'] >= 2, D.REFUSED_BINDING)
        custody = self._custody(descriptor, owner, cids) if self.policy['v'] >= 2 else None
        budget = ReadBudget(deadline, cancel)
        while True:
            with snapshot_scope(), self._journal_access(budget) as execute, self._page_transaction(execute) as nested:
                snapshot = {cid: self._get(cid, execute) for cid in cids}
                need_refs = custody is not None and self._unclaimed(execute, cids, custody)
                version = self._page_version(execute) if need_refs else None
            missing = self.verify_inventory(snapshot, deadline=deadline, cancel=cancel)
            if not need_refs:
                return snapshot, missing
            with snapshot_scope(), self._journal_access(budget) as execute, self._page_transaction(execute, write=True):
                # Another opener may have evicted a page during verification.
                # An unrelated journal write needs only a byte comparison. A
                # changed inventory must be verified again before any claim.
                # A rollback of an enclosing transaction need not advance
                # either SQLite counter.
                if (nested or self._page_version(execute) != version) and any(
                        self._get(cid, execute) != raw for cid, raw in snapshot.items()):
                    continue
                self._claim(execute, cids, custody)
            return snapshot, missing

    def _native_inventory(self, doc, cids, execute, deadline, cancel):
        # Validate each physical child while streaming the selected subtrees.
        # Only absent CIDs need to survive the potentially multi-GiB read.
        from mesh.control.native_state_policy import GROUP_PAGES
        from mesh.runtime.fleet_native_pages import descriptor
        descriptor(doc,self.run)
        missing = {}
        count = 0
        expected = (doc['byte_length']+self.policy['page_bytes']-1)//self.policy['page_bytes']
        identity = (*S.binding_of(self.run),'block','term','fold_seq','state_cid')
        selected = set(cids)
        for index,cid in enumerate(doc['page_cids']):
            check(deadline,cancel)
            if cid not in selected:
                count += min(GROUP_PAGES,expected-count)
                continue
            raw = self._get(cid, execute)
            if raw is None:
                missing[cid] = None
                count += min(GROUP_PAGES,expected-count)
                continue
            P.require(ids.cid(raw) == cid,D.REFUSED_DIGEST)
            group = P.page_schema(self.run).decode(raw)
            P.require(all(group[k] == doc[k] for k in identity) and group['kind'] == 'index' and
                group['index'] == index and len(group['data_cids']) == min(GROUP_PAGES,expected-count),D.REFUSED_BINDING)
            for part_cid in group['data_cids']:
                check(deadline,cancel)
                raw = self._get(part_cid, execute)
                if raw is None:missing[part_cid] = None
                else:
                    P.require(ids.cid(raw) == part_cid,D.REFUSED_DIGEST)
                    part = P.page_schema(self.run).decode(raw)
                    P.require(all(part[k] == doc[k] for k in identity) and part['kind'] == 'data' and
                        part['index'] == count and len(part['data']) == min(self.policy['page_bytes'],
                        doc['byte_length']-count*self.policy['page_bytes']),D.REFUSED_BINDING)
                count += 1
        check(deadline,cancel)
        return missing

    def _page_version(self, execute):
        # SQLite data_version sees commits by other connections. total_changes
        # sees writes via this connection, including its other rank workers.
        external, = execute('PRAGMA data_version').fetchone()
        return external, self.journal.db.total_changes

    @contextmanager
    def _page_transaction(self, execute, *, write=False):
        db = self.journal.db
        nested = db.in_transaction
        if nested:
            execute('SAVEPOINT state_page_inventory')
        else:
            execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        try:
            yield nested
            execute('RELEASE state_page_inventory' if nested else 'COMMIT')
        except BaseException:
            if nested:
                db.execute('ROLLBACK TO state_page_inventory')
                db.execute('RELEASE state_page_inventory')
            elif db.in_transaction:
                db.execute('ROLLBACK')
            raise

    def _snapshot(self, cids, deadline, cancel):
        with self._journal_access(ReadBudget(deadline, cancel)) as execute, self._page_transaction(execute):
            return {cid: self._get(cid, execute) for cid in cids}

    def verify_inventory(self, snapshot, *, deadline, cancel):
        # Hash the detached bytes outside both locks. Other rank reads and
        # reservations can proceed before a new holder claims its pages.
        missing = []
        for cid, raw in snapshot.items():
            check(deadline,cancel)
            if raw is None:
                missing.append(cid)
                continue
            P.require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
            P.require(ids.cid(raw)==cid,D.REFUSED_DIGEST)
            page=P.page_schema(self.run).decode(raw)
            P.require(S.binding_of(page)==S.binding_of(self.run)
                and page['block']<self.run['geometry']['B'],D.WRONG_RUN)
        check(deadline,cancel)
        return missing

    def forget(self, descriptor, *, owner=None, budget=None):
        # Call only after the owning operation has durably captured its exact
        # payload. A lost preparation reply keeps the original owner journal.
        if self.policy['v'] >= 2:
            doc = P.descriptor_schema(self.run).decode(descriptor)
            P.require(S.binding_of(doc) == S.binding_of(self.run), D.WRONG_RUN)
            if owner is None:
                return  # Original anonymous stage requests have no release identity.
            cids = doc['page_cids']
            custody = self._custody(descriptor, owner, cids)
            self._release('owner=? AND model=?', custody, budget)
            return
        db = self.journal.db
        with self._journal_access(budget) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                self.release_in_transaction(execute, descriptor, owner)
                execute('COMMIT')
            finally:
                if db.in_transaction:
                    db.execute('ROLLBACK')

    def finish_e2_publication(self, budget):
        # This role only holds the initial owner's (block 0, term 1, fold 2)
        # input and output. Both are consumed when that exact E2 is installed.
        self._release('owner=?', ('fold',), budget)

    @contextmanager
    def _journal_access(self, budget):
        db = self.journal.db
        lock = self.journal.lock if budget is None else budget.locked(self.journal.lock)
        statements = nullcontext(db.execute) if budget is None else _bounded_statements(
            db, budget.deadline, budget.cancel)
        with lock, statements as execute:
            yield execute

    def _release(self, selector, args, budget):
        db = self.journal.db
        with self._journal_access(budget) as execute:
            if not execute(f'SELECT 1 FROM trainer_page_ref WHERE {selector} LIMIT 1', args).fetchone():
                return
            execute('BEGIN IMMEDIATE')
            try:
                self._release_rows(execute, selector, args)
                execute('COMMIT')
            finally:
                if db.in_transaction:
                    db.execute('ROLLBACK')

    def release_in_transaction(self, execute, descriptor, owner):
        """At a durable capture boundary its receipt and custody change commit together."""
        P.require(self.journal.db.in_transaction, D.REFUSED_STATE)
        if self.policy['v'] >= 2:
            self._release_rows(execute, 'owner=? AND model=?', (owner, ids.cid(descriptor)))
        else:
            doc = P.descriptor_schema(self.run).decode(descriptor)
            P.require(S.binding_of(doc) == S.binding_of(self.run), D.WRONG_RUN)
            cids = doc['page_cids']
            placeholders = ','.join('?' for _ in cids)
            execute(f'DELETE FROM trainer_state_page WHERE cid IN ({placeholders})', cids)

    @staticmethod
    def _release_rows(execute, selector, args):
        # Only pages for which this operation was the last live
        # holder become reclaimable. Preserve warm bytes for the
        # next authenticated inventory, including after restart.
        released = [cid for cid, in execute(f'SELECT DISTINCT cid FROM trainer_page_ref WHERE {selector}', args)]
        if not released:
            return
        execute(f'DELETE FROM trainer_page_ref WHERE {selector}', args)
        placeholders = ','.join('?' for _ in released)
        execute("INSERT INTO trainer_page_ref SELECT p.cid,'idle',X'' FROM trainer_state_page p "
                f"WHERE p.cid IN ({placeholders}) AND NOT EXISTS "
                "(SELECT 1 FROM trainer_page_ref WHERE cid=p.cid)", released)
