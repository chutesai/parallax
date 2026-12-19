"""Retain the original isolated result across loss of the rank or signing reply."""
from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class NativeVerifierJournal:
    def __init__(self, journal):
        self.journal = journal
        with journal.lock:
            journal.db.execute('CREATE TABLE IF NOT EXISTS native_resident_verification '
                               '(slot INTEGER PRIMARY KEY CHECK(slot=1), work BLOB NOT NULL, result BLOB NOT NULL)')
            journal.db.execute('CREATE TABLE IF NOT EXISTS native_verification_deadline '
                '(subject BLOB PRIMARY KEY, seq INTEGER NOT NULL, work BLOB NOT NULL, deadline BLOB NOT NULL)')

    def deadline(self, pid, inc, seq, work, budget):
        """Rediscovery of an issued job keeps its first same-boot monotonic horizon."""
        require(ids.is_hex64(pid) and ids.is_cid(work) and type(inc) is int and 0 < inc <= cbor.UINT64_MAX
                and type(seq) is int and 0 < seq < 1 << 63, D.REFUSED_BINDING)
        subject = cbor.encode([pid, inc])
        with budget.locked(self.journal.lock):
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            db = self.journal.db
            # A checked or ambiguous child from an older journal has no
            # recoverable monotonic allocation. Preserve its evidence.
            pending = db.execute('SELECT work FROM native_resident_verification WHERE slot=1').fetchone()
            if pending is not None:
                require(pending == (work,) and db.execute(
                    'SELECT 1 FROM native_verification_deadline WHERE subject=? AND seq=? AND work=?',
                    (subject, seq, work)).fetchone() is not None, D.UNKNOWN_COMMIT)
            db.execute('INSERT INTO native_verification_deadline VALUES (?,?,?,?) '
                'ON CONFLICT(subject) DO UPDATE SET seq=excluded.seq,work=excluded.work,deadline=excluded.deadline '
                'WHERE native_verification_deadline.seq < excluded.seq',
                (subject, seq, work, cbor.f64be(float(budget.deadline))))
            number, retained, raw = db.execute('SELECT seq,work,deadline FROM native_verification_deadline '
                                                'WHERE subject=?', (subject,)).fetchone()
            require(number == seq, D.REFUSED_PREDECESSOR)
            require(retained == work, D.PAYLOAD_FORK)
            end = cbor.from_f64be(raw)
            current = ReadBudget(min(end, budget.deadline), budget.cancel)
            current.check()
            return current.deadline

    def settled(self, verifying=None):
        with self.journal.lock:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            row = self.journal.db.execute('SELECT work,result FROM native_resident_verification').fetchone()
            require(row is None or (ids.is_cid(row[0]) and type(row[1]) is bytes and
                    ((32 < len(row[1]) <= S.CONTROL_BYTES + 32 and
                      row[1][:32] == ids.sha256(row[0] + row[1][32:])) or
                     (row[1] == b'' and row[0] == verifying))),
                    D.UNKNOWN_COMMIT, 'resident state after the original isolated replay is unresolved')

    def retained(self, key, budget):
        require(ids.is_cid(key), D.REFUSED_BINDING)
        with budget.locked(self.journal.lock):
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            row = self.journal.db.execute('SELECT work,result FROM native_resident_verification WHERE slot=1').fetchone()
            if row is None:
                return None
            require(row[0] == key and type(row[1]) is bytes and 32 < len(row[1]) <= S.CONTROL_BYTES + 32,
                    D.UNKNOWN_COMMIT, 'original worker or signing operation must be reconciled')
            digest, raw = row[1][:32], row[1][32:]
            require(ids.sha256(key + raw) == digest, D.REFUSED_DIGEST)
            return raw

    def claim(self, key, budget):
        require(ids.is_cid(key), D.REFUSED_BINDING)
        with budget.locked(self.journal.lock):
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            db = self.journal.db
            require(db.execute('INSERT OR IGNORE INTO native_resident_verification VALUES (1,?,?)',
                               (key, b'')).rowcount == 1, D.UNKNOWN_COMMIT)

    def checked(self, key, raw, budget):
        require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        with budget.locked(self.journal.lock):
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            require(self.journal.db.execute("UPDATE native_resident_verification SET result=? "
                               "WHERE slot=1 AND work=? AND result=x''", (ids.sha256(key + raw) + raw, key)).rowcount == 1,
                    D.UNKNOWN_COMMIT)

    def signed(self, key, raw, budget):
        """The supervisor has persisted the exact signed observation before this deletion."""
        with budget.locked(self.journal.lock):
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            db = self.journal.db
            row = db.execute('SELECT result FROM native_resident_verification WHERE work=?', (key,)).fetchone()
            if row is not None:
                stored = ids.sha256(key + raw) + raw
                require(row[0] == stored, D.REFUSED_DIGEST)
                require(db.execute('DELETE FROM native_resident_verification WHERE work=? AND result=?',
                                   (key, stored)).rowcount == 1, D.UNKNOWN_COMMIT)
