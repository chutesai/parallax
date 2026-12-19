"""Original productive pull, before a grant or a numerical batch exists."""
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class TrainingPulls:
    """Shares the numerical journal's lock, connection and same-boot checks."""
    def __init__(self, db):
        self.db = db
        db.execute('CREATE TABLE IF NOT EXISTS native_training_pull '
                   '(seq INTEGER PRIMARY KEY, identity BLOB NOT NULL, head BLOB NOT NULL, '
                   'deadline BLOB NOT NULL, phase TEXT NOT NULL)')

    def last(self):
        row = self.db.execute('SELECT seq,identity,head,deadline,phase FROM native_training_pull '
                              'ORDER BY seq DESC LIMIT 1').fetchone()
        if row is not None:
            require(row[0] > 0 and ids.is_cid(row[1]) and ids.is_cid(row[2]) and
                    type(row[3]) is bytes and len(row[3]) == 8 and
                    0 < cbor.from_f64be(row[3]) < float('inf') and
                    row[4] in ('pulling', 'waiting', 'prepared'), D.UNKNOWN_COMMIT)
        return row

    def deadline(self, proposed):
        row = self.last()
        if row is None or row[4] == 'prepared':
            return proposed
        require(row[4] == 'waiting', D.UNKNOWN_COMMIT, 'original native input pull is unresolved')
        return min(proposed, cbor.from_f64be(row[3]))

    def start(self, predecessor, attempt, subject):
        seq = predecessor.sequence + 1
        original = dict(subject=ids.cid(subject), sequence=seq, predecessor=ids.cid(predecessor.job),
                        last_batch_id=attempt.last_batch_id, steps=attempt.steps, tokens=attempt.tokens)
        identity = ids.cid(cbor.encode(dict(original, v=2, observation=predecessor.after)))
        row = self.last()
        if row is None or row[4] == 'prepared':
            require(row is None or row[0] == seq - 1, D.REFUSED_PREDECESSOR)
            require(self.db.execute("INSERT OR IGNORE INTO native_training_pull VALUES (?,?,?,?,'pulling')",
                (seq, identity, predecessor.source_head_cid, cbor.f64be(attempt.deadline))).rowcount == 1,
                D.UNKNOWN_COMMIT)
        else:
            # A v1 WAITING row retained only its source head. Only that same
            # immutable head can supply the original observation for migration.
            same_original = row[1] == identity or (row[1] == ids.cid(cbor.encode(original))
                                                    and row[2] == predecessor.source_head_cid)
            require(row[0] == seq and same_original and row[4] == 'waiting' and
                    attempt.deadline <= cbor.from_f64be(row[3]), D.REFUSED_PREDECESSOR)
            require(self.db.execute("UPDATE native_training_pull SET identity=?,phase='pulling' WHERE seq=? "
                                    "AND identity=? AND phase='waiting'", (identity, seq, row[1])).rowcount == 1,
                    D.UNKNOWN_COMMIT)
        return identity

    def transition(self, seq, identity, phase):
        require(phase in ('waiting', 'prepared') and self.db.execute(
            "UPDATE native_training_pull SET phase=? WHERE seq=? AND identity=? AND phase='pulling'",
            (phase, seq, identity)).rowcount == 1, D.UNKNOWN_COMMIT)
