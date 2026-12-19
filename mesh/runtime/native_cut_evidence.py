"""Native selection for the original complete-cut/relay-transcript verifier.

The existing CPU oracle remains CPU-only. This constructor independently
authenticates an explicitly signed bounded native departure policy before
reusing the same complete head/source/signature/lease/floor verification.
"""
import time

from mesh.control import schema as S
from mesh.control.native_departure_policy import BOUNDED_POLICY, validate
from mesh.participant.session import TrustAnchors
from mesh.runtime.accepted_cut_oracle import SignedCutOracle
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget, require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


class NativeSignedCutOracle(SignedCutOracle):
    def __init__(self, *, root_pubkey, cluster_genesis_env, control_service_cert_env, run_object_env):
        self.anchors = TrustAnchors.from_envelopes(root_pubkey, cluster_genesis_env, control_service_cert_env,
            now_ms=time.time_ns()//1_000_000)
        self.run_env = run_object_env
        self.run = S.RUN_OBJECTS.decode(envelope.verify('run-object', run_object_env,
            self.anchors.control_pubkey).body_bytes)
        require(S.binding_of(self.run) == self.anchors.binding and self.run['v'] == 2 and
            validate(self.run) == BOUNDED_POLICY, D.REFUSED_POLICY)
        self.acceptor = None
        self.baseline = None
        self._previous_blobs = {}


def collect_attested(cut, reads):
    from mesh.runtime.accepted_cut_export import _contents, _attested
    require(type(cut) is CommittedReadCut and validate(cut._run) == BOUNDED_POLICY, D.REFUSED_POLICY)
    require(type(reads) is tuple and 0 < len(reads) <= 7, D.REFUSED_RECEIPT)
    # The original T45 orders are cited by policy rather than necessarily
    # repeated in the head's dependency vector. Retain the exact CID-bound
    # bytes required by the independent departure verifier as well.
    order_cid = cut.policy().value['orders_cid']
    extra = {order_cid: cut.blob(order_cid)}
    from mesh.control.projection import SOURCE_COPY
    for (domain, partition, key), raw in cut._rows.items():
        cut.budget.check()
        if domain == 'ownership' and key.startswith('relay-copy/'):
            original = SOURCE_COPY.decode(cut.record(domain, key, SOURCE_COPY, partition=partition).raw)
            cid = original['payload_cid']
            extra[cid] = cut.blob(cid)
    return _attested(cut, reads, _contents(cut), tuple(sorted(extra.items())))


def supervisor_export(fleet, body, *, deadline, cancel):
    """Fresh original serving proofs and bytes; same existing artifact caps."""
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(type(body) is dict and body == {} and fleet.journal.same_boot, D.REFUSED_BINDING)
    require(validate(fleet.learner.run_object) == BOUNDED_POLICY, D.REFUSED_POLICY)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    peers = [row['peer_id'] for row in cut._relay_candidates()['entries']]
    cut.current_relays(peers, exact=True)
    evidence = getattr(cut.keeper, 'native_read_evidence', None)
    require(callable(evidence), D.REFUSED_RECEIPT)
    raw = collect_attested(cut, evidence(cut.head_cid))
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        require(not fleet._closed and not fleet._closing, D.REFUSED_STATE)
        fleet.learner._check()
        cut._participant_fences(); cut._check_current(); budget.check()
        db = fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS trainer_native_causal '
            '(export_cid BLOB PRIMARY KEY, head_cid BLOB NOT NULL, raw BLOB NOT NULL)')
        cid = ids.cid(raw)
        old = db.execute('SELECT raw FROM trainer_native_causal WHERE export_cid=?', (cid,)).fetchone()
        if old is not None:
            require(old[0] == raw, D.PAYLOAD_FORK)
        else:
            require(db.execute('SELECT COUNT(*) FROM trainer_native_causal').fetchone()[0] <
                cut._run['retained_head_window'], D.REFUSED_LIMIT)
            db.execute('INSERT INTO trainer_native_causal VALUES (?,?,?)', (cid, cut.head_cid, raw))
        cut._participant_fences(); cut._check_current(); budget.check()
        return dict(head_cid=cut.head_cid, export_cid=cid, byte_length=len(raw))
