"""Actual staged native fold intake, before publication or installation.

Consumption is read from the numerical bridge ledger. The second observation
comes from the separately updated fold intake: main's live bridge on Spark,
and the completed native numerical cohort on MLX. Neither observation can
authorize a contribution, an E candidate or an install. Historical ledgers
that were not captured remain missing; this module cannot reconstruct them.
"""
from dataclasses import dataclass
import struct

from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def sequences(value):
    from mesh.runtime.fleet_formats.tensors import TensorBytes
    require(type(value) is TensorBytes and value.dtype == 'int64' and value.shape == (128,),
        D.REFUSED_BINDING)
    values = struct.unpack('<128q', value.data)
    require(all(n >= -1 for n in values), D.REFUSED_BINDING)
    return tuple((c, n) for c, n in enumerate(values) if n >= 0)


def _table(rows):
    require(type(rows) is tuple and all(type(row) is tuple and len(row) == 2 and
        type(row[0]) is int and 0 <= row[0] < 128 and type(row[1]) is int and
        0 <= row[1] < (1 << 63) for row in rows) and
        rows == tuple(sorted(rows)) and len({c for c, _ in rows}) == len(rows), D.REFUSED_BINDING)


@dataclass(frozen=True)
class SlotIntake:
    key: tuple
    consumed: tuple
    watermarks: tuple

    def check(self):
        require(type(self.key) is tuple and len(self.key) == 2 and
            all(type(n) is int for n in self.key) and 0 <= self.key[0] < 22 and 0 <= self.key[1] < 96,
            D.REFUSED_BINDING)
        for rows in (self.consumed, self.watermarks):
            _table(rows)
        require(self.consumed == self.watermarks, D.REFUSED_DIGEST,
            'the actual numerical consumption and independent fold intake differ')
        return self


def spark(bridge, key):
    """Read BOTH original mappings, without copying one into the other."""
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
    from mesh.runtime.async_expert_state import ExpertStateKey
    require(type(bridge) is FederatedReLoRAAsyncBridge and type(key) is ExpertStateKey, D.REFUSED_BINDING)
    with bridge._snapshot_lock:
        consumed = bridge._consumed_evidence_sequences.get(key)
        require(consumed is not None, D.REFUSED_STATE)
        from mesh.runtime.dyn_ownership.state import pack
        from mesh.runtime.fleet_formats.tensors import unpack
        actual = sequences(unpack(pack(consumed)))
        intake = bridge._owner_intake.get(key)
        require(type(intake) is dict, D.REFUSED_STATE,
            'the original main fold intake was not recorded')
        return SlotIntake((key.layer_index, key.expert_id), actual, tuple(sorted(intake.items()))).check()


class MLXFoldIntake:
    """Observe only a completed numerical cohort, independently of finalize.

    Sequence numbers travel with the original decoded FoldRows. The caller
    records this event after all staged masters/codec bytes were read back.
    The separate finalize path writes the replay ledger that is compared
    below. This observer never repairs a missing historical intake entry.
    """
    def __init__(self, key):
        self.key, self.rows = key, None

    def record(self, key, cohort):
        from mesh.participant.backends.mlx_native.owner_fold import FoldRow
        require(key == self.key and self.rows is None and type(cohort) is tuple and cohort and
            all(type(row) is FoldRow and type(row.sequence) is int and
                0 <= row.sequence < (1 << 63) for row in cohort), D.REFUSED_BINDING)
        rows = tuple((row.composer, row.sequence) for row in cohort)
        # Validate the observed table, without borrowing finalize's ledger.
        _table(rows)
        self.rows = rows

    def capture(self, row):
        require(self.rows is not None, D.REFUSED_STATE,
            'no completed MLX numerical intake observation')
        # Keep both raw observations. A warm missing-history mismatch is not
        # repaired from this consumed row; the publication producer refuses.
        return SlotIntake(self.key, sequences(row['restart_book']['bridge']['_consumed_evidence_sequences']),
            self.rows)


def block_vectors(run, *, numerical, assignment, packet, payload, parent, boundary):
    """Name actual slot observations through the original signed block stream.

    The separately signed BLOCK_POLICY permits a single participant stream
    only when it covers EVERY slot and both observed tables agree on EVERY
    sequence. Per-slot publication retains its distinct-stream validator.
    """
    from mesh.control import schema as S
    from mesh.control.native_training_policy import BLOCK_POLICY, validate
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD, vector
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.runtime.fleet_native_block_contribution import manifest
    from mesh.runtime.fleet_native_block_fold import PreparedBlockFold
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.wire import cbor, envelope, ids
    require(callable(boundary), D.REFUSED_BINDING)
    boundary()
    require(validate(run) == BLOCK_POLICY and type(numerical) is PreparedBlockFold and
        type(assignment) is BlockAssignment and assignment.binding == S.binding_of(run) and
        assignment.geometry == numerical.source.geometry, D.REFUSED_BINDING)
    numerical._combined()
    root = manifest(payload, run)
    body = CONTRIBUTION.decode(envelope.open_envelope(packet)['body'])
    subject = body['participant_id'], body['incarnation']
    require(S.binding_of(body) == S.binding_of(run) and
        (root['participant_id'], root['incarnation'], root['block'], root['sequence']) ==
            (*subject, numerical.source.block, body['sequence']) and
        ids.cid(payload) == body['payload_cid'] and assignment.blocks_for(*subject) == (root['block'],),
        D.REFUSED_BINDING)
    composers = assignment.composer_map[subject]
    require(len(composers) == 1, D.REFUSED_BINDING)
    composer, = composers
    expected = {(r['layer'], r['expert']) for r in root['rows']}
    require(expected == {(b, e) for block, b, e in assignment.geometry.slots if block == root['block']},
        D.REFUSED_BINDING)
    observed = {'consumed_sequences': {}, 'evidence_watermarks': {}}
    for fold in numerical.folds:
        boundary()
        key, = fold.rows
        intake = fold.intake
        require(type(intake) is SlotIntake and intake.key == key and key in expected, D.REFUSED_BINDING,
            'actual staged fold intake is required for every original slot')
        intake.check()
        actual = sequences(fold.rows[key]['restart_book']['bridge'][
            '_consumed_evidence_sequences'])
        require(actual == intake.consumed, D.REFUSED_DIGEST)
        for name, rows in (('consumed_sequences', intake.consumed), ('evidence_watermarks', intake.watermarks)):
            require(rows == ((composer, body['sequence']),) and key not in observed[name], D.REFUSED_REPLAY,
                'first block fold must preserve its exact original composer/sequence')
            observed[name][key] = rows[0][1]
    prior = vector(HEAD.decode(parent)['consumed_vector'])
    result = {}
    for name, rows in observed.items():
        require(set(rows) == expected and len(set(rows.values())) == 1, D.REFUSED_DIGEST)
        sequence, = set(rows.values())
        require(prior.get(subject[0], -1) < sequence, D.REFUSED_REPLAY)
        values = dict(prior)
        values[subject[0]] = sequence
        result[name] = cbor.encode([dict(stream_id=p, seq=n) for p, n in sorted(values.items())])
    boundary()
    return result
