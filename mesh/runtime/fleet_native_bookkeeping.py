"""Signed compact warm references backed by the actual MLX owner and RNG.

This is a trusted local producer over received physical state. It signs no
work, invents no owner vector and does not infer an E head from G counters.
The accepted export must explicitly select this format and bind the complete
initial reference tree. Legacy finite bookkeeping tables remain unchanged.
"""
from copy import deepcopy
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


KIND = 'native-mlx-physical-warm-refs-v1'
KIND_LEARNER = 'native-mlx-learner-warm-refs-v1'
MAX_WARM_BYTES = 1 << 20
FIELDS = frozenset(('outer_momentum', 'fold_cadence', 'restart_book',
                    'publication_lineage', 'consumed_sequences', 'evidence_watermarks'))


def _physical(session, *, include_window=False):
    """Bounded metadata only; dense owner tensors stay on their real device.

    Checkpoint records already include every `owner/` leaf referenced here.
    Readback and exact install retain the original full owner components. Warm
    metadata never substitutes a hash or reference for a physical install.
    """
    from mesh.participant.backends.mlx_native.session import ResidentSession
    from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
    require(type(session) is ResidentSession and type(getattr(session, 'owner', None)) is MLXBlockOwner and
            session.owner.session is session, D.RETRY_UNAVAILABLE, 'actual complete MLX owner required')
    owner = session.owner
    if include_window and session.window.microsteps:
        owner.check_readback(owner.block)
        require(0 < session.window.microsteps < session.window.count, D.REFUSED_PREDECESSOR)
        owner.validate_window(session.window)
    else:
        owner._check(owner.block)
    names = set(owner._leaves) | set(owner._live)
    def references(value):
        if type(value) is tuple and len(value) == 4 and value[0] == 'mlx-owner-leaf-v1':
            require(value[1] in names, D.REFUSED_DIGEST)
            return ('native-array-ref-v1', 'owner/'+value[1], value[2], value[3])
        if type(value) is dict:return {k:references(v) for k,v in value.items()}
        if type(value) in (list,tuple):return type(value)(references(v) for v in value)
        return deepcopy(value)
    globals_ = owner._globals
    require(globals_['consumed_sequences'] == globals_['evidence_watermarks'] and
            all(type(globals_[k]) is bytes for k in ('publication_lineage', 'consumed_sequences',
                                                   'evidence_watermarks')), D.REFUSED_DIGEST)
    from mesh.participant.backends.mlx_native.rng import capture
    rng = capture(session._rng)
    value = dict(outer_momentum={k:references(v['outer_momentum']) for k,v in owner._tree.items()},
        fold_cadence={k:references(v['fold_cadence']) for k,v in owner._tree.items()},
        restart_book=dict(rng=rng, owner={k:references(v['restart_book']) for k,v in owner._tree.items()}),
        **{k:globals_[k] for k in ('publication_lineage', 'consumed_sequences', 'evidence_watermarks')})
    require(len(pack(value)) <= MAX_WARM_BYTES, D.REFUSED_LIMIT,
            'native warm reference metadata exceeds its bounded format')
    return value


def physical(session, *, include_window=False):
    value = _physical(session, include_window=include_window)
    # Keep the independent actual live-generator check. Only a separate
    # restore candidate uses its received local key before publication.
    require(value['restart_book']['rng'] == session.read_rng(),D.REFUSED_DIGEST,
            'live MLX RNG differs from its committed session key')
    return value


@dataclass(frozen=True)
class _WarmInstall:
    producer: object
    previous: object
    previous_export: object
    session: object
    export: object

    def check(self):
        p = self.producer
        require(p.session is self.previous and p.export is self.previous_export and
            p.session_source() is self.previous,D.REFUSED_PREDECESSOR)

    def apply(self):
        # The participant owns the safe-point lock and calls check BEFORE
        # publishing the candidate RNG. These two assignments cannot refuse
        # halfway through the participant's already validated reference swap.
        self.producer.session,self.producer.export = self.session,self.export


def descriptor(session):
    """Authoring helper over real accepted state; caller still needs signatures.

    Use the returned warm values in the original CanonicalExport BEFORE its
    independent digest/signing ceremony. This helper never edits an export or
    supplies a new master, moment, owner vector, lineage or RNG state.
    """
    value = physical(session)
    return dict(v=1, kind=KIND, binding=S.binding_of(session.owner.run), block=session.owner.block,
                initial_digest=ids.sha256(pack(value))), value


class MLXPhysicalBookkeeping:
    def __init__(self, source, *, run, export):
        require(type(source) is dict and set(source) == {'v', 'kind', 'binding', 'block', 'initial_digest'} and
                type(source['v']) is int and source['v'] == 1 and source['kind'] == KIND and
                source['binding'] == S.binding_of(run) and type(source['block']) is int and
                0 <= source['block'] < 128 and type(source['initial_digest']) is bytes and
                len(source['initial_digest']) == 32, D.REFUSED_BINDING)
        require(all(k in export.warm for k in FIELDS) and ids.sha256(pack(
            {k:export.warm[k] for k in FIELDS})) == source['initial_digest'], D.REFUSED_DIGEST,
            'accepted warm reference inventory differs from its signed descriptor')
        self.source, self.export, self.run = deepcopy(source), export, S.RUN_OBJECTS.encode(run)
        self.session = self.provider = None
        self.session_source = None

    def bind(self, session, provider, *, session_source):
        require(self.session is None and self.provider is None and callable(session_source), D.REFUSED_STATE)
        require(session_source() is session, D.REFUSED_BINDING)
        require(S.RUN_OBJECTS.encode(session.owner.run) == self.run and
                session.owner.block == self.source['block'] and session.authority == self.export.authority and
                session.counters == self.export.counters, D.REFUSED_BINDING)
        actual = physical(session)
        require(ids.sha256(pack(actual)) == self.source['initial_digest'] and
                actual == {k:self.export.warm[k] for k in FIELDS}, D.REFUSED_DIGEST,
                'actual initial owner/RNG differs from accepted physical warm references')
        self.session, self.provider = session, provider
        self.session_source = session_source

    def __call__(self, provider, counters):
        require(self.session is not None and self.session_source() is self.session and provider is self.provider and
                counters == self.session.counters and self.session.authority == self.export.authority and
                S.RUN_OBJECTS.encode(self.session.owner.run) == self.run and
                self.session.owner.block == self.source['block'], D.REFUSED_BINDING)
        value = physical(self.session, include_window=True)
        # The digest covers actual local observations bound above to the
        # accepted producer, rather than a hash supplied beside network data.
        return value, ids.sha256(pack(value))

    def prepare_install(self, session, export):
        """Bind an independently accepted full restore without touching live state.

        The received checkpoint has already passed exact complete readback.
        Its candidate key is compared with that accepted export here; the host
        publishes it only inside its original final permission/cancel guard.
        """
        from mesh.participant.backends.mlx_model import CanonicalExport
        from mesh.participant.backends.mlx_native.session import ResidentSession
        from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
        require(type(export) is type(self.export) is CanonicalExport and self.session is not None
            and self.session_source() is self.session and type(session) is ResidentSession
            and type(getattr(session,'owner',None)) is MLXBlockOwner,D.REFUSED_BINDING)
        export.validate()
        require(export.recipe_id == self.export.recipe_id and
            S.RUN_OBJECTS.encode(session.owner.run) == self.run and
            session.owner.block == self.source['block'] and session.authority == export.authority and
            session.counters == export.counters and session.warm == export.warm,D.REFUSED_BINDING)
        physical(self.session)  # The original current source must remain usable.
        # The staged checkpoint can contain an exact in-flight gradient window.
        # Verify its routed owner gradients before publishing any live reference.
        actual = _physical(session, include_window=True)
        require(actual == {k:export.warm[k] for k in FIELDS},D.REFUSED_DIGEST,
                'restored physical warm references differ from the independent accepted export')
        return _WarmInstall(self,self.session,self.export,session,export)


class MLXLearnerBookkeeping:
    """Compact live RNG and warm-reference bookkeeping for a signed reserved non-owner MLX learner."""
    def __init__(self, source, *, run, export):
        require(type(source) is dict and set(source) == {'v', 'kind', 'binding', 'initial_digest'} and
                type(source['v']) is int and source['v'] == 1 and source['kind'] == KIND_LEARNER and
                source['binding'] == S.binding_of(run) and type(source['initial_digest']) is bytes and
                len(source['initial_digest']) == 32, D.REFUSED_BINDING)
        require(all(k in export.warm for k in FIELDS) and ids.sha256(pack(
            {k: export.warm[k] for k in FIELDS})) == source['initial_digest'], D.REFUSED_DIGEST,
            'accepted learner warm reference inventory differs from its signed descriptor')
        self.source, self.export, self.run = deepcopy(source), export, S.RUN_OBJECTS.encode(run)
        self._static = {
            k: deepcopy(export.warm[k])
            for k in ('outer_momentum', 'fold_cadence', 'publication_lineage', 'consumed_sequences', 'evidence_watermarks')
        }
        require(
            self._static['outer_momentum'] == {} and self._static['fold_cadence'] == {}
            and self._static['consumed_sequences'] == self._static['evidence_watermarks']
            and all(type(self._static[k]) is bytes for k in ('publication_lineage', 'consumed_sequences', 'evidence_watermarks')),
            D.REFUSED_BINDING,
        )
        self.session = self.provider = None
        self.session_source = None

    def _current_value(self, session):
        require(getattr(session, 'owner', None) is None, D.REFUSED_STATE,
                'non-owner learner bookkeeping cannot bind an active owner share')
        rng = session.read_rng()
        require(type(rng) is bytes and bool(rng), D.REFUSED_DIGEST, 'live MLX RNG missing')
        value = dict(
            outer_momentum={},
            fold_cadence={},
            restart_book=dict(rng=rng, owner={}),
            publication_lineage=self._static['publication_lineage'],
            consumed_sequences=self._static['consumed_sequences'],
            evidence_watermarks=self._static['evidence_watermarks'],
        )
        require(len(pack(value)) <= MAX_WARM_BYTES, D.REFUSED_LIMIT)
        return value

    def bind(self, session, provider, *, session_source):
        require(self.session is None and self.provider is None and callable(session_source), D.REFUSED_STATE)
        require(session_source() is session, D.REFUSED_BINDING)
        require(session.authority == self.export.authority and session.counters == self.export.counters,
                D.REFUSED_BINDING)
        actual = self._current_value(session)
        require(ids.sha256(pack(actual)) == self.source['initial_digest'] and
                actual == {k: self.export.warm[k] for k in FIELDS}, D.REFUSED_DIGEST,
                'actual initial learner RNG differs from accepted warm references')
        self.session, self.provider = session, provider
        self.session_source = session_source

    def __call__(self, provider, counters):
        require(self.session is not None and self.session_source() is self.session and provider is self.provider and
                counters == self.session.counters and self.session.authority == self.export.authority,
                D.REFUSED_BINDING)
        value = self._current_value(self.session)
        return value, ids.sha256(pack(value))
