"""Byte identities for evidence. No numerical or cross-class fold equivalence."""

from dataclasses import dataclass

from mesh.wire import cbor, ids

from .adapters import COMPONENTS
from .consumer import PreparedInstall
from .tensors import TensorBytes, pack, require


@dataclass(frozen=True, init=False)
class CompleteStateIdentity:
    owner_state: bytes
    moments: bytes
    router: bytes
    intake: bytes
    geometry: bytes
    components: tuple[tuple[str, bytes], ...]
    ranks: tuple[bytes, ...]

    def __init__(self, prepared):
        # Accept measured complete state, never a caller's collection of hashes.
        require(type(prepared) is PreparedInstall, 'complete receiver preflight receipt required')
        require(len(prepared.components) == len(COMPONENTS), 'full state inventory required')
        require(cbor._profile_equal(dict(block=prepared.block, components=list(prepared.components)), prepared.raw),
                'prepared state snapshot differs from components')
        parts = dict(zip(COMPONENTS, prepared.components, strict=True))

        def group(names):
            return cbor.encoded_sha256([dict(name=n, bytes=parts[n]) for n in names])

        fields = dict(owner_state=ids.sha256(prepared.raw),
            moments=group(('optimizer_moments', 'optimizer_steps', 'adapter_optimizer', 'outer_momentum')),
            router=ids.sha256(parts['router_balancing']),
            intake=group(('evidence_watermarks', 'consumed_sequences', 'publication_lineage')),
            geometry=ids.sha256(cbor.encode(dict(slots=[list(s) for s in prepared.geometry.slots],
                rank_count=prepared.geometry.rank_count, block=prepared.block))),
            components=tuple((n, ids.sha256(parts[n])) for n in COMPONENTS), ranks=prepared.rank_digests)
        for name, value in fields.items():
            object.__setattr__(self, name, value)


    @classmethod
    def _from_verified_fields(cls, *, owner_state, moments, router, intake, geometry, components, ranks):
        obj = object.__new__(cls)
        for name, value in dict(
            owner_state=owner_state,
            moments=moments,
            router=router,
            intake=intake,
            geometry=geometry,
            components=tuple((str(n), bytes(d)) for n, d in components),
            ranks=tuple(bytes(r) for r in ranks),
        ).items():
            object.__setattr__(obj, name, value)
        return obj


def complete_state_identity(prepared) -> CompleteStateIdentity:
    verified = getattr(prepared, '_verified_identity', None)
    if type(prepared) is PreparedInstall and type(verified) is CompleteStateIdentity:
        return verified
    return CompleteStateIdentity(prepared)


def tensor_identity(kind, *, tensor=None, complete_state=None) -> bytes:
    """HW-FORMATS-EVIDENCE: measured inputs are mandatory, never global defaults.

    raw hashes the exact LE tensor payload; canonical hashes its existing typed
    CBOR descriptor+payload. Canonicalization is encoding only, not recomputation
    or float normalization. Full-state kinds require CompleteStateIdentity.
    """
    if kind in ('raw', 'canonical'):
        require(type(tensor) is TensorBytes and complete_state is None, 'exact tensor bytes required')
        return ids.sha256(tensor.data if kind == 'raw' else pack(tensor))
    require(kind in ('owner_state', 'moments', 'router', 'intake'), 'unknown byte identity kind')
    require(type(complete_state) is CompleteStateIdentity and tensor is None,
            'typed complete-state identity required; masters-only evidence refused')
    return getattr(complete_state, kind)
