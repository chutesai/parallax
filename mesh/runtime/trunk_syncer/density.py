"""Density is a committed capture policy, independent of optimizer epochs.

A record advertises the policy for offers based on that record's version.
Captures pin it; retries never consult mutable configuration. Genesis uses the
launch manifest's explicit density. Policy changes do not reset outer momentum.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class DensityPolicy:
    epoch: int
    effective_version: int
    rda: float
    avg: float

    def __post_init__(self):
        for key in ('epoch', 'effective_version'):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value or not 0 <= value < 2**53:
                raise ValueError(f'invalid density policy {key}')
            object.__setattr__(self, key, int(value))
        for key in ('rda', 'avg'):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'invalid density policy {key}')

    def to_dict(self):
        return asdict(self)

    def stats(self):
        return {f'density_policy.{key}': float(value) for key, value in asdict(self).items()}

    @classmethod
    def from_stats(cls, stats: Mapping, *, version: int):
        if 'density_policy.epoch' not in stats:
            return None
        policy = cls(**{k: stats[f'density_policy.{k}'] for k in cls.__dataclass_fields__})
        if policy.effective_version > version:
            raise ValueError('density policy is not effective for this version')
        return policy

    def matches_frame(self, cls: str, data: bytes, *, dense_indices=()) -> bool:
        """Check the actual top-k geometry, including padding and dense mode."""
        from mesh.runtime.backbone import csrda_wire as wire
        frame = wire.decode_contribution(data)
        density = getattr(self, cls)
        # Indices come from the home's authenticated class layout, never from
        # sender-supplied names. Some small avg tensors require full support
        # independently of the sparse schedule for the rest of that class.
        dense_indices = frozenset(dense_indices)
        if any(i < 0 or i >= len(frame.keys) for i in dense_indices):
            return False
        for i, key in enumerate(frame.keys):
            key_density = 1.0 if i in dense_indices else density
            k = min(frame.block_size, max(1, math.ceil(frame.block_size * key_density)))
            if bool(key.fresh.sparse) != (key_density < 1.0) or int(key.fresh.k) != k:
                return False
        return True


class DensityControl:
    """Per-fragment active/pending state, serialized with home checkpoints."""

    def __init__(self, initial: DensityPolicy, state: Mapping | None = None):
        state = state or {}
        self.active = DensityPolicy(**state['active']) if state.get('active') else initial
        self.pending = DensityPolicy(**state['pending']) if state.get('pending') else None

    def stage(self, *, rda: float, avg: float | None, effective_version: int):
        previous = self.pending or self.active
        avg = previous.avg if avg is None else avg
        # File reloads and repeated API requests are idempotent.
        if rda == previous.rda and avg == previous.avg:
            return previous
        self.pending = DensityPolicy(previous.epoch + 1, effective_version, rda, avg)
        return self.pending

    def for_record(self, version: int):
        if self.pending and self.pending.effective_version <= version:
            return self.pending
        return self.active

    def committed(self, policy: DensityPolicy):
        if policy.epoch < self.active.epoch:
            raise ValueError('density policy epoch regressed')
        if policy.epoch == self.active.epoch and policy != self.active:
            raise ValueError('density policy epoch fork')
        self.active = policy
        if self.pending and self.pending.epoch <= policy.epoch:
            self.pending = None

    def to_dict(self):
        return {'active': self.active.to_dict(),
                'pending': self.pending.to_dict() if self.pending else None}


class RuntimeDensityLatch:
    """Trainer-side runtime_controls ``density`` entry -> committed density,
    boundary-only (mesh/runtime/runtime_controls.py).

    ``offer`` records the operator's request (or None on clear) whenever the
    trainer installs a document; nothing changes until ``at_step`` is called
    with ``boundary=True`` (the sealed fragment schedule's trunk boundary),
    where the request becomes the ACTIVE policy for the captures from that
    boundary on.  A capture pins the value ``density()`` returned when it was
    built, so an in-flight capture keeps its density whatever is offered
    later.  ``density(sealed)`` is the sealed schedule value while no
    request is active (defaults byte-identical).
    """

    def __init__(self):
        self.request: dict | None = None    # {sequence, rda, avg} or None (sealed)
        self.active: dict | None = None
        self.request_dirty = False          # a request/clear not yet committed at a boundary

    @staticmethod
    def _spec(spec: Mapping | None) -> dict | None:
        if spec is None:
            return None
        rda = float(spec['rda'])
        if not math.isfinite(rda) or not 0 < rda <= 1:
            raise ValueError(f'invalid runtime density rda {spec.get("rda")!r}')
        avg = spec.get('avg')
        if avg is not None:
            avg = float(avg)
            if not math.isfinite(avg) or not 0 < avg <= 1:
                raise ValueError(f'invalid runtime density avg {spec.get("avg")!r}')
        return {'sequence': int(spec.get('sequence', 0) or 0), 'rda': rda, 'avg': avg}

    @staticmethod
    def _same(a: dict | None, b: dict | None) -> bool:
        """Policies compare by VALUE (rda, avg): a re-pushed document with a
        new sequence and the same density is not a change."""
        if a is None or b is None:
            return a is b
        return a['rda'] == b['rda'] and a.get('avg') == b.get('avg')

    def offer(self, spec: Mapping | None) -> None:
        """A new request (dict with rda/avg/sequence) or None = the entry
        cleared/expired (back to the sealed schedule at the next boundary)."""
        request = self._spec(spec)
        self.request = request
        self.request_dirty = not self._same(request, self.active)

    def at_step(self, *, boundary: bool) -> dict | None:
        """Called once per completed step BEFORE that step's capture.  Returns
        the newly committed policy ({rda, avg, sequence} or {} for a return
        to the sealed schedule) when a boundary committed a change, else
        None.  Never commits off a boundary."""
        if not boundary or not self.request_dirty:
            return None
        self.request_dirty = False
        if self._same(self.request, self.active):
            return None
        self.active = None if self.request is None else dict(self.request)
        return {} if self.active is None else dict(self.active)

    def density(self, sealed: float) -> float:
        return float(sealed) if self.active is None else float(self.active['rda'])

    def avg(self, sealed: float | None) -> float | None:
        if self.active is None or self.active.get('avg') is None:
            return sealed
        return float(self.active['avg'])
