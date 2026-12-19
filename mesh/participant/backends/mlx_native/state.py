"""Receiver-pinned state using fleet_formats' existing exact typed grammar.

The local checkpoint is not an owner BlockInstallState, signature, or READY
receipt. All twelve warm components remain explicit. No optimizer is invented
when loading a common initializer; its owner must supply the warm/fresh recipe
state and pin its complete layout first.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
import struct

from mesh.runtime.fleet_formats.adapters import (
    COMPONENTS, ExpertIdentity, bind_initializer, pack_pair8, require_layout,
)
from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, pack, unpack, require, require_spec
from mesh.wire import ids


@dataclass(frozen=True)
class ExpertLayout:
    identity: ExpertIdentity
    checksum: str
    up: str
    down: str
    scales: str
    up_a: str
    up_b: str
    down_a: str
    down_b: str
    carry: str

    @property
    def key(self):
        return self.identity.layer, self.identity.expert

    @property
    def factors(self):
        return self.up_a, self.up_b, self.down_a, self.down_b


@dataclass(frozen=True)
class BackendSchema:
    """Trusted local configuration, supplied independently of incoming bytes.

    authority binds the caller's accepted run/checkpoint/recipe and versions.
    Native names map to tensor names in `parameters`; experts use explicit
    layer/expert identity, logical codes, scales and original A/B orientation.
    checksum(layout,codes,scales,carry,*,scale_version) binds the CURRENT FRS
    checksum implementation, including a prebound FRS3 scale_rows when needed.
    pair8_pack binds the existing codec. Neither callable comes from a packet.
    """
    authority: bytes
    config: dict
    specs: dict[str, TensorSpec]
    parameters: dict[str, str]
    experts: tuple[ExpertLayout, ...]
    warm_layout: dict
    pair8_pack: object
    checksum: object

    def __post_init__(self):
        require(type(self.authority) is bytes and bool(self.authority), 'accepted authority binding required')
        require(type(self.config) is dict and type(self.specs) is dict and bool(self.specs), 'pinned model schema required')
        require(all(type(k) is str and type(s) is TensorSpec and k == s.name for k, s in self.specs.items()),
                'named tensor specifications required')
        require(type(self.parameters) is dict and set(self.parameters.values()) <= set(self.specs), 'parameter map differs')
        require(len(set(self.parameters.values())) == len(self.parameters), 'aliased parameter mapping')
        require(type(self.experts) is tuple and len({e.key for e in self.experts}) == len(self.experts),
                'duplicate expert identity')
        require(set(self.warm_layout) == set(COMPONENTS), 'all twelve warm components required')
        require(callable(self.pair8_pack) and callable(self.checksum), 'existing codec/checksum bindings required')
        for e in self.experts:
            require(type(e) is ExpertLayout and type(e.identity) is ExpertIdentity and ids.is_hex64(e.checksum),
                    'per-expert authority required')
            names = (e.up, e.down, e.scales, *e.factors, e.carry)
            require(len(set(names)) == len(names) and set(names) <= set(self.specs), 'expert tensor inventory differs')
            up, down, scales, a, b, c, d, carry = [self.specs[n] for n in names]
            require(up.dtype == down.dtype == 'int8' and len(up.shape) == len(down.shape) == 2,
                    'logical ternary [output,input] projections required')
            hidden, width = up.shape
            rank = a.shape[0] if len(a.shape) == 2 else 0
            require(hidden > 0 and width > 0 and rank > 0 and down.shape == (width, hidden) and
                    scales.dtype == 'float32' and scales.shape == (2,) and
                    all(s.dtype == 'float32' for s in (a, b, c, d)) and
                    (a.shape, b.shape, c.shape, d.shape) ==
                    ((rank, width), (hidden, rank), (rank, hidden), (width, rank)),
                    'expert/factor shapes differ from original orientation')
            require(up.axes == down.axes == ('output', 'input') and scales.axes == ('projection',) and
                    a.axes == c.axes == ('rank', 'input') and b.axes == d.axes == ('output', 'rank'),
                    'expert/factor axes differ')
            require(carry.dtype == 'float32', 'explicit FP32 carry required')
        for name in ('config', 'specs', 'parameters', 'warm_layout'):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))


@dataclass(frozen=True)
class LearnerState:
    tensors: dict[str, TensorBytes]
    warm: dict
    steps: int = 0
    productive_tokens: int = 0
    input_tokens: int = 0

    def to_bytes(self, schema):
        return pack(dict(authority=schema.authority, config=schema.config,
            specs={n: (s.dtype, s.shape, s.axes) for n, s in schema.specs.items()},
            experts=[(e.identity.__dict__, e.checksum) for e in schema.experts],
            parameters=schema.parameters, tensors=self.tensors, warm=self.warm,
            steps=self.steps, productive_tokens=self.productive_tokens, input_tokens=self.input_tokens))

    @classmethod
    def from_bytes(cls, raw, schema, *, expected_digest):
        require(type(raw) is bytes and type(expected_digest) is bytes and len(expected_digest) == 32
                and ids.sha256(raw) == expected_digest, 'checkpoint digest differs')
        row = unpack(raw)
        require(type(row) is dict and set(row) == {'authority', 'config', 'specs', 'experts', 'parameters',
                'tensors', 'warm', 'steps', 'productive_tokens', 'input_tokens'}, 'complete checkpoint required')
        state = cls(**{k: row[k] for k in ('tensors', 'warm', 'steps', 'productive_tokens', 'input_tokens')})
        state.validate(schema)
        require(state.to_bytes(schema) == raw, 'checkpoint run/recipe/specs/versions differ')
        return state

    def validate(self, schema, *, verify_experts=True):
        require(type(self.tensors) is dict and set(self.tensors) == set(schema.specs), 'tensor inventory differs')
        for name, tensor in self.tensors.items():
            require(type(tensor) is TensorBytes, 'immutable raw tensor required')
            spec = schema.specs[name]
            require_spec(TensorSpec(name, tensor.dtype, tensor.shape, spec.axes), spec)
        require_layout(self.warm, schema.warm_layout)
        require(all(type(v) is int and v >= 0 for v in
                (self.steps, self.productive_tokens, self.input_tokens)) and
                self.productive_tokens <= self.input_tokens, 'invalid learner counters')
        if verify_experts:
            for e in schema.experts:
                codes = self.tensors[e.up].data + self.tensors[e.down].data
                pack_pair8(self.tensors[e.up].data, pack=schema.pair8_pack)
                pack_pair8(self.tensors[e.down].data, pack=schema.pair8_pack)
                scales, carry = self.tensors[e.scales], self.tensors[e.carry]
                require(all(math.isfinite(x[0]) and x[0] > 0 for x in struct.iter_unpack('<f', scales.data)),
                        'finite positive authoritative scales required')
                require(all(math.isfinite(x[0]) for x in struct.iter_unpack('<f', carry.data)), 'nonfinite carry')
                bind_initializer(e.identity, expected_identity=e.identity, codes=codes,
                    scales=scales, carry=carry,
                    checksum=lambda c, s, r, **kw: schema.checksum(e, c, s, r, **kw),
                    expected_checksum=e.checksum)

    def snapshot(self):
        return deepcopy(self)


@dataclass(frozen=True)
class ExpertCapture:
    identity: ExpertIdentity
    checksum: str
    specs: dict
    codes: dict
    pair8: dict
    scales: TensorBytes
    factors: dict
    carry: TensorBytes


def capture_experts(state, schema):
    """Numerical inputs to the CURRENT contribution codec; no custom wire codec."""
    state.validate(schema)
    return tuple(ExpertCapture(e.identity, e.checksum,
        {n: schema.specs[n] for n in (e.up, e.down, e.scales, *e.factors, e.carry)},
        {n: state.tensors[n] for n in (e.up, e.down)},
        {n: pack_pair8(state.tensors[n].data, pack=schema.pair8_pack) for n in (e.up, e.down)},
        state.tensors[e.scales], {n: state.tensors[n] for n in e.factors}, state.tensors[e.carry])
        for e in schema.experts)
