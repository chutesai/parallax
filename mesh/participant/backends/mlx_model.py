"""Device-free bindings for the frozen native learner.

These are local, trusted supervisor callbacks, not fleet wire records. A
received checkpoint or its adjacent hash cannot construct an accepted export.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from mesh.runtime.fleet_formats.adapters import COMPONENTS, ExpertIdentity
from mesh.runtime.fleet_formats.tensors import pack, require
from mesh.wire import ids

from .mlx_native import frozen
from .mlx_native.optimizer import recipe_id, validate_recipe


DOCUMENT_RULE = 'member-bound-context;pooled-router;productive-weighted-ce-msa-v1'


def export_descriptor(*, authority, recipe, identities, checksums, warm, counters, document_rule,
                      accumulation=1, shape=frozen.SHAPE, optimized_recipe=False, ordered_reductions=False):
    """Producer helper; computing a digest does not authenticate this descriptor."""
    require(type(optimized_recipe) is bool, 'boolean optimized_recipe required')
    require(type(ordered_reductions) is bool, 'boolean ordered_reductions required')
    require(not ordered_reductions or optimized_recipe, 'ordered_reductions requires optimized_recipe=True')
    valid_shapes = frozen.OPTIMIZED_SHAPES if optimized_recipe else (frozen.SHAPE,)
    require(type(shape) is str and shape in valid_shapes, f'unsupported MLX export shape: {shape!r}')
    cfg = frozen.config(shape)
    row = dict(version=1, authority=authority, shape=shape,
        specs={n: (s.dtype, s.shape, s.axes) for n, s in frozen.parameter_specs(cfg).items()},
        recipe=recipe, identities={k: v.__dict__ for k, v in identities.items()},
        checksums=checksums, warm=warm, counters=counters, document_rule=document_rule, accumulation=accumulation)
    if optimized_recipe:
        row['optimized_recipe'] = True
    if ordered_reductions:
        row['ordered_reductions'] = True
    return row


@dataclass(frozen=True)
class CanonicalExport:
    """Complete accepted initialization, including warm optimizer and RNG.

    ``expected_digest`` is supplied independently by the authenticated
    supervisor. ``authority`` binds the accepted run/cut/initializer/recipe.
    Readers must serve content-verified canonical bytes; from_canonical also
    verifies all experts against the separately pinned identities/checksums.
    No initializer, moment precision, schedule or sync defaults exist here.
    """

    authority: bytes
    recipe: dict
    identities: dict
    checksums: dict
    warm: dict
    counters: dict
    document_rule: str
    expected_digest: bytes
    read_tensor: object
    read_expert: object
    read_optimizer: object
    accumulation: int = 1
    shape: str = frozen.SHAPE
    optimized_recipe: bool = False
    ordered_reductions: bool = False

    @property
    def shape_id(self):
        return self.shape

    @property
    def shape_config(self):
        return frozen.config(self.shape)

    def descriptor(self):
        return export_descriptor(**{n: getattr(self, n) for n in (
            'authority', 'recipe', 'identities', 'checksums', 'warm', 'counters',
            'document_rule', 'accumulation', 'shape', 'optimized_recipe', 'ordered_reductions')})

    def __post_init__(self):
        for name in ('recipe', 'identities', 'checksums', 'warm', 'counters'):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        self.validate()

    def validate(self):
        require(type(self.authority) is bytes and bool(self.authority), 'accepted initializer authority missing')
        require(type(self.accumulation) is int and self.accumulation > 0, 'accepted class accumulation required')
        require(type(self.optimized_recipe) is bool, 'boolean optimized_recipe required')
        require(type(self.ordered_reductions) is bool, 'boolean ordered_reductions required')
        require(not self.ordered_reductions or self.optimized_recipe,
                'ordered_reductions requires optimized_recipe=True')
        valid_shapes = frozen.OPTIMIZED_SHAPES if self.optimized_recipe else (frozen.SHAPE,)
        require(type(self.shape) is str and self.shape in valid_shapes,
                f'unsupported MLX export shape: {self.shape!r}')
        cfg = frozen.config(self.shape)
        specs = frozen.parameter_specs(cfg)
        validate_recipe(self.recipe, specs)
        n_experts = int(cfg['n_routed_experts'])
        slots = {(i, e) for i, k in enumerate(cfg['hybrid_override_pattern']) if k == 'E' for e in range(n_experts)}
        require(set(self.identities) == set(self.checksums) == slots, 'complete frozen expert authority required')
        require(all(type(v) is ExpertIdentity and (v.layer, v.expert) == k
                    for k, v in self.identities.items()), 'expert identity/axes differ')
        require(len({(v.run_genesis_id, v.run_id, v.lineage_id) for v in self.identities.values()}) == 1,
                'mixed expert run lineage')
        require(all(ids.is_hex64(v) for v in self.checksums.values()), 'expert content checksums required')
        require(set(self.warm) == set(COMPONENTS), 'complete warm state required')
        require(type(self.warm['restart_book']) is dict and 'rng' in self.warm['restart_book'],
                'explicit warm RNG/restart state required')
        require(type(self.warm['evidence_watermarks']) is bytes and
                self.warm['evidence_watermarks'] == self.warm['consumed_sequences'],
                'independent intake/consumed bytes differ')
        require(type(self.warm['publication_lineage']) is bytes and bool(self.warm['publication_lineage']),
                'publication lineage missing')
        require(set(self.counters) == {'steps', 'productive_tokens', 'input_tokens'} and
                all(type(n) is int and n >= 0 for n in self.counters.values()) and
                self.counters['productive_tokens'] <= self.counters['input_tokens'], 'invalid warm counters')
        require(self.document_rule == DOCUMENT_RULE, 'accepted document/auxiliary recipe required')
        require(all(callable(v) for v in (self.read_tensor, self.read_expert, self.read_optimizer)),
                'authoritative tensor/expert/optimizer readers required')
        require(type(self.expected_digest) is bytes and len(self.expected_digest) == 32 and
                ids.sha256(pack(self.descriptor())) == self.expected_digest, 'accepted export digest differs')

    def construct(self, *, sr_run_seed=None):
        """The first native attach. Call only after mounts and grant permission."""
        self.validate()
        from .mlx_native.session import ResidentSession
        extra = {}
        if self.optimized_recipe:
            extra.update(
                config=self.shape_config,
                optimized_recipe=True,
                ordered_reductions=self.ordered_reductions,
                sr_run_seed=sr_run_seed,
            )
        elif self.shape != frozen.SHAPE:
            extra['config'] = self.shape_config
        return ResidentSession.from_canonical(authority=self.authority, recipe=deepcopy(self.recipe),
            read_tensor=self.read_tensor, read_expert=self.read_expert,
            identities=deepcopy(self.identities), checksums=deepcopy(self.checksums),
            read_optimizer=self.read_optimizer, warm=deepcopy(self.warm), counters=dict(self.counters),
            accumulation=self.accumulation, **extra)

    def rates(self, values):
        from .mlx_native.owner_optimizer import policy
        owner = policy(self.recipe['sync']) is not None
        require(type(values) is dict and set(values) == set(self.recipe['groups']) | ({'__owner__'} if owner else set()),
                'explicit scheduled rates required for every parameter')
        require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in values.values()),
                'invalid scheduled learning rate')
        return dict(values)

    @property
    def recipe_id(self):
        return recipe_id(self.recipe)


def export_recipe(*, groups, clip_norm, router_ema, sync, expected_digest, shape=frozen.SHAPE):
    """Map an accepted main export without importing research optimizer defaults.

    Groups have native names and main optimizer.py FIELDS, including original
    matrix units and moment formats. Unsupported main variants fail closed.
    """
    recipe = deepcopy(dict(version='main-mlx-v1', groups=groups, clip_norm=clip_norm,
        router_ema=router_ema, schedule='explicit-per-step', sync=sync))
    validate_recipe(recipe, frozen.parameter_specs(frozen.config(shape)))
    require(type(expected_digest) is bytes and ids.sha256(pack(recipe)) == expected_digest,
            'accepted main recipe digest differs')
    return recipe
