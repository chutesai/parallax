"""Staged main owner control-variate fold on native MLX arrays.

Admission and publication remain outside this numerical kernel. Callers must
pass only the original screened cohort and retain its original operation. No
result here is an E head, receipt, qualification, or permission to install.
The complete configuration and the FP32 Metal reduction are explicitly bound
by sync version 2; version 1 never gains fold authority by being loaded.
"""
from dataclasses import dataclass
from copy import deepcopy
import math

from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D
from .owner_optimizer import copied


KIND = 'main-mlx-owner-fold-v1'
EVIDENCE_KIND = 'main-mlx-owner-fold-v2'
ROUND_KIND = 'main-mlx-owner-fold-v3'
COLD_ROUND_KIND = 'main-mlx-owner-fold-v4'
ROUND_KINDS = (ROUND_KIND, COLD_ROUND_KIND)
COLD_ANCHORS = 'main-zero-b-first-round-v1'


def validate(value, config):
    from mesh.model.federated_relora import TERNARY_HYSTERESIS_MAX
    v2 = type(value) is dict and value.get('v') in (2, 3, 4)
    v3 = type(value) is dict and value.get('v') in (3, 4)
    v4 = type(value) is dict and value.get('v') == 4
    require(type(value) is dict and set(value) == {'v', 'kind', 'reduction_dtype',
        'quantizer', 'hysteresis', 'robust_merge', 'clip_multiplier', 'clip_min_clients'} |
        ({'membership_epoch', 'row_semantics'} if v2 else set()) |
        ({'ledger', 'lineage_versions'} if v3 else set()) | ({'cold_anchors'} if v4 else set()) and
        type(value['v']) is int and value['v'] in (1, 2, 3, 4) and
        value['kind'] == (COLD_ROUND_KIND if v4 else ROUND_KIND if v3 else EVIDENCE_KIND if v2 else KIND) and
        value['reduction_dtype'] == 'float32' and value['quantizer'] == 'main-pair8-cpu-v1' and
        type(value['hysteresis']) is float and math.isfinite(value['hysteresis']) and
        0 <= value['hysteresis'] <= TERNARY_HYSTERESIS_MAX and value['robust_merge'] in ('off', 'norm_clip') and
        type(value['clip_multiplier']) is float and math.isfinite(value['clip_multiplier']) and
        value['clip_multiplier'] > 0 and type(value['clip_min_clients']) is int and
        value['clip_min_clients'] > 0, D.REFUSED_POLICY)
    require(config['merge_rule'] == 'owner_full_control_variate' and config['persistent_heads'] and
        config['fleet_update_optimizer'] == 'linear' and config['canonical_carry_rank'] == 0 and
        config['restart_every_folds'] == config['restart_every_tokens'] == 0 and
        config['merge_weighting'] in ('uniform', 'assignment', 'sqrt_assignment'), D.REFUSED_POLICY,
        'native fold requires its supported complete signed main configuration')
    if v2:
        require(type(value['membership_epoch']) is int and 0 <= value['membership_epoch'] < (1 << 63) and
            value['row_semantics'] == 'absolute', D.REFUSED_POLICY)
    if v3:
        require(value['ledger'] == 'main-bridge-absolute-v1' and
            type(value['lineage_versions']) is int and 1 <= value['lineage_versions'] <= 4096 and
            config['fold_every_tokens'] == config['reanchor_tokens'] == 0, D.REFUSED_POLICY,
            'native round ledger requires its separately signed step cadence and retention')
    if v4:
        require(value['cold_anchors'] == COLD_ANCHORS and
            config['adapter_initialization'] == config['adapter_reseed'] == 'zero_b' and
            config['adapter_genesis_scope'] == 'composer' and config['adapter_box_sync'] is False,
            D.REFUSED_POLICY, 'cold owner anchors require the complete signed main zero_b genesis rule')
    return deepcopy(value)


def descriptor(*, hysteresis, robust_merge, clip_multiplier, clip_min_clients, membership_epoch=None,
               lineage_versions=None, cold_anchors=False):
    """Authoring bytes only. Bind these through the independent signed sync."""
    value = dict(v=1, kind=KIND, reduction_dtype='float32', quantizer='main-pair8-cpu-v1',
        hysteresis=hysteresis, robust_merge=robust_merge, clip_multiplier=clip_multiplier,
        clip_min_clients=clip_min_clients)
    if membership_epoch is not None:
        value.update(v=2, kind=EVIDENCE_KIND, membership_epoch=membership_epoch, row_semantics='absolute')
    if lineage_versions is not None:
        require(membership_epoch is not None, D.REFUSED_POLICY)
        value.update(v=3, kind=ROUND_KIND, ledger='main-bridge-absolute-v1', lineage_versions=lineage_versions)
    require(type(cold_anchors) is bool, D.REFUSED_POLICY)
    if cold_anchors:
        require(lineage_versions is not None, D.REFUSED_POLICY)
        value.update(v=4, kind=COLD_ROUND_KIND, cold_anchors=COLD_ANCHORS)
    return value


@dataclass(frozen=True)
class FoldRow:
    """One decoded original FHE row, keyed by its real composer slot.

    The original codec/admission producer owns signature, work, base, receipt,
    sequence, and terminal weight checks. Matrices here never authenticate
    themselves, and zero terminal weight must be excluded before entry.
    """
    composer: int
    factors: dict
    assignments: int
    sequence: int | None = None


def preflight_absolute(artifact, *, run_id, key, membership_epoch, base_version, checksum,
                       adapter_scaling, rank, width, hidden):
    """Validate the original FHE metadata and receiver axes before upload."""
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    require(type(artifact) is FederatedHeadEvidence, D.REFUSED_BINDING)
    m = artifact.manifest
    require((m.run_id, m.key, m.membership_epoch, m.base_version, m.base_checksum, m.adapter_scaling) ==
        (run_id, key, membership_epoch, base_version, checksum, adapter_scaling), D.REFUSED_PREDECESSOR)
    require(m.semantics == 'absolute' and not m.anchor_reset and not m.participants and
        m.retiring_epoch < 0 and not m.retiring_anchor, D.REFUSED_POLICY,
        'native fold requires ordinary absolute rows; original delta/reset/aggregate ledgers remain required')
    require(type(m.composer_id) is int and 0 <= m.composer_id < 128 and
        type(m.assignment_count) is int and 0 <= m.assignment_count < (1 << 63) and
        m.factor_width == 2 * rank * (width + hidden) and m.codec in ('bf16', 'hq4', 'i8'), D.REFUSED_BINDING)
    return m


def decode_absolute(artifact, **expected):
    """Main FHE sent decoder, after independent expected-base comparison.

    This is numerical preparation, never admission. The original E set
    consumer still verifies signatures, G work, replay, T2/T5 and receipts.
    Unsupported reference/reset/box semantics refuse before device upload.
    """
    m = preflight_absolute(artifact, **expected)
    from .codec import split_factor_row
    from .native import to_device
    # Promotion is exact: decoded BF16 values are representable in FP32. The
    # original immutable FHE bytes and sent reconstruction remain unchanged.
    values = split_factor_row(artifact.decode_factor_row(device='cpu').float(),
        **{name:expected[name] for name in ('rank', 'width', 'hidden')})
    return FoldRow(m.composer_id, {main: to_device(values[native]) for main, native in
        zip(('a_up', 'b_up', 'a_dn', 'b_dn'), ('up_A', 'up_B', 'dn_A', 'dn_B'), strict=True)},
        m.assignment_count, m.snapshot_sequence)


@dataclass(frozen=True)
class PreparedOwnerFold:
    """Local prospective rows, retained until the ORIGINAL E decision.

    This object is never a wire capability. It retains the physical source
    state and locally computed outputs; the canonical publisher must still
    bind its accepted cohort, clock, intake, lineage, replay/issuance ledgers
    and durable copies. Only
    a later independently accepted E/I source can authorize exact install.
    """
    source: object
    rows: dict
    policy_digest: bytes
    round: object = None
    artifact: object = None
    intake: object = None

    def numerical_state(self):
        from mesh.runtime.fleet_formats import adapters as A
        from mesh.runtime.promotion_adoption import BlockInstallState
        before = self.source
        slots = {k: self.rows.get(k, A.slot_values(before, *k)) for k in
                 {(l, e) for b, l, e in before.geometry.slots if b == before.block}}
        def global_(name):
            return next(raw for l, e, raw in before._rows(before.component(name)) if l is None)
        return A.create_block(geometry=before.geometry, block=before.block, slots=slots,
            router_balancing=V.unpack(global_('router_balancing')),
            publication_lineage=global_('publication_lineage'), consumed_vector=global_('consumed_sequences'),
            bookkeeping_vector=global_('evidence_watermarks'), state_type=BlockInstallState)

    def publication_state(self, *, stream_ids, original_vectors):
        """Bind the original independently observed intake to the full result.

        The trusted E producer supplies its AUTHENTICATED stream naming table
        and BOTH original bridge observations. Missing names or a disagreement
        refuses; no stream identity or external watermark is synthesized.
        This is a candidate, never an E decision or install authority.
        """
        import struct
        from mesh.runtime.fleet_formats import adapters as A
        from mesh.runtime.backbone.dyn_handlers.publication import vector
        from mesh.runtime.promotion_adoption import BlockInstallState, BLOCK_COMPONENTS
        from mesh.wire import cbor
        from .owner_round import EvidenceRound
        require(type(self.round) is EvidenceRound and self.artifact is not None and
            type(stream_ids) is dict and type(original_vectors) is dict and
            set(original_vectors) == {'consumed_sequences', 'evidence_watermarks'} and
            all(type(v) is bytes for v in original_vectors.values()), D.REFUSED_BINDING)
        state, entries = self.numerical_state(), []
        for b, l, e in state.geometry.slots:
            if b != state.block:continue
            bridge = A.slot_values(state, l, e)['restart_book']['bridge']
            require(type(bridge) is dict and '_consumed_evidence_sequences' in bridge, D.REFUSED_BINDING)
            consumed = bridge['_consumed_evidence_sequences']
            if consumed is None:continue
            require(type(consumed) is V.TensorBytes and consumed.dtype == 'int64' and
                consumed.shape == (128,), D.REFUSED_BINDING)
            for composer, sequence in enumerate(struct.unpack('<128q', consumed.data)):
                require(sequence >= -1, D.REFUSED_BINDING)
                if sequence < 0:continue
                key = l, e, composer
                require(key in stream_ids and type(stream_ids[key]) is str and stream_ids[key],
                    D.REFUSED_BINDING, 'authenticated original stream name missing')
                entries.append(dict(stream_id=stream_ids[key], seq=sequence))
        require(len({v['stream_id'] for v in entries}) == len(entries), D.REFUSED_DUPLICATE,
            'original stream table aliases distinct evidence slots')
        entries = cbor.sorted_iarray(entries, ('stream_id',))
        vector(entries)
        raw = cbor.encode(entries)
        require(original_vectors['consumed_sequences'] == original_vectors['evidence_watermarks'] == raw,
            D.REFUSED_DIGEST, 'independent original bridge intake differs from the proposed fold')
        components = {name:{None if l is None else (l,e):data for l,e,data in state._rows(state.component(name))}
            for name in BLOCK_COMPONENTS}
        for name in original_vectors:components[name][None] = original_vectors[name]
        return BlockInstallState.create(state.geometry, state.block, components)


class MainOwnerFold:
    def __init__(self, execution, *, xp):
        from .owner_optimizer import policy
        require(policy(V.pack(execution)) == execution and execution['v'] == 2,
                D.REFUSED_POLICY, 'a separately signed native fold policy is required')
        self.execution, self.config, self.xp = deepcopy(execution), execution['config'], xp
        self.policy = validate(execution['fold'], self.config)

    def _matrix(self, value, shape, *, factor=False):
        xp = self.xp
        dtypes = (xp.float32, getattr(xp, 'bfloat16', xp.float32)) if factor else (xp.float32,)
        require(value.shape == shape and value.dtype in dtypes and
            bool(xp.all(xp.isfinite(value))), D.REFUSED_BINDING)
        return value

    def stage(self, row, cohort, *, owner_composer, world_size=128, boundary=lambda _: None):
        """Compute new masters/anchors without changing any input reference.

        Products are expanded one projection at a time. The full replica is
        never expanded per contributor. Original warm anchors are mandatory;
        a missing per-composer reference is never replaced with fresh zeros.
        The main pair8 quantizer runs on received host bits, using its original
        implementation rather than a second codec. Matrix fold math is MLX.
        """
        from mesh.model.federated_relora import adapter_product_scale
        xp, c, p = self.xp, self.config, self.policy
        require(type(world_size) is int and world_size == 128 and type(owner_composer) is int and
            0 <= owner_composer < world_size and type(cohort) is tuple and 0 < len(cohort) <= world_size and
            all(type(v) is FoldRow and type(v.composer) is int and 0 <= v.composer < world_size and
                type(v.assignments) is int and 0 <= v.assignments < (1 << 63) for v in cohort), D.REFUSED_BINDING)
        require(tuple(v.composer for v in cohort) == tuple(sorted({v.composer for v in cohort})) and
            owner_composer in {v.composer for v in cohort}, D.REFUSED_CAPACITY,
            'the real owner row is required in its original screened cohort')
        require(row['optimizer_moments']['config'] == c and
            set(row['fp32_masters']) == {'up', 'down'}, D.REFUSED_POLICY)
        outer = row['outer_momentum']
        anchors = outer['owner_factor_anchors']
        if anchors is None and p['kind'] == COLD_ROUND_KIND:
            from .owner_cold import stage_anchors
            anchors = stage_anchors(row, config=c, policy=p, world_size=world_size, xp=xp,
                boundary=boundary)
        # Every warm path keeps its exact received reference bank. Only the
        # signed v4 cold branch above can materialize main's zero-product
        # first bank; v1/v2/v3 keep the original missing-reference refusal.
        require(anchors is not None and anchors.ndim == 2 and anchors.shape[0] == world_size and
            anchors.dtype in (xp.float32, getattr(xp, 'bfloat16', xp.float32)) and
            bool(xp.all(xp.isfinite(anchors))), D.REFUSED_STATE,
            'original complete owner factor-anchor bank required')
        rank = c['rank']
        shapes = ((rank, row['fp32_masters']['up'].shape[1]),
                  (row['fp32_masters']['up'].shape[0], rank),
                  (rank, row['fp32_masters']['down'].shape[1]),
                  (row['fp32_masters']['down'].shape[0], rank))
        names = ('a_up', 'b_up', 'a_dn', 'b_dn')
        lengths = [math.prod(s) for s in shapes]
        require(anchors.shape[1] == sum(lengths), D.REFUSED_BINDING)
        for item in cohort:
            require(type(item.factors) is dict and set(item.factors) == set(names), D.REFUSED_BINDING)
            for name, shape in zip(names, shapes, strict=True):self._matrix(item.factors[name], shape, factor=True)
        boundary('owner-fold-preflight')
        counts = [v.assignments for v in cohort]
        raw = ([1.] * len(cohort) if c['merge_weighting'] == 'uniform' else
               [math.sqrt(n) for n in counts] if c['merge_weighting'] == 'sqrt_assignment' else counts)
        total = sum(raw)
        weights = xp.array([n / total for n in raw] if total > 0 else
                           [1. / len(cohort)] * len(cohort), dtype=xp.float32)
        result = copied(row)
        result['fp32_masters'] = {}
        result['outer_momentum'] = copied(outer)
        momentum = outer['owner_outer_momentum']
        require(momentum is None or type(momentum) is tuple and len(momentum) == 2, D.REFUSED_BINDING)
        target = outer['pending_owner_full_targets']
        base_version = int(row['fold_cadence']['base_versions'].item())
        require(type(target) is tuple and len(target) == 2 and type(target[0]) is int and
            target[0] == base_version and type(target[1]) is tuple and len(target[1]) == 2 and
            type(outer['owner_master_anchors']) is tuple and len(outer['owner_master_anchors']) == 2,
            D.REFUSED_PREDECESSOR, 'original owner target and pre-window master anchor required')
        require(outer['fleet_muon_state'] is None, D.REFUSED_STATE,
                'a linear native fold cannot silently discard a received Muon buffer')
        next_momentum, next_anchors = [], []
        scale = adapter_product_scale(c['alpha'], rank, c['adapter_scaling'])
        owner_index = next(i for i, item in enumerate(cohort) if item.composer == owner_composer)
        for index, projection in enumerate(('up', 'down')):
            boundary('owner-fold-products:' + projection)
            matrix = row['fp32_masters'][projection]
            self._matrix(matrix, matrix.shape)
            self._matrix(target[1][index], matrix.shape)
            self._matrix(outer['owner_master_anchors'][index], matrix.shape)
            ai, bi = index * 2, index * 2 + 1
            offset = sum(lengths[:ai])
            def product(item):
                a0 = anchors[item.composer, offset:offset + lengths[ai]].reshape(shapes[ai]).astype(xp.float32)
                b0 = anchors[item.composer, offset + lengths[ai]:offset + lengths[ai] + lengths[bi]].reshape(shapes[bi]).astype(xp.float32)
                return (item.factors[names[bi]].astype(xp.float32) @
                    item.factors[names[ai]].astype(xp.float32) - b0 @ a0) * scale
            scales = [1.] * len(cohort)
            if p['robust_merge'] == 'norm_clip' and len(cohort) >= p['clip_min_clients']:
                norms = []
                for item in cohort:
                    boundary('owner-fold-clip:' + projection + ':' + str(item.composer))
                    value = product(item)
                    norms.append(float(xp.sqrt(xp.sum(value * value)).item()))
                # torch.median is the LOWER middle for even cohorts.
                limit = sorted(norms)[(len(norms) - 1) // 2] * p['clip_multiplier']
                if math.isfinite(limit) and limit > 0:
                    scales = [min(1., limit / max(n, 1e-12)) for n in norms]
            mean = xp.zeros_like(matrix)
            owner_product = None
            for index_in_cohort, item in enumerate(cohort):
                boundary('owner-fold-merge:' + projection + ':' + str(item.composer))
                value = product(item) * scales[index_in_cohort]
                mean = mean + value * weights[index_in_cohort]
                if index_in_cohort == owner_index:owner_product = value
            coefficient = c['owner_subtraction_coefficient']
            correction = ((mean - owner_product) * c['fleet_correction_scale']
                if coefficient is None else mean * c['fleet_correction_scale'] - owner_product * coefficient)
            if c['outer_momentum'] > 0:
                old = xp.zeros_like(matrix) if momentum is None else self._matrix(momentum[index], matrix.shape)
                correction = old * c['outer_momentum'] + correction
                next_momentum.append(correction)
            updated = target[1][index] + correction * c['outer_learning_rate']
            self._matrix(updated, matrix.shape)
            result['fp32_masters'][projection] = updated
            next_anchors.append(updated)
        # Main settles only the accepted rows. Missing composer references
        # remain byte-identical; use concatenate rather than mutating a view.
        by_composer = {v.composer: v for v in cohort}
        references = []
        for composer in range(world_size):
            item = by_composer.get(composer)
            references.append(anchors[composer:composer + 1] if item is None else xp.concatenate(
                tuple(item.factors[name].reshape(-1) for name in names)).astype(anchors.dtype)[None])
        result['outer_momentum'].update(owner_factor_anchors=xp.concatenate(references, axis=0),
            owner_master_anchors=tuple(next_anchors), pending_owner_full_targets=None,
            owner_outer_momentum=tuple(next_momentum) if next_momentum else momentum)
        boundary('owner-fold-staged')
        return result

    def quantize(self, row, *, capture):
        """Original main codec over the staged native master's exact readback."""
        import torch
        from mesh.model import federated_relora as main
        from mesh.runtime.fleet_native_quantizer import check
        require(callable(capture), D.REFUSED_POLICY)
        check(self.policy['hysteresis'])
        c = self.config
        def received(value):
            tensor = capture(value)
            require(type(tensor) is V.TensorBytes and tensor.dtype in ('float32', 'int8'), D.REFUSED_BINDING)
            return torch.frombuffer(bytearray(tensor.data), dtype=getattr(torch, tensor.dtype)).reshape(tensor.shape)
        bank = row['publication_lineage']['bank']
        masters = tuple(received(row['fp32_masters'][p]) for p in ('up', 'down'))
        old = tuple(float(received(bank['a_' + p]).item()) for p in ('up', 'dn'))
        previous = torch.cat(tuple(received(bank['t_' + p]).reshape(-1) for p in ('up', 'dn')))
        return main.requantize_masters(masters, old, scale_policy=c['scale_policy'], scale_ema=c['scale_ema'],
            scale_update_every=c['scale_update_every'], fold_number=int(row['fold_cadence']['epochs'].item()) + 1,
            permit_scale_update=True, ternary_24=True, previous_codes=previous, hysteresis=self.policy['hysteresis'])
