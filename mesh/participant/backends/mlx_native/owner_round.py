"""Original FHE round checks over the received main bridge bookkeeping.

These checks precede device uploads. A prospective fold is still not a work
proof, E decision, or issued MEXP artifact. In particular, preparing a result
must neither consume a sequence nor raise an issuance watermark in the live
owner. Only the subsequent independently accepted full-state install can
adopt its proposed consumption ledger.
"""
from copy import deepcopy
from dataclasses import dataclass
import struct

from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class EvidenceRound:
    key: object
    source_step: int
    activation_step: int
    update_id: str
    evidence_digests: tuple
    sequences: tuple


def preflight(row, evidence, *, key, source_step, activation_step, update_id):
    """Read the actual checkpoint's replay/issuance state, never defaults.

    None entries in a COMPLETE main bridge record are the main cold-state
    representation. An absent bridge or omitted field is a refusal. An old
    owner checkpoint cannot silently acquire an empty replay history.
    """
    from mesh.runtime.dyn_ownership.state import BRIDGE_ROWS
    require(type(update_id) is str, D.REFUSED_BINDING)
    try:
        update_bytes = update_id.encode('utf-8')
    except UnicodeError:
        require(False, D.REFUSED_BINDING, 'invalid native round update identity')
    require(type(source_step) is int and type(activation_step) is int and
        0 <= source_step <= activation_step < (1 << 63) and type(update_id) is str and
        0 < len(update_bytes) <= 256, D.REFUSED_BINDING)
    bridge = row['restart_book']['bridge']
    require(type(bridge) is dict and set(bridge) == set(BRIDGE_ROWS) | {'_reset_zeroed_generations'},
        D.REFUSED_BINDING, 'original complete main bridge bookkeeping required for FHE folding')
    base = integer(row['fold_cadence']['base_versions'])
    scale = integer(row['fold_cadence']['scale_versions'])
    for name, current in (('_issued_versions', base), ('_issued_scales', scale)):
        issued = bridge[name]
        require(issued is None or type(issued) is int and 0 <= issued <= current,
            D.REFUSED_PREDECESSOR, 'native owner is below an original issued watermark')
    consumed = bridge['_consumed_evidence_sequences']
    if consumed is None:
        previous = (-1,) * 128
    else:
        require(type(consumed) is V.TensorBytes and consumed.dtype == 'int64' and consumed.shape == (128,),
            D.REFUSED_BINDING)
        previous = struct.unpack('<128q', consumed.data)
        require(all(n >= -1 for n in previous), D.REFUSED_BINDING)
    stale, covered, refused = (bridge[n] for n in
        ('_stale_anchor_slots', '_box_covered_steps', '_pending_refusals'))
    require(stale is None or type(stale) is set and
        all(type(n) is int and 0 <= n < 128 for n in stale), D.REFUSED_BINDING)
    require(covered is None or type(covered) is dict and
        all(type(n) is int and 0 <= n < 128 and type(s) is int and s >= 0
            for n, s in covered.items()), D.REFUSED_BINDING)
    require(refused is None or type(refused) is set and
        all(type(n) is int and 0 <= n < 128 for n in refused), D.REFUSED_BINDING)
    sequences, digests = [], []
    for composer, artifact in enumerate(evidence):
        if artifact is None:
            sequences.append(-1)
            digests.append(b'')
            continue
        m = artifact.manifest
        require(type(m.source_step) is int and 0 <= m.source_step <= source_step and
            type(m.snapshot_sequence) is int and previous[composer] < m.snapshot_sequence < (1 << 63),
            D.REFUSED_REPLAY, 'native fold cannot consume future or already consumed FHE')
        # Main treats an absolute on a stale/box-covered slot as a zero-mass
        # re-anchor. Ordinary native absolute math must not count it as a new
        # learning update. Until that separate mode is mounted, refuse it.
        require(composer not in (stale or ()) and composer not in (covered or {}) and
            composer not in (refused or ()), D.REFUSED_POLICY,
            'original re-anchor/refusal settlement is required for this FHE slot')
        sequences.append(m.snapshot_sequence)
        digests.append(ids.sha256(artifact.to_bytes()))
    return EvidenceRound(key, source_step, activation_step, update_id, tuple(digests), tuple(sequences))


def integer(value):
    require(type(value) is V.TensorBytes and value.dtype == 'int64' and value.shape == (), D.REFUSED_BINDING)
    number = struct.unpack('<q', value.data)[0]
    require(number >= 0, D.REFUSED_BINDING)
    return number


def consumed_row(row, round_):
    """Prospective main replay ledger; issuance stays with artifact creation."""
    require(type(round_) is EvidenceRound, D.REFUSED_BINDING)
    output = deepcopy(row)
    bridge = output['restart_book']['bridge']
    previous = bridge['_consumed_evidence_sequences']
    values = [-1] * 128 if previous is None else list(struct.unpack('<128q', previous.data))
    for composer, sequence in enumerate(round_.sequences):
        if sequence >= 0:
            require(sequence > values[composer], D.REFUSED_REPLAY)
            values[composer] = sequence
    bridge['_consumed_evidence_sequences'] = V.TensorBytes('int64', (128,), struct.pack('<128q', *values))
    return output


def finalize(before, after, round_, *, run, policy, assignment, block, checksum):
    """Stage the original FRS2/MEXP1 artifact and complete absolute ledger.

    The returned artifact has no E publication authority. Its version and
    consumption updates live only in the prospective full-state rows. The
    caller must durably retain that SAME candidate through the original E
    effect and unknown-commit resolution, before any install or ACK.
    """
    import torch
    from mesh.model.federated_relora_async import _CODEC, _reanchor_lag_limit
    from mesh.runtime.async_expert_state import ExpertStateArtifact
    from mesh.runtime.federated_relora_state import (encode_federated_expert_state,
        federated_expert_state_checksum)
    from .owner_fold import ROUND_KINDS
    require(policy['kind'] in ROUND_KINDS and policy['lineage_versions'] == max(1, _reanchor_lag_limit()),
        D.REFUSED_POLICY, 'native lineage retention differs from the signed main round recipe')
    require(before['fold_cadence']['policy'] is None, D.REFUSED_POLICY,
        'live fold policy requires the original token-clock producer')
    own = assignment.own(block)
    require(own['state'] == 'ACTIVE' and assignment.geometry.block_of(
        round_.key.expert_id, round_.key.layer_index) == block, D.REFUSED_TERM)
    def codes(row):
        bank = row['publication_lineage']['bank']
        return torch.frombuffer(bytearray(bank['t_up'].data + bank['t_dn'].data), dtype=torch.int8)
    def scales(row):
        bank = row['publication_lineage']['bank']
        return torch.frombuffer(bytearray(bank['a_up'].data + bank['a_dn'].data), dtype=torch.float32)
    carry = [v for n, v in before['adapter_weights'].items() if n.startswith('carry_')]
    require(all(type(v) is V.TensorBytes and not v.data for v in carry), D.REFUSED_POLICY,
        'native absolute round cannot omit factored carry')
    old_base, old_scale = (integer(before['fold_cadence'][n]) for n in ('base_versions', 'scale_versions'))
    new_base, new_scale = (integer(after['fold_cadence'][n]) for n in ('base_versions', 'scale_versions'))
    require(new_base == old_base + 1 and new_scale in (old_scale, old_scale + 1), D.REFUSED_PREDECESSOR)
    require(federated_expert_state_checksum(codes(before), scales(before), None,
        scale_version=old_scale) == checksum, D.REFUSED_DIGEST)
    encoded = encode_federated_expert_state(codes(before), codes(after), scales(after), None,
        kind='patch', base_version=old_base, new_version=new_base, scale_version=new_scale,
        contribution_sequences=torch.tensor(round_.sequences, dtype=torch.int64))
    output = consumed_row(after, round_)
    bridge = output['restart_book']['bridge']
    ring = [] if bridge['_base_lineage'] is None else deepcopy(bridge['_base_lineage'])
    require(type(ring) is list and len(ring) <= 4096 and all(type(v) is tuple and len(v) == 2 and
        type(v[0]) is int and 0 <= v[0] <= old_base and ids.is_hex64(v[1]) for v in ring) and
        len({v for v, _ in ring}) == len(ring), D.REFUSED_BINDING)
    matching = [s for v, s in ring if v == old_base]
    require(not matching or matching == [checksum], D.REFUSED_DIGEST)
    if not matching:ring.append((old_base, checksum))
    bridge['_base_lineage'] = ring[-policy['lineage_versions']:]
    lineage = bridge['_lineage_epochs']
    require(lineage is None or type(lineage) is int and lineage >= 0, D.REFUSED_BINDING)
    artifact = ExpertStateArtifact.create(run_id=run['run_id'], membership_epoch=policy['membership_epoch'],
        key=round_.key, kind='patch', codec=_CODEC, base_version=old_base, new_version=new_base,
        update_id=round_.update_id, source_step=round_.source_step, activation_step=round_.activation_step,
        base_checksum=checksum, new_checksum=encoded.state_checksum, payload=encoded.payload,
        writer_term=own['term'], assignment_revision=assignment.revision,
        lineage_epoch=0 if lineage is None else lineage)
    bridge['_issued_versions'], bridge['_issued_scales'] = new_base, new_scale
    install = integer(output['fold_cadence']['install_epochs'])
    require(install < (1 << 63) - 1, D.REFUSED_LIMIT)
    output['fold_cadence']['install_epochs'] = V.TensorBytes('int64', (), struct.pack('<q', install + 1))
    return output, artifact


def receiver_templates(templates, rows, *, policy, previous):
    """Only signed v3 may materialize main's known cold bridge ledger fields.

    Every alternate type/extent is fixed locally. This never adopts a layout
    from an incoming packet. All other original owner preflight checks remain
    in A.prepare_block, including the exact full row inventory.
    """
    from .owner_fold import ROUND_KINDS, COLD_ROUND_KIND
    require(policy['kind'] in ROUND_KINDS, D.REFUSED_POLICY)
    result = main_bridge_templates(templates, rows, lineage_versions=policy['lineage_versions'], previous=previous)
    if policy['kind'] == COLD_ROUND_KIND:
        from .owner_cold import receiver_templates
        return receiver_templates(result, rows, previous=previous)
    return result


def main_bridge_templates(templates, rows, *, lineage_versions, previous):
    """Pure original main ledger predicate; callers select a signed policy."""
    require(type(lineage_versions) is int and 1 <= lineage_versions <= 4096, D.REFUSED_POLICY)
    result = deepcopy(templates)
    for key in result:
        expected = result[key]['restart_book']['bridge']
        row = rows[key]['restart_book']['bridge']
        require(type(expected) is dict and type(row) is dict and set(row) == set(expected), D.REFUSED_BINDING)
        held = previous[key]['restart_book']['bridge']
        base = integer(rows[key]['fold_cadence']['base_versions'])
        scale = integer(rows[key]['fold_cadence']['scale_versions'])
        require(base >= integer(previous[key]['fold_cadence']['base_versions']) and
            scale >= integer(previous[key]['fold_cadence']['scale_versions']), D.REFUSED_PREDECESSOR)
        for name in ('_issued_versions', '_issued_scales'):
            old, new = held[name], row[name]
            require((new is None and old is None) or type(new) is int and
                new >= (0 if old is None else old), D.REFUSED_PREDECESSOR)
        if base > 0:
            require((row['_issued_versions'], row['_issued_scales']) == (base, scale), D.REFUSED_PREDECESSOR)
        old, new = held['_consumed_evidence_sequences'], row['_consumed_evidence_sequences']
        require(new is not None or old is None, D.REFUSED_REPLAY)
        if new is not None:
            require(type(new) is V.TensorBytes and new.dtype == 'int64' and new.shape == (128,), D.REFUSED_BINDING)
            require(old is None or type(old) is V.TensorBytes and old.dtype == 'int64' and old.shape == (128,),
                D.REFUSED_BINDING)
            old_values = (-1,) * 128 if old is None else struct.unpack('<128q', old.data)
            require(all(a >= b for a, b in zip(struct.unpack('<128q', new.data), old_values, strict=True)),
                D.REFUSED_REPLAY)
        ring = row['_base_lineage']
        if ring is not None:
            require(type(ring) is list and len(ring) <= lineage_versions and
                all(type(v) is tuple and len(v) == 2 and type(v[0]) is int and
                    0 <= v[0] < base and
                    ids.is_hex64(v[1]) for v in ring) and
                [v for v, _ in ring] == sorted({v for v, _ in ring}), D.REFUSED_BINDING)
            originals = dict(held['_base_lineage'] or ())
            require(all(v not in originals or originals[v] == s for v, s in ring), D.REFUSED_DIGEST)
            if base > 0:
                require(bool(ring) and ring[-1][0] == base - 1, D.REFUSED_PREDECESSOR)
            next_versions = {v for v, _ in ring}
            removed = set(originals) - next_versions
            require(not removed or len(ring) == lineage_versions and
                max(removed) < ring[0][0], D.REFUSED_REPLAY)
            result[key]['restart_book']['bridge']['_base_lineage'] = [(int, str)] * len(ring)
        else:
            require(held['_base_lineage'] is None, D.REFUSED_REPLAY)
        for name, alternate in (('_consumed_evidence_sequences', V.TensorLayout('int64', (128,))),
                                 ('_issued_versions', int), ('_issued_scales', int)):
            if expected[name] is not type(None):continue
            if row[name] is None:continue
            result[key]['restart_book']['bridge'][name] = alternate
    return result
