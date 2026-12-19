"""Apply the frozen N kernels to the original screened native batch."""
import math

from mesh.control import schema as S
from mesh.control.native_faa_seed import validate as seed_policy
from mesh.control.native_faa_paging import round_history
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def _weighted_counts(counts, numerator, denominator):
    # Route counts and query counts belong to the original kernel's integer
    # codec. Keep its units, including its exact minimum-token thresholds.
    require(counts % denominator == 0, D.REFUSED_POLICY)
    return counts // denominator * numerator


def _buffer(name, packet, clipped, *, weight, tokens, boundary):
    import torch
    require(type(weight) is int and type(tokens) is int and 0 <= weight <= tokens and tokens > 0,
            D.REFUSED_BINDING)
    common = math.gcd(weight, tokens)
    numerator, denominator = weight // common, tokens // common
    field = 'gradient_sums' if name == 'indexer' else 'G_lm'
    group = packet[field]
    require(type(clipped) is tuple and len(clipped) == sum(t.numel() for t in group.values()), D.REFUSED_DIGEST)
    out = dict(packet)
    gradients = {}
    offset = 0
    for key in sorted(group):
        boundary()
        original = group[key]
        end = offset + original.numel()
        if weight:
            values = torch.tensor(clipped[offset:end], dtype=torch.float64).reshape(original.shape)
            gradients[key] = values.mul(weight/tokens).float()
        else:
            gradients[key] = torch.zeros_like(original, dtype=torch.float32)
        offset = end
    out[field] = gradients
    if name == 'indexer':
        out['query_counts'] = {k:_weighted_counts(count, numerator, denominator)
                               for k,count in packet['query_counts'].items()}
        if 'quantization_error_bounds' in packet:
            out['quantization_error_bounds'] = {k:v * (weight/tokens)
                                                for k,v in packet['quantization_error_bounds'].items()}
    else:
        require(all(t == tokens for t in packet['T'].values()), D.REFUSED_DIGEST)
        out['T'] = dict.fromkeys(packet['T'], weight)
        for field in ('F', 'Q'):
            out[field] = {k:(t.double().mul(weight/tokens).float() if weight else torch.zeros_like(t))
                          for k,t in packet[field].items()}
        out['C'] = {}
        for k, counts in packet['C'].items():
            boundary()
            if not weight:
                out['C'][k] = torch.zeros_like(counts)
                continue
            require(bool((counts.remainder(denominator) == 0).all()), D.REFUSED_POLICY)
            out['C'][k] = torch.div(counts, denominator, rounding_mode='trunc') * numerator
    return out


def update(run, parent, raw, canonical, *, boundary):
    from mesh.runtime import indexer_faa, router_faa
    from mesh.runtime.async_canonical_faa import CanonicalAsyncSet
    from mesh.runtime.fleet_proofs import FaaSnapshot
    require(type(canonical) is CanonicalAsyncSet and parent['name'] in S.FAA_NAMES, D.REFUSED_BINDING)
    name = parent['name']
    policy = seed_policy(run)
    version = parent['version']
    require(parent['round'] == version and parent['term'] == version + 1, D.REFUSED_PREDECESSOR)
    boundary()
    snapshot = FaaSnapshot.from_record(name, raw, parent, run=run)
    kernel = indexer_faa if name == 'indexer' else router_faa
    state = kernel.decode_state(snapshot.raw)
    require(state['optimizer_step'] == version, D.REFUSED_PREDECESSOR)
    if version == 0:
        require('base' not in parent and parent['accepted_count'] == 0 and
                parent['state_cid'] == policy['states'][name] and state['last_receipt'] is None,
                D.REFUSED_PREDECESSOR)
    else:
        from mesh.runtime.fleet_formats.tensors import unpack
        import json
        require(round_history(run), D.REFUSED_POLICY)
        receipt = state['last_receipt']
        require(parent.get('base') == version - 1 and parent['accepted_count'] > 0 and
                receipt is not None and receipt['base_version'] == version - 1 and
                receipt.get('stepped', True) and not receipt.get('held', False), D.REFUSED_PREDECESSOR)
        require(json.dumps(state['config'], sort_keys=True, allow_nan=False) ==
                json.dumps(unpack(policy['configs'][name]), sort_keys=True, allow_nan=False), D.REFUSED_POLICY)
    entries = cbor.decode(canonical.accepted_entries)
    require(type(entries) is list and len(entries) == len(canonical.payloads) == len(canonical.packets)
            == len(canonical.weights) == len(canonical.screened_vectors), D.REFUSED_DIGEST)
    require(any(canonical.weights), D.REFUSED_QUORUM)
    blocks = {(r['participant_id'], r['incarnation']): r['block'] for r in run['native_initialization']['owners']}
    buffers = []
    for entry, retained, payload, clipped, weight in zip(entries, canonical.packets, canonical.payloads,
                                                        canonical.screened_vectors, canonical.weights, strict=True):
        boundary()
        admission = S.FAA_ADMISSION_V2.decode(retained)
        pid, inc = admission['contributor_pid'], admission['contributor_inc']
        require(S.binding_of(admission) == S.binding_of(run) and admission['name'] == name and
                admission['base_version'] == parent['version'] and admission['packet_cid'] == ids.cid(payload)
                and entry == dict(participant_id=pid, incarnation=inc, seq=admission['seq'],
                                  packet_digest=ids.sha256(payload)) and entry['packet_digest'] == admission['packet_digest'],
                D.REFUSED_DIGEST)
        packet = kernel.decode_packet(payload)
        kernel.validate_packet(packet, state)
        require(blocks.get((pid, inc)) == packet['node_id'], D.REFUSED_BINDING)
        buffers.append(_buffer(name, packet, clipped, weight=weight, tokens=admission['actual_tokens'], boundary=boundary))
    round_id = ids.sha256(cbor.encode(dict(name=name, parent=ids.cid(S.FAA_RECORD_V2.encode(parent)),
        accepted=canonical.accepted_entries, decisions=canonical.decisions, weights=list(canonical.weights)))).hex()
    boundary()
    new, receipt = kernel.apply_round(state, buffers, round_id=round_id)
    require(receipt['round_id'] == round_id, D.REFUSED_DIGEST)
    if receipt.get('held', False):
        require(receipt.get('reason') != 'no_quorum', D.REFUSED_QUORUM)
        require(False, D.REFUSED_STATE, 'the original kernel held the numerical update')
    require(new['version'] == new['optimizer_step'] == version + 1 and receipt.get('stepped', True) and
            sorted(receipt['packet_ids']) == sorted(p['packet_id'] for p in buffers), D.REFUSED_DIGEST)
    result = kernel.encode_state(new)
    measured = FaaSnapshot(name, result)
    require((measured.version, measured.run_id, measured.lineage_id) ==
            (version + 1, run['run_id'], run['lineage_id']), D.REFUSED_DIGEST)
    boundary()
    return result
