"""Strict inference export from a verified relay join pack and FAA bundle.

The coverage document is an independent model state_dict census (parameters AND
persistent buffers), not inferred from the files being exported. Every tensor
has exactly one source. This is a composite, explicitly versioned inference cut;
it is NOT a training checkpoint or proof of optimizer-state recoverability.
Private adapters are absent only when the supplied inference census omits them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import tempfile

import torch

from mesh.model.norm_gain import LOGIT_SCALE_MAX_POLICY_KEY, is_logit_scale_name
from mesh.runtime.pack_producer import PackError, canonical_json, sha256_file, validate_manifest_document


def _raw_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


_SPLIT_KEY = re.compile(r"(.+)::last\[(\d+):(\d+)\]")


def iter_trunk_groups(manifest, layouts, coverage, source_bytes):
    """Decode every trunk fragment of a relay pack into named model tensors.

    Yields ``(values, provenance)`` groups exactly as ``export_model`` writes
    them: one group per fragment (lane ``trunk``) followed by one group per
    reassembled ``::last[a:b]`` split tensor (lane ``trunk_split``). Layout
    keys are mapped through ``coverage['trunk_names']`` and cast to the
    coverage dtype; a key the coverage does not name refuses. Shared by the
    inference exporter and the trainer's export-init loader so both read the
    same bytes the same way.
    """
    from mesh.runtime.pack_producer import _decode_absolute

    expected = coverage['tensors']
    split_parts = {}
    for fragment, row in sorted(manifest['trunk'].items(), key=lambda x: int(x[0])):
        layout = layouts[int(fragment)]
        flat = _decode_absolute(layout, source_bytes(row))
        pos, values = 0, {}
        for name, shape in zip(layout.key_order, layout.shapes):
            name = coverage.get('trunk_names', {}).get(name, name)
            n = math.prod(shape)
            tensor = flat[pos:pos+n].reshape(shape).clone()
            match = _SPLIT_KEY.fullmatch(name)
            if match:
                base, start, end = match.group(1), int(match.group(2)), int(match.group(3))
                split_parts.setdefault(base, []).append((start, end, tensor, int(fragment), row['version']))
            else:
                if name not in expected:
                    raise PackError('unexpected trunk tensor: '+name)
                values[name] = tensor.to(getattr(torch, expected[name]['dtype'].removeprefix('torch.')))
            pos += n
        if pos != flat.numel():
            raise PackError(f'trunk fragment {fragment} layout covers {pos} of {flat.numel()} elements')
        yield values, dict(lane='trunk', fragment=int(fragment), version=row['version'], digest=row['digest'])
    for name, parts in split_parts.items():
        parts.sort(key=lambda part: part[0])
        end = 0
        for start, stop, tensor, _, _ in parts:
            if start != end or stop <= start or tensor.shape[-1] != stop-start:
                raise PackError('split tensor overlap/hole: ' + name)
            end = stop
        if name not in expected:
            raise PackError('unexpected split trunk tensor: '+name)
        assembled = torch.cat([p[2] for p in parts], dim=-1).to(getattr(torch, expected[name]['dtype'].removeprefix('torch.')))
        if list(assembled.shape) != expected[name]['shape']:
            raise PackError('split tensor incomplete: ' + name)
        yield {name: assembled}, dict(lane='trunk_split', fragments=[[p[3], p[4]] for p in parts])


def canonical_carry_factors(carry, specs):
    """Decode the owner's flattened A, B pairs in coverage/codec order.

    A is [rank, in], B is [out, rank]. Historical frames sometimes contain
    arbitrary-width zero placeholders; retain their no-carry interpretation.
    """
    if not carry.numel():
        return {}
    if not specs or any(len(s['shape']) != 2 or min(s['shape']) <= 0 for s in specs):
        raise PackError('canonical carry requires matrix projection geometry')
    width = sum(sum(s['shape']) for s in specs)
    rank, remainder = divmod(carry.numel(), width)
    if remainder or not 0 < rank <= min(min(s['shape']) for s in specs):
        if not torch.count_nonzero(carry):
            return {}
        raise PackError('canonical carry factor geometry mismatch')
    pos, factors = 0, {}
    for spec in specs:
        out_features, in_features = spec['shape']
        a = carry[pos:pos + rank * in_features].reshape(rank, in_features)
        pos += rank * in_features
        b = carry[pos:pos + out_features * rank].reshape(out_features, rank)
        pos += out_features * rank
        factors[spec['name']] = (a, b)
    return factors


def projection_alpha(decoded, specs, spec):
    """Validate projection geometry and select a scalar or column broadcast."""
    rows = getattr(decoded, 'scale_rows', None)
    if rows is None:
        return decoded.alphas[spec['alpha_index']]
    if len(specs) != 2 or tuple(s['shape'][0] for s in specs) != rows:
        raise PackError('row-scale projection geometry mismatch')
    index = spec['alpha_index']
    if index not in (0, 1):
        raise PackError('row-scale projection index mismatch')
    offset = 0 if index == 0 else rows[0]
    return decoded.alphas[offset:offset + rows[index]].float()[:, None]


def decode_expert_frame(raw, key, row, coverage):
    """One keyframe -> BF16 projections, ``alpha * codes + B @ A``.

    Binds the frame to its pack row (wire key, run, version, checksum),
    maps canonical carry factors and checks projection geometry against the
    coverage specs and the 2:4 contract when the coverage requires it.
    Returns ``(values, artifact, decoded)``; the trainer's export-init loader
    and ``export_model`` share this exact check chain.
    """
    from mesh.runtime.async_expert_state import ExpertStateArtifact
    from mesh.runtime.federated_relora_state import decode_federated_expert_state

    artifact = ExpertStateArtifact.from_bytes(raw)
    m = artifact.manifest
    if m.key.wire_key != key or m.run_id != coverage['run_id'] or m.new_version != row['base_version'] or m.new_checksum != row['state_checksum']:
        raise PackError('expert manifest binding mismatch')
    d = decode_federated_expert_state(artifact.payload, torch.empty(0, dtype=torch.int8),
        expected_kind='keyframe', expected_base_version=-1, expected_new_version=m.new_version,
        expected_state_checksum=m.new_checksum, device='cpu')
    pos, values = 0, {}
    specs = coverage['experts'][key]
    factors = canonical_carry_factors(d.carry, specs)
    if sorted(s['alpha_index'] for s in specs) != list(range(2 if d.scale_rows else d.alphas.numel())):
        raise PackError('expert scale coverage mismatch')
    for spec in specs:
        n = math.prod(spec['shape'])
        codes = d.codes.reshape(-1)[pos:pos+n].reshape(spec['shape'])
        if coverage.get('require_ternary_24', False):
            if coverage.get('ternary24_contract','scalar4')=='pair8':
                invalid=codes.shape[-1]%8 or ((codes.reshape(-1,4,2)!=0).any(-1).sum(-1)>2).any()
            else:
                invalid=codes.shape[-1]%4 or ((codes.reshape(-1,4)!=0).sum(-1)>2).any()
            if invalid:raise PackError(f'illegal 2:4 expert: {key}')
        weight = codes.float() * projection_alpha(d, specs, spec)
        if spec['name'] in factors:
            a, b = factors[spec['name']]
            weight.add_(b.float() @ a.float())
        values[spec['name']] = weight.to(torch.bfloat16)
        pos += n
    if pos != d.codes.numel():
        raise PackError('expert code geometry mismatch')
    return values, artifact, d


def layout_document(layouts):
    """The compact export's ``layouts.json`` rows: fragment id, key order,
    shapes, numel, plus the offsets and merge classes when the layout knows
    them (a genesis ``ManifestLayout`` does) so a later fleet can be seeded
    from the export without a second layout source."""
    doc = {}
    for p, layout in layouts.items():
        row = dict(fragment_id=int(p), key_order=list(layout.key_order), shapes=[list(x) for x in layout.shapes],
                   numel=int(layout.numel))
        offsets = getattr(layout, 'offsets', None)
        if offsets is not None:
            row['offsets'] = [int(o) for o in offsets]
        class_of = getattr(layout, 'class_of', None)
        if callable(class_of):
            row['classes'] = [str(class_of(k)) for k in layout.key_order]
        doc[str(p)] = row
    return doc


class PublishedHeadSnapshot:
    """Capture each served EVL head at fetch time, without retaining frame buffers."""
    def __init__(self, source):
        self.source = source
        self.heads = {}

    def list_heads(self, keys=None):
        return self.source.list_heads(keys)

    def fetch_head(self, key):
        found = self.source.fetch_head(key)
        if found is not None:
            head, raw = found
            self.heads[key] = dict(base_version=int(head.base_version), scale_version=int(head.scale_version),
                writer_term=int(head.writer_term), membership_epoch=int(head.membership_epoch),
                state_checksum=head.state_checksum, sha256=hashlib.sha256(raw).hexdigest(), nbytes=len(raw))
        return found


def verify_published_experts(directory, heads=None):
    """Bind compact bytes (including scales) to the exact EVL heads fetched for this cut.

    Comparing to a *later* live head would spuriously reject every moving fleet;
    the captured receipt is the immutable publication authority for this export.
    """
    directory = Path(directory)
    metadata = json.loads((directory / 'manifest.json').read_text())
    heads = metadata.get('published_expert_heads') if heads is None else heads
    if heads is None:
        return None  # historical exports predate the EVL receipt
    pack = json.loads((directory / 'relay_pack/manifest.json').read_text())
    if set(heads) != set(pack['experts']):
        raise PackError('published expert head coverage mismatch')
    for key, row in pack['experts'].items():
        expected = heads[key]
        if any(row.get(k) != expected.get(k) for k in ('base_version', 'scale_version', 'writer_term',
                                                      'membership_epoch', 'state_checksum', 'sha256', 'nbytes')):
            raise PackError('export differs from published EVL head: ' + key)
        relative = metadata.get('packed_experts', {}).get(row['path'])
        raw = (unpack_compact_expert_frame((directory / relative).read_bytes()) if relative
               else (directory / 'relay_pack' / row['path']).read_bytes())
        if len(raw) != expected['nbytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise PackError('published expert bytes/scales mismatch: ' + key)
    return dict(experts=len(heads), exact_published_bytes_and_scales=True)


def _recurrent_record(config_bytes=None, *, check_kernel=True):
    from mesh.model.gdn2_limits import recurrent_payload, assert_recurrent_backend_env
    raw = json.loads(config_bytes) if config_bytes is not None else {}
    raw = raw.get('config', raw)
    assert_recurrent_backend_env(raw, check_kernel=check_kernel)
    return recurrent_payload(raw)


def _check_recurrent(metadata, config_bytes=None, model=None):
    from mesh.model.gdn2_limits import recurrent_inference_payload
    def semantics(record):
        return {key: value for key, value in record.items() if key != 'eda_kernel_backend'}
    expected = recurrent_inference_payload(_recurrent_record(config_bytes, check_kernel=False))
    if semantics(metadata.get('recurrent', {})) != expected:
        raise PackError('recurrent backend/EDA semantics manifest/config mismatch')
    policy = metadata.get('inference_policy') or {}
    if semantics(policy.get('recurrent', {})) != expected:
        raise PackError('recurrent backend/EDA semantics policy/config mismatch')
    if model is not None:
        if recurrent_inference_payload(getattr(model, 'config', None)) != expected:
            raise PackError('recurrent backend/EDA semantics model/export mismatch')


def _gdn2_onorm_record(config_bytes=None):
    from mesh.model.gdn2_onorm import DEFAULT_EPS, validate_onorm
    raw = json.loads(config_bytes) if config_bytes is not None else {}
    raw = raw.get('config', raw)
    eps, floor = validate_onorm(raw.get('gdn2_onorm_eps', DEFAULT_EPS),
                              raw.get('gdn2_onorm_rms_floor', 0.0))
    return dict(eps=eps, rms_floor=floor)


def _check_gdn2_onorm(metadata, config_bytes=None, model=None):
    """Non-tensor norm settings are part of the export's inference ABI."""
    from mesh.model.gdn2_onorm import DEFAULT_EPS
    _check_recurrent(metadata, config_bytes, model)
    expected = _gdn2_onorm_record(config_bytes)
    recorded = metadata.get('gdn2_onorm', dict(eps=DEFAULT_EPS, rms_floor=0.0))
    if recorded != expected:
        raise PackError('GDN2 output normalization manifest/config mismatch')
    policy_record = (metadata.get('inference_policy') or {}).get('gdn2_onorm')
    if policy_record is not None and policy_record != expected:
        raise PackError('GDN2 output normalization policy/config mismatch')
    if model is not None:
        for layer in model.modules():
            if hasattr(layer, 'onorm_eps'):
                actual = dict(eps=layer.onorm_eps, rms_floor=layer.onorm_rms_floor)
                if actual != expected:
                    raise PackError('GDN2 output normalization model/export mismatch')
                fast = getattr(layer, '_fast_impl', None)
                if fast is not None:
                    norm = fast.o_norm
                    if norm.eps != expected['eps'] or getattr(norm, 'rms_floor', 0.0) != expected['rms_floor']:
                        raise PackError('GDN2 output norm module/export mismatch')


def export_model(*, pack_dir, output, layouts, coverage, indexer_bundle=None, router_bundle=None, constants=None, model_config=None, disk_reserve_bytes=0, published_heads=None, step_clock=None, _compact=False, _tensor_sink=None, _packed_sources=None, _expert_sink=None, _inference_reader=False):
    """Write independently loadable tensor shards, refusing any coverage hole.

    coverage = {run_id, generation, model_config_sha256, tensors: {name:
    {shape: [...], dtype: 'torch.bfloat16'}}, experts: {wire_key:
    [{name, shape, alpha_index}, ...]}, constants: {name: tensor_sha256}}.
    Expert projection order is codec order, including canonical carry A/B pairs.
    """
    from mesh.runtime.async_expert_state import ExpertStateArtifact
    from mesh.runtime.federated_relora_state import decode_federated_expert_state
    from mesh.runtime.indexer_bundle import unpack_bundle
    from mesh.runtime.pack_producer import _decode_absolute, layout_sha256

    pack_dir, output = Path(pack_dir), Path(output)
    if output.exists():
        raise PackError('export destination exists')
    manifest = validate_manifest_document(json.loads((pack_dir / 'manifest.json').read_text()),
        run_id=coverage['run_id'], generation=coverage['generation'])
    if manifest['layout_sha256'] != layout_sha256(layouts):
        raise PackError('export layout mismatch')
    if not coverage.get('model_config_sha256') or manifest['model_config_sha256'] != coverage['model_config_sha256']:
        raise PackError('export model config identity mismatch')
    config_bytes = None if model_config is None else (model_config if isinstance(model_config, bytes) else canonical_json(model_config))
    if config_bytes is not None and hashlib.sha256(config_bytes).hexdigest() != coverage['model_config_sha256']:
        raise PackError('supplied model config digest mismatch')
    recurrent = _recurrent_record(config_bytes, check_kernel=not _inference_reader)
    policy = coverage.get('inference_policy') or {}
    if policy.get('router_weight_source') == 'trunk_router_avg' and router_bundle is not None:
        raise PackError('router_avg export must not contain a Router FAA bundle')
    expected = coverage['tensors']
    if not expected or set(manifest['experts']) != set(coverage['experts']):
        raise PackError('expert coverage incomplete or unexpected')
    output.parent.mkdir(parents=True, exist_ok=True)
    from mesh.runtime.pack_producer import check_disk
    sizes = {'torch.bfloat16': 2, 'torch.float16': 2, 'torch.float32': 4, 'torch.float64': 8,
             'torch.int64': 8, 'torch.int32': 4, 'torch.int16': 2, 'torch.int8': 1, 'torch.uint8': 1, 'torch.bool': 1}
    estimate = sum(math.prod(spec['shape']) * sizes[spec['dtype']] for spec in expected.values()) + (len(expected) * 4096) + (1 << 20)
    if _compact:
        estimate = sum(row['nbytes'] for row in list(manifest['trunk'].values())+list(manifest['experts'].values())) + len(indexer_bundle or b'') + len(canonical_json(coverage)) + (4 << 20)
    if _tensor_sink is None:
        check_disk(output.parent, estimate, reserve=int(disk_reserve_bytes))
    tmp = Path(tempfile.mkdtemp(prefix='.export-', dir=output.parent))
    records, sources = {}, {}
    raw_logit_scale = []   # the exported (raw) final_norm.logit_scale_log, for the bound record
    bundle_header, bundle_values = None, None
    packed_experts = {}

    def source_bytes(row):
        if _packed_sources and row['path'] in _packed_sources:
            raw = unpack_compact_expert_frame(Path(_packed_sources[row['path']]).read_bytes())
            if len(raw)!=row['nbytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
                raise PackError('reconstructed expert frame identity mismatch')
            return raw
        path = (pack_dir / row['path']).resolve()
        if not path.is_relative_to(pack_dir.resolve()) or path.is_symlink():
            raise PackError('unsafe pack path')
        if path.stat().st_size != row['nbytes'] or sha256_file(path) != row['sha256']:
            raise PackError('pack blob identity mismatch')
        return path.read_bytes()

    def write_group(values, provenance):
        if not values:
            return
        for name, t in values.items():
            if name in records or name not in expected:
                raise PackError(f'duplicate or unexpected tensor: {name}')
            spec = expected[name]
            if list(t.shape) != spec['shape'] or str(t.dtype) != spec['dtype']:
                raise PackError(f'tensor ABI mismatch: {name}')
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise PackError(f'nonfinite tensor: {name}')
        filename = f'shard-{len(sources):05d}.pt'
        if not _compact:
            check_disk(tmp, sum(t.numel()*t.element_size() for t in values.values()) + len(values)*4096,
                       reserve=int(disk_reserve_bytes))
        if _tensor_sink is not None:
            _tensor_sink(values)
        if not _compact:
            torch.save(values, tmp / filename)
            with open(tmp / filename, 'rb') as f:
                os.fsync(f.fileno())
            sources[filename] = dict(sha256=sha256_file(tmp / filename), **provenance)
        else:
            # Logical group only: canonical packed source bytes are retained
            # below. No decoded expert tensor shard is written to disk.
            sources[filename] = dict(**provenance)
        for name, t in values.items():
            records[name] = dict(expected[name], path=filename, tensor_sha256=_raw_sha(t))
            if is_logit_scale_name(name):
                raw_logit_scale.append(float(t.detach().float().reshape(-1)[0]))

    try:
        idx_prefixes = list((coverage.get('inference_policy') or {}).get('indexer_prefixes') or ())
        expected_idx_factors = {f'{prefix}.{f}.weight' for prefix in idx_prefixes for f in _FACTOR_NAMES}
        trunk_indexer_values = {}
        for values, provenance in iter_trunk_groups(manifest, layouts, coverage, source_bytes):
            if indexer_bundle is None and expected_idx_factors:
                for k, v in values.items():
                    if k in expected_idx_factors:
                        trunk_indexer_values[k] = v.clone()
            write_group(values, provenance)
        if indexer_bundle is not None:
            header, values = unpack_bundle(indexer_bundle)
            bundle_header, bundle_values = header, values
            write_group(values, dict(lane='indexer', version=header['step'], term=header['term'],
                                    bundle_sha256=hashlib.sha256(indexer_bundle).hexdigest()))
        elif expected_idx_factors and set(trunk_indexer_values) == expected_idx_factors:
            # Fine3 runs carry indexer weights inside the published trunk fragments
            # rather than a separate FAA indexer bundle.
            bundle_header = {'step': 0, 'term': 0}
            bundle_values = trunk_indexer_values
        if router_bundle is not None:
            # HOTPATCH 2026-09-18 relay_b: router lane (FAA-owned gate weights bf16 + fp32 expert bias)
            from mesh.runtime import router_faa as _router_core
            _rb = _router_core.decode_bundle(router_bundle)
            _rvals = {}
            for _name, _w in _rb['weights'].items():
                _rvals[_name] = _w
                _rvals[_name.removesuffix('gate.weight') + 'expert_bias'] = _rb['expert_bias'][_name]
            write_group(_rvals, dict(lane='router', version=int(_rb['version']), base_weights_sha256=_rb['base_weights_sha256'],
                                     bundle_sha256=hashlib.sha256(router_bundle).hexdigest()))
        for key, row in sorted(manifest['experts'].items()):
            raw = source_bytes(row)
            values, artifact, d = decode_expert_frame(raw, key, row, coverage)
            m = artifact.manifest
            if _expert_sink is not None:
                _expert_sink(d, coverage['experts'][key])
            if _compact and _tensor_sink is None and coverage.get('ternary24_contract')=='pair8':
                packed=pack_compact_expert_frame(raw,artifact=artifact,decoded=d)
                relative='packed_experts/'+key+'.t24p'
                path=tmp/relative;path.parent.mkdir(exist_ok=True);path.write_bytes(packed)
                packed_experts[row['path']]=relative
            write_group(values, dict(lane='expert', key=key, version=m.new_version, checksum=m.new_checksum,
                                    writer_term=m.writer_term, scale_version=d.scale_version,
                                    alphas=d.alphas.tolist(), frame_sha256=hashlib.sha256(raw).hexdigest()))
        derived = drop_carried_zero_fill(
            derive_inference_state(coverage, bundle_header, bundle_values), coverage.get('inference_policy'), records)
        write_group(derived, dict(lane='explicit_inference_policy', policy=coverage.get('inference_policy')))
        constants = constants or {}
        if set(constants) != set(coverage.get('constants', {})):
            raise PackError('constant coverage mismatch')
        for name, t in constants.items():
            if _raw_sha(t) != coverage['constants'][name]:
                raise PackError('constant digest mismatch')
        write_group(constants, dict(lane='verified_constants'))
        if set(records) != set(expected):
            raise PackError('uncovered model state: ' + ','.join(sorted(set(expected)-set(records))))
        result = dict(schema='mesh-relay-inference-export:1', artifact_kind='inference_only',
            gdn2_onorm=_gdn2_onorm_record(config_bytes),
            **({'recurrent': recurrent} if recurrent else {}),
            run_id=coverage['run_id'], generation=coverage['generation'],
            model_config_sha256=coverage['model_config_sha256'], coverage_sha256=hashlib.sha256(canonical_json(coverage)).hexdigest(),
            pack_manifest_sha256=manifest['manifest_sha256'], tensors=records, sources=sources,
            inference_policy=coverage.get('inference_policy'),
            # tied-head aliases (WP3): state_dict keys that share another tensor's
            # storage; never exported as tensors, re-bound by every loader before
            # the strict ABI check (both export formats carry them here).
            tied_tensors=dict(coverage.get('tied_tensors') or {}))
        _check_recurrent(result, config_bytes)
        bound = (policy or {}).get(LOGIT_SCALE_MAX_POLICY_KEY)
        if policy is not None and policy.get('gdn2_onorm', _gdn2_onorm_record()) != result['gdn2_onorm']:
            raise PackError('GDN2 output normalization policy/config mismatch')
        if bound is not None:
            # The tensor stays the raw trunk bytes (byte-exact against the pack); readers
            # apply the bound from inference_policy. Record what they will read.
            if len(raw_logit_scale) != 1:
                raise PackError('logit-scale bound without exactly one exported logit_scale_log')
            log_max = math.log(float(bound))
            result['logit_scale'] = dict(max=float(bound), log_raw=raw_logit_scale[0],
                                         raw=math.exp(raw_logit_scale[0]),
                                         effective=math.exp(min(raw_logit_scale[0], log_max)),
                                         above_bound=raw_logit_scale[0] > log_max)
        if published_heads is not None:
            if set(published_heads) != set(manifest["experts"]):
                raise PackError("published head coverage mismatch")
            for key, head in published_heads.items():
                if any(manifest["experts"][key].get(k) != value for k, value in head.items()):
                    raise PackError("pack differs from published EVL head: " + key)
            result["published_expert_heads"] = published_heads
        if step_clock is not None:
            # The cut's served-token clock (NEXT.md section 7): the bench logs
            # bench/export_tokens from this field only, never an estimate.
            result["step_clock"] = dict(step_clock)
        if _compact:
            result['schema']='mesh-relay-compact-export:1'
            result['storage']='native_expert_frames_bf16_trunk'
            if _tensor_sink is not None:
                shutil.rmtree(tmp)
                return result
            payload_files={}
            def retain(relative, data=None, source=None):
                dst=tmp/relative;dst.parent.mkdir(parents=True,exist_ok=True)
                if source is not None:
                    try:os.link(source,dst)
                    except OSError:shutil.copyfile(source,dst)
                else:dst.write_bytes(data)
                with dst.open('rb') as f:os.fsync(f.fileno())
                payload_files[relative]=dict(sha256=sha256_file(dst),nbytes=dst.stat().st_size)
            retain('relay_pack/manifest.json',canonical_json(manifest))
            for row in list(manifest['trunk'].values())+list(manifest['experts'].values()):
                if row['path'] in packed_experts:
                    relative=packed_experts[row['path']];path=tmp/relative
                    with path.open('rb') as f:os.fsync(f.fileno())
                    payload_files[relative]=dict(sha256=sha256_file(path),nbytes=path.stat().st_size)
                else:retain('relay_pack/'+row['path'],source=pack_dir/row['path'])
            result['packed_experts']=packed_experts
            retain('coverage.json',canonical_json(coverage))
            retain('layouts.json',canonical_json(layout_document(layouts)))
            if indexer_bundle is not None:retain('indexer.bundle',indexer_bundle)
            if router_bundle is not None:retain('router.bundle',router_bundle)  # HOTPATCH 2026-09-18 relay_b: router lane
            if constants:
                torch.save(constants,tmp/'constants.pt');retain('constants.pt.copy',source=tmp/'constants.pt')
                (tmp/'constants.pt').unlink()
            if config_bytes is not None:retain('model_config.json',config_bytes)
            result['payload_files']=payload_files
            result['payload_bytes']=sum(row['nbytes'] for row in payload_files.values())
        if config_bytes is not None:
            (tmp / 'model_config.json').write_bytes(config_bytes)
            with open(tmp / 'model_config.json', 'rb') as f:
                os.fsync(f.fileno())
            result['model_config_path'] = 'model_config.json'
        (tmp / 'manifest.json').write_bytes(canonical_json(result))
        with open(tmp / 'manifest.json', 'rb') as f:
            os.fsync(f.fileno())
        os.rename(tmp, output)
        return result
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_export(directory, model=None):
    """Independent weights-only loader; optionally strict-load an inference model."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('schema') != 'mesh-relay-inference-export:1':
        raise PackError('unknown inference export schema')
    if manifest.get('model_config_path'):
        config_path = directory / manifest['model_config_path']
        if manifest['model_config_path'] != 'model_config.json' or config_path.is_symlink() or sha256_file(config_path) != manifest['model_config_sha256']:
            raise PackError('export model config identity mismatch')
    _check_gdn2_onorm(manifest, (directory / 'model_config.json').read_bytes()
                     if manifest.get('model_config_path') else None, model)
    state = {}
    for filename, source in manifest['sources'].items():
        path = directory / filename
        if Path(filename).name != filename or path.is_symlink() or sha256_file(path) != source['sha256']:
            raise PackError('export shard identity mismatch')
        values = torch.load(path, map_location='cpu', weights_only=True)
        for name, tensor in values.items():
            spec = manifest['tensors'].get(name)
            if name in state or spec is None or spec['path'] != filename or _raw_sha(tensor) != spec['tensor_sha256']:
                raise PackError('export tensor binding mismatch')
            if list(tensor.shape) != spec['shape'] or str(tensor.dtype) != spec['dtype']:
                raise PackError('export tensor ABI mismatch')
            state[name] = tensor
    if set(state) != set(manifest['tensors']):
        raise PackError('export has missing tensors')
    # Tied-head aliases: reconstruct the alias keys over their source tensors
    # BEFORE the strict ABI check (a tied model's state_dict lists both keys).
    for alias, source in (manifest.get('tied_tensors') or {}).items():
        if source not in state or alias in manifest['tensors']:
            raise PackError('tied alias without its source tensor: ' + alias)
        state[alias] = state[source]
    if model is not None:
        expected_model = model.state_dict()
        if set(expected_model) != set(state) or any(t.dtype != state[n].dtype or t.shape != state[n].shape
                                                  for n,t in expected_model.items()):
            raise PackError('inference model ABI differs from export')
        model.load_state_dict(state, strict=True)
        if manifest.get('inference_policy'):
            configure_inference_model(model, manifest['inference_policy'])
        else:
            apply_logit_scale_policy(model, None)   # no policy = no bound: a bounded reader is refused
    return state


def coverage_from_model(model, *, run_id, generation, model_config_sha256,
                        experts, constant_names=(), require_ternary_24=True):
    """Author coverage from the INFERENCE model, independently of relay contents.

    experts names every wire key and its ordered {name, shape, alpha_index}
    projection specs. No automatic name-based exclusion of adapters or buffers.
    If inference disables private adapters, construct its adapter-free model
    first; otherwise the coverage gate correctly refuses their missing state.
    """
    state = model.state_dict()
    if any(not isinstance(t, torch.Tensor) for t in state.values()):
        raise PackError('non-tensor model extra state needs explicit serialization')
    if not set(constant_names).issubset(dict(model.named_buffers())):
        raise PackError('only explicit model buffers may be immutable constants')
    constants = {name: state[name].detach().cpu().clone() for name in constant_names}
    for specs in experts.values():
        for spec in specs:
            if spec['name'] not in state or list(state[spec['name']].shape) != spec['shape']:
                raise PackError('expert geometry does not match inference model')
    return dict(run_id=run_id, generation=generation, model_config_sha256=model_config_sha256,
                tensors={name: dict(shape=list(t.shape), dtype=str(t.dtype)) for name, t in state.items()},
                experts=experts, constants={name: _raw_sha(t) for name,t in constants.items()},
                require_ternary_24=bool(require_ternary_24)), constants


def tied_state_aliases(model):
    """``{alias_key: source_key}`` for state_dict keys that share storage with
    another parameter (the tied LM head): the alias is never a coverage tensor."""
    aliases={}
    if not getattr(getattr(model,'config',None),'tie_word_embeddings',False):
        return aliases
    embed=getattr(model,'embed',None);head=getattr(model,'lm_head',None)
    if embed is not None and head is not None and getattr(head,'weight',None) is getattr(embed,'weight',None):
        aliases['lm_head.weight']='embed.weight'
    return aliases


def coverage_state_names(state_names, coverage):
    """The state_dict keys a coverage must name: every key minus the tied aliases."""
    return set(state_names)-set((coverage.get('tied_tensors') or {}).keys())


def coverage_for_mesh_model(model, *, run_id, generation, model_config_sha256, attention_mode='dense'):
    """Derive expert geometry and QB alias mapping from the real MeshModel.

    Works on meta tensors and does not initialize a GPU or read tensor values.
    The caller must require the production GDN2 backend; a reference fallback
    has different keys and is not an acceptable production census.
    """
    state = model.state_dict()
    layer_indices = [i for i,c in enumerate(model.config.hybrid_override_pattern) if c == 'E']
    experts, aliases = {}, {}
    for ordinal, layer in enumerate(layer_indices):
        for expert in range(model.config.n_routed_experts):
            root = f'layers.{layer}.experts.{expert}'
            projections = ['up', 'gate', 'down'] if root+'.gate_proj.weight' in state else ['up', 'down']
            specs=[]
            for alpha, projection in enumerate(projections):
                name=root+'.'+projection+'_proj.weight'
                if name not in state:
                    raise PackError('inference factory omitted expert: '+name)
                specs.append(dict(name=name,shape=list(state[name].shape),alpha_index=alpha))
            experts[f'moe{ordinal}.expert{expert}']=specs
        qb=f'layers.{layer}.router.qb_beta'
        if qb in state:
            aliases[f'qb_beta.moe{ordinal}']=qb
    coverage, constants = coverage_from_model(model,run_id=run_id,generation=generation,
        model_config_sha256=model_config_sha256,experts=experts,constant_names=())
    assert not constants
    coverage['trunk_names']=aliases
    coverage['ternary24_contract']='pair8'
    coverage['census_origin']='mesh.model.hybrid.MeshModel.state_dict'
    coverage['parameter_names']=sorted(dict(model.named_parameters()))
    if model.config.recurrent_backend == 'eda':
        from mesh.model.eda import EDALayer
        from mesh.model.gdn2 import GatedDeltaNet2Layer
        recurrent = [layer for layer in model.layers if isinstance(layer, (EDALayer, GatedDeltaNet2Layer))]
        coverage['mixer_census'] = dict(recurrent=len(recurrent),
            eda=sum(isinstance(layer, EDALayer) for layer in recurrent),
            swa=model.config.hybrid_override_pattern.count('W'),
            msa=model.config.hybrid_override_pattern.count('*'))
    # Tied head (WP3): state_dict() lists lm_head.weight as a second key over
    # embed.weight's storage; the trunk lane only ever ships embed.weight, so
    # the alias is not a coverage tensor -- it is recorded and re-bound on load.
    coverage['tied_tensors']=tied_state_aliases(model)
    for alias in coverage['tied_tensors']:
        coverage['tensors'].pop(alias, None)
    coverage['inference_policy'] = mesh_inference_policy(model, attention_mode=attention_mode)
    return coverage


_FACTOR_NAMES = ('index_q_down', 'index_q_up', 'index_k_down', 'index_k_up')
_READINESS_NAMES = ('_sparse_readiness_ready', '_sparse_readiness_streak',
    '_sparse_readiness_activation_step', '_sparse_readiness_recall_ema',
    '_sparse_readiness_mass_ema', '_sparse_readiness_new_observations')


def mesh_inference_policy(model, *, attention_mode='dense'):
    """An explicit inference representation, never recovered training metadata.

    Complete weights do not prove selector quality. Dense is conservative;
    sparse is an explicit caller choice and its ready bit means permitted by
    this inference policy, not measured training recall. No optimizer resume.
    """
    if attention_mode not in ('dense', 'sparse'):
        raise PackError('inference attention mode must be dense or sparse')
    from mesh.runtime.indexer_bundle import indexer_layers
    indexers=[prefix for prefix,_ in indexer_layers(model)]
    zero_bias=[]
    router_family = any(getattr(m, 'router_avg_family', False) for m in model.modules())
    for prefix,module in model.named_modules():
        if hasattr(module,'expert_bias') and getattr(module,'load_balancing',None)=='quantile':
            zero_bias.append(prefix+'.expert_bias')
    # router_avg family (NEXT.md section 3, design ruling 2026-09-19 18:50Z): the
    # adaptive balancing bias is a router-family trunk tensor, averaged fleet-wide
    # with the gates; the export carries the AVERAGED bias like any router
    # parameter. The retired zero-fill policy (delta's exports) stays readable in
    # configure_inference_model / export_init, never re-emitted.
    onorm = dict(eps=getattr(getattr(model, 'config', None), 'gdn2_onorm_eps', 1e-6),
                 rms_floor=getattr(getattr(model, 'config', None), 'gdn2_onorm_rms_floor', 0.0))
    from mesh.model.gdn2_limits import recurrent_payload
    recurrent = recurrent_payload(getattr(model, 'config', None))
    return dict(schema='mesh-inference-policy:1',attention_mode=attention_mode,
        **({'recurrent': recurrent} if recurrent else {}),
        **({'gdn2_onorm': onorm} if onorm != _gdn2_onorm_record() else {}),
        private_adapters=False,optimizer_resume=False,
        routed_expert_representation='decoded_canonical_bf16_no_requantization',indexer_prefixes=indexers,
        quantile_unused_zero_bias=zero_bias,
        **(dict(router_weight_source='trunk_router_avg', router_bias_source='trunk_router_avg',
                router_bias_policy=ROUTER_BIAS_AVERAGED)
           if router_family else {}),
        readiness_semantics='explicit_inference_permission_not_recovered_training_observations',
        # MESH_LOGIT_SCALE_MAX (mesh/model/norm_gain.py): the trunk lane exports the RAW
        # final_norm.logit_scale_log byte-exact; the bound rides here and every reader
        # applies it (apply_logit_scale_policy). Absent when no bound is sealed.
        **({LOGIT_SCALE_MAX_POLICY_KEY: float(model._logit_scale_max)}
           if getattr(model, '_logit_scale_max', None) is not None else {}))


def apply_logit_scale_policy(model, policy, *, install=True):
    """Apply the export's recorded logit-scale bound to a loaded model (refuses a
    reader MESH_LOGIT_SCALE_MAX that disagrees with it, or a bound without the scalar;
    ``install=False`` validates only)."""
    from mesh.model.norm_gain import apply_logit_scale_bound
    try:
        return apply_logit_scale_bound(model, (policy or {}).get(LOGIT_SCALE_MAX_POLICY_KEY),
                                       source='the export inference policy', install=install)
    except ValueError as exc:
        raise PackError(str(exc)) from exc


ROUTER_BIAS_AVERAGED = 'averaged'                              # epsilon: the family carries the bias
ROUTER_BIAS_LEGACY_ZERO_FILL = 'zero_filled_local_adaptive_bias'  # delta exports: read-only compatibility


def router_bias_policy(policy):
    """'averaged' | 'zero_filled' | None for an inference policy document.

    None: the export does not use the router_avg family (legacy or FAA router).
    Raises PackError for a family export whose bias policy is neither the
    current averaged form nor delta's zero-fill form."""
    policy = policy or {}
    if policy.get('router_weight_source') != 'trunk_router_avg':
        return None
    source = policy.get('router_bias_source')
    if source == ROUTER_BIAS_LEGACY_ZERO_FILL and policy.get('router_bias_policy') in (None, 'zero_filled'):
        return 'zero_filled'
    if source == 'trunk_router_avg' and policy.get('router_bias_policy') == ROUTER_BIAS_AVERAGED:
        return ROUTER_BIAS_AVERAGED
    raise PackError('router_avg export names an unknown router bias policy')


def drop_carried_zero_fill(derived, policy, carried):
    """Quantile balancing on the router family: the policy names each router's inert
    expert_bias under quantile_unused_zero_bias, but the production router_avg family
    also carries expert_bias as a trunk tensor (the T3 family layout), so the trunk lane
    already wrote it and the zero-fill was a duplicate that failed every export
    (zeta b134/b135). A tensor a lane carried keeps the carried value; only the
    zero-fill category is dropped, any other derived duplicate still fails."""
    names = set((policy or {}).get('quantile_unused_zero_bias') or ()) & set(carried)
    return {name: t for name, t in derived.items() if name not in names}


def derive_inference_state(coverage, header, factors):
    policy=coverage.get('inference_policy')
    if not policy:return {}
    if policy.get('schema')!='mesh-inference-policy:1' or policy.get('attention_mode') not in ('dense','sparse'):
        raise PackError('unsupported inference policy')
    expected=coverage['tensors']; result={}
    def filled(name,value):
        if name not in expected:raise PackError('inference policy names unknown state: '+name)
        spec=expected[name]
        result[name]=torch.full(spec['shape'],value,dtype=getattr(torch,spec['dtype'].removeprefix('torch.')))
    for name in policy['quantile_unused_zero_bias']:
        filled(name,0)
    prefixes=policy['indexer_prefixes']
    expected_factors={prefix+'.'+f+'.weight' for prefix in prefixes for f in _FACTOR_NAMES}
    if prefixes and (header is None or factors is None or set(factors)!=expected_factors):
        raise PackError('inference policy requires complete committed indexer bundle')
    for prefix in prefixes:
        for factor in _FACTOR_NAMES:
            name=prefix+'.'+factor+'_active'
            result[name]=factors[prefix+'.'+factor+'.weight'].clone()
        for suffix,value in (('_indexer_active_step',header['step']),('_indexer_active_term',header['term']),('_indexer_active_valid',True)):
            filled(prefix+'.'+suffix,value)
        sparse=policy['attention_mode']=='sparse'
        # These fields are inert in eval except ready, which controls the
        # explicit dense/sparse policy. No invented EMA quality measurement.
        for suffix in _READINESS_NAMES:
            value = sparse if suffix=='_sparse_readiness_ready' else (-1 if suffix=='_sparse_readiness_activation_step' else 0)
            filled(prefix+'.'+suffix,value)
    return result


def configure_inference_model(model, policy):
    """Apply non-state_dict evaluation flags; loading tensors alone is incomplete."""
    # the logit-scale bound: validated here, installed only once the whole policy matched
    bound=apply_logit_scale_policy(model, policy, install=False)
    expected=mesh_inference_policy(model,attention_mode=policy['attention_mode'])
    expected.pop(LOGIT_SCALE_MAX_POLICY_KEY, None)
    if bound is not None:expected[LOGIT_SCALE_MAX_POLICY_KEY]=bound
    given={k:v for k,v in policy.items() if not str(k).startswith('_')}   # operator notes never carry policy
    # start025 (LAUNCH_CEREMONY row 131): an adaptive-bias router keeps a per-box load-balancing bias no relay lane
    # carries; the relay-side export names exactly those biases as explicit zero-filled inference state (the same
    # mechanism the quantile router uses). Accept that explicit choice for the routers this model has, nothing else.
    adaptive=sorted(prefix+'.expert_bias' for prefix,module in model.named_modules()
                    if hasattr(module,'expert_bias') and getattr(module,'load_balancing',None)=='adaptive_bias')
    if adaptive and expected.get('quantile_unused_zero_bias')==[] and sorted(given.get('quantile_unused_zero_bias') or [])==adaptive:
        expected=dict(expected,quantile_unused_zero_bias=list(given['quantile_unused_zero_bias']))
    bias_policy = router_bias_policy(given)
    if bias_policy == 'zero_filled':
        # delta's legacy exports (read-only compatibility): the family's bias was
        # box-local then and exported as explicit zero-filled inference state.
        if sorted(given.get('quantile_unused_zero_bias', [])) != adaptive:
            raise PackError('legacy router_avg export must zero-fill exactly the adaptive biases')
        expected = dict(expected, router_weight_source='trunk_router_avg',
                        router_bias_source=ROUTER_BIAS_LEGACY_ZERO_FILL,
                        quantile_unused_zero_bias=list(given['quantile_unused_zero_bias']))
        expected.pop('router_bias_policy', None)
        if 'router_bias_policy' in given:
            expected['router_bias_policy'] = given['router_bias_policy']
    elif bias_policy == ROUTER_BIAS_AVERAGED:
        # The averaged bias is a trunk tensor: it is loaded, never derived.
        if set(given.get('quantile_unused_zero_bias', [])) & set(adaptive):
            raise PackError('averaged router bias policy must not zero-fill an adaptive bias')
        expected = dict(expected, router_weight_source='trunk_router_avg', router_bias_source='trunk_router_avg',
                        router_bias_policy=ROUTER_BIAS_AVERAGED)
    # Recurrent kernel pins describe training execution, not the inference ABI.
    # Preserve the serialized policy and all semantic fields for integrity checks.
    expected_semantics, given_semantics = dict(expected), dict(given)
    for row in (expected_semantics, given_semantics):
        if 'recurrent' in row:
            row['recurrent'] = {k: v for k, v in row['recurrent'].items() if k != 'eda_kernel_backend'}
    if expected_semantics != given_semantics:
        raise PackError('inference model policy differs from export')
    apply_logit_scale_policy(model, policy)
    if bias_policy is not None:
        # Family ABI without the training env: fp32 gate + fp32 bias, fp32 logits.
        for module in model.modules():
            if hasattr(module, 'expert_bias') and getattr(module, 'load_balancing', None) in ('adaptive_bias', 'quantile'):
                module.fp32_logits = True
                gate = getattr(module, 'gate', None)
                if gate is not None and getattr(gate, 'weight', None) is not None and gate.weight.dtype != torch.float32:
                    gate.weight.data = gate.weight.data.float()
                with torch.no_grad():
                    if module.expert_bias.dtype != torch.float32:
                        module.expert_bias.data = module.expert_bias.data.float()
                    if bias_policy == 'zero_filled':
                        module.expert_bias.zero_()
    from mesh.runtime.indexer_bundle import indexer_layers
    from mesh.model.expert import ExpertMLP, SwiGLUExpertMLP
    from mesh.model.ternary_expert import TernaryExpertMLP, TernarySwiGLUExpertMLP
    for layer in model.layers:
        if not hasattr(layer, 'experts'):continue
        for index, expert in enumerate(layer.experts):
            if isinstance(expert, (TernaryExpertMLP, TernarySwiGLUExpertMLP)):
                cls=SwiGLUExpertMLP if hasattr(expert,'gate_proj') else ExpertMLP
                with torch.device('meta'):
                    replacement=cls(expert.up_proj.in_features,expert.up_proj.out_features)
                for name in ('up_proj','gate_proj','down_proj'):
                    if not hasattr(expert,name):continue
                    src=getattr(expert,name)
                    with torch.device('meta'):
                        linear=torch.nn.Linear(src.in_features,src.out_features,bias=src.bias is not None,dtype=src.weight.dtype)
                    linear.weight=src.weight;linear.bias=src.bias
                    setattr(replacement,name,linear)
                layer.experts[index]=replacement
    for _,module in indexer_layers(model):
        module.set_indexer_bundle_mode(True)
        module._dense_warmup_active = policy['attention_mode']=='dense'
        module._sparse_readiness_ready.fill_(policy['attention_mode']=='sparse')
    model.eval()


def verify_faa_commit_bundle(payload, status):
    """Bind a fetched bundle to the authenticated committed status response."""
    from mesh.runtime.indexer_bundle import unpack_bundle
    header,tensors=unpack_bundle(payload)
    if not status.get('initialized') or (header['term'],header['step']) != (0,int(status['version'])):
        raise PackError('FAA committed bundle version mismatch')
    layout=[[n,list(t.shape)] for n,t in sorted(tensors.items())]
    layout_sha=hashlib.sha256(canonical_json(layout)).hexdigest()
    anchor=hashlib.sha256(layout_sha.encode())
    for name in sorted(tensors):
        if tensors[name].dtype != torch.bfloat16:raise PackError('FAA committed bundle must be BF16')
        anchor.update(tensors[name].contiguous().view(torch.uint8).numpy().tobytes())
    if anchor.hexdigest()!=status.get('base_weights_sha256') or layout_sha!=status.get('layout_hash'):
        raise PackError('FAA committed bundle anchor/layout mismatch')
    return header,tensors



def export_compact_model(**kwargs):
    """Atomic inference-only save of native packed expert and BF16 trunk bytes.

    Full stream validation includes decoded tensor geometry/finite/2:4 checks,
    but no decoded BF16 expert file is written. Shares immutable pack blobs by
    hardlink when possible, copies otherwise. No optimizer or trainer state.
    """
    return export_model(**kwargs,_compact=True)


def load_compact_export(directory, model=None, *, _verify_only=False, _expert_sink=None):
    """Independent compact loader; reconstructs canonical tensors, never trains."""
    from types import SimpleNamespace
    directory=Path(directory)
    metadata=json.loads((directory/'manifest.json').read_text())
    if metadata.get('schema')!='mesh-relay-compact-export:1':raise PackError('unknown compact model schema')
    for relative,row in metadata['payload_files'].items():
        path=directory/relative
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()) or path.stat().st_size!=row['nbytes'] or sha256_file(path)!=row['sha256']:
            raise PackError('compact payload identity mismatch')
    _check_gdn2_onorm(metadata, (directory / 'model_config.json').read_bytes()
                     if 'model_config.json' in metadata['payload_files'] else None, model)
    coverage=json.loads((directory/'coverage.json').read_text())
    if hashlib.sha256(canonical_json(coverage)).hexdigest()!=metadata['coverage_sha256']:raise PackError('compact coverage identity mismatch')
    if metadata.get('inference_policy')!=coverage.get('inference_policy'):
        raise PackError('compact inference policy identity mismatch')
    if any(relative not in metadata['payload_files'] for relative in metadata.get('packed_experts',{}).values()):
        raise PackError('compact expert mapping lacks payload binding')
    layouts={int(p):SimpleNamespace(**row) for p,row in json.loads((directory/'layouts.json').read_text()).items()}
    state={} if model is None else model.state_dict()
    tied=coverage.get('tied_tensors') or {}
    if (metadata.get('tied_tensors') or {})!=tied:raise PackError('compact tied alias mismatch between manifest and coverage')
    if model is not None and (coverage_state_names(state,coverage)!=set(coverage['tensors']) or any(list(state[n].shape)!=spec['shape'] or str(state[n].dtype)!=spec['dtype'] for n,spec in coverage['tensors'].items())):
        raise PackError('inference model ABI differs from compact export')
    expert_names={s['name'] for specs in coverage['experts'].values() for s in specs}
    seen=set()
    def receive(values):
        for name,tensor in values.items():
            if name in seen:raise PackError('duplicate compact tensor')
            seen.add(name)
            if model is None and not _verify_only:state[name]=tensor
            elif model is None:pass
            elif _expert_sink is None or name not in expert_names:state[name].copy_(tensor)
    with tempfile.TemporaryDirectory(prefix='compact-verify-') as root:
        result=export_model(pack_dir=directory/'relay_pack',output=Path(root)/'verified',layouts=layouts,
            coverage=coverage,indexer_bundle=(directory/'indexer.bundle').read_bytes() if 'indexer.bundle' in metadata['payload_files'] else None,
            router_bundle=(directory/'router.bundle').read_bytes() if 'router.bundle' in metadata['payload_files'] else None,  # HOTPATCH 2026-09-18 relay_b
            constants=torch.load(directory/'constants.pt.copy',weights_only=True,map_location='cpu') if 'constants.pt.copy' in metadata['payload_files'] else None,
            model_config=(directory/'model_config.json').read_bytes() if 'model_config.json' in metadata['payload_files'] else None,
            _compact=True,_tensor_sink=receive,_expert_sink=_expert_sink,_inference_reader=True,
            _packed_sources={original:directory/relative for original,relative in metadata.get('packed_experts',{}).items()})
    if result['tensors']!=metadata['tensors'] or result['sources']!=metadata['sources']:
        raise PackError('compact reconstructed state identity mismatch')
    if result.get('logit_scale')!=metadata.get('logit_scale'):
        raise PackError('compact logit-scale bound record mismatch')
    if model is None and not _verify_only:
        for alias,source in tied.items():
            if source in state:state[alias]=state[source]
    if model is not None and metadata.get('inference_policy'):
        configure_inference_model(model,metadata['inference_policy'])
    elif model is not None:
        apply_logit_scale_policy(model, None)   # no policy = no bound: a bounded reader is refused
    return metadata if _verify_only else state



def load_compact_export_direct(directory, model):
    """Verify the same round trip, staging codes/scales/factors for
    ``install_exact_ternary_offload`` without re-quantizing effective weights.
    Carry-free projections retain the historical BF16 weight scale; carry
    projections require the exact canonical codes and FP32 scale.
    Trunk tensors are loaded normally. Expert payloads stay on the host until
    the resident bank is installed; the returned model is not yet executable.
    """
    from mesh.model.moe_offload import _exact_ternary_codes

    projections = {}

    def receive_expert(decoded, specs):
        factors = canonical_carry_factors(decoded.carry, specs)
        pos = 0
        for spec in specs:
            n = math.prod(spec['shape'])
            codes = decoded.codes[pos:pos+n].reshape(spec['shape']).clone()
            alpha = projection_alpha(decoded, specs, spec).clone()
            if spec['name'] not in factors and decoded.scale_rows is None:
                # Match the former materialize-then-install path, including
                # BF16 rounding and the all-zero projection's unit scale.
                codes, alpha = _exact_ternary_codes(
                    (codes.float() * alpha).bfloat16(), name=spec['name'])
            projections[spec['name']] = (
                codes, alpha,
                tuple(t.clone() for t in factors.get(spec['name'], ())),
            )
            pos += n

    load_compact_export(directory, model=model, _expert_sink=receive_expert)
    # Inference policy may replace ternary modules, so attach after validation.
    for name, payload in projections.items():
        model.get_submodule(name.removesuffix('.weight'))._canonical_export = payload
    return model


def verify_compact_export(directory):
    """Streaming verification; retains at most one decoded group, not full model."""
    result = load_compact_export(directory,_verify_only=True)
    verify_published_experts(directory)
    return result


def pack_compact_expert_frame(raw, *, artifact=None, decoded=None):
    from mesh.runtime.async_expert_state import ExpertStateArtifact
    from mesh.runtime.federated_relora_state import decode_federated_expert_state
    from mesh.runtime.compression.ternary24_wire import pack_ternary24_pairs
    a=artifact or ExpertStateArtifact.from_bytes(raw);m=a.manifest
    d=decoded or decode_federated_expert_state(a.payload,torch.empty(0,dtype=torch.int8),expected_kind='keyframe',expected_base_version=-1,expected_new_version=m.new_version,expected_state_checksum=m.new_checksum,device='cpu')
    payload=pack_ternary24_pairs(d.codes).numpy().tobytes()
    carry_bytes=d.carry.contiguous().view(torch.uint8).numpy().tobytes()
    payload += carry_bytes
    header=dict(schema='compact-expert-pair9:2',manifest=m.to_wire_dict(),numel=d.codes.numel(),
        carry_numel=d.carry.numel(),carry_dtype='bfloat16',
        alphas=d.alphas.tolist(),contribution_sequences=d.contribution_sequences.tolist(),
        scale_version=d.scale_version,restart_after_apply=d.restart_after_apply,
        original_frame_sha256=hashlib.sha256(raw).hexdigest(),payload_sha256=hashlib.sha256(payload).hexdigest())
    if d.scale_rows is not None:
        header['scale_rows'] = list(d.scale_rows)
        header['scale_format'] = 1
    result=canonical_json(header)+b'\n'+payload
    if unpack_compact_expert_frame(result)!=raw:raise PackError('compact pair frame does not reconstruct original identity')
    return result


def parse_compact_expert_frame(raw):
    """Validate either compact frame version and split pair9 bytes from carry.

    Keep this framing check shared with consumers that decode pair9 directly
    into a resident bank instead of reconstructing the original wire frame.
    """
    try:line,payload=raw.split(b'\n',1);h=json.loads(line)
    except (ValueError,TypeError) as exc:raise PackError('invalid compact expert header') from exc
    n=h.get('numel')
    schema=h.get('schema')
    carry_numel=h.get('carry_numel',0) if schema=='compact-expert-pair9:2' else 0
    if (schema not in {'compact-expert-pair9:1','compact-expert-pair9:2'}
            or type(n) is not int or n<=0 or n%8
            or type(carry_numel) is not int or carry_numel<0
            or (schema=='compact-expert-pair9:2' and h.get('carry_dtype')!='bfloat16')
            or len(payload)!=(n//8*9+7)//8+carry_numel*2
            or hashlib.sha256(payload).hexdigest()!=h.get('payload_sha256')):
        raise PackError('invalid compact expert geometry or checksum')
    code_bytes=(n//8*9+7)//8
    if schema=='compact-expert-pair9:1':
        carry=torch.tensor(h['carry'],dtype=torch.bfloat16)
    else:
        carry=(torch.frombuffer(bytearray(payload[code_bytes:]),dtype=torch.bfloat16)
               if carry_numel else torch.empty(0,dtype=torch.bfloat16))
    return h, payload[:code_bytes], carry


def unpack_compact_expert_frame(raw):
    from mesh.runtime.async_expert_state import ExpertStateArtifact,ExpertStateManifest
    from mesh.runtime.federated_relora_state import encode_federated_expert_state
    from mesh.runtime.compression.ternary24_wire import unpack_ternary24_pairs

    h,payload,carry=parse_compact_expert_frame(raw)
    codes=unpack_ternary24_pairs(torch.frombuffer(bytearray(payload),dtype=torch.uint8),h['numel'])
    m=ExpertStateManifest.from_wire_dict(h['manifest'])
    if m.kind!='keyframe':raise PackError('compact expert must be absolute')
    encoded=encode_federated_expert_state(torch.empty(0,dtype=torch.int8),codes,
        torch.tensor(h['alphas'],dtype=torch.float32),carry,
        kind='keyframe',base_version=-1,new_version=m.new_version,scale_version=h['scale_version'],
        scale_rows=tuple(h['scale_rows']) if 'scale_rows' in h else None,
        contribution_sequences=torch.tensor(h['contribution_sequences'],dtype=torch.int64),restart_after_apply=h['restart_after_apply'])
    restored=ExpertStateArtifact(m,encoded.payload).to_bytes()
    if hashlib.sha256(restored).hexdigest()!=h['original_frame_sha256']:raise PackError('compact expert original identity mismatch')
    return restored


def write_model_export_census(model, directory, *, run_id, generation, attention_mode='dense'):
    """Called by genesis exporter with its resolved config; inference-only meta census."""
    from mesh.model.config import model_config_payload
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    config=canonical_json(model_config_payload(model.config))
    # The live trainer may already carry adapters or packed runtime wrappers.
    # Rebuild only the inference ABI on meta from its resolved actual config.
    from ops.fleet.export_model_census import generate
    coverage=generate(config,run_id=run_id,generation=generation,attention_mode=attention_mode)
    for name,data in (('model_config.json',config),('export_coverage.json',canonical_json(coverage))):
        target=directory/name;temp=directory/('.'+name+'.tmp')
        if target.exists() and target.read_bytes()!=data:raise PackError('genesis inference metadata identity conflict: '+name)
        temp.write_bytes(data)
        with temp.open('rb') as f:os.fsync(f.fileno())
        os.replace(temp,target)
    genesis=directory/'manifest.json'
    if genesis.exists():
        doc=json.loads(genesis.read_text())
        if doc.get('run_id')!=run_id:raise PackError('genesis metadata run mismatch')
        binding=dict(schema=1,generation=generation,model_config_sha256=coverage['model_config_sha256'],
            files={name:dict(size=(directory/name).stat().st_size,sha256=sha256_file(directory/name)) for name in ('model_config.json','export_coverage.json')})
        if doc.get('model_export_metadata') not in (None,binding):raise PackError('genesis export metadata fork')
        doc['model_export_metadata']=binding
        temp=directory/'.manifest.export.tmp';temp.write_bytes(canonical_json(doc))
        with temp.open('rb') as f:os.fsync(f.fileno())
        os.replace(temp,genesis)
    return dict(model_config_path=str(directory/'model_config.json'),coverage_path=str(directory/'export_coverage.json'),
        model_config_sha256=coverage['model_config_sha256'],tensor_count=len(coverage['tensors']),expert_count=len(coverage['experts']))



def compact_frontiers(directory):
    """Cheap frontier metadata; call streaming verifier first for a final ACK."""
    directory=Path(directory)
    metadata=json.loads((directory/'manifest.json').read_text())
    if metadata.get('schema')!='mesh-relay-compact-export:1':raise PackError('unknown compact model schema')
    pack_path=directory/'relay_pack'/'manifest.json'
    row=metadata['payload_files'].get('relay_pack/manifest.json')
    if not row or sha256_file(pack_path)!=row['sha256']:raise PackError('compact frontier manifest identity mismatch')
    pack=validate_manifest_document(json.loads(pack_path.read_text()),run_id=metadata['run_id'],generation=metadata['generation'])
    if pack['manifest_sha256']!=metadata['pack_manifest_sha256']:raise PackError('compact frontier pack binding mismatch')
    return dict(run_id=metadata['run_id'],generation=metadata['generation'],
        trunk={p:dict(version=r['version'],digest=r['digest']) for p,r in pack['trunk'].items()},
        experts={key:dict(version=r['base_version'],scale_version=r['scale_version'],checksum=r['state_checksum'],membership_epoch=r['membership_epoch'],writer_term=r['writer_term'],source_step=r.get('source_step')) for key,r in pack['experts'].items()},
        indexer=[dict(version=source['version'],term=source['term']) for source in metadata['sources'].values() if source['lane']=='indexer'])
