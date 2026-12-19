"""Offline, deterministic selected-source import; never copies binary/cache data."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

REF = 'dfa733801ca946773e95139c23f57ffcec80668a'
ROOT = Path(__file__).resolve().parents[1]
NATIVE = {
    'packed/fp4_backend.py': 'fp4_backend.py',
    'packed/layer.py': 'layer.py',
    'packed/routing_kernels.py': 'routing_kernels.py',
    'forward/packed_forward.py': 'packed_forward.py',
    'forward/sparse_batched.py': 'sparse_batched.py',
    'forward/sparse_batched.cu': 'sparse_batched.cu',
    'backward/device_backward.py': 'device_backward.py',
    'backward/csrc/device_backward.cu': 'csrc/device_backward.cu',
    'backward/dense_batched.py': 'dense_batched.py',
    'backward/csrc/dense_batched.cu': 'csrc/dense_batched.cu',
    'packed_v2/fused.py': 'fused.py',
    'packed_v3/bucketed.py': 'bucketed.py',
    'packed_v4/pointer_routing.py': 'pointer_routing.py',
    'compact_dgrad/compact.py': 'compact.py',
    'compact_bucket/backend.py': 'compact_bucket.py',
    'compact_dgrad/onchip_consumer/consumer_backend.py': 'consumer_backend.py',
    'compact_dgrad/onchip_consumer/consumer.cu': 'consumer.cu',
    'checkpoint_compact/compact_block.py': 'compact_block.py',
    'adapter_fusion/fused_expand.py': 'fused_expand.py',
    'adapter_fusion/v2/fused_expand_v2.py': 'fused_expand_v2.py',
    'integration/kernels/vendor/compact_f11.py': 'compact_f11.py',
    'integration/kernels/vendor/fp4_expert_block_fast_sr.py': 'fp4_expert_block_fast_sr.py',
    'integration/kernels/vendor/csrc/sparse_fp4_expert_block_fast_sr.cu': 'csrc/sparse_fp4_expert_block_fast_sr.cu',
    'trunk_opt/fused_ce.py': 'fused_ce.py',
    'head_cache/cached_head.py': 'cached_head.py',
    'head_cache/csrc/lt_dx384.cu': 'csrc/lt_dx384.cu',
    'gdn_cast_epilogue/source/chunk_kda.py': 'chunk_kda.py',
    'msa_qstat/reference/qstat.py': 'qstat.py',
    'msa_selector/selector.py': 'msa_selector.py',
    'beta_wgrad/beta_wgrad.py': 'beta_wgrad.py',
    'compact_dgrad/onchip_consumer/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp': 'cutlass_overrides/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp',
}

def main(source):
    def read(path):
        return subprocess.check_output(['git', '-C', source, 'show', REF+':'+path])
    tracked = set(subprocess.check_output(['git', '-C', source, 'ls-tree', '-r', '--name-only', REF], text=True).splitlines())
    rows = []
    def save(src, dest, transform=lambda x:x):
        raw = read(src)
        data = transform(raw.decode()).encode()
        path = ROOT / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append(dict(source=src, destination=dest, source_sha256=hashlib.sha256(raw).hexdigest(),
                         packaged_sha256=hashlib.sha256(data).hexdigest()))
    # The graph's static Python dependency closure, including optional branches.
    # Protocol/optimizer modules retain main's namespace and implementation.
    prefix = 'integration/frozen_mesh/mesh/model/'
    pending = ['hybrid', 'config', 'eda', 'eda_kernels', 'eda_native244', 'doc_context']
    done = set()
    while pending:
        module = pending.pop()
        if module in done: continue
        src = prefix + module.replace('.', '/') + '.py'
        if src not in tracked: continue
        done.add(module)
        code = read(src).decode()
        for n in ast.walk(ast.parse(code)):
            if isinstance(n, ast.ImportFrom) and n.module:
                if n.module.startswith('mesh.model.'):
                    pending.append(n.module[len('mesh.model.'):])
                elif n.module == 'mesh.model':
                    pending.extend(a.name for a in n.names)
            elif isinstance(n, ast.Import):
                pending.extend(a.name[len('mesh.model.'):] for a in n.names if a.name.startswith('mesh.model.'))
    # Avoid vendoring a second authority/optimizer implementation. Such imports
    # are optional non-selected execution branches of the source graph.
    done = {m for m in done if not m.startswith(('federated_relora', 'moe_offload'))}
    for m in sorted(done):
        def graph(code):
            for name in sorted(done, key=len, reverse=True):
                code = re.sub(r'\bmesh\.model\.'+re.escape(name)+r'\b',
                              'mesh.backends.spark_gb10.graph.'+name, code)
            code = re.sub(r'from mesh\.model import (\w+)', lambda x:
                          'from mesh.backends.spark_gb10.graph import '+x[1] if x[1] in done else x[0], code)
            code = code.replace("(Path(__file__).resolve().parents[4] / 'gdn_cast_epilogue'\n            / 'source' / 'chunk_kda.py')", "(Path(__file__).resolve().parent.parent / 'native' / 'chunk_kda.py')")
            if m == 'attention':
                code = code.replace('F.pad(k, (0, 0, 0, 0, 0, 0, 0, pad))',
                                    'F.pad(k, (0, 0, 0, 0, 0, pad))')
                a = code.index('    try:\n        from fmha_sm100.sparse import build_k2q_csr\n', code.index('def _load_msa_qstat_backend'))
                b = code.index('\n\ndef _load_msa_fp4_indexer_backend', a)
                code = code[:a] + ('    from ..msa import build_k2q_csr\n'
                    '    from ..native import qstat\n'
                    '    return build_k2q_csr, qstat\n') + code[b:]
            return code
        save(prefix+m.replace('.', '/')+'.py', 'graph/'+m.replace('.', '/')+'.py', graph)
    modules = {Path(dest).stem for dest in NATIVE.values() if dest.endswith('.py')}
    for src, dest in NATIVE.items():
        if src not in tracked:
            raise ValueError('missing selected source: '+src)
        def native(code):
            code = re.sub(r'^sys\.path\.insert\([^\n]*\)\n', '', code, flags=re.M)
            code = code.replace('import compact_bucket.backend as _m337', 'from . import compact_bucket as _m337')
            code = code.replace('from compact_bucket.backend import', 'from .compact_bucket import')
            for name in sorted(modules, key=len, reverse=True):
                code = re.sub(r'(?m)^(\s*)from '+re.escape(name)+r' import ', r'\1from .'+name+' import ', code)
                code = re.sub(r'(?m)^(\s*)import '+re.escape(name)+r'(\s+as\s+\w+)?\s*$', r'\1from . import '+name+r'\2', code)
            # Build failure is fatal; no dependency on a research prebuilt.
            if dest == 'consumer_backend.py':
                start = code.index('def _load_prebuilt163():')
                stop = code.index('def _build_source163():', start)
                code = code[:start] + code[stop:]
                a = code.index('    try:\n        module=_build_source163()')
                b = code.index('\nclass ConsumerCompactBucketBackend', a)
                code = code[:a] + '    return _build_source163()\n' + code[b:]
            if dest in ('sparse_batched.py', 'dense_batched.py'):
                a = code.index('    prebuilt')
                b = code.index('    _pin_cuda_home()', a)
                code = code[:a] + code[b:]
            code = code.replace('os.environ.get("MESH_CUTLASS_DIR", os.path.expanduser("~/cutlass-4.3.6"))',
                                'os.environ["MESH_CUTLASS_DIR"]')
            code = code.replace("os.environ.get('MESH_CUTLASS_DIR',os.path.expanduser('~/cutlass-4.3.6'))",
                                "os.environ['MESH_CUTLASS_DIR']")
            return code
        save(src, 'native/'+dest, native)
    for dirname in ('graph', 'native'):
        (ROOT/dirname/'__init__.py').write_text('"""Selected best-tag execution sources; imported lazily by the backend."""\n')
    candidate = json.loads(read('integration/candidates.json'))['fine3_f7168_k10']
    (ROOT/'fine3.json').write_text(json.dumps(candidate, indent=2, sort_keys=True)+'\n')
    save('integration/census-runner-v2.py', 'reference/census_runner.py')
    manifest = dict(commit=REF, source_tree=source, ref='best', files=sorted(rows, key=lambda r:r['destination']),
                    candidate_source_sha256=hashlib.sha256(read('integration/candidates.json')).hexdigest(),
                    selected_candidate_sha256=hashlib.sha256((ROOT/'fine3.json').read_bytes()).hexdigest(),
                    transformations=['Isolated graph namespace; main protocol/optimizer imports retained.',
                        'Package-relative native imports; build consumer from source without binary fallback.',
                        'EDA stage-replay source path points inside this package.'],
                    license='Local mesh lineage; FLA chunk_kda retains SPDX MIT header. CUTLASS supplied as pinned build input with its BSD-3-Clause notice.')
    (ROOT/'TUNED_PROVENANCE.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    print('packaged', len(rows), 'sources;', sum((ROOT/r['destination']).stat().st_size for r in rows), 'bytes')

if __name__ == '__main__': main(sys.argv[1])
