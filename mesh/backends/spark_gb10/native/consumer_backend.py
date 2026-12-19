"""Explicit opt-in bucket factory. No stable or production defaults change."""
import functools,hashlib,importlib.util,os
from pathlib import Path
from .compact_bucket import CompactBucketBackend

QUALIFIED_BINARY_SHA256='376b3f0db33e7d427c847881a99f59b4a9ea4077bcd606bb79d4ecfbae85cdcf'

def _build_source163(*, original_only=False):
    # [consumer163] Build consumer.cu (with the tscale163 scale cache) from
    # source.  Mirrors backward/dense_batched.py's GB10 build law: pin CUDA
    # 13.0 before torch.utils.cpp_extension resolves CUDA_HOME at import.
    from .toolchain import require_cuda_home
    require_cuda_home()
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST','12.1a'); os.environ.setdefault('MAX_JOBS','1')
    cut=os.environ['MESH_CUTLASS_DIR']
    if not os.path.isdir(os.path.join(cut,'include','cutlass')):
        raise RuntimeError(f'CUTLASS tree not found at {cut} (set MESH_CUTLASS_DIR)')
    from torch.utils import cpp_extension
    r=Path(__file__).resolve().parent
    flags=['-O3','-DNDEBUG','-std=c++17','--expt-relaxed-constexpr','-DCUTLASS_VERSIONS_GENERATED','-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1','-DCUTLASS_ENABLE_GDC_FOR_SM100=1','-ftemplate-backtrace-limit=0','-Xcompiler=-fno-strict-aliasing']
    if original_only:
        flags.append('-DSPARK_ORIGINAL_AXES_ONLY=1')
    name='sparknet_s12_consumer_dgrad163_original' if original_only else 'sparknet_s12_consumer_dgrad163'
    return cpp_extension.load(name=name,sources=[str(r/'consumer.cu')],
      extra_include_paths=[str(r/'cutlass_overrides'),f'{cut}/include',f'{cut}/tools/util/include'],
      extra_cflags=['-O3','-std=c++17'],extra_ldflags=['-lcuda'],
      extra_cuda_cflags=flags,
      verbose=False)

@functools.lru_cache(None)
def load_extension():
    return _build_source163()

class ConsumerCompactBucketBackend(CompactBucketBackend):
    def __init__(self,parent,first,end):
        super().__init__(parent,first,end)
        self._consumer_extension=load_extension()
        self.max_decode_scratch_bytes=0
    def backward(self,dy,counts,which,step):
        seed=(0x13579BDF+step*1000003+self.first_expert_id*1009+(which=='dn')*17)&0xffffffff
        return self._consumer_extension.dense_dgrad_onchip_batched(
            dy.contiguous(),self.compact_weights[which],self.dims[which][1],
            self.alphas[which],seed,1009)
