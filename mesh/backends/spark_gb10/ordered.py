"""Ordered custom reductions selected only by the versioned Flex recipe."""
import torch
import triton
from . import ordered_kernels as dk

_enabled = False
_installed = False


class FixedLaunch:
    def __init__(self,kernel,indices,kind,original):
        self.kernel,self.indices,self.kind=kernel,indices,kind
        self.original = original
    @property
    def overwrites_output(self):
        # Fixed partials and the ordered final pass write every output element.
        # Atomic fallback still requires its caller's initial zeros.
        return _enabled
    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            if not _enabled:
                return self.original[grid](*args, **kwargs)
            args=list(args)
            if self.kind=='conv':
                c,r=args[5],args[6]
                sizes=[triton.cdiv(r,kwargs['BR'])]
            else:
                c,n=args[-5],args[-4]
                sizes=[triton.cdiv(n,128) if name in ('ZD','DZ') else triton.cdiv(c,128) for _,name in self.indices]
            reductions=[]
            for (idx,name),count in zip(self.indices,sizes):
                dest=args[idx]
                partial=torch.empty((count,*dest.shape),dtype=torch.float32,device=dest.device)
                args[idx]=partial
                reductions.append((partial,dest,count))
            self.kernel[grid](*args,**kwargs)
            for partial,dest,count in reductions:
                dk._reduce_fixed[(triton.cdiv(dest.numel(), 256),)](
                    partial, dest, dest.numel(), count, 256, enable_fp_fusion=False)
        return launch


class RowJoinLaunch(FixedLaunch):
    """A width tile owns DB/DC's original left-to-right row partial sum."""
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if not _enabled:
                return self.original[grid](*args, **kwargs)
            from .native.ordered_join import _join_rows
            args = list(args)
            n = args[-4]
            dest = args[7]
            count = triton.cdiv(n, 128)
            partial = torch.empty((count, *dest.shape), dtype=torch.float32, device=dest.device)
            args[7] = partial
            kwargs['num_stages'] = 1
            _join_rows[(count, 1, grid[2])](*args, **kwargs)
            dk._reduce_fixed[(triton.cdiv(dest.numel(), 256),)](
                partial, dest, dest.numel(), count, 256, enable_fp_fusion=False)
        return launch

def install():
    global _installed
    if _installed:
        return
    _installed = True
    # Deterministic PyTorch dispatch covers repeated-ID embedding index_add.
    # It cannot see custom Triton atomics; those are replaced explicitly.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    from .native import fused
    fused._expand_add_relu_zd_honly=FixedLaunch(dk._expand_add_relu_zd_honly_fixed,[(5,'ZD')],'expert',fused._expand_add_relu_zd_honly)
    fused._join_dualadapter_bwd_h400=RowJoinLaunch(dk._join_dualadapter_bwd_h400_fixed,[(7,'DZ'),(8,'DB'),(9,'DC')],'expert',fused._join_dualadapter_bwd_h400)
    fused._join_dualadapter_bwd_h=FixedLaunch(dk._join_dualadapter_bwd_h_fixed,[(7,'DZ'),(8,'DB')],'expert',fused._join_dualadapter_bwd_h)
    from .graph import eda
    kernels=list(eda._conv_kernels())
    kernels[3]=FixedLaunch(dk._dw_fixed,[(3,'DW')],'conv',kernels[3])
    eda._CONV_KERNELS=tuple(kernels)
    install_bar()


class FixedBarLaunch:
    def __init__(self, original):
        self.original = original

    @property
    def overwrites_output(self):
        return _enabled

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            if not _enabled:
                return self.original[grid](*args, **kwargs)
            args=list(args);layers,tokens=grid
            reductions=[]
            for idx,count in [(6,tokens),*[(23+i,layers) for i in range(args[41])]]:
                dest=args[idx];part=torch.empty((count,*dest.shape),device=dest.device,dtype=torch.float32)
                args[idx]=part;reductions.append((part,dest,count))
            dk._bar_inter_fixed[grid](*args,**kwargs)
            for part,dest,count in reductions:
                dk._reduce_fixed[(triton.cdiv(dest.numel(), 256),)](
                    part, dest, dest.numel(), count, 256, enable_fp_fusion=False)
        return launch

def install_bar():
    import os
    from .graph import triton_block_attn_res as bar
    os.environ['MESH_DETERMINISTIC_BLOCK_ATTN_RES']='1'
    bar._block_attn_res_inter_stats_backward_kernel=FixedBarLaunch(bar._block_attn_res_inter_stats_backward_kernel)



def select(enabled):
    global _enabled
    if enabled:
        install()
    _enabled = enabled


def selected():
    return _enabled
