"""Experimental F11 bases retaining sparse A/E and exact packed transposes only.

Original packed orientations are reconstructed on demand, not cached. The
constructor keeps the same verified F11 representation and drops the redundant
copies only after both exact transposes exist. Production dispatch is unaffected.
"""
import torch
from . import fp4_expert_block_fast_sr as fx
class CompactSparseFp4Expert(fx.SparseFp4Expert):
    def __init__(self, up_codes, alpha_up, dn_codes, alpha_dn, *, dgrad_sr=True):
        super().__init__(up_codes, alpha_up, dn_codes, alpha_dn,
                         dgrad='f11', dgrad_sr=dgrad_sr)
        self.drop_reference_codes()

    def _reconstruct_packed(self, name):
        transpose = getattr(self, f'_{name}T_packed', None)
        if transpose is None:
            raise RuntimeError(f'{name}: exact packed transpose is unavailable')
        rows, columns = ((self.Din, self.W) if name == 'up'
                         else (self.W, self.Dout))
        packed = fx.load_extension().transpose_packed_e2m1(transpose, rows, columns)
        return packed.view(columns, rows // 2)

    @property
    def up_packed(self):
        packed = getattr(self, '_up_reference_packed', None)
        return packed if packed is not None else self._reconstruct_packed('up')

    @up_packed.setter
    def up_packed(self, value):
        self._up_reference_packed = value

    @property
    def dn_packed(self):
        packed = getattr(self, '_dn_reference_packed', None)
        return packed if packed is not None else self._reconstruct_packed('dn')

    @dn_packed.setter
    def dn_packed(self, value):
        self._dn_reference_packed = value

    def drop_reference_codes(self):
        """Verify before dropping; neither orientation is discarded on failure."""
        released = 0
        for name in ('up', 'dn'):
            packed = getattr(self, f'_{name}_reference_packed', None)
            reconstructed = self._reconstruct_packed(name)
            if packed is not None:
                if not torch.equal(packed, reconstructed):
                    raise RuntimeError(f'{name}: original codes differ from exact transpose')
                released += packed.numel() * packed.element_size()
        self._up_reference_packed = None
        self._dn_reference_packed = None
        return released
