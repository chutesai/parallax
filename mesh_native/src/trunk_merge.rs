//! Kernel #1 + Item 3 (`the guards lane` robust-statistics hooks):
//! Fused multithreaded streaming CSRC wire decoder, BLAKE2b-256 CID verifier,
//! deterministic non-FMA sparse trunk merger, tiled coordinate-wise robust
//! aggregator (`norm_clipped_mean`, `trimmed_mean`, `coord_median`), and HQ4
//! result tensor encoder/installer.
//!
//! 100% safe Rust. Zero intermediate per-offer dense/float32 allocations.
//! Deterministic reduction order: disjoint coordinate ranges run in parallel
//! across `workers` threads while each range folds offers in strict sequential
//! `0..K` order using separate IEEE-754 `f32` multiply and add (no FMA),
//! matching `mesh/runtime/trunk_syncer/merge.py` bit-for-bit.

use crate::wire_auth::blake2b_256_digest;

pub const CSRC_MAGIC: u32 = 0x4353_5243; // "CSRC"
pub const WIRE_VERSION: u16 = 2;
pub const MAX_BLOCK_SIZE: u32 = 65_535;
pub const MAX_KEYS: usize = 4096;
pub const SUMMARY_LEN: usize = 8;
pub const HQ4_QMAX: f32 = 7.0;
pub const HQ4_SCALE_FLOOR: f32 = 1e-12;
pub const LAYOUT_DENSE: u8 = 0;
pub const LAYOUT_SPARSE: u8 = 1;

// Error codes
pub const TRUNK_OK: i32 = 0;
pub const TRUNK_ERR_TRUNCATED: i32 = -1;
pub const TRUNK_ERR_MAGIC: i32 = -2;
pub const TRUNK_ERR_VERSION: i32 = -3;
pub const TRUNK_ERR_BLOCK_SIZE: i32 = -4;
pub const TRUNK_ERR_VALUE_BITS: i32 = -5;
pub const TRUNK_ERR_N_KEYS: i32 = -6;
pub const TRUNK_ERR_NONFINITE: i32 = -7;
pub const TRUNK_ERR_KEY_META: i32 = -8;
pub const TRUNK_ERR_PACKET_HDR: i32 = -9;
pub const TRUNK_ERR_SCALES: i32 = -10;
pub const TRUNK_ERR_OVERFLOW: i32 = -11;
pub const TRUNK_ERR_BITMAP_POPCOUNT: i32 = -12;
pub const TRUNK_ERR_INDEX_RANGE: i32 = -13;
pub const TRUNK_ERR_INDEX_DUP: i32 = -14;
pub const TRUNK_ERR_TAIL_PADDING: i32 = -15;
pub const TRUNK_ERR_TRAILING: i32 = -16;
pub const TRUNK_ERR_BINDING: i32 = -17;
pub const TRUNK_ERR_CID_MISMATCH: i32 = -18;
pub const TRUNK_ERR_BAD_ARG: i32 = -19;

/// Zero-copy slice descriptors for one validated packet inside a CSRC blob.
#[derive(Clone, Debug)]
pub struct PacketRef<'a> {
    pub sparse_flag: u8, // 0 = dense, 1 = u16 sparse, 2 = bitmap sparse
    pub k: usize,
    pub n_blocks: usize,
    pub numel: usize,
    pub block_size: usize,
    pub value_bits: u8,
    pub values_raw: &'a [u8],
    pub scales_raw: &'a [u8],  // empty if value_bits >= 16
    pub indices_raw: &'a [u8], // empty if sparse_flag == 0
}

#[derive(Clone, Debug)]
pub struct CsrcKeyRef<'a> {
    pub numel: usize,
    pub n_blocks: usize,
    pub lane: u8,
    pub fresh: PacketRef<'a>,
}

#[derive(Clone, Debug)]
pub struct CsrcRef<'a> {
    pub fragment_id: u32,
    pub boundary_index: u64,
    pub box_id: u32,
    pub geometry_hash: u64,
    pub semantic_hash: u64,
    pub block_size: usize,
    pub value_bits: u8,
    pub keys: Vec<CsrcKeyRef<'a>>,
    pub density: f64,
}

#[derive(Clone, Debug)]
pub struct ClassViewSpec {
    pub numel: usize,
    pub block_size: usize,
    pub value_bits: u8,
    pub wire_lane: u8,
    pub is_unit_domain: bool,
    pub key_offsets: Vec<usize>,
    pub key_numels: Vec<usize>,
    pub geometry_hash: u64,
    pub check_geometry_hash: bool,
}

#[derive(Clone, Debug)]
pub struct OfferBinding<'a> {
    pub check_binding: bool,
    pub fragment_id: u64,
    pub version: u64,
    pub box_id: u64,
    pub allowed_sem_hashes: &'a [u64],
    pub expected_blake2b: Option<[u8; 32]>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], i32> {
        if self.buf.len().saturating_sub(self.pos) < n {
            return Err(TRUNK_ERR_TRUNCATED);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, i32> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn u16_le(&mut self) -> Result<u16, i32> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    #[inline]
    fn u32_le(&mut self) -> Result<u32, i32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    fn u64_le(&mut self) -> Result<u64, i32> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
}

/// Convert IEEE-754 binary16 (u16 bits) to f32 (exact bit-for-bit match with NumPy float16->float32).
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1f;
    let frac = (h as u32) & 0x03ff;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut f = frac;
            let mut e: u32 = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Read element `idx` (0-based across flattened `[n_blocks, k]`) from `values_raw` as i8 (for 4/8-bit)
/// or f32 (for 16/32-bit).
#[inline(always)]
fn read_int_val(values_raw: &[u8], value_bits: u8, flat_idx: usize) -> i8 {
    if value_bits == 4 {
        let b = values_raw[flat_idx >> 1];
        if (flat_idx & 1) == 0 {
            ((b << 4) as i8) >> 4
        } else {
            (b as i8) >> 4
        }
    } else {
        values_raw[flat_idx] as i8
    }
}

#[inline(always)]
fn read_f32_val(values_raw: &[u8], value_bits: u8, flat_idx: usize) -> f32 {
    if value_bits == 16 {
        let off = flat_idx * 2;
        f16_bits_to_f32(u16::from_le_bytes([values_raw[off], values_raw[off + 1]]))
    } else {
        let off = flat_idx * 4;
        f32::from_le_bytes([
            values_raw[off],
            values_raw[off + 1],
            values_raw[off + 2],
            values_raw[off + 3],
        ])
    }
}

#[inline(always)]
fn read_scale_f32(scales_raw: &[u8], blk: usize) -> f32 {
    let off = blk * 4;
    f32::from_le_bytes([
        scales_raw[off],
        scales_raw[off + 1],
        scales_raw[off + 2],
        scales_raw[off + 3],
    ])
}

/// 4-bit two's complement signed lookup table (low/high nibble 0..15 -> exact f32 in -8..7).
const I4_F32_LUT: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
];

/// Exact non-FMA `acc + (v * s)` matching Python `_fold`:
/// `scaled = vals * np.float32(scale); acc.index_add_(0, pos, scaled)`.
/// Note: Rust never emits contracted FMA for `a + b * c` (only for `.mul_add()`),
/// verified bit-for-bit against PyTorch/NumPy in `tests/test_native_kernels_parity.py`.
#[inline(always)]
fn fold_add_no_fma(acc: f32, v: f32, s: f32) -> f32 {
    acc + (v * s)
}

/// Parse and strictly validate one `_decode_packet` frame inside a CSRC blob.
/// Uses a reusable generation-stamped `seen_gen` array for O(k) duplicate checking
/// with zero per-block sorting allocations.
fn parse_packet<'a>(
    r: &mut Reader<'a>,
    numel: usize,
    n_blocks: usize,
    block_size: usize,
    value_bits: u8,
    seen_gen: &mut Vec<u32>,
    gen_counter: &mut u32,
) -> Result<PacketRef<'a>, i32> {
    let sparse_flag = r.u8()?;
    let k = r.u16_le()? as usize;
    if sparse_flag > 2 {
        return Err(TRUNK_ERR_PACKET_HDR);
    }
    let sparse = sparse_flag != 0;
    if k < 1 || k > block_size {
        return Err(TRUNK_ERR_PACKET_HDR);
    }
    if !sparse && k != block_size {
        return Err(TRUNK_ERR_PACKET_HDR);
    }
    let count = n_blocks.checked_mul(k).ok_or(TRUNK_ERR_TRUNCATED)?;

    let val_bytes = match value_bits {
        4 => (count + 1) / 2,
        8 => count,
        16 => count.checked_mul(2).ok_or(TRUNK_ERR_TRUNCATED)?,
        32 => count.checked_mul(4).ok_or(TRUNK_ERR_TRUNCATED)?,
        _ => return Err(TRUNK_ERR_VALUE_BITS),
    };
    let values_raw = r.take(val_bytes)?;

    // Check finiteness for f16/f32 values.
    if value_bits == 16 {
        for c in values_raw.chunks_exact(2) {
            if !f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])).is_finite() {
                return Err(TRUNK_ERR_NONFINITE);
            }
        }
    } else if value_bits == 32 {
        for c in values_raw.chunks_exact(4) {
            if !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite() {
                return Err(TRUNK_ERR_NONFINITE);
            }
        }
    }

    let scales_raw = if value_bits < 16 {
        let sbytes = n_blocks.checked_mul(4).ok_or(TRUNK_ERR_TRUNCATED)?;
        let sr = r.take(sbytes)?;
        for b in 0..n_blocks {
            let sc = read_scale_f32(sr, b);
            if !sc.is_finite() || sc < 0.0 {
                return Err(TRUNK_ERR_SCALES);
            }
            // Overflow gate: max(|val|) * scale <= f32::MAX (exact match with csrda_wire).
            // Fast check: only if scale > f32::MAX / 128.0 can an int8/int4 product overflow!
            if (sc as f64) * 128.0 > (f32::MAX as f64) {
                let base = b * k;
                let mut absmax: i32 = 0;
                for j in 0..k {
                    let v = (read_int_val(values_raw, value_bits, base + j) as i32).abs();
                    if v > absmax {
                        absmax = v;
                    }
                }
                if (absmax as f64) * (sc as f64) > (f32::MAX as f64) {
                    return Err(TRUNK_ERR_OVERFLOW);
                }
            }
        }
        sr
    } else {
        &[]
    };

    let valid_tail = numel - (n_blocks - 1) * block_size;
    let indices_raw = if sparse_flag == 2 {
        // Bitmap form: n_blocks * ceil(block_size / 8) bytes, little bit order
        let nbytes_per_block = (block_size + 7) / 8;
        let bbytes = n_blocks
            .checked_mul(nbytes_per_block)
            .ok_or(TRUNK_ERR_TRUNCATED)?;
        let br = r.take(bbytes)?;
        let full_bytes = block_size / 8;
        let rem_bits = block_size % 8;
        let rem_mask: u8 = if rem_bits == 0 {
            0
        } else {
            (1u8 << rem_bits) - 1
        };
        for b in 0..n_blocks {
            let row = &br[b * nbytes_per_block..(b + 1) * nbytes_per_block];
            let mut pop: usize = 0;
            for &byte in &row[..full_bytes] {
                pop += byte.count_ones() as usize;
            }
            if rem_bits > 0 {
                pop += (row[full_bytes] & rem_mask).count_ones() as usize;
            }
            if pop != k {
                return Err(TRUNK_ERR_BITMAP_POPCOUNT);
            }
        }
        // Tail padding check on last block
        if valid_tail < block_size {
            let row = &br[(n_blocks - 1) * nbytes_per_block..n_blocks * nbytes_per_block];
            let base = (n_blocks - 1) * k;
            let mut entry_j = 0usize;
            for byte_idx in 0..nbytes_per_block {
                let mut byte = row[byte_idx];
                if byte_idx == full_bytes && rem_bits > 0 {
                    byte &= rem_mask;
                }
                while byte != 0 {
                    let tz = byte.trailing_zeros() as usize;
                    let local_pos = byte_idx * 8 + tz;
                    if local_pos < block_size {
                        if local_pos >= valid_tail {
                            let is_zero = if value_bits < 16 {
                                read_int_val(values_raw, value_bits, base + entry_j) == 0
                            } else {
                                read_f32_val(values_raw, value_bits, base + entry_j) == 0.0
                            };
                            if !is_zero {
                                return Err(TRUNK_ERR_TAIL_PADDING);
                            }
                        }
                        entry_j += 1;
                    }
                    byte &= byte - 1;
                }
            }
        }
        br
    } else if sparse_flag == 1 {
        let ibytes = count.checked_mul(2).ok_or(TRUNK_ERR_TRUNCATED)?;
        let ir = r.take(ibytes)?;
        if seen_gen.len() < block_size {
            seen_gen.resize(block_size, 0);
        }
        for b in 0..n_blocks {
            *gen_counter = gen_counter.wrapping_add(1);
            if *gen_counter == 0 {
                seen_gen.fill(0);
                *gen_counter = 1;
            }
            let g = *gen_counter;
            let base = b * k;
            let is_last_tail = b + 1 == n_blocks && valid_tail < block_size;
            for j in 0..k {
                let off = (base + j) * 2;
                let idx = u16::from_le_bytes([ir[off], ir[off + 1]]) as usize;
                if idx >= block_size {
                    return Err(TRUNK_ERR_INDEX_RANGE);
                }
                if k > 1 {
                    if seen_gen[idx] == g {
                        return Err(TRUNK_ERR_INDEX_DUP);
                    }
                    seen_gen[idx] = g;
                }
                if is_last_tail && idx >= valid_tail {
                    let is_zero = if value_bits < 16 {
                        read_int_val(values_raw, value_bits, base + j) == 0
                    } else {
                        read_f32_val(values_raw, value_bits, base + j) == 0.0
                    };
                    if !is_zero {
                        return Err(TRUNK_ERR_TAIL_PADDING);
                    }
                }
            }
        }
        ir
    } else {
        // Dense tail padding check
        if valid_tail < block_size {
            let base = (n_blocks - 1) * k;
            for j in valid_tail..block_size {
                let is_zero = if value_bits < 16 {
                    read_int_val(values_raw, value_bits, base + j) == 0
                } else {
                    read_f32_val(values_raw, value_bits, base + j) == 0.0
                };
                if !is_zero {
                    return Err(TRUNK_ERR_TAIL_PADDING);
                }
            }
        }
        &[]
    };

    Ok(PacketRef {
        sparse_flag,
        k,
        n_blocks,
        numel,
        block_size,
        value_bits,
        values_raw,
        scales_raw,
        indices_raw,
    })
}

/// Parse, validate, and bind an entire CSRC blob without copying payload data.
pub fn parse_and_validate_csrc<'a>(
    blob: &'a [u8],
    view: &ClassViewSpec,
    binding: &OfferBinding<'_>,
    seen_gen: &mut Vec<u32>,
    gen_counter: &mut u32,
) -> Result<CsrcRef<'a>, i32> {
    if let Some(exp_cid) = binding.expected_blake2b {
        if blake2b_256_digest(blob) != exp_cid {
            return Err(TRUNK_ERR_CID_MISMATCH);
        }
    }
    let mut r = Reader::new(blob);
    let magic = r.u32_le()?;
    if magic != CSRC_MAGIC {
        return Err(TRUNK_ERR_MAGIC);
    }
    let version = r.u16_le()?;
    if version != WIRE_VERSION {
        return Err(TRUNK_ERR_VERSION);
    }
    let _flags = r.u16_le()?;
    let fragment_id = r.u32_le()?;
    let boundary_index = r.u64_le()?;
    let box_id = r.u32_le()?;
    let geometry_hash = r.u64_le()?;
    let semantic_hash = r.u64_le()?;
    let _topology_digest = r.u64_le()?;
    let _ref_hash = r.u64_le()?;
    let _applied_seq = r.u64_le()?;
    let block_size = r.u32_le()?;
    let value_bits = r.u8()?;
    let n_keys = r.u16_le()? as usize;

    if block_size < 1 || block_size > MAX_BLOCK_SIZE {
        return Err(TRUNK_ERR_BLOCK_SIZE);
    }
    if !matches!(value_bits, 4 | 8 | 16 | 32) {
        return Err(TRUNK_ERR_VALUE_BITS);
    }
    if n_keys < 1 || n_keys > MAX_KEYS {
        return Err(TRUNK_ERR_N_KEYS);
    }
    let summary_raw = r.take(SUMMARY_LEN * 4)?;
    for c in summary_raw.chunks_exact(4) {
        if !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite() {
            return Err(TRUNK_ERR_NONFINITE);
        }
    }

    // Check view & binding invariants up-front
    if n_keys != view.key_numels.len()
        || (block_size as usize) != view.block_size
        || value_bits != view.value_bits
    {
        return Err(TRUNK_ERR_BINDING);
    }
    if view.check_geometry_hash && geometry_hash != view.geometry_hash {
        return Err(TRUNK_ERR_BINDING);
    }
    if binding.check_binding {
        if (fragment_id as u64) != binding.fragment_id
            || boundary_index != binding.version
            || (box_id as u64) != binding.box_id
        {
            return Err(TRUNK_ERR_BINDING);
        }
        if !binding.allowed_sem_hashes.is_empty()
            && !binding.allowed_sem_hashes.contains(&semantic_hash)
        {
            return Err(TRUNK_ERR_BINDING);
        }
    }

    let bs = block_size as usize;
    let mut keys = Vec::with_capacity(n_keys);
    let mut first_density = 1.0_f64;

    for ki in 0..n_keys {
        let numel_u64 = r.u64_le()?;
        let Ok(numel) = usize::try_from(numel_u64) else {
            return Err(TRUNK_ERR_KEY_META);
        };
        let n_blocks = r.u32_le()? as usize;
        let lane = r.u8()?;
        if numel < 1 || n_blocks != numel.div_ceil(bs) || lane > 1 {
            return Err(TRUNK_ERR_KEY_META);
        }
        if numel != view.key_numels[ki] || lane != view.wire_lane {
            return Err(TRUNK_ERR_BINDING);
        }
        let fresh = parse_packet(&mut r, numel, n_blocks, bs, value_bits, seen_gen, gen_counter)?;
        if ki == 0 {
            first_density = if fresh.sparse_flag == 0 {
                1.0
            } else {
                ((fresh.k as f64) / (bs as f64)).min(1.0)
            };
        }
        let has_debt = r.u8()?;
        if has_debt > 1 {
            return Err(TRUNK_ERR_KEY_META);
        }
        if has_debt == 1 {
            let _debt = parse_packet(&mut r, numel, n_blocks, bs, value_bits, seen_gen, gen_counter)?;
        }
        keys.push(CsrcKeyRef {
            numel,
            n_blocks,
            lane,
            fresh,
        });
    }

    if r.pos != blob.len() {
        return Err(TRUNK_ERR_TRAILING);
    }

    Ok(CsrcRef {
        fragment_id,
        boundary_index,
        box_id,
        geometry_hash,
        semantic_hash,
        block_size: bs,
        value_bits,
        keys,
        density: first_density,
    })
}

/// Count set bits in positions `0..limit` of a block's bitmap (`sparse_flag == 2`).
#[inline]
fn count_bitmap_bits_below(row: &[u8], limit: usize) -> usize {
    let full_bytes = limit / 8;
    let rem_bits = limit % 8;
    let mut cnt = 0usize;
    for &b in &row[..full_bytes] {
        cnt += b.count_ones() as usize;
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        cnt += (row[full_bytes] & mask).count_ones() as usize;
    }
    cnt
}

/// Count exact kept (non-padding) entries in a validated `PacketRef`, matching
/// `merge.py:decode_class_packet` lines 691-703.
fn count_packet_kept_entries(pkt: &PacketRef<'_>) -> usize {
    let nb = pkt.n_blocks;
    if nb == 0 {
        return 0;
    }
    let bs = pkt.block_size;
    let k = pkt.k;
    let last_b = nb - 1;
    let last_valid_len = pkt.numel.saturating_sub(last_b * bs).min(bs);
    match pkt.sparse_flag {
        0 => pkt.numel,
        1 => {
            if last_valid_len == bs {
                nb * k
            } else {
                let mut kept = last_b * k;
                let base = last_b * k;
                for j in 0..k {
                    let off = (base + j) * 2;
                    let idx =
                        u16::from_le_bytes([pkt.indices_raw[off], pkt.indices_raw[off + 1]])
                            as usize;
                    if idx < last_valid_len {
                        kept += 1;
                    }
                }
                kept
            }
        }
        2 => {
            if last_valid_len == bs {
                nb * k
            } else {
                let nbytes_per_block = (bs + 7) / 8;
                let row =
                    &pkt.indices_raw[last_b * nbytes_per_block..(last_b + 1) * nbytes_per_block];
                last_b * k + count_bitmap_bits_below(row, last_valid_len)
            }
        }
        _ => 0,
    }
}

/// Zero-allocation streaming cursor yielding exact squared `f64` values of kept
/// entries across all keys of a `CsrcRef` in exact `decode_class_packet` order.
struct CsrcSqStream<'a> {
    keys: &'a [CsrcKeyRef<'a>],
    unit_scale: Option<f32>,
    ki: usize,
    b: usize,
    j: usize,
    blk_limit: usize,
    blk_padded_u16: bool,
    blk_valid_len: usize,
    blk_scale: f32,
}

impl<'a> CsrcSqStream<'a> {
    fn new(keys: &'a [CsrcKeyRef<'a>], unit_scale: Option<f32>) -> Self {
        let mut s = Self {
            keys,
            unit_scale,
            ki: 0,
            b: 0,
            j: 0,
            blk_limit: 0,
            blk_padded_u16: false,
            blk_valid_len: 0,
            blk_scale: 1.0,
        };
        s.init_block();
        s
    }

    fn init_block(&mut self) {
        while self.ki < self.keys.len() {
            let pkt = &self.keys[self.ki].fresh;
            if self.b < pkt.n_blocks {
                let bs = pkt.block_size;
                let valid_len = pkt.numel.saturating_sub(self.b * bs).min(bs);
                let is_last = self.b + 1 == pkt.n_blocks;
                self.j = 0;
                self.blk_valid_len = valid_len;
                self.blk_scale = if pkt.value_bits < 16 {
                    read_scale_f32(pkt.scales_raw, self.b)
                } else {
                    1.0_f32
                };
                match pkt.sparse_flag {
                    0 => {
                        self.blk_limit = valid_len;
                        self.blk_padded_u16 = false;
                    }
                    1 => {
                        self.blk_limit = pkt.k;
                        self.blk_padded_u16 = is_last && valid_len < bs;
                    }
                    2 => {
                        if is_last && valid_len < bs {
                            let nbytes = (bs + 7) / 8;
                            let row =
                                &pkt.indices_raw[self.b * nbytes..(self.b + 1) * nbytes];
                            self.blk_limit = count_bitmap_bits_below(row, valid_len);
                        } else {
                            self.blk_limit = pkt.k;
                        }
                        self.blk_padded_u16 = false;
                    }
                    _ => {
                        self.blk_limit = 0;
                        self.blk_padded_u16 = false;
                    }
                }
                if self.blk_limit > 0 {
                    return;
                }
                self.b += 1;
            } else {
                self.ki += 1;
                self.b = 0;
            }
        }
    }

    #[inline]
    fn advance_block(&mut self) {
        self.b += 1;
        self.init_block();
    }

    /// Fill `out` with the next `out.len()` squared `f64` values of kept entries.
    fn fill_sq(&mut self, out: &mut [f64]) {
        let mut w = 0usize;
        let need = out.len();
        let us_opt = self.unit_scale;

        while w < need {
            debug_assert!(self.ki < self.keys.len());
            let pkt = &self.keys[self.ki].fresh;
            let k = pkt.k;
            let vb = pkt.value_bits;
            let base = self.b * k;
            let sc = self.blk_scale;

            if self.blk_padded_u16 {
                // Rare last block of sparse_flag == 1 with non-multiple numel: filter idx < valid_len.
                while w < need && self.j < self.blk_limit {
                    let j = self.j;
                    self.j += 1;
                    let off = (base + j) * 2;
                    let idx =
                        u16::from_le_bytes([pkt.indices_raw[off], pkt.indices_raw[off + 1]])
                            as usize;
                    if idx < self.blk_valid_len {
                        let mut v = if vb < 16 {
                            (read_int_val(pkt.values_raw, vb, base + j) as f32) * sc
                        } else {
                            read_f32_val(pkt.values_raw, vb, base + j)
                        };
                        if let Some(us) = us_opt {
                            v *= us;
                        }
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                    }
                }
                if self.j >= self.blk_limit {
                    self.advance_block();
                }
                continue;
            }

            let avail = self.blk_limit - self.j;
            let take = avail.min(need - w);
            let mut cur = self.j;

            if vb == 4 {
                if let Some(us) = us_opt {
                    // Align to even nibble boundary if needed
                    if ((base + cur) & 1) != 0 && cur < self.j + take {
                        let v = ((read_int_val(pkt.values_raw, 4, base + cur) as f32) * sc) * us;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                        cur += 1;
                    }
                    let rem = (self.j + take) - cur;
                    let pairs = rem >> 1;
                    if pairs > 0 {
                        let byte_start = (base + cur) >> 1;
                        let bytes = &pkt.values_raw[byte_start..byte_start + pairs];
                        for &byte in bytes {
                            let v0 = ((I4_F32_LUT[(byte & 0x0f) as usize] * sc) * us) as f64;
                            let v1 = ((I4_F32_LUT[(byte >> 4) as usize] * sc) * us) as f64;
                            out[w] = v0 * v0;
                            out[w + 1] = v1 * v1;
                            w += 2;
                        }
                        cur += pairs * 2;
                    }
                    if cur < self.j + take {
                        let v = ((read_int_val(pkt.values_raw, 4, base + cur) as f32) * sc) * us;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                        cur += 1;
                    }
                } else {
                    if ((base + cur) & 1) != 0 && cur < self.j + take {
                        let v = (read_int_val(pkt.values_raw, 4, base + cur) as f32) * sc;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                        cur += 1;
                    }
                    let rem = (self.j + take) - cur;
                    let pairs = rem >> 1;
                    if pairs > 0 {
                        let byte_start = (base + cur) >> 1;
                        let bytes = &pkt.values_raw[byte_start..byte_start + pairs];
                        for &byte in bytes {
                            let v0 = (I4_F32_LUT[(byte & 0x0f) as usize] * sc) as f64;
                            let v1 = (I4_F32_LUT[(byte >> 4) as usize] * sc) as f64;
                            out[w] = v0 * v0;
                            out[w + 1] = v1 * v1;
                            w += 2;
                        }
                        cur += pairs * 2;
                    }
                    if cur < self.j + take {
                        let v = (read_int_val(pkt.values_raw, 4, base + cur) as f32) * sc;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                        cur += 1;
                    }
                }
            } else if vb == 8 {
                let row = &pkt.values_raw[base + cur..base + cur + take];
                if let Some(us) = us_opt {
                    for &raw in row {
                        let v = (((raw as i8) as f32) * sc) * us;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                    }
                } else {
                    for &raw in row {
                        let v = ((raw as i8) as f32) * sc;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                    }
                }
                cur += take;
            } else {
                if let Some(us) = us_opt {
                    for off in 0..take {
                        let v = read_f32_val(pkt.values_raw, vb, base + cur + off) * us;
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                    }
                } else {
                    for off in 0..take {
                        let v = read_f32_val(pkt.values_raw, vb, base + cur + off);
                        let vf = v as f64;
                        out[w] = vf * vf;
                        w += 1;
                    }
                }
                cur += take;
            }

            self.j = cur;
            if self.j >= self.blk_limit {
                self.advance_block();
            }
        }
    }
}

/// Exact NumPy `pairwise_sum_DOUBLE` leaf reduction (`PW_BLOCKSIZE = 128`, 8-lane unrolled).
/// Marked `#[inline(never)]` so squaring in `fill_sq` is never fused with additions (no FMA drift).
#[inline(never)]
fn pairwise_leaf_f64(buf: &[f64]) -> f64 {
    let n = buf.len();
    if n < 8 {
        let mut r = 0.0_f64;
        for &x in buf {
            r += x;
        }
        return r;
    }
    let mut r = [
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ];
    let mut i = 8usize;
    while i + 7 < n {
        r[0] += buf[i];
        r[1] += buf[i + 1];
        r[2] += buf[i + 2];
        r[3] += buf[i + 3];
        r[4] += buf[i + 4];
        r[5] += buf[i + 5];
        r[6] += buf[i + 6];
        r[7] += buf[i + 7];
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while i < n {
        res += buf[i];
        i += 1;
    }
    res
}

/// Exact NumPy `pairwise_sum_DOUBLE` tree walk (`PW_BLOCKSIZE = 128`, `n2 = (n / 2) & !7`).
/// Zero heap allocations (only a 128-element stack leaf buffer, O(log N) recursion depth).
fn eval_pairwise_tree(len: usize, stream: &mut CsrcSqStream<'_>) -> f64 {
    if len == 0 {
        return 0.0;
    }
    if len <= 128 {
        let mut buf = [0.0_f64; 128];
        stream.fill_sq(&mut buf[..len]);
        return pairwise_leaf_f64(&buf[..len]);
    }
    let n2 = (len / 2) & !7;
    let left = eval_pairwise_tree(n2, stream);
    let right = eval_pairwise_tree(len - n2, stream);
    left + right
}

/// Compute BIT-IDENTICAL `f64` L2 norm of a validated CSRC frame's `fresh` lane packets
/// (optionally multiplied by `unit_scale = g_norm as f32` when `is_unit_domain == true`).
/// Bit-for-bit identical (0 ULP) to `merge.py:f64_norm(vals)` across arm64 and x86_64.
pub fn csrc_fresh_l2_norm(csrc: &CsrcRef<'_>, unit_scale: Option<f32>) -> f64 {
    let mut total_kept = 0usize;
    for ck in &csrc.keys {
        total_kept += count_packet_kept_entries(&ck.fresh);
    }
    if total_kept == 0 {
        return 0.0;
    }
    let mut stream = CsrcSqStream::new(&csrc.keys, unit_scale);
    let sum_sq = eval_pairwise_tree(total_kept, &mut stream);
    sum_sq.sqrt()
}

/// Fold a single block `b` of one key's `PacketRef` into `(acc_q, acc_u, support)` or `(acc_d, support)`.
#[inline]
fn fold_packet_block(
    pkt: &PacketRef<'_>,
    b: usize,
    key_off: usize,
    rng_lo: usize,
    unit_scale: Option<f32>,
    w_q: f32,
    w_u: f32,
    acc_q: Option<&mut [f32]>,
    acc_u: Option<&mut [f32]>,
    support: &mut [u8],
) {
    let bs = pkt.block_size;
    let k = pkt.k;
    let vb = pkt.value_bits;
    let blk_global_lo = key_off + b * bs;
    let valid_len = pkt.numel.saturating_sub(b * bs).min(bs);
    let sc = if vb < 16 {
        read_scale_f32(pkt.scales_raw, b)
    } else {
        1.0_f32
    };
    let base = b * k;

    let mut aq = acc_q;
    let mut au = acc_u;

    // Fast path for the launch-shape hot case: sparse_flag == 1 (u16 indices), value_bits == 4,
    // even aligned block byte offset, full valid block (valid_len == bs), no unit_scale!
    if pkt.sparse_flag == 1
        && vb == 4
        && unit_scale.is_none()
        && valid_len == bs
        && (base & 1) == 0
        && (k & 1) == 0
    {
        let blk_off = blk_global_lo - rng_lo;
        let vbytes = &pkt.values_raw[(base >> 1)..((base + k) >> 1)];
        let ibytes = &pkt.indices_raw[(base * 2)..((base + k) * 2)];
        match (aq.as_deref_mut(), au.as_deref_mut()) {
            (Some(aq), Some(au)) => {
                for (pair_idx, &byte) in vbytes.iter().enumerate() {
                    let j0 = pair_idx * 4;
                    let idx0 = u16::from_le_bytes([ibytes[j0], ibytes[j0 + 1]]) as usize;
                    let idx1 = u16::from_le_bytes([ibytes[j0 + 2], ibytes[j0 + 3]]) as usize;
                    let p0 = blk_off + idx0;
                    let p1 = blk_off + idx1;
                    let v0 = I4_F32_LUT[(byte & 0x0f) as usize] * sc;
                    let v1 = I4_F32_LUT[(byte >> 4) as usize] * sc;
                    aq[p0] = fold_add_no_fma(aq[p0], v0, w_q);
                    au[p0] = fold_add_no_fma(au[p0], v0, w_u);
                    support[p0] = 1;
                    aq[p1] = fold_add_no_fma(aq[p1], v1, w_q);
                    au[p1] = fold_add_no_fma(au[p1], v1, w_u);
                    support[p1] = 1;
                }
                return;
            }
            (Some(aq), None) => {
                for (pair_idx, &byte) in vbytes.iter().enumerate() {
                    let j0 = pair_idx * 4;
                    let idx0 = u16::from_le_bytes([ibytes[j0], ibytes[j0 + 1]]) as usize;
                    let idx1 = u16::from_le_bytes([ibytes[j0 + 2], ibytes[j0 + 3]]) as usize;
                    let p0 = blk_off + idx0;
                    let p1 = blk_off + idx1;
                    let v0 = I4_F32_LUT[(byte & 0x0f) as usize] * sc;
                    let v1 = I4_F32_LUT[(byte >> 4) as usize] * sc;
                    aq[p0] = fold_add_no_fma(aq[p0], v0, w_q);
                    support[p0] = 1;
                    aq[p1] = fold_add_no_fma(aq[p1], v1, w_q);
                    support[p1] = 1;
                }
                return;
            }
            _ => {}
        }
    }

    // Fast path for launch-shape bitmap sparse_flag == 2 (e.g. density=0.125, block_size=4096, k=512):
    // 512-byte bitmap scanned as u64 words using trailing_zeros + I4_F32_LUT!
    if pkt.sparse_flag == 2
        && vb == 4
        && unit_scale.is_none()
        && valid_len == bs
        && (bs % 64) == 0
    {
        let blk_off = blk_global_lo - rng_lo;
        let nbytes_per_block = bs / 8;
        let row = &pkt.indices_raw[b * nbytes_per_block..(b + 1) * nbytes_per_block];
        match (aq.as_deref_mut(), au.as_deref_mut()) {
            (Some(aq), Some(au)) => {
                let mut entry_j = 0usize;
                for (widx, wc) in row.chunks_exact(8).enumerate() {
                    let mut word = u64::from_le_bytes([
                        wc[0], wc[1], wc[2], wc[3], wc[4], wc[5], wc[6], wc[7],
                    ]);
                    let word_base = blk_off + widx * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let pos = word_base + tz;
                        let fi = base + entry_j;
                        let byte = pkt.values_raw[fi >> 1];
                        let nib = if (fi & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                        let v = I4_F32_LUT[nib as usize] * sc;
                        aq[pos] = fold_add_no_fma(aq[pos], v, w_q);
                        au[pos] = fold_add_no_fma(au[pos], v, w_u);
                        support[pos] = 1;
                        entry_j += 1;
                        word &= word - 1;
                    }
                }
                return;
            }
            (Some(aq), None) => {
                let mut entry_j = 0usize;
                for (widx, wc) in row.chunks_exact(8).enumerate() {
                    let mut word = u64::from_le_bytes([
                        wc[0], wc[1], wc[2], wc[3], wc[4], wc[5], wc[6], wc[7],
                    ]);
                    let word_base = blk_off + widx * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let pos = word_base + tz;
                        let fi = base + entry_j;
                        let byte = pkt.values_raw[fi >> 1];
                        let nib = if (fi & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                        let v = I4_F32_LUT[nib as usize] * sc;
                        aq[pos] = fold_add_no_fma(aq[pos], v, w_q);
                        support[pos] = 1;
                        entry_j += 1;
                        word &= word - 1;
                    }
                }
                return;
            }
            _ => {}
        }
    }

    // Helper closure to fold one element at block-local index `local_idx`
    let mut apply_elem = |local_idx: usize, entry_j: usize, aq: &mut Option<&mut [f32]>, au: &mut Option<&mut [f32]>| {
        if local_idx >= valid_len {
            return;
        }
        let mut v = if vb < 16 {
            (read_int_val(pkt.values_raw, vb, base + entry_j) as f32) * sc
        } else {
            read_f32_val(pkt.values_raw, vb, base + entry_j)
        };
        if let Some(us) = unit_scale {
            v = v * us;
        }
        let pos = (blk_global_lo + local_idx) - rng_lo;
        if let Some(buf) = aq.as_deref_mut() {
            buf[pos] = fold_add_no_fma(buf[pos], v, w_q);
        }
        if let Some(buf) = au.as_deref_mut() {
            buf[pos] = fold_add_no_fma(buf[pos], v, w_u);
        }
        support[pos] = 1;
    };

    match pkt.sparse_flag {
        0 => {
            for j in 0..valid_len {
                apply_elem(j, j, &mut aq, &mut au);
            }
        }
        1 => {
            for j in 0..k {
                let off = (base + j) * 2;
                let local_idx =
                    u16::from_le_bytes([pkt.indices_raw[off], pkt.indices_raw[off + 1]]) as usize;
                apply_elem(local_idx, j, &mut aq, &mut au);
            }
        }
        2 => {
            let nbytes_per_block = (bs + 7) / 8;
            let row = &pkt.indices_raw[b * nbytes_per_block..(b + 1) * nbytes_per_block];
            let full_bytes = bs / 8;
            let rem_bits = bs % 8;
            let rem_mask: u8 = if rem_bits == 0 {
                0
            } else {
                (1u8 << rem_bits) - 1
            };
            let mut entry_j = 0usize;
            for byte_idx in 0..nbytes_per_block {
                let mut byte = row[byte_idx];
                if byte_idx == full_bytes && rem_bits > 0 {
                    byte &= rem_mask;
                }
                while byte != 0 {
                    let tz = byte.trailing_zeros() as usize;
                    let local_idx = byte_idx * 8 + tz;
                    if local_idx < bs {
                        apply_elem(local_idx, entry_j, &mut aq, &mut au);
                        entry_j += 1;
                    }
                    byte &= byte - 1;
                }
            }
        }
        _ => {}
    }
}

/// Block coordinate descriptor for global block table across all keys of a class view.
#[derive(Clone, Copy)]
struct GlobalBlock {
    key_idx: usize,
    local_blk: usize,
    pos_lo: usize,
    pos_hi: usize,
}

fn build_global_blocks(view: &ClassViewSpec) -> Vec<GlobalBlock> {
    let bs = view.block_size;
    let mut blocks = Vec::new();
    for (ki, (&off, &n)) in view.key_offsets.iter().zip(view.key_numels.iter()).enumerate() {
        let nb = (n + bs - 1) / bs;
        for b in 0..nb {
            let lo = off + b * bs;
            let hi = (lo + bs).min(off + n);
            blocks.push(GlobalBlock {
                key_idx: ki,
                local_blk: b,
                pos_lo: lo,
                pos_hi: hi,
            });
        }
    }
    blocks
}

pub struct StreamMergeResult {
    pub sent_norms: Vec<f64>,
    pub debt_norms: Vec<f64>,
    pub densities: Vec<f64>,
    pub clip_scales: Vec<f64>,
    pub median_norm: f64,
    pub failed_offer_idx: i32,
    pub error_code: i32,
}

/// Fused streaming multithreaded trunk class merge + `the guards lane` norm statistics.
///
/// - Phase A (parallel over offers): validates BLAKE2b CID + CSRC frame + computes exact L2 norms.
/// - Cohort Stats: computes cohort median norm + optional `norm_clip_mult` clipping scales.
/// - Phase B (parallel over disjoint block ranges, sequential over offers `0..K`):
///   streams directly from raw CSRC bytes into `(acc_q, acc_u, acc_d, support)` with
///   zero intermediate arrays and exact non-FMA IEEE-754 order.
#[allow(clippy::too_many_arguments)]
pub fn merge_class_streaming(
    view: &ClassViewSpec,
    fresh_blobs: &[&[u8]],
    debt_blobs: &[&[u8]],
    weights: &[f64],
    g_norms: &[f64],
    fresh_bindings: &[OfferBinding<'_>],
    debt_bindings: &[OfferBinding<'_>],
    norm_clip_mult: f64,
    norm_floor: f64,
    acc_q: &mut [f32],
    acc_u: &mut [f32],
    mut acc_d: Option<&mut [f32]>,
    support: &mut [u8],
    workers: usize,
) -> StreamMergeResult {
    let k_offers = fresh_blobs.len();
    let mut sent_norms = vec![0.0_f64; k_offers];
    let mut debt_norms = vec![0.0_f64; k_offers];
    let mut densities = vec![0.0_f64; k_offers];
    let mut clip_scales = vec![1.0_f64; k_offers];

    if k_offers == 0 {
        return StreamMergeResult {
            sent_norms,
            debt_norms,
            densities,
            clip_scales,
            median_norm: 0.0,
            failed_offer_idx: -1,
            error_code: TRUNK_OK,
        };
    }

    let n_threads = workers.max(1).min(k_offers.max(1));

    // Phase A: parallel decode + validate + norm per offer
    let mut parsed: Vec<Result<(CsrcRef<'_>, Option<CsrcRef<'_>>, f64, f64), i32>> =
        (0..k_offers).map(|_| Err(TRUNK_ERR_BAD_ARG)).collect();

    let chunk_offers = (k_offers + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (ci, out_chunk) in parsed.chunks_mut(chunk_offers).enumerate() {
            let start = ci * chunk_offers;
            let end = start + out_chunk.len();
            let f_slice = &fresh_blobs[start..end];
            let d_slice = &debt_blobs[start..end];
            let gn_slice = &g_norms[start..end];
            let fb_slice = &fresh_bindings[start..end];
            let db_slice = &debt_bindings[start..end];
            s.spawn(move || {
                let mut seen_gen = Vec::with_capacity(view.block_size);
                let mut gen_counter: u32 = 0;
                for j in 0..out_chunk.len() {
                    let f_res = parse_and_validate_csrc(
                        f_slice[j],
                        view,
                        &fb_slice[j],
                        &mut seen_gen,
                        &mut gen_counter,
                    );
                    let f_csrc = match f_res {
                        Ok(c) => c,
                        Err(e) => {
                            out_chunk[j] = Err(e);
                            continue;
                        }
                    };
                    let unit_sc = if view.is_unit_domain {
                        Some(gn_slice[j] as f32)
                    } else {
                        None
                    };
                    let s_norm = csrc_fresh_l2_norm(&f_csrc, unit_sc);

                    let (d_opt, d_norm) = if !d_slice[j].is_empty() {
                        match parse_and_validate_csrc(
                            d_slice[j],
                            view,
                            &db_slice[j],
                            &mut seen_gen,
                            &mut gen_counter,
                        ) {
                            Ok(dc) => {
                                let dn = csrc_fresh_l2_norm(&dc, None);
                                (Some(dc), dn)
                            }
                            Err(e) => {
                                out_chunk[j] = Err(e);
                                continue;
                            }
                        }
                    } else {
                        (None, 0.0)
                    };
                    out_chunk[j] = Ok((f_csrc, d_opt, s_norm, d_norm));
                }
            });
        }
    });

    // Check errors in strict offer order (deterministic failure reporting)
    let mut offers: Vec<(CsrcRef<'_>, Option<CsrcRef<'_>>)> = Vec::with_capacity(k_offers);
    for (i, item) in parsed.into_iter().enumerate() {
        match item {
            Ok((fc, dc, sn, dn)) => {
                sent_norms[i] = sn;
                debt_norms[i] = dn;
                densities[i] = fc.density;
                offers.push((fc, dc));
            }
            Err(code) => {
                return StreamMergeResult {
                    sent_norms,
                    debt_norms,
                    densities,
                    clip_scales,
                    median_norm: 0.0,
                    failed_offer_idx: i as i32,
                    error_code: code,
                };
            }
        }
    }

    // Compute cohort median norm & optional norm-clipping scales (the guards lane hook)
    let mut pos_norms: Vec<f64> = sent_norms
        .iter()
        .copied()
        .filter(|&x| x.is_finite() && x > 0.0)
        .collect();
    pos_norms.sort_by(|a, b| a.total_cmp(b));
    let median_norm = if pos_norms.is_empty() {
        0.0
    } else {
        let m = pos_norms.len();
        if m % 2 == 1 {
            pos_norms[m / 2]
        } else {
            0.5 * (pos_norms[m / 2 - 1] + pos_norms[m / 2])
        }
    };
    if norm_clip_mult > 0.0 && median_norm > 0.0 {
        let cap = (norm_clip_mult * median_norm).max(norm_floor);
        for i in 0..k_offers {
            let n = sent_norms[i];
            if n.is_finite() && n > cap {
                clip_scales[i] = cap / n;
            }
        }
    }

    // Precompute per-offer effective fold weights (exact f32 casts matching merge.py)
    let mut eff_wq = vec![0.0_f32; k_offers];
    let mut eff_wu = vec![0.0_f32; k_offers];
    let mut eff_wd = vec![0.0_f32; k_offers];
    let mut fold_fresh = vec![false; k_offers];
    for i in 0..k_offers {
        let w = weights[i] * clip_scales[i];
        let sn = sent_norms[i];
        eff_wd[i] = w as f32;
        if sn.is_finite() && sn > 0.0 {
            fold_fresh[i] = true;
            eff_wq[i] = w as f32;
            eff_wu[i] = (w / sn) as f32;
        }
    }

    // Validate monotonically non-overlapping key layout up-front (prevents underflow/panic on unsorted keys).
    {
        let mut prev_end = 0usize;
        for (&off, &kn) in view.key_offsets.iter().zip(view.key_numels.iter()) {
            let Some(end) = off.checked_add(kn) else {
                return StreamMergeResult {
                    sent_norms,
                    debt_norms,
                    densities,
                    clip_scales,
                    median_norm,
                    failed_offer_idx: -1,
                    error_code: TRUNK_ERR_BAD_ARG,
                };
            };
            if off < prev_end || end > view.numel {
                return StreamMergeResult {
                    sent_norms,
                    debt_norms,
                    densities,
                    clip_scales,
                    median_norm,
                    failed_offer_idx: -1,
                    error_code: TRUNK_ERR_BAD_ARG,
                };
            }
            prev_end = end;
        }
    }

    // Phase B: partition global blocks into `r_threads` disjoint coordinate ranges.
    let gblocks = build_global_blocks(view);
    if gblocks.is_empty() {
        return StreamMergeResult {
            sent_norms,
            debt_norms,
            densities,
            clip_scales,
            median_norm,
            failed_offer_idx: -1,
            error_code: TRUNK_OK,
        };
    }

    // Verify monotonically non-overlapping key layout for safe split_at_mut slicing.
    let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
    let r_threads = workers.max(1).min(gblocks.len());
    for c in 0..r_threads {
        let b0 = (c * gblocks.len()) / r_threads;
        let b1 = ((c + 1) * gblocks.len()) / r_threads;
        if b1 > b0 {
            let lo = gblocks[b0].pos_lo;
            let hi = gblocks[b1 - 1].pos_hi;
            ranges.push((b0, b1, lo, hi));
        }
    }

    // Split output slices along exact range boundaries without any unsafe code!
    let mut q_rem: &mut [f32] = acc_q;
    let mut u_rem: &mut [f32] = acc_u;
    let mut d_rem: Option<&mut [f32]> = acc_d.as_deref_mut();
    let mut s_rem: &mut [u8] = support;
    let mut cursor = 0usize;

    let mut range_slices: Vec<(
        usize,
        usize,
        usize,
        &mut [f32],
        &mut [f32],
        Option<&mut [f32]>,
        &mut [u8],
    )> = Vec::with_capacity(ranges.len());

    for &(b0, b1, lo, hi) in &ranges {
        if lo < cursor || hi > view.numel {
            return StreamMergeResult {
                sent_norms,
                debt_norms,
                densities,
                clip_scales,
                median_norm,
                failed_offer_idx: -1,
                error_code: TRUNK_ERR_BAD_ARG,
            };
        }
        let skip = lo - cursor;
        let len = hi - lo;
        let (_, q_after_skip) = q_rem.split_at_mut(skip);
        let (q_part, q_rest) = q_after_skip.split_at_mut(len);
        q_rem = q_rest;

        let (_, u_after_skip) = u_rem.split_at_mut(skip);
        let (u_part, u_rest) = u_after_skip.split_at_mut(len);
        u_rem = u_rest;

        let d_part = if let Some(dr) = d_rem.take() {
            let (_, d_after_skip) = dr.split_at_mut(skip);
            let (dp, d_rest) = d_after_skip.split_at_mut(len);
            d_rem = Some(d_rest);
            Some(dp)
        } else {
            None
        };

        let (_, s_after_skip) = s_rem.split_at_mut(skip);
        let (s_part, s_rest) = s_after_skip.split_at_mut(len);
        s_rem = s_rest;

        cursor = hi;
        range_slices.push((b0, b1, lo, q_part, u_part, d_part, s_part));
    }

    let offers_ref = &offers;
    let gblocks_ref = &gblocks;
    let key_offsets = &view.key_offsets;
    let is_unit_domain = view.is_unit_domain;
    let fold_fresh_ref: &[bool] = &fold_fresh;
    let eff_wq_ref: &[f32] = &eff_wq;
    let eff_wu_ref: &[f32] = &eff_wu;
    let eff_wd_ref: &[f32] = &eff_wd;

    std::thread::scope(|s| {
        for (b0, b1, lo, q_part, u_part, mut d_part, s_part) in range_slices {
            s.spawn(move || {
                // L2-cache-tiled loop: 16 blocks (~65k params = 768 KiB across q/u/d/sup)
                // stays 100% resident in L2 cache across ALL K offers, while still folding
                // offers `0..K` in STRICT sequential order for every coordinate -> bit-exact!
                const L2_TILE_BLOCKS: usize = 16;
                let mut tb0 = b0;
                while tb0 < b1 {
                    let tb1 = (tb0 + L2_TILE_BLOCKS).min(b1);
                    for i in 0..k_offers {
                        let (ref fc, ref dc_opt) = offers_ref[i];
                        let unit_sc = if is_unit_domain {
                            Some(g_norms[i] as f32)
                        } else {
                            None
                        };
                        if fold_fresh_ref[i] {
                            let wq = eff_wq_ref[i];
                            let wu = eff_wu_ref[i];
                            for gb in &gblocks_ref[tb0..tb1] {
                                let pkt = &fc.keys[gb.key_idx].fresh;
                                fold_packet_block(
                                    pkt,
                                    gb.local_blk,
                                    key_offsets[gb.key_idx],
                                    lo,
                                    unit_sc,
                                    wq,
                                    wu,
                                    Some(q_part),
                                    Some(u_part),
                                    s_part,
                                );
                            }
                        }
                        if let (Some(dc), Some(dp)) = (dc_opt, d_part.as_deref_mut()) {
                            let wd = eff_wd_ref[i];
                            for gb in &gblocks_ref[tb0..tb1] {
                                let pkt = &dc.keys[gb.key_idx].fresh;
                                fold_packet_block(
                                    pkt,
                                    gb.local_blk,
                                    key_offsets[gb.key_idx],
                                    lo,
                                    None,
                                    wd,
                                    0.0,
                                    Some(dp),
                                    None,
                                    s_part,
                                );
                            }
                        }
                    }
                    tb0 = tb1;
                }
            });
        }
    });

    StreamMergeResult {
        sent_norms,
        debt_norms,
        densities,
        clip_scales,
        median_norm,
        failed_offer_idx: -1,
        error_code: TRUNK_OK,
    }
}

// ---------------------------------------------------------------------------
// Item 3: `the guards lane` Coordinate-Wise Trimmed Mean & Median over Sparse Offers
// ---------------------------------------------------------------------------

/// IEEE-754 float32 -> order-preserving u32 (exact match with `the guards lane:robust_agg.py`).
#[inline(always)]
pub fn f32_to_ordered_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    let mask = if (bits & 0x8000_0000) != 0 {
        0xFFFF_FFFFu32
    } else {
        0x8000_0000u32
    };
    bits ^ mask
}

#[inline(always)]
pub fn ordered_u32_to_f32(u: u32) -> f32 {
    let mask = if (u & 0x8000_0000) != 0 {
        0x8000_0000u32
    } else {
        0xFFFF_FFFFu32
    };
    f32::from_bits(u ^ mask)
}

/// Robust coordinate-wise aggregation (`mode == 1` trimmed_mean, `mode == 2` coord_median)
/// directly over raw `CSRC` offer blobs with active-support scaling `(m_j / K)` matching
/// `the guards lane:mesh/guards/robust_agg.py:_trimmed_tile_worker` bit-for-bit!
#[allow(clippy::too_many_arguments)]
pub fn robust_aggregate_csrc(
    view: &ClassViewSpec,
    fresh_blobs: &[&[u8]],
    offer_scales: &[f32],
    mode: u8, // 1 = trimmed_mean, 2 = coord_median
    trim_fraction: f64,
    tile_blocks: usize,
    out_vals: &mut [f32],
    out_support: &mut [u8],
    out_norms: &mut [f64],
    workers: usize,
) -> i32 {
    let k_offers = fresh_blobs.len();
    if k_offers == 0 || out_vals.len() != view.numel || out_support.len() != view.numel {
        return TRUNK_ERR_BAD_ARG;
    }
    if mode != 1 && mode != 2 {
        return TRUNK_ERR_BAD_ARG;
    }

    // Phase A: parse & validate all offers in parallel + compute per-offer L2 norms
    let n_threads = workers.max(1).min(k_offers);
    let chunk_offers = (k_offers + n_threads - 1) / n_threads;
    let empty_binding = OfferBinding {
        check_binding: false,
        fragment_id: 0,
        version: 0,
        box_id: 0,
        allowed_sem_hashes: &[],
        expected_blake2b: None,
    };
    let mut parsed: Vec<Result<(CsrcRef<'_>, f64), i32>> =
        (0..k_offers).map(|_| Err(TRUNK_ERR_BAD_ARG)).collect();

    let empty_binding_ref = &empty_binding;
    std::thread::scope(|s| {
        for (ci, out_chunk) in parsed.chunks_mut(chunk_offers).enumerate() {
            let start = ci * chunk_offers;
            let end = start + out_chunk.len();
            let f_slice = &fresh_blobs[start..end];
            let sc_slice = &offer_scales[start..end];
            s.spawn(move || {
                let mut seen_gen = Vec::with_capacity(view.block_size);
                let mut gen_counter: u32 = 0;
                for j in 0..out_chunk.len() {
                    match parse_and_validate_csrc(
                        f_slice[j],
                        view,
                        empty_binding_ref,
                        &mut seen_gen,
                        &mut gen_counter,
                    ) {
                        Ok(c) => {
                            let nrm = csrc_fresh_l2_norm(&c, Some(sc_slice[j]));
                            out_chunk[j] = Ok((c, nrm));
                        }
                        Err(e) => out_chunk[j] = Err(e),
                    }
                }
            });
        }
    });

    let mut offers: Vec<CsrcRef<'_>> = Vec::with_capacity(k_offers);
    for (i, item) in parsed.into_iter().enumerate() {
        match item {
            Ok((c, nrm)) => {
                if i < out_norms.len() {
                    out_norms[i] = nrm;
                }
                offers.push(c);
            }
            Err(code) => return code,
        }
    }

    // Validate monotonically non-overlapping key layout up-front (L3).
    {
        let mut prev_end = 0usize;
        for (&off, &kn) in view.key_offsets.iter().zip(view.key_numels.iter()) {
            let Some(end) = off.checked_add(kn) else {
                return TRUNK_ERR_BAD_ARG;
            };
            if off < prev_end || end > view.numel {
                return TRUNK_ERR_BAD_ARG;
            }
            prev_end = end;
        }
    }

    // Phase B: partition global blocks into tiles, run tiles across `workers` threads.
    // Bound per-worker scratch memory (M4): cap `packed` entries per tile to <= 2M u64s (16 MiB/thread)
    // even under adversarial 100%-dense frames at large K.
    let gblocks = build_global_blocks(view);
    if gblocks.is_empty() {
        return TRUNK_OK;
    }
    let worst_entries_per_block = k_offers.saturating_mul(view.block_size).max(1);
    let max_safe_tile_blocks = (2_000_000usize / worst_entries_per_block).max(1);
    let tb = tile_blocks.max(1).min(max_safe_tile_blocks);
    let mut tiles: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut b0 = 0usize;
    while b0 < gblocks.len() {
        let b1 = (b0 + tb).min(gblocks.len());
        tiles.push((b0, b1, gblocks[b0].pos_lo, gblocks[b1 - 1].pos_hi));
        b0 = b1;
    }

    // Split output buffers by tile for zero-unsafe parallel reduction
    let mut v_rem: &mut [f32] = out_vals;
    let mut s_rem: &mut [u8] = out_support;
    let mut cursor = 0usize;
    let mut tile_slices: Vec<(usize, usize, usize, &mut [f32], &mut [u8])> =
        Vec::with_capacity(tiles.len());
    for &(tb0, tb1, lo, hi) in &tiles {
        if lo < cursor || hi > view.numel {
            return TRUNK_ERR_BAD_ARG;
        }
        let skip = lo - cursor;
        let len = hi - lo;
        let (_, va) = v_rem.split_at_mut(skip);
        let (vp, vr) = va.split_at_mut(len);
        v_rem = vr;
        let (_, sa) = s_rem.split_at_mut(skip);
        let (sp, sr) = sa.split_at_mut(len);
        s_rem = sr;
        cursor = hi;
        tile_slices.push((tb0, tb1, lo, vp, sp));
    }

    let offers_ref = &offers;
    let gblocks_ref = &gblocks;
    let key_offsets = &view.key_offsets;
    let k_f64 = k_offers as f64;
    let beta = trim_fraction.clamp(0.0, 0.49);

    let r_threads = workers.max(1).min(tile_slices.len());
    let tiles_per_thread = (tile_slices.len() + r_threads - 1) / r_threads;

    std::thread::scope(|s| {
        for chunk in tile_slices.chunks_mut(tiles_per_thread) {
            s.spawn(move || {
                let mut packed: Vec<u64> = Vec::new();
                for (tb0, tb1, lo, out_v, out_s) in chunk.iter_mut() {
                    out_v.fill(0.0);
                    out_s.fill(0);
                    packed.clear();
                    let lo_u = *lo;

                    // Stream all active entries in tile `[tb0..tb1]` from all K offers
                    for i in 0..k_offers {
                        let fc = &offers_ref[i];
                        let osc = offer_scales[i];
                        for gb in &gblocks_ref[*tb0..*tb1] {
                            let pkt = &fc.keys[gb.key_idx].fresh;
                            let bs = pkt.block_size;
                            let k = pkt.k;
                            let vb = pkt.value_bits;
                            let blk = gb.local_blk;
                            let blk_global_lo = key_offsets[gb.key_idx] + blk * bs;
                            let valid_len = pkt.numel.saturating_sub(blk * bs).min(bs);
                            let sc = if vb < 16 {
                                read_scale_f32(pkt.scales_raw, blk)
                            } else {
                                1.0_f32
                            };
                            let base = blk * k;
                            match pkt.sparse_flag {
                                0 => {
                                    for j in 0..valid_len {
                                        let v = if vb < 16 {
                                            ((read_int_val(pkt.values_raw, vb, base + j) as f32) * sc) * osc
                                        } else {
                                            read_f32_val(pkt.values_raw, vb, base + j) * osc
                                        };
                                        let lp = (blk_global_lo + j - lo_u) as u64;
                                        packed.push((lp << 32) | (f32_to_ordered_u32(v) as u64));
                                    }
                                }
                                1 => {
                                    for j in 0..k {
                                        let off = (base + j) * 2;
                                        let lidx = u16::from_le_bytes([
                                            pkt.indices_raw[off],
                                            pkt.indices_raw[off + 1],
                                        ]) as usize;
                                        if lidx < valid_len {
                                            let v = if vb < 16 {
                                                ((read_int_val(pkt.values_raw, vb, base + j) as f32) * sc) * osc
                                            } else {
                                                read_f32_val(pkt.values_raw, vb, base + j) * osc
                                            };
                                            let lp = (blk_global_lo + lidx - lo_u) as u64;
                                            packed.push((lp << 32) | (f32_to_ordered_u32(v) as u64));
                                        }
                                    }
                                }
                                2 => {
                                    let nbytes_per_block = (bs + 7) / 8;
                                    let row = &pkt.indices_raw
                                        [blk * nbytes_per_block..(blk + 1) * nbytes_per_block];
                                    let full_bytes = bs / 8;
                                    let rem_bits = bs % 8;
                                    let rem_mask: u8 = if rem_bits == 0 {
                                        0
                                    } else {
                                        (1u8 << rem_bits) - 1
                                    };
                                    let mut entry_j = 0usize;
                                    for byte_idx in 0..nbytes_per_block {
                                        let mut byte = row[byte_idx];
                                        if byte_idx == full_bytes && rem_bits > 0 {
                                            byte &= rem_mask;
                                        }
                                        while byte != 0 {
                                            let tz = byte.trailing_zeros() as usize;
                                            let lidx = byte_idx * 8 + tz;
                                            if lidx < bs {
                                                if lidx < valid_len {
                                                    let v = if vb < 16 {
                                                        ((read_int_val(
                                                            pkt.values_raw,
                                                            vb,
                                                            base + entry_j,
                                                        ) as f32)
                                                            * sc)
                                                            * osc
                                                    } else {
                                                        read_f32_val(
                                                            pkt.values_raw,
                                                            vb,
                                                            base + entry_j,
                                                        ) * osc
                                                    };
                                                    let lp = (blk_global_lo + lidx - lo_u) as u64;
                                                    packed.push(
                                                        (lp << 32) | (f32_to_ordered_u32(v) as u64),
                                                    );
                                                }
                                                entry_j += 1;
                                            }
                                            byte &= byte - 1;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }

                    if packed.is_empty() {
                        continue;
                    }
                    packed.sort_unstable();

                    // Single zero-allocation scan over contiguous coordinate groups!
                    let m_total = packed.len();
                    let mut start = 0usize;
                    while start < m_total {
                        let pos = (packed[start] >> 32) as usize;
                        let mut end = start + 1;
                        while end < m_total && ((packed[end] >> 32) as usize) == pos {
                            end += 1;
                        }
                        let cnt = end - start;
                        out_s[pos] = 1;
                        if mode == 2 {
                            // coord_median
                            let mid_lo = start + (cnt - 1) / 2;
                            let mid_hi = start + cnt / 2;
                            let v_lo = ordered_u32_to_f32(packed[mid_lo] as u32) as f64;
                            let v_hi = ordered_u32_to_f32(packed[mid_hi] as u32) as f64;
                            let med = 0.5 * (v_lo + v_hi);
                            out_v[pos] = (med * ((cnt as f64) / k_f64)) as f32;
                        } else {
                            // trimmed_mean
                            let t = ((beta * (cnt as f64)).floor() as usize).min((cnt - 1) / 2);
                            let kept = cnt - 2 * t;
                            let mut sum = 0.0_f64;
                            for p in &packed[start + t..end - t] {
                                sum += ordered_u32_to_f32(*p as u32) as f64;
                            }
                            let scale = (cnt as f64) / ((kept as f64) * k_f64);
                            out_v[pos] = (sum * scale) as f32;
                        }
                        start = end;
                    }
                }
            });
        }
    });

    TRUNK_OK
}

// ---------------------------------------------------------------------------
// HQ4 Result Tensor Encoder (exact parity with csrda_wire._encode_result_tensor)
// ---------------------------------------------------------------------------

/// Encode one `ResultTensor` (`values: &[f32]`, `touched: &[u8]`) into exact
/// `csrda_wire._encode_result_tensor(..., dtype_code=RESULT_HQ4)` bytes!
/// Supports both `LAYOUT_DENSE` and `LAYOUT_SPARSE` automatically using the
/// exact `_sparse_bytes < _dense_bytes` rule from `csrda_wire.py`.
pub fn encode_hq4_result_tensor(
    values: &[f32],
    touched: &[u8],
    block_size: usize,
    workers: usize,
) -> Result<Vec<u8>, i32> {
    let numel = values.len();
    if numel == 0 || touched.len() != numel || block_size == 0 || block_size > (MAX_BLOCK_SIZE as usize) {
        return Err(TRUNK_ERR_BAD_ARG);
    }
    let n_blocks = numel.div_ceil(block_size);
    let n_threads = workers.max(1).min(n_blocks.max(1));

    // Parallel pass 1: check finiteness, compute per-block absmax and per-block touched counts
    let mut scales = vec![0.0_f32; n_blocks];
    let mut counts = vec![0u16; n_blocks];
    let mut has_nonfinite = vec![false; n_threads];
    let blks_per_thread = (n_blocks + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        for (ti, ((sc_chunk, cnt_chunk), nf_slot)) in scales
            .chunks_mut(blks_per_thread)
            .zip(counts.chunks_mut(blks_per_thread))
            .zip(has_nonfinite.iter_mut())
            .enumerate()
        {
            let b_start = ti * blks_per_thread;
            s.spawn(move || {
                for j in 0..sc_chunk.len() {
                    let b = b_start + j;
                    let lo = b * block_size;
                    let hi = (lo + block_size).min(numel);
                    let mut amax = 0.0_f32;
                    let mut cnt = 0u16;
                    for idx in lo..hi {
                        let v = values[idx];
                        if !v.is_finite() {
                            *nf_slot = true;
                            return;
                        }
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                        if touched[idx] != 0 {
                            cnt += 1;
                        }
                    }
                    sc_chunk[j] = (amax / HQ4_QMAX).max(HQ4_SCALE_FLOOR);
                    cnt_chunk[j] = cnt;
                }
            });
        }
    });

    if has_nonfinite.iter().any(|&x| x) {
        return Err(TRUNK_ERR_NONFINITE);
    }

    let nnz: usize = counts.iter().map(|&c| c as usize).sum();
    let dense_bytes = n_blocks * 4 + (numel + 1) / 2;
    let sparse_bytes = n_blocks * 2 + nnz * 2 + n_blocks * 4 + (nnz + 1) / 2;
    let layout = if sparse_bytes < dense_bytes {
        LAYOUT_SPARSE
    } else {
        LAYOUT_DENSE
    };

    if layout == LAYOUT_DENSE {
        let packed_len = (numel + 1) / 2;
        let mut out = vec![0u8; 1 + n_blocks * 4 + packed_len];
        out[0] = LAYOUT_DENSE;
        for (b, &sc) in scales.iter().enumerate() {
            let off = 1 + b * 4;
            out[off..off + 4].copy_from_slice(&sc.to_le_bytes());
        }
        let nib_base = 1 + n_blocks * 4;
        let nib_slice = &mut out[nib_base..];

        // Parallel nibble-pack across byte-aligned chunks!
        let bytes_per_thread = (packed_len + n_threads - 1) / n_threads;
        let scales_ref = &scales;
        std::thread::scope(|s| {
            for (ti, chunk) in nib_slice.chunks_mut(bytes_per_thread).enumerate() {
                let byte_start = ti * bytes_per_thread;
                s.spawn(move || {
                    for j in 0..chunk.len() {
                        let i0 = (byte_start + j) * 2;
                        let b0 = i0 / block_size;
                        let q0 = (values[i0] / scales_ref[b0])
                            .round_ties_even()
                            .clamp(-HQ4_QMAX, HQ4_QMAX) as i8;
                        let lo_nib = (q0 as u8) & 0x0f;
                        let hi_nib = if i0 + 1 < numel {
                            let i1 = i0 + 1;
                            let b1 = i1 / block_size;
                            let q1 = (values[i1] / scales_ref[b1])
                                .round_ties_even()
                                .clamp(-HQ4_QMAX, HQ4_QMAX) as i8;
                            ((q1 as u8) & 0x0f) << 4
                        } else {
                            0
                        };
                        chunk[j] = lo_nib | hi_nib;
                    }
                });
            }
        });
        Ok(out)
    } else {
        // LAYOUT_SPARSE: layout(1) + counts(n_blocks*2) + block_local(nnz*2) + scales(n_blocks*4) + packed_int4((nnz+1)/2)
        let packed_len = (nnz + 1) / 2;
        let mut out = Vec::with_capacity(1 + sparse_bytes);
        out.push(LAYOUT_SPARSE);
        for &c in &counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        let mut qvals: Vec<i8> = Vec::with_capacity(nnz);
        for b in 0..n_blocks {
            if counts[b] == 0 {
                continue;
            }
            let lo = b * block_size;
            let hi = (lo + block_size).min(numel);
            let sc = scales[b];
            for idx in lo..hi {
                if touched[idx] != 0 {
                    out.extend_from_slice(&((idx - lo) as u16).to_le_bytes());
                    let q = (values[idx] / sc)
                        .round_ties_even()
                        .clamp(-HQ4_QMAX, HQ4_QMAX) as i8;
                    qvals.push(q);
                }
            }
        }
        for &sc in &scales {
            out.extend_from_slice(&sc.to_le_bytes());
        }
        let mut k = 0usize;
        while k < qvals.len() {
            let lo_nib = (qvals[k] as u8) & 0x0f;
            let hi_nib = if k + 1 < qvals.len() {
                ((qvals[k + 1] as u8) & 0x0f) << 4
            } else {
                0
            };
            out.push(lo_nib | hi_nib);
            k += 2;
        }
        debug_assert_eq!(out.len(), 1 + n_blocks * 2 + nnz * 2 + n_blocks * 4 + packed_len);
        Ok(out)
    }
}
