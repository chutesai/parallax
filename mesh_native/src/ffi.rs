//! C ABI boundary for `mesh_native`.
//!
//! Safety discipline:
//! - Every `unsafe` block in the entire crate lives in this file.
//! - Every `extern "C"` entrypoint validates null pointers and lengths BEFORE
//!   constructing Rust slices, catches panics with `std::panic::catch_unwind` so
//!   unwinding never crosses the FFI boundary, and delegates immediately to 100%
//!   safe Rust functions in `wire_auth`, `head_export`, and `trunk_merge`.

use std::panic::catch_unwind;
use std::slice;

use crate::head_export::{encode_snapshot_and_hash, SnapshotRowRef};
use crate::trunk_merge::{
    encode_hq4_result_tensor, merge_class_streaming, robust_aggregate_csrc, ClassViewSpec,
    OfferBinding, TRUNK_ERR_BAD_ARG,
};
use crate::wire_auth::{
    blake2b_256_digest, cbor_check_batch_parallel, cbor_check_canonical,
    ed25519_verify_batch_parallel, ed25519_verify_strict, sha256_digest,
    verify_merkle_proof_bytes,
};
use crate::MESH_NATIVE_ABI_VERSION;

/// Opaque owned byte buffer returned to Python (freed via `mesh_native_buf_free`).
#[repr(C)]
pub struct OwnedBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl OwnedBuf {
    fn from_vec(mut v: Vec<u8>) -> *mut OwnedBuf {
        let ptr = v.as_mut_ptr();
        let len = v.len();
        let cap = v.capacity();
        std::mem::forget(v);
        Box::into_raw(Box::new(OwnedBuf { ptr, len, cap }))
    }
}

#[no_mangle]
pub extern "C" fn mesh_native_abi_version() -> u32 {
    MESH_NATIVE_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn mesh_native_buf_free(buf: *mut OwnedBuf) {
    if buf.is_null() {
        return;
    }
    // SAFETY: `buf` was allocated by `OwnedBuf::from_vec` via `Box::into_raw` and
    // its `(ptr, len, cap)` came from `Vec<u8>`. Calling free once reclaims both.
    unsafe {
        let owned = Box::from_raw(buf);
        if !owned.ptr.is_null() && owned.cap > 0 {
            let _ = Vec::from_raw_parts(owned.ptr, owned.len, owned.cap);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel #2 FFI: Ed25519, Canonical CBOR, SHA-256, BLAKE2b-256, Merkle Proof
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn mesh_native_ed25519_verify_one(
    pubkey: *const u8,
    msg: *const u8,
    msg_len: usize,
    sig: *const u8,
) -> i32 {
    if pubkey.is_null() || sig.is_null() || (msg.is_null() && msg_len > 0) {
        return 0;
    }
    catch_unwind(|| {
        // SAFETY: Caller passes 32-byte pubkey, 64-byte sig, and `msg_len` bytes at `msg`.
        let (pk, m, sg) = unsafe {
            let pk_s = slice::from_raw_parts(pubkey, 32);
            let sg_s = slice::from_raw_parts(sig, 64);
            let m_s = if msg_len == 0 {
                &[][..]
            } else {
                slice::from_raw_parts(msg, msg_len)
            };
            let mut pk_a = [0u8; 32];
            pk_a.copy_from_slice(pk_s);
            let mut sg_a = [0u8; 64];
            sg_a.copy_from_slice(sg_s);
            (pk_a, m_s, sg_a)
        };
        i32::from(ed25519_verify_strict(&pk, m, &sg))
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn mesh_native_ed25519_verify_batch(
    n: usize,
    pubkeys_flat: *const u8,        // n * 32 bytes
    msgs_ptrs: *const *const u8,    // n pointers
    msgs_lens: *const usize,        // n lengths
    sigs_flat: *const u8,           // n * 64 bytes
    out_ok: *mut u8,                // n bytes (1 = valid, 0 = invalid)
    workers: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if pubkeys_flat.is_null()
        || msgs_ptrs.is_null()
        || msgs_lens.is_null()
        || sigs_flat.is_null()
        || out_ok.is_null()
    {
        return -1;
    }
    catch_unwind(|| {
        // SAFETY: All pointers checked non-null; each array has length `n` (or `n*32`/`n*64`)
        // as required by the C ABI contract.
        let (pubs, msgs, sigs, out) = unsafe {
            let Some(pk_total) = n.checked_mul(32) else {
                return -1;
            };
            let Some(sg_total) = n.checked_mul(64) else {
                return -1;
            };
            let pk_bytes = slice::from_raw_parts(pubkeys_flat, pk_total);
            let sg_bytes = slice::from_raw_parts(sigs_flat, sg_total);
            let mp = slice::from_raw_parts(msgs_ptrs, n);
            let ml = slice::from_raw_parts(msgs_lens, n);
            let out_s = slice::from_raw_parts_mut(out_ok, n);

            let mut pubs_v = Vec::with_capacity(n);
            let mut sigs_v = Vec::with_capacity(n);
            let mut msgs_v = Vec::with_capacity(n);
            for i in 0..n {
                let mut pk = [0u8; 32];
                pk.copy_from_slice(&pk_bytes[i * 32..(i + 1) * 32]);
                pubs_v.push(pk);

                let mut sg = [0u8; 64];
                sg.copy_from_slice(&sg_bytes[i * 64..(i + 1) * 64]);
                sigs_v.push(sg);

                let m = if ml[i] == 0 {
                    &[][..]
                } else {
                    if mp[i].is_null() {
                        return -1;
                    }
                    slice::from_raw_parts(mp[i], ml[i])
                };
                msgs_v.push(m);
            }
            (pubs_v, msgs_v, sigs_v, out_s)
        };
        ed25519_verify_batch_parallel(&pubs, &msgs, &sigs, out, workers);
        0
    })
    .unwrap_or(-2)
}

#[no_mangle]
pub extern "C" fn mesh_native_cbor_check(
    data: *const u8,
    len: usize,
    max_depth: usize,
) -> i32 {
    if data.is_null() && len > 0 {
        return -1;
    }
    catch_unwind(|| {
        // SAFETY: `data` is non-null when `len > 0` and valid for `len` bytes.
        let slice = if len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(data, len) }
        };
        cbor_check_canonical(slice, max_depth)
    })
    .unwrap_or(-2)
}

#[no_mangle]
pub extern "C" fn mesh_native_cbor_check_batch(
    n: usize,
    ptrs: *const *const u8,
    lens: *const usize,
    max_depth: usize,
    out_codes: *mut i32,
    workers: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if ptrs.is_null() || lens.is_null() || out_codes.is_null() {
        return -1;
    }
    catch_unwind(|| {
        // SAFETY: `ptrs`, `lens`, `out_codes` are validated non-null with `n` entries.
        let (items, out) = unsafe {
            let ps = slice::from_raw_parts(ptrs, n);
            let ls = slice::from_raw_parts(lens, n);
            let out_s = slice::from_raw_parts_mut(out_codes, n);
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                if ls[i] == 0 {
                    v.push(&[][..]);
                } else {
                    if ps[i].is_null() {
                        return -1;
                    }
                    v.push(slice::from_raw_parts(ps[i], ls[i]));
                }
            }
            (v, out_s)
        };
        cbor_check_batch_parallel(&items, max_depth, out, workers);
        0
    })
    .unwrap_or(-2)
}

#[no_mangle]
pub extern "C" fn mesh_native_sha256(data: *const u8, len: usize, out32: *mut u8) -> i32 {
    if out32.is_null() || (data.is_null() && len > 0) {
        return -1;
    }
    catch_unwind(|| {
        // SAFETY: `out32` holds 32 writable bytes; `data` holds `len` readable bytes.
        let (src, dst) = unsafe {
            let s = if len == 0 {
                &[][..]
            } else {
                slice::from_raw_parts(data, len)
            };
            (s, slice::from_raw_parts_mut(out32, 32))
        };
        dst.copy_from_slice(&sha256_digest(src));
        0
    })
    .unwrap_or(-2)
}

#[no_mangle]
pub extern "C" fn mesh_native_blake2b_256(data: *const u8, len: usize, out32: *mut u8) -> i32 {
    if out32.is_null() || (data.is_null() && len > 0) {
        return -1;
    }
    catch_unwind(|| {
        // SAFETY: `out32` holds 32 writable bytes; `data` holds `len` readable bytes.
        let (src, dst) = unsafe {
            let s = if len == 0 {
                &[][..]
            } else {
                slice::from_raw_parts(data, len)
            };
            (s, slice::from_raw_parts_mut(out32, 32))
        };
        dst.copy_from_slice(&blake2b_256_digest(src));
        0
    })
    .unwrap_or(-2)
}

#[no_mangle]
pub extern "C" fn mesh_native_verify_merkle_proof(
    leaf_cbor: *const u8,
    leaf_len: usize,
    path_sides: *const u8,
    path_siblings_flat: *const u8, // path_len * 32 bytes
    path_len: usize,
    expected_root32: *const u8,
) -> i32 {
    if expected_root32.is_null()
        || (leaf_cbor.is_null() && leaf_len > 0)
        || (path_len > 0 && (path_sides.is_null() || path_siblings_flat.is_null()))
    {
        return 0;
    }
    catch_unwind(|| {
        // SAFETY: All pointers checked non-null for positive lengths; `expected_root32` is 32 bytes.
        let (leaf, sides, siblings, root) = unsafe {
            let lf = if leaf_len == 0 {
                &[][..]
            } else {
                slice::from_raw_parts(leaf_cbor, leaf_len)
            };
            let sd = if path_len == 0 {
                &[][..]
            } else {
                slice::from_raw_parts(path_sides, path_len)
            };
            let mut sibs = Vec::with_capacity(path_len);
            if path_len > 0 {
                let Some(sib_total) = path_len.checked_mul(32) else {
                    return 0;
                };
                let raw = slice::from_raw_parts(path_siblings_flat, sib_total);
                for i in 0..path_len {
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&raw[i * 32..(i + 1) * 32]);
                    sibs.push(h);
                }
            }
            let mut rt = [0u8; 32];
            rt.copy_from_slice(slice::from_raw_parts(expected_root32, 32));
            (lf, sd, sibs, rt)
        };
        i32::from(verify_merkle_proof_bytes(leaf, sides, &siblings, &root))
    })
    .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Kernel #3 FFI: Native Head Snapshot Export & Canonical CBOR Encoder
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn mesh_native_snapshot_encode(
    n: usize,
    domain_ptrs: *const *const u8,
    domain_lens: *const usize,
    part_ptrs: *const *const u8,
    part_lens: *const usize,
    key_ptrs: *const *const u8,
    key_lens: *const usize,
    row_ptrs: *const *const u8,
    row_lens: *const usize,
    check_row_cbor: u8,
    sort_iarray: u8,
    check_domains: u8,
    max_depth: usize,
    workers: usize,
    out_buf: *mut *mut OwnedBuf,
    out_sha256: *mut u8, // 32 bytes
) -> i32 {
    if out_buf.is_null() || out_sha256.is_null() {
        return -10;
    }
    if n > 0
        && (domain_ptrs.is_null()
            || domain_lens.is_null()
            || part_ptrs.is_null()
            || part_lens.is_null()
            || key_ptrs.is_null()
            || key_lens.is_null()
            || row_ptrs.is_null()
            || row_lens.is_null())
    {
        return -10;
    }
    catch_unwind(|| {
        // SAFETY: All pointer arrays are validated non-null for `n > 0`; `out_buf` and `out_sha256`
        // are non-null writable outputs.
        let rows: Vec<SnapshotRowRef<'_>> = if n == 0 {
            Vec::new()
        } else {
            unsafe {
                let dp = slice::from_raw_parts(domain_ptrs, n);
                let dl = slice::from_raw_parts(domain_lens, n);
                let pp = slice::from_raw_parts(part_ptrs, n);
                let pl = slice::from_raw_parts(part_lens, n);
                let kp = slice::from_raw_parts(key_ptrs, n);
                let kl = slice::from_raw_parts(key_lens, n);
                let rp = slice::from_raw_parts(row_ptrs, n);
                let rl = slice::from_raw_parts(row_lens, n);
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    let mk = |p: *const u8, l: usize| -> Result<&[u8], i32> {
                        if l == 0 {
                            Ok(&[][..])
                        } else if p.is_null() {
                            Err(-10)
                        } else {
                            Ok(slice::from_raw_parts(p, l))
                        }
                    };
                    let d = match mk(dp[i], dl[i]) {
                        Ok(s) => s,
                        Err(e) => return e,
                    };
                    let p = match mk(pp[i], pl[i]) {
                        Ok(s) => s,
                        Err(e) => return e,
                    };
                    let k = match mk(kp[i], kl[i]) {
                        Ok(s) => s,
                        Err(e) => return e,
                    };
                    let r = match mk(rp[i], rl[i]) {
                        Ok(s) => s,
                        Err(e) => return e,
                    };
                    v.push(SnapshotRowRef {
                        domain: d,
                        partition: p,
                        key: k,
                        row: r,
                    });
                }
                v
            }
        };

        match encode_snapshot_and_hash(
            &rows,
            check_row_cbor != 0,
            sort_iarray != 0,
            check_domains != 0,
            max_depth,
            workers,
        ) {
            Ok((bytes, digest)) => {
                // SAFETY: `out_buf` and `out_sha256` validated non-null above.
                unsafe {
                    *out_buf = OwnedBuf::from_vec(bytes);
                    slice::from_raw_parts_mut(out_sha256, 32).copy_from_slice(&digest);
                }
                0
            }
            Err(code) => code,
        }
    })
    .unwrap_or(-11)
}

// ---------------------------------------------------------------------------
// Kernel #1 + Item 3 FFI: Trunk Merge, Robust Stats, HQ4 Encode
// ---------------------------------------------------------------------------

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn mesh_native_trunk_merge_stream(
    numel: usize,
    block_size: usize,
    value_bits: u8,
    wire_lane: u8,
    is_unit_domain: u8,
    n_keys: usize,
    key_offsets: *const usize,
    key_numels: *const usize,
    geometry_hash: u64,
    check_geometry_hash: u8,
    check_binding: u8,
    fragment_id: u64,
    version: u64,
    n_fresh_sem: usize,
    fresh_sem_hashes: *const u64,
    n_debt_sem: usize,
    debt_sem_hashes: *const u64,
    k_offers: usize,
    fresh_ptrs: *const *const u8,
    fresh_lens: *const usize,
    debt_ptrs: *const *const u8,
    debt_lens: *const usize,
    box_ids: *const u64,
    fresh_cids_flat: *const u8, // optional: k_offers * 32 bytes (or null)
    fresh_has_cid: *const u8,   // optional: k_offers bytes (0/1)
    debt_cids_flat: *const u8,  // optional: k_offers * 32 bytes (or null)
    debt_has_cid: *const u8,    // optional: k_offers bytes (0/1)
    weights: *const f64,
    g_norms: *const f64,
    norm_clip_mult: f64,
    norm_floor: f64,
    acc_q: *mut f32,
    acc_u: *mut f32,
    acc_d: *mut f32, // nullable if no debt
    support: *mut u8,
    out_sent_norms: *mut f64,
    out_debt_norms: *mut f64,
    out_densities: *mut f64,
    out_clip_scales: *mut f64,
    out_median_norm: *mut f64,
    out_failed_offer: *mut i32,
    workers: usize,
) -> i32 {
    if n_keys == 0
        || key_offsets.is_null()
        || key_numels.is_null()
        || acc_q.is_null()
        || acc_u.is_null()
        || support.is_null()
        || out_median_norm.is_null()
        || out_failed_offer.is_null()
    {
        return TRUNK_ERR_BAD_ARG;
    }
    if k_offers > 0
        && (fresh_ptrs.is_null()
            || fresh_lens.is_null()
            || debt_ptrs.is_null()
            || debt_lens.is_null()
            || box_ids.is_null()
            || weights.is_null()
            || g_norms.is_null()
            || out_sent_norms.is_null()
            || out_debt_norms.is_null()
            || out_densities.is_null()
            || out_clip_scales.is_null())
    {
        return TRUNK_ERR_BAD_ARG;
    }

    // M2: Verify mutable output buffer address ranges are pairwise disjoint (no aliasing UB).
    if numel > 0 {
        let Some(f32_bytes) = numel.checked_mul(std::mem::size_of::<f32>()) else {
            return TRUNK_ERR_BAD_ARG;
        };
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(4);
        for (ptr, len) in [
            (acc_q as usize, f32_bytes),
            (acc_u as usize, f32_bytes),
            (support as usize, numel),
        ] {
            let Some(end) = ptr.checked_add(len) else {
                return TRUNK_ERR_BAD_ARG;
            };
            ranges.push((ptr, end));
        }
        if !acc_d.is_null() {
            let Some(end) = (acc_d as usize).checked_add(f32_bytes) else {
                return TRUNK_ERR_BAD_ARG;
            };
            ranges.push((acc_d as usize, end));
        }
        for i in 0..ranges.len() {
            for j in (i + 1)..ranges.len() {
                let (a0, a1) = ranges[i];
                let (b0, b1) = ranges[j];
                if a0 < b1 && b0 < a1 {
                    return TRUNK_ERR_BAD_ARG;
                }
            }
        }
    }

    catch_unwind(|| {
        // SAFETY: Every pointer is checked non-null before slicing with its declared length.
        unsafe {
            let view = ClassViewSpec {
                numel,
                block_size,
                value_bits,
                wire_lane,
                is_unit_domain: is_unit_domain != 0,
                key_offsets: slice::from_raw_parts(key_offsets, n_keys).to_vec(),
                key_numels: slice::from_raw_parts(key_numels, n_keys).to_vec(),
                geometry_hash,
                check_geometry_hash: check_geometry_hash != 0,
            };

            let f_sem = if n_fresh_sem > 0 && !fresh_sem_hashes.is_null() {
                slice::from_raw_parts(fresh_sem_hashes, n_fresh_sem)
            } else {
                &[][..]
            };
            let d_sem = if n_debt_sem > 0 && !debt_sem_hashes.is_null() {
                slice::from_raw_parts(debt_sem_hashes, n_debt_sem)
            } else {
                &[][..]
            };

            let mut f_blobs: Vec<&[u8]> = Vec::with_capacity(k_offers);
            let mut d_blobs: Vec<&[u8]> = Vec::with_capacity(k_offers);
            let mut f_binds: Vec<OfferBinding<'_>> = Vec::with_capacity(k_offers);
            let mut d_binds: Vec<OfferBinding<'_>> = Vec::with_capacity(k_offers);

            let ws = if k_offers > 0 {
                slice::from_raw_parts(weights, k_offers)
            } else {
                &[][..]
            };
            let gns = if k_offers > 0 {
                slice::from_raw_parts(g_norms, k_offers)
            } else {
                &[][..]
            };

            if k_offers > 0 {
                let fp = slice::from_raw_parts(fresh_ptrs, k_offers);
                let fl = slice::from_raw_parts(fresh_lens, k_offers);
                let dp = slice::from_raw_parts(debt_ptrs, k_offers);
                let dl = slice::from_raw_parts(debt_lens, k_offers);
                let bids = slice::from_raw_parts(box_ids, k_offers);
                let fhc = if !fresh_has_cid.is_null() && !fresh_cids_flat.is_null() {
                    let Some(cid_total) = k_offers.checked_mul(32) else {
                        return TRUNK_ERR_BAD_ARG;
                    };
                    Some((
                        slice::from_raw_parts(fresh_has_cid, k_offers),
                        slice::from_raw_parts(fresh_cids_flat, cid_total),
                    ))
                } else {
                    None
                };
                let dhc = if !debt_has_cid.is_null() && !debt_cids_flat.is_null() {
                    let Some(cid_total) = k_offers.checked_mul(32) else {
                        return TRUNK_ERR_BAD_ARG;
                    };
                    Some((
                        slice::from_raw_parts(debt_has_cid, k_offers),
                        slice::from_raw_parts(debt_cids_flat, cid_total),
                    ))
                } else {
                    None
                };

                for i in 0..k_offers {
                    if fl[i] > 0 && fp[i].is_null() {
                        return TRUNK_ERR_BAD_ARG;
                    }
                    if dl[i] > 0 && dp[i].is_null() {
                        return TRUNK_ERR_BAD_ARG;
                    }
                    f_blobs.push(if fl[i] == 0 {
                        &[][..]
                    } else {
                        slice::from_raw_parts(fp[i], fl[i])
                    });
                    d_blobs.push(if dl[i] == 0 {
                        &[][..]
                    } else {
                        slice::from_raw_parts(dp[i], dl[i])
                    });
                    let exp_fcid = fhc.and_then(|(flags, flat)| {
                        if flags[i] != 0 {
                            let mut h = [0u8; 32];
                            h.copy_from_slice(&flat[i * 32..(i + 1) * 32]);
                            Some(h)
                        } else {
                            None
                        }
                    });
                    let exp_dcid = dhc.and_then(|(flags, flat)| {
                        if flags[i] != 0 {
                            let mut h = [0u8; 32];
                            h.copy_from_slice(&flat[i * 32..(i + 1) * 32]);
                            Some(h)
                        } else {
                            None
                        }
                    });
                    f_binds.push(OfferBinding {
                        check_binding: check_binding != 0,
                        fragment_id,
                        version,
                        box_id: bids[i],
                        allowed_sem_hashes: f_sem,
                        expected_blake2b: exp_fcid,
                    });
                    d_binds.push(OfferBinding {
                        check_binding: check_binding != 0,
                        fragment_id,
                        version,
                        box_id: bids[i],
                        allowed_sem_hashes: d_sem,
                        expected_blake2b: exp_dcid,
                    });
                }
            }

            let aq = slice::from_raw_parts_mut(acc_q, numel);
            let au = slice::from_raw_parts_mut(acc_u, numel);
            let ad = if acc_d.is_null() {
                None
            } else {
                Some(slice::from_raw_parts_mut(acc_d, numel))
            };
            let sup = slice::from_raw_parts_mut(support, numel);

            let res = merge_class_streaming(
                &view,
                &f_blobs,
                &d_blobs,
                ws,
                gns,
                &f_binds,
                &d_binds,
                norm_clip_mult,
                norm_floor,
                aq,
                au,
                ad,
                sup,
                workers,
            );

            if k_offers > 0 {
                slice::from_raw_parts_mut(out_sent_norms, k_offers)
                    .copy_from_slice(&res.sent_norms);
                slice::from_raw_parts_mut(out_debt_norms, k_offers)
                    .copy_from_slice(&res.debt_norms);
                slice::from_raw_parts_mut(out_densities, k_offers)
                    .copy_from_slice(&res.densities);
                slice::from_raw_parts_mut(out_clip_scales, k_offers)
                    .copy_from_slice(&res.clip_scales);
            }
            *out_median_norm = res.median_norm;
            *out_failed_offer = res.failed_offer_idx;
            res.error_code
        }
    })
    .unwrap_or(-99)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn mesh_native_trunk_robust_aggregate(
    numel: usize,
    block_size: usize,
    value_bits: u8,
    wire_lane: u8,
    n_keys: usize,
    key_offsets: *const usize,
    key_numels: *const usize,
    k_offers: usize,
    fresh_ptrs: *const *const u8,
    fresh_lens: *const usize,
    offer_scales: *const f32,
    mode: u8,
    trim_fraction: f64,
    tile_blocks: usize,
    out_vals: *mut f32,
    out_support: *mut u8,
    out_norms: *mut f64,
    workers: usize,
) -> i32 {
    if n_keys == 0
        || k_offers == 0
        || key_offsets.is_null()
        || key_numels.is_null()
        || fresh_ptrs.is_null()
        || fresh_lens.is_null()
        || offer_scales.is_null()
        || out_vals.is_null()
        || out_support.is_null()
        || out_norms.is_null()
    {
        return TRUNK_ERR_BAD_ARG;
    }
    // M2: Verify out_vals and out_support do not overlap.
    if numel > 0 {
        let Some(f32_bytes) = numel.checked_mul(std::mem::size_of::<f32>()) else {
            return TRUNK_ERR_BAD_ARG;
        };
        let (a0, Some(a1)) = (out_vals as usize, (out_vals as usize).checked_add(f32_bytes)) else {
            return TRUNK_ERR_BAD_ARG;
        };
        let (b0, Some(b1)) = (out_support as usize, (out_support as usize).checked_add(numel)) else {
            return TRUNK_ERR_BAD_ARG;
        };
        if a0 < b1 && b0 < a1 {
            return TRUNK_ERR_BAD_ARG;
        }
    }
    catch_unwind(|| {
        // SAFETY: All pointers checked non-null for their declared lengths above.
        unsafe {
            let view = ClassViewSpec {
                numel,
                block_size,
                value_bits,
                wire_lane,
                is_unit_domain: false,
                key_offsets: slice::from_raw_parts(key_offsets, n_keys).to_vec(),
                key_numels: slice::from_raw_parts(key_numels, n_keys).to_vec(),
                geometry_hash: 0,
                check_geometry_hash: false,
            };
            let fp = slice::from_raw_parts(fresh_ptrs, k_offers);
            let fl = slice::from_raw_parts(fresh_lens, k_offers);
            let sc = slice::from_raw_parts(offer_scales, k_offers);
            let mut blobs = Vec::with_capacity(k_offers);
            for i in 0..k_offers {
                if fl[i] > 0 && fp[i].is_null() {
                    return TRUNK_ERR_BAD_ARG;
                }
                blobs.push(if fl[i] == 0 {
                    &[][..]
                } else {
                    slice::from_raw_parts(fp[i], fl[i])
                });
            }
            let ov = slice::from_raw_parts_mut(out_vals, numel);
            let os = slice::from_raw_parts_mut(out_support, numel);
            let on = slice::from_raw_parts_mut(out_norms, k_offers);
            robust_aggregate_csrc(
                &view,
                &blobs,
                sc,
                mode,
                trim_fraction,
                tile_blocks,
                ov,
                os,
                on,
                workers,
            )
        }
    })
    .unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn mesh_native_encode_hq4_tensor(
    values: *const f32,
    touched: *const u8,
    numel: usize,
    block_size: usize,
    workers: usize,
    out_buf: *mut *mut OwnedBuf,
) -> i32 {
    if out_buf.is_null() || (numel > 0 && (values.is_null() || touched.is_null())) {
        return TRUNK_ERR_BAD_ARG;
    }
    catch_unwind(|| {
        // SAFETY: `values` and `touched` validated non-null for `numel > 0`; `out_buf` non-null.
        let (vs, ts) = if numel == 0 {
            (&[][..], &[][..])
        } else {
            unsafe {
                (
                    slice::from_raw_parts(values, numel),
                    slice::from_raw_parts(touched, numel),
                )
            }
        };
        match encode_hq4_result_tensor(vs, ts, block_size, workers) {
            Ok(bytes) => {
                // SAFETY: `out_buf` validated non-null above.
                unsafe {
                    *out_buf = OwnedBuf::from_vec(bytes);
                }
                0
            }
            Err(code) => code,
        }
    })
    .unwrap_or(-99)
}
