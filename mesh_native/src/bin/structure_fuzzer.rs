//! Structure-aware sanitizer fuzzer for all untrusted-input boundaries of `mesh_native`.
//!
//! Designed to be compiled with AddressSanitizer:
//!   RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Z sanitizer=address" \
//!     cargo build --release --bin structure_fuzzer --target <host-triple>
//!
//! Unlike naive random-byte fuzzing (which fails CSRC magic/header checks on byte 0),
//! every target constructs structurally valid headers/envelopes and mutates bodies,
//! exercising deep parser, validation, norm, fold, robust-aggregate, CBOR, snapshot,
//! Ed25519, Merkle proof, and HQ4 paths through BOTH safe Rust and `extern "C"` FFI.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ed25519_dalek::{Signer, SigningKey};
use mesh_native::ffi::{
    mesh_native_buf_free, mesh_native_cbor_check, mesh_native_ed25519_verify_one,
    mesh_native_encode_hq4_tensor, mesh_native_snapshot_encode, mesh_native_trunk_merge_stream,
    mesh_native_verify_merkle_proof, OwnedBuf,
};
use mesh_native::head_export::{
    encode_snapshot_and_hash, SnapshotRowRef, SNAP_ERR_DUPLICATE_KEY, SNAP_ERR_INVALID_DOMAIN,
    SNAP_ERR_INVALID_KEY, SNAP_ERR_INVALID_PARTITION, SNAP_ERR_INVALID_ROW_CBOR,
    SNAP_ERR_INVALID_UTF8, SNAP_ERR_OUT_OF_ORDER,
};
use mesh_native::trunk_merge::{
    csrc_fresh_l2_norm, merge_class_streaming, parse_and_validate_csrc, robust_aggregate_csrc,
    ClassViewSpec, OfferBinding, TRUNK_ERR_BINDING, TRUNK_ERR_BLOCK_SIZE, TRUNK_ERR_CID_MISMATCH,
    TRUNK_ERR_KEY_META, TRUNK_ERR_MAGIC, TRUNK_ERR_N_KEYS, TRUNK_ERR_NONFINITE, TRUNK_ERR_TRAILING,
    TRUNK_ERR_TRUNCATED, TRUNK_ERR_VALUE_BITS, TRUNK_ERR_VERSION, TRUNK_OK,
};
use mesh_native::wire_auth::{
    cbor_check_canonical, sha256_digest, CBOR_OK, DOMAIN_MERKLE_LEAF, DOMAIN_MERKLE_NODE,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    #[inline]
    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
    #[inline]
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

fn save_corpus_item(dir: &Path, name: &str, data: &[u8]) {
    let _ = fs::create_dir_all(dir);
    let p = dir.join(name);
    if !p.exists() {
        let _ = fs::write(p, data);
    }
}

// ---------------------------------------------------------------------------
// Target 1: Structure-aware CSRC frame + merge/norm/robust fuzzer
// ---------------------------------------------------------------------------

const CSRC_MAGIC: u32 = 0x4353_5243;

fn build_valid_packet_bytes(
    rng: &mut XorShift64,
    numel: usize,
    bs: usize,
    vb: u8,
    sparse_flag: u8,
    k_sparse: usize,
) -> Vec<u8> {
    let nb = numel.div_ceil(bs);
    let mut out = Vec::new();
    let k = if sparse_flag == 0 { bs } else { k_sparse.max(1).min(bs) };
    out.push(sparse_flag);
    out.extend_from_slice(&(k as u16).to_le_bytes());

    // Build scales separately (wire order is values -> scales -> indices)
    let mut scales_buf = Vec::new();
    if vb < 16 {
        for _ in 0..nb {
            let sc = 0.01_f32 + ((rng.usize(200) as f32) * 0.001_f32);
            scales_buf.extend_from_slice(&sc.to_le_bytes());
        }
    }

    // Build indices first so we know padding entries in last block
    let mut last_blk_is_pad = vec![false; k];
    let last_valid = numel - (nb - 1) * bs;
    let mut indices_buf = Vec::new();
    match sparse_flag {
        0 => {
            for j in last_valid..bs {
                last_blk_is_pad[j] = true;
            }
        }
        1 => {
            for b in 0..nb {
                // Pick k distinct indices in 0..bs
                let mut pool: Vec<u16> = (0..bs as u16).collect();
                for j in 0..k {
                    let pick = j + rng.usize(bs - j);
                    pool.swap(j, pick);
                    let idx = pool[j];
                    indices_buf.extend_from_slice(&idx.to_le_bytes());
                    if b + 1 == nb && (idx as usize) >= last_valid {
                        last_blk_is_pad[j] = true;
                    }
                }
            }
        }
        2 => {
            let nbytes = (bs + 7) / 8;
            for b in 0..nb {
                let mut pool: Vec<usize> = (0..bs).collect();
                for j in 0..k {
                    let pick = j + rng.usize(bs - j);
                    pool.swap(j, pick);
                }
                let mut chosen = pool[..k].to_vec();
                chosen.sort_unstable();
                let mut row = vec![0u8; nbytes];
                for (j, &pos) in chosen.iter().enumerate() {
                    row[pos / 8] |= 1u8 << (pos % 8);
                    if b + 1 == nb && pos >= last_valid {
                        last_blk_is_pad[j] = true;
                    }
                }
                indices_buf.extend_from_slice(&row);
            }
        }
        _ => {}
    }

    // Values
    let total = nb * k;
    match vb {
        4 => {
            let nbytes = (total + 1) / 2;
            let mut vbuf = vec![0u8; nbytes];
            for idx in 0..total {
                let b = idx / k;
                let j = idx % k;
                let nib: u8 = if b + 1 == nb && last_blk_is_pad[j] {
                    0
                } else {
                    let v: i8 = ((rng.usize(15) as i8) - 7).clamp(-7, 7);
                    (v as u8) & 0x0f
                };
                if (idx & 1) == 0 {
                    vbuf[idx >> 1] |= nib;
                } else {
                    vbuf[idx >> 1] |= nib << 4;
                }
            }
            out.extend_from_slice(&vbuf);
        }
        8 => {
            for idx in 0..total {
                let b = idx / k;
                let j = idx % k;
                let v: i8 = if b + 1 == nb && last_blk_is_pad[j] {
                    0
                } else {
                    ((rng.usize(255) as i32) - 127) as i8
                };
                out.push(v as u8);
            }
        }
        16 => {
            // Valid f16 values (small integers: 0x3c00 = 1.0, 0xbc00 = -1.0, 0x4000 = 2.0, 0x0000 = 0.0)
            let choices: [u16; 4] = [0x0000, 0x3c00, 0xbc00, 0x4000];
            for idx in 0..total {
                let b = idx / k;
                let j = idx % k;
                let bits = if b + 1 == nb && last_blk_is_pad[j] {
                    0u16
                } else {
                    choices[rng.usize(choices.len())]
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        32 => {
            for idx in 0..total {
                let b = idx / k;
                let j = idx % k;
                let v: f32 = if b + 1 == nb && last_blk_is_pad[j] {
                    0.0
                } else {
                    ((rng.usize(200) as f32) - 100.0) * 0.01
                };
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        _ => {}
    }

    out.extend_from_slice(&scales_buf);
    out.extend_from_slice(&indices_buf);
    out
}

fn build_valid_csrc(
    rng: &mut XorShift64,
    view: &ClassViewSpec,
    frag_id: u32,
    version: u64,
    box_id: u32,
    sem_hash: u64,
) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&CSRC_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // WIRE_VERSION = 2
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&frag_id.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&box_id.to_le_bytes());
    out.extend_from_slice(&view.geometry_hash.to_le_bytes());
    out.extend_from_slice(&sem_hash.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // topology
    out.extend_from_slice(&0u64.to_le_bytes()); // ref_hash
    out.extend_from_slice(&0u64.to_le_bytes()); // applied_seq
    out.extend_from_slice(&(view.block_size as u32).to_le_bytes());
    out.push(view.value_bits);
    out.extend_from_slice(&(view.key_numels.len() as u16).to_le_bytes());
    // Summary: 8 finite f32s
    for _ in 0..8 {
        out.extend_from_slice(&0.5_f32.to_le_bytes());
    }
    let header_len = out.len();

    for &kn in &view.key_numels {
        let nb = kn.div_ceil(view.block_size);
        out.extend_from_slice(&(kn as u64).to_le_bytes());
        out.extend_from_slice(&(nb as u32).to_le_bytes());
        out.push(view.wire_lane);

        let sf = (rng.usize(3)) as u8; // 0, 1, 2
        let ks = 1 + rng.usize(view.block_size);
        let pkt = build_valid_packet_bytes(rng, kn, view.block_size, view.value_bits, sf, ks);
        out.extend_from_slice(&pkt);

        let has_debt = if rng.usize(4) == 0 { 1u8 } else { 0u8 };
        out.push(has_debt);
        if has_debt == 1 {
            let sf_d = (rng.usize(3)) as u8;
            let ks_d = 1 + rng.usize(view.block_size);
            let dpkt = build_valid_packet_bytes(rng, kn, view.block_size, view.value_bits, sf_d, ks_d);
            out.extend_from_slice(&dpkt);
        }
    }
    (out, header_len)
}

fn mutate_body(rng: &mut XorShift64, buf: &mut Vec<u8>, header_len: usize) {
    if buf.len() <= header_len {
        return;
    }
    let body_len = buf.len() - header_len;
    match rng.usize(9) {
        0 => {
            // Single bit flip strictly in the body
            let pos = header_len + rng.usize(body_len);
            buf[pos] ^= 1u8 << rng.usize(8);
        }
        1 => {
            // Multi-byte overwrite in body (inject NaN/Inf/0xFF/0x00)
            let pos = header_len + rng.usize(body_len);
            let special: [&[u8]; 4] = [
                &f32::NAN.to_le_bytes(),
                &f32::INFINITY.to_le_bytes(),
                &(-1.0_f32).to_le_bytes(),
                &[0xff, 0xff, 0xff, 0xff],
            ];
            let pat = special[rng.usize(special.len())];
            for (k, &b) in pat.iter().enumerate() {
                if pos + k < buf.len() {
                    buf[pos + k] = b;
                }
            }
        }
        2 => {
            // Truncate strictly inside body
            let cut = header_len + rng.usize(body_len);
            buf.truncate(cut);
        }
        3 => {
            // Append trailing garbage
            let extra = 1 + rng.usize(16);
            for _ in 0..extra {
                buf.push(rng.u8());
            }
        }
        4 => {
            // Flip sparse_flag byte at key[0] packet start (header_len + 13)
            let sf_pos = header_len + 13;
            if sf_pos < buf.len() {
                buf[sf_pos] = rng.u8();
            }
        }
        5 => {
            // Mutate k (u16) at key[0] packet start + 1
            let k_pos = header_len + 14;
            if k_pos + 1 < buf.len() {
                let bad_k: u16 = match rng.usize(4) {
                    0 => 0,
                    1 => 0xffff,
                    2 => 1,
                    _ => rng.next_u64() as u16,
                };
                buf[k_pos..k_pos + 2].copy_from_slice(&bad_k.to_le_bytes());
            }
        }
        6 => {
            // Mutate random 1..4 positions in body
            let n_muts = 1 + rng.usize(4);
            for _ in 0..n_muts {
                let pos = header_len + rng.usize(body_len);
                buf[pos] = rng.u8();
            }
        }
        7 => {
            // Occasionally mutate header fields too (summary NaN, n_keys, block_size, value_bits)
            let pos = rng.usize(header_len);
            buf[pos] ^= 1u8 << rng.usize(8);
        }
        _ => {
            // Keep completely valid to deeply exercise norm + merge + robust_aggregate!
        }
    }
}

fn run_fuzz_csrc(duration: Duration, corpus_dir: &Path, seed: u64) -> String {
    let mut rng = XorShift64::new(seed);
    let start = Instant::now();

    let mut iters: u64 = 0;
    let mut passed_header: u64 = 0;
    let mut parsed_ok: u64 = 0;
    let mut merged_ok: u64 = 0;
    let mut robust_ok: u64 = 0;
    let mut ffi_calls: u64 = 0;
    let mut rej_header: u64 = 0;
    let mut rej_body: u64 = 0;
    let mut saved_corpus = 0usize;

    let bs_choices = [1usize, 7, 8, 13, 16, 32, 64];
    let vb_choices = [4u8, 8, 16, 32];
    let sem_hashes = [0x1122_3344_5566_7788u64];

    let mut seen_gen = Vec::new();
    let mut gen_counter = 0u32;

    while start.elapsed() < duration {
        let bs = bs_choices[rng.usize(bs_choices.len())];
        let vb = vb_choices[rng.usize(vb_choices.len())];
        let n_keys = 1 + rng.usize(3);
        let mut key_offsets = Vec::with_capacity(n_keys);
        let mut key_numels = Vec::with_capacity(n_keys);
        let mut cur = 0usize;
        for _ in 0..n_keys {
            let kn = 1 + rng.usize(bs * 3 + 5);
            key_offsets.push(cur);
            key_numels.push(kn);
            cur += kn;
        }
        let numel = cur;
        let view = ClassViewSpec {
            numel,
            block_size: bs,
            value_bits: vb,
            wire_lane: (rng.usize(2)) as u8,
            is_unit_domain: rng.bool(),
            key_offsets: key_offsets.clone(),
            key_numels: key_numels.clone(),
            geometry_hash: 0xaabb_ccdd_eeff_0011,
            check_geometry_hash: true,
        };
        let binding = OfferBinding {
            check_binding: true,
            fragment_id: 3,
            version: 7,
            box_id: 42,
            allowed_sem_hashes: &sem_hashes,
            expected_blake2b: None,
        };

        let (mut frame, header_len) = build_valid_csrc(&mut rng, &view, 3, 7, 42, sem_hashes[0]);
        mutate_body(&mut rng, &mut frame, header_len);

        if saved_corpus < 32 {
            save_corpus_item(corpus_dir, &format!("csrc_{saved_corpus:03}.bin"), &frame);
            saved_corpus += 1;
        }

        iters += 1;
        match parse_and_validate_csrc(&frame, &view, &binding, &mut seen_gen, &mut gen_counter) {
            Ok(csrc) => {
                passed_header += 1;
                parsed_ok += 1;
                let us = if view.is_unit_domain { Some(1.25_f32) } else { None };
                let nrm = csrc_fresh_l2_norm(&csrc, us);
                assert!(nrm >= 0.0 || nrm.is_nan());

                // Periodically exercise full streaming merge + robust_aggregate + raw C FFI!
                if (parsed_ok & 7) == 0 {
                    let mut aq = vec![0.0_f32; numel];
                    let mut au = vec![0.0_f32; numel];
                    let mut ad = vec![0.0_f32; numel];
                    let mut sup = vec![0u8; numel];
                    let f_blobs = [frame.as_slice()];
                    let d_blobs = [&[][..]];
                    let ws = [1.0_f64];
                    let gns = [1.25_f64];
                    let f_binds = [binding.clone()];
                    let d_binds = [binding.clone()];
                    let res = merge_class_streaming(
                        &view, &f_blobs, &d_blobs, &ws, &gns, &f_binds, &d_binds,
                        3.0, 1e-12, &mut aq, &mut au, Some(&mut ad), &mut sup, 2,
                    );
                    if res.error_code == TRUNK_OK {
                        merged_ok += 1;
                    }

                    let mut rv = vec![0.0_f32; numel];
                    let mut rs = vec![0u8; numel];
                    let mut rn = vec![0.0_f64; 1];
                    let rrc = robust_aggregate_csrc(
                        &view, &f_blobs, &[1.0_f32], 1 + ((parsed_ok as u8) & 1),
                        0.20, 4, &mut rv, &mut rs, &mut rn, 2,
                    );
                    if rrc == TRUNK_OK {
                        robust_ok += 1;
                    }
                }
            }
            Err(code) => {
                if matches!(
                    code,
                    TRUNK_ERR_MAGIC | TRUNK_ERR_VERSION | TRUNK_ERR_BLOCK_SIZE | TRUNK_ERR_VALUE_BITS | TRUNK_ERR_N_KEYS
                ) {
                    rej_header += 1;
                } else {
                    // Reached past header into key metadata / packet / scale / index / padding / trailing!
                    passed_header += 1;
                    rej_body += 1;
                    let _ = (TRUNK_ERR_TRUNCATED, TRUNK_ERR_NONFINITE, TRUNK_ERR_BINDING, TRUNK_ERR_KEY_META, TRUNK_ERR_TRAILING, TRUNK_ERR_CID_MISMATCH);
                }
            }
        }

        // Exercise raw C FFI directly on mutated frames too
        if (iters & 31) == 0 {
            let mut aq = vec![0.0_f32; numel];
            let mut au = vec![0.0_f32; numel];
            let mut sup = vec![0u8; numel];
            let fptrs = [frame.as_ptr()];
            let flens = [frame.len()];
            let dptrs = [std::ptr::null::<u8>()];
            let dlens = [0usize];
            let bids = [42u64];
            let ws = [1.0_f64];
            let gns = [1.0_f64];
            let mut out_s = [0.0_f64];
            let mut out_d = [0.0_f64];
            let mut out_dn = [0.0_f64];
            let mut out_cl = [0.0_f64];
            let mut out_med = 0.0_f64;
            let mut out_fail = -1i32;
            let _rc = mesh_native_trunk_merge_stream(
                numel, bs, vb, view.wire_lane, u8::from(view.is_unit_domain),
                n_keys, key_offsets.as_ptr(), key_numels.as_ptr(),
                view.geometry_hash, 1, 1, 3, 7,
                sem_hashes.len(), sem_hashes.as_ptr(), 0, std::ptr::null(),
                1, fptrs.as_ptr(), flens.as_ptr(), dptrs.as_ptr(), dlens.as_ptr(),
                bids.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                ws.as_ptr(), gns.as_ptr(), 0.0, 1e-12,
                aq.as_mut_ptr(), au.as_mut_ptr(), std::ptr::null_mut(), sup.as_mut_ptr(),
                out_s.as_mut_ptr(), out_d.as_mut_ptr(), out_dn.as_mut_ptr(), out_cl.as_mut_ptr(),
                &mut out_med, &mut out_fail, 2,
            );
            ffi_calls += 1;
        }
    }

    format!(
        "{{\"target\":\"csrc_frame\",\"elapsed_s\":{:.2},\"iters\":{},\"passed_header\":{},\"parsed_ok\":{},\"merged_ok\":{},\"robust_ok\":{},\"ffi_calls\":{},\"rej_header\":{},\"rej_body\":{},\"crashes\":0}}",
        start.elapsed().as_secs_f64(), iters, passed_header, parsed_ok, merged_ok, robust_ok, ffi_calls, rej_header, rej_body
    )
}

// ---------------------------------------------------------------------------
// Target 2: Structure-aware Canonical CBOR fuzzer
// ---------------------------------------------------------------------------

fn gen_valid_cbor(rng: &mut XorShift64, depth: usize, out: &mut Vec<u8>) {
    let choice = if depth >= 5 { rng.usize(5) } else { rng.usize(7) };
    match choice {
        0 => {
            // uint (major 0)
            let v = match rng.usize(5) {
                0 => rng.usize(24) as u64,
                1 => (24 + rng.usize(232)) as u64,
                2 => (256 + rng.usize(65000)) as u64,
                3 => 70_000 + (rng.next_u64() & 0xffff_ffff),
                _ => (1u64 << 33) + rng.next_u64(),
            };
            write_cbor_head(out, 0, v);
        }
        1 => {
            // nint (major 1)
            write_cbor_head(out, 1, rng.usize(500) as u64);
        }
        2 => {
            // bstr (major 2)
            let len = rng.usize(20);
            write_cbor_head(out, 2, len as u64);
            for _ in 0..len {
                out.push(rng.u8());
            }
        }
        3 => {
            // tstr (major 3, valid UTF-8)
            let len = rng.usize(16);
            write_cbor_head(out, 3, len as u64);
            for _ in 0..len {
                out.push(b'a' + (rng.usize(26) as u8));
            }
        }
        4 => {
            // bool (major 7: 0xf4 or 0xf5)
            out.push(if rng.bool() { 0xf5 } else { 0xf4 });
        }
        5 => {
            // array (major 4)
            let len = rng.usize(5);
            write_cbor_head(out, 4, len as u64);
            for _ in 0..len {
                gen_valid_cbor(rng, depth + 1, out);
            }
        }
        _ => {
            // map (major 5) with strictly sorted unique tstr keys
            let len = rng.usize(5);
            let mut keys: Vec<Vec<u8>> = Vec::new();
            for i in 0..len {
                let mut k = vec![b'a' + (i as u8)];
                if rng.bool() {
                    k.push(b'0' + (rng.usize(10) as u8));
                }
                keys.push(k);
            }
            keys.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            keys.dedup();
            write_cbor_head(out, 5, keys.len() as u64);
            for k in &keys {
                write_cbor_head(out, 3, k.len() as u64);
                out.extend_from_slice(k);
                gen_valid_cbor(rng, depth + 1, out);
            }
        }
    }
}

fn write_cbor_head(out: &mut Vec<u8>, major: u8, val: u64) {
    let m = major << 5;
    if val < 24 {
        out.push(m | (val as u8));
    } else if val <= 0xff {
        out.push(m | 24);
        out.push(val as u8);
    } else if val <= 0xffff {
        out.push(m | 25);
        out.extend_from_slice(&(val as u16).to_be_bytes());
    } else if val <= 0xffff_ffff {
        out.push(m | 26);
        out.extend_from_slice(&(val as u32).to_be_bytes());
    } else {
        out.push(m | 27);
        out.extend_from_slice(&val.to_be_bytes());
    }
}

fn run_fuzz_cbor(duration: Duration, corpus_dir: &Path, seed: u64) -> String {
    let mut rng = XorShift64::new(seed);
    let start = Instant::now();
    let mut iters = 0u64;
    let mut ok_cnt = 0u64;
    let mut rej_cnt = 0u64;
    let mut saved = 0usize;
    let mut buf = Vec::with_capacity(256);

    while start.elapsed() < duration {
        buf.clear();
        gen_valid_cbor(&mut rng, 0, &mut buf);
        match rng.usize(8) {
            0 => {} // pure valid canonical CBOR
            1 if !buf.is_empty() => {
                let p = rng.usize(buf.len());
                buf[p] ^= 1u8 << rng.usize(8);
            }
            2 if !buf.is_empty() => {
                let cut = rng.usize(buf.len());
                buf.truncate(cut);
            }
            3 => {
                buf.push(rng.u8());
            }
            4 => {
                // Inject non-shortest or indefinite or forbidden major 6/7
                let bad = [0x18, 0x00, 0x9f, 0xff, 0xf6, 0xf9, 0xc0, 0xbf];
                if !buf.is_empty() {
                    let p = rng.usize(buf.len());
                    buf[p] = bad[rng.usize(bad.len())];
                }
            }
            5 => {
                // Inject invalid UTF-8
                if !buf.is_empty() {
                    let p = rng.usize(buf.len());
                    buf[p] = 0xff;
                }
            }
            6 => {
                // Deeply nested arrays exceeding depth 8
                buf.clear();
                let d = 7 + rng.usize(6);
                for _ in 0..d {
                    buf.push(0x81);
                }
                buf.push(0x00);
            }
            _ => {
                // Huge length bomb (must reject immediately without OOM/panic)
                buf.clear();
                buf.extend_from_slice(&[0x9b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
            }
        }
        if saved < 32 {
            save_corpus_item(corpus_dir, &format!("cbor_{saved:03}.bin"), &buf);
            saved += 1;
        }
        let code = if (iters & 7) == 0 {
            mesh_native_cbor_check(buf.as_ptr(), buf.len(), 8)
        } else {
            cbor_check_canonical(&buf, 8)
        };
        iters += 1;
        if code == CBOR_OK {
            ok_cnt += 1;
        } else {
            rej_cnt += 1;
        }
    }
    format!(
        "{{\"target\":\"cbor_canonical\",\"elapsed_s\":{:.2},\"iters\":{},\"accepted_ok\":{},\"rejected\":{},\"crashes\":0}}",
        start.elapsed().as_secs_f64(), iters, ok_cnt, rej_cnt
    )
}

// ---------------------------------------------------------------------------
// Target 3: Structure-aware Head Snapshot Export fuzzer
// ---------------------------------------------------------------------------

fn run_fuzz_snapshot(duration: Duration, corpus_dir: &Path, seed: u64) -> String {
    let mut rng = XorShift64::new(seed);
    let start = Instant::now();
    let mut iters = 0u64;
    let mut ok_cnt = 0u64;
    let mut rej_dom = 0u64;
    let mut rej_part = 0u64;
    let mut rej_key = 0u64;
    let mut rej_cbor = 0u64;
    let mut rej_ord = 0u64;
    let mut rej_utf8 = 0u64;
    let mut saved = 0usize;

    let domains: [&[u8]; 10] = [
        b"members", b"ownership", b"grants", b"placement", b"relays", b"services",
        b"heads", b"admission", b"", b"\xff\xfe",
    ];
    let parts: [&[u8]; 9] = [
        b"0", b"1", b"42", b"9999999999999999999999999999999999999999999999999999999999999999999999",
        b"01", b"main", b"", b"-1", b"\xff",
    ];

    while start.elapsed() < duration {
        let n_rows = rng.usize(12);
        let mut dom_vecs: Vec<Vec<u8>> = Vec::with_capacity(n_rows);
        let mut part_vecs: Vec<Vec<u8>> = Vec::with_capacity(n_rows);
        let mut key_vecs: Vec<Vec<u8>> = Vec::with_capacity(n_rows);
        let mut row_vecs: Vec<Vec<u8>> = Vec::with_capacity(n_rows);

        for i in 0..n_rows {
            let d = if rng.usize(5) == 0 {
                domains[rng.usize(domains.len())].to_vec()
            } else {
                domains[rng.usize(6)].to_vec()
            };
            let p = if rng.usize(5) == 0 {
                parts[rng.usize(parts.len())].to_vec()
            } else {
                parts[rng.usize(4)].to_vec()
            };
            let k = match rng.usize(10) {
                0 => b"/leading".to_vec(),
                1 => b"a//b".to_vec(),
                2 => Vec::new(),
                3 => vec![0xff, 0xfe],
                _ => format!("k/{}/{}", i, rng.usize(8)).into_bytes(),
            };
            let mut r = Vec::new();
            gen_valid_cbor(&mut rng, 0, &mut r);
            if rng.usize(8) == 0 && !r.is_empty() {
                let pos = rng.usize(r.len());
                r[pos] = 0x9f; // break canonical CBOR
            }
            dom_vecs.push(d);
            part_vecs.push(p);
            key_vecs.push(k);
            row_vecs.push(r);
        }

        let refs: Vec<SnapshotRowRef<'_>> = (0..n_rows)
            .map(|i| SnapshotRowRef {
                domain: &dom_vecs[i],
                partition: &part_vecs[i],
                key: &key_vecs[i],
                row: &row_vecs[i],
            })
            .collect();
        let sort_flag = rng.bool();

        let res = encode_snapshot_and_hash(&refs, true, sort_flag, true, 8, 2);
        match res {
            Ok((bytes, _sha)) => {
                ok_cnt += 1;
                if saved < 24 {
                    save_corpus_item(corpus_dir, &format!("snap_{saved:03}.cbor"), &bytes);
                    saved += 1;
                }
            }
            Err(c) => match c {
                SNAP_ERR_INVALID_DOMAIN => rej_dom += 1,
                SNAP_ERR_INVALID_PARTITION => rej_part += 1,
                SNAP_ERR_INVALID_KEY => rej_key += 1,
                SNAP_ERR_INVALID_ROW_CBOR => rej_cbor += 1,
                SNAP_ERR_DUPLICATE_KEY | SNAP_ERR_OUT_OF_ORDER => rej_ord += 1,
                SNAP_ERR_INVALID_UTF8 => rej_utf8 += 1,
                _ => {}
            },
        }

        // Exercise raw C FFI + OwnedBuf free every 8th iteration
        if (iters & 7) == 0 {
            let dp: Vec<*const u8> = dom_vecs.iter().map(|v| v.as_ptr()).collect();
            let dl: Vec<usize> = dom_vecs.iter().map(|v| v.len()).collect();
            let pp: Vec<*const u8> = part_vecs.iter().map(|v| v.as_ptr()).collect();
            let pl: Vec<usize> = part_vecs.iter().map(|v| v.len()).collect();
            let kp: Vec<*const u8> = key_vecs.iter().map(|v| v.as_ptr()).collect();
            let kl: Vec<usize> = key_vecs.iter().map(|v| v.len()).collect();
            let rp: Vec<*const u8> = row_vecs.iter().map(|v| v.as_ptr()).collect();
            let rl: Vec<usize> = row_vecs.iter().map(|v| v.len()).collect();
            let mut out_buf: *mut OwnedBuf = std::ptr::null_mut();
            let mut out_sha = [0u8; 32];
            let rc = mesh_native_snapshot_encode(
                n_rows, dp.as_ptr(), dl.as_ptr(), pp.as_ptr(), pl.as_ptr(),
                kp.as_ptr(), kl.as_ptr(), rp.as_ptr(), rl.as_ptr(),
                1, u8::from(sort_flag), 1, 8, 2, &mut out_buf, out_sha.as_mut_ptr(),
            );
            if rc == 0 {
                mesh_native_buf_free(out_buf);
            }
        }
        iters += 1;
    }

    format!(
        "{{\"target\":\"head_snapshot\",\"elapsed_s\":{:.2},\"iters\":{},\"accepted_ok\":{},\"rej_dom\":{},\"rej_part\":{},\"rej_key\":{},\"rej_cbor\":{},\"rej_order_dup\":{},\"rej_utf8\":{},\"crashes\":0}}",
        start.elapsed().as_secs_f64(), iters, ok_cnt, rej_dom, rej_part, rej_key, rej_cbor, rej_ord, rej_utf8
    )
}

// ---------------------------------------------------------------------------
// Target 4: Structure-aware Wire Auth & HQ4 C FFI fuzzer
// ---------------------------------------------------------------------------

fn run_fuzz_wire_auth_ffi(duration: Duration, corpus_dir: &Path, seed: u64) -> String {
    let mut rng = XorShift64::new(seed);
    let start = Instant::now();
    let mut iters = 0u64;
    let mut ed_ok = 0u64;
    let mut ed_rej = 0u64;
    let mut merkle_ok = 0u64;
    let mut merkle_rej = 0u64;
    let mut hq4_ok = 0u64;
    let mut hq4_rej = 0u64;
    let mut saved = 0usize;

    let sk = SigningKey::from_bytes(&[0x42u8; 32]);
    let valid_pk = sk.verifying_key().to_bytes();

    while start.elapsed() < duration {
        // 1. Ed25519 FFI (valid + mutated + non-canonical y>=P + small-order)
        let mlen = rng.usize(128);
        let mut msg = vec![0u8; mlen];
        for b in &mut msg {
            *b = rng.u8();
        }
        let mut pk = valid_pk;
        let mut sig = sk.sign(&msg).to_bytes();
        match rng.usize(6) {
            0 => {} // valid
            1 => {
                let p = rng.usize(64);
                sig[p] ^= 1u8 << rng.usize(8);
            }
            2 => {
                // Non-canonical y = P
                pk = [0xff; 32];
                pk[0] = 0xed;
                pk[31] = 0x7f;
            }
            3 => {
                // Small-order identity point
                pk = [0u8; 32];
                pk[0] = 1;
            }
            4 => {
                // Non-canonical R = P
                sig[0] = 0xed;
                for j in 1..31 {
                    sig[j] = 0xff;
                }
                sig[31] = 0x7f;
            }
            _ => {
                // Non-canonical S = 0xff..ff
                for j in 32..64 {
                    sig[j] = 0xff;
                }
            }
        }
        let rc_ed = mesh_native_ed25519_verify_one(pk.as_ptr(), msg.as_ptr(), msg.len(), sig.as_ptr());
        if rc_ed == 1 {
            ed_ok += 1;
        } else {
            ed_rej += 1;
        }

        // 2. Merkle proof FFI (depths 0..22, valid + corrupted)
        let depth = rng.usize(23);
        let leaf = &msg;
        let mut sides = Vec::with_capacity(depth);
        let mut sibs_flat = Vec::with_capacity(depth * 32);
        let mut cur = {
            let mut tmp = Vec::with_capacity(DOMAIN_MERKLE_LEAF.len() + leaf.len());
            tmp.extend_from_slice(DOMAIN_MERKLE_LEAF);
            tmp.extend_from_slice(leaf);
            sha256_digest(&tmp)
        };
        for _ in 0..depth {
            let side = if rng.usize(12) == 0 { 2u8 } else { rng.usize(2) as u8 };
            let mut sib = [0u8; 32];
            for b in &mut sib {
                *b = rng.u8();
            }
            sides.push(side);
            sibs_flat.extend_from_slice(&sib);
            let mut tmp = Vec::with_capacity(DOMAIN_MERKLE_NODE.len() + 64);
            tmp.extend_from_slice(DOMAIN_MERKLE_NODE);
            if side == 0 {
                tmp.extend_from_slice(&sib);
                tmp.extend_from_slice(&cur);
            } else {
                tmp.extend_from_slice(&cur);
                tmp.extend_from_slice(&sib);
            }
            cur = sha256_digest(&tmp);
        }
        if rng.bool() {
            cur[0] ^= 1;
        }
        let rc_m = mesh_native_verify_merkle_proof(
            leaf.as_ptr(), leaf.len(),
            if depth > 0 { sides.as_ptr() } else { std::ptr::null() },
            if depth > 0 { sibs_flat.as_ptr() } else { std::ptr::null() },
            depth, cur.as_ptr(),
        );
        if rc_m == 1 {
            merkle_ok += 1;
        } else {
            merkle_rej += 1;
        }

        // 3. HQ4 tensor encode FFI (including 0-len, NaN, Inf, sparse/dense, odd sizes)
        if (iters & 3) == 0 {
            let n = rng.usize(260);
            let bs = [0usize, 1, 7, 16, 64, 256][rng.usize(6)];
            let mut vals = vec![0.0_f32; n];
            let mut touched = vec![0u8; n];
            for i in 0..n {
                touched[i] = u8::from(rng.bool());
                vals[i] = match rng.usize(20) {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => -0.0,
                    _ => ((rng.usize(1000) as f32) - 500.0) * 0.001,
                };
            }
            let mut out_buf: *mut OwnedBuf = std::ptr::null_mut();
            let rc_h = mesh_native_encode_hq4_tensor(
                if n > 0 { vals.as_ptr() } else { std::ptr::null() },
                if n > 0 { touched.as_ptr() } else { std::ptr::null() },
                n, bs, 2, &mut out_buf,
            );
            if rc_h == 0 {
                hq4_ok += 1;
                if saved < 16 {
                    // SAFETY: rc_h == 0 guarantees valid OwnedBuf
                    unsafe {
                        let ob = &*out_buf;
                        let slice = std::slice::from_raw_parts(ob.ptr, ob.len);
                        save_corpus_item(corpus_dir, &format!("hq4_{saved:03}.bin"), slice);
                    }
                    saved += 1;
                }
                mesh_native_buf_free(out_buf);
            } else {
                hq4_rej += 1;
            }
        }
        iters += 1;
    }

    format!(
        "{{\"target\":\"wire_auth_ffi\",\"elapsed_s\":{:.2},\"iters\":{},\"ed_ok\":{},\"ed_rej\":{},\"merkle_ok\":{},\"merkle_rej\":{},\"hq4_ok\":{},\"hq4_rej\":{},\"crashes\":0}}",
        start.elapsed().as_secs_f64(), iters, ed_ok, ed_rej, merkle_ok, merkle_rej, hq4_ok, hq4_rej
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: structure_fuzzer <csrc_frame|cbor_canonical|head_snapshot|wire_auth_ffi> <seconds> <corpus_dir> [seed]");
        std::process::exit(2);
    }
    let target = args[1].as_str();
    let secs: u64 = args[2].parse().expect("seconds must be uint");
    let corpus_dir = PathBuf::from(&args[3]);
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20261215);
    let dur = Duration::from_secs(secs);

    let summary = match target {
        "csrc_frame" => run_fuzz_csrc(dur, &corpus_dir, seed),
        "cbor_canonical" => run_fuzz_cbor(dur, &corpus_dir, seed),
        "head_snapshot" => run_fuzz_snapshot(dur, &corpus_dir, seed),
        "wire_auth_ffi" => run_fuzz_wire_auth_ffi(dur, &corpus_dir, seed),
        other => {
            eprintln!("unknown fuzz target: {other}");
            std::process::exit(2);
        }
    };
    println!("{summary}");
}
