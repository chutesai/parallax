//! Kernel #2: Ed25519 verification (single + parallel batch), RFC 8949 §4.2.1 /
//! CONTRACTS.md B1.2 canonical CBOR validator, SHA-256 / BLAKE2b-256 hashing,
//! and learner-tier Merkle proof verification.
//!
//! 100% safe Rust; zero custom cryptography (delegates exclusively to vetted
//! `ed25519-dalek`, `sha2`, and `blake2` crates).

use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest as Blake2Digest};
use ed25519_dalek::{Signature, VerifyingKey};
use sha2::Sha256;

type Blake2b256 = Blake2b<U32>;

pub const DOMAIN_MERKLE_LEAF: &[u8] = b"mesh.learner_vouch.merkle.leaf.v1\x00";
pub const DOMAIN_MERKLE_NODE: &[u8] = b"mesh.learner_vouch.merkle.node.v1\x00";

/// Canonical CBOR check error codes (0 = valid).
pub const CBOR_OK: i32 = 0;
pub const CBOR_ERR_TRUNCATED: i32 = 1;
pub const CBOR_ERR_NON_SHORTEST: i32 = 2;
pub const CBOR_ERR_INDEFINITE: i32 = 3;
pub const CBOR_ERR_BAD_UTF8: i32 = 4;
pub const CBOR_ERR_DEPTH: i32 = 5;
pub const CBOR_ERR_MAP_KEY_TYPE: i32 = 6;
pub const CBOR_ERR_MAP_KEY_ORDER: i32 = 7;
pub const CBOR_ERR_MAP_KEY_DUP: i32 = 8;
pub const CBOR_ERR_FORBIDDEN_TYPE: i32 = 9;
pub const CBOR_ERR_TRAILING: i32 = 10;

/// Field prime P = 2^255 - 19 in little-endian bytes:
/// 0xed, 0xff, ..., 0xff, 0x7f.
const ED25519_P_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

/// Return true iff the encoded Edwards25519 y-coordinate (with sign bit 255 cleared)
/// is strictly less than field prime P = 2^255 - 19.
/// Matches `mesh/wire/ed25519.py:_canonical_non_small` and PyNaCl/libsodium `ref10/open.c`.
#[inline]
fn is_canonical_ed25519_y(point: &[u8; 32]) -> bool {
    let mut y = *point;
    y[31] &= 0x7f;
    // Compare big-endian from most-significant byte down
    let mut i = 32;
    while i > 0 {
        i -= 1;
        if y[i] < ED25519_P_LE[i] {
            return true;
        }
        if y[i] > ED25519_P_LE[i] {
            return false;
        }
    }
    // Equal to P -> non-canonical
    false
}

/// Strict Ed25519 signature verification using `ed25519-dalek`.
///
/// Exact acceptance boundary matching PyNaCl 1.6.2 / libsodium `open.c` and
/// `mesh/wire/ed25519.py`:
/// - `pubkey` has canonical `y < 2^255 - 19` and is not a small-order point (`!is_weak()`).
/// - `sig[0..32]` (`R`) has canonical `y < 2^255 - 19` and is not a small-order point.
/// - `sig[32..64]` (`S`) is canonical (`S < L`).
/// - Strict un-cofactored equation `[S]B - [k]A == R` passes (`verify_strict`).
#[inline]
pub fn ed25519_verify_strict(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    if !is_canonical_ed25519_y(pubkey) {
        return false;
    }
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&sig[..32]);
    if !is_canonical_ed25519_y(&r_bytes) {
        return false;
    }
    let Ok(vk) = VerifyingKey::from_bytes(pubkey) else {
        return false;
    };
    if vk.is_weak() {
        return false;
    }
    let signature = Signature::from_bytes(sig);
    vk.verify_strict(msg, &signature).is_ok()
}

/// Parallel batch Ed25519 strict verification using `std::thread::scope`.
/// Each entry `out[i]` is set to `1` if valid, `0` otherwise.
pub fn ed25519_verify_batch_parallel(
    pubs: &[[u8; 32]],
    msgs: &[&[u8]],
    sigs: &[[u8; 64]],
    out: &mut [u8],
    workers: usize,
) {
    let n = pubs.len();
    debug_assert_eq!(msgs.len(), n);
    debug_assert_eq!(sigs.len(), n);
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let n_threads = workers.max(1).min(n);
    if n_threads == 1 || n < 4 {
        for i in 0..n {
            out[i] = u8::from(ed25519_verify_strict(&pubs[i], msgs[i], &sigs[i]));
        }
        return;
    }
    let chunk_size = (n + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let start = chunk_idx * chunk_size;
            let end = start + out_chunk.len();
            let pubs_slice = &pubs[start..end];
            let msgs_slice = &msgs[start..end];
            let sigs_slice = &sigs[start..end];
            s.spawn(move || {
                for j in 0..out_chunk.len() {
                    out_chunk[j] =
                        u8::from(ed25519_verify_strict(&pubs_slice[j], msgs_slice[j], &sigs_slice[j]));
                }
            });
        }
    });
}

#[inline]
pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let res = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&res);
    out
}

#[inline]
pub fn blake2b_256_digest(data: &[u8]) -> [u8; 32] {
    let mut h = Blake2b256::new();
    h.update(data);
    let res = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&res);
    out
}

/// Verify a learner-tier Merkle proof (exact parity with `learner_tier.verify_merkle_proof`).
/// `sides[i]`: `0` = `'L'` (sibling on left), `1` = `'R'` (sibling on right).
pub fn verify_merkle_proof_bytes(
    leaf_cbor: &[u8],
    sides: &[u8],
    siblings: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    if sides.len() != siblings.len() || sides.len() > 20 {
        return false;
    }
    let mut h = Sha256::new();
    h.update(DOMAIN_MERKLE_LEAF);
    h.update(leaf_cbor);
    let mut cur = [0u8; 32];
    cur.copy_from_slice(&h.finalize());

    for (&side, sib) in sides.iter().zip(siblings.iter()) {
        let mut nh = Sha256::new();
        nh.update(DOMAIN_MERKLE_NODE);
        match side {
            0 => {
                // 'L': sibling is left, cur is right
                nh.update(sib);
                nh.update(&cur);
            }
            1 => {
                // 'R': cur is left, sibling is right
                nh.update(&cur);
                nh.update(sib);
            }
            _ => return false,
        }
        cur.copy_from_slice(&nh.finalize());
    }
    cur == *expected_root
}

/// Zero-allocation RFC 8949 §4.2.1 / CONTRACTS.md B1.2 canonical CBOR validator.
///
/// Enforces exact parity with `mesh/wire/cbor.py`:
/// - Shortest integer encoding (no overlong ai=24..27)
/// - No indefinite lengths (ai=31)
/// - Allowed majors: 0 (uint), 1 (nint), 2 (bstr), 3 (strict UTF-8 tstr),
///   4 (array, depth <= max_depth), 5 (map with strictly sorted unique tstr keys,
///   depth <= max_depth), 7 (only false=20 and true=21; no null/float/simple)
/// - Major 6 (tags) forbidden
/// - Zero trailing bytes
pub fn cbor_check_canonical(data: &[u8], max_depth: usize) -> i32 {
    let mut pos: usize = 0;
    let code = check_item(data, &mut pos, 0, max_depth);
    if code != CBOR_OK {
        return code;
    }
    if pos != data.len() {
        return CBOR_ERR_TRAILING;
    }
    CBOR_OK
}

#[inline]
fn read_head(data: &[u8], pos: &mut usize) -> Result<(u8, u64), i32> {
    if *pos >= data.len() {
        return Err(CBOR_ERR_TRUNCATED);
    }
    let b = data[*pos];
    *pos += 1;
    let major = b >> 5;
    let ai = b & 0x1f;
    if ai < 24 {
        return Ok((major, u64::from(ai)));
    }
    match ai {
        24 => {
            if *pos + 1 > data.len() {
                return Err(CBOR_ERR_TRUNCATED);
            }
            let v = u64::from(data[*pos]);
            *pos += 1;
            if v < 24 && major != 7 {
                return Err(CBOR_ERR_NON_SHORTEST);
            }
            if major == 7 && v < 32 {
                return Err(CBOR_ERR_NON_SHORTEST);
            }
            Ok((major, v))
        }
        25 => {
            if *pos + 2 > data.len() {
                return Err(CBOR_ERR_TRUNCATED);
            }
            let v = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as u64;
            *pos += 2;
            if major != 7 && v <= 0xff {
                return Err(CBOR_ERR_NON_SHORTEST);
            }
            Ok((major, v))
        }
        26 => {
            if *pos + 4 > data.len() {
                return Err(CBOR_ERR_TRUNCATED);
            }
            let v = u32::from_be_bytes([
                data[*pos],
                data[*pos + 1],
                data[*pos + 2],
                data[*pos + 3],
            ]) as u64;
            *pos += 4;
            if major != 7 && v <= 0xffff {
                return Err(CBOR_ERR_NON_SHORTEST);
            }
            Ok((major, v))
        }
        27 => {
            if *pos + 8 > data.len() {
                return Err(CBOR_ERR_TRUNCATED);
            }
            let v = u64::from_be_bytes([
                data[*pos],
                data[*pos + 1],
                data[*pos + 2],
                data[*pos + 3],
                data[*pos + 4],
                data[*pos + 5],
                data[*pos + 6],
                data[*pos + 7],
            ]);
            *pos += 8;
            if major != 7 && v <= 0xffff_ffff {
                return Err(CBOR_ERR_NON_SHORTEST);
            }
            Ok((major, v))
        }
        31 => Err(CBOR_ERR_INDEFINITE),
        _ => Err(CBOR_ERR_FORBIDDEN_TYPE),
    }
}

fn check_item(data: &[u8], pos: &mut usize, depth: usize, max_depth: usize) -> i32 {
    let (major, arg) = match read_head(data, pos) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match major {
        0 | 1 => CBOR_OK,
        2 => {
            let Ok(len) = usize::try_from(arg) else {
                return CBOR_ERR_TRUNCATED;
            };
            if data.len().saturating_sub(*pos) < len {
                return CBOR_ERR_TRUNCATED;
            }
            *pos += len;
            CBOR_OK
        }
        3 => {
            let Ok(len) = usize::try_from(arg) else {
                return CBOR_ERR_TRUNCATED;
            };
            if data.len().saturating_sub(*pos) < len {
                return CBOR_ERR_TRUNCATED;
            }
            let slice = &data[*pos..*pos + len];
            if std::str::from_utf8(slice).is_err() {
                return CBOR_ERR_BAD_UTF8;
            }
            *pos += len;
            CBOR_OK
        }
        4 => {
            if depth + 1 > max_depth {
                return CBOR_ERR_DEPTH;
            }
            let Ok(count) = usize::try_from(arg) else {
                return CBOR_ERR_TRUNCATED;
            };
            // Each element takes at least 1 byte; prevents DoS via huge array header.
            if count > data.len().saturating_sub(*pos) {
                return CBOR_ERR_TRUNCATED;
            }
            for _ in 0..count {
                let c = check_item(data, pos, depth + 1, max_depth);
                if c != CBOR_OK {
                    return c;
                }
            }
            CBOR_OK
        }
        5 => {
            if depth + 1 > max_depth {
                return CBOR_ERR_DEPTH;
            }
            let Ok(count) = usize::try_from(arg) else {
                return CBOR_ERR_TRUNCATED;
            };
            // Each map entry takes at least 2 bytes (key + val).
            if count.saturating_mul(2) > data.len().saturating_sub(*pos) {
                return CBOR_ERR_TRUNCATED;
            }
            let mut prev_key: Option<&[u8]> = None;
            for _ in 0..count {
                let kstart = *pos;
                if kstart >= data.len() {
                    return CBOR_ERR_TRUNCATED;
                }
                if (data[kstart] >> 5) != 3 {
                    return CBOR_ERR_MAP_KEY_TYPE;
                }
                let kc = check_item(data, pos, depth + 1, max_depth);
                if kc != CBOR_OK {
                    return kc;
                }
                let kbytes = &data[kstart..*pos];
                if let Some(prev) = prev_key {
                    match kbytes.cmp(prev) {
                        std::cmp::Ordering::Equal => return CBOR_ERR_MAP_KEY_DUP,
                        std::cmp::Ordering::Less => return CBOR_ERR_MAP_KEY_ORDER,
                        std::cmp::Ordering::Greater => {}
                    }
                }
                prev_key = Some(kbytes);
                let vc = check_item(data, pos, depth + 1, max_depth);
                if vc != CBOR_OK {
                    return vc;
                }
            }
            CBOR_OK
        }
        6 => CBOR_ERR_FORBIDDEN_TYPE,
        7 => {
            // Note: in `mesh/wire/cbor.py`, only ai=20 (false) and ai=21 (true) are allowed.
            // Because read_head rejected ai=24 with v<32, arg==20/21 can only come from ai=20/21
            // unless ai=25/26/27 (floats) happened to decode to 20/21 — check original byte!
            let hdr_byte = data[*pos - 1];
            if (hdr_byte == 0xf4 && arg == 20) || (hdr_byte == 0xf5 && arg == 21) {
                CBOR_OK
            } else {
                CBOR_ERR_FORBIDDEN_TYPE
            }
        }
        _ => CBOR_ERR_FORBIDDEN_TYPE,
    }
}

/// Parallel batch canonical CBOR validation across `workers` threads.
pub fn cbor_check_batch_parallel(
    items: &[&[u8]],
    max_depth: usize,
    out: &mut [i32],
    workers: usize,
) {
    let n = items.len();
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let n_threads = workers.max(1).min(n);
    if n_threads == 1 || n < 16 {
        for i in 0..n {
            out[i] = cbor_check_canonical(items[i], max_depth);
        }
        return;
    }
    let chunk_size = (n + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let start = chunk_idx * chunk_size;
            let end = start + out_chunk.len();
            let slice = &items[start..end];
            s.spawn(move || {
                for j in 0..out_chunk.len() {
                    out_chunk[j] = cbor_check_canonical(slice[j], max_depth);
                }
            });
        }
    });
}
