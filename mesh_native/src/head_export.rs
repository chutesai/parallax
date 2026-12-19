//! Kernel #3: Native Head Snapshot Export, Canonical CBOR iarray Sort & Encode,
//! Parallel Row Validation, and SHA-256 CID Computation.
//!
//! Produces BIT-FOR-BIT identical bytes to:
//!   `mesh.control.schema.snapshot_bytes(cbor.sorted_iarray(elements, ("domain", "partition", "k")))`
//! while validating every row's canonical CBOR in parallel across native threads
//! with the Python GIL released.
//!
//! 100% safe Rust.

use crate::wire_auth::{cbor_check_canonical, sha256_digest, CBOR_OK};

pub const SNAP_OK: i32 = 0;
pub const SNAP_ERR_INVALID_DOMAIN: i32 = -1;
pub const SNAP_ERR_INVALID_PARTITION: i32 = -2;
pub const SNAP_ERR_INVALID_KEY: i32 = -3;
pub const SNAP_ERR_INVALID_ROW_CBOR: i32 = -4;
pub const SNAP_ERR_DUPLICATE_KEY: i32 = -5;
pub const SNAP_ERR_OUT_OF_ORDER: i32 = -6;
pub const SNAP_ERR_INVALID_UTF8: i32 = -7;

// Allowed control-plane domains generated at build time from `mesh/control/schema.py:DOMAINS`.
include!(concat!(env!("OUT_DIR"), "/schema_rules.rs"));

pub struct SnapshotRowRef<'a> {
    pub domain: &'a [u8],
    pub partition: &'a [u8],
    pub key: &'a [u8],
    pub row: &'a [u8],
}

#[inline]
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

#[inline]
fn cbor_head_len(val: u64) -> usize {
    if val < 24 {
        1
    } else if val <= 0xff {
        2
    } else if val <= 0xffff {
        3
    } else if val <= 0xffff_ffff {
        5
    } else {
        9
    }
}

/// Compare two UTF-8 strings by their canonical RFC 8949 CBOR tstr encoding order.
/// Because canonical CBOR encodes tstr as (shortest length header || utf8 bytes) and
/// shorter length headers always compare smaller than longer length headers,
/// canonical CBOR tstr ordering is EXACTLY `(a.len(), a).cmp(&(b.len(), b))`.
#[inline]
fn cmp_cbor_tstr(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

#[inline]
fn cmp_iarray_key(a: &SnapshotRowRef<'_>, b: &SnapshotRowRef<'_>) -> std::cmp::Ordering {
    cmp_cbor_tstr(a.domain, b.domain)
        .then_with(|| cmp_cbor_tstr(a.partition, b.partition))
        .then_with(|| cmp_cbor_tstr(a.key, b.key))
}

#[inline]
fn is_valid_partition(p: &[u8]) -> bool {
    // Exact match to `mesh/control/schema.py:_PARTITION = re.compile(r"^(0|[1-9][0-9]*)$")`.
    if p.is_empty() {
        return false;
    }
    if p == b"0" {
        return true;
    }
    (b'1'..=b'9').contains(&p[0]) && p[1..].iter().all(|c| c.is_ascii_digit())
}

#[inline]
fn is_valid_key_suffix(k: &[u8]) -> bool {
    if k.is_empty() || k[0] == b'/' {
        return false;
    }
    // Reject "//" anywhere in key suffix.
    !k.windows(2).any(|w| w == b"//")
}

/// Validate all rows (including parallel canonical CBOR check of `row` bytes),
/// optionally sort by canonical CBOR iarray order `("domain", "partition", "k")`
/// (or verify strictly increasing order when `sort_iarray == false`),
/// encode the canonical CBOR array, and compute SHA-256 digest in one pass.
///
/// Exact RFC 8949 §4.2.1 map key order for `{"domain", "k", "partition", "row"}`:
///   1. `"k"`         (len 1, CBOR `0x61 0x6b`)
///   2. `"row"`       (len 3, CBOR `0x63 0x72 0x6f 0x77`)
///   3. `"domain"`    (len 6, CBOR `0x66 0x64 0x6f 0x6d 0x61 0x69 0x6e`)
///   4. `"partition"` (len 9, CBOR `0x69 0x70 0x61 0x72 0x74 0x69 0x74 0x69 0x6f 0x6e`)
pub fn encode_snapshot_and_hash(
    rows: &[SnapshotRowRef<'_>],
    check_row_cbor: bool,
    sort_iarray: bool,
    check_domains: bool,
    max_depth: usize,
    workers: usize,
) -> Result<(Vec<u8>, [u8; 32]), i32> {
    let n = rows.len();

    // Step 1: Validate fields & row CBOR in parallel across `workers` threads.
    let mut err_codes = vec![SNAP_OK; n];
    let n_threads = workers.max(1).min(n.max(1));

    let validate_slice = |slice: &[SnapshotRowRef<'_>], codes: &mut [i32]| {
        for (r, code_slot) in slice.iter().zip(codes.iter_mut()) {
            if std::str::from_utf8(r.domain).is_err()
                || std::str::from_utf8(r.partition).is_err()
                || std::str::from_utf8(r.key).is_err()
            {
                *code_slot = SNAP_ERR_INVALID_UTF8;
                continue;
            }
            if check_domains && !VALID_DOMAINS.contains(&r.domain) {
                *code_slot = SNAP_ERR_INVALID_DOMAIN;
                continue;
            }
            if !is_valid_partition(r.partition) {
                *code_slot = SNAP_ERR_INVALID_PARTITION;
                continue;
            }
            if !is_valid_key_suffix(r.key) {
                *code_slot = SNAP_ERR_INVALID_KEY;
                continue;
            }
            if check_row_cbor && cbor_check_canonical(r.row, max_depth) != CBOR_OK {
                *code_slot = SNAP_ERR_INVALID_ROW_CBOR;
                continue;
            }
        }
    };

    if n_threads == 1 || n < 32 {
        validate_slice(rows, &mut err_codes);
    } else {
        let chunk_size = (n + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for (ci, code_chunk) in err_codes.chunks_mut(chunk_size).enumerate() {
                let start = ci * chunk_size;
                let end = start + code_chunk.len();
                let row_chunk = &rows[start..end];
                s.spawn(move || validate_slice(row_chunk, code_chunk));
            }
        });
    }

    for &c in &err_codes {
        if c != SNAP_OK {
            return Err(c);
        }
    }

    // Step 2: Build index order (sort or verify already sorted + unique).
    let mut order: Vec<usize> = (0..n).collect();
    if sort_iarray {
        order.sort_by(|&i, &j| cmp_iarray_key(&rows[i], &rows[j]));
    }
    for w in order.windows(2) {
        match cmp_iarray_key(&rows[w[0]], &rows[w[1]]) {
            std::cmp::Ordering::Equal => return Err(SNAP_ERR_DUPLICATE_KEY),
            std::cmp::Ordering::Greater => return Err(SNAP_ERR_OUT_OF_ORDER),
            std::cmp::Ordering::Less => {}
        }
    }

    // Step 3: Compute exact output byte size for single allocation.
    // Map header (0xa4 = 1 byte) + 4 constant keys:
    //   "k" (2B) + "row" (4B) + "domain" (7B) + "partition" (10B) = 24 bytes fixed per element.
    let mut total_bytes = cbor_head_len(n as u64);
    for &idx in &order {
        let r = &rows[idx];
        total_bytes += 24
            + cbor_head_len(r.key.len() as u64)
            + r.key.len()
            + cbor_head_len(r.row.len() as u64)
            + r.row.len()
            + cbor_head_len(r.domain.len() as u64)
            + r.domain.len()
            + cbor_head_len(r.partition.len() as u64)
            + r.partition.len();
    }

    let mut out = Vec::with_capacity(total_bytes);
    write_cbor_head(&mut out, 4, n as u64);
    for &idx in &order {
        let r = &rows[idx];
        out.push(0xa4); // map of 4 entries
        // 1. "k"
        out.extend_from_slice(b"\x61k");
        write_cbor_head(&mut out, 3, r.key.len() as u64);
        out.extend_from_slice(r.key);
        // 2. "row"
        out.extend_from_slice(b"\x63row");
        write_cbor_head(&mut out, 2, r.row.len() as u64);
        out.extend_from_slice(r.row);
        // 3. "domain"
        out.extend_from_slice(b"\x66domain");
        write_cbor_head(&mut out, 3, r.domain.len() as u64);
        out.extend_from_slice(r.domain);
        // 4. "partition"
        out.extend_from_slice(b"\x69partition");
        write_cbor_head(&mut out, 3, r.partition.len() as u64);
        out.extend_from_slice(r.partition);
    }

    debug_assert_eq!(out.len(), total_bytes);
    let digest = sha256_digest(&out);
    Ok((out, digest))
}
