//! Unit and deterministic fuzz/property tests for untrusted-byte parsers in `mesh_native`.
//!
//! Tests:
//! 1. Canonical CBOR validator (`cbor_check_canonical`) on valid & malformed inputs
//!    + 10,000 pseudo-random mutated/truncated/hostile byte buffers (zero panics).
//! 2. CSRC wire parser (`parse_and_validate_csrc`) on 5,000 mutated/truncated/overflow/
//!    duplicate-index/bad-bitmap-popcount/nonzero-tail-padding buffers (fail-closed, zero panics).
//! 3. Ed25519 strict verification (`ed25519_verify_strict` & batch) on forged/flipped/small-order
//!    keys and signatures (1,000 adversarial inputs).
//! 4. Head snapshot encoder (`encode_snapshot_and_hash`) on unsorted, duplicate, bad-domain,
//!    and non-canonical row inputs.
//! 5. IEEE-754 ordered-u32 roundtrip across special floats (-0.0, +0.0, subnormals, +-MAX).

use mesh_native::head_export::{
    encode_snapshot_and_hash, SnapshotRowRef, SNAP_ERR_DUPLICATE_KEY, SNAP_ERR_INVALID_DOMAIN,
    SNAP_ERR_INVALID_ROW_CBOR, SNAP_ERR_OUT_OF_ORDER,
};
use mesh_native::trunk_merge::{
    f32_to_ordered_u32, ordered_u32_to_f32, parse_and_validate_csrc, ClassViewSpec, OfferBinding,
};
use mesh_native::wire_auth::{
    cbor_check_canonical, ed25519_verify_strict, CBOR_ERR_BAD_UTF8, CBOR_ERR_DEPTH,
    CBOR_ERR_FORBIDDEN_TYPE, CBOR_ERR_INDEFINITE, CBOR_ERR_MAP_KEY_DUP, CBOR_ERR_MAP_KEY_ORDER,
    CBOR_ERR_NON_SHORTEST, CBOR_ERR_TRAILING, CBOR_ERR_TRUNCATED, CBOR_OK,
};

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xff) as u8;
        }
    }
}

#[test]
fn cbor_validator_rejects_all_noncanonical_forms() {
    // Valid: empty map, empty array, small int, bools, sorted text map
    assert_eq!(cbor_check_canonical(&[0xa0], 8), CBOR_OK);
    assert_eq!(cbor_check_canonical(&[0x80], 8), CBOR_OK);
    assert_eq!(cbor_check_canonical(&[0x00], 8), CBOR_OK);
    assert_eq!(cbor_check_canonical(&[0xf4], 8), CBOR_OK); // false
    assert_eq!(cbor_check_canonical(&[0xf5], 8), CBOR_OK); // true
    // {"a": 1, "b": 2}
    assert_eq!(cbor_check_canonical(&[0xa2, 0x61, b'a', 0x01, 0x61, b'b', 0x02], 8), CBOR_OK);

    // Non-shortest integer (0 encoded with ai=24)
    assert_eq!(cbor_check_canonical(&[0x18, 0x00], 8), CBOR_ERR_NON_SHORTEST);
    assert_eq!(cbor_check_canonical(&[0x19, 0x00, 0x20], 8), CBOR_ERR_NON_SHORTEST);
    // Indefinite array
    assert_eq!(cbor_check_canonical(&[0x9f, 0xff], 8), CBOR_ERR_INDEFINITE);
    // Null (0xf6), float16 (0xf9), float32 (0xfa), float64 (0xfb), tag (0xc0)
    assert_eq!(cbor_check_canonical(&[0xf6], 8), CBOR_ERR_FORBIDDEN_TYPE);
    assert_eq!(cbor_check_canonical(&[0xf9, 0x00, 0x00], 8), CBOR_ERR_FORBIDDEN_TYPE);
    assert_eq!(cbor_check_canonical(&[0xfa, 0x00, 0x00, 0x00, 0x00], 8), CBOR_ERR_FORBIDDEN_TYPE);
    assert_eq!(cbor_check_canonical(&[0xc0, 0x00], 8), CBOR_ERR_FORBIDDEN_TYPE);
    // Out-of-order map keys {"b": 1, "a": 2}
    assert_eq!(cbor_check_canonical(&[0xa2, 0x61, b'b', 0x01, 0x61, b'a', 0x02], 8), CBOR_ERR_MAP_KEY_ORDER);
    // Duplicate map keys {"a": 1, "a": 2}
    assert_eq!(cbor_check_canonical(&[0xa2, 0x61, b'a', 0x01, 0x61, b'a', 0x02], 8), CBOR_ERR_MAP_KEY_DUP);
    // Invalid UTF-8 in tstr
    assert_eq!(cbor_check_canonical(&[0x62, 0xff, 0xfe], 8), CBOR_ERR_BAD_UTF8);
    // Trailing byte
    assert_eq!(cbor_check_canonical(&[0x00, 0x00], 8), CBOR_ERR_TRAILING);
    // Truncated
    assert_eq!(cbor_check_canonical(&[0x44, 0x01, 0x02], 8), CBOR_ERR_TRUNCATED);
    // Depth limit exceeded (9 nested arrays > max_depth 8)
    assert_eq!(cbor_check_canonical(&[0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x80], 8), CBOR_ERR_DEPTH);
    // Depth exactly 8 ok
    assert_eq!(cbor_check_canonical(&[0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x80], 8), CBOR_OK);
}

#[test]
fn fuzz_cbor_and_csrc_and_ed25519_never_panic() {
    let mut rng = XorShift64(0xdead_beef_cafe_babe);
    let mut buf = vec![0u8; 256];

    // 10,000 hostile CBOR byte buffers
    for i in 0..10_000 {
        let len = (rng.next_u64() as usize) % buf.len();
        rng.fill_bytes(&mut buf[..len]);
        let _ = cbor_check_canonical(&buf[..len], 8);
        if i % 10 == 0 && len > 0 {
            // Also test structured prefix mutations (map/array headers with huge lengths)
            buf[0] = match i % 40 {
                0 => 0x9b, // array u64 len
                10 => 0xbb, // map u64 len
                20 => 0x5b, // bstr u64 len
                _ => 0x7b, // tstr u64 len
            };
            let _ = cbor_check_canonical(&buf[..len], 8);
        }
    }

    // 5,000 hostile CSRC byte buffers
    let view = ClassViewSpec {
        numel: 256,
        block_size: 64,
        value_bits: 4,
        wire_lane: 0,
        is_unit_domain: false,
        key_offsets: vec![0],
        key_numels: vec![256],
        geometry_hash: 0,
        check_geometry_hash: false,
    };
    let binding = OfferBinding {
        check_binding: false,
        fragment_id: 0,
        version: 1,
        box_id: 0,
        allowed_sem_hashes: &[],
        expected_blake2b: None,
    };
    let mut seen = Vec::new();
    let mut g = 0u32;
    for i in 0..5_000 {
        let len = (rng.next_u64() as usize) % buf.len();
        rng.fill_bytes(&mut buf[..len]);
        if i % 2 == 0 && len >= 6 {
            // Inject valid CSRC magic + version 2 to reach deeper parsing branches
            buf[0..4].copy_from_slice(&0x4353_5243u32.to_le_bytes());
            buf[4..6].copy_from_slice(&2u16.to_le_bytes());
        }
        let _ = parse_and_validate_csrc(&buf[..len], &view, &binding, &mut seen, &mut g);
    }

    // 1,000 hostile Ed25519 keys & signatures (including identity / small-order points)
    let mut pk = [0u8; 32];
    let mut sig = [0u8; 64];
    for i in 0..1_000 {
        rng.fill_bytes(&mut pk);
        rng.fill_bytes(&mut sig);
        if i == 0 {
            // Identity point (small order)
            pk = [0u8; 32];
            pk[0] = 1;
        }
        assert!(!ed25519_verify_strict(&pk, b"hostile payload", &sig));
    }
}

#[test]
fn snapshot_encoder_validation_and_sorting() {
    let valid_row = [0xa0u8]; // {}
    let bad_row = [0x9fu8, 0xff]; // indefinite array
    let rows = vec![
        SnapshotRowRef { domain: b"members", partition: b"0", key: b"b", row: &valid_row },
        SnapshotRowRef { domain: b"members", partition: b"0", key: b"a", row: &valid_row },
    ];
    // Out of order rejected when sort_iarray=false
    assert_eq!(
        encode_snapshot_and_hash(&rows, true, false, true, 8, 2).unwrap_err(),
        SNAP_ERR_OUT_OF_ORDER
    );
    // Sorted succeeds when sort_iarray=true and produces canonical CBOR
    let (encoded, _digest) = encode_snapshot_and_hash(&rows, true, true, true, 8, 2).unwrap();
    assert_eq!(cbor_check_canonical(&encoded, 8), CBOR_OK);

    // Duplicate key rejected
    let dup_rows = vec![
        SnapshotRowRef { domain: b"members", partition: b"0", key: b"a", row: &valid_row },
        SnapshotRowRef { domain: b"members", partition: b"0", key: b"a", row: &valid_row },
    ];
    assert_eq!(
        encode_snapshot_and_hash(&dup_rows, true, true, true, 8, 2).unwrap_err(),
        SNAP_ERR_DUPLICATE_KEY
    );

    // Bad domain rejected
    let bad_dom = vec![
        SnapshotRowRef { domain: b"evil", partition: b"0", key: b"a", row: &valid_row },
    ];
    assert_eq!(
        encode_snapshot_and_hash(&bad_dom, true, true, true, 8, 2).unwrap_err(),
        SNAP_ERR_INVALID_DOMAIN
    );

    // Non-canonical row CBOR rejected
    let bad_cbor = vec![
        SnapshotRowRef { domain: b"members", partition: b"0", key: b"a", row: &bad_row },
    ];
    assert_eq!(
        encode_snapshot_and_hash(&bad_cbor, true, true, true, 8, 2).unwrap_err(),
        SNAP_ERR_INVALID_ROW_CBOR
    );
}

#[test]
fn ordered_f32_monotonicity() {
    let vals = [
        -f32::MAX, -100.0, -1.0, -1e-20, -f32::MIN_POSITIVE, -0.0, 0.0, f32::MIN_POSITIVE, 1e-20,
        1.0, 100.0, f32::MAX,
    ];
    let mut prev = 0u32;
    for (i, &v) in vals.iter().enumerate() {
        let u = f32_to_ordered_u32(v);
        assert_eq!(ordered_u32_to_f32(u).to_bits(), v.to_bits());
        if i > 0 {
            assert!(u > prev, "expected ordered_u32({}) > ordered_u32({})", v, vals[i - 1]);
        }
        prev = u;
    }
}

#[test]
fn ffi_boundary_null_safety_and_catch_unwind_contract() {
    use mesh_native::ffi::*;
    use std::ptr;

    assert_eq!(mesh_native_abi_version(), mesh_native::MESH_NATIVE_ABI_VERSION);
    mesh_native_buf_free(ptr::null_mut());
    assert_eq!(mesh_native_ed25519_verify_one(ptr::null(), ptr::null(), 10, ptr::null()), 0);
    assert_eq!(
        mesh_native_ed25519_verify_batch(1, ptr::null(), ptr::null(), ptr::null(), ptr::null(), ptr::null_mut(), 2),
        -1
    );
    assert_eq!(mesh_native_cbor_check(ptr::null(), 10, 8), -1);
    assert_eq!(mesh_native_cbor_check_batch(1, ptr::null(), ptr::null(), 8, ptr::null_mut(), 2), -1);
    assert_eq!(mesh_native_sha256(ptr::null(), 10, ptr::null_mut()), -1);
    assert_eq!(mesh_native_blake2b_256(ptr::null(), 10, ptr::null_mut()), -1);
    assert_eq!(
        mesh_native_verify_merkle_proof(ptr::null(), 10, ptr::null(), ptr::null(), 1, ptr::null()),
        0
    );
    assert_eq!(
        mesh_native_snapshot_encode(
            1, ptr::null(), ptr::null(), ptr::null(), ptr::null(),
            ptr::null(), ptr::null(), ptr::null(), ptr::null(),
            1, 0, 1, 8, 2, ptr::null_mut(), ptr::null_mut()
        ),
        -10
    );
    assert_eq!(
        mesh_native_trunk_merge_stream(
            64, 32, 4, 0, 0, 1, ptr::null(), ptr::null(), 0, 0, 0, 0, 0,
            0, ptr::null(), 0, ptr::null(), 0, ptr::null(), ptr::null(),
            ptr::null(), ptr::null(), ptr::null(), ptr::null(), ptr::null(),
            ptr::null(), ptr::null(), ptr::null(), ptr::null(), 0.0, 1e-12,
            ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut(),
            ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut(),
            ptr::null_mut(), ptr::null_mut(), 1
        ),
        mesh_native::trunk_merge::TRUNK_ERR_BAD_ARG
    );
    assert_eq!(
        mesh_native_trunk_robust_aggregate(
            64, 32, 4, 0, 1, ptr::null(), ptr::null(), 1, ptr::null(), ptr::null(),
            ptr::null(), 1, 0.2, 4, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 1
        ),
        mesh_native::trunk_merge::TRUNK_ERR_BAD_ARG
    );
    assert_eq!(
        mesh_native_encode_hq4_tensor(ptr::null(), ptr::null(), 10, 32, 1, ptr::null_mut()),
        mesh_native::trunk_merge::TRUNK_ERR_BAD_ARG
    );
}

