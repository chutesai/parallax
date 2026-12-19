//! Memory-safe Rust native kernels for the 1,000-learner syncer & control plane.
//!
//! Architecture rule: all wire parsing, canonical CBOR validation, cryptographic
//! verification, trunk sparse merge, HQ4 encoding, and robust statistics are
//! implemented in 100% safe Rust. Only `ffi.rs` contains `unsafe` blocks, strictly
//! limited to converting caller-validated C pointers/lengths into Rust slices.

#![forbid(unsafe_op_in_unsafe_fn)]

pub mod ffi;
pub mod head_export;
pub mod trunk_merge;
pub mod wire_auth;

pub const MESH_NATIVE_ABI_VERSION: u32 = 2;
