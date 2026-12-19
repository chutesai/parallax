//! Stateless Ed25519 equations. Public contexts contain only decompressed keys.
//! The caller retains its canonical, subgroup and authorization checks.
use ed25519_dalek::{Signature, VerifyingKey};
use std::{ptr, slice};

#[no_mangle]
pub extern "C" fn mesh_ed25519_abi() -> u32 { 1 }

/// # Safety
/// `raw` must address 32 readable bytes, or be null.
#[no_mangle]
pub unsafe extern "C" fn mesh_key_new(raw: *const u8) -> *mut VerifyingKey {
    if raw.is_null() { return ptr::null_mut(); }
    let bytes: [u8; 32] = unsafe { ptr::read_unaligned(raw.cast()) };
    match VerifyingKey::from_bytes(&bytes) {
        Ok(key) => Box::into_raw(Box::new(key)),
        Err(_) => ptr::null_mut(),
    }
}

/// # Safety
/// `key` must be null or an owned, unreleased result of `mesh_key_new`.
/// All verification calls using it must have completed.
#[no_mangle]
pub unsafe extern "C" fn mesh_key_drop(key: *mut VerifyingKey) {
    if !key.is_null() { unsafe { drop(Box::from_raw(key)); } }
}

/// # Safety
/// Nonnull `key` is a live context; `sig` addresses 64 readable bytes;
/// `message` addresses `len` readable bytes. None may change during this call.
#[no_mangle]
pub unsafe extern "C" fn mesh_verify(key: *const VerifyingKey, sig: *const u8,
    message: *const u8, len: usize) -> i32 {
    if key.is_null() || sig.is_null() || len > isize::MAX as usize
        || (len != 0 && message.is_null()) { return -1; }
    let bytes: [u8; 64] = unsafe { ptr::read_unaligned(sig.cast()) };
    let signature = Signature::from_bytes(&bytes);
    let body = if len == 0 { &[] } else { unsafe { slice::from_raw_parts(message, len) } };
    unsafe { &*key }.verify_strict(body, &signature).is_ok() as i32
}
