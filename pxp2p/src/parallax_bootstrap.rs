//! Multi-source first contact (T6). Pure: no swarm, no socket, no routing table.
//!
//! [RULING-PENDING T-8] Operator-run seed nodes only. This module has no public-DHT
//! bootstrap and no kad bootstrap API. D8 stays off unless the caller passes true.
//!
//! nativefix mounts this module (`pub mod parallax_bootstrap` in `lib.rs`) and dials
//! `plan_dials` through `parallax_node.rs`. A second raw `--bootstrap` stays refused.
//! Certified files keep a per-peer sequence floor. Omitted, expired, revoked, and
//! evicted peers stay as `"floor": true` rows and are not dialed. Submitted rows
//! are sequence-checked before the bound evicts any of them. T-7 and T-8 stay
//! needs-seal. `validate_provisional_identity` grants no route.
//!
//! `bootstrap-source` is the shared registry name. `sign_source_doc` calls
//! `parallax_cbor::sign`. `validate_source_doc` calls `verify_with_limit` at the
//! static 64 KiB cap. `DocCheck.draft_domain` is ignored: it is not a second
//! verifier and a verify error is never retried. Unsigned and wrong-key sources fail.

use crate::parallax_cbor::{
    self, check_iarray, cid, is_cid, map, peer_id, pubkey_from_peer_id, pubkey_of_seed, verify,
    verify_with_limit, DynStatus, Value,
};
pub use crate::parallax_trust::{validate_provisional_identity, ProvisionalIdentity};
use crate::parallax_trust::{check_sequence, validate_provisional_bootstrap, MAX_SKEW};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(not(target_os = "linux"))]
const O_NOFOLLOW: i32 = 0x100;

/// [RULING-PENDING T-7] Draft cache bound. k in the AT matrix is 1, 2, 4, 8.
pub const BOOTSTRAP_CACHE_BOUND: usize = 32;
/// [RULING-PENDING T-7] Draft cap on sources in one signed document.
pub const SOURCE_LIST_MAX: usize = 32;
/// [RULING-PENDING T-7] B7 draft: a source document lives at most 24 h.
pub const DOC_LIFETIME_MS: u64 = 24 * 60 * 60 * 1000;
pub const SOURCE_RECORD: &str = "bootstrap-source";
/// B4.5 `T_bootstrap`. One budget for the whole attempt. Not extended per source.
pub const DEFAULT_DEADLINE_MS: u64 = 60_000;
const CACHE_FILE_MAX: usize = 1024 * 1024;

/// B4.5 closed exit codes this planner returns. These are not B6.3 numbers.
/// `CERT_INVALID` here is 13. Wire `DynStatus::CERT_INVALID` is 21 and is what
/// `validate_source_doc` returns for a bad document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrapCode {
    pub code: u16,
    pub name: &'static str,
}

pub const OK: BootstrapCode = BootstrapCode { code: 0, name: "OK" };
pub const UNREACHABLE: BootstrapCode = BootstrapCode {
    code: 10,
    name: "UNREACHABLE",
};
pub const B45_CERT_INVALID: BootstrapCode = BootstrapCode {
    code: 13,
    name: "CERT_INVALID",
};
pub const ROLE_REFUSED: BootstrapCode = BootstrapCode {
    code: 15,
    name: "ROLE_REFUSED",
};
pub const DIVERSITY_UNMET: BootstrapCode = BootstrapCode {
    code: 20,
    name: "DIVERSITY_UNMET",
};
pub const TIMEOUT: BootstrapCode = BootstrapCode {
    code: 22,
    name: "TIMEOUT",
};
pub const D8_DISABLED: BootstrapCode = BootstrapCode {
    code: 23,
    name: "D8_DISABLED",
};
/// B4.5: anything that does not fit the closed enum is INTERNAL.
pub const INTERNAL: BootstrapCode = BootstrapCode {
    code: 24,
    name: "INTERNAL",
};

#[derive(Clone, Debug)]
pub struct Source {
    pub ordinal: u64,
    pub peer_id: Vec<u8>,
    pub multiaddr: Vec<u8>,
    pub operator_id: String,
    pub role: String,
    /// Document rows are pinned by the source signature and carry no cert CIDs.
    /// B4.5.1 step 4 is the certificate gate. This flag is not that gate.
    pub pinned_signed: bool,
    pub cert_cids: Vec<Vec<u8>>,
    pub expiry_unix_ms: u64,
    pub revoked: bool,
    pub failed: bool,
}

#[derive(Clone, Debug)]
pub struct CacheEntry {
    pub peer_id: Vec<u8>,
    pub envelope: Vec<u8>,
    pub cert_cids: Vec<Vec<u8>>,
    pub seq: u64,
    pub expiry_unix_ms: u64,
    pub role: String,
    pub operator_id: String,
    pub multiaddr: Vec<u8>,
    pub revoked: bool,
}

pub struct PeerCache {
    bound: usize,
    rows: Vec<CacheEntry>,
}

impl PeerCache {
    pub fn new(bound: usize) -> Self {
        Self {
            bound: bound.clamp(1, BOOTSTRAP_CACHE_BOUND),
            rows: Vec::new(),
        }
    }

    pub fn bound(&self) -> usize {
        self.bound
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn entries(&self) -> &[CacheEntry] {
        &self.rows
    }

    /// Admit one signature-checked peer record. The cache never exceeds `bound`.
    /// Already-expired or already-revoked records are refused and not stored.
    pub fn admit(
        &mut self,
        peer_id: &[u8],
        envelope: &[u8],
        now: u64,
        revoked_cids: &BTreeSet<Vec<u8>>,
        operator_id: &str,
    ) -> Result<(), DynStatus> {
        let entry = match checked_entry(peer_id, envelope, now, revoked_cids, operator_id) {
            Ok(entry) => entry,
            Err(DynStatus::SEQ_REGRESSION) => return Err(DynStatus::SEQ_REGRESSION),
            Err(DynStatus::REFUSED_STATE) => return Err(DynStatus::REFUSED_STATE),
            Err(_) => return Err(DynStatus::CERT_INVALID),
        };
        if let Some(idx) = self.rows.iter().position(|r| r.peer_id == entry.peer_id) {
            let old = &self.rows[idx];
            match check_sequence(entry.seq, envelope, Some((old.seq, old.envelope.as_slice()))) {
                Ok(_) => {}
                Err(DynStatus::SEQ_REGRESSION) => return Err(DynStatus::SEQ_REGRESSION),
                Err(_) => return Err(DynStatus::CERT_INVALID),
            }
            self.rows[idx] = entry;
            return Ok(());
        }
        if self.rows.len() == self.bound {
            let victim = self
                .rows
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (a.1.expiry_unix_ms, a.1.peer_id.as_slice())
                        .cmp(&(b.1.expiry_unix_ms, b.1.peer_id.as_slice()))
                })
                .map(|(i, _)| i)
                .ok_or(DynStatus::SIZE_LIMIT)?;
            if entry.expiry_unix_ms <= self.rows[victim].expiry_unix_ms {
                return Err(DynStatus::SIZE_LIMIT);
            }
            self.rows.remove(victim);
        }
        self.rows.push(entry);
        self.rows.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
        debug_assert!(self.rows.len() <= self.bound);
        Ok(())
    }

    pub fn mark_revoked_cids(&mut self, cids: &BTreeSet<Vec<u8>>) {
        for row in &mut self.rows {
            if row.cert_cids.iter().any(|c| cids.contains(c)) {
                row.revoked = true;
            }
        }
    }

    /// Certified, unexpired, unrevoked rows. Addresses are the signed multiaddr.
    pub fn dialable(&self, now: u64) -> Vec<&CacheEntry> {
        self.rows
            .iter()
            .filter(|r| !r.revoked && !expired(r.expiry_unix_ms, now) && !r.cert_cids.is_empty())
            .collect()
    }

    /// X2 `peerstore.json` rows. `addrs_hex` is ignored: the dial address is the
    /// signed multiaddr inside the envelope. [DECISION] T6-ADDR.
    pub fn load_peerstore_json(
        &mut self,
        text: &str,
        now: u64,
        revoked_cids: &BTreeSet<Vec<u8>>,
    ) -> Result<usize, DynStatus> {
        let rows = parse_peerstore(text, false)?;
        // Validate every row before mutating. A later bad row must not leave
        // earlier rows admitted.
        let mut scratch = Self {
            bound: self.bound,
            rows: self.rows.clone(),
        };
        for row in &rows {
            scratch.admit(&row.peer_id, &row.envelope, now, revoked_cids, &row.operator_id)?;
            if let Some(role) = &row.role {
                let stored = scratch
                    .rows
                    .iter()
                    .find(|r| r.peer_id == row.peer_id)
                    .ok_or(DynStatus::CERT_INVALID)?;
                if &stored.role != role {
                    return Err(DynStatus::CERT_INVALID);
                }
            }
        }
        self.rows = scratch.rows;
        Ok(rows.len())
    }

    /// Canonical JSON of dialable rows. The role is copied from the signed record.
    pub fn certified_snapshot(&self, now: u64) -> Result<String, DynStatus> {
        let mut rows = Vec::new();
        for row in self.dialable(now) {
            rows.push(serde_json::json!({
                "envelope_hex": hex::encode(&row.envelope),
                "operator_id": row.operator_id,
                "peer_id_hex": hex::encode(&row.peer_id),
                "role": row.role,
            }));
        }
        serde_json::to_string(&rows).map_err(|_| DynStatus::REFUSED_STATE)
    }
}

fn checked_entry(
    peer_id: &[u8],
    envelope: &[u8],
    now: u64,
    revoked_cids: &BTreeSet<Vec<u8>>,
    operator_id: &str,
) -> Result<CacheEntry, DynStatus> {
    let pk = pubkey_from_peer_id(peer_id)?;
    let doc = verify("peer-record", envelope, |_| Some(pk))?;
    let body = &doc.body;
    if body.get("peer_id")?.bytes()? != peer_id || body.get("node_pubkey")?.bytes()? != pk {
        return Err(DynStatus::CERT_INVALID);
    }
    let seq = body.get("seq")?.uint()?;
    let expiry = body.get("expiry_unix_ms")?.uint()?;
    if expired(expiry, now) {
        return Err(DynStatus::CERT_INVALID);
    }
    let mut cert_cids = Vec::new();
    for c in body.get("role_cert_cids")?.array()? {
        let raw = c.bytes()?;
        if !is_cid(raw) {
            return Err(DynStatus::CERT_INVALID);
        }
        cert_cids.push(raw.to_vec());
    }
    if cert_cids.is_empty() || cert_cids.iter().any(|c| revoked_cids.contains(c)) {
        return Err(DynStatus::CERT_INVALID);
    }
    let roles = body.get("roles")?.array()?;
    let mut role = String::new();
    for r in roles {
        let name = r.text()?;
        if name == "relay" {
            role = "relay".into();
            break;
        }
        if name == "rendezvous" && role.is_empty() {
            role = "rendezvous".into();
        }
    }
    if role.is_empty() {
        return Err(DynStatus::CERT_INVALID);
    }
    let multiaddr = body
        .get("multiaddrs")?
        .array()?
        .iter()
        .filter_map(|v| v.bytes().ok())
        .find(|ma| pinned(ma, peer_id))
        .ok_or(DynStatus::CERT_INVALID)?
        .to_vec();
    if !label_ok(operator_id) && !operator_id.is_empty() {
        return Err(DynStatus::CERT_INVALID);
    }
    Ok(CacheEntry {
        peer_id: peer_id.to_vec(),
        envelope: envelope.to_vec(),
        cert_cids,
        seq,
        expiry_unix_ms: expiry,
        role,
        operator_id: operator_id.to_string(),
        multiaddr,
        revoked: false,
    })
}

fn expired(expiry: u64, now: u64) -> bool {
    (now as u128) > (expiry as u128) + (MAX_SKEW as u128)
}

/// A verified bootstrap-source document, plus the ordered dial list.
#[derive(Clone, Debug)]
pub struct VerifiedSourceDoc {
    pub seq: u64,
    pub run_id: String,
    pub expiry_unix_ms: u64,
    pub envelope: Vec<u8>,
    pub sources: Vec<Source>,
}

pub struct DocCheck<'a> {
    pub root: &'a [u8; 32],
    pub now: u64,
    pub stored: Option<(u64, &'a [u8])>,
    pub expected_run: Option<&'a str>,
    /// Ignored. Retained so existing callers still construct `DocCheck`.
    /// It does not select a signer and it is not a fallback.
    pub draft_domain: bool,
}

/// [DECISION] T6-DOC-STATUS: authenticity, schema, lifetime, and an unpinned
/// source collapse to `CERT_INVALID` (21). A lower sequence is `SEQ_REGRESSION`
/// (14), the wire code for the BAD_SEQUENCE class. Exactly one status.
/// A mismatched `expected_run` is `WRONG_RUN` after the signature checks.
pub fn validate_source_doc(bytes: &[u8], c: &DocCheck<'_>) -> Result<VerifiedSourceDoc, DynStatus> {
    let _ = c.draft_domain;
    let body = open_source(bytes, c.root).map_err(collapse_doc)?;
    let seq = body.get("seq").map_err(collapse_doc)?.uint().map_err(collapse_doc)?;
    let run = body
        .get("run_id")
        .map_err(collapse_doc)?
        .text()
        .map_err(collapse_doc)?
        .to_string();
    if !hex32(&run) {
        return Err(DynStatus::CERT_INVALID);
    }
    if let Some(expect) = c.expected_run {
        if expect != run {
            return Err(DynStatus::WRONG_RUN);
        }
    }
    let time = body
        .get("time_unix_ms")
        .map_err(collapse_doc)?
        .uint()
        .map_err(collapse_doc)?;
    let expiry = body
        .get("expiry_unix_ms")
        .map_err(collapse_doc)?
        .uint()
        .map_err(collapse_doc)?;
    if expiry < time || (expiry as u128) - (time as u128) > DOC_LIFETIME_MS as u128 {
        return Err(DynStatus::CERT_INVALID);
    }
    if time > c.now.saturating_add(MAX_SKEW) || expired(expiry, c.now) {
        return Err(DynStatus::CERT_INVALID);
    }
    match check_sequence(seq, bytes, c.stored) {
        Ok(_) => {}
        Err(DynStatus::SEQ_REGRESSION) => return Err(DynStatus::SEQ_REGRESSION),
        Err(_) => return Err(DynStatus::CERT_INVALID),
    }
    let mut sources =
        parse_sources(body.get("sources").map_err(collapse_doc)?.array().map_err(collapse_doc)?)
            .map_err(collapse_doc)?;
    for source in &mut sources {
        source.expiry_unix_ms = expiry;
    }
    Ok(VerifiedSourceDoc {
        seq,
        run_id: run,
        expiry_unix_ms: expiry,
        envelope: bytes.to_vec(),
        sources,
    })
}

/// Production signer. Unknown names return `RECORD_REJECTED` from
/// `parallax_cbor::sign`. The static cap cannot be widened. There is no second envelope.
pub fn sign_source_doc(body: &Value, seed: &[u8; 32]) -> Result<Vec<u8>, DynStatus> {
    let bytes = parallax_cbor::encode(body)?;
    parallax_cbor::sign_bytes_with_limit(
        SOURCE_RECORD,
        &bytes,
        seed,
        parallax_cbor::envelope_limit(SOURCE_RECORD),
    )
}

fn open_source(bytes: &[u8], root: &[u8; 32]) -> Result<Value, DynStatus> {
    let doc = verify_with_limit(SOURCE_RECORD, bytes, |_| Some(*root), parallax_cbor::envelope_limit(SOURCE_RECORD))?;
    if doc.signer_pubkey != *root {
        return Err(DynStatus::CERT_INVALID);
    }
    schema_doc(&doc.body)?;
    Ok(doc.body)
}

fn schema_doc(body: &Value) -> Result<(), DynStatus> {
    parallax_cbor::require_fields(
        body,
        &[
            "v",
            "seq",
            "time_unix_ms",
            "expiry_unix_ms",
            "run_id",
            "sources",
        ],
        &[],
    )
}

fn collapse_doc(status: DynStatus) -> DynStatus {
    match status {
        DynStatus::SEQ_REGRESSION
        | DynStatus::WRONG_RUN
        | DynStatus::RECORD_REJECTED
        | DynStatus::SIZE_LIMIT => status,
        _ => DynStatus::CERT_INVALID,
    }
}

fn parse_sources(rows: &[Value]) -> Result<Vec<Source>, DynStatus> {
    if rows.is_empty() || rows.len() > SOURCE_LIST_MAX {
        return Err(DynStatus::CERT_INVALID);
    }
    check_iarray(rows, &["ordinal"], false)?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(parse_source(row)?);
    }
    Ok(out)
}

fn parse_source(row: &Value) -> Result<Source, DynStatus> {
    let keys = ["ordinal", "peer_id", "multiaddr", "operator_id", "role"];
    let Value::Map(m) = row else {
        return Err(DynStatus::CERT_INVALID);
    };
    if keys.iter().any(|k| !m.contains_key(*k)) || m.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err(DynStatus::CERT_INVALID);
    }
    let ordinal = row.get("ordinal")?.uint()?;
    let peer = row.get("peer_id")?.bytes()?.to_vec();
    pubkey_from_peer_id(&peer)?;
    let multiaddr = row.get("multiaddr")?.bytes()?.to_vec();
    if multiaddr.is_empty() || multiaddr.len() > 256 || !pinned(&multiaddr, &peer) {
        return Err(DynStatus::CERT_INVALID);
    }
    let operator_id = row.get("operator_id")?.text()?.to_string();
    if !label_ok(&operator_id) {
        return Err(DynStatus::CERT_INVALID);
    }
    let role = row.get("role")?.text()?.to_string();
    if role != "relay" && role != "rendezvous" {
        return Err(DynStatus::CERT_INVALID);
    }
    Ok(Source {
        ordinal,
        peer_id: peer,
        multiaddr,
        operator_id,
        role,
        pinned_signed: true,
        cert_cids: Vec::new(),
        expiry_unix_ms: u64::MAX,
        revoked: false,
        failed: false,
    })
}

/// `/p2p/<PeerId>` as the final identity-hash multiaddr component. A source whose
/// bytes do not end in that tail is an unpinned dial, including one that hides
/// a different peer id after an earlier copy of this peer id.
pub fn pinned(multiaddr: &[u8], peer_id: &[u8]) -> bool {
    if peer_id.len() != 38 || multiaddr.len() < peer_id.len() + 3 {
        return false;
    }
    let start = multiaddr.len() - (peer_id.len() + 3);
    let tail = &multiaddr[start..];
    tail[0] == 0xA5 && tail[1] == 0x03 && tail[2] == 0x26 && &tail[3..] == peer_id
}

fn label_ok(s: &str) -> bool {
    (1..=32).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn hex32(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Ordered dial list. Original bootstrap, when present, is ordinal 0 and may be marked failed.
pub struct FirstContact {
    sources: Vec<Source>,
    phase: u8,
    adopted: bool,
    routes: u32,
    dials: Vec<Vec<u8>>,
    /// Cursor of the last successful `provisional`, plus the identity it returned.
    provisional_for: Option<(usize, ProvisionalIdentity)>,
    deadline_ms: u64,
    start_ms: u64,
    d8: bool,
    served: BTreeSet<String>,
    relay_ops: usize,
    failure: Option<BootstrapCode>,
    cursor: usize,
    /// Cursor value recorded by the last `select`. `advance` accepts only that source.
    dial_cursor: Option<usize>,
    trace: Vec<u8>,
}

impl FirstContact {
    pub fn new(sources: Vec<Source>, deadline_ms: u64, start_ms: u64, d8: bool) -> Self {
        Self {
            sources,
            phase: 0,
            adopted: false,
            routes: 0,
            dials: Vec::new(),
            provisional_for: None,
            deadline_ms,
            start_ms,
            d8,
            served: BTreeSet::new(),
            relay_ops: 0,
            failure: None,
            cursor: 0,
            dial_cursor: None,
            trace: Vec::new(),
        }
    }

    pub fn from_plan(plan: &DialPlan, d8: bool) -> Self {
        Self::new(plan.sources.clone(), plan.deadline_ms, plan.start_ms, d8)
    }

    /// True only after step 7 adopted a provisional relay, or rendezvous while D8 is on.
    pub fn may_insert_route(&self) -> bool {
        let Some((cursor, id)) = &self.provisional_for else {
            return false;
        };
        self.adopted && self.phase >= 7 && *cursor == self.cursor && grants_relay_authority(id.role(), self.d8)
    }

    pub fn from_cache(cache: &PeerCache, now: u64, deadline_ms: u64, start_ms: u64, d8: bool) -> Self {
        let sources = cache
            .dialable(now)
            .into_iter()
            .enumerate()
            .map(|(i, e)| Source {
                ordinal: i as u64,
                peer_id: e.peer_id.clone(),
                multiaddr: e.multiaddr.clone(),
                operator_id: e.operator_id.clone(),
                role: e.role.clone(),
                pinned_signed: true,
                cert_cids: e.cert_cids.clone(),
                expiry_unix_ms: e.expiry_unix_ms,
                revoked: false,
                failed: false,
            })
            .collect();
        Self::new(sources, deadline_ms, start_ms, d8)
    }

    pub fn phase(&self) -> u8 {
        self.phase
    }
    pub fn adopted(&self) -> bool {
        self.adopted
    }
    pub fn routes_inserted(&self) -> u32 {
        self.routes
    }
    pub fn dials(&self) -> &[Vec<u8>] {
        &self.dials
    }
    pub fn trace(&self) -> &[u8] {
        &self.trace
    }
    pub fn failure(&self) -> Option<BootstrapCode> {
        self.failure
    }

    pub fn set_relay_operators(&mut self, n: usize) {
        self.relay_ops = n;
    }

    pub fn note_served_operator(&mut self, operator_id: &str) {
        if !operator_id.is_empty() {
            self.served.insert(operator_id.to_string());
        }
    }

    /// Next pinned source. Unpinned, expired, and revoked rows are not dialed.
    /// The deadline is the original `--bootstrap-deadline-ms` budget and is not extended.
    pub fn select(&mut self, now: u64) -> Result<&Source, BootstrapCode> {
        self.ensure_time(now)?;
        while self.cursor < self.sources.len() {
            let skip = {
                let s = &self.sources[self.cursor];
                s.failed || !s.pinned_signed || s.revoked || expired(s.expiry_unix_ms, now)
            };
            if skip {
                self.cursor += 1;
                continue;
            }
            let peer = self.sources[self.cursor].peer_id.clone();
            self.dial_cursor = Some(self.cursor);
            self.dials.push(peer);
            return Ok(&self.sources[self.cursor]);
        }
        Err(self.finish_empty())
    }

    pub fn fail_dial(&mut self, now: u64, code: BootstrapCode) {
        if self.cursor < self.sources.len() {
            self.sources[self.cursor].failed = true;
            self.cursor += 1;
        }
        // The next source starts at step 1. A carried phase would skip its D8 gate.
        self.phase = 0;
        self.adopted = false;
        self.provisional_for = None;
        self.note(code);
        let _ = now;
    }

    /// Walk one B4.5.1 step. Adoption is step 7. Route insertion is step 8 and
    /// refuses unless step 7 has already adopted. A rendezvous source with D8
    /// off stops at step 4 and does not adopt. An earlier refusal does not
    /// block a later live relay.
    pub fn advance(&mut self, now: u64) -> Result<u8, BootstrapCode> {
        self.ensure_time(now)?;
        let live = self.sources.get(self.cursor).filter(|s| !s.failed);
        let dialed = live.is_some() && self.dial_cursor == Some(self.cursor);
        if !dialed {
            self.adopted = false;
            return Err(self.failure.unwrap_or(UNREACHABLE));
        }
        let next = self.phase + 1;
        if next > 8 {
            return Err(self.failure.unwrap_or(B45_CERT_INVALID));
        }
        if next == 4 {
            let peer = self.sources[self.cursor].peer_id.as_slice();
            let stored = self.provisional_for.as_ref().is_some_and(|(cursor, id)| {
                *cursor == self.cursor && id.peer_id() == peer
            });
            if !stored {
                // B2.4.3 did not succeed for this cursor. Do not read Source.role.
                self.note(B45_CERT_INVALID);
                self.sources[self.cursor].failed = true;
                self.cursor += 1;
                self.phase = 0;
                self.adopted = false;
                self.provisional_for = None;
                return Err(B45_CERT_INVALID);
            }
        }
        if next == 6 {
            if let Some(code) = self.diversity_gate() {
                self.note(code);
                self.adopted = false;
                self.routes = 0;
                return Err(code);
            }
        }
        if next == 7 {
            self.failure = None;
            self.adopted = true;
        }
        if next == 8 {
            if !self.adopted || self.phase != 7 {
                // An order violation is not a role failure. B4.5: anything that
                // does not fit is INTERNAL (24).
                self.routes = 0;
                self.adopted = false;
                return Err(INTERNAL);
            }
            let role = self
                .provisional_for
                .as_ref()
                .filter(|(cursor, _)| *cursor == self.cursor)
                .map(|(_, id)| id.role())
                .unwrap_or("");
            if !grants_relay_authority(role, self.d8) {
                self.routes = 0;
                self.adopted = false;
                self.note(ROLE_REFUSED);
                return Err(ROLE_REFUSED);
            }
            self.routes = self.routes.saturating_add(1);
        }
        self.phase = next;
        self.trace.push(next);
        Ok(next)
    }

    /// B2.4.3 via `validate_provisional_bootstrap`. No route is installed here.
    pub fn provisional(
        &mut self,
        root: &[u8; 32],
        operator_bytes: &[u8],
        role_bytes: &[u8],
        peer_bytes: &[u8],
        handshake: &[u8],
        now: u64,
    ) -> Result<ProvisionalIdentity, BootstrapCode> {
        self.ensure_time(now)?;
        if self.phase >= 7 && self.adopted {
            return Err(ROLE_REFUSED);
        }
        match validate_provisional_bootstrap(
            root,
            operator_bytes,
            role_bytes,
            peer_bytes,
            handshake,
            now,
            self.d8,
        ) {
            Ok(id) => {
                if id.role() == "rendezvous" && !self.d8 {
                    self.note(D8_DISABLED);
                    return Err(D8_DISABLED);
                }
                if self.dial_cursor != Some(self.cursor) {
                    self.note(B45_CERT_INVALID);
                    return Err(B45_CERT_INVALID);
                }
                let selected = self
                    .sources
                    .get(self.cursor)
                    .map(|s| s.peer_id.as_slice());
                if selected != Some(id.peer_id()) {
                    self.note(B45_CERT_INVALID);
                    return Err(B45_CERT_INVALID);
                }
                self.provisional_for = Some((self.cursor, id.clone()));
                Ok(id)
            }
            Err(DynStatus::ROLE_DENIED) => {
                let role = peek_role(root, operator_bytes, role_bytes);
                let code = if role.as_deref() == Some("rendezvous") && !self.d8 {
                    D8_DISABLED
                } else if role.is_none() {
                    B45_CERT_INVALID
                } else {
                    ROLE_REFUSED
                };
                self.note(code);
                Err(code)
            }
            Err(_) => {
                self.note(B45_CERT_INVALID);
                Err(B45_CERT_INVALID)
            }
        }
    }

    /// Real B4.6 rule 4 entry point for the wiring window.
    pub fn diversity_from_set(
        set: &crate::parallax_trust::ValidatedRelaySet,
        served_by: &BTreeSet<Vec<u8>>,
    ) -> Result<bool, DynStatus> {
        crate::parallax_trust::check_diversity(set, served_by)
    }

    /// Same threshold as `check_diversity`: two operators in the set require two servers.
    fn diversity_gate(&self) -> Option<BootstrapCode> {
        let need = if self.relay_ops >= 2 { 2 } else { 1 };
        if self.relay_ops == 0 || self.served.len() < need {
            Some(DIVERSITY_UNMET)
        } else {
            None
        }
    }

    fn ensure_time(&mut self, now: u64) -> Result<(), BootstrapCode> {
        if now.saturating_sub(self.start_ms) > self.deadline_ms {
            self.note(TIMEOUT);
            self.adopted = false;
            return Err(self.failure.unwrap_or(TIMEOUT));
        }
        Ok(())
    }

    fn note(&mut self, code: BootstrapCode) {
        if code == OK {
            return;
        }
        match self.failure {
            None => self.failure = Some(code),
            Some(old) if precedence(code) < precedence(old) => self.failure = Some(code),
            _ => {}
        }
    }

    fn finish_empty(&mut self) -> BootstrapCode {
        if self.dials.is_empty()
            && !self.sources.is_empty()
            && self.sources.iter().all(|s| s.role == "rendezvous")
            && !self.d8
        {
            self.note(D8_DISABLED);
        }
        self.failure.unwrap_or(UNREACHABLE)
    }

    /// Test-only. Reaches the step-8 order check without a public phase setter.
    #[cfg(test)]
    pub fn test_set_phase(&mut self, phase: u8, adopted: bool) {
        self.phase = phase;
        self.adopted = adopted;
    }
}

/// C-RC2-46.5: WITHHELD (17), ROLE_REFUSED (15), D8_DISABLED (23), TIMEOUT (22),
/// INTERNAL (24). A refused role is more specific than a disabled responder.
fn precedence(code: BootstrapCode) -> u8 {
    match code.code {
        19 => 0,
        14 => 1,
        13 => 2,
        20 => 3,
        18 => 4,
        16 => 5,
        17 => 6,
        15 => 7,
        23 => 8,
        22 => 9,
        24 => 10,
        _ => 11,
    }
}

/// Second chain walk so ROLE_DENIED can become D8_DISABLED or ROLE_REFUSED.
/// Ask T6-X1-ROLE: `validate_provisional_bootstrap` should carry the role.
fn peek_role(root: &[u8; 32], operator_bytes: &[u8], role_bytes: &[u8]) -> Option<String> {
    let op = verify("operator-cert", operator_bytes, |_| Some(*root)).ok()?;
    let key = op.body.get("subject_pubkey").ok()?.bytes().ok()?;
    let key: [u8; 32] = key.try_into().ok()?;
    let role = verify("role-cert", role_bytes, |_| Some(key)).ok()?;
    Some(role.body.get("role").ok()?.text().ok()?.to_string())
}

struct ParsedRow {
    peer_id: Vec<u8>,
    envelope: Vec<u8>,
    operator_id: String,
    role: Option<String>,
    floor: bool,
}

fn parse_peerstore(text: &str, include_floors: bool) -> Result<Vec<ParsedRow>, DynStatus> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|_| DynStatus::REFUSED_STATE)?;
    let rows = value.as_array().ok_or(DynStatus::REFUSED_STATE)?;
    let mut out = Vec::new();
    for row in rows {
        let peer_hex = row
            .get("peer_id_hex")
            .and_then(|v| v.as_str())
            .ok_or(DynStatus::REFUSED_STATE)?;
        let env_hex = row
            .get("envelope_hex")
            .and_then(|v| v.as_str())
            .ok_or(DynStatus::REFUSED_STATE)?;
        let peer = hex::decode(peer_hex).map_err(|_| DynStatus::REFUSED_STATE)?;
        let envelope = hex::decode(env_hex).map_err(|_| DynStatus::REFUSED_STATE)?;
        let operator_id = match row.get("operator_id") {
            None => String::new(),
            Some(v) => v.as_str().ok_or(DynStatus::REFUSED_STATE)?.to_string(),
        };
        let floor = match row.get("floor") {
            None => false,
            Some(v) => v.as_bool().ok_or(DynStatus::REFUSED_STATE)?,
        };
        let role = match row.get("role") {
            None => None,
            Some(v) => Some(v.as_str().ok_or(DynStatus::REFUSED_STATE)?.to_string()),
        };
        if floor && !include_floors {
            continue;
        }
        out.push(ParsedRow {
            peer_id: peer,
            envelope,
            operator_id,
            role,
            floor,
        });
    }
    Ok(out)
}

/// Relay authority is a relay role, or rendezvous only while D8 is on.
pub fn grants_relay_authority(role: &str, d8: bool) -> bool {
    role == "relay" || (role == "rendezvous" && d8)
}

/// Argv relayfix2 passes to one pxp2p. No second `--bootstrap` and no D8 flag.
pub fn sidecar_flags(
    source: Option<&str>,
    cache: Option<&str>,
    deadline_ms: u64,
) -> Result<Vec<String>, BootstrapCode> {
    if deadline_ms == 0 {
        return Err(B45_CERT_INVALID);
    }
    let mut flags = Vec::new();
    if let Some(source) = source {
        if source.is_empty() || source.starts_with('-') {
            return Err(B45_CERT_INVALID);
        }
        flags.push("--bootstrap-source".to_string());
        flags.push(source.to_string());
    }
    if let Some(cache) = cache {
        if cache.is_empty() || cache.starts_with('-') {
            return Err(B45_CERT_INVALID);
        }
        flags.push("--bootstrap-cache".to_string());
        flags.push(cache.to_string());
    }
    flags.push("--bootstrap-deadline-ms".to_string());
    flags.push(deadline_ms.to_string());
    if flags.iter().any(|f| f == "--bootstrap" || f == "--rendezvous") {
        return Err(D8_DISABLED);
    }
    Ok(flags)
}

/// Exact CLI, serialization, dial order, deadline, and error spec.
/// T-7 numbers and the T-8 public-DHT ban are needs-seal, not sealed values.
pub fn native_contract() -> Value {
    map(&[
        ("v", 1.into()),
        ("d8", Value::Bool(false)),
        ("public_dht", Value::Bool(false)),
        (
            "needs_seal",
            Value::Array(vec![
                "BOOTSTRAP_CACHE_BOUND".into(),
                "SOURCE_LIST_MAX".into(),
                "DOC_LIFETIME_MS".into(),
                "T-8".into(),
            ]),
        ),
        (
            "flags",
            Value::Array(vec![
                "--bootstrap-source".into(),
                "--bootstrap-cache".into(),
                "--bootstrap-deadline-ms".into(),
            ]),
        ),
        ("flag_arity", 1.into()),
        ("flag_repeat", "once".into()),
        (
            "forbidden_flags",
            Value::Array(vec!["--bootstrap".into(), "--rendezvous".into()]),
        ),
        ("deadline", "original".into()),
        ("deadline_zero_plan", "TIMEOUT".into()),
        ("deadline_zero_flags", "CERT_INVALID".into()),
        (
            "dial_order",
            Value::Array(vec![
                "document".into(),
                "bootstrap".into(),
                "cache".into(),
            ]),
        ),
        ("pin_xor_document", "CERT_INVALID".into()),
        ("cache_json", "array".into()),
        ("floor_field", "floor".into()),
        ("source_record", SOURCE_RECORD.into()),
        ("source_cap", (64 * 1024u64).into()),
        ("cache_bound", (BOOTSTRAP_CACHE_BOUND as u64).into()),
        ("source_list_max", (SOURCE_LIST_MAX as u64).into()),
        ("doc_lifetime_ms", DOC_LIFETIME_MS.into()),
        ("default_deadline_ms", DEFAULT_DEADLINE_MS.into()),
        ("seq_regression", "SEQ_REGRESSION".into()),
        ("payload_fork", "CERT_INVALID".into()),
        ("over_cap", "SIZE_LIMIT".into()),
        ("malformed_cache", "REFUSED_STATE".into()),
        ("bad_cache_keeps_bytes", Value::Bool(true)),
        ("cache_wrong_peer", "CERT_INVALID".into()),
        ("identity_trainer", "ROLE_DENIED".into()),
        ("planner_trainer", "ROLE_REFUSED".into()),
        ("planner_rendezvous_d8_off", "D8_DISABLED".into()),
        ("planner_wrong_peer", "CERT_INVALID".into()),
        (
            "provisional",
            "validate_provisional_identity(root,operator,role,peer,handshake,now)->ProvisionalIdentity".into(),
        ),
        ("provisional_routes", Value::Bool(false)),
    ])
}

/// Ordered dial list and the one original deadline. Abuse performs the dials.
#[derive(Clone, Debug)]
pub struct DialPlan {
    pub sources: Vec<Source>,
    pub deadline_ms: u64,
    pub start_ms: u64,
    pub origin: &'static str,
}

/// One pinned bootstrap, or one document, or the certified cache. Never both a
/// pin and a document (C-RC2-46.4). Document order wins over the cache.
pub fn plan_dials(
    bootstrap: Option<&Source>,
    document: Option<&VerifiedSourceDoc>,
    cache: Option<&PeerCache>,
    now: u64,
    deadline_ms: u64,
    start_ms: u64,
) -> Result<DialPlan, BootstrapCode> {
    if deadline_ms == 0 {
        return Err(TIMEOUT);
    }
    if bootstrap.is_some() && document.is_some() {
        return Err(B45_CERT_INVALID);
    }
    if let Some(doc) = document {
        return Ok(DialPlan {
            sources: doc.sources.clone(),
            deadline_ms,
            start_ms,
            origin: "document",
        });
    }
    if let Some(source) = bootstrap {
        if !source.pinned_signed || !pinned(&source.multiaddr, &source.peer_id) {
            return Err(B45_CERT_INVALID);
        }
        return Ok(DialPlan {
            sources: vec![source.clone()],
            deadline_ms,
            start_ms,
            origin: "bootstrap",
        });
    }
    let sources = cache
        .map(|c| {
            c.dialable(now)
                .into_iter()
                .enumerate()
                .map(|(i, e)| Source {
                    ordinal: i as u64,
                    peer_id: e.peer_id.clone(),
                    multiaddr: e.multiaddr.clone(),
                    operator_id: e.operator_id.clone(),
                    role: e.role.clone(),
                    pinned_signed: true,
                    cert_cids: e.cert_cids.clone(),
                    expiry_unix_ms: e.expiry_unix_ms,
                    revoked: false,
                    failed: false,
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(DialPlan {
        sources,
        deadline_ms,
        start_ms,
        origin: "cache",
    })
}

/// Validate `text` fully, then atomically replace `path`. A bad candidate
/// leaves the previous bytes in place. Submitted rows are sequence-checked
/// before the bound evicts any of them. Omitted and evicted peers keep floors.
pub fn replace_certified_file(
    path: &Path,
    text: &str,
    now: u64,
    revoked: &BTreeSet<Vec<u8>>,
    bound: usize,
) -> Result<PeerCache, DynStatus> {
    if text.len() > CACHE_FILE_MAX {
        return Err(DynStatus::SIZE_LIMIT);
    }
    let baselines = file_baselines(path)?;
    let submitted = validated_rows(text, now, revoked)?;
    let floors = guard_submitted(&baselines, &submitted)?;
    if !baselines.is_empty() && submitted.is_empty() {
        return Err(DynStatus::REFUSED_STATE);
    }
    let mut candidate = PeerCache::new(bound);
    candidate.load_peerstore_json(text, now, revoked)?;
    let blob = snapshot_with_floors(&candidate, now, &floors)?;
    if blob.len() > CACHE_FILE_MAX {
        return Err(DynStatus::SIZE_LIMIT);
    }
    let mut check = PeerCache::new(bound);
    check.load_peerstore_json(&blob, now, revoked)?;
    let kept: Vec<Vec<u8>> = candidate
        .dialable(now)
        .into_iter()
        .map(|r| r.peer_id.clone())
        .collect();
    let loaded: Vec<Vec<u8>> = check.entries().iter().map(|r| r.peer_id.clone()).collect();
    if kept != loaded {
        return Err(DynStatus::REFUSED_STATE);
    }
    let written = baselines_from_text(&blob);
    for (peer, (seq, env)) in &floors {
        match written.get(peer) {
            Some((got, bytes)) if got > seq || (got == seq && bytes == env) => {}
            _ => return Err(DynStatus::REFUSED_STATE),
        }
    }
    atomic_write(path, blob.as_bytes())?;
    Ok(check)
}

/// Signed sequence of every verifiable row. Expired and revoked rows stay in
/// the baseline so one stale row cannot waive the guard for a peer that remains.
fn file_baselines(path: &Path) -> Result<BTreeMap<Vec<u8>, (u64, Vec<u8>)>, DynStatus> {
    if path.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
        return Err(DynStatus::REFUSED_STATE);
    }
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let bytes = match read_nofollow(path) {
        Ok(bytes) => bytes,
        Err(DynStatus::SIZE_LIMIT) => return Err(DynStatus::SIZE_LIMIT),
        Err(_) => return Ok(BTreeMap::new()),
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        Err(_) => return Ok(BTreeMap::new()),
    };
    Ok(baselines_from_text(text))
}

fn baselines_from_text(text: &str) -> BTreeMap<Vec<u8>, (u64, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return out;
    };
    let Some(rows) = value.as_array() else {
        return out;
    };
    let empty = BTreeSet::new();
    for row in rows {
        let Some(peer_hex) = row.get("peer_id_hex").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(env_hex) = row.get("envelope_hex").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(peer) = hex::decode(peer_hex) else {
            continue;
        };
        let Ok(envelope) = hex::decode(env_hex) else {
            continue;
        };
        // now=0 retains an already-expired record. An empty revocation set
        // retains a revoked row as a sequence baseline. A lower row never
        // lowers a floor already recorded for that peer.
        if let Ok(entry) = checked_entry(&peer, &envelope, 0, &empty, "") {
            let keep = match out.get(&entry.peer_id) {
                Some((seq, _)) if *seq > entry.seq => false,
                Some((seq, env)) if *seq == entry.seq && env != &entry.envelope => false,
                _ => true,
            };
            if keep {
                out.insert(entry.peer_id, (entry.seq, entry.envelope));
            }
        }
    }
    out
}

fn validated_rows(
    text: &str,
    now: u64,
    revoked: &BTreeSet<Vec<u8>>,
) -> Result<Vec<CacheEntry>, DynStatus> {
    let rows = parse_peerstore(text, true)?;
    let mut out = Vec::new();
    let empty = BTreeSet::new();
    for row in rows {
        let entry = match checked_entry(&row.peer_id, &row.envelope,
            if row.floor { 0 } else { now }, if row.floor { &empty } else { revoked }, &row.operator_id)
        {
            Ok(entry) => entry,
            Err(DynStatus::SEQ_REGRESSION) => return Err(DynStatus::SEQ_REGRESSION),
            Err(DynStatus::REFUSED_STATE) => return Err(DynStatus::REFUSED_STATE),
            Err(_) => return Err(DynStatus::CERT_INVALID),
        };
        if let Some(role) = &row.role {
            if &entry.role != role {
                return Err(DynStatus::CERT_INVALID);
            }
        }
        out.push(entry);
    }
    Ok(out)
}

/// Sequence-check every submitted row before bound eviction. The map is the
/// floor to persist, including omitted peers and rows eviction will drop.
fn guard_submitted(
    baselines: &BTreeMap<Vec<u8>, (u64, Vec<u8>)>,
    submitted: &[CacheEntry],
) -> Result<BTreeMap<Vec<u8>, (u64, Vec<u8>)>, DynStatus> {
    let mut running = baselines.clone();
    for row in submitted {
        if let Some((seq, envelope)) = running.get(&row.peer_id) {
            match check_sequence(row.seq, &row.envelope, Some((*seq, envelope.as_slice()))) {
                Ok(_) => {}
                Err(DynStatus::SEQ_REGRESSION) => return Err(DynStatus::SEQ_REGRESSION),
                Err(_) => return Err(DynStatus::CERT_INVALID),
            }
        }
        running.insert(row.peer_id.clone(), (row.seq, row.envelope.clone()));
    }
    Ok(running)
}

fn snapshot_with_floors(
    cache: &PeerCache,
    now: u64,
    floors: &BTreeMap<Vec<u8>, (u64, Vec<u8>)>,
) -> Result<String, DynStatus> {
    let dialable = cache.certified_snapshot(now)?;
    let mut rows: Vec<serde_json::Value> =
        serde_json::from_str(&dialable).map_err(|_| DynStatus::REFUSED_STATE)?;
    let kept: BTreeSet<Vec<u8>> = rows
        .iter()
        .filter_map(|row| {
            row.get("peer_id_hex")
                .and_then(|v| v.as_str())
                .and_then(|hex_text| hex::decode(hex_text).ok())
        })
        .collect();
    for (peer, (seq, env)) in floors {
        if kept.contains(peer) {
            continue;
        }
        rows.push(serde_json::json!({
            "envelope_hex": hex::encode(env),
            "floor": true,
            "peer_id_hex": hex::encode(peer),
            "seq": seq,
        }));
    }
    serde_json::to_string(&rows).map_err(|_| DynStatus::REFUSED_STATE)
}

fn read_nofollow(path: &Path) -> Result<Vec<u8>, DynStatus> {
    let meta = fs::symlink_metadata(path).map_err(|_| DynStatus::REFUSED_STATE)?;
    if meta.file_type().is_symlink() || meta.len() > CACHE_FILE_MAX as u64 {
        return Err(if meta.file_type().is_symlink() {
            DynStatus::REFUSED_STATE
        } else {
            DynStatus::SIZE_LIMIT
        });
    }
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|_| DynStatus::REFUSED_STATE)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).map_err(|_| DynStatus::REFUSED_STATE)?;
    if buf.len() > CACHE_FILE_MAX {
        return Err(DynStatus::SIZE_LIMIT);
    }
    Ok(buf)
}

fn cache_parent(path: &Path) -> Result<PathBuf, DynStatus> {
    match path.parent() {
        Some(parent) if parent.as_os_str().is_empty() => Ok(PathBuf::from(".")),
        Some(parent) => Ok(parent.to_path_buf()),
        None => Err(DynStatus::REFUSED_STATE),
    }
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<(), DynStatus> {
    let parent_buf = cache_parent(path)?;
    let parent = parent_buf.as_path();
    fs::create_dir_all(parent).map_err(|_| DynStatus::REFUSED_STATE)?;
    if fs::symlink_metadata(parent).map(|m| m.file_type().is_symlink()).unwrap_or(true) {
        return Err(DynStatus::REFUSED_STATE);
    }
    if path.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
        return Err(DynStatus::REFUSED_STATE);
    }
    let mut tmp_name = PathBuf::from(parent);
    tmp_name.push(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("cache"),
        std::process::id()
    ));
    if tmp_name.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
        return Err(DynStatus::REFUSED_STATE);
    }
    let write_result = (|| -> Result<(), DynStatus> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(&tmp_name)
            .map_err(|_| DynStatus::REFUSED_STATE)?;
        file.write_all(data).map_err(|_| DynStatus::REFUSED_STATE)?;
        file.sync_all().map_err(|_| DynStatus::REFUSED_STATE)?;
        Ok(())
    })();
    if let Err(status) = write_result {
        let _ = fs::remove_file(&tmp_name);
        return Err(status);
    }
    if fs::rename(&tmp_name, path).is_err() {
        let _ = fs::remove_file(&tmp_name);
        return Err(DynStatus::REFUSED_STATE);
    }
    if let Ok(dir) = OpenOptions::new().read(true).custom_flags(O_NOFOLLOW).open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Body helper for tests and for a later signer. Sources must already be in ordinal order.
pub fn source_body(seq: u64, now: u64, run_id: &str, sources: &[Source]) -> Value {
    let rows = sources
        .iter()
        .map(|s| {
            map(&[
                ("ordinal", s.ordinal.into()),
                ("peer_id", Value::Bytes(s.peer_id.clone())),
                ("multiaddr", Value::Bytes(s.multiaddr.clone())),
                ("operator_id", s.operator_id.clone().into()),
                ("role", s.role.clone().into()),
            ])
        })
        .collect();
    map(&[
        ("v", 1.into()),
        ("seq", seq.into()),
        ("time_unix_ms", now.into()),
        ("expiry_unix_ms", now.saturating_add(60_000).into()),
        ("run_id", run_id.into()),
        ("sources", Value::Array(rows)),
    ])
}

pub fn peer_record_cid(envelope: &[u8]) -> Vec<u8> {
    cid(envelope)
}

pub fn node_peer_id(seed: &[u8; 32]) -> Vec<u8> {
    peer_id(&pubkey_of_seed(seed))
}

#[cfg(test)]
mod shared_registry {
    use super::*;

    const NOW: u64 = 1_700_000_000_000;
    const RUN: &str = "0123456789abcdef0123456789abcdef";

    fn root_seed() -> [u8; 32] {
        [9u8; 32]
    }

    fn sample() -> Source {
        let peer = node_peer_id(&[4u8; 32]);
        let mut multiaddr = vec![4, 127, 0, 0, 1, 6, 0x0f, 0xa2, 0xA5, 0x03, 0x26];
        multiaddr.extend_from_slice(&peer);
        Source {
            ordinal: 0,
            peer_id: peer,
            multiaddr,
            operator_id: "alpha".into(),
            role: "relay".into(),
            pinned_signed: true,
            cert_cids: Vec::new(),
            expiry_unix_ms: u64::MAX,
            revoked: false,
            failed: false,
        }
    }

    #[test]
    fn image_root_signature_ignores_the_draft_flag() {
        let body = source_body(2, NOW, RUN, &[sample()]);
        let signed = sign_source_doc(&body, &root_seed()).unwrap();
        let pk = pubkey_of_seed(&root_seed());
        let mut check = DocCheck {
            root: &pk,
            now: NOW,
            stored: None,
            expected_run: Some(RUN),
            draft_domain: false,
        };
        assert_eq!(validate_source_doc(&signed, &check).unwrap().run_id, RUN);
        check.draft_domain = true;
        validate_source_doc(&signed, &check).unwrap();
        let other = sign_source_doc(&body, &[8u8; 32]).unwrap();
        assert_eq!(
            validate_source_doc(&other, &check).unwrap_err(),
            DynStatus::CERT_INVALID
        );
        let huge = vec![0u8; parallax_cbor::envelope_limit(SOURCE_RECORD) + 1];
        assert_eq!(
            validate_source_doc(&huge, &check).unwrap_err(),
            DynStatus::SIZE_LIMIT
        );
        assert!(!grants_relay_authority("operator", false));
        assert!(!grants_relay_authority("root", true));
        assert!(grants_relay_authority("relay", false));
        assert!(!grants_relay_authority("rendezvous", false));
        let doc = validate_source_doc(&signed, &check).unwrap();
        assert_eq!(
            plan_dials(Some(&sample()), Some(&doc), None, NOW, DEFAULT_DEADLINE_MS, NOW)
                .unwrap_err(),
            B45_CERT_INVALID
        );
    }

    #[test]
    fn certified_cache_file_keeps_the_last_good_bytes() {
        let seed = [20u8; 32];
        let pk = pubkey_of_seed(&seed);
        let hs = crate::parallax_cbor::peer_id(&pk);
        let mut multiaddr = vec![4, 127, 0, 0, 1, 6, 0x13, 0x88, 0xA5, 0x03, 0x26];
        multiaddr.extend_from_slice(&hs);
        let cert = crate::parallax_cbor::cid(&[20]);
        let body = map(&[
            ("v", 1.into()),
            ("peer_id", Value::Bytes(hs.clone())),
            ("node_pubkey", Value::Bytes(pk.to_vec())),
            ("seq", 2.into()),
            ("time_unix_ms", NOW.into()),
            ("expiry_unix_ms", (NOW + 60_000).into()),
            ("roles", Value::Array(vec!["relay".into()])),
            ("role_cert_cids", Value::Array(vec![Value::Bytes(cert)])),
            ("multiaddrs", Value::Array(vec![Value::Bytes(multiaddr)])),
        ]);
        let env = crate::parallax_cbor::sign("peer-record", &body, &seed).unwrap();
        let text = format!(
            "[{{\"peer_id_hex\":\"{}\",\"envelope_hex\":\"{}\",\"operator_id\":\"alpha\",\"role\":\"relay\"}}]",
            hex::encode(&hs),
            hex::encode(&env)
        );
        let root = std::env::var_os("FIN_TMP").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("ms-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("peers.json");
        let cache = replace_certified_file(&path, &text, NOW, &BTreeSet::new(), 32).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.dialable(NOW)[0].role, "relay");
        let good = std::fs::read(&path).unwrap();
        assert!(replace_certified_file(&path, "not-json", NOW, &BTreeSet::new(), 32).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let claimed = text.replace("\"role\":\"relay\"", "\"role\":\"rendezvous\"");
        assert!(matches!(
            replace_certified_file(&path, &claimed, NOW, &BTreeSet::new(), 32),
            Err(DynStatus::CERT_INVALID)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn peer_row(seed: [u8; 32], seq: u64, expiry: u64) -> (Vec<u8>, String) {
        let pk = pubkey_of_seed(&seed);
        let hs = crate::parallax_cbor::peer_id(&pk);
        let mut multiaddr = vec![4, 127, 0, 0, 1, 6, 0x13, 0x88, 0xA5, 0x03, 0x26];
        multiaddr.extend_from_slice(&hs);
        let cert = crate::parallax_cbor::cid(&seed);
        let body = map(&[
            ("v", 1.into()),
            ("peer_id", Value::Bytes(hs.clone())),
            ("node_pubkey", Value::Bytes(pk.to_vec())),
            ("seq", seq.into()),
            ("time_unix_ms", NOW.into()),
            ("expiry_unix_ms", expiry.into()),
            ("roles", Value::Array(vec!["relay".into()])),
            ("role_cert_cids", Value::Array(vec![Value::Bytes(cert)])),
            ("multiaddrs", Value::Array(vec![Value::Bytes(multiaddr)])),
        ]);
        let env = crate::parallax_cbor::sign("peer-record", &body, &seed).unwrap();
        let text = format!(
            "{{\"peer_id_hex\":\"{}\",\"envelope_hex\":\"{}\",\"operator_id\":\"alpha\",\"role\":\"relay\"}}",
            hex::encode(&hs),
            hex::encode(&env)
        );
        (hs, text)
    }

    #[test]
    fn expired_sibling_keeps_the_other_sequence() {
        let (live, live_row) = peer_row([21u8; 32], 5, NOW + 60_000);
        let (_stale, stale_row) = peer_row([22u8; 32], 4, NOW + 1_000);
        let text = format!("[{live_row},{stale_row}]");
        let root = std::env::var_os("FIN_TMP").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("ms-base-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("peers.json");
        replace_certified_file(&path, &text, NOW, &BTreeSet::new(), 32).unwrap();
        let good = std::fs::read(&path).unwrap();
        let later = NOW + 1_000 + 5_000 + 1;
        let (_low, low_row) = peer_row([21u8; 32], 1, later + 60_000);
        assert!(matches!(
            replace_certified_file(&path, &format!("[{low_row}]"), later, &BTreeSet::new(), 32),
            Err(DynStatus::SEQ_REGRESSION)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        assert!(matches!(
            replace_certified_file(&path, "[]", later, &BTreeSet::new(), 32),
            Err(DynStatus::REFUSED_STATE)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let (_next, next_row) = peer_row([21u8; 32], 6, later + 60_000);
        let cache = replace_certified_file(&path, &format!("[{next_row}]"), later, &BTreeSet::new(), 32).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries()[0].seq, 6);
        assert_eq!(cache.entries()[0].peer_id, live);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bare_relative_cache_name_writes_in_the_current_directory() {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = LOCK.lock().unwrap();
        let (_hs, row) = peer_row([23u8; 32], 2, NOW + 60_000);
        let text = format!("[{row}]");
        let root = std::env::var_os("FIN_TMP").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("ms-bare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let orig = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();
        struct Restore(PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let _restore = Restore(orig);
        let cache = replace_certified_file(Path::new("peers.json"), &text, NOW, &BTreeSet::new(), 32).unwrap();
        assert_eq!(cache.len(), 1);
        assert!(dir.join("peers.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::var_os("FIN_TMP").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn omitted_peer_floor_survives_a_later_replace() {
        let (live, live_row) = peer_row([41u8; 32], 5, NOW + 60_000);
        let (other, other_row) = peer_row([42u8; 32], 4, NOW + 60_000);
        let dir = scratch("ms-omit");
        let path = dir.join("peers.json");
        replace_certified_file(
            &path,
            &format!("[{live_row},{other_row}]"),
            NOW,
            &BTreeSet::new(),
            32,
        )
        .unwrap();
        let (_next, next_row) = peer_row([41u8; 32], 6, NOW + 60_000);
        let cache = replace_certified_file(&path, &format!("[{next_row}]"), NOW, &BTreeSet::new(), 32).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries()[0].peer_id, live);
        let kept = std::fs::read(&path).unwrap();
        let (_low, low_row) = peer_row([42u8; 32], 3, NOW + 60_000);
        assert!(matches!(
            replace_certified_file(&path, &format!("[{low_row}]"), NOW, &BTreeSet::new(), 32),
            Err(DynStatus::SEQ_REGRESSION)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), kept);
        let (_again, again_row) = peer_row([41u8; 32], 7, NOW + 60_000);
        replace_certified_file(&path, &format!("[{again_row}]"), NOW, &BTreeSet::new(), 32).unwrap();
        assert!(matches!(
            replace_certified_file(&path, &format!("[{low_row}]"), NOW, &BTreeSet::new(), 32),
            Err(DynStatus::SEQ_REGRESSION)
        ));
        let (_other_next, other_next) = peer_row([42u8; 32], 5, NOW + 90_000);
        let restored = replace_certified_file(
            &path,
            &format!("[{other_next}]"),
            NOW,
            &BTreeSet::new(),
            32,
        )
        .unwrap();
        assert_eq!(restored.entries()[0].peer_id, other);
        assert_eq!(restored.entries()[0].seq, 5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn submitted_regression_is_refused_before_eviction() {
        let (live, live_row) = peer_row([43u8; 32], 5, NOW + 10_000);
        let dir = scratch("ms-evict");
        let path = dir.join("peers.json");
        replace_certified_file(&path, &format!("[{live_row}]"), NOW, &BTreeSet::new(), 1).unwrap();
        let good = std::fs::read(&path).unwrap();
        let (_new_peer, new_row) = peer_row([44u8; 32], 1, NOW + 500_000);
        let (_low, low_row) = peer_row([43u8; 32], 1, NOW + 20_000);
        assert!(matches!(
            replace_certified_file(
                &path,
                &format!("[{new_row},{low_row}]"),
                NOW,
                &BTreeSet::new(),
                1,
            ),
            Err(DynStatus::SEQ_REGRESSION)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let (_bumped, bumped) = peer_row([43u8; 32], 6, NOW + 10_000);
        let cache = replace_certified_file(
            &path,
            &format!("[{bumped},{new_row}]"),
            NOW,
            &BTreeSet::new(),
            1,
        )
        .unwrap();
        assert_eq!(cache.len(), 1);
        assert_ne!(cache.entries()[0].peer_id, live);
        let (_rewind, rewind) = peer_row([43u8; 32], 5, NOW + 80_000);
        assert!(matches!(
            replace_certified_file(&path, &format!("[{rewind}]"), NOW, &BTreeSet::new(), 1),
            Err(DynStatus::SEQ_REGRESSION)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_or_over_cap_keeps_previous_bytes() {
        let (_peer, row) = peer_row([45u8; 32], 2, NOW + 60_000);
        let dir = scratch("ms-cap");
        let path = dir.join("peers.json");
        replace_certified_file(&path, &format!("[{row}]"), NOW, &BTreeSet::new(), 32).unwrap();
        let good = std::fs::read(&path).unwrap();
        assert!(matches!(
            replace_certified_file(&path, "not-json", NOW, &BTreeSet::new(), 32),
            Err(DynStatus::REFUSED_STATE)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let huge = "x".repeat(CACHE_FILE_MAX + 1);
        assert!(matches!(
            replace_certified_file(&path, &huge, NOW, &BTreeSet::new(), 32),
            Err(DynStatus::SIZE_LIMIT)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let floored = row.replacen('{', "{\"floor\":true,", 1);
        let cache = replace_certified_file(&path, &format!("[{floored}]"), NOW, &BTreeSet::new(), 32).unwrap();
        assert!(cache.entries().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn imported_floor_on_new_destination_remains_authenticated_and_nondialable() {
        let (peer, row) = peer_row([41u8; 32], 5, NOW + 1);
        let dir = scratch("import-floor");
        let path = dir.join("peers.json");
        let floored = row.replacen('{', "{\"floor\":true,", 1);
        let cache = replace_certified_file(&path, &format!("[{floored}]"), NOW + 9000, &BTreeSet::new(), 32).unwrap();
        assert!(cache.entries().is_empty());
        let bytes = std::fs::read(&path).unwrap();
        assert!(String::from_utf8(bytes.clone()).unwrap().contains(&hex::encode(peer)));
        let (_, low) = peer_row([41u8; 32], 4, NOW + 60_000);
        assert!(matches!(replace_certified_file(&path, &format!("[{low}]"), NOW + 9000, &BTreeSet::new(), 32), Err(DynStatus::SEQ_REGRESSION)));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let mut bad: serde_json::Value = serde_json::from_str(&floored).unwrap();
        bad["envelope_hex"] = "626164".into();
        assert!(matches!(replace_certified_file(&path, &format!("[{bad}]"), NOW, &BTreeSet::new(), 32), Err(DynStatus::CERT_INVALID)));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn native_contract_publishes_flags_and_rejects_unauthenticated_identity() {
        let flags = sidecar_flags(Some("sources.cbor"), Some("cache.json"), DEFAULT_DEADLINE_MS).unwrap();
        assert_eq!(
            flags,
            vec![
                "--bootstrap-source",
                "sources.cbor",
                "--bootstrap-cache",
                "cache.json",
                "--bootstrap-deadline-ms",
                "60000",
            ]
        );
        assert_eq!(sidecar_flags(None, None, 0).unwrap_err(), B45_CERT_INVALID);
        assert!(sidecar_flags(Some("-hidden"), None, 1).is_err());
        let spec = native_contract();
        assert_eq!(spec.get("d8").unwrap(), &Value::Bool(false));
        assert_eq!(spec.get("public_dht").unwrap(), &Value::Bool(false));
        assert_eq!(spec.get("floor_field").unwrap().text().unwrap(), "floor");
        assert_eq!(spec.get("source_cap").unwrap().uint().unwrap(), 64 * 1024);
        assert_eq!(spec.get("provisional_routes").unwrap(), &Value::Bool(false));
        assert!(validate_provisional_identity(&[9u8; 32], b"", b"", b"", b"", NOW).is_err());
    }
}
