//! CONTRACTS B1: explicit deterministic CBOR and domain-separated Signed envelopes.
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DynStatus {
    OK = 0,
    UNSUPPORTED_VERSION = 1,
    VERSION_TOO_OLD = 2,
    VERSION_TOO_NEW = 3,
    PACKAGE_DIGEST_UNKNOWN = 4,
    PACKAGE_NOT_YET_VALID = 5,
    PACKAGE_REVOKED = 6,
    BAD_SIGNATURE = 7,
    BAD_CANONICAL = 8,
    UNKNOWN_FIELD = 9,
    MISSING_FIELD = 10,
    EXPIRED = 11,
    NOT_YET_VALID = 12,
    REVOKED = 13,
    SEQ_REGRESSION = 14,
    PAYLOAD_FORK = 15,
    REPLAY = 16,
    WRONG_RUN = 17,
    WRONG_INCARNATION = 18,
    INCARNATION_STALE = 19,
    RELAY_BUSY = 20,
    CERT_INVALID = 21,
    ROLE_DENIED = 22,
    HEAD_STALE = 23,
    HEAD_BELOW_FLOOR = 24,
    HEAD_SKEW = 25,
    HEAD_EQUIVOCATION = 26,
    DIVERSITY_UNMET = 27,
    RECORD_REJECTED = 28,
    SIZE_LIMIT = 29,
    RATE_LIMITED = 30,
    NOT_IN_RELAY_SET = 31,
    BACKEND_DIAL_FORBIDDEN = 32,
    IDEMPOTENT_REPLAY = 33,
    SUPERSEDED = 34,
    TOKEN_REJECTED = 35,
    PENDING = 64,
    UNKNOWN_COMMIT = 65,
    REFUSED_BINDING = 66,
    REFUSED_SIGNATURE = 67,
    REFUSED_ROLE = 68,
    REFUSED_POLICY = 69,
    REFUSED_PACKAGE = 70,
    REFUSED_FLOOR = 71,
    REFUSED_AUTH = 72,
    REFUSED_TERM = 73,
    REFUSED_EPOCH = 74,
    REFUSED_STATE = 75,
    REFUSED_ATTEMPT = 76,
    REFUSED_PREDECESSOR = 77,
    REFUSED_RECEIPT = 78,
    REFUSED_DIGEST = 79,
    REFUSED_DUPLICATE = 80,
    REFUSED_DEADLINE = 81,
    REFUSED_CAPACITY = 82,
    REFUSED_LEAD = 83,
    REFUSED_QUORUM = 84,
    REFUSED_LIMIT = 85,
    REFUSED_REPLAY = 86,
    REFUSED_FROZEN = 87,
    RETRY_NOT_LEADER = 88,
    RETRY_UNAVAILABLE = 89,
}
pub type Result<T> = std::result::Result<T, DynStatus>;
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Uint(u64),
    Nint(u64),
    Bytes(Vec<u8>),
    Text(String),
    Bool(bool),
    Array(Vec<Value>),
    Map(BTreeMap<String, Value>),
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Self::Uint(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::Text(v.into())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::Text(v)
    }
}
pub fn map(fields: &[(&str, Value)]) -> Value {
    Value::Map(
        fields
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}
impl Value {
    pub fn get(&self, k: &str) -> Result<&Value> {
        match self {
            Self::Map(m) => m.get(k).ok_or(DynStatus::MISSING_FIELD),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn uint(&self) -> Result<u64> {
        match self {
            Self::Uint(n) => Ok(*n),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn text(&self) -> Result<&str> {
        match self {
            Self::Text(s) => Ok(s),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn bytes(&self) -> Result<&[u8]> {
        match self {
            Self::Bytes(b) => Ok(b),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn array(&self) -> Result<&[Value]> {
        match self {
            Self::Array(a) => Ok(a),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn boolean(&self) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(DynStatus::RECORD_REJECTED),
        }
    }
    pub fn has(&self, k: &str) -> bool {
        matches!(self,Self::Map(m) if m.contains_key(k))
    }
}
fn head(write: &mut impl FnMut(&[u8]) -> Result<()>, major: u8, n: u64) -> Result<()> {
    let m = major << 5;
    if n < 24 {
        write(&[m | n as u8])
    } else if n <= u8::MAX as u64 {
        write(&[m | 24, n as u8])
    } else if n <= u16::MAX as u64 {
        write(&[m | 25])?;
        write(&(n as u16).to_be_bytes())
    } else if n <= u32::MAX as u64 {
        write(&[m | 26])?;
        write(&(n as u32).to_be_bytes())
    } else {
        write(&[m | 27])?;
        write(&n.to_be_bytes())
    }
}

fn enc(v: &Value, d: usize, write: &mut impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    match v {
        Value::Uint(n) => head(write, 0, *n),
        Value::Nint(n) => head(write, 1, *n),
        Value::Bool(b) => write(&[if *b { 0xf5 } else { 0xf4 }]),
        Value::Bytes(b) => {
            head(write, 2, b.len() as u64)?;
            write(b)
        }
        Value::Text(s) => {
            head(write, 3, s.len() as u64)?;
            write(s.as_bytes())
        }
        Value::Array(a) => {
            if d >= 8 {
                return Err(DynStatus::BAD_CANONICAL);
            }
            head(write, 4, a.len() as u64)?;
            for x in a {
                enc(x, d + 1, write)?;
            }
            Ok(())
        }
        Value::Map(m) => {
            if d >= 8 {
                return Err(DynStatus::BAD_CANONICAL);
            }
            // The profile admits only UTF-8 text keys. Their shortest headers
            // sort by byte length, then equal-length names sort by UTF-8 bytes.
            let mut pairs: Vec<_> = m.iter().collect();
            pairs.sort_unstable_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            head(write, 5, m.len() as u64)?;
            for (key, value) in pairs {
                head(write, 3, key.len() as u64)?;
                write(key.as_bytes())?;
                enc(value, d + 1, write)?;
            }
            Ok(())
        }
    }
}

pub fn encode(v: &Value) -> Result<Vec<u8>> {
    encode_with_capacity(v, 0)
}

fn encode_with_capacity(v: &Value, capacity: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(capacity);
    enc(v, 0, &mut |part| {
        bytes.extend_from_slice(part);
        Ok(())
    })?;
    Ok(bytes)
}

/// Apply the wire encoder's complete structural and byte limit to a local
/// value. The original leaves stay in place while their headers and lengths
/// are counted. Externally supplied wire bytes still require decode_limited.
pub fn check_encoded_limit(value: &Value, cap: usize) -> Result<()> {
    bounded_encoded_size(value, cap).map(|_| ())
}

/// Materialize a complete local bundle only after its canonical size is known.
pub fn encode_limited(value: &Value, cap: usize) -> Result<Vec<u8>> {
    encode_with_capacity(value, bounded_encoded_size(value, cap)?)
}

fn bounded_encoded_size(value: &Value, cap: usize) -> Result<usize> {
    let mut size = 0usize;
    enc(value, 0, &mut |part| {
        size = size.checked_add(part.len()).ok_or(DynStatus::SIZE_LIMIT)?;
        Ok(())
    })?;
    if size > cap { Err(DynStatus::SIZE_LIMIT) } else { Ok(size) }
}

fn check_encoding(value: &Value, mut input: &[u8]) -> Result<()> {
    enc(value, 0, &mut |part| {
        input = input.strip_prefix(part).ok_or(DynStatus::BAD_CANONICAL)?;
        Ok(())
    })?;
    if input.is_empty() { Ok(()) } else { Err(DynStatus::BAD_CANONICAL) }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or(DynStatus::BAD_CANONICAL)?;
        let v = self.b.get(self.p..end).ok_or(DynStatus::BAD_CANONICAL)?;
        self.p = end;
        Ok(v)
    }
    fn one(&mut self, d: usize) -> Result<Value> {
        let b = self.take(1)?[0];
        let m = b >> 5;
        let a = b & 31;
        if m == 7 {
            return match b {
                0xf4 => Ok(Value::Bool(false)),
                0xf5 => Ok(Value::Bool(true)),
                _ => Err(DynStatus::BAD_CANONICAL),
            };
        }
        let n = match a {
            0..=23 => a as u64,
            24..=27 => {
                let raw = self.take(1 << (a - 24))?;
                let mut n = 0u64;
                for x in raw {
                    n = (n << 8) | *x as u64
                }
                let floor = [24, 256, 65536, 4294967296][(a - 24) as usize];
                if n < floor {
                    return Err(DynStatus::BAD_CANONICAL);
                }
                n
            }
            _ => return Err(DynStatus::BAD_CANONICAL),
        };
        let len = usize::try_from(n).map_err(|_| DynStatus::BAD_CANONICAL)?;
        match m {
            0 => Ok(Value::Uint(n)),
            1 => Ok(Value::Nint(n)),
            2 => Ok(Value::Bytes(self.take(len)?.to_vec())),
            3 => Ok(Value::Text(
                std::str::from_utf8(self.take(len)?)
                    .map_err(|_| DynStatus::BAD_CANONICAL)?
                    .into(),
            )),
            4 | 5 => {
                if d >= 8 || len > self.b.len().saturating_sub(self.p) {
                    return Err(DynStatus::BAD_CANONICAL);
                }
                if m == 4 {
                    let mut a = Vec::new();
                    for _ in 0..len {
                        a.push(self.one(d + 1)?)
                    }
                    Ok(Value::Array(a))
                } else {
                    let mut map = BTreeMap::new();
                    let mut prev: Option<&[u8]> = None;
                    for _ in 0..len {
                        let start = self.p;
                        let key = match self.one(d + 1)? {
                            Value::Text(k) => k,
                            _ => return Err(DynStatus::BAD_CANONICAL),
                        };
                        let kb = &self.b[start..self.p];
                        if prev.is_some_and(|last| kb <= last) {
                            return Err(DynStatus::BAD_CANONICAL);
                        }
                        prev = Some(kb);
                        let value = self.one(d + 1)?;
                        map.insert(key, value);
                    }
                    Ok(Value::Map(map))
                }
            }
            _ => Err(DynStatus::BAD_CANONICAL),
        }
    }
}
pub fn decode(b: &[u8]) -> Result<Value> {
    let mut r = Reader { b, p: 0 };
    let v = r.one(0)?;
    if r.p != b.len() {
        return Err(DynStatus::BAD_CANONICAL);
    }
    check_encoding(&v, b)?;
    Ok(v)
}
pub fn decode_limited(b: &[u8], cap: usize) -> Result<Value> {
    if b.len() > cap {
        Err(DynStatus::SIZE_LIMIT)
    } else {
        decode(b)
    }
}
pub fn check_set(a: &[Value]) -> Result<()> {
    let mut prev = None;
    for v in a {
        let e = encode(v)?;
        if prev.as_ref().is_some_and(|p| p >= &e) {
            return Err(DynStatus::RECORD_REJECTED);
        }
        prev = Some(e)
    }
    Ok(())
}
pub fn check_iarray(a: &[Value], fields: &[&str], effect: bool) -> Result<()> {
    let mut prev = None;
    for v in a {
        let mut e = Vec::new();
        for f in fields {
            e.extend(encode(v.get(f).map_err(|_| DynStatus::RECORD_REJECTED)?)?)
        }
        if let Some(p) = &prev {
            if p == &e {
                return Err(if effect {
                    DynStatus::PAYLOAD_FORK
                } else {
                    DynStatus::RECORD_REJECTED
                });
            }
            if p > &e {
                return Err(DynStatus::RECORD_REJECTED);
            }
        }
        prev = Some(e)
    }
    Ok(())
}
pub fn f64be(x: f64) -> Result<[u8; 8]> {
    if !x.is_finite() || x.to_bits() == 1 << 63 {
        Err(DynStatus::RECORD_REJECTED)
    } else {
        Ok(x.to_be_bytes())
    }
}
pub fn from_f64be(b: &[u8]) -> Result<f64> {
    let a: [u8; 8] = b.try_into().map_err(|_| DynStatus::RECORD_REJECTED)?;
    let x = f64::from_be_bytes(a);
    f64be(x)?;
    Ok(x)
}
pub fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}
pub fn cid(b: &[u8]) -> Vec<u8> {
    [&[1, 0x55, 0x12, 0x20][..], &sha256(b)].concat()
}
pub fn is_cid(b: &[u8]) -> bool {
    b.len() == 36 && b.starts_with(&[1, 0x55, 0x12, 0x20])
}
pub fn kid(pk: &[u8; 32]) -> Vec<u8> {
    [&[0x12, 0x20][..], &sha256(pk)].concat()
}
pub fn peer_id(pk: &[u8; 32]) -> Vec<u8> {
    [&[0, 0x24, 8, 1, 0x12, 0x20][..], pk].concat()
}
pub fn participant_id(pk: &[u8; 32]) -> String {
    hex::encode(sha256(pk))
}
pub fn pubkey_from_peer_id(b: &[u8]) -> Result<[u8; 32]> {
    if b.len() != 38 || !b.starts_with(&[0, 0x24, 8, 1, 0x12, 0x20]) {
        return Err(DynStatus::CERT_INVALID);
    }
    Ok(b[6..].try_into().map_err(|_| DynStatus::CERT_INVALID)?)
}
pub fn pubkey_of_seed(seed: &[u8; 32]) -> [u8; 32] {
    SigningKey::from_bytes(seed).verifying_key().to_bytes()
}
pub fn cid_text(c: &[u8]) -> Result<String> {
    if !is_cid(c) {
        return Err(DynStatus::RECORD_REJECTED);
    }
    let alphabet = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut out = String::from("b");
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in c {
        acc = (acc << 8) | *b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(alphabet[((acc >> bits) & 31) as usize] as char)
        }
    }
    if bits > 0 {
        out.push(alphabet[((acc << (5 - bits)) & 31) as usize] as char)
    }
    Ok(out)
}
pub const SIGNED_RECORDS: &[&str] = &[
    "peer-record",
    "rpc-auth",
    "heartbeat",
    "ready",
    "join-request",
    "relay-health",
    "trunk-contribution",
    "trunk-partial",
    "operator-cert",
    "role-cert",
    "control-service-cert",
    "join-token",
    "join-cert",
    "join-reply",
    "crl",
    "run-object",
    "run-advert",
    "relay-set",
    "control-head",
    "head-pointer",
    "trainer-view",
    "voter-list",
    "cluster-genesis",
    "lineage-succession",
    "handoff-manifest",
    "evl-frame",
    "mailbox-row",
    "root-revocation",
    "membership-change",
    "corpus-manifest",
    "corpus-member-table",
    "catchup-receipt",
    "durability-receipt",
    "membership-catchup",
    "readiness-proof",
    "liveness-transfer",
    "standby-digest",
    "operator-vouch",
    "admission-challenge",
    "admission-puzzle",
    "bootstrap-source",
    "faa-packet",
    "faa-state",
    "owner-capability-evidence",
    "qualified-issuer-source",
    "admission-asn",
    "candidate-preimage",
    "productive-work-evidence", "native-benchmark-result", "package-amendment",
    "proven-g-window", "cpu-three-step-recipe", "document-source",
    "faa-initial-parent", "blob-page", "rollout-health-policy", "cpu-handoff-safe-point",
    "bootstrap-contributors",
];
/// Original body versions are independent of RunObject.v and the v1 B1 envelope/domain.
/// Field validation and certified trust/effect checks remain nativefix-owned.
pub fn metadata_version(record: &str) -> Result<u64> {
    match record {
        "faa-packet" | "faa-state" => Ok(2),
        "productive-work-evidence" | "native-benchmark-result" | "package-amendment"
        | "proven-g-window" | "cpu-three-step-recipe" | "document-source"
        | "faa-initial-parent" | "blob-page" | "rollout-health-policy" | "cpu-handoff-safe-point" => Ok(2),
        "owner-capability-evidence" | "qualified-issuer-source"
        | "admission-asn" | "candidate-preimage" | "bootstrap-contributors" => Ok(1),
        _ => Err(DynStatus::RECORD_REJECTED),
    }
}
pub fn preimage(record: &str, body: &[u8]) -> Result<Vec<u8>> {
    if !SIGNED_RECORDS.contains(&record) {
        return Err(DynStatus::RECORD_REJECTED);
    }
    let d = format!("parallax/{record}/v1");
    Ok([&(d.len() as u16).to_be_bytes()[..], d.as_bytes(), body].concat())
}
// [DECISION] Unnamed envelope caps use the Python foundation's DEFAULT_ENVELOPE_LIMIT (64 KiB).
pub fn envelope_limit(r: &str) -> usize {
    match r {
        "peer-record" | "join-token" | "operator-vouch" => 16 * 1024,
        "relay-set" | "run-object" | "crl" | "voter-list" => 256 * 1024,
        "join-request" => 32 * 1024,
        "head-pointer" | "lineage-succession" | "run-advert"
        | "admission-challenge" | "admission-puzzle" => 4096,
        // Later B1.4 records bind bulk CIDs, never bulk tensor bytes.
        "liveness-transfer" | "standby-digest" | "bootstrap-source"
        | "faa-packet" | "faa-state" | "owner-capability-evidence"
        | "qualified-issuer-source" | "admission-asn" | "candidate-preimage" => 64 * 1024,
        "productive-work-evidence" | "native-benchmark-result" | "package-amendment"
        | "proven-g-window" | "cpu-three-step-recipe" | "document-source"
        | "faa-initial-parent" | "blob-page" | "rollout-health-policy" => 64 * 1024,
        _ => 64 * 1024,
    }
}
#[derive(Clone, Debug)]
pub struct Verified {
    pub record: String,
    pub body: Value,
    pub body_bytes: Vec<u8>,
    pub envelope_bytes: Vec<u8>,
    pub signer_key_id: Vec<u8>,
    pub signer_pubkey: [u8; 32],
}
impl Verified {
    pub fn body_cid(&self) -> Vec<u8> {
        cid(&self.body_bytes)
    }
    pub fn record_cid(&self) -> Vec<u8> {
        cid(&self.envelope_bytes)
    }
}
pub fn sign(r: &str, body: &Value, seed: &[u8; 32]) -> Result<Vec<u8>> {
    let b = encode(body)?;
    sign_bytes(r, &b, seed)
}
pub fn sign_bytes(r: &str, b: &[u8], seed: &[u8; 32]) -> Result<Vec<u8>> {
    sign_bytes_with_limit(r, b, seed, envelope_limit(r))
}
/// Sealed policy caps only tighten the static B7 envelope ceiling (Python max_size).
pub fn sign_bytes_with_limit(r: &str, b: &[u8], seed: &[u8; 32], max_size: usize) -> Result<Vec<u8>> {
    decode(b)?;
    if r == "control-head" && b.len() > 8192 {
        return Err(DynStatus::SIZE_LIMIT);
    }
    let sk = SigningKey::from_bytes(seed);
    let sig = sk.sign(&preimage(r, b)?);
    let e = encode(&map(&[
        ("v", 1.into()),
        ("alg", "Ed25519".into()),
        ("sig", Value::Bytes(sig.to_bytes().to_vec())),
        ("body", Value::Bytes(b.to_vec())),
        (
            "signer_key_id",
            Value::Bytes(kid(&sk.verifying_key().to_bytes())),
        ),
    ]))?;
    if e.len() > envelope_limit(r).min(max_size) {
        return Err(DynStatus::SIZE_LIMIT);
    }
    Ok(e)
}
/// B2.3 receipt window shared with Python. Closed record schemas still select
/// their own end field and maximum lifetime before this byte-level helper.
/// Two disagreeing end fields cannot silently select a longer window.
pub fn receipt_time_live(body: &Value, now: u64, max_skew: u64) -> Result<()> {
    let start = body.get("not_before_unix_ms").and_then(Value::uint)
        .map_err(|_| DynStatus::RECORD_REJECTED)?;
    let end = if body.has("not_after_unix_ms") {
        let end = body.get("not_after_unix_ms")?.uint()?;
        if body.has("expiry_unix_ms") && body.get("expiry_unix_ms")?.uint()? != end {
            return Err(DynStatus::RECORD_REJECTED);
        }
        end
    } else {
        body.get("expiry_unix_ms").and_then(Value::uint)
            .map_err(|_| DynStatus::RECORD_REJECTED)?
    };
    if start >= end { return Err(DynStatus::RECORD_REJECTED); }
    if (now as u128) + (max_skew as u128) < start as u128 {
        return Err(DynStatus::NOT_YET_VALID);
    }
    if now as u128 >= end as u128 + max_skew as u128 {
        return Err(DynStatus::EXPIRED);
    }
    Ok(())
}
fn structure(v: &Value) -> Result<()> {
    let m = match v {
        Value::Map(m) => m,
        _ => return Err(DynStatus::BAD_CANONICAL),
    };
    for (k, x) in m {
        let valid = match k.as_str() {
            "v" => *x == Value::Uint(1),
            "alg" => *x == Value::Text("Ed25519".into()),
            "sig" => matches!(x,Value::Bytes(b)if b.len()==64),
            "body" => matches!(x, Value::Bytes(_)),
            "signer_key_id" => {
                matches!(x,Value::Bytes(b)if b.len()==34&&b.starts_with(&[0x12,0x20]))
            }
            _ => true,
        };
        if !valid {
            return Err(DynStatus::BAD_CANONICAL);
        }
    }
    let keys = ["v", "alg", "sig", "body", "signer_key_id"];
    if keys.iter().any(|k| !m.contains_key(*k)) {
        return Err(DynStatus::MISSING_FIELD);
    }
    if m.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err(DynStatus::UNKNOWN_FIELD);
    }
    Ok(())
}
/// Envelope structure only; unauthenticated, for key discovery. Never a trust result.
pub fn open_envelope(e: &[u8]) -> Result<Value> {
    let v = decode(e)?;
    structure(&v)?;
    let body = decode(v.get("body")?.bytes()?)?;
    if !matches!(body, Value::Map(_)) {
        return Err(DynStatus::BAD_CANONICAL);
    }
    Ok(v)
}
pub fn verify<F: Fn(&[u8]) -> Option<[u8; 32]>>(r: &str, e: &[u8], resolve: F) -> Result<Verified> {
    verify_with_limit(r, e, resolve, envelope_limit(r))
}
/// Bind signed metadata to exact canonical expectations from an authenticated cut.
/// Native consumers MUST validate the schema-owned expected descriptor and its
/// certified signer/source/effect before calling; this is only the B1 byte boundary.
pub fn verify_expected_metadata_with_limit<F: Fn(&[u8]) -> Option<[u8; 32]>>(
    r: &str, e: &[u8], resolve: F, max_size: usize, expected: &[u8],
) -> Result<Verified> {
    let verified = verify_with_limit(r, e, resolve, max_size)?;
    let version = metadata_version(r)?;
    for body in [&verified.body, &decode(expected)?] {
        let actual = body.get("v")?.uint()?;
        if actual == 3 {
            let later_cpu_boundary = match r {
                "cpu-handoff-safe-point" => matches!(body.get("optimizer_steps"), Ok(Value::Uint(4))),
                "cpu-three-step-recipe" => matches!(body.get("steps"), Ok(Value::Uint(4)))
                    && matches!(body.get("lifetime_input_tokens"), Ok(Value::Uint(32)))
                    && matches!(body.get("sequence_length"), Ok(Value::Uint(8)))
                    && matches!(body.get("execution_profile").and_then(Value::text), Ok("cpu" | "sim")),
                _ => false,
            };
            if later_cpu_boundary {
                continue;
            }
        }
        if actual != version {
            return Err(if actual > version { DynStatus::UNKNOWN_FIELD } else { DynStatus::RECORD_REJECTED });
        }
    }
    if verified.body_bytes != expected {
        return Err(DynStatus::REFUSED_BINDING);
    }
    Ok(verified)
}
/// Verify with a caller's authenticated sealed cap; it cannot widen the static cap.
pub fn verify_with_limit<F: Fn(&[u8]) -> Option<[u8; 32]>>(
    r: &str, e: &[u8], resolve: F, max_size: usize,
) -> Result<Verified> {
    if e.len() > envelope_limit(r).min(max_size) {
        return Err(DynStatus::SIZE_LIMIT);
    }
    preimage(r, &[])?;
    let env = decode(e)?;
    let structural = structure(&env);
    let bb = env.get("body").ok().and_then(|x| x.bytes().ok());
    let body = bb.map(|b| {
        if r == "control-head" && b.len() > 8192 {
            return Err(DynStatus::SIZE_LIMIT);
        }
        let v = decode(b)?;
        if !matches!(v, Value::Map(_)) {
            return Err(DynStatus::BAD_CANONICAL);
        }
        Ok(v)
    });
    let sig = env
        .get("sig")
        .ok()
        .and_then(|x| x.bytes().ok())
        .filter(|b| b.len() == 64);
    let k = env
        .get("signer_key_id")
        .ok()
        .and_then(|x| x.bytes().ok())
        .filter(|b| b.len() == 34 && b.starts_with(&[0x12, 0x20]));
    let mut resolved = Err(DynStatus::CERT_INVALID);
    if let (Some(b), Some(s), Some(k)) = (bb, sig, k) {
        if let Some(pk) = resolve(k).filter(|pk| kid(pk) == k) {
            resolved = Ok(pk);
            let vk = VerifyingKey::from_bytes(&pk).map_err(|_| DynStatus::BAD_SIGNATURE)?;
            let signature = Signature::from_slice(s).map_err(|_| DynStatus::BAD_SIGNATURE)?;
            vk.verify_strict(&preimage(r, b)?, &signature)
                .map_err(|_| DynStatus::BAD_SIGNATURE)?
        }
    }
    if structural == Err(DynStatus::BAD_CANONICAL) {
        return Err(DynStatus::BAD_CANONICAL);
    }
    let body = match body {
        Some(result) => Some(result?),
        None => None,
    };
    structural?;
    let pk = resolved?;
    Ok(Verified {
        record: r.into(),
        body: body.ok_or(DynStatus::MISSING_FIELD)?,
        body_bytes: bb.ok_or(DynStatus::MISSING_FIELD)?.to_vec(),
        envelope_bytes: e.to_vec(),
        signer_key_id: k.ok_or(DynStatus::MISSING_FIELD)?.to_vec(),
        signer_pubkey: pk,
    })
}
/// Native v1 schemas fail closed on additions. B1.2.9 does not authorize v2 behavior.
pub fn require_fields(v: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let m = match v {
        Value::Map(m) => m,
        _ => return Err(DynStatus::RECORD_REJECTED),
    };
    match m.get("v") {
        Some(Value::Uint(1)) => {}
        Some(Value::Uint(_) | Value::Nint(_)) => return Err(DynStatus::UNKNOWN_FIELD),
        _ => return Err(DynStatus::MISSING_FIELD),
    }
    if required.iter().any(|k| !m.contains_key(*k)) {
        return Err(DynStatus::MISSING_FIELD);
    }
    if m.keys()
        .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err(DynStatus::UNKNOWN_FIELD);
    }
    Ok(())
}
impl TryFrom<u32> for DynStatus {
    type Error = DynStatus;
    fn try_from(n: u32) -> Result<Self> {
        const ALL: &[DynStatus] = &[
            DynStatus::OK,
            DynStatus::UNSUPPORTED_VERSION,
            DynStatus::VERSION_TOO_OLD,
            DynStatus::VERSION_TOO_NEW,
            DynStatus::PACKAGE_DIGEST_UNKNOWN,
            DynStatus::PACKAGE_NOT_YET_VALID,
            DynStatus::PACKAGE_REVOKED,
            DynStatus::BAD_SIGNATURE,
            DynStatus::BAD_CANONICAL,
            DynStatus::UNKNOWN_FIELD,
            DynStatus::MISSING_FIELD,
            DynStatus::EXPIRED,
            DynStatus::NOT_YET_VALID,
            DynStatus::REVOKED,
            DynStatus::SEQ_REGRESSION,
            DynStatus::PAYLOAD_FORK,
            DynStatus::REPLAY,
            DynStatus::WRONG_RUN,
            DynStatus::WRONG_INCARNATION,
            DynStatus::INCARNATION_STALE,
            DynStatus::RELAY_BUSY,
            DynStatus::CERT_INVALID,
            DynStatus::ROLE_DENIED,
            DynStatus::HEAD_STALE,
            DynStatus::HEAD_BELOW_FLOOR,
            DynStatus::HEAD_SKEW,
            DynStatus::HEAD_EQUIVOCATION,
            DynStatus::DIVERSITY_UNMET,
            DynStatus::RECORD_REJECTED,
            DynStatus::SIZE_LIMIT,
            DynStatus::RATE_LIMITED,
            DynStatus::NOT_IN_RELAY_SET,
            DynStatus::BACKEND_DIAL_FORBIDDEN,
            DynStatus::IDEMPOTENT_REPLAY,
            DynStatus::SUPERSEDED,
            DynStatus::TOKEN_REJECTED,
            DynStatus::PENDING,
            DynStatus::UNKNOWN_COMMIT,
            DynStatus::REFUSED_BINDING,
            DynStatus::REFUSED_SIGNATURE,
            DynStatus::REFUSED_ROLE,
            DynStatus::REFUSED_POLICY,
            DynStatus::REFUSED_PACKAGE,
            DynStatus::REFUSED_FLOOR,
            DynStatus::REFUSED_AUTH,
            DynStatus::REFUSED_TERM,
            DynStatus::REFUSED_EPOCH,
            DynStatus::REFUSED_STATE,
            DynStatus::REFUSED_ATTEMPT,
            DynStatus::REFUSED_PREDECESSOR,
            DynStatus::REFUSED_RECEIPT,
            DynStatus::REFUSED_DIGEST,
            DynStatus::REFUSED_DUPLICATE,
            DynStatus::REFUSED_DEADLINE,
            DynStatus::REFUSED_CAPACITY,
            DynStatus::REFUSED_LEAD,
            DynStatus::REFUSED_QUORUM,
            DynStatus::REFUSED_LIMIT,
            DynStatus::REFUSED_REPLAY,
            DynStatus::REFUSED_FROZEN,
            DynStatus::RETRY_NOT_LEADER,
            DynStatus::RETRY_UNAVAILABLE,
        ];
        ALL.iter()
            .copied()
            .find(|s| *s as u32 == n)
            .ok_or(DynStatus::RECORD_REJECTED)
    }
}
impl std::fmt::Display for DynStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for DynStatus {}

#[cfg(test)]
mod cpu_handoff_tests {
    use super::*;

    #[test]
    fn later_cpu_safe_point_binds_its_fourth_step_and_exact_expected_bytes() {
        let record = "cpu-handoff-safe-point";
        let seed = [72; 32];
        let pubkey = pubkey_of_seed(&seed);
        let resolve = |key: &[u8]| (key == kid(&pubkey)).then_some(pubkey);
        let body = |version, steps| map(&[("v", Value::Uint(version)), ("optimizer_steps", Value::Uint(steps))]);
        let later = body(3, 4);
        let signed = sign(record, &later, &seed).unwrap();
        let expected = encode(&later).unwrap();
        assert_eq!(verify_expected_metadata_with_limit(record, &signed, resolve, 65536, &expected)
            .unwrap().body_bytes, expected);
        let original = encode(&body(2, 3)).unwrap();
        assert_eq!(verify_expected_metadata_with_limit(record, &signed, resolve, 65536, &original)
            .unwrap_err(), DynStatus::REFUSED_BINDING);
        for (name, version, steps, status) in [(record, 3, 3, DynStatus::UNKNOWN_FIELD),
            (record, 4, 4, DynStatus::UNKNOWN_FIELD), ("rollout-health-policy", 3, 4, DynStatus::UNKNOWN_FIELD)] {
            let wrong = body(version, steps);
            assert_eq!(verify_expected_metadata_with_limit(name, &sign(name, &wrong, &seed).unwrap(),
                resolve, 65536, &encode(&wrong).unwrap()).unwrap_err(), status);
        }
    }

    #[test]
    fn later_cpu_recipe_requires_the_four_step_cpu_or_sim_allocation() {
        let record = "cpu-three-step-recipe";
        let seed = [73; 32];
        let key = pubkey_of_seed(&seed);
        for (profile, steps, tokens, length, accepted) in [
            ("cpu", 4, 32, 8, true), ("sim", 4, 32, 8, true),
            ("cpu", 3, 32, 8, false), ("cpu", 4, 24, 8, false),
            ("cpu", 4, 32, 16, false), ("production", 4, 32, 8, false),
        ] {
            let recipe = map(&[("v", 3.into()), ("steps", Value::Uint(steps)),
                ("sequence_length", Value::Uint(length)), ("lifetime_input_tokens", Value::Uint(tokens)),
                ("execution_profile", profile.into())]);
            let result = verify_expected_metadata_with_limit(record, &sign(record, &recipe, &seed).unwrap(),
                |_| Some(key), 65536, &encode(&recipe).unwrap());
            if accepted {
                assert_eq!(result.unwrap().body, recipe);
            } else {
                assert_eq!(result.unwrap_err(), DynStatus::UNKNOWN_FIELD);
            }
        }
    }

    #[test]
    fn exact_cpu_safe_point_metadata_retains_signature_domain_and_body() {
        let seed = [71; 32];
        let pubkey = pubkey_of_seed(&seed);
        let body = map(&[("v", Value::Uint(2)), ("head_digest", Value::Bytes(vec![19; 32]))]);
        let expected = encode(&body).unwrap();
        let signed = sign("cpu-handoff-safe-point", &body, &seed).unwrap();
        let resolve = |key: &[u8]| (key == kid(&pubkey)).then_some(pubkey);
        let verified = verify_expected_metadata_with_limit("cpu-handoff-safe-point", &signed,
            resolve, 65536, &expected).unwrap();
        assert_eq!(verified.body_bytes, expected);
        assert!(matches!(verify("handoff-manifest", &signed, resolve), Err(DynStatus::BAD_SIGNATURE)));
        let changed = encode(&map(&[("v", Value::Uint(2)),
            ("head_digest", Value::Bytes(vec![20; 32]))])).unwrap();
        assert!(matches!(verify_expected_metadata_with_limit("cpu-handoff-safe-point", &signed,
            resolve, 65536, &changed), Err(DynStatus::REFUSED_BINDING)));
    }
}

#[cfg(test)]
mod bootstrap_contributors_tests {
    use super::*;

    #[test]
    fn bootstrap_contributors_v1_retains_root_domain_and_exact_body() {
        let seed = [71; 32];
        let pubkey = pubkey_of_seed(&seed);
        let body = map(&[("v", Value::Uint(1)), ("trust_basis", Value::Text("genesis".into()))]);
        let expected = encode(&body).unwrap();
        let signed = sign("bootstrap-contributors", &body, &seed).unwrap();
        let resolve = |key: &[u8]| (key == kid(&pubkey)).then_some(pubkey);
        assert_eq!(metadata_version("bootstrap-contributors").unwrap(), 1);
        assert_eq!(verify_expected_metadata_with_limit("bootstrap-contributors", &signed,
            resolve, 65536, &expected).unwrap().body_bytes, expected);
        assert!(matches!(verify("cluster-genesis", &signed, resolve), Err(DynStatus::BAD_SIGNATURE)));
        let changed = encode(&map(&[("v", Value::Uint(1)),
            ("trust_basis", Value::Text("measured-history".into()))])).unwrap();
        assert!(matches!(verify_expected_metadata_with_limit("bootstrap-contributors", &signed,
            resolve, 65536, &changed), Err(DynStatus::REFUSED_BINDING)));
    }
}

#[cfg(test)]
mod canonical_encoding_tests {
    use super::*;

    #[test]
    fn local_publication_size_enforces_full_canonical_headers_and_depth() {
        let bodies = [0, 23, 24, 255, 256, 65535, 65536, 1024 * 1024];
        let mut value = map(&[("dependencies", Value::Array(bodies.into_iter().map(|n|
            map(&[("bytes", Value::Bytes(vec![0xa4; n]))])
        ).collect()))]);
        let raw = encode(&value).unwrap();
        assert_eq!(decode_limited(&raw, raw.len()).unwrap(), value);
        assert_eq!(encode_limited(&value, raw.len()).unwrap(), raw);
        assert_eq!(encode_limited(&value, raw.len() - 1), Err(DynStatus::SIZE_LIMIT));
        assert_eq!(check_encoded_limit(&value, raw.len()), Ok(()));
        assert_eq!(check_encoded_limit(&value, raw.len() - 1), Err(DynStatus::SIZE_LIMIT));
        for _ in 0..8 { value = Value::Array(vec![value]); }
        assert_eq!(encode(&value), Err(DynStatus::BAD_CANONICAL));
        assert_eq!(encode_limited(&value, usize::MAX), Err(DynStatus::BAD_CANONICAL));
        assert_eq!(check_encoded_limit(&value, usize::MAX), Err(DynStatus::BAD_CANONICAL));
    }

    #[test]
    fn encoded_map_heads_and_large_bodies_match_the_complete_input() {
        let names = ["z".to_owned(), "é".to_owned(), "aa".to_owned(), "m".repeat(23),
            "x".repeat(24), "h".repeat(255), "s".repeat(256)];
        let payload = vec![0x5a; 65537];
        let mut terms: Vec<_> = names.iter().rev().enumerate().map(|(index, name)| {
            let value = if index == 0 { Value::Bytes(payload.clone()) } else { Value::Uint(index as u64) };
            (name.clone(), value)
        }).collect();
        let map = Value::Map(terms.iter().cloned().collect());
        terms.sort_by_key(|(key, _)| encode(&Value::Text(key.clone())).unwrap());
        let mut expected = vec![0xa7];
        for (name, value) in &terms {
            expected.extend(encode(&Value::Text(name.clone())).unwrap());
            expected.extend(encode(value).unwrap());
        }
        assert_eq!(encode(&map).unwrap(), expected);
        assert_eq!(decode(&expected).unwrap(), map);
        assert_eq!(check_encoding(&map, &expected), Ok(()));
        let end = expected.len() - 1;
        for index in [0, 1, end - 32768, end] {
            expected[index] ^= 1;
            assert_eq!(check_encoding(&map, &expected), Err(DynStatus::BAD_CANONICAL));
            expected[index] ^= 1;
        }
        assert_eq!(check_encoding(&map, &expected[..end]), Err(DynStatus::BAD_CANONICAL));
        expected.push(0);
        assert_eq!(check_encoding(&map, &expected), Err(DynStatus::BAD_CANONICAL));
    }

    #[test]
    fn map_key_order_uses_the_complete_original_utf8_and_header() {
        for raw in [
            vec![0xa2, 0x61, b'z', 0x00, 0x61, b'z', 0x01],
            vec![0xa2, 0x62, 0xc3, 0xa9, 0x00, 0x62, b'a', b'a', 0x01],
            vec![0xa2, 0x62, b'a', b'a', 0x00, 0x61, b'z', 0x01],
        ] {
            assert_eq!(decode(&raw), Err(DynStatus::BAD_CANONICAL));
        }
    }
}
