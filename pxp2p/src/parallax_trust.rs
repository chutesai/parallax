//! Swarm-independent B2/B3/B4 validators. Returned capabilities have private fields.
use crate::parallax_cbor::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    net::IpAddr,
};
pub const MAX_SKEW: u64 = 5000;
pub const T_STALE: u64 = 60000;
fn u(v: &Value, k: &str) -> Result<u64> {
    v.get(k)?.uint()
}
fn t<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v.get(k)?.text()
}
fn b<'a>(v: &'a Value, k: &str) -> Result<&'a [u8]> {
    v.get(k)?.bytes()
}
fn a<'a>(v: &'a Value, k: &str) -> Result<&'a [Value]> {
    v.get(k)?.array()
}
fn pk(v: &Value, k: &str) -> Result<[u8; 32]> {
    b(v, k)?.try_into().map_err(|_| DynStatus::CERT_INVALID)
}
fn eq(ok: bool, s: DynStatus) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(s)
    }
}
fn id(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
}
fn label(s: &str) -> bool {
    (1..=32).contains(&s.len())
        && s.bytes()
            .all(|x| x.is_ascii_lowercase() || x.is_ascii_digit() || x == b'-')
}
pub fn check_cid(v: &Value) -> Result<()> {
    eq(is_cid(v.bytes()?), DynStatus::RECORD_REJECTED)
}
/// B2.3 half-open certificate window, with overflow-safe comparisons.
pub fn check_lifetime(v: &Value, now: u64, end: &str, max: u64) -> Result<()> {
    let start = u(v, "not_before_unix_ms")?;
    let stop = u(v, end)?;
    eq(stop > start && stop - start <= max, DynStatus::CERT_INVALID)?;
    receipt_time_live(v, now, MAX_SKEW)
}
fn cert_schema(v: &Value, extra: &[&str]) -> Result<()> {
    let mut req = vec![
        "v",
        "serial",
        "subject_pubkey",
        "not_before_unix_ms",
        "not_after_unix_ms",
    ];
    req.extend(extra);
    require_fields(v, &req, &[])?;
    eq(u(v, "serial")? > 0, DynStatus::CERT_INVALID)?;
    pk(v, "subject_pubkey")?;
    Ok(())
}
fn caps(v: &Value, allowed: &[&str], needed: &str) -> Result<()> {
    let xs = a(v, "caps")?;
    check_set(xs)?;
    let mut found = false;
    for x in xs {
        let s = x.text()?;
        eq(allowed.contains(&s), DynStatus::CERT_INVALID)?;
        found |= s == needed;
    }
    eq(found, DynStatus::ROLE_DENIED)
}
/// B1.8.2 fixture key forbidden as an authority in production trust paths.
fn authority(pk: &[u8; 32]) -> Result<()> {
    eq(
        hex::encode(pk) != "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        DynStatus::CERT_INVALID,
    )
}
#[derive(Clone, Debug)]
pub struct Revocations {
    context: EffectContext,
    serials: BTreeSet<(Vec<u8>, u64)>,
    tokens: BTreeSet<(Vec<u8>, String)>,
    roots: BTreeSet<(String, u64, String)>,
}
impl Revocations {
    pub fn empty(context: EffectContext) -> Self {
        Self {
            context,
            serials: BTreeSet::new(),
            tokens: BTreeSet::new(),
            roots: BTreeSet::new(),
        }
    }
    fn cert(&self, issuer: &[u8], serial: u64) -> Result<()> {
        eq(
            !self.serials.contains(&(issuer.to_vec(), serial)),
            DynStatus::REVOKED,
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectContext {
    pub run_genesis_id: String,
    pub run_id: String,
    pub lineage_id: String,
}
impl EffectContext {
    pub fn check(&self, v: &Value) -> Result<()> {
        eq(
            id(&self.run_genesis_id)
                && id(&self.run_id)
                && id(&self.lineage_id)
                && t(v, "run_genesis_id")? == self.run_genesis_id
                && t(v, "run_id")? == self.run_id
                && t(v, "lineage_id")? == self.lineage_id,
            DynStatus::WRONG_RUN,
        )
    }
}
/// Verify full CRL including every root assertion and monotone snapshot contents (B2.2).
pub fn validate_crl(
    bytes: &[u8],
    control: &[u8; 32],
    root: &[u8; 32],
    context: &EffectContext,
    head_time: u64,
    previous: Option<&[u8]>,
) -> Result<Revocations> {
    let doc = verify("crl", bytes, |_| Some(*control))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_genesis_id",
            "run_id",
            "lineage_id",
            "seq",
            "time_unix_ms",
            "revoked",
            "revoked_tokens",
            "root_assertions",
        ],
        &[],
    )?;
    context.check(v)?;
    eq(
        u(v, "seq")? > 0 && u(v, "time_unix_ms")?.abs_diff(head_time) <= MAX_SKEW,
        DynStatus::RECORD_REJECTED,
    )?;
    let mut out = Revocations::empty(context.clone());
    let mut dates = BTreeMap::new();
    for (name, fields) in [
        ("revoked", vec!["issuer_kid", "serial"]),
        ("revoked_tokens", vec!["issuer_kid", "token_id"]),
    ] {
        let rows = a(v, name)?;
        check_iarray(rows, &fields, false)?;
        for row in rows {
            let mut keys = fields.clone();
            keys.push("revoked_unix_ms");
            let m = match row {
                Value::Map(m) => m,
                _ => return Err(DynStatus::RECORD_REJECTED),
            };
            eq(
                m.len() == 3 && keys.iter().all(|k| m.contains_key(*k)),
                DynStatus::RECORD_REJECTED,
            )?;
            let issuer = b(row, "issuer_kid")?.to_vec();
            eq(
                issuer.len() == 34 && issuer.starts_with(&[0x12, 0x20]),
                DynStatus::RECORD_REJECTED,
            )?;
            let date = u(row, "revoked_unix_ms")?;
            if name == "revoked" {
                let serial = u(row, "serial")?;
                eq(serial > 0, DynStatus::RECORD_REJECTED)?;
                out.serials.insert((issuer.clone(), serial));
                dates.insert((issuer, serial), date);
            } else {
                out.tokens.insert((issuer, t(row, "token_id")?.into()));
            }
        }
    }
    for assertion in a(v, "root_assertions")? {
        let r = verify("root-revocation", assertion.bytes()?, |_| Some(*root))?;
        let x = &r.body;
        require_fields(
            x,
            &[
                "v",
                "run_genesis_id",
                "run_id",
                "lineage_id",
                "target_kind",
                "issuer_kid",
                "serial",
                "subject_id",
                "revoked_unix_ms",
            ],
            &[],
        )?;
        context.check(x)?;
        let kind = t(x, "target_kind")?;
        eq(
            ["operator-cert", "control-service-cert"].contains(&kind)
                && b(x, "issuer_kid")? == kid(root)
                && dates.get(&(kid(root), u(x, "serial")?)) == Some(&u(x, "revoked_unix_ms")?),
            DynStatus::RECORD_REJECTED,
        )?;
        out.roots
            .insert((kind.into(), u(x, "serial")?, t(x, "subject_id")?.into()));
    }
    if let Some(old) = previous {
        let prev = verify("crl", old, |_| Some(*control))?;
        context.check(&prev.body)?;
        let old_rev = validate_crl(
            old,
            control,
            root,
            context,
            u(&prev.body, "time_unix_ms")?,
            None,
        )?;
        // C-RC2-21 / B2.2.1: receivers may skip CRL snapshots; an equal
        // sequence is acceptable only for the identical signed bytes.
        // Root-assertion containment uses (issuer_kid, serial). Every assertion
        // above is verified against this root's kid; kind/subject stay in roots
        // for the B2.2.2 certificate check, not the succession identity.
        let seq = u(v, "seq")?;
        let old_seq = u(&prev.body, "seq")?;
        eq(
            seq >= old_seq
                && (seq != old_seq || bytes == old)
                && old_rev.serials.is_subset(&out.serials)
                && old_rev.tokens.is_subset(&out.tokens)
                && old_rev
                    .roots
                    .iter()
                    .all(|(_, serial, _)| out.roots.iter().any(|(_, s, _)| s == serial)),
            DynStatus::RECORD_REJECTED,
        )?;
    }
    // Root-issued authority serials cannot be revoked by a control key alone.
    for (issuer, serial) in &out.serials {
        if *issuer == kid(root) {
            eq(
                out.roots.iter().any(|(_, s, _)| s == serial),
                DynStatus::RECORD_REJECTED,
            )?
        }
    }
    Ok(out)
}
#[derive(Clone, Debug)]
pub struct CertifiedRole {
    pubkey: [u8; 32],
    peer: Vec<u8>,
    operator: String,
    role: String,
    role_cid: Vec<u8>,
    operator_cid: Vec<u8>,
    expires: u64,
    starts: u64,
    run: String,
    issuer: Vec<u8>,
    serial: u64,
    root_issuer: Vec<u8>,
    operator_serial: u64,
}
impl CertifiedRole {
    pub fn peer_id(&self) -> &[u8] {
        &self.peer
    }
    pub fn operator_id(&self) -> &str {
        &self.operator
    }
    pub fn role(&self) -> &str {
        &self.role
    }
}
pub fn validate_role_certificate(
    root: &[u8; 32],
    operator_bytes: &[u8],
    role_bytes: &[u8],
    handshake: &[u8],
    run: &str,
    now: u64,
    revocations: &Revocations,
) -> Result<CertifiedRole> {
    authority(root)?;
    eq(revocations.context.run_id == run, DynStatus::WRONG_RUN)?;
    eq(
        operator_bytes.len() + role_bytes.len() <= 8192,
        DynStatus::SIZE_LIMIT,
    )?;
    let op = verify_with_limit("operator-cert", operator_bytes, |_| Some(*root), 8192)?;
    cert_schema(&op.body, &["operator_id", "caps"])?;
    eq(label(t(&op.body, "operator_id")?), DynStatus::CERT_INVALID)?;
    let operator_pk = pk(&op.body, "subject_pubkey")?;
    authority(&operator_pk)?;
    caps(
        &op.body,
        &["issue-role", "issue-token", "change-membership", "provision-registry", "qualify-owner"],
        "issue-role",
    )?;
    check_lifetime(&op.body, now, "not_after_unix_ms", 180 * 86400000)?;
    let role = verify_with_limit("role-cert", role_bytes, |_| Some(operator_pk), 8192)?;
    let v = &role.body;
    eq(v.has("subject_peer_id"), DynStatus::CERT_INVALID)?;
    cert_schema(v, &["operator_id", "subject_peer_id", "role", "run_id"])?;
    check_lifetime(v, now, "not_after_unix_ms", 30 * 86400000)?;
    let pubkey = pk(v, "subject_pubkey")?;
    eq(
        peer_id(&pubkey) == b(v, "subject_peer_id")? && handshake == b(v, "subject_peer_id")?,
        DynStatus::CERT_INVALID,
    )?;
    eq(
        t(v, "operator_id")? == t(&op.body, "operator_id")?,
        DynStatus::CERT_INVALID,
    )?;
    let name = t(v, "role")?;
    eq(
        ["relay", "control-member", "head-signer", "rendezvous"].contains(&name),
        DynStatus::ROLE_DENIED,
    )?;
    eq(
        t(v, "run_id")? == "*" || id(t(v, "run_id")?),
        DynStatus::CERT_INVALID,
    )?;
    eq(
        t(v, "run_id")? == run || t(v, "run_id")? == "*",
        DynStatus::ROLE_DENIED,
    )?;
    revocations.root_subject(
        "operator-cert",
        u(&op.body, "serial")?,
        t(&op.body, "operator_id")?,
        &kid(root),
    )?;
    revocations.cert(&kid(root), u(&op.body, "serial")?)?;
    revocations.cert(&kid(&operator_pk), u(v, "serial")?)?;
    Ok(CertifiedRole {
        pubkey,
        peer: handshake.to_vec(),
        operator: t(v, "operator_id")?.into(),
        role: name.into(),
        role_cid: role.record_cid(),
        operator_cid: op.record_cid(),
        expires: u(v, "not_after_unix_ms")?.min(u(&op.body, "not_after_unix_ms")?),
        starts: u(v, "not_before_unix_ms")?.max(u(&op.body, "not_before_unix_ms")?),
        run: t(v, "run_id")?.into(),
        issuer: kid(&operator_pk),
        serial: u(v, "serial")?,
        root_issuer: kid(root),
        operator_serial: u(&op.body, "serial")?,
    })
}
#[derive(Clone, Debug)]
pub struct ControlAuthority {
    pubkey: [u8; 32],
    lineage: String,
    cert_cid: Vec<u8>,
    root_issuer: Vec<u8>,
    serial: u64,
    expires: u64,
    starts: u64,
}
pub fn validate_control_certificate(
    root: &[u8; 32],
    bytes: &[u8],
    lineage: &str,
    now: u64,
    revocations: &Revocations,
) -> Result<ControlAuthority> {
    authority(root)?;
    eq(bytes.len() <= 8192, DynStatus::SIZE_LIMIT)?;
    let doc = verify("control-service-cert", bytes, |_| Some(*root))?;
    let v = &doc.body;
    cert_schema(v, &["lineage_id", "caps"])?;
    eq(
        id(lineage) && t(v, "lineage_id")? == lineage,
        DynStatus::CERT_INVALID,
    )?;
    check_lifetime(v, now, "not_after_unix_ms", 180 * 86400000)?;
    for cap in ["sign-head", "issue-token", "issue-join-cert"] {
        caps(v, &["sign-head", "issue-token", "issue-join-cert"], cap)?;
    }
    revocations.root_subject("control-service-cert", u(v, "serial")?, lineage, &kid(root))?;
    revocations.cert(&kid(root), u(v, "serial")?)?;
    let pubkey = pk(v, "subject_pubkey")?;
    authority(&pubkey)?;
    Ok(ControlAuthority {
        pubkey,
        lineage: lineage.into(),
        cert_cid: doc.record_cid(),
        root_issuer: kid(root),
        serial: u(v, "serial")?,
        expires: u(v, "not_after_unix_ms")?,
        starts: u(v, "not_before_unix_ms")?,
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Accept,
    Cache,
    Replace,
}
pub fn check_sequence(seq: u64, bytes: &[u8], stored: Option<(u64, &[u8])>) -> Result<Change> {
    let (n, old) = stored.unwrap_or((0, &[]));
    if seq < n {
        return Err(DynStatus::SEQ_REGRESSION);
    }
    if seq == n {
        return if stored.is_some() && old == bytes {
            Ok(Change::Cache)
        } else {
            Err(DynStatus::PAYLOAD_FORK)
        };
    }
    if seq - n > 1_000_000 {
        return Err(DynStatus::RECORD_REJECTED);
    }
    Ok(if stored.is_some() {
        Change::Replace
    } else {
        Change::Accept
    })
}
#[derive(Clone, Debug)]
pub struct Endpoint {
    pub family: String,
    pub service: String,
    pub transport: String,
    pub multiaddr: Vec<u8>,
    pub backend_network_id: Option<String>,
}
fn backend_id(s: &str) -> bool {
    if s.len() > 64 {
        return false;
    }
    let Some((op, name)) = s.strip_prefix("admin:").and_then(|s| s.split_once('/')) else {
        return false;
    };
    label(op)
        && (1..=32).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
pub fn validate_endpoint(v: &Value) -> Result<Endpoint> {
    require_fields_without_version(
        v,
        &["family", "service", "transport", "multiaddr"],
        &["backend_network_id"],
    )?;
    let family = t(v, "family")?;
    let service = t(v, "service")?;
    let transport = t(v, "transport")?;
    eq(
        ["public", "backend"].contains(&family)
            && ["discovery", "bulk", "etcd"].contains(&service)
            && ["tcp", "quic", "tls"].contains(&transport),
        DynStatus::RECORD_REJECTED,
    )?;
    let addr = b(v, "multiaddr")?;
    validate_multiaddr(addr)?;
    let backend = if family == "backend" {
        let s = t(v, "backend_network_id")?;
        eq(backend_id(s), DynStatus::RECORD_REJECTED)?;
        Some(s.to_string())
    } else {
        eq(!v.has("backend_network_id"), DynStatus::RECORD_REJECTED)?;
        None
    };
    Ok(Endpoint {
        family: family.into(),
        service: service.into(),
        transport: transport.into(),
        multiaddr: addr.to_vec(),
        backend_network_id: backend,
    })
}
fn require_fields_without_version(v: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let m = match v {
        Value::Map(m) => m,
        _ => return Err(DynStatus::RECORD_REJECTED),
    };
    eq(
        required.iter().all(|k| m.contains_key(*k)),
        DynStatus::MISSING_FIELD,
    )?;
    eq(
        m.keys()
            .all(|k| required.contains(&k.as_str()) || optional.contains(&k.as_str())),
        DynStatus::UNKNOWN_FIELD,
    )
}
fn validate_multiaddr(bytes: &[u8]) -> Result<libp2p::Multiaddr> {
    eq(bytes.len() <= 256, DynStatus::RECORD_REJECTED)?;
    eq(!bytes.is_empty(), DynStatus::RECORD_REJECTED)?;
    let addr =
        libp2p::Multiaddr::try_from(bytes.to_vec()).map_err(|_| DynStatus::RECORD_REJECTED)?;
    eq(
        !addr
            .iter()
            .any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)),
        DynStatus::RECORD_REJECTED,
    )?;
    Ok(addr)
}
/// B3.2.4: service-specific configured/advertised intersection; bootstrap is public discovery.
pub fn select_endpoints<'a>(
    trainer: bool,
    bootstrap: bool,
    service: &str,
    local_config: &BTreeSet<String>,
    local: &[Endpoint],
    remote_config: &BTreeSet<String>,
    remote: &'a [Endpoint],
    private_failed: bool,
) -> Result<Vec<&'a Endpoint>> {
    eq(
        !bootstrap || service == "discovery",
        DynStatus::RECORD_REJECTED,
    )?;
    let advertised: BTreeSet<_> = local
        .iter()
        .filter(|e| e.service == service && e.family == "backend")
        .filter_map(|e| e.backend_network_id.as_ref())
        .filter(|id| local_config.contains(*id))
        .collect();
    if !trainer && !bootstrap && !private_failed {
        let private: Vec<_> = remote
            .iter()
            .filter(|e| {
                e.family == "backend"
                    && e.service == service
                    && e.backend_network_id
                        .as_ref()
                        .is_some_and(|id| advertised.contains(id) && remote_config.contains(id))
            })
            .collect();
        if !private.is_empty() {
            return Ok(private);
        }
    }
    Ok(remote
        .iter()
        .filter(|e| e.family == "public" && e.service == service)
        .collect())
}
pub fn authorize_endpoint(trainer: bool, e: &Endpoint) -> Result<()> {
    eq(
        !trainer || e.family != "backend",
        DynStatus::BACKEND_DIAL_FORBIDDEN,
    )
}
#[derive(Clone, Debug)]
pub struct ValidatedPeer {
    pub(crate) doc: Verified,
    roles: Vec<CertifiedRole>,
    expiry: u64,
    change: Change,
}
impl ValidatedPeer {
    pub fn peer_id(&self) -> Result<&[u8]> {
        b(&self.doc.body, "peer_id")
    }
    pub fn sequence(&self) -> Result<u64> {
        u(&self.doc.body, "seq")
    }
    pub fn change(&self) -> Change {
        self.change
    }
    pub fn public_multiaddrs(&self) -> Result<Vec<Vec<u8>>> {
        a(&self.doc.body, "multiaddrs")?
            .iter()
            .map(|v| Ok(v.bytes()?.to_vec()))
            .collect()
    }
}
pub struct PeerValidation<'a> {
    pub handshake: &'a [u8],
    pub context: &'a EffectContext,
    pub now: u64,
    pub min_seq: u64,
    /// Retained for API compatibility; trainer incarnation is validated on the session JoinCertificate.
    pub expected_incarnation: Option<u64>,
    /// Retained for API compatibility; relay capacity comes from the accepted RelayRecord.
    pub relay_capacity_class: Option<&'a str>,
    pub stored: Option<&'a ValidatedPeer>,
    pub roles: &'a [CertifiedRole],
    pub join_certificate: Option<&'a [u8]>,
    pub control: &'a ControlAuthority,
    pub revocations: &'a Revocations,
    pub fenced: BTreeSet<(String, u64)>,
    pub rendezvous_enabled: bool,
    pub protocol_min: u64,
    pub protocol_max: u64,
    pub package_policy: &'a PackagePolicy,
}
pub fn validate_record(bytes: &[u8], c: &PeerValidation<'_>) -> Result<ValidatedPeer> {
    eq(c.revocations.context == *c.context, DynStatus::WRONG_RUN)?;
    let pubkey = pubkey_from_peer_id(c.handshake)?;
    let doc = verify("peer-record", bytes, |_| Some(pubkey))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "peer_id",
            "node_pubkey",
            "seq",
            "expiry_unix_ms",
            "time_unix_ms",
            "roles",
            "role_cert_cids",
            "multiaddrs",
            "protocol_version",
            "package_digest",
            "run_ids",
            "region",
            "capacity_class",
            "load_ppm",
        ],
        &["join_cert_cid", "backend_endpoints"],
    )?;
    eq(
        pk(v, "node_pubkey")? == pubkey && b(v, "peer_id")? == c.handshake,
        DynStatus::CERT_INVALID,
    )?;
    let seq = u(v, "seq")?;
    if let Some(old) = c.stored {
        eq(old.peer_id()? == c.handshake, DynStatus::CERT_INVALID)?;
    }
    let stored = c
        .stored
        .map(|p| Ok((p.sequence()?, p.doc.envelope_bytes.as_slice())))
        .transpose()?;
    let change = check_sequence(seq, bytes, stored)?;
    eq(seq >= c.min_seq, DynStatus::SEQ_REGRESSION)?;
    let time = u(v, "time_unix_ms")?;
    let expiry = u(v, "expiry_unix_ms")?;
    eq(
        expiry >= time && expiry - time <= 600000,
        DynStatus::RECORD_REJECTED,
    )?;
    eq(
        time <= c.now.saturating_add(MAX_SKEW),
        DynStatus::NOT_YET_VALID,
    )?;
    eq(
        (c.now as u128) <= expiry as u128 + MAX_SKEW as u128,
        DynStatus::EXPIRED,
    )?;
    let roles = a(v, "roles")?;
    check_set(roles)?;
    let cids = a(v, "role_cert_cids")?;
    let mut certified = Vec::new();
    let mut index = 0;
    for role in roles {
        let name = role.text()?;
        if name == "trainer" {
            // [DECISION] Review r1 ruling: Stage 1 trainers are clients and publish no peer record.
            return Err(DynStatus::ROLE_DENIED);
        }
        eq(
            ["relay", "control-member", "head-signer", "rendezvous"].contains(&name),
            DynStatus::ROLE_DENIED,
        )?;
        eq(
            name != "rendezvous" || c.rendezvous_enabled,
            DynStatus::ROLE_DENIED,
        )?;
        let cert_cid = cids.get(index).ok_or(DynStatus::ROLE_DENIED)?.bytes()?;
        let cert = c
            .roles
            .iter()
            .find(|r| r.role == name && r.pubkey == pubkey && r.role_cid == cert_cid)
            .ok_or(DynStatus::ROLE_DENIED)?;
        eq(
            (c.now as u128) < cert.expires as u128 + MAX_SKEW as u128,
            DynStatus::EXPIRED,
        )?;
        eq(
            cert.root_issuer == c.control.root_issuer,
            DynStatus::CERT_INVALID,
        )?;
        cert.check(c.now, c.context, c.revocations)?;
        certified.push(cert.clone());
        index += 1;
    }
    eq(index == cids.len(), DynStatus::RECORD_REJECTED)?;
    eq(!v.has("join_cert_cid"), DynStatus::RECORD_REJECTED)?;
    let addrs = a(v, "multiaddrs")?;
    eq(addrs.len() <= 8, DynStatus::RECORD_REJECTED)?;
    for addr in addrs {
        let addr = validate_multiaddr(addr.bytes()?)?;
        for protocol in addr.iter() {
            if let libp2p::multiaddr::Protocol::P2p(pid) = protocol {
                eq(pid.to_bytes() == c.handshake, DynStatus::CERT_INVALID)?;
            }
        }
    }
    if v.has("backend_endpoints") {
        eq(
            certified.iter().any(|r| r.role == "relay"),
            DynStatus::BACKEND_DIAL_FORBIDDEN,
        )?;
        let endpoints = a(v, "backend_endpoints")?;
        eq(endpoints.len() <= 8, DynStatus::RECORD_REJECTED)?;
        for e in endpoints {
            eq(
                validate_endpoint(e)?.family == "backend",
                DynStatus::RECORD_REJECTED,
            )?;
        }
    }
    let runs = a(v, "run_ids")?;
    check_set(runs)?;
    eq(runs.len() <= 8, DynStatus::RECORD_REJECTED)?;
    for run in runs {
        eq(id(run.text()?), DynStatus::RECORD_REJECTED)?;
    }
    eq(
        runs.iter()
            .any(|r| r.text() == Ok(c.context.run_id.as_str())),
        DynStatus::WRONG_RUN,
    )?;
    eq(
        label(t(v, "region")?) && label(t(v, "capacity_class")?) && u(v, "load_ppm")? <= 1000000,
        DynStatus::RECORD_REJECTED,
    )?;
    eq(
        b(v, "package_digest")?.len() == 32,
        DynStatus::RECORD_REJECTED,
    )?;
    let version = u(v, "protocol_version")?;
    eq(version >= c.protocol_min, DynStatus::VERSION_TOO_OLD)?;
    eq(version <= c.protocol_max, DynStatus::VERSION_TOO_NEW)?;
    c.package_policy.check(b(v, "package_digest")?)?;
    Ok(ValidatedPeer {
        doc,
        roles: certified,
        expiry,
        change,
    })
}
pub const DEFAULT_JOIN_CERT_MAX_LIFETIME_MS: u64 = 86_400_000;
pub const MAX_JOIN_CERT_MAX_LIFETIME_MS: u64 = 30 * 86_400_000;

/// Read the signed ``join_cert_max_lifetime_ms`` policy cap from a verified RunObject body.
/// Defaults to 24 hours when omitted; values outside ``1..=30 days`` are rejected.
pub fn join_cert_max_lifetime_from_run_object(run_body: &Value) -> Result<u64> {
    if !run_body.has("join_cert_max_lifetime_ms") {
        return Ok(DEFAULT_JOIN_CERT_MAX_LIFETIME_MS);
    }
    let cap = u(run_body, "join_cert_max_lifetime_ms")?;
    eq(
        (1..=MAX_JOIN_CERT_MAX_LIFETIME_MS).contains(&cap),
        DynStatus::RECORD_REJECTED,
    )?;
    Ok(cap)
}

/// B2.3: `token` must come from validate_join_token with an authorized issuer.
/// Trainers present this credential on the session; they do not publish peer records in Stage 1.
pub fn validate_join_certificate(
    bytes: &[u8],
    node: &[u8; 32],
    ctx: &EffectContext,
    control: &ControlAuthority,
    now: u64,
    crl: &Revocations,
    fenced: &BTreeSet<(String, u64)>,
    token: &Verified,
    run_object_body: &Value,
) -> Result<Verified> {
    let max_lifetime_ms = join_cert_max_lifetime_from_run_object(run_object_body)?;
    control.check(now, crl)?;
    let doc = verify("join-cert", bytes, |_| Some(control.pubkey))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_genesis_id",
            "run_id",
            "lineage_id",
            "serial",
            "participant_id",
            "incarnation",
            "node_pubkey",
            "peer_id",
            "token_id",
            "capacity_class",
            "issued_unix_ms",
            "not_before_unix_ms",
            "expiry_unix_ms",
        ],
        &[],
    )?;
    ctx.check(v)?;
    eq(
        pk(v, "node_pubkey")? == *node
            && t(v, "participant_id")? == participant_id(node)
            && b(v, "peer_id")? == peer_id(node),
        DynStatus::CERT_INVALID,
    )?;
    eq(
        u(v, "incarnation")? > 0
            && u(v, "serial")? > 0
            && u(v, "not_before_unix_ms")? >= u(v, "issued_unix_ms")?
            && u(v, "expiry_unix_ms")? <= u(v, "issued_unix_ms")?.saturating_add(max_lifetime_ms),
        DynStatus::CERT_INVALID,
    )?;
    check_lifetime(v, now, "expiry_unix_ms", max_lifetime_ms)?;
    crl.cert(&kid(&control.pubkey), u(v, "serial")?)?;
    eq(
        !fenced.contains(&(participant_id(node), u(v, "incarnation")?)),
        DynStatus::INCARNATION_STALE,
    )?;
    // Caller supplies an issuer-authorized token; recheck its signature, node binding,
    // window and issuer-keyed revocation against the current CRL.
    eq(token.record == "join-token", DynStatus::CERT_INVALID)?;
    let token = validate_token_binding(
        &token.envelope_bytes,
        &token.signer_pubkey,
        node,
        &ctx.run_id,
        now,
        crl,
    )?;
    eq(
        t(v, "token_id")? == t(&token.body, "token_id")?
            && u(v, "expiry_unix_ms")? <= u(&token.body, "expiry_unix_ms")?,
        DynStatus::CERT_INVALID,
    )?;
    eq(
        t(v, "capacity_class")? == t(&token.body, "capacity_class")?,
        DynStatus::CERT_INVALID,
    )?;
    Ok(doc)
}
/// Caller supplies a previously root-chain-validated issuer with issue-token capability.
pub fn validate_token_binding(
    bytes: &[u8],
    issuer: &[u8; 32],
    node: &[u8; 32],
    run: &str,
    now: u64,
    crl: &Revocations,
) -> Result<Verified> {
    let doc = verify("join-token", bytes, |_| Some(*issuer))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_id",
            "token_id",
            "node_pubkey_digest",
            "not_before_unix_ms",
            "expiry_unix_ms",
            "capacity_class",
        ],
        &[],
    )?;
    eq(t(v, "run_id")? == run, DynStatus::WRONG_RUN)?;
    eq(
        b(v, "node_pubkey_digest")? == sha256(node),
        DynStatus::TOKEN_REJECTED,
    )?;
    check_lifetime(v, now, "expiry_unix_ms", 30 * 86400000)?;
    eq(
        !crl.tokens
            .contains(&(kid(issuer), t(v, "token_id")?.into())),
        DynStatus::REVOKED,
    )?;
    t(v, "capacity_class")?;
    Ok(doc)
}
#[derive(Clone, Debug)]
pub struct LineageChain {
    context: EffectContext,
    generation: u64,
    hops: Vec<Verified>,
    genesis: Verified,
}
fn compute_bound_run_genesis_id(
    run_mode: &str,
    genesis_nonce: &str,
    run_id: &str,
    lineage_id: &str,
) -> Result<String> {
    eq(
        run_mode == "production" || run_mode == "proof",
        DynStatus::RECORD_REJECTED,
    )?;
    eq(
        id(genesis_nonce) && id(run_id) && id(lineage_id),
        DynStatus::RECORD_REJECTED,
    )?;
    let nonce_b = hex::decode(genesis_nonce).map_err(|_| DynStatus::RECORD_REJECTED)?;
    let run_b = hex::decode(run_id).map_err(|_| DynStatus::RECORD_REJECTED)?;
    let lin_b = hex::decode(lineage_id).map_err(|_| DynStatus::RECORD_REJECTED)?;
    let mut preimage = Vec::with_capacity(64 + run_mode.len());
    preimage.extend_from_slice(b"mesh-run-genesis-v3\x00");
    preimage.extend_from_slice(run_mode.as_bytes());
    preimage.push(0);
    preimage.extend_from_slice(&nonce_b);
    preimage.extend_from_slice(&run_b);
    preimage.extend_from_slice(&lin_b);
    let digest = sha256(&preimage);
    Ok(hex::encode(&digest[..16]))
}

pub fn validate_lineage_chain(
    root: &[u8; 32],
    genesis: &[u8],
    successions: &[Vec<u8>],
    run: &str,
) -> Result<LineageChain> {
    authority(root)?;
    let genesis = verify("cluster-genesis", genesis, |_| Some(*root))?;
    let g = &genesis.body;
    let fields = [
            "v",
            "run_genesis_id",
            "run_id",
            "cluster_id",
            "lineage_id",
            "etcd_cluster_id",
            "initial_voters",
            "control_service_cert_cid",
            "created_unix_ms",
        ];
    if matches!(g.get("v"), Ok(&Value::Uint(3))) {
        let mut required = fields.to_vec();
        required.push("run_mode");
        required.push("genesis_nonce");
        require_fields_without_version(g, &required, &["bootstrap_contributors_cid"])?;
        if let Ok(bc) = g.get("bootstrap_contributors_cid") {
            check_cid(bc)?;
        }
        let mode = t(g, "run_mode")?;
        let nonce = t(g, "genesis_nonce")?;
        let expected_rgid =
            compute_bound_run_genesis_id(mode, nonce, t(g, "run_id")?, t(g, "lineage_id")?)?;
        eq(t(g, "run_genesis_id")? == expected_rgid, DynStatus::WRONG_RUN)?;
    } else if matches!(g.get("v"), Ok(&Value::Uint(2))) {
        let mut versioned = fields.to_vec();
        versioned.push("bootstrap_contributors_cid");
        require_fields_without_version(g, &versioned, &[])?;
        check_cid(g.get("bootstrap_contributors_cid")?)?;
    } else {
        // Preserve the original v1 body and every legacy refusal.
        require_fields(g, &fields, &[])?;
    }
    eq(
        t(g, "run_id")? == run && id(run) && id(t(g, "run_genesis_id")?) && id(t(g, "lineage_id")?),
        DynStatus::WRONG_RUN,
    )?;
    check_cid(g.get("control_service_cert_cid")?)?;
    check_set(a(g, "initial_voters")?)?;
    for peer in a(g, "initial_voters")? {
        pubkey_from_peer_id(peer.bytes()?)?;
    }
    t(g, "cluster_id")?;
    t(g, "etcd_cluster_id")?;
    u(g, "created_unix_ms")?;
    eq(successions.len() <= 4, DynStatus::RECORD_REJECTED)?;
    let mut lineage = t(g, "lineage_id")?.to_string();
    let mut cluster = t(g, "cluster_id")?.to_string();
    let mut seen = BTreeSet::from([lineage.clone()]);
    let mut hops = Vec::new();
    for (i, bytes) in successions.iter().enumerate() {
        let s = verify("lineage-succession", bytes, |_| Some(*root))?;
        let v = &s.body;
        require_fields(
            v,
            &[
                "v",
                "run_genesis_id",
                "run_id",
                "cluster_id",
                "predecessor_lineage_id",
                "predecessor_final_seq",
                "predecessor_head_cid",
                "predecessor_head_digest",
                "new_lineage_id",
                "new_generation",
                "successor_cluster_id",
                "reason",
                "terminal_run",
            ],
            &[],
        )?;
        eq(
            t(v, "run_id")? == run && t(v, "run_genesis_id")? == t(g, "run_genesis_id")?,
            DynStatus::WRONG_RUN,
        )?;
        eq(
            t(v, "predecessor_lineage_id")? == lineage
                && t(v, "cluster_id")? == cluster
                && u(v, "new_generation")? == i as u64 + 1
                && id(t(v, "new_lineage_id")?)
                && seen.insert(t(v, "new_lineage_id")?.into())
                && !v.get("terminal_run")?.boolean()?,
            DynStatus::RECORD_REJECTED,
        )?;
        check_cid(v.get("predecessor_head_cid")?)?;
        eq(
            b(v, "predecessor_head_digest")?.len() == 32 && u(v, "predecessor_final_seq")? > 0,
            DynStatus::RECORD_REJECTED,
        )?;
        t(v, "reason")?;
        lineage = t(v, "new_lineage_id")?.into();
        cluster = t(v, "successor_cluster_id")?.into();
        hops.push(s);
    }
    let context = EffectContext {
        run_genesis_id: t(g, "run_genesis_id")?.into(),
        run_id: run.into(),
        lineage_id: lineage,
    };
    Ok(LineageChain {
        context,
        generation: successions.len() as u64,
        hops,
        genesis,
    })
}
impl LineageChain {
    pub fn context(&self) -> &EffectContext {
        &self.context
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadFloor {
    pub run_genesis_id: String,
    pub lineage_id: String,
    pub generation: u64,
    pub seq: u64,
    pub head_cid: Vec<u8>,
}
pub fn compare_head_floor(
    n: &HeadFloor,
    s: Option<&HeadFloor>,
    chain: &LineageChain,
) -> Result<Change> {
    eq(
        n.run_genesis_id == chain.context.run_genesis_id,
        DynStatus::WRONG_RUN,
    )?;
    eq(
        n.lineage_id == chain.context.lineage_id
            && n.generation == chain.generation
            && n.generation <= 4,
        DynStatus::RECORD_REJECTED,
    )?;
    let Some(s) = s else {
        return Ok(Change::Accept);
    };
    eq(n.run_genesis_id == s.run_genesis_id, DynStatus::WRONG_RUN)?;
    if n.lineage_id == s.lineage_id {
        eq(n.generation == s.generation, DynStatus::RECORD_REJECTED)?;
        if n.seq == s.seq {
            return if n.head_cid == s.head_cid {
                Ok(Change::Cache)
            } else {
                Err(DynStatus::HEAD_EQUIVOCATION)
            };
        }
        eq(n.seq > s.seq, DynStatus::HEAD_BELOW_FLOOR)?;
        return Ok(Change::Replace);
    }
    let first = chain
        .hops
        .iter()
        .position(|h| t(&h.body, "predecessor_lineage_id") == Ok(s.lineage_id.as_str()))
        .ok_or(DynStatus::RECORD_REJECTED)?;
    eq(
        s.generation == first as u64
            && n.generation == s.generation + (chain.hops.len() - first) as u64
            && s.seq <= u(&chain.hops[first].body, "predecessor_final_seq")?,
        DynStatus::RECORD_REJECTED,
    )?;
    if s.seq == u(&chain.hops[first].body, "predecessor_final_seq")? {
        eq(
            s.head_cid == b(&chain.hops[first].body, "predecessor_head_cid")?,
            DynStatus::HEAD_EQUIVOCATION,
        )?;
    }
    Ok(Change::Replace)
}
fn fresh(v: &Value, now: u64) -> Result<()> {
    let time = u(v, "time_unix_ms")?;
    eq(time <= now.saturating_add(MAX_SKEW), DynStatus::HEAD_SKEW)?;
    eq(
        (now as u128) <= time as u128 + (T_STALE + MAX_SKEW) as u128,
        DynStatus::HEAD_STALE,
    )
}
fn floor(v: &Value, cid: Vec<u8>) -> Result<HeadFloor> {
    Ok(HeadFloor {
        run_genesis_id: t(v, "run_genesis_id")?.into(),
        lineage_id: t(v, "lineage_id")?.into(),
        generation: u(v, "lineage_generation")?,
        seq: u(v, "seq")?,
        head_cid: cid,
    })
}
pub fn validate_head_pointer(
    bytes: &[u8],
    control: &ControlAuthority,
    chain: &LineageChain,
    now: u64,
    stored: Option<&HeadFloor>,
) -> Result<(Verified, HeadFloor, Change)> {
    let doc = verify("head-pointer", bytes, |_| Some(control.pubkey))?;
    control.live(now)?;
    eq(
        control.lineage == chain.context.lineage_id
            && control.root_issuer == chain.genesis.signer_key_id,
        DynStatus::CERT_INVALID,
    )?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_genesis_id",
            "run_id",
            "lineage_id",
            "lineage_generation",
            "seq",
            "head_cid",
            "time_unix_ms",
        ],
        &["predecessor_lineage_id"],
    )?;
    chain.context.check(v)?;
    check_cid(v.get("head_cid")?)?;
    eq(u(v, "seq")? > 0, DynStatus::RECORD_REJECTED)?;
    if chain.generation > 0 {
        eq(
            t(v, "predecessor_lineage_id")?
                == t(
                    &chain.hops.last().ok_or(DynStatus::RECORD_REJECTED)?.body,
                    "predecessor_lineage_id",
                )?,
            DynStatus::RECORD_REJECTED,
        )?;
    } else {
        eq(!v.has("predecessor_lineage_id"), DynStatus::RECORD_REJECTED)?;
    }
    let f = floor(v, b(v, "head_cid")?.to_vec())?;
    let change = compare_head_floor(&f, stored, chain)?;
    fresh(v, now)?;
    Ok((doc, f, change))
}
#[derive(Clone, Debug)]
pub struct RelayMember {
    role: CertifiedRole,
    record: Value,
}
#[derive(Clone, Debug)]
pub struct ValidatedRelaySet {
    doc: Verified,
    members: BTreeMap<Vec<u8>, RelayMember>,
}
impl ValidatedRelaySet {
    pub fn contains(&self, peer: &[u8]) -> bool {
        self.members.contains_key(peer)
    }
    pub fn peers(&self) -> impl Iterator<Item = &Vec<u8>> {
        self.members.keys()
    }
}
pub fn validate_relay_set(
    bytes: &[u8],
    control: &ControlAuthority,
    ctx: &EffectContext,
    roles: &[CertifiedRole],
    now: u64,
    revocations: &Revocations,
    genesis_chain: Option<&LineageChain>,
) -> Result<ValidatedRelaySet> {
    validate_relay_set_with_genesis_set(bytes, control, ctx, roles, now, revocations, genesis_chain, None)
}

pub fn validate_relay_set_with_genesis_set(
    bytes: &[u8],
    control: &ControlAuthority,
    ctx: &EffectContext,
    roles: &[CertifiedRole],
    now: u64,
    revocations: &Revocations,
    genesis_chain: Option<&LineageChain>,
    genesis_relay_set: Option<&[u8]>,
) -> Result<ValidatedRelaySet> {
    let doc = verify("relay-set", bytes, |_| Some(control.pubkey))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_id",
            "lineage_id",
            "set_seq",
            "run_genesis_id",
            "entries",
        ],
        &[],
    )?;
    ctx.check(v)?;
    eq(u(v, "set_seq")? > 0, DynStatus::RECORD_REJECTED)?;
    // C-RC2-12/25: only the initial set in lineage generation/index 0,
    // signed by the control key pinned by the root-verified ClusterGenesis.
    // No caller boolean, unpersisted memory, or set_seq alone can authorize the exemption.
    let genesis_chain_valid = if let Some(chain) = genesis_chain {
        chain.generation == 0
            && chain.context == *ctx
            && chain.genesis.signer_key_id == control.root_issuer
            && b(&chain.genesis.body, "control_service_cert_cid")? == control.cert_cid
    } else {
        false
    };
    let genesis = genesis_chain_valid && u(v, "set_seq")? == 1;
    let initial_voters: BTreeSet<&[u8]> = if genesis_chain_valid {
        a(&genesis_chain.unwrap().genesis.body, "initial_voters")?
            .iter()
            .filter_map(|x| x.bytes().ok())
            .collect()
    } else {
        BTreeSet::new()
    };
    // Verify optional signed set_seq==1 genesis relay set against the root-pinned
    // control key so non-voter genesis relays keep their T-57 probe exemption
    // deterministically across restarts and late first-connects without local memory (N2).
    // When genesis_chain_valid is false (e.g. lineage generation > 0 after a succession),
    // ignore any held genesis_relay_set rather than rejecting the relay set; the T-57
    // exemption is simply withheld so every entry must carry probe_receipts_cid (T1).
    let mut verified_genesis_peers: BTreeSet<Vec<u8>> = BTreeSet::new();
    if genesis_chain_valid {
        if let Some(genesis_raw) = genesis_relay_set {
            let gdoc = verify("relay-set", genesis_raw, |_| Some(control.pubkey))?;
            let gv = &gdoc.body;
            require_fields(
                gv,
                &[
                    "v",
                    "run_id",
                    "lineage_id",
                    "set_seq",
                    "run_genesis_id",
                    "entries",
                ],
                &[],
            )?;
            ctx.check(gv)?;
            eq(u(gv, "set_seq")? == 1, DynStatus::RECORD_REJECTED)?;
            let g_entries = a(gv, "entries")?;
            check_iarray(g_entries, &["peer_id"], false)?;
            let all_voters_in_genesis = a(&genesis_chain.unwrap().genesis.body, "initial_voters")?
                .iter()
                .all(|voter| g_entries.iter().any(|r| r.get("peer_id") == Ok(voter)));
            if all_voters_in_genesis {
                for gr in g_entries {
                    if t(gr, "status").ok() == Some("active") && u(gr, "term").ok() == Some(1) {
                        if let Ok(gp) = b(gr, "peer_id") {
                            pubkey_from_peer_id(gp)?;
                            verified_genesis_peers.insert(gp.to_vec());
                        }
                    }
                }
            }
        }
    }
    let entries = a(v, "entries")?;
    if genesis && entries.iter().any(|r| !r.has("probe_receipts_cid")) {
        for voter in a(&genesis_chain.unwrap().genesis.body, "initial_voters")? {
            eq(
                entries.iter().any(|r| r.get("peer_id") == Ok(voter)),
                DynStatus::CERT_INVALID,
            )?;
        }
    }
    check_iarray(entries, &["peer_id"], false)?;
    let mut members = BTreeMap::new();
    let mut operator_certificates = BTreeMap::new();
    for r in entries {
        require_fields(
            r,
            &[
                "v",
                "relay_id",
                "peer_id",
                "role_cert_cid",
                "certificates",
                "operator_id",
                "region",
                "failure_domain",
                "public_endpoints",
                "configured_backend_network_ids",
                "capacity_slots",
                "capacity_bps",
                "package_digest",
                "protocols",
                "status",
                "term",
                "peer_seq",
            ],
            &["backend_endpoints", "gone_reason", "probe_receipts_cid"],
        )?;
        let peer = b(r, "peer_id")?;
        pubkey_from_peer_id(peer)?;
        eq(
            t(r, "relay_id")? == hex::encode(peer)
                && t(r, "status")? == "active"
                && !r.has("gone_reason"),
            DynStatus::RECORD_REJECTED,
        )?;
        let role_cid = b(r, "role_cert_cid")?;
        let role = roles
            .iter()
            .find(|c| c.role == "relay" && c.peer == peer && c.role_cid == role_cid)
            .ok_or(DynStatus::ROLE_DENIED)?;
        eq(
            t(r, "operator_id")? == role.operator
                && (now as u128) < role.expires as u128 + MAX_SKEW as u128,
            DynStatus::CERT_INVALID,
        )?;
        eq(
            role.root_issuer == control.root_issuer,
            DynStatus::CERT_INVALID,
        )?;
        role.check(now, ctx, revocations)?;
        if let Some(previous) =
            operator_certificates.insert(role.operator.clone(), role.operator_cid.clone())
        {
            eq(previous == role.operator_cid, DynStatus::CERT_INVALID)?;
        }
        let certs = a(r, "certificates")?;
        for c in certs {
            check_cid(c)?;
        }
        eq(
            certs.contains(&Value::Bytes(role.role_cid.clone()))
                && certs.contains(&Value::Bytes(role.operator_cid.clone())),
            DynStatus::CERT_INVALID,
        )?;
        if r.has("probe_receipts_cid") {
            check_cid(r.get("probe_receipts_cid")?)?;
        } else {
            // T-57 genesis relays installed at term 1 omit probe_receipts_cid.
            // When runtime relay joins/leaves advance set_seq > 1 (F12 / N2), untouched
            // term-1 genesis peers pinned by cluster_genesis.initial_voters or by a
            // cryptographically verified, root-pinned set_seq==1 genesis relay-set retain
            // their T-57 exemption, while any unlisted or term>=2 relay requires probes.
            let exempt = u(r, "term")? == 1
                && (genesis
                    || (genesis_chain_valid
                        && (initial_voters.contains(peer)
                            || verified_genesis_peers.contains(peer))));
            eq(exempt, DynStatus::MISSING_FIELD)?;
        }
        eq(
            label(t(r, "region")?)
                && !t(r, "failure_domain")?.is_empty()
                && (1..=10000).contains(&u(r, "capacity_slots")?)
                && u(r, "capacity_bps")? > 0
                && u(r, "term")? > 0
                && u(r, "peer_seq")? > 0
                && b(r, "package_digest")?.len() == 32,
            DynStatus::RECORD_REJECTED,
        )?;
        let public = a(r, "public_endpoints")?;
        eq((1..=8).contains(&public.len()), DynStatus::RECORD_REJECTED)?;
        for e in public {
            eq(
                validate_endpoint(e)?.family == "public",
                DynStatus::RECORD_REJECTED,
            )?;
        }
        let ids = a(r, "configured_backend_network_ids")?;
        check_set(ids)?;
        for i in ids {
            eq(backend_id(i.text()?), DynStatus::RECORD_REJECTED)?;
        }
        if r.has("backend_endpoints") {
            let backend = a(r, "backend_endpoints")?;
            eq(backend.len() <= 8, DynStatus::RECORD_REJECTED)?;
            for e in backend {
                let e = validate_endpoint(e)?;
                eq(
                    e.family == "backend"
                        && ids.contains(&Value::Text(
                            e.backend_network_id.ok_or(DynStatus::RECORD_REJECTED)?,
                        )),
                    DynStatus::RECORD_REJECTED,
                )?;
            }
        }
        let protocols = a(r, "protocols")?;
        check_set(protocols)?;
        for p in protocols {
            eq(
                PROTOCOL_IDS.contains(&p.text()?),
                DynStatus::RECORD_REJECTED,
            )?;
        }
        members.insert(
            peer.to_vec(),
            RelayMember {
                role: role.clone(),
                record: r.clone(),
            },
        );
    }
    Ok(ValidatedRelaySet { doc, members })
}
pub const PROTOCOL_IDS: &[&str] = &[
    "/parallax/kad/1.0.0",
    "/parallax/id/1.0.0",
    "/parallax/peer-record/1.0.0",
    "/parallax/head-fetch/1.0.0",
    "/parallax/blob/1.0.0",
    "/parallax/bootstrap/1.0.0",
];
pub fn check_diversity(set: &ValidatedRelaySet, served_by: &BTreeSet<Vec<u8>>) -> Result<bool> {
    let ops: BTreeSet<_> = set
        .members
        .values()
        .map(|m| m.role.operator.as_str())
        .collect();
    let served_ops: BTreeSet<_> = served_by
        .iter()
        .filter_map(|p| set.members.get(p))
        .map(|m| m.role.operator.as_str())
        .collect();
    eq(
        served_ops.len() >= if ops.len() >= 2 { 2 } else { 1 },
        DynStatus::DIVERSITY_UNMET,
    )?;
    Ok(ops.len() < 2)
}
/// Verified blob lookup: a missing or tampered dependency never becomes an empty value.
pub fn fetch_cid<'a>(
    blobs: &'a BTreeMap<Vec<u8>, Vec<u8>>,
    reference: &[u8],
    cap: usize,
) -> Result<&'a [u8]> {
    eq(is_cid(reference), DynStatus::RECORD_REJECTED)?;
    let bytes = blobs.get(reference).ok_or(DynStatus::RECORD_REJECTED)?;
    eq(bytes.len() <= cap, DynStatus::SIZE_LIMIT)?;
    eq(cid(bytes) == reference, DynStatus::RECORD_REJECTED)?;
    Ok(bytes)
}
fn decimal_partition(p: &str) -> bool {
    !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && (p == "0" || !p.starts_with('0'))
}
pub fn validate_snapshot(bytes: &[u8]) -> Result<Value> {
    let v = decode_limited(bytes, 1024 * 1024)?;
    let rows = v.array()?;
    check_iarray(rows, &["domain", "partition", "k"], false)?;
    for row in rows {
        require_fields_without_version(row, &["domain", "partition", "k", "row"], &[])?;
        eq(
            [
                "services",
                "relays",
                "members",
                "grants",
                "ownership",
                "placement",
            ]
            .contains(&t(row, "domain")?)
                && decimal_partition(t(row, "partition")?)
                && !t(row, "k")?.is_empty(),
            DynStatus::RECORD_REJECTED,
        )?;
        decode(b(row, "row")?)?;
    }
    Ok(v)
}
const COMMITMENTS: &[&str] = &[
    "relay_set_cid",
    "run_object_cid",
    "crl_cid",
    "voter_list_cid",
    "policy_cid",
    "own_snapshot_cid",
    "home_snapshot_cid",
    "tile_snapshot_cid",
    "mbox_snapshot_cid",
    "participant_term_snapshot_cid",
    "fence_snapshot_cid",
    "xfer_snapshot_cid",
];
/// Other packages own RunObject, VoterList, PolicyCopy, and quorum row schemas.
/// Their checker must reject unsupported schemas and authenticate signed dependency envelopes
/// (passed as decoded envelopes for dependency-vector entries). No default success exists.
pub trait ClosureSchemas {
    fn validate(&self, record: &str, value: &Value) -> Result<()>;

    fn validate_dependency(&self, record: &str, raw: &[u8]) -> Result<()> {
        self.validate(record, &closure_schema_value(record, raw)?)
    }
}

/// E frames and full N states keep their existing binary wire formats.
/// Preserve their exact bytes for the owning validator. Other dependency
/// records retain strict canonical CBOR decoding.
pub fn closure_schema_value(record: &str, raw: &[u8]) -> Result<Value> {
    if matches!(record, "evl-frame" | "faa-full-state") {
        eq(raw.len() > 4 && raw.len() <= 1024 * 1024, DynStatus::RECORD_REJECTED)?;
        Ok(Value::Bytes(raw.to_vec()))
    } else if record == "native-checkpoint-metadata-part" {
        eq(!raw.is_empty() && raw.len() <= 512 << 10, DynStatus::RECORD_REJECTED)?;
        Ok(Value::Bytes(raw.to_vec()))
    } else if matches!(record, "productive-mask" | "faa-packet-data") {
        eq(!raw.is_empty() && raw.len() <= 1024 * 1024, DynStatus::RECORD_REJECTED)?;
        Ok(Value::Bytes(raw.to_vec()))
    } else {
        decode(raw)
    }
}
pub struct HeadValidation<'a> {
    pub root: &'a [u8; 32],
    pub control: &'a ControlAuthority,
    pub chain: &'a LineageChain,
    pub now: u64,
    pub floor: Option<&'a HeadFloor>,
    pub previous: Option<&'a ValidatedHead>,
    pub relay_set: &'a ValidatedRelaySet,
    pub served_by: &'a BTreeSet<Vec<u8>>,
    pub blobs: &'a BTreeMap<Vec<u8>, Vec<u8>>,
    pub schemas: &'a dyn ClosureSchemas,
    pub evidence: &'a EquivocationTracker,
}
#[derive(Clone, Debug)]
pub struct ValidatedHead {
    doc: Verified,
    pub floor: HeadFloor,
    pub single_operator: bool,
    pub change: Change,
}
impl ValidatedHead {
    pub fn envelope_bytes(&self) -> &[u8] {
        &self.doc.envelope_bytes
    }
}
type DependencyExporters = BTreeMap<Vec<u8>, BTreeSet<(String, String)>>;

fn dependency_row_exporters(snapshot: &Value) -> Result<DependencyExporters> {
    // These are the exact CID-checked snapshots of the already validated
    // predecessor and current head, never attribution supplied by a caller.
    let mut result: DependencyExporters = BTreeMap::new();
    for row in snapshot.array()? {
        let source = (t(row, "domain")?.to_owned(), t(row, "partition")?.to_owned());
        let raw = b(row, "row")?;
        result.entry(cid(raw)).or_default().insert(source.clone());
        if let Value::Map(fields) = decode(raw)? {
            // The authenticated aggregation retention schema names its
            // reference `cid`, rather than `_cid`. Its digest must agree;
            // arbitrary maps/other prefixes never gain this attribution.
            let aggregation_root = matches!(source.0.as_str(), "ownership" | "services")
                && t(row, "k")?.starts_with("root/aggregation/")
                && fields.get("root_kind").is_some_and(|value| value.text() == Ok("aggregation"))
                && fields.get("cid").and_then(|value| value.bytes().ok()).is_some_and(|reference|
                    is_cid(reference) && fields.get("source_decision")
                        .is_some_and(|value| value.bytes() == Ok(&reference[4..])));
            for (key, value) in fields {
                if !(key.ends_with("_cid") || key.ends_with("_cids") || key == "dependencies"
                        || key == "cid" && aggregation_root) {
                    continue;
                }
                let candidates = match &value {
                    Value::Array(values) if key.ends_with("_cids") => values.as_slice(),
                    _ => std::slice::from_ref(&value),
                };
                for candidate in candidates {
                    if let Value::Bytes(raw) = candidate {
                        if is_cid(raw) {
                            result.entry(raw.clone()).or_default().insert(source.clone());
                        }
                    }
                }
            }
        }
    }
    Ok(result)
}

fn dependency_fixed_exporters(result: &mut DependencyExporters, head: &Value, deps: &Value,
    blobs: &BTreeMap<Vec<u8>, Vec<u8>>) -> Result<()> {
    for (field, domain) in [("relay_set_cid", "relays"), ("run_object_cid", "services"),
        ("crl_cid", "services"), ("voter_list_cid", "services")] {
        result.entry(b(head, field)?.to_vec()).or_default().insert((domain.into(), "0".into()));
    }
    let head_crl = b(head, "crl_cid")?;
    if let Ok(items) = deps.array() {
        for dep in items {
            if t(dep, "record").ok() == Some("qualified-issuer-source") {
                if let Ok(c) = b(dep, "cid") {
                    if let Some(raw) = blobs.get(c) {
                        if let Ok(env) = open_envelope(raw) {
                            if let Ok(body_bytes) = b(&env, "body") {
                                if let Ok(body) = decode(body_bytes) {
                                    if b(&body, "crl_cid").ok() == Some(head_crl) {
                                        result.entry(c.to_vec()).or_default().insert(("services".into(), "0".into()));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Fixed policy roots come only from the original signed RunObject cited
    // by this authenticated head. Referencing rows add constraints to them.
    let run_env = open_envelope(fetch_cid(blobs, b(head, "run_object_cid")?, 256 * 1024)?)?;
    let run = decode(b(&run_env, "body")?)?;
    if u(&run, "v")? == 2 {
        let source = ("services".to_owned(), "0".to_owned());
        for field in ["capability_limits", "cluster_map_cid", "route_map_cid", "rate_limits"] {
            result.entry(b(&run, field)?.to_vec()).or_default().insert(source.clone());
        }
        for field in ["shape_cid", "recipe_cid"] {
            result.entry(b(run.get("model")?, field)?.to_vec()).or_default().insert(source.clone());
        }
        for field in ["cluster_geneses_cid", "bootstrap_contributors_cid"] {
            if let Ok(value) = run.get(field) {
                result.entry(value.bytes()?.to_vec()).or_default().insert(source.clone());
            }
        }
        if let Ok(policy) = run.get("recompute_policy") {
            if let Ok(value) = policy.get("certification_cid") {
                result.entry(value.bytes()?.to_vec()).or_default().insert(source);
            }
        }
    }
    Ok(())
}

fn dependency_successor(previous: &Value, current: &Value, old_sources: &Value,
    new_sources: &Value, lineage: &str,
    exporters: Option<(&DependencyExporters, &DependencyExporters)>) -> Result<()> {
    let pairs: BTreeSet<_> = current.array()?.iter()
        .map(|d| Ok((b(d, "cid")?, t(d, "record")?))).collect::<Result<_>>()?;
    let revisions = |vector: &Value| -> Result<BTreeMap<(String, String), u64>> {
        let mut result = BTreeMap::new();
        for source in vector.array()? {
            if t(source, "lineage_id")? == lineage {
                result.insert((t(source, "domain")?.into(), t(source, "partition")?.into()), u(source, "revision")?);
            }
        }
        Ok(result)
    };
    let old_revisions = revisions(old_sources)?;
    let new_revisions = revisions(new_sources)?;
    for dependency in previous.array()? {
        let digest = b(dependency, "cid")?;
        let record = t(dependency, "record")?;
        if pairs.contains(&(digest, record)) { continue; }
        let sources = if let Some((old, _)) = exporters {
            old.get(digest).cloned().ok_or(DynStatus::RECORD_REJECTED)?
        } else {
            let domain = match record {
                "relay-set" => "relays",
                "run-object" | "crl" | "voter-list" => "services",
                _ => return Err(DynStatus::RECORD_REJECTED),
            };
            BTreeSet::from([(domain.to_owned(), "0".to_owned())])
        };
        eq(!sources.is_empty(), DynStatus::RECORD_REJECTED)?;
        for source in sources {
            let old = old_revisions.get(&source).ok_or(DynStatus::RECORD_REJECTED)?;
            let new = new_revisions.get(&source).ok_or(DynStatus::RECORD_REJECTED)?;
            eq(new > old, DynStatus::RECORD_REJECTED)?;
            let replacement = current.array()?.iter().any(|entry| {
                if t(entry, "record").ok() != Some(record) { return false; }
                match exporters {
                    Some((_, current)) => b(entry, "cid").ok()
                        .and_then(|digest| current.get(digest)).is_some_and(|sources| sources.contains(&source)),
                    None => true,
                }
            });
            eq(replacement, DynStatus::RECORD_REJECTED)?;
        }
    }
    Ok(())
}

pub fn validate_control_head(bytes: &[u8], c: &HeadValidation<'_>) -> Result<ValidatedHead> {
    let doc = verify("control-head", bytes, |_| Some(c.control.pubkey))?;
    let v = &doc.body;
    let mut req = vec![
        "v",
        "run_genesis_id",
        "run_id",
        "lineage_id",
        "lineage_generation",
        "seq",
        "predecessor_digest",
        "time_unix_ms",
        "signer_key_id",
        "head_bundle_cid",
        "single_region",
    ];
    req.extend(COMMITMENTS);
    require_fields(v, &req, &[])?;
    c.chain.context.check(v)?;
    eq(
        c.control.lineage == c.chain.context.lineage_id
            && b(v, "signer_key_id")? == kid(&c.control.pubkey)
            && b(v, "predecessor_digest")?.len() == 32
            && u(v, "seq")? > 0,
        DynStatus::CERT_INVALID,
    )?;
    v.get("single_region")?.boolean()?;
    if c.chain.generation == 0 {
        eq(
            b(&c.chain.genesis.body, "control_service_cert_cid")? == c.control.cert_cid,
            DynStatus::CERT_INVALID,
        )?;
    }
    eq(
        !c.evidence.disqualified(&doc.record_cid()),
        DynStatus::HEAD_EQUIVOCATION,
    )?;
    let head_floor = floor(v, doc.record_cid())?;
    let change = compare_head_floor(&head_floor, c.floor, c.chain)?;
    if let Some(old) = c.previous {
        if head_floor.lineage_id == old.floor.lineage_id && head_floor.seq == old.floor.seq {
            eq(
                bytes == old.doc.envelope_bytes,
                DynStatus::HEAD_EQUIVOCATION,
            )?;
        }
        if head_floor.lineage_id == old.floor.lineage_id
            && old.floor.seq.checked_add(1) == Some(head_floor.seq)
        {
            eq(
                b(v, "predecessor_digest")? == sha256(&old.doc.body_bytes),
                DynStatus::RECORD_REJECTED,
            )?;
        }
    }
    if head_floor.seq == 1 {
        eq(
            b(v, "predecessor_digest")? == [0; 32],
            DynStatus::RECORD_REJECTED,
        )?;
    }
    fresh(v, c.now)?;
    eq(
        c.control.root_issuer == kid(c.root),
        DynStatus::CERT_INVALID,
    )?;
    eq(
        b(v, "relay_set_cid")? == c.relay_set.doc.record_cid(),
        DynStatus::RECORD_REJECTED,
    )?;
    c.chain.context.check(&c.relay_set.doc.body)?;
    for (field, record) in [
        ("run_object_cid", "run-object"),
        ("voter_list_cid", "voter-list"),
        ("crl_cid", "crl"),
    ] {
        let blob = fetch_cid(c.blobs, b(v, field)?, 256 * 1024)?;
        let dep = verify(record, blob, |_| Some(c.control.pubkey))?;
        c.chain.context.check(&dep.body)?;
        if record == "crl" {
            let previous_crl = if let Some(old) = c.previous {
                if old.floor.lineage_id == c.chain.context.lineage_id
                    && b(&old.doc.body, "crl_cid")? != b(v, "crl_cid")?
                {
                    Some(fetch_cid(
                        c.blobs,
                        b(&old.doc.body, "crl_cid")?,
                        256 * 1024,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            let crl = validate_crl(
                blob,
                &c.control.pubkey,
                c.root,
                &c.chain.context,
                u(v, "time_unix_ms")?,
                previous_crl,
            )?;
            c.control.check(c.now, &crl)?;
            for member in c.relay_set.members.values() {
                member.role.check(c.now, &c.chain.context, &crl)?;
            }
        } else {
            c.schemas.validate(record, &dep.body)?;
            if record == "run-object" && matches!(c.chain.genesis.body.get("v"), Ok(&Value::Uint(3))) {
                let gmode = t(&c.chain.genesis.body, "run_mode")?;
                let is_prod_ro = matches!(dep.body.get("production_launch"), Ok(&Value::Bool(true)));
                let is_proof_ro = matches!(dep.body.get("proof_run"), Ok(&Value::Bool(true)));
                if gmode == "production" {
                    eq(is_prod_ro && !is_proof_ro, DynStatus::REFUSED_POLICY)?;
                } else if gmode == "proof" {
                    eq(!is_prod_ro, DynStatus::REFUSED_POLICY)?;
                }
            }
        }
    }
    let policy = decode(fetch_cid(c.blobs, b(v, "policy_cid")?, 65536)?)?;
    c.schemas.validate("policy-copy", &policy)?;
    eq(
        b(&policy, "run_object_cid")? == b(v, "run_object_cid")?,
        DynStatus::RECORD_REJECTED,
    )?;
    for f in &COMMITMENTS[5..] {
        let rows = validate_snapshot(fetch_cid(c.blobs, b(v, f)?, 1024 * 1024)?)?;
        for row in rows.array()? {
            c.schemas.validate(f, row)?;
        }
    }
    let bundle = decode(fetch_cid(c.blobs, b(v, "head_bundle_cid")?, 65536)?)?;
    require_fields(
        &bundle,
        &[
            "v",
            "seq",
            "snapshot_commitments",
            "snapshot_cid",
            "snapshot_count",
            "source_vector_cid",
            "dependency_vector_cid",
            "coherent_policy_generation",
        ],
        &[],
    )?;
    eq(
        u(&bundle, "seq")? == head_floor.seq
            && u(&bundle, "coherent_policy_generation")? == u(&policy, "policy_seq")?,
        DynStatus::RECORD_REJECTED,
    )?;
    let commitments = bundle.get("snapshot_commitments")?;
    require_fields_without_version(commitments, COMMITMENTS, &[])?;
    for f in COMMITMENTS {
        eq(commitments.get(f)? == v.get(f)?, DynStatus::RECORD_REJECTED)?;
    }
    let snapshot = validate_snapshot(fetch_cid(
        c.blobs,
        b(&bundle, "snapshot_cid")?,
        1024 * 1024,
    )?)?;
    for row in snapshot.array()? {
        c.schemas.validate("snapshot-row", row)?;
    }
    eq(
        snapshot.array()?.len() as u64 == u(&bundle, "snapshot_count")?,
        DynStatus::RECORD_REJECTED,
    )?;
    let sources = decode(fetch_cid(c.blobs, b(&bundle, "source_vector_cid")?, 65536)?)?;
    check_iarray(
        sources.array()?,
        &["domain", "partition", "lineage_id"],
        false,
    )?;
    for src in sources.array()? {
        require_fields_without_version(
            src,
            &["domain", "partition", "lineage_id", "revision", "digest"],
            &[],
        )?;
        eq(
            id(t(src, "lineage_id")?)
                && t(src, "partition")? == "0"
                && b(src, "digest")?.len() == 32,
            DynStatus::RECORD_REJECTED,
        )?;
        u(src, "revision")?;
        eq(
            [
                "services",
                "members",
                "ownership",
                "placement",
                "relays",
                "grants",
            ]
            .contains(&t(src, "domain")?),
            DynStatus::RECORD_REJECTED,
        )?;
    }
    let dependencies = decode(fetch_cid(
        c.blobs,
        b(&bundle, "dependency_vector_cid")?,
        65536,
    )?)?;
    check_iarray(dependencies.array()?, &["cid"], false)?;
    for dep in dependencies.array()? {
        require_fields_without_version(dep, &["cid", "record"], &[])?;
        eq(
            b(dep, "cid")? != b(v, "head_bundle_cid")?
                && b(dep, "cid")? != doc.record_cid()
                && b(dep, "cid")? != b(&bundle, "dependency_vector_cid")?,
            DynStatus::RECORD_REJECTED,
        )?;
        let blob = fetch_cid(c.blobs, b(dep, "cid")?, 1024 * 1024)?;
        c.schemas.validate_dependency(t(dep, "record")?, blob)?;
    }
    if let Some(old) = c.previous {
        let old_bundle = decode(fetch_cid(
            c.blobs,
            b(&old.doc.body, "head_bundle_cid")?,
            65536,
        )?)?;
        let old_sources = decode(fetch_cid(
            c.blobs,
            b(&old_bundle, "source_vector_cid")?,
            65536,
        )?)?;
        compatible_sources(&old_sources, &sources, c.chain)?;
        let old_deps = decode(fetch_cid(
            c.blobs,
            b(&old_bundle, "dependency_vector_cid")?,
            65536,
        )?)?;
        // V2 attributes every replacement to its authenticated source rows.
        // A source reference adds a constraint; it never guesses partition 0
        // or authorizes a drop from another exporting partition.
        let run_env = open_envelope(fetch_cid(c.blobs, b(v, "run_object_cid")?, 256 * 1024)?)?;
        let run = decode(b(&run_env, "body")?)?;
        if u(&run, "v")? == 2 {
            let old_snapshot = validate_snapshot(fetch_cid(c.blobs,
                b(&old_bundle, "snapshot_cid")?, 1024 * 1024)?)?;
            let mut previous = dependency_row_exporters(&old_snapshot)?;
            let mut current = dependency_row_exporters(&snapshot)?;
            dependency_fixed_exporters(&mut previous, &old.doc.body, &old_deps, c.blobs)?;
            dependency_fixed_exporters(&mut current, v, &dependencies, c.blobs)?;
            dependency_successor(&old_deps, &dependencies, &old_sources, &sources,
                &head_floor.lineage_id, Some((&previous, &current)))?;
        } else {
            dependency_successor(&old_deps, &dependencies, &old_sources, &sources,
                &head_floor.lineage_id, None)?;
        }
    }
    let single_operator = check_diversity(c.relay_set, c.served_by)?;
    Ok(ValidatedHead {
        doc,
        floor: head_floor,
        single_operator,
        change,
    })
}
/// Stateful evidence is updated even on rejection. X2 must persist this before adoption.
#[derive(Default, Debug)]
pub struct EquivocationTracker {
    seen: BTreeMap<(String, String, u64, String), Vec<u8>>,
    pub evidence: Vec<(Vec<u8>, Vec<u8>)>,
    disqualified: BTreeSet<Vec<u8>>,
}
impl EquivocationTracker {
    pub fn observe(&mut self, head: &Verified) -> Result<()> {
        eq(
            ["control-head", "head-pointer"].contains(&head.record.as_str()),
            DynStatus::RECORD_REJECTED,
        )?;
        let key = (
            t(&head.body, "run_genesis_id")?.into(),
            t(&head.body, "lineage_id")?.into(),
            u(&head.body, "seq")?,
            head.record.clone(),
        );
        let candidate = if head.record == "head-pointer" {
            b(&head.body, "head_cid")?.to_vec()
        } else {
            head.record_cid()
        };
        if let Some(old) = self.seen.get(&key) {
            let old_cid = if head.record == "head-pointer" {
                let envelope = open_envelope(old)?;
                let body = decode(b(&envelope, "body")?)?;
                b(&body, "head_cid")?.to_vec()
            } else {
                cid(old)
            };
            if old_cid != candidate {
                self.disqualified.insert(old_cid);
                self.disqualified.insert(candidate.clone());
                self.evidence
                    .push((old.clone(), head.envelope_bytes.clone()));
                return Err(DynStatus::HEAD_EQUIVOCATION);
            }
        } else {
            self.seen.insert(key, head.envelope_bytes.clone());
        }
        eq(
            !self.disqualified.contains(&candidate),
            DynStatus::HEAD_EQUIVOCATION,
        )
    }
    pub fn disqualified(&self, cid: &[u8]) -> bool {
        self.disqualified.contains(cid)
    }
    pub fn fallback<'a>(
        &self,
        history: &'a [ValidatedHead],
        lineage: &str,
        conflict_seq: u64,
        now: u64,
    ) -> Option<&'a ValidatedHead> {
        history
            .iter()
            .filter(|h| {
                h.floor.lineage_id == lineage
                    && h.floor.seq < conflict_seq
                    && !self.disqualified(&h.floor.head_cid)
                    && fresh(&h.doc.body, now).is_ok()
            })
            .max_by_key(|h| h.floor.seq)
    }
}
#[derive(Clone, Debug)]
pub struct BucketEntry {
    pub peer: Vec<u8>,
    pub ip: IpAddr,
    pub operator: String,
}
/// B4.3 only grants insertion for a signed public address of a certified RelaySet member.
/// [DECISION] DNS addresses are rejected at the IP bucket gate until X2 supplies pinned DNS resolution.
/// [DECISION] A full bucket refuses the candidate rather than displacing an existing operator.
pub fn gated_add_address(
    peer: &ValidatedPeer,
    handshake: &[u8],
    address: &[u8],
    set: &ValidatedRelaySet,
    bucket: &[BucketEntry],
    now: u64,
    revocations: &Revocations,
) -> Result<BucketEntry> {
    let pid = peer.peer_id()?;
    eq(pid == handshake, DynStatus::CERT_INVALID)?;
    eq(
        (now as u128) <= peer.expiry as u128 + MAX_SKEW as u128,
        DynStatus::EXPIRED,
    )?;
    let member = set.members.get(pid).ok_or(DynStatus::NOT_IN_RELAY_SET)?;
    member.role.check(now, &revocations.context, revocations)?;
    eq(
        revocations.context.check(&set.doc.body).is_ok(),
        DynStatus::WRONG_RUN,
    )?;
    let role = peer
        .roles
        .iter()
        .find(|c| c.role == "relay" && c.role_cid == member.role.role_cid)
        .ok_or(DynStatus::ROLE_DENIED)?;
    eq(
        (now as u128) < role.expires as u128 + MAX_SKEW as u128,
        DynStatus::EXPIRED,
    )?;
    eq(
        a(&peer.doc.body, "multiaddrs")?.contains(&Value::Bytes(address.to_vec())),
        DynStatus::RECORD_REJECTED,
    )?;
    let addr = validate_multiaddr(address)?;
    let ip = addr
        .iter()
        .find_map(|p| match p {
            libp2p::multiaddr::Protocol::Ip4(ip) => Some(IpAddr::V4(ip)),
            libp2p::multiaddr::Protocol::Ip6(ip) => Some(IpAddr::V6(ip)),
            _ => None,
        })
        .ok_or(DynStatus::RECORD_REJECTED)?;
    let ip = normalized_ip(ip);
    let others: Vec<_> = bucket.iter().filter(|e| e.peer != pid).collect();
    eq(others.len() < 20, DynStatus::RECORD_REJECTED)?;
    eq(
        !others.iter().any(|e| normalized_ip(e.ip) == ip)
            && others.iter().filter(|e| same_prefix(e.ip, ip)).count() < 2
            && others
                .iter()
                .filter(|e| e.operator == role.operator)
                .count()
                < 2,
        DynStatus::RECORD_REJECTED,
    )?;
    Ok(BucketEntry {
        peer: pid.to_vec(),
        ip,
        operator: role.operator.clone(),
    })
}
fn normalized_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map(IpAddr::V4).unwrap_or(ip),
        _ => ip,
    }
}
fn same_prefix(a: IpAddr, b: IpAddr) -> bool {
    match (normalized_ip(a), normalized_ip(b)) {
        (IpAddr::V4(a), IpAddr::V4(b)) => a.octets()[..3] == b.octets()[..3],
        (IpAddr::V6(a), IpAddr::V6(b)) => a.octets()[..6] == b.octets()[..6],
        _ => false,
    }
}
/// B3.2/B4.4: strictly increasing health; no route capability is returned.
pub fn validate_relay_health(
    bytes: &[u8],
    ctx: &EffectContext,
    set: &ValidatedRelaySet,
    now: u64,
    last_seq: u64,
) -> Result<Verified> {
    let env = decode_limited(bytes, 4096)?;
    let subject = env
        .get("body")
        .ok()
        .and_then(|v| v.bytes().ok())
        .and_then(|bytes| decode(bytes).ok())
        .and_then(|body| {
            body.get("peer_id")
                .ok()
                .and_then(|v| v.bytes().ok())
                .and_then(|pid| pubkey_from_peer_id(pid).ok())
        });
    let doc = verify("relay-health", bytes, |k| {
        set.members
            .values()
            .find(|m| kid(&m.role.pubkey) == k)
            .map(|m| m.role.pubkey)
            .or_else(|| subject.filter(|pk| kid(pk) == k))
    })?;
    let peer = b(&doc.body, "peer_id")?;
    eq(peer_id(&doc.signer_pubkey) == peer, DynStatus::CERT_INVALID)?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_genesis_id",
            "run_id",
            "lineage_id",
            "peer_id",
            "seq",
            "time_unix_ms",
            "expiry_unix_ms",
            "load_ppm",
            "attached",
            "capacity_slots",
            "capacity_bps",
            "mesh_rtt_us",
            "autonat",
        ],
        &[],
    )?;
    ctx.check(v)?;
    let member = set.members.get(peer).ok_or(DynStatus::NOT_IN_RELAY_SET)?;
    eq(
        (now as u128) < member.role.expires as u128 + MAX_SKEW as u128,
        DynStatus::EXPIRED,
    )?;
    eq(u(v, "seq")? > last_seq, DynStatus::SEQ_REGRESSION)?;
    let time = u(v, "time_unix_ms")?;
    eq(
        time.checked_add(15000) == Some(u(v, "expiry_unix_ms")?),
        DynStatus::RECORD_REJECTED,
    )?;
    eq(
        time <= now.saturating_add(MAX_SKEW),
        DynStatus::NOT_YET_VALID,
    )?;
    eq(now <= u(v, "expiry_unix_ms")?, DynStatus::EXPIRED)?;
    eq(
        u(v, "capacity_slots")? == u(&member.record, "capacity_slots")?
            && u(v, "capacity_bps")? == u(&member.record, "capacity_bps")?
            && u(v, "load_ppm")? <= 1000000
            && ["public", "private", "unknown"].contains(&t(v, "autonat")?),
        DynStatus::RECORD_REJECTED,
    )?;
    u(v, "attached")?;
    u(v, "mesh_rtt_us")?;
    Ok(doc)
}
pub fn validate_run_advert(
    bytes: &[u8],
    ctx: &EffectContext,
    control: &ControlAuthority,
) -> Result<Verified> {
    let doc = verify("run-advert", bytes, |_| Some(control.pubkey))?;
    let v = &doc.body;
    require_fields(
        v,
        &[
            "v",
            "run_genesis_id",
            "run_id",
            "lineage_id",
            "run_object_cid",
            "policy_cid",
            "run_status",
            "time_unix_ms",
        ],
        &[],
    )?;
    ctx.check(v)?;
    eq(control.lineage == ctx.lineage_id, DynStatus::CERT_INVALID)?;
    check_cid(v.get("run_object_cid")?)?;
    check_cid(v.get("policy_cid")?)?;
    eq(
        ["OPENING", "GENESIS", "TRAINING", "DRAINING", "CLOSED"].contains(&t(v, "run_status")?),
        DynStatus::RECORD_REJECTED,
    )?;
    u(v, "time_unix_ms")?;
    Ok(doc)
}
impl LineageChain {
    pub fn contains_succession(&self, bytes: &[u8]) -> bool {
        self.hops.iter().any(|h| h.envelope_bytes == bytes)
    }
}
impl Revocations {
    fn root_subject(&self, kind: &str, serial: u64, subject: &str, root: &[u8]) -> Result<()> {
        if self.serials.contains(&(root.to_vec(), serial)) {
            eq(
                self.roots.contains(&(kind.into(), serial, subject.into())),
                DynStatus::RECORD_REJECTED,
            )?;
        }
        Ok(())
    }
}
impl CertifiedRole {
    fn check(&self, now: u64, ctx: &EffectContext, crl: &Revocations) -> Result<()> {
        eq(
            crl.context == *ctx && (self.run == "*" || self.run == ctx.run_id),
            DynStatus::WRONG_RUN,
        )?;
        eq(
            now.saturating_add(MAX_SKEW) >= self.starts,
            DynStatus::NOT_YET_VALID,
        )?;
        eq(
            (now as u128) < self.expires as u128 + MAX_SKEW as u128,
            DynStatus::EXPIRED,
        )?;
        crl.root_subject(
            "operator-cert",
            self.operator_serial,
            &self.operator,
            &self.root_issuer,
        )?;
        crl.cert(&self.root_issuer, self.operator_serial)?;
        crl.cert(&self.issuer, self.serial)
    }
}
impl ControlAuthority {
    pub(crate) fn check(&self, now: u64, crl: &Revocations) -> Result<()> {
        eq(crl.context.lineage_id == self.lineage, DynStatus::WRONG_RUN)?;
        eq(
            now.saturating_add(MAX_SKEW) >= self.starts,
            DynStatus::NOT_YET_VALID,
        )?;
        eq(
            (now as u128) < self.expires as u128 + MAX_SKEW as u128,
            DynStatus::EXPIRED,
        )?;
        crl.root_subject(
            "control-service-cert",
            self.serial,
            &self.lineage,
            &self.root_issuer,
        )?;
        crl.cert(&self.root_issuer, self.serial)
    }
}
impl LineageChain {
    pub fn prefix_for(&self, lineage: &str) -> Result<Self> {
        let count = if t(&self.genesis.body, "lineage_id")? == lineage {
            0
        } else {
            self.hops
                .iter()
                .position(|h| t(&h.body, "new_lineage_id") == Ok(lineage))
                .map(|i| i + 1)
                .ok_or(DynStatus::RECORD_REJECTED)?
        };
        let mut context = self.context.clone();
        context.lineage_id = lineage.into();
        Ok(Self {
            context,
            generation: count as u64,
            hops: self.hops[..count].to_vec(),
            genesis: self.genesis.clone(),
        })
    }
}
fn compatible_sources(previous: &Value, next: &Value, chain: &LineageChain) -> Result<()> {
    for old in previous.array()? {
        let new = next
            .array()?
            .iter()
            .find(|n| {
                t(n, "domain") == t(old, "domain") && t(n, "partition") == t(old, "partition")
            })
            .ok_or(DynStatus::RECORD_REJECTED)?;
        if t(new, "lineage_id")? != t(old, "lineage_id")? {
            let old_chain = chain.prefix_for(t(old, "lineage_id")?)?;
            let new_chain = chain.prefix_for(t(new, "lineage_id")?)?;
            eq(
                new_chain.generation > old_chain.generation,
                DynStatus::RECORD_REJECTED,
            )?;
        }
        eq(
            u(new, "revision")? > u(old, "revision")?
                || (u(new, "revision")? == u(old, "revision")?
                    && b(new, "digest")? == b(old, "digest")?),
            DynStatus::RECORD_REJECTED,
        )?;
    }
    Ok(())
}
impl ControlAuthority {
    pub fn lineage(&self) -> &str {
        &self.lineage
    }
}
/// B2.1.3 issuer credential; a chain is always checked to the supplied image root.
pub enum TokenIssuer<'a> {
    Root,
    Operator(&'a [u8]),
    ControlService(&'a [u8]),
}
pub fn validate_join_token(
    bytes: &[u8],
    root: &[u8; 32],
    issuer: TokenIssuer<'_>,
    node: &[u8; 32],
    ctx: &EffectContext,
    now: u64,
    crl: &Revocations,
    capacity_classes: &BTreeSet<String>,
) -> Result<Verified> {
    authority(root)?;
    eq(crl.context == *ctx, DynStatus::WRONG_RUN)?;
    let pubkey = match issuer {
        TokenIssuer::Root => *root,
        TokenIssuer::Operator(bytes) => {
            eq(bytes.len() <= 8192, DynStatus::SIZE_LIMIT)?;
            let op = verify_with_limit("operator-cert", bytes, |_| Some(*root), 8192)?;
            cert_schema(&op.body, &["operator_id", "caps"])?;
            eq(label(t(&op.body, "operator_id")?), DynStatus::CERT_INVALID)?;
            caps(
                &op.body,
                &["issue-role", "issue-token", "change-membership", "provision-registry", "qualify-owner"],
                "issue-token",
            )?;
            check_lifetime(&op.body, now, "not_after_unix_ms", 180 * 86400000)?;
            crl.root_subject(
                "operator-cert",
                u(&op.body, "serial")?,
                t(&op.body, "operator_id")?,
                &kid(root),
            )?;
            crl.cert(&kid(root), u(&op.body, "serial")?)?;
            let key = pk(&op.body, "subject_pubkey")?;
            authority(&key)?;
            key
        }
        TokenIssuer::ControlService(bytes) => {
            validate_control_certificate(root, bytes, &ctx.lineage_id, now, crl)?.pubkey
        }
    };
    let doc = validate_token_binding(bytes, &pubkey, node, &ctx.run_id, now, crl)?;
    eq(
        capacity_classes.contains(t(&doc.body, "capacity_class")?),
        DynStatus::TOKEN_REJECTED,
    )?;
    Ok(doc)
}
impl ValidatedRelaySet {
    pub fn envelope_bytes(&self) -> &[u8] {
        &self.doc.envelope_bytes
    }
}
/// B3.4.2/B6.2 policy supplied from the accepted PolicyCopy, never a caller's package claim.
#[derive(Clone, Debug)]
pub struct PackagePolicy {
    pub packages: BTreeMap<Vec<u8>, u64>,
    pub revoked: BTreeSet<Vec<u8>>,
    pub served_token_clock: Option<u64>,
}
impl PackagePolicy {
    pub fn check(&self, digest: &[u8]) -> Result<()> {
        eq(digest.len() == 32, DynStatus::RECORD_REJECTED)?;
        if self.revoked.contains(digest) {
            return Err(DynStatus::PACKAGE_REVOKED);
        }
        let from = *self
            .packages
            .get(digest)
            .ok_or(DynStatus::PACKAGE_DIGEST_UNKNOWN)?;
        eq(
            from <= self.served_token_clock.unwrap_or(0),
            DynStatus::PACKAGE_NOT_YET_VALID,
        )
    }
}
/// B2.4.3: a provisional identity is deliberately incapable of authorizing a route or head.
#[derive(Clone, Debug)]
pub struct ProvisionalIdentity {
    peer: Vec<u8>,
    role: String,
}
impl ProvisionalIdentity {
    pub fn peer_id(&self) -> &[u8] {
        &self.peer
    }
    pub fn role(&self) -> &str {
        &self.role
    }
}
/// Authenticate a provisional identity and retain its certified role for B4.5
/// status translation. This grants no CRL, run, routing or head authority.
pub fn validate_provisional_identity(
    root: &[u8; 32],
    operator_bytes: &[u8],
    role_bytes: &[u8],
    peer_bytes: &[u8],
    handshake: &[u8],
    now: u64,
) -> Result<ProvisionalIdentity> {
    let operator = verify_with_limit("operator-cert", operator_bytes, |_| Some(*root), 8192)?;
    let operator_key = pk(&operator.body, "subject_pubkey")?;
    let role_doc = verify_with_limit("role-cert", role_bytes, |_| Some(operator_key), 8192)?;
    let run = t(&role_doc.body, "run_id")?;
    let scope = EffectContext {
        run_genesis_id: String::new(),
        run_id: run.into(),
        lineage_id: String::new(),
    };
    let empty = Revocations::empty(scope);
    let role = validate_role_certificate(
        root,
        operator_bytes,
        role_bytes,
        handshake,
        run,
        now,
        &empty,
    )?;
    let pk = pubkey_from_peer_id(handshake)?;
    let peer = verify("peer-record", peer_bytes, |_| Some(pk))?;
    let body = &peer.body;
    eq(
        b(body, "peer_id")? == handshake && b(body, "node_pubkey")? == pk,
        DynStatus::CERT_INVALID,
    )?;
    eq(
        a(body, "roles")?.contains(&Value::Text(role.role.clone()))
            && a(body, "role_cert_cids")?.contains(&Value::Bytes(role.role_cid)),
        DynStatus::ROLE_DENIED,
    )?;
    // B2.4.3 does not consult the run scope, CRL, package set, or install any state.
    Ok(ProvisionalIdentity {
        peer: handshake.to_vec(),
        role: role.role,
    })
}
/// B4.5 relay gate retained for existing consumers; D8 defaults off at callers.
#[allow(clippy::too_many_arguments)]
pub fn validate_provisional_bootstrap(
    root: &[u8; 32], operator_bytes: &[u8], role_bytes: &[u8], peer_bytes: &[u8],
    handshake: &[u8], now: u64, d8_enabled: bool,
) -> Result<ProvisionalIdentity> {
    let identity = validate_provisional_identity(root, operator_bytes, role_bytes,
        peer_bytes, handshake, now)?;
    eq(identity.role == "relay" || (identity.role == "rendezvous" && d8_enabled),
        DynStatus::ROLE_DENIED)?;
    Ok(identity)
}

impl ControlAuthority {
    pub(crate) fn live(&self, now: u64) -> Result<()> {
        eq(
            now.saturating_add(MAX_SKEW) >= self.starts,
            DynStatus::NOT_YET_VALID,
        )?;
        eq(
            (now as u128) < self.expires as u128 + MAX_SKEW as u128,
            DynStatus::EXPIRED,
        )
    }
    pub(crate) fn root_key_id(&self) -> &[u8] {
        &self.root_issuer
    }
}
// [DECISION] The prose-only CERT_PEER_MISMATCH/ROLE_REFUSED names have no B6.3 code.
// Peer binding failures use CERT_INVALID (21); denied bootstrap roles use ROLE_DENIED (22).
// [DECISION] HEAD_UNACCEPTABLE is prose-only: use HEAD_STALE (23), HEAD_BELOW_FLOOR
// (24), HEAD_SKEW (25), or RECORD_REJECTED (28) for an incomparable chain.
/// B3.3/B3.12 binding after fetching the envelope named by an authenticated pointer.
pub fn validate_pointer_head_match(pointer: &Verified, head: &ValidatedHead) -> Result<()> {
    eq(pointer.record == "head-pointer", DynStatus::RECORD_REJECTED)?;
    for field in [
        "run_genesis_id",
        "run_id",
        "lineage_id",
        "lineage_generation",
        "seq",
        "time_unix_ms",
    ] {
        eq(
            pointer.body.get(field)? == head.doc.body.get(field)?,
            DynStatus::RECORD_REJECTED,
        )?;
    }
    eq(
        b(&pointer.body, "head_cid")? == head.floor.head_cid,
        DynStatus::RECORD_REJECTED,
    )
}

#[cfg(test)]
mod dependency_source_tests {
    use super::*;

    fn snapshot(domain: &str, partition: &str, reference: &[u8]) -> Value {
        Value::Array(vec![map(&[("domain", domain.into()), ("partition", partition.into()),
            ("k", "source/cpu-screen-cut".into()),
            ("row", Value::Bytes(encode(&map(&[("dependencies", Value::Bytes(reference.to_vec()))])).unwrap()))])])
    }
    fn dependencies(digest: &[u8], record: &str) -> Value {
        Value::Array(vec![map(&[("cid", Value::Bytes(digest.to_vec())), ("record", record.into())])])
    }
    fn sources(revision: u64) -> Value {
        Value::Array(["services", "ownership"].into_iter().map(|domain| map(&[
            ("domain", domain.into()), ("partition", "0".into()),
            ("lineage_id", "aa".repeat(16).into()), ("revision", revision.into()),
            ("digest", Value::Bytes(vec![0; 32]))])).collect())
    }

    #[test]
    fn aggregation_retention_root_attributes_its_cid_to_the_actual_source() {
        let old = cid(b"original pending queue");
        let proof = b"exact consumed queue proof";
        let new = cid(proof);
        let root = map(&[("v", 1u64.into()), ("term", 1u64.into()),
            ("pin_generation", 1u64.into()), ("object", "cpu-faa-pending-indexer".into()),
            ("root_kind", "aggregation".into()), ("cid", Value::Bytes(new.clone())),
            ("source_decision", Value::Bytes(new[4..].to_vec()))]);
        let current_snapshot = Value::Array(vec![map(&[("domain", "services".into()),
            ("partition", "0".into()), ("k", "root/aggregation/cpu-faa-pending-indexer".into()),
            ("row", Value::Bytes(encode(&root).unwrap()))])]);
        let old_exports = dependency_row_exporters(&snapshot("services", "0", &old)).unwrap();
        let new_exports = dependency_row_exporters(&current_snapshot).unwrap();
        let previous = dependencies(&old, "cpu-faa-pending-keys");
        let current = dependencies(&new, "cpu-faa-pending-keys");
        let lineage = "aa".repeat(16);
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, Some((&old_exports, &new_exports))), Ok(()));
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(1),
            &lineage, Some((&old_exports, &new_exports))), Err(DynStatus::RECORD_REJECTED));
        assert_eq!(dependency_successor(&previous, &dependencies(&new, "aggregation-list"),
            &sources(1), &sources(2), &lineage, Some((&old_exports, &new_exports))),
            Err(DynStatus::RECORD_REJECTED));
        for wrong_key in [false, true] {
            let mut damaged = root.clone();
            if !wrong_key {
                if let Value::Map(ref mut fields) = damaged {
                    fields.insert("source_decision".into(), Value::Bytes(vec![0; 32]));
                }
            }
            let rows = Value::Array(vec![map(&[("domain", "services".into()), ("partition", "0".into()),
                ("k", if wrong_key { "unrelated" } else { "root/aggregation/cpu-faa-pending-indexer" }.into()),
                ("row", Value::Bytes(encode(&damaged).unwrap()))])]);
            assert!(!dependency_row_exporters(&rows).unwrap().contains_key(&new));
        }
    }

    #[test]
    fn v2_replacement_uses_authenticated_row_source_and_strict_revision() {
        let old = cid(b"old provenance");
        let new = cid(b"new provenance");
        let previous = dependencies(&old, "source-dependency-vector");
        let current = dependencies(&new, "source-dependency-vector");
        let old_exports = dependency_row_exporters(&snapshot("ownership", "0", &old)).unwrap();
        let new_exports = dependency_row_exporters(&snapshot("ownership", "0", &new)).unwrap();
        let lineage = "aa".repeat(16);
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, Some((&old_exports, &new_exports))), Ok(()));
        for revisions in [sources(0), sources(1), Value::Array(vec![])] {
            assert_eq!(dependency_successor(&previous, &current, &sources(1), &revisions,
                &lineage, Some((&old_exports, &new_exports))), Err(DynStatus::RECORD_REJECTED));
        }
        // The legacy fixed-document rule remains strict and unchanged.
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, None), Err(DynStatus::RECORD_REJECTED));
    }

    #[test]
    fn missing_wrong_partition_or_relabelled_provenance_cannot_replace_a_dependency() {
        let old = cid(b"old provenance");
        let new = cid(b"new provenance");
        let previous = dependencies(&old, "source-dependency-vector");
        let current = dependencies(&new, "source-dependency-vector");
        let old_exports = dependency_row_exporters(&snapshot("ownership", "0", &old)).unwrap();
        let new_exports = dependency_row_exporters(&snapshot("ownership", "0", &new)).unwrap();
        let lineage = "aa".repeat(16);
        for bad in [DependencyExporters::new(),
            dependency_row_exporters(&snapshot("services", "0", &new)).unwrap(),
            dependency_row_exporters(&snapshot("ownership", "1", &new)).unwrap()] {
            assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
                &lineage, Some((&old_exports, &bad))), Err(DynStatus::RECORD_REJECTED));
        }
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, Some((&DependencyExporters::new(), &new_exports))), Err(DynStatus::RECORD_REJECTED));
        assert_eq!(dependency_successor(&previous, &dependencies(&old, "renamed"), &sources(1), &sources(2),
            &lineage, Some((&old_exports, &new_exports))), Err(DynStatus::RECORD_REJECTED));
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &"bb".repeat(16), Some((&old_exports, &new_exports))), Err(DynStatus::RECORD_REJECTED));
    }

    #[test]
    fn every_exporter_adds_a_constraint_and_exact_retention_needs_no_replacement() {
        let old = cid(b"old provenance");
        let new = cid(b"new provenance");
        let previous = dependencies(&old, "source-dependency-vector");
        let current = dependencies(&new, "source-dependency-vector");
        let mut old_exports = dependency_row_exporters(&snapshot("ownership", "0", &old)).unwrap();
        old_exports.entry(old.clone()).or_default().insert(("services".into(), "0".into()));
        let mut new_exports = dependency_row_exporters(&snapshot("ownership", "0", &new)).unwrap();
        let lineage = "aa".repeat(16);
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, Some((&old_exports, &new_exports))), Err(DynStatus::RECORD_REJECTED));
        new_exports.entry(new).or_default().insert(("services".into(), "0".into()));
        assert_eq!(dependency_successor(&previous, &current, &sources(1), &sources(2),
            &lineage, Some((&old_exports, &new_exports))), Ok(()));
        assert_eq!(dependency_successor(&previous, &previous, &sources(1), &sources(1),
            &lineage, Some((&DependencyExporters::new(), &DependencyExporters::new()))), Ok(()));
    }
}

#[cfg(test)]
mod bootstrap_genesis_tests {
    use super::*;

    #[test]
    fn only_explicit_v2_genesis_carries_bootstrap_commitment() {
        let seed = [71; 32];
        let root = pubkey_of_seed(&seed);
        let run = "22".repeat(16);
        let fields = vec![
            ("v", Value::Uint(1)),
            ("run_genesis_id", Value::Text("11".repeat(16))),
            ("run_id", Value::Text(run.clone())),
            ("lineage_id", Value::Text("33".repeat(16))),
            ("cluster_id", Value::Text("44".repeat(16))),
            ("etcd_cluster_id", Value::Text("1".into())),
            ("initial_voters", Value::Array(vec![])),
            ("control_service_cert_cid", Value::Bytes(cid(b"cert"))),
            ("created_unix_ms", Value::Uint(1)),
        ];
        let legacy = map(&fields);
        let original = sign("cluster-genesis", &legacy, &seed).unwrap();
        assert!(validate_lineage_chain(&root, &original, &[], &run).is_ok());
        let mut new_fields = fields.clone();
        new_fields[0].1 = Value::Uint(2);
        let missing = sign("cluster-genesis", &map(&new_fields), &seed).unwrap();
        assert!(validate_lineage_chain(&root, &missing, &[], &run).is_err());
        new_fields.push(("bootstrap_contributors_cid", Value::Bytes(cid(b"authorization"))));
        let versioned = sign("cluster-genesis", &map(&new_fields), &seed).unwrap();
        assert!(validate_lineage_chain(&root, &versioned, &[], &run).is_ok());
        new_fields[0].1 = Value::Uint(1);
        let widened = sign("cluster-genesis", &map(&new_fields), &seed).unwrap();
        assert!(validate_lineage_chain(&root, &widened, &[], &run).is_err());
        assert_eq!(sign("cluster-genesis", &legacy, &seed).unwrap(), original);
    }
}

#[cfg(test)]
mod join_cert_policy_tests {
    use super::*;

    #[test]
    fn join_cert_25h_old_accepted_under_30d_policy_refused_under_default_and_expired_refused() {
        let root_seed = [11u8; 32];
        let cs_seed = [22u8; 32];
        let node_seed = [33u8; 32];
        let root_pub = pubkey_of_seed(&root_seed);
        let cs_pub = pubkey_of_seed(&cs_seed);
        let node_pub = pubkey_of_seed(&node_seed);

        let ctx = EffectContext {
            run_genesis_id: "11".repeat(16),
            run_id: "22".repeat(16),
            lineage_id: "33".repeat(16),
        };
        let t0: u64 = 1_700_000_000_000;
        let day: u64 = DEFAULT_JOIN_CERT_MAX_LIFETIME_MS;
        let thirty_days: u64 = MAX_JOIN_CERT_MAX_LIFETIME_MS;

        let cs_cert = sign(
            "control-service-cert",
            &map(&[
                ("v", Value::Uint(1)),
                ("serial", Value::Uint(2)),
                ("lineage_id", Value::Text(ctx.lineage_id.clone())),
                ("subject_pubkey", Value::Bytes(cs_pub.to_vec())),
                (
                    "caps",
                    Value::Array(vec![
                        Value::Text("sign-head".into()),
                        Value::Text("issue-token".into()),
                        Value::Text("issue-join-cert".into()),
                    ]),
                ),
                ("not_before_unix_ms", Value::Uint(t0)),
                ("not_after_unix_ms", Value::Uint(t0 + 180 * day)),
            ]),
            &root_seed,
        )
        .unwrap();
        let control = validate_control_certificate(
            &root_pub,
            &cs_cert,
            &ctx.lineage_id,
            t0 + 25 * 3_600_000,
            &Revocations::empty(ctx.clone()),
        )
        .unwrap();

        let token_id = "44".repeat(16);
        let token_bytes = sign(
            "join-token",
            &map(&[
                ("v", Value::Uint(1)),
                ("run_id", Value::Text(ctx.run_id.clone())),
                ("token_id", Value::Text(token_id.clone())),
                ("node_pubkey_digest", Value::Bytes(sha256(&node_pub).to_vec())),
                ("not_before_unix_ms", Value::Uint(t0)),
                ("expiry_unix_ms", Value::Uint(t0 + thirty_days)),
                ("capacity_class", Value::Text("spark-gb10-128".into())),
            ]),
            &cs_seed,
        )
        .unwrap();
        let token_verified = validate_token_binding(
            &token_bytes,
            &cs_pub,
            &node_pub,
            &ctx.run_id,
            t0 + 25 * 3_600_000,
            &Revocations::empty(ctx.clone()),
        )
        .unwrap();

        // JoinCertificate valid for 30 days (matching the 30-day policy and token expiry).
        let cert_30d = sign(
            "join-cert",
            &map(&[
                ("v", Value::Uint(1)),
                ("run_genesis_id", Value::Text(ctx.run_genesis_id.clone())),
                ("run_id", Value::Text(ctx.run_id.clone())),
                ("lineage_id", Value::Text(ctx.lineage_id.clone())),
                ("serial", Value::Uint(1)),
                ("participant_id", Value::Text(participant_id(&node_pub))),
                ("incarnation", Value::Uint(1)),
                ("node_pubkey", Value::Bytes(node_pub.to_vec())),
                ("peer_id", Value::Bytes(peer_id(&node_pub))),
                ("token_id", Value::Text(token_id.clone())),
                ("capacity_class", Value::Text("spark-gb10-128".into())),
                ("issued_unix_ms", Value::Uint(t0)),
                ("not_before_unix_ms", Value::Uint(t0)),
                ("expiry_unix_ms", Value::Uint(t0 + thirty_days)),
            ]),
            &cs_seed,
        )
        .unwrap();

        let ro_30d = map(&[
            ("v", Value::Uint(2)),
            ("join_cert_max_lifetime_ms", Value::Uint(thirty_days)),
        ]);
        let ro_default = map(&[("v", Value::Uint(2))]);
        let ro_too_large = map(&[
            ("v", Value::Uint(2)),
            ("join_cert_max_lifetime_ms", Value::Uint(thirty_days + 1)),
        ]);
        let crl = Revocations::empty(ctx.clone());
        let fenced = BTreeSet::new();
        let at_25h = t0 + 25 * 3_600_000;

        // 25h-old JoinCertificate is ACCEPTED under the 30-day signed policy.
        assert!(validate_join_certificate(
            &cert_30d,
            &node_pub,
            &ctx,
            &control,
            at_25h,
            &crl,
            &fenced,
            &token_verified,
            &ro_30d,
        )
        .is_ok());

        // Same JoinCertificate is REFUSED under the default (24h) policy.
        assert_eq!(
            validate_join_certificate(
                &cert_30d,
                &node_pub,
                &ctx,
                &control,
                at_25h,
                &crl,
                &fenced,
                &token_verified,
                &ro_default,
            )
            .unwrap_err(),
            DynStatus::CERT_INVALID
        );

        // An expired JoinCertificate (even with 30-day policy) is STILL REFUSED with EXPIRED.
        let cert_short = sign(
            "join-cert",
            &map(&[
                ("v", Value::Uint(1)),
                ("run_genesis_id", Value::Text(ctx.run_genesis_id.clone())),
                ("run_id", Value::Text(ctx.run_id.clone())),
                ("lineage_id", Value::Text(ctx.lineage_id.clone())),
                ("serial", Value::Uint(2)),
                ("participant_id", Value::Text(participant_id(&node_pub))),
                ("incarnation", Value::Uint(1)),
                ("node_pubkey", Value::Bytes(node_pub.to_vec())),
                ("peer_id", Value::Bytes(peer_id(&node_pub))),
                ("token_id", Value::Text(token_id)),
                ("capacity_class", Value::Text("spark-gb10-128".into())),
                ("issued_unix_ms", Value::Uint(t0)),
                ("not_before_unix_ms", Value::Uint(t0)),
                ("expiry_unix_ms", Value::Uint(t0 + 10_000)),
            ]),
            &cs_seed,
        )
        .unwrap();
        assert_eq!(
            validate_join_certificate(
                &cert_short,
                &node_pub,
                &ctx,
                &control,
                t0 + 20_000,
                &crl,
                &fenced,
                &token_verified,
                &ro_30d,
            )
            .unwrap_err(),
            DynStatus::EXPIRED
        );

        // Out-of-bounds policy cap (> 30d) is REFUSED with RECORD_REJECTED.
        assert_eq!(
            join_cert_max_lifetime_from_run_object(&ro_too_large).unwrap_err(),
            DynStatus::RECORD_REJECTED
        );
    }
}
