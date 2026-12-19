//! T4 validators mounted by the Parallax swarm routing and GossipSub paths.
//! Bucket caps come from the flat RunObject sybil_policy record; scoring uses B4 constants.
//! C-RC2-46.2: rate keys are not in this record. R4 buckets are the rate source.
use crate::{parallax_cbor::*, parallax_trust::*};
use libp2p::gossipsub;
use std::{collections::{BTreeSet, VecDeque}, net::IpAddr, time::Duration};

fn check(ok: bool, status: DynStatus) -> Result<()> { if ok { Ok(()) } else { Err(status) } }
const SYBIL_KEYS: &[&str] = &[
    "vouch_max_record_bytes", "vouch_max_lifetime_ms",
    "puzzle_cost_bits", "puzzle_max_record_bytes", "puzzle_challenge_ttl_ms",
    "bucket_capacity", "bucket_per_operator", "bucket_per_ipv4_prefix", "bucket_per_ipv6_prefix",
];
fn sybil<'a>(run: &'a Value) -> Result<&'a Value> {
    // C-RC2-42.5: flat top-level record. Nested limits/timing maps are not read.
    let v = run.get("sybil_policy")?;
    let Value::Map(m) = v else { return Err(DynStatus::RECORD_REJECTED) };
    for key in SYBIL_KEYS { v.get(key)?; }
    check(m.len() == SYBIL_KEYS.len(), DynStatus::UNKNOWN_FIELD)?;
    Ok(v)
}
fn number(v: &Value, key: &str) -> Result<u64> { v.get(key)?.uint() }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketLimits {
    pub capacity: usize,
    pub per_operator: usize,
    pub per_ipv4_prefix: usize,
    pub per_ipv6_prefix: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SybilPolicy {
    pub vouch_max_record_bytes: u64,
    pub vouch_max_lifetime_ms: u64,
    pub puzzle_cost_bits: u64,
    pub puzzle_max_record_bytes: u64,
    pub puzzle_challenge_ttl_ms: u64,
    pub buckets: BucketLimits,
}
impl SybilPolicy {
    pub fn from_run_object(run: &Value) -> Result<Self> {
        let v = sybil(run)?;
        let buckets = BucketLimits {
            capacity: usize::try_from(number(v, "bucket_capacity")?).map_err(|_| DynStatus::RECORD_REJECTED)?,
            per_operator: usize::try_from(number(v, "bucket_per_operator")?).map_err(|_| DynStatus::RECORD_REJECTED)?,
            per_ipv4_prefix: usize::try_from(number(v, "bucket_per_ipv4_prefix")?).map_err(|_| DynStatus::RECORD_REJECTED)?,
            per_ipv6_prefix: usize::try_from(number(v, "bucket_per_ipv6_prefix")?).map_err(|_| DynStatus::RECORD_REJECTED)?,
        };
        let policy = Self {
            vouch_max_record_bytes: number(v, "vouch_max_record_bytes")?,
            vouch_max_lifetime_ms: number(v, "vouch_max_lifetime_ms")?,
            puzzle_cost_bits: number(v, "puzzle_cost_bits")?,
            puzzle_max_record_bytes: number(v, "puzzle_max_record_bytes")?,
            puzzle_challenge_ttl_ms: number(v, "puzzle_challenge_ttl_ms")?,
            buckets,
        };
        policy.validate()?; Ok(policy)
    }
    fn validate(self) -> Result<()> {
        // Same ceilings as the Python reader. C-RC2-46.2 dropped the rate keys.
        check((1..=16 * 1024).contains(&self.vouch_max_record_bytes)
            && (1..=30 * 86_400_000u64).contains(&self.vouch_max_lifetime_ms)
            && self.puzzle_cost_bits <= 256
            && (1..=4096).contains(&self.puzzle_max_record_bytes)
            && self.puzzle_challenge_ttl_ms >= 1, DynStatus::RECORD_REJECTED)?;
        self.buckets.validate()
    }
}
impl BucketLimits {
    pub fn from_run_object(run: &Value) -> Result<Self> {
        Ok(SybilPolicy::from_run_object(run)?.buckets)
    }
    fn validate(self) -> Result<()> {
        // B4.3 ceilings are immutable until a separately reviewed contract change.
        check((1..=20).contains(&self.capacity) && (1..=2).contains(&self.per_operator)
            && (1..=2).contains(&self.per_ipv4_prefix) && (1..=2).contains(&self.per_ipv6_prefix), DynStatus::RECORD_REJECTED)
    }
}
fn normalized(ip: IpAddr) -> IpAddr {
    match ip { IpAddr::V6(v) => v.to_ipv4_mapped().map(IpAddr::V4).unwrap_or(ip), _ => ip }
}
fn same_prefix(a: IpAddr, b: IpAddr) -> bool {
    match (normalized(a), normalized(b)) {
        (IpAddr::V4(a), IpAddr::V4(b)) => a.octets()[..3] == b.octets()[..3],
        (IpAddr::V6(a), IpAddr::V6(b)) => a.octets()[..6] == b.octets()[..6], _ => false,
    }
}
fn fits(entries: &[BucketEntry], limits: BucketLimits) -> bool {
    entries.len() <= limits.capacity && entries.iter().all(|e| {
        entries.iter().filter(|p| normalized(e.ip) == normalized(p.ip)).count() <= 1
        && entries.iter().filter(|p| e.operator == p.operator).count() <= limits.per_operator
        && entries.iter().filter(|p| same_prefix(e.ip, p.ip)).count() <= match normalized(e.ip) {
            IpAddr::V4(_) => limits.per_ipv4_prefix, IpAddr::V6(_) => limits.per_ipv6_prefix,
        }
    })
}
#[derive(Clone, Debug)]
pub struct RoutePlan {
    pub entry: BucketEntry,
    pub remove: Option<Vec<u8>>,
    pub refresh: bool,
}
/// Pure accounting over ONE XOR k-bucket of already authenticated entries.
/// This function grants no identity authority; the production path is scaled_add_address.
pub fn plan_bucket_insert(candidate: &BucketEntry, bucket: &[BucketEntry], limits: BucketLimits) -> Result<RoutePlan> {
    limits.validate()?;
    let peers: BTreeSet<_> = bucket.iter().map(|e| &e.peer).collect();
    check(peers.len() == bucket.len() && fits(bucket, limits), DynStatus::REFUSED_STATE)?;
    check(!candidate.peer.is_empty() && !candidate.operator.is_empty(), DynStatus::CERT_INVALID)?;
    let old = bucket.iter().find(|e| e.peer == candidate.peer);
    if let Some(old) = old { check(old.operator == candidate.operator, DynStatus::CERT_INVALID)?; }
    let mut proposed: Vec<_> = bucket.iter().filter(|e| e.peer != candidate.peer).cloned().collect();
    proposed.push(candidate.clone());
    if fits(&proposed, limits) {
        return Ok(RoutePlan { entry: candidate.clone(), remove: None, refresh: old.is_some() });
    }
    // [DECISION] Only full buckets displace. Never evict a sole operator, even
    // when its prefix is shared. Stable peer ordering avoids arrival-order bias.
    if old.is_none() && bucket.len() == limits.capacity {
        let mut victims: Vec<_> = bucket.iter().filter(|e|
            bucket.iter().filter(|p| p.operator == e.operator).count() > 1).collect();
        victims.sort_by(|a, b| a.peer.cmp(&b.peer));
        for victim in victims {
            let survivors: Vec<_> = proposed.iter().filter(|e| e.peer != victim.peer).cloned().collect();
            if fits(&survivors, limits) {
                return Ok(RoutePlan { entry: candidate.clone(), remove: Some(victim.peer.clone()), refresh: false });
            }
        }
    }
    Err(DynStatus::RECORD_REJECTED)
}
/// Preserve X1's real credential/RelaySet/public-address checks, then plan caps.
/// X2 must atomically apply the plan against the same bucket snapshot.
#[allow(clippy::too_many_arguments)]
pub fn scaled_add_address(peer: &ValidatedPeer, handshake: &[u8], address: &[u8],
    set: &ValidatedRelaySet, bucket: &[BucketEntry], now: u64, revocations: &Revocations,
    limits: BucketLimits) -> Result<RoutePlan> {
    let entry = gated_add_address(peer, handshake, address, set, &[], now, revocations)?;
    plan_bucket_insert(&entry, bucket, limits)
}
/// Reuse the head adoption rule, including the explicit single-operator flag.
/// Caller attests these peers served the identical authenticated head envelope.
pub fn head_sources(set: &ValidatedRelaySet, served_by: &BTreeSet<Vec<u8>>) -> Result<bool> {
    check_diversity(set, served_by)
}

#[derive(Clone, Debug)]
pub struct GossipParameters {
    pub invalid_budget: usize, pub escalation_count: usize,
    pub topic_score_cap: f64, pub invalid_weight: f64, pub invalid_decay: f64,
    pub gossip_threshold: f64, pub publish_threshold: f64, pub graylist_threshold: f64,
    pub graylist_app_score: f64, pub decay_interval_ms: u64, pub graylist_ms: u64,
    pub escalation_window_ms: u64, pub extended_graylist_ms: u64,
}
impl GossipParameters {
    /// B4 constants, including the B4.4.3 -1011 pin ruled in the T4 round-1 review.
    /// No RunObject score or timing maps are required or consumed.
    pub const fn b4() -> Self {
        Self { invalid_budget: 1, escalation_count: 3,
            topic_score_cap: 10.0, invalid_weight: -100.0, invalid_decay: 0.99,
            gossip_threshold: -10.0, publish_threshold: -100.0, graylist_threshold: -1000.0,
            graylist_app_score: -1011.0, decay_interval_ms: 1000, graylist_ms: 600000,
            escalation_window_ms: 3600000, extended_graylist_ms: 86400000 }
    }
    fn validate(&self) -> Result<()> {
        // B4 fixed parameters; contract-v2 integration remains T4-CONTRACT-1.
        check(self.invalid_budget == 1 && self.escalation_count == 3 && self.topic_score_cap == 10.0
            && self.invalid_weight == -100.0 && self.invalid_decay == 0.99
            && self.gossip_threshold == -10.0 && self.publish_threshold == -100.0
            && self.graylist_threshold == -1000.0 && self.graylist_app_score == -1011.0
            && self.graylist_app_score + self.topic_score_cap < self.graylist_threshold
            && self.decay_interval_ms == 1000 && self.graylist_ms == 600000
            && self.escalation_window_ms == 3600000 && self.extended_graylist_ms == 86400000,
            DynStatus::RECORD_REJECTED)?;
        self.peer_score().validate().map_err(|_| DynStatus::RECORD_REJECTED)?;
        self.topic_score().validate().map_err(|_| DynStatus::RECORD_REJECTED)?;
        self.thresholds().validate().map_err(|_| DynStatus::RECORD_REJECTED)
    }
    pub fn peer_score(&self) -> gossipsub::PeerScoreParams {
        gossipsub::PeerScoreParams { topic_score_cap: self.topic_score_cap, app_specific_weight: 1.0,
            ip_colocation_factor_weight: 0.0, ip_colocation_factor_threshold: 1.0,
            behaviour_penalty_weight: 0.0, slow_peer_weight: 0.0,
            decay_interval: Duration::from_millis(self.decay_interval_ms),
            retain_score: Duration::from_millis(self.extended_graylist_ms), ..Default::default() }
    }
    pub fn topic_score(&self) -> gossipsub::TopicScoreParams {
        gossipsub::TopicScoreParams { topic_weight: 1.0, time_in_mesh_weight: 0.01,
            time_in_mesh_quantum: Duration::from_secs(1), time_in_mesh_cap: 10.0,
            first_message_deliveries_weight: 0.0, first_message_deliveries_decay: 0.5,
            first_message_deliveries_cap: 10.0, mesh_message_deliveries_weight: 0.0,
            mesh_message_deliveries_decay: 0.5, mesh_message_deliveries_cap: 10.0,
            mesh_message_deliveries_threshold: 1.0, mesh_message_deliveries_window: Duration::from_millis(10),
            mesh_message_deliveries_activation: Duration::from_secs(1), mesh_failure_penalty_weight: 0.0,
            mesh_failure_penalty_decay: 0.5, invalid_message_deliveries_weight: self.invalid_weight,
            invalid_message_deliveries_decay: self.invalid_decay }
    }
    pub fn thresholds(&self) -> gossipsub::PeerScoreThresholds {
        gossipsub::PeerScoreThresholds { gossip_threshold: self.gossip_threshold,
            publish_threshold: self.publish_threshold, graylist_threshold: self.graylist_threshold,
            accept_px_threshold: 1.0, opportunistic_graft_threshold: 0.0 }
    }
}

#[derive(Default, Debug)]
pub struct InvalidHistory {
    events: VecDeque<u64>, last: Option<u64>, until: u64, alarm: bool,
}
impl InvalidHistory {
    fn tick(&mut self, now: u64, p: &GossipParameters) -> Result<()> {
        p.validate()?;
        check(self.last.is_none_or(|last| now >= last), DynStatus::REFUSED_STATE)?;
        self.last = Some(now);
        while self.events.front().is_some_and(|time| now - time > p.escalation_window_ms) { self.events.pop_front(); }
        Ok(())
    }
    pub fn invalid(&mut self, now: u64, p: &GossipParameters) -> Result<()> {
        check(now.checked_add(p.extended_graylist_ms).is_some(), DynStatus::REFUSED_STATE)?;
        self.tick(now, p)?;
        self.events.push_back(now);
        while self.events.len() > p.escalation_count { self.events.pop_front(); }
        self.alarm |= self.events.len() >= p.escalation_count;
        let duration = if self.events.len() >= p.escalation_count { p.extended_graylist_ms } else { p.graylist_ms };
        self.until = self.until.max(now + duration);
        Ok(())
    }
    pub fn application_score(&mut self, now: u64, peers_on_ip: usize, p: &GossipParameters) -> Result<f64> {
        self.tick(now, p)?;
        // B4 linear P6 is implemented here; the crate's quadratic P6 is off.
        Ok((if self.graylisted(now) { p.graylist_app_score } else { 0.0 }) - 10.0 * peers_on_ip.saturating_sub(1) as f64)
    }
    pub fn graylisted(&self, now: u64) -> bool { now < self.until }
    pub fn graylist_until(&self) -> u64 { self.until }
    pub fn alarm(&self) -> bool { self.alarm }
    pub fn retained_events(&self) -> usize { self.events.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b4_validate_rejects_nan_weak_pin_and_constant_drift() {
        // FIXTURE-ONLY: draft row T4-G1; review F1 pins B4.4.3 at -1011.
        let mut p = GossipParameters::b4();
        assert_eq!(p.validate(), Ok(()));
        for pin in [-1000.0, f64::NAN, -1012.0] {
            p.graylist_app_score = pin;
            assert_eq!(p.validate(), Err(DynStatus::RECORD_REJECTED));
        }
    }

    #[test]
    fn fin_abuse_shared_operator_cap_role_and_crl_parity() {
        let vectors: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/dyn_contracts/fin_domains/vectors.json")).unwrap();
        let t = &vectors["trust"];
        let bytes = |v: &serde_json::Value| hex::decode(v.as_str().unwrap()).unwrap();
        let root: [u8; 32] = bytes(&t["root"]).try_into().unwrap();
        let control: [u8; 32] = bytes(&t["control"]).try_into().unwrap();
        let node: [u8; 32] = bytes(&t["node"]).try_into().unwrap();
        let context = EffectContext {
            run_genesis_id: t["binding"]["run_genesis_id"].as_str().unwrap().into(),
            run_id: t["binding"]["run_id"].as_str().unwrap().into(),
            lineage_id: t["binding"]["lineage_id"].as_str().unwrap().into(),
        };
        let now = t["now"].as_u64().unwrap();
        let clean = bytes(&t["crls"]["clean"]);
        let crl = validate_crl(&clean, &control, &root, &context, now, None).unwrap();
        let role = bytes(&t["role_cert"]);
        let peer = peer_id(&node);
        // Four capabilities on the existing OperatorCert, no RoleCert cap added.
        let operator = bytes(&t["operator_extended"]);
        assert_eq!(validate_role_certificate(&root, &operator, &role, &peer,
            &context.run_id, now, &crl).unwrap().role(), "relay");
        for row in vectors["capabilities"].as_array().unwrap() {
            if row["cap"] != "issue-role" {
                assert_eq!(validate_role_certificate(&root, &bytes(&row["envelope"]),
                    &role, &peer, &context.run_id, now, &crl).unwrap_err(), DynStatus::ROLE_DENIED);
            }
        }
        assert_eq!(validate_role_certificate(&root, &operator, &role, &[0;38],
            &context.run_id, now, &crl).unwrap_err(), DynStatus::CERT_INVALID);
        assert_eq!(validate_role_certificate(&root, &operator, &role, &peer,
            &"ff".repeat(16), now, &crl).unwrap_err(), DynStatus::WRONG_RUN);
        assert_eq!(validate_role_certificate(&root, &operator, &role, &peer,
            &context.run_id, 1_005_000, &crl).unwrap_err(), DynStatus::EXPIRED);
        for name in ["role-revoked", "operator-revoked"] {
            let revoked = validate_crl(&bytes(&t["crls"][name]), &control, &root,
                &context, now, Some(&clean)).unwrap();
            assert_eq!(validate_role_certificate(&root, &operator, &role, &peer,
                &context.run_id, now, &revoked).unwrap_err(), DynStatus::REVOKED);
        }
    }
}
