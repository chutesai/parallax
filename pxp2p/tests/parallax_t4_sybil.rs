//! FIXTURE-ONLY: draft T4-B1/E1/G1, AT-26@scale and AT-33.sybil.3 components.
pub use pxp2p::{parallax_cbor, parallax_trust};
#[path = "../src/parallax_sybil.rs"]
mod parallax_sybil;
use parallax_cbor::*;
use parallax_sybil::*;
use parallax_trust::*;
use std::{collections::BTreeSet, net::{IpAddr, Ipv4Addr, Ipv6Addr}};

fn limits() -> BucketLimits {
    // [RULING-PENDING T-5] Scaled test retains B4 caps; never widens them.
    BucketLimits { capacity: 20, per_operator: 2, per_ipv4_prefix: 2, per_ipv6_prefix: 2 }
}
fn entry(n: u32, operator: &str, prefix: u8) -> BucketEntry {
    BucketEntry { peer: n.to_be_bytes().to_vec(), operator: operator.into(),
        ip: IpAddr::V4(Ipv4Addr::new(192, 0, prefix, (n % 250 + 1) as u8)) }
}
fn apply(bucket: &mut Vec<BucketEntry>, plan: RoutePlan) {
    if let Some(victim) = plan.remove { bucket.retain(|e| e.peer != victim); }
    bucket.retain(|e| e.peer != plan.entry.peer);
    bucket.push(plan.entry);
}
#[test]
fn at26_scale_1_thousand_sybils_zero_slots_beyond_caps() {
    let identities: Vec<_> = (0..1000u32)
        .map(|n| peer_id(&pubkey_of_seed(&sha256(&n.to_be_bytes()))))
        .collect();
    for (per_operator, per_prefix) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
        let caps = BucketLimits { per_operator, per_ipv4_prefix: per_prefix, ..limits() };
        for step in [1u32, 37, 999] {
            let mut bucket = Vec::new();
            let mut refused = 0;
            for j in 0..1000 {
                let n = (j * step) % 1000;
                let mut e = entry(n, &["alpha", "beta", "gamma"][(n % 3) as usize], (n % 4) as u8);
                e.peer = identities[n as usize].clone();
                match plan_bucket_insert(&e, &bucket, caps) {
                    Ok(plan) => apply(&mut bucket, plan),
                    Err(DynStatus::RECORD_REJECTED) => refused += 1,
                    Err(s) => panic!("unexpected {s:?}"),
                }
                assert!(bucket.len() <= 3 * per_operator);
                for op in ["alpha", "beta", "gamma"] {
                    assert!(bucket.iter().filter(|e| e.operator == op).count() <= per_operator);
                }
                for prefix in 0..4 {
                    assert!(bucket.iter().filter(|e| match e.ip { IpAddr::V4(ip) => ip.octets()[2] == prefix, _ => false }).count() <= per_prefix);
                }
            }
            assert!(refused >= 994);
        }
    }
}
#[test]
fn b4_full_bucket_displaces_redundancy_and_protects_last_operator() {
    let caps = BucketLimits { capacity: 3, ..limits() };
    let bucket = vec![entry(1, "honest", 1), entry(2, "sybil", 2), entry(3, "sybil", 3)];
    let candidate = entry(4, "new", 4);
    let plan = plan_bucket_insert(&candidate, &bucket, caps).unwrap();
    assert!(matches!(plan.remove.as_deref(), Some([0, 0, 0, 2]) | Some([0, 0, 0, 3])));
    let unique = vec![entry(1, "honest", 1), entry(2, "other", 1), entry(3, "third", 2)];
    // Shared prefix does not authorize dropping the last peer of an operator.
    assert_eq!(plan_bucket_insert(&candidate, &unique, caps).unwrap_err(), DynStatus::RECORD_REJECTED);
    let mut reverse = bucket.clone(); reverse.reverse();
    assert_eq!(plan.remove, plan_bucket_insert(&candidate, &reverse, caps).unwrap().remove);
}
#[test]
fn b4_same_ip_refresh_mapped_ipv4_ipv6_and_invalid_snapshot() {
    let first = entry(1, "alpha", 1);
    let mut duplicate = entry(2, "beta", 2); duplicate.ip = first.ip;
    assert!(plan_bucket_insert(&duplicate, &[first.clone()], limits()).is_err());
    let mut mapped = duplicate.clone();
    mapped.ip = match first.ip { IpAddr::V4(ip) => IpAddr::V6(ip.to_ipv6_mapped()), _ => unreachable!() };
    assert!(plan_bucket_insert(&mapped, &[first.clone()], limits()).is_err());
    assert!(plan_bucket_insert(&first, &[first.clone()], limits()).unwrap().refresh);
    let mut forged = first.clone(); forged.operator = "forged".into();
    assert_eq!(plan_bucket_insert(&forged, &[first.clone()], limits()).unwrap_err(), DynStatus::CERT_INVALID);
    assert_eq!(plan_bucket_insert(&duplicate, &[first.clone(), first], limits()).unwrap_err(), DynStatus::REFUSED_STATE);
    let v6 = |n| BucketEntry { peer: vec![n as u8], operator: format!("op{n}"),
        ip: IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 1, n, 0, 0, 0, 1)) };
    assert!(plan_bucket_insert(&v6(3), &[v6(1), v6(2)], limits()).is_err());
    for caps in [BucketLimits { capacity: 21, ..limits() }, BucketLimits { per_operator: 3, ..limits() }, BucketLimits { per_ipv4_prefix: 0, ..limits() }] {
        assert_eq!(plan_bucket_insert(&entry(4, "a", 4), &[], caps).unwrap_err(), DynStatus::RECORD_REJECTED);
    }
}

#[test]
fn at33_sybil3_crate_score_parameters_and_honest_calibration() {
    let p = GossipParameters::b4();
    p.peer_score().validate().unwrap();
    p.topic_score().validate().unwrap();
    p.thresholds().validate().unwrap();
    let key = libp2p::identity::Keypair::ed25519_from_bytes([42u8; 32]).unwrap();
    let mut gossip: libp2p::gossipsub::Behaviour = libp2p::gossipsub::Behaviour::new(
        libp2p::gossipsub::MessageAuthenticity::Signed(key),
        libp2p::gossipsub::ConfigBuilder::default().validate_messages().build().unwrap(),
    ).unwrap();
    gossip.with_peer_score(p.peer_score(), p.thresholds()).unwrap();
    gossip.set_topic_params(libp2p::gossipsub::IdentTopic::new("/parallax/test/heads"), p.topic_score()).unwrap();
    assert_eq!(p.topic_score().mesh_message_deliveries_weight, 0.0);
    assert_eq!(p.topic_score().first_message_deliveries_weight, 0.0);
    let mut history = InvalidHistory::default();
    // Honest peers can be quiet or colocated. Colocation remains a heuristic.
    for now in (0..3_600_000).step_by(1000) {
        let app = history.application_score(now, 2, &p).unwrap();
        assert!(app > p.graylist_threshold);
        assert!(!history.graylisted(now));
    }
    history.invalid(3_600_000, &p).unwrap();
    assert!(history.graylisted(3_600_000));
    // Even fully decayed topic penalties cannot lift a pinned graylist.
    for now in [3_600_000, 3_899_000, 4_199_999] {
        assert!(history.application_score(now, 1, &p).unwrap() + p.topic_score_cap < p.graylist_threshold);
    }
    assert_eq!(history.application_score(4_200_000, 1, &p).unwrap(), 0.0);
}
#[test]
fn at33_sybil3_hour_window_escalation_reset_and_monotone_time() {
    let p = GossipParameters::b4();
    let mut history = InvalidHistory::default();
    history.invalid(1000, &p).unwrap();
    history.invalid(2000, &p).unwrap();
    assert!(!history.alarm());
    history.invalid(3000, &p).unwrap();
    assert!(history.alarm());
    assert_eq!(history.graylist_until(), 3000 + p.extended_graylist_ms);
    assert_eq!(history.invalid(2999, &p), Err(DynStatus::REFUSED_STATE));
    for n in 4..1000 { history.invalid(n * 1000, &p).unwrap(); }
    assert!(history.retained_events() <= p.escalation_count);
    let mut spaced = InvalidHistory::default();
    for n in 0..3 { spaced.invalid(n * (p.escalation_window_ms + 1), &p).unwrap(); }
    assert!(!spaced.alarm());
    assert_eq!(InvalidHistory::default().invalid(u64::MAX, &p), Err(DynStatus::REFUSED_STATE));
}
fn sybil_record() -> Value {
    map(&[
        ("vouch_max_record_bytes", 4096u64.into()),
        ("vouch_max_lifetime_ms", 86_400_000u64.into()),
        ("puzzle_cost_bits", 8u64.into()),
        ("puzzle_max_record_bytes", 4096u64.into()),
        ("puzzle_challenge_ttl_ms", 60_000u64.into()),
        ("bucket_capacity", 20u64.into()),
        ("bucket_per_operator", 2u64.into()),
        ("bucket_per_ipv4_prefix", 2u64.into()),
        ("bucket_per_ipv6_prefix", 2u64.into()),
    ])
}
#[test]
fn t4_bucket_parameters_require_flat_sybil_policy() {
    // C-RC2-42.5 / C-RC2-46.2: flat sybil_policy; rate keys and nested limits are not knobs.
    assert_eq!(SybilPolicy::from_run_object(&map(&[])).unwrap_err(), DynStatus::MISSING_FIELD);
    let nested = map(&[("limits", map(&[("sybil_bucket", map(&[
        ("capacity", 20u64.into()), ("per_operator", 2u64.into()),
        ("per_ipv4_prefix", 2u64.into()), ("per_ipv6_prefix", 2u64.into()),
    ]))])), ("timing", map(&[("puzzle", map(&[("challenge_ttl_ms", 60_000u64.into())]))]))]);
    assert_eq!(SybilPolicy::from_run_object(&nested).unwrap_err(), DynStatus::MISSING_FIELD);
    let run = map(&[("sybil_policy", sybil_record())]);
    let policy = SybilPolicy::from_run_object(&run).unwrap();
    assert_eq!(policy.buckets.capacity, 20);
    assert_eq!(BucketLimits::from_run_object(&run).unwrap().per_operator, 2);
    for rate_key in ["key_rate_per_s", "prefix_rate_per_s", "asn_rate_per_s", "burst"] {
        let mut dropped = sybil_record();
        if let Value::Map(fields) = &mut dropped { fields.insert(rate_key.into(), 8u64.into()); }
        assert_eq!(SybilPolicy::from_run_object(&map(&[("sybil_policy", dropped)])).unwrap_err(), DynStatus::UNKNOWN_FIELD);
    }
    let mut extra = sybil_record();
    if let Value::Map(fields) = &mut extra { fields.insert("limits".into(), map(&[])); }
    assert_eq!(SybilPolicy::from_run_object(&map(&[("sybil_policy", extra)])).unwrap_err(), DynStatus::UNKNOWN_FIELD);
    let mut over = sybil_record();
    if let Value::Map(fields) = &mut over { fields.insert("bucket_capacity".into(), 0u64.into()); }
    assert_eq!(SybilPolicy::from_run_object(&map(&[("sybil_policy", over)])).unwrap_err(), DynStatus::RECORD_REJECTED);
}

#[path = "../../tests/dyn/t4/rust_vectors.rs"]
mod vectors;
#[test]
fn at26_scale_2_colluding_operator_and_authenticated_head_sources() {
    let set = vectors::relay_set();
    let colluding = BTreeSet::from([vectors::peer(1), vectors::peer(3)]);
    assert_eq!(head_sources(&set, &colluding), Err(DynStatus::DIVERSITY_UNMET));
    let mut foreign = colluding.clone(); foreign.insert(vectors::peer(77));
    assert_eq!(head_sources(&set, &foreign), Err(DynStatus::DIVERSITY_UNMET));
    let mut diverse = colluding; diverse.insert(vectors::peer(2));
    assert_eq!(head_sources(&set, &diverse), Ok(false));
    assert_eq!(head_sources(&vectors::single_operator_set(), &BTreeSet::from([vectors::peer(1)])), Ok(true));
}
#[test]
fn t4_scaled_gate_reuses_x1_real_peer_certificates_and_signed_address() {
    vectors::exercise_scaled_gate(limits());
}
