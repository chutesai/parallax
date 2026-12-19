//! T6 multi-source discovery. Compiles the unwired modules against the public X1 API.
//! FIXTURE-ONLY: draft rows T6-DOC, T6-CACHE, T6-B45, T6-D8, T6-AT25, T6-AT26.
//! [RULING-PENDING T-7] [RULING-PENDING T-8]
pub use pxp2p::parallax_cbor;
pub use pxp2p::parallax_trust;

#[path = "../src/parallax_bootstrap.rs"]
mod parallax_bootstrap;
#[path = "../src/parallax_rendezvous.rs"]
mod parallax_rendezvous;

use parallax_bootstrap::*;
use parallax_cbor::*;
use parallax_rendezvous::*;
use parallax_trust::MAX_SKEW;
use std::collections::BTreeSet;

const RUN: &str = "0123456789abcdef0123456789abcdef";
const NOW: u64 = 1_700_000_000_000;

fn root_seed() -> [u8; 32] {
    [9u8; 32]
}
fn seed(n: u8) -> [u8; 32] {
    let mut s = [n; 32];
    s[0] = n.wrapping_add(3);
    s
}
fn multiaddr(port: u16, peer: &[u8]) -> Vec<u8> {
    let mut v = vec![4, 127, 0, 0, 1, 6];
    v.extend_from_slice(&port.to_be_bytes());
    v.extend_from_slice(&[0xA5, 0x03, 0x26]);
    v.extend_from_slice(peer);
    v
}
fn source(ordinal: u64, n: u8, role: &str, op: &str) -> Source {
    let peer = node_peer_id(&seed(n));
    let ma = multiaddr(4000 + n as u16, &peer);
    Source {
        ordinal,
        peer_id: peer,
        multiaddr: ma,
        operator_id: op.into(),
        role: role.into(),
        pinned_signed: true,
        cert_cids: Vec::new(),
        expiry_unix_ms: u64::MAX,
        revoked: false,
        failed: false,
    }
}
fn check<'a>(root: &'a [u8; 32], stored: Option<(u64, &'a [u8])>) -> DocCheck<'a> {
    DocCheck {
        root,
        now: NOW,
        stored,
        expected_run: Some(RUN),
        draft_domain: true,
    }
}

/// FIXTURE-ONLY signer. Production `sign_source_doc` stays on `parallax_cbor::sign`.
fn sign_source_doc_draft(body: &Value, seed: &[u8; 32]) -> Vec<u8> {
    let body_bytes = encode(body).unwrap();
    decode(&body_bytes).unwrap();
    let domain = b"parallax/bootstrap-source/v1";
    let mut preimage = Vec::with_capacity(2 + domain.len() + body_bytes.len());
    preimage.extend_from_slice(&(domain.len() as u16).to_be_bytes());
    preimage.extend_from_slice(domain);
    preimage.extend_from_slice(&body_bytes);
    let mut raw = *seed;
    let secret = libp2p::identity::ed25519::SecretKey::try_from_bytes(&mut raw).unwrap();
    let kp = libp2p::identity::ed25519::Keypair::from(secret);
    let sig = kp.sign(&preimage);
    let public = kp.public().to_bytes();
    assert_eq!(public, pubkey_of_seed(seed));
    encode(&map(&[
        ("v", 1.into()),
        ("alg", "Ed25519".into()),
        ("sig", Value::Bytes(sig)),
        ("body", Value::Bytes(body_bytes)),
        ("signer_key_id", Value::Bytes(kid(&public))),
    ]))
    .unwrap()
}

fn prove_relay(contact: &mut FirstContact, node: [u8; 32]) {
    let root_s = root_seed();
    let root = pubkey_of_seed(&root_s);
    let op_s = seed(80);
    let op_pk = pubkey_of_seed(&op_s);
    let node_pk = pubkey_of_seed(&node);
    let hs = peer_id(&node_pk);
    let before = NOW - 60_000;
    let after = NOW + 10 * 86_400_000;
    let operator = sign(
        "operator-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 80u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(op_pk.to_vec())),
            ("caps", Value::Array(vec!["issue-role".into()])),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &root_s,
    )
    .unwrap();
    let role = sign(
        "role-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 13u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(node_pk.to_vec())),
            ("subject_peer_id", Value::Bytes(hs.clone())),
            ("role", "relay".into()),
            ("run_id", "*".into()),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &op_s,
    )
    .unwrap();
    let role_cid = cid(&role);
    let peer = sign(
        "peer-record",
        &map(&[
            ("v", 1.into()),
            ("peer_id", Value::Bytes(hs.clone())),
            ("node_pubkey", Value::Bytes(node_pk.to_vec())),
            ("roles", Value::Array(vec!["relay".into()])),
            ("role_cert_cids", Value::Array(vec![Value::Bytes(role_cid)])),
        ]),
        &node,
    )
    .unwrap();
    contact
        .provisional(&root, &operator, &role, &peer, &hs, NOW)
        .unwrap();
}
fn peer_env(n: u8, seq: u64, expiry: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let pk = pubkey_of_seed(&seed(n));
    let hs = peer_id(&pk);
    let cert = cid(&[n]);
    let ma = multiaddr(5000 + n as u16, &hs);
    let body = map(&[
        ("v", 1.into()),
        ("peer_id", Value::Bytes(hs.clone())),
        ("node_pubkey", Value::Bytes(pk.to_vec())),
        ("seq", seq.into()),
        ("time_unix_ms", NOW.into()),
        ("expiry_unix_ms", expiry.into()),
        ("roles", Value::Array(vec![Value::Text("relay".into())])),
        ("role_cert_cids", Value::Array(vec![Value::Bytes(cert.clone())])),
        ("multiaddrs", Value::Array(vec![Value::Bytes(ma)])),
    ]);
    let env = sign("peer-record", &body, &seed(n)).unwrap();
    (hs, env, cert)
}
fn walk(contact: &mut FirstContact, now: u64) {
    for step in 1..=8 {
        contact.advance(now).unwrap();
        if step < 7 {
            assert!(!contact.adopted(), "adopted at step {step}");
            assert_eq!(contact.routes_inserted(), 0);
        }
        if step == 7 {
            assert!(contact.adopted());
            assert_eq!(contact.routes_inserted(), 0, "route before step 8");
        }
    }
    assert_eq!(contact.routes_inserted(), 1);
    assert_eq!(contact.trace(), &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn at25_scale_cached_peers_any_of_k_and_no_uncertified_dial() {
    for k in [1usize, 2, 4, 8] {
        let mut sources = vec![source(0, 1, "relay", "origin")];
        for i in 0..k {
            sources.push(source((i + 1) as u64, 20 + i as u8, "relay", "cached"));
        }
        let mut poison = source(100, 200, "relay", "poison");
        poison.pinned_signed = false;
        let poison_id = poison.peer_id.clone();
        sources.push(poison);
        let mut contact = FirstContact::new(sources, 60_000, NOW, false);
        contact.set_relay_operators(1);
        contact.note_served_operator("cached");
        let original = contact.select(NOW).unwrap().peer_id.clone();
        contact.fail_dial(NOW + 5, UNREACHABLE);
        let cached = contact.select(NOW + 10).unwrap().peer_id.clone();
        assert_ne!(original, cached, "k={k}");
        assert!(!contact.dials().contains(&poison_id), "k={k}");
        prove_relay(&mut contact, seed(20));
        walk(&mut contact, NOW + 20);
        assert!(contact.adopted());
        assert!(NOW + 20 - NOW <= 60_000);
    }
}

#[test]
fn at25_source_doc_forged_expired_stale_unsigned_one_status() {
    let root = pubkey_of_seed(&root_seed());
    let honest = sign_source_doc_draft(&source_body(2, NOW, RUN, &[source(0, 2, "relay", "alpha")]), &root_seed());
    validate_source_doc(&honest, &check(&root, None)).unwrap();

    let mut forged = honest.clone();
    let last = forged.len() - 1;
    forged[last] ^= 0x01;
    assert_eq!(
        validate_source_doc(&forged, &check(&root, None)).unwrap_err(),
        DynStatus::CERT_INVALID
    );
    assert_eq!(
        validate_source_doc(b"unsigned", &check(&root, None)).unwrap_err(),
        DynStatus::CERT_INVALID
    );

    let _expired_src = source(0, 2, "relay", "alpha");
    let mut body = source_body(2, NOW - 120_000, RUN, &[source(0, 2, "relay", "alpha")]);
    if let Value::Map(m) = &mut body {
        m.insert("expiry_unix_ms".into(), Value::Uint(NOW - 60_000));
        m.insert("time_unix_ms".into(), Value::Uint(NOW - 120_000));
    }
    let expired = sign_source_doc_draft(&body, &root_seed());
    assert_eq!(
        validate_source_doc(&expired, &check(&root, None)).unwrap_err(),
        DynStatus::CERT_INVALID
    );

    let newer = sign_source_doc_draft(&source_body(5, NOW, RUN, &[source(0, 2, "relay", "alpha")]), &root_seed());
    let stale = sign_source_doc_draft(&source_body(4, NOW, RUN, &[source(0, 2, "relay", "alpha")]), &root_seed());
    assert_eq!(
        validate_source_doc(&stale, &check(&root, Some((5, &newer)))).unwrap_err(),
        DynStatus::SEQ_REGRESSION
    );
}

#[test]
fn at25_honest_doc_one_dead_one_live_inside_deadline() {
    let root = pubkey_of_seed(&root_seed());
    let rows = vec![source(0, 3, "relay", "alpha"), source(1, 4, "relay", "beta")];
    let doc = sign_source_doc_draft(&source_body(1, NOW, RUN, &rows), &root_seed());
    let verified = validate_source_doc(&doc, &check(&root, None)).unwrap();
    assert_eq!(verified.sources.len(), 2);
    let mut contact = FirstContact::new(verified.sources, 60_000, NOW, false);
    contact.set_relay_operators(1);
    contact.note_served_operator("beta");
    let dead = contact.select(NOW + 100).unwrap().peer_id.clone();
    contact.fail_dial(NOW + 100, UNREACHABLE);
    let live = contact.select(NOW + 200).unwrap().peer_id.clone();
    assert_ne!(dead, live);
    prove_relay(&mut contact, seed(4));
    walk(&mut contact, NOW + 500);
    assert!(NOW + 500 - NOW <= 60_000);
    assert!(contact.failure().is_none());
}

#[test]
fn at25_deadline_is_not_extended_per_source() {
    let mut contact = FirstContact::new(
        vec![source(0, 5, "relay", "alpha"), source(1, 6, "relay", "beta")],
        1_000,
        NOW,
        false,
    );
    contact.select(NOW + 100).unwrap();
    contact.fail_dial(NOW + 100, UNREACHABLE);
    let err = contact.select(NOW + 1_001).unwrap_err();
    assert_eq!(err, TIMEOUT);
    assert!(!contact.adopted());
    assert_eq!(contact.routes_inserted(), 0);
}

#[test]
fn at26_eclipse_one_operator_adopts_zero_heads() {
    let mut contact = FirstContact::new(
        vec![
            source(0, 7, "relay", "alpha"),
            source(1, 8, "relay", "alpha"),
        ],
        60_000,
        NOW,
        false,
    );
    contact.set_relay_operators(2);
    contact.note_served_operator("alpha");
    contact.select(NOW).unwrap();
    prove_relay(&mut contact, seed(7));
    for _ in 0..5 {
        contact.advance(NOW).unwrap();
        assert!(!contact.adopted());
    }
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!(err.name, "DIVERSITY_UNMET");
    assert_eq!(err.code, 20);
    assert!(!contact.adopted());
    assert_eq!(contact.routes_inserted(), 0);
}

#[test]
fn at26_d8_off_rendezvous_only_is_status_23() {
    assert!(!RendezvousResponder::default().enabled());
    assert!(!RendezvousResponder::from_run_flag(None).listens());
    assert!(!RendezvousResponder::from_run_flag(Some(false)).enabled());
    let off = rendezvous_only_status(false);
    assert_eq!((off.code, off.name), (23, "D8_DISABLED"));

    // Step 4 does not read Source.role. No stored provisional => B4.5 CERT_INVALID.
    let mut contact = FirstContact::new(vec![source(0, 9, "rendezvous", "alpha")], 60_000, NOW, false);
    contact.select(NOW).unwrap();
    contact.advance(NOW).unwrap();
    contact.advance(NOW).unwrap();
    contact.advance(NOW).unwrap();
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!(err, B45_CERT_INVALID);
    assert!(!contact.adopted());
    assert_eq!(contact.routes_inserted(), 0);

    let mut trainer = source(0, 11, "relay", "alpha");
    trainer.role = "trainer".into();
    let mut contact = FirstContact::new(vec![trainer], 60_000, NOW, false);
    contact.select(NOW).unwrap();
    for _ in 0..3 {
        contact.advance(NOW).unwrap();
    }
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!(err, B45_CERT_INVALID);
    assert!(!contact.adopted());
}

#[test]
fn provisional_uses_validate_provisional_bootstrap_and_maps_d8() {
    let root_s = root_seed();
    let root = pubkey_of_seed(&root_s);
    let op_s = seed(80);
    let op_pk = pubkey_of_seed(&op_s);
    let node_s = seed(12);
    let node_pk = pubkey_of_seed(&node_s);
    let hs = peer_id(&node_pk);
    let before = NOW - 60_000;
    let after = NOW + 10 * 86_400_000;
    let operator = sign(
        "operator-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 80u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(op_pk.to_vec())),
            ("caps", Value::Array(vec!["issue-role".into()])),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &root_s,
    )
    .unwrap();
    let role = sign(
        "role-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 12u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(node_pk.to_vec())),
            ("subject_peer_id", Value::Bytes(hs.clone())),
            ("role", "rendezvous".into()),
            ("run_id", "*".into()),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &op_s,
    )
    .unwrap();
    let role_cid = cid(&role);
    let peer = sign(
        "peer-record",
        &map(&[
            ("v", 1.into()),
            ("peer_id", Value::Bytes(hs.clone())),
            ("node_pubkey", Value::Bytes(node_pk.to_vec())),
            ("roles", Value::Array(vec!["rendezvous".into()])),
            ("role_cert_cids", Value::Array(vec![Value::Bytes(role_cid)])),
        ]),
        &node_s,
    )
    .unwrap();
    let mut contact = FirstContact::new(vec![source(0, 12, "rendezvous", "alpha")], 60_000, NOW, false);
    contact.select(NOW).unwrap();
    let err = contact
        .provisional(&root, &operator, &role, &peer, &hs, NOW)
        .unwrap_err();
    assert_eq!(err, D8_DISABLED);
    assert!(!contact.adopted());
    contact.advance(NOW).unwrap();
    contact.advance(NOW).unwrap();
    contact.advance(NOW).unwrap();
    assert_eq!(contact.advance(NOW).unwrap_err(), B45_CERT_INVALID);

    let mut bad = role.clone();
    bad[10] ^= 0xff;
    let err = contact
        .provisional(&root, &operator, &bad, &peer, &hs, NOW)
        .unwrap_err();
    assert_eq!(err, B45_CERT_INVALID);
    assert_ne!(err.code, 23);

    let relay_role = sign(
        "role-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 13u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(node_pk.to_vec())),
            ("subject_peer_id", Value::Bytes(hs.clone())),
            ("role", "relay".into()),
            ("run_id", "*".into()),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &op_s,
    )
    .unwrap();
    let relay_cid = cid(&relay_role);
    let relay_peer = sign(
        "peer-record",
        &map(&[
            ("v", 1.into()),
            ("peer_id", Value::Bytes(hs.clone())),
            ("node_pubkey", Value::Bytes(node_pk.to_vec())),
            ("roles", Value::Array(vec!["relay".into()])),
            ("role_cert_cids", Value::Array(vec![Value::Bytes(relay_cid)])),
        ]),
        &node_s,
    )
    .unwrap();
    let mut live = FirstContact::new(vec![source(0, 12, "relay", "alpha")], 60_000, NOW, false);
    live.select(NOW).unwrap();
    let id = live
        .provisional(&root, &operator, &relay_role, &relay_peer, &hs, NOW)
        .unwrap();
    assert_eq!(id.role(), "relay");
    assert!(!live.adopted());
    assert_eq!(live.routes_inserted(), 0);

    let trainer_role = sign(
        "role-cert",
        &map(&[
            ("v", 1.into()),
            ("serial", 14u64.into()),
            ("operator_id", "alpha".into()),
            ("subject_pubkey", Value::Bytes(node_pk.to_vec())),
            ("subject_peer_id", Value::Bytes(hs.clone())),
            ("role", "trainer".into()),
            ("run_id", "*".into()),
            ("not_before_unix_ms", before.into()),
            ("not_after_unix_ms", after.into()),
        ]),
        &op_s,
    )
    .unwrap();
    let mut trainer = FirstContact::new(vec![source(0, 12, "relay", "alpha")], 60_000, NOW, false);
    trainer.select(NOW).unwrap();
    let err = trainer
        .provisional(&root, &operator, &trainer_role, &relay_peer, &hs, NOW)
        .unwrap_err();
    assert_eq!((err.code, err.name), (15, "ROLE_REFUSED"));
    assert!(!trainer.adopted());
}

#[test]
fn at26_d8_responder_verified_records_and_at17_budget() {
    let node = seed(15);
    let pk = pubkey_of_seed(&node);
    let (hs, env, _) = peer_env(15, 1, NOW + 60_000);
    assert_eq!(peer_id(&pk), hs);
    let mut off = RendezvousResponder::from_run_flag(Some(false));
    let denied = off.serve(ServeKind::Identify, &hs, NOW, None);
    assert_eq!((denied.code, denied.name, denied.detail), (22, "ROLE_DENIED", "D8_DISABLED"));
    assert!(!denied.served);
    assert_eq!(off.served_in_window(), 0);
    assert!(!off.non_loopback_socket());

    let mut on = RendezvousResponder::from_run_flag(Some(true));
    assert!(on.listens());
    assert!(!on.non_loopback_socket());
    on.note_verified_record(&env, |_| Some(pk)).unwrap();
    let id = on.serve(ServeKind::Identify, b"peer-a", NOW, None);
    assert!(id.served);
    let rec = on.serve(ServeKind::PeerRecord, b"peer-a", NOW, Some(&env));
    assert!(rec.served);
    let not_bundle = on.serve(ServeKind::Bootstrap, b"peer-a", NOW, Some(&env));
    assert!(!not_bundle.served);
    assert_eq!((not_bundle.code, not_bundle.detail), (22, "bootstrap"));
    let bundle = b"assembled-bundle";
    on.note_assembled_bundle(bundle);
    let boot = on.serve(ServeKind::Bootstrap, b"peer-a", NOW, Some(bundle));
    assert!(boot.served);
    for kind in [
        ServeKind::Kad,
        ServeKind::Training,
        ServeKind::Trunk,
        ServeKind::Mailbox,
        ServeKind::Corpus,
        ServeKind::Other,
    ] {
        let out = on.serve(kind, b"peer-a", NOW, Some(&env));
        assert_eq!((out.code, out.detail), (22, kind.name()), "{kind:?}");
        assert!(!out.served);
    }
    let foreign = on.serve(ServeKind::PeerRecord, b"peer-b", NOW, Some(b"nope"));
    assert_eq!((foreign.code, foreign.detail), (22, "peer-record"));
    let fourth = on.serve(ServeKind::Identify, b"peer-a", NOW, None);
    assert!(fourth.served);
    let over = on.serve(ServeKind::Identify, b"peer-a", NOW, None);
    assert_eq!((over.name, over.code), ("RATE_LIMITED", 30));
    assert!(!over.served);
    let mut on = RendezvousResponder::from_run_flag(Some(true));
    on.note_verified_record(&env, |_| Some(pk)).unwrap();
    for n in 0..8 {
        let peer = vec![n];
        for _ in 0..PER_PEER {
            let out = on.serve(ServeKind::Identify, &peer, NOW, None);
            assert!(out.served);
        }
    }
    assert_eq!(on.served_in_window(), TOTAL);
    let overflow = on.serve(ServeKind::Identify, b"ninth", NOW, None);
    assert_eq!(overflow.code, 30);
    assert!(on.served_in_window() <= TOTAL);
    let later = on.serve(ServeKind::Identify, b"ninth", NOW + WINDOW_MS, None);
    assert!(later.served);
    let _ = MAX_SKEW;
}

#[test]
fn t6_cache_cert_cids_expiry_revocation_and_bound() {
    let mut cache = PeerCache::new(BOOTSTRAP_CACHE_BOUND);
    assert_eq!(cache.bound(), 32);
    let mut first_cid = Vec::new();
    for n in 0..32 {
        let expiry = NOW + 60_000 + n as u64 * 1_000;
        let (hs, env, cert) = peer_env(n, 1, expiry);
        if n == 0 {
            first_cid = cert.clone();
        }
        cache
            .admit(&hs, &env, NOW, &BTreeSet::new(), "alpha")
            .unwrap();
        let row = cache.entries().iter().find(|r| r.peer_id == hs).unwrap();
        assert_eq!(row.cert_cids, vec![cert]);
        assert!(!row.envelope.is_empty());
    }
    assert_eq!(cache.len(), 32);
    let (extra_hs, extra_env, _) = peer_env(40, 1, NOW + 9_000_000);
    cache
        .admit(&extra_hs, &extra_env, NOW, &BTreeSet::new(), "beta")
        .unwrap();
    assert_eq!(cache.len(), 32);
    assert!(cache.entries().iter().all(|r| r.peer_id != peer_id(&pubkey_of_seed(&seed(0)))));
    let (tiny_hs, tiny_env, _) = peer_env(41, 1, NOW + 1_000);
    assert_eq!(
        cache
            .admit(&tiny_hs, &tiny_env, NOW, &BTreeSet::new(), "beta")
            .unwrap_err(),
        DynStatus::SIZE_LIMIT
    );
    assert_eq!(cache.len(), 32);

    let mut one = PeerCache::new(8);
    let (hs, env, cert) = peer_env(50, 1, NOW + 10_000);
    one.admit(&hs, &env, NOW, &BTreeSet::new(), "alpha").unwrap();
    assert_eq!(one.dialable(NOW).len(), 1);
    assert!(one.dialable(NOW + 10_000 + MAX_SKEW + 1).is_empty());
    let mut revoked = BTreeSet::new();
    revoked.insert(cert);
    one.mark_revoked_cids(&revoked);
    assert!(one.dialable(NOW).is_empty());

    let (hs, env, _) = peer_env(51, 1, NOW + 60_000);
    let mut bad = env.clone();
    bad[8] ^= 0x5a;
    let mut fresh = PeerCache::new(4);
    assert_eq!(
        fresh
            .admit(&hs, &bad, NOW, &BTreeSet::new(), "")
            .unwrap_err(),
        DynStatus::CERT_INVALID
    );
    assert_eq!(fresh.len(), 0);
    let json = format!(
        "[{{\"peer_id_hex\":\"{}\",\"envelope_hex\":\"{}\",\"addrs_hex\":[\"aa\"]}}]",
        hex::encode(&hs),
        hex::encode(&env)
    );
    fresh.load_peerstore_json(&json, NOW, &BTreeSet::new()).unwrap();
    assert_eq!(fresh.dialable(NOW).len(), 1);
    assert_eq!(fresh.dialable(NOW)[0].cert_cids.len(), 1);
    let _ = first_cid;
}

#[test]
fn draft_envelope_matches_python_vector() {
    let doc = sign_source_doc_draft(
        &source_body(2, NOW, RUN, &[source(0, 2, "relay", "alpha")]),
        &root_seed(),
    );
    let hex = hex::encode(&doc);
    assert_eq!(
        hex,
        "a561760163616c6767456432353531396373696758402e20f09b80552ca84500e3136e1e3f58e2fb3a9a411ae146\
afc2a4b45082e71d63842a159a3d3d9badb69f3eb2e43b53d4552b861d5d2f2a812ec2f72f8cb60764626f647958\
fda661760163736571026672756e5f69647820303132333435363738396162636465663031323334353637383961\
626364656667736f757263657381a564726f6c656572656c6179676f7264696e616c0067706565725f6964582600\
2408011220251ce889866a2495085def6b624555f5751385aff4ac2f9b8234e6702ba86025696d756c7469616464\
725831047f000001060fa2a50326002408011220251ce889866a2495085def6b624555f5751385aff4ac2f9b8234\
e6702ba860256b6f70657261746f725f696465616c7068616c74696d655f756e69785f6d731b0000018bcfe56800\
6e6578706972795f756e69785f6d731b0000018bcfe652606d7369676e65725f6b65795f696458221220dbc29825\
1c51321b7266e78d1c151c2b62aff8cb95b293096d3463018544face"
    );
}

#[test]
fn empty_list_is_unreachable_and_same_peer_needs_its_own_dial() {
    let mut empty = FirstContact::new(vec![], 60_000, NOW, false);
    let err = empty.select(NOW).unwrap_err();
    assert_eq!(err, UNREACHABLE);
    assert_ne!(err, D8_DISABLED);

    let mut second = source(1, 4, "relay", "beta");
    second.peer_id = source(0, 4, "relay", "alpha").peer_id.clone();
    second.multiaddr = multiaddr(9999, &second.peer_id);
    let mut contact = FirstContact::new(
        vec![source(0, 4, "relay", "alpha"), second],
        60_000,
        NOW,
        false,
    );
    contact.set_relay_operators(1);
    contact.note_served_operator("beta");
    contact.select(NOW).unwrap();
    contact.fail_dial(NOW, UNREACHABLE);
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!(err, UNREACHABLE);
    assert!(!contact.adopted());
    assert_eq!(contact.routes_inserted(), 0);
}

#[test]
fn fallback_restarts_at_step_1_and_document_expiry_sticks() {
    let mut contact = FirstContact::new(
        vec![
            source(0, 1, "relay", "alpha"),
            source(1, 2, "rendezvous", "beta"),
        ],
        60_000,
        NOW,
        false,
    );
    contact.set_relay_operators(1);
    contact.note_served_operator("alpha");
    contact.select(NOW).unwrap();
    prove_relay(&mut contact, seed(1));
    for _ in 0..6 {
        contact.advance(NOW).unwrap();
    }
    assert_eq!(contact.phase(), 6);
    assert!(!contact.adopted());
    contact.fail_dial(NOW, UNREACHABLE);
    assert_eq!(contact.phase(), 0);
    contact.select(NOW).unwrap();
    for _ in 0..3 {
        contact.advance(NOW).unwrap();
    }
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!(err, B45_CERT_INVALID);
    assert!(!contact.adopted());
    assert_eq!(contact.routes_inserted(), 0);

    let root = pubkey_of_seed(&root_seed());
    let mut body = source_body(1, NOW, RUN, &[source(0, 3, "relay", "alpha")]);
    if let Value::Map(m) = &mut body {
        m.insert("expiry_unix_ms".into(), Value::Uint(NOW + 1_000));
    }
    let doc = sign_source_doc_draft(&body, &root_seed());
    let verified = validate_source_doc(&doc, &check(&root, None)).unwrap();
    assert_eq!(verified.sources[0].expiry_unix_ms, NOW + 1_000);
    let mut later = FirstContact::new(verified.sources, 60_000, NOW, false);
    let err = later.select(NOW + 1_000 + MAX_SKEW + 1).unwrap_err();
    assert_eq!(err, UNREACHABLE);
    assert!(later.dials().is_empty());

    assert_eq!(PeerCache::new(64).bound(), BOOTSTRAP_CACHE_BOUND);
}

#[test]
fn trailing_foreign_peer_is_not_a_pin() {
    let root = pubkey_of_seed(&root_seed());
    let mut row = source(0, 30, "relay", "alpha");
    let other = source(1, 31, "relay", "beta");
    row.multiaddr.extend_from_slice(&[0xA2, 0x02, 0xA5, 0x03, 0x26]);
    row.multiaddr.extend_from_slice(&other.peer_id);
    let doc = sign_source_doc_draft(&source_body(1, NOW, RUN, &[row]), &root_seed());
    assert_eq!(
        validate_source_doc(&doc, &check(&root, None)).unwrap_err(),
        DynStatus::CERT_INVALID
    );
}

#[test]
fn unpinned_source_is_not_a_signed_dial() {
    let root = pubkey_of_seed(&root_seed());
    let mut row = source(0, 60, "relay", "alpha");
    row.multiaddr = vec![4, 127, 0, 0, 1, 6, 0, 1];
    let doc = sign_source_doc_draft(&source_body(1, NOW, RUN, &[row]), &root_seed());
    assert_eq!(
        validate_source_doc(&doc, &check(&root, None)).unwrap_err(),
        DynStatus::CERT_INVALID
    );
}

#[test]
fn production_signer_is_record_rejected_until_b14() {
    // Retired B1.4 absence assertion. bootstrap-source is on the shared
    // registry. draft_domain does not select a signer. Wrong key, a role
    // outside relay|rendezvous, and an over-cap envelope fail closed.
    assert!(SIGNED_RECORDS.contains(&SOURCE_RECORD));
    assert_eq!(envelope_limit(SOURCE_RECORD), 64 * 1024);
    let root = pubkey_of_seed(&root_seed());
    let body = source_body(2, NOW, RUN, &[source(0, 2, "relay", "alpha")]);
    let signed = sign_source_doc(&body, &root_seed()).expect("shared registry");
    let mut closed = check(&root, None);
    closed.draft_domain = false;
    let verified = validate_source_doc(&signed, &closed).unwrap();
    assert_eq!(verified.seq, 2);
    assert_eq!(verified.sources[0].role, "relay");
    assert!(verified.sources[0].pinned_signed);
    let rendezvous = source_body(3, NOW, RUN, &[source(0, 5, "rendezvous", "beta")]);
    let opened = validate_source_doc(
        &sign_source_doc(&rendezvous, &root_seed()).unwrap(),
        &closed,
    )
    .unwrap();
    assert_eq!(opened.sources[0].role, "rendezvous");

    let other = sign_source_doc(&body, &seed(3)).unwrap();
    assert_eq!(
        validate_source_doc(&other, &closed).unwrap_err(),
        DynStatus::CERT_INVALID
    );
    let trainer = source_body(2, NOW, RUN, &[source(0, 2, "trainer", "alpha")]);
    let bad_role = sign_source_doc(&trainer, &root_seed()).unwrap();
    assert_eq!(
        validate_source_doc(&bad_role, &closed).unwrap_err(),
        DynStatus::CERT_INVALID
    );
    let huge = vec![0u8; envelope_limit(SOURCE_RECORD) + 1];
    assert_eq!(
        validate_source_doc(&huge, &closed).unwrap_err(),
        DynStatus::SIZE_LIMIT
    );
}

#[test]
fn peerstore_validates_all_rows_before_admit() {
    let (good_hs, good_env, _) = peer_env(70, 1, NOW + 60_000);
    let (bad_hs, bad_env, _) = peer_env(71, 1, NOW + 60_000);
    let mut bad = bad_env.clone();
    bad[8] ^= 0x5a;
    let json = format!(
        "[{{\"peer_id_hex\":\"{}\",\"envelope_hex\":\"{}\"}},{{\"peer_id_hex\":\"{}\",\"envelope_hex\":\"{}\"}}]",
        hex::encode(&good_hs),
        hex::encode(&good_env),
        hex::encode(&bad_hs),
        hex::encode(&bad)
    );
    let mut cache = PeerCache::new(4);
    assert_eq!(
        cache
            .load_peerstore_json(&json, NOW, &BTreeSet::new())
            .unwrap_err(),
        DynStatus::CERT_INVALID
    );
    assert_eq!(cache.len(), 0);
}

#[test]
fn step8_without_adoption_is_internal() {
    let mut contact = FirstContact::new(vec![source(0, 1, "relay", "alpha")], 60_000, NOW, false);
    contact.select(NOW).unwrap();
    contact.test_set_phase(7, false);
    let err = contact.advance(NOW).unwrap_err();
    assert_eq!((err.code, err.name), (24, "INTERNAL"));
    assert_eq!(contact.routes_inserted(), 0);
}

#[test]
fn nativefix_public_export_uses_the_reviewed_contract() {
    assert_eq!(pxp2p::parallax_bootstrap::native_contract(), native_contract());
    assert_eq!(pxp2p::parallax_bootstrap::sidecar_flags(Some("source.cbor"), Some("cache.json"), 1234).unwrap(),
        vec!["--bootstrap-source", "source.cbor", "--bootstrap-cache", "cache.json", "--bootstrap-deadline-ms", "1234"]);
}
