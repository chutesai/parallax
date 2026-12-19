use pxp2p::parallax_cbor::*;
use pxp2p::parallax_dht::*;
use pxp2p::parallax_trust::*;
fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../tests/fixtures/dyn_contracts/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}
#[test]
fn parallax_golden_vectors_g0_g1_g2_b1_9() {
    let g0 = map(&[("v", Value::Uint(1)), ("n", Value::Uint(0))]);
    assert_eq!(encode(&g0).unwrap(), fixture("g0_map_sort.cbor"));
    let seed: [u8; 32] = fixture("keys/rfc8032_test1_seed.bin").try_into().unwrap();
    let pubkey = pubkey_of_seed(&seed);
    assert_eq!(pubkey.to_vec(), fixture("keys/rfc8032_test1_pub.bin"));
    let body = map(&[
        ("v", 1.into()),
        ("method", "Join".into()),
        ("run_id", "00000000000000000000000000000001".into()),
        ("sequence", 1.into()),
        ("incarnation", 1.into()),
        ("participant_id", participant_id(&pubkey).into()),
        ("payload_digest", Value::Bytes(vec![0; 32])),
    ]);
    assert_eq!(encode(&body).unwrap(), fixture("g1_rpc_auth_body.cbor"));
    assert_eq!(
        preimage("rpc-auth", &encode(&body).unwrap()).unwrap(),
        fixture("g1_rpc_auth_preimage.bin")
    );
    let signed = sign("rpc-auth", &body, &seed).unwrap();
    assert_eq!(signed, fixture("g2_rpc_auth_envelope.cbor"));
    let verified = verify("rpc-auth", &signed, |_| Some(pubkey)).unwrap();
    assert_eq!(
        hex::encode(verified.record_cid()),
        "015512205a396bc01a40b82334152054b2c4604e26b449e5048266523d4684655eb4ee66"
    );
    assert_eq!(
        hex::encode(verified.body_cid()),
        "01551220489a89d397dd8b53efc8e8bd022f20926be82fa54b75b87afd822c568dc9af8c"
    );
    assert_eq!(
        cid_text(&verified.body_cid()).unwrap(),
        "bafkreicitke5hf65rnj67shixubc6iesnpuc7jklow4hv7mcfrli3snprq"
    );
    assert_eq!(
        cid_text(&verified.record_cid()).unwrap(),
        "bafkreic2hfv4agsaxartifjakszmiycoe22etzieqjtfepkgqrsv5nhomy"
    );
    assert_eq!(
        hex::encode(kid(&pubkey)),
        format!("1220{}", participant_id(&pubkey))
    );
    assert_eq!(
        peer_id(&pubkey),
        libp2p::identity::PublicKey::from(
            libp2p::identity::ed25519::PublicKey::try_from_bytes(&pubkey).unwrap()
        )
        .to_peer_id()
        .to_bytes()
    );
}
#[test]
fn parallax_golden_vectors_g8_g11_g15_generic_checker() {
    let pk: [u8; 32] = fixture("keys/rfc8032_test1_pub.bin").try_into().unwrap();
    assert_eq!(
        verify(
            "heartbeat",
            &fixture("g2_rpc_auth_envelope.cbor"),
            |_| Some(pk)
        )
        .unwrap_err(),
        DynStatus::BAD_SIGNATURE
    );
    assert_eq!(
        verify(
            "heartbeat",
            &fixture("cases/g8_wrong_domain_envelope.cbor"),
            |_| Some(pk)
        )
        .unwrap_err(),
        DynStatus::BAD_SIGNATURE
    );
    for entry in std::fs::read_dir(format!(
        "{}/../tests/fixtures/dyn_contracts/cases",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
    {
        let e = entry.unwrap();
        let n = e.file_name().to_string_lossy().into_owned();
        if n.starts_with("g9_") || n.starts_with("g10_") || n.starts_with("g11_") {
            let result = decode(&std::fs::read(e.path()).unwrap());
            assert_eq!(result.is_ok(), n.contains("accept"), "{n}");
        }
    }
    assert_eq!(
        hex::encode(cid(&fixture("cases/g15_empty_array.cbor"))),
        "0155122076be8b528d0075f7aae98d6fa57a6d3c83ae480a8469e668d7b0af968995ac71"
    );
}
#[test]
fn parallax_golden_vectors_g12_at2_sequence_policy() {
    assert_eq!(check_sequence(5, b"a", Some((5, b"a"))), Ok(Change::Cache));
    assert_eq!(
        check_sequence(5, b"b", Some((5, b"a"))),
        Err(DynStatus::PAYLOAD_FORK)
    );
    assert_eq!(
        check_sequence(4, b"b", Some((5, b"a"))),
        Err(DynStatus::SEQ_REGRESSION)
    );
    assert_eq!(
        check_sequence(6, b"b", Some((5, b"a"))),
        Ok(Change::Replace)
    );
    assert_eq!(
        check_sequence(1_000_006, b"b", Some((5, b"a"))),
        Err(DynStatus::RECORD_REJECTED)
    );
}
#[path = "../../tests/dyn/x1/acceptance.rs"]
mod acceptance;
