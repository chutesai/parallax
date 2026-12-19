//! C03 W1: the identical committed Python/Rust B1 vectors, using production APIs.
use pxp2p::parallax_cbor::*;
use pxp2p::parallax_trust::{check_lifetime, validate_crl, validate_role_certificate, EffectContext};
use serde_json::Value as Json;
use std::collections::BTreeMap;

fn vectors() -> Json {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/dyn_contracts/fin_domains/vectors.json"
    ))
    .unwrap()
}
fn bytes(v: &Json) -> Vec<u8> {
    hex::decode(v.as_str().unwrap()).unwrap()
}
fn pk(v: &Json) -> [u8; 32] {
    bytes(v).try_into().unwrap()
}
fn seed() -> [u8; 32] {
    *include_bytes!("../../tests/fixtures/dyn_contracts/keys/rfc8032_test1_seed.bin")
}
fn number(v: &Json) -> usize {
    v.as_u64().unwrap() as usize
}

#[test]
fn all_domains_canonical_preimage_signer_signature_and_cids() {
    let data = vectors();
    assert_eq!(data["domains"].as_array().unwrap().len(), 8);
    for row in data["domains"].as_array().unwrap() {
        let record = row["record"].as_str().unwrap();
        let raw = bytes(&row["envelope"]);
        let body = bytes(&row["body"]);
        let pubkey = pk(&row["signer"]);
        let verified = verify(record, &raw, |_| Some(pubkey)).unwrap();
        assert_eq!(encode(&decode(&body).unwrap()).unwrap(), body);
        assert_eq!(sign(record, &decode(&body).unwrap(), &seed()).unwrap(), raw);
        assert_eq!(preimage(record, &body).unwrap(), bytes(&row["preimage"]));
        assert_eq!(verified.signer_key_id, bytes(&row["signer_key_id"]));
        assert_eq!(verified.signer_pubkey, pubkey);
        assert_eq!(verified.body_bytes, body);
        assert_eq!(verified.body_cid(), bytes(&row["body_cid"]));
        assert_eq!(verified.record_cid(), bytes(&row["record_cid"]));
        assert_eq!(decode(&raw).unwrap().get("sig").unwrap().bytes().unwrap(), bytes(&row["signature"]));
        assert_eq!(envelope_limit(record), number(&row["cap"]));
    }
}

#[test]
fn identical_committed_negative_acceptance_and_statuses() {
    for row in vectors()["cases"].as_array().unwrap() {
        let record = row["record"].as_str().unwrap();
        let key = if row["signer"].is_null() { None } else { Some(pk(&row["signer"])) };
        let cap = row["max_size"].as_u64().map(|n| n as usize).unwrap_or(envelope_limit(record));
        let result = verify_with_limit(record, &bytes(&row["envelope"]), |_| key, cap);
        match result {
            Ok(_) => assert_eq!(row["status"], "OK", "{}", row["name"]),
            Err(status) => assert_eq!(format!("{status:?}"), row["status"].as_str().unwrap(), "{}", row["name"]),
        }
    }
}

#[test]
fn maximum_static_and_sealed_envelope_bytes() {
    for row in vectors()["domains"].as_array().unwrap() {
        let record = row["record"].as_str().unwrap();
        let cap = number(&row["cap"]);
        let boundary = &row["boundary"];
        let body = map(&[("v", 1.into()), ("pad", Value::Bytes(vec![0; number(&boundary["padding_bytes"])]))]);
        let body_bytes = encode(&body).unwrap();
        let raw = sign_bytes_with_limit(record, &body_bytes, &seed(), cap*2).unwrap();
        assert_eq!(raw.len(), cap);
        assert_eq!(cid(&body_bytes), bytes(&boundary["body_cid"]));
        assert_eq!(cid(&raw), bytes(&boundary["record_cid"]));
        assert_eq!(decode(&raw).unwrap().get("sig").unwrap().bytes().unwrap(), bytes(&boundary["signature"]));
        let pubkey = pk(&row["signer"]);
        assert!(verify_with_limit(record, &raw, |_| Some(pubkey), cap*2).is_ok());
        assert_eq!(verify_with_limit(record, &raw, |_| Some(pubkey), cap-1).unwrap_err(), DynStatus::SIZE_LIMIT);
        assert_eq!(sign_bytes_with_limit(record, &body_bytes, &seed(), cap-1), Err(DynStatus::SIZE_LIMIT));
        let over = map(&[("v", 1.into()), ("pad", Value::Bytes(vec![0; number(&boundary["padding_bytes"])+1]))]);
        assert_eq!(sign_bytes_with_limit(record, &encode(&over).unwrap(), &seed(), cap*2), Err(DynStatus::SIZE_LIMIT));
        let mut oversized = raw;
        oversized.push(0);
        assert_eq!(verify_with_limit(record, &oversized, |_| None, cap*2).unwrap_err(), DynStatus::SIZE_LIMIT);
    }
}

#[test]
fn every_operator_capability_has_identical_signed_bytes() {
    // This checks B1 bytes, not the pending WIRE-ABUSE-1 native capability parser.
    for row in vectors()["capabilities"].as_array().unwrap() {
        let doc = verify("operator-cert", &bytes(&row["envelope"]), |_| Some(pk(&row["signer"]))).unwrap();
        assert_eq!(doc.record_cid(), bytes(&row["record_cid"]));
        assert_eq!(doc.body.get("caps").unwrap().array().unwrap(), &[Value::Text(row["cap"].as_str().unwrap().into())]);
        assert_eq!(doc.body.get("v").unwrap(), &Value::Uint(1));
    }
}

#[test]
fn shared_certificate_chain_peer_expiry_and_revocations() {
    let data = vectors();
    let t = &data["trust"];
    let root = pk(&t["root"]);
    let control = pk(&t["control"]);
    let node = pk(&t["node"]);
    let binding = &t["binding"];
    let context = EffectContext {
        run_genesis_id: binding["run_genesis_id"].as_str().unwrap().into(),
        run_id: binding["run_id"].as_str().unwrap().into(),
        lineage_id: binding["lineage_id"].as_str().unwrap().into(),
    };
    let now = t["now"].as_u64().unwrap();
    let op = bytes(&t["operator_cert"]);
    let role = bytes(&t["role_cert"]);
    let peer = peer_id(&node);
    let clean = bytes(&t["crls"]["clean"]);
    let crl = validate_crl(&clean, &control, &root, &context, now, None).unwrap();
    let cert = validate_role_certificate(&root, &op, &role, &peer, &context.run_id, now, &crl).unwrap();
    assert_eq!(cert.peer_id(), peer);
    assert_eq!(cert.role(), "relay");
    assert_eq!(validate_role_certificate(&root, &op, &role, &[0;38], &context.run_id, now, &crl).unwrap_err(), DynStatus::CERT_INVALID);
    assert_eq!(validate_role_certificate(&root, &op, &role, &peer, &context.run_id, 1_005_000, &crl).unwrap_err(), DynStatus::EXPIRED);
    for name in ["role-revoked", "operator-revoked"] {
        let revoked = validate_crl(&bytes(&t["crls"][name]), &control, &root, &context, now, Some(&clean)).unwrap();
        assert_eq!(validate_role_certificate(&root, &op, &role, &peer, &context.run_id, now, &revoked).unwrap_err(), DynStatus::REVOKED);
    }
    // B2 chain unknown: the issuer does not resolve under a different root.
    assert_eq!(validate_role_certificate(&pubkey_of_seed(&[b'X';32]), &op, &role, &peer, &context.run_id, now, &crl).unwrap_err(), DynStatus::CERT_INVALID);
}

#[test]
fn receipt_lifetime_half_open_skew_matches_python() {
    let body = map(&[("not_before_unix_ms", 100_000.into()), ("expiry_unix_ms", 200_000.into())]);
    assert_eq!(check_lifetime(&body, 94_999, "expiry_unix_ms", 30*86400000), Err(DynStatus::NOT_YET_VALID));
    assert!(check_lifetime(&body, 95_000, "expiry_unix_ms", 30*86400000).is_ok());
    assert!(check_lifetime(&body, 204_999, "expiry_unix_ms", 30*86400000).is_ok());
    assert_eq!(check_lifetime(&body, 205_000, "expiry_unix_ms", 30*86400000), Err(DynStatus::EXPIRED));
}

#[test]
fn existing_registry_matches_python_and_unknown_domains_stay_closed() {
    let raw = sign("corpus-member-table", &map(&[("v", 1.into())]), &seed()).unwrap();
    assert!(verify("corpus-member-table", &raw, |_| Some(pubkey_of_seed(&seed()))).is_ok());
    assert_eq!(preimage("draft-domain", &[]), Err(DynStatus::RECORD_REJECTED));
}

fn wirefix_vectors() -> Json {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/dyn_contracts/fin_domains/wirefix.json"
    )).unwrap()
}

#[test]
fn schemafix_metadata_domains_versions_and_exact_bytes() {
    let data = wirefix_vectors();
    assert_eq!(data["domains"].as_array().unwrap().len(), 6);
    for row in data["domains"].as_array().unwrap() {
        let record = row["record"].as_str().unwrap();
        let body = bytes(&row["body"]);
        let raw = bytes(&row["envelope"]);
        let pubkey = pk(&row["signer"]);
        assert_eq!(metadata_version(record).unwrap(), row["version"].as_u64().unwrap());
        assert_eq!(envelope_limit(record), number(&row["cap"]));
        let v = verify_expected_metadata_with_limit(record, &raw, |_| Some(pubkey), 65536, &body).unwrap();
        assert_eq!(sign_bytes(record, &body, &seed()).unwrap(), raw);
        assert_eq!(v.body_cid(), bytes(&row["body_cid"]));
        assert_eq!(v.record_cid(), bytes(&row["record_cid"]));
        assert_eq!(preimage(record, &body).unwrap(), bytes(&row["preimage"]));
        assert_eq!(verify_with_limit(record, &raw, |_| Some(pubkey), raw.len()-1).unwrap_err(), DynStatus::SIZE_LIMIT);
        assert_eq!(sign_bytes_with_limit(record, &body, &seed(), raw.len()-1), Err(DynStatus::SIZE_LIMIT));
        // Full field descriptors and certified chain/effect mounts are nativefix-owned.
        for version in [0, 7] {
            let mut wrong = decode(&body).unwrap();
            if let Value::Map(ref mut fields) = wrong { fields.insert("v".into(), Value::Uint(version)); }
            let raw = sign(record, &wrong, &seed()).unwrap();
            let expected = if version > row["version"].as_u64().unwrap() { DynStatus::UNKNOWN_FIELD } else { DynStatus::RECORD_REJECTED };
            assert_eq!(verify_expected_metadata_with_limit(record, &raw, |_| Some(pubkey), 65536, &body).unwrap_err(), expected);
        }
        for version in [Value::Bool(true), Value::Text("2".into())] {
            let mut wrong = decode(&body).unwrap();
            if let Value::Map(ref mut fields) = wrong { fields.insert("v".into(), version); }
            let raw = sign(record, &wrong, &seed()).unwrap();
            assert_eq!(verify_expected_metadata_with_limit(record, &raw, |_| Some(pubkey), 65536, &body).unwrap_err(), DynStatus::RECORD_REJECTED);
        }
        let boundary = &row["boundary"];
        let synthetic = map(&[("v", 1.into()), ("pad", Value::Bytes(vec![0; number(&boundary["padding_bytes"])]))]);
        let bb = encode(&synthetic).unwrap();
        let mut at_cap = sign_bytes_with_limit(record, &bb, &seed(), 131072).unwrap();
        assert_eq!(at_cap.len(), 65536);
        assert_eq!(cid(&at_cap), bytes(&boundary["record_cid"]));
        assert_eq!(sign_bytes_with_limit(record, &bb, &seed(), 65535), Err(DynStatus::SIZE_LIMIT));
        at_cap.push(0);
        assert_eq!(verify_with_limit(record, &at_cap, |_| None, 131072).unwrap_err(), DynStatus::SIZE_LIMIT);
    }
}

#[test]
fn shared_wrong_faa_effect_bytes_are_refused() {
    for row in wirefix_vectors()["effects"].as_array().unwrap() {
        let result = verify_expected_metadata_with_limit(row["record"].as_str().unwrap(),
            &bytes(&row["envelope"]), |_| Some(pk(&row["signer"])), 65536, &bytes(&row["expected"]));
        assert_eq!(result.unwrap_err(), DynStatus::REFUSED_BINDING, "{}", row["field"]);
    }
}

#[test]
fn disagreeing_expiry_vectors_pin_the_certificate_clock() {
    for row in wirefix_vectors()["clocks"].as_array().unwrap() {
        let b = &row["body"];
        let body = map(&[("not_before_unix_ms", b["not_before_unix_ms"].as_u64().unwrap().into()),
            ("not_after_unix_ms", b["not_after_unix_ms"].as_u64().unwrap().into()),
            ("expiry_unix_ms", b["expiry_unix_ms"].as_u64().unwrap().into())]);
        // Disagreeing ends never select a longer receipt window; descriptors stay closed.
        let result = receipt_time_live(&body, row["now"].as_u64().unwrap(), 5000);
        match result {
            Ok(_) => assert_eq!(row["status"], "OK"),
            Err(status) => assert_eq!(format!("{status:?}"), row["status"].as_str().unwrap()),
        }
    }
}

#[test]
fn unknown_record_size_precedence_matches_python() {
    for row in wirefix_vectors()["unknown"].as_array().unwrap() {
        let result = verify("draft-domain", &vec![0; number(&row["size"])], |_| None);
        assert_eq!(format!("{:?}", result.unwrap_err()), row["status"].as_str().unwrap());
        let metadata = verify_expected_metadata_with_limit("draft-domain", &vec![0; number(&row["size"])], |_| None, 65536, &[]);
        assert_eq!(format!("{:?}", metadata.unwrap_err()), row["status"].as_str().unwrap());
    }
}

#[test]
fn closed_python_registry_and_narrow_qualification_certificate_bytes() {
    let data = wirefix_vectors();
    let mut native = SIGNED_RECORDS.to_vec();
    native.sort();
    let python: Vec<&str> = data["registry"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert_eq!(native, python);
    let row = &data["qualifier_certificate"];
    let v = verify("operator-cert", &bytes(&row["envelope"]), |_| Some(pk(&row["signer"]))).unwrap();
    assert_eq!(v.record_cid(), bytes(&row["record_cid"]));
    assert_eq!(v.body.get("caps").unwrap().array().unwrap(), &[Value::Text("qualify-owner".into())]);
    // Native certification/qualify-owner parser authorization is an explicit nativefix request.
}

fn wireend_vectors() -> Json {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/dyn_contracts/fin_domains/wireend.json"
    )).unwrap()
}

#[test]
fn closing_records_versions_bytes_and_sealed_caps_match_python() {
    let data = wireend_vectors();
    let mut native = SIGNED_RECORDS.to_vec(); native.sort();
    let python: Vec<&str> = data["registry"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert_eq!(native, python);
    for row in data["domains"].as_array().unwrap() {
        let record = row["record"].as_str().unwrap();
        let body = bytes(&row["body"]); let raw = bytes(&row["envelope"]); let key = pk(&row["signer"]);
        assert_eq!(metadata_version(record), Ok(2));
        let doc = verify_expected_metadata_with_limit(record, &raw, |_| Some(key), 131072, &body).unwrap();
        assert_eq!(sign_bytes(record, &body, &seed()).unwrap(), raw);
        assert_eq!(doc.body_cid(), bytes(&row["body_cid"]));
        assert_eq!(doc.record_cid(), bytes(&row["record_cid"]));
        assert_eq!(preimage(record, &body).unwrap(), bytes(&row["preimage"]));
        assert_eq!(verify_with_limit(record, &raw, |_| Some(key), raw.len()-1).unwrap_err(), DynStatus::SIZE_LIMIT);
        assert_eq!(sign_bytes_with_limit(record, &body, &seed(), raw.len()-1), Err(DynStatus::SIZE_LIMIT));
        for version in [1,3] {
            let mut wrong = decode(&body).unwrap();
            if let Value::Map(ref mut fields) = wrong { fields.insert("v".into(), Value::Uint(version)); }
            let raw = sign(record, &wrong, &seed()).unwrap();
            assert_eq!(verify_expected_metadata_with_limit(record, &raw, |_| Some(key), 65536, &body).unwrap_err(),
                if version==1 { DynStatus::RECORD_REJECTED } else { DynStatus::UNKNOWN_FIELD });
        }
        let pad = number(&row["boundary"]["padding_bytes"]);
        let at_cap = sign(record, &map(&[("v", 1.into()), ("pad", Value::Bytes(vec![0; pad]))]), &seed()).unwrap();
        assert_eq!(at_cap.len(), 65536);
        assert_eq!(cid(&at_cap), bytes(&row["boundary"]["record_cid"]));
        assert_eq!(verify_with_limit(record, &at_cap, |_| Some(key), 65535).unwrap_err(), DynStatus::SIZE_LIMIT);
        assert!(verify_with_limit(record, &at_cap, |_| Some(key), 131072).is_ok());
        let mut over = at_cap; over.push(0);
        assert_eq!(verify_with_limit(record, &over, |_| Some(key), 131072).unwrap_err(), DynStatus::SIZE_LIMIT);
    }
    assert_eq!(metadata_version("blob-page-get"), Err(DynStatus::RECORD_REJECTED));
}

#[test]
fn every_closing_source_floor_uses_the_identical_signed_bytes() {
    for row in wireend_vectors()["sources"].as_array().unwrap() {
        assert_eq!(verify_expected_metadata_with_limit(row["record"].as_str().unwrap(),
            &bytes(&row["envelope"]), |_| Some(pk(&row["signer"])), 65536,
            &bytes(&row["expected"])).unwrap_err(), DynStatus::REFUSED_BINDING, "{}", row["field"]);
    }
}

#[test]
fn both_receipt_end_fields_and_disagreement_have_identical_statuses() {
    for row in wireend_vectors()["clocks"].as_array().unwrap() {
        let body: BTreeMap<String, Value> = row["body"].as_object().unwrap().iter()
            .map(|(k,v)| (k.clone(), Value::Uint(v.as_u64().unwrap()))).collect();
        let result = receipt_time_live(&Value::Map(body), row["now"].as_u64().unwrap(), 5000);
        assert_eq!(result.map(|_| "OK".to_string()).unwrap_or_else(|s| format!("{s:?}")),
            row["status"].as_str().unwrap());
    }
}

#[test]
fn strict_role_certificate_clock_fields_and_missing_serial_never_authorize() {
    let data = vectors(); let t = &data["trust"];
    let root = pk(&t["root"]); let node = pk(&t["node"]); let control = pk(&t["control"]);
    let ctx = EffectContext { run_genesis_id:t["binding"]["run_genesis_id"].as_str().unwrap().into(),
        run_id:t["binding"]["run_id"].as_str().unwrap().into(),
        lineage_id:t["binding"]["lineage_id"].as_str().unwrap().into() };
    let now=t["now"].as_u64().unwrap();
    let crl=validate_crl(&bytes(&t["crls"]["clean"]), &control, &root, &ctx, now, None).unwrap();
    // Context/CRL mismatch is WRONG_RUN; an authenticated certificate outside
    // the requested scope is ROLE_DENIED, matching Python TrustStore.verify_role.
    assert_eq!(validate_role_certificate(&root, &bytes(&t["operator_cert"]),
        &bytes(&t["role_cert"]), &peer_id(&node), &"e".repeat(32), now, &crl).unwrap_err(),
        DynStatus::WRONG_RUN);
    let original=verify("role-cert", &bytes(&t["role_cert"]), |_| Some(pk(&t["operator"]))).unwrap();
    for fault in ["missing-serial", "disagree-long", "disagree-short", "wrong-run", "wrong-subject", "wrong-role"] {
        let mut body=original.body.clone();
        if let Value::Map(ref mut fields)=body {
            match fault {
                "missing-serial" => { fields.remove("serial"); },
                "disagree-long" => { fields.insert("expiry_unix_ms".into(), 2_000_000.into()); },
                "disagree-short" => { fields.insert("expiry_unix_ms".into(), 10.into()); },
                "wrong-run" => { fields.insert("run_id".into(), "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into()); },
                "wrong-subject" => { fields.insert("subject_pubkey".into(), Value::Bytes(vec![0;32])); },
                "wrong-role" => { fields.insert("role".into(), "trainer".into()); },
                _ => unreachable!(),
            }
        }
        let raw=sign("role-cert", &body, &[b'O';32]).unwrap();
        assert_eq!(validate_role_certificate(&root,&bytes(&t["operator_cert"]),&raw,&peer_id(&node),&ctx.run_id,now,&crl).unwrap_err(),
            match fault {
                "missing-serial" => DynStatus::MISSING_FIELD,
                "disagree-long" | "disagree-short" => DynStatus::UNKNOWN_FIELD,
                "wrong-subject" => DynStatus::CERT_INVALID,
                "wrong-run" => DynStatus::ROLE_DENIED,
                _ => DynStatus::ROLE_DENIED,
            }, "{fault}");
    }
}

#[test]
fn shared_offline_root_operator_tokens_and_current_token_revocation() {
    use pxp2p::parallax_trust::{validate_join_token, TokenIssuer};
    use std::collections::BTreeSet;
    let data=wireend_vectors();let t=&data["token_trust"];
    let root=pk(&t["root"]);let control=pk(&t["control"]);let node=pk(&t["node"]);
    let ctx=EffectContext { run_genesis_id:t["binding"]["run_genesis_id"].as_str().unwrap().into(),
        run_id:t["binding"]["run_id"].as_str().unwrap().into(),
        lineage_id:t["binding"]["lineage_id"].as_str().unwrap().into() };
    let now=t["now"].as_u64().unwrap();let clean=bytes(&t["crls"]["clean"]);
    let crl=validate_crl(&clean,&control,&root,&ctx,now,None).unwrap();
    let op=bytes(&t["operator_cert"]);
    let classes=BTreeSet::from(["spark-gb10-128".to_string()]);
    assert!(validate_join_token(&bytes(&t["tokens"]["operator"]),&root,TokenIssuer::Operator(&op),&node,&ctx,now,&crl,&classes).is_ok());
    assert!(validate_join_token(&bytes(&t["tokens"]["root"]),&root,TokenIssuer::Root,&node,&ctx,now,&crl,&classes).is_ok());
    let revoked=validate_crl(&bytes(&t["tokens"]["revoked_crl"]),&control,&root,&ctx,now,Some(&clean)).unwrap();
    assert_eq!(validate_join_token(&bytes(&t["tokens"]["operator"]),&root,TokenIssuer::Operator(&op),&node,&ctx,now,&revoked,&classes).unwrap_err(),DynStatus::REVOKED);
}
