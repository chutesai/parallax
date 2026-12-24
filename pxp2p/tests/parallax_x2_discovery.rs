//! X2 acceptance: one-bootstrap discovery, AT-25, AT-2, AT-17, AT-26, record validation.
//! NAT/SNAT and AutoNAT quorum are not runnable on this Mac; see WORK_SUMMARY_X2.
use libp2p::{identity, multiaddr::Protocol, Multiaddr, PeerId};
use pxp2p::parallax_cbor::*;
use pxp2p::parallax_dht::*;
use pxp2p::parallax_trust::*;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const RUN: &str = "00000000000000000000000000000001";
const GEN: &str = "00000000000000000000000000000002";
const LINE: &str = "00000000000000000000000000000003";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn b(bytes: impl AsRef<[u8]>) -> Value {
    Value::Bytes(bytes.as_ref().to_vec())
}
fn text_set(items: &[&str]) -> Value {
    let mut v: Vec<Value> = items.iter().map(|s| Value::Text((*s).into())).collect();
    v.sort_by(|a, c| encode(a).unwrap().cmp(&encode(c).unwrap()));
    Value::Array(v)
}

struct RelaySpec {
    seed: u8,
    addr: Multiaddr,
}

struct RelayOut {
    seed: [u8; 32],
    handshake: Vec<u8>,
    listen: String,
    dial: String,
    record: Vec<u8>,
}

struct Fleet {
    root: [u8; 32],
    relays: Vec<RelayOut>,
    bundle: Vec<u8>,
    peer_key: String,
    valid_record: Vec<u8>,
}

fn seed_of(n: u8) -> [u8; 32] {
    [n; 32]
}

fn peer_of(seed: &[u8; 32]) -> (PeerId, Vec<u8>) {
    let mut raw = *seed;
    let kp = identity::Keypair::ed25519_from_bytes(&mut raw).expect("key");
    let pid = PeerId::from(kp.public());
    let hs = peer_id(&pubkey_of_seed(seed));
    assert_eq!(
        pid.to_bytes(),
        hs,
        "libp2p PeerId must match the contract id"
    );
    (pid, hs)
}

fn build_fleet(specs: &[RelaySpec], now: u64) -> Fleet {
    // P2 #16: Rust process tests use the same complete A1-schema fixtures.
    let mut ports = serde_json::Map::new();
    let mut addresses = serde_json::Map::new();
    for spec in specs {
        ports.insert(
            spec.seed.to_string(),
            serde_json::json!(4000 + spec.seed as u16),
        );
        addresses.insert(
            spec.seed.to_string(),
            serde_json::json!(hex::encode(spec.addr.to_vec())),
        );
    }
    let root_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut child = Command::new("uv")
        .args([
            "run",
            "--extra",
            "dev",
            "python",
            "-m",
            "tests.dyn.x2.world",
        ])
        .current_dir(root_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            serde_json::json!({"ports":ports, "addresses":addresses, "now":now})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let doc: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let bytes = |v: &serde_json::Value| hex::decode(v.as_str().unwrap()).unwrap();
    let relays: Vec<RelayOut> = specs
        .iter()
        .zip(doc["relays"].as_array().unwrap())
        .map(|(spec, row)| {
            let handshake = bytes(&row["handshake"]);
            let pid = PeerId::from_bytes(&handshake).unwrap();
            let mut dial = spec.addr.clone();
            if !dial.iter().any(|p| matches!(p, Protocol::P2p(_))) {
                dial.push(Protocol::P2p(pid));
            }
            RelayOut {
                seed: bytes(&row["seed"]).try_into().unwrap(),
                handshake,
                listen: spec.addr.to_string(),
                dial: dial.to_string(),
                record: bytes(&row["record"]),
            }
        })
        .collect();
    Fleet {
        root: bytes(&doc["root"]).try_into().unwrap(),
        bundle: bytes(&doc["bundle"]),
        peer_key: format!(
            "/parallax/peer/{}",
            PeerId::from_bytes(&relays[0].handshake).unwrap()
        ),
        valid_record: relays[0].record.clone(),
        relays,
    }
}

struct Guard(PathBuf);
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Proc {
    child: Child,
    api: String,
    err_path: PathBuf,
}
impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Proc {
    fn err(&self) -> String {
        std::fs::read_to_string(&self.err_path).unwrap_or_default()
    }
}

struct Lock(PathBuf);
impl Lock {
    fn acquire() -> Self {
        let p = std::env::temp_dir().join("parallax_x2_test.lock.d");
        let start = Instant::now();
        loop {
            if std::fs::create_dir(&p).is_ok() {
                return Self(p);
            }
            if start.elapsed() > Duration::from_secs(240) {
                panic!("swarm test lock held too long");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn http(addr: &str, method: &str, path: &str, body: Option<&str>) -> serde_json::Value {
    try_http(addr, method, path, body).unwrap_or_else(|e| panic!("{e}"))
}

fn try_http(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::result::Result<serde_json::Value, String> {
    let body = body.unwrap_or("");
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(15))).ok();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write {addr}: {e}"))?;
    let mut buf = String::new();
    stream
        .read_to_string(&mut buf)
        .map_err(|e| format!("read {addr}: {e}"))?;
    let pos = buf
        .find("\r\n\r\n")
        .ok_or_else(|| format!("no http body from {addr}: {buf}"))?;
    serde_json::from_str(buf[pos + 4..].trim()).map_err(|e| format!("{e}: {buf}"))
}

fn spawn(dir: &Path, args: &[&str]) -> Proc {
    std::fs::create_dir_all(dir).unwrap();
    let err_path = dir.join("stderr.txt");
    let err = std::fs::File::create(&err_path).unwrap();
    let ready = dir.join("ready.json");
    // A restarted volume still has the previous process's ready file.
    let _ = std::fs::remove_file(&ready);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pxp2p"));
    let runtime = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    cmd.env("PARALLAX_SCHEMA_PYTHON", std::env::var_os("PARALLAX_SCHEMA_PYTHON")
        .unwrap_or_else(|| runtime.join(".venv/bin/python").into_os_string()))
        .env("PARALLAX_SCHEMA_PYTHONPATH", runtime);
    cmd.args(args)
        .arg("--ready-file")
        .arg(&ready)
        .stderr(Stdio::from(err))
        .stdout(Stdio::null())
        .env("RUST_LOG", "off");
    let mut child = cmd.spawn().expect("spawn");
    let start = Instant::now();
    loop {
        if let Ok(t) = std::fs::read_to_string(&ready) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
                return Proc {
                    child,
                    api: v["api"].as_str().unwrap().to_string(),
                    err_path,
                };
            }
        }
        if let Some(st) = child.try_wait().unwrap() {
            let text = std::fs::read_to_string(&err_path).unwrap_or_default();
            panic!("exited {} before ready\n{text}", st.code().unwrap_or(-1));
        }
        if start.elapsed() > Duration::from_secs(20) {
            let text = std::fs::read_to_string(&err_path).unwrap_or_default();
            panic!("ready timeout\n{text}");
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

fn wait_discovery(p: &mut Proc) {
    let start = Instant::now();
    loop {
        let last = match try_http(&p.api, "GET", "/v1/status", None) {
            Ok(v)
                if v["adopted"].as_bool() == Some(true)
                    || (v["role"] == "relay" && v["published"].as_bool() == Some(true)) =>
            {
                return
            }
            Ok(v) => v.to_string(),
            Err(e) => e,
        };
        if let Some(st) = p.child.try_wait().unwrap() {
            panic!(
                "died {} before adopt api={} last={last}\n{}",
                st.code().unwrap_or(-1),
                p.api,
                p.err()
            );
        }
        if start.elapsed() > Duration::from_secs(40) {
            panic!("adopt timeout api={} last={last}\n{}", p.api, p.err());
        }
        std::thread::sleep(Duration::from_millis(80));
    }
}

fn install_common(dir: &Path, root: &[u8; 32]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("root.pub"), root).unwrap();
    std::fs::write(dir.join("capacity-class"), b"class-a").unwrap();
}

fn install_relay(dir: &Path, relay: &RelayOut, fleet: &Fleet, world: bool) {
    install_common(dir, &fleet.root);
    std::fs::write(dir.join("node.key"), relay.seed).unwrap();
    std::fs::write(dir.join("peer.seq"), b"1").unwrap();
    std::fs::write(dir.join("peer-record.cbor"), &relay.record).unwrap();
    if world {
        std::fs::write(dir.join("world.cbor"), &fleet.bundle).unwrap();
    }
}

fn relay_args(
    dir: &Path,
    relay: &RelayOut,
    bootstrap: Option<&str>,
    extra: &[&str],
) -> Vec<String> {
    let mut a = vec![
        "--parallax-role".into(),
        "relay".into(),
        "--volume".into(),
        dir.display().to_string(),
        "--listen".into(),
        relay.listen.clone(),
        "--api".into(),
        "127.0.0.1:0".into(),
    ];
    if let Some(b) = bootstrap {
        a.push("--bootstrap".into());
        a.push(b.into());
    }
    a.extend(extra.iter().map(|s| (*s).to_string()));
    a
}

fn exit_line(text: &str) -> (String, u64, String) {
    for line in text.lines().rev() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if v.get("event").and_then(|e| e.as_str()) == Some("parallax_exit") {
                return (
                    v["status"].as_str().unwrap_or("").into(),
                    v["code"].as_u64().unwrap_or(0),
                    v["detail"].as_str().unwrap_or("").into(),
                );
            }
        }
    }
    panic!("no parallax_exit in {text}");
}

fn wait_dead(p: &mut Proc) -> (i32, String, u64, String) {
    let start = Instant::now();
    loop {
        if let Some(st) = p.child.try_wait().unwrap() {
            let text = p.err();
            let (name, code, detail) = exit_line(&text);
            return (st.code().unwrap_or(-1), name, code, detail);
        }
        if start.elapsed() > Duration::from_secs(25) {
            panic!("still running\n{}", p.err());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn at26_one_hundred_sybils_never_enter_the_routing_table() {
    // AT-26. The routing gate admits the certified address once. A foreign
    // handshake, an unsigned address, and 100 uncertified peer records do not.
    let now = now_ms();
    let addr: Multiaddr = "/ip4/192.0.2.10/tcp/4001".parse().unwrap();
    let inserted = sybil_inserts(now, &addr);
    assert_eq!(inserted, 0, "AT-26 sybils entered the routing table");
}

fn sybil_inserts(now: u64, honest_addr: &Multiaddr) -> usize {
    let fleet = build_fleet(
        &[RelaySpec {
            seed: 1,
            addr: honest_addr.clone(),
        }],
        now,
    );
    let root = fleet.root;
    let bundle = decode(&fleet.bundle).unwrap();
    let set_env = bundle.get("relay_set").unwrap().bytes().unwrap();
    let ctl = bundle.get("control_service_cert").unwrap().bytes().unwrap();
    let genesis = bundle.get("cluster_genesis").unwrap().bytes().unwrap();
    let crl_env = bundle.get("crl").unwrap().bytes().unwrap();
    let chain = validate_lineage_chain(&root, genesis, &[], RUN).unwrap();
    let crl = validate_crl(
        crl_env,
        &pubkey_of_seed(&seed_of(91)),
        &root,
        chain.context(),
        now,
        None,
    )
    .unwrap();
    let control = validate_control_certificate(&root, ctl, LINE, now, &crl).unwrap();
    let row = bundle.get("cert_chains").unwrap().array().unwrap()[0].clone();
    let role = validate_role_certificate(
        &root,
        row.get("operator_cert").unwrap().bytes().unwrap(),
        row.get("role_cert").unwrap().bytes().unwrap(),
        row.get("peer_id").unwrap().bytes().unwrap(),
        RUN,
        now,
        &crl,
    )
    .unwrap();
    let set = validate_relay_set(
        set_env,
        &control,
        chain.context(),
        &[role.clone()],
        now,
        &crl,
        None,
    )
    .unwrap();
    let packages = PackagePolicy {
        packages: BTreeMap::from([(vec![7u8; 32], 0)]),
        revoked: BTreeSet::new(),
        served_token_clock: Some(0),
    };
    let honest = &fleet.relays[0];
    let ctx = chain.context().clone();
    let honest_pv = PeerValidation {
        handshake: &honest.handshake,
        context: &ctx,
        now,
        min_seq: 1,
        expected_incarnation: None,
        relay_capacity_class: Some("class-a"),
        stored: None,
        roles: &[role],
        join_certificate: None,
        control: &control,
        revocations: &crl,
        fenced: BTreeSet::new(),
        rendezvous_enabled: false,
        protocol_min: 1,
        protocol_max: 1,
        package_policy: &packages,
    };
    let validated = validate_record(&honest.record, &honest_pv).unwrap();
    let address = honest_addr.to_vec();
    let mut bucket = Vec::new();
    // The honest certified address is the only insert the gate allows.
    bucket.push(
        gated_add_address(
            &validated,
            &honest.handshake,
            &address,
            &set,
            &bucket,
            now,
            &crl,
        )
        .expect("honest relay"),
    );
    let sybil_hs = peer_id(&pubkey_of_seed(&seed_of(3)));
    assert!(
        gated_add_address(&validated, &sybil_hs, &address, &set, &bucket, now, &crl).is_err(),
        "AT-26 accepted a handshake the record did not certify"
    );
    let foreign: Multiaddr = "/ip4/198.51.100.9/tcp/4001".parse().unwrap();
    assert!(
        gated_add_address(
            &validated,
            &honest.handshake,
            &foreign.to_vec(),
            &set,
            &bucket,
            now,
            &crl,
        )
        .is_err(),
        "AT-26 accepted an address the peer record did not sign"
    );
    let mut inserted = 0;
    for n in 3..103u8 {
        let seed = seed_of(n);
        let hs = peer_id(&pubkey_of_seed(&seed));
        let body = map(&[
            ("v", 1.into()),
            ("peer_id", b(&hs)),
            ("node_pubkey", b(pubkey_of_seed(&seed))),
            ("seq", 1.into()),
            ("time_unix_ms", now.into()),
            ("expiry_unix_ms", (now + 600_000).into()),
            ("roles", text_set(&["relay"])),
            ("role_cert_cids", Value::Array(vec![b(cid(b"nope"))])),
            ("multiaddrs", Value::Array(vec![b(&address)])),
            ("protocol_version", 1.into()),
            ("package_digest", b([7u8; 32])),
            ("run_ids", text_set(&[RUN])),
            ("region", "us-east".into()),
            ("capacity_class", "class-a".into()),
            ("load_ppm", 0.into()),
        ]);
        let env = sign("peer-record", &body, &seed).unwrap();
        let pv = PeerValidation {
            handshake: &hs,
            context: &ctx,
            now,
            min_seq: 1,
            expected_incarnation: None,
            relay_capacity_class: Some("class-a"),
            stored: None,
            roles: &[],
            join_certificate: None,
            control: &{
                // A throwaway control is not consulted when the role list is empty
                // and the record asks for a relay role: ROLE_DENIED fires first.
                // Build one so the struct is inhabited.
                let root = pubkey_of_seed(&seed_of(90));
                let crl = Revocations::empty(ctx.clone());
                validate_control_certificate(
                    &root,
                    &sign(
                        "control-service-cert",
                        &map(&[
                            ("v", 1.into()),
                            ("serial", 99.into()),
                            ("lineage_id", LINE.into()),
                            ("subject_pubkey", b(pubkey_of_seed(&seed_of(91)))),
                            (
                                "caps",
                                text_set(&["sign-head", "issue-token", "issue-join-cert"]),
                            ),
                            ("not_before_unix_ms", (now - 60_000).into()),
                            ("not_after_unix_ms", (now + 10 * 86_400_000).into()),
                        ]),
                        &seed_of(90),
                    )
                    .unwrap(),
                    LINE,
                    now,
                    &crl,
                )
                .unwrap()
            },
            revocations: &crl,
            fenced: BTreeSet::new(),
            rendezvous_enabled: false,
            protocol_min: 1,
            protocol_max: 1,
            package_policy: &packages,
        };
        if let Ok(peer) = validate_record(&env, &pv) {
            if gated_add_address(&peer, &hs, &address, &set, &bucket, now, &crl).is_ok() {
                inserted += 1;
            }
        }
    }
    assert_eq!(
        bucket.len(),
        1,
        "AT-26 honest bucket grew past the certified relay"
    );
    inserted
}

#[test]
fn signed_gossip_with_a_bad_application_record_does_not_forward() {
    let now = now_ms();
    let addr: Multiaddr = "/ip4/192.0.2.10/tcp/4001".parse().unwrap();
    let fleet = build_fleet(&[RelaySpec { seed: 1, addr }], now);
    let bad = sign(
        "relay-health",
        &map(&[
            ("v", 1.into()),
            ("run_genesis_id", GEN.into()),
            ("run_id", RUN.into()),
            ("lineage_id", LINE.into()),
            ("peer_id", b(&fleet.relays[0].handshake)),
            ("seq", 1.into()),
            ("time_unix_ms", now.into()),
            ("expiry_unix_ms", (now + 1).into()),
            ("load_ppm", 0.into()),
            ("attached", 0.into()),
            ("capacity_slots", 100.into()),
            ("capacity_bps", 1000.into()),
            ("mesh_rtt_us", 0.into()),
            ("autonat", "unknown".into()),
        ]),
        &fleet.relays[0].seed,
    )
    .unwrap();
    // The live sidecar applies the same function. Here the signature over the
    // bad body is valid and the application validator still refuses a forward.
    let root = fleet.root;
    let ctx = EffectContext {
        run_genesis_id: GEN.into(),
        run_id: RUN.into(),
        lineage_id: LINE.into(),
    };
    // Reconstruct the relay set by asking the node-equivalent public API is
    // done in build_fleet. validate_gossip_message needs that set. Rebuild a
    // one-member set through the same records the fleet signed: pull it from
    // the bundle.
    let bundle = decode(&fleet.bundle).unwrap();
    let set_env = bundle.get("relay_set").unwrap().bytes().unwrap();
    let ctl = bundle.get("control_service_cert").unwrap().bytes().unwrap();
    let genesis = bundle.get("cluster_genesis").unwrap().bytes().unwrap();
    let crl_env = bundle.get("crl").unwrap().bytes().unwrap();
    let chain = validate_lineage_chain(&root, genesis, &[], RUN).unwrap();
    let cpk = pubkey_of_seed(&seed_of(91));
    let crl = validate_crl(crl_env, &cpk, &root, chain.context(), now, None).unwrap();
    let control = validate_control_certificate(&root, ctl, LINE, now, &crl).unwrap();
    let row = bundle.get("cert_chains").unwrap().array().unwrap()[0].clone();
    let role = validate_role_certificate(
        &root,
        row.get("operator_cert").unwrap().bytes().unwrap(),
        row.get("role_cert").unwrap().bytes().unwrap(),
        row.get("peer_id").unwrap().bytes().unwrap(),
        RUN,
        now,
        &crl,
    )
    .unwrap();
    let set = validate_relay_set(set_env, &control, chain.context(), &[role], now, &crl, None).unwrap();
    let evidence = EquivocationTracker::default();
    let dht = DhtValidator {
        root: &root,
        control: &control,
        chain: &chain,
        now,
        peer: None,
        predecessor_controls: &[],
        evidence: &evidence,
        revocations: &crl,
    };
    let verdict = validate_gossip_message(
        &format!("/parallax/{RUN}/relays"),
        &bad,
        &GossipValidation {
            libp2p_signature_valid: true,
            source: &fleet.relays[0].handshake,
            relay_set: &set,
            dht: &dht,
            stored_pointer: None,
            last_health_seq: &BTreeMap::new(),
        },
    );
    assert!(!verdict.forward(), "record validation forwarded a bad application record");
    assert!(!verdict.insert_route(), "signed gossip inserted a route");
    let _ = ctx;
}

#[test]
fn at2_at17_at25_gossip_and_cert_invalid_on_loopback() {
    let _lock = Lock::acquire();
    let now = now_ms();
    let ports = [free_port(), free_port(), free_port()];
    let fleet = build_fleet(
        &[
            loopback(1, ports[0]),
            loopback(2, ports[1]),
            loopback(3, ports[2]),
        ],
        now,
    );
    let base = std::env::temp_dir().join(format!("parallax-x2-{}", now));
    let _guard = Guard(base.clone());
    let origin_dir = base.join("origin");
    install_relay(&origin_dir, &fleet.relays[0], &fleet, true);
    let origin_args = relay_args(&origin_dir, &fleet.relays[0], None, &[]);
    let origin_ref: Vec<&str> = origin_args.iter().map(|s| s.as_str()).collect();
    let mut origin = spawn(&origin_dir, &origin_ref);
    wait_discovery(&mut origin);

    // AT-2: the live judge is the same function as inbound PUT / outbound put / GET.
    let forged = {
        let mut env = decode(&fleet.valid_record).unwrap();
        if let Value::Map(m) = &mut env {
            m.insert("sig".into(), b([0u8; 64]));
        }
        encode(&env).unwrap()
    };
    let j = http(
        &origin.api,
        "POST",
        "/v1/judge",
        Some(&format!(
            "{{\"key\":\"{}\",\"value_hex\":\"{}\"}}",
            fleet.peer_key,
            hex::encode(&forged)
        )),
    );
    assert_eq!(
        j["code"].as_u64(),
        Some(DynStatus::BAD_SIGNATURE as u64),
        "{j}"
    );
    let real_body = {
        let env = open_envelope(&fleet.valid_record).unwrap();
        decode(env.get("body").unwrap().bytes().unwrap()).unwrap()
    };
    let expired = sign(
        "peer-record",
        &{
            let mut v = real_body.clone();
            if let Value::Map(m) = &mut v {
                m.insert("time_unix_ms".into(), (now - 700_000).into());
                m.insert("expiry_unix_ms".into(), (now - 100_000).into());
            }
            v
        },
        &fleet.relays[0].seed,
    )
    .unwrap();
    let j = http(
        &origin.api,
        "POST",
        "/v1/judge",
        Some(&format!(
            "{{\"key\":\"{}\",\"value_hex\":\"{}\"}}",
            fleet.peer_key,
            hex::encode(&expired)
        )),
    );
    assert_eq!(j["status"], "EXPIRED", "{j}");
    let lower = sign(
        "peer-record",
        &{
            let mut v = real_body.clone();
            if let Value::Map(m) = &mut v {
                m.insert("seq".into(), 1.into());
            }
            v
        },
        &fleet.relays[0].seed,
    )
    .unwrap();
    let higher = sign(
        "peer-record",
        &{
            let mut v = real_body.clone();
            if let Value::Map(m) = &mut v {
                m.insert("seq".into(), 5.into());
            }
            v
        },
        &fleet.relays[0].seed,
    )
    .unwrap();
    let j = http(
        &origin.api,
        "POST",
        "/v1/judge",
        Some(&format!(
            "{{\"key\":\"{}\",\"value_hex\":\"{}\",\"stored_hex\":\"{}\"}}",
            fleet.peer_key,
            hex::encode(&lower),
            hex::encode(&higher)
        )),
    );
    assert_eq!(j["status"], "SEQ_REGRESSION", "{j}");
    let forked = sign(
        "peer-record",
        &{
            let mut v = real_body.clone();
            if let Value::Map(m) = &mut v {
                m.insert("load_ppm".into(), 1.into());
            }
            v
        },
        &fleet.relays[0].seed,
    )
    .unwrap();
    let j = http(
        &origin.api,
        "POST",
        "/v1/judge",
        Some(&format!(
            "{{\"key\":\"{}\",\"value_hex\":\"{}\",\"stored_hex\":\"{}\"}}",
            fleet.peer_key,
            hex::encode(&forked),
            hex::encode(&fleet.valid_record)
        )),
    );
    assert_eq!(j["status"], "PAYLOAD_FORK", "{j}");

    // Followers discover every certified relay from the one bootstrap.
    let d2 = base.join("r2");
    let d3 = base.join("r3");
    install_relay(&d2, &fleet.relays[1], &fleet, false);
    install_relay(&d3, &fleet.relays[2], &fleet, false);
    // record validation payload: signed by a relay key, expiry is not time+15000. r3 publishes
    // it later with a valid libp2p signature. Respawn-on-the-same-port races
    // TIME_WAIT, so the already-running relay carries the bytes.
    let evil_body = sign(
        "relay-health",
        &map(&[
            ("v", 1.into()),
            ("run_genesis_id", GEN.into()),
            ("run_id", RUN.into()),
            ("lineage_id", LINE.into()),
            ("peer_id", b(&fleet.relays[2].handshake)),
            ("seq", 1.into()),
            ("time_unix_ms", now.into()),
            ("expiry_unix_ms", (now + 1).into()),
            ("load_ppm", 0.into()),
            ("attached", 0.into()),
            ("capacity_slots", 100.into()),
            ("capacity_bps", 1000.into()),
            ("mesh_rtt_us", 0.into()),
            ("autonat", "unknown".into()),
        ]),
        &fleet.relays[2].seed,
    )
    .unwrap();
    let evil_path = base.join("evil.cbor");
    std::fs::write(&evil_path, &evil_body).unwrap();
    let evil_arg = evil_path.display().to_string();
    let a2 = relay_args(&d2, &fleet.relays[1], Some(&fleet.relays[0].dial), &[]);
    let a3 = relay_args(
        &d3,
        &fleet.relays[2],
        Some(&fleet.relays[0].dial),
        &["--evil-gossip", &evil_arg],
    );
    let a2r: Vec<&str> = a2.iter().map(|s| s.as_str()).collect();
    let a3r: Vec<&str> = a3.iter().map(|s| s.as_str()).collect();
    let mut r2 = spawn(&d2, &a2r);
    let mut r3 = spawn(&d3, &a3r);
    wait_discovery(&mut r2);
    wait_discovery(&mut r3);
    let part_dir = base.join("part");
    install_common(&part_dir, &fleet.root);
    let part_args = [
        "--parallax-role",
        "participant",
        "--volume",
        &part_dir.display().to_string(),
        "--api",
        "127.0.0.1:0",
        "--bootstrap",
        &fleet.relays[0].dial,
    ];
    // The array above borrows a temporary. Build an owned vec.
    let part_owned = vec![
        "--parallax-role".to_string(),
        "participant".into(),
        "--volume".into(),
        part_dir.display().to_string(),
        "--api".into(),
        "127.0.0.1:0".into(),
        "--bootstrap".into(),
        fleet.relays[0].dial.clone(),
    ];
    let _ = part_args;
    let part_ref: Vec<&str> = part_owned.iter().map(|s| s.as_str()).collect();
    let mut part = spawn(&part_dir, &part_ref);
    wait_discovery(&mut part);
    let relays = http(&part.api, "GET", "/v1/relays", None);
    let n = relays["relays"].as_array().map(|a| a.len()).unwrap_or(0);
    assert!(n >= 3, "discovery saw {n} relays: {relays}\n{}", part.err());
    let st = http(&part.api, "GET", "/v1/status", None);
    let local =
        libp2p::kad::KBucketKey::from(st["peer_id"].as_str().unwrap().parse::<PeerId>().unwrap());
    let buckets: BTreeSet<_> = fleet
        .relays
        .iter()
        .filter_map(|r| {
            let key = libp2p::kad::KBucketKey::from(PeerId::from_bytes(&r.handshake).unwrap());
            local.distance(&key).ilog2()
        })
        .collect();
    assert!(
        st["routing_peers"].as_u64().unwrap_or(9) <= buckets.len() as u64,
        "B4.3: at most one same-IP peer per actual XOR bucket: {st}"
    );
    // AT-17: the participant process has no non-loopback listening socket.
    // Established dials are not listeners. macOS lsof ORs filters unless -a.
    let pid = part.child.id().to_string();
    let checks = [
        vec!["-nP", "-a", "-p", &pid, "-iTCP", "-sTCP:LISTEN"],
        vec!["-nP", "-a", "-p", &pid, "-iUDP"],
    ];
    for args in checks {
        let out = Command::new("/usr/sbin/lsof")
            .args(&args)
            .output()
            .expect("lsof");
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines().skip(1) {
            if line.contains("->") {
                continue;
            }
            let addr = line
                .split_whitespace()
                .find(|c| c.contains(':'))
                .unwrap_or("");
            let host = if let Some(end) = addr.find(']') {
                &addr[..=end]
            } else {
                addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr)
            };
            assert!(
                host == "127.0.0.1" || host == "localhost" || host == "[::1]",
                "AT-17 non-loopback listener: {line}"
            );
        }
    }
    let denied = http(
        &part.api,
        "POST",
        "/v1/publish/peer-record",
        Some("{\"body_hex\":\"a1\"}"),
    );
    assert_eq!(denied["status"], "ROLE_DENIED", "{denied}");

    // record validation live: valid libp2p signature, bad application record, not inserted.
    // Discovery readiness permits a checked, diversity-unmet candidate. Such
    // a relay rejects gossip as local RETRY_UNAVAILABLE without penalizing
    // its sender. Wait for adoption before testing application rejection.
    let start = Instant::now();
    loop {
        let statuses: Vec<_> = [&origin.api, &r2.api, &r3.api]
            .iter()
            .map(|api| http(api, "GET", "/v1/status", None))
            .collect();
        if statuses.iter().all(|st| st["adopted"] == true) {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "record validation adoption: {statuses:?}");
        std::thread::sleep(Duration::from_millis(100));
    }
    let rejects_before = http(&origin.api, "GET", "/v1/status", None)["gossip_reject"]
        .as_u64().unwrap();
    let mut published = false;
    let mut last = String::new();
    for _ in 0..8 {
        let v = http(&r3.api, "POST", "/v1/publish/evil", Some("{}"));
        if v["code"].as_u64() == Some(0) {
            published = true;
            break;
        }
        last = v.to_string();
        std::thread::sleep(Duration::from_millis(400));
    }
    assert!(published, "evil publish failed {last}\n{}", r3.err());
    let start = Instant::now();
    loop {
        let st = http(&origin.api, "GET", "/v1/status", None);
        if st["gossip_reject"].as_u64().unwrap_or(0) > rejects_before {
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            panic!("record validation origin did not reject: origin={st}; publisher={}\n{}{}",
                http(&r3.api, "GET", "/v1/status", None), origin.err(), r3.err());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    for api in [&origin.api, &r3.api] {
        let rows = http(api, "GET", "/v1/relays", None);
        for row in rows["relays"].as_array().unwrap() {
            assert_eq!(
                row["health_seq"].as_u64(),
                Some(0),
                "record validation inserted health {row}"
            );
        }
    }

    // AT-25: kill the bootstrap. A restarted participant with only the peer
    // store still adopts from a remaining certified relay.
    let _ = origin.child.kill();
    let _ = origin.child.wait();
    drop(part);
    let part2_owned = vec![
        "--parallax-role".to_string(),
        "participant".into(),
        "--volume".into(),
        part_dir.display().to_string(),
        "--api".into(),
        "127.0.0.1:0".into(),
    ];
    let part2_ref: Vec<&str> = part2_owned.iter().map(|s| s.as_str()).collect();
    let mut part2 = spawn(&part_dir, &part2_ref);
    wait_discovery(&mut part2);
    let relays = http(&part2.api, "GET", "/v1/relays", None);
    let n = relays["relays"].as_array().map(|a| a.len()).unwrap_or(0);
    assert!(
        n >= 3,
        "AT-25 after bootstrap death saw {n}: {relays}\n{}",
        part2.err()
    );
}

#[test]
fn cert_invalid_impostor_uncertified_and_withheld_bootstrap() {
    let _lock = Lock::acquire();
    let now = now_ms();
    let port = free_port();
    let fleet = build_fleet(&[loopback(1, port)], now);
    let base = std::env::temp_dir().join(format!("parallax-x2-bad-{now}"));
    let _guard = Guard(base.clone());
    let origin_dir = base.join("origin");
    install_relay(&origin_dir, &fleet.relays[0], &fleet, true);
    let args = relay_args(&origin_dir, &fleet.relays[0], None, &[]);
    let args_ref: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let mut origin = spawn(&origin_dir, &args_ref);
    wait_discovery(&mut origin);

    let (fake, _) = peer_of(&seed_of(9));
    let bad = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{fake}");
    let dir = base.join("impostor");
    install_common(&dir, &fleet.root);
    let owned = vec![
        "--parallax-role".into(),
        "participant".into(),
        "--volume".into(),
        dir.display().to_string(),
        "--api".into(),
        "127.0.0.1:0".into(),
        "--bootstrap".into(),
        bad,
    ];
    let r: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
    let mut imp = spawn(&dir, &r);
    let (code, name, n, _) = wait_dead(&mut imp);
    assert_eq!(name, "CERT_INVALID");
    assert_eq!(n, 21);
    assert_eq!(code, 21);

    // Uncertified bootstrap: same bytes, empty cert chain.
    drop(origin);
    let port2 = free_port();
    let fleet2 = build_fleet(&[loopback(1, port2)], now_ms());
    let u_dir = base.join("uncert");
    install_relay(&u_dir, &fleet2.relays[0], &fleet2, true);
    let u_args = relay_args(&u_dir, &fleet2.relays[0], None, &["--uncertified"]);
    let ur: Vec<&str> = u_args.iter().map(|s| s.as_str()).collect();
    let mut u = spawn(&u_dir, &ur);
    wait_discovery(&mut u);
    let fdir = base.join("follower-u");
    install_common(&fdir, &fleet2.root);
    let fo = vec![
        "--parallax-role".into(),
        "participant".into(),
        "--volume".into(),
        fdir.display().to_string(),
        "--api".into(),
        "127.0.0.1:0".into(),
        "--bootstrap".into(),
        fleet2.relays[0].dial.clone(),
    ];
    let fr: Vec<&str> = fo.iter().map(|s| s.as_str()).collect();
    let mut follower = spawn(&fdir, &fr);
    let (code, name, n, _) = wait_dead(&mut follower);
    assert_eq!((name.as_str(), n, code), ("CERT_INVALID", 21, 21));
    drop(u);

    let port3 = free_port();
    let fleet3 = build_fleet(&[loopback(1, port3)], now_ms());
    let wdir = base.join("withhold");
    install_relay(&wdir, &fleet3.relays[0], &fleet3, true);
    let w_args = relay_args(&wdir, &fleet3.relays[0], None, &["--withhold"]);
    let wr: Vec<&str> = w_args.iter().map(|s| s.as_str()).collect();
    let mut w = spawn(&wdir, &wr);
    wait_discovery(&mut w);
    let fdir = base.join("follower-w");
    install_common(&fdir, &fleet3.root);
    let fo = vec![
        "--parallax-role".into(),
        "participant".into(),
        "--volume".into(),
        fdir.display().to_string(),
        "--api".into(),
        "127.0.0.1:0".into(),
        "--bootstrap".into(),
        fleet3.relays[0].dial.clone(),
    ];
    let fr: Vec<&str> = fo.iter().map(|s| s.as_str()).collect();
    let mut follower = spawn(&fdir, &fr);
    let (code, name, n, detail) = wait_dead(&mut follower);
    assert_eq!(name, "RETRY_UNAVAILABLE", "{detail}");
    assert_eq!((n, code), (89, 89));
    assert!(detail.contains("WITHHELD"), "{detail}");
    let _ = u_args;
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}
fn loopback(seed: u8, port: u16) -> RelaySpec {
    RelaySpec {
        seed,
        addr: format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap(),
    }
}
