//! px libp2p sidecar.
//!
//! Implements the four Transport primitives from FINAL_DESIGN.md §6 over real
//! libp2p, so the Python side keeps its interface and drops the central
//! tracker:
//!     announce(cid)       -> Kademlia start_providing
//!     find_providers(cid) -> Kademlia get_providers
//!     fetch(cid, peer)    -> request_response /px/block-ctl|ckpt|owner/{i}/1.0.0
//!     probe(peer)         -> ping RTT + a sized block transfer
//!
//! Identity is an Ed25519 keypair persisted at <root>/node.key; the PeerId
//! derived from it is the node's cryptographic name. That is what makes
//! ownership claims and signed manifests attributable to a real peer rather
//! than a self-asserted string.
mod lanes;
mod owner_lanes;
mod parallax_api;
mod parallax_node;
mod reconcile;
mod store;

use lanes::{
    block_rr, stripe_for_lane, BlockRequest, BlockResponse, Lane,
    MAX_BLOCK_RESPONSE, PROTO_CKPT, PROTO_CTL, PROTO_LEGACY,
};
use owner_lanes::OwnerBank;
use reconcile::{DialKind, PeerRegistry, TopicRegistry};

use anyhow::Result;
use axum::{extract::{Path as AxPath, State}, http::StatusCode, response::IntoResponse, routing::{get, post}, Json, Router};
use futures::StreamExt;
use libp2p::{
    autonat, dcutr, gossipsub, identify, identity,
    kad::{self, store::{MemoryStore, MemoryStoreConfig}},
    multiaddr::Protocol,
    noise, ping, relay,
    request_response,
    swarm::{dial_opts::{DialOpts, PeerCondition}, ConnectionId, NetworkBehaviour, SwarmEvent},
    tcp, yamux, Multiaddr, PeerId, StreamProtocol, SwarmBuilder,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    io::Write,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::sync::{mpsc, oneshot, Mutex};

const AUTH_DOMAIN: &[u8] = b"mesh/backbone-auth/v1";

fn trainer_should_listen(role: &str, listen_env: Option<&str>) -> bool {
    match listen_env {
        Some(v) => v != "0",
        None => role.eq_ignore_ascii_case("syncer"),
    }
}

fn quic_listen_enabled(env: Option<&str>) -> bool {
    matches!(env, Some("1"))
}

struct AuthCounter {
    path: PathBuf,
    epoch: u64,
    counter: u64,
}

impl AuthCounter {
    fn load(path: PathBuf) -> Result<Self> {
        if path.exists() {
            let raw = std::fs::read_to_string(&path)?;
            let mut parts = raw.split_whitespace();
            let epoch = parts.next().unwrap_or("1").parse().unwrap_or(1);
            let counter = parts.next().unwrap_or("0").parse().unwrap_or(0);
            return Ok(Self { path, epoch, counter });
        }
        let inst = Self { path, epoch: 1, counter: 0 };
        inst.persist()?;
        Ok(inst)
    }

    fn persist(&self) -> Result<()> {
        let tmp = self.path.with_extension("counter.tmp");
        let mut file = std::fs::File::create(&tmp)?;
        write!(file, "{} {}\n", self.epoch, self.counter)?;
        file.sync_all()?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    fn allocate(&mut self, auth_epoch: u64) -> Result<(u64, u64)> {
        if auth_epoch > self.epoch {
            self.epoch = auth_epoch;
            self.counter = 0;
        } else if auth_epoch < self.epoch {
            anyhow::bail!(
                "allocator epoch {} refuses older {}",
                self.epoch,
                auth_epoch
            );
        }
        self.counter += 1;
        self.persist()?;
        Ok((self.epoch, self.counter))
    }
}

fn build_auth_transcript(
    audience: &str,
    auth_epoch: u64,
    capability_ref: &str,
    method: &str,
    run_id: &str,
    node_id: u64,
    claimed_composer_id: u64,
    role: &str,
    budget_ms: u64,
    traffic_class: &str,
    nonce_epoch: u64,
    nonce_counter: u64,
    request_digest: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut push = |part: &[u8]| {
        if !out.is_empty() {
            out.push(0x1f);
        }
        out.extend_from_slice(part);
    };
    push(AUTH_DOMAIN);
    push(audience.as_bytes());
    push(&auth_epoch.to_le_bytes());
    push(capability_ref.as_bytes());
    push(method.as_bytes());
    push(run_id.as_bytes());
    push(&node_id.to_le_bytes());
    push(&claimed_composer_id.to_le_bytes());
    push(role.as_bytes());
    push(&budget_ms.to_le_bytes());
    push(traffic_class.as_bytes());
    let mut nonce = [0u8; 16];
    nonce[..8].copy_from_slice(&nonce_epoch.to_le_bytes());
    nonce[8..].copy_from_slice(&nonce_counter.to_le_bytes());
    push(&nonce);
    push(request_digest);
    out
}

// ---------------- behaviour ----------------

#[derive(NetworkBehaviour)]
struct Px {
    kad: kad::Behaviour<MemoryStore>,
    blocks_legacy: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
    blocks_ctl: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
    blocks_ckpt: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
    owners: OwnerBank,
    identify: identify::Behaviour,
    gossip: gossipsub::Behaviour,
    ping: ping::Behaviour,
    autonat: autonat::Behaviour,
    dcutr: dcutr::Behaviour,
    relay_client: relay::client::Behaviour,
}

// ---------------- control-plane commands ----------------

enum Cmd {
    Announce(Vec<String>),
    Providers(String, oneshot::Sender<Vec<String>>),
    Fetch(String, Option<String>, Option<(u64, u64)>, bool, Lane, oneshot::Sender<Result<Vec<u8>, String>>),
    Push(String, String, Vec<u8>, Lane, oneshot::Sender<Result<(), String>>),
    // addr, extra, required, waiter. The waiter resolves on ESTABLISHMENT
    // or dial error, never on a merely queued dial.
    Connect(String, bool, bool, oneshot::Sender<Result<String, String>>),
    Disconnect(String, oneshot::Sender<Result<(), String>>),
    Peers(oneshot::Sender<Vec<PeerInfo>>),
    Publish(String, Vec<u8>, oneshot::Sender<Result<(), String>>),
    Subscribe(String, oneshot::Sender<Result<bool, String>>),
    Bootstrap(oneshot::Sender<Result<(), String>>),
    Status(oneshot::Sender<serde_json::Value>),
}

#[derive(Serialize, Clone)]
struct PeerInfo {
    peer: String,
    addrs: Vec<String>,
    rtt_ms: Option<f64>,
}

#[derive(Clone)]
struct Ctl {
    tx: mpsc::Sender<Cmd>,
    peer_id: String,
    listen: Arc<Mutex<Vec<String>>>,
    store: store::Store,
    // topic -> received payloads, drained on read. Per-topic so that two
    // clients on one node (fold hook, RDA collective) cannot consume each
    // other's messages.
    inbox: Arc<Mutex<HashMap<String, VecDeque<serde_json::Value>>>>,
    sign_key: identity::Keypair,
    auth: Arc<Mutex<AuthCounter>>,
    // Fresh per daemon start. Python compares it across /status probes to
    // detect a sidecar restart (in-memory subscriptions gone) and replay.
    boot_id: String,
    started: std::time::Instant,
    // The local Python relay's serving UUID, registered via POST /serving.
    // A Python restart behind an intact sidecar changes no boot_id; this
    // is how it stays detectable.
    serving: Arc<Mutex<Option<serde_json::Value>>>,
}

fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

const INBOX_MAX_PER_TOPIC: usize = 8192;

// ---------------- HTTP control API (localhost only) ----------------

async fn h_id(State(c): State<Ctl>) -> impl IntoResponse {
    let addrs = c.listen.lock().await.clone();
    Json(serde_json::json!({"peer_id": c.peer_id, "addrs": addrs}))
}

#[derive(Deserialize)]
struct AnnounceReq { cids: Vec<String> }

async fn h_announce(State(c): State<Ctl>, Json(r): Json<AnnounceReq>) -> impl IntoResponse {
    let n = r.cids.len();
    let _ = c.tx.send(Cmd::Announce(r.cids)).await;
    Json(serde_json::json!({"ok": true, "announced": n}))
}

async fn h_providers(State(c): State<Ctl>, AxPath(cid): AxPath<String>) -> impl IntoResponse {
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Providers(cid, tx)).await.is_err() {
        return Json(serde_json::json!({"providers": []}));
    }
    let ps = tokio::time::timeout(Duration::from_secs(20), rx)
        .await.ok().and_then(|r| r.ok()).unwrap_or_default();
    Json(serde_json::json!({"providers": ps}))
}

#[derive(Deserialize)]
struct FetchReq {
    cid: String,
    peer: Option<String>,
    range: Option<(u64, u64)>,
    #[serde(default)]
    size_only: bool,
    #[serde(default)]
    ch: Option<String>,
    #[serde(default)]
    owner: Option<u32>,
}

async fn h_fetch(State(c): State<Ctl>, Json(r): Json<FetchReq>) -> impl IntoResponse {
    // Already local? Serve without touching the network.
    if r.size_only {
        if let Ok(n) = c.store.len(&r.cid) {
            return (StatusCode::OK, n.to_string()).into_response();
        }
    }
    if r.range.is_none() && !r.size_only && c.store.has(&r.cid) {
        if let Ok(d) = c.store.get(&r.cid) {
            return (StatusCode::OK, d).into_response();
        }
    }
    let lane = Lane::from_query(r.ch.as_deref(), r.owner);
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Fetch(r.cid.clone(), r.peer, r.range, r.size_only, lane, tx)).await.is_err() {
        return (StatusCode::INTERNAL_SERVER_ERROR, "swarm gone").into_response();
    }
    // Waiter sits just above the rr timeout (F4 ladder); the Python
    // client default sits above this in turn.
    let fetch_wait = std::env::var("MESH_PX_BLOCK_REQUEST_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(180)
        + 10;
    match tokio::time::timeout(Duration::from_secs(fetch_wait), rx).await {
        Ok(Ok(Ok(data))) => (StatusCode::OK, data).into_response(),
        Ok(Ok(Err(e))) => {
            // 404 means the CID is not in the store. Transport
            // failures used to be mapped here too, so clients stopped
            // retrying for data that existed (F4).
            let missing = e == "not found" || e.ends_with("not found");
            if missing {
                (StatusCode::NOT_FOUND, e).into_response()
            } else {
                (StatusCode::BAD_GATEWAY, e).into_response()
            }
        }
        _ => (StatusCode::GATEWAY_TIMEOUT, "fetch timeout").into_response(),
    }
}

// --- TX pacing: virtual-clock leaky bucket --------------------------------
// MESH_PX_TX_PACE_MBPS caps sustained outbound payload rate (0/unset =
// off). The fleet's design point is LOW SUSTAINED bandwidth; unpaced
// multi-MB pushes drove WAN flows into bufferbloat (aa32 forensics:
// 2.7 MB Send-Q, RTT 150 ms -> 800 ms, cwnd collapse) which starved the
// control RPCs sharing the same yamux connections. Payloads under 64 KiB
// (control traffic) are never delayed. The clock is process-global so
// concurrent pushes + block-serves share one budget.
static PACE_NEXT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn pace_rate_bytes_per_s() -> u64 {
    static RATE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| {
        std::env::var("MESH_PX_TX_PACE_MBPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .map(|v| (v * 125_000.0) as u64)
            .unwrap_or(0)
    })
}

fn pace_now_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// Reserve budget for `bytes` and return how long the caller must sleep
/// BEFORE transmitting. Lock-free; over-reservation self-heals because the
/// virtual clock never runs ahead of (now + queued work).
fn pace_reserve(bytes: usize) -> Duration {
    use std::sync::atomic::Ordering;
    let rate = pace_rate_bytes_per_s();
    if rate == 0 || bytes < 65_536 {
        return Duration::ZERO;
    }
    let cost_us = (bytes as u64).saturating_mul(1_000_000) / rate;
    let now_us = pace_now_us();
    let mut prev = PACE_NEXT_US.load(Ordering::Relaxed);
    loop {
        let start = prev.max(now_us);
        let next = start.saturating_add(cost_us);
        match PACE_NEXT_US.compare_exchange_weak(
            prev, next, Ordering::Relaxed, Ordering::Relaxed,
        ) {
            // Cap the delay so a pathological backlog degrades to
            // unpaced sending instead of timing out HTTP callers.
            Ok(_) => {
                return Duration::from_micros(
                    start.saturating_sub(now_us).min(30_000_000),
                )
            }
            Err(p) => prev = p,
        }
    }
}

#[derive(Deserialize)]
struct PushQuery {
    peer: String,
    cid: String,
    #[serde(default)]
    ch: Option<String>,
    #[serde(default)]
    owner: Option<u32>,
}

/// POST /push?peer=<peer_id>&cid=<cid>&ch=ctl|ckpt|owner&owner=N
/// Raw body: these are MB-sized and must not be base64'd on the trainer.
async fn h_push(
    State(c): State<Ctl>,
    axum::extract::Query(q): axum::extract::Query<PushQuery>,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    let lane = Lane::from_query(q.ch.as_deref(), q.owner);
    let timeout = lane.http_timeout();
    // Pace at ingress: the HTTP caller absorbs the delay as natural
    // backpressure instead of the WAN queue absorbing it as bufferbloat.
    let pace = pace_reserve(body.len());
    if !pace.is_zero() {
        tokio::time::sleep(pace).await;
    }
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Push(q.cid, q.peer, body.to_vec(), lane, tx)).await.is_err() {
        return (StatusCode::INTERNAL_SERVER_ERROR, "swarm gone").into_response();
    }
    match tokio::time::timeout(timeout, rx).await {
        Ok(Ok(Ok(()))) => (StatusCode::OK, "accepted").into_response(),
        Ok(Ok(Err(e))) => (StatusCode::BAD_GATEWAY, e).into_response(),
        _ => (StatusCode::GATEWAY_TIMEOUT, "push timeout").into_response(),
    }
}

#[derive(Deserialize)]
struct ConnectReq {
    addr: String,
    #[serde(default)]
    extra: bool,
    #[serde(default = "default_true")]
    required: bool,
    #[serde(default)]
    wait_s: Option<f64>,
}

fn default_true() -> bool { true }

/// "Ensure desired peer": registers the peer for permanent reconciliation
/// and answers honestly — established / error / pending — instead of
/// reporting success for a merely queued dial.
async fn h_connect(State(c): State<Ctl>, Json(r): Json<ConnectReq>) -> impl IntoResponse {
    let wait = Duration::from_secs_f64(r.wait_s.unwrap_or(30.0).clamp(0.5, 120.0));
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Connect(r.addr, r.extra, r.required, tx)).await.is_err() {
        // A dead swarm loop is an ERROR, never a silent "pending".
        return Json(serde_json::json!({"ok": false, "error": "swarm loop gone", "state": "error"}));
    }
    match tokio::time::timeout(wait, rx).await {
        // An accepted dial with no peer id yet is honestly PENDING; only
        // a confirmed establishment reports "established".
        Ok(Ok(Ok(p))) if p.starts_with("dialing:") => {
            Json(serde_json::json!({"ok": false, "error": p, "state": "pending"}))
        }
        Ok(Ok(Ok(p))) => Json(serde_json::json!({"ok": true, "peer": p, "state": "established"})),
        Ok(Ok(Err(e))) => {
            let state = if e.starts_with("terminal:") || e.starts_with("config:") {
                "terminal"
            } else {
                "error"
            };
            Json(serde_json::json!({"ok": false, "error": e, "state": state}))
        }
        // The registry keeps dialing with backoff; the caller just did not
        // see the outcome within its window.
        _ => Json(serde_json::json!({"ok": false, "error": "dial pending", "state": "pending"})),
    }
}

#[derive(Deserialize)]
struct DisconnectReq { peer: String }

async fn h_disconnect(State(c): State<Ctl>, Json(r): Json<DisconnectReq>) -> impl IntoResponse {
    let (tx, rx) = oneshot::channel();
    let _ = c.tx.send(Cmd::Disconnect(r.peer, tx)).await;
    match tokio::time::timeout(Duration::from_secs(30), rx).await {
        Ok(Ok(Ok(()))) => Json(serde_json::json!({"ok": true})),
        Ok(Ok(Err(e))) => Json(serde_json::json!({"ok": false, "error": e})),
        _ => Json(serde_json::json!({"ok": false, "error": "timeout"})),
    }
}

/// Connections to `peer` beyond `cap`, newest first.
///
/// Two separate facts have to hold at once here, and collapsing to a single
/// connection satisfies only one of them.
///
/// Connections accumulate without bound: Kademlia, AutoNAT and repeated
/// preflight all redial a peer we are already connected to, and ping keeps
/// each one alive so the idle timeout never reaps them. This fleet reached
/// seven live connections to one peer, and request-response spreads requests
/// over all of them, so the ones whose path had gone bad swallowed a request
/// until the protocol timeout.
///
/// But a single connection is one congestion-control flow, and on the
/// intercontinental leg that is the binding constraint: one flow measured
/// 8 MB/s where eight parallel flows measured 75 MB/s on the same path, which
/// is not lossy at rest (0% over 200 pings). Collapsing to one connection
/// therefore gave up roughly an order of magnitude of WAN throughput.
///
/// So we bound the pool instead of collapsing it, and shed the NEWEST
/// connections over the cap: established connections are the ones with proven
/// throughput and possibly in-flight transfers, while an excess dial is by
/// definition redundant. Connections that go bad are reaped by ping failure
/// rather than by age.
fn connections_over_cap(
    connected: &HashMap<PeerId, HashMap<ConnectionId, (String, bool)>>,
    peer: &PeerId,
    cap: usize,
) -> Option<Vec<ConnectionId>> {
    let entries = connected.get(peer)?;
    if entries.len() <= cap.max(1) {
        return None;
    }
    let mut ids: Vec<ConnectionId> = entries.keys().copied().collect();
    ids.sort();
    // Oldest `cap` survive; everything newer is redundant.
    Some(ids.split_off(cap.max(1)))
}

fn pool_target() -> usize {
    std::env::var("MESH_PX_POOL_TARGET")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(8)
}

fn conn_counts(
    connected: &HashMap<PeerId, HashMap<ConnectionId, (String, bool)>>,
) -> HashMap<PeerId, usize> {
    connected.iter().map(|(p, m)| (*p, m.len())).collect()
}

/// Configuration faults must latch instead of retrying forever: dialing
/// ourselves or reaching a host that presents the WRONG identity will never
/// heal by waiting. Everything else is a network condition.
fn dial_error_is_terminal(error: &libp2p::swarm::DialError) -> bool {
    use libp2p::swarm::DialError;
    matches!(
        error,
        DialError::WrongPeerId { .. } | DialError::LocalPeerId { .. }
    )
}

/// Execute one dial plan. Immediate `swarm.dial()` rejection is a real
/// outcome and is fed back into the registry (and its waiters) instead of
/// being dropped on the floor.
fn issue_dial(
    swarm: &mut libp2p::Swarm<Px>,
    desired: &mut PeerRegistry,
    peer: PeerId,
    kind: DialKind,
    addrs: Vec<Multiaddr>,
) {
    let opts = match kind {
        DialKind::Base => DialOpts::peer_id(peer).addresses(addrs).build(),
        // Extra connections are additional congestion-control flows; a
        // fresh local port keeps them off one 4-tuple (see the pool-fill
        // comment at ConnectionEstablished).
        DialKind::Extra => DialOpts::peer_id(peer)
            .addresses(addrs)
            .condition(PeerCondition::Always)
            .allocate_new_port()
            .build(),
    };
    // Tag the attempt: only THIS ConnectionId's outcome may clear the
    // guard or count a failure (dial incarnation fencing, B3+).
    let dial_conn_id = opts.connection_id();
    desired.note_dial_issued(&peer, dial_conn_id);
    if let Err(error) = swarm.dial(opts) {
        let now = std::time::Instant::now();
        if matches!(error, libp2p::swarm::DialError::DialPeerConditionFalse(_)) {
            desired.on_dial_condition_false(&peer, Some(dial_conn_id), now);
            return;
        }
        let terminal = dial_error_is_terminal(&error);
        if terminal {
            tracing::error!("dial {peer} terminal config fault: {error}");
        }
        for waiter in
            desired.on_dial_failure(&peer, Some(dial_conn_id), error.to_string(), terminal, now)
        {
            let prefix = if terminal { "terminal: " } else { "" };
            let _ = waiter.send(Err(format!("{prefix}{error}")));
        }
    }
}

/// Yamux receive window (bytes). libp2p 0.56 starts each stream at 256 KiB;
/// on a 156 ms path that is ~1.6 MB/s until auto-tune runs, and auto-tune
/// does not run until a ping RTT is known. 16 MiB covers ~100 MB/s / 156 ms.
fn parse_yamux_window(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.parse().ok())
        .filter(|&v| v >= 256 * 1024)
        .unwrap_or(16 * 1024 * 1024)
}

fn yamux_config() -> yamux::Config {
    let window = parse_yamux_window(std::env::var("MESH_PX_YAMUX_WINDOW").ok().as_deref());
    let mut cfg = yamux::Config::default();
    // Any Config::set_* switches libp2p from yamux 0.13 (auto-tune) to 0.12
    // (fixed window). That is what we want: a BDP-sized window on stream open.
    #[allow(deprecated)]
    {
        cfg.set_receive_window_size(window);
        cfg.set_max_buffer_size((window as usize).saturating_mul(2));
        cfg.set_window_update_mode(yamux::WindowUpdateMode::on_receive());
    }
    cfg
}

fn send_on_lane(
    swarm: &mut libp2p::Swarm<Px>,
    lane: Lane,
    peer: &PeerId,
    req: BlockRequest,
) -> request_response::OutboundRequestId {
    match lane {
        Lane::Ctl => swarm.behaviour_mut().blocks_ctl.send_request(peer, req),
        Lane::Ckpt => swarm.behaviour_mut().blocks_ckpt.send_request(peer, req),
        Lane::Legacy => swarm.behaviour_mut().blocks_legacy.send_request(peer, req),
        Lane::Owner(i) => swarm.behaviour_mut().owners.send(i, peer, req),
    }
}

fn respond_on_lane(
    swarm: &mut libp2p::Swarm<Px>,
    lane: Lane,
    channel: request_response::ResponseChannel<BlockResponse>,
    resp: BlockResponse,
) {
    match lane {
        Lane::Ctl => {
            let _ = swarm.behaviour_mut().blocks_ctl.send_response(channel, resp);
        }
        Lane::Ckpt => {
            let _ = swarm.behaviour_mut().blocks_ckpt.send_response(channel, resp);
        }
        Lane::Legacy => {
            let _ = swarm.behaviour_mut().blocks_legacy.send_response(channel, resp);
        }
        Lane::Owner(i) => {
            let _ = swarm.behaviour_mut().owners.respond(i, channel, resp);
        }
    }
}

struct StripeAcc {
    left: usize,
    err: Option<String>,
    resp: Option<oneshot::Sender<Result<(), String>>>,
}

enum PushWait {
    Single(oneshot::Sender<Result<(), String>>),
    Stripe(std::sync::Arc<std::sync::Mutex<StripeAcc>>),
}

struct FetchStripe {
    parts: Vec<Option<Vec<u8>>>,
    left: usize,
    resp: Option<oneshot::Sender<Result<Vec<u8>, String>>>,
}

async fn h_peers(State(c): State<Ctl>) -> impl IntoResponse {
    let (tx, rx) = oneshot::channel();
    let _ = c.tx.send(Cmd::Peers(tx)).await;
    let ps = tokio::time::timeout(Duration::from_secs(10), rx)
        .await.ok().and_then(|r| r.ok()).unwrap_or_default();
    Json(serde_json::json!({"peers": ps}))
}

async fn h_bootstrap(State(c): State<Ctl>) -> impl IntoResponse {
    let (tx, rx) = oneshot::channel();
    let _ = c.tx.send(Cmd::Bootstrap(tx)).await;
    match tokio::time::timeout(Duration::from_secs(30), rx).await {
        Ok(Ok(Ok(()))) => Json(serde_json::json!({"ok": true})),
        Ok(Ok(Err(e))) => Json(serde_json::json!({"ok": false, "error": e})),
        _ => Json(serde_json::json!({"ok": false, "error": "timeout"})),
    }
}

#[derive(Deserialize)]
struct PubReq {
    topic: String,
    data: String,
    #[serde(default)]
    loopback: bool,
}

async fn h_publish(State(c): State<Ctl>, Json(r): Json<PubReq>) -> impl IntoResponse {
    // Gossipsub deliberately does not deliver a publisher's own message back
    // to itself.  Eight local composers share this sidecar, so destination-
    // addressed traffic between two local composer processes needs an explicit
    // inbox copy.  Callers request this only when the destination is local.
    if r.loopback {
        let value = serde_json::from_str::<serde_json::Value>(&r.data)
            .unwrap_or_else(|_| serde_json::json!({"raw_hex": hex::encode(r.data.as_bytes())}));
        let mut inbox = c.inbox.lock().await;
        let queue = inbox.entry(r.topic.clone()).or_default();
        if queue.len() >= INBOX_MAX_PER_TOPIC {
            queue.pop_front();
        }
        queue.push_back(value);
    }
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Publish(r.topic, r.data.into_bytes(), tx)).await.is_err() {
        return Json(serde_json::json!({"ok": false, "error": "swarm gone"}));
    }
    match tokio::time::timeout(Duration::from_secs(5), rx).await {
        Ok(Ok(Ok(()))) => Json(serde_json::json!({"ok": true})),
        Ok(Ok(Err(e))) => Json(serde_json::json!({"ok": false, "error": e})),
        _ => Json(serde_json::json!({"ok": false, "error": "publish timeout"})),
    }
}

#[derive(Deserialize)]
struct SubReq { topic: String }

async fn h_subscribe(State(c): State<Ctl>, Json(r): Json<SubReq>) -> impl IntoResponse {
    c.inbox.lock().await.entry(r.topic.clone()).or_default();
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Subscribe(r.topic.clone(), tx)).await.is_err() {
        return Json(serde_json::json!({"ok": false, "error": "swarm gone"}));
    }
    // The actual gossipsub outcome, not a fire-and-forget ack. Even on
    // error the topic stays in the desired registry and is retried by
    // the reconciler.
    match tokio::time::timeout(Duration::from_secs(10), rx).await {
        Ok(Ok(Ok(newly))) => {
            Json(serde_json::json!({"ok": true, "topic": r.topic, "newly_subscribed": newly}))
        }
        Ok(Ok(Err(e))) => Json(serde_json::json!({"ok": false, "error": e})),
        _ => Json(serde_json::json!({"ok": false, "error": "subscribe timeout"})),
    }
}

#[derive(Deserialize)]
struct ServingReq {
    uuid: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    pid: u64,
}

/// The local Python process registers its per-process serving UUID here so
/// /status can expose it next to boot_id.
async fn h_serving(State(c): State<Ctl>, Json(r): Json<ServingReq>) -> impl IntoResponse {
    if r.uuid.is_empty() || r.uuid.len() > 128 {
        return Json(serde_json::json!({"ok": false, "error": "config: bad serving uuid"}));
    }
    *c.serving.lock().await = Some(serde_json::json!({
        "uuid": r.uuid,
        "role": r.role,
        "pid": r.pid,
        "registered_unix_ms": unix_millis(),
    }));
    Json(serde_json::json!({"ok": true, "boot_id": c.boot_id}))
}

async fn h_status(State(c): State<Ctl>) -> impl IntoResponse {
    let mut body = serde_json::json!({
        "ok": true,
        "boot_id": c.boot_id,
        "peer_id": c.peer_id,
        "uptime_s": c.started.elapsed().as_secs_f64(),
    });
    if let Some(serving) = c.serving.lock().await.clone() {
        body["python_serving"] = serving;
    }
    let (tx, rx) = oneshot::channel();
    if c.tx.send(Cmd::Status(tx)).await.is_ok() {
        match tokio::time::timeout(Duration::from_secs(5), rx).await {
            Ok(Ok(loop_state)) => {
                if let (Some(dst), Some(src)) = (body.as_object_mut(), loop_state.as_object()) {
                    for (key, value) in src {
                        dst.insert(key.clone(), value.clone());
                    }
                }
            }
            // A wedged swarm loop must be VISIBLE, not an empty answer.
            _ => {
                body["ok"] = serde_json::json!(false);
                body["error"] = serde_json::json!("swarm loop unresponsive");
            }
        }
    } else {
        body["ok"] = serde_json::json!(false);
        body["error"] = serde_json::json!("swarm gone");
    }
    Json(body)
}

#[derive(Deserialize)]
struct MsgQuery { topic: Option<String> }

async fn h_messages(
    State(c): State<Ctl>,
    axum::extract::Query(q): axum::extract::Query<MsgQuery>,
) -> impl IntoResponse {
    let mut inbox = c.inbox.lock().await;
    let mut out: Vec<serde_json::Value> = Vec::new();
    match q.topic {
        // Drain one topic, leaving every other client's queue untouched.
        Some(t) => {
            if let Some(queue) = inbox.get_mut(&t) {
                out.extend(queue.drain(..));
            }
        }
        // No topic given: drain everything. Kept for callers that predate
        // per-topic queues.
        None => {
            for queue in inbox.values_mut() {
                out.extend(queue.drain(..));
            }
        }
    }
    Json(serde_json::json!({"messages": out}))
}

async fn h_health(State(c): State<Ctl>) -> impl IntoResponse {
    Json(serde_json::json!({"ok": true, "peer_id": c.peer_id}))
}

async fn h_put(State(c): State<Ctl>, body: axum::body::Bytes) -> impl IntoResponse {
    match c.store.put(&body) {
        Ok(cid) => {
            let _ = c.tx.send(Cmd::Announce(vec![cid.clone()])).await;
            Json(serde_json::json!({"ok": true, "cid": cid})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
        ).into_response(),
    }
}

async fn h_get_block(State(c): State<Ctl>, AxPath(cid): AxPath<String>) -> impl IntoResponse {
    match c.store.get(&cid) {
        Ok(data) => (StatusCode::OK, data).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

#[derive(Deserialize)]
struct SignAuthReq {
    method: String,
    run_id: String,
    #[serde(default)]
    claimed_composer_id: u64,
    #[serde(default)]
    role: String,
    audience_logical_id: String,
    #[serde(default)]
    budget_ms: u64,
    #[serde(default)]
    traffic_class: String,
    request_digest: String,
    #[serde(default = "default_auth_epoch")]
    auth_epoch: u64,
    #[serde(default)]
    node_id: u64,
    #[serde(default)]
    capability_ref: String,
}

fn default_auth_epoch() -> u64 { 1 }

async fn h_sign_auth(State(c): State<Ctl>, Json(r): Json<SignAuthReq>) -> impl IntoResponse {
    let digest = match hex::decode(r.request_digest.trim_start_matches("0x")) {
        Ok(d) => d,
        Err(e) => {
            return Json(serde_json::json!({"ok": false, "error": format!("bad digest: {e}")}));
        }
    };
    let allocated = {
        let mut auth = c.auth.lock().await;
        match auth.allocate(r.auth_epoch) {
            Ok(pair) => pair,
            Err(e) => {
                return Json(serde_json::json!({"ok": false, "error": e.to_string()}));
            }
        }
    };
    let (nonce_epoch, nonce_counter) = allocated;
    let transcript = build_auth_transcript(
        &r.audience_logical_id,
        r.auth_epoch,
        &r.capability_ref,
        &r.method,
        &r.run_id,
        r.node_id,
        r.claimed_composer_id,
        &r.role,
        r.budget_ms,
        &r.traffic_class,
        nonce_epoch,
        nonce_counter,
        &digest,
    );
    let sig = match c.sign_key.sign(&transcript) {
        Ok(s) => s,
        Err(e) => {
            return Json(serde_json::json!({"ok": false, "error": format!("sign: {e}")}));
        }
    };
    Json(serde_json::json!({
        "ok": true,
        "nonce_epoch": nonce_epoch,
        "nonce_counter": nonce_counter,
        "sig": hex::encode(sig),
        "transcript": hex::encode(transcript),
    }))
}

// ---------------- main ----------------

#[tokio::main]
async fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--print-capabilities") {
        println!("{}", serde_json::json!({"genesis_versions": [1, 2, 3]}));
        return Ok(());
    }
    // Parallax discovery is opt-in. Absent the flag, /px/* is unchanged,
    // including the historical bare-dial /connect path (see WORK_SUMMARY_X2).
    if std::env::args().any(|a| matches!(a.as_str(), "--parallax-role" | "--bootstrap-source" | "--bootstrap-cache" | "--bootstrap-run-id")) {
        parallax_node::run().await;
    }

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let mut root = std::env::var("PX_ROOT").unwrap_or_else(|_| "./pxdata".into());
    let mut p2p_port: u16 = 4001;
    let mut ctl_port: u16 = 4101;
    let mut bootstrap: Vec<String> = Vec::new();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--root" => { root = args[i + 1].clone(); i += 2; }
            "--p2p-port" => { p2p_port = args[i + 1].parse()?; i += 2; }
            "--ctl-port" => { ctl_port = args[i + 1].parse()?; i += 2; }
            "--bootstrap" => { bootstrap.push(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let st = store::Store::new(&root)?;

    // Persistent identity: the PeerId must survive restarts, or every reboot
    // looks like a brand-new node and ownership history cannot be attributed.
    let keypath = std::path::Path::new(&root).join("node.key");
    let kp = if keypath.exists() {
        let bytes = std::fs::read(&keypath)?;
        identity::Keypair::from_protobuf_encoding(&bytes)?
    } else {
        let kp = identity::Keypair::generate_ed25519();
        std::fs::write(&keypath, kp.to_protobuf_encoding()?)?;
        kp
    };
    let local_peer = PeerId::from(kp.public());
    tracing::info!(%local_peer, "px p2p identity");
    // Fresh per start: the PeerId deliberately survives restarts, so it can
    // never tell Python "this is a NEW daemon whose subscriptions are gone".
    let boot_id = {
        use blake2::{Blake2b512, Digest};
        let mut hasher = Blake2b512::new();
        hasher.update(identity::Keypair::generate_ed25519().public().encode_protobuf());
        hasher.update(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u128)
                .unwrap_or(0)
                .to_le_bytes(),
        );
        hasher.update(std::process::id().to_le_bytes());
        hex::encode(&hasher.finalize()[..16])
    };
    tracing::info!(%boot_id, "px boot id");
    let sign_key = kp.clone();
    let auth = Arc::new(Mutex::new(AuthCounter::load(
        std::path::Path::new(&root).join("auth_counter"),
    )?));
    // One connection is one congestion-control flow, and on the 146 ms leg a
    // single flow tops out near 8 MB/s against ~75 MB/s across eight. Several
    // connections per peer are therefore load-bearing for WAN throughput, not
    // waste -- but unbounded, they are how this fleet reached seven.
    let max_conns_per_peer: usize = std::env::var("MESH_PX_MAX_CONNS_PER_PEER")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(4);
    tracing::info!(max_conns_per_peer, "px connection pool cap");
    // A training sidecar provides far more than libp2p-kad's 1,024-key
    // in-memory default: every tree fragment, checkpoint artifact, and expert
    // state is content addressed independently. Hitting that default makes
    // DHT fallback silently stop learning about new blocks. Keep the limit
    // configurable, but large enough for a long-running fleet by default.
    let max_provided_keys = std::env::var("PX_MAX_PROVIDED_KEYS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1 << 20);
    tracing::info!(max_provided_keys, "px provider-record capacity");
    let quic_keep_alive_s: u64 = std::env::var("MESH_PX_QUIC_KEEPALIVE_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(2);
    let quic_idle_timeout_ms: u32 = std::env::var("MESH_PX_QUIC_IDLE_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1000)
        .unwrap_or(6_000);
    // A request handed to a dead connection is dead until this fires. Tempting
    // to make it small so the client retries sooner -- but 8 s was measured to
    // be WORSE than the 20 s it replaced: during a checkpoint drain the root
    // serves a large backlog, legitimate ranged reads ran past 8 s, and the
    // client exhausted its retries into "all providers failed" and killed the
    // trainer. Dead connections are now handled where they belong (bounded
    // pool, ping eviction, dial direction), so this only needs to be longer
    // than a genuinely slow transfer.
    let block_request_timeout_s: u64 = std::env::var("MESH_PX_BLOCK_REQUEST_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(180);
    let yamux_window = parse_yamux_window(std::env::var("MESH_PX_YAMUX_WINDOW").ok().as_deref());
    tracing::info!(
        quic_keep_alive_s, quic_idle_timeout_ms, block_request_timeout_s, yamux_window,
        "px liveness settings"
    );

    let mut swarm = SwarmBuilder::with_existing_identity(kp)
        .with_tokio()
        .with_tcp(tcp::Config::default(), noise::Config::new, yamux_config)?
        .with_quic_config(|mut cfg| {
            // A connection to a peer behind a NAT port-forward can go
            // half-open: this node kept listing two live connections to a peer
            // that had no record of it at all. request-response keeps handing
            // requests to such a connection, and each one is lost until the
            // protocol timeout. libp2p's defaults (keep-alive 5 s, idle 10 s)
            // leave that window open far longer than a training step.
            cfg.keep_alive_interval = Duration::from_secs(quic_keep_alive_s);
            cfg.max_idle_timeout = quic_idle_timeout_ms;
            // Not binding today -- one flow is congestion-limited well below
            // this -- but a 15 MB connection window would cap a healed path at
            // ~102 MB/s over 146 ms, so lift it out of the way.
            cfg.max_connection_data = 64 * 1024 * 1024;
            cfg.max_stream_data = 32 * 1024 * 1024;
            cfg
        })
        .with_dns()?
        .with_relay_client(noise::Config::new, yamux_config)?
        .with_behaviour(|k, relay_client| {
            let mut kcfg = kad::Config::new(StreamProtocol::new("/px/kad/1.0.0"));
            kcfg.set_query_timeout(Duration::from_secs(30));
            let mut store_config = MemoryStoreConfig::default();
            store_config.max_provided_keys = max_provided_keys;
            let kad = kad::Behaviour::with_config(
                k.public().to_peer_id(),
                MemoryStore::with_config(k.public().to_peer_id(), store_config),
                kcfg,
            );
            // One request-response Behaviour per family (ctl / ckpt /
            // legacy) plus 32 owner-shard Behaviours. A single Behaviour
            // with many protocols only tries them as a fallback list; it
            // cannot send on a chosen protocol. Separate Behaviours are
            // how Relora owner 7 stays off the GDN2C timeout map.
            let rr_timeout = Duration::from_secs(block_request_timeout_s);
            let blocks_legacy = block_rr(StreamProtocol::new(PROTO_LEGACY), rr_timeout);
            let blocks_ctl = block_rr(StreamProtocol::new(PROTO_CTL), rr_timeout);
            let blocks_ckpt = block_rr(StreamProtocol::new(PROTO_CKPT), rr_timeout);
            let owners = OwnerBank::build(rr_timeout);
            let identify = identify::Behaviour::new(identify::Config::new(
                "/px/id/1.0.0".into(),
                k.public(),
            ));
            let gossip_cfg = gossipsub::ConfigBuilder::default()
                .max_transmit_size(2 * 1024 * 1024)
                .validation_mode(gossipsub::ValidationMode::Strict)
                .build()
                .expect("valid gossipsub config");
            let gossip = gossipsub::Behaviour::new(
                gossipsub::MessageAuthenticity::Signed(k.clone()),
                gossip_cfg,
            )
            .expect("valid gossipsub config");
            Px {
                kad,
                blocks_legacy,
                blocks_ctl,
                blocks_ckpt,
                owners,
                identify,
                gossip,
                // Defaults (15s interval / 20s timeout) fire DURING a healthy
                // bulk transfer: a 28 MB push saturates the link and ping's
                // substream negotiation loses the race, so the evictor below
                // reaps the connection carrying the payload. Measured as
                // "ping protocol negotiation timed out" against pushes that
                // were making progress. A minute still reaps a dead path well
                // inside the 30s block-request timeout's retry budget.
                ping: ping::Behaviour::new(
                    ping::Config::new()
                        .with_interval(Duration::from_secs(30))
                        .with_timeout(Duration::from_secs(60)),
                ),
                autonat: autonat::Behaviour::new(k.public().to_peer_id(), Default::default()),
                dcutr: dcutr::Behaviour::new(k.public().to_peer_id()),
                relay_client,
            }
        })?
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
        .build();

    // Trainers never listen (INV-2): NAT/firewall/port-map is off the
    // critical path. Syncers listen. QUIC/UDP is measured anti-scaling
    // on these WAN paths (mesh_connect.py); TCP+yamux is the only
    // default. Opt back into QUIC listen with MESH_PX_ENABLE_QUIC=1
    // (syncers only).
    let role = std::env::var("MESH_NODE_ROLE").unwrap_or_default();
    let listen_requested = trainer_should_listen(
        &role,
        std::env::var("MESH_PX_LISTEN").ok().as_deref(),
    );
    let enable_quic = quic_listen_enabled(
        std::env::var("MESH_PX_ENABLE_QUIC").ok().as_deref(),
    );
    if listen_requested {
        swarm.behaviour_mut().kad.set_mode(Some(kad::Mode::Server));
        swarm.listen_on(format!("/ip4/0.0.0.0/tcp/{p2p_port}").parse::<Multiaddr>()?)?;
        if enable_quic {
            swarm.listen_on(
                format!("/ip4/0.0.0.0/udp/{p2p_port}/quic-v1").parse::<Multiaddr>()?,
            )?;
        }
        tracing::info!(
            listen = true,
            quic = enable_quic,
            port = p2p_port,
            "px listen"
        );
    } else {
        swarm.behaviour_mut().kad.set_mode(Some(kad::Mode::Client));
        tracing::info!("px listen disabled (trainer / MESH_PX_LISTEN=0)");
    }

    // Bootstraps are DESIRED peers, not one-shot dials: they land in the
    // registry and the reconciler dials them (immediately on the first
    // tick) and forever after on loss.
    let mut desired = PeerRegistry::new();
    let mut wanted_topics = TopicRegistry::new();
    // Bootstraps given WITHOUT a /p2p suffix: the peer id is learned on
    // first establishment and the address is then adopted into the
    // desired-peer registry, so they reconcile forever like everything
    // else (B3+ honest-/connect fix — these used to be one-shot dials).
    let mut pending_noid: Vec<(Multiaddr, bool, usize)> = Vec::new();
    let boot_now = std::time::Instant::now();
    for b in &bootstrap {
        match b.parse::<Multiaddr>() {
            Ok(ma) => {
                if let Some(Protocol::P2p(pid)) =
                    ma.iter().find(|p| matches!(p, Protocol::P2p(_)))
                {
                    swarm.behaviour_mut().kad.add_address(&pid, ma.clone());
                    desired.ensure(
                        pid,
                        Some(ma),
                        true,
                        pool_target().min(max_conns_per_peer),
                        boot_now,
                    );
                } else {
                    // No /p2p suffix: dial now, adopt into the registry
                    // when establishment reveals the peer id.
                    pending_noid.push((
                        ma.clone(),
                        true,
                        pool_target().min(max_conns_per_peer),
                    ));
                    let _ = swarm.dial(ma);
                }
            }
            Err(e) => tracing::error!("bootstrap {b} is not a multiaddr: {e}"),
        }
    }

    // Re-announce everything already on disk, so a restarted node is
    // immediately useful as a provider instead of a leech.
    for cid in st.list() {
        if let Ok(k) = record_key(&cid) {
            let _ = swarm.behaviour_mut().kad.start_providing(k);
        }
    }

    let (tx, mut rx) = mpsc::channel::<Cmd>(1024);
    let listen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let inbox: Arc<Mutex<HashMap<String, VecDeque<serde_json::Value>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let ctl = Ctl {
        tx,
        peer_id: local_peer.to_string(),
        listen: listen.clone(),
        store: st.clone(),
        inbox: inbox.clone(),
        sign_key,
        auth,
        boot_id,
        started: std::time::Instant::now(),
        serving: Arc::new(Mutex::new(None)),
    };
    // gossipsub reports a TopicHash, which cannot be reversed, so keep the
    // mapping for every topic this node joins.
    let mut topic_names: HashMap<gossipsub::TopicHash, String> = HashMap::new();

    let app = Router::new()
        .route("/id", get(h_id))
        .route("/health", get(h_health))
        .route("/sign_auth", post(h_sign_auth))
        .route(
            "/put",
            post(h_put).layer(axum::extract::DefaultBodyLimit::max(
                MAX_BLOCK_RESPONSE as usize,
            )),
        )
        .route("/block/:cid", get(h_get_block))
        .route("/announce", post(h_announce))
        .route("/providers/:cid", get(h_providers))
        .route("/fetch", post(h_fetch))
        // axum caps request bodies at 2 MB by default, which silently broke
        // every push as a client-side "Broken pipe". Pushes ARE the payload,
        // so the limit has to match what a block may be.
        .route(
            "/push",
            post(h_push).layer(axum::extract::DefaultBodyLimit::max(
                MAX_BLOCK_RESPONSE as usize,
            )),
        )
        .route("/connect", post(h_connect))
        .route("/disconnect", post(h_disconnect))
        .route("/peers", get(h_peers))
        .route("/bootstrap", post(h_bootstrap))
        .route("/publish", post(h_publish))
        .route("/subscribe", post(h_subscribe))
        .route("/messages", get(h_messages))
        .route("/status", get(h_status))
        .route("/serving", post(h_serving))
        .with_state(ctl);
    let lst = tokio::net::TcpListener::bind(("127.0.0.1", ctl_port)).await?;
    tokio::spawn(async move { let _ = axum::serve(lst, app).await; });
    tracing::info!("control api on 127.0.0.1:{ctl_port}");

    // pending queries. Keyed by (lane, request_id) because each
    // request-response Behaviour has its own id counter; ids collide
    // across lanes if we flatten them.
    type ReqKey = (Lane, request_response::OutboundRequestId);
    let mut prov_q: HashMap<kad::QueryId, (oneshot::Sender<Vec<String>>, Vec<String>)> = HashMap::new();
    let mut fetch_q: HashMap<ReqKey, oneshot::Sender<Result<Vec<u8>, String>>> = HashMap::new();
    let mut push_q: HashMap<ReqKey, PushWait> = HashMap::new();
    let mut fetch_size_q: HashMap<
        ReqKey,
        (String, PeerId, oneshot::Sender<Result<Vec<u8>, String>>),
    > = HashMap::new();
    let mut fetch_part_q: HashMap<
        ReqKey,
        (std::sync::Arc<std::sync::Mutex<FetchStripe>>, usize),
    > = HashMap::new();
    let pool_target = pool_target().min(max_conns_per_peer);
    tracing::info!(pool_target, max_conns_per_peer, "px connection pool target");
    let mut want: HashMap<kad::QueryId, (String, Option<(u64, u64)>, bool, Lane, oneshot::Sender<Result<Vec<u8>, String>>)> = HashMap::new();
    let mut boot_q: Vec<oneshot::Sender<Result<(), String>>> = Vec::new();
    // Wall-clock stamps of the last outbound send and inbound receive, so
    // /status can show "alive but silent" vs "actually flowing".
    let mut last_tx_ms: Option<u64> = None;
    let mut last_rx_ms: Option<u64> = None;
    let reconcile_every = Duration::from_millis(
        std::env::var("MESH_PX_RECONCILE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v >= 100)
            .unwrap_or(500),
    );
    let mut reconcile_tick = tokio::time::interval(reconcile_every);
    reconcile_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut rtts: HashMap<PeerId, f64> = HashMap::new();
    // Actual live remote endpoints, keyed per connection.  Kademlia buckets
    // are prefix ranges containing MANY peers; flattening one bucket made
    // /peers attribute every address in that bucket to every peer, so the
    // launcher could not tell a 0.5 ms LAN path from a 150 ms WAN path.
    //
    // The bool is `is_dialer`: which side opened the connection, which is what
    // makes duplicate pruning below converge without the two peers each
    // closing the other's connection and leaving the pair with none.
    let mut connected_addrs: HashMap<PeerId, HashMap<ConnectionId, (String, bool)>> =
        HashMap::new();
    // Completed off-loop block reads, ready to hand back to request-response.
    let (block_reads_tx, mut block_reads_rx) =
        mpsc::unbounded_channel::<(Lane, PeerId, request_response::ResponseChannel<BlockResponse>, BlockResponse)>();

    loop {
        tokio::select! {
            Some((lane, _peer, channel, resp)) = block_reads_rx.recv() => {
                // send_response needs &mut Swarm, so the read happens on a
                // blocking worker and only the handoff runs on this loop.
                respond_on_lane(&mut swarm, lane, channel, resp);
            }
            _ = reconcile_tick.tick() => {
                // Desired-state reconciliation: this is what turns "dialed
                // once at startup" into "kept connected forever".
                for topic in wanted_topics.pending() {
                    let t = gossipsub::IdentTopic::new(topic.clone());
                    topic_names.insert(t.hash(), topic.clone());
                    match swarm.behaviour_mut().gossip.subscribe(&t) {
                        Ok(_) => {
                            tracing::info!("reconciled subscription {topic}");
                            wanted_topics.mark(&topic, Ok(()));
                        }
                        Err(e) => wanted_topics.mark(&topic, Err(format!("{e:?}"))),
                    }
                }
                let counts = conn_counts(&connected_addrs);
                let now = std::time::Instant::now();
                for plan in desired.plans(&counts, now) {
                    tracing::debug!(peer = %plan.peer, kind = ?plan.kind, "reconcile dial");
                    issue_dial(&mut swarm, &mut desired, plan.peer, plan.kind, plan.addrs);
                }
            }
            Some(cmd) = rx.recv() => match cmd {
                Cmd::Announce(cids) => {
                    for c in cids {
                        if let Ok(k) = record_key(&c) {
                            let _ = swarm.behaviour_mut().kad.start_providing(k);
                        }
                    }
                }
                Cmd::Providers(cid, resp) => match record_key(&cid) {
                    Ok(k) => { let q = swarm.behaviour_mut().kad.get_providers(k); prov_q.insert(q, (resp, Vec::new())); }
                    Err(_) => { let _ = resp.send(Vec::new()); }
                },
                Cmd::Push(cid, peer, data, lane, resp) => {
                    match peer.parse::<PeerId>() {
                        Ok(p) => {
                            last_tx_ms = Some(unix_millis());
                            let conns = connected_addrs
                                .get(&p)
                                .map(|m| m.len())
                                .unwrap_or(1);
                            let spans = stripe_for_lane(lane, data.len() as u64, conns);
                            let total = data.len() as u64;
                            if spans.len() <= 1 {
                                let id = send_on_lane(
                                    &mut swarm,
                                    lane,
                                    &p,
                                    BlockRequest {
                                        cid,
                                        size_only: false,
                                        range: None,
                                        push: Some(data),
                                        total: None,
                                    },
                                );
                                push_q.insert((lane, id), PushWait::Single(resp));
                            } else {
                                tracing::info!(
                                    stripes = spans.len(),
                                    bytes = total,
                                    conns,
                                    ?lane,
                                    "striped push"
                                );
                                let acc = std::sync::Arc::new(std::sync::Mutex::new(StripeAcc {
                                    left: spans.len(),
                                    err: None,
                                    resp: Some(resp),
                                }));
                                for (lo, hi) in spans {
                                    let piece = data[lo as usize..=hi as usize].to_vec();
                                    let id = send_on_lane(
                                        &mut swarm,
                                        lane,
                                        &p,
                                        BlockRequest {
                                            cid: cid.clone(),
                                            size_only: false,
                                            range: Some((lo, hi)),
                                            push: Some(piece),
                                            total: Some(total),
                                        },
                                    );
                                    push_q.insert((lane, id), PushWait::Stripe(acc.clone()));
                                }
                            }
                        }
                        Err(e) => { let _ = resp.send(Err(e.to_string())); }
                    }
                }
                Cmd::Fetch(cid, peer, range, size_only, lane, resp) => {
                    if let Some(p) = peer.as_ref().and_then(|s| s.parse::<PeerId>().ok()) {
                        last_tx_ms = Some(unix_millis());
                        if range.is_none() && !size_only {
                            let id = send_on_lane(
                                &mut swarm,
                                lane,
                                &p,
                                BlockRequest {
                                    cid: cid.clone(),
                                    range: None,
                                    size_only: true,
                                    push: None,
                                    total: None,
                                },
                            );
                            fetch_size_q.insert((lane, id), (cid, p, resp));
                        } else {
                            let id = send_on_lane(
                                &mut swarm,
                                lane,
                                &p,
                                BlockRequest {
                                    cid,
                                    range,
                                    size_only,
                                    push: None,
                                    total: None,
                                },
                            );
                            fetch_q.insert((lane, id), resp);
                        }
                    } else if let Ok(k) = record_key(&cid) {
                        // No peer named: find providers first, then request.
                        let q = swarm.behaviour_mut().kad.get_providers(k);
                        want.insert(q, (cid, range, size_only, lane, resp));
                    } else {
                        let _ = resp.send(Err("bad cid".into()));
                    }
                }
                Cmd::Connect(addr, extra, required, resp) => match addr.parse::<Multiaddr>() {
                    Ok(ma) => {
                        let pid = ma.iter().find_map(|p| if let Protocol::P2p(id) = p { Some(id) } else { None });
                        if let Some(pid) = pid {
                            swarm.behaviour_mut().kad.add_address(&pid, ma.clone());
                            // "Ensure desired peer": register for permanent
                            // reconciliation. extra=true keeps its historical
                            // meaning of "I want the full flow pool", which
                            // is now a desired count the reconciler maintains
                            // instead of one extra dial fired blind.
                            let want = if extra { pool_target } else { 1 };
                            let have = connected_addrs.get(&pid).map(|m| m.len()).unwrap_or(0);
                            let now = std::time::Instant::now();
                            {
                                let dp = desired.ensure(pid, Some(ma), required, want, now);
                                if have >= 1 {
                                    // Usable now; pool top-up is the
                                    // reconciler's job.
                                    let _ = resp.send(Ok(pid.to_string()));
                                } else {
                                    // Waiters stack: concurrent callers all
                                    // wait on the ONE in-flight dial. An
                                    // explicit ensure also overrides any
                                    // leftover backoff.
                                    dp.waiters.push(resp);
                                    dp.next_retry = now;
                                }
                            }
                            if have == 0 {
                                let counts = conn_counts(&connected_addrs);
                                for plan in desired.plans(&counts, now) {
                                    issue_dial(&mut swarm, &mut desired, plan.peer, plan.kind, plan.addrs);
                                }
                            }
                        } else {
                            // No /p2p suffix: the peer id is learned on
                            // establishment, then adopted into the
                            // registry. An accepted dial is DIALING (an
                            // outcome not yet known), never "established".
                            let want = if extra { pool_target } else { 1 };
                            pending_noid.retain(|(a, _, _)| a != &ma);
                            pending_noid.push((ma.clone(), required, want));
                            match swarm.dial(ma) {
                                Ok(()) => { let _ = resp.send(Ok("dialing: no /p2p suffix; outcome pending".into())); }
                                Err(e) => { let _ = resp.send(Err(e.to_string())); }
                            }
                        }
                    }
                    Err(e) => { let _ = resp.send(Err(format!("config: bad multiaddr: {e}"))); }
                },
                Cmd::Disconnect(peer, resp) => match peer.parse::<PeerId>() {
                    Ok(peer_id) => match swarm.disconnect_peer_id(peer_id) {
                        Ok(()) => { let _ = resp.send(Ok(())); }
                        Err(()) => { let _ = resp.send(Err("peer is not connected".into())); }
                    },
                    Err(e) => { let _ = resp.send(Err(e.to_string())); }
                },
                Cmd::Peers(resp) => {
                    let mut out = Vec::new();
                    for p in swarm.connected_peers().cloned().collect::<Vec<_>>() {
                        let mut addrs = connected_addrs.get(&p)
                            .map(|values| values.values().map(|(a, _)| a.clone()).collect::<Vec<_>>())
                            .unwrap_or_default();
                        addrs.sort();
                        addrs.dedup();
                        out.push(PeerInfo { peer: p.to_string(), addrs, rtt_ms: rtts.get(&p).copied() });
                    }
                    let _ = resp.send(out);
                }
                Cmd::Subscribe(topic, resp) => {
                    let t = gossipsub::IdentTopic::new(topic.clone());
                    topic_names.insert(t.hash(), topic.clone());
                    wanted_topics.want(&topic);
                    // The ACTUAL gossipsub outcome goes back to the caller;
                    // a failure stays desired and the reconciler retries.
                    match swarm.behaviour_mut().gossip.subscribe(&t) {
                        Ok(newly) => {
                            wanted_topics.mark(&topic, Ok(()));
                            let _ = resp.send(Ok(newly));
                        }
                        Err(e) => {
                            let msg = format!("{e:?}");
                            wanted_topics.mark(&topic, Err(msg.clone()));
                            let _ = resp.send(Err(msg));
                        }
                    }
                }
                Cmd::Publish(topic, data, resp) => {
                    let t = gossipsub::IdentTopic::new(topic.clone());
                    topic_names.insert(t.hash(), topic.clone());
                    wanted_topics.want(&topic);
                    match swarm.behaviour_mut().gossip.subscribe(&t) {
                        Ok(_) => wanted_topics.mark(&topic, Ok(())),
                        Err(e) => wanted_topics.mark(&topic, Err(format!("{e:?}"))),
                    }
                    match swarm.behaviour_mut().gossip.publish(t, data) {
                        Ok(_) => {
                            last_tx_ms = Some(unix_millis());
                            let _ = resp.send(Ok(()));
                        }
                        Err(e) => {
                            tracing::warn!("gossip publish failed: {e}");
                            let _ = resp.send(Err(e.to_string()));
                        }
                    }
                }
                Cmd::Bootstrap(resp) => {
                    match swarm.behaviour_mut().kad.bootstrap() {
                        Ok(_) => boot_q.push(resp),
                        Err(e) => { let _ = resp.send(Err(e.to_string())); }
                    }
                }
                Cmd::Status(resp) => {
                    let counts = conn_counts(&connected_addrs);
                    let now = std::time::Instant::now();
                    let mut body = desired.status_json(&counts, now);
                    let active: Vec<String> = swarm
                        .behaviour()
                        .gossip
                        .topics()
                        .filter_map(|hash| topic_names.get(hash).cloned())
                        .collect();
                    body["desired_topics"] = serde_json::json!(wanted_topics.desired());
                    body["active_topics"] = serde_json::json!(active);
                    body["connected_peers"] = serde_json::json!(
                        counts
                            .iter()
                            .map(|(p, n)| (p.to_string(), *n))
                            .collect::<HashMap<String, usize>>()
                    );
                    body["last_tx_unix_ms"] = serde_json::json!(last_tx_ms);
                    body["last_rx_unix_ms"] = serde_json::json!(last_rx_ms);
                    let _ = resp.send(body);
                }
            },
            ev = swarm.select_next_some() => match ev {
                SwarmEvent::NewListenAddr { address, .. } => {
                    let full = address.clone().with(Protocol::P2p(local_peer));
                    tracing::info!("listening {full}");
                    listen.lock().await.push(full.to_string());
                }
                SwarmEvent::ConnectionEstablished { peer_id, connection_id, endpoint, .. } => {
                    if endpoint.is_dialer() && !pending_noid.is_empty() {
                        let remote = endpoint.get_remote_address().clone();
                        let base: Multiaddr = remote
                            .iter()
                            .filter(|proto| !matches!(proto, Protocol::P2p(_)))
                            .collect();
                        if let Some(pos) = pending_noid
                            .iter()
                            .position(|(a, _, _)| a == &base || a == &remote)
                        {
                            let (addr0, required, want) = pending_noid.remove(pos);
                            let full = addr0.clone().with(Protocol::P2p(peer_id));
                            swarm.behaviour_mut().kad.add_address(&peer_id, full.clone());
                            desired.ensure(peer_id, Some(full), required, want, std::time::Instant::now());
                            tracing::info!("adopted no-/p2p bootstrap {addr0} as {peer_id} for reconciliation");
                        }
                    }
                    connected_addrs.entry(peer_id).or_default().insert(
                        connection_id,
                        (endpoint.get_remote_address().to_string(), endpoint.is_dialer()),
                    );
                    if let Some(extra) = connections_over_cap(&connected_addrs, &peer_id, max_conns_per_peer) {
                        for victim in extra {
                            tracing::info!("closing connection {victim} to {peer_id} over cap {max_conns_per_peer}");
                            swarm.close_connection(victim);
                        }
                    }
                    let have_now = connected_addrs.get(&peer_id).map(|m| m.len()).unwrap_or(0);
                    for waiter in desired.on_established(&peer_id, have_now, std::time::Instant::now()) {
                        let _ = waiter.send(Ok(peer_id.to_string()));
                    }
                    // Fill a pool of TCP congestion-control flows. request-response
                    // round-robins by request id, so N live connections are N
                    // independent windows -- the measured 8 vs 75 MB/s gap.
                    if endpoint.is_dialer() {
                        let have = connected_addrs
                            .get(&peer_id)
                            .map(|m| m.len())
                            .unwrap_or(0);
                        if have < pool_target {
                            let ma = endpoint.get_remote_address().clone();
                            let opts = DialOpts::peer_id(peer_id)
                                .addresses(vec![ma])
                                .condition(PeerCondition::Always)
                                .allocate_new_port()
                                .build();
                            let _ = swarm.dial(opts);
                        }
                    }
                }
                SwarmEvent::ConnectionClosed { peer_id, connection_id, .. } => {
                    if let Some(entries) = connected_addrs.get_mut(&peer_id) {
                        entries.remove(&connection_id);
                        if entries.is_empty() { connected_addrs.remove(&peer_id); }
                    }
                    let remaining = connected_addrs.get(&peer_id).map(|m| m.len()).unwrap_or(0);
                    if remaining == 0 && desired.peers.contains_key(&peer_id) {
                        tracing::info!("last connection to desired peer {peer_id} closed; scheduling redial");
                    }
                    // Last-close schedules an immediate redial (next tick);
                    // partial pool loss is replenished the same way.
                    desired.on_closed(&peer_id, remaining, std::time::Instant::now());
                }
                SwarmEvent::OutgoingConnectionError { connection_id, peer_id, error, .. } => {
                    if let Some(p) = peer_id {
                        let now = std::time::Instant::now();
                        if matches!(&error, libp2p::swarm::DialError::DialPeerConditionFalse(_)) {
                            desired.on_dial_condition_false(&p, Some(connection_id), now);
                        } else {
                            let terminal = dial_error_is_terminal(&error);
                            if terminal {
                                tracing::error!("dial {p} terminal config fault: {error}");
                            } else if desired.peers.contains_key(&p) {
                                tracing::info!("dial {p} failed ({error}); backoff + retry");
                            }
                            // Fenced by the event's ConnectionId: a stale
                            // or untracked (kad/pool-fill) dial's failure
                            // cannot clear a newer dial's guard.
                            for waiter in desired.on_dial_failure(&p, Some(connection_id), error.to_string(), terminal, now) {
                                let prefix = if terminal { "terminal: " } else { "" };
                                let _ = waiter.send(Err(format!("{prefix}{error}")));
                            }
                        }
                    }
                }
                SwarmEvent::Behaviour(PxEvent::Gossip(gossipsub::Event::Message { message, .. })) => {
                    last_rx_ms = Some(unix_millis());
                    if let Some(name) = topic_names.get(&message.topic).cloned() {
                        // Callers index payload fields directly, so hand back the
                        // parsed object when it is valid JSON. Anything else is
                        // wrapped rather than dropped, so a bad publisher shows up
                        // instead of vanishing.
                        let value = serde_json::from_slice::<serde_json::Value>(&message.data)
                            .unwrap_or_else(|_| serde_json::json!({
                                "raw_hex": hex::encode(&message.data)
                            }));
                        let mut inbox_guard = inbox.lock().await;
                        let queue = inbox_guard.entry(name).or_default();
                        // Bounded: a stalled consumer must not grow the sidecar
                        // without limit. Gossip is best effort and publishers
                        // re-announce, so dropping the oldest is recoverable.
                        if queue.len() >= INBOX_MAX_PER_TOPIC {
                            queue.pop_front();
                        }
                        queue.push_back(value);
                    }
                }
                SwarmEvent::Behaviour(PxEvent::Ping(ping::Event { peer, result: Ok(rtt), .. })) => {
                    rtts.insert(peer, rtt.as_secs_f64() * 1000.0);
                }
                SwarmEvent::Behaviour(PxEvent::Ping(ping::Event { peer, connection, result: Err(err) })) => {
                    // Age is not what makes a connection bad, so the pool is
                    // not pruned by age. This is: a connection whose path has
                    // stopped working still sits in the set that
                    // request-response picks from, and every request assigned
                    // to it is lost until the protocol timeout. Reaping it
                    // here is what keeps a bounded pool a HEALTHY pool.
                    tracing::info!("closing connection {connection} to {peer} after ping failure: {err}");
                    swarm.close_connection(connection);
                }
                SwarmEvent::Behaviour(PxEvent::Identify(identify::Event::Received { peer_id, info, .. })) => {
                    // Learning addresses from identify is what lets the DHT
                    // route to peers we never dialed directly.
                    for a in info.listen_addrs {
                        swarm.behaviour_mut().kad.add_address(&peer_id, a);
                    }
                }
                SwarmEvent::Behaviour(PxEvent::Kad(kad::Event::OutboundQueryProgressed { id, result, step, .. })) => {
                    match result {
                        kad::QueryResult::GetProviders(Ok(kad::GetProvidersOk::FoundProviders { providers, .. })) => {
                            if let Some((_, acc)) = prov_q.get_mut(&id) {
                                for p in &providers { let s = p.to_string(); if !acc.contains(&s) { acc.push(s); } }
                            }
                            if let Some((cid, range, size_only, lane, _)) = want.get(&id) {
                                if let Some(p) = providers.iter().next().copied() {
                                    let (cid, range, size_only, lane) = (cid.clone(), *range, *size_only, *lane);
                                    if let Some((_, _, _, _, resp)) = want.remove(&id) {
                                        let rid = send_on_lane(
                                            &mut swarm,
                                            lane,
                                            &p,
                                            BlockRequest { cid, range, size_only, push: None, total: None },
                                        );
                                        fetch_q.insert((lane, rid), resp);
                                    }
                                }
                            }
                            if step.last {
                                if let Some((resp, acc)) = prov_q.remove(&id) { let _ = resp.send(acc); }
                            }
                        }
                        kad::QueryResult::GetProviders(_) => {
                            if step.last {
                                if let Some((resp, acc)) = prov_q.remove(&id) { let _ = resp.send(acc); }
                                if let Some((_, _, _, _, resp)) = want.remove(&id) { let _ = resp.send(Err("no providers".into())); }
                            }
                        }
                        kad::QueryResult::Bootstrap(_) => {
                            if step.last { for t in boot_q.drain(..) { let _ = t.send(Ok(())); } }
                        }
                        _ => {}
                    }
                }
                SwarmEvent::Behaviour(PxEvent::BlocksLegacy(ev)) => {
                    if matches!(&ev, request_response::Event::Message { .. }) {
                        last_rx_ms = Some(unix_millis());
                    }
                    on_rr_event(
                        Lane::Legacy, ev, &mut swarm, &st, &connected_addrs,
                        &mut push_q, &mut fetch_q, &mut fetch_size_q, &mut fetch_part_q,
                        &block_reads_tx,
                    );
                }
                SwarmEvent::Behaviour(PxEvent::BlocksCtl(ev)) => {
                    if matches!(&ev, request_response::Event::Message { .. }) {
                        last_rx_ms = Some(unix_millis());
                    }
                    on_rr_event(
                        Lane::Ctl, ev, &mut swarm, &st, &connected_addrs,
                        &mut push_q, &mut fetch_q, &mut fetch_size_q, &mut fetch_part_q,
                        &block_reads_tx,
                    );
                }
                SwarmEvent::Behaviour(PxEvent::BlocksCkpt(ev)) => {
                    if matches!(&ev, request_response::Event::Message { .. }) {
                        last_rx_ms = Some(unix_millis());
                    }
                    on_rr_event(
                        Lane::Ckpt, ev, &mut swarm, &st, &connected_addrs,
                        &mut push_q, &mut fetch_q, &mut fetch_size_q, &mut fetch_part_q,
                        &block_reads_tx,
                    );
                }
                SwarmEvent::Behaviour(PxEvent::Owners(ev)) => {
                    let (idx, inner) = OwnerBank::split_event(ev);
                    if matches!(&inner, request_response::Event::Message { .. }) {
                        last_rx_ms = Some(unix_millis());
                    }
                    on_rr_event(
                        Lane::Owner(idx), inner, &mut swarm, &st, &connected_addrs,
                        &mut push_q, &mut fetch_q, &mut fetch_size_q, &mut fetch_part_q,
                        &block_reads_tx,
                    );
                }
                _ => {}
            }
        }
    }
}

type ReqKey = (Lane, request_response::OutboundRequestId);

fn on_rr_event(
    lane: Lane,
    ev: request_response::Event<BlockRequest, BlockResponse>,
    swarm: &mut libp2p::Swarm<Px>,
    st: &store::Store,
    connected_addrs: &HashMap<PeerId, HashMap<ConnectionId, (String, bool)>>,
    push_q: &mut HashMap<ReqKey, PushWait>,
    fetch_q: &mut HashMap<ReqKey, oneshot::Sender<Result<Vec<u8>, String>>>,
    fetch_size_q: &mut HashMap<ReqKey, (String, PeerId, oneshot::Sender<Result<Vec<u8>, String>>)>,
    fetch_part_q: &mut HashMap<ReqKey, (std::sync::Arc<std::sync::Mutex<FetchStripe>>, usize)>,
    block_reads_tx: &mpsc::UnboundedSender<(
        Lane,
        PeerId,
        request_response::ResponseChannel<BlockResponse>,
        BlockResponse,
    )>,
) {
    match ev {
        request_response::Event::Message { message, peer, .. } => match message {
            request_response::Message::Request { request, channel, .. } => {
                // Serve OFF the swarm loop. Reading and CBOR-encoding a
                // multi-MB block inline stalls every other libp2p protocol.
                let st = st.clone();
                let done = block_reads_tx.clone();
                tokio::task::spawn_blocking(move || {
                    let resp = serve_block_request(&st, request);
                    // Pace outbound block payloads (fetch responses) on
                    // the blocking thread, never on the swarm loop.
                    if let BlockResponse::Data(d) = &resp {
                        let pace = pace_reserve(d.len());
                        if !pace.is_zero() {
                            std::thread::sleep(pace);
                        }
                    }
                    let _ = done.send((lane, peer, channel, resp));
                });
            }
            request_response::Message::Response { request_id, response } => {
                let key = (lane, request_id);
                if let Some(wait) = push_q.remove(&key) {
                    let outcome = match response {
                        BlockResponse::Accepted => Ok(()),
                        BlockResponse::Error(e) => Err(e),
                        other => Err(format!("unexpected push reply: {other:?}")),
                    };
                    match wait {
                        PushWait::Single(tx) => {
                            let _ = tx.send(outcome);
                        }
                        PushWait::Stripe(acc) => {
                            let mut job = acc.lock().expect("stripe");
                            if let Err(e) = outcome {
                                job.err = Some(e);
                            }
                            job.left = job.left.saturating_sub(1);
                            if job.left == 0 {
                                if let Some(tx) = job.resp.take() {
                                    let _ = tx.send(match job.err.take() {
                                        Some(e) => Err(e),
                                        None => Ok(()),
                                    });
                                }
                            }
                        }
                    }
                } else if let Some((cid, peer, resp)) = fetch_size_q.remove(&key) {
                    match response {
                        BlockResponse::Size(n) => {
                            let conns = connected_addrs.get(&peer).map(|m| m.len()).unwrap_or(1);
                            let spans = stripe_for_lane(lane, n, conns);
                            if spans.len() <= 1 {
                                let id = send_on_lane(
                                    swarm,
                                    lane,
                                    &peer,
                                    BlockRequest {
                                        cid,
                                        range: None,
                                        size_only: false,
                                        push: None,
                                        total: None,
                                    },
                                );
                                fetch_q.insert((lane, id), resp);
                            } else {
                                let acc = std::sync::Arc::new(std::sync::Mutex::new(FetchStripe {
                                    parts: vec![None; spans.len()],
                                    left: spans.len(),
                                    resp: Some(resp),
                                }));
                                for (i, (lo, hi)) in spans.into_iter().enumerate() {
                                    let id = send_on_lane(
                                        swarm,
                                        lane,
                                        &peer,
                                        BlockRequest {
                                            cid: cid.clone(),
                                            range: Some((lo, hi)),
                                            size_only: false,
                                            push: None,
                                            total: None,
                                        },
                                    );
                                    fetch_part_q.insert((lane, id), (acc.clone(), i));
                                }
                            }
                        }
                        other => {
                            let _ = resp.send(Err(format!("size probe failed: {other:?}")));
                        }
                    }
                } else if let Some((acc, idx)) = fetch_part_q.remove(&key) {
                    match response {
                        BlockResponse::Data(d) => {
                            let mut job = acc.lock().expect("fetch stripe");
                            job.parts[idx] = Some(d);
                            job.left = job.left.saturating_sub(1);
                            if job.left == 0 {
                                if let Some(tx) = job.resp.take() {
                                    if job.parts.iter().all(|p| p.is_some()) {
                                        let mut out = Vec::new();
                                        for part in job.parts.drain(..) {
                                            out.extend(part.unwrap());
                                        }
                                        let _ = tx.send(Ok(out));
                                    } else {
                                        let _ = tx.send(Err("striped fetch missing a part".into()));
                                    }
                                }
                            }
                        }
                        other => {
                            let mut job = acc.lock().expect("fetch stripe");
                            job.left = job.left.saturating_sub(1);
                            if let Some(tx) = job.resp.take() {
                                let _ = tx.send(Err(format!("striped fetch part failed: {other:?}")));
                            }
                        }
                    }
                } else if let Some(tx) = fetch_q.remove(&key) {
                    let _ = tx.send(match response {
                        BlockResponse::Data(d) => Ok(d),
                        BlockResponse::Size(n) => Ok(n.to_string().into_bytes()),
                        BlockResponse::NotFound => Err("not found".into()),
                        BlockResponse::Error(e) => Err(e),
                        BlockResponse::Accepted => {
                            Err("peer answered a fetch with a push ack".into())
                        }
                    });
                }
            }
        },
        request_response::Event::OutboundFailure { request_id, error, .. } => {
            let key = (lane, request_id);
            if let Some(wait) = push_q.remove(&key) {
                match wait {
                    PushWait::Single(tx) => {
                        let _ = tx.send(Err(error.to_string()));
                    }
                    PushWait::Stripe(acc) => {
                        let mut job = acc.lock().expect("stripe");
                        job.err = Some(error.to_string());
                        job.left = job.left.saturating_sub(1);
                        if job.left == 0 {
                            if let Some(tx) = job.resp.take() {
                                let _ = tx.send(Err(
                                    job.err.clone().unwrap_or_else(|| error.to_string())
                                ));
                            }
                        }
                    }
                }
            }
            if let Some(tx) = fetch_q.remove(&key) {
                let _ = tx.send(Err(error.to_string()));
            }
            if let Some((_, _, resp)) = fetch_size_q.remove(&key) {
                let _ = resp.send(Err(error.to_string()));
            }
            if let Some((acc, _)) = fetch_part_q.remove(&key) {
                let mut job = acc.lock().expect("fetch stripe");
                if let Some(tx) = job.resp.take() {
                    let _ = tx.send(Err(error.to_string()));
                }
            }
        }
        _ => {}
    }
}

fn serve_block_request(st: &store::Store, request: BlockRequest) -> BlockResponse {
    if let Some(bytes) = request.push {
        if let (Some((lo, hi)), Some(total)) = (request.range, request.total) {
            return match st.put_range(&request.cid, total, lo, hi, &bytes) {
                Ok(_) => BlockResponse::Accepted,
                Err(error) => BlockResponse::Error(error.to_string()),
            };
        }
        return match st.put(&bytes) {
            Ok(stored) if stored == request.cid => BlockResponse::Accepted,
            Ok(stored) => BlockResponse::Error(format!(
                "push cid mismatch: claimed {}, hashed {}",
                request.cid, stored
            )),
            Err(error) => BlockResponse::Error(error.to_string()),
        };
    }
    if request.size_only {
        return match st.len(&request.cid) {
            Ok(size) => BlockResponse::Size(size),
            Err(_) => BlockResponse::NotFound,
        };
    }
    if let Some((lo, hi)) = request.range {
        return match st.get_range(&request.cid, lo, hi) {
            Ok(data) => BlockResponse::Data(data),
            Err(error) => BlockResponse::Error(error.to_string()),
        };
    }
    match st.get(&request.cid) {
        Ok(data) if data.len() as u64 > MAX_BLOCK_RESPONSE => BlockResponse::Error(format!(
            "block {} bytes exceeds {} cap; fetch by range",
            data.len(),
            MAX_BLOCK_RESPONSE
        )),
        Ok(data) => BlockResponse::Data(data),
        Err(_) => BlockResponse::NotFound,
    }
}

fn record_key(cid: &str) -> Result<kad::RecordKey> {
    let hexd = cid.split_once(':').map(|(_, h)| h).unwrap_or(cid);
    Ok(kad::RecordKey::new(&hex::decode(hexd)?))
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    fn peer(seed: u8) -> PeerId {
        identity::Keypair::ed25519_from_bytes([seed; 32]).unwrap().public().to_peer_id()
    }

    fn conns(ids: &[usize]) -> HashMap<ConnectionId, (String, bool)> {
        ids.iter()
            .map(|id| {
                (
                    ConnectionId::new_unchecked(*id),
                    (format!("/ip4/10.0.0.1/udp/{id}/quic-v1"), true),
                )
            })
            .collect()
    }

    #[test]
    fn a_pool_within_the_cap_is_left_alone() {
        // Several connections per peer are wanted: they are parallel
        // congestion-control flows, which is what the WAN leg needs.
        let them = peer(2);
        let mut map = HashMap::new();
        map.insert(them, conns(&[1, 2, 3, 4]));
        assert!(connections_over_cap(&map, &them, 4).is_none());
    }

    #[test]
    fn excess_connections_are_shed_newest_first() {
        // The established ones carry proven throughput and possibly in-flight
        // transfers; the excess dial is the redundant one.
        let them = peer(2);
        let mut map = HashMap::new();
        map.insert(them, conns(&[1, 2, 3, 4, 5, 6, 7]));

        let closed = connections_over_cap(&map, &them, 4).unwrap();

        assert_eq!(
            closed,
            vec![
                ConnectionId::new_unchecked(5),
                ConnectionId::new_unchecked(6),
                ConnectionId::new_unchecked(7),
            ]
        );
    }

    #[test]
    fn a_cap_of_one_still_leaves_one() {
        let them = peer(2);
        let mut map = HashMap::new();
        map.insert(them, conns(&[3, 9]));

        let closed = connections_over_cap(&map, &them, 1).unwrap();

        assert_eq!(closed, vec![ConnectionId::new_unchecked(9)]);
    }

    #[test]
    fn a_zero_cap_is_treated_as_one_so_peers_stay_reachable() {
        let them = peer(2);
        let mut map = HashMap::new();
        map.insert(them, conns(&[4, 5]));

        let closed = connections_over_cap(&map, &them, 0).unwrap();

        assert_eq!(closed.len(), 1);
    }

    #[test]
    fn an_unknown_peer_has_nothing_to_close() {
        let map = HashMap::new();
        assert!(connections_over_cap(&map, &peer(5), 4).is_none());
    }

    #[test]
    fn trainers_do_not_listen_by_default() {
        assert!(!trainer_should_listen("trainer", None));
        assert!(!trainer_should_listen("participant", None));
        assert!(!trainer_should_listen("", None));
        assert!(trainer_should_listen("syncer", None));
        assert!(trainer_should_listen("SYNCER", None));
        assert!(!trainer_should_listen("syncer", Some("0")));
        assert!(trainer_should_listen("trainer", Some("1")));
    }

    #[test]
    fn quic_is_off_unless_explicitly_enabled() {
        assert!(!quic_listen_enabled(None));
        assert!(!quic_listen_enabled(Some("0")));
        assert!(!quic_listen_enabled(Some("true")));
        assert!(quic_listen_enabled(Some("1")));
    }

    #[test]
    fn stripe_spans_stay_single_on_one_flow() {
        assert_eq!(lanes::stripe_spans(64 * 1024 * 1024, 1), vec![(0, 64 * 1024 * 1024 - 1)]);
        assert_eq!(lanes::stripe_spans(1024, 8), vec![(0, 1023)]);
    }

    #[test]
    fn yamux_window_defaults_to_sixteen_mib() {
        assert_eq!(parse_yamux_window(None), 16 * 1024 * 1024);
        assert_eq!(parse_yamux_window(Some("not-a-number")), 16 * 1024 * 1024);
        assert_eq!(parse_yamux_window(Some("1024")), 16 * 1024 * 1024);
        assert_eq!(parse_yamux_window(Some("33554432")), 32 * 1024 * 1024);
    }

    #[test]
    fn stripe_spans_split_across_flows() {
        let spans = lanes::stripe_spans(16 * 1024 * 1024, 8);
        assert_eq!(spans.len(), 8);
        assert_eq!(spans[0].0, 0);
        assert_eq!(spans.last().unwrap().1, 16 * 1024 * 1024 - 1);
        for w in spans.windows(2) {
            assert_eq!(w[0].1 + 1, w[1].0);
        }
    }

    #[test]
    fn auth_transcript_is_domain_separated() {
        let t = build_auth_transcript(
            "relay_d", 1, "cap", "Contribute", "run", 2, 3, "trainer",
            1000, "collective", 1, 7, &[0u8; 32],
        );
        assert!(t.starts_with(AUTH_DOMAIN));
        assert!(t.contains(&0x1f));
        let other = build_auth_transcript(
            "relay_c", 1, "cap", "Contribute", "run", 2, 3, "trainer",
            1000, "collective", 1, 7, &[0u8; 32],
        );
        assert_ne!(t, other);
    }
}
