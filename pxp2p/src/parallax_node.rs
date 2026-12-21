//! Parallax swarm role. Enabled only by `--parallax-role`. Default px lanes
//! never enter this module.
//!
//! Trust decisions call `pxp2p::parallax_trust` / `parallax_dht`. This file
//! does not reimplement them. Routing inserts go through `gated_add_address`
//! and then `kad.add_address`. Identify, connection, provider, and gossip
//! events never add addresses. Every dial is pinned to a PeerId.

use crate::parallax_api::{self, Api, Cmd, RelayView, Reply, Shared};
use axum::serve;
use futures::StreamExt;
use libp2p::{
    autonat, gossipsub, identify, identity,
    kad::{self, store::MemoryStore, store::RecordStore},
    multiaddr::Protocol,
    noise, ping,
    request_response::{self, OutboundRequestId},
    swarm::{dial_opts::DialOpts, DialError, NetworkBehaviour, SwarmEvent},
    tcp, yamux, Multiaddr, PeerId, StreamProtocol, SwarmBuilder,
};
use pxp2p::parallax_cbor::DynStatus as St;
use pxp2p::parallax_cbor::{
    self as cbor, cid, decode, decode_limited, encode, open_envelope, peer_id, pubkey_from_peer_id,
    pubkey_of_seed, sign, verify, Value,
};
use pxp2p::parallax_dht::{
    validate_gossip_message, validate_provider, DhtValidator, GossipValidation, GossipVerdict,
    Verdict,
};
use pxp2p::parallax_trust::{
    closure_schema_value, compare_head_floor, gated_add_address, validate_control_certificate, validate_control_head,
    validate_crl, validate_lineage_chain, validate_pointer_head_match,
    validate_provisional_bootstrap, validate_record, validate_relay_health,
    validate_relay_set_with_genesis_set, validate_role_certificate, BucketEntry, CertifiedRole,
    ClosureSchemas, ControlAuthority,
    EquivocationTracker, HeadFloor, HeadValidation, LineageChain, PackagePolicy, PeerValidation,
    ValidatedHead, ValidatedRelaySet,
};
use pxp2p::parallax_admission::{self as admission, Decision, GuestBudget, PeerClass, Served};
use pxp2p::parallax_bootstrap::{self as bootstrap, DocCheck, PeerCache, Source};
use pxp2p::parallax_sybil::{scaled_add_address, BucketLimits, GossipParameters, InvalidHistory, RoutePlan};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const PROTO_KAD: &str = "/parallax/kad/1.0.0";
const PROTO_ID: &str = "/parallax/id/1.0.0";
const PROTO_PEER: &str = "/parallax/peer-record/1.0.0";
const PROTO_BOOT: &str = "/parallax/bootstrap/1.0.0";
const PROTO_HEAD: &str = "/parallax/head-fetch/1.0.0";
// [DECISION] B3.1.1 leaves the companion transport unnamed; use an independent
// channel for the crate's protobuf envelope without changing Parallax CBOR.
const PROTO_STOCK: &str = "/libp2p/peer-record/1.0.0";
const PROTO_BLOB: &str = "/parallax/blob/1.0.0";
const BUNDLE_CAP: usize = 1024 * 1024;
const FETCH_CAP: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
struct CborBstr(#[serde(with = "serde_bytes")] Vec<u8>);

#[derive(NetworkBehaviour)]
struct Px {
    // Admission must run before behaviours register established connections.
    // A later denial otherwise leaves ghost request-response connections.
    dial_guard: DialGuard,
    limits: libp2p::connection_limits::Behaviour,
    kad: RelayOnly<kad::Behaviour<MemoryStore>>,
    identify: identify::Behaviour,
    peer_rr: request_response::cbor::Behaviour<CborBstr, CborBstr>,
    stock_rr: request_response::cbor::Behaviour<CborBstr, CborBstr>,
    bootstrap_rr: request_response::cbor::Behaviour<CborBstr, CborBstr>,
    head_rr: request_response::cbor::Behaviour<CborBstr, CborBstr>,
    blob_rr: request_response::cbor::Behaviour<CborBstr, CborBstr>,
    gossip: RelayOnly<gossipsub::Behaviour>,
    ping: ping::Behaviour,
    autonat: libp2p::swarm::behaviour::toggle::Toggle<autonat::Behaviour>,
}

/// What the admission gate shares between the node and its behaviours.
/// With `on` false nothing reads `trusted` and every path is the base one.
struct GateShared {
    on: bool,
    /// Members of the relay set the node currently validates.
    trusted: Mutex<BTreeSet<Vec<u8>>>,
}
impl GateShared {
    fn new(on: bool) -> Arc<Self> {
        Arc::new(Self { on, trusted: Mutex::new(BTreeSet::new()) })
    }
    fn trusts(&self, peer: &PeerId) -> bool {
        self.trusted.lock().expect("gate").contains(&peer.to_bytes())
    }
}

/// Routing and gossip streams are relay-to-relay. With the admission gate on,
/// an inbound connection from a peer outside the validated relay set gets no
/// handler for the wrapped behaviour and the behaviour never learns of that
/// connection. With the gate off this wrapper forwards every call unchanged.
struct RelayOnly<B> {
    inner: B,
    gate: Arc<GateShared>,
    /// Connections withheld from `inner`.
    hidden: BTreeSet<libp2p::swarm::ConnectionId>,
    /// Established connections `inner` knows, per peer.
    shown: HashMap<PeerId, Vec<libp2p::swarm::ConnectionId>>,
}
impl<B> RelayOnly<B> {
    fn new(inner: B, gate: Arc<GateShared>) -> Self {
        Self { inner, gate, hidden: BTreeSet::new(), shown: HashMap::new() }
    }
    fn forget(&mut self, peer: Option<PeerId>, connection: libp2p::swarm::ConnectionId) {
        self.hidden.remove(&connection);
        if let Some(peer) = peer {
            if let Some(rows) = self.shown.get_mut(&peer) {
                rows.retain(|c| *c != connection);
                if rows.is_empty() {
                    self.shown.remove(&peer);
                }
            }
        }
    }
}
impl<B> std::ops::Deref for RelayOnly<B> {
    type Target = B;
    fn deref(&self) -> &B { &self.inner }
}
impl<B> std::ops::DerefMut for RelayOnly<B> {
    fn deref_mut(&mut self) -> &mut B { &mut self.inner }
}
impl<B: NetworkBehaviour> NetworkBehaviour for RelayOnly<B> {
    type ConnectionHandler =
        libp2p::swarm::derive_prelude::Either<libp2p::swarm::THandler<B>, libp2p::swarm::dummy::ConnectionHandler>;
    type ToSwarm = B::ToSwarm;
    fn handle_pending_inbound_connection(
        &mut self,
        connection: libp2p::swarm::ConnectionId,
        local: &Multiaddr,
        remote: &Multiaddr,
    ) -> Result<(), libp2p::swarm::ConnectionDenied> {
        self.inner.handle_pending_inbound_connection(connection, local, remote)
    }
    fn handle_established_inbound_connection(
        &mut self,
        connection: libp2p::swarm::ConnectionId,
        peer: PeerId,
        local: &Multiaddr,
        remote: &Multiaddr,
    ) -> Result<Self::ConnectionHandler, libp2p::swarm::ConnectionDenied> {
        use libp2p::swarm::derive_prelude::Either;
        if self.gate.on && !self.gate.trusts(&peer) {
            self.hidden.insert(connection);
            return Ok(Either::Right(libp2p::swarm::dummy::ConnectionHandler));
        }
        self.inner
            .handle_established_inbound_connection(connection, peer, local, remote)
            .map(Either::Left)
    }
    fn handle_pending_outbound_connection(
        &mut self,
        connection: libp2p::swarm::ConnectionId,
        peer: Option<PeerId>,
        addresses: &[Multiaddr],
        endpoint: libp2p::core::Endpoint,
    ) -> Result<Vec<Multiaddr>, libp2p::swarm::ConnectionDenied> {
        self.inner.handle_pending_outbound_connection(connection, peer, addresses, endpoint)
    }
    fn handle_established_outbound_connection(
        &mut self,
        connection: libp2p::swarm::ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        endpoint: libp2p::core::Endpoint,
        port_use: libp2p::core::transport::PortUse,
    ) -> Result<Self::ConnectionHandler, libp2p::swarm::ConnectionDenied> {
        // Every outbound dial already passed the dial guard.
        self.inner
            .handle_established_outbound_connection(connection, peer, addr, endpoint, port_use)
            .map(libp2p::swarm::derive_prelude::Either::Left)
    }
    fn on_swarm_event(&mut self, event: libp2p::swarm::FromSwarm) {
        use libp2p::swarm::FromSwarm;
        if !self.gate.on {
            return self.inner.on_swarm_event(event);
        }
        match event {
            FromSwarm::ConnectionEstablished(e) => {
                if self.hidden.contains(&e.connection_id) {
                    return;
                }
                let rows = self.shown.entry(e.peer_id).or_default();
                let other_established = rows.len();
                rows.push(e.connection_id);
                self.inner.on_swarm_event(FromSwarm::ConnectionEstablished(
                    libp2p::swarm::behaviour::ConnectionEstablished { other_established, ..e },
                ));
            }
            FromSwarm::ConnectionClosed(e) => {
                if self.hidden.remove(&e.connection_id) {
                    return;
                }
                self.forget(Some(e.peer_id), e.connection_id);
                let remaining_established = self.shown.get(&e.peer_id).map_or(0, Vec::len);
                self.inner.on_swarm_event(FromSwarm::ConnectionClosed(
                    libp2p::swarm::ConnectionClosed { remaining_established, ..e },
                ));
            }
            FromSwarm::AddressChange(e) => {
                if !self.hidden.contains(&e.connection_id) {
                    self.inner.on_swarm_event(FromSwarm::AddressChange(e));
                }
            }
            FromSwarm::ListenFailure(e) => {
                // A later behaviour denied the connection: it was never established.
                self.hidden.remove(&e.connection_id);
                self.inner.on_swarm_event(FromSwarm::ListenFailure(e));
            }
            other => self.inner.on_swarm_event(other),
        }
    }
    fn on_connection_handler_event(
        &mut self,
        peer: PeerId,
        connection: libp2p::swarm::ConnectionId,
        event: libp2p::swarm::THandlerOutEvent<Self>,
    ) {
        match event {
            libp2p::swarm::derive_prelude::Either::Left(event) => {
                self.inner.on_connection_handler_event(peer, connection, event)
            }
            libp2p::swarm::derive_prelude::Either::Right(never) => match never {},
        }
    }
    fn poll(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<libp2p::swarm::ToSwarm<Self::ToSwarm, libp2p::swarm::THandlerInEvent<Self>>> {
        use libp2p::swarm::{derive_prelude::Either, NotifyHandler, ToSwarm};
        loop {
            let event = match self.inner.poll(cx) {
                std::task::Poll::Ready(event) => event,
                std::task::Poll::Pending => return std::task::Poll::Pending,
            };
            if !self.gate.on {
                return std::task::Poll::Ready(event.map_in(Either::Left));
            }
            // A message for "any" connection of a peer must reach one that
            // carries this behaviour's handler, never a withheld one.
            let event = match event {
                ToSwarm::NotifyHandler { peer_id, handler: NotifyHandler::Any, event } => {
                    match self.shown.get(&peer_id).and_then(|rows| rows.first()) {
                        Some(connection) => ToSwarm::NotifyHandler {
                            peer_id,
                            handler: NotifyHandler::One(*connection),
                            event,
                        },
                        None => continue,
                    }
                }
                ToSwarm::NotifyHandler { handler: NotifyHandler::One(connection), .. }
                    if self.hidden.contains(&connection) => continue,
                other => other,
            };
            return std::task::Poll::Ready(event.map_in(Either::Left));
        }
    }
}

/// B4.3: every application and behaviour-generated outbound dial passes here.
/// No implicit connected-peer AutoNAT trust and no unsigned endpoint extension.
struct DialGuard {
    server: bool,
    root: [u8; 32],
    capacity: String,
    world: Option<World>,
    bootstrap: Option<(PeerId, Multiaddr)>,
    head_candidate: Option<(World, BTreeSet<Vec<u8>>)>,
    /// `--recontact-relays` only: the contact targets of a live participant whose held head has
    /// no relay peer record that is still valid. Empty at every other time.
    recontact: Vec<(PeerId, Multiaddr)>,
}
fn bare_addr(addr: &Multiaddr) -> Multiaddr {
    addr.iter()
        .filter(|p| !matches!(p, Protocol::P2p(_)))
        .collect()
}
impl DialGuard {
    fn authorized(
        &self,
        peer: Option<PeerId>,
        addresses: &[Multiaddr],
    ) -> cbor::Result<Vec<Multiaddr>> {
        let pid = peer.ok_or(St::CERT_INVALID)?;
        if let Some((bootstrap, addr)) = &self.bootstrap {
            if pid == *bootstrap {
                if addresses.iter().any(|a| bare_addr(a) != bare_addr(addr)) {
                    return Err(St::CERT_INVALID);
                }
                return Ok(vec![addr.clone()]);
            }
        }
        let pinned: Vec<Multiaddr> = self
            .recontact
            .iter()
            .filter(|(peer, _)| *peer == pid)
            .map(|(_, addr)| addr.clone())
            .collect();
        if !pinned.is_empty() {
            // The peer id is pinned by the start's bootstrap or by the control-signed relay set
            // of the held head; the transport handshake proves it. Nothing a peer answers on
            // this connection is trusted before the full adoption checks.
            if addresses
                .iter()
                .any(|a| !pinned.iter().any(|b| bare_addr(a) == bare_addr(b)))
            {
                return Err(St::CERT_INVALID);
            }
            return Ok(pinned);
        }
        let w = self
            .head_candidate
            .as_ref()
            .filter(|(_, peers)| peers.contains(&pid.to_bytes()))
            .map(|(w, _)| w)
            .or(self.world.as_ref())
            .ok_or(St::CERT_INVALID)?;
        let trust = build_trust(w, &self.root, now_ms())?;
        let hs = pid.to_bytes();
        if !trust.set.contains(&hs) {
            return Err(St::NOT_IN_RELAY_SET);
        }
        let env = w.peer_records.get(&hs).ok_or(St::CERT_INVALID)?;
        let pv = peer_validation(&hs, &trust, now_ms(), &self.capacity, &w.package, w);
        let peer = validate_record(env, &pv)?;
        let allowed: Vec<Multiaddr> = peer
            .public_multiaddrs()?
            .into_iter()
            .map(Multiaddr::try_from)
            .collect::<Result<_, _>>()
            .map_err(|_| St::RECORD_REJECTED)?;
        if allowed.is_empty()
            || addresses.iter().any(|a| {
                !allowed.iter().any(|b| bare_addr(a) == bare_addr(b))
                    || a.iter()
                        .any(|p| matches!(p, Protocol::P2p(other) if other != pid))
            })
        {
            return Err(St::CERT_INVALID);
        }
        Ok(allowed)
    }
}
impl NetworkBehaviour for DialGuard {
    type ConnectionHandler = libp2p::swarm::dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;
    fn handle_pending_inbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        _: &Multiaddr,
        _: &Multiaddr,
    ) -> Result<(), libp2p::swarm::ConnectionDenied> {
        if !self.server {
            return Err(libp2p::swarm::ConnectionDenied::new(std::io::Error::other(
                St::ROLE_DENIED.to_string(),
            )));
        }
        Ok(())
    }
    fn handle_established_inbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        _: PeerId,
        _: &Multiaddr,
        _: &Multiaddr,
    ) -> Result<Self::ConnectionHandler, libp2p::swarm::ConnectionDenied> {
        if !self.server {
            return Err(libp2p::swarm::ConnectionDenied::new(std::io::Error::other(
                St::ROLE_DENIED.to_string(),
            )));
        }
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }
    fn handle_pending_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        peer: Option<PeerId>,
        addresses: &[Multiaddr],
        _: libp2p::core::Endpoint,
    ) -> Result<Vec<Multiaddr>, libp2p::swarm::ConnectionDenied> {
        self.authorized(peer, addresses)
            .map_err(|s| libp2p::swarm::ConnectionDenied::new(std::io::Error::other(s.to_string())))
    }
    fn handle_established_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        _: libp2p::core::Endpoint,
        _: libp2p::core::transport::PortUse,
    ) -> Result<Self::ConnectionHandler, libp2p::swarm::ConnectionDenied> {
        self.authorized(Some(peer), &[addr.clone()]).map_err(|s| {
            libp2p::swarm::ConnectionDenied::new(std::io::Error::other(s.to_string()))
        })?;
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }
    fn on_swarm_event(&mut self, _: libp2p::swarm::FromSwarm) {}
    fn on_connection_handler_event(
        &mut self,
        _: PeerId,
        _: libp2p::swarm::ConnectionId,
        event: std::convert::Infallible,
    ) {
        match event {}
    }
    fn poll(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<libp2p::swarm::ToSwarm<Self::ToSwarm, std::convert::Infallible>> {
        std::task::Poll::Pending
    }
}

/// B3.12: call the owning Python schemas, using the shared Python codec.
/// [DECISION] PARALLAX_SCHEMA_PYTHON selects the installed mesh interpreter;
/// python3 on runtime PATH is the default. Optional PARALLAX_SCHEMA_PYTHONPATH
/// is the only injected import path. Missing/broken adapters fail closed at startup.
struct Stage1Schemas {
    keys: BTreeMap<String, String>,
    root: [u8; 32],
    run_object: String,
    control_key: String,
    control_keys: BTreeMap<String, String>,
    route_spec: Option<String>,
    head_cid: Vec<u8>,
    source_cid: Option<Vec<u8>>,
    source_rows: Option<String>,
    checkpoint_parts: Option<String>,
    current_roots: BTreeMap<String, Vec<u8>>,
    historical_roots: BTreeMap<String, BTreeSet<Vec<u8>>>,
    historical_context: String,
    allow_adapter: bool,
    participant_fetch: bool,
    scope: PathBuf,
}
/// The complete original context bytes, shared across their owning records.
/// Pointer equality is only an immutable-byte shortcut; distinct allocations
/// retain the exact original string equality and ordering.
#[derive(Clone, Debug)]
struct SchemaContext(Arc<SchemaContextData>);
#[derive(Debug)]
struct SchemaContextData {
    text: String,
    head_cid: Vec<u8>,
}
impl SchemaContext {
    fn new(text: String, head_cid: Vec<u8>) -> Self {
        Self(Arc::new(SchemaContextData { text, head_cid }))
    }
}
impl std::ops::Deref for SchemaContext {
    type Target = str;
    fn deref(&self) -> &str { &self.0.text }
}
impl Ord for SchemaContext {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if Arc::ptr_eq(&self.0, &other.0) { std::cmp::Ordering::Equal }
        else { self.0.text.cmp(&other.0.text) }
    }
}
impl PartialOrd for SchemaContext {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for SchemaContext {
    fn eq(&self, other: &Self) -> bool { self.cmp(other).is_eq() }
}
impl Eq for SchemaContext {}
type SchemaKey = (PathBuf, [u8; 32], SchemaContext, String, Vec<u8>);
type SchemaCache = BTreeSet<SchemaKey>;
#[cfg(test)]
thread_local! { static SCHEMA_CONTEXT_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

struct PreparedSchema<'a> {
    record: &'a str,
    value: &'a Value,
    raw: Vec<u8>,
    key: SchemaKey,
}
/// How long one exchange with the Python schema adapter may stay unanswered: the start-up
/// self-check, one record, or one batch (the wait for the single worker included).
///
/// The adapter alone decides whether bytes are valid. This bound decides nothing about them: it
/// only ends an exchange with a worker that does not answer. It used to be three seconds of wall
/// clock, which a busy host exceeds while it is still starting the interpreter, so a correct
/// closure was refused and the process left with RETRY_UNAVAILABLE. It is local to this process
/// (`--schema-deadline-ms`), never a protocol value, and its expiry stays RETRY_UNAVAILABLE,
/// with one `schema_adapter_deadline` line that names the stage.
static SCHEMA_DEADLINE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(SCHEMA_DEADLINE_DEFAULT_MS);
const SCHEMA_DEADLINE_DEFAULT_MS: u64 = 300_000;

fn schema_deadline() -> Duration {
    Duration::from_millis(SCHEMA_DEADLINE_MS.load(std::sync::atomic::Ordering::Relaxed))
}

/// The one line that tells a liveness expiry apart from a refusal by the adapter.
fn schema_deadline_expired(stage: &str, started: Instant) -> St {
    eprintln!("{}", json!({"event":"schema_adapter_deadline", "stage":stage,
        "deadline_ms":schema_deadline().as_millis() as u64, "elapsed_ms":started.elapsed().as_millis() as u64,
        "status":St::RETRY_UNAVAILABLE.to_string()}));
    St::RETRY_UNAVAILABLE
}

fn schema_flight(page_worker: bool) -> &'static Mutex<()> {
    static FLIGHTS: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];
    &FLIGHTS[usize::from(page_worker)]
}

fn schema_cache() -> &'static Mutex<SchemaCache> {
    static CACHE: OnceLock<Mutex<SchemaCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn schema_source_cut<V: AsRef<[u8]>>(blobs: &BTreeMap<Vec<u8>, V>, head: &Value)
    -> cbor::Result<Option<(Vec<u8>, Vec<u8>)>> {
    let hb_cid = head.get("head_bundle_cid")?.bytes()?;
    let Some(hb) = blobs.get(hb_cid) else { return Ok(None); };
    let hb = hb.as_ref();
    if cid(hb) != hb_cid { return Err(St::RECORD_REJECTED); }
    let hb = decode(hb)?;
    let source_cid = hb.get("snapshot_cid")?.bytes()?.to_vec();
    let Some(raw) = blobs.get(&source_cid) else { return Ok(None); };
    let raw = raw.as_ref();
    if cid(raw) != source_cid { return Err(St::RECORD_REJECTED); }
    Ok(Some((source_cid, raw.to_vec())))
}

// Only metadata fragments explicitly named by this head can cross the schema
// bridge. The owning reader replays the checkpoint locator and T25 projection.
fn checkpoint_context<V: AsRef<[u8]>>(blobs: &BTreeMap<Vec<u8>, V>, head: &Value, run: &Value)
    -> cbor::Result<Option<String>> {
    if !run.has("native_faa_paging") || run.get("native_faa_paging")?.get("v")?.uint()? != 5 {
        return Ok(None);
    }
    let fetch = |id: &[u8]| {
        let raw = blobs.get(id).ok_or(St::RECORD_REJECTED)?.as_ref();
        if cid(raw) != id { return Err(St::RECORD_REJECTED); }
        Ok(raw)
    };
    let bundle = decode(fetch(head.get("head_bundle_cid")?.bytes()?)?)?;
    let vector = decode(fetch(bundle.get("dependency_vector_cid")?.bytes()?)?)?;
    let mut parts = Vec::new();
    let mut total = 0;
    for entry in vector.array()? {
        if entry.get("record")?.text()? == "native-checkpoint-metadata-part" {
            let raw = fetch(entry.get("cid")?.bytes()?)?;
            if raw.is_empty() || raw.len() > 512 << 10 { return Err(St::REFUSED_LIMIT); }
            total += raw.len();
            if total > 12 << 20 { return Err(St::REFUSED_LIMIT); }
            parts.push(Value::Bytes(raw.to_vec()));
        }
    }
    if parts.is_empty() { return Ok(None); }
    Ok(Some(hex::encode(cbor::encode_limited(&Value::Array(parts), 12 << 20)?)))
}

fn needs_checkpoint_context(record: &str) -> bool {
    matches!(record, "snapshot" | "snapshot-row" | "native-training-record" | "native-checkpoint-metadata-part")
}

fn schema_needs_source(record: &str) -> bool {
    // The owning typed validators need the exact authenticated snapshot even
    // when warm filtering or a bounded split leaves only one FAA descriptor.
    record == "snapshot-row" || record.ends_with("_snapshot_cid")
        || matches!(record, "native-training-record" | "native-checkpoint-metadata-part" | "head-record" | "evl-frame" | "consumed-vector" | "faa-full-state"
            | "productive-work-evidence" | "cpu-faa-work-cert" | "cpu-faa-signed-work"
            | "faa-packet" | "productive-mask" | "faa-packet-data"
            | "cpu-faa-pending-keys" | "cpu-faa-admission-keys" | "faa-accepted-set" | "faa-t25-retention" | "native-faa-initial-proposal"
            | "native-faa-round-proposal" | "native-faa-round-cohort"
            | "native-faa-state-index-v1" | "native-faa-pending-keys" | "native-faa-work-page"
            | "native-faa-packet-pages" | "native-faa-update-inputs" | "native-faa-grant" | "native-faa-terminal"
            | "ready-record" | "trunk-contribution")
}

fn schema_roots(head: &Value, head_env: &[u8], pointer: Option<&[u8]>)
    -> cbor::Result<BTreeMap<String, Vec<u8>>> {
    let mut roots = BTreeMap::new();
    for (field, record) in [("run_object_cid", "run-object"), ("policy_cid", "policy-copy"),
        ("relay_set_cid", "relay-set"), ("voter_list_cid", "voter-list"),
        ("crl_cid", "crl"), ("head_bundle_cid", "head-bundle")] {
        roots.insert(record.into(), head.get(field)?.bytes()?.to_vec());
    }
    roots.insert("control-head".into(), cid(head_env));
    if let Some(pointer) = pointer { roots.insert("head-pointer".into(), cid(pointer)); }
    Ok(roots)
}

fn schema_history<V: AsRef<[u8]>>(blobs: &BTreeMap<Vec<u8>, V>, successions: &[Vec<u8>],
    certs: &[Vec<u8>], root: &[u8; 32], run: &Value)
    -> cbor::Result<(BTreeMap<String, BTreeSet<Vec<u8>>>, String)> {
    let mut roots: BTreeMap<String, BTreeSet<Vec<u8>>> = BTreeMap::new();
    let mut contexts = Vec::new();
    // Inventory order and persisted certificate order can differ after restart.
    let mut certs = certs.to_vec();
    certs.sort();
    certs.dedup();
    for raw in successions {
        let succession = verify("lineage-succession", raw, |_| Some(*root))?;
        let s = &succession.body;
        for field in ["run_genesis_id", "run_id"] {
            if s.get(field)? != run.get(field)? { return Err(St::RECORD_REJECTED); }
        }
        let Some(head_raw) = blobs.get(s.get("predecessor_head_cid")?.bytes()?) else { continue; };
        let head_raw = head_raw.as_ref();
        if cid(head_raw) != s.get("predecessor_head_cid")?.bytes()? { return Err(St::RECORD_REJECTED); }
        let mut predecessor = None;
        for cert_raw in &certs {
            let key = control_pubkey(cert_raw, root)?;
            if open_body(cert_raw)?.get("lineage_id")? != s.get("predecessor_lineage_id")? { continue; }
            if let Ok(head) = verify("control-head", head_raw, |_| Some(key)) {
                predecessor = Some((head, cert_raw));
                break;
            }
        }
        let (head, cert_raw) = predecessor.ok_or(St::CERT_INVALID)?;
        for field in ["run_genesis_id", "run_id"] {
            if head.body.get(field)? != run.get(field)? { return Err(St::RECORD_REJECTED); }
        }
        if head.body.get("lineage_id")? != s.get("predecessor_lineage_id")?
            || head.body.get("seq")? != s.get("predecessor_final_seq")?
            || cbor::sha256(&head.body_bytes).as_slice() != s.get("predecessor_head_digest")?.bytes()? {
            return Err(St::RECORD_REJECTED);
        }
        for (record, cid) in schema_roots(&head.body, head_raw, None)? {
            roots.entry(record).or_default().insert(cid);
        }
        contexts.push(cbor::map(&[("head", Value::Bytes(head_raw.to_vec())),
            ("succession", Value::Bytes(raw.clone())), ("control_cert", Value::Bytes(cert_raw.clone()))]));
    }
    Ok((roots, hex::encode(encode(&Value::Array(contexts))?)))
}

/// Sealed `relay_tier_policy.genesis_relays_ordinary` in the signed RunObject (absent: false).
fn genesis_relays_ordinary(run: &Value) -> bool {
    run.get("relay_tier_policy").and_then(|p| p.get("genesis_relays_ordinary"))
        .and_then(|v| v.boolean()).unwrap_or(false)
}

fn operator_subject(cert: &[u8], root: &[u8; 32]) -> Option<Vec<u8>> {
    let doc = verify("operator-cert", cert, |_| Some(*root)).ok()?;
    doc.body.get("subject_pubkey").and_then(|v| v.bytes()).ok().map(|pk| pk.to_vec())
}

/// Add to the schema key table the node key of every RELAY role certificate that one of the given
/// root-certified operator keys signed. Used only under `genesis_relays_ordinary`: a relay sealed at
/// genesis leaves its initial session request (signed with its node key) in every later head's
/// closure; after its retirement no chain of the head's relay set resolves that key, while its role
/// certificate is still a closure member. This resolves signatures of certified relay keys only;
/// what a member may say is checked by its own schema as before. `run_id` is the run's own id
/// from its signed run object.
fn add_certified_relay_keys<'a>(keys: &mut BTreeMap<String, String>, operators: &BTreeSet<Vec<u8>>,
    role_certs: impl Iterator<Item = &'a [u8]>, run_id: &str) {
    for bytes in role_certs {
        let Ok(env) = open_envelope(bytes) else { continue };
        let Ok(signer) = env.get("signer_key_id").and_then(|v| v.bytes()) else { continue };
        let issuer = operators.iter().filter_map(|pk| <[u8; 32]>::try_from(pk.as_slice()).ok())
            .find(|pk| cbor::kid(pk).as_slice() == signer);
        let Some(issuer) = issuer else { continue };
        let Ok(role) = verify("role-cert", bytes, |_| Some(issuer)) else { continue };
        if role.body.get("role").and_then(|v| v.text()).ok() != Some("relay") {
            continue;
        }
        // The certificate is for THIS run (or for every run, "*"), as validate_role_certificate
        // requires of a live relay: a certificate the same operator signed for another run
        // resolves nothing here.
        let cert_run = role.body.get("run_id").and_then(|v| v.text()).ok();
        if cert_run != Some("*") && (run_id.is_empty() || cert_run != Some(run_id)) {
            continue;
        }
        // A well-formed validity window of at most the 30 days a role certificate may live
        // (check_lifetime's bound). The window is NOT compared with the present: this table
        // resolves the signature a genesis relay left in the closure when it was live, and the
        // head must still verify after that relay's certificate has run out.
        let window = (role.body.get("not_before_unix_ms").and_then(|v| v.uint()),
            role.body.get("not_after_unix_ms").and_then(|v| v.uint()));
        let (Ok(start), Ok(stop)) = window else { continue };
        if stop <= start || stop - start > 30 * 86_400_000 {
            continue;
        }
        if let Ok(pk) = role.body.get("subject_pubkey").and_then(|v| v.bytes()) {
            if let Ok(pk) = <[u8; 32]>::try_from(pk) {
                keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
            }
        }
    }
}

impl Stage1Schemas {
    fn new(w: &World, root: &[u8; 32], volume: &Path) -> cbor::Result<Self> {
        let mut keys = BTreeMap::new();
        keys.insert(hex::encode(cbor::kid(root)), hex::encode(root));
        let control = control_pubkey(&w.control_cert, root)?;
        for cert in &w.historical_certs {
            let key = control_pubkey(cert, root)?;
            keys.insert(hex::encode(cbor::kid(&key)), hex::encode(key));
        }

        keys.insert(hex::encode(cbor::kid(&control)), hex::encode(control));
        let head = open_body(&w.head)?;
        let run_raw = w.blobs.get(head.get("run_object_cid")?.bytes()?)
            .ok_or(St::RECORD_REJECTED)?;
        let run = verify("run-object", run_raw, |_| Some(control))?;
        let mut control_keys = BTreeMap::new();
        for cert in std::iter::once(&w.control_cert).chain(w.historical_certs.iter()) {
            if open_body(cert)?.get("lineage_id")?.text()? == run.body.get("lineage_id")?.text()? {
                let key = control_pubkey(cert, root)?;
                control_keys.insert(hex::encode(cbor::kid(&key)), hex::encode(key));
            }
        }
        let source_cut = schema_source_cut(&w.blobs, &head)?;
        let route_spec = if run.body.get("v")?.uint()? == 2 {
            let raw = w.blobs.get(run.body.get("route_map_cid")?.bytes()?).ok_or(St::RECORD_REJECTED)?;
            if cid(raw) != run.body.get("route_map_cid")?.bytes()? { return Err(St::RECORD_REJECTED); }
            Some(hex::encode(raw))
        } else { None };
        for (hs, op, role) in &closure_cert_chains(w, root)? {
            let doc = verify("operator-cert", op, |_| Some(*root))?;
            let pk: [u8; 32] = doc
                .body
                .get("subject_pubkey")?
                .bytes()?
                .try_into()
                .map_err(|_| St::CERT_INVALID)?;
            keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
            let node = verify("role-cert", role, |_| Some(pk))?;
            let nodepk: [u8; 32] = node
                .body
                .get("subject_pubkey")?
                .bytes()?
                .try_into()
                .map_err(|_| St::CERT_INVALID)?;
            if cbor::peer_id(&nodepk) != *hs {
                return Err(St::CERT_INVALID);
            }
            keys.insert(hex::encode(cbor::kid(&nodepk)), hex::encode(nodepk));
        }
        // Match warm_decoded_bundle: include verified operator-cert dependency pubkeys
        // (such as independent hardware-qualification issuers) in the schema key map so
        // Stage1Schemas::schema_context_key() agrees with the warmed cache context.
        if let Ok(bundle_cid) = head.get("head_bundle_cid").and_then(Value::bytes) {
            if let Some(bundle_raw) = w.blobs.get(bundle_cid) {
                if let Ok(bundle) = decode(bundle_raw) {
                    if let Ok(deps_cid) = bundle.get("dependency_vector_cid").and_then(Value::bytes) {
                        if let Some(deps_raw) = w.blobs.get(deps_cid) {
                            if let Ok(deps) = decode(deps_raw) {
                                if let Ok(items) = deps.array() {
                                    for dep in items {
                                        if dep.get("record").and_then(Value::text).ok() == Some("operator-cert") {
                                            if let Ok(c) = dep.get("cid").and_then(Value::bytes) {
                                                if let Some(bytes) = w.blobs.get(c) {
                                                    let doc = verify("operator-cert", bytes, |_| Some(*root))?;
                                                    let pk: [u8; 32] = doc
                                                        .body
                                                        .get("subject_pubkey")?
                                                        .bytes()?
                                                        .try_into()
                                                        .map_err(|_| St::CERT_INVALID)?;
                                                    keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if genesis_relays_ordinary(&run.body) {
            // The same table as warm_decoded_bundle builds under the sealed key.
            let mut operators = BTreeSet::new();
            let mut roles: Vec<&[u8]> = Vec::new();
            for (_, op, _) in &closure_cert_chains(w, root)? {
                if let Some(pk) = operator_subject(op, root) { operators.insert(pk); }
            }
            let vector = head.get("head_bundle_cid").and_then(Value::bytes).ok()
                .and_then(|c| w.blobs.get(c)).and_then(|raw| decode(raw).ok())
                .and_then(|b| b.get("dependency_vector_cid").and_then(Value::bytes).ok().map(|c| c.to_vec()))
                .and_then(|c| w.blobs.get(&c)).and_then(|raw| decode(raw).ok());
            if let Some(deps) = &vector {
                if let Ok(items) = deps.array() {
                    for dep in items {
                        let record = dep.get("record").and_then(Value::text).ok();
                        let Some(bytes) = dep.get("cid").and_then(Value::bytes).ok().and_then(|c| w.blobs.get(c)) else { continue };
                        if record == Some("operator-cert") {
                            if let Some(pk) = operator_subject(bytes, root) { operators.insert(pk); }
                        } else if record == Some("role-cert") {
                            roles.push(bytes.as_slice());
                        }
                    }
                }
            }
            add_certified_relay_keys(&mut keys, &operators, roles.into_iter(),
                run.body.get("run_id").and_then(|v| v.text()).unwrap_or(""));
        }
        let certs: Vec<_> = std::iter::once(&w.control_cert).chain(w.historical_certs.iter()).cloned().collect();
        let (historical_roots, historical_context) = schema_history(&w.blobs, &w.successions, &certs, root, &run.body)?;
        Ok(Self {
            keys,
            root: *root,
            run_object: hex::encode(&run.body_bytes),
            control_key: hex::encode(control),
            control_keys,
            route_spec,
            head_cid: cid(&w.head),
            source_cid: source_cut.as_ref().map(|(cid, _)| cid.clone()),
            source_rows: source_cut.map(|(_, raw)| hex::encode(raw)),
            checkpoint_parts: checkpoint_context(&w.blobs, &head, &run.body)?,
            current_roots: schema_roots(&head, &w.head, Some(&w.pointer))?,
            historical_roots,
            historical_context,
            allow_adapter: false, participant_fetch: false,
            scope: volume.to_path_buf(),
        })
    }

    fn cache_key(&self, record: &str, bytes: &[u8]) -> SchemaKey {
        self.cache_key_in_context(record, bytes, &self.schema_context_key())
    }

    fn cache_key_in_context(&self, record: &str, bytes: &[u8], context: &SchemaContext) -> SchemaKey {
        // A schema result is valid only for this exact authenticated run and
        // resolver set. In particular a v2 warm must never authorize v1 rows.
        // E/N's CBOR byte string is internal bridge framing. Retention tracks
        // the original binary wire CID, so key those entries by their bytes.
        let object_cid = if matches!(record, "evl-frame" | "faa-full-state" | "productive-mask" | "faa-packet-data" | "native-checkpoint-metadata-part") {
            match decode(bytes) {
                Ok(Value::Bytes(raw)) => cid(&raw),
                _ => cid(bytes), // the owning validator still rejects invalid framing
            }
        } else { cid(bytes) };
        (self.scope.clone(), self.root,
         context.clone(),
         record.to_owned(), object_cid)
    }

    fn schema_context_key(&self) -> SchemaContext {
        #[cfg(test)]
        SCHEMA_CONTEXT_BUILDS.with(|count| count.set(count.get()+1));
        let context = SchemaContext::new(json!({"keys": self.keys, "run_object": self.run_object, "control_key": self.control_key,
                "control_keys": self.control_keys,
                "route_spec": self.route_spec, "head_cid": hex::encode(&self.head_cid),
                "current_roots": self.current_roots,
                "historical_context": self.historical_context,
                "source_cid": self.source_cid.as_ref().map(hex::encode)}).to_string(), self.head_cid.clone());
        // Reuse bytes already retained by this EXACT scope/root/context.
        // No new cache or verdict is added: every record/CID lookup and all
        // original validation still follow. Adoption and warm can then share
        // the same representation, rather than recopying it for every row.
        let probe = (self.scope.clone(), self.root, context.clone(), String::new(), Vec::new());
        // Interning is optional byte work, not a reason to wait behind a
        // concurrent warm/retention pass. The actual validation below still
        // takes its original cache lock and compares the complete key.
        if let Ok(cache) = schema_cache().try_lock() {
            if let Some(stored) = cache.range(probe..).next() {
                if stored.0 == self.scope && stored.1 == self.root && stored.2 == context {
                    return stored.2.clone();
                }
            }
        }
        context
    }

    fn remember_key(&self, record: &str, value: &Value, historical_root: bool, key: SchemaKey) -> cbor::Result<()> {
        // This original key already binds every immutable context field.
        // Reuse its exact serialization only within this joined insertion;
        // every row still receives its own encoded bytes and original CID.
        let context = &key.2;
        let mut cache = schema_cache().lock().map_err(|_| St::REFUSED_STATE)?;
        if value.has("sig") && !historical_root {
            // The owning adapter authenticated the envelope and validated this exact body.
            let body = value.get("body")?.bytes()?;
            cache.insert(self.cache_key_in_context(record, body, context));
        }
        if record == "snapshot" && self.source_cid.as_ref() == Some(&key.4) {
            for row in value.array()? {
                let bytes = encode(row)?;
                cache.insert(self.cache_key_in_context("snapshot-row", &bytes, context));
                let field = match (row.get("domain")?.text()?, row.get("k")?.text()?.split('/').next().unwrap_or("")) {
                    ("ownership", "own") => "own_snapshot_cid",
                    ("placement", "home") => "home_snapshot_cid",
                    ("placement", "tile") => "tile_snapshot_cid",
                    ("placement", "mbox") => "mbox_snapshot_cid",
                    ("members", "pterm") => "participant_term_snapshot_cid",
                    (_, "fence") => "fence_snapshot_cid",
                    ("ownership", "xfer") => "xfer_snapshot_cid",
                    _ => continue,
                };
                // The owning body schema was checked in the batch. The exact
                // domain/prefix match above additionally checks the typed
                // field boundary, without one Python process per source row.
                cache.insert(self.cache_key_in_context(field, &bytes, context));
            }
        }
        cache.insert(key);
        Ok(())
    }

    fn warm_entries(&self, entries: &[(String, Value)]) -> cbor::Result<()> {
        // Freeze one owning-codec encoding and its EXACT original cache key.
        // Recursive cap splitting previously re-encoded/cloned every large
        // page at each level. References cannot move during this scoped warm.
        let prepared = self.prepare_schema_entries(entries)?;
        self.warm_prepared(&prepared.iter().collect::<Vec<_>>())
    }

    fn prepare_schema_entries<'a>(&self, entries: &'a [(String, Value)])
        -> cbor::Result<Vec<PreparedSchema<'a>>> {
        let context = self.schema_context_key();
        let mut seen = BTreeSet::new();
        let mut prepared = Vec::new();
        for (record,value) in entries {
            let raw = encode(value)?;
            let key = self.cache_key_in_context(record,&raw,&context);
            // Inventory and head-dependency aliases can name the EXACT same
            // owning record in this immutable closure. Across batches the
            // original cache already shares only this complete key; do the
            // same before one batch repeats its full snapshot validation.
            // Every distinct descriptor, body, root, scope and authenticated
            // context still reaches its original validator before adoption.
            if seen.insert(key.clone()) {
                prepared.push(PreparedSchema {record,value,raw,key});
            }
        }
        Ok(prepared)
    }

    fn warm_prepared(&self, entries: &[&PreparedSchema<'_>]) -> cbor::Result<()> {
        let timing = Instant::now();
        // Live fetch and local publication may present the same closure while
        // diversity is still pending. Re-running its Python validators keeps
        // the sole worker busy and can starve publication's original deadline.
        // Reuse only exact descriptor/bytes/context results, as validate does;
        // a new head, source cut, resolver, root or history still needs a warm.
        let entries: Vec<_> = {
            let cache = schema_cache().lock().map_err(|_| St::REFUSED_STATE)?;
            entries.iter().copied().filter(|entry| !cache.contains(&entry.key)).collect()
        };
        if entries.is_empty() { return Ok(()); }
        if !self.allow_adapter { return Err(St::REFUSED_STATE); }
        if entries.iter().any(|entry| entry.record == "block-state-page")
            && entries.iter().any(|entry| entry.record != "block-state-page") {
            // Page schema checks need the same sealed run, but no source-row
            // imports. Keep metadata together so each page batch does not
            // repeatedly load every metadata owner's Python import closure.
            let (pages, metadata): (Vec<_>, Vec<_>) = entries.into_iter()
                .partition(|entry| entry.record == "block-state-page");
            // The metadata and page owning validators are independent over
            // this exact immutable authenticated context. At most TWO local
            // adapter workers run: the page worker keeps its bounded batches
            // sequential. Join BOTH outcomes before returning; preparations
            // in the schema cache never authorize adoption after either arm
            // refuses. All original caps, signatures and deadline checks stay.
            return std::thread::scope(|workers| {
                let metadata_job = workers.spawn(|| self.warm_prepared(&metadata));
                let pages_result = self.warm_prepared(&pages);
                let metadata_result = metadata_job.join().map_err(|_| St::REFUSED_STATE)?;
                metadata_result?;
                pages_result
            });
        }
        // Partition before hex/JSON construction. The final exact 12 MiB
        // check below still includes every context field. Building a huge
        // request merely to discover that it must split repeatedly copied
        // full state pages and spent the original publication deadline.
        if entries.len() > 1 {
            let sizes = entries.iter().map(|entry| entry.raw.len()).collect::<Vec<_>>();
            if entries.len() > 128 || sizes.iter().sum::<usize>() > (10 << 20) {
                let (mut start, mut size) = (0, 0usize);
                for (i, n) in sizes.iter().enumerate() {
                    if i > start && (i-start >= 128 || size.saturating_add(*n) > (10 << 20)) {
                        self.warm_prepared(&entries[start..i])?;
                        start = i;
                        size = 0;
                    }
                    size = size.saturating_add(*n);
                }
                return self.warm_prepared(&entries[start..]);
            }
        }
        // One adapter process validates the same closed owning descriptors.
        // Cache entries are installed only after the entire batch succeeds.
        let mut checks = Vec::new();
        let mut source_needed = false;
        for entry in &entries {
            let (record, key) = (entry.record, &entry.key);
            let historical_root = self.current_roots.get(record).is_some_and(|c| c != &key.4)
                && self.historical_roots.get(record).is_some_and(|cs| cs.contains(&key.4));
            source_needed |= schema_needs_source(record);
            checks.push(schema_batch_entry(record, entry.raw.clone(), historical_root));
        }
        let request = json!({"operation":"validate-batch",
            "keys":self.keys, "run_object":self.run_object, "control_key":self.control_key,
            "control_keys":self.control_keys, "route_spec":self.route_spec,
            "source_rows":if source_needed { self.source_rows.as_ref() } else { None },
            "checkpoint_parts":if entries.iter().any(|e| needs_checkpoint_context(e.record)) { self.checkpoint_parts.as_ref() } else { None },
            "root_key":hex::encode(self.root), "historical_context":self.historical_context});
        // Preserve the adapter's 12 MiB framing bound, including v1's 4 MiB
        // source cut. Split large batches; never enlarge the wire ceiling.
        // The existing canonical CBOR bridge already carries original bytes.
        // Keep bulk entries binary while building that SAME request, avoiding
        // a full hex string allocation/parse for each state page. The exact
        // encoded framing cap and all owning validators remain unchanged.
        let frame = schema_batch_bytes(&request, checks)?;
        let Some(request_bytes) = frame.filter(|_| entries.len() <= 128) else {
            if entries.len() == 1 { return Err(St::REFUSED_LIMIT); }
            let half = entries.len()/2;
            self.warm_prepared(&entries[..half])?;
            return self.warm_prepared(&entries[half..]);
        };
        let prepared = timing.elapsed();
        drop(request);
        // Coalesce the same cold bytes on their original adapter. A
        // participant fetching a head can verify its independent page batches
        // while the metadata owner checks the snapshot. Each worker receives
        // the full original sealed context and keeps its own bounded IPC slot.
        // Relay publication and other validation use the ordinary worker.
        let deadline = Instant::now()+schema_deadline();
        let page_worker = self.participant_fetch && entries.iter().all(|entry| entry.record == "block-state-page");
        let flight = schema_flight(page_worker);
        let _flight = loop {
            if Instant::now() >= deadline { return Err(schema_deadline_expired("batch queue", timing)); }
            match flight.try_lock() {
                Ok(guard) => break guard,
                Err(std::sync::TryLockError::Poisoned(_)) => return Err(St::REFUSED_STATE),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        let cached = {
            let cache = schema_cache().lock().map_err(|_| St::REFUSED_STATE)?;
            entries.iter().all(|entry| cache.contains(&entry.key))
        };
        let remaining = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero())
            .ok_or_else(|| schema_deadline_expired("batch queue", timing))?;
        if cached { return Ok(()); }
        let queued = timing.elapsed();
        let frame_bytes = request_bytes.len();
        let status = python_batch_status(request_bytes, remaining, page_worker).map_err(|status| {
            if status == St::RETRY_UNAVAILABLE { schema_deadline_expired("batch", timing) } else { status }
        })?;
        if Instant::now() >= deadline { return Err(schema_deadline_expired("batch", timing)); }
        if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
            eprintln!("{}", json!({"event":"schema_batch_time", "entries":entries.len(), "elapsed_ms":timing.elapsed().as_millis(),
                "frame_bytes":frame_bytes, "prepare_ms":prepared.as_millis(),
                "queue_ms":(queued-prepared).as_millis(), "worker_ms":(timing.elapsed()-queued).as_millis()}));
        }
        if status != St::OK { return Err(status); }
        for entry in &entries {
            let (record,key) = (entry.record, &entry.key);
            let historical_root = self.current_roots.get(record).is_some_and(|c| c != &key.4)
                && self.historical_roots.get(record).is_some_and(|cs| cs.contains(&key.4));
            self.remember_key(record, entry.value, historical_root, key.clone())?;
        }
        if Instant::now() >= deadline { return Err(schema_deadline_expired("batch", timing)); }
        Ok(())
    }

}
impl Stage1Schemas {
    fn scoped(&self) -> ScopedSchemas<'_> {
        ScopedSchemas { original: self, context: self.schema_context_key() }
    }

    fn validate_key(&self, record: &str, value: &Value, bytes: &[u8], key: SchemaKey) -> cbor::Result<()> {
        if schema_cache()
            .lock()
            .map_err(|_| St::REFUSED_STATE)?
            .contains(&key)
        {
            return Ok(());
        }
        // Networking-side validation is cache-only. A missing warm entry fails
        // closed instead of spawning a Python adapter on the swarm task.
        if !self.allow_adapter {
            if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
                eprintln!("{}", json!({"event":"schema_not_warmed", "record":record,
                    "cid":hex::encode(&key.4), "head_cid":hex::encode(&self.head_cid)}));
            }
            return Err(St::REFUSED_STATE);
        }
        let historical_root = self.current_roots.get(record).is_some_and(|c| c != &key.4)
            && self.historical_roots.get(record).is_some_and(|cs| cs.contains(&key.4));
        let asked = Instant::now();
        let status = python_status(
            json!({"record": record, "value": hex::encode(&bytes), "keys": self.keys,
                   "run_object": self.run_object, "control_key": self.control_key,
                   "control_keys": self.control_keys,
                   "route_spec": self.route_spec,
                   "source_rows": if schema_needs_source(record) {
                       self.source_rows.as_ref()
                   } else { None },
                   "checkpoint_parts": if needs_checkpoint_context(record) { self.checkpoint_parts.as_ref() } else { None },
                   "root_key": hex::encode(self.root), "historical_context": self.historical_context,
                   "historical_root": historical_root}),
            schema_deadline(),
        ).map_err(|status| {
            if status == St::RETRY_UNAVAILABLE { schema_deadline_expired("record", asked) } else { status }
        })?;
        if status != St::OK {
            return Err(status);
        }
        self.remember_key(record, value, historical_root, key)
    }
}

// An immutable borrow binds this pure serialization to ONE original closure
// validation. It carries no verdict and cannot outlive or mutate its source.
struct ScopedSchemas<'a> { original: &'a Stage1Schemas, context: SchemaContext }
// For canonical CBOR dependencies, closure_schema_value has already decoded
// and compared the complete original encoding. The owning validator receives
// precisely those bytes. Binary E/N records still need their CBOR wrapper.
fn dependency_schema_input<'a>(record: &str, raw: &'a [u8])
    -> cbor::Result<(Value, std::borrow::Cow<'a, [u8]>)>
{
    let value = closure_schema_value(record, raw)?;
    let bytes = if matches!(value, Value::Bytes(_)) {
        std::borrow::Cow::Owned(encode(&value)?)
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    Ok((value, bytes))
}

impl ClosureSchemas for ScopedSchemas<'_> {
    fn validate(&self, record: &str, value: &Value) -> cbor::Result<()> {
        let bytes = encode(value)?;
        let key = self.original.cache_key_in_context(record, &bytes, &self.context);
        self.original.validate_key(record, value, &bytes, key)
    }

    fn validate_dependency(&self, record: &str, raw: &[u8]) -> cbor::Result<()> {
        let (value, bytes) = dependency_schema_input(record, raw)?;
        let key = self.original.cache_key_in_context(record, &bytes, &self.context);
        self.original.validate_key(record, &value, &bytes, key)
    }
}
impl ClosureSchemas for Stage1Schemas {
    fn validate(&self, record: &str, value: &Value) -> cbor::Result<()> {
        let bytes = encode(value)?;
        let key = self.cache_key(record, &bytes);
        self.validate_key(record, value, &bytes, key)
    }
}

// A warm reads two views of the supplied inventory. Declared dependencies
// select the first matching row (even if it withholds its body). Historical
// and source roots use the last inline copy, as on the original scan. All
// bodies remain borrowed from this one canonical bundle until warm finishes.
struct WarmInventory<'a> {
    first: BTreeMap<&'a [u8], &'a Value>,
    inline: BTreeMap<Vec<u8>, &'a [u8]>,
}

impl<'a> WarmInventory<'a> {
    fn new(rows: &'a [Value]) -> cbor::Result<Self> {
        let mut first = BTreeMap::new();
        let mut inline = BTreeMap::new();
        for row in rows {
            let key = row.get("cid").and_then(Value::bytes);
            if let Ok(key) = key {
                first.entry(key).or_insert(row);
            }
            if let Ok(raw) = row.get("bytes").and_then(Value::bytes) {
                inline.insert(key?.to_vec(), raw);
            }
        }
        Ok(Self { first, inline })
    }

    fn required(&self, cid: &[u8]) -> cbor::Result<&'a [u8]> {
        self.first.get(cid).ok_or(St::RECORD_REJECTED)?.get("bytes")?.bytes()
    }

    fn append_head_schema_aliases(&self, dependencies: &Value, checks: &mut Vec<(String, Value)>)
        -> cbor::Result<()> {
        for dependency in dependencies.array()? {
            let object_cid = dependency.get("cid")?.bytes()?;
            let record = dependency.get("record")?.text()?;
            let row = self.first.get(object_cid).ok_or(St::RECORD_REJECTED)?;
            let bytes = row.get("bytes")?.bytes()?;
            if cid(bytes) != object_cid { return Err(St::RECORD_REJECTED); }
            // The inline loop prepared this exact immutable row under its
            // representative codec. A different consumer still needs its
            // own schema value and validator, even when the CID is shared.
            if record != row.get("record")?.text()? {
                checks.push((record.to_owned(), closure_schema_value(record, bytes)?));
            }
        }
        Ok(())
    }
}

fn warm_bundle(raw: &[u8], root: &[u8; 32], volume: &Path) -> cbor::Result<()> {
    let bundle = decode_limited(raw, BUNDLE_CAP * (FETCH_CAP + 1))?;
    warm_decoded_bundle(&bundle, root, volume, false)
}

fn warm_received_bundle(raw: &mut Vec<u8>, root: &[u8; 32], volume: &Path, role: Role) -> cbor::Result<()> {
    let (bundle, restored) = restore_local_inventory(raw, volume).map_err(|e| e.status)?;
    if restored {
        *raw = cbor::encode_limited(&bundle, BUNDLE_CAP * (FETCH_CAP + 1))?;
    }
    // A complete fetch already has its canonical, bounded wire form. The
    // schema and adoption paths must inspect exactly these dependency bytes.
    warm_decoded_bundle(&bundle, root, volume, role == Role::Participant)
}

fn warm_decoded_bundle(bundle: &Value, root: &[u8; 32], volume: &Path, participant_fetch: bool) -> cbor::Result<()> {
    // B4.5 withheld head has a transport status before any schema work.
    if !bundle.has("control_head") {
        return Err(St::RETRY_UNAVAILABLE);
    }
    let mut keys = BTreeMap::new();
    keys.insert(hex::encode(cbor::kid(root)), hex::encode(root));
    let control = control_pubkey(bundle.get("control_service_cert")?.bytes()?, root)?;
    let head = open_body(bundle.get("control_head")?.bytes()?)?;
    let run_raw = bundle.get("run_object")?.bytes()?;
    if cid(run_raw) != head.get("run_object_cid")?.bytes()? {
        return Err(St::RECORD_REJECTED);
    }
    let run = verify("run-object", run_raw, |_| Some(control))?;
    let mut control_keys = BTreeMap::new();
    let mut certs = vec![bundle.get("control_service_cert")?.bytes()?.to_vec()];
    control_keys.insert(hex::encode(cbor::kid(&control)), hex::encode(control));
    let dependencies = bundle.get("dependencies")?.array()?;
    let inventory = WarmInventory::new(dependencies)?;
    let source_cut = schema_source_cut(&inventory.inline, &head)?;
    let route_spec = if run.body.get("v")?.uint()? == 2 {
        let expected = run.body.get("route_map_cid")?.bytes()?;
        let raw = inventory.required(expected)?;
        if cid(raw) != expected { return Err(St::RECORD_REJECTED); }
        Some(hex::encode(raw))
    } else { None };
    keys.insert(hex::encode(cbor::kid(&control)), hex::encode(control));
    for dep in bundle.get("dependencies")?.array()? {
        if dep.get("record")?.text()? == "operator-cert" {
            if let Ok(bytes) = dep.get("bytes").and_then(|v| v.bytes()) {
                let doc = verify("operator-cert", bytes, |_| Some(*root))?;
                let pk: [u8; 32] = doc
                    .body
                    .get("subject_pubkey")?
                    .bytes()?
                    .try_into()
                    .map_err(|_| St::CERT_INVALID)?;
                keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
            }
        }
        if dep.get("record")?.text()? == "control-service-cert" {
            if let Ok(bytes) = dep.get("bytes").and_then(|v| v.bytes()) {
                certs.push(bytes.to_vec());
                let pk = control_pubkey(bytes, root)?;
                keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
                if open_body(bytes)?.get("lineage_id")?.text()? == run.body.get("lineage_id")?.text()? {
                    control_keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
                }
            }
        }
    }
    for chain in bundle.get("cert_chains")?.array()? {
        let op = verify(
            "operator-cert",
            chain.get("operator_cert")?.bytes()?,
            |_| Some(*root),
        )?;
        let pk: [u8; 32] = op
            .body
            .get("subject_pubkey")?
            .bytes()?
            .try_into()
            .map_err(|_| St::CERT_INVALID)?;
        keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
        let role = verify("role-cert", chain.get("role_cert")?.bytes()?, |_| Some(pk))?;
        let pk: [u8; 32] = role
            .body
            .get("subject_pubkey")?
            .bytes()?
            .try_into()
            .map_err(|_| St::CERT_INVALID)?;
        keys.insert(hex::encode(cbor::kid(&pk)), hex::encode(pk));
    }
    // Sealed relay_tier_policy.genesis_relays_ordinary (read from the signed RunObject; absent or
    // false, this block does nothing and the key table is exactly the one built above): the node
    // key of every relay role certificate in the closure that a root-certified operator signed
    // (add_certified_relay_keys says why). Stage1Schemas::new builds the same table.
    if genesis_relays_ordinary(&run.body) {
        let mut operators = BTreeSet::new();
        let mut roles: Vec<&[u8]> = Vec::new();
        for chain in bundle.get("cert_chains")?.array()? {
            if let Some(pk) = operator_subject(chain.get("operator_cert")?.bytes()?, root) { operators.insert(pk); }
        }
        for dep in dependencies {
            let record = dep.get("record")?.text()?;
            let Ok(bytes) = dep.get("bytes").and_then(|v| v.bytes()) else { continue };
            if record == "operator-cert" {
                if let Some(pk) = operator_subject(bytes, root) { operators.insert(pk); }
            } else if record == "role-cert" {
                roles.push(bytes);
            }
        }
        add_certified_relay_keys(&mut keys, &operators, roles.into_iter(),
            run.body.get("run_id").and_then(|v| v.text()).unwrap_or(""));
    }
    let successions = bundle.get("successions")?.array()?.iter()
        .map(|s| s.bytes().map(|b| b.to_vec())).collect::<cbor::Result<Vec<_>>>()?;
    let (historical_roots, historical_context) = schema_history(&inventory.inline, &successions, &certs, root, &run.body)?;
    let schemas = Stage1Schemas {
        keys,
        root: *root,
        run_object: hex::encode(&run.body_bytes),
        control_key: hex::encode(control),
        control_keys,
        route_spec,
        head_cid: cid(bundle.get("control_head")?.bytes()?),
        source_cid: source_cut.as_ref().map(|(cid, _)| cid.clone()),
        source_rows: source_cut.map(|(_, raw)| hex::encode(raw)),
        checkpoint_parts: checkpoint_context(&inventory.inline, &head, &run.body)?,
        current_roots: schema_roots(&head, bundle.get("control_head")?.bytes()?,
            bundle.get("head_pointer").and_then(|v| v.bytes()).ok())?,
        historical_roots,
        historical_context,
        allow_adapter: true, participant_fetch,
        scope: volume.to_path_buf(),
    };
    // Validate the head's actual combined cut before any inventory alias can
    // populate row caches. Historical/extra snapshots never warm current rows.
    let mut checks = Vec::new();
    if let Some(raw) = &schemas.source_rows {
        checks.push(("snapshot".to_owned(), decode(&hex::decode(raw).map_err(|_| St::RECORD_REJECTED)?)?));
    }
    for dep in bundle.get("dependencies")?.array()? {
        if let Ok(bytes) = dep.get("bytes").and_then(|v| v.bytes()) {
            let record = dep.get("record")?.text()?;
            checks.push((record.to_owned(), closure_schema_value(record, bytes)?));
        }
    }
    // Different empty array record kinds can legitimately share one CID.
    // Warm each consumer's schema as well as the inventory's representative name.
    let head = open_body(bundle.get("control_head")?.bytes()?)?;
    let policy = decode(inventory.required(head.get("policy_cid")?.bytes()?)?)?;
    checks.push(("orders".to_owned(), decode(inventory.required(policy.get("orders_cid")?.bytes()?)?)?));
    // The outer transport inventory has one representative label per CID.
    // A consumed vector can share the empty snapshot/orders CID. Validate
    // every original head dependency with its own declared owning codec;
    // the swarm's cache-only check must not infer one codec from another.
    let head_bundle = decode(inventory.required(head.get("head_bundle_cid")?.bytes()?)?)?;
    let dependencies = decode(inventory.required(head_bundle.get("dependency_vector_cid")?.bytes()?)?)?;
    inventory.append_head_schema_aliases(&dependencies, &mut checks)?;
    schemas.warm_entries(&checks)?;
    Ok(())
}

fn closure_cert_chains(
    w: &World,
    root: &[u8; 32],
) -> cbor::Result<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>> {
    // B4.3: renewal authority is the adopted closure, never an unsigned dial hint.
    let set = open_body(&w.relay_set)?;
    let mut chains = Vec::new();
    for row in set.get("entries")?.array()? {
        let hs = row.get("peer_id")?.bytes()?.to_vec();
        let role_cid = row.get("role_cert_cid")?.bytes()?;
        let role = w
            .blobs
            .get(role_cid)
            .or_else(|| {
                w.chains
                    .iter()
                    .find(|(p, _, r)| *p == hs && cid(r) == role_cid)
                    .map(|(_, _, r)| r)
            })
            .ok_or(St::CERT_INVALID)?
            .clone();
        let issuer = open_envelope(&role)?
            .get("signer_key_id")?
            .bytes()?
            .to_vec();
        let mut op = None;
        for certificate in row.get("certificates")?.array()? {
            let c = certificate.bytes()?;
            if c == role_cid {
                continue;
            }
            let bytes = w
                .blobs
                .get(c)
                .or_else(|| {
                    w.chains
                        .iter()
                        .find(|(_, o, _)| cid(o) == c)
                        .map(|(_, o, _)| o)
                })
                .ok_or(St::CERT_INVALID)?;
            if let Ok(doc) = verify("operator-cert", bytes, |_| Some(*root)) {
                let pk: [u8; 32] = doc
                    .body
                    .get("subject_pubkey")?
                    .bytes()?
                    .try_into()
                    .map_err(|_| St::CERT_INVALID)?;
                if cbor::kid(&pk) == issuer {
                    op = Some(bytes.clone());
                    break;
                }
            }
        }
        let op = op.ok_or(St::CERT_INVALID)?;
        chains.push((hs, op, role));
    }
    Ok(chains)
}
// Every canonical B1.4 envelope has five fields. Its last encoded key
// is signer_key_id, whose bstr payload ends the document. These necessary
// conditions select candidates only for scans that ignore failed signatures.
fn envelope_candidate(raw: &[u8]) -> bool {
    raw.first() == Some(&0xa5)
}

fn candidate_for_signer(raw: &[u8], key_id: &[u8]) -> bool {
    envelope_candidate(raw) && raw.ends_with(key_id)
}

fn refresh_cert_chains(w: &mut World, root: &[u8; 32]) -> cbor::Result<()> {
    w.chains = closure_cert_chains(w, root)?;
    let active_peers: BTreeSet<Vec<u8>> = w.chains.iter().map(|(hs, _, _)| hs.clone()).collect();
    w.peer_records.retain(|hs, _| active_peers.contains(hs));
    for (hs, _, _) in &w.chains {
        let pk = pubkey_from_peer_id(hs)?;
        let mut current = w.peer_records.get(hs).cloned();
        let signer = cbor::kid(&pk);
        for bytes in w.blobs.values().filter(|b| candidate_for_signer(b, &signer)) {
            if let Ok(doc) = verify("peer-record", bytes, |_| Some(pk)) {
                if doc.body.get("peer_id")?.bytes()? != hs.as_slice() {
                    continue;
                }
                let seq = doc.body.get("seq")?.uint()?;
                let prior_seq = current
                    .as_ref()
                    .and_then(|env| open_body(env).ok())
                    .and_then(|b| b.get("seq").and_then(|v| v.uint()).ok())
                    .unwrap_or(0);
                if seq > prior_seq {
                    current = Some(bytes.clone());
                } else if seq == prior_seq && current.as_ref().is_some_and(|env| env != bytes) {
                    return Err(St::PAYLOAD_FORK);
                }
            }
        }
        if let Some(env) = current {
            w.peer_records.insert(hs.clone(), env);
        }
    }
    Ok(())
}

enum WarmAction {
    Local(Vec<u8>),
    Candidate(Vec<u8>),
    // Last field marks the active fetch; candidate rechecks never own its slots.
    Received(
        Vec<u8>,
        BTreeSet<Vec<u8>>,
        Option<PeerId>,
        Option<Vec<u8>>,
        bool,
    ),
    Publish(Cmd),
}

#[derive(Debug)]
struct Fail {
    status: St,
    detail: String,
    session: bool,
}
fn must_bytes(v: &Value, k: &str) -> Result<Vec<u8>, Fail> {
    v.get(k)
        .and_then(|x| x.bytes())
        .map(|b| b.to_vec())
        .map_err(|s| ferr(s, k))
}

fn ferr(status: St, detail: impl Into<String>) -> Fail {
    Fail {
        status,
        detail: detail.into(),
        session: false,
    }
}

fn session_ferr(status: St, detail: impl Into<String>) -> Fail {
    Fail {
        session: true,
        ..ferr(status, detail)
    }
}

fn fail(status: St, detail: &str) -> ! {
    eprintln!(
        "{}",
        json!({
            "event": "parallax_exit",
            "status": status.to_string(),
            "code": status as u32,
            "detail": detail,
        })
    );
    std::process::exit(status as i32);
}
fn fail_f(e: Fail) -> ! {
    fail(e.status, &e.detail)
}

/// Local TCP bind collision (macOS `os error 48`), not a remote refusal.
fn local_bind_conflict(err: &impl std::fmt::Display) -> bool {
    let text = format!("{err}");
    text.contains("Address already in use") || text.contains("os error 48")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn fsynced_rename(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    write_synced(&tmp, bytes)?;
    std::fs::rename(tmp, path)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    fsynced_rename(path, bytes)?;
    std::fs::File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all()?;
    Ok(())
}

// The publisher lock owns these fixed temporary names across restarts. A
// private writer must never truncate a hard link to a still-visible mirror.
fn stage_adoption_mirror(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let pending = path.with_extension("tmp");
    match pending.symlink_metadata() {
        Ok(meta) if meta.is_file() => std::fs::remove_file(&pending)?,
        Ok(_) => return Err(std::io::Error::other("invalid pending adoption mirror")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
        Err(e) => return Err(e),
    }
    let mut file = std::fs::File::create_new(pending)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn commit_adoption_mirror(path: &Path) -> std::io::Result<()> {
    std::fs::rename(path.with_extension("tmp"), path)?;
    std::fs::File::open(path.parent().expect("adoption volume"))?.sync_all()
}

// This disposable wakeup follows publication of the adopted API state.
// Its contents are never read. Loss of the notification only leaves the
// participant's ordinary poll timer in effect.
fn notify_head_available(volume: &Path) {
    let pending = volume.join(format!(".head-available.{}.tmp", std::process::id()));
    let prepared = std::fs::File::create_new(&pending).or_else(|error| {
        if error.kind() != std::io::ErrorKind::AlreadyExists { return Err(error); }
        // The volume's publisher lock excludes another notifier. A prior
        // process with this PID may have exited before its empty-file rename.
        let meta = pending.symlink_metadata()?;
        if !meta.is_file() || meta.len() != 0 { return Err(error); }
        std::fs::remove_file(&pending)?;
        std::fs::File::create_new(&pending)
    });
    if let Ok(file) = prepared {
        drop(file);
        if std::fs::rename(&pending, volume.join("head-available")).is_err() {
            let _ = std::fs::remove_file(pending);
        }
    }
}

fn persist_adoption(volume: &Path, world: &World) -> std::io::Result<()> {
    if world.validated.is_none() {
        return persist_blobs(volume, world);
    }
    // The checkpoint contains the original bundle, floor and serving peers.
    // Its private temporary file can be synced while every blob is checked
    // and persisted. Recovery only opens the final name, after both barriers.
    let checkpoint = volume.join("accepted-state.json");
    let pending = checkpoint.with_extension("tmp");
    let prepared = std::thread::scope(|workers| -> std::io::Result<()> {
        let writer = std::thread::Builder::new().spawn_scoped(workers, || {
            let state = json!({"bundle_hex":hex::encode(&world.bundle), "floor":floor_json(&world.floor),
                "served_by":world.served_by.iter().map(hex::encode).collect::<Vec<_>>()});
            write_synced(&pending, state.to_string().as_bytes())
        })?;
        let closure = persist_blobs(volume, world);
        let staged = writer.join().map_err(|_| std::io::Error::other("checkpoint writer panicked"))?;
        closure.and(staged)
    });
    if let Err(error) = prepared {
        let _ = std::fs::remove_file(&pending);
        return Err(error);
    }
    std::fs::rename(pending, checkpoint)?;
    std::fs::File::open(volume)?.sync_all()
}

fn prepare_blob_files(files: &[(PathBuf, &[u8])],
                      prepare: impl Fn(&Path, &[u8]) -> std::io::Result<()> + Sync) -> std::io::Result<()> {
    if files.is_empty() { return Ok(()); }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let stage = || -> std::io::Result<()> {
        while let Some((path, bytes)) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
            prepare(path, bytes)?;
        }
        Ok(())
    };
    // Claim each independent inode when a writer is available. The directory
    // barrier and publication still wait for all writers, including the caller.
    std::thread::scope(|workers| -> std::io::Result<()> {
        let worker_count = files.len().div_ceil(2).min(4);
        let mut jobs = Vec::new();
        for _ in 1..worker_count {
            jobs.push(std::thread::Builder::new().spawn_scoped(workers, &stage)?);
        }
        stage()?;
        for job in jobs {
            job.join().map_err(|_| std::io::Error::other("blob preparation worker panicked"))??;
        }
        Ok(())
    })
}

fn verify_stored_blob(path: &Path, expected: &[u8]) -> std::io::Result<()> {
    let stored = read_contact_file(path, expected.len().min(BUNDLE_CAP))
        .map_err(|_| std::io::Error::other("immutable blob readback"))?;
    if stored != expected {
        return Err(std::io::Error::other("immutable blob mismatch"));
    }
    Ok(())
}

fn persist_blobs(volume: &Path, world: &World) -> std::io::Result<()> {
    let dir = volume.join("blobs");
    std::fs::create_dir_all(&dir)?;
    let files: Vec<_> = world.blobs.iter()
        .map(|(cid, bytes)| (dir.join(hex::encode(cid)), bytes.as_slice())).collect();
    prepare_blob_files(&files, |path, bytes| {
        if publication_file_present(path)? {
            verify_stored_blob(path, bytes)
        } else {
            fsynced_rename(path, bytes)
        }
    })?;
    // Every file is individually fsynced before its atomic rename. One
    // directory barrier commits ALL new names before finish_adopt may write
    // a head/floor checkpoint or expose these bytes. A failed barrier still
    // refuses adoption; a crash before it leaves preparation files only.
    std::fs::File::open(&dir)?.sync_all()?;
    Ok(())
}

fn publication_file_present(path: &Path) -> std::io::Result<bool> {
    match path.symlink_metadata() {
        Ok(meta) if meta.is_file() => Ok(true),
        Ok(_) => Err(std::io::Error::other(format!("expected publication file {}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

// Journal only newly allocated immutable blobs. A failed publication can retry
// every cleanup after an unlink failure; a committed journal never removes data.
fn recover_publication_blobs(volume: &Path) -> std::io::Result<()> {
    let path = volume.join("publication-blobs.json");
    if !publication_file_present(&path)? { return Ok(()); }
    let raw = read_contact_file(&path, 1024 * 1024)
        .map_err(|_| std::io::Error::other("blob journal"))?;
    let state: serde_json::Value = serde_json::from_slice(&raw)?;
    let mut committed = state["committed"].as_bool().ok_or_else(|| std::io::Error::other("blob journal state"))?;
    if !committed && !state["candidate_sha256"].is_null() {
        let expected = state["candidate_sha256"].as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
            .ok_or_else(|| std::io::Error::other("invalid candidate digest in blob journal"))?;
        let candidate = volume.join("candidate.cbor");
        if publication_file_present(&candidate)? {
            // The candidate rename can commit before its journal update. An
            // unreadable checkpoint leaves the fate of these links unknown.
            let bytes = read_contact_file(&candidate, BUNDLE_CAP * (FETCH_CAP + 1))
                .map_err(|_| std::io::Error::other("cannot read candidate.cbor during blob recovery"))?;
            committed = hex::encode(cbor::sha256(&bytes)) == expected;
        }
    }
    let names = state["names"].as_array().ok_or_else(|| std::io::Error::other("blob journal names"))?;
    let mut error = None;
    for name in names {
        let name = name.as_str().ok_or_else(|| std::io::Error::other("blob journal name"))?;
        if name.is_empty() || !name.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(std::io::Error::other("blob journal path"));
        }
        let blob = volume.join("blobs").join(name);
        let staged = volume.join("publication-new").join(name);
        // A no-replace hard link proves which final file this publication
        // allocated. Never remove an existing or concurrently replaced blob.
        if !committed {
            if let Err(e) = rollback_publication_link(&blob, &staged) {
                // Keep this name's proof and the intent for another attempt.
                error = Some(e);
                continue;
            }
        }
        for path in [&staged, &staged.with_extension("tmp")] {
            match std::fs::remove_file(path) {
                Ok(()) => {},
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
                Err(e) => { error = Some(e); },
            }
        }
    }
    if let Some(error) = error { return Err(error); }
    std::fs::remove_file(path)?;
    let _ = std::fs::remove_dir(volume.join("publication-new"));
    Ok(())
}

fn rollback_publication_link(blob: &Path, staged: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    fn lookup(path: &Path) -> std::io::Result<Option<std::fs::Metadata>> {
        match path.symlink_metadata() {
            Ok(metadata) => Ok(Some(metadata)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Both directories were created before the intent. A missing
                // directory cannot establish that this one entry was removed.
                let parent = path.parent().expect("publication link has a parent");
                if parent.symlink_metadata()?.is_dir() { Ok(None) } else { Err(e) }
            }
            Err(e) => Err(e),
        }
    }
    let Some(source) = lookup(staged)? else { return Ok(()); };
    let Some(destination) = lookup(blob)? else { return Ok(()); };
    if source.is_file() && destination.is_file()
        && source.dev() == destination.dev() && source.ino() == destination.ino() {
        std::fs::remove_file(blob)?;
    }
    Ok(())
}

fn persist_publication_blobs(volume: &Path, worlds: &[&World]) -> std::io::Result<()> {
    persist_publication(volume, worlds, None)
}

fn persist_candidate_bundle(volume: &Path, world: &World) -> std::io::Result<()> {
    persist_publication(volume, &[world], Some(&world.bundle))
}

fn link_publication_blobs(staging: &Path, dir: &Path,
                          fresh: &BTreeMap<String, &Vec<u8>>) -> std::io::Result<()> {
    if fresh.is_empty() {
        return Ok(());
    }
    // Persist every ownership inode and all its staging names before any
    // destination hard link can survive a crash. Recovery uses these exact
    // inodes to distinguish our allocations from foreign or replaced files.
    let files: Vec<_> = fresh.iter().map(|(name, bytes)| (staging.join(name), bytes.as_slice())).collect();
    prepare_blob_files(&files, fsynced_rename)?;
    std::fs::File::open(staging)?.sync_all()?;
    for (name, bytes) in fresh {
        let dest = dir.join(name);
        match std::fs::hard_link(staging.join(name), &dest) {
            Ok(()) => {},
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                verify_stored_blob(&dest, bytes)?;
            },
            Err(e) => return Err(e),
        }
    }
    // The candidate and committed journal are written only after every new
    // destination name is durable. A failed barrier leaves the intent active.
    std::fs::File::open(dir)?.sync_all()?;
    Ok(())
}

fn persist_publication(volume: &Path, worlds: &[&World], candidate: Option<&[u8]>) -> std::io::Result<()> {
    recover_publication_blobs(volume)?;
    if candidate.is_some() {
        // Refuse an unusable destination before allocating any candidate blobs.
        publication_file_present(&volume.join("candidate.cbor"))?;
    }
    let dir = volume.join("blobs");
    std::fs::create_dir_all(&dir)?;
    let mut fresh = BTreeMap::new();
    for world in worlds {
        for (digest, bytes) in world.blobs.iter() {
            let path = dir.join(hex::encode(digest));
            if publication_file_present(&path)? {
                verify_stored_blob(&path, bytes)?;
            } else if let Some(old) = fresh.insert(hex::encode(digest), bytes) {
                if old != bytes { return Err(std::io::Error::other("conflicting blob")); }
            }
        }
    }
    let names: Vec<_> = fresh.keys().cloned().collect();
    let staging = volume.join("publication-new");
    std::fs::create_dir_all(&staging)?;
    let journal = volume.join("publication-blobs.json");
    atomic_write(&journal, json!({"committed":false,"names":names,
        "candidate_sha256":candidate.map(|raw| hex::encode(cbor::sha256(raw)))}).to_string().as_bytes())?;
    let result = (|| {
        link_publication_blobs(&staging, &dir, &fresh)?;
        if let Some(raw) = candidate { atomic_write(&volume.join("candidate.cbor"), raw)?; }
        atomic_write(&journal, json!({"committed":true,"names":names}).to_string().as_bytes())?;
        Ok(())
    })();
    if result.is_err() {
        // Recovery attempts all names even if one unlink fails. Its durable
        // journal remains for the next invocation/start, preserving the error.
        let _ = recover_publication_blobs(volume);
    } else {
        let _ = recover_publication_blobs(volume);
    }
    result
}

/// Restore only inventory-listed bodies from the immutable local blob store.
/// Local bytes still undergo the same length/CID/schema/trust checks as fetched bytes.
fn restore_local_bundle(raw: &[u8], volume: &Path) -> Result<Vec<u8>, Fail> {
    let (bundle, _) = restore_local_inventory(raw, volume)?;
    cbor::encode_limited(&bundle, BUNDLE_CAP * (FETCH_CAP + 1)).map_err(|s| ferr(s, "local bundle"))
}

fn read_local_dependency(volume: &Path, digest: &[u8]) -> cbor::Result<Vec<u8>> {
    read_contact_file(&volume.join("blobs").join(hex::encode(digest)), BUNDLE_CAP)
}

fn restore_local_inventory(raw: &[u8], volume: &Path) -> Result<(Value, bool), Fail> {
    let mut restored = false;
    let mut bundle =
        decode_limited(raw, BUNDLE_CAP * (FETCH_CAP + 1)).map_err(|s| ferr(s, "local bundle"))?;
    if let Value::Map(m) = &mut bundle {
        if let Some(Value::Array(deps)) = m.get_mut("dependencies") {
            for dep in deps {
                if !dep.has("bytes") {
                    let c = must_bytes(dep, "cid")?;
                    let bytes = read_local_dependency(volume, &c).map_err(|status| match status {
                        St::SIZE_LIMIT => ferr(St::RECORD_REJECTED, "local blob length/cid"),
                        _ => ferr(St::RETRY_UNAVAILABLE, "WITHHELD"),
                    })?;
                    if bytes.len() > BUNDLE_CAP
                        || dep.get("byte_len").and_then(|v| v.uint()).ok()
                            != Some(bytes.len() as u64)
                        || cid(&bytes) != c
                    {
                        return Err(ferr(St::RECORD_REJECTED, "local blob length/cid"));
                    }
                    put_map(dep, "bytes", Value::Bytes(bytes))
                        .map_err(|s| ferr(s, "local blob"))?;
                    restored = true;
                }
            }
        }
    }
    Ok((bundle, restored))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Relay,
    Participant,
}

struct Cfg {
    role: Role,
    supervised_identity: bool,
    identity_generation: Option<u64>,
    volume: PathBuf,
    listen: Option<String>,
    api: String,
    bootstrap: Option<String>,
    bootstrap_source: Option<PathBuf>,
    bootstrap_cache: Option<PathBuf>,
    bootstrap_run_id: Option<String>,
    ready: Option<PathBuf>,
    deadline: Duration,
    withhold: bool,
    uncertified: bool,
    test_probe: bool,
    evil_gossip: Option<PathBuf>,
    seed_hex: Option<String>,
    root_hex: Option<String>,
    /// A live participant whose held head has no valid relay peer record left (every relay was
    /// away longer than the records live) asks its contact targets again instead of nobody.
    recontact_relays: bool,
    /// `--admission-gate on`, relay only: serve peers outside the relay set by
    /// the admitted set the relay process pushes. Absent: every peer is served
    /// as before.
    admission_gate: bool,
}

fn parse_cfg() -> Cfg {
    let args: Vec<String> = std::env::args().collect();
    let mut role = None;
    let mut volume = None;
    let mut listen = None;
    let mut api = None;
    let mut bootstrap = Vec::new();
    let mut bootstrap_source = None;
    let mut bootstrap_cache = None;
    let mut bootstrap_run_id = None;
    let mut ready = None;
    let mut deadline_ms: u64 = 60_000;
    let mut deadline_seen = false;
    let mut withhold = false;
    let mut uncertified = false;
    let mut test_probe = false;
    let mut evil = None;
    let mut seed_hex = None;
    let mut root_hex = None;
    let mut supervised_identity = false;
    let mut recontact_relays = false;
    let mut admission_gate = None;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let need = |i: &mut usize, name: &str| -> String {
            if *i + 1 >= args.len() {
                fail(St::RECORD_REJECTED, &format!("{name} needs a value"));
            }
            *i += 1;
            args[*i].clone()
        };
        match a {
            "--parallax-role" => {
                let v = need(&mut i, a);
                role = Some(match v.as_str() {
                    "relay" => Role::Relay,
                    "participant" => Role::Participant,
                    _ => fail(
                        St::ROLE_DENIED,
                        "parallax-role must be relay or participant",
                    ),
                });
            }
            "--volume" => volume = Some(PathBuf::from(need(&mut i, a))),
            "--listen" => listen = Some(need(&mut i, a)),
            "--api" => api = Some(need(&mut i, a)),
            "--bootstrap" => bootstrap.push(need(&mut i, a)),
            "--bootstrap-source" | "--bootstrap-cache" => {
                let slot = if a == "--bootstrap-source" { &mut bootstrap_source } else { &mut bootstrap_cache };
                if slot.is_some() { fail(St::CERT_INVALID, "bootstrap flag repeated"); }
                *slot = Some(PathBuf::from(need(&mut i, a)));
            }
            "--bootstrap-run-id" => {
                if bootstrap_run_id.is_some() { fail(St::CERT_INVALID, "bootstrap run repeated"); }
                let run = need(&mut i, a);
                if run.len() != 32 || !run.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                    fail(St::CERT_INVALID, "bootstrap run id");
                }
                bootstrap_run_id = Some(run);
            }
            "--rendezvous" => fail(St::ROLE_DENIED, "D8_DISABLED"),
            "--ready-file" => ready = Some(PathBuf::from(need(&mut i, a))),
            "--bootstrap-deadline-ms" => {
                if deadline_seen { fail(St::CERT_INVALID, "deadline flag repeated"); }
                deadline_seen = true;
                deadline_ms = need(&mut i, a)
                    .parse()
                    .unwrap_or_else(|_| fail(St::RECORD_REJECTED, "deadline"))
            }
            "--schema-deadline-ms" => {
                // Local to this process: how long the Python schema adapter may stay unanswered.
                let ms: u64 = need(&mut i, a).parse()
                    .unwrap_or_else(|_| fail(St::RECORD_REJECTED, "schema deadline"));
                if ms == 0 { fail(St::RECORD_REJECTED, "zero schema deadline"); }
                SCHEMA_DEADLINE_MS.store(ms, std::sync::atomic::Ordering::Relaxed);
            }
            "--withhold" => withhold = true,
            "--uncertified" => uncertified = true,
            "--test-probe" => test_probe = true,
            "--evil-gossip" => evil = Some(PathBuf::from(need(&mut i, a))),
            "--seed-hex" => seed_hex = Some(need(&mut i, a)),
            "--root-pub" => root_hex = Some(need(&mut i, a)),
            "--recontact-relays" => recontact_relays = true,
            "--admission-gate" => {
                if admission_gate.is_some() { fail(St::CERT_INVALID, "admission gate flag repeated"); }
                // The flag is passed only to turn the gate on; no other value exists.
                if need(&mut i, a) != "on" { fail(St::CERT_INVALID, "admission-gate takes only: on"); }
                admission_gate = Some(true);
            }
            "--supervised-identity" => {
                if supervised_identity { fail(St::REFUSED_STATE, "supervised identity flag repeated"); }
                supervised_identity = true;
            }
            _ => fail(St::RECORD_REJECTED, &format!("unknown argument {a}")),
        }
        i += 1;
    }
    if bootstrap.len() > 1 {
        // [DECISION] More than one bootstrap multiaddr is refused. B4.5 is
        // exactly one bootstrap, and a second would be an unpinned dial.
        fail(St::CERT_INVALID, "exactly one bootstrap multiaddr");
    }
    if bootstrap_source.is_some() && !bootstrap.is_empty() {
        fail(St::CERT_INVALID, "pin and source document are mutually exclusive");
    }
    if deadline_ms == 0 { fail(St::CERT_INVALID, "zero bootstrap deadline"); }
    let role = role.unwrap_or_else(|| fail(St::ROLE_DENIED, "missing --parallax-role"));
    if role == Role::Participant && listen.is_some() {
        fail(St::ROLE_DENIED, "participant listen forbidden");
    }
    if recontact_relays && role != Role::Participant {
        fail(St::ROLE_DENIED, "recontact-relays is a participant flag");
    }
    if admission_gate.is_some() && role != Role::Relay {
        fail(St::ROLE_DENIED, "admission-gate is a relay flag");
    }
    if supervised_identity && (role != Role::Participant || seed_hex.is_some()) {
        fail(St::REFUSED_STATE, "supervised identity requires a provisioned participant");
    }
    Cfg {
        role,
        supervised_identity,
        identity_generation: None,
        volume: volume.unwrap_or_else(|| fail(St::RECORD_REJECTED, "missing --volume")),
        listen,
        api: api.unwrap_or_else(|| "127.0.0.1:0".into()),
        bootstrap: bootstrap.into_iter().next(),
        bootstrap_source,
        bootstrap_cache,
        bootstrap_run_id,
        ready,
        deadline: Duration::from_millis(deadline_ms),
        withhold,
        uncertified,
        test_probe,
        evil_gossip: evil,
        seed_hex,
        root_hex,
        recontact_relays,
        admission_gate: admission_gate.unwrap_or(false),
    }
}

fn read_contact_file(path: &Path, cap: usize) -> cbor::Result<Vec<u8>> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_os = "linux")]
    const NOFOLLOW: i32 = 0x20000;
    #[cfg(not(target_os = "linux"))]
    const NOFOLLOW: i32 = 0x100;
    // Refuse symlinks and oversized inputs before parsing or dialing.
    let meta = std::fs::symlink_metadata(path).map_err(|_| St::REFUSED_STATE)?;
    if !meta.is_file() || meta.file_type().is_symlink() { return Err(St::REFUSED_STATE); }
    if meta.len() > cap as u64 { return Err(St::SIZE_LIMIT); }
    let file = std::fs::OpenOptions::new().read(true).custom_flags(NOFOLLOW)
        .open(path).map_err(|_| St::REFUSED_STATE)?;
    let mut raw = Vec::with_capacity(meta.len() as usize);
    file.take(cap as u64 + 1).read_to_end(&mut raw).map_err(|_| St::REFUSED_STATE)?;
    if raw.len() > cap { return Err(St::SIZE_LIMIT); }
    Ok(raw)
}

fn select_startup_targets(
    cfg: &Cfg,
    persisted: Option<&World>,
    root: &[u8; 32],
    capacity: &str,
    plan: &bootstrap::DialPlan,
    now: u64,
) -> Vec<(PeerId, Multiaddr)> {
    let mut targets = Vec::new();
    let push_sources = |targets: &mut Vec<(PeerId, Multiaddr)>| {
        for source in &plan.sources {
            let pid = PeerId::from_bytes(&source.peer_id)
                .unwrap_or_else(|_| fail(St::CERT_INVALID, "source peer"));
            let addr = Multiaddr::try_from(source.multiaddr.clone())
                .unwrap_or_else(|_| fail(St::CERT_INVALID, "source address"));
            targets.push((pid, addr));
        }
    };
    if cfg.bootstrap_source.is_some() || cfg.bootstrap_cache.is_some() {
        push_sources(&mut targets);
    } else if let Some(w) = persisted {
        let trust = build_trust(w, root, now).unwrap_or_else(|s| fail(s, "persisted trust"));
        for row in load_peerstore(&cfg.volume) {
            let Some((pid, addr)) = dial_target(&row) else {
                continue;
            };
            let hs = pid.to_bytes();
            let env = verified_envelope(&hs, &row.envelope_hex).unwrap();
            let pv = peer_validation(&hs, &trust, now, capacity, &w.package, w);
            if trust.set.contains(&hs) && validate_record(&env, &pv).is_ok() {
                targets.push((pid, addr));
            }
        }
        // After an outage longer than the peer-record TTL (600 s), every cached
        // peerstore entry has expired. Fall back to the operator-pinned
        // --bootstrap target so the restarting participant can contact a live
        // relay and fetch a fresh signed head while preserving its floor.
        if targets.is_empty() {
            push_sources(&mut targets);
        }
    } else {
        push_sources(&mut targets);
    }
    targets
}

fn contact_plan(cfg: &Cfg, root: &[u8; 32], now: u64) -> cbor::Result<(bootstrap::DialPlan, Option<String>)> {
    let floor_path = cfg.volume.join("bootstrap-source.cbor");
    let stored = if floor_path.exists() {
        let raw = read_contact_file(&floor_path, 65536)?;
        let doc = verify("bootstrap-source", &raw, |_| Some(*root))?;
        Some((doc.body.get("seq")?.uint()?, raw))
    } else { None };
    let document = cfg.bootstrap_source.as_ref().map(|path| {
        let raw = read_contact_file(path, 65536)?;
        bootstrap::validate_source_doc(&raw, &DocCheck {
            root, now, stored: stored.as_ref().map(|(seq, raw)| (*seq, raw.as_slice())),
            expected_run: cfg.bootstrap_run_id.as_deref(), draft_domain: false,
        })
    }).transpose()?;
    let mut cache = PeerCache::new(bootstrap::BOOTSTRAP_CACHE_BOUND);
    if let Some(path) = &cfg.bootstrap_cache {
        if path.exists() || document.is_none() && cfg.bootstrap.is_none() {
            let raw = read_contact_file(path, 1024 * 1024)?;
            let text = std::str::from_utf8(&raw).map_err(|_| St::REFUSED_STATE)?;
            cache.load_peerstore_json(text, now, &BTreeSet::new())?;
            if let Some(run) = &cfg.bootstrap_run_id {
                for entry in cache.entries() {
                    let body = open_body(&entry.envelope)?;
                    if !body.get("run_ids")?.array()?.iter().any(|v| v.text().ok() == Some(run.as_str())) {
                        return Err(St::WRONG_RUN);
                    }
                }
            }
        }
    }
    let pin = cfg.bootstrap.as_ref().map(|raw| {
        let (pid, addr) = parse_pinned(raw).map_err(|e| e.status)?;
        Ok(Source { ordinal: 0, peer_id: pid.to_bytes(), multiaddr: addr.to_vec(),
            operator_id: String::new(), role: "relay".into(), pinned_signed: true,
            cert_cids: Vec::new(), expiry_unix_ms: u64::MAX, revoked: false, failed: false })
    }).transpose()?;
    let plan = bootstrap::plan_dials(pin.as_ref(), document.as_ref(), Some(&cache), now,
        cfg.deadline.as_millis().min(u64::MAX as u128) as u64, now)
        .map_err(|_| St::CERT_INVALID)?;
    // A checked document's sequence floor is durable independently of adoption.
    if let Some(doc) = &document {
        atomic_write(&floor_path, &doc.envelope).map_err(|_| St::REFUSED_STATE)?;
    }
    Ok((plan, document.map(|d| d.run_id).or_else(|| cfg.bootstrap_run_id.clone())))
}

fn supervised_identity(volume: &Path) -> cbor::Result<([u8; 32], u64, u64)> {
    // Exact libp2p PrivateKey protobuf emitted by NodeIdentity. This explicit
    // mode never guesses a raw seed or creates/resets missing sequence state.
    let key = read_contact_file(&volume.join("node.key"), 68)?;
    if key.len() != 68 || key[..4] != [8, 1, 18, 64] { return Err(St::REFUSED_STATE); }
    let seed: [u8; 32] = key[4..36].try_into().map_err(|_| St::REFUSED_STATE)?;
    let public = pubkey_of_seed(&seed);
    if key[36..] != public { return Err(St::CERT_INVALID); }
    let state = decode(&read_contact_file(&volume.join("node.seq"), 1024)?)?;
    need_fields(&state, &["peer_id", "last_seq"], &[])?;
    if state.get("peer_id")?.bytes()? != peer_id(&public) { return Err(St::CERT_INVALID); }
    let seq = state.get("last_seq")?.uint()?;
    let raw = read_contact_file(&volume.join("launch_generation"), 32)?;
    let generation: u64 = std::str::from_utf8(&raw).map_err(|_| St::REFUSED_STATE)?
        .parse().map_err(|_| St::REFUSED_STATE)?;
    if generation == 0 || raw != generation.to_string().as_bytes() { return Err(St::REFUSED_STATE); }
    Ok((seed, seq, generation))
}

fn identity_lock(volume: &Path, name: &str, nonblocking: bool) -> std::io::Result<std::fs::File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new().read(true).write(true).create(true)
        .mode(0o600).custom_flags(libc::O_NOFOLLOW).open(volume.join(name))?;
    let operation = if nonblocking { libc::LOCK_EX | libc::LOCK_NB } else { libc::LOCK_EX };
    loop {
        // SAFETY: the file owns this open descriptor for the entire call.
        if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
            return Ok(file);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

fn canonical_blob_cid(name: &str) -> Option<Vec<u8>> {
    let id = hex::decode(name).ok()?;
    (cbor::is_cid(&id) && !name.bytes().any(|b| b.is_ascii_uppercase())).then_some(id)
}

fn pending_cid(path: &Path) -> Option<Vec<u8>> {
    canonical_blob_cid(path.file_name()?.to_str()?.strip_suffix(".tmp")?)
}

// A crashed adoption can leave only the uncommitted side of fsynced_rename.
// Take the publisher lock before inspecting any names, including standalone
// volumes. Committed blobs still pass the ordinary readback and retention.
fn open_blob_volume(volume: &Path) -> std::io::Result<std::fs::File> {
    let lock = identity_lock(volume, ".native-identity.lock", true)?;
    let dir = volume.join("blobs");
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(lock),
        Err(error) => return Err(error),
    };
    let mut removed = false;
    for entry in entries {
        let entry = entry?;
        if pending_cid(&entry.path()).is_some() && entry.file_type()?.is_file() {
            std::fs::remove_file(entry.path())?;
            removed = true;
        }
    }
    if removed { std::fs::File::open(&dir)?.sync_all()?; }
    Ok(lock)
}

fn persist_peer_sequence(cfg: &Cfg, seed: &[u8; 32], previous: u64, next: u64) -> std::io::Result<()> {
    if cfg.supervised_identity {
        // Same flock as NodeIdentity.start/next_peer_sequence. A superseding
        // supervisor or concurrent writer cannot refresh this child's authority.
        let _lock = identity_lock(&cfg.volume, ".identity.lock", false)?;
        let (current_seed, seq, generation) = supervised_identity(&cfg.volume)
            .map_err(|_| std::io::Error::other("supervised identity state unavailable"))?;
        if &current_seed != seed || seq != previous || Some(generation) != cfg.identity_generation || next <= seq {
            return Err(std::io::Error::other("supervised identity superseded or sequence changed"));
        }
        let state = encode(&cbor::map(&[
            ("peer_id", Value::Bytes(peer_id(&pubkey_of_seed(seed)))),
            ("last_seq", Value::Uint(next)),
        ])).map_err(|_| std::io::Error::other("node sequence encoding"))?;
        atomic_write(&cfg.volume.join("node.seq"), &state)
    } else {
        atomic_write(&cfg.volume.join("peer.seq"), next.to_string().as_bytes())
    }
}

fn load_seed(cfg: &mut Cfg) -> ([u8; 32], u64) {
    if cfg.supervised_identity {
        let (seed, seq, generation) = supervised_identity(&cfg.volume)
            .unwrap_or_else(|s| fail(s, "SEQ_STATE_LOST: supervised identity"));
        cfg.identity_generation = Some(generation);
        return (seed, seq);
    }
    let key_path = cfg.volume.join("node.key");
    let seq_path = cfg.volume.join("peer.seq");
    if key_path.exists() && !seq_path.exists() {
        // SEQ_STATE_LOST has no B6.3 number. Surface REFUSED_STATE.
        fail(St::REFUSED_STATE, "SEQ_STATE_LOST");
    }
    std::fs::create_dir_all(&cfg.volume)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    let seed = if key_path.exists() {
        let b =
            std::fs::read(&key_path).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        if b.len() != 32 {
            // A px protobuf key is not a Parallax seed. Do not misread it.
            fail(St::REFUSED_STATE, "node.key must be 32 raw bytes");
        }
        let mut s = [0u8; 32];
        s.copy_from_slice(&b);
        s
    } else {
        let s = if let Some(h) = &cfg.seed_hex {
            let b = hex::decode(h).unwrap_or_else(|_| fail(St::RECORD_REJECTED, "seed-hex"));
            if b.len() != 32 {
                fail(St::RECORD_REJECTED, "seed-hex");
            }
            let mut s = [0u8; 32];
            s.copy_from_slice(&b);
            s
        } else {
            let mut s = [0u8; 32];
            let mut f = std::fs::File::open("/dev/urandom")
                .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            use std::io::Read;
            f.read_exact(&mut s)
                .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            s
        };
        atomic_write(&key_path, &s).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        atomic_write(&seq_path, b"0").unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        s
    };
    let seq_txt = std::fs::read_to_string(&seq_path)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    let seq: u64 = seq_txt
        .trim()
        .parse()
        .unwrap_or_else(|_| fail(St::REFUSED_STATE, "peer.seq"));
    (seed, seq)
}

fn bump_generation(dir: &Path) {
    let p = dir.join("launch_generation");
    let n = if p.exists() {
        let t =
            std::fs::read_to_string(&p).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        t.trim()
            .parse::<u64>()
            .unwrap_or_else(|_| fail(St::REFUSED_STATE, "launch_generation"))
            .saturating_add(1)
    } else {
        1
    };
    atomic_write(&p, n.to_string().as_bytes())
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
}

fn load_root(cfg: &Cfg) -> [u8; 32] {
    let bytes = if let Some(h) = &cfg.root_hex {
        hex::decode(h).unwrap_or_else(|_| fail(St::CERT_INVALID, "root-pub"))
    } else {
        let p = cfg.volume.join("root.pub");
        std::fs::read(&p).unwrap_or_else(|_| fail(St::CERT_INVALID, "root.pub missing"))
    };
    if bytes.len() != 32 {
        fail(St::CERT_INVALID, "root pub must be 32 bytes");
    }
    let mut r = [0u8; 32];
    r.copy_from_slice(&bytes);
    r
}

fn load_capacity(dir: &Path) -> String {
    let p = dir.join("capacity-class");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| fail(St::RECORD_REJECTED, "capacity-class missing"));
    let t = t.trim().to_string();
    if t.is_empty() {
        fail(St::RECORD_REJECTED, "capacity-class empty");
    }
    t
}

fn accepted_state(dir: &Path) -> Option<Json> {
    let bytes = open_optional_store(&dir.join("accepted-state.json"), |p| std::fs::read(p))?;
    Some(serde_json::from_slice(&bytes).unwrap_or_else(|_| fail(St::REFUSED_STATE, "accepted checkpoint")))
}

fn accepted_bundle(dir: &Path, checkpoint: Option<&Json>) -> Option<(Vec<u8>, Vec<String>)> {
    if let Some(state) = checkpoint {
        let raw = state["bundle_hex"].as_str().and_then(|s| hex::decode(s).ok())
            .unwrap_or_else(|| fail(St::REFUSED_STATE, "checkpoint bundle"));
        let servers = serde_json::from_value(state["served_by"].clone())
            .unwrap_or_else(|_| fail(St::REFUSED_STATE, "checkpoint servers"));
        Some((raw, servers))
    } else {
        let raw = open_optional_store(&dir.join("accepted.cbor"), |p| std::fs::read(p))?;
        let servers = std::fs::read(dir.join("accepted-servers.json"))
            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("accepted-servers.json: {e}")));
        let servers = serde_json::from_slice(&servers)
            .unwrap_or_else(|_| fail(St::REFUSED_STATE, "accepted-servers.json"));
        Some((raw, servers))
    }
}

fn load_floor(dir: &Path, checkpoint: Option<&Json>) -> Option<HeadFloor> {
    let legacy;
    let v = if let Some(state) = checkpoint {
        state.get("floor").unwrap_or_else(|| fail(St::REFUSED_STATE, "checkpoint floor"))
    } else {
        let bytes = open_optional_store(&dir.join("floor.json"), |p| std::fs::read(p))?;
        legacy = serde_json::from_slice(&bytes).unwrap_or_else(|_| fail(St::REFUSED_STATE, "floor"));
        &legacy
    };
    let cid_hex = v.get("head_cid_hex").and_then(|x| x.as_str()).unwrap_or("");
    Some(HeadFloor {
        run_genesis_id: v
            .get("run_genesis_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .into(),
        lineage_id: v
            .get("lineage_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .into(),
        generation: v.get("generation").and_then(|x| x.as_u64()).unwrap_or(0),
        seq: v.get("seq").and_then(|x| x.as_u64()).unwrap_or(0),
        head_cid: hex::decode(cid_hex).unwrap_or_else(|_| fail(St::REFUSED_STATE, "floor cid")),
    })
}

fn floor_json(f: &HeadFloor) -> Json {
    json!({
        "run_genesis_id": f.run_genesis_id,
        "lineage_id": f.lineage_id,
        "generation": f.generation,
        "seq": f.seq,
        "head_cid_hex": hex::encode(&f.head_cid),
    })
}
fn save_floor(dir: &Path, f: &HeadFloor) {
    let body = floor_json(f);
    atomic_write(&dir.join("floor.json"), body.to_string().as_bytes())
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
}

/// One authenticated head or pointer envelope, in observe order.
/// Replay rebuilds the tracker. A conflict is kept; the seq floor is not lowered.
#[derive(Clone, Serialize, Deserialize)]
struct EvidenceRow {
    record: String,
    envelope_hex: String,
}

fn evidence_docs() -> &'static Mutex<BTreeMap<(PathBuf, Vec<u8>), cbor::Verified>> {
    static DOCS: OnceLock<Mutex<BTreeMap<(PathBuf, Vec<u8>), cbor::Verified>>> = OnceLock::new();
    DOCS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn read_evidence_segment(path: &Path) -> std::io::Result<Option<EvidenceRow>> {
    let mut bytes = std::fs::read(path)?;
    match serde_json::from_slice::<EvidenceRow>(&bytes) {
        Ok(row) => {
            // A crash can leave the complete JSON under its temporary name.
            // Both names identify the original envelope before signature replay.
            let name = path.file_name().and_then(|v| v.to_str())
                .ok_or_else(|| std::io::Error::other("invalid evidence segment name"))?;
            let signed = hex::decode(&row.envelope_hex).map_err(std::io::Error::other)?;
            if hex::encode(cid(&signed)) != name.strip_suffix(".tmp").unwrap_or(name) {
                return Err(std::io::Error::other("evidence segment CID mismatch"));
            }
            Ok(Some(row))
        }
        Err(error) => {
            let Some(expected) = pending_cid(path) else { return Err(error.into()) };
            if !error.is_eof() || !path.symlink_metadata()?.is_file() {
                return Err(error.into());
            }
            // fsynced_rename writes the signed envelope as the final hex string.
            // If only JSON delimiters are missing, keep the complete original
            // envelope for signature and equivocation replay. A partial envelope
            // cannot match the writer's CID. Its unpublished file stays on disk.
            if bytes.last() != Some(&b'"') {
                bytes.push(b'"');
            }
            bytes.push(b'}');
            let Ok(row) = serde_json::from_slice::<EvidenceRow>(&bytes) else { return Ok(None) };
            let Ok(signed) = hex::decode(&row.envelope_hex) else { return Ok(None) };
            if cid(&signed) == expected {
                return Ok(Some(row));
            }
            // A complete envelope under a different CID is inconsistent, even
            // if its writer had yet to append the final JSON delimiter.
            if open_envelope(&signed).is_ok() {
                return Err(std::io::Error::other("pending evidence CID mismatch"));
            }
            Ok(None)
        }
    }
}

fn open_optional_store<T>(
    path: &Path,
    open: impl FnOnce(&Path) -> std::io::Result<T>,
) -> Option<T> {
    use std::io::ErrorKind::NotFound;
    match open(path) {
        Ok(store) => Some(store),
        // New and legacy volumes can lack the entry. Any other read failure
        // must preserve the distinction between unavailable and absent state.
        Err(e) if e.kind() == NotFound
            && path.symlink_metadata().is_err_and(|e| e.kind() == NotFound) => None,
        Err(e) => fail(St::REFUSED_STATE, &format!("{}: {e}", path.display())),
    }
}

fn load_evidence(dir: &Path) -> Vec<EvidenceRow> {
    let checkpoint = open_optional_store(&dir.join("evidence.json"), |p| std::fs::read(p));
    let mut rows: Vec<EvidenceRow> = if let Some(bytes) = checkpoint {
        serde_json::from_slice(&bytes).unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence"))
    } else {
        Vec::new()
    };
    if let Some(entries) = open_optional_store(&dir.join("evidence"), |p| std::fs::read_dir(p)) {
        for entry in entries {
            let entry = entry.unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence segment"));
            let Some(row) = read_evidence_segment(&entry.path())
                .unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence segment")) else { continue };
            if !rows.iter().any(|r| r.envelope_hex == row.envelope_hex) {
                rows.push(row);
            }
        }
    }
    rows
}

fn save_evidence(dir: &Path, rows: &[EvidenceRow]) {
    let body = serde_json::to_vec(rows).unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence"));
    atomic_write(&dir.join("evidence.json"), &body)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
}

fn replay_evidence(
    dir: &Path,
    rows: &[EvidenceRow],
    tracker: &mut EquivocationTracker,
    keys: &BTreeMap<String, String>,
) -> Result<(), Fail> {
    for row in rows {
        let bytes =
            hex::decode(&row.envelope_hex).map_err(|_| ferr(St::REFUSED_STATE, "evidence"))?;
        let doc = verify(&row.record, &bytes, |kid| {
            keys.get(&hex::encode(kid))
                .and_then(|s| hex::decode(s).ok())
                .and_then(|b| b.try_into().ok())
        })
        .map_err(|s| ferr(s, "evidence"))?;
        evidence_docs()
            .lock()
            .expect("evidence cache")
            .insert((dir.to_path_buf(), cid(&doc.envelope_bytes)), doc.clone());
        match tracker.observe(&doc) {
            Ok(()) | Err(St::HEAD_EQUIVOCATION) => {}
            Err(s) => return Err(ferr(s, "evidence")),
        }
    }
    Ok(())
}

/// Observe, then persist the envelope before returning. HEAD_EQUIVOCATION is not adopted.
fn absorb_evidence(
    dir: &Path,
    rows: &mut Vec<EvidenceRow>,
    tracker: &mut EquivocationTracker,
    doc: &cbor::Verified,
) -> Result<(), Fail> {
    evidence_docs()
        .lock()
        .expect("evidence cache")
        .insert((dir.to_path_buf(), cid(&doc.envelope_bytes)), doc.clone());
    let status = tracker.observe(doc);
    let envelope_hex = hex::encode(&doc.envelope_bytes);
    if !rows.iter().any(|r| r.envelope_hex == envelope_hex) {
        rows.push(EvidenceRow {
            record: doc.record.clone(),
            envelope_hex,
        });
        let segment = dir.join("evidence");
        std::fs::create_dir_all(&segment)
            .unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence segment"));
        atomic_write(
            &segment.join(hex::encode(cid(&doc.envelope_bytes))),
            &serde_json::to_vec(rows.last().unwrap()).unwrap(),
        )
        .unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence segment"));
    }
    match status {
        Ok(()) => Ok(()),
        Err(s) => Err(ferr(s, "equivocation")),
    }
}

fn evidence_in_window(doc: &cbor::Verified, floor: Option<&HeadFloor>) -> cbor::Result<()> {
    if let Some(floor) = floor {
        if doc.body.get("lineage_id")?.text()? == floor.lineage_id
            && doc.body.get("run_genesis_id")?.text()? == floor.run_genesis_id
            && doc.body.get("seq")?.uint()? <= floor.seq.saturating_sub(64)
        {
            return Err(St::HEAD_BELOW_FLOOR);
        }
    }
    Ok(())
}

fn prune_evidence(
    dir: &Path,
    rows: &mut Vec<EvidenceRow>,
    tracker: &mut EquivocationTracker,
    floor: &HeadFloor,
) {
    let conflicts: BTreeSet<Vec<u8>> = tracker
        .evidence
        .iter()
        .flat_map(|(a, b)| [cid(a), cid(b)])
        .collect();
    rows.retain(|row| {
        let bytes =
            hex::decode(&row.envelope_hex).unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence"));
        if conflicts.contains(&cid(&bytes)) {
            return true;
        }
        let body = open_body(&bytes).unwrap_or_else(|s| fail(s, "evidence"));
        body.get("lineage_id").and_then(|v| v.text()).ok() == Some(floor.lineage_id.as_str())
            && body.get("run_genesis_id").and_then(|v| v.text()).ok()
                == Some(floor.run_genesis_id.as_str())
            && body
                .get("seq")
                .and_then(|v| v.uint())
                .is_ok_and(|seq| seq <= floor.seq && seq > floor.seq.saturating_sub(64))
    });
    let keep: BTreeSet<Vec<u8>> = rows
        .iter()
        .map(|r| cid(&hex::decode(&r.envelope_hex).unwrap()))
        .collect();
    // All documents here were authenticated on ingress or during startup replay.
    // Rebuilding X1's private index from those verified objects requires no signature re-verification.
    let docs = evidence_docs().lock().expect("evidence cache");
    let mut retained = EquivocationTracker::default();
    for row in rows.iter() {
        let key = cid(&hex::decode(&row.envelope_hex).unwrap());
        let doc = docs
            .get(&(dir.to_path_buf(), key))
            .unwrap_or_else(|| fail(St::REFUSED_STATE, "verified evidence missing"));
        match retained.observe(doc) {
            Ok(()) | Err(St::HEAD_EQUIVOCATION) => {}
            Err(s) => fail(s, "evidence index"),
        }
    }
    drop(docs);
    *tracker = retained;
    save_evidence(dir, rows);
    if let Some(entries) = open_optional_store(&dir.join("evidence"), |p| std::fs::read_dir(p)) {
        for entry in entries {
            let entry = entry.unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence segment"));
            let key = hex::decode(entry.file_name().to_string_lossy().as_ref()).unwrap_or_default();
            if !keep.contains(&key) {
                std::fs::remove_file(entry.path())
                    .unwrap_or_else(|_| fail(St::REFUSED_STATE, "evidence prune"));
            }
        }
    }
    // The schema cache is pruned independently with the retained closure inventory.
    evidence_docs()
        .lock()
        .expect("evidence cache")
        .retain(|(volume, c), _| volume != dir || keep.contains(c));
}

// Only envelopes and arrays contain the aliases retained by the schema
// cache. A full tensor page can be nearly a MiB and yields neither alias.
fn retain_schema_aliases(bytes: &[u8], cached_cids: &mut BTreeSet<Vec<u8>>) {
    if envelope_candidate(bytes) {
        if let Ok(env) = open_envelope(bytes) {
            if let Ok(body) = env.get("body").and_then(|v| v.bytes()) {
                cached_cids.insert(cid(body));
            }
        }
    } else if bytes.first().is_some_and(|byte| byte >> 5 == 4) {
        if let Ok(Value::Array(rows)) = decode(bytes) {
            for row in rows {
                if let Ok(bytes) = encode(&row) {
                    cached_cids.insert(cid(&bytes));
                }
            }
        }
    }
}

fn history_name(lineage: &str, seq: u64) -> String {
    format!("{lineage}-{seq:020}.json")
}

fn history_path(dir: &Path, world: &World) -> PathBuf {
    dir.join(history_name(&world.floor.lineage_id, world.floor.seq))
}

fn write_history_row(path: &Path, world: &World) -> std::io::Result<()> {
    let row = json!({"lineage":world.floor.lineage_id,"seq":world.floor.seq,"head_cid":hex::encode(&world.floor.head_cid),"cids":world.blobs.keys().map(hex::encode).collect::<Vec<_>>()});
    atomic_write(path, row.to_string().as_bytes())
}

fn recover_checkpoint_history(volume: &Path, world: &World) -> std::io::Result<()> {
    let dir = volume.join("head-history");
    std::fs::create_dir_all(&dir)?;
    let path = history_path(&dir, world);
    // Under the lifetime publisher lock, only the verified checkpoint's
    // own temporary row can be discarded. Never read it as a closure.
    let pending = path.with_extension("tmp");
    match pending.symlink_metadata() {
        Ok(meta) if meta.is_file() => {
            std::fs::remove_file(pending)?;
            std::fs::File::open(&dir)?.sync_all()?;
        }
        Ok(_) => return Err(std::io::Error::other("invalid pending checkpoint history")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    match path.symlink_metadata() {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(std::io::Error::other("invalid committed checkpoint history")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => write_history_row(&path, world),
        Err(e) => Err(e),
    }
}

fn retain_closures(
    volume: &Path,
    world: &World,
    candidate: Option<&World>,
    evidence: &[EvidenceRow],
) -> std::io::Result<()> {
    let dir = volume.join("head-history");
    std::fs::create_dir_all(&dir)?;
    write_history_row(&history_path(&dir, world), world)?;
    let conflicts: BTreeSet<(String, u64)> = evidence
        .iter()
        .filter_map(|r| {
            let bytes = hex::decode(&r.envelope_hex).ok()?;
            let b = open_body(&bytes).ok()?;
            Some((
                b.get("lineage_id").ok()?.text().ok()?.to_owned(),
                b.get("seq").ok()?.uint().ok()?,
            ))
        })
        .collect();
    let mut keep: BTreeSet<Vec<u8>> = world.blobs.keys().cloned().collect();
    let mut heads = BTreeSet::from([world.floor.head_cid.clone()]);
    if let Some(w) = candidate {
        heads.insert(w.floor.head_cid.clone());
        keep.extend(w.blobs.keys().cloned());
    }
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let row: Json = serde_json::from_slice(&std::fs::read(entry.path())?)?;
        let lineage = row["lineage"]
            .as_str()
            .ok_or_else(|| std::io::Error::other("history lineage"))?;
        let seq = row["seq"]
            .as_u64()
            .ok_or_else(|| std::io::Error::other("history seq"))?;
        if entry.file_name() != std::ffi::OsStr::new(&history_name(lineage, seq)) {
            return Err(std::io::Error::other("history filename differs from recorded lineage or sequence"));
        }
        if (lineage == world.floor.lineage_id
            && seq > world.floor.seq.saturating_sub(64)
            && seq <= world.floor.seq)
            || conflicts.contains(&(lineage.into(), seq))
        {
            // Older history files predate the process-local cache. They still
            // retain every committed blob and need no synthetic head context.
            if let Some(head) = row.get("head_cid") {
                let raw = head.as_str().ok_or_else(|| std::io::Error::other("history head CID"))?;
                heads.insert(hex::decode(raw).map_err(std::io::Error::other)?);
            }
            for c in row["cids"]
                .as_array()
                .ok_or_else(|| std::io::Error::other("history cids"))?
            {
                keep.insert(
                    hex::decode(
                        c.as_str()
                            .ok_or_else(|| std::io::Error::other("history cid"))?,
                    )
                    .map_err(std::io::Error::other)?,
                );
            }
        } else {
            std::fs::remove_file(entry.path())?;
        }
    }
    for row in evidence {
        let conflict = cid(&hex::decode(&row.envelope_hex).map_err(std::io::Error::other)?);
        heads.insert(conflict.clone());
        keep.insert(conflict);
    }
    for entry in std::fs::read_dir(volume.join("blobs"))? {
        let entry = entry?;
        let c = entry.file_name().to_str().and_then(canonical_blob_cid)
            .ok_or_else(|| std::io::Error::other("invalid committed blob name"))?;
        if !entry.file_type()?.is_file() {
            return Err(std::io::Error::other("invalid committed blob file"));
        }
        if !keep.contains(&c) {
            std::fs::remove_file(entry.path())?;
        }
    }
    // Cache aliases may name rows embedded in a retained snapshot; bound by current/retained blobs.
    let mut cached_cids = keep;
    for bytes in world.blobs.values() {
        retain_schema_aliases(bytes, &mut cached_cids);
    }
    // A retained candidate can have its own voter-list body or snapshot rows.
    // A later warm hits their enclosing object and does not reinsert the aliases.
    if let Some(candidate) = candidate {
        for (cid, bytes) in candidate.blobs.iter() {
            if !world.blobs.contains_key(cid) {
                retain_schema_aliases(bytes, &mut cached_cids);
            }
        }
    }
    schema_cache()
        .lock()
        .expect("schema cache")
        .retain(|(scope, _, context, _, c)| scope != volume
            || (heads.contains(&context.0.head_cid) && cached_cids.contains(c)));
    Ok(())
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct StoredPeer {
    peer_id_hex: String,
    envelope_hex: String,
    addrs_hex: Vec<String>,
}

fn load_peerstore(dir: &Path) -> Vec<StoredPeer> {
    let p = dir.join("peerstore.json");
    if !p.exists() {
        return Vec::new();
    }
    let t = std::fs::read_to_string(&p).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    serde_json::from_str(&t).unwrap_or_else(|_| fail(St::REFUSED_STATE, "peerstore"))
}

fn save_peerstore(dir: &Path, peers: &BTreeMap<Vec<u8>, Vec<u8>>) {
    let mut rows = Vec::new();
    for (hs, env) in peers {
        let addrs = match open_envelope(env)
            .ok()
            .and_then(|e| {
                e.get("body")
                    .ok()
                    .and_then(|b| b.bytes().ok())
                    .map(|b| b.to_vec())
            })
            .and_then(|b| decode(&b).ok())
        {
            Some(body) => body
                .get("multiaddrs")
                .ok()
                .and_then(|a| a.array().ok())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.bytes().ok().map(hex::encode))
                        .collect()
                })
                .unwrap_or_default(),
            None => Vec::new(),
        };
        let pid = PeerId::from_bytes(hs)
            .map(|p| p.to_string())
            .unwrap_or_default();
        let _ = pid;
        rows.push(StoredPeer {
            peer_id_hex: hex::encode(hs),
            envelope_hex: hex::encode(env),
            addrs_hex: addrs,
        });
    }
    let body = serde_json::to_vec(&rows).unwrap_or_default();
    atomic_write(&dir.join("peerstore.json"), &body)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
}

/// Signature-checked peer records from disk. A substituted address is not returned.
fn verified_peerstore(dir: &Path) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut out = BTreeMap::new();
    for row in load_peerstore(dir) {
        let Ok(hs) = hex::decode(&row.peer_id_hex) else {
            continue;
        };
        let Ok(env) = hex::decode(&row.envelope_hex) else {
            continue;
        };
        let Ok(pk) = pubkey_from_peer_id(&hs) else {
            continue;
        };
        if verify("peer-record", &env, |_| Some(pk)).is_err() {
            continue;
        }
        out.insert(hs, env);
    }
    out
}

fn dial_target(row: &StoredPeer) -> Option<(PeerId, Multiaddr)> {
    let hs = hex::decode(&row.peer_id_hex).ok()?;
    let env = verified_envelope(&hs, &row.envelope_hex)?;
    let body = open_body(&env).ok()?;
    if body.get("peer_id").ok()?.bytes().ok()? != hs.as_slice() {
        return None;
    }
    let expiry = body.get("expiry_unix_ms").ok()?.uint().ok()?;
    if (now_ms() as u128) > expiry as u128 + 5_000 {
        return None;
    }
    let listed = body.get("multiaddrs").ok()?.array().ok()?.to_vec();
    for a in &row.addrs_hex {
        let bytes = hex::decode(a).ok()?;
        if !listed
            .iter()
            .any(|v| v.bytes().ok() == Some(bytes.as_slice()))
        {
            continue;
        }
        return Some((
            PeerId::from_bytes(&hs).ok()?,
            Multiaddr::try_from(bytes).ok()?,
        ));
    }
    None
}

fn verified_envelope(hs: &[u8], envelope_hex: &str) -> Option<Vec<u8>> {
    let env = hex::decode(envelope_hex).ok()?;
    let pk = pubkey_from_peer_id(hs).ok()?;
    verify("peer-record", &env, |_| Some(pk)).ok()?;
    Some(env)
}

#[derive(Clone)]
struct World {
    bundle: Arc<[u8]>,
    control_cert: Vec<u8>,
    genesis: Vec<u8>,
    successions: Vec<Vec<u8>>,
    relay_set: Vec<u8>,
    crl: Vec<u8>,
    head: Vec<u8>,
    pointer: Vec<u8>,
    chains: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    peer_records: BTreeMap<Vec<u8>, Vec<u8>>,
    blobs: Arc<BTreeMap<Vec<u8>, Vec<u8>>>,
    run_id: String,
    single_operator: bool,
    package: PackagePolicy,
    protocol_min: u64,
    protocol_max: u64,
    rendezvous: bool,
    floor: HeadFloor,
    historical_certs: Vec<Vec<u8>>,
    validated: Option<ValidatedHead>,
    served_by: BTreeSet<Vec<u8>>,
    genesis_relay_set: Option<Vec<u8>>,
}

impl World {
    // Routing, dial checks and schema workers take snapshots of the same
    // accepted pages. A candidate detaches its inventory on the first edit.
    fn blobs_mut(&mut self) -> &mut BTreeMap<Vec<u8>, Vec<u8>> {
        Arc::make_mut(&mut self.blobs)
    }
}

/// Form the original bounded bundle from its full CID-ordered inventory.
/// A three-field dependency and its four-field inline form both have a
/// one-byte map header. Measure the optional field exactly before copying it.
fn with_inline_bodies(mut bundle: Value, blobs: &BTreeMap<Vec<u8>, Vec<u8>>,
                      cap: usize, max_omitted: usize) -> cbor::Result<Vec<u8>> {
    let base_len = encode(&bundle)?.len();
    let Value::Map(ref mut map) = bundle else { return Err(St::RECORD_REJECTED) };
    let Some(Value::Array(deps)) = map.get_mut("dependencies") else { return Err(St::RECORD_REJECTED) };
    let key_len = encode(&Value::Text("bytes".into()))?.len();
    let mut total = base_len;
    let mut sizes = Vec::with_capacity(deps.len());
    for (index, dep) in deps.iter().enumerate() {
        let bytes = blobs.get(dep.get("cid")?.bytes()?).ok_or(St::RECORD_REJECTED)?;
        let size = bytes.len();
        let header = match size {
            0..=23 => 1, 24..=255 => 2, 256..=65535 => 3,
            65536..=0xffff_ffff => 5, _ => 9,
        };
        let field = key_len + header + size;
        total = total.checked_add(field).ok_or(St::SIZE_LIMIT)?;
        sizes.push((index, field));
    }
    let mut omitted = vec![false; deps.len()];
    if total > cap {
        sizes.sort_by_key(|&(_, size)| std::cmp::Reverse(size));
        for (index, size) in sizes.into_iter().take(max_omitted) {
            if total <= cap { break; }
            omitted[index] = true;
            total -= size;
        }
        if total > cap { return Err(St::SIZE_LIMIT); }
    }
    for (dep, omit) in deps.iter_mut().zip(omitted) {
        if !omit {
            let bytes = blobs.get(dep.get("cid")?.bytes()?).ok_or(St::RECORD_REJECTED)?;
            put_map(dep, "bytes", Value::Bytes(bytes.clone()))?;
        }
    }
    let raw = encode(&bundle)?;
    if raw.len() != total || raw.len() > cap { return Err(St::SIZE_LIMIT); }
    Ok(raw)
}

// A serving snapshot can share tens of MiB of physical pages with routing
// and validation. Detach that inventory only when its actual bytes change.
fn include_bundle_blob(blobs: &mut Arc<BTreeMap<Vec<u8>, Vec<u8>>>, bytes: &[u8]) -> Vec<u8> {
    let digest = cid(bytes);
    if blobs.get(&digest).map(Vec::as_slice) != Some(bytes) {
        Arc::make_mut(blobs).insert(digest.clone(), bytes.to_vec());
    }
    digest
}

fn regenerate_bundle(w: &mut World) -> cbor::Result<()> {
    let mut bundle = decode(&w.bundle)?;
    for (k, bytes) in [
        ("head_pointer", &w.pointer),
        ("control_head", &w.head),
        ("control_service_cert", &w.control_cert),
        ("cluster_genesis", &w.genesis),
        ("relay_set", &w.relay_set),
        ("crl", &w.crl),
    ] {
        put_map(&mut bundle, k, Value::Bytes(bytes.clone()))?;
    }
    put_map(
        &mut bundle,
        "cert_chains",
        Value::Array(
            w.chains
                .iter()
                .map(|(hs, op, role)| {
                    cbor::map(&[
                        ("peer_id", Value::Bytes(hs.clone())),
                        ("operator_cert", Value::Bytes(op.clone())),
                        ("role_cert", Value::Bytes(role.clone())),
                    ])
                })
                .collect(),
        ),
    )?;
    let body = open_body(&w.head)?;
    let run = w
        .blobs
        .get(body.get("run_object_cid")?.bytes()?)
        .ok_or(St::RECORD_REJECTED)?
        .clone();
    put_map(&mut bundle, "run_object", Value::Bytes(run))?;
    put_map(
        &mut bundle,
        "peer_records",
        Value::Array(w.peer_records.values().cloned().map(Value::Bytes).collect()),
    )?;
    put_map(
        &mut bundle,
        "successions",
        Value::Array(w.successions.iter().cloned().map(Value::Bytes).collect()),
    )?;
    let mut names: BTreeMap<Vec<u8>, String> = BTreeMap::new();
    let blobs = &mut w.blobs;
    for (record, bytes) in [
        ("head-pointer", &w.pointer),
        ("control-head", &w.head),
        ("control-service-cert", &w.control_cert),
        ("cluster-genesis", &w.genesis),
        ("relay-set", &w.relay_set),
        ("crl", &w.crl),
    ] {
        let c = include_bundle_blob(blobs, bytes);
        names.insert(c, record.into());
    }
    for (_, op, role) in &w.chains {
        for (rec, bytes) in [("operator-cert", op), ("role-cert", role)] {
            let c = include_bundle_blob(blobs, bytes);
            names.insert(c, rec.into());
        }
    }
    for row in open_body(&w.relay_set)?.get("entries")?.array()? {
        let role_cid = row.get("role_cert_cid")?.bytes()?;
        for c in row.get("certificates")?.array()? {
            let c = c.bytes()?.to_vec();
            if !blobs.contains_key(&c) {
                return Err(St::CERT_INVALID);
            }
            names.insert(
                c.clone(),
                if c == role_cid {
                    "role-cert"
                } else {
                    "operator-cert"
                }
                .into(),
            );
        }
    }
    for bytes in w.peer_records.values() {
        let c = include_bundle_blob(blobs, bytes);
        names.insert(c, "peer-record".into());
    }
    for bytes in &w.historical_certs {
        let c = include_bundle_blob(blobs, bytes);
        names.insert(c, "control-service-cert".into());
    }
    if w.successions.is_empty() {
        if let Some(ref grs) = w.genesis_relay_set {
            let c = include_bundle_blob(blobs, grs);
            names.insert(c, "relay-set".into());
        }
    }
    for bytes in &w.successions {
        let c = include_bundle_blob(blobs, bytes);
        names.insert(c, "lineage-succession".into());
        // The adapter needs the exact signed predecessor commitment on fresh
        // joins as well as local adoption; retained roots alone are no proof.
        let succession = open_body(bytes)?;
        names.insert(succession.get("predecessor_head_cid")?.bytes()?.to_vec(), "control-head".into());
    }
    let hb = decode(
        blobs
            .get(body.get("head_bundle_cid")?.bytes()?)
            .ok_or(St::RECORD_REJECTED)?,
    )?;
    for (field, rec) in [
        ("head_bundle_cid", "head-bundle"),
        ("run_object_cid", "run-object"),
        ("voter_list_cid", "voter-list"),
        ("policy_cid", "policy-copy"),
    ] {
        names.insert(body.get(field)?.bytes()?.to_vec(), rec.into());
    }
    for f in [
        "own_snapshot_cid",
        "home_snapshot_cid",
        "tile_snapshot_cid",
        "mbox_snapshot_cid",
        "participant_term_snapshot_cid",
        "fence_snapshot_cid",
        "xfer_snapshot_cid",
    ] {
        names
            .entry(body.get(f)?.bytes()?.to_vec())
            .or_insert("snapshot".into());
    }
    for (f, rec) in [
        ("snapshot_cid", "snapshot"),
        ("source_vector_cid", "source-vector"),
        ("dependency_vector_cid", "dependency-vector"),
    ] {
        names
            .entry(hb.get(f)?.bytes()?.to_vec())
            .or_insert(rec.into());
    }
    let policy = decode(
        blobs
            .get(body.get("policy_cid")?.bytes()?)
            .ok_or(St::RECORD_REJECTED)?,
    )?;
    names
        .entry(policy.get("orders_cid")?.bytes()?.to_vec())
        .or_insert("orders".into());
    for dep in decode(
        blobs
            .get(hb.get("dependency_vector_cid")?.bytes()?)
            .ok_or(St::RECORD_REJECTED)?,
    )?
    .array()?
    {
        names.insert(
            dep.get("cid")?.bytes()?.to_vec(),
            dep.get("record")?.text()?.into(),
        );
    }
    if blobs.keys().any(|c| !names.contains_key(c)) {
        Arc::make_mut(blobs).retain(|c, _| names.contains_key(c));
    }
    let mut deps = Vec::with_capacity(names.len());
    for (cid, record) in names {
        let raw = blobs.get(&cid).ok_or(St::RECORD_REJECTED)?;
        deps.push(cbor::map(&[
            ("cid", Value::Bytes(cid)),
            ("record", Value::Text(record)),
            ("byte_len", Value::Uint(raw.len() as u64)),
        ]));
    }
    deps.sort_by_key(|row| encode(row.get("cid").unwrap()).unwrap());
    put_map(&mut bundle, "dependencies", Value::Array(deps))?;
    let raw = with_inline_bodies(bundle, blobs, BUNDLE_CAP, FETCH_CAP)?;
    w.bundle = raw.into();
    Ok(())
}

struct TrustParts {
    control: ControlAuthority,
    chain: LineageChain,
    roles: Vec<CertifiedRole>,
    set: ValidatedRelaySet,
    crl: pxp2p::parallax_trust::Revocations,
}

fn control_pubkey(cert: &[u8], root: &[u8; 32]) -> cbor::Result<[u8; 32]> {
    let doc = verify("control-service-cert", cert, |_| Some(*root))?;
    let b = doc.body.get("subject_pubkey")?.bytes()?;
    b.try_into().map_err(|_| St::CERT_INVALID)
}

fn build_trust(w: &World, root: &[u8; 32], now: u64) -> cbor::Result<TrustParts> {
    let chain = validate_lineage_chain(root, &w.genesis, &w.successions, &w.run_id)?;
    let crl_time = open_body(&w.head)?.get("time_unix_ms")?.uint()?;
    let cpk = control_pubkey(&w.control_cert, root)?;
    let crl = validate_crl(&w.crl, &cpk, root, chain.context(), crl_time, None)?;
    let control = validate_control_certificate(
        root,
        &w.control_cert,
        &chain.context().lineage_id,
        now,
        &crl,
    )?;
    let mut roles = Vec::new();
    for (hs, op, role) in closure_cert_chains(w, root)? {
        if let Ok(cert) =
            validate_role_certificate(root, &op, &role, &hs, &w.run_id, crl_time, &crl)
        {
            roles.push(cert);
        }
    }
    let set = validate_relay_set_with_genesis_set(
        &w.relay_set,
        &control,
        chain.context(),
        &roles,
        crl_time,
        &crl,
        Some(&chain),
        w.genesis_relay_set.as_deref(),
    )?;
    roles = w
        .chains
        .iter()
        .filter_map(|(hs, op, role)| {
            validate_role_certificate(root, op, role, hs, &w.run_id, now, &crl).ok()
        })
        .collect();
    Ok(TrustParts {
        control,
        chain,
        roles,
        set,
        crl,
    })
}

/// `legacy_trunk_home.outage.relay_loss_wait_s` (a positive integer) in a run object's body: the sealed
/// parameter that selects the recontact of relays after a long outage.
fn run_object_seals_relay_loss_wait(run: &Value) -> bool {
    run.get("legacy_trunk_home")
        .and_then(|home| home.get("outage"))
        .and_then(|outage| outage.get("relay_loss_wait_s"))
        .and_then(|v| v.uint())
        .is_ok_and(|n| n > 0)
}

/// The same question for the run object of the accepted head (its bytes are in the accepted closure,
/// named by the head's `run_object_cid`). Anything missing or unreadable: false.
fn world_seals_relay_loss_wait(w: &World) -> bool {
    let Ok(head) = open_body(&w.head) else {
        return false;
    };
    let Some(raw) = head
        .get("run_object_cid")
        .and_then(|v| v.bytes())
        .ok()
        .and_then(|cid| w.blobs.get(cid))
    else {
        return false;
    };
    open_body(raw).is_ok_and(|run| run_object_seals_relay_loss_wait(&run))
}

fn open_body(envelope: &[u8]) -> cbor::Result<Value> {
    let env = open_envelope(envelope)?;
    decode(env.get("body")?.bytes()?)
}

fn peer_validation<'a>(
    hs: &'a [u8],
    trust: &'a TrustParts,
    now: u64,
    capacity: &'a str,
    package: &'a PackagePolicy,
    w: &'a World,
) -> PeerValidation<'a> {
    PeerValidation {
        handshake: hs,
        context: trust.chain.context(),
        now,
        min_seq: w
            .peer_records
            .get(hs)
            .and_then(|e| open_body(e).ok())
            .and_then(|b| b.get("seq").and_then(|v| v.uint()).ok())
            .unwrap_or(1),
        expected_incarnation: None,
        relay_capacity_class: Some(capacity),
        stored: None,
        roles: &trust.roles,
        join_certificate: None,
        control: &trust.control,
        revocations: &trust.crl,
        fenced: BTreeSet::new(),
        rendezvous_enabled: w.rendezvous,
        protocol_min: w.protocol_min,
        protocol_max: w.protocol_max,
        package_policy: package,
    }
}

/// Production DHT/gossip judge. Cache is not a write. Reject is not a write.
fn judge_bytes(
    w: &World,
    root: &[u8; 32],
    now: u64,
    capacity: &str,
    evidence: &EquivocationTracker,
    key: &[u8],
    value: &[u8],
    stored: Option<&[u8]>,
) -> Verdict {
    let trust = match build_trust(w, root, now) {
        Ok(t) => t,
        Err(s) => return Verdict::Reject(s),
    };
    let hs_owned;
    let pv;
    let peer_key = std::str::from_utf8(key)
        .ok()
        .and_then(|k| k.strip_prefix("/parallax/peer/"));
    let peer_ref = if let Some(id) = peer_key {
        let pid: PeerId = match id.parse() {
            Ok(p) => p,
            Err(_) => return Verdict::Reject(St::CERT_INVALID),
        };
        hs_owned = pid.to_bytes();
        pv = peer_validation(&hs_owned, &trust, now, capacity, &w.package, w);
        Some(&pv)
    } else {
        None
    };
    let predecessors = predecessor_controls(w, root, &trust);
    let pred = predecessors.as_slice();
    let dht = DhtValidator {
        root,
        control: &trust.control,
        chain: &trust.chain,
        now,
        peer: peer_ref,
        predecessor_controls: pred,
        evidence,
        revocations: &trust.crl,
    };
    dht.validate(key, value, stored)
}

fn predecessor_controls(w: &World, root: &[u8; 32], trust: &TrustParts) -> Vec<ControlAuthority> {
    w.historical_certs
        .iter()
        .filter_map(|cert| {
            let body = open_body(cert).ok()?;
            let lineage = body.get("lineage_id").ok()?.text().ok()?;
            // B4.2.2: X1 checks the stored pointer's signing time against this
            // certificate; historical expiry does not erase an accepted floor.
            let start = body.get("not_before_unix_ms").ok()?.uint().ok()?;
            validate_control_certificate(root, cert, lineage, start, &trust.crl).ok()
        })
        .collect()
}

struct Pen {
    history: InvalidHistory,
    origin: Instant,
}

enum Phase {
    Contact,
    Live,
}

/// B4.5: one authenticated fetch owns its pointer, server and request slots.
#[derive(Default)]
struct LiveFetch {
    wait_peer: Option<OutboundRequestId>,
    wait_bundle: Option<OutboundRequestId>,
    pending_bundle: Option<Value>,
    wait_blob: HashMap<OutboundRequestId, Vec<u8>>,
    blob_rest: Vec<Vec<u8>>,
    fetch_bytes: usize,
    fetching_pointer: Option<Vec<u8>>,
    fetched_peer: Option<Vec<u8>>,
    server: Option<PeerId>,
}

struct Node {
    cfg: Cfg,
    seed: [u8; 32],
    seq: u64,
    local: PeerId,
    local_bytes: Vec<u8>,
    root: [u8; 32],
    capacity: String,
    swarm: libp2p::Swarm<Px>,
    shared: Arc<Mutex<Shared>>,
    phase: Phase,
    deadline: Instant,
    targets: Vec<(PeerId, Multiaddr)>,
    target_at: usize,
    strict: bool,
    tried_dial: bool,
    /// [DECISION] Earliest instant a failed local bind may be retried.
    redial_at: Option<Instant>,
    world: Option<World>,
    peer_env: Option<Vec<u8>>,
    floor: Option<HeadFloor>,
    evidence: EquivocationTracker,
    evidence_log: Vec<EvidenceRow>,
    head_quarantine: bool,
    bucket: Vec<BucketEntry>,
    routed: Vec<PeerId>,
    providers: BTreeMap<Vec<u8>, Vec<Vec<u8>>>,
    health: BTreeMap<Vec<u8>, (u64, Vec<u8>)>,
    penalties: HashMap<PeerId, Pen>,
    peer_ips: HashMap<PeerId, BTreeSet<std::net::IpAddr>>,
    peer_connections: HashMap<libp2p::swarm::ConnectionId, (PeerId, BTreeSet<std::net::IpAddr>)>,
    contact_sources: BTreeMap<Vec<u8>, Source>,
    contact_run: Option<String>,
    contact_error: Option<Fail>,
    evil: Option<Vec<u8>>,
    live: LiveFetch,
    candidate: Option<World>,
    schema_job: Option<tokio::task::JoinHandle<(WarmAction, cbor::Result<()>)>>,
    pending_warm: VecDeque<(
        Vec<u8>,
        BTreeSet<Vec<u8>>,
        Option<PeerId>,
        Option<Vec<u8>>,
        bool,
    )>,
    responders: BTreeMap<Vec<u8>, BTreeSet<PeerId>>,
    rejection_by_peer: BTreeMap<String, (u32, String, String, bool)>,
    failed_responders: BTreeSet<(Vec<u8>, PeerId)>,
    failed_retry: BTreeMap<(Vec<u8>, PeerId), (Instant, Duration)>,
    diverse_retry_at: Option<Instant>,
    head_sessions: HashMap<OutboundRequestId, PeerId>,
    completed_head_sessions: HashMap<OutboundRequestId, PeerId>,
    refresh_at: Instant,
    head_refresh_pending: bool,
    previous: Option<World>,
    gossip_on: bool,
    last_tick: Instant,
    /// Since when this live participant has had no valid relay peer record (None: it has one).
    recontact_since: Option<Instant>,
    /// When a recontacted relay first answered with a head other than the held one.
    recontact_news_at: Option<Instant>,
    gate: Gate,
}

/// Node side of the admission gate. Empty and unread unless the gate is on.
struct Gate {
    shared: Arc<GateShared>,
    /// Inbound connections: the peer and whether it was in the relay set when
    /// the connection was established (the routing and gossip grant).
    inbound: HashMap<libp2p::swarm::ConnectionId, (PeerId, bool)>,
    /// Budgets of connections that have been treated as a guest's.
    guests: HashMap<libp2p::swarm::ConnectionId, GuestBudget>,
    /// Connections to close once a refusal already queued has had time to leave.
    closing: HashMap<libp2p::swarm::ConnectionId, Instant>,
    door: admission::GuestDoor,
    refreshed: Instant,
}
impl Gate {
    fn new(shared: Arc<GateShared>) -> Self {
        Self {
            shared,
            inbound: HashMap::new(),
            guests: HashMap::new(),
            closing: HashMap::new(),
            door: admission::GuestDoor::default(),
            refreshed: Instant::now(),
        }
    }
}

/// The refusal a gated relay sends in place of a response.
fn gate_refusal(reason: &str) -> Vec<u8> {
    encode(&cbor::map(&[
        ("status", Value::Text(St::REFUSED_AUTH.to_string())),
        ("code", Value::Uint(St::REFUSED_AUTH as u64)),
        ("detail", Value::Text(admission::refusal_detail(reason))),
    ]))
    .unwrap_or_default()
}

/// The detail of a relay's admission refusal, if `bytes` is exactly one.
fn gate_refusal_detail(bytes: &[u8]) -> Option<String> {
    if bytes.len() > 256 {
        return None;
    }
    let doc = decode(bytes).ok()?;
    let Value::Map(fields) = &doc else { return None };
    if fields.len() != 3
        || doc.get("status").and_then(|v| v.text()).ok()? != St::REFUSED_AUTH.to_string()
        || doc.get("code").and_then(|v| v.uint()).ok()? != St::REFUSED_AUTH as u64
    {
        return None;
    }
    let detail = doc.get("detail").and_then(|v| v.text()).ok()?;
    detail.starts_with(admission::REFUSED_NOT_ADMITTED).then(|| detail.to_string())
}

/// Content ids of the bodies a served bundle leaves out.
fn bundle_omitted_bodies(bundle: &[u8]) -> Vec<Vec<u8>> {
    let Ok(doc) = decode_limited(bundle, BUNDLE_CAP) else { return Vec::new() };
    let Ok(rows) = doc.get("dependencies").and_then(|v| v.array()) else { return Vec::new() };
    rows.iter()
        .filter(|row| !row.has("bytes"))
        .filter_map(|row| row.get("cid").and_then(|v| v.bytes()).ok().map(|c| c.to_vec()))
        .collect()
}

fn rr(
    proto: &'static str,
    req: u64,
    resp: u64,
) -> request_response::cbor::Behaviour<CborBstr, CborBstr> {
    let codec = request_response::cbor::codec::Codec::<CborBstr, CborBstr>::default()
        .set_request_size_maximum(req)
        .set_response_size_maximum(resp);
    request_response::Behaviour::with_codec(
        codec,
        [(
            StreamProtocol::new(proto),
            request_response::ProtocolSupport::Full,
        )],
        request_response::Config::default().with_request_timeout(Duration::from_secs(10)),
    )
}

fn kad_record(key: &str, value: Vec<u8>) -> kad::Record {
    kad::Record::new(kad::RecordKey::new(&key), value)
}

#[cfg(test)]
fn build_swarm(
    kp: identity::Keypair,
    server: bool,
    root: [u8; 32],
    capacity: String,
    bootstrap: Option<(PeerId, Multiaddr)>,
) -> libp2p::Swarm<Px> {
    build_gated_swarm(kp, server, root, capacity, bootstrap, GateShared::new(false))
}

fn build_gated_swarm(
    kp: identity::Keypair,
    server: bool,
    root: [u8; 32],
    capacity: String,
    bootstrap: Option<(PeerId, Multiaddr)>,
    gate: Arc<GateShared>,
) -> libp2p::Swarm<Px> {
    let swarm = SwarmBuilder::with_existing_identity(kp)
        .with_tokio()
        .with_tcp(
            tcp::Config::default(),
            noise::Config::new,
            yamux::Config::default,
        )
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("tcp: {e}")))
        .with_behaviour(|k| {
            let mut kcfg = kad::Config::new(StreamProtocol::new(PROTO_KAD));
            kcfg.set_query_timeout(Duration::from_secs(10));
            kcfg.set_record_filtering(kad::StoreInserts::FilterBoth);
            kcfg.set_kbucket_inserts(kad::BucketInserts::Manual);
            kcfg.set_caching(kad::Caching::Disabled);
            kcfg.set_replication_factor(std::num::NonZeroUsize::new(20).expect("k"));
            kcfg.set_parallelism(std::num::NonZeroUsize::new(3).expect("alpha"));
            kcfg.set_replication_interval(None);
            kcfg.set_publication_interval(None);
            kcfg.set_periodic_bootstrap_interval(None);
            let mut kad = kad::Behaviour::with_config(
                k.public().to_peer_id(),
                MemoryStore::new(k.public().to_peer_id()),
                kcfg,
            );
            kad.set_mode(Some(if server {
                kad::Mode::Server
            } else {
                kad::Mode::Client
            }));
            let identify =
                identify::Behaviour::new(identify::Config::new(PROTO_ID.into(), k.public()));
            let gossip_cfg = gossipsub::ConfigBuilder::default()
                .heartbeat_interval(Duration::from_secs(1))
                .duplicate_cache_time(Duration::from_secs(120))
                .flood_publish(false)
                .mesh_n(6)
                .mesh_n_low(4)
                .mesh_n_high(8)
                .mesh_outbound_min(2)
                .gossip_lazy(6)
                .max_transmit_size(65536)
                .validation_mode(gossipsub::ValidationMode::Strict)
                .validate_messages()
                .build()
                .expect("gossipsub config");
            let mut gossip = gossipsub::Behaviour::new(
                gossipsub::MessageAuthenticity::Signed(k.clone()),
                gossip_cfg,
            )
            .expect("gossipsub");
            let b4 = GossipParameters::b4();
            if let Err(e) = gossip.with_peer_score(b4.peer_score(), b4.thresholds()) {
                fail(St::REFUSED_STATE, &format!("peer score: {e}"));
            }
            Px {
                kad: RelayOnly::new(kad, gate.clone()),
                identify,
                peer_rr: rr(PROTO_PEER, 1024, 16 * 1024),
                stock_rr: rr(PROTO_STOCK, 1024, 16 * 1024),
                bootstrap_rr: rr(PROTO_BOOT, 1024, BUNDLE_CAP as u64),
                head_rr: rr(PROTO_HEAD, 4096, 64 * 1024),
                blob_rr: rr(PROTO_BLOB, 128, BUNDLE_CAP as u64),
                gossip: RelayOnly::new(gossip, gate.clone()),
                ping: ping::Behaviour::new(
                    ping::Config::new().with_interval(Duration::from_secs(30)),
                ),
                autonat: (if server {
                    Some(autonat::Behaviour::new(
                        k.public().to_peer_id(),
                        autonat::Config {
                            use_connected: false,
                            ..Default::default()
                        },
                    ))
                } else {
                    None
                })
                .into(),
                dial_guard: DialGuard {
                    server,
                    root,
                    capacity: capacity.clone(),
                    world: None,
                    head_candidate: None,
                    bootstrap: bootstrap.clone(),
                    recontact: Vec::new(),
                },
                limits: libp2p::connection_limits::Behaviour::new({
                    let max_total: u32 = std::env::var("PARALLAX_P2P_MAX_CONNECTIONS")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .filter(|&v| v >= 1 && v <= 65536)
                        .unwrap_or(256);
                    let max_per_peer: u32 = std::env::var("PARALLAX_P2P_MAX_CONNECTIONS_PER_PEER")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .filter(|&v| v >= 1 && v <= 64)
                        .unwrap_or(4);
                    libp2p::connection_limits::ConnectionLimits::default()
                        .with_max_established_per_peer(Some(max_per_peer))
                        .with_max_established(Some(max_total))
                }),
            }
        })
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("behaviour: {e}")))
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
        .build();
    swarm
}

fn parse_pinned(addr: &str) -> Result<(PeerId, Multiaddr), Fail> {
    let ma: Multiaddr = addr
        .parse()
        .map_err(|_| ferr(St::CERT_INVALID, "bootstrap multiaddr"))?;
    let pid = ma.iter().find_map(|p| match p {
        Protocol::P2p(id) => Some(id),
        _ => None,
    });
    // [DECISION] A bootstrap without /p2p/<PeerId> is refused and not dialed.
    // Bare dial would adopt whoever answered (W06).
    let pid = pid.ok_or_else(|| ferr(St::CERT_INVALID, "bootstrap missing /p2p/PeerId"))?;
    Ok((pid, ma))
}

/// [DECISION] Bootstrap transport rows (cert chains, dependency entries) are not
/// versioned records. `require_fields` demands `v`, so they use this check.
fn need_fields(v: &Value, required: &[&str], optional: &[&str]) -> cbor::Result<()> {
    let Value::Map(m) = v else {
        return Err(St::RECORD_REJECTED);
    };
    if required.iter().any(|k| !m.contains_key(*k)) {
        return Err(St::MISSING_FIELD);
    }
    if m.keys()
        .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err(St::UNKNOWN_FIELD);
    }
    Ok(())
}

fn cited(head_body: &Value, bundle_body: &Value) -> cbor::Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for k in [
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
        "head_bundle_cid",
    ] {
        out.push(head_body.get(k)?.bytes()?.to_vec());
    }
    for k in ["snapshot_cid", "source_vector_cid", "dependency_vector_cid"] {
        out.push(bundle_body.get(k)?.bytes()?.to_vec());
    }
    Ok(out)
}

fn inspect_dependencies(
    bundle: &mut Value,
    mut inline: impl FnMut(Vec<u8>, &mut Vec<u8>),
) -> Result<Vec<(usize, Vec<u8>)>, Fail> {
    let Value::Map(fields) = bundle else { return Err(ferr(St::RECORD_REJECTED, "dependencies")); };
    let Some(Value::Array(deps)) = fields.get_mut("dependencies") else {
        return Err(ferr(St::RECORD_REJECTED, "dependencies"));
    };
    cbor::check_iarray(deps, &["cid"], false).map_err(|s| ferr(s, "dependencies order"))?;
    let mut missing = Vec::new();
    for (index, d) in deps.iter_mut().enumerate() {
        need_fields(d, &["cid", "record", "byte_len"], &["bytes"])
            .map_err(|s| ferr(s, "dependency"))?;
        let c = must_bytes(d, "cid")?;
        let n = d
            .get("byte_len")
            .and_then(|v| v.uint())
            .map_err(|s| ferr(s, "byte_len"))? as usize;
        if n > BUNDLE_CAP {
            return Err(ferr(St::SIZE_LIMIT, "dependency"));
        }
        let rec = d
            .get("record")
            .and_then(|v| v.text())
            .map_err(|s| ferr(s, "record"))?;
        if rec.is_empty() {
            return Err(ferr(St::RECORD_REJECTED, "dependency record"));
        }
        let Value::Map(fields) = d else { return Err(ferr(St::RECORD_REJECTED, "dependency")); };
        if let Some(value) = fields.get_mut("bytes") {
            let Value::Bytes(b) = value else { return Err(ferr(St::RECORD_REJECTED, "bytes")); };
            if b.len() != n || cid(b) != c {
                return Err(ferr(St::RECORD_REJECTED, "dependency hash"));
            }
            inline(c, b);
        } else {
            missing.push((index, c));
        }
    }
    if missing.len() > FETCH_CAP {
        return Err(ferr(St::SIZE_LIMIT, "fetch count"));
    }
    Ok(missing)
}

fn take_complete_inventory(bundle: &mut Value) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, Fail> {
    let mut blobs = BTreeMap::new();
    // The remaining adoption checks read the descriptor metadata and look
    // up each verified body in this map. Keep one owner of the page bytes.
    let missing = inspect_dependencies(bundle, |key, bytes| {
        blobs.insert(key, std::mem::take(bytes));
    })?;
    if !missing.is_empty() {
        return Err(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
    }
    Ok(blobs)
}

fn merge_predecessor_inventory(
    current: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    previous: &BTreeMap<Vec<u8>, Vec<u8>>,
) -> Result<(), Fail> {
    for (key, bytes) in previous {
        if let Some(verified) = current.get(key) {
            if verified != bytes {
                return Err(ferr(St::RECORD_REJECTED, "predecessor inventory bytes"));
            }
        } else {
            current.insert(key.clone(), bytes.clone());
        }
    }
    Ok(())
}

enum AdoptionInput<'a> {
    Wire(&'a [u8]),
    /// This node's own accepted bundle, read back from its volume at start.
    /// No server presents it: see the two places in `adopt_bundle` that ask.
    Restored(&'a [u8]),
    Received(&'a [u8], [Option<&'a World>; 2]),
    Publication(&'a [u8], Arc<BTreeMap<Vec<u8>, Vec<u8>>>),
}

impl<'a> AdoptionInput<'a> {
    fn open(&mut self) -> Result<(&'a [u8], Value), Fail> {
        let cap = BUNDLE_CAP * (FETCH_CAP + 1);
        match self {
            Self::Wire(raw) | Self::Restored(raw) | Self::Received(raw, _) => {
                let bundle = decode_limited(raw, cap).map_err(|s| ferr(s, "bundle cbor"))?;
                Ok((*raw, bundle))
            }
            Self::Publication(raw, blobs) => {
                // Persist the original bounded serving form. All owning checks
                // below see the complete inventory, including out-of-line bodies.
                let mut bundle = decode_limited(raw, BUNDLE_CAP)
                    .map_err(|s| ferr(s, "bundle cbor"))?;
                let Value::Map(fields) = &mut bundle else {
                    return Err(ferr(St::RECORD_REJECTED, "bundle"));
                };
                let Some(Value::Array(deps)) = fields.get_mut("dependencies") else {
                    return Err(ferr(St::RECORD_REJECTED, "dependencies"));
                };
                let blobs = Arc::make_mut(blobs);
                for dep in deps {
                    let cid = must_bytes(dep, "cid")?;
                    let bytes = blobs.get_mut(&cid)
                        .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?;
                    // Persisted inline bytes must agree with the candidate we verify.
                    if let Ok(inline) = dep.get("bytes") {
                        if inline.bytes().ok() != Some(bytes.as_slice()) {
                            return Err(ferr(St::RECORD_REJECTED, "inline publication body"));
                        }
                    }
                    put_map(dep, "bytes", Value::Bytes(std::mem::take(bytes)))
                        .map_err(|s| ferr(s, "dependency"))?;
                }
                cbor::check_encoded_limit(&bundle, cap).map_err(|s| ferr(s, "bundle"))?;
                Ok((*raw, bundle))
            }
        }
    }
}

fn peer_record_seq(env: &[u8]) -> u64 {
    open_body(env)
        .and_then(|b| b.get("seq").and_then(|v| v.uint()))
        .unwrap_or(0)
}

/// The time at which the server's record of a bundle read back at start is
/// checked. Everything in that bundle is checked at the time of its head. The
/// server's record may have been signed after it (the node fetched the same
/// head again from a server that had renewed its record, and stored that), so
/// it is checked at the time it was signed, and never later than this clock.
fn restored_record_time(env: &[u8], head_time: u64) -> u64 {
    open_body(env)
        .and_then(|b| b.get("time_unix_ms").and_then(|v| v.uint()))
        .map_or(head_time, |signed| signed.min(now_ms()).max(head_time))
}

fn adopt_bundle(
    mut input: AdoptionInput<'_>,
    root: &[u8; 32],
    now: u64,
    capacity: &str,
    served_by: &BTreeSet<Vec<u8>>,
    floor: Option<&HeadFloor>,
    evidence: &mut EquivocationTracker,
    evidence_log: &mut Vec<EvidenceRow>,
    volume: &Path,
    prior: &BTreeMap<Vec<u8>, Vec<u8>>,
    previous: Option<&World>,
    server_hs: &[u8],
    fetched_peer: Option<&[u8]>,
) -> Result<World, Fail> {
    let restored = matches!(input, AdoptionInput::Restored(_));
    let (raw, mut bundle) = input.open()?;
    let chains = bundle
        .get("cert_chains")
        .and_then(|v| v.array())
        .map_err(|_| ferr(St::CERT_INVALID, "cert chain missing"))?;
    cbor::check_iarray(chains, &["peer_id"], false).map_err(|s| ferr(s, "cert_chains"))?;
    let mut chain_for_server = None;
    let mut all_chains = Vec::new();
    for row in chains {
        need_fields(row, &["peer_id", "operator_cert", "role_cert"], &[])
            .map_err(|s| ferr(s, "cert chain"))?;
        let hs = must_bytes(row, "peer_id")?;
        let op = must_bytes(row, "operator_cert")?;
        let role = must_bytes(row, "role_cert")?;
        if hs == server_hs {
            chain_for_server = Some((op.clone(), role.clone()));
        }
        all_chains.push((hs, op, role));
    }
    let peer_rows = bundle
        .get("peer_records")
        .and_then(|v| v.array())
        .map_err(|_| ferr(St::RECORD_REJECTED, "peer_records"))?;
    let mut peer_records = BTreeMap::new();
    for row in peer_rows {
        let env = row.bytes().map_err(|s| ferr(s, "peer record"))?.to_vec();
        let body = open_body(&env).map_err(|s| ferr(s, "peer record body"))?;
        let hs = body
            .get("peer_id")
            .and_then(|v| v.bytes())
            .map_err(|s| ferr(s, "peer_id"))?
            .to_vec();
        peer_records.insert(hs, env);
    }
    let server_peer = peer_records
        .get(server_hs)
        .cloned()
        .ok_or_else(|| session_ferr(St::CERT_INVALID, "server peer record missing"))?;
    if let Some(fetched) = fetched_peer {
        if fetched != server_peer.as_slice() {
            return Err(session_ferr(
                St::RECORD_REJECTED,
                "fetched peer record != bundle",
            ));
        }
    }
    let (op, role) =
        chain_for_server.ok_or_else(|| session_ferr(St::CERT_INVALID, "cert chain missing"))?;
    validate_provisional_bootstrap(root, &op, &role, &server_peer, server_hs, now, false)
        .map_err(|s| session_ferr(s, "provisional bootstrap"))?;
    // CERT_INVALID precedes WITHHELD. A missing head after a good cert is WITHHELD.
    if !bundle.has("control_head") || !bundle.has("cluster_genesis") {
        return Err(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
    }
    let head = bundle
        .get("control_head")
        .unwrap()
        .bytes()
        .map_err(|s| ferr(s, "control_head"))?
        .to_vec();
    let pointer = bundle
        .get("head_pointer")
        .and_then(|v| v.bytes())
        .map_err(|_| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?
        .to_vec();
    let genesis = bundle
        .get("cluster_genesis")
        .unwrap()
        .bytes()
        .map_err(|s| ferr(s, "genesis"))?
        .to_vec();
    let control_cert = bundle
        .get("control_service_cert")
        .and_then(|v| v.bytes())
        .map_err(|_| ferr(St::CERT_INVALID, "control cert"))?
        .to_vec();
    let relay_set = bundle
        .get("relay_set")
        .and_then(|v| v.bytes())
        .map_err(|s| ferr(s, "relay_set"))?
        .to_vec();
    let crl_env = bundle
        .get("crl")
        .and_then(|v| v.bytes())
        .map_err(|s| ferr(s, "crl"))?
        .to_vec();
    let successions = bundle
        .get("successions")
        .and_then(|v| v.array())
        .map_err(|s| ferr(s, "successions"))?
        .iter()
        .map(|v| v.bytes().map(|b| b.to_vec()))
        .collect::<cbor::Result<Vec<_>>>()
        .map_err(|s| ferr(s, "succession"))?;
    let mut blobs = take_complete_inventory(&mut bundle)?;
    let head_body = open_body(&head).map_err(|s| ferr(s, "head body"))?;
    let bundle_cid = head_body
        .get("head_bundle_cid")
        .and_then(|v| v.bytes())
        .map_err(|s| ferr(s, "head_bundle_cid"))?;
    let bundle_body = decode(
        blobs
            .get(bundle_cid)
            .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?,
    )
    .map_err(|s| ferr(s, "head bundle"))?;
    let need = cited(&head_body, &bundle_body).map_err(|s| ferr(s, "cited"))?;
    for c in &need {
        if !blobs.contains_key(c) {
            return Err(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
        }
    }
    // B4.5.2: inline fields never replace the complete declared inventory.
    let listed: BTreeSet<Vec<u8>> = bundle
        .get("dependencies")
        .and_then(|v| v.array())
        .map_err(|s| ferr(s, "inventory"))?
        .iter()
        .map(|d| d.get("cid").and_then(|v| v.bytes()).map(|c| c.to_vec()))
        .collect::<cbor::Result<_>>()
        .map_err(|s| ferr(s, "inventory"))?;
    let mut inventory = need.clone();
    for field in [
        "head_pointer",
        "control_head",
        "relay_set",
        "run_object",
        "crl",
        "control_service_cert",
        "cluster_genesis",
    ] {
        let bytes = bundle
            .get(field)
            .and_then(|v| v.bytes())
            .map_err(|s| ferr(s, field))?;
        inventory.push(cid(bytes));
        if blobs.get(&cid(bytes)).map(|b| b.as_slice()) != Some(bytes) {
            return Err(ferr(St::RECORD_REJECTED, "inline/inventory bytes"));
        }
    }
    for bytes in &successions {
        inventory.push(cid(bytes));
    }
    for bytes in peer_records.values() {
        inventory.push(cid(bytes));
    }
    for (_, op, role) in &all_chains {
        inventory.push(cid(op));
        inventory.push(cid(role));
    }
    let policy_body = decode(
        blobs
            .get(&must_bytes(&head_body, "policy_cid")?)
            .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?,
    )
    .map_err(|s| ferr(s, "policy"))?;
    inventory.push(must_bytes(&policy_body, "orders_cid")?);
    let dv = decode(
        blobs
            .get(&must_bytes(&bundle_body, "dependency_vector_cid")?)
            .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?,
    )
    .map_err(|s| ferr(s, "dependencies"))?;
    for row in dv.array().map_err(|s| ferr(s, "dependencies"))? {
        inventory.push(must_bytes(row, "cid")?);
    }
    if inventory.iter().any(|c| !listed.contains(c)) {
        return Err(ferr(St::RECORD_REJECTED, "incomplete inventory"));
    }
    if let Some(old) = previous {
        merge_predecessor_inventory(&mut blobs, &old.blobs)?;
    }
    let run_id = head_body
        .get("run_id")
        .and_then(|v| v.text())
        .map_err(|s| ferr(s, "run_id"))?
        .to_string();
    // Policy / protocol hints. Absence of rendezvous_enabled means off (B4.8).
    let policy_cid = must_bytes(&head_body, "policy_cid")?;
    let policy = decode(
        blobs
            .get(&policy_cid)
            .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?,
    )
    .map_err(|s| ferr(s, "policy"))?;
    let mut packages = BTreeMap::new();
    // [DECISION] PolicyCopy has no served-token clock. Clock 0 keeps a package
    // with valid_from_token > 0 at PACKAGE_NOT_YET_VALID.
    if policy.has("packages") {
        let rows = policy
            .get("packages")
            .and_then(|v| v.array())
            .map_err(|s| ferr(s, "packages"))?;
        for row in rows {
            need_fields(row, &["digest", "valid_from_token"], &[])
                .map_err(|s| ferr(s, "package"))?;
            let d = must_bytes(row, "digest")?;
            let from = row
                .get("valid_from_token")
                .and_then(|v| v.uint())
                .map_err(|s| ferr(s, "valid_from_token"))?;
            packages.insert(d, from);
        }
    }
    let package = PackagePolicy {
        packages,
        revoked: policy
            .get("packages_revoked")
            .and_then(|v| v.array())
            .map_err(|s| ferr(s, "revoked packages"))?
            .iter()
            .map(|v| v.bytes().map(|b| b.to_vec()))
            .collect::<cbor::Result<_>>()
            .map_err(|s| ferr(s, "revoked packages"))?,
        served_token_clock: Some(0),
    };
    let rendezvous = policy
        .get("rendezvous_enabled")
        .ok()
        .and_then(|v| v.boolean().ok())
        .unwrap_or(false);
    if rendezvous {
        return Err(ferr(St::ROLE_DENIED, "D8_DISABLED"));
    }
    let run_cid = must_bytes(&head_body, "run_object_cid")?;
    let run_bytes = blobs
        .get(&run_cid)
        .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?;
    let run_body = verify("run-object", run_bytes, |_| {
        control_pubkey(&control_cert, root).ok()
    })
    .map_err(|s| ferr(s, "run-object"))?;
    pxp2p::parallax_trust::join_cert_max_lifetime_from_run_object(&run_body.body)
        .map_err(|s| ferr(s, "run-object"))?;
    let protocol_min = run_body
        .body
        .get("protocol_version_min")
        .ok()
        .and_then(|v| v.uint().ok())
        .unwrap_or(1);
    let protocol_max = run_body
        .body
        .get("protocol_version_max")
        .ok()
        .and_then(|v| v.uint().ok())
        .unwrap_or(1);
    let mut exact_servers = served_by.clone();
    if let AdoptionInput::Received(_, history) = input {
        // A session observed on another head supplies no diversity here. Use
        // the original head from this same bounded canonical inventory. The
        // live certificate and peer-record checks below still filter every ID.
        for source in history.into_iter().flatten() {
            if source.head == head {
                exact_servers.extend(source.served_by.iter().cloned());
            }
        }
    }
    let mut world = World {
        bundle: Arc::from(raw),
        validated: None,
        historical_certs: previous
            .map(|w| {
                let mut certs = w.historical_certs.clone();
                if w.control_cert != control_cert && !certs.contains(&w.control_cert) {
                    certs.push(w.control_cert.clone());
                }
                certs
            })
            .unwrap_or_default(),
        served_by: exact_servers,
        genesis_relay_set: previous.and_then(|w| w.genesis_relay_set.clone()),
        control_cert,
        genesis,
        successions,
        relay_set,
        crl: crl_env,
        head: head.clone(),
        pointer: pointer.clone(),
        chains: all_chains,
        peer_records,
        blobs: Arc::new(blobs),
        run_id,
        single_operator: false,
        package,
        protocol_min,
        protocol_max,
        rendezvous,
        floor: HeadFloor {
            run_genesis_id: String::new(),
            lineage_id: String::new(),
            generation: 0,
            seq: 0,
            head_cid: Vec::new(),
        },
    };
    for dep in bundle
        .get("dependencies")
        .and_then(|v| v.array())
        .map_err(|s| ferr(s, "dependencies"))?
    {
        if dep.get("record").and_then(|v| v.text()).ok() == Some("control-service-cert") {
            if let Some(bytes) = world.blobs.get(&must_bytes(dep, "cid")?) {
                if bytes != &world.control_cert
                    && !world.historical_certs.contains(bytes)
                    && control_pubkey(bytes, root).is_ok()
                {
                    world.historical_certs.push(bytes.clone());
                }
            }
        }
        if dep.get("record").and_then(|v| v.text()).ok() == Some("relay-set") {
            if let Some(bytes) = world.blobs.get(&must_bytes(dep, "cid")?) {
                if open_body(bytes)
                    .and_then(|b| b.get("set_seq").and_then(|v| v.uint()))
                    .ok()
                    == Some(1)
                {
                    world.genesis_relay_set = Some(bytes.clone());
                }
            }
        }
    }
    if world.genesis_relay_set.is_none()
        && open_body(&world.relay_set)
            .and_then(|b| b.get("set_seq").and_then(|v| v.uint()))
            .ok()
            == Some(1)
    {
        world.genesis_relay_set = Some(world.relay_set.clone());
    }
    let trust = build_trust(&world, root, now).map_err(|s| ferr(s, "trust"))?;
    world.chains.retain(|(hs, op, role)| {
        validate_role_certificate(root, op, role, hs, &world.run_id, now, &trust.crl).is_ok()
    });
    // Validate every peer record. The server's record is mandatory. Others
    // that fail are dropped and must not enter the peer store (AT-2).
    let mut kept = BTreeMap::new();
    for (hs, env) in world.peer_records.clone() {
        if !trust.set.contains(&hs) {
            if hs == server_hs {
                return Err(ferr(St::NOT_IN_RELAY_SET, "server not in relay set"));
            }
            continue;
        }
        let checked_at = if restored && hs == server_hs {
            restored_record_time(&env, now)
        } else {
            now
        };
        let pv = peer_validation(&hs, &trust, checked_at, capacity, &world.package, &world);
        match validate_record(&env, &pv) {
            Ok(peer) => {
                let prior_seq = prior.get(&hs).and_then(|old| {
                    open_body(old)
                        .ok()
                        .and_then(|b| b.get("seq").and_then(|v| v.uint()).ok())
                        .map(|seq| (seq, old.as_slice()))
                });
                if let Err(s) = pxp2p::parallax_trust::check_sequence(
                    peer.sequence().map_err(|s| ferr(s, "seq"))?,
                    &env,
                    prior_seq,
                ) {
                    if hs == server_hs {
                        // A server that presents an older record of itself than
                        // the one this node knows is refused. A bundle read back
                        // at start is presented by nobody: this node accepted it,
                        // and has since cached a newer record of that server
                        // without accepting a head that carries it. The bundle
                        // keeps the record it was accepted with; the cache keeps
                        // the newer one (`finish_adopt` never lowers it).
                        if !(restored && s == St::SEQ_REGRESSION) {
                            return Err(ferr(s, "server sequence"));
                        }
                    } else {
                        if let Some(prev) = prior.get(&hs) {
                            if validate_record(prev, &pv).is_ok() {
                                kept.insert(hs.clone(), prev.clone());
                            }
                        }
                        continue;
                    }
                }
                kept.insert(hs, env);
            }
            Err(s) if hs == server_hs => return Err(session_ferr(s, "server peer record")),
            Err(_) => {}
        }
    }
    world.peer_records = kept;
    // B4.6: only currently certified relays with a valid signed record can
    // contribute authenticated-session diversity for these exact head bytes.
    world
        .served_by
        .retain(|peer| world.peer_records.contains_key(peer));
    let schemas = Stage1Schemas::new(&world, root, volume).map_err(|s| ferr(s, "schema keys"))?;
    let scoped_schemas = schemas.scoped();
    for dep in bundle
        .get("dependencies")
        .and_then(|v| v.array())
        .map_err(|s| ferr(s, "dependencies"))?
    {
        let record = dep
            .get("record")
            .and_then(|v| v.text())
            .map_err(|s| ferr(s, "record"))?;
        let bytes = world
            .blobs
            .get(&must_bytes(dep, "cid")?)
            .ok_or_else(|| ferr(St::RETRY_UNAVAILABLE, "WITHHELD"))?;
        scoped_schemas
            .validate_dependency(record, bytes)
            .map_err(|s| ferr(s, format!("dependency schema {record}")))?;
    }
    let pk = control_pubkey(&world.control_cert, root).map_err(|s| ferr(s, "control pubkey"))?;
    if previous.is_none() {
        replay_evidence(volume, evidence_log, evidence, &schemas.keys)?;
    }
    let pointer_doc =
        verify("head-pointer", &pointer, |_| Some(pk)).map_err(|s| ferr(s, "head pointer"))?;
    evidence_in_window(&pointer_doc, floor).map_err(|s| ferr(s, "retained history"))?;
    absorb_evidence(volume, evidence_log, evidence, &pointer_doc)?;
    let head_doc =
        verify("control-head", &head, |_| Some(pk)).map_err(|s| ferr(s, "control head"))?;
    absorb_evidence(volume, evidence_log, evidence, &head_doc)?;
    pxp2p::parallax_trust::validate_head_pointer(
        &pointer,
        &trust.control,
        &trust.chain,
        now,
        floor,
    )
    .map_err(|s| ferr(s, "pointer"))?;
    if pointer_doc
        .body
        .get("head_cid")
        .and_then(|v| v.bytes())
        .map_err(|s| ferr(s, "pointer cid"))?
        != cid(&head)
        || pointer_doc
            .body
            .get("seq")
            .map_err(|s| ferr(s, "pointer seq"))?
            != head_doc.body.get("seq").map_err(|s| ferr(s, "head seq"))?
    {
        return Err(ferr(St::RECORD_REJECTED, "pointer head match"));
    }
    // A1 rc2 coherence checks supplement the X1 receiver boundary.
    let voter = open_body(
        world
            .blobs
            .get(&must_bytes(&head_doc.body, "voter_list_cid")?)
            .ok_or_else(|| ferr(St::RECORD_REJECTED, "voters"))?,
    )
    .map_err(|s| ferr(s, "voters"))?;
    let gen = open_body(&world.genesis).map_err(|s| ferr(s, "genesis"))?;
    for k in ["cluster_id", "etcd_cluster_id"] {
        if voter.get(k).map_err(|s| ferr(s, k))? != gen.get(k).map_err(|s| ferr(s, k))? {
            return Err(ferr(St::RECORD_REJECTED, "voter cluster"));
        }
    }
    if voter.get("seq").map_err(|s| ferr(s, "voter seq"))?
        != head_doc.body.get("seq").map_err(|s| ferr(s, "seq"))?
    {
        return Err(ferr(St::RECORD_REJECTED, "voter seq"));
    }
    scoped_schemas
        .validate("cluster-genesis", &gen)
        .map_err(|s| ferr(s, "genesis schema"))?;
    scoped_schemas
        .validate(
            "orders",
            &decode(
                world
                    .blobs
                    .get(&must_bytes(&policy, "orders_cid")?)
                    .ok_or_else(|| ferr(St::RECORD_REJECTED, "orders"))?,
            )
            .map_err(|s| ferr(s, "orders"))?,
        )
        .map_err(|s| ferr(s, "orders schema"))?;
    let result = validate_control_head(
        &head,
        &HeadValidation {
            root,
            control: &trust.control,
            chain: &trust.chain,
            now,
            floor,
            previous: previous.and_then(|w| w.validated.as_ref()),
            relay_set: &trust.set,
            served_by: &world.served_by,
            blobs: &world.blobs,
            schemas: &scoped_schemas,
            evidence,
        },
    );
    // A relay can serve a completely checked candidate before diversity
    // sessions exist. It is never marked adopted and its floor does not move.
    let validated = match result {
        Ok(v) => v,
        Err(St::DIVERSITY_UNMET) => {
            world.floor = HeadFloor {
                run_genesis_id: head_doc
                    .body
                    .get("run_genesis_id")
                    .and_then(|v| v.text())
                    .map_err(|s| ferr(s, "genesis id"))?
                    .into(),
                lineage_id: trust.chain.context().lineage_id.clone(),
                generation: trust.chain.generation(),
                seq: head_doc
                    .body
                    .get("seq")
                    .and_then(|v| v.uint())
                    .map_err(|s| ferr(s, "seq"))?,
                head_cid: cid(&head),
            };
            return Ok(world);
        }
        Err(s) => return Err(ferr(s, "control head")),
    };
    validate_pointer_head_match(&pointer_doc, &validated).map_err(|s| ferr(s, "pointer match"))?;

    world.single_operator = validated.single_operator;
    world.floor = validated.floor.clone();
    world.validated = Some(validated);
    let _ = compare_head_floor(&world.floor, floor, &trust.chain);
    Ok(world)
}

impl Node {
    fn publication_base_matches(&self, base: Option<&[u8]>) -> bool {
        base.is_none_or(|expected| self.world.as_ref().is_some_and(|w| cid(&w.head) == expected))
    }

    fn dispatch_cmd(&mut self, cmd: Cmd) {
        if let Cmd::PublishHead {
            base_head_cid,
            pointer,
            head,
            blobs,
            reply,
        } = cmd
        {
            if self.schema_job.is_some() {
                let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "validation busy"));
                return;
            }
            let root = self.root;
            let cert = self.world.as_ref().map(|w| w.control_cert.clone());
            let signer = open_envelope(&head).ok().and_then(|env| {
                env.get("signer_key_id")
                    .and_then(|v| v.bytes())
                    .ok()
                    .map(|v| v.to_vec())
            });
            let root_id = cbor::kid(&root);
            let cert = blobs
                .iter()
                .map(|(_, b)| b)
                .filter(|b| candidate_for_signer(b, &root_id))
                .find(|b| {
                    control_pubkey(b, &root)
                        .ok()
                        .is_some_and(|pk| Some(cbor::kid(&pk)) == signer)
                })
                .cloned()
                .or(cert);
            if let Some(cert) = cert {
                if let Err(e) = self.observe_conflicts(&pointer, &head, &cert) {
                    self.quarantine_conflict();
                    let _ = reply.send(self.reply_status(e.status, &e.detail));
                    return;
                }
            }
            if !self.publication_base_matches(base_head_cid.as_deref()) {
                let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "publication base changed"));
                return;
            }
            let world = self.world.clone();
            let volume = self.cfg.volume.clone();
            let cmd = Cmd::PublishHead {
                base_head_cid,
                pointer: pointer.clone(),
                head: head.clone(),
                blobs: blobs.clone(),
                reply,
            };
            self.schema_job = Some(tokio::task::spawn_blocking(move || {
                let timing = Instant::now();
                let result = (|| -> cbor::Result<()> {
                    let mut w = world.ok_or(St::RETRY_UNAVAILABLE)?;
                    for (c, b) in blobs {
                        if cid(&b) != c {
                            return Err(St::RECORD_REJECTED);
                        }
                        w.blobs_mut().insert(c, b);
                    }
                    w.pointer = pointer;
                    w.head = head;
                    let body = open_body(&w.head)?;
                    w.crl = w
                        .blobs
                        .get(body.get("crl_cid")?.bytes()?)
                        .ok_or(St::RECORD_REJECTED)?
                        .clone();
                    w.relay_set = w
                        .blobs
                        .get(body.get("relay_set_cid")?.bytes()?)
                        .ok_or(St::RECORD_REJECTED)?
                        .clone();
                    // The command performs the full lineage and evidence checks after warming.
                    for bytes in w.blobs.values().filter(|b| candidate_for_signer(b, &root_id)) {
                        if let Ok(cert) = verify("control-service-cert", bytes, |_| Some(root)) {
                            if cert.body.get("lineage_id")?.text()?
                                == body.get("lineage_id")?.text()?
                            {
                                if w.control_cert != *bytes
                                    && !w.historical_certs.contains(&w.control_cert)
                                {
                                    w.historical_certs.push(w.control_cert.clone());
                                }
                                w.control_cert = bytes.clone();
                            }
                        }
                    }
                    let mut hops = BTreeMap::new();
                    for bytes in w.blobs.values().filter(|b| candidate_for_signer(b, &root_id)) {
                        if let Ok(doc) = verify("lineage-succession", bytes, |_| Some(root)) {
                            if doc.body.get("run_id")?.text()? == w.run_id {
                                hops.insert(doc.body.get("new_generation")?.uint()?, bytes.clone());
                            }
                        }
                    }
                    if !hops.is_empty() {
                        w.successions = hops.into_values().collect();
                    }
                    refresh_cert_chains(&mut w, &root)?;
                    regenerate_bundle(&mut w)?;
                    let (_, b) = AdoptionInput::Publication(&w.bundle, w.blobs)
                        .open().map_err(|e| e.status)?;
                    warm_decoded_bundle(&b, &root, &volume, false)
                })();
                if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
                    eprintln!("{}", json!({"event":"publication_warm_time", "elapsed_ms":timing.elapsed().as_millis()}));
                }
                (WarmAction::Publish(cmd), result)
            }));
        } else {
            self.cmd(cmd);
        }
    }

    fn finish_warm(
        &mut self,
        output: Result<(WarmAction, cbor::Result<()>), tokio::task::JoinError>,
    ) {
        self.schema_job = None;
        let (action, result) = output.unwrap_or_else(|_| fail(St::REFUSED_STATE, "schema worker"));
        match action {
            WarmAction::Local(raw) => match result {
                Ok(()) => self.warmed_local_bundle(raw),
                Err(s) => fail(s, "local closure schema"),
            },
            WarmAction::Candidate(raw) => match result {
                Ok(()) => self.warmed_candidate_bundle(raw),
                Err(s) => self.discard_candidate_mirror(ferr(s, "candidate closure schema")),
            },
            WarmAction::Received(bytes, served, server, fetched_peer, active_fetch) => {
                self.trace_fetch("warm_finished");
                // B4.6: a worker for a retired candidate cannot restore that head
                // or erase the newer responders collected during its validation.
                if active_fetch || self.candidate_bundle_matches(&bytes) {
                    match result {
                        Ok(()) => self.warmed_received_bundle_from(
                            bytes,
                            served,
                            server,
                            fetched_peer,
                            active_fetch,
                        ),
                        Err(s) => {
                            self.reject_checked_candidate(&bytes);
                            self.received_failed(ferr(s, "closure schema"), active_fetch);
                        }
                    }
                }
            }
            // Main command repeats authoritative checks; it must persist conflicts even on rejection.
            WarmAction::Publish(cmd) => match result {
                Ok(()) => self.cmd(cmd),
                Err(s) => {
                    if let Cmd::PublishHead { reply, .. } = cmd {
                        let _ = reply.send(self.reply_status(s, "publication schema"));
                    }
                }
            },
        }
        self.start_pending_warm();
        self.start_live_fetch();
    }

    fn start_pending_warm(&mut self) {
        if self.schema_job.is_none() {
            if let Some((bytes, served, server, fetched_peer, active_fetch)) =
                self.pending_warm.pop_front()
            {
                self.validate_received_bundle_from(
                    bytes,
                    served,
                    server,
                    fetched_peer,
                    active_fetch,
                );
            }
        }
    }

    fn candidate_bundle_matches(&self, bytes: &[u8]) -> bool {
        self.candidate.as_ref().is_some_and(|w| {
            decode(bytes)
                .ok()
                .and_then(|b| {
                    b.get("control_head")
                        .ok()
                        .and_then(|v| v.bytes().ok())
                        .map(|h| h == w.head)
                })
                .unwrap_or(false)
        })
    }

    fn reject_checked_candidate(&mut self, bytes: &[u8]) {
        if self.candidate_bundle_matches(bytes) {
            self.clear_candidate();
        }
    }

    fn reply_status(&self, status: St, detail: &str) -> Reply {
        Reply::from_status(&status.to_string(), status as u32, detail)
    }

    fn sync_shared(&self) {
        self.gate_refresh_trusted();
        let live_roles = self
            .world
            .as_ref()
            .and_then(|w| build_trust(w, &self.root, now_ms()).ok())
            .map(|t| t.roles);
        let mut g = self.shared.lock().expect("shared");
        let previously_adopted = g.adopted;
        let mut notify_reader = false;
        g.role = match self.cfg.role {
            Role::Relay => "relay".into(),
            Role::Participant => "participant".into(),
        };
        g.peer_id = self.local.to_string();
        g.peer_seq = self.seq;
        g.peer_record_hex = hex::encode(self.serve_peer());
        g.autonat = g.autonat.clone();
        g.head_quarantine = self.head_quarantine;
        if let Some(w) = &self.world {
            g.adopted = w.validated.is_some();
            let checked = |raw: &[u8]| -> Option<Json> {
                let digest = cid(raw);
                if w.blobs.get(&digest).is_none_or(|stored| stored != raw) {
                    return None;
                }
                Some(json!({"cid_hex": hex::encode(digest), "bytes_hex": hex::encode(raw)}))
            };
            g.trust_anchors = (|| {
                let genesis = checked(&w.genesis)?;
                let cert = checked(&w.control_cert)?;
                let hops = w
                    .successions
                    .iter()
                    .map(|raw| checked(raw))
                    .collect::<Option<Vec<_>>>()?;
                Some(
                    json!({"cluster_genesis": genesis, "control_service_cert": cert, "successions": hops}),
                )
            })();
            g.served_by = w.served_by.iter().map(hex::encode).collect();
            g.head_time = open_body(&w.head)
                .and_then(|b| b.get("time_unix_ms").and_then(|v| v.uint()))
                .unwrap_or(0);
            g.single_operator = w.single_operator;
            g.floor_seq = self.floor.as_ref().map(|f| f.seq).unwrap_or(0);
            g.head_quarantine = self.head_quarantine;
            if self.head_quarantine {
                g.head_hex.clear();
                g.pointer_hex.clear();
            } else {
                let head_hex = hex::encode(&w.head);
                notify_reader = self.cfg.role == Role::Participant && g.adopted
                    && (!previously_adopted || g.head_hex != head_hex);
                g.head_hex = head_hex;
                g.pointer_hex = hex::encode(&w.pointer);
            }
            g.run_id = w.run_id.clone();
            g.replace_blobs(&w.blobs);
            g.relays = w
                .peer_records
                .iter()
                .filter(|(hs, _)| {
                    live_roles.as_ref().is_some_and(|roles| {
                        roles.iter().any(|role| role.peer_id() == hs.as_slice())
                    })
                })
                .map(|(hs, env)| {
                    let pid = PeerId::from_bytes(hs)
                        .map(|p| p.to_string())
                        .unwrap_or_default();
                    let addrs = open_body(env)
                        .ok()
                        .and_then(|b| {
                            let rows = b.get("multiaddrs").ok()?.array().ok()?.to_vec();
                            Some(rows)
                        })
                        .unwrap_or_default()
                        .iter()
                        .filter_map(|v| {
                            v.bytes().ok().and_then(|b| {
                                Multiaddr::try_from(b.to_vec()).ok().map(|m| m.to_string())
                            })
                        })
                        .collect();
                    let (health_seq, health_hex) = self
                        .health
                        .get(hs)
                        .map(|(s, e)| (*s, hex::encode(e)))
                        .unwrap_or((0, String::new()));
                    RelayView {
                        peer_id: pid,
                        peer_id_hex: hex::encode(hs),
                        addrs,
                        health_seq,
                        health_hex,
                        autonat: "unknown".into(),
                    }
                })
                .collect();
        }
        g.routing_peers = self.routed.len();
        g.routing_peer_ids = self.routed.iter().map(ToString::to_string).collect();
        g.routing_peer_ids.sort();
        drop(g);
        if notify_reader {
            notify_head_available(&self.cfg.volume);
        }
    }

    fn judge(&self, key: &str, value: &[u8], stored: Option<&[u8]>) -> Verdict {
        let Some(w) = &self.world else {
            return Verdict::Reject(St::RETRY_UNAVAILABLE);
        };
        let authority = verified_peerstore(&self.cfg.volume);
        let prior = key
            .strip_prefix("/parallax/peer/")
            .and_then(|s| s.parse::<PeerId>().ok())
            .and_then(|p| authority.get(&p.to_bytes()));
        let peer_stored = match (prior, stored) {
            (Some(prior), Some(stored)) => {
                let sequence = |env: &[u8]| {
                    open_body(env)
                        .ok()
                        .and_then(|b| b.get("seq").and_then(|v| v.uint()).ok())
                        .unwrap_or(0)
                };
                Some(if sequence(stored) > sequence(prior) {
                    stored
                } else {
                    prior.as_slice()
                })
            }
            (Some(prior), None) => Some(prior.as_slice()),
            (None, stored) => stored,
        };
        if key.starts_with("/parallax/v1/head/") && stored.is_some() {
            let against_adopted = judge_bytes(
                w,
                &self.root,
                now_ms(),
                &self.capacity,
                &self.evidence,
                key.as_bytes(),
                value,
                Some(&w.pointer),
            );
            if matches!(against_adopted, Verdict::Reject(_)) {
                return against_adopted;
            }
        }
        judge_bytes(
            w,
            &self.root,
            now_ms(),
            &self.capacity,
            &self.evidence,
            key.as_bytes(),
            value,
            peer_stored.or_else(|| {
                key.starts_with("/parallax/v1/head/")
                    .then_some(w.pointer.as_slice())
            }),
        )
    }

    fn on_record(
        &mut self,
        key: &kad::RecordKey,
        value: &[u8],
        stored: Option<Vec<u8>>,
        write: bool,
    ) {
        let key_s = String::from_utf8_lossy(key.as_ref()).into_owned();
        match self.judge(&key_s, value, stored.as_deref()) {
            Verdict::Accept | Verdict::Replace => {
                if let Some(id) = key_s
                    .strip_prefix("/parallax/peer/")
                    .and_then(|s| s.parse::<PeerId>().ok())
                {
                    let mut authority = verified_peerstore(&self.cfg.volume);
                    authority.insert(id.to_bytes(), value.to_vec());
                    save_peerstore(&self.cfg.volume, &authority);
                    if let Some(w) = self.world.as_mut() {
                        w.peer_records.insert(id.to_bytes(), value.to_vec());
                        if let Err(s) = regenerate_bundle(w) {
                            fail(s, "bundle regenerate");
                        }
                        persist_blobs(&self.cfg.volume, w)
                            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                        atomic_write(&self.cfg.volume.join("world.cbor"), &w.bundle)
                            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                    }
                    self.swarm.behaviour_mut().dial_guard.world = self
                        .world
                        .as_ref()
                        .filter(|w| w.validated.is_some())
                        .cloned();
                    self.sync_shared();
                } else if key_s.starts_with("/parallax/v1/head/")
                    && self.serving_world().is_none_or(|w| w.pointer != value)
                {
                    self.note_head_refresh();
                }
                if write {
                    let rec = kad::Record::new(key.clone(), value.to_vec());
                    let _ = RecordStore::put(self.swarm.behaviour_mut().kad.store_mut(), rec);
                }
            }
            Verdict::Cache => {
                // Caching::Disabled: a cache hit must not refresh expiry or rewrite.
            }
            Verdict::Reject(status) => {
                self.shared.lock().expect("shared").rejected_records += 1;
                if status == St::HEAD_EQUIVOCATION {
                    let adopted = self.world.as_ref().map(|w| w.pointer.clone());
                    for prev in stored.into_iter().chain(adopted) {
                        self.persist_pointer_conflict(key.as_ref(), value, &prev);
                    }
                }
            }
        }
    }

    /// Both pointer envelopes were authenticated. Persist them before the reject stands.
    fn persist_pointer_conflict(&mut self, key: &[u8], value: &[u8], stored: &[u8]) {
        let Some(cert) = self.world.as_ref().map(|w| w.control_cert.clone()) else {
            return;
        };
        let Ok(pk) = control_pubkey(&cert, &self.root) else {
            return;
        };
        let pair = {
            let Some(w) = self.world.as_ref() else {
                return;
            };
            let Ok(trust) = build_trust(w, &self.root, now_ms()) else {
                return;
            };
            let predecessors = predecessor_controls(w, &self.root, &trust);
            let dht = DhtValidator {
                root: &self.root,
                control: &trust.control,
                chain: &trust.chain,
                now: now_ms(),
                peer: None,
                predecessor_controls: &predecessors,
                evidence: &self.evidence,
                revocations: &trust.crl,
            };
            dht.equivocation_evidence(key, value, stored)
                .map(|e| (e.first, e.second))
        };
        let Some((first, second)) = pair else {
            return;
        };
        for bytes in [first, second] {
            if let Ok(doc) = verify("head-pointer", &bytes, |_| Some(pk)) {
                if evidence_in_window(&doc, self.floor.as_ref()).is_err() {
                    continue;
                }
                let _ = absorb_evidence(
                    &self.cfg.volume,
                    &mut self.evidence_log,
                    &mut self.evidence,
                    &doc,
                );
            }
        }
        self.quarantine_conflict();
    }

    fn account_route_restore(&mut self, victim: PeerId, restored: bool) {
        if !restored {
            self.swarm.behaviour_mut().kad.remove_peer(&victim);
            self.swarm.behaviour_mut().gossip.remove_explicit_peer(&victim);
            self.routed.retain(|p| *p != victim);
            self.bucket.retain(|e| e.peer != victim.to_bytes());
        }
    }

    fn apply_route_plan(&mut self, pid: PeerId, ma: Multiaddr, plan: RoutePlan) -> bool {
        if pid == self.local { return false; }
        // No await or swarm polling separates the snapshot, removal and insert.
        let victim = plan.remove.as_ref().and_then(|v| PeerId::from_bytes(v).ok());
        let removed = victim.and_then(|p| self.swarm.behaviour_mut().kad.remove_peer(&p));
        self.swarm.behaviour_mut().kad.remove_peer(&pid);
        let result = self.swarm.behaviour_mut().kad.add_address(&pid, ma);
        if result != kad::RoutingUpdate::Success {
            // Cancel pending insertions too; they must not bypass a later snapshot.
            self.swarm.behaviour_mut().kad.remove_peer(&pid);
            if let Some(victim) = victim {
                let mut restored = false;
                if let Some(entry) = removed {
                    for addr in entry.node.value.iter() {
                        restored |= self.swarm.behaviour_mut().kad.add_address(&victim, addr.clone())
                            == kad::RoutingUpdate::Success;
                    }
                }
                self.account_route_restore(victim, restored);
            }
            return false;
        }
        if let Some(victim) = victim {
            self.swarm.behaviour_mut().gossip.remove_explicit_peer(&victim);
            self.routed.retain(|p| *p != victim);
            self.bucket.retain(|e| e.peer != victim.to_bytes());
        }
        self.bucket.retain(|e| e.peer != plan.entry.peer);
        self.bucket.push(plan.entry);
        if !self.routed.contains(&pid) { self.routed.push(pid); }
        true
    }

    fn clear_routes(&mut self) {
        self.swarm.behaviour_mut().dial_guard.world = None;
        for pid in self.routed.drain(..) {
            self.swarm.behaviour_mut().kad.remove_peer(&pid);
            self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
            if let Some(autonat) = self.swarm.behaviour_mut().autonat.as_mut() {
                autonat.remove_server(&pid);
            }
        }
        self.bucket.clear();
        self.sync_shared();
    }

    fn insert_routes(&mut self) {
        let Some(world) = self.world.clone() else {
            self.clear_routes();
            return;
        };
        if world.validated.is_none() {
            self.clear_routes();
            return;
        }
        let now = now_ms();
        let trust = match build_trust(&world, &self.root, now) {
            Ok(t) => t,
            Err(_) => { self.clear_routes(); return; },
        };
        self.swarm.behaviour_mut().dial_guard.world = Some(world.clone());
        let peers: Vec<(Vec<u8>, Vec<u8>)> = world
            .peer_records
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let invalid: Vec<_> = self
            .swarm
            .connected_peers()
            .copied()
            .filter(|pid| {
                verified_peerstore(&self.cfg.volume).contains_key(&pid.to_bytes())
                    && !trust
                        .roles
                        .iter()
                        .any(|role| role.peer_id() == pid.to_bytes())
            })
            .collect();
        for pid in invalid {
            self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
            self.swarm.behaviour_mut().kad.remove_peer(&pid);
            let _ = self.swarm.disconnect_peer_id(pid);
        }
        let limits = match route_limits(&world) {
            Ok(limits) => limits,
            Err(_) => {
                for pid in self.routed.drain(..) {
                    self.swarm.behaviour_mut().kad.remove_peer(&pid);
                    self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
                }
                self.bucket.clear();
                self.sync_shared();
                return;
            }
        };
        let package = world.package.clone();
        let rendezvous = world.rendezvous;
        let pmin = world.protocol_min;
        let pmax = world.protocol_max;
        for (hs, env) in peers {
            if hs == self.local_bytes { continue; }
            if self.routed.iter().any(|p| p.to_bytes() == hs) {
                continue;
            }
            let pv = PeerValidation {
                handshake: &hs,
                context: trust.chain.context(),
                now,
                min_seq: 1,
                expected_incarnation: None,
                relay_capacity_class: Some(&self.capacity),
                stored: None,
                roles: &trust.roles,
                join_certificate: None,
                control: &trust.control,
                revocations: &trust.crl,
                fenced: BTreeSet::new(),
                rendezvous_enabled: rendezvous,
                protocol_min: pmin,
                protocol_max: pmax,
                package_policy: &package,
            };
            let validated = match validate_record(&env, &pv) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let addrs = validated.public_multiaddrs().unwrap_or_default();
            let pid = match PeerId::from_bytes(&hs) {
                Ok(p) => p,
                Err(_) => continue,
            };
            for addr in addrs {
                match route_plan(
                    &validated,
                    &hs,
                    &addr,
                    &trust.set,
                    &bucket_occupants(&self.local_bytes, &hs, &self.bucket),
                    now,
                    &trust.crl,
                    limits,
                ) {
                    Ok(plan) => {
                        if let Ok(ma) = Multiaddr::try_from(addr) {
                            if self.apply_route_plan(pid, ma, plan) {
                                break; // One accounted address per peer.
                            }
                        }
                    }
                    Err(St::RECORD_REJECTED) => {
                        let ip_hit = self
                            .bucket
                            .iter()
                            .any(|e| e.peer != hs && addrs_share_ip(&e.ip, &addr_ip(&addr)));
                        if ip_hit {
                            let score = self.peer_application_score(pid, 2);
                            let _ = self
                                .swarm
                                .behaviour_mut()
                                .gossip
                                .set_application_score(&pid, score);
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        self.sync_shared();
    }

    fn recheck_routes(&mut self) {
        if self.world.as_ref().is_none_or(|w| w.validated.is_none()) {
            for pid in self.routed.drain(..) {
                self.swarm.behaviour_mut().kad.remove_peer(&pid);
                self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
            }
            self.bucket.clear();
            self.sync_shared();
            return;
        }
        if let Some(autonat) = self.swarm.behaviour_mut().autonat.as_mut() {
            for p in &self.routed {
                autonat.remove_server(p);
            }
        }
        let now = now_ms();
        let trust = {
            let Some(world) = self.world.as_ref() else {
                return;
            };
            build_trust(world, &self.root, now)
        };
        let trust = match trust {
            Ok(t) => t,
            // B4.3: a failed recheck removes peers. It does not leave them routed.
            Err(_) => {
                for pid in self.routed.drain(..) {
                    self.swarm.behaviour_mut().kad.remove_peer(&pid);
                    self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
                }
                self.bucket.clear();
                self.sync_shared();
                return;
            }
        };
        let Some(world) = self.world.clone() else {
            return;
        };
        let authority = verified_peerstore(&self.cfg.volume);
        let invalid: Vec<_> = self
            .swarm
            .connected_peers()
            .copied()
            .filter(|pid| {
                authority.contains_key(&pid.to_bytes())
                    && !trust
                        .roles
                        .iter()
                        .any(|role| role.peer_id() == pid.to_bytes())
            })
            .collect();
        for pid in invalid {
            self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
            self.swarm.behaviour_mut().kad.remove_peer(&pid);
            let _ = self.swarm.disconnect_peer_id(pid);
        }
        let limits = match route_limits(&world) {
            Ok(limits) => limits,
            Err(_) => {
                for pid in self.routed.drain(..) {
                    self.swarm.behaviour_mut().kad.remove_peer(&pid);
                    self.swarm.behaviour_mut().gossip.remove_explicit_peer(&pid);
                }
                self.bucket.clear();
                self.sync_shared();
                return;
            }
        };
        let package = world.package.clone();
        let rendezvous = world.rendezvous;
        let pmin = world.protocol_min;
        let pmax = world.protocol_max;
        let routed = self.routed.clone();
        self.routed.clear();
        self.bucket.clear();
        for pid in routed {
            let hs = pid.to_bytes();
            let Some(env) = world.peer_records.get(&hs).cloned() else {
                self.swarm.behaviour_mut().kad.remove_peer(&pid);
                continue;
            };
            let pv = PeerValidation {
                handshake: &hs,
                context: trust.chain.context(),
                now,
                min_seq: 1,
                expected_incarnation: None,
                relay_capacity_class: Some(self.capacity.as_str()),
                stored: None,
                roles: &trust.roles,
                join_certificate: None,
                control: &trust.control,
                revocations: &trust.crl,
                fenced: BTreeSet::new(),
                rendezvous_enabled: rendezvous,
                protocol_min: pmin,
                protocol_max: pmax,
                package_policy: &package,
            };
            let Ok(validated) = validate_record(&env, &pv) else {
                self.swarm.behaviour_mut().kad.remove_peer(&pid);
                continue;
            };
            let addrs = validated.public_multiaddrs().unwrap_or_default();
            let mut any = false;
            for addr in addrs {
                if let Ok(plan) = route_plan(
                    &validated,
                    &hs,
                    &addr,
                    &trust.set,
                    &bucket_occupants(&self.local_bytes, &hs, &self.bucket),
                    now,
                    &trust.crl,
                    limits,
                ) {
                    if let Ok(ma) = Multiaddr::try_from(addr) {
                        any = self.apply_route_plan(pid, ma, plan);
                        if any { break; }
                    }
                }
            }
            if !any {
                self.swarm.behaviour_mut().kad.remove_peer(&pid);
            }
        }
        if let Some(autonat) = self.swarm.behaviour_mut().autonat.as_mut() {
            for p in &self.routed {
                if let Some(e) = self.bucket.iter().find(|e| e.peer == p.to_bytes()) {
                    if let Some(env) = world.peer_records.get(&e.peer) {
                        if let Ok(body) = open_body(env) {
                            if let Ok(addrs) = body.get("multiaddrs").and_then(|v| v.array()) {
                                if let Some(addr) = addrs
                                    .first()
                                    .and_then(|v| v.bytes().ok())
                                    .and_then(|b| Multiaddr::try_from(b.to_vec()).ok())
                                {
                                    autonat.add_server(*p, Some(addr));
                                }
                            }
                        }
                    }
                }
            }
        }
        self.sync_shared();
    }

    fn subscribe(&mut self) {
        let Some(run) = self.world.as_ref().map(|w| w.run_id.clone()) else {
            return;
        };
        if self.cfg.role != Role::Relay || self.gossip_on {
            return;
        }
        let topics = [
            format!("/parallax/{run}/heads"),
            format!("/parallax/{run}/relays"),
        ];
        let params = topic_score();
        for name in &topics {
            let topic = gossipsub::IdentTopic::new(name);
            if self.swarm.behaviour_mut().gossip.subscribe(&topic).is_err() {
                fail(St::REFUSED_STATE, "gossip subscribe");
            }
            let _ = self
                .swarm
                .behaviour_mut()
                .gossip
                .set_topic_params(topic, params.clone());
        }
        if let Some(w) = &self.world {
            for hs in w.peer_records.keys() {
                if hs == &self.local_bytes {
                    continue;
                }
                if let Ok(pid) = PeerId::from_bytes(hs) {
                    // RelaySet members are the mesh. Participants are not added.
                    self.swarm.behaviour_mut().gossip.add_explicit_peer(&pid);
                }
            }
        }
        self.gossip_on = true;
    }

    fn save_bootstrap_cache(&self, world: &World) -> cbor::Result<()> {
        let Some(path) = &self.cfg.bootstrap_cache else { return Ok(()); };
        if world.validated.is_none() { return Ok(()); }
        let now = now_ms();
        let trust = build_trust(world, &self.root, now)?;
        let mut cache = PeerCache::new(bootstrap::BOOTSTRAP_CACHE_BOUND);
        for (hs, env) in &world.peer_records {
            let pv = peer_validation(hs, &trust, now, &self.capacity, &world.package, world);
            if trust.set.contains(hs) && validate_record(env, &pv).is_ok() {
                let role = trust.roles.iter().find(|role| role.peer_id() == hs && role.role() == "relay");
                if let Some(role) = role { cache.admit(hs, env, now, &BTreeSet::new(), role.operator_id())?; }
            }
        }
        let text = cache.certified_snapshot(now)?;
        bootstrap::replace_certified_file(path, &text, now, &BTreeSet::new(), bootstrap::BOOTSTRAP_CACHE_BOUND)?;
        Ok(())
    }

    fn retry_accepted_mirrors(&self, world: &World) {
        if let Err(status) = self.save_bootstrap_cache(world) {
            eprintln!("{}", json!({"event":"bootstrap_cache_pending", "status":status.to_string()}));
        }
    }

    fn retire_candidate_mirror(&self, world: &World) {
        let path = self.cfg.volume.join("candidate.cbor");
        let Ok(raw) = read_contact_file(&path, BUNDLE_CAP * (FETCH_CAP + 1)) else { return; };
        let Ok(bundle) = decode(&raw) else { return; };
        let Ok(head) = bundle.get("control_head").and_then(|head| head.bytes()) else { return; };
        let Ok(body) = open_body(head) else { return; };
        // Deleting this owned mirror never authorizes state. Keep a newer held
        // candidate when restoring an older accepted checkpoint on restart.
        let obsolete = body.get("run_id").and_then(|v| v.text()).ok() == Some(world.run_id.as_str())
            && body.get("lineage_generation").and_then(|v| v.uint()).is_ok_and(|generation| {
                generation < world.floor.generation || (generation == world.floor.generation
                    && body.get("lineage_id").and_then(|v| v.text()).ok() == Some(world.floor.lineage_id.as_str())
                    && body.get("seq").and_then(|v| v.uint()).is_ok_and(|seq| seq < world.floor.seq
                        || (seq == world.floor.seq && cid(head) == cid(&world.head))))
            });
        if obsolete {
            if let Err(e) = std::fs::remove_file(path) {
                eprintln!("{}", json!({"event":"candidate_cleanup_pending", "error":e.to_string()}));
            }
        }
    }

    fn finish_adopt(&mut self, mut world: World) {
        self.responders.clear();
        self.rejection_by_peer.clear();
        if let Ok(mut g) = self.shared.lock() {
            g.last_rejection_status = None;
            g.last_rejection_code = None;
            g.last_rejection_detail = None;
            g.last_rejection_non_retryable = false;
            g.last_rejection_peers.clear();
            g.tried_peers.clear();
            g.all_tried_same_rejection = false;
        }
        self.failed_responders.clear();
        self.failed_retry.clear();
        self.diverse_retry_at = None;
        self.live.fetching_pointer = None;
        if self
            .world
            .as_ref()
            .is_some_and(|w| w.head == world.head && w.validated.is_some())
            && world.validated.is_some()
        {
            self.swarm.behaviour_mut().dial_guard.bootstrap = None;
            self.retire_candidate_mirror(&world);
            if self.candidate.as_ref().is_some_and(|w| cid(&w.head) == cid(&world.head)) {
                self.clear_candidate();
            }
            self.retry_accepted_mirrors(&world);
            return;
        }
        // B2.4.2 / AT-2: a fresh participant below its authenticated fleet
        // minimum is refused before persisting any adopted head or floor.
        // [DECISION] A verified prior head retains the existing signed own-
        // record update below. Role-certificate renewal can advance that
        // record; treating it as a fresh-volume minimum would kill renewal.
        // Relays retain the signature-checked crash recovery below even on
        // their first trusted head after a lost peer-record/peer.seq write.
        let prior_verified = self.world.as_ref().is_some_and(|w| w.validated.is_some())
            || self.previous.as_ref().is_some_and(|w| w.validated.is_some());
        if self.cfg.role == Role::Participant && world.validated.is_some() && !prior_verified {
            if let Some(record) = world.peer_records.get(&self.local_bytes) {
                let minimum = open_body(record)
                    .and_then(|body| body.get("seq").and_then(|seq| seq.uint()))
                    .unwrap_or_else(|s| fail(s, "local peer minimum"));
                if self.seq < minimum {
                    fail(St::SEQ_REGRESSION, "local peer sequence below fleet minimum");
                }
            }
        }
        // A restart can receive a successor before re-adopting the persisted
        // head. Finish its history before replacing the only full checkpoint.
        if self.world.is_none() {
            if let Some(previous) = self.previous.as_ref().filter(|w| w.validated.is_some()) {
                recover_checkpoint_history(&self.cfg.volume, previous)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            }
        }
        regenerate_bundle(&mut world).unwrap_or_else(|s| fail(s, "accepted bundle"));
        persist_adoption(&self.cfg.volume, &world)
            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        self.trace_fetch("adopt_checkpoint_persisted");
        let volume = &self.cfg.volume;
        let current = volume.join("world.cbor");
        if world.validated.is_some() {
            let servers = volume.join("accepted-servers.json");
            let accepted = volume.join("accepted.cbor");
            // Only the private file writes overlap the floor and history. The
            // original final names and directory barriers retain their order.
            std::thread::scope(|workers| -> std::io::Result<()> {
                let mirrors = std::thread::Builder::new().spawn_scoped(workers, || {
                    let peers: Vec<_> = world.served_by.iter().map(hex::encode).collect();
                    stage_adoption_mirror(&servers, &serde_json::to_vec(&peers)?)?;
                    stage_adoption_mirror(&accepted, &world.bundle)?;
                    stage_adoption_mirror(&current, &world.bundle)
                })?;
                save_floor(volume, &world.floor);
                self.floor = Some(world.floor.clone());
                self.previous = Some(world.clone());
                prune_evidence(volume, &mut self.evidence_log, &mut self.evidence, &world.floor);
                let retained = retain_closures(volume, &world, self.candidate.as_ref(), &self.evidence_log);
                let staged = mirrors.join().map_err(|_| std::io::Error::other("mirror writer panicked"))?;
                retained.and(staged)
            }).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            self.trace_fetch("adopt_closures_retained");
            commit_adoption_mirror(&servers).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            commit_adoption_mirror(&accepted).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
            self.retire_candidate_mirror(&world);
            self.retry_accepted_mirrors(&world);
            commit_adoption_mirror(&current).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        } else {
            atomic_write(&current, &world.bundle).unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
        }
        let mut authority = verified_peerstore(&self.cfg.volume);
        for (hs, env) in &world.peer_records {
            // Never replace a cached record by an older one of the same peer
            // (a bundle read back at start can carry one).
            let older = authority
                .get(hs)
                .is_some_and(|cached| peer_record_seq(cached) > peer_record_seq(env));
            if !older {
                authority.insert(hs.clone(), env.clone());
            }
        }
        save_peerstore(&self.cfg.volume, &authority);
        for (hs, env) in &authority {
            if let Ok(pid) = PeerId::from_bytes(hs) {
                let _ = RecordStore::put(
                    self.swarm.behaviour_mut().kad.store_mut(),
                    kad_record(&format!("/parallax/peer/{pid}"), env.clone()),
                );
            }
        }
        // If our persisted envelope is absent, adopt the bundle copy when it
        // verifies under our key and the seq file matches.
        if self.peer_env.is_none() {
            if let Some(env) = world.peer_records.get(&self.local_bytes).cloned() {
                if verify("peer-record", &env, |_| Some(pubkey_of_seed(&self.seed))).is_ok() {
                    if let Ok(body) = open_body(&env) {
                        if body.get("seq").and_then(|v| v.uint()).ok() == Some(self.seq)
                            && self.seq > 0
                        {
                            self.peer_env = Some(env);
                        }
                    }
                }
            }
        }
        if world.validated.is_some() {
            if let Some(env) = world.peer_records.get(&self.local_bytes) {
                if let Ok(doc) = verify("peer-record", env, |_| Some(pubkey_of_seed(&self.seed))) {
                    if let Ok(seq) = doc.body.get("seq").and_then(|v| v.uint()) {
                        if seq > self.seq {
                            atomic_write(&self.cfg.volume.join("peer-record.cbor"), env)
                                .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                            persist_peer_sequence(&self.cfg, &self.seed, self.seq, seq)
                            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                            self.seq = seq;
                            self.peer_env = Some(env.clone());
                        }
                    }
                }
            }
        }
        self.head_quarantine = self.evidence.disqualified(&cid(&world.head));
        if world.validated.is_some() && self.recontact_since.take().is_some() {
            self.recontact_news_at = None;
            self.swarm.behaviour_mut().dial_guard.recontact.clear();
            eprintln!("{}", json!({"event":"relay_recontact_adopted", "seq":world.floor.seq}));
        }
        self.swarm.behaviour_mut().dial_guard.world =
            world.validated.as_ref().map(|_| world.clone());
        self.swarm.behaviour_mut().dial_guard.bootstrap = None;
        self.swarm.behaviour_mut().dial_guard.head_candidate = None;
        self.world = Some(world);
        self.phase = Phase::Live;
        self.subscribe();
        self.insert_routes();
        self.recheck_routes();
        if self.world.as_ref().is_some_and(|w| w.validated.is_some()) {
            self.publish_local_record();
        }
        self.sync_shared();
        self.announce_head();
        self.trace_fetch("adopt_finished");
        eprintln!(
            "{}",
            json!({
                "event": "adopted",
                "peer_id": self.local.to_string(),
                "relays": self.shared.lock().expect("s").relays.len(),
                "routing_peers": self.routed.len(),
            })
        );
    }

    fn publish_local_record(&mut self) {
        if let Some(env) = &self.peer_env {
            if let Ok(body) = open_body(env) {
                let addresses: Vec<Multiaddr> = body
                    .get("multiaddrs")
                    .and_then(|v| v.array())
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| {
                        v.bytes()
                            .ok()
                            .and_then(|b| Multiaddr::try_from(b.to_vec()).ok())
                    })
                    .collect();
                let mut seed = self.seed;
                let kp = identity::Keypair::ed25519_from_bytes(&mut seed)
                    .unwrap_or_else(|_| fail(St::REFUSED_STATE, "stock key"));
                let stock = stock_peer_record(&kp, self.seq, addresses)
                    .unwrap_or_else(|s| fail(s, "stock record"));
                let bytes = stock.into_signed_envelope().into_protobuf_encoding();
                atomic_write(&self.cfg.volume.join("stock-peer-record.pb"), &bytes)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                self.shared.lock().expect("shared").stock_peer_record_hex = hex::encode(bytes);
            }
        }
        let Some(env) = self.peer_env.clone() else {
            return;
        };
        let key = format!("/parallax/peer/{}", self.local);
        let stored = RecordStore::get(
            self.swarm.behaviour_mut().kad.store_mut(),
            &kad::RecordKey::new(&key),
        )
        .map(|r| r.value.clone());
        match self.judge(&key, &env, stored.as_deref()) {
            Verdict::Accept | Verdict::Replace => {
                let rec = kad_record(&key, env);
                let _ = RecordStore::put(self.swarm.behaviour_mut().kad.store_mut(), rec.clone());
                let _ = self
                    .swarm
                    .behaviour_mut()
                    .kad
                    .put_record(rec, kad::Quorum::One);
            }
            Verdict::Cache | Verdict::Reject(_) => {}
        }
    }

    fn dial_current(&mut self) {
        if self.tried_dial || self.schema_job.is_some() {
            return;
        }
        let Some((pid, addr)) = self.targets.get(self.target_at).cloned() else {
            self.no_more_targets();
            return;
        };
        if Instant::now() >= self.deadline { fail(St::RETRY_UNAVAILABLE, "TIMEOUT"); }
        if let Some(source) = self.contact_sources.get(&pid.to_bytes()) {
            if now_ms() > source.expiry_unix_ms.saturating_add(5000) {
                self.fetch_failed(ferr(St::CERT_INVALID, "expired bootstrap source"));
                return;
            }
            if source.role == "rendezvous" { fail(St::ROLE_DENIED, "D8_DISABLED"); }
        }
        if matches!(self.phase, Phase::Contact) {
            self.swarm.behaviour_mut().dial_guard.bootstrap = Some((pid, addr.clone()));
        }
        self.live.server = Some(pid);
        self.swarm.add_peer_address(pid, addr.clone());
        self.tried_dial = true;
        // [DECISION] allocate_new_port: libp2p's default reuses the listen
        // port. After a same-port restart that 4-tuple is in TIME_WAIT and
        // connect returns EADDRINUSE. A fresh local port is still pinned to
        // the certified PeerId.
        if let Err(e) = self.swarm.dial(
            DialOpts::peer_id(pid)
                .addresses(vec![addr])
                .allocate_new_port()
                .build(),
        ) {
            if local_bind_conflict(&e) {
                self.schedule_redial();
                return;
            }
            if self.strict {
                fail(St::RETRY_UNAVAILABLE, &format!("UNREACHABLE {e}"));
            }
            self.advance_target();
        }
    }

    fn schedule_redial(&mut self) {
        self.tried_dial = false;
        self.redial_at = Some(Instant::now() + Duration::from_millis(100));
    }

    fn advance_target(&mut self) {
        self.swarm.behaviour_mut().dial_guard.bootstrap = None;
        if let Some(peer) = self.live.server.take() { let _ = self.swarm.disconnect_peer_id(peer); }
        self.target_at += 1;
        self.tried_dial = false;
        self.live.wait_peer = None;
        self.live.wait_bundle = None;
        self.live.fetched_peer = None;
        if self.target_at >= self.targets.len() {
            self.no_more_targets();
        } else {
            self.dial_current();
        }
    }

    fn no_more_targets(&mut self) {
        // Keep the original closure worker and deadline. A Contact tick or
        // late dial failure can arrive while local fallback is warming; a
        // replacement would detach the old blocking job and spawn its Python
        // validators again on every tick.
        if self.schema_job.is_some() {
            return;
        }
        self.swarm.behaviour_mut().dial_guard.bootstrap = None;
        if let Some(world) = self.previous.clone() {
            if head_fresh(&world.head, now_ms()) && !self.evidence.disqualified(&cid(&world.head)) {
                self.finish_adopt(world);
                return;
            }
        }
        if Instant::now() < self.deadline {
            if let Ok(raw) = read_contact_file(&self.cfg.volume.join("world.cbor"), BUNDLE_CAP * (FETCH_CAP + 1)) {
                self.adopt_local(raw);
                return;
            }
        }
        if let Some(e) = self.contact_error.take() { fail_f(e); }
        let detail = if self.strict {
            "UNREACHABLE"
        } else {
            "UNREACHABLE"
        };
        fail(St::RETRY_UNAVAILABLE, detail);
    }

    fn adopt_local(&mut self, raw: Vec<u8>) {
        let raw = restore_local_bundle(&raw, &self.cfg.volume).unwrap_or_else(|e| fail_f(e));
        let root = self.root;
        let volume = self.cfg.volume.clone();
        self.schema_job = Some(tokio::task::spawn_blocking(move || {
            let result = warm_bundle(&raw, &root, &volume);
            (WarmAction::Local(raw), result)
        }));
    }

    fn restore_candidate(&mut self, raw: Vec<u8>) {
        let root = self.root;
        let volume = self.cfg.volume.clone();
        self.schema_job = Some(tokio::task::spawn_blocking(move || {
            let result = restore_local_bundle(&raw, &volume).map_err(|e| e.status)
                .and_then(|full| warm_bundle(&full, &root, &volume));
            (WarmAction::Candidate(raw), result)
        }));
    }

    fn checked_local_bundle(&mut self, raw: Vec<u8>) -> Result<World, Fail> {
        let raw = restore_local_bundle(&raw, &self.cfg.volume)?;
        let served = BTreeSet::new();
        adopt_bundle(
            AdoptionInput::Wire(&raw),
            &self.root,
            now_ms(),
            &self.capacity,
            &served,
            self.floor.as_ref(),
            &mut self.evidence,
            &mut self.evidence_log,
            &self.cfg.volume,
            &verified_peerstore(&self.cfg.volume),
            self.previous.as_ref(),
            &self.local_bytes,
            None,
        )
    }

    fn discard_candidate_mirror(&mut self, error: Fail) {
        eprintln!("{}", json!({"event":"candidate_reload_rejected", "status":error.status.to_string(), "detail":error.detail}));
        self.clear_candidate();
        // A valid signed conflict still quarantines its accepted head; an
        // optional stale/malformed mirror cannot replace accepted authority.
        self.quarantine_conflict();
    }

    fn warmed_candidate_bundle(&mut self, raw: Vec<u8>) {
        match self.checked_local_bundle(raw) {
            Ok(w) if self.world.as_ref().is_some_and(|old| old.validated.is_some()) && w.validated.is_none() => {
                self.candidate = Some(w);
                self.fetch_diverse_heads();
                self.sync_shared();
            }
            Ok(_) => self.discard_candidate_mirror(ferr(St::REFUSED_STATE, "candidate reload needs accepted authority")),
            Err(e) => self.discard_candidate_mirror(e),
        }
    }

    fn warmed_local_bundle(&mut self, raw: Vec<u8>) {
        match self.checked_local_bundle(raw) {
            Ok(w) => {
                if self.contact_run.as_ref().is_some_and(|run| *run != w.run_id) {
                    fail(St::WRONG_RUN, "local vs bootstrap source run");
                }
                self.finish_adopt(w);
            },
            Err(e) => fail_f(e),
        }
    }

    fn trace_fetch(&self, stage: &str) {
        if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_none() { return; }
        let fetch_seq = self.live.fetching_pointer.as_ref().and_then(|raw| {
            open_body(raw).ok().and_then(|body| body.get("seq").and_then(|value| value.uint()).ok())
        });
        eprintln!("{}", json!({"event":"native_fetch_stage", "stage":stage, "unix_ms":now_ms(),
            "head_seq":self.world.as_ref().map(|world| world.floor.seq), "fetch_seq":fetch_seq,
            "pending_blobs":self.live.wait_blob.len(), "remaining_blobs":self.live.blob_rest.len(),
            "fetch_bytes":self.live.fetch_bytes}));
    }

    fn on_peer_response(&mut self, bytes: Vec<u8>) {
        self.trace_fetch("peer_received");
        self.live.fetched_peer = Some(bytes);
        let Some(pid) = self.live.server else {
            return;
        };
        self.live.wait_bundle = Some(
            self.swarm
                .behaviour_mut()
                .bootstrap_rr
                .send_request(&pid, CborBstr(Vec::new())),
        );
    }

    fn on_bundle_response(&mut self, bytes: Vec<u8>) {
        self.trace_fetch("bundle_received");
        self.shared.lock().expect("shared").closure_fetch_bytes += bytes.len() as u64;
        let Some(pid) = self.live.server else {
            return;
        };
        let result = (|| -> Result<Value, Fail> {
            let bundle = decode_limited(&bytes, BUNDLE_CAP).map_err(|s| ferr(s, "bundle"))?;
            if !bundle.has("control_head") {
                return Err(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
            }
            let hs = pid.to_bytes();
            let chain = bundle
                .get("cert_chains")
                .and_then(|v| v.array())
                .map_err(|_| ferr(St::CERT_INVALID, "chains"))?
                .iter()
                .find(|row| row.get("peer_id").and_then(|v| v.bytes()).ok() == Some(hs.as_slice()))
                .ok_or_else(|| ferr(St::CERT_INVALID, "server chain"))?;
            let operator = must_bytes(chain, "operator_cert")?;
            let role = must_bytes(chain, "role_cert")?;
            let identity = validate_provisional_bootstrap(
                &self.root,
                &operator,
                &role,
                self.live
                    .fetched_peer
                    .as_deref()
                    .ok_or_else(|| ferr(St::CERT_INVALID, "peer record"))?,
                &hs,
                now_ms(),
                false,
            )
            .map_err(|s| ferr(s, "provisional"))?;
            if let Some(source) = self.contact_sources.get(&hs) {
                let body = open_body(&role).map_err(|s| ferr(s, "role body"))?;
                if source.role != identity.role() || (!source.operator_id.is_empty()
                    && body.get("operator_id").and_then(|v| v.text()).ok() != Some(source.operator_id.as_str())) {
                    return Err(ferr(St::CERT_INVALID, "source identity mismatch"));
                }
            }
            Ok(bundle)
        })();
        let mut bundle = match result {
            Ok(v) => v,
            Err(e) => {
                self.fetch_failed(e);
                return;
            }
        };
        match inspect_dependencies(&mut bundle, |_, _| {}) {
            Ok(missing) if !missing.is_empty() => {
                let mut remaining = Vec::new();
                for (index, c) in missing {
                    let cached = self
                        .world
                        .as_ref()
                        .and_then(|w| w.blobs.get(&c))
                        .cloned()
                        .or_else(|| read_local_dependency(&self.cfg.volume, &c).ok());
                    if let Some(bytes) = cached.filter(|b| cid(b) == c) {
                        // inspect_dependencies checked ordering, uniqueness and the
                        // exact row index before any local body was installed.
                        let Value::Map(fields) = &mut bundle else { unreachable!() };
                        let Some(Value::Array(deps)) = fields.get_mut("dependencies") else { unreachable!() };
                        let row = &mut deps[index];
                        if row.get("byte_len").and_then(|v| v.uint()).ok() != Some(bytes.len() as u64) {
                            self.fetch_failed(ferr(St::RECORD_REJECTED, "local blob length"));
                            return;
                        }
                        put_map(row, "bytes", Value::Bytes(bytes)).expect("validated dependency row");
                    } else {
                        remaining.push(c);
                    }
                }
                self.live.fetch_bytes = bytes.len();
                self.live.pending_bundle = Some(bundle);
                self.live.blob_rest = remaining;
                self.trace_fetch("blobs_started");
                self.fetch_next_blob();
            }
            Ok(_) => self.validate_received_bundle(bytes, BTreeSet::from([pid.to_bytes()])),
            Err(e) => self.fetch_failed(e),
        }
    }

    fn fetch_next_blob(&mut self) {
        if Instant::now() >= self.deadline {
            self.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "TIMEOUT"));
            return;
        }
        let Some(pid) = self.live.server else { return; };
        // One original fetch, deadline and aggregate byte cap. Independent
        // content-addressed bodies can use three bounded IO slots; EVERY
        // request id, server, CID and declared length is still checked below.
        while self.live.wait_blob.len() < 3 {
            let Some(c) = self.live.blob_rest.pop() else { break; };
            let id = self.swarm.behaviour_mut().blob_rr.send_request(&pid, CborBstr(c.clone()));
            self.live.wait_blob.insert(id, c);
        }
        if !self.live.wait_blob.is_empty() { return; }
        if let Some(bundle) = self.live.pending_bundle.take() {
            self.trace_fetch("blobs_finished");
            match cbor::encode_limited(&bundle, BUNDLE_CAP * (FETCH_CAP + 1)) {
                Ok(bytes) => {
                    let served = self.live.server.map(|p| BTreeSet::from([p.to_bytes()])).unwrap_or_default();
                    self.validate_received_bundle(bytes, served);
                }
                Err(s) => self.fetch_failed(ferr(s, "bundle")),
            }
        }
    }

    fn start_live_fetch(&mut self) {
        if self.candidate.is_some()
            || self.live.wait_peer.is_some()
            || self.live.wait_bundle.is_some()
            || !self.live.wait_blob.is_empty()
            || self.schema_job.is_some()
            || !self.pending_warm.is_empty()
            || Instant::now() >= self.deadline
        {
            return;
        }
        let now = Instant::now();
        // [DECISION] Failed pairs remain eligible, with a per-pair cooldown:
        // 2 s initially, doubling to 10 s. Untried pairs have priority.
        for (pointer, peers) in &self.responders {
            for peer in peers {
                let pair = (pointer.clone(), *peer);
                if self.failed_responders.contains(&pair) {
                    self.failed_retry
                        .entry(pair)
                        .or_insert((now + Duration::from_secs(2), Duration::from_secs(2)));
                }
            }
        }
        let next = self
            .responders
            .iter()
            .flat_map(|(pointer, peers)| peers.iter().map(move |peer| (pointer.clone(), *peer)))
            .filter(|pair| self.failed_retry.get(pair).is_none_or(|(at, _)| now >= *at))
            .min_by_key(|pair| self.failed_responders.contains(pair));
        if let Some((pointer, peer)) = next {
            self.live.fetching_pointer = Some(pointer);
            self.live.server = Some(peer);
            self.trace_fetch("peer_started");
            self.live.fetched_peer = None;
            self.live.wait_peer = Some(
                self.swarm
                    .behaviour_mut()
                    .peer_rr
                    .send_request(&peer, CborBstr(Vec::new())),
            );
        }
    }

    fn record_trust_rejection(&mut self, e: &Fail, peer: Option<PeerId>) {
        let non_retryable = !matches!(
            e.status,
            St::RETRY_UNAVAILABLE
                | St::RETRY_NOT_LEADER
                | St::DIVERSITY_UNMET
                | St::HEAD_STALE
                | St::HEAD_SKEW
                | St::HEAD_BELOW_FLOOR
                | St::REFUSED_STATE
        ) && !e.detail.starts_with(admission::REFUSED_NOT_ADMITTED);
        let peer_key = peer
            .map(|p| hex::encode(p.to_bytes()))
            .unwrap_or_else(|| "local".to_string());
        let st_code = e.status as u32;
        let st_name = e.status.to_string();
        let detail = e.detail.clone();
        self.rejection_by_peer
            .insert(peer_key, (st_code, st_name.clone(), detail.clone(), non_retryable));

        let mut tried: BTreeSet<String> = self.rejection_by_peer.keys().cloned().collect();
        for (tp, _) in &self.targets {
            tried.insert(hex::encode(tp.to_bytes()));
        }
        for peers in self.responders.values() {
            for p in peers {
                tried.insert(hex::encode(p.to_bytes()));
            }
        }
        let matching_peers: Vec<String> = self
            .rejection_by_peer
            .iter()
            .filter(|(_, (c, _, d, _))| *c == st_code && *d == detail)
            .map(|(k, _)| k.clone())
            .collect();
        let min_expected = self.targets.len().max(1);
        let all_same = non_retryable
            && !self.rejection_by_peer.is_empty()
            && matching_peers.len() == self.rejection_by_peer.len()
            && self.rejection_by_peer.len() >= min_expected;

        if let Ok(mut g) = self.shared.lock() {
            g.last_rejection_status = Some(st_name);
            g.last_rejection_code = Some(st_code);
            g.last_rejection_detail = Some(detail);
            g.last_rejection_non_retryable = non_retryable;
            g.last_rejection_peers = matching_peers;
            g.tried_peers = tried.into_iter().collect();
            g.all_tried_same_rejection = all_same;
        }
    }

    fn fetch_failed(&mut self, e: Fail) {
        self.record_trust_rejection(&e, self.live.server);
        eprintln!(
            "{}",
            json!({"event":"fetch_rejected", "status":e.status.to_string(), "detail":e.detail})
        );
        self.quarantine_conflict();
        self.live.pending_bundle = None;
        self.live.wait_blob.clear();
        self.live.blob_rest.clear();
        self.live.wait_peer = None;
        self.live.wait_bundle = None;
        if let (Some(pointer), Some(peer)) = (self.live.fetching_pointer.take(), self.live.server) {
            let pair = (pointer, peer);
            let delay = self
                .failed_retry
                .get(&pair)
                .map_or(Duration::from_secs(2), |(_, delay)| {
                    (*delay * 2).min(Duration::from_secs(10))
                });
            self.failed_retry
                .insert(pair.clone(), (Instant::now() + delay, delay));
            self.failed_responders.insert(pair);
        }
        // B4.3: session failure cannot invalidate a fully checked candidate.
        // Keep other in-flight responses so Live can rotate immediately.
        if self.candidate.is_some() {
            if let Some(server) = self.live.server {
                self.head_sessions.retain(|_, peer| *peer != server);
            }
        }
        if Instant::now() >= self.deadline {
            self.head_sessions.clear();
        }
        let sessions: BTreeSet<_> = self
            .head_sessions
            .values()
            .map(|peer| peer.to_bytes())
            .collect();
        let guard = &mut self.swarm.behaviour_mut().dial_guard;
        if let Some((_, peers)) = &mut guard.head_candidate {
            peers.retain(|peer| sessions.contains(peer));
            if peers.is_empty() || self.candidate.is_none() {
                guard.head_candidate = None;
            }
        }
        self.swarm.behaviour_mut().dial_guard.world = self
            .world
            .as_ref()
            .filter(|w| w.validated.is_some())
            .cloned();
        if matches!(self.phase, Phase::Contact) {
            if self.strict {
                fail_f(e);
            } else {
                self.contact_error = Some(e);
                self.advance_target();
            }
        }
        self.start_live_fetch();
        self.schedule_diverse_retry();
    }

    fn validate_received_bundle(&mut self, bytes: Vec<u8>, served: BTreeSet<Vec<u8>>) {
        self.validate_received_bundle_from(
            bytes,
            served,
            self.live.server,
            self.live.fetched_peer.clone(),
            true,
        );
    }

    fn validate_received_bundle_from(
        &mut self,
        bytes: Vec<u8>,
        served: BTreeSet<Vec<u8>>,
        server: Option<PeerId>,
        fetched_peer: Option<Vec<u8>>,
        active_fetch: bool,
    ) {
        if self.schema_job.is_some() {
            // [DECISION] Coalesce identical candidate rechecks, but retain every
            // completed fetch and its authenticated session context until warming.
            let source = server;
            if let Some((_, pending_served, _, _, _)) =
                self.pending_warm
                    .iter_mut()
                    .find(|(raw, _, server, prior_peer, prior_active)| {
                        *raw == bytes
                            && *server == source
                            && *prior_peer == fetched_peer
                            && *prior_active == active_fetch
                    })
            {
                pending_served.extend(served);
            } else {
                self.pending_warm
                    .push_back((bytes, served, server, fetched_peer, active_fetch));
            }
            return;
        }
        self.trace_fetch("warm_started");
        let role = self.cfg.role;
        let root = self.root;
        let volume = self.cfg.volume.clone();
        self.schema_job = Some(tokio::task::spawn_blocking(move || {
            // A held candidate's served bundle may omit already validated bodies.
            // Restore them from the CID store before warming or adopting; never
            // reinterpret the small serving representation as an incomplete closure.
            let mut bytes = bytes;
            let result = warm_received_bundle(&mut bytes, &root, &volume, role);
            (
                WarmAction::Received(bytes, served, server, fetched_peer, active_fetch),
                result,
            )
        }));
    }

    #[cfg(test)]
    fn warmed_received_bundle(&mut self, bytes: Vec<u8>, served: BTreeSet<Vec<u8>>) {
        self.warmed_received_bundle_from(
            bytes,
            served,
            self.live.server,
            self.live.fetched_peer.clone(),
            true,
        );
    }

    fn received_failed(&mut self, e: Fail, active_fetch: bool) {
        // A candidate recheck is not an active fetch failure. In particular it
        // cannot clear request slots or penalize a different authenticated server.
        if active_fetch {
            self.fetch_failed(e);
        } else {
            self.record_trust_rejection(&e, self.live.server);
            eprintln!(
                "{}",
                json!({"event":"fetch_rejected", "status":e.status.to_string(), "detail":e.detail})
            );
            self.quarantine_conflict();
        }
    }

    fn warmed_received_bundle_from(
        &mut self,
        bytes: Vec<u8>,
        served: BTreeSet<Vec<u8>>,
        server: Option<PeerId>,
        fetched_peer: Option<Vec<u8>>,
        active_fetch: bool,
    ) {
        let Some(pid) = server else {
            return;
        };
        self.trace_fetch("adopt_started");
        match adopt_bundle(
            AdoptionInput::Received(&bytes, [self.candidate.as_ref(), self.previous.as_ref()]),
            &self.root,
            now_ms(),
            &self.capacity,
            &served,
            self.world
                .as_ref()
                .map(|w| &w.floor)
                .or(self.floor.as_ref()),
            &mut self.evidence,
            &mut self.evidence_log,
            &self.cfg.volume,
            &verified_peerstore(&self.cfg.volume),
            self.previous.as_ref(),
            &pid.to_bytes(),
            fetched_peer.as_deref(),
        ).and_then(|w| {
            if self.contact_run.as_ref().is_some_and(|run| *run != w.run_id) {
                return Err(ferr(St::WRONG_RUN, "bootstrap source run"));
            }
            if (active_fetch || matches!(self.phase, Phase::Contact)) && Instant::now() >= self.deadline {
                return Err(ferr(St::RETRY_UNAVAILABLE, "TIMEOUT"));
            }
            Ok(w)
        }) {
            Ok(w) if w.validated.is_some() => {
                self.trace_fetch("adopt_verified");
                self.candidate = None;
                self.finish_adopt(w);
                // Full B4.5/R5 validation and durable adoption complete this
                // round. Outstanding head-only reads must not block refresh
                // until transport timeout. Still authenticate/process their
                // late replies, including signed conflict evidence. Retain
                // the original transport timeout and bounded request count;
                // if full, conservatively keep the active round instead.
                if self.completed_head_sessions.len() + self.head_sessions.len() <= FETCH_CAP {
                    self.completed_head_sessions.extend(self.head_sessions.drain());
                }
            }
            Ok(mut w) => {
                eprintln!(
                    "{}",
                    json!({"event":"candidate_checked", "seq":w.floor.seq, "servers":w.served_by.len()})
                );
                regenerate_bundle(&mut w).unwrap_or_else(|s| fail(s, "candidate bundle"));
                persist_candidate_bundle(&self.cfg.volume, &w)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                // A head that passed every check and waits for a second server is progress:
                // the give-up clock of a recontact starts again with the next head news.
                self.recontact_news_at = None;
                self.candidate = Some(w);
                self.announce_head();
                if self.head_sessions.is_empty() && self.diverse_retry_at.is_none() {
                    self.fetch_diverse_heads();
                    self.schedule_diverse_retry();
                }
            }
            Err(e) => {
                self.record_trust_rejection(&e, Some(pid));
                if !e.session {
                    self.reject_checked_candidate(&bytes);
                }
                self.received_failed(e, active_fetch);
            }
        }
    }

    fn candidate_peer_valid(&self, w: &World, source: &PeerId) -> bool {
        let hs = source.to_bytes();
        let Some(env) = w.peer_records.get(&hs) else {
            return false;
        };
        let Ok(trust) = build_trust(w, &self.root, now_ms()) else {
            return false;
        };
        let pv = peer_validation(&hs, &trust, now_ms(), &self.capacity, &w.package, w);
        validate_record(env, &pv).is_ok()
    }

    fn fetch_diverse_heads(&mut self) {
        if matches!(self.phase, Phase::Live) {
            self.deadline = Instant::now() + self.cfg.deadline;
        }
        let Some(w) = self.candidate.as_ref() else {
            return;
        };
        let Ok(trust) = build_trust(w, &self.root, now_ms()) else {
            return;
        };
        for (hs, env) in &w.peer_records {
            if hs == &self.local_bytes || w.served_by.contains(hs) {
                continue;
            }
            let pv = peer_validation(hs, &trust, now_ms(), &self.capacity, &w.package, w);
            if validate_record(env, &pv).is_err() {
                continue;
            }
            let Ok(pid) = PeerId::from_bytes(hs) else {
                continue;
            };
            // The signed RelaySet public discovery endpoint is the dial authority.
            let Ok(set_body) = open_body(&w.relay_set) else {
                continue;
            };
            let Some(row) = set_body
                .get("entries")
                .and_then(|v| v.array())
                .ok()
                .and_then(|rows| {
                    rows.iter().find(|r| {
                        r.get("peer_id").and_then(|v| v.bytes()).ok() == Some(hs.as_slice())
                    })
                })
            else {
                continue;
            };
            let addrs: Vec<Multiaddr> = row
                .get("public_endpoints")
                .and_then(|v| v.array())
                .ok()
                .into_iter()
                .flatten()
                .filter(|e| e.get("service").and_then(|v| v.text()).ok() == Some("discovery"))
                .filter_map(|e| {
                    e.get("multiaddr")
                        .and_then(|v| v.bytes())
                        .ok()
                        .and_then(|b| Multiaddr::try_from(b.to_vec()).ok())
                })
                .collect();
            if addrs.is_empty() {
                continue;
            }
            // [DECISION] Candidate authority permits only these in-flight head
            // sessions before first adoption. It never becomes general dial authority.
            let guard = &mut self.swarm.behaviour_mut().dial_guard;
            let (candidate, peers) = guard
                .head_candidate
                .get_or_insert_with(|| (w.clone(), BTreeSet::new()));
            *candidate = w.clone();
            peers.insert(hs.clone());
            self.swarm.add_peer_address(pid, addrs[0].clone());
            if !self.swarm.is_connected(&pid) {
                if self
                    .swarm
                    .dial(
                        DialOpts::peer_id(pid)
                            .addresses(addrs)
                            .allocate_new_port()
                            .build(),
                    )
                    .is_err()
                {
                    continue;
                }
            }
            let id = self
                .swarm
                .behaviour_mut()
                .head_rr
                .send_request(&pid, CborBstr(Vec::new()));
            self.head_sessions.insert(id, pid);
        }
    }

    fn schedule_diverse_retry(&mut self) {
        // [DECISION] Re-poll first-contact diversity 2 s after sessions empty,
        // inside the original B4.5 deadline. Responses grant no extra trust.
        if matches!(self.phase, Phase::Contact)
            && self.candidate.is_some()
            && self.head_sessions.is_empty()
            && self.diverse_retry_at.is_none()
        {
            self.diverse_retry_at = Some(Instant::now() + Duration::from_secs(2));
        }
    }

    fn retry_fetches(&mut self) {
        if Instant::now() >= self.deadline {
            return;
        }
        if matches!(self.phase, Phase::Contact)
            && self.candidate.is_some()
            && self.head_sessions.is_empty()
            && self.diverse_retry_at.is_some_and(|at| Instant::now() >= at)
            && self.schema_job.is_none()
            && self.pending_warm.is_empty()
        {
            self.diverse_retry_at = None;
            self.fetch_diverse_heads();
            self.schedule_diverse_retry();
        }
        if !self.failed_retry.is_empty() {
            self.start_live_fetch();
        }
    }

    fn clear_candidate(&mut self) {
        self.candidate = None;
        match std::fs::remove_file(self.cfg.volume.join("candidate.cbor")) {
            Ok(()) => {},
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
            Err(e) => eprintln!("{}", json!({"event":"candidate_cleanup_pending", "error":e.to_string()})),
        }
        self.diverse_retry_at = None;
        self.head_sessions.clear();
        let guard = &mut self.swarm.behaviour_mut().dial_guard;
        guard.head_candidate = None;
        guard.world = self
            .world
            .as_ref()
            .filter(|w| w.validated.is_some())
            .cloned();
    }

    fn periodic_refresh(&mut self) {
        self.refresh_at = Instant::now() + Duration::from_secs(10);
        // A poll due during an existing fetch still owes one refresh after
        // that fetch finishes. Otherwise its early return below loses the
        // poll for another full interval, even if the peer has a newer head.
        if matches!(self.phase, Phase::Live)
            && (self.schema_job.is_some()
                || self.live.wait_peer.is_some()
                || self.live.wait_bundle.is_some()
                || !self.live.wait_blob.is_empty())
        {
            self.head_refresh_pending = true;
        }
        self.refresh();
    }

    fn refresh(&mut self) {
        if let Some(world) = self.world.as_ref().filter(|w| w.validated.is_some()) {
            self.retry_accepted_mirrors(world);
            self.retire_candidate_mirror(world);
        }
        if self
            .candidate
            .as_ref()
            .is_some_and(|w| !head_fresh(&w.head, now_ms()))
        {
            self.clear_candidate();
        }
        self.announce_head();
        if self.schema_job.is_some() {
            return;
        }
        if self.live.wait_peer.is_some()
            || self.live.wait_bundle.is_some()
            || !self.live.wait_blob.is_empty()
        {
            return;
        }
        if self.candidate.is_some() {
            if self.head_sessions.is_empty() {
                self.fetch_diverse_heads();
            }
            // B4.6: also poll accepted peers, including previous servers, for
            // newer heads while diversity for the held candidate is incomplete.
        }
        if self.candidate.is_none() && self.world.as_ref().is_some_and(|w| w.validated.is_none()) {
            if self
                .world
                .as_ref()
                .is_some_and(|w| head_fresh(&w.head, now_ms()))
            {
                self.candidate = self.world.clone();
                self.fetch_diverse_heads();
                return;
            }
        }
        let Some(w) = self.world.as_ref() else {
            return;
        };
        let Ok(trust) = build_trust(w, &self.root, now_ms()) else {
            self.recontact_relays();
            return;
        };
        let peers: Vec<_> = w
            .peer_records
            .iter()
            .filter(|(hs, _)| *hs != &self.local_bytes)
            .filter_map(|(hs, env)| {
                let pv = peer_validation(hs, &trust, now_ms(), &self.capacity, &w.package, w);
                let peer = validate_record(env, &pv).ok()?;
                let addr = peer.public_multiaddrs().ok()?.into_iter().next()?;
                Some((
                    PeerId::from_bytes(hs).ok()?,
                    Multiaddr::try_from(addr).ok()?,
                ))
            })
            .collect();
        if peers.is_empty() {
            self.recontact_relays();
            return;
        }
        if self.recontact_since.take().is_some() {
            self.recontact_news_at = None;
            self.swarm.behaviour_mut().dial_guard.recontact.clear();
        }
        for (pid, addr) in peers {
            self.swarm.add_peer_address(pid, addr.clone());
            if !self.swarm.is_connected(&pid) {
                let _ = self.swarm.dial(
                    DialOpts::peer_id(pid)
                        .addresses(vec![addr])
                        .allocate_new_port()
                        .build(),
                );
            }
            let id = self
                .swarm
                .behaviour_mut()
                .head_rr
                .send_request(&pid, CborBstr(Vec::new()));
            self.head_sessions.insert(id, pid);
        }
        self.deadline = Instant::now() + self.cfg.deadline;
    }

    /// `--recontact-relays`, live participant only. The periodic refresh asks the relays whose
    /// peer records in the HELD head are valid now. Those records live 600 s; after every relay
    /// was away for longer there is none, and without this the participant asks nobody for the
    /// rest of its life although the relays are back. Ask the contact targets of the start (the
    /// pinned bootstrap or the signed source document) and the members of the held head's
    /// control-signed relay set at their signed discovery endpoints. An answer is head news only:
    /// the fetch that follows reads the server's current peer record and runs every adoption check.
    fn recontact_relays(&mut self) {
        // The flag `--recontact-relays` is given by a supervisor that could read a run object BEFORE its
        // session existed (a join bundle beside its trust directory). A learner that joined through open
        // admission has no such file: its sidecar never got the flag, and after an outage longer than the
        // peer records live (600 s) it asked nobody for the rest of its life (the first production run on
        // hardware, 2026-12-18: the accepted head stood at 931 for 38 minutes; kit run g1). The same
        // sealed parameter is in the run object of the head this process has ACCEPTED (verified at
        // adoption): that is asked here, and the flag is no longer needed for it.
        if (!self.cfg.recontact_relays
            && !self.world.as_ref().is_some_and(world_seals_relay_loss_wait))
            || self.cfg.role != Role::Participant
            || !matches!(self.phase, Phase::Live)
        {
            return;
        }
        let now = now_ms();
        let mut targets: Vec<(PeerId, Multiaddr)> = Vec::new();
        for source in self.contact_sources.values() {
            if source.revoked || source.role == "rendezvous" || now > source.expiry_unix_ms.saturating_add(5000) {
                continue;
            }
            if let (Ok(pid), Ok(addr)) = (
                PeerId::from_bytes(&source.peer_id),
                Multiaddr::try_from(source.multiaddr.clone()),
            ) {
                targets.push((pid, addr));
            }
        }
        if let Some(rows) = self.world.as_ref().and_then(|w| open_body(&w.relay_set).ok()) {
            for row in rows.get("entries").and_then(|v| v.array()).ok().into_iter().flatten() {
                let Some(pid) = row.get("peer_id").and_then(|v| v.bytes()).ok()
                    .filter(|hs| *hs != self.local_bytes.as_slice())
                    .and_then(|hs| PeerId::from_bytes(hs).ok())
                else {
                    continue;
                };
                for endpoint in row.get("public_endpoints").and_then(|v| v.array()).ok().into_iter().flatten() {
                    if endpoint.get("service").and_then(|v| v.text()).ok() != Some("discovery") {
                        continue;
                    }
                    let Some(addr) = endpoint.get("multiaddr").and_then(|v| v.bytes()).ok()
                        .and_then(|b| Multiaddr::try_from(b.to_vec()).ok())
                    else {
                        continue;
                    };
                    if !targets.iter().any(|(p, a)| *p == pid && bare_addr(a) == bare_addr(&addr)) {
                        targets.push((pid, addr));
                    }
                }
            }
        }
        if self.recontact_since.is_none() {
            self.recontact_since = Some(Instant::now());
            eprintln!(
                "{}",
                json!({"event":"relay_recontact", "targets":targets.len(),
                    "detail":"no relay peer record of the held head is valid any more; asking the contact targets"})
            );
        }
        if let Some(at) = self.recontact_news_at {
            // A held candidate is a head this process could check and that waits for a second
            // server: the other relays are still on their way back, and a restart would wait for
            // the same thing. Give up only when nothing at all could be checked.
            if at.elapsed() > RECONTACT_GIVE_UP && self.candidate.is_none() {
                // Relays answer, and this process still cannot follow them. A new process joins
                // from the volume as any restarted participant does; an hour of holding helps nobody.
                fail(
                    St::RETRY_UNAVAILABLE,
                    "RECONTACT_FAILED relays answer with another head and none was adopted; restart this participant to rejoin",
                );
            }
        }
        if targets.is_empty() {
            return;
        }
        self.swarm.behaviour_mut().dial_guard.recontact = targets.clone();
        for (pid, addr) in targets {
            if self.head_sessions.values().any(|peer| *peer == pid) {
                continue;
            }
            self.swarm.add_peer_address(pid, addr.clone());
            if !self.swarm.is_connected(&pid) {
                let _ = self.swarm.dial(
                    DialOpts::peer_id(pid)
                        .addresses(vec![addr])
                        .allocate_new_port()
                        .build(),
                );
            }
            let id = self
                .swarm
                .behaviour_mut()
                .head_rr
                .send_request(&pid, CborBstr(Vec::new()));
            self.head_sessions.insert(id, pid);
        }
        self.deadline = Instant::now() + self.cfg.deadline;
    }

    fn observe_conflicts(&mut self, pointer: &[u8], head: &[u8], cert: &[u8]) -> Result<(), Fail> {
        let pk = control_pubkey(cert, &self.root).map_err(|s| ferr(s, "head authority"))?;
        for (record, bytes) in [("head-pointer", pointer), ("control-head", head)] {
            let doc = verify(record, bytes, |_| Some(pk)).map_err(|s| ferr(s, record))?;
            evidence_in_window(&doc, self.floor.as_ref())
                .map_err(|s| ferr(s, "retained history"))?;
            if let Err(e) = absorb_evidence(
                &self.cfg.volume,
                &mut self.evidence_log,
                &mut self.evidence,
                &doc,
            ) {
                self.quarantine_conflict();
                return Err(e);
            }
        }
        Ok(())
    }

    fn quarantine_conflict(&mut self) {
        if self
            .world
            .as_ref()
            .is_some_and(|w| self.evidence.disqualified(&cid(&w.head)))
            || self
                .floor
                .as_ref()
                .is_some_and(|f| self.evidence.disqualified(&f.head_cid))
        {
            self.head_quarantine = true;
        }
        self.sync_shared();
    }

    fn serve_peer(&self) -> Vec<u8> {
        let own = self.peer_env.as_ref().and_then(|env| {
            let doc = verify("peer-record", env, |_| Some(pubkey_of_seed(&self.seed))).ok()?;
            Some((doc.body.get("seq").ok()?.uint().ok()?, env))
        });
        let served = self.serving_world()
            .and_then(|w| w.peer_records.get(&self.local_bytes))
            .and_then(|env| Some((open_body(env).ok()?.get("seq").ok()?.uint().ok()?, env)));
        match (own, served) {
            // Certificate renewal can carry a newer signed local record in a
            // checked head candidate before it becomes the persisted record.
            (Some((a, own)), Some((b, served))) if a == b && own != served => Vec::new(),
            (Some((a, own)), Some((b, _))) if a > b => own.clone(),
            (_, Some((_, served))) => served.clone(),
            (Some((_, own)), None) => own.clone(),
            (None, None) => Vec::new(),
        }
    }

    fn serving_world(&self) -> Option<&World> {
        self.candidate
            .as_ref()
            .filter(|c| {
                self.world.as_ref().is_none_or(|w| {
                    c.floor.generation > w.floor.generation
                        || (c.floor.lineage_id == w.floor.lineage_id && c.floor.seq >= w.floor.seq)
                })
            })
            .or(self.world.as_ref())
    }

    fn announce_head(&mut self) {
        if self.cfg.role != Role::Relay {
            return;
        }
        let Some(w) = self.serving_world() else {
            return;
        };
        let pointer = w.pointer.clone();
        let topic = gossipsub::IdentTopic::new(format!("/parallax/{}/heads", w.run_id));
        let mut known: BTreeSet<Vec<u8>> = w.peer_records.keys().cloned().collect();
        if let Some(accepted) = &self.world {
            known.extend(accepted.peer_records.keys().cloned());
        }
        let participants: Vec<_> = self
            .swarm
            .connected_peers()
            .copied()
            .filter(|pid| !known.contains(&pid.to_bytes()))
            .filter(|pid| !self.gate.shared.on || self.gate_class(pid) != PeerClass::Guest)
            .collect();
        let _ = self
            .swarm
            .behaviour_mut()
            .gossip
            .publish(topic, pointer.clone());
        // [DECISION] B4.4: trainers receive direct head news from their relay,
        // outside the mesh. A nonempty head-fetch request carries the signed
        // pointer on an existing authenticated connection; it grants no dial or route.
        for peer in participants {
            self.swarm
                .behaviour_mut()
                .head_rr
                .send_request(&peer, CborBstr(pointer.clone()));
        }
    }

    fn serve_bundle(&self) -> Vec<u8> {
        let Some(w) = self.serving_world() else {
            return Vec::new();
        };
        if self.head_quarantine || !head_fresh(&w.head, now_ms()) {
            return Vec::new();
        }
        // A head fetch already in flight may carry an older local record.
        // The child sequence authority supplies the server record in every
        // served bootstrap, even while its head awaits diversity adoption.
        let peer = self.serve_peer();
        if peer.is_empty() {
            return Vec::new();
        }
        let mut refreshed;
        let w = if w.peer_records.get(&self.local_bytes) != Some(&peer) {
            refreshed = w.clone();
            refreshed.peer_records.insert(self.local_bytes.clone(), peer);
            if regenerate_bundle(&mut refreshed).is_err() {
                return Vec::new();
            }
            &refreshed
        } else {
            w
        };
        if !self.cfg.withhold && !self.cfg.uncertified {
            return w.bundle.to_vec();
        }
        let mut v = match decode(&w.bundle) {
            Ok(v) => v,
            Err(_) => return Vec::new(),
        };
        if let Value::Map(m) = &mut v {
            if self.cfg.withhold {
                m.remove("control_head");
            }
            if self.cfg.uncertified {
                m.insert("cert_chains".into(), Value::Array(Vec::new()));
            }
        }
        encode(&v).unwrap_or_default()
    }

    fn serve_head(&self) -> Vec<u8> {
        let Some(w) = self.serving_world() else {
            return Vec::new();
        };
        if self.head_quarantine || !head_fresh(&w.head, now_ms()) {
            return Vec::new();
        }
        let body = cbor::map(&[
            ("head_pointer", Value::Bytes(w.pointer.clone())),
            ("control_head", Value::Bytes(w.head.clone())),
        ]);
        encode(&body).unwrap_or_default()
    }

    fn handle_gossip(&mut self, prop: PeerId, id: gossipsub::MessageId, msg: gossipsub::Message) {
        let Some(source) = msg.source else {
            let _ = self
                .swarm
                .behaviour_mut()
                .gossip
                .report_message_validation_result(&id, &prop, gossipsub::MessageAcceptance::Reject);
            self.note_reject(prop);
            return;
        };
        let topic = msg.topic.as_str().to_string();
        let verdict = self.judge_gossip(&topic, &msg.data, &source.to_bytes());
        let accept = verdict.forward();
        if topic.ends_with("/heads") {
            if let Some(w) = &self.world {
                let prev = w.pointer.clone();
                let key = format!("/parallax/v1/head/{}", w.run_id);
                self.persist_pointer_conflict(key.as_bytes(), &msg.data, &prev);
            }
            if accept {
                if self.candidate.as_ref().is_some_and(|w| {
                    w.pointer == msg.data
                        && !w.served_by.contains(&source.to_bytes())
                        && self.candidate_peer_valid(w, &source)
                }) && !self.head_sessions.values().any(|p| *p == source)
                {
                    // Another certified relay now serves our held bytes. Collect its
                    // authenticated envelope immediately, without re-fetching closure.
                    let request = self
                        .swarm
                        .behaviour_mut()
                        .head_rr
                        .send_request(&source, CborBstr(Vec::new()));
                    self.head_sessions.insert(request, source);
                    self.deadline = Instant::now() + self.cfg.deadline;
                } else if self.world.as_ref().is_none_or(|w| w.pointer != msg.data)
                    && self.serving_world().is_none_or(|w| w.pointer != msg.data)
                {
                    self.note_head_refresh();
                }
            }
        }
        // insert_route() is always false. Do not touch kad here.
        debug_assert!(!verdict.insert_route());
        let _ = self
            .swarm
            .behaviour_mut()
            .gossip
            .report_message_validation_result(
                &id,
                &prop,
                if accept {
                    gossipsub::MessageAcceptance::Accept
                } else if verdict == GossipVerdict::Reject(St::RETRY_UNAVAILABLE) {
                    gossipsub::MessageAcceptance::Ignore
                } else {
                    gossipsub::MessageAcceptance::Reject
                },
            );
        if accept {
            self.shared.lock().expect("s").gossip_accept += 1;
            if topic.ends_with("/relays") {
                if let Ok(body) = open_body(&msg.data) {
                    if let Ok(hs) = body
                        .get("peer_id")
                        .and_then(|v| v.bytes())
                        .map(|b| b.to_vec())
                    {
                        if let Ok(seq) = body.get("seq").and_then(|v| v.uint()) {
                            let prev = self.health.get(&hs).map(|(s, _)| *s).unwrap_or(0);
                            if seq > prev {
                                self.health.insert(hs, (seq, msg.data.clone()));
                            }
                        }
                    }
                }
            }
        } else if verdict != GossipVerdict::Reject(St::RETRY_UNAVAILABLE) {
            // Local trust may still be warming or waiting for diverse heads.
            // Ignore drops without forwarding or GossipSub P4/app penalties.
            self.note_reject(prop);
        }
        self.sync_shared();
    }

    fn judge_gossip(&self, topic: &str, value: &[u8], source: &[u8]) -> GossipVerdict {
        let Some(w) = &self.world else {
            return GossipVerdict::Reject(St::RETRY_UNAVAILABLE);
        };
        if w.validated.is_none() {
            return GossipVerdict::Reject(St::RETRY_UNAVAILABLE);
        }
        let now = now_ms();
        let trust = match build_trust(w, &self.root, now) {
            Ok(t) => t,
            // This failure depends only on our local closure, before inspecting
            // the incoming record. Drop it without charging its propagator.
            Err(_) => return GossipVerdict::Reject(St::RETRY_UNAVAILABLE),
        };
        // RelaySet membership was certified at head time; require the source's
        // operator/RoleCert chain to remain eligible at this receipt time too.
        if !trust.roles.iter().any(|role| role.peer_id() == source && role.role() == "relay") {
            return GossipVerdict::Reject(St::ROLE_DENIED);
        }
        let predecessors = predecessor_controls(w, &self.root, &trust);
        let pred = predecessors.as_slice();
        let dht = DhtValidator {
            root: &self.root,
            control: &trust.control,
            chain: &trust.chain,
            now,
            peer: None,
            predecessor_controls: pred,
            evidence: &self.evidence,
            revocations: &trust.crl,
        };
        let stored_ptr = w.pointer.clone();
        validate_gossip_message(
            topic,
            value,
            &GossipValidation {
                libp2p_signature_valid: true,
                source,
                relay_set: &trust.set,
                dht: &dht,
                stored_pointer: Some(stored_ptr.as_slice()),
                last_health_seq: &self
                    .health
                    .iter()
                    .map(|(p, (s, _))| (p.clone(), *s))
                    .collect(),
            },
        )
    }

    fn peer_application_score(&mut self, peer: PeerId, peers_on_ip: usize) -> f64 {
        let p = GossipParameters::b4();
        if let Some(pen) = self.penalties.get_mut(&peer) {
            let now = pen.origin.elapsed().as_millis().min(u64::MAX as u128) as u64;
            return pen.history.application_score(now, peers_on_ip, &p)
                .unwrap_or(p.graylist_app_score);
        }
        let ip_score = -10.0 * peers_on_ip.saturating_sub(1) as f64;
        if self.penalties.len() >= 4096 { p.graylist_app_score + ip_score } else { ip_score }
    }

    fn peers_on_ip(&self, peer: PeerId) -> usize {
        let Some(ips) = self.peer_ips.get(&peer) else { return 1; };
        self.peer_ips.values().filter(|other| other.iter().any(|ip| ips.contains(ip))).count().max(1)
    }

    fn note_reject(&mut self, peer: PeerId) {
        let peers_on_ip = self.peers_on_ip(peer);
        self.shared.lock().expect("s").gossip_reject += 1;
        let p = GossipParameters::b4();
        // Bound identities as well as the per-identity event queue. Never evict
        // a live penalty to make room for a new attacker-controlled identity.
        if self.penalties.len() >= 4096 && !self.penalties.contains_key(&peer) {
            let _ = self.swarm.behaviour_mut().gossip
                .set_application_score(&peer, p.graylist_app_score);
            let _ = self.swarm.disconnect_peer_id(peer);
            return;
        }
        let pen = self.penalties.entry(peer).or_insert_with(|| Pen {
            history: InvalidHistory::default(), origin: Instant::now(),
        });
        let now = pen.origin.elapsed().as_millis().min(u64::MAX as u128) as u64;
        if pen.history.invalid(now, &p).is_err() {
            let _ = self.swarm.disconnect_peer_id(peer);
            return;
        }
        let score = pen.history.application_score(now, peers_on_ip, &p)
            .unwrap_or(p.graylist_app_score);
        let _ = self.swarm.behaviour_mut().gossip.set_application_score(&peer, score);
    }

    fn decay_penalties(&mut self) {
        let p = GossipParameters::b4();
        let mut done = Vec::new();
        let counts: HashMap<_, _> = self.penalties.keys().map(|peer| (*peer, self.peers_on_ip(*peer))).collect();
        for (peer, pen) in &mut self.penalties {
            let peers_on_ip = counts[peer];
            let now = pen.origin.elapsed().as_millis().min(u64::MAX as u128) as u64;
            let score = pen.history.application_score(now, peers_on_ip, &p)
                .unwrap_or(p.graylist_app_score);
            let _ = self.swarm.behaviour_mut().gossip.set_application_score(peer, score);
            if !pen.history.graylisted(now) && pen.history.retained_events() == 0 {
                done.push(*peer);
            }
        }
        for peer in done { self.penalties.remove(&peer); }
    }

    fn sign_over(&self, record: &str, mut body: Value, seq: u64) -> Result<Vec<u8>, St> {
        put_map(&mut body, "peer_id", Value::Bytes(self.local_bytes.clone()))?;
        // relay-health has a closed field set. node_pubkey is peer-record only.
        if record == "peer-record" {
            let pk = pubkey_of_seed(&self.seed);
            put_map(&mut body, "node_pubkey", Value::Bytes(pk.to_vec()))?;
        }
        put_map(&mut body, "seq", Value::Uint(seq))?;
        let t = now_ms();
        put_map(&mut body, "time_unix_ms", Value::Uint(t))?;
        let exp = if record == "relay-health" {
            t + 15_000
        } else {
            t + 600_000
        };
        put_map(&mut body, "expiry_unix_ms", Value::Uint(exp))?;
        cbor::sign_bytes_with_limit(record, &encode(&body)?, &self.seed, cbor::envelope_limit(record))
    }

    fn note_head_refresh(&mut self) {
        if matches!(self.phase, Phase::Live) {
            // Validated successor news can arrive during a current fetch.
            // Preserve one wake until it finishes; calling refresh while busy
            // would consume the hint and postpone it to the periodic turn.
            self.head_refresh_pending = true;
            self.schedule_head_refresh();
        } else {
            self.refresh_at = Instant::now();
        }
    }

    fn observe_direct_head_announcement(&mut self, peer: &PeerId, pointer: &[u8]) {
        if self.cfg.role != Role::Participant {
            return;
        }
        if let Some(w) = &self.world {
            if w.peer_records.contains_key(&peer.to_bytes()) && pointer != w.pointer {
                let key = format!("/parallax/v1/head/{}", w.run_id);
                if !matches!(self.judge(&key, pointer, Some(&w.pointer)), Verdict::Reject(_)) {
                    self.note_head_refresh();
                }
            }
        }
    }

    fn schedule_head_refresh(&mut self) {
        if !self.head_refresh_pending {
            return;
        }
        if !matches!(self.phase, Phase::Live) {
            self.head_refresh_pending = false;
            return;
        }
        if self.schema_job.is_none()
            && self.head_sessions.is_empty()
            && self.live.wait_peer.is_none()
            && self.live.wait_bundle.is_none()
            && self.live.wait_blob.is_empty()
            && self.pending_warm.is_empty()
        {
            self.head_refresh_pending = false;
            self.refresh_at = Instant::now();
        }
    }

    fn cmd(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::RefreshHead => {
                // Coalesce read-triggered refreshes into the original live
                // fetch. Do not replace an in-flight request, its deadline,
                // candidate, accepted floor or validation job.
                if self.cfg.role == Role::Participant && matches!(self.phase, Phase::Live) {
                    // Retain one scheduling hint while the original fetch is
                    // busy. Its completion must not lose a refused reader's
                    // wakeup until the next periodic interval. This flag is
                    // no authority and never replaces that fetch's inputs.
                    self.note_head_refresh();
                }
            }
            Cmd::Judge {
                key,
                value,
                stored,
                reply,
            } => {
                let v = self.judge(&key, &value, stored.as_deref());
                let status = v.status();
                let _ = reply.send(self.reply_status(status, ""));
            }
            Cmd::PublishEvil { reply } => {
                let Some(bytes) = self.evil.clone() else {
                    let _ = reply.send(self.reply_status(St::ROLE_DENIED, "evil gossip disarmed"));
                    return;
                };
                let Some(run) = self.world.as_ref().map(|w| w.run_id.clone()) else {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "not adopted"));
                    return;
                };
                let topic = gossipsub::IdentTopic::new(format!("/parallax/{run}/relays"));
                match self.swarm.behaviour_mut().gossip.publish(topic, bytes) {
                    Ok(_) => {
                        let _ = reply.send(Reply::ok());
                    }
                    Err(e) => {
                        let _ =
                            reply.send(self.reply_status(St::RETRY_UNAVAILABLE, &e.to_string()));
                    }
                }
            }
            Cmd::PublishPeer { body, reply } => {
                if self.cfg.role != Role::Relay {
                    let _ = reply.send(self.reply_status(St::ROLE_DENIED, "participant"));
                    return;
                }
                let Some(w) = &self.world else {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "not adopted"));
                    return;
                };
                // Peer renewal needs authenticated certificates and sequence
                // checks, but does not confer head adoption or dial authority.
                if let Err(s) = build_trust(w, &self.root, now_ms()) {
                    let _ = reply.send(self.reply_status(s, "trust"));
                    return;
                }
                let value = match decode(&body) {
                    Ok(v) => v,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "body"));
                        return;
                    }
                };
                let served_seq = match open_body(&self.serve_peer())
                    .and_then(|body| body.get("seq").and_then(|v| v.uint()))
                {
                    Ok(seq) => seq,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "local peer authority"));
                        return;
                    }
                };
                let Some(next) = self.seq.max(served_seq).checked_add(1) else {
                    let _ = reply.send(self.reply_status(St::RECORD_REJECTED, "seq"));
                    return;
                };
                let env = match self.sign_over("peer-record", value, next) {
                    Ok(e) => e,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "sign"));
                        return;
                    }
                };
                let w = self.world.as_ref().unwrap();
                let trust = match build_trust(w, &self.root, now_ms()) {
                    Ok(t) => t,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "trust"));
                        return;
                    }
                };
                let pv = peer_validation(
                    &self.local_bytes,
                    &trust,
                    now_ms(),
                    &self.capacity,
                    &w.package,
                    w,
                );
                if let Err(s) = validate_record(&env, &pv) {
                    let _ = reply.send(self.reply_status(s, "peer record"));
                    return;
                }
                let key = format!("/parallax/peer/{}", self.local);
                if let Verdict::Reject(s) = self.judge(&key, &env, None) {
                    let _ = reply.send(self.reply_status(s, "peer sequence authority"));
                    return;
                }
                let mut candidate = w.clone();
                candidate
                    .peer_records
                    .insert(self.local_bytes.clone(), env.clone());
                if let Err(s) = regenerate_bundle(&mut candidate) {
                    let _ = reply.send(self.reply_status(s, "bundle"));
                    return;
                }
                let mut pending = self.candidate.clone();
                if let Some(w) = pending.as_mut() {
                    // A pending head may renew or revoke our role certificate.
                    // Never replace its valid record with bytes valid only in
                    // the older accepted world's certificate context.
                    let valid = build_trust(w, &self.root, now_ms()).and_then(|trust| {
                        let pv = peer_validation(&self.local_bytes, &trust, now_ms(),
                            &self.capacity, &w.package, w);
                        validate_record(&env, &pv).map(|_| ())
                    });
                    if let Err(s) = valid {
                        let _ = reply.send(self.reply_status(s, "candidate peer record"));
                        return;
                    }
                    w.peer_records.insert(self.local_bytes.clone(), env.clone());
                    if let Err(s) = regenerate_bundle(w) {
                        let _ = reply.send(self.reply_status(s, "candidate bundle"));
                        return;
                    }
                }
                let worlds: Vec<_> = std::iter::once(&candidate).chain(pending.iter()).collect();
                if let Err(e) = persist_publication_blobs(&self.cfg.volume, &worlds) {
                    let _ = reply.send(self.reply_status(St::REFUSED_STATE, &e.to_string()));
                    return;
                }
                // Once signed bytes reach the authority files, a partial write
                // must stop the child rather than permit re-signing this seq.
                atomic_write(&self.cfg.volume.join("peer-record.cbor"), &env)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                persist_peer_sequence(&self.cfg, &self.seed, self.seq, next)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                self.seq = next;
                self.peer_env = Some(env.clone());
                let mut authority = verified_peerstore(&self.cfg.volume);
                authority.insert(self.local_bytes.clone(), env);
                save_peerstore(&self.cfg.volume, &authority);
                self.swarm.behaviour_mut().dial_guard.world =
                    candidate.validated.as_ref().map(|_| candidate.clone());
                self.world = Some(candidate);
                self.candidate = pending;
                if let Some(w) = &self.candidate {
                    atomic_write(&self.cfg.volume.join("candidate.cbor"), &w.bundle)
                        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                }
                atomic_write(&self.cfg.volume.join("world.cbor"), &self.world.as_ref().unwrap().bundle)
                    .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                if self.world.as_ref().is_some_and(|w| w.validated.is_some()) {
                    self.publish_local_record();
                }
                self.sync_shared();
                let mut r = Reply::ok();
                r.extra = json!({"seq": next});
                let _ = reply.send(r);
            }
            Cmd::PublishHealth { body, reply } => {
                if self.cfg.role != Role::Relay {
                    let _ = reply.send(self.reply_status(St::ROLE_DENIED, "participant"));
                    return;
                }
                let value = match decode(&body) {
                    Ok(v) => v,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "body"));
                        return;
                    }
                };
                let prev = self
                    .health
                    .get(&self.local_bytes)
                    .map(|(s, _)| *s)
                    .unwrap_or(0);
                let env = match self.sign_over("relay-health", value, prev + 1) {
                    Ok(e) => e,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "sign"));
                        return;
                    }
                };
                let Some(w) = &self.world else {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "not adopted"));
                    return;
                };
                let trust = match build_trust(w, &self.root, now_ms()) {
                    Ok(t) => t,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "trust"));
                        return;
                    }
                };
                if let Err(s) =
                    validate_relay_health(&env, trust.chain.context(), &trust.set, now_ms(), prev)
                {
                    let _ = reply.send(self.reply_status(s, "health"));
                    return;
                }
                let topic = gossipsub::IdentTopic::new(format!("/parallax/{}/relays", w.run_id));
                if let Err(e) = self
                    .swarm
                    .behaviour_mut()
                    .gossip
                    .publish(topic, env.clone())
                {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, &e.to_string()));
                    return;
                }
                self.health
                    .insert(self.local_bytes.clone(), (prev + 1, env));
                self.sync_shared();
                let _ = reply.send(Reply::ok());
            }
            Cmd::PublishHead {
                base_head_cid,
                pointer,
                head,
                blobs,
                reply,
            } => {
                let timing = Instant::now();
                if self.cfg.role != Role::Relay {
                    let _ = reply.send(self.reply_status(St::ROLE_DENIED, "participant"));
                    return;
                }
                if !self.publication_base_matches(base_head_cid.as_deref()) {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "publication base changed"));
                    return;
                }
                let Some(old) = self.world.as_ref() else {
                    let _ = reply.send(self.reply_status(St::RETRY_UNAVAILABLE, "not adopted"));
                    return;
                };
                let mut candidate = old.clone();
                if let Some(env) = &self.peer_env {
                    candidate.peer_records.insert(self.local_bytes.clone(), env.clone());
                }
                for (c, bytes) in blobs {
                    if cid(&bytes) != c || bytes.len() > BUNDLE_CAP {
                        let _ = reply.send(self.reply_status(St::RECORD_REJECTED, "blob cid/size"));
                        return;
                    }
                    candidate.blobs_mut().insert(c, bytes);
                }
                candidate.head = head.clone();
                candidate.pointer = pointer.clone();
                candidate.served_by.clear();
                candidate.validated = None;
                let result = (|| -> Result<World, Fail> {
                    let hb = open_body(&head).map_err(|s| ferr(s, "head"))?;
                    candidate.relay_set = candidate
                        .blobs
                        .get(&must_bytes(&hb, "relay_set_cid")?)
                        .cloned()
                        .ok_or_else(|| ferr(St::RECORD_REJECTED, "relay set"))?;
                    candidate.crl = candidate
                        .blobs
                        .get(&must_bytes(&hb, "crl_cid")?)
                        .cloned()
                        .ok_or_else(|| ferr(St::RECORD_REJECTED, "crl"))?;
                    let lineage = hb
                        .get("lineage_id")
                        .and_then(|v| v.text())
                        .map_err(|s| ferr(s, "lineage"))?;
                    let signer = must_bytes(&hb, "signer_key_id")?;
                    let root_id = cbor::kid(&self.root);
                    for bytes in candidate.blobs.values().filter(|b| candidate_for_signer(b, &root_id)) {
                        if let Ok(doc) = verify("control-service-cert", bytes, |_| Some(self.root))
                        {
                            if doc.body.get("lineage_id").and_then(|v| v.text()).ok()
                                == Some(lineage)
                                && doc
                                    .body
                                    .get("subject_pubkey")
                                    .and_then(|v| v.bytes())
                                    .ok()
                                    .and_then(|b| <[u8; 32]>::try_from(b).ok())
                                    .is_some_and(|pk| cbor::kid(&pk) == signer)
                            {
                                if candidate.control_cert != *bytes
                                    && !candidate.historical_certs.contains(&candidate.control_cert)
                                {
                                    candidate
                                        .historical_certs
                                        .push(candidate.control_cert.clone());
                                }
                                candidate.control_cert = bytes.clone();
                            }
                        }
                    }
                    let mut hops: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
                    for bytes in candidate.blobs.values().filter(|b| candidate_for_signer(b, &root_id)) {
                        if let Ok(doc) = verify("lineage-succession", bytes, |_| Some(self.root)) {
                            if doc.body.get("run_id").and_then(|v| v.text()).ok()
                                == Some(candidate.run_id.as_str())
                            {
                                if let Ok(generation) =
                                    doc.body.get("new_generation").and_then(|v| v.uint())
                                {
                                    hops.insert(generation, bytes.clone());
                                }
                            }
                        }
                    }
                    if !hops.is_empty() {
                        candidate.successions = hops.into_values().collect();
                    }
                    self.observe_conflicts(&pointer, &head, &candidate.control_cert)?;

                    refresh_cert_chains(&mut candidate, &self.root)
                        .map_err(|s| ferr(s, "certificate refresh"))?;
                    regenerate_bundle(&mut candidate).map_err(|s| ferr(s, "bundle"))?;
                    // Evidence changes survive rejection; accepted blob storage does not.
                    let world = adopt_bundle(
                        AdoptionInput::Publication(&candidate.bundle, candidate.blobs),
                        &self.root,
                        now_ms(),
                        &self.capacity,
                        &BTreeSet::new(),
                        self.floor.as_ref(),
                        &mut self.evidence,
                        &mut self.evidence_log,
                        &self.cfg.volume,
                        &verified_peerstore(&self.cfg.volume),
                        self.previous.as_ref(),
                        &self.local_bytes,
                        None,
                    )?;
                    let key = format!("/parallax/v1/head/{}", world.run_id);
                    match judge_bytes(
                        &world,
                        &self.root,
                        now_ms(),
                        &self.capacity,
                        &self.evidence,
                        key.as_bytes(),
                        &pointer,
                        self.world.as_ref().map(|w| w.pointer.as_slice()),
                    ) {
                        Verdict::Reject(s) => return Err(ferr(s, "pointer dht")),
                        _ => {}
                    }
                    Ok(world)
                })();
                let mut world = match result {
                    Ok(w) => w,
                    Err(e) => {
                        self.record_trust_rejection(&e, None);
                        self.quarantine_conflict();
                        let _ = reply.send(self.reply_status(e.status, &e.detail));
                        return;
                    }
                };
                if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
                    eprintln!("{}", json!({"event":"publication_apply_time", "elapsed_ms":timing.elapsed().as_millis()}));
                }
                // This checked publication supersedes prior discovery work.
                // An old equal-floor response must not erase the new candidate
                // while it is still collecting independent serving provenance.
                self.live = LiveFetch::default();
                self.pending_warm.clear();
                self.responders.clear();
                self.failed_responders.clear();
                self.failed_retry.clear();
                self.head_sessions.clear();
                self.diverse_retry_at = None;
                self.swarm.behaviour_mut().dial_guard.head_candidate = None;
                let run = world.run_id.clone();
                let key = format!("/parallax/v1/head/{run}");
                if world.validated.is_none()
                    && self.world.as_ref().is_some_and(|w| w.validated.is_some())
                {
                    regenerate_bundle(&mut world).unwrap_or_else(|s| fail(s, "candidate bundle"));
                    persist_candidate_bundle(&self.cfg.volume, &world)
                        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
                    self.candidate = Some(world);
                    self.fetch_diverse_heads();
                } else {
                    self.finish_adopt(world);
                }
                self.announce_head();
                let rec = kad_record(&key, pointer.clone());
                let _ = RecordStore::put(self.swarm.behaviour_mut().kad.store_mut(), rec.clone());
                let _ = self
                    .swarm
                    .behaviour_mut()
                    .kad
                    .put_record(rec, kad::Quorum::One);
                let topic = gossipsub::IdentTopic::new(format!("/parallax/{run}/heads"));
                let _ = self.swarm.behaviour_mut().gossip.publish(topic, pointer);
                self.sync_shared();
                if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
                    eprintln!("{}", json!({"event":"publication_complete_time", "elapsed_ms":timing.elapsed().as_millis()}));
                }
                let _ = reply.send(Reply::ok());
            }
            Cmd::Probe {
                peer_id,
                incarnation,
                sequence,
                reply,
            } => {
                // [DECISION] C-RC2-12/14: until S4 integrates runtime RpcAuth authority,
                // this local liveness hook is explicitly test-only and emits no wire artifact.
                if !self.cfg.test_probe {
                    let _ =
                        reply.send(self.reply_status(St::ROLE_DENIED, "probe hook is test-only"));
                    return;
                }
                let result = (|| -> cbor::Result<(Vec<Value>, Value)> {
                    if self.cfg.role != Role::Relay {
                        return Err(St::ROLE_DENIED);
                    }
                    if incarnation == 0 || sequence == 0 {
                        return Err(St::INCARNATION_STALE);
                    }
                    let w = self.world.as_ref().ok_or(St::RETRY_UNAVAILABLE)?;
                    if self.head_quarantine {
                        return Err(St::HEAD_EQUIVOCATION);
                    }
                    if !head_fresh(&w.head, now_ms()) {
                        return Err(St::HEAD_STALE);
                    }
                    let trust = build_trust(w, &self.root, now_ms())?;
                    if !trust.set.contains(&self.local_bytes) {
                        return Err(St::NOT_IN_RELAY_SET);
                    }
                    let pid: PeerId = peer_id.parse().map_err(|_| St::CERT_INVALID)?;
                    if !trust.set.contains(&pid.to_bytes()) {
                        return Err(St::NOT_IN_RELAY_SET);
                    }
                    let set = open_body(&w.relay_set)?;
                    let row = set
                        .get("entries")?
                        .array()?
                        .iter()
                        .find(|r| {
                            r.get("peer_id").and_then(|v| v.bytes()).ok()
                                == Some(pid.to_bytes().as_slice())
                        })
                        .ok_or(St::NOT_IN_RELAY_SET)?;
                    let endpoints: Vec<Value> = row
                        .get("public_endpoints")?
                        .array()?
                        .iter()
                        .filter(|e| e.get("service").and_then(|v| v.text()).ok() == Some("bulk"))
                        .cloned()
                        .collect();
                    if endpoints.is_empty() {
                        return Err(St::RETRY_UNAVAILABLE);
                    }
                    let own = open_body(self.peer_env.as_ref().ok_or(St::CERT_INVALID)?)?;
                    let ctx = trust.chain.context();
                    let body = cbor::map(&[
                        ("v", 1.into()),
                        ("run_genesis_id", ctx.run_genesis_id.clone().into()),
                        ("run_id", ctx.run_id.clone().into()),
                        ("lineage_id", ctx.lineage_id.clone().into()),
                        (
                            "participant_id",
                            cbor::participant_id(&pubkey_of_seed(&self.seed)).into(),
                        ),
                        ("incarnation", incarnation.into()),
                        ("method", "Probe".into()),
                        ("protocol_version", 1.into()),
                        ("package_digest", own.get("package_digest")?.clone()),
                        ("payload_digest", Value::Bytes(cbor::sha256(&[]).to_vec())),
                        ("sequence", sequence.into()),
                    ]);
                    Ok((endpoints, body))
                })();
                let (endpoints, body) = match result {
                    Ok(v) => v,
                    Err(s) => {
                        let _ = reply.send(self.reply_status(s, "bulk probe"));
                        return;
                    }
                };
                let seed = self.seed;
                let local = self.local_bytes.clone();
                tokio::task::spawn_blocking(move || {
                    let result = (|| -> cbor::Result<Vec<Json>> {
                        let auth = sign("rpc-auth", &body, &seed)?;
                        let mut observations = Vec::new();
                        for endpoint in endpoints {
                            let endpoint_bytes = encode(&endpoint)?;
                            let status = python_status(
                                json!({"operation":"probe", "endpoint":hex::encode(&endpoint_bytes), "auth":hex::encode(&auth)}),
                                Duration::from_secs(7),
                            )?;
                            if status != St::OK {
                                return Err(status);
                            }
                            observations.push(json!({"probing_peer_id_hex":hex::encode(&local), "endpoint_hex":hex::encode(endpoint_bytes), "status":status.to_string()}));
                        }
                        Ok(observations)
                    })();
                    let r = match result {
                        Ok(rows) => {
                            let mut r = Reply::ok();
                            r.extra = json!({"observations":rows});
                            r
                        }
                        Err(s) => Reply::from_status(&s.to_string(), s as u32, "bulk probe"),
                    };
                    let _ = reply.send(r);
                });
            }
        }
    }
}

fn put_map(v: &mut Value, k: &str, val: Value) -> cbor::Result<()> {
    match v {
        Value::Map(m) => {
            m.insert(k.to_string(), val);
            Ok(())
        }
        _ => Err(St::RECORD_REJECTED),
    }
}

fn route_limits(world: &World) -> cbor::Result<Option<BucketLimits>> {
    let head = open_body(&world.head)?;
    let run_cid = head.get("run_object_cid")?.bytes()?;
    let bytes = world.blobs.get(run_cid).ok_or(St::RETRY_UNAVAILABLE)?;
    let run = open_body(bytes)?;
    if run.has("sybil_policy") {
        Ok(Some(BucketLimits::from_run_object(&run)?))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn route_plan(peer: &pxp2p::parallax_trust::ValidatedPeer, handshake: &[u8], address: &[u8],
    set: &ValidatedRelaySet, bucket: &[BucketEntry], now: u64,
    revocations: &pxp2p::parallax_trust::Revocations, limits: Option<BucketLimits>) -> cbor::Result<RoutePlan> {
    match limits {
        Some(limits) => scaled_add_address(peer, handshake, address, set, bucket, now, revocations, limits),
        None => gated_add_address(peer, handshake, address, set, bucket, now, revocations)
            .map(|entry| RoutePlan { entry, remove: None, refresh: false }),
    }
}

fn topic_score() -> gossipsub::TopicScoreParams {
    GossipParameters::b4().topic_score()
}

fn normalize_ip(ip: std::net::IpAddr) -> std::net::IpAddr {
    match ip {
        std::net::IpAddr::V6(ip) => ip.to_ipv4_mapped().map(std::net::IpAddr::V4).unwrap_or(std::net::IpAddr::V6(ip)),
        ip => ip,
    }
}

fn addr_ip(addr: &[u8]) -> Option<std::net::IpAddr> {
    let ma = Multiaddr::try_from(addr.to_vec()).ok()?;
    ma.iter().find_map(|p| match p {
        Protocol::Ip4(ip) => Some(std::net::IpAddr::V4(ip)),
        Protocol::Ip6(ip) => Some(ip.to_ipv4_mapped().map(std::net::IpAddr::V4).unwrap_or(std::net::IpAddr::V6(ip))),
        _ => None,
    })
}
fn addrs_share_ip(a: &std::net::IpAddr, b: &Option<std::net::IpAddr>) -> bool {
    b.as_ref() == Some(a)
}

pub async fn run() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init()
        .ok();
    let mut cfg = parse_cfg();
    let contact_started = Instant::now();
    match python_status(json!({"operation":"self-check"}), schema_deadline()) {
        Ok(St::OK) => {}
        Ok(s) => fail(s, "schema adapter self-check"),
        Err(St::RETRY_UNAVAILABLE) => fail(schema_deadline_expired("self-check", contact_started), "schema adapter self-check"),
        Err(s) => fail(s, "schema adapter self-check"),
    }
    if cfg.api.starts_with("unix:") {
        fail(
            St::ROLE_DENIED,
            "unix api is not served in this slice; use 127.0.0.1",
        );
    }
    let api_addr: SocketAddr = cfg
        .api
        .parse()
        .unwrap_or_else(|_| fail(St::ROLE_DENIED, "api address"));
    if api_addr.ip() != std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST) {
        fail(St::ROLE_DENIED, "api bind must be 127.0.0.1");
    }
    // The supervisor already reserved its generation under .identity.lock.
    // Hold a separate lifetime publisher lock so two native children cannot
    // sign different peer records at the same sequence in this mode.
    let _identity_guard = open_blob_volume(&cfg.volume)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("native volume unavailable: {e}")));
    if !cfg.supervised_identity { bump_generation(&cfg.volume); }
    let (seed, seq) = load_seed(&mut cfg);
    let root = load_root(&cfg);
    recover_publication_blobs(&cfg.volume)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    let capacity = load_capacity(&cfg.volume);
    let (floor, recovery) = {
        let checkpoint = accepted_state(&cfg.volume);
        (load_floor(&cfg.volume, checkpoint.as_ref()), accepted_bundle(&cfg.volume, checkpoint.as_ref()))
    };
    let evidence_log = load_evidence(&cfg.volume);
    let mut startup_evidence = EquivocationTracker::default();
    let mut kp_bytes = seed;
    let kp = identity::Keypair::ed25519_from_bytes(&mut kp_bytes)
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("keypair: {e}")));
    let local = PeerId::from(kp.public());
    let local_bytes = local.to_bytes();
    let expect = peer_id(&pubkey_of_seed(&seed));
    if local_bytes != expect {
        fail(St::CERT_INVALID, "libp2p PeerId != contract peer id");
    }
    let peer_env = std::fs::read(cfg.volume.join("peer-record.cbor")).ok();
    if let Some(env) = &peer_env {
        match open_body(env).and_then(|b| b.get("seq").and_then(|v| v.uint())) {
            Ok(s) if s == seq => {}
            _ => fail(St::REFUSED_STATE, "peer seq mismatch"),
        }
    }
    let (plan, contact_run) = contact_plan(&cfg, &root, now_ms()).unwrap_or_else(|s| fail(s, "bootstrap inputs"));
    let contact_sources: BTreeMap<_, _> = plan.sources.iter().cloned().map(|s| (s.peer_id.clone(), s)).collect();
    let server = cfg.role == Role::Relay;
    let gate = GateShared::new(cfg.admission_gate);
    let mut swarm = build_gated_swarm(
        kp,
        server,
        root,
        capacity.clone(),
        cfg.bootstrap
            .as_ref()
            .map(|b| parse_pinned(b).unwrap_or_else(|e| fail_f(e))),
        gate.clone(),
    );
    if server {
        let listen = cfg
            .listen
            .clone()
            .unwrap_or_else(|| fail(St::RECORD_REJECTED, "relay needs --listen"));
        let ma: Multiaddr = listen
            .parse()
            .unwrap_or_else(|_| fail(St::RECORD_REJECTED, "listen multiaddr"));
        // Participants never reach listen_on. Relays listen only on the flag.
        swarm
            .listen_on(ma)
            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("listen: {e}")));
    }
    let shared = Arc::new(Mutex::new(Shared {
        role: match cfg.role {
            Role::Relay => "relay".into(),
            Role::Participant => "participant".into(),
        },
        peer_id: local.to_string(),
        peer_seq: seq,
        peer_record_hex: peer_env.as_ref().map(hex::encode).unwrap_or_default(),
        admission_gate: cfg.admission_gate,
        ..Shared::default()
    }));
    let (tx, mut rx) = mpsc::channel(64);
    let api = Api {
        shared: shared.clone(),
        tx,
    };
    let listener = TcpListener::bind(api_addr)
        .await
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &format!("api: {e}")));
    let bound = listener
        .local_addr()
        .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    if !bound.ip().is_loopback() {
        fail(St::ROLE_DENIED, "api bind must be loopback");
    }
    if let Some(path) = &cfg.ready {
        let body = json!({
            "api": bound.to_string(),
            "peer_id": local.to_string(),
            "listen": cfg.listen.clone().unwrap_or_default(),
        });
        atomic_write(path, body.to_string().as_bytes())
            .unwrap_or_else(|e| fail(St::REFUSED_STATE, &e.to_string()));
    }
    eprintln!(
        "{}",
        json!({"event": "api_bound", "api": bound.to_string()})
    );
    let _ = std::io::Write::flush(&mut std::io::stderr());
    let app = parallax_api::router(api);
    tokio::spawn(async move {
        if let Err(e) = serve(listener, app).await {
            eprintln!("{}", json!({"event":"api_error","detail": e.to_string()}));
        }
    });
    let evil = cfg.evil_gossip.as_ref().and_then(|p| std::fs::read(p).ok());
    let mut persisted = None;
    if let Some((raw, servers)) = recovery {
        let raw = restore_local_bundle(&raw, &cfg.volume).unwrap_or_else(|e| fail_f(e));
        let bundle = decode(&raw).unwrap_or_else(|s| fail(s, "accepted bundle"));
        let head = bundle
            .get("control_head")
            .and_then(|v| v.bytes())
            .unwrap_or_else(|s| fail(s, "accepted head"));
        let time = open_body(head)
            .and_then(|b| b.get("time_unix_ms").and_then(|v| v.uint()))
            .unwrap_or_else(|s| fail(s, "accepted time"));
        let served: BTreeSet<Vec<u8>> = servers
            .iter()
            .map(|s| hex::decode(s).unwrap_or_else(|_| fail(St::REFUSED_STATE, "accepted server")))
            .collect();
        let server = served
            .iter()
            .next()
            .unwrap_or_else(|| fail(St::REFUSED_STATE, "no accepted server"));
        let mut rows = evidence_log.clone();
        warm_bundle(&raw, &root, &cfg.volume)
            .unwrap_or_else(|s| fail(s, "persisted closure schema"));
        persisted = Some(
            adopt_bundle(
                AdoptionInput::Restored(&raw),
                &root,
                time,
                &capacity,
                &served,
                floor.as_ref(),
                &mut startup_evidence,
                &mut rows,
                &cfg.volume,
                &verified_peerstore(&cfg.volume),
                None,
                server,
                None,
            )
            .unwrap_or_else(|e| fail_f(e)),
        );
    }
    let strict = cfg.bootstrap.is_some() && persisted.is_none();
    if let Some(w) = &persisted {
        if contact_run.as_ref().is_some_and(|run| *run != w.run_id) { fail(St::WRONG_RUN, "source vs accepted run"); }
    }
    let targets = select_startup_targets(
        &cfg,
        persisted.as_ref(),
        &root,
        &capacity,
        &plan,
        now_ms(),
    );
    let mut node = Node {
        cfg,
        seed,
        seq,
        local,
        local_bytes,
        root,
        capacity,
        swarm,
        shared,
        phase: Phase::Contact,
        deadline: Instant::now() + Duration::from_secs(60),
        targets,
        target_at: 0,
        strict,
        tried_dial: false,
        redial_at: None,
        world: None,
        peer_env,
        floor,
        evidence: startup_evidence,
        evidence_log,
        head_quarantine: false,
        bucket: Vec::new(),
        routed: Vec::new(),
        providers: BTreeMap::new(),
        health: BTreeMap::new(),
        penalties: HashMap::new(),
        peer_ips: HashMap::new(),
        peer_connections: HashMap::new(),
        contact_sources,
        contact_run,
        contact_error: None,
        evil,
        live: LiveFetch::default(),
        candidate: None,
        schema_job: None,
        pending_warm: VecDeque::new(),
        responders: BTreeMap::new(),
        rejection_by_peer: BTreeMap::new(),
        failed_responders: BTreeSet::new(),
        failed_retry: BTreeMap::new(),
        diverse_retry_at: None,
        head_sessions: HashMap::new(),
        completed_head_sessions: HashMap::new(),
        refresh_at: Instant::now(),
        head_refresh_pending: false,
        previous: persisted,
        gossip_on: false,
        last_tick: Instant::now(),
        recontact_since: None,
        recontact_news_at: None,
        gate: Gate::new(gate),
    };
    node.deadline = contact_started + node.cfg.deadline;
    if let Some(w) = &node.previous {
        node.swarm.behaviour_mut().dial_guard.world = Some(w.clone());
        node.swarm.behaviour_mut().dial_guard.bootstrap = None;
    }
    if node.targets.is_empty() {
        if let Some(world) = node.previous.clone() {
            node.finish_adopt(world);
            if let Ok(raw) = read_contact_file(&node.cfg.volume.join("candidate.cbor"), BUNDLE_CAP * (FETCH_CAP + 1)) {
                node.restore_candidate(raw);
            }
        } else {
            match read_contact_file(&node.cfg.volume.join("world.cbor"), BUNDLE_CAP * (FETCH_CAP + 1)) {
                Ok(raw) => node.adopt_local(raw),
                Err(_) => fail(St::CERT_INVALID, "no bootstrap"),
            }
        }
    }
    loop {
        if !matches!(node.phase, Phase::Live) && Instant::now() > node.deadline {
            fail(
                if node.candidate.is_some() {
                    St::DIVERSITY_UNMET
                } else {
                    St::RETRY_UNAVAILABLE
                },
                "TIMEOUT/WITHHELD",
            );
        }
        node.retry_fetches();
        node.gate_tick();
        if matches!(node.phase, Phase::Contact) && !node.tried_dial && !node.targets.is_empty() {
            let due = node.redial_at.is_none_or(|t| Instant::now() >= t);
            if due {
                node.redial_at = None;
                node.dial_current();
            }
        }
        if matches!(node.phase, Phase::Live)
            && Instant::now() > node.deadline
            && (node.live.wait_peer.is_some()
                || node.live.wait_bundle.is_some()
                || !node.live.wait_blob.is_empty()
                || !node.head_sessions.is_empty())
        {
            node.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
        }
        node.schedule_head_refresh();
        if matches!(node.phase, Phase::Live) && Instant::now() >= node.refresh_at {
            node.periodic_refresh();
        }
        if matches!(node.phase, Phase::Live) && node.last_tick.elapsed() > Duration::from_secs(5) {
            node.last_tick = Instant::now();
            node.recheck_routes();
            node.decay_penalties();
        }
        tokio::select! {
            output = async {
                match node.schema_job.as_mut() {
                    Some(job) => job.await,
                    None => std::future::pending().await,
                }
            } => node.finish_warm(output),
            ev = node.swarm.select_next_some() => node.on_event(ev),
            cmd = rx.recv() => {
                if let Some(cmd) = cmd {
                    node.dispatch_cmd(cmd);
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {
                if node.last_tick.elapsed() > Duration::from_secs(5) && matches!(node.phase, Phase::Live) {
                    node.last_tick = Instant::now();
                    node.recheck_routes();
                    node.decay_penalties();
                }
            }
        }
    }
}

impl Node {
    fn on_event(&mut self, ev: SwarmEvent<PxEvent>) {
        match ev {
            SwarmEvent::NewListenAddr { address, .. } => {
                self.shared
                    .lock()
                    .expect("s")
                    .listening
                    .push(address.to_string());
            }
            SwarmEvent::OutgoingConnectionError { peer_id, error, .. } => {
                if matches!(error, DialError::WrongPeerId { .. }) {
                    fail(St::CERT_INVALID, "impostor peer id");
                }
                if matches!(self.phase, Phase::Contact)
                    && peer_id == self.live.server
                    && self.live.wait_peer.is_none()
                {
                    // [DECISION] EADDRINUSE is a local TIME_WAIT bind, not an
                    // unreachable bootstrap. Retry until the contact deadline
                    // (TIMEOUT). WrongPeerId above stays fatal.
                    if local_bind_conflict(&error) {
                        self.schedule_redial();
                        return;
                    }
                    if self.strict {
                        let kind = if format!("{error}").to_lowercase().contains("handshake") {
                            "HANDSHAKE_FAILED"
                        } else {
                            "UNREACHABLE"
                        };
                        fail(St::RETRY_UNAVAILABLE, &format!("{kind} {error}"));
                    } else {
                        self.advance_target();
                    }
                }
            }
            SwarmEvent::ConnectionClosed { peer_id, connection_id, .. } => {
                self.gate.inbound.remove(&connection_id);
                self.gate.guests.remove(&connection_id);
                self.gate.closing.remove(&connection_id);
                self.peer_connections.remove(&connection_id);
                let ips: BTreeSet<_> = self.peer_connections.values().filter(|(peer, _)| *peer == peer_id)
                    .flat_map(|(_, ips)| ips.iter().copied()).collect();
                if ips.is_empty() { self.peer_ips.remove(&peer_id); } else { self.peer_ips.insert(peer_id, ips); }
            }
            SwarmEvent::ConnectionEstablished { peer_id, connection_id, endpoint, .. } => {
                let ips: BTreeSet<_> = endpoint.get_remote_address().iter().filter_map(|p| match p {
                    Protocol::Ip4(ip) => Some(std::net::IpAddr::V4(ip)),
                    Protocol::Ip6(ip) => Some(normalize_ip(std::net::IpAddr::V6(ip))),
                    _ => None,
                }).collect();
                self.peer_connections.insert(connection_id, (peer_id, ips.clone()));
                if self.gate.shared.on && endpoint.is_listener() {
                    self.gate_opened(peer_id, connection_id, &ips);
                }
                self.peer_ips.entry(peer_id).or_default().extend(ips);
                // Connection establishment is not a routing insert.
                if matches!(self.phase, Phase::Contact)
                    && Some(peer_id) == self.live.server
                    && self.live.wait_peer.is_none()
                {
                    let id = self
                        .swarm
                        .behaviour_mut()
                        .peer_rr
                        .send_request(&peer_id, CborBstr(Vec::new()));
                    self.live.wait_peer = Some(id);
                }
            }
            SwarmEvent::Behaviour(PxEvent::Identify(identify::Event::Received {
                info, ..
            })) => {
                // B4.5.1: Identify addresses are logged and discarded.
                tracing::debug!(addrs = ?info.listen_addrs, "identify addresses discarded");
            }
            SwarmEvent::Behaviour(PxEvent::PeerRr(request_response::Event::Message {
                message,
                peer,
                connection_id,
            })) => {
                self.on_rr_from(Rr::Peer, peer, connection_id, message);
            }
            SwarmEvent::Behaviour(PxEvent::StockRr(request_response::Event::Message {
                message,
                peer,
                connection_id,
            })) => {
                if let request_response::Message::Request { channel, .. } = message {
                    match self.gate_decide(peer, connection_id, Served::StockRecord, None) {
                        Decision::Serve => {}
                        Decision::Refuse(reason) | Decision::RefuseAndClose(reason) => {
                            if let Some(bytes) = self.gate_refused(peer, connection_id, reason) {
                                let _ = self
                                    .swarm
                                    .behaviour_mut()
                                    .stock_rr
                                    .send_response(channel, CborBstr(bytes));
                            }
                            return;
                        }
                    }
                    if let Ok(bytes) = std::fs::read(self.cfg.volume.join("stock-peer-record.pb")) {
                        let _ = self
                            .swarm
                            .behaviour_mut()
                            .stock_rr
                            .send_response(channel, CborBstr(bytes));
                    }
                }
            }
            SwarmEvent::Behaviour(PxEvent::BootstrapRr(request_response::Event::Message {
                message,
                peer,
                connection_id,
            })) => {
                self.on_rr_from(Rr::Boot, peer, connection_id, message);
            }
            SwarmEvent::Behaviour(PxEvent::HeadRr(request_response::Event::Message {
                message,
                peer,
                connection_id,
            })) => {
                self.on_rr_from(Rr::Head, peer, connection_id, message);
            }
            SwarmEvent::Behaviour(PxEvent::BlobRr(request_response::Event::Message {
                message,
                peer,
                connection_id,
            })) => {
                self.on_rr_from(Rr::Blob, peer, connection_id, message);
            }
            SwarmEvent::Behaviour(
                PxEvent::PeerRr(request_response::Event::ResponseSent { connection_id, .. })
                | PxEvent::StockRr(request_response::Event::ResponseSent { connection_id, .. })
                | PxEvent::BootstrapRr(request_response::Event::ResponseSent { connection_id, .. })
                | PxEvent::HeadRr(request_response::Event::ResponseSent { connection_id, .. })
                | PxEvent::BlobRr(request_response::Event::ResponseSent { connection_id, .. }),
            ) => {
                // The closing refusal has left: close now instead of at the fallback time.
                if self.gate.closing.remove(&connection_id).is_some() {
                    let _ = self.swarm.close_connection(connection_id);
                }
            }
            SwarmEvent::Behaviour(PxEvent::PeerRr(request_response::Event::OutboundFailure {
                request_id,
                ..
            })) => {
                self.rr_fail(self.live.wait_peer == Some(request_id));
            }
            SwarmEvent::Behaviour(PxEvent::BootstrapRr(
                request_response::Event::OutboundFailure { request_id, .. },
            )) => {
                if self.live.wait_bundle == Some(request_id) {
                    self.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
                }
            }
            SwarmEvent::Behaviour(PxEvent::BlobRr(request_response::Event::OutboundFailure {
                request_id,
                ..
            })) => {
                if self.live.wait_blob.contains_key(&request_id) {
                    self.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "WITHHELD"));
                }
            }
            SwarmEvent::Behaviour(PxEvent::HeadRr(request_response::Event::OutboundFailure {
                request_id,
                ..
            })) => {
                if self.completed_head_sessions.remove(&request_id).is_some() {
                    return; // The failed old read cannot alter a newer round's dial authority.
                }
                if let Some(peer) = self.head_sessions.remove(&request_id) {
                    if let Some((_, peers)) =
                        &mut self.swarm.behaviour_mut().dial_guard.head_candidate
                    {
                        peers.remove(&peer.to_bytes());
                    }
                }
                if self.head_sessions.is_empty() {
                    self.swarm.behaviour_mut().dial_guard.head_candidate = None;
                    self.swarm.behaviour_mut().dial_guard.world = self
                        .world
                        .as_ref()
                        .filter(|w| w.validated.is_some())
                        .cloned();
                }
                self.schedule_diverse_retry();
            }
            SwarmEvent::Behaviour(PxEvent::Kad(kad::Event::InboundRequest { request })) => {
                match request {
                    kad::InboundRequest::PutRecord {
                        record: Some(rec), ..
                    } => {
                        let stored =
                            RecordStore::get(self.swarm.behaviour_mut().kad.store_mut(), &rec.key)
                                .map(|r| r.value.clone());
                        self.on_record(&rec.key, &rec.value, stored, true);
                    }
                    kad::InboundRequest::AddProvider {
                        record: Some(rec), ..
                    } => {
                        // Provider hints never become a bucket insert.
                        if let Some(w) = &self.world {
                            if let Ok(trust) = build_trust(w, &self.root, now_ms()) {
                                let peer = rec.provider.to_bytes();
                                let key = rec.key.to_vec();
                                match validate_provider(&key, &peer, &trust.set, &self.providers) {
                                    Ok(()) => {
                                        let slot = self.providers.entry(key).or_default();
                                        if !slot.contains(&peer) {
                                            slot.push(peer);
                                        }
                                    }
                                    Err(_) => {
                                        self.shared.lock().expect("s").rejected_records += 1;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            SwarmEvent::Behaviour(PxEvent::Kad(kad::Event::OutboundQueryProgressed {
                result,
                ..
            })) => {
                if let kad::QueryResult::GetRecord(Ok(kad::GetRecordOk::FoundRecord(pr))) = result {
                    let stored = RecordStore::get(
                        self.swarm.behaviour_mut().kad.store_mut(),
                        &pr.record.key,
                    )
                    .map(|r| r.value.clone());
                    self.on_record(&pr.record.key, &pr.record.value, stored, true);
                }
            }
            SwarmEvent::Behaviour(PxEvent::Gossip(gossipsub::Event::Message {
                propagation_source,
                message_id,
                message,
            })) => self.handle_gossip(propagation_source, message_id, message),
            SwarmEvent::Behaviour(PxEvent::Autonat(autonat::Event::OutboundProbe(
                autonat::OutboundProbeEvent::Response { peer, address, .. },
            ))) => {
                if self
                    .swarm
                    .behaviour()
                    .dial_guard
                    .authorized(Some(peer), &[])
                    .is_ok()
                {
                    let now = now_ms();
                    let mut g = self.shared.lock().expect("shared");
                    g.autonat_witnesses
                        .retain(|_, (time, _)| now <= time.saturating_add(600_000));
                    g.autonat_witnesses
                        .insert(peer.to_string(), (now, address.to_string()));
                }
            }
            SwarmEvent::Behaviour(PxEvent::Autonat(autonat::Event::StatusChanged {
                new, ..
            })) => {
                let name = match new {
                    autonat::NatStatus::Public(_) => "public",
                    autonat::NatStatus::Private => "private",
                    autonat::NatStatus::Unknown => "unknown",
                };
                self.shared.lock().expect("s").autonat = name.into();
            }
            _ => {}
        }
    }

    /// Class of a peer under the admission gate.
    fn gate_class(&self, peer: &PeerId) -> PeerClass {
        let trusted = self.gate.shared.trusts(peer);
        let g = self.shared.lock().expect("shared");
        admission::classify(trusted, &g.admitted, &peer.to_bytes(), now_ms())
    }

    /// An inbound connection was established while the gate is on.
    fn gate_opened(
        &mut self,
        peer: PeerId,
        connection: libp2p::swarm::ConnectionId,
        addresses: &BTreeSet<std::net::IpAddr>,
    ) {
        let class = self.gate_class(&peer);
        self.gate.inbound.insert(connection, (peer, class == PeerClass::Trusted));
        if class != PeerClass::Guest {
            return;
        }
        let now = now_ms();
        // Every address is counted; a connection with none cannot be bounded and is not kept.
        let mut by_address = !addresses.is_empty();
        for address in addresses {
            by_address &= self.gate.door.admit(*address, now);
        }
        let reason = if !by_address {
            Some("guest connections from this address")
        } else if self.gate.guests.len() >= admission::GUEST_CONNECTIONS {
            // Guests never take the connection slots of admitted peers.
            Some("guest connection limit")
        } else {
            None
        };
        if let Some(reason) = reason {
            let first = {
                let mut g = self.shared.lock().expect("shared");
                g.gate_closed += 1;
                g.gate_turned_away += 1;
                g.gate_turned_away == 1 || g.gate_turned_away % 1024 == 0
            };
            if first {
                // A peer turned away at the door can come back at once: log sparsely.
                self.gate_log(&peer, reason, true);
            }
            let _ = self.swarm.close_connection(connection);
            return;
        }
        self.gate.guests.insert(connection, GuestBudget::new(now_ms()));
    }

    /// Decide one inbound request. With the gate off this is always `Serve`.
    fn gate_decide(
        &mut self,
        peer: PeerId,
        connection: libp2p::swarm::ConnectionId,
        what: Served,
        body: Option<&[u8]>,
    ) -> Decision {
        if !self.gate.shared.on {
            return Decision::Serve;
        }
        if self.gate.closing.contains_key(&connection) {
            return Decision::RefuseAndClose("connection closing");
        }
        let class = self.gate_class(&peer);
        if class != PeerClass::Guest {
            // Admitted since it connected: it no longer holds a guest slot.
            self.gate.guests.remove(&connection);
            return Decision::Serve;
        }
        let now = now_ms();
        // A peer that stopped being trusted or admitted is a guest from its next request.
        let budget = self.gate.guests.entry(connection).or_insert_with(|| GuestBudget::new(now));
        let decision = admission::decide(class, what, Some(budget), body, now);
        if matches!(decision, Decision::Serve) {
            self.shared.lock().expect("shared").gate_guest_served += 1;
        }
        decision
    }

    /// Account one refusal. Returns the refusal to send, or None when the
    /// connection is already closing and nothing more is sent on it.
    fn gate_refused(
        &mut self,
        peer: PeerId,
        connection: libp2p::swarm::ConnectionId,
        reason: &'static str,
    ) -> Option<Vec<u8>> {
        if self.gate.closing.contains_key(&connection) {
            return None;
        }
        let refusals = self.gate.guests.get(&connection).map_or(0, GuestBudget::refusals);
        let close = refusals >= admission::GUEST_REFUSALS_BEFORE_CLOSE
            || self.gate.guests.get(&connection).is_none_or(|b| b.expired(now_ms()));
        {
            let mut g = self.shared.lock().expect("shared");
            g.gate_refused += 1;
            if close {
                g.gate_closed += 1;
            }
        }
        if refusals <= 1 || close {
            // One line for a connection's first refusal and one for its close:
            // a refused peer cannot grow this log by asking again.
            self.gate_log(&peer, reason, close);
        }
        if close {
            // The refusal just queued is sent first; the connection closes after.
            self.gate.closing.insert(connection, Instant::now() + Duration::from_millis(500));
        }
        Some(gate_refusal(reason))
    }

    fn gate_log(&self, peer: &PeerId, reason: &str, close: bool) {
        eprintln!(
            "{}",
            json!({
                "event": "admission_refused",
                "status": St::REFUSED_AUTH.to_string(),
                "code": St::REFUSED_AUTH as u32,
                "detail": admission::refusal_detail(reason),
                "peer_id": peer.to_string(),
                "closed": close,
            })
        );
    }

    /// The relay set the node validates now: accepted head and serving candidate.
    fn gate_refresh_trusted(&self) {
        if !self.gate.shared.on {
            return;
        }
        let mut trusted = BTreeSet::new();
        for w in [self.world.as_ref(), self.serving_world()].into_iter().flatten() {
            if let Ok(trust) = build_trust(w, &self.root, now_ms()) {
                trusted.extend(trust.set.peers().cloned());
            }
        }
        *self.gate.shared.trusted.lock().expect("gate") = trusted;
    }

    /// Periodic gate work: due closes, aged guests, and connections whose
    /// routing grant no longer matches the peer's place in the relay set.
    fn gate_tick(&mut self) {
        if !self.gate.shared.on {
            return;
        }
        let now = Instant::now();
        let due: Vec<_> = self.gate.closing.iter().filter(|(_, at)| now >= **at).map(|(c, _)| *c).collect();
        for connection in due {
            self.gate.closing.remove(&connection);
            let _ = self.swarm.close_connection(connection);
        }
        if now.duration_since(self.gate.refreshed) < Duration::from_secs(1) {
            return;
        }
        self.gate.refreshed = now;
        self.gate_refresh_trusted();
        let wall = now_ms();
        let mut close = Vec::new();
        for (connection, (peer, granted)) in &self.gate.inbound {
            if self.gate.closing.contains_key(connection) {
                continue;
            }
            let class = self.gate_class(peer);
            if class != PeerClass::Guest {
                self.gate.guests.remove(connection);
            }
            if (class == PeerClass::Trusted) != *granted {
                // It reconnects and is then given, or not given, the relay streams.
                close.push((*connection, *peer, "relay set membership changed"));
            } else if class == PeerClass::Guest
                && self.gate.guests.get(connection).is_some_and(|b| b.expired(wall))
            {
                close.push((*connection, *peer, "guest connection age"));
            }
        }
        for (connection, peer, reason) in close {
            self.shared.lock().expect("shared").gate_closed += 1;
            self.gate_log(&peer, reason, true);
            let _ = self.swarm.close_connection(connection);
        }
    }

    fn rr_fail(&mut self, mine: bool) {
        if !mine {
            return;
        }
        self.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "HANDSHAKE_FAILED"));
    }

    /// Unit tests drive requests and responses without a connection; the gate is off there.
    #[cfg(test)]
    fn on_rr(&mut self, which: Rr, peer: PeerId, message: request_response::Message<CborBstr, CborBstr>) {
        self.on_rr_from(which, peer, libp2p::swarm::ConnectionId::new_unchecked(0), message);
    }

    fn on_rr_from(
        &mut self,
        which: Rr,
        peer: PeerId,
        connection: libp2p::swarm::ConnectionId,
        message: request_response::Message<CborBstr, CborBstr>,
    ) {
        use request_response::Message;
        match message {
            Message::Request {
                request, channel, ..
            } => {
                if matches!(which, Rr::Head) && !request.0.is_empty() {
                    self.observe_direct_head_announcement(&peer, &request.0);
                }
                let served = match which {
                    Rr::Peer => Served::PeerRecord,
                    Rr::Boot => Served::Bundle,
                    Rr::Head => Served::Head,
                    Rr::Blob => Served::Blob,
                };
                let body = matches!(which, Rr::Blob).then_some(request.0.as_slice());
                match self.gate_decide(peer, connection, served, body) {
                    Decision::Serve => {}
                    Decision::Refuse(reason) | Decision::RefuseAndClose(reason) => {
                        let Some(bytes) = self.gate_refused(peer, connection, reason) else {
                            return; // Already closing: nothing more is sent.
                        };
                        let b = self.swarm.behaviour_mut();
                        let _ = match which {
                            Rr::Peer => b.peer_rr.send_response(channel, CborBstr(bytes)),
                            Rr::Boot => b.bootstrap_rr.send_response(channel, CborBstr(bytes)),
                            Rr::Head => b.head_rr.send_response(channel, CborBstr(bytes)),
                            Rr::Blob => b.blob_rr.send_response(channel, CborBstr(bytes)),
                        };
                        return;
                    }
                }
                let bytes = match which {
                    Rr::Peer => self.serve_peer(),
                    Rr::Boot => self.serve_bundle(),
                    Rr::Head => self.serve_head(),
                    Rr::Blob => {
                        let cid = request.0;
                        let found = self
                            .serving_world()
                            .and_then(|w| w.blobs.get(&cid).cloned());
                        match found {
                            Some(b) => b,
                            None => {
                                // Drop the channel: InboundFailure::ResponseOmission.
                                return;
                            }
                        }
                    }
                };
                if bytes.is_empty() && !matches!(which, Rr::Peer) {
                    return;
                }
                if matches!(which, Rr::Boot) {
                    // A guest may then fetch exactly the bodies this bundle left out.
                    if let Some(budget) = self.gate.guests.get_mut(&connection) {
                        budget.grant_bodies(bundle_omitted_bodies(&bytes));
                    }
                }
                let send = |node: &mut Node| match which {
                    Rr::Peer => {
                        let _ = node
                            .swarm
                            .behaviour_mut()
                            .peer_rr
                            .send_response(channel, CborBstr(bytes));
                    }
                    Rr::Boot => {
                        let _ = node
                            .swarm
                            .behaviour_mut()
                            .bootstrap_rr
                            .send_response(channel, CborBstr(bytes));
                    }
                    Rr::Head => {
                        let _ = node
                            .swarm
                            .behaviour_mut()
                            .head_rr
                            .send_response(channel, CborBstr(bytes));
                    }
                    Rr::Blob => {
                        let _ = node
                            .swarm
                            .behaviour_mut()
                            .blob_rr
                            .send_response(channel, CborBstr(bytes));
                    }
                };
                send(self);
            }
            Message::Response {
                request_id,
                response,
            } => {
                if let Some(detail) = gate_refusal_detail(&response.0) {
                    let ours = match which {
                        Rr::Peer => self.live.wait_peer == Some(request_id),
                        Rr::Boot => self.live.wait_bundle == Some(request_id),
                        Rr::Blob => self.live.wait_blob.contains_key(&request_id),
                        Rr::Head => false,
                    };
                    if ours && Some(peer) == self.live.server {
                        // The relay named its refusal: report that, not a content failure.
                        self.fetch_failed(ferr(St::REFUSED_AUTH, detail));
                        return;
                    }
                    if matches!(which, Rr::Head)
                        && (self.head_sessions.contains_key(&request_id)
                            || self.completed_head_sessions.contains_key(&request_id))
                    {
                        // Recorded only; the head session below ends as for any reply
                        // that carries no head.
                        self.record_trust_rejection(&ferr(St::REFUSED_AUTH, detail.clone()), Some(peer));
                        eprintln!(
                            "{}",
                            json!({"event":"fetch_rejected", "status":St::REFUSED_AUTH.to_string(), "detail":detail})
                        );
                    }
                }
                if matches!(which, Rr::Head) {
                    self.shared.lock().expect("shared").head_fetch_bytes += response.0.len() as u64;
                    let active_peer = self.head_sessions.remove(&request_id);
                    if active_peer
                        .or_else(|| self.completed_head_sessions.remove(&request_id)) != Some(peer) {
                        return;
                    }
                    if active_peer.is_some() {
                        if let Some((_, peers)) =
                            &mut self.swarm.behaviour_mut().dial_guard.head_candidate
                        {
                            peers.remove(&peer.to_bytes());
                        }
                        if self.head_sessions.is_empty() {
                            self.swarm.behaviour_mut().dial_guard.head_candidate = None;
                        }
                        self.schedule_diverse_retry();
                    }
                    let Some(mut w) = self.candidate.take() else {
                        let Ok(doc) = decode(&response.0) else {
                            return;
                        };
                        let Ok(pointer) = doc.get("head_pointer").and_then(|v| v.bytes()) else {
                            return;
                        };
                        let Some(current) = self.world.as_ref() else {
                            return;
                        };
                        if pointer == current.pointer {
                            return;
                        }
                        if self.recontact_since.is_some() && self.recontact_news_at.is_none() {
                            self.recontact_news_at = Some(Instant::now());
                        }
                        let current_pointer = current.pointer.clone();
                        let key = format!("/parallax/v1/head/{}", current.run_id);
                        let pending_lineage = open_body(pointer).is_ok_and(|b| {
                            b.get("lineage_id")
                                .and_then(|v| v.text())
                                .is_ok_and(|l| l != current.floor.lineage_id)
                                && b.get("run_genesis_id").and_then(|v| v.text()).ok()
                                    == Some(current.floor.run_genesis_id.as_str())
                                && b.get("run_id").and_then(|v| v.text()).ok()
                                    == Some(current.run_id.as_str())
                        });
                        // An authenticated current relay may advertise a succession
                        // whose issuer/chain is only available in its closure. Fetching
                        // grants no trust: full adoption still verifies that complete chain.
                        if !pending_lineage {
                            if let Verdict::Reject(s) =
                                self.judge(&key, pointer, Some(&current.pointer))
                            {
                                self.persist_pointer_conflict(key.as_bytes(), pointer, &current_pointer);
                                eprintln!(
                                    "{}",
                                    json!({"event":"head_news_rejected", "status":s.to_string()})
                                );
                                return;
                            }
                        }
                        self.responders
                            .entry(pointer.to_vec())
                            .or_default()
                            .insert(peer);
                        self.start_live_fetch();
                        return;
                    };
                    if !self.candidate_peer_valid(&w, &peer) {
                        self.candidate = Some(w);
                        return;
                    }
                    let Ok(doc) = decode(&response.0) else {
                        self.candidate = Some(w);
                        return;
                    };
                    if doc.get("control_head").and_then(|v| v.bytes()).ok()
                        == Some(w.head.as_slice())
                    {
                        w.served_by.insert(peer.to_bytes());
                    } else if let Ok(ptr) = doc.get("head_pointer").and_then(|v| v.bytes()) {
                        let key = format!("/parallax/v1/head/{}", w.run_id);
                        // The fully checked candidate supplies trust during first
                        // contact and may include a successor issuer not yet adopted.
                        // Its existing floor comparison still decides replacement.
                        if matches!(
                            judge_bytes(
                                &w,
                                &self.root,
                                now_ms(),
                                &self.capacity,
                                &self.evidence,
                                key.as_bytes(),
                                ptr,
                                Some(&w.pointer),
                            ),
                            Verdict::Replace
                        ) {
                            self.responders
                                .entry(ptr.to_vec())
                                .or_default()
                                .insert(peer);
                            self.clear_candidate();
                            self.start_live_fetch();
                            return;
                        }
                        self.persist_pointer_conflict(key.as_bytes(), ptr, &w.pointer);
                        // An older response provides no provenance for this candidate.
                        // Do not revalidate and reannounce it in response to old news.
                        self.candidate = Some(w);
                        return;
                    } else {
                        self.candidate = Some(w);
                        return;
                    }
                    let raw = w.bundle.to_vec();
                    let served = w.served_by.clone();
                    self.candidate = Some(w);
                    self.validate_received_bundle_from(raw, served, Some(peer), None, false);
                    return;
                }
                if matches!(which, Rr::Blob) {
                    if Some(peer) != self.live.server { return; }
                    let Some(c) = self.live.wait_blob.remove(&request_id) else { return; };
                    if Instant::now() >= self.deadline {
                        self.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "TIMEOUT"));
                        return;
                    }
                    self.shared.lock().expect("shared").closure_fetch_bytes +=
                        response.0.len() as u64;
                    self.live.fetch_bytes += response.0.len();
                    if cid(&response.0) != c
                        || response.0.len() > BUNDLE_CAP
                        || self.live.fetch_bytes > BUNDLE_CAP * (FETCH_CAP + 1)
                    {
                        self.fetch_failed(ferr(St::RECORD_REJECTED, "blob hash/limit"));
                        return;
                    }
                    if let Some(bundle) = self.live.pending_bundle.as_mut() {
                        if let Value::Map(m) = bundle {
                            if let Some(Value::Array(deps)) = m.get_mut("dependencies") {
                                for d in deps {
                                    if d.get("cid").and_then(|v| v.bytes()).ok()
                                        == Some(c.as_slice())
                                    {
                                        if d.get("byte_len").and_then(|v| v.uint()).ok()
                                            != Some(response.0.len() as u64)
                                        {
                                            self.fetch_failed(ferr(
                                                St::RECORD_REJECTED,
                                                "blob length",
                                            ));
                                            return;
                                        }
                                        let _ =
                                            put_map(d, "bytes", Value::Bytes(response.0.clone()));
                                    }
                                }
                            }
                        }
                    }
                    self.fetch_next_blob();
                    return;
                }
                match which {
                    Rr::Peer if self.live.wait_peer == Some(request_id) => {
                        self.live.wait_peer = None;
                        self.on_peer_response(response.0);
                    }
                    Rr::Boot if self.live.wait_bundle == Some(request_id) => {
                        self.live.wait_bundle = None;
                        self.on_bundle_response(response.0);
                    }
                    _ => {}
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Rr {
    Peer,
    Boot,
    Head,
    Blob,
}

/// How long a recontacted participant goes on when relays answer with another head and it adopts none.
const RECONTACT_GIVE_UP: Duration = Duration::from_secs(90);

fn head_fresh(head: &[u8], now: u64) -> bool {
    open_body(head)
        .and_then(|b| b.get("time_unix_ms").and_then(|v| v.uint()))
        .is_ok_and(|time| time <= now.saturating_add(5_000) && now as u128 <= time as u128 + 65_000)
}

/// Actual Kademlia bucket index: SHA-256 peer keys and XOR log2 distance.
fn bucket_index(local: &[u8], remote: &[u8]) -> Option<u16> {
    let a = cbor::sha256(local);
    let b = cbor::sha256(remote);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = x ^ y;
        if d != 0 {
            return Some(255 - (i as u16 * 8 + d.leading_zeros() as u16));
        }
    }
    None
}
fn bucket_occupants(local: &[u8], peer: &[u8], entries: &[BucketEntry]) -> Vec<BucketEntry> {
    let index = bucket_index(local, peer);
    let mut peers = BTreeSet::new();
    entries
        .iter()
        .filter(|e| bucket_index(local, &e.peer) == index && peers.insert(e.peer.clone()))
        .cloned()
        .collect()
}

#[cfg(test)]
mod round2_tests {
    use super::*;
    #[test]
    fn fetch_inspects_inline_bytes_in_place_and_identifies_exact_omitted_rows() {
        let bodies = [vec![5; 900_000], vec![3; 50], vec![9; 200]];
        let mut deps: Vec<_> = bodies.iter().map(|raw| cbor::map(&[
            ("cid", Value::Bytes(cid(raw))), ("record", "page".into()),
            ("byte_len", Value::Uint(raw.len() as u64)),
        ])).collect();
        deps.sort_by_key(|row| row.get("cid").unwrap().bytes().unwrap().to_vec());
        let index = deps.iter().position(|row| row.get("cid").unwrap().bytes().unwrap() == cid(&bodies[0])).unwrap();
        let body = bodies.into_iter().next().unwrap();
        let pointer = body.as_ptr();
        put_map(&mut deps[index], "bytes", Value::Bytes(body)).unwrap();
        let expected: Vec<_> = deps.iter().enumerate().filter(|(i, _)| *i != index)
            .map(|(i, row)| (i, must_bytes(row, "cid").unwrap())).collect();
        // Move the original buffers into the inventory, retaining the original address.
        let mut bundle = Value::Map(BTreeMap::from([("dependencies".into(), Value::Array(deps))]));
        let mut seen = 0;
        let missing = inspect_dependencies(&mut bundle, |_, raw| { assert_eq!(raw.as_ptr(), pointer); seen += 1; }).unwrap();
        assert_eq!(seen, 1);
        assert_eq!(missing, expected);
        let Value::Map(fields) = &mut bundle else { unreachable!() };
        let Some(Value::Array(deps)) = fields.get_mut("dependencies") else { unreachable!() };
        put_map(&mut deps[index], "byte_len", Value::Uint(1)).unwrap();
        assert!(matches!(inspect_dependencies(&mut bundle, |_, _| panic!("bad body delivered")),
            Err(e) if e.status == St::RECORD_REJECTED));
    }

    #[test]
    fn warm_inventory_borrows_original_bodies_and_preserves_withheld_first_rows() {
        let raw = vec![9; 900_000];
        let key = cid(&raw);
        let withheld = cbor::map(&[("cid", Value::Bytes(key.clone()))]);
        let full = cbor::map(&[("cid", Value::Bytes(key.clone())), ("bytes", Value::Bytes(raw))]);
        let rows = [withheld, full];
        let bytes = rows[1].get("bytes").unwrap().bytes().unwrap();
        let inventory = WarmInventory::new(&rows).unwrap();
        assert!(inventory.required(&key).is_err());
        assert!(std::ptr::eq(inventory.inline[&key], bytes));
        let only = WarmInventory::new(&rows[1..]).unwrap();
        assert!(std::ptr::eq(only.required(&key).unwrap(), bytes));
        assert!(only.required(b"missing").is_err());
        assert!(WarmInventory::new(&[cbor::map(&[("bytes", Value::Bytes(vec![1]))])]).is_err());
    }

    #[test]
    fn checkpoint_schema_context_only_delivers_original_declared_fragments() {
        let part = b"checkpoint manifest page".to_vec();
        let part_cid = cid(&part);
        let vector = encode(&Value::Array(vec![
            cbor::map(&[("record",Value::Text("native-checkpoint-metadata-part".into())),
                        ("cid",Value::Bytes(part_cid.clone()))]),
            cbor::map(&[("record",Value::Text("snapshot".into())),
                        ("cid",Value::Bytes(cid(b"other")))]),
        ])).unwrap();
        let bundle = encode(&cbor::map(&[("dependency_vector_cid",Value::Bytes(cid(&vector)))])).unwrap();
        let head = cbor::map(&[("head_bundle_cid",Value::Bytes(cid(&bundle)))]);
        let mut blobs = BTreeMap::from([(cid(&bundle),bundle),(cid(&vector),vector),(part_cid.clone(),part.clone())]);
        let run = cbor::map(&[("native_faa_paging",cbor::map(&[("v",Value::Uint(5))]))]);
        let context = checkpoint_context(&blobs, &head, &run).unwrap().unwrap();
        assert_eq!(decode(&hex::decode(context).unwrap()).unwrap(),Value::Array(vec![Value::Bytes(part.clone())]));
        assert_eq!(closure_schema_value("native-checkpoint-metadata-part",&part).unwrap(),Value::Bytes(part));
        blobs.insert(part_cid.clone(),b"damaged".to_vec());
        assert!(checkpoint_context(&blobs, &head, &run).is_err());
        blobs.remove(&part_cid);
        assert!(checkpoint_context(&blobs, &head, &run).is_err());
        assert_eq!(checkpoint_context(&blobs, &head, &cbor::map(&[])).unwrap(),None);
    }

    #[test]
    fn head_warm_reuses_only_the_exact_inline_record_and_checks_each_dependency_cid() {
        let raw = encode(&Value::Array(vec![])).unwrap();
        let key = cid(&raw);
        let dep = |name: &str| cbor::map(&[("cid", Value::Bytes(key.clone())),
                                               ("record", Value::Text(name.to_owned()))]);
        let row = |bytes: &[u8]| cbor::map(&[("cid", Value::Bytes(key.clone())),
            ("record", Value::Text("orders".into())), ("bytes", Value::Bytes(bytes.to_vec()))]);
        let rows = [row(&raw)];
        let inventory = WarmInventory::new(&rows).unwrap();
        let mut checks = vec![("orders".to_owned(), closure_schema_value("orders",&raw).unwrap())];
        inventory.append_head_schema_aliases(
            &Value::Array(vec![dep("orders"), dep("consumed-vector")]), &mut checks).unwrap();
        assert_eq!(checks.len(), 2, "already prepared owning bytes were materialized again");
        assert_eq!(checks[1], ("consumed-vector".into(), Value::Array(vec![])));

        // A later good row cannot replace a corrupt or withheld first body,
        // even when both use the same label and CID as the head declaration.
        let corrupt = [row(&[1]), row(&raw)];
        let withheld = [dep("orders"), row(&raw)];
        for invalid in [&corrupt, &withheld] {
            let inventory = WarmInventory::new(invalid).unwrap();
            assert!(inventory.append_head_schema_aliases(
                &Value::Array(vec![dep("orders")]), &mut checks).is_err());
        }
    }

    #[test]
    fn optional_closure_scans_preserve_signed_candidates_and_exact_aliases() {
        let seed = [19; 32];
        let pk = cbor::pubkey_of_seed(&seed);
        let signer_id = cbor::kid(&pk);
        let body = cbor::map(&[("v", Value::Uint(1))]);
        let raw = encode(&body).unwrap();
        let signed = cbor::sign("peer-record", &body, &seed).unwrap();
        let other = cbor::sign("peer-record", &body, &[20; 32]).unwrap();
        let mut malformed = vec![0xa5];
        malformed.extend_from_slice(&signer_id);
        let array = Value::Array((0..25).map(Value::Uint).collect());
        let rows = encode(&array).unwrap();
        let page = encode(&cbor::map(&[("data", Value::Bytes(vec![0; 900_000]))])).unwrap();
        let candidates: Vec<_> = [&signed, &other, &malformed, &rows, &page]
            .into_iter().filter(|b| candidate_for_signer(b, &signer_id)).collect();
        assert_eq!(candidates, [&signed, &malformed]);
        assert!(verify("peer-record", candidates[0], |_| Some(pk)).is_ok());
        assert!(verify("peer-record", candidates[1], |_| Some(pk)).is_err());

        let mut aliases = BTreeSet::new();
        for bytes in [&malformed, &page, &rows[..rows.len()-1].to_vec()] {
            retain_schema_aliases(bytes, &mut aliases);
        }
        assert!(aliases.is_empty());
        retain_schema_aliases(&signed, &mut aliases);
        retain_schema_aliases(&rows, &mut aliases);
        let mut expected: BTreeSet<_> = array.array().unwrap().iter()
            .map(|row| cid(&encode(row).unwrap())).collect();
        expected.insert(cid(&raw));
        assert_eq!(aliases, expected);
    }

    #[test]
    fn bounded_native_inventory_keeps_original_wire_bytes_and_omission_limit() {
        let mut blobs = BTreeMap::new();
        let mut deps = Vec::new();
        for (index, size) in [0, 23, 24, 255, 256, 65535, 65536, 65536].into_iter().enumerate() {
            let payload = vec![index as u8; size];
            let key = cid(&payload);
            deps.push(cbor::map(&[("cid", Value::Bytes(key.clone())),
                ("record", Value::Text("state".into())), ("byte_len", Value::Uint(size as u64))]));
            blobs.insert(key, payload);
        }
        deps.sort_by_key(|row| encode(row.get("cid").unwrap()).unwrap());
        let bare = cbor::map(&[("dependencies", Value::Array(deps.clone()))]);
        let mut ordered: Vec<_> = (0..deps.len()).collect();
        ordered.sort_by_key(|&i| std::cmp::Reverse(deps[i].get("byte_len").unwrap().uint().unwrap()));
        for row in &mut deps {
            let bytes = blobs[row.get("cid").unwrap().bytes().unwrap()].clone();
            put_map(row, "bytes", Value::Bytes(bytes)).unwrap();
        }
        // The independent reference serializes the entire document after
        // each largest-first removal, including equal sizes in CID order.
        let mut encodings = Vec::new();
        for index in ordered {
            encodings.push(encode(&cbor::map(&[("dependencies", Value::Array(deps.clone()))])).unwrap());
            let Value::Map(ref mut row) = deps[index] else { unreachable!() };
            row.remove("bytes").unwrap();
        }
        encodings.push(encode(&bare).unwrap());
        for (omitted, raw) in encodings.iter().enumerate() {
            assert_eq!(with_inline_bodies(bare.clone(), &blobs, raw.len(), omitted).unwrap(), *raw);
            assert_eq!(with_inline_bodies(bare.clone(), &blobs, raw.len()-1, omitted), Err(St::SIZE_LIMIT));
            if omitted > 0 {
                assert_eq!(with_inline_bodies(bare.clone(), &blobs, raw.len(), omitted-1), Err(St::SIZE_LIMIT));
            }
        }
        blobs.pop_first();
        assert_eq!(with_inline_bodies(bare, &blobs, BUNDLE_CAP, FETCH_CAP), Err(St::RECORD_REJECTED));
    }

    #[test]
    fn m1drive_full_page_sha256_preserves_bytes_and_detects_mutation() {
        let mut page = vec![0u8; 1 << 20];
        let expected = "30e14955ebf1352266dc2ff8067e68104607e750abb9d3b36582b8af909fcb58";
        let started = Instant::now();
        for _ in 0..64 {
            let digest = cbor::sha256(std::hint::black_box(&page));
            assert_eq!(hex::encode(digest), expected);
        }
        eprintln!("full-page SHA256 MiB/s {:.2}",64.0/started.elapsed().as_secs_f64());
        page[(1 << 20)-1] = 1;
        assert_eq!(hex::encode(cbor::sha256(&page)),
            "a825a13af1952b6a044f78a8b056be61fc1ae3ae7b4866e077dba8c0b6f7781c");
        assert_eq!(hex::encode(cbor::sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
    #[test]
    fn m1drive_signed_owner_codecs_receive_source_in_isolated_batches() {
        let volume = TestVolume::new();
        let script = "import json; from tests.dyn.fin_m1drive.native_faa_source_fixture import owner_sources; print(json.dumps(owner_sources()))";
        let output = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into()))
            .args(["-c",script]).output().unwrap();
        assert!(output.status.success(),"owner source fixture: {}",String::from_utf8_lossy(&output.stderr));
        let fixture: Json = serde_json::from_slice(&output.stdout).unwrap();
        let root: [u8;32] = hex::decode(fixture["root"].as_str().unwrap()).unwrap().try_into().unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let source = hex::decode(case["source"].as_str().unwrap()).unwrap();
            let record = case["record"].as_str().unwrap();
            let value = decode(&hex::decode(case["value"].as_str().unwrap()).unwrap()).unwrap();
            let mut schemas = Stage1Schemas {
                keys:BTreeMap::new(),root,run_object:fixture["run"].as_str().unwrap().into(),
                control_key:fixture["control"].as_str().unwrap().into(),control_keys:BTreeMap::new(),
                route_spec:None,head_cid:cid(&source),source_cid:Some(cid(&source)),
                source_rows:Some(hex::encode(&source)),checkpoint_parts:None,current_roots:BTreeMap::new(),
                historical_roots:BTreeMap::new(),historical_context:hex::encode(encode(&Value::Array(vec![])).unwrap()),
                allow_adapter:true, participant_fetch: false,scope:volume.0.join(record),
            };
            schemas.warm_entries(&[(record.into(),value.clone())]).unwrap();
            schemas.allow_adapter=false;
            schemas.scoped().validate(record,&value).unwrap();
            schemas.allow_adapter=true;
            schemas.scope.push("single");
            schemas.validate(record,&value).unwrap();
            let mut corrupt=value.clone();
            if let Value::Map(ref mut fields)=corrupt {
                fields.insert("sig".into(),Value::Bytes(vec![0;64]));
            }
            assert!(schemas.warm_entries(&[(record.into(),corrupt)]).is_err());
            // Missing actual member/READY source cannot borrow prior success.
            schemas.source_rows=Some(hex::encode(encode(&Value::Array(vec![])).unwrap()));
            schemas.source_cid=Some(cid(b"empty source"));
            assert!(schemas.warm_entries(&[(record.into(),value.clone())]).is_err());
            schemas.source_rows=None;schemas.source_cid=None;
            assert!(schemas.warm_entries(&[(record.into(),value)]).is_err());
        }
    }
    #[test]
    fn m1drive_each_faa_codec_receives_its_original_source_in_isolated_batches() {
        let volume = TestVolume::new();
        let script = "import json; from tests.dyn.fin_m1drive.native_faa_source_fixture import generate; print(json.dumps(generate()))";
        let output = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into()))
            .args(["-c",script]).output().unwrap();
        assert!(output.status.success(),"FAA source fixture: {}",String::from_utf8_lossy(&output.stderr));
        let fixture: Json = serde_json::from_slice(&output.stdout).unwrap();
        let root: [u8;32] = hex::decode(fixture["root"].as_str().unwrap()).unwrap().try_into().unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let source = hex::decode(case["source"].as_str().unwrap()).unwrap();
            let record = case["record"].as_str().unwrap();
            let value = decode(&hex::decode(case["value"].as_str().unwrap()).unwrap()).unwrap();
            let mut schemas = Stage1Schemas {
                keys:BTreeMap::new(),root,run_object:fixture["run"].as_str().unwrap().into(),
                control_key:fixture["control"].as_str().unwrap().into(),control_keys:BTreeMap::new(),
                route_spec:None,head_cid:cid(&source),source_cid:Some(cid(&source)),
                source_rows:Some(hex::encode(&source)),checkpoint_parts:None,current_roots:BTreeMap::new(),
                historical_roots:BTreeMap::new(),historical_context:hex::encode(encode(&Value::Array(vec![])).unwrap()),
                allow_adapter:true, participant_fetch: false,scope:volume.0.join(record),
            };
            // A split or cache-filtered metadata batch can contain ONLY this
            // descriptor. Its owning validator still needs the actual source.
            schemas.warm_entries(&[(record.into(),value.clone())]).unwrap();
            schemas.allow_adapter=false;
            schemas.scoped().validate(record,&value).unwrap();
            schemas.allow_adapter=true;
            schemas.scope.push("original-single-validator");
            schemas.validate(record,&value).unwrap();
            // Context omission and altered bytes must still reach/refuse in
            // the unchanged owning validators, with no empty-source fallback.
            let bad = Value::Array(vec![]);
            let bad_status = if record == "cpu-faa-pending-keys" { St::REFUSED_RECEIPT } else { St::RECORD_REJECTED };
            assert_eq!(schemas.warm_entries(&[(record.into(),bad)]),Err(bad_status));
            schemas.source_rows=None;schemas.source_cid=None;
            assert_eq!(schemas.warm_entries(&[(record.into(),value)]),Err(St::RECORD_REJECTED));
        }
    }
    #[test]
    fn fin_native_schema_history_requires_exact_same_run_predecessor() {
        let volume = TestVolume::new();
        let script = r#"import json
from tests.dyn.fin_reads.test_native_schema import predecessor_fixture
from mesh.wire import cbor, envelope, ids
from tests.dyn.a1 import fixtures as A
current, previous, signed, context = predecessor_fixture()
proof = context['historical_context'][0]
extra = envelope.sign('run-object', dict(previous, owner_policy='other'), A.CONTROL_SEED)
print(json.dumps(dict(run=cbor.encode(current).hex(), signed=cbor.encode(signed).hex(),
    unsigned=cbor.encode(previous).hex(), foreign=cbor.encode(dict(previous, run_id='dd'*16)).hex(),
    extra=extra.hex(), root=context['root_key'].hex(), key=A.CONTROL_PUB.hex(),
    proof={k:v.hex() for k,v in proof.items()})))"#;
        let output = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into()))
            .args(["-c", script]).output().unwrap();
        assert!(output.status.success(), "predecessor fixture generator failed");
        let fixture: Json = serde_json::from_slice(&output.stdout).unwrap();
        let raw = |field: &str| hex::decode(fixture[field].as_str().unwrap()).unwrap();
        let proof = |field: &str| hex::decode(fixture["proof"][field].as_str().unwrap()).unwrap();
        let root: [u8; 32] = raw("root").try_into().unwrap();
        let key: [u8; 32] = raw("key").try_into().unwrap();
        let run = decode(&raw("run")).unwrap();
        let head_raw = proof("head");
        let blobs = BTreeMap::from([(cid(&head_raw), head_raw)]);
        let (historical_roots, historical_context) = schema_history(&blobs,
            &[proof("succession")], &[proof("control_cert")], &root, &run).unwrap();
        let mut renewed = open_body(&proof("control_cert")).unwrap();
        put_map(&mut renewed, "serial", Value::Uint(2)).unwrap();
        let renewed = sign("control-service-cert", &renewed, &[90; 32]).unwrap();
        let forward = schema_history(&blobs, &[proof("succession")],
            &[proof("control_cert"), renewed.clone()], &root, &run).unwrap();
        let reverse = schema_history(&blobs, &[proof("succession")],
            &[renewed, proof("control_cert")], &root, &run).unwrap();
        assert_eq!(forward, reverse, "renewal inventory order must not invalidate the warm cache");
        let mut schemas = Stage1Schemas {
            keys: BTreeMap::from([(hex::encode(cbor::kid(&key)), hex::encode(&key))]),
            root, run_object: fixture["run"].as_str().unwrap().into(),
            control_key: hex::encode(&key), control_keys: BTreeMap::new(), route_spec: None,
            head_cid: vec![], source_cid: None, source_rows: None, checkpoint_parts: None,
            current_roots: BTreeMap::from([("run-object".into(), cid(&raw("run")))]),
            historical_roots, historical_context, allow_adapter: true, participant_fetch: false, scope: volume.0.clone(),
        };
        schemas.validate("run-object", &decode(&raw("signed")).unwrap()).unwrap();
        for field in ["unsigned", "foreign", "extra"] {
            assert_eq!(schemas.validate("run-object", &decode(&raw(field)).unwrap()), Err(St::RECORD_REJECTED));
        }
        let mut foreign = run.clone();
        put_map(&mut foreign, "run_id", Value::Text("dd".repeat(16))).unwrap();
        assert!(schema_history(&blobs, &[proof("succession")], &[proof("control_cert")], &root, &foreign).is_err());
        assert!(schema_history(&blobs, &[proof("succession")], &[proof("control_cert")], &[91; 32], &run).is_err());
        // Removing proof must invalidate both the envelope and body warm entries.
        schemas.historical_context = hex::encode(encode(&Value::Array(vec![])).unwrap());
        schemas.historical_roots.clear();
        schemas.allow_adapter = false;
        assert_eq!(schemas.validate("run-object", &decode(&raw("signed")).unwrap()), Err(St::REFUSED_STATE));
        assert_eq!(schemas.validate("run-object", &decode(&raw("unsigned")).unwrap()), Err(St::REFUSED_STATE));
    }

    #[tokio::test]
    async fn fin_original_binary_evl_frame_uses_owning_source_validator() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        let script = r#"import json, sys
from mesh.control import schema as S, members as M
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.wire import cbor, envelope, ids
ro = cbor.decode(bytes.fromhex(sys.argv[1]))
seed = bytes([51])*32
frame = E.encode_frame(ro, block=0, term=1, fold_seq=1,
    payload=E.encode_payload(b'original numerical bytes', [], [], [], dict(clock_seq=0, served=0)),
    prev_chain_hash=bytes(32), seed=seed)
head = E.head_for_frame(frame)
own = dict(v=1, block=0, term=1, state='ACTIVE', holder_inc=1, replicas=[],
    holder_pid=ids.participant_id(envelope.pubkey_of_seed(seed)))
member = dict(v=1, participant_id=own['holder_pid'], node_pubkey=envelope.pubkey_of_seed(seed),
    incarnation=1, term=1, status='live', launch_generation=1, launch_nonce_digest=bytes(32),
    token_id='component', capacity_class='pro6000', package_digest=bytes(32), composer_base=0,
    composer_count=ro['rank_count'], owner_eligibility=False, admitted_unix_ms=0)
rows = cbor.sorted_iarray([dict(domain='ownership',partition='0',k='head/0',row=E.HEAD.encode(head)),
    dict(domain='ownership',partition='0',k='own/0',row=E.OWN.encode(own)),
    dict(domain='members',partition='0',k='part/'+member['participant_id'],row=M.PARTICIPANT_RECORD.encode(member))],
    ('domain','partition','k'))
print(json.dumps(dict(frame=frame.hex(), head=E.HEAD.encode(head).hex(), source=cbor.encode(rows).hex())))
"#;
        let mut command = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap());
        command.args(["-c", script, &schemas.run_object]);
        if let Some(path) = std::env::var_os("PARALLAX_SCHEMA_PYTHONPATH") {
            command.env("PYTHONPATH", path);
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let fixture: Json = serde_json::from_slice(&output.stdout).unwrap();
        let raw = |name: &str| hex::decode(fixture[name].as_str().unwrap()).unwrap();
        let frame = raw("frame");
        assert!(decode(&frame).is_err());
        let value = closure_schema_value("evl-frame", &frame).unwrap();
        assert_eq!(value, Value::Bytes(frame.clone()));
        assert!(closure_schema_value("unknown", &frame).is_err());
        for (label, raw) in [("productive-mask", vec![1u8; 24]), ("faa-packet-data", vec![2u8; 96])] {
            assert_eq!(closure_schema_value(label, &raw).unwrap(), Value::Bytes(raw.clone()));
            assert!(closure_schema_value(label, &[]).is_err());
            assert!(closure_schema_value("unknown", &raw).is_err());
            assert_eq!(schemas.cache_key(label, &encode(&Value::Bytes(raw.clone())).unwrap()).4, cid(&raw));
        }


        schemas.source_cid = Some(cid(&raw("source")));
        schemas.source_rows = Some(fixture["source"].as_str().unwrap().into());
        schemas.allow_adapter = true;
        SCHEMA_CONTEXT_BUILDS.with(|count| count.set(0));
        schemas.warm_entries(&[("snapshot".into(), decode(&raw("source")).unwrap()),
            ("head-record".into(), decode(&raw("head")).unwrap()),
            ("evl-frame".into(), value.clone()), ("consumed-vector".into(), Value::Array(vec![]))]).unwrap();
        assert_eq!(SCHEMA_CONTEXT_BUILDS.with(|count| count.get()), 1,
            "rebuilding the full immutable context per accepted snapshot row delays native adoption");
        schemas.allow_adapter = false;
        SCHEMA_CONTEXT_BUILDS.with(|count| count.set(0));
        {
            let scoped = schemas.scoped();
            scoped.validate("evl-frame", &value).unwrap();
            for row in decode(&raw("source")).unwrap().array().unwrap() {
                scoped.validate("snapshot-row", row).unwrap();
            }
        }
        assert_eq!(SCHEMA_CONTEXT_BUILDS.with(|count| count.get()), 1);
        assert_eq!(schemas.cache_key("evl-frame", &encode(&value).unwrap()).4, cid(&frame));
        let mut corrupted = frame.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        schemas.allow_adapter = true;
        assert!(schemas.warm_entries(&[("evl-frame".into(),
            closure_schema_value("evl-frame", &corrupted).unwrap())]).is_err());
        schemas.allow_adapter = false;
        schemas.validate("evl-frame", &value).unwrap();
        // The real retention pass must retain this exact validated result.
        // Using the bridge-wrapper CID would silently evict it after save,
        // making subsequent cache-only network validation refuse the frame.
        let world = node.world.as_mut().unwrap();
        world.blobs_mut().insert(cid(&frame), frame);
        persist_blobs(&volume.0, world).unwrap();
        retain_closures(&volume.0, world, None, &[]).unwrap();
        schemas.validate("evl-frame", &value).unwrap();
        schemas.source_cid = Some(vec![0]);
        assert_eq!(schemas.validate("evl-frame", &value), Err(St::REFUSED_STATE));
        schemas.allow_adapter = true;
        schemas.source_rows = Some(hex::encode(encode(&Value::Array(vec![])).unwrap()));
        assert!(schemas.warm_entries(&[("evl-frame".into(), value)]).is_err());
    }

    // Unit coverage for the native -> owning Python schema boundary. These
    // typed fixtures confer no authority or canonical FAA transition credit.
    fn check_isolated_faa_source(batch: bool) {
        let volume = TestVolume::new();
        let fixture: Json = if let Some(path) = std::env::var_os("M1SCOUT_FAA_SCHEMA_INPUT") {
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
        } else {
            let python = std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap();
            let output = std::process::Command::new(python)
                .args(["-m", "tests.dyn.fin_m1scout.faa_schema_fixture"])
                .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
                .output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            serde_json::from_slice(&output.stdout).unwrap()
        };
        for case in fixture["cases"].as_array().unwrap() {
            let record = case["record"].as_str().unwrap();
            let raw = hex::decode(case["value"].as_str().unwrap()).unwrap();
            let value = decode(&raw).unwrap();
            let source = hex::decode(case["source"].as_str().unwrap()).unwrap();
            let mut schemas = Stage1Schemas {
                keys: BTreeMap::new(), root: [23; 32],
                run_object: fixture["run"].as_str().unwrap().into(),
                control_key: String::new(), control_keys: BTreeMap::new(), route_spec: None,
                head_cid: cid(b"typed schema boundary only"),
                source_cid: Some(cid(&source)), source_rows: None, checkpoint_parts: None,
                current_roots: BTreeMap::new(), historical_roots: BTreeMap::new(),
                historical_context: hex::encode(encode(&Value::Array(vec![])).unwrap()),
                allow_adapter: true, participant_fetch: false, scope: volume.0.join(record),
            };
            let check = |s: &Stage1Schemas, v: &Value| {
                if batch { s.warm_entries(&[(record.into(), v.clone())]) }
                else { s.validate(record, v) }
            };
            assert!(check(&schemas, &value).is_err(), "missing source: {record}");
            schemas.source_rows = Some(hex::encode(&source));
            check(&schemas, &value).unwrap_or_else(|error|
                panic!("isolated {record} lost its original source (batch={batch}): {error:?}"));
            schemas.allow_adapter = false;
            schemas.scoped().validate(record, &value).unwrap();
            // Cache-only adoption still binds the complete original source.
            schemas.source_cid = Some(cid(b"another authenticated source"));
            assert_eq!(schemas.scoped().validate(record, &value), Err(St::REFUSED_STATE));
            schemas.allow_adapter = true;
            let empty = encode(&Value::Array(vec![])).unwrap();
            schemas.source_cid = Some(cid(&empty));
            schemas.source_rows = Some(hex::encode(&empty));
            assert!(check(&schemas, &value).is_err(), "wrong source: {record}");
            if let Some(wrong_sources) = case["bad_sources"].as_array() {
                for wrong in wrong_sources {
                    let bytes = hex::decode(wrong.as_str().unwrap()).unwrap();
                    schemas.source_cid = Some(cid(&bytes));
                    schemas.source_rows = Some(hex::encode(&bytes));
                    assert!(check(&schemas, &value).is_err(), "bad source binding: {record}");
                }
            }
            schemas.source_cid = Some(cid(&source));
            schemas.source_rows = Some(hex::encode(&source));
            for invalid in [Value::Array(vec![]), Value::Uint(1)] {
                assert!(check(&schemas, &invalid).is_err(), "bad value: {record}");
            }
            let mut duplicated = value.array().unwrap().to_vec();
            duplicated.push(duplicated[0].clone());
            assert!(check(&schemas, &Value::Array(duplicated)).is_err(), "duplicate: {record}");
            if value.array().unwrap().len() > 1 {
                let mut reversed = value.array().unwrap().to_vec();
                reversed.reverse();
                assert!(check(&schemas, &Value::Array(reversed)).is_err(), "bad order: {record}");
            }
            schemas.allow_adapter = false;
            schemas.scoped().validate(record, &value).unwrap();
        }
    }

    #[test]
    fn m1scout_isolated_faa_batch_receives_original_source() {
        check_isolated_faa_source(true);
    }

    #[test]
    fn m1scout_isolated_faa_single_receives_original_source() {
        check_isolated_faa_source(false);
    }

    #[tokio::test]
    async fn m1drive_schema_context_storage_is_shared_without_changing_any_key() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        let context = schemas.schema_context_key();
        let bytes = encode(&Value::Array(vec![])).unwrap();
        let first = schemas.cache_key_in_context("orders", &bytes, &context);
        let second = schemas.cache_key_in_context("controls", &bytes, &context);
        assert_eq!(first.2.as_bytes(), context.as_bytes());
        assert_eq!(second.2.as_bytes(), context.as_bytes());
        assert!(std::ptr::eq(first.2.as_ptr(), second.2.as_ptr()),
            "each native schema entry copies the same complete immutable context");
        schemas.allow_adapter = true;
        schemas.warm_entries(&[("orders".to_owned(), Value::Array(vec![]))]).unwrap();
        schemas.allow_adapter = false;
        let scoped = schemas.scoped();
        let key = schemas.cache_key_in_context("orders", &bytes, &scoped.context);
        let stored = schema_cache().lock().unwrap().get(&key).unwrap().2.clone();
        assert!(std::ptr::eq(stored.as_ptr(), scoped.context.as_ptr()),
            "native adoption recopies a context already owned by its exact warm entries");
        let again = schemas.scoped();
        assert!(std::ptr::eq(scoped.context.as_ptr(), again.context.as_ptr()));
        scoped.validate("orders", &Value::Array(vec![])).unwrap();
        assert_eq!(scoped.validate("orders", &Value::Uint(0)), Err(St::REFUSED_STATE));
    }

    #[tokio::test]
    async fn retained_candidate_can_revalidate_its_signed_successor_after_history_pruning() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        // On restart the last checkpoint is available before a live adoption.
        // One responder can deliver a newer candidate during Contact.
        node.world = None;
        node.phase = Phase::Contact;
        node.warmed_received_bundle_from(raw.clone(), BTreeSet::from([node.local_bytes.clone()]),
            Some(node.local), node.peer_env.clone(), true);
        let candidate = node.candidate.as_ref().unwrap();
        assert!(candidate.validated.is_none());
        let head = candidate.floor.head_cid.clone();
        node.no_more_targets();
        let restored = node.world.as_ref().unwrap();
        assert_ne!(head, restored.floor.head_cid);
        let served = restored.peer_records.keys().cloned().collect();
        // An ordinary second warm can hit the retained signed envelope.
        // Its verified body must still be available to cache-only adoption.
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let checked = node.checked_local_bundle(raw.clone()).unwrap();
        assert_eq!(checked.floor.head_cid, head);
        assert!(checked.validated.is_none());
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
        assert_eq!(node.world.as_ref().unwrap().floor.head_cid, head);
    }

    #[tokio::test]
    async fn schema_retention_expires_head_context_for_a_still_retained_object() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_mut().unwrap();
        let mut schemas = Stage1Schemas::new(world, &node.root, &volume.0).unwrap();
        let bytes = world.blobs.values().next().unwrap();
        let current = schemas.cache_key("retention-test", bytes);
        schemas.head_cid = cid(b"older head");
        let older = schemas.cache_key("retention-test", bytes);
        assert_eq!(older.4, current.4);
        schema_cache().lock().unwrap().extend([older.clone(), current.clone()]);
        persist_blobs(&volume.0, world).unwrap();
        let seq = world.floor.seq;
        world.floor.seq = seq + 1;
        let history = volume.0.join("head-history");
        std::fs::create_dir_all(&history).unwrap();
        let row = json!({"lineage":world.floor.lineage_id,"seq":seq,
            "head_cid":hex::encode(&schemas.head_cid),"cids":[hex::encode(&older.4)]});
        atomic_write(&history.join(history_name(&world.floor.lineage_id, seq)), row.to_string().as_bytes()).unwrap();
        retain_closures(&volume.0, world, None, &[]).unwrap();
        assert!(schema_cache().lock().unwrap().contains(&older));
        world.floor.seq = seq + 64;
        retain_closures(&volume.0, world, None, &[]).unwrap();
        let cache = schema_cache().lock().unwrap();
        assert!(cache.contains(&current));
        assert!(!cache.contains(&older));
    }

    #[test]
    fn m1drive_schema_context_order_is_original_full_byte_order() {
        for left in ["", "a", "aa", "z", "α", "a\0z"] {
            let shared = SchemaContext::new(left.into(), Vec::new());
            assert_eq!(shared.cmp(&shared.clone()), std::cmp::Ordering::Equal);
            for right in ["", "a", "aa", "z", "α", "a\0z"] {
                let distinct = SchemaContext::new(right.into(), Vec::new());
                assert_eq!(shared.cmp(&distinct), left.cmp(right));
                assert_eq!(shared == distinct, left == right);
            }
        }
    }

    #[test]
    fn canonical_dependency_validation_borrows_the_verified_wire() {
        use std::borrow::Cow;
        let page = cbor::map(&[("data", Value::Bytes(vec![7; 900_000]))]);
        let original = encode(&page).unwrap();
        let (value, bytes) = dependency_schema_input("state-page", &original).unwrap();
        assert_eq!(value, page);
        assert!(matches!(bytes, Cow::Borrowed(wire) if std::ptr::eq(wire, original.as_slice())));
        let mut trailing = original;
        trailing.push(0);
        assert_eq!(dependency_schema_input("state-page", &trailing).unwrap_err(), St::BAD_CANONICAL);
        for name in ["evl-frame", "faa-full-state", "productive-mask", "faa-packet-data"] {
            let wire = [0xff; 8];
            let (framed, bytes) = dependency_schema_input(name, &wire).unwrap();
            assert_eq!(framed, Value::Bytes(wire.to_vec()));
            assert_eq!(bytes.as_ref(), encode(&framed).unwrap());
            assert!(dependency_schema_input(name, &[]).is_err());
        }
    }

    #[tokio::test]
    async fn received_warm_keeps_complete_wire_and_checks_omitted_disk_bytes() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let mut full = restore_local_bundle(&world.bundle, &volume.0).unwrap();
        let original = full.as_ptr();
        warm_received_bundle(&mut full, &node.root, &volume.0, Role::Participant).unwrap();
        assert_eq!(full.as_ptr(), original, "complete native fetch was serialized again");

        let mut sparse = decode(&full).unwrap();
        let Value::Map(fields) = &mut sparse else { unreachable!() };
        let Some(Value::Array(deps)) = fields.get_mut("dependencies") else { unreachable!() };
        let Value::Map(dep) = &mut deps[0] else { unreachable!() };
        let data = dep.remove("bytes").unwrap();
        let disk = volume.0.join("blobs").join(hex::encode(dep["cid"].bytes().unwrap()));
        std::fs::create_dir_all(disk.parent().unwrap()).unwrap();
        std::fs::write(&disk, data.bytes().unwrap()).unwrap();
        let sparse = encode(&sparse).unwrap();
        let mut restored = sparse.clone();
        warm_received_bundle(&mut restored, &node.root, &volume.0, Role::Participant).unwrap();
        assert_eq!(restored, full);
        assert!(restored.capacity() <= restored.len() + 64,
            "restoring {} bytes reserved {} after the full canonical length was checked",
            restored.len(), restored.capacity());
        std::fs::write(&disk, b"changed").unwrap();
        let mut damaged = sparse.clone();
        assert_eq!(warm_received_bundle(&mut damaged, &node.root, &volume.0, Role::Participant), Err(St::RECORD_REJECTED));
        assert_eq!(damaged, sparse);
    }

    #[tokio::test]
    async fn omitted_dependency_uses_owned_disk_bytes_or_the_original_peer_fetch() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let full = restore_local_bundle(&world.bundle, &volume.0).unwrap();
        let mut inventory = decode(&full).unwrap();
        let Value::Map(fields) = &mut inventory else { unreachable!() };
        let Some(Value::Array(deps)) = fields.get_mut("dependencies") else { unreachable!() };
        let Value::Map(row) = &mut deps[0] else { unreachable!() };
        let digest = row["cid"].bytes().unwrap().to_vec();
        let data = row.remove("bytes").unwrap();
        let inventory = encode(&inventory).unwrap();
        let disk = volume.0.join("blobs").join(hex::encode(&digest));
        let moved = volume.0.join("moved-dependency");
        std::fs::rename(&disk, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &disk).unwrap();
        assert!(matches!(restore_local_bundle(&inventory, &volume.0),
            Err(e) if e.status == St::RETRY_UNAVAILABLE), "recovery followed a relocated dependency");

        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        node.live.server = Some(peer);
        node.live.fetched_peer = world.peer_records.get(&peer.to_bytes()).cloned();
        let deadline = node.deadline;
        node.world = None;  // Cold Contact has no accepted in-memory copy.
        node.on_bundle_response(inventory.clone());
        assert_eq!(node.live.wait_blob.values().collect::<Vec<_>>(), [&digest]);
        assert!(node.schema_job.is_none());
        let id = *node.live.wait_blob.keys().next().unwrap();
        node.on_rr(Rr::Blob, peer, request_response::Message::Response {
            request_id: id, response: CborBstr(data.bytes().unwrap().to_vec()),
        });
        let (action, result) = node.schema_job.take().unwrap().await.unwrap();
        result.unwrap();
        assert!(matches!(action, WarmAction::Received(raw, served, Some(source), _, true)
            if raw == full && source == peer && served == BTreeSet::from([peer.to_bytes()])));
        assert_eq!(node.deadline, deadline);
        assert!(disk.is_symlink());

        std::fs::remove_file(&disk).unwrap();
        std::fs::File::create(&disk).unwrap().set_len(BUNDLE_CAP as u64 + 1).unwrap();
        assert!(matches!(restore_local_bundle(&inventory, &volume.0),
            Err(e) if e.status == St::RECORD_REJECTED));
        std::fs::rename(&moved, &disk).unwrap();
        assert_eq!(std::fs::read(&disk).unwrap(), data.bytes().unwrap());
        assert_eq!(restore_local_bundle(&inventory, &volume.0).unwrap(), full);
    }

    #[tokio::test]
    async fn fin_repeated_warm_reuses_only_exact_authenticated_schema_results() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let entry = ("orders".to_owned(), Value::Array(vec![]));
        let mut schemas = Stage1Schemas::new(world, &node.root, &volume.0).unwrap();
        schemas.allow_adapter = true;
        schemas.warm_entries(&[entry.clone()]).unwrap();
        // No adapter is available on the network thread. An exact repeated
        // warm must complete without launching another Python process.
        schemas.allow_adapter = false;
        schemas.warm_entries(&[entry.clone()]).unwrap();
        assert_eq!(schemas.warm_entries(&[("unknown".into(), entry.1.clone())]), Err(St::REFUSED_STATE));
        assert_eq!(schemas.warm_entries(&[(entry.0.clone(), Value::Uint(0))]), Err(St::REFUSED_STATE));
        for field in ["head", "source", "root", "run", "keys", "history", "roots", "volume"] {
            let mut changed = Stage1Schemas::new(world, &node.root, &volume.0).unwrap();
            match field {
                "head" => changed.head_cid.push(0),
                "source" => changed.source_cid = Some(vec![0]),
                "root" => changed.root[0] ^= 1,
                "run" => changed.run_object.push('0'),
                "keys" => changed.keys.clear(),
                "history" => changed.historical_context.push('0'),
                "roots" => { changed.current_roots.insert("orders".into(), vec![0]); },
                "volume" => changed.scope.push("foreign"),
                _ => unreachable!(),
            }
            assert_eq!(changed.warm_entries(&[entry.clone()]), Err(St::REFUSED_STATE), "{field}");
            assert_eq!(changed.scoped().validate(&entry.0, &entry.1), Err(St::REFUSED_STATE), "{field}");
        }
        // A miss with the adapter enabled still runs the owning validator.
        schemas.allow_adapter = true;
        assert!(schemas.warm_entries(&[(entry.0, Value::Uint(0))]).is_err());
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn m1drive_concurrent_exact_schema_warms_validate_once_and_reap_worker() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::{Command, Stdio};
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        schemas.allow_adapter = true;
        schemas.scope.push("concurrent-cold");
        let calls = volume.0.join("schema-calls");
        let wrapper = volume.0.join("schema-worker");
        let original = std::env::var_os("PARALLAX_SCHEMA_PYTHON");
        let interpreter = original.clone().unwrap_or_else(|| "python3".into());
        let script = format!("#!{}\nimport os,time\nfrom mesh.discovery import records as R\noriginal=R._schema_request\ndef observed(*a,**kw):\n with open({:?},'a') as out:out.write(str(os.getpid())+'\\n')\n time.sleep(.1)\n return original(*a,**kw)\nR._schema_request=observed\nR._schema_worker()\n",
            interpreter.to_string_lossy(), calls.to_string_lossy());
        std::fs::write(&wrapper, script).unwrap();
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::env::set_var("PARALLAX_SCHEMA_PYTHON", &wrapper);
        let entries = vec![("orders".to_owned(), Value::Array(vec![]))];
        let barrier = std::sync::Barrier::new(2);
        let results = std::thread::scope(|workers| {
            let first = workers.spawn(|| { barrier.wait(); schemas.warm_entries(&entries) });
            let second = workers.spawn(|| { barrier.wait(); schemas.warm_entries(&entries) });
            (first.join().unwrap(), second.join().unwrap())
        });
        let duplicate_calls = std::fs::read_to_string(&calls).unwrap().lines().count();
        let bad = vec![("orders".to_owned(), Value::Uint(0))];
        let refused = (schemas.warm_entries(&bad), schemas.warm_entries(&bad));
        schemas.root[0] ^= 1;
        let changed_context = schemas.warm_entries(&entries);
        let recorded = std::fs::read_to_string(&calls).unwrap();
        // Malformed framing terminates this actual worker. The owning slot
        // must kill/wait its exact child before this test restores config.
        let stopped = python_batch_status(vec![0xf6], Duration::from_secs(3), false);
        match original {
            Some(value) => std::env::set_var("PARALLAX_SCHEMA_PYTHON", value),
            None => std::env::remove_var("PARALLAX_SCHEMA_PYTHON"),
        }
        for pid in recorded.lines().collect::<BTreeSet<_>>() {
            assert!(!Command::new("kill").args(["-0", pid])
                .stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap().success());
        }
        assert!(stopped.is_err());
        assert_eq!(results, (Ok(()), Ok(())));
        assert_eq!(refused, (Err(St::RECORD_REJECTED), Err(St::RECORD_REJECTED)));
        assert_eq!(changed_context, Ok(()));
        assert_eq!(duplicate_calls, 1, "concurrent full-byte/context-identical warms repeated the owning validator");
        assert_eq!(recorded.lines().count(), 4, "refusals or changed contexts reused another batch's result");
    }

    #[tokio::test]
    async fn m1drive_one_warm_validates_each_exact_descriptor_and_body_once() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        let orders = ("orders".to_owned(), Value::Array(vec![]));
        let snapshot = ("snapshot".to_owned(), Value::Array(vec![]));
        let entries = vec![orders.clone(), snapshot.clone(), orders.clone(), snapshot.clone()];
        let prepared = schemas.prepare_schema_entries(&entries).unwrap();
        assert_eq!(prepared.len(), 2,
            "outer inventory and head dependency aliases repeated full owning validation in one warm");
        assert_eq!(prepared.iter().map(|e| e.record).collect::<Vec<_>>(), vec!["orders", "snapshot"]);
        assert_eq!(prepared[0].key.4, prepared[1].key.4);
        assert_ne!(prepared[0].key, prepared[1].key, "one CID cannot substitute for another descriptor");
        schemas.allow_adapter = true;
        schemas.warm_entries(&entries).unwrap();
        schemas.allow_adapter = false;
        for (record,value) in &entries { schemas.scoped().validate(record,value).unwrap(); }
        // A different owning codec over identical bytes must still reach its
        // real validator. A changed body under the same codec must too.
        schemas.allow_adapter = true;
        let unknown = ("unknown-descriptor".to_owned(), orders.1.clone());
        assert_eq!(schemas.warm_entries(&[orders.clone(), unknown.clone(), unknown]), Err(St::RECORD_REJECTED));
        let changed = (orders.0.clone(), Value::Uint(0));
        assert!(schemas.warm_entries(&[orders, changed.clone(), changed]).is_err());
        schemas.allow_adapter = false;
        assert_eq!(schemas.scoped().validate("orders", &Value::Uint(0)), Err(St::REFUSED_STATE));
        schemas.head_cid.push(0);
        assert_eq!(schemas.warm_entries(&entries), Err(St::REFUSED_STATE),
            "another head must not reuse the previous context's verdicts");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn participant_page_verifier_can_refuse_while_metadata_adapter_is_occupied() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        schemas.allow_adapter = true;
        schemas.participant_fetch = true;
        let invalid = [("block-state-page".to_owned(), Value::Map(BTreeMap::new()))];
        let original = schemas.warm_entries(&invalid).unwrap_err();
        let flight = schema_flight(false).lock().unwrap();
        let adapter = schema_worker(false).lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let observed = std::thread::scope(|threads| {
            threads.spawn(|| tx.send(schemas.warm_entries(&invalid)).unwrap());
            let received = rx.recv_timeout(Duration::from_millis(700));
            drop(adapter);
            drop(flight);
            received
        });
        assert_eq!(observed.unwrap(), Err(original));
        schemas.allow_adapter = false;
        assert_eq!(schemas.warm_entries(&invalid), Err(St::REFUSED_STATE));
    }

    #[tokio::test]
    async fn m1drive_parallel_schema_warm_requires_both_owning_validators() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut schemas = Stage1Schemas::new(node.world.as_ref().unwrap(), &node.root, &volume.0).unwrap();
        schemas.allow_adapter = true;
        let metadata = ("orders".to_owned(), Value::Array(vec![]));
        let bad_page = ("block-state-page".to_owned(), Value::Map(BTreeMap::new()));
        assert!(schemas.warm_entries(&[metadata.clone(), bad_page.clone()]).is_err());
        // A successful metadata preparation cannot cache a failed page or
        // make a later combined request pass without its owning validator.
        schemas.allow_adapter = false;
        schemas.warm_entries(&[metadata.clone()]).unwrap();
        assert_eq!(schemas.warm_entries(&[metadata, bad_page]), Err(St::REFUSED_STATE));
    }

    #[tokio::test]
    async fn fin_native_schema_cache_binds_run_keys_and_typed_snapshot_field() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let mut schemas = Stage1Schemas::new(world, &node.root, &volume.0).unwrap();
        schemas.allow_adapter = true;
        let own = cbor::map(&[
            ("v", Value::Uint(1)), ("block", Value::Uint(0)),
            ("holder_pid", Value::Text("holder".into())),
            ("holder_inc", Value::Uint(1)), ("term", Value::Uint(1)),
            ("state", Value::Text("ACTIVE".into())), ("replicas", Value::Array(vec![])),
        ]);
        let row = cbor::map(&[
            ("domain", Value::Text("ownership".into())),
            ("partition", Value::Text("0".into())), ("k", Value::Text("own/0".into())),
            ("row", Value::Bytes(encode(&own).unwrap())),
        ]);
        let cut = Value::Array(vec![row.clone()]);
        schemas.validate("snapshot", &cut).unwrap();
        schemas.allow_adapter = false;
        assert_eq!(schemas.validate("snapshot-row", &row), Err(St::REFUSED_STATE));
        schemas.allow_adapter = true;
        schemas.source_cid = Some(cid(&encode(&cut).unwrap()));
        schemas.source_rows = Some(hex::encode(encode(&cut).unwrap()));
        schemas.validate("snapshot", &cut).unwrap();
        schemas.allow_adapter = false;
        schemas.validate("snapshot-row", &row).unwrap();
        schemas.validate("own_snapshot_cid", &row).unwrap();
        assert_eq!(schemas.validate("home_snapshot_cid", &row), Err(St::REFUSED_STATE));
        let run = schemas.run_object.clone();
        schemas.run_object = hex::encode(encode(&cbor::map(&[("v", Value::Uint(2))])).unwrap());
        assert_eq!(schemas.validate("snapshot-row", &row), Err(St::REFUSED_STATE));
        schemas.run_object = run;
        schemas.head_cid.push(0);
        assert_eq!(schemas.validate("snapshot-row", &row), Err(St::REFUSED_STATE));
        schemas.head_cid.pop();
        schemas.keys.clear();
        assert_eq!(schemas.validate("snapshot-row", &row), Err(St::REFUSED_STATE));

        let mut schemas = Stage1Schemas::new(world, &node.root, &volume.0).unwrap();
        let script = r#"import sys
from tests.dyn.fin_reads.test_native_schema import specimen
from mesh.control import schema as S, members as M
from mesh.wire import cbor
ro = cbor.decode(bytes.fromhex(sys.argv[1]))
work = specimen(S.PRODUCTIVE_WORK_EVIDENCE)
work.update(S.binding_of(ro))
cursor = specimen(M.PROJECTION_CURSOR)
cursor['source_lineage'] = ro['lineage_id']
rows = [dict(domain='services', partition='0', k='productive-work/allocated', row=cbor.encode(work)),
        dict(domain='services', partition='0', k='source/productive-work/allocated', row=cbor.encode(cursor))]
print(cbor.encode(cbor.sorted_iarray(rows, ('domain','partition','k'))).hex())"#;
        let output = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into()))
            .args(["-c", script, &schemas.run_object]).output().unwrap();
        assert!(output.status.success(), "source fixture generator failed");
        let bytes = hex::decode(std::str::from_utf8(&output.stdout).unwrap().trim()).unwrap();
        let cut = decode(&bytes).unwrap();
        schemas.source_cid = Some(cid(&bytes));
        schemas.source_rows = Some(hex::encode(&bytes));
        schemas.allow_adapter = true;
        // A real adapter request, not a warm cache hit: context-sensitive rows
        // receive the head's exact combined cut on the per-row native path.
        for row in cut.array().unwrap() {
            schemas.validate("snapshot-row", row).unwrap();
        }
    }

    #[tokio::test]
    async fn b4_3_composed_denied_dial_leaves_no_request_response_connection() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[99; 32]))).unwrap();
        let address: Multiaddr = "/ip4/127.0.0.1/tcp/10099".parse().unwrap();
        let result = node
            .swarm
            .behaviour_mut()
            .handle_established_outbound_connection(
                libp2p::swarm::ConnectionId::new_unchecked(999),
                peer,
                &address,
                libp2p::core::Endpoint::Dialer,
                libp2p::core::transport::PortUse::New,
            );
        assert!(result.is_err());
        assert!(!node.swarm.behaviour().head_rr.is_connected(&peer));
        assert!(!node.swarm.behaviour().peer_rr.is_connected(&peer));
    }
    struct TestVolume(PathBuf);
    impl TestVolume {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "x2-authority-{}-{}",
                std::process::id(),
                hex::encode(
                    identity::Keypair::generate_ed25519()
                        .public()
                        .to_peer_id()
                        .to_bytes()
                )
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TestVolume {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn authority_node(volume: &Path) -> Node {
        authority_node_with_operators(volume, 1)
    }

    fn authority_node_with_operators(volume: &Path, operators: u64) -> Node {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let root_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        // Configure the installed adapter explicitly in the test harness, as deployment does.
        static ADAPTER: std::sync::Once = std::sync::Once::new();
        ADAPTER.call_once(|| {
            if std::env::var_os("PARALLAX_SCHEMA_PYTHON").is_none() {
                std::env::set_var("PARALLAX_SCHEMA_PYTHON", root_dir.join(".venv/bin/python"));
            }
            if std::env::var_os("PARALLAX_SCHEMA_PYTHONPATH").is_none() {
                std::env::set_var("PARALLAX_SCHEMA_PYTHONPATH", root_dir);
            }
        });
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
        child.stdin.take().unwrap().write_all(json!({"operators":operators,"ports":{"1":10001,"2":10002},"addresses":{
            "1":hex::encode(format!("/ip4/127.0.0.1/tcp/10001/p2p/{}", PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[1;32]))).unwrap()).parse::<Multiaddr>().unwrap().to_vec()),
            "2":hex::encode(format!("/ip4/127.0.0.1/tcp/10002/p2p/{}", PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2;32]))).unwrap()).parse::<Multiaddr>().unwrap().to_vec())},"now":now_ms()}).to_string().as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        let fixture: Json = serde_json::from_slice(&output.stdout).unwrap();
        let fixture_path = volume.join("fixture.cbor");
        let raw = std::fs::read(&fixture_path).unwrap_or_else(|_| {
            let raw = hex::decode(fixture["bundle"].as_str().unwrap()).unwrap();
            std::fs::write(fixture_path, &raw).unwrap();
            raw
        });
        let root: [u8; 32] = hex::decode(fixture["root"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap();
        let seed = [1; 32];
        let local_bytes = peer_id(&pubkey_of_seed(&seed));
        let local = PeerId::from_bytes(&local_bytes).unwrap();
        let mut key = seed;
        let kp = identity::Keypair::ed25519_from_bytes(&mut key).unwrap();
        let mut served = BTreeSet::from([peer_id(&pubkey_of_seed(&[2; 32]))]);
        if operators == 2 {
            served.insert(local_bytes.clone());
        }
        let mut evidence = EquivocationTracker::default();
        let mut evidence_log = Vec::new();
        warm_bundle(&raw, &root, volume).unwrap();
        let world = adopt_bundle(
            AdoptionInput::Wire(&raw),
            &root,
            now_ms(),
            "class-a",
            &served,
            None,
            &mut evidence,
            &mut evidence_log,
            volume,
            &verified_peerstore(volume),
            None,
            &local_bytes,
            None,
        )
        .unwrap_or_else(|e| panic!("{}: {}", e.status, e.detail));
        let peer_env = world.peer_records.get(&local_bytes).cloned();
        let mut node = Node {
            cfg: Cfg {
                role: Role::Relay,
                supervised_identity: false,
                identity_generation: None,
                volume: volume.into(),
                listen: None,
                api: "127.0.0.1:0".into(),
                bootstrap: None,
                bootstrap_source: None,
                bootstrap_cache: None,
                bootstrap_run_id: None,
                ready: None,
                deadline: Duration::from_secs(60),
                withhold: false,
                uncertified: false,
                test_probe: false,
                evil_gossip: None,
                seed_hex: None,
                root_hex: None,
                recontact_relays: false,
                admission_gate: false,
            },
            seed,
            seq: 1,
            local,
            local_bytes,
            root,
            capacity: "class-a".into(),
            swarm: build_swarm(kp, true, root, "class-a".into(), None),
            shared: Arc::new(Mutex::new(Shared::default())),
            phase: Phase::Contact,
            deadline: Instant::now() + Duration::from_secs(60),
            targets: Vec::new(),
            target_at: 0,
            strict: false,
            tried_dial: false,
            redial_at: None,
            world: None,
            peer_env,
            floor: None,
            evidence,
            evidence_log,
            head_quarantine: false,
            bucket: Vec::new(),
            routed: Vec::new(),
            providers: BTreeMap::new(),
            health: BTreeMap::new(),
            penalties: HashMap::new(),
            peer_ips: HashMap::new(),
            peer_connections: HashMap::new(),
            contact_sources: BTreeMap::new(),
            contact_run: None,
            contact_error: None,
            evil: None,
            live: LiveFetch::default(),
            candidate: None,
            schema_job: None,
            pending_warm: VecDeque::new(),
            responders: BTreeMap::new(),
        rejection_by_peer: BTreeMap::new(),
            failed_responders: BTreeSet::new(),
            failed_retry: BTreeMap::new(),
            diverse_retry_at: None,
            head_sessions: HashMap::new(),
            completed_head_sessions: HashMap::new(),
            refresh_at: Instant::now(),
            head_refresh_pending: false,
            previous: None,
            gossip_on: false,
            last_tick: Instant::now(),
            recontact_since: None,
            recontact_news_at: None,
            gate: Gate::new(GateShared::new(false)),
        };
        node.finish_adopt(world);
        node
    }
    fn round5_successor(node: &Node) -> Vec<u8> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("uv").args(["run", "--extra", "dev", "python", "-c",
            "import sys; from mesh.wire import cbor; from tests.dyn.x2.world import next_head,repack; b=cbor.decode(bytes.fromhex(sys.stdin.read())); w={'bundle':cbor.encode(b),'head':b['control_head'],'pointer':b['head_pointer'],'blobs':{d['cid']:d['bytes'] for d in b['dependencies']}}; print(repack(next_head(w))['bundle'].hex())"])
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(hex::encode(&node.world.as_ref().unwrap().bundle).as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        hex::decode(String::from_utf8(output.stdout).unwrap().trim()).unwrap()
    }

    #[tokio::test]
    async fn b4_6_round5_candidate_newer_pointer_starts_fetch() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let raw = round5_successor(&node);
        let bundle = decode(&raw).unwrap();
        let pointer = bundle
            .get("head_pointer")
            .unwrap()
            .bytes()
            .unwrap()
            .to_vec();
        let news = encode(&cbor::map(&[
            ("head_pointer", Value::Bytes(pointer.clone())),
            ("control_head", bundle.get("control_head").unwrap().clone()),
        ]))
        .unwrap();
        node.candidate = node.world.clone();
        let id = node
            .swarm
            .behaviour_mut()
            .head_rr
            .send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        node.on_rr(
            Rr::Head,
            peer,
            request_response::Message::Response {
                request_id: id,
                response: CborBstr(news),
            },
        );
        assert!(node
            .responders
            .get(&pointer)
            .is_some_and(|peers| peers.contains(&peer)));
        assert!(node.candidate.is_none());
        assert_eq!(node.live.server, Some(peer));
        assert!(node.live.wait_peer.is_some());
        assert!(node.swarm.behaviour().dial_guard.head_candidate.is_none());
        assert!(node
            .swarm
            .behaviour()
            .dial_guard
            .world
            .as_ref()
            .unwrap()
            .validated
            .is_some());
    }

    #[tokio::test]
    async fn completed_diverse_head_round_retires_redundant_requests_before_read_refresh() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        node.cfg.role = Role::Participant;
        let before = node.world.as_ref().unwrap().head.clone();
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let server = node.local;
        node.warmed_received_bundle_from(
            raw.clone(), BTreeSet::from([node.local_bytes.clone()]),
            Some(server), node.peer_env.clone(), true,
        );
        // One genuine server cannot retire the round or adopt the candidate.
        assert!(node.candidate.as_ref().unwrap().validated.is_none());
        assert_eq!(node.world.as_ref().unwrap().head, before);
        assert!(!node.head_sessions.is_empty());
        let requests = node.head_sessions.clone();
        let due = Instant::now() + Duration::from_secs(10);
        node.refresh_at = due;
        node.cmd(Cmd::RefreshHead);
        assert_eq!(node.refresh_at, due);
        let deadline = node.deadline;
        let other = *node.head_sessions.values().next().unwrap();
        let served = BTreeSet::from([node.local_bytes.clone(), other.to_bytes()]);
        node.warmed_received_bundle_from(raw, served, Some(other), None, false);
        let accepted = node.world.as_ref().unwrap();
        assert!(accepted.validated.is_some());
        assert_ne!(accepted.head, before);
        assert_eq!(accepted.served_by.len(), 2);
        assert!(node.candidate.is_none());
        assert!(node.head_sessions.is_empty());
        assert_eq!(node.completed_head_sessions, requests);
        let floor = node.floor.clone();
        // The old transport deadline and accepted floor are untouched. A
        // subsequent current-head read can schedule a NEW authenticated fetch
        // instead of waiting for redundant replies from the completed round.
        assert_eq!(node.deadline, deadline);
        node.cmd(Cmd::RefreshHead);
        assert!(node.refresh_at < due);
        assert_eq!(node.floor, floor);
        assert_eq!(node.deadline, deadline);
        // A late authenticated reply still follows the ordinary head-news
        // validator; retirement changes scheduling, never evidence handling.
        let (&id, &peer) = requests.iter().next().unwrap();
        let response = node.serve_head();
        node.on_rr(Rr::Head, peer, request_response::Message::Response {
            request_id: id, response: CborBstr(response),
        });
        assert!(!node.completed_head_sessions.contains_key(&id));
        assert_eq!(node.floor, floor);
    }

    #[tokio::test]
    async fn completed_head_round_late_reply_keeps_signature_and_conflict_checks() {
        for tampered in [false, true] {
            let volume = TestVolume::new();
            let mut node = authority_node_with_operators(&volume.0, 2);
            let peer = node.routed[0];
            let world = node.world.as_ref().unwrap();
            let adopted = cid(&world.head);
            let mut pointer = open_body(&world.pointer).unwrap();
            let conflict_cid = cid(b"authenticated late conflicting head");
            put_map(&mut pointer, "head_cid", Value::Bytes(conflict_cid.clone())).unwrap();
            let mut conflict = sign("head-pointer", &pointer, &[91; 32]).unwrap();
            if tampered {
                let mut env = decode(&conflict).unwrap();
                let mut sig = env.get("sig").unwrap().bytes().unwrap().to_vec();
                sig[0] ^= 1;
                put_map(&mut env, "sig", Value::Bytes(sig)).unwrap();
                conflict = encode(&env).unwrap();
            }
            let response = encode(&cbor::map(&[("head_pointer",Value::Bytes(conflict))])).unwrap();
            let id = node.swarm.behaviour_mut().head_rr.send_request(&peer, CborBstr(Vec::new()));
            node.completed_head_sessions.insert(id, peer);
            node.on_rr(Rr::Head, peer, request_response::Message::Response {
                request_id: id, response: CborBstr(response),
            });
            assert!(!node.completed_head_sessions.contains_key(&id));
            assert_eq!(node.evidence.disqualified(&adopted), !tampered);
            assert_eq!(node.evidence.disqualified(&conflict_cid), !tampered);
            assert_eq!(node.head_quarantine, !tampered);
            assert_eq!(cid(&node.world.as_ref().unwrap().head), adopted);
        }
    }

    #[tokio::test]
    async fn validated_head_announcements_retain_one_wakeup_while_the_original_fetch_is_busy() {
        // Relay followers can already be serving B4.5 when their signed
        // successor arrives on gossip or Kademlia. Direct news is trainer-only.
        for (role, source) in [(Role::Participant, 0), (Role::Participant, 1),
            (Role::Participant, 2), (Role::Relay, 0), (Role::Relay, 1)] {
            let volume = TestVolume::new();
            let mut node = authority_node(&volume.0);
            node.cfg.role = role;
            let floor = node.floor.clone();
            let deadline = node.deadline;
            let head = node.world.as_ref().unwrap().head.clone();
            let run = node.world.as_ref().unwrap().run_id.clone();
            let raw = round5_successor(&node);
            let bundle = decode(&raw).unwrap();
            let pointer = bundle.get("head_pointer").unwrap().bytes().unwrap().to_vec();
            let key = format!("/parallax/v1/head/{run}");
            assert!(matches!(node.judge(&key, &pointer, None), Verdict::Accept | Verdict::Replace));
            let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
            let topic = gossipsub::IdentTopic::new(format!("/parallax/{run}/heads"));
            assert!(node.judge_gossip(topic.hash().as_str(), &pointer, &peer.to_bytes()).forward());
            let id = node.swarm.behaviour_mut().head_rr.send_request(&peer, CborBstr(Vec::new()));
            node.head_sessions.insert(id, peer);
            let due = Instant::now() + Duration::from_secs(10);
            node.refresh_at = due;
            let mut invalid = decode(&pointer).unwrap();
            let mut signature = invalid.get("sig").unwrap().bytes().unwrap().to_vec();
            signature[0] ^= 1;
            put_map(&mut invalid, "sig", Value::Bytes(signature)).unwrap();
            node.observe_direct_head_announcement(&peer, &encode(&invalid).unwrap());
            let unknown = identity::Keypair::generate_ed25519().public().to_peer_id();
            node.observe_direct_head_announcement(&unknown, &pointer);
            node.observe_direct_head_announcement(&peer, &node.world.as_ref().unwrap().pointer.clone());
            assert!(!node.head_refresh_pending);
            assert_eq!(node.refresh_at, due);
            for n in 0..3 {
                if source == 1 {
                    node.handle_gossip(peer, gossipsub::MessageId::from(vec![n]), gossipsub::Message {
                        source: Some(peer), data: pointer.clone(), sequence_number: Some(n as u64),
                        topic: topic.hash(),
                    });
                } else if source == 0 {
                    node.on_record(&kad::RecordKey::new(&key), &pointer, None, false);
                } else {
                    node.observe_direct_head_announcement(&peer, &pointer);
                }
                assert!(node.head_refresh_pending, "validated successor wake was lost while busy");
                node.schedule_head_refresh();
                assert_eq!(node.refresh_at, due);
                assert_eq!(node.head_sessions.get(&id), Some(&peer));
                assert_eq!(node.deadline, deadline);
                assert_eq!(node.floor, floor);
            }
            node.head_sessions.remove(&id);
            node.schedule_head_refresh();
            assert!(!node.head_refresh_pending);
            assert!(node.refresh_at < due);
            let scheduled = node.refresh_at;
            node.schedule_head_refresh();
            assert_eq!(node.refresh_at, scheduled);
            assert_eq!(node.deadline, deadline);
            assert_eq!(node.floor, floor);
            assert_eq!(node.world.as_ref().unwrap().head, head);
            assert!(node.candidate.is_none());
        }
    }

    #[tokio::test]
    async fn periodic_head_poll_retains_one_wakeup_when_original_fetch_is_busy() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.cfg.role = Role::Participant;
        let floor = node.floor.clone();
        let deadline = node.deadline;
        let head = node.world.as_ref().unwrap().head.clone();
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let request = node.swarm.behaviour_mut().head_rr.send_request(&peer, CborBstr(Vec::new()));
        node.live.wait_peer = Some(request);
        for _ in 0..3 {
            node.periodic_refresh();
            let due = node.refresh_at;
            assert!(node.head_refresh_pending, "periodic poll was discarded while busy");
            node.schedule_head_refresh();
            assert_eq!(node.refresh_at, due);
            assert_eq!(node.live.wait_peer, Some(request));
            assert_eq!(node.deadline, deadline);
            assert_eq!(node.floor, floor);
        }
        node.live.wait_peer = None;
        let due = node.refresh_at;
        node.schedule_head_refresh();
        assert!(!node.head_refresh_pending);
        assert!(node.refresh_at < due);
        assert_eq!(node.deadline, deadline);
        assert_eq!(node.floor, floor);
        assert_eq!(node.world.as_ref().unwrap().head, head);
    }

    #[tokio::test]
    async fn head_read_refresh_retains_one_wakeup_until_original_fetch_finishes() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.cfg.role = Role::Participant;
        let floor = node.floor.clone();
        let deadline = node.deadline;
        let head = node.world.as_ref().unwrap().head.clone();
        let due = Instant::now() + Duration::from_secs(10);
        node.refresh_at = due;
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let id = node.swarm.behaviour_mut().head_rr.send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        for _ in 0..3 {
            node.cmd(Cmd::RefreshHead);
            node.schedule_head_refresh();
            assert!(node.head_refresh_pending);
            assert_eq!(node.refresh_at, due);
            assert_eq!(node.head_sessions.get(&id), Some(&peer));
            assert_eq!(node.deadline, deadline);
        }
        // The event loop consumes the coalesced wake only after the original
        // request is finished. Scheduling itself supplies no accepted input.
        node.head_sessions.remove(&id);
        node.schedule_head_refresh();
        assert!(!node.head_refresh_pending);
        assert!(node.refresh_at < due);
        let scheduled = node.refresh_at;
        node.schedule_head_refresh();
        assert_eq!(node.refresh_at, scheduled);
        assert_eq!(node.floor, floor);
        assert_eq!(node.deadline, deadline);
        assert_eq!(node.world.as_ref().unwrap().head, head);
        assert!(node.candidate.is_none());
    }

    #[tokio::test]
    async fn head_read_refresh_preserves_original_floor_and_inflight_fetch() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let floor = node.floor.clone();
        let deadline = node.deadline;
        let head = node.world.as_ref().unwrap().head.clone();
        let due = Instant::now() + Duration::from_secs(10);
        node.refresh_at = due;
        // A relay's API observes its elected local publisher; it must not
        // start a competing discovery fetch while publishing that same head.
        node.cmd(Cmd::RefreshHead);
        assert_eq!(node.refresh_at, due);
        node.cfg.role = Role::Participant;
        node.cmd(Cmd::RefreshHead);
        assert!(node.refresh_at < due);
        assert_eq!(node.floor, floor);
        assert_eq!(node.deadline, deadline);
        assert_eq!(node.world.as_ref().unwrap().head, head);
        assert!(node.candidate.is_none());
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let id = node.swarm.behaviour_mut().head_rr.send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        node.refresh_at = due;
        node.cmd(Cmd::RefreshHead);
        assert_eq!(node.refresh_at, due);
        assert_eq!(node.head_sessions.get(&id), Some(&peer));
        assert_eq!(node.deadline, deadline);
        node.head_sessions.clear();
        node.phase = Phase::Contact;
        node.cmd(Cmd::RefreshHead);
        assert_eq!(node.refresh_at, due);
    }

    #[tokio::test]
    async fn b4_5_round5_contact_candidate_newer_pointer_starts_fetch() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let raw = round5_successor(&node);
        let bundle = decode(&raw).unwrap();
        let pointer = bundle
            .get("head_pointer")
            .unwrap()
            .bytes()
            .unwrap()
            .to_vec();
        let news = encode(&cbor::map(&[
            ("head_pointer", Value::Bytes(pointer.clone())),
            ("control_head", bundle.get("control_head").unwrap().clone()),
        ]))
        .unwrap();
        node.candidate = node.world.clone();
        node.world = None;
        node.phase = Phase::Contact;
        let id = node
            .swarm
            .behaviour_mut()
            .head_rr
            .send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        node.on_rr(
            Rr::Head,
            peer,
            request_response::Message::Response {
                request_id: id,
                response: CborBstr(news),
            },
        );
        assert!(node
            .responders
            .get(&pointer)
            .is_some_and(|peers| peers.contains(&peer)));
        assert!(node.candidate.is_none());
        assert_eq!(node.live.server, Some(peer));
        assert!(node.live.wait_peer.is_some());
        assert!(node.swarm.behaviour().dial_guard.head_candidate.is_none());
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
    }

    #[tokio::test]
    async fn b4_6_round5_candidate_sessions_preserve_live_fetch_context() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let candidate = adopt_bundle(
            AdoptionInput::Wire(&raw),
            &node.root,
            now_ms(),
            &node.capacity,
            &BTreeSet::from([peer.to_bytes()]),
            node.floor.as_ref(),
            &mut node.evidence,
            &mut node.evidence_log,
            &volume.0,
            &verified_peerstore(&volume.0),
            node.previous.as_ref(),
            &peer.to_bytes(),
            None,
        )
        .unwrap();
        assert!(candidate.validated.is_none());
        node.candidate = Some(candidate);
        node.live.server = Some(node.local);
        node.live.fetched_peer = Some(vec![42]);
        let wait = node
            .swarm
            .behaviour_mut()
            .blob_rr
            .send_request(&node.local, CborBstr(vec![1]));
        node.live.wait_blob = HashMap::from([(wait, vec![1])]);
        let response = node.serve_head();
        let id = node
            .swarm
            .behaviour_mut()
            .head_rr
            .send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        node.on_rr(
            Rr::Head,
            peer,
            request_response::Message::Response {
                request_id: id,
                response: CborBstr(response),
            },
        );
        assert_eq!(node.live.server, Some(node.local));
        assert_eq!(node.live.fetched_peer, Some(vec![42]));
        // A second recheck waits behind the first schema worker and still
        // carries only its own authenticated server through the queue.
        let raw = node.candidate.as_ref().unwrap().bundle.to_vec();
        let served = node.candidate.as_ref().unwrap().served_by.clone();
        node.validate_received_bundle_from(raw.clone(), served, Some(peer), None, false);
        assert_eq!(node.pending_warm.len(), 1);
        // Force an under-diversity result so warming does not finish adoption.
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert!(node.schema_job.is_some());
        assert_eq!(node.live.server, Some(node.local));
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert_eq!(node.live.server, Some(node.local));
        assert_eq!(node.live.fetched_peer, Some(vec![42]));
        assert_eq!(node.live.wait_blob, HashMap::from([(wait, vec![1])]));
        assert!(node.candidate.is_some());
        // Even a recheck from the active server itself cannot fail that fetch.
        node.finish_warm(Ok((
            WarmAction::Received(raw, BTreeSet::new(), Some(node.local), None, false),
            Err(St::RECORD_REJECTED),
        )));
        assert_eq!(node.live.server, Some(node.local));
        assert_eq!(node.live.fetched_peer, Some(vec![42]));
        assert_eq!(node.live.wait_blob, HashMap::from([(wait, vec![1])]));
    }

    #[tokio::test]
    async fn b4_6_round5_superseded_candidate_worker_cannot_restore_old_head() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let raw = node.world.as_ref().unwrap().bundle.to_vec();
        node.candidate = node.world.clone();
        node.clear_candidate();
        let newer = round5_successor(&node);
        let pointer = decode(&newer)
            .unwrap()
            .get("head_pointer")
            .unwrap()
            .bytes()
            .unwrap()
            .to_vec();
        node.responders
            .insert(pointer.clone(), BTreeSet::from([peer]));
        node.finish_warm(Ok((
            WarmAction::Received(
                raw,
                BTreeSet::from([peer.to_bytes()]),
                Some(peer),
                None,
                false,
            ),
            Ok(()),
        )));
        assert!(node.candidate.is_none());
        assert!(node
            .responders
            .get(&pointer)
            .is_some_and(|peers| peers.contains(&peer)));
        assert_eq!(node.live.fetching_pointer, Some(pointer));
        assert!(node.live.wait_peer.is_some());
    }

    #[tokio::test]
    async fn b4_5_round5_all_failed_responders_are_retried() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let pointer = node.world.as_ref().unwrap().pointer.clone();
        let peer = node.local;
        node.responders
            .insert(pointer.clone(), BTreeSet::from([peer]));
        node.failed_responders.insert((pointer.clone(), peer));
        node.start_live_fetch();
        assert!(node.live.wait_peer.is_none());
        let (at, delay) = node.failed_retry.get_mut(&(pointer.clone(), peer)).unwrap();
        assert_eq!(*delay, Duration::from_secs(2));
        *at = Instant::now();
        node.start_live_fetch();
        assert_eq!(node.live.fetching_pointer, Some(pointer));
        assert_eq!(node.live.server, Some(peer));
        assert!(node.live.wait_peer.is_some());
    }

    include!("../../tests/dyn/x2/round6.rs");

    #[tokio::test]
    async fn b4_6_round5_candidate_refresh_includes_previously_serving_peers() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        node.candidate = node.world.clone();
        assert!(node
            .candidate
            .as_ref()
            .unwrap()
            .served_by
            .contains(&peer.to_bytes()));
        node.refresh();
        assert!(node.head_sessions.values().any(|p| *p == peer));
    }

    #[tokio::test]
    async fn b4_6_round5_expired_candidate_is_cleared() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let mut candidate = node.world.clone().unwrap();
        let mut body = open_body(&candidate.head).unwrap();
        put_map(&mut body, "time_unix_ms", Value::Uint(now_ms() - 65_001)).unwrap();
        candidate.head = sign("control-head", &body, &[91; 32]).unwrap();
        node.candidate = Some(candidate);
        node.refresh();
        assert!(node.candidate.is_none());
    }

    #[tokio::test]
    async fn closure_blob_fetch_uses_three_original_slots_and_waits_for_every_verified_body() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = node.local;
        let raw = round5_successor(&node);
        let mut bundle = decode(&raw).unwrap();
        let mut omitted = BTreeMap::new();
        if let Value::Map(map) = &mut bundle {
            if let Some(Value::Array(deps)) = map.get_mut("dependencies") {
                for dep in deps.iter_mut().take(5) {
                    let c = dep.get("cid").unwrap().bytes().unwrap().to_vec();
                    let body = dep.get("bytes").unwrap().bytes().unwrap().to_vec();
                    assert_eq!(cid(&body), c);
                    omitted.insert(c, body);
                    if let Value::Map(map) = dep { map.remove("bytes"); }
                }
            }
        }
        assert_eq!(omitted.len(), 5);
        let floor = node.floor.clone();
        let head = node.world.as_ref().unwrap().head.clone();
        let deadline = node.deadline;
        node.live.server = Some(peer);
        node.live.pending_bundle = Some(bundle);
        node.live.blob_rest = omitted.keys().cloned().collect();
        node.live.fetch_bytes = raw.len();
        node.fetch_next_blob();
        assert_eq!(node.live.wait_blob.iter().count(), 3, "closure fetch unnecessarily serialized original blobs");
        assert_eq!(node.live.blob_rest.len(), 2);
        let held = node.live.wait_blob.iter().next().map(|(id,c)| (*id,c.clone())).unwrap();
        for _ in 0..4 {
            let (id,c) = node.live.wait_blob.iter().map(|(id,c)| (*id,c.clone()))
                .find(|(id,_)| *id != held.0).unwrap();
            node.on_rr(Rr::Blob, peer, request_response::Message::Response {
                request_id: id, response: CborBstr(omitted[&c].clone()),
            });
            assert!(node.live.wait_blob.iter().count()<=3);
            assert_eq!(node.deadline, deadline);
            assert_eq!(node.floor, floor);
            assert_eq!(node.world.as_ref().unwrap().head, head);
            assert!(node.schema_job.is_none(), "partial original closure reached validation/adoption");
        }
        assert_eq!(node.live.wait_blob.iter().count(), 1);
        assert!(node.live.blob_rest.is_empty());
        let foreign = identity::Keypair::generate_ed25519().public().to_peer_id();
        node.on_rr(Rr::Blob, foreign, request_response::Message::Response {
            request_id: held.0, response: CborBstr(omitted[&held.1].clone()),
        });
        assert_eq!(node.live.wait_blob.iter().count(), 1);
        assert!(node.schema_job.is_none());
        node.on_rr(Rr::Blob, peer, request_response::Message::Response {
            request_id: held.0, response: CborBstr(omitted[&held.1].clone()),
        });
        assert!(node.live.wait_blob.iter().next().is_none());
        assert_eq!(node.floor, floor);
        assert_eq!(node.deadline, deadline);
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert_eq!(node.world.as_ref().unwrap().head, decode(&raw).unwrap().get("control_head").unwrap().bytes().unwrap());
        assert_ne!(node.floor, floor);
    }

    #[tokio::test]
    async fn closure_blob_fetch_keeps_hash_length_budget_deadline_and_failure_guards() {
        for fault in ["hash", "length", "budget", "deadline", "warm-deadline", "transport"] {
            let volume = TestVolume::new();
            let mut node = authority_node(&volume.0);
            let peer = node.local;
            let raw = round5_successor(&node);
            let mut bundle = decode(&raw).unwrap();
            let (c, mut body) = {
                let dep = bundle.get("dependencies").unwrap().array().unwrap().first().unwrap();
                (dep.get("cid").unwrap().bytes().unwrap().to_vec(), dep.get("bytes").unwrap().bytes().unwrap().to_vec())
            };
            if let Value::Map(map) = &mut bundle {
                if let Some(Value::Array(deps)) = map.get_mut("dependencies") {
                    let dep = deps.first_mut().unwrap();
                    if let Value::Map(map) = dep {
                        map.remove("bytes");
                        if fault == "length" { map.insert("byte_len".into(), Value::Uint(body.len() as u64+1)); }
                    }
                }
            }
            let floor = node.floor.clone();
            let head = node.world.as_ref().unwrap().head.clone();
            node.live.server = Some(peer);
            node.live.pending_bundle = Some(bundle);
            node.live.blob_rest = vec![c];
            node.live.fetch_bytes = raw.len();
            node.fetch_next_blob();
            let (id,_) = node.live.wait_blob.iter().map(|(id,c)| (*id,c.clone())).next().unwrap();
            if fault == "hash" { body.push(0); }
            if fault == "budget" { node.live.fetch_bytes = BUNDLE_CAP * (FETCH_CAP+1); }
            if fault == "deadline" { node.deadline = Instant::now(); }
            let deadline = node.deadline;
            if fault == "transport" {
                node.on_event(SwarmEvent::Behaviour(PxEvent::BlobRr(request_response::Event::OutboundFailure {
                    peer, connection_id: libp2p::swarm::ConnectionId::new_unchecked(999),
                    request_id: id, error: request_response::OutboundFailure::Timeout,
                })));
            } else {
                node.on_rr(Rr::Blob, peer, request_response::Message::Response {
                    request_id: id, response: CborBstr(body),
                });
            }
            if fault == "warm-deadline" {
                node.deadline = Instant::now();
                let output = node.schema_job.take().unwrap().await;
                node.finish_warm(output);
                assert!(node.deadline <= Instant::now());
            } else {
                assert_eq!(node.deadline, deadline);
            }
            assert!(node.live.wait_blob.is_empty());
            assert!(node.live.pending_bundle.is_none());
            assert!(node.schema_job.is_none());
            assert_eq!(node.floor, floor, "bad original closure reached the floor: {fault}");
            assert_eq!(node.world.as_ref().unwrap().head, head);
        }
    }

    #[tokio::test]
    async fn b4_5_round4_rotated_server_late_blob_does_not_clear_current_fetch() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = node.local;
        let old = node
            .swarm
            .behaviour_mut()
            .blob_rr
            .send_request(&peer, CborBstr(vec![1]));
        let current = node
            .swarm
            .behaviour_mut()
            .blob_rr
            .send_request(&peer, CborBstr(vec![2]));
        node.live.server = Some(peer);
        node.live.wait_blob = HashMap::from([(current, vec![2])]);
        node.on_rr(
            Rr::Blob,
            peer,
            request_response::Message::Response {
                request_id: old,
                response: CborBstr(vec![1]),
            },
        );
        assert_eq!(node.live.wait_blob, HashMap::from([(current, vec![2])]));
    }

    #[tokio::test]
    async fn b4_3_round4_session_failure_preserves_checked_candidate() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.candidate = node.world.clone();
        let head = node.candidate.as_ref().unwrap().head.clone();
        node.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "provenance session"));
        assert_eq!(node.candidate.as_ref().unwrap().head, head);
        // Revalidation can also fail in the server's handshake checks; those
        // checks are session checks, not failures of the held candidate itself.
        node.live.server = Some(PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[99; 32]))).unwrap());
        let raw = node.candidate.as_ref().unwrap().bundle.to_vec();
        node.warmed_received_bundle(raw.clone(), BTreeSet::new());
        assert_eq!(node.candidate.as_ref().unwrap().head, head);
        // Failure of the candidate's own schema validation does discard it.
        node.finish_warm(Ok((
            WarmAction::Received(raw, BTreeSet::new(), node.live.server, None, true),
            Err(St::RECORD_REJECTED),
        )));
        assert!(node.candidate.is_none());
    }

    #[tokio::test]
    async fn b4_3_round4_excluded_candidate_responder_is_ignored() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let mut candidate = node.world.clone().unwrap();
        candidate.peer_records.remove(&peer.to_bytes());
        candidate.served_by.remove(&peer.to_bytes());
        let response = node.serve_head();
        node.candidate = Some(candidate);
        let topic = gossipsub::IdentTopic::new(format!(
            "/parallax/{}/heads",
            node.world.as_ref().unwrap().run_id
        ));
        node.handle_gossip(
            peer,
            gossipsub::MessageId::from(vec![42]),
            gossipsub::Message {
                source: Some(peer),
                data: node.candidate.as_ref().unwrap().pointer.clone(),
                sequence_number: Some(42),
                topic: topic.hash(),
            },
        );
        assert!(node.head_sessions.is_empty());
        let id = node
            .swarm
            .behaviour_mut()
            .head_rr
            .send_request(&peer, CborBstr(Vec::new()));
        node.head_sessions.insert(id, peer);
        node.on_rr(
            Rr::Head,
            peer,
            request_response::Message::Response {
                request_id: id,
                response: CborBstr(response),
            },
        );
        assert!(!node
            .candidate
            .as_ref()
            .unwrap()
            .served_by
            .contains(&peer.to_bytes()));
        assert!(node.schema_job.is_none());
    }

    #[tokio::test]
    async fn b4_5_round4_received_bundle_waits_for_schema_worker() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let raw = node.world.as_ref().unwrap().bundle.to_vec();
        let served = node.world.as_ref().unwrap().served_by.clone();
        let first = raw.clone();
        let first_served = served.clone();
        node.live.server = Some(node.local);
        let server = node.live.server;
        node.schema_job = Some(tokio::task::spawn_blocking(move || {
            (
                WarmAction::Received(first, first_served, server, None, true),
                Ok(()),
            )
        }));
        node.validate_received_bundle(raw.clone(), served);
        assert_eq!(node.pending_warm.len(), 1);
        assert_eq!(node.pending_warm.front().unwrap().0, raw);
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert!(node.pending_warm.is_empty());
        assert!(node.schema_job.is_some());
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert!(node.schema_job.is_none());
        assert!(node.world.as_ref().unwrap().validated.is_some());
    }

    #[tokio::test]
    async fn b4_3_round4_evil_first_responder_rotates_within_same_deadline() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        // Use the same complete signed successor fixture as the loopback tests.
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("uv").args(["run", "--extra", "dev", "python", "-c",
            "import sys; from mesh.wire import cbor; from tests.dyn.x2.world import next_head,repack; b=cbor.decode(bytes.fromhex(sys.stdin.read())); w={'bundle':cbor.encode(b),'head':b['control_head'],'pointer':b['head_pointer'],'blobs':{d['cid']:d['bytes'] for d in b['dependencies']}}; print(repack(next_head(w))['bundle'].hex())"])
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(hex::encode(&node.world.as_ref().unwrap().bundle).as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        let raw = hex::decode(String::from_utf8(output.stdout).unwrap().trim()).unwrap();
        let bundle = decode(&raw).unwrap();
        let bad = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let good = node.local;
        let pointer = bundle
            .get("head_pointer")
            .unwrap()
            .bytes()
            .unwrap()
            .to_vec();
        let head = bundle
            .get("control_head")
            .unwrap()
            .bytes()
            .unwrap()
            .to_vec();
        let news = encode(&cbor::map(&[
            ("head_pointer", Value::Bytes(pointer.clone())),
            ("control_head", Value::Bytes(head)),
        ]))
        .unwrap();
        let deadline = node.deadline;
        // Force the evil response first, then deliver the healthy responder
        // while its fetch is outstanding: both must be collected.
        for peer in [bad, good] {
            let id = node
                .swarm
                .behaviour_mut()
                .head_rr
                .send_request(&peer, CborBstr(Vec::new()));
            node.head_sessions.insert(id, peer);
            node.on_rr(
                Rr::Head,
                peer,
                request_response::Message::Response {
                    request_id: id,
                    response: CborBstr(news.clone()),
                },
            );
        }
        assert_eq!(node.live.server, Some(bad));
        assert_eq!(node.responders[&pointer].len(), 2);
        let mut evil = bundle;
        put_map(&mut evil, "cert_chains", Value::Array(Vec::new())).unwrap();
        node.on_bundle_response(encode(&evil).unwrap());
        assert_eq!(node.live.server, Some(good));
        assert!(node.live.wait_peer.is_some());
        assert_eq!(node.deadline, deadline);
        assert!(node.failed_responders.contains(&(pointer.clone(), bad)));
        // The same failed peer cannot win the next refresh for this pointer.
        node.live.wait_peer = None;
        node.start_live_fetch();
        assert_eq!(node.live.server, Some(good));
        // Complete the healthy fetch and its candidate's matching head session.
        node.live.wait_peer = None;
        node.live.fetched_peer = node
            .world
            .as_ref()
            .unwrap()
            .peer_records
            .get(&good.to_bytes())
            .cloned();
        node.on_bundle_response(raw);
        let output = node.schema_job.take().unwrap().await;
        node.finish_warm(output);
        assert!(node.candidate.is_none());
        assert_eq!(node.world.as_ref().unwrap().floor.seq, 2);
        assert!(node
            .world
            .as_ref()
            .unwrap()
            .served_by
            .contains(&good.to_bytes()));
        assert!(Instant::now() < deadline);
    }

    #[tokio::test]
    async fn b4_2_peer_put_get_share_durable_sequence_authority_after_restart() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let hs = peer_id(&pubkey_of_seed(&[2; 32]));
        let pid = PeerId::from_bytes(&hs).unwrap();
        let key = format!("/parallax/peer/{pid}");
        let original = node.world.as_ref().unwrap().peer_records[&hs].clone();
        let mut body = open_body(&original).unwrap();
        for (seq, write) in [(2, true), (3, false)] {
            put_map(&mut body, "seq", seq.into()).unwrap();
            let env = sign("peer-record", &body, &[2; 32]).unwrap();
            node.on_record(&kad::RecordKey::new(&key), &env, None, write);
            assert_eq!(verified_peerstore(&volume.0)[&hs], env);
            assert_eq!(
                node.judge(&key, &original, None).status(),
                St::SEQ_REGRESSION
            );
        }
        drop(node);
        let node = authority_node(&volume.0);
        assert_eq!(
            open_body(&verified_peerstore(&volume.0)[&hs])
                .unwrap()
                .get("seq")
                .unwrap()
                .uint()
                .unwrap(),
            3
        );
        assert_eq!(
            node.judge(&key, &original, None).status(),
            St::SEQ_REGRESSION
        );
        put_map(&mut body, "load_ppm", 1.into()).unwrap();
        let fork = sign("peer-record", &body, &[2; 32]).unwrap();
        assert_eq!(node.judge(&key, &fork, None).status(), St::PAYLOAD_FORK);
    }
    #[tokio::test]
    async fn b4_3_current_revocations_gate_cached_and_behaviour_generated_dials() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        assert!(node
            .swarm
            .behaviour()
            .dial_guard
            .authorized(Some(peer), &[])
            .is_ok());
        let world = node.world.as_mut().unwrap();
        let mut crl = open_body(&world.crl).unwrap();
        put_map(
            &mut crl,
            "revoked",
            Value::Array(vec![cbor::map(&[
                (
                    "issuer_kid",
                    Value::Bytes(cbor::kid(&pubkey_of_seed(&[80; 32]))),
                ),
                ("serial", 2.into()),
                ("revoked_unix_ms", now_ms().into()),
            ])]),
        )
        .unwrap();
        world.crl = sign("crl", &crl, &[91; 32]).unwrap();
        node.swarm.behaviour_mut().dial_guard.world = Some(world.clone());
        assert!(node
            .swarm
            .behaviour()
            .dial_guard
            .authorized(Some(peer), &[])
            .is_err());
    }
    #[tokio::test]
    async fn b4_3_failed_candidate_sessions_restore_only_accepted_dial_authority() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let accepted = node.world.as_ref().unwrap().head.clone();
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let mut candidate = node.world.clone().unwrap();
        candidate.control_cert[20] ^= 1;
        node.candidate = Some(candidate.clone());
        node.swarm.behaviour_mut().dial_guard.head_candidate =
            Some((candidate, BTreeSet::from([peer.to_bytes()])));
        assert!(node
            .swarm
            .behaviour()
            .dial_guard
            .authorized(Some(peer), &[])
            .is_err());
        node.fetch_failed(ferr(St::RECORD_REJECTED, "candidate"));
        assert!(node.swarm.behaviour().dial_guard.head_candidate.is_none());
        assert_eq!(
            node.swarm
                .behaviour()
                .dial_guard
                .world
                .as_ref()
                .unwrap()
                .head,
            accepted
        );
        assert!(node
            .swarm
            .behaviour()
            .dial_guard
            .authorized(Some(peer), &[])
            .is_ok());
        node.world.as_mut().unwrap().validated = None;
        node.swarm.behaviour_mut().dial_guard.world = None;
        node.fetch_failed(ferr(St::RETRY_UNAVAILABLE, "initial candidate session"));
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
    }
    #[tokio::test]
    async fn b4_5_peer_publication_trust_failure_does_not_sign_or_persist() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let body = encode(&open_body(node.peer_env.as_ref().unwrap()).unwrap()).unwrap();
        let before = node.peer_env.clone();
        let seq = node.seq;
        node.world.as_mut().unwrap().control_cert[20] ^= 1;
        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body, reply: tx });
        assert_eq!(rx.await.unwrap().code, St::BAD_CANONICAL as u32);
        assert_eq!(node.seq, seq);
        assert_eq!(node.peer_env, before);
        assert!(!volume.0.join("peer.seq").exists());
        assert!(!volume.0.join("peer-record.cbor").exists());
    }

    #[tokio::test]
    async fn relayfix_unadopted_renewal_updates_served_peer_and_bootstrap() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let validated = node.world.as_mut().unwrap().validated.take();
        node.swarm.behaviour_mut().dial_guard.world = None;
        let mut body = open_body(node.peer_env.as_ref().unwrap()).unwrap();
        let t = now_ms() - 605_001;
        put_map(&mut body, "time_unix_ms", t.into()).unwrap();
        put_map(&mut body, "expiry_unix_ms", (t + 600_000).into()).unwrap();
        let expired = sign("peer-record", &body, &node.seed).unwrap();
        node.peer_env = Some(expired.clone());
        let w = node.world.as_mut().unwrap();
        w.peer_records.insert(node.local_bytes.clone(), expired.clone());
        regenerate_bundle(w).unwrap();
        node.candidate = node.world.clone();
        assert_eq!(node.serve_peer(), expired);

        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        assert_eq!(rx.await.unwrap().code, St::OK as u32);
        let renewed = node.serve_peer();
        assert_eq!(open_body(&renewed).unwrap().get("seq").unwrap().uint().unwrap(), 2);
        assert_eq!(node.seq, 2);
        assert_eq!(std::fs::read(volume.0.join("peer-record.cbor")).unwrap(), renewed);
        assert_eq!(std::fs::read_to_string(volume.0.join("peer.seq")).unwrap(), "2");
        for w in [node.world.as_ref().unwrap(), node.candidate.as_ref().unwrap()] {
            assert_eq!(w.peer_records[&node.local_bytes], renewed);
            assert!(decode(&w.bundle).unwrap().get("peer_records").unwrap().array().unwrap()
                .iter().any(|v| v.bytes().ok() == Some(renewed.as_slice())));
        }
        assert_eq!(std::fs::read(volume.0.join("world.cbor")).unwrap(), node.serve_bundle());
        let w = node.serving_world().unwrap();
        let trust = build_trust(w, &node.root, now_ms()).unwrap();
        let pv = peer_validation(&node.local_bytes, &trust, now_ms(), &node.capacity, &w.package, w);
        assert_eq!(validate_record(&expired, &pv).unwrap_err(), St::SEQ_REGRESSION);
        validate_record(&renewed, &pv).unwrap();
        let served = node.serve_bundle();
        warm_bundle(&served, &node.root, &volume.0).unwrap();
        adopt_bundle(AdoptionInput::Wire(&served), &node.root, now_ms(), &node.capacity, &BTreeSet::new(),
            None, &mut EquivocationTracker::default(), &mut Vec::new(), &volume.0,
            &verified_peerstore(&volume.0), None, &node.local_bytes, Some(&renewed)).unwrap();
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
        assert!(!node.shared.lock().unwrap().adopted);

        // Even an in-flight candidate containing the old record cannot serve it.
        let pending = node.candidate.as_mut().unwrap();
        pending.peer_records.insert(node.local_bytes.clone(), expired);
        regenerate_bundle(pending).unwrap();
        assert_eq!(node.serve_peer(), renewed);
        assert_eq!(node.serve_bundle(), served);

        // Adoption does not switch sequence authorities or suppress renewal.
        node.world.as_mut().unwrap().validated = validated;
        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        assert_eq!(rx.await.unwrap().code, St::OK as u32);
        assert_eq!(node.seq, 3);
        assert!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().validated.is_some());
        assert_eq!(node.serve_peer(), node.peer_env.clone().unwrap());

        // A newer record supplied with certificate/head renewal wins over
        // the older persisted envelope and reserves its sequence for signing.
        put_map(&mut body, "seq", 4.into()).unwrap();
        let t = now_ms();
        put_map(&mut body, "time_unix_ms", t.into()).unwrap();
        put_map(&mut body, "expiry_unix_ms", (t + 600_000).into()).unwrap();
        let newer = sign("peer-record", &body, &node.seed).unwrap();
        let pending = node.candidate.as_mut().unwrap();
        pending.peer_records.insert(node.local_bytes.clone(), newer.clone());
        regenerate_bundle(pending).unwrap();
        assert_eq!(node.serve_peer(), newer);
        node.sync_shared();
        assert_eq!(node.shared.lock().unwrap().peer_record_hex, hex::encode(&newer));
        assert!(decode(&node.serve_bundle()).unwrap().get("peer_records").unwrap().array().unwrap()
            .iter().any(|v| v.bytes().ok() == Some(newer.as_slice())));
        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        assert_eq!(rx.await.unwrap().code, St::OK as u32);
        assert_eq!(node.seq, 5);
    }

    #[tokio::test]
    async fn received_inventory_counts_only_exact_head_and_current_serving_peers() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let original = node.world.as_ref().unwrap();
        let peers: Vec<_> = original.peer_records.keys().cloned().collect();
        assert_eq!(peers.len(), 2);
        let current = BTreeSet::from([peers[0].clone()]);
        let mut history = original.clone();
        history.served_by = BTreeSet::from([peers[1].clone(), vec![0; 32]]);
        let mut other = history.clone();
        other.head.push(0);
        let adopt = |sources| adopt_bundle(
            AdoptionInput::Received(&original.bundle, sources), &node.root, now_ms(),
            &node.capacity, &current, None, &mut EquivocationTracker::default(),
            &mut Vec::new(), &volume.0, &verified_peerstore(&volume.0), None,
            &node.local_bytes, None,
        ).unwrap();
        assert_eq!(adopt([Some(&other), None]).served_by, current);
        for sources in [[Some(&other), Some(&history)], [Some(&history), Some(&other)]] {
            let adopted = adopt(sources);
            assert_eq!(adopted.served_by, peers.iter().cloned().collect());
            assert!(adopted.validated.is_some());
        }
    }

    #[tokio::test]
    async fn adoption_moves_the_original_verified_dependency_bodies() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let raw = round5_successor(&node);
        let mut bundle = decode(&raw).unwrap();
        let originals: Vec<_> = bundle.get("dependencies").unwrap().array().unwrap().iter()
            .map(|row| {
                let bytes = row.get("bytes").unwrap().bytes().unwrap();
                (cid(bytes), bytes.as_ptr(), bytes.len())
            })
            .collect();
        assert!(!originals.is_empty());
        let blobs = take_complete_inventory(&mut bundle).unwrap();
        assert_eq!(blobs.len(), originals.len());
        for (key, address, length) in originals {
            assert_eq!(blobs[&key].len(), length);
            assert_eq!(blobs[&key].as_ptr(), address, "adoption duplicated a checked body");
        }
    }

    #[tokio::test]
    async fn successor_keeps_the_verified_body_shared_with_its_predecessor() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let previous = &node.world.as_ref().unwrap().blobs;
        let mut bundle = decode(&round5_successor(&node)).unwrap();
        let mut current = take_complete_inventory(&mut bundle).unwrap();
        let shared = current
            .keys()
            .find(|key| previous.contains_key(*key))
            .unwrap()
            .clone();
        let original = current[&shared].as_ptr();
        merge_predecessor_inventory(&mut current, previous).unwrap();
        assert_eq!(
            current[&shared].as_ptr(), original,
            "copied an overlapping predecessor body"
        );
        for (key, bytes) in previous.iter() {
            assert_eq!(current.get(key), Some(bytes));
        }
        // A later head may omit an object retained in the predecessor's inventory.
        current.remove(&shared);
        merge_predecessor_inventory(&mut current, previous).unwrap();
        assert_eq!(current[&shared], previous[&shared]);
        current.get_mut(&shared).unwrap().push(0);
        assert!(matches!(
            merge_predecessor_inventory(&mut current, previous),
            Err(e) if e.status == St::RECORD_REJECTED
        ));
    }

    #[tokio::test]
    async fn local_publication_adopts_complete_signed_inventory_from_bounded_serving_form() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut candidate = node.world.as_ref().unwrap().clone();
        let mut served = decode(&candidate.bundle).unwrap();
        let Value::Map(fields) = &mut served else { panic!("bootstrap map") };
        let Some(Value::Array(rows)) = fields.get_mut("dependencies") else { panic!("inventory") };
        let Value::Map(first) = &mut rows[0] else { panic!("dependency") };
        let id = first["cid"].bytes().unwrap().to_vec();
        first.remove("bytes");
        candidate.bundle = encode(&served).unwrap().into();
        let adopt = |input| adopt_bundle(
            input, &node.root, now_ms(), &node.capacity, &candidate.served_by,
            None, &mut EquivocationTracker::default(), &mut Vec::new(), &volume.0,
            &verified_peerstore(&volume.0), None, &node.local_bytes, None,
        );
        let mut owned = candidate.clone();
        let address = Arc::make_mut(&mut owned.blobs)[&id].as_ptr();
        let world = adopt(AdoptionInput::Publication(&owned.bundle, owned.blobs)).unwrap();
        assert_eq!(world.bundle.as_ref(), candidate.bundle.as_ref());
        assert_eq!(world.blobs, candidate.blobs);
        assert!(world.validated.is_some());
        assert_eq!(world.blobs[&id].as_ptr(), address, "copied the unpublished body's buffer");
        let mut damaged = candidate.clone();
        damaged.blobs_mut().get_mut(&id).unwrap().push(0);
        assert!(matches!(adopt(AdoptionInput::Publication(&damaged.bundle, damaged.blobs)),
            Err(e) if e.status == St::RECORD_REJECTED));
        let mut missing = candidate.clone();
        missing.blobs_mut().remove(&id);
        assert!(matches!(adopt(AdoptionInput::Publication(&missing.bundle, missing.blobs)),
            Err(e) if e.status == St::RETRY_UNAVAILABLE));
        let Value::Map(fields) = &mut served else { panic!("bootstrap map") };
        let Some(Value::Array(rows)) = fields.get_mut("dependencies") else { panic!("inventory") };
        let inline = rows.iter_mut().find(|row| {
            row.get("bytes").and_then(Value::bytes).is_ok_and(|bytes| !bytes.is_empty())
        }).unwrap();
        let Value::Map(fields) = inline else { panic!("dependency") };
        let Some(Value::Bytes(bytes)) = fields.get_mut("bytes") else { panic!("inline body") };
        bytes[0] ^= 1;
        let changed = encode(&served).unwrap();
        assert!(matches!(adopt(AdoptionInput::Publication(&changed, candidate.blobs.clone())),
            Err(e) if e.status == St::RECORD_REJECTED));
        assert!(matches!(adopt(AdoptionInput::Wire(&candidate.bundle)),
            Err(e) if e.status == St::RETRY_UNAVAILABLE));
    }

    #[tokio::test]
    async fn relayfix_published_head_survives_retired_discovery_response() {
        for queued_validation in [false, true] {
            let volume = TestVolume::new();
            let mut node = authority_node(&volume.0);
            let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
            let old = node.world.as_ref().unwrap().clone();
            let raw = round5_successor(&node);
            warm_bundle(&raw, &node.root, &volume.0).unwrap();
            let bundle = decode(&raw).unwrap();
            let pointer = must_bytes(&bundle, "head_pointer").unwrap();
            let head = must_bytes(&bundle, "control_head").unwrap();
            let blobs = bundle.get("dependencies").unwrap().array().unwrap().iter()
                .map(|dep| (must_bytes(dep, "cid").unwrap(), must_bytes(dep, "bytes").unwrap()))
                .collect::<Vec<_>>();

            // Old discovery work can be awaiting either network delivery or
            // the schema worker when the local publication is accepted.
            let request = node.swarm.behaviour_mut().bootstrap_rr
                .send_request(&peer, CborBstr(Vec::new()));
            let fetched_peer = old.peer_records.get(&peer.to_bytes()).cloned();
            node.live.server = Some(peer);
            node.live.fetching_pointer = Some(old.pointer.clone());
            node.live.fetched_peer = fetched_peer.clone();
            if queued_validation {
                node.pending_warm.push_back((old.bundle.to_vec(), old.served_by.clone(),
                    Some(peer), fetched_peer, true));
            } else {
                node.live.wait_bundle = Some(request);
            }
            let waiting = node.live.wait_bundle;
            let (tx, rx) = tokio::sync::oneshot::channel();
            node.cmd(Cmd::PublishHead {
                base_head_cid: None,
                pointer: pointer.clone(), head: Vec::new(), blobs: blobs.clone(), reply: tx,
            });
            assert_ne!(rx.await.unwrap().code, St::OK as u32);
            assert_eq!(node.live.wait_bundle, waiting);
            assert_eq!(node.pending_warm.len(), queued_validation as usize);

            // A successful schema warm does not lock the native base through
            // adoption. The commit must still decline a different head.
            let (tx, rx) = tokio::sync::oneshot::channel();
            node.cmd(Cmd::PublishHead {
                base_head_cid: Some(cid(&head)),
                pointer: pointer.clone(), head: head.clone(), blobs: blobs.clone(), reply: tx,
            });
            assert_eq!(rx.await.unwrap().code, St::RETRY_UNAVAILABLE as u32);
            assert_eq!(node.world.as_ref().unwrap().head, old.head);
            assert_eq!(node.live.wait_bundle, waiting);

            let (tx, rx) = tokio::sync::oneshot::channel();
            node.cmd(Cmd::PublishHead {
                base_head_cid: Some(cid(&old.head)),
                pointer: pointer.clone(), head: head.clone(), blobs, reply: tx,
            });
            assert_eq!(rx.await.unwrap().code, St::OK as u32);
            assert_eq!(node.candidate.as_ref().unwrap().head, head);
            node.start_pending_warm();
            node.on_rr(Rr::Boot, peer, request_response::Message::Response {
                request_id: request, response: CborBstr(old.bundle.to_vec()),
            });
            if let Some(job) = node.schema_job.take() {
                node.finish_warm(job.await);
            }
            assert_eq!(node.candidate.as_ref().map(|w| &w.head), Some(&head));
            assert_eq!(node.serving_world().unwrap().pointer, pointer);
            assert_eq!(node.world.as_ref().unwrap().head, old.head);
            assert_eq!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().head, old.head);
        }
    }

    #[tokio::test]
    async fn relayfix_lost_peer_reply_keeps_one_sequence_authority() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let mut body = open_body(node.peer_env.as_ref().unwrap()).unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel();
        drop(rx); // The caller disconnects after sending the publication.
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        let committed = std::fs::read(volume.0.join("peer-record.cbor")).unwrap();
        assert_eq!(node.serve_peer(), committed);
        assert_eq!(node.seq, 2);
        put_map(&mut body, "load_ppm", 17.into()).unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        assert_eq!(rx.await.unwrap().code, St::OK as u32);
        assert_eq!(node.seq, 3);
        assert_eq!(open_body(&committed).unwrap().get("seq").unwrap().uint().unwrap(), 2);
        assert_ne!(node.serve_peer(), committed);
        assert_eq!(open_body(&node.serve_peer()).unwrap().get("seq").unwrap().uint().unwrap(), 3);
        assert_eq!(verified_peerstore(&volume.0)[&node.local_bytes], node.serve_peer());
    }
    #[tokio::test]
    async fn b4_6_accepted_checkpoint_commits_head_floor_and_exact_provenance_together() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let state: Json =
            serde_json::from_slice(&std::fs::read(volume.0.join("accepted-state.json")).unwrap())
                .unwrap();
        let world = node.world.as_ref().unwrap();
        assert_eq!(state["bundle_hex"], hex::encode(&world.bundle));
        assert_eq!(
            state["served_by"],
            json!(world.served_by.iter().map(hex::encode).collect::<Vec<_>>())
        );
        assert_eq!(
            state["floor"]["head_cid_hex"],
            hex::encode(cid(&world.head))
        );
        // A partially rewritten legacy mirror cannot supply a different floor.
        std::fs::write(volume.0.join("floor.json"), b"{\"seq\":999}").unwrap();
        let checkpoint = accepted_state(&volume.0);
        assert_eq!(load_floor(&volume.0, checkpoint.as_ref()).unwrap().seq, world.floor.seq);
        let accepted = accepted_bundle(&volume.0, checkpoint.as_ref()).unwrap();
        assert_eq!(accepted.0.as_slice(), world.bundle.as_ref());
        // Legacy mirrors recover the same complete bytes and serving peers.
        assert_eq!(accepted_bundle(&volume.0, None).unwrap(), accepted);
    }
    #[tokio::test]
    async fn b4_4_b4_6_dht_and_gossip_conflicts_persist_and_quarantine() {
        for gossip in [false, true] {
            let volume = TestVolume::new();
            let mut node = authority_node(&volume.0);
            let world = node.world.as_ref().unwrap();
            let adopted = cid(&world.head);
            let run = world.run_id.clone();
            let mut pointer = open_body(&world.pointer).unwrap();
            let conflict_cid = cid(b"authenticated conflicting head");
            put_map(&mut pointer, "head_cid", Value::Bytes(conflict_cid.clone())).unwrap();
            let conflict = sign("head-pointer", &pointer, &[91; 32]).unwrap();
            let schemas = Stage1Schemas::new(world, &node.root, &node.cfg.volume).unwrap();
            if gossip {
                let source = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
                let topic = gossipsub::IdentTopic::new(format!("/parallax/{run}/heads"));
                node.handle_gossip(
                    source,
                    gossipsub::MessageId::from(vec![1]),
                    gossipsub::Message {
                        source: Some(source),
                        data: conflict,
                        sequence_number: Some(1),
                        topic: topic.hash(),
                    },
                );
            } else {
                // A DHT value at another sequence must not hide a conflict
                // against the adopted pointer at this sequence.
                let mut stored = open_body(&world.pointer).unwrap();
                put_map(&mut stored, "seq", 2.into()).unwrap();
                let stored = sign("head-pointer", &stored, &[91; 32]).unwrap();
                node.on_record(
                    &kad::RecordKey::new(&format!("/parallax/v1/head/{run}")),
                    &conflict,
                    Some(stored),
                    true,
                );
            }
            assert!(node.head_quarantine);
            assert!(node.serve_head().is_empty());
            assert!(node.serve_bundle().is_empty());
            assert!(node.evidence.disqualified(&adopted));
            assert!(node.evidence.disqualified(&conflict_cid));
            let mut evidence = EquivocationTracker::default();
            replay_evidence(
                &volume.0,
                &load_evidence(&volume.0),
                &mut evidence,
                &schemas.keys,
            )
            .unwrap_or_else(|e| panic!("{}", e.detail));
            assert!(evidence.disqualified(&adopted));
            assert!(evidence.disqualified(&conflict_cid));
        }
    }
    #[test]
    fn b4_3_bucket_limits_are_per_xor_bucket_and_per_peer() {
        let local = b"local";
        let peer = b"peer";
        let index = bucket_index(local, peer);
        let mut other = 0u64;
        while bucket_index(local, &other.to_be_bytes()) == index {
            other += 1;
        }
        let entry = BucketEntry {
            peer: peer.to_vec(),
            ip: "127.0.0.1".parse().unwrap(),
            operator: "alpha".into(),
        };
        let mut distinct = entry.clone();
        distinct.peer = other.to_be_bytes().to_vec();
        assert_eq!(
            bucket_occupants(local, peer, &[entry.clone(), entry, distinct]).len(),
            1
        );
    }
    #[test]
    fn b4_3_every_outbound_dial_requires_pinned_certified_endpoint() {
        let (_, kp) = ((), identity::Keypair::generate_ed25519());
        let peer = kp.public().to_peer_id();
        let address: Multiaddr = "/ip4/127.0.0.1/tcp/10001".parse().unwrap();
        let mut guard = DialGuard {
            server: false,
            head_candidate: None,
            root: [0; 32],
            capacity: "class-a".into(),
            world: None,
            bootstrap: Some((peer, address.clone())),
            recontact: Vec::new(),
        };
        assert!(guard.authorized(Some(peer), &[address.clone()]).is_ok());
        assert!(guard.authorized(None, &[address.clone()]).is_err());
        assert!(guard
            .authorized(Some(peer), &["/ip4/127.0.0.1/tcp/10002".parse().unwrap()])
            .is_err());
        guard.bootstrap = None;
        assert!(guard.authorized(Some(peer), &[address]).is_err());
    }
    #[test]
    fn recontact_targets_may_be_dialled_only_at_their_pinned_addresses() {
        let peer = identity::Keypair::generate_ed25519().public().to_peer_id();
        let other = identity::Keypair::generate_ed25519().public().to_peer_id();
        let address: Multiaddr = "/ip4/127.0.0.1/tcp/10001".parse().unwrap();
        let second: Multiaddr = "/ip4/127.0.0.1/tcp/10003".parse().unwrap();
        let mut guard = DialGuard {
            server: false,
            head_candidate: None,
            root: [0; 32],
            capacity: "class-a".into(),
            world: None,
            bootstrap: None,
            recontact: Vec::new(),
        };
        // At defaults (no recontact in progress) nothing is authorized without a world.
        assert!(guard.authorized(Some(peer), &[address.clone()]).is_err());
        guard.recontact = vec![(peer, address.clone()), (peer, second.clone())];
        assert_eq!(guard.authorized(Some(peer), &[]).unwrap(), vec![address.clone(), second.clone()]);
        assert!(guard.authorized(Some(peer), &[second]).is_ok());
        assert!(guard
            .authorized(Some(peer), &["/ip4/127.0.0.1/tcp/10002".parse().unwrap()])
            .is_err());
        assert!(guard.authorized(Some(other), &[address.clone()]).is_err());
        assert!(guard.authorized(None, &[address.clone()]).is_err());
        guard.recontact.clear();
        assert!(guard.authorized(Some(peer), &[address]).is_err());
    }
    #[test]
    fn m6_participant_dial_guard_denies_inbound_connections() {
        let kp_participant = identity::Keypair::generate_ed25519();
        let kp_relay = identity::Keypair::generate_ed25519();
        let remote_peer = identity::Keypair::generate_ed25519().public().to_peer_id();
        let local_addr: Multiaddr = "/ip4/127.0.0.1/tcp/10001".parse().unwrap();
        let remote_addr: Multiaddr = "/ip4/127.0.0.1/tcp/20002".parse().unwrap();
        let cid = libp2p::swarm::ConnectionId::new_unchecked(1);

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let mut participant_swarm =
                build_swarm(kp_participant, false, [0; 32], "spark-gb10-128".into(), None);
            assert_eq!(participant_swarm.listeners().count(), 0);
            assert!(
                participant_swarm
                    .behaviour_mut()
                    .dial_guard
                    .handle_pending_inbound_connection(cid, &local_addr, &remote_addr)
                    .is_err(),
                "participant DialGuard must deny pending inbound connections"
            );
            assert!(
                participant_swarm
                    .behaviour_mut()
                    .dial_guard
                    .handle_established_inbound_connection(cid, remote_peer, &local_addr, &remote_addr)
                    .is_err(),
                "participant DialGuard must deny established inbound connections"
            );

            let mut relay_swarm =
                build_swarm(kp_relay, true, [0; 32], "spark-gb10-128".into(), None);
            assert!(
                relay_swarm
                    .behaviour_mut()
                    .dial_guard
                    .handle_pending_inbound_connection(cid, &local_addr, &remote_addr)
                    .is_ok(),
                "relay DialGuard must allow pending inbound connections"
            );
            assert!(
                relay_swarm
                    .behaviour_mut()
                    .dial_guard
                    .handle_established_inbound_connection(cid, remote_peer, &local_addr, &remote_addr)
                    .is_ok(),
                "relay DialGuard must allow established inbound connections"
            );
        });
    }
    #[test]
    fn b3_1_1_stock_companion_has_identical_sequence_and_public_addresses() {
        let seed = [1; 32];
        let mut raw = seed;
        let key = identity::Keypair::ed25519_from_bytes(&mut raw).unwrap();
        let addresses: Vec<Multiaddr> = vec!["/ip4/127.0.0.1/tcp/12345".parse().unwrap()];
        let record = stock_peer_record(&key, 17, addresses.clone()).unwrap();
        assert_eq!(record.seq(), 17);
        assert_eq!(record.addresses(), addresses);
        assert_eq!(record.peer_id(), key.public().to_peer_id());
        let restored =
            libp2p::core::PeerRecord::from_signed_envelope(record.into_signed_envelope()).unwrap();
        assert_eq!(restored.seq(), 17);
    }
    #[test]
    fn complete_evidence_segments_require_their_original_cid_at_restart() {
        let volume = TestVolume::new();
        let _lock = open_blob_volume(&volume.0).unwrap();
        let seed = [91; 32];
        let key = pubkey_of_seed(&seed);
        let keys = BTreeMap::from([(hex::encode(cbor::kid(&key)), hex::encode(key))]);
        let pointer = cbor::map(&[
            ("v", 1.into()), ("run_genesis_id", "g".into()), ("lineage_id", "l".into()),
            ("seq", 1.into()), ("head_cid", Value::Bytes(cid(b"first head"))),
        ]);
        let raw = sign("head-pointer", &pointer, &seed).unwrap();
        let doc = verify("head-pointer", &raw, |_| Some(key)).unwrap();
        absorb_evidence(&volume.0, &mut Vec::new(), &mut EquivocationTracker::default(), &doc).unwrap();
        let segment = volume.0.join("evidence");
        let path = segment.join(hex::encode(cid(&raw)));
        let original = std::fs::read(&path).unwrap();
        let other = segment.join(hex::encode(cid(b"another envelope")));
        for name in [other.clone(), other.with_extension("tmp"), segment.join("operator.tmp")] {
            std::fs::rename(&path, &name).unwrap();
            assert!(read_evidence_segment(&name).is_err(), "accepted mismatched evidence filename");
            assert_eq!(std::fs::read(&name).unwrap(), original);
            std::fs::rename(name, &path).unwrap();
        }
        for name in [path.clone(), path.with_extension("tmp")] {
            if path != name { std::fs::rename(&path, &name).unwrap(); }
            let rows = load_evidence(&volume.0);
            assert_eq!(rows.len(), 1);
            replay_evidence(&volume.0, &rows, &mut EquivocationTracker::default(), &keys).unwrap();
        }
    }

    #[test]
    fn interrupted_evidence_segment_preserves_signed_conflicts_on_restart() {
        let volume = TestVolume::new();
        let _lock = open_blob_volume(&volume.0).unwrap();
        let seed = [91; 32];
        let key = pubkey_of_seed(&seed);
        let keys = BTreeMap::from([(hex::encode(cbor::kid(&key)), hex::encode(key))]);
        let segment = volume.0.join("evidence");
        std::fs::create_dir(&segment).unwrap();
        let mut files = Vec::new();
        for head in [1_u8, 2, 3] {
            let pointer = cbor::map(&[
                ("v", 1.into()), ("run_genesis_id", "g".into()), ("lineage_id", "l".into()),
                ("seq", 1.into()), ("head_cid", Value::Bytes(vec![head])),
            ]);
            let raw = sign("head-pointer", &pointer, &seed).unwrap();
            let path = segment.join(hex::encode(cid(&raw)));
            let bytes = serde_json::to_vec(&EvidenceRow {
                record: "head-pointer".into(), envelope_hex: hex::encode(raw),
            }).unwrap();
            files.push((path, bytes));
        }
        atomic_write(&files[0].0, &files[0].1).unwrap();
        let (second, conflict) = &files[1];
        let (third, incomplete) = &files[2];
        write_synced(&third.with_extension("tmp"), &incomplete[..incomplete.len()/2]).unwrap();
        for missing_delimiters in 0..=2 {
            write_synced(&second.with_extension("tmp"), &conflict[..conflict.len()-missing_delimiters]).unwrap();
            let rows = load_evidence(&volume.0);
            assert_eq!(rows.len(), 2);
            let mut tracker = EquivocationTracker::default();
            replay_evidence(&volume.0, &rows, &mut tracker, &keys).unwrap();
            assert!(tracker.disqualified(&[1]) && tracker.disqualified(&[2]));
        }
        let recovered = read_evidence_segment(&second.with_extension("tmp")).unwrap().unwrap();
        assert!(replay_evidence(&volume.0, &[recovered], &mut EquivocationTracker::default(),
            &BTreeMap::new()).is_err());
        write_synced(&third.with_extension("tmp"), &conflict[..conflict.len()-1]).unwrap();
        assert!(read_evidence_segment(&third.with_extension("tmp")).is_err());
        write_synced(&third.with_extension("tmp"), &incomplete[..incomplete.len()/2]).unwrap();
        // The same torn contents in a committed or foreign file still refuse.
        std::fs::rename(third.with_extension("tmp"), third).unwrap();
        assert!(read_evidence_segment(third).is_err());
        let foreign = segment.join("operator.tmp");
        std::fs::rename(third, &foreign).unwrap();
        assert!(read_evidence_segment(&foreign).is_err());
        write_synced(&third.with_extension("tmp"), b"invalid").unwrap();
        assert!(read_evidence_segment(&third.with_extension("tmp")).is_err());
    }

    #[test]
    fn c_rc2_15_two_hundred_sequences_keep_64_and_conflict_pairs() {
        let volume = TestVolume::new();
        let mut rows = Vec::new();
        let mut tracker = EquivocationTracker::default();
        let seed = [91; 32];
        let mut floor = HeadFloor {
            run_genesis_id: "g".into(),
            lineage_id: "l".into(),
            generation: 1,
            seq: 0,
            head_cid: vec![],
        };
        for seq in 1..=200 {
            let body = cbor::map(&[
                ("v", 1.into()),
                ("run_genesis_id", "g".into()),
                ("lineage_id", "l".into()),
                ("seq", seq.into()),
                ("head_cid", Value::Bytes(vec![seq as u8])),
            ]);
            let env = sign("head-pointer", &body, &seed).unwrap();
            let doc = verify("head-pointer", &env, |_| Some(pubkey_of_seed(&seed))).unwrap();
            absorb_evidence(&volume.0, &mut rows, &mut tracker, &doc).unwrap();
            if seq == 100 {
                let mut body = body.clone();
                put_map(&mut body, "head_cid", Value::Bytes(vec![0])).unwrap();
                let env = sign("head-pointer", &body, &seed).unwrap();
                let doc = verify("head-pointer", &env, |_| Some(pubkey_of_seed(&seed))).unwrap();
                assert!(absorb_evidence(&volume.0, &mut rows, &mut tracker, &doc).is_err());
            }
            floor.seq = seq;
            prune_evidence(&volume.0, &mut rows, &mut tracker, &floor);
        }
        assert_eq!(rows.len(), 66);
        assert_eq!(load_evidence(&volume.0).len(), 66);
        assert!(tracker.disqualified(&[100]));
        assert!(tracker.disqualified(&[0]));
        let mut tracker = EquivocationTracker::default();
        let keys = BTreeMap::from([(
            hex::encode(cbor::kid(&pubkey_of_seed(&seed))),
            hex::encode(pubkey_of_seed(&seed)),
        )]);
        replay_evidence(&volume.0, &load_evidence(&volume.0), &mut tracker, &keys).unwrap();
        assert!(tracker.disqualified(&[100]));
    }
    #[test]
    fn b4_6_expired_head_not_served() {
        let seed = [91; 32];
        let env = sign(
            "control-head",
            &cbor::map(&[("v", 1.into()), ("time_unix_ms", 100_000.into())]),
            &seed,
        )
        .unwrap();
        assert!(head_fresh(&env, 165_000));
        assert!(!head_fresh(&env, 165_001));
        assert!(!head_fresh(&env, 94_999));
    }

    #[tokio::test]
    async fn fin_abuse_native_trust_loss_removes_routing_entries() {
        for loss in 0..3 {
            let volume = TestVolume::new();
            let mut node = authority_node(&volume.0);
            let peers = node.routed.clone();
            let trusted = node.world.clone();
            assert!(!peers.is_empty());
            match loss {
                0 => node.world = None,
                1 => node.world.as_mut().unwrap().validated = None,
                _ => node.world.as_mut().unwrap().crl.clear(),
            }
            node.insert_routes(); // Must clear immediately, without the 5s recheck.
            assert!(node.routed.is_empty());
            assert!(node.bucket.is_empty());
            for peer in peers {
                assert!(node.swarm.behaviour_mut().kad.remove_peer(&peer).is_none());
            }
            node.recheck_routes();
            assert!(node.routed.is_empty());
            node.world = trusted;
            node.insert_routes();
            assert!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().validated.is_some());
            assert!(!node.routed.is_empty());
        }
    }

    #[tokio::test]
    async fn fin_abuse_native_invalid_delivery_uses_b4_bounded_history() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peer = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        for n in 0..10 {
            node.handle_gossip(peer, gossipsub::MessageId::from(vec![n]), gossipsub::Message {
                source: None, data: vec![], sequence_number: Some(n as u64),
                topic: gossipsub::IdentTopic::new("/parallax/invalid").hash(),
            });
        }
        let pen = node.penalties.get_mut(&peer).unwrap();
        assert_eq!(pen.history.retained_events(), 3);
        assert!(pen.history.alarm());
        assert!(pen.history.graylist_until() >= 86_400_000);
        let now = pen.origin.elapsed().as_millis() as u64;
        assert_eq!(pen.history.application_score(now, 1, &GossipParameters::b4()).unwrap(), -1011.0);
        // A routing colocation refusal cannot replace a live graylist with -10.
        assert_eq!(node.peer_application_score(peer, 2), -1021.0);
    }

    #[tokio::test]
    async fn fin_abuse_native_gossip_refuses_incomplete_adopted_head() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let mut world = node.world.take().unwrap();
        let pointer = world.pointer.clone();
        let topic = format!("/parallax/{}/heads", world.run_id);
        let health_topic = format!("/parallax/{}/relays", world.run_id);
        let source = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        let validated = world.validated.take().unwrap();
        // Both an absent world and a diversity-unmet adopted world are local
        // unavailability, even after enough deliveries to trigger a B4 alarm.
        for world in [None, Some(world)] {
            node.world = world;
            for topic in [&topic, &health_topic] {
                assert_eq!(
                    node.judge_gossip(topic, &pointer, &source.to_bytes()),
                    GossipVerdict::Reject(St::RETRY_UNAVAILABLE),
                );
                for n in 0..3 {
                    node.handle_gossip(source, gossipsub::MessageId::from(vec![n]), gossipsub::Message {
                        source: Some(source), data: pointer.clone(), sequence_number: Some(n as u64),
                        topic: gossipsub::IdentTopic::new(topic.as_str()).hash(),
                    });
                }
            }
            assert!(node.penalties.is_empty());
            assert_eq!(node.peer_application_score(source, 1), 0.0);
            assert_eq!(node.shared.lock().unwrap().gossip_accept, 0);
            assert!(node.health.is_empty());
            node.recheck_routes();
            assert!(node.routed.is_empty());
        }
        // Once direct head fetching restores validation, this relay remains
        // eligible and its valid head is accepted without a lingering penalty.
        node.world.as_mut().unwrap().validated = Some(validated);
        assert!(node.judge_gossip(&topic, &pointer, &source.to_bytes()).forward());
        node.handle_gossip(source, gossipsub::MessageId::from(vec![9]), gossipsub::Message {
            source: Some(source), data: pointer, sequence_number: Some(9),
            topic: gossipsub::IdentTopic::new(topic).hash(),
        });
        assert_eq!(node.shared.lock().unwrap().gossip_accept, 1);
        assert_eq!(node.peer_application_score(source, 1), 0.0);
        assert!(node.penalties.is_empty());
    }

    #[tokio::test]
    async fn fin_abuse_native_gossip_penalizes_role_and_message_failures() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let topic = format!("/parallax/{}/heads", world.run_id);
        let pointer = world.pointer.clone();
        let outsider = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[99; 32]))).unwrap();
        let relay = PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[2; 32]))).unwrap();
        assert_eq!(
            node.judge_gossip(&topic, &pointer, &outsider.to_bytes()),
            GossipVerdict::Reject(St::ROLE_DENIED),
        );
        assert!(!node.judge_gossip(&topic, &[], &relay.to_bytes()).forward());
        for (peer, data) in [(outsider, pointer), (relay, Vec::new())] {
            node.handle_gossip(peer, gossipsub::MessageId::from(peer.to_bytes()), gossipsub::Message {
                source: Some(peer), data, sequence_number: Some(1),
                topic: gossipsub::IdentTopic::new(topic.as_str()).hash(),
            });
            assert_eq!(node.penalties[&peer].history.retained_events(), 1);
            assert_eq!(node.peer_application_score(peer, 1), -1011.0);
        }
    }
    #[tokio::test]
    async fn fin_abuse_native_decay_uses_connected_ip_population() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let peers: Vec<_> = [2u8, 3, 4].iter().map(|n|
            PeerId::from_bytes(&peer_id(&pubkey_of_seed(&[*n; 32]))).unwrap()).collect();
        for peer in &peers {
            node.peer_ips.insert(*peer, BTreeSet::from([normalize_ip(if *peer == peers[0] {
                "::ffff:127.0.0.1".parse().unwrap()
            } else { "127.0.0.1".parse().unwrap() })]));
        }
        node.note_reject(peers[0]);
        node.decay_penalties();
        assert_eq!(node.peers_on_ip(peers[0]), 3);
        assert_eq!(node.peer_application_score(peers[0], node.peers_on_ip(peers[0])), -1031.0);
        node.peer_ips.remove(&peers[2]);
        node.decay_penalties();
        assert_eq!(node.peer_application_score(peers[0], node.peers_on_ip(peers[0])), -1021.0);
    }

    #[test]
    fn slow_publication_inode_does_not_block_independent_staging() {
        let volume = TestVolume::new();
        let staging = volume.0.join("publication-new");
        let dir = volume.0.join("blobs");
        std::fs::create_dir(&staging).unwrap();
        std::fs::create_dir(&dir).unwrap();
        std::fs::create_dir(staging.join("07.tmp")).unwrap();
        let fifo = staging.join("00.tmp");
        assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let bytes = vec![42; 128];
        let fresh: BTreeMap<_, _> = (0..8).map(|i| (format!("{i:02x}"), &bytes)).collect();

        std::thread::scope(|workers| {
            let publication = workers.spawn(|| link_publication_blobs(&staging, &dir, &fresh));
            let end = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let other_files_ready = || (1..7).all(|i| staging.join(format!("{i:02x}")).is_file());
            while !other_files_ready() && std::time::Instant::now() < end {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let independent = other_files_ready();
            let exposed = std::fs::read_dir(&dir).unwrap().count();
            // Release the original open even if preparation ran serially.
            // The directory at 07.tmp independently guarantees a refused batch.
            let _reader = std::fs::OpenOptions::new().read(true).write(true).open(&fifo).unwrap();
            assert!(publication.join().unwrap().is_err());
            assert!(independent, "one blocked inode serialized the other publication files");
            assert_eq!(exposed, 0);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        });
    }

    #[test]
    fn publication_stages_all_ownership_proofs_before_exposing_a_blob() {
        use std::os::unix::fs::MetadataExt;
        let volume = TestVolume::new();
        let staging = volume.0.join("publication-new");
        let dir = volume.0.join("blobs");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(staging.join("bb.tmp")).unwrap();
        let first = vec![1; 128];
        let second = vec![2; 128];
        let fresh = BTreeMap::from([("aa".into(), &first), ("bb".into(), &second)]);
        assert!(link_publication_blobs(&staging, &dir, &fresh).is_err());
        assert_eq!(std::fs::read(staging.join("aa")).unwrap(), first);
        assert!(!dir.join("aa").exists(), "later staging failure exposed a final name");

        std::fs::remove_dir(staging.join("bb.tmp")).unwrap();
        // An identical pre-existing destination is foreign. Recovery can
        // identify only the newly published blob by the staging inode.
        std::fs::write(dir.join("bb"), &second).unwrap();
        link_publication_blobs(&staging, &dir, &fresh).unwrap();
        for (name, bytes) in &fresh {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), **bytes);
            let src = std::fs::metadata(staging.join(name)).unwrap();
            let dst = std::fs::metadata(dir.join(name)).unwrap();
            assert_eq!(src.ino() == dst.ino(), name == "aa");
        }
    }

    #[tokio::test]
    async fn publication_requires_a_regular_local_copy_of_each_retained_blob() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let (digest, bytes) = world.blobs.iter().next().unwrap();
        let name = hex::encode(digest);
        let path = volume.0.join("blobs").join(&name);
        let moved = volume.0.join("moved-blob");
        std::fs::rename(&path, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), *bytes);
        assert!(persist_candidate_bundle(&volume.0, world).is_err(),
            "candidate publication accepted a reference to a movable file");
        assert!(!volume.0.join("candidate.cbor").exists());
        assert!(persist_blobs(&volume.0, world).is_err());
        assert!(path.is_symlink());

        // Also check a destination that appeared after the initial inventory.
        let staging = volume.0.join("publication-new");
        std::fs::create_dir_all(&staging).unwrap();
        let fresh = BTreeMap::from([(name, bytes)]);
        assert!(link_publication_blobs(&staging, path.parent().unwrap(), &fresh).is_err());
        assert!(path.is_symlink());

        std::fs::remove_file(&moved).unwrap();
        assert!(persist_blobs(&volume.0, world).is_err());
        assert!(path.is_symlink(), "a dangling published entry must survive refusal");
        std::fs::remove_file(&path).unwrap();
        persist_blobs(&volume.0, world).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), *bytes);
        persist_candidate_bundle(&volume.0, world).unwrap();
        assert_eq!(std::fs::read(volume.0.join("candidate.cbor")).unwrap(), world.bundle.as_ref());
    }

    #[tokio::test]
    async fn fin_abuse_native_failed_blob_publication_cleans_only_owned_files() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut world = node.world.unwrap();
        let dir = volume.0.join("blobs");
        let before: BTreeSet<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        // Deterministic order: an owned new blob is written before a failing pre-existing path.
        let owned = vec![0; 36];
        let foreign = vec![255; 36];
        world.blobs_mut().insert(owned.clone(), b"new publication bytes".to_vec());
        world.blobs_mut().insert(foreign.clone(), b"blocked".to_vec());
        std::fs::create_dir(dir.join(hex::encode(&foreign))).unwrap();
        assert!(persist_publication_blobs(&volume.0, &[&world]).is_err());
        assert!(!dir.join(hex::encode(owned)).exists());
        assert!(dir.join(hex::encode(&foreign)).is_dir());
        for name in before { assert!(dir.join(name).is_file()); }
    }

    #[tokio::test]
    async fn fin_abuse_native_provisional_is_non_authorizing_without_current_crl() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let bundle = decode(&world.bundle).unwrap();
        let row = &bundle.get("cert_chains").unwrap().array().unwrap()[0];
        let hs = row.get("peer_id").unwrap().bytes().unwrap();
        let identity = bootstrap::validate_provisional_identity(&node.root,
            row.get("operator_cert").unwrap().bytes().unwrap(),
            row.get("role_cert").unwrap().bytes().unwrap(),
            &world.peer_records[hs], hs, now_ms()).unwrap();
        assert_eq!(identity.role(), "relay");
        assert_eq!(identity.peer_id(), hs);
        node.world.as_mut().unwrap().crl.clear();
        assert!(build_trust(node.world.as_ref().unwrap(), &node.root, now_ms()).is_err());
        node.insert_routes();
        assert!(node.routed.is_empty());
    }

    #[tokio::test]
    async fn fin_abuse_native_cached_gossip_unavailable_has_no_p4() {
        // The sender's signed publish reaches the receiver's production memcache.
        // A synthetic MessageId cannot exercise invalid_message_deliveries.
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let accepted = node.world.clone();
        let topic = gossipsub::IdentTopic::new(format!("/parallax/{}/heads", accepted.as_ref().unwrap().run_id));
        let mut key = [2u8; 32];
        let kp = identity::Keypair::ed25519_from_bytes(&mut key).unwrap();
        let relay = kp.public().to_peer_id();
        let mut sender = build_swarm(kp, true, node.root, node.capacity.clone(), None);
        sender.behaviour_mut().gossip.subscribe(&topic).unwrap();
        sender.behaviour_mut().gossip.set_topic_params(topic.clone(), GossipParameters::b4().topic_score()).unwrap();
        sender.behaviour_mut().gossip.add_explicit_peer(&node.local);
        node.swarm.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let end = Instant::now() + Duration::from_secs(8);
        let address = loop {
            assert!(Instant::now() < end);
            if let Some(SwarmEvent::NewListenAddr { address, .. }) = node.swarm.next().await { break address; }
        };
        sender.behaviour_mut().dial_guard.bootstrap = Some((node.local, address.clone()));
        sender.dial(DialOpts::peer_id(node.local).addresses(vec![address]).build()).unwrap();
        loop {
            assert!(Instant::now() < end, "subscription did not arrive");
            tokio::select! {
                ev = sender.select_next_some() => {
                    if let SwarmEvent::Behaviour(PxEvent::Gossip(gossipsub::Event::Subscribed { peer_id, topic: received })) = ev {
                        if peer_id == node.local && received == topic.hash() { break; }
                    }
                }
                ev = node.swarm.select_next_some() => node.on_event(ev),
                _ = tokio::time::sleep(Duration::from_millis(50)) => {},
            }
        }
        for n in 0..4 {
            node.world = accepted.clone();
            match n {
                0 => node.world = None,
                1 => node.world.as_mut().unwrap().validated = None,
                2 => node.world.as_mut().unwrap().crl.clear(),
                _ => {},
            }
            sender.behaviour_mut().gossip.publish(topic.clone(), vec![n]).unwrap();
            loop {
                assert!(Instant::now() < end, "cached message did not arrive");
                tokio::select! {
                    _ = sender.select_next_some() => {},
                    ev = node.swarm.select_next_some() => {
                        if let SwarmEvent::Behaviour(PxEvent::Gossip(gossipsub::Event::Message { propagation_source, message_id, message })) = ev {
                            assert_eq!(propagation_source, relay);
                            node.handle_gossip(propagation_source, message_id, message);
                            let score = node.swarm.behaviour().gossip.peer_score(&relay).unwrap();
                            if n < 3 {
                                assert!(score >= 0.0, "Ignore charged P4: {score}");
                                assert!(node.penalties.is_empty());
                                assert!(node.health.is_empty());
                                assert_eq!(node.shared.lock().unwrap().gossip_accept, 0);
                            } else {
                                assert!(score <= -1111.0, "bad cached message lost P4/application penalty: {score}");
                                assert_eq!(node.penalties[&relay].history.retained_events(), 1);
                                let other = PeerId::random();
                                node.peer_ips.insert(other, node.peer_ips[&relay].clone());
                                node.decay_penalties();
                                assert!(node.swarm.behaviour().gossip.peer_score(&relay).unwrap() <= score - 10.0);
                            }
                            break;
                        } else { node.on_event(ev); }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(50)) => {},
                }
            }
        }
    }

    #[tokio::test]
    async fn fin_abuse_native_candidate_mirror_never_replaces_accepted_dial_authority() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        let accepted_head = node.world.as_ref().unwrap().head.clone();
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        node.warmed_received_bundle_from(raw, BTreeSet::from([node.local_bytes.clone()]),
            Some(node.local), node.peer_env.clone(), true);
        assert!(node.candidate.as_ref().unwrap().validated.is_none());
        assert_ne!(node.candidate.as_ref().unwrap().head, accepted_head);
        let body = open_body(node.peer_env.as_ref().unwrap()).unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel();
        node.cmd(Cmd::PublishPeer { body: encode(&body).unwrap(), reply: tx });
        assert_eq!(rx.await.unwrap().code, St::OK as u32);
        let accepted = std::fs::read(volume.0.join("world.cbor")).unwrap();
        let pending = std::fs::read(volume.0.join("candidate.cbor")).unwrap();
        assert_eq!(accepted.as_slice(), node.world.as_ref().unwrap().bundle.as_ref());
        assert_eq!(pending.as_slice(), node.candidate.as_ref().unwrap().bundle.as_ref());
        assert_ne!(accepted, pending);
        // Empty-target restart reloads the checked candidate separately and retains the accepted dial guard.
        node.candidate = None;
        node.targets.clear();
        warm_bundle(&pending, &node.root, &volume.0).unwrap();
        node.warmed_candidate_bundle(pending);
        assert_eq!(node.world.as_ref().unwrap().head, accepted_head);
        assert_eq!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().head, accepted_head);
        assert!(node.shared.lock().unwrap().adopted);
        let pending = node.candidate.as_ref().unwrap().bundle.to_vec();
        let served = node.world.as_ref().unwrap().peer_records.keys().cloned().collect();
        node.warmed_received_bundle_from(pending.clone(), served, Some(node.local), node.peer_env.clone(), true);
        assert_ne!(node.world.as_ref().unwrap().head, accepted_head);
        assert!(!volume.0.join("candidate.cbor").exists());
        // An older residual mirror is retired after a still newer accepted head.
        std::fs::write(volume.0.join("candidate.cbor"), &pending).unwrap();
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let served = node.world.as_ref().unwrap().peer_records.keys().cloned().collect();
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
        assert!(!volume.0.join("candidate.cbor").exists());
        // A valid but now below-floor mirror also fails without killing or replacing the accepted head.
        let accepted = node.world.as_ref().unwrap().head.clone();
        std::fs::write(volume.0.join("candidate.cbor"), &pending).unwrap();
        node.warmed_candidate_bundle(pending);
        assert!(!volume.0.join("candidate.cbor").exists());
        assert_eq!(node.world.as_ref().unwrap().head, accepted);
        assert_eq!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().head, accepted);
        // Exercise the actual worker/error dispatch used during empty-target startup.
        std::fs::write(volume.0.join("candidate.cbor"), b"bad-cbor").unwrap();
        node.restore_candidate(b"bad-cbor".to_vec());
        let worker = node.schema_job.take().unwrap();
        node.finish_warm(worker.await);
        assert!(!volume.0.join("candidate.cbor").exists());
        assert_eq!(node.world.as_ref().unwrap().head, accepted);
        assert_eq!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().head, accepted);
    }

    #[tokio::test]
    async fn fin_abuse_native_failed_victim_restore_clears_accounting() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let victim = node.routed[0];
        node.account_route_restore(victim, false);
        assert!(!node.routed.contains(&victim));
        assert!(node.bucket.iter().all(|entry| entry.peer != victim.to_bytes()));
        assert!(node.swarm.behaviour_mut().kad.remove_peer(&victim).is_none());
        node.insert_routes();
        assert!(node.routed.contains(&victim));
        node.account_route_restore(victim, true);
        assert!(node.routed.contains(&victim));
        assert_eq!(node.bucket.iter().filter(|entry| entry.peer == victim.to_bytes()).count(), 1);
    }

    #[tokio::test]
    async fn fin_abuse_native_ordered_targets_keep_the_original_deadline() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let relay = node.routed[0];
        let addr: Multiaddr = "/ip4/127.0.0.1/tcp/10002".parse().unwrap();
        node.targets = vec![(node.local, addr.clone()), (relay, addr.clone())];
        node.phase = Phase::Contact;
        node.world = None;
        node.clear_routes();
        let deadline = node.deadline;
        node.advance_target();
        assert_eq!(node.deadline, deadline);
        assert_eq!(node.live.server, Some(relay));
        assert_eq!(node.swarm.behaviour().dial_guard.bootstrap, Some((relay, addr)));
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
        assert!(node.routed.is_empty());
    }

    #[tokio::test]
    async fn fin_abuse_native_contact_diversity_keeps_the_original_deadline() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let other = node.routed[0];
        node.phase = Phase::Contact;
        node.world = None;
        node.floor = None;
        node.clear_routes();
        // Model the remaining startup budget, rather than a fresh cfg.deadline.
        let deadline = Instant::now() + Duration::from_secs(30);
        node.deadline = deadline;
        node.warmed_received_bundle_from(
            raw.clone(),
            BTreeSet::from([node.local_bytes.clone()]),
            Some(node.local),
            node.peer_env.clone(),
            true,
        );
        assert!(node.candidate.as_ref().unwrap().validated.is_none());
        // Reach the actual request path with another signed, dialable relay.
        assert!(node.head_sessions.values().any(|peer| *peer == other));
        assert_eq!(node.deadline, deadline);
        for _ in 0..3 {
            node.head_sessions.clear();
            node.schedule_diverse_retry();
            node.diverse_retry_at = Some(Instant::now());
            node.retry_fetches();
            assert_eq!(node.deadline, deadline);
            assert!(node.head_sessions.values().any(|peer| *peer == other)
                || node.diverse_retry_at.is_some_and(|at| at > Instant::now()));
        }
        assert!(node.world.is_none());
        assert!(node.routed.is_empty());
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
        assert!(node.swarm.behaviour().dial_guard.head_candidate.as_ref().unwrap()
            .1.contains(&other.to_bytes()));
        // Expired contact retries stop, and even a fully served closure cannot adopt.
        let expired = Instant::now() - Duration::from_millis(1);
        node.deadline = expired;
        node.head_sessions.clear();
        node.diverse_retry_at = Some(expired);
        node.retry_fetches();
        assert!(node.head_sessions.is_empty());
        assert_eq!(node.diverse_retry_at, Some(expired));
        let served = node.candidate.as_ref().unwrap().peer_records.keys().cloned().collect();
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), false);
        assert_eq!(node.deadline, expired);
        assert!(matches!(node.phase, Phase::Contact));
        assert!(node.world.is_none());
        assert!(node.routed.is_empty());
        assert!(node.swarm.behaviour().dial_guard.world.is_none());
    }

    #[tokio::test]
    async fn fin_abuse_native_live_diversity_refreshes_its_deadline() {
        let volume = TestVolume::new();
        let mut node = authority_node_with_operators(&volume.0, 2);
        let accepted = node.world.as_ref().unwrap().head.clone();
        let mut candidate = node.world.clone().unwrap();
        candidate.validated = None;
        candidate.served_by = BTreeSet::from([node.local_bytes.clone()]);
        node.candidate = Some(candidate);
        let expired = Instant::now() - Duration::from_millis(1);
        node.deadline = expired;
        let before = Instant::now();
        node.fetch_diverse_heads();
        assert!(node.deadline >= before + node.cfg.deadline);
        node.deadline = expired;
        node.head_sessions.clear();
        let before = Instant::now();
        node.refresh();
        assert!(node.deadline >= before + node.cfg.deadline);
        assert!(matches!(node.phase, Phase::Live));
        assert_eq!(node.world.as_ref().unwrap().head, accepted);
        assert_eq!(node.swarm.behaviour().dial_guard.world.as_ref().unwrap().head, accepted);
    }

    #[tokio::test]
    async fn fin_abuse_native_empty_bootstrap_is_fail_closed() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        // A newer peer requires overlay regeneration. Missing required closure is never served.
        let mut body = open_body(node.peer_env.as_ref().unwrap()).unwrap();
        put_map(&mut body, "seq", 2.into()).unwrap();
        node.peer_env = Some(sign("peer-record", &body, &node.seed).unwrap());
        let world = node.world.as_mut().unwrap();
        let head = open_body(&world.head).unwrap();
        world.blobs_mut().remove(head.get("run_object_cid").unwrap().bytes().unwrap());
        assert!(node.serve_bundle().is_empty());
        assert!(!node.serve_peer().is_empty());
    }

    #[tokio::test]
    async fn fin_abuse_native_operator_caps_preserve_chain_and_current_crl_gates() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let row = &decode(&world.bundle).unwrap().get("cert_chains").unwrap().array().unwrap()[0].clone();
        let operator = row.get("operator_cert").unwrap().bytes().unwrap();
        let role = row.get("role_cert").unwrap().bytes().unwrap();
        let hs = row.get("peer_id").unwrap().bytes().unwrap();
        let trust = build_trust(world, &node.root, now_ms()).unwrap();
        let now = now_ms();
        for (caps, expected) in [
            (vec!["issue-role", "provision-registry"], None),
            (vec!["issue-role", "qualify-owner"], None),
            (vec!["provision-registry"], Some(St::ROLE_DENIED)),
            (vec!["qualify-owner"], Some(St::ROLE_DENIED)),
            (vec!["issue-role", "unknown"], Some(St::CERT_INVALID)),
        ] {
            let mut body = open_body(operator).unwrap();
            let mut values: Vec<Value> = caps.into_iter().map(Value::from).collect();
            values.sort_by_key(|value| encode(value).unwrap());
            put_map(&mut body, "caps", Value::Array(values)).unwrap();
            let op = sign("operator-cert", &body, &[90; 32]).unwrap();
            let result = validate_role_certificate(&node.root, &op, role, hs, &world.run_id, now, &trust.crl);
            if let Some(status) = expected { assert_eq!(result.unwrap_err(), status); } else { result.unwrap(); }
        }
        assert!(validate_role_certificate(&[1; 32], operator, role, hs, &world.run_id, now, &trust.crl).is_err());
        assert_eq!(validate_role_certificate(&node.root, operator, role, &node.local_bytes.iter().rev().copied().collect::<Vec<_>>(),
            &world.run_id, now, &trust.crl).unwrap_err(), St::CERT_INVALID);
        assert_eq!(validate_role_certificate(&node.root, operator, role, hs, "ffffffffffffffffffffffffffffffff", now, &trust.crl).unwrap_err(), St::WRONG_RUN);
        assert_eq!(validate_role_certificate(&node.root, operator, role, hs, &world.run_id, now + 11 * 86_400_000, &trust.crl).unwrap_err(), St::EXPIRED);
        let mut crl = open_body(&world.crl).unwrap();
        put_map(&mut crl, "revoked", Value::Array(vec![cbor::map(&[
            ("issuer_kid", Value::Bytes(cbor::kid(&pubkey_of_seed(&[80; 32])))),
            ("serial", open_body(role).unwrap().get("serial").unwrap().clone()),
            ("revoked_unix_ms", now.into()),
        ])])).unwrap();
        let raw = sign("crl", &crl, &[91; 32]).unwrap();
        let revoked = validate_crl(&raw, &pubkey_of_seed(&[91; 32]), &node.root, trust.chain.context(),
            crl.get("time_unix_ms").unwrap().uint().unwrap(), None).unwrap();
        assert_eq!(validate_role_certificate(&node.root, operator, role, hs, &world.run_id, now, &revoked).unwrap_err(), St::REVOKED);
        let mut trainer = open_body(role).unwrap();
        put_map(&mut trainer, "role", "trainer".into()).unwrap();
        let trainer = sign("role-cert", &trainer, &[80; 32]).unwrap();
        assert_eq!(bootstrap::validate_provisional_identity(&node.root, operator, &trainer,
            &world.peer_records[hs], hs, now).unwrap_err(), St::ROLE_DENIED);
        let mut wrong_run = open_body(role).unwrap();
        put_map(&mut wrong_run, "run_id", "ab".repeat(16).into()).unwrap();
        let wrong_run = sign("role-cert", &wrong_run, &[80; 32]).unwrap();
        assert_eq!(validate_role_certificate(&node.root, operator, &wrong_run, hs,
            &world.run_id, now, &trust.crl).unwrap_err(), St::ROLE_DENIED);
    }

    #[tokio::test]
    async fn fin_abuse_native_same_head_retires_only_matching_candidate_and_pin() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap().clone();
        let relay = node.routed[0];
        node.swarm.behaviour_mut().dial_guard.bootstrap = Some((relay, "/ip4/127.0.0.1/tcp/10002".parse().unwrap()));
        let mut fork = decode(&world.bundle).unwrap();
        let mut head = open_body(&world.head).unwrap();
        let time = head.get("time_unix_ms").unwrap().uint().unwrap();
        put_map(&mut head, "time_unix_ms", (time + 1).into()).unwrap();
        let signed = cbor::sign_bytes("control-head", &encode(&head).unwrap(), &[91;32]).unwrap();
        put_map(&mut fork, "control_head", Value::Bytes(signed)).unwrap();
        std::fs::write(volume.0.join("candidate.cbor"), encode(&fork).unwrap()).unwrap();
        node.finish_adopt(world.clone());
        assert!(node.swarm.behaviour().dial_guard.bootstrap.is_none());
        assert!(volume.0.join("candidate.cbor").exists(), "same-sequence fork must not be retired");
        std::fs::write(volume.0.join("candidate.cbor"), &world.bundle).unwrap();
        node.candidate = Some(world.clone());
        node.finish_adopt(world.clone());
        assert!(node.candidate.is_none());
        assert!(!volume.0.join("candidate.cbor").exists());
        // Failed unlink is recoverable, never fatal after accepted checkpoint.
        std::fs::create_dir(volume.0.join("candidate.cbor")).unwrap();
        node.clear_candidate();
        assert_eq!(node.world.as_ref().unwrap().head, world.head);
        std::fs::remove_dir(volume.0.join("candidate.cbor")).unwrap();
    }

    #[tokio::test]
    async fn fin_abuse_native_cache_failure_keeps_checkpoint_and_recovers() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let cache = volume.0.join("cache.json");
        std::fs::create_dir(&cache).unwrap();
        node.cfg.bootstrap_cache = Some(cache.clone());
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let served = node.world.as_ref().unwrap().peer_records.keys().cloned().collect();
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
        let world = node.world.as_ref().unwrap().clone();
        let checkpoint = accepted_state(&volume.0).unwrap();
        assert_eq!(checkpoint["floor"]["seq"], json!(world.floor.seq));
        std::fs::remove_dir(&cache).unwrap();
        node.retry_accepted_mirrors(&world);
        assert!(cache.is_file());
        let bytes = std::fs::read(&cache).unwrap();
        node.retry_accepted_mirrors(&world);
        assert_eq!(bytes, std::fs::read(&cache).unwrap());
        node.cfg.bootstrap_run_id = Some("ab".repeat(16));
        assert!(matches!(contact_plan(&node.cfg, &node.root, now_ms()), Err(St::WRONG_RUN)));
    }

    #[tokio::test]
    async fn fin_abuse_native_exhausted_sources_recover_accepted_checkpoint() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.take().unwrap();
        node.cfg.bootstrap_source = Some(volume.0.join("sources.cbor"));
        node.phase = Phase::Contact;
        node.deadline = Instant::now() + Duration::from_secs(10);
        let deadline = node.deadline;
        node.previous = Some(world.clone());
        node.no_more_targets();
        assert_eq!(node.deadline, deadline);
        assert_eq!(node.world.as_ref().unwrap().head, world.head);
        assert!(node.shared.lock().unwrap().adopted);
    }

    #[tokio::test]
    async fn m1drive_contact_ticks_retain_the_original_closure_worker_and_deadline() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.phase = Phase::Contact;
        node.previous = None;
        node.world = None;
        node.targets.clear();
        node.tried_dial = false;
        let deadline = node.deadline;
        node.schema_job = Some(tokio::spawn(std::future::pending()));
        let original = node.schema_job.as_ref().unwrap().id();
        for _ in 0..3 {
            node.dial_current();
            node.no_more_targets();
            assert_eq!(node.schema_job.as_ref().unwrap().id(), original);
            assert_eq!(node.deadline, deadline);
        }
        let job = node.schema_job.take().unwrap();
        job.abort();
        assert!(matches!(job.await, Err(error) if error.is_cancelled()));
    }

    #[test]
    fn publication_recovery_preserves_unreadable_candidate_and_ownership_proof() {
        let volume = TestVolume::new();
        let blobs = volume.0.join("blobs");
        let staged = volume.0.join("publication-new");
        std::fs::create_dir(&blobs).unwrap();
        std::fs::create_dir(&staged).unwrap();
        let bytes = b"published dependency";
        let name = hex::encode(cid(bytes));
        std::fs::write(staged.join(&name), bytes).unwrap();
        std::fs::hard_link(staged.join(&name), blobs.join(&name)).unwrap();
        let candidate = volume.0.join("candidate.cbor");
        let bundle = b"original candidate";
        let intent = json!({"committed":false, "names":[name],
            "candidate_sha256":hex::encode(cbor::sha256(bundle))}).to_string();
        let journal = volume.0.join("publication-blobs.json");
        std::fs::write(&journal, &intent).unwrap();
        std::os::unix::fs::symlink(volume.0.join("unavailable"), &candidate).unwrap();

        let result = recover_publication_blobs(&volume.0);
        assert!(blobs.join(&name).is_file(), "unreadable candidate lost its published dependency");
        assert!(result.is_err());
        assert_eq!(std::fs::read(&journal).unwrap(), intent.as_bytes());
        assert_eq!(std::fs::read(staged.join(&name)).unwrap(), bytes);

        std::fs::remove_file(&candidate).unwrap();
        std::fs::write(&candidate, bundle).unwrap();
        for damaged in [json!(17), json!("bad digest")] {
            let mut row: Json = serde_json::from_str(&intent).unwrap();
            row["candidate_sha256"] = damaged;
            std::fs::write(&journal, row.to_string()).unwrap();
            assert!(recover_publication_blobs(&volume.0).is_err());
            assert_eq!(std::fs::read(blobs.join(&name)).unwrap(), bytes);
            assert!(staged.join(&name).is_file() && journal.is_file());
        }
        std::fs::write(&journal, &intent).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert_eq!(std::fs::read(blobs.join(&name)).unwrap(), bytes);
        assert!(!journal.exists() && !staged.join(&name).exists());

        // An absent candidate or a readable different candidate still rolls
        // back exactly the allocation identified by its original staging link.
        for different in [Some(b"older".as_slice()), None] {
            if let Some(raw) = different {
                std::fs::write(&candidate, raw).unwrap();
            } else {
                std::fs::remove_file(&candidate).unwrap();
            }
            std::fs::create_dir(&staged).unwrap();
            if !blobs.join(&name).exists() {
                std::fs::write(blobs.join(&name), bytes).unwrap();
            }
            std::fs::hard_link(blobs.join(&name), staged.join(&name)).unwrap();
            std::fs::write(&journal, &intent).unwrap();
            recover_publication_blobs(&volume.0).unwrap();
            assert!(!journal.exists() && !staged.join(&name).exists() && !blobs.join(&name).exists());
        }
    }

    #[test]
    fn fin_abuse_native_blob_cleanup_journal_recovers_every_owned_name() {
        let volume = TestVolume::new();
        let blobs = volume.0.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let staging = volume.0.join("publication-new");
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::create_dir(staging.join("aa")).unwrap();
        std::fs::write(staging.join("bb"), b"owned").unwrap();
        std::fs::hard_link(staging.join("bb"), blobs.join("bb")).unwrap();
        let journal = volume.0.join("publication-blobs.json");
        std::fs::write(&journal, br#"{"committed":false,"names":["aa","bb"]}"#).unwrap();
        assert!(recover_publication_blobs(&volume.0).is_err());
        assert!(!blobs.join("bb").exists(), "one failed unlink cannot skip later owned blobs");
        assert!(journal.exists());
        std::fs::remove_dir(staging.join("aa")).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert!(!journal.exists());
        std::fs::write(blobs.join("cc"), b"committed").unwrap();
        std::fs::write(&journal, br#"{"committed":true,"names":["cc"]}"#).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert_eq!(std::fs::read(blobs.join("cc")).unwrap(), b"committed");
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::write(staging.join("dd"), b"owned").unwrap();
        std::fs::write(blobs.join("dd"), b"foreign immutable bytes").unwrap();
        std::fs::write(&journal, br#"{"committed":false,"names":["dd"]}"#).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert_eq!(std::fs::read(blobs.join("dd")).unwrap(), b"foreign immutable bytes");
    }

    #[test]
    fn rollback_retries_an_unavailable_destination_before_discarding_its_inode_proof() {
        let volume = TestVolume::new();
        let published = volume.0.join("blobs");
        let saved = volume.0.join("unavailable-blobs");
        let staging = volume.0.join("publication-new");
        let journal = volume.0.join("publication-blobs.json");
        std::fs::create_dir(&published).unwrap();
        std::fs::create_dir(&staging).unwrap();
        let name = hex::encode(cid(b"pending dependency"));
        std::fs::write(staging.join(&name), b"pending dependency").unwrap();
        std::fs::hard_link(staging.join(&name), published.join(&name)).unwrap();
        let intent = json!({"committed":false, "names":[name]}).to_string();
        std::fs::write(&journal, &intent).unwrap();

        std::fs::rename(&published, &saved).unwrap();
        assert!(recover_publication_blobs(&volume.0).is_err());
        assert!(staging.join(&name).is_file() && journal.is_file());
        std::fs::write(&published, b"volume unavailable").unwrap();
        let result = persist_publication_blobs(&volume.0, &[]);
        assert!(staging.join(&name).is_file(), "uncertain inode lookup consumed rollback proof");
        assert!(result.is_err());
        assert_eq!(std::fs::read(&journal).unwrap(), intent.as_bytes());
        std::fs::remove_file(&published).unwrap();
        std::fs::rename(saved, &published).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert!(!published.join(&name).exists() && !staging.join(&name).exists() && !journal.exists());
    }

    #[tokio::test]
    async fn fin_abuse_native_candidate_save_failure_recovers_new_blobs() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut world = node.world.unwrap();
        let owned = vec![0; 36];
        world.blobs_mut().insert(owned.clone(), b"new candidate".to_vec());
        let path = volume.0.join("candidate.cbor");
        std::fs::create_dir(&path).unwrap();
        assert!(persist_candidate_bundle(&volume.0, &world).is_err());
        assert!(!volume.0.join("blobs").join(hex::encode(&owned)).exists());
        assert!(volume.0.join("accepted-state.json").is_file());
        std::fs::remove_dir(&path).unwrap();
        persist_candidate_bundle(&volume.0, &world).unwrap();
        let journal = json!({"committed":false,"names":[hex::encode(&owned)],
            "candidate_sha256":hex::encode(cbor::sha256(&world.bundle))});
        std::fs::write(volume.0.join("publication-blobs.json"), journal.to_string()).unwrap();
        recover_publication_blobs(&volume.0).unwrap();
        assert!(volume.0.join("blobs").join(hex::encode(owned)).is_file());
    }

    #[test]
    fn immutable_blob_readback_sizes_its_buffer_to_the_checked_file() {
        let volume = TestVolume::new();
        // The 36 largest repeated pages in run 714 H55 have this wire length.
        let bytes = vec![0x53; 1_044_659];
        let dir = volume.0.join("blobs");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(hex::encode(cid(&bytes)));
        std::fs::write(&path, &bytes).unwrap();

        let read = read_contact_file(&path, BUNDLE_CAP).unwrap();
        assert_eq!(read, bytes);
        assert_eq!(read.capacity(), read.len());
    }

    #[test]
    fn fin_abuse_native_candidate_read_is_bounded_and_nofollow() {
        let volume = TestVolume::new();
        let path = volume.0.join("candidate.cbor");
        std::fs::write(&path, b"12345678901").unwrap();
        assert!(matches!(read_contact_file(&path, 10), Err(St::SIZE_LIMIT)));
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(volume.0.join("missing"), &path).unwrap();
        assert!(matches!(read_contact_file(&path, 10), Err(St::REFUSED_STATE)));
    }

    fn supervised_cfg(volume: &Path) -> Cfg {
        Cfg { role: Role::Participant, supervised_identity: true, identity_generation: None,
            volume: volume.into(), listen: None, api: "127.0.0.1:0".into(), bootstrap: None,
            bootstrap_source: None, bootstrap_cache: None, bootstrap_run_id: None,
            ready: None, deadline: Duration::from_secs(1), withhold: false, uncertified: false,
            test_probe: false, evil_gossip: None, seed_hex: None, root_hex: None, recontact_relays: false,
            admission_gate: false }
    }

    fn python_identity(volume: &Path) {
        let output = std::process::Command::new(std::env::var_os("PARALLAX_SCHEMA_PYTHON")
            .unwrap_or_else(|| "python3".into()))
            .args(["-c", "import sys; from mesh.identity.keys import NodeIdentity; NodeIdentity.start(sys.argv[1])"])
            .arg(volume).output().unwrap();
        assert!(output.status.success(), "Python identity producer failed");
    }

    #[tokio::test]
    async fn interrupted_history_write_retains_the_checkpoint_across_first_successor() {
        let volume = TestVolume::new();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let mut node = authority_node(&volume.0);
        let raw = round5_successor(&node);
        let previous = node.world.take().unwrap();
        let history = volume.0.join("head-history").join(format!("{}-{:020}.json",
            previous.floor.lineage_id, previous.floor.seq));
        let expected = std::fs::read(&history).unwrap();
        let pending = history.with_extension("tmp");
        std::fs::rename(&history, &pending).unwrap();
        write_synced(&pending, b"{").unwrap();

        // At restart the checkpoint is verified and loaded as previous. A
        // network bootstrap can offer a newer signed head as the first adoption.
        let served = previous.peer_records.keys().cloned().collect();
        node.previous = Some(previous.clone());
        node.phase = Phase::Contact;
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
        let successor = node.world.as_ref().unwrap();
        assert!(successor.floor.seq > previous.floor.seq);
        assert_eq!(std::fs::read(history).unwrap(), expected);
        assert!(!pending.exists());
        for (id, body) in previous.blobs.iter() {
            assert_eq!(&std::fs::read(volume.0.join("blobs").join(hex::encode(id))).unwrap(), body);
        }
    }

    #[tokio::test]
    async fn retention_only_prunes_history_under_its_committed_name() {
        let volume = TestVolume::new();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let mut node = authority_node(&volume.0);
        let previous = node.world.as_ref().unwrap().clone();
        let raw = round5_successor(&node);
        let served = previous.peer_records.keys().cloned().collect();
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
        let successor = node.world.as_ref().unwrap();
        assert!(successor.floor.seq > previous.floor.seq);
        let history = volume.0.join("head-history");
        let committed = history_path(&history, successor);
        let row = std::fs::read(&committed).unwrap();
        let earlier = history_path(&history, &previous);
        let mut legacy: Json = serde_json::from_slice(&std::fs::read(&earlier).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("head_cid");
        let legacy = legacy.to_string();
        atomic_write(&earlier, legacy.as_bytes()).unwrap();
        retain_closures(&volume.0, successor, None, &[]).unwrap();
        assert_eq!(std::fs::read(&earlier).unwrap(), legacy.as_bytes());

        // Recovery may start at the older checkpoint. A complete copy of
        // the successor row under another name does not belong to pruning.
        let misplaced = history.join(format!("{}-{:020}.json",
            successor.floor.lineage_id, successor.floor.seq + 1));
        for path in [committed.with_extension("tmp"), misplaced] {
            std::fs::rename(&committed, &path).unwrap();
            let result = retain_closures(&volume.0, &previous, None, &[]);
            assert!(path.is_file(), "retention removed an unrecognized history file");
            assert!(result.is_err());
            assert_eq!(std::fs::read(&path).unwrap(), row);
            std::fs::rename(&path, &committed).unwrap();
        }
        retain_closures(&volume.0, &previous, None, &[]).unwrap();
        assert!(!committed.exists());
        assert!(history_path(&history, &previous).is_file());
    }

    #[tokio::test]
    async fn checkpoint_history_recovery_preserves_committed_and_unrecognized_entries() {
        let volume = TestVolume::new();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let node = authority_node(&volume.0);
        let previous = node.world.as_ref().unwrap();
        let dir = volume.0.join("head-history");
        let path = history_path(&dir, previous);
        let pending = path.with_extension("tmp");
        let original = std::fs::read(&path).unwrap();
        let mut legacy: Json = serde_json::from_slice(&original).unwrap();
        legacy.as_object_mut().unwrap().remove("head_cid");
        let legacy = legacy.to_string();
        atomic_write(&path, legacy.as_bytes()).unwrap();
        write_synced(&pending, b"{").unwrap();
        let unrelated = dir.join("operator.tmp");
        write_synced(&unrelated, b"unrecognized").unwrap();
        recover_checkpoint_history(&volume.0, previous).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), legacy.as_bytes());
        assert!(!pending.exists());
        assert!(retain_closures(&volume.0, previous, None, &[]).is_err());
        assert_eq!(std::fs::read(unrelated).unwrap(), b"unrecognized");

        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&pending).unwrap();
        assert!(recover_checkpoint_history(&volume.0, previous).is_err());
        assert!(pending.is_dir() && !path.exists());
        std::fs::remove_dir(&pending).unwrap();
        recover_checkpoint_history(&volume.0, previous).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[tokio::test]
    async fn blob_retention_only_prunes_committed_cid_files() {
        let volume = TestVolume::new();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        let dir = volume.0.join("blobs");
        let stale = hex::encode(cid(b"obsolete body"));
        for name in ["deadbeef".to_owned(), "00".repeat(36), stale.to_uppercase()] {
            let entry = dir.join(name);
            write_synced(&entry, b"unrecognized").unwrap();
            let result = retain_closures(&volume.0, world, None, &[]);
            assert!(entry.is_file(), "retention deleted {}", entry.display());
            assert!(result.is_err());
            assert_eq!(std::fs::read(&entry).unwrap(), b"unrecognized");
            std::fs::remove_file(entry).unwrap();
        }
        let path = dir.join(stale);
        let retained = world.blobs.keys().next().unwrap();
        let target = dir.join(hex::encode(retained));
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(retain_closures(&volume.0, world, None, &[]).is_err());
        assert_eq!(std::fs::read_link(&path).unwrap(), target);
        std::fs::remove_file(&path).unwrap();
        write_synced(&path, b"obsolete body").unwrap();
        retain_closures(&volume.0, world, None, &[]).unwrap();
        assert!(!path.exists());
        assert_eq!(std::fs::read(target).unwrap(), world.blobs[retained]);
    }

    #[tokio::test]
    async fn interrupted_blob_write_is_recovered_before_next_adoption() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap();
        persist_blobs(&volume.0, world).unwrap();
        let dir = volume.0.join("blobs");
        let pending = dir.join(hex::encode(cid(b"previous closure"))).with_extension("tmp");
        let holder = open_blob_volume(&volume.0).unwrap();
        write_synced(&pending, b"incomplete").unwrap();
        assert!(open_blob_volume(&volume.0).is_err());
        assert!(pending.is_file());
        drop(holder);
        let foreign = dir.join("operator.tmp");
        write_synced(&foreign, b"unrecognized").unwrap();
        let _holder = open_blob_volume(&volume.0).unwrap();
        assert!(!pending.exists());
        assert!(retain_closures(&volume.0, world, None, &[]).is_err());
        assert!(foreign.is_file());
        std::fs::remove_file(foreign).unwrap();
        retain_closures(&volume.0, world, None, &[]).unwrap();
        for (key, raw) in world.blobs.iter() {
            assert_eq!(&std::fs::read(dir.join(hex::encode(key))).unwrap(), raw);
        }
    }

    #[test]
    fn identity_flock_preserves_exclusive_ownership_and_rejects_symlinks() {
        use std::os::unix::fs::symlink;
        let volume = TestVolume::new();
        let path = &volume.0;
        let held = identity_lock(path, "writer", false).unwrap();
        let error = identity_lock(path, "writer", true).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
        symlink(path.join("writer"), path.join("alias")).unwrap();
        for nonblocking in [false, true] {
            assert_eq!(identity_lock(path, "alias", nonblocking).unwrap_err().raw_os_error(),
                       Some(libc::ELOOP));
        }
        std::thread::scope(|scope| {
            let (started, waiting) = std::sync::mpsc::channel();
            let waiter = scope.spawn(move || {
                started.send(()).unwrap();
                identity_lock(path, "writer", false).unwrap()
            });
            waiting.recv().unwrap();
            drop(held);
            let next = waiter.join().unwrap();
            assert_eq!(identity_lock(path, "writer", true).unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
            drop(next);
            assert!(identity_lock(path, "writer", true).is_ok());
        });
    }

    #[test]
    fn m1drive_supervised_identity_uses_original_python_key_counter_and_generation() {
        let volume = TestVolume::new();
        python_identity(&volume.0);
        let mut cfg = supervised_cfg(&volume.0);
        let (seed, seq) = load_seed(&mut cfg);
        assert_eq!(seq, 1);
        assert_eq!(cfg.identity_generation, Some(1));
        assert!(!volume.0.join("peer.seq").exists());
        let key = std::fs::read(volume.0.join("node.key")).unwrap();
        persist_peer_sequence(&cfg, &seed, seq, 9).unwrap();
        assert_eq!(supervised_identity(&volume.0).unwrap(), (seed, 9, 1));
        assert_eq!(std::fs::read(volume.0.join("node.key")).unwrap(), key);
        // The original Python reader consumes native's counter without format
        // conversion. A new supervisor fences the old child's sequence writer.
        python_identity(&volume.0);
        assert_eq!(supervised_identity(&volume.0).unwrap(), (seed, 9, 2));
        assert!(persist_peer_sequence(&cfg, &seed, 9, 10).is_err());
        assert_eq!(supervised_identity(&volume.0).unwrap(), (seed, 9, 2));
        let publisher = identity_lock(&volume.0, ".native-identity.lock", true).unwrap();
        assert!(identity_lock(&volume.0, ".native-identity.lock", true).is_err());
        drop(publisher);
        assert!(identity_lock(&volume.0, ".native-identity.lock", true).is_ok());
    }

    #[test]
    fn schema_page_batch_allocates_only_its_exact_wire_size() {
        let context = json!({"operation":"validate-batch"});
        let entries = (0..5).map(|i| cbor::map(&[
            ("record", Value::Text("block-state-page".into())),
            ("value", Value::Bytes(vec![i; 900_000])),
            ("historical_root", Value::Bool(false)),
        ])).collect();
        let raw = schema_batch_bytes(&context, entries).unwrap().unwrap();
        assert_eq!(raw.capacity(), raw.len());

        let page = vec![0xa5; 1 << 20];
        let original = page.as_ptr();
        let entry = schema_batch_entry("block-state-page", page, true);
        assert_eq!(entry.get("value").unwrap().bytes().unwrap().as_ptr(), original);
        assert!(schema_batch_bytes(&context, vec![entry; 12]).unwrap().is_none());
    }

    #[test]
    fn m1drive_binary_schema_bridge_retains_bytes_and_closed_framing() {
        let raw = encode(&Value::Array(vec![])).unwrap();
        let request = json!({"operation":"validate-batch", "route_spec":null,
            "entries":[{"record":"orders", "value":hex::encode(&raw), "historical_root":false}]});
        let bytes = schema_bridge_bytes(&request).unwrap();
        let decoded = decode(&bytes).unwrap();
        assert!(!decoded.has("route_spec"));
        assert_eq!(decoded.get("entries").unwrap().array().unwrap()[0]
            .get("value").unwrap().bytes().unwrap(), raw);
        let mut context = request.clone();
        context.as_object_mut().unwrap().remove("entries");
        let entries = decoded.get("entries").unwrap().array().unwrap().to_vec();
        assert_eq!(schema_batch_bytes(&context, entries.clone()).unwrap(), Some(bytes));
        assert_eq!(schema_batch_bytes(&request, entries), Err(St::RECORD_REJECTED));
        // Non-text bulk data remains byte-for-byte identical to the original
        // bridge encoding, without constructing its large intermediate hex.
        let raw_page = vec![0xff; 512 << 10];
        let legacy = json!({"operation":"validate-batch", "entries":[{
            "record":"block-state-page", "value":hex::encode(&raw_page), "historical_root":false}]});
        let binary = vec![cbor::map(&[("record",Value::Text("block-state-page".into())),
            ("value",Value::Bytes(raw_page)), ("historical_root",Value::Bool(false))])];
        assert_eq!(schema_batch_bytes(&json!({"operation":"validate-batch"}),binary).unwrap(),
            Some(schema_bridge_bytes(&legacy).unwrap()));
        let mut malformed = request;
        malformed["entries"][0]["unknown"] = Json::Null;
        assert_eq!(schema_bridge_bytes(&malformed), Err(St::RECORD_REJECTED));
        malformed["entries"][0].as_object_mut().unwrap().remove("unknown");
        malformed["entries"][0]["route_spec"] = Json::Null;
        assert_eq!(schema_bridge_bytes(&malformed), Err(St::RECORD_REJECTED));
        // Framing refusal occurs before starting any schema child.
        assert_eq!(python_request_status(vec![0; (12 << 20)+1], Duration::from_secs(1)),
            Err(St::REFUSED_LIMIT));
    }

    #[test]
    #[cfg(unix)]
    fn m1drive_schema_worker_revalidates_refusals_and_reaps_original_child() {
        use std::process::{Command, Stdio};
        let request = json!({"operation":"validate-batch", "entries":[{
            "record":"orders", "value":hex::encode(encode(&Value::Array(vec![])).unwrap()),
            "historical_root":false}]});
        let valid = schema_bridge_bytes(&request).unwrap();
        let mut changed = request;
        changed["entries"][0]["record"] = Json::String("unknown-descriptor".into());
        let bad = schema_bridge_bytes(&changed).unwrap();
        let mut worker = SchemaWorker::start(SchemaWorker::config()).unwrap();
        let pid = worker.child.id();
        for (bytes, status) in [(&valid, St::OK), (&bad, St::RECORD_REJECTED), (&valid, St::OK)] {
            assert_eq!(worker.exchange(bytes, Instant::now()+Duration::from_secs(3)), Ok(status));
            assert_eq!(worker.child.id(), pid);
            assert!(worker.child.try_wait().unwrap().is_none());
        }
        drop(worker);
        let absent = |pid: u32| !Command::new("kill").args(["-0", &pid.to_string()])
            .stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap().success();
        assert!(absent(pid));
        // A genuine cold worker cannot return a verdict inside this original
        // millisecond. No renewed read or late response may escape the cap.
        let mut slow = SchemaWorker::start(SchemaWorker::config()).unwrap();
        let slow_pid = slow.child.id();
        let started = Instant::now();
        assert_eq!(slow.exchange(&valid, started+Duration::from_millis(1)), Err(St::RETRY_UNAVAILABLE));
        drop(slow);
        assert!(absent(slow_pid));
        // A dead child is a refusal, never a retained successful status.
        let mut dead = SchemaWorker::start(SchemaWorker::config()).unwrap();
        let dead_pid = dead.child.id();
        dead.child.kill().unwrap();
        dead.child.wait().unwrap();
        assert_eq!(dead.exchange(&valid, Instant::now()+Duration::from_secs(3)), Err(St::REFUSED_STATE));
        drop(dead);
        assert!(absent(dead_pid));
        assert_eq!(python_batch_status(vec![0; (12<<20)+1], Duration::from_secs(1), false), Err(St::REFUSED_LIMIT));
    }

    #[tokio::test]
    async fn restarted_participant_wakes_reader_after_interrupted_head_notification() {
        use std::os::unix::fs::MetadataExt;
        let volume = TestVolume::new();
        let pending = volume.0.join(format!(".head-available.{}.tmp", std::process::id()));
        let marker = volume.0.join("head-available");
        // Exact on-disk state after exit between create_new and rename.
        std::fs::File::create_new(&pending).unwrap();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let mut node = authority_node(&volume.0);
        node.cfg.role = Role::Participant;
        std::fs::write(&marker, b"earlier notification").unwrap();
        let original = std::fs::File::open(&marker).unwrap();
        node.shared.lock().unwrap().adopted = false;
        node.sync_shared();
        let shared = node.shared.lock().unwrap();
        assert!(shared.adopted);
        assert_eq!(shared.head_hex, hex::encode(&node.world.as_ref().unwrap().head));
        assert_ne!(original.metadata().unwrap().ino(), marker.metadata().unwrap().ino(),
            "the participant served the adopted head without replacing the reader's marker");
        assert!(!pending.exists());
    }

    #[test]
    fn head_notification_preserves_unrecognized_pending_entries() {
        let volume = TestVolume::new();
        let _publisher = open_blob_volume(&volume.0).unwrap();
        let pending = volume.0.join(format!(".head-available.{}.tmp", std::process::id()));
        let marker = volume.0.join("head-available");
        std::fs::write(&pending, b"not a notification").unwrap();
        notify_head_available(&volume.0);
        assert_eq!(std::fs::read(&pending).unwrap(), b"not a notification");
        assert!(!marker.exists());
        std::fs::remove_file(&pending).unwrap();
        std::fs::create_dir(&pending).unwrap();
        notify_head_available(&volume.0);
        assert!(pending.is_dir());
        assert!(!marker.exists());
    }

    #[tokio::test]
    async fn participant_notifies_only_after_the_adopted_api_changes() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.cfg.role = Role::Participant;
        let marker = volume.0.join("head-available");
        node.shared.lock().unwrap().head_hex.clear();
        assert!(!marker.exists());
        node.sync_shared();
        let expected = hex::encode(&node.world.as_ref().unwrap().head);
        assert_eq!(node.shared.lock().unwrap().head_hex, expected);
        assert!(marker.is_file());
        std::fs::remove_file(&marker).unwrap();
        node.sync_shared();
        assert!(!marker.exists(), "an unchanged served head must not wake the reader");
        // A fully validated world can promote the very same bootstrap head.
        node.shared.lock().unwrap().adopted = false;
        node.sync_shared();
        assert!(node.shared.lock().unwrap().adopted && marker.is_file());
    }

    #[tokio::test]
    async fn accepted_routing_snapshots_share_immutable_closure_until_candidate_edit() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.insert_routes();
        let accepted = node.world.as_ref().unwrap();
        let routed = node.swarm.behaviour().dial_guard.world.as_ref().unwrap();
        assert!(Arc::ptr_eq(&accepted.bundle, &routed.bundle));
        let key = cid(&accepted.genesis);
        assert_eq!(accepted.blobs[&key].as_ptr(), routed.blobs[&key].as_ptr(),
            "routing a verified head copied its immutable closure");
        let mut candidate = routed.clone();
        candidate.blobs_mut().remove(&key);
        assert!(!candidate.blobs.contains_key(&key));
        assert_eq!(routed.blobs[&key], accepted.genesis);
        assert_eq!(accepted.blobs[&key], accepted.genesis);
    }

    #[tokio::test]
    async fn regenerating_exact_serving_bundle_preserves_shared_physical_pages() {
        let volume = TestVolume::new();
        let mut served = authority_node(&volume.0).world.unwrap();
        regenerate_bundle(&mut served).unwrap();
        let previous = served.clone();
        regenerate_bundle(&mut served).unwrap();
        assert_eq!(served.bundle, previous.bundle);
        assert!(Arc::ptr_eq(&served.blobs, &previous.blobs));

        // A retained body outside the new signed inventory must still be
        // removed from this serving head, without changing the older reader.
        let extra = b"superseded closure body".to_vec();
        let key = cid(&extra);
        served.blobs_mut().insert(key.clone(), extra.clone());
        let older = served.clone();
        regenerate_bundle(&mut served).unwrap();
        assert!(!served.blobs.contains_key(&key));
        assert_eq!(older.blobs[&key], extra);
        assert_eq!(served.bundle, previous.bundle);

        // Reconstruct an absent signed root from the actual World bytes.
        let genesis = cid(&served.genesis);
        served.blobs_mut().remove(&genesis);
        let incomplete = served.clone();
        regenerate_bundle(&mut served).unwrap();
        assert_eq!(served.blobs[&genesis], served.genesis);
        assert!(!incomplete.blobs.contains_key(&genesis));
        assert_eq!(served.bundle, previous.bundle);
    }

    #[test]
    fn interrupted_private_mirror_never_overwrites_the_visible_inode() {
        let volume = TestVolume::new();
        let path = volume.0.join("accepted.cbor");
        let pending = path.with_extension("tmp");
        std::fs::write(&path, b"original").unwrap();
        std::fs::hard_link(&path, &pending).unwrap();
        stage_adoption_mirror(&path, b"next").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        // A new process can replace interrupted private work without ever
        // selecting its partial bytes as the live accepted bundle.
        stage_adoption_mirror(&path, b"verified successor").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        commit_adoption_mirror(&path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"verified successor");
        std::os::unix::fs::symlink(&path, &pending).unwrap();
        assert!(stage_adoption_mirror(&path, b"unverified").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"verified successor");
    }

    #[tokio::test]
    async fn history_retention_overlaps_private_mirrors_before_the_adopted_api_changes() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        node.cfg.role = Role::Participant;
        let previous = node.world.as_ref().unwrap();
        let history = volume.0.join("head-history");
        std::fs::create_dir_all(&history).unwrap();
        let slow = history_path(&history, previous);
        write_history_row(&slow, previous).unwrap();
        let row = std::fs::read(&slow).unwrap();
        std::fs::remove_file(&slow).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(&slow).status().unwrap().success());
        let accepted = volume.0.join("accepted.cbor");
        let current = volume.0.join("world.cbor");
        let old = (std::fs::read(&accepted).ok(), std::fs::read(&current).ok());
        let prior_api = node.shared.lock().unwrap().head_hex.clone();
        let shared = node.shared.clone();
        let raw = round5_successor(&node);
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let served = previous.peer_records.keys().cloned().collect();
        let staged = std::thread::scope(|workers| {
            let observer = workers.spawn(|| {
                let end = Instant::now() + Duration::from_secs(2);
                let pending = current.with_extension("tmp");
                while !pending.is_file() && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(5));
                }
                let staged = accepted.with_extension("tmp").is_file() && pending.is_file();
                let visible = (std::fs::read(&accepted).ok(), std::fs::read(&current).ok());
                let api = shared.lock().unwrap().head_hex.clone();
                std::fs::write(&slow, row).unwrap();
                assert_eq!(visible, old);
                assert_eq!(api, prior_api);
                staged
            });
            node.warmed_received_bundle_from(raw, served, Some(node.local), node.peer_env.clone(), true);
            observer.join().unwrap()
        });
        assert!(staged, "accepted mirror writes waited for the slow original history row");
        let world = node.world.as_ref().unwrap();
        assert_eq!(std::fs::read(&accepted).unwrap(), *world.bundle);
        assert_eq!(std::fs::read(&current).unwrap(), *world.bundle);
        assert_eq!(node.shared.lock().unwrap().head_hex, hex::encode(&world.head));
        assert!(volume.0.join("head-available").exists());
    }

    #[tokio::test]
    async fn adoption_stages_checkpoint_while_original_closure_is_pending() {
        let source = TestVolume::new();
        let world = authority_node(&source.0).world.unwrap();
        let volume = TestVolume::new();
        let checkpoint = volume.0.join("accepted-state.json");
        let dir = volume.0.join("blobs");
        std::fs::create_dir(&dir).unwrap();
        let mut original = world.blobs.keys();
        let first = dir.join(hex::encode(original.next().unwrap())).with_extension("tmp");
        let corrupt = dir.join(hex::encode(original.last().unwrap()));
        std::fs::write(&corrupt, b"damaged closure").unwrap();
        assert!(std::process::Command::new("mkfifo").arg(&first).status().unwrap().success());
        std::thread::scope(|threads| {
            let writer = threads.spawn(|| persist_adoption(&volume.0, &world));
            let end = Instant::now() + Duration::from_secs(2);
            let staged = checkpoint.with_extension("tmp");
            while !staged.is_file() && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(5));
            }
            let overlapped = staged.is_file();
            let visible = checkpoint.exists();
            let _reader = std::fs::OpenOptions::new().read(true).write(true).open(&first).unwrap();
            assert!(writer.join().unwrap().is_err());
            assert!(overlapped, "checkpoint encoding and sync waited for the original blob writer");
            assert!(!visible && !checkpoint.exists());
        });
        assert!(!checkpoint.with_extension("tmp").exists());
        std::fs::remove_file(corrupt).unwrap();
        // The FIFO used for the deliberately blocked file cannot supply a blob.
        let first_path = dir.join(hex::encode(world.blobs.keys().next().unwrap()));
        if first_path.exists() { std::fs::remove_file(first_path).unwrap(); }
        if first.exists() { std::fs::remove_file(first).unwrap(); }
        persist_adoption(&volume.0, &world).unwrap();
        let state: Json = serde_json::from_slice(&std::fs::read(checkpoint).unwrap()).unwrap();
        assert_eq!(state["bundle_hex"], hex::encode(&world.bundle));
        assert_eq!(state["floor"], floor_json(&world.floor));
        assert_eq!(state["served_by"], json!(world.served_by.iter().map(hex::encode).collect::<Vec<_>>()));
        for (cid, raw) in world.blobs.iter() {
            assert_eq!(std::fs::read(dir.join(hex::encode(cid))).unwrap(), *raw);
        }
    }

    #[tokio::test]
    async fn adoption_prepares_independent_closure_files_before_its_directory_barrier() {
        let source = TestVolume::new();
        let node = authority_node(&source.0);
        let world = node.world.unwrap();
        let names: Vec<_> = world.blobs.keys().map(hex::encode).collect();
        assert!(names.len() >= 8);
        let volume = TestVolume::new();
        let dir = volume.0.join("blobs");
        std::fs::create_dir(&dir).unwrap();
        let first = dir.join(&names[0]).with_extension("tmp");
        assert!(std::process::Command::new("mkfifo").arg(&first).status().unwrap().success());
        // This independent failure must still prevent the adoption checkpoint.
        std::fs::create_dir(dir.join(names.last().unwrap()).with_extension("tmp")).unwrap();
        std::thread::scope(|workers| {
            let writer = workers.spawn(|| persist_blobs(&volume.0, &world));
            let other = dir.join(&names[names.len().div_ceil(4)]);
            let end = Instant::now() + Duration::from_secs(2);
            while !other.is_file() && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(5));
            }
            let prepared = other.is_file();
            let _reader = std::fs::OpenOptions::new().read(true).write(true).open(&first).unwrap();
            assert!(writer.join().unwrap().is_err());
            assert!(prepared, "one blocked sync serialized independent signed closure files");
            assert!(!volume.0.join("accepted-state.json").exists());
        });
    }

    #[tokio::test]
    async fn m1drive_blob_batch_failure_never_advances_checkpoint_and_corruption_refuses() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut world = node.world.unwrap();
        *world.blobs_mut() = [b"first staged body".to_vec(), b"second staged body".to_vec()]
            .into_iter().map(|raw| (cid(&raw),raw)).collect();
        let names: Vec<_> = world.blobs.keys().map(hex::encode).collect();
        let dir = volume.0.join("blobs");
        std::fs::create_dir_all(&dir).unwrap();
        let obstruction = dir.join(&names[1]).with_extension("tmp");
        std::fs::create_dir(&obstruction).unwrap();
        let before = std::fs::read(volume.0.join("accepted-state.json")).ok();
        assert!(persist_blobs(&volume.0, &world).is_err());
        assert!(dir.join(&names[0]).is_file());
        assert!(!dir.join(&names[1]).exists());
        assert_eq!(std::fs::read(volume.0.join("accepted-state.json")).ok(), before);
        std::fs::remove_dir(obstruction).unwrap();
        persist_blobs(&volume.0, &world).unwrap();
        for (c, raw) in world.blobs.iter() {
            assert_eq!(std::fs::read(dir.join(hex::encode(c))).unwrap(), *raw);
        }
        std::fs::write(dir.join(&names[0]), b"corrupt persisted bytes").unwrap();
        assert!(persist_blobs(&volume.0, &world).is_err());
        assert_eq!(std::fs::read(volume.0.join("accepted-state.json")).ok(), before);
    }

    #[test]
    fn m1drive_supervised_identity_never_initializes_lost_or_foreign_state() {
        let volume = TestVolume::new();
        python_identity(&volume.0);
        let key = std::fs::read(volume.0.join("node.key")).unwrap();
        let state = std::fs::read(volume.0.join("node.seq")).unwrap();
        std::fs::remove_file(volume.0.join("node.seq")).unwrap();
        assert!(supervised_identity(&volume.0).is_err());
        assert!(!volume.0.join("node.seq").exists());
        atomic_write(&volume.0.join("node.seq"), &state).unwrap();
        let mut wrong = key.clone();
        wrong[67] ^= 1;
        atomic_write(&volume.0.join("node.key"), &wrong).unwrap();
        assert_eq!(supervised_identity(&volume.0), Err(St::CERT_INVALID));
        atomic_write(&volume.0.join("node.key"), &key).unwrap();
        atomic_write(&volume.0.join("node.seq"), &encode(&cbor::map(&[
            ("peer_id", Value::Bytes(peer_id(&pubkey_of_seed(&[9; 32])))),
            ("last_seq", Value::Uint(1)),
        ])).unwrap()).unwrap();
        assert_eq!(supervised_identity(&volume.0), Err(St::CERT_INVALID));
        atomic_write(&volume.0.join("node.seq"), &state).unwrap();
        atomic_write(&volume.0.join("launch_generation"), b"0").unwrap();
        assert!(supervised_identity(&volume.0).is_err());
        assert!(!volume.0.join("peer.seq").exists());
    }

    #[test]
    fn blackout_recontact_is_selected_by_the_accepted_run_object() {
        let sealed = cbor::map(&[(
            "legacy_trunk_home",
            cbor::map(&[("outage", cbor::map(&[("relay_loss_wait_s", Value::Uint(3600))]))]),
        )]);
        assert!(run_object_seals_relay_loss_wait(&sealed));
        for other in [
            cbor::map(&[]),
            cbor::map(&[("legacy_trunk_home", cbor::map(&[]))]),
            cbor::map(&[("legacy_trunk_home", cbor::map(&[("outage", cbor::map(&[]))]))]),
            cbor::map(&[(
                "legacy_trunk_home",
                cbor::map(&[("outage", cbor::map(&[("relay_loss_wait_s", Value::Uint(0))]))]),
            )]),
            cbor::map(&[(
                "legacy_trunk_home",
                cbor::map(&[("outage", cbor::map(&[("relay_loss_wait_s", Value::Text("3600".into()))]))]),
            )]),
        ] {
            assert!(!run_object_seals_relay_loss_wait(&other));
        }
        // the accepted world of the test fixture seals no outage block: no recontact without the flag
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        assert!(!world_seals_relay_loss_wait(node.world.as_ref().unwrap()));
    }

    #[tokio::test]
    async fn s24_expired_peerstore_falls_back_to_bootstrap_pin() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap().clone();
        let relay_pid = node.local;
        let addr: Multiaddr = "/ip4/127.0.0.1/tcp/40123".parse().unwrap();
        let pinned_str = format!("{addr}/p2p/{relay_pid}");
        let pinned_addr: Multiaddr = pinned_str.parse().unwrap();
        node.cfg.role = Role::Participant;
        node.cfg.bootstrap_source = None;
        node.cfg.bootstrap_cache = None;
        node.cfg.bootstrap = Some(pinned_str);
        let now = now_ms();
        let (plan, _) = contact_plan(&node.cfg, &node.root, now).unwrap();
        assert_eq!(plan.sources.len(), 1);
        // Normal restart (peerstore records still valid): uses peerstore targets.
        let fresh_targets = select_startup_targets(&node.cfg, Some(&world), &node.root, &node.capacity, &plan, now);
        assert!(!fresh_targets.is_empty());
        // Post-blackout restart (> 600 s later, all peerstore peer-records expired):
        // must fall back to the pinned --bootstrap target instead of returning empty.
        let after_blackout = now + 15 * 60 * 1000;
        let post_targets = select_startup_targets(
            &node.cfg,
            Some(&world),
            &node.root,
            &node.capacity,
            &plan,
            after_blackout,
        );
        assert_eq!(post_targets, vec![(relay_pid, pinned_addr)]);
        // Without --bootstrap, expired peerstore still yields empty targets (inert).
        node.cfg.bootstrap = None;
        let (empty_plan, _) = contact_plan(&node.cfg, &node.root, now).unwrap();
        let no_boot_targets = select_startup_targets(
            &node.cfg,
            Some(&world),
            &node.root,
            &node.capacity,
            &empty_plan,
            after_blackout,
        );
        assert!(no_boot_targets.is_empty());
    }

    /// The files a node leaves on its volume, read back as its start reads them,
    /// after the relay it had the accepted bundle from renewed its peer record
    /// and no head was accepted since: the peer cache is ahead of the bundle.
    #[tokio::test]
    async fn real4_accepted_bundle_is_read_back_when_the_cache_holds_a_newer_server_record() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let checkpoint = accepted_state(&volume.0);
        let floor = load_floor(&volume.0, checkpoint.as_ref());
        let (stored, servers) = accepted_bundle(&volume.0, checkpoint.as_ref()).unwrap();
        let server = hex::decode(&servers[0]).unwrap();
        assert_eq!(server, peer_id(&pubkey_of_seed(&[2; 32])));
        let mut cache = verified_peerstore(&volume.0);
        let accepted_with = cache[&server].clone();
        let mut body = open_body(&accepted_with).unwrap();
        let t = now_ms();
        put_map(&mut body, "seq", 2.into()).unwrap();
        put_map(&mut body, "time_unix_ms", t.into()).unwrap();
        put_map(&mut body, "expiry_unix_ms", (t + 600_000).into()).unwrap();
        let newer = sign("peer-record", &body, &[2; 32]).unwrap();
        cache.insert(server.clone(), newer.clone());
        save_peerstore(&volume.0, &cache);

        let raw = restore_local_bundle(&stored, &volume.0).unwrap_or_else(|e| panic!("{}", e.detail));
        let head_time = open_body(decode(&raw).unwrap().get("control_head").unwrap().bytes().unwrap())
            .unwrap().get("time_unix_ms").unwrap().uint().unwrap();
        let served: BTreeSet<Vec<u8>> = servers.iter().map(|s| hex::decode(s).unwrap()).collect();
        warm_bundle(&raw, &node.root, &volume.0).unwrap();
        let read = |input| adopt_bundle(
            input, &node.root, head_time, &node.capacity, &served, floor.as_ref(),
            &mut EquivocationTracker::default(), &mut Vec::new(), &volume.0,
            &verified_peerstore(&volume.0), None, &server, None,
        );
        // The same bytes from a server (and what a start did with them before):
        // a server that presents an older record of itself is refused.
        let refused = read(AdoptionInput::Wire(&raw)).err().expect("an older server record was accepted");
        assert_eq!((refused.status, refused.detail.as_str()), (St::SEQ_REGRESSION, "server sequence"));
        // Read back at start: the bundle as it was accepted.
        let world = read(AdoptionInput::Restored(&raw))
            .unwrap_or_else(|e| panic!("the accepted bundle cannot be read back: {}: {}", e.status, e.detail));
        assert!(world.validated.is_some());
        assert_eq!(world.peer_records[&server], accepted_with);
        // A fork at the cached sequence is not excused.
        put_map(&mut body, "load_ppm", 7.into()).unwrap();
        let fork = sign("peer-record", &body, &[2; 32]).unwrap();
        let mut forked = decode(&raw).unwrap();
        put_map(&mut forked, "peer_records", Value::Array(world.peer_records.iter()
            .map(|(hs, env)| Value::Bytes(if hs == &server { fork.clone() } else { env.clone() })).collect())).unwrap();
        let forked = encode(&forked).unwrap();
        assert!(read(AdoptionInput::Restored(&forked)).is_err());
        // Adopting the bundle that was read back never lowers the cache.
        node.world = None;
        node.finish_adopt(world);
        assert_eq!(verified_peerstore(&volume.0)[&server], newer);
    }

    #[tokio::test]
    async fn s25_valid_peerstore_never_uses_bootstrap_fallback() {
        let volume = TestVolume::new();
        let mut node = authority_node(&volume.0);
        let world = node.world.as_ref().unwrap().clone();
        let relay_pid = node.local;
        let sentinel_addr: Multiaddr = format!("/ip4/127.0.0.1/tcp/49999/p2p/{relay_pid}").parse().unwrap();
        node.cfg.role = Role::Participant;
        node.cfg.bootstrap_source = None;
        node.cfg.bootstrap_cache = None;
        node.cfg.bootstrap = Some(sentinel_addr.to_string());
        let now = now_ms();
        let (plan, _) = contact_plan(&node.cfg, &node.root, now).unwrap();
        let fresh_targets = select_startup_targets(&node.cfg, Some(&world), &node.root, &node.capacity, &plan, now);
        assert!(!fresh_targets.is_empty());
        assert!(
            fresh_targets.iter().all(|(_, a)| a != &sentinel_addr),
            "normal restart with valid peerstore must not dial --bootstrap fallback"
        );
    }

    #[tokio::test]
    async fn s72_t1_node_adoption_persistence_and_succession_with_genesis_set() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let orig_world = node.world.as_ref().unwrap().clone();
        // 1. Adopting a set_seq == 1 bundle captures and persists genesis_relay_set.
        assert!(
            orig_world.genesis_relay_set.is_some(),
            "set_seq == 1 adoption must capture genesis_relay_set"
        );
        let gen0_set = orig_world.genesis_relay_set.clone().unwrap();
        let persisted_bytes = std::fs::read(volume.0.join("world.cbor")).unwrap();
        assert!(!persisted_bytes.is_empty());

        // 2. Build a valid successor head whose relay_set advances to set_seq == 2,
        //    adopt it on top of orig_world (so genesis_relay_set carries over), regenerate
        //    and persist world.cbor, then cold-reload with previous = None (restart / late connect).
        let succ_raw = {
            use std::io::Write;
            use std::process::{Command, Stdio};
            let script = concat!(
                "import sys; from mesh.wire import cbor, envelope; from mesh.wire.ids import cid; ",
                "from tests.dyn.x2.world import next_head, repack, seed_of; ",
                "b=cbor.decode(bytes.fromhex(sys.stdin.read())); ",
                "blobs={d['cid']:d['bytes'] for d in b['dependencies']}; ",
                "w={'bundle':cbor.encode(b),'head':b['control_head'],'pointer':b['head_pointer'],'blobs':blobs}; ",
                "w2=next_head(w); ",
                "hbody=dict(envelope.open_envelope(w2['head'])['_body']); ",
                "rs_old=envelope.open_envelope(w2['blobs'][hbody['relay_set_cid']])['_body']; ",
                "rs_new_body=dict(rs_old, set_seq=2); ",
                "rs_new=envelope.sign('relay-set', rs_new_body, seed_of(91)); ",
                "w2['blobs'][cid(rs_new)]=rs_new; ",
                "hbody['relay_set_cid']=cid(rs_new); ",
                "hb=dict(cbor.decode(w2['blobs'][hbody['head_bundle_cid']])); ",
                "hb['snapshot_commitments']=dict(hb['snapshot_commitments'], relay_set_cid=cid(rs_new)); ",
                "hb_raw=cbor.encode(hb); w2['blobs'][cid(hb_raw)]=hb_raw; ",
                "hbody['head_bundle_cid']=cid(hb_raw); ",
                "h2=envelope.sign('control-head', hbody, seed_of(91)); ",
                "pbody=dict(envelope.open_envelope(w2['pointer'])['_body'], head_cid=cid(h2)); ",
                "w2['head']=h2; w2['pointer']=envelope.sign('head-pointer', pbody, seed_of(91)); ",
                "print(repack(w2)['bundle'].hex())"
            );
            let mut child = Command::new("uv")
                .args(["run", "--extra", "dev", "python", "-c", script])
                .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .take()
                .unwrap()
                .write_all(hex::encode(&orig_world.bundle).as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            hex::decode(String::from_utf8(output.stdout).unwrap().trim()).unwrap()
        };
        let served = BTreeSet::from([peer_id(&pubkey_of_seed(&[2; 32]))]);
        warm_bundle(&succ_raw, &node.root, &volume.0).unwrap();
        let mut seq2_world = adopt_bundle(
            AdoptionInput::Wire(&succ_raw),
            &node.root,
            now_ms(),
            &node.capacity,
            &served,
            Some(&orig_world.floor),
            &mut EquivocationTracker::default(),
            &mut Vec::new(),
            &volume.0,
            &verified_peerstore(&volume.0),
            Some(&orig_world),
            &node.local_bytes,
            None,
        )
        .expect("adopting set_seq=2 successor on live node must carry genesis_relay_set");
        assert_eq!(seq2_world.genesis_relay_set.as_deref(), Some(gen0_set.as_slice()));
        let next_seq = open_body(&seq2_world.head).unwrap().get("seq").unwrap().uint().unwrap();
        regenerate_bundle(&mut seq2_world).unwrap();
        let reload_vol = TestVolume::new();
        std::fs::write(reload_vol.0.join("world.cbor"), &seq2_world.bundle).unwrap();
        let reload_bytes = std::fs::read(reload_vol.0.join("world.cbor")).unwrap();
        warm_bundle(&reload_bytes, &node.root, &reload_vol.0).unwrap();
        let reloaded = adopt_bundle(
            AdoptionInput::Wire(&reload_bytes),
            &node.root,
            now_ms(),
            &node.capacity,
            &served,
            None,
            &mut EquivocationTracker::default(),
            &mut Vec::new(),
            &reload_vol.0,
            &verified_peerstore(&reload_vol.0),
            None,
            &node.local_bytes,
            None,
        )
        .expect("cold reload of persisted set_seq=2 bundle with genesis_relay_set must succeed");
        assert_eq!(reloaded.genesis_relay_set.as_deref(), Some(gen0_set.as_slice()));
        build_trust(&reloaded, &node.root, now_ms()).unwrap();

        // 3. After a lineage succession (generation == 1), a world still holding
        //    genesis_relay_set = Some(gen0_set) MUST validate a generation-1 relay-set
        //    with probe_receipts_cid (T1) and reject one missing probe_receipts_cid.
        let mut succ_world = reloaded.clone();
        assert!(succ_world.genesis_relay_set.is_some());
        let old_lineage = open_body(&succ_world.head)
            .unwrap()
            .get("lineage_id")
            .unwrap()
            .text()
            .unwrap()
            .to_string();
        let next_lineage = "00000000000000000000000000000004";
        let now = now_ms();
        let mut ctl_body = open_body(&succ_world.control_cert).unwrap();
        put_map(&mut ctl_body, "lineage_id", Value::Text(next_lineage.into())).unwrap();
        put_map(&mut ctl_body, "serial", Value::Uint(100)).unwrap();
        let succ_ctl = sign("control-service-cert", &ctl_body, &[90; 32]).unwrap();
        let pred_head_cid = cid(&succ_world.head);
        let gen_body = open_body(&succ_world.genesis).unwrap();
        let cluster_id = gen_body.get("cluster_id").unwrap().clone();
        let succ_env = sign(
            "lineage-succession",
            &cbor::map(&[
                ("v", Value::Uint(1)),
                ("run_genesis_id", open_body(&succ_world.head).unwrap().get("run_genesis_id").unwrap().clone()),
                ("run_id", Value::Text(succ_world.run_id.clone())),
                ("cluster_id", cluster_id.clone()),
                ("predecessor_lineage_id", Value::Text(old_lineage)),
                ("predecessor_final_seq", Value::Uint(next_seq)),
                ("predecessor_head_cid", Value::Bytes(pred_head_cid)),
                ("predecessor_head_digest", Value::Bytes(vec![0u8; 32])),
                ("new_lineage_id", Value::Text(next_lineage.into())),
                ("new_generation", Value::Uint(1)),
                ("successor_cluster_id", cluster_id),
                ("reason", Value::Text("recover".into())),
                ("terminal_run", Value::Bool(false)),
            ]),
            &[90; 32],
        )
        .unwrap();
        let mut crl_body = open_body(&succ_world.crl).unwrap();
        put_map(&mut crl_body, "lineage_id", Value::Text(next_lineage.into())).unwrap();
        let succ_crl = sign("crl", &crl_body, &[91; 32]).unwrap();
        let mut succ_rs_body = open_body(&succ_world.relay_set).unwrap();
        put_map(&mut succ_rs_body, "lineage_id", Value::Text(next_lineage.into())).unwrap();
        put_map(&mut succ_rs_body, "set_seq", Value::Uint(1)).unwrap();
        let succ_rs = sign("relay-set", &succ_rs_body, &[91; 32]).unwrap();
        let mut succ_head_body = open_body(&succ_world.head).unwrap();
        put_map(&mut succ_head_body, "lineage_id", Value::Text(next_lineage.into())).unwrap();
        put_map(&mut succ_head_body, "seq", Value::Uint(1)).unwrap();
        put_map(&mut succ_head_body, "relay_set_cid", Value::Bytes(cid(&succ_rs))).unwrap();
        let succ_head = sign("control-head", &succ_head_body, &[91; 32]).unwrap();
        succ_world.control_cert = succ_ctl;
        succ_world.successions = vec![succ_env];
        succ_world.crl = succ_crl;
        succ_world.relay_set = succ_rs;
        succ_world.head = succ_head;
        let trust = build_trust(&succ_world, &node.root, now)
            .expect("node build_trust must succeed at generation 1 even while holding genesis_relay_set");
        assert_eq!(trust.chain.generation(), 1);

        // Withholding probes at generation 1 must fail with MISSING_FIELD (no exemption).
        let mut no_probe_rs_body = succ_rs_body.clone();
        if let Value::Map(ref mut fields) = no_probe_rs_body {
            if let Some(Value::Array(ref mut entries)) = fields.get_mut("entries") {
                if let Some(Value::Map(ref mut first)) = entries.first_mut() {
                    first.remove("probe_receipts_cid");
                }
            }
        }
        succ_world.relay_set = sign("relay-set", &no_probe_rs_body, &[91; 32]).unwrap();
        assert_eq!(
            build_trust(&succ_world, &node.root, now).err(),
            Some(St::MISSING_FIELD)
        );
    }

    #[tokio::test]
    async fn s72_refresh_cert_chains_prunes_departed_relay_peer_record() {
        let volume = TestVolume::new();
        let node = authority_node(&volume.0);
        let mut w = node.world.as_ref().unwrap().clone();
        // Simulate a runtime relay that was admitted in an earlier RelaySet (so its
        // peer-record entered w.peer_records) and has now left the current RelaySet.
        let departed_seed = [0x42u8; 32];
        let departed_pk = ed25519_dalek::SigningKey::from_bytes(&departed_seed)
            .verifying_key()
            .to_bytes();
        let departed_pid = peer_id(&departed_pk);
        let mut pr_body = open_body(w.peer_records.values().next().unwrap()).unwrap();
        put_map(&mut pr_body, "peer_id", Value::Bytes(departed_pid.clone())).unwrap();
        put_map(&mut pr_body, "node_pubkey", Value::Bytes(departed_pk.to_vec())).unwrap();
        let departed_pr = sign("peer-record", &pr_body, &departed_seed).unwrap();
        w.peer_records.insert(departed_pid.clone(), departed_pr);
        assert!(w.peer_records.contains_key(&departed_pid));

        refresh_cert_chains(&mut w, &node.root).unwrap();
        assert!(
            !w.peer_records.contains_key(&departed_pid),
            "refresh_cert_chains must prune peer_records for relays no longer in RelaySet"
        );
        regenerate_bundle(&mut w).unwrap();
        let (_, b) = AdoptionInput::Publication(&w.bundle, w.blobs.clone())
            .open()
            .unwrap();
        warm_decoded_bundle(&b, &node.root, &volume.0, false)
            .expect("warm_decoded_bundle must succeed after departed relay is pruned");
    }

}

fn schema_batch_entry(record: &str, raw: Vec<u8>, historical_root: bool) -> Value {
    Value::Map(BTreeMap::from([
        ("record".into(), Value::Text(record.to_owned())),
        ("value".into(), Value::Bytes(raw)),
        ("historical_root".into(), Value::Bool(historical_root)),
    ]))
}

fn schema_batch_bytes(context: &Json, entries: Vec<Value>) -> cbor::Result<Option<Vec<u8>>> {
    let mut request = decode(&schema_bridge_bytes(context)?)?;
    let Value::Map(ref mut fields) = request else { return Err(St::RECORD_REJECTED); };
    if fields.contains_key("entries") { return Err(St::RECORD_REJECTED); }
    fields.insert("entries".into(), Value::Array(entries));
    // Count the same canonical headers and leaves before allocating. The
    // caller splits oversized batches without materializing the rejected frame.
    match cbor::encode_limited(&request, 12 << 20) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(St::SIZE_LIMIT) => Ok(None),
        Err(status) => Err(status),
    }
}

fn schema_bridge_bytes(request: &Json) -> cbor::Result<Vec<u8>> {
    fn value(v: &Json, name: &str) -> cbor::Result<Value> {
        Ok(match v {
            Json::Bool(v) => Value::Bool(*v),
            Json::Number(v) => Value::Uint(v.as_u64().ok_or(St::RECORD_REJECTED)?),
            Json::String(v) if ["value", "run_object", "control_key", "root_key", "route_spec",
                "source_rows", "checkpoint_parts", "historical_context"].contains(&name) =>
                Value::Bytes(hex::decode(v).map_err(|_| St::RECORD_REJECTED)?),
            Json::String(v) => Value::Text(v.clone()),
            Json::Array(v) => Value::Array(v.iter().map(|v| value(v, "item")).collect::<cbor::Result<_>>()?),
            Json::Object(v) => Value::Map(v.iter().filter(|(k, v)| !v.is_null() || name != "request"
                    || !["route_spec", "source_rows", "control_key", "root_key", "run_object", "checkpoint_parts", "historical_context"].contains(&k.as_str()))
                .map(|(k, v)| Ok((k.clone(), value(v, k)?))).collect::<cbor::Result<_>>()?),
            _ => return Err(St::RECORD_REJECTED),
        })
    }
    // The existing canonical codec carries original bytes directly. This is
    // local bridge framing only, with the same 12 MiB cap and owning schema
    // calls. Legacy JSON operations and status output remain unchanged.
    encode(&value(request, "request")?)
}

fn python_status(request: Json, timeout: Duration) -> cbor::Result<St> {
    let request_bytes = if request.get("operation").and_then(|v| v.as_str()) == Some("validate-batch") {
        schema_bridge_bytes(&request)?
    } else { request.to_string().into_bytes() };
    python_request_status(request_bytes, timeout)
}

// Keep code imports warm, never validation results or authority. The original
// complete binary request is sent on every call, in its own decoding scope.
#[cfg(unix)]
struct SchemaWorker {
    child: std::process::Child,
    stream: std::os::unix::net::UnixStream,
    config: (std::ffi::OsString, Option<std::ffi::OsString>, bool),
}

#[cfg(unix)]
impl Drop for SchemaWorker {
    fn drop(&mut self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(unix)]
impl SchemaWorker {
    fn config() -> (std::ffi::OsString, Option<std::ffi::OsString>, bool) {
        (std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into()),
            std::env::var_os("PARALLAX_SCHEMA_PYTHONPATH"),
            std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some())
    }

    fn start(config: (std::ffi::OsString, Option<std::ffi::OsString>, bool)) -> cbor::Result<Self> {
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;
        use std::process::{Command, Stdio};
        // A private inherited socket has no listening address or other client.
        // Parent death closes it, so EOF also terminates the Python process.
        let (stream, socket) = UnixStream::pair().map_err(|_| St::REFUSED_STATE)?;
        let input = socket.try_clone().map_err(|_| St::REFUSED_STATE)?;
        let mut command = Command::new(&config.0);
        command.args(["-m", "mesh.discovery.records", "--schema-worker"]);
        if let Some(path) = &config.1 { command.env("PYTHONPATH", path); }
        let child = command.stdin(Stdio::from(OwnedFd::from(input)))
            .stdout(Stdio::from(OwnedFd::from(socket)))
            .stderr(if config.2 { Stdio::inherit() } else { Stdio::null() })
            .spawn().map_err(|_| St::REFUSED_STATE)?;
        Ok(Self { child, stream, config })
    }

    fn exchange(&mut self, request: &[u8], deadline: Instant) -> cbor::Result<St> {
        use std::io::{Read, Write};
        fn io_status(error: std::io::Error) -> St {
            match error.kind() {
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => St::RETRY_UNAVAILABLE,
                _ => St::REFUSED_STATE,
            }
        }
        let mut frame = Vec::with_capacity(4+request.len());
        frame.extend_from_slice(&(request.len() as u32).to_be_bytes());
        frame.extend_from_slice(request);
        let mut sent = 0;
        while sent < frame.len() {
            let remaining = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero())
                .ok_or(St::RETRY_UNAVAILABLE)?;
            self.stream.set_write_timeout(Some(remaining)).map_err(io_status)?;
            let n = self.stream.write(&frame[sent..]).map_err(io_status)?;
            if n == 0 { return Err(St::REFUSED_STATE); }
            sent += n;
        }
        let mut response = [0u8; 4];
        let mut received = 0;
        while received < response.len() {
            let remaining = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero())
                .ok_or(St::RETRY_UNAVAILABLE)?;
            self.stream.set_read_timeout(Some(remaining)).map_err(io_status)?;
            let n = self.stream.read(&mut response[received..]).map_err(io_status)?;
            if n == 0 { return Err(St::REFUSED_STATE); }
            received += n;
        }
        if Instant::now() >= deadline { return Err(St::RETRY_UNAVAILABLE); }
        St::try_from(u32::from_be_bytes(response)).map_err(|_| St::REFUSED_STATE)
    }
}

#[cfg(unix)]
fn schema_worker(page_worker: bool) -> &'static Mutex<Option<SchemaWorker>> {
    static WORKERS: [Mutex<Option<SchemaWorker>>; 2] = [Mutex::new(None), Mutex::new(None)];
    &WORKERS[usize::from(page_worker)]
}

#[cfg(unix)]
fn python_batch_status(request: Vec<u8>, timeout: Duration, page_worker: bool) -> cbor::Result<St> {
    if request.is_empty() || request.len() > (12 << 20) { return Err(St::REFUSED_LIMIT); }
    let deadline = Instant::now()+timeout;
    let mutex = schema_worker(page_worker);
    let mut slot = loop {
        match mutex.try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::Poisoned(_)) => return Err(St::REFUSED_STATE),
            Err(std::sync::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline { return Err(St::RETRY_UNAVAILABLE); }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    };
    if Instant::now() >= deadline { return Err(St::RETRY_UNAVAILABLE); }
    let config = SchemaWorker::config();
    if slot.as_ref().is_some_and(|worker| worker.config != config) { *slot = None; }
    if slot.is_none() { *slot = Some(SchemaWorker::start(config)?); }
    let result = slot.as_mut().ok_or(St::REFUSED_STATE)?.exchange(&request, deadline);
    // A lost, late or malformed result is never retried or reused. Kill and
    // wait this exact child before a later independent request can start one.
    if result.is_err() { *slot = None; }
    result
}

#[cfg(not(unix))]
fn python_batch_status(request: Vec<u8>, timeout: Duration, _page_worker: bool) -> cbor::Result<St> {
    python_request_status(request, timeout)
}

fn python_request_status(request_bytes: Vec<u8>, timeout: Duration) -> cbor::Result<St> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let python = std::env::var_os("PARALLAX_SCHEMA_PYTHON").unwrap_or_else(|| "python3".into());
    let mut command = Command::new(python);
    command.args(["-m", "mesh.discovery.records"]);
    if let Some(path) = std::env::var_os("PARALLAX_SCHEMA_PYTHONPATH") {
        command.env("PYTHONPATH", path);
    }
    if request_bytes.len() > (12 << 20) { return Err(St::REFUSED_LIMIT); }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
            Stdio::inherit()
        } else { Stdio::null() })
        .spawn()
        .map_err(|_| St::REFUSED_STATE)?;
    let written = child
        .stdin
        .take()
        .ok_or(St::REFUSED_STATE)?
        .write_all(&request_bytes);
    if written.is_err() {
        let _ = child.kill();
        let _ = child.wait();
        return Err(St::REFUSED_STATE);
    }
    let deadline = Instant::now() + timeout;
    while child.try_wait().map_err(|_| St::REFUSED_STATE)?.is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(St::RETRY_UNAVAILABLE);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().map_err(|_| St::REFUSED_STATE)?;
    if !output.status.success() {
        return Err(St::REFUSED_STATE);
    }
    let code: u32 = std::str::from_utf8(&output.stdout)
        .map_err(|_| St::REFUSED_STATE)?
        .trim()
        .parse()
        .map_err(|_| St::REFUSED_STATE)?;
    St::try_from(code).map_err(|_| St::REFUSED_STATE)
}

#[derive(Clone, PartialEq, prost::Message)]
struct StockPayload {
    #[prost(bytes = "vec", tag = "1")]
    peer_id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    seq: u64,
    #[prost(message, repeated, tag = "3")]
    addresses: Vec<StockAddress>,
}
#[derive(Clone, PartialEq, prost::Message)]
struct StockAddress {
    #[prost(bytes = "vec", tag = "1")]
    multiaddr: Vec<u8>,
}
fn stock_peer_record(
    key: &identity::Keypair,
    seq: u64,
    addresses: Vec<Multiaddr>,
) -> cbor::Result<libp2p::core::PeerRecord> {
    use prost::Message;
    // B3.1.1: generate using the crate and preserve its emitted domain/type.
    // The crate's constructor hardcodes wall-clock seconds; adapt ONLY seq,
    // then have the crate parse/authenticate the resulting companion again.
    let generated = libp2p::core::PeerRecord::new(key, addresses).map_err(|_| St::CERT_INVALID)?;
    let env = generated.into_signed_envelope();
    let (bytes, _) = env
        .payload_and_signing_key(
            "libp2p-routing-state".into(),
            b"/libp2p/routing-state-record",
        )
        .map_err(|_| St::CERT_INVALID)?;
    let mut payload = StockPayload::decode(bytes).map_err(|_| St::RECORD_REJECTED)?;
    payload.seq = seq;
    let env = libp2p::core::SignedEnvelope::new(
        key,
        "libp2p-routing-state".into(),
        b"/libp2p/routing-state-record".to_vec(),
        payload.encode_to_vec(),
    )
    .map_err(|_| St::CERT_INVALID)?;
    libp2p::core::PeerRecord::from_signed_envelope(env).map_err(|_| St::CERT_INVALID)

}

#[cfg(test)]
mod genesis_relays_ordinary_tests {
    //! The key table rule selected by the sealed `relay_tier_policy.genesis_relays_ordinary`.
    use super::*;

    fn seed(tag: u8) -> [u8; 32] { [tag; 32] }
    fn public(seed: &[u8; 32]) -> [u8; 32] { ed25519_dalek::SigningKey::from_bytes(seed).verifying_key().to_bytes() }
    const RUN: &str = "run-under-test";
    const DAY_MS: u64 = 86_400_000;
    fn cert(record: &str, subject: &[u8; 32], role: Option<&str>, signer: &[u8; 32]) -> Vec<u8> {
        cert_for(record, subject, role, signer, Some(RUN), Some((1_000, 1_000 + 7 * DAY_MS)))
    }
    /// A certificate with the run id and the validity window given (None: the field is left out).
    fn cert_for(record: &str, subject: &[u8; 32], role: Option<&str>, signer: &[u8; 32], run: Option<&str>,
        window: Option<(u64, u64)>) -> Vec<u8> {
        let mut fields = vec![("v", Value::Uint(1)), ("subject_pubkey", Value::Bytes(subject.to_vec()))];
        if let Some(role) = role { fields.push(("role", Value::Text(role.into()))); }
        if record == "role-cert" {
            if let Some(run) = run { fields.push(("run_id", Value::Text(run.into()))); }
            if let Some((start, stop)) = window {
                fields.push(("not_before_unix_ms", Value::Uint(start)));
                fields.push(("not_after_unix_ms", Value::Uint(stop)));
            }
        }
        cbor::sign(record, &cbor::map(&fields), signer).unwrap()
    }
    fn table(operators: &[[u8; 32]], roles: &[Vec<u8>]) -> BTreeMap<String, String> {
        let mut keys = BTreeMap::new();
        let ops: BTreeSet<Vec<u8>> = operators.iter().map(|pk| pk.to_vec()).collect();
        add_certified_relay_keys(&mut keys, &ops, roles.iter().map(|r| r.as_slice()), RUN);
        keys
    }

    /// Third security review, S13: a relay role certificate of ANOTHER run signed by the same
    /// operator, one that names no run, and one whose validity window is missing, empty or longer
    /// than a role certificate may live, resolve no key. A certificate for every run ("*") does,
    /// as in `validate_role_certificate`.
    #[test]
    fn a_role_certificate_of_another_run_or_without_a_well_formed_window_resolves_no_key() {
        let (operator, relay) = (seed(2), seed(3));
        let week = Some((1_000, 1_000 + 7 * DAY_MS));
        let other_run = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some("another-run"), week);
        let no_run = cert_for("role-cert", &public(&relay), Some("relay"), &operator, None, week);
        let no_window = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some(RUN), None);
        let empty = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some(RUN), Some((5_000, 5_000)));
        let backwards = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some(RUN), Some((5_000, 4_000)));
        let too_long = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some(RUN),
            Some((1_000, 1_000 + 31 * DAY_MS)));
        for (name, bad) in [("another run", other_run), ("no run", no_run), ("no window", no_window),
            ("empty window", empty), ("backwards window", backwards), ("window over 30 days", too_long)] {
            let keys = table(&[public(&operator)], &[bad]);
            assert!(keys.is_empty(), "{name}: {keys:?}");
        }
        let every_run = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some("*"), week);
        assert_eq!(table(&[public(&operator)], &[every_run]).len(), 1);
        // and an empty run id on the caller's side (a run object that names none) matches nothing but "*"
        let mut keys = BTreeMap::new();
        let ops: BTreeSet<Vec<u8>> = [public(&operator).to_vec()].into_iter().collect();
        let empty_run = cert_for("role-cert", &public(&relay), Some("relay"), &operator, Some(""), week);
        add_certified_relay_keys(&mut keys, &ops, [empty_run.as_slice()].into_iter(), "");
        assert!(keys.is_empty(), "{keys:?}");
    }

    #[test]
    fn run_object_selects_the_rule_and_absent_means_off() {
        let off = cbor::map(&[("v", Value::Uint(2))]);
        let tier_without = cbor::map(&[("v", Value::Uint(2)), ("relay_tier_policy", cbor::map(&[("v", Value::Uint(1))]))]);
        let tier_false = cbor::map(&[("relay_tier_policy", cbor::map(&[("genesis_relays_ordinary", Value::Bool(false))]))]);
        let on = cbor::map(&[("relay_tier_policy", cbor::map(&[("genesis_relays_ordinary", Value::Bool(true))]))]);
        assert!(!genesis_relays_ordinary(&off));
        assert!(!genesis_relays_ordinary(&tier_without));
        assert!(!genesis_relays_ordinary(&tier_false));
        assert!(genesis_relays_ordinary(&on));
    }

    #[test]
    fn a_relay_role_certificate_signed_by_a_certified_operator_resolves_its_node_key() {
        let (root, operator, relay) = (seed(1), seed(2), seed(3));
        let op_cert = cert("operator-cert", &public(&operator), None, &root);
        assert_eq!(operator_subject(&op_cert, &public(&root)), Some(public(&operator).to_vec()));
        let role = cert("role-cert", &public(&relay), Some("relay"), &operator);
        let keys = table(&[public(&operator)], &[role]);
        assert_eq!(keys.get(&hex::encode(cbor::kid(&public(&relay)))), Some(&hex::encode(public(&relay))));
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn nothing_else_enters_the_table() {
        let (root, operator, relay, stranger) = (seed(1), seed(2), seed(3), seed(4));
        // an operator certificate the root did not sign names no operator
        assert_eq!(operator_subject(&cert("operator-cert", &public(&stranger), None, &stranger), &public(&root)), None);
        // a role certificate signed by a key that is not a certified operator (the relay itself, a stranger)
        let self_signed = cert("role-cert", &public(&relay), Some("relay"), &relay);
        let by_stranger = cert("role-cert", &public(&relay), Some("relay"), &stranger);
        // a role certificate of another role signed by the operator
        let other_role = cert("role-cert", &public(&relay), Some("control-member"), &operator);
        // a relay role certificate whose signature does not verify
        let mut forged = cert("role-cert", &public(&relay), Some("relay"), &operator);
        let n = forged.len();
        forged[n / 2] ^= 1;
        // an operator certificate presented as a role certificate
        let wrong_record = cert("operator-cert", &public(&relay), Some("relay"), &operator);
        let keys = table(&[public(&operator)], &[self_signed, by_stranger, other_role, forged, wrong_record, vec![1, 2, 3]]);
        assert!(keys.is_empty(), "{keys:?}");
    }
}
