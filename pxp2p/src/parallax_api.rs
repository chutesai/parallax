//! Localhost control API for the Parallax role (INV-2).
//!
//! Bind is 127.0.0.1 TCP only. A non-loopback address is refused by the node
//! before this router is served. HTTP is always 200; the body carries one
//! B6.3 `status` / `code` so the Python client branches on DynStatus.
//!
//! [DECISION] Unix sockets are not served in this slice. TCP loopback meets
//! the "Unix or 127.0.0.1" requirement and is what the tests bind.

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path as AxPath, State},
    http::{header, HeaderMap},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Debug)]
pub struct Reply {
    pub status: String,
    pub code: u32,
    pub detail: String,
    pub extra: Value,
}

impl Reply {
    pub fn from_status(status: &str, code: u32, detail: impl Into<String>) -> Self {
        Self {
            status: status.to_string(),
            code,
            detail: detail.into(),
            extra: json!({}),
        }
    }

    pub fn ok() -> Self {
        Self::from_status("OK", 0, "")
    }

    fn body(self) -> Value {
        let mut v = json!({
            "status": self.status,
            "code": self.code,
            "detail": self.detail,
        });
        if let (Value::Object(dst), Value::Object(src)) = (&mut v, self.extra) {
            for (k, val) in src {
                dst.insert(k, val);
            }
        }
        v
    }
}

pub enum Cmd {
    /// Wake the existing authenticated head fetch; never installs API bytes.
    RefreshHead,
    PublishPeer {
        body: Vec<u8>,
        reply: oneshot::Sender<Reply>,
    },
    PublishHealth {
        body: Vec<u8>,
        reply: oneshot::Sender<Reply>,
    },
    PublishHead {
        base_head_cid: Option<Vec<u8>>,
        pointer: Vec<u8>,
        head: Vec<u8>,
        blobs: Vec<(Vec<u8>, Vec<u8>)>,
        reply: oneshot::Sender<Reply>,
    },
    Probe {
        peer_id: String,
        incarnation: u64,
        sequence: u64,
        reply: oneshot::Sender<Reply>,
    },
    /// Same judge the swarm uses for inbound PUT, outbound put, and GET.
    Judge {
        key: String,
        value: Vec<u8>,
        stored: Option<Vec<u8>>,
        reply: oneshot::Sender<Reply>,
    },
    /// Armed only by `--evil-gossip`. Publishes bytes with a valid libp2p
    /// signature and no application check.
    PublishEvil { reply: oneshot::Sender<Reply> },
}

#[derive(Clone, Debug)]
pub struct RelayView {
    pub peer_id: String,
    pub peer_id_hex: String,
    pub addrs: Vec<String>,
    pub health_seq: u64,
    pub health_hex: String,
    pub autonat: String,
}

#[derive(Debug)]
pub(crate) struct ServedBlob {
    raw: Vec<u8>,
    hex: OnceLock<String>,
}

#[derive(Clone, Debug)]
pub struct Shared {
    pub role: String,
    pub peer_id: String,
    pub adopted: bool,
    pub single_operator: bool,
    pub floor_seq: u64,
    pub listening: Vec<String>,
    pub relays: Vec<RelayView>,
    pub peer_seq: u64,
    pub peer_record_hex: String,
    pub head_hex: String,
    pub pointer_hex: String,
    pub trust_anchors: Option<Value>,
    pub(crate) blobs: BTreeMap<Vec<u8>, Arc<ServedBlob>>,
    pub gossip_accept: u64,
    pub gossip_reject: u64,
    pub rejected_records: u64,
    pub routing_peers: usize,
    pub routing_peer_ids: Vec<String>,
    pub autonat: String,
    pub run_id: String,
    pub head_quarantine: bool,
    pub served_by: Vec<String>,
    pub head_time: u64,
    pub autonat_witnesses: BTreeMap<String, (u64, String)>,
    pub stock_peer_record_hex: String,
    pub closure_fetch_bytes: u64,
    pub head_fetch_bytes: u64,
    pub last_rejection_status: Option<String>,
    pub last_rejection_code: Option<u32>,
    pub last_rejection_detail: Option<String>,
    pub last_rejection_non_retryable: bool,
    pub last_rejection_peers: Vec<String>,
    pub tried_peers: Vec<String>,
    pub all_tried_same_rejection: bool,
    /// `--admission-gate on`. False: the fields below are held and never read.
    pub admission_gate: bool,
    pub admitted: pxp2p::parallax_admission::AdmittedSet,
    pub gate_refused: u64,
    pub gate_closed: u64,
    pub gate_guest_served: u64,
    pub gate_turned_away: u64,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            role: String::new(),
            peer_id: String::new(),
            adopted: false,
            single_operator: false,
            floor_seq: 0,
            listening: Vec::new(),
            relays: Vec::new(),
            peer_seq: 0,
            peer_record_hex: String::new(),
            head_hex: String::new(),
            pointer_hex: String::new(),
            trust_anchors: None,
            blobs: BTreeMap::new(),
            gossip_accept: 0,
            gossip_reject: 0,
            rejected_records: 0,
            routing_peers: 0,
            routing_peer_ids: Vec::new(),
            autonat: "unknown".into(),
            run_id: String::new(),
            head_quarantine: false,
            served_by: Vec::new(),
            head_time: 0,
            autonat_witnesses: BTreeMap::new(),
            stock_peer_record_hex: String::new(),
            closure_fetch_bytes: 0,
            head_fetch_bytes: 0,
            last_rejection_status: None,
            last_rejection_code: None,
            last_rejection_detail: None,
            last_rejection_non_retryable: false,
            last_rejection_peers: Vec::new(),
            tried_peers: Vec::new(),
            all_tried_same_rejection: false,
            admission_gate: false,
            admitted: Default::default(),
            gate_refused: 0,
            gate_closed: 0,
            gate_guest_served: 0,
            gate_turned_away: 0,
        }
    }
}

impl Shared {
    pub fn last_rejection_json(&self) -> Value {
        match &self.last_rejection_status {
            Some(st) => json!({
                "status": st,
                "code": self.last_rejection_code.unwrap_or(28),
                "detail": self.last_rejection_detail.clone().unwrap_or_default(),
                "non_retryable": self.last_rejection_non_retryable,
                "peers": self.last_rejection_peers,
                "tried_peers": self.tried_peers,
                "all_tried_same_rejection": self.all_tried_same_rejection,
            }),
            None => Value::Null,
        }
    }

    pub fn not_adopted_reply(&self) -> Value {
        let mut reply = match &self.last_rejection_status {
            Some(st) => {
                let det = self.last_rejection_detail.as_deref().unwrap_or("");
                let msg = if det.is_empty() {
                    format!("head not adopted (last rejection: {st})")
                } else {
                    format!("head not adopted (last rejection: {st}: {det})")
                };
                Reply::from_status("DIVERSITY_UNMET", 27, msg)
            }
            None => Reply::from_status("DIVERSITY_UNMET", 27, "head not adopted"),
        };
        if self.last_rejection_status.is_some() {
            reply.extra = json!({"last_rejection": self.last_rejection_json()});
        }
        reply.body()
    }
    /// Install the original validated inventory atomically under the API mutex.
    /// Keep the immutable physical bytes; only an actual GET needs a hex string.
    pub(crate) fn replace_blobs(&mut self, current: &BTreeMap<Vec<u8>, Vec<u8>>) {
        if self.blobs.keys().eq(current.keys()) {
            return;
        }
        self.blobs.retain(|cid, _| current.contains_key(cid));
        for (cid, bytes) in current {
            if self.blobs.get(cid).is_none_or(|old| old.raw != *bytes) {
                self.blobs.insert(cid.clone(), Arc::new(ServedBlob { raw: bytes.clone(), hex: OnceLock::new() }));
            }
        }
    }
}

#[derive(Clone)]
pub struct Api {
    pub shared: Arc<Mutex<Shared>>,
    pub tx: mpsc::Sender<Cmd>,
}

pub fn router(api: Api) -> Router {
    Router::new()
        .route("/v1/status", get(status))
        .route("/v1/head", get(head))
        .route("/v1/trust-anchors", get(trust_anchors))
        .route("/v1/blob/:cid", get(blob_response))
        .route("/v1/relays", get(relays))
        .route("/v1/peer-record", get(peer_record))
        .route("/v1/publish/peer-record", post(publish_peer))
        .route("/v1/publish/relay-health", post(publish_health))
        .route(
            "/v1/publish/head",
            post(publish_head).layer(DefaultBodyLimit::max(PUBLISH_CAP)),
        )
        .route("/v1/admitted", post(admitted))
        .route("/v1/probe", post(probe))
        .route("/v1/judge", post(judge))
        .route("/v1/publish/evil", post(publish_evil))
        .with_state(api)
}

fn hex_req(v: &Value, k: &str) -> std::result::Result<Vec<u8>, String> {
    let s = v
        .get(k)
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("missing {k}"))?;
    hex::decode(s).map_err(|e| e.to_string())
}

async fn ask(api: &Api, cmd: Cmd, rx: oneshot::Receiver<Reply>) -> Json<Value> {
    if api.tx.send(cmd).await.is_err() {
        return Json(Reply::from_status("RETRY_UNAVAILABLE", 89, "swarm gone").body());
    }
    match rx.await {
        Ok(r) => Json(r.body()),
        Err(_) => Json(Reply::from_status("RETRY_UNAVAILABLE", 89, "swarm dropped").body()),
    }
}

async fn status(State(api): State<Api>) -> Json<Value> {
    let g = api.shared.lock().expect("shared");
    let mut body = status_body(&g);
    if g.admission_gate {
        // Present only with the gate on; the base reply has none of these.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        body["admission_gate"] = json!({
            "sequence": g.admitted.sequence(),
            "entries": g.admitted.len(),
            "live": g.admitted.live(now),
            "bound": pxp2p::parallax_admission::ADMITTED_CAP,
            "refused": g.gate_refused,
            "closed": g.gate_closed,
            "guest_served": g.gate_guest_served,
            "turned_away": g.gate_turned_away,
        });
    }
    Json(body)
}

/// Replace the admitted set. The relay process pushes only peers whose
/// admission it has verified; this node checks shape, bound and sequence.
///
/// Body: `{"sequence": n, "entries": [{"peer_id_hex": .., "expires_unix_ms": n}]}`.
async fn admitted(State(api): State<Api>, Json(v): Json<Value>) -> Json<Value> {
    let mut g = api.shared.lock().expect("shared");
    if g.role != "relay" {
        return Json(Reply::from_status("ROLE_DENIED", 22, "admitted set is a relay input").body());
    }
    let refuse = |detail: String| Json(Reply::from_status("RECORD_REJECTED", 28, detail).body());
    let Some(sequence) = v.get("sequence").and_then(|x| x.as_u64()) else {
        return refuse("sequence".into());
    };
    let Some(rows) = v.get("entries").and_then(|x| x.as_array()) else {
        return refuse("entries".into());
    };
    if v.as_object().is_none_or(|m| m.len() != 2) {
        return refuse("unknown field".into());
    }
    let mut entries = Vec::with_capacity(rows.len().min(pxp2p::parallax_admission::ADMITTED_CAP + 1));
    for (index, row) in rows.iter().enumerate() {
        if index > pxp2p::parallax_admission::ADMITTED_CAP {
            break; // The set refuses the count below; no need to decode the rest.
        }
        let peer = row.get("peer_id_hex").and_then(|x| x.as_str()).and_then(|x| hex::decode(x).ok());
        let expires = row.get("expires_unix_ms").and_then(|x| x.as_u64());
        match (peer, expires, row.as_object().map(|m| m.len())) {
            (Some(peer), Some(expires), Some(2)) => entries.push((peer, expires)),
            _ => return refuse(format!("entry {index}")),
        }
    }
    if rows.len() > entries.len() {
        entries.resize(rows.len(), (Vec::new(), 0));
    }
    match g.admitted.replace(sequence, &entries) {
        Ok(count) => {
            let mut reply = Reply::ok();
            reply.extra = json!({"sequence": sequence, "entries": count, "gate": g.admission_gate});
            Json(reply.body())
        }
        Err(e) => {
            let status = match e {
                pxp2p::parallax_admission::PushError::Stale { .. } => ("SEQ_REGRESSION", 14),
                pxp2p::parallax_admission::PushError::TooMany { .. } => ("SIZE_LIMIT", 29),
                _ => ("RECORD_REJECTED", 28),
            };
            let mut reply = Reply::from_status(status.0, status.1, e.to_string());
            reply.extra = json!({"sequence": g.admitted.sequence()});
            Json(reply.body())
        }
    }
}

fn status_body(g: &Shared) -> Value {
    json!({
        "status": "OK",
        "code": 0,
        "role": g.role,
        "peer_id": g.peer_id,
        "adopted": g.adopted,
        "published": !g.head_hex.is_empty(),
        "publication_base_match": true,
        "single_operator": g.single_operator,
        "floor_seq": g.floor_seq,
        "listening": g.listening,
        "routing_peers": g.routing_peers,
        "routing_peer_ids": g.routing_peer_ids,
        "gossip_accept": g.gossip_accept,
        "gossip_reject": g.gossip_reject,
        "rejected_records": g.rejected_records,
        "autonat": g.autonat,
        "autonat_witnesses": g.autonat_witnesses,
        "run_id": g.run_id,
        "peer_seq": g.peer_seq,
        "relay_count": g.relays.len(),
        "closure_fetch_bytes": g.closure_fetch_bytes,
        "head_fetch_bytes": g.head_fetch_bytes,
        "last_rejection": g.last_rejection_json(),
    })
}

async fn head(State(api): State<Api>) -> Json<Value> {
    let g = api.shared.lock().expect("shared");
    if g.head_quarantine {
        return Json(Reply::from_status("HEAD_EQUIVOCATION", 26, "equivocation").body());
    }
    // A read caller may have just observed HEAD_BELOW_FLOOR at a relay.
    // Prompt the original swarm fetch instead of waiting for the periodic
    // refresh. The response below is still only the currently adopted head.
    // A full queue coalesces the wake; this read never blocks on network IO.
    if g.role == "participant" {
        let _ = api.tx.try_send(Cmd::RefreshHead);
    }
    if !g.adopted {
        return Json(g.not_adopted_reply());
    }
    if g.head_hex.is_empty() {
        return Json(Reply::from_status("RETRY_UNAVAILABLE", 89, "head not adopted").body());
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    if now > g.head_time as u128 + 65_000 {
        return Json(Reply::from_status("HEAD_STALE", 23, "head expired").body());
    }
    let mut r = Reply::ok();
    r.extra =
        json!({"head_hex": g.head_hex, "pointer_hex": g.pointer_hex, "served_by": g.served_by});
    Json(r.body())
}

// X2-1: a single snapshot of the adopted world, never candidate trust.
async fn trust_anchors(State(api): State<Api>) -> Json<Value> {
    let g = api.shared.lock().expect("shared");
    if g.head_quarantine {
        return Json(Reply::from_status("HEAD_EQUIVOCATION", 26, "equivocation").body());
    }
    if !g.adopted {
        return Json(g.not_adopted_reply());
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    if now > g.head_time as u128 + 65_000 {
        return Json(Reply::from_status("HEAD_STALE", 23, "head expired").body());
    }
    let Some(anchors) = &g.trust_anchors else {
        return Json(Reply::from_status("RECORD_REJECTED", 28, "trust anchor CID mismatch").body());
    };
    let mut reply = Reply::ok();
    reply.extra = anchors.clone();
    Json(reply.body())
}

#[cfg(test)]
mod round2_tests {
    use super::*;
    #[tokio::test]
    async fn changed_inventory_serves_exact_original_blob_bytes_and_withdraws_removed_cids() {
        use pxp2p::parallax_cbor::cid;
        let retained = vec![0x91; 1 << 20];
        let first = vec![0x52; 24];
        let next = vec![0xff; 257];
        let (keep, remove, add) = (cid(&retained), cid(&first), cid(&next));
        let (tx, _rx) = mpsc::channel(1);
        let api = Api { shared: Arc::new(Mutex::new(Shared::default())), tx };
        let mut rows = BTreeMap::from([(keep.clone(), retained.clone()), (remove.clone(), first)]);
        let original = {
            let mut g = api.shared.lock().unwrap();
            g.replace_blobs(&rows);
            g.blobs[&keep].clone()
        };
        rows.remove(&remove);
        rows.insert(add.clone(), next.clone());
        {
            let mut g = api.shared.lock().unwrap();
            g.replace_blobs(&rows);
            assert!(Arc::ptr_eq(&g.blobs[&keep], &original));
            assert!(original.hex.get().is_none());
        }
        for (key, bytes) in [(keep, retained), (add, next)] {
            let reply = blob(State(api.clone()), AxPath(hex::encode_upper(key))).await.0;
            assert_eq!(reply["code"], 0);
            assert_eq!(reply["bytes_hex"], hex::encode(bytes));
        }
        assert_eq!(original.hex.get().unwrap(), &hex::encode(&original.raw));
        for key in [hex::encode(remove), "invalid".into()] {
            let reply = blob(State(api.clone()), AxPath(key)).await.0;
            assert_eq!(reply["code"], 28);
        }
    }

    #[tokio::test]
    async fn binary_blob_reader_uses_current_inventory_and_preserves_status() {
        use pxp2p::parallax_cbor::{cid, decode};
        let raw = vec![0xfd; 1024 * 1024];
        let key = cid(&raw);
        let (tx, _rx) = mpsc::channel(1);
        let api = Api { shared: Arc::new(Mutex::new(Shared::default())), tx };
        api.shared.lock().unwrap().replace_blobs(&BTreeMap::from([(key.clone(), raw.clone())]));
        let read = || {
            let mut headers = HeaderMap::new();
            headers.insert(header::ACCEPT, "application/cbor".parse().unwrap());
            blob_response(State(api.clone()), AxPath(hex::encode(&key)), headers)
        };
        let response = read().await;
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/cbor");
        let bytes = axum::body::to_bytes(response.into_body(), raw.len() + 64).await.unwrap();
        let body = decode(&bytes).unwrap();
        assert_eq!(body.get("status").unwrap().text().unwrap(), "OK");
        assert_eq!(body.get("code").unwrap().uint().unwrap(), 0);
        assert_eq!(body.get("bytes").unwrap().bytes().unwrap(), raw);
        assert!(api.shared.lock().unwrap().blobs[&key].hex.get().is_none());
        api.shared.lock().unwrap().replace_blobs(&BTreeMap::new());
        let response = read().await;
        let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        let refusal: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(refusal["code"], 28);
    }

    #[test]
    fn publication_command_keeps_the_decoded_page_after_its_cid_check() {
        use pxp2p::parallax_cbor::{self as cbor, Value};
        let page = vec![0x39; 1024 * 1024];
        let digest = cbor::cid(&page);
        let request = |wanted: &[u8]| cbor::map(&[
            ("pointer", Value::Bytes(vec![1])),
            ("head", Value::Bytes(vec![2])),
            ("blobs", Value::Array(vec![Value::Array(vec![
                Value::Bytes(wanted.to_vec()), Value::Bytes(page.clone()),
            ])])),
        ]);
        let wire = cbor::encode(&request(&digest)).unwrap();
        let decoded = cbor::decode_limited(&wire, PUBLISH_CAP).unwrap();
        let row = decoded.get("blobs").unwrap().array().unwrap()[0].array().unwrap();
        let buffer = row[1].bytes().unwrap().as_ptr();
        let (pointer, head, blobs) = publication_parts(decoded).unwrap();
        assert_eq!((pointer, head), (vec![1], vec![2]));
        assert_eq!(blobs[0].1.as_ptr(), buffer, "publication copied the checked page");
        assert_eq!(blobs, vec![(digest, page.clone())]);
        let wrong = cbor::encode(&request(&cbor::cid(&[0]))).unwrap();
        assert_eq!(parse_publication(&wrong).unwrap_err(), "blob hash/limit");
        let Value::Map(mut fields) = request(&cbor::cid(&page)) else { unreachable!() };
        fields.insert("v".into(), Value::Uint(1));
        assert_eq!(publication_parts(Value::Map(fields)).unwrap_err(), "RECORD_REJECTED");
    }

    #[tokio::test]
    async fn b7_b4_5_3_binary_closure_at_bound_and_one_byte_over() {
        use pxp2p::parallax_cbor::{self as cbor, Value};
        use std::future::IntoFuture;
        let mut blobs = Vec::new();
        for index in 0..65 {
            let mut bytes = vec![42; 1024 * 1024];
            bytes[0] = index;
            blobs.push(Value::Array(vec![
                Value::Bytes(cbor::cid(&bytes)),
                Value::Bytes(bytes.clone()),
            ]));
        }
        let mut body = cbor::map(&[
            ("pointer", Value::Bytes(vec![1])),
            ("head", Value::Bytes(vec![2])),
            ("blobs", Value::Array(blobs)),
        ]);
        let raw = cbor::encode(&body).unwrap();
        assert!(parse_publication(&raw).is_ok());
        // Exercise the actual Axum extractor/body limit and command boundary.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        let server = tokio::spawn(
            axum::serve(
                listener,
                router(Api {
                    shared: Arc::new(Mutex::new(Shared::default())),
                    tx,
                }),
            )
            .into_future(),
        );
        let receiver = tokio::spawn(async move {
            if let Some(Cmd::PublishHead { blobs, reply, .. }) = rx.recv().await {
                assert_eq!(
                    blobs.iter().map(|(_, b)| b.len()).sum::<usize>(),
                    CLOSURE_CAP
                );
                reply.send(Reply::ok()).unwrap();
            } else {
                panic!("publication not forwarded");
            }
        });
        async fn post(address: std::net::SocketAddr, raw: Vec<u8>) -> Value {
            let result = tokio::task::spawn_blocking(move || {
                use std::io::{Read, Write};
                let mut socket = std::net::TcpStream::connect(address).unwrap();
                socket.set_read_timeout(Some(std::time::Duration::from_secs(20))).unwrap();
                write!(socket, "POST /v1/publish/head HTTP/1.1\r\nHost: {address}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", raw.len()).unwrap();
                socket.write_all(&raw).unwrap();
                let mut response = String::new();
                socket.read_to_string(&mut response).unwrap();
                let (_, body) = response.split_once("\r\n\r\n").unwrap();
                serde_json::from_str::<serde_json::Value>(body).unwrap()
            }).await.unwrap();
            assert_eq!(
                result["code"],
                if result["status"] == "OK" { 0 } else { 28 }
            );
            Value::Text(result["status"].as_str().unwrap().into())
        }
        assert_eq!(post(address, raw).await, Value::Text("OK".into()));
        receiver.await.unwrap();
        if let Value::Map(m) = &mut body {
            if let Some(Value::Array(rows)) = m.get_mut("blobs") {
                rows.push(Value::Array(vec![
                    Value::Bytes(cbor::cid(&[1])),
                    Value::Bytes(vec![1]),
                ]));
            }
        }
        let over = cbor::encode(&body).unwrap();
        assert!(parse_publication(&over).is_err());
        assert_eq!(
            post(address, over).await,
            Value::Text("RECORD_REJECTED".into())
        );
        server.abort();
    }
    #[tokio::test]
    async fn x2_1_round4_trust_anchors_require_adoption_freshness_and_checked_cids() {
        let (tx, _) = mpsc::channel(1);
        let shared = Arc::new(Mutex::new(Shared::default()));
        let api = Api {
            shared: shared.clone(),
            tx,
        };
        assert_eq!(trust_anchors(State(api.clone())).await.0["code"], 27);
        {
            let mut state = shared.lock().unwrap();
            state.adopted = true;
            state.head_time = 1;
        }
        assert_eq!(trust_anchors(State(api.clone())).await.0["code"], 23);
        {
            let mut state = shared.lock().unwrap();
            state.head_time = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64;
        }
        assert_eq!(trust_anchors(State(api.clone())).await.0["code"], 28);
        shared.lock().unwrap().head_quarantine = true;
        assert_eq!(trust_anchors(State(api)).await.0["code"], 26);
    }

    #[tokio::test]
    async fn head_read_wakes_original_fetch_and_keeps_current_adoption_checks() {
        let (tx, mut rx) = mpsc::channel(1);
        let shared = Arc::new(Mutex::new(Shared { role: "participant".into(), ..Shared::default() }));
        let api = Api { shared: shared.clone(), tx };
        assert_eq!(head(State(api.clone())).await.0["code"], 27);
        assert!(matches!(rx.try_recv().unwrap(), Cmd::RefreshHead));
        // Repeated reads coalesce on a full channel, without accepting a head.
        assert_eq!(head(State(api.clone())).await.0["code"], 27);
        assert_eq!(head(State(api.clone())).await.0["code"], 27);
        assert_eq!(shared.lock().unwrap().floor_seq, 0);
        shared.lock().unwrap().head_quarantine = true;
        assert_eq!(head(State(api.clone())).await.0["code"], 26);
        assert!(matches!(rx.try_recv().unwrap(), Cmd::RefreshHead));
        assert!(rx.try_recv().is_err());
        {
            let mut state = shared.lock().unwrap();
            state.head_quarantine = false;
            state.role = "relay".into();
        }
        let api = Api { shared, tx: api.tx.clone() };
        assert_eq!(head(State(api)).await.0["code"], 27);
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn b4_6_api_refuses_expired_and_quarantined_heads_without_lowering_floor() {
        let (tx, _) = mpsc::channel(1);
        let shared = Arc::new(Mutex::new(Shared {
            adopted: true,
            head_hex: "01".into(),
            head_time: 1,
            floor_seq: 100,
            ..Shared::default()
        }));
        let api = Api {
            shared: shared.clone(),
            tx,
        };
        assert_eq!(head(State(api.clone())).await.0["code"], 23);
        assert_eq!(shared.lock().unwrap().floor_seq, 100);
        shared.lock().unwrap().head_quarantine = true;
        assert_eq!(head(State(api)).await.0["code"], 26);
        assert_eq!(shared.lock().unwrap().floor_seq, 100);
    }

    #[tokio::test]
    async fn f3_last_rejection_reported_on_status_and_trust_anchors_when_not_adopted() {
        let (tx, _rx) = mpsc::channel(1);
        let shared = Arc::new(Mutex::new(Shared {
            adopted: false,
            last_rejection_status: Some("CERT_INVALID".into()),
            last_rejection_code: Some(12),
            last_rejection_detail: Some("unsupported cluster-genesis version 3".into()),
            last_rejection_non_retryable: true,
            last_rejection_peers: vec!["aa".into()],
            tried_peers: vec!["aa".into()],
            all_tried_same_rejection: true,
            ..Shared::default()
        }));
        let api = Api {
            shared: shared.clone(),
            tx,
        };
        let st = status(State(api.clone())).await.0;
        assert_eq!(st["last_rejection"]["status"], "CERT_INVALID");
        assert_eq!(st["last_rejection"]["detail"], "unsupported cluster-genesis version 3");
        assert_eq!(st["last_rejection"]["non_retryable"], true);
        assert_eq!(st["last_rejection"]["all_tried_same_rejection"], true);

        let ta = trust_anchors(State(api.clone())).await.0;
        assert_eq!(ta["code"], 27);
        assert!(ta["detail"].as_str().unwrap_or("").contains("unsupported cluster-genesis version 3"));
        assert_eq!(ta["last_rejection"]["status"], "CERT_INVALID");
        assert_eq!(ta["last_rejection"]["all_tried_same_rejection"], true);
    }
}

fn served_blob(api: &Api, cid: &str) -> Option<Arc<ServedBlob>> {
    let key = hex::decode(cid).ok()?;
    api.shared.lock().expect("shared").blobs.get(&key).cloned()
}

async fn blob_response(state: State<Api>, path: AxPath<String>, headers: HeaderMap) -> Response {
    if headers.get(header::ACCEPT).is_some_and(|v| v == "application/cbor") {
        use pxp2p::parallax_cbor::{encode, Value as Cbor};
        if let Some(blob) = served_blob(&state.0, &path.0) {
            let body = Cbor::Map(BTreeMap::from([
                ("bytes".into(), Cbor::Bytes(blob.raw.clone())),
                ("code".into(), Cbor::Uint(0)),
                ("status".into(), Cbor::from("OK")),
                ("detail".into(), Cbor::from("")),
            ]));
            return match encode(&body) {
                Ok(raw) => ([(header::CONTENT_TYPE, "application/cbor")], raw).into_response(),
                Err(_) => Json(Reply::from_status("RECORD_REJECTED", 28, "blob response").body()).into_response(),
            };
        }
        return Json(Reply::from_status("RECORD_REJECTED", 28, "unknown cid").body()).into_response();
    }
    blob(state, path).await.into_response()
}

async fn blob(State(api): State<Api>, AxPath(cid): AxPath<String>) -> Json<Value> {
    match served_blob(&api, &cid) {
        Some(blob) => {
            let mut r = Reply::ok();
            let encoded = blob.hex.get_or_init(|| hex::encode(&blob.raw));
            r.extra = json!({"bytes_hex": encoded});
            Json(r.body())
        }
        None => Json(Reply::from_status("RECORD_REJECTED", 28, "unknown cid").body()),
    }
}

async fn relays(State(api): State<Api>) -> Json<Value> {
    let g = api.shared.lock().expect("shared");
    let rows: Vec<Value> = g
        .relays
        .iter()
        .map(|r| {
            json!({
                "peer_id": r.peer_id,
                "peer_id_hex": r.peer_id_hex,
                "addrs": r.addrs,
                "health_seq": r.health_seq,
                "health_hex": r.health_hex,
                "autonat": r.autonat,
            })
        })
        .collect();
    let mut r = Reply::ok();
    r.extra = json!({"relays": rows});
    Json(r.body())
}

async fn peer_record(State(api): State<Api>) -> Json<Value> {
    let g = api.shared.lock().expect("shared");
    if g.peer_record_hex.is_empty() {
        return Json(Reply::from_status("RETRY_UNAVAILABLE", 89, "no peer record").body());
    }
    let mut r = Reply::ok();
    r.extra = json!({"seq": g.peer_seq, "envelope_hex": g.peer_record_hex, "stock_envelope_hex": g.stock_peer_record_hex});
    Json(r.body())
}

async fn publish_peer(State(api): State<Api>, Json(v): Json<Value>) -> Json<Value> {
    let body = match hex_req(&v, "body_hex") {
        Ok(b) => b,
        Err(e) => return Json(Reply::from_status("RECORD_REJECTED", 28, e).body()),
    };
    let (tx, rx) = oneshot::channel();
    ask(&api, Cmd::PublishPeer { body, reply: tx }, rx).await
}

async fn publish_health(State(api): State<Api>, Json(v): Json<Value>) -> Json<Value> {
    let body = match hex_req(&v, "body_hex") {
        Ok(b) => b,
        Err(e) => return Json(Reply::from_status("RECORD_REJECTED", 28, e).body()),
    };
    let (tx, rx) = oneshot::channel();
    ask(&api, Cmd::PublishHealth { body, reply: tx }, rx).await
}

// B7.1 + B4.5.3: one inline MiB plus at most 64 one-MiB follow-ups.
// [DECISION] Local binary CBOR framing has a separate 16-KiB pointer/head/
// CID/length overhead allowance; aggregate blob bytes still cannot exceed 65 MiB.
const CLOSURE_CAP: usize = 65 * 1024 * 1024;
const PUBLISH_CAP: usize = CLOSURE_CAP + 16 * 1024;
type Publication = (Vec<u8>, Vec<u8>, Vec<(Vec<u8>, Vec<u8>)>);

fn parse_publication(raw: &[u8]) -> Result<Publication, String> {
    let value = pxp2p::parallax_cbor::decode_limited(raw, PUBLISH_CAP).map_err(|s| s.to_string())?;
    publication_parts(value)
}

fn publication_parts(value: pxp2p::parallax_cbor::Value) -> Result<Publication, String> {
    use pxp2p::parallax_cbor::{cid, DynStatus, Value};
    let invalid_record = || DynStatus::RECORD_REJECTED.to_string();
    let Value::Map(mut fields) = value else {
        return Err(invalid_record());
    };
    // This local HTTP map has exactly three fields and no wire version.
    if fields.len() != 3 || !["pointer", "head", "blobs"].iter().all(|k| fields.contains_key(*k)) {
        return Err(invalid_record());
    }
    let (Some(Value::Bytes(pointer)), Some(Value::Bytes(head))) =
        (fields.remove("pointer"), fields.remove("head"))
    else {
        return Err(invalid_record());
    };
    if pointer.len() > 4096 || head.len() > 9 * 1024 {
        return Err("head envelope limit".into());
    }
    let Some(Value::Array(rows)) = fields.remove("blobs") else {
        return Err(invalid_record());
    };
    let mut blobs = Vec::new();
    let mut total = 0usize;
    for row in rows {
        let Value::Array(pair) = row else {
            return Err(invalid_record());
        };
        let [key, value]: [Value; 2] = pair.try_into().map_err(|_| "blob pair")?;
        let (Value::Bytes(c), Value::Bytes(bytes)) = (key, value) else {
            return Err(invalid_record());
        };
        total += bytes.len();
        if bytes.len() > 1024 * 1024 || total > CLOSURE_CAP || cid(&bytes) != c {
            return Err("blob hash/limit".into());
        }
        blobs.push((c, bytes));
    }
    Ok((pointer, head, blobs))
}
async fn publish_head(
    State(api): State<Api>,
    headers: HeaderMap,
    raw: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Json<Value> {
    let timing = std::time::Instant::now();
    let raw = match raw {
        Ok(raw) => raw,
        Err(_) => {
            return Json(Reply::from_status("RECORD_REJECTED", 28, "publication body limit").body())
        }
    };
    let base_head_cid = match headers.get(header::IF_MATCH) {
        None => None,
        Some(value) => {
            let cid = value.to_str().ok()
                .and_then(|v| v.strip_prefix('"')?.strip_suffix('"'))
                .and_then(|v| hex::decode(v).ok())
                .filter(|v| pxp2p::parallax_cbor::is_cid(v));
            if cid.is_none() || headers.get_all(header::IF_MATCH).iter().count() != 1 {
                return Json(Reply::from_status("RECORD_REJECTED", 28, "publication base CID").body());
            }
            cid
        }
    };
    let (pointer, head, blobs) = match parse_publication(&raw) {
        Ok(v) => v,
        Err(e) => return Json(Reply::from_status("RECORD_REJECTED", 28, e).body()),
    };
    // The command owns every validated body while awaiting the native reply.
    drop(raw);
    if std::env::var_os("PARALLAX_SCHEMA_TIMING").is_some() {
        eprintln!("{}", json!({"event":"publication_parse_time", "elapsed_ms":timing.elapsed().as_millis()}));
    }
    let (tx, rx) = oneshot::channel();
    ask(
        &api,
        Cmd::PublishHead {
            base_head_cid,
            pointer,
            head,
            blobs,
            reply: tx,
        },
        rx,
    )
    .await
}

async fn probe(State(api): State<Api>, Json(v): Json<Value>) -> Json<Value> {
    let peer_id = v
        .get("peer_id")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if peer_id.is_empty() {
        return Json(Reply::from_status("RECORD_REJECTED", 28, "peer_id").body());
    }
    let (tx, rx) = oneshot::channel();
    ask(
        &api,
        Cmd::Probe {
            peer_id,
            incarnation: v.get("incarnation").and_then(|v| v.as_u64()).unwrap_or(0),
            sequence: v.get("sequence").and_then(|v| v.as_u64()).unwrap_or(0),
            reply: tx,
        },
        rx,
    )
    .await
}

async fn judge(State(api): State<Api>, Json(v): Json<Value>) -> Json<Value> {
    let key = v
        .get("key")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let value = match hex_req(&v, "value_hex") {
        Ok(b) => b,
        Err(e) => return Json(Reply::from_status("RECORD_REJECTED", 28, e).body()),
    };
    let stored = match v.get("stored_hex") {
        Some(Value::String(s)) => match hex::decode(s) {
            Ok(b) => Some(b),
            Err(e) => return Json(Reply::from_status("RECORD_REJECTED", 28, e.to_string()).body()),
        },
        _ => None,
    };
    let (tx, rx) = oneshot::channel();
    ask(
        &api,
        Cmd::Judge {
            key,
            value,
            stored,
            reply: tx,
        },
        rx,
    )
    .await
}

async fn publish_evil(State(api): State<Api>) -> Json<Value> {
    let (tx, rx) = oneshot::channel();
    ask(&api, Cmd::PublishEvil { reply: tx }, rx).await
}
