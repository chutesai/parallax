//! Isolated block-transport lanes.
//!
//! One shared `/px/block/1.0.0` request-response is how Relora bulk
//! starves GDN2C/CSRDA: every family shares one protocol, one pending
//! map, and (when striped) every TCP flow. Three families, with the
//! expert family further split per owner shard:
//!
//!   ctl     /px/block-ctl/1.0.0         GDN2C, tree, CSRDA, membership
//!   ckpt    /px/block-ckpt/1.0.0        fleet checkpoint
//!   owner i /px/block-owner/{i}/1.0.0   Relora evidence/state for shard i
//!   block   /px/block/1.0.0             legacy alias (mixed-version)
//!
//! Extra protocols are cheap: each request already opens its own yamux
//! stream, and an idle owner lane does no work until a request names it.
//! What they buy is independent negotiation, timeouts, and inbound
//! handling so owner 7 cannot HOL-block owner 3 or the control lane.
//!
//! `/px/block/1.0.0` stays so an unupgraded peer still speaks.

use libp2p::{
    request_response::{self, ProtocolSupport},
    PeerId, StreamProtocol,
};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Upper bound on a single block request or response.
pub const MAX_BLOCK_RESPONSE: u64 = 128 * 1024 * 1024;

/// Owner-shard protocols advertised by every sidecar. C=32 today;
/// `owner_index` wraps so a larger composer id still lands on a lane.
pub const OWNER_LANES: u32 = 32;

pub const PROTO_CTL: &str = "/px/block-ctl/1.0.0";
pub const PROTO_CKPT: &str = "/px/block-ckpt/1.0.0";
pub const PROTO_LEGACY: &str = "/px/block/1.0.0";

pub const OWNER_PROTOS: [&str; OWNER_LANES as usize] = [
    "/px/block-owner/0/1.0.0",
    "/px/block-owner/1/1.0.0",
    "/px/block-owner/2/1.0.0",
    "/px/block-owner/3/1.0.0",
    "/px/block-owner/4/1.0.0",
    "/px/block-owner/5/1.0.0",
    "/px/block-owner/6/1.0.0",
    "/px/block-owner/7/1.0.0",
    "/px/block-owner/8/1.0.0",
    "/px/block-owner/9/1.0.0",
    "/px/block-owner/10/1.0.0",
    "/px/block-owner/11/1.0.0",
    "/px/block-owner/12/1.0.0",
    "/px/block-owner/13/1.0.0",
    "/px/block-owner/14/1.0.0",
    "/px/block-owner/15/1.0.0",
    "/px/block-owner/16/1.0.0",
    "/px/block-owner/17/1.0.0",
    "/px/block-owner/18/1.0.0",
    "/px/block-owner/19/1.0.0",
    "/px/block-owner/20/1.0.0",
    "/px/block-owner/21/1.0.0",
    "/px/block-owner/22/1.0.0",
    "/px/block-owner/23/1.0.0",
    "/px/block-owner/24/1.0.0",
    "/px/block-owner/25/1.0.0",
    "/px/block-owner/26/1.0.0",
    "/px/block-owner/27/1.0.0",
    "/px/block-owner/28/1.0.0",
    "/px/block-owner/29/1.0.0",
    "/px/block-owner/30/1.0.0",
    "/px/block-owner/31/1.0.0",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lane {
    Ctl,
    Ckpt,
    Legacy,
    Owner(u32),
}

impl Lane {
    pub fn owner_index(composer: u32) -> u32 {
        composer % OWNER_LANES
    }

    pub fn from_query(ch: Option<&str>, owner: Option<u32>) -> Self {
        match ch.unwrap_or("block") {
            "ctl" | "control" => Lane::Ctl,
            "ckpt" | "checkpoint" => Lane::Ckpt,
            "owner" => Lane::Owner(Self::owner_index(owner.unwrap_or(0))),
            _ => Lane::Legacy,
        }
    }

    pub fn protocol(self) -> StreamProtocol {
        match self {
            Lane::Ctl => StreamProtocol::new(PROTO_CTL),
            Lane::Ckpt => StreamProtocol::new(PROTO_CKPT),
            Lane::Legacy => StreamProtocol::new(PROTO_LEGACY),
            Lane::Owner(i) => {
                StreamProtocol::new(OWNER_PROTOS[Self::owner_index(i) as usize])
            }
        }
    }

    /// HTTP /push waiter. Outward ladder (F4): this waiter must outlive
    /// the libp2p request timeout or a push that eventually SUCCEEDS is
    /// reported to the caller as 504/502 -- the false-failure class that
    /// armed the aa32 push blacklist against live trainers. The 45s ctl
    /// short-circuit sat under the 180s rr budget for exactly that
    /// failure shape.
    pub fn http_timeout(self) -> Duration {
        let rr = std::env::var("MESH_PX_BLOCK_REQUEST_TIMEOUT_S")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(180);
        Duration::from_secs(rr + 10)
    }

    /// How many TCP flows a push may stripe across.
    ///
    /// Control never stripes (one small request). Owner bulk may use two
    /// so a 20-30 MB Relora batch is not stuck on one 8 MB/s flow, but
    /// must not consume the whole pool — that is how Relora starved
    /// GDN2C (every connection busy with one striped push).
    pub fn max_stripes(self) -> usize {
        match self {
            Lane::Ctl => 1,
            Lane::Owner(_) => 2,
            Lane::Ckpt | Lane::Legacy => 16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockRequest {
    pub cid: String,
    #[serde(default)]
    pub size_only: bool,
    pub range: Option<(u64, u64)>,
    #[serde(default, with = "serde_bytes")]
    pub push: Option<Vec<u8>>,
    #[serde(default)]
    pub total: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BlockResponse {
    Data(#[serde(with = "serde_bytes")] Vec<u8>),
    Size(u64),
    NotFound,
    Error(String),
    Accepted,
}

pub type BlockRr = request_response::cbor::Behaviour<BlockRequest, BlockResponse>;

pub fn block_codec() -> request_response::cbor::codec::Codec<BlockRequest, BlockResponse> {
    request_response::cbor::codec::Codec::<BlockRequest, BlockResponse>::default()
        .set_request_size_maximum(MAX_BLOCK_RESPONSE)
        .set_response_size_maximum(MAX_BLOCK_RESPONSE)
}

pub fn block_rr(proto: StreamProtocol, timeout: Duration) -> BlockRr {
    request_response::cbor::Behaviour::with_codec(
        block_codec(),
        [(proto, ProtocolSupport::Full)],
        request_response::Config::default().with_request_timeout(timeout),
    )
}

pub fn owner_rr(index: u32, timeout: Duration) -> BlockRr {
    block_rr(Lane::Owner(index).protocol(), timeout)
}

/// Inclusive byte ranges, at most `max_stripes` pieces and never more
/// than one piece per live congestion-control flow.
pub fn stripe_spans_capped(len: u64, conns: usize, max_stripes: usize) -> Vec<(u64, u64)> {
    if len == 0 {
        return Vec::new();
    }
    let min_stripe = 2 * 1024 * 1024;
    let cap = max_stripes.max(1);
    if len < min_stripe || conns <= 1 || cap <= 1 {
        return vec![(0, len - 1)];
    }
    let n = conns
        .min(cap)
        .min((len / min_stripe).max(1) as usize)
        .max(1);
    let chunk = (len + n as u64 - 1) / n as u64;
    (0..n)
        .map(|i| {
            let lo = i as u64 * chunk;
            let hi = (lo + chunk - 1).min(len - 1);
            (lo, hi)
        })
        .filter(|(lo, hi)| lo <= hi)
        .collect()
}

#[allow(dead_code)]
pub fn stripe_spans(len: u64, conns: usize) -> Vec<(u64, u64)> {
    stripe_spans_capped(len, conns, 16)
}

pub fn stripe_for_lane(lane: Lane, len: u64, conns: usize) -> Vec<(u64, u64)> {
    stripe_spans_capped(len, conns, lane.max_stripes())
}

/// Placeholder so call sites that only need a PeerId type stay compiling
/// when this module is unit-tested without a swarm.
#[allow(dead_code)]
pub fn _peer_id_marker() -> Option<PeerId> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_wraps_at_thirty_two() {
        assert_eq!(Lane::owner_index(0), 0);
        assert_eq!(Lane::owner_index(31), 31);
        assert_eq!(Lane::owner_index(32), 0);
        assert_eq!(Lane::owner_index(47), 15);
    }

    #[test]
    fn query_defaults_to_legacy() {
        assert_eq!(Lane::from_query(None, None), Lane::Legacy);
        assert_eq!(Lane::from_query(Some("block"), None), Lane::Legacy);
        assert_eq!(Lane::from_query(Some("ctl"), None), Lane::Ctl);
        assert_eq!(Lane::from_query(Some("ckpt"), None), Lane::Ckpt);
        assert_eq!(Lane::from_query(Some("owner"), Some(39)), Lane::Owner(7));
    }

    #[test]
    fn owner_protocols_are_unique_and_static() {
        let mut seen = std::collections::HashSet::new();
        for p in OWNER_PROTOS {
            assert!(seen.insert(p), "duplicate {p}");
            assert!(p.starts_with("/px/block-owner/"));
            assert!(p.ends_with("/1.0.0"));
        }
        assert_eq!(seen.len(), OWNER_LANES as usize);
    }

    #[test]
    fn control_never_stripes() {
        let spans = stripe_for_lane(Lane::Ctl, 32 * 1024 * 1024, 8);
        assert_eq!(spans.len(), 1);
    }

    #[test]
    fn owner_stripes_at_most_two() {
        let spans = stripe_for_lane(Lane::Owner(3), 32 * 1024 * 1024, 8);
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn http_waiters_outlive_request_timeout() {
        let request_seconds = std::env::var("MESH_PX_BLOCK_REQUEST_TIMEOUT_S")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(180);
        for lane in [Lane::Ctl, Lane::Owner(0), Lane::Ckpt, Lane::Legacy] {
            assert_eq!(lane.http_timeout(), Duration::from_secs(request_seconds + 10));
        }
    }
}
