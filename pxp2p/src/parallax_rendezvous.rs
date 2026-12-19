//! D8 rendezvous responder (B4.8). Pure: it does not bind a socket.
//!
//! Default is off. Effective D8 is on only when the caller passes the run-object
//! flag `rendezvous_enabled=true`. Absence is off.
//!
//! [RULING-PENDING T-8] No public-DHT proxy. Kad, training, trunk, mailbox, and
//! corpus requests are refused. The responder serves Identify, peer records it
//! has verified through the caller's resolver, and bootstrap bundles this node
//! assembled.
//!
//! A reply is one B6.3 status. D8 off and a refused kind are `ROLE_DENIED` (22)
//! with detail `D8_DISABLED` or the kind name, matching `parallax_node.rs:2196`.
//! Over budget is `RATE_LIMITED` (30). The joiner-side `rendezvous_only_status`
//! stays B4.5 `D8_DISABLED` (23).
//!
//! [DECISION] T6-RATE: the AT-17 socket budget applied here is the B4.8 RPC cap,
//! 4 per second per peer and 32 per second total. A hit at time `t` counts while
//! `now - t < 1000`. Served responses never exceed that budget.
//!
//! [DECISION] T6-SOCKET: `non_loopback_socket` is always false. `listens` is the
//! permission bit for the X2 wiring window.

use crate::parallax_bootstrap::{D8_DISABLED, BootstrapCode};
use crate::parallax_cbor::{cid, verify, DynStatus};
use std::collections::BTreeSet;

pub const WINDOW_MS: u64 = 1000;
pub const PER_PEER: usize = 4;
pub const TOTAL: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeKind {
    Identify,
    PeerRecord,
    Bootstrap,
    Kad,
    Training,
    Trunk,
    Mailbox,
    Corpus,
    Other,
}

impl ServeKind {
    pub fn name(self) -> &'static str {
        match self {
            ServeKind::Identify => "identify",
            ServeKind::PeerRecord => "peer-record",
            ServeKind::Bootstrap => "bootstrap",
            ServeKind::Kad => "kad",
            ServeKind::Training => "training",
            ServeKind::Trunk => "trunk",
            ServeKind::Mailbox => "mailbox",
            ServeKind::Corpus => "corpus",
            ServeKind::Other => "other",
        }
    }
}

/// One B6.3 code. `detail` is `D8_DISABLED` or the refused kind. It is empty
/// for `OK` and `RATE_LIMITED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServeOutcome {
    pub served: bool,
    pub code: u16,
    pub name: &'static str,
    pub detail: &'static str,
}

const RATE_LIMITED: ServeOutcome = ServeOutcome {
    served: false,
    code: 30,
    name: "RATE_LIMITED",
    detail: "",
};

const OK_OUTCOME: ServeOutcome = ServeOutcome {
    served: true,
    code: 0,
    name: "OK",
    detail: "",
};

fn role_denied(detail: &'static str) -> ServeOutcome {
    ServeOutcome {
        served: false,
        code: 22,
        name: "ROLE_DENIED",
        detail,
    }
}

pub struct RendezvousResponder {
    enabled: bool,
    verified: BTreeSet<Vec<u8>>,
    bundles: BTreeSet<Vec<u8>>,
    hits: Vec<(u64, Vec<u8>)>,
}

impl Default for RendezvousResponder {
    fn default() -> Self {
        Self::from_run_flag(None)
    }
}

impl RendezvousResponder {
    /// `None` and `Some(false)` stay off. Only an explicit true opens the responder.
    /// The trust-store resolver is supplied per record, not stored here.
    pub fn from_run_flag(flag: Option<bool>) -> Self {
        Self {
            enabled: flag == Some(true),
            verified: BTreeSet::new(),
            bundles: BTreeSet::new(),
            hits: Vec::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn listens(&self) -> bool {
        self.enabled
    }

    pub fn non_loopback_socket(&self) -> bool {
        false
    }

    /// Hits that survived the last `serve` retain. The window is 1000 ms.
    pub fn served_in_window(&self) -> usize {
        self.hits.len()
    }

    /// Remember a peer-record the caller's resolver accepts.
    /// The wiring window passes the trust-store resolver.
    pub fn note_verified_record<F: Fn(&[u8]) -> Option<[u8; 32]>>(
        &mut self,
        envelope: &[u8],
        resolve: F,
    ) -> Result<(), DynStatus> {
        verify("peer-record", envelope, resolve)?;
        self.verified.insert(envelope.to_vec());
        Ok(())
    }

    /// Remember a BootstrapBundle this node assembled. Serve looks up its CID.
    pub fn note_assembled_bundle(&mut self, bundle: &[u8]) {
        self.bundles.insert(cid(bundle));
    }

    pub fn serve(
        &mut self,
        kind: ServeKind,
        peer: &[u8],
        now: u64,
        bytes: Option<&[u8]>,
    ) -> ServeOutcome {
        if !self.enabled {
            return role_denied("D8_DISABLED");
        }
        if !allowed(kind, bytes, &self.verified, &self.bundles) {
            return role_denied(kind.name());
        }
        self.hits
            .retain(|(t, _)| now.saturating_sub(*t) < WINDOW_MS);
        let peer_n = self.hits.iter().filter(|(_, p)| p.as_slice() == peer).count();
        if peer_n >= PER_PEER || self.hits.len() >= TOTAL {
            return RATE_LIMITED;
        }
        self.hits.push((now, peer.to_vec()));
        OK_OUTCOME
    }
}

fn allowed(
    kind: ServeKind,
    bytes: Option<&[u8]>,
    verified: &BTreeSet<Vec<u8>>,
    bundles: &BTreeSet<Vec<u8>>,
) -> bool {
    match kind {
        ServeKind::Identify => true,
        ServeKind::PeerRecord => bytes.is_some_and(|b| verified.contains(b)),
        ServeKind::Bootstrap => bytes.is_some_and(|b| bundles.contains(&cid(b))),
        ServeKind::Kad
        | ServeKind::Training
        | ServeKind::Trunk
        | ServeKind::Mailbox
        | ServeKind::Corpus
        | ServeKind::Other => false,
    }
}

/// Joiner side: a bootstrap that offers only a rendezvous cert, with D8 off.
/// This stays a B4.5 code. Responder replies do not use it.
pub fn rendezvous_only_status(d8_enabled: bool) -> BootstrapCode {
    if d8_enabled {
        crate::parallax_bootstrap::OK
    } else {
        D8_DISABLED
    }
}
