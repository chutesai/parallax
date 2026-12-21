//! Admission gate of a relay-role node: who may be served what.
//!
//! Pure rules, no swarm side effects. The relay process that verifies
//! admission records pushes the set of admitted peer ids over the local
//! control API; the node combines that set with the relay set it already
//! validates and classes every inbound peer:
//!
//! * `Trusted`: a member of the validated relay set. Served as before.
//! * `Admitted`: in the pushed set and not expired. Served the request
//!   protocols as before; no routing or gossip stream.
//! * `Guest`: anyone else. Served only the first-contact documents, inside a
//!   per-connection budget, and refused by name otherwise.
//!
//! The gate fails closed: before the first accepted push the set is empty,
//! and every entry carries its own expiry, so a relay process that stops
//! pushing admits nobody once the entries it last pushed have expired.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;

/// Most peer ids one push may carry. A larger push is refused whole.
pub const ADMITTED_CAP: usize = 4096;
/// Ed25519 identity multihash: `00 24 08 01 12 20` then the 32-byte key.
pub const PEER_ID_LEN: usize = 38;
const PEER_ID_PREFIX: [u8; 6] = [0x00, 0x24, 0x08, 0x01, 0x12, 0x20];
/// First word of every refusal this gate sends or reports.
pub const REFUSED_NOT_ADMITTED: &str = "REFUSED_NOT_ADMITTED";

/// Requests a guest connection is served before it is refused: one complete
/// first contact (peer record, bundle, head) with room for a retry of each.
pub const GUEST_BURST: u32 = 8;
/// Guest requests regained per second on one connection.
pub const GUEST_REFILL_PER_S: u32 = 1;
/// Bodies one served bundle may grant a guest: the bundle leaves out at most
/// this many, and a guest is sent each of them at most once.
pub const GUEST_BODIES: usize = 64;
/// Refusals after which a guest connection is closed.
pub const GUEST_REFUSALS_BEFORE_CLOSE: u32 = 3;
/// A guest connection older than this is closed.
pub const GUEST_MAX_AGE_MS: u64 = 60_000;
/// Guest connections held at once. One more is closed at establishment.
pub const GUEST_CONNECTIONS: usize = 64;
/// Guest connections one remote address may open in one window. A budget is
/// per connection, so without this a guest regains it by reconnecting.
pub const GUEST_CONNECTS_PER_ADDRESS: u32 = 16;
pub const GUEST_CONNECT_WINDOW_MS: u64 = 60_000;
/// Remote addresses counted at once. With the table full of live windows a
/// guest from one more address is closed at establishment.
pub const GUEST_ADDRESSES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerClass {
    Trusted,
    Admitted,
    Guest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Served {
    /// The node's own signed peer record.
    PeerRecord,
    /// The companion peer record in the stock envelope.
    StockRecord,
    /// The signed first-contact bundle of the current head.
    Bundle,
    /// The signed head pointer and head.
    Head,
    /// One content-addressed body of the head closure.
    Blob,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Serve,
    Refuse(&'static str),
    RefuseAndClose(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PushError {
    /// The sequence is not above the one already held.
    Stale { held: u64 },
    TooMany { count: usize },
    BadPeerId { index: usize },
    Duplicate { index: usize },
}

impl std::fmt::Display for PushError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PushError::Stale { held } => write!(f, "REFUSED_STALE held sequence {held}"),
            PushError::TooMany { count } => {
                write!(f, "REFUSED_BOUND {count} entries over {ADMITTED_CAP}")
            }
            PushError::BadPeerId { index } => write!(f, "REFUSED_PEER_ID entry {index}"),
            PushError::Duplicate { index } => write!(f, "REFUSED_DUPLICATE entry {index}"),
        }
    }
}

pub fn well_formed_peer_id(peer: &[u8]) -> bool {
    peer.len() == PEER_ID_LEN && peer[..6] == PEER_ID_PREFIX
}

/// The admitted peer ids, replaced whole by each accepted push.
#[derive(Debug, Default, Clone)]
pub struct AdmittedSet {
    sequence: Option<u64>,
    peers: BTreeMap<Vec<u8>, u64>,
}

impl AdmittedSet {
    pub fn sequence(&self) -> Option<u64> {
        self.sequence
    }

    pub fn len(&self) -> usize {
        self.peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }

    /// Replace the whole set. `entries` are `(peer id, expiry in unix ms)`.
    /// Nothing changes unless the whole push is accepted.
    pub fn replace(&mut self, sequence: u64, entries: &[(Vec<u8>, u64)]) -> Result<usize, PushError> {
        if let Some(held) = self.sequence {
            if sequence <= held {
                return Err(PushError::Stale { held });
            }
        }
        if entries.len() > ADMITTED_CAP {
            return Err(PushError::TooMany { count: entries.len() });
        }
        let mut next = BTreeMap::new();
        for (index, (peer, expires)) in entries.iter().enumerate() {
            if !well_formed_peer_id(peer) {
                return Err(PushError::BadPeerId { index });
            }
            if next.insert(peer.clone(), *expires).is_some() {
                return Err(PushError::Duplicate { index });
            }
        }
        self.sequence = Some(sequence);
        self.peers = next;
        Ok(self.peers.len())
    }

    /// True only for a pushed entry whose expiry is still ahead of `now_ms`.
    pub fn admits(&self, peer: &[u8], now_ms: u64) -> bool {
        self.peers.get(peer).is_some_and(|expires| now_ms < *expires)
    }

    pub fn live(&self, now_ms: u64) -> usize {
        self.peers.values().filter(|expires| now_ms < **expires).count()
    }
}

/// What one guest connection has used.
#[derive(Debug, Clone)]
pub struct GuestBudget {
    opened_ms: u64,
    tokens: u32,
    refilled_ms: u64,
    bodies: BTreeSet<Vec<u8>>,
    refusals: u32,
}

impl GuestBudget {
    pub fn new(now_ms: u64) -> Self {
        Self {
            opened_ms: now_ms,
            tokens: GUEST_BURST,
            refilled_ms: now_ms,
            bodies: BTreeSet::new(),
            refusals: 0,
        }
    }

    pub fn refusals(&self) -> u32 {
        self.refusals
    }

    pub fn expired(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.opened_ms) >= GUEST_MAX_AGE_MS
    }

    /// The bundle just served on this connection left these bodies out. They
    /// replace any earlier grant; more than the bound grants none.
    pub fn grant_bodies(&mut self, omitted: impl IntoIterator<Item = Vec<u8>>) {
        let next: BTreeSet<Vec<u8>> = omitted.into_iter().collect();
        self.bodies = if next.len() > GUEST_BODIES { BTreeSet::new() } else { next };
    }

    fn refill(&mut self, now_ms: u64) {
        let whole_seconds = now_ms.saturating_sub(self.refilled_ms) / 1000;
        if whole_seconds == 0 {
            return;
        }
        let gained = whole_seconds.saturating_mul(u64::from(GUEST_REFILL_PER_S));
        self.tokens = u64::from(self.tokens).saturating_add(gained).min(u64::from(GUEST_BURST)) as u32;
        self.refilled_ms = self.refilled_ms.saturating_add(whole_seconds * 1000);
    }

    fn refuse(&mut self, reason: &'static str) -> Decision {
        self.refusals = self.refusals.saturating_add(1);
        if self.refusals >= GUEST_REFUSALS_BEFORE_CLOSE {
            Decision::RefuseAndClose(reason)
        } else {
            Decision::Refuse(reason)
        }
    }

    /// Decide one guest request. `body` is the content id of a blob request.
    pub fn decide(&mut self, what: Served, body: Option<&[u8]>, now_ms: u64) -> Decision {
        if self.expired(now_ms) {
            return Decision::RefuseAndClose("guest connection age");
        }
        match what {
            Served::StockRecord => self.refuse("protocol not open to guests"),
            Served::Blob => {
                // Paid for by the bundle request that granted it; sent once.
                if body.is_some_and(|cid| self.bodies.remove(cid)) {
                    Decision::Serve
                } else {
                    self.refuse("body not granted by a served bundle")
                }
            }
            Served::PeerRecord | Served::Bundle | Served::Head => {
                self.refill(now_ms);
                if self.tokens == 0 {
                    return self.refuse("guest request budget");
                }
                self.tokens -= 1;
                Decision::Serve
            }
        }
    }
}

/// Counts guest connections per remote address in fixed windows.
#[derive(Debug, Default)]
pub struct GuestDoor {
    seen: BTreeMap<IpAddr, (u64, u32)>,
}

impl GuestDoor {
    /// True when a guest connection from `address` may be kept.
    pub fn admit(&mut self, address: IpAddr, now_ms: u64) -> bool {
        let live = |start: u64| now_ms.saturating_sub(start) < GUEST_CONNECT_WINDOW_MS;
        if self.seen.len() >= GUEST_ADDRESSES && !self.seen.contains_key(&address) {
            self.seen.retain(|_, (start, _)| live(*start));
            if self.seen.len() >= GUEST_ADDRESSES {
                return false;
            }
        }
        let row = self.seen.entry(address).or_insert((now_ms, 0));
        if !live(row.0) {
            *row = (now_ms, 0);
        }
        row.1 = row.1.saturating_add(1);
        row.1 <= GUEST_CONNECTS_PER_ADDRESS
    }

    pub fn addresses(&self) -> usize {
        self.seen.len()
    }
}

/// Decide a request from a peer of the given class.
pub fn decide(
    class: PeerClass,
    what: Served,
    guest: Option<&mut GuestBudget>,
    body: Option<&[u8]>,
    now_ms: u64,
) -> Decision {
    match class {
        PeerClass::Trusted | PeerClass::Admitted => Decision::Serve,
        PeerClass::Guest => match guest {
            Some(budget) => budget.decide(what, body, now_ms),
            // No budget was opened for this connection: fail closed.
            None => Decision::RefuseAndClose("guest connection unknown"),
        },
    }
}

/// Class of an inbound peer. `trusted` is the relay-set membership the node
/// already validates; it wins over the pushed set.
pub fn classify(trusted: bool, admitted: &AdmittedSet, peer: &[u8], now_ms: u64) -> PeerClass {
    if trusted {
        PeerClass::Trusted
    } else if admitted.admits(peer, now_ms) {
        PeerClass::Admitted
    } else {
        PeerClass::Guest
    }
}

/// The wire text of a refusal: the name first, then the reason.
pub fn refusal_detail(reason: &str) -> String {
    format!("{REFUSED_NOT_ADMITTED} {reason}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pid(n: u8) -> Vec<u8> {
        let mut out = PEER_ID_PREFIX.to_vec();
        out.extend([n; 32]);
        out
    }

    #[test]
    fn never_pushed_set_admits_nobody_and_guests_are_bounded() {
        let set = AdmittedSet::default();
        assert_eq!(set.sequence(), None);
        assert!(!set.admits(&pid(1), 0));
        assert_eq!(classify(false, &set, &pid(1), 0), PeerClass::Guest);
        assert_eq!(classify(true, &set, &pid(1), 0), PeerClass::Trusted);
        // A guest with no opened budget is refused and closed, never served.
        assert_eq!(
            decide(PeerClass::Guest, Served::Bundle, None, None, 0),
            Decision::RefuseAndClose("guest connection unknown")
        );
    }

    #[test]
    fn push_replaces_whole_set_and_refuses_stale_or_equal_sequence() {
        let mut set = AdmittedSet::default();
        assert_eq!(set.replace(5, &[(pid(1), 100), (pid(2), 100)]), Ok(2));
        assert!(set.admits(&pid(1), 99) && set.admits(&pid(2), 99));
        // Replace-all: an entry left out of the next push is gone.
        assert_eq!(set.replace(6, &[(pid(2), 100)]), Ok(1));
        assert!(!set.admits(&pid(1), 99));
        assert!(set.admits(&pid(2), 99));
        // An equal or older sequence changes nothing.
        assert_eq!(set.replace(6, &[(pid(1), 100)]), Err(PushError::Stale { held: 6 }));
        assert_eq!(set.replace(2, &[(pid(1), 100)]), Err(PushError::Stale { held: 6 }));
        assert!(!set.admits(&pid(1), 99));
        assert_eq!(set.sequence(), Some(6));
        // An empty push at a newer sequence empties the set.
        assert_eq!(set.replace(7, &[]), Ok(0));
        assert!(!set.admits(&pid(2), 99));
    }

    #[test]
    fn entry_expires_at_its_own_time() {
        let mut set = AdmittedSet::default();
        set.replace(1, &[(pid(1), 1_000), (pid(2), 2_000)]).unwrap();
        assert!(set.admits(&pid(1), 999));
        assert!(!set.admits(&pid(1), 1_000));
        assert!(set.admits(&pid(2), 1_000));
        assert_eq!(set.live(1_000), 1);
        assert_eq!(classify(false, &set, &pid(1), 1_000), PeerClass::Guest);
        assert_eq!(classify(false, &set, &pid(2), 1_000), PeerClass::Admitted);
    }

    #[test]
    fn push_over_the_bound_or_malformed_is_refused_whole() {
        let mut set = AdmittedSet::default();
        set.replace(1, &[(pid(9), 100)]).unwrap();
        let many: Vec<(Vec<u8>, u64)> = (0..=ADMITTED_CAP)
            .map(|i| {
                let mut p = PEER_ID_PREFIX.to_vec();
                p.extend((i as u64).to_be_bytes());
                p.extend([0u8; 24]);
                (p, 100)
            })
            .collect();
        assert_eq!(
            set.replace(2, &many),
            Err(PushError::TooMany { count: ADMITTED_CAP + 1 })
        );
        assert_eq!(set.replace(2, &many[..ADMITTED_CAP]), Ok(ADMITTED_CAP));
        assert_eq!(
            set.replace(3, &[(pid(1), 100), (vec![1; 38], 100)]),
            Err(PushError::BadPeerId { index: 1 })
        );
        assert_eq!(
            set.replace(3, &[(pid(1), 100), (pid(1)[..37].to_vec(), 100)]),
            Err(PushError::BadPeerId { index: 1 })
        );
        assert_eq!(
            set.replace(3, &[(pid(1), 100), (pid(1), 200)]),
            Err(PushError::Duplicate { index: 1 })
        );
        // Every refused push left the accepted one in place.
        assert_eq!(set.sequence(), Some(2));
        assert_eq!(set.len(), ADMITTED_CAP);
    }

    #[test]
    fn trusted_and_admitted_peers_are_served_everything() {
        for class in [PeerClass::Trusted, PeerClass::Admitted] {
            for what in [Served::PeerRecord, Served::StockRecord, Served::Bundle, Served::Head, Served::Blob] {
                for _ in 0..1000 {
                    assert_eq!(decide(class, what, None, Some(&[7u8; 4][..]), 0), Decision::Serve);
                }
            }
        }
    }

    #[test]
    fn guest_is_served_first_contact_inside_a_budget_then_refused_then_closed() {
        let mut budget = GuestBudget::new(0);
        for _ in 0..GUEST_BURST {
            assert_eq!(budget.decide(Served::Bundle, None, 0), Decision::Serve);
        }
        assert_eq!(budget.decide(Served::Head, None, 0), Decision::Refuse("guest request budget"));
        assert_eq!(budget.decide(Served::PeerRecord, None, 0), Decision::Refuse("guest request budget"));
        assert_eq!(
            budget.decide(Served::Bundle, None, 0),
            Decision::RefuseAndClose("guest request budget")
        );
        // One second later one request is regained; the refusals stay counted.
        let mut budget = GuestBudget::new(0);
        for _ in 0..GUEST_BURST {
            budget.decide(Served::Head, None, 0);
        }
        assert_eq!(budget.decide(Served::Head, None, 999), Decision::Refuse("guest request budget"));
        assert_eq!(budget.decide(Served::Head, None, 1_000), Decision::Serve);
        assert_eq!(budget.decide(Served::Head, None, 1_001), Decision::Refuse("guest request budget"));
        assert_eq!(budget.refusals(), 2);
    }

    #[test]
    fn guest_gets_only_the_bodies_its_bundle_left_out_and_each_once() {
        let mut budget = GuestBudget::new(0);
        let (a, b, c) = (vec![1u8; 34], vec![2u8; 34], vec![3u8; 34]);
        // Nothing is granted before a bundle was served.
        assert_eq!(
            budget.decide(Served::Blob, Some(&a), 0),
            Decision::Refuse("body not granted by a served bundle")
        );
        assert_eq!(
            budget.decide(Served::StockRecord, None, 0),
            Decision::Refuse("protocol not open to guests")
        );
        budget.grant_bodies([a.clone(), b.clone()]);
        assert_eq!(budget.decide(Served::Blob, Some(&a), 0), Decision::Serve);
        assert_eq!(budget.decide(Served::Blob, Some(&b), 0), Decision::Serve);
        // A second request for the same body, and any other body, close it.
        assert_eq!(
            budget.decide(Served::Blob, Some(&a), 0),
            Decision::RefuseAndClose("body not granted by a served bundle")
        );
        assert_eq!(
            budget.decide(Served::Blob, Some(&c), 0),
            Decision::RefuseAndClose("body not granted by a served bundle")
        );
        // A grant over the bound grants nothing.
        let mut budget = GuestBudget::new(0);
        budget.grant_bodies((0..=GUEST_BODIES).map(|i| (i as u64).to_be_bytes().to_vec()));
        assert_eq!(
            budget.decide(Served::Blob, Some(&0u64.to_be_bytes()), 0),
            Decision::Refuse("body not granted by a served bundle")
        );
    }

    #[test]
    fn guest_connection_is_closed_at_its_age_limit() {
        let mut budget = GuestBudget::new(10);
        assert!(!budget.expired(10 + GUEST_MAX_AGE_MS - 1));
        assert!(budget.expired(10 + GUEST_MAX_AGE_MS));
        assert_eq!(
            budget.decide(Served::PeerRecord, None, 10 + GUEST_MAX_AGE_MS),
            Decision::RefuseAndClose("guest connection age")
        );
    }

    #[test]
    fn guest_reconnects_from_one_address_are_bounded_per_window() {
        let a: IpAddr = "192.0.2.1".parse().unwrap();
        let b: IpAddr = "192.0.2.2".parse().unwrap();
        let mut door = GuestDoor::default();
        for _ in 0..GUEST_CONNECTS_PER_ADDRESS {
            assert!(door.admit(a, 0));
        }
        assert!(!door.admit(a, 1));
        assert!(!door.admit(a, GUEST_CONNECT_WINDOW_MS - 1));
        // Another address has its own count; a new window starts a new count.
        assert!(door.admit(b, 1));
        assert!(door.admit(a, GUEST_CONNECT_WINDOW_MS));
    }

    #[test]
    fn full_address_table_refuses_new_addresses_until_windows_end() {
        let mut door = GuestDoor::default();
        let address = |i: u32| IpAddr::from(std::net::Ipv4Addr::from(0x0a00_0000 + i));
        for i in 0..GUEST_ADDRESSES as u32 {
            assert!(door.admit(address(i), 0));
        }
        assert!(!door.admit(address(GUEST_ADDRESSES as u32), 1));
        assert!(door.admit(address(5), 1), "a counted address keeps its own budget");
        assert_eq!(door.addresses(), GUEST_ADDRESSES);
        assert!(door.admit(address(GUEST_ADDRESSES as u32), GUEST_CONNECT_WINDOW_MS + 1));
        assert!(door.addresses() <= 2);
    }

    #[test]
    fn refusal_text_starts_with_the_name() {
        assert!(refusal_detail("guest request budget").starts_with("REFUSED_NOT_ADMITTED "));
        assert!(well_formed_peer_id(&pid(3)));
        assert!(!well_formed_peer_id(&[]));
    }
}
