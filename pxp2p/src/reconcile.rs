//! Desired-state registries for self-heal (B3).
//!
//! The swarm loop used to track only LIVE connections: bootstraps were
//! dialed once at startup, `ConnectionClosed` merely dropped the address,
//! and nothing ever redialed. This module keeps what the node WANTS —
//! required peers with addresses and a desired connection count, plus the
//! topic set — so a timer can reconcile actual state against it forever.
//!
//! Backoff is full-jitter exponential (uniform in [floor, ceiling] with the
//! ceiling doubling 250 ms -> 30 s). Network failures retry forever;
//! malformed addresses / identity mismatch are terminal configuration
//! faults that reconciliation must not spin on.

use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

pub const BACKOFF_BASE_MS: u64 = 250;
pub const BACKOFF_CAP_MS: u64 = 30_000;
/// Never retry hotter than this even at attempt 0 with zero jitter.
pub const BACKOFF_FLOOR_MS: u64 = 50;
/// A connection must survive this long before the failure counter resets;
/// resetting on a merely QUEUED dial re-arms the hot loop the backoff
/// exists to prevent.
pub const STABLE_RESET: Duration = Duration::from_secs(5);
/// An in-flight dial with no Established/Error event after this long is
/// presumed swallowed; the guard flag is cleared so the peer is not
/// wedged out of reconciliation forever.
pub const DIAL_STUCK: Duration = Duration::from_secs(120);
/// Opportunistic peers stop being redialed after this many consecutive
/// failures until something re-ensures them. Required peers never park.
pub const OPPORTUNISTIC_MAX_ATTEMPTS: u32 = 12;

static JITTER_STATE: AtomicU64 = AtomicU64::new(0);

fn jitter_below(max: u64) -> u64 {
    if max == 0 {
        return 0;
    }
    let mut s = JITTER_STATE.load(Ordering::Relaxed);
    if s == 0 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        s = nanos ^ ((std::process::id() as u64) << 32) | 1;
    }
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    JITTER_STATE.store(s, Ordering::Relaxed);
    (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) % max
}

/// Full-jitter delay for the Nth consecutive failure (0-based attempt count
/// AFTER increment, i.e. pass the new `attempts` value).
pub fn backoff_delay(attempts: u32) -> Duration {
    let exp = attempts.saturating_sub(1).min(7);
    let ceiling = BACKOFF_BASE_MS
        .saturating_mul(1u64 << exp)
        .min(BACKOFF_CAP_MS);
    Duration::from_millis(
        (BACKOFF_FLOOR_MS + jitter_below(ceiling)).min(BACKOFF_CAP_MS),
    )
}

pub type ConnectWaiter = oneshot::Sender<Result<String, String>>;

pub struct DesiredPeer {
    pub addrs: Vec<Multiaddr>,
    pub addr_idx: usize,
    pub required: bool,
    pub want_conns: usize,
    pub attempts: u32,
    pub next_retry: Instant,
    pub last_error: Option<String>,
    pub terminal: Option<String>,
    pub dial_in_flight: bool,
    pub dial_started: Option<Instant>,
    /// The ConnectionId of the ONE tracked in-flight dial. Outcomes
    /// carrying a different id (kad, AutoNAT, the legacy pool-fill dial,
    /// or a stale attempt from before a guard reset) must not clear the
    /// guard, count a failure, or drain waiters (B3+ P1: one peer-wide
    /// boolean let any old outcome clobber a newer dial's state).
    pub dial_conn_id: Option<ConnectionId>,
    /// Bumps each time the peer transitions 0 -> >=1 live connections; a
    /// changed epoch tells Python a fresh session may need re-registration.
    pub epoch: u64,
    pub connected_since: Option<Instant>,
    pub waiters: Vec<ConnectWaiter>,
}

impl DesiredPeer {
    fn new(required: bool, want_conns: usize, now: Instant) -> Self {
        Self {
            addrs: Vec::new(),
            addr_idx: 0,
            required,
            want_conns: want_conns.max(1),
            attempts: 0,
            next_retry: now,
            last_error: None,
            terminal: None,
            dial_in_flight: false,
            dial_started: None,
            dial_conn_id: None,
            epoch: 0,
            connected_since: None,
            waiters: Vec::new(),
        }
    }

    /// Addresses in rotation order, current position first.
    pub fn rotated_addrs(&self) -> Vec<Multiaddr> {
        if self.addrs.is_empty() {
            return Vec::new();
        }
        let n = self.addrs.len();
        let start = self.addr_idx % n;
        (0..n).map(|i| self.addrs[(start + i) % n].clone()).collect()
    }

    pub fn status_json(&self, conns: usize, now: Instant) -> serde_json::Value {
        serde_json::json!({
            "required": self.required,
            "want_conns": self.want_conns,
            "conns": conns,
            "attempts": self.attempts,
            "backoff_ms": self.next_retry.saturating_duration_since(now).as_millis() as u64,
            "dial_in_flight": self.dial_in_flight,
            "last_error": self.last_error,
            "terminal": self.terminal,
            "epoch": self.epoch,
            "stable_s": self.connected_since.map(|t| now.duration_since(t).as_secs_f64()),
            "waiters": self.waiters.len(),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DialKind {
    /// No live connection: establish the base connection.
    Base,
    /// Pool below target: replenish only the missing slot(s), one per tick.
    Extra,
}

pub struct DialPlan {
    pub peer: PeerId,
    pub kind: DialKind,
    pub addrs: Vec<Multiaddr>,
}

#[derive(Default)]
pub struct PeerRegistry {
    pub peers: HashMap<PeerId, DesiredPeer>,
}

impl PeerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Upsert. A re-ensure is explicit new intent: it clears a terminal
    /// fault (the config may have been fixed) and un-parks an
    /// opportunistic peer.
    pub fn ensure(
        &mut self,
        peer: PeerId,
        addr: Option<Multiaddr>,
        required: bool,
        want_conns: usize,
        now: Instant,
    ) -> &mut DesiredPeer {
        let dp = self
            .peers
            .entry(peer)
            .or_insert_with(|| DesiredPeer::new(required, want_conns, now));
        dp.required |= required;
        dp.want_conns = dp.want_conns.max(want_conns.max(1));
        if let Some(addr) = addr {
            if !dp.addrs.contains(&addr) {
                dp.addrs.push(addr);
            }
        }
        if dp.terminal.take().is_some() || (!dp.required && dp.attempts >= OPPORTUNISTIC_MAX_ATTEMPTS)
        {
            dp.attempts = 0;
            dp.next_retry = now;
        }
        dp
    }

    /// Record the ConnectionId of the dial that plans() just authorized.
    pub fn note_dial_issued(&mut self, peer: &PeerId, conn_id: ConnectionId) {
        if let Some(dp) = self.peers.get_mut(peer) {
            dp.dial_conn_id = Some(conn_id);
        }
    }

    /// True when an outcome for `conn_id` belongs to the tracked dial.
    /// `None` (an outcome with no id, or a caller without one) is treated
    /// as tracked for pre-incarnation compatibility.
    fn outcome_is_tracked(dp: &DesiredPeer, conn_id: Option<ConnectionId>) -> bool {
        match (dp.dial_conn_id, conn_id) {
            (Some(tracked), Some(seen)) => tracked == seen,
            _ => true,
        }
    }

    /// Any establishment satisfies every "ensure" waiter for the peer.
    /// Returns the waiters to resolve `Ok(peer)`.
    pub fn on_established(
        &mut self,
        peer: &PeerId,
        total_conns: usize,
        now: Instant,
    ) -> Vec<ConnectWaiter> {
        let Some(dp) = self.peers.get_mut(peer) else {
            return Vec::new();
        };
        dp.dial_in_flight = false;
        dp.dial_started = None;
        dp.dial_conn_id = None;
        dp.last_error = None;
        if total_conns >= 1 && dp.connected_since.is_none() {
            dp.connected_since = Some(now);
            dp.epoch += 1;
        }
        std::mem::take(&mut dp.waiters)
    }

    /// Called when a connection closes. Last-close schedules an immediate
    /// redial; a connection that never got stable counts as a failure so a
    /// tight accept-then-drop flap still backs off.
    pub fn on_closed(&mut self, peer: &PeerId, remaining: usize, now: Instant) {
        let Some(dp) = self.peers.get_mut(peer) else {
            return;
        };
        if remaining > 0 {
            return;
        }
        let was_stable = dp
            .connected_since
            .map(|t| now.duration_since(t) >= STABLE_RESET)
            .unwrap_or(false);
        dp.connected_since = None;
        if was_stable {
            dp.attempts = 0;
            dp.next_retry = now;
        } else {
            dp.attempts = dp.attempts.saturating_add(1);
            dp.next_retry = now + backoff_delay(dp.attempts);
        }
    }

    /// Dial outcome was an error. Terminal faults latch and drain waiters;
    /// network faults rotate the address, back off, and retry forever.
    /// Returns waiters to resolve `Err(error)` (honest outcome of THIS
    /// attempt; reconciliation continues regardless).
    pub fn on_dial_failure(
        &mut self,
        peer: &PeerId,
        conn_id: Option<ConnectionId>,
        error: String,
        terminal: bool,
        now: Instant,
    ) -> Vec<ConnectWaiter> {
        let Some(dp) = self.peers.get_mut(peer) else {
            return Vec::new();
        };
        if !Self::outcome_is_tracked(dp, conn_id) {
            // A stale or untracked dial (pool-fill, kad, an attempt from
            // a previous guard incarnation) failed: not our state.
            return Vec::new();
        }
        dp.dial_in_flight = false;
        dp.dial_started = None;
        dp.dial_conn_id = None;
        dp.last_error = Some(error.clone());
        if terminal {
            dp.terminal = Some(error);
            return std::mem::take(&mut dp.waiters);
        }
        dp.attempts = dp.attempts.saturating_add(1);
        if !dp.addrs.is_empty() {
            dp.addr_idx = (dp.addr_idx + 1) % dp.addrs.len();
        }
        dp.next_retry = now + backoff_delay(dp.attempts);
        std::mem::take(&mut dp.waiters)
    }

    /// `DialPeerConditionFalse` — another dial already in flight or the
    /// peer connected meanwhile. Benign: no failure counted.
    pub fn on_dial_condition_false(
        &mut self,
        peer: &PeerId,
        conn_id: Option<ConnectionId>,
        now: Instant,
    ) {
        if let Some(dp) = self.peers.get_mut(peer) {
            if !Self::outcome_is_tracked(dp, conn_id) {
                return;
            }
            dp.dial_in_flight = false;
            dp.dial_started = None;
            dp.dial_conn_id = None;
            dp.next_retry = now + Duration::from_millis(500);
        }
    }

    /// Reconciliation pass: which peers need a dial right now. Marks the
    /// chosen peers dial-in-flight (one base dial per peer at a time).
    pub fn plans(
        &mut self,
        conns: &HashMap<PeerId, usize>,
        now: Instant,
    ) -> Vec<DialPlan> {
        let mut out = Vec::new();
        for (peer, dp) in self.peers.iter_mut() {
            if dp.terminal.is_some() {
                continue;
            }
            let have = conns.get(peer).copied().unwrap_or(0);
            if have >= dp.want_conns {
                if let Some(since) = dp.connected_since {
                    if now.duration_since(since) >= STABLE_RESET {
                        dp.attempts = 0;
                    }
                }
                continue;
            }
            if dp.dial_in_flight {
                match dp.dial_started {
                    Some(t) if now.duration_since(t) < DIAL_STUCK => continue,
                    _ => {
                        dp.dial_in_flight = false;
                        dp.dial_started = None;
                        dp.dial_conn_id = None;
                    }
                }
            }
            if now < dp.next_retry {
                continue;
            }
            if !dp.required && dp.attempts >= OPPORTUNISTIC_MAX_ATTEMPTS {
                continue;
            }
            let addrs = dp.rotated_addrs();
            if addrs.is_empty() {
                continue;
            }
            dp.dial_in_flight = true;
            dp.dial_started = Some(now);
            out.push(DialPlan {
                peer: *peer,
                kind: if have == 0 { DialKind::Base } else { DialKind::Extra },
                addrs,
            });
        }
        out
    }

    pub fn status_json(
        &self,
        conns: &HashMap<PeerId, usize>,
        now: Instant,
    ) -> serde_json::Value {
        let mut peers = serde_json::Map::new();
        let mut epochs = serde_json::Map::new();
        for (peer, dp) in &self.peers {
            let have = conns.get(peer).copied().unwrap_or(0);
            peers.insert(peer.to_string(), dp.status_json(have, now));
            epochs.insert(peer.to_string(), serde_json::json!(dp.epoch));
        }
        serde_json::json!({
            "desired_peers": peers,
            "connection_epochs": epochs,
        })
    }
}

/// Desired gossipsub topics. Held in daemon memory and replayed by the
/// reconciler: a subscription that failed at request time is retried until
/// gossipsub accepts it, and /status exposes desired vs active honestly.
#[derive(Default)]
pub struct TopicRegistry {
    pub topics: HashMap<String, TopicState>,
}

#[derive(Default)]
pub struct TopicState {
    pub subscribed: bool,
    pub last_error: Option<String>,
}

impl TopicRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn want(&mut self, topic: &str) -> &mut TopicState {
        self.topics.entry(topic.to_string()).or_default()
    }

    pub fn mark(&mut self, topic: &str, outcome: Result<(), String>) {
        let st = self.want(topic);
        match outcome {
            Ok(()) => {
                st.subscribed = true;
                st.last_error = None;
            }
            Err(e) => {
                st.subscribed = false;
                st.last_error = Some(e);
            }
        }
    }

    pub fn pending(&self) -> Vec<String> {
        self.topics
            .iter()
            .filter(|(_, st)| !st.subscribed)
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn desired(&self) -> Vec<String> {
        let mut names: Vec<String> = self.topics.keys().cloned().collect();
        names.sort();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::identity;

    fn peer(seed: u8) -> PeerId {
        identity::Keypair::ed25519_from_bytes([seed; 32])
            .unwrap()
            .public()
            .to_peer_id()
    }

    fn addr(port: u16) -> Multiaddr {
        format!("/ip4/10.0.0.1/tcp/{port}").parse().unwrap()
    }

    #[test]
    fn backoff_grows_to_the_cap_and_never_exceeds_it() {
        for attempts in 1..40u32 {
            let d = backoff_delay(attempts).as_millis() as u64;
            assert!(d >= BACKOFF_FLOOR_MS, "attempt {attempts}: {d}ms below floor");
            assert!(d <= BACKOFF_CAP_MS, "attempt {attempts}: {d}ms above cap");
        }
        // Attempt 1 ceiling is the base: floor + jitter_below(250).
        let first = backoff_delay(1).as_millis() as u64;
        assert!(first < BACKOFF_FLOOR_MS + BACKOFF_BASE_MS);
    }

    #[test]
    fn a_lost_last_connection_schedules_an_immediate_redial() {
        let mut reg = PeerRegistry::new();
        let p = peer(1);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 1, t0);
        let plans = reg.plans(&HashMap::from([(p, 0)]), t0);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].kind, DialKind::Base);
        // Established, then stable for longer than the reset window.
        reg.on_established(&p, 1, t0);
        let later = t0 + STABLE_RESET + Duration::from_secs(1);
        assert!(reg.plans(&HashMap::from([(p, 1)]), later).is_empty());
        // Last close: due immediately, not after a backoff.
        reg.on_closed(&p, 0, later);
        let plans = reg.plans(&HashMap::from([(p, 0)]), later);
        assert_eq!(plans.len(), 1);
    }

    #[test]
    fn an_unstable_flap_backs_off_instead_of_hot_looping() {
        let mut reg = PeerRegistry::new();
        let p = peer(2);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 1, t0);
        reg.on_established(&p, 1, t0);
        // Dropped 1 s after establishment: not stable, so it counts as a
        // failure and the next dial waits.
        let t1 = t0 + Duration::from_secs(1);
        reg.on_closed(&p, 0, t1);
        assert!(reg.plans(&HashMap::from([(p, 0)]), t1).is_empty());
        assert!(!reg.plans(&HashMap::from([(p, 0)]), t1 + Duration::from_secs(31)).is_empty());
    }

    #[test]
    fn network_failures_retry_forever_but_terminal_faults_latch() {
        let mut reg = PeerRegistry::new();
        let p = peer(3);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 1, t0);
        let mut now = t0;
        for round in 0..50u32 {
            let plans = reg.plans(&HashMap::from([(p, 0)]), now);
            assert_eq!(plans.len(), 1, "round {round}: required peer must keep retrying");
            let _ = reg.on_dial_failure(&p, None, "connection refused".into(), false, now);
            now += Duration::from_secs(31);
        }
        let _ = reg.on_dial_failure(&p, None, "wrong peer id".into(), true, now);
        assert!(reg.plans(&HashMap::from([(p, 0)]), now + Duration::from_secs(60)).is_empty());
        // Re-ensure = new config intent: the terminal latch clears.
        reg.ensure(p, Some(addr(2)), true, 1, now);
        assert_eq!(reg.plans(&HashMap::from([(p, 0)]), now).len(), 1);
    }

    #[test]
    fn opportunistic_peers_park_after_the_attempt_budget() {
        let mut reg = PeerRegistry::new();
        let p = peer(4);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), false, 1, t0);
        let mut now = t0;
        for _ in 0..OPPORTUNISTIC_MAX_ATTEMPTS {
            assert_eq!(reg.plans(&HashMap::from([(p, 0)]), now).len(), 1);
            let _ = reg.on_dial_failure(&p, None, "refused".into(), false, now);
            now += Duration::from_secs(31);
        }
        assert!(reg.plans(&HashMap::from([(p, 0)]), now).is_empty());
        reg.ensure(p, None, false, 1, now);
        assert_eq!(reg.plans(&HashMap::from([(p, 0)]), now).len(), 1);
    }

    #[test]
    fn partial_pool_loss_replenishes_with_an_extra_dial() {
        let mut reg = PeerRegistry::new();
        let p = peer(5);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 4, t0);
        reg.on_established(&p, 1, t0);
        let now = t0 + STABLE_RESET + Duration::from_secs(1);
        let plans = reg.plans(&HashMap::from([(p, 2)]), now);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].kind, DialKind::Extra);
        // Only one in flight at a time: the next tick issues nothing.
        assert!(reg.plans(&HashMap::from([(p, 2)]), now).is_empty());
    }

    #[test]
    fn multiple_waiters_all_resolve_on_one_establishment() {
        let mut reg = PeerRegistry::new();
        let p = peer(6);
        let t0 = Instant::now();
        let dp = reg.ensure(p, Some(addr(1)), true, 1, t0);
        let (tx_a, rx_a) = oneshot::channel();
        let (tx_b, rx_b) = oneshot::channel();
        dp.waiters.push(tx_a);
        dp.waiters.push(tx_b);
        for w in reg.on_established(&p, 1, t0) {
            let _ = w.send(Ok(p.to_string()));
        }
        assert!(rx_a.blocking_recv().unwrap().is_ok());
        assert!(rx_b.blocking_recv().unwrap().is_ok());
    }

    #[test]
    fn establishment_bumps_the_connection_epoch_once_per_session() {
        let mut reg = PeerRegistry::new();
        let p = peer(7);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 4, t0);
        reg.on_established(&p, 1, t0);
        reg.on_established(&p, 2, t0);
        assert_eq!(reg.peers[&p].epoch, 1);
        reg.on_closed(&p, 0, t0 + STABLE_RESET + Duration::from_secs(1));
        reg.on_established(&p, 1, t0 + Duration::from_secs(10));
        assert_eq!(reg.peers[&p].epoch, 2);
    }

    #[test]
    fn stale_dial_outcomes_cannot_clobber_a_newer_dial() {
        let mut reg = PeerRegistry::new();
        let p = peer(8);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 1, t0);
        assert_eq!(reg.plans(&HashMap::from([(p, 0)]), t0).len(), 1);
        let current = ConnectionId::new_unchecked(42);
        reg.note_dial_issued(&p, current);
        // A delayed failure from an OLD dial attempt arrives: it must not
        // clear the in-flight guard, count a failure, or drain waiters.
        let stale = ConnectionId::new_unchecked(7);
        let (tx, mut rx) = oneshot::channel();
        reg.peers.get_mut(&p).unwrap().waiters.push(tx);
        let drained =
            reg.on_dial_failure(&p, Some(stale), "old refused".into(), false, t0);
        assert!(drained.is_empty(), "stale outcome drained waiters");
        let dp = &reg.peers[&p];
        assert!(dp.dial_in_flight, "stale outcome cleared the dial guard");
        assert_eq!(dp.attempts, 0, "stale outcome counted a failure");
        assert!(rx.try_recv().is_err(), "waiter resolved by stale outcome");
        // No second dial while the tracked one is in flight.
        assert!(reg.plans(&HashMap::from([(p, 0)]), t0).is_empty());
        // The TRACKED outcome still works.
        let drained =
            reg.on_dial_failure(&p, Some(current), "refused".into(), false, t0);
        assert_eq!(drained.len(), 1);
        assert!(!reg.peers[&p].dial_in_flight);
        assert_eq!(reg.peers[&p].attempts, 1);
    }

    #[test]
    fn untracked_pool_fill_outcomes_are_ignored_by_the_registry() {
        let mut reg = PeerRegistry::new();
        let p = peer(9);
        let t0 = Instant::now();
        reg.ensure(p, Some(addr(1)), true, 4, t0);
        assert_eq!(reg.plans(&HashMap::from([(p, 0)]), t0).len(), 1);
        reg.note_dial_issued(&p, ConnectionId::new_unchecked(1));
        // The legacy pool-fill path fires its own untracked dial; its
        // condition-false must not reset the tracked dial's guard.
        reg.on_dial_condition_false(&p, Some(ConnectionId::new_unchecked(2)), t0);
        assert!(reg.peers[&p].dial_in_flight);
        // The tracked condition-false does.
        reg.on_dial_condition_false(&p, Some(ConnectionId::new_unchecked(1)), t0);
        assert!(!reg.peers[&p].dial_in_flight);
    }

    #[test]
    fn topic_registry_tracks_desired_versus_established() {
        let mut topics = TopicRegistry::new();
        topics.want("mesh/heartbeat/1");
        topics.want("mesh/expert/1");
        topics.mark("mesh/heartbeat/1", Ok(()));
        topics.mark("mesh/expert/1", Err("dropped".into()));
        assert_eq!(topics.pending(), vec!["mesh/expert/1".to_string()]);
        assert_eq!(
            topics.desired(),
            vec!["mesh/expert/1".to_string(), "mesh/heartbeat/1".to_string()]
        );
    }
}
