//! B4.2 FilterBoth hooks. Acceptance never itself writes a routing table.
use crate::{parallax_cbor::*, parallax_trust::*};
use std::collections::BTreeMap;
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accept,
    Replace,
    Cache,
    Reject(DynStatus),
}
impl Verdict {
    pub fn status(&self) -> DynStatus {
        match self {
            Self::Reject(s) => *s,
            _ => DynStatus::OK,
        }
    }
}
/// The authenticated context is an explicit argument: key/value bytes alone cannot establish trust.
pub struct DhtValidator<'a> {
    pub root: &'a [u8; 32],
    pub control: &'a ControlAuthority,
    pub chain: &'a LineageChain,
    pub now: u64,
    pub peer: Option<&'a PeerValidation<'a>>,
    pub predecessor_controls: &'a [ControlAuthority],
    pub evidence: &'a EquivocationTracker,
    pub revocations: &'a Revocations,
}
impl DhtValidator<'_> {
    pub fn validate(&self, key: &[u8], value: &[u8], stored: Option<&[u8]>) -> Verdict {
        match self.check(key, value, stored) {
            Ok(Change::Accept) => Verdict::Accept,
            Ok(Change::Replace) => Verdict::Replace,
            Ok(Change::Cache) => Verdict::Cache,
            Err(s) => Verdict::Reject(s),
        }
    }
    fn check(&self, key: &[u8], value: &[u8], stored: Option<&[u8]>) -> Result<Change> {
        let key = std::str::from_utf8(key).map_err(|_| DynStatus::RECORD_REJECTED)?;
        if let Some(run) = key.strip_prefix("/parallax/v1/head/") {
            if run != self.chain.context().run_id {
                return Err(DynStatus::WRONG_RUN);
            }
            let old = stored
                .map(|bytes| {
                    let env = open_envelope(bytes)?;
                    let body = decode(env.get("body")?.bytes()?)?;
                    let lineage = body.get("lineage_id")?.text()?;
                    let prefix = self.chain.prefix_for(lineage)?;
                    let control = if lineage == self.control.lineage() {
                        self.control
                    } else {
                        self.predecessor_controls
                            .iter()
                            .find(|c| c.lineage() == lineage)
                            .ok_or(DynStatus::CERT_INVALID)?
                    };
                    // Floors survive expiry. Verify the old value at its own signing time; freshness applies to N.
                    validate_head_pointer(
                        bytes,
                        control,
                        &prefix,
                        body.get("time_unix_ms")?.uint()?,
                        None,
                    )
                    .map(|(_, f, _)| f)
                })
                .transpose()?;
            let (_, floor, change) =
                validate_head_pointer(value, self.control, self.chain, self.now, old.as_ref())?;
            self.control.check(self.now, self.revocations)?;
            if self.control.root_key_id() != kid(self.root) {
                return Err(DynStatus::CERT_INVALID);
            }
            if self.evidence.disqualified(&floor.head_cid) {
                return Err(DynStatus::HEAD_EQUIVOCATION);
            }
            return Ok(change);
        }
        if let Some(run) = key.strip_prefix("/parallax/v1/run/") {
            if run != self.chain.context().run_id {
                return Err(DynStatus::WRONG_RUN);
            }
            let doc = validate_run_advert(value, self.chain.context(), self.control)?;
            self.control.check(self.now, self.revocations)?;
            if self.control.root_key_id() != kid(self.root) {
                return Err(DynStatus::CERT_INVALID);
            }
            if let Some(old) = stored {
                let old_doc = validate_run_advert(old, self.chain.context(), self.control)?;
                let n = doc.body.get("time_unix_ms")?.uint()?;
                let s = old_doc.body.get("time_unix_ms")?.uint()?;
                if n < s {
                    return Err(DynStatus::SEQ_REGRESSION);
                }
                if n == s {
                    return if value == old {
                        Ok(Change::Cache)
                    } else {
                        Err(DynStatus::PAYLOAD_FORK)
                    };
                }
                return Ok(Change::Replace);
            }
            return Ok(Change::Accept);
        }
        if let Some(lineage) = key.strip_prefix("/parallax/v1/succession/") {
            let doc = verify("lineage-succession", value, |_| Some(*self.root))?;
            if doc.body.get("new_lineage_id")?.text()? != lineage {
                return Err(DynStatus::WRONG_RUN);
            }
            // A succession must actually be a hop of the complete authenticated chain.
            if !self.chain.contains_succession(value) {
                return Err(DynStatus::RECORD_REJECTED);
            }
            return match stored {
                Some(old) if old == value => Ok(Change::Cache),
                Some(_) => Err(DynStatus::PAYLOAD_FORK),
                None => Ok(Change::Accept),
            };
        }
        if let Some(id) = key.strip_prefix("/parallax/peer/") {
            let context = self.peer.ok_or(DynStatus::CERT_INVALID)?;
            let expected = libp2p::PeerId::from_bytes(context.handshake)
                .map_err(|_| DynStatus::CERT_INVALID)?
                .to_string();
            if id != expected {
                return Err(DynStatus::CERT_INVALID);
            }
            let peer = validate_record(value, context)?;
            if let Some(old) = stored {
                let old = verify("peer-record", old, |_| {
                    pubkey_from_peer_id(context.handshake).ok()
                })?;
                return check_sequence(
                    peer.sequence()?,
                    value,
                    Some((old.body.get("seq")?.uint()?, &old.envelope_bytes)),
                );
            }
            return Ok(peer.change());
        }
        Err(DynStatus::RECORD_REJECTED)
    }
}
/// Separate provider hint table; never produces a bucket entry (B4.2.1).
pub fn validate_provider(
    key: &[u8],
    peer: &[u8],
    set: &ValidatedRelaySet,
    providers: &BTreeMap<Vec<u8>, Vec<Vec<u8>>>,
) -> Result<()> {
    if !is_cid(key) && pubkey_from_peer_id(key).is_err() {
        return Err(DynStatus::RECORD_REJECTED);
    }
    if !set.contains(peer) || (!is_cid(key) && !set.contains(key)) {
        return Err(DynStatus::NOT_IN_RELAY_SET);
    }
    let existing = providers.get(key);
    if existing.is_some_and(|v| v.iter().any(|p| p == peer)) {
        return Ok(());
    }
    if existing.is_some_and(|v| v.len() >= 20)
        || providers
            .values()
            .filter(|v| v.iter().any(|p| p == peer))
            .count()
            >= 4096
    {
        return Err(DynStatus::RECORD_REJECTED);
    }
    Ok(())
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GossipVerdict {
    Accept,
    Reject(DynStatus),
}
impl GossipVerdict {
    pub fn forward(&self) -> bool {
        matches!(self, Self::Accept)
    }
    pub fn insert_route(&self) -> bool {
        false
    }
}
pub struct GossipValidation<'a> {
    pub libp2p_signature_valid: bool,
    pub source: &'a [u8],
    pub relay_set: &'a ValidatedRelaySet,
    pub dht: &'a DhtValidator<'a>,
    pub stored_pointer: Option<&'a [u8]>,
    pub last_health_seq: &'a BTreeMap<Vec<u8>, u64>,
}
pub fn validate_gossip_message(
    topic: &str,
    value: &[u8],
    c: &GossipValidation<'_>,
) -> GossipVerdict {
    let result = (|| {
        if !c.libp2p_signature_valid {
            return Err(DynStatus::BAD_SIGNATURE);
        }
        if value.len() > 4096 {
            return Err(DynStatus::RECORD_REJECTED);
        }
        if !c.relay_set.contains(c.source) {
            return Err(DynStatus::NOT_IN_RELAY_SET);
        }
        let run = &c.dht.chain.context().run_id;
        if topic == format!("/parallax/{run}/heads") {
            match c.dht.validate(
                format!("/parallax/v1/head/{run}").as_bytes(),
                value,
                c.stored_pointer,
            ) {
                Verdict::Reject(s) => Err(s),
                _ => Ok(()),
            }
        } else if topic == format!("/parallax/{run}/relays") {
            let doc =
                validate_relay_health(value, c.dht.chain.context(), c.relay_set, c.dht.now, 0)?;
            let peer = doc.body.get("peer_id")?.bytes()?;
            let last = c.last_health_seq.get(peer).copied().unwrap_or(0);
            if doc.body.get("seq")?.uint()? <= last {
                return Err(DynStatus::SEQ_REGRESSION);
            }
            Ok(())
        } else if topic == "/parallax/runs" {
            validate_run_advert(value, c.dht.chain.context(), c.dht.control).map(|_| ())
        } else {
            Err(DynStatus::RECORD_REJECTED)
        }
    })();
    match result {
        Ok(()) => GossipVerdict::Accept,
        Err(s) => GossipVerdict::Reject(s),
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivocationEvidence {
    pub first: Vec<u8>,
    pub second: Vec<u8>,
    pub disqualified_head_cids: [Vec<u8>; 2],
}
impl DhtValidator<'_> {
    /// Both values were authenticated by the namespace validator. Persist before returning Reject.
    pub fn equivocation_evidence(
        &self,
        key: &[u8],
        value: &[u8],
        stored: &[u8],
    ) -> Option<EquivocationEvidence> {
        if self.validate(key, value, Some(stored)) != Verdict::Reject(DynStatus::HEAD_EQUIVOCATION)
        {
            return None;
        }
        let first = decode(open_envelope(stored).ok()?.get("body").ok()?.bytes().ok()?).ok()?;
        let second = decode(open_envelope(value).ok()?.get("body").ok()?.bytes().ok()?).ok()?;
        if first.get("run_genesis_id").ok()? != second.get("run_genesis_id").ok()?
            || first.get("lineage_id").ok()? != second.get("lineage_id").ok()?
            || first.get("seq").ok()? != second.get("seq").ok()?
            || first.get("head_cid").ok()? == second.get("head_cid").ok()?
        {
            return None;
        }
        Some(EquivocationEvidence {
            first: stored.to_vec(),
            second: value.to_vec(),
            disqualified_head_cids: [
                first.get("head_cid").ok()?.bytes().ok()?.to_vec(),
                second.get("head_cid").ok()?.bytes().ok()?.to_vec(),
            ],
        })
    }
}
