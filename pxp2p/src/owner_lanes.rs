//! Thirty-two dedicated Relora owner-shard request-response behaviours.
//!
//! Grouped into octets so the derived ConnectionHandler stays a shallow
//! tree (8 + 4) instead of a 32-deep Either. Each field speaks exactly
//! one `/px/block-owner/{i}/1.0.0` protocol.

use crate::lanes::{owner_rr, BlockRequest, BlockResponse, OWNER_LANES};
use libp2p::{
    request_response::{self, OutboundRequestId, ResponseChannel},
    swarm::NetworkBehaviour,
    PeerId,
};
use std::time::Duration;

type RrEvent = request_response::Event<BlockRequest, BlockResponse>;

macro_rules! owner_octet {
    ($name:ident) => {
        #[derive(NetworkBehaviour)]
        pub struct $name {
            pub o0: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o1: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o2: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o3: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o4: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o5: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o6: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
            pub o7: request_response::cbor::Behaviour<BlockRequest, BlockResponse>,
        }

        impl $name {
            pub fn build(timeout: Duration, base: u32) -> Self {
                Self {
                    o0: owner_rr(base, timeout),
                    o1: owner_rr(base + 1, timeout),
                    o2: owner_rr(base + 2, timeout),
                    o3: owner_rr(base + 3, timeout),
                    o4: owner_rr(base + 4, timeout),
                    o5: owner_rr(base + 5, timeout),
                    o6: owner_rr(base + 6, timeout),
                    o7: owner_rr(base + 7, timeout),
                }
            }

            pub fn send(
                &mut self,
                local: u32,
                peer: &PeerId,
                req: BlockRequest,
            ) -> Option<OutboundRequestId> {
                Some(match local {
                    0 => self.o0.send_request(peer, req),
                    1 => self.o1.send_request(peer, req),
                    2 => self.o2.send_request(peer, req),
                    3 => self.o3.send_request(peer, req),
                    4 => self.o4.send_request(peer, req),
                    5 => self.o5.send_request(peer, req),
                    6 => self.o6.send_request(peer, req),
                    7 => self.o7.send_request(peer, req),
                    _ => return None,
                })
            }

            pub fn respond(
                &mut self,
                local: u32,
                channel: ResponseChannel<BlockResponse>,
                resp: BlockResponse,
            ) -> bool {
                match local {
                    0 => self.o0.send_response(channel, resp).is_ok(),
                    1 => self.o1.send_response(channel, resp).is_ok(),
                    2 => self.o2.send_response(channel, resp).is_ok(),
                    3 => self.o3.send_response(channel, resp).is_ok(),
                    4 => self.o4.send_response(channel, resp).is_ok(),
                    5 => self.o5.send_response(channel, resp).is_ok(),
                    6 => self.o6.send_response(channel, resp).is_ok(),
                    7 => self.o7.send_response(channel, resp).is_ok(),
                    _ => false,
                }
            }
        }
    };
}

owner_octet!(OwnerOctet0);
owner_octet!(OwnerOctet1);
owner_octet!(OwnerOctet2);
owner_octet!(OwnerOctet3);

impl OwnerOctet0 {
    pub fn split_event(ev: OwnerOctet0Event) -> (u32, RrEvent) {
        match ev {
            OwnerOctet0Event::O0(inner) => (0, inner),
            OwnerOctet0Event::O1(inner) => (1, inner),
            OwnerOctet0Event::O2(inner) => (2, inner),
            OwnerOctet0Event::O3(inner) => (3, inner),
            OwnerOctet0Event::O4(inner) => (4, inner),
            OwnerOctet0Event::O5(inner) => (5, inner),
            OwnerOctet0Event::O6(inner) => (6, inner),
            OwnerOctet0Event::O7(inner) => (7, inner),
        }
    }
}

impl OwnerOctet1 {
    pub fn split_event(ev: OwnerOctet1Event) -> (u32, RrEvent) {
        match ev {
            OwnerOctet1Event::O0(inner) => (0, inner),
            OwnerOctet1Event::O1(inner) => (1, inner),
            OwnerOctet1Event::O2(inner) => (2, inner),
            OwnerOctet1Event::O3(inner) => (3, inner),
            OwnerOctet1Event::O4(inner) => (4, inner),
            OwnerOctet1Event::O5(inner) => (5, inner),
            OwnerOctet1Event::O6(inner) => (6, inner),
            OwnerOctet1Event::O7(inner) => (7, inner),
        }
    }
}

impl OwnerOctet2 {
    pub fn split_event(ev: OwnerOctet2Event) -> (u32, RrEvent) {
        match ev {
            OwnerOctet2Event::O0(inner) => (0, inner),
            OwnerOctet2Event::O1(inner) => (1, inner),
            OwnerOctet2Event::O2(inner) => (2, inner),
            OwnerOctet2Event::O3(inner) => (3, inner),
            OwnerOctet2Event::O4(inner) => (4, inner),
            OwnerOctet2Event::O5(inner) => (5, inner),
            OwnerOctet2Event::O6(inner) => (6, inner),
            OwnerOctet2Event::O7(inner) => (7, inner),
        }
    }
}

impl OwnerOctet3 {
    pub fn split_event(ev: OwnerOctet3Event) -> (u32, RrEvent) {
        match ev {
            OwnerOctet3Event::O0(inner) => (0, inner),
            OwnerOctet3Event::O1(inner) => (1, inner),
            OwnerOctet3Event::O2(inner) => (2, inner),
            OwnerOctet3Event::O3(inner) => (3, inner),
            OwnerOctet3Event::O4(inner) => (4, inner),
            OwnerOctet3Event::O5(inner) => (5, inner),
            OwnerOctet3Event::O6(inner) => (6, inner),
            OwnerOctet3Event::O7(inner) => (7, inner),
        }
    }
}

#[derive(NetworkBehaviour)]
pub struct OwnerBank {
    pub a: OwnerOctet0,
    pub b: OwnerOctet1,
    pub c: OwnerOctet2,
    pub d: OwnerOctet3,
}

impl OwnerBank {
    pub fn build(timeout: Duration) -> Self {
        Self {
            a: OwnerOctet0::build(timeout, 0),
            b: OwnerOctet1::build(timeout, 8),
            c: OwnerOctet2::build(timeout, 16),
            d: OwnerOctet3::build(timeout, 24),
        }
    }

    pub fn send(
        &mut self,
        index: u32,
        peer: &PeerId,
        req: BlockRequest,
    ) -> OutboundRequestId {
        let idx = index % OWNER_LANES;
        match idx {
            0..=7 => self.a.send(idx, peer, req).expect("octet local"),
            8..=15 => self.b.send(idx - 8, peer, req).expect("octet local"),
            16..=23 => self.c.send(idx - 16, peer, req).expect("octet local"),
            _ => self.d.send(idx - 24, peer, req).expect("octet local"),
        }
    }

    pub fn respond(
        &mut self,
        index: u32,
        channel: ResponseChannel<BlockResponse>,
        resp: BlockResponse,
    ) -> bool {
        let idx = index % OWNER_LANES;
        match idx {
            0..=7 => self.a.respond(idx, channel, resp),
            8..=15 => self.b.respond(idx - 8, channel, resp),
            16..=23 => self.c.respond(idx - 16, channel, resp),
            _ => self.d.respond(idx - 24, channel, resp),
        }
    }

    pub fn split_event(ev: OwnerBankEvent) -> (u32, RrEvent) {
        match ev {
            OwnerBankEvent::A(inner) => OwnerOctet0::split_event(inner),
            OwnerBankEvent::B(inner) => {
                let (local, ev) = OwnerOctet1::split_event(inner);
                (8 + local, ev)
            }
            OwnerBankEvent::C(inner) => {
                let (local, ev) = OwnerOctet2::split_event(inner);
                (16 + local, ev)
            }
            OwnerBankEvent::D(inner) => {
                let (local, ev) = OwnerOctet3::split_event(inner);
                (24 + local, ev)
            }
        }
    }
}
