"""Failing-first regression test for non-voter relays in v2 InitialRelaySessions.

When a multi-host run seals R > V initial relays (e.g. 3 control-plane voters
and 1+ edge non-voter relays in initial-relay-set.cbor), every relay in the
sealed RelaySet must establish an initial session so voters project its
relay-eligibility/relay-auth/relay-sess rows. Otherwise learners fail
cut.relay_set() -> DynRead.Get(kind='relay-eligibility') with REFUSED_STATE.

Bootstrap election mutations (_effect) must still require an initial voter
holding a control-member RoleCert.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from mesh.runtime.backbone.dyn_relay.initial_sessions import InitialRelaySessions
from mesh.wire.status import DynError, DynStatus as D


class _FakeTrust:
    def verify_role(self, cert, *, node_pubkey, handshake_peer_id, role):
        return {"role": role, "peer": handshake_peer_id, "pubkey": node_pubkey, "cert": cert}

    def is_revoked(self, role):
        return False


class _FakeRuntime:
    def __init__(self, voters: list[bytes], extra_relays: list[bytes]):
        self.binding = {"run_id": "11" * 16}
        self.plan = SimpleNamespace(cluster_genesis={"initial_voters": list(voters)})
        self.trust = _FakeTrust()
        self.voters = {
            p: {
                "peer_id": p,
                "node_pubkey": p[:32],
                "relay_cert": b"rc-" + p[:4],
                "control_member_cert": b"cm-" + p[:4],
                "operator_cert": b"op",
            }
            for p in voters
        }
        self.relays = dict(self.voters)
        for p in extra_relays:
            self.relays[p] = {
                "peer_id": p,
                "node_pubkey": p[:32],
                "relay_cert": b"rc-" + p[:4],
                "operator_cert": b"op",
                # Deliberately no control_member_cert on non-voter edge relays.
            }
        self.bootstrap_calls: list[tuple[bytes, str]] = []

    def _bootstrap_role(self, peer: bytes, role: str):
        self.bootstrap_calls.append((peer, role))
        if role == "control-member":
            if peer not in self.voters or "control_member_cert" not in self.voters[peer]:
                raise DynError(D.ROLE_DENIED, "control-member role required")
            return {"role": "control-member"}
        if peer not in self.relays or "relay_cert" not in self.relays[peer]:
            raise DynError(D.ROLE_DENIED, "relay role required")
        return {"role": "relay"}


class NonVoterInitialRelaySessionsTest(unittest.TestCase):
    def test_initial_sessions_includes_and_certifies_non_voter_relays(self) -> None:
        voters = [bytes([i]) * 38 for i in (1, 2, 3)]
        edge = bytes([4]) * 38
        outsider = bytes([9]) * 38
        rt = _FakeRuntime(voters, [edge])
        init = InitialRelaySessions(rt)

        # Every relay in the sealed initial RelaySet must be included.
        self.assertEqual(set(init.peers), set(voters) | {edge})

        # Non-voter edge relay certifies for its own relay session without needing control-member.
        init._certify(edge)

        # Voter still certifies for both relay and control-member.
        init._certify(voters[0], require_voter=True)

        # Non-voter must still be refused when voter privilege is required (bootstrap leader _effect).
        with self.assertRaises(DynError) as cm:
            init._certify(edge, require_voter=True)
        self.assertEqual(cm.exception.status, D.ROLE_DENIED)

        # Unknown peer outside RelaySet is always refused.
        with self.assertRaises(DynError) as cm2:
            init._certify(outsider)
        self.assertEqual(cm2.exception.status, D.ROLE_DENIED)


if __name__ == "__main__":
    unittest.main()
