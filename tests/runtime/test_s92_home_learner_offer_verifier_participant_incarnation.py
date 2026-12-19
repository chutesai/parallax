"""Failing-first tests for HomeLearnerOfferVerifier participant_incarnation handling (S92)."""
from __future__ import annotations

import base64
import time
from types import SimpleNamespace

from nacl.signing import SigningKey

from mesh.runtime.backbone.trunk_auth import (
    LEARNER_VOUCH_HEADER,
    NODE_AUTH_HEADER,
    LearnerTrunkAuth,
    node_id_for_pubkey,
)
from mesh.wire import ids as wire_ids
from ops.a1.run_syncer_home import HomeLearnerOfferVerifier


class _FakeLearnerVerifier:
    def __init__(self, expected_pub: bytes, expected_pid: str) -> None:
        self.expected_pub = bytes(expected_pub)
        self.expected_pid = str(expected_pid)
        self.calls: list[dict[str, object]] = []

    def verify(
        self,
        proof_bytes: bytes,
        *,
        participant_id: str,
        incarnation: int,
        now_ms: int,
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "proof_bytes": proof_bytes,
                "participant_id": participant_id,
                "incarnation": incarnation,
                "now_ms": now_ms,
            }
        )
        assert participant_id == self.expected_pid
        return SimpleNamespace(node_pubkey=self.expected_pub)


def _make_signed_offer(
    *,
    run_id: str = "run-s92-test",
    env_incarnation: int = 2,
    participant_incarnation: int | None = 2,
) -> tuple[SimpleNamespace, dict[tuple[str, str], bytes], bytes, str]:
    sk = SigningKey.generate()
    seed = bytes(sk)
    pub = bytes(sk.verify_key)
    nid = node_id_for_pubkey(pub)
    pid = wire_ids.participant_id(pub)
    vouch_bytes = b"dummy-cbor-vouch-proof"
    signer = LearnerTrunkAuth(
        run_id=run_id,
        participant_id=pid,
        node_id=nid,
        seed=seed,
        pubkey=pub,
        learner_proof_provider=lambda: vouch_bytes,
        participant_incarnation=participant_incarnation,
    )
    env_dict = {
        "fragment_id": 0,
        "version": 0,
        "node_id": nid,
        "incarnation": env_incarnation,
        "offer_id": "offer-001",
    }
    pkts_seq = [("avg", "fresh", b"pkt-avg-fresh"), ("rda", "fresh", b"pkt-rda-fresh")]
    md = dict(signer.submit_metadata(env_dict=env_dict, packets=pkts_seq))
    assert NODE_AUTH_HEADER in md
    assert LEARNER_VOUCH_HEADER in md
    assert base64.b64decode(md[LEARNER_VOUCH_HEADER]) == vouch_bytes
    env_obj = SimpleNamespace(**env_dict, _learner_auth=md)
    packets_map = {(c, k): data for c, k, data in pkts_seq}
    return env_obj, packets_map, pub, pid


def test_home_learner_offer_verifier_accepts_participant_incarnation() -> None:
    """Real TrunkAuthSigner includes participant_incarnation in _submit_preimage;
    HomeLearnerOfferVerifier must include it and pass auth_incarnation to learner_verifier."""
    run_id = "run-s92-pinc"
    env_obj, packets_map, pub, pid = _make_signed_offer(
        run_id=run_id, env_incarnation=2, participant_incarnation=2
    )
    lv = _FakeLearnerVerifier(pub, pid)
    verifier = HomeLearnerOfferVerifier(
        run_id=run_id,
        run_object={"run_id": run_id},
        learner_verifier=lv,
        clock_ms=lambda: int(time.time_ns() // 1_000_000),
    )
    res = verifier.verify_offer(env_obj, packets_map)
    assert res is None, f"expected accepted offer, got refusal: {res!r}"
    assert len(lv.calls) == 1
    assert lv.calls[0]["incarnation"] == 2


def test_home_learner_offer_verifier_uses_participant_incarnation_when_different_from_env() -> None:
    """When trunk incarnation differs from participant_incarnation (e.g. post-rejoin),
    HomeLearnerOfferVerifier must verify both signature and proof against participant_incarnation."""
    run_id = "run-s92-pinc-diff"
    env_obj, packets_map, pub, pid = _make_signed_offer(
        run_id=run_id, env_incarnation=1, participant_incarnation=3
    )
    lv = _FakeLearnerVerifier(pub, pid)
    verifier = HomeLearnerOfferVerifier(
        run_id=run_id,
        run_object={"run_id": run_id},
        learner_verifier=lv,
        clock_ms=lambda: int(time.time_ns() // 1_000_000),
    )
    res = verifier.verify_offer(env_obj, packets_map)
    assert res is None, f"expected accepted offer, got refusal: {res!r}"
    assert len(lv.calls) == 1
    assert lv.calls[0]["incarnation"] == 3


def test_home_learner_offer_verifier_rejects_invalid_participant_incarnation() -> None:
    """Non-int or <1 participant_incarnation must fail closed."""
    import json

    run_id = "run-s92-pinc-bad"
    env_obj, packets_map, pub, pid = _make_signed_offer(
        run_id=run_id, env_incarnation=2, participant_incarnation=2
    )
    bad_payload = json.loads(env_obj._learner_auth[NODE_AUTH_HEADER])
    bad_payload["participant_incarnation"] = 0
    env_obj._learner_auth[NODE_AUTH_HEADER] = json.dumps(bad_payload)
    lv = _FakeLearnerVerifier(pub, pid)
    verifier = HomeLearnerOfferVerifier(
        run_id=run_id,
        run_object={"run_id": run_id},
        learner_verifier=lv,
        clock_ms=lambda: int(time.time_ns() // 1_000_000),
    )
    res = verifier.verify_offer(env_obj, packets_map)
    assert res == "invalid_participant_incarnation"
    assert len(lv.calls) == 0
