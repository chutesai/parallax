"""Regression tests for join-token authentication on the legacy trunk relay path.

Validates that a late-joining learner whose node_id is absent from static
``trunk_auth.json`` ``admitted_nodes`` can authenticate ``TrunkSubmitEnvelope``
submissions using a real ``control-service``-signed ``JoinToken`` carrying
``node_pubkey_digest`` and ``run_id``, while rejecting mismatched ``run_id``,
wrong caller pubkey, wrong issuer key, or expired tokens.
"""
from __future__ import annotations

import json
import time

import pytest
from nacl.signing import SigningKey

from mesh.identity.credentials import JoinToken
from mesh.runtime.backbone.trunk_auth import (
    LearnerTrunkAuth,
    RelayTrunkAuthVerifier,
    TrunkAuthError,
    node_id_for_pubkey,
    write_ed25519_keypair,
)
from mesh.wire import ids


class _FakeContext:
    def __init__(self, md):
        self._md = list(md)

    def invocation_metadata(self):
        return list(self._md)


def _sample_env(node_id: int) -> dict:
    return {
        "run_epoch": 0,
        "term": 1,
        "fragment_id": 0,
        "version": 1,
        "base_digest": "a" * 32,
        "node_id": int(node_id),
        "incarnation": 1,
        "offer_id": "offer-late-join-1",
        "c_tokens": 8192,
        "c_steps": 1,
        "lanes": [
            {
                "cls": "rda",
                "fresh_cid": "cid-f",
                "debt_cid": "cid-d",
                "g_norm": 1.0,
                "e_norm": 0.1,
            }
        ],
    }


def _mint_real_join_token(
    ctrl_seed: bytes,
    node_pub: bytes,
    *,
    run_id: str,
    capacity_class: str = "m5max-128",
    now_ms: int | None = None,
    ttl_ms: int = 3_600_000,
) -> bytes:
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    token = JoinToken(
        run_id=run_id,
        token_id="b" * 32,
        node_pubkey_digest=ids.sha256(node_pub),
        not_before_unix_ms=now - 1_000,
        expiry_unix_ms=now + ttl_ms,
        capacity_class=capacity_class,
    )
    return token.sign(ctrl_seed)


def test_late_joiner_real_join_token_authenticates_trunk_submit():
    ctrl_sk = SigningKey.generate()
    ctrl_pub = bytes(ctrl_sk.verify_key)
    mac_sk = SigningKey.generate()
    mac_pub = bytes(mac_sk.verify_key)
    nid = node_id_for_pubkey(mac_pub)
    pid = ids.participant_id(mac_pub)
    run_id = "1" * 32

    tok = _mint_real_join_token(bytes(ctrl_sk), mac_pub, run_id=run_id)
    auth = LearnerTrunkAuth(
        run_id=run_id,
        participant_id=pid,
        node_id=nid,
        seed=bytes(mac_sk),
        pubkey=mac_pub,
        join_token_bytes=tok,
    )
    # Relay has empty admitted_nodes (mac was not in founding trunk_auth.json).
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env = _sample_env(nid)
    pkts = [("rda", "fresh", b"payload-bytes")]
    md = auth.submit_metadata(env, pkts)
    forwarded = verifier.verify_submit(_FakeContext(md), run_id=run_id, env_dict=env, packets=pkts)
    assert len(forwarded) == 1


def test_join_token_run_id_mismatch_is_refused():
    ctrl_sk = SigningKey.generate()
    ctrl_pub = bytes(ctrl_sk.verify_key)
    mac_sk = SigningKey.generate()
    mac_pub = bytes(mac_sk.verify_key)
    nid = node_id_for_pubkey(mac_pub)
    pid = ids.participant_id(mac_pub)
    run_a = "1" * 32
    run_b = "2" * 32

    tok = _mint_real_join_token(bytes(ctrl_sk), mac_pub, run_id=run_a)
    auth = LearnerTrunkAuth(
        run_id=run_b,
        participant_id=pid,
        node_id=nid,
        seed=bytes(mac_sk),
        pubkey=mac_pub,
        join_token_bytes=tok,
    )
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env = _sample_env(nid)
    pkts = [("rda", "fresh", b"payload-bytes")]
    md = auth.submit_metadata(env, pkts)
    with pytest.raises(TrunkAuthError, match="run_id"):
        verifier.verify_submit(_FakeContext(md), run_id=run_b, env_dict=env, packets=pkts)


def test_join_token_wrong_pubkey_and_wrong_issuer_and_expired_refused():
    ctrl_sk = SigningKey.generate()
    ctrl_pub = bytes(ctrl_sk.verify_key)
    rogue_sk = SigningKey.generate()
    mac_sk = SigningKey.generate()
    mac_pub = bytes(mac_sk.verify_key)
    other_pub = bytes(SigningKey.generate().verify_key)
    nid = node_id_for_pubkey(mac_pub)
    pid = ids.participant_id(mac_pub)
    run_id = "3" * 32
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env = _sample_env(nid)
    pkts = [("rda", "fresh", b"payload-bytes")]

    # Token bound to a different node pubkey must be refused.
    tok_other = _mint_real_join_token(bytes(ctrl_sk), other_pub, run_id=run_id)
    auth_other = LearnerTrunkAuth(
        run_id=run_id, participant_id=pid, node_id=nid,
        seed=bytes(mac_sk), pubkey=mac_pub, join_token_bytes=tok_other,
    )
    with pytest.raises(TrunkAuthError, match="node_pubkey_digest"):
        verifier.verify_submit(_FakeContext(auth_other.submit_metadata(env, pkts)), run_id=run_id, env_dict=env, packets=pkts)

    # Token signed by an untrusted issuer must be refused.
    tok_rogue = _mint_real_join_token(bytes(rogue_sk), mac_pub, run_id=run_id)
    auth_rogue = LearnerTrunkAuth(
        run_id=run_id, participant_id=pid, node_id=nid,
        seed=bytes(mac_sk), pubkey=mac_pub, join_token_bytes=tok_rogue,
    )
    with pytest.raises(TrunkAuthError, match="invalid join token"):
        verifier.verify_submit(_FakeContext(auth_rogue.submit_metadata(env, pkts)), run_id=run_id, env_dict=env, packets=pkts)

    # Expired token must be refused.
    past_ms = int(time.time_ns() // 1_000_000) - 600_000
    tok_exp = _mint_real_join_token(bytes(ctrl_sk), mac_pub, run_id=run_id, now_ms=past_ms, ttl_ms=10_000)
    auth_exp = LearnerTrunkAuth(
        run_id=run_id, participant_id=pid, node_id=nid,
        seed=bytes(mac_sk), pubkey=mac_pub, join_token_bytes=tok_exp,
    )
    with pytest.raises(TrunkAuthError, match="expired"):
        verifier.verify_submit(_FakeContext(auth_exp.submit_metadata(env, pkts)), run_id=run_id, env_dict=env, packets=pkts)


def test_from_runtime_loads_join_token_and_verifies_against_auth_file(tmp_path):
    ctrl_sk = SigningKey.generate()
    ctrl_pub = bytes(ctrl_sk.verify_key)
    vol = tmp_path / "mac-0"
    vol.mkdir()
    _seed, mac_pub = write_ed25519_keypair(vol / "node.key")
    nid = node_id_for_pubkey(mac_pub)
    pid = ids.participant_id(mac_pub)
    run_id = "4" * 32

    tok = _mint_real_join_token(bytes(ctrl_sk), mac_pub, run_id=run_id)
    (vol / "join.token").write_bytes(tok)

    auth_file = tmp_path / "trunk_auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "require_auth": True,
                "control_service_pubkey_hex": ctrl_pub.hex(),
                "admitted_nodes": {},
                "home_pubkeys": {},
            }
        ),
        encoding="utf-8",
    )

    learner_auth = LearnerTrunkAuth.from_runtime(
        run_id=run_id,
        participant_id=pid,
        node_id=nid,
        policy={"home_pubkeys": {}},
        node_key_path=vol,
    )
    verifier = RelayTrunkAuthVerifier.from_env_or_policy(
        env={"MESH_TRUNK_AUTH_FILE": str(auth_file), "MESH_TRUNK_AUTH_REQUIRED": "1"}
    )
    env = _sample_env(nid)
    pkts = [("rda", "fresh", b"payload-bytes")]
    md = learner_auth.submit_metadata(env, pkts)
    forwarded = verifier.verify_submit(_FakeContext(md), run_id=run_id, env_dict=env, packets=pkts)
    assert len(forwarded) == 1
