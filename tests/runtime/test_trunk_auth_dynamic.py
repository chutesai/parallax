"""Tests for trunk_auth join-token verification and validator-signed admission records."""
from __future__ import annotations

import base64
import hashlib
import json
import time

import pytest
from nacl.signing import SigningKey

from mesh.runtime.backbone import trunk_auth as ta
from mesh.wire import envelope as wire_env, ids


class _FakeContext:
    def __init__(self, md: list[tuple[str, str]]) -> None:
        self._md = list(md)

    def invocation_metadata(self):
        return list(self._md)


def _mint_join_token(
    *,
    control_seed: bytes,
    node_pubkey: bytes,
    run_id: str,
    not_before_ms: int | None = None,
    expiry_ms: int | None = None,
) -> bytes:
    now_ms = int(time.time_ns() // 1_000_000)
    nb = now_ms - 10_000 if not_before_ms is None else int(not_before_ms)
    exp = now_ms + 3_600_000 if expiry_ms is None else int(expiry_ms)
    body = {
        "v": 1,
        "run_id": str(run_id),
        "node_pubkey_digest": hashlib.sha256(bytes(node_pubkey)).digest(),
        "not_before_unix_ms": nb,
        "expiry_unix_ms": exp,
    }
    return wire_env.sign("join-token", body, control_seed)


def _sample_submit(run_id: str, node_id: int) -> tuple[dict, list[tuple[str, str, bytes]]]:
    env = {
        "fragment_id": 0,
        "version": 0,
        "node_id": int(node_id),
        "incarnation": 1,
        "offer_id": "offer-1",
    }
    packets = [("rda", "fresh", b"pkt-bytes")]
    return env, packets


def test_join_token_admits_unlisted_learner_with_node_pubkey_digest():
    ctrl_seed = bytes(SigningKey.generate())
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    node_seed = bytes(SigningKey.generate())
    node_pub = bytes(SigningKey(node_seed).verify_key)
    pid = ids.participant_id(node_pub)
    nid = ta.node_id_for_pubkey(node_pub)
    run_id = "run-join-token-test"

    token = _mint_join_token(control_seed=ctrl_seed, node_pubkey=node_pub, run_id=run_id)
    learner_auth = ta.LearnerTrunkAuth(
        run_id=run_id,
        participant_id=pid,
        node_id=nid,
        seed=node_seed,
        pubkey=node_pub,
        join_token_bytes=token,
    )
    verifier = ta.RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env, packets = _sample_submit(run_id, nid)
    md = learner_auth.submit_metadata(env, packets)
    out = verifier.verify_submit(_FakeContext(md), run_id=run_id, env_dict=env, packets=packets)
    assert len(out) == 1


def test_join_token_wrong_run_id_rejected():
    ctrl_seed = bytes(SigningKey.generate())
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    node_seed = bytes(SigningKey.generate())
    node_pub = bytes(SigningKey(node_seed).verify_key)
    pid = ids.participant_id(node_pub)
    nid = ta.node_id_for_pubkey(node_pub)

    token = _mint_join_token(control_seed=ctrl_seed, node_pubkey=node_pub, run_id="other-run")
    learner_auth = ta.LearnerTrunkAuth(
        run_id="target-run",
        participant_id=pid,
        node_id=nid,
        seed=node_seed,
        pubkey=node_pub,
        join_token_bytes=token,
    )
    verifier = ta.RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env, packets = _sample_submit("target-run", nid)
    md = learner_auth.submit_metadata(env, packets)
    with pytest.raises(ta.TrunkAuthError, match="run_id mismatch"):
        verifier.verify_submit(_FakeContext(md), run_id="target-run", env_dict=env, packets=packets)


def test_join_token_wrong_pubkey_digest_rejected():
    ctrl_seed = bytes(SigningKey.generate())
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    node_seed = bytes(SigningKey.generate())
    node_pub = bytes(SigningKey(node_seed).verify_key)
    other_pub = bytes(SigningKey.generate().verify_key)
    pid = ids.participant_id(node_pub)
    nid = ta.node_id_for_pubkey(node_pub)

    token = _mint_join_token(control_seed=ctrl_seed, node_pubkey=other_pub, run_id="run-1")
    learner_auth = ta.LearnerTrunkAuth(
        run_id="run-1",
        participant_id=pid,
        node_id=nid,
        seed=node_seed,
        pubkey=node_pub,
        join_token_bytes=token,
    )
    verifier = ta.RelayTrunkAuthVerifier(
        require_auth=True,
        control_service_pubkey=ctrl_pub,
        admitted_nodes={},
    )
    env, packets = _sample_submit("run-1", nid)
    md = learner_auth.submit_metadata(env, packets)
    with pytest.raises(ta.TrunkAuthError, match="node_pubkey_digest"):
        verifier.verify_submit(_FakeContext(md), run_id="run-1", env_dict=env, packets=packets)
