"""Certified source, cache, role, and peer negatives. No sockets."""

import json

import pytest
from nacl.signing import SigningKey

from mesh.discovery.bootstrap import (
    B45_CERT_INVALID,
    ROLE_REFUSED,
    UNREACHABLE,
    BootstrapError,
    DocCheck,
    FirstContact,
    node_peer_id,
    plan_dials,
    replace_certified_file,
    sign_source_doc,
    source_body,
    validate_source_doc,
    Source,
)
from mesh.identity.certificates import OperatorCert, TrustStore
from mesh.wire import envelope
from mesh.wire.ids import cid, peer_id
from mesh.wire.status import DynError, DynStatus

RUN = "0123456789abcdef0123456789abcdef"
NOW = 1_700_000_000_000


def _root_seed() -> bytes:
    return bytes([9]) * 32


def _seed(n: int) -> bytes:
    raw = bytearray([n]) * 32
    raw[0] = (n + 3) & 0xFF
    return bytes(raw)


def _pub(seed: bytes) -> bytes:
    return bytes(SigningKey(seed).verify_key)


def _multiaddr(port: int, peer: bytes) -> bytes:
    return bytes((4, 192, 0, 2, 21, 6)) + port.to_bytes(2, "big") + bytes((0xA5, 0x03, 0x26)) + peer


def _source(ordinal: int, n: int, role: str, operator: str) -> Source:
    peer = node_peer_id(_seed(n))
    return Source(ordinal, peer, _multiaddr(4000 + n, peer), operator, role)


def _check(root: bytes) -> DocCheck:
    return DocCheck(root, NOW, None, RUN)


def _peer_env(n: int, seq: int, expiry: int, role: str = "relay"):
    public = _pub(_seed(n))
    handshake = peer_id(public)
    body = {
        "v": 1,
        "peer_id": handshake,
        "node_pubkey": public,
        "seq": seq,
        "time_unix_ms": NOW,
        "expiry_unix_ms": expiry,
        "roles": [role],
        "role_cert_cids": [cid(bytes([n, seq & 0xFF]))],
        "multiaddrs": [_multiaddr(5000 + n, handshake)],
    }
    return handshake, envelope.sign("peer-record", body, _seed(n))


def test_flipped_source_signature_is_cert_invalid():
    root = _pub(_root_seed())
    body = source_body(1, NOW, RUN, [_source(0, 7, "relay", "alpha")])
    signed = bytearray(sign_source_doc(body, _root_seed()))
    assert validate_source_doc(bytes(signed), _check(root)).seq == 1
    signed[-1] ^= 0x01
    with pytest.raises(DynError) as caught:
        validate_source_doc(bytes(signed), _check(root))
    assert caught.value.status == DynStatus.CERT_INVALID
    with pytest.raises(DynError) as wrong:
        validate_source_doc(sign_source_doc(body, _seed(3)), _check(root))
    assert wrong.value.status == DynStatus.CERT_INVALID


def test_bad_cache_replacement_leaves_bytes(tmp_path):
    peer, raw = _peer_env(20, 2, NOW + 60_000, "relay")
    good = json.dumps([{
        "envelope_hex": raw.hex(),
        "operator_id": "alpha",
        "peer_id_hex": peer.hex(),
        "role": "relay",
    }])
    path = tmp_path / "cache.json"
    replace_certified_file(path, good, NOW, set())
    stored = path.read_bytes()
    with pytest.raises(DynError):
        replace_certified_file(path, "{", NOW, set())
    assert path.read_bytes() == stored
    flipped = bytearray(raw)
    flipped[-1] ^= 0x01
    tampered = json.dumps([{
        "envelope_hex": flipped.hex(),
        "operator_id": "alpha",
        "peer_id_hex": peer.hex(),
        "role": "relay",
    }])
    with pytest.raises(DynError) as caught:
        replace_certified_file(path, tampered, NOW, set())
    assert caught.value.status == DynStatus.CERT_INVALID
    assert path.read_bytes() == stored
    unknown = json.dumps([{
        "envelope_hex": raw.hex(),
        "operator_id": "alpha",
        "peer_id_hex": peer.hex(),
        "role": "oracle",
    }])
    with pytest.raises(DynError) as role:
        replace_certified_file(path, unknown, NOW, set())
    assert role.value.status == DynStatus.CERT_INVALID
    assert path.read_bytes() == stored


def test_bootstrap_and_document_together_are_refused():
    root = _pub(_root_seed())
    source = _source(0, 7, "relay", "alpha")
    document = validate_source_doc(
        sign_source_doc(source_body(1, NOW, RUN, [source]), _root_seed()),
        _check(root),
    )
    with pytest.raises(BootstrapError) as caught:
        plan_dials(
            bootstrap=source,
            document=document,
            now=NOW,
            deadline_ms=1_000,
            start_ms=NOW,
        )
    assert caught.value.code == B45_CERT_INVALID


def test_dial_death_recovers_from_cache_without_extending_deadline(tmp_path):
    peer, raw = _peer_env(30, 1, NOW + 60_000, "relay")
    good = json.dumps([{
        "envelope_hex": raw.hex(),
        "operator_id": "alpha",
        "peer_id_hex": peer.hex(),
        "role": "relay",
    }])
    cache = replace_certified_file(tmp_path / "cache.json", good, NOW, set())
    pinned = _source(0, 31, "relay", "dead")
    first = plan_dials(bootstrap=pinned, now=NOW, deadline_ms=1_000, start_ms=NOW)
    assert first.origin == "bootstrap" and first.deadline_ms == 1_000
    attempt = FirstContact.from_plan(first, False)
    assert attempt.select(NOW).peer_id == pinned.peer_id
    attempt.fail_dial(NOW, UNREACHABLE)
    assert attempt.adopted is False and attempt.routes_inserted == 0
    recovered = plan_dials(
        cache=cache, now=NOW, deadline_ms=first.deadline_ms, start_ms=first.start_ms,
    )
    assert recovered.origin == "cache"
    assert recovered.deadline_ms == first.deadline_ms
    assert recovered.start_ms == first.start_ms
    again = FirstContact.from_plan(recovered, False)
    chosen = again.select(NOW)
    assert chosen.peer_id == peer and chosen.role == "relay"
    assert again.may_insert_route() is False and again.routes_inserted == 0


def _chain(contact: FirstContact, role: str, node_n: int) -> None:
    trust = TrustStore(
        [_pub(_root_seed())],
        binding={"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16},
        clock=lambda: NOW,
        testing=True,
    )
    op_seed = _seed(80)
    node_seed = _seed(node_n)
    node_pk = _pub(node_seed)
    handshake = peer_id(node_pk)
    before, after = NOW - 60_000, NOW + 10 * 86_400_000
    operator = OperatorCert(80, "alpha", _pub(op_seed), ("issue-role",), before, after).sign(
        _root_seed(), testing=True,
    )
    role_cert = envelope.sign(
        "role-cert",
        {
            "v": 1,
            "serial": 13,
            "operator_id": "alpha",
            "subject_pubkey": node_pk,
            "subject_peer_id": handshake,
            "role": role,
            "run_id": "*",
            "not_before_unix_ms": before,
            "not_after_unix_ms": after,
        },
        op_seed,
    )
    record = envelope.sign(
        "peer-record",
        {
            "v": 1,
            "peer_id": handshake,
            "node_pubkey": node_pk,
            "roles": [role],
            "role_cert_cids": [cid(role_cert)],
        },
        node_seed,
    )

    def schema(body: dict) -> None:
        return None

    contact.provisional(
        trust, record, role_cert, operator,
        node_pubkey=node_pk, handshake_peer_id=handshake, peer_schema_validator=schema,
    )


def test_trainer_and_wrong_peer_insert_no_route():
    trainer = FirstContact([_source(0, 11, "relay", "alpha")], 60_000, NOW, False)
    trainer.select(NOW)
    with pytest.raises(BootstrapError) as refused:
        _chain(trainer, "trainer", 11)
    assert refused.value.code == ROLE_REFUSED
    assert trainer.routes_inserted == 0 and trainer.may_insert_route() is False

    wrong = FirstContact([_source(0, 11, "relay", "alpha")], 60_000, NOW, False)
    wrong.select(NOW)
    with pytest.raises(BootstrapError) as mismatched:
        _chain(wrong, "relay", 12)
    assert mismatched.value.code == B45_CERT_INVALID
    assert wrong.routes_inserted == 0 and wrong.may_insert_route() is False
