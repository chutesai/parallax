"""Known-answer tests from the standards' vectors, and the content-key scheme's own rules.

Vectors (tests/pq/vectors, each file names its source and the source file's SHA-256):
  * ML-KEM-768 key generation: NIST ACVP (FIPS 203).
  * ML-KEM-768 decapsulation, valid and invalid: Wycheproof.
  * The hybrid combiner: the X-Wing specification's vectors, checked through an
    independent RFC 9180 key schedule written here with hashlib and hmac only.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import struct
from pathlib import Path

import pytest

from mesh.control import content_keys as CK

VEC = Path(__file__).with_name("vectors")
RT = CK.runtime()
needs_runtime = pytest.mark.skipif(not RT["ok"], reason=f"needs cryptography >= 48 and PyCryptodome: {RT}")
BINDING = {"run_id": "r", "run_genesis_id": "11" * 16}


def test_without_the_libraries_every_entry_point_refuses_by_name():
    if RT["ok"]:
        pytest.skip("this runtime has the libraries; the refusal is asserted on the tree's current runtime")
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEYS_RUNTIME"):
        CK.RecipientKey.generate()
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEYS_RUNTIME"):
        CK.wrap(b"\0" * CK.KEM_PUBLIC_BYTES, b"k" * 32, b"i")


@needs_runtime
def test_kat_mlkem768_key_generation_acvp():
    from cryptography.hazmat.primitives.asymmetric import mlkem

    tests = json.loads((VEC / "mlkem768_keygen_acvp.json").read_text())["tests"]
    assert len(tests) == 25
    for t in tests:
        sk = mlkem.MLKEM768PrivateKey.from_seed_bytes(bytes.fromhex(t["d"]) + bytes.fromhex(t["z"]))
        assert sk.public_key().public_bytes_raw() == bytes.fromhex(t["ek"]), t["tcId"]


@needs_runtime
def test_kat_mlkem768_decapsulation_wycheproof():
    from cryptography.hazmat.primitives.asymmetric import mlkem

    tests = json.loads((VEC / "mlkem768_decaps_wycheproof.json").read_text())["tests"]
    seen = {"valid": 0, "invalid": 0}
    for t in tests:
        if t["result"] == "valid":
            sk = mlkem.MLKEM768PrivateKey.from_seed_bytes(bytes.fromhex(t["seed"]))
            assert sk.decapsulate(bytes.fromhex(t["c"])) == bytes.fromhex(t["K"]), t["tcId"]
        else:
            with pytest.raises(ValueError):
                mlkem.MLKEM768PrivateKey.from_seed_bytes(bytes.fromhex(t["seed"])).decapsulate(bytes.fromhex(t["c"]))
        seen[t["result"]] += 1
    assert seen == {"valid": 24, "invalid": 16}


def _labeled_extract(suite: bytes, salt: bytes, label: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt or b"\0" * 32, b"HPKE-v1" + suite + label + ikm, hashlib.sha256).digest()


def _labeled_expand(suite: bytes, prk: bytes, label: bytes, info: bytes, length: int) -> bytes:
    full = struct.pack(">H", length) + b"HPKE-v1" + suite + label + info
    out, block, i = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + full + bytes([i]), hashlib.sha256).digest()
        out += block
        i += 1
    return out[:length]


def _reference_hpke_seal(shared_secret: bytes, info: bytes, plaintext: bytes) -> bytes:
    """RFC 9180 base-mode key schedule and first seal for KEM 0x647a, KDF 0x0001, AEAD 0x0003."""
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    suite = b"HPKE" + struct.pack(">HHH", 0x647A, 0x0001, 0x0003)
    context = b"\x00" + _labeled_extract(suite, b"", b"psk_id_hash", b"") + _labeled_extract(suite, b"", b"info_hash", info)
    secret = _labeled_extract(suite, shared_secret, b"secret", b"")
    key = _labeled_expand(suite, secret, b"key", context, 32)
    nonce = _labeled_expand(suite, secret, b"base_nonce", context, 12)
    return ChaCha20Poly1305(key).encrypt(nonce, plaintext, b"")


@needs_runtime
def test_kat_hybrid_combiner_xwing_vectors_through_the_module():
    """The module opens a wrap built from the specification's ciphertext and shared secret.

    That only works if ML-KEM decapsulation, X25519 and the combiner inside the library give
    exactly the vector's shared secret for the vector's ciphertext.
    """
    tests = json.loads((VEC / "xwing_kem.json").read_text())["tests"]
    assert len(tests) == 3
    for t in tests:
        expanded = hashlib.shake_256(bytes.fromhex(t["sk"])).digest(96)
        key = CK.RecipientKey(expanded[:64], expanded[64:])
        assert key.public_bytes() == bytes.fromhex(t["pk"])
        # the combiner itself, recomputed here from the specification text
        wrapped = bytes.fromhex(t["ct"]) + _reference_hpke_seal(bytes.fromhex(t["ss"]), b"kat", b"known answer")
        assert key.unwrap(wrapped, b"kat") == b"known answer"
        wrong = bytes.fromhex(t["ct"]) + _reference_hpke_seal(bytes(32), b"kat", b"known answer")
        with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_UNWRAP"):
            key.unwrap(wrong, b"kat")


@needs_runtime
def test_wrap_sizes_context_binding_and_tamper():
    key, other = CK.RecipientKey.generate(), CK.RecipientKey.generate()
    assert len(key.public_bytes()) == CK.KEM_PUBLIC_BYTES == 1216
    wrapped = CK.wrap(key.public_bytes(), b"s" * 32, b"ctx")
    assert len(wrapped) == 32 + CK.WRAP_OVERHEAD == 1168
    assert key.unwrap(wrapped, b"ctx") == b"s" * 32
    for bad_key, bad_wrap, info in ((other, wrapped, b"ctx"), (key, wrapped, b"other"), (key, wrapped[:-1] + bytes([wrapped[-1] ^ 1]), b"ctx"),
                                    (key, bytes([wrapped[0] ^ 1]) + wrapped[1:], b"ctx")):
        with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_UNWRAP"):
            bad_key.unwrap(bad_wrap, info)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_FORMAT"):
        CK.wrap(b"\0" * 100, b"s", b"ctx")


@needs_runtime
def test_blob_is_encrypted_once_deterministically_and_authenticated():
    k1, k2 = b"\x01" * 32, b"\x02" * 32
    data = bytes(range(256)) * 64
    sealed = CK.seal_blob(k1, 7, "trunk", data)
    assert sealed == CK.seal_blob(k1, 7, "trunk", data), "one ciphertext per blob and epoch, for every learner"
    assert len(sealed) == len(data) + CK.ENVELOPE_OVERHEAD and CK.is_sealed_blob(sealed) and CK.blob_epoch(sealed) == 7
    assert data[:64] not in sealed
    assert CK.open_blob({7: k1}, "trunk", sealed) == data
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_MISSING"):
        CK.open_blob({6: k1}, "trunk", sealed)
    for keys, kind, blob in (({7: k2}, "trunk", sealed), ({7: k1}, "expert", sealed),
                             ({7: k1}, "trunk", sealed[:-1] + bytes([sealed[-1] ^ 1])),
                             ({7: k1}, "trunk", sealed[:50] + bytes([sealed[50] ^ 1]) + sealed[51:]),
                             ({7: k1}, "trunk", sealed[:10] + bytes([sealed[10] ^ 1]) + sealed[11:])):
        with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_BLOB_AUTH"):
            CK.open_blob(keys, kind, blob)
    assert CK.seal_blob(k1, 8, "trunk", data)[40:] != sealed[40:], "a new epoch is a new ciphertext"


def _world(k=2, n=3):
    from nacl.signing import SigningKey

    dealer = b"\x0d" * 32
    seeds = [bytes([0x10 + i]) * 32 for i in range(n)]
    keys = [CK.RecipientKey.generate() for _ in range(n)]
    holders = [(f"v{i}", bytes(SigningKey(seeds[i]).verify_key.encode()), keys[i].public_bytes()) for i in range(n)]
    dealer_pub = bytes(SigningKey(dealer).verify_key.encode())
    vals = [CK.ShareHolder(validator_id=f"v{i}", validator_seed=seeds[i], recipient_key=keys[i], binding=BINDING, dealer_pubkeys=[dealer_pub])
            for i in range(n)]

    def deal(epoch):
        record, sealed, key = CK.deal_epoch(binding=BINDING, epoch=epoch, threshold=k, holders=holders, dealer_seed=dealer)
        for v in vals:
            assert v.accept_deal(record, sealed[v.validator_id]) == epoch
        return record, sealed, key

    return dealer_pub, vals, deal


def _allow(payload, pub):
    return None


@needs_runtime
def test_k_of_n_release_any_k_validators_rebuild_the_key_fewer_cannot():
    dealer_pub, vals, deal = _world()
    record, sealed, epoch_key = deal(1)
    epoch = CK.verify_epoch_record(record, binding=BINDING, dealer_pubkeys=[dealer_pub])
    learner_seed, learner_key = b"\x77" * 32, CK.RecipientKey.generate()
    request = CK.build_release_request(binding=BINDING, epoch=1, role="learner", participant_id="p1",
                                       recipient_public=learner_key.public_bytes(), signer_seed=learner_seed)
    shares = {}
    entries = []
    for v in vals:
        release, entry = v.release(request, authorize=_allow)
        index, share = CK.open_release(release, epoch=epoch, request=request, recipient_key=learner_key)
        shares[index] = share
        entries.append(entry)
        assert CK.verify_release_entry(release, epoch=epoch)["participant_id"] == "p1"
    assert len(shares) == 3
    for pair in ((1, 2), (1, 3), (2, 3)):
        assert CK.combine_shares(epoch, {i: shares[i] for i in pair}) == epoch_key
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_THRESHOLD"):
        CK.combine_shares(epoch, {1: shares[1]})
    assert all(s != epoch_key for s in shares.values())
    # a release names who got which share of which epoch, signed by the validator
    assert {e["validator_id"] for e in entries} == {"v0", "v1", "v2"} and all(e["kem_fp"] == learner_key.fingerprint() for e in entries)


@needs_runtime
def test_release_refusals_and_replay_gives_nothing_to_another_key():
    dealer_pub, vals, deal = _world()
    record, sealed, epoch_key = deal(1)
    epoch = CK.verify_epoch_record(record, binding=BINDING, dealer_pubkeys=[dealer_pub])
    learner_key, thief_key = CK.RecipientKey.generate(), CK.RecipientKey.generate()
    request = CK.build_release_request(binding=BINDING, epoch=1, role="learner", participant_id="p1",
                                       recipient_public=learner_key.public_bytes(), signer_seed=b"\x77" * 32)

    def deny(payload, pub):
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_NOT_ADMITTED: p1 is revoked")

    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_NOT_ADMITTED"):
        vals[0].release(request, authorize=deny)
    # a recorded request replayed by someone else: the answer is wrapped to the learner's key only
    replayed, _ = vals[0].release(request, authorize=_allow)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_(BINDING|UNWRAP)"):
        CK.open_release(replayed, epoch=epoch, request=request, recipient_key=thief_key)
    # a modified request (another key swapped in) no longer verifies
    tampered = request.replace(learner_key.public_bytes()[:32], thief_key.public_bytes()[:32])
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_(SIGNATURE|FORMAT)"):
        vals[0].release(tampered, authorize=_allow)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_STALE"):
        vals[0].release(request, authorize=_allow, now_ms=1)
    other_run = CK.build_release_request(binding={"run_id": "x", "run_genesis_id": "22" * 16}, epoch=1, role="learner", participant_id="p1",
                                         recipient_public=learner_key.public_bytes(), signer_seed=b"\x77" * 32)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_BINDING"):
        vals[0].release(other_run, authorize=_allow)
    future = CK.build_release_request(binding=BINDING, epoch=2, role="learner", participant_id="p1",
                                      recipient_public=learner_key.public_bytes(), signer_seed=b"\x77" * 32)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_MISSING"):
        vals[0].release(future, authorize=_allow)
    # a validator that hands out a wrong share is named by the recipient
    good_epoch, good_share = vals[1]._epochs[1]
    vals[1]._epochs[1] = (good_epoch, bytes(32))
    bad, _ = vals[1].release(request, authorize=_allow)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_SHARE: validator v1"):
        CK.open_release(bad, epoch=epoch, request=request, recipient_key=learner_key)


@needs_runtime
def test_rotation_a_revoked_learner_gets_no_later_epoch_and_old_key_opens_nothing_new():
    dealer_pub, vals, deal = _world()
    r1, _, key1 = deal(1)
    r2, _, key2 = deal(2)
    assert key1 != key2
    blob2 = CK.seal_blob(key2, 2, "trunk", b"version published after the learner was revoked")
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_MISSING"):
        CK.open_blob({1: key1}, "trunk", blob2)
    forged = blob2[:4] + struct.pack(">I", 1) + blob2[8:]
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_BLOB_AUTH"):
        CK.open_blob({1: key1}, "trunk", forged)


@needs_runtime
def test_deal_refuses_a_one_of_n_threshold_and_a_foreign_dealer():
    dealer_pub, vals, deal = _world()
    record, sealed, _ = deal(1)
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_SIGNATURE"):
        CK.verify_epoch_record(record, binding=BINDING, dealer_pubkeys=[b"\0" * 32])
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_POLICY"):
        CK.deal_epoch(binding=BINDING, epoch=1, threshold=1, holders=[("a", b"\0" * 32, CK.RecipientKey.generate().public_bytes()),
                                                                     ("b", b"\0" * 32, CK.RecipientKey.generate().public_bytes())], dealer_seed=b"\x0d" * 32)
    # a share dealt to one validator does not open for another
    with pytest.raises(CK.ContentKeyError, match="^REFUSED_CONTENT_KEY_UNWRAP"):
        vals[0].accept_deal(record, sealed["v1"])
