"""Cryptographic trust chain for canonical corpus manifests, blocks, and validation sets.

Every datum a node trains on or evaluates against is bound into the signed RunObject:

  Signed RunObject (control_service_pubkey)
    -> canon_corpus.{manifest_cid, manifest_digest, manifest_merkle_root,
                     tokenizer_sha256, val_digests}
    -> Signed canon-manifest envelope (Ed25519 under control_service_pubkey, bound to
       run_genesis_id / run_id / lineage_id)
       -> Per-member index_sha256, files_merkle_root, optional blocks_merkle_root
       -> Signed revision chain (prev_manifest_digest + client-enforced immutability
          of existing members' index_sha256, files_merkle_root, blocks_merkle_root,
          n_blocks, and train_blocks)
    -> Per-block Merkle inclusion proof verified by the node on every block fetch:
       - Mode 1 (full pre-sealed blocks_merkle_root): leaf -> file_root -> member
         blocks_merkle_root -> manifest_merkle_root.
       - Mode 2 (lazy signed file-commit anchored to files_merkle_root):
         file_entry_leaf -> member files_merkle_root AND signed canon-file-commit
         (binding member, file_idx, sidecar_sha256, n_blocks, file_blocks_merkle_root)
         AND leaf -> file_blocks_merkle_root.
    -> Validation artifacts verified fail-closed against RunObject val_digests.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey

from mesh.control import canon_corpus_policy as CCP, schema as S
from mesh.wire import cbor, ed25519, ids
from mesh.wire.status import DynError, DynStatus as D

__all__ = [
    "PRODUCTION_TOKENIZER",
    "CANON_TOKENIZER",
    "PRODUCTION_VOCAB",
    "PRODUCTION_EOS",
    "PRODUCTION_SEQ_LEN",
    "TOKENIZER_SHA256",
    "TOKENIZER_SHA256_HEX",
    "CANON_SIGNED_KINDS",
    "MerkleTree",
    "merkle_leaf",
    "merkle_node",
    "verify_merkle_proof",
    "block_leaf_hash",
    "file_entry_leaf_hash",
    "member_commitment_leaf_hash",
    "compute_manifest_merkle_root",
    "canonical_json_bytes",
    "manifest_body_digest",
    "sign_canon_record",
    "verify_canon_record",
    "sign_canon_manifest",
    "verify_canon_manifest",
    "verify_canon_revision",
    "sign_mix_weights",
    "verify_mix_weights",
    "sign_file_commit",
    "verify_file_commit",
    "verify_block_commitment",
    "verify_run_val_digests",
    "verify_run_val_artifact",
    "build_run_canon_policy",
    "sign_block_http_request",
    "verify_block_http_request",
]

PRODUCTION_TOKENIZER = "o200k-d1"
CANON_TOKENIZER = "parallax-o200k-d1"
PRODUCTION_VOCAB = 201_216
PRODUCTION_EOS = 199_999
PRODUCTION_SEQ_LEN = 4096

TOKENIZER_SPEC_BYTES = (
    f"parallax-tokenizer-v1|name={PRODUCTION_TOKENIZER}|canon={CANON_TOKENIZER}"
    f"|vocab={PRODUCTION_VOCAB}|eos={PRODUCTION_EOS}"
).encode("ascii")
TOKENIZER_SHA256 = hashlib.sha256(TOKENIZER_SPEC_BYTES).digest()
TOKENIZER_SHA256_HEX = TOKENIZER_SHA256.hex()

CANON_SIGNED_KINDS = frozenset({
    "canon-manifest",
    "canon-mix-weights",
    "canon-file-commit",
    "canon-grant-req",
    "canon-grant-reply",
})

_ENVELOPE_KEYS = frozenset({"v", "alg", "kind", "signer_key_id", "body", "sig"})
_MAX_ENVELOPE_BYTES = 4 * 1024 * 1024


def _require(ok: bool, status: D = D.RECORD_REJECTED, msg: str = "") -> None:
    if not ok:
        raise DynError(status, msg)


# ---------------------------------------------------------------------------
# Domain-separated binary SHA-256 Merkle tree
# ---------------------------------------------------------------------------

def merkle_leaf(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def merkle_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def block_leaf_hash(blk_ntok: int, blk_sha256: bytes, blk_class: int, entries_wire: bytes | memoryview) -> bytes:
    """Cryptographic leaf binding a block's token count, raw token SHA-256, class, and full entry metadata."""
    _require(isinstance(blk_sha256, (bytes, bytearray)) and len(blk_sha256) == 32, D.REFUSED_DIGEST, "blk_sha256 len")
    entries_digest = hashlib.sha256(entries_wire).digest()
    payload = b"CNBK_LEAF_V2" + struct.pack("<I32sI32s", int(blk_ntok), bytes(blk_sha256), int(blk_class), entries_digest)
    return merkle_leaf(payload)


def file_entry_leaf_hash(
    file_idx: int,
    sidecar_sha256: bytes,
    blocks_sha256: bytes,
    n_blocks: int,
    tokens: int,
) -> bytes:
    """Cryptographic leaf binding one file entry of ``index.json``."""
    _require(len(sidecar_sha256) == 32 and len(blocks_sha256) == 32, D.REFUSED_DIGEST, "file digest len")
    payload = b"CNBK_FILE_V2" + struct.pack(
        "<I32s32sIQ", int(file_idx), bytes(sidecar_sha256), bytes(blocks_sha256), int(n_blocks), int(tokens)
    )
    return merkle_leaf(payload)


def member_commitment_leaf_hash(row: Mapping[str, Any]) -> bytes:
    """Cryptographic leaf binding one member's immutable digest tuple in the signed manifest."""
    name = str(row["member"]).encode("utf-8")
    idx_sha = bytes.fromhex(str(row["index_sha256"]))
    files_root = bytes.fromhex(str(row["files_merkle_root"]))
    blk_root_hex = str(row.get("blocks_merkle_root") or "")
    blk_root = bytes.fromhex(blk_root_hex) if blk_root_hex else b"\x00" * 32
    _require(len(idx_sha) == 32 and len(files_root) == 32 and len(blk_root) == 32, D.REFUSED_DIGEST, "member digest len")
    payload = (
        b"CNBK_MEMBER_V2"
        + struct.pack("<I", len(name))
        + name
        + idx_sha
        + files_root
        + blk_root
        + struct.pack("<IIQQ", int(row["n_blocks"]), int(row["train_blocks"]), int(row["tokens"]), int(row["docs"]))
    )
    return merkle_leaf(payload)


class MerkleTree:
    """Compact binary SHA-256 Merkle tree supporting O(log N) inclusion proofs."""

    __slots__ = ("n_leaves", "_levels")

    def __init__(self, leaves: Sequence[bytes]) -> None:
        if not leaves:
            raise ValueError("MerkleTree requires at least one leaf")
        cur = [bytes(h) for h in leaves]
        for h in cur:
            if len(h) != 32:
                raise ValueError(f"Merkle leaf must be 32 bytes, got {len(h)}")
        self.n_leaves = len(cur)
        levels: list[list[bytes]] = [cur]
        while len(cur) > 1:
            nxt: list[bytes] = []
            n = len(cur)
            for i in range(0, n, 2):
                left = cur[i]
                right = cur[i + 1] if (i + 1) < n else left
                nxt.append(merkle_node(left, right))
            levels.append(nxt)
            cur = nxt
        self._levels = levels

    @property
    def root(self) -> bytes:
        return self._levels[-1][0]

    def proof(self, index: int) -> list[bytes]:
        if not (0 <= index < self.n_leaves):
            raise IndexError(f"leaf index {index} out of range [0, {self.n_leaves})")
        siblings: list[bytes] = []
        idx = int(index)
        for level in self._levels[:-1]:
            sib = idx ^ 1
            siblings.append(level[sib] if sib < len(level) else level[idx])
            idx >>= 1
        return siblings


def verify_merkle_proof(
    leaf: bytes,
    index: int,
    n_leaves: int,
    proof: Sequence[bytes],
    expected_root: bytes,
) -> bool:
    """Verify a binary Merkle inclusion proof for ``leaf`` at ``index`` in an ``n_leaves`` tree."""
    if not (isinstance(leaf, (bytes, bytearray)) and len(leaf) == 32):
        return False
    if not (isinstance(expected_root, (bytes, bytearray)) and len(expected_root) == 32):
        return False
    if not (isinstance(n_leaves, int) and n_leaves >= 1 and isinstance(index, int) and 0 <= index < n_leaves):
        return False
    expected_depth = 0
    width = n_leaves
    while width > 1:
        expected_depth += 1
        width = (width + 1) // 2
    if len(proof) != expected_depth:
        return False
    cur = bytes(leaf)
    idx = int(index)
    for sib in proof:
        if not (isinstance(sib, (bytes, bytearray)) and len(sib) == 32):
            return False
        if (idx & 1) == 0:
            cur = merkle_node(cur, bytes(sib))
        else:
            cur = merkle_node(bytes(sib), cur)
        idx >>= 1
    return cur == bytes(expected_root)


def compute_manifest_merkle_root(members: Sequence[Mapping[str, Any]]) -> bytes:
    ordered = sorted(members, key=lambda r: str(r["member"]))
    if not ordered:
        raise DynError(D.RECORD_REJECTED, "manifest has no members")
    return MerkleTree([member_commitment_leaf_hash(r) for r in ordered]).root


# ---------------------------------------------------------------------------
# Domain-separated Ed25519 envelope signing & verification
# ---------------------------------------------------------------------------

def _domain(kind: str) -> bytes:
    _require(kind in CANON_SIGNED_KINDS, D.RECORD_REJECTED, f"unknown canon signed kind {kind!r}")
    return f"parallax/canon/{kind}/v1".encode("ascii")


def _preimage(kind: str, body_bytes: bytes) -> bytes:
    d = _domain(kind)
    return len(d).to_bytes(2, "big") + d + body_bytes


@dataclass(frozen=True)
class VerifiedCanonRecord:
    kind: str
    body: dict[str, Any]
    body_bytes: bytes
    envelope_bytes: bytes
    signer_key_id: bytes
    signer_pubkey: bytes

    @property
    def record_cid(self) -> bytes:
        return ids.cid(self.envelope_bytes)

    @property
    def body_digest(self) -> bytes:
        return hashlib.sha256(self.body_bytes).digest()


def sign_canon_record(kind: str, body: Mapping[str, Any] | bytes, seed: bytes) -> bytes:
    """Sign a canonical CBOR body with Ed25519 domain separation ``parallax/canon/<kind>/v1``."""
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_AUTH, "32-byte Ed25519 seed required")
    body_bytes = bytes(body) if isinstance(body, (bytes, bytearray)) else cbor.encode(dict(body), max_size=_MAX_ENVELOPE_BYTES)
    cbor.check(body_bytes, max_size=_MAX_ENVELOPE_BYTES)
    sk = SigningKey(bytes(seed))
    pub = bytes(sk.verify_key)
    sig = sk.sign(_preimage(kind, body_bytes)).signature
    env = {
        "v": 1,
        "alg": "Ed25519",
        "kind": kind,
        "signer_key_id": ids.kid(pub),
        "body": body_bytes,
        "sig": bytes(sig),
    }
    return cbor.encode(env, max_size=_MAX_ENVELOPE_BYTES)


def verify_canon_record(kind: str, raw: bytes, expected_pubkey: bytes) -> VerifiedCanonRecord:
    """Verify domain-separated Ed25519 signature, signer key id, and canonical CBOR body."""
    _require(isinstance(raw, (bytes, bytearray)) and len(raw) <= _MAX_ENVELOPE_BYTES, D.SIZE_LIMIT, "envelope too large")
    _require(
        isinstance(expected_pubkey, (bytes, bytearray)) and len(expected_pubkey) == 32,
        D.REFUSED_AUTH,
        "32-byte Ed25519 pubkey required",
    )
    pub = bytes(expected_pubkey)
    try:
        env = cbor.decode(bytes(raw), max_size=_MAX_ENVELOPE_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"invalid canon envelope: {exc}") from None
    _require(isinstance(env, dict) and set(env) == _ENVELOPE_KEYS, D.RECORD_REJECTED, "malformed canon envelope")
    _require(env["v"] == 1 and env["alg"] == "Ed25519" and env["kind"] == kind, D.RECORD_REJECTED, "envelope header mismatch")
    body_bytes = env["body"]
    sig = env["sig"]
    kid = env["signer_key_id"]
    _require(
        isinstance(body_bytes, bytes) and isinstance(sig, bytes) and len(sig) == 64 and isinstance(kid, bytes),
        D.RECORD_REJECTED,
        "envelope field types",
    )
    _require(kid == ids.kid(pub), D.BAD_SIGNATURE, "signer_key_id disagrees with pinned trust anchor")
    try:
        ed25519.verify(pub, _preimage(kind, body_bytes), sig)
    except (BadSignatureError, Exception):
        raise DynError(D.BAD_SIGNATURE, f"{kind}: Ed25519 signature verification failed") from None
    try:
        body = cbor.decode(body_bytes, max_size=_MAX_ENVELOPE_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"{kind}: invalid canonical body: {exc}") from None
    _require(isinstance(body, dict), D.RECORD_REJECTED, f"{kind}: body must be a map")
    return VerifiedCanonRecord(
        kind=kind,
        body=body,
        body_bytes=body_bytes,
        envelope_bytes=bytes(raw),
        signer_key_id=kid,
        signer_pubkey=pub,
    )


# ---------------------------------------------------------------------------
# Signed canon-manifest & revision chain
# ---------------------------------------------------------------------------

def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def manifest_body_digest(manifest: Mapping[str, Any]) -> bytes:
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).digest()


def manifest_content_digest(manifest: Mapping[str, Any]) -> bytes:
    """Stable, run-binding-independent content digest of a sealed canon manifest.

    Covers stage, stage token totals, tokenizer identity, manifest Merkle root,
    and every member's immutable block/file roots and token/block counts, while
    excluding run-binding keys (``run_id``, ``run_genesis_id``, ``lineage_id``)
    so pre-binding operator manifests and run-bound signed manifests hash identically.
    """
    members = manifest.get("members") or []
    ordered_members = [
        {
            "member": str(m["member"]),
            "n_blocks": int(m["n_blocks"]),
            "train_blocks": int(m.get("train_blocks", m["n_blocks"])),
            "tokens": int(m["tokens"]),
            "index_sha256": str(m["index_sha256"]),
            "files_merkle_root": str(m["files_merkle_root"]),
            "blocks_merkle_root": str(m.get("blocks_merkle_root") or ""),
        }
        for m in sorted(members, key=lambda r: str(r["member"]))
    ]
    stage_tokens = int(manifest.get("stage_tokens", 0) or 0)
    payload = {
        "v": 1,
        "stage": str(manifest.get("stage", "")),
        "stage_tokens": stage_tokens,
        "target_stage_tokens": int(manifest.get("target_stage_tokens", stage_tokens) or stage_tokens),
        "tokenizer": str(manifest.get("tokenizer", "")),
        "canon_tokenizer": str(manifest.get("canon_tokenizer", "")),
        "vocab": int(manifest.get("vocab", 0) or 0),
        "eos": int(manifest.get("eos", -1)),
        "tokenizer_sha256": str(manifest.get("tokenizer_sha256") or TOKENIZER_SHA256_HEX),
        "manifest_merkle_root": compute_manifest_merkle_root(members).hex(),
        "members": ordered_members,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).digest()


def manifest_mix_content_digest(manifest: Mapping[str, Any]) -> bytes:
    """Stable, run-binding-independent content digest of a manifest's member mix weights and stage quotas."""
    members = manifest.get("members") or []
    stage_tokens = int(manifest.get("stage_tokens", 0) or 0)
    payload = {
        "v": 1,
        "stage": str(manifest.get("stage", "")),
        "stage_tokens": stage_tokens,
        "members": [
            [str(m["member"]), int(m["weight_int"]), int(m["stage_quota_tokens"])]
            for m in sorted(members, key=lambda r: str(r["member"]))
        ],
    }
    return hashlib.sha256(canonical_json_bytes(payload)).digest()


def _validate_manifest_fields(manifest: Mapping[str, Any]) -> None:
    _require(isinstance(manifest, Mapping), D.RECORD_REJECTED, "manifest must be a mapping")
    _require(manifest.get("format") in ("dataserve_manifest:1", "dataserve_manifest:2"), D.RECORD_REJECTED, "manifest format")
    _require(manifest.get("tokenizer") == PRODUCTION_TOKENIZER, D.REFUSED_BINDING, "tokenizer mismatch")
    _require(manifest.get("canon_tokenizer") == CANON_TOKENIZER, D.REFUSED_BINDING, "canon_tokenizer mismatch")
    _require(int(manifest.get("vocab", 0)) == PRODUCTION_VOCAB, D.REFUSED_BINDING, "vocab mismatch")
    _require(int(manifest.get("eos", -1)) == PRODUCTION_EOS, D.REFUSED_BINDING, "eos mismatch")
    _require(manifest.get("tokenizer_sha256") == TOKENIZER_SHA256_HEX, D.REFUSED_DIGEST, "tokenizer_sha256 mismatch")
    expected_sha = str(manifest.get("manifest_sha256", ""))
    actual_sha = manifest_body_digest(manifest).hex()
    _require(expected_sha == actual_sha, D.REFUSED_DIGEST, "manifest_sha256 mismatch")
    members = manifest.get("members")
    _require(isinstance(members, list) and bool(members), D.RECORD_REJECTED, "manifest has no active members")
    merkle_root = compute_manifest_merkle_root(members).hex()
    _require(
        str(manifest.get("manifest_merkle_root", "")) == merkle_root,
        D.REFUSED_DIGEST,
        "manifest_merkle_root mismatch",
    )


def sign_canon_manifest(
    manifest: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    seed: bytes,
) -> bytes:
    """Bind a verified manifest to ``{run_genesis_id, run_id, lineage_id}`` and sign it."""
    body = dict(manifest)
    for k in ("run_genesis_id", "run_id", "lineage_id"):
        _require(k in binding and ids.is_hex32(binding[k]), D.REFUSED_BINDING, f"invalid binding {k}")
        body[k] = str(binding[k])
    body["tokenizer_sha256"] = TOKENIZER_SHA256_HEX
    body["manifest_merkle_root"] = compute_manifest_merkle_root(body["members"]).hex()
    body["manifest_sha256"] = manifest_body_digest(body).hex()
    _validate_manifest_fields(body)
    payload_bytes = canonical_json_bytes(body)
    envelope_body = {
        "v": 1,
        "run_genesis_id": body["run_genesis_id"],
        "run_id": body["run_id"],
        "lineage_id": body["lineage_id"],
        "revision": int(body["revision"]),
        "manifest_digest": bytes.fromhex(body["manifest_sha256"]),
        "manifest_merkle_root": bytes.fromhex(body["manifest_merkle_root"]),
        "tokenizer_sha256": TOKENIZER_SHA256,
        "manifest_json": payload_bytes,
    }
    return sign_canon_record("canon-manifest", envelope_body, seed)


def verify_canon_manifest(
    signed_env: bytes,
    *,
    control_pubkey: bytes,
    run_object: Mapping[str, Any],
    require_initial_pin: bool = True,
) -> tuple[dict[str, Any], VerifiedCanonRecord]:
    """Verify signed ``canon-manifest`` against ``control_pubkey`` and signed ``run_object``."""
    verified = verify_canon_record("canon-manifest", signed_env, control_pubkey)
    eb = verified.body
    _require(eb.get("v") == 1 and isinstance(eb.get("manifest_json"), bytes), D.RECORD_REJECTED, "canon-manifest body")
    _require(S.binding_of(eb) == S.binding_of(run_object), D.WRONG_RUN, "canon-manifest run binding mismatch")
    manifest = json.loads(eb["manifest_json"].decode("utf-8"))
    _validate_manifest_fields(manifest)
    _require(S.binding_of(manifest) == S.binding_of(run_object), D.WRONG_RUN, "manifest json run binding mismatch")
    _require(int(manifest["revision"]) == int(eb["revision"]), D.REFUSED_BINDING, "manifest revision header mismatch")
    _require(
        bytes.fromhex(manifest["manifest_sha256"]) == eb["manifest_digest"],
        D.REFUSED_DIGEST,
        "manifest digest header mismatch",
    )
    _require(
        bytes.fromhex(manifest["manifest_merkle_root"]) == eb["manifest_merkle_root"],
        D.REFUSED_DIGEST,
        "manifest merkle root header mismatch",
    )
    _require(eb["tokenizer_sha256"] == TOKENIZER_SHA256, D.REFUSED_DIGEST, "manifest tokenizer digest mismatch")

    policy = run_object.get("canon_corpus")
    if policy is None and run_object.get("execution_profile") == "production":
        raise DynError(D.MISSING_FIELD, "production RunObject must bind canon_corpus")
    if policy is not None:
        CCP.CANON_CORPUS_POLICY.validate(policy)
        _require(policy["tokenizer_sha256"] == TOKENIZER_SHA256, D.REFUSED_DIGEST, "RunObject tokenizer digest mismatch")
        if require_initial_pin:
            pinned_rev = int(policy.get("manifest_revision", 0))
            if int(eb["revision"]) == pinned_rev:
                _require(verified.record_cid == policy["manifest_cid"], D.REFUSED_DIGEST, "manifest CID differs from RunObject")
                _require(
                    eb["manifest_digest"] == policy["manifest_digest"],
                    D.REFUSED_DIGEST,
                    "manifest digest differs from RunObject",
                )
                _require(
                    eb["manifest_merkle_root"] == policy["manifest_merkle_root"],
                    D.REFUSED_DIGEST,
                    "manifest merkle root differs from RunObject",
                )
            else:
                _require(
                    int(eb["revision"]) > pinned_rev,
                    D.REFUSED_STATE,
                    f"manifest revision {eb['revision']} older than pinned revision {pinned_rev}",
                )
                pinned_hex = policy["manifest_digest"].hex()
                ancestors = [str(x) for x in (manifest.get("ancestor_digests") or [])]
                prev_hex = str(manifest.get("prev_manifest_digest") or "")
                _require(
                    pinned_hex == prev_hex or pinned_hex in ancestors,
                    D.REFUSED_DIGEST,
                    "manifest revision does not chain from RunObject pinned manifest digest",
                )
        verify_run_val_digests(run_object, manifest.get("val_contracts") or {})
        if "mix_weights_cid" in policy:
            m_cid_hex = str(manifest.get("mix_weights_cid") or "")
            m_sha_hex = str(manifest.get("mix_weights_sha256") or "")
            _require(
                m_cid_hex == policy["mix_weights_cid"].hex()
                and m_sha_hex == policy["mix_weights_sha256"].hex(),
                D.REFUSED_DIGEST,
                "manifest mix_weights commitment differs from signed RunObject",
            )
    return manifest, verified


def sign_mix_weights(
    member_weights: Mapping[str, float | int],
    *,
    binding: Mapping[str, Any],
    stage: str,
    stage_tokens: int,
    seed: bytes,
    weight_scale: int = 10**9,
) -> bytes:
    """Sign an owner-approved per-member mix weight table bound to a run and stage.

    ``member_weights`` maps member name -> positive integer weights summing to
    ``weight_scale`` (or positive floats/ints normalized deterministically via
    largest-remainder rounding to exact integers summing to ``weight_scale``).
    """
    _require(isinstance(member_weights, Mapping) and bool(member_weights), D.RECORD_REJECTED, "mix weights empty")
    _require(isinstance(stage, str) and 0 < len(stage) <= 32, D.RECORD_REJECTED, "invalid mix weights stage")
    _require(type(stage_tokens) is int and stage_tokens > 0, D.RECORD_REJECTED, "stage_tokens must be positive uint")
    _require(type(weight_scale) is int and weight_scale > 0, D.RECORD_REJECTED, "weight_scale must be positive uint")
    for k in ("run_genesis_id", "run_id", "lineage_id"):
        _require(k in binding and ids.is_hex32(binding[k]), D.REFUSED_BINDING, f"invalid binding {k}")

    items: list[tuple[str, float]] = []
    all_int = True
    for name, raw_w in sorted(member_weights.items()):
        _require(isinstance(name, str) and 0 < len(name) <= 128, D.RECORD_REJECTED, "invalid member name in mix weights")
        if type(raw_w) is not int:
            all_int = False
        val = float(raw_w)
        _require(val > 0.0 and val == val and val != float("inf"), D.RECORD_REJECTED, f"non-positive weight for {name!r}")
        items.append((name, val))

    if all_int and sum(int(v) for _, v in items) == weight_scale:
        int_weights = {name: int(v) for name, v in items}
    else:
        total = sum(v for _, v in items)
        raw_scaled = [(name, (v / total) * weight_scale) for name, v in items]
        floors = {name: max(1, int(val)) for name, val in raw_scaled}
        rem = weight_scale - sum(floors.values())
        if rem > 0:
            order = sorted(raw_scaled, key=lambda kv: (kv[1] - int(kv[1]), kv[0]), reverse=True)
            for idx in range(rem):
                floors[order[idx % len(order)][0]] += 1
        elif rem < 0:
            order = sorted(raw_scaled, key=lambda kv: (kv[1] - int(kv[1]), kv[0]))
            need = -rem
            for name, _ in order:
                if need <= 0:
                    break
                if floors[name] > 1:
                    dec = min(need, floors[name] - 1)
                    floors[name] -= dec
                    need -= dec
            _require(need == 0, D.RECORD_REJECTED, "cannot normalize mix weights to weight_scale")
        int_weights = floors

    _require(sum(int_weights.values()) == weight_scale, D.RECORD_REJECTED, "mix weights must sum to weight_scale")
    rows = cbor.sorted_iarray(
        [{"member": name, "weight_int": int(int_weights[name])} for name in sorted(int_weights)],
        ("member",),
    )
    body = {
        "v": 1,
        "run_genesis_id": str(binding["run_genesis_id"]),
        "run_id": str(binding["run_id"]),
        "lineage_id": str(binding["lineage_id"]),
        "stage": str(stage),
        "stage_tokens": int(stage_tokens),
        "weight_scale": int(weight_scale),
        "weights": rows,
    }
    return sign_canon_record("canon-mix-weights", body, seed)


def verify_mix_weights(
    signed_env: bytes,
    *,
    control_pubkey: bytes,
    expected_binding: Mapping[str, Any] | None = None,
    expected_stage: str | None = None,
) -> dict[str, Any]:
    """Verify a signed ``canon-mix-weights`` envelope and return normalized metadata + integer weights."""
    verified = verify_canon_record("canon-mix-weights", signed_env, control_pubkey)
    body = verified.body
    _require(isinstance(body, dict) and body.get("v") == 1, D.RECORD_REJECTED, "invalid canon-mix-weights body")
    for k in ("run_genesis_id", "run_id", "lineage_id"):
        _require(ids.is_hex32(body.get(k)), D.REFUSED_BINDING, f"invalid mix-weights binding {k}")
    if expected_binding is not None:
        _require(S.binding_of(body) == S.binding_of(expected_binding), D.WRONG_RUN, "mix-weights run binding mismatch")
    stage = str(body.get("stage", ""))
    _require(bool(stage) and len(stage) <= 32, D.RECORD_REJECTED, "invalid mix-weights stage")
    if expected_stage is not None:
        _require(stage == str(expected_stage), D.REFUSED_BINDING, f"mix-weights stage {stage!r} != {expected_stage!r}")
    stage_tokens = body.get("stage_tokens")
    weight_scale = body.get("weight_scale")
    _require(type(stage_tokens) is int and stage_tokens > 0, D.RECORD_REJECTED, "mix-weights stage_tokens")
    _require(type(weight_scale) is int and weight_scale > 0, D.RECORD_REJECTED, "mix-weights weight_scale")
    rows = body.get("weights")
    _require(isinstance(rows, list) and bool(rows), D.RECORD_REJECTED, "mix-weights empty")
    weights: dict[str, int] = {}
    prev_key = b""
    for row in rows:
        _require(isinstance(row, dict) and set(row) == {"member", "weight_int"}, D.RECORD_REJECTED, "mix-weights row shape")
        m = row["member"]
        wi = row["weight_int"]
        _require(isinstance(m, str) and 0 < len(m) <= 128, D.RECORD_REJECTED, "mix-weights member name")
        m_key = cbor.encode(m)
        _require(m_key > prev_key, D.RECORD_REJECTED, "mix-weights member order")
        _require(type(wi) is int and wi > 0, D.RECORD_REJECTED, "mix-weights weight_int must be positive uint")
        weights[m] = wi
        prev_key = m_key
    _require(sum(weights.values()) == weight_scale, D.RECORD_REJECTED, "mix-weights sum != weight_scale")
    return {
        "body": body,
        "weights": weights,
        "stage": stage,
        "stage_tokens": stage_tokens,
        "weight_scale": weight_scale,
        "cid": verified.record_cid,
        "sha256": hashlib.sha256(bytes(signed_env)).digest(),
        "verified": verified,
    }


def verify_canon_revision(
    current_manifest: Mapping[str, Any],
    new_signed_env: bytes,
    *,
    control_pubkey: bytes,
    run_object: Mapping[str, Any],
) -> tuple[dict[str, Any], VerifiedCanonRecord]:
    """Accept a manifest revision ONLY if signed by ``control_pubkey``, chained, and existing members are immutable."""
    new_manifest, verified = verify_canon_manifest(
        new_signed_env,
        control_pubkey=control_pubkey,
        run_object=run_object,
        require_initial_pin=False,
    )
    old_rev = int(current_manifest["revision"])
    new_rev = int(new_manifest["revision"])
    _require(new_rev > old_rev, D.REFUSED_STATE, f"revision {new_rev} <= current {old_rev}")

    old_digest = str(current_manifest["manifest_sha256"])
    prev_digest = str(new_manifest.get("prev_manifest_digest") or "")
    ancestors = [str(x) for x in (new_manifest.get("ancestor_digests") or [])]
    _require(
        prev_digest == old_digest or old_digest in ancestors,
        D.REFUSED_BINDING,
        "manifest revision does not chain from current manifest",
    )

    # Client-side immutability invariant: NO existing member may be removed or modified.
    new_by_name = {str(r["member"]): r for r in new_manifest["members"]}
    for old_row in current_manifest["members"]:
        name = str(old_row["member"])
        _require(name in new_by_name, D.REFUSED_BINDING, f"revision removed existing member {name!r}")
        new_row = new_by_name[name]
        for key in ("gen_dir", "index_sha256", "files_merkle_root", "n_blocks", "train_blocks", "tokens", "docs"):
            _require(
                new_row.get(key) == old_row.get(key),
                D.REFUSED_BINDING,
                f"revision mutated existing member {name!r} field {key}",
            )
        if old_row.get("blocks_merkle_root"):
            _require(
                new_row.get("blocks_merkle_root") == old_row.get("blocks_merkle_root"),
                D.REFUSED_BINDING,
                f"revision mutated existing member {name!r} blocks_merkle_root",
            )
    return new_manifest, verified


# ---------------------------------------------------------------------------
# Signed per-file Merkle commitment & client block verification
# ---------------------------------------------------------------------------

def sign_file_commit(
    *,
    binding: Mapping[str, Any],
    member: str,
    file_idx: int,
    sidecar_sha256: bytes,
    n_blocks: int,
    file_blocks_merkle_root: bytes,
    seed: bytes,
) -> bytes:
    body = {
        "v": 1,
        **S.binding_of(binding),
        "member": str(member),
        "file_idx": int(file_idx),
        "sidecar_sha256": bytes(sidecar_sha256),
        "n_blocks": int(n_blocks),
        "file_blocks_merkle_root": bytes(file_blocks_merkle_root),
    }
    return sign_canon_record("canon-file-commit", body, seed)


def verify_file_commit(
    signed_env: bytes,
    *,
    control_pubkey: bytes,
    run_object: Mapping[str, Any],
    member: str,
    file_idx: int,
    expected_sidecar_sha256: bytes,
    expected_n_blocks: int,
) -> bytes:
    verified = verify_canon_record("canon-file-commit", signed_env, control_pubkey)
    b = verified.body
    _require(b.get("v") == 1, D.RECORD_REJECTED, "canon-file-commit version")
    _require(S.binding_of(b) == S.binding_of(run_object), D.WRONG_RUN, "file-commit run binding")
    _require(
        b.get("member") == member
        and b.get("file_idx") == int(file_idx)
        and b.get("sidecar_sha256") == bytes(expected_sidecar_sha256)
        and b.get("n_blocks") == int(expected_n_blocks)
        and isinstance(b.get("file_blocks_merkle_root"), bytes)
        and len(b["file_blocks_merkle_root"]) == 32,
        D.REFUSED_DIGEST,
        f"file-commit mismatch for {member}[{file_idx}]",
    )
    return bytes(b["file_blocks_merkle_root"])


def verify_block_commitment(
    *,
    member_row: Mapping[str, Any],
    block_idx: int,
    blk_ntok: int,
    blk_sha256: bytes,
    blk_class: int,
    entries_wire: bytes | memoryview,
    raw_tokens: bytes | memoryview,
    proof_obj: Mapping[str, Any],
    control_pubkey: bytes,
    run_object: Mapping[str, Any],
) -> None:
    """Verify every decompressed block & metadata against the signed manifest trust chain."""
    _require(len(raw_tokens) == int(blk_ntok) * 4, D.REFUSED_DIGEST, "block decompressed length mismatch")
    actual_sha = hashlib.sha256(raw_tokens).digest()
    _require(actual_sha == bytes(blk_sha256), D.REFUSED_DIGEST, "block decompressed SHA-256 mismatch")

    leaf = block_leaf_hash(blk_ntok, blk_sha256, blk_class, entries_wire)
    file_idx = int(proof_obj["file_idx"])
    local_blk = int(proof_obj["local_blk"])
    n_file_blocks = int(proof_obj["n_file_blocks"])
    n_files = int(member_row["n_files"])
    file_proof = [bytes(x) for x in proof_obj["file_proof"]]
    member_proof = [bytes(x) for x in proof_obj["member_proof"]]
    _require(0 <= file_idx < n_files and 0 <= local_blk < n_file_blocks, D.REFUSED_DIGEST, "block proof coordinates")

    blocks_root_hex = str(member_row.get("blocks_merkle_root") or "")
    if blocks_root_hex:
        file_root = bytes(proof_obj["file_root"])
        _require(
            verify_merkle_proof(leaf, local_blk, n_file_blocks, file_proof, file_root),
            D.REFUSED_DIGEST,
            f"{member_row['member']} blk {block_idx}: invalid file-level Merkle proof",
        )
        _require(
            verify_merkle_proof(file_root, file_idx, n_files, member_proof, bytes.fromhex(blocks_root_hex)),
            D.REFUSED_DIGEST,
            f"{member_row['member']} blk {block_idx}: invalid member-level blocks Merkle proof",
        )
        return

    # Mode 2: verify file_entry_leaf against signed files_merkle_root, then signed canon-file-commit.
    files_root_hex = str(member_row.get("files_merkle_root") or "")
    _require(bool(files_root_hex), D.REFUSED_DIGEST, f"{member_row['member']}: missing signed Merkle root")
    sidecar_sha = bytes(proof_obj["sidecar_sha256"])
    blocks_file_sha = bytes(proof_obj["blocks_file_sha256"])
    file_tokens = int(proof_obj["file_tokens"])
    file_entry_leaf = file_entry_leaf_hash(file_idx, sidecar_sha, blocks_file_sha, n_file_blocks, file_tokens)
    _require(
        verify_merkle_proof(file_entry_leaf, file_idx, n_files, member_proof, bytes.fromhex(files_root_hex)),
        D.REFUSED_DIGEST,
        f"{member_row['member']} blk {block_idx}: file entry not in signed files_merkle_root",
    )
    file_commit_env = bytes(proof_obj.get("file_commit_env") or b"")
    _require(bool(file_commit_env), D.REFUSED_AUTH, f"{member_row['member']} blk {block_idx}: missing signed file commit")
    file_root = verify_file_commit(
        file_commit_env,
        control_pubkey=control_pubkey,
        run_object=run_object,
        member=str(member_row["member"]),
        file_idx=file_idx,
        expected_sidecar_sha256=sidecar_sha,
        expected_n_blocks=n_file_blocks,
    )
    _require(
        verify_merkle_proof(leaf, local_blk, n_file_blocks, file_proof, file_root),
        D.REFUSED_DIGEST,
        f"{member_row['member']} blk {block_idx}: invalid block proof against signed file commit",
    )


# ---------------------------------------------------------------------------
# RunObject validation digest enforcement
# ---------------------------------------------------------------------------

def build_run_canon_policy(
    *,
    signed_manifest_env: bytes,
    manifest: Mapping[str, Any],
    block_server_urls: list[str] | None = None,
    server_tls_sha256: bytes | None = None,
    blocks_per_grant: int | None = None,
    eval_every_steps: int | None = None,
    eval_windows_per_node: int | None = None,
    corrupt_quarantine_threshold: int | None = None,
    grant_shards: int | None = None,
    mix_weights_cid: bytes | None = None,
    mix_weights_sha256: bytes | None = None,
) -> dict[str, Any]:
    """Derive the exact ``RunObject['canon_corpus']`` policy map from a signed manifest."""
    val_contracts = manifest.get("val_contracts") or {}
    _require(isinstance(val_contracts, Mapping) and bool(val_contracts), D.MISSING_FIELD, "manifest missing val_contracts")
    val_rows = []
    for name, contract in sorted(val_contracts.items()):
        val_rows.append(
            {
                "name": str(name),
                "sha256": bytes.fromhex(str(contract["sha256"])),
                "sidecar_sha256": bytes.fromhex(str(contract["sidecar_sha256"])),
                "bytes": int(contract["bytes"]),
                "seq_len": int(contract["seq_len"]),
                "n_windows": int(contract["n_windows"]),
            }
        )
    env_body = cbor.decode(cbor.decode(bytes(signed_manifest_env))["body"])
    bound_digest = bytes(env_body["manifest_digest"])
    bound_merkle = bytes(env_body["manifest_merkle_root"])
    if mix_weights_cid is None and manifest.get("mix_weights_cid"):
        mix_weights_cid = bytes.fromhex(str(manifest["mix_weights_cid"]))
    if mix_weights_sha256 is None and manifest.get("mix_weights_sha256"):
        mix_weights_sha256 = bytes.fromhex(str(manifest["mix_weights_sha256"]))
    return CCP.build_policy(
        manifest_revision=int(env_body.get("revision", manifest.get("revision", 0))),
        manifest_cid=ids.cid(signed_manifest_env),
        manifest_digest=bound_digest,
        manifest_merkle_root=bound_merkle,
        tokenizer_sha256=TOKENIZER_SHA256,
        stage=str(manifest["stage"]),
        stage_tokens=int(manifest["stage_tokens"]),
        val_digests=val_rows,
        block_server_urls=block_server_urls,
        server_tls_sha256=server_tls_sha256,
        blocks_per_grant=blocks_per_grant,
        eval_every_steps=eval_every_steps,
        eval_windows_per_node=eval_windows_per_node,
        corrupt_quarantine_threshold=corrupt_quarantine_threshold,
        grant_shards=grant_shards,
        mix_weights_cid=mix_weights_cid,
        mix_weights_sha256=mix_weights_sha256,
    )


def _block_http_preimage(
    *,
    method: str,
    path: str,
    participant_id: str,
    incarnation: int,
    timestamp_ms: int,
    nonce: str,
    binding: Mapping[str, Any],
) -> bytes:
    msg = {
        "v": 1,
        "domain": "parallax/canon-http-read/v1",
        "method": str(method).upper(),
        "path": str(path),
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "timestamp_ms": int(timestamp_ms),
        "nonce": str(nonce),
        "run_genesis_id": str(binding["run_genesis_id"]),
        "run_id": str(binding["run_id"]),
        "lineage_id": str(binding["lineage_id"]),
    }
    return cbor.encode(msg)


def sign_block_http_request(
    *,
    method: str,
    path: str,
    node_seed: bytes,
    incarnation: int,
    binding: Mapping[str, Any],
    timestamp_ms: int,
    nonce: str,
) -> dict[str, str]:
    """Produce fleet-identity Ed25519 auth headers for authenticated canon block server reads (P1-1)."""
    sk = SigningKey(bytes(node_seed))
    pub = bytes(sk.verify_key)
    pid = ids.participant_id(pub)
    preimage = _block_http_preimage(
        method=method,
        path=path,
        participant_id=pid,
        incarnation=incarnation,
        timestamp_ms=timestamp_ms,
        nonce=nonce,
        binding=binding,
    )
    sig = bytes(sk.sign(preimage).signature)
    return {
        "X-Mesh-Participant": pid,
        "X-Mesh-Incarnation": str(int(incarnation)),
        "X-Mesh-Timestamp-Ms": str(int(timestamp_ms)),
        "X-Mesh-Nonce": str(nonce),
        "X-Mesh-Sig": sig.hex(),
    }


def verify_block_http_request(
    *,
    method: str,
    path: str,
    headers: Mapping[str, str],
    pubkey_for_member: Any,
    binding: Mapping[str, Any],
    now_ms: int,
    max_skew_ms: int = 120_000,
) -> tuple[str, int, str]:
    """Verify fleet-identity Ed25519 headers on a canon block server read (P1-1).

    ``pubkey_for_member(participant_id, incarnation)`` MUST look up the admitted live
    fleet member (e.g. via etcd ``members/0``) and return its 32-byte Ed25519 pubkey,
    or ``None`` if unknown/fenced. Returns ``(participant_id, incarnation, nonce)``.
    """
    h = {str(k).lower(): str(v) for k, v in headers.items()}
    pid = h.get("x-mesh-participant", "").strip()
    inc_s = h.get("x-mesh-incarnation", "").strip()
    ts_s = h.get("x-mesh-timestamp-ms", "").strip()
    nonce = h.get("x-mesh-nonce", "").strip()
    sig_hex = h.get("x-mesh-sig", "").strip()
    _require(bool(pid and inc_s and ts_s and nonce and sig_hex), D.REFUSED_AUTH, "missing fleet auth headers")
    _require(len(nonce) <= 64, D.REFUSED_AUTH, "nonce too long")
    try:
        inc = int(inc_s)
        ts_ms = int(ts_s)
        sig = bytes.fromhex(sig_hex)
    except ValueError as exc:
        raise DynError(D.REFUSED_AUTH, f"malformed fleet auth header: {exc}") from exc
    _require(inc > 0 and len(sig) == 64, D.REFUSED_AUTH, "invalid incarnation or signature length")
    _require(abs(int(now_ms) - ts_ms) <= max_skew_ms, D.REFUSED_AUTH, "request timestamp outside skew window")
    pub = pubkey_for_member(pid, inc)
    _require(isinstance(pub, (bytes, bytearray)) and len(pub) == 32, D.REFUSED_AUTH, "unadmitted or fenced participant")
    _require(ids.participant_id(bytes(pub)) == pid, D.REFUSED_AUTH, "participant_id pubkey mismatch")
    preimage = _block_http_preimage(
        method=method,
        path=path,
        participant_id=pid,
        incarnation=inc,
        timestamp_ms=ts_ms,
        nonce=nonce,
        binding=binding,
    )
    try:
        ed25519.verify(bytes(pub), preimage, sig)
    except (BadSignatureError, ValueError) as exc:
        raise DynError(D.REFUSED_AUTH, f"invalid fleet request signature: {exc}") from exc
    return pid, inc, nonce


def verify_run_val_digests(run_object: Mapping[str, Any], val_contracts: Mapping[str, Any]) -> None:
    """Verify manifest ``val_contracts`` match every validation digest bound into ``run_object``."""
    policy = run_object.get("canon_corpus")
    if policy is None:
        return
    CCP.CANON_CORPUS_POLICY.validate(policy)
    for pinned in policy["val_digests"]:
        name = str(pinned["name"])
        _require(name in val_contracts, D.REFUSED_DIGEST, f"missing sealed val contract {name!r}")
        c = val_contracts[name]
        _require(
            bytes.fromhex(str(c["sha256"])) == pinned["sha256"]
            and bytes.fromhex(str(c["sidecar_sha256"])) == pinned["sidecar_sha256"]
            and int(c["bytes"]) == int(pinned["bytes"])
            and int(c["seq_len"]) == int(pinned["seq_len"])
            and int(c["n_windows"]) == int(pinned["n_windows"]),
            D.REFUSED_DIGEST,
            f"val contract {name!r} disagrees with signed RunObject digest",
        )


def verify_run_val_artifact(
    run_object: Mapping[str, Any],
    name: str,
    bin_path: str | Path,
    sidecar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Trainer-side fail-closed check: refuse any validation file whose digest differs from the signed RunObject."""
    policy = CCP.validate(dict(run_object))
    pinned = next((row for row in policy["val_digests"] if row["name"] == name), None)
    _require(pinned is not None, D.REFUSED_DIGEST, f"validation set {name!r} is not bound in signed RunObject")
    bp = Path(bin_path)
    _require(bp.is_file(), D.REFUSED_DIGEST, f"validation binary absent: {bp}")
    raw = bp.read_bytes()
    _require(len(raw) == int(pinned["bytes"]), D.REFUSED_DIGEST, f"val {name!r} byte length mismatch")
    _require(hashlib.sha256(raw).digest() == pinned["sha256"], D.REFUSED_DIGEST, f"val {name!r} SHA-256 differs from RunObject")
    sp = Path(sidecar_path) if sidecar_path is not None else Path(str(bp) + ".json")
    _require(sp.is_file(), D.REFUSED_DIGEST, f"validation sidecar absent: {sp}")
    side_raw = sp.read_bytes()
    _require(
        hashlib.sha256(side_raw).digest() == pinned["sidecar_sha256"],
        D.REFUSED_DIGEST,
        f"val {name!r} sidecar SHA-256 differs from RunObject",
    )
    side_doc = json.loads(side_raw.decode("utf-8"))
    _require(
        int(side_doc.get("seq_len", 0)) == int(pinned["seq_len"])
        and int(side_doc.get("n_windows", 0)) == int(pinned["n_windows"])
        and str(side_doc.get("sha256", "")) == pinned["sha256"].hex(),
        D.REFUSED_DIGEST,
        f"val {name!r} sidecar metadata disagrees with RunObject",
    )
    return side_doc
