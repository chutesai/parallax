"""Validator-signed dynamic expert block ownership epochs (s61_own2).

Implements the trust-root verification, canonical CBOR encoding, monotonic
epoch-chain validation, conversion to ``BlockAssignment``, and etcd storage
helpers for dynamic expert block ownership across N = 2..1,000 nodes.

Activation is strictly controlled by the sealed ``RunObject`` parameter
(``validator_quorum`` / ``open_admission``) — never by a per-process
environment switch — so relays and trainers cannot split-brain on whether
ownership epochs are active.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.open_admission import validate_validator_quorum
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry, OWN_ROW
from mesh.wire import cbor, ed25519, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

EPOCH_RECORD_NAME = "ownership-epoch"
EPOCH_MAX_BYTES = 128 * 1024
GENESIS_PREV_EPOCH_DIGEST = b"\x00" * 32
ZERO_STATE_DIGEST = b"\x00" * 32
HANDOFF_MODES = frozenset({"genesis", "retain", "planned", "failover"})
BLOCK_STATES = frozenset({"ACTIVE", "FROZEN"})
MAX_STANDBYS_PER_BLOCK = 4
MAX_VALIDATORS = OA.MAX_VALIDATORS

EPOCH_PREFIX = "epoch/"
EPOCH_LATEST_KEY = "epoch/latest"
# Prefix under ownership/0/ (distinct from members/ownership legacy "fence/"
# which ControlHead.fence_snapshot_cid snapshots as M.FENCE_RECORD).
FENCE_PREFIX = "block-fence/"
HANDOFF_REQ_PREFIX = "handoff-req/"
HANDOFF_READY_PREFIX = "handoff-ready/"

DOMAIN_WRITER_AUTH = b"parallax/expert-writer-auth/v1\x00"
DOMAIN_BLOCK_FENCE = b"parallax/block-writer-fence/v1\x00"
FENCE_MODES = frozenset({"revoked", "lease_expired"})
WRITER_AUTH_MAX_BYTES = 4096
WRITER_AUTH_METADATA_KEY = "x-mesh-writer-auth-bin"
HAVE_EPOCH_METADATA_KEY = "x-mesh-have-epoch"
FROM_EPOCH_METADATA_KEY = "x-mesh-from-epoch"


def _require(cond: bool, status: D, msg: str) -> None:
    if not cond:
        raise DynError(status, msg)


def _is_uint(val: Any) -> bool:
    return type(val) is int and 0 <= val < (1 << 64)


def _is_hex64(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def extract_validator_quorum(run_object: Mapping[str, Any]) -> tuple[int, dict[str, bytes]]:
    """Single-point extractor for ``(threshold, {validator_id: pubkey})`` from RunObject.

    Delegates validation strictly to ``mesh.control.open_admission`` (one canonical
    validator definition across admission and ownership).
    """
    _require(isinstance(run_object, Mapping), D.REFUSED_POLICY, "run_object required")
    quorum = run_object.get("validator_quorum")
    if quorum is not None:
        validate_validator_quorum(quorum)
        out: dict[str, bytes] = {}
        for entry in quorum["validators"]:
            pub = bytes(entry["pubkey"])
            try:
                VerifyKey(pub)
            except Exception as exc:  # noqa: BLE001
                raise DynError(D.REFUSED_POLICY, f"invalid validator Ed25519 pubkey: {exc}") from None
            out[str(entry["validator_id"])] = pub
        return int(quorum["threshold"]), out
    oa = run_object.get("open_admission")
    if oa is not None:
        policy = OA.validate_policy(oa, dict(run_object))
        _require(bool(policy["enabled"]), D.REFUSED_POLICY, "open_admission is disabled in RunObject")
        out = {}
        for entry in policy["validators"]:
            pub = bytes(entry["pubkey"])
            try:
                VerifyKey(pub)
            except Exception as exc:  # noqa: BLE001
                raise DynError(D.REFUSED_POLICY, f"invalid validator Ed25519 pubkey: {exc}") from None
            out[str(entry["validator_id"])] = pub
        return int(policy["quorum_threshold"]), out
    raise DynError(D.REFUSED_POLICY, "RunObject has no sealed validator_quorum")


def current_validator_quorum(run_object: Mapping[str, Any]) -> tuple[int, dict[str, bytes]]:
    """``(threshold, {validator_id: pubkey})`` of the validators that sign ownership records NOW.

    Without sealed ``validator_quorum.rotation`` that is the sealed set (``extract_validator_quorum``),
    as before. With it, the newest set of the signed validator chain this process holds: a validator
    that was rotated in signs epochs and fences, one that was rotated out no longer does.
    """
    threshold, validators = extract_validator_quorum(run_object)
    if OA._rotation_sealed(dict(run_object)):
        from mesh.control import validator_set as _vs

        cur_map, cur_threshold = _vs.current_map(run_object)
        return int(cur_threshold), dict(cur_map)
    return threshold, validators


def _judge_validator_quorum(run_object: Mapping[str, Any], check, *, history: bool = False) -> tuple[str, ...]:
    """Who signed an ownership record (an epoch, a block writer fence), and whether that is a quorum.

    ``check(threshold, validators, known)`` returns the signers that are members of ``validators``
    when at least ``threshold`` of them signed and raises ``DynError`` otherwise; a signature by a
    key of ``known`` that is not a member is verified and not counted, any other signer refuses
    the record.

    Without sealed ``validator_quorum.rotation``: asked once about the sealed set (``known`` is that
    set), exactly as before.

    With it: ONLY THE NEWEST SET of the signed validator chain counts, for a record of any age. The
    records of this module carry no time a validator vouches for (an epoch's ``created_unix_ms`` is
    a counter, not a clock), so "an older set may answer for an older record" cannot be judged here:
    it would let a key that was rotated out complete a quorum for ever. Records made before a
    rotation keep counting because every validator adds its signature to every published epoch and
    fence it has not signed (``OwnershipValidatorNode._top_up_signatures``), so a record carries the
    signatures of all validators that were alive, and a validator that is rotated in adds its own.

    ``history=True`` is that validator's question when it adds its signature: did a quorum of ANY
    one set of the chain sign this record, at least one of the signers still a current validator.
    """
    if not OA._rotation_sealed(dict(run_object)):
        threshold, validators = extract_validator_quorum(run_object)
        return tuple(check(threshold, validators, validators))
    from mesh.control import validator_set as _vs

    if history:
        return _vs.judge_quorum(run_object, 0,
                                lambda vset: check(vset.threshold, vset.vmap, _vs.known_keys(run_object)))
    return _vs.judge_current(run_object, lambda cur, known: check(cur.threshold, cur.vmap, known))


def ownership_epochs_policy(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return validated ``RunObject['ownership_epochs']`` mapping if present and enabled, else None.

    If ``ownership_epochs.enabled is True`` but the policy or validator quorum is missing or
    invalid, raises ``DynError`` (fail closed) instead of silently treating the selector as off.
    """
    if not isinstance(run_object, Mapping):
        return None
    oe = run_object.get("ownership_epochs")
    if not isinstance(oe, Mapping) or oe.get("enabled") is not True:
        return None
    S._ownership_epochs_policy_check(dict(run_object))
    extract_validator_quorum(run_object)
    return dict(oe)


def dynamic_ownership_epochs_enabled(run_object: Mapping[str, Any] | None) -> bool:
    """True iff ``RunObject['ownership_epochs']`` is explicitly sealed with ``enabled=True``
    and a valid validator quorum is sealed into ``run_object``.

    Selection is strictly a sealed ``RunObject`` parameter — default OFF even when
    ``open_admission`` or ``validator_quorum`` is sealed — and never a per-process
    environment switch, so relays and trainers cannot disagree on whether dynamic
    ownership epochs are active.
    """
    return ownership_epochs_policy(run_object) is not None


def _validate_epoch_body(body: Any, run_object: Mapping[str, Any]) -> dict[str, Any]:
    _require(type(body) is dict, D.RECORD_REJECTED, "ownership-epoch body must be a map")
    required = {
        "v",
        "run_genesis_id",
        "run_id",
        "lineage_id",
        "epoch",
        "prev_epoch_digest",
        "effective_head_seq",
        "created_unix_ms",
        "blocks",
        "composer_map",
    }
    _require(set(body) == required, D.RECORD_REJECTED, f"ownership-epoch body keys mismatch: {sorted(set(body) ^ required)}")
    _require(type(body["v"]) is int and body["v"] == 1, D.RECORD_REJECTED, "ownership-epoch v must be 1")
    _require(
        body["run_genesis_id"] == run_object.get("run_genesis_id")
        and body["run_id"] == run_object.get("run_id")
        and body["lineage_id"] == run_object.get("lineage_id"),
        D.REFUSED_BINDING,
        "ownership-epoch lineage binding disagrees with RunObject",
    )
    _require(_is_uint(body["epoch"]), D.RECORD_REJECTED, "epoch must be uint")
    _require(_is_uint(body["effective_head_seq"]), D.RECORD_REJECTED, "effective_head_seq must be uint")
    _require(_is_uint(body["created_unix_ms"]) and body["created_unix_ms"] > 0, D.RECORD_REJECTED, "created_unix_ms must be positive uint")
    _require(
        type(body["prev_epoch_digest"]) is bytes and len(body["prev_epoch_digest"]) == 32,
        D.RECORD_REJECTED,
        "prev_epoch_digest must be 32 bytes",
    )
    if body["epoch"] == 0:
        _require(
            body["prev_epoch_digest"] == GENESIS_PREV_EPOCH_DIGEST,
            D.REFUSED_PREDECESSOR,
            "epoch 0 prev_epoch_digest must be zero sentinel",
        )

    geom = run_object.get("geometry")
    _require(isinstance(geom, Mapping) and _is_uint(geom.get("B")) and int(geom["B"]) >= 1, D.REFUSED_BINDING, "RunObject geometry.B invalid")
    n_blocks = int(geom["B"])
    rank_count = int(run_object.get("rank_count", 1))

    # Validate composer_map first so block writer/standby references can be checked.
    cmap_raw = body["composer_map"]
    _require(type(cmap_raw) is list, D.RECORD_REJECTED, "composer_map must be a list")
    composer_map: dict[tuple[str, int], tuple[int, ...]] = {}
    used_composers: set[int] = set()
    prev_ident: tuple[str, int] | None = None
    for row in cmap_raw:
        _require(
            type(row) is dict and set(row) == {"participant_id", "incarnation", "composers"},
            D.RECORD_REJECTED,
            "composer_map entry requires {participant_id, incarnation, composers}",
        )
        pid = row["participant_id"]
        inc = row["incarnation"]
        cs = row["composers"]
        _require(_is_hex64(pid) and _is_uint(inc) and inc >= 1, D.RECORD_REJECTED, "invalid participant in composer_map")
        _require(
            type(cs) is list and len(cs) == rank_count and all(_is_uint(c) for c in cs),
            D.RECORD_REJECTED,
            "composer_map composers length must equal rank_count",
        )
        ident = (pid, inc)
        _require(ident not in composer_map, D.RECORD_REJECTED, "duplicate participant in composer_map")
        if prev_ident is not None:
            _require(ident > prev_ident, D.RECORD_REJECTED, "composer_map must be strictly sorted by (participant_id, incarnation)")
        prev_ident = ident
        for c in cs:
            _require(c not in used_composers, D.RECORD_REJECTED, f"duplicate composer_id {c} in composer_map")
            used_composers.add(c)
        composer_map[ident] = tuple(cs)

    blocks = body["blocks"]
    _require(type(blocks) is list and len(blocks) == n_blocks, D.RECORD_REJECTED, f"blocks must cover exact geometry 0..{n_blocks - 1}")
    block_fields = {
        "block",
        "writer_pid",
        "writer_inc",
        "writer_composer_id",
        "term",
        "state",
        "standbys",
        "handoff_mode",
        "handoff_state_digest",
    }
    for idx, brow in enumerate(blocks):
        _require(type(brow) is dict and set(brow) == block_fields, D.RECORD_REJECTED, "invalid block entry keys")
        _require(type(brow["block"]) is int and brow["block"] == idx, D.RECORD_REJECTED, "blocks must be sorted 0..B-1 without gaps")
        _require(brow["state"] in BLOCK_STATES, D.RECORD_REJECTED, f"invalid block state {brow['state']!r}")
        _require(brow["handoff_mode"] in HANDOFF_MODES, D.RECORD_REJECTED, f"invalid handoff_mode {brow['handoff_mode']!r}")
        _require(_is_uint(brow["term"]) and brow["term"] >= 1, D.RECORD_REJECTED, "block term must be >= 1")
        _require(
            type(brow["handoff_state_digest"]) is bytes and len(brow["handoff_state_digest"]) == 32,
            D.RECORD_REJECTED,
            "handoff_state_digest must be 32 bytes",
        )
        if brow["handoff_mode"] in ("planned", "failover") and brow["state"] == "ACTIVE":
            _require(
                brow["handoff_state_digest"] != ZERO_STATE_DIGEST,
                D.REFUSED_DIGEST,
                f"block {brow['block']} {brow['handoff_mode']} transition forbids all-zero handoff_state_digest",
            )
        if brow["state"] == "ACTIVE":
            wpid, winc, wcid = brow["writer_pid"], brow["writer_inc"], brow["writer_composer_id"]
            _require(_is_hex64(wpid) and _is_uint(winc) and winc >= 1 and _is_uint(wcid), D.RECORD_REJECTED, "invalid ACTIVE writer")
            _require((wpid, winc) in composer_map, D.REFUSED_BINDING, "ACTIVE writer missing from composer_map")
            _require(wcid in composer_map[(wpid, winc)], D.REFUSED_BINDING, "ACTIVE writer_composer_id not in writer's composer allocation")
        else:
            _require(
                brow["writer_pid"] == "" and brow["writer_inc"] == 0 and brow["writer_composer_id"] == 0,
                D.RECORD_REJECTED,
                "FROZEN block must have empty writer",
            )
        standbys = brow["standbys"]
        _require(
            type(standbys) is list and len(standbys) <= MAX_STANDBYS_PER_BLOCK,
            D.RECORD_REJECTED,
            f"standbys must be a list of at most {MAX_STANDBYS_PER_BLOCK}",
        )
        seen_sb: set[tuple[str, int]] = set()
        for sb in standbys:
            _require(
                type(sb) is dict and set(sb) == {"participant_id", "incarnation", "composer_id"},
                D.RECORD_REJECTED,
                "invalid standby entry keys",
            )
            spid, sinc, scid = sb["participant_id"], sb["incarnation"], sb["composer_id"]
            _require(_is_hex64(spid) and _is_uint(sinc) and sinc >= 1 and _is_uint(scid), D.RECORD_REJECTED, "invalid standby identity")
            _require((spid, sinc) != (brow["writer_pid"], brow["writer_inc"]), D.RECORD_REJECTED, "standby cannot duplicate writer")
            _require((spid, sinc) not in seen_sb, D.RECORD_REJECTED, "duplicate standby on block")
            _require((spid, sinc) in composer_map and scid in composer_map[(spid, sinc)], D.REFUSED_BINDING, "standby missing from composer_map")
            seen_sb.add((spid, sinc))
    return body


@dataclass(frozen=True)
class VerifiedOwnershipEpoch:
    """Quorum-authenticated immutable ownership assignment epoch."""

    body: dict[str, Any]
    body_bytes: bytes
    signed_bytes: bytes
    body_digest: bytes
    signers: tuple[str, ...]

    @property
    def epoch(self) -> int:
        return int(self.body["epoch"])

    @property
    def effective_head_seq(self) -> int:
        return int(self.body["effective_head_seq"])

    @property
    def run_id(self) -> str:
        return str(self.body["run_id"])

    @property
    def prev_epoch_digest(self) -> bytes:
        return bytes(self.body["prev_epoch_digest"])

    @property
    def blocks(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.body["blocks"])

    def block_entry(self, block: int) -> dict[str, Any]:
        _require(type(block) is int and 0 <= block < len(self.body["blocks"]), D.REFUSED_BINDING, f"unknown block {block}")
        return self.body["blocks"][block]

    def writer_of(self, block: int) -> tuple[str, int, int] | None:
        row = self.block_entry(block)
        if row["state"] != "ACTIVE":
            return None
        return str(row["writer_pid"]), int(row["writer_inc"]), int(row["writer_composer_id"])

    def term_of(self, block: int) -> int:
        return int(self.block_entry(block)["term"])

    def blocks_written_by(self, pid: str, inc: int) -> tuple[int, ...]:
        return tuple(
            int(b["block"])
            for b in self.body["blocks"]
            if b["state"] == "ACTIVE" and b["writer_pid"] == pid and int(b["writer_inc"]) == int(inc)
        )

    def composer_map_dict(self) -> dict[tuple[str, int], tuple[int, ...]]:
        return {
            (str(row["participant_id"]), int(row["incarnation"])): tuple(int(c) for c in row["composers"])
            for row in self.body["composer_map"]
        }


def sign_ownership_epoch(
    body: Mapping[str, Any],
    validator_signers: Sequence[tuple[str, bytes]],
) -> bytes:
    """Encode ``body`` canonically and attach Ed25519 signatures from ``validator_signers``.

    ``validator_signers`` is a sequence of ``(validator_id, ed25519_seed_32b)``.
    """
    body_bytes = cbor.encode(dict(body))
    msg = envelope.preimage(EPOCH_RECORD_NAME, body_bytes)
    sigs: list[dict[str, Any]] = []
    for validator_id, seed in validator_signers:
        sk = SigningKey(bytes(seed))
        pub = bytes(sk.verify_key)
        sig = sk.sign(msg).signature
        sigs.append({
            "validator_id": str(validator_id),
            "signer_key_id": ids.kid(pub),
            "sig": bytes(sig),
        })
    signed = cbor.encode({"v": 1, "body": body_bytes, "signatures": sigs})
    _require(len(signed) <= EPOCH_MAX_BYTES, D.REFUSED_LIMIT, f"signed ownership-epoch exceeds {EPOCH_MAX_BYTES} bytes")
    return signed


def verify_ownership_epoch(
    signed_bytes: bytes,
    run_object: Mapping[str, Any],
    *,
    previous: VerifiedOwnershipEpoch | None = None,
    current_head_seq: int | None = None,
    history: bool = False,
) -> VerifiedOwnershipEpoch:
    """Verify validator quorum signatures, schema, lineage, and chain continuity fail-closed.

    ``history`` (sealed validator rotation only, see ``_judge_validator_quorum``): a validator's own
    question before it adds its signature to a published epoch; never a reader's."""
    _require(isinstance(signed_bytes, (bytes, bytearray)) and len(signed_bytes) <= EPOCH_MAX_BYTES, D.REFUSED_LIMIT, "signed ownership-epoch size invalid")
    extract_validator_quorum(run_object)                 # a sealed quorum must exist (fail closed)
    try:
        outer = cbor.decode(bytes(signed_bytes), max_size=EPOCH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"ownership-epoch envelope: {exc}") from None
    _require(
        type(outer) is dict and set(outer) == {"v", "body", "signatures"}
        and type(outer["v"]) is int and outer["v"] == 1
        and type(outer["body"]) is bytes
        and type(outer["signatures"]) is list,
        D.RECORD_REJECTED,
        "malformed SignedOwnershipEpoch container",
    )
    body_bytes = outer["body"]
    try:
        body = cbor.decode(body_bytes, max_size=EPOCH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"ownership-epoch body: {exc}") from None
    _validate_epoch_body(body, run_object)

    msg = envelope.preimage(EPOCH_RECORD_NAME, body_bytes)
    def _signers(threshold: int, validators: Mapping[str, bytes], known: Mapping[str, bytes]) -> list[str]:
        valid_signers: list[str] = []
        seen_signers: set[str] = set()
        for srow in outer["signatures"]:
            _require(
                type(srow) is dict and set(srow) == {"validator_id", "signer_key_id", "sig"},
                D.REFUSED_AUTH,
                "malformed validator signature entry",
            )
            vid = srow["validator_id"]
            skid = srow["signer_key_id"]
            sig = srow["sig"]
            _require(type(vid) is str and vid in known, D.REFUSED_AUTH, f"unknown validator {vid!r}")
            _require(vid not in seen_signers, D.REFUSED_AUTH, f"duplicate validator signature from {vid!r}")
            pub = known[vid]
            _require(type(skid) is bytes and skid == ids.kid(pub), D.REFUSED_AUTH, f"signer_key_id mismatch for {vid!r}")
            _require(type(sig) is bytes and len(sig) == 64, D.REFUSED_AUTH, f"invalid sig length for {vid!r}")
            try:
                ed25519.verify(pub, msg, sig)
            except BadSignatureError:
                raise DynError(D.REFUSED_AUTH, f"bad Ed25519 signature from validator {vid!r}") from None
            seen_signers.add(vid)
            if validators.get(vid) == pub:       # (sealed rotation: a validator of another set of the chain is not counted)
                valid_signers.append(vid)
        _require(
            len(valid_signers) >= threshold,
            D.REFUSED_AUTH,
            f"ownership-epoch needs >= {threshold} distinct validator signatures, got {len(valid_signers)}",
        )
        return valid_signers

    valid_signers = list(_judge_validator_quorum(run_object, _signers, history=history))

    body_digest = hashlib.sha256(body_bytes).digest()
    verified = VerifiedOwnershipEpoch(
        body=body,
        body_bytes=body_bytes,
        signed_bytes=bytes(signed_bytes),
        body_digest=body_digest,
        signers=tuple(sorted(valid_signers)),
    )

    if previous is not None:
        _require(verified.epoch == previous.epoch + 1, D.REFUSED_PREDECESSOR, f"epoch must advance by +1 ({previous.epoch} -> {verified.epoch})")
        _require(verified.prev_epoch_digest == previous.body_digest, D.REFUSED_PREDECESSOR, "prev_epoch_digest does not match previous epoch")
        _require(
            verified.effective_head_seq >= previous.effective_head_seq,
            D.REFUSED_PREDECESSOR,
            "effective_head_seq regressed across epochs",
        )
        for old_b, new_b in zip(previous.blocks, verified.blocks):
            old_writer = (old_b["state"], old_b["writer_pid"], int(old_b["writer_inc"]), int(old_b["writer_composer_id"]))
            new_writer = (new_b["state"], new_b["writer_pid"], int(new_b["writer_inc"]), int(new_b["writer_composer_id"]))
            old_term = int(old_b["term"])
            new_term = int(new_b["term"])
            if new_writer != old_writer:
                _require(
                    new_term == old_term + 1,
                    D.REFUSED_TERM,
                    f"block {new_b['block']} writer changed without term +1 ({old_term} -> {new_term})",
                )
                _require(
                    new_b["handoff_mode"] in ("planned", "failover"),
                    D.RECORD_REJECTED,
                    f"block {new_b['block']} writer changed with invalid handoff_mode {new_b['handoff_mode']!r}",
                )
            else:
                _require(
                    new_term == old_term,
                    D.REFUSED_TERM,
                    f"block {new_b['block']} unchanged writer must keep term {old_term}, got {new_term}",
                )
                _require(
                    new_b["handoff_mode"] == "retain",
                    D.RECORD_REJECTED,
                    f"block {new_b['block']} unchanged writer must have handoff_mode='retain'",
                )

    if current_head_seq is not None:
        _require(
            int(current_head_seq) >= verified.effective_head_seq,
            D.REFUSED_STATE,
            f"epoch {verified.epoch} not yet active: head_seq {current_head_seq} < effective_head_seq {verified.effective_head_seq}",
        )
    return verified


def epoch_to_block_assignment(
    verified: VerifiedOwnershipEpoch,
    geometry: BlockGeometry,
    *,
    revision: int,
    extra_composers: Mapping[tuple[str, int], Sequence[int]] | None = None,
    previous: BlockAssignment | None = None,
) -> BlockAssignment:
    """Convert a verified ``OwnershipEpoch`` into a runtime ``BlockAssignment``.

    When ``previous`` is supplied, blocks whose ``(state, holder_pid, holder_inc, term)``
    are unchanged reuse ``previous.own(block)`` verbatim so optional genesis-sealed
    fields (such as ``retained_manifest_cid``) are preserved across ``validate_successor``.
    """
    binding = {
        "run_genesis_id": verified.body["run_genesis_id"],
        "run_id": verified.body["run_id"],
        "lineage_id": verified.body["lineage_id"],
    }
    own_rows: list[dict[str, Any]] = []
    for brow in verified.blocks:
        b = int(brow["block"])
        if brow["state"] == "ACTIVE":
            candidate_row: dict[str, Any] = {
                "v": 1,
                "block": b,
                "holder_pid": str(brow["writer_pid"]),
                "holder_inc": int(brow["writer_inc"]),
                "term": int(brow["term"]),
                "state": "ACTIVE",
                "replicas": [],
            }
        else:
            candidate_row = {
                "v": 1,
                "block": b,
                "holder_pid": "",
                "holder_inc": 0,
                "term": int(brow["term"]),
                "state": "FROZEN",
                "replicas": [],
                "reason": "no-capacity",
            }
        if previous is not None:
            old_row = previous.own(b)
            if (
                old_row.get("state") == candidate_row["state"]
                and old_row.get("holder_pid") == candidate_row["holder_pid"]
                and int(old_row.get("holder_inc", -1)) == candidate_row["holder_inc"]
                and int(old_row.get("term", -1)) == candidate_row["term"]
            ):
                preserved = dict(old_row)
                preserved["replicas"] = list(preserved.get("replicas", ()))
                candidate_row = preserved
        own_rows.append(candidate_row)
    composers = dict(verified.composer_map_dict())
    if extra_composers:
        for ident, cs in extra_composers.items():
            composers.setdefault((str(ident[0]), int(ident[1])), tuple(int(c) for c in cs))
    return BlockAssignment.create(
        binding=binding,
        revision=int(revision),
        geometry=geometry,
        own_rows=own_rows,
        composers=composers,
    )


def _own_row_bytes_for_block(brow: Mapping[str, Any]) -> bytes:
    if brow["state"] == "ACTIVE":
        row = {
            "v": 1,
            "block": int(brow["block"]),
            "holder_pid": str(brow["writer_pid"]),
            "holder_inc": int(brow["writer_inc"]),
            "term": int(brow["term"]),
            "state": "ACTIVE",
            "replicas": [],
        }
    else:
        row = {
            "v": 1,
            "block": int(brow["block"]),
            "holder_pid": "",
            "holder_inc": 0,
            "term": int(brow["term"]),
            "state": "FROZEN",
            "replicas": [],
            "reason": "no-capacity",
        }
    return OWN_ROW.encode(row)


def _store_put(store: Any, key: str, value: bytes) -> int:
    if hasattr(store, "put"):
        return int(store.put(key, value))
    from mesh.control.client import Put

    res = store.txn([], [Put(key, bytes(value))])
    _require(bool(res.succeeded), D.RETRY_UNAVAILABLE, f"etcd put failed for {key}")
    return int(res.revision)


def publish_ownership_epoch(
    store: Any,
    run_object: Mapping[str, Any],
    signed_epoch_bytes: bytes,
    *,
    mirror_own_rows: bool = False,
) -> int:
    """Verify and atomically publish a validator-signed epoch to etcd.

    Writes:
      - ``ownership/0/epoch/<epoch>`` (immutable per-epoch record)
      - ``ownership/0/epoch/latest`` (pointer to latest signed epoch bytes)
      - optionally ``ownership/0/own/<block>`` when ``mirror_own_rows=True`` (off
        by default so the control-plane genesis/planner ``OWN_ROW`` table in signed
        heads is not mutated out-of-band)
    """
    _require(dynamic_ownership_epochs_enabled(run_object), D.REFUSED_POLICY, "dynamic ownership epochs disabled or unconfigured")
    part = S.Partition(str(run_object["run_id"]), "ownership")
    prev_row, _ = store.get(part.key(EPOCH_LATEST_KEY))
    previous: VerifiedOwnershipEpoch | None = None
    if prev_row is not None:
        previous = verify_ownership_epoch(prev_row.value, run_object)
    verified = verify_ownership_epoch(signed_epoch_bytes, run_object, previous=previous)

    epoch_key = part.key(f"{EPOCH_PREFIX}{verified.epoch}")
    latest_key = part.key(EPOCH_LATEST_KEY)
    puts: list[tuple[str, bytes]] = [
        (epoch_key, verified.signed_bytes),
        (latest_key, verified.signed_bytes),
    ]
    if mirror_own_rows:
        for brow in verified.blocks:
            puts.append((part.key(f"own/{int(brow['block'])}"), _own_row_bytes_for_block(brow)))

    # Support both real EtcdControlStore (mesh.control.client) and minimal in-memory test stores.
    from mesh.control.client import Cmp, EtcdControlStore, Put

    if isinstance(store, EtcdControlStore) or hasattr(store, "_post"):
        cmps = [Cmp(epoch_key, "VERSION", "EQUAL", 0)]
        if prev_row is None:
            cmps.append(Cmp(latest_key, "VERSION", "EQUAL", 0))
        else:
            cmps.append(Cmp(latest_key, "VALUE", "EQUAL", prev_row.value))
        ops = [Put(k, v) for k, v in puts]
        res = store.txn(cmps, ops)
        _require(bool(res.succeeded), D.REFUSED_PREDECESSOR, f"concurrent epoch publish conflict at epoch {verified.epoch}")
        return int(res.revision)

    if hasattr(store, "txn"):
        cmps = [("absent", epoch_key)]
        if prev_row is None:
            cmps.append(("absent", latest_key))
        else:
            cmps.append(("value", latest_key, prev_row.value))
        ok, rev = store.txn(cmps, [("put", k, v) for k, v in puts])
        _require(ok, D.REFUSED_PREDECESSOR, f"concurrent epoch publish conflict at epoch {verified.epoch}")
        return int(rev)

    rev = 0
    for k, v in puts:
        rev = _store_put(store, k, v)
    return int(rev)


def read_latest_ownership_epoch(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    previous: VerifiedOwnershipEpoch | None = None,
    current_head_seq: int | None = None,
) -> VerifiedOwnershipEpoch | None:
    """Read and cryptographically verify ``ownership/0/epoch/latest`` from etcd."""
    if not dynamic_ownership_epochs_enabled(run_object):
        return None
    part = S.Partition(str(run_object["run_id"]), "ownership")
    row, _ = store.get(part.key(EPOCH_LATEST_KEY))
    if row is None:
        return None
    # Allow idempotent re-read of the same epoch without failing epoch == prev + 1.
    if previous is not None and row.value == previous.signed_bytes:
        return previous
    return verify_ownership_epoch(
        row.value,
        run_object,
        previous=previous,
        current_head_seq=current_head_seq,
    )


def read_ownership_epoch_by_number(
    store: Any,
    run_object: Mapping[str, Any],
    epoch: int,
) -> VerifiedOwnershipEpoch | None:
    """Read and verify a specific epoch number from etcd."""
    if not dynamic_ownership_epochs_enabled(run_object):
        return None
    part = S.Partition(str(run_object["run_id"]), "ownership")
    row, _ = store.get(part.key(f"{EPOCH_PREFIX}{int(epoch)}"))
    if row is None:
        return None
    return verify_ownership_epoch(row.value, run_object)


def publish_handoff_request(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    target_epoch: int,
    block: int,
    donor_pid: str,
    donor_inc: int,
    donor_composer_id: int,
    target_pid: str,
    target_inc: int,
    target_composer_id: int,
    expires_unix_ms: int | None = None,
) -> int:
    """Publish a planned-handoff export request for ``donor`` to export ``block`` at its next boundary."""
    import time as _time

    part = S.Partition(str(run_object["run_id"]), "ownership")
    exp_ms = int(expires_unix_ms) if expires_unix_ms is not None else int(_time.time() * 1000) + 120_000
    payload = cbor.encode({
        "v": 1,
        "run_id": str(run_object["run_id"]),
        "target_epoch": int(target_epoch),
        "block": int(block),
        "donor_pid": str(donor_pid),
        "donor_inc": int(donor_inc),
        "donor_composer_id": int(donor_composer_id),
        "target_pid": str(target_pid),
        "target_inc": int(target_inc),
        "target_composer_id": int(target_composer_id),
        "expires_unix_ms": exp_ms,
    })
    key = part.key(f"{HANDOFF_REQ_PREFIX}{int(target_epoch)}/{int(block)}")
    return _store_put(store, key, payload)


def delete_handoff_request(store: Any, run_id: str, *, target_epoch: int, block: int) -> None:
    """Best-effort delete a completed or timed-out handoff request."""
    part = S.Partition(str(run_id), "ownership")
    key = part.key(f"{HANDOFF_REQ_PREFIX}{int(target_epoch)}/{int(block)}")
    if hasattr(store, "delete"):
        try:
            store.delete(key)
            return
        except Exception:
            pass
    try:
        from mesh.control.client import Delete

        if hasattr(store, "txn"):
            store.txn([], [Delete(key)])
    except Exception:
        pass


def read_handoff_requests(store: Any, run_id: str, *, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Read all active (non-expired) planned-handoff requests from etcd."""
    import time as _time

    cur_ms = int(now_ms) if now_ms is not None else int(_time.time() * 1000)
    part = S.Partition(str(run_id), "ownership")
    rows, _ = store.range_prefix(part.key(HANDOFF_REQ_PREFIX))
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            decoded = cbor.decode(row.value)
            if isinstance(decoded, dict) and decoded.get("v") == 1:
                exp = decoded.get("expires_unix_ms")
                if exp is not None and int(exp) > 0 and cur_ms > int(exp):
                    continue
                out.append(decoded)
        except Exception:
            continue
    return out


def publish_handoff_ready(
    store: Any,
    run_id: str,
    *,
    target_epoch: int,
    block: int,
    donor_composer_id: int,
    donor_term: int,
    state_digest: bytes,
    nbytes: int,
    step: int,
    donor_pid: str = "",
    donor_inc: int = 0,
) -> int:
    """Record a donor's exported handoff bundle digest in etcd."""
    part = S.Partition(str(run_id), "ownership")
    doc: dict[str, Any] = {
        "v": 1,
        "run_id": str(run_id),
        "target_epoch": int(target_epoch),
        "block": int(block),
        "donor_composer_id": int(donor_composer_id),
        "donor_term": int(donor_term),
        "state_digest": bytes(state_digest),
        "nbytes": int(nbytes),
        "step": int(step),
    }
    if donor_pid:
        doc["donor_pid"] = str(donor_pid)
        doc["donor_inc"] = int(donor_inc)
    payload = cbor.encode(doc)
    key = part.key(f"{HANDOFF_READY_PREFIX}{int(target_epoch)}/{int(block)}")
    return _store_put(store, key, payload)


def read_handoff_ready(store: Any, run_id: str, *, target_epoch: int, block: int) -> dict[str, Any] | None:
    """Read a donor's handoff-ready receipt for ``(target_epoch, block)`` if present."""
    part = S.Partition(str(run_id), "ownership")
    row, _ = store.get(part.key(f"{HANDOFF_READY_PREFIX}{int(target_epoch)}/{int(block)}"))
    if row is None:
        return None
    decoded = cbor.decode(row.value)
    return decoded if isinstance(decoded, dict) and decoded.get("v") == 1 else None


# ---------------------------------------------------------------------------
# Signed writer identity & epoch proof for EVL/keyframe/handoff puts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedWriterAuth:
    run_id: str
    participant_id: str
    incarnation: int
    composer_id: int
    epoch: int
    node_pubkey: bytes
    payload_sha256: bytes
    channel: str
    signed_at_ms: int


def sign_writer_publish_auth(
    *,
    node_seed: bytes,
    run_id: str,
    participant_id: str,
    incarnation: int,
    composer_id: int,
    epoch: int,
    payload: bytes,
    channel: str = "evl-state",
    signed_at_ms: int | None = None,
) -> bytes:
    """Sign an Ed25519 writer-identity + epoch + payload-digest proof."""
    import time as _time

    _require(isinstance(node_seed, (bytes, bytearray)) and len(node_seed) == 32, D.REFUSED_AUTH, "node_seed must be 32 bytes")
    sk = SigningKey(bytes(node_seed))
    pub = bytes(sk.verify_key)
    _require(_is_hex64(participant_id) and ids.participant_id(pub) == participant_id, D.REFUSED_BINDING, "participant_id disagrees with node_seed")
    ts = int(signed_at_ms) if signed_at_ms is not None else int(_time.time() * 1000)
    body = {
        "v": 1,
        "run_id": str(run_id),
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "composer_id": int(composer_id),
        "epoch": int(epoch),
        "payload_sha256": hashlib.sha256(bytes(payload)).digest(),
        "channel": str(channel),
        "signed_at_ms": int(ts),
    }
    body_bytes = cbor.encode(body)
    sig = sk.sign(DOMAIN_WRITER_AUTH + body_bytes).signature
    raw = cbor.encode({"v": 1, "body": body_bytes, "node_pubkey": pub, "sig": bytes(sig)})
    _require(len(raw) <= WRITER_AUTH_MAX_BYTES, D.REFUSED_LIMIT, "writer auth exceeds max bytes")
    return raw


def verify_writer_publish_auth(
    raw: bytes,
    *,
    run_id: str,
    payload: bytes | None,
    expected_composer_id: int | None = None,
    expected_channel: str | None = None,
) -> VerifiedWriterAuth:
    """Cryptographically verify a writer publish auth envelope fail-closed.

    ``payload`` None: the statement alone (signature, identity, run, composer, channel), for a
    relay that checks the writer on a stream's first frame, before it reads the body.  The digest
    the statement names is returned unchecked; the caller verifies again with the payload."""
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= WRITER_AUTH_MAX_BYTES, D.REFUSED_AUTH, "missing or oversized writer auth")
    try:
        outer = cbor.decode(bytes(raw), max_size=WRITER_AUTH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(D.REFUSED_AUTH, f"malformed writer auth CBOR: {exc}") from None
    _require(
        type(outer) is dict
        and set(outer) == {"v", "body", "node_pubkey", "sig"}
        and type(outer["v"]) is int and outer["v"] == 1
        and type(outer["body"]) is bytes
        and type(outer["node_pubkey"]) is bytes and len(outer["node_pubkey"]) == 32
        and type(outer["sig"]) is bytes and len(outer["sig"]) == 64,
        D.REFUSED_AUTH,
        "malformed writer auth envelope",
    )
    body_bytes = outer["body"]
    pub = outer["node_pubkey"]
    sig = outer["sig"]
    try:
        ed25519.verify(pub, DOMAIN_WRITER_AUTH + body_bytes, sig)
    except BadSignatureError:
        raise DynError(D.REFUSED_AUTH, "bad Ed25519 signature on writer publish auth") from None
    try:
        body = cbor.decode(body_bytes, max_size=WRITER_AUTH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(D.REFUSED_AUTH, f"malformed writer auth body: {exc}") from None
    expected_keys = {
        "v", "run_id", "participant_id", "incarnation",
        "composer_id", "epoch", "payload_sha256", "channel", "signed_at_ms",
    }
    _require(type(body) is dict and set(body) == expected_keys, D.REFUSED_AUTH, "writer auth body fields mismatch")
    _require(type(body["v"]) is int and body["v"] == 1, D.REFUSED_AUTH, "writer auth v must be 1")
    _require(body["run_id"] == str(run_id), D.REFUSED_BINDING, "writer auth run_id mismatch")
    pid = body["participant_id"]
    _require(_is_hex64(pid) and ids.participant_id(pub) == pid, D.REFUSED_AUTH, "writer auth participant_id/pubkey mismatch")
    inc = body["incarnation"]
    cid = body["composer_id"]
    ep = body["epoch"]
    _require(_is_uint(inc) and inc >= 1, D.REFUSED_AUTH, "invalid writer auth incarnation")
    _require(_is_uint(cid), D.REFUSED_AUTH, "invalid writer auth composer_id")
    _require(_is_uint(ep), D.REFUSED_AUTH, "invalid writer auth epoch")
    if expected_composer_id is not None:
        _require(int(cid) == int(expected_composer_id), D.REFUSED_AUTH, "writer auth composer_id mismatch")
    if expected_channel is not None:
        _require(body["channel"] == str(expected_channel), D.REFUSED_BINDING, "writer auth channel mismatch")
    _require(type(body["payload_sha256"]) is bytes and len(body["payload_sha256"]) == 32, D.REFUSED_DIGEST,
             "writer auth payload digest malformed")
    expected_digest = body["payload_sha256"] if payload is None else hashlib.sha256(bytes(payload)).digest()
    _require(
        type(body["payload_sha256"]) is bytes and body["payload_sha256"] == expected_digest,
        D.REFUSED_DIGEST,
        "writer auth payload digest mismatch",
    )
    _require(_is_uint(body["signed_at_ms"]) and body["signed_at_ms"] > 0, D.REFUSED_AUTH, "invalid writer auth signed_at_ms")
    return VerifiedWriterAuth(
        run_id=str(body["run_id"]),
        participant_id=str(pid),
        incarnation=int(inc),
        composer_id=int(cid),
        epoch=int(ep),
        node_pubkey=bytes(pub),
        payload_sha256=bytes(expected_digest),
        channel=str(body["channel"]),
        signed_at_ms=int(body["signed_at_ms"]),
    )


# ---------------------------------------------------------------------------
# Validator-signed block-writer fence records (old writer revocation / expiry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedBlockFence:
    run_id: str
    lineage_id: str
    block: int
    fenced_term: int
    fenced_pid: str
    fenced_inc: int
    fence_mode: str
    reason: str
    epoch: int
    lease_expired_at_ms: int
    signers: tuple[str, ...]
    signed_bytes: bytes


def sign_block_writer_fence(
    *,
    run_object: Mapping[str, Any],
    block: int,
    fenced_term: int,
    fenced_pid: str,
    fenced_inc: int,
    fence_mode: str,
    reason: str,
    epoch: int,
    lease_expired_at_ms: int,
    validator_signers: Sequence[tuple[str, bytes]],
) -> bytes:
    """Create a validator-quorum-signed block write-role fence record."""
    _require(fence_mode in FENCE_MODES, D.RECORD_REJECTED, f"invalid fence_mode {fence_mode!r}")
    _require(_is_uint(block) and _is_uint(fenced_term) and fenced_term >= 1, D.RECORD_REJECTED, "invalid block/term")
    _require(_is_hex64(fenced_pid) and _is_uint(fenced_inc) and fenced_inc >= 1, D.RECORD_REJECTED, "invalid fenced writer identity")
    _require(_is_uint(epoch) and _is_uint(lease_expired_at_ms), D.RECORD_REJECTED, "invalid fence epoch/timestamp")
    _require(isinstance(reason, str) and 1 <= len(reason) <= 256, D.RECORD_REJECTED, "invalid fence reason")
    body = {
        "v": 1,
        "run_genesis_id": str(run_object["run_genesis_id"]),
        "run_id": str(run_object["run_id"]),
        "lineage_id": str(run_object["lineage_id"]),
        "block": int(block),
        "fenced_term": int(fenced_term),
        "fenced_pid": str(fenced_pid),
        "fenced_inc": int(fenced_inc),
        "fence_mode": str(fence_mode),
        "reason": str(reason),
        "epoch": int(epoch),
        "lease_expired_at_ms": int(lease_expired_at_ms),
    }
    body_bytes = cbor.encode(body)
    msg = DOMAIN_BLOCK_FENCE + body_bytes
    sigs: list[dict[str, Any]] = []
    for validator_id, seed in sorted(validator_signers, key=lambda kv: kv[0]):
        sk = SigningKey(bytes(seed))
        pub = bytes(sk.verify_key)
        sigs.append({
            "validator_id": str(validator_id),
            "signer_key_id": ids.kid(pub),
            "sig": bytes(sk.sign(msg).signature),
        })
    return cbor.encode({"v": 1, "body": body_bytes, "signatures": sigs})


def verify_block_writer_fence(
    signed_bytes: bytes,
    run_object: Mapping[str, Any],
    *,
    expected_block: int | None = None,
    expected_term: int | None = None,
    history: bool = False,
) -> VerifiedBlockFence:
    """Verify a validator-quorum-signed block writer fence record fail-closed (``history``: as for
    ``verify_ownership_epoch``)."""
    extract_validator_quorum(run_object)                 # a sealed quorum must exist (fail closed)
    _require(isinstance(signed_bytes, (bytes, bytearray)) and 0 < len(signed_bytes) <= EPOCH_MAX_BYTES, D.REFUSED_AUTH, "invalid fence size")
    try:
        outer = cbor.decode(bytes(signed_bytes), max_size=EPOCH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(D.RECORD_REJECTED, f"fence envelope: {exc}") from None
    _require(
        type(outer) is dict
        and set(outer) == {"v", "body", "signatures"}
        and type(outer["v"]) is int and outer["v"] == 1
        and type(outer["body"]) is bytes
        and type(outer["signatures"]) is list,
        D.RECORD_REJECTED,
        "malformed block fence envelope",
    )
    body_bytes = outer["body"]
    msg = DOMAIN_BLOCK_FENCE + body_bytes
    def _signers(threshold: int, validators: Mapping[str, bytes], known: Mapping[str, bytes]) -> list[str]:
        valid_signers: list[str] = []
        seen: set[str] = set()
        for srow in outer["signatures"]:
            _require(type(srow) is dict and set(srow) == {"validator_id", "signer_key_id", "sig"}, D.REFUSED_AUTH, "malformed fence sig")
            vid, skid, sig = srow["validator_id"], srow["signer_key_id"], srow["sig"]
            _require(type(vid) is str and vid in known and vid not in seen, D.REFUSED_AUTH, f"invalid fence signer {vid!r}")
            pub = known[vid]
            _require(type(skid) is bytes and skid == ids.kid(pub) and type(sig) is bytes and len(sig) == 64, D.REFUSED_AUTH, "fence sig mismatch")
            try:
                ed25519.verify(pub, msg, sig)
            except BadSignatureError:
                raise DynError(D.REFUSED_AUTH, f"bad fence signature from {vid!r}") from None
            seen.add(vid)
            if validators.get(vid) == pub:       # (sealed rotation: a validator of another set of the chain is not counted)
                valid_signers.append(vid)
        _require(len(valid_signers) >= threshold, D.REFUSED_AUTH, "block fence quorum not met")
        return valid_signers

    valid_signers = list(_judge_validator_quorum(run_object, _signers, history=history))
    try:
        body = cbor.decode(body_bytes, max_size=EPOCH_MAX_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(D.RECORD_REJECTED, f"fence body: {exc}") from None
    req_keys = {
        "v", "run_genesis_id", "run_id", "lineage_id", "block", "fenced_term",
        "fenced_pid", "fenced_inc", "fence_mode", "reason", "epoch", "lease_expired_at_ms",
    }
    _require(type(body) is dict and set(body) == req_keys and body["v"] == 1, D.RECORD_REJECTED, "invalid fence body")
    _require(
        body["run_genesis_id"] == run_object.get("run_genesis_id")
        and body["run_id"] == run_object.get("run_id")
        and body["lineage_id"] == run_object.get("lineage_id"),
        D.REFUSED_BINDING,
        "block fence lineage mismatch",
    )
    _require(body["fence_mode"] in FENCE_MODES, D.RECORD_REJECTED, "invalid fence_mode")
    _require(_is_uint(body["block"]) and _is_uint(body["fenced_term"]) and body["fenced_term"] >= 1, D.RECORD_REJECTED, "invalid block/term")
    _require(_is_hex64(body["fenced_pid"]) and _is_uint(body["fenced_inc"]) and body["fenced_inc"] >= 1, D.RECORD_REJECTED, "invalid fenced writer")
    if expected_block is not None:
        _require(int(body["block"]) == int(expected_block), D.REFUSED_BINDING, "fence block mismatch")
    if expected_term is not None:
        _require(int(body["fenced_term"]) == int(expected_term), D.REFUSED_BINDING, "fence term mismatch")
    return VerifiedBlockFence(
        run_id=str(body["run_id"]),
        lineage_id=str(body["lineage_id"]),
        block=int(body["block"]),
        fenced_term=int(body["fenced_term"]),
        fenced_pid=str(body["fenced_pid"]),
        fenced_inc=int(body["fenced_inc"]),
        fence_mode=str(body["fence_mode"]),
        reason=str(body["reason"]),
        epoch=int(body["epoch"]),
        lease_expired_at_ms=int(body["lease_expired_at_ms"]),
        signers=tuple(sorted(valid_signers)),
        signed_bytes=bytes(signed_bytes),
    )


def publish_block_writer_fence(
    store: Any,
    run_object: Mapping[str, Any],
    signed_fence_bytes: bytes,
) -> int:
    """Verify and durably store a validator-signed block writer fence record."""
    verified = verify_block_writer_fence(signed_fence_bytes, run_object)
    part = S.Partition(str(run_object["run_id"]), "ownership")
    key = part.key(f"{FENCE_PREFIX}{verified.block}/{verified.fenced_term}")
    return _store_put(store, key, verified.signed_bytes)


def read_block_writer_fence(
    store: Any,
    run_object: Mapping[str, Any],
    block: int,
    term: int,
    *,
    revision: int | None = None,
) -> VerifiedBlockFence | None:
    """Read and verify ``ownership/0/fence/<block>/<term>`` at ``revision``.

    Fails closed if corrupt bytes are stored at the fence key.
    """
    part = S.Partition(str(run_object["run_id"]), "ownership")
    key = part.key(f"{FENCE_PREFIX}{int(block)}/{int(term)}")
    if revision is not None:
        try:
            row, _ = store.get(key, revision=revision)
        except TypeError:
            row, _ = store.get(key)
    else:
        row, _ = store.get(key)
    if row is None:
        return None
    return verify_block_writer_fence(
        row.value,
        run_object,
        expected_block=int(block),
        expected_term=int(term),
    )


# ---------------------------------------------------------------------------
# Full-chain verification (with authenticated incremental checkpoints) and
# effective_head_seq resolution
# ---------------------------------------------------------------------------

import threading as _threading

_EPOCH_CHAIN_CKPT_LOCK = _threading.Lock()
_EPOCH_CHAIN_CHECKPOINTS: dict[tuple[int, str, str, str], tuple[int, list[VerifiedOwnershipEpoch]]] = {}
_MAX_EPOCH_CHECKPOINTS = 64


def clear_epoch_chain_checkpoints() -> None:
    """Clear process-local verified epoch chain checkpoints (for tests / store resets)."""
    with _EPOCH_CHAIN_CKPT_LOCK:
        _EPOCH_CHAIN_CHECKPOINTS.clear()


def _epoch_ckpt_key(store: Any, run_object: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return (
        id(store),
        str(run_object.get("run_genesis_id", "")),
        str(run_object.get("run_id", "")),
        str(run_object.get("lineage_id", "")),
    )


def read_verified_epoch_chain(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    previous: VerifiedOwnershipEpoch | None = None,
    revision: int | None = None,
    use_checkpoint: bool = True,
) -> tuple[list[VerifiedOwnershipEpoch], int]:
    """Read and cryptographically verify every epoch from ``previous.epoch + 1`` (or 0) to ``latest``.

    Pinned to a single control-store revision so concurrent publishes never tear the chain.
    When ``previous is None`` and ``use_checkpoint=True``, uses an authenticated in-memory
    checkpoint of the already-verified prefix so steady-state ticks make O(1) store reads
    (only ``epoch/latest``) and incremental advances verify only the new epochs chained
    from the checkpoint's body digest. Rollback or fork is detected and refused immediately.
    """
    if not dynamic_ownership_epochs_enabled(run_object):
        return [], 0
    part = S.Partition(str(run_object["run_id"]), "ownership")
    latest_key = part.key(EPOCH_LATEST_KEY)
    if revision is not None:
        try:
            latest_row, store_rev = store.get(latest_key, revision=revision)
        except TypeError:
            latest_row, store_rev = store.get(latest_key)
    else:
        latest_row, store_rev = store.get(latest_key)
    if latest_row is None:
        return [], int(store_rev)

    if previous is not None and latest_row.value == previous.signed_bytes:
        return [], int(store_rev)

    ckpt_key = _epoch_ckpt_key(store, run_object)
    cached_chain: list[VerifiedOwnershipEpoch] | None = None
    if previous is None and use_checkpoint:
        with _EPOCH_CHAIN_CKPT_LOCK:
            entry = _EPOCH_CHAIN_CHECKPOINTS.get(ckpt_key)
            if entry is not None:
                cached_rev, c_list = entry
                if c_list and int(store_rev) >= int(cached_rev):
                    # Fast O(1) steady-state hit: exact signed bytes match cached tip.
                    if latest_row.value == c_list[-1].signed_bytes:
                        return list(c_list), int(store_rev)
                    cached_chain = list(c_list)

    # First verify the latest record standalone to learn its epoch number.
    latest_ep = verify_ownership_epoch(latest_row.value, run_object)
    if cached_chain is not None:
        tip = cached_chain[-1]
        _require(
            latest_ep.epoch >= tip.epoch,
            D.REFUSED_PREDECESSOR,
            f"ownership epoch regressed ({tip.epoch} -> {latest_ep.epoch})",
        )
        if latest_ep.epoch == tip.epoch:
            _require(
                latest_ep.body_digest == tip.body_digest,
                D.PAYLOAD_FORK,
                f"conflicting ownership epoch at number {latest_ep.epoch}",
            )
            return list(cached_chain), int(store_rev)
        # Incremental advance: verify ONLY epochs tip.epoch+1 .. latest_ep.epoch chained from tip!
        delta: list[VerifiedOwnershipEpoch] = []
        prev_ep = tip
        for e_num in range(int(tip.epoch) + 1, int(latest_ep.epoch) + 1):
            key = part.key(f"{EPOCH_PREFIX}{e_num}")
            try:
                row, _ = store.get(key, revision=int(store_rev))
            except TypeError:
                row, _ = store.get(key)
            _require(row is not None, D.REFUSED_PREDECESSOR, f"missing ownership epoch link {e_num} in chain")
            verified = verify_ownership_epoch(row.value, run_object, previous=prev_ep)
            _require(verified.epoch == e_num, D.REFUSED_PREDECESSOR, f"epoch key {e_num} holds epoch {verified.epoch}")
            delta.append(verified)
            prev_ep = verified
        _require(
            delta and delta[-1].body_digest == latest_ep.body_digest,
            D.PAYLOAD_FORK,
            "epoch/latest disagrees with epoch/<N>",
        )
        full_chain = cached_chain + delta
        with _EPOCH_CHAIN_CKPT_LOCK:
            _EPOCH_CHAIN_CHECKPOINTS[ckpt_key] = (int(store_rev), list(full_chain))
        return full_chain, int(store_rev)

    start_epoch = 0 if previous is None else int(previous.epoch) + 1
    _require(
        latest_ep.epoch >= (0 if previous is None else int(previous.epoch)),
        D.REFUSED_PREDECESSOR,
        f"ownership epoch regressed ({previous.epoch if previous else -1} -> {latest_ep.epoch})",
    )
    if previous is not None and latest_ep.epoch == previous.epoch:
        _require(
            latest_ep.body_digest == previous.body_digest,
            D.PAYLOAD_FORK,
            f"conflicting ownership epoch at number {latest_ep.epoch}",
        )
        return [], int(store_rev)

    chain: list[VerifiedOwnershipEpoch] = []
    prev_ep = previous
    for e_num in range(start_epoch, int(latest_ep.epoch) + 1):
        key = part.key(f"{EPOCH_PREFIX}{e_num}")
        try:
            row, _ = store.get(key, revision=int(store_rev))
        except TypeError:
            row, _ = store.get(key)
        _require(row is not None, D.REFUSED_PREDECESSOR, f"missing ownership epoch link {e_num} in chain")
        verified = verify_ownership_epoch(row.value, run_object, previous=prev_ep)
        _require(verified.epoch == e_num, D.REFUSED_PREDECESSOR, f"epoch key {e_num} holds epoch {verified.epoch}")
        chain.append(verified)
        prev_ep = verified

    # Final consistency check: latest pointer must match the final link in epoch/<N>.
    _require(
        chain and chain[-1].body_digest == latest_ep.body_digest,
        D.PAYLOAD_FORK,
        "epoch/latest disagrees with epoch/<N>",
    )
    if previous is None and use_checkpoint and chain:
        with _EPOCH_CHAIN_CKPT_LOCK:
            if len(_EPOCH_CHAIN_CHECKPOINTS) >= _MAX_EPOCH_CHECKPOINTS and ckpt_key not in _EPOCH_CHAIN_CHECKPOINTS:
                _EPOCH_CHAIN_CHECKPOINTS.pop(next(iter(_EPOCH_CHAIN_CHECKPOINTS)))
            _EPOCH_CHAIN_CHECKPOINTS[ckpt_key] = (int(store_rev), list(chain))
    return chain, int(store_rev)


def resolve_effective_epoch(
    chain: Sequence[VerifiedOwnershipEpoch],
    head_seq: int,
) -> VerifiedOwnershipEpoch | None:
    """Return the highest epoch in ``chain`` whose ``effective_head_seq <= head_seq``."""
    active: VerifiedOwnershipEpoch | None = None
    h = int(head_seq)
    for ep in chain:
        if ep.effective_head_seq <= h:
            active = ep
        else:
            break
    return active


def read_live_own_rows(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    revision: int | None = None,
    head_seq: int | None = None,
) -> tuple[list[dict[str, Any]], VerifiedOwnershipEpoch, int] | None:
    """Read verified ``OWN_ROW``-compatible block ownership rows from the active ownership epoch.

    Returns ``(own_rows, active_epoch, store_rev)`` when ownership epochs are sealed and
    at least one epoch is published; returns ``None`` when ownership epochs are not sealed
    in ``run_object`` (or no epoch has been published yet).
    """
    if not dynamic_ownership_epochs_enabled(run_object):
        return None
    chain, store_rev = read_verified_epoch_chain(store, run_object, revision=revision)
    if not chain:
        return None
    ep = resolve_effective_epoch(chain, head_seq) if head_seq is not None else chain[-1]
    if ep is None:
        return None
    own_rows: list[dict[str, Any]] = []
    for brow in ep.blocks:
        if brow["state"] == "ACTIVE":
            own_rows.append({
                "v": 1,
                "block": int(brow["block"]),
                "holder_pid": str(brow["writer_pid"]),
                "holder_inc": int(brow["writer_inc"]),
                "term": int(brow["term"]),
                "state": "ACTIVE",
                "replicas": [],
            })
        else:
            own_rows.append({
                "v": 1,
                "block": int(brow["block"]),
                "holder_pid": "",
                "holder_inc": 0,
                "term": int(brow["term"]),
                "state": "FROZEN",
                "replicas": [],
                "reason": "no-capacity",
            })
    return own_rows, ep, int(store_rev)


def read_live_owner_blocks(
    store: Any,
    run_object: Mapping[str, Any],
    participant_id: str,
    incarnation: int,
    *,
    revision: int | None = None,
    head_seq: int | None = None,
) -> tuple[int, ...] | None:
    """Return active blocks owned by ``(participant_id, incarnation)`` from the verified epoch."""
    res = read_live_own_rows(store, run_object, revision=revision, head_seq=head_seq)
    if res is None:
        return None
    _rows, ep, _rev = res
    return ep.blocks_written_by(str(participant_id), int(incarnation))
