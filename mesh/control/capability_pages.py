"""Paged, Merkle-proven, validator-signed per-subject capability rows.

Removes the 1 MiB ``S.BULK_BYTES`` cap on ``capability_limits`` v4 ``subjects``
so 1,000+ participants at 200+ incarnations each live in independent, small,
validator-quorum-signed pages under ``members/0/cap-page/<pid>/<page_index>``.
Old sealed v4 tables keep working unchanged.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

DEFAULT_PAGE_SIZE = 64
MAX_PAGE_SIZE = 256

_LEAF_DOMAIN = b"mesh.cap_row.leaf.v1\x00"
_NODE_DOMAIN = b"mesh.cap_row.node.v1\x00"


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


def non_owner_class_row(table: dict[str, Any], capacity_class: str) -> dict[str, Any]:
    """Derive a validated non-owner class row from the signed class table."""
    _require(
        capacity_class in S.PRODUCTION_CLASSES and capacity_class in table.get("classes", {}),
        D.REFUSED_ROLE,
        f"unknown capacity_class {capacity_class!r}",
    )
    row = dict(table["classes"][capacity_class])
    row["owner_eligible"] = False
    row["block_cap_1x"] = 0
    row["block_cap_2x"] = 0
    S._validate_capability_class(capacity_class, row, 3)
    return row


def validate_subject_class_row(
    table: dict[str, Any],
    capacity_class: str,
    class_row: dict[str, Any],
    *,
    allow_owner: bool = False,
) -> dict[str, Any]:
    _require(
        capacity_class in S.PRODUCTION_CLASSES and capacity_class in table.get("classes", {}),
        D.REFUSED_ROLE,
        f"unknown capacity_class {capacity_class!r}",
    )
    S._validate_capability_class(capacity_class, class_row, 3)
    common = table["classes"][capacity_class]
    shared = ("microbatch_tokens", "accumulation", "min_tokens_per_s", "min_vram_bytes")
    if capacity_class == "spark-gb10-128":
        shared += ("execution_recipe_id",)
    _require(
        all(class_row[k] == common[k] for k in shared),
        D.REFUSED_POLICY,
        "paged subject row must retain signed class recipe and floors",
    )
    _require(
        all(class_row[k] <= common[k] for k in ("grant_token_cap", "block_cap_1x", "block_cap_2x")),
        D.REFUSED_CAPACITY,
        "paged subject row may not exceed signed class bounds",
    )
    if not allow_owner:
        _require(
            class_row["owner_eligible"] is False
            and class_row["block_cap_1x"] == 0
            and class_row["block_cap_2x"] == 0,
            D.REFUSED_CAPACITY,
            "open-admitted non-owner paged row must not claim owner eligibility",
        )
    return class_row


def leaf_hash(participant_id: str, capacity_class: str, incarnation: int, class_row: dict[str, Any]) -> bytes:
    encoded = cbor.encode(
        {
            "participant_id": participant_id,
            "capacity_class": capacity_class,
            "incarnation": int(incarnation),
            "class_row": class_row,
        }
    )
    return hashlib.sha256(_LEAF_DOMAIN + encoded).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_DOMAIN + left + right).digest()


def compute_merkle_root(leaves: list[bytes]) -> bytes:
    _require(bool(leaves), D.REFUSED_BINDING, "empty Merkle leaf set")
    level = list(leaves)
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_node_hash(left, right))
        level = nxt
    return level[0]


def build_merkle_proof(leaves: list[bytes], index: int) -> list[tuple[int, bytes]]:
    _require(0 <= index < len(leaves), D.REFUSED_BINDING, "Merkle index out of bounds")
    proof: list[tuple[int, bytes]] = []
    level = list(leaves)
    idx = index
    while len(level) > 1:
        if idx % 2 == 0:
            sib = level[idx + 1] if idx + 1 < len(level) else level[idx]
            proof.append((1, sib))  # sibling is on the right
        else:
            sib = level[idx - 1]
            proof.append((0, sib))  # sibling is on the left
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_node_hash(left, right))
        level = nxt
        idx //= 2
    return proof


def verify_merkle_proof(leaf: bytes, proof: list[tuple[int, bytes]], expected_root: bytes) -> bool:
    cur = leaf
    for side, sib in proof:
        if side == 1:
            cur = _node_hash(cur, sib)
        elif side == 0:
            cur = _node_hash(sib, cur)
        else:
            return False
    return cur == expected_root


def page_index_for(incarnation: int, *, page_size: int = DEFAULT_PAGE_SIZE) -> int:
    _require(type(incarnation) is int and incarnation >= 1, D.REFUSED_CAPACITY, "incarnation must be >= 1")
    _require(type(page_size) is int and 1 <= page_size <= MAX_PAGE_SIZE, D.REFUSED_POLICY, "invalid page_size")
    return (incarnation - 1) // page_size


def _materialize_row(base_row: dict[str, Any], overrides: dict[int, dict[str, Any]], inc: int) -> dict[str, Any]:
    ov = overrides.get(inc)
    if not ov:
        return dict(base_row)
    merged = dict(base_row)
    merged.update(ov)
    return merged


def build_subject_page_payloads(
    *,
    run_object: dict[str, Any],
    table: dict[str, Any],
    participant_id: str,
    capacity_class: str,
    base_class_row: dict[str, Any],
    incarnation_min: int,
    incarnation_max: int,
    admitted_at_ms: int,
    expires_at_ms: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    overrides: Mapping[int, dict[str, Any]] | None = None,
    allow_owner: bool = False,
) -> list[tuple[int, dict[str, Any]]]:
    """Build unsigned canonical Merkle-rooted capability page payloads for distributed validator signing."""
    _require(ids.is_hex64(participant_id), D.REFUSED_BINDING, "invalid participant_id")
    _require(
        type(incarnation_min) is int and type(incarnation_max) is int and 1 <= incarnation_min <= incarnation_max,
        D.REFUSED_CAPACITY,
        "invalid incarnation range",
    )
    _require(type(page_size) is int and 1 <= page_size <= MAX_PAGE_SIZE, D.REFUSED_POLICY, "invalid page_size")
    validate_subject_class_row(table, capacity_class, base_class_row, allow_owner=allow_owner)
    ov_all: dict[int, dict[str, Any]] = {int(k): dict(v) for k, v in (overrides or {}).items()}
    for inc, ov in ov_all.items():
        validate_subject_class_row(table, capacity_class, _materialize_row(base_class_row, {inc: ov}, inc), allow_owner=allow_owner)

    binding = S.binding_of(run_object)
    first_page = page_index_for(incarnation_min, page_size=page_size)
    last_page = page_index_for(incarnation_max, page_size=page_size)
    out: list[tuple[int, dict[str, Any]]] = []
    for p_idx in range(first_page, last_page + 1):
        p_lo = max(incarnation_min, p_idx * page_size + 1)
        p_hi = min(incarnation_max, (p_idx + 1) * page_size)
        p_overrides: list[dict[str, Any]] = []
        leaves: list[bytes] = []
        for inc in range(p_lo, p_hi + 1):
            row = _materialize_row(base_class_row, ov_all, inc)
            if inc in ov_all:
                p_overrides.append({"incarnation": inc, "fields": ov_all[inc]})
            leaves.append(leaf_hash(participant_id, capacity_class, inc, row))
        root = compute_merkle_root(leaves)
        payload = {
            "v": 1,
            "binding": binding,
            "participant_id": str(participant_id),
            "capacity_class": str(capacity_class),
            "page_index": int(p_idx),
            "page_size": int(page_size),
            "incarnation_min": int(p_lo),
            "incarnation_max": int(p_hi),
            "admitted_at_ms": int(admitted_at_ms),
            "expires_at_ms": int(expires_at_ms),
            "base_class_row": dict(base_class_row),
            "overrides": p_overrides,
            "merkle_root": root,
        }
        out.append((p_idx, payload))
    return out


def build_subject_pages(
    *,
    run_object: dict[str, Any],
    table: dict[str, Any],
    participant_id: str,
    capacity_class: str,
    base_class_row: dict[str, Any],
    incarnation_min: int,
    incarnation_max: int,
    admitted_at_ms: int,
    expires_at_ms: int,
    validator_seeds: Mapping[str, bytes],
    page_size: int = DEFAULT_PAGE_SIZE,
    overrides: Mapping[int, dict[str, Any]] | None = None,
    allow_owner: bool = False,
) -> list[tuple[int, bytes]]:
    """Build validator-quorum-signed, Merkle-rooted capability pages for a subject's incarnation range."""
    payloads = build_subject_page_payloads(
        run_object=run_object,
        table=table,
        participant_id=participant_id,
        capacity_class=capacity_class,
        base_class_row=base_class_row,
        incarnation_min=incarnation_min,
        incarnation_max=incarnation_max,
        admitted_at_ms=admitted_at_ms,
        expires_at_ms=expires_at_ms,
        page_size=page_size,
        overrides=overrides,
        allow_owner=allow_owner,
    )
    pages: list[tuple[int, bytes]] = []
    for p_idx, payload in payloads:
        raw = cbor.encode(OA.sign_with_validators(OA.DOMAIN_CAPABILITY_PAGE, payload, validator_seeds))
        _require(len(raw) <= OA.MAX_RECORD_BYTES, D.REFUSED_LIMIT, "single capability page exceeds 64 KiB cap")
        pages.append((p_idx, raw))
    return pages


def verify_subject_page(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    table: dict[str, Any],
    participant_id: str,
    capacity_class: str,
    page_index: int,
    incarnation: int,
    now_ms: int | None = None,
    allow_owner: bool = False,
) -> dict[str, Any]:
    """Verify validator quorum, binding, expiry, class bounds, and Merkle proof for one incarnation."""
    _vmap, _threshold, policy = OA.validator_map(run_object)
    obj = OA._decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    payload, _signers = OA.verify_validator_quorum(run_object, OA.DOMAIN_CAPABILITY_PAGE, obj)
    expected_keys = {
        "v",
        "binding",
        "participant_id",
        "capacity_class",
        "page_index",
        "page_size",
        "incarnation_min",
        "incarnation_max",
        "admitted_at_ms",
        "expires_at_ms",
        "base_class_row",
        "overrides",
        "merkle_root",
    }
    _require(set(payload) == expected_keys, D.REFUSED_BINDING, "unexpected capability page fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "capability page v must be 1")
    _require(payload["binding"] == S.binding_of(run_object), D.REFUSED_BINDING, "capability page binding mismatch")
    _require(payload["participant_id"] == participant_id, D.REFUSED_BINDING, "capability page participant_id mismatch")
    _require(payload["capacity_class"] == capacity_class, D.REFUSED_CAPACITY, "capability page capacity_class mismatch")
    _require(payload["page_index"] == page_index, D.REFUSED_BINDING, "capability page_index mismatch")
    psize = payload["page_size"]
    _require(type(psize) is int and 1 <= psize <= MAX_PAGE_SIZE, D.REFUSED_POLICY, "invalid capability page_size")
    _require(page_index_for(incarnation, page_size=psize) == page_index, D.REFUSED_CAPACITY, "incarnation not in page index")
    p_lo = payload["incarnation_min"]
    p_hi = payload["incarnation_max"]
    _require(
        type(p_lo) is int and type(p_hi) is int
        and p_idx_min(page_index, psize) <= p_lo <= p_hi <= p_idx_max(page_index, psize)
        and p_lo <= incarnation <= p_hi,
        D.REFUSED_CAPACITY,
        "incarnation outside capability page range",
    )
    t_adm = payload["admitted_at_ms"]
    t_exp = payload["expires_at_ms"]
    _require(
        type(t_adm) is int and type(t_exp) is int and 0 < t_adm < t_exp
        and (t_exp - t_adm) <= int(policy["max_record_ttl_ms"]),
        D.REFUSED_BINDING,
        "capability page TTL out of policy bounds",
    )
    now = OA._now_ms_default(now_ms)
    _require(now < t_exp, D.TOKEN_REJECTED, "capability page expired")
    base_row = payload["base_class_row"]
    validate_subject_class_row(table, capacity_class, base_row, allow_owner=allow_owner)
    ov_map: dict[int, dict[str, Any]] = {}
    overrides = payload["overrides"]
    _require(isinstance(overrides, list), D.REFUSED_BINDING, "overrides must be a list")
    for item in overrides:
        _require(
            type(item) is dict and set(item) == {"incarnation", "fields"} and type(item["fields"]) is dict,
            D.REFUSED_BINDING,
            "malformed capability page override",
        )
        o_inc = item["incarnation"]
        _require(type(o_inc) is int and p_lo <= o_inc <= p_hi and o_inc not in ov_map, D.REFUSED_BINDING, "invalid override inc")
        ov_map[o_inc] = item["fields"]

    # Recompute Merkle tree and prove target incarnation leaf against signed merkle_root
    leaves: list[bytes] = []
    target_row: dict[str, Any] | None = None
    target_idx = -1
    for idx, inc in enumerate(range(p_lo, p_hi + 1)):
        row = _materialize_row(base_row, ov_map, inc)
        if inc in ov_map:
            validate_subject_class_row(table, capacity_class, row, allow_owner=allow_owner)
        leaves.append(leaf_hash(participant_id, capacity_class, inc, row))
        if inc == incarnation:
            target_row = row
            target_idx = idx
    _require(target_row is not None and target_idx >= 0, D.REFUSED_CAPACITY, "target incarnation missing")
    merkle_root = payload["merkle_root"]
    _require(type(merkle_root) is bytes and len(merkle_root) == 32, D.REFUSED_DIGEST, "invalid merkle_root")
    proof = build_merkle_proof(leaves, target_idx)
    _require(
        verify_merkle_proof(leaves[target_idx], proof, merkle_root),
        D.REFUSED_DIGEST,
        "capability page Merkle proof mismatch",
    )
    return target_row


def p_idx_min(page_index: int, page_size: int) -> int:
    return page_index * page_size + 1


def p_idx_max(page_index: int, page_size: int) -> int:
    return (page_index + 1) * page_size


def lookup_subject_row(
    admission_reader: OA.OpenAdmissionStoreReader,
    *,
    table: dict[str, Any],
    run_object: dict[str, Any],
    capacity_class: str,
    participant_id: str,
    incarnation: int,
    now_ms: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    revision: int | None = None,
) -> dict[str, Any]:
    """Fail-closed O(1) lookup of an open-admitted participant's capability row from its signed page."""
    # First verify active, non-expired, non-revoked validator-signed admission record
    admission_reader.verify_participant(
        participant_id,
        incarnation,
        capacity_class=capacity_class,
        now_ms=now_ms,
        revision=revision,
    )
    p_idx = page_index_for(incarnation, page_size=page_size)
    raw_page = admission_reader.get_capability_page_raw(participant_id, p_idx, revision=revision)
    _require(raw_page is not None, D.REFUSED_CAPACITY, "paged capability entry absent for admitted participant")
    return verify_subject_page(
        raw_page,
        run_object=run_object,
        table=table,
        participant_id=participant_id,
        capacity_class=capacity_class,
        page_index=p_idx,
        incarnation=incarnation,
        now_ms=now_ms,
    )
