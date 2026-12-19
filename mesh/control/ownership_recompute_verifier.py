"""Independent recomputation verifier and state-store two-writer auditor (s76_own3b).

Separate, minimal implementation (~140 lines of plain PyTorch + PyNaCl + SQLite) with
NO imports from FederatedReLoRAAsyncController or FederatedReLoRAAsyncBridge:
  1. Verifies each learner's Ed25519 signature over its evidence payload bytes.
  2. Independently recomputes the weighted LoRA fold update and ternary requantization
     from pre-fold master state + verified signed evidence items.
  3. Verifies bit-exact equality (ternary codes, float32 alphas, SHA-256 state checksum)
     against the adopter's published ExpertStateArtifact, and proves a 1-element mutation
     is caught.
  4. Audits relay SQLite state stores (``backbone.evl.db`` ``expert_log`` table — NOT the
     relay's own JSONL audit file) plus etcd epoch history for single-writer invariants.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from nacl.signing import SigningKey, VerifyKey

from mesh.control.ownership_epoch import VerifiedOwnershipEpoch
from mesh.runtime.owner_assignment import BlockGeometry

DOMAIN_SIGNED_EVIDENCE = b"parallax/signed-expert-evidence/v1\x00"


@dataclass(frozen=True)
class SignedLearnerEvidence:
    """One learner's Ed25519-signed LoRA evidence record for independent recomputation."""

    participant_id: str
    incarnation: int
    update_id: str
    wire_key: str
    base_version: int
    weight: float
    lora_scale: float
    up_A: torch.Tensor
    up_B: torch.Tensor
    dn_A: torch.Tensor
    dn_B: torch.Tensor
    payload_bytes: bytes
    signature: bytes


def _evidence_canonical_bytes(
    *,
    run_id: str,
    participant_id: str,
    incarnation: int,
    update_id: str,
    wire_key: str,
    base_version: int,
    weight: float,
    lora_scale: float,
    up_A: torch.Tensor,
    up_B: torch.Tensor,
    dn_A: torch.Tensor,
    dn_B: torch.Tensor,
) -> bytes:
    header = json.dumps(
        {
            "run_id": str(run_id),
            "participant_id": str(participant_id),
            "incarnation": int(incarnation),
            "update_id": str(update_id),
            "wire_key": str(wire_key),
            "base_version": int(base_version),
            "weight": float(weight),
            "lora_scale": float(lora_scale),
            "shapes": [list(up_A.shape), list(up_B.shape), list(dn_A.shape), list(dn_B.shape)],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(DOMAIN_SIGNED_EVIDENCE)
    h.update(len(header).to_bytes(4, "big"))
    h.update(header)
    for t in (up_A, up_B, dn_A, dn_B):
        h.update(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return h.digest()


def sign_learner_evidence(
    *,
    node_seed: bytes,
    run_id: str,
    participant_id: str,
    incarnation: int,
    update_id: str,
    wire_key: str,
    base_version: int,
    weight: float,
    lora_scale: float,
    up_A: torch.Tensor,
    up_B: torch.Tensor,
    dn_A: torch.Tensor,
    dn_B: torch.Tensor,
) -> SignedLearnerEvidence:
    digest = _evidence_canonical_bytes(
        run_id=run_id,
        participant_id=participant_id,
        incarnation=incarnation,
        update_id=update_id,
        wire_key=wire_key,
        base_version=base_version,
        weight=weight,
        lora_scale=lora_scale,
        up_A=up_A,
        up_B=up_B,
        dn_A=dn_A,
        dn_B=dn_B,
    )
    sig = bytes(SigningKey(bytes(node_seed)).sign(digest).signature)
    return SignedLearnerEvidence(
        participant_id=str(participant_id),
        incarnation=int(incarnation),
        update_id=str(update_id),
        wire_key=str(wire_key),
        base_version=int(base_version),
        weight=float(weight),
        lora_scale=float(lora_scale),
        up_A=up_A.detach().cpu().to(torch.float32).clone(),
        up_B=up_B.detach().cpu().to(torch.float32).clone(),
        dn_A=dn_A.detach().cpu().to(torch.float32).clone(),
        dn_B=dn_B.detach().cpu().to(torch.float32).clone(),
        payload_bytes=digest,
        signature=sig,
    )


def verify_signed_learner_evidence(
    item: SignedLearnerEvidence,
    *,
    run_id: str,
    pubkeys_by_pid: Mapping[str, bytes],
) -> None:
    pub = pubkeys_by_pid.get(item.participant_id)
    if pub is None or len(pub) != 32:
        raise ValueError(f"unknown learner pubkey for {item.participant_id}")
    expected_digest = _evidence_canonical_bytes(
        run_id=run_id,
        participant_id=item.participant_id,
        incarnation=item.incarnation,
        update_id=item.update_id,
        wire_key=item.wire_key,
        base_version=item.base_version,
        weight=item.weight,
        lora_scale=item.lora_scale,
        up_A=item.up_A,
        up_B=item.up_B,
        dn_A=item.dn_A,
        dn_B=item.dn_B,
    )
    if expected_digest != item.payload_bytes:
        raise ValueError(f"evidence payload digest mismatch for {item.update_id}")
    VerifyKey(bytes(pub)).verify(expected_digest, bytes(item.signature))


def independent_state_digest(
    t_up: torch.Tensor,
    t_dn: torch.Tensor,
    a_up: float,
    a_dn: float,
) -> str:
    h = hashlib.sha256()
    h.update(t_up.detach().cpu().to(torch.int8).contiguous().numpy().tobytes())
    h.update(t_dn.detach().cpu().to(torch.int8).contiguous().numpy().tobytes())
    h.update(torch.tensor([float(a_up), float(a_dn)], dtype=torch.float32).numpy().tobytes())
    return h.hexdigest()


def independent_recompute_expert_fold(
    *,
    run_id: str,
    pre_t_up: torch.Tensor,
    pre_t_dn: torch.Tensor,
    pre_a_up: float,
    pre_a_dn: float,
    signed_evidence: Sequence[SignedLearnerEvidence],
    pubkeys_by_pid: Mapping[str, bytes],
    pre_master_up: torch.Tensor | None = None,
    pre_master_dn: torch.Tensor | None = None,
    update_scale: bool = False,
) -> dict[str, Any]:
    """Simple, independent reference fold from pre-fold expert state + learners' signed evidence."""
    if not signed_evidence:
        raise ValueError("signed_evidence must be non-empty")
    m_up = (
        pre_master_up.detach().cpu().to(torch.float32).clone()
        if pre_master_up is not None
        else pre_t_up.detach().cpu().to(torch.float32) * float(pre_a_up)
    )
    m_dn = (
        pre_master_dn.detach().cpu().to(torch.float32).clone()
        if pre_master_dn is not None
        else pre_t_dn.detach().cpu().to(torch.float32) * float(pre_a_dn)
    )

    acc_up = torch.zeros_like(m_up)
    acc_dn = torch.zeros_like(m_dn)
    total_w = 0.0
    verified_ids: list[str] = []
    for ev in signed_evidence:
        verify_signed_learner_evidence(ev, run_id=run_id, pubkeys_by_pid=pubkeys_by_pid)
        w = max(0.0, float(ev.weight))
        if w <= 0.0:
            continue
        acc_up.add_(torch.matmul(ev.up_B.float(), ev.up_A.float()), alpha=w * float(ev.lora_scale))
        acc_dn.add_(torch.matmul(ev.dn_B.float(), ev.dn_A.float()), alpha=w * float(ev.lora_scale))
        total_w += w
        verified_ids.append(ev.update_id)
    if total_w <= 0.0:
        raise ValueError("total evidence weight must be positive")

    m_up = m_up + acc_up / total_w
    m_dn = m_dn + acc_dn / total_w

    if update_scale:
        new_a_up = float(m_up.abs().mean().clamp_min(1e-5).half().float().item())
        new_a_dn = float(m_dn.abs().mean().clamp_min(1e-5).half().float().item())
    else:
        new_a_up = float(pre_a_up)
        new_a_dn = float(pre_a_dn)

    new_t_up = torch.clamp(torch.round(m_up / new_a_up), -1, 1).to(torch.int8)
    new_t_dn = torch.clamp(torch.round(m_dn / new_a_dn), -1, 1).to(torch.int8)
    return {
        "t_up": new_t_up,
        "t_dn": new_t_dn,
        "a_up": new_a_up,
        "a_dn": new_a_dn,
        "master_up": m_up,
        "master_dn": m_dn,
        "digest": independent_state_digest(new_t_up, new_t_dn, new_a_up, new_a_dn),
        "verified_evidence_count": len(verified_ids),
        "verified_update_ids": verified_ids,
    }


def verify_folded_state_against_recomputation(
    *,
    observed_t_up: torch.Tensor,
    observed_t_dn: torch.Tensor,
    observed_a_up: float,
    observed_a_dn: float,
    recomputed: Mapping[str, Any],
) -> None:
    """Assert bit-exact agreement between observed expert state and independent recomputation."""
    exp_up: torch.Tensor = recomputed["t_up"]
    exp_dn: torch.Tensor = recomputed["t_dn"]
    if not torch.equal(observed_t_up.detach().cpu().to(torch.int8), exp_up):
        diff = int((observed_t_up.detach().cpu().to(torch.int8) != exp_up).sum().item())
        raise ValueError(f"independent recomputation mismatch in t_up ({diff} elements differ)")
    if not torch.equal(observed_t_dn.detach().cpu().to(torch.int8), exp_dn):
        diff = int((observed_t_dn.detach().cpu().to(torch.int8) != exp_dn).sum().item())
        raise ValueError(f"independent recomputation mismatch in t_dn ({diff} elements differ)")
    if abs(float(observed_a_up) - float(recomputed["a_up"])) > 1e-6:
        raise ValueError(f"independent recomputation mismatch in a_up: {observed_a_up} != {recomputed['a_up']}")
    if abs(float(observed_a_dn) - float(recomputed["a_dn"])) > 1e-6:
        raise ValueError(f"independent recomputation mismatch in a_dn: {observed_a_dn} != {recomputed['a_dn']}")
    obs_dig = independent_state_digest(observed_t_up, observed_t_dn, observed_a_up, observed_a_dn)
    if obs_dig != str(recomputed["digest"]):
        raise ValueError(f"independent recomputation digest mismatch: {obs_dig} != {recomputed['digest']}")


def verify_mutation_is_caught(
    *,
    observed_t_up: torch.Tensor,
    observed_t_dn: torch.Tensor,
    observed_a_up: float,
    observed_a_dn: float,
    recomputed: Mapping[str, Any],
) -> dict[str, Any]:
    """Flip 1 ternary code element and verify that ``verify_folded_state_against_recomputation`` rejects it."""
    mutated_up = observed_t_up.detach().cpu().to(torch.int8).clone()
    flat = mutated_up.reshape(-1)
    flat[0] = torch.tensor(0 if int(flat[0].item()) != 0 else 1, dtype=torch.int8)
    caught = False
    error_msg = ""
    try:
        verify_folded_state_against_recomputation(
            observed_t_up=mutated_up,
            observed_t_dn=observed_t_dn,
            observed_a_up=observed_a_up,
            observed_a_dn=observed_a_dn,
            recomputed=recomputed,
        )
    except ValueError as exc:
        caught = True
        error_msg = str(exc)
    if not caught:
        raise AssertionError("independent recomputation verifier FAILED to catch 1-element mutation!")
    return {"mutation_caught": True, "error": error_msg}


def audit_sqlite_evl_two_writer_history(
    evl_db_paths: Sequence[Path | str],
    *,
    run_id: str,
    verified_epoch_chain: Sequence[VerifiedOwnershipEpoch],
    geometry: BlockGeometry,
) -> dict[str, Any]:
    """Check single-writer invariants directly from the relays' persisted SQLite ``expert_log``
    state stores and the verified etcd epoch chain (NOT from any relay's own JSONL audit file).

    Verifies across EVERY relay SQLite database:
      1. No two rows share ``(wire_key, writer_term, new_version)`` with conflicting checksums/cids.
      2. No ``(wire_key, new_version)`` has conflicting checksums across relays or writers.
      3. Every ``(block, writer_term)`` maps to at most ONE writer identity in ``verified_epoch_chain``.
      4. ``writer_term`` is non-decreasing with ``new_version`` for every ``wire_key``.
    """
    import re

    # Map (block, term) -> set of (writer_pid, writer_inc) from the verified etcd epoch chain.
    chain_writers_by_bt: dict[tuple[int, int], set[tuple[str, int]]] = {}
    for ep in verified_epoch_chain:
        for brow in ep.blocks:
            if brow["state"] == "ACTIVE":
                bt = (int(brow["block"]), int(brow["term"]))
                chain_writers_by_bt.setdefault(bt, set()).add(
                    (str(brow["writer_pid"]), int(brow["writer_inc"]))
                )

    violations: list[str] = []
    for bt, writers in sorted(chain_writers_by_bt.items()):
        if len(writers) > 1:
            violations.append(f"etcd epoch chain has multiple writers for block={bt[0]} term={bt[1]}: {sorted(writers)}")

    # Read actual persisted rows from every relay's SQLite expert_log table.
    per_relay_rows: dict[str, int] = {}
    checksum_by_kv: dict[tuple[str, int], set[str]] = {}
    term_by_kv: dict[tuple[str, int], set[int]] = {}
    versions_by_key: dict[str, list[tuple[int, int, str]]] = {}
    total_rows = 0

    for idx, db_path in enumerate(evl_db_paths):
        p = Path(db_path)
        label = f"relay-{idx}"
        if not p.is_file():
            per_relay_rows[label] = 0
            continue
        conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT wire_key, writer_term, new_version, new_checksum, membership_epoch, update_id "
                "FROM expert_log WHERE run_id = ? ORDER BY lsn ASC",
                (str(run_id),),
            ).fetchall()
        finally:
            conn.close()
        per_relay_rows[label] = len(rows)
        total_rows += len(rows)
        for wire_key, wterm, new_ver, new_ck, mem_ep, uid in rows:
            wk = str(wire_key)
            wt = int(wterm)
            nv = int(new_ver)
            ck = str(new_ck)
            checksum_by_kv.setdefault((wk, nv), set()).add(ck)
            term_by_kv.setdefault((wk, nv), set()).add(wt)
            versions_by_key.setdefault(wk, []).append((nv, wt, ck))
            m = re.fullmatch(r"moe(\d+)\.expert(\d+)", wk)
            if m is not None and wt > 0:
                blk = geometry.block_of(int(m.group(2)), layer_index=int(m.group(1)))
                if chain_writers_by_bt and (blk, wt) not in chain_writers_by_bt:
                    violations.append(
                        f"sqlite {label} row {wk} v{nv} term={wt} has no authorized writer in verified epoch chain"
                    )

    for (wk, nv), cks in sorted(checksum_by_kv.items()):
        if len(cks) > 1:
            violations.append(f"two-writer fork at {wk} v{nv}: conflicting checksums {sorted(cks)}")
    for (wk, nv), terms in sorted(term_by_kv.items()):
        if len(terms) > 1:
            violations.append(f"two-writer term conflict at {wk} v{nv}: terms {sorted(terms)}")

    # Monotonic term check per key across increasing versions.
    for wk, entries in sorted(versions_by_key.items()):
        by_ver: dict[int, int] = {}
        for nv, wt, _ck in entries:
            by_ver[nv] = wt
        prev_t = -1
        for nv in sorted(by_ver.keys()):
            wt = by_ver[nv]
            if wt < prev_t:
                violations.append(f"term regression on {wk} at v{nv}: term {wt} < {prev_t}")
            prev_t = wt

    return {
        "source": "sqlite_expert_log_and_etcd_epoch_chain",
        "total_sqlite_rows": total_rows,
        "per_relay_sqlite_rows": per_relay_rows,
        "unique_keys": len(versions_by_key),
        "chain_block_terms_verified": len(chain_writers_by_bt),
        "two_writer_violations": violations,
        "passed": len(violations) == 0 and total_rows > 0,
    }
