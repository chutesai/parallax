"""Cheap O(size) intake guards for trunk offers and expert evidence (Items 2a, 2b, 2f).

Covers:
  - 2a: Finiteness, dtype, strict codec range (hq4 [-7,7] + ternary {-1,0,1}),
        per-element max_abs bound, RDA `g_norm` ceiling & consistency,
        `e_norm` / `g_norm` ratio cap, and expert factor-row max_abs bound.
  - 2b: Sparsity `k` bounds and index validity against expected density,
        grant/assignment scope verification, `c_tokens` & `assignment_count`
        caps, and `anchor_reset` / `participants` authorization.
  - 2f: Staleness bounds (version lag & timestamp skew), per-identity
        per-round and rolling 1-hour submission caps, and cohort weight-share cap.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_syncer import router_avg
from mesh.runtime.trunk_syncer.merge import f64_norm
from mesh.runtime.trunk_syncer.wire import CLS_AVG, CLS_RDA, Envelope

_DOMAIN_EXPERT_EVIDENCE = b"mesh.expert_evidence.v1\x00"


def physical_update_norm_bound(
    *,
    c_steps: int,
    param_count: int,
    inner_lr: float,
    safety: float = 5.0,
    floor: float = 1e-3,
) -> float:
    """Physical upper bound on an honest inner-loop parameter update's L2 norm.

    Under AdamW / RMS-normalized inner steps with step size `eta = inner_lr`,
    each parameter coordinate moves by O(eta) per step, so over `H = c_steps`
    steps on `P = param_count` parameters even maximally coherent steps obey:
        ||Delta theta||_2 <= safety * max(1, H) * eta * sqrt(max(1, P)).
    """
    h = max(1, int(c_steps))
    p = max(1, int(param_count))
    eta = max(0.0, float(inner_lr))
    s = max(1.0, float(safety))
    return max(float(floor), s * float(h) * eta * math.sqrt(float(p)))


def e_norm_reference(g_norm: float, policy: UpdateGuardsPolicy) -> float:
    """What an rda lane's error memory is measured against: the lane's own g_norm, and with the sealed
    key e_norm_ratio_floor_prior never less than the sealed rda prior. The error memory holds the
    rounding of the published state and the unsent work of earlier windows: it does not shrink with the
    learning rate, g_norm does, so the plain ratio has no bound at the start of a warm-up or re-warm."""
    ref = max(float(g_norm), 1e-6)
    if bool(getattr(policy, "e_norm_ratio_floor_prior", False)):
        ref = max(ref, float(getattr(policy, "norm_prior_rda", 0.0) or 0.0))
    return ref


def _expert_evidence_preimage(manifest: Any, *, row_bytes: bytes) -> bytes:
    layer_id = int(getattr(manifest.key, "layer_index", getattr(manifest.key, "layer", 0)))
    expert_id = int(getattr(manifest.key, "expert_id", getattr(manifest.key, "expert_index", getattr(manifest.key, "expert", 0))))
    doc: dict[str, Any] = {
        "run_id": str(getattr(manifest, "run_id", "")),
        "membership_epoch": int(getattr(manifest, "membership_epoch", 0)),
        "composer_id": int(getattr(manifest, "composer_id", -1)),
        "base_version": int(getattr(manifest, "base_version", 0)),
        "assignment_count": int(getattr(manifest, "assignment_count", 0)),
        "anchor_reset": bool(getattr(manifest, "anchor_reset", False)),
        "layer_index": layer_id,
        "expert_id": expert_id,
        "payload_sha256": str(getattr(manifest, "payload_sha256", "")),
        "row_sha256": hashlib.sha256(bytes(row_bytes)).hexdigest(),
    }
    raw_gids = getattr(manifest, "grant_ids", None)
    if raw_gids:
        doc["grant_ids"] = [str(g) for g in raw_gids]
    nonce = getattr(manifest, "evidence_nonce", None)
    if nonce is not None:
        doc["evidence_nonce"] = str(nonce)
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _DOMAIN_EXPERT_EVIDENCE + body


def sign_expert_evidence(
    manifest: Any,
    *,
    row_bytes: bytes,
    signer_seed: bytes,
) -> dict[str, Any]:
    """Produce an Ed25519 signature binding expert evidence manifest + factor payload to the sender key."""
    sk = SigningKey(bytes(signer_seed))
    pub = bytes(sk.verify_key)
    msg = _expert_evidence_preimage(manifest, row_bytes=row_bytes)
    sig = sk.sign(msg).signature
    return {
        "v": 1,
        "pubkey_hex": pub.hex(),
        "sig_hex": sig.hex(),
    }


def verify_expert_evidence_signature(
    manifest: Any,
    *,
    row_bytes: bytes,
    signature_meta: Mapping[str, Any] | None,
    expected_pubkey: bytes,
) -> tuple[bool, str]:
    """Verify Ed25519 signature binding expert evidence to `expected_pubkey`."""
    if not isinstance(signature_meta, Mapping):
        return False, "guard_unauthenticated:missing_signature"
    if signature_meta.get("v") != 1:
        return False, "guard_unauthenticated:bad_sig_version"
    pub_hex = str(signature_meta.get("pubkey_hex", ""))
    if pub_hex != bytes(expected_pubkey).hex():
        return False, "guard_unauthenticated:pubkey_mismatch"
    try:
        sig = bytes.fromhex(str(signature_meta.get("sig_hex", "")))
    except ValueError:
        return False, "guard_unauthenticated:bad_sig_hex"
    if len(sig) != 64:
        return False, "guard_unauthenticated:bad_sig_len"
    msg = _expert_evidence_preimage(manifest, row_bytes=row_bytes)
    try:
        VerifyKey(bytes(expected_pubkey)).verify(msg, sig)
    except BadSignatureError:
        return False, "guard_unauthenticated:bad_signature"
    return True, ""


def _store_prefix_rows(store: Any, prefix: str) -> tuple[list[Any], int]:
    """All rows under ``prefix`` from the control store client.

    The real client (`mesh.control.client.EtcdControlStore`) offers `range_prefix`; it has no
    `prefix` method. Older in-memory test doubles offer only `prefix`. Both are accepted.
    """
    fn = getattr(store, "range_prefix", None)
    if fn is None:
        fn = store.prefix
    res = fn(prefix)
    if isinstance(res, tuple):
        return list(res[0] or ()), int(res[1] or 0)
    return list(res or ()), 0


_MAX_CACHED_GRANT_RECORDS = 65_536
# The saved-reply fallback of the lookup scans the archive of at most this many of the claimant's
# incarnations, newest first.
_ARCHIVE_INCARNATIONS_SCANNED = 2
# One offer may cite at most this many grants (the trunk envelope's own cap), each once.
MAX_GRANT_IDS_PER_OFFER = 64
# An id no stored record names is remembered for this long: asking again reads nothing.
_UNKNOWN_GRANT_TTL_S = 30.0
_MAX_UNKNOWN_GRANTS = 65_536
# Only the saved-reply fallback of the lookup scans prefixes. A claimant may trigger at most
# this many of them per window; past that its unknown ids get the point lookups only.
_ARCHIVE_SCANS_PER_CLAIMANT = 2
_ARCHIVE_SCAN_WINDOW_S = 60.0
# A claimant that cites more than this many distinct unknown ids in the window is refused for
# good (not retryable: the home counts it against the identity).
_UNKNOWN_IDS_PER_CLAIMANT = 32
_UNKNOWN_IDS_WINDOW_S = 600.0
_MAX_TRACKED_CLAIMANTS = 16_384
# Identities the young-identity ramp remembers; one forgotten is young again (the safe side).
_MAX_RAMP_IDENTITIES = 262_144


@dataclass(frozen=True)
class CompletedGrantRecord:
    """Authoritative per-range_id record derived from real `mesh/data/grants.py` rows."""

    range_id: str
    participant_id: str
    incarnation: int
    token_count: int
    completed_tokens: int
    completed_parts: int
    completed: bool
    completion_order: int = 0
    visit_interval: dict[str, Any] | None = None
    # Which stored record proved this: "completed-grant", "live-parts", "archived-receipts",
    # "live-range" (still outstanding), "saved-reply" (terminal, completion not proven) or "bulk-sync".
    source: str = "bulk-sync"
    # Fleet token clock position the grant was issued at (0 when the source does not carry it).
    schedule_pos: int = 0


@dataclass(frozen=True)
class GrantVerificationResult:
    """Result of verifying an offer's grant_ids / balance against the data authority."""

    ok: bool
    reason: str = ""
    retryable: bool = False
    auth_tokens: int = 0
    auth_steps: int = 0
    completion_order: int = 0
    grant_ids: tuple[str, ...] = ()


class GrantScopeRegistry:
    """Tracks authoritative grant scopes & completed work records from `mesh/data/grants.py`."""

    def __init__(self) -> None:
        # Static/manual grant scope ceilings: identity -> fragment_id -> max_tokens (None = unlimited)
        self._trunk: dict[str, dict[int, int | None]] = {}
        # Static/manual expert grant ceilings: identity -> (layer, expert) -> max_assignments
        self._experts: dict[str, dict[tuple[int, int], int | None]] = {}
        # Authoritative completed-work balances: (identity, fragment_id) -> [available_tokens, available_steps]
        self._trunk_completed: dict[tuple[str, int], list[int]] = {}
        # Per-fragment consumption of wildcard (-1) balances so frag 0 never starves frag 1
        self._wildcard_consumed: dict[tuple[str, int], list[int]] = {}
        # (identity, layer, expert) -> available_assignments
        self._expert_completed: dict[tuple[str, int, int], int] = {}
        # Real DataAuthority grant records keyed by range_id
        self._grant_records: dict[str, CompletedGrantRecord] = {}
        # Credited range_ids (prevents re-crediting across restarts)
        self._credited_range_ids: set[str] = set()
        # Consumed grants per scope (prevents reusing a grant_id across offers)
        self._consumed_trunk_grants: set[tuple[str, int]] = set()
        self._consumed_expert_grants: set[tuple[str, int, int]] = set()
        # Fleet-clock position of each consumed grant (0 = its record carried none). A grant
        # whose position is below the retention cutoff is refused as too old by the verify
        # path itself, so its consumed entries are dropped (see `prune_consumed`).
        self._consumed_pos: dict[str, int] = {}
        self._consumed_since_prune: int = 0
        # Highest cutoff consumed entries were ever dropped below. Once it is set, a grant whose
        # record carries no clock position cannot be told from a forgotten one and is refused.
        self._consumed_floor_pos: int = 0
        # Idempotency set of already-ingested keys
        self._ingested_keys: set[str] = set()
        # Alias map: alternate_id (e.g. trunk node_id) -> primary_id (e.g. participant_id)
        self._aliases: dict[str, str] = {}
        # Control-store sync health (fail-closed retryable with NO strike when unavailable)
        self.store_available: bool = True
        self.has_synced: bool = False
        self.last_sync_error: str = ""
        self.high_water_revision: int = 0
        self._attached_store: Any = None
        self._attached_run_object: Mapping[str, Any] | None = None
        self._attached_tokens_per_step: int = 4096
        self._attached_fragment_ids: list[int] | None = None
        self._last_sync_mono: float = 0.0
        self._completion_seq: int = 0
        # Newest schedule position seen in any completed-grant record, and the sealed retention
        # window (0 = records are never pruned, no age rule).
        self.newest_schedule_pos: int = 0
        self.retention_tokens: int = 0
        # Duplicate assignment compares offers by the block window their grants cover: a record
        # read in bulk from live rows carries no interval and is then looked up once more.
        self.need_intervals: bool = False
        # Unknown-id bookkeeping (all bounded): (grant id, claimant) -> expiry; per claimant the
        # times of its archive scans and of its distinct unknown ids.
        self._unknown_grants: "OrderedDict[tuple[str, str], float]" = OrderedDict()
        self._archive_scans: "OrderedDict[str, deque[float]]" = OrderedDict()
        self._unknown_by_claimant: "OrderedDict[str, deque[float]]" = OrderedDict()
        self._lookup_lock = threading.Lock()

    def attach_control_store(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        tokens_per_step: int = 4096,
        fragment_ids: Sequence[int] | None = None,
    ) -> None:
        self._attached_store = store
        self._attached_run_object = run_object
        self._attached_tokens_per_step = max(1, int(tokens_per_step))
        self._attached_fragment_ids = [int(f) for f in fragment_ids] if fragment_ids is not None else None

    def refresh_from_attached_store(self, *, min_interval_s: float = 0.0) -> int:
        if self._attached_store is None or self._attached_run_object is None:
            return 0
        now = time.monotonic()
        if min_interval_s > 0.0 and (now - self._last_sync_mono) < min_interval_s and self.has_synced:
            return 0
        self._last_sync_mono = now
        return self.sync_from_control_store(
            self._attached_store,
            self._attached_run_object,
            tokens_per_step=self._attached_tokens_per_step,
            fragment_ids=self._attached_fragment_ids,
        )

    def has_any_feed(self) -> bool:
        return bool(
            self.has_synced
            or self._attached_store is not None
            or self._grant_records
            or self._trunk_completed
            or self._trunk
            or self._expert_completed
            or self._experts
        )

    def register_identity_alias(self, primary_id: str, alias_id: str) -> None:
        self._aliases[str(alias_id)] = str(primary_id)

    def _canon_id(self, identity: str) -> str:
        sid = str(identity)
        return self._aliases.get(sid, sid)

    def grant_trunk(self, identity: str, fragment_id: int, *, max_tokens: int | None = None) -> None:
        self._trunk.setdefault(self._canon_id(identity), {})[int(fragment_id)] = max_tokens

    def grant_expert(
        self,
        identity: str,
        layer: int,
        expert: int,
        *,
        max_assignments: int | None = None,
    ) -> None:
        self._experts.setdefault(self._canon_id(identity), {})[(int(layer), int(expert))] = max_assignments

    def record_grant_record(self, rec: CompletedGrantRecord) -> None:
        """Directly record a `CompletedGrantRecord` (used by sync_from_control_store & tests)."""
        self._grant_records[str(rec.range_id)] = rec

    def get_grant_record(self, range_id: str) -> CompletedGrantRecord | None:
        return self._grant_records.get(str(range_id))

    def record_trunk_grant_completion(
        self,
        identity: str,
        fragment_id: int,
        *,
        completed_tokens: int,
        completed_steps: int = 0,
    ) -> None:
        cid = self._canon_id(identity)
        key = (cid, int(fragment_id))
        cur = self._trunk_completed.get(key)
        tok = max(0, int(completed_tokens))
        stp = max(0, int(completed_steps))
        if cur is None:
            self._trunk_completed[key] = [tok, stp]
        else:
            cur[0] += tok
            cur[1] += stp

    def consume_trunk_work(
        self,
        identity: str,
        fragment_id: int,
        *,
        tokens: int,
        steps: int = 0,
        grant_ids: Sequence[str] = (),
    ) -> None:
        cid = self._canon_id(identity)
        fid = int(fragment_id)
        for gid in grant_ids:
            if gid:
                self._consumed_trunk_grants.add((str(gid), fid))
                self._note_consumed(str(gid))
        key = (cid, fid)
        if key in self._trunk_completed:
            cur = self._trunk_completed[key]
            cur[0] = max(0, cur[0] - max(0, int(tokens)))
            cur[1] = max(0, cur[1] - max(0, int(steps)))
        elif (cid, -1) in self._trunk_completed:
            # Track consumption per-fragment against wildcard balance so frag 0 never starves frag 1
            wc = self._wildcard_consumed.setdefault((cid, fid), [0, 0])
            wc[0] += max(0, int(tokens))
            wc[1] += max(0, int(steps))

    def authorized_trunk_work(self, identity: str, fragment_id: int) -> tuple[int, int] | None:
        cid = self._canon_id(identity)
        fid = int(fragment_id)
        cur = self._trunk_completed.get((cid, fid))
        if cur is not None:
            return int(cur[0]), int(cur[1])
        wc_base = self._trunk_completed.get((cid, -1))
        if wc_base is None:
            return None
        used = self._wildcard_consumed.get((cid, fid), (0, 0))
        return max(0, int(wc_base[0]) - int(used[0])), max(0, int(wc_base[1]) - int(used[1]))

    def record_expert_grant_completion(
        self,
        identity: str,
        *,
        layer: int,
        expert: int,
        completed_assignments: int,
    ) -> None:
        cid = self._canon_id(identity)
        key = (cid, int(layer), int(expert))
        self._expert_completed[key] = self._expert_completed.get(key, 0) + max(0, int(completed_assignments))

    def consume_expert_work(
        self,
        identity: str,
        *,
        layer: int,
        expert: int,
        assignments: int,
        grant_ids: Sequence[str] = (),
    ) -> None:
        cid = self._canon_id(identity)
        for gid in grant_ids:
            if gid:
                self._consumed_expert_grants.add((str(gid), int(layer), int(expert)))
                self._note_consumed(str(gid))
        key = (cid, int(layer), int(expert))
        if key in self._expert_completed:
            self._expert_completed[key] = max(0, self._expert_completed[key] - max(0, int(assignments)))

    def _note_consumed(self, gid: str) -> None:
        rec = self._grant_records.get(gid)
        pos = int(rec.schedule_pos) if rec is not None else 0
        if pos > self._consumed_pos.get(gid, 0) or gid not in self._consumed_pos:
            self._consumed_pos[gid] = max(pos, self._consumed_pos.get(gid, 0))
        self._consumed_since_prune += 1
        if self._consumed_since_prune >= 256:
            self.prune_consumed()

    def consumed_cutoff(self) -> int:
        """Fleet-clock position below which a citation is refused as too old (0: no retention)."""
        if self.retention_tokens <= 0 or self.newest_schedule_pos <= 0:
            return 0
        return max(0, int(self.newest_schedule_pos) - int(self.retention_tokens) // 2)

    def prune_consumed(self) -> int:
        """Forget consumed grants older than the retention cutoff. Safe: `verify_*_grant_ids`
        refuses a citation of such a grant by its record's position (`guard_retry_grant_too_old`),
        and the data authority deletes the record itself at the full retention window. A grant
        whose record carried no position is never forgotten. Returns the grants dropped."""
        self._consumed_since_prune = 0
        cutoff = self.consumed_cutoff()
        if cutoff <= 0:
            return 0
        old = {gid for gid, pos in self._consumed_pos.items() if 0 < pos < cutoff}
        if not old:
            return 0
        self._consumed_floor_pos = max(self._consumed_floor_pos, int(cutoff))
        self._consumed_trunk_grants = {k for k in self._consumed_trunk_grants if k[0] not in old}
        self._consumed_expert_grants = {k for k in self._consumed_expert_grants if k[0] not in old}
        for gid in old:
            self._consumed_pos.pop(gid, None)
            self._grant_records.pop(gid, None)
        return len(old)

    def sync_from_control_store(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        tokens_per_step: int = 4096,
        fragment_ids: Sequence[int] | None = None,
    ) -> int:
        """Ingest REAL `mesh/data/grants.py` issue (`req/`) and completion (`part/`, `range/`) records.

        Reads the exact keys written by `DataAuthority`:
          - `req/<participant>/<incarnation>/<seq>` (`DG.RECEIPT`, `result='ISSUED'`)
          - `range/<range_id>` (`DG.RANGE`, active/outstanding ranges)
          - `part/<range_id>/<part>` (`DG.PART`, completed part token counts + etcd create_revision)
          - `completion-index/<range_id>/<part>` (archived completions)
        Also discovers `node_id -> participant_id` aliases from `open_admission` if present.
        On store error, marks `store_available = False` and returns `-1` (never crashes or strikes).
        """
        from mesh.control import schema as S
        from mesh.data import grants as DG

        run_id = str(run_object["run_id"])
        part = S.Partition(run_id, "grants")
        tps = max(1, int(tokens_per_step))
        fids = [int(f) for f in fragment_ids] if fragment_ids is not None else [-1]

        def _fetch_prefix(pfx: str) -> tuple[list[Any], int]:
            return _store_prefix_rows(store, pfx)

        try:
            req_rows, rev_req = _fetch_prefix(part.key(S.rest("req")) + "/")
            part_rows, rev_part = _fetch_prefix(part.key(S.rest("part")) + "/")
            range_rows, rev_range = _fetch_prefix(part.key(S.rest("range")) + "/")
            comp_rows, rev_comp = _fetch_prefix(part.key(S.rest("completion-index")) + "/")
        except Exception as exc:
            self.store_available = False
            self.last_sync_error = str(exc)
            return -1

        self.store_available = True
        self.has_synced = True
        self.last_sync_error = ""
        self.high_water_revision = max(self.high_water_revision, rev_req, rev_part, rev_range, rev_comp)

        # Best-effort participant_id <-> node_id alias discovery from open_admission partition
        try:
            from mesh.control import open_admission as _OA
            from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey

            oa_part = S.Partition(run_id, "open_admission")
            oa_rows, _ = _fetch_prefix(oa_part.key(S.rest("admit")))
            for kv in oa_rows:
                try:
                    rec = _OA.ADMISSION_RECORD.decode(kv.value)
                    pid = str(rec.get("participant_id", ""))
                    pub = rec.get("pubkey")
                    if pid and isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
                        self.register_identity_alias(pid, str(node_id_for_pubkey(bytes(pub))))
                except Exception:
                    continue
        except Exception:
            pass

        # 1. Index issued grants from `req/<pid>/<inc>/<seq>`
        issued: dict[str, dict[str, Any]] = {}
        for kv in req_rows:
            try:
                doc = DG.RECEIPT.decode(kv.value)
            except Exception:
                continue
            rid = str(doc.get("range_id", ""))
            pid = str(doc.get("participant_id", ""))
            tok_total = int(doc.get("token_count", 0))
            if not rid or not pid or tok_total <= 0:
                continue
            crev = int(getattr(kv, "create_revision", 0) or getattr(kv, "mod_revision", 0) or 0)
            issued[rid] = {
                "range_id": rid,
                "participant_id": pid,
                "incarnation": int(doc.get("incarnation", 1)),
                "token_count": tok_total,
                "result": str(doc.get("result", "")),
                "create_revision": crev,
            }

        # 2. Index still-outstanding ranges from `range/<rid>`
        outstanding: dict[str, dict[str, Any]] = {}
        for kv in range_rows:
            try:
                doc = DG.RANGE.decode(kv.value)
            except Exception:
                continue
            rid = str(doc.get("range_id", ""))
            if rid:
                outstanding[rid] = doc
                # Also backfill issued metadata if `req/` was already archived
                if rid not in issued and str(doc.get("participant_id", "")):
                    issued[rid] = {
                        "range_id": rid,
                        "participant_id": str(doc["participant_id"]),
                        "incarnation": int(doc.get("incarnation", 1)),
                        "token_count": int(doc.get("token_count", 0)),
                        "result": "ISSUED",
                        "create_revision": int(getattr(kv, "create_revision", 0) or 0),
                    }

        # 3. Sum completed parts from `part/<rid>/<part>` and archived `completion-index/<rid>/<part>`
        completed_parts_by_rid: dict[str, dict[int, tuple[int, int]]] = {}
        for schema_obj, row_list in ((DG.PART, part_rows), (DG.COMPLETION, comp_rows)):
            for kv in row_list:
                try:
                    doc = schema_obj.decode(kv.value)
                except Exception:
                    continue
                rid = str(doc.get("range_id", ""))
                p_idx = int(doc.get("part", -1))
                toks = int(doc.get("tokens", 0))
                if not rid or p_idx < 0 or toks <= 0:
                    continue
                crev = int(getattr(kv, "create_revision", 0) or getattr(kv, "mod_revision", 0) or 0)
                if crev <= 0:
                    self._completion_seq += 1
                    crev = self._completion_seq
                completed_parts_by_rid.setdefault(rid, {})[p_idx] = (toks, crev)

        ingested = 0
        for rid, meta in issued.items():
            tok_total = int(meta["token_count"])
            parts_map = completed_parts_by_rid.get(rid, {})
            comp_tokens = sum(t for t, _r in parts_map.values())
            comp_parts = len(parts_map)
            comp_order = max((r for _t, r in parts_map.values()), default=0)
            out_doc = outstanding.get(rid)
            # Completed iff range is no longer OUTSTANDING with remaining_tokens > 0 AND all tokens completed
            still_open = bool(out_doc is not None and str(out_doc.get("state", "")) == "OUTSTANDING" and int(out_doc.get("remaining_tokens", 0)) > 0)
            is_completed = (not still_open) and (comp_tokens >= tok_total > 0)
            visit_iv = dict(out_doc["visit_interval"]) if (out_doc and isinstance(out_doc.get("visit_interval"), Mapping)) else None

            rec = CompletedGrantRecord(
                range_id=rid,
                participant_id=str(meta["participant_id"]),
                incarnation=int(meta["incarnation"]),
                token_count=tok_total,
                completed_tokens=comp_tokens,
                completed_parts=comp_parts,
                completed=is_completed,
                completion_order=comp_order,
                visit_interval=visit_iv,
            )
            self._grant_records[rid] = rec

            if is_completed and rid not in self._credited_range_ids:
                self._credited_range_ids.add(rid)
                done_steps = max(1, comp_tokens // tps)
                for fid in fids:
                    self.record_trunk_grant_completion(
                        rec.participant_id, fid, completed_tokens=comp_tokens, completed_steps=done_steps,
                    )
                ingested += 1
        # A grant can only be credited again from rows this read returned: ids whose live rows
        # are gone (archived) need not be remembered. The record cache keeps its bound.
        self._credited_range_ids &= set(issued)
        while len(self._grant_records) > _MAX_CACHED_GRANT_RECORDS:
            self._grant_records.pop(next(iter(self._grant_records)))
        return ingested

    def lookup_grant_durable(self, grant_id: str, claimant: str, *, allow_archive_scan: bool = True) -> CompletedGrantRecord | None:
        """Point lookup of one grant id in the records the data authority really keeps.

        Live rows of a completed grant (`req/`, `part/`, `completion-index/`, `op/`) are deleted by
        archival within about two seconds, so they cannot be what an offer is checked against.
        Order of sources, most durable first:

        1. `completed-grant/<range_id>`: written by the grant lane (the light lane) in the same
           transaction as the terminal Complete; carries participant, tokens and completion time.
        2. `range/<range_id>`: the grant is still outstanding (not completed).
        3. The claimant's saved Issue reply, live in `request-index/<participant>/<incarnation>` or
           archived under `replay/grant-results/grants.<participant>.<incarnation>/<seq>`. It holds
           the grant as issued (participant, token count, part count). A saved reply alone does not
           tell a completed grant from a reclaimed one, so completion is proven per part: a live
           `part/` or `completion-index/` row, or the Complete operation receipt (`op/complete.<range>.<part>`,
           live or in the `replay/archive/` pages) with result OK, for EVERY part.

        Returns a record (``completed`` True or False), or ``None`` when no stored record names the
        grant for this claimant. Raises on store failure; the caller fails closed and retryable.
        """
        from mesh.control import schema as S, txn as T
        from mesh.data import grants as DG
        from mesh.wire import cbor

        store = self._attached_store
        ro = self._attached_run_object
        if store is None or ro is None:
            return None
        gid = str(grant_id)
        pid = self._canon_id(claimant)
        part = S.Partition(str(ro["run_id"]), "grants")

        # 1. Durable completed-grant record (present once the grant lane's record is in the tree).
        schema = getattr(DG, "COMPLETED_GRANT_RECORD", None)
        if schema is not None:
            row, _rev = store.get(part.key(S.rest("completed-grant", gid)))
            if row is not None:
                doc = schema.decode(row.value)
                tokens = int(doc["tokens"])
                return CompletedGrantRecord(
                    range_id=gid,
                    participant_id=str(doc["participant_id"]),
                    incarnation=int(doc["incarnation"]),
                    token_count=tokens,
                    completed_tokens=tokens,
                    completed_parts=0,
                    completed=tokens > 0,
                    completion_order=int(doc.get("completed_unix_ms", 0)),
                    visit_interval=dict(doc["visit_interval"]) if isinstance(doc.get("visit_interval"), Mapping) else None,
                    source="completed-grant",
                    schedule_pos=int(doc.get("schedule_pos", 0)),
                )

        # 2. Still outstanding.
        row, _rev = store.get(part.key(S.rest("range", gid)))
        if row is not None:
            doc = DG.RANGE.decode(row.value)
            return CompletedGrantRecord(
                range_id=gid,
                participant_id=str(doc["participant_id"]),
                incarnation=int(doc["incarnation"]),
                token_count=int(doc["token_count"]),
                completed_tokens=int(doc["token_count"]) - int(doc["remaining_tokens"]),
                completed_parts=0,
                completed=False,
                visit_interval=(dict(doc["visit_interval"]) if getattr(self, "span_intervals", False) and isinstance(doc.get("visit_interval"), Mapping) else None),  # sealed spot_data_span hook: a span may name a grant still being trained
                source="live-range",
            )

        # 2b. Linearizability re-check: if Complete committed atomically between step 1
        # (`get(completed-grant)`) and step 2 (`get(range)`), `range/` was deleted and
        # `completed-grant/` now exists. One point re-read closes that race window completely.
        if schema is not None:
            row, _rev = store.get(part.key(S.rest("completed-grant", gid)))
            if row is not None:
                doc = schema.decode(row.value)
                tokens = int(doc["tokens"])
                return CompletedGrantRecord(
                    range_id=gid,
                    participant_id=str(doc["participant_id"]),
                    incarnation=int(doc["incarnation"]),
                    token_count=tokens,
                    completed_tokens=tokens,
                    completed_parts=0,
                    completed=tokens > 0,
                    completion_order=int(doc.get("completed_unix_ms", 0)),
                    visit_interval=dict(doc["visit_interval"]) if isinstance(doc.get("visit_interval"), Mapping) else None,
                    source="completed-grant",
                    schedule_pos=int(doc.get("schedule_pos", 0)),
                )

        # 3. The claimant's saved Issue reply (live window, then archive). These are prefix
        # scans: the caller budgets them per claimant.
        if not allow_archive_scan:
            return None
        grant: Mapping[str, Any] | None = None
        ix_rows, _rev = _store_prefix_rows(store, part.key(S.rest("request-index", pid)) + "/")
        incarnations: list[int] = []
        for kv in ix_rows:
            try:
                incarnations.append(int(str(kv.key).rsplit("/", 1)[1]))
                doc = cbor.decode(kv.value)
            except Exception:
                continue
            for rep in (doc.get("replies") or ()) if isinstance(doc, Mapping) else ():
                rng = rep.get("range") if isinstance(rep, Mapping) else None
                if isinstance(rng, Mapping) and str(rng.get("range_id", "")) == gid:
                    grant = rng
        if grant is None:
            # Newest incarnations only. A claimant chooses how many incarnations it has used, and one
            # archive scan for each of them made the cost of ONE unknown id the claimant's to set
            # (1 + K scans for K incarnations). A grant an honest learner may still cite was issued
            # under its current incarnation or the one before a restart; anything completed has its
            # `completed-grant/` point record (source 1) whatever its incarnation.
            for inc in sorted(set(incarnations), reverse=True)[:_ARCHIVE_INCARNATIONS_SCANNED]:
                scope = T.q_key("grants", pid, inc)
                res_rows, _rev = _store_prefix_rows(
                    store, part.key(S.rest("replay", "grant-results", scope)) + "/",
                )
                for kv in res_rows:
                    try:
                        rng = cbor.decode(kv.value).get("range")
                    except Exception:
                        continue
                    if isinstance(rng, Mapping) and str(rng.get("range_id", "")) == gid:
                        grant = rng
                        break
                if grant is not None:
                    break
        if grant is None:
            return None
        if str(grant.get("participant_id", "")) != pid:
            return None

        token_count = int(grant.get("token_count", 0))
        part_count = int(grant.get("part_count", 0))
        proven = 0
        order = 0
        how = "archived-receipts"
        for p_idx in range(part_count):
            live_part, _rev = store.get(part.key(S.rest("part", gid, p_idx)))
            live_idx = None
            if live_part is None:
                live_idx, _rev = store.get(part.key(S.rest("completion-index", gid, p_idx)))
            if live_part is not None or live_idx is not None:
                kv = live_part if live_part is not None else live_idx
                proven += 1
                order = max(order, int(getattr(kv, "mod_revision", 0) or 0))
                how = "live-parts"
                continue
            receipt, _rev = T.get_receipt(store, part, DG.DataAuthority.part_q(gid, p_idx))
            if receipt is None:
                continue
            try:
                rec = S.OPERATION_RECEIPT.decode(receipt.value)
            except Exception:
                continue
            if str(rec.get("result", "")) == "OK":
                proven += 1
                order = max(order, int(getattr(receipt, "mod_revision", 0) or 0))
        completed = part_count > 0 and proven == part_count and token_count > 0
        return CompletedGrantRecord(
            range_id=gid,
            participant_id=pid,
            incarnation=int(grant.get("incarnation", 1)),
            token_count=token_count,
            completed_tokens=token_count if completed else 0,
            completed_parts=proven,
            completed=completed,
            completion_order=order if completed else 0,
            visit_interval=dict(grant["visit_interval"]) if isinstance(grant.get("visit_interval"), Mapping) else None,
            source=how if completed else "saved-reply",
        )

    def _resolve_grant(self, grant_id: str, claimant: str) -> tuple[CompletedGrantRecord | None, bool]:
        """Cached completed record, else a point lookup. Returns ``(record, store_ok)``."""
        gid = str(grant_id)
        cached = self._grant_records.get(gid)
        if (
            cached is not None and cached.completed
            and (cached.visit_interval is not None or self._attached_store is None or not self.need_intervals)
            # With a retention window a record read in bulk (no clock position) is looked up
            # once more: its age decides whether it may still be cited.
            and not (self.retention_tokens > 0 and cached.schedule_pos <= 0 and self._attached_store is not None)
        ):
            return cached, True
        if self._attached_store is None:
            return cached, True
        now = time.monotonic()
        pid = self._canon_id(claimant)
        with self._lookup_lock:
            # An id already found unknown for this claimant: no store read until it expires.
            exp = self._unknown_grants.get((gid, pid))
            if exp is not None:
                if exp > now:
                    return cached, True
                self._unknown_grants.pop((gid, pid), None)
            scans = self._archive_scans.get(pid)
            if scans is not None:
                while scans and now - scans[0] > _ARCHIVE_SCAN_WINDOW_S:
                    scans.popleft()
            allow_scan = scans is None or len(scans) < _ARCHIVE_SCANS_PER_CLAIMANT
        try:
            rec = self.lookup_grant_durable(gid, claimant, allow_archive_scan=allow_scan)
        except Exception as exc:
            self.store_available = False
            self.last_sync_error = f"{type(exc).__name__}: {exc}"
            return None, False
        self.store_available = True
        self.has_synced = True
        if rec is not None:
            self._grant_records[gid] = rec
            while len(self._grant_records) > _MAX_CACHED_GRANT_RECORDS:
                self._grant_records.pop(next(iter(self._grant_records)))
            return rec, True
        with self._lookup_lock:
            if allow_scan:
                # The lookup scanned and found nothing: that scan is charged to the claimant.
                self._archive_scans.setdefault(pid, deque()).append(now)
                self._archive_scans.move_to_end(pid)
                while len(self._archive_scans) > _MAX_TRACKED_CLAIMANTS:
                    self._archive_scans.popitem(last=False)
            self._unknown_grants[(gid, pid)] = now + _UNKNOWN_GRANT_TTL_S
            while len(self._unknown_grants) > _MAX_UNKNOWN_GRANTS:
                self._unknown_grants.popitem(last=False)
            if cached is None:
                seen = self._unknown_by_claimant.setdefault(pid, deque())
                self._unknown_by_claimant.move_to_end(pid)
                seen.append(now)
                while seen and now - seen[0] > _UNKNOWN_IDS_WINDOW_S:
                    seen.popleft()
                while len(seen) > 4 * _UNKNOWN_IDS_PER_CLAIMANT:
                    seen.popleft()
                while len(self._unknown_by_claimant) > _MAX_TRACKED_CLAIMANTS:
                    self._unknown_by_claimant.popitem(last=False)
        # A record seen earlier (bulk read of live rows) but now gone from every durable source.
        return cached, True

    def _unknown_flood(self, claimant: str) -> bool:
        """Whether this claimant cited more distinct unknown grant ids than the window allows."""
        now = time.monotonic()
        with self._lookup_lock:
            seen = self._unknown_by_claimant.get(self._canon_id(claimant))
            if not seen:
                return False
            while seen and now - seen[0] > _UNKNOWN_IDS_WINDOW_S:
                seen.popleft()
            return len(seen) > _UNKNOWN_IDS_PER_CLAIMANT

    def _age_refusal(self, rec: CompletedGrantRecord) -> str:
        """Retryable refusal reason for a record too old to cite (or of unknown age once old
        consumed entries have been forgotten), else ''."""
        if rec.schedule_pos > self.newest_schedule_pos:
            self.newest_schedule_pos = int(rec.schedule_pos)
        if self.retention_tokens <= 0:
            return ""
        if rec.schedule_pos <= 0:
            return "guard_retry_grant_age_unknown" if self._consumed_floor_pos > 0 else ""
        if rec.schedule_pos < max(self._consumed_floor_pos, self.newest_schedule_pos - self.retention_tokens // 2):
            return "guard_retry_grant_too_old"
        return ""

    @staticmethod
    def _malformed_citation(gids: Sequence[str], max_grants: int | None) -> str:
        """Refusal reason for a citation list that is refused before any lookup, else ''."""
        if len(gids) > MAX_GRANT_IDS_PER_OFFER:
            return f"guard_grant_ids_too_many:{len(gids)}>{MAX_GRANT_IDS_PER_OFFER}"
        if len(set(gids)) != len(gids):
            return "guard_grant_duplicate_in_offer"
        return ""

    def verify_trunk_grant_ids(
        self,
        identity: str,
        fragment_id: int,
        grant_ids: Sequence[str],
        *,
        claimed_tokens: int,
        claimed_steps: int,
        tokens_per_step: int = 4096,
        require_grant_ids: bool = False,
        cited_in_pass: dict[str, str] | None = None,
        offer_id: str = "",
        max_grants: int | None = None,
    ) -> GrantVerificationResult:
        """Verify an offer's grant_ids (or completed-grant balance) fail-closed.

        - If the control store is unavailable (or feed absent): fail closed with
          `retryable=True` (`guard_retry_grant_unavailable`) and NO strike!
        - If `grant_ids` are supplied: every grant must exist, belong to `identity`,
          be COMPLETED in the data authority, and NOT have been reused on `fragment_id`.
          Tokens and steps are taken strictly from the completed grant records.
        """
        cid = self._canon_id(identity)
        fid = int(fragment_id)
        tps = max(1, int(tokens_per_step))
        gids = tuple(str(g) for g in (grant_ids or ()) if str(g))

        if gids:
            # Refused before any lookup: too many ids, or one id cited more than once (each
            # citation would be counted again: the consumed set only changes after the merge).
            bad = self._malformed_citation(gids, max_grants)
            if bad:
                return GrantVerificationResult(ok=False, reason=bad, retryable=False)
            if max_grants is not None and len(gids) > int(max_grants):
                # The duplicate-window check compares an offer by the ONE block window it covers;
                # an offer covering several cannot be checked and earns no weight. Not struck: a
                # learner build that batches grants must stall loudly, not be quarantined.
                return GrantVerificationResult(
                    ok=False, reason="guard_retry_grant_one_window_per_offer", retryable=True,
                )
            if self._attached_store is None and not self.has_any_feed():
                return GrantVerificationResult(
                    ok=False, reason="guard_retry_grant_unavailable", retryable=True,
                )
            if self._unknown_flood(cid):
                return GrantVerificationResult(ok=False, reason="guard_grant_unknown_flood", retryable=False)

            auth_tokens = 0
            min_order = 0
            for gid in gids:
                if (gid, fid) in self._consumed_trunk_grants:
                    return GrantVerificationResult(
                        ok=False, reason=f"guard_grant_reused:{gid}", retryable=False,
                    )
                # Two offers of ONE merge pass citing the same grant: only the first counts.
                if cited_in_pass is not None and cited_in_pass.get(gid, str(offer_id)) != str(offer_id):
                    return GrantVerificationResult(
                        ok=False, reason=f"guard_grant_reused:{gid}", retryable=False,
                    )
                rec, store_ok = self._resolve_grant(gid, cid)
                if not store_ok:
                    return GrantVerificationResult(
                        ok=False, reason="guard_retry_grant_unavailable", retryable=True,
                    )
                if rec is None:
                    # No stored record names this grant for this claimant. One retire path of the
                    # grant lane leaves no durable record, so a single unknown id cannot be told
                    # from a forged one: refuse (no weight), retryable, no strike. A claimant
                    # that keeps citing NEW unknown ids is refused for good.
                    if self._unknown_flood(cid):
                        return GrantVerificationResult(ok=False, reason="guard_grant_unknown_flood", retryable=False)
                    return GrantVerificationResult(
                        ok=False, reason="guard_retry_grant_record_absent", retryable=True,
                    )
                if self._canon_id(rec.participant_id) != cid:
                    return GrantVerificationResult(
                        ok=False, reason=f"guard_grant_owner_mismatch:{gid}", retryable=False,
                    )
                if not rec.completed or rec.completed_tokens <= 0:
                    return GrantVerificationResult(
                        ok=False, reason=f"guard_grant_not_completed:{gid}", retryable=False,
                    )
                # Retention: the data authority prunes records older than the sealed window; a
                # citation older than half of it is refused before its record can disappear
                # under a round that cites it. Retryable, no strike.
                aged = self._age_refusal(rec)
                if aged:
                    return GrantVerificationResult(ok=False, reason=aged, retryable=True)
                auth_tokens += int(rec.completed_tokens)
                if rec.completion_order > 0:
                    min_order = rec.completion_order if min_order == 0 else min(min_order, rec.completion_order)

            auth_steps = max(1, auth_tokens // tps)
            if int(claimed_tokens) <= 0 or int(claimed_tokens) > auth_tokens:
                return GrantVerificationResult(
                    ok=False,
                    reason=f"guard_unverified_work:tokens_{claimed_tokens}>completed_{auth_tokens}",
                    retryable=False,
                )
            if int(claimed_steps) > auth_steps:
                return GrantVerificationResult(
                    ok=False,
                    reason=f"guard_unverified_work:steps_{claimed_steps}>completed_{auth_steps}",
                    retryable=False,
                )
            if cited_in_pass is not None:
                for gid in gids:
                    cited_in_pass[gid] = str(offer_id)
            return GrantVerificationResult(
                ok=True,
                auth_tokens=auth_tokens,
                auth_steps=auth_steps,
                completion_order=min_order,
                grant_ids=gids,
            )

        # No grant_ids supplied on the offer
        if self._attached_store is not None and (not self.has_synced or not self.store_available):
            self.refresh_from_attached_store(min_interval_s=0.0)
        if not self.store_available or not self.has_any_feed():
            return GrantVerificationResult(
                ok=False, reason="guard_retry_grant_unavailable", retryable=True,
            )
        if require_grant_ids:
            # An offer without grant ids earns no weight. It is not struck: a learner build that
            # does not send them yet must stall loudly, not be quarantined.
            return GrantVerificationResult(
                ok=False, reason="guard_retry_grant_id_missing", retryable=True,
            )
        # Fallback to authoritative balance / static scope
        ok_b, why_b = self.check_trunk(cid, fid, claimed_tokens, c_steps=claimed_steps)
        if not ok_b:
            return GrantVerificationResult(ok=False, reason=why_b, retryable=False)
        auth = self.authorized_trunk_work(cid, fid)
        if auth is not None:
            return GrantVerificationResult(
                ok=True,
                auth_tokens=min(int(claimed_tokens), int(auth[0])),
                auth_steps=min(int(claimed_steps), max(1, int(auth[1]))),
            )
        return GrantVerificationResult(
            ok=True, auth_tokens=int(claimed_tokens), auth_steps=max(1, int(claimed_steps)),
        )

    def verify_expert_grant_ids(
        self,
        identity: str,
        layer: int,
        expert: int,
        grant_ids: Sequence[str],
        *,
        claimed_assignments: int,
        require_grant_ids: bool = False,
    ) -> GrantVerificationResult:
        cid = self._canon_id(identity)
        lay, exp = int(layer), int(expert)
        gids = tuple(str(g) for g in (grant_ids or ()) if str(g))

        if gids:
            bad = self._malformed_citation(gids, None)
            if bad:
                return GrantVerificationResult(ok=False, reason=bad, retryable=False)
            if self._attached_store is None and not self.has_any_feed():
                return GrantVerificationResult(
                    ok=False, reason="guard_retry_grant_unavailable", retryable=True,
                )
            if self._unknown_flood(cid):
                return GrantVerificationResult(ok=False, reason="guard_grant_unknown_flood", retryable=False)
            auth_tokens = 0
            for gid in gids:
                if (gid, lay, exp) in self._consumed_expert_grants:
                    return GrantVerificationResult(ok=False, reason=f"guard_grant_reused:{gid}")
                rec, store_ok = self._resolve_grant(gid, cid)
                if not store_ok:
                    return GrantVerificationResult(
                        ok=False, reason="guard_retry_grant_unavailable", retryable=True,
                    )
                if rec is None:
                    if self._unknown_flood(cid):
                        return GrantVerificationResult(ok=False, reason="guard_grant_unknown_flood", retryable=False)
                    return GrantVerificationResult(
                        ok=False, reason="guard_retry_grant_record_absent", retryable=True,
                    )
                if self._canon_id(rec.participant_id) != cid:
                    return GrantVerificationResult(ok=False, reason=f"guard_grant_owner_mismatch:{gid}")
                if not rec.completed or rec.completed_tokens <= 0:
                    return GrantVerificationResult(ok=False, reason=f"guard_grant_not_completed:{gid}")
                # Same age rule as trunk offers (the consumed entries of older grants are forgotten).
                aged = self._age_refusal(rec)
                if aged:
                    return GrantVerificationResult(ok=False, reason=aged, retryable=True)
                auth_tokens += int(rec.completed_tokens)
            # Each completed token can route to an expert at most once -> assignment_count <= auth_tokens
            if int(claimed_assignments) <= 0 or int(claimed_assignments) > auth_tokens:
                return GrantVerificationResult(
                    ok=False,
                    reason=f"guard_unverified_work:assignments_{claimed_assignments}>grant_tokens_{auth_tokens}",
                )
            return GrantVerificationResult(
                ok=True, auth_tokens=auth_tokens, auth_steps=max(1, int(claimed_assignments)), grant_ids=gids,
            )

        if not self.store_available or not self.has_any_feed():
            return GrantVerificationResult(
                ok=False, reason="guard_retry_grant_unavailable", retryable=True,
            )
        if require_grant_ids:
            return GrantVerificationResult(ok=False, reason="guard_retry_grant_id_missing", retryable=True)
        ok_e, why_e = self.check_expert(cid, lay, exp, claimed_assignments)
        return GrantVerificationResult(ok=ok_e, reason=why_e)

    def revoke_identity(self, identity: str) -> None:
        cid = self._canon_id(identity)
        self._trunk.pop(cid, None)
        self._experts.pop(cid, None)
        for k in [k for k in self._trunk_completed if k[0] == cid]:
            del self._trunk_completed[k]
        for k in [k for k in self._wildcard_consumed if k[0] == cid]:
            del self._wildcard_consumed[k]
        for k in [k for k in self._expert_completed if k[0] == cid]:
            del self._expert_completed[k]

    def check_trunk(
        self,
        identity: str,
        fragment_id: int,
        c_tokens: int,
        *,
        c_steps: int | None = None,
    ) -> tuple[bool, str]:
        cid = self._canon_id(identity)
        fid = int(fragment_id)
        # 1. Prefer authoritative completed-grant balance if tracked for this (identity, fragment)
        auth = self.authorized_trunk_work(cid, fid)
        if auth is not None:
            avail_tok, avail_steps = auth
            if int(c_tokens) <= 0 or int(c_tokens) > avail_tok:
                return False, f"guard_unverified_work:tokens_{c_tokens}>completed_{avail_tok}"
            if c_steps is not None and avail_steps > 0 and int(c_steps) > avail_steps:
                return False, f"guard_unverified_work:steps_{c_steps}>completed_{avail_steps}"
            return True, ""

        # 2. Fallback to static grant scope map (unit tests / static grants)
        frags = self._trunk.get(cid)
        if frags is None or fid not in frags:
            return False, "guard_grant_scope:fragment_not_granted"
        cap = frags[fid]
        if cap is not None and int(c_tokens) > int(cap):
            return False, f"guard_tokens_exceeded:{c_tokens}>{cap}"
        return True, ""

    def check_expert(
        self,
        identity: str,
        layer: int,
        expert: int,
        assignment_count: int,
    ) -> tuple[bool, str]:
        cid = self._canon_id(identity)
        key = (cid, int(layer), int(expert))
        if key in self._expert_completed:
            avail = self._expert_completed[key]
            if int(assignment_count) <= 0 or int(assignment_count) > avail:
                return False, f"guard_unverified_work:assignments_{assignment_count}>completed_{avail}"
            return True, ""
        exps = self._experts.get(cid)
        ekey = (int(layer), int(expert))
        if exps is None or ekey not in exps:
            return False, "guard_grant_scope:expert_not_granted"
        cap = exps[ekey]
        if cap is not None and int(assignment_count) > int(cap):
            return False, f"guard_assignment_count_exceeded:{assignment_count}>{cap}"
        return True, ""

    def to_state_dict(self) -> dict[str, Any]:
        self.prune_consumed()
        return {
            "consumed_pos": {gid: int(pos) for gid, pos in sorted(self._consumed_pos.items()) if pos > 0},
            "newest_schedule_pos": int(self.newest_schedule_pos),
            "consumed_floor_pos": int(self._consumed_floor_pos),
            "trunk_completed": [
                {"id": k[0], "fid": k[1], "tokens": v[0], "steps": v[1]}
                for k, v in sorted(self._trunk_completed.items())
            ],
            "wildcard_consumed": [
                {"id": k[0], "fid": k[1], "tokens": v[0], "steps": v[1]}
                for k, v in sorted(self._wildcard_consumed.items())
            ],
            "expert_completed": [
                {"id": k[0], "layer": k[1], "expert": k[2], "assignments": v}
                for k, v in sorted(self._expert_completed.items())
            ],
            "credited_range_ids": sorted(self._credited_range_ids),
            "consumed_trunk_grants": [[gid, fid] for gid, fid in sorted(self._consumed_trunk_grants)],
            "consumed_expert_grants": [[gid, l, e] for gid, l, e in sorted(self._consumed_expert_grants)],
            "high_water_revision": int(self.high_water_revision),
            "aliases": {str(k): str(v) for k, v in sorted(self._aliases.items())},
        }

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        if not merge:
            self._trunk_completed.clear()
            self._wildcard_consumed.clear()
            self._expert_completed.clear()
            self._credited_range_ids.clear()
            self._consumed_trunk_grants.clear()
            self._consumed_expert_grants.clear()
            self._consumed_pos.clear()
            self._ingested_keys.clear()
            self._aliases.clear()
        for row in data.get("trunk_completed") or ():
            k = (str(row["id"]), int(row["fid"]))
            self._trunk_completed[k] = [max(0, int(row["tokens"])), max(0, int(row["steps"]))]
        for row in data.get("wildcard_consumed") or ():
            k = (str(row["id"]), int(row["fid"]))
            self._wildcard_consumed[k] = [max(0, int(row["tokens"])), max(0, int(row["steps"]))]
        for row in data.get("expert_completed") or ():
            k = (str(row["id"]), int(row["layer"]), int(row["expert"]))
            self._expert_completed[k] = max(0, int(row["assignments"]))
        for rid in data.get("credited_range_ids") or ():
            self._credited_range_ids.add(str(rid))
        for item in data.get("consumed_trunk_grants") or ():
            if len(item) == 2:
                self._consumed_trunk_grants.add((str(item[0]), int(item[1])))
        for item in data.get("consumed_expert_grants") or ():
            if len(item) == 3:
                self._consumed_expert_grants.add((str(item[0]), int(item[1]), int(item[2])))
        for gid, pos in (data.get("consumed_pos") or {}).items():
            self._consumed_pos[str(gid)] = max(int(pos), self._consumed_pos.get(str(gid), 0))
        for gid in {k[0] for k in self._consumed_trunk_grants} | {k[0] for k in self._consumed_expert_grants}:
            self._consumed_pos.setdefault(gid, 0)
        self.newest_schedule_pos = max(self.newest_schedule_pos, int(data.get("newest_schedule_pos", 0)))
        self._consumed_floor_pos = max(self._consumed_floor_pos, int(data.get("consumed_floor_pos", 0)))
        for ik in data.get("ingested_keys") or ():
            self._ingested_keys.add(str(ik))
        self.high_water_revision = max(self.high_water_revision, int(data.get("high_water_revision", 0)))
        for ak, av in (data.get("aliases") or {}).items():
            self._aliases[str(ak)] = str(av)


class IntakeRateLimiter:
    """Per-identity per-round and rolling 1-hour submission limiter."""

    def __init__(self, *, window_s: float = 3600.0) -> None:
        self._window_s = float(window_s)
        # (scope_key, identity) -> deque[timestamp_s]
        self._hourly: dict[tuple[str, str], deque[float]] = {}
        # (scope_key, round_id, identity) -> count
        self._per_round: dict[tuple[str, int, str], int] = {}
        # (scope_key, round_id, identity) -> count of valid router-capture replacements
        self._router_replacements_per_round: dict[tuple[str, int, str], int] = {}
        self._max_round_seen: dict[str, int] = {}

    def charge_round(self, *, scope: str, round_id: int, identity: str) -> None:
        """Charge one per-round slot (e.g. when a router-replacement offer fails post-rate-limit validation)."""
        rk = (scope, int(round_id), str(identity))
        self._per_round[rk] = self._per_round.get(rk, 0) + 1

    def check_and_record(
        self,
        *,
        scope: str,
        round_id: int,
        identity: str,
        max_per_round: int,
        max_per_hour: int,
        now_s: float | None = None,
        skip_round_cap: bool = False,
    ) -> tuple[bool, str]:
        t = time.monotonic() if now_s is None else float(now_s)
        sid = str(identity)

        # Prune old round counters to keep memory bounded
        prev_max = self._max_round_seen.get(scope, round_id)
        if round_id > prev_max:
            self._max_round_seen[scope] = round_id
            stale_cutoff = round_id - 8
            for k in [k for k in self._per_round if k[0] == scope and k[1] < stale_cutoff]:
                del self._per_round[k]
            for k in [k for k in self._router_replacements_per_round if k[0] == scope and k[1] < stale_cutoff]:
                del self._router_replacements_per_round[k]

        rk = (scope, int(round_id), sid)
        cur_r = self._per_round.get(rk, 0)
        # Always enforce cur_r < max_per_round so an already-capped identity cannot bypass via replacement.
        if cur_r >= int(max_per_round):
            return False, f"guard_round_cap:{cur_r}>={max_per_round}"
        if skip_round_cap:
            max_rep = max(16, int(max_per_round) * 8)
            cur_rep = self._router_replacements_per_round.get(rk, 0)
            if cur_rep >= max_rep:
                return False, f"guard_round_cap:router_replacements={cur_rep}>={max_rep}"

        relay_b = (scope, sid)
        dq = self._hourly.get(relay_b)
        if dq is None:
            dq = deque()
            self._hourly[relay_b] = dq
        cutoff = t - self._window_s
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= int(max_per_hour):
            return False, f"guard_hourly_cap:{len(dq)}>={max_per_hour}"

        if skip_round_cap:
            self._router_replacements_per_round[rk] = self._router_replacements_per_round.get(rk, 0) + 1
        else:
            self._per_round[rk] = cur_r + 1
        dq.append(t)
        return True, ""


def cap_cohort_weight_shares(
    weights: Mapping[str, float],
    *,
    max_share: float,
    min_cohort_for_cap: int = 4,
) -> dict[str, float]:
    """Iteratively cap every identity's share of total cohort weight to `<= max_share`.

    Preserves exact relative ordering of uncapped contributors while guaranteeing
    that no single identity can dominate a cohort (`w_i / sum(w) <= max_share`)
    once `len(weights) >= max(min_cohort_for_cap, ceil(1 / max_share))`.
    """
    out = {k: max(0.0, float(v)) for k, v in weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    n = len(out)
    if n < min_cohort_for_cap or max_share >= 1.0 or max_share <= 0.0:
        return out
    eff_cap = max(float(max_share), 1.0 / n)
    if eff_cap >= 1.0 - 1e-12:
        return out

    # Water-filling projection onto {0 <= w_i <= c * sum(w)}:
    # At most n iterations; each fixes any key above the cap.
    capped: dict[str, float] = {}
    free: dict[str, float] = dict(out)
    for _ in range(n):
        if not free:
            break
        n_cap = len(capped)
        if n_cap * eff_cap >= 1.0 - 1e-12:
            # All remaining must share equally
            break
        free_sum = sum(free.values())
        if free_sum <= 0.0:
            break
        # If n_cap entries each have share eff_cap, remaining total share is (1 - n_cap * eff_cap),
        # so total = free_sum / (1 - n_cap * eff_cap) and cap_val = eff_cap * total.
        total = free_sum / (1.0 - n_cap * eff_cap)
        cap_val = eff_cap * total
        over = [k for k, v in free.items() if v > cap_val * (1.0 + 1e-12)]
        if not over:
            for k in capped:
                capped[k] = cap_val
            free.update(capped)
            return free
        for k in over:
            capped[k] = cap_val
            del free[k]
    # Fallback uniform if everyone hit the cap
    avg = sum(out.values()) / n
    return {k: avg for k in out}


class YoungIdentityRamp:
    """Layer 5 influence ramp for young identities (COORDINATOR_DIRECTION.md).

    Brand-new identities start at `initial_weight_scale` (default 0.10) and
    ramp linearly to `1.0` over `ramp_rounds` accepted rounds (attested
    identities may optionally start faster via `attested_bonus_rounds`).
    """

    def __init__(self, *, ramp_rounds: int = 10, initial_weight_scale: float = 0.10) -> None:
        self.ramp_rounds = max(0, int(ramp_rounds))
        self.initial_weight_scale = min(1.0, max(0.01, float(initial_weight_scale)))
        self._accepted_rounds: dict[str, int] = {}
        self._seen_rounds: dict[str, set[int]] = {}

    def record_accepted(self, identity: str, *, bonus: int = 1, round_id: int | None = None) -> int:
        """Credit at most ONCE per `(identity, round_id)` so 24 fragments in 1 round = 1 credit (H3 fix)."""
        sid = str(identity)
        if round_id is not None:
            rid = int(round_id)
            seen = self._seen_rounds.setdefault(sid, set())
            if rid in seen:
                return self._accepted_rounds.get(sid, 0)
            seen.add(rid)
            if len(seen) > 128:
                self._seen_rounds[sid] = set(sorted(seen)[-64:])
        # Most recently accepted last; past the cap the identity accepted longest ago is
        # forgotten (it is then young again).
        self._accepted_rounds[sid] = self._accepted_rounds.pop(sid, 0) + max(1, int(bonus))
        while len(self._accepted_rounds) > _MAX_RAMP_IDENTITIES:
            old = next(iter(self._accepted_rounds))
            del self._accepted_rounds[old]
            self._seen_rounds.pop(old, None)
        return self._accepted_rounds[sid]

    def accepted_rounds(self, identity: str) -> int:
        return self._accepted_rounds.get(str(identity), 0)

    def young_at(self, accepted_rounds: int) -> bool:
        return self.ramp_rounds > 0 and int(accepted_rounds) < self.ramp_rounds

    def scale_at(self, accepted_rounds: int) -> float:
        """The weight scale of an identity with this many earlier accepted rounds."""
        if self.ramp_rounds <= 0:
            return 1.0
        n = int(accepted_rounds)
        if n >= self.ramp_rounds:
            return 1.0
        frac = float(n) / float(self.ramp_rounds)
        return self.initial_weight_scale + (1.0 - self.initial_weight_scale) * frac

    def is_young(self, identity: str) -> bool:
        return self.young_at(self.accepted_rounds(identity))

    def weight_scale(self, identity: str) -> float:
        return self.scale_at(self.accepted_rounds(identity))

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "accepted_rounds": {str(k): int(v) for k, v in sorted(self._accepted_rounds.items())},
            "seen_rounds": {str(k): sorted(int(r) for r in v)[-64:] for k, v in sorted(self._seen_rounds.items())},
        }

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        raw = data.get("accepted_rounds")
        if not isinstance(raw, Mapping):
            return
        if not merge:
            self._accepted_rounds.clear()
            self._seen_rounds.clear()
        for k, v in raw.items():
            sk = str(k)
            iv = max(0, int(v))
            if merge:
                self._accepted_rounds[sk] = max(self._accepted_rounds.get(sk, 0), iv)
            else:
                self._accepted_rounds[sk] = iv
        for k, rlist in (data.get("seen_rounds") or {}).items():
            sk = str(k)
            s = {int(r) for r in (rlist or ())}
            if merge and sk in self._seen_rounds:
                self._seen_rounds[sk] |= s
            else:
                self._seen_rounds[sk] = s


def cap_young_cohort_weight_share(
    weights: Mapping[str, float],
    *,
    young_keys: set[str],
    max_young_share: float,
) -> dict[str, float]:
    """Cap the COMBINED cohort weight of all young identities to `<= max_young_share`.

    Only applies when at least one mature (non-young) identity is present so
    bootstrap / round-0 cohorts where every participant is new are never zeroed.
    """
    out = {k: max(0.0, float(v)) for k, v in weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    if not out or not young_keys or max_young_share >= 1.0 or max_young_share <= 0.0:
        return out
    young_sum = sum(v for k, v in out.items() if k in young_keys)
    mature_sum = sum(v for k, v in out.items() if k not in young_keys)
    if young_sum <= 0.0 or mature_sum <= 0.0:
        return out
    total = young_sum + mature_sum
    if young_sum / total <= max_young_share + 1e-12:
        return out
    # Scale young weights down so new_young / (new_young + mature_sum) == max_young_share
    target_young = (max_young_share / (1.0 - max_young_share)) * mature_sum
    scale = target_young / young_sum
    for k in out:
        if k in young_keys:
            out[k] *= scale
    return out


def _check_csrc_packet_values_and_sparsity(
    contrib: wire.Contribution,
    *,
    view: Any,
    policy: UpdateGuardsPolicy,
    expected_density: float | None,
    scale_mult: float = 1.0,
    is_debt: bool = False,
) -> tuple[bool, str, float, float]:
    """O(size) check on a decoded CSRC Contribution.

    Returns `(ok, reason, effective_l2_norm, max_abs)`.
    """
    sq_total = 0.0
    max_abs = 0.0
    bs = int(contrib.block_size)
    if not np.all(np.isfinite(contrib.summary)):
        return False, "guard_nonfinite:summary", 0.0, 0.0

    for ki, ck in enumerate(contrib.keys):
        pkt = ck.fresh
        if pkt is None:
            continue
        vals = pkt.values
        scales = pkt.scales
        if not np.all(np.isfinite(scales)) or bool(np.any(scales < 0)):
            return False, "guard_nonfinite:scales", 0.0, 0.0
        if not np.all(np.isfinite(vals)):
            return False, "guard_nonfinite:values", 0.0, 0.0

        # Strict hq4 domain [-7, 7]: reject illegal int4 -8 nibble
        if policy.enforce_strict_codec_range and int(contrib.value_bits) == 4:
            if int(vals.min()) < -7 or int(vals.max()) > 7:
                return False, "guard_codec_range:hq4_out_of_[-7,7]", 0.0, 0.0

        # Sparsity & index validity against expected density
        if policy.enforce_sparsity_bounds and pkt.sparse:
            k = int(pkt.k)
            if k < 1 or k > bs:
                return False, f"guard_sparsity:invalid_k_{k}", 0.0, 0.0
            if pkt.indices is not None:
                if int(pkt.indices.max()) >= bs:
                    return False, "guard_sparsity:index_oob", 0.0, 0.0
            if expected_density is not None and expected_density > 0.0 and not is_debt:
                exp_k = max(1, int(math.ceil(bs * float(expected_density))))
                tol_k = max(2, int(math.ceil(exp_k * (1.0 + policy.density_tolerance))))
                if k > tol_k:
                    return False, f"guard_sparsity:k_{k}>max_{tol_k}", 0.0, 0.0
        elif policy.enforce_sparsity_bounds and (not pkt.sparse) and expected_density is not None and not is_debt:
            # Dense packet sent when sparse schedule was expected (except small/dense-marked avg keys)
            if expected_density < 0.5 and ck.numel > bs and int(ck.lane) == wire.LANE_NORMAL:
                return False, "guard_sparsity:unexpected_dense_rda", 0.0, 0.0

        # Compute exact O(nnz) max_abs and L2 norm with scale_mult applied
        # Per-block max abs = max(|vals[b]|) * scales[b] * scale_mult
        abs_vals = np.abs(vals.astype(np.float32))
        b_max = abs_vals.max(axis=1) * scales.astype(np.float32) * float(scale_mult)
        if not np.all(np.isfinite(b_max)):
            return False, "guard_nonfinite:scaled_overflow", 0.0, 0.0
        k_max = float(b_max.max()) if b_max.size else 0.0
        if k_max > max_abs:
            max_abs = k_max
        if k_max > policy.max_elem_abs:
            return False, f"guard_elem_abs:{k_max:.3g}>{policy.max_elem_abs:.3g}", 0.0, max_abs

        # Exact sum of squares in float64 without allocating full dense tensor
        row_sq = np.sum(abs_vals.astype(np.float64) ** 2, axis=1)
        scaled_sq = row_sq * (scales.astype(np.float64) * float(scale_mult)) ** 2
        if not np.all(np.isfinite(scaled_sq)):
            return False, "guard_nonfinite:sq_overflow", 0.0, max_abs
        sq_total += float(np.sum(scaled_sq))

    eff_norm = math.sqrt(max(sq_total, 0.0))
    if not math.isfinite(eff_norm):
        return False, "guard_nonfinite:eff_norm", 0.0, max_abs
    return True, "", eff_norm, max_abs


def check_trunk_offer_intake(
    env: Envelope,
    lanes_bytes: Mapping[tuple[str, str], bytes],
    views: Mapping[str, Any],
    policy: UpdateGuardsPolicy,
    *,
    head_version: int,
    expected_density: float | None = None,
    grant_registry: GrantScopeRegistry | None = None,
    rate_limiter: IntakeRateLimiter | None = None,
    identity: str | None = None,
    now_s: float | None = None,
    decoded_contribs: Mapping[tuple[str, str], wire.Contribution] | None = None,
    base_pub: torch.Tensor | None = None,
    skip_round_cap: bool = False,
) -> GuardVerdict:
    """Run all cheap O(size) intake guards (2a, 2b, 2f) on one trunk offer."""
    ident = str(env.node_id) if identity is None else str(identity)

    # 2f. Staleness check (version lag)
    lag = int(head_version) - int(env.version)
    if lag < 0:
        return GuardVerdict.reject(f"guard_stale:future_version_{env.version}>{head_version}")
    if lag > int(policy.max_version_lag):
        return GuardVerdict.reject(f"guard_stale:lag_{lag}>{policy.max_version_lag}")

    # 2b. Token cap & authoritative grant verification
    grant_details: dict[str, Any] = {}
    if policy.max_tokens_per_round_cap > 0 and int(env.c_tokens) > int(policy.max_tokens_per_round_cap):
        return GuardVerdict.reject(
            f"guard_tokens_exceeded:{env.c_tokens}>{policy.max_tokens_per_round_cap}"
        )
    if policy.enforce_grant_scope and grant_registry is not None:
        gids = tuple(getattr(env, "grant_ids", ()) or ())
        gv = grant_registry.verify_trunk_grant_ids(
            ident,
            int(env.fragment_id),
            gids,
            claimed_tokens=int(env.c_tokens),
            claimed_steps=int(env.c_steps),
            tokens_per_step=int(policy.tokens_per_step),
            require_grant_ids=bool(policy.require_grant_ids),
        )
        if not gv.ok:
            return GuardVerdict.reject(gv.reason, details={"retryable": bool(gv.retryable)})
        grant_details = {
            "auth_tokens": int(gv.auth_tokens),
            "auth_steps": int(gv.auth_steps),
            "grant_completion_order": int(gv.completion_order),
            "grant_ids": list(gv.grant_ids),
        }

    # 2f. Per-identity round & hourly submission caps
    rate_scope = f"trunk:f{int(env.fragment_id)}"
    if rate_limiter is not None:
        ok_r, why_r = rate_limiter.check_and_record(
            scope=rate_scope,
            round_id=int(env.version),
            identity=ident,
            max_per_round=policy.max_submissions_per_round,
            max_per_hour=policy.max_submissions_per_hour,
            now_s=now_s,
            skip_round_cap=bool(skip_round_cap),
        )
        if not ok_r:
            return GuardVerdict.reject(why_r)

    def _reject_after_rate(reason: str) -> GuardVerdict:
        # An invalid router-replacement offer does NOT earn the per-round cap exemption:
        # charge the per-round counter so invalid replacement floods hit guard_round_cap.
        if skip_round_cap and rate_limiter is not None:
            rate_limiter.charge_round(scope=rate_scope, round_id=int(env.version), identity=ident)
        return GuardVerdict.reject(reason)

    # 2a + 2b. Per-lane finiteness, strict codec range, sparsity, g_norm/e_norm integrity
    lane_norms: dict[str, float] = {}
    max_elem_seen = 0.0
    for lp in env.lanes:
        cls = lp.cls
        if not (math.isfinite(lp.g_norm) and lp.g_norm >= 0.0):
            return _reject_after_rate(f"guard_nonfinite:g_norm_{cls}")
        if not (math.isfinite(lp.e_norm) and lp.e_norm >= 0.0):
            return _reject_after_rate(f"guard_nonfinite:e_norm_{cls}")

        fresh_b = lanes_bytes.get((cls, "fresh"), b"")
        debt_b = lanes_bytes.get((cls, "debt"), b"")
        view = views.get(cls)

        if cls == router_avg.FAMILY:
            try:
                vals = router_avg.validate_packet(env, fresh_b, view).float().reshape(-1)
            except Exception as exc:
                return _reject_after_rate(f"guard_router_invalid:{exc}")
            if not bool(torch.isfinite(vals).all()):
                return _reject_after_rate("guard_nonfinite:router_vals")
            m_abs = float(vals.abs().max().item()) if vals.numel() else 0.0
            if m_abs > policy.max_elem_abs:
                return _reject_after_rate(f"guard_elem_abs:router_{m_abs:.3g}>{policy.max_elem_abs:.3g}")
            if base_pub is not None:
                # C4 fix: record DISPLACEMENT norm (same quantity as publish_router_mean), never snapshot norm!
                pub_f = base_pub.detach().cpu().float().reshape(-1)
                if pub_f.numel() == vals.numel():
                    disp = vals - pub_f
                    lane_norms[cls] = f64_norm(disp)
            max_elem_seen = max(max_elem_seen, m_abs)
            continue

        # Physical upper bound from granted/completed steps & sealed inner LR schedule (zero history needed)
        phys_bound: float | None = None
        if policy.physical_inner_lr > 0.0 and view is not None:
            p_count = int(getattr(view, "numel", 0) or sum(getattr(view, "numels", (1,))))
            eff_steps = int(grant_details.get("auth_steps") or max(1, int(env.c_steps)))
            if "auth_steps" not in grant_details and grant_registry is not None:
                auth_work = grant_registry.authorized_trunk_work(ident, int(env.fragment_id))
                if auth_work is not None and auth_work[1] > 0:
                    eff_steps = min(eff_steps, int(auth_work[1]))
            # Sealed physical_window_steps: the update an offer carries is the learner's whole window since
            # the fragment's last install; the steps it claims are those of the one grant it cites.
            eff_steps = max(eff_steps, int(getattr(policy, "physical_window_steps", 0) or 0))
            phys_bound = physical_update_norm_bound(
                c_steps=eff_steps,
                param_count=p_count,
                inner_lr=policy.physical_inner_lr,
                safety=policy.physical_norm_safety,
                floor=policy.norm_floor,
            )

        # CSRC frame (rda / avg)
        if cls == CLS_RDA:
            # Fix critical g_norm bypass: bound g_norm BEFORE merge!
            if lp.g_norm > policy.max_g_norm:
                return GuardVerdict.reject(f"guard_g_norm:{lp.g_norm:.3g}>{policy.max_g_norm:.3g}")
            if phys_bound is not None and lp.g_norm > phys_bound:
                return GuardVerdict.reject(f"guard_physical_norm:{lp.g_norm:.3g}>{phys_bound:.3g}")
            # Fix e_norm blowup DoS: bound e_norm / max(g_norm, 1e-6) and physical cap
            e_ratio = lp.e_norm / e_norm_reference(lp.g_norm, policy)
            if lp.e_norm > 0.0 and e_ratio > policy.max_e_norm_ratio:
                return GuardVerdict.reject(f"guard_e_norm_ratio:{e_ratio:.3g}>{policy.max_e_norm_ratio:.3g}")
            if phys_bound is not None and lp.e_norm > phys_bound * policy.max_e_norm_ratio:
                return GuardVerdict.reject(
                    f"guard_physical_e_norm:{lp.e_norm:.3g}>{phys_bound * policy.max_e_norm_ratio:.3g}"
                )

        contrib = (
            decoded_contribs.get((cls, "fresh"))
            if decoded_contribs is not None
            else None
        )
        if contrib is None:
            try:
                contrib = wire.decode_contribution(fresh_b)
            except Exception as exc:
                return GuardVerdict.reject(f"guard_csrc_decode:{exc}")

        is_unit = bool(getattr(view, "is_unit_domain", cls == CLS_RDA))
        scale_mult = float(lp.g_norm) if is_unit else 1.0
        ok_p, why_p, eff_norm, m_abs = _check_csrc_packet_values_and_sparsity(
            contrib,
            view=view,
            policy=policy,
            expected_density=(expected_density if cls == CLS_RDA else None),
            scale_mult=scale_mult,
            is_debt=False,
        )
        if not ok_p:
            return GuardVerdict.reject(why_p)

        # Recomputed payload norm checked against physical bound (covers both unit-domain & non-unit avg)
        if phys_bound is not None and eff_norm > phys_bound:
            return GuardVerdict.reject(f"guard_physical_norm:{cls}_{eff_norm:.3g}>{phys_bound:.3g}")
        if not is_unit and eff_norm > policy.max_g_norm:
            return GuardVerdict.reject(f"guard_payload_norm:{cls}_{eff_norm:.3g}>{policy.max_g_norm:.3g}")

        # Consistency check on unit-domain packet: unscaled norm should be <= g_norm_consistency
        if is_unit and lp.g_norm > 0.0:
            raw_norm = eff_norm / max(lp.g_norm, 1e-12)
            if raw_norm > policy.g_norm_consistency:
                return GuardVerdict.reject(
                    f"guard_g_norm_inconsistent:unit_norm_{raw_norm:.3g}>{policy.g_norm_consistency:.3g}"
                )

        lane_norms[cls] = eff_norm
        max_elem_seen = max(max_elem_seen, m_abs)

        if debt_b:
            d_contrib = (
                decoded_contribs.get((cls, "debt"))
                if decoded_contribs is not None
                else None
            )
            if d_contrib is None:
                try:
                    d_contrib = wire.decode_contribution(debt_b)
                except Exception as exc:
                    return GuardVerdict.reject(f"guard_csrc_debt_decode:{exc}")
            ok_d, why_d, debt_norm, d_abs = _check_csrc_packet_values_and_sparsity(
                d_contrib,
                view=view,
                policy=policy,
                expected_density=None,
                scale_mult=1.0,
                is_debt=True,
            )
            if not ok_d:
                return GuardVerdict.reject(why_d)
            debt_cap = min(policy.max_g_norm, phys_bound) if phys_bound is not None else policy.max_g_norm
            if debt_norm > debt_cap:
                return GuardVerdict.reject(f"guard_debt_norm:{debt_norm:.3g}>{debt_cap:.3g}")
            max_elem_seen = max(max_elem_seen, d_abs)

    primary_norm = lane_norms.get(CLS_RDA, lane_norms.get(CLS_AVG, lane_norms.get(router_avg.FAMILY, 0.0)))
    det: dict[str, Any] = {"lane_norms": lane_norms, "max_elem_abs": max_elem_seen}
    if grant_details:
        det.update(grant_details)
    return GuardVerdict.allow(
        effective_norm=primary_norm,
        details=det,
    )


def check_expert_evidence_intake(
    artifact: Any,
    policy: UpdateGuardsPolicy,
    *,
    current_version: int | None = None,
    grant_registry: GrantScopeRegistry | None = None,
    rate_limiter: IntakeRateLimiter | None = None,
    identity: str | None = None,
    now_s: float | None = None,
    decoded_row: torch.Tensor | None = None,
    participant_pubkeys: Mapping[str, bytes] | None = None,
    authenticated_identity: str | None = None,
) -> GuardVerdict:
    """Run all cheap O(size) intake guards (2a, 2b, 2f) on one FederatedHeadEvidence artifact."""
    man = artifact.manifest
    ident = str(man.composer_id) if identity is None else str(identity)

    # 2a-pre. Decode factor row once so signature check binds exact payload bytes BEFORE
    # charging rate-limiter or reputation against `composer_id` (prevents framing!).
    row = decoded_row
    if row is None:
        try:
            row = artifact.decode_factor_row()
        except Exception as exc:
            return GuardVerdict.reject(
                f"guard_expert_decode:{exc}",
                details={"unauthenticated": bool(policy.require_signed_expert_evidence)},
            )

    if policy.require_signed_expert_evidence:
        if authenticated_identity is not None:
            if str(authenticated_identity) != ident:
                return GuardVerdict.reject(
                    "guard_unauthenticated:identity_mismatch",
                    details={"unauthenticated": True},
                )
        else:
            if not participant_pubkeys:
                return GuardVerdict.reject(
                    "guard_retry_pubkey_feed_unavailable",
                    details={"unauthenticated": True, "retryable": True, "no_strike": True},
                )
            expected_pub = participant_pubkeys.get(ident)
            if expected_pub is None:
                return GuardVerdict.reject(
                    f"guard_unauthenticated:unknown_participant_{ident}",
                    details={"unauthenticated": True},
                )
            row_bytes = row.detach().cpu().numpy().tobytes()
            sig_meta = getattr(artifact, "sender_signature", None)
            ok_sig, why_sig = verify_expert_evidence_signature(
                man,
                row_bytes=row_bytes,
                signature_meta=sig_meta,
                expected_pubkey=expected_pub,
            )
            if not ok_sig:
                return GuardVerdict.reject(why_sig, details={"unauthenticated": True})

    # 2b. Unauthenticated anchor_reset and bogus multiplicity/participants guard
    if (
        bool(getattr(man, "anchor_reset", False))
        and not policy.allow_unauthenticated_anchor_reset
        and not policy.require_signed_expert_evidence
    ):
        return GuardVerdict.reject("guard_anchor_reset:unauthenticated")

    # 2b. Assignment count cap (prevents 10^8 weight hijack)
    ac = int(getattr(man, "assignment_count", 0))
    if ac < 0 or ac > int(policy.max_assignment_count_cap):
        return GuardVerdict.reject(
            f"guard_assignment_count:{ac}>{policy.max_assignment_count_cap}"
        )

    layer_id = int(getattr(man.key, "layer_index", getattr(man.key, "layer", 0)))
    expert_id = int(getattr(man.key, "expert_id", getattr(man.key, "expert_index", getattr(man.key, "expert", 0))))

    # 2b. Grant scope verification (fail-closed retryable with NO strike when store unavailable)
    if policy.enforce_grant_scope and grant_registry is not None and authenticated_identity is None:
        # (When the owner's evidence authenticator ran, it already checked the cited grants
        # against the data authority's records for the authenticated participant.)
        egids = tuple(getattr(man, "grant_ids", ()) or ())
        gv = grant_registry.verify_expert_grant_ids(
            ident,
            layer_id,
            expert_id,
            egids,
            claimed_assignments=ac,
            require_grant_ids=bool(policy.require_grant_ids),
        )
        if not gv.ok:
            return GuardVerdict.reject(gv.reason, details={"retryable": bool(gv.retryable)})

    # 2f. Staleness check
    if current_version is not None:
        lag = int(current_version) - int(man.base_version)
        if lag < 0:
            return GuardVerdict.reject(f"guard_stale:future_version_{man.base_version}>{current_version}")
        if lag > int(policy.max_version_lag):
            return GuardVerdict.reject(f"guard_stale:lag_{lag}>{policy.max_version_lag}")

    # 2f. Per-identity rate caps
    if rate_limiter is not None:
        ok_r, why_r = rate_limiter.check_and_record(
            scope=f"expert:l{layer_id}e{expert_id}",
            round_id=int(man.base_version),
            identity=ident,
            max_per_round=policy.max_submissions_per_round,
            max_per_hour=policy.max_submissions_per_hour,
            now_s=now_s,
        )
        if not ok_r:
            return GuardVerdict.reject(why_r)

    # 2a. Finiteness + factor max_abs (stops 1e20 B@A overflow bombs)
    row_f = row.float()
    if not bool(torch.isfinite(row_f).all()):
        return GuardVerdict.reject("guard_nonfinite:expert_factor_row")
    m_abs = float(row_f.abs().max().item()) if row_f.numel() else 0.0
    if m_abs > policy.max_expert_factor_abs:
        return GuardVerdict.reject(
            f"guard_factor_abs:{m_abs:.3g}>{policy.max_expert_factor_abs:.3g}"
        )
    row_norm = f64_norm(row_f)
    return GuardVerdict.allow(
        effective_norm=row_norm,
        details={"factor_norm": row_norm, "max_elem_abs": m_abs},
    )


def check_ternary_codes_range(codes: torch.Tensor) -> tuple[bool, str]:
    """Verify ternary expert codes lie strictly in {-1, 0, 1}."""
    if codes.dtype != torch.int8:
        return False, f"guard_dtype:ternary_codes_{codes.dtype}"
    if codes.numel() == 0:
        return True, ""
    lo = int(codes.min().item())
    hi = int(codes.max().item())
    if lo < -1 or hi > 1:
        return False, f"guard_codec_range:ternary_[{lo},{hi}]"
    return True, ""
