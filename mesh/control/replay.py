"""T-63 (Stage 1 form, C-RC2-16): bounded replay windows by archiving closed receipts in quorum pages.

A0-18 charges every ``op/<q>`` receipt to its scope's ReplayIndex window (N-24). Without T-63 a
single-writer stream (heads, quorum, controls, auth cohorts, relays) stops once its window fills.
This module moves the OLDEST live receipts of one scope into immutable-content archive pages and
returns their slots, in one conjunction per chunk:

- archive pages are quorum values at ``replay/archive/<bucket>/<page>`` (bucket = first 2 bytes of
  SHA-256(q), page = 8-digit decimal), each the canonical ``iarray(q)`` of ``{q, receipt, revision}``
  (``receipt`` = the original OperationReceipt bytes, ``revision`` = its commit revision), at most
  ``ARCHIVE_PAGE_BYTES``. A full page is never rewritten; the next page is created (Z);
- every archived ``op/q`` is C-09 compared and deleted in the SAME transaction that writes its
  archive entry, so the receipt is always readable (live or archived) at every revision: A0-15
  original results survive (``txn.get_receipt`` / ``txn.archived_receipt``);
- the ReplayIndex advances: ``occupancy -= k`` (+1 for this effect's own receipt),
  ``retired_sequence_floor += k``, ``archive_cid`` = CID of ``[previous archive_cid, chunk]`` (a hash
  chain committing to every archived chunk), ``term + 1``;
- preconditions: the scope has no reserved slots (no workflow in flight), and the live receipts that
  name ``replay/index/<scope>`` number exactly ``occupancy`` (each charged one slot: the S1 archivable
  scope proof). Anything else refuses without effect.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from typing import Callable

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus

from . import schema as S
from . import txn as T
from .client import Cmp, Delete, EtcdControlStore, Row, StoreError, prefix_end

log = logging.getLogger(__name__)
_ARCHIVE_PRUNE_LOCK = threading.Lock()
_ARCHIVE_PRUNE_CURSORS: weakref.WeakKeyDictionary[EtcdControlStore, dict[str, str]] = weakref.WeakKeyDictionary()
_ARCHIVE_PRUNE_LOGGED = False
DEFAULT_ARCHIVE_PRUNE_RETAIN_REVS = 20000
# Sealed relay_tier_policy.services_archive_prune_retain_revs of the run this process serves (None: not
# sealed). Set once by the relay runtime from its verified run object; no environment variable.
_SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN: int | None = None


def set_sealed_archive_prune(retain_revs: int | None) -> None:
    """Sealed selection of the services archive pruning: housekeeping-only pages older than
    ``retain_revs`` store revisions are deleted by the heads service's housekeeping. ``None``: not sealed."""
    global _SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN
    _SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN = int(retain_revs) if retain_revs else None


def set_sealed_archive_prune_from_run(run_object) -> None:
    tier = run_object.get("relay_tier_policy") if isinstance(run_object, dict) else None
    value = tier.get("services_archive_prune_retain_revs") if isinstance(tier, dict) else None
    set_sealed_archive_prune(value if type(value) is int and value > 0 else None)
DEFAULT_ARCHIVE_PRUNE_BATCH = 32

ARCHIVE_CHUNK = 10          # receipts per T-63 conjunction: 3 ops each + up to 3 per page, under max_txn_ops
ARCHIVE_THRESHOLD = 2       # archive once occupancy reaches live_window // ARCHIVE_THRESHOLD


def _targeted_op_prefixes_for_scope(p: S.Partition, scope: str) -> tuple[str, ...] | None:
    """Narrow op/ prefix hints for high-volume grants partition scopes.

    Always cross-checked against ``idx['occupancy']`` by the caller; any mismatch
    falls back cleanly to the full ``op/`` scan so correctness is strictly identical.
    """
    if p.domain != "grants":
        return None
    if scope == "grants.retention" or (scope.startswith("grants-s") and scope.endswith(".retention")):
        return ("op/archive-terminal-", "op/archive-part.", "op/replay-archive.")
    if scope.startswith("svc."):
        svc = scope[4:]
        if svc:
            return (f"op/elect.{svc}.", f"op/release.{svc}.", f"op/expire.{svc}.", "op/replay-archive.")
    return None


def scope_receipts(
    store: EtcdControlStore,
    p: S.Partition,
    scope: str,
    revision: int = 0,
    *,
    expected_occupancy: int | None = None,
) -> tuple[list[Row], int]:
    """Live receipts charged to ``scope`` (they name its index in ``affected_keys``), oldest first."""
    idx = S.rest("replay", "index", scope)
    hints = _targeted_op_prefixes_for_scope(p, scope)
    if hints is not None and expected_occupancy is not None:
        mine: list[Row] = []
        seen_keys: set[str] = set()
        rev = revision
        for pfx in hints:
            rows_h, r_h = store.range_prefix(p.key(pfx), revision=rev)
            if rev == 0:
                rev = r_h
            for r in rows_h:
                if r.key in seen_keys:
                    continue
                seen_keys.add(r.key)
                if idx in S.OPERATION_RECEIPT.decode(r.value)["affected_keys"]:
                    mine.append(r)
        if len(mine) == expected_occupancy:
            return sorted(mine, key=lambda r: (r.mod_revision, r.key)), rev
    rows, rev = store.range_prefix(p.key("op/"), revision=revision)
    mine = [r for r in rows if idx in S.OPERATION_RECEIPT.decode(r.value)["affected_keys"]]
    return sorted(mine, key=lambda r: (r.mod_revision, r.key)), rev


def _page_key(bucket: str, n: int) -> str:
    return S.rest("replay", "archive", bucket, f"{n:08d}")


def archive(store: EtcdControlStore, p: S.Partition, scope: str, *, guard: T.ElectionGuard, binding: dict,
            live_window: int, service: str = "retention", force: bool = False,
            supported_policy_versions=(1,)) -> T.Outcome:
    """Archive up to ARCHIVE_CHUNK oldest receipts of ``scope`` (no-op below the threshold unless ``force``)."""
    versions = S.supported_versions(supported_policy_versions)
    idx_suffix = S.rest("replay", "index", scope)
    idx_row, rev = store.get(p.key(idx_suffix))
    if idx_row is None:
        return T.Outcome(DynStatus.OK, rev, "NOOP", detail="scope has no index")
    idx = S.REPLAY_INDEX.decode(idx_row.value)
    if (idx['live_window'] != live_window or idx['scope'] != scope
            or idx['source_lineage'] != binding['lineage_id']):
        return T.Outcome(DynStatus.REFUSED_POLICY, rev, detail='replay archive scope/window/lineage differs')
    if not force and idx["occupancy"] < live_window // ARCHIVE_THRESHOLD:
        return T.Outcome(DynStatus.OK, rev, "NOOP", detail="window below the archive threshold")
    if idx["reserved_slots"]:
        return T.Outcome(DynStatus.REFUSED_STATE, rev, detail="scope has reserved slots (workflow in flight)")
    live, rev = scope_receipts(store, p, scope, revision=rev, expected_occupancy=idx["occupancy"])
    if len(live) != idx["occupancy"]:
        return T.Outcome(DynStatus.REFUSED_STATE, rev,
                         detail=f"scope {scope}: {len(live)} live receipts != occupancy {idx['occupancy']}")
    if not live:
        return T.Outcome(DynStatus.OK, rev, "NOOP", detail="nothing to archive")
    for k in range(min(ARCHIVE_CHUNK, len(live)), 0, -1):
        plan = _plan(store, p, scope, live[:k], idx, idx_row, idx_suffix, rev, guard, binding, service, versions)
        r = T.read(store, p, [*plan["reads"], "route"])
        try:
            tx = T.apply_enablement(plan["build"](r), r)
            tx.check_budget()
        except T.LimitExceeded:
            continue                      # a smaller oldest-prefix chunk may fit the sealed limits
        except T.Refuse as ref:
            return T.Outcome(ref.status, r.revision, detail=ref.detail)
        except DynError as exc:
            return T.Outcome(exc.status, r.revision, detail=str(exc))
        return T.commit(store, p, q=plan["q"], phash=plan["phash"], read_suffixes=plan["reads"], build=plan["build"],
                        classify=lambda rr: DynStatus.REFUSED_PREDECESSOR)
    return T.Outcome(DynStatus.REFUSED_LIMIT, rev, detail=f"scope {scope}: no archive chunk fits the sealed limits")


def _plan(store, p, scope, chunk, idx, idx_row, idx_suffix, rev, guard, binding, service, versions=(1,)) -> dict:
    """One archive conjunction for exactly ``chunk`` (the oldest receipts); identity derived from it."""
    if not chunk:
        raise ValueError("empty chunk")
    entries = [{"q": S.OPERATION_RECEIPT.decode(r.value)["q"], "receipt": r.value, "revision": r.mod_revision}
               for r in chunk]
    buckets = sorted({T.archive_bucket(e["q"]) for e in entries})
    pages: dict[str, tuple[str, Row | None]] = {}
    for b in buckets:
        arch_pfx = p.key(S.rest("replay", "archive", b)) + "/"
        try:
            rows, _ = store.range_prefix(arch_pfx, revision=rev, keys_only=True)
        except TypeError:
            rows, _ = store.range_prefix(arch_pfx, revision=rev)
        last = rows[-1] if rows else None
        n = int(last.key.rsplit("/", 1)[1]) if last else 0
        pages[b] = (_page_key(b, n), last)
    new_floor = idx["retired_sequence_floor"] + len(chunk)
    q = T.q_key("replay-archive", scope, new_floor)
    phash = T.payload_hash({"scope": scope, "first": entries[0]["q"], "count": len(entries), **S.binding_of(binding)})
    chunk_bytes = cbor.encode(cbor.sorted_iarray(entries, ("q",)))
    reads = [idx_suffix, "policy", *[S.Partition.suffix_of(p, r.key) for r in chunk],
             *[k for k, _ in pages.values()]]

    def build(r: T.Reads) -> T.Txn:
        cur = r.decoded(idx_suffix, S.REPLAY_INDEX)
        if cur is None or cur != idx or r.get(idx_suffix).mod_revision != idx_row.mod_revision:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "replay index moved; re-plan")
        tx = T.Txn(p)
        tx.lineage(binding)
        tx.leader(guard, service=service)
        tx.policy(r.get("policy"), supported_versions=versions)
        policy = r.decoded('policy', S.POLICY_COPIES)
        if policy['v'] == 2 and (S.binding_of(policy) != S.binding_of(binding)
                or cur['live_window'] != policy['limits']['replay_window_keys']):
            raise T.Refuse(DynStatus.REFUSED_POLICY, 'retention policy binding/window differs')
        tx.row(idx_suffix, r.get(idx_suffix))
        for row in chunk:
            suf = S.Partition.suffix_of(p, row.key)
            if r.get(suf) is None or r.get(suf).value != row.value:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, f"{suf} moved; re-plan")
            tx.row(suf, r.get(suf))
            tx.delete(suf)
        for b in buckets:
            key, last = pages[b]
            add = [e for e in entries if T.archive_bucket(e["q"]) == b]
            cur_page = T.decode_archive_page(r.get(key).value) if r.get(key) is not None else []
            merged = cbor.encode(cbor.sorted_iarray(cur_page + add, ("q",)))
            if r.get(key) is not None and len(merged) > T.ARCHIVE_PAGE_BYTES:
                key = _page_key(b, int(key.rsplit("/", 1)[1]) + 1)       # page full: open the next one (Z)
                merged = cbor.encode(cbor.sorted_iarray(add, ("q",)))
                tx.absent(key)
            elif r.get(key) is None:
                tx.absent(key)
            else:
                tx.row(key, r.get(key))
            # C-RC2-16: a page holds at most ARCHIVE_PAGE_BYTES, except a page holding exactly one entry
            # (bounded by the value cap, enforced by put()).
            if len(merged) > T.ARCHIVE_PAGE_BYTES and len(add) + len(cur_page if r.get(key) is not None else []) > 1:
                raise T.LimitExceeded(f"archive page {key} would hold {len(merged)} bytes")
            tx.put(key, merged)
        tx.put(idx_suffix, S.REPLAY_INDEX.encode(dict(
            cur, term=cur["term"] + 1, occupancy=cur["occupancy"] - len(chunk) + 1,
            retired_sequence_floor=new_floor,
            archive_cid=ids.cid(cbor.encode([cur["archive_cid"], chunk_bytes])))))
        tx.receipt(q, phash, "OK", binding)
        return tx

    return {"q": q, "phash": phash, "reads": reads, "build": build}


_GRANTS_ARCHIVE_PRUNE_LOGGED = False


def services_archive_prune_enabled() -> bool:
    """Kill switch for pruning aged housekeeping-only services/0/replay/archive/* pages (default OFF)."""
    global _ARCHIVE_PRUNE_LOGGED
    raw = os.environ.get("MESH_SERVICES_ARCHIVE_PRUNE", "0").strip().lower()
    enabled = raw not in ("0", "false", "no", "off", "")
    sealed = _SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN
    if sealed is not None and "MESH_SERVICES_ARCHIVE_PRUNE" not in os.environ:
        enabled = True          # sealed services_archive_prune_retain_revs; a variable that is set still decides
    if not _ARCHIVE_PRUNE_LOGGED:
        _ARCHIVE_PRUNE_LOGGED = True
        log.info(
            "SERVICES_ARCHIVE_PRUNE enabled=%s retain_revs=%d",
            int(enabled),
            _services_archive_prune_retain(),
        )
    return enabled


def _services_archive_prune_retain() -> int:
    """The retention in store revisions: the variable when it is set, else the sealed value, else the default."""
    raw = os.environ.get("MESH_SERVICES_ARCHIVE_PRUNE_RETAIN_REVS")
    if raw is not None:
        return int(raw)
    if _SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN is not None:
        return int(_SEALED_SERVICES_ARCHIVE_PRUNE_RETAIN)
    return DEFAULT_ARCHIVE_PRUNE_RETAIN_REVS


def grants_archive_prune_enabled() -> bool:
    """Kill switch for pruning aged housekeeping-only grants/0/replay/archive/* pages (default OFF)."""
    global _GRANTS_ARCHIVE_PRUNE_LOGGED
    raw = os.environ.get("MESH_GRANTS_ARCHIVE_PRUNE", "0").strip().lower()
    enabled = raw not in ("0", "false", "no", "off", "")
    if not _GRANTS_ARCHIVE_PRUNE_LOGGED:
        _GRANTS_ARCHIVE_PRUNE_LOGGED = True
        log.info(
            "GRANTS_ARCHIVE_PRUNE enabled=%s retain_revs=%d",
            int(enabled),
            int(os.environ.get("MESH_SERVICES_ARCHIVE_PRUNE_RETAIN_REVS", str(DEFAULT_ARCHIVE_PRUNE_RETAIN_REVS))),
        )
    return enabled


def prune_housekeeping_archive(
    store: EtcdControlStore,
    p: S.Partition,
    *,
    guard: T.ElectionGuard,
    is_housekeeping: Callable[[str], bool],
    retain_revisions: int | None = None,
    batch_size: int = DEFAULT_ARCHIVE_PRUNE_BATCH,
    scan_limit: int = 64,
    enabled_fn: Callable[[], bool] | None = None,
) -> int:
    """Delete up to ``batch_size`` aged housekeeping-only ``replay/archive/*`` pages in O(1) per tick.

    Safety invariants:
    - Only deletes pages whose ``mod_revision <= current_rev - retain_revisions``.
    - Only deletes a page when EVERY entry in the page satisfies ``is_housekeeping(entry['q'])``.
    - Guarded by leader election ``guard`` and per-key ``MOD == row.mod_revision`` compares,
      so any concurrent append to a page aborts the delete cleanly.
    - Writes no new ``op/`` receipt, so pruning cannot generate more archive keys.
    """
    check_enabled = services_archive_prune_enabled if enabled_fn is None else enabled_fn
    if not check_enabled():
        return 0
    retain = (
        (_services_archive_prune_retain() if enabled_fn is None
         else int(os.environ.get("MESH_SERVICES_ARCHIVE_PRUNE_RETAIN_REVS", str(DEFAULT_ARCHIVE_PRUNE_RETAIN_REVS))))
        if retain_revisions is None
        else int(retain_revisions)
    )
    retain = max(1, retain)
    arch_prefix = p.key("replay/archive/")
    end_b = prefix_end(arch_prefix.encode())
    with _ARCHIVE_PRUNE_LOCK:
        cmap = _ARCHIVE_PRUNE_CURSORS.get(store)
        start_key = cmap.get(arch_prefix, arch_prefix) if cmap is not None else arch_prefix

    try:
        rows, cur_rev, more, _ = store.range(
            start_key,
            end_b,
            limit=max(1, int(scan_limit)),
        )
    except StoreError:
        return 0

    next_cursor = (rows[-1].key + "\x00") if (more and rows) else arch_prefix
    with _ARCHIVE_PRUNE_LOCK:
        cmap = _ARCHIVE_PRUNE_CURSORS.get(store)
        if cmap is None:
            cmap = {}
            _ARCHIVE_PRUNE_CURSORS[store] = cmap
        cmap[arch_prefix] = next_cursor

    if cur_rev <= retain or not rows:
        return 0
    cutoff_rev = cur_rev - retain

    eligible: list[Row] = []
    limit_del = max(1, int(batch_size))
    for row in rows:
        if row.mod_revision > cutoff_rev:
            continue
        try:
            entries = T.decode_archive_page(row.value)
        except DynError:
            continue
        if entries and all(isinstance(e.get("q"), str) and is_housekeeping(e["q"]) for e in entries):
            eligible.append(row)
            if len(eligible) >= limit_del:
                break

    if not eligible:
        return 0

    lead_key = p.key(guard.suffix)
    compares = [
        Cmp(lead_key, "MOD", "EQUAL", guard.leader_revision),
        Cmp(lead_key, "LEASE", "EQUAL", guard.lease_id),
        *(Cmp(r.key, "MOD", "EQUAL", r.mod_revision) for r in eligible),
    ]
    ops = [Delete(r.key) for r in eligible]
    try:
        res = store.txn(compares, ops)
    except StoreError as exc:
        log.warning("prune_housekeeping_archive txn failed prefix=%s err=%s", arch_prefix, exc)
        return 0
    if res.succeeded:
        from . import heads as _heads
        evicted = _heads.evict_archive_cache_keys(store, [r.key for r in eligible])
        log.info(
            "ARCHIVE_PRUNE_DELETED prefix=%s deleted=%d cache_evicted=%d rev=%d",
            arch_prefix,
            len(eligible),
            evicted,
            res.revision,
        )
        return len(eligible)
    return 0
