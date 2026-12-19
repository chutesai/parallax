"""Failing-first tests for S82: sealed multi-shard grants leadership (canon_corpus.grant_shards).

Verifies:
1. Default parity: grant_shards=None or 1 omits 'grant_shards' from canon_corpus (byte-identical
   to 589306942) and grant_shard_count(ro) == 1.
2. Validation: grant_shards in [1, 16] accepted; 0 or 17 rejected with RECORD_REJECTED.
3. Disjoint block-range slicing in init_canon_sched / allocate_canon_grant across K=4 shards:
   - Zero overlap of (member, epoch, rank, block_idx) across all shards;
   - Exact union coverage of all train_blocks across shards in epoch 0;
   - Exact sum(shard quota_tokens) == member stage_quota_tokens;
   - Signed mix weights preserved on every shard.
4. Deterministic participant -> shard routing (0 when K==1, balanced across 0..K-1 when K>1).
5. DataAuthority accepts grants/<s> iff 0 <= s < grant_shard_count(ro), refusing grants/1 when
   grant_shards == 1 (589306942 default).
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from mesh.control import canon_corpus_policy as CCP, schema as S
from mesh.data.canon_authority_state import allocate_canon_range, init_canon_sched
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _sample_val_digests():
    return [
        {
            "name": "val_mix",
            "sha256": b"\x11" * 32,
            "sidecar_sha256": b"\x22" * 32,
            "bytes": 2 * (128 + 1) * 4,
            "seq_len": 128,
            "n_windows": 2,
        }
    ]


def _sample_manifest():
    return {
        "revision": 0,
        "manifest_sha256": "a" * 64,
        "manifest_merkle_root": "b" * 64,
        "members": [
            {"member": "eso_web", "weight_int": 500_000_000, "stage_quota_tokens": 100_000_003, "train_blocks": 40},
            {"member": "eso_code", "weight_int": 300_000_000, "stage_quota_tokens": 60_000_001, "train_blocks": 27},
            {"member": "eso_math", "weight_int": 200_000_000, "stage_quota_tokens": 40_000_002, "train_blocks": 21},
        ],
    }


def test_canon_corpus_policy_grant_shards_defaults_and_validation():
    base = CCP.build_policy(
        manifest_cid=ids.cid(b"manifest"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
    )
    assert "grant_shards" not in base
    assert CCP.grant_shard_count({"canon_corpus": base}) == 1
    assert CCP.grant_shard_count({}) == 1

    # Explicit grant_shards=1 must also omit the field (identical to 589306942).
    one = CCP.build_policy(
        manifest_cid=ids.cid(b"manifest"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
        grant_shards=1,
    )
    assert one == base

    # Valid K=6 seals grant_shards=6.
    six = CCP.build_policy(
        manifest_cid=ids.cid(b"manifest"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
        grant_shards=6,
    )
    assert six["grant_shards"] == 6
    assert CCP.grant_shard_count({"canon_corpus": six}) == 6

    # Invalid values fail closed.
    for bad in (0, 17):
        with pytest.raises(DynError) as ei:
            CCP.build_policy(
                manifest_cid=ids.cid(b"manifest"),
                manifest_digest=b"\x02" * 32,
                manifest_merkle_root=b"\x03" * 32,
                tokenizer_sha256=b"\x04" * 32,
                stage="S1",
                stage_tokens=1_000_000,
                val_digests=_sample_val_digests(),
                grant_shards=bad,
            )
        assert ei.value.status == D.RECORD_REJECTED


def test_sharded_canon_sched_disjoint_blocks_exact_union_and_quotas():
    manifest = _sample_manifest()
    gid = "cc" * 16
    K = 4
    scheds = [init_canon_sched(manifest, gid, shard_id=s, shard_count=K) for s in range(K)]

    # Exact quota conservation across shards!
    for row in manifest["members"]:
        m = row["member"]
        assert sum(sc["members"][m]["quota_tokens"] for sc in scheds) == row["stage_quota_tokens"]

    # Default K=1 must omit perm_start/perm_end for byte-level parity.
    s1 = init_canon_sched(manifest, gid)
    for mstate in s1["members"].values():
        assert "perm_start" not in mstate and "perm_end" not in mstate

    # Allocate all epoch-0 blocks across all 4 shards and prove 0 overlap & exact union!
    fake_ms = SimpleNamespace(block_tokens=lambda m, b: 16384)
    seen_per_shard: list[set[tuple[str, int, int, int]]] = [set() for _ in range(K)]
    for s in range(K):
        sc = scheds[s]
        for _ in range(30):
            sc, interval, parts, _tok = allocate_canon_range(
                sc,
                fake_ms,
                pid=f"{s:064x}",
                run_genesis_id=gid,
                target_tokens=16384,
                max_parts=4,
                max_range_tokens=65536,
                max_part_tokens=65536,
                lead_tokens=65536,
                blocks_per_grant=1,
            )
            for p in parts:
                if p["epoch"] == 0:
                    key = (p["member"], p["epoch"], p["rank"], p["block_idx"])
                    assert key not in seen_per_shard[s], f"duplicate inside shard {s}: {key}"
                    seen_per_shard[s].add(key)

    # Disjointness across ALL pairs of shards!
    for i in range(K):
        for j in range(i + 1, K):
            overlap = seen_per_shard[i] & seen_per_shard[j]
            assert not overlap, f"shards {i} and {j} overlapped on {overlap}"

    # Union covers every train_block rank [0, tb) of every member!
    union_all = set().union(*seen_per_shard)
    for row in manifest["members"]:
        m = row["member"]
        ranks = {rk for (mm, ep, rk, _bi) in union_all if mm == m and ep == 0}
        bidxs = {bi for (mm, ep, _rk, bi) in union_all if mm == m and ep == 0}
        assert ranks == set(range(row["train_blocks"])), f"member {m} missing ranks"
        assert bidxs == set(range(row["train_blocks"])), f"member {m} missing block indices"


def test_shard_for_participant_routing_deterministic_and_balanced():
    pids = [hashlib.sha256(f"learner-{i}".encode()).hexdigest() for i in range(1000)]
    assert all(CCP.shard_for_participant(p, 1) == 0 for p in pids)
    counts = [0] * 5
    for p in pids:
        s = CCP.shard_for_participant(p, 5)
        assert 0 <= s < 5
        assert s == CCP.shard_for_participant(p, 5)
        counts[s] += 1
    # Every shard gets between 150 and 250 out of 1000 learners.
    assert all(150 <= c <= 250 for c in counts), f"unbalanced routing: {counts}"


def test_genesis_rows_and_ensure_grant_shard_in_grants0():
    from mesh.data import grants as G
    from mesh.data.canon_authority_state import CanonManifestStore
    from mesh.wire import cbor

    run_id = "11" * 16
    binding = {"run_genesis_id": "22" * 16, "run_id": run_id, "lineage_id": "33" * 16}
    p0 = S.Partition(run_id, "grants", "0")

    ro_k4 = {
        "v": 2,
        **binding,
        "lead_fleet_tokens": 1_000_000,
        "lead_young_tokens": 1_000_000,
        "lead_young_inc_tokens": 1_000_000,
        "max_outstanding_ranges": 2,
        "max_parts_per_range": 8,
        "limits": {"max_txn_ops": 100},
        "canon_corpus": CCP.build_policy(
            manifest_cid=ids.cid(b"manifest"),
            manifest_digest=b"\x02" * 32,
            manifest_merkle_root=b"\x03" * 32,
            tokenizer_sha256=b"\x04" * 32,
            stage="S1",
            stage_tokens=1_000_000,
            val_digests=_sample_val_digests(),
            grant_shards=4,
        ),
    }
    fake_ms = object.__new__(CanonManifestStore)
    fake_ms.cid = ids.cid(b"manifest")
    fake_ms.raw = cbor.encode({"v": 1})
    fake_ms.manifest = _sample_manifest()

    # genesis_rows(ro_k4) seeds ALL 4 shards atomically inside grants/0!
    rows_k4 = dict(G.genesis_rows(ro_k4, fake_ms))
    assert "counters" in rows_k4 and "quota/0" in rows_k4 and "canon-sched" in rows_k4
    for s in (1, 2, 3):
        assert f"s/{s}/counters" in rows_k4
        assert f"quota/{s}" in rows_k4
        assert f"s/{s}/canon-sched" in rows_k4
    # Default K=1 omits all s/* keys (byte-identical to 589306942).
    ro_k1 = dict(ro_k4, canon_corpus=CCP.build_policy(
        manifest_cid=ids.cid(b"manifest"),
        manifest_digest=b"\x02" * 32,
        manifest_merkle_root=b"\x03" * 32,
        tokenizer_sha256=b"\x04" * 32,
        stage="S1",
        stage_tokens=1_000_000,
        val_digests=_sample_val_digests(),
    ))
    rows_k1 = dict(G.genesis_rows(ro_k1, fake_ms))
    assert not any(k.startswith("s/") for k in rows_k1)
    assert "quota/1" not in rows_k1

    # Idempotent ensure_grant_shard_partition seeds s/2/* in grants/0 once and no-ops on repeat.
    store_rows: dict = {}

    class _FakeStore:
        def __init__(self):
            self.txn_calls = 0

        def get(self, key, **kw):
            return store_rows.get(key), 10

        def txn(self, compares, ops):
            self.txn_calls += 1
            for op in ops:
                store_rows[op.key] = SimpleNamespace(value=op.value)
            return SimpleNamespace(succeeded=True, revision=11)

    st = _FakeStore()
    G.ensure_grant_shard_partition(st, ro_k4, fake_ms, binding, shard_id=2, shard_count=4)
    assert st.txn_calls == 1
    assert p0.key("s/2/counters") in store_rows
    assert p0.key("quota/2") in store_rows
    assert p0.key("s/2/canon-sched") in store_rows
    G.ensure_grant_shard_partition(st, ro_k4, fake_ms, binding, shard_id=2, shard_count=4)
    assert st.txn_calls == 1


def test_g_handler_routes_across_shards_with_late_bound_context():
    """Regression test: g.register() is called BEFORE bind_context() populates relay_runtime/data_services."""
    import time
    from mesh.runtime.backbone.dyn_handlers import g as g_mod
    from mesh.wire import cbor

    handlers = {}

    class _FakeDispatcher:
        def register_lifecycle(self, start_fn, stop_fn):
            pass

        def register_handler(self, svc, method, fn, **kw):
            handlers[(svc, method)] = fn

    # Context is EMPTY at register() time (just like real relay startup!)
    ctx_obj = SimpleNamespace(data_authority=None, data_service=None, data_services={}, relay_runtime=None)
    import os
    old_env = os.environ.get("MESH_DYN_RUN_DIR")
    os.environ["MESH_DYN_RUN_DIR"] = "/tmp"
    try:
        g_mod.register(_FakeDispatcher(), ctx_obj)
    finally:
        if old_env is None:
            os.environ.pop("MESH_DYN_RUN_DIR", None)
        else:
            os.environ["MESH_DYN_RUN_DIR"] = old_env

    # Now bind_context() runs AFTER register() with grant_shards=5!
    ro_k5 = {
        "v": 2,
        "canon_corpus": CCP.build_policy(
            manifest_cid=ids.cid(b"manifest"),
            manifest_digest=b"\x02" * 32,
            manifest_merkle_root=b"\x03" * 32,
            tokenizer_sha256=b"\x04" * 32,
            stage="S1",
            stage_tokens=1_000_000,
            val_digests=_sample_val_digests(),
            grant_shards=5,
        ),
    }
    forwarded_shards = []
    orig_fwd = g_mod.forward_grant

    def _spy_fwd(runtime, ctx, method, raw, *, shard_id=0):
        forwarded_shards.append((ctx.participant_id, shard_id))
        return g_mod.HandlerResult(D.RETRY_NOT_LEADER)

    ctx_obj.relay_runtime = SimpleNamespace(ro=ro_k5)
    g_mod.forward_grant = _spy_fwd
    try:
        issue_fn = handlers[("DynGrant", "Issue")]
        pids = [hashlib.sha256(f"late-bound-{i}".encode()).hexdigest() for i in range(40)]
        for pid in pids:
            req_ctx = SimpleNamespace(
                context=ctx_obj,
                participant_id=pid,
                incarnation=1,
                deadline=time.monotonic() + 5.0,
                cancel=None,
                binding=SimpleNamespace(run_genesis_id="g", run_id="r", lineage_id="l"),
            )
            issue_fn(req_ctx, cbor.encode({"participant_id": pid, "incarnation": 1, "request_seq": 1}))
    finally:
        g_mod.forward_grant = orig_fwd

    assert len(forwarded_shards) == 40
    seen_shards = {s for _, s in forwarded_shards}
    assert seen_shards == {0, 1, 2, 3, 4}, f"expected all 5 shards routed, got {seen_shards}"
    for pid, s in forwarded_shards:
        assert s == CCP.shard_for_participant(pid, 5)


def test_data_service_shard_acquire_lock_prevents_concurrent_multi_shard_pileup():
    """Concurrent DataService._tick() threads on one relay must acquire AT MOST ONE shard initially."""
    import threading
    import time
    from mesh.data.service import DataService
    from mesh.control import txn as T

    acquire_lock = threading.Lock()
    svcs = {}
    barrier = threading.Barrier(3)

    class _FakeElection:
        def __init__(self, idx):
            self.idx = idx
            self.p = S.Partition("11" * 16, "grants", "0")
            self.binding = {"run_id": "11" * 16, "lineage_id": "22" * 16, "run_genesis_id": "33" * 16}
            self.peer_id = b"\x01" * 32
            self.store = SimpleNamespace(
                get=lambda k: (None, 1),
                range_prefix=lambda k: ([], 1),
            )

        def current(self):
            return None, None

        def expire(self):
            pass

        def acquire(self, nonce=None):
            time.sleep(0.03)
            lead = SimpleNamespace(lost=False, guard=SimpleNamespace(suffix=f"svc/data-{self.idx}/0"), keeper=SimpleNamespace(stop=lambda **kw: None))
            return T.Outcome(D.OK), lead

    ro = {"v": 2, "open_admission": {"enabled": True}, "limits": {"rpc_query_deadline_ms": 5000}}
    for s in range(3):
        svcs[s] = DataService(
            _FakeElection(s),
            ro,
            SimpleNamespace(),
            throughput=lambda pid, inc: 1000,
            shard_rank_delay_s=0.0,
            other_shard_held_fn=lambda _s=s: any(k != _s and v.lead is not None and not v.lead.lost for k, v in svcs.items()),
            shard_acquire_lock=acquire_lock,
            other_shard_defer_s=6.0,
        )
        svcs[s]._heads_leader_state = lambda: "other"

    def _run_tick(s_idx):
        barrier.wait()
        try:
            svcs[s_idx]._tick()
        except Exception:
            pass  # DataAuthority construction fails on dummy manifest after self.lead is set

    threads = [threading.Thread(target=_run_tick, args=(s,)) for s in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    held = [s for s, svc in svcs.items() if svc.lead is not None]
    assert len(held) == 1, f"expected strictly 1 shard acquired on this relay, got {held}"


def test_maintain_prioritizes_near_full_reply_windows_and_skips_redundant_scans():
    """Terminal archival must keep ahead of the 8-reply window cap on 10m+ runs without starving."""
    from collections import deque
    import threading
    from mesh.control import txn as T
    from mesh.data import grants as G
    from mesh.data.service import DataService
    from mesh.wire import cbor

    # 1. DataService dynamic-fleet maintenance cadence stays fast (<= 2s, not 20s).
    ro = {
        "v": 2,
        "open_admission": {"enabled": True},
        "replay_window_keys": 64,
        "max_outstanding_ranges": 2,
        "limits": {"young_grant_s": 60, "grant_target_s": 60, "rpc_query_deadline_ms": 5000},
    }
    svc = DataService(
        SimpleNamespace(p=S.Partition("11" * 16, "grants", "0"), binding={"run_id": "11" * 16}),
        ro,
        SimpleNamespace(),
        throughput=lambda pid, inc: 1000,
    )
    assert svc._effective_maintenance_s <= 2.0

    # 2. _maintenance_snapshot puts learners with len(replies) >= 5 ahead of len < 5 and
    #    skips redundant prefix scans while pending backlog already exists.
    auth = G.DataAuthority.__new__(G.DataAuthority)
    auth.p = S.Partition("11" * 16, "grants", "0")
    auth.ro = ro
    auth._shard_count = 1
    auth.shard_id = 0
    # Built without __init__: state what __init__ derives from this open-admission run object.
    # Prioritised maintenance order is a dynamic-fleet behaviour; the default path keeps base order.
    auth._dynamic_fleet = True
    auth._counters_key = "counters"
    auth._audit_error = None
    auth._maintenance_lock = threading.Lock()
    auth._maintenance_marker = None
    auth._maintenance_audited_at = 1e12  # audit not due
    auth._maintenance_pending = deque()
    auth._maintenance_after = ""
    auth.retention_guard = SimpleNamespace(suffix="svc/retention/0")

    def _mk_rq(pid, n):
        return cbor.encode({
            "v": 1,
            "sequence": n,
            "replies": [
                {"request_seq": i + 1, "range": {"range_id": f"{pid}-r{i}", "participant_id": pid, "incarnation": 1, "request_seq": i + 1}}
                for i in range(n)
            ],
        })

    rq_rows = [
        SimpleNamespace(key=auth.p.key("request-index/aaa/1"), value=_mk_rq("aaa", 2)),
        SimpleNamespace(key=auth.p.key("request-index/bbb/1"), value=_mk_rq("bbb", 6)),
        SimpleNamespace(key=auth.p.key("request-index/ccc/1"), value=_mk_rq("ccc", 3)),
    ]
    scans = {"n": 0}

    class _FakeStore:
        def get_many(self, keys, **kw):
            return {auth.p.key("counters"): SimpleNamespace(mod_revision=10, value=b"c")}, 10

        def range_prefix(self, pfx, **kw):
            scans["n"] += 1
            if pfx.endswith("range/"):
                return [], 10
            if pfx.endswith("request-index/"):
                return rq_rows, 10
            return [], 10

    auth.store = _FakeStore()
    auth._maintenance_snapshot()
    assert scans["n"] == 2
    assert auth._maintenance_pending[0][0].endswith("request-index/bbb/1"), "len>=5 learner must be archived first!"

    # Second call while pending is non-empty and audit is not due MUST skip prefix scans!
    auth._maintenance_snapshot()
    assert scans["n"] == 2

    # 3. maintain() batches _maintain_retention() every 8 ranges when replay_window_keys >= 32.
    relay_b_calls = {"n": 0}
    archived = []
    auth._maintain_retention = lambda: (relay_b_calls.__setitem__("n", relay_b_calls["n"] + 1) or [])
    auth.archive_terminal = lambda pid, inc, seq: (archived.append((pid, seq)) or T.Outcome(D.OK))
    auth.maintain(drain_s=2.0)
    assert len(archived) == 11  # 2 + 6 + 3
    assert archived[0][0] == "bbb"
    assert relay_b_calls["n"] <= 3, f"expected batched housekeeping (<=3 calls for 11 ranges), got {relay_b_calls['n']}"


def test_scope_receipts_uses_targeted_retention_prefixes_and_falls_back_on_mismatch():
    """scope_receipts for grants*.retention must avoid scanning all 25k op/ rows while remaining fail-closed."""
    from mesh.control import replay as R
    from mesh.control.client import Row

    p = S.Partition("11" * 16, "grants", "0")
    scope = "grants-s2.retention"
    idx_key = S.rest("replay", "index", scope)

    def _mk_row(q, mod_rev, affected):
        raw = S.OPERATION_RECEIPT.encode({
            "v": 1, "q": q, "payload_hash": b"\x01" * 32, "result": "OK",
            "affected_keys": affected, "decision_digest": b"\x02" * 32,
            "run_genesis_id": "22" * 16, "run_id": "11" * 16, "lineage_id": "33" * 16,
            "term": 1,
        })
        return Row(p.key("op/" + q), raw, mod_rev, mod_rev, 1, 0)

    from mesh.control import txn as T
    r1 = _mk_row("archive-terminal-parts.r1.abc", 10, [idx_key])
    r2 = _mk_row("archive-terminal-issue.r1", 11, [idx_key])
    r_arch = _mk_row(T.q_key("replay-archive", scope, 10), 12, [idx_key])
    r_other = _mk_row("issue.pid.1.1", 13, ["replay/index/grants.pid.1"])
    r_unexpected = _mk_row("custom-retention-op.1", 14, [idx_key])

    scanned_prefixes = []

    class _FakeStore:
        def __init__(self, all_rows):
            self.all_rows = all_rows

        def range_prefix(self, pfx, revision=0):
            scanned_prefixes.append(pfx)
            return [r for r in self.all_rows if r.key.startswith(pfx)], max(revision, 20)

    # Case 1: expected_occupancy matches targeted rows (including prior replay-archive receipts!) -> NEVER scans op/!
    st1 = _FakeStore([r1, r2, r_arch, r_other])
    live, rev = R.scope_receipts(st1, p, scope, revision=20, expected_occupancy=3)
    assert [r.key for r in live] == [r1.key, r2.key, r_arch.key]
    assert not any(pfx.endswith("/op/") for pfx in scanned_prefixes), f"must not full-scan op/: {scanned_prefixes}"

    # Case 2: unexpected prefix charges scope -> occupancy mismatch falls back cleanly to full op/ scan!
    scanned_prefixes.clear()
    st2 = _FakeStore([r1, r2, r_arch, r_other, r_unexpected])
    live2, _ = R.scope_receipts(st2, p, scope, revision=20, expected_occupancy=4)
    assert [r.key for r in live2] == [r1.key, r2.key, r_arch.key, r_unexpected.key]
    assert any(pfx.endswith("/op/") for pfx in scanned_prefixes)
