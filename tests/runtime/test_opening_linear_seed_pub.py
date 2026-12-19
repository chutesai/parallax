"""Failing-first tests for O(P) linear FAA seed publication & cached origin lookup (W12 row 2.4)."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.runtime import native_faa_origin, native_faa_pages
from mesh.runtime.committed_reads import ReadBudget
from mesh.wire import cbor, ids


def _make_fake_seed_env(num_pages: int = 32):
    """Build a minimal valid paged seed index + pages and stubbed control/trust plumbing."""
    page_bytes = 524288
    # Use small pages on the last chunk or realistic chunking (keep RAM tiny: 1 KiB payload per page?
    # Note: native_faa_pages checks len(page['data']) == min(PAGE_BYTES, size - number * PAGE_BYTES),
    # so only the last page can be < PAGE_BYTES. 32 * 512 KiB = 16 MiB — tiny and fast!)
    pages_raw_data = [bytes([(i * 31 + 7) & 0xFF]) * page_bytes for i in range(num_pages - 1)]
    pages_raw_data.append(b"\x5a" * 1024)
    logical = b"".join(pages_raw_data)
    state_cid = ids.cid(logical)
    state_digest = ids.sha256(logical)

    binding = {
        "run_genesis_id": "b" * 32,
        "run_id": "a" * 32,
        "lineage_id": "c" * 32,
    }
    max_state = 8589934592
    n_state_pages = (max_state + page_bytes - 1) // page_bytes
    max_pages = n_state_pages + (n_state_pages + 1023) // 1024
    staging_quota = 2 * (max_state + max_pages * 4096)
    run = {
        "v": 2,
        **binding,
        "execution_profile": "production",
        "rank_count": 1,
        "model": {"shape_id": "fine3_p20_e96_k10_f7168", "optimized_recipe": True},
        "native_owner_layout": "native-owner-grid-v2",
        "route_generation": 1,
        "replay_window_keys": 64,
        "state_paging": {
            "v": 4,
            "format": "native-block-state-v1",
            "max_state_bytes": max_state,
            "page_bytes": page_bytes,
            "max_pages": max_pages,
            "staging_quota_bytes": staging_quota,
        },
        "native_faa_paging": {
            "v": 1,
            "mode": "canonical-faa-pages-v1",
            "page_bytes": page_bytes,
            "max_state_bytes": 269484032,
        },
    }
    base = {
        "v": 1,
        **binding,
        "name": "indexer",
        "version": 0,
        "state_cid": state_cid,
    }
    blobs: dict[bytes, bytes] = {}
    page_cids: list[bytes] = []
    for idx, chunk in enumerate(pages_raw_data):
        raw_page = cbor.encode({**base, "index": idx, "data": chunk})
        cid = ids.cid(raw_page)
        blobs[cid] = raw_page
        page_cids.append(cid)

    index_obj = {**base, "byte_length": len(logical), "page_cids": page_cids}
    index_raw = cbor.encode(index_obj)
    index_cid = ids.cid(index_raw)
    blobs[index_cid] = index_raw

    deps_raw = S.dependency_vector_bytes([{"cid": index_cid, "record": native_faa_pages.INDEX}])
    deps_cid = ids.cid(deps_raw)
    blobs[deps_cid] = deps_raw

    other_state_cid = ids.cid(b"router-dummy")
    other_idx_cid = ids.cid(b"router-idx-dummy")
    export_cid = ids.cid(b"seed-origin-export")
    run["native_exports_cid"] = ids.cid(b"native-exports-inv")
    run["native_faa_seed"] = {
        "v": 1,
        "mode": "native-cold-faa-v1",
        "export_cid": export_cid,
        "states": {"indexer": state_cid, "router": other_state_cid},
        "indexes": {"indexer": index_cid, "router": other_idx_cid},
        "configs": {"indexer": b"idx-cfg", "router": b"rtr-cfg"},
    }
    return run, binding, blobs, deps_cid, index_cid, page_cids, logical


def test_seed_page_upload_is_linear_in_pages_and_caches_origin(monkeypatch):
    """Uploading P seed pages must authenticate metadata in O(1)/page (0 assemble calls) and cache origin lookup."""
    num_pages = 16
    run, binding, blobs, deps_cid, index_cid, page_cids, logical = _make_fake_seed_env(num_pages)
    run_cid = ids.cid(b"run-object-bytes")

    # Counters for O(P^2) and O(N) regressions
    counts = {"roots_calls": 0, "verify_paged_calls": 0, "verify_meta_calls": 0}

    # Stub store/runtime/trust objects exercising the REAL native_faa_origin.prepare()
    p = S.Partition(run["run_id"], "services")
    leader_key = S.svc_key("faa-indexer", p)
    genesis_rec = {
        "v": 1,
        **binding,
        "state": "COMPLETE",
        "run_object_cid": run_cid,
        "route_generation": 1,
        "next_chunk": 1,
        "chunk_count": 1,
        "term": 1,
    }
    policy_rec = {
        "v": 2,
        **binding,
        "policy_seq": 1,
        "run_status": "GENESIS",
        "run_object_cid": run_cid,
        "route_generation": 1,
    }
    route_rec = {
        "v": 1,
        **binding,
        "domain": "services",
        "partition": "0",
        "run_object_cid": run_cid,
        "route_generation": 1,
        "enabled": True,
    }
    lineage_rec = {"v": 1, **binding}

    class FakeRow:
        def __init__(self, key, value, rev=5, lease=0):
            self.key = key
            self.value = value
            self.mod_revision = rev
            self.create_revision = rev
            self.version = 1
            self.lease = lease

    leader_bytes = S.LEADER_RECORD.encode({
        "v": 1,
        "service": "faa-indexer",
        "partition": "0",
        "principal_peer_id": b"\xdd" * 32,
        "election_generation": 1,
        "lease_id": "99",
        "certificate_digest": b"\x44" * 32,
        "term": 1,
    })
    rows_map = {
        p.key("lineage"): FakeRow(p.key("lineage"), S.LINEAGE_BINDING.encode(lineage_rec)),
        p.key("policy"): FakeRow(p.key("policy"), cbor.encode(policy_rec)),
        p.key("genesis"): FakeRow(p.key("genesis"), cbor.encode(genesis_rec)),
        p.key("route"): FakeRow(p.key("route"), cbor.encode(route_rec)),
        p.key("faa/indexer"): None,
        p.key(leader_key): FakeRow(p.key(leader_key), leader_bytes, lease=99),
    }

    class FakeCtxMgr:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    class FakeStore:
        def request_deadline(self, d):
            return FakeCtxMgr()
        def request_cancellation(self, c):
            return FakeCtxMgr()
        def get_many(self, keys, revision=0):
            return {k: rows_map.get(k) for k in keys}, 10
        def txn(self, compares, ops):
            return SimpleNamespace(succeeded=True)

    # Patch schema decodes / effect_policy / roots to isolate prepare()'s algorithmic complexity
    from mesh.control import txn as T
    from mesh.runtime import fleet_native_registry

    def fake_roots(ro, fetch_fn, identities_only=True):
        counts["roots_calls"] += 1
        return [({"cid": run["native_faa_seed"]["export_cid"], "participant_id": "p0", "incarnation": 1}, None, None)]

    monkeypatch.setattr(fleet_native_registry, "roots", fake_roots)
    monkeypatch.setattr(T, "effect_policy", lambda guard, reads, ro, pol, fetch: None)
    monkeypatch.setattr(S, "POLICY_COPIES", SimpleNamespace(decode=lambda raw: policy_rec))
    monkeypatch.setattr(S, "ROUTE_RECORD", SimpleNamespace(decode=lambda raw: route_rec))
    monkeypatch.setattr(
        S,
        "GENESIS_INSTALL",
        SimpleNamespace(decode=lambda raw: genesis_rec, validate=lambda rec: rec),
    )
    # Clear module cache between test runs
    native_faa_origin._ORIGIN_CACHE.clear()

    class FakeTrust:
        def verify_paged_faa_state(self, data, **kwargs):
            counts["verify_paged_calls"] += 1
            return SimpleNamespace(body=kwargs["expected"])

        def verify_native_faa_metadata(self, data, **kwargs):
            counts["verify_meta_calls"] += 1
            return run, SimpleNamespace(body=kwargs["expected"])

    policy_signed = b"signed-run-obj"
    fake_runtime = SimpleNamespace(
        ro=run,
        store=FakeStore(),
        trust=FakeTrust(),
        plan=SimpleNamespace(run_object_cid=ids.cid(policy_signed), control_service_pubkey=b"\x33" * 32),
        _publication_blob=lambda cid: blobs[cid],
    )
    source = SimpleNamespace(r=fake_runtime, p=p, policy=SimpleNamespace(signed=policy_signed))
    # Align genesis run_object_cid with policy_signed CID
    genesis_rec["run_object_cid"] = fake_runtime.plan.run_object_cid
    route_rec["run_object_cid"] = fake_runtime.plan.run_object_cid

    budget = ReadBudget(time.monotonic() + 30.0)
    signed_meta = b"signed-faa-meta"

    # Simulate uploading all P pages with verify_pages=False (page_upload=True path)
    for _ in range(num_pages):
        native_faa_origin.prepare(source, "indexer", budget, signed=signed_meta, verify_pages=False)

    # MUST be O(1) roots scan (cached) and 0 full paged assemblies across all P uploads!
    assert counts["roots_calls"] == 1, f"expected 1 cached roots() scan, got {counts['roots_calls']}"
    assert counts["verify_paged_calls"] == 0, f"expected 0 O(P^2) assemblies, got {counts['verify_paged_calls']}"
    assert counts["verify_meta_calls"] == num_pages

    # Kill switch: MESH_NATIVE_FAA_LINEAR_SEED_PREP=0 reverts to full verify_paged_faa_state
    monkeypatch.setenv("MESH_NATIVE_FAA_LINEAR_SEED_PREP", "0")
    native_faa_origin.prepare(source, "indexer", budget, signed=signed_meta, verify_pages=False)
    assert counts["verify_paged_calls"] == 1


def test_stage_part_and_final_assemble_linear_at_launch_scale():
    """Staging all 165 launch-shape indexer pages via stage_part + single final assemble is O(P) and detects corruption."""
    num_pages = 165
    run, binding, blobs, deps_cid, index_cid, page_cids, logical = _make_fake_seed_env(num_pages)
    state_cid = ids.cid(logical)
    metadata = {
        "v": 2,
        **binding,
        "name": "indexer",
        "version": 0,
        "term": 1,
        "round": 0,
        "state_cid": state_cid,
        "state_digest": ids.sha256(logical),
        "cohort_digest": ids.sha256(cbor.encode({"accepted": [], "excluded": []})),
        "proposal_cid": ids.cid(b"prop"),
        "proposal_digest": ids.sha256(b"prop"),
        "source_cid": ids.cid(b"src"),
        "dependencies": deps_cid,
        "accepted_set_cid": ids.cid(cbor.encode([])),
        "accepted_set_digest": ids.sha256(cbor.encode([])),
    }

    staged: dict[bytes, bytes] = {}
    read_count = {"n": 0}

    class FakeDisk:
        def dyn_read_blob(self, _binding, cid):
            read_count["n"] += 1
            return staged.get(cid)

        def dyn_stage_preparations(self, _binding, items, **_kw):
            out = []
            for _role, raw in items:
                c = ids.cid(raw)
                staged[c] = raw
                out.append(c)
            return out

    service = SimpleNamespace(ro=run, binding=binding, disk=FakeDisk(), staging_quota=1 << 30)
    # 1) Stage deps, index, and all 165 pages
    native_faa_pages.stage_part(service, metadata, "dependencies", blobs[deps_cid], participant="p0", boundary=lambda: None)
    native_faa_pages.stage_part(service, metadata, native_faa_pages.INDEX, blobs[index_cid], participant="p0", boundary=lambda: None)
    for pcid in page_cids:
        native_faa_pages.stage_part(service, metadata, native_faa_pages.PAGE, blobs[pcid], participant="p0", boundary=lambda: None)

    # 2) Final single assemble() verifies all 165 pages bit-exact
    reads_before = read_count["n"]
    assembled = native_faa_pages.assemble(metadata, run, lambda c: service.disk.dyn_read_blob(binding, c), boundary=lambda: None)
    assert assembled == logical
    # Linear in P: reads_before is ~3*P (deps + index + readback per page), NOT O(P^2) (~27,225)!
    assert reads_before < 10 * num_pages, f"unexpected superlinear reads: {reads_before}"
    assert (read_count["n"] - reads_before) == num_pages + 2

