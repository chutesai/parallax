"""Failing-first regression test: _project_fresh under light_heads_enabled must
still project fenced members (import_member + revoke -> grants/fence/<pid>/<inc>)
so DataService.tick() -> DataAuthority.settle() can abandon & reclaim crashed
learners' corpus grants, while still skipping live auth-cohort projection.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.control import members as M
from mesh.control import open_admission as OA
from mesh.control import projection as P
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.runtime.backbone.dyn_relay.runtime import RelayRuntime
from mesh.wire.status import DynStatus as D


def test_project_fresh_under_light_heads_projects_fenced_members_and_skips_live_cohorts(monkeypatch) -> None:
    run_id = "22" * 16
    from mesh.wire import cbor, ids

    pub_live = b"\x01" * 32
    pub_fenced = b"\x02" * 32
    pid_live = ids.participant_id(pub_live)
    pid_fenced = ids.participant_id(pub_fenced)
    rid = "cc" * 16
    binding = {
        "run_genesis_id": "11" * 16,
        "run_id": run_id,
        "lineage_id": "33" * 16,
    }
    ro = {
        "v": 2,
        **binding,
        "open_admission": {
            "v": 1,
            "enabled": True,
            "light_heads": True,
        },
    }
    assert OA.light_heads_enabled(ro) is True

    p_members = S.Partition(run_id, "members")
    p_grants = S.Partition(run_id, "grants", "0")

    dest_cid = ids.cid(cbor.encode(["grants/0"]))
    live_part_raw = M.PARTICIPANT_RECORD.encode({
        "v": 1,
        "participant_id": pid_live,
        "node_pubkey": pub_live,
        "incarnation": 1,
        "term": 1,
        "status": "live",
        "launch_generation": 1,
        "launch_nonce_digest": b"\x00" * 32,
        "token_id": "tok-live",
        "capacity_class": "spark-gb10-128",
        "package_digest": b"\x00" * 32,
        "composer_base": 1,
        "composer_count": 1,
        "owner_eligibility": False,
        "admitted_unix_ms": 1000,
    })
    fenced_part_raw = M.PARTICIPANT_RECORD.encode({
        "v": 1,
        "participant_id": pid_fenced,
        "node_pubkey": pub_fenced,
        "incarnation": 1,
        "term": 1,
        "status": "retired",
        "launch_generation": 1,
        "launch_nonce_digest": b"\x00" * 32,
        "token_id": "tok-fenced",
        "capacity_class": "spark-gb10-128",
        "package_digest": b"\x00" * 32,
        "composer_base": 2,
        "composer_count": 1,
        "owner_eligibility": False,
        "pending_revoke_id": rid,
        "admitted_unix_ms": 1000,
    })
    fence_obj = {
        "v": 1,
        "participant_id": pid_fenced,
        "incarnation": 1,
        "participant_term": 1,
        "reason": "session-loss",
        "revoke_id": rid,
        "fenced_unix_ms": 2000,
        "destination_set_cid": dest_cid,
        "destination_count": 1,
        "route_generation": 1,
        "source_generation": 2,
        "source_revision": 10,
        "final_heartbeat_seq": 3,
        "term": 1,
    }
    fence_raw = M.FENCE_RECORD.encode(fence_obj)

    hints = {
        p_members.key(f"part/{pid_live}"): SimpleNamespace(key=p_members.key(f"part/{pid_live}"), value=live_part_raw, mod_revision=5),
        p_members.key(f"part/{pid_fenced}"): SimpleNamespace(key=p_members.key(f"part/{pid_fenced}"), value=fenced_part_raw, mod_revision=10),
        p_members.key(f"fence/{pid_fenced}/1"): SimpleNamespace(key=p_members.key(f"fence/{pid_fenced}/1"), value=fence_raw, mod_revision=10),
    }

    class _FakeCache:
        def __init__(self):
            self.ready = SimpleNamespace(is_set=lambda: True)

        def snapshot(self):
            return 10, dict(hints)

    class _FakeStore:
        def get(self, key, **kw):
            return None, 10

        def range_prefix(self, prefix, **kw):
            raise AssertionError(f"light_heads must not scan auth-cohort/auth-renew ({prefix})")

    imported = []
    revoked = []

    class _FakeProjection:
        def __init__(self):
            self.p = p_grants
            self.store = _FakeStore()
            self._idle_tick = False

        def import_member(self, source):
            imported.append((source.member["participant_id"], source.fence["revoke_id"]))
            return T.Outcome(D.OK)

        def revoke(self, pid, fence):
            revoked.append((pid, fence["revoke_id"]))
            return T.Outcome(D.OK)

    fake_source = SimpleNamespace(
        member={"participant_id": pid_fenced, "incarnation": 1, "status": "fenced"},
        fence=fence_obj,
        session=None,
    )
    monkeypatch.setattr(P, "read_member_source", lambda store, mp, pid, binding=None: fake_source)

    rt = object.__new__(RelayRuntime)
    rt.ro = ro
    rt.binding = binding
    rt.members_partition = p_members
    rt.store = _FakeStore()
    rt.caches = {"members": _FakeCache()}
    rt._projection_tokens = {}
    rt._revocations = {}
    rt.renewal_selection = SimpleNamespace(mode="r1")
    rt._hint_rows = lambda part, prefix: [
        row for k, row in hints.items() if part.suffix_of(k).startswith(prefix)
    ]

    proj = _FakeProjection()
    rt._project_fresh(proj)

    # Fenced member MUST be imported and revoked into grants/fence so DataService.settle() runs.
    assert imported == [(pid_fenced, rid)], f"expected fenced member imported, got {imported}"
    assert revoked == [(pid_fenced, rid)], f"expected fenced member revoked, got {revoked}"
    assert proj._idle_tick is False

    # Second tick with unchanged fence token must be idle and perform zero duplicate work.
    rt._project_fresh(proj)
    assert len(imported) == 1
    assert len(revoked) == 1
    assert proj._idle_tick is True
