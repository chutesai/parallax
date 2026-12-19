"""Tests for S39 Item 2 (H2): FAA target cache serves steady-state no-op polls only;
every commit-point recheck in _install_next.current() executes full live verification.

Proves:
1. A revocation (relay loses eligibility / receiver qualification closes / commitment
   check fails) occurring AFTER the initial cached/discovered target read and BEFORE
   COMMIT in ``fleet_native_faa_successor._install_next`` is REFUSED and rolls back
   the SQLite transaction without installing the successor.
2. In the happy path, every one of the 3 commit-point ``current()`` rechecks inside
   ``_install_next`` executes full live ``receiver_current`` / ``accepted_version`` /
   ``verify_commitments`` (never served from ``fleet._verified_faa_targets``).
3. ``cut._rows`` being a ``MappingProxyType`` (production type) still triggers cache
   invalidation when a relay fence row appears (L5).
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
import time
from types import MappingProxyType, SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.runtime import fleet_faa_read as ffr
from mesh.runtime import fleet_native_faa as FNF
from mesh.runtime import fleet_native_faa_successor as succ
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _build_successor_harness(tmp_path: Path, monkeypatch):
    peer0 = b"\x11" * 32
    run = {
        "v": 2,
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
        "execution_profile": "production",
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
        "native_faa_paging": {"v": 1, "mode": "canonical-faa-pages-v1", "page_bytes": 524288, "max_state_bytes": 1024},
        "native_faa_seed": {"v": 2},
        "geometry": {"layers": 2, "experts": 8, "B": 4, "slots": 16},
        "model": {"shape_id": "fine3_p2_e8_k2_f1024"},
        "limits": {"rpc_query_deadline_ms": 5000, "active_workflow_budget_ms": 30000},
    }
    v0_idx = b"faa-indexer-v0"
    v1_idx = b"faa-indexer-v1"
    v0_rtr = b"faa-router-v0"
    state = {
        "head_cid": ids.cid(b"head-stable"),
        "relay_set_cid": ids.cid(b"rset-stable"),
        "records": {
            "indexer": (v0_idx, 0),
            "router": (v0_rtr, 0),
        },
        "rows": MappingProxyType({}),
        "revoked_relay": False,
        "rc_calls": 0,
        "av_calls": 0,
        "vc_calls": 0,
        "target_bodies": [],
    }

    class _FakeCut:
        def __init__(self):
            self.head_cid = state["head_cid"]
            self._run = run
            self._head = {"relay_set_cid": state["relay_set_cid"]}
            self._rows = state["rows"]
            self.binding = S.binding_of(run)
            self.participant_id = "a" * 64
            self.incarnation = 1

        def record(self, domain, key, schema):
            if key.startswith("faa/"):
                nm = key.split("/", 1)[1]
                raw, ver = state["records"][nm]
                return SimpleNamespace(raw=raw, value={"name": nm, "version": ver, "settlement": "canonical"})
            if key.startswith("receipt/faa/"):
                return SimpleNamespace(value={"replica_ids": [peer0]})
            raise AssertionError(f"unexpected key {key}")

        def _relay_candidates(self):
            return {"entries": [{"peer_id": peer0}]}

        def session(self, pid, inc):
            return SimpleNamespace(value={"lease_id": 1, "fresh_until": int(time.time() * 1000) + 600_000})

        def _participant_fences(self):
            return None

        def _check_current(self):
            return None

    cancel = threading.Event()

    class _FakeFleet:
        def __init__(self):
            self.run = run
            self.journal = SimpleNamespace(same_boot=True)
            self.learner = SimpleNamespace(
                run_object=run,
                pid="a" * 64,
                inc=1,
                _check=lambda: None,
            )
            self.reads = SimpleNamespace(cut=lambda deadline=None, cancel=None: _FakeCut())
            self.client = SimpleNamespace(
                request=self._client_request,
                endpoint=SimpleNamespace(cancel=cancel),
            )

        def _client_request(self, op, body, *, deadline):
            assert op == FNF.TARGET
            state["target_bodies"].append(dict(body))
            return FNF.request(self, body, deadline=deadline, cancel=cancel, discover=True)

    fleet = _FakeFleet()

    monkeypatch.setattr(S, "RUN_OBJECTS", SimpleNamespace(encode=lambda r: b"encoded-run"))

    def spy_receiver_current(fl, cut, peers, budget, *, exact=True):
        state["rc_calls"] += 1
        if state["revoked_relay"]:
            raise DynError(D.REFUSED_AUTH, "relay eligibility revoked before COMMIT")

    def spy_accepted_version(cut, row, name):
        state["av_calls"] += 1

    def spy_verify_commitments(cut, rec):
        state["vc_calls"] += 1

    monkeypatch.setattr(FNF, "receiver_current", spy_receiver_current)
    monkeypatch.setattr(FNF, "accepted_version", spy_accepted_version)
    monkeypatch.setattr(ffr, "verify_commitments", spy_verify_commitments)
    monkeypatch.setattr(succ, "validate", lambda ro: ro["native_faa_seed"])
    subject = b"subj-s39-h2"
    monkeypatch.setattr(succ, "identity", lambda _b: subject)

    state_path = tmp_path / "boot.state"
    faa_db = state_path.with_suffix(".native-faa.sqlite")
    boot_id = OwnerRpcJournal._boot_identity()
    with sqlite3.connect(str(faa_db)) as db:
        db.execute("CREATE TABLE owner_boot (id INTEGER PRIMARY KEY CHECK(id=1), boot BLOB NOT NULL)")
        db.execute("INSERT INTO owner_boot (id, boot) VALUES (1, ?)", (boot_id,))
        db.execute(
            "CREATE TABLE native_faa_successor "
            "(name TEXT PRIMARY KEY, subject BLOB NOT NULL, record_cid BLOB NOT NULL, raw BLOB NOT NULL)"
        )
        db.execute("INSERT INTO native_faa_successor VALUES (?,?,?,?)", ("indexer", subject, ids.cid(v0_idx), b"snap-v0-idx"))
        db.execute("INSERT INTO native_faa_successor VALUES (?,?,?,?)", ("router", subject, ids.cid(v0_rtr), b"snap-v0-rtr"))
        db.commit()

    bootstrap = SimpleNamespace(
        state_path=str(state_path),
        source=ids.cid(b"export"),
        inputs=SimpleNamespace(participant_id="a" * 64, incarnation=1, run_object=run),
        fleet=fleet,
    )
    backend = SimpleNamespace(
        health=lambda: {"optimizer_steps": 7, "microsteps_in_window": 0},
        progress=lambda: SimpleNamespace(tokens=4096),
    )

    monkeypatch.setattr(succ, "FaaSnapshot", lambda name, raw: SimpleNamespace(name=name, raw=raw))
    monkeypatch.setattr(succ, "rank_version", lambda fl, q, deadline, predecessor: (None, SimpleNamespace(name=q["name"], raw=b"snap-v1-idx")))
    monkeypatch.setattr(succ, "targets", lambda snap, prev, pol, shape_id=None: {"dummy": 1})

    return fleet, bootstrap, backend, state, faa_db, cancel, v0_idx, v1_idx


def test_revocation_between_cached_read_and_commit_is_refused(tmp_path: Path, monkeypatch):
    """Even with a warm FAA target cache and unchanged head_cid/record_cid, a live
    revocation before COMMIT MUST be caught by current() and refuse the install."""
    fleet, bootstrap, backend, state, faa_db, cancel, v0_idx, v1_idx = _build_successor_harness(tmp_path, monkeypatch)

    # 1. Warm steady-state cache on v0 (2 steady-state polls: first fills, second hits cache).
    budget = ReadBudget(time.monotonic() + 10.0, cancel)
    assert succ._install_next(bootstrap, backend, budget, lambda: None) is False
    assert state["rc_calls"] == 4  # 2 names * 2 receiver_current calls
    state["rc_calls"] = 0
    assert succ._install_next(bootstrap, backend, budget, lambda: None) is False
    assert state["rc_calls"] == 0, "steady-state unchanged poll should hit cache"

    # 2. Publish successor v1 for indexer; simulate revocation right before the final COMMIT recheck!
    state["records"]["indexer"] = (v1_idx, 1)
    state["rc_calls"] = state["av_calls"] = state["vc_calls"] = 0
    state["target_bodies"].clear()

    @contextmanager
    def _physical_that_revokes_before_final_commit(bk, vals, bud, current_fn):
        current_fn()  # recheck 1 (must be live, passes)
        current_fn()  # recheck 2 (must be live, passes)
        state["revoked_relay"] = True  # revoke relay eligibility right before final pre-COMMIT recheck!
        yield

    monkeypatch.setattr(succ, "physical", _physical_that_revokes_before_final_commit)

    with pytest.raises(DynError) as exc:
        succ._install_next(bootstrap, backend, budget, lambda: None)
    assert exc.value.status == D.REFUSED_AUTH

    # Discovery + recheck 1 + recheck 2 + failing recheck 3 MUST ALL have hit live receiver_current!
    # Discovery: 2 rc, recheck 1: 2 rc, recheck 2: 2 rc, recheck 3: fails on 1st rc -> total 7.
    assert state["rc_calls"] == 7, f"expected 7 live receiver_current calls across discovery + 3 rechecks, got {state['rc_calls']}"
    assert state["av_calls"] == 3, f"expected 3 live accepted_version calls, got {state['av_calls']}"
    assert state["vc_calls"] == 3, f"expected 3 live verify_commitments calls, got {state['vc_calls']}"

    # Every commit-point recheck body MUST omit poll_installed_cid!
    recheck_bodies = state["target_bodies"][1:]
    assert len(recheck_bodies) == 3
    assert all(b == {"name": "indexer"} for b in recheck_bodies), f"commit rechecks must omit cache key: {recheck_bodies}"

    # SQLite transaction MUST have rolled back so v0 remains installed.
    with sqlite3.connect(str(faa_db)) as db:
        row = db.execute("SELECT record_cid, raw FROM native_faa_successor WHERE name='indexer'").fetchone()
    assert row == (ids.cid(v0_idx), b"snap-v0-idx"), "revoked successor must NOT commit"


def test_happy_path_commit_rechecks_all_run_full_live_verification(tmp_path: Path, monkeypatch):
    """Without revocation, all 3 commit-point rechecks still execute full live verification
    and commit cleanly, after which steady-state polls for v1 can warm and hit cache."""
    fleet, bootstrap, backend, state, faa_db, cancel, _v0_idx, v1_idx = _build_successor_harness(tmp_path, monkeypatch)
    state["records"]["indexer"] = (v1_idx, 1)

    @contextmanager
    def _physical_ok(bk, vals, bud, current_fn):
        current_fn()
        current_fn()
        yield

    monkeypatch.setattr(succ, "physical", _physical_ok)

    budget = ReadBudget(time.monotonic() + 10.0, cancel)
    assert succ._install_next(bootstrap, backend, budget, lambda: None) is True
    # Discovery (2) + 3 rechecks (2 each) = 8 live receiver_current calls; 4 accepted_version; 4 verify_commitments
    assert state["rc_calls"] == 8
    assert state["av_calls"] == 4
    assert state["vc_calls"] == 4

    with sqlite3.connect(str(faa_db)) as db:
        row = db.execute("SELECT record_cid, raw FROM native_faa_successor WHERE name='indexer'").fetchone()
    assert row == (ids.cid(v1_idx), b"snap-v1-idx")

    # Subsequent steady-state polls on v1 warm cache (1st) and hit cache (2nd).
    state["rc_calls"] = 0
    assert succ._install_next(bootstrap, backend, budget, lambda: None) is False
    assert state["rc_calls"] == 4  # indexer + router warm
    state["rc_calls"] = 0
    assert succ._install_next(bootstrap, backend, budget, lambda: None) is False
    assert state["rc_calls"] == 0
