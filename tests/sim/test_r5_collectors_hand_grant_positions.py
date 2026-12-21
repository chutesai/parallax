"""Every collector hands the checkers the data authority's completed-grant records WITH each grant's
position on the fleet clock (design ruling 5 of design ruling).

The two refusals about a cited grant's AGE are verified by a checker only from that position
(`guard_refusal_cause`). A collector that maps the records itself and leaves the position out (the
hardware driver's trunk check did: participant_id, completed, completed_tokens, completion_order) leaves
both kinds unverified in every real check: counted under the limit instead of checked, so a home that
refuses an honest learner's fresh grant as "too old" is not caught by that kind.

The records here are written to a REAL control store as the data authority writes them, and read back
through the one collector function (mesh/guards/checker_grants.py).
"""
from __future__ import annotations

import inspect
import os
import socket
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.control.client import EtcdControlStore, Put
from mesh.control.update_guards import public_v1_policy
from mesh.data import grants as DG
from mesh.guards import checker_grants as CG
from mesh.participant.backends.synthetic import independent_oracle as IO

ETCD = os.environ.get("DYN_ETCD_BIN") or "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"
RUN_ID = "5e" * 16
UG = public_v1_policy(recorded_ledger=True, enforce_grant_scope=True, require_grant_ids=True, grant_record_retention_tokens=1000)
GP = IO.IndependentGuardPolicy.from_sealed(UG)
OLD, NEW = "0a" * 16, "0b" * 16
PID = "ab" * 32


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    if not Path(ETCD).is_file():
        pytest.skip("the control store binary is not on this host")
    client, peer = _port(), _port()
    proc = subprocess.Popen(
        [ETCD, "--name", "r5", "--data-dir", str(tmp_path_factory.mktemp("etcd")),
         "--listen-client-urls", f"http://127.0.0.1:{client}", "--advertise-client-urls", f"http://127.0.0.1:{client}",
         "--listen-peer-urls", f"http://127.0.0.1:{peer}", "--initial-advertise-peer-urls", f"http://127.0.0.1:{peer}",
         "--initial-cluster", f"r5=http://127.0.0.1:{peer}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    st = EtcdControlStore([f"http://127.0.0.1:{client}"], timeout=2.0)
    try:
        part = S.Partition(RUN_ID, "grants", "0")
        ops = [Put(part.key(DG.completed_grant_key(rid)), DG.COMPLETED_GRANT_RECORD.encode(dict(
            v=1, range_id=rid, participant_id=PID, incarnation=1, tokens=4096, visit_interval={}, completed_unix_ms=ms,
            schedule_pos=pos, shard_id=0))) for rid, pos, ms in ((OLD, 100, 1_700_000_000_000), (NEW, 5000, 1_700_000_100_000))]
        end = time.monotonic() + 30
        while True:
            try:
                st.txn([], ops)
                break
            except Exception:  # noqa: BLE001 - the store is still starting
                if time.monotonic() > end:
                    raise
                time.sleep(0.3)
        yield st
    finally:
        proc.kill()
        proc.wait(timeout=10)


def _cause(kind, gid, records):
    book = IO.IndependentGrantBook(records, {7: PID}, GP.tokens_per_step)
    record = SimpleNamespace(version=10, contributors=[], stats={IO.GUARD_STAT_GRANT_FLOOR: 0, IO.GUARD_STAT_GRANT_NEWEST: 5000})
    return IO.guard_refusal_cause(UG, GP, kind, record=record, node_id=7, offer={"grant_ids": (gid,)}, offer_version=None,
                                  grant_book=book)


def test_the_collector_function_keeps_the_position_and_the_age_refusals_are_verified(store):
    records = CG.read_checker_grant_records(store, RUN_ID)
    assert set(records) == {OLD, NEW}
    assert records[OLD] == {"participant_id": PID, "completed": True, "completed_tokens": 4096,
                            "completion_order": 1_700_000_000_000, "schedule_pos": 100}
    assert all(set(r) == set(CG.CHECKER_GRANT_FIELDS) for r in records.values())
    # a grant older than half the retention behind the newest: the refusal's cause is SHOWN; a fresh one: ABSENT
    assert _cause("guard_retry_grant_too_old", OLD, records) == IO.CAUSE_SHOWN
    assert _cause("guard_retry_grant_too_old", NEW, records) == IO.CAUSE_ABSENT     # a home that says so is caught

    # the mapping the collectors had (no position): neither is decided, in every check
    bare = {k: {f: v for f, v in r.items() if f != "schedule_pos"} for k, r in records.items()}
    assert _cause("guard_retry_grant_too_old", OLD, bare) == IO.CAUSE_UNKNOWN
    assert _cause("guard_retry_grant_too_old", NEW, bare) == IO.CAUSE_UNKNOWN


def test_grant_inputs_only_for_a_run_that_seals_grant_scope(store):
    assert CG.grant_inputs_for_checkers(update_guards=public_v1_policy(), store=None, run_id=RUN_ID) == {}
    assert CG.grant_inputs_for_checkers(update_guards=None, store=None, run_id=RUN_ID) == {}
    pub = bytes(range(32))
    got = CG.grant_inputs_for_checkers(update_guards=UG, store=store, run_id=RUN_ID, pubkey_by_node={7: pub.hex()},
                                       participant_by_node={8: "cd" * 32})
    assert set(got) == {"grant_records", "grant_identities"} and set(got["grant_records"]) == {OLD, NEW}
    from mesh.wire import ids
    assert got["grant_identities"] == {7: ids.participant_id(pub), 8: "cd" * 32}
    # both checkers take exactly these arguments
    import importlib.util
    spec = importlib.util.spec_from_file_location("kit_checker_r5", Path(__file__).resolve().parents[2] / "scripts" / "trunk_independent_oracle.py")
    kit = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = kit
    spec.loader.exec_module(kit)
    for fn in (IO.verify_fleet_independent, kit.verify_fleet_independent):
        assert set(got) <= set(inspect.signature(fn).parameters)


def test_the_simulator_s_collector_hands_them_over():
    """The kit drivers (the takeover and halt-resume drivers save what this call was given as their
    bundle) check through mesh/sim/runner.py: its one call of the checker takes the grant inputs."""
    from mesh.sim import runner
    src = inspect.getsource(runner)
    call = src[src.index("oracle_report = verify_fleet_independent("):]
    assert call.split("\n")[1].strip() == "**grant_kwargs,"
    assert "_CG.grant_inputs_for_checkers(" in src and "participant_by_node=" in src
