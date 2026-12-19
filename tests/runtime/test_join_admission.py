"""Late join admission (mesh/runtime/join_admission.py + the coordinator's
ops/fleet/join_admission.py): a node joins a RELEASED launch at the fleet
step, its receipt is validated exactly like a readiness receipt (plus the
fleet-step binding), sealed into joiner_receipts.json and delivered; the
lease never depends on it. Everything runs against fake transports."""
from __future__ import annotations

import copy
import json
import threading
import time

import pytest

from mesh.runtime import join_admission as ja
from mesh.runtime.start_line import (
    SCHEMA, LaunchGate, atomic_json, digest, note_progress, owner_lease, phase_document, ready_receipt,
    release_document, stamp_local_delivery, stop_presence, validate_environment, validate_warmup,
    wait_after_warmup,
)
from ops.fleet.join_admission import JoinAdmitter
from ops.fleet.start_line import acknowledged

LAUNCH = "unique-launch-001"


def plan():
    return {"schema": SCHEMA, "launch_id": LAUNCH, "run_id": "test", "generation": "abcd",
            "source_sha256": "a" * 64, "warmup_steps": 2, "not_before": 1200., "deadline": 1260.,
            "members": {"0": {"role": "owner", "ranks": 2}, "1": {"role": "learner", "ranks": 2}}}


def receipts(p):
    return [ready_receipt(p, node=int(n), rank=r, completed=2, graph_count=1)
            for n, m in p["members"].items() for r in range(m["ranks"])]


def host(node=7, ranks=2, **over):
    row = ja.join_host_row(node=node, ssh_target="root@joiner:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                           ranks=ranks, required_env={}, composer_start=88, position=11 + node, name="joiner",
                           allocated_at=1.0, expires_at=4.0e9)   # far future: the D4 reaper leaves it alone
    row.update(over)
    return row


def join_rows(p, node=7, ranks=2, fleet_step=1700, host_row=None, **over):
    """Receipts as the joiner would present them: bound to its host row's digest."""
    host_row = host(node=node, ranks=ranks) if host_row is None else host_row
    rows = [ja.join_receipt(p, node=node, rank=r, ranks=ranks, completed=2, graph_count=1, fleet_step=fleet_step,
                            host_sha256=digest(host_row))
            for r in range(ranks)]
    for row in rows:
        row.update(over)
    return rows


def released(tmp_path, p, *, lease=True):
    rows = receipts(p)
    release = release_document(p, rows, now=p["not_before"] + 0.5)
    atomic_json(tmp_path / "plan.json", p)
    atomic_json(tmp_path / "release.json", release)
    atomic_json(tmp_path / "commit.json", phase_document(release, "commit"))
    atomic_json(tmp_path / "run.json", phase_document(release, "run"))
    if lease:
        atomic_json(tmp_path / "owner_lease.json", stamp_local_delivery(owner_lease(p, release, sequence=1)))
    return rows, release


# --------------------------------------------------------------------------- receipts


def test_join_receipt_accepted_post_release_and_never_required_by_the_lease(tmp_path):
    p = plan()
    rows, release = released(tmp_path, p)
    receipt = join_rows(p)[0]
    ja.validate_join_receipt(p, receipt, host=host(), fleet_step=1700)
    # the lease is the plan owners' business: a joiner never enters it
    lease = owner_lease(p, release, sequence=1)
    assert set(lease["owners"]) == {"0:0", "0:1"}
    assert acknowledged(p, release, [dict(r, phase="running", release_sha256=digest(release)) for r in rows[:2]]
                        + [dict(receipt, phase="join")], "running", owners_only=True)
    # the joiner's own gate accepts the fleet's lease (plan/release/run/lease coherent)
    assert LaunchGate(tmp_path).check()


@pytest.mark.parametrize("mutation", ["sha", "config", "runtime", "no_graph", "early_step", "rank", "role",
                                      "incarnation", "global_completed", "host"])
def test_join_receipt_refused_on_identity_mismatch(mutation):
    p = plan()
    receipt = join_rows(p)[0]
    row = host()
    kwargs = dict(host=row, fleet_step=1700)
    if mutation == "host":
        # validated against a different sealed configuration than the coordinator registered
        kwargs["host"] = host(required_env={"MESH_TRUNK_NODE_ID": "99"})
    if mutation == "sha":
        receipt["plan_sha256"] = "b" * 64
    if mutation == "config":
        other = plan(); other["generation"] = "ffff"  # sealed config differs -> plan digest differs
        p = other
    if mutation == "runtime":
        receipt["runtime"] = dict(receipt["runtime"], torch="0.0.0")
        p = dict(p, required_runtime={"torch": receipt["runtime"]["torch"] + "x"})
        receipt["plan_sha256"] = digest(p)
    if mutation == "no_graph":
        receipt["graph_count"] = 0
    if mutation == "early_step":
        receipt["completed"] = 1
    if mutation == "rank":
        receipt["rank"] = 5
    if mutation == "role":
        receipt["role"] = "owner"
    if mutation == "incarnation":
        receipt["incarnation"] = ""
    if mutation == "global_completed":
        receipt["global_completed"] = 3
    with pytest.raises(ValueError):
        ja.validate_join_receipt(p, receipt, **kwargs)


def test_join_receipt_needs_a_fleet_step_view_and_tolerance():
    p = plan()
    receipt = join_rows(p, fleet_step=1700)[0]
    with pytest.raises(ValueError, match="no fleet-step view"):
        ja.validate_join_receipt(p, receipt, host=host(), fleet_step=None)
    with pytest.raises(ValueError, match="outside tolerance"):
        ja.validate_join_receipt(p, receipt, host=host(), fleet_step=3000, tolerance=512)
    ja.validate_join_receipt(p, receipt, host=host(), fleet_step=2100, tolerance=512)
    assert ja.fleet_step_view(p, [{"node": 0, "completed_step": 1710}, {"node": 1, "completed_step": 9000},
                                  {"node": 0, "completed_step": 1712}, {"node": 0}]) == 1712
    assert ja.fleet_step_view(p, [{"node": 0}]) is None


def test_owner_never_joins_and_plan_learner_may_rejoin():
    p = plan()
    with pytest.raises(ValueError, match="OWNER"):
        ja.validate_join_host(p, host(node=0))
    with pytest.raises(ValueError, match="never joins"):
        ja.join_receipt(p, node=0, rank=0, ranks=2, completed=2, graph_count=1, fleet_step=1700)
    ja.validate_join_host(p, host(node=1))            # the crashed plan learner re-enters as a joiner
    ja.join_receipt(p, node=1, rank=0, ranks=2, completed=2, graph_count=1, fleet_step=1700)
    # role changes through the join door: a plan learner (standby-flagged or not) re-joins as a
    # learner or as a declared standby; the sealed receipt records the join row's role
    p["members"]["1"]["standby"] = True
    ja.validate_join_host(p, host(node=1, role="learner"))
    ja.validate_join_host(p, host(node=1, role="standby"))
    ja.join_receipt(p, node=1, rank=0, ranks=2, completed=2, graph_count=1, fleet_step=1700, role="standby")
    rows = join_rows(p, node=1, host_row=host(node=1, role="standby"), role="standby")
    doc = ja.joiner_receipts_document(p, None, [(host(node=1, role="standby"), rows)], sequence=1)
    assert doc["joiners"]["1"]["role"] == "standby"
    with pytest.raises(ValueError, match="role must be learner or standby"):
        ja.validate_join_host(p, host(node=1, role="owner"))


def test_same_box_new_node_id_replacement_declaration():
    p = plan()
    # replaces_node names another plan member (the box's old identity); never the joiner, never a stranger
    ja.validate_join_host(p, host(node=32, replaces_node=1))
    ja.validate_join_host(p, host(node=32, replaces_node=0))          # a dead owner's box may come back as a learner
    with pytest.raises(ValueError, match="another node"):
        ja.validate_join_host(p, host(node=32, replaces_node=32))
    with pytest.raises(ValueError, match="not a plan member"):
        ja.validate_join_host(p, host(node=32, replaces_node=99))
    with pytest.raises(ValueError, match="non-negative integer"):
        ja.validate_join_host(p, host(node=32, replaces_node="1"))
    row = ja.join_host_row(node=32, ssh_target="root@joiner:22", directory=f"/x/{LAUNCH}", ranks=2, required_env={},
                           composer_start=88, position=11, replaces_node=1)
    assert row["replaces_node"] == 1
    # the member sweep's reuse map: an explicit declaration, or the same ssh target under a new id
    p["members"]["1"]["ssh_target"] = "root@box16:22"
    rows = {"n32": host(node=32, replaces_node=1), "n33": host(node=33, ssh_target="root@box16:22"),
            "n34": host(node=34), "bad": {"error": "x"}}
    assert ja.reused_member_dirs(p, rows) == {1: 33} or ja.reused_member_dirs(p, rows) == {1: 32}
    assert ja.reused_member_dirs(p, {"n32": host(node=32, replaces_node=1)}) == {1: 32}
    assert ja.reused_member_dirs(p, {"n33": host(node=33, ssh_target="root@box16:22")}) == {1: 33}
    assert ja.reused_member_dirs(p, {"n34": host(node=34)}) == {}
    # endpoints are canonical (default port explicit, host case-insensitive): one endpoint, one member
    assert ja.canonical_ssh_target("root@Box16") == "root@box16:22" == ja.canonical_ssh_target("root@box16:22")
    assert ja.reused_member_dirs(p, {"n33": host(node=33, ssh_target="root@BOX16")}) == {1: 33}
    # a declaration must agree with the endpoint: declaring learner 1 from owner 0's box is a contradiction
    p["members"]["0"]["ssh_target"] = "root@box0"
    with pytest.raises(ValueError, match="declares replaces_node 1 but its ssh endpoint belongs to plan member 0"):
        ja.replaced_member(p, host(node=32, ssh_target="root@box0:22", replaces_node=1))
    assert ja.reused_member_dirs(p, {"n32": host(node=32, ssh_target="root@box0:22", replaces_node=1)}) == {}
    assert ja.replaced_member(p, host(node=32, ssh_target="root@box0:22", replaces_node=0)) == 0
    assert ja.replaced_member(p, host(node=1, ssh_target="root@box16:22")) is None          # a same-id re-join


def test_admitter_refuses_live_owners_and_replacements_of_live_owners(tmp_path):
    """The immutable plan's roles are stale once a learner adopted a block: the admitter
    re-checks live ownership on every tick (a learner that adopted is an owner now), and a
    joiner declaring it replaced a member is refused while that member still holds a slot."""
    p = plan()
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    # live assignment: node 1 (a plan learner) adopted slot 0; node 0 retired
    atomic_json(coordinator / "owner_assignment.json", {"active": {"checkpoint_slot_to_node": {"0": 1}}, "pending": None})
    atomic_json(coordinator / ja.JOINERS_DIR / "n1.json", host(node=1))                    # the adopter: refused
    atomic_json(coordinator / ja.JOINERS_DIR / "n32.json", host(node=32, replaces_node=1))   # replaces a live holder: refused
    atomic_json(coordinator / ja.JOINERS_DIR / "n33.json", host(node=33, replaces_node=0, position=45))  # replaces the dead owner: ok
    # an INFERRED replacement (the live holder's ssh target under a new id) is refused the same way
    p["members"]["1"]["ssh_target"] = "root@box1:22"
    atomic_json(coordinator / ja.JOINERS_DIR / "n34.json", host(node=34, ssh_target="root@box1:22", position=46))
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({}, {}), put_hosts=lambda *a: {},
                            put_all=lambda *a: {}, log=lambda *a, **k: None)
    hosts = admitter.hosts()
    assert sorted(hosts) == ["33"]
    assert "holds (or is pending" in admitter.status["hosts"]["n1"]["error"]
    assert "still holds" in admitter.status["hosts"]["n32"]["error"]
    assert "still holds" in admitter.status["hosts"]["n34"]["error"]
    # a contradictory declaration (declares the dead owner 0 from the live holder's box) is refused
    atomic_json(coordinator / ja.JOINERS_DIR / "n35.json", host(node=35, ssh_target="root@box1", replaces_node=0, position=47))
    hosts = admitter.hosts()
    assert sorted(hosts) == ["33"] and "belongs to plan member 1" in admitter.status["hosts"]["n35"]["error"]
    # the validated reuse map (what the member sweep consumes) holds only accepted rows
    assert admitter.reused == {0: 33} and admitter.status["reused_member_dirs"] == {"0": 33}
    # a replacement never proceeds blind: unknown ownership refuses it. A plain plan-hash row keeps
    # the plan's own roles when ownership is unknown (reviewer decision 2026-09-12, unchanged): node 1
    # is a plan LEARNER, so it is accepted again here although it adopted a block meanwhile.
    (coordinator / "owner_assignment.json").unlink()
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7))
    hosts = admitter.hosts()
    assert sorted(hosts) == ["1", "7"]
    assert "live ownership is unknown" in admitter.status["hosts"]["n33"]["error"]
    assert "live ownership is unknown" in admitter.status["hosts"]["n34"]["error"]
    assert admitter.reused == {}


def test_admitter_redelivers_the_join_row_when_it_changes(tmp_path):
    """A re-run of join_node.py for the same node (re-join after a crash at a new fleet
    step) produces a NEW row: it must reach the box before the next boot, while the static
    launch documents are still delivered once."""
    p = plan()
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7))
    puts = []
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({}, {}),
                            put_hosts=lambda name, value, hosts: puts.append((name, value.get("allocated_at"))) or {},
                            put_all=lambda name, value: {}, log=lambda *a, **k: None)
    admitter.tick([{"node": 0, "completed_step": 1700}])
    admitter.tick([{"node": 0, "completed_step": 1700}])
    assert [n for n, _ in puts].count("plan.json") == 1 and [n for n, _ in puts].count(ja.JOIN_HOST_NAME) == 1
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7, allocated_at=2.0, required_env={"MESH_JOIN_FLEET_STEP": "2400"}))
    admitter.tick([{"node": 0, "completed_step": 2400}])
    assert [n for n, _ in puts].count("plan.json") == 1
    assert [a for n, a in puts if n == ja.JOIN_HOST_NAME] == [1.0, 2.0]


def test_validate_warmup_join_binding_requires_a_released_launch(tmp_path):
    p = plan()
    with pytest.raises(RuntimeError, match="release.json absent"):
        validate_warmup(p, start_step=1700, steps=100, capture_completed=1702, graphs_enabled=True,
                        directory=tmp_path, join={"fleet_step": 1700})
    released(tmp_path, p)
    validate_warmup(p, start_step=1700, steps=100, capture_completed=1702, graphs_enabled=True,
                    directory=tmp_path, join={"fleet_step": 1700})
    with pytest.raises(RuntimeError, match="does not match the fleet step"):
        validate_warmup(p, start_step=1600, steps=100, capture_completed=1602, graphs_enabled=True,
                        directory=tmp_path, join={"fleet_step": 1700})
    with pytest.raises(RuntimeError, match="second resumed step"):
        validate_warmup(p, start_step=1700, steps=100, capture_completed=2, graphs_enabled=True,
                        directory=tmp_path, join={"fleet_step": 1700})
    with pytest.raises(ValueError, match="below the plan"):
        validate_warmup(dict(p, resume_step=2000), start_step=1700, steps=100, capture_completed=1702,
                        graphs_enabled=True, join={"fleet_step": 1700})
    atomic_json(tmp_path / "abort.json", {"plan_sha256": digest(p)})
    with pytest.raises(RuntimeError, match="aborted"):
        validate_warmup(p, start_step=1700, steps=100, capture_completed=1702, graphs_enabled=True,
                        directory=tmp_path, join={"fleet_step": 1700})
    # a plan member's path is untouched: a decided directory still refuses
    with pytest.raises(RuntimeError, match="new launch ID"):
        validate_warmup(p, start_step=0, steps=100, capture_completed=2, graphs_enabled=True, directory=tmp_path)


def test_validate_environment_member_override_for_joiners(monkeypatch):
    p = plan()
    for key, value in {"C24_RUN_ID": "test", "MESH_FLEET_GENERATION": "abcd",
                       "MESH_START_LINE_SOURCE_SHA256": "a" * 64}.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="absent from plan"):
        validate_environment(p, 7)
    validate_environment(p, 7, member={"required_env": {}})
    monkeypatch.setenv("MESH_FLEET_GENERATION", "zzzz")
    with pytest.raises(RuntimeError, match="MESH_FLEET_GENERATION"):
        validate_environment(p, 7, member={"required_env": {}})


# --------------------------------------------------------------------------- sealing


def test_joiner_receipts_document_seals_replaces_and_refuses_partial():
    p = plan()
    rows = join_rows(p)
    doc = ja.joiner_receipts_document(p, None, [(host(), rows)], sequence=1)
    ja.validate_joiner_receipts(p, doc)
    assert doc["joiners"]["7"]["receipts"] == {f"7:{r['rank']}": r["receipt_id"] for r in rows}
    assert all(ja.joiner_admitted(doc, r) for r in rows)
    with pytest.raises(ValueError, match="missing 1 ranks"):
        ja.joiner_receipts_document(p, doc, [(host(node=8), join_rows(p, node=8)[:1])], sequence=2)
    with pytest.raises(ValueError, match="already admitted"):
        ja.joiner_receipts_document(p, doc, [(host(), rows)], sequence=2)
    with pytest.raises(ValueError, match="sequence must advance"):
        ja.joiner_receipts_document(p, doc, [(host(node=8), join_rows(p, node=8))], sequence=1)
    # a re-join with NEW incarnations replaces the entry; the old receipts are dead
    rejoin = join_rows(p, fleet_step=2400)
    for row in rejoin:
        row["incarnation"] = row["incarnation"] + ":new"
    doc2 = ja.joiner_receipts_document(p, doc, [(host(), rejoin), (host(node=8), join_rows(p, node=8))], sequence=2)
    assert not ja.joiner_admitted(doc2, rows[0]) and all(ja.joiner_admitted(doc2, r) for r in rejoin)
    assert sorted(ja.admitted_joiners(doc2)) == [7, 8] and doc2["joiners"]["7"]["fleet_step"] == 2400
    bad = copy.deepcopy(doc2); bad["joiners"]["0"] = bad["joiners"]["7"]
    with pytest.raises(ValueError, match="plan owner"):
        ja.validate_joiner_receipts(p, bad)


# --------------------------------------------------------------------------- the joiner's wait + the admitter


def test_threaded_joiner_is_sealed_by_the_admitter_and_released_by_the_lease(tmp_path, monkeypatch):
    """The real joiner wait (two ranks, threads) against the real admitter
    with fake transports: receipts are read from the joiner's directory,
    sealed, delivered back; the joiner returns only after the seal AND a
    fresh lease."""
    p = plan()
    p.update(not_before=time.time() - 1, deadline=time.time() + 10)
    for key, value in {"C24_RUN_ID": "test", "MESH_FLEET_GENERATION": "abcd",
                       "MESH_START_LINE_SOURCE_SHA256": "a" * 64}.items():
        monkeypatch.setenv(key, value)
    coordinator = tmp_path / "coordinator"
    joiner_dir = tmp_path / "joiner" / LAUNCH
    coordinator.mkdir()
    rows, release = released(coordinator, p, lease=False)
    atomic_json(coordinator / "owner_lease.json", owner_lease(p, release, sequence=3))
    row = host(node=7, ranks=2, directory=str(joiner_dir))
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", row)
    delivered, results = [], []

    def put_hosts(name, value, hosts):
        from pathlib import Path
        for _node, member in hosts.items():
            value = stamp_local_delivery(value) if name == "owner_lease.json" else value
            atomic_json(Path(member["directory"]) / name, value)
        delivered.append(name)
        return {}

    def read_hosts(hosts):
        out = {}
        for node, member in hosts.items():
            out[node] = [json.loads(path.read_text()) for path in joiner_dir.glob("heartbeat-r*.json")]
        return out, {}

    put_all_calls = []

    def put_all(name, value):
        put_all_calls.append(name)
        return put_hosts(name, value, {"7": row})

    admitter = JoinAdmitter(p, coordinator, read_hosts=read_hosts, put_hosts=put_hosts, put_all=put_all,
                            log=lambda *a, **k: None)
    admitter.tick([{"node": 0, "completed_step": 1700}])           # delivers the decided launch to the joiner
    assert (joiner_dir / "release.json").exists() and (joiner_dir / "owner_lease.json").exists()
    assert json.loads((joiner_dir / ja.JOIN_HOST_NAME).read_text())["node"] == 7   # the sealed host row
    # a joiner without its delivered host row refuses before presenting anything
    with pytest.raises(RuntimeError, match="join_host.json absent"):
        ja.load_join_host(tmp_path / "nowhere", node=7, ranks=2)
    with pytest.raises(RuntimeError, match="names node 7"):
        ja.load_join_host(joiner_dir, node=8, ranks=2)

    def joiner(rank):
        results.append(ja.wait_after_join_warmup(
            directory=joiner_dir, node=7, rank=rank, ranks=2, completed=2, graph_count=1, fleet_step=1700,
            synchronize=lambda: None, hydration={"trunk": {"fragments": 2}}, log=lambda *a, **k: None))
    threads = [threading.Thread(target=joiner, args=(r,)) for r in range(2)]
    for thread in threads:
        thread.start()
    end = time.monotonic() + 5
    while len(list(joiner_dir.glob("heartbeat-r*.json"))) < 2 and time.monotonic() < end:
        time.sleep(.02)
    status = admitter.tick([{"node": 0, "completed_step": 1750}])
    assert "7" in status["admitted"] and status["admitted"]["7"]["fleet_step"] == 1700
    assert ja.JOINER_RECEIPTS_NAME in put_all_calls and status["receipts_delivered"] == {"7": 1}
    for thread in threads:
        thread.join(timeout=5)
    assert not any(t.is_alive() for t in threads) and len(results) == 2
    assert all(sorted(ja.admitted_joiners(doc)) == [7] for doc in results)
    sealed = json.loads((coordinator / ja.JOINER_RECEIPTS_NAME).read_text())
    assert sealed["joiners"]["7"]["ranks"] == 2 and sealed["sequence"] == 1
    # idempotent: the next tick re-seals nothing and reports the joiner as admitted
    status = admitter.tick([{"node": 0, "completed_step": 1760}])
    assert status["refused"] == {} and sealed == json.loads((coordinator / ja.JOINER_RECEIPTS_NAME).read_text())
    stop_presence(joiner_dir)


def test_admitter_refuses_without_fleet_step_view_partial_ranks_and_bad_rows(tmp_path):
    p = plan()
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7))
    atomic_json(coordinator / ja.JOINERS_DIR / "n0.json", host(node=0))      # an owner row: reported, skipped
    (coordinator / ja.JOINERS_DIR / "garbage.json").write_text("{")
    rows = [dict(r, phase="join") for r in join_rows(p, fleet_step=1700)]
    puts = []
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({"7": rows[:1]}, {}),
                            put_hosts=lambda name, value, hosts: puts.append(name) or {},
                            put_all=lambda name, value: puts.append(("all", name)) or {}, log=lambda *a, **k: None)
    status = admitter.tick([])
    assert "OWNER" in status["hosts"]["n0"]["error"] and "error" in status["hosts"]["garbage"]
    assert status["fleet_step"] is None and "no fleet-step view" in status["refused"]["7"]
    admitter.read_hosts = lambda hosts: ({"7": rows[:1]}, {})
    status = admitter.tick([{"node": 0, "completed_step": 1700}])
    assert "1/2 ranks" in status["refused"]["7"]
    admitter.read_hosts = lambda hosts: ({"7": rows}, {})
    status = admitter.tick([{"node": 0, "completed_step": 1700}])
    assert status["refused"] == {} and status["admitted"]["7"]["ranks"] == 2
    assert ("all", ja.JOINER_RECEIPTS_NAME) in puts and puts.count("plan.json") == 1   # static docs delivered once
    assert puts.count(ja.JOIN_HOST_NAME) == 1 and puts.count("owner_lease.json") == 3  # the lease: every pass


def test_admitter_retries_receipt_delivery_and_refuses_duplicate_positions(tmp_path):
    p = plan()
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7))
    rows = [dict(r, phase="join") for r in join_rows(p, fleet_step=1700)]
    failures = {"n": 1}
    delivered = []

    def put_hosts(name, value, hosts):
        if name == ja.JOINER_RECEIPTS_NAME and failures["n"]:
            failures["n"] -= 1
            return {"7": "ssh: connection reset"}
        delivered.append((name, sorted(hosts)))
        return {}
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({"7": rows}, {}), put_hosts=put_hosts,
                            put_all=lambda name, value: {}, log=lambda *a, **k: None)
    status = admitter.tick([{"node": 0, "completed_step": 1700}])
    assert status["admitted"]["7"]["sequence"] == 1 and status["receipts_delivered"] == {}
    assert "receipt_delivery_errors" in status
    status = admitter.tick([{"node": 0, "completed_step": 1700}])       # the joiner is sealed; delivery retried
    assert status["receipts_delivered"] == {"7": 1}
    assert (ja.JOINER_RECEIPTS_NAME, ["7"]) in delivered
    # two rows on one composer block: both refused, neither delivered to
    atomic_json(coordinator / ja.JOINERS_DIR / "n8.json", host(node=8, position=40))
    atomic_json(coordinator / ja.JOINERS_DIR / "n9.json", host(node=9, position=40))
    hosts = admitter.hosts()
    assert sorted(hosts) == ["7"]
    assert "position 40" in admitter.status["hosts"]["n8"]["error"] and "position 40" in admitter.status["hosts"]["n9"]["error"]
    # the async driver never blocks and reports the last completed pass
    first = admitter.tick_async([{"node": 0, "completed_step": 1700}])
    assert isinstance(first, dict)
    admitter._worker.join(timeout=5)
    assert not admitter._worker.is_alive() and admitter.last_status["admitted"]["7"]["sequence"] == 1


def test_progress_rides_the_member_heartbeat(tmp_path, monkeypatch):
    p = plan(); p["members"] = {"0": {"role": "owner", "ranks": 1}}
    p.update(not_before=time.time() - 1, deadline=time.time() + 10)
    for key, value in {"C24_RUN_ID": "test", "MESH_FLEET_GENERATION": "abcd",
                       "MESH_START_LINE_SOURCE_SHA256": "a" * 64}.items():
        monkeypatch.setenv(key, value)
    atomic_json(tmp_path / "plan.json", p)
    result = []
    thread = threading.Thread(target=lambda: result.append(wait_after_warmup(
        directory=tmp_path, node=0, rank=0, completed=2, graph_count=1, synchronize=lambda: None,
        log=lambda *a, **k: None)))
    thread.start()
    end = time.monotonic() + 5
    while not (tmp_path / "heartbeat-r0.json").exists() and time.monotonic() < end:
        time.sleep(.01)
    assert "completed_step" not in json.loads((tmp_path / "heartbeat-r0.json").read_text())
    note_progress(tmp_path, 1234)
    end = time.monotonic() + 5
    while time.monotonic() < end:
        row = json.loads((tmp_path / "heartbeat-r0.json").read_text())
        if row.get("completed_step") == 1234:
            break
        time.sleep(.05)
    assert row["completed_step"] == 1234 and ja.fleet_step_view(p, [row]) == 1234
    release = release_document(p, [json.loads((tmp_path / "ready-r0.json").read_text())], now=time.time())
    atomic_json(tmp_path / "release.json", release)
    atomic_json(tmp_path / "commit.json", phase_document(release, "commit"))
    atomic_json(tmp_path / "run.json", phase_document(release, "run"))
    atomic_json(tmp_path / "owner_lease.json", stamp_local_delivery(owner_lease(p, release, sequence=1)))
    thread.join(timeout=3)
    assert result
    stop_presence(tmp_path)


def test_coordinator_loop_runs_join_admission_and_publishes_fleet_step(tmp_path, monkeypatch):
    """The real ``_coordinate`` loop with a joiner row: status.json carries
    the fleet step and the joiners block; the lease put reaches the joiner."""
    import ops.fleet.start_line as coordinator
    p = plan(); rows = receipts(p)
    release_holder, sent, phase = [], [], ["ready"]

    def collect(_plan, *, owners_only=False, reused=None):
        assert reused in (None, {})        # pre-release sweeps pass nothing; the supervisor tick passes an empty map
        live = rows[:2] if owners_only else rows
        return [dict(r, phase=phase[0], release_sha256=digest(release_holder[0]) if release_holder else None,
                     completed_step=1800) for r in live], {}

    def put(_plan, name, value):
        sent.append(name)
        if name == "release.json":
            release_holder[:] = [value]
            phase[0] = "armed"
        if name == "commit.json":
            phase[0] = "committed"
        if name == "run.json":
            phase[0] = "running"
        return {}, {}
    joiner_row = host(node=7)
    joined_rows = [dict(r, phase="join") for r in join_rows(p, fleet_step=1790)]
    joiner_puts = []
    monkeypatch.setattr(coordinator, "collect", collect)
    monkeypatch.setattr(coordinator, "put", put)
    monkeypatch.setattr(coordinator, "collect_joiners", lambda hosts: ({"7": joined_rows}, {}))
    monkeypatch.setattr(coordinator, "put_joiners", lambda name, value, hosts: joiner_puts.append((name, sorted(hosts))) or {})
    monkeypatch.setattr(coordinator.time, "time", lambda: 1201)
    atomic_json(tmp_path / ja.JOINERS_DIR / "n7.json", joiner_row)
    coordinator.coordinate(p, tmp_path, supervise=False)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["fleet_step"] == 1800 and status["joiners"]["admitted"]["7"]["fleet_step"] == 1790
    assert json.loads((tmp_path / ja.JOINER_RECEIPTS_NAME).read_text())["sequence"] == 1
    # the owners' lease path never carries joiner SSH; the admitter delivers to joiners on its own lane
    assert sent[-1] == ja.JOINER_RECEIPTS_NAME and sent[-2] == "owner_lease.json"
    for name in ("plan.json", "release.json", "run.json", ja.JOIN_HOST_NAME, "owner_lease.json", ja.JOINER_RECEIPTS_NAME):
        assert (name, ["7"]) in joiner_puts
    lease = json.loads((tmp_path / "owner_lease.json").read_text())
    assert "7:0" not in lease["owners"]                                   # never required


def test_admitter_delivers_the_assignment_documents_and_redelivers_new_revisions(tmp_path):
    """The v12 soak's cold_join post-admission hang (2026-09-12): the coordinator put the
    assignment document to plan MEMBERS only and the admitter forwarded
    ``<launch>/owner_assignment.json`` -- a file nobody wrote -- so a joined trainer's
    LaunchGate waited for the assignment forever. Now owner_failover keeps the delivered
    documents in the launch dir and the admitter delivers them to every joiner host on its
    first pass and again whenever their content changes (a new revision, a cold adopter's
    receipts), never a stale copy and never a redundant put."""
    p = plan()
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", host(node=7))
    doc_r1 = {"schema": "owner_assignment_document:1", "assignment_revision": 1, "assignment_digest": "d1", "sequence": 3}
    atomic_json(coordinator / "owner_assignment.json", doc_r1)
    puts = []
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({}, {}),
                            put_hosts=lambda name, value, hosts: puts.append((name, sorted(hosts), value)) or {},
                            put_all=lambda name, value: {}, log=lambda *a, **k: None)
    rows = [{"node": 0, "completed_step": 1700}]
    admitter.tick(rows)
    delivered = [(n, h, v) for n, h, v in puts if n == "owner_assignment.json"]
    assert delivered == [("owner_assignment.json", ["7"], doc_r1)]       # within the first pass, after its row
    assert not [n for n, _, _ in puts if n == "adopter_receipts.json"]   # no cold adopter: nothing to deliver
    admitter.tick(rows)
    assert [n for n, _, _ in puts].count("owner_assignment.json") == 1  # unchanged: no redundant put
    # a later assignment revision (an adoption activated) is re-delivered
    doc_r2 = dict(doc_r1, assignment_revision=2, assignment_digest="d2", sequence=9)
    atomic_json(coordinator / "owner_assignment.json", doc_r2)
    receipts_doc = {"schema": "adopter_receipts:1", "assignment_digest": "d2", "sequence": 9, "receipts": {"8": {}}}
    atomic_json(coordinator / "adopter_receipts.json", receipts_doc)
    admitter.tick(rows)
    assert [v["assignment_revision"] for n, _, v in puts if n == "owner_assignment.json"] == [1, 2]
    assert [(h, v) for n, h, v in puts if n == "adopter_receipts.json"] == [(["7"], receipts_doc)]
    # a NEW joiner host receives the current documents on ITS first pass; the old one nothing new
    atomic_json(coordinator / ja.JOINERS_DIR / "n9.json", host(node=9, position=13, composer_start=92))
    admitter.tick(rows)
    assert [(h, v["assignment_revision"]) for n, h, v in puts if n == "owner_assignment.json"] == [(["7"], 1), (["7"], 2), (["9"], 2)]
    assert [h for n, h, v in puts if n == "adopter_receipts.json"] == [["7"], ["9"]]
    assert "assignment_delivery_errors" not in admitter.status
    # a failed put is retried on the next pass, only for the failed host
    fails = {"on": True}
    admitter.put_hosts = lambda name, value, hosts: (puts.append((name, sorted(hosts), value)) or
                                                   ({"9": "ssh timeout"} if (fails["on"] and "9" in hosts and name == "owner_assignment.json") else {}))
    atomic_json(coordinator / "owner_assignment.json", dict(doc_r2, assignment_revision=3, assignment_digest="d3"))
    admitter.tick(rows)
    assert admitter.status["assignment_delivery_errors"] == {"9": "ssh timeout"}
    fails["on"] = False
    admitter.tick(rows)
    assert [h for n, h, v in puts if n == "owner_assignment.json" and v["assignment_revision"] == 3] == [["7", "9"], ["9"]]
    assert "assignment_delivery_errors" not in admitter.status


def test_an_admitted_joiner_that_adopted_keeps_its_row_as_the_presence_lane(tmp_path):
    """D3' join-world ownership (soak join3): once a SEALED admitted joiner adopts a slot it is an
    owner, and THIS registration row stays its presence / delivery lane -- refusing it (the
    "owners never join" rule) cut the adopter off its own lease within one TTL. An unsealed row
    for a live holder, a pending verdict or a plan without spare_ids keeps the refusal."""
    p = plan()
    p["spare_ids"] = [7, 8]
    p["owner_loss"] = {"joiner_ownership": True}          # the dormant D3' path (v13: joiners never adopt)
    coordinator = tmp_path / "c"
    coordinator.mkdir()
    released(coordinator, p)
    row = host(node=7)
    atomic_json(coordinator / ja.JOINERS_DIR / "n7.json", row)
    atomic_json(coordinator / "owner_assignment.json", {"active": {"checkpoint_slot_to_node": {"0": 7}}, "pending": None})
    admitter = JoinAdmitter(p, coordinator, read_hosts=lambda hosts: ({}, {}), put_hosts=lambda *a: {},
                            put_all=lambda *a: {}, log=lambda *a, **k: None)

    def sealed(state, host_sha256=digest(row)):
        return {"joiners": {"7": {"ranks": 2, "host_sha256": host_sha256, "admission": {"state": state}}}}

    admitter.document = sealed("admitted")
    assert sorted(admitter.hosts()) == ["7"]                                      # the holder keeps its lane
    admitter.document = sealed("pending")                                         # quarantine not yet passed
    assert admitter.hosts() == {} and "holds (or is pending" in admitter.status["hosts"]["n7"]["error"]
    admitter.document = sealed("admitted", host_sha256="f" * 64)                  # sealed under ANOTHER registration
    assert admitter.hosts() == {}
    admitter.document = None                                                      # never sealed
    assert admitter.hosts() == {}
    del p["spare_ids"]                                                            # no join-world ownership
    admitter.document = sealed("admitted")
    assert admitter.hosts() == {}
