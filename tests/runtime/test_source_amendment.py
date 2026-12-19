"""Source amendments (hot patches of a sealed launch), USER 2026-09-12:
"we must be able to patch prod live and use new hashes, unquestionably."

The ledger is authenticated and chained; a hash is authorized only for the
nodes and roles an ACTIVE entry names; owners are refused; a fleet-protocol
amendment is never active; revocation refuses the hash at every later boot;
the entry guard, the join host/receipt validation and the admitter's
delivery all honour exactly the ledger and nothing else.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from mesh.runtime import join_admission as ja
from mesh.runtime import source_amendment as sa
from mesh.runtime.start_line import SCHEMA, atomic_json, digest, validate_environment

SECRET = b"unit-test-launch-secret"
LAUNCH = "unique-launch-001"
PLAN_SHA = "a" * 64
PATCH_SHA = "b" * 64
PATCH2_SHA = "c" * 64
MANIFEST_SHA = "d" * 64


@pytest.fixture(autouse=True)
def _secret(monkeypatch):
    monkeypatch.delenv("MESH_CHECKPOINT_WAVE_SECRET_FILE", raising=False)
    monkeypatch.setenv("MESH_PX_RDA_SECRET", SECRET.decode())
    monkeypatch.delenv("MESH_START_LINE_SOURCE_SHA256", raising=False)


def plan():
    return {"schema": SCHEMA, "launch_id": LAUNCH, "run_id": "test", "generation": "abcd",
            "source_sha256": PLAN_SHA, "warmup_steps": 2, "not_before": 1200., "deadline": 1260.,
            "members": {"0": {"role": "owner", "ranks": 2}, "16": {"role": "learner", "ranks": 2}}}


ROLLBACK = "old binary reads the patched node's local state read-compatibly; no persisted format change"


def amendment(p, seq=1, *, parent=PLAN_SHA, sha=PATCH_SHA, nodes=(16,), roles=("learner", "standby"),
              compat="box-local", touched=("mesh/runtime/promotion_trigger.py",), previous=None):
    previous = digest(p) if previous is None else previous
    return sa.sign_entry(sa.amendment_entry(
        plan=p, sequence=seq, parent_source_sha256=parent, source_sha256=sha, release_manifest_sha256=MANIFEST_SHA,
        deployment_name="mesh_release_x", nodes=nodes, roles=roles, compat_class=compat, touched_files=touched,
        attestation="reviewed persisted state and failure semantics against old readers", reason="n16 lockstep fix",
        previous_entry_sha256=previous, rollback_contract=ROLLBACK, created_at=1.0), SECRET)


def revocation(p, seq, revokes, previous, reason="rolled back"):
    return sa.sign_entry(sa.revocation_entry(plan=p, sequence=seq, revokes=revokes, reason=reason,
                                             previous_entry_sha256=previous, created_at=2.0), SECRET)


def test_entries_are_signed_chained_and_authorize_only_named_nodes(tmp_path):
    p = plan()
    ledger = sa.Ledger.load(tmp_path, p, SECRET)
    assert ledger.entries == [] and ledger.authorized_hashes(16, "learner") == {PLAN_SHA}
    entry = amendment(p)
    assert sa.verify_signature(entry, SECRET) and not sa.verify_signature(entry, b"other")
    ledger.append(tmp_path, entry) if False else None  # append needs the env secret; use the explicit path below
    (tmp_path / sa.LEDGER_DIR).mkdir()
    (tmp_path / sa.LEDGER_DIR / sa.LEDGER_NAME).write_text(json.dumps(entry) + "\n")
    ledger = sa.Ledger.load(tmp_path, p, SECRET)
    assert ledger.authorizes(16, "learner", PATCH_SHA) and ledger.authorizes(16, "standby", PATCH_SHA)
    assert not ledger.authorizes(17, "learner", PATCH_SHA)           # a different node
    assert not ledger.authorizes(16, "owner", PATCH_SHA)             # a different role
    assert ledger.authorizes(16, "learner", PLAN_SHA)                # the plan's hash always
    assert sa.authorized_source(p, None, 16, "learner", PLAN_SHA) and not sa.authorized_source(p, None, 16, "learner", PATCH_SHA)
    # Tampering, wrong plan, sequence gaps and unknown parents all refuse the WHOLE ledger.
    tampered = dict(entry, reason="something else")
    with pytest.raises(sa.AmendmentError, match="invalid signature"):
        sa.Ledger.verify_entries(p, [tampered], SECRET)
    other = dict(p, run_id="other")
    with pytest.raises(sa.AmendmentError, match="another launch"):
        sa.Ledger.verify_entries(other, [entry], SECRET)
    with pytest.raises(sa.AmendmentError, match="sequence gap"):
        sa.Ledger.verify_entries(p, [amendment(p, seq=2)], SECRET)
    head = sa.entry_sha256(entry)
    with pytest.raises(sa.AmendmentError, match="unknown parent"):
        sa.Ledger.verify_entries(p, [entry, amendment(p, seq=2, parent="e" * 64, sha=PATCH2_SHA, previous=head)], SECRET)
    # Every entry binds the hash of the preceding one: explicit history, no splicing.
    with pytest.raises(sa.AmendmentError, match="history fork"):
        sa.Ledger.verify_entries(p, [entry, amendment(p, seq=2, parent=PATCH_SHA, sha=PATCH2_SHA, previous=digest(p))], SECRET)
    # Chaining on an earlier amendment is fine; the delivered document round-trips.
    chained = sa.Ledger.verify_entries(p, [entry, amendment(p, seq=2, parent=PATCH_SHA, sha=PATCH2_SHA, previous=head)], SECRET)
    assert chained.authorized_hashes(16, "learner") == {PLAN_SHA, PATCH_SHA, PATCH2_SHA}
    doc = chained.document()
    assert sa.Ledger.from_document(doc, p, SECRET).digest() == chained.digest()
    with pytest.raises(sa.AmendmentError, match="another launch"):
        sa.Ledger.from_document(dict(doc, plan_sha256="0" * 64), p, SECRET)
    with pytest.raises(sa.AmendmentError, match="sequence does not match"):
        sa.Ledger.from_document(dict(doc, sequence=1), p, SECRET)


def test_owners_fleet_protocol_and_revocations(tmp_path):
    p = plan()
    with pytest.raises(sa.AmendmentError, match="OWNER"):
        amendment(p, nodes=(0,))
    with pytest.raises(sa.AmendmentError, match="roles"):
        amendment(p, roles=("owner",))
    with pytest.raises(sa.AmendmentError, match="NEW source hash"):
        amendment(p, sha=PLAN_SHA)
    with pytest.raises(sa.AmendmentError, match="attestation"):
        sa.amendment_entry(plan=p, sequence=1, parent_source_sha256=PLAN_SHA, source_sha256=PATCH_SHA,
                           release_manifest_sha256=MANIFEST_SHA, deployment_name="x", nodes=[16], roles=["learner"],
                           compat_class="box-local", touched_files=[], attestation="short", reason="r",
                           previous_entry_sha256=digest(p), rollback_contract=ROLLBACK)
    with pytest.raises(sa.AmendmentError, match="rollback contract"):
        sa.amendment_entry(plan=p, sequence=1, parent_source_sha256=PLAN_SHA, source_sha256=PATCH_SHA,
                           release_manifest_sha256=MANIFEST_SHA, deployment_name="x", nodes=[16], roles=["learner"],
                           compat_class="box-local", touched_files=[], attestation="reviewed state and failure semantics",
                           reason="r", previous_entry_sha256=digest(p), rollback_contract="tbd")
    # A fleet-protocol amendment is recorded but never active.
    proto = amendment(p, compat="fleet-protocol", touched=("mesh/runtime/backbone/server.py",))
    ledger = sa.Ledger.verify_entries(p, [proto], SECRET)
    assert proto["active"] is False and ledger.active_amendments() == [] and not ledger.authorizes(16, "learner", PATCH_SHA)
    forged = sa.sign_entry(dict(proto, active=True), SECRET)
    with pytest.raises(sa.AmendmentError, match="non box-local"):
        sa.Ledger.verify_entries(p, [forged], SECRET)
    # Revocation: the hash is refused afterwards; revoking nothing is refused.
    entry = amendment(p)
    revoke = revocation(p, 2, 1, sa.entry_sha256(entry))
    ledger = sa.Ledger.verify_entries(p, [entry, revoke], SECRET)
    assert not ledger.authorizes(16, "learner", PATCH_SHA) and ledger.revoked_sequences() == {1}
    with pytest.raises(sa.AmendmentError, match="no earlier amendment"):
        sa.Ledger.verify_entries(p, [revocation(p, 1, 5, digest(p))], SECRET)
    assert sa.classify_touched(["mesh/model/hybrid.py"]) == "box-local"
    assert sa.classify_touched(["mesh/model/hybrid.py", "ops/fleet/start_line.py"]) == "fleet-protocol"
    assert sa.touched_between({"files": {"a": "1", "b": "2"}}, {"files": {"a": "1", "b": "3", "c": "4"}}) == ["b", "c"]


def test_entry_guard_honours_only_the_ledger(monkeypatch):
    p = plan()
    ledger = sa.Ledger.verify_entries(p, [amendment(p)], SECRET)
    for key, value in {"C24_RUN_ID": "test", "MESH_FLEET_GENERATION": "abcd"}.items():
        monkeypatch.setenv(key, value)
    patched_row = {"required_env": {"MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}, "role": "learner"}
    # Sealed hash: fine with or without a ledger.
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PLAN_SHA)
    validate_environment(p, 16, member={"required_env": {}})
    validate_environment(p, 16, member={"required_env": {}}, amendments=ledger)
    # Patched hash: refused without a ledger, accepted with one for the named node, refused for another node.
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PATCH_SHA)
    with pytest.raises(RuntimeError, match="unauthorized_source"):
        validate_environment(p, 16, member=patched_row)
    validate_environment(p, 16, member=patched_row, amendments=ledger)
    with pytest.raises(RuntimeError, match="unauthorized_source"):
        validate_environment(p, 17, member=dict(patched_row), amendments=ledger)
    # The member row must have been rendered for the patched hash (a patched wrapper), never the old one.
    with pytest.raises(RuntimeError, match="member_row_not_rendered"):
        validate_environment(p, 16, member={"required_env": {"MESH_START_LINE_SOURCE_SHA256": PLAN_SHA}, "role": "learner"},
                             amendments=ledger)
    # A revoked hash is refused at boot.
    first = amendment(p)
    revoked = sa.Ledger.verify_entries(p, [first, revocation(p, 2, 1, sa.entry_sha256(first))], SECRET)
    with pytest.raises(RuntimeError, match="unauthorized_source"):
        validate_environment(p, 16, member=patched_row, amendments=revoked)


def test_join_host_row_and_receipt_carry_the_authorized_hash(monkeypatch):
    p = plan()
    ledger = sa.Ledger.verify_entries(p, [amendment(p)], SECRET)
    row = ja.join_host_row(node=16, ssh_target="root@joiner:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                           ranks=2, required_env={"MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}, composer_start=128,
                           position=16, name="box-3", allocated_at=1.0, expires_at=4.0e9)
    with pytest.raises(ValueError, match="no active amendment"):
        ja.validate_join_host(p, row)
    ja.validate_join_host(p, row, amendments=ledger)
    with pytest.raises(ValueError, match="no active amendment"):
        ja.validate_join_host(p, dict(row, node=17, position=17), amendments=ledger)
    # The receipt reports the hash the process runs; it must be the row's.
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PATCH_SHA)
    receipt = ja.join_receipt(p, node=16, rank=0, ranks=2, completed=2, graph_count=1, fleet_step=1700,
                              host_sha256=digest(row), amendments_sequence=1)
    assert receipt["source_sha256"] == PATCH_SHA and receipt["amendments_sequence"] == 1
    ja.validate_join_receipt(p, receipt, host=row, fleet_step=1700, amendments=ledger)
    # A receipt produced against an OLDER ledger than the authorizing entry is refused (stale replay at boot).
    with pytest.raises(ValueError, match="older than the entry"):
        ja.validate_join_receipt(p, dict(receipt, amendments_sequence=0), host=row, fleet_step=1700, amendments=ledger)
    with pytest.raises(ValueError, match="no active amendment"):
        ja.validate_join_receipt(p, receipt, host=row, fleet_step=1700)
    with pytest.raises(ValueError, match="source hash does not match"):
        ja.validate_join_receipt(p, dict(receipt, source_sha256=PLAN_SHA), host=row, fleet_step=1700, amendments=ledger)


def test_delivered_document_is_verified_and_loaded_by_the_boot_path(tmp_path):
    p = plan()
    ledger = sa.Ledger.verify_entries(p, [amendment(p)], SECRET)
    assert sa.Ledger.load_delivered(tmp_path, p, SECRET) is None
    atomic_json(tmp_path / sa.DOCUMENT_NAME, ledger.document())
    loaded = sa.Ledger.load_delivered(tmp_path, p, SECRET)
    assert loaded.authorizes(16, "learner", PATCH_SHA)
    doc = ledger.document(); doc["entries"][0]["authorized"]["nodes"] = [16, 17]
    atomic_json(tmp_path / sa.DOCUMENT_NAME, doc)
    with pytest.raises(sa.AmendmentError, match="invalid signature"):
        sa.Ledger.load_delivered(tmp_path, p, SECRET)


def test_admitter_delivers_the_ledger_and_re_delivers_on_change(tmp_path):
    from ops.fleet.join_admission import JoinAdmitter
    from mesh.runtime.start_line import (owner_lease, phase_document, ready_receipt, release_document,
                                         stamp_local_delivery)
    p = plan()
    rows = [ready_receipt(p, node=int(n), rank=r, completed=2, graph_count=1) for n, m in p["members"].items() for r in range(m["ranks"])]
    release = release_document(p, rows, now=p["not_before"] + 0.5)
    for name, value in (("plan.json", p), ("release.json", release), ("commit.json", phase_document(release, "commit")),
                        ("run.json", phase_document(release, "run")),
                        ("owner_lease.json", stamp_local_delivery(owner_lease(p, release, sequence=1)))):
        atomic_json(tmp_path / name, value)
    delivered = []
    put_hosts = lambda name, value, hosts: delivered.append((name, sorted(hosts))) or {}
    atomic_json(tmp_path / "owner_assignment.json", {"active": {"checkpoint_slot_to_node": {"0": 0}, "retired_slots": []}})
    admitter = JoinAdmitter(p, tmp_path, read_hosts=lambda hosts: ({}, {}), put_hosts=put_hosts, put_all=lambda n, v: {})
    row = ja.join_host_row(node=16, ssh_target="root@joiner:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                           ranks=2, required_env={"MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}, composer_start=128,
                           position=16, name="box-3", allocated_at=1.0, expires_at=4.0e9)
    (tmp_path / ja.JOINERS_DIR).mkdir()
    atomic_json(tmp_path / ja.JOINERS_DIR / "n16.json", row)
    # No ledger: the patched row is refused and nothing amendment-related is delivered.
    admitter.tick([])
    assert "no active amendment" in admitter.status["hosts"]["n16"]["error"]
    assert not any(name == sa.DOCUMENT_NAME for name, _ in delivered)
    # Stage the amendment (as the operator tool does): the row validates, the ledger is delivered once.
    ledger = sa.Ledger.load(tmp_path, p, SECRET)
    ledger.append(tmp_path, amendment(p))
    admitter.tick([]); admitter.tick([])
    assert admitter.status["hosts"]["n16"].get("node") == 16
    assert [h for name, h in delivered if name == sa.DOCUMENT_NAME] == [["16"]]
    assert admitter.status["amendments"] == {"sequence": 1, "active": [1], "revoked": []}
    # A revocation changes the document: re-delivered once; the row is refused again.
    ledger.append(tmp_path, revocation(p, 2, 1, ledger.head_hash, reason="rollback"))
    admitter.tick([]); admitter.tick([])
    assert [h for name, h in delivered if name == sa.DOCUMENT_NAME] == [["16"], ["16"]]
    assert "no active amendment" in admitter.status["hosts"]["n16"]["error"]
    # A tampered ledger authorizes nothing and is reported, never crashing the tick.
    path = tmp_path / sa.LEDGER_DIR / sa.LEDGER_NAME
    path.write_text(path.read_text().replace("rollback", "rollbacK"))
    admitter.tick([])
    assert "invalid signature" in admitter.status["amendments"]["error"]


def test_delivered_head_refuses_replay_of_an_older_ledger(tmp_path):
    """Reviewer 2026-09-12 reproduction: an earlier signed ledger (before the
    revocation) authorized the hash again. The host now records the highest
    verified head durably and refuses anything behind it."""
    p = plan()
    first = amendment(p)
    with_revocation = sa.Ledger.verify_entries(p, [first, revocation(p, 2, 1, sa.entry_sha256(first))], SECRET)
    older = sa.Ledger.verify_entries(p, [first], SECRET)
    atomic_json(tmp_path / sa.DOCUMENT_NAME, with_revocation.document())
    assert sa.Ledger.load_delivered(tmp_path, p, SECRET).authorizes(16, "learner", PATCH_SHA) is False
    head = json.loads((tmp_path / sa.HEAD_NAME).read_text())
    assert head["sequence"] == 2
    atomic_json(tmp_path / sa.DOCUMENT_NAME, older.document())          # replayed older ledger
    with pytest.raises(sa.AmendmentError, match="replay refused"):
        sa.Ledger.load_delivered(tmp_path, p, SECRET)
    # A different history at the same sequence is a fork.
    other = sa.Ledger.verify_entries(p, [first, revocation(p, 2, 1, sa.entry_sha256(first), reason="other text")], SECRET)
    atomic_json(tmp_path / sa.DOCUMENT_NAME, other.document())
    with pytest.raises(sa.AmendmentError, match="forks the observed head"):
        sa.Ledger.load_delivered(tmp_path, p, SECRET)


def test_concurrent_appends_take_distinct_sequences_and_the_ledger_stays_verifiable(tmp_path):
    """Reviewer 2026-09-12 reproduction: two commands both appended sequence 1
    and the ledger became unverifiable. The transaction lock serializes
    load -> verify -> allocate -> append; the loser sees the winner's head."""
    import threading
    p = plan()
    results = []

    def worker(sha):
        try:
            with sa.Ledger.transaction(tmp_path, p, SECRET) as ledger:
                entry = amendment(p, seq=ledger.next_sequence, sha=sha, previous=ledger.head_hash)
                ledger.append_locked(entry)
                results.append(("ok", entry["sequence"], sha))
        except sa.AmendmentError as exc:
            results.append(("refused", str(exc)))
    threads = [threading.Thread(target=worker, args=(sha,)) for sha in (PATCH_SHA, PATCH2_SHA)]
    for t in threads: t.start()
    for t in threads: t.join()
    ledger = sa.Ledger.load(tmp_path, p, SECRET)
    assert [e["sequence"] for e in ledger.entries] == [1, 2] and len(ledger.active_amendments()) == 2
    assert sorted(r[1] for r in results) == [1, 2]
    # A stale entry (built against an old head) is refused instead of corrupting the chain.
    stale = amendment(p, seq=1, sha="f" * 64, previous=digest(p))
    with pytest.raises(sa.AmendmentError, match="concurrent append"):
        with sa.Ledger.transaction(tmp_path, p, SECRET) as fresh:
            fresh.append_locked(stale)
    # Torn tail recovery: an interrupted append leaves a partial last line that is truncated on load.
    path = tmp_path / sa.LEDGER_DIR / sa.LEDGER_NAME
    with path.open("ab") as fh: fh.write(b'{"schema": "source_amendment:1", "seq')
    assert [e["sequence"] for e in sa.Ledger.load(tmp_path, p, SECRET).entries] == [1, 2]
    with path.open("ab") as fh: fh.write(b'garbage\n')
    with pytest.raises(sa.AmendmentError, match="corrupt"):
        sa.Ledger.load(tmp_path, p, SECRET)


def test_live_owner_exclusion_uses_the_assignment_not_the_plan(tmp_path):
    p = plan()
    # n16 is a plan learner that has since adopted checkpoint slot 15 (retired 7 is ignored).
    atomic_json(tmp_path / "owner_assignment.json", {"active": {"checkpoint_slot_to_node": {"0": 0, "15": 16, "7": 3},
                                                               "retired_slots": [7]}})
    assert sa.live_owner_nodes(tmp_path) == {0, 16}
    from ops.fleet.join_admission import JoinAdmitter
    from mesh.runtime.start_line import owner_lease, phase_document, ready_receipt, release_document, stamp_local_delivery
    rows = [ready_receipt(p, node=int(n), rank=r, completed=2, graph_count=1) for n, m in p["members"].items() for r in range(m["ranks"])]
    release = release_document(p, rows, now=p["not_before"] + 0.5)
    for name, value in (("plan.json", p), ("release.json", release), ("commit.json", phase_document(release, "commit")),
                        ("run.json", phase_document(release, "run")),
                        ("owner_lease.json", stamp_local_delivery(owner_lease(p, release, sequence=1)))):
        atomic_json(tmp_path / name, value)
    admitter = JoinAdmitter(p, tmp_path, read_hosts=lambda hosts: ({}, {}), put_hosts=lambda n, v, h: {}, put_all=lambda n, v: {})
    row = ja.join_host_row(node=16, ssh_target="root@joiner:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                           ranks=2, required_env={}, composer_start=128, position=16, name="box-3", allocated_at=1.0, expires_at=4.0e9)
    (tmp_path / ja.JOINERS_DIR).mkdir()
    atomic_json(tmp_path / ja.JOINERS_DIR / "n16.json", row)
    admitter.tick([])
    assert "currently holds (or is pending to hold)" in admitter.status["hosts"]["n16"]["error"]


def test_terminal_records_verify_across_authorized_hashes(monkeypatch):
    """Reviewer 2026-09-12 reproduction: a patched learner's signed intent was
    refused by the (plan-hash) model-save service and vice versa."""
    from mesh.runtime import model_export_final as mef
    p = plan()
    ledger = sa.Ledger.verify_entries(p, [amendment(p)], SECRET)
    monkeypatch.setattr(mef, "fingerprint", lambda: "cfg", raising=False)
    import mesh.runtime.trunk_syncer.successor as succ
    monkeypatch.setattr(succ, "fingerprint", lambda: "cfg")
    key = mef.receipt_key("test", "abcd", 16, intent=True, assignment_digest="d" * 32)
    base = dict(schema="model_export_final_intent_v1", writer_term=1, run_id="test", generation="abcd", node_id=16,
                assignment_digest="d" * 32, assignment_revision=1)
    # The patched node signs with its own hash ...
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PATCH_SHA)
    signed = mef.sign_record(key, base)
    assert signed["source_sha256"] == PATCH_SHA
    # ... the service (plan hash) refuses it without the ledger, accepts it with it, and refuses the same
    # record if it came from a node the ledger does not authorize.
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PLAN_SHA)
    mef.register_source_authority(PLAN_SHA, None)
    with pytest.raises(ValueError, match="source archive mismatch"):
        mef.verify_record(key, mef.encoded(signed), run_id="test")
    mef.register_source_authority(PLAN_SHA, ledger)
    assert mef.verify_record(key, mef.encoded(signed), run_id="test")["node_id"] == 16
    key17 = mef.receipt_key("test", "abcd", 17, intent=True, assignment_digest="d" * 32)
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PATCH_SHA)
    signed17 = mef.sign_record(key17, dict(base, node_id=17))
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PLAN_SHA)
    with pytest.raises(ValueError, match="source archive mismatch"):
        mef.verify_record(key17, mef.encoded(signed17), run_id="test")
    # And the patched node accepts the service's fleet-scoped record (plan hash).
    fkey = mef.finalizing_key("test", "abcd", "d" * 32)
    fin = mef.sign_record(fkey, dict(schema="model_export_finalizing_v1", writer_term=1, run_id="test", generation="abcd",
                                     assignment_digest="d" * 32, assignment_revision=1, owners=[0]))
    monkeypatch.setenv("MESH_START_LINE_SOURCE_SHA256", PATCH_SHA)
    mef.register_source_authority(PLAN_SHA, ledger)
    assert mef.verify_record(fkey, mef.encoded(fin), run_id="test")["owners"] == [0]
    mef.register_source_authority(PLAN_SHA, None)


def test_patched_joiner_passes_the_real_post_warmup_and_sealing_path(tmp_path, monkeypatch):
    """The actual production functions (reviewer 2026-09-12 #1): a joiner on
    the PATCHED hash, with the ledger delivered next to its host row, passes
    wait_after_join_warmup and is sealed by the admitter; without the ledger
    it is refused at post-warmup."""
    import threading, time
    from ops.fleet.join_admission import JoinAdmitter
    from mesh.runtime.start_line import (owner_lease, phase_document, ready_receipt, release_document,
                                         stamp_local_delivery, stop_presence)
    p = plan(); p.update(not_before=time.time() - 1, deadline=time.time() + 10)
    for key, value in {"C24_RUN_ID": "test", "MESH_FLEET_GENERATION": "abcd", "MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}.items():
        monkeypatch.setenv(key, value)
    coordinator = tmp_path / "coordinator"; coordinator.mkdir()
    joiner_dir = tmp_path / "joiner" / LAUNCH
    rows = [ready_receipt(p, node=int(n), rank=r, completed=2, graph_count=1) for n, m in p["members"].items() for r in range(m["ranks"])]
    release = release_document(p, rows, now=p["not_before"] + 0.5)
    for name, value in (("plan.json", p), ("release.json", release), ("commit.json", phase_document(release, "commit")),
                        ("run.json", phase_document(release, "run"))):
        atomic_json(coordinator / name, value)
    atomic_json(coordinator / "owner_lease.json", owner_lease(p, release, sequence=3))
    row = ja.join_host_row(node=16, ssh_target="root@joiner:22", directory=str(joiner_dir), ranks=2,
                           required_env={"MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}, composer_start=128, position=16,
                           name="box-3", allocated_at=1.0, expires_at=4.0e9)
    (coordinator / ja.JOINERS_DIR).mkdir(); atomic_json(coordinator / ja.JOINERS_DIR / "n16.json", row)
    atomic_json(coordinator / "owner_assignment.json", {"active": {"checkpoint_slot_to_node": {"0": 0}, "retired_slots": []}})
    ledger = sa.Ledger.load(coordinator, p, SECRET); ledger.append(coordinator, amendment(p))

    def put_hosts(name, value, hosts):
        for _n, member in hosts.items():
            value = stamp_local_delivery(value) if name == "owner_lease.json" else value
            atomic_json(pathlib.Path(member["directory"]) / name, value)
        return {}
    def read_hosts(hosts):
        return {n: [json.loads(f.read_text()) for f in joiner_dir.glob("heartbeat-r*.json")] for n in hosts}, {}
    admitter = JoinAdmitter(p, coordinator, read_hosts=read_hosts, put_hosts=put_hosts,
                            put_all=lambda n, v: put_hosts(n, v, {"16": row}), log=lambda *a, **k: None)
    admitter.tick([{"node": 0, "completed_step": 1700}])
    assert (joiner_dir / sa.DOCUMENT_NAME).exists() and (joiner_dir / ja.JOIN_HOST_NAME).exists()
    # Without the delivered ledger the real post-warmup guard refuses the patched hash.
    (joiner_dir / sa.DOCUMENT_NAME).rename(joiner_dir / "amendments.hidden")
    with pytest.raises(ValueError, match="no active amendment"):
        ja.wait_after_join_warmup(directory=joiner_dir, node=16, rank=0, ranks=2, completed=2, graph_count=1,
                                  fleet_step=1700, synchronize=lambda: None, log=lambda *a, **k: None)
    (joiner_dir / "amendments.hidden").rename(joiner_dir / sa.DOCUMENT_NAME)
    results = []
    def joiner(rank):
        results.append(ja.wait_after_join_warmup(directory=joiner_dir, node=16, rank=rank, ranks=2, completed=2,
                                                 graph_count=1, fleet_step=1700, synchronize=lambda: None,
                                                 log=lambda *a, **k: None))
    threads = [threading.Thread(target=joiner, args=(r,)) for r in range(2)]
    for t in threads: t.start()
    end = time.monotonic() + 5
    while len(list(joiner_dir.glob("heartbeat-r*.json"))) < 2 and time.monotonic() < end: time.sleep(.02)
    status = admitter.tick([{"node": 0, "completed_step": 1750}])
    assert "16" in status["admitted"], status.get("refused")
    for t in threads: t.join(timeout=5)
    assert len(results) == 2 and all(sorted(ja.admitted_joiners(doc)) == [16] for doc in results)
    sealed = json.loads((coordinator / ja.JOINER_RECEIPTS_NAME).read_text())
    assert sealed["joiners"]["16"]["ranks"] == 2
    receipt = json.loads((joiner_dir / "join-r0.json").read_text())
    assert receipt["source_sha256"] == PATCH_SHA and receipt["amendments_sequence"] == 1
    stop_presence(joiner_dir)


def test_head_record_never_moves_backwards_under_concurrent_readers(tmp_path):
    """Reviewer 2026-09-12 reproduction: a delayed sequence-1 reader persisted
    its head AFTER another reader had recorded sequence 2. The read-compare-
    persist now runs under a host-wide lock; a reader that arrives late sees
    the newer head and refuses instead of regressing it."""
    import threading, fcntl
    p = plan()
    first = amendment(p)
    seq1 = sa.Ledger.verify_entries(p, [first], SECRET)
    seq2 = sa.Ledger.verify_entries(p, [first, revocation(p, 2, 1, sa.entry_sha256(first))], SECRET)
    d1 = tmp_path / "reader1"; d2 = tmp_path / "reader2"; d1.mkdir(); d2.mkdir()
    # Both readers share one host directory in production; emulate the interleaving with the lock held by the test:
    host = tmp_path / "host"; host.mkdir()
    atomic_json(host / sa.DOCUMENT_NAME, seq1.document())
    lock = (host / sa.HEAD_LOCK_NAME).open("a+"); fcntl.flock(lock, fcntl.LOCK_EX)   # a reader mid-section
    outcome = {}
    def late_reader():
        try: sa.Ledger.load_delivered(host, p, SECRET); outcome["ok"] = True
        except sa.AmendmentError as exc: outcome["error"] = str(exc)
    t = threading.Thread(target=late_reader); t.start(); t.join(0.3)
    assert t.is_alive()                                 # blocked on the head lock, not racing ahead
    # While it waits, the newer document lands and is recorded (by "us", holding the lock).
    atomic_json(host / sa.DOCUMENT_NAME, seq2.document())
    atomic_json(host / sa.HEAD_NAME, {"sequence": 2, "digest": seq2.digest(), "plan_sha256": digest(p)})
    fcntl.flock(lock, fcntl.LOCK_UN); lock.close(); t.join(5)
    # The late reader re-reads under the lock: it now sees sequence 2 and accepts it; head stays 2.
    assert outcome == {"ok": True}
    assert json.loads((host / sa.HEAD_NAME).read_text())["sequence"] == 2
    # A genuinely older document still refuses and never lowers the head.
    atomic_json(host / sa.DOCUMENT_NAME, seq1.document())
    with pytest.raises(sa.AmendmentError, match="replay refused"):
        sa.Ledger.load_delivered(host, p, SECRET)
    assert json.loads((host / sa.HEAD_NAME).read_text())["sequence"] == 2


def test_readers_never_truncate_an_active_writers_partial_append(tmp_path):
    """Reviewer 2026-09-12 reproduction: an unlocked reader truncated a
    writer's in-flight partial line. Now load() ignores a torn tail and leaves
    the bytes alone; only the locked transaction repairs it."""
    p = plan()
    with sa.Ledger.transaction(tmp_path, p, SECRET) as ledger:
        ledger.append_locked(amendment(p, seq=1, previous=ledger.head_hash))
        path = tmp_path / sa.LEDGER_DIR / sa.LEDGER_NAME
        with path.open("ab") as fh: fh.write(b'{"schema": "source_amendment:1", "seq')   # writer mid-append
        size = path.stat().st_size
        loaded = sa.Ledger.load(tmp_path, p, SECRET)                                   # a concurrent reader
        assert [e["sequence"] for e in loaded.entries] == [1]
        assert path.stat().st_size == size                                              # untouched
    # The next writer transaction repairs the torn tail under the lock, then continues cleanly.
    with sa.Ledger.transaction(tmp_path, p, SECRET) as ledger:
        assert path.read_bytes().endswith(b"\n") and ledger.next_sequence == 2
        ledger.append_locked(amendment(p, seq=2, sha=PATCH2_SHA, parent=PLAN_SHA, previous=ledger.head_hash))
    assert [e["sequence"] for e in sa.Ledger.load(tmp_path, p, SECRET).entries] == [1, 2]


def test_unknown_live_ownership_refuses_instead_of_meaning_no_owners(tmp_path):
    """Reviewer 2026-09-12 reproductions: a corrupt assignment file made the
    owner exclusion vanish, and the coordinator's REAL cache format
    ({active, pending, read_at}, no digest) slipped past a digest check that
    never ran. The consumer now parses the real record, recomputes its
    digest against status.json, and uses read_at for freshness."""
    from mesh.runtime.owner_assignment import identity_assignment, promote_block, retire_block
    p = plan()
    with pytest.raises(sa.AmendmentError, match="no assignment record"):
        sa.live_owner_nodes(tmp_path)
    (tmp_path / "failover").mkdir()
    (tmp_path / "failover" / "assignment_last_good.json").write_text("{not json")
    atomic_json(tmp_path / "status.json", {"checked_at": 1000.0, "assignment_digest": "abc", "assignment_fresh": True, "phase": "running"})
    with pytest.raises(sa.AmendmentError, match="live ownership unknown"):
        sa.live_owner_nodes(tmp_path, now=1010.0)
    # The producer's real format: genesis record where block 1 was retired, block 15 is empty.
    record = identity_assignment(run_id="test", generation="abcd", owner_modulus=32, node_span=2)   # 16 blocks -> nodes 0..15
    cache = {"active": record.to_json_dict(), "pending": None, "read_at": 1000.0}
    atomic_json(tmp_path / "failover" / "assignment_last_good.json", cache)
    atomic_json(tmp_path / "status.json", {"checked_at": 1005.0, "assignment_digest": record.digest(), "assignment_fresh": True, "phase": "running"})
    assert sa.live_owner_nodes(tmp_path, now=1010.0) == set(range(16))
    # Expired cache + fresh "assignment_unavailable" status: refused (reviewer case 1).
    atomic_json(tmp_path / "status.json", {"checked_at": 3500.0, "phase": "assignment_unavailable", "assignment_fresh": False})
    with pytest.raises(sa.AmendmentError, match="read .* s ago|reports"):
        sa.live_owner_nodes(tmp_path, now=3600.0)
    # Real-format cache whose recomputed digest differs from the coordinator's current digest: refused (case 2).
    atomic_json(tmp_path / "status.json", {"checked_at": 1005.0, "assignment_digest": "0" * 32, "assignment_fresh": True, "phase": "running"})
    with pytest.raises(sa.AmendmentError, match="digest differs"):
        sa.live_owner_nodes(tmp_path, now=1010.0)
    # A PENDING adoption in the real format counts as ownership.
    pending = record  # any valid record as the pending document
    atomic_json(tmp_path / "failover" / "assignment_last_good.json", {"active": record.to_json_dict(), "pending": pending.to_json_dict(), "read_at": 1000.0})
    atomic_json(tmp_path / "status.json", {"checked_at": 1005.0, "assignment_digest": record.digest(), "assignment_fresh": True, "phase": "running"})
    assert 15 in sa.live_owner_nodes(tmp_path, now=1010.0)
    # A structurally invalid active record is unknown, not "no owners".
    atomic_json(tmp_path / "failover" / "assignment_last_good.json", {"active": {"checkpoint_slot_to_node": {"0": 0}}, "pending": None, "read_at": 1000.0})
    with pytest.raises(sa.AmendmentError, match="active record invalid"):
        sa.live_owner_nodes(tmp_path, now=1010.0)
    (tmp_path / "failover" / "assignment_last_good.json").unlink()
    # The admitter refuses every joiner row while ownership is unknown, and reports it.
    from ops.fleet.join_admission import JoinAdmitter
    from mesh.runtime.start_line import owner_lease, phase_document, ready_receipt, release_document, stamp_local_delivery
    rows = [ready_receipt(p, node=int(n), rank=r, completed=2, graph_count=1) for n, m in p["members"].items() for r in range(m["ranks"])]
    release = release_document(p, rows, now=p["not_before"] + 0.5)
    for name, value in (("plan.json", p), ("release.json", release), ("commit.json", phase_document(release, "commit")),
                        ("run.json", phase_document(release, "run")),
                        ("owner_lease.json", stamp_local_delivery(owner_lease(p, release, sequence=1)))):
        atomic_json(tmp_path / name, value)
    admitter = JoinAdmitter(p, tmp_path, read_hosts=lambda hosts: ({}, {}), put_hosts=lambda n, v, h: {}, put_all=lambda n, v: {})
    ledger = sa.Ledger.load(tmp_path, p, SECRET); ledger.append(tmp_path, amendment(p))
    patched_row = ja.join_host_row(node=16, ssh_target="root@joiner:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                                   ranks=2, required_env={"MESH_START_LINE_SOURCE_SHA256": PATCH_SHA}, composer_start=128,
                                   position=16, name="box-3", allocated_at=1.0, expires_at=4.0e9)
    plain_row = ja.join_host_row(node=17, ssh_target="root@joiner2:22", directory=f"/opt/parallax/start_line/{LAUNCH}",
                                 ranks=2, required_env={}, composer_start=136, position=17, name="other", allocated_at=1.0, expires_at=4.0e9)
    (tmp_path / ja.JOINERS_DIR).mkdir()
    atomic_json(tmp_path / ja.JOINERS_DIR / "n16.json", patched_row); atomic_json(tmp_path / ja.JOINERS_DIR / "n17.json", plain_row)
    admitter.tick([])
    assert "live ownership unknown" in admitter.status["hosts"]["n16"]["error"]      # patched hash: refused
    assert admitter.status["hosts"]["n17"].get("node") == 17                          # plain join: warned, not refused
    assert "error" in admitter.status["live_owners"]
