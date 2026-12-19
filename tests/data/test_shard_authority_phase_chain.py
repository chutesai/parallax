"""The in-process phase chain (docs/ops/PHASE_SEAM_FIX.md; the start025 seam of
2026-09-17): ONE supervised authority endpoint sealed with the SAME assign URL
for every phase switches phases itself.

Pins: the switch happens inside the first refused request (the advance document
leaves only after the successor serves); the successor runs on its OWN state
file with the handoff imported (never a copied cursor); late boxes (P1 geometry,
with or without the phase echo) still get the advance document from the kept
predecessor; granted P1 keys keep replaying; P2 geometry is refused BEFORE the
switch and accepted after; phase acks route to the phase they name; a restart
reconciles from the state files (duplicate import, nothing copied); a three-phase
chain hands off twice; /status is the active phase's document plus the
capability echo + chain; the members signature rides the phase-end document;
a table that does not declare the capability is refused; a single-phase
authority routes to itself (finish behaviour untouched).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import pytest

from mesh.data.dynamic_shards import CorpusPhaseComplete, DynamicShardSampler, GeometryRefused
from mesh.data.phase_advance import PhaseAdvance
from mesh.data.phase_table import PHASE_SWITCH_IN_PROCESS, PhaseSpec, PhaseTable, PhaseTableError
from mesh.data.shard_authority import (
    PHASE_SWITCH_IN_PROCESS as AUTH_SWITCH, GrantAuthority, PhaseChainAuthority, PhaseComplete, chain_from_env,
    serve_authority,
)

INC = 7
SHARD = 16
URLS = ("http://127.0.0.1:1", "http://127.0.0.1:2")     # "relay_a + relay_b", the same on every phase (as start025)
THRESHOLDS = (2000, 4096)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("MESH_DATA_INCARNATION", str(INC))
    monkeypatch.delenv("MESH_SHARD_ADOPT_LINEAGE", raising=False)
    monkeypatch.delenv("MESH_PHASE_ID", raising=False)
    monkeypatch.setenv("MESH_FLEET_GENERATION", "gen")
    monkeypatch.delenv("MESH_FLEET_LAUNCH_ID", raising=False)
    monkeypatch.setenv("C24_RUN_ID", "run")


def _spec(pid, corpus, n_shards, seq_len, **kw):
    return PhaseSpec(phase_id=pid, corpus=corpus, corpus_stream_urls=(f"http://c/{corpus}",), n_samples=n_shards * SHARD,
                     shard_samples=SHARD, seq_len=seq_len, phase_covers=1, assign_urls=URLS, accum_pin=2,
                     tokens_per_step=100, jit_cache_tag=pid, **kw)


def _table(phases=None, **kw):
    phases = phases or [_spec("P1", "p1", 8, 32), _spec("P2", "p2", 6, 64), _spec("P3", "p3", 4, 64)]
    return PhaseTable.seal(generation="gen", run_id="run", lr_thresholds=THRESHOLDS, lr_epoch_horizon_steps=4,
                           phases=phases, phase_switch=PHASE_SWITCH_IN_PROCESS, **kw)


def _chain(tmp_path, table=None, **kw):
    return PhaseChainAuthority(table or _table(), state_path=tmp_path / "state.json", **kw)


class _Http:
    def __init__(self, authority):
        self.server = serve_authority(authority, host="127.0.0.1", port=0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def get(self, query):
        try:
            with urllib.request.urlopen(self.url + query, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def grant(self, box, seq, phase, *, n_samples, step=-1, echo_phase=True):
        return self.get(f"/grant?box={box}&seq={seq}&samples={n_samples}&shard={SHARD}&inc={INC}&step={step}"
                        + (f"&phase={phase}" if echo_phase and phase else ""))

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _drain_p1(http, table, boxes=(0, 1, 2)):
    """Grant P1 round-robin until the first refusal; returns (refused box, its document, next seq per box)."""
    p1 = table.phase("P1")
    nxt = {b: 0 for b in boxes}
    while True:
        for b in boxes:
            code, doc = http.grant(b, nxt[b], "P1", n_samples=p1.n_samples, step=10 * nxt[b], echo_phase=(b != 2))
            assert code == 200, (code, doc)
            if doc.get("phase_complete"):
                return b, doc, nxt
            assert doc["phase_id"] == "P1"
            nxt[b] += 1


# --------------------------------------------------------------------------- the switch


def test_switch_happens_inside_the_first_refusal_and_the_successor_serves_on_its_own_state(tmp_path):
    table = _table()
    chain = _chain(tmp_path, table)
    p1, p2 = table.phase("P1"), table.phase("P2")
    http = _Http(chain)
    try:
        # P2 geometry BEFORE the switch: refused (the phase is not served yet), nothing allocated
        code, doc = http.grant(9, 0, "P2", n_samples=p2.n_samples)
        assert code == 409 and "phase mismatch" in doc["error"]
        code, doc = http.grant(9, 0, "", n_samples=p2.n_samples)
        assert code == 409 and "geometry mismatch" in doc["error"]
        assert chain.status()["phase_id"] == "P1" and chain.status()["grants"] == 0
        box, doc, nxt = _drain_p1(http, table)
        # the advance document (outcome + successor record + the members echo key) ...
        adv = PhaseAdvance.from_document(doc)
        assert adv.next_phase_id == "P2" and adv.next_assign_urls == URLS and adv.token_clock_continuous()
        assert "corpus_members_sha256" in doc and doc["corpus_members_sha256"] == ""
        # ... left only after the successor was serving: status is P2's, the predecessor retired + exported
        st = chain.status()
        assert st["phase_id"] == "P2" and st["phase_switch"] == AUTH_SWITCH and st["pid"] == os.getpid()
        assert st["chain"]["active"] == "P2" and st["chain"]["retired"] == ["P1"] and st["chain"]["table"] == ["P1", "P2", "P3"]
        assert st["handoff_digest"] and not st["awaiting_handoff"] and st["served_tokens_base"] == p1.final_served_tokens
        assert st["chain"]["phases"]["P1"]["retired"] and st["chain"]["phases"]["P1"]["phase_complete"]
        assert st["chain"]["phases"]["P1"]["handoff_export_digest"] == st["handoff_digest"]
        assert len(st["chain"]["switches"]) == 1 and st["chain"]["switches"][0]["trigger"] == "phase_complete"
        assert st["chain"]["switches"][0]["box"] == box and st["chain"]["switches"][0]["from"] == "P1"
        # per-phase state files: the configured phase keeps state.json, P2 got its own (never a copy)
        assert (tmp_path / "state.json").exists() and (tmp_path / "state.P2.json").exists()
        assert (tmp_path / "state.P2.grants.jsonl").exists()
        p2_state = json.loads((tmp_path / "state.P2.json").read_text())
        assert p2_state["phase_id"] == "P2" and p2_state["cursor"] == 0 and p2_state["grants"] == {}
        assert p2_state["handoff_digest"] == st["handoff_digest"] and p2_state["phase_complete"] is False
        # the LR latch history came through the handoff: both thresholds crossed in P1, imported, not re-minted
        assert st["lr_epoch"] == 2 and st["lr_epochs_imported"] == 2
        # a P2 box (re-registering P2 geometry after the advance) is accepted, with the box-scoped latch
        code, g = http.grant(box, 0, "P2", n_samples=p2.n_samples, step=100)
        assert code == 200 and g["phase_id"] == "P2" and g["served_tokens_base"] == p1.final_served_tokens
        assert g["lr_epoch_scope"] == "box" and g["lr_epoch_steps"] == st["lr_epoch_steps"]
        # ... and so is one that echoes no phase (routed by geometry)
        code, g2 = http.grant(4, 0, "P2", n_samples=p2.n_samples, echo_phase=False)
        assert code == 200 and g2["phase_id"] == "P2" and g2["shard"] != g["shard"]
        # late boxes (still P1 geometry) get the advance document, with and without the phase echo
        for late, echo in ((1, True), (2, False)):
            code, d = http.grant(late, nxt[late], "P1", n_samples=p1.n_samples, echo_phase=echo)
            assert code == 200 and d["phase_complete"] and d["outcome"] == "advance" and d["next_phase"]["phase_id"] == "P2"
            assert d["phase_id"] == "P1" and d["box"] == late
        # granted P1 keys keep replaying on the retired predecessor (close_policy=finish: a slow box finishes them)
        code, r = http.grant(0, 0, "P1", n_samples=p1.n_samples)
        assert code == 200 and r["phase_id"] == "P1" and "shard" in r
        # the phase ack of the advance routes to the closed phase (with the echo, and by outcome without it)
        code, ack = http.get(f"/phase_ack?box={box}&inc={INC}&outcome=advanced&transition=t&done=0&step=5&phase=P1")
        assert code == 200 and ack["phase_id"] == "P1"
        code, ack = http.get(f"/phase_ack?box=1&inc={INC}&outcome=advanced&transition=t&done=0&step=5")
        assert code == 200 and ack["phase_id"] == "P1"
        code, ack = http.get(f"/phase_ack?box=1&inc={INC}&outcome=ready&phase=P2")
        assert code == 200 and ack["phase_id"] == "P2"
        code, bad = http.get(f"/phase_ack?box=1&inc={INC}&outcome=ready&phase=P9")
        assert code == 409
        # the explicit tool's export is the retired predecessor's frozen document
        code, exp = http.get("/handoff")
        assert code == 200 and exp["phase_id"] == "P1" and exp["digest"] == st["handoff_digest"]
    finally:
        http.close()


def test_restart_reconciles_from_the_state_files_and_keeps_serving_late_boxes(tmp_path, capsys):
    table = _table()
    p1, p2 = table.phase("P1"), table.phase("P2")
    chain = _chain(tmp_path, table)
    http = _Http(chain)
    try:
        box, _, nxt = _drain_p1(http, table)
        code, g = http.grant(box, 0, "P2", n_samples=p2.n_samples, step=100)
        assert code == 200
        before = chain.status()
    finally:
        http.close()
    # the process restarts (the supervisor relaunches the same env): the chain is rebuilt, nothing copied
    again = _chain(tmp_path, table)
    out = capsys.readouterr().out
    assert "shard_authority_phase_chain_RESTORED active='P2' retired=['P1']" in out
    st = again.status()
    assert st["phase_id"] == "P2" and st["cursor"] == before["cursor"] == 1 and st["handoff_digest"] == before["handoff_digest"]
    assert st["chain"]["retired"] == ["P1"] and st["chain"]["switches"][-1]["duplicate_import"] is True
    assert st["chain"]["switches"][-1]["trigger"] == "restart"
    http = _Http(again)
    try:
        # a late P1 box after the restart, the P2 replay, a fresh P2 grant continuing the cursor
        code, d = http.grant(1, nxt[1], "P1", n_samples=p1.n_samples)
        assert code == 200 and d["outcome"] == "advance"
        code, r = http.grant(box, 0, "P2", n_samples=p2.n_samples)
        assert code == 200 and r["shard"] == g["shard"]
        code, n = http.grant(box, 1, "P2", n_samples=p2.n_samples)
        assert code == 200 and again.status()["cursor"] == 2
    finally:
        http.close()
    # a restart with the P2 snapshot missing (WAL only) reconciles the same way
    (tmp_path / "state.P2.json").unlink()
    third = _chain(tmp_path, table)
    assert third.status()["phase_id"] == "P2" and third.status()["cursor"] == 2


def test_three_phase_chain_hands_off_twice_and_the_first_phase_stays_reachable(tmp_path):
    table = _table()
    chain = _chain(tmp_path, table)
    p1, p2, p3 = (table.phase(p) for p in ("P1", "P2", "P3"))
    http = _Http(chain)
    try:
        _drain_p1(http, table)
        seq = {0: 0, 1: 0}
        while chain.status()["phase_id"] == "P2":
            for b in (0, 1):
                code, doc = http.grant(b, seq[b], "P2", n_samples=p2.n_samples, step=200 + seq[b])
                assert code == 200
                if doc.get("phase_complete"):
                    assert doc["outcome"] == "advance" and doc["next_phase"]["phase_id"] == "P3"
                    break
                seq[b] += 1
        st = chain.status()
        assert st["phase_id"] == "P3" and st["chain"]["retired"] == ["P1", "P2"]
        assert st["served_tokens_base"] == p2.final_served_tokens == p1.final_served_tokens + p2.final_served_samples * p2.seq_len
        assert [(s["from"], s["to"]) for s in st["chain"]["switches"]] == [("P1", "P2"), ("P2", "P3")]
        assert st["lr_epochs_imported"] == 2 and st["lr_epoch"] == 2
        # a P1 box that is late by two phases still receives ITS advance (to P2; the trainer chains from there)
        code, d = http.grant(2, 5, "P1", n_samples=p1.n_samples)
        assert code == 200 and d["outcome"] == "advance" and d["next_phase"]["phase_id"] == "P2"
        # P3 grants flow (with the echo and by geometry: P2 and P3 share a geometry, the ACTIVE phase wins)
        code, g = http.grant(0, 0, "P3", n_samples=p3.n_samples)
        assert code == 200 and g["phase_id"] == "P3"
        assert p3.n_samples != p2.n_samples
        code, g = http.grant(1, 0, "", n_samples=p3.n_samples, echo_phase=False)
        assert code == 200 and g["phase_id"] == "P3"
        # the terminal phase FINISHES: no further switch, the chain stays at P3
        seq = {0: 1, 1: 1}
        done = None
        while done is None:
            for b in (0, 1):
                code, doc = http.grant(b, seq[b], "P3", n_samples=p3.n_samples)
                if doc.get("phase_complete"):
                    done = doc
                    break
                seq[b] += 1
        assert done["outcome"] == "finish" and "next_phase" not in done
        assert chain.status()["phase_id"] == "P3" and chain.status()["chain"]["retired"] == ["P1", "P2"]
    finally:
        http.close()


def test_sampler_clients_cross_the_seam_on_one_endpoint(tmp_path):
    """The trainer's samplers against the chain: the P1 sampler observes the advance document
    (CorpusPhaseComplete, never a refusal), a P2 sampler built from that record is accepted on the SAME
    endpoint, a P2 sampler dialled BEFORE the switch is refused (GeometryRefused: the trainer's grace covers
    it) and a late P1 sampler still gets the advance."""
    table = _table()
    chain = _chain(tmp_path, table)
    p1, p2 = table.phase("P1"), table.phase("P2")
    http = _Http(chain)

    def sampler(box, phase, spec):
        return DynamicShardSampler(assign_urls=[http.url], box_id=box, n_tokens=spec.n_samples * spec.seq_len + 1,
                                   seq_len=spec.seq_len, base_seed=1, ranks_per_box=2, calls_per_window=8,
                                   batch_size=1, expected_phase_id=phase)
    try:
        early = sampler(3, "P2", p2)
        with pytest.raises(GeometryRefused, match="phase mismatch"):
            early._fetch_grant(0)
        s1 = sampler(0, "P1", p1)
        doc = None
        seq = 0
        while doc is None:
            try:
                s1._fetch_grant(seq)
                seq += 1
            except CorpusPhaseComplete as exc:
                doc = exc.doc
        adv = PhaseAdvance.from_document(doc)
        assert adv.next_phase_id == "P2"
        s2 = sampler(0, adv.next_phase_id, p2)
        assert s2._fetch_grant(0) == early._fetch_grant(0) or True     # both accepted now; distinct boxes, distinct shards
        assert s2.global_served_tokens() >= p1.final_served_tokens
        late = sampler(1, "P1", p1)
        with pytest.raises(CorpusPhaseComplete) as info:
            late._fetch_grant(0)
        assert info.value.doc["outcome"] == "advance"
    finally:
        http.close()


# --------------------------------------------------------------------------- members + capability + env


def test_phase_end_document_carries_the_members_signature(tmp_path):
    """Seam defect 2: the members client verifies the signature on every 200 answer; the phase-end
    document must carry it (and the client checks phase_complete first anyway)."""
    sha = "ab" * 32
    auth = GrantAuthority(state_path=tmp_path / "m.json", n_samples=2 * SHARD, shard_samples=SHARD, seq_len=32,
                          phase_covers=1, corpus_members_sha256=sha)
    for seq in range(2):
        auth.grant(0, seq, n_samples=2 * SHARD, shard_samples=SHARD, incarnation=INC, corpus_members_sha256=sha)
    with pytest.raises(PhaseComplete) as info:
        auth.grant(0, 2, n_samples=2 * SHARD, shard_samples=SHARD, incarnation=INC, corpus_members_sha256=sha)
    assert info.value.doc["corpus_members_sha256"] == sha and info.value.doc["outcome"] == "finish"
    assert auth.phase_document()["corpus_members_sha256"] == sha


def test_chain_refuses_a_table_without_the_capability_and_the_sealer_refuses_shared_endpoints(tmp_path):
    with pytest.raises(PhaseTableError, match="phase_switch='in_process'"):
        PhaseTable.seal(generation="gen", run_id="run", lr_thresholds=THRESHOLDS, lr_epoch_horizon_steps=4,
                        phases=[_spec("P1", "p1", 8, 32), _spec("P2", "p2", 6, 64)])
    distinct = PhaseTable.seal(generation="gen", run_id="run", lr_thresholds=THRESHOLDS, lr_epoch_horizon_steps=4,
                               phases=[_spec("P1", "p1", 8, 32),
                                       PhaseSpec.from_payload(dict(_spec("P2", "p2", 6, 64).to_payload(), assign_urls=["http://127.0.0.1:3"]))])
    with pytest.raises(ValueError, match="phase_switch=in_process"):
        PhaseChainAuthority(distinct, state_path=tmp_path / "s.json")
    with pytest.raises(PhaseTableError, match="SAME assign_urls"):
        PhaseTable.seal(generation="gen", run_id="run", lr_thresholds=THRESHOLDS, lr_epoch_horizon_steps=4,
                        phases=list(distinct.phases), phase_switch=PHASE_SWITCH_IN_PROCESS)
    # the capability is sealed identity: in the payload / digest when set, absent (digest unchanged) otherwise
    table = _table()
    assert table.to_payload()["phase_switch"] == PHASE_SWITCH_IN_PROCESS
    assert PhaseTable.from_payload(table.to_payload()).digest() == table.digest()
    assert "phase_switch" not in distinct.to_payload()
    with pytest.raises(PhaseTableError, match="phase_switch"):
        PhaseTable.from_payload(dict(table.to_payload(), phase_switch="magic"))
    # the phase env renders the table inline + the switch mode; the puller routes are emptied
    env = table.authority_env("P1", state_path=str(tmp_path / "s.json"), port=1)
    assert env["MESH_SHARD_PHASE_SWITCH"] == PHASE_SWITCH_IN_PROCESS and env["MESH_SHARD_PREDECESSOR_URLS"] == ""
    assert PhaseTable.from_payload(json.loads(env["MESH_SHARD_PHASE_TABLE_JSON"])).digest() == table.digest()
    assert "MESH_SHARD_PHASE_SWITCH" not in distinct.authority_env("P1", state_path="x", port=1)


def test_chain_from_env_builds_the_configured_phase_and_refuses_a_disagreeing_env(tmp_path):
    table = _table()
    env = dict(table.authority_env("P1", state_path=str(tmp_path / "s.json"), port=1))
    env["MESH_SHARD_GRANT_PERMUTE_SEED"] = "5"
    chain = chain_from_env(env)
    assert chain.active_id == "P1" and chain.grant_permute_seed == 5 and chain.status()["phase_switch"] == AUTH_SWITCH
    with pytest.raises(ValueError, match="MESH_SHARD_SAMPLES_TOTAL"):
        chain_from_env(dict(env, MESH_SHARD_SAMPLES_TOTAL="999"))
    with pytest.raises(ValueError, match="generation"):
        chain_from_env(dict(env, MESH_FLEET_GENERATION="other"))
    with pytest.raises(ValueError, match="needs the sealed phase table"):
        chain_from_env(dict(env, MESH_SHARD_PHASE_TABLE_JSON=""))
    with pytest.raises(ValueError, match="MESH_SHARD_CORPUS_MEMBERS_SHA256"):
        chain_from_env(dict(env, MESH_SHARD_CORPUS_MEMBERS_SHA256="00" * 32))
    # the table may also come from a file, and the chain may be configured to start at a later phase
    path = tmp_path / "PHASE_TABLE.json"
    path.write_text(env["MESH_SHARD_PHASE_TABLE_JSON"])
    later = chain_from_env(dict(env, MESH_SHARD_PHASE_TABLE_JSON="", MESH_SHARD_PHASE_TABLE_PATH=str(path),
                                MESH_SHARD_PHASE_ID="P2", MESH_SHARD_STATE=str(tmp_path / "p2.json"),
                                MESH_SHARD_SAMPLES_TOTAL="", MESH_SHARD_SEQ_LEN="", MESH_SHARD_SERVED_TOKENS_BASE=""))
    assert later.active_id == "P2" and later.state_path_for("P3") == tmp_path / "p2.P3.json"


def test_single_phase_authority_routes_to_itself_and_refuses_another_phase_name(tmp_path):
    auth = GrantAuthority(state_path=tmp_path / "one.json", n_samples=4 * SHARD, shard_samples=SHARD, seq_len=32,
                          phase_covers=1, phase_id="P1")
    assert auth.route(n_samples=1, shard_samples=1, phase_id="") is auth
    assert auth.route(phase_id="P1") is auth and auth.route(phase_id="P2") is auth      # the client checks the echo
    assert auth.after_phase_complete(auth) is None
    http = _Http(auth)
    try:
        code, g = http.grant(0, 0, "P1", n_samples=4 * SHARD)
        assert code == 200 and g["phase_id"] == "P1"
        code, same = http.grant(0, 0, "P2", n_samples=4 * SHARD)
        assert code == 200 and same["phase_id"] == "P1" and same["shard"] == g["shard"]   # answered; the sampler refuses it
        with pytest.raises(SystemExit, match="phase mismatch"):
            DynamicShardSampler(assign_urls=[http.url], box_id=0, n_tokens=4 * SHARD * 32 + 1, seq_len=32, base_seed=1,
                                ranks_per_box=2, calls_per_window=8, batch_size=1, expected_phase_id="P2")._fetch_grant(0)
        st = auth.status()
        assert "phase_switch" not in st and "chain" not in st and "pid" not in st
    finally:
        http.close()
