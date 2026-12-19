"""Per-phase authorities + the explicit HANDOFF operation (PHASE_TRANSITION.md
2.3 / 2.4; WP F).

Pins: the advance outcome (document + typed PhaseAdvance), token-clock
continuity across a seq_len change (base + samples x seq_len), staggered
grants across two phases (an advanced box keeps drawing phase-N+1 grants
while a slow box finishes its outstanding phase-N windows), the abandonment
policy (finish vs drop), the handoff's idempotence and refusals (threshold
drift, base discontinuity, wrong predecessor, bad digest, non-fresh
successor), the LR-latch import (no re-mint of a crossed threshold; a box
the predecessor never minted for is minted at/before its current step),
retirement, WAL replay of the whole thing, the HTTP surface (503 while
awaiting, /handoff GET/POST, /phase_ack) and the sealed phase table.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from mesh.data.dynamic_shards import CorpusPhaseComplete, DynamicShardSampler
from mesh.data.phase_advance import PhaseAdvance, PhaseFinish, phase_outcome
from mesh.data.phase_table import PhaseSpec, PhaseTable, PhaseTableError, apply_phase_env, phase_env
from mesh.data.shard_authority import (
    GrantAuthority, HandoffPending, PhaseComplete, PhaseOpen, handoff_digest, serve_authority, start_handoff_puller,
)

INC = 424242
N_SHARDS = 40
SHARD = 16
SEQ_A = 32          # "4k"
SEQ_B = 256         # "32k": a different packing geometry
THRESHOLDS = (10_000, 20_480, 30_000)   # 20_480 == phase A's final token clock (keyed to the phase start)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("MESH_DATA_INCARNATION", str(INC))
    monkeypatch.delenv("MESH_SHARD_ADOPT_LINEAGE", raising=False)
    monkeypatch.delenv("MESH_PHASE_ID", raising=False)


def _table():
    a = PhaseSpec(phase_id="P2", corpus="p2", corpus_stream_urls=("http://c/p2",), n_samples=N_SHARDS * SHARD,
                  shard_samples=SHARD, seq_len=SEQ_A, phase_covers=1, assign_urls=("http://a:9601",), accum_pin=20,
                  tokens_per_step=1000, jit_cache_tag="p2")
    b = PhaseSpec(phase_id="P3", corpus="p3", corpus_stream_urls=("http://c/p3",), n_samples=N_SHARDS * SHARD,
                  shard_samples=SHARD, seq_len=SEQ_B, phase_covers=1, assign_urls=("http://b:9602",), accum_pin=3,
                  tokens_per_step=1200, jit_cache_tag="p3", close_policy="drop")
    return PhaseTable.seal(generation="gen", run_id="run", lr_thresholds=THRESHOLDS, lr_epoch_horizon_steps=8,
                           phases=[a, b])


def _auth(tmp_path, table: PhaseTable, phase_id: str, name: str | None = None) -> GrantAuthority:
    phase = table.phase(phase_id)
    env = table.authority_env(phase_id, state_path=tmp_path / f"{name or phase_id}.json", port=1)
    return GrantAuthority(
        state_path=env["MESH_SHARD_STATE"], n_samples=phase.n_samples, shard_samples=phase.shard_samples,
        seq_len=phase.seq_len, generation=table.generation, run_id=table.run_id, corpus=phase.corpus,
        lr_thresholds=table.lr_thresholds, lr_epoch_horizon_steps=table.lr_epoch_horizon_steps,
        phase_covers=phase.phase_covers, served_tokens_base=phase.served_tokens_base, start_cursor=phase.start_cursor,
        phase_id=phase.phase_id, predecessor=phase.predecessor, on_exhaustion=phase.on_exhaustion,
        close_policy=phase.close_policy,
        next_phase=json.loads(env["MESH_SHARD_NEXT_PHASE_JSON"]) if env["MESH_SHARD_NEXT_PHASE_JSON"] else None,
    )


def _grant(auth, box, seq, step=-1, done=-1):
    return auth.grant(box, seq, n_samples=auth.n_samples, shard_samples=auth.shard_samples, incarnation=INC,
                      completed_step=step, done=done)


def _drain(auth, boxes=(0, 1, 2, 3), step_of=lambda box, seq: 10 * seq + box):
    """Allocate every visit of the phase round-robin; returns per-box next seq."""
    nxt = {b: 0 for b in boxes}
    while auth.status()["cursor"] < auth.phase_end_cursor:
        for b in boxes:
            if auth.status()["cursor"] >= auth.phase_end_cursor:
                break
            _grant(auth, b, nxt[b], step=step_of(b, nxt[b]), done=nxt[b] - 1)
            nxt[b] += 1
    return nxt


# --------------------------------------------------------------------------- phase table


def test_phase_table_seals_a_continuous_token_clock_across_a_seq_len_change():
    table = _table()
    p2, p3 = table.phases
    assert p2.served_tokens_base == 0 and p2.final_served_tokens == N_SHARDS * SHARD * SEQ_A == 20_480
    assert p3.served_tokens_base == p2.final_served_tokens
    assert p3.final_served_tokens == 20_480 + N_SHARDS * SHARD * SEQ_B
    assert p2.on_exhaustion == "advance" and p3.on_exhaustion == "finish" and p3.predecessor == "P2"
    doc = table.next_phase_document("P2")
    assert doc["phase_id"] == "P3" and doc["seq_len"] == SEQ_B and doc["accum_pin"] == 3
    assert doc["served_tokens_base"] == 20_480 and doc["lr_thresholds"] == list(THRESHOLDS)
    assert table.next_phase_document("P3") is None
    # round-trips and digests stably
    again = PhaseTable.from_payload(json.loads(json.dumps(table.to_payload())))
    assert again == table and again.digest() == table.digest()
    env = phase_env(p3)
    assert env["MESH_SHARD_SEQ_LEN"] == str(SEQ_B) and env["MESH_ACCUM_PIN"] == "3" and env["MESH_PHASE_ID"] == "P3"
    assert apply_phase_env({"X": "1", "MESH_PHASE_ID": "P2"}, p3)["MESH_PHASE_ID"] == "P3"


def test_phase_table_refuses_broken_chains():
    table = _table()
    payload = table.to_payload()
    bad = json.loads(json.dumps(payload))
    bad["phases"][1]["served_tokens_base"] += 1
    with pytest.raises(PhaseTableError, match="final served tokens"):
        PhaseTable.from_payload(bad)
    bad = json.loads(json.dumps(payload))
    bad["phases"][0]["on_exhaustion"] = "finish"
    with pytest.raises(PhaseTableError, match="only the last phase may finish"):
        PhaseTable.from_payload(bad)
    bad = json.loads(json.dumps(payload))
    bad["phases"][1]["predecessor"] = "P9"
    with pytest.raises(PhaseTableError, match="predecessor"):
        PhaseTable.from_payload(bad)


# --------------------------------------------------------------------------- authority: advance + handoff


def test_advance_outcome_carries_the_successor_and_the_handoff_imports_the_latch(tmp_path):
    table = _table()
    a = _auth(tmp_path, table, "P2")
    b = _auth(tmp_path, table, "P3")
    # The successor allocates nothing before the handoff.
    with pytest.raises(HandoffPending):
        _grant(b, 0, 0, step=5)
    assert b.status()["awaiting_handoff"] is True
    with pytest.raises(PhaseOpen):
        a.handoff_export()
    nxt = _drain(a)
    # Threshold 10_000 crossed mid-phase (latched, boxes minted); 20_480 crossed
    # at the LAST grant (box 3 made it: nobody else has a grant after it).
    assert a.lr_epoch_steps and len(a.lr_epoch_steps) == 2
    minted_before = {box: list(steps) for box, steps in a.lr_epoch_box_steps.items()}
    # Box 0's next window is refused: the ADVANCE outcome. Its per-box step for
    # epoch 2 is minted on the refusal (it had no grant after the crossing).
    with pytest.raises(PhaseComplete) as info:
        _grant(a, 0, nxt[0], step=400)
    doc = info.value.doc
    assert doc["outcome"] == "advance" and doc["phase_id"] == "P2" and doc["next_phase"]["phase_id"] == "P3"
    assert doc["final_served_tokens"] == 20_480 == doc["served_tokens"] == doc["next_phase"]["served_tokens_base"]
    assert phase_outcome(doc) == "advance"
    assert len(a.lr_epoch_box_steps[0]) == 2 and a.lr_epoch_box_steps[0][1] == 400 + 8
    assert len(minted_before.get(0, [])) == 1
    adv = PhaseAdvance.from_document({**doc, **a.lr_state(0)})
    assert adv.next_seq_len == SEQ_B and adv.next_accum_pin == 3 and adv.next_assign_urls == ("http://b:9602",)
    assert adv.token_clock_continuous() and adv.next_served_tokens_base == 20_480
    assert adv.lr_latch["lr_epoch_scope"] == "box" and adv.lr_latch["lr_epoch_steps"] == a.lr_epoch_box_steps[0]
    assert adv.transition_id == "P2->P3:b0:i424242"
    # HANDOFF: export freezes + retires; import installs the identical history.
    export = a.handoff_export()
    assert export["digest"] == handoff_digest(export) and a.retired and a.status()["retired"]
    assert a.handoff_export() == export                          # idempotent, byte-identical
    assert export["served_tokens_final"] == 20_480 and export["lr_epoch_steps"] == a.lr_epoch_steps
    out = b.handoff_import(export)
    assert out["imported"] and not out["duplicate"] and b.handoff_digest == export["digest"]
    assert b.lr_epoch_steps == a.lr_epoch_steps and b.lr_epoch_box_steps == a.lr_epoch_box_steps
    assert b.lr_epochs_imported == 2 and b.status()["awaiting_handoff"] is False
    assert b.handoff_import(export)["duplicate"] is True         # idempotent
    # After retirement the predecessor mints nothing more (box 9 was never seen).
    with pytest.raises(PhaseComplete) as late:
        _grant(a, 9, 0, step=50)
    assert 9 not in a.lr_epoch_box_steps and late.value.doc["retired"] is True
    # NO RE-MINT on the successor: the first grant does not add epochs, and a
    # box the predecessor never minted for (box 9) is minted at or BEFORE its
    # current step for every imported epoch -- never reported + horizon.
    shard, cover = _grant(b, 9, 0, step=50)
    assert len(b.lr_epoch_steps) == 2
    assert b.lr_epoch_box_steps[9] == [min(b.lr_epoch_steps[0], 50), min(b.lr_epoch_steps[1], 50)]
    assert all(s <= 50 for s in b.lr_epoch_box_steps[9])
    # Box 0's imported per-box steps are echoed unchanged on the successor.
    _grant(b, 0, 0, step=420)
    assert b.lr_epoch_box_steps[0] == a.lr_epoch_box_steps[0]
    # Token clock continues at base + samples x NEW seq_len.
    assert b.served_tokens() == 20_480 + 2 * SHARD * SEQ_B
    # The third threshold (30_000) latches on the successor from its own clock.
    while b.served_tokens() < 30_000:
        _grant(b, 1, len([k for k in b.grants if k[0] == 1]), step=430)
    assert len(b.lr_epoch_steps) == 3 and b.lr_epoch_steps[2] >= 430 + 8
    assert b.lr_epoch_box_steps[1][2] == 430 + 8


def test_handoff_refusals(tmp_path):
    table = _table()
    a = _auth(tmp_path, table, "P2")
    b = _auth(tmp_path, table, "P3")
    _drain(a)
    with pytest.raises(PhaseComplete):
        _grant(a, 0, 999)
    export = a.handoff_export()
    # bad digest
    tampered = dict(export, lr_epoch_steps=[1, 2])
    with pytest.raises(ValueError, match="digest"):
        b.handoff_import(tampered)
    # threshold-list drift (a re-sealed table): refused, latches never installed
    drift = dict(export, lr_thresholds=[10_000, 20_480])
    drift["digest"] = handoff_digest(drift)
    with pytest.raises(ValueError, match="lr_thresholds"):
        b.handoff_import(drift)
    # base discontinuity
    off = dict(export, served_tokens_final=export["served_tokens_final"] + SEQ_A)
    off["digest"] = handoff_digest(off)
    with pytest.raises(ValueError, match="discontinuous"):
        b.handoff_import(off)
    # wrong predecessor
    wrong = dict(export, phase_id="P1")
    wrong["digest"] = handoff_digest(wrong)
    with pytest.raises(ValueError, match="predecessor"):
        b.handoff_import(wrong)
    assert not b.lr_epoch_steps and not b.handoff_digest
    # an authority without a predecessor refuses any handoff
    with pytest.raises(ValueError, match="declares no predecessor"):
        a.handoff_import(export)
    # a second, different handoff after a good one refuses
    b.handoff_import(export)
    other = dict(export, exported_at=export["exported_at"] + 1)
    other["digest"] = handoff_digest(other)
    with pytest.raises(ValueError, match="different handoff"):
        b.handoff_import(other)
    # a successor that latched on its own is not fresh (no predecessor -> latch own)
    solo = GrantAuthority(state_path=tmp_path / "solo.json", n_samples=N_SHARDS * SHARD, shard_samples=SHARD,
                          seq_len=SEQ_B, generation="gen", run_id="run", corpus="p3", lr_thresholds=THRESHOLDS,
                          served_tokens_base=20_480, phase_covers=1, phase_id="P3", predecessor="P2")
    solo.handoff_digest = "x"      # pretend imported so it allocates, then reset to test freshness
    _grant(solo, 0, 0, step=1)
    solo.handoff_digest = ""
    with pytest.raises(ValueError, match="fresh"):
        solo.handoff_import(export)


def test_handoff_and_acks_survive_restart_and_wal_only_replay(tmp_path):
    table = _table()
    a = _auth(tmp_path, table, "P2")
    b = _auth(tmp_path, table, "P3")
    _drain(a)
    with pytest.raises(PhaseComplete):
        _grant(a, 2, 999, step=77)
    export = a.handoff_export()
    b.handoff_import(export)
    _grant(b, 0, 0, step=100)
    ack = b.phase_ack(0, INC, outcome="ready", transition_id="P2->P3:b0", step=101)
    assert ack["outcome"] == "ready"
    # snapshot restart
    a2 = _auth(tmp_path, table, "P2")
    b2 = _auth(tmp_path, table, "P3")
    assert a2.retired and a2.handoff_export() == export
    assert b2.handoff_digest == export["digest"] and b2.lr_epoch_steps == a.lr_epoch_steps
    assert b2.lr_epoch_box_steps == b.lr_epoch_box_steps and b2.lr_epochs_imported == 2
    assert b2.phase_acks[0]["outcome"] == "ready" and b2.status()["phase_acks"]["0"]["transition_id"] == "P2->P3:b0"
    # WAL-only restart (snapshots deleted)
    for name in ("P2", "P3"):
        (tmp_path / f"{name}.json").unlink()
    a3 = _auth(tmp_path, table, "P2")
    b3 = _auth(tmp_path, table, "P3")
    assert a3.retired and a3.handoff_doc == export and a3.phase_complete
    assert b3.handoff_digest == export["digest"] and b3.lr_epoch_steps == a.lr_epoch_steps
    # WAL-only: the imported history is exact; per-box mints made AFTER the
    # import are snapshot-only (as before this feature) and re-mint at the
    # box's next grant, at or before its current step (imported epochs).
    assert b3.lr_epochs_imported == 2 and b3.lr_epoch_box_steps[3] == a.lr_epoch_box_steps[3]
    assert b3.lr_epoch_box_steps[0] == a.lr_epoch_box_steps[0] and b3.phase_acks[0]["outcome"] == "ready"
    assert b3.grants == b.grants and b3.done == b.done
    _grant(b3, 0, 1, step=120)
    assert b3.lr_epoch_box_steps[0] == b.lr_epoch_box_steps[0][:1] + [min(a.lr_epoch_steps[1], 120)]
    # phase identity refusal: another phase's state under this phase id
    with pytest.raises(ValueError, match="phase_id"):
        GrantAuthority(state_path=tmp_path / "P3.json", n_samples=N_SHARDS * SHARD, shard_samples=SHARD, seq_len=SEQ_B,
                       generation="gen", run_id="run", corpus="p3", lr_thresholds=THRESHOLDS,
                       served_tokens_base=20_480, phase_covers=1, phase_id="P4", predecessor="P3")


def test_staggered_grants_across_two_phases_and_the_abandonment_policies(tmp_path):
    table = _table()
    a = _auth(tmp_path, table, "P2")
    b = _auth(tmp_path, table, "P3")
    # Box 0 fast, box 1 slow: box 1 holds two outstanding P2 windows (a prefetch).
    nxt = _drain(a, boxes=(0, 1), step_of=lambda box, seq: 10 * seq)
    slow_out = a.phase_document(box=1, incarnation=INC)["outstanding_seqs"]
    assert slow_out == [nxt[1] - 1]   # done = seq - 1 acked on every grant: exactly the latest window outstanding
    with pytest.raises(PhaseComplete) as fast:
        _grant(a, 0, nxt[0], step=300, done=nxt[0] - 1)
    # A refused request acks nothing (its iteration is dropped whole): the
    # fast box's last window is still outstanding at the refusal.
    assert fast.value.doc["outstanding_seqs"] == [nxt[0] - 1]
    a.phase_ack(0, INC, outcome="advanced", done=nxt[0] - 1)
    assert a.phase_document(box=0, incarnation=INC)["outstanding_seqs"] == []
    b.handoff_import(a.handoff_export())
    # Box 0 advances and keeps drawing P3 grants while box 1 still replays its
    # outstanding P2 window (finish policy on P2): no barrier.
    g0 = [_grant(b, 0, k, step=300 + k) for k in range(5)]
    assert len(set(g0)) == 5
    replay = _grant(a, 1, nxt[1] - 1, step=200)          # the slow box finishes its P2 window
    assert replay == a.grants[(1, INC, nxt[1] - 1)]
    assert b.status()["granted_boxes"] == [0] and a.status()["cursor"] == a.phase_end_cursor
    # finish policy: a box may not drop outstanding P2 grants
    with pytest.raises(ValueError, match="close_policy=finish"):
        a.phase_ack(1, INC, outcome="advanced", dropped_seqs=[nxt[1] - 1])
    # ...but it may acknowledge them consumed, after which nothing is outstanding
    a.phase_ack(1, INC, outcome="advanced", done=nxt[1] - 1)
    assert a.outstanding_ledger()["totals"]["outstanding"] == 0
    # drop policy (P3): a box that dies at the close abandons its remainder plus
    # its prefetched grant; a live one hands them back explicitly and the
    # ledger bounds the loss in tokens.
    _grant(b, 0, 5, step=310)     # prefetch: seq 5 outstanding, 4 consumed (done=4 on the seq-5 grant? no: done=-1)
    _grant(b, 0, 6, step=311, done=4)
    led = b.outstanding_ledger()["by_incarnation"][f"0:{INC}"]
    assert led["outstanding_seqs"] == [5, 6] and led["abandoned"] == 0
    with pytest.raises(ValueError, match="does not hold outstanding"):
        b.phase_ack(0, INC, outcome="advanced", dropped_seqs=[42])
    ack = b.phase_ack(0, INC, outcome="finishing", dropped_seqs=[6], done=5)
    assert ack["dropped_seqs"] == [6] and ack["outstanding_seqs"] == [6]
    totals = b.outstanding_ledger()["totals"]
    assert totals["dropped"] == 1 and totals["abandoned"] == 1
    assert totals["abandoned_tokens_bound"] == SHARD * SEQ_B
    # a superseded incarnation's outstanding grants are abandoned (at-most-once loss), bounded by the ledger
    b.grant(0, 0, n_samples=b.n_samples, shard_samples=b.shard_samples, incarnation=INC + 1, completed_step=400)
    rows = b.outstanding_ledger()["by_incarnation"]
    assert rows[f"0:{INC}"]["superseded"] and rows[f"0:{INC}"]["abandoned"] == 1       # seq 6 (5 was acked with the drop)
    assert rows[f"0:{INC + 1}"]["superseded"] is False


def test_advance_document_rejects_finish_and_malformed(tmp_path):
    table = _table()
    b = _auth(tmp_path, table, "P3")
    b.handoff_digest = "stub"
    _drain(b, boxes=(0,))
    with pytest.raises(PhaseComplete) as info:
        _grant(b, 0, 999)
    assert phase_outcome(info.value.doc) == "finish" and "next_phase" not in info.value.doc
    with pytest.raises(PhaseFinish):
        PhaseAdvance.from_document(info.value.doc)
    with pytest.raises(ValueError):
        PhaseAdvance.from_document({"phase_complete": True, "outcome": "advance", "next_phase": {"phase_id": "x"}})
    with pytest.raises(ValueError, match="advance requires next_phase"):
        GrantAuthority(state_path=tmp_path / "x.json", n_samples=64, shard_samples=16, seq_len=4, phase_covers=1,
                       on_exhaustion="advance")
    with pytest.raises(ValueError, match="continuous"):
        GrantAuthority(state_path=tmp_path / "y.json", n_samples=64, shard_samples=16, seq_len=4, phase_covers=1,
                       on_exhaustion="advance", next_phase={"phase_id": "n", "served_tokens_base": 1})


# --------------------------------------------------------------------------- HTTP surface


@pytest.fixture
def served(tmp_path):
    table = _table()
    a = _auth(tmp_path, table, "P2")
    b = _auth(tmp_path, table, "P3")
    sa = serve_authority(a, host="127.0.0.1", port=0)
    sb = serve_authority(b, host="127.0.0.1", port=0)
    yield a, b, f"http://127.0.0.1:{sa.server_address[1]}", f"http://127.0.0.1:{sb.server_address[1]}"
    sa.shutdown()
    sb.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode())


def test_http_handoff_puller_ack_and_client_advance(served, monkeypatch):
    a, b, ua, ub = served
    # 503 while awaiting; the sampler logs AWAITING_HANDOFF and keeps retrying (ConnectionError class)
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(f"{ub}/grant?box=0&seq=0&samples={b.n_samples}&shard={SHARD}&inc={INC}&step=1")
    assert err.value.code == 503 and json.loads(err.value.read().decode())["error"] == "awaiting_handoff"
    with pytest.raises(urllib.error.HTTPError) as open_err:
        _get(f"{ua}/handoff")
    assert open_err.value.code == 409 and json.loads(open_err.value.read().decode())["phase_open"]
    # the client sampler of phase P2 (32 tokens/sample, 1 rank x 1 call x 16 batch = 16 samples/shard)
    monkeypatch.setenv("MESH_PHASE_ID", "P2")
    sampler = DynamicShardSampler(assign_urls=[ua], box_id=0, n_tokens=N_SHARDS * SHARD * SEQ_A + 1, seq_len=SEQ_A,
                                  base_seed=1, ranks_per_box=1, calls_per_window=1, batch_size=SHARD,
                                  completed_step_source=lambda: 5)
    assert sampler.shard_samples == SHARD and sampler.n_shards == N_SHARDS
    for seq in range(N_SHARDS):
        sampler._grant(seq)
    assert a.done[(0, INC)] == N_SHARDS - 2                      # the consuming path acked seq - 1 each time
    with pytest.raises(CorpusPhaseComplete):
        sampler._grant(N_SHARDS)
    adv = sampler.advance()
    assert adv.next_phase_id == "P3" and adv.next_seq_len == SEQ_B and adv.outstanding_seqs == (N_SHARDS - 1,)
    assert adv.lr_latch["lr_epoch"] == 2
    # a P3 sampler refuses the P2 authority (phase identity on every grant)
    monkeypatch.setenv("MESH_PHASE_ID", "P3")
    wrong = DynamicShardSampler(assign_urls=[ua], box_id=1, n_tokens=N_SHARDS * SHARD * SEQ_A + 1, seq_len=SEQ_A,
                                base_seed=1, ranks_per_box=1, calls_per_window=1, batch_size=SHARD)
    with pytest.raises(SystemExit, match="phase mismatch"):
        wrong._grant(0)
    # automatic pull: the successor imports the predecessor's export by itself
    stop = threading.Event()
    # a dead route first (connection refused -> next route), then the predecessor
    thread = start_handoff_puller(b, ["http://127.0.0.1:9/", ua], interval_s=0.05, stop=stop)
    thread.join(timeout=10)
    assert b.handoff_digest == a.handoff_doc["digest"] and a.retired
    status = _get(f"{ub}/status")
    assert status["handoff_digest"] == a.handoff_doc["digest"] and status["awaiting_handoff"] is False
    assert status["lr_epoch"] == 2 and status["lr_epochs_imported"] == 2 and status["phase_id"] == "P3"
    # POST /handoff is idempotent over HTTP too
    req = urllib.request.Request(f"{ub}/handoff", data=json.dumps(a.handoff_doc).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert json.loads(resp.read().decode())["duplicate"] is True
    # the P3 sampler draws its first grant; phase_id echoed; the clock continues at the base
    nxt = DynamicShardSampler(assign_urls=[ub], box_id=0, n_tokens=N_SHARDS * SHARD * SEQ_B + 1, seq_len=SEQ_B,
                              base_seed=1, ranks_per_box=1, calls_per_window=1, batch_size=SHARD,
                              completed_step_source=lambda: 9)
    nxt._grant(0)
    assert nxt.global_served_tokens() == 20_480 + SHARD * SEQ_B
    assert nxt.lr_epoch_latch() is not None and len(nxt.lr_epoch_latch()) == 2
    # per-box phase acknowledgement, exposed on /status
    ack = nxt.phase_ack("ready", transition_id=adv.transition_id, step=9)
    assert ack["outcome"] == "ready"
    assert _get(f"{ub}/status")["phase_acks"]["0"]["transition_id"] == adv.transition_id
    with pytest.raises(RuntimeError, match="refused"):
        sampler.phase_ack("advanced", dropped_seqs=[N_SHARDS - 1])       # P2 is finish-policy
    stop.set()


def test_crash_before_the_final_latch_persist_still_exports_a_complete_history(tmp_path, monkeypatch):
    """Review WP F P1: the last grant is WAL-durable, the process dies before
    its latch persist; recovery must latch the crossed threshold on the
    first refusal / export, never hand off an incomplete history."""
    table = _table()
    a = _auth(tmp_path, table, "P2")
    nxt = _drain(a, boxes=(0, 1, 2), step_of=lambda box, seq: 10 * seq)
    assert len(a.lr_epoch_steps) == 2
    # forge the crash: the snapshot predates the final latch (drop it), the WAL has every grant
    state = json.loads((tmp_path / "P2.json").read_text())
    state["lr_epoch_steps"] = state["lr_epoch_steps"][:1]
    state["lr_epoch_box_steps"] = {b: v[:1] for b, v in state["lr_epoch_box_steps"].items()}
    (tmp_path / "P2.json").write_text(json.dumps(state))
    a2 = _auth(tmp_path, table, "P2")
    assert len(a2.lr_epoch_steps) == 1 and a2.cursor == a2.phase_end_cursor
    with pytest.raises(PhaseComplete) as info:
        _grant(a2, 5, 0, step=300)                 # a box the phase never saw closes it
    assert len(a2.lr_epoch_steps) == 2 and info.value.doc["lr_epoch"] if "lr_epoch" in info.value.doc else True
    export = a2.handoff_export()
    assert len(export["lr_epoch_steps"]) == 2 and a2.retired
    # once retired nothing latches or mints behind the export, even on a replayed grant
    _grant(a2, 0, 0, step=9999)
    assert a2.lr_epoch_steps == export["lr_epoch_steps"] and 5 in a2.lr_epoch_box_steps
    assert a2.lr_epoch_box_steps[0] == export["lr_epoch_box_steps"]["0"]


def test_wal_only_recovery_of_a_retired_authority_keeps_its_frozen_schedule(tmp_path):
    """Review WP F P1: after a WAL-only recovery the retired authority must
    answer old-phase consumers with the frozen history, and a replayed
    grant must not re-latch."""
    table = _table()
    a = _auth(tmp_path, table, "P2")
    _drain(a, boxes=(0, 1))
    with pytest.raises(PhaseComplete):
        _grant(a, 0, 999, step=77)
    export = a.handoff_export()
    (tmp_path / "P2.json").unlink()
    a2 = _auth(tmp_path, table, "P2")
    assert a2.retired and a2.lr_epoch_steps == export["lr_epoch_steps"]
    assert {str(b): v for b, v in a2.lr_epoch_box_steps.items()} == export["lr_epoch_box_steps"]
    assert a2.lr_state(0)["lr_epoch_steps"] == export["lr_epoch_box_steps"]["0"]
    _grant(a2, 0, 0, step=5000)                    # replayed grant: no re-latch, no re-mint
    assert a2.lr_epoch_steps == export["lr_epoch_steps"]
    assert a2.lr_state(0)["lr_epoch_steps"] == export["lr_epoch_box_steps"]["0"]
    assert a2.handoff_export() == export


def test_phase_ack_done_survives_wal_only_replay_and_phase_identity_is_never_adopted(tmp_path, monkeypatch):
    table = _table()
    b = _auth(tmp_path, table, "P3")
    b.handoff_digest = "stub"                     # allocate without a predecessor handoff for this test
    _grant(b, 0, 0, step=1)
    _grant(b, 0, 1, step=2)
    b.phase_ack(0, INC, outcome="advanced", done=1)
    assert b.outstanding_ledger()["totals"]["outstanding"] == 0
    (tmp_path / "P3.json").unlink()
    b2 = _auth(tmp_path, table, "P3")
    assert b2.done[(0, INC)] == 1 and b2.outstanding_ledger()["totals"]["outstanding"] == 0
    # phase identity is refused even with the adoption flag (snapshot and WAL-only alike)
    monkeypatch.setenv("MESH_SHARD_ADOPT_LINEAGE", "1")
    kw = dict(n_samples=N_SHARDS * SHARD, shard_samples=SHARD, seq_len=SEQ_B, generation="gen", run_id="run",
              corpus="p3", lr_thresholds=THRESHOLDS, served_tokens_base=20_480, phase_covers=1, predecessor="P2")
    with pytest.raises(ValueError, match="does not apply across phases"):      # snapshot identity
        GrantAuthority(state_path=tmp_path / "P3.json", phase_id="P4", **kw)
    (tmp_path / "P3.json").unlink()
    with pytest.raises(ValueError, match="never adopted across phases"):       # WAL-only identity
        GrantAuthority(state_path=tmp_path / "P3.json", phase_id="P4", **kw)
