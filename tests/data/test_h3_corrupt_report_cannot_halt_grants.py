"""H3: two colluding learners must not be able to halt grants with corrupt-block reports.

Real control-store binary, real ``DataAuthority``; the attackers are two ``TrainerDataClient``
actors with their own keys and the victim is a third learner.

Rule under test (the safe default, no key selects it):
  * a learner's report is never evidence: alone, or with any number of other learners, it
    only moves the block away from the reporter. It never quarantines the block and never
    counts toward the fleet-wide halt;
  * only the trusted side quarantines: when the authority holds a copy of the corpus it
    reads the block and checks it against the sealed digest. A block that fails is
    quarantined on the first report; a block that passes makes the report false, the
    reporter takes a strike, and after the strike limit its reports are refused.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest

from mesh.data.canon_authority_state import (
    CanonManifestStore,
    DEFAULT_MAX_QUARANTINES_IN_WINDOW,
    allocate_canon_range,
    record_corrupt_report,
)
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_canon_manifest
from mesh.data.trainer import TrainerDataClient
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_dataserve import (
    _LocalDataAuthorityTransport,
    _bootstrap_etcd_authority,
    _find_etcd_bin,
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)
from tests.data.test_s41_af4_corrupt_block_n8 import _make_sched


def _cluster(tmp_path: Path, *, authority_has_corpus: bool, n_blocks: int = 24):
    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("control-store binary not available")
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=n_blocks, tokens_per_block=8192,
                            lane="web", domain="web", seed_offset=101)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=n_blocks, tokens_per_block=8192,
                            lane="code", domain="code", seed_offset=202)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    control_seed = hashlib.sha256(b"ctrl-sec-h3").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-sec-h3").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-sec-h3").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-sec-h3").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=n_blocks * 2 * 8192,
        member_filter=["fwhq_sel", "stackv3_hyg"], val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir, allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    (tmp_path / "manifest.json").write_text(json.dumps(m0), encoding="utf-8")
    seeds = [hashlib.sha256(b"sec-h3-node-%d" % i).digest() for i in range(3)]
    pubs = [envelope.pubkey_of_seed(s) for s in seeds]
    pids = [ids.participant_id(p) for p in pubs]
    ro = _make_v1_canon_run_object(
        binding, control_pub, m0_env, m0, urls=["https://127.0.0.1:9"], tls_sha256=b"\x01" * 32,
        blocks_per_grant=1, corrupt_threshold=2,
    )
    ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True,
                            canon_root=canon_root, cidx_cache_dir=cidx_dir)
    table, _info, store, pg, _pm, elect = _bootstrap_etcd_authority(
        tmp_path, etcd_bin, ro, control_seed, ms,
        [(pid, 1, pub) for pid, pub in zip(pids, pubs)],
        canon_root=canon_root if authority_has_corpus else None,
        cidx_cache_dir=cidx_dir if authority_has_corpus else None,
    )
    elec, auth = elect("sec-h3-auth")
    now_ms = [int(time.time() * 1000)]
    auth.clock = lambda: now_ms[0]
    ref = [auth]
    clients = [
        TrainerDataClient(
            pid, 1, auth.ro, auth.manifest, _LocalDataAuthorityTransport(ref, pid, 1),
            lookup_range=lambda rid: auth.lookup_range(rid),
            state_path=tmp_path / f"client-{i}.cbor",
        )
        for i, pid in enumerate(pids)
    ]

    def close():
        elec[1].keeper.stop(revoke=True)
        table.close()

    return dict(auth=auth, clients=clients, pids=pids, now_ms=now_ms, close=close,
                canon_root=canon_root, manifest=m0)


def _collude(env, rounds: int):
    """Colluders X and Y: X reports the block it was granted, Y takes it over and reports it too."""
    auth, (cx, cy, _cz), now_ms = env["auth"], env["clients"], env["now_ms"]
    statuses = []
    for _ in range(rounds):
        now_ms[0] += 15_000
        gx = cx.issue()
        blk = gx["visit_interval"]["block_indices"][0]
        try:
            cx.report_corrupt(gx["range_id"], 0, reason="sha256_mismatch")
            statuses.append(("x", D.OK))
        except DynError as exc:
            # Refused: the colluder still holds the (healthy) grant; it trains it to free its slot.
            statuses.append(("x", exc.status))
            cx.record_completed(gx["range_id"], 0, int(gx["token_count"]))
            cx.flush()
            continue
        now_ms[0] += 15_000
        gy = cy.issue()
        if gy["visit_interval"]["block_indices"] != [blk]:
            # Y did not get X's block: finish the healthy grant so Y keeps a free slot.
            cy.record_completed(gy["range_id"], 0, int(gy["token_count"]))
            cy.flush()
            continue
        try:
            cy.report_corrupt(gy["range_id"], 0, reason="sha256_mismatch")
            statuses.append(("y", D.OK))
        except DynError as exc:
            statuses.append(("y", exc.status))
            cy.record_completed(gy["range_id"], 0, int(gy["token_count"]))
            cy.flush()
    return statuses


def _honest_trains(env, n: int = 3):
    cz, now_ms = env["clients"][2], env["now_ms"]
    for _ in range(n):
        now_ms[0] += 15_000
        g = cz.issue()
        cz.record_completed(g["range_id"], 0, int(g["token_count"]))
        cz.flush()


def test_two_colluding_learners_cannot_halt_grants_when_authority_cannot_verify(tmp_path):
    env = _cluster(tmp_path, authority_has_corpus=False)
    try:
        _collude(env, DEFAULT_MAX_QUARANTINES_IN_WINDOW + 2)
        st = env["auth"].canon_status()
        assert st["quarantine_halted"] is False, (
            f"two colluding learners halted grants fleet-wide: {st['quarantine_halt_reason']}"
        )
        assert st["quarantined"] == [], "learner reports alone quarantined healthy blocks"
        assert st["quarantines_in_window"] == 0
        _honest_trains(env)
        c = env["auth"].audit()
        assert c["served"] == c["completed"] + c["abandoned"] + c["outstanding"]
    finally:
        env["close"]()


def test_two_colluding_learners_take_strikes_and_are_refused_when_authority_verifies(tmp_path):
    env = _cluster(tmp_path, authority_has_corpus=True)
    try:
        statuses = _collude(env, DEFAULT_MAX_QUARANTINES_IN_WINDOW + 2)
        st = env["auth"].canon_status()
        assert st["quarantine_halted"] is False
        assert st["quarantined"] == [], "a healthy block was quarantined on learner reports"
        refused = [s for s in statuses if s[1] == D.REFUSED_POLICY]
        assert refused, f"false reporters were never refused: {statuses}"
        strikes = st["corrupt_false_reports_by_pid"]
        assert strikes.get(env["pids"][0], 0) >= 3 or strikes.get(env["pids"][1], 0) >= 3
        assert env["pids"][2] not in strikes
        _honest_trains(env)
    finally:
        env["close"]()


def test_block_that_fails_the_trusted_check_is_quarantined_on_the_first_report(tmp_path):
    env = _cluster(tmp_path, authority_has_corpus=True)
    try:
        cx, now_ms = env["clients"][0], env["now_ms"]
        now_ms[0] += 15_000
        g = cx.issue()
        iv = g["visit_interval"]
        member, blk = iv["member"], iv["block_indices"][0]
        # Damage that block in the authority's own copy of the corpus.
        gen_dir = next(p for p in env["canon_root"].iterdir() if p.name.startswith(member + "-"))
        blk_file = gen_dir / f"{member}-00000.blk"
        import numpy as np
        side = np.load(gen_dir / f"{member}-00000.side.npz")
        off = int(side["blk_byte_off"][blk]) + int(side["blk_byte_len"][blk]) // 2
        raw = bytearray(blk_file.read_bytes())
        raw[off] ^= 0xFF
        raw[off + 1] ^= 0xFF
        blk_file.write_bytes(bytes(raw))
        cx.report_corrupt(g["range_id"], 0, reason="sha256_mismatch")
        st = env["auth"].canon_status()
        assert [q["block_idx"] for q in st["quarantined"]] == [blk]
        assert st["quarantined"][0]["reports"] == 1  # one report, confirmed by the trusted check
        assert env["pids"][0] not in st["corrupt_false_reports_by_pid"]
        assert st["quarantine_halted"] is False
    finally:
        env["close"]()


def test_pure_state_learner_reports_never_quarantine_and_trusted_verdicts_still_trip_the_breaker(tmp_path):
    ms, sched = _make_sched(tmp_path)
    pids = [f"{i:x}" * 32 for i in range(1, 9)]

    def grant(sched, pid, now):
        sched, iv, _, _ = allocate_canon_range(
            sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid, target_tokens=4096,
            max_range_tokens=16384, max_part_tokens=16384, max_parts=1, lead_tokens=16384,
            blocks_per_grant=1, now_ms=now,
        )
        return sched, iv

    # Eight distinct learners report the same block: never quarantined, never halted.
    sched, iv = grant(sched, pids[0], 1000)
    for i, pid in enumerate(pids):
        sched, q_now, _ = record_corrupt_report(
            sched, {"visit_interval": iv}, 0, reporter_pid=pid, reason="sha256_mismatch",
            threshold=2, now_ms=2000 + i,
        )
        assert q_now is False
    assert sched["quarantined"] == [] and not sched.get("quarantine_halted")
    assert not sched.get("quarantine_timestamps_ms")

    # Trusted verdicts quarantine at once and the breaker still protects the corpus.
    for i in range(DEFAULT_MAX_QUARANTINES_IN_WINDOW + 1):
        sched, iv = grant(sched, pids[1], 10_000 + i)
        sched, q_now, _ = record_corrupt_report(
            sched, {"visit_interval": iv}, 0, reporter_pid=pids[1], reason="sha256_mismatch",
            threshold=2, now_ms=20_000 + i, trusted_verify=lambda _m, _b: "corrupt",
        )
        assert q_now is True
    assert sched["quarantine_halted"] is True

    # A reporter at the strike limit is refused before anything else happens.
    with pytest.raises(DynError) as refused:
        record_corrupt_report(
            sched, {"visit_interval": iv}, 0, reporter_pid=pids[2], reason="x", threshold=2,
            now_ms=30_000, false_reports={pids[2]: 3},
        )
    assert refused.value.status == D.REFUSED_POLICY

    # The schedule row carries no strike state: a false report leaves the same row a report
    # the trusted side could not check leaves (the default-path trace of the base stays).
    (tmp_path / "again").mkdir()
    ms2, s0 = _make_sched(tmp_path / "again")
    s0, iv0 = allocate_canon_range(
        s0, ms2, run_genesis_id=ms2.body["run_genesis_id"], pid=pids[3], target_tokens=4096,
        max_range_tokens=16384, max_part_tokens=16384, max_parts=1, lead_tokens=16384,
        blocks_per_grant=1, now_ms=1000)[:2]
    a, _, _ = record_corrupt_report(s0, {"visit_interval": iv0}, 0, reporter_pid=pids[3], reason="r",
                                    threshold=2, now_ms=2000, trusted_verify=lambda _m, _b: "healthy")
    b, _, _ = record_corrupt_report(s0, {"visit_interval": iv0}, 0, reporter_pid=pids[3], reason="r",
                                    threshold=2, now_ms=2000)
    assert a == b
