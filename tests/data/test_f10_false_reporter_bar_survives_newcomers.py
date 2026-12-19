"""Second review, finding F10 part 2: can newcomers push a barred false reporter out of the strike table?

The review says the table holds 256 reporters (``canon_authority_state._MAX_FALSE_REPORTERS_TRACKED``), so
257 identities could lift each other's bars. Real control store binary, the real grant authority with a
corpus copy (so its trusted check runs), real trainer data clients: one learner earns its bar with three
false reports, then 300 OTHER admitted learners each file one false report, then the barred learner
reports again and must still be refused.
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


def _cluster(tmp_path: Path, *, n_learners: int, n_blocks: int = 24, authority_has_corpus: bool = True):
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
    control_seed = hashlib.sha256(b"ctrl-sec2-f10").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-sec2-f10").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-sec2-f10").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-sec2-f10").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=n_blocks * 2 * 8192,
        member_filter=["fwhq_sel", "stackv3_hyg"], val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir, allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    (tmp_path / "manifest.json").write_text(json.dumps(m0), encoding="utf-8")
    seeds = [hashlib.sha256(b"sec2-f10-node-%d" % i).digest() for i in range(n_learners)]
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
    elec, auth = elect("sec2-f10-auth")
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




from mesh.data.canon_authority_state import DEFAULT_MAX_FALSE_CORRUPT_REPORTS  # noqa: E402

REPORTERS = 300


def _false_report(env, i: int):
    """Learner i reports the healthy block it was granted. Returns the status."""
    c, now_ms = env["clients"][i], env["now_ms"]
    now_ms[0] += 15_000
    g = c.issue()
    try:
        c.report_corrupt(g["range_id"], 0, reason="sha256_mismatch")
        return D.OK
    except DynError as exc:
        c.record_completed(g["range_id"], 0, int(g["token_count"]))
        c.flush()
        return exc.status


def test_300_other_false_reporters_do_not_lift_a_barred_reporters_bar(tmp_path):
    env = _cluster(tmp_path, n_learners=REPORTERS + 1)
    try:
        barred = env["pids"][0]
        first = [_false_report(env, 0) for _ in range(DEFAULT_MAX_FALSE_CORRUPT_REPORTS + 1)]
        assert first[-1] == D.REFUSED_POLICY, f"three false reports did not bar the reporter: {first}"
        others = [_false_report(env, i) for i in range(1, REPORTERS + 1)]
        took = sum(1 for s in others if s == D.OK)
        strikes = env["auth"].canon_status()["corrupt_false_reports_by_pid"]
        print(f"{took} of {REPORTERS} other learners filed a false report; table holds {len(strikes)} reporters; "
              f"barred reporter's strikes: {strikes.get(barred)}")
        assert took >= 257, f"only {took} other learners got a false report committed: {others[:8]}"
        assert strikes.get(barred, 0) >= DEFAULT_MAX_FALSE_CORRUPT_REPORTS, \
            f"the barred reporter's strikes were dropped from the table ({len(strikes)} reporters tracked)"
        assert _false_report(env, 0) == D.REFUSED_POLICY, "the barred reporter may report again"
        assert env["auth"].canon_status()["quarantined"] == []
    finally:
        env["close"]()
