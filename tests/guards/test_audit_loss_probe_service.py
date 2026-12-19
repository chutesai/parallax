"""Layer 3 for real: the held-out loss probe as a trusted reference service.

The trunk home asks through the reference spool; the reference worker (a real process, synthetic
backend) evaluates the held-out objective, bisects a flagged round over its contributors and
answers; the home quarantines whoever is blamed, raises an alarm and marks the round for rollback.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control.update_guards import public_v1_policy
from mesh.guards import loss_probe_service as LP
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.reference_queue import ReferenceSpool
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE

REPO = Path(__file__).resolve().parents[2]
SEED = 4242
BIAS = LP.SYNTHETIC_OBJECTIVE_BIAS


@pytest.fixture(scope="module")
def genesis(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from ops.a1 import genesis_manifest as gm

    gdir = tmp_path_factory.mktemp("audit_probe_genesis")
    write_synthetic_genesis(gdir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="aa" * 16, run_epoch=0, n_fragments=4,
                            H=24, router_family=True, seed=SEED)
    layouts, digests, _ = load_layouts_from_genesis(gdir)
    man = gm.load_manifest(gdir)
    return {"dir": gdir, "layouts": layouts, "digests": digests, "views": {int(f): gm.class_views_of(man, int(f)) for f in digests}}


def _offer(genesis, node_id: int, version: int, bias: float):
    built = build_trunk_offer(
        seed=SEED, participant_id=f"p{node_id}", node_id=node_id, incarnation=1, step=version, layout=genesis["layouts"][0],
        run_epoch=0, term=1, version=version, base_digest=genesis["digests"][0], steps_in_window=24, tokens_in_window=98_304,
        density=0.125, **({"objective_bias": bias} if bias else {}),
    )
    return built.envelope, built.packets


def _round(guard, genesis, offers, *, produced: int):
    view = genesis["views"][0][CLS_RDA]
    queue = [(env, env.lane(CLS_RDA), 100.0, pkts[(CLS_RDA, "fresh")], b"") for env, pkts in offers]
    plan = guard.prepare_class_merge(SimpleNamespace(fragment_id=0), CLS_RDA, SyncerConfig(), view=view, version=produced,
                                     queue=queue, streaming_pkts=False)
    kept = {q[0].offer_id for q in plan.kept_queue}
    guard.record_commit(0, SimpleNamespace(
        version=produced, kind=KIND_UPDATE, reason="", digest=f"{produced:064x}",
        contributors=[SimpleNamespace(node_id=int(e.node_id), offer_id=e.offer_id,
                                      disposition=ACCEPTED if e.offer_id in kept else "rejected:guard_screen") for e, _p in offers],
    ))
    return kept


def _worker(spool_root: Path, genesis, noise: float = 0.02) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "mesh.guards.reference_worker", "--spool-root", str(spool_root), "--backend", "synthetic",
         "--genesis-dir", str(genesis["dir"]), "--seed", str(SEED), "--synthetic-eval-noise", str(noise), "--once"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def _guard(tmp_path: Path, name: str, **keys) -> tuple[TrunkUpdateGuard, ReferenceSpool]:
    state = tmp_path / f"state-{name}"
    state.mkdir()
    guard = TrunkUpdateGuard.from_run_object(
        {"update_guards": public_v1_policy(loss_probe_enabled=True, young_ramp_rounds=0, **keys)}, state_dir=str(state))
    spool = ReferenceSpool(tmp_path / f"spool-{name}" / "home-0")
    guard.attach_reference_queue(spool)
    return guard, spool


def test_probe_is_off_unless_sealed_and_a_home_without_a_spool_asks_nothing() -> None:
    assert LP.synthetic_objective_bias({"update_guards": public_v1_policy()}) == 0.0
    assert LP.synthetic_objective_bias({"update_guards": public_v1_policy(loss_probe_enabled=True)}) == BIAS
    guard = TrunkUpdateGuard.from_run_object({"update_guards": public_v1_policy(loss_probe_enabled=True)})
    assert guard._probe is None and "layer3" not in guard.status_dict()


def test_calibration_mode_records_gains_and_flags_nothing(tmp_path: Path, genesis: dict) -> None:
    guard, spool = _guard(tmp_path, "cal")  # loss_probe_expected_gain_ppm absent: calibration mode
    for v in range(3, 9):
        _round(guard, genesis, [_offer(genesis, 100 + i, v, BIAS) for i in range(8)], produced=v + 1)
    assert spool.counts()["req"] == 6
    _worker(tmp_path / "spool-cal", genesis)
    assert guard.poll_reference_results() == 6
    st = guard.status_dict()["layer3"]
    assert st["mode"] == "calibration" and st["results"] == 6 and st["rounds_flagged"] == 0
    events = [json.loads(x) for x in (tmp_path / "state-cal" / "loss_probe_events.jsonl").read_text().splitlines()]
    gains = [e["gain"] for e in events]
    singles = [g for e in events for g in e["singles"].values()]
    assert len(singles) == 48 and all(g > 0.05 for g in gains)  # every honest round improves the held-out objective


def test_sign_flipper_at_honest_norm_is_flagged_blamed_and_quarantined_honest_are_not(tmp_path: Path, genesis: dict, caplog) -> None:
    # Sealed numbers as a calibration would give them for this shape (see the calibration test above
    # and an unpublished measurement for the simulator's).
    keys = dict(loss_probe_expected_gain_ppm=200_000, loss_probe_max_regression_ppm=200_000, loss_probe_blame_shortfall_ppm=600_000)
    guard, spool = _guard(tmp_path, "enf", **keys)
    rep = lambda n: guard.reputation.status(str(n))  # noqa: E731

    # Honest rounds: probed, not flagged.
    for v in range(3, 7):
        _round(guard, genesis, [_offer(genesis, 100 + i, v, BIAS) for i in range(8)], produced=v + 1)
    _worker(tmp_path / "spool-enf", genesis)
    guard.poll_reference_results()
    st = guard.status_dict()["layer3"]
    assert st["mode"] == "enforcing" and st["results"] == 4 and st["rounds_flagged"] == 0

    # One contributor of seven sends the sign-flipped honest distribution: same norm, same sparsity,
    # nothing a statistical check sees (it is accepted by the pre-merge).
    v = 7
    offers = [_offer(genesis, 100 + i, v, BIAS) for i in range(6)] + [_offer(genesis, 666, v, 1.0 - BIAS)]
    kept = _round(guard, genesis, offers, produced=v + 1)
    assert len(kept) == 7, "the statistical guards let the sign flipper through, as the guards report says"
    with caplog.at_level(logging.ERROR):
        _worker(tmp_path / "spool-enf", genesis)
        assert guard.poll_reference_results() == 1
    st = guard.status_dict()["layer3"]
    assert st["rounds_flagged"] == 1 and st["contributors_blamed"] == 1
    flagged = st["recent_flagged"][-1]
    assert flagged["blamed"] == ["666"] and flagged["evaluations"] <= 2 + 4 * 3  # bisection, not one evaluation per contributor
    assert rep(666).quarantined
    assert all(not rep(100 + i).quarantined and rep(100 + i).rejected_count == 0 for i in range(8))
    assert any("ALARM update_guards loss probe" in r.getMessage() and "NOT EXECUTED" in r.getMessage() for r in caplog.records)
    mark = st["rollback_marks"][-1]
    assert mark["version"] == v + 1 and mark["blamed"] == ["666"] and mark["executed"] is False
    # The quarantined contributor's next offer is refused before the merge.
    v = 8
    offers = [_offer(genesis, 100 + i, v, BIAS) for i in range(6)] + [_offer(genesis, 666, v, 1.0 - BIAS)]
    kept = _round(guard, genesis, offers, produced=v + 1)
    assert len(kept) == 6 and not any("n666" in k for k in kept)


def test_probe_every_nth_round(tmp_path: Path, genesis: dict) -> None:
    guard, spool = _guard(tmp_path, "nth", loss_probe_every_rounds=4)
    for v in range(3, 15):
        _round(guard, genesis, [_offer(genesis, 100 + i, v, BIAS) for i in range(5)], produced=v + 1)
    assert spool.counts()["req"] == 3  # produced versions 4, 8, 12
